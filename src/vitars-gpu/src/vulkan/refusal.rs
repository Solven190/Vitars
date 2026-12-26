//! The refusal contract: why a scene does not run on direct
//! Vulkan, how refusals are counted, and the structured log
//! records that name them. Second file of the renderer
//! restructure (`docs/vulkan-restructure.md`, gate 3); the old
//! renderer calls everything here through its re-exports, so
//! every refusal that fires today fires with the same name,
//! the same count slot and the same log spelling. No other
//! file invents a reason: a new family is added here, in
//! count order, with its log name, or it does not exist.
//!
//! What stays in the old tree, recorded: the shape details a
//! refusal log spells (`gxm::shape_detail`) name old-renderer
//! surface and descriptor types, so they move with the
//! surface and texture caches that will own those types; the
//! clip fixup judgement is shader work and moves with
//! `shader.rs`, only its refusal family lives here.

use std::collections::HashSet;

/// Why a scene was not drawn on direct Vulkan. Every variant is a
/// whole-scene refusal: the caller falls back to the software picture
/// for the frame, never to a partial draw.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IneligibleReason {
    /// The scene names no colour target to draw into.
    NoTarget,

    /// The target's multisample mode has no exact spelling
    /// here: an unknown mode, a count this device cannot
    /// attach or sample per-sample, or a depth load naming
    /// a surface retained at another sample count.
    TargetMsaa,
    /// The scene loads, stores or samples depth-stencil, but
    /// this device cannot transfer or sample the chosen depth
    /// format, so the surface cannot be retained exactly.
    DepthLoad,
    /// A draw carries no recompiled guest shader pair.
    DrawWithoutGxp,
    /// A draw is not a triangle-family primitive.
    Primitive,
    /// A draw's guest-memory windows cannot bind exactly: the
    /// capture and the link disagree on their count, the block
    /// past a device limit, or a window naming a surface this
    /// frame rendered whose bytes no fill here can supply.
    MemoryWindow,
    /// A fragment program stores to guest memory.
    StoreWindow,
    /// A vertex sampler binding has no exact spelling here,
    /// as a fragment one under [`Self::Texture`].
    VertexSampler,
    /// A fragment program reads the destination colour on a
    /// device whose colour format cannot be sampled or copied
    /// into, so no exact destination copy can be bound.
    DestinationBlend,
    /// The guest shader pair does not link under this slice's options.
    LinkFailed,
    /// The linked module has no clip position to fix up.
    ClipFixup,
    /// A vertex attribute cannot be fed exactly as linked.
    Attribute,
    /// The index buffer does not name whole triangles in range.
    Index,
    /// A bound texture is not a 2D or cube image in a texel
    /// seam this slice uploads, its shape disagrees with the
    /// sampler that reads it, it samples the scene's own
    /// colour or depth target, or it names an earlier depth
    /// or stencil plane inexactly.
    Texture,
    /// A sampler state has no exact Vulkan spelling here.
    SamplerState,
    /// A blend factor or function has no exact Vulkan spelling here.
    BlendState,
    /// A stencil state needs a stencil attachment this device lacks.
    StencilState,
    /// The viewport rectangle passes every device's bounds.
    Viewport,
    /// A diagnostic knob would change the wgpu picture this path is
    /// measured against, so the scene stays on that path.
    DiagnosticKnob,
    /// The scene exceeds a device limit or a cache bound.
    ResourceLimit,
    /// A multi-scene chain carries a pass no exact skip
    /// serves, presents a surface no drawn pass wrote, or
    /// overlaps an earlier target in a shape the standing
    /// overlay cannot seed exactly: composition state this
    /// renderer does not preserve.
    ChainShape,
}

impl IneligibleReason {
    /// Every reason, in refusal-count order.
    pub(crate) const ALL: [Self; 21] = [
        Self::NoTarget,
        Self::TargetMsaa,
        Self::DepthLoad,
        Self::DrawWithoutGxp,
        Self::Primitive,
        Self::MemoryWindow,
        Self::StoreWindow,
        Self::VertexSampler,
        Self::DestinationBlend,
        Self::LinkFailed,
        Self::ClipFixup,
        Self::Attribute,
        Self::Index,
        Self::Texture,
        Self::SamplerState,
        Self::BlendState,
        Self::StencilState,
        Self::Viewport,
        Self::DiagnosticKnob,
        Self::ResourceLimit,
        Self::ChainShape,
    ];

    /// This reason's slot in a refusal count.
    pub(crate) fn index(self) -> usize {
        Self::ALL
            .iter()
            .position(|reason| *reason == self)
            .unwrap_or(Self::ALL.len())
    }

    /// Stable short name for bounded once-per-reason logging.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::NoTarget => "no colour target",
            Self::TargetMsaa => "target msaa",
            Self::DepthLoad => "depth transfer",
            Self::DrawWithoutGxp => "draw without gxp",
            Self::Primitive => "primitive",
            Self::MemoryWindow => "memory window",
            Self::StoreWindow => "store window",
            Self::VertexSampler => "vertex sampler",
            Self::DestinationBlend => "destination blend",
            Self::LinkFailed => "link failed",
            Self::ClipFixup => "clip fixup",
            Self::Attribute => "attribute",
            Self::Index => "index",
            Self::Texture => "texture",
            Self::SamplerState => "sampler state",
            Self::BlendState => "blend state",
            Self::StencilState => "stencil state",
            Self::Viewport => "viewport",
            Self::DiagnosticKnob => "diagnostic knob",
            Self::ResourceLimit => "resource limit",
            Self::ChainShape => "chain shape",
        }
    }
}

/// Refused scenes by family, one slot per reason in
/// [`IneligibleReason::ALL`] order.
pub(crate) type RefusalCounts = [u64; IneligibleReason::ALL.len()];

/// Count one refused scene in its family's slot. The slot
/// always exists - `index` answers a position in `ALL` - and
/// the guard keeps a future family added to the enum but not
/// to `ALL` from panicking the funnel every refusal returns
/// through; the oracle tests pin that `ALL` is complete.
pub(crate) fn record_refusal(counts: &mut RefusalCounts, reason: IneligibleReason) {
    if let Some(slot) = counts.get_mut(reason.index()) {
        *slot += 1;
    }
}

/// Refused chains by reason as `name:count` pairs,
/// nonzero only, for the timing line.
pub(crate) fn refusal_counts(refusals: &RefusalCounts) -> String {
    let parts: Vec<String> = IneligibleReason::ALL
        .iter()
        .zip(refusals)
        .filter(|(_, count)| **count > 0)
        .map(|(reason, count)| format!("{}:{count}", reason.as_str()))
        .collect();
    if parts.is_empty() {
        "none".to_string()
    } else {
        parts.join(" ")
    }
}

/// The dedup key one refusal detail is logged under: the
/// family name first, so two families spelling one detail
/// never silence each other.
fn refusal_log_key(reason: IneligibleReason, key: &str) -> String {
    format!("{}: {key}", reason.as_str())
}

/// The structured log record one refusal detail lands as:
/// the family named, then the exact values the caller had
/// in hand. Spelled here once, so every refusal site logs
/// the same shape and the oracle tests pin it whole.
fn refusal_log_line(reason: IneligibleReason, detail: &str) -> String {
    format!("gxm vulkan: refusal: {}: {detail}", reason.as_str())
}

/// The detail a refusal site with no shape in hand logs:
/// where it refused, so no family reaches the caller as a
/// bare reason. Sites with the shape in hand spell the
/// exact values instead and never use this.
pub(crate) fn refusal_site_detail(file: &str, line: u32) -> String {
    format!("at {file}:{line}")
}

/// Name one refusal's exact detail in the log, once per distinct
/// detail: the caller's whole-frame line says only the reason,
/// which cannot distinguish a volume binding from a stale
/// overlap, and the next phone log has to be decisive. Through
/// `tracing`, like every renderer diagnostic: the Android stderr
/// capture drops lines under log-lock contention, which is how a
/// texture refusal reached a phone log with no detail at all.
/// The set is capped so varying addresses cannot grow it without
/// bound; past the cap the reason line still names the family.
pub(crate) fn note_refusal(reason: IneligibleReason, detail: String) {
    note_refusal_keyed(reason, detail.clone(), || detail);
}

/// As [`note_refusal`], deduped on `key` alone: a caller
/// whose detail carries scene indices or addresses keys
/// on the shape without them, so one refused chain
/// cannot spend the whole cap on spellings of one
/// refusal and silence every later family. The detail
/// formats only where the key is new.
pub(crate) fn note_refusal_keyed(
    reason: IneligibleReason,
    key: String,
    detail: impl FnOnce() -> String,
) {
    use std::sync::Mutex;
    static LOGGED: Mutex<Option<HashSet<String>>> = Mutex::new(None);
    let key = refusal_log_key(reason, &key);
    let mut logged = LOGGED
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let logged = logged.get_or_insert_with(HashSet::new);
    if logged.len() < 512 && logged.insert(key) {
        tracing::warn!(target: "vitars::gxm", "{}", refusal_log_line(reason, &detail()));
    }
}

/// Name one texture refusal's exact detail, as
/// [`note_refusal`] under the texture family: texture
/// gates refuse from many sites and spell the family
/// once here instead of at every site.
pub(crate) fn note_texture_refusal(detail: String) {
    note_refusal(IneligibleReason::Texture, detail);
}

/// As [`note_texture_refusal`], deduped on the shape key.
pub(crate) fn note_texture_refusal_keyed(key: String, detail: impl FnOnce() -> String) {
    note_refusal_keyed(IneligibleReason::Texture, key, detail);
}

/// Diagnostic knobs that would change the picture the wgpu path draws
/// for this scene. The direct path is measured against that picture,
/// so while one is set the scene stays there instead of silently
/// ignoring the knob.
pub(crate) fn diagnostic_knob_set() -> bool {
    static SET: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *SET.get_or_init(diagnostic_knob_set_uncached)
}

fn diagnostic_knob_set_uncached() -> bool {
    let flag = vitars_platform::knobs::flag;
    let var = vitars_platform::knobs::var;
    var("VITARS_GXP_LIVE").is_ok_and(|v| v.trim() == "0")
        || var("VITARS_GXP_ONLY").is_ok_and(|v| !v.trim().is_empty())
        || flag("VITARS_GXP_SOLID")
        || flag("VITARS_GXP_NODEPTH")
        || flag("VITARS_GXP_NOBLEND")
        || flag("VITARS_GXP_FORCE")
        || flag("VITARS_GXP_ALLOW_FIXED_FUNCTION")
        || flag("VITARS_GXP_STRICT")
        || var("VITARS_GXP_KEYCOLOR").is_ok_and(|v| !v.trim().is_empty())
        || var("VITARS_GXP_KEYS").is_ok_and(|v| !v.trim().is_empty())
        || var("VITARS_GXP_EXCLUDE").is_ok_and(|v| !v.trim().is_empty())
        || var("VITARS_GXP_RETURN").is_ok_and(|v| !v.trim().is_empty())
        || var("VITARS_GXP_RETURN_KEYS").is_ok_and(|v| !v.trim().is_empty())
        || var("VITARS_GXP_WGSL_OVERRIDE_DIR").is_ok()
        || var("VITARS_GXP_WGSL_OVERRIDE_TEXT").is_ok()
        || var("VITARS_GXP_ZFIX").is_ok_and(|v| !matches!(v.trim(), "" | "viewport"))
        || var("VITARS_GXP_YFLIP").is_ok_and(|v| v.trim() != "0")
        || var("VITARS_GXP_CULL").is_ok_and(|v| v.trim() == "0")
        || var("VITARS_GXM_COLOR_MASK_ORDER").is_ok_and(|v| v.trim() == "0")
        || var("VITARS_GXP_NO_STENCIL").is_ok_and(|v| v.trim() == "1")
        || var("VITARS_GXP_SA").is_ok_and(|v| !v.trim().is_empty())
        || var("VITARS_GXP_FMEM").is_ok_and(|v| !v.trim().is_empty())
        || var("VITARS_GXP_TEXCOORD_NUDGE").is_ok_and(|v| !v.trim().is_empty())
        || var("VITARS_GXP_DEST").is_ok_and(|v| v.trim() == "0")
        || var("VITARS_GXP_DEST_BLEND").is_ok_and(|v| v.trim() == "0")
        || var("VITARS_GXP_DUAL_SOURCE").is_ok_and(|v| v.trim() == "0")
        || var("VITARS_GXP_ELIDE_NOOP").is_ok_and(|v| v.trim() == "0")
        || var("VITARS_GXP_NATIVE_F16").is_ok_and(|v| v.trim() == "0")
        || var("VITARS_GXP_F16_RTE").is_ok_and(|v| v.trim() == "0")
        || var("VITARS_GXM_RTT_CLEAR_EVERY_FRAME").is_ok_and(|v| v.trim() == "1")
        || var("VITARS_GXP_UNCLIPPED_DEPTH").is_ok_and(|v| v == "1")
        || var("VITARS_GXP_DEPTH24").is_ok_and(|v| v == "1")
}

#[cfg(test)]
#[path = "refusal_tests.rs"]
mod tests;
