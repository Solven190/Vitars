//! Fact extraction from a guest scene descriptor, written
//! from zero for the refounded renderer
//! (`docs/vulkan-restructure.md`, restart 2026-12-27).
//!
//! [`extract`] reads one [`RenderScene`] descriptor and
//! derives the [`SceneFacts`] the eligibility judgement
//! reads, each refusing fact carrying the detail word its
//! log record spells: the offending mode, extent, count or
//! address, as the family defines. Facts accumulate whole:
//! extraction never stops at the first refusal, because a
//! scene refusing under three families carries all three
//! facts with their details. The verdict beside them is
//! the earliest refusing site in the proven renderer's
//! own order - scene gates in sequence, then each draw in
//! guest order through its gates, link, state, geometry,
//! textures and viewport - so a multi-draw scene names
//! its first refusing draw and a family firing at two
//! sites (blend at cull judgement and at the equation,
//! store windows captured and linked, resource limits at
//! the extent and at sampler counts) names the site it
//! actually fired at, where one family list cannot.
//!
//! The link stands inside extraction now: each effective
//! draw links through the shared shader crate under the
//! options the proven planner spells for its scene (the
//! guest attributes, the zero-bias units, the patched
//! program, the destination spelling the stated device
//! serves), memoised, so link, clip fixup, declared
//! sampler units, linked attribute locations, the
//! destination read and the replacement blend are decided
//! from the descriptor whole, not left open. A repeated
//! clip assignment is no refusal: the proven fixup wraps
//! the first assignment and the second stands as written,
//! and extraction and the shader judgement spell that
//! same arm. A declared sampler unit nothing binds is no
//! refusal either: it fetches the 1x1 zero texel.
//!
//! What a descriptor alone cannot decide is named, never
//! guessed, in [`ExtractedFacts::undecided`] with the
//! earliest site it could fire at: retained surfaces and
//! chain composition, a depth hand-off's retained store
//! and transfer features where the caller does not state
//! them, format features and cache bounds, a bound
//! texture's retained claim where the caller does not
//! state its retained colour ranges, a memory window's
//! overlap and packing, and device limits past the
//! Vulkan floors where the caller does not state the
//! device. Settings and device answers the descriptor
//! does not carry
//! arrive in [`ExtractionContext`], stated by the caller,
//! never read from globals here.
//!
//! A draw assembling no whole primitive, or clipped away
//! whole, contributes nothing whatever its state: it
//! rasterises, samples and stores nothing, so no fact and
//! no undecided family is taken from it. Scene gates still
//! judge the scene around it, as the proven renderer does.

use vitars_platform::gpu::{
    DrawSpace, GxmDraw, GxpRecompile, MAX_SURFACE_EXTENT, RegionClip, RenderScene,
    raw64_color_format,
};
use vitars_platform::knobs::MsaaMode;

use super::eligibility::SceneFacts;
use super::msaa::{Setting, StoredGrid, TargetGrid, sample_count};
use super::state::{alpha_single_write_mask, colour_write_mask, judge_blend_spellable};
use super::texture::{Descriptor, guest_span};
use crate::vulkan::refusal::IneligibleReason;

/// The device answers extraction reads, as plain values
/// the caller states from its limit and feature queries.
/// A limit past the Vulkan floor refuses only where the
/// stated device carries it; unstated, extraction judges
/// against the floors every Vulkan device meets and
/// leaves a shape past a floor undecided rather than
/// refusing it on a guess. Feature answers are `None`
/// where the caller does not state them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExtractionDevice {
    /// The narrowest of image, framebuffer and viewport
    /// width the device carries.
    pub max_target_width: u32,
    pub max_target_height: u32,
    pub max_bound_descriptor_sets: u32,
    pub max_vertex_input_attributes: u32,
    pub max_per_stage_samplers: u32,
    pub max_per_stage_sampled_images: u32,
    pub max_set_samplers: u32,
    pub max_set_sampled_images: u32,
    pub max_per_stage_uniform_buffers: u32,
    pub max_set_uniform_buffers: u32,
    pub max_uniform_buffer_range: u32,
    /// Framebuffer sample counts as a mask, bit `n` for
    /// `n` samples, per attachment kind.
    pub framebuffer_colour_counts: u32,
    pub framebuffer_depth_counts: u32,
    pub framebuffer_stencil_counts: u32,
    pub shader_float16: Option<bool>,
    pub dual_source_blend: Option<bool>,
    pub sample_rate_shading: Option<bool>,
}

impl ExtractionDevice {
    /// The Vulkan floors: every device meets these, so a
    /// shape inside them is decided and a shape past one
    /// is undecided until the caller states its device.
    pub const FLOORS: Self = Self {
        max_target_width: 4096,
        max_target_height: 4096,
        max_bound_descriptor_sets: 4,
        max_vertex_input_attributes: 16,
        max_per_stage_samplers: 16,
        max_per_stage_sampled_images: 16,
        max_set_samplers: 32,
        max_set_sampled_images: 32,
        max_per_stage_uniform_buffers: 12,
        max_set_uniform_buffers: 12,
        max_uniform_buffer_range: 16384,
        framebuffer_colour_counts: 1 << 1,
        framebuffer_depth_counts: 1 << 1,
        framebuffer_stencil_counts: 1 << 1,
        shader_float16: None,
        dual_source_blend: None,
        sample_rate_shading: None,
    };
}

/// A depth hand-off as the caller's retained store and
/// device resolved it: which arms stand, whether the
/// load's retained surface mismatches this pass, and
/// whether the chosen depth format transfers whole and
/// per-sample where the caller knows. Unstated, a named
/// hand-off stands undecided beside the facts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DepthHandoffFacts {
    pub store: bool,
    pub load_served: bool,
    pub sample_store: bool,
    pub load_mismatch: bool,
    pub load_addr: u32,
    pub load_width: u32,
    pub load_height: u32,
    pub samples: u32,
    pub transfer_ok: Option<bool>,
    pub msaa_transfer_ok: Option<bool>,
}

/// Settings and caller state the descriptor does not carry,
/// stated explicitly so extraction is a pure function of
/// its inputs and a test spells the exact run it judges.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExtractionContext<'a> {
    /// The anti-aliasing setting deciding the sample count
    /// a guest multisample mode rasterises at.
    pub msaa_mode: MsaaMode,
    /// A diagnostic knob stands that would change the
    /// fallback picture, so a drawing scene stays there.
    pub diagnostic_knob: bool,
    /// This scene judges alone, as the single-scene entry
    /// judges it, so chain composition refuses nothing.
    /// Inside a chain the shape judgement runs first and
    /// extraction leaves it undecided.
    pub single_scene: bool,
    /// Whether the depth format chosen for this scene
    /// carries a stencil plane, where the caller knows the
    /// device's choice. `None` leaves a non-default stencil
    /// state undecided; a default one needs no attachment
    /// either way.
    pub depth_has_stencil: Option<bool>,
    /// The device's limits and features, where the caller
    /// holds one. `None` judges against the Vulkan floors.
    pub device: Option<ExtractionDevice>,
    /// The depth hand-off resolved against the caller's
    /// retained store, where it holds one.
    pub depth_handoff: Option<DepthHandoffFacts>,
    /// The retained colour ranges standing in the
    /// caller's store, where it holds one and no
    /// substitution serves the scene: an unwritten
    /// bound texture meeting one refuses whole, priced
    /// at its guest span whole. Unstated, the claim
    /// stands undecided beside the facts.
    pub retained_colour: Option<&'a [(u32, u64)]>,
}

impl ExtractionContext<'_> {
    fn device(&self) -> ExtractionDevice {
        self.device.unwrap_or(ExtractionDevice::FLOORS)
    }

    /// Whether a limit is the stated device's own, so
    /// passing it refuses, or only the floor's, so
    /// passing it stands undecided.
    fn stated(&self) -> bool {
        self.device.is_some()
    }
}

/// The families extraction could not decide from the
/// descriptor and context, as a set over the refusal
/// contract, each with the earliest site rank it could
/// fire at in this scene. A family with a positive fact
/// is decided and never stands here; a family absent from
/// both the facts and this set is decided not to refuse.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UndecidedFacts {
    bits: u32,
    ranks: [Option<u32>; IneligibleReason::ALL.len()],
}

impl UndecidedFacts {
    fn mark(&mut self, rank: u32, reason: IneligibleReason) {
        self.bits |= 1 << reason.index();
        let slot = &mut self.ranks[reason.index()];
        *slot = Some(slot.map_or(rank, |held| held.min(rank)));
    }

    fn clear(&mut self, reason: IneligibleReason) {
        self.bits &= !(1 << reason.index());
        self.ranks[reason.index()] = None;
    }

    pub fn contains(&self, reason: IneligibleReason) -> bool {
        self.bits & (1 << reason.index()) != 0
    }

    pub fn is_empty(&self) -> bool {
        self.bits == 0
    }

    pub fn count(&self) -> usize {
        self.bits.count_ones() as usize
    }

    /// The earliest site this family could fire at in
    /// the scene, where it stands undecided.
    pub fn rank_of(&self, reason: IneligibleReason) -> Option<u32> {
        self.ranks[reason.index()]
    }

    /// Every family either set leaves undecided: a chain
    /// is settled only where every scene settles it.
    pub fn union(self, other: Self) -> Self {
        let mut out = self;
        for reason in IneligibleReason::ALL {
            if let Some(rank) = other.rank_of(reason) {
                out.mark(rank, reason);
            }
        }
        out
    }

    /// This set with one family decided: a positive fact
    /// for it anywhere in the chain settles it whole.
    pub fn without(mut self, reason: IneligibleReason) -> Self {
        self.clear(reason);
        self
    }

    /// The undecided families, in refusal-contract order.
    pub fn families(&self) -> impl Iterator<Item = IneligibleReason> + '_ {
        IneligibleReason::ALL
            .into_iter()
            .filter(|reason| self.contains(*reason))
    }
}

/// The earliest refusing site extraction proved: its
/// family, the detail word's value, the word itself as
/// the log spells it, and the site rank that ordered it
/// ahead of every later fact.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExtractedRefusal {
    pub reason: IneligibleReason,
    pub detail: u64,
    pub word: String,
    pub rank: u32,
}

/// One scene's extracted facts, the families extraction
/// left undecided, and the earliest refusing site judged
/// whole: the facts alone never prove eligibility while
/// a family stands undecided ahead of the verdict.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ExtractedFacts {
    pub facts: SceneFacts,
    pub undecided: UndecidedFacts,
    pub verdict: Option<ExtractedRefusal>,
    /// The detail word of the first site proving each
    /// family, in the order extraction proved them.
    pub detail_words: Vec<(IneligibleReason, String)>,
}

impl ExtractedFacts {
    /// The refusing family at the earliest proved site.
    pub fn reason(&self) -> Option<IneligibleReason> {
        self.verdict.as_ref().map(|refusal| refusal.reason)
    }

    /// The detail word the first site proving `reason`
    /// spells, where extraction proved it.
    pub fn detail_word(&self, reason: IneligibleReason) -> Option<&str> {
        self.detail_words
            .iter()
            .find(|(family, _)| *family == reason)
            .map(|(_, word)| word.as_str())
    }

    fn fact(&mut self, rank: u32, reason: IneligibleReason, detail: u64, word: String) {
        if self.facts.fact(reason).is_none() {
            self.facts.set(reason, detail);
            self.detail_words.push((reason, word.clone()));
        }
        let earlier = self.verdict.as_ref().is_none_or(|held| rank < held.rank);
        if earlier {
            self.verdict = Some(ExtractedRefusal {
                reason,
                detail,
                word,
                rank,
            });
        }
    }

    fn undecided_at(&mut self, rank: u32, reason: IneligibleReason) {
        self.undecided.mark(rank, reason);
    }

    /// A limit past its bound: the fact where the caller
    /// stated its device, undecided where only the floor
    /// stands and a real device may carry the shape.
    fn past_limit(
        &mut self,
        context: &ExtractionContext,
        rank: u32,
        reason: IneligibleReason,
        detail: u64,
        word: String,
    ) {
        if context.stated() {
            self.fact(rank, reason, detail, word);
        } else {
            self.undecided_at(rank, reason);
        }
    }
}

/// Scene-gate site ranks, in the proven sequence's order;
/// draw sites stand at `DRAW_BASE + draw * 100 + offset`.
mod site {
    pub const CHAIN_SHAPE: u32 = 0;
    pub const NO_TARGET: u32 = 10;
    pub const RESOURCE_CAP: u32 = 11;
    pub const DIAGNOSTIC: u32 = 12;
    pub const TARGET_MSAA_UNKNOWN: u32 = 13;
    pub const RESOURCE_DEVICE_EXTENT: u32 = 14;
    pub const TARGET_MSAA_RAW: u32 = 15;
    pub const RESOURCE_STORED_SETS: u32 = 16;
    pub const TARGET_MSAA_FRAMEBUFFER: u32 = 17;
    pub const DEPTH_LOAD: u32 = 18;
    pub const RESOURCE_COLOUR: u32 = 19;
    pub const DRAW_BASE: u32 = 1000;
}

/// Extract every fact the descriptor proves, with the
/// families it cannot decide named beside them.
pub fn extract(scene: &RenderScene, context: &ExtractionContext) -> ExtractedFacts {
    let mut out = ExtractedFacts::default();
    let depth_only = depth_only_extent(scene);
    let extent = match scene.target.as_ref() {
        Some(target) => Some((target.width, target.height)),
        None => depth_only,
    };
    let draws_anything = scene.draws.iter().any(|draw| draw_rasterises(draw, extent));
    let device = context.device();

    if !context.single_scene {
        out.undecided_at(site::CHAIN_SHAPE, IneligibleReason::ChainShape);
    }
    if scene.target.is_none() && depth_only.is_none() {
        out.fact(
            site::NO_TARGET,
            IneligibleReason::NoTarget,
            0,
            format!(
                "no colour target depth_addr {:#x} depth_extent {:?}",
                scene.depth_addr, scene.depth_extent
            ),
        );
    }
    if let Some(target) = scene.target.as_ref()
        && (target.width == 0
            || target.height == 0
            || target.width > MAX_SURFACE_EXTENT
            || target.height > MAX_SURFACE_EXTENT)
    {
        out.fact(
            site::RESOURCE_CAP,
            IneligibleReason::ResourceLimit,
            u64::from(target.width.max(target.height)),
            format!(
                "target extent {}x{} past surface cap {MAX_SURFACE_EXTENT}",
                target.width, target.height
            ),
        );
    }
    if scene.draws.len() > (u32::MAX / 4) as usize {
        out.fact(
            site::RESOURCE_CAP,
            IneligibleReason::ResourceLimit,
            scene.draws.len() as u64,
            format!("draw count {} past the planner bound", scene.draws.len()),
        );
    }
    if context.diagnostic_knob && draws_anything {
        out.fact(
            site::DIAGNOSTIC,
            IneligibleReason::DiagnosticKnob,
            1,
            "diagnostic knob set".to_string(),
        );
    }
    let samples = extract_target_msaa(
        scene,
        context,
        depth_only.is_some(),
        draws_anything,
        &mut out,
    );
    if let Some((width, height)) = extent
        && (width > device.max_target_width || height > device.max_target_height)
    {
        out.past_limit(
            context,
            site::RESOURCE_DEVICE_EXTENT,
            IneligibleReason::ResourceLimit,
            u64::from(width.max(height)),
            format!(
                "target extent {width}x{height} past device limit {}x{}",
                device.max_target_width, device.max_target_height
            ),
        );
    }
    if device.max_bound_descriptor_sets < 4 {
        out.past_limit(
            context,
            site::RESOURCE_STORED_SETS,
            IneligibleReason::ResourceLimit,
            u64::from(device.max_bound_descriptor_sets),
            format!(
                "descriptor sets {} below the four a draw binds",
                device.max_bound_descriptor_sets
            ),
        );
    }
    if samples > 1 {
        let mask = 1u32 << samples;
        let carried = device.framebuffer_colour_counts & mask != 0
            && device.framebuffer_depth_counts & mask != 0
            && device.framebuffer_stencil_counts & mask != 0;
        if !carried {
            out.past_limit(
                context,
                site::TARGET_MSAA_FRAMEBUFFER,
                IneligibleReason::TargetMsaa,
                u64::from(samples),
                format!("framebuffer counts cannot carry {samples} samples"),
            );
        } else {
            // The formats' own sample counts stand behind
            // the framebuffer limits, unstated here.
            out.undecided_at(site::TARGET_MSAA_FRAMEBUFFER, IneligibleReason::TargetMsaa);
        }
    }
    extract_depth_handoff(scene, context, samples, &mut out);
    if scene.target.is_some() || draws_anything {
        // Cache bounds, arena budgets and colour format
        // features refuse past state the descriptor does
        // not state; the limit facts above stand decided
        // beside this remainder.
        out.undecided_at(site::RESOURCE_COLOUR, IneligibleReason::ResourceLimit);
    }

    for (index, draw) in scene.draws.iter().enumerate() {
        if draw_rasterises(draw, extent) {
            let base = site::DRAW_BASE + index as u32 * 100;
            extract_draw(
                scene,
                context,
                depth_only.is_some(),
                samples,
                base,
                draw,
                &mut out,
            );
        }
    }
    // A positive fact decides its family, whatever else
    // extraction could not settle about it.
    for reason in IneligibleReason::ALL {
        if out.facts.fact(reason).is_some() {
            out.undecided.clear(reason);
        }
    }
    out
}

/// The depth hand-off: decided whole where the caller
/// resolved it against its retained store, undecided
/// where the descriptor names one and no resolution
/// stands. A load mismatch and a multisampled transfer
/// refuse as target MSAA ahead of the transfer arm's
/// depth load, in the proven order.
fn extract_depth_handoff(
    scene: &RenderScene,
    context: &ExtractionContext,
    samples: u32,
    out: &mut ExtractedFacts,
) {
    let named = scene.depth_addr != 0
        || scene.stencil_addr != 0
        || scene.depth_load_addr != 0
        || scene.zls_control & 0x6 != 0;
    let Some(handoff) = context.depth_handoff else {
        if named {
            out.undecided_at(site::DEPTH_LOAD, IneligibleReason::DepthLoad);
            if scene.depth_load_addr != 0 || scene.zls_control & 0x2 != 0 {
                out.undecided_at(site::TARGET_MSAA_FRAMEBUFFER, IneligibleReason::TargetMsaa);
            }
        }
        return;
    };
    if handoff.load_mismatch {
        out.fact(
            site::TARGET_MSAA_FRAMEBUFFER,
            IneligibleReason::TargetMsaa,
            u64::from(handoff.load_addr),
            format!(
                "depth load {:#x} {}x{} samples {} retained at another count or format",
                handoff.load_addr, handoff.load_width, handoff.load_height, handoff.samples
            ),
        );
    }
    let arms = handoff.store || handoff.load_served || handoff.sample_store;
    if arms && handoff.samples > 1 {
        match handoff.msaa_transfer_ok {
            Some(false) => out.fact(
                site::TARGET_MSAA_FRAMEBUFFER,
                IneligibleReason::TargetMsaa,
                u64::from(handoff.samples),
                format!(
                    "msaa depth hand-off samples {} cannot transfer per-sample",
                    handoff.samples
                ),
            ),
            Some(true) => {}
            None => out.undecided_at(site::TARGET_MSAA_FRAMEBUFFER, IneligibleReason::TargetMsaa),
        }
    }
    if arms {
        match handoff.transfer_ok {
            Some(false) => out.fact(
                site::DEPTH_LOAD,
                IneligibleReason::DepthLoad,
                u64::from(scene.depth_addr),
                format!(
                    "depth hand-off store {} load {} sample {} format cannot transfer",
                    handoff.store, handoff.load_served, handoff.sample_store
                ),
            ),
            Some(true) => {}
            None => out.undecided_at(site::DEPTH_LOAD, IneligibleReason::DepthLoad),
        }
    }
    let _ = samples;
}

/// The target multisample judgement: an unknown guest mode
/// and a raw stored grid past the surface cap refuse from
/// the descriptor. Answers the sample count the scene
/// rasterises at, one where nothing draws, the pass is
/// depth-only or the surface is raw64.
fn extract_target_msaa(
    scene: &RenderScene,
    context: &ExtractionContext,
    depth_only: bool,
    draws_anything: bool,
    out: &mut ExtractedFacts,
) -> u32 {
    let Some(target) = scene.target.as_ref() else {
        return 1;
    };
    if !draws_anything || depth_only || raw64_color_format(target.format) {
        return 1;
    }
    let setting = match context.msaa_mode {
        MsaaMode::Native => Setting::Native,
        MsaaMode::Off => Setting::Off,
        MsaaMode::Force2 => Setting::Force2,
        MsaaMode::Force4 => Setting::Force4,
    };
    let Some(samples) = sample_count(target.multisample, target.msaa_downscale, setting) else {
        out.fact(
            site::TARGET_MSAA_UNKNOWN,
            IneligibleReason::TargetMsaa,
            u64::from(target.multisample),
            format!("multisample mode {} has no exact count", target.multisample),
        );
        return 1;
    };
    if samples > 1 && !target.msaa_downscale {
        let stored = StoredGrid::assemble(
            TargetGrid {
                width: target.width,
                height: target.height,
                guest_mode: target.multisample,
                downscale: target.msaa_downscale,
                raw64: false,
                setting,
            },
            draws_anything,
        );
        if let Err(refusal) = stored.judge_cap(MAX_SURFACE_EXTENT) {
            out.fact(
                site::TARGET_MSAA_RAW,
                IneligibleReason::TargetMsaa,
                refusal.detail,
                format!(
                    "raw msaa stored extent {}x{} past surface cap",
                    stored.width, stored.height
                ),
            );
        }
    }
    samples
}

/// Whether this draw's fragment takes the dual-source
/// lowering: the blob has a plan and every gate it names
/// stands zero in the draw's own data.
fn dual_asked(gxp: &GxpRecompile) -> bool {
    let Ok(gates) = vitars_shader::fragment_dual_source_plan(&gxp.fprog) else {
        return false;
    };
    gates.iter().all(|&(source, byte, len)| {
        let range = byte as usize..(byte + u32::from(len)) as usize;
        let bytes = if source == vitars_shader::DUAL_GATE_UNIFORM {
            gxp.frag_sa.get(range)
        } else {
            gxp.frag_mem_windows
                .get(source as usize)
                .and_then(|(_, window)| window.get(range))
        };
        bytes.is_some_and(|bytes| bytes.iter().all(|value| *value == 0))
    })
}

/// The units bound at exactly zero LOD bias alone, as
/// the proven draw-state key spells them for the link.
pub(crate) fn zero_bias_units(gxp: &GxpRecompile) -> u64 {
    let mut zero = 0u64;
    let mut biased = 0u64;
    for bound in gxp.textures.iter() {
        if bound.unit < 64 {
            if bound.lod_bias == 0.0 {
                zero |= 1u64 << bound.unit;
            } else {
                biased |= 1u64 << bound.unit;
            }
        }
    }
    zero & !biased
}

/// The store-window detail word, spelled as the proven
/// gate spells it: the validation class first, then the
/// captured and linked counts, the union span and the
/// windows themselves.
fn store_window_word(
    captured: &[(u32, std::sync::Arc<[u8]>)],
    linked: &[vitars_shader::module::MemWindow],
) -> String {
    let class = if captured.len() != linked.len() {
        "count-mismatch"
    } else if captured.iter().any(|(addr, _)| *addr == 0) {
        "addr-zero"
    } else if captured
        .iter()
        .any(|(addr, bytes)| addr % 4 != 0 || bytes.len() % 4 != 0)
    {
        "unaligned"
    } else if captured
        .iter()
        .zip(linked)
        .any(|((_, bytes), spec)| bytes.len() != spec.bytes as usize)
    {
        "length-mismatch"
    } else {
        "valid-no-mirror"
    };
    let (union, span) = if captured.is_empty() {
        ("none".to_string(), 0)
    } else {
        let lo = captured
            .iter()
            .map(|(addr, _)| u64::from(*addr))
            .min()
            .unwrap_or(0);
        let hi = captured
            .iter()
            .map(|(addr, bytes)| u64::from(*addr) + bytes.len() as u64)
            .max()
            .unwrap_or(0);
        (format!("{lo:#x}..{hi:#x}"), hi - lo)
    };
    let windows: Vec<String> = captured
        .iter()
        .take(8)
        .map(|(addr, bytes)| {
            format!(
                "{addr:#x}+{} a4 {} l4 {}",
                bytes.len(),
                addr % 4,
                bytes.len() % 4
            )
        })
        .collect();
    let linked_bytes: Vec<String> = linked
        .iter()
        .take(8)
        .map(|spec| spec.bytes.to_string())
        .collect();
    format!(
        "store windows class {class} captured {} linked {} union {union} span {span} \
         windows [{}] linked_bytes [{}]",
        captured.len(),
        linked.len(),
        windows.join(" "),
        linked_bytes.join(" ")
    )
}

/// One effective draw's facts at its site ranks. Every
/// family the draw proves is recorded; the verdict keeps
/// the earliest site whole.
#[allow(clippy::too_many_arguments)]
fn extract_draw(
    scene: &RenderScene,
    context: &ExtractionContext,
    depth_only: bool,
    samples: u32,
    base: u32,
    draw: &GxmDraw,
    out: &mut ExtractedFacts,
) {
    let Some(gxp) = draw.gxp.as_ref() else {
        out.fact(
            base,
            IneligibleReason::DrawWithoutGxp,
            u64::from(draw.index_count),
            format!("draw without gxp index_count {}", draw.index_count),
        );
        return;
    };
    let device = context.device();
    if primitive_multiple(gxp.primitive).is_none() {
        out.fact(
            base + 1,
            IneligibleReason::Primitive,
            u64::from(gxp.primitive),
            format!("primitive {:#x}", gxp.primitive),
        );
    }
    if !gxp.frag_store_windows.is_empty() {
        let linked = vitars_shader::store_windows_for_fragment_blob(&gxp.fprog);
        out.fact(
            base + 2,
            IneligibleReason::StoreWindow,
            u64::from(gxp.frag_store_windows[0].0),
            store_window_word(&gxp.frag_store_windows, &linked),
        );
    }
    if primitive_has_faces(gxp.primitive)
        && matches!(draw.space, DrawSpace::Mvp(_))
        && gxp.cull_mode > 2
    {
        out.fact(
            base + 3,
            IneligibleReason::BlendState,
            u64::from(gxp.cull_mode),
            format!("cull mode {}", gxp.cull_mode),
        );
    }
    extract_stencil(context, base + 4, gxp, out);

    let target = scene.target.as_ref();
    let raw64 = target.is_some_and(|target| raw64_color_format(target.format));
    let alpha_single = target.is_some_and(|target| alpha_single_candidate(target.format));
    let asked = dual_asked(gxp);
    let dual_unknown = asked && device.dual_source_blend.is_none() && !raw64;
    let guest_attrs: Vec<(u32, u8, u8)> = gxp
        .attributes
        .iter()
        .map(|attr| (u32::from(attr.reg_index), attr.gxm_format, attr.components))
        .collect();
    let colour_masked_off = if gxp.fragment_program_enabled {
        colour_write_mask(gxp.blend_state[0], true) == 0
    } else {
        true
    };
    let linked = vitars_shader::link_programs_memo_arc(
        &gxp.vprog,
        &gxp.fprog,
        vitars_shader::LinkOptions {
            dual_source: device.dual_source_blend == Some(true) && !raw64 && asked,
            raw_units: 0,
            raw64_output: raw64 && !depth_only,
            dest_multisampled: samples > 1 && vitars_shader::fragment_reads_dest_color(&gxp.fprog),
            guest_attrs,
            colour_output_masked_off: colour_masked_off,
            alpha_to_red: alpha_single && !depth_only,
            zero_bias_units: zero_bias_units(gxp),
            patched_against: (!gxp.fprog_patched_vprog.is_empty())
                .then(|| gxp.fprog_patched_vprog.clone()),
        },
    );
    match linked {
        Err(error) => {
            out.fact(
                base + 5,
                IneligibleReason::LinkFailed,
                0,
                format!("link failed: {error}"),
            );
            // The families the link would have named stand
            // behind its refusal, undecided at their sites.
            for (offset, reason) in [
                (6, IneligibleReason::BlendState),
                (7, IneligibleReason::DestinationBlend),
                (9, IneligibleReason::MemoryWindow),
                (10, IneligibleReason::Attribute),
                (12, IneligibleReason::Texture),
                (13, IneligibleReason::VertexSampler),
                (15, IneligibleReason::ClipFixup),
            ] {
                out.undecided_at(base + offset, reason);
            }
            if gxp
                .textures
                .iter()
                .chain(gxp.vertex_textures.iter())
                .any(|bound| bound.tex.addr_mode_u > 7 || bound.tex.addr_mode_v > 7)
            {
                out.undecided_at(base + 23, IneligibleReason::SamplerState);
            }
        }
        Ok(linked) => extract_linked(
            scene,
            context,
            depth_only,
            samples,
            base,
            draw,
            gxp,
            &linked,
            dual_unknown,
            out,
        ),
    }
    if gxp.vertex_stride == 0 {
        out.fact(
            base + 17,
            IneligibleReason::Attribute,
            0,
            "vertex stride 0".to_string(),
        );
    }
    let index_bytes = if gxp.index_u32 { 4 } else { 2 };
    if gxp.indices.len() != gxp.index_count as usize * index_bytes {
        out.fact(
            base + 19,
            IneligibleReason::Index,
            u64::from(gxp.index_count),
            format!(
                "index bytes {} for index_count {} u32 {}",
                gxp.indices.len(),
                gxp.index_count,
                gxp.index_u32
            ),
        );
    }
    // The clamped-index arm decides whole: a 16-bit index
    // past the captured stream clamps to the zero vertex,
    // which a 16-bit spelling names wherever the stream
    // holds at most 65535 vertices, and past that count
    // every 16-bit index already stands inside the stream.
    if let Some(detail) =
        super::transform::viewport_refusal_detail(gxp.viewport_enable, &gxp.viewport)
    {
        out.fact(
            base + 24,
            IneligibleReason::Viewport,
            detail,
            format!("viewport {:?} enable {}", gxp.viewport, gxp.viewport_enable),
        );
    }
}

/// The linked draw's facts: blend, destination, store and
/// memory windows, attributes, sampler units and counts,
/// the clip assignment, SA ranges and bound textures, at
/// their proven sites.
#[allow(clippy::too_many_arguments)]
fn extract_linked(
    scene: &RenderScene,
    context: &ExtractionContext,
    depth_only: bool,
    samples: u32,
    base: u32,
    draw: &GxmDraw,
    gxp: &GxpRecompile,
    linked: &vitars_shader::LinkedProgram,
    dual_unknown: bool,
    out: &mut ExtractedFacts,
) {
    let device = context.device();
    let target = scene.target.as_ref();
    let raw64 = target.is_some_and(|target| raw64_color_format(target.format));
    let alpha_single = target.is_some_and(|target| alpha_single_candidate(target.format));
    if linked.wgsl.contains("enable f16") {
        match device.shader_float16 {
            Some(false) => out.fact(
                base + 5,
                IneligibleReason::LinkFailed,
                0,
                "linked module enables f16".to_string(),
            ),
            Some(true) => {}
            None => out.undecided_at(base + 5, IneligibleReason::LinkFailed),
        }
    }
    // Blend equation, after the link named any replacement.
    // A dual-source arm the stated device has not answered
    // could replace the equation whole, so an unspellable
    // code beside it stands undecided, never a fact.
    match judge_blend_spellable(
        gxp.blend_state,
        gxp.fragment_program_enabled,
        raw64,
        alpha_single,
        linked.dual_source,
        linked.dest_blend.is_some(),
    ) {
        Ok(()) => {}
        Err(refusal) if dual_unknown => {
            let _ = refusal;
            out.undecided_at(base + 6, IneligibleReason::BlendState);
        }
        Err(refusal) => out.fact(
            base + 6,
            IneligibleReason::BlendState,
            refusal.detail,
            format!("blend state {:?}", gxp.blend_state),
        ),
    }
    let written = if alpha_single {
        alpha_single_write_mask(gxp.blend_state[0], gxp.fragment_program_enabled)
    } else {
        colour_write_mask(gxp.blend_state[0], gxp.fragment_program_enabled)
    };
    let fragment_elided = (depth_only || written == 0)
        && !linked.wgsl.contains("discard")
        && !linked.wgsl.contains("frag_depth")
        && !linked.wgsl.contains("gxp_store_word")
        && !linked.wgsl.contains("gxp_fst");
    if depth_only && linked.reads_dest_color && !fragment_elided {
        if dual_unknown {
            out.undecided_at(base + 7, IneligibleReason::DestinationBlend);
        } else {
            out.fact(
                base + 7,
                IneligibleReason::DestinationBlend,
                u64::from(scene.depth_addr),
                "depth-only draw reads the destination colour".to_string(),
            );
        }
    } else if linked.reads_dest_color && !fragment_elided && !linked.dual_source {
        if samples > 1 {
            match device.sample_rate_shading {
                Some(false) => out.fact(
                    base + 7,
                    IneligibleReason::DestinationBlend,
                    u64::from(samples),
                    "multisampled destination read needs sample-rate shading".to_string(),
                ),
                Some(true) => out.undecided_at(base + 7, IneligibleReason::DestinationBlend),
                None => out.undecided_at(base + 7, IneligibleReason::DestinationBlend),
            }
        } else {
            // The copy or in-place spelling stands on the
            // colour format's features, unstated here.
            out.undecided_at(base + 7, IneligibleReason::DestinationBlend);
        }
    }
    if gxp.frag_store_windows.is_empty() && !linked.fragment_bindings.store_windows.is_empty() {
        out.fact(
            base + 8,
            IneligibleReason::StoreWindow,
            linked.fragment_bindings.store_windows.len() as u64,
            store_window_word(
                &gxp.frag_store_windows,
                &linked.fragment_bindings.store_windows,
            ),
        );
    }
    for (stage, spec, captured) in [
        (
            0usize,
            &linked.vertex_bindings.mem_windows,
            &gxp.mem_windows,
        ),
        (
            1,
            &linked.fragment_bindings.mem_windows,
            &gxp.frag_mem_windows,
        ),
    ] {
        if spec.is_empty() {
            continue;
        }
        if spec.len() != captured.len() {
            out.fact(
                base + 9,
                IneligibleReason::MemoryWindow,
                captured.len() as u64,
                format!(
                    "stage {stage} link declares {} window(s), capture carried {}",
                    spec.len(),
                    captured.len()
                ),
            );
        } else {
            // Overlap against retained surfaces and the
            // block's packing stand behind planning.
            out.undecided_at(base + 20, IneligibleReason::MemoryWindow);
        }
    }
    for attr in &linked.vertex_bindings.attributes {
        if attr.location >= device.max_vertex_input_attributes {
            out.past_limit(
                context,
                base + 10,
                IneligibleReason::Attribute,
                u64::from(attr.location),
                format!(
                    "attribute location {} past device limit {}",
                    attr.location, device.max_vertex_input_attributes
                ),
            );
        }
        if let Some(guest) = gxp
            .attributes
            .iter()
            .find(|guest| u32::from(guest.reg_index) == attr.base_lane)
            && guest.gxm_format > 10
        {
            out.fact(
                base + 10,
                IneligibleReason::Attribute,
                u64::from(guest.gxm_format),
                format!(
                    "attribute format {} at lane {}",
                    guest.gxm_format, attr.base_lane
                ),
            );
        }
    }
    if linked.vertex_bindings.attributes.len() as u32 > device.max_vertex_input_attributes {
        out.past_limit(
            context,
            base + 11,
            IneligibleReason::ResourceLimit,
            linked.vertex_bindings.attributes.len() as u64,
            format!(
                "attributes {} past device limit {}",
                linked.vertex_bindings.attributes.len(),
                device.max_vertex_input_attributes
            ),
        );
    }
    for binding in &linked.fragment_bindings.samplers {
        if binding.raw || (binding.coords >= 3 && !binding.cube) {
            out.fact(
                base + 12,
                IneligibleReason::Texture,
                u64::from(binding.unit),
                format!(
                    "binding unit {} raw {} coords {} cube {}",
                    binding.unit, binding.raw, binding.coords, binding.cube
                ),
            );
        }
    }
    for binding in &linked.vertex_bindings.samplers {
        if binding.raw || (binding.coords >= 3 && !binding.cube) {
            out.fact(
                base + 13,
                IneligibleReason::VertexSampler,
                u64::from(binding.unit),
                format!(
                    "binding unit {} raw {} coords {} cube {}",
                    binding.unit, binding.raw, binding.coords, binding.cube
                ),
            );
        }
    }
    let fragment_samplers = linked.fragment_bindings.samplers.len() as u32;
    let vertex_samplers = linked.vertex_bindings.samplers.len() as u32;
    if fragment_samplers > device.max_per_stage_samplers
        || vertex_samplers > device.max_per_stage_samplers
        || fragment_samplers > device.max_per_stage_sampled_images
        || vertex_samplers > device.max_per_stage_sampled_images
        || fragment_samplers + vertex_samplers > device.max_set_samplers
        || fragment_samplers + vertex_samplers > device.max_set_sampled_images
        || device.max_per_stage_uniform_buffers < 2
        || device.max_set_uniform_buffers < 1
    {
        out.past_limit(
            context,
            base + 14,
            IneligibleReason::ResourceLimit,
            u64::from(fragment_samplers + vertex_samplers),
            format!(
                "samplers fragment {fragment_samplers} vertex {vertex_samplers} \
                 per-stage {} set {}",
                device.max_per_stage_samplers, device.max_set_samplers
            ),
        );
    }
    // The clip assignment the linker spells: the proven
    // fixup wraps the first and leaves a repeated one as
    // written, so only a missing assignment refuses.
    if !linked.wgsl.contains("\n  out.position = ") {
        let count = linked.wgsl.matches("out.position =").count();
        out.fact(
            base + 15,
            IneligibleReason::ClipFixup,
            count as u64,
            format!("clip assignments {count}, none in the linker spelling to wrap"),
        );
    }
    for lanes in [
        linked.vertex_bindings.sa_lane_count,
        linked.fragment_bindings.sa_lane_count,
    ] {
        let range = u64::from(lanes.div_ceil(4)) * 16;
        if range > u64::from(device.max_uniform_buffer_range) {
            out.past_limit(
                context,
                base + 21,
                IneligibleReason::ResourceLimit,
                range,
                format!(
                    "uniform range {range} past device limit {}",
                    device.max_uniform_buffer_range
                ),
            );
        }
    }
    // Bound textures the declared units fetch: an unbound
    // unit binds the zero texel and decides whole; a bound
    // one's face count and extent spell from the
    // descriptor, its retained claim decides where the
    // caller states its store, its format features stand
    // undecided, and an address mode past the guest's
    // eight refuses after the shape.
    for (declared, bound_list) in [
        (&linked.fragment_bindings.samplers, &gxp.textures),
        (&linked.vertex_bindings.samplers, &gxp.vertex_textures),
    ] {
        for binding in declared {
            let Some(bound) = bound_list.iter().find(|bound| bound.unit == binding.unit) else {
                continue;
            };
            let tex = &bound.tex;
            let cube_sampler = binding.cube && binding.coords >= 3;
            let faces_spell = if cube_sampler {
                matches!(tex.faces, 1 | 6)
            } else {
                matches!(tex.faces, 1 | 6)
            };
            if !faces_spell || tex.width == 0 || tex.height == 0 {
                out.fact(
                    base + 22,
                    IneligibleReason::Texture,
                    u64::from(tex.faces),
                    format!(
                        "shape {}x{} faces {} cube_sampler {cube_sampler} format {:#x} texel {:?}",
                        tex.width, tex.height, tex.faces, tex.base_format, tex.texel
                    ),
                );
            } else {
                out.undecided_at(base + 22, IneligibleReason::Texture);
            }
            // The retained claim, where the caller
            // states its store: an unwritten descriptor
            // meeting a retained colour range at its
            // priced guest span refuses whole, after the
            // shape and before the address modes, as the
            // proven shape gate refuses it. A written
            // descriptor is a recycled allocation's own
            // bytes and claims nothing.
            if tex.guest_bytes_unwritten
                && let Some(ranges) = context.retained_colour
            {
                let span = guest_span(&Descriptor {
                    width: tex.width,
                    height: tex.height,
                    faces: tex.faces,
                    seam: tex.texel,
                    gamma: tex.gamma,
                    base_format: tex.base_format,
                    min_filter_linear: tex.min_filter_linear,
                    mag_filter_linear: tex.mag_filter_linear,
                    addr_mode_u: tex.addr_mode_u,
                    addr_mode_v: tex.addr_mode_v,
                    lod_min: tex.lod_min,
                    levels: tex.levels,
                    mip_filter: tex.mip_filter,
                    row_bytes: tex.row_bytes,
                    raw_linear: tex
                        .raw
                        .as_ref()
                        .map(|raw| raw.src_levels.iter().all(|level| !level.swizzled)),
                    guest_bytes_unwritten: tex.guest_bytes_unwritten,
                    guest_mips: tex
                        .guest_mips
                        .as_ref()
                        .map(|mips| (mips.levels, mips.bytes)),
                });
                if ranges.iter().any(|&(addr, bytes)| {
                    u64::from(tex.data_addr) < u64::from(addr).saturating_add(bytes)
                        && u64::from(addr) < u64::from(tex.data_addr).saturating_add(span)
                }) {
                    out.fact(
                        base + 22,
                        IneligibleReason::Texture,
                        u64::from(tex.data_addr),
                        format!(
                            "unwritten retained claim addr {:#x} {}x{}",
                            tex.data_addr, tex.width, tex.height
                        ),
                    );
                }
            }
            if tex.addr_mode_u > 7 || tex.addr_mode_v > 7 {
                out.fact(
                    base + 23,
                    IneligibleReason::SamplerState,
                    u64::from(tex.addr_mode_u.max(tex.addr_mode_v)),
                    format!(
                        "addr modes {} {} format {:#x}",
                        tex.addr_mode_u, tex.addr_mode_v, tex.base_format
                    ),
                );
            }
        }
    }
    let _ = draw;
}

/// Whether a colour format stores a single alpha channel
/// in its red lane: the one-component unsigned and signed
/// formats with the alpha swizzle bit set.
fn alpha_single_candidate(format: u32) -> bool {
    matches!(format & 0xf180_0000, 0x8080_0000 | 0x9080_0000) && format & 0x0010_0000 != 0
}

/// A non-default stencil state needs a stencil attachment:
/// decided only where the caller states the chosen depth
/// format carries one or not.
fn extract_stencil(
    context: &ExtractionContext,
    rank: u32,
    gxp: &GxpRecompile,
    out: &mut ExtractedFacts,
) {
    if stencil_is_default(&gxp.stencil, gxp.two_sided) {
        return;
    }
    match context.depth_has_stencil {
        Some(true) => {}
        Some(false) => out.fact(
            rank,
            IneligibleReason::StencilState,
            u64::from(gxp.stencil[0]),
            format!("stencil state {:#x} needs a stencil plane", gxp.stencil[0]),
        ),
        None => out.undecided_at(rank, IneligibleReason::StencilState),
    }
}

/// Whether raw stencil words are the guest default, always
/// and keep on every face the draw consults, so they need
/// no stencil attachment to reproduce.
fn stencil_is_default(words: &[u32; 14], two_sided: bool) -> bool {
    let face = |offset: usize| {
        (words[offset] >> 25) & 0x7 == 7
            && words[offset + 1..offset + 4].iter().all(|op| op & 0x7 == 0)
    };
    face(0) && (!two_sided || face(7))
}

/// The extent a depth-only pass rasterises at, where the
/// descriptor spells one: no colour target, a named depth
/// surface and a stated extent inside the surface cap.
fn depth_only_extent(scene: &RenderScene) -> Option<(u32, u32)> {
    if scene.target.is_some() || scene.depth_addr == 0 {
        return None;
    }
    let (width, height) = scene.depth_extent?;
    (width != 0 && height != 0 && width <= MAX_SURFACE_EXTENT && height <= MAX_SURFACE_EXTENT)
        .then_some((width, height))
}

/// Whether a draw assembles anything into the scene's
/// extent: at least one whole primitive and a region clip
/// with area there. An unknown primitive or a draw without
/// a shader pair stays effective where it names indices,
/// assembly there is not extraction's to guess, and
/// planning refuses it by name. Without a stated extent
/// only a clip-all draw rasterises nothing.
pub(super) fn draw_effective(draw: &GxmDraw) -> bool {
    let count = draw
        .gxp
        .as_ref()
        .map_or(draw.index_count, |gxp| gxp.index_count);
    count != 0
        && !draw.gxp.as_ref().is_some_and(|gxp| {
            primitive_multiple(gxp.primitive).is_some_and(|multiple| count - count % multiple == 0)
        })
}

pub(super) fn draw_rasterises(draw: &GxmDraw, extent: Option<(u32, u32)>) -> bool {
    if !draw_effective(draw) {
        return false;
    }
    match extent {
        Some((width, height)) => clip_has_area(&draw.region_clip, width, height),
        None => draw.region_clip.mode & 0xc000_0000 != RegionClip::ALL,
    }
}

/// Whether a region clip leaves area in a target: no clip
/// and a rectangle written for another target (its far
/// edge outside this one, inside the surface cap) leave
/// the whole target; clip-all and a rectangle clamped
/// empty leave nothing. A wrapped bound past the cap
/// clamps, as the hardware truncates it.
fn clip_has_area(clip: &RegionClip, width: u32, height: u32) -> bool {
    match clip.mode & 0xc000_0000 {
        RegionClip::NONE => true,
        RegionClip::ALL => false,
        _ if (clip.rect[2] >= width || clip.rect[3] >= height)
            && clip.rect[2] < MAX_SURFACE_EXTENT
            && clip.rect[3] < MAX_SURFACE_EXTENT =>
        {
            true
        }
        _ => clip.rect[0] < width && clip.rect[1] < height,
    }
}

/// Indices in one whole primitive of this family, or
/// `None` where the encoding is unknown. Strips, fans and
/// triangle edges arrive expanded into the index list, so
/// they spell their plain family's multiple.
pub(super) fn primitive_multiple(primitive: u32) -> Option<u32> {
    Some(match primitive {
        0x0400_0000 | 0x1400_0000 => 2,
        0x0800_0000 => 1,
        0x0000_0000 | 0x0c00_0000 | 0x1000_0000 => 3,
        _ => return None,
    })
}

/// Whether this primitive family rasterises faces, so
/// culling applies to it. Lines and points have no faces;
/// an unknown encoding answers as a face family, the gate
/// refusing it before a pipeline builds from it.
fn primitive_has_faces(primitive: u32) -> bool {
    !matches!(primitive, 0x0400_0000 | 0x0800_0000 | 0x1400_0000)
}

#[cfg(test)]
#[path = "facts_test.rs"]
mod tests;
