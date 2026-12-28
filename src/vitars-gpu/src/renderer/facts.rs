//! Fact extraction from a guest scene descriptor, written
//! from zero for the refounded renderer
//! (`docs/vulkan-restructure.md`, restart 2026-12-27).
//!
//! [`extract`] reads one [`RenderScene`] descriptor and
//! derives the [`SceneFacts`] the eligibility judgement
//! reads, each refusing fact carrying the detail word its
//! log record spells: the offending mode, extent, count or
//! address, as the family defines. Facts accumulate whole:
//! extraction never stops at the first refusal, because
//! precedence is the judgement's one list, not the
//! extractor's walk, and a scene refusing under three
//! families carries all three facts with their details.
//!
//! What a descriptor alone cannot decide is named, never
//! guessed. A fact is positive only where the descriptor
//! proves the refusal whatever the link, the device and the
//! retained surfaces later say; a family whose refusal
//! needs one of those stands in
//! [`ExtractedFacts::undecided`] beside the facts, so an
//! absent fact never reads as proof of eligibility. The
//! undecided families are the honest boundary of this
//! slice: shader link and clip fixup, the sampler units a
//! linked module declares (texture, vertex sampler and the
//! sampled half of sampler state), attribute locations the
//! link feeds, device limits and format features, retained
//! depth and colour surfaces, and chain composition where
//! the caller does not state a single scene. Each closes
//! when its wiring slice hands the extractor that state;
//! until then the dual-run gate tallies undecided shapes
//! apart from agreements and differences.
//!
//! Settings the descriptor does not carry arrive in
//! [`ExtractionContext`], stated by the caller, never read
//! from globals here: the anti-aliasing mode, whether a
//! diagnostic knob stands, whether this scene judges alone
//! or inside a chain, and whether the depth format the
//! device chose carries stencil where the caller knows it.
//!
//! Three shader-blob questions are asked of the shared
//! shader crate, only where the answer decides a family
//! from the descriptor: the store and memory windows a
//! program declares against the windows the capture
//! carried, and whether a fragment reads the destination
//! where that read decides destination blend on a
//! depth-only pass or rescues an unspellable blend
//! equation. No program links here and no device is
//! touched; a program whose windows do not resolve refuses
//! at the link, which extraction leaves undecided rather
//! than naming a window family for it.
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
use crate::vulkan::refusal::IneligibleReason;

/// Settings and caller state the descriptor does not carry,
/// stated explicitly so extraction is a pure function of
/// its inputs and a test spells the exact run it judges.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExtractionContext {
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
}

/// The families extraction could not decide from the
/// descriptor and context, as a set over the refusal
/// contract. A family with a positive fact is decided and
/// never stands here; a family absent from both the facts
/// and this set is decided not to refuse.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UndecidedFacts {
    bits: u32,
}

impl UndecidedFacts {
    fn mark(&mut self, reason: IneligibleReason) {
        self.bits |= 1 << reason.index();
    }

    fn clear(&mut self, reason: IneligibleReason) {
        self.bits &= !(1 << reason.index());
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

    /// Every family either set leaves undecided: a chain
    /// is settled only where every scene settles it.
    pub fn union(self, other: Self) -> Self {
        Self {
            bits: self.bits | other.bits,
        }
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

/// One scene's extracted facts and the families extraction
/// left undecided, judged together: the facts alone never
/// prove eligibility while a family stands undecided.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExtractedFacts {
    pub facts: SceneFacts,
    pub undecided: UndecidedFacts,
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

    if scene.target.is_none() && depth_only.is_none() {
        out.facts.no_target = Some(0);
    }
    if let Some(target) = scene.target.as_ref()
        && (target.width == 0
            || target.height == 0
            || target.width > MAX_SURFACE_EXTENT
            || target.height > MAX_SURFACE_EXTENT)
    {
        out.facts.resource_limit = Some(u64::from(target.width.max(target.height)));
    }
    if scene.draws.len() > (u32::MAX / 4) as usize && out.facts.resource_limit.is_none() {
        out.facts.resource_limit = Some(scene.draws.len() as u64);
    }
    if out.facts.resource_limit.is_none() && (scene.target.is_some() || draws_anything) {
        // Device extent, format features and cache bounds
        // refuse past limits the descriptor does not state.
        out.undecided.mark(IneligibleReason::ResourceLimit);
    }
    if context.diagnostic_knob && draws_anything {
        out.facts.diagnostic_knob = Some(1);
    }
    extract_target_msaa(
        scene,
        context,
        depth_only.is_some(),
        draws_anything,
        &mut out,
    );
    if scene.depth_addr != 0 || scene.stencil_addr != 0 || scene.zls_control & 0x6 != 0 {
        // A depth hand-off copies through the depth format
        // where a retained surface serves it: the device's
        // transfer features and the retained store decide.
        out.undecided.mark(IneligibleReason::DepthLoad);
    }
    if !context.single_scene {
        out.undecided.mark(IneligibleReason::ChainShape);
    }

    for draw in scene
        .draws
        .iter()
        .filter(|draw| draw_rasterises(draw, extent))
    {
        extract_draw(scene, context, depth_only.is_some(), draw, &mut out);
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

/// The target multisample judgement: an unknown guest mode
/// and a raw stored grid past the surface cap refuse from
/// the descriptor; a multisample count the device must
/// attach, sample and transfer at stays undecided. A scene
/// drawing nothing is its clear at one sample, a depth-only
/// pass captures no count and a raw64 surface rasterises
/// single-sample, so none of those refuses here.
fn extract_target_msaa(
    scene: &RenderScene,
    context: &ExtractionContext,
    depth_only: bool,
    draws_anything: bool,
    out: &mut ExtractedFacts,
) {
    let Some(target) = scene.target.as_ref() else {
        return;
    };
    if !draws_anything || depth_only || raw64_color_format(target.format) {
        return;
    }
    let setting = match context.msaa_mode {
        MsaaMode::Native => Setting::Native,
        MsaaMode::Off => Setting::Off,
        MsaaMode::Force2 => Setting::Force2,
        MsaaMode::Force4 => Setting::Force4,
    };
    let Some(samples) = sample_count(target.multisample, target.msaa_downscale, setting) else {
        out.facts.target_msaa = Some(u64::from(target.multisample));
        return;
    };
    if samples > 1 {
        out.undecided.mark(IneligibleReason::TargetMsaa);
        // A surface storing raw samples keeps its sample
        // grid in guest memory: past the surface cap that
        // grid is an extent no attachment spells.
        if !target.msaa_downscale {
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
                out.facts.target_msaa = Some(refusal.detail);
            }
        }
    }
}

/// One effective draw's facts. Every family the draw proves
/// is recorded; the first draw proving a family spells its
/// detail, in guest order.
fn extract_draw(
    scene: &RenderScene,
    context: &ExtractionContext,
    depth_only: bool,
    draw: &GxmDraw,
    out: &mut ExtractedFacts,
) {
    let Some(gxp) = draw.gxp.as_ref() else {
        set_first(&mut out.facts.draw_without_gxp, u64::from(draw.index_count));
        return;
    };
    // The link decides these, and extraction does not link.
    for reason in [
        IneligibleReason::LinkFailed,
        IneligibleReason::ClipFixup,
        IneligibleReason::Texture,
        IneligibleReason::VertexSampler,
        IneligibleReason::Attribute,
        IneligibleReason::DestinationBlend,
    ] {
        out.undecided.mark(reason);
    }
    if primitive_multiple(gxp.primitive).is_none() {
        set_first(&mut out.facts.primitive, u64::from(gxp.primitive));
    }
    extract_store_window(gxp, out);
    extract_blend(scene, draw, gxp, out);
    extract_stencil(context, gxp, out);
    if depth_only
        && gxp.fragment_program_enabled
        && vitars_shader::fragment_reads_dest_color(&gxp.fprog)
        && (vitars_shader::fragment_uses_discard(&gxp.fprog)
            || vitars_shader::fragment_replaces_depth(&gxp.fprog)
            || !gxp.frag_store_windows.is_empty()
            || !vitars_shader::store_windows_for_fragment_blob(&gxp.fprog).is_empty())
    {
        // A pure destination read elides where no colour
        // lands; one whose fragment can discard, replace
        // depth or store cannot, and no colour attachment
        // stands for its read to name.
        set_first(
            &mut out.facts.destination_blend,
            u64::from(scene.depth_addr),
        );
    }
    extract_memory_window(gxp, out);
    if gxp.vertex_stride == 0 {
        set_first(&mut out.facts.attribute, 0);
    }
    let index_bytes = if gxp.index_u32 { 4 } else { 2 };
    if gxp.indices.len() != gxp.index_count as usize * index_bytes {
        set_first(&mut out.facts.index, u64::from(gxp.index_count));
    } else if !gxp.index_u32
        && gxp.vertex_stride != 0
        && gxp.vertices.len() / gxp.vertex_stride as usize > u16::MAX as usize
    {
        // A clamped index past the captured stream needs a
        // zero vertex the 16-bit spelling cannot name;
        // whether any index clamps is the index values' to
        // say, and extraction does not scan them.
        out.undecided.mark(IneligibleReason::Index);
    }
    // A bound texture's address modes refuse only where a
    // linked unit samples it, which extraction cannot see;
    // spellable modes on every binding decide the family.
    if gxp
        .textures
        .iter()
        .chain(gxp.vertex_textures.iter())
        .any(|bound| bound.tex.addr_mode_u > 7 || bound.tex.addr_mode_v > 7)
    {
        out.undecided.mark(IneligibleReason::SamplerState);
    }
    if let Some(detail) =
        super::transform::viewport_refusal_detail(gxp.viewport_enable, &gxp.viewport)
    {
        set_first(&mut out.facts.viewport, detail);
    }
}

/// Store windows refuse whole: no mirror exists on this
/// path, so a captured window, or a window the fragment
/// blob declares the capture missed, is the fact. The
/// detail names the first captured address, or the
/// declared count where the capture carried none.
fn extract_store_window(gxp: &GxpRecompile, out: &mut ExtractedFacts) {
    if let Some((addr, _)) = gxp.frag_store_windows.first() {
        set_first(&mut out.facts.store_window, u64::from(*addr));
        return;
    }
    let declared = vitars_shader::store_windows_for_fragment_blob(&gxp.fprog);
    if !declared.is_empty() {
        set_first(&mut out.facts.store_window, declared.len() as u64);
    }
}

/// Blend state from the descriptor: an unknown cull mode on
/// a facing draw, and a blend equation with no exact
/// spelling where the pipeline blends with it. A fragment
/// reading the destination may blend through a lowering
/// that replaces the guest equations, so an unspellable
/// equation beside a destination read stays undecided, as
/// does one on a single-channel alpha surface, whose
/// stored channel blends through the alpha equation alone
/// under a setting the descriptor does not state.
fn extract_blend(
    scene: &RenderScene,
    draw: &GxmDraw,
    gxp: &GxpRecompile,
    out: &mut ExtractedFacts,
) {
    if primitive_has_faces(gxp.primitive)
        && matches!(draw.space, DrawSpace::Mvp(_))
        && gxp.cull_mode > 2
    {
        set_first(&mut out.facts.blend_state, u64::from(gxp.cull_mode));
        return;
    }
    let Some(target) = scene.target.as_ref() else {
        // A depth-only pass still judges the blend equation
        // before the destination read, and whether a
        // lowering replaces it is the link's to say.
        if gxp.fragment_program_enabled && unspellable_blend_code(gxp.blend_state).is_some() {
            out.undecided.mark(IneligibleReason::BlendState);
        }
        return;
    };
    if raw64_color_format(target.format) || !gxp.fragment_program_enabled {
        return;
    }
    let Some(code) = unspellable_blend_code(gxp.blend_state) else {
        return;
    };
    if alpha_single_candidate(target.format) || vitars_shader::fragment_reads_dest_color(&gxp.fprog)
    {
        out.undecided.mark(IneligibleReason::BlendState);
    } else {
        set_first(&mut out.facts.blend_state, u64::from(code));
    }
}

/// The first blend code with no exact spelling in an
/// equation the write mask uses, or `None` where every
/// used equation spells. The mask names alpha, red, green
/// and blue in bits 0 to 3; a function of none replaces
/// its component and a min or max takes its operands
/// unscaled, so their factors refuse nothing; in the alpha
/// equation the saturate factors spell one exact.
fn unspellable_blend_code(state: [u8; 7]) -> Option<u8> {
    let [
        mask,
        colour_func,
        alpha_func,
        colour_src,
        colour_dst,
        alpha_src,
        alpha_dst,
    ] = state;
    let equation = |func: u8, src: u8, dst: u8, alpha: bool| -> Option<u8> {
        match func {
            0 => None,
            1..=3 => [src, dst]
                .into_iter()
                .find(|code| *code > 10 && !(alpha && *code == 11)),
            4 | 5 => None,
            other => Some(other),
        }
    };
    if mask & 0xe != 0
        && let Some(code) = equation(colour_func, colour_src, colour_dst, false)
    {
        return Some(code);
    }
    if mask & 0x1 != 0 {
        return equation(alpha_func, alpha_src, alpha_dst, true);
    }
    None
}

/// Whether a colour format may store a single alpha
/// channel in its red lane: the one-component unsigned and
/// signed formats with the alpha swizzle bit set.
fn alpha_single_candidate(format: u32) -> bool {
    matches!(format & 0xf180_0000, 0x8080_0000 | 0x9080_0000) && format & 0x0010_0000 != 0
}

/// A non-default stencil state needs a stencil attachment:
/// decided only where the caller states the chosen depth
/// format carries one or not.
fn extract_stencil(context: &ExtractionContext, gxp: &GxpRecompile, out: &mut ExtractedFacts) {
    if stencil_is_default(&gxp.stencil, gxp.two_sided) {
        return;
    }
    match context.depth_has_stencil {
        Some(true) => {}
        Some(false) => set_first(&mut out.facts.stencil_state, u64::from(gxp.stencil[0])),
        None => out.undecided.mark(IneligibleReason::StencilState),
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

/// Memory windows: a stage whose program declares windows
/// the capture did not carry in the same count cannot
/// bind exactly. Windows the capture carried beyond the
/// declaration are not read. A matching count still leaves
/// the own-surface overlap, packing and device range
/// judgements to planning, so the family stays undecided
/// wherever a declared window binds.
fn extract_memory_window(gxp: &GxpRecompile, out: &mut ExtractedFacts) {
    let stages = [
        (
            vitars_shader::mem_windows_for_vertex_blob(&gxp.vprog).len(),
            gxp.mem_windows.len(),
        ),
        (
            vitars_shader::mem_windows_for_fragment_blob(&gxp.fprog).len(),
            gxp.frag_mem_windows.len(),
        ),
    ];
    for (declared, captured) in stages {
        if declared == 0 {
            continue;
        }
        if declared != captured {
            set_first(&mut out.facts.memory_window, captured as u64);
            return;
        }
        out.undecided.mark(IneligibleReason::MemoryWindow);
    }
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

/// Record a family's detail from the first draw proving
/// it, in guest order.
fn set_first(slot: &mut Option<u64>, detail: u64) {
    if slot.is_none() {
        *slot = Some(detail);
    }
}

#[cfg(test)]
#[path = "facts_test.rs"]
mod tests;
