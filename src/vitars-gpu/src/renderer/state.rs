//! Depth, stencil and blend state, written from zero for
//! the refounded renderer (`docs/vulkan-restructure.md`,
//! restart 2026-12-27).
//!
//! One place spells how a draw's fixed-function state and
//! a scene's depth attachment reach Vulkan:
//!
//! - translation is tables: guest compare, stencil, blend
//!   factor and function codes name their Vulkan spelling
//!   in one row each. A code with no exact spelling
//!   refuses by family only where the pipeline evaluates
//!   it: an equation no written channel blends with, a
//!   min/max equation's unscaled operands, and the alpha
//!   equation's saturate factors refuse nothing;
//! - judgement order is the proven one: unknown cull on a
//!   facing draw, then non-default stencil with no plane
//!   to land on, then the blend equation once the link
//!   names any replacement. Dual-source wins over a
//!   recovered destination blend, which wins over the
//!   guest equations; a single-channel alpha target then
//!   respells destination alpha as the stored channel;
//! - depth disables whole where it can neither reject nor
//!   store, bias rides only under a live test on faces,
//!   two-sided stencil binds the spelled back face and
//!   references stay dynamic, and depth clamp is judged
//!   once with the shader arm (`shader::DepthClamp`),
//!   never spelled in both places;
//! - the depth attachment judges at scene scope: format
//!   preference follows stencil need, float depth alone
//!   where nothing touches stencil, and the load/store
//!   verdicts name the hand-off, its attachment
//!   operations and its refusals. No reader at all is
//!   depthless: no attachment stands.
//!
//! Not yet, named: guest draws do not record through it
//! (pipeline creation and retained surfaces are later
//! slices) and no Vulkan handles live here; the caller
//! spells [`JudgedState`] and [`DepthAttachment`] into
//! its create infos.

use super::shader::DepthClamp;
use super::vertex::{Refusal, refuse};
use crate::vulkan::refusal::IneligibleReason;

/// One compare function, guest and Vulkan sharing the
/// order. `word` is the Vulkan value the pipeline key
/// bakes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CompareOp {
    Never,
    Less,
    Equal,
    LessOrEqual,
    Greater,
    NotEqual,
    GreaterOrEqual,
    Always,
}

const COMPARE_TABLE: [CompareOp; 8] = [
    CompareOp::Never,
    CompareOp::Less,
    CompareOp::Equal,
    CompareOp::LessOrEqual,
    CompareOp::Greater,
    CompareOp::NotEqual,
    CompareOp::GreaterOrEqual,
    CompareOp::Always,
];

impl CompareOp {
    pub fn word(self) -> u32 {
        self as u32
    }
}

/// The compare spelling of one guest code: depth bits
/// 24:22 and stencil bits 27:25 share it, so the caller
/// shifts its field down and the low three bits decide.
pub fn compare_op(code: u32) -> CompareOp {
    COMPARE_TABLE[(code & 0x7) as usize]
}

/// One stencil operation, guest and Vulkan sharing the
/// order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StencilOp {
    Keep,
    Zero,
    Replace,
    IncrementAndClamp,
    DecrementAndClamp,
    Invert,
    IncrementAndWrap,
    DecrementAndWrap,
}

const STENCIL_OP_TABLE: [StencilOp; 8] = [
    StencilOp::Keep,
    StencilOp::Zero,
    StencilOp::Replace,
    StencilOp::IncrementAndClamp,
    StencilOp::DecrementAndClamp,
    StencilOp::Invert,
    StencilOp::IncrementAndWrap,
    StencilOp::DecrementAndWrap,
];

impl StencilOp {
    pub fn word(self) -> u32 {
        self as u32
    }
}

pub fn stencil_op(code: u32) -> StencilOp {
    STENCIL_OP_TABLE[(code & 0x7) as usize]
}

/// One face's baked stencil state. The reference stands
/// here as creation spells it and again as dynamic state
/// at record time; the canonical key drops it, because
/// the dynamic spelling is the one that binds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StencilFace {
    pub fail: StencilOp,
    pub pass: StencilOp,
    pub depth_fail: StencilOp,
    pub compare: CompareOp,
    pub compare_mask: u32,
    pub write_mask: u32,
    pub reference: u32,
}

/// The face one seven-word guest block spells: compare
/// in the first word's bits 27:25, the fail, depth-fail
/// and pass operations, then compare mask, write mask
/// and reference, each a byte.
pub fn stencil_face(words: &[u32; 14], offset: usize) -> StencilFace {
    StencilFace {
        fail: stencil_op(words[offset + 1]),
        pass: stencil_op(words[offset + 3]),
        depth_fail: stencil_op(words[offset + 2]),
        compare: compare_op(words[offset] >> 25),
        compare_mask: words[offset + 4] & 0xff,
        write_mask: words[offset + 5] & 0xff,
        reference: words[offset + 6] & 0xff,
    }
}

/// Whether the guest stencil words are the default
/// (always, keep) on every face the draw consults, so
/// no stencil attachment is needed to reproduce them
/// and the test disables whole.
pub fn stencil_is_default(words: &[u32; 14], two_sided: bool) -> bool {
    let face = |offset: usize| {
        (words[offset] >> 25) & 0x7 == 7
            && words[offset + 1..offset + 4].iter().all(|op| op & 0x7 == 0)
    };
    face(0) && (!two_sided || face(7))
}

/// One blend factor as the pipeline spells it. `word`
/// is the Vulkan value, whose order is not the guest's.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BlendFactor {
    Zero = 0,
    One = 1,
    SrcColour = 2,
    OneMinusSrcColour = 3,
    DstColour = 4,
    OneMinusDstColour = 5,
    SrcAlpha = 6,
    OneMinusSrcAlpha = 7,
    DstAlpha = 8,
    OneMinusDstAlpha = 9,
    SrcAlphaSaturate = 14,
    Src1Colour = 15,
    Src1Alpha = 17,
}

impl BlendFactor {
    pub fn word(self) -> u32 {
        self as u32
    }
}

/// The guest blend factors with an exact spelling, by
/// guest code. Code 11 (destination alpha saturate) has
/// none in the colour equation and refuses there rather
/// than approximating; in the alpha equation its alpha
/// component is one, as code 10's is, so both spell one
/// exact there.
pub fn blend_factor(code: u8, alpha: bool) -> Option<BlendFactor> {
    if alpha && matches!(code, 10 | 11) {
        return Some(BlendFactor::One);
    }
    Some(match code {
        0 => BlendFactor::Zero,
        1 => BlendFactor::One,
        2 => BlendFactor::SrcColour,
        3 => BlendFactor::OneMinusSrcColour,
        4 => BlendFactor::SrcAlpha,
        5 => BlendFactor::OneMinusSrcAlpha,
        6 => BlendFactor::DstColour,
        7 => BlendFactor::OneMinusDstColour,
        8 => BlendFactor::DstAlpha,
        9 => BlendFactor::OneMinusDstAlpha,
        10 => BlendFactor::SrcAlphaSaturate,
        _ => return None,
    })
}

/// One blend operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BlendOp {
    Add,
    Subtract,
    ReverseSubtract,
    Min,
    Max,
}

impl BlendOp {
    pub fn word(self) -> u32 {
        self as u32
    }
}

/// One judged blend equation: source factor, destination
/// factor, operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BlendEquation {
    pub src: BlendFactor,
    pub dst: BlendFactor,
    pub op: BlendOp,
}

impl BlendEquation {
    /// Replace: the source stands, the destination is
    /// discarded, spelled as the blend unit's identity
    /// so an unused equation needs no second spelling.
    pub const REPLACE: Self = Self {
        src: BlendFactor::One,
        dst: BlendFactor::Zero,
        op: BlendOp::Add,
    };
}

/// One guest blend component, or `None` where it has no
/// exact spelling. Function none replaces; min and max
/// take their operands unscaled, so their guest factors
/// are never read; an unknown function refuses rather
/// than defaulting to add.
pub fn blend_component(func: u8, src: u8, dst: u8, alpha: bool) -> Option<BlendEquation> {
    let op = match func {
        0 => return Some(BlendEquation::REPLACE),
        1 => BlendOp::Add,
        2 => BlendOp::Subtract,
        3 => BlendOp::ReverseSubtract,
        4 => BlendOp::Min,
        5 => BlendOp::Max,
        _ => return None,
    };
    let (src, dst) = if matches!(func, 4 | 5) {
        (1, 1)
    } else {
        (src, dst)
    };
    Some(BlendEquation {
        src: blend_factor(src, alpha)?,
        dst: blend_factor(dst, alpha)?,
        op,
    })
}

/// The colour kind one guest surface rasterises into:
/// byte colour, gamma byte colour, half float, or the
/// 64-bit pair as raw words. Blend verdicts read it:
/// raw words never blend, and a float destination can
/// hold infinity, where replace and one/zero blending
/// need not agree.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ColourKind {
    Unorm8,
    Srgb8,
    Float16,
    Raw64,
}

impl ColourKind {
    /// The Vulkan format word the pipeline key bakes.
    pub fn format_word(self) -> u32 {
        match self {
            ColourKind::Unorm8 => 37,
            ColourKind::Srgb8 => 43,
            ColourKind::Float16 => 97,
            ColourKind::Raw64 => 101,
        }
    }

    pub fn is_raw64(self) -> bool {
        self == ColourKind::Raw64
    }

    /// Attachment bytes a texel: the byte kinds store
    /// four lanes, float and raw words eight.
    pub fn bytes(self) -> u64 {
        match self {
            ColourKind::Unorm8 | ColourKind::Srgb8 => 4,
            ColourKind::Float16 | ColourKind::Raw64 => 8,
        }
    }
}

/// The guest colour write mask as Vulkan component bits
/// (red 1, green 2, blue 4, alpha 8): guest bit 0 is
/// alpha, then red, green, blue. A disabled fragment
/// program writes no channel.
pub fn colour_write_mask(mask: u8, fragment_enabled: bool) -> u32 {
    if !fragment_enabled {
        return 0;
    }
    let mut out = 0;
    if mask & 0x2 != 0 {
        out |= 0x1;
    }
    if mask & 0x4 != 0 {
        out |= 0x2;
    }
    if mask & 0x8 != 0 {
        out |= 0x4;
    }
    if mask & 0x1 != 0 {
        out |= 0x8;
    }
    out
}

/// The write mask of a single-channel alpha target: the
/// stored alpha lives in the host red channel, written
/// only where the guest alpha bit stands.
pub fn alpha_single_write_mask(mask: u8, fragment_enabled: bool) -> u32 {
    if colour_write_mask(mask, fragment_enabled) & 0x8 != 0 {
        0x1
    } else {
        0
    }
}

/// The write mask one target spelling stands: the
/// single-channel alpha target's red lane alone, a
/// float target storing no alpha lane with that lane
/// masked off whole - its alpha stands one from the
/// clear or seed that started the attachment, and no
/// draw writes it down - and the guest mask plain
/// everywhere else.
pub fn target_write_mask(
    mask: u8,
    fragment_enabled: bool,
    alpha_single: bool,
    alpha_fix: bool,
) -> u32 {
    if alpha_single {
        alpha_single_write_mask(mask, fragment_enabled)
    } else if alpha_fix {
        colour_write_mask(mask, fragment_enabled) & !0x8
    } else {
        colour_write_mask(mask, fragment_enabled)
    }
}

/// Which guest equations a pipeline blends with,
/// `(colour, alpha)`: neither where a dual-source or
/// recovered destination blend replaces both, blending
/// is disabled on raw words, or no channel is written;
/// the alpha equation alone on a single-channel alpha
/// target, whose stored channel it blends, and never
/// on a float target storing no alpha lane, whose
/// alpha no draw writes; otherwise each equation only
/// where its channels are written. An equation outside
/// this is never evaluated, so an unspellable code in
/// it refuses nothing.
pub fn equations_used(
    mask: u8,
    fragment_enabled: bool,
    raw64: bool,
    alpha_single: bool,
    alpha_fix: bool,
    dual_source: bool,
    dest_blend: bool,
) -> (bool, bool) {
    if raw64 || dual_source || dest_blend {
        return (false, false);
    }
    if alpha_single {
        return (false, alpha_single_write_mask(mask, fragment_enabled) != 0);
    }
    let written = target_write_mask(mask, fragment_enabled, false, alpha_fix);
    (written & 0x7 != 0, written & 0x8 != 0)
}

/// The first guest code with no exact spelling in an
/// equation the pipeline blends with, colour before
/// alpha, or `None` where every used equation spells.
/// The detail word a blend refusal carries.
fn unspellable_code(blend_state: [u8; 7], used: (bool, bool)) -> Option<u8> {
    let (colour_used, alpha_used) = used;
    let equation = |used: bool, func: u8, src: u8, dst: u8, alpha: bool| -> Option<u8> {
        if !used {
            return None;
        }
        match func {
            0 | 4 | 5 => None,
            1..=3 => [src, dst]
                .into_iter()
                .find(|code| blend_factor(*code, alpha).is_none()),
            other => Some(other),
        }
    };
    equation(
        colour_used,
        blend_state[1],
        blend_state[3],
        blend_state[4],
        false,
    )
    .or_else(|| {
        equation(
            alpha_used,
            blend_state[2],
            blend_state[5],
            blend_state[6],
            true,
        )
    })
}

/// Judge the guest blend state spellable whole, once,
/// after the link has named any replacement blend: only
/// an equation the pipeline blends with can refuse, as
/// `BlendState` carrying the first unspellable code.
pub fn judge_blend_spellable(
    blend_state: [u8; 7],
    fragment_enabled: bool,
    raw64: bool,
    alpha_single: bool,
    alpha_fix: bool,
    dual_source: bool,
    dest_blend: bool,
) -> Result<(), Refusal> {
    let used = equations_used(
        blend_state[0],
        fragment_enabled,
        raw64,
        alpha_single,
        alpha_fix,
        dual_source,
        dest_blend,
    );
    match unspellable_code(blend_state, used) {
        Some(code) => Err(refuse(IneligibleReason::BlendState, u64::from(code))),
        None => Ok(()),
    }
}

/// One coefficient of a recovered destination blend, as
/// the linker spells it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DestFactor {
    Zero,
    One,
    Src,
    SrcAlpha,
    OneMinusSrcAlpha,
}

impl DestFactor {
    pub fn factor(self) -> BlendFactor {
        match self {
            DestFactor::Zero => BlendFactor::Zero,
            DestFactor::One => BlendFactor::One,
            DestFactor::Src => BlendFactor::SrcColour,
            DestFactor::SrcAlpha => BlendFactor::SrcAlpha,
            DestFactor::OneMinusSrcAlpha => BlendFactor::OneMinusSrcAlpha,
        }
    }

    fn is_replace(self, dst: DestFactor) -> bool {
        self == DestFactor::One && dst == DestFactor::Zero
    }
}

/// One recovered destination term: `src * src_factor +
/// dst * dst_factor`, always added.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DestTerm {
    pub src: DestFactor,
    pub dst: DestFactor,
}

impl DestTerm {
    fn equation(self) -> BlendEquation {
        BlendEquation {
            src: self.src.factor(),
            dst: self.dst.factor(),
            op: BlendOp::Add,
        }
    }
}

/// A destination blend the linker recovered from the
/// fragment's own arithmetic, colour and alpha terms.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DestBlend {
    pub colour: DestTerm,
    pub alpha: DestTerm,
}

/// Whether the blend unit does any work: a dual-source
/// lowering blends `G + dst * F`, a recovered blend
/// blends unless both terms replace, and a guest
/// equation blends unless it is none or, on a target
/// whose destination is finite, add or subtract
/// one/zero spelling replace. Raw words never blend,
/// and no written channel blends nothing. Where nothing
/// blends the unit disables whole instead of reading
/// the destination tile back for an identity equation,
/// as most opaque draws ask.
pub fn blend_needed(
    blend_state: [u8; 7],
    fragment_enabled: bool,
    colour: ColourKind,
    alpha_single: bool,
    alpha_fix: bool,
    dual_source: bool,
    dest_blend: Option<DestBlend>,
) -> bool {
    let written = target_write_mask(blend_state[0], fragment_enabled, alpha_single, alpha_fix);
    let used = equations_used(
        blend_state[0],
        fragment_enabled,
        colour.is_raw64(),
        alpha_single,
        alpha_fix,
        dual_source,
        dest_blend.is_some(),
    );
    blend_needed_judged(
        blend_state,
        colour,
        written,
        used,
        alpha_fix,
        dual_source,
        dest_blend,
    )
}

/// [`blend_needed`] over facts the caller already
/// judged: the written mask and the equations used,
/// spelled once a draw in `judge_state`.
fn blend_needed_judged(
    blend_state: [u8; 7],
    colour: ColourKind,
    written: u32,
    used: (bool, bool),
    alpha_fix: bool,
    dual_source: bool,
    dest_blend: Option<DestBlend>,
) -> bool {
    if colour.is_raw64() {
        return false;
    }
    if written == 0 {
        return false;
    }
    if dual_source {
        return true;
    }
    if let Some(blend) = dest_blend {
        // A target storing no alpha lane blends its
        // colour term alone: the alpha term writes
        // nowhere, so a replacing colour term stands
        // the unit disabled whole.
        return !(blend.colour.src.is_replace(blend.colour.dst)
            && (alpha_fix || blend.alpha.src.is_replace(blend.alpha.dst)));
    }
    // No replacement stands here, so the used pair is
    // the guest equations' own.
    let (colour_used, alpha_used) = used;
    let equation_needed = |used: bool, func: u8, src: u8, dst: u8, alpha: bool| {
        if !used || func == 0 {
            return false;
        }
        // A saturate factor's alpha component is one, so
        // the alpha equation's replace spelling names it
        // as source one.
        let src = if alpha && matches!(src, 10 | 11) {
            1
        } else {
            src
        };
        !(colour != ColourKind::Float16 && matches!(func, 1 | 2) && src == 1 && dst == 0)
    };
    equation_needed(
        colour_used,
        blend_state[1],
        blend_state[3],
        blend_state[4],
        false,
    ) || equation_needed(
        alpha_used,
        blend_state[2],
        blend_state[5],
        blend_state[6],
        true,
    )
}

/// Whether this primitive family rasterises faces, so
/// culling and depth bias apply. Lines and points have
/// no faces; an unknown encoding answers as a face
/// family, the gate refusing it before a pipeline
/// builds from it.
pub fn primitive_has_faces(primitive: u32) -> bool {
    !matches!(primitive, 0x0400_0000 | 0x0800_0000 | 0x1400_0000)
}

/// One cull spelling as Vulkan flags. Front is
/// counter-clockwise in every pipeline: the clip
/// fixup's Y flip already reverses winding before the
/// positive-height viewport, so guest CW discards the
/// back face and guest CCW the front, and the stencil
/// faces keep the same sense.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CullMode {
    None,
    Front,
    Back,
}

impl CullMode {
    pub fn word(self) -> u32 {
        self as u32
    }
}

/// Judge one effective cull mode: lines and points cull
/// nothing whatever mode stands, an unknown mode on a
/// facing draw refuses as `BlendState` rather than
/// drawing both windings.
pub fn judge_cull(mode: u32, has_faces: bool) -> Result<CullMode, Refusal> {
    if !has_faces {
        return Ok(CullMode::None);
    }
    match mode {
        0 => Ok(CullMode::None),
        1 => Ok(CullMode::Back),
        2 => Ok(CullMode::Front),
        other => Err(refuse(IneligibleReason::BlendState, u64::from(other))),
    }
}

/// Whether a draw's depth state needs the test itself:
/// a write lands only through a passing test, and every
/// function but always can reject. Always with no write
/// passes every fragment and stores nothing, so the
/// pipeline disables the test whole; the stencil test
/// beside it is independent.
pub fn depth_test_needed(depth_func: u32, depth_write: bool) -> bool {
    depth_write || (depth_func >> 22) & 0x7 != 7
}

/// The depth format one scene attachment takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DepthFormat {
    D16 = 124,
    D32 = 126,
    D24S8 = 129,
    D32S8 = 130,
}

impl DepthFormat {
    pub fn word(self) -> u32 {
        self as u32
    }

    /// The format one retained key's word names, where
    /// it names a format this renderer chooses.
    pub fn from_word(word: u32) -> Option<Self> {
        match word {
            124 => Some(DepthFormat::D16),
            126 => Some(DepthFormat::D32),
            129 => Some(DepthFormat::D24S8),
            130 => Some(DepthFormat::D32S8),
            _ => None,
        }
    }

    pub fn has_stencil(self) -> bool {
        matches!(self, DepthFormat::D32S8 | DepthFormat::D24S8)
    }

    /// Attachment aspect bits, depth 2 and stencil 4 as
    /// Vulkan spells them.
    pub fn aspect_word(self) -> u32 {
        if self.has_stencil() { 0x2 | 0x4 } else { 0x2 }
    }
}

/// Choose the depth format whole: where stencil must
/// land, a stencil-capable format first; where nothing
/// touches stencil, float depth alone first, its values
/// the depth-stencil format's own at half the texel and
/// no stencil plane cleared, loaded or stored. `offered`
/// answers whether a format carries the depth-stencil
/// attachment feature at the scene's sample count; a
/// format that stops at one sample is not offered to a
/// multisampled pass, so the next spelling that carries
/// the count stands, and none offered refuses by the
/// caller's family rather than rasterising at a count
/// the target did not name.
pub fn choose_depth_format(
    stencil_needed: bool,
    offered: impl Fn(DepthFormat) -> bool,
) -> Option<DepthFormat> {
    let preferred = if stencil_needed {
        [
            DepthFormat::D32S8,
            DepthFormat::D24S8,
            DepthFormat::D32,
            DepthFormat::D16,
        ]
    } else {
        [
            DepthFormat::D32,
            DepthFormat::D32S8,
            DepthFormat::D24S8,
            DepthFormat::D16,
        ]
    };
    preferred.into_iter().find(|format| offered(*format))
}

/// Whether a retained depth surface may carry sampled
/// usage at `samples`: the format samples, and sampled
/// usage itself carries the count. `counts` is the
/// sample-count mask the image query answered, bit per
/// count, or `None` where the query refused the usage
/// whole. A format sampling only single-sample must not
/// gain sampled usage on a multisampled image, however
/// it attaches.
pub fn sampled_counts_carry(sampled_feature: bool, counts: Option<u32>, samples: u32) -> bool {
    // A count outside the guest's spellings names the
    // single-sample flag, as the sample spelling does.
    let bit = match samples {
        2 => 1 << 2,
        4 => 1 << 4,
        _ => 1 << 1,
    };
    sampled_feature && (samples == 1 || counts.is_some_and(|counts| counts & bit != 0))
}

/// One draw's fixed-function state as the guest states
/// it: blend mask and equations, fragment enable, depth
/// write, function and bias, the effective cull mode
/// (zero off MVP space, where facing means nothing),
/// primitive, and the stencil words with their
/// two-sided spelling.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GuestState {
    pub blend_state: [u8; 7],
    pub fragment_enabled: bool,
    pub depth_write: bool,
    pub depth_func: u32,
    pub depth_bias: (i32, i32),
    pub cull_mode: u32,
    pub primitive: u32,
    pub stencil: [u32; 14],
    pub two_sided: bool,
}

/// The scene and device facts one draw's state judges
/// against, decided once a scene: colour kind and its
/// single-channel spelling, the chosen depth format,
/// whether the pass is depth-only or depthless, the
/// replacement blends the link named, and whether the
/// device clamps depth in the rasteriser.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SceneState {
    pub colour: ColourKind,
    pub alpha_single: bool,
    /// The float target stores no alpha lane, so its
    /// alpha stands one whole and no draw writes it.
    pub alpha_fix: bool,
    pub depth_format: DepthFormat,
    pub depth_only: bool,
    pub depthless: bool,
    pub dual_source: bool,
    pub dest_blend: Option<DestBlend>,
    pub device_depth_clamp: bool,
}

/// One draw's judged depth state, exactly as creation
/// spells it. Bias factors are the guest (factor,
/// units) as slope and constant; the clamp is zero.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DepthState {
    pub test_enable: bool,
    pub write_enable: bool,
    pub compare: CompareOp,
    pub bias_enable: bool,
    pub bias_constant: f32,
    pub bias_slope: f32,
    pub bias_clamp: f32,
    pub clamp_enable: bool,
}

/// One draw's judged stencil state: the test enable,
/// both faces baked, and the references dynamic state
/// binds per draw.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StencilState {
    pub test_enable: bool,
    pub front: StencilFace,
    pub back: StencilFace,
    pub references: (u32, u32),
}

/// One draw's judged blend attachment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlendAttachment {
    pub enable: bool,
    pub colour: BlendEquation,
    pub alpha: BlendEquation,
    pub write_mask: u32,
}

/// One draw's fixed-function state judged whole: depth,
/// stencil, blend (`None` on a depth-only pass, whose
/// fragment colour the pass discards), cull, and
/// whether colour writes are masked off whole, the
/// spelling the shader link also reads.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JudgedState {
    pub depth: DepthState,
    pub stencil: StencilState,
    pub blend: Option<BlendAttachment>,
    pub cull: CullMode,
    pub colour_masked_off: bool,
}

impl JudgedState {
    /// The blend words the pipeline key bakes: colour
    /// factors and operation, then alpha's, then the
    /// destination-read spelling the caller names beside
    /// them. A depth-only draw bakes replace.
    pub fn blend_words(&self) -> [u32; 6] {
        let blend = self.blend.unwrap_or(BlendAttachment {
            enable: false,
            colour: BlendEquation::REPLACE,
            alpha: BlendEquation::REPLACE,
            write_mask: 0,
        });
        [
            blend.colour.src.word(),
            blend.colour.dst.word(),
            blend.colour.op.word(),
            blend.alpha.src.word(),
            blend.alpha.dst.word(),
            blend.alpha.op.word(),
        ]
    }
}

/// Judge one draw's state whole, once, in the proven
/// order. Cull first, then the stencil attachment, then
/// the blend equation with its replacements known. A
/// depthless pass spells no depth or stencil state at
/// creation, whatever the guest asked; the stencil
/// refusal still stands ahead of that spelling, as the
/// plan gate orders it, and a depth-only pass still
/// judges its blend equation before discarding it.
pub fn judge_state(guest: &GuestState, scene: &SceneState) -> Result<JudgedState, Refusal> {
    let has_faces = primitive_has_faces(guest.primitive);
    let cull = judge_cull(guest.cull_mode, has_faces)?;
    let stencil_default = stencil_is_default(&guest.stencil, guest.two_sided);
    if !scene.depth_format.has_stencil() && !stencil_default {
        return Err(refuse(
            IneligibleReason::StencilState,
            u64::from(guest.stencil[0]),
        ));
    }
    // The written mask and used equations judge once
    // here; spellability, blend need, the attachment
    // mask and the masked-off spelling all read them.
    let written = colour_write_mask(guest.blend_state[0], guest.fragment_enabled);
    let write_mask = target_write_mask(
        guest.blend_state[0],
        guest.fragment_enabled,
        scene.alpha_single,
        scene.alpha_fix,
    );
    let used = if scene.colour.is_raw64() || scene.dual_source || scene.dest_blend.is_some() {
        (false, false)
    } else if scene.alpha_single {
        (false, write_mask != 0)
    } else {
        (write_mask & 0x7 != 0, write_mask & 0x8 != 0)
    };
    if let Some(code) = unspellable_code(guest.blend_state, used) {
        return Err(refuse(IneligibleReason::BlendState, u64::from(code)));
    }

    let depthless = scene.depthless && !scene.depth_only;
    let test_enable = !depthless && depth_test_needed(guest.depth_func, guest.depth_write);
    let depth = DepthState {
        test_enable,
        write_enable: !depthless && guest.depth_write,
        compare: if depthless {
            CompareOp::Always
        } else {
            compare_op(guest.depth_func >> 22)
        },
        bias_enable: has_faces && guest.depth_bias != (0, 0) && test_enable,
        bias_constant: guest.depth_bias.1 as f32,
        bias_slope: guest.depth_bias.0 as f32,
        bias_clamp: 0.0,
        clamp_enable: DepthClamp::judge(scene.device_depth_clamp).pipeline_enable(),
    };

    let front = stencil_face(&guest.stencil, 0);
    let back = if guest.two_sided {
        stencil_face(&guest.stencil, 7)
    } else {
        front
    };
    let stencil = if depthless {
        let face = StencilFace {
            fail: StencilOp::Keep,
            pass: StencilOp::Keep,
            depth_fail: StencilOp::Keep,
            compare: CompareOp::Always,
            compare_mask: 0xff,
            write_mask: 0xff,
            reference: 0,
        };
        StencilState {
            test_enable: false,
            front: face,
            back: face,
            references: (0, 0),
        }
    } else {
        StencilState {
            test_enable: !stencil_default,
            front,
            back,
            references: (front.reference, back.reference),
        }
    };

    // Only an equation the pipeline blends with is
    // evaluated; an unused one takes replace, which the
    // overrides below overwrite or the write mask and
    // disabled blending discard.
    let (colour_used, alpha_used) = used;
    let colour = if colour_used {
        blend_component(
            guest.blend_state[1],
            guest.blend_state[3],
            guest.blend_state[4],
            false,
        )
        .expect("spellable judged")
    } else {
        BlendEquation::REPLACE
    };
    let alpha = if alpha_used {
        blend_component(
            guest.blend_state[2],
            guest.blend_state[5],
            guest.blend_state[6],
            true,
        )
        .expect("spellable judged")
    } else {
        BlendEquation::REPLACE
    };
    // A dual-source lowering wins over both: the shader
    // emits G and F and the blend unit makes G + dst*F.
    // A recovered blend wins over the guest equations:
    // the shader emits only the source term.
    let (colour, alpha) = if scene.dual_source {
        (
            BlendEquation {
                src: BlendFactor::One,
                dst: BlendFactor::Src1Colour,
                op: BlendOp::Add,
            },
            BlendEquation {
                src: BlendFactor::One,
                dst: BlendFactor::Src1Alpha,
                op: BlendOp::Add,
            },
        )
    } else if let Some(dest) = scene.dest_blend {
        (dest.colour.equation(), dest.alpha.equation())
    } else {
        (colour, alpha)
    };
    // A single-channel alpha target blends its one
    // channel by the alpha equation, destination alpha
    // read as that channel: copied whole into the host
    // colour equation it would read the host destination
    // alpha instead and lose the term. Both equations
    // take the respelling, whichever won above.
    let (colour, alpha) = if scene.alpha_single {
        let red = |equation: BlendEquation| {
            let respell = |factor: BlendFactor| match factor {
                BlendFactor::DstAlpha => BlendFactor::DstColour,
                BlendFactor::OneMinusDstAlpha => BlendFactor::OneMinusDstColour,
                other => other,
            };
            BlendEquation {
                src: respell(equation.src),
                dst: respell(equation.dst),
                op: equation.op,
            }
        };
        (red(alpha), red(alpha))
    } else {
        (colour, alpha)
    };
    let blend = (!scene.depth_only).then(|| BlendAttachment {
        enable: blend_needed_judged(
            guest.blend_state,
            scene.colour,
            write_mask,
            used,
            scene.alpha_fix,
            scene.dual_source,
            scene.dest_blend,
        ),
        colour,
        alpha,
        write_mask,
    });

    Ok(JudgedState {
        depth,
        stencil,
        blend,
        cull,
        colour_masked_off: written == 0 || (scene.alpha_fix && written & 0x7 == 0),
    })
}

/// The destination-read verdicts beside the blend
/// replacement, judged after the link in the proven
/// order: a depth-only draw reading the destination
/// colour has no attachment to name, a dual-source
/// module on a device without the feature cannot blend
/// in the unit, a multisampled destination read the
/// lowering did not take shades per sample or reads one
/// texel for every sample, and a destination copy needs
/// a colour format that samples and transfers both
/// ways. An elided fragment reads nothing and refuses
/// none of these. The input-attachment spelling that
/// may serve the read instead stands in `input`; this
/// verdict is the refusal shape alone.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DestVerdict {
    pub depth_only: bool,
    pub reads_dest: bool,
    pub fragment_elided: bool,
    pub dual_source: bool,
    pub device_dual_source: bool,
    pub samples: u32,
    pub device_sample_rate_shading: bool,
    pub dest_input: bool,
    pub colour_samples_and_transfers: bool,
}

pub fn judge_destination(verdict: &DestVerdict) -> Result<(), Refusal> {
    if verdict.fragment_elided {
        return Ok(());
    }
    if verdict.depth_only && verdict.reads_dest {
        return Err(refuse(IneligibleReason::DestinationBlend, 0));
    }
    if verdict.dual_source && !verdict.device_dual_source {
        return Err(refuse(IneligibleReason::DestinationBlend, 1));
    }
    if verdict.samples > 1
        && verdict.reads_dest
        && !verdict.dual_source
        && !verdict.device_sample_rate_shading
    {
        return Err(refuse(IneligibleReason::DestinationBlend, 2));
    }
    if verdict.reads_dest && !verdict.dest_input && !verdict.colour_samples_and_transfers {
        return Err(refuse(IneligibleReason::DestinationBlend, 3));
    }
    Ok(())
}

/// Whether the link asks for the dual-source lowering:
/// the draw's gates stand zero, the device blends from
/// a second source, and the target is not raw words,
/// which cannot blend and keep the destination copy.
pub fn dual_source_asked(draw_gates_zero: bool, device_dual_source: bool, raw64: bool) -> bool {
    device_dual_source && !raw64 && draw_gates_zero
}

/// One draw state spelled as pipeline creation reads
/// it, so states creation cannot tell apart share one
/// pipeline instead of each paying a driver compile.
/// Creation reads the canonical spelling alone, so equal
/// canonical states build identical pipelines from the
/// same linked words. What creation never reads, or
/// reads only in part, canonicalises away: the stencil
/// reference (dynamic), stencil bits past each face's
/// spelling, a back face one-sided never binds, the
/// whole stencil where the default disables the test,
/// cull and depth bias on a primitive with no faces,
/// primitive spellings sharing one topology, depth
/// function bits past the compare code, blend mask bits
/// past the written channels, equations no written
/// channel blends with and the factors replace and
/// min/max never read, the alpha factors creation
/// respells, replace spelled add or subtract one/zero
/// on a finite destination, depth bias under a disabled
/// test, the fragment enable and a recovered blend
/// where no channel is written, a dual-source spelling
/// nothing can read, and the colour kind of a
/// depth-only pass. The raw guest spelling stands in
/// the draw-state key beside this, references included.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CanonicalState {
    pub guest: GuestState,
    pub colour: ColourKind,
    pub alpha_single: bool,
    pub alpha_fix: bool,
    pub depth_format: DepthFormat,
    pub dual_source: bool,
    pub dest_blend: Option<DestBlend>,
}

/// The scene facts canonicalisation reads beyond the
/// state itself: whether the pass is depth-only or
/// depthless, and whether a multisampled destination
/// read can still read the dual-source spelling where
/// no channel is written.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CanonicalScene {
    pub depth_only: bool,
    pub depthless: bool,
    pub samples: u32,
    pub needs_dest: bool,
}

const DEFAULT_STENCIL: [u32; 14] = [
    7 << 25,
    0,
    0,
    0,
    0xff,
    0xff,
    0,
    7 << 25,
    0,
    0,
    0,
    0xff,
    0xff,
    0,
];

pub fn canonicalise(
    guest: &GuestState,
    scene: &SceneState,
    canonical_scene: CanonicalScene,
) -> CanonicalState {
    let mut guest = *guest;
    let mut colour = scene.colour;
    let mut alpha_single = scene.alpha_single;
    let mut alpha_fix = scene.alpha_fix;
    let mut depth_format = scene.depth_format;
    let mut dual_source = scene.dual_source;
    let mut dest_blend = scene.dest_blend;

    if canonical_scene.depthless {
        // Creation reads no depth state against a pass
        // with no depth attachment.
        guest.depth_write = false;
        guest.depth_func = 7 << 22;
        guest.depth_bias = (0, 0);
        guest.stencil = DEFAULT_STENCIL;
        guest.two_sided = false;
        depth_format = DepthFormat::D32;
    }
    if canonical_scene.depth_only {
        // No colour attachment stands in the pass, so
        // neither colour spelling reaches creation.
        colour = ColourKind::Unorm8;
        alpha_single = false;
        alpha_fix = false;
    }
    if colour.is_raw64() {
        // Blending is disabled on raw words, so a
        // recovered blend overrides nothing.
        dest_blend = None;
    }
    let has_faces = primitive_has_faces(guest.primitive);
    guest.primitive = match guest.primitive {
        0x0400_0000 | 0x1400_0000 => 0x0400_0000,
        0x0800_0000 => 0x0800_0000,
        _ => 0,
    };
    if !has_faces {
        guest.cull_mode = 0;
        guest.depth_bias = (0, 0);
    }
    guest.depth_func &= 0x7 << 22;
    if !depth_test_needed(guest.depth_func, guest.depth_write) {
        guest.depth_bias = (0, 0);
    }
    if canonical_scene.depth_only || !guest.fragment_enabled {
        // No attachment blends, or no channel is
        // written: mask and equations alike never reach
        // the pipeline. The masked-off spelling stands
        // in its own field beside this.
        guest.blend_state = [0; 7];
    } else {
        // The mask keeps only the channels the target
        // stores: the alpha bit alone on a
        // single-channel target, the colour bits alone
        // where no alpha lane stands.
        guest.blend_state[0] &= if alpha_single {
            0x01
        } else if alpha_fix {
            0x0e
        } else {
            0x0f
        };
        let (colour_used, alpha_used) = equations_used(
            guest.blend_state[0],
            true,
            colour.is_raw64(),
            alpha_single,
            alpha_fix,
            dual_source,
            dest_blend.is_some(),
        );
        let equation = |used: bool, func: u8, src: u8, dst: u8| {
            if !used {
                (0, 0, 0)
            } else if matches!(func, 0 | 4 | 5) {
                (func, 0, 0)
            } else {
                (func, src, dst)
            }
        };
        let colour_eq = equation(
            colour_used,
            guest.blend_state[1],
            guest.blend_state[3],
            guest.blend_state[4],
        );
        let alpha_eq = equation(
            alpha_used,
            guest.blend_state[2],
            guest.blend_state[5],
            guest.blend_state[6],
        );
        // Creation respells these alpha factors: a
        // saturate factor's alpha component is one on
        // every target, and a single-channel target
        // reads destination alpha as the stored channel.
        let alpha_eq = {
            let respell = |factor: u8| match factor {
                8 if alpha_single => 6,
                9 if alpha_single => 7,
                10 | 11 => 1,
                other => other,
            };
            (alpha_eq.0, respell(alpha_eq.1), respell(alpha_eq.2))
        };
        // Replace spelled add or subtract one/zero is
        // the replace equation creation already builds
        // for none. A float destination can hold
        // infinity, where the two need not agree, so its
        // spellings stay apart.
        let replace = |equation: (u8, u8, u8)| {
            if colour != ColourKind::Float16
                && matches!(equation.0, 1 | 2)
                && equation.1 == 1
                && equation.2 == 0
            {
                (0, 0, 0)
            } else {
                equation
            }
        };
        let colour_eq = replace(colour_eq);
        let alpha_eq = replace(alpha_eq);
        guest.blend_state = [
            guest.blend_state[0],
            colour_eq.0,
            alpha_eq.0,
            colour_eq.1,
            colour_eq.2,
            alpha_eq.1,
            alpha_eq.2,
        ];
    }
    if guest.blend_state[0] == 0 {
        // No channel is written, so the fragment enable
        // and a recovered blend reach no attachment. A
        // dual-source spelling still decides per-sample
        // shading where a multisampled destination read
        // stands, so it folds only where that cannot
        // read it.
        guest.fragment_enabled = true;
        dest_blend = None;
        if !(canonical_scene.samples > 1 && canonical_scene.needs_dest) {
            dual_source = false;
        }
    }
    if stencil_is_default(&guest.stencil, guest.two_sided) {
        guest.stencil = DEFAULT_STENCIL;
        guest.two_sided = false;
    } else {
        for offset in [0usize, 7] {
            if offset == 7 && !guest.two_sided {
                guest.stencil[7..].fill(0);
                break;
            }
            let face = &mut guest.stencil[offset..offset + 7];
            face[0] = (face[0] >> 25 & 0x7) << 25;
            face[1] &= 0x7;
            face[2] &= 0x7;
            face[3] &= 0x7;
            face[4] &= 0xff;
            face[5] &= 0xff;
            face[6] = 0;
        }
    }
    CanonicalState {
        guest,
        colour,
        alpha_single,
        alpha_fix,
        depth_format,
        dual_source,
        dest_blend,
    }
}

/// Whether anything in a scene can touch a stencil
/// plane: a named stencil surface, a surface retained
/// for a later sample, a depth hand-off whose retained
/// surface a later load or sample may name either plane
/// of, or a rasterising draw whose stencil state is not
/// the guest default (a draw without a program refuses
/// whole later, and keeps the stencil spelling it
/// refused under). Where none stands, the attachment
/// is float depth alone and no stencil plane is
/// cleared, loaded, tested, written or stored.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StencilNeed {
    pub stencil_named: bool,
    pub retain_depth_sample: bool,
    pub zls_on: bool,
    pub depth_named: bool,
    pub has_draws: bool,
    pub zls_control: u32,
}

/// One draw as the stencil-need scan reads it: whether
/// it rasterises into the scene, and its stencil words
/// with the two-sided spelling, or `None` where it
/// carries no program.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DrawStencil {
    pub rasterises: bool,
    pub stencil: Option<([u32; 14], bool)>,
}

pub fn stencil_needed(need: &StencilNeed, draws: impl IntoIterator<Item = DrawStencil>) -> bool {
    need.stencil_named
        || need.retain_depth_sample
        || (need.zls_on && need.depth_named && need.has_draws && need.zls_control & 0x6 != 0)
        || draws
            .into_iter()
            .filter(|draw| draw.rasterises)
            .any(|draw| {
                draw.stencil
                    .is_none_or(|(words, two_sided)| !stencil_is_default(&words, two_sided))
            })
}

/// One retained depth surface's identity: guest address,
/// raster extent, format and sample count. Per-sample
/// depth does not convert between counts or formats, so
/// every field names the surface exact.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DepthSurfaceKey {
    pub addr: u32,
    pub width: u32,
    pub height: u32,
    pub format: DepthFormat,
    pub samples: u32,
}

/// What one scene asks of depth retention: the surface
/// a force-load scene starts from and the surface a
/// force-store scene leaves behind. A scene with no
/// draws produces no pass, so neither bit acts; both
/// bits are no-ops where the scene names no depth
/// surface, whatever a split load address says; the
/// load reads the split load surface where one is named
/// and the scene's own otherwise, and the store always
/// names the scene's own. A load with nothing retained
/// under its key starts cleared; nothing is read from
/// or written to guest memory here.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DepthIntent {
    pub load: Option<DepthSurfaceKey>,
    pub store: Option<DepthSurfaceKey>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DepthIntentFacts {
    pub zls_on: bool,
    pub depth_addr: u32,
    pub depth_load_addr: u32,
    pub zls_control: u32,
    pub has_draws: bool,
    pub width: u32,
    pub height: u32,
    pub format: DepthFormat,
    pub samples: u32,
}

pub fn depth_intent(facts: &DepthIntentFacts) -> DepthIntent {
    if !facts.zls_on || facts.depth_addr == 0 || !facts.has_draws {
        return DepthIntent::default();
    }
    let key = |addr: u32| DepthSurfaceKey {
        addr,
        width: facts.width,
        height: facts.height,
        format: facts.format,
        samples: facts.samples,
    };
    DepthIntent {
        load: (facts.zls_control & 0x2 != 0).then(|| {
            key(if facts.depth_load_addr != 0 {
                facts.depth_load_addr
            } else {
                facts.depth_addr
            })
        }),
        store: (facts.zls_control & 0x4 != 0).then(|| key(facts.depth_addr)),
    }
}

/// The guest range one scene's depth store writes, where
/// it stores at all: the same gates the intent spells,
/// at the attachment extent and sample count the caller
/// names (one for a depth-only pass), four bytes a
/// texel a sample.
pub fn depth_store_range(facts: &DepthIntentFacts) -> Option<(u32, u64)> {
    let store = depth_intent(facts).store?;
    Some((
        store.addr,
        u64::from(store.width)
            .saturating_mul(u64::from(store.height))
            .saturating_mul(u64::from(store.samples))
            .saturating_mul(4),
    ))
}

/// Whether a surface retained for a later sample stands
/// beside the guest store: retained only where a later
/// pass samples it, the guest store does not already
/// retain it, and the scene names a depth surface.
pub fn depth_sample_store_stands(
    retain_depth_sample: bool,
    guest_store: bool,
    depth_named: bool,
) -> bool {
    retain_depth_sample && !guest_store && depth_named
}

/// Judge the depth hand-off refusals whole, in the
/// proven order. A load naming a surface retained at
/// another count or format alone has no exact spelling
/// and refuses as `TargetMsaa`, as does a multisampled
/// hand-off whose format cannot transfer per-sample;
/// a hand-off at any count copies through the depth
/// format, so a device that cannot transfer it refuses
/// as `DepthLoad` rather than dropping the surface. A
/// load with nothing retained copies nothing and starts
/// cleared, so it is no hand-off here: `load_served`
/// names only a load a retained surface serves.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DepthHandoff {
    pub samples: u32,
    pub store: bool,
    pub load_served: bool,
    pub sample_store: bool,
    pub load_mismatch: bool,
    /// The load surface's guest address, the mismatch
    /// refusal's detail word.
    pub load_addr: u32,
}

impl DepthHandoff {
    fn present(self) -> bool {
        self.store || self.load_served || self.sample_store
    }

    /// `msaa_transfer_ok` answers whether the format
    /// carries depth attachment with transfer usage both
    /// ways at the guest count; it runs only where a
    /// multisampled hand-off still needs it.
    pub fn judge(
        self,
        msaa_transfer_ok: impl FnOnce() -> bool,
        transfer_features_ok: bool,
    ) -> Result<(), Refusal> {
        if self.load_mismatch {
            return Err(refuse(
                IneligibleReason::TargetMsaa,
                u64::from(self.load_addr),
            ));
        }
        if self.samples > 1 && self.present() && !msaa_transfer_ok() {
            return Err(refuse(
                IneligibleReason::TargetMsaa,
                u64::from(self.samples),
            ));
        }
        if self.present() && !transfer_features_ok {
            return Err(refuse(IneligibleReason::DepthLoad, 0));
        }
        Ok(())
    }
}

/// Whether the depth attachment has no reader at all:
/// no stencil plane (which already covers a named
/// stencil surface, a hand-off and a later sample), no
/// load asked, store or sampled retention, and no
/// rasterising draw whose depth state needs the test
/// (a draw without a program needs it, refusing whole
/// later under the spelling it refused with). The pass
/// then spells depthless and no tile depth is cleared,
/// tested or stored beside the colour. A depth-only
/// pass is never depthless.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DepthUnused {
    pub depth_only: bool,
    pub stencil_needed: bool,
    pub load_asked: bool,
    pub store: bool,
    pub sample_store: bool,
}

impl DepthUnused {
    /// `draw_needs_depth` runs only where the cheap
    /// facts still allow.
    pub fn allows(self, draw_needs_depth: impl FnOnce() -> bool) -> bool {
        !self.depth_only
            && !self.stencil_needed
            && !self.load_asked
            && !self.store
            && !self.sample_store
            && !draw_needs_depth()
    }
}

/// Whether one draw needs the depth test standing, as
/// the depthless scan reads it: a draw without a
/// program answers true, a programmed draw answers by
/// its depth state.
pub fn draw_needs_depth(depth: Option<(u32, bool)>) -> bool {
    depth.is_none_or(|(func, write)| depth_test_needed(func, write))
}

/// One attachment load spelling.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LoadOp {
    Load,
    Clear,
    DontCare,
}

impl LoadOp {
    pub fn word(self) -> u32 {
        self as u32
    }
}

/// One attachment store spelling.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StoreOp {
    Store,
    DontCare,
}

impl StoreOp {
    pub fn word(self) -> u32 {
        self as u32
    }
}

/// The depth attachment operations one pass spells, or
/// `None` where the pass is depthless and no attachment
/// stands. Depth and stencil load and store together:
/// the retained surface the load copy seeded, or the
/// clear; stored only where the store copy follows or
/// a split preserves the surface across its boundary.
/// A loaded attachment arrives in attachment layout
/// from its seeding copy's barrier; a cleared one names
/// no prior contents. Every pass leaves the attachment
/// in attachment layout for the caller's barriers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DepthAttachment {
    pub load: LoadOp,
    pub store: StoreOp,
    pub stencil_load: LoadOp,
    pub stencil_store: StoreOp,
    /// Whether the initial layout is the attachment
    /// layout (`true`, a load) or undefined (`false`, a
    /// clear discarding prior contents).
    pub initial_attachment_layout: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DepthAttachmentFacts {
    pub depth_only: bool,
    pub depthless: bool,
    pub load_depth: bool,
    pub store_depth: bool,
    pub preserve: bool,
}

pub fn depth_attachment(facts: &DepthAttachmentFacts) -> Option<DepthAttachment> {
    let depthless = facts.depthless && !facts.depth_only;
    if depthless {
        return None;
    }
    let load = if facts.load_depth {
        LoadOp::Load
    } else {
        LoadOp::Clear
    };
    let store = if facts.store_depth || facts.preserve {
        StoreOp::Store
    } else {
        StoreOp::DontCare
    };
    Some(DepthAttachment {
        load,
        store,
        stencil_load: load,
        stencil_store: store,
        initial_attachment_layout: facts.load_depth,
    })
}

/// The depth clear one pass is told: the guest value
/// inside the attachment's range, a NaN clear standing
/// at the far plane rather than poisoning every test.
pub fn depth_clear(guest: f32) -> f32 {
    if guest.is_nan() {
        1.0
    } else {
        guest.clamp(0.0, 1.0)
    }
}

#[cfg(test)]
#[path = "state_dual_run_test.rs"]
mod dual_run_tests;

#[cfg(test)]
mod tests {
    use super::*;

    fn guest() -> GuestState {
        GuestState {
            blend_state: [15, 1, 1, 4, 5, 4, 5],
            fragment_enabled: true,
            depth_write: true,
            depth_func: 1 << 22,
            depth_bias: (0, 0),
            cull_mode: 0,
            primitive: 0,
            stencil: DEFAULT_STENCIL,
            two_sided: false,
        }
    }

    fn scene() -> SceneState {
        SceneState {
            colour: ColourKind::Unorm8,
            alpha_single: false,
            alpha_fix: false,
            depth_format: DepthFormat::D32S8,
            depth_only: false,
            depthless: false,
            dual_source: false,
            dest_blend: None,
            device_depth_clamp: true,
        }
    }

    #[test]
    fn judgement_order_is_cull_then_stencil_then_blend() {
        let mut bad = guest();
        bad.cull_mode = 9;
        bad.stencil[0] = 1 << 25;
        bad.blend_state = [15, 1, 1, 11, 5, 4, 5];
        let mut no_stencil = scene();
        no_stencil.depth_format = DepthFormat::D32;
        assert_eq!(
            judge_state(&bad, &no_stencil).expect_err("cull").reason,
            IneligibleReason::BlendState
        );
        bad.cull_mode = 0;
        assert_eq!(
            judge_state(&bad, &no_stencil).expect_err("stencil").reason,
            IneligibleReason::StencilState
        );
        bad.stencil = DEFAULT_STENCIL;
        let refusal = judge_state(&bad, &no_stencil).expect_err("blend");
        assert_eq!(refusal.reason, IneligibleReason::BlendState);
        assert_eq!(refusal.detail, 11);
        // A line draw culls nothing and biases nothing,
        // whatever mode and bias stand.
        bad.blend_state = [15, 1, 1, 4, 5, 4, 5];
        bad.cull_mode = 9;
        bad.depth_bias = (3, 5);
        bad.primitive = 0x0400_0000;
        let judged = judge_state(&bad, &scene()).expect("line");
        assert_eq!(judged.cull, CullMode::None);
        assert!(!judged.depth.bias_enable);
    }

    #[test]
    fn two_sided_stencil_binds_the_back_face_and_refs_stay_dynamic() {
        let mut two = guest();
        two.two_sided = true;
        two.stencil[0] = 2 << 25;
        two.stencil[3] = 2;
        two.stencil[6] = 7;
        two.stencil[7] = 3 << 25;
        two.stencil[10] = 5;
        two.stencil[13] = 9;
        let judged = judge_state(&two, &scene()).expect("two-sided");
        assert!(judged.stencil.test_enable);
        assert_eq!(judged.stencil.front.compare, CompareOp::Equal);
        assert_eq!(judged.stencil.back.compare, CompareOp::LessOrEqual);
        assert_eq!(judged.stencil.back.pass, StencilOp::Invert);
        assert_eq!(judged.stencil.references, (7, 9));
        // One-sided binds the front face twice.
        two.two_sided = false;
        let judged = judge_state(&two, &scene()).expect("one-sided");
        assert_eq!(judged.stencil.back, judged.stencil.front);
        assert_eq!(judged.stencil.references, (7, 7));
        // The default disables the test whole.
        let judged = judge_state(&guest(), &scene()).expect("default");
        assert!(!judged.stencil.test_enable);
    }

    #[test]
    fn depth_disables_whole_and_clamp_spells_once() {
        let mut always = guest();
        always.depth_write = false;
        always.depth_func = 7 << 22;
        always.depth_bias = (2, 3);
        let judged = judge_state(&always, &scene()).expect("always");
        assert!(!judged.depth.test_enable && !judged.depth.bias_enable);
        assert!(judged.depth.clamp_enable);
        let mut no_clamp = scene();
        no_clamp.device_depth_clamp = false;
        let judged = judge_state(&guest(), &no_clamp).expect("shader clamp");
        assert!(!judged.depth.clamp_enable);
        assert_eq!(
            DepthClamp::judge(false),
            DepthClamp::ShaderVertex,
            "the shader arm stands where the pipeline does not"
        );
    }

    #[test]
    fn replacements_win_in_order_and_alpha_single_respells() {
        let dest = DestBlend {
            colour: DestTerm {
                src: DestFactor::SrcAlpha,
                dst: DestFactor::OneMinusSrcAlpha,
            },
            alpha: DestTerm {
                src: DestFactor::One,
                dst: DestFactor::Zero,
            },
        };
        let mut replaced = scene();
        replaced.dest_blend = Some(dest);
        let judged = judge_state(&guest(), &replaced).expect("dest");
        let blend = judged.blend.expect("attachment");
        assert_eq!(blend.colour.src, BlendFactor::SrcAlpha);
        assert!(blend.enable);
        replaced.dual_source = true;
        let judged = judge_state(&guest(), &replaced).expect("dual");
        let blend = judged.blend.expect("attachment");
        assert_eq!(blend.colour.dst, BlendFactor::Src1Colour);
        assert_eq!(blend.alpha.dst, BlendFactor::Src1Alpha);
        // Alpha-single: the alpha equation, destination
        // alpha as the stored red channel, mask red alone.
        let mut single = guest();
        single.blend_state = [1, 1, 1, 4, 5, 8, 9];
        let mut alpha_scene = scene();
        alpha_scene.alpha_single = true;
        let judged = judge_state(&single, &alpha_scene).expect("alpha single");
        let blend = judged.blend.expect("attachment");
        assert_eq!(blend.colour.src, BlendFactor::DstColour);
        assert_eq!(blend.colour.dst, BlendFactor::OneMinusDstColour);
        assert_eq!(blend.alpha, blend.colour);
        assert_eq!(blend.write_mask, 0x1);
    }

    #[test]
    fn a_target_storing_no_alpha_lane_writes_none() {
        // The alpha equation names an unspellable code
        // and the mask writes every channel: the lane
        // no draw writes refuses nothing, the mask
        // drops it whole, and the alpha equation stands
        // replace beside the colour equation's own.
        let mut guest = guest();
        guest.blend_state = [15, 1, 1, 4, 5, 11, 5];
        let mut fixed = scene();
        fixed.colour = ColourKind::Float16;
        fixed.alpha_fix = true;
        let judged = judge_state(&guest, &fixed).expect("alpha fix");
        let blend = judged.blend.expect("attachment");
        assert_eq!(blend.write_mask, 0x7);
        assert_eq!(blend.alpha, BlendEquation::REPLACE);
        assert!(blend.enable);
        assert!(!judged.colour_masked_off);
        // A draw writing the missing lane alone writes
        // nothing whole.
        guest.blend_state[0] = 1;
        let judged = judge_state(&guest, &fixed).expect("alpha only");
        assert_eq!(judged.blend.expect("attachment").write_mask, 0);
        assert!(judged.colour_masked_off);
        // Canonicalisation drops the lane from the mask
        // and the equation with it, so spellings the
        // target cannot tell apart share one pipeline.
        guest.blend_state = [15, 1, 1, 4, 5, 11, 5];
        let canonical = canonicalise(&guest, &fixed, CanonicalScene::default());
        assert_eq!(canonical.guest.blend_state, [14, 1, 0, 4, 5, 0, 0]);
        assert!(canonical.alpha_fix);
    }

    #[test]
    fn destination_verdicts_refuse_in_the_proven_order() {
        let verdict = DestVerdict {
            depth_only: true,
            reads_dest: true,
            dual_source: true,
            samples: 4,
            dest_input: false,
            colour_samples_and_transfers: false,
            ..DestVerdict::default()
        };
        // Depth-only first, then the dual-source device,
        // then per-sample shading, then the copy format;
        // an elided fragment refuses none of them.
        assert_eq!(
            judge_destination(&verdict).expect_err("depth-only").detail,
            0
        );
        let verdict = DestVerdict {
            depth_only: false,
            ..verdict
        };
        assert_eq!(judge_destination(&verdict).expect_err("dual").detail, 1);
        let verdict = DestVerdict {
            dual_source: false,
            ..verdict
        };
        assert_eq!(judge_destination(&verdict).expect_err("samples").detail, 2);
        let verdict = DestVerdict {
            samples: 1,
            ..verdict
        };
        assert_eq!(judge_destination(&verdict).expect_err("format").detail, 3);
        let verdict = DestVerdict {
            fragment_elided: true,
            depth_only: true,
            ..verdict
        };
        assert!(judge_destination(&verdict).is_ok());
        // The lowering is asked only where the gates
        // stand zero, the device blends dual-source and
        // the target can blend at all.
        assert!(dual_source_asked(true, true, false));
        assert!(!dual_source_asked(false, true, false));
        assert!(!dual_source_asked(true, false, false));
        assert!(!dual_source_asked(true, true, true));
    }

    #[test]
    fn load_and_store_verdicts_name_the_hand_off() {
        let facts = DepthIntentFacts {
            zls_on: true,
            depth_addr: 0x4000,
            depth_load_addr: 0x8000,
            zls_control: 0x6,
            has_draws: true,
            width: 64,
            height: 32,
            format: DepthFormat::D32S8,
            samples: 2,
        };
        let intent = depth_intent(&facts);
        assert_eq!(intent.load.expect("load").addr, 0x8000);
        assert_eq!(intent.store.expect("store").addr, 0x4000);
        assert_eq!(depth_store_range(&facts), Some((0x4000, 64 * 32 * 2 * 4)));
        let mut empty = facts;
        empty.has_draws = false;
        assert_eq!(depth_intent(&empty), DepthIntent::default());
        // Attachment operations follow load, store and
        // preserve; depthless stands no attachment, and
        // a depth-only pass is never depthless.
        let ops = depth_attachment(&DepthAttachmentFacts {
            load_depth: true,
            preserve: true,
            ..DepthAttachmentFacts::default()
        })
        .expect("attachment");
        assert_eq!(ops.load, LoadOp::Load);
        assert_eq!(ops.store, StoreOp::Store);
        assert!(ops.initial_attachment_layout);
        assert_eq!(
            depth_attachment(&DepthAttachmentFacts {
                depthless: true,
                load_depth: true,
                store_depth: true,
                ..DepthAttachmentFacts::default()
            }),
            None
        );
        assert!(
            depth_attachment(&DepthAttachmentFacts {
                depth_only: true,
                depthless: true,
                ..DepthAttachmentFacts::default()
            })
            .is_some()
        );
        assert_eq!(depth_clear(f32::NAN), 1.0);
        assert_eq!(depth_clear(2.0), 1.0);
        assert_eq!(depth_clear(-1.0), 0.0);
    }
}
