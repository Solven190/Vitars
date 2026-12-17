//! Real recompiled GXM scene draws on direct Vulkan pipelines.
//!
//! This is the first slice that rasterises a guest scene with the guest's
//! own recompiled shaders on the direct path, rather than presenting a
//! picture the software oracle or wgpu already drew. It is deliberately
//! strict: a scene is drawn whole, through Vulkan pipelines built from
//! the linked GXP pair, or not at all. Anything this slice cannot
//! reproduce exactly is named by [`IneligibleReason`] and the caller
//! falls back whole-frame, so a partial or approximated scene can never
//! reach the screen. By default the Android loop
//! draws an eligible frame - one scene, or a chain whose later
//! passes sample or compose onto earlier targets - through this
//! renderer and presents the last target read back here as its
//! picture; every other frame keeps the whole-frame software
//! picture. Colour targets and depth-stencil surfaces are both
//! retained across frames, so a pass composing onto an earlier
//! target and a pass loading an earlier depth hand-off start
//! from what the guest left there, not from a clear. A later
//! pass sampling an earlier depth or stencil plane by its exact
//! guest descriptor samples the retained surface converted to
//! the format that descriptor declares, never the guest bytes
//! the GPU never wrote. A small FORCE_STORE surface in an
//! established linear format is also read back for the caller
//! to write into guest memory, under the same texel cap the
//! colour writeback uses, so a title reading its depth or
//! stencil on the CPU finds what the GPU stored. A target the
//! guest created multisampled (2x or 4x) whose colour surface
//! stores the downscale resolve rasterises into multisampled
//! colour and depth attachments at exactly that count and
//! resolves into the retained image; a composition load seeds
//! every sample with the retained colour first, so uncovered
//! texels keep it. A multisampled surface storing raw samples,
//! and a depth hand-off or sampled-depth retention under
//! multisampling - whose per-sample depth this path cannot
//! retain exactly - refuse whole by name.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use ash::vk;
use vitars_platform::gpu::{
    GxmDraw, GxmTexture, GxpRecompile, RenderScene, RttTarget, SCE_GXM_VIEWPORT_DISABLED,
    TexelSeam, Texels,
};

use crate::gxm::{
    ClipStats, DEPTH_FIT_RECIP_W, NegW, ZFix, attr_fill, build_mip_chain, draw_dual_source,
    gxm_viewport_depth, inject_clip_fixup, measure_clip, mips_for_texture, no_multisample,
    read_attr_component,
};

use super::draw::{
    check_target_extent, create_image, create_image_layers, create_image_samples, host_buffer,
    wgsl_to_spirv, write_host,
};
use super::{Device, VulkanError};

/// Why a scene was not drawn on direct Vulkan. Every variant is a
/// whole-scene refusal: the caller falls back to the software picture
/// for the frame, never to a partial draw.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IneligibleReason {
    /// The scene names no colour target to draw into.
    NoTarget,
    /// The target format is not the ordinary 8-bit four-channel form
    /// this slice renders (raw64, float, alpha-single and packed forms
    /// keep their existing paths).
    TargetFormat,
    /// The target asks for gamma-correct writes.
    TargetGamma,
    /// The target's multisample mode has no exact spelling
    /// here: an unknown mode, a multisampled surface storing
    /// raw samples rather than the downscale resolve, a count
    /// this device cannot attach, or a depth hand-off under
    /// multisampling.
    TargetMsaa,
    /// The scene loads, stores or samples depth-stencil, but
    /// this device cannot transfer or sample the chosen depth
    /// format, so the surface cannot be retained exactly.
    DepthLoad,
    /// A draw carries no recompiled guest shader pair.
    DrawWithoutGxp,
    /// A draw is not a triangle-family primitive.
    Primitive,
    /// A draw's shader loads guest memory through a window.
    MemoryWindow,
    /// A fragment program stores to guest memory.
    StoreWindow,
    /// A vertex program samples a texture.
    VertexSampler,
    /// A fragment program reads the destination colour, blends in ALU
    /// or lowers to a dual-source blend.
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
    /// The viewport or region clip leaves no area to draw into.
    Viewport,
    /// A diagnostic knob would change the wgpu picture this path is
    /// measured against, so the scene stays on that path.
    DiagnosticKnob,
    /// The scene exceeds a device limit or a cache bound.
    ResourceLimit,
    /// A multi-scene chain names no target address, carries an
    /// empty pass, or overlaps an earlier target without naming
    /// that exact surface again: shapes whose composition state
    /// this renderer does not preserve.
    ChainShape,
}

impl IneligibleReason {
    /// Stable short name for bounded once-per-reason logging.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::NoTarget => "no colour target",
            Self::TargetFormat => "target format",
            Self::TargetGamma => "target gamma",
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

/// One chain target read back: its guest colour address, extent and
/// row-major RGBA8. The caller presents the last one and writes the
/// small ones back to guest memory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GxmChainTarget {
    pub data_addr: u32,
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    /// This pass's stored depth-stencil read back for guest
    /// memory, when it FORCE_STOREd a small surface in an
    /// established linear format and no later pass in the
    /// chain overwrote it. `None` otherwise: the surface
    /// stays retained on the GPU alone, as before.
    pub depth_writeback: Option<GxmDepthWriteback>,
}

/// One stored depth-stencil surface read back in guest plane
/// form: the depth plane as tight rows in the surface's own
/// sample form - little-endian f32 window depth for
/// `DF32`/`DF32M`, a packed stencil-over-depth24 word for
/// `S8D24`, a little-endian u16 for `D16`, empty for a
/// stencil-only surface - and the separate stencil plane as
/// tight rows of bytes (empty when the surface names none or
/// packs it into the depth word). Rows land in guest memory
/// at `stride_samples` pitch: `depth_sample_bytes` a sample
/// for depth, one byte a sample for stencil.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GxmDepthWriteback {
    pub depth_addr: u32,
    pub stencil_addr: u32,
    pub width: u32,
    pub height: u32,
    pub stride_samples: u32,
    pub depth_sample_bytes: u32,
    pub depth: Vec<u8>,
    pub stencil: Vec<u8>,
}

/// What drawing a whole chain concluded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GxmChainOutcome {
    /// Every scene drew, in submission order.
    Drawn(Vec<GxmChainTarget>),
    /// One scene or the chain shape was refused whole; no target is
    /// handed back, so the caller falls back whole-frame.
    Ineligible(IneligibleReason),
}

/// What drawing one scene concluded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GxmSceneOutcome {
    /// The scene drew on Vulkan; the bytes are the target read back
    /// row-major, four bytes per texel in RGBA order.
    Drawn(Vec<u8>),
    /// The scene was refused whole; nothing was drawn.
    Ineligible(IneligibleReason),
}

enum PlanError {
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

type PlanResult<T> = Result<T, PlanError>;

fn refuse<T>(reason: IneligibleReason) -> PlanResult<T> {
    Err(reason.into())
}

/// Name one texture refusal's exact shape in the log, once per
/// distinct detail: the caller's whole-frame line says only
/// `texture`, which cannot distinguish a volume binding from a
/// stale overlap, and the next phone log has to be decisive.
fn note_texture_refusal(detail: String) {
    use std::sync::Mutex;
    static LOGGED: Mutex<Option<HashSet<String>>> = Mutex::new(None);
    let mut logged = LOGGED.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    if logged.get_or_insert_with(HashSet::new).insert(detail.clone()) {
        eprintln!("gxm vulkan: texture refusal: {detail}");
    }
}

/// The sample count one target rasterises at, or `None` when its
/// multisample state has no exact spelling here. The guest mode
/// is the whole decision - 0 = NONE, 1 = 2X, 2 = 4X, exactly,
/// where the wgpu path can only build 4 - and a multisampled
/// pass is only carried when the colour surface stores the
/// downscale resolve, because that resolved image is what this
/// renderer retains, samples and reads back; a surface storing
/// raw samples would need per-sample writeback. The
/// no-multisample A/B knob forces one sample on both paths, so
/// the pictures stay comparable while it is set.
fn target_sample_count(
    multisample: u32,
    msaa_downscale: bool,
    no_multisample: bool,
) -> Option<u32> {
    if no_multisample {
        return Some(1);
    }
    match multisample {
        0 => Some(1),
        1 if msaa_downscale => Some(2),
        2 if msaa_downscale => Some(4),
        _ => None,
    }
}

/// One sample count as its Vulkan flag. Only the counts
/// [`target_sample_count`] names reach here.
fn sample_flags(samples: u32) -> vk::SampleCountFlags {
    match samples {
        2 => vk::SampleCountFlags::TYPE_2,
        4 => vk::SampleCountFlags::TYPE_4,
        _ => vk::SampleCountFlags::TYPE_1,
    }
}

/// Guest compare function (depth bits 24:22, stencil bits 27:25 share
/// the order) as a Vulkan compare op. The wgpu mapping in
/// `gxm::pipeline_state` is the same table; this is its Vulkan spelling,
/// table-tested below so the two cannot drift silently.
fn compare_op(code: u32) -> vk::CompareOp {
    match code & 0x7 {
        0 => vk::CompareOp::NEVER,
        1 => vk::CompareOp::LESS,
        2 => vk::CompareOp::EQUAL,
        3 => vk::CompareOp::LESS_OR_EQUAL,
        4 => vk::CompareOp::GREATER,
        5 => vk::CompareOp::NOT_EQUAL,
        6 => vk::CompareOp::GREATER_OR_EQUAL,
        _ => vk::CompareOp::ALWAYS,
    }
}

fn stencil_op(code: u32) -> vk::StencilOp {
    match code & 0x7 {
        0 => vk::StencilOp::KEEP,
        1 => vk::StencilOp::ZERO,
        2 => vk::StencilOp::REPLACE,
        3 => vk::StencilOp::INCREMENT_AND_CLAMP,
        4 => vk::StencilOp::DECREMENT_AND_CLAMP,
        5 => vk::StencilOp::INVERT,
        6 => vk::StencilOp::INCREMENT_AND_WRAP,
        _ => vk::StencilOp::DECREMENT_AND_WRAP,
    }
}

/// One guest blend factor as a Vulkan blend factor, or `None` where
/// there is no exact spelling: factor 11 (`DST_ALPHA_SATURATE`) is
/// approximated on the wgpu path and refused here rather than copied.
fn blend_factor(code: u8) -> Option<vk::BlendFactor> {
    Some(match code {
        0 => vk::BlendFactor::ZERO,
        1 => vk::BlendFactor::ONE,
        2 => vk::BlendFactor::SRC_COLOR,
        3 => vk::BlendFactor::ONE_MINUS_SRC_COLOR,
        4 => vk::BlendFactor::SRC_ALPHA,
        5 => vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
        6 => vk::BlendFactor::DST_COLOR,
        7 => vk::BlendFactor::ONE_MINUS_DST_COLOR,
        8 => vk::BlendFactor::DST_ALPHA,
        9 => vk::BlendFactor::ONE_MINUS_DST_ALPHA,
        10 => vk::BlendFactor::SRC_ALPHA_SATURATE,
        _ => return None,
    })
}

/// One guest blend component. `NONE` replaces the component; `MIN` and
/// `MAX` take their operands unscaled. An unknown function refuses
/// rather than defaulting to add.
fn blend_component(
    func: u8,
    src: u8,
    dst: u8,
) -> Option<(vk::BlendFactor, vk::BlendFactor, vk::BlendOp)> {
    if func == 0 {
        return Some((
            vk::BlendFactor::ONE,
            vk::BlendFactor::ZERO,
            vk::BlendOp::ADD,
        ));
    }
    let op = match func {
        1 => vk::BlendOp::ADD,
        2 => vk::BlendOp::SUBTRACT,
        3 => vk::BlendOp::REVERSE_SUBTRACT,
        4 => vk::BlendOp::MIN,
        5 => vk::BlendOp::MAX,
        _ => return None,
    };
    let (src, dst) = if matches!(func, 4 | 5) {
        (1, 1)
    } else {
        (src, dst)
    };
    Some((blend_factor(src)?, blend_factor(dst)?, op))
}

/// The guest colour write mask: bit 0 alpha, 1 red, 2 green, 3 blue.
fn colour_write_mask(mask: u8, fragment_enabled: bool) -> vk::ColorComponentFlags {
    if !fragment_enabled {
        return vk::ColorComponentFlags::empty();
    }
    let mut out = vk::ColorComponentFlags::empty();
    if mask & 0x1 != 0 {
        out |= vk::ColorComponentFlags::A;
    }
    if mask & 0x2 != 0 {
        out |= vk::ColorComponentFlags::R;
    }
    if mask & 0x4 != 0 {
        out |= vk::ColorComponentFlags::G;
    }
    if mask & 0x8 != 0 {
        out |= vk::ColorComponentFlags::B;
    }
    out
}

/// The guest cull mode as Vulkan cull flags, against
/// `FrontFace::CLOCKWISE` (see the pipeline creation for why that
/// front-face choice keeps this mapping, the stencil faces and the
/// shader's `front_facing` in the wgpu renderer's measured sense):
/// guest CW discards the back face, guest CCW the front. An unknown
/// mode refuses rather than drawing both windings.
fn cull_flags(mode: u32) -> Option<vk::CullModeFlags> {
    Some(match mode {
        0 => vk::CullModeFlags::NONE,
        1 => vk::CullModeFlags::BACK,
        2 => vk::CullModeFlags::FRONT,
        _ => return None,
    })
}

/// One guest texture address mode as a Vulkan address mode, or `None`
/// for the border variants: their border colour is not modelled, and
/// clamping to the edge (the wgpu approximation) is not exact.
fn address_mode(mode: u32) -> Option<vk::SamplerAddressMode> {
    Some(match mode {
        0 => vk::SamplerAddressMode::REPEAT,
        1 => vk::SamplerAddressMode::MIRRORED_REPEAT,
        2 => vk::SamplerAddressMode::CLAMP_TO_EDGE,
        3 => vk::SamplerAddressMode::MIRROR_CLAMP_TO_EDGE,
        _ => return None,
    })
}

/// Whether raw stencil words are the guest default (always, keep), so
/// they need no stencil attachment to be reproduced.
fn stencil_is_default(words: &[u32; 14], two_sided: bool) -> bool {
    let face = |o: usize| {
        (words[o] >> 25) & 0x7 == 7 && words[o + 1..o + 4].iter().all(|op| op & 0x7 == 0)
    };
    face(0) && (!two_sided || face(7))
}

fn stencil_face(words: &[u32; 14], offset: usize) -> vk::StencilOpState {
    vk::StencilOpState::default()
        .fail_op(stencil_op(words[offset + 1]))
        .pass_op(stencil_op(words[offset + 3]))
        .depth_fail_op(stencil_op(words[offset + 2]))
        .compare_op(compare_op(words[offset] >> 25))
        .compare_mask(words[offset + 4] & 0xff)
        .write_mask(words[offset + 5] & 0xff)
        .reference(words[offset + 6] & 0xff)
}

/// The depth format a GXM scene attachment takes: stencil-capable
/// first, unlike the presentation quad, because guest stencil state
/// must have somewhere to land.
fn choose_gxm_depth_format(offered: &[(vk::Format, vk::FormatFeatureFlags)]) -> Option<vk::Format> {
    const PREFERRED: [vk::Format; 4] = [
        vk::Format::D32_SFLOAT_S8_UINT,
        vk::Format::D24_UNORM_S8_UINT,
        vk::Format::D32_SFLOAT,
        vk::Format::D16_UNORM,
    ];
    PREFERRED.into_iter().find(|format| {
        offered.iter().any(|(candidate, features)| {
            candidate == format
                && features.contains(vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT)
        })
    })
}

fn depth_aspect(format: vk::Format) -> vk::ImageAspectFlags {
    if matches!(
        format,
        vk::Format::D32_SFLOAT_S8_UINT | vk::Format::D24_UNORM_S8_UINT
    ) {
        vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL
    } else {
        vk::ImageAspectFlags::DEPTH
    }
}

fn has_stencil(format: vk::Format) -> bool {
    depth_aspect(format).contains(vk::ImageAspectFlags::STENCIL)
}

/// Whole-surface depth-stencil copy regions: one per aspect,
/// because a copy region names a single aspect even when the
/// format carries both.
fn depth_copy_regions(format: vk::Format, width: u32, height: u32) -> Vec<vk::ImageCopy> {
    let mut aspects = vec![vk::ImageAspectFlags::DEPTH];
    if has_stencil(format) {
        aspects.push(vk::ImageAspectFlags::STENCIL);
    }
    aspects
        .into_iter()
        .map(|aspect| {
            let layers = vk::ImageSubresourceLayers {
                aspect_mask: aspect,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            };
            vk::ImageCopy::default()
                .src_subresource(layers)
                .dst_subresource(layers)
                .extent(vk::Extent3D {
                    width,
                    height,
                    depth: 1,
                })
        })
        .collect()
}

/// Diagnostic knobs that would change the picture the wgpu path draws
/// for this scene. The direct path is measured against that picture,
/// so while one is set the scene stays there instead of silently
/// ignoring the knob.
fn diagnostic_knob_set() -> bool {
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

/// Identity of one shader pair plus the fixed-function state the
/// published pair key folds in, for memoising that key. The entry keeps
/// both blob `Arc`s, which is what makes the pointers safe to identify
/// them by.
#[derive(PartialEq, Eq, Hash)]
struct PairIdentity {
    vptr: usize,
    vlen: usize,
    fptr: usize,
    flen: usize,
    pptr: usize,
    plen: usize,
    blend: [u8; 7],
    depth_write: bool,
    depth_func: u32,
    depth_bias: (i32, i32),
    fragment_program_enabled: bool,
    dual_source: bool,
}

/// The published pair key: FNV-1a over both containers, the patched
/// container, the blend equation and the depth state. The same value
/// the wgpu path names pairs by in every diagnostic.
fn pair_key_value(gxp: &GxpRecompile) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let depth = [
        gxp.depth_write as u8,
        (gxp.depth_func >> 22) as u8 & 0x7,
        gxp.fragment_program_enabled as u8,
        draw_dual_source(gxp) as u8,
    ];
    for b in gxp
        .vprog
        .iter()
        .chain(gxp.fprog.iter())
        .chain(gxp.fprog_patched_vprog.iter())
        .chain(gxp.blend_state.iter())
        .chain(depth.iter())
    {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// The per-pass clip-`w` sign verdict and depth fit, measured the same
/// way the wgpu path measures them: interpreting each pair's vertex
/// program over its own mesh, voting over the pass's perspective draws,
/// settling per target address and extent once evidence exists. The
/// measurement itself is shared (`measure_clip`); only the verdict
/// state lives here, beside the pipelines it feeds.
struct ClipVerdict {
    mode: NegW,
    by_key: HashMap<u64, Option<ClipStats>>,
    retry: HashMap<u64, u32>,
    by_target: HashMap<(u32, u32, u32), (bool, (f32, f32))>,
    pair_keys: HashMap<PairIdentity, (u64, Arc<[u8]>, Arc<[u8]>, Arc<[u8]>)>,
}

impl ClipVerdict {
    fn new() -> Self {
        Self {
            mode: match vitars_platform::knobs::var("VITARS_GXP_NEGW")
                .ok()
                .as_deref()
            {
                Some("0") | Some("off") => NegW::Off,
                Some("negate") => NegW::Negate,
                Some("force") => NegW::Force,
                _ => NegW::Auto,
            },
            by_key: HashMap::new(),
            retry: HashMap::new(),
            by_target: HashMap::new(),
            pair_keys: HashMap::new(),
        }
    }

    fn pair_key(&mut self, gxp: &GxpRecompile) -> u64 {
        let id = PairIdentity {
            vptr: gxp.vprog.as_ptr() as usize,
            vlen: gxp.vprog.len(),
            fptr: gxp.fprog.as_ptr() as usize,
            flen: gxp.fprog.len(),
            pptr: gxp.fprog_patched_vprog.as_ptr() as usize,
            plen: gxp.fprog_patched_vprog.len(),
            blend: gxp.blend_state,
            depth_write: gxp.depth_write,
            depth_func: gxp.depth_func,
            depth_bias: gxp.depth_bias,
            fragment_program_enabled: gxp.fragment_program_enabled,
            dual_source: draw_dual_source(gxp),
        };
        if let Some((key, _, _, _)) = self.pair_keys.get(&id) {
            return *key;
        }
        if self.pair_keys.len() >= 4096 {
            self.pair_keys.clear();
        }
        let key = pair_key_value(gxp);
        self.pair_keys.insert(
            id,
            (
                key,
                gxp.vprog.clone(),
                gxp.fprog.clone(),
                gxp.fprog_patched_vprog.clone(),
            ),
        );
        key
    }

    /// Whether one pair takes the pass correction: a measured pair
    /// with a projection, or one entirely behind the eye, does; an
    /// unmeasured pair follows the pass.
    fn pair_takes(&self, key: u64) -> bool {
        match self.by_key.get(&key) {
            Some(Some(stats)) => stats.depth_fit.is_some() || stats.in_front == 0,
            _ => true,
        }
    }

    /// Decide this pass's verdict and depth fit.
    fn decide(&mut self, scene: &RenderScene) -> (bool, (f32, f32)) {
        match self.mode {
            NegW::Off => return (false, DEPTH_FIT_RECIP_W),
            NegW::Force => return (true, DEPTH_FIT_RECIP_W),
            NegW::Auto | NegW::Negate => {}
        }
        let target = scene
            .target
            .as_ref()
            .map(|t| (t.data_addr, t.width, t.height))
            .unwrap_or((0, 0, 0));
        if let Some(&decided) = self.by_target.get(&target) {
            return decided;
        }
        let (mut in_front, mut behind) = (0usize, 0usize);
        let (mut in_front_p, mut behind_p) = (0usize, 0usize);
        let (mut fit, mut best_spread) = (None, 0.0f32);
        for draw in &scene.draws {
            let Some(gxp) = draw.gxp.as_ref() else {
                continue;
            };
            if gxp.viewport_enable == SCE_GXM_VIEWPORT_DISABLED {
                continue;
            }
            let key = self.pair_key(gxp);
            let stats = match self.by_key.get(&key) {
                Some(stats) => stats.clone(),
                None => {
                    if self.retry.len() >= 4096 {
                        self.retry.clear();
                    }
                    let seen = self.retry.entry(key).or_insert(0);
                    *seen = seen.saturating_add(1);
                    if !seen.is_power_of_two() && !crate::gpu_state::gxp_clip_retry_every_frame() {
                        continue;
                    }
                    let stats = measure_clip(gxp, key);
                    let empty = stats
                        .as_ref()
                        .is_some_and(|s| s.in_front == 0 && s.behind == 0);
                    if !empty {
                        if self.by_key.len() >= 4096 {
                            self.by_key.clear();
                        }
                        self.by_key.insert(key, stats.clone());
                    }
                    stats
                }
            };
            let Some(stats) = stats else { continue };
            in_front += stats.in_front;
            behind += stats.behind;
            if let Some(f) = stats.depth_fit {
                in_front_p += stats.in_front;
                behind_p += stats.behind;
                if stats.w_spread > best_spread {
                    best_spread = stats.w_spread;
                    fit = Some(f);
                }
            }
        }
        let whole_pass = behind > 0 && in_front == 0;
        let perspective = behind_p > 0 && in_front_p == 0;
        let correct = if in_front_p + behind_p > 0 {
            perspective
        } else {
            whole_pass
        };
        let decided = (correct, fit.unwrap_or(DEPTH_FIT_RECIP_W));
        if in_front + behind > 0 {
            if self.by_target.len() >= 1024 {
                self.by_target.clear();
            }
            self.by_target.insert(target, decided);
        }
        decided
    }
}

/// Everything baked into one Vulkan pipeline, compared exactly on a
/// cache lookup: program contents, the link options this slice varies,
/// the vertex layout it repacks to, the sampler units it declares, the
/// SA extents and the guest fixed-function state.
#[derive(PartialEq)]
struct PipelineKey {
    vprog: Arc<[u8]>,
    fprog: Arc<[u8]>,
    patched: Arc<[u8]>,
    colour_masked_off: bool,
    /// `(location, base lane, guest format, guest components, surplus
    /// fill bits)` per linked attribute, in location order.
    vertex_layout: Vec<(u32, u32, u8, u8, [u32; 4])>,
    sampler_units: Vec<u8>,
    vsa_lanes: u32,
    fsa_lanes: u32,
    blend_state: [u8; 7],
    fragment_program_enabled: bool,
    depth_write: bool,
    depth_func: u32,
    depth_bias: (i32, i32),
    cull_mode: u32,
    stencil: [u32; 14],
    two_sided: bool,
    depth_format: vk::Format,
    /// The attachments' sample count: the pipeline's multisample
    /// state and its render pass must agree on it exactly.
    samples: u32,
}

struct CachedPipeline {
    key: PipelineKey,
    layouts: [vk::DescriptorSetLayout; 4],
    module: vk::ShaderModule,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
}

impl CachedPipeline {
    fn destroy(&self, device: &ash::Device) {
        // SAFETY: the owner idled the device first, and every handle
        // here was created on it by `create_pipeline`.
        unsafe {
            device.destroy_pipeline(self.pipeline, None);
            device.destroy_pipeline_layout(self.layout, None);
            device.destroy_shader_module(self.module, None);
            for layout in self.layouts {
                device.destroy_descriptor_set_layout(layout, None);
            }
        }
    }
}

/// One cached composition-seed pipeline, by sample count and
/// depth format: a fullscreen texel load that writes the
/// retained colour into every sample of a multisampled pass
/// before the guest draws compose onto it. The resolve then
/// hands uncovered texels back exactly as retained, which a
/// clear or a load of undefined samples could not.
struct CachedSeed {
    samples: u32,
    depth_format: vk::Format,
    set_layout: vk::DescriptorSetLayout,
    module: vk::ShaderModule,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
}

impl CachedSeed {
    fn destroy(&self, device: &ash::Device) {
        // SAFETY: the owner idled the device first, and every handle
        // here was created on it by `seed_pipeline`.
        unsafe {
            device.destroy_pipeline(self.pipeline, None);
            device.destroy_pipeline_layout(self.layout, None);
            device.destroy_shader_module(self.module, None);
            device.destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}

/// One sampler state, exactly as created.
#[derive(PartialEq, Eq, Hash, Clone, Copy)]
struct SamplerKey {
    min_linear: bool,
    mag_linear: bool,
    mip_linear: bool,
    addr_u: u32,
    addr_v: u32,
    lod_min: u32,
    max_lod_bits: u32,
}

/// One staging-to-image copy of a planned texture: one mip
/// level of one array layer, at its staging offset.
#[derive(Clone, Copy)]
struct PlannedCopy {
    offset: u64,
    width: u32,
    height: u32,
    level: u32,
    layer: u32,
}

/// One texture image a scene uploads or converts, deduplicated
/// within the scene.
struct PlannedTexture {
    width: u32,
    height: u32,
    levels: u32,
    /// Array layers: six for a cube map, one otherwise.
    layers: u32,
    cube: bool,
    format: vk::Format,
    /// Level-0 decoded bytes, kept so a dedupe hit is verified against
    /// the actual pixels rather than trusting the texture key alone.
    /// Empty for a depth conversion, whose dedupe names its spec
    /// and source image instead.
    source: Vec<u8>,
    copies: Vec<PlannedCopy>,
    /// The retained depth-stencil surface this image is converted
    /// from before the pass, when the binding samples one.
    depth_sample: Option<DepthSamplePlan>,
}

/// The upload shape of one bound texture: the Vulkan format
/// its texel seam spells, the layers and levels its image
/// takes, and the decoded byte count that shape expects.
struct TextureShape {
    format: vk::Format,
    /// Image array layers: six for a cube, one otherwise.
    layers: u32,
    /// Faces the decoded source actually carries: one for a
    /// flat texture replicated onto a cube sampler's faces.
    faces: u32,
    cube: bool,
    levels: u32,
    bytes_per_texel: usize,
    expected_bytes: usize,
}

/// Judge one bound texture's shape against the sampler that
/// reads it. A cube sampler takes the six square faces the
/// guest captured, stacked in the decoded source in face
/// order, at one level: the sampler's LOD clamp then pins
/// every sample to that level, as the guest's own chain is
/// not decoded. A flat square texture bound to a cube unit -
/// the dummy a title binds when the effect that unit feeds
/// is switched off - is replicated into all six faces, as
/// on the wgpu path, rather than refusing the scene whole.
/// A 2D sampler takes one face. The float
/// seams upload in their exact formats at eight bytes a
/// texel; gamma selects the sRGB spelling for RGBA8 alone,
/// as on the wgpu path. Anything else - a face count or
/// extent the sampler cannot name, an extent past the
/// device's image limits - is `None`, and the scene refuses
/// whole rather than binding a view of the wrong dimension.
fn texture_shape(
    texture: &GxmTexture,
    cube_sampler: bool,
    limits: &vk::PhysicalDeviceLimits,
) -> Option<TextureShape> {
    let cube = match (cube_sampler, texture.faces) {
        (true, 6 | 1) => true,
        (false, 1) => false,
        _ => return None,
    };
    if texture.width == 0 || texture.height == 0 {
        return None;
    }
    if cube {
        if texture.width != texture.height
            || texture.width > limits.max_image_dimension_cube
            || limits.max_image_array_layers < 6
        {
            return None;
        }
    } else if texture.width > limits.max_image_dimension2_d
        || texture.height > limits.max_image_dimension2_d
    {
        return None;
    }
    let format = match texture.texel {
        TexelSeam::Rgba16Float => vk::Format::R16G16B16A16_SFLOAT,
        TexelSeam::Rg32Float => vk::Format::R32G32_SFLOAT,
        TexelSeam::Rgba8 if texture.gamma => vk::Format::R8G8B8A8_SRGB,
        TexelSeam::Rgba8 => vk::Format::R8G8B8A8_UNORM,
    };
    let bytes_per_texel = texture.texel.bytes_per_texel();
    let expected_bytes = (texture.width as usize)
        .checked_mul(texture.height as usize)?
        .checked_mul(bytes_per_texel)?
        .checked_mul(texture.faces as usize)?;
    let levels = if cube {
        1
    } else if mips_for_texture(texture) {
        32 - texture.width.max(texture.height).max(1).leading_zeros()
    } else {
        1
    };
    Some(TextureShape {
        format,
        layers: if cube { 6 } else { 1 },
        faces: texture.faces,
        cube,
        levels,
        bytes_per_texel,
        expected_bytes,
    })
}

/// Whether sampling `texture` at `levels` can filter linearly:
/// magnification and minification always can, mip filtering
/// only across a chain the sampler may actually reach.
fn texture_filter_linear(texture: &GxmTexture, levels: u32) -> bool {
    texture.min_filter_linear
        || texture.mag_filter_linear
        || (texture.mip_filter != 0 && levels > 1)
}

/// Whether a format's optimal-tiling features carry an
/// uploaded sampled image, filtering linearly when asked.
fn texture_format_usable(features: vk::FormatFeatureFlags, linear: bool) -> bool {
    let mut required =
        vk::FormatFeatureFlags::SAMPLED_IMAGE | vk::FormatFeatureFlags::TRANSFER_DST;
    if linear {
        required |= vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR;
    }
    features.contains(required)
}

/// Whether a format's image properties carry one texture
/// shape's extent, layers and levels.
fn texture_format_fits(
    properties: &vk::ImageFormatProperties,
    texture: &GxmTexture,
    shape: &TextureShape,
) -> bool {
    texture.width <= properties.max_extent.width
        && texture.height <= properties.max_extent.height
        && shape.layers <= properties.max_array_layers
        && shape.levels <= properties.max_mip_levels
}

/// The guest byte range a texture's faces occupy, saturating:
/// the row pitch or the decoded row, whichever is wider,
/// over every face. Judged for overlap against surfaces the
/// GPU wrote, where understating the range would sample
/// stale guest bytes.
fn texture_guest_bytes(texture: &GxmTexture) -> u64 {
    (texture.row_bytes as u64)
        .max(texture.width as u64 * texture.texel.bytes_per_texel() as u64)
        .saturating_mul(texture.height.max(1) as u64)
        .saturating_mul(texture.faces.max(1) as u64)
}

/// Plan the 1x1 zero texel an unbound sampler unit binds,
/// six layers deep for a cube unit, deduplicated by shape
/// within the scene.
fn plan_dummy_texture(planned: &mut PlannedScene, cube: bool) -> PlanResult<usize> {
    if let Some(index) = planned
        .textures
        .iter()
        .position(|texture| texture.cube == cube && texture.width == 1 && texture.source == [0; 4])
    {
        return Ok(index);
    }
    let layers = if cube { 6 } else { 1 };
    let mut copies = Vec::with_capacity(layers as usize);
    for layer in 0..layers {
        let offset = arena_push(&mut planned.staging, &[0; 4], 4)?;
        copies.push(PlannedCopy { offset, width: 1, height: 1, level: 0, layer });
    }
    let index = planned.textures.len();
    planned.textures.push(PlannedTexture {
        width: 1,
        height: 1,
        levels: 1,
        layers,
        cube,
        format: vk::Format::R8G8B8A8_UNORM,
        source: vec![0; 4],
        copies,
        depth_sample: None,
    });
    Ok(index)
}

/// One depth conversion planned whole: the guest texel shape,
/// the retained surface it reads (resting in transfer-source
/// layout, as a load source does) and the cached conversion
/// pipeline that writes it.
struct DepthSamplePlan {
    spec: DepthSampleSpec,
    source: vk::Image,
    source_format: vk::Format,
    convert: usize,
}

/// One cached depth-conversion pipeline, by spec and output
/// format: its descriptor layout, module, layout, pipeline
/// and the single-attachment render pass it draws through.
struct CachedDepthConvert {
    spec: DepthSampleSpec,
    format: vk::Format,
    set_layout: vk::DescriptorSetLayout,
    module: vk::ShaderModule,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    render_pass: vk::RenderPass,
}

impl CachedDepthConvert {
    fn destroy(&self, device: &ash::Device) {
        // SAFETY: the owner idled the device first, and every
        // handle here was created on it by `depth_convert`.
        unsafe {
            device.destroy_pipeline(self.pipeline, None);
            device.destroy_pipeline_layout(self.layout, None);
            device.destroy_shader_module(self.module, None);
            device.destroy_descriptor_set_layout(self.set_layout, None);
            device.destroy_render_pass(self.render_pass, None);
        }
    }
}

/// One draw, planned whole before any Vulkan object for the scene
/// exists: pipeline, arena offsets, descriptor contents, viewport,
/// scissor and stencil references.
struct PlannedDraw {
    pipeline: usize,
    vertex_offset: u64,
    index_offset: u64,
    index_count: u32,
    index_type: vk::IndexType,
    /// `(set, binding, arena offset, range)` uniform bindings.
    uniforms: Vec<(u32, u32, u64, u64)>,
    /// `(binding in set 2, texture index, sampler)` sampled images;
    /// the sampler binding follows each image binding.
    textures: Vec<(u32, usize, vk::Sampler)>,
    viewport: vk::Viewport,
    scissor: vk::Rect2D,
    stencil_refs: (u32, u32),
    /// Arena offset of this draw's depth block, patched with the clip
    /// verdict once every draw has planned (see `plan_scene`).
    depth_block_offset: u64,
    pair_key: u64,
    viewport_enabled: bool,
}

/// What a scene's colour target starts from: a clear, or the exact
/// image an earlier pass in the same chain left in that target,
/// seeded back in so the scene composes onto it. Depth and stencil
/// have their own start: a clear, or the retained surface a
/// FORCE_LOAD scene names (see `DepthIntent`).
enum ColourStart {
    Clear([f32; 4]),
    Load(Vec<u8>),
}

impl ColourStart {
    fn loads(&self) -> bool {
        matches!(self, Self::Load(_))
    }
}

/// Colour images kept across frames, keyed by the target's whole
/// identity - address, extent, pitch, format, gamma and multisample
/// state - because any of those changing at the address is a
/// reinterpretation, not the same surface. The tiler loads the
/// colour surface at `sceGxmBeginScene`, so a target a title
/// accumulates into - a loading card behind a spinner quad, an
/// ambient atlas painted a slot per frame - keeps what earlier
/// frames put there; clearing its first pass every frame is the
/// one loss nothing later can recover. This mirrors the wgpu
/// chain's kept display and render-target images, cleared only
/// when the image is new. The readback of each drawn pass is the
/// retained image, so no extra GPU copy is kept.
///
/// Records commit only when a whole chain drew: a refused frame is
/// drawn by the software chain instead, another writer of these
/// surfaces, so its named targets are invalidated rather than left
/// holding a pre-software or intermediate image. Bounded by a
/// byte cap (past it the store clears wholesale, at chain end,
/// never under a live frame) and by age, matching the wgpu
/// reclaim, so an address recycled long after its last draw does
/// not resurrect.
struct RetainedTargets {
    images: HashMap<RetainedKey, RetainedImage>,
    bytes: usize,
    frame: u64,
}

/// One retained surface's identity: address, extent, pitch, format
/// and gamma. The sample state is not part of it: what is kept is
/// the resolved image either way, so a title whose multisampled
/// world pass and single-sample overlay pass share an address
/// composes onto the same surface across the change, as on the
/// wgpu chain.
type RetainedKey = (u32, u32, u32, u32, u32, bool);

struct RetainedImage {
    rgba: Vec<u8>,
    touched: u64,
}

fn retained_key(target: &RttTarget) -> RetainedKey {
    (
        target.data_addr,
        target.width,
        target.height,
        target.stride_px,
        target.format,
        target.gamma,
    )
}

/// Retained colour cap: three 960x544 frames are about 6 MiB, so
/// this holds display buffers plus accumulation atlases without
/// letting a title that renders into ever-new addresses grow the
/// store without bound.
const RETAINED_CAP: usize = 64 << 20;

/// Frames an untouched retained image survives, as on the wgpu
/// chain's reclaim.
const RETAINED_TTL_FRAMES: u64 = 1800;

impl RetainedTargets {
    fn new() -> Self {
        Self { images: HashMap::new(), bytes: 0, frame: 0 }
    }

    /// A new frame chain: age the store and drop images nothing
    /// has touched past the reclaim horizon.
    fn begin_frame(&mut self) {
        self.frame += 1;
        let frame = self.frame;
        let count = self.images.len();
        self.images
            .retain(|_, image| frame - image.touched <= RETAINED_TTL_FRAMES);
        if self.images.len() != count {
            self.bytes = self.images.values().map(|image| image.rgba.len()).sum();
        }
    }

    /// A first pass into `key` starts from the retained image when
    /// one is held under that exact identity, and from `clear`
    /// when the image is new or the clear-every-frame A/B knob
    /// asks for the old behaviour.
    fn start(
        &mut self,
        key: RetainedKey,
        clear: [f32; 4],
        clear_every_frame: bool,
    ) -> ColourStart {
        match self.images.get_mut(&key) {
            Some(image) if !clear_every_frame => {
                image.touched = self.frame;
                ColourStart::Load(image.rgba.clone())
            }
            _ => ColourStart::Clear(clear),
        }
    }

    /// The retained image at an exact address and extent, for a
    /// sample naming it, with the pitch its descriptor must match.
    fn sample(&mut self, addr: u32, width: u32, height: u32) -> Option<(u32, Vec<u8>)> {
        let key = *self
            .images
            .keys()
            .find(|key| key.0 == addr && key.1 == width && key.2 == height)?;
        let image = self.images.get_mut(&key)?;
        image.touched = self.frame;
        Some((key.3, image.rgba.clone()))
    }

    /// Keep a drawn pass's readback as its target's image for the
    /// next frame, invalidating any other retained surface whose
    /// guest range overlaps it: that image is no longer what the
    /// address holds. An image larger than the whole cap is not
    /// kept, and still invalidates what it overwrote.
    fn record(&mut self, key: RetainedKey, rgba: &[u8]) {
        let range = surface_bytes(key.3, key.1, key.2);
        self.images.retain(|other, image| {
            let keep = *other == key
                || !ranges_overlap(key.0, range, other.0, surface_bytes(other.3, other.1, other.2));
            if !keep {
                self.bytes -= image.rgba.len();
            }
            keep
        });
        if rgba.len() > RETAINED_CAP {
            if let Some(old) = self.images.remove(&key) {
                self.bytes -= old.rgba.len();
            }
            return;
        }
        let replaced = self.images.get(&key).map_or(0, |image| image.rgba.len());
        if self.bytes - replaced + rgba.len() > RETAINED_CAP {
            self.images.clear();
            self.bytes = 0;
        } else {
            self.bytes -= replaced;
        }
        self.bytes += rgba.len();
        self.images.insert(
            key,
            RetainedImage { rgba: rgba.to_vec(), touched: self.frame },
        );
    }

    /// Drop every retained surface overlapping a named target: a
    /// frame this renderer refused was drawn by another writer, so
    /// nothing retained under its targets is still the surface.
    fn invalidate(&mut self, target: &RttTarget) {
        let range = surface_bytes(target.stride_px, target.width, target.height);
        self.invalidate_range(target.data_addr, range);
    }

    /// Drop every retained surface overlapping a guest range: a
    /// refused frame's depth surface is another writer of that
    /// memory too.
    fn invalidate_range(&mut self, addr: u32, range: u64) {
        self.images.retain(|key, image| {
            let keep = !ranges_overlap(addr, range, key.0, surface_bytes(key.3, key.1, key.2));
            if !keep {
                self.bytes -= image.rgba.len();
            }
            keep
        });
    }
}

/// One retained depth-stencil surface's identity: guest depth
/// address, extent and the Vulkan depth format it was stored in.
/// A load at another extent or format is another surface, not a
/// reinterpretation of this one.
type DepthKey = (u32, u32, u32, i32);

fn depth_key(addr: u32, width: u32, height: u32, format: vk::Format) -> DepthKey {
    (addr, width, height, format.as_raw())
}

/// Estimated retained size of one depth-stencil surface, at the
/// widest format this renderer chooses: the cap accounting only,
/// never a guest layout claim.
fn depth_bytes(width: u32, height: u32) -> usize {
    (width as usize)
        .saturating_mul(height as usize)
        .saturating_mul(8)
}

/// Retained depth-stencil cap, as for colour: a display-sized
/// surface is about 4 MiB at the estimate above, so this holds a
/// deferred frame's hand-offs without growing without bound.
const DEPTH_RETAINED_CAP: usize = 64 << 20;

/// What one scene asks of depth retention: the surface a
/// FORCE_LOAD scene starts from, and the surface a FORCE_STORE
/// scene leaves behind. This mirrors the wgpu chain's hand-off
/// exactly, gates included: a scene with no draws produces no
/// pass there, so neither bit acts, while a scene whose draws
/// all skip still begins and ends its pass and loads and stores
/// as named; both bits are no-ops when the scene names no depth
/// surface (`depth_addr` zero, whatever a split load address
/// says), the load reads the split load surface when one is
/// named and the scene's own otherwise, and the store always
/// names the scene's own. A load with nothing retained under
/// its key starts cleared, as there; nothing is read from or
/// written to guest memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DepthIntent {
    load: Option<DepthKey>,
    store: Option<DepthKey>,
}

fn depth_intent(
    scene: &RenderScene,
    width: u32,
    height: u32,
    format: vk::Format,
    zls_on: bool,
) -> DepthIntent {
    if !zls_on || scene.depth_addr == 0 || scene.draws.is_empty() {
        return DepthIntent {
            load: None,
            store: None,
        };
    }
    let load = (scene.zls_control & 0x2 != 0).then(|| {
        let from = if scene.depth_load_addr != 0 {
            scene.depth_load_addr
        } else {
            scene.depth_addr
        };
        depth_key(from, width, height, format)
    });
    let store =
        (scene.zls_control & 0x4 != 0).then(|| depth_key(scene.depth_addr, width, height, format));
    DepthIntent { load, store }
}

/// Depth-stencil surfaces kept as GPU images, keyed by
/// [`DepthKey`]: the wgpu chain's saved depth, held here as
/// images in transfer-source layout, ready for a load copy.
/// Generic over the payload so the bookkeeping - staging,
/// commit, cap, age, invalidation - is testable without a
/// device; the renderer instantiates it with `DepthImage` and
/// destroys through the callback every removal goes through.
///
/// Three stores serve one chain: staged stores land in a
/// pending store a later load pass in the same chain already
/// reads, and only a chain that drew whole commits them here;
/// a surface a later pass samples but the guest never stored
/// lands in a sampled store that lives for the chain alone,
/// so sampling it never makes it loadable across frames. A
/// refused chain discards both and invalidates the named
/// surfaces, because the software chain drew that frame instead.
/// Bounded like the colour store: past the cap the store clears
/// wholesale at commit, never under a live chain, and untouched
/// surfaces age out on the same horizon.
struct DepthStore<T> {
    entries: HashMap<DepthKey, DepthEntry<T>>,
    bytes: usize,
    frame: u64,
    /// Staging order, so a commit drains in pass order: cap
    /// eviction and cross-surface invalidation then replay the
    /// chain's writes in the order the guest made them.
    next_seq: u64,
}

struct DepthEntry<T> {
    payload: T,
    /// The separate stencil plane's guest address, 0 when the
    /// surface has none: invalidation and stencil sampling name
    /// the surface by it, the key names only the depth plane.
    stencil_addr: u32,
    bytes: usize,
    touched: u64,
    seq: u64,
}

/// A retained surface's guest byte extent, for overlap: the depth
/// plane at four bytes a texel.
fn depth_guest_bytes(key: DepthKey) -> u64 {
    (key.1 as u64)
        .saturating_mul(key.2 as u64)
        .saturating_mul(4)
}

/// A retained surface's stencil plane extent: one byte a texel.
fn stencil_guest_bytes(key: DepthKey) -> u64 {
    (key.1 as u64).saturating_mul(key.2 as u64)
}

/// Whether either plane of the surface `key` and `stencil_addr`
/// name overlaps a guest range.
fn surface_overlaps(key: DepthKey, stencil_addr: u32, addr: u32, range: u64) -> bool {
    ranges_overlap(addr, range, key.0, depth_guest_bytes(key))
        || ranges_overlap(addr, range, stencil_addr, stencil_guest_bytes(key))
}

impl<T> DepthStore<T> {
    fn new() -> Self {
        Self {
            entries: HashMap::new(),
            bytes: 0,
            frame: 0,
            next_seq: 0,
        }
    }

    /// A new frame chain: age the store and drop surfaces
    /// nothing has touched past the reclaim horizon.
    fn begin_frame(&mut self, destroy: &mut dyn FnMut(T)) {
        self.frame += 1;
        let frame = self.frame;
        let expired: Vec<DepthKey> = self
            .entries
            .iter()
            .filter(|(_, entry)| frame - entry.touched > RETAINED_TTL_FRAMES)
            .map(|(key, _)| *key)
            .collect();
        for key in expired {
            if let Some(entry) = self.entries.remove(&key) {
                self.bytes -= entry.bytes;
                destroy(entry.payload);
            }
        }
    }

    fn peek(&self, key: &DepthKey) -> Option<&T> {
        self.entries.get(key).map(|entry| &entry.payload)
    }

    /// Mark a surface used this frame, so a hand-off a title
    /// makes every frame never ages out under it.
    fn touch(&mut self, key: &DepthKey) {
        if let Some(entry) = self.entries.get_mut(key) {
            entry.touched = self.frame;
        }
    }

    /// Stage a store inside a chain: replace the same surface
    /// and invalidate overlapping ones, but enforce no cap - a
    /// later pass in the chain may still load what was staged,
    /// and the cap is a commit-time bound.
    fn stage(
        &mut self,
        key: DepthKey,
        stencil_addr: u32,
        payload: T,
        bytes: usize,
        destroy: &mut dyn FnMut(T),
    ) {
        self.invalidate_overlapping(key, stencil_addr, destroy);
        if let Some(old) = self.entries.remove(&key) {
            self.bytes -= old.bytes;
            destroy(old.payload);
        }
        self.bytes += bytes;
        let seq = self.next_seq;
        self.next_seq += 1;
        self.entries.insert(
            key,
            DepthEntry {
                payload,
                stencil_addr,
                bytes,
                touched: self.frame,
                seq,
            },
        );
    }

    /// Commit one staged surface: as `stage`, plus the cap. A
    /// surface larger than the whole cap is not kept, and still
    /// invalidates what it overwrote; past the cap the store
    /// clears wholesale rather than evicting under a live chain.
    fn record(
        &mut self,
        key: DepthKey,
        stencil_addr: u32,
        payload: T,
        bytes: usize,
        destroy: &mut dyn FnMut(T),
    ) {
        self.invalidate_overlapping(key, stencil_addr, destroy);
        if bytes > DEPTH_RETAINED_CAP {
            if let Some(old) = self.entries.remove(&key) {
                self.bytes -= old.bytes;
                destroy(old.payload);
            }
            destroy(payload);
            return;
        }
        let replaced = self.entries.get(&key).map_or(0, |entry| entry.bytes);
        if self.bytes - replaced + bytes > DEPTH_RETAINED_CAP {
            self.discard(destroy);
        } else if let Some(old) = self.entries.remove(&key) {
            self.bytes -= old.bytes;
            destroy(old.payload);
        }
        self.bytes += bytes;
        let seq = self.next_seq;
        self.next_seq += 1;
        self.entries.insert(
            key,
            DepthEntry {
                payload,
                stencil_addr,
                bytes,
                touched: self.frame,
                seq,
            },
        );
    }

    /// Drop every surface overlapping a guest range: a refused
    /// frame's named colour and depth surfaces were written by
    /// another writer.
    fn invalidate_range(&mut self, addr: u32, range: u64, destroy: &mut dyn FnMut(T)) {
        self.invalidate_range_except(addr, range, None, destroy);
    }

    /// As `invalidate_range`, sparing one key: the surface the
    /// same pass just staged, whose store is the later write
    /// when a pass's colour and depth surfaces overlap.
    fn invalidate_range_except(
        &mut self,
        addr: u32,
        range: u64,
        except: Option<DepthKey>,
        destroy: &mut dyn FnMut(T),
    ) {
        let dropped: Vec<DepthKey> = self
            .entries
            .iter()
            .filter(|(key, entry)| {
                Some(**key) != except && surface_overlaps(**key, entry.stencil_addr, addr, range)
            })
            .map(|(key, _)| *key)
            .collect();
        for key in dropped {
            if let Some(entry) = self.entries.remove(&key) {
                self.bytes -= entry.bytes;
                destroy(entry.payload);
            }
        }
    }

    /// Drop the surfaces a new store at `key` overwrites: any
    /// other retained surface whose guest range it overlaps is
    /// no longer what that address holds.
    fn invalidate_overlapping(
        &mut self,
        key: DepthKey,
        stencil_addr: u32,
        destroy: &mut dyn FnMut(T),
    ) {
        let dropped: Vec<DepthKey> = self
            .entries
            .iter()
            .filter(|(other, entry)| {
                **other != key
                    && (surface_overlaps(
                        **other,
                        entry.stencil_addr,
                        key.0,
                        depth_guest_bytes(key),
                    ) || surface_overlaps(
                        **other,
                        entry.stencil_addr,
                        stencil_addr,
                        stencil_guest_bytes(key),
                    ))
            })
            .map(|(other, _)| *other)
            .collect();
        for other in dropped {
            if let Some(entry) = self.entries.remove(&other) {
                self.bytes -= entry.bytes;
                destroy(entry.payload);
            }
        }
    }

    /// Empty the store, destroying every payload: a discarded
    /// pending store, or the wholesale clear past the cap.
    fn discard(&mut self, destroy: &mut dyn FnMut(T)) {
        self.bytes = 0;
        for (_, entry) in self.entries.drain() {
            destroy(entry.payload);
        }
    }

    /// Take every staged surface out for commit in staging
    /// order, so the commit replays the chain's stores in pass
    /// order rather than hash order.
    fn drain(&mut self) -> Vec<(DepthKey, DepthEntry<T>)> {
        self.bytes = 0;
        let mut staged: Vec<(DepthKey, DepthEntry<T>)> = self.entries.drain().collect();
        staged.sort_by_key(|(_, entry)| entry.seq);
        staged
    }
}

/// The surface a FORCE_LOAD starts from: a store staged
/// earlier in the chain is the newest at its key, and the
/// committed store answers otherwise.
fn depth_load<'a, T>(
    pending: &'a DepthStore<T>,
    committed: &'a DepthStore<T>,
    key: &DepthKey,
) -> Option<&'a T> {
    pending.peek(key).or_else(|| committed.peek(key))
}

/// Stage one pass's depth store, retiring every older surface
/// its guest range overwrites. Overlapping pending surfaces go
/// with the stage itself; overlapping committed surfaces go
/// now too, except the same key, which the staged store
/// shadows until commit replaces it - leaving any other
/// committed surface would let a later load in the chain fall
/// back to a shadow the store already overwrote. Retained
/// colour overlapping the depth surface is likewise no longer
/// what that memory holds. A chain that later refuses
/// invalidates its named depth surface whole, so retiring
/// these at stage time loses nothing a refusal would keep.
fn stage_depth<T>(
    pending: &mut DepthStore<T>,
    committed: &mut DepthStore<T>,
    sampled: &mut DepthStore<T>,
    retained: &mut RetainedTargets,
    key: DepthKey,
    stencil_addr: u32,
    payload: T,
    bytes: usize,
    destroy: &mut dyn FnMut(T),
) {
    pending.stage(key, stencil_addr, payload, bytes, destroy);
    committed.invalidate_overlapping(key, stencil_addr, destroy);
    // The stored surface is the newest at its planes: an older
    // surface kept only for a sample there no longer answers.
    sampled.invalidate_range(key.0, depth_guest_bytes(key), destroy);
    sampled.invalidate_range(stencil_addr, stencil_guest_bytes(key), destroy);
    retained.invalidate_range(key.0, depth_guest_bytes(key));
    retained.invalidate_range(stencil_addr, stencil_guest_bytes(key));
}

/// Retire the surfaces a drawn colour target overwrites:
/// pending depth stores from earlier passes, committed depth
/// and retained colour alike, so a later load or sample starts
/// cleared rather than resurrecting what the colour pass
/// replaced - a single scene's colour is not recorded, so
/// without this its target's older retained image would stand
/// stale behind it. The same pass's own staged depth store is
/// spared: within one pass the depth store is the later
/// write, matching the commit order that records colour
/// before committing depth. A chain that later refuses
/// invalidates its named colour target whole, so retiring
/// these at draw time loses nothing either; a chain that drew
/// records the new image at commit.
fn colour_written<T>(
    pending: &mut DepthStore<T>,
    committed: &mut DepthStore<T>,
    sampled: &mut DepthStore<T>,
    retained: &mut RetainedTargets,
    addr: u32,
    range: u64,
    keep_pending: Option<DepthKey>,
    keep_sampled: Option<DepthKey>,
    destroy: &mut dyn FnMut(T),
) {
    pending.invalidate_range_except(addr, range, keep_pending, destroy);
    committed.invalidate_range(addr, range, destroy);
    sampled.invalidate_range_except(addr, range, keep_sampled, destroy);
    retained.invalidate_range(addr, range);
}

/// Record one drawn pass's colour at chain commit, retiring
/// committed depth its target overwrites. Pending depth is
/// untouched: a store staged after this colour pass is the
/// later write and commits behind the record, retiring the
/// colour in turn; a store staged before it was already
/// retired when the colour pass drew.
fn record_colour<T>(
    retained: &mut RetainedTargets,
    committed: &mut DepthStore<T>,
    key: RetainedKey,
    rgba: &[u8],
    destroy: &mut dyn FnMut(T),
) {
    retained.record(key, rgba);
    committed.invalidate_range(
        key.0,
        surface_bytes(key.3, key.1, key.2),
        destroy,
    );
}

/// Commit a drawn chain's staged depth stores in pass order,
/// retiring retained colour each depth surface overwrites -
/// including colour recorded at this same commit from a pass
/// the store followed. A store too large for the cap still
/// wrote its guest surface, so its colour goes whether or not
/// the depth itself is kept.
fn commit_depth<T>(
    pending: &mut DepthStore<T>,
    committed: &mut DepthStore<T>,
    retained: &mut RetainedTargets,
    destroy: &mut dyn FnMut(T),
) {
    for (key, entry) in pending.drain() {
        retained.invalidate_range(key.0, depth_guest_bytes(key));
        retained.invalidate_range(entry.stencil_addr, stencil_guest_bytes(key));
        committed.record(key, entry.stencil_addr, entry.payload, entry.bytes, destroy);
    }
}

/// The guest range a scene's depth store writes, when it
/// stores at all: the same gates `depth_intent` spells, at the
/// colour target's extent, which is the depth attachment's.
fn depth_store_range(scene: &RenderScene, zls_on: bool) -> Option<(u32, u64)> {
    if !zls_on || scene.depth_addr == 0 || scene.draws.is_empty() || scene.zls_control & 0x4 == 0 {
        return None;
    }
    let target = scene.target.as_ref()?;
    Some((
        scene.depth_addr,
        (target.width as u64)
            .saturating_mul(target.height as u64)
            .saturating_mul(4),
    ))
}

/// One scene's depth writeback, planned whole: the guest
/// planes it names and the stride their rows land at.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DepthWritebackPlan {
    depth_addr: u32,
    stencil_addr: u32,
    width: u32,
    height: u32,
    stride_samples: u32,
    write_depth: bool,
    write_stencil: bool,
    /// The guest depth sample form, by `zlsControl` format.
    guest_format: u32,
}

/// Whether a scene's stored depth-stencil is read back for
/// guest memory, and in what plane form. Every published
/// format qualifies in its own sample form - `DF32`/`DF32M`
/// f32 depth, `S8` stencil alone, the `_S8` pair beside a
/// separate stencil plane, packed `S8D24`, `D16` - and only
/// linear, at a stride covering the pass,
/// within the caller's texel cap: a full-size surface is
/// consumed on the GPU and reading it back every frame would
/// stall for bytes no CPU reader walks, exactly the colour
/// writeback's rule. The `zlsControl` fields are the ones
/// `sceGxmDepthStencilSurfaceInit` packs: format at
/// `0x07EEE000`, type at `0x00011000` (0 is linear), stride
/// in samples at bits 10:3 as `stride / 32 - 1`.
fn depth_writeback_plan(
    scene: &RenderScene,
    zls_on: bool,
    cap_texels: u32,
) -> Option<DepthWritebackPlan> {
    if cap_texels == 0 || depth_store_range(scene, zls_on).is_none() {
        return None;
    }
    let target = scene.target.as_ref()?;
    let (width, height) = (target.width, target.height);
    if width == 0
        || height == 0
        || (width as u64).saturating_mul(height as u64) > cap_texels as u64
        || scene.zls_control & 0x0001_1000 != 0
    {
        return None;
    }
    let stride_samples = (((scene.zls_control >> 3) & 0xff) + 1) * 32;
    if stride_samples < width {
        return None;
    }
    let guest_format = scene.zls_control & 0x07EE_E000;
    let (write_depth, write_stencil) = match guest_format {
        // DF32, DF32M, D16: depth alone.
        0x0004_4000 | 0x000C_C000 | 0x0244_4000 => (true, false),
        // DF32_S8, DF32M_S8: depth beside a stencil plane.
        0x0006_6000 | 0x000E_E000 => (true, scene.stencil_addr != 0),
        // S8D24: stencil packed over depth in one word.
        0x0126_6000 => (true, true),
        // S8: stencil alone, in its own plane.
        0x0002_2000 if scene.stencil_addr != 0 => (false, true),
        _ => return None,
    };
    Some(DepthWritebackPlan {
        depth_addr: scene.depth_addr,
        stencil_addr: scene.stencil_addr,
        width,
        height,
        stride_samples,
        write_depth,
        write_stencil,
        guest_format,
    })
}

/// The guest ranges one scene's depth store writes, depth
/// plane then stencil plane, each at its own stride and
/// sample width: a strided row lands far past the tight
/// extent, and an unknown format is taken at the widest
/// sample so an overlap is never missed. A packed surface
/// writes no separate stencil plane; a stencil-only surface
/// no depth plane.
fn depth_store_ranges(scene: &RenderScene, zls_on: bool) -> Option<[(u32, u64); 2]> {
    depth_store_range(scene, zls_on)?;
    let target = scene.target.as_ref()?;
    let stride = (((scene.zls_control >> 3) & 0xff) + 1) * 32;
    let rows = |sample: u64| {
        (stride as u64)
            .saturating_mul(sample)
            .saturating_mul(target.height as u64)
    };
    let (depth_sample, stencil) = match scene.zls_control & 0x07EE_E000 {
        0x0002_2000 => (0, true),
        0x0126_6000 => (4, false),
        0x0244_4000 => (2, false),
        0x0004_4000 | 0x000C_C000 => (4, false),
        _ => (4, true),
    };
    Some([
        (scene.depth_addr, rows(depth_sample)),
        (
            if stencil { scene.stencil_addr } else { 0 },
            if stencil { rows(1) } else { 0 },
        ),
    ])
}

/// Whether a later pass writes over either plane of a planned
/// depth writeback - colour or a depth store, either plane
/// against either - so the store is no longer the surface's
/// final contents and its bytes must not be written back over
/// the later write.
fn depth_writeback_superseded(
    later_scenes: &[RenderScene],
    zls_on: bool,
    plan: &DepthWritebackPlan,
) -> bool {
    let depth_sample = if plan.guest_format == 0x0244_4000 { 2 } else { 4 };
    let planes = [
        (
            if plan.write_depth { plan.depth_addr } else { 0 },
            (plan.stride_samples as u64)
                .saturating_mul(depth_sample)
                .saturating_mul(plan.height as u64),
        ),
        (
            if plan.write_stencil && plan.guest_format != 0x0126_6000 {
                plan.stencil_addr
            } else {
                0
            },
            (plan.stride_samples as u64).saturating_mul(plan.height as u64),
        ),
    ];
    later_scenes.iter().any(|later| {
        let colour = later.target.as_ref().is_some_and(|target| {
            !later.draws.is_empty()
                && planes.iter().any(|&(addr, range)| {
                    ranges_overlap(
                        target.data_addr,
                        surface_bytes(target.stride_px, target.width, target.height),
                        addr,
                        range,
                    )
                })
        });
        let depth = depth_store_ranges(later, zls_on).is_some_and(|ranges| {
            ranges.iter().any(|&(addr, range)| {
                planes
                    .iter()
                    .any(|&(plane, span)| ranges_overlap(addr, range, plane, span))
            })
        });
        colour || depth
    })
}

/// The guest depth plane from the aspect copies: tight rows
/// in the surface's sample form. A float aspect copies its
/// texels whole for the f32 forms; the unorm aspects widen
/// to window depth first, then the guest form quantises it -
/// packed over the stencil byte for `S8D24`, to a u16 for
/// `D16`. `None` when a copy is not whole for its format, so
/// a short readback writes nothing.
fn encode_guest_depth(
    guest_format: u32,
    format: vk::Format,
    copied_depth: &[u8],
    copied_stencil: &[u8],
    texels: usize,
) -> Option<Vec<u8>> {
    // Window depth per texel, from whichever aspect copy the
    // device format produced.
    let mut window = Vec::with_capacity(texels);
    match format {
        vk::Format::D32_SFLOAT_S8_UINT | vk::Format::D32_SFLOAT => {
            if copied_depth.len() != texels.checked_mul(4)? {
                return None;
            }
            for word in copied_depth.chunks_exact(4) {
                window.push(f32::from_le_bytes(word.try_into().ok()?));
            }
        }
        vk::Format::D24_UNORM_S8_UINT => {
            if copied_depth.len() != texels.checked_mul(4)? {
                return None;
            }
            for word in copied_depth.chunks_exact(4) {
                let depth = u32::from_le_bytes(word.try_into().ok()?) & 0x00ff_ffff;
                window.push(depth as f32 / 16_777_215.0);
            }
        }
        vk::Format::D16_UNORM => {
            if copied_depth.len() != texels.checked_mul(2)? {
                return None;
            }
            for word in copied_depth.chunks_exact(2) {
                let depth = u16::from_le_bytes(word.try_into().ok()?);
                window.push(depth as f32 / 65_535.0);
            }
        }
        _ => return None,
    }
    let mut out = Vec::new();
    match guest_format {
        // DF32/DF32M and their _S8 pair: f32 window depth. A
        // stored depth is never negative, so the DF32M mask
        // bit in the sign position reads clear, as the sample
        // conversion already spells it.
        0x0004_4000 | 0x000C_C000 | 0x0006_6000 | 0x000E_E000 => {
            out.reserve(texels.checked_mul(4)?);
            for depth in window {
                out.extend_from_slice(&depth.to_le_bytes());
            }
        }
        // S8D24: the stencil byte over a 24-bit depth.
        0x0126_6000 => {
            if copied_stencil.len() != texels {
                return None;
            }
            out.reserve(texels.checked_mul(4)?);
            for (depth, stencil) in window.iter().zip(copied_stencil) {
                let depth24 = (depth.clamp(0.0, 1.0) * 16_777_215.0).round() as u32;
                out.extend_from_slice(&(((*stencil as u32) << 24) | depth24).to_le_bytes());
            }
        }
        // D16: a 16-bit integer depth.
        0x0244_4000 => {
            out.reserve(texels.checked_mul(2)?);
            for depth in window {
                let depth16 = (depth.clamp(0.0, 1.0) * 65_535.0).round() as u16;
                out.extend_from_slice(&depth16.to_le_bytes());
            }
        }
        _ => return None,
    }
    Some(out)
}

/// Bytes one depth-aspect copy texel occupies in a buffer.
fn depth_copy_texel_bytes(format: vk::Format) -> Option<u64> {
    match format {
        vk::Format::D32_SFLOAT_S8_UINT
        | vk::Format::D24_UNORM_S8_UINT
        | vk::Format::D32_SFLOAT => Some(4),
        vk::Format::D16_UNORM => Some(2),
        _ => None,
    }
}

/// Mark the chain targets a depth store overwrites as no
/// longer live colour: a later pass composing onto or sampling
/// one must not load the image the depth write replaced. The
/// readbacks themselves stay in the chain outcome - they are
/// what those passes drew - only their standing as the
/// surface's current image ends.
fn mark_superseded(ranges: &[(u32, u64)], live: &mut [bool], addr: u32, range: u64) {
    for ((target_addr, target_range), live) in ranges.iter().zip(live.iter_mut()) {
        if ranges_overlap(addr, range, *target_addr, *target_range) {
            *live = false;
        }
    }
}

/// Which plane of a retained depth-stencil surface a texture
/// binding names.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum DepthPlane {
    Depth,
    Stencil,
}

/// A guest texture descriptor that names a depth or stencil
/// plane exactly: the base format and swizzle selector the
/// conversion must reproduce. The formats are the ones a depth
/// surface is sampled through, as the CPU decode spells them:
/// `F32`/`F32M` (0x12/0x13, one float lane routed by SWIZZLE1)
/// and `X8U24` (0x15, a stencil byte over a 24-bit depth,
/// routed by SWIZZLE2) for the depth plane, and `U8` (0x00,
/// SWIZZLE1) for a separate stencil plane.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct DepthSampleSpec {
    plane: DepthPlane,
    base_format: u32,
    selector: u32,
}

impl DepthSampleSpec {
    /// Whether the conversion reads the stencil aspect.
    fn needs_stencil(self) -> bool {
        self.plane == DepthPlane::Stencil || self.base_format == 0x15
    }

    /// Whether the conversion reads the depth aspect.
    fn needs_depth(self) -> bool {
        self.plane == DepthPlane::Depth
    }
}

/// The depth-sample spec a texture descriptor declares, or
/// `None` when it is not the exact shape of a plane sample:
/// one face, one level (a depth surface has no mip chain to
/// read), guest bytes nothing wrote (the witness that the
/// surface lives on the GPU, as for a rendered target), no
/// gamma decode, no compressed or planar payload, and the
/// tight row pitch of the plane it names. A descriptor that
/// fails any of these is an ordinary texture or a
/// reinterpretation, never a plane sample.
fn depth_sample_spec(texture: &GxmTexture) -> Option<DepthSampleSpec> {
    if texture.faces != 1
        || texture.levels > 1
        || !texture.guest_bytes_unwritten
        || texture.gamma
        || texture.texel != TexelSeam::Rgba8
        || texture.width == 0
        || texture.height == 0
        || texture.compressed.is_some()
        || texture.raw.is_some()
        || texture.planar_yuv.is_some()
    {
        return None;
    }
    let selector = (texture.swizzle >> 12) & 0x7;
    let (plane, row_bytes) = match texture.base_format {
        0x12 | 0x13 => (DepthPlane::Depth, texture.width.checked_mul(4)?),
        // X8U24 names its two lanes SD or DS; no other selector
        // is established for it.
        0x15 if selector <= 1 => (DepthPlane::Depth, texture.width.checked_mul(4)?),
        0x00 => (DepthPlane::Stencil, texture.width),
        _ => return None,
    };
    if texture.row_bytes != row_bytes {
        return None;
    }
    Some(DepthSampleSpec {
        plane,
        base_format: texture.base_format,
        selector,
    })
}

/// The spec under which `texture` samples `earlier`'s depth or
/// stencil plane exactly: the plane's own address, the
/// extent the earlier pass rasterised at, and a descriptor
/// `depth_sample_spec` accepts for that plane. The earlier
/// colour target's own address is never a plane sample, even
/// when a surface puts both there: which image the binding
/// means is ambiguous, so the chain refuses it whole.
fn exact_depth_sample(texture: &GxmTexture, earlier: &RenderScene) -> Option<DepthSampleSpec> {
    let spec = depth_sample_spec(texture)?;
    let target = earlier.target.as_ref()?;
    if earlier.depth_addr == 0
        || texture.width != target.width
        || texture.height != target.height
        || texture.data_addr == target.data_addr
    {
        return None;
    }
    let plane_addr = match spec.plane {
        DepthPlane::Depth => earlier.depth_addr,
        DepthPlane::Stencil => earlier.stencil_addr,
    };
    (texture.data_addr == plane_addr && plane_addr != 0).then_some(spec)
}

/// Which store a sampled surface was found in, newest first:
/// a surface retained for sampling this chain, a store staged
/// this chain, then the committed surface an earlier frame
/// stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DepthSampleSource {
    Sampled,
    Pending,
    Committed,
}

/// The retained surface a plane sample names, by plane
/// address and exact extent, in newest-first store order.
fn depth_sample_lookup<'a, T>(
    sampled: &'a DepthStore<T>,
    pending: &'a DepthStore<T>,
    committed: &'a DepthStore<T>,
    addr: u32,
    width: u32,
    height: u32,
    plane: DepthPlane,
) -> Option<(DepthSampleSource, DepthKey, &'a T)> {
    let find = |store: &'a DepthStore<T>| {
        store.entries.iter().find_map(|(key, entry)| {
            let plane_addr = match plane {
                DepthPlane::Depth => key.0,
                DepthPlane::Stencil => entry.stencil_addr,
            };
            (plane_addr == addr && plane_addr != 0 && key.1 == width && key.2 == height)
                .then_some((*key, &entry.payload))
        })
    };
    find(sampled)
        .map(|(key, payload)| (DepthSampleSource::Sampled, key, payload))
        .or_else(|| find(pending).map(|(key, payload)| (DepthSampleSource::Pending, key, payload)))
        .or_else(|| {
            find(committed).map(|(key, payload)| (DepthSampleSource::Committed, key, payload))
        })
}

/// The channel routing a conversion writes, as a WGSL
/// expression over `d` (the depth lane) and `s` (the stencil
/// lane, normalised). The single-lane table is SWIZZLE1 as
/// the CPU decode spells it; X8U24 routes its two lanes SD
/// or DS over a depth quantised to the 24 bits the guest
/// texel holds.
fn depth_convert_routing(spec: DepthSampleSpec) -> String {
    let swizzle1 = |lane: &str| match spec.selector {
        0 => format!("vec4<f32>({lane}, 0.0, 0.0, 1.0)"),
        1 => format!("vec4<f32>({lane}, 0.0, 0.0, 0.0)"),
        2 => format!("vec4<f32>({lane}, 1.0, 1.0, 1.0)"),
        3 => format!("vec4<f32>({lane}, {lane}, {lane}, {lane})"),
        4 => format!("vec4<f32>({lane}, {lane}, {lane}, 0.0)"),
        5 => format!("vec4<f32>({lane}, {lane}, {lane}, 1.0)"),
        6 => format!("vec4<f32>(0.0, 0.0, 0.0, {lane})"),
        _ => format!("vec4<f32>(1.0, 1.0, 1.0, {lane})"),
    };
    match (spec.plane, spec.base_format) {
        (DepthPlane::Stencil, _) => swizzle1("s"),
        // F32M's sign bit is a flag over the magnitude; a stored
        // depth is never negative, so the lane is the value.
        (DepthPlane::Depth, 0x12 | 0x13) => swizzle1("d"),
        (DepthPlane::Depth, _) if spec.selector == 1 => "vec4<f32>(d24, s, 0.0, 1.0)".to_string(),
        (DepthPlane::Depth, _) => "vec4<f32>(s, d24, 0.0, 1.0)".to_string(),
    }
}

/// The conversion shader for one spec: a fullscreen triangle
/// loading each texel of the retained surface's depth and
/// stencil aspects and writing the guest texel the binding
/// declares. The stored depth is already the guest's window
/// depth - the clip fixup writes the viewport mapping, not a
/// range remap - so no re-encoding stands between the
/// attachment and the sample.
fn depth_convert_wgsl(spec: DepthSampleSpec) -> String {
    let mut wgsl = String::new();
    if spec.needs_depth() {
        wgsl.push_str(
            "@group(0) @binding(0) var depth_tex: texture_depth_2d;
",
        );
    }
    if spec.needs_stencil() {
        wgsl.push_str(
            "@group(0) @binding(1) var stencil_tex: texture_2d<u32>;
",
        );
    }
    wgsl.push_str(
        "@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
             let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
             return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
         }
         @fragment fn fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
             let at = vec2<i32>(pos.xy);
",
    );
    if spec.needs_depth() {
        wgsl.push_str(
            "    let d = textureLoad(depth_tex, at, 0);
",
        );
        if spec.base_format == 0x15 {
            wgsl.push_str(
                "    let d24 = round(clamp(d, 0.0, 1.0) * 16777215.0) / 16777215.0;
",
            );
        }
    }
    if spec.needs_stencil() {
        wgsl.push_str(
            "    let s = f32(textureLoad(stencil_tex, at, 0).r) / 255.0;
",
        );
    }
    wgsl.push_str(&format!(
        "    return {};
}}
",
        depth_convert_routing(spec)
    ));
    wgsl
}

/// One retained depth-stencil image and its memory. The image
/// rests in transfer-source layout between uses; a conversion
/// reads it through a view made for that scene alone, so it
/// keeps no view of its own.
struct DepthImage {
    image: vk::Image,
    memory: vk::DeviceMemory,
}

impl DepthImage {
    fn destroy(&self, device: &ash::Device) {
        // SAFETY: the owner idled the device or waited the fence
        // of the last submission naming this image, and it was
        // created on this device.
        unsafe {
            device.destroy_image(self.image, None);
            device.free_memory(self.memory, None);
        }
    }
}

struct PlannedScene {
    width: u32,
    height: u32,
    depth_format: vk::Format,
    /// The attachments' sample count: 1, or the guest's exact
    /// 2x/4x, resolving into the retained colour image.
    samples: u32,
    start: ColourStart,
    /// The retained surface this scene loads depth-stencil from,
    /// when a FORCE_LOAD names one that is held: its key, for
    /// touching, and its image, resting in transfer-source
    /// layout. Nothing between planning and execution mutates
    /// the stores, so the handle is still the retained image.
    depth_load: Option<(DepthKey, vk::Image)>,
    /// The surface this scene's depth-stencil is stored under
    /// after the pass, when it FORCE_STOREs.
    depth_store: Option<DepthKey>,
    /// The surface retained for a later pass in the chain to
    /// sample, when the guest did not store it: staged in the
    /// sampled store, never committed as a hand-off.
    depth_sample_store: Option<DepthKey>,
    /// The scene's separate stencil plane address, carried
    /// into whichever store the surface stages in.
    stencil_addr: u32,
    /// Whether the retained image may carry sampled usage on
    /// this device, so a later pass can convert from it.
    depth_store_sampleable: bool,
    /// The colour target's guest range, whose write retires
    /// overlapping depth surfaces once the pass drew. A scene
    /// with no draws writes no colour surface - its clear is a
    /// readback only - so it retires nothing.
    colour_addr: u32,
    colour_range: u64,
    writes_colour: bool,
    depth_clear: f32,
    stencil_clear: u8,
    draws: Vec<PlannedDraw>,
    textures: Vec<PlannedTexture>,
    /// Vertex, index and uniform bytes in one host arena.
    arena: Vec<u8>,
    /// Texture staging bytes.
    staging: Vec<u8>,
}

/// The offscreen render passes for one depth format and sample
/// count, by colour load, depth load and depth store: colour
/// clears for a new target image and loads for a pass composing
/// onto an earlier one, depth-stencil clears or loads the
/// retained surface a FORCE_LOAD names, and stores only when a
/// FORCE_STORE copy follows, so a pass that discards its depth
/// never pays the tile writeback a store forces. All eight are
/// compatible render passes - same attachments and subpass,
/// differing only in load and store operations and initial
/// layouts, which compatibility ignores - so one pipeline cache
/// serves them all, planned against the clear variant. A
/// multisampled set carries a third attachment the colour
/// resolves into; its sample count makes it incompatible with
/// the single-sample set, so pipelines name their count and
/// each set is kept beside the others. Each pass is created on
/// first use.
struct RenderPasses {
    depth_format: vk::Format,
    samples: u32,
    passes: [[[Option<vk::RenderPass>; 2]; 2]; 2],
}

impl RenderPasses {
    fn destroy(&self, device: &ash::Device) {
        // SAFETY: the owner idled the device first, and every pass
        // was created on it by `render_pass`.
        unsafe {
            for pass in self.passes.iter().flatten().flatten().flatten() {
                device.destroy_render_pass(*pass, None);
            }
        }
    }
}

/// Pipeline, sampler and clip-verdict state kept across scenes. The
/// render passes are cached with them, one set per depth format
/// and sample count a scene has named: pipelines are created
/// against them and stay valid while their set is kept.
struct GxmState {
    /// The device the caches were created on. A clone of its handle,
    /// not a borrow, so a renderer can be retained beside the
    /// presentation that owns the device.
    device: ash::Device,
    pipelines: Vec<CachedPipeline>,
    samplers: HashMap<SamplerKey, vk::Sampler>,
    render_passes: Vec<RenderPasses>,
    seed_pipelines: Vec<CachedSeed>,
    clip: ClipVerdict,
    retained: RetainedTargets,
    /// Committed depth-stencil surfaces, the pending store a
    /// chain stages into until it drew whole, and the sampled
    /// store holding surfaces a later pass in the chain samples
    /// but the guest never stored.
    depth: DepthStore<DepthImage>,
    pending_depth: DepthStore<DepthImage>,
    sampled_depth: DepthStore<DepthImage>,
    depth_converts: Vec<CachedDepthConvert>,
}

impl Drop for GxmState {
    fn drop(&mut self) {
        let device = &self.device;
        // SAFETY: the contract on `GxmSceneRenderer` is that it is
        // dropped before the device its caches were created on, so the
        // device is still live here; idling first means nothing
        // submitted through the caches still runs.
        let _ = unsafe { device.device_wait_idle() };
        for pipeline in &self.pipelines {
            pipeline.destroy(device);
        }
        // SAFETY: as above; samplers and the passes were created on this
        // device and nothing uses them after the idle.
        unsafe {
            for sampler in self.samplers.values() {
                device.destroy_sampler(*sampler, None);
            }
            for passes in &self.render_passes {
                passes.destroy(device);
            }
        }
        for seed in &self.seed_pipelines {
            seed.destroy(device);
        }
        for convert in &self.depth_converts {
            convert.destroy(device);
        }
        self.depth.discard(&mut |image| image.destroy(device));
        self.pending_depth
            .discard(&mut |image| image.destroy(device));
        self.sampled_depth
            .discard(&mut |image| image.destroy(device));
    }
}

/// Draws eligible GXM scenes on direct Vulkan pipelines, keeping the
/// pipeline cache, sampler cache and clip verdict across scenes. The
/// device is handed to each draw rather than borrowed for the
/// renderer's life, so the renderer can be retained beside the
/// presentation that owns the device; in exchange the caller keeps
/// two rules the borrow used to enforce: every draw names the device
/// the renderer was created for (a different one is refused by name,
/// because the caches hold its handles), and the renderer is dropped
/// before that device.
pub struct GxmSceneRenderer {
    state: GxmState,
}

impl GxmSceneRenderer {
    pub fn new(device: &Device) -> Self {
        Self {
            state: GxmState {
                device: device.handle().clone(),
                pipelines: Vec::new(),
                samplers: HashMap::new(),
                render_passes: Vec::new(),
                seed_pipelines: Vec::new(),
                clip: ClipVerdict::new(),
                retained: RetainedTargets::new(),
                depth: DepthStore::new(),
                pending_depth: DepthStore::new(),
                sampled_depth: DepthStore::new(),
                depth_converts: Vec::new(),
            },
        }
    }

    /// How many pipelines the cache holds; a second scene over the
    /// same pairs must not grow it.
    pub fn cached_pipelines(&self) -> usize {
        self.state.pipelines.len()
    }

    /// Draw one scene into an offscreen target at its own extent,
    /// cleared to `clear`, and read the target back. An ineligible
    /// scene draws nothing and names why. Colour always clears
    /// here and is not retained; depth-stencil follows the
    /// scene's hand-off bits: a FORCE_LOAD starts from the
    /// retained surface it names, clearing when none is held,
    /// and a FORCE_STORE commits its surface for a later load,
    /// in this renderer only - guest memory is neither read nor
    /// written. A scene sampling a retained depth or stencil
    /// plane by its exact descriptor samples that surface
    /// converted; sampling its own depth target refuses, as
    /// nothing retained answers for the pass in flight. A scene
    /// with no draws is exactly its clear
    /// readback and neither loads nor stores depth nor disturbs
    /// a retained surface, as an empty pass produces no pass on
    /// the wgpu chain; a scene whose draws all skip still loads
    /// and stores depth as named, as its pass there does, while
    /// its colour is the clear. A drawn scene's colour and
    /// depth writes retire retained surfaces of the other kind
    /// they overlap. A refused or failed scene invalidates the
    /// surfaces it names, as a refused chain does, because
    /// another writer draws it instead.
    pub fn draw_scene(
        &mut self,
        device: &Device,
        scene: &RenderScene,
        clear: [f32; 4],
    ) -> Result<GxmSceneOutcome, VulkanError> {
        self.begin_depth_frame();
        match self.draw_scene_from(device, scene, ColourStart::Clear(clear), false) {
            Ok(outcome @ GxmSceneOutcome::Drawn(_)) => {
                self.commit_pending_depth();
                Ok(outcome)
            }
            Ok(outcome @ GxmSceneOutcome::Ineligible(_)) => {
                self.invalidate_chain(std::slice::from_ref(scene));
                Ok(outcome)
            }
            Err(error) => {
                self.invalidate_chain(std::slice::from_ref(scene));
                Err(error)
            }
        }
    }

    /// Age the retained depth surfaces into a new frame and drop
    /// any pending store a previous chain left behind: pending
    /// state belongs to one chain, and a survivor would be a
    /// store no drawn frame committed.
    fn begin_depth_frame(&mut self) {
        let device = self.state.device.clone();
        let mut destroy = |image: DepthImage| image.destroy(&device);
        self.state.depth.begin_frame(&mut destroy);
        debug_assert!(self.state.pending_depth.entries.is_empty());
        self.state.pending_depth.discard(&mut destroy);
        debug_assert!(self.state.sampled_depth.entries.is_empty());
        self.state.sampled_depth.discard(&mut destroy);
    }

    /// Commit the pending depth stores of a chain that drew
    /// whole, in pass order and under the cap, retiring the
    /// retained colour each store overwrites. Surfaces kept
    /// only for a sample in the chain end with it: the guest
    /// never stored them, so no later frame may load or sample
    /// them as its own.
    fn commit_pending_depth(&mut self) {
        let device = self.state.device.clone();
        let mut destroy = |image: DepthImage| image.destroy(&device);
        commit_depth(
            &mut self.state.pending_depth,
            &mut self.state.depth,
            &mut self.state.retained,
            &mut destroy,
        );
        self.state.sampled_depth.discard(&mut destroy);
    }

    /// Read one staged or committed depth-stencil surface back
    /// in guest plane form, before commit so the retained cap
    /// can never evict it under the readback. `None` when no
    /// store holds it - a later write in the chain retired
    /// it - or
    /// the device format cannot carry a plane the guest named:
    /// writing half a surface would leave the other plane
    /// stale beside fresh bytes, so the whole writeback is
    /// held back instead.
    fn read_depth_writeback(
        &self,
        device: &Device,
        plan: DepthWritebackPlan,
    ) -> Result<Option<GxmDepthWriteback>, VulkanError> {
        let Some((key, entry)) = self
            .state
            .pending_depth
            .entries
            .iter()
            .chain(self.state.depth.entries.iter())
            .find(|(key, entry)| {
            key.0 == plan.depth_addr
                && key.1 == plan.width
                && key.2 == plan.height
                && (!plan.write_stencil
                    || plan.guest_format == 0x0126_6000
                    || entry.stencil_addr == plan.stencil_addr)
        }) else {
            return Ok(None);
        };
        let format = vk::Format::from_raw(key.3);
        if plan.write_stencil && !has_stencil(format) {
            return Ok(None);
        }
        let Some(texel_bytes) = depth_copy_texel_bytes(format) else {
            return Ok(None);
        };
        let texels = plan.width as u64 * plan.height as u64;
        let depth_bytes = if plan.write_depth {
            texels * texel_bytes
        } else {
            0
        };
        let stencil_offset = depth_bytes.div_ceil(4) * 4;
        let stencil_bytes = if plan.write_stencil { texels } else { 0 };
        let total = (stencil_offset + stencil_bytes).max(16);
        let d = device.handle().clone();
        let (buffer, memory) = host_buffer(device, total, vk::BufferUsageFlags::TRANSFER_DST)?;
        // Set only when a submitted copy could not be waited
        // or idled: its handles are leaked, never destroyed in
        // flight.
        let mut leaked = false;
        // Every handle created here is destroyed on every path
        // after the fence, or before any submission names it.
        let run = (|| -> Result<Vec<u8>, VulkanError> {
            let family = device
                .candidate()
                .graphics_family
                .expect("selection only picks a graphics family");
            let pool_info = vk::CommandPoolCreateInfo::default().queue_family_index(family);
            // SAFETY: pool_info outlives the call.
            let pool = unsafe { d.create_command_pool(&pool_info, None) }?;
            let result = (|| -> Result<Vec<u8>, VulkanError> {
                let command_info = vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1);
                // SAFETY: command_info outlives the call.
                let command = unsafe { d.allocate_command_buffers(&command_info) }?[0];
                let begin_info = vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
                // SAFETY: the command buffer was just allocated.
                unsafe { d.begin_command_buffer(command, &begin_info) }?;
                let mut regions = Vec::new();
                if plan.write_depth {
                    regions.push(
                        vk::BufferImageCopy::default()
                            .buffer_offset(0)
                            .buffer_row_length(plan.width)
                            .buffer_image_height(plan.height)
                            .image_subresource(vk::ImageSubresourceLayers {
                                aspect_mask: vk::ImageAspectFlags::DEPTH,
                                mip_level: 0,
                                base_array_layer: 0,
                                layer_count: 1,
                            })
                            .image_extent(vk::Extent3D {
                                width: plan.width,
                                height: plan.height,
                                depth: 1,
                            }),
                    );
                }
                if plan.write_stencil {
                    regions.push(
                        vk::BufferImageCopy::default()
                            .buffer_offset(stencil_offset)
                            .buffer_row_length(plan.width)
                            .buffer_image_height(plan.height)
                            .image_subresource(vk::ImageSubresourceLayers {
                                aspect_mask: vk::ImageAspectFlags::STENCIL,
                                mip_level: 0,
                                base_array_layer: 0,
                                layer_count: 1,
                            })
                            .image_extent(vk::Extent3D {
                                width: plan.width,
                                height: plan.height,
                                depth: 1,
                            }),
                    );
                }
                // SAFETY: recording on the live command buffer;
                // the retained image rests in transfer-source
                // layout, its store made visible by the fence
                // the drawing scene waited, and the buffer
                // outlives the fence wait below.
                unsafe {
                    d.cmd_copy_image_to_buffer(
                        command,
                        entry.payload.image,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        buffer,
                        &regions,
                    );
                    d.end_command_buffer(command)?;
                }
                let fence_info = vk::FenceCreateInfo::default();
                // SAFETY: fence_info outlives the call.
                let fence = unsafe { d.create_fence(&fence_info, None) }?;
                let commands = [command];
                let submit = vk::SubmitInfo::default().command_buffers(&commands);
                let submitted = {
                    let _queue = device.lock_queue();
                    // SAFETY: submit outlives the call; the queue
                    // lock is held and everything recorded
                    // outlives the fence wait.
                    let sent =
                        unsafe { d.queue_submit(device.graphics_queue(), &[submit], fence) };
                    match sent {
                        Ok(()) => {
                            // SAFETY: the fence was just submitted
                            // on this device.
                            unsafe { d.wait_for_fences(&[fence], true, u64::MAX) }
                        }
                        Err(error) => Err(error),
                    }
                };
                if submitted.is_err() {
                    // The copy may still be executing: idle the
                    // device before anything it names is
                    // destroyed, and leak rather than destroy
                    // in flight if even that fails.
                    // SAFETY: device_wait_idle is valid on this
                    // device; on error the handles below are
                    // deliberately leaked by the caller path.
                    if unsafe { d.device_wait_idle() }.is_err() {
                        leaked = true;
                        return Err(VulkanError::from(
                            submitted.expect_err("checked above"),
                        ));
                    }
                }
                // SAFETY: the fence is waited, never submitted,
                // or the device is idle.
                unsafe { d.destroy_fence(fence, None) };
                submitted?;
                // SAFETY: the memory is host-visible and
                // coherent, and the fence proves the copy
                // finished.
                let bytes = unsafe {
                    let mapped = d.map_memory(memory, 0, total, vk::MemoryMapFlags::empty())?;
                    let bytes =
                        std::slice::from_raw_parts(mapped.cast::<u8>(), total as usize).to_vec();
                    d.unmap_memory(memory);
                    bytes
                };
                Ok(bytes)
            })();
            if !leaked {
                // SAFETY: the pool's command buffer is finished
                // or was never submitted.
                unsafe { d.destroy_command_pool(pool, None) };
            }
            result
        })();
        if !leaked {
            // SAFETY: the buffer is finished or was never
            // submitted.
            unsafe {
                d.destroy_buffer(buffer, None);
                d.free_memory(memory, None);
            }
        }
        let copied = run?;
        let copied_stencil =
            &copied[stencil_offset as usize..(stencil_offset + stencil_bytes) as usize];
        let depth = if plan.write_depth {
            match encode_guest_depth(
                plan.guest_format,
                format,
                &copied[..depth_bytes as usize],
                copied_stencil,
                texels as usize,
            ) {
                Some(depth) => depth,
                None => return Ok(None),
            }
        } else {
            Vec::new()
        };
        // A packed surface's stencil already rode into the
        // depth word; only a separate plane writes its own.
        let stencil = if plan.write_stencil && plan.guest_format != 0x0126_6000 {
            copied_stencil.to_vec()
        } else {
            Vec::new()
        };
        Ok(Some(GxmDepthWriteback {
            depth_addr: plan.depth_addr,
            stencil_addr: plan.stencil_addr,
            width: plan.width,
            height: plan.height,
            stride_samples: plan.stride_samples,
            depth_sample_bytes: if plan.guest_format == 0x0244_4000 { 2 } else { 4 },
            depth,
            stencil,
        }))
    }

    /// `draw_scene` from a named colour start: the chain's
    /// composition pass loads its target's earlier image instead of
    /// clearing it. The load bytes are that image's readback, row
    /// major RGBA8 at the target extent. `retain_depth_sample`
    /// keeps this pass's depth-stencil for a later pass in the
    /// chain to sample, whether or not the guest stores it.
    fn draw_scene_from(
        &mut self,
        device: &Device,
        scene: &RenderScene,
        start: ColourStart,
        retain_depth_sample: bool,
    ) -> Result<GxmSceneOutcome, VulkanError> {
        if let ColourStart::Clear(clear) = &start
            && !clear.iter().all(|channel| channel.is_finite())
        {
            return Err(VulkanError::InvalidDraw("clear colour is not finite"));
        }
        if let ColourStart::Load(pixels) = &start {
            let whole = scene.target.as_ref().is_some_and(|target| {
                (target.width as usize)
                    .checked_mul(target.height as usize)
                    .and_then(|texels| texels.checked_mul(4))
                    .is_some_and(|bytes| bytes == pixels.len())
            });
            if !whole {
                return Err(VulkanError::InvalidDraw(
                    "loaded colour image does not match the target extent",
                ));
            }
        }
        if self.state.device.handle() != device.handle().handle() {
            return Err(VulkanError::InvalidDraw(
                "scene renderer caches belong to another Vulkan device",
            ));
        }
        let planned = match self.plan_scene(device, scene, start, retain_depth_sample) {
            Ok(planned) => planned,
            Err(PlanError::Ineligible(reason)) => {
                return Ok(GxmSceneOutcome::Ineligible(reason));
            }
            Err(PlanError::Vulkan(error)) => return Err(error),
        };
        let pixels = self.execute(device, &planned)?;
        Ok(GxmSceneOutcome::Drawn(pixels))
    }

    /// Draw a whole frame chain in submission order. A target's
    /// first pass loads the image earlier frames left in it,
    /// clearing only a new image - transparent black for an
    /// intermediate image, `clear` for the image the frame finally
    /// presents -
    /// and a later pass into that exact target again composes onto
    /// the image already there. Depth and stencil clear per scene
    /// unless the scene's hand-off bits say otherwise, as on the
    /// wgpu chain: a FORCE_STORE pass leaves its depth-stencil
    /// retained under its depth address and extent, visible to a
    /// FORCE_LOAD pass later in the same chain and committed
    /// across frames only when the whole chain drew, and a load
    /// with nothing retained starts cleared. A colour write and
    /// a depth store retire older retained surfaces of the
    /// other kind their guest ranges overlap, within the chain
    /// and at commit alike, so a later pass never loads or
    /// samples a surface an earlier write replaced. A pass
    /// sampling an earlier target by its guest address samples
    /// that target's latest live readback, never the stale
    /// guest bytes, and a pass sampling an earlier depth or
    /// stencil plane by its exact descriptor samples that
    /// surface converted to the declared format: the writer
    /// retains its depth-stencil for the chain when a later
    /// pass names it, stored or not, and a surface an earlier
    /// frame stored answers a sample in this one. The chain is
    /// strict: named targets, no empty pass, no inexact plane
    /// sample, and every scene eligible whole, or nothing is
    /// handed back. One entry per scene is returned, so a
    /// composed target appears once per pass into it; only its
    /// latest entry is its final image.
    pub fn draw_chain(
        &mut self,
        device: &Device,
        scenes: &[RenderScene],
        clear: [f32; 4],
        depth_writeback_texels: u32,
    ) -> Result<GxmChainOutcome, VulkanError> {
        self.state.retained.begin_frame();
        self.begin_depth_frame();
        if let Err(reason) = chain_shape(scenes) {
            self.invalidate_chain(scenes);
            return Ok(GxmChainOutcome::Ineligible(reason));
        }
        let final_addr = scenes
            .last()
            .and_then(|scene| scene.target.as_ref())
            .map(|target| target.data_addr);
        let mut targets: Vec<GxmChainTarget> = Vec::with_capacity(scenes.len());
        // Which readbacks still stand as their surface's current
        // colour, and the guest range each names: a depth store
        // overlapping one ends its standing without removing it
        // from the outcome.
        let mut live: Vec<bool> = Vec::with_capacity(scenes.len());
        let mut ranges: Vec<(u32, u64)> = Vec::with_capacity(scenes.len());
        // Which passes a later pass samples the depth or stencil
        // of, by exact descriptor: the writer retains its
        // surface for the chain even when the guest never
        // stores it, as the wgpu chain converts it after the
        // pass that filled it.
        let retain: Vec<bool> = scenes
            .iter()
            .enumerate()
            .map(|(index, scene)| {
                scenes[index + 1..].iter().any(|later| {
                    later
                        .draws
                        .iter()
                        .filter_map(|draw| draw.gxp.as_ref())
                        .flat_map(|gxp| gxp.textures.iter().chain(gxp.vertex_textures.iter()))
                        .any(|bound| exact_depth_sample(&bound.tex, scene).is_some())
                })
            })
            .collect();
        for (index, scene) in scenes.iter().enumerate() {
            let substituted =
                match substitute_rendered(scene, &targets, &live, &mut self.state.retained) {
                    Ok(substituted) => substituted,
                    Err(reason) => {
                        self.invalidate_chain(scenes);
                        return Ok(GxmChainOutcome::Ineligible(reason));
                    }
                };
            let target = scene.target.as_ref().expect("chain shape checked");
            // Composition loads the target's latest image; a first
            // pass loads the image earlier frames left in this
            // exact target, clearing only when it is new - the
            // tiler loads the surface at scene begin, and a title
            // that wants a clear draws one. The clear-every-frame
            // knob gates intermediates only, as on the wgpu chain:
            // the presented image loads across frames regardless.
            let is_final = Some(target.data_addr) == final_addr;
            let start = match targets
                .iter()
                .zip(&live)
                .rev()
                .find(|(drawn, live)| **live && drawn.data_addr == target.data_addr)
                .map(|(drawn, _)| drawn)
            {
                Some(drawn) => ColourStart::Load(drawn.rgba.clone()),
                None => self.state.retained.start(
                    retained_key(target),
                    if is_final { clear } else { [0.0, 0.0, 0.0, 0.0] },
                    !is_final && crate::gpu_state::rtt_clear_every_frame(),
                ),
            };
            match self.draw_scene_from(device, &substituted, start, retain[index]) {
                Ok(GxmSceneOutcome::Drawn(rgba)) => {
                    let target = scene.target.as_ref().expect("chain shape checked");
                    targets.push(GxmChainTarget {
                        data_addr: target.data_addr,
                        width: target.width,
                        height: target.height,
                        rgba,
                        depth_writeback: None,
                    });
                    live.push(true);
                    ranges.push((
                        target.data_addr,
                        surface_bytes(target.stride_px, target.width, target.height),
                    ));
                    // This pass's depth store is the later write
                    // over any colour image it overlaps, its own
                    // included: none of them is the surface a
                    // later pass composes onto or samples.
                    if let Some((addr, range)) =
                        depth_store_range(scene, crate::gpu_state::zls_on())
                    {
                        mark_superseded(&ranges, &mut live, addr, range);
                        // The store writes the stencil plane too.
                        mark_superseded(
                            &ranges,
                            &mut live,
                            scene.stencil_addr,
                            (target.width as u64).saturating_mul(target.height as u64),
                        );
                    }
                }
                Ok(GxmSceneOutcome::Ineligible(reason)) => {
                    self.invalidate_chain(scenes);
                    return Ok(GxmChainOutcome::Ineligible(reason));
                }
                Err(error) => {
                    self.invalidate_chain(scenes);
                    return Err(error);
                }
            }
        }
        // Stored depth-stencil small enough for a CPU reader is
        // read back for guest memory before anything commits,
        // latest store only: a later pass writing colour or
        // depth over either plane is the surface's final
        // contents, not this store. Reading first means the
        // retained cap can never evict the surface under the
        // readback, and a readback error invalidates the chain
        // like any other, since another writer redraws it.
        let zls_on = crate::gpu_state::zls_on();
        for index in 0..scenes.len() {
            let Some(plan) = depth_writeback_plan(&scenes[index], zls_on, depth_writeback_texels)
            else {
                continue;
            };
            if depth_writeback_superseded(&scenes[index + 1..], zls_on, &plan) {
                continue;
            }
            match self.read_depth_writeback(device, plan) {
                Ok(writeback) => targets[index].depth_writeback = writeback,
                Err(error) => {
                    self.invalidate_chain(scenes);
                    return Err(error);
                }
            }
        }
        // The whole chain drew: only now do its live images
        // become the retained surfaces, in pass order so a
        // composed target's latest image is the one kept and cap
        // eviction can never fire under a live frame. An image a
        // depth store superseded is not recorded even when a
        // later colour write retired that store before commit:
        // recording it would resurrect colour the depth write
        // already replaced. Each record retires committed depth
        // its target overwrites; the depth commit behind them
        // retires retained colour in turn, so the later write of
        // the two kinds is the one retained.
        let destroy_device = self.state.device.clone();
        let mut destroy = |image: DepthImage| image.destroy(&destroy_device);
        for ((scene, drawn), live) in scenes.iter().zip(&targets).zip(&live) {
            if !live {
                continue;
            }
            let target = scene.target.as_ref().expect("chain shape checked");
            record_colour(
                &mut self.state.retained,
                &mut self.state.depth,
                retained_key(target),
                &drawn.rgba,
                &mut destroy,
            );
        }
        self.commit_pending_depth();
        Ok(GxmChainOutcome::Drawn(targets))
    }

    /// A refused chain is drawn whole by the software chain, so
    /// every surface it names stops being what this renderer
    /// retained under it: its colour targets, its depth and
    /// split-load surfaces and its stencil plane, each
    /// invalidating retained colour and depth alike, and its
    /// staged depth stores are discarded uncommitted.
    fn invalidate_chain(&mut self, scenes: &[RenderScene]) {
        let device = self.state.device.clone();
        let mut destroy = |image: DepthImage| image.destroy(&device);
        self.state.pending_depth.discard(&mut destroy);
        self.state.sampled_depth.discard(&mut destroy);
        for scene in scenes {
            if let Some(target) = &scene.target {
                self.state.retained.invalidate(target);
                let range = surface_bytes(target.stride_px, target.width, target.height);
                self.state
                    .depth
                    .invalidate_range(target.data_addr, range, &mut destroy);
            }
            // The depth surfaces at the target's extent, or the
            // extent a depth-only pass rasterised at.
            let (width, height) = scene
                .target
                .as_ref()
                .map(|target| (target.width, target.height))
                .or(scene.depth_extent)
                .unwrap_or((1, 1));
            let texels = (width as u64).saturating_mul(height as u64);
            for (addr, range) in [
                (scene.depth_addr, texels.saturating_mul(4)),
                (scene.depth_load_addr, texels.saturating_mul(4)),
                (scene.stencil_addr, texels),
            ] {
                if addr != 0 {
                    self.state.retained.invalidate_range(addr, range);
                    self.state.depth.invalidate_range(addr, range, &mut destroy);
                }
            }
        }
    }

    /// The offscreen render pass for `depth_format` at `samples`
    /// and one colour/depth start and depth end, created on
    /// first use. Colour clears or loads and stores; a
    /// multisampled colour attachment instead discards its
    /// samples and resolves into the single-sample image the
    /// caller reads back, and a composition load seeds its
    /// samples inside the pass, so its load variant is the
    /// clear one. Depth-stencil clears or loads the retained
    /// surface the load copy seeded, and stores only when the
    /// store copy follows. Every attachment is left in
    /// attachment layout for the caller's barriers (the
    /// readback and the depth store copy in `execute`), and a
    /// loaded attachment arrives in that layout from its
    /// seeding copy's barrier.
    fn render_pass(
        &mut self,
        device: &Device,
        depth_format: vk::Format,
        samples: u32,
        load_colour: bool,
        load_depth: bool,
        store_depth: bool,
    ) -> Result<vk::RenderPass, VulkanError> {
        let variant = [
            load_colour as usize,
            load_depth as usize,
            store_depth as usize,
        ];
        // The clear variant is the set's anchor: pipelines are
        // planned against it, so it exists before another variant
        // joins it.
        if variant != [0, 0, 0]
            && !self.state.render_passes.iter().any(|passes| {
                passes.depth_format == depth_format && passes.samples == samples
            })
        {
            self.render_pass(device, depth_format, samples, false, false, false)?;
        }
        if let Some(pass) = self
            .state
            .render_passes
            .iter()
            .find(|passes| passes.depth_format == depth_format && passes.samples == samples)
            .and_then(|passes| passes.passes[variant[0]][variant[1]][variant[2]])
        {
            return Ok(pass);
        }
        let d = device.handle();
        let load_or_clear = |load: bool| {
            if load {
                vk::AttachmentLoadOp::LOAD
            } else {
                vk::AttachmentLoadOp::CLEAR
            }
        };
        let multisampled = samples > 1;
        let mut attachments = vec![
            vk::AttachmentDescription::default()
                .format(vk::Format::R8G8B8A8_UNORM)
                .samples(sample_flags(samples))
                .load_op(load_or_clear(load_colour))
                .store_op(if multisampled {
                    vk::AttachmentStoreOp::DONT_CARE
                } else {
                    vk::AttachmentStoreOp::STORE
                })
                .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                .initial_layout(if load_colour {
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
                } else {
                    vk::ImageLayout::UNDEFINED
                })
                .final_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL),
            vk::AttachmentDescription::default()
                .format(depth_format)
                .samples(sample_flags(samples))
                .load_op(load_or_clear(load_depth))
                .store_op(if store_depth {
                    vk::AttachmentStoreOp::STORE
                } else {
                    vk::AttachmentStoreOp::DONT_CARE
                })
                .stencil_load_op(load_or_clear(load_depth))
                .stencil_store_op(if store_depth {
                    vk::AttachmentStoreOp::STORE
                } else {
                    vk::AttachmentStoreOp::DONT_CARE
                })
                .initial_layout(if load_depth {
                    vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
                } else {
                    vk::ImageLayout::UNDEFINED
                })
                .final_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
        ];
        if multisampled {
            // The resolve target: the retained single-sample
            // image. The resolve overwrites every texel, so
            // nothing loads into it; it is stored and left in
            // attachment layout for the readback barrier.
            attachments.push(
                vk::AttachmentDescription::default()
                    .format(vk::Format::R8G8B8A8_UNORM)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .load_op(vk::AttachmentLoadOp::DONT_CARE)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                    .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                    .initial_layout(vk::ImageLayout::UNDEFINED)
                    .final_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL),
            );
        }
        let colour_refs = [vk::AttachmentReference::default()
            .attachment(0)
            .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
        let resolve_refs = [vk::AttachmentReference::default()
            .attachment(2)
            .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
        let depth_ref = vk::AttachmentReference::default()
            .attachment(1)
            .layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
        let mut subpass = vk::SubpassDescription::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .color_attachments(&colour_refs)
            .depth_stencil_attachment(&depth_ref);
        if multisampled {
            subpass = subpass.resolve_attachments(&resolve_refs);
        }
        let subpasses = [subpass];
        // Entry: texture uploads (fragment reads), the seeding
        // copies (transfer writes) and any earlier use of the
        // attachments must finish before the loads, clears and
        // draws. Exit: the colour and depth-stencil writes must
        // be visible to whatever reads them next, the readback
        // and store copies' transfer reads included - the depth
        // store copy reads exactly what the fragment tests wrote.
        let dependencies = [
            vk::SubpassDependency::default()
                .src_subpass(vk::SUBPASS_EXTERNAL)
                .dst_subpass(0)
                .src_stage_mask(
                    vk::PipelineStageFlags::FRAGMENT_SHADER
                        | vk::PipelineStageFlags::TRANSFER
                        | vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                        | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                        | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
                )
                .dst_stage_mask(
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                        | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                        | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
                )
                .src_access_mask(
                    vk::AccessFlags::SHADER_READ
                        | vk::AccessFlags::TRANSFER_WRITE
                        | vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                        | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
                )
                .dst_access_mask(
                    vk::AccessFlags::COLOR_ATTACHMENT_READ
                        | vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                        | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                        | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
                ),
            vk::SubpassDependency::default()
                .src_subpass(0)
                .dst_subpass(vk::SUBPASS_EXTERNAL)
                .src_stage_mask(
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                        | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                        | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
                )
                .dst_stage_mask(
                    vk::PipelineStageFlags::TRANSFER | vk::PipelineStageFlags::FRAGMENT_SHADER,
                )
                .src_access_mask(
                    vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                        | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
                )
                .dst_access_mask(vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::SHADER_READ),
        ];
        let pass_info = vk::RenderPassCreateInfo::default()
            .attachments(&attachments)
            .subpasses(&subpasses)
            .dependencies(&dependencies);
        // SAFETY: pass_info and everything it borrows outlive the call.
        let pass = unsafe { d.create_render_pass(&pass_info, None) }?;
        let index = match self.state.render_passes.iter().position(|passes| {
            passes.depth_format == depth_format && passes.samples == samples
        }) {
            Some(index) => index,
            None => {
                self.state.render_passes.push(RenderPasses {
                    depth_format,
                    samples,
                    passes: [[[None; 2]; 2]; 2],
                });
                self.state.render_passes.len() - 1
            }
        };
        let passes = &mut self.state.render_passes[index];
        debug_assert!(passes.passes[variant[0]][variant[1]][variant[2]].is_none());
        passes.passes[variant[0]][variant[1]][variant[2]] = Some(pass);
        Ok(pass)
    }

    fn sampler(&mut self, device: &Device, key: SamplerKey) -> PlanResult<vk::Sampler> {
        if let Some(sampler) = self.state.samplers.get(&key) {
            return Ok(*sampler);
        }
        if self.state.samplers.len() >= 256 {
            return refuse(IneligibleReason::ResourceLimit);
        }
        let filter = |linear: bool| {
            if linear {
                vk::Filter::LINEAR
            } else {
                vk::Filter::NEAREST
            }
        };
        let info = vk::SamplerCreateInfo::default()
            .mag_filter(filter(key.mag_linear))
            .min_filter(filter(key.min_linear))
            .mipmap_mode(if key.mip_linear {
                vk::SamplerMipmapMode::LINEAR
            } else {
                vk::SamplerMipmapMode::NEAREST
            })
            .address_mode_u(address_mode(key.addr_u).ok_or(IneligibleReason::SamplerState)?)
            .address_mode_v(address_mode(key.addr_v).ok_or(IneligibleReason::SamplerState)?)
            .address_mode_w(vk::SamplerAddressMode::REPEAT)
            .mip_lod_bias(0.0)
            .min_lod(key.lod_min as f32)
            .max_lod(f32::from_bits(key.max_lod_bits))
            .border_color(vk::BorderColor::FLOAT_TRANSPARENT_BLACK);
        // SAFETY: info outlives the call.
        let sampler =
            unsafe { device.handle().create_sampler(&info, None) }.map_err(VulkanError::from)?;
        self.state.samplers.insert(key, sampler);
        Ok(sampler)
    }
    /// The cached composition-seed pipeline for one sample
    /// count and depth format, creating it against
    /// `render_pass` on a miss. Creation failure frees exactly
    /// what was made.
    fn seed_pipeline(
        &mut self,
        device: &Device,
        samples: u32,
        depth_format: vk::Format,
        render_pass: vk::RenderPass,
    ) -> Result<usize, VulkanError> {
        if let Some(index) = self
            .state
            .seed_pipelines
            .iter()
            .position(|seed| seed.samples == samples && seed.depth_format == depth_format)
        {
            return Ok(index);
        }
        // The retained texel, loaded exactly: no filtering can
        // invent a colour the retained image does not hold.
        let words = wgsl_to_spirv(
            "@group(0) @binding(0) var seed_tex: texture_2d<f32>;
             @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
                 let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
                 return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
             }
             @fragment fn fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
                 return textureLoad(seed_tex, vec2<i32>(pos.xy), 0);
             }",
        )?;
        let d = device.handle().clone();
        let mut set_layout = vk::DescriptorSetLayout::null();
        let mut module = vk::ShaderModule::null();
        let mut layout = vk::PipelineLayout::null();
        let built = (|| -> Result<vk::Pipeline, VulkanError> {
            set_layout = descriptor_layout(
                &d,
                &[(
                    0,
                    vk::DescriptorType::SAMPLED_IMAGE,
                    vk::ShaderStageFlags::FRAGMENT,
                )],
            )?;
            let module_info = vk::ShaderModuleCreateInfo::default().code(&words);
            // SAFETY: module_info and the words it borrows outlive the call.
            module = unsafe { d.create_shader_module(&module_info, None) }?;
            let set_layouts = [set_layout];
            let layout_info = vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts);
            // SAFETY: layout_info and the layouts it borrows outlive the call.
            layout = unsafe { d.create_pipeline_layout(&layout_info, None) }?;
            let stages = [
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::VERTEX)
                    .module(module)
                    .name(c"vs"),
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::FRAGMENT)
                    .module(module)
                    .name(c"fs"),
            ];
            let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
            let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
                .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
            let viewport_state = vk::PipelineViewportStateCreateInfo::default()
                .viewport_count(1)
                .scissor_count(1);
            let rasterizer = vk::PipelineRasterizationStateCreateInfo::default()
                .polygon_mode(vk::PolygonMode::FILL)
                .cull_mode(vk::CullModeFlags::NONE)
                .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
                .line_width(1.0);
            // One fragment per pixel writes every covered
            // sample, which is the seed: each sample starts
            // from the retained texel, not from a share of it.
            let multisample = vk::PipelineMultisampleStateCreateInfo::default()
                .rasterization_samples(sample_flags(samples));
            let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
                .depth_test_enable(false)
                .depth_write_enable(false)
                .stencil_test_enable(false);
            let blend_attachments = [vk::PipelineColorBlendAttachmentState::default()
                .blend_enable(false)
                .color_write_mask(vk::ColorComponentFlags::RGBA)];
            let blend =
                vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_attachments);
            let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
            let dynamic =
                vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);
            let pipeline_info = vk::GraphicsPipelineCreateInfo::default()
                .stages(&stages)
                .vertex_input_state(&vertex_input)
                .input_assembly_state(&input_assembly)
                .viewport_state(&viewport_state)
                .rasterization_state(&rasterizer)
                .multisample_state(&multisample)
                .depth_stencil_state(&depth_stencil)
                .color_blend_state(&blend)
                .dynamic_state(&dynamic)
                .layout(layout)
                .render_pass(render_pass)
                .subpass(0);
            // SAFETY: pipeline_info and everything it borrows
            // outlive the call; the pass is the scene's own.
            let pipelines = unsafe {
                d.create_graphics_pipelines(vk::PipelineCache::null(), &[pipeline_info], None)
            }
            .map_err(|(_, e)| VulkanError::from(e))?;
            Ok(pipelines[0])
        })();
        match built {
            Ok(pipeline) => {
                self.state.seed_pipelines.push(CachedSeed {
                    samples,
                    depth_format,
                    set_layout,
                    module,
                    layout,
                    pipeline,
                });
                Ok(self.state.seed_pipelines.len() - 1)
            }
            Err(error) => {
                // SAFETY: creation failed partway; nothing was
                // submitted naming these handles.
                unsafe {
                    if layout != vk::PipelineLayout::null() {
                        d.destroy_pipeline_layout(layout, None);
                    }
                    if module != vk::ShaderModule::null() {
                        d.destroy_shader_module(module, None);
                    }
                    if set_layout != vk::DescriptorSetLayout::null() {
                        d.destroy_descriptor_set_layout(set_layout, None);
                    }
                }
                Err(error)
            }
        }
    }
}

/// Descriptor layout for one set: uniform bindings and sampled-image /
/// sampler pairs exactly as the linked module declares them. Empty
/// groups still get an (empty) layout, so set numbers never shift.
fn descriptor_layout(
    device: &ash::Device,
    bindings: &[(u32, vk::DescriptorType, vk::ShaderStageFlags)],
) -> Result<vk::DescriptorSetLayout, VulkanError> {
    let entries: Vec<vk::DescriptorSetLayoutBinding> = bindings
        .iter()
        .map(|(binding, ty, stages)| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(*binding)
                .descriptor_type(*ty)
                .descriptor_count(1)
                .stage_flags(*stages)
        })
        .collect();
    let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&entries);
    // SAFETY: info and its entries outlive the call.
    Ok(unsafe { device.create_descriptor_set_layout(&info, None) }?)
}

impl GxmSceneRenderer {
    /// The cached pipeline for `key`, creating it from the linked
    /// module on a miss. Creation failure frees exactly what was made.
    fn pipeline(
        &mut self,
        device: &Device,
        key: PipelineKey,
        linked: &vitars_shader::LinkedProgram,
        gxp: &GxpRecompile,
        render_pass: vk::RenderPass,
    ) -> PlanResult<usize> {
        if let Some(index) = self.state.pipelines.iter().position(|p| p.key == key) {
            return Ok(index);
        }
        if self.state.pipelines.len() >= 512 {
            return refuse(IneligibleReason::ResourceLimit);
        }
        // The clip fixup, spelled for Vulkan: the guest viewport depth
        // mapping, and clip Y negated against the positive-height
        // viewport (the wgpu path passes `yflip = false` because its
        // viewport already puts ndc +1 at the top; Vulkan's puts it at
        // the bottom, so the negation the guest's yScale sense needs
        // flips sign here). Depth clamping stays in the shader: the
        // depth-clamp feature is not enabled on this device.
        let wgsl = inject_clip_fixup(&linked.wgsl, ZFix::Viewport, true, false, None, true, true)
            .ok_or(IneligibleReason::ClipFixup)?;
        let wgsl = vitars_shader::wgsl::hoist_diagnostics(&wgsl);
        let words = wgsl_to_spirv(&wgsl).map_err(|_| IneligibleReason::LinkFailed)?;
        let d = device.handle().clone();

        let mut layouts = [vk::DescriptorSetLayout::null(); 4];
        let mut module = vk::ShaderModule::null();
        let mut layout = vk::PipelineLayout::null();
        let built = (|| -> PlanResult<vk::Pipeline> {
            let uniform = vk::DescriptorType::UNIFORM_BUFFER;
            let vertex = vk::ShaderStageFlags::VERTEX;
            let fragment = vk::ShaderStageFlags::FRAGMENT;
            let vsa_bindings = [(0, uniform, vertex)];
            layouts[0] = descriptor_layout(
                &d,
                if key.vsa_lanes > 0 {
                    &vsa_bindings[..]
                } else {
                    &[][..]
                },
            )?;
            let fsa_bindings = [(0, uniform, fragment)];
            layouts[1] = descriptor_layout(
                &d,
                if key.fsa_lanes > 0 {
                    &fsa_bindings[..]
                } else {
                    &[][..]
                },
            )?;
            let mut sampler_bindings = Vec::with_capacity(key.sampler_units.len() * 2);
            for i in 0..key.sampler_units.len() as u32 {
                sampler_bindings.push((i * 2, vk::DescriptorType::SAMPLED_IMAGE, fragment));
                sampler_bindings.push((i * 2 + 1, vk::DescriptorType::SAMPLER, fragment));
            }
            layouts[2] = descriptor_layout(&d, &sampler_bindings)?;
            layouts[3] = descriptor_layout(&d, &[(0, uniform, vertex | fragment)])?;

            let module_info = vk::ShaderModuleCreateInfo::default().code(&words);
            // SAFETY: module_info and the words it borrows outlive the call.
            module =
                unsafe { d.create_shader_module(&module_info, None) }.map_err(VulkanError::from)?;
            let layout_info = vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts);
            // SAFETY: layout_info and the layouts it borrows outlive the call.
            layout = unsafe { d.create_pipeline_layout(&layout_info, None) }
                .map_err(VulkanError::from)?;

            let stages = [
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vertex)
                    .module(module)
                    .name(c"vs_main"),
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(fragment)
                    .module(module)
                    .name(c"fs_main"),
            ];
            // Every attribute repacks to vec4<f32>: the linked module
            // declares that type (no guest attribute spec was handed to
            // the link), so one format serves every layout.
            let stride = (key.vertex_layout.len() as u32 * 16).max(16);
            let vertex_bindings = [vk::VertexInputBindingDescription::default()
                .binding(0)
                .stride(stride)
                .input_rate(vk::VertexInputRate::VERTEX)];
            let vertex_attributes: Vec<vk::VertexInputAttributeDescription> = key
                .vertex_layout
                .iter()
                .enumerate()
                .map(|(i, (location, ..))| {
                    vk::VertexInputAttributeDescription::default()
                        .location(*location)
                        .binding(0)
                        .format(vk::Format::R32G32B32A32_SFLOAT)
                        .offset(i as u32 * 16)
                })
                .collect();
            let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
                .vertex_binding_descriptions(&vertex_bindings)
                .vertex_attribute_descriptions(&vertex_attributes);
            let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
                .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
            // Viewport, scissor and stencil reference are per-draw.
            let viewport_state = vk::PipelineViewportStateCreateInfo::default()
                .viewport_count(1)
                .scissor_count(1);
            let cull = cull_flags(gxp.cull_mode).ok_or(IneligibleReason::BlendState)?;
            let rasterizer = vk::PipelineRasterizationStateCreateInfo::default()
                .polygon_mode(vk::PolygonMode::FILL)
                .cull_mode(cull)
                // CLOCKWISE front, so a framebuffer triangle classifies
                // here exactly as it does under wgpu's counter-clockwise
                // front with its Y-flipped viewport: the guest cull
                // mapping, the stencil faces and the shader's
                // front_facing all keep the measured wgpu sense.
                .front_face(vk::FrontFace::CLOCKWISE)
                // Guest (factor, units) spelled as the wgpu path
                // spells them: slope factor, constant factor.
                .depth_bias_enable(gxp.depth_bias != (0, 0))
                .depth_bias_constant_factor(gxp.depth_bias.1 as f32)
                .depth_bias_slope_factor(gxp.depth_bias.0 as f32)
                .depth_bias_clamp(0.0)
                .line_width(1.0);
            // The guest's exact sample count, no alpha-to-coverage
            // and no per-sample shading: one fragment per pixel,
            // as on the wgpu path.
            let multisample = vk::PipelineMultisampleStateCreateInfo::default()
                .rasterization_samples(sample_flags(key.samples));
            let front = stencil_face(&gxp.stencil, 0);
            let back = if gxp.two_sided {
                stencil_face(&gxp.stencil, 7)
            } else {
                front
            };
            let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
                .depth_test_enable(true)
                .depth_write_enable(gxp.depth_write)
                .depth_compare_op(compare_op(gxp.depth_func >> 22))
                .stencil_test_enable(!stencil_is_default(&gxp.stencil, gxp.two_sided))
                .front(front)
                .back(back);
            let [
                _mask,
                color_func,
                alpha_func,
                color_src,
                color_dst,
                alpha_src,
                alpha_dst,
            ] = gxp.blend_state;
            let (cs, cd, co) = blend_component(color_func, color_src, color_dst)
                .ok_or(IneligibleReason::BlendState)?;
            let (asrc, adst, ao) = blend_component(alpha_func, alpha_src, alpha_dst)
                .ok_or(IneligibleReason::BlendState)?;
            let blend_attachments = [vk::PipelineColorBlendAttachmentState::default()
                .blend_enable(true)
                .src_color_blend_factor(cs)
                .dst_color_blend_factor(cd)
                .color_blend_op(co)
                .src_alpha_blend_factor(asrc)
                .dst_alpha_blend_factor(adst)
                .alpha_blend_op(ao)
                .color_write_mask(colour_write_mask(
                    gxp.blend_state[0],
                    gxp.fragment_program_enabled,
                ))];
            let blend =
                vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_attachments);
            let dynamic_states = [
                vk::DynamicState::VIEWPORT,
                vk::DynamicState::SCISSOR,
                vk::DynamicState::STENCIL_REFERENCE,
            ];
            let dynamic =
                vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);
            let pipeline_info = vk::GraphicsPipelineCreateInfo::default()
                .stages(&stages)
                .vertex_input_state(&vertex_input)
                .input_assembly_state(&input_assembly)
                .viewport_state(&viewport_state)
                .rasterization_state(&rasterizer)
                .multisample_state(&multisample)
                .depth_stencil_state(&depth_stencil)
                .color_blend_state(&blend)
                .dynamic_state(&dynamic)
                .layout(layout)
                .render_pass(render_pass)
                .subpass(0);
            // SAFETY: pipeline_info and everything it borrows outlive
            // the call; the pass is the cached offscreen pass.
            let pipelines = unsafe {
                d.create_graphics_pipelines(vk::PipelineCache::null(), &[pipeline_info], None)
            }
            .map_err(|(_, e)| VulkanError::from(e))?;
            Ok(pipelines[0])
        })();
        match built {
            Ok(pipeline) => {
                self.state.pipelines.push(CachedPipeline {
                    key,
                    layouts,
                    module,
                    layout,
                    pipeline,
                });
                Ok(self.state.pipelines.len() - 1)
            }
            Err(error) => {
                // SAFETY: nothing here was submitted; destroy exactly
                // what creation made, in reverse order.
                unsafe {
                    if layout != vk::PipelineLayout::null() {
                        d.destroy_pipeline_layout(layout, None);
                    }
                    if module != vk::ShaderModule::null() {
                        d.destroy_shader_module(module, None);
                    }
                    for set_layout in layouts {
                        if set_layout != vk::DescriptorSetLayout::null() {
                            d.destroy_descriptor_set_layout(set_layout, None);
                        }
                    }
                }
                Err(error)
            }
        }
    }
}

/// A draw's own index count: the GXP count when a shader pair is
/// present (the fixed-function count stays zero for shader draws in
/// the live builder), the fixed-function count otherwise.
fn effective_index_count(draw: &GxmDraw) -> u32 {
    draw.gxp
        .as_ref()
        .map_or(draw.index_count, |gxp| gxp.index_count)
}

/// Whether any draw in `scene` rasterises into a `width` x `height`
/// target: a scene with none is exactly its clear, which this
/// renderer never presents or writes back as a drawn target.
fn scene_draws_anything(scene: &RenderScene, width: u32, height: u32) -> bool {
    scene.draws.iter().any(|draw| {
        effective_index_count(draw) != 0
            && !draw
                .region_clip
                .rect_in(width, height)
                .is_some_and(|(_, _, w, h)| w == 0 || h == 0)
    })
}

/// Whether a chain's shape is one `draw_chain` carries exactly.
/// Per-scene eligibility stays with `plan_scene`; this is only what
/// sequencing the scenes adds: target identity, composition and
/// sampling an earlier pass.
fn chain_shape(scenes: &[RenderScene]) -> Result<(), IneligibleReason> {
    if scenes.is_empty() {
        return Err(IneligibleReason::NoTarget);
    }
    for (index, scene) in scenes.iter().enumerate() {
        let Some(target) = scene.target.as_ref() else {
            return Err(IneligibleReason::NoTarget);
        };
        // An unnamed target cannot be matched to its sampler or
        // written back. A pass with no effective draw leaves its
        // surface untouched on hardware, so clearing it here would
        // invent pixels - and writing that clear back would corrupt
        // guest memory.
        if target.data_addr == 0
            || !scene_draws_anything(scene, target.width, target.height)
        {
            return Err(IneligibleReason::ChainShape);
        }
        for earlier in &scenes[..index] {
            let Some(earlier_target) = earlier.target.as_ref() else {
                continue;
            };
            // Naming that exact surface again composes onto its
            // image; the sample state may differ, as the image a
            // composition seeds from is the resolved one either
            // way. Any other overlap - a sub-rectangle, the same
            // address at another extent, pitch or format, a shifted
            // tile - reinterprets the image, and the readback that
            // seeds a composition names one exact surface.
            if retained_key(target) == retained_key(earlier_target) {
                continue;
            }
            if ranges_overlap(
                target.data_addr,
                surface_bytes(target.stride_px, target.width, target.height),
                earlier_target.data_addr,
                surface_bytes(
                    earlier_target.stride_px,
                    earlier_target.width,
                    earlier_target.height,
                ),
            ) {
                return Err(IneligibleReason::ChainShape);
            }
        }
        for texture in scene
            .draws
            .iter()
            .filter_map(|draw| draw.gxp.as_ref())
            .flat_map(|gxp| gxp.textures.iter().chain(gxp.vertex_textures.iter()))
            .map(|bound| &bound.tex)
        {
            for earlier in &scenes[..index] {
                // An exact depth or stencil plane sample is
                // served from the retained surface, converted
                // to the declared format. It is judged before
                // the colour overlap below: a title allocates
                // depth beside colour, so the plane's address
                // lies inside the colour surface's range and a
                // range match would claim it for the colour
                // image. Any other overlap of a plane - an
                // offset, another extent or format - refuses
                // rather than reading the guest bytes the GPU
                // never wrote.
                if exact_depth_sample(texture, earlier).is_some() {
                    continue;
                }
                let texture_bytes = texture_guest_bytes(texture);
                let (plane_width, plane_height) = earlier
                    .depth_extent
                    .or_else(|| {
                        earlier
                            .target
                            .as_ref()
                            .map(|target| (target.width, target.height))
                    })
                    .unwrap_or((1, 1));
                let texels = (plane_width as u64).saturating_mul(plane_height as u64);
                if ranges_overlap(
                    texture.data_addr,
                    texture_bytes,
                    earlier.depth_addr,
                    texels.saturating_mul(4),
                ) || ranges_overlap(
                    texture.data_addr,
                    texture_bytes,
                    earlier.stencil_addr,
                    texels,
                ) {
                    return Err(IneligibleReason::Texture);
                }
                let Some(earlier_target) = earlier.target.as_ref() else {
                    continue;
                };
                if !ranges_overlap(
                    texture.data_addr,
                    texture_bytes,
                    earlier_target.data_addr,
                    surface_bytes(
                        earlier_target.stride_px,
                        earlier_target.width,
                        earlier_target.height,
                    ),
                ) {
                    continue;
                }
                // Only the exact live target substitutes: same start,
                // same extent, one face, and guest bytes nothing
                // wrote - the witness that separates a live target
                // from a recycled allocation. A sub-rectangle or a
                // reinterpretation keeps the software picture.
                if texture.data_addr != earlier_target.data_addr
                    || texture.width != earlier_target.width
                    || texture.height != earlier_target.height
                    || texture.faces != 1
                    || !texture.guest_bytes_unwritten
                    || texture.texel != TexelSeam::Rgba8
                    || texture.base_format != 0x0c
                    || texture.swizzle != 0
                    || texture.row_bytes as u64
                        != earlier_target.stride_px.max(earlier_target.width) as u64 * 4
                    || texture.compressed.is_some()
                    || texture.raw.is_some()
                    || texture.planar_yuv.is_some()
                {
                    return Err(IneligibleReason::Texture);
                }
            }
        }
    }
    Ok(())
}

/// A surface's guest byte extent, saturating: guest dimensions are
/// not yet extent-checked when chain shape is judged.
fn surface_bytes(stride_px: u32, width: u32, height: u32) -> u64 {
    (stride_px.max(width) as u64)
        .saturating_mul(height as u64)
        .saturating_mul(4)
}

fn ranges_overlap(a_addr: u32, a_bytes: u64, b_addr: u32, b_bytes: u64) -> bool {
    if a_addr == 0 || b_addr == 0 {
        return false;
    }
    let (a, b) = (a_addr as u64, b_addr as u64);
    a < b.saturating_add(b_bytes) && b < a.saturating_add(a_bytes)
}

/// `scene` with every texture naming an already-drawn target
/// carrying that target's readback instead of the stale guest
/// bytes. A target a later depth store superseded (`live`
/// false) no longer stands as the surface's colour and does
/// not substitute. Sampler state - filters, address modes,
/// gamma, declared levels - is the guest binding's own and
/// stays.
fn substitute_rendered(
    scene: &RenderScene,
    rendered: &[GxmChainTarget],
    live: &[bool],
    retained: &mut RetainedTargets,
) -> Result<RenderScene, IneligibleReason> {
    if rendered.is_empty() && retained.images.is_empty() {
        return Ok(scene.clone());
    }
    let mut scene = scene.clone();
    for draw in &mut scene.draws {
        let Some(gxp) = draw.gxp.as_mut() else {
            continue;
        };
        for bound in Arc::make_mut(&mut gxp.textures)
            .iter_mut()
            .chain(Arc::make_mut(&mut gxp.vertex_textures).iter_mut())
        {
            // A depth or stencil plane descriptor is never a
            // colour sample: the retained surface answers it at
            // plan time, converted, and substituting colour
            // bytes here would claim the plane for an image.
            if depth_sample_spec(&bound.tex).is_some() {
                continue;
            }
            // This chain's latest live image of the address wins;
            // failing that, the image an earlier frame left there
            // answers a sample whose guest bytes nothing wrote -
            // the display buffer a later frame samples is the
            // measured case. Only the exact descriptor
            // substitutes, the same rule `chain_shape` enforces
            // within a frame: another extent, format, swizzle or
            // pitch at the address is another surface, and
            // drawing it as RGBA8 would invent pixels, so the
            // chain refuses whole instead.
            let rgba = match rendered
                .iter()
                .zip(live)
                .rev()
                .find(|(target, live)| **live && target.data_addr == bound.tex.data_addr)
                .map(|(target, _)| target)
            {
                Some(target) => target.rgba.clone(),
                None if bound.tex.guest_bytes_unwritten => {
                    match retained.sample(bound.tex.data_addr, bound.tex.width, bound.tex.height)
                    {
                        Some((stride_px, rgba)) => {
                            let tex = &bound.tex;
                            if tex.faces != 1
                                || tex.texel != TexelSeam::Rgba8
                                || tex.base_format != 0x0c
                                || tex.swizzle != 0
                                || tex.row_bytes as u64
                                    != stride_px.max(tex.width) as u64 * 4
                                || tex.compressed.is_some()
                                || tex.raw.is_some()
                                || tex.planar_yuv.is_some()
                            {
                                return Err(IneligibleReason::Texture);
                            }
                            rgba
                        }
                        None => continue,
                    }
                }
                None => continue,
            };
            let tex = &mut bound.tex;
            tex.rgba = Texels::ready(rgba);
            tex.texel = TexelSeam::Rgba8;
            tex.base_format = 0x0c;
            tex.swizzle = 0;
            tex.guest_bytes_unwritten = false;
            tex.row_bytes = tex.width * 4;
            tex.compressed = None;
            tex.raw = None;
            tex.planar_yuv = None;
        }
    }
    Ok(scene)
}

/// The ordinary four-channel 8-bit colour surface: base zero, bits
/// 21:20 the storage swizzle, no other low bit.
fn target_format_eligible(format: u32) -> bool {
    format & 0xF180_0000 == 0 && format & !0x0030_0000 == 0
}

/// Effective sampler LOD clamp: Vulkan requires `minLod <= maxLod`, so
/// a guest `lod_min` past the chain's last level clamps to it.
fn effective_lod_min(lod_min: u32, levels: u32) -> u32 {
    lod_min.min(15).min(levels.saturating_sub(1))
}

/// The Vulkan viewport rectangle for one draw, or `None` when the
/// guest viewport is degenerate. Disabled and all-zero viewports cover
/// the whole target; a non-finite, zero-scale or wholly outside
/// viewport refuses the scene instead of becoming fullscreen.
fn planned_viewport(gxp: &GxpRecompile, width: u32, height: u32) -> Option<(f32, f32, f32, f32)> {
    if gxp.viewport_enable == SCE_GXM_VIEWPORT_DISABLED
        || gxp.viewport.iter().all(|value| *value == 0.0)
    {
        return Some((0.0, 0.0, width as f32, height as f32));
    }
    if !gxp.viewport.iter().all(|value| value.is_finite())
        || gxp.viewport[1] <= 0.0
        || gxp.viewport[3] == 0.0
    {
        return None;
    }
    // A viewport extending past the target would be clamped by the
    // shared helper, changing the NDC mapping rather than clipping;
    // refuse it whole instead of squashing the picture.
    let (ux, uy) = (
        gxp.viewport[0] - gxp.viewport[1],
        gxp.viewport[2] - gxp.viewport[3].abs(),
    );
    if ux < 0.0
        || uy < 0.0
        || ux + 2.0 * gxp.viewport[1] > width as f32
        || uy + 2.0 * gxp.viewport[3].abs() > height as f32
    {
        return None;
    }
    match vitars_platform::gpu::viewport_rect(gxp.viewport_enable, &gxp.viewport, width, height) {
        Some((x, y, w, h)) if x.is_finite() && y.is_finite() && w > 0.0 && h > 0.0 => {
            Some((x, y, w, h))
        }
        Some(_) => None,
        None => {
            let (x, y) = (
                gxp.viewport[0] - gxp.viewport[1].abs(),
                gxp.viewport[2] - gxp.viewport[3].abs(),
            );
            let (w, h) = (2.0 * gxp.viewport[1].abs(), 2.0 * gxp.viewport[3].abs());
            if x == 0.0 && y == 0.0 && w == width as f32 && h == height as f32 {
                Some((0.0, 0.0, w, h))
            } else {
                None
            }
        }
    }
}

/// Append `bytes` to an arena at `align`, returning the offset.
fn arena_push(arena: &mut Vec<u8>, bytes: &[u8], align: usize) -> PlanResult<u64> {
    let offset = arena.len().next_multiple_of(align.max(1));
    let end = offset
        .checked_add(bytes.len())
        .ok_or(IneligibleReason::ResourceLimit)?;
    // A generous but finite planning budget: a pathological scene
    // refuses cleanly instead of exhausting host memory.
    if end > 512 * 1024 * 1024 {
        return refuse(IneligibleReason::ResourceLimit);
    }
    arena.resize(offset, 0);
    arena.extend_from_slice(bytes);
    Ok(offset as u64)
}

/// SA uniform bytes: the guest's bank, zero-padded or truncated to the
/// declared lane extent.
fn sa_bytes(source: &[u8], lanes: u32) -> Vec<u8> {
    let bytes = (lanes.div_ceil(4) as usize) * 16;
    let mut out = vec![0u8; bytes];
    let take = source.len().min(bytes);
    out[..take].copy_from_slice(&source[..take]);
    out
}

impl GxmSceneRenderer {
    /// Plan a whole scene, or refuse it whole. No scene resource is
    /// created here; pipelines and samplers may enter their caches,
    /// which is safe whether or not the scene then draws.
    fn plan_scene(
        &mut self,
        device: &Device,
        scene: &RenderScene,
        start: ColourStart,
        retain_depth_sample: bool,
    ) -> PlanResult<PlannedScene> {
        // Cache bounds clear wholesale between scenes, never mid-plan:
        // planned draws name pipelines by index, and the previous
        // execution has already waited its fence.
        if self.state.pipelines.len() >= 512 || self.state.samplers.len() >= 256 {
            let _queue = device.lock_queue();
            device.wait_idle()?;
            for pipeline in &self.state.pipelines {
                pipeline.destroy(device.handle());
            }
            self.state.pipelines.clear();
            // SAFETY: idled above; nothing submitted uses the samplers.
            unsafe {
                for sampler in self.state.samplers.values() {
                    device.handle().destroy_sampler(*sampler, None);
                }
            }
            self.state.samplers.clear();
        }
        let Some(target) = scene.target.as_ref() else {
            return refuse(IneligibleReason::NoTarget);
        };
        if target.width == 0
            || target.height == 0
            || target.width > vitars_platform::gpu::MAX_SURFACE_EXTENT
            || target.height > vitars_platform::gpu::MAX_SURFACE_EXTENT
        {
            return refuse(IneligibleReason::ResourceLimit);
        }
        if scene.draws.len() > (u32::MAX / 4) as usize {
            return refuse(IneligibleReason::ResourceLimit);
        }
        // A draw clipped away whole, or with no indices, contributes
        // nothing whatever its state; skipping it is exact. A scene
        // whose draws all skip is exactly its clear, so the gates
        // below do not refuse it.
        // The fixed-function count is zero for every shader draw in
        // the live builder, so the GXP count is the draw's own when
        // a shader pair is present.
        let skipped = |draw: &GxmDraw| {
            effective_index_count(draw) == 0
                || draw
                    .region_clip
                    .rect_in(target.width, target.height)
                    .is_some_and(|(_, _, w, h)| w == 0 || h == 0)
        };
        let draws_anything = !scene.draws.iter().all(&skipped);
        // The attachments' sample count. A scene that draws
        // nothing is exactly its clear at any count, so it
        // stays single-sample and its depth hand-off keeps the
        // exact single-sample spelling.
        let mut samples = 1;
        if draws_anything {
            if diagnostic_knob_set() {
                return refuse(IneligibleReason::DiagnosticKnob);
            }
            // The ordinary four-channel 8-bit surface. Its base is
            // zero and bits 21:20 are the storage swizzle; the
            // fragment colour is logical RGBA under every spelling,
            // which is what this readback carries. Writing the guest
            // surface back in its storage order is a later slice and
            // is not claimed here. Every other base, and any other
            // low bit, keeps its path.
            if !target_format_eligible(target.format) {
                return refuse(IneligibleReason::TargetFormat);
            }
            if target.gamma {
                return refuse(IneligibleReason::TargetGamma);
            }
            samples =
                target_sample_count(target.multisample, target.msaa_downscale, no_multisample())
                    .ok_or(IneligibleReason::TargetMsaa)?;
        }
        check_target_extent(device, target.width, target.height)
            .map_err(|_| IneligibleReason::ResourceLimit)?;
        let limits = device.limits();
        if limits.max_bound_descriptor_sets < 4 {
            return refuse(IneligibleReason::ResourceLimit);
        }
        // The depth format must attach at the scene's sample
        // count as well as at all: a multisampled pass whose
        // preferred format stops at one sample takes the next
        // format that carries the count, and a device with
        // none refuses the multisampling by name rather than
        // rasterising single-sample under a multisampled
        // target.
        let depth_candidates = [
            vk::Format::D32_SFLOAT_S8_UINT,
            vk::Format::D24_UNORM_S8_UINT,
            vk::Format::D32_SFLOAT,
            vk::Format::D16_UNORM,
        ];
        let depth_format = choose_gxm_depth_format(
            &depth_candidates.map(|format| {
                let features = if samples == 1
                    || device
                        .image_sample_counts(
                            format,
                            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
                        )
                        .is_some_and(|counts| counts.contains(sample_flags(samples)))
                {
                    device.format_features(format)
                } else {
                    vk::FormatFeatureFlags::empty()
                };
                (format, features)
            }),
        )
        .ok_or(if samples > 1 {
            IneligibleReason::TargetMsaa
        } else {
            IneligibleReason::ResourceLimit
        })?;
        if samples > 1 {
            // The colour attachment and its resolve, at the
            // guest's count: the format's own sample counts and
            // the framebuffer limits must both carry it.
            let colour_counts = device.image_sample_counts(
                vk::Format::R8G8B8A8_UNORM,
                vk::ImageUsageFlags::COLOR_ATTACHMENT,
            );
            if !colour_counts.is_some_and(|counts| counts.contains(sample_flags(samples)))
                || !limits
                    .framebuffer_color_sample_counts
                    .contains(sample_flags(samples))
                || !limits
                    .framebuffer_depth_sample_counts
                    .contains(sample_flags(samples))
                || (has_stencil(depth_format)
                    && !limits
                        .framebuffer_stencil_sample_counts
                        .contains(sample_flags(samples)))
            {
                return refuse(IneligibleReason::TargetMsaa);
            }
        }
        // The colour target itself must attach and read back - and
        // take the seeding copy when composing - and the sampled
        // formats below must sample; checked per format where used,
        // this one up front.
        let colour_features = device.format_features(vk::Format::R8G8B8A8_UNORM);
        let mut colour_required =
            vk::FormatFeatureFlags::COLOR_ATTACHMENT | vk::FormatFeatureFlags::TRANSFER_SRC;
        if start.loads() {
            // A single-sample load copies the retained image in;
            // a multisampled load uploads it as the seed texture
            // the seed draw loads per texel.
            colour_required |= vk::FormatFeatureFlags::TRANSFER_DST;
            if samples > 1 {
                colour_required |= vk::FormatFeatureFlags::SAMPLED_IMAGE;
            }
        }
        if !colour_features.contains(colour_required) {
            return refuse(IneligibleReason::ResourceLimit);
        }
        // The depth hand-off this scene asks for. `depth_intent`
        // carries the wgpu gates: an empty scene produces no
        // pass and neither loads nor stores, while a scene whose
        // draws all skip still loads and stores as named even
        // though its colour is exactly its clear - `chain_shape`
        // refuses both shapes in a chain, so only `draw_scene`
        // reaches either. A store, or a load a retained surface
        // can serve, copies through the depth format, so a
        // device that cannot transfer that format refuses whole
        // rather than dropping the surface; a load with nothing
        // retained needs no copy and starts cleared.
        let intent = depth_intent(
            scene,
            target.width,
            target.height,
            depth_format,
            crate::gpu_state::zls_on(),
        );
        let depth_load = intent.load.and_then(|key| {
            depth_load(&self.state.pending_depth, &self.state.depth, &key)
                .map(|image| (key, image.image))
        });
        // A surface a later pass samples is retained for the
        // chain whether or not the guest stores it, unless the
        // store already retains it. An empty scene produces no
        // pass and retains nothing, as it neither loads nor
        // stores; a chain refuses empty passes whole, so only
        // a drawn writer reaches this.
        let depth_sample_store = (retain_depth_sample
            && intent.store.is_none()
            && scene.depth_addr != 0
            && !scene.draws.is_empty())
        .then(|| depth_key(scene.depth_addr, target.width, target.height, depth_format));
        if samples > 1
            && (intent.store.is_some() || intent.load.is_some() || depth_sample_store.is_some())
        {
            // Per-sample depth cannot be retained, loaded or
            // sampled exactly through the single-sample surface
            // the hand-off keeps, and Vulkan resolves colour
            // only. A named load refuses whether or not a surface
            // is retained: the retained lookup keys by this
            // scene's depth format, which the sample count may
            // have changed, so a miss cannot prove nothing is
            // there to load. The scene refuses whole rather than
            // storing one sample as if it were the surface, or
            // clearing over a surface it failed to find.
            return refuse(IneligibleReason::TargetMsaa);
        }
        let depth_features = device.format_features(depth_format);
        if (intent.store.is_some() || depth_load.is_some() || depth_sample_store.is_some())
            && !depth_features.contains(
                vk::FormatFeatureFlags::TRANSFER_SRC | vk::FormatFeatureFlags::TRANSFER_DST,
            )
        {
            return refuse(IneligibleReason::DepthLoad);
        }
        // Pipelines plan against the clear pass; the other
        // variants are compatible with it and created at
        // execution.
        let render_pass = self.render_pass(device, depth_format, samples, false, false, false)?;
        let uniform_align = (limits.min_uniform_buffer_offset_alignment as usize).max(16);

        let mut planned = PlannedScene {
            width: target.width,
            height: target.height,
            depth_format,
            samples,
            start,
            depth_load,
            depth_store: intent.store,
            depth_sample_store,
            stencil_addr: scene.stencil_addr,
            depth_store_sampleable: depth_features.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE),
            colour_addr: target.data_addr,
            colour_range: surface_bytes(target.stride_px, target.width, target.height),
            writes_colour: !scene.draws.is_empty(),
            depth_clear: if scene.depth_clear.is_nan() {
                1.0
            } else {
                scene.depth_clear.clamp(0.0, 1.0)
            },
            stencil_clear: scene.stencil_clear,
            draws: Vec::with_capacity(scene.draws.len()),
            textures: Vec::new(),
            arena: Vec::new(),
            staging: Vec::new(),
        };
        // Texture images deduplicated by content identity plus every
        // property that changes the image; sampler state is separate.
        let mut texture_index: HashMap<(u64, u32, u32, i32, u32, u32), usize> = HashMap::new();

        for draw in &scene.draws {
            if skipped(draw) {
                continue;
            }
            let planned_draw = self.plan_draw(
                device,
                scene,
                draw,
                depth_format,
                render_pass,
                uniform_align,
                &limits,
                &mut planned,
                &mut texture_index,
            )?;
            planned.draws.push(planned_draw);
        }
        // The clip verdict is measured only once the whole scene has
        // planned, so a refused scene neither measures nor settles a
        // verdict. Each draw's depth block was laid out with the
        // uncorrected sign and reciprocal fit; patch the verdict in.
        if !planned.draws.is_empty() {
            let (scene_negw, depth_fit) = self.state.clip.decide(scene);
            for draw in &planned.draws {
                let corrected = scene_negw
                    && self.state.clip.pair_takes(draw.pair_key)
                    && draw.viewport_enabled;
                let sign = match (corrected, self.state.clip.mode) {
                    (false, _) => 1.0f32,
                    (true, NegW::Negate) => -1.0,
                    (true, _) => 2.0,
                };
                let base = draw.depth_block_offset as usize;
                planned.arena[base + 8..base + 12].copy_from_slice(&sign.to_le_bytes());
                planned.arena[base + 16..base + 20].copy_from_slice(&depth_fit.0.to_le_bytes());
                planned.arena[base + 20..base + 24].copy_from_slice(&depth_fit.1.to_le_bytes());
            }
        }
        Ok(planned)
    }

    #[allow(clippy::too_many_arguments)]
    fn plan_draw(
        &mut self,
        device: &Device,
        scene: &RenderScene,
        draw: &GxmDraw,
        depth_format: vk::Format,
        render_pass: vk::RenderPass,
        uniform_align: usize,
        limits: &vk::PhysicalDeviceLimits,
        planned: &mut PlannedScene,
        texture_index: &mut HashMap<(u64, u32, u32, i32, u32, u32), usize>,
    ) -> PlanResult<PlannedDraw> {
        let Some(gxp) = draw.gxp.as_ref() else {
            return refuse(IneligibleReason::DrawWithoutGxp);
        };
        if !matches!(gxp.primitive, 0x0000_0000 | 0x0C00_0000 | 0x1000_0000) {
            return refuse(IneligibleReason::Primitive);
        }
        if !gxp.mem_windows.is_empty() || !gxp.frag_mem_windows.is_empty() {
            return refuse(IneligibleReason::MemoryWindow);
        }
        if !gxp.frag_store_windows.is_empty() {
            return refuse(IneligibleReason::StoreWindow);
        }
        if !gxp.vertex_textures.is_empty() {
            return refuse(IneligibleReason::VertexSampler);
        }
        if draw_dual_source(gxp) {
            return refuse(IneligibleReason::DestinationBlend);
        }
        if cull_flags(gxp.cull_mode).is_none() {
            return refuse(IneligibleReason::BlendState);
        }
        let [
            _mask,
            color_func,
            alpha_func,
            color_src,
            color_dst,
            alpha_src,
            alpha_dst,
        ] = gxp.blend_state;
        if blend_component(color_func, color_src, color_dst).is_none()
            || blend_component(alpha_func, alpha_src, alpha_dst).is_none()
        {
            return refuse(IneligibleReason::BlendState);
        }
        if !has_stencil(depth_format) && !stencil_is_default(&gxp.stencil, gxp.two_sided) {
            return refuse(IneligibleReason::StencilState);
        }

        let colour_masked_off = if gxp.fragment_program_enabled {
            colour_write_mask(gxp.blend_state[0], true).is_empty()
        } else {
            true
        };
        let linked = vitars_shader::link_programs_memo(
            &gxp.vprog,
            &gxp.fprog,
            vitars_shader::LinkOptions {
                dual_source: false,
                raw_units: 0,
                raw64_output: false,
                dest_multisampled: false,
                guest_attrs: Vec::new(),
                colour_output_masked_off: colour_masked_off,
                alpha_to_red: false,
                patched_against: (!gxp.fprog_patched_vprog.is_empty())
                    .then(|| gxp.fprog_patched_vprog.clone()),
            },
        )
        .map_err(|_| IneligibleReason::LinkFailed)?;
        // The wgpu renderer may have enabled native f16 globally; this
        // device enabled no such feature, so an f16 module refuses
        // rather than failing shader creation.
        if linked.wgsl.contains("enable f16") {
            return refuse(IneligibleReason::LinkFailed);
        }
        if linked.reads_dest_color || linked.dual_source || linked.dest_blend.is_some() {
            return refuse(IneligibleReason::DestinationBlend);
        }
        if !linked.vertex_bindings.mem_windows.is_empty()
            || !linked.fragment_bindings.mem_windows.is_empty()
        {
            return refuse(IneligibleReason::MemoryWindow);
        }
        if !linked.fragment_bindings.store_windows.is_empty() {
            return refuse(IneligibleReason::StoreWindow);
        }
        if !linked.vertex_bindings.samplers.is_empty() {
            return refuse(IneligibleReason::VertexSampler);
        }

        // Vertex layout: every linked attribute fed by the guest
        // attribute at its base lane, repacked to vec4<f32> with the
        // linker's surplus fill above the guest's component count.
        let mut vertex_layout = Vec::with_capacity(linked.vertex_bindings.attributes.len());
        let mut guest_attrs = Vec::with_capacity(linked.vertex_bindings.attributes.len());
        let mut seen_lanes = HashSet::new();
        for attr in &linked.vertex_bindings.attributes {
            if attr.int_fetch.is_some()
                || attr.location >= limits.max_vertex_input_attributes
                || !seen_lanes.insert(attr.base_lane)
            {
                return refuse(IneligibleReason::Attribute);
            }
            let Some(guest) = gxp
                .attributes
                .iter()
                .find(|g| g.reg_index as u32 == attr.base_lane)
            else {
                return refuse(IneligibleReason::Attribute);
            };
            let component_bytes = match guest.gxm_format {
                0 | 1 | 4 | 5 => 1usize,
                2 | 3 | 6 | 7 | 8 => 2,
                9 | 10 => 4,
                _ => return refuse(IneligibleReason::Attribute),
            };
            if guest.components == 0
                || guest.components > 4
                || guest.offset as usize + guest.components as usize * component_bytes
                    > gxp.vertex_stride as usize
            {
                return refuse(IneligibleReason::Attribute);
            }
            let fill: [f32; 4] =
                std::array::from_fn(|c| attr_fill(c, attr.surplus_fill[c].value()));
            vertex_layout.push((
                attr.location,
                attr.base_lane,
                guest.gxm_format,
                guest.components,
                fill.map(f32::to_bits),
            ));
            guest_attrs.push((*guest, fill));
        }
        if vertex_layout.len() as u32 > limits.max_vertex_input_attributes {
            return refuse(IneligibleReason::ResourceLimit);
        }

        // Samplers: 2D and cube, each unit bound exactly once.
        // A three-coordinate binding the container does not
        // declare cube is a volume texture, which this slice
        // does not upload, and a raw binding reads words no
        // sampled image here spells.
        let mut sampler_units = Vec::with_capacity(linked.fragment_bindings.samplers.len());
        let mut seen_units = HashSet::new();
        for binding in &linked.fragment_bindings.samplers {
            if binding.raw
                || (binding.coords >= 3 && !binding.cube)
                || !seen_units.insert(binding.unit)
            {
                note_texture_refusal(format!(
                    "binding unit {} raw {} coords {} cube {}",
                    binding.unit, binding.raw, binding.coords, binding.cube
                ));
                return refuse(IneligibleReason::Texture);
            }
            sampler_units.push((binding.unit, binding.cube && binding.coords >= 3));
        }
        if sampler_units.len() as u32 > limits.max_per_stage_descriptor_samplers
            || sampler_units.len() as u32 > limits.max_per_stage_descriptor_sampled_images
            || sampler_units.len() as u32 > limits.max_descriptor_set_samplers
            || sampler_units.len() as u32 > limits.max_descriptor_set_sampled_images
            || limits.max_per_stage_descriptor_uniform_buffers < 2
            || limits.max_descriptor_set_uniform_buffers < 1
        {
            return refuse(IneligibleReason::ResourceLimit);
        }

        let key = PipelineKey {
            vprog: gxp.vprog.clone(),
            fprog: gxp.fprog.clone(),
            patched: gxp.fprog_patched_vprog.clone(),
            colour_masked_off,
            vertex_layout,
            // The programs in the key already state each unit's
            // dimension; the layout names units alone.
            sampler_units: sampler_units.iter().map(|(unit, _)| *unit).collect(),
            vsa_lanes: linked.vertex_bindings.sa_lane_count,
            fsa_lanes: linked.fragment_bindings.sa_lane_count,
            blend_state: gxp.blend_state,
            fragment_program_enabled: gxp.fragment_program_enabled,
            depth_write: gxp.depth_write,
            depth_func: gxp.depth_func,
            depth_bias: gxp.depth_bias,
            cull_mode: gxp.cull_mode,
            stencil: gxp.stencil,
            two_sided: gxp.two_sided,
            depth_format,
            samples: planned.samples,
        };
        let pipeline = self.pipeline(device, key, &linked, gxp, render_pass)?;

        // Vertices, repacked.
        let guest_stride = gxp.vertex_stride as usize;
        if guest_stride == 0 || gxp.vertices.len() % guest_stride != 0 {
            return refuse(IneligibleReason::Attribute);
        }
        let vertex_count = gxp.vertices.len() / guest_stride;
        let packed_stride = (guest_attrs.len() as u32 * 16).max(16);
        if packed_stride > limits.max_vertex_input_binding_stride
            || packed_stride - 16 > limits.max_vertex_input_attribute_offset
        {
            return refuse(IneligibleReason::ResourceLimit);
        }
        let packed_len = vertex_count
            .checked_mul(packed_stride as usize)
            .filter(|len| *len <= u32::MAX as usize)
            .ok_or(IneligibleReason::ResourceLimit)?;
        let mut packed = Vec::with_capacity(packed_len);
        for vertex in 0..vertex_count {
            let base = vertex * guest_stride;
            if guest_attrs.is_empty() {
                packed.extend_from_slice(&[0u8; 16]);
            }
            for (guest, fill) in &guest_attrs {
                for component in 0..4 {
                    let value = if component < guest.components as usize {
                        read_attr_component(
                            &gxp.vertices,
                            base + guest.offset as usize,
                            guest.gxm_format,
                            component,
                        )
                    } else {
                        fill[component]
                    };
                    packed.extend_from_slice(&value.to_le_bytes());
                }
            }
        }
        let vertex_offset = arena_push(&mut planned.arena, &packed, 16)?;

        // Indices: whole triangles, exact bytes, every index in range
        // (robust buffer access is not enabled on this device).
        if gxp.index_count == 0 || gxp.index_count % 3 != 0 {
            return refuse(IneligibleReason::Index);
        }
        let index_bytes = if gxp.index_u32 { 4 } else { 2 };
        if gxp.indices.len() != gxp.index_count as usize * index_bytes {
            return refuse(IneligibleReason::Index);
        }
        for chunk in gxp.indices.chunks_exact(index_bytes) {
            let index = if gxp.index_u32 {
                u32::from_le_bytes(chunk.try_into().expect("four bytes"))
            } else {
                u16::from_le_bytes(chunk.try_into().expect("two bytes")) as u32
            };
            if index as usize >= vertex_count {
                return refuse(IneligibleReason::Index);
            }
        }
        let index_offset = arena_push(&mut planned.arena, &gxp.indices, 4)?;

        // Uniforms: vertex SA, fragment SA, then the depth block.
        let mut uniforms = Vec::with_capacity(3);
        for (set, lanes, source) in [
            (0, linked.vertex_bindings.sa_lane_count, &gxp.vert_sa),
            (1, linked.fragment_bindings.sa_lane_count, &gxp.frag_sa),
        ] {
            if lanes == 0 {
                continue;
            }
            if (lanes.div_ceil(4) as u64) * 16 > limits.max_uniform_buffer_range as u64 {
                return refuse(IneligibleReason::ResourceLimit);
            }
            let bytes = sa_bytes(source, lanes);
            let offset = arena_push(&mut planned.arena, &bytes, uniform_align)?;
            uniforms.push((set, 0, offset, bytes.len() as u64));
        }
        let pair_key = self.state.clip.pair_key(gxp);
        // Sign and depth fit are placeholders until `plan_scene`
        // patches the measured verdict in.
        let sign = 1.0f32;
        let depth_fit = DEPTH_FIT_RECIP_W;
        let (z_scale, z_offset) = gxm_viewport_depth(&gxp.viewport, pair_key);
        let y_sense = if gxp.viewport[3] > 0.0 { -1.0 } else { 1.0 };
        let window = if gxp.viewport_enable == SCE_GXM_VIEWPORT_DISABLED {
            [1.0, 2.0 / planned.width as f32, 2.0 / planned.height as f32]
        } else {
            [0.0; 3]
        };
        let mut tex_bias = [0f32; 16];
        for bound in gxp.textures.iter() {
            if let Some(slot) = tex_bias.get_mut(bound.unit as usize) {
                *slot = bound.lod_bias;
            }
        }
        let depth_block: Vec<u8> = [
            scene.depth_min,
            scene.depth_scale,
            sign,
            3.0,
            depth_fit.0,
            depth_fit.1,
            z_scale,
            z_offset,
            y_sense,
            window[0],
            window[1],
            window[2],
        ]
        .into_iter()
        .chain(tex_bias)
        .flat_map(f32::to_le_bytes)
        .collect();
        let depth_block_offset = arena_push(&mut planned.arena, &depth_block, uniform_align)?;
        uniforms.push((3, 0, depth_block_offset, depth_block.len() as u64));

        // Textures, in linked sampler order. A unit the capture
        // left unbound - its descriptor named unreadable guest
        // memory - binds the 1x1 zero texel the null-texture
        // substitute spells, replicated over a cube unit's
        // faces, instead of refusing the scene whole.
        let mut textures = Vec::with_capacity(sampler_units.len());
        for (i, (unit, cube_sampler)) in sampler_units.iter().enumerate() {
            let bound = gxp.textures.iter().find(|t| t.unit == *unit);
            let (texture, key) = match bound {
                Some(bound) => {
                    let texture = self.plan_texture(
                        device,
                        scene,
                        &bound.tex,
                        *cube_sampler,
                        limits,
                        planned,
                        texture_index,
                    )?;
                    let key = SamplerKey {
                        min_linear: bound.tex.min_filter_linear,
                        mag_linear: bound.tex.mag_filter_linear,
                        mip_linear: bound.tex.mip_filter != 0,
                        addr_u: bound.tex.addr_mode_u,
                        addr_v: bound.tex.addr_mode_v,
                        lod_min: effective_lod_min(
                            bound.tex.lod_min,
                            planned.textures[texture].levels,
                        ),
                        max_lod_bits: (planned.textures[texture].levels.saturating_sub(1) as f32)
                            .to_bits(),
                    };
                    (texture, key)
                }
                None => {
                    let texture = plan_dummy_texture(planned, *cube_sampler)?;
                    let key = SamplerKey {
                        min_linear: false,
                        mag_linear: false,
                        mip_linear: false,
                        addr_u: 2,
                        addr_v: 2,
                        lod_min: 0,
                        max_lod_bits: 0.0f32.to_bits(),
                    };
                    (texture, key)
                }
            };
            let sampler = self.sampler(device, key)?;
            textures.push((i as u32 * 2, texture, sampler));
        }

        // Viewport and scissor from the shared guest conventions. The
        // shared helper returns None both for the whole target and for
        // a degenerate rectangle; only the former may become fullscreen.
        let (vx, vy, vw, vh) = match planned_viewport(gxp, planned.width, planned.height) {
            Some(rect) => rect,
            None => return refuse(IneligibleReason::Viewport),
        };
        let viewport = vk::Viewport {
            x: vx,
            y: vy,
            width: vw,
            height: vh,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        let scissor = match draw.region_clip.rect_in(planned.width, planned.height) {
            Some((x, y, w, h)) => vk::Rect2D {
                offset: vk::Offset2D {
                    x: x as i32,
                    y: y as i32,
                },
                extent: vk::Extent2D {
                    width: w,
                    height: h,
                },
            },
            None => vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D {
                    width: planned.width,
                    height: planned.height,
                },
            },
        };

        Ok(PlannedDraw {
            pipeline,
            vertex_offset,
            index_offset,
            index_count: gxp.index_count,
            index_type: if gxp.index_u32 {
                vk::IndexType::UINT32
            } else {
                vk::IndexType::UINT16
            },
            uniforms,
            textures,
            viewport,
            scissor,
            stencil_refs: (
                gxp.stencil[6] & 0xff,
                if gxp.two_sided {
                    gxp.stencil[13] & 0xff
                } else {
                    gxp.stencil[6] & 0xff
                },
            ),
            depth_block_offset,
            pair_key,
            viewport_enabled: gxp.viewport_enable != SCE_GXM_VIEWPORT_DISABLED,
        })
    }

    fn plan_texture(
        &mut self,
        device: &Device,
        scene: &RenderScene,
        texture: &GxmTexture,
        cube_sampler: bool,
        limits: &vk::PhysicalDeviceLimits,
        planned: &mut PlannedScene,
        texture_index: &mut HashMap<(u64, u32, u32, i32, u32, u32), usize>,
    ) -> PlanResult<usize> {
        let target = scene.target.as_ref().expect("target checked");
        // A depth or stencil plane descriptor a retained surface
        // answers converts from that surface, for a 2D sampler:
        // the converted image is one face, and binding it to a
        // cube sampler would name the wrong dimension. One
        // nothing retained answers falls through to the
        // ordinary path, which refuses its unwritten guest
        // bytes whole.
        if !cube_sampler
            && let Some(spec) = depth_sample_spec(texture)
            && let Some(index) =
                self.plan_depth_texture(device, scene, texture, spec, limits, planned)?
        {
            return Ok(index);
        }
        // Sampling the scene's own colour or depth surface would read
        // stale guest bytes where the rendered pixels live on the GPU.
        // Any overlap of the texture's guest range with those surfaces
        // refuses, not only an equal start address. Depth and stencil
        // extents are the target's, the only size the scene states.
        let overlaps = |addr: u32, bytes: u64| {
            if texture.data_addr == 0 || addr == 0 {
                return false;
            }
            let tex_start = texture.data_addr as u64;
            let tex_end = tex_start.saturating_add(texture_guest_bytes(texture));
            let start = addr as u64;
            tex_start < start.saturating_add(bytes) && start < tex_end
        };
        let target_bytes = (target.stride_px.max(target.width) as u64) * target.height as u64 * 4;
        let depth_bytes = target.width as u64 * target.height as u64 * 4;
        let Some(shape) = texture_shape(texture, cube_sampler, limits) else {
            note_texture_refusal(format!(
                "shape {}x{} faces {} cube_sampler {cube_sampler} format {:#x} texel {:?}",
                texture.width, texture.height, texture.faces, texture.base_format, texture.texel
            ));
            return refuse(IneligibleReason::Texture);
        };
        if texture.guest_bytes_unwritten
            || overlaps(target.data_addr, target_bytes)
            || overlaps(scene.depth_addr, depth_bytes)
            || overlaps(scene.stencil_addr, depth_bytes)
        {
            note_texture_refusal(format!(
                "unwritten {} addr {:#x} {}x{} faces {} target {:#x} depth {:#x} stencil {:#x}",
                texture.guest_bytes_unwritten,
                texture.data_addr,
                texture.width,
                texture.height,
                texture.faces,
                target.data_addr,
                scene.depth_addr,
                scene.stencil_addr
            ));
            return refuse(IneligibleReason::Texture);
        }
        if address_mode(texture.addr_mode_u).is_none()
            || address_mode(texture.addr_mode_v).is_none()
        {
            return refuse(IneligibleReason::SamplerState);
        }
        if !texture_format_usable(
            device.format_features(shape.format),
            texture_filter_linear(texture, shape.levels),
        ) {
            note_texture_refusal(format!(
                "format {:?} not usable linear {}",
                shape.format,
                texture_filter_linear(texture, shape.levels)
            ));
            return refuse(IneligibleReason::Texture);
        }
        // The format's own image answer: a cube or float shape the
        // device cannot create refuses here, not at upload.
        let flags = if shape.cube {
            vk::ImageCreateFlags::CUBE_COMPATIBLE
        } else {
            vk::ImageCreateFlags::empty()
        };
        let fits = device
            .image_format_properties(
                shape.format,
                vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
                flags,
            )
            .is_some_and(|properties| texture_format_fits(&properties, texture, &shape));
        if !fits {
            note_texture_refusal(format!(
                "format {:?} cannot carry {}x{} layers {} levels {}",
                shape.format, texture.width, texture.height, shape.layers, shape.levels
            ));
            return refuse(IneligibleReason::Texture);
        }
        let identity = (
            texture.key,
            texture.width,
            texture.height,
            shape.format.as_raw(),
            shape.layers,
            shape.levels,
        );
        if texture.rgba.len() != shape.expected_bytes {
            note_texture_refusal(format!(
                "decoded {} bytes, shape expects {} ({}x{} faces {})",
                texture.rgba.len(),
                shape.expected_bytes,
                texture.width,
                texture.height,
                texture.faces
            ));
            return refuse(IneligibleReason::Texture);
        }
        if let Some(index) = texture_index.get(&identity) {
            // The key is a hash of identity inputs, not a proof of equal
            // pixels. Reuse only when the decoded bytes match exactly;
            // a collision uploads its own image instead.
            if planned.textures[*index].source == texture.rgba.as_slice() {
                return Ok(*index);
            }
        }
        // A mip chain is built only for a single RGBA8 face;
        // every other shape uploads its decoded source as
        // stacked layers, one copy per face.
        let mut copies = Vec::with_capacity((shape.levels * shape.layers) as usize);
        if shape.levels > 1 {
            let (chain, chain_levels) =
                build_mip_chain(texture.width, texture.height, 1, &texture.rgba);
            debug_assert_eq!(chain_levels, shape.levels);
            let mut cursor = 0usize;
            for level in 0..shape.levels {
                let w = (texture.width >> level).max(1);
                let h = (texture.height >> level).max(1);
                let bytes = w as usize * h as usize * shape.bytes_per_texel;
                let offset = arena_push(
                    &mut planned.staging,
                    &chain[cursor..cursor + bytes],
                    shape.bytes_per_texel,
                )?;
                copies.push(PlannedCopy {
                    offset,
                    width: w,
                    height: h,
                    level,
                    layer: 0,
                });
                cursor += bytes;
            }
        } else {
            let face_bytes = shape.expected_bytes / shape.faces as usize;
            for layer in 0..shape.layers {
                let start = (layer % shape.faces) as usize * face_bytes;
                let offset = arena_push(
                    &mut planned.staging,
                    &texture.rgba[start..start + face_bytes],
                    shape.bytes_per_texel,
                )?;
                copies.push(PlannedCopy {
                    offset,
                    width: texture.width,
                    height: texture.height,
                    level: 0,
                    layer,
                });
            }
        }
        let index = planned.textures.len();
        planned.textures.push(PlannedTexture {
            width: texture.width,
            height: texture.height,
            levels: shape.levels,
            layers: shape.layers,
            cube: shape.cube,
            format: shape.format,
            source: texture.rgba.to_vec(),
            copies,
            depth_sample: None,
        });
        texture_index.entry(identity).or_insert(index);
        Ok(index)
    }
}

impl GxmSceneRenderer {
    /// Plan a depth or stencil plane sample against the
    /// retained surface it names, or `None` when no retained
    /// surface answers it. The converted image carries the
    /// guest texel exactly: a float image for a depth lane -
    /// 32-bit where the device filters it or the binding
    /// points, half float where linear filtering needs it, as
    /// on the wgpu chain - and RGBA8 for a stencil byte.
    fn plan_depth_texture(
        &mut self,
        device: &Device,
        scene: &RenderScene,
        texture: &GxmTexture,
        spec: DepthSampleSpec,
        limits: &vk::PhysicalDeviceLimits,
        planned: &mut PlannedScene,
    ) -> PlanResult<Option<usize>> {
        let Some((source, key, image)) = depth_sample_lookup(
            &self.state.sampled_depth,
            &self.state.pending_depth,
            &self.state.depth,
            texture.data_addr,
            texture.width,
            texture.height,
            spec.plane,
        )
        .map(|(source, key, image)| (source, key, image.image)) else {
            return Ok(None);
        };
        let target = scene.target.as_ref().expect("target checked");
        // The conversion snapshots the retained surface before
        // the pass, so sampling the depth this pass also loads
        // and tests against is exact. Writing colour over the
        // plane being sampled, or naming the pass's other
        // plane, is not: which surface the binding means stops
        // being provable, so the scene refuses whole.
        let texture_bytes = (texture.row_bytes as u64).saturating_mul(texture.height as u64);
        let other_plane = match spec.plane {
            DepthPlane::Depth => scene.stencil_addr,
            DepthPlane::Stencil => scene.depth_addr,
        };
        if texture.width > limits.max_image_dimension2_d
            || texture.height > limits.max_image_dimension2_d
            || ranges_overlap(
                texture.data_addr,
                texture_bytes,
                target.data_addr,
                surface_bytes(target.stride_px, target.width, target.height),
            )
            || (other_plane != 0 && texture.data_addr == other_plane)
        {
            return refuse(IneligibleReason::Texture);
        }
        let source_format = vk::Format::from_raw(key.3);
        if !device
            .format_features(source_format)
            .contains(vk::FormatFeatureFlags::SAMPLED_IMAGE)
        {
            return refuse(IneligibleReason::DepthLoad);
        }
        if spec.needs_stencil() && !has_stencil(source_format) {
            return refuse(IneligibleReason::StencilState);
        }
        let linear =
            texture.min_filter_linear || texture.mag_filter_linear || texture.mip_filter != 0;
        let candidates: &[vk::Format] = match spec.plane {
            DepthPlane::Stencil => &[vk::Format::R8G8B8A8_UNORM],
            DepthPlane::Depth => &[
                vk::Format::R32G32B32A32_SFLOAT,
                vk::Format::R16G16B16A16_SFLOAT,
            ],
        };
        let format = candidates
            .iter()
            .copied()
            .find(|format| {
                let features = device.format_features(*format);
                features.contains(
                    vk::FormatFeatureFlags::COLOR_ATTACHMENT
                        | vk::FormatFeatureFlags::SAMPLED_IMAGE,
                ) && (!linear
                    || features.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR))
            })
            .ok_or(IneligibleReason::Texture)?;
        if let Some(index) = planned.textures.iter().position(|planned| {
            planned.format == format
                && planned
                    .depth_sample
                    .as_ref()
                    .is_some_and(|sample| sample.spec == spec && sample.source == image)
        }) {
            return Ok(Some(index));
        }
        let convert = self.depth_convert(device, spec, format)?;
        match source {
            DepthSampleSource::Sampled => self.state.sampled_depth.touch(&key),
            DepthSampleSource::Pending => self.state.pending_depth.touch(&key),
            DepthSampleSource::Committed => self.state.depth.touch(&key),
        }
        let index = planned.textures.len();
        planned.textures.push(PlannedTexture {
            width: texture.width,
            height: texture.height,
            levels: 1,
            layers: 1,
            cube: false,
            format,
            source: Vec::new(),
            copies: Vec::new(),
            depth_sample: Some(DepthSamplePlan {
                spec,
                source: image,
                source_format,
                convert,
            }),
        });
        Ok(Some(index))
    }

    /// The cached conversion pipeline for `spec` writing
    /// `format`, creating it on a miss. Creation failure frees
    /// exactly what was made.
    fn depth_convert(
        &mut self,
        device: &Device,
        spec: DepthSampleSpec,
        format: vk::Format,
    ) -> PlanResult<usize> {
        if let Some(index) = self
            .state
            .depth_converts
            .iter()
            .position(|convert| convert.spec == spec && convert.format == format)
        {
            return Ok(index);
        }
        if self.state.depth_converts.len() >= 128 {
            return refuse(IneligibleReason::ResourceLimit);
        }
        let words =
            wgsl_to_spirv(&depth_convert_wgsl(spec)).map_err(|_| IneligibleReason::LinkFailed)?;
        let d = device.handle().clone();
        let mut set_layout = vk::DescriptorSetLayout::null();
        let mut module = vk::ShaderModule::null();
        let mut layout = vk::PipelineLayout::null();
        let mut render_pass = vk::RenderPass::null();
        let built = (|| -> PlanResult<vk::Pipeline> {
            let mut bindings = Vec::with_capacity(2);
            if spec.needs_depth() {
                bindings.push((
                    0,
                    vk::DescriptorType::SAMPLED_IMAGE,
                    vk::ShaderStageFlags::FRAGMENT,
                ));
            }
            if spec.needs_stencil() {
                bindings.push((
                    1,
                    vk::DescriptorType::SAMPLED_IMAGE,
                    vk::ShaderStageFlags::FRAGMENT,
                ));
            }
            set_layout = descriptor_layout(&d, &bindings)?;
            let module_info = vk::ShaderModuleCreateInfo::default().code(&words);
            // SAFETY: module_info and the words it borrows outlive the call.
            module =
                unsafe { d.create_shader_module(&module_info, None) }.map_err(VulkanError::from)?;
            let set_layouts = [set_layout];
            let layout_info = vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts);
            // SAFETY: layout_info and the layouts it borrows outlive the call.
            layout = unsafe { d.create_pipeline_layout(&layout_info, None) }
                .map_err(VulkanError::from)?;
            // One colour attachment, cleared and stored, left in
            // attachment layout for the caller's barrier to make
            // it shader-readable. Entry and exit dependencies
            // state the edges the explicit barriers also state:
            // the retained surface's last write against the
            // fragment read, and the conversion write against
            // the sampling pass.
            let attachments = [vk::AttachmentDescription::default()
                .format(format)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                .initial_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .final_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
            let colour_refs = [vk::AttachmentReference::default()
                .attachment(0)
                .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
            let subpasses = [vk::SubpassDescription::default()
                .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
                .color_attachments(&colour_refs)];
            let dependencies = [
                vk::SubpassDependency::default()
                    .src_subpass(vk::SUBPASS_EXTERNAL)
                    .dst_subpass(0)
                    .src_stage_mask(
                        vk::PipelineStageFlags::FRAGMENT_SHADER
                            | vk::PipelineStageFlags::TRANSFER
                            | vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    )
                    .dst_stage_mask(
                        vk::PipelineStageFlags::FRAGMENT_SHADER
                            | vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    )
                    .src_access_mask(
                        vk::AccessFlags::SHADER_READ
                            | vk::AccessFlags::TRANSFER_WRITE
                            | vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                    )
                    .dst_access_mask(
                        vk::AccessFlags::SHADER_READ
                            | vk::AccessFlags::COLOR_ATTACHMENT_READ
                            | vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                    ),
                vk::SubpassDependency::default()
                    .src_subpass(0)
                    .dst_subpass(vk::SUBPASS_EXTERNAL)
                    .src_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
                    .dst_stage_mask(vk::PipelineStageFlags::FRAGMENT_SHADER)
                    .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ),
            ];
            let pass_info = vk::RenderPassCreateInfo::default()
                .attachments(&attachments)
                .subpasses(&subpasses)
                .dependencies(&dependencies);
            // SAFETY: pass_info and everything it borrows outlive the call.
            render_pass =
                unsafe { d.create_render_pass(&pass_info, None) }.map_err(VulkanError::from)?;
            let stages = [
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::VERTEX)
                    .module(module)
                    .name(c"vs"),
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::FRAGMENT)
                    .module(module)
                    .name(c"fs"),
            ];
            let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
            let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
                .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
            let viewport_state = vk::PipelineViewportStateCreateInfo::default()
                .viewport_count(1)
                .scissor_count(1);
            let rasterizer = vk::PipelineRasterizationStateCreateInfo::default()
                .polygon_mode(vk::PolygonMode::FILL)
                .cull_mode(vk::CullModeFlags::NONE)
                .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
                .line_width(1.0);
            let multisample = vk::PipelineMultisampleStateCreateInfo::default()
                .rasterization_samples(vk::SampleCountFlags::TYPE_1);
            let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
                .depth_test_enable(false)
                .depth_write_enable(false)
                .stencil_test_enable(false);
            let blend_attachments = [vk::PipelineColorBlendAttachmentState::default()
                .blend_enable(false)
                .color_write_mask(vk::ColorComponentFlags::RGBA)];
            let blend =
                vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_attachments);
            let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
            let dynamic =
                vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);
            let pipeline_info = vk::GraphicsPipelineCreateInfo::default()
                .stages(&stages)
                .vertex_input_state(&vertex_input)
                .input_assembly_state(&input_assembly)
                .viewport_state(&viewport_state)
                .rasterization_state(&rasterizer)
                .multisample_state(&multisample)
                .depth_stencil_state(&depth_stencil)
                .color_blend_state(&blend)
                .dynamic_state(&dynamic)
                .layout(layout)
                .render_pass(render_pass)
                .subpass(0);
            // SAFETY: pipeline_info and everything it borrows
            // outlive the call.
            let pipelines = unsafe {
                d.create_graphics_pipelines(vk::PipelineCache::null(), &[pipeline_info], None)
            }
            .map_err(|(_, e)| VulkanError::from(e))?;
            Ok(pipelines[0])
        })();
        match built {
            Ok(pipeline) => {
                self.state.depth_converts.push(CachedDepthConvert {
                    spec,
                    format,
                    set_layout,
                    module,
                    layout,
                    pipeline,
                    render_pass,
                });
                Ok(self.state.depth_converts.len() - 1)
            }
            Err(error) => {
                // SAFETY: creation failed partway; nothing was
                // submitted naming these handles.
                unsafe {
                    if render_pass != vk::RenderPass::null() {
                        d.destroy_render_pass(render_pass, None);
                    }
                    if layout != vk::PipelineLayout::null() {
                        d.destroy_pipeline_layout(layout, None);
                    }
                    if module != vk::ShaderModule::null() {
                        d.destroy_shader_module(module, None);
                    }
                    if set_layout != vk::DescriptorSetLayout::null() {
                        d.destroy_descriptor_set_layout(set_layout, None);
                    }
                }
                Err(error)
            }
        }
    }
}

/// The retained image a scene's depth store copies into, owned
/// until execution stages it in the pending store. Declared
/// before `SceneResources` in `execute`, so on an error path the
/// resources drop first - idling the device when a submission
/// may still name this image - and only then is it destroyed.
struct StagedDepthImage {
    device: ash::Device,
    image: Option<DepthImage>,
}

impl Drop for StagedDepthImage {
    fn drop(&mut self) {
        if let Some(image) = &self.image {
            image.destroy(&self.device);
        }
    }
}

/// Everything one scene execution creates, destroyed in reverse order
/// on drop after an idle if a submission may still be running.
struct SceneResources {
    device: ash::Device,
    colour_image: vk::Image,
    colour_memory: vk::DeviceMemory,
    colour_view: vk::ImageView,
    /// The multisampled colour attachment a multisampled pass
    /// rasterises into, resolving into `colour_image`; null at
    /// one sample, where `colour_image` is the attachment.
    msaa_image: vk::Image,
    msaa_memory: vk::DeviceMemory,
    msaa_view: vk::ImageView,
    /// The retained colour uploaded for the seed draw of a
    /// multisampled composition load; null otherwise.
    seed_image: vk::Image,
    seed_memory: vk::DeviceMemory,
    seed_view: vk::ImageView,
    depth_image: vk::Image,
    depth_memory: vk::DeviceMemory,
    depth_view: vk::ImageView,
    framebuffer: vk::Framebuffer,
    arena_buffer: vk::Buffer,
    arena_memory: vk::DeviceMemory,
    staging_buffer: vk::Buffer,
    staging_memory: vk::DeviceMemory,
    readback_buffer: vk::Buffer,
    readback_memory: vk::DeviceMemory,
    textures: Vec<(vk::Image, vk::DeviceMemory, vk::ImageView)>,
    /// Views over retained depth-stencil surfaces and the
    /// framebuffers conversions draw into, destroyed before
    /// the converted textures they name.
    convert_views: Vec<vk::ImageView>,
    convert_framebuffers: Vec<vk::Framebuffer>,
    descriptor_pool: vk::DescriptorPool,
    command_pool: vk::CommandPool,
    fence: vk::Fence,
    submitted: bool,
}

impl SceneResources {
    fn new(device: &ash::Device) -> Self {
        Self {
            device: device.clone(),
            colour_image: vk::Image::null(),
            colour_memory: vk::DeviceMemory::null(),
            colour_view: vk::ImageView::null(),
            msaa_image: vk::Image::null(),
            msaa_memory: vk::DeviceMemory::null(),
            msaa_view: vk::ImageView::null(),
            seed_image: vk::Image::null(),
            seed_memory: vk::DeviceMemory::null(),
            seed_view: vk::ImageView::null(),
            depth_image: vk::Image::null(),
            depth_memory: vk::DeviceMemory::null(),
            depth_view: vk::ImageView::null(),
            framebuffer: vk::Framebuffer::null(),
            arena_buffer: vk::Buffer::null(),
            arena_memory: vk::DeviceMemory::null(),
            staging_buffer: vk::Buffer::null(),
            staging_memory: vk::DeviceMemory::null(),
            readback_buffer: vk::Buffer::null(),
            readback_memory: vk::DeviceMemory::null(),
            textures: Vec::new(),
            convert_views: Vec::new(),
            convert_framebuffers: Vec::new(),
            descriptor_pool: vk::DescriptorPool::null(),
            command_pool: vk::CommandPool::null(),
            fence: vk::Fence::null(),
            submitted: false,
        }
    }
}

impl Drop for SceneResources {
    fn drop(&mut self) {
        if self.submitted {
            // SAFETY: the device is live; its owner outlives this struct.
            let _ = unsafe { self.device.device_wait_idle() };
        }
        // SAFETY: every non-null handle was created on this device by
        // the execution that owns this struct, and nothing submitted
        // is still running (fence waited, idled above, or never sent).
        unsafe {
            let d = &self.device;
            if self.fence != vk::Fence::null() {
                d.destroy_fence(self.fence, None);
            }
            if self.command_pool != vk::CommandPool::null() {
                d.destroy_command_pool(self.command_pool, None);
            }
            if self.descriptor_pool != vk::DescriptorPool::null() {
                d.destroy_descriptor_pool(self.descriptor_pool, None);
            }
            for framebuffer in &self.convert_framebuffers {
                d.destroy_framebuffer(*framebuffer, None);
            }
            for view in &self.convert_views {
                d.destroy_image_view(*view, None);
            }
            for (image, memory, view) in &self.textures {
                d.destroy_image_view(*view, None);
                d.destroy_image(*image, None);
                d.free_memory(*memory, None);
            }
            if self.framebuffer != vk::Framebuffer::null() {
                d.destroy_framebuffer(self.framebuffer, None);
            }
            for (buffer, memory) in [
                (self.readback_buffer, self.readback_memory),
                (self.staging_buffer, self.staging_memory),
                (self.arena_buffer, self.arena_memory),
            ] {
                if buffer != vk::Buffer::null() {
                    d.destroy_buffer(buffer, None);
                }
                if memory != vk::DeviceMemory::null() {
                    d.free_memory(memory, None);
                }
            }
            if self.depth_view != vk::ImageView::null() {
                d.destroy_image_view(self.depth_view, None);
            }
            if self.depth_image != vk::Image::null() {
                d.destroy_image(self.depth_image, None);
            }
            if self.depth_memory != vk::DeviceMemory::null() {
                d.free_memory(self.depth_memory, None);
            }
            if self.seed_view != vk::ImageView::null() {
                d.destroy_image_view(self.seed_view, None);
            }
            if self.seed_image != vk::Image::null() {
                d.destroy_image(self.seed_image, None);
            }
            if self.seed_memory != vk::DeviceMemory::null() {
                d.free_memory(self.seed_memory, None);
            }
            if self.msaa_view != vk::ImageView::null() {
                d.destroy_image_view(self.msaa_view, None);
            }
            if self.msaa_image != vk::Image::null() {
                d.destroy_image(self.msaa_image, None);
            }
            if self.msaa_memory != vk::DeviceMemory::null() {
                d.free_memory(self.msaa_memory, None);
            }
            if self.colour_view != vk::ImageView::null() {
                d.destroy_image_view(self.colour_view, None);
            }
            if self.colour_image != vk::Image::null() {
                d.destroy_image(self.colour_image, None);
            }
            if self.colour_memory != vk::DeviceMemory::null() {
                d.free_memory(self.colour_memory, None);
            }
        }
    }
}

impl GxmSceneRenderer {
    /// Create the scene's resources, record uploads and draws, submit,
    /// wait, and read the target back.
    fn execute(&mut self, device: &Device, planned: &PlannedScene) -> Result<Vec<u8>, VulkanError> {
        // A multisampled composition load clears its samples
        // and seeds them inside the pass, so it takes the clear
        // variant; only a single-sample load loads its image.
        let render_pass = self.render_pass(
            device,
            planned.depth_format,
            planned.samples,
            planned.start.loads() && planned.samples == 1,
            planned.depth_load.is_some(),
            planned.depth_store.is_some() || planned.depth_sample_store.is_some(),
        )?;
        let d = device.handle().clone();
        let mut staged = StagedDepthImage {
            device: d.clone(),
            image: None,
        };
        let mut res = SceneResources::new(&d);
        (res.colour_image, res.colour_memory, res.colour_view) = create_image(
            device,
            planned.width,
            planned.height,
            vk::Format::R8G8B8A8_UNORM,
            vk::ImageUsageFlags::COLOR_ATTACHMENT
                | vk::ImageUsageFlags::TRANSFER_SRC
                | vk::ImageUsageFlags::SAMPLED
                | if planned.start.loads() && planned.samples == 1 {
                    vk::ImageUsageFlags::TRANSFER_DST
                } else {
                    vk::ImageUsageFlags::empty()
                },
            vk::ImageAspectFlags::COLOR,
        )?;
        if planned.samples > 1 {
            (res.msaa_image, res.msaa_memory, res.msaa_view) = create_image_samples(
                device,
                planned.width,
                planned.height,
                vk::Format::R8G8B8A8_UNORM,
                vk::ImageUsageFlags::COLOR_ATTACHMENT,
                vk::ImageAspectFlags::COLOR,
                sample_flags(planned.samples),
            )?;
            if planned.start.loads() {
                (res.seed_image, res.seed_memory, res.seed_view) = create_image(
                    device,
                    planned.width,
                    planned.height,
                    vk::Format::R8G8B8A8_UNORM,
                    vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
                    vk::ImageAspectFlags::COLOR,
                )?;
            }
        }
        (res.depth_image, res.depth_memory, res.depth_view) = create_image_samples(
            device,
            planned.width,
            planned.height,
            planned.depth_format,
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
                | if planned.depth_load.is_some() {
                    vk::ImageUsageFlags::TRANSFER_DST
                } else {
                    vk::ImageUsageFlags::empty()
                }
                | if planned.depth_store.is_some() || planned.depth_sample_store.is_some() {
                    vk::ImageUsageFlags::TRANSFER_SRC
                } else {
                    vk::ImageUsageFlags::empty()
                },
            depth_aspect(planned.depth_format),
            sample_flags(planned.samples),
        )?;
        // The image this scene's depth-stencil is retained in,
        // for a hand-off store or a later sample alike. The
        // creation helper binds a view copies never use, so it
        // goes at once; the attachment usage stays because a
        // view may not be created over a transfer-only image,
        // and sampled usage rides along where the format
        // allows it, for a later conversion to read.
        if planned.depth_store.is_some() || planned.depth_sample_store.is_some() {
            let (image, memory, view) = create_image(
                device,
                planned.width,
                planned.height,
                planned.depth_format,
                vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
                    | vk::ImageUsageFlags::TRANSFER_SRC
                    | vk::ImageUsageFlags::TRANSFER_DST
                    | if planned.depth_store_sampleable {
                        vk::ImageUsageFlags::SAMPLED
                    } else {
                        vk::ImageUsageFlags::empty()
                    },
                depth_aspect(planned.depth_format),
            )?;
            // SAFETY: the view was just created and nothing names
            // it; the image outlives it in the guard.
            unsafe { d.destroy_image_view(view, None) };
            staged.image = Some(DepthImage { image, memory });
        }
        let views: Vec<vk::ImageView> = if planned.samples > 1 {
            vec![res.msaa_view, res.depth_view, res.colour_view]
        } else {
            vec![res.colour_view, res.depth_view]
        };
        let framebuffer_info = vk::FramebufferCreateInfo::default()
            .render_pass(render_pass)
            .attachments(&views)
            .width(planned.width)
            .height(planned.height)
            .layers(1);
        // SAFETY: framebuffer_info outlives the call and names live views.
        res.framebuffer = unsafe { d.create_framebuffer(&framebuffer_info, None) }?;

        let arena_size = (planned.arena.len() as u64).max(16);
        (res.arena_buffer, res.arena_memory) = host_buffer(
            device,
            arena_size,
            vk::BufferUsageFlags::VERTEX_BUFFER
                | vk::BufferUsageFlags::INDEX_BUFFER
                | vk::BufferUsageFlags::UNIFORM_BUFFER,
        )?;
        if !planned.arena.is_empty() {
            write_host(device, res.arena_memory, &planned.arena)?;
        }
        // Texture staging first, then the composition seed: the
        // record step copies it from this offset into the colour
        // target before the load pass begins.
        let seed_offset = planned.staging.len() as u64;
        let seed_bytes: &[u8] = match &planned.start {
            ColourStart::Load(pixels) => pixels,
            ColourStart::Clear(_) => &[],
        };
        let staging_size = (seed_offset + seed_bytes.len() as u64).max(16);
        (res.staging_buffer, res.staging_memory) =
            host_buffer(device, staging_size, vk::BufferUsageFlags::TRANSFER_SRC)?;
        if !planned.staging.is_empty() {
            write_host(device, res.staging_memory, &planned.staging)?;
        }
        if !seed_bytes.is_empty() {
            // SAFETY: the staging memory is host-visible and
            // coherent, sized for both writes, and nothing submitted
            // reads it yet.
            unsafe {
                let mapped = d.map_memory(
                    res.staging_memory,
                    seed_offset,
                    seed_bytes.len() as u64,
                    vk::MemoryMapFlags::empty(),
                )?;
                std::ptr::copy_nonoverlapping(
                    seed_bytes.as_ptr(),
                    mapped.cast::<u8>(),
                    seed_bytes.len(),
                );
                d.unmap_memory(res.staging_memory);
            }
        }
        let readback_size = planned.width as u64 * planned.height as u64 * 4;
        (res.readback_buffer, res.readback_memory) =
            host_buffer(device, readback_size, vk::BufferUsageFlags::TRANSFER_DST)?;

        for texture in &planned.textures {
            // A converted depth image is a colour attachment
            // first and a sampled image after; an uploaded one
            // is a transfer destination first.
            let usage = if texture.depth_sample.is_some() {
                vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::COLOR_ATTACHMENT
            } else {
                vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST
            };
            res.textures.push(create_image_layers(
                device,
                texture.width,
                texture.height,
                texture.levels,
                texture.layers,
                texture.cube,
                texture.format,
                usage,
                vk::ImageAspectFlags::COLOR,
            )?);
        }

        // The composition seed of a multisampled load: its
        // pipeline from the cache and one sampled-image set.
        let seed_pipeline = if planned.samples > 1 && planned.start.loads() {
            Some(self.seed_pipeline(device, planned.samples, planned.depth_format, render_pass)?)
        } else {
            None
        };
        // Descriptor pool sized from the plan, then one set of four
        // per draw, one per depth conversion and the seed's.
        let uniform_count: u32 = planned
            .draws
            .iter()
            .map(|draw| draw.uniforms.len() as u32)
            .sum();
        let image_count: u32 = planned
            .draws
            .iter()
            .map(|draw| draw.textures.len() as u32)
            .sum();
        let convert_count = planned
            .textures
            .iter()
            .filter(|texture| texture.depth_sample.is_some())
            .count() as u32;
        let convert_images: u32 = planned
            .textures
            .iter()
            .filter_map(|texture| texture.depth_sample.as_ref())
            .map(|sample| sample.spec.needs_depth() as u32 + sample.spec.needs_stencil() as u32)
            .sum();
        let mut pool_sizes = Vec::new();
        if uniform_count > 0 {
            pool_sizes.push(
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::UNIFORM_BUFFER)
                    .descriptor_count(uniform_count),
            );
        }
        let seed_images = seed_pipeline.is_some() as u32;
        if image_count + convert_images + seed_images > 0 {
            pool_sizes.push(
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::SAMPLED_IMAGE)
                    .descriptor_count(image_count + convert_images + seed_images),
            );
        }
        if image_count > 0 {
            pool_sizes.push(
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::SAMPLER)
                    .descriptor_count(image_count),
            );
        }
        let pool_info = vk::DescriptorPoolCreateInfo::default()
            .pool_sizes(&pool_sizes)
            .max_sets((planned.draws.len() as u32 * 4 + convert_count + seed_images).max(1));
        // SAFETY: pool_info and its sizes outlive the call.
        res.descriptor_pool = unsafe { d.create_descriptor_pool(&pool_info, None) }?;
        let mut draw_sets: Vec<[vk::DescriptorSet; 4]> = Vec::with_capacity(planned.draws.len());
        for draw in &planned.draws {
            let layouts = self.state.pipelines[draw.pipeline].layouts;
            let set_info = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(res.descriptor_pool)
                .set_layouts(&layouts);
            // SAFETY: set_info outlives the call; the pool was sized
            // for exactly these sets and descriptors.
            let sets = unsafe { d.allocate_descriptor_sets(&set_info) }?;
            let sets = [sets[0], sets[1], sets[2], sets[3]];
            let buffer_infos: Vec<vk::DescriptorBufferInfo> = draw
                .uniforms
                .iter()
                .map(|(_, _, offset, range)| {
                    vk::DescriptorBufferInfo::default()
                        .buffer(res.arena_buffer)
                        .offset(*offset)
                        .range(*range)
                })
                .collect();
            let mut writes: Vec<vk::WriteDescriptorSet> = draw
                .uniforms
                .iter()
                .zip(&buffer_infos)
                .map(|((set, binding, _, _), info)| {
                    vk::WriteDescriptorSet::default()
                        .dst_set(sets[*set as usize])
                        .dst_binding(*binding)
                        .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                        .buffer_info(std::slice::from_ref(info))
                })
                .collect();
            let image_infos: Vec<vk::DescriptorImageInfo> = draw
                .textures
                .iter()
                .map(|(_, texture, sampler)| {
                    vk::DescriptorImageInfo::default()
                        .sampler(*sampler)
                        .image_view(res.textures[*texture].2)
                        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                })
                .collect();
            for ((binding, _, _), info) in draw.textures.iter().zip(&image_infos) {
                writes.push(
                    vk::WriteDescriptorSet::default()
                        .dst_set(sets[2])
                        .dst_binding(*binding)
                        .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                        .image_info(std::slice::from_ref(info)),
                );
                writes.push(
                    vk::WriteDescriptorSet::default()
                        .dst_set(sets[2])
                        .dst_binding(binding + 1)
                        .descriptor_type(vk::DescriptorType::SAMPLER)
                        .image_info(std::slice::from_ref(info)),
                );
            }
            // SAFETY: writes and the infos they borrow outlive the
            // call, and the sets are not in use yet.
            unsafe { d.update_descriptor_sets(&writes, &[]) };
            draw_sets.push(sets);
        }
        // One conversion set, source views and framebuffer per
        // converted texture, aligned with `planned.textures`.
        let mut convert_sets: Vec<Option<(vk::DescriptorSet, vk::Framebuffer)>> =
            Vec::with_capacity(planned.textures.len());
        for (index, texture) in planned.textures.iter().enumerate() {
            let Some(sample) = &texture.depth_sample else {
                convert_sets.push(None);
                continue;
            };
            let convert = &self.state.depth_converts[sample.convert];
            let layouts = [convert.set_layout];
            let set_info = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(res.descriptor_pool)
                .set_layouts(&layouts);
            // SAFETY: set_info outlives the call; the pool was
            // sized for exactly these sets and descriptors.
            let set = unsafe { d.allocate_descriptor_sets(&set_info) }?[0];
            let mut infos = Vec::with_capacity(2);
            let mut writes = Vec::with_capacity(2);
            for (binding, aspect, wanted) in [
                (0, vk::ImageAspectFlags::DEPTH, sample.spec.needs_depth()),
                (
                    1,
                    vk::ImageAspectFlags::STENCIL,
                    sample.spec.needs_stencil(),
                ),
            ] {
                if !wanted {
                    continue;
                }
                let view_info = vk::ImageViewCreateInfo::default()
                    .image(sample.source)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(sample.source_format)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: aspect,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    });
                // SAFETY: view_info outlives the call and names
                // the retained surface, which outlives the
                // submission through the depth stores.
                let view = unsafe { d.create_image_view(&view_info, None) }?;
                res.convert_views.push(view);
                infos.push(
                    vk::DescriptorImageInfo::default()
                        .image_view(view)
                        .image_layout(vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL),
                );
                writes.push((binding, infos.len() - 1));
            }
            let writes: Vec<vk::WriteDescriptorSet> = writes
                .iter()
                .map(|(binding, info)| {
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(*binding)
                        .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                        .image_info(std::slice::from_ref(&infos[*info]))
                })
                .collect();
            // SAFETY: writes and the infos they borrow outlive
            // the call, and the set is not in use yet.
            unsafe { d.update_descriptor_sets(&writes, &[]) };
            let attachments = [res.textures[index].2];
            let framebuffer_info = vk::FramebufferCreateInfo::default()
                .render_pass(convert.render_pass)
                .attachments(&attachments)
                .width(texture.width)
                .height(texture.height)
                .layers(1);
            // SAFETY: framebuffer_info outlives the call and
            // names the converted texture's live view.
            let framebuffer = unsafe { d.create_framebuffer(&framebuffer_info, None) }?;
            res.convert_framebuffers.push(framebuffer);
            convert_sets.push(Some((set, framebuffer)));
        }

        let seed_set = match seed_pipeline {
            Some(index) => {
                let layouts = [self.state.seed_pipelines[index].set_layout];
                let set_info = vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(res.descriptor_pool)
                    .set_layouts(&layouts);
                // SAFETY: set_info outlives the call; the pool was
                // sized for exactly these sets and descriptors.
                let set = unsafe { d.allocate_descriptor_sets(&set_info) }?[0];
                let info = vk::DescriptorImageInfo::default()
                    .image_view(res.seed_view)
                    .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
                let write = vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .image_info(std::slice::from_ref(&info));
                // SAFETY: write and the info it borrows outlive
                // the call, and the set is not in use yet.
                unsafe { d.update_descriptor_sets(&[write], &[]) };
                Some((index, set))
            }
            None => None,
        };

        let family = device
            .candidate()
            .graphics_family
            .expect("selection only picks a graphics family");
        let pool_info = vk::CommandPoolCreateInfo::default().queue_family_index(family);
        // SAFETY: pool_info outlives the call.
        res.command_pool = unsafe { d.create_command_pool(&pool_info, None) }?;
        let command_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(res.command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: command_info outlives the call.
        let command = unsafe { d.allocate_command_buffers(&command_info) }?[0];
        let begin_info = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: the command buffer was just allocated.
        unsafe { d.begin_command_buffer(command, &begin_info) }?;
        let store_image = staged.image.as_ref().map(|image| image.image);
        self.record(
            device,
            planned,
            &res,
            render_pass,
            command,
            &draw_sets,
            &convert_sets,
            seed_offset,
            store_image,
            seed_set,
        );
        // SAFETY: recording continues on the live command buffer.
        unsafe { d.end_command_buffer(command) }?;

        let fence_info = vk::FenceCreateInfo::default();
        // SAFETY: fence_info outlives the call.
        res.fence = unsafe { d.create_fence(&fence_info, None) }?;
        let commands = [command];
        let submit = vk::SubmitInfo::default().command_buffers(&commands);
        {
            let _queue = device.lock_queue();
            res.submitted = true;
            // SAFETY: submit outlives the call; the queue lock is held
            // and everything recorded outlives the fence wait.
            unsafe { d.queue_submit(device.graphics_queue(), &[submit], res.fence) }?;
            // SAFETY: the fence was just submitted on this device.
            unsafe { d.wait_for_fences(&[res.fence], true, u64::MAX) }?;
            res.submitted = false;
        }
        // The fence proves both depth copies finished: the store
        // stages for the rest of the chain, retiring the older
        // depth and colour surfaces it supersedes (destroyed now
        // that nothing submitted names them), a surface kept
        // only for a later sample stages in the sampled store
        // without retiring the hand-off surfaces it never
        // overwrote in guest memory, the load marks its surface
        // used, and the colour write retires the depth surfaces
        // it overwrote, sparing this pass's own staged store. A
        // later refusal still discards the staged stores
        // uncommitted and invalidates the named surfaces whole.
        let destroy_device = d.clone();
        let mut destroy = |old: DepthImage| old.destroy(&destroy_device);
        if let (Some(key), Some(image)) = (planned.depth_store, staged.image.take()) {
            stage_depth(
                &mut self.state.pending_depth,
                &mut self.state.depth,
                &mut self.state.sampled_depth,
                &mut self.state.retained,
                key,
                planned.stencil_addr,
                image,
                depth_bytes(planned.width, planned.height),
                &mut destroy,
            );
        } else if let (Some(key), Some(image)) = (planned.depth_sample_store, staged.image.take()) {
            self.state.sampled_depth.stage(
                key,
                planned.stencil_addr,
                image,
                depth_bytes(planned.width, planned.height),
                &mut destroy,
            );
        }
        if let Some((key, _)) = planned.depth_load {
            self.state.pending_depth.touch(&key);
            self.state.depth.touch(&key);
        }
        if planned.writes_colour {
            colour_written(
                &mut self.state.pending_depth,
                &mut self.state.depth,
                &mut self.state.sampled_depth,
                &mut self.state.retained,
                planned.colour_addr,
                planned.colour_range,
                planned.depth_store,
                planned.depth_sample_store,
                &mut destroy,
            );
        }
        // SAFETY: readback memory is host-visible and coherent, and the
        // fence proves the copy finished.
        let pixels = unsafe {
            let mapped = d.map_memory(
                res.readback_memory,
                0,
                readback_size,
                vk::MemoryMapFlags::empty(),
            )?;
            let pixels =
                std::slice::from_raw_parts(mapped.cast::<u8>(), readback_size as usize).to_vec();
            d.unmap_memory(res.readback_memory);
            pixels
        };
        Ok(pixels)
    }

    fn record(
        &self,
        device: &Device,
        planned: &PlannedScene,
        res: &SceneResources,
        render_pass: vk::RenderPass,
        command: vk::CommandBuffer,
        draw_sets: &[[vk::DescriptorSet; 4]],
        convert_sets: &[Option<(vk::DescriptorSet, vk::Framebuffer)>],
        seed_offset: u64,
        store_image: Option<vk::Image>,
        seed_set: Option<(usize, vk::DescriptorSet)>,
    ) {
        let d = device.handle();
        // SAFETY: recording on the live command buffer; every resource
        // named outlives the submission through `res`, the pipeline
        // cache, the sampler cache, the conversion cache and the
        // depth stores - the load and conversion sources rest in
        // transfer-source layout, their last write made visible
        // by the store barrier and the fence every scene waits,
        // and the store image is held by the caller's guard
        // until it stages.
        unsafe {
            // One depth-stencil layout transition, both aspects
            // of the named format.
            let depth_barrier = |src_stage,
                                 dst_stage,
                                 src_access,
                                 dst_access,
                                 old_layout,
                                 new_layout,
                                 image,
                                 aspect| {
                d.cmd_pipeline_barrier(
                    command,
                    src_stage,
                    dst_stage,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[vk::ImageMemoryBarrier::default()
                        .src_access_mask(src_access)
                        .dst_access_mask(dst_access)
                        .old_layout(old_layout)
                        .new_layout(new_layout)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(image)
                        .subresource_range(vk::ImageSubresourceRange {
                            aspect_mask: aspect,
                            base_mip_level: 0,
                            level_count: 1,
                            base_array_layer: 0,
                            layer_count: 1,
                        })],
                );
            };
            // Depth conversions first: the retained surface is
            // read in read-only layout and restored to its
            // resting transfer-source layout, so a depth load
            // later in this command buffer and every later
            // scene find it where they expect. The converted
            // image is made shader-readable for the pass.
            for ((texture, (image, _, _)), convert_set) in
                planned.textures.iter().zip(&res.textures).zip(convert_sets)
            {
                let (Some(sample), Some((set, framebuffer))) = (&texture.depth_sample, convert_set)
                else {
                    continue;
                };
                let convert = &self.state.depth_converts[sample.convert];
                depth_barrier(
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::SHADER_READ,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                    sample.source,
                    depth_aspect(sample.source_format),
                );
                let colour_range = vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                };
                d.cmd_pipeline_barrier(
                    command,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[vk::ImageMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::empty())
                        .dst_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
                        .old_layout(vk::ImageLayout::UNDEFINED)
                        .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(*image)
                        .subresource_range(colour_range)],
                );
                let clears = [vk::ClearValue {
                    color: vk::ClearColorValue { float32: [0.0; 4] },
                }];
                let pass_begin = vk::RenderPassBeginInfo::default()
                    .render_pass(convert.render_pass)
                    .framebuffer(*framebuffer)
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D {
                            width: texture.width,
                            height: texture.height,
                        },
                    })
                    .clear_values(&clears);
                d.cmd_begin_render_pass(command, &pass_begin, vk::SubpassContents::INLINE);
                d.cmd_bind_pipeline(command, vk::PipelineBindPoint::GRAPHICS, convert.pipeline);
                d.cmd_bind_descriptor_sets(
                    command,
                    vk::PipelineBindPoint::GRAPHICS,
                    convert.layout,
                    0,
                    &[*set],
                    &[],
                );
                d.cmd_set_viewport(
                    command,
                    0,
                    &[vk::Viewport {
                        x: 0.0,
                        y: 0.0,
                        width: texture.width as f32,
                        height: texture.height as f32,
                        min_depth: 0.0,
                        max_depth: 1.0,
                    }],
                );
                d.cmd_set_scissor(
                    command,
                    0,
                    &[vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D {
                            width: texture.width,
                            height: texture.height,
                        },
                    }],
                );
                d.cmd_draw(command, 3, 1, 0, 0);
                d.cmd_end_render_pass(command);
                d.cmd_pipeline_barrier(
                    command,
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[vk::ImageMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
                        .dst_access_mask(vk::AccessFlags::SHADER_READ)
                        .old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                        .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(*image)
                        .subresource_range(colour_range)],
                );
                depth_barrier(
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::SHADER_READ,
                    vk::AccessFlags::TRANSFER_READ,
                    vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    sample.source,
                    depth_aspect(sample.source_format),
                );
            }
            // Texture uploads: host staging to transfer, copy every
            // level of every layer, then make them shader-readable.
            for (texture, (image, _, _)) in planned.textures.iter().zip(&res.textures) {
                if texture.depth_sample.is_some() {
                    continue;
                }
                let range = vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: texture.levels,
                    base_array_layer: 0,
                    layer_count: texture.layers,
                };
                d.cmd_pipeline_barrier(
                    command,
                    vk::PipelineStageFlags::HOST,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[vk::ImageMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::HOST_WRITE)
                        .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                        .old_layout(vk::ImageLayout::UNDEFINED)
                        .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(*image)
                        .subresource_range(range)],
                );
                let copies: Vec<vk::BufferImageCopy> = texture
                    .copies
                    .iter()
                    .map(|copy| {
                        vk::BufferImageCopy::default()
                            .buffer_offset(copy.offset)
                            .image_subresource(vk::ImageSubresourceLayers {
                                aspect_mask: vk::ImageAspectFlags::COLOR,
                                mip_level: copy.level,
                                base_array_layer: copy.layer,
                                layer_count: 1,
                            })
                            .image_extent(vk::Extent3D {
                                width: copy.width,
                                height: copy.height,
                                depth: 1,
                            })
                    })
                    .collect();
                d.cmd_copy_buffer_to_image(
                    command,
                    res.staging_buffer,
                    *image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &copies,
                );
                d.cmd_pipeline_barrier(
                    command,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[vk::ImageMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                        .dst_access_mask(vk::AccessFlags::SHADER_READ)
                        .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                        .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(*image)
                        .subresource_range(range)],
                );
            }

            // Composition seed: the target's earlier image, copied
            // in whole before the pass. At one sample it lands in
            // the colour attachment the load pass reads; under
            // multisampling it lands in the seed texture the seed
            // draw writes into every sample inside the pass.
            if planned.start.loads() {
                let multisampled = planned.samples > 1;
                let image = if multisampled {
                    res.seed_image
                } else {
                    res.colour_image
                };
                let range = vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                };
                d.cmd_pipeline_barrier(
                    command,
                    vk::PipelineStageFlags::HOST,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[vk::ImageMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::HOST_WRITE)
                        .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                        .old_layout(vk::ImageLayout::UNDEFINED)
                        .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(image)
                        .subresource_range(range)],
                );
                d.cmd_copy_buffer_to_image(
                    command,
                    res.staging_buffer,
                    image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &[vk::BufferImageCopy::default()
                        .buffer_offset(seed_offset)
                        .image_subresource(vk::ImageSubresourceLayers {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            mip_level: 0,
                            base_array_layer: 0,
                            layer_count: 1,
                        })
                        .image_extent(vk::Extent3D {
                            width: planned.width,
                            height: planned.height,
                            depth: 1,
                        })],
                );
                d.cmd_pipeline_barrier(
                    command,
                    vk::PipelineStageFlags::TRANSFER,
                    if multisampled {
                        vk::PipelineStageFlags::FRAGMENT_SHADER
                    } else {
                        vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                    },
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[vk::ImageMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                        .dst_access_mask(if multisampled {
                            vk::AccessFlags::SHADER_READ
                        } else {
                            vk::AccessFlags::COLOR_ATTACHMENT_READ
                                | vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                        })
                        .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                        .new_layout(if multisampled {
                            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
                        } else {
                            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
                        })
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(image)
                        .subresource_range(range)],
                );
            }

            // Depth load: the retained surface copied into the
            // attachment whole, then handed to the pass in
            // attachment layout for its LOAD operations. The
            // retained image itself stays in transfer-source
            // layout for the next load.
            if let Some((_, source)) = planned.depth_load {
                // The retained image rests in transfer-source
                // layout; this states the store copy's write
                // against the load copy's read across submissions.
                depth_barrier(
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::TRANSFER_READ,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    source,
                    depth_aspect(planned.depth_format),
                );
                depth_barrier(
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::empty(),
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    res.depth_image,
                    depth_aspect(planned.depth_format),
                );
                d.cmd_copy_image(
                    command,
                    source,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    res.depth_image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &depth_copy_regions(planned.depth_format, planned.width, planned.height),
                );
                depth_barrier(
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                        | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                        | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                    res.depth_image,
                    depth_aspect(planned.depth_format),
                );
            }

            let clears = [
                vk::ClearValue {
                    color: vk::ClearColorValue {
                        // Ignored under LOAD; named only for CLEAR.
                        float32: match planned.start {
                            ColourStart::Clear(clear) => clear,
                            ColourStart::Load(_) => [0.0; 4],
                        },
                    },
                },
                vk::ClearValue {
                    depth_stencil: vk::ClearDepthStencilValue {
                        depth: planned.depth_clear,
                        stencil: planned.stencil_clear as u32,
                    },
                },
            ];
            let pass_begin = vk::RenderPassBeginInfo::default()
                .render_pass(render_pass)
                .framebuffer(res.framebuffer)
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent: vk::Extent2D {
                        width: planned.width,
                        height: planned.height,
                    },
                })
                .clear_values(&clears);
            d.cmd_begin_render_pass(command, &pass_begin, vk::SubpassContents::INLINE);
            // The multisampled composition seed: every sample
            // starts from the retained texel, so the guest draws
            // compose onto it and the resolve returns uncovered
            // texels exactly as retained.
            if let Some((index, set)) = seed_set {
                let seed = &self.state.seed_pipelines[index];
                d.cmd_bind_pipeline(command, vk::PipelineBindPoint::GRAPHICS, seed.pipeline);
                d.cmd_bind_descriptor_sets(
                    command,
                    vk::PipelineBindPoint::GRAPHICS,
                    seed.layout,
                    0,
                    &[set],
                    &[],
                );
                d.cmd_set_viewport(
                    command,
                    0,
                    &[vk::Viewport {
                        x: 0.0,
                        y: 0.0,
                        width: planned.width as f32,
                        height: planned.height as f32,
                        min_depth: 0.0,
                        max_depth: 1.0,
                    }],
                );
                d.cmd_set_scissor(
                    command,
                    0,
                    &[vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D {
                            width: planned.width,
                            height: planned.height,
                        },
                    }],
                );
                d.cmd_draw(command, 3, 1, 0, 0);
            }
            for (draw, sets) in planned.draws.iter().zip(draw_sets) {
                let cached = &self.state.pipelines[draw.pipeline];
                d.cmd_bind_pipeline(command, vk::PipelineBindPoint::GRAPHICS, cached.pipeline);
                d.cmd_bind_descriptor_sets(
                    command,
                    vk::PipelineBindPoint::GRAPHICS,
                    cached.layout,
                    0,
                    sets,
                    &[],
                );
                d.cmd_set_viewport(command, 0, &[draw.viewport]);
                d.cmd_set_scissor(command, 0, &[draw.scissor]);
                d.cmd_set_stencil_reference(
                    command,
                    vk::StencilFaceFlags::FRONT,
                    draw.stencil_refs.0,
                );
                d.cmd_set_stencil_reference(
                    command,
                    vk::StencilFaceFlags::BACK,
                    draw.stencil_refs.1,
                );
                d.cmd_bind_vertex_buffers(command, 0, &[res.arena_buffer], &[draw.vertex_offset]);
                d.cmd_bind_index_buffer(
                    command,
                    res.arena_buffer,
                    draw.index_offset,
                    draw.index_type,
                );
                d.cmd_draw_indexed(command, draw.index_count, 1, 0, 0, 0);
            }
            d.cmd_end_render_pass(command);

            // Colour attachment to transfer source for the readback.
            d.cmd_pipeline_barrier(
                command,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[vk::ImageMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
                    .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
                    .old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(res.colour_image)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    })],
            );
            d.cmd_copy_image_to_buffer(
                command,
                res.colour_image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                res.readback_buffer,
                &[vk::BufferImageCopy::default()
                    .image_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
                    .image_extent(vk::Extent3D {
                        width: planned.width,
                        height: planned.height,
                        depth: 1,
                    })],
            );

            // Depth store: the attachment copied whole into the
            // retained image, which then rests in transfer-source
            // layout for a later load. The first barrier carries
            // the fragment tests' writes to the transfer read;
            // the pass's exit dependency states the same edge for
            // the attachment as a whole.
            if let Some(retained) = store_image {
                depth_barrier(
                    vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                        | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                        | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
                    vk::AccessFlags::TRANSFER_READ,
                    vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    res.depth_image,
                    depth_aspect(planned.depth_format),
                );
                depth_barrier(
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::empty(),
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    retained,
                    depth_aspect(planned.depth_format),
                );
                d.cmd_copy_image(
                    command,
                    res.depth_image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    retained,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &depth_copy_regions(planned.depth_format, planned.width, planned.height),
                );
                depth_barrier(
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::TRANSFER_READ,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    retained,
                    depth_aspect(planned.depth_format),
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vitars_platform::gpu::{
        DrawSpace, GxmMaterial, GxpAttr, GxpTex, RegionClip, RttTarget, Texels,
    };
    use vitars_shader::gxpwrite::{
        self, ContainerSpec, InterpolantSpec, ParamSpec, ProgramSpec, VertexOutputs,
    };
    use vitars_shader::ir::Bank;
    use vitars_shader::usse::asm::{self, Dest, Src};

    #[test]
    fn cube_and_float_texture_shapes_are_exact() {
        let limits = vk::PhysicalDeviceLimits {
            max_image_dimension2_d: 4096,
            max_image_dimension_cube: 4096,
            max_image_array_layers: 256,
            ..Default::default()
        };
        let mut tex = textured_draw(2, 0.0, 1.0)
            .gxp
            .expect("gxp")
            .textures[0]
            .tex
            .clone();
        // A cube: six square RGBA8 faces stacked in the source,
        // one level whatever chain the guest declared.
        tex.width = 4;
        tex.height = 4;
        tex.faces = 6;
        tex.levels = 3;
        tex.rgba = Texels::ready(vec![0; 4 * 4 * 4 * 6]);
        let shape = texture_shape(&tex, true, &limits).expect("cube shape");
        assert_eq!(shape.format, vk::Format::R8G8B8A8_UNORM);
        assert_eq!((shape.layers, shape.cube, shape.levels), (6, true, 1));
        assert_eq!(shape.expected_bytes, 4 * 4 * 4 * 6);
        // The same texture on a 2D sampler, a non-square cube
        // and another face count all refuse: the view dimension
        // must match the shader. A flat square texture on a
        // cube sampler replicates into six faces, as on the
        // wgpu path: the source carries one face, the image six.
        assert!(texture_shape(&tex, false, &limits).is_none());
        let mut flat = tex.clone();
        flat.faces = 1;
        flat.rgba = Texels::ready(vec![0; 4 * 4 * 4]);
        let shape = texture_shape(&flat, true, &limits).expect("flat cube shape");
        assert_eq!((shape.layers, shape.faces, shape.cube), (6, 1, true));
        assert_eq!(shape.expected_bytes, 4 * 4 * 4);
        let mut oblong = tex.clone();
        oblong.height = 2;
        assert!(texture_shape(&oblong, true, &limits).is_none());
        let mut three = tex.clone();
        three.faces = 3;
        assert!(texture_shape(&three, true, &limits).is_none());
        // The float seams upload at eight bytes a texel, one
        // level, in their exact Vulkan formats.
        for (seam, format) in [
            (TexelSeam::Rgba16Float, vk::Format::R16G16B16A16_SFLOAT),
            (TexelSeam::Rg32Float, vk::Format::R32G32_SFLOAT),
        ] {
            let mut float = flat.clone();
            float.width = 2;
            float.height = 1;
            float.levels = 1;
            float.texel = seam;
            float.rgba = Texels::ready(vec![0; 2 * 8]);
            let shape = texture_shape(&float, false, &limits).expect("float shape");
            assert_eq!(shape.format, format);
            assert_eq!((shape.layers, shape.cube, shape.levels), (1, false, 1));
            assert_eq!(shape.bytes_per_texel, 8);
            assert_eq!(shape.expected_bytes, 16);
        }
        // Gamma still selects the sRGB spelling for RGBA8 alone.
        let mut gamma = flat.clone();
        gamma.gamma = true;
        assert_eq!(
            texture_shape(&gamma, false, &limits).expect("gamma").format,
            vk::Format::R8G8B8A8_SRGB
        );
        // Linear filtering is required only where it can happen:
        // a mip-linear sampler clamped to one level filters
        // nothing between levels.
        let mut mip_linear = flat.clone();
        mip_linear.mip_filter = 1;
        assert!(!texture_filter_linear(&mip_linear, 1));
        assert!(texture_filter_linear(&mip_linear, 2));
        mip_linear.mag_filter_linear = true;
        assert!(texture_filter_linear(&mip_linear, 1));
        // Format features: sampled and transfer-destination
        // always, linear filtering only when asked.
        let plain = vk::FormatFeatureFlags::SAMPLED_IMAGE
            | vk::FormatFeatureFlags::TRANSFER_DST;
        assert!(texture_format_usable(plain, false));
        assert!(!texture_format_usable(plain, true));
        assert!(texture_format_usable(
            plain | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR,
            true
        ));
        assert!(!texture_format_usable(
            vk::FormatFeatureFlags::SAMPLED_IMAGE,
            false
        ));
        // Image properties must carry the whole shape: a cube
        // past the format's layer cap refuses at planning.
        let properties = vk::ImageFormatProperties {
            max_extent: vk::Extent3D {
                width: 4096,
                height: 4096,
                depth: 1,
            },
            max_mip_levels: 1,
            max_array_layers: 6,
            ..Default::default()
        };
        assert!(texture_format_fits(&properties, &tex, &shape));
        let capped = vk::ImageFormatProperties {
            max_array_layers: 1,
            ..properties
        };
        assert!(!texture_format_fits(&capped, &tex, &shape));
    }

    /// The real loader, where the host has one: a cube map
    /// samples the face its direction names, and the float
    /// seams sample their exact texels. Hosts without Vulkan
    /// skip; a device that cannot sample a float format
    /// skips that seam alone.
    #[test]
    fn the_host_draws_cube_and_float_textures() {
        let device = match Device::open() {
            Ok(device) => device,
            Err(VulkanError::LoaderUnavailable(why)) => {
                eprintln!("no usable Vulkan on this host - skipping: {why}");
                return;
            }
            Err(VulkanError::NoGraphicsDevice) => {
                eprintln!("Vulkan present but no graphics device - skipping");
                return;
            }
            Err(other) => panic!("Vulkan device open failed: {other}"),
        };
        let mut renderer = GxmSceneRenderer::new(&device);
        let clear = [0.0, 0.0, 0.0, 1.0];
        for (direction, face) in [
            ([1.0, 0.0, 0.0], [255, 0, 0, 255]),
            ([-1.0, 0.0, 0.0], [0, 255, 0, 255]),
            ([0.0, 0.0, -1.0], [255, 0, 255, 255]),
        ] {
            let pixels = drawn(
                renderer
                    .draw_scene(&device, &scene(vec![cube_draw(direction)]), clear)
                    .expect("cube scene"),
            );
            assert!(
                pixels.chunks_exact(4).all(|t| t == face),
                "direction {direction:?} sampled another face"
            );
        }
        // A flat texture on the cube sampler refuses whole.
        let mut flat = cube_draw([1.0, 0.0, 0.0]);
        Arc::make_mut(&mut flat.gxp.as_mut().expect("gxp").textures)[0]
            .tex
            .faces = 1;
        assert_eq!(
            renderer
                .draw_scene(&device, &scene(vec![flat]), clear)
                .expect("flat on cube"),
            GxmSceneOutcome::Ineligible(IneligibleReason::Texture)
        );
        // Both float seams: left texel red, right green, at
        // eight bytes a texel.
        let half = |value: u16| value.to_le_bytes();
        let seams: [(TexelSeam, Vec<u8>); 2] = [
            (
                TexelSeam::Rgba16Float,
                [
                    half(0x3c00),
                    half(0),
                    half(0),
                    half(0x3c00),
                    half(0),
                    half(0x3c00),
                    half(0),
                    half(0x3c00),
                ]
                .concat(),
            ),
            (
                TexelSeam::Rg32Float,
                [1.0f32, 0.0, 0.0, 1.0]
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect(),
            ),
        ];
        for (seam, bytes) in seams {
            let mut draw = textured_draw(2, 0.25, 0.75);
            let tex = &mut Arc::make_mut(&mut draw.gxp.as_mut().expect("gxp").textures)[0].tex;
            tex.texel = seam;
            tex.row_bytes = 16;
            tex.rgba = Texels::ready(bytes);
            match renderer.draw_scene(&device, &scene(vec![draw]), clear) {
                Ok(GxmSceneOutcome::Drawn(pixels)) => {
                    assert_eq!(texel(&pixels, 0, 0), [255, 0, 0, 255], "{seam:?}");
                    assert_eq!(texel(&pixels, 7, 0), [0, 255, 0, 255], "{seam:?}");
                }
                Ok(GxmSceneOutcome::Ineligible(IneligibleReason::Texture)) => {
                    eprintln!("device cannot sample {seam:?} - skipping that seam");
                }
                other => panic!("float scene failed: {other:?}"),
            }
        }
    }

    #[test]
    fn eligibility_predicates_are_exact() {
        assert!(target_format_eligible(0));
        assert!(target_format_eligible(0x0030_0000));
        assert!(!target_format_eligible(0x0006_0000));
        assert!(!target_format_eligible(0x1000_0000));
        assert_eq!(effective_lod_min(15, 1), 0);
        assert_eq!(effective_lod_min(2, 4), 2);
        assert_eq!(effective_lod_min(15, 4), 3);
    }

    /// A guest multisampled target rasterises at its exact
    /// count and resolves: a diagonal edge blends where the
    /// single-sample pass steps, a composition pass seeds its
    /// samples from the retained image so uncovered texels keep
    /// it, and the shapes this path cannot carry exact -
    /// raw-sample storage, an unknown mode, a depth hand-off -
    /// refuse by name. Hosts without Vulkan, or without the
    /// count, skip the drawing half.
    #[test]
    fn multisampled_targets_resolve_and_seed_on_vulkan() {
        assert_eq!(target_sample_count(0, false, false), Some(1));
        assert_eq!(target_sample_count(0, true, false), Some(1));
        assert_eq!(target_sample_count(1, true, false), Some(2));
        assert_eq!(target_sample_count(2, true, false), Some(4));
        assert_eq!(target_sample_count(1, false, false), None);
        assert_eq!(target_sample_count(2, false, false), None);
        assert_eq!(target_sample_count(3, true, false), None);
        assert_eq!(target_sample_count(2, false, true), Some(1));
        // The retained image is the resolved one either way, so
        // its identity does not split on the sample state.
        let plain = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
        let mut sampled = plain.clone();
        {
            let target = sampled.target.as_mut().expect("target");
            target.multisample = 2;
            target.msaa_downscale = true;
        }
        assert_eq!(
            retained_key(plain.target.as_ref().expect("target")),
            retained_key(sampled.target.as_ref().expect("target"))
        );
        assert_eq!(chain_shape(&[plain, sampled]), Ok(()));

        let device = match Device::open() {
            Ok(device) => device,
            Err(VulkanError::LoaderUnavailable(why)) => {
                eprintln!("no usable Vulkan on this host - skipping: {why}");
                return;
            }
            Err(VulkanError::NoGraphicsDevice) => {
                eprintln!("Vulkan present but no graphics device - skipping");
                return;
            }
            Err(other) => panic!("Vulkan device open failed: {other}"),
        };
        let mut renderer = GxmSceneRenderer::new(&device);
        let clear = [0.0, 0.0, 0.0, 1.0];
        // The shapes with no exact spelling refuse whole.
        let mut raw = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
        raw.target.as_mut().expect("target").multisample = 2;
        assert_eq!(
            renderer.draw_scene(&device, &raw, clear).expect("raw scene"),
            GxmSceneOutcome::Ineligible(IneligibleReason::TargetMsaa)
        );
        let mut unknown = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
        {
            let target = unknown.target.as_mut().expect("target");
            target.multisample = 3;
            target.msaa_downscale = true;
        }
        assert_eq!(
            renderer
                .draw_scene(&device, &unknown, clear)
                .expect("unknown mode scene"),
            GxmSceneOutcome::Ineligible(IneligibleReason::TargetMsaa)
        );
        let mut stored = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
        {
            let target = stored.target.as_mut().expect("target");
            target.multisample = 2;
            target.msaa_downscale = true;
        }
        stored.depth_addr = 0x4000;
        stored.zls_control = 0x4;
        assert_eq!(
            renderer
                .draw_scene(&device, &stored, clear)
                .expect("msaa depth store scene"),
            GxmSceneOutcome::Ineligible(IneligibleReason::TargetMsaa)
        );

        // A diagonal half-plane: its edge crosses texels, so a
        // resolved pass blends them and a single-sample pass
        // cannot.
        let diagonal = |colour: [f32; 4]| {
            let mut draw = draw(colour);
            draw.gxp.as_mut().expect("gxp").vertices = vertices_at(
                [
                    [-1.0, -1.0, 0.0, 1.0],
                    [1.0, -1.0, 0.0, 1.0],
                    [-1.0, 1.0, 0.0, 1.0],
                ],
                colour,
            )
            .into();
            draw
        };
        let mut msaa = scene(vec![diagonal([1.0, 0.0, 0.0, 1.0])]);
        {
            let target = msaa.target.as_mut().expect("target");
            target.multisample = 2;
            target.msaa_downscale = true;
        }
        let pixels = match renderer
            .draw_scene(&device, &msaa, clear)
            .expect("msaa scene")
        {
            GxmSceneOutcome::Drawn(pixels) => pixels,
            GxmSceneOutcome::Ineligible(IneligibleReason::TargetMsaa) => {
                eprintln!("device cannot attach 4x - skipping");
                return;
            }
            GxmSceneOutcome::Ineligible(reason) => {
                panic!("msaa scene refused: {}", reason.as_str())
            }
        };
        assert!(
            pixels
                .chunks_exact(4)
                .any(|t| t[0] > 0 && t[0] < 255 && t[1] == 0 && t[3] == 255),
            "a resolved edge texel blends: {pixels:?}"
        );
        assert!(pixels.chunks_exact(4).any(|t| t == [255, 0, 0, 255]));
        assert!(pixels.chunks_exact(4).any(|t| t == [0, 0, 0, 255]));
        // The same pair at one sample is another pipeline: the
        // cache key names the count.
        let single = scene(vec![diagonal([1.0, 0.0, 0.0, 1.0])]);
        let pixels = drawn(
            renderer
                .draw_scene(&device, &single, clear)
                .expect("single scene"),
        );
        assert!(
            pixels
                .chunks_exact(4)
                .all(|t| t == [255, 0, 0, 255] || t == [0, 0, 0, 255]),
            "a single-sample edge steps: {pixels:?}"
        );
        assert_eq!(renderer.cached_pipelines(), 2);

        // Composition: a red multisampled pass, then a green
        // diagonal into the same target. The second pass seeds
        // its samples from the retained red, so uncovered
        // texels stay red and the edge blends red into green.
        let mut red = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
        let mut green = scene(vec![diagonal([0.0, 1.0, 0.0, 1.0])]);
        for scene in [&mut red, &mut green] {
            let target = scene.target.as_mut().expect("target");
            target.multisample = 1;
            target.msaa_downscale = true;
        }
        // Vulkan guarantees 4x framebuffer counts, not 2x, so a
        // device without 2x skips only this half.
        match renderer
            .draw_chain(&device, &[red, green], clear, 0)
            .expect("msaa composition chain")
        {
            GxmChainOutcome::Drawn(targets) => {
                let pixels = &targets[1].rgba;
                assert!(pixels.chunks_exact(4).any(|t| t == [255, 0, 0, 255]));
                assert!(pixels.chunks_exact(4).any(|t| t == [0, 255, 0, 255]));
                assert!(
                    pixels
                        .chunks_exact(4)
                        .any(|t| t[0] > 0 && t[0] < 255 && t[1] > 0 && t[1] < 255),
                    "a seeded edge texel blends red into green: {pixels:?}"
                );
            }
            GxmChainOutcome::Ineligible(IneligibleReason::TargetMsaa) => {
                eprintln!("device cannot attach 2x - skipping composition half");
            }
            GxmChainOutcome::Ineligible(reason) => {
                panic!("msaa composition refused: {}", reason.as_str())
            }
        }

    }

    /// A small FORCE_STORE depth-stencil surface is read back
    /// in guest plane form for the caller to write into guest
    /// memory; over the cap it stays on the GPU alone.
    #[test]
    fn stored_depth_stencil_reads_back_for_guest_memory() {
        let device = match Device::open() {
            Ok(device) => device,
            Err(VulkanError::LoaderUnavailable(why)) => {
                eprintln!("no usable Vulkan on this host - skipping: {why}");
                return;
            }
            Err(VulkanError::NoGraphicsDevice) => {
                eprintln!("Vulkan present but no graphics device - skipping");
                return;
            }
            Err(other) => panic!("Vulkan device open failed: {other}"),
        };
        let mut renderer = GxmSceneRenderer::new(&device);
        let clear = [0.0, 0.0, 0.0, 1.0];
        // A near strip over the left half, marking stencil 255
        // there; the rest keeps the cleared depth and stencil.
        let mut strip = draw([1.0, 0.0, 0.0, 1.0]);
        strip.region_clip = RegionClip {
            mode: RegionClip::INSIDE,
            rect: [0, 0, 3, 3],
        };
        {
            let gxp = strip.gxp.as_mut().expect("gxp");
            gxp.stencil = [0, 2, 0, 0, 0xff, 0xff, 0xff, 0, 2, 0, 0, 0xff, 0xff, 0xff];
        }
        let mut writer = scene(vec![strip]);
        writer.depth_addr = 0x4000;
        writer.stencil_addr = 0x5000;
        // DF32_S8, linear, stride 32, FORCE_STORE.
        writer.zls_control = 0x0006_6000 | 0x4;
        let targets = chain_drawn(
            renderer
                .draw_chain(&device, &[writer.clone()], clear, 65536)
                .expect("depth writeback chain"),
        );
        let writeback = targets[0]
            .depth_writeback
            .as_ref()
            .expect("stored surface reads back");
        assert_eq!(
            (
                writeback.depth_addr,
                writeback.stencil_addr,
                writeback.width,
                writeback.height,
                writeback.stride_samples,
                writeback.depth_sample_bytes
            ),
            (0x4000, 0x5000, 8, 4, 32, 4)
        );
        let depth_at = |x: usize, y: usize| {
            let at = (y * 8 + x) * 4;
            f32::from_le_bytes(writeback.depth[at..at + 4].try_into().expect("depth texel"))
        };
        assert!(depth_at(0, 0) < 0.5, "strip depth {}", depth_at(0, 0));
        assert_eq!(depth_at(7, 0), 1.0, "cleared depth beside the strip");
        assert_eq!(writeback.stencil[0], 255);
        assert_eq!(writeback.stencil[7], 0);
        // Over the cap nothing is read back.
        let targets = chain_drawn(
            renderer
                .draw_chain(&device, &[writer], clear, 31)
                .expect("capped depth chain"),
        );
        assert_eq!(targets[0].depth_writeback, None);
    }

    #[test]
    fn retained_targets_load_across_frames() {
        let mut retained = RetainedTargets::new();
        let key = (0x1000, 2, 1, 2, 0, false);
        // A new image clears; the drawn pass is then kept whole.
        assert!(matches!(
            retained.start(key, [1.0, 0.0, 0.0, 1.0], false),
            ColourStart::Clear([1.0, 0.0, 0.0, 1.0])
        ));
        retained.record(key, &[255, 0, 0, 255, 0, 255, 0, 255]);
        // The next frame's first pass loads it, so a spinner-only
        // frame keeps the card earlier frames drew.
        retained.begin_frame();
        match retained.start(key, [0.0; 4], false) {
            ColourStart::Load(rgba) => {
                assert_eq!(rgba, [255, 0, 0, 255, 0, 255, 0, 255]);
            }
            ColourStart::Clear(_) => panic!("retained image must load"),
        }
        // The clear-every-frame A/B knob restores clearing, and a
        // different extent or pitch at the same address is a new
        // image, not a reinterpretation of the retained one.
        assert!(matches!(
            retained.start(key, [0.0; 4], true),
            ColourStart::Clear(_)
        ));
        assert!(matches!(
            retained.start((0x1000, 2, 2, 2, 0, false), [0.0; 4], false),
            ColourStart::Clear(_)
        ));
        assert!(matches!(
            retained.start((0x1000, 2, 1, 4, 0, false), [0.0; 4], false),
            ColourStart::Clear(_)
        ));
        // Recording an overlapping surface invalidates the older
        // image at the address, and invalidating a named target
        // drops what a refused frame's other writer replaced.
        retained.record((0x1000, 2, 2, 2, 0, false), &[0; 16]);
        assert!(matches!(
            retained.start(key, [0.0; 4], false),
            ColourStart::Clear(_)
        ));
        retained.invalidate(&RttTarget {
            data_addr: 0x1000,
            width: 2,
            height: 2,
            format: 0,
            gamma: false,
            msaa_downscale: false,
            multisample: 0,
            stride_px: 2,
        });
        assert_eq!(retained.bytes, 0);
        // Re-recording replaces without double-counting bytes, and
        // past the cap the store clears wholesale rather than
        // growing without bound.
        retained.record(key, &[0; 8]);
        retained.record(key, &[0; 8]);
        assert_eq!(retained.bytes, 8);
        let big = vec![0u8; RETAINED_CAP];
        retained.record((0x2000, 4096, 4096, 4096, 0, false), &big);
        assert_eq!(retained.bytes, RETAINED_CAP);
        assert!(matches!(
            retained.start(key, [0.0; 4], false),
            ColourStart::Clear(_)
        ));
        // An image larger than the cap is never kept.
        retained.record(
            (0x3000, 8192, 4096, 8192, 0, false),
            &vec![0u8; RETAINED_CAP + 4],
        );
        assert!(matches!(
            retained.start((0x3000, 8192, 4096, 8192, 0, false), [0.0; 4], false),
            ColourStart::Clear(_)
        ));
        // An image nothing touches past the reclaim horizon ages
        // out instead of resurrecting at a recycled address.
        retained.record(key, &[0; 8]);
        for _ in 0..=RETAINED_TTL_FRAMES {
            retained.begin_frame();
        }
        assert!(matches!(
            retained.start(key, [0.0; 4], false),
            ColourStart::Clear(_)
        ));
    }

    #[test]
    fn depth_writeback_plan_and_encode_are_exact() {
        let mut scene = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
        scene.depth_addr = 0x8000;
        scene.stencil_addr = 0x9000;
        // DF32_S8, linear, stride 32 samples, FORCE_STORE.
        scene.zls_control = 0x0006_6000 | 0x4;
        let plan = depth_writeback_plan(&scene, true, 65536).expect("df32_s8 plan");
        assert_eq!(
            (plan.width, plan.height, plan.stride_samples),
            (8, 4, 32)
        );
        assert!(plan.write_depth && plan.write_stencil);
        // The cap, the store bit, tiled layout and an unknown
        // format each hold the writeback back whole.
        assert_eq!(depth_writeback_plan(&scene, true, 31), None);
        assert_eq!(depth_writeback_plan(&scene, true, 0), None);
        assert_eq!(depth_writeback_plan(&scene, false, 65536), None);
        let mut no_store = scene.clone();
        no_store.zls_control &= !0x4;
        assert_eq!(depth_writeback_plan(&no_store, true, 65536), None);
        let mut tiled = scene.clone();
        tiled.zls_control |= 0x0001_0000;
        assert_eq!(depth_writeback_plan(&tiled, true, 65536), None);
        let mut unknown = scene.clone();
        unknown.zls_control = 0x4;
        assert_eq!(depth_writeback_plan(&unknown, true, 65536), None);
        // Every published format plans in its own form.
        for (format, depth, stencil) in [
            (0x0004_4000, true, false),
            (0x0002_2000, false, true),
            (0x0006_6000, true, true),
            (0x000C_C000, true, false),
            (0x000E_E000, true, true),
            (0x0126_6000, true, true),
            (0x0244_4000, true, false),
        ] {
            let mut shaped = scene.clone();
            shaped.zls_control = format | 0x4;
            let plan = depth_writeback_plan(&shaped, true, 65536).expect("format plan");
            assert_eq!((plan.write_depth, plan.write_stencil), (depth, stencil));
        }
        // Encode: float copies whole, unorm widens, packed and
        // D16 quantise, a short copy writes nothing.
        let half = 0.5f32.to_le_bytes();
        assert_eq!(
            encode_guest_depth(0x0004_4000, vk::Format::D32_SFLOAT, &half, &[], 1),
            Some(half.to_vec())
        );
        assert_eq!(
            encode_guest_depth(
                0x0126_6000,
                vk::Format::D24_UNORM_S8_UINT,
                &0x00ff_ffffu32.to_le_bytes(),
                &[0x5a],
                1
            ),
            Some(0x5aff_ffffu32.to_le_bytes().to_vec())
        );
        assert_eq!(
            encode_guest_depth(0x0244_4000, vk::Format::D32_SFLOAT, &half, &[], 1),
            Some(32768u16.to_le_bytes().to_vec())
        );
        assert_eq!(
            encode_guest_depth(0x0004_4000, vk::Format::D32_SFLOAT, &half[..2], &[], 1),
            None
        );
        // A later store whose strided rows reach the earlier
        // plane supersedes it even when its tight extent only
        // touches, and a later depth plane over the earlier
        // stencil plane supersedes across planes.
        let plan = depth_writeback_plan(&scene, true, 65536).expect("plan");
        let mut later = scene.clone();
        later.depth_addr = 0x8000 - 0x800;
        later.stencil_addr = 0;
        // Stride 256 samples: rows write through 0x8000.
        later.zls_control = 0x0004_4000 | 0x4 | (7 << 3);
        assert!(depth_writeback_superseded(&[later], true, &plan));
        let mut cross = scene.clone();
        cross.depth_addr = 0x9000;
        cross.stencil_addr = 0;
        cross.zls_control = 0x0004_4000 | 0x4;
        assert!(depth_writeback_superseded(&[cross], true, &plan));
        let mut clear = scene.clone();
        clear.depth_addr = 0x2_0000;
        clear.stencil_addr = 0x3_0000;
        assert!(!depth_writeback_superseded(&[clear], true, &plan));
    }

    #[test]
    fn depth_intent_mirrors_the_wgpu_hand_off() {
        let format = vk::Format::D32_SFLOAT_S8_UINT;
        let mut scene = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
        scene.depth_addr = 0x8000;
        // Neither bit: depth clears and nothing is kept.
        assert_eq!(
            depth_intent(&scene, 8, 4, format, true),
            DepthIntent {
                load: None,
                store: None
            }
        );
        // Load and store name the scene's own surface.
        scene.zls_control = 0x2 | 0x4;
        let key = depth_key(0x8000, 8, 4, format);
        assert_eq!(
            depth_intent(&scene, 8, 4, format, true),
            DepthIntent {
                load: Some(key),
                store: Some(key)
            }
        );
        // A split load surface loads from its own address and
        // still stores to the scene's.
        scene.depth_load_addr = 0x9000;
        assert_eq!(
            depth_intent(&scene, 8, 4, format, true),
            DepthIntent {
                load: Some(depth_key(0x9000, 8, 4, format)),
                store: Some(key),
            }
        );
        // No depth surface named: both bits are no-ops, the load
        // address included, exactly as the wgpu gates spell it.
        scene.depth_addr = 0;
        assert_eq!(
            depth_intent(&scene, 8, 4, format, true),
            DepthIntent {
                load: None,
                store: None
            }
        );
        // The A/B knob off is the wgpu arm back: clear, keep
        // nothing.
        scene.depth_addr = 0x8000;
        assert_eq!(
            depth_intent(&scene, 8, 4, format, false),
            DepthIntent {
                load: None,
                store: None
            }
        );
        // An empty scene produces no pass on the wgpu chain, so
        // neither bit acts; a scene whose draws all skip still
        // begins and ends its pass there and loads and stores
        // as named. `chain_shape` refuses both in a chain, so
        // this distinction is `draw_scene`'s contract alone.
        let mut empty = scene.clone();
        empty.draws.clear();
        empty.depth_addr = 0x8000;
        empty.depth_load_addr = 0;
        empty.zls_control = 0x2 | 0x4;
        assert_eq!(
            depth_intent(&empty, 8, 4, format, true),
            DepthIntent {
                load: None,
                store: None
            }
        );
        assert_eq!(depth_store_range(&empty, true), None);
        let mut skipped = scene.clone();
        skipped.draws[0].gxp.as_mut().expect("gxp").index_count = 0;
        skipped.depth_addr = 0x8000;
        skipped.depth_load_addr = 0;
        skipped.zls_control = 0x2 | 0x4;
        assert!(!scene_draws_anything(&skipped, 8, 4));
        assert_eq!(
            depth_intent(&skipped, 8, 4, format, true),
            DepthIntent {
                load: Some(key),
                store: Some(key)
            }
        );
        assert_eq!(depth_store_range(&skipped, true), Some((0x8000, 8 * 4 * 4)));
        // Extent and format are part of the identity: another
        // extent or format at the address is another surface.
        assert_ne!(depth_key(0x8000, 8, 8, format), key);
        assert_ne!(depth_key(0x8000, 8, 4, vk::Format::D24_UNORM_S8_UINT), key);
        assert_eq!(depth_bytes(8, 4), 8 * 4 * 8);
    }

    #[test]
    fn retained_depth_store_bookkeeping_is_exact() {
        let format = vk::Format::D32_SFLOAT_S8_UINT;
        let key = depth_key(0x1000, 8, 4, format);
        let mut destroyed: Vec<u32> = Vec::new();
        let mut pending: DepthStore<u32> = DepthStore::new();
        // Staging replaces the same surface, destroying the image
        // it supersedes, without double-counting bytes.
        pending.stage(key, 0, 1, 256, &mut |p| destroyed.push(p));
        pending.stage(key, 0, 2, 256, &mut |p| destroyed.push(p));
        assert_eq!(destroyed, [1]);
        assert_eq!(pending.bytes, 256);
        assert_eq!(pending.peek(&key), Some(&2));
        // Staging an overlapping surface invalidates the older
        // one; an adjacent surface is untouched.
        let overlap = depth_key(0x1040, 8, 4, format);
        pending.stage(overlap, 0, 3, 256, &mut |p| destroyed.push(p));
        assert_eq!(destroyed, [1, 2]);
        assert_eq!(pending.peek(&key), None);
        let adjacent = depth_key(0x10c0, 8, 4, format);
        pending.stage(adjacent, 0, 4, 256, &mut |p| destroyed.push(p));
        assert_eq!(pending.peek(&overlap), Some(&3));
        assert_eq!(pending.bytes, 512);
        // Discarding pending destroys everything staged and
        // leaves nothing to commit.
        pending.discard(&mut |p| destroyed.push(p));
        destroyed.sort_unstable();
        assert_eq!(destroyed, [1, 2, 3, 4]);
        assert_eq!(pending.bytes, 0);
        assert!(pending.entries.is_empty());

        // Commit moves staged surfaces into the retained store.
        let mut retained: DepthStore<u32> = DepthStore::new();
        pending.stage(key, 0, 5, 256, &mut |p| destroyed.push(p));
        for (staged_key, entry) in pending.drain() {
            retained.record(
                staged_key,
                entry.stencil_addr,
                entry.payload,
                entry.bytes,
                &mut |p| destroyed.push(p),
            );
        }
        assert_eq!(retained.peek(&key), Some(&5));
        assert_eq!(pending.bytes, 0);
        // Invalidating a named range drops what overlaps it and
        // keeps the adjacent surface.
        retained.record(adjacent, 0, 6, 256, &mut |p| destroyed.push(p));
        retained.invalidate_range(0x1000, 128, &mut |p| destroyed.push(p));
        assert_eq!(retained.peek(&key), None);
        assert_eq!(retained.peek(&adjacent), Some(&6));
        assert_eq!(destroyed.last(), Some(&5));
        // An untouched surface ages out past the reclaim horizon.
        for _ in 0..=RETAINED_TTL_FRAMES {
            retained.begin_frame(&mut |p| destroyed.push(p));
        }
        assert_eq!(retained.peek(&adjacent), None);
        assert_eq!(retained.bytes, 0);
        // Past the cap the store clears wholesale at record time,
        // and a surface larger than the cap is never kept.
        retained.record(key, 0, 7, DEPTH_RETAINED_CAP, &mut |p| destroyed.push(p));
        retained.record(adjacent, 0, 8, 256, &mut |p| destroyed.push(p));
        assert_eq!(retained.peek(&key), None);
        assert_eq!(retained.peek(&adjacent), Some(&8));
        assert_eq!(retained.bytes, 256);
        retained.record(key, 0, 9, DEPTH_RETAINED_CAP + 8, &mut |p| {
            destroyed.push(p)
        });
        assert_eq!(retained.peek(&key), None);
        assert_eq!(destroyed.last(), Some(&9));
        // The oversize record still invalidated what it
        // overwrote: the adjacent surface stands, the same-key
        // surface does not resurrect.
        retained.record(adjacent, 0, 10, 256, &mut |p| destroyed.push(p));
        retained.record(adjacent, 0, 11, DEPTH_RETAINED_CAP + 8, &mut |p| {
            destroyed.push(p)
        });
        assert_eq!(retained.peek(&adjacent), None);
        assert!(destroyed.contains(&10) && destroyed.contains(&11));
        // A commit drains in staging order, a restaged surface
        // taking its latest pass's place, never hash order.
        let mut pending: DepthStore<u32> = DepthStore::new();
        for (addr, payload) in [(0x2000, 20), (0x3000, 30), (0x4000, 40), (0x2000, 21)] {
            pending.stage(depth_key(addr, 8, 4, format), 0, payload, 256, &mut |p| {
                destroyed.push(p)
            });
        }
        let drained: Vec<u32> = pending
            .drain()
            .into_iter()
            .map(|(_, entry)| entry.payload)
            .collect();
        assert_eq!(drained, [30, 40, 21]);
    }

    #[test]
    fn cross_surface_invalidation_is_exact() {
        let format = vk::Format::D32_SFLOAT_S8_UINT;
        let key_a = depth_key(0x1000, 8, 4, format);
        let key_b = depth_key(0x1040, 8, 4, format);
        let mut destroyed: Vec<u32> = Vec::new();
        let mut pending: DepthStore<u32> = DepthStore::new();
        let mut committed: DepthStore<u32> = DepthStore::new();
        let mut sampled: DepthStore<u32> = DepthStore::new();
        let mut retained = RetainedTargets::new();
        // A staged store overlapping a committed surface retires
        // it at stage time: a later load of the committed key in
        // the same chain starts cleared, never resurrecting the
        // shadow the store overwrote.
        committed.record(key_a, 0, 10, 256, &mut |p| destroyed.push(p));
        stage_depth(
            &mut pending,
            &mut committed,
            &mut sampled,
            &mut retained,
            key_b,
            0,
            11,
            256,
            &mut |p| destroyed.push(p),
        );
        assert_eq!(depth_load(&pending, &committed, &key_a), None);
        assert_eq!(depth_load(&pending, &committed, &key_b), Some(&11));
        assert_eq!(destroyed, [10]);
        // Staging the committed key itself shadows it without
        // destroying it, and a later overlapping store then
        // retires both: the committed surface does not resurrect
        // behind the staged one it was shadowed by.
        pending.discard(&mut |p| destroyed.push(p));
        committed.record(key_a, 0, 12, 256, &mut |p| destroyed.push(p));
        stage_depth(
            &mut pending,
            &mut committed,
            &mut sampled,
            &mut retained,
            key_a,
            0,
            13,
            256,
            &mut |p| destroyed.push(p),
        );
        assert_eq!(depth_load(&pending, &committed, &key_a), Some(&13));
        assert_eq!(committed.peek(&key_a), Some(&12));
        stage_depth(
            &mut pending,
            &mut committed,
            &mut sampled,
            &mut retained,
            key_b,
            0,
            14,
            256,
            &mut |p| destroyed.push(p),
        );
        assert_eq!(depth_load(&pending, &committed, &key_a), None);
        assert_eq!(depth_load(&pending, &committed, &key_b), Some(&14));
        assert!(destroyed.contains(&12) && destroyed.contains(&13));
        pending.discard(&mut |p| destroyed.push(p));

        // A depth store retires retained colour it overlaps at
        // stage time and leaves an adjacent image standing.
        let colour = (0x2000, 8, 4, 8, 0, false);
        let adjacent_colour = (0x20c0, 8, 4, 8, 0, false);
        retained.record(colour, &[255, 0, 0, 255].repeat(32));
        retained.record(adjacent_colour, &[0, 255, 0, 255].repeat(32));
        stage_depth(
            &mut pending,
            &mut committed,
            &mut sampled,
            &mut retained,
            depth_key(0x2040, 8, 4, format),
            0,
            15,
            256,
            &mut |p| destroyed.push(p),
        );
        assert!(matches!(
            retained.start(colour, [0.0; 4], false),
            ColourStart::Clear(_)
        ));
        assert!(matches!(
            retained.start(adjacent_colour, [0.0; 4], false),
            ColourStart::Load(_)
        ));
        // Colour recorded at commit from a pass the store
        // followed is retired by the depth commit behind it,
        // while the adjacent image and the depth both stand.
        retained.record(colour, &[255, 0, 0, 255].repeat(32));
        commit_depth(
            &mut pending,
            &mut committed,
            &mut retained,
            &mut |p| destroyed.push(p),
        );
        assert!(matches!(
            retained.start(colour, [0.0; 4], false),
            ColourStart::Clear(_)
        ));
        assert!(matches!(
            retained.start(adjacent_colour, [0.0; 4], false),
            ColourStart::Load(_)
        ));
        assert_eq!(
            committed.peek(&depth_key(0x2040, 8, 4, format)),
            Some(&15)
        );

        // A colour write retires pending and committed depth
        // and retained colour it overlaps, sparing only the
        // same pass's staged store.
        retained.record(
            (0x3000, 8, 4, 8, 0, false),
            &[255, 0, 0, 255].repeat(32),
        );
        retained.record(
            (0x3080, 8, 4, 8, 0, false),
            &[0, 255, 0, 255].repeat(32),
        );
        let key_c = depth_key(0x3000, 2, 4, format);
        let key_d = depth_key(0x3040, 8, 4, format);
        committed.record(key_c, 0, 16, 256, &mut |p| destroyed.push(p));
        pending.stage(key_d, 0, 17, 256, &mut |p| destroyed.push(p));
        colour_written(
            &mut pending,
            &mut committed,
            &mut sampled,
            &mut retained,
            0x3000,
            128,
            Some(key_d),
            None,
            &mut |p| destroyed.push(p),
        );
        assert_eq!(depth_load(&pending, &committed, &key_c), None);
        assert_eq!(depth_load(&pending, &committed, &key_d), Some(&17));
        assert!(matches!(
            retained.start((0x3000, 8, 4, 8, 0, false), [0.0; 4], false),
            ColourStart::Clear(_)
        ));
        assert!(matches!(
            retained.start((0x3080, 8, 4, 8, 0, false), [0.0; 4], false),
            ColourStart::Load(_)
        ));
        colour_written(
            &mut pending,
            &mut committed,
            &mut sampled,
            &mut retained,
            0x3000,
            128,
            None,
            None,
            &mut |p| destroyed.push(p),
        );
        assert_eq!(depth_load(&pending, &committed, &key_d), None);

        // Recording colour at commit retires committed depth it
        // overlaps and leaves an adjacent surface standing; a
        // pending store staged after the colour pass is the
        // later write and survives the record.
        committed.record(key_c, 0, 18, 256, &mut |p| destroyed.push(p));
        let adjacent_depth = depth_key(0x3080, 8, 4, format);
        committed.record(adjacent_depth, 0, 19, 256, &mut |p| destroyed.push(p));
        stage_depth(
            &mut pending,
            &mut committed,
            &mut sampled,
            &mut retained,
            depth_key(0x4000, 8, 4, format),
            0,
            20,
            256,
            &mut |p| destroyed.push(p),
        );
        record_colour(
            &mut retained,
            &mut committed,
            (0x3000, 8, 4, 8, 0, false),
            &[255, 0, 0, 255].repeat(32),
            &mut |p| destroyed.push(p),
        );
        assert_eq!(committed.peek(&key_c), None);
        assert_eq!(committed.peek(&adjacent_depth), Some(&19));
        assert_eq!(
            depth_load(&pending, &committed, &depth_key(0x4000, 8, 4, format)),
            Some(&20)
        );
        // A depth store marks the chain colour images it
        // overlaps superseded, its own pass's included, and
        // leaves an adjacent image live.
        let ranges = [(0x5000, 128), (0x50c0, 128), (0x5040, 128)];
        let mut live = [true, true, true];
        mark_superseded(&ranges, &mut live, 0x5040, 128);
        assert_eq!(live, [false, true, false]);
    }

    #[test]
    fn guest_state_tables_map_exactly() {
        assert_eq!(compare_op(0), vk::CompareOp::NEVER);
        assert_eq!(compare_op(3), vk::CompareOp::LESS_OR_EQUAL);
        assert_eq!(compare_op(7), vk::CompareOp::ALWAYS);
        assert_eq!(stencil_op(2), vk::StencilOp::REPLACE);
        assert_eq!(stencil_op(6), vk::StencilOp::INCREMENT_AND_WRAP);
        assert_eq!(blend_factor(10), Some(vk::BlendFactor::SRC_ALPHA_SATURATE));
        assert_eq!(blend_factor(11), None);
        assert_eq!(
            blend_component(0, 11, 11),
            Some((
                vk::BlendFactor::ONE,
                vk::BlendFactor::ZERO,
                vk::BlendOp::ADD
            ))
        );
        assert_eq!(
            blend_component(4, 11, 11),
            Some((vk::BlendFactor::ONE, vk::BlendFactor::ONE, vk::BlendOp::MIN))
        );
        assert_eq!(blend_component(6, 1, 1), None);
        // Alpha is the low colour-mask bit.
        assert_eq!(colour_write_mask(0x1, true), vk::ColorComponentFlags::A);
        assert_eq!(
            colour_write_mask(0xe, true),
            vk::ColorComponentFlags::R | vk::ColorComponentFlags::G | vk::ColorComponentFlags::B
        );
        assert_eq!(
            colour_write_mask(0xf, false),
            vk::ColorComponentFlags::empty()
        );
        assert_eq!(cull_flags(1), Some(vk::CullModeFlags::BACK));
        assert_eq!(cull_flags(2), Some(vk::CullModeFlags::FRONT));
        assert_eq!(cull_flags(3), None);
        assert_eq!(
            address_mode(1),
            Some(vk::SamplerAddressMode::MIRRORED_REPEAT)
        );
        assert_eq!(address_mode(5), None);
        let attach = vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT;
        assert_eq!(
            choose_gxm_depth_format(&[
                (vk::Format::D32_SFLOAT, attach),
                (vk::Format::D24_UNORM_S8_UINT, attach),
            ]),
            Some(vk::Format::D24_UNORM_S8_UINT)
        );
    }

    #[test]
    fn chain_shape_and_substitution_are_exact() {
        let first = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
        // A second pass into the exact same target composes onto
        // the first pass's image instead of clearing over it.
        let same = scene(vec![draw([0.0, 1.0, 0.0, 1.0])]);
        assert_eq!(chain_shape(&[first.clone(), same]), Ok(()));
        // The same address under a different extent, pitch or
        // storage format reinterprets the image: refused, because
        // the readback seeding a composition names one exact surface.
        for mutate in [
            (|target: &mut RttTarget| target.height = 2) as fn(&mut RttTarget),
            |target: &mut RttTarget| target.stride_px = 16,
            |target: &mut RttTarget| target.format = 0x0010_0000,
        ] {
            let mut reinterpreted = scene(vec![draw([0.0, 1.0, 0.0, 1.0])]);
            mutate(reinterpreted.target.as_mut().expect("target"));
            assert_eq!(
                chain_shape(&[first.clone(), reinterpreted]),
                Err(IneligibleReason::ChainShape)
            );
        }
        // An empty intermediate pass leaves its surface untouched on
        // hardware; clearing it here would invent pixels.
        let mut empty = scene(vec![]);
        empty.target.as_mut().expect("target").data_addr = 0x3000;
        assert_eq!(
            chain_shape(&[empty, first.clone()]),
            Err(IneligibleReason::ChainShape)
        );
        // Sampling the earlier target substitutes only the exact
        // live target: same extent and guest bytes nothing wrote.
        let composite = |width: u32, height: u32, unwritten: bool| {
            let mut draw = textured_draw(2, 0.25, 0.75);
            let tex = &mut Arc::make_mut(
                &mut draw.gxp.as_mut().expect("gxp").textures,
            )[0]
                .tex;
            tex.data_addr = 0x1000;
            tex.width = width;
            tex.height = height;
            tex.rgba = Texels::ready(vec![0; width as usize * height as usize * 4]);
            tex.guest_bytes_unwritten = unwritten;
            tex.base_format = 0x0c;
            tex.row_bytes = width * 4;
            tex.gamma = true;
            let mut scene = scene(vec![draw]);
            scene.target.as_mut().expect("target").data_addr = 0x3000;
            scene
        };
        assert_eq!(
            chain_shape(&[first.clone(), composite(2, 1, true)]),
            Err(IneligibleReason::Texture)
        );
        assert_eq!(
            chain_shape(&[first.clone(), composite(8, 4, false)]),
            Err(IneligibleReason::Texture)
        );
        let chain = [first.clone(), composite(8, 4, true)];
        assert_eq!(chain_shape(&chain), Ok(()));
        // Substitution carries the rendered pixels and clears the
        // stale-bytes witness, keeping the binding's gamma mode.
        let rendered = [GxmChainTarget {
            data_addr: 0x1000,
            width: 8,
            height: 4,
            rgba: [255, 0, 0, 255].repeat(32),
            depth_writeback: None,
        }];
        let substituted =
            substitute_rendered(&chain[1], &rendered, &[true], &mut RetainedTargets::new())
                .expect("exact");
        let tex = &substituted.draws[0]
            .gxp
            .as_ref()
            .expect("gxp")
            .textures[0]
            .tex;
        assert_eq!(&tex.rgba[..4], &[255, 0, 0, 255]);
        assert!(!tex.guest_bytes_unwritten);
        assert!(tex.gamma);
        // A target composed into twice substitutes its latest
        // image, never the first pass's.
        let composed = [
            rendered[0].clone(),
            GxmChainTarget {
                rgba: [0, 255, 0, 255].repeat(32),
                ..rendered[0].clone()
            },
        ];
        let substituted =
            substitute_rendered(&chain[1], &composed, &[true, true], &mut RetainedTargets::new())
                .expect("exact");
        let tex = &substituted.draws[0]
            .gxp
            .as_ref()
            .expect("gxp")
            .textures[0]
            .tex;
        assert_eq!(&tex.rgba[..4], &[0, 255, 0, 255]);
        // A target a later depth store superseded no longer
        // substitutes: the sample keeps its guest bytes rather
        // than the image the depth write replaced.
        let substituted = substitute_rendered(
            &chain[1],
            &rendered,
            &[false],
            &mut RetainedTargets::new(),
        )
        .expect("exact");
        let tex = &substituted.draws[0]
            .gxp
            .as_ref()
            .expect("gxp")
            .textures[0]
            .tex;
        assert!(tex.rgba.iter().all(|byte| *byte == 0));
        assert!(tex.guest_bytes_unwritten);
        // Across frames, a sample of a target an earlier frame
        // rendered substitutes its retained image when the guest
        // bytes were never written; written guest bytes stand.
        let mut retained = RetainedTargets::new();
        retained.record((0x1000, 8, 4, 8, 0, false), &[0, 0, 255, 255].repeat(32));
        let substituted = substitute_rendered(&chain[1], &[], &[], &mut retained).expect("exact");
        let tex = &substituted.draws[0]
            .gxp
            .as_ref()
            .expect("gxp")
            .textures[0]
            .tex;
        assert_eq!(&tex.rgba[..4], &[0, 0, 255, 255]);
        assert!(!tex.guest_bytes_unwritten);
        let written = composite(8, 4, false);
        let substituted = substitute_rendered(&written, &[], &[], &mut retained).expect("exact");
        assert!(
            substituted.draws[0]
                .gxp
                .as_ref()
                .expect("gxp")
                .textures[0]
                .tex
                .rgba
                .iter()
                .all(|byte| *byte == 0)
        );
        // Sampling an earlier depth plane through a colour
        // descriptor is not the plane sample: refused.
        let mut depth_first = first.clone();
        depth_first.depth_addr = 0x4000;
        let mut depth_sample = composite(8, 4, true);
        Arc::make_mut(
            &mut depth_sample.draws[0]
                .gxp
                .as_mut()
                .expect("gxp")
                .textures,
        )[0]
            .tex
            .data_addr = 0x4000;
        assert_eq!(
            chain_shape(&[depth_first, depth_sample]),
            Err(IneligibleReason::Texture)
        );
        // A texture offset into the earlier depth plane refuses too.
        let mut depth_offset = composite(8, 4, true);
        Arc::make_mut(
            &mut depth_offset.draws[0]
                .gxp
                .as_mut()
                .expect("gxp")
                .textures,
        )[0]
            .tex
            .data_addr = 0x4040;
        let mut depth_first = first.clone();
        depth_first.depth_addr = 0x4000;
        assert_eq!(
            chain_shape(&[depth_first, depth_offset]),
            Err(IneligibleReason::Texture)
        );
        // Distinct but overlapping targets compose: refused.
        let mut tile = scene(vec![draw([0.0, 1.0, 0.0, 1.0])]);
        tile.target.as_mut().expect("target").data_addr = 0x1040;
        assert_eq!(
            chain_shape(&[first.clone(), tile]),
            Err(IneligibleReason::ChainShape)
        );
        // A reinterpreted sampling format is not the identity
        // readback: refused.
        let mut reinterpreted = composite(8, 4, true);
        Arc::make_mut(
            &mut reinterpreted.draws[0]
                .gxp
                .as_mut()
                .expect("gxp")
                .textures,
        )[0]
            .tex
            .swizzle = 1;
        assert_eq!(
            chain_shape(&[first.clone(), reinterpreted]),
            Err(IneligibleReason::Texture)
        );
        // A narrower base format or a different row pitch at the
        // same extent reinterprets the target: refused.
        for mutate in [
            (|tex: &mut GxmTexture| tex.base_format = 0x07) as fn(&mut GxmTexture),
            |tex: &mut GxmTexture| tex.row_bytes = 64,
        ] {
            let mut bound = composite(8, 4, true);
            mutate(
                &mut Arc::make_mut(
                    &mut bound.draws[0].gxp.as_mut().expect("gxp").textures,
                )[0]
                    .tex,
            );
            assert_eq!(
                chain_shape(&[first.clone(), bound]),
                Err(IneligibleReason::Texture)
            );
        }
        // A scene whose draws all skip is exactly its clear and is
        // never drawn or written back as a target.
        let mut skipped = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
        skipped.draws[0].gxp.as_mut().expect("gxp").index_count = 0;
        assert_eq!(
            chain_shape(&[skipped]),
            Err(IneligibleReason::ChainShape)
        );
        // The live builder leaves the fixed-function count at zero
        // for shader draws; the GXP count is the draw's own.
        assert_eq!(effective_index_count(&first.draws[0]), 3);
        assert!(scene_draws_anything(&first, 8, 4));
    }

    #[test]
    fn depth_sampling_shape_and_conversion_are_exact() {
        // A reader naming the writer's planes by exact descriptor.
        let plane_draw = |addr: u32, base_format: u32, selector: u32, row_bytes: u32| {
            let mut draw = textured_draw(2, 0.0, 1.0);
            let tex = &mut Arc::make_mut(&mut draw.gxp.as_mut().expect("gxp").textures)[0].tex;
            tex.data_addr = addr;
            tex.width = 8;
            tex.height = 4;
            tex.rgba = Texels::ready(vec![0; 8 * 4 * 4]);
            tex.guest_bytes_unwritten = true;
            tex.base_format = base_format;
            tex.swizzle = selector << 12;
            tex.row_bytes = row_bytes;
            draw
        };
        let reader = |draw: GxmDraw| {
            let mut scene = scene(vec![draw]);
            scene.target.as_mut().expect("target").data_addr = 0x3000;
            scene
        };
        let mut writer = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
        writer.depth_addr = 0x4000;
        writer.stencil_addr = 0x5000;
        // F32 and F32M depth, X8U24 depth-stencil and a U8
        // stencil plane each sample exactly.
        for (addr, base, selector, row) in [
            (0x4000, 0x12, 0, 32),
            (0x4000, 0x13, 5, 32),
            (0x4000, 0x15, 1, 32),
            (0x5000, 0x00, 5, 8),
        ] {
            assert_eq!(
                chain_shape(&[
                    writer.clone(),
                    reader(plane_draw(addr, base, selector, row))
                ]),
                Ok(()),
                "base {base:#x} selector {selector}"
            );
        }
        // Every inexact spelling refuses whole: a written guest
        // buffer, gamma decode, a mip chain, a cube, a padded
        // pitch, an unestablished X8U24 selector, another
        // extent, and a colour format at the plane.
        for mutate in [
            (|tex: &mut GxmTexture| tex.guest_bytes_unwritten = false) as fn(&mut GxmTexture),
            |tex: &mut GxmTexture| tex.gamma = true,
            |tex: &mut GxmTexture| tex.levels = 2,
            |tex: &mut GxmTexture| tex.faces = 6,
            |tex: &mut GxmTexture| tex.row_bytes = 64,
            |tex: &mut GxmTexture| tex.height = 2,
            |tex: &mut GxmTexture| tex.base_format = 0x0c,
        ] {
            let mut bound = plane_draw(0x4000, 0x12, 0, 32);
            mutate(&mut Arc::make_mut(&mut bound.gxp.as_mut().expect("gxp").textures)[0].tex);
            assert_eq!(
                chain_shape(&[writer.clone(), reader(bound)]),
                Err(IneligibleReason::Texture)
            );
        }
        assert_eq!(
            chain_shape(&[writer.clone(), reader(plane_draw(0x4000, 0x15, 2, 32))]),
            Err(IneligibleReason::Texture)
        );
        // The plane address inside the writer's colour range
        // still samples the plane: exact depth identity is
        // judged before the colour range that contains it.
        let mut beside = writer.clone();
        beside.depth_addr = 0x1040;
        assert_eq!(
            chain_shape(&[beside, reader(plane_draw(0x1040, 0x12, 0, 32))]),
            Ok(())
        );
        // Colour and depth at one address is ambiguous and
        // refuses, whichever image the binding meant.
        let mut aliased = writer.clone();
        aliased.depth_addr = 0x1000;
        assert_eq!(
            chain_shape(&[aliased, reader(plane_draw(0x1000, 0x12, 0, 32))]),
            Err(IneligibleReason::Texture)
        );
        // The spec table itself: plane, format and selector are
        // read off the descriptor, nothing else.
        let bound = plane_draw(0x5000, 0x00, 7, 8);
        assert_eq!(
            depth_sample_spec(&bound.gxp.as_ref().expect("gxp").textures[0].tex),
            Some(DepthSampleSpec {
                plane: DepthPlane::Stencil,
                base_format: 0x00,
                selector: 7,
            })
        );
        // Every conversion shader translates, and the routing
        // spells the guest texel: SWIZZLE1 for the single lanes,
        // SD/DS over a 24-bit depth for X8U24.
        for (plane, base, selector, routing) in [
            (DepthPlane::Depth, 0x12, 0, "vec4<f32>(d, 0.0, 0.0, 1.0)"),
            (DepthPlane::Depth, 0x13, 5, "vec4<f32>(d, d, d, 1.0)"),
            (DepthPlane::Depth, 0x15, 0, "vec4<f32>(s, d24, 0.0, 1.0)"),
            (DepthPlane::Depth, 0x15, 1, "vec4<f32>(d24, s, 0.0, 1.0)"),
            (DepthPlane::Stencil, 0x00, 6, "vec4<f32>(0.0, 0.0, 0.0, s)"),
        ] {
            let spec = DepthSampleSpec {
                plane,
                base_format: base,
                selector,
            };
            assert_eq!(depth_convert_routing(spec), routing);
            assert!(
                wgsl_to_spirv(&depth_convert_wgsl(spec)).is_ok(),
                "conversion for base {base:#x} selector {selector} translates"
            );
        }
    }

    #[test]
    fn sampled_depth_lookup_and_invalidation_are_exact() {
        let format = vk::Format::D32_SFLOAT_S8_UINT;
        let key = depth_key(0x4000, 8, 4, format);
        let mut destroyed: Vec<u32> = Vec::new();
        let mut sampled: DepthStore<u32> = DepthStore::new();
        let mut pending: DepthStore<u32> = DepthStore::new();
        let mut committed: DepthStore<u32> = DepthStore::new();
        let mut retained = RetainedTargets::new();
        committed.record(key, 0x5000, 3, 256, &mut |p| destroyed.push(p));
        pending.stage(key, 0x5000, 2, 256, &mut |p| destroyed.push(p));
        sampled.stage(key, 0x5000, 1, 256, &mut |p| destroyed.push(p));
        // Newest first: the sampled surface, then the staged
        // store, then the committed one, by either plane.
        for plane in [DepthPlane::Depth, DepthPlane::Stencil] {
            let addr = if plane == DepthPlane::Depth {
                0x4000
            } else {
                0x5000
            };
            assert_eq!(
                depth_sample_lookup(&sampled, &pending, &committed, addr, 8, 4, plane)
                    .map(|(source, _, payload)| (source, *payload)),
                Some((DepthSampleSource::Sampled, 1))
            );
        }
        // Another extent at the plane is another surface.
        assert_eq!(
            depth_sample_lookup(
                &sampled,
                &pending,
                &committed,
                0x4000,
                4,
                4,
                DepthPlane::Depth
            ),
            None
        );
        sampled.discard(&mut |p| destroyed.push(p));
        assert_eq!(
            depth_sample_lookup(
                &sampled,
                &pending,
                &committed,
                0x4000,
                8,
                4,
                DepthPlane::Depth
            )
            .map(|(source, _, payload)| (source, *payload)),
            Some((DepthSampleSource::Pending, 2))
        );
        // A colour write over the stencil plane alone retires
        // every store's surface, so no older depth resurrects
        // behind the plane the colour replaced.
        colour_written(
            &mut pending,
            &mut committed,
            &mut sampled,
            &mut retained,
            0x5000,
            32,
            None,
            None,
            &mut |p| destroyed.push(p),
        );
        assert_eq!(
            depth_sample_lookup(
                &sampled,
                &pending,
                &committed,
                0x4000,
                8,
                4,
                DepthPlane::Depth
            ),
            None
        );
        // Keeping a surface for a sample does not retire the
        // committed hand-off at its address, and a later store
        // retires the sampled surface it supersedes.
        committed.record(key, 0x5000, 3, 256, &mut |p| destroyed.push(p));
        sampled.stage(key, 0x5000, 1, 256, &mut |p| destroyed.push(p));
        assert_eq!(committed.peek(&key), Some(&3));
        stage_depth(
            &mut pending,
            &mut committed,
            &mut sampled,
            &mut retained,
            key,
            0x5000,
            4,
            256,
            &mut |p| destroyed.push(p),
        );
        assert_eq!(sampled.peek(&key), None);
        assert_eq!(
            depth_sample_lookup(
                &sampled,
                &pending,
                &committed,
                0x5000,
                8,
                4,
                DepthPlane::Stencil
            )
            .map(|(source, _, payload)| (source, *payload)),
            Some((DepthSampleSource::Pending, 4))
        );
    }

    fn vertex_program() -> Vec<u8> {
        let (pa, o) = (Bank::PrimaryAttr, Bank::Output);
        let mv = |dest: u8, src: u8| {
            asm::mov(false, Dest::new(o, dest), [true; 4], Src::reg(pa, src)).expect("mov")
        };
        gxpwrite::write(
            &ProgramSpec::vertex(vec![mv(0, 0), mv(4, 4)])
                .with_parameters(vec![
                    ParamSpec::attribute("IN.position", 0, 4),
                    ParamSpec::attribute("IN.color", 4, 4),
                ])
                .with_default_uniform_regs(16)
                .with_containers(vec![
                    ContainerSpec {
                        index: 14,
                        base_sa: 0,
                        size_regs: 16,
                    },
                    ContainerSpec {
                        index: 16,
                        base_sa: 16,
                        size_regs: 4,
                    },
                ])
                .with_registers(8, 20, 8)
                .with_outputs(VertexOutputs {
                    color0: false,
                    texcoords: vec![(0, 4)],
                }),
        )
    }

    fn colour_fragment() -> Vec<u8> {
        let pack = asm::pack(
            Dest::new(Bank::Output, 0),
            asm::PackFmt::U8,
            Bank::PrimaryAttr,
            0,
            asm::PackFmt::F32,
            [0, 1, 2, 3],
            [true; 4],
            true,
        )
        .expect("pack");
        gxpwrite::write(
            &ProgramSpec::fragment(vec![pack])
                .with_interpolants(vec![InterpolantSpec::texcoord(0, 4)])
                .with_default_uniform_regs(16)
                .with_containers(vec![
                    ContainerSpec {
                        index: 14,
                        base_sa: 0,
                        size_regs: 16,
                    },
                    ContainerSpec {
                        index: 16,
                        base_sa: 16,
                        size_regs: 4,
                    },
                ])
                .with_registers(4, 20, 8),
        )
    }

    fn texture_fragment() -> Vec<u8> {
        sampler_fragment(2, false)
    }

    fn cube_fragment() -> Vec<u8> {
        sampler_fragment(3, true)
    }

    fn sampler_fragment(coords: u8, cube: bool) -> Vec<u8> {
        let sample =
            asm::tex(Dest::new(Bank::Temp, 0), 12, Bank::PrimaryAttr, 0, coords).expect("tex");
        let mut sampler = ParamSpec::sampler("tex0", 0);
        sampler.sampler_cube = cube;
        let pack = asm::pack(
            Dest::new(Bank::Output, 0),
            asm::PackFmt::U8,
            Bank::Temp,
            0,
            asm::PackFmt::F32,
            [0, 1, 2, 3],
            [true; 4],
            true,
        )
        .expect("pack");
        gxpwrite::write(
            &ProgramSpec::fragment(vec![sample, pack])
                .with_parameters(vec![sampler])
                .with_interpolants(vec![InterpolantSpec::texcoord(0, 4)])
                .with_texture_control(vec![(4, 0)])
                .with_default_uniform_regs(16)
                .with_containers(vec![
                    ContainerSpec {
                        index: 14,
                        base_sa: 0,
                        size_regs: 16,
                    },
                    ContainerSpec {
                        index: 16,
                        base_sa: 16,
                        size_regs: 4,
                    },
                    ContainerSpec {
                        index: 19,
                        base_sa: 20,
                        size_regs: 8,
                    },
                ])
                .with_registers(4, 28, 8),
        )
    }

    fn uniform_pair() -> (Vec<u8>, Vec<u8>) {
        let vertex = gxpwrite::write(
            &ProgramSpec::vertex(vec![
                asm::mov(
                    false,
                    Dest::new(Bank::Output, 0),
                    [true; 4],
                    Src::reg(Bank::PrimaryAttr, 0),
                )
                .expect("mov"),
                asm::mov(
                    false,
                    Dest::new(Bank::Output, 4),
                    [true; 4],
                    Src::reg(Bank::SecondaryAttr, 16),
                )
                .expect("mov"),
            ])
            .with_parameters(vec![
                ParamSpec::attribute("IN.position", 0, 4),
                ParamSpec::uniform("u_colour", 16, 4),
            ])
            .with_default_uniform_regs(32)
            .with_containers(vec![
                ContainerSpec {
                    index: 14,
                    base_sa: 0,
                    size_regs: 32,
                },
                ContainerSpec {
                    index: 16,
                    base_sa: 32,
                    size_regs: 4,
                },
            ])
            .with_registers(4, 36, 8)
            .with_outputs(VertexOutputs {
                color0: false,
                texcoords: vec![(0, 4)],
            }),
        );
        let pack = asm::pack(
            Dest::new(Bank::Output, 0),
            asm::PackFmt::U8,
            Bank::SecondaryAttr,
            16,
            asm::PackFmt::F32,
            [0, 1, 2, 3],
            [true; 4],
            true,
        )
        .expect("pack");
        let fragment = gxpwrite::write(
            &ProgramSpec::fragment(vec![pack])
                .with_parameters(vec![ParamSpec::uniform("u_colour", 16, 4)])
                .with_interpolants(vec![InterpolantSpec::texcoord(0, 4)])
                .with_default_uniform_regs(32)
                .with_containers(vec![
                    ContainerSpec {
                        index: 14,
                        base_sa: 0,
                        size_regs: 32,
                    },
                    ContainerSpec {
                        index: 16,
                        base_sa: 32,
                        size_regs: 4,
                    },
                ])
                .with_registers(4, 36, 8),
        );
        (vertex, fragment)
    }

    fn vertices(colour: [f32; 4]) -> Vec<u8> {
        vertices_at(
            [
                [-1.0, -1.0, 0.0, 1.0],
                [3.0, -1.0, 0.0, 1.0],
                [-1.0, 3.0, 0.0, 1.0],
            ],
            colour,
        )
    }

    fn vertices_at<const N: usize>(positions: [[f32; 4]; N], colour: [f32; 4]) -> Vec<u8> {
        let mut out = Vec::new();
        for position in positions {
            for value in position.into_iter().chain(colour) {
                out.extend_from_slice(&value.to_le_bytes());
            }
        }
        out
    }

    fn textured_draw(addr_mode: u32, uv_left: f32, uv_right: f32) -> GxmDraw {
        let mut textured = draw([0.0; 4]);
        let gxp = textured.gxp.as_mut().expect("gxp");
        gxp.fprog = texture_fragment().into();
        let corners: [([f32; 4], [f32; 4]); 4] = [
            ([-1.0, -1.0, 0.0, 1.0], [uv_left, 0.5, 0.0, 1.0]),
            ([1.0, -1.0, 0.0, 1.0], [uv_right, 0.5, 0.0, 1.0]),
            ([1.0, 1.0, 0.0, 1.0], [uv_right, 0.5, 0.0, 1.0]),
            ([-1.0, 1.0, 0.0, 1.0], [uv_left, 0.5, 0.0, 1.0]),
        ];
        let mut bytes = Vec::new();
        for (position, uv) in corners {
            for value in position.into_iter().chain(uv) {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
        }
        gxp.vertices = bytes.into();
        gxp.indices = [0u32, 1, 2, 0, 2, 3]
            .iter()
            .flat_map(|i| i.to_le_bytes())
            .collect::<Vec<_>>()
            .into();
        gxp.index_count = 6;
        gxp.textures = Arc::from([GxpTex {
            unit: 0,
            lod_bias: 0.0,
            tex: GxmTexture {
                key: 0x5eed,
                data_addr: 0x2000,
                width: 2,
                height: 1,
                faces: 1,
                rgba: Texels::ready(vec![255, 0, 0, 255, 0, 255, 0, 255]),
                texel: TexelSeam::Rgba8,
                base_format: 0,
                swizzle: 0,
                guest_bytes_unwritten: false,
                row_bytes: 8,
                min_filter_linear: false,
                mag_filter_linear: false,
                addr_mode_u: addr_mode,
                addr_mode_v: 2,
                lod_min: 0,
                gamma: false,
                levels: 1,
                mip_filter: 0,
                compressed: None,
                raw: None,
                planar_yuv: None,
            },
        }]);
        textured
    }

    /// A fullscreen quad sampling a cube map along `direction`,
    /// every face a solid colour in +X, -X, +Y, -Y, +Z, -Z
    /// order.
    fn cube_draw(direction: [f32; 3]) -> GxmDraw {
        let mut textured = textured_draw(2, 0.0, 0.0);
        let gxp = textured.gxp.as_mut().expect("gxp");
        gxp.fprog = cube_fragment().into();
        let corners: [[f32; 4]; 4] = [
            [-1.0, -1.0, 0.0, 1.0],
            [1.0, -1.0, 0.0, 1.0],
            [1.0, 1.0, 0.0, 1.0],
            [-1.0, 1.0, 0.0, 1.0],
        ];
        let mut bytes = Vec::new();
        for position in corners {
            for value in position
                .into_iter()
                .chain([direction[0], direction[1], direction[2], 1.0])
            {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
        }
        gxp.vertices = bytes.into();
        let faces: [[u8; 4]; 6] = [
            [255, 0, 0, 255],
            [0, 255, 0, 255],
            [0, 0, 255, 255],
            [255, 255, 0, 255],
            [0, 255, 255, 255],
            [255, 0, 255, 255],
        ];
        let tex = &mut Arc::make_mut(&mut gxp.textures)[0].tex;
        tex.width = 2;
        tex.height = 2;
        tex.faces = 6;
        tex.row_bytes = 8;
        tex.rgba = Texels::ready(
            faces
                .into_iter()
                .flat_map(|face| face.repeat(4))
                .collect(),
        );
        textured
    }

    fn draw(colour: [f32; 4]) -> GxmDraw {
        let stencil = [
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
        GxmDraw {
            space: DrawSpace::Ndc,
            vertices: Vec::new(),
            indices: Vec::new(),
            index_count: 0,
            texture: None,
            material: GxmMaterial::default(),
            opaque: true,
            exposure: 1.0,
            gxp: Some(GxpRecompile {
                vprog: vertex_program().into(),
                fprog: colour_fragment().into(),
                fprog_patched_vprog: Arc::from([]),
                vert_sa: vec![0u8; 128].into(),
                frag_sa: vec![0u8; 128].into(),
                frag_sa_addr: 0,
                mem_windows: Vec::new(),
                frag_mem_windows: Vec::new(),
                frag_store_windows: Vec::new(),
                vertices: vertices(colour).into(),
                vertex_stride: 32,
                attributes: Arc::from([
                    GxpAttr {
                        reg_index: 0,
                        offset: 0,
                        gxm_format: 9,
                        components: 4,
                    },
                    GxpAttr {
                        reg_index: 4,
                        offset: 16,
                        gxm_format: 9,
                        components: 4,
                    },
                ]),
                indices: [0u32, 1, 2]
                    .iter()
                    .flat_map(|i| i.to_le_bytes())
                    .collect::<Vec<_>>()
                    .into(),
                index_count: 3,
                index_u32: true,
                primitive: 0,
                textures: Arc::from([]),
                vertex_textures: Arc::from([]),
                depth_write: true,
                depth_func: 3 << 22,
                depth_bias: (0, 0),
                cull_mode: 0,
                fragment_program_enabled: true,
                fprog_header: 0,
                blend: false,
                blend_state: [15, 0, 0, 0, 0, 0, 0],
                viewport: [4.0, 4.0, 2.0, -2.0, 0.5, 0.5],
                viewport_enable: 0,
                stencil,
                two_sided: false,
            }),
            shader_only: true,
            region_clip: RegionClip {
                mode: RegionClip::NONE,
                rect: [0; 4],
            },
            viewport: [4.0, 4.0, 2.0, -2.0, 0.5, 0.5],
            viewport_enable: 0,
            stencil,
            two_sided: false,
        }
    }

    fn scene(draws: Vec<GxmDraw>) -> RenderScene {
        RenderScene {
            draws,
            target: Some(RttTarget {
                data_addr: 0x1000,
                width: 8,
                height: 4,
                format: 0,
                gamma: false,
                msaa_downscale: false,
                multisample: 0,
                stride_px: 8,
            }),
            depth_clear: 1.0,
            ..RenderScene::default()
        }
    }

    fn drawn(outcome: GxmSceneOutcome) -> Vec<u8> {
        match outcome {
            GxmSceneOutcome::Drawn(pixels) => pixels,
            GxmSceneOutcome::Ineligible(reason) => panic!("scene refused: {}", reason.as_str()),
        }
    }

    fn chain_drawn(outcome: GxmChainOutcome) -> Vec<GxmChainTarget> {
        match outcome {
            GxmChainOutcome::Drawn(targets) => targets,
            GxmChainOutcome::Ineligible(reason) => {
                panic!("chain refused: {}", reason.as_str())
            }
        }
    }

    fn texel(pixels: &[u8], x: usize, y: usize) -> [u8; 4] {
        let at = (y * 8 + x) * 4;
        pixels[at..at + 4].try_into().expect("texel")
    }

    /// The real loader, where the host has one: authored guest shader
    /// pairs draw through Vulkan pipelines, with depth, blend, cull,
    /// stencil, viewport, region clip, texture and SA uniforms each
    /// deciding a readback. Hosts without Vulkan skip.
    #[test]
    fn the_host_draws_guest_scenes_on_vulkan_pipelines() {
        let device = match Device::open() {
            Ok(device) => device,
            Err(VulkanError::LoaderUnavailable(why)) => {
                eprintln!("no usable Vulkan on this host - skipping: {why}");
                return;
            }
            Err(VulkanError::NoGraphicsDevice) => {
                eprintln!("Vulkan present but no graphics device - skipping");
                return;
            }
            Err(other) => panic!("Vulkan device open failed: {other}"),
        };
        let mut renderer = GxmSceneRenderer::new(&device);
        let clear = [0.0, 0.0, 0.0, 1.0];

        // A solid guest-shader triangle, then the same scene again:
        // the pipeline cache must not grow.
        let red = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
        let pixels = drawn(
            renderer
                .draw_scene(&device, &red, clear)
                .expect("red scene"),
        );
        assert!(pixels.chunks_exact(4).all(|t| t == [255, 0, 0, 255]));
        assert_eq!(renderer.cached_pipelines(), 1);
        let pixels = drawn(
            renderer
                .draw_scene(&device, &red, clear)
                .expect("red scene again"),
        );
        assert!(pixels.chunks_exact(4).all(|t| t == [255, 0, 0, 255]));
        assert_eq!(renderer.cached_pipelines(), 1);

        // Blend over the first draw at equal depth.
        let mut blended = draw([0.0, 1.0, 0.0, 0.5]);
        blended.gxp.as_mut().expect("gxp").blend_state = [15, 1, 1, 4, 5, 4, 5];
        let pixels = drawn(
            renderer
                .draw_scene(
                    &device,
                    &scene(vec![draw([1.0, 0.0, 0.0, 1.0]), blended]),
                    clear,
                )
                .expect("blend scene"),
        );
        assert_eq!(texel(&pixels, 0, 0), [128, 128, 0, 191]);

        // Cull: this winding is kept by guest CW and discarded by CCW.
        let mut cw = draw([1.0, 0.0, 0.0, 1.0]);
        cw.gxp.as_mut().expect("gxp").cull_mode = 1;
        let pixels = drawn(
            renderer
                .draw_scene(&device, &scene(vec![cw]), clear)
                .expect("cw scene"),
        );
        assert_eq!(texel(&pixels, 0, 0), [255, 0, 0, 255]);
        let mut ccw = draw([1.0, 0.0, 0.0, 1.0]);
        ccw.gxp.as_mut().expect("gxp").cull_mode = 2;
        let pixels = drawn(
            renderer
                .draw_scene(&device, &scene(vec![ccw]), clear)
                .expect("ccw scene"),
        );
        assert_eq!(texel(&pixels, 0, 0), [0, 0, 0, 255]);

        // Stencil: a masked-off NEVER draw replaces the reference,
        // then an EQUAL draw paints only where it landed.
        let mut mark = draw([1.0, 0.0, 0.0, 1.0]);
        {
            let gxp = mark.gxp.as_mut().expect("gxp");
            gxp.blend_state[0] = 0;
            gxp.depth_write = false;
            gxp.stencil = [0, 2, 0, 0, 0xff, 0xff, 1, 0, 2, 0, 0, 0xff, 0xff, 1];
        }
        let mut paint = draw([0.0, 1.0, 0.0, 1.0]);
        paint.gxp.as_mut().expect("gxp").stencil = [
            2 << 25,
            0,
            0,
            0,
            0xff,
            0xff,
            1,
            2 << 25,
            0,
            0,
            0,
            0xff,
            0xff,
            1,
        ];
        let pixels = drawn(
            renderer
                .draw_scene(&device, &scene(vec![mark, paint]), clear)
                .expect("stencil scene"),
        );
        assert_eq!(texel(&pixels, 0, 0), [0, 255, 0, 255]);

        // Viewport half width, then a region clip inside it.
        let mut half = draw([1.0, 0.0, 0.0, 1.0]);
        half.gxp.as_mut().expect("gxp").viewport = [2.0, 2.0, 2.0, -2.0, 0.5, 0.5];
        half.viewport = half.gxp.as_ref().expect("gxp").viewport;
        let pixels = drawn(
            renderer
                .draw_scene(&device, &scene(vec![half]), clear)
                .expect("half scene"),
        );
        assert_eq!(texel(&pixels, 0, 0), [255, 0, 0, 255]);
        assert_eq!(texel(&pixels, 7, 0), [0, 0, 0, 255]);
        let mut clipped = draw([1.0, 0.0, 0.0, 1.0]);
        clipped.region_clip = RegionClip {
            mode: RegionClip::INSIDE,
            rect: [0, 0, 1, 3],
        };
        let pixels = drawn(
            renderer
                .draw_scene(&device, &scene(vec![clipped]), clear)
                .expect("clipped scene"),
        );
        assert_eq!(texel(&pixels, 1, 0), [255, 0, 0, 255]);
        assert_eq!(texel(&pixels, 2, 0), [0, 0, 0, 255]);

        // SA uniforms: the fragment packs its SA colour.
        let (vprog, fprog) = uniform_pair();
        let mut uniform = draw([1.0, 0.0, 0.0, 1.0]);
        {
            let gxp = uniform.gxp.as_mut().expect("gxp");
            gxp.vprog = vprog.into();
            gxp.fprog = fprog.into();
            let mut sa = vec![0u8; 128];
            for (i, value) in [0.0f32, 1.0, 0.0, 1.0].into_iter().enumerate() {
                sa[64 + i * 4..68 + i * 4].copy_from_slice(&value.to_le_bytes());
            }
            gxp.vert_sa = sa.clone().into();
            gxp.frag_sa = sa.into();
        }
        let pixels = drawn(
            renderer
                .draw_scene(&device, &scene(vec![uniform]), clear)
                .expect("uniform scene"),
        );
        assert_eq!(texel(&pixels, 0, 0), [0, 255, 0, 255]);

        // A textured quad: left texel red, right texel green. The same
        // quad stretched past both edges separates repeat, clamp and
        // mirror address modes.
        let pixels = drawn(
            renderer
                .draw_scene(&device, &scene(vec![textured_draw(2, 0.25, 0.75)]), clear)
                .expect("textured scene"),
        );
        assert_eq!(texel(&pixels, 0, 0), [255, 0, 0, 255]);
        assert_eq!(texel(&pixels, 7, 0), [0, 255, 0, 255]);
        for (addr_mode, left, right) in [
            (0, [255, 0, 0, 255], [0, 255, 0, 255]),
            (2, [255, 0, 0, 255], [0, 255, 0, 255]),
            (1, [0, 255, 0, 255], [255, 0, 0, 255]),
        ] {
            let pixels = drawn(
                renderer
                    .draw_scene(
                        &device,
                        &scene(vec![textured_draw(addr_mode, -0.75, 1.75)]),
                        clear,
                    )
                    .expect("address mode scene"),
            );
            assert_eq!(texel(&pixels, 0, 0), left, "addr mode {addr_mode} left");
            assert_eq!(texel(&pixels, 7, 0), right, "addr mode {addr_mode} right");
        }

        // A minified mip-filtered texture samples the generated chain:
        // red, black, black, green in one pixel averages to a quarter
        // of each end colour, where the base level alone is black.
        let mut mip = textured_draw(2, 0.0, 1.0);
        {
            let gxp = mip.gxp.as_mut().expect("gxp");
            gxp.viewport = [0.5, 0.5, 0.5, -0.5, 0.5, 0.5];
            let tex = &mut Arc::make_mut(&mut gxp.textures)[0].tex;
            tex.width = 4;
            tex.rgba = Texels::ready(vec![
                255, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255, 0, 255, 0, 255,
            ]);
            tex.min_filter_linear = true;
            tex.levels = 3;
            tex.mip_filter = 1;
        }
        mip.viewport = mip.gxp.as_ref().expect("gxp").viewport;
        let pixels = drawn(
            renderer
                .draw_scene(&device, &scene(vec![mip]), clear)
                .expect("mip scene"),
        );
        assert_eq!(texel(&pixels, 0, 0), [64, 64, 0, 255]);

        // Orientation: a guest triangle in the top-left NDC quadrant
        // lands top-left under the ordinary negative yScale and
        // bottom-left when yScale is positive.
        let quadrant = [
            [-1.0, 1.0, 0.0, 1.0],
            [0.0, 1.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0, 1.0],
        ];
        let mut upright = draw([1.0, 0.0, 0.0, 1.0]);
        upright.gxp.as_mut().expect("gxp").vertices =
            vertices_at(quadrant, [1.0, 0.0, 0.0, 1.0]).into();
        let pixels = drawn(
            renderer
                .draw_scene(&device, &scene(vec![upright]), clear)
                .expect("upright scene"),
        );
        assert_eq!(texel(&pixels, 0, 0), [255, 0, 0, 255]);
        assert_eq!(texel(&pixels, 0, 3), [0, 0, 0, 255]);
        let mut flipped = draw([1.0, 0.0, 0.0, 1.0]);
        {
            let gxp = flipped.gxp.as_mut().expect("gxp");
            gxp.vertices = vertices_at(quadrant, [1.0, 0.0, 0.0, 1.0]).into();
            gxp.viewport = [4.0, 4.0, 2.0, 2.0, 0.5, 0.5];
        }
        flipped.viewport = flipped.gxp.as_ref().expect("gxp").viewport;
        let pixels = drawn(
            renderer
                .draw_scene(&device, &scene(vec![flipped]), clear)
                .expect("positive yScale scene"),
        );
        assert_eq!(texel(&pixels, 0, 0), [0, 0, 0, 255]);
        assert_eq!(texel(&pixels, 0, 3), [255, 0, 0, 255]);

        // A disabled viewport means window pixels, y down.
        let mut window = draw([1.0, 0.0, 0.0, 1.0]);
        {
            let gxp = window.gxp.as_mut().expect("gxp");
            gxp.vertices = vertices_at(
                [
                    [0.0, 0.0, 0.0, 1.0],
                    [8.0, 0.0, 0.0, 1.0],
                    [0.0, 4.0, 0.0, 1.0],
                ],
                [1.0, 0.0, 0.0, 1.0],
            )
            .into();
            gxp.viewport_enable = SCE_GXM_VIEWPORT_DISABLED;
        }
        window.viewport_enable = SCE_GXM_VIEWPORT_DISABLED;
        let pixels = drawn(
            renderer
                .draw_scene(&device, &scene(vec![window]), clear)
                .expect("window pixel scene"),
        );
        assert_eq!(texel(&pixels, 0, 0), [255, 0, 0, 255]);
        assert_eq!(texel(&pixels, 7, 0), [255, 0, 0, 255]);
        assert_eq!(texel(&pixels, 7, 3), [0, 0, 0, 255]);

        // Depth order both ways, and the colour mask's alpha-low-bit
        // order.
        let far = |colour: [f32; 4], z: f32| {
            let mut d = draw(colour);
            d.gxp.as_mut().expect("gxp").vertices = vertices_at(
                [
                    [-1.0, -1.0, z, 1.0],
                    [3.0, -1.0, z, 1.0],
                    [-1.0, 3.0, z, 1.0],
                ],
                colour,
            )
            .into();
            d
        };
        let pixels = drawn(
            renderer
                .draw_scene(
                    &device,
                    &scene(vec![
                        far([1.0, 0.0, 0.0, 1.0], 1.0),
                        far([0.0, 1.0, 0.0, 1.0], -1.0),
                    ]),
                    clear,
                )
                .expect("near over far scene"),
        );
        assert_eq!(texel(&pixels, 0, 0), [0, 255, 0, 255]);
        let pixels = drawn(
            renderer
                .draw_scene(
                    &device,
                    &scene(vec![
                        far([0.0, 1.0, 0.0, 1.0], -1.0),
                        far([1.0, 0.0, 0.0, 1.0], 1.0),
                    ]),
                    clear,
                )
                .expect("far behind near scene"),
        );
        assert_eq!(texel(&pixels, 0, 0), [0, 255, 0, 255]);
        let mut masked = draw([1.0, 1.0, 1.0, 0.0]);
        masked.gxp.as_mut().expect("gxp").blend_state[0] = 0x2;
        let pixels = drawn(
            renderer
                .draw_scene(&device, &scene(vec![masked]), [0.0, 0.0, 0.0, 1.0])
                .expect("colour mask scene"),
        );
        assert_eq!(texel(&pixels, 0, 0), [255, 0, 0, 255]);

        // The reversed winding swaps which cull mode keeps the draw.
        for (cull_mode, want) in [(1, [0, 0, 0, 255]), (2, [255, 0, 0, 255])] {
            let mut reversed = draw([1.0, 0.0, 0.0, 1.0]);
            {
                let gxp = reversed.gxp.as_mut().expect("gxp");
                gxp.cull_mode = cull_mode;
                gxp.indices = [0u32, 2, 1]
                    .iter()
                    .flat_map(|i| i.to_le_bytes())
                    .collect::<Vec<_>>()
                    .into();
            }
            let pixels = drawn(
                renderer
                    .draw_scene(&device, &scene(vec![reversed]), clear)
                    .expect("reversed winding scene"),
            );
            assert_eq!(texel(&pixels, 0, 0), want, "cull mode {cull_mode}");
        }

        // An empty scene is exactly its clear.
        let pixels = drawn(
            renderer
                .draw_scene(&device, &scene(vec![]), [1.0, 0.0, 0.0, 1.0])
                .expect("empty scene"),
        );
        assert!(pixels.chunks_exact(4).all(|t| t == [255, 0, 0, 255]));

        // Whole-scene refusals name their reason and draw nothing.
        let mut gamma = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
        gamma.target.as_mut().expect("target").gamma = true;
        assert_eq!(
            renderer
                .draw_scene(&device, &gamma, clear)
                .expect("gamma scene"),
            GxmSceneOutcome::Ineligible(IneligibleReason::TargetGamma)
        );
        let mut primitive = draw([1.0, 0.0, 0.0, 1.0]);
        primitive.gxp.as_mut().expect("gxp").primitive = 0x0400_0000;
        assert_eq!(
            renderer
                .draw_scene(&device, &scene(vec![primitive]), clear)
                .expect("primitive scene"),
            GxmSceneOutcome::Ineligible(IneligibleReason::Primitive)
        );
        let mut blend = draw([1.0, 0.0, 0.0, 1.0]);
        blend.gxp.as_mut().expect("gxp").blend_state = [15, 1, 1, 11, 5, 4, 5];
        assert_eq!(
            renderer
                .draw_scene(&device, &scene(vec![blend]), clear)
                .expect("blend scene"),
            GxmSceneOutcome::Ineligible(IneligibleReason::BlendState)
        );
        let mut index = draw([1.0, 0.0, 0.0, 1.0]);
        index.gxp.as_mut().expect("gxp").indices = [0u32, 1, 9]
            .iter()
            .flat_map(|i| i.to_le_bytes())
            .collect::<Vec<_>>()
            .into();
        assert_eq!(
            renderer
                .draw_scene(&device, &scene(vec![index]), clear)
                .expect("index scene"),
            GxmSceneOutcome::Ineligible(IneligibleReason::Index)
        );
        let mut no_target = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
        no_target.target = None;
        assert_eq!(
            renderer
                .draw_scene(&device, &no_target, clear)
                .expect("no target scene"),
            GxmSceneOutcome::Ineligible(IneligibleReason::NoTarget)
        );
        let mut msaa = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
        msaa.target.as_mut().expect("target").multisample = 2;
        assert_eq!(
            renderer
                .draw_scene(&device, &msaa, clear)
                .expect("msaa scene"),
            GxmSceneOutcome::Ineligible(IneligibleReason::TargetMsaa)
        );
        // A FORCE_LOAD naming no depth surface loads nothing and
        // starts cleared, as on the wgpu chain; it is not refused.
        let mut depth_load = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
        depth_load.zls_control = 0x2;
        let pixels = drawn(
            renderer
                .draw_scene(&device, &depth_load, clear)
                .expect("depth load scene"),
        );
        assert!(pixels.chunks_exact(4).all(|t| t == [255, 0, 0, 255]));
        let mut without_gxp = draw([1.0, 0.0, 0.0, 1.0]);
        without_gxp.gxp = None;
        assert_eq!(
            renderer
                .draw_scene(&device, &scene(vec![without_gxp]), clear)
                .expect("draw without gxp scene"),
            GxmSceneOutcome::Ineligible(IneligibleReason::DrawWithoutGxp)
        );
        // A zero-scale viewport is degenerate, never fullscreen.
        let mut zero_viewport = draw([1.0, 0.0, 0.0, 1.0]);
        zero_viewport.gxp.as_mut().expect("gxp").viewport = [4.0, 0.0, 2.0, -2.0, 0.5, 0.5];
        assert_eq!(
            renderer
                .draw_scene(&device, &scene(vec![zero_viewport]), clear)
                .expect("zero viewport scene"),
            GxmSceneOutcome::Ineligible(IneligibleReason::Viewport)
        );
        assert_eq!(
            renderer
                .draw_scene(&device, &scene(vec![textured_draw(5, 0.25, 0.75)]), clear)
                .expect("border sampler scene"),
            GxmSceneOutcome::Ineligible(IneligibleReason::SamplerState)
        );
        // A zero-index draw contributes nothing and is skipped, and a
        // scene whose draws all skip is exactly its clear even over a
        // gamma target.
        let mut zero_index = draw([1.0, 0.0, 0.0, 1.0]);
        zero_index.index_count = 0;
        zero_index.gxp.as_mut().expect("gxp").index_count = 0;
        let pixels = drawn(
            renderer
                .draw_scene(&device, &scene(vec![zero_index]), [0.0, 1.0, 0.0, 1.0])
                .expect("zero index scene"),
        );
        assert!(pixels.chunks_exact(4).all(|t| t == [0, 255, 0, 255]));
        let mut clipped = draw([1.0, 0.0, 0.0, 1.0]);
        clipped.region_clip = RegionClip {
            mode: 0x4000_0000,
            rect: [0, 0, 0, 0],
        };
        let mut gamma_clipped = scene(vec![clipped]);
        gamma_clipped.target.as_mut().expect("target").gamma = true;
        let pixels = drawn(
            renderer
                .draw_scene(&device, &gamma_clipped, [0.0, 0.0, 1.0, 1.0])
                .expect("all clipped scene"),
        );
        assert!(pixels.chunks_exact(4).all(|t| t == [0, 0, 255, 255]));

        // A chain: the first pass paints its target red, the second
        // samples that target by address - its guest bytes are stale
        // black, so red out proves the substitution.
        let mut composite = textured_draw(2, 0.25, 0.75);
        {
            let tex = &mut Arc::make_mut(
                &mut composite.gxp.as_mut().expect("gxp").textures,
            )[0]
                .tex;
            tex.data_addr = 0x1000;
            tex.width = 8;
            tex.height = 4;
            tex.rgba = Texels::ready(vec![0; 8 * 4 * 4]);
            tex.guest_bytes_unwritten = true;
        }
        let mut display = scene(vec![composite]);
        display.target.as_mut().expect("target").data_addr = 0x3000;
        match renderer
            .draw_chain(&device, &[red.clone(), display], clear, 0)
            .expect("chain")
        {
            GxmChainOutcome::Drawn(targets) => {
                assert_eq!(targets.len(), 2);
                assert_eq!(targets[0].data_addr, 0x1000);
                assert_eq!(targets[1].data_addr, 0x3000);
                assert!(
                    targets[1]
                        .rgba
                        .chunks_exact(4)
                        .all(|t| t == [255, 0, 0, 255]),
                    "composite sampled the rendered target, not stale bytes"
                );
            }
            GxmChainOutcome::Ineligible(reason) => {
                panic!("chain refused: {}", reason.as_str())
            }
        }
        // Composition: a second pass into the same target loads the
        // first pass's image. Its clipped green strip paints over
        // the red, the rest stays red rather than clearing, and a
        // strict LESS depth test at the first pass's own depth
        // still paints because depth clears per scene. A third
        // pass sampling the composed target sees both colours.
        let mut strip = draw([0.0, 1.0, 0.0, 1.0]);
        strip.region_clip = RegionClip {
            mode: RegionClip::INSIDE,
            rect: [0, 0, 1, 3],
        };
        strip.gxp.as_mut().expect("gxp").depth_func = 1 << 22;
        // A textured strip beside it, so the composition seed is
        // staged after texture bytes rather than at offset zero:
        // a seed copied from the wrong offset would load this
        // blue staging over the red the strip leaves alone.
        let mut blue = textured_draw(2, 0.0, 1.0);
        blue.region_clip = RegionClip {
            mode: RegionClip::INSIDE,
            rect: [2, 0, 3, 3],
        };
        {
            let tex = &mut Arc::make_mut(&mut blue.gxp.as_mut().expect("gxp").textures)[0].tex;
            tex.width = 8;
            tex.height = 4;
            tex.rgba = Texels::ready([0, 0, 255, 255].repeat(32));
            tex.row_bytes = 32;
        }
        let mut sample_composed = textured_draw(2, 0.0, 1.0);
        {
            let tex = &mut Arc::make_mut(
                &mut sample_composed.gxp.as_mut().expect("gxp").textures,
            )[0]
                .tex;
            tex.data_addr = 0x1000;
            tex.width = 8;
            tex.height = 4;
            tex.rgba = Texels::ready(vec![0; 8 * 4 * 4]);
            tex.guest_bytes_unwritten = true;
        }
        let mut display = scene(vec![sample_composed]);
        display.target.as_mut().expect("target").data_addr = 0x3000;
        match renderer
            .draw_chain(&device, &[red.clone(), scene(vec![strip, blue]), display], clear, 0)
            .expect("same target chain")
        {
            GxmChainOutcome::Drawn(targets) => {
                assert_eq!(targets.len(), 3);
                assert_eq!(targets[1].data_addr, 0x1000);
                assert_eq!(texel(&targets[1].rgba, 0, 0), [0, 255, 0, 255]);
                assert_eq!(texel(&targets[1].rgba, 2, 0), [0, 0, 255, 255]);
                assert_eq!(texel(&targets[1].rgba, 7, 0), [255, 0, 0, 255]);
                assert_eq!(texel(&targets[2].rgba, 0, 0), [0, 255, 0, 255]);
                assert_eq!(texel(&targets[2].rgba, 2, 0), [0, 0, 255, 255]);
                assert_eq!(texel(&targets[2].rgba, 7, 0), [255, 0, 0, 255]);
            }
            GxmChainOutcome::Ineligible(reason) => {
                panic!("same target chain refused: {}", reason.as_str())
            }
        }

        // Composition into the presented target itself: its first
        // pass clears to the frame clear, not transparent black,
        // so where neither strip paints the backdrop stands.
        let mut green_strip = draw([0.0, 1.0, 0.0, 1.0]);
        green_strip.region_clip = RegionClip {
            mode: RegionClip::INSIDE,
            rect: [0, 0, 1, 3],
        };
        let mut red_strip = draw([1.0, 0.0, 0.0, 1.0]);
        red_strip.region_clip = RegionClip {
            mode: RegionClip::INSIDE,
            rect: [2, 0, 3, 3],
        };
        match renderer
            .draw_chain(
                &device,
                &[scene(vec![green_strip]), scene(vec![red_strip])],
                [0.0, 0.0, 1.0, 1.0], 0)
            .expect("composed final target")
        {
            GxmChainOutcome::Drawn(targets) => {
                let last = targets.last().expect("targets");
                assert_eq!(texel(&last.rgba, 0, 0), [0, 255, 0, 255]);
                assert_eq!(texel(&last.rgba, 2, 0), [255, 0, 0, 255]);
                assert_eq!(texel(&last.rgba, 7, 0), [0, 0, 255, 255]);
            }
            GxmChainOutcome::Ineligible(reason) => {
                panic!("composed final target refused: {}", reason.as_str())
            }
        }

        // A refusal draws nothing and leaves the renderer usable.
        let pixels = drawn(
            renderer
                .draw_scene(&device, &red, clear)
                .expect("red scene after refusals"),
        );
        assert!(pixels.chunks_exact(4).all(|t| t == [255, 0, 0, 255]));

        // Depth-stencil retention, on a fresh renderer so no
        // earlier retained surface answers. A near red pass
        // FORCE_STOREs its depth; a far green pass into another
        // target FORCE_LOADs it under a strict LESS test, so the
        // green is occluded whole and the blue clear stands -
        // where a cleared depth would let it paint.
        let mut renderer = GxmSceneRenderer::new(&device);
        let blue = [0.0, 0.0, 1.0, 1.0];
        let mut store_scene = scene(vec![far([1.0, 0.0, 0.0, 1.0], -1.0)]);
        store_scene.depth_addr = 0x8000;
        store_scene.zls_control = 0x4;
        let load_scene = |target: u32, depth: u32| {
            let mut green = far([0.0, 1.0, 0.0, 1.0], 1.0);
            green.gxp.as_mut().expect("gxp").depth_func = 1 << 22;
            let mut load = scene(vec![green]);
            load.target.as_mut().expect("target").data_addr = target;
            load.depth_addr = depth;
            load.zls_control = 0x2;
            load
        };
        // Within one chain the staged store is already visible
        // to the load pass behind it.
        match renderer
            .draw_chain(
                &device,
                &[store_scene.clone(), load_scene(0x3000, 0x8000)],
                blue,
                0,
            )
            .expect("depth hand-off chain")
        {
            GxmChainOutcome::Drawn(targets) => {
                assert!(
                    targets[0]
                        .rgba
                        .chunks_exact(4)
                        .all(|t| t == [255, 0, 0, 255])
                );
                assert!(
                    targets[1]
                        .rgba
                        .chunks_exact(4)
                        .all(|t| t == [0, 0, 255, 255]),
                    "far pass occluded by the depth stored earlier in the chain"
                );
            }
            GxmChainOutcome::Ineligible(IneligibleReason::DepthLoad) => {
                eprintln!("depth format cannot transfer on this host - skipping");
                return;
            }
            GxmChainOutcome::Ineligible(reason) => {
                panic!("depth hand-off chain refused: {}", reason.as_str())
            }
        }
        // Across frames the committed store still occludes.
        let targets = chain_drawn(
            renderer
                .draw_chain(&device, &[load_scene(0x3000, 0x8000)], blue, 0)
                .expect("depth load next frame"),
        );
        assert!(
            targets[0]
                .rgba
                .chunks_exact(4)
                .all(|t| t == [0, 0, 255, 255]),
            "far pass occluded by the depth retained across frames"
        );
        // A load with nothing retained starts cleared and paints.
        let targets = chain_drawn(
            renderer
                .draw_chain(&device, &[load_scene(0x3000, 0x9000)], blue, 0)
                .expect("depth load with nothing saved"),
        );
        assert!(
            targets[0]
                .rgba
                .chunks_exact(4)
                .all(|t| t == [0, 255, 0, 255])
        );
        // A single scene commits its own store for the next.
        let mut single_store = store_scene.clone();
        single_store.depth_addr = 0x9000;
        drawn(
            renderer
                .draw_scene(&device, &single_store, clear)
                .expect("single store scene"),
        );
        let pixels = drawn(
            renderer
                .draw_scene(&device, &load_scene(0x3000, 0x9000), blue)
                .expect("single load scene"),
        );
        assert!(pixels.chunks_exact(4).all(|t| t == [0, 0, 255, 255]));
        // A split load surface loads from the stored address and
        // stores to its own, which the next load then reads.
        let mut split = load_scene(0x5000, 0xa000);
        split.depth_load_addr = 0x8000;
        split.zls_control = 0x2 | 0x4;
        let targets = chain_drawn(
            renderer
                .draw_chain(&device, &[split], blue, 0)
                .expect("split depth load"),
        );
        assert!(
            targets[0]
                .rgba
                .chunks_exact(4)
                .all(|t| t == [0, 0, 255, 255]),
            "split load occluded by the depth at its load address"
        );
        let targets = chain_drawn(
            renderer
                .draw_chain(&device, &[load_scene(0x5000, 0xa000)], blue, 0)
                .expect("load of the split store"),
        );
        assert!(
            targets[0]
                .rgba
                .chunks_exact(4)
                .all(|t| t == [0, 0, 255, 255])
        );
        // A refused chain naming the depth surface invalidates
        // the retained depth: the next load starts cleared.
        let mut gamma = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
        gamma.target.as_mut().expect("target").data_addr = 0x3000;
        gamma.target.as_mut().expect("target").gamma = true;
        gamma.depth_addr = 0x8000;
        assert_eq!(
            renderer
                .draw_chain(&device, &[gamma], blue, 0)
                .expect("refused chain"),
            GxmChainOutcome::Ineligible(IneligibleReason::TargetGamma)
        );
        let targets = chain_drawn(
            renderer
                .draw_chain(&device, &[load_scene(0x3000, 0x8000)], blue, 0)
                .expect("depth load after invalidation"),
        );
        assert!(
            targets[0]
                .rgba
                .chunks_exact(4)
                .all(|t| t == [0, 255, 0, 255]),
            "invalidated depth no longer occludes"
        );
        // A store staged in a chain that later refuses is
        // discarded, never committed.
        let mut staged_store = store_scene.clone();
        staged_store.depth_addr = 0xc000;
        let mut gamma = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
        gamma.target.as_mut().expect("target").data_addr = 0x3000;
        gamma.target.as_mut().expect("target").gamma = true;
        assert_eq!(
            renderer
                .draw_chain(&device, &[staged_store, gamma], blue, 0)
                .expect("chain refusing after a store"),
            GxmChainOutcome::Ineligible(IneligibleReason::TargetGamma)
        );
        let targets = chain_drawn(
            renderer
                .draw_chain(&device, &[load_scene(0x6000, 0xc000)], blue, 0)
                .expect("load after discarded store"),
        );
        assert!(
            targets[0]
                .rgba
                .chunks_exact(4)
                .all(|t| t == [0, 255, 0, 255]),
            "discarded pending store does not occlude"
        );

        // Depth sampling: a near strip leaves depth 0 on the
        // left half and the clear's 1 on the right, and a later
        // pass binding that plane as an F32 texture reads the
        // values back as colour - black where near, red where
        // cleared. The writer never FORCE_STOREs in the first
        // chain, so the surface is kept for the sample alone
        // and a reader alone next frame refuses; a FORCE_STORE
        // writer then makes the same reader draw across frames.
        'sampling: {
            let plane_reader = |addr: u32, base: u32, selector: u32, row: u32| {
                let mut bound = textured_draw(2, 0.0, 1.0);
                let tex = &mut Arc::make_mut(&mut bound.gxp.as_mut().expect("gxp").textures)[0].tex;
                tex.data_addr = addr;
                tex.width = 8;
                tex.height = 4;
                tex.rgba = Texels::ready(vec![0; 8 * 4 * 4]);
                tex.guest_bytes_unwritten = true;
                tex.base_format = base;
                tex.swizzle = selector << 12;
                tex.row_bytes = row;
                let mut reader = scene(vec![bound]);
                reader.target.as_mut().expect("target").data_addr = 0x3000;
                reader
            };
            let depth_writer = |zls: u32| {
                let mut strip = far([1.0, 0.0, 0.0, 1.0], -1.0);
                strip.region_clip = RegionClip {
                    mode: RegionClip::INSIDE,
                    rect: [0, 0, 3, 3],
                };
                let mut writer = scene(vec![strip]);
                writer.depth_addr = 0x4000;
                writer.stencil_addr = 0x5000;
                writer.zls_control = zls;
                writer
            };
            let sampled = |targets: &[GxmChainTarget]| {
                assert_eq!(texel(&targets[0].rgba, 0, 0), [0, 0, 0, 255]);
                assert_eq!(texel(&targets[0].rgba, 7, 0), [255, 0, 0, 255]);
            };
            match renderer
                .draw_chain(
                    &device,
                    &[depth_writer(0), plane_reader(0x4000, 0x12, 0, 32)],
                    clear,
                    0,
                )
                .expect("depth sampling chain")
            {
                GxmChainOutcome::Drawn(targets) => sampled(&targets[1..]),
                GxmChainOutcome::Ineligible(IneligibleReason::DepthLoad) => {
                    eprintln!("depth format cannot be sampled on this host - skipping");
                    break 'sampling;
                }
                GxmChainOutcome::Ineligible(reason) => {
                    panic!("depth sampling chain refused: {}", reason.as_str())
                }
            }
            // Kept for the sample alone: nothing committed, so
            // the reader alone refuses rather than reading a
            // surface no store named.
            assert_eq!(
                renderer
                    .draw_chain(&device, &[plane_reader(0x4000, 0x12, 0, 32)], clear, 0)
                    .expect("depth reader alone"),
                GxmChainOutcome::Ineligible(IneligibleReason::Texture)
            );
            chain_drawn(
                renderer
                    .draw_chain(&device, &[depth_writer(0x4)], clear, 0)
                    .expect("depth store for sampling"),
            );
            let targets = chain_drawn(
                renderer
                    .draw_chain(&device, &[plane_reader(0x4000, 0x12, 0, 32)], clear, 0)
                    .expect("depth reader across frames"),
            );
            sampled(&targets);
            // The stencil plane samples by its own address: a
            // masked-off NEVER draw replaces the reference with
            // 255, and a U8 binding reads it back white.
            let mut mark = draw([1.0, 0.0, 0.0, 1.0]);
            {
                let gxp = mark.gxp.as_mut().expect("gxp");
                gxp.blend_state[0] = 0;
                gxp.depth_write = false;
                gxp.stencil = [0, 2, 0, 0, 0xff, 0xff, 0xff, 0, 2, 0, 0, 0xff, 0xff, 0xff];
            }
            let mut mark_writer = scene(vec![mark]);
            mark_writer.depth_addr = 0x6000;
            mark_writer.stencil_addr = 0x6800;
            match renderer
                .draw_chain(
                    &device,
                    &[mark_writer, plane_reader(0x6800, 0x00, 5, 8)],
                    clear,
                    0,
                )
                .expect("stencil sampling chain")
            {
                GxmChainOutcome::Drawn(targets) => {
                    assert!(
                        targets[1]
                            .rgba
                            .chunks_exact(4)
                            .all(|t| t == [255, 255, 255, 255]),
                        "stencil plane reads back through its U8 binding"
                    );
                }
                GxmChainOutcome::Ineligible(IneligibleReason::StencilState) => {
                    eprintln!("no stencil attachment on this host - skipping stencil sample");
                    break 'sampling;
                }
                GxmChainOutcome::Ineligible(reason) => {
                    panic!("stencil sampling chain refused: {}", reason.as_str())
                }
            }
            // X8U24 reads both planes in one texel: DS order
            // puts the strip's depth in red and the marked
            // stencil in green.
            let mut strip = far([1.0, 0.0, 0.0, 1.0], -1.0);
            strip.region_clip = RegionClip {
                mode: RegionClip::INSIDE,
                rect: [0, 0, 3, 3],
            };
            let mut mark = draw([1.0, 0.0, 0.0, 1.0]);
            {
                let gxp = mark.gxp.as_mut().expect("gxp");
                gxp.blend_state[0] = 0;
                gxp.depth_write = false;
                gxp.stencil = [0, 2, 0, 0, 0xff, 0xff, 0xff, 0, 2, 0, 0, 0xff, 0xff, 0xff];
            }
            let mut combined = scene(vec![strip, mark]);
            combined.depth_addr = 0x8000;
            combined.stencil_addr = 0x8800;
            let targets = chain_drawn(
                renderer
                    .draw_chain(
                        &device,
                        &[combined, plane_reader(0x8000, 0x15, 1, 32)],
                        clear,
                        0,
                    )
                    .expect("combined depth-stencil sampling chain"),
            );
            assert_eq!(texel(&targets[1].rgba, 0, 0), [0, 255, 0, 255]);
            assert_eq!(texel(&targets[1].rgba, 7, 0), [255, 255, 0, 255]);
        }

        // An overlapping staged store retires the committed
        // surface it overwrote: the load behind it in the same
        // chain starts cleared and paints, never resurrecting
        // the near depth committed under the overlapped key.
        let mut near_store = store_scene.clone();
        near_store.target.as_mut().expect("target").data_addr = 0x18000;
        near_store.depth_addr = 0x10000;
        chain_drawn(
            renderer
                .draw_chain(&device, &[near_store], blue, 0)
                .expect("near depth store"),
        );
        let mut overlap_store = store_scene.clone();
        overlap_store.target.as_mut().expect("target").data_addr = 0x18800;
        overlap_store.depth_addr = 0x10040;
        let targets = chain_drawn(
            renderer
                .draw_chain(
                    &device,
                    &[overlap_store, load_scene(0x19000, 0x10000)],
                    blue,
                    0,
                )
                .expect("overlapping store then load"),
        );
        assert!(
            targets[1]
                .rgba
                .chunks_exact(4)
                .all(|t| t == [0, 255, 0, 255]),
            "load behind an overlapping store starts cleared"
        );
        // A colour pass over a retained depth surface retires
        // it within the chain and across frames: the load
        // behind it, and the next frame's, both paint.
        let mut near_store = store_scene.clone();
        near_store.target.as_mut().expect("target").data_addr = 0x19800;
        near_store.depth_addr = 0x11000;
        chain_drawn(
            renderer
                .draw_chain(&device, &[near_store], blue, 0)
                .expect("near depth store"),
        );
        let mut colour_over = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
        colour_over.target.as_mut().expect("target").data_addr = 0x11000;
        let targets = chain_drawn(
            renderer
                .draw_chain(
                    &device,
                    &[colour_over, load_scene(0x1a000, 0x11000)],
                    blue,
                    0,
                )
                .expect("colour over depth then load"),
        );
        assert!(
            targets[1]
                .rgba
                .chunks_exact(4)
                .all(|t| t == [0, 255, 0, 255]),
            "load behind a colour write over its surface starts cleared"
        );
        let targets = chain_drawn(
            renderer
                .draw_chain(&device, &[load_scene(0x1a000, 0x11000)], blue, 0)
                .expect("depth load after colour commit"),
        );
        assert!(
            targets[0]
                .rgba
                .chunks_exact(4)
                .all(|t| t == [0, 255, 0, 255]),
            "colour commit retired the depth it overwrote"
        );
        // A depth store over a colour target supersedes its
        // image: the composition behind it clears instead of
        // loading the red pass, and the next frame's first pass
        // clears too, the depth commit having retired the
        // colour recorded at the same commit.
        let mut red_target = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
        red_target.target.as_mut().expect("target").data_addr = 0x13000;
        let mut depth_over = store_scene.clone();
        depth_over.target.as_mut().expect("target").data_addr = 0x14000;
        depth_over.depth_addr = 0x13000;
        let strip = |rect: [u32; 4]| {
            let mut strip = draw([0.0, 1.0, 0.0, 1.0]);
            strip.region_clip = RegionClip {
                mode: RegionClip::INSIDE,
                rect,
            };
            let mut strip_scene = scene(vec![strip]);
            strip_scene.target.as_mut().expect("target").data_addr = 0x13000;
            strip_scene
        };
        let targets = chain_drawn(
            renderer
                .draw_chain(
                    &device,
                    &[red_target, depth_over, strip([0, 0, 1, 3])],
                    blue,
                    0,
                )
                .expect("depth over colour then composition"),
        );
        assert_eq!(texel(&targets[2].rgba, 0, 0), [0, 255, 0, 255]);
        assert_eq!(
            texel(&targets[2].rgba, 7, 0),
            [0, 0, 255, 255],
            "composition behind a depth store clears, not loads"
        );
        let targets = chain_drawn(
            renderer
                .draw_chain(&device, &[strip([7, 0, 8, 3])], blue, 0)
                .expect("first pass after depth commit"),
        );
        assert_eq!(
            texel(&targets[0].rgba, 0, 0),
            [0, 0, 255, 255],
            "depth commit retired the recorded colour"
        );
        assert_eq!(texel(&targets[0].rgba, 7, 0), [0, 255, 0, 255]);
        // A superseded image is not recorded even when a later
        // colour write retires the depth store that superseded
        // it before commit: the red target the overlapping store
        // replaced does not resurrect behind the colour pass
        // that killed the store, so its next first pass clears.
        let mut red_target = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
        red_target.target.as_mut().expect("target").data_addr = 0x20000;
        let mut depth_over = store_scene.clone();
        depth_over.target.as_mut().expect("target").data_addr = 0x21000;
        depth_over.depth_addr = 0x20040;
        let mut colour_over = scene(vec![draw([0.0, 1.0, 0.0, 1.0])]);
        colour_over.target.as_mut().expect("target").data_addr = 0x20080;
        chain_drawn(
            renderer
                .draw_chain(
                    &device,
                    &[red_target, depth_over, colour_over],
                    blue,
                    0,
                )
                .expect("superseded colour behind a retired store"),
        );
        let mut strip_scene = strip([7, 0, 8, 3]);
        strip_scene.target.as_mut().expect("target").data_addr = 0x20000;
        let targets = chain_drawn(
            renderer
                .draw_chain(&device, &[strip_scene], blue, 0)
                .expect("first pass after superseded colour"),
        );
        assert_eq!(
            texel(&targets[0].rgba, 0, 0),
            [0, 0, 255, 255],
            "superseded colour was not recorded at commit"
        );
        assert_eq!(texel(&targets[0].rgba, 7, 0), [0, 255, 0, 255]);
        // Empty and all-skipped scenes part ways exactly as on
        // the wgpu chain: an empty scene stores nothing, an
        // all-skipped scene loads and stores as named, and an
        // all-skipped store alone replaces the near depth with
        // its clear.
        let mut near_store = store_scene.clone();
        near_store.target.as_mut().expect("target").data_addr = 0x1b000;
        near_store.depth_addr = 0x16000;
        chain_drawn(
            renderer
                .draw_chain(&device, &[near_store], blue, 0)
                .expect("near depth store"),
        );
        let mut empty = scene(vec![]);
        empty.target.as_mut().expect("target").data_addr = 0x17000;
        empty.depth_addr = 0x16000;
        empty.zls_control = 0x4;
        let pixels = drawn(
            renderer
                .draw_scene(&device, &empty, blue)
                .expect("empty scene"),
        );
        assert!(pixels.chunks_exact(4).all(|t| t == [0, 0, 255, 255]));
        let targets = chain_drawn(
            renderer
                .draw_chain(&device, &[load_scene(0x17800, 0x16000)], blue, 0)
                .expect("depth load after empty scene"),
        );
        assert!(
            targets[0]
                .rgba
                .chunks_exact(4)
                .all(|t| t == [0, 0, 255, 255]),
            "an empty scene stored nothing over the near depth"
        );
        let skipped_scene = |zls_control: u32| {
            let mut zero = draw([1.0, 0.0, 0.0, 1.0]);
            zero.index_count = 0;
            zero.gxp.as_mut().expect("gxp").index_count = 0;
            let mut skipped = scene(vec![zero]);
            skipped.target.as_mut().expect("target").data_addr = 0x17000;
            skipped.depth_addr = 0x16000;
            skipped.zls_control = zls_control;
            skipped
        };
        let pixels = drawn(
            renderer
                .draw_scene(&device, &skipped_scene(0x2 | 0x4), blue)
                .expect("all-skipped load and store"),
        );
        assert!(pixels.chunks_exact(4).all(|t| t == [0, 0, 255, 255]));
        let targets = chain_drawn(
            renderer
                .draw_chain(&device, &[load_scene(0x17800, 0x16000)], blue, 0)
                .expect("depth load after all-skipped hand-off"),
        );
        assert!(
            targets[0]
                .rgba
                .chunks_exact(4)
                .all(|t| t == [0, 0, 255, 255]),
            "all-skipped load and store kept the near depth"
        );
        drawn(
            renderer
                .draw_scene(&device, &skipped_scene(0x4), blue)
                .expect("all-skipped store alone"),
        );
        let targets = chain_drawn(
            renderer
                .draw_chain(&device, &[load_scene(0x17800, 0x16000)], blue, 0)
                .expect("depth load after all-skipped store"),
        );
        assert!(
            targets[0]
                .rgba
                .chunks_exact(4)
                .all(|t| t == [0, 255, 0, 255]),
            "all-skipped store alone kept its cleared depth"
        );

        // Stencil rides the same retained image: a masked-off
        // NEVER draw replaces the reference and stores it, then
        // an EQUAL draw in another target paints only because
        // the stencil loaded; a different reference does not.
        let mut mark = draw([1.0, 0.0, 0.0, 1.0]);
        {
            let gxp = mark.gxp.as_mut().expect("gxp");
            gxp.blend_state[0] = 0;
            gxp.depth_write = false;
            gxp.stencil = [0, 2, 0, 0, 0xff, 0xff, 1, 0, 2, 0, 0, 0xff, 0xff, 1];
        }
        let mut mark_scene = scene(vec![mark]);
        mark_scene.depth_addr = 0xb000;
        mark_scene.zls_control = 0x4;
        let paint_scene = |target: u32, reference: u32| {
            let mut paint = draw([0.0, 1.0, 0.0, 1.0]);
            let gxp = paint.gxp.as_mut().expect("gxp");
            gxp.depth_write = false;
            gxp.stencil = [
                2 << 25,
                0,
                0,
                0,
                0xff,
                0xff,
                reference,
                2 << 25,
                0,
                0,
                0,
                0xff,
                0xff,
                reference,
            ];
            let mut paint = scene(vec![paint]);
            paint.target.as_mut().expect("target").data_addr = target;
            paint.depth_addr = 0xb000;
            paint.zls_control = 0x2;
            paint
        };
        match renderer
            .draw_chain(&device, &[mark_scene, paint_scene(0x7000, 1)], blue, 0)
            .expect("stencil hand-off chain")
        {
            GxmChainOutcome::Drawn(targets) => {
                assert!(
                    targets[1]
                        .rgba
                        .chunks_exact(4)
                        .all(|t| t == [0, 255, 0, 255]),
                    "stencil loaded from the stored surface paints"
                );
                let targets = chain_drawn(
                    renderer
                        .draw_chain(&device, &[paint_scene(0x7800, 2)], blue, 0)
                        .expect("stencil mismatch load"),
                );
                assert!(
                    targets[0]
                        .rgba
                        .chunks_exact(4)
                        .all(|t| t == [0, 0, 255, 255]),
                    "a different stencil reference does not paint"
                );
            }
            GxmChainOutcome::Ineligible(IneligibleReason::StencilState) => {
                eprintln!("no stencil attachment on this host - skipping stencil");
            }
            GxmChainOutcome::Ineligible(reason) => {
                panic!("stencil hand-off chain refused: {}", reason.as_str())
            }
        }
    }
}
