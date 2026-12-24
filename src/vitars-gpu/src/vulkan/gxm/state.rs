//! Scene state the direct Vulkan GXM renderer plans against:
//! pipeline and sampler cache keys, planned draws and textures,
//! retained colour and depth-stencil surfaces, and the pure
//! helpers that judge guest state before any Vulkan object for
//! a scene exists. The renderer itself lives in the parent
//! module; everything here is visible to it alone.

use super::*;

/// The sample count one target rasterises at, or `None` when its
/// multisample state has no exact spelling here. The guest mode
/// is the native decision - 0 = NONE, 1 = 2X, 2 = 4X, exactly,
/// where the wgpu path can only build 4 - and the anti-aliasing
/// setting may force one sample or a count of its own. A forced
/// count never replaces the guest's on a surface storing raw
/// samples: its stored extent is that count's sample grid, so
/// the decision itself lives in `MsaaMode::samples`, shared with
/// the wgpu path, and this is its Vulkan spelling.
pub(super) fn target_sample_count(
    multisample: u32,
    msaa_downscale: bool,
    mode: vitars_platform::knobs::MsaaMode,
) -> Option<u32> {
    mode.samples(multisample, msaa_downscale)
}

/// One sample count as its Vulkan flag. Only the counts
/// [`target_sample_count`] names reach here.
pub(super) fn sample_flags(samples: u32) -> vk::SampleCountFlags {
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
pub(super) fn compare_op(code: u32) -> vk::CompareOp {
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

/// Whether a draw's depth state needs the depth test
/// itself: a write lands only through a passing test,
/// and every function but ALWAYS can reject. ALWAYS
/// with no write passes every fragment and stores
/// nothing, so the pipeline disables the test whole:
/// the stencil test beside it is independent, and a
/// fragment depth output has no reader left. The
/// pipeline key already carries both fields, so no
/// key splits on the spelling.
pub(super) fn depth_test_needed(depth_func: u32, depth_write: bool) -> bool {
    depth_write || (depth_func >> 22) & 0x7 != 7
}

pub(super) fn stencil_op(code: u32) -> vk::StencilOp {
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
pub(super) fn blend_factor(code: u8) -> Option<vk::BlendFactor> {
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
pub(super) fn blend_component(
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
pub(super) fn colour_write_mask(mask: u8, fragment_enabled: bool) -> vk::ColorComponentFlags {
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

/// The write mask for a single-channel ALPHA target: the
/// stored alpha lives in the host's red channel, and the
/// guest writes it only where its alpha write bit (bit 0,
/// as `colour_write_mask` spells it) is set.
pub(super) fn alpha_single_write_mask(
    mask: u8,
    fragment_enabled: bool,
) -> vk::ColorComponentFlags {
    if colour_write_mask(mask, fragment_enabled).contains(vk::ColorComponentFlags::A) {
        vk::ColorComponentFlags::R
    } else {
        vk::ColorComponentFlags::empty()
    }
}

/// Which guest blend equations a pipeline actually blends
/// with, `(colour, alpha)`: neither where a dual-source or
/// recovered dest blend replaces both, blending is
/// disabled on a raw64 target, or no channel is written
/// (mask 0, or the fragment program disabled); the alpha
/// equation alone on an alpha-single target, whose stored
/// channel it blends; and otherwise each equation only
/// where its channels are written. An equation outside
/// this is never evaluated, so an unspellable factor in
/// it - factor 11 - refuses nothing.
#[allow(clippy::too_many_arguments)]
pub(super) fn guest_blend_equations_used(
    mask: u8,
    fragment_enabled: bool,
    raw64: bool,
    alpha_single: bool,
    dual_source: bool,
    dest_blend: bool,
) -> (bool, bool) {
    if raw64 || dual_source || dest_blend {
        return (false, false);
    }
    if alpha_single {
        return (
            false,
            !alpha_single_write_mask(mask, fragment_enabled).is_empty(),
        );
    }
    let written = colour_write_mask(mask, fragment_enabled);
    let colour = written.contains(vk::ColorComponentFlags::R)
        || written.contains(vk::ColorComponentFlags::G)
        || written.contains(vk::ColorComponentFlags::B);
    (colour, written.contains(vk::ColorComponentFlags::A))
}

/// Whether every guest blend equation the pipeline blends
/// with (see [`guest_blend_equations_used`]) has an exact
/// Vulkan spelling.
#[allow(clippy::too_many_arguments)]
pub(super) fn guest_blend_state_spellable(
    blend_state: [u8; 7],
    fragment_enabled: bool,
    raw64: bool,
    alpha_single: bool,
    dual_source: bool,
    dest_blend: bool,
) -> bool {
    let (colour_used, alpha_used) = guest_blend_equations_used(
        blend_state[0],
        fragment_enabled,
        raw64,
        alpha_single,
        dual_source,
        dest_blend,
    );
    (!colour_used || blend_component(blend_state[1], blend_state[3], blend_state[4]).is_some())
        && (!alpha_used
            || blend_component(blend_state[2], blend_state[5], blend_state[6]).is_some())
}

/// The guest cull mode as Vulkan cull flags, against
/// `FrontFace::COUNTER_CLOCKWISE` (see the pipeline creation for why that
/// front-face choice keeps this mapping, the stencil faces and the
/// shader's `front_facing` in the wgpu renderer's measured sense):
/// guest CW discards the back face, guest CCW the front. An unknown
/// mode refuses rather than drawing both windings.
pub(super) fn cull_flags(mode: u32) -> Option<vk::CullModeFlags> {
    Some(match mode {
        0 => vk::CullModeFlags::NONE,
        1 => vk::CullModeFlags::BACK,
        2 => vk::CullModeFlags::FRONT,
        _ => return None,
    })
}

/// The cull mode a draw actually rasterises under, as
/// the software rasteriser spells it: only an MVP-space
/// draw has a meaningful facing, so only it culls. A
/// fullscreen or 2D draw's winding is
/// submission-defined, and the sticky guest mode a
/// geometry pass left set must not cull the quad a
/// post pass draws with it.
pub(super) fn effective_cull_mode(space: &DrawSpace, mode: u32) -> u32 {
    if matches!(space, DrawSpace::Mvp(_)) {
        mode
    } else {
        0
    }
}

/// One guest texture address mode as a Vulkan address mode.
/// Full-border clamp (5) reads the border colour outside the
/// texture - transparent black, as the sampler spells it -
/// where clamp-to-edge would smear the edge texel across a
/// projected lookup's outside. Ignore-border clamp (6) is
/// clamp-to-edge by name. Half-border clamp (7) has no
/// Vulkan spelling: its outside is half border, half edge
/// under linear filtering, so it keeps clamp-to-edge and
/// stays counted as silent state. Past the guest's eight
/// modes there is no spelling.
pub(super) fn address_mode(mode: u32) -> Option<vk::SamplerAddressMode> {
    Some(match mode {
        0 | 4 => vk::SamplerAddressMode::REPEAT,
        1 => vk::SamplerAddressMode::MIRRORED_REPEAT,
        2 | 6 | 7 => vk::SamplerAddressMode::CLAMP_TO_EDGE,
        3 => vk::SamplerAddressMode::MIRROR_CLAMP_TO_EDGE,
        5 => vk::SamplerAddressMode::CLAMP_TO_BORDER,
        _ => return None,
    })
}

/// Whether raw stencil words are the guest default (always, keep), so
/// they need no stencil attachment to be reproduced.
pub(super) fn stencil_is_default(words: &[u32; 14], two_sided: bool) -> bool {
    let face = |o: usize| {
        (words[o] >> 25) & 0x7 == 7 && words[o + 1..o + 4].iter().all(|op| op & 0x7 == 0)
    };
    face(0) && (!two_sided || face(7))
}

pub(super) fn stencil_face(words: &[u32; 14], offset: usize) -> vk::StencilOpState {
    vk::StencilOpState::default()
        .fail_op(stencil_op(words[offset + 1]))
        .pass_op(stencil_op(words[offset + 3]))
        .depth_fail_op(stencil_op(words[offset + 2]))
        .compare_op(compare_op(words[offset] >> 25))
        .compare_mask(words[offset + 4] & 0xff)
        .write_mask(words[offset + 5] & 0xff)
        .reference(words[offset + 6] & 0xff)
}

/// The depth format a GXM scene attachment takes. Where
/// guest stencil state must have somewhere to land, a
/// stencil-capable format comes first, unlike the
/// presentation quad. Where nothing in the scene touches
/// stencil - the caller judges that whole - float depth
/// alone comes first: its depth values are the
/// depth-stencil format's own, at half the texel, and no
/// stencil plane is loaded, tested, written or stored.
pub(super) fn choose_gxm_depth_format(
    offered: &[(vk::Format, vk::FormatFeatureFlags)],
    stencil_needed: bool,
) -> Option<vk::Format> {
    const PREFERRED: [vk::Format; 4] = [
        vk::Format::D32_SFLOAT_S8_UINT,
        vk::Format::D24_UNORM_S8_UINT,
        vk::Format::D32_SFLOAT,
        vk::Format::D16_UNORM,
    ];
    const STENCIL_FREE: [vk::Format; 4] = [
        vk::Format::D32_SFLOAT,
        vk::Format::D32_SFLOAT_S8_UINT,
        vk::Format::D24_UNORM_S8_UINT,
        vk::Format::D16_UNORM,
    ];
    let preferred = if stencil_needed {
        PREFERRED
    } else {
        STENCIL_FREE
    };
    preferred.into_iter().find(|format| {
        offered.iter().any(|(candidate, features)| {
            candidate == format
                && features.contains(vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT)
        })
    })
}

pub(super) fn depth_aspect(format: vk::Format) -> vk::ImageAspectFlags {
    if matches!(
        format,
        vk::Format::D32_SFLOAT_S8_UINT | vk::Format::D24_UNORM_S8_UINT
    ) {
        vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL
    } else {
        vk::ImageAspectFlags::DEPTH
    }
}

pub(super) fn has_stencil(format: vk::Format) -> bool {
    depth_aspect(format).contains(vk::ImageAspectFlags::STENCIL)
}

/// Whole-surface depth-stencil copy regions: one per aspect,
/// because a copy region names a single aspect even when the
/// format carries both.
pub(super) fn depth_copy_regions(
    format: vk::Format,
    width: u32,
    height: u32,
) -> Vec<vk::ImageCopy> {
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
pub(super) fn diagnostic_knob_set() -> bool {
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

/// Identity of one shader pair plus the fixed-function state the
/// published pair key folds in, for memoising that key. The entry keeps
/// both blob `Arc`s, which is what makes the pointers safe to identify
/// them by.
#[derive(PartialEq, Eq, Hash)]
pub(super) struct PairIdentity {
    pub(super) vptr: usize,
    pub(super) vlen: usize,
    pub(super) fptr: usize,
    pub(super) flen: usize,
    pub(super) pptr: usize,
    pub(super) plen: usize,
    pub(super) blend: [u8; 7],
    pub(super) depth_write: bool,
    pub(super) depth_func: u32,
    pub(super) depth_bias: (i32, i32),
    pub(super) fragment_program_enabled: bool,
    pub(super) dual_source: bool,
}

/// The published pair key: FNV-1a over both containers, the patched
/// container, the blend equation and the depth state. The same value
/// the wgpu path names pairs by in every diagnostic.
pub(super) fn pair_key_value(gxp: &GxpRecompile, dual_source: bool) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let depth = [
        gxp.depth_write as u8,
        (gxp.depth_func >> 22) as u8 & 0x7,
        gxp.fragment_program_enabled as u8,
        dual_source as u8,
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
pub(super) struct ClipVerdict {
    pub(super) mode: NegW,
    pub(super) by_key: HashMap<u64, Option<ClipStats>>,
    pub(super) retry: HashMap<u64, u32>,
    pub(super) by_target: HashMap<(u32, u32, u32), (bool, (f32, f32))>,
    pub(super) pair_keys: HashMap<PairIdentity, (u64, Arc<[u8]>, Arc<[u8]>, Arc<[u8]>)>,
}

impl ClipVerdict {
    pub(super) fn new() -> Self {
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

    pub(super) fn pair_key(&mut self, gxp: &GxpRecompile, dual_source: bool) -> u64 {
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
            dual_source,
        };
        if let Some((key, _, _, _)) = self.pair_keys.get(&id) {
            return *key;
        }
        if self.pair_keys.len() >= 4096 {
            self.pair_keys.clear();
        }
        let key = pair_key_value(gxp, dual_source);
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
    pub(super) fn pair_takes(&self, key: u64) -> bool {
        match self.by_key.get(&key) {
            Some(Some(stats)) => stats.depth_fit.is_some() || stats.in_front == 0,
            _ => true,
        }
    }

    /// Decide this pass's verdict and depth fit.
    pub(super) fn decide(&mut self, scene: &RenderScene) -> (bool, (f32, f32)) {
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
            let key = self.pair_key(gxp, draw_dual_source(gxp));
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
/// The attachment one guest colour surface rasterises into, as
/// the wgpu chain holds it: ordinary and packed 32-bit-or-narrower
/// surfaces as RGBA8 (sRGB when gamma writes are asked for),
/// float surfaces as RGBA16F so values above one survive, and
/// the 64-bit pair as raw register words. Readback bytes are
/// this attachment's own, which is what a later reinterpreted
/// sample names.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum ColourKind {
    Unorm8,
    Srgb8,
    Float16,
    Raw64,
}

impl ColourKind {
    pub(super) fn of(target: &RttTarget) -> Self {
        if vitars_platform::gpu::raw64_color_format(target.format) {
            Self::Raw64
        } else if vitars_platform::gpu::float_color_format(target.format) {
            Self::Float16
        } else if target.gamma {
            Self::Srgb8
        } else {
            Self::Unorm8
        }
    }
    pub(super) fn format(self) -> vk::Format {
        match self {
            Self::Unorm8 => vk::Format::R8G8B8A8_UNORM,
            Self::Srgb8 => vk::Format::R8G8B8A8_SRGB,
            Self::Float16 => vk::Format::R16G16B16A16_SFLOAT,
            Self::Raw64 => vk::Format::R32G32_UINT,
        }
    }
    pub(super) fn bytes_per_texel(self) -> usize {
        match self {
            Self::Unorm8 | Self::Srgb8 => 4,
            Self::Float16 | Self::Raw64 => 8,
        }
    }
    /// Bytes the tight readback of a `width` x `height`
    /// attachment of this kind occupies: eight a texel for
    /// the float and raw64 kinds, four for the byte kinds.
    pub(super) fn readback_size(self, width: u32, height: u32) -> u64 {
        (width as u64)
            .saturating_mul(height as u64)
            .saturating_mul(self.bytes_per_texel() as u64)
    }
    /// The clear value as this kind's attachment must be
    /// told it, from the colour the caller wants stored. A
    /// clear into an sRGB attachment is encoded on store,
    /// so a gamma target is handed the linear value whose
    /// encoding is the wanted colour; alpha is never
    /// gamma-coded. Other kinds store the value as given.
    pub(super) fn clear_value(self, clear: [f32; 4]) -> [f32; 4] {
        if self != Self::Srgb8 {
            return clear;
        }
        let decode = |v: f32| {
            let v = v.clamp(0.0, 1.0);
            if v <= 0.04045 {
                v / 12.92
            } else {
                ((v + 0.055) / 1.055).powf(2.4)
            }
        };
        [decode(clear[0]), decode(clear[1]), decode(clear[2]), clear[3]]
    }
    pub(super) fn alpha_single(self, target: &RttTarget) -> bool {
        self == Self::Unorm8 && crate::gpu_state::alpha_single_color_format(target.format)
    }
}

/// Per-draw plan buffers kept for reuse: a pipeline-cache
/// hit frees the key's three lists and the draw's guest and
/// layout lists, so the next draw refills the same
/// allocations instead of allocating its own. Contents are
/// cleared on return; capacity alone carries over.
#[derive(Default)]
pub(super) struct PlanSpares {
    pub(super) vertex_layout: Vec<(u32, u32, vk::Format)>,
    pub(super) sampler_units: Vec<u8>,
    pub(super) vertex_sampler_units: Vec<u8>,
    pub(super) guest_attrs: Vec<GuestAttr>,
    pub(super) packed: Vec<PackedAttr>,
    pub(super) layout_key: LayoutKey,
    /// Scene-level plan buffers: the arena and staging
    /// byte lists, the draw and texture lists and the
    /// geometry dedup map, returned after submission so
    /// the next scene refills the same allocations
    /// instead of allocating its own each scene.
    pub(super) arena: Vec<u8>,
    pub(super) staging: Vec<u8>,
    pub(super) staging_writes: Vec<StagingWrite>,
    pub(super) draws: Vec<PlannedDraw>,
    pub(super) textures: Vec<PlannedTexture>,
    pub(super) geometry: HashMap<(usize, usize), (Arc<[u8]>, u64)>,
    /// The scene dynamic-geometry dedup maps, returned
    /// cleared with the geometry map.
    pub(super) dynamic_packed: HashMap<RepackKey, (Arc<[u8]>, u64)>,
    pub(super) dynamic_clamped: HashMap<ClampKey, (Arc<[u8]>, u64, bool)>,
    /// The scene SA-bank arena dedup map, returned cleared
    /// with the geometry map.
    pub(super) sa_banks: HashMap<(usize, usize), (Arc<[u8]>, u64)>,
    /// The scene window and depth dedup maps, returned
    /// cleared with the geometry map; the window bucket
    /// lists pool beside their map.
    pub(super) window_blocks: HashMap<u64, Vec<WindowPlacement>>,
    pub(super) window_buckets: Vec<Vec<WindowPlacement>>,
    pub(super) depth_blocks: HashMap<DepthBlockKey, u64>,
    /// The scene texture dedup indexes, returned cleared
    /// after planning so their maps refill instead of
    /// reallocating a scene.
    pub(super) dedup: TextureDedup,
}

impl PlanSpares {
    /// Take back a key the pipeline cache did not keep,
    /// cleared for the next draw.
    pub(super) fn absorb_key(&mut self, key: PipelineKey) {
        let PipelineKey {
            mut vertex_layout,
            mut sampler_units,
            mut vertex_sampler_units,
            ..
        } = key;
        vertex_layout.clear();
        sampler_units.clear();
        vertex_sampler_units.clear();
        // Keep the larger allocation where a spare stands.
        if vertex_layout.capacity() >= self.vertex_layout.capacity() {
            self.vertex_layout = vertex_layout;
        }
        if sampler_units.capacity() >= self.sampler_units.capacity() {
            self.sampler_units = sampler_units;
        }
        if vertex_sampler_units.capacity() >= self.vertex_sampler_units.capacity() {
            self.vertex_sampler_units = vertex_sampler_units;
        }
    }

    /// Take back a submitted scene's plan buffers,
    /// cleared for the next scene. The larger allocation
    /// stands where a spare already holds one, so a
    /// small scene never shrinks the next large one.
    pub(super) fn absorb_scene(&mut self, planned: &mut PlannedScene) {
        let mut arena = std::mem::take(&mut planned.arena);
        arena.clear();
        if arena.capacity() >= self.arena.capacity() {
            self.arena = arena;
        }
        let mut staging = std::mem::take(&mut planned.staging);
        staging.clear();
        if staging.capacity() >= self.staging.capacity() {
            self.staging = staging;
        }
        planned.staging_len = 0;
        let mut staging_writes = std::mem::take(&mut planned.staging_writes);
        staging_writes.clear();
        if staging_writes.capacity() >= self.staging_writes.capacity() {
            self.staging_writes = staging_writes;
        }
        let mut draws = std::mem::take(&mut planned.draws);
        draws.clear();
        if draws.capacity() >= self.draws.capacity() {
            self.draws = draws;
        }
        let mut textures = std::mem::take(&mut planned.textures);
        textures.clear();
        if textures.capacity() >= self.textures.capacity() {
            self.textures = textures;
        }
        let mut geometry = std::mem::take(&mut planned.geometry);
        geometry.clear();
        if geometry.capacity() >= self.geometry.capacity() {
            self.geometry = geometry;
        }
        let mut dynamic_packed = std::mem::take(&mut planned.dynamic_packed);
        dynamic_packed.clear();
        if dynamic_packed.capacity() >= self.dynamic_packed.capacity() {
            self.dynamic_packed = dynamic_packed;
        }
        let mut dynamic_clamped = std::mem::take(&mut planned.dynamic_clamped);
        dynamic_clamped.clear();
        if dynamic_clamped.capacity() >= self.dynamic_clamped.capacity() {
            self.dynamic_clamped = dynamic_clamped;
        }
        let mut sa_banks = std::mem::take(&mut planned.sa_banks);
        sa_banks.clear();
        if sa_banks.capacity() >= self.sa_banks.capacity() {
            self.sa_banks = sa_banks;
        }
        let mut window_blocks = std::mem::take(&mut planned.window_blocks);
        for (_, mut bucket) in window_blocks.drain() {
            bucket.clear();
            self.window_buckets.push(bucket);
        }
        if window_blocks.capacity() >= self.window_blocks.capacity() {
            self.window_blocks = window_blocks;
        }
        let mut window_buckets = std::mem::take(&mut planned.window_buckets);
        self.window_buckets.append(&mut window_buckets);
        let mut depth_blocks = std::mem::take(&mut planned.depth_blocks);
        depth_blocks.clear();
        if depth_blocks.capacity() >= self.depth_blocks.capacity() {
            self.depth_blocks = depth_blocks;
        }
    }
}

pub(super) struct PipelineKey {
    pub(super) vprog: Arc<[u8]>,
    pub(super) fprog: Arc<[u8]>,
    pub(super) patched: Arc<[u8]>,
    pub(super) colour_masked_off: bool,
    /// How the guest layout changed the linked module -
    /// integer-typed inputs and baked surplus lanes,
    /// folded as the wgpu chain folds it. The programs
    /// alone do not name the module once the link is
    /// told the layout, so the key carries the fold:
    /// two layouts over one pair whose modules differ
    /// never share a pipeline, and layouts the link
    /// spelled alike still do.
    pub(super) attr_interface: u64,
    /// `(location, offset, format)` per linked
    /// attribute, in location order.
    pub(super) vertex_layout: Vec<(u32, u32, vk::Format)>,
    pub(super) sampler_units: Vec<u8>,
    /// Vertex sampler units, bound in set 2 after the fragment
    /// pairs as the linked module declares them.
    pub(super) vertex_sampler_units: Vec<u8>,
    /// Each stage's memory-window binding: `None` for no window,
    /// else whether it binds as storage rather than uniform.
    pub(super) mem_windows: [Option<bool>; 2],
    pub(super) vsa_lanes: u32,
    pub(super) fsa_lanes: u32,
    pub(super) blend_state: [u8; 7],
    pub(super) fragment_program_enabled: bool,
    pub(super) depth_write: bool,
    pub(super) depth_func: u32,
    pub(super) depth_bias: (i32, i32),
    pub(super) cull_mode: u32,
    pub(super) stencil: [u32; 14],
    pub(super) two_sided: bool,
    pub(super) depth_format: vk::Format,
    pub(super) colour: ColourKind,
    pub(super) alpha_single: bool,
    /// The fragment declares the destination texture at set 3
    /// binding 1, so the layout carries it.
    pub(super) needs_dest: bool,
    /// The scene serves destination reads through the colour
    /// attachment itself as an input attachment, so its
    /// pipelines are built against that pass variant and a
    /// destination reader's shader reads in place.
    pub(super) dest_input: bool,
    /// The fragment emits a second blend source, so the
    /// pipeline blends `G + dst * F` in the ROP.
    pub(super) dual_source: bool,
    /// An ALU blend recovered as pipeline state, overriding
    /// the guest blend info in the pipeline.
    pub(super) dest_blend: Option<vitars_shader::module::DestBlend>,
    /// The guest primitive, for the pipeline topology.
    pub(super) primitive: u32,
    /// The attachments' sample count: the pipeline's multisample
    /// state and its render pass must agree on it exactly.
    pub(super) samples: u32,
    /// The device clamps window depth in the rasteriser, so
    /// the pipeline enables depth clamping and the shader
    /// carries no per-vertex clamp. In the key because a
    /// renderer reused across devices must never serve a
    /// pipeline built for the other capability.
    pub(super) depth_clamp: bool,
    /// The pass has no colour attachment: the pipeline
    /// carries no blend attachment and its fragment
    /// colour output is discarded by the render pass.
    pub(super) depth_only: bool,
    /// The pass has no depth attachment: no draw tests
    /// or writes depth or stencil, so the pipeline is
    /// built against the depthless pass spelling and
    /// never shares with a depth-carrying one.
    pub(super) depthless: bool,
}

impl PartialEq for PipelineKey {
    fn eq(&self, other: &Self) -> bool {
        // Cheap fields first, blobs last by identity before
        // content: the cache scan runs per draw, and the
        // derived order compared kilobytes of shader container
        // against every cached pipeline before any scalar
        // could refuse the match. The same program reaches
        // every draw as the one shared `Arc`, so identity is
        // the common proof; content still decides otherwise.
        let blob = |a: &Arc<[u8]>, b: &Arc<[u8]>| Arc::ptr_eq(a, b) || a == b;
        self.colour_masked_off == other.colour_masked_off
            && self.attr_interface == other.attr_interface
            && self.vertex_layout == other.vertex_layout
            && self.sampler_units == other.sampler_units
            && self.vertex_sampler_units == other.vertex_sampler_units
            && self.mem_windows == other.mem_windows
            && self.vsa_lanes == other.vsa_lanes
            && self.fsa_lanes == other.fsa_lanes
            && self.blend_state == other.blend_state
            && self.fragment_program_enabled == other.fragment_program_enabled
            && self.depth_write == other.depth_write
            && self.depth_func == other.depth_func
            && self.depth_bias == other.depth_bias
            && self.cull_mode == other.cull_mode
            && self.stencil == other.stencil
            && self.two_sided == other.two_sided
            && self.depth_format == other.depth_format
            && self.colour == other.colour
            && self.alpha_single == other.alpha_single
            && self.needs_dest == other.needs_dest
            && self.dest_input == other.dest_input
            && self.dual_source == other.dual_source
            && self.dest_blend == other.dest_blend
            && self.primitive == other.primitive
            && self.samples == other.samples
            && self.depth_clamp == other.depth_clamp
            && self.depth_only == other.depth_only
            && self.depthless == other.depthless
            && blob(&self.vprog, &other.vprog)
            && blob(&self.fprog, &other.fprog)
            && blob(&self.patched, &other.patched)
    }
}

impl PipelineKey {
    /// Spell this key as pipeline creation reads it, so
    /// states creation cannot tell apart share the one
    /// pipeline instead of each paying a driver compile
    /// (measured 29ms a new pipeline on the phone, the
    /// whole of plan pipe beside naga, at 0.2 new a
    /// chain with 98.6 hits). Creation reads the key
    /// alone, so the invariant is by construction:
    /// equal canonical keys build identical pipelines,
    /// layouts and modules from the same linked words.
    /// What creation never reads, or reads only in
    /// part, canonicalises away: sampler unit
    /// numbers (the layout names counts alone), the
    /// stencil reference (dynamic state, bound per
    /// draw), stencil words past the bits each face
    /// spells, a back face two-sided off never binds,
    /// the whole stencil where the default disables
    /// the test, cull and depth bias on a primitive
    /// with no faces, the primitive spellings sharing
    /// one topology, depth-func bits past the compare
    /// code, blend mask bits past the four channels,
    /// blend equations no written channel blends
    /// with, replace and min/max factors included,
    /// and the alpha-single alpha factors creation
    /// respells (destination alpha as the stored
    /// channel, saturate as one).
    /// The draw-state key keeps the raw spelling
    /// whole: its entry carries the per-draw stencil
    /// references and geometry lists this key drops.
    pub(super) fn canonicalize(&mut self) {
        if self.depthless {
            // Creation reads no depth state against a
            // pass with no depth attachment: the test and
            // write are off, the stencil default disables
            // its test, and no depth format stands.
            self.depth_write = false;
            self.depth_func = 7 << 22;
            self.depth_bias = (0, 0);
            self.stencil = [7 << 25, 0, 0, 0, 0xff, 0xff, 0, 7 << 25, 0, 0, 0, 0xff, 0xff, 0];
            self.two_sided = false;
            self.depth_format = vk::Format::D32_SFLOAT;
        }
        let has_faces = !matches!(self.primitive, 0x0400_0000 | 0x0800_0000 | 0x1400_0000);
        self.primitive = match self.primitive {
            0x0400_0000 | 0x1400_0000 => 0x0400_0000,
            0x0800_0000 => 0x0800_0000,
            _ => 0,
        };
        if !has_faces {
            self.cull_mode = 0;
            self.depth_bias = (0, 0);
        }
        self.depth_func &= 0x7 << 22;
        self.sampler_units.fill(0);
        self.vertex_sampler_units.fill(0);
        if self.depth_only || !self.fragment_program_enabled {
            // No attachment blends, or no channel is
            // written: the mask and equations alike
            // never reach the pipeline. The shader's
            // masked-off spelling stands in its own
            // field beside this.
            self.blend_state = [0; 7];
        } else {
            // An alpha-single target stores the alpha
            // channel alone, so its mask spells that
            // bit alone.
            self.blend_state[0] &= if self.alpha_single { 0x01 } else { 0x0f };
            let (colour_used, alpha_used) = guest_blend_equations_used(
                self.blend_state[0],
                true,
                self.colour == ColourKind::Raw64,
                self.alpha_single,
                self.dual_source,
                self.dest_blend.is_some(),
            );
            // An unused equation, replace, and min/max
            // (whose operands creation forces to one)
            // spell their factors as zero.
            let equation = |used: bool, func: u8, src: u8, dst: u8| {
                if !used {
                    (0, 0, 0)
                } else if matches!(func, 0 | 4 | 5) {
                    (func, 0, 0)
                } else {
                    (func, src, dst)
                }
            };
            let colour = equation(
                colour_used,
                self.blend_state[1],
                self.blend_state[3],
                self.blend_state[4],
            );
            let alpha = equation(
                alpha_used,
                self.blend_state[2],
                self.blend_state[5],
                self.blend_state[6],
            );
            // Alpha-single creation respells these alpha
            // factors (see the pipeline blend): spell
            // them as creation reads them.
            let alpha = if self.alpha_single {
                let respell = |f: u8| match f {
                    8 => 6,
                    9 => 7,
                    10 => 1,
                    other => other,
                };
                (alpha.0, respell(alpha.1), respell(alpha.2))
            } else {
                alpha
            };
            self.blend_state = [
                self.blend_state[0], colour.0, alpha.0, colour.1, colour.2, alpha.1, alpha.2,
            ];
        }
        if stencil_is_default(&self.stencil, self.two_sided) {
            self.stencil = [7 << 25, 0, 0, 0, 0xff, 0xff, 0, 7 << 25, 0, 0, 0, 0xff, 0xff, 0];
            self.two_sided = false;
        } else {
            for offset in [0usize, 7] {
                if offset == 7 && !self.two_sided {
                    self.stencil[7..].fill(0);
                    break;
                }
                let face = &mut self.stencil[offset..offset + 7];
                face[0] = (face[0] >> 25 & 0x7) << 25;
                face[1] &= 0x7;
                face[2] &= 0x7;
                face[3] &= 0x7;
                face[4] &= 0xff;
                face[5] &= 0xff;
                face[6] = 0;
            }
        }
    }

    /// The bucket this key indexes under: every field
    /// equality compares except the shader blobs, whose
    /// lengths stand in for them. Equal keys therefore
    /// share a bucket, and the bucket's candidates still
    /// prove equality whole, blobs included - the index
    /// only spares the scan over every cached pipeline a
    /// draw, whose vertex layouts alone cost more than
    /// the hash.
    pub(super) fn index_hash(&self) -> u64 {
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        let mut mix = |value: u64| {
            hash ^= value;
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
            hash ^= hash >> 29;
        };
        mix(self.vprog.len() as u64);
        mix(self.fprog.len() as u64);
        mix(self.patched.len() as u64);
        mix(u64::from(self.colour_masked_off));
        mix(self.attr_interface);
        mix(self.vertex_layout.len() as u64);
        for (location, offset, format) in &self.vertex_layout {
            mix(u64::from(*location));
            mix(u64::from(*offset));
            mix(format.as_raw() as u64);
        }
        mix(self.sampler_units.len() as u64);
        for unit in &self.sampler_units {
            mix(u64::from(*unit));
        }
        mix(self.vertex_sampler_units.len() as u64);
        for unit in &self.vertex_sampler_units {
            mix(u64::from(*unit));
        }
        for window in self.mem_windows {
            mix(match window {
                None => 0,
                Some(false) => 1,
                Some(true) => 2,
            });
        }
        mix(u64::from(self.vsa_lanes));
        mix(u64::from(self.fsa_lanes));
        for word in self.blend_state {
            mix(u64::from(word));
        }
        mix(u64::from(self.fragment_program_enabled));
        mix(u64::from(self.depth_write));
        mix(u64::from(self.depth_func));
        mix(self.depth_bias.0 as i64 as u64);
        mix(self.depth_bias.1 as i64 as u64);
        mix(u64::from(self.cull_mode));
        for word in self.stencil {
            mix(u64::from(word));
        }
        mix(u64::from(self.two_sided));
        mix(self.depth_format.as_raw() as i64 as u64);
        mix(match self.colour {
            ColourKind::Unorm8 => 0,
            ColourKind::Srgb8 => 1,
            ColourKind::Float16 => 2,
            ColourKind::Raw64 => 3,
        });
        mix(u64::from(self.alpha_single));
        mix(u64::from(self.needs_dest));
        mix(u64::from(self.dest_input));
        mix(u64::from(self.dual_source));
        let factor = |factor: vitars_shader::module::BlendFactor| match factor {
            vitars_shader::module::BlendFactor::Zero => 0,
            vitars_shader::module::BlendFactor::One => 1,
            vitars_shader::module::BlendFactor::Src => 2,
            vitars_shader::module::BlendFactor::SrcAlpha => 3,
            vitars_shader::module::BlendFactor::OneMinusSrcAlpha => 4,
        };
        match self.dest_blend {
            None => mix(0),
            Some(blend) => {
                mix(1);
                mix(factor(blend.color.src));
                mix(factor(blend.color.dst));
                mix(factor(blend.alpha.src));
                mix(factor(blend.alpha.dst));
            }
        }
        mix(u64::from(self.primitive));
        mix(u64::from(self.samples));
        mix(u64::from(self.depth_clamp));
        mix(u64::from(self.depth_only));
        mix(u64::from(self.depthless));
        hash
    }
}

/// The scene- and device-constant half of a draw-state
/// key: every scene or device value `plan_draw` reads
/// before pipeline selection, and the extent and depth
/// mapping its cached viewport, scissor and depth-block
/// head are spelled against. Constant across one scene,
/// so it is judged once a scene and copied into each
/// draw's key whole.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct DrawStateScene {
    pub(super) colour: ColourKind,
    pub(super) alpha_single: bool,
    pub(super) samples: u32,
    pub(super) depth_only: bool,
    pub(super) dest_input: bool,
    pub(super) depth_format: vk::Format,
    pub(super) render_pass: u64,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) scale: u32,
    pub(super) depth_min_bits: u32,
    pub(super) depth_scale_bits: u32,
    pub(super) colour_features: u32,
    pub(super) dual_src_blend: bool,
    pub(super) depth_clamp: bool,
    pub(super) shader_float16: bool,
    pub(super) sample_rate_shading: bool,
    /// The device limits the pre-pipeline gates read:
    /// vertex attributes, per-stage samplers, per-stage
    /// sampled images, descriptor-set samplers,
    /// descriptor-set sampled images, per-stage uniform
    /// buffers and descriptor-set uniform buffers.
    pub(super) limits: [u32; 7],
}

/// One draw's state as `plan_draw` reads it before and
/// through pipeline selection, whole: the program and
/// attribute allocations by identity (the entry pins
/// them, so a pointer cannot recycle under another
/// blob), the patched-against program, blend and colour
/// mask, fragment-program enable, depth write, function
/// and bias, effective cull, stencil and two-sided,
/// primitive, viewport and region clip, the captured
/// memory-window counts the link is checked against,
/// and the scene/device half above. A hit therefore
/// proves every pre-pipeline gate the miss passed -
/// primitive and cull spelling, stencil attachment,
/// blend spellability, destination-read shape, store
/// windows, window counts, attribute and sampler
/// limits - and names the same pipeline. What a hit
/// does not prove is checked per draw outside the
/// cache, in the order it always was: a shader pair
/// present, a whole primitive to assemble, no captured
/// store window, then geometry, indices, uniforms,
/// windows and textures whole. The dual-source verdict
/// is the one pre-pipeline read not in the key: it is
/// per-draw gate bytes, so the entry carries it and a
/// candidate whose fragment has no dual-source plan
/// proves it false without re-asking, while a planned
/// fragment's gates are read and compared per draw.
/// Emission arms and the destination-blend knob are
/// read inside the link the miss ran, so the cache
/// holds its entries only under the emission epoch
/// they were spelled in: a host setter moving an arm
/// bumps the epoch and the next scene drops the
/// entries whole. The pipeline index an entry names
/// stands while the pipeline cache only grows; its
/// chain-begin eviction renumbers the survivors, so
/// that eviction drops these entries with it.
pub(super) struct DrawStateKey {
    pub(super) vprog: Arc<[u8]>,
    pub(super) fprog: Arc<[u8]>,
    pub(super) patched: Arc<[u8]>,
    pub(super) attributes: Arc<[GxpAttr]>,
    pub(super) primitive: u32,
    pub(super) blend_state: [u8; 7],
    pub(super) colour_masked_off: bool,
    pub(super) fragment_program_enabled: bool,
    pub(super) depth_write: bool,
    pub(super) depth_func: u32,
    pub(super) depth_bias: (i32, i32),
    pub(super) cull_mode: u32,
    pub(super) stencil: [u32; 14],
    pub(super) two_sided: bool,
    pub(super) viewport_bits: [u32; 6],
    pub(super) viewport_enable: u32,
    pub(super) region_clip_mode: u32,
    pub(super) region_clip_rect: [u32; 4],
    pub(super) mem_window_counts: [usize; 2],
    pub(super) scene: DrawStateScene,
}

impl DrawStateKey {
    pub(super) fn of(draw: &GxmDraw, gxp: &GxpRecompile, scene: DrawStateScene) -> Self {
        Self {
            vprog: gxp.vprog.clone(),
            fprog: gxp.fprog.clone(),
            patched: gxp.fprog_patched_vprog.clone(),
            attributes: gxp.attributes.clone(),
            primitive: gxp.primitive,
            blend_state: gxp.blend_state,
            colour_masked_off: if gxp.fragment_program_enabled {
                colour_write_mask(gxp.blend_state[0], true).is_empty()
            } else {
                true
            },
            fragment_program_enabled: gxp.fragment_program_enabled,
            depth_write: gxp.depth_write,
            depth_func: gxp.depth_func,
            depth_bias: gxp.depth_bias,
            cull_mode: effective_cull_mode(&draw.space, gxp.cull_mode),
            stencil: gxp.stencil,
            two_sided: gxp.two_sided,
            viewport_bits: gxp.viewport.map(f32::to_bits),
            viewport_enable: gxp.viewport_enable,
            region_clip_mode: draw.region_clip.mode,
            region_clip_rect: draw.region_clip.rect,
            mem_window_counts: [gxp.mem_windows.len(), gxp.frag_mem_windows.len()],
            scene,
        }
    }

    /// The bucket this key indexes under: equal keys
    /// share a bucket, and the bucket's candidates still
    /// prove equality whole. The scene half hashes with
    /// the rest, so one state's entries under two scene
    /// shapes bucket apart instead of scanning each
    /// other a draw; an empty patched-against program
    /// spells no patched link whatever allocation
    /// carries the emptiness, so it hashes and compares
    /// as none. Small fields pack into whole words
    /// before mixing: the hash runs a draw, and a word
    /// a field cost more than the lookup it feeds.
    pub(super) fn index_hash(&self) -> u64 {
        draw_state_hash(
            self.scene,
            (self.vprog.as_ptr() as u64, self.vprog.len()),
            (self.fprog.as_ptr() as u64, self.fprog.len()),
            (self.patched.as_ptr() as u64, self.patched.len()),
            (self.attributes.as_ptr() as u64, self.attributes.len()),
            self.primitive,
            self.blend_state,
            self.colour_masked_off,
            self.fragment_program_enabled,
            self.depth_write,
            self.depth_func,
            self.depth_bias,
            self.cull_mode,
            self.stencil,
            self.two_sided,
            self.viewport_bits,
            self.viewport_enable,
            self.region_clip_mode,
            self.region_clip_rect,
            self.mem_window_counts,
        )
    }

    /// The bucket a draw indexes under, without owning
    /// its key: a hit clones no program allocation.
    pub(super) fn hash_of(draw: &GxmDraw, gxp: &GxpRecompile, scene: DrawStateScene) -> u64 {
        draw_state_hash(
            scene,
            (gxp.vprog.as_ptr() as u64, gxp.vprog.len()),
            (gxp.fprog.as_ptr() as u64, gxp.fprog.len()),
            (
                gxp.fprog_patched_vprog.as_ptr() as u64,
                gxp.fprog_patched_vprog.len(),
            ),
            (gxp.attributes.as_ptr() as u64, gxp.attributes.len()),
            gxp.primitive,
            gxp.blend_state,
            if gxp.fragment_program_enabled {
                colour_write_mask(gxp.blend_state[0], true).is_empty()
            } else {
                true
            },
            gxp.fragment_program_enabled,
            gxp.depth_write,
            gxp.depth_func,
            gxp.depth_bias,
            effective_cull_mode(&draw.space, gxp.cull_mode),
            gxp.stencil,
            gxp.two_sided,
            gxp.viewport.map(f32::to_bits),
            gxp.viewport_enable,
            draw.region_clip.mode,
            draw.region_clip.rect,
            [gxp.mem_windows.len(), gxp.frag_mem_windows.len()],
        )
    }

    /// Whether this held key is `draw`'s state whole,
    /// compared against the draw itself: a hit owns no
    /// key of its own.
    pub(super) fn matches(
        &self,
        draw: &GxmDraw,
        gxp: &GxpRecompile,
        scene: DrawStateScene,
    ) -> bool {
        let blob = |a: &Arc<[u8]>, b: &Arc<[u8]>| Arc::ptr_eq(a, b) && a.len() == b.len();
        self.primitive == gxp.primitive
            && self.blend_state == gxp.blend_state
            && self.fragment_program_enabled == gxp.fragment_program_enabled
            && self.colour_masked_off
                == if gxp.fragment_program_enabled {
                    colour_write_mask(gxp.blend_state[0], true).is_empty()
                } else {
                    true
                }
            && self.depth_write == gxp.depth_write
            && self.depth_func == gxp.depth_func
            && self.depth_bias == gxp.depth_bias
            && self.cull_mode == effective_cull_mode(&draw.space, gxp.cull_mode)
            && self.stencil == gxp.stencil
            && self.two_sided == gxp.two_sided
            && self.viewport_bits == gxp.viewport.map(f32::to_bits)
            && self.viewport_enable == gxp.viewport_enable
            && self.region_clip_mode == draw.region_clip.mode
            && self.region_clip_rect == draw.region_clip.rect
            && self.mem_window_counts == [gxp.mem_windows.len(), gxp.frag_mem_windows.len()]
            && self.scene == scene
            && blob(&self.vprog, &gxp.vprog)
            && blob(&self.fprog, &gxp.fprog)
            && ((self.patched.is_empty() && gxp.fprog_patched_vprog.is_empty())
                || blob(&self.patched, &gxp.fprog_patched_vprog))
            && Arc::ptr_eq(&self.attributes, &gxp.attributes)
            && self.attributes.len() == gxp.attributes.len()
    }
}

/// The draw-state bucket hash over the per-draw half of
/// the key, packed a word at a time; see
/// [`DrawStateKey::index_hash`].
#[allow(clippy::too_many_arguments)]
fn draw_state_hash(
    scene: DrawStateScene,
    vprog: (u64, usize),
    fprog: (u64, usize),
    patched: (u64, usize),
    attributes: (u64, usize),
    primitive: u32,
    blend_state: [u8; 7],
    colour_masked_off: bool,
    fragment_program_enabled: bool,
    depth_write: bool,
    depth_func: u32,
    depth_bias: (i32, i32),
    cull_mode: u32,
    stencil: [u32; 14],
    two_sided: bool,
    viewport_bits: [u32; 6],
    viewport_enable: u32,
    region_clip_mode: u32,
    region_clip_rect: [u32; 4],
    mem_window_counts: [usize; 2],
) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    let mut mix = |value: u64| {
        hash ^= value;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        hash ^= hash >> 29;
    };
    let pair = |a: u32, b: u32| u64::from(a) | (u64::from(b) << 32);
    mix(vprog.0);
    mix(fprog.0);
    mix(if patched.1 == 0 { 0 } else { patched.0 });
    mix(attributes.0);
    mix(pair(vprog.1 as u32, fprog.1 as u32));
    mix(pair(patched.1 as u32, attributes.1 as u32));
    mix(u64::from_le_bytes([
        blend_state[0],
        blend_state[1],
        blend_state[2],
        blend_state[3],
        blend_state[4],
        blend_state[5],
        blend_state[6],
        u8::from(colour_masked_off)
            | (u8::from(fragment_program_enabled) << 1)
            | (u8::from(depth_write) << 2)
            | (u8::from(two_sided) << 3),
    ]));
    mix(pair(primitive, depth_func));
    mix(pair(depth_bias.0 as u32, depth_bias.1 as u32));
    mix(pair(cull_mode, viewport_enable));
    for words in stencil.chunks_exact(2) {
        mix(pair(words[0], words[1]));
    }
    for words in viewport_bits.chunks_exact(2) {
        mix(pair(words[0], words[1]));
    }
    mix(pair(region_clip_mode, region_clip_rect[0]));
    mix(pair(region_clip_rect[1], region_clip_rect[2]));
    mix(pair(
        region_clip_rect[3],
        mem_window_counts[0] as u32,
    ));
    mix(mem_window_counts[1] as u64);
    mix(scene.render_pass);
    mix(pair(scene.width, scene.height));
    mix(pair(scene.samples, scene.scale));
    mix(pair(scene.depth_min_bits, scene.depth_scale_bits));
    mix(pair(
        scene.colour as u32,
        scene.depth_format.as_raw() as u32,
    ));
    mix(pair(scene.colour_features, scene.limits[0]));
    mix(u64::from_le_bytes([
        u8::from(scene.alpha_single),
        u8::from(scene.depth_only),
        u8::from(scene.dest_input),
        u8::from(scene.dual_src_blend),
        u8::from(scene.depth_clamp),
        u8::from(scene.shader_float16),
        u8::from(scene.sample_rate_shading),
        0,
    ]));
    for words in scene.limits[1..].chunks_exact(2) {
        mix(pair(words[0], words[1]));
    }
    hash
}

/// The identity hasher for the draw-state index: its
/// keys are already the bucket hash, so hashing them
/// again a draw is pure cost.
#[derive(Default)]
pub(super) struct DrawStateHasher(u64);

impl std::hash::Hasher for DrawStateHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for byte in bytes {
            self.0 = (self.0 ^ u64::from(*byte)).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }

    fn write_u64(&mut self, value: u64) {
        self.0 = value;
    }
}

impl PartialEq for DrawStateKey {
    fn eq(&self, other: &Self) -> bool {
        // Cheap fields first, allocations by identity:
        // the entry pins its allocations, so identity is
        // content, and a content-equal second allocation
        // is a miss, never a wrong hit.
        let blob = |a: &Arc<[u8]>, b: &Arc<[u8]>| Arc::ptr_eq(a, b) && a.len() == b.len();
        self.primitive == other.primitive
            && self.blend_state == other.blend_state
            && self.colour_masked_off == other.colour_masked_off
            && self.fragment_program_enabled == other.fragment_program_enabled
            && self.depth_write == other.depth_write
            && self.depth_func == other.depth_func
            && self.depth_bias == other.depth_bias
            && self.cull_mode == other.cull_mode
            && self.stencil == other.stencil
            && self.two_sided == other.two_sided
            && self.viewport_bits == other.viewport_bits
            && self.viewport_enable == other.viewport_enable
            && self.region_clip_mode == other.region_clip_mode
            && self.region_clip_rect == other.region_clip_rect
            && self.mem_window_counts == other.mem_window_counts
            && self.scene == other.scene
            && blob(&self.vprog, &other.vprog)
            && blob(&self.fprog, &other.fprog)
            && ((self.patched.is_empty() && other.patched.is_empty())
                || blob(&self.patched, &other.patched))
            && Arc::ptr_eq(&self.attributes, &other.attributes)
            && self.attributes.len() == other.attributes.len()
    }
}

/// What one draw state planned to, held across scenes:
/// the pipeline it selected, the linked module its
/// uniforms and textures bind through, the guest
/// attribute and layout lists its geometry repacks
/// under, and the viewport, scissor, stencil
/// references, pair key and depth-block head its state
/// spells. A degenerate viewport holds `None` and
/// refuses at the same point a miss refuses, after
/// geometry and textures, so refusal order and the
/// counters a refused scene leaves do not move.
pub(super) struct PlannedDrawState {
    pub(super) pipeline: usize,
    pub(super) linked: Arc<vitars_shader::LinkedProgram>,
    pub(super) guest_attrs: Vec<GuestAttr>,
    pub(super) packed: Vec<PackedAttr>,
    pub(super) layout_key: LayoutKey,
    pub(super) packed_stride: u32,
    pub(super) pair_key: u64,
    pub(super) viewport: Option<(vk::Viewport, vk::Rect2D)>,
    pub(super) stencil_refs: (u32, u32),
    pub(super) viewport_enabled: bool,
    pub(super) needs_dest: bool,
    pub(super) depth_head: [u32; 12],
}

pub(super) struct DrawStateEntry {
    pub(super) key: DrawStateKey,
    pub(super) dual_source: bool,
    pub(super) dual_possible: bool,
    pub(super) state: PlannedDrawState,
}

/// The most draw states held across scenes: past it
/// the cache clears whole, as the pair-key memo does,
/// so a title cycling states cannot pin every program
/// allocation it ever named. A steady chain names far
/// fewer - its scenes' distinct states, once.
pub(super) const DRAW_STATE_CAP: usize = 2048;

/// Draw states by key bucket, held across scenes and
/// frames: a chain's scenes repeat their states every
/// frame, and re-planning each scene's distinct states
/// a frame was the largest plan cost left. Entries
/// stand only under the device and emission epoch
/// they were spelled on; either moving clears them
/// whole at the next scene, as does the pipeline
/// eviction that renumbers the indices they name.
#[derive(Default)]
pub(super) struct DrawStateCache {
    pub(super) entries: Vec<DrawStateEntry>,
    pub(super) index: HashMap<u64, Vec<usize>, std::hash::BuildHasherDefault<DrawStateHasher>>,
    /// The device handle and emission epoch the entries
    /// were spelled under; zero names none yet.
    pub(super) device: u64,
    pub(super) epoch: u64,
}

impl DrawStateCache {
    pub(super) fn clear(&mut self) {
        self.entries.clear();
        self.index.clear();
    }

    /// Drop the entries where the device or the
    /// emission epoch moved since they were spelled,
    /// and stamp the cache with the standing pair.
    pub(super) fn restamp(&mut self, device: u64, epoch: u64) {
        if self.device != device || self.epoch != epoch {
            self.clear();
            self.device = device;
            self.epoch = epoch;
        }
    }

    /// The entries whose bucket `key` names; each still
    /// proves equality, and its dual-source verdict,
    /// before it answers.
    pub(super) fn candidates(&self, hash: u64) -> &[usize] {
        self.index.get(&hash).map_or(&[], Vec::as_slice)
    }

    pub(super) fn insert(&mut self, entry: DrawStateEntry) {
        if self.entries.len() >= DRAW_STATE_CAP {
            self.clear();
        }
        let hash = entry.key.index_hash();
        self.index.entry(hash).or_default().push(self.entries.len());
        self.entries.push(entry);
    }
}

pub(super) struct CachedPipeline {
    pub(super) key: PipelineKey,
    /// Cache tick of the last planning hit or creation:
    /// the eviction order at a chain begin.
    pub(super) last_used: u64,
    /// Sets 0, 1 and 3 bind buffers dynamically, so draws
    /// through this pipeline can share them per scene.
    pub(super) dynamic: bool,
    pub(super) layouts: [vk::DescriptorSetLayout; 4],
    pub(super) module: vk::ShaderModule,
    pub(super) layout: vk::PipelineLayout,
    pub(super) pipeline: vk::Pipeline,
}

impl CachedPipeline {
    pub(super) fn destroy(&self, device: &ash::Device) {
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
pub(super) struct CachedSeed {
    pub(super) samples: u32,
    pub(super) depth_format: vk::Format,
    /// Built against the depthless pass spelling, where
    /// `depth_format` names nothing.
    pub(super) depthless: bool,
    pub(super) colour: ColourKind,
    /// The seed forces the alpha lane to one: an
    /// F11F11F10 surface's unstored lane, exact as its
    /// CPU bytes always carried it.
    pub(super) alpha_fix: bool,
    /// The seed contracts a stored raw-sample grid into
    /// each sample instead of seeding every sample with
    /// the resolved texel.
    pub(super) raw: bool,
    pub(super) set_layout: vk::DescriptorSetLayout,
    pub(super) module: vk::ShaderModule,
    pub(super) layout: vk::PipelineLayout,
    pub(super) pipeline: vk::Pipeline,
}

impl CachedSeed {
    pub(super) fn destroy(&self, device: &ash::Device) {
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

/// The cached alpha-fix pipeline: a fullscreen draw
/// writing alpha one through an alpha-only write mask
/// into a single-sample F11F11F10 attachment its seed
/// loaded, preserving the RGB halves exactly where a
/// CPU seed once forced the lane across a fence wait.
/// One entry: the attachment format is the float kind's
/// own, whatever the depth format beside it.
pub(super) struct CachedAlphaFix {
    pub(super) module: vk::ShaderModule,
    pub(super) layout: vk::PipelineLayout,
    pub(super) pipeline: vk::Pipeline,
    pub(super) render_pass: vk::RenderPass,
}

impl CachedAlphaFix {
    pub(super) fn destroy(&self, device: &ash::Device) {
        // SAFETY: the owner idled the device first, and every
        // handle here was created on it by `alpha_fix_pipeline`.
        unsafe {
            device.destroy_pipeline(self.pipeline, None);
            device.destroy_pipeline_layout(self.layout, None);
            device.destroy_shader_module(self.module, None);
            device.destroy_render_pass(self.render_pass, None);
        }
    }
}

/// Dummy texture binds since process start: a counter
/// nothing evicts, so a sampled diagnostic chain names
/// how many silent-zero binds it paid even where the
/// once-per-unit log line fell outside the excerpt.
static DUMMY_BINDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub(super) fn note_dummy_bind() -> u64 {
    DUMMY_BINDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1
}

/// Say once that a final pass kept the native extent under
/// a raised internal resolution, so a run that looks
/// unscaled names why instead of reading as a dead setting.
pub(super) fn note_internal_resolution_native() {
    use std::sync::Once;
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        tracing::info!(
            target: "vitars::gxm",
            "gxm vulkan: internal resolution 2x asked, final pass shape keeps native extent"
        );
    });
}

pub(super) fn dummy_binds_total() -> u64 {
    DUMMY_BINDS.load(std::sync::atomic::Ordering::Relaxed)
}

/// One sampler state, exactly as created.
#[derive(PartialEq, Eq, Hash, Clone, Copy, Debug)]
pub(super) struct SamplerKey {
    pub(super) min_linear: bool,
    pub(super) mag_linear: bool,
    pub(super) mip_linear: bool,
    pub(super) addr_u: u32,
    pub(super) addr_v: u32,
    pub(super) lod_min: u32,
    pub(super) max_lod_bits: u32,
    /// Anisotropy level, 1 unless Settings raised it and
    /// minification filters linearly through the mips.
    pub(super) anisotropy: u32,
}

/// The sampler for one bound texture, as a pure function of the
/// guest filter ask and what the planned format carries on this
/// device. Linear where the guest asked and the format filters
/// linearly; nearest otherwise, never a refusal, so a wide-float
/// surface samples on a device with no linear float filtering.
/// Anisotropy takes the Settings cap only where
/// minification survived linear through the mips: it is a
/// minification footprint technique, so a nearest
/// magnification leg never participates and does not
/// withhold it, while nearest minification or a disabled
/// mip filter is the guest's own ask and stays exact.
/// `lod_min` arrives already clamped to the chain (see
/// `effective_lod_min`); `levels` names the chain's last level.
#[allow(clippy::too_many_arguments)]
pub(super) fn sampler_key(
    min_filter_linear: bool,
    mag_filter_linear: bool,
    mip_filter: u32,
    linear_supported: bool,
    anisotropy_cap: u32,
    addr_u: u32,
    addr_v: u32,
    lod_min: u32,
    levels: u32,
) -> SamplerKey {
    let nearest = !linear_supported;
    let anisotropy_eligible = min_filter_linear && mip_filter != 0 && !nearest;
    SamplerKey {
        min_linear: min_filter_linear && !nearest,
        mag_linear: mag_filter_linear && !nearest,
        mip_linear: mip_filter != 0 && !nearest,
        addr_u,
        addr_v,
        lod_min,
        max_lod_bits: (levels.saturating_sub(1) as f32).to_bits(),
        anisotropy: if anisotropy_eligible { anisotropy_cap } else { 1 },
    }
}

/// One staging-to-image copy of a planned texture: one mip
/// level of one array layer, at its staging offset.
#[derive(Clone, Copy)]
pub(super) struct PlannedCopy {
    pub(super) offset: u64,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) level: u32,
    pub(super) layer: u32,
}

/// One texture image a scene uploads or converts, deduplicated
/// within the scene.
pub(super) struct PlannedTexture {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) levels: u32,
    /// Array layers: six for a cube map, one otherwise.
    pub(super) layers: u32,
    pub(super) cube: bool,
    pub(super) format: vk::Format,
    pub(super) source_len: usize,
    /// The decode this image uploads, when it uploads one:
    /// a repeat bind of the same decode dedupes by identity,
    /// and its resident bytes verify a dedupe hit against
    /// the actual pixels instead of trusting the texture
    /// key alone, so no second copy of level 0 is kept.
    /// `None` for a conversion, whose dedupe names its
    /// spec and source image instead.
    pub(super) source_id: Option<Texels>,
    pub(super) copies: Vec<PlannedCopy>,
    /// The retained depth-stencil surface this image is converted
    /// from before the pass, when the binding samples one.
    pub(super) depth_sample: Option<DepthSamplePlan>,
    /// The retained colour surface this image is converted
    /// from before the pass, when the binding samples one
    /// under a spelling no view binds directly.
    pub(super) colour_sample: Option<ColourSamplePlan>,
    /// The retained-image cache entry this texture uploads
    /// into, or `None` for a depth conversion and the dummy
    /// texel, which are never retained.
    pub(super) cache_key: Option<TextureCacheKey>,
    /// The retained image and view a cache hit samples
    /// instead of uploading: `copies` is then empty, and
    /// the image rests in shader-read-only layout.
    pub(super) cached: Option<(vk::Image, vk::ImageView)>,
    /// A retained colour image bound directly: `cached`
    /// names it, it rests in transfer-source layout rather
    /// than shader-readable, and the pass returns it there.
    pub(super) direct: bool,
    /// The format's linear-filtering proof already ran for
    /// this planned texture: a repeat binding dedupes
    /// before the device proofs, and only a linear binding
    /// against an unproven entry re-runs that one check.
    pub(super) linear_proven: bool,
    /// Image bytes the retained cache accounts, the whole
    /// mip chain included however it was produced.
    pub(super) upload_bytes: u64,
    /// The mip chain is generated on the GPU by blitting
    /// each level down from the one above, so staging
    /// carries level 0 alone. False where the device
    /// cannot blit the format linearly: the chain is then
    /// built on the CPU into staging whole, as before.
    pub(super) generate_mips: bool,
}

/// The upload shape of one bound texture: the Vulkan format
/// its texel seam spells, the layers and levels its image
/// takes, and the decoded byte count that shape expects.
pub(super) struct TextureShape {
    pub(super) format: vk::Format,
    /// Image array layers: six for a cube, one otherwise.
    pub(super) layers: u32,
    /// Faces the decoded source actually carries: one for a
    /// flat texture replicated onto a cube sampler's faces.
    pub(super) faces: u32,
    pub(super) cube: bool,
    pub(super) levels: u32,
    pub(super) bytes_per_texel: usize,
    pub(super) expected_bytes: usize,
    /// The decoded RG32F lanes respell as half float on
    /// upload: `format` is then R16G16_SFLOAT and staging
    /// carries four bytes a texel, while `bytes_per_texel`
    /// and `expected_bytes` still name the decoded source.
    /// Set by the planner, which alone knows the device;
    /// `texture_shape` leaves it false.
    pub(super) half_convert: bool,
}

/// Judge one bound texture's shape against the sampler that
/// reads it. A cube sampler takes the six square faces the
/// guest captured, stacked in the decoded source in face
/// order, with the generated mip chain the guest's declared
/// levels allow built per face, as on the wgpu path: the
/// guest's own chain is not decoded, so each face's level 0
/// is box-filtered down instead. A flat square texture
/// bound to a cube unit - the dummy a title binds when the
/// effect that unit feeds is switched off - is replicated
/// into all six faces, as on the wgpu path, rather than
/// refusing the scene whole. A 2D sampler takes one face.
/// The float seams upload in their exact formats at eight
/// bytes a texel, save an RG32F binding the planner
/// respells as half float where linear filtering needs it
/// (see `rg32_upload_format`), and a float texture the
/// guest declared levels for carries that chain as a
/// candidate the planner keeps only where the device
/// generates it on the GPU; gamma selects the sRGB
/// spelling for RGBA8 alone, as on the wgpu path. Anything
/// else - a face count or extent the sampler cannot name,
/// an extent past the device's image limits - is `None`,
/// and the scene refuses
/// whole rather than binding a view of the wrong dimension.
pub(super) fn texture_shape(
    texture: &GxmTexture,
    cube_sampler: bool,
    limits: &vk::PhysicalDeviceLimits,
) -> Option<TextureShape> {
    // A cube texture on a 2D unit binds face 0, the image
    // the guest address names, instead of refusing whole.
    let cube = match (cube_sampler, texture.faces) {
        (true, 6 | 1) => true,
        (false, 1 | 6) => false,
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
    // RGBA8 takes the predicate the wgpu uploader and its
    // budget share; a float seam takes its declared chain
    // as a candidate, cube faces included, which the
    // planner alone can keep or drop to one level, since
    // only it knows whether the device blits the format.
    let levels = if mips_for_texture(texture) || float_mips_declared(texture) {
        // The chain stops at the guest's declared levels;
        // the sampler's max LOD and the lod-min clamp both
        // read this count, so they inherit the stop.
        (32 - texture.width.max(texture.height).max(1).leading_zeros())
            .min(mip_chain_cap(texture))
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
        half_convert: false,
    })
}

/// Whether a format's optimal-tiling features carry a
/// mip chain generated on the GPU: every level blits
/// linearly down from the one below, so the format must
/// be a blit source and destination and filter linearly.
pub(super) fn mip_generation_supported(features: vk::FormatFeatureFlags) -> bool {
    features.contains(
        vk::FormatFeatureFlags::BLIT_SRC
            | vk::FormatFeatureFlags::BLIT_DST
            | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR,
    )
}

/// The upload spelling of an RG32F texture, and whether
/// its lanes convert to half float on the way: the exact
/// R32G32_SFLOAT wherever the guest points or the device
/// filters it linearly, and R16G16_SFLOAT only where a
/// linear ask meets a device that cannot filter the
/// 32-bit lanes but can sample, receive and filter the
/// half lanes. Where neither filters, the exact spelling
/// stands and the sampler downgrades to nearest, as
/// before. The trade is precision for the interpolation
/// the guest asked for: half lanes round to about three
/// decimal digits and saturate past their range, where
/// nearest sampling of exact lanes would step visibly
/// across every texel boundary instead. Mirrors the
/// depth conversion's candidate judgement.
pub(super) fn rg32_upload_format(
    linear_ask: bool,
    features: impl Fn(vk::Format) -> vk::FormatFeatureFlags,
) -> (vk::Format, bool) {
    if linear_ask
        && !features(vk::Format::R32G32_SFLOAT)
            .contains(vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR)
        && texture_format_usable(features(vk::Format::R16G16_SFLOAT), true)
    {
        (vk::Format::R16G16_SFLOAT, true)
    } else {
        (vk::Format::R32G32_SFLOAT, false)
    }
}

/// Convert decoded RG32F lanes into half-float staging
/// bytes, lane for lane: `dst` is half `src`'s length.
pub(super) fn rg32_to_half_into(dst: &mut [u8], src: &[u8]) {
    debug_assert_eq!(dst.len() * 2, src.len());
    for (dst, src) in dst.chunks_exact_mut(2).zip(src.chunks_exact(4)) {
        let lane = f32::from_le_bytes(src.try_into().expect("four bytes"));
        dst.copy_from_slice(&crate::gxm::f32_to_half(lane).to_le_bytes());
    }
}

/// Whether the guest filter asks for linear sampling at
/// `levels`: magnification and minification always can,
/// mip filtering only across a chain the sampler may
/// actually reach. The device side is judged per format
/// by `linear_filter_supported`, so a float surface the
/// guest filters linearly samples linearly where the
/// device carries it (the downscale post passes), and
/// falls back to nearest, never a refusal, where not.
pub(super) fn texture_filter_linear(texture: &GxmTexture, levels: u32) -> bool {
    texture.min_filter_linear
        || texture.mag_filter_linear
        || (texture.mip_filter != 0 && levels > 1)
}

/// Whether `format` can be sampled with linear filtering
/// on this device.
pub(super) fn linear_filter_supported(device: &Device, format: vk::Format) -> bool {
    device
        .format_features(format)
        .contains(vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR)
}

/// Whether a format's optimal-tiling features carry an
/// uploaded sampled image, filtering linearly when asked.
pub(super) fn texture_format_usable(features: vk::FormatFeatureFlags, linear: bool) -> bool {
    let mut required = vk::FormatFeatureFlags::SAMPLED_IMAGE | vk::FormatFeatureFlags::TRANSFER_DST;
    if linear {
        required |= vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR;
    }
    features.contains(required)
}

/// Whether a format's features carry a shader-converted
/// sampled image: the conversion writes it as an
/// attachment, so no transfer destination is owed, and a
/// float descriptor's half image is judged on sampling
/// alone. A byte conversion keeps the uploaded spelling's
/// whole requirement.
pub(super) fn converted_format_usable(
    features: vk::FormatFeatureFlags,
    linear: bool,
    float: bool,
) -> bool {
    if !float {
        return texture_format_usable(features, linear);
    }
    let mut required = vk::FormatFeatureFlags::SAMPLED_IMAGE;
    if linear {
        required |= vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR;
    }
    features.contains(required)
}

/// Whether a format's image properties carry one texture
/// shape's extent, layers and levels.
pub(super) fn texture_format_fits(
    properties: &vk::ImageFormatProperties,
    texture: &GxmTexture,
    shape: &TextureShape,
) -> bool {
    texture.width <= properties.max_extent.width
        && texture.height <= properties.max_extent.height
        && shape.layers <= properties.max_array_layers
        && shape.levels <= properties.max_mip_levels
}

/// The guest byte range a texture's faces occupy, saturating,
/// judged for overlap against surfaces the GPU wrote: a range
/// understated would sample stale guest bytes, and one
/// overstated refuses a texture that merely sits near a
/// surface. The block geometry is the builder's own: a
/// PVRTC/BC texture's row pitch is per block-row, so pricing
/// it per texel row - or at the decoded RGBA8 seam - claimed
/// four to eight times the guest bytes it occupies and
/// refused by false overlap. A level is priced at its
/// Morton-padded block grid only when its layout can be the
/// swizzled one: a raw payload naming swizzled levels, a
/// cube face, an unknown pitch, or a pitch at least the
/// padded stride. A pitch under the padded stride cannot
/// spell a swizzled surface - the builder's stride for one
/// is the padded row itself - so that texture is linear and
/// priced at its pitched rows; pricing it Morton claimed
/// the neighbouring allocation beside a 720-wide G-buffer
/// surface and refused the chain whole.
pub(super) fn texture_guest_bytes(texture: &GxmTexture) -> u64 {
    let Some((block_w, block_h, block_bytes)) = block_geometry(texture.base_format) else {
        let row = (texture.row_bytes as u64)
            .max(texture.width as u64 * texture.texel.bytes_per_texel() as u64);
    return row
            .saturating_mul(texture.height.max(1) as u64)
        .saturating_mul(texture.faces.max(1) as u64);
    };
    let linear = texture.faces <= 1
        && match &texture.raw {
            Some(raw) => raw.src_levels.iter().all(|level| !level.swizzled),
            None => {
                texture.row_bytes != 0
                    && (texture.row_bytes as u64)
                        < (texture.width as u64)
                            .div_ceil(block_w as u64)
                            .next_power_of_two()
                            .saturating_mul(block_bytes as u64)
            }
        };
    let mut face = 0u64;
    for level in 0..texture.levels.clamp(1, 16) {
        let w = (texture.width >> level).max(1) as u64;
        let h = (texture.height >> level).max(1) as u64;
        let blocks_x = w.div_ceil(block_w as u64);
        let blocks_y = h.div_ceil(block_h as u64);
        let morton = blocks_x
            .next_power_of_two()
            .saturating_mul(blocks_y.next_power_of_two())
            .saturating_mul(block_bytes as u64);
        // The pitched form: level 0's own pitch when the builder
        // named one (a strided window's pitch is wider than its
        // tight rows), tight block rows below it.
        let pitched = if level == 0 && texture.row_bytes != 0 {
            // A pitch under the tight row understates the
            // range; the tight row is the floor.
            let tight = if block_w == 1 {
                w.div_ceil(8) * 8 * block_bytes as u64
            } else {
                blocks_x * block_bytes as u64
            };
            (texture.row_bytes as u64).max(tight)
        } else if block_w == 1 {
            w.div_ceil(8) * 8 * block_bytes as u64
        } else {
            blocks_x * block_bytes as u64
        }
        .saturating_mul(blocks_y);
        // YUV420's chroma planes follow the luma plane.
        let planes = if matches!(texture.base_format, 0x90 | 0x91) {
            pitched / 2
        } else {
            0
    };
        let level_bytes = if linear { pitched } else { morton.max(pitched) };
        face = face.saturating_add(level_bytes.saturating_add(planes));
    }
    face.saturating_mul(texture.faces.max(1) as u64)
}

/// `(block width, block height, bytes per block)` for one guest
/// base format: the builder's `block_layout` geometry, mirrored
/// because that table lives in the core crate this one cannot
/// name. `None` for a format it cannot size either.
fn block_geometry(base_format: u32) -> Option<(u32, u32, u32)> {
    Some(match base_format {
        0x00 | 0x01 | 0x95 => (1, 1, 1),
        0x94 => (2, 1, 1),
        0x02..=0x0b => (1, 1, 2),
        0x98 | 0x99 => (1, 1, 3),
        0x9a => (1, 1, 4),
        0x0c..=0x1a => (1, 1, 4),
        0x1b..=0x1f => (1, 1, 8),
        0x80 | 0x82 => (8, 4, 8),
        0x81 | 0x83 => (4, 4, 8),
        0x84 | 0x85 | 0x88 | 0x89 => (4, 4, 8),
        0x86 | 0x87 | 0x8a | 0x8b => (4, 4, 16),
        0x90 | 0x91 => (1, 1, 1),
        0x92 => (1, 1, 2),
        _ => return None,
    })
}

/// Plan the 1x1 zero texel an unbound sampler unit binds,
/// six layers deep for a cube unit, deduplicated by shape
/// within the scene.
pub(super) fn plan_dummy_texture(planned: &mut PlannedScene, cube: bool) -> PlanResult<usize> {
    if let Some(index) = planned
        .textures
        .iter()
        .position(|texture| {
            texture.cube == cube
                && texture.width == 1
                && texture.height == 1
                && texture.source_len == 4
                && texture.source_id.is_none()
                && texture.cache_key.is_none()
                && texture.cached.is_none()
                && texture.depth_sample.is_none()
                && texture.colour_sample.is_none()
        })
    {
        return Ok(index);
    }
    let layers = if cube { 6 } else { 1 };
    let mut copies = Vec::with_capacity(layers as usize);
    for layer in 0..layers {
        let offset = planned.staging_push(&[0; 4], 4)?;
        copies.push(PlannedCopy {
            offset,
            width: 1,
            height: 1,
            level: 0,
            layer,
        });
    }
    let index = planned.textures.len();
    planned.textures.push(PlannedTexture {
        width: 1,
        height: 1,
        levels: 1,
        layers,
        cube,
        format: vk::Format::R8G8B8A8_UNORM,
        source_len: 4,
        source_id: None,
        copies,
        depth_sample: None,
        colour_sample: None,
        cache_key: None,
        cached: None,
        direct: false,
        linear_proven: false,
        upload_bytes: 0,
        generate_mips: false,
    });
    Ok(index)
}

/// One depth conversion planned whole: the guest texel shape,
/// the retained surface it reads (resting in transfer-source
/// layout, as a load source does) and the cached conversion
/// pipeline that writes it.
pub(super) struct DepthSamplePlan {
    pub(super) spec: DepthSampleSpec,
    pub(super) source: vk::Image,
    pub(super) source_format: vk::Format,
    pub(super) convert: usize,
}

/// One colour conversion planned whole: a surface through
/// its conversion pipeline, or a byte view through copies
/// via the scratch buffer, from retained images resting in
/// transfer-source layout.
pub(super) enum ColourSamplePlan {
    Shader {
        spec: ColourConvertSpec,
        source: ColourRef,
        gamma: bool,
        convert: usize,
    },
    /// A window of this scene's own colour target,
    /// converted out of the attachment: before the pass
    /// from its found contents, or in a cut before each
    /// reader from the live attachment.
    SelfWindow {
        spec: ColourConvertSpec,
        gamma: bool,
        convert: usize,
        source: SelfWindowSource,
    },
    Byte {
        copies: Vec<ByteCopy>,
        row_bytes: u32,
        components: u32,
        offset: u64,
        texel_bytes: u32,
        /// Plane patches over the copies, planned whole:
        /// each group's entries placed in the arena and
        /// its pipeline resolved, empty where the colour
        /// overlay alone spells the descriptor.
        patch: Vec<PlannedPlanePatch>,
        /// A guest decode pass over the scratch in
        /// place of the upload, planned whole: its
        /// spelling and cached pipeline.
        decode: Option<PlannedGuestDecode>,
        /// The encode pipeline each copy dispatches
        /// through, aligned with `copies`: `None` where
        /// the copy lands whole, the cached pipeline
        /// where its guest bytes encode into the
        /// scratch instead.
        encodes: Vec<Option<usize>>,
    },
}

/// One guest decode planned whole: the descriptor
/// spelling and the cached pipeline that decodes it.
#[derive(Clone, Copy)]
pub(super) struct PlannedGuestDecode {
    pub(super) spec: GuestDecodeSpec,
    pub(super) pipeline: usize,
}

/// One plane patch planned whole: the group to write,
/// its cached pipeline, and where its entries - one
/// `vec4<u32>` a guest byte, scratch offset and sample
/// column, row and lane - sit in the scene arena.
pub(super) struct PlannedPlanePatch {
    pub(super) group: PlanePatchGroup,
    pub(super) pipeline: usize,
    pub(super) entries_offset: u64,
    pub(super) entries_bytes: u64,
}

/// A scratch byte count rounded up to whole words:
/// the fill that zeroes the scratch is a
/// `vkCmdFillBuffer`, whose size must be a multiple
/// of four, and the buffer the pool sizes from the
/// same count must hold the rounded fill whole.
pub(super) fn scratch_fill_bytes(bytes: u64) -> u64 {
    bytes.div_ceil(4).saturating_mul(4)
}

/// Whether two scratch parts must paint in pass order:
/// their byte spans overlap, or merely share a word.
/// An encode part writes its bytes by atomic
/// read-modify-write of the whole word they sit in, so
/// a copy landing in the same word's other bytes races
/// it even where the spans themselves are disjoint;
/// ordering only true overlaps would let the copy and
/// the encode's word land in either order and lose
/// bytes. Parts in disjoint words commute.
pub(super) fn scratch_spans_race(a: (u64, u64), b: (u64, u64)) -> bool {
    let word = |span: (u64, u64)| (span.0 & !3, scratch_fill_bytes(span.1));
    let (a, b) = (word(a), word(b));
    a.0 < b.1 && b.0 < a.1
}

impl ColourSamplePlan {
    /// Scratch bytes the byte-view copies stage through, or
    /// zero for a shader conversion: the descriptor's byte
    /// space, or a copy's whole pitched rows where those
    /// run past it by their last row's padding, rounded
    /// up to whole words for the fill that zeroes it.
    pub(super) fn scratch_bytes(&self, width: u32, height: u32) -> u64 {
        match self {
            Self::Shader { .. } | Self::SelfWindow { .. } => 0,
            Self::Byte {
                copies,
                row_bytes,
                offset,
                texel_bytes,
                decode,
                ..
            } => {
                // A decode reads whole words at the
                // descriptor's last byte: pad its space
                // to the word it names.
                let descriptor = *offset
                    + u64::from(height.saturating_sub(1)) * u64::from(*row_bytes)
                    + u64::from(width) * u64::from(*texel_bytes)
                    + if decode.is_some() { 3 } else { 0 };
                scratch_fill_bytes(
                    copies
                        .iter()
                        .map(|copy| {
                            copy.shift
                                + u64::from(copy.rows)
                                    * u64::from(copy.pitch_px)
                                    * u64::from(copy.guest_bpp)
                        })
                        .max()
                        .unwrap_or(0)
                        .max(descriptor),
                )
            }
        }
    }

    /// Whether the byte-view copies write every byte the
    /// descriptor upload reads: its tight rows only, at
    /// `offset` and `row_bytes` pitch. Where they do, the
    /// scratch buffer needs no zeroing first - padding
    /// between tight rows is never read, and every read
    /// byte is a copy's write whatever the buffer held.
    /// A shape this cannot prove covered answers false
    /// and keeps the zeroing, so the check may refuse a
    /// covered shape but never claim an uncovered one.
    pub(super) fn byte_rows_covered(&self, width: u32, height: u32) -> bool {
        let Self::Byte {
            copies,
            row_bytes,
            offset,
            texel_bytes,
            ..
        } = self
        else {
            return false;
        };
        let tight = u128::from(width) * u128::from(*texel_bytes);
        if tight == 0 || height == 0 {
            return true;
        }
        // Walking interval ends across copy rows: bounded,
        // so a pathological shape falls back to zeroing
        // instead of spending recording time proving it.
        let mut steps = 0u32;
        for row in 0..height {
            let start = u128::from(*offset) + u128::from(row) * u128::from(*row_bytes);
            let end = start + tight;
            let mut at = start;
            while at < end {
                steps += 1;
                if steps > 8192 {
                    return false;
                }
                let mut reach = at;
                for copy in copies {
                    let pitch = u128::from(copy.pitch_px) * u128::from(copy.guest_bpp);
                    let copy_tight =
                        u128::from(copy.source.width) * u128::from(copy.guest_bpp);
                    if pitch == 0 || copy_tight == 0 || at < u128::from(copy.shift) {
                        continue;
                    }
                    let copy_row = (at - u128::from(copy.shift)) / pitch;
                    if copy_row >= u128::from(copy.rows) {
                        continue;
                    }
                    let row_start = u128::from(copy.shift) + copy_row * pitch;
                    if at < row_start + copy_tight {
                        reach = reach.max(row_start + copy_tight);
                    }
                }
                if reach == at {
                    return false;
                }
                at = reach;
            }
        }
        true
    }
}

/// One cached colour-conversion pipeline, by spec: its
/// descriptor layout, module, layout, pipeline and the
/// single-attachment render pass it draws through. The
/// output is always RGBA8 UNORM; gamma samples it through
/// an sRGB view of the same texels.
pub(super) struct CachedColourConvert {
    pub(super) spec: ColourConvertSpec,
    pub(super) set_layout: vk::DescriptorSetLayout,
    pub(super) module: vk::ShaderModule,
    pub(super) layout: vk::PipelineLayout,
    pub(super) pipeline: vk::Pipeline,
    pub(super) render_pass: vk::RenderPass,
}

impl CachedColourConvert {
    pub(super) fn destroy(&self, device: &ash::Device) {
        // SAFETY: the owner idled the device first, and every
        // handle here was created on it by `colour_convert`.
        unsafe {
            device.destroy_pipeline(self.pipeline, None);
            device.destroy_pipeline_layout(self.layout, None);
            device.destroy_shader_module(self.module, None);
            device.destroy_descriptor_set_layout(self.set_layout, None);
            device.destroy_render_pass(self.render_pass, None);
        }
    }
}

/// One cached guest-decode pipeline, by spelling: its
/// descriptor layout, module, layout, pipeline and the
/// single-attachment render pass it draws through.
pub(super) struct CachedGuestDecode {
    pub(super) spec: GuestDecodeSpec,
    pub(super) set_layout: vk::DescriptorSetLayout,
    pub(super) module: vk::ShaderModule,
    pub(super) layout: vk::PipelineLayout,
    pub(super) pipeline: vk::Pipeline,
    pub(super) render_pass: vk::RenderPass,
}

impl CachedGuestDecode {
    pub(super) fn destroy(&self, device: &ash::Device) {
        // SAFETY: the owner idled the device first, and every
        // handle here was created on it by `guest_decode`.
        unsafe {
            device.destroy_pipeline(self.pipeline, None);
            device.destroy_pipeline_layout(self.layout, None);
            device.destroy_shader_module(self.module, None);
            device.destroy_descriptor_set_layout(self.set_layout, None);
            device.destroy_render_pass(self.render_pass, None);
        }
    }
}

/// One cached depth-conversion pipeline, by spec and output
/// format: its descriptor layout, module, layout, pipeline
/// and the single-attachment render pass it draws through.
pub(super) struct CachedDepthConvert {
    pub(super) spec: DepthSampleSpec,
    pub(super) format: vk::Format,
    /// The source surface's sample count and whether the
    /// descriptor names its stored grid: both change the
    /// conversion shader's load.
    pub(super) samples: u32,
    pub(super) expand: bool,
    pub(super) set_layout: vk::DescriptorSetLayout,
    pub(super) module: vk::ShaderModule,
    pub(super) layout: vk::PipelineLayout,
    pub(super) pipeline: vk::Pipeline,
    pub(super) render_pass: vk::RenderPass,
}

impl CachedDepthConvert {
    pub(super) fn destroy(&self, device: &ash::Device) {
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
pub(super) struct PlannedDraw {
    pub(super) pipeline: usize,
    /// The resident geometry buffers, where the blob went
    /// resident: `None` binds the scene arena at the offset
    /// beside it, a resident buffer binds at offset zero.
    pub(super) vertex_buffer: Option<vk::Buffer>,
    pub(super) vertex_offset: u64,
    /// The repacked row stride the pipeline binds, so
    /// recording can spell the vertex offset as a bound
    /// remainder plus a `vertexOffset` whole rows in.
    pub(super) packed_stride: u32,
    pub(super) index_buffer: Option<vk::Buffer>,
    pub(super) index_offset: u64,
    pub(super) index_count: u32,
    pub(super) index_type: vk::IndexType,
    /// `(set, binding, arena offset, range, type)` buffer
    /// bindings: SA and depth uniforms, memory windows uniform
    /// or storage as the linked module declared them.
    pub(super) uniforms: Vec<(u32, u32, u64, u64, vk::DescriptorType)>,
    /// `(binding in set 2, texture index, sampler)` sampled images;
    /// the sampler binding follows each image binding.
    pub(super) textures: Vec<(u32, usize, vk::Sampler)>,
    pub(super) viewport: vk::Viewport,
    pub(super) scissor: vk::Rect2D,
    pub(super) stencil_refs: (u32, u32),
    /// Arena offset of this draw's depth block, patched with the clip
    /// verdict once every draw has planned (see `plan_scene`).
    pub(super) depth_block_offset: u64,
    pub(super) pair_key: u64,
    pub(super) viewport_enabled: bool,
    /// The draw reads the destination colour: execution
    /// copies the attachment before it and binds the copy.
    pub(super) needs_dest: bool,
    /// Live self-window textures to refill from the
    /// attachment in a cut before this draw.
    pub(super) self_refills: Vec<usize>,
}

/// What a scene's colour target starts from: a clear, the
/// exact image an earlier pass or frame left in that target
/// copied in on the GPU - an F11F11F10 seed forcing its
/// unstored alpha lane on the GPU as it lands - or its
/// materialised bytes where only those are held. Depth
/// and stencil have their own start: a clear,
/// or the retained surface a FORCE_LOAD scene names (see
/// `DepthIntent`).
pub(super) enum ColourStart {
    Clear([f32; 4]),
    LoadGpu(ColourRef),
    LoadCpu(Arc<[u8]>),
    /// The standing overlay composed on the GPU into
    /// the attachment itself, where the CPU seed would
    /// materialise its surfaces, reconstruct its bytes
    /// and upload them: the same seed, spelled where
    /// the surfaces already rest.
    LoadSeed(SeedPlan),
}

/// One GPU overlap seed, judged whole at chain start:
/// standing surfaces copied or encoded in pass
/// order into the scratch byte space and decoded per
/// texel under the target's own descriptor, or the one
/// surface the descriptor names converted through the
/// shader that replays its guest encode and the
/// descriptor's decode. Either writes the attachment
/// the load pass then reads, byte-identical to the CPU
/// seed's upload.
pub(super) enum SeedPlan {
    Decode {
        copies: Vec<ByteCopy>,
        row_bytes: u32,
        offset: u64,
        texel_bytes: u32,
        spec: GuestDecodeSpec,
    },
    Convert {
        spec: ColourConvertSpec,
        source: ColourRef,
    },
}

impl SeedPlan {
    /// Scratch bytes the decode copies stage through,
    /// as [`ColourSamplePlan::scratch_bytes`] spells
    /// them; a conversion stages none.
    pub(super) fn scratch_bytes(&self, width: u32, height: u32) -> u64 {
        match self {
            Self::Convert { .. } => 0,
            Self::Decode {
                copies,
                row_bytes,
                offset,
                texel_bytes,
                ..
            } => {
                let descriptor = *offset
                    + u64::from(height.saturating_sub(1)) * u64::from(*row_bytes)
                    + u64::from(width) * u64::from(*texel_bytes)
                    + 3;
                scratch_fill_bytes(
                    copies
                        .iter()
                        .map(|copy| {
                            copy.shift
                                + u64::from(copy.rows)
                                    * u64::from(copy.pitch_px)
                                    * u64::from(copy.guest_bpp)
                        })
                        .max()
                        .unwrap_or(0)
                        .max(descriptor),
                )
            }
        }
    }
}

impl ColourStart {
    pub(super) fn loads(&self) -> bool {
        !matches!(self, Self::Clear(_))
    }

    /// A multisampled GPU load whose retained image may
    /// bind directly as the seed texture, deleting the
    /// copy into a separate seed image.
    pub(super) fn seed_direct(&self, samples: u32) -> bool {
        samples > 1
            && matches!(self, Self::LoadGpu(colour) if colour.sampleable)
    }
}

/// One retained depth-stencil surface's identity: guest depth
/// address, raster extent, the Vulkan depth format it was
/// stored in and its sample count. A load at another extent,
/// format or count is another surface, not a reinterpretation
/// of this one: per-sample depth has no exact spelling at a
/// different count.
pub(super) type DepthKey = (u32, u32, u32, i32, u32);

#[cfg(test)]
pub(super) fn depth_key(addr: u32, width: u32, height: u32, format: vk::Format) -> DepthKey {
    depth_key_samples(addr, width, height, format, 1)
}

pub(super) fn depth_key_samples(
    addr: u32,
    width: u32,
    height: u32,
    format: vk::Format,
    samples: u32,
) -> DepthKey {
    (addr, width, height, format.as_raw(), samples)
}

/// Estimated retained size of one depth-stencil surface, at the
/// widest format this renderer chooses: the cap accounting only,
/// never a guest layout claim.
pub(super) fn depth_bytes(width: u32, height: u32, samples: u32) -> usize {
    (width as usize)
        .saturating_mul(height as usize)
        .saturating_mul(samples.max(1) as usize)
        .saturating_mul(8)
}

/// Retained depth-stencil cap, as for colour: a display-sized
/// surface is about 4 MiB at the estimate above, so this holds a
/// deferred frame's hand-offs without growing without bound.
pub(super) const DEPTH_RETAINED_CAP: usize = 64 << 20;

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
pub(super) struct DepthIntent {
    pub(super) load: Option<DepthKey>,
    pub(super) store: Option<DepthKey>,
}

pub(super) fn depth_intent(
    scene: &RenderScene,
    width: u32,
    height: u32,
    format: vk::Format,
    samples: u32,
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
        depth_key_samples(from, width, height, format, samples)
    });
    let store =
        (scene.zls_control & 0x4 != 0)
            .then(|| depth_key_samples(scene.depth_addr, width, height, format, samples));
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
pub(super) struct DepthStore<T> {
    pub(super) entries: HashMap<DepthKey, DepthEntry<T>>,
    pub(super) bytes: usize,
    pub(super) frame: u64,
    /// Staging order, so a commit drains in pass order: cap
    /// eviction and cross-surface invalidation then replay the
    /// chain's writes in the order the guest made them.
    pub(super) next_seq: u64,
}

pub(super) struct DepthEntry<T> {
    pub(super) payload: T,
    /// The separate stencil plane's guest address, 0 when the
    /// surface has none: invalidation and stencil sampling name
    /// the surface by it, the key names only the depth plane.
    pub(super) stencil_addr: u32,
    pub(super) bytes: usize,
    pub(super) touched: u64,
    pub(super) seq: u64,
}

/// A retained surface's guest byte extent, for overlap: the depth
/// plane at four bytes a texel. Invalidation alone prices a
/// surface this way - the key spells no guest format or stride
/// to price exact, and over-wide there only retires a retained
/// surface early, never refuses or binds stale bytes. A claim
/// judgement prices [`depth_plane_ranges_or_sample`] instead.
pub(super) fn depth_guest_bytes(key: DepthKey) -> u64 {
    (key.1 as u64)
        .saturating_mul(key.2 as u64)
        .saturating_mul(u64::from(key.4.max(1)))
        .saturating_mul(4)
}

/// A retained surface's stencil plane extent: one byte a texel.
pub(super) fn stencil_guest_bytes(key: DepthKey) -> u64 {
    (key.1 as u64)
        .saturating_mul(key.2 as u64)
        .saturating_mul(u64::from(key.4.max(1)))
}

/// Whether either plane of the surface `key` and `stencil_addr`
/// name overlaps a guest range.
pub(super) fn surface_overlaps(key: DepthKey, stencil_addr: u32, addr: u32, range: u64) -> bool {
    ranges_overlap(addr, range, key.0, depth_guest_bytes(key))
        || ranges_overlap(addr, range, stencil_addr, stencil_guest_bytes(key))
}

impl<T> DepthStore<T> {
    pub(super) fn new() -> Self {
        Self {
            entries: HashMap::new(),
            bytes: 0,
            frame: 0,
            next_seq: 0,
        }
    }

    /// A new frame chain: age the store and drop surfaces
    /// nothing has touched past the reclaim horizon.
    pub(super) fn begin_frame(&mut self, destroy: &mut dyn FnMut(T)) {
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

    pub(super) fn peek(&self, key: &DepthKey) -> Option<&T> {
        self.entries.get(key).map(|entry| &entry.payload)
    }

    /// Mark a surface used this frame, so a hand-off a title
    /// makes every frame never ages out under it.
    pub(super) fn touch(&mut self, key: &DepthKey) {
        if let Some(entry) = self.entries.get_mut(key) {
            entry.touched = self.frame;
        }
    }

    /// Remove one surface whole, for an in-place load whose
    /// pass stores it back under the same key at finish.
    pub(super) fn take(&mut self, key: &DepthKey) -> Option<T> {
        self.entries.remove(key).map(|entry| {
            self.bytes -= entry.bytes;
            entry.payload
        })
    }

    /// Stage a store inside a chain: replace the same surface
    /// and invalidate overlapping ones, but enforce no cap - a
    /// later pass in the chain may still load what was staged,
    /// and the cap is a commit-time bound.
    pub(super) fn stage(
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
    pub(super) fn record(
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
    pub(super) fn invalidate_range(&mut self, addr: u32, range: u64, destroy: &mut dyn FnMut(T)) {
        self.invalidate_range_except(addr, range, None, destroy);
    }

    /// As `invalidate_range`, sparing one key: the surface the
    /// same pass just staged, whose store is the later write
    /// when a pass's colour and depth surfaces overlap.
    pub(super) fn invalidate_range_except(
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
    pub(super) fn invalidate_overlapping(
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
    pub(super) fn discard(&mut self, destroy: &mut dyn FnMut(T)) {
        self.bytes = 0;
        for (_, entry) in self.entries.drain() {
            destroy(entry.payload);
        }
    }

    /// Take every staged surface out for commit in staging
    /// order, so the commit replays the chain's stores in pass
    /// order rather than hash order.
    pub(super) fn drain(&mut self) -> Vec<(DepthKey, DepthEntry<T>)> {
        self.bytes = 0;
        let mut staged: Vec<(DepthKey, DepthEntry<T>)> = self.entries.drain().collect();
        staged.sort_by_key(|(_, entry)| entry.seq);
        staged
    }
}

/// The surface a FORCE_LOAD starts from: a store staged
/// earlier in the chain is the newest at its key, and the
/// committed store answers otherwise.
pub(super) fn depth_load<'a, T>(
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
pub(super) fn stage_depth<T>(
    pending: &mut DepthStore<T>,
    committed: &mut DepthStore<T>,
    sampled: &mut DepthStore<T>,
    retained: &mut RetainedTargets,
    key: DepthKey,
    stencil_addr: u32,
    payload: T,
    bytes: usize,
    destroy: &mut dyn FnMut(T),
    destroy_colour: &mut dyn FnMut(ColourImage),
) {
    pending.stage(key, stencil_addr, payload, bytes, destroy);
    committed.invalidate_overlapping(key, stencil_addr, destroy);
    // The stored surface is the newest at its planes: an older
    // surface kept only for a sample there no longer answers.
    sampled.invalidate_range(key.0, depth_guest_bytes(key), destroy);
    sampled.invalidate_range(stencil_addr, stencil_guest_bytes(key), destroy);
    retained.invalidate_range(key.0, depth_guest_bytes(key), destroy_colour);
    retained.invalidate_range(stencil_addr, stencil_guest_bytes(key), destroy_colour);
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
pub(super) fn colour_written<T>(
    pending: &mut DepthStore<T>,
    committed: &mut DepthStore<T>,
    sampled: &mut DepthStore<T>,
    retained: &mut RetainedTargets,
    addr: u32,
    range: u64,
    keep_pending: Option<DepthKey>,
    keep_sampled: Option<DepthKey>,
    destroy: &mut dyn FnMut(T),
    destroy_colour: &mut dyn FnMut(ColourImage),
) {
    pending.invalidate_range_except(addr, range, keep_pending, destroy);
    committed.invalidate_range(addr, range, destroy);
    sampled.invalidate_range_except(addr, range, keep_sampled, destroy);
    retained.invalidate_range(addr, range, destroy_colour);
}

/// Record one drawn pass's colour at chain commit, retiring
/// committed depth its target overwrites. Pending depth is
/// untouched: a store staged after this colour pass is the
/// later write and commits behind the record, retiring the
/// colour in turn; a store staged before it was already
/// retired when the colour pass drew.
pub(super) fn record_colour<T>(
    retained: &mut RetainedTargets,
    committed: &mut DepthStore<T>,
    key: RetainedKey,
    gpu: Option<ColourImage>,
    cpu: Option<Arc<[u8]>>,
    bytes: usize,
    destroy: &mut dyn FnMut(T),
    destroy_colour: &mut dyn FnMut(ColourImage),
) {
    retained.record(key, gpu, cpu, bytes, destroy_colour);
    committed.invalidate_range(key.0, surface_bytes(key.3, key.1, key.2, key.4), destroy);
}

/// Commit a drawn chain's staged depth stores in pass order,
/// retiring retained colour each depth surface overwrites -
/// including colour recorded at this same commit from a pass
/// the store followed. A store too large for the cap still
/// wrote its guest surface, so its colour goes whether or not
/// the depth itself is kept.
pub(super) fn commit_depth<T>(
    pending: &mut DepthStore<T>,
    committed: &mut DepthStore<T>,
    retained: &mut RetainedTargets,
    keep_colour_addr: Option<u32>,
    destroy: &mut dyn FnMut(T),
    destroy_colour: &mut dyn FnMut(ColourImage),
) {
    for (key, entry) in pending.drain() {
        retained.invalidate_range_except_addr(
            key.0,
            depth_guest_bytes(key),
            keep_colour_addr,
            destroy_colour,
        );
        retained.invalidate_range_except_addr(
            entry.stencil_addr,
            stencil_guest_bytes(key),
            keep_colour_addr,
            destroy_colour,
        );
        committed.record(key, entry.stencil_addr, entry.payload, entry.bytes, destroy);
    }
}

/// The guest range a scene's depth store writes, when it
/// stores at all: the same gates `depth_intent` spells, at the
/// colour target's extent, which is the depth attachment's.
pub(super) fn depth_store_range(scene: &RenderScene, zls_on: bool) -> Option<(u32, u64)> {
    if !zls_on || scene.depth_addr == 0 || scene.draws.is_empty() || scene.zls_control & 0x4 == 0 {
        return None;
    }
    let (extent, samples) = match scene.target.as_ref() {
        Some(target) => ((target.width, target.height), scene_samples(target)),
        None => (depth_only_extent(scene)?, 1),
    };
    Some((
        scene.depth_addr,
        (extent.0 as u64)
            .saturating_mul(extent.1 as u64)
            .saturating_mul(u64::from(samples))
            .saturating_mul(4),
    ))
}

/// One scene's depth writeback, planned whole: the guest
/// planes it names and the stride their rows land at.
/// `width`/`height` are the stored extent the planes hold:
/// the sample grid where the pass rasterised at the
/// guest's multisample count, the raster extent at one
/// sample. `samples` is that raster count.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct DepthWritebackPlan {
    pub(super) depth_addr: u32,
    pub(super) stencil_addr: u32,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) stride_samples: u32,
    pub(super) samples: u32,
    pub(super) write_depth: bool,
    pub(super) write_stencil: bool,
    /// The guest depth sample form, by `zlsControl` format.
    pub(super) guest_format: u32,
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
/// in samples at bits 10:3 as `stride / 32 - 1`. A
/// depth-only pass plans at its depth extent, one
/// sample: the Android head plans the same surface from
/// the captured extent, so the harvest pairs.
pub(super) fn depth_writeback_plan(
    scene: &RenderScene,
    zls_on: bool,
    cap_texels: u32,
) -> Option<DepthWritebackPlan> {
    depth_writeback_plan_mode(
        scene,
        zls_on,
        cap_texels,
        vitars_platform::knobs::msaa_mode(),
    )
}

/// As [`depth_writeback_plan`], at a named anti-aliasing
/// mode: the guest planes hold the guest count's sample
/// grid whatever the colour surface stores, so only a
/// pass rasterised at that count spells them exact. A
/// forced count of its own has no exact spelling at the
/// guest grid and the writeback is held back by name; one
/// sample (the setting off, a raw64 surface) keeps the
/// raster-extent writeback those paths already land.
pub(super) fn depth_writeback_plan_mode(
    scene: &RenderScene,
    zls_on: bool,
    cap_texels: u32,
    mode: vitars_platform::knobs::MsaaMode,
) -> Option<DepthWritebackPlan> {
    if cap_texels == 0 || depth_store_range(scene, zls_on).is_none() {
        return None;
    }
    // A depth-only pass names its extent through the
    // depth surface alone and rasterises at one sample:
    // the capture carries no count for it.
    let (extent, guest_samples, samples) = match scene.target.as_ref() {
        Some(target) => {
            let guest_samples = match target.multisample {
                0 => 1,
                1 => 2,
                2 => 4,
                _ => return None,
            };
            let samples = if vitars_platform::gpu::raw64_color_format(target.format) {
                1
            } else {
                target_sample_count(target.multisample, target.msaa_downscale, mode)
                    .unwrap_or(1)
            };
            ((target.width, target.height), guest_samples, samples)
        }
        None => (depth_only_extent(scene)?, 1, 1),
    };
    if samples > 1 && samples != guest_samples {
        note_once(format!(
            "depth writeback held back at {:#x}: rasterised at {samples} samples \
             where the guest planes hold the {guest_samples}-sample grid",
            scene.depth_addr
        ));
        return None;
    }
    let (scale_x, scale_y) = sample_scale_for_count(samples);
    let (width, height) = (
        extent.0.saturating_mul(scale_x),
        extent.1.saturating_mul(scale_y),
    );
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
        samples,
        write_depth,
        write_stencil,
        guest_format,
    })
}

/// The guest ranges one scene's depth planes occupy,
/// depth plane then stencil plane, each at its own stride
/// and sample width: a strided row lands far past the
/// tight extent, and an unknown format is taken at the
/// widest sample so an overlap is never missed. A packed
/// surface holds no separate stencil plane; a
/// stencil-only surface no depth plane; a D16 plane two
/// bytes a sample, ending where the next surface begins
/// rather than claiming it at four. The planes occupy
/// their ranges whether or not the pass stores them: a
/// retained surface a later pass samples is the same
/// guest allocation. `None` where no extent states the
/// plane's size.
pub(super) fn depth_plane_ranges(scene: &RenderScene) -> Option<[(u32, u64); 2]> {
    // A depth-only plane lands at its depth extent, one
    // sample, as it rasterised.
    let (extent, samples) = match scene.target.as_ref() {
        Some(target) => ((target.width, target.height), scene_samples(target)),
        None => (depth_only_extent(scene)?, 1),
    };
    // Rows land at the stored height: a multisampled
    // plane's rows are sample rows. A stride spelling
    // under the stored width never shrinks the range
    // below the tight extent the plane holds.
    let (scale_x, scale_y) = sample_scale_for_count(samples);
    let stride =
        ((((scene.zls_control >> 3) & 0xff) + 1) * 32).max(extent.0.saturating_mul(scale_x));
    let rows = |sample: u64| {
        (stride as u64)
            .saturating_mul(sample)
            .saturating_mul(u64::from(extent.1) * u64::from(scale_y))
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

/// [`depth_plane_ranges`] for a claim judgement, where
/// an extentless plane claims one widest sample at each
/// address it names, as it did at the default extent:
/// every refusal pricing a plane spells it this way, so
/// no site prices four bytes a texel plus a stencil
/// texel the format never wrote.
pub(super) fn depth_plane_ranges_or_sample(scene: &RenderScene) -> [(u32, u64); 2] {
    depth_plane_ranges(scene).unwrap_or([(scene.depth_addr, 4), (scene.stencil_addr, 1)])
}

/// The injectable plane writer one scene spells, where
/// its guest form is known exactly: a published format,
/// one sample (a multisampled plane's guest grid is the
/// sample rows, whose aspect copy is a separate path
/// the mixed reconstruction does not take), a stated
/// extent, and the stencil plane named where the format
/// writes one separately. The type field spells
/// `LINEAR` (0), whose tight rows inject whole, or
/// `TILED` (0x11000), whose origin segment alone
/// injects - the measured writer is tiled, its first
/// four guest bytes the descriptor's last texel, and
/// the layout past the first tile row is not
/// established in this tree (see [`PlaneLayout`]). An
/// unknown format, a type value neither of those, or a
/// multisampled plane returns `None`: its bytes have
/// no established guest form here and a descriptor
/// crossing it refuses as it always has. Whole-plane
/// consumers keep their own linear rule: the depth
/// writeback and the stencil mirror still refuse a
/// tiled plane whole, and an exact plane sample reads
/// the retained image by address and extent, where
/// the guest layout never enters.
pub(super) fn plane_writer(scene: &RenderScene) -> Option<PlaneWriter> {
    let layout = match scene.zls_control & 0x0001_1000 {
        0 => PlaneLayout::Linear,
        0x0001_1000 => PlaneLayout::Tiled,
        _ => return None,
    };
    if scene.depth_addr == 0 {
        return None;
    }
    let guest_format = scene.zls_control & 0x07EE_E000;
    match guest_format {
        // DF32, DF32M, D16, packed S8D24: no separate
        // stencil plane to name.
        0x0004_4000 | 0x000C_C000 | 0x0244_4000 | 0x0126_6000 => {}
        // DF32_S8, DF32M_S8, S8: the stencil plane is
        // named or its bytes are nowhere to inject from.
        0x0006_6000 | 0x000E_E000 | 0x0002_2000 if scene.stencil_addr != 0 => {}
        _ => return None,
    }
    let (width, height, samples) = match scene.target.as_ref() {
        Some(target) => (target.width, target.height, scene_samples(target)),
        None => {
            let (width, height) = depth_only_extent(scene)?;
            (width, height, 1)
        }
    };
    if width == 0 || height == 0 || samples != 1 {
        return None;
    }
    Some(PlaneWriter {
        depth_addr: scene.depth_addr,
        stencil_addr: scene.stencil_addr,
        width,
        height,
        stride_samples: ((((scene.zls_control >> 3) & 0xff) + 1) * 32).max(width),
        guest_format,
        layout,
    })
}

/// The guest ranges one scene's depth store writes: its
/// planes' ranges, where it stores at all.
pub(super) fn depth_store_ranges(scene: &RenderScene, zls_on: bool) -> Option<[(u32, u64); 2]> {
    depth_store_range(scene, zls_on)?;
    depth_plane_ranges(scene)
}

/// Whether a later pass writes over either plane of a planned
/// depth writeback - colour or a depth store, either plane
/// against either - so the store is no longer the surface's
/// final contents and its bytes must not be written back over
/// the later write.
pub(super) fn depth_writeback_superseded(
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
                        target_bytes(target),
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
pub(super) fn encode_guest_depth(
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
pub(super) fn depth_copy_texel_bytes(format: vk::Format) -> Option<u64> {
    match format {
        vk::Format::D32_SFLOAT_S8_UINT | vk::Format::D24_UNORM_S8_UINT | vk::Format::D32_SFLOAT => {
            Some(4)
        }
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
pub(super) fn mark_superseded(
    ranges: &[(u32, u64)],
    live: &mut [bool],
    addr: u32,
    range: u64,
    keep: Option<usize>,
) {
    for (index, ((target_addr, target_range), live)) in
        ranges.iter().zip(live.iter_mut()).enumerate()
    {
        // The final composite keeps standing over its own
        // depth store: the store aliases the picture the
        // chain presents, and retiring it leaves the frame
        // with no final image at all - black where the
        // composite drew. An earlier surface a store
        // overwrites still ends, as guest bytes say.
        if Some(index) != keep && ranges_overlap(addr, range, *target_addr, *target_range) {
            *live = false;
        }
    }
}

/// Mark what one scene's depth store supersedes, at the
/// ranges its guest format actually writes: a depth-only
/// format writes no stencil plane however its stencil
/// address aliases a colour surface, a stencil-only
/// format no depth plane, and each plane lands at its
/// own stride. Pricing both planes tight and always
/// retired colour surfaces no store ever touched.
pub(super) fn mark_depth_store_superseded(
    ranges: &[(u32, u64)],
    live: &mut [bool],
    scene: &RenderScene,
    zls_on: bool,
    keep: Option<usize>,
) {
    if let Some(store_ranges) = depth_store_ranges(scene, zls_on) {
        for (addr, range) in store_ranges {
            mark_superseded(ranges, live, addr, range, keep);
        }
    }
}

/// Which plane of a retained depth-stencil surface a texture
/// binding names.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum DepthPlane {
    Depth,
    Stencil,
}

/// A guest texture descriptor that names a depth or stencil
/// plane exactly: the base format and swizzle selector the
/// conversion must reproduce. The formats are the ones a depth
/// surface is sampled through, as the CPU decode spells them:
/// `F32`/`F32M` (0x12/0x13, one float lane routed by SWIZZLE1),
/// `X8U24` (0x15, a stencil byte over a 24-bit depth,
/// routed by SWIZZLE2) and `U16` (0x09, a 16-bit unorm lane
/// routed by SWIZZLE1, the D16 surface's own spelling) for
/// the depth plane, and `U8` (0x00, SWIZZLE1) for a separate
/// stencil plane.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct DepthSampleSpec {
    pub(super) plane: DepthPlane,
    pub(super) base_format: u32,
    pub(super) selector: u32,
}

impl DepthSampleSpec {
    /// Whether the conversion reads the stencil aspect.
    pub(super) fn needs_stencil(self) -> bool {
        self.plane == DepthPlane::Stencil || self.base_format == 0x15
    }

    /// Whether the conversion reads the depth aspect.
    pub(super) fn needs_depth(self) -> bool {
        self.plane == DepthPlane::Depth
    }
}

/// The depth-sample spec a texture descriptor declares, or
/// `None` when it is not the exact shape of a plane sample:
/// one face, one level (a depth surface has no mip chain to
/// read), optionally guest bytes nothing wrote (the witness
/// that the surface lives on the GPU, as for a rendered
/// target), no gamma decode, no compressed or planar payload, and a row
/// pitch at least the tight pitch of the plane it names - a
/// wider pitch is the surface's own stride spelling, whose
/// padding the tight converted image replaces, so the texel
/// grid is still exact. A descriptor that fails any of these
/// is an ordinary texture or a reinterpretation, never a
/// plane sample. The witness is waived only for a sample
/// whose plane an earlier pass in the same chain wrote: the
/// chain proves which surface the address names, whatever an
/// earlier frame or allocation left in guest memory. A sample
/// only a previous frame's retained surface answers still
/// needs it, so a recycled allocation the guest wrote is
/// never claimed for that surface.
pub(super) fn depth_sample_shape(
    texture: &GxmTexture,
    require_unwritten: bool,
) -> Option<DepthSampleSpec> {
    if texture.faces != 1
        || texture.levels > 1
        || (require_unwritten && !texture.guest_bytes_unwritten)
        || texture.gamma
        // F32/F32M descriptors widen to the half seam
        // as ordinary textures; the plane sample is the
        // same descriptor either way.
        || !(texture.texel == TexelSeam::Rgba8
            || (matches!(texture.base_format, 0x12 | 0x13)
                && texture.texel == TexelSeam::Rgba16Float))
        || texture.width == 0
        || texture.height == 0
        || texture.compressed.is_some()
        || texture.raw.is_some()
        || texture.planar_yuv.is_some()
    {
        return None;
    }
    let selector = (texture.swizzle >> 12) & 0x7;
    let (plane, tight_row_bytes) = match texture.base_format {
        0x12 | 0x13 => (DepthPlane::Depth, texture.width.checked_mul(4)?),
        // X8U24 names its two lanes SD or DS; no other selector
        // is established for it.
        0x15 if selector <= 1 => (DepthPlane::Depth, texture.width.checked_mul(4)?),
        0x09 => (DepthPlane::Depth, texture.width.checked_mul(2)?),
        0x00 => (DepthPlane::Stencil, texture.width),
        _ => return None,
    };
    if texture.row_bytes < tight_row_bytes {
        return None;
    }
    Some(DepthSampleSpec {
        plane,
        base_format: texture.base_format,
        selector,
    })
}

/// Which passes a later pass samples the depth or
/// stencil of, by exact descriptor: the writer retains
/// its surface for the chain even when the guest never
/// stores it. One reverse pass collects the later
/// bindings' exact-sample keys; judging every pass
/// against every later draw again was quadratic in the
/// chain's scenes for the same verdict. A later
/// descriptor crossing from an earlier colour surface
/// into this pass's planes retains it the same way: the
/// mixed reconstruction injects its guest bytes where
/// the plane wrote last, and skipping the writer would
/// leave that tail reading the overlay's zero grace.
/// That judgement is deliberately the cheap superset -
/// a known-format plane, a reconstruction-shaped
/// descriptor tight-crossing it and overlapping an
/// earlier colour surface - and substitution decides
/// exactness whole.
pub(super) fn retain_depth_flags(scenes: &[RenderScene]) -> Vec<bool> {
    let mut later: std::collections::HashSet<(u32, u32, u32, DepthPlane)> =
        std::collections::HashSet::new();
    // Later plane addresses at any extent, for a writer
    // whose extent nothing states: a binding naming its
    // plane cannot be proved another surface's, so the
    // skip guard retains it.
    let mut later_planes: std::collections::HashSet<(u32, DepthPlane)> =
        std::collections::HashSet::new();
    // Later descriptors a mixed reconstruction could
    // spell, whole: their tight rows decide the crossing.
    let mut later_mixed: Vec<GxmTexture> = Vec::new();
    let mut flags = vec![false; scenes.len()];
    for (index, scene) in scenes.iter().enumerate().rev() {
        // The extents a later descriptor may name this
        // pass's planes at: the colour target's raster
        // and stored grids, or a depth-only pass's depth
        // extent. No target and no depth extent leaves
        // the extent unstated, judged by address alone.
        let extents: Option<[(u32, u32); 2]> =
            if scene.depth_addr == 0 && scene.stencil_addr == 0 {
                None
            } else {
                match scene.target.as_ref() {
                    Some(target) => {
                        let (scale_x, scale_y) =
                            sample_scale_for_count(scene_samples(target));
                        Some([
                            (target.width, target.height),
                            (
                                target.width.saturating_mul(scale_x),
                                target.height.saturating_mul(scale_y),
                            ),
                        ])
                    }
                    None => scene.depth_extent.map(|extent| [extent, extent]),
                }
            };
        let colour_addr = scene.target.as_ref().map_or(0, |target| target.data_addr);
        let plane = |addr: u32, plane: DepthPlane| {
            addr != 0
                && addr != colour_addr
                && match extents {
                    Some(extents) => extents
                        .iter()
                        .any(|&(width, height)| later.contains(&(addr, width, height, plane))),
                    None => later_planes.contains(&(addr, plane)),
                }
        };
        flags[index] = plane(scene.depth_addr, DepthPlane::Depth)
            || plane(scene.stencil_addr, DepthPlane::Stencil);
        if !flags[index] && let Some(writer) = plane_writer(scene) {
            flags[index] = later_mixed.iter().any(|texture| {
                writer.ranges().iter().any(|&(addr, bytes)| {
                    descriptor_tight_intersects_range(texture, addr, bytes)
                }) && scenes[..index].iter().any(|earlier| {
                    earlier.target.as_ref().is_some_and(|target| {
                        ranges_overlap(
                            texture.data_addr,
                            texture_guest_bytes(texture),
                            target.data_addr,
                            target_bytes(target),
                        )
                    })
                })
            });
        }
        for bound in scene
            .draws
            .iter()
            .filter(|draw| draw_rasterises(scene, draw))
            .filter_map(|draw| draw.gxp.as_ref())
            .flat_map(|gxp| gxp.textures.iter().chain(gxp.vertex_textures.iter()))
        {
            if let Some(spec) = depth_sample_shape(&bound.tex, false) {
                later.insert((
                    bound.tex.data_addr,
                    bound.tex.width,
                    bound.tex.height,
                    spec.plane,
                ));
                later_planes.insert((bound.tex.data_addr, spec.plane));
            }
            if bound.tex.faces == 1
                && bound.tex.compressed.is_none()
                && bound.tex.planar_yuv.is_none()
                && descriptor_bytes(bound.tex.base_format).is_some()
                && !later_mixed.iter().any(|held| {
                    held.data_addr == bound.tex.data_addr
                        && held.width == bound.tex.width
                        && held.height == bound.tex.height
                        && held.row_bytes == bound.tex.row_bytes
                        && held.base_format == bound.tex.base_format
                })
            {
                later_mixed.push(bound.tex.clone());
            }
        }
    }
    flags
}

/// Which store a sampled surface was found in, newest first:
/// a surface retained for sampling this chain, a store staged
/// this chain, then the committed surface an earlier frame
/// stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum DepthSampleSource {
    Sampled,
    Pending,
    Committed,
}

/// The retained surface a plane sample names, by plane
/// address and exact extent, in newest-first store order.
pub(super) fn depth_sample_lookup<'a, T>(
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
            let (scale_x, scale_y) = sample_scale_for_count(key.4);
            let raster = key.1 == width && key.2 == height;
            let stored = key.1.saturating_mul(scale_x) == width
                && key.2.saturating_mul(scale_y) == height;
            (plane_addr == addr && plane_addr != 0 && (raster || stored))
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
/// texel holds, and U16 its one lane over the 16 bits.
pub(super) fn depth_convert_routing(spec: DepthSampleSpec) -> String {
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
        (DepthPlane::Depth, 0x09) => swizzle1("d16"),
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
pub(super) fn depth_convert_wgsl(spec: DepthSampleSpec, samples: u32, expand: bool) -> String {
    // A multisampled source loads per sample: the stored
    // grid's own sample where the descriptor names it,
    // sample zero at the raster extent otherwise.
    let (scale_x, scale_y) = sample_scale_for_count(samples);
    let mut wgsl = String::new();
    if spec.needs_depth() {
        wgsl.push_str(if samples > 1 {
            "@group(0) @binding(0) var depth_tex: texture_depth_multisampled_2d;
"
        } else {
            "@group(0) @binding(0) var depth_tex: texture_depth_2d;
"
        });
    }
    if spec.needs_stencil() {
        wgsl.push_str(if samples > 1 {
            "@group(0) @binding(1) var stencil_tex: texture_multisampled_2d<u32>;
"
        } else {
            "@group(0) @binding(1) var stencil_tex: texture_2d<u32>;
"
        });
    }
    wgsl.push_str(
        "@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
             let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
             return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
         }
         @fragment fn fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
",
    );
    if expand && samples > 1 {
        wgsl.push_str(&format!(
            "    let grid = vec2<u32>(pos.xy);
             let at = vec2<i32>(grid / vec2<u32>({scale_x}u, {scale_y}u));
             let sample = (grid.y % {scale_y}u) * {scale_x}u + (grid.x % {scale_x}u);
"
        ));
    } else {
        wgsl.push_str(
            "    let at = vec2<i32>(pos.xy);
             let sample = 0u;
",
        );
    }
    if spec.needs_depth() {
        wgsl.push_str(
            "    let d = textureLoad(depth_tex, at, sample);
",
        );
        if spec.base_format == 0x15 {
            wgsl.push_str(
                "    let d24 = round(clamp(d, 0.0, 1.0) * 16777215.0) / 16777215.0;
",
            );
        }
        if spec.base_format == 0x09 {
            wgsl.push_str(
                "    let d16 = round(clamp(d, 0.0, 1.0) * 65535.0) / 65535.0;
",
            );
        }
    }
    if spec.needs_stencil() {
        wgsl.push_str(
            "    let s = f32(textureLoad(stencil_tex, at, sample).r) / 255.0;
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

/// One retained depth-stencil image, its memory and the
/// attachment view of its whole aspect. The image rests in
/// transfer-source layout between uses; a conversion reads
/// one plane through a view made for that scene alone. The
/// shape rides along so a replaced surface returns to the
/// pool a later store of the same shape reuses, as a
/// retained colour image does: creating the image, its
/// memory and its view a store, every frame, was steady
/// driver work no pool served.
pub(super) struct DepthImage {
    pub(super) image: vk::Image,
    pub(super) memory: vk::DeviceMemory,
    pub(super) view: vk::ImageView,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) format: vk::Format,
    pub(super) samples: u32,
    /// Created with sampled usage, for a later conversion
    /// to read; a pooled image without it never serves a
    /// store that needs it.
    pub(super) sampleable: bool,
}

impl DepthImage {
    pub(super) fn destroy(&self, device: &ash::Device) {
        // SAFETY: the owner idled the device or waited the fence
        // of the last submission naming this image, and it was
        // created on this device.
        unsafe {
            device.destroy_image_view(self.view, None);
            device.destroy_image(self.image, None);
            device.free_memory(self.memory, None);
        }
    }
}

/// Pooled retained depth images kept for reuse by shape,
/// by count and by estimated bytes, as the colour pool
/// bounds its own.
const DEPTH_POOL_CAP: usize = 12;
const DEPTH_POOL_BYTES: u64 = 32 << 20;

/// Return a replaced retained depth image to the pool for
/// a later store of the same shape, or destroy it past
/// the cap. The caller proved nothing submitted still
/// names it.
pub(super) fn recycle_depth(
    pool: &mut Vec<DepthImage>,
    device: &ash::Device,
    image: DepthImage,
) {
    let held: u64 = pool
        .iter()
        .map(|held| depth_bytes(held.width, held.height, held.samples) as u64)
        .sum();
    if pool.len() >= DEPTH_POOL_CAP
        || held + depth_bytes(image.width, image.height, image.samples) as u64
            > DEPTH_POOL_BYTES
    {
        image.destroy(device);
    } else {
        pool.push(image);
    }
}

/// The destroy callback retained depth removals go
/// through, recycling by shape.
pub(super) fn depth_recycler<'a>(
    pool: &'a mut Vec<DepthImage>,
    device: ash::Device,
) -> impl FnMut(DepthImage) + 'a {
    move |image| recycle_depth(pool, &device, image)
}

/// Take a pooled retained depth image of exactly this
/// shape, when one is held. Sampled usage is a superset:
/// an image created with it serves a store that does not
/// need it, never the other way.
pub(super) fn take_pooled_depth(
    pool: &mut Vec<DepthImage>,
    width: u32,
    height: u32,
    format: vk::Format,
    samples: u32,
    sampleable: bool,
) -> Option<DepthImage> {
    let index = pool.iter().position(|held| {
        held.width == width
            && held.height == height
            && held.format == format
            && held.samples == samples
            && (held.sampleable || !sampleable)
    })?;
    Some(pool.swap_remove(index))
}

/// Box-resolve a 2x RGBA8 readback to the guest extent:
/// each guest texel is the rounded mean of its four scaled
/// texels, in linear space where the attachment held sRGB
/// bytes. The scaled final pass's writeback and present
/// bytes, exactly the supersample resolve the wgpu chain
/// spells in a shader.
pub(super) fn box_downscale_2x(pixels: &[u8], width: u32, height: u32, srgb: bool) -> Vec<u8> {
    let (w, h) = (width as usize, height as usize);
    let mut out = vec![0u8; w * h * 4];
    for y in 0..h {
        for x in 0..w {
            let at = |dx: usize, dy: usize| {
                let base = ((2 * y + dy) * 2 * w + 2 * x + dx) * 4;
                [pixels[base], pixels[base + 1], pixels[base + 2], pixels[base + 3]]
            };
            let mean = average_rgba8([at(0, 0), at(1, 0), at(0, 1), at(1, 1)], srgb);
            out[(y * w + x) * 4..(y * w + x) * 4 + 4].copy_from_slice(&mean);
        }
    }
    out
}

/// Nearest-upscale guest RGBA8 seed bytes to the 2x extent
/// a scaled final pass renders into: each guest texel
/// becomes its exact 2x2 block, so the composition load
/// starts from the surface the guest left, undistorted.
pub(super) fn upscale_nearest_2x(pixels: &[u8], width: u32, height: u32) -> Vec<u8> {
    let (w, h) = (width as usize, height as usize);
    let mut out = vec![0u8; w * h * 16];
    for y in 0..h {
        for x in 0..w {
            let texel = &pixels[(y * w + x) * 4..(y * w + x) * 4 + 4];
            for dy in 0..2 {
                for dx in 0..2 {
                    let at = ((2 * y + dy) * 2 * w + 2 * x + dx) * 4;
                    out[at..at + 4].copy_from_slice(texel);
                }
            }
        }
    }
    out
}

/// What one chain pass asks of colour retention and CPU
/// readback, judged from the whole chain before it draws.
#[derive(Clone, Copy)]
pub(super) struct PassIntent {
    pub(super) retain_depth_sample: bool,
    pub(super) readback: bool,
    pub(super) retain_colour: bool,
    /// Render a single-sample GPU load in place in the
    /// retained image instead of seeding a fresh attachment
    /// with a whole-surface copy. The chain sets this only
    /// where ownership can transfer when the pass registers
    /// at submission.
    pub(super) adopt_colour: bool,
    /// Internal resolution scale asked for this pass: 2 on
    /// the chain's final pass where Settings named it, else
    /// 1. Planning judges the shape and may keep the pass
    /// native; see `PlannedScene::scale`.
    pub(super) scale: u32,
}

/// Which family one arena placement belongs to, for the
/// chain line's arena split.
#[derive(Clone, Copy)]
pub(super) enum ArenaFamily {
    Geometry,
    Sa,
    Window,
    Depth,
}

/// Arena bytes by family, alignment padding apart: the
/// five sum to the arena's length exact, so the chain
/// line names what the arena upload carries.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub(super) struct ArenaBytes {
    pub(super) geometry: u64,
    pub(super) sa: u64,
    pub(super) window: u64,
    pub(super) depth: u64,
    pub(super) pad: u64,
}

impl ArenaBytes {
    pub(super) fn total(self) -> u64 {
        self.geometry + self.sa + self.window + self.depth + self.pad
    }

    fn add(&mut self, family: ArenaFamily, bytes: u64) {
        match family {
            ArenaFamily::Geometry => self.geometry += bytes,
            ArenaFamily::Sa => self.sa += bytes,
            ArenaFamily::Window => self.window += bytes,
            ArenaFamily::Depth => self.depth += bytes,
        }
    }
}

impl std::ops::AddAssign for ArenaBytes {
    fn add_assign(&mut self, other: Self) {
        self.geometry += other.geometry;
        self.sa += other.sa;
        self.window += other.window;
        self.depth += other.depth;
        self.pad += other.pad;
    }
}

/// What one depth block's final bytes are a function
/// of: its 28 words, and the pair and viewport verdict
/// the clip patch rewrites the sign from. Identical
/// words under a different pair place apart, because
/// the patch may rewrite one sign and not the other.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct DepthBlockKey {
    pub(super) words: [u32; 28],
    pub(super) pair_key: u64,
    pub(super) viewport_enabled: bool,
}

/// One GPU window fill planned whole: the standing
/// surface it reads, resting in transfer-source layout,
/// and where its texels land in the scene arena.
#[derive(Clone, Copy)]
pub(super) struct PlannedWindowFill {
    pub(super) source: ColourRef,
    pub(super) x: u32,
    pub(super) y: u32,
    pub(super) width: u32,
    pub(super) rows: u32,
    pub(super) dst: u64,
    pub(super) row_pitch_px: u32,
    pub(super) texel_bytes: u32,
}

pub(super) struct PlannedScene {
    /// No colour attachment: the render pass carries the
    /// depth-stencil surface alone, at its stated extent,
    /// and nothing colour-shaped is seeded, retained or
    /// read back. `colour` and `guest_format` are then
    /// dummy spellings planning arithmetic alone reads.
    pub(super) depth_only: bool,
    /// No draw tests or writes depth, no stencil plane
    /// is touched, and no hand-off or later sample reads
    /// the attachment: the pass spells depthless, with
    /// no depth attachment cleared, tested or stored
    /// beside the colour. Counted for the timing line.
    pub(super) depth_unused: bool,
    /// The raster extent: the guest extent times `scale`.
    pub(super) width: u32,
    pub(super) height: u32,
    /// Internal resolution scale this pass actually renders
    /// at: 2 only where the shape is provable (single
    /// sample, byte colour, no destination or self-window
    /// reads, no depth hand-off), else 1. A scaled pass
    /// seeds upscaled, box-resolves its readback to the
    /// guest extent, and retains CPU bytes alone, so no
    /// retained image ever names the scaled extent.
    pub(super) scale: u32,
    pub(super) colour: ColourKind,
    pub(super) guest_format: u32,
    pub(super) depth_format: vk::Format,
    /// The attachments' sample count: 1, or the guest's exact
    /// 2x/4x, resolving into the retained colour image.
    pub(super) samples: u32,
    /// The colour surface's stored extent: the raw
    /// sample grid where `raw_msaa`, the raster extent
    /// otherwise. The retained image, the seed and the
    /// guest range all name it.
    pub(super) stored_width: u32,
    pub(super) stored_height: u32,
    /// The surface stores raw samples: the pass resolves
    /// into the pooled picture and expands per sample
    /// into the retained image at the stored extent.
    pub(super) raw_msaa: bool,
    /// The expansion pipeline index a raw pass retaining
    /// its surface expands through, where it retains.
    pub(super) expand: Option<usize>,
    /// Self-window textures converted from the attachment
    /// as found, before the pass.
    pub(super) self_start: Vec<usize>,
    /// Destination reads in this scene read the colour
    /// attachment as an input attachment instead of
    /// splitting the pass for a copy.
    pub(super) dest_input: bool,
    pub(super) start: ColourStart,
    /// The start image is the colour attachment itself:
    /// the pass loads it in place, so no seed copy is
    /// recorded. Registration at submission takes it out
    /// of the retained store and the flight carries its
    /// ownership until the finish hands it to the live
    /// slot the chain commits from.
    pub(super) adopt_colour: bool,
    /// The depth load image is the depth attachment
    /// itself, stored back under the same key: no entry
    /// copy. Registration at submission takes it out of
    /// the store holding it and stages it back under the
    /// store key, so the next pass loads it at once.
    pub(super) adopt_depth: bool,
    /// Copy the attachment back to the CPU: the final
    /// picture or a small writeback. Other passes stay on
    /// the GPU and read nothing back.
    pub(super) readback: bool,
    /// Copy the attachment into a retained GPU image in
    /// this submission, for composition, sampling or the
    /// next frame.
    pub(super) retain_colour: bool,
    /// The retained surface this scene loads depth-stencil from,
    /// when a FORCE_LOAD names one that is held: its key, for
    /// touching, and its image, resting in transfer-source
    /// layout. Nothing between planning and execution mutates
    /// the stores, so the handle is still the retained image.
    pub(super) depth_load: Option<(DepthKey, vk::Image, vk::ImageView)>,
    /// The surface this scene's depth-stencil is stored under
    /// after the pass, when it FORCE_STOREs.
    pub(super) depth_store: Option<DepthKey>,
    /// The surface retained for a later pass in the chain to
    /// sample, when the guest did not store it: staged in the
    /// sampled store, never committed as a hand-off.
    pub(super) depth_sample_store: Option<DepthKey>,
    /// The scene's separate stencil plane address, carried
    /// into whichever store the surface stages in.
    pub(super) stencil_addr: u32,
    /// Whether the retained image may carry sampled usage on
    /// this device, so a later pass can convert from it.
    pub(super) depth_store_sampleable: bool,
    /// The colour target's guest range, whose write retires
    /// overlapping depth surfaces once the pass drew. A scene
    /// with no draws writes no colour surface - its clear is a
    /// readback only - so it retires nothing.
    pub(super) colour_addr: u32,
    pub(super) colour_range: u64,
    pub(super) writes_colour: bool,
    pub(super) depth_clear: f32,
    pub(super) stencil_clear: u8,
    pub(super) draws: Vec<PlannedDraw>,
    pub(super) textures: Vec<PlannedTexture>,
    /// Vertex, index and uniform bytes in one host arena.
    /// Resident geometry bypasses it; what lands here is
    /// uniforms, memory windows and geometry not yet (or
    /// never) resident.
    pub(super) arena: Vec<u8>,
    /// Arena offsets of geometry blobs already placed this
    /// scene, by allocation identity: a mesh redrawn in the
    /// scene copies once. The held allocation keeps the
    /// identity from recycling while the scene plans.
    pub(super) geometry: HashMap<(usize, usize), (Arc<[u8]>, u64)>,
    /// Arena offsets of first-sighting geometry written
    /// straight into the arena this scene, by source
    /// identity: a dynamic blob redrawn in the scene
    /// repacks once, and the repeat never counts as the
    /// second sighting that would insert it. The held
    /// source keeps the identity from recycling while
    /// the scene plans; the clamp map also holds whether
    /// any index clamped, for the repeat's own refusal.
    pub(super) dynamic_packed: HashMap<RepackKey, (Arc<[u8]>, u64)>,
    pub(super) dynamic_clamped: HashMap<ClampKey, (Arc<[u8]>, u64, bool)>,
    /// Arena offsets of SA banks already placed this scene,
    /// by allocation identity and declared extent: draws
    /// sharing one bank allocation - the capture hands the
    /// same one to every draw whose bank provably did not
    /// change - copy it once and bind the same offset. The
    /// held allocation keeps the identity from recycling
    /// while the scene plans; content is never compared, so
    /// distinct allocations of identical bytes place apart.
    pub(super) sa_banks: HashMap<(usize, usize), (Arc<[u8]>, u64)>,
    /// SA placements this scene deduped, and the arena bytes
    /// they did not write, for the chain timing line.
    pub(super) sa_dedup_hits: u64,
    pub(super) sa_dedup_bytes: u64,
    /// Packed window blocks already placed this scene,
    /// bucketed by identity hash: draws sharing one
    /// captured allocation under one spec pack once.
    /// Bucket lists come from the spares pool.
    pub(super) window_blocks: HashMap<u64, Vec<WindowPlacement>>,
    pub(super) window_buckets: Vec<Vec<WindowPlacement>>,
    pub(super) window_dedup_hits: u64,
    pub(super) window_dedup_bytes: u64,
    /// GPU window fills planned into the arena: image
    /// copies recorded before the pass, in pass order,
    /// landing an earlier surface's tight rows in the
    /// packed window blocks planning placed.
    pub(super) window_fills: Vec<PlannedWindowFill>,
    /// Depth blocks already placed this scene, by exact
    /// key: identical blocks bind one offset.
    pub(super) depth_blocks: HashMap<DepthBlockKey, u64>,
    pub(super) depth_dedup_hits: u64,
    pub(super) depth_dedup_bytes: u64,
    /// This scene's arena bytes by family; see
    /// [`ArenaBytes`]. Every placement counts through
    /// [`PlannedScene::arena_reserve`], so the total is
    /// the arena's length.
    pub(super) arena_bytes: ArenaBytes,
    /// Texture staging bytes planning itself produced:
    /// generated mip chains, half conversions and the
    /// dummy texel, packed in placement order. A plain
    /// copy of decoded texels is not among them - it
    /// stages direct, below - so this list holds only
    /// bytes no source allocation already carries.
    pub(super) staging: Vec<u8>,
    /// Logical staging length: every placed piece and
    /// its alignment padding, direct pieces included.
    /// Copy offsets, the staging buffer's size and the
    /// seed offset all name this, never `staging.len()`.
    pub(super) staging_len: usize,
    /// Every staging piece in placement order, for the
    /// submit write into the mapped staging buffer.
    pub(super) staging_writes: Vec<StagingWrite>,
}

/// One piece of a scene's texture staging: where it
/// lands in the staging buffer, and where its bytes
/// come from at submission.
pub(super) struct StagingWrite {
    pub(super) dst: usize,
    pub(super) source: StagingSource,
}

/// Where one staging piece's bytes live until the
/// submit write copies them into the mapped buffer.
pub(super) enum StagingSource {
    /// Bytes planning produced, in `PlannedScene::staging`.
    Filled(std::ops::Range<usize>),
    /// Decoded texels copied straight from their source
    /// allocation: planning records the piece and copies
    /// nothing, so the bytes cross host memory once -
    /// source to mapping - instead of twice through a
    /// staging vector beside the decode. The held
    /// handle keeps the source alive until submission,
    /// and the decode is already resident: the miss
    /// path judged its length before placing the piece.
    Direct(Texels, std::ops::Range<usize>),
}

impl PlannedScene {
    /// Reserve `len` zeroed arena bytes for `family` at
    /// `align`, counting the bytes and the alignment
    /// padding before them.
    pub(super) fn arena_reserve(
        &mut self,
        family: ArenaFamily,
        len: usize,
        align: usize,
    ) -> PlanResult<u64> {
        let before = self.arena.len() as u64;
        let offset = arena_reserve(&mut self.arena, len, align)?;
        self.arena_bytes.pad += offset - before;
        self.arena_bytes.add(family, len as u64);
        Ok(offset)
    }

    /// Reserve `len` arena bytes for `family` at
    /// `align`, filled by `fill` in place, counting the
    /// bytes and the alignment padding before them as
    /// [`Self::arena_reserve`] counts its zeroed
    /// reservation: a writer that overwrites every
    /// reserved byte - packed geometry, clamped indices,
    /// a depth block - pays no zero-fill pass over bytes
    /// it is about to replace. The logged chain's arena
    /// geometry alone runs to megabytes a chain, every
    /// byte of it copied or repacked over the zeros.
    ///
    /// # Safety
    ///
    /// `fill` must write every byte of the slice it is
    /// given and read none of it, as
    /// [`arena_reserve_filled`] requires.
    pub(super) unsafe fn arena_reserve_filled(
        &mut self,
        family: ArenaFamily,
        len: usize,
        align: usize,
        fill: impl FnOnce(&mut [u8]),
    ) -> PlanResult<u64> {
        let before = self.arena.len() as u64;
        // SAFETY: the caller's contract, forwarded.
        let offset = unsafe { arena_reserve_filled(&mut self.arena, len, align, fill)? };
        self.arena_bytes.pad += offset - before;
        self.arena_bytes.add(family, len as u64);
        Ok(offset)
    }

    /// Append `len` zeroed arena bytes for `family` with
    /// no alignment gap: the zero vertex after packed
    /// vertices, which must follow them exact.
    pub(super) fn arena_append_zero(&mut self, family: ArenaFamily, len: usize) {
        let tail = self.arena.len() + len;
        self.arena.resize(tail, 0);
        self.arena_bytes.add(family, len as u64);
    }

    /// The staging offset a piece of `len` bytes takes
    /// at `align`, under the same planning budget the
    /// arena pushes refuse past. Alignment padding
    /// before the piece is logical only: no copy names
    /// it, so nothing writes it.
    fn staging_offset(&self, len: usize, align: usize) -> PlanResult<usize> {
        let offset = self.staging_len.next_multiple_of(align.max(1));
        let end = offset
            .checked_add(len)
            .ok_or_else(|| refuse_err(IneligibleReason::ResourceLimit))?;
        if end > 512 * 1024 * 1024 {
            return refuse(IneligibleReason::ResourceLimit);
        }
        Ok(offset)
    }

    fn staging_commit(&mut self, dst: usize, source: StagingSource, len: usize) -> u64 {
        self.staging_writes.push(StagingWrite { dst, source });
        self.staging_len = dst + len;
        dst as u64
    }

    /// Place bytes planning produced, copied into the
    /// filled staging list.
    pub(super) fn staging_push(&mut self, bytes: &[u8], align: usize) -> PlanResult<u64> {
        let dst = self.staging_offset(bytes.len(), align)?;
        let start = self.staging.len();
        self.staging.extend_from_slice(bytes);
        Ok(self.staging_commit(
            dst,
            StagingSource::Filled(start..self.staging.len()),
            bytes.len(),
        ))
    }

    /// Place a plain copy of decoded texels direct from
    /// their source: no planning copy at all, the one
    /// copy is the submit write into the mapping.
    pub(super) fn staging_direct(
        &mut self,
        source: Texels,
        range: std::ops::Range<usize>,
        align: usize,
    ) -> PlanResult<u64> {
        debug_assert!(range.end <= source.len());
        let dst = self.staging_offset(range.len(), align)?;
        let len = range.len();
        Ok(self.staging_commit(dst, StagingSource::Direct(source, range), len))
    }

    /// Place `len` bytes `fill` writes in place in the
    /// filled staging list, with no zero-fill under them.
    ///
    /// # Safety
    ///
    /// `fill` must write every byte of the slice it is
    /// given and read none of it, as
    /// [`arena_reserve_filled`] requires.
    pub(super) unsafe fn staging_filled(
        &mut self,
        len: usize,
        align: usize,
        fill: impl FnOnce(&mut [u8]),
    ) -> PlanResult<u64> {
        let dst = self.staging_offset(len, align)?;
        let start = self.staging.len();
        // SAFETY: the caller's contract, forwarded.
        unsafe { arena_reserve_filled(&mut self.staging, len, 1, fill)? };
        Ok(self.staging_commit(
            dst,
            StagingSource::Filled(start..self.staging.len()),
            len,
        ))
    }

    /// Place whatever `build` appends to the filled
    /// staging list - a generated mip chain, built in
    /// place - at `align`. The caller priced the build
    /// against the planning budget before running it.
    pub(super) fn staging_built(
        &mut self,
        align: usize,
        build: impl FnOnce(&mut Vec<u8>),
    ) -> u64 {
        let dst = self.staging_len.next_multiple_of(align.max(1));
        let start = self.staging.len();
        build(&mut self.staging);
        let len = self.staging.len() - start;
        debug_assert!(dst + len <= 512 * 1024 * 1024);
        self.staging_commit(dst, StagingSource::Filled(start..self.staging.len()), len)
    }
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
pub(super) struct RenderPasses {
    pub(super) depth_format: vk::Format,
    pub(super) colour: ColourKind,
    pub(super) samples: u32,
    /// The set's passes carry the depth-stencil
    /// attachment alone; `colour` is then a dummy
    /// spelling no attachment names.
    pub(super) depth_only: bool,
    /// The set's passes carry no depth attachment.
    pub(super) depthless: bool,
    pub(super) passes: [[[[[[Option<vk::RenderPass>; 2]; 2]; 2]; 2]; 2]; 2],
}

impl RenderPasses {
    pub(super) fn destroy(&self, device: &ash::Device) {
        // SAFETY: the owner idled the device first, and every pass
        // was created on it by `render_pass`.
        unsafe {
            for pass in self
                .passes
                .iter()
                .flatten()
                .flatten()
                .flatten()
                .flatten()
                .flatten()
                .flatten()
            {
                device.destroy_render_pass(*pass, None);
            }
        }
    }
}

/// The three per-draw plan families timed inside
/// `plan_draw`; everything else plan does is the rest.
#[derive(Clone, Copy, Default)]
pub(super) struct PlanSplit {
    pub(super) pipeline: std::time::Duration,
    pub(super) geometry: std::time::Duration,
    pub(super) texture: std::time::Duration,
}

/// The four submit families timed inside `submit_scene`:
/// descriptor set planning, descriptor allocation and
/// update with their info and write lists, the mapped
/// upload copies (arena, texture staging and seed), and
/// command recording. Everything else submit does is the
/// rest.
#[derive(Clone, Copy, Default)]
pub(super) struct SubmitSplit {
    pub(super) set_plan: std::time::Duration,
    pub(super) alloc_update: std::time::Duration,
    pub(super) arena_write: std::time::Duration,
    pub(super) record: std::time::Duration,
}

/// Guest pipeline lookups split by outcome and by where a
/// miss spent its time: pipeline-cache hits against
/// misses, SPIR-V words served from the shared cache
/// against fresh translations, and the translation
/// (clip fixup, hoist, naga, destination rewrite) against
/// the driver's own layout, module and pipeline creation.
/// Cumulative and differenced per chain for the timing
/// line, so a chain whose pipe time stands up names
/// whether it is lookup churn, translation or the driver.
#[derive(Clone, Copy, Default)]
pub(super) struct PipeStats {
    pub(super) hits: u64,
    pub(super) misses: u64,
    pub(super) spirv_hits: u64,
    pub(super) spirv_new: u64,
    pub(super) naga: std::time::Duration,
    pub(super) driver_create: std::time::Duration,
}

/// Pipeline, sampler and clip-verdict state kept across scenes. The
/// render passes are cached with them, one set per depth format
/// and sample count a scene has named: pipelines are created
/// against them and stay valid while their set is kept.
pub(super) struct GxmState {
    /// The device the caches were created on. A clone of its handle,
    /// not a borrow, so a renderer can be retained beside the
    /// presentation that owns the device.
    pub(super) device: ash::Device,
    pub(super) pipelines: Vec<CachedPipeline>,
    /// Bumped where pipeline eviction destroys set
    /// layouts: descriptor sets a pooled resource set
    /// holds from an older epoch name layouts that may
    /// be gone, so they are never reused across it.
    pub(super) layout_epoch: u64,
    /// Pipeline indices by `PipelineKey::index_hash`
    /// bucket, cleared with `pipelines` wherever it is.
    pub(super) pipeline_index: HashMap<u64, Vec<usize>>,
    /// Samplers by key, with the cache tick of their
    /// last planning hit or creation.
    pub(super) samplers: HashMap<SamplerKey, (vk::Sampler, u64)>,
    /// Monotonic tick stamping pipeline and sampler use,
    /// so each cache evicts its own coldest entries.
    pub(super) cache_tick: u64,
    /// Creations since the renderer stood up, differenced
    /// per chain for the timing line: pipelines (guest,
    /// seed and conversion), samplers, render passes and
    /// pooled scene/converted resources a pool miss made.
    pub(super) pipelines_created: u64,
    pub(super) samplers_created: u64,
    pub(super) passes_created: u64,
    pub(super) resources_created: u64,
    pub(super) depth_images_created: u64,
    /// Ordinary-texture plan verdicts, cumulative and
    /// differenced per chain: dedup and retained-cache
    /// hits, misses that upload, and their upload bytes.
    /// Beside the forced-decode count they name whether
    /// plan time is decode, upload or neither.
    pub(super) texture_hits: u64,
    pub(super) texture_misses: u64,
    pub(super) texture_upload_bytes: u64,
    /// Plan time split by family, cumulative and
    /// differenced per chain for the timing line. The
    /// scene-level rest is plan minus these three.
    pub(super) plan_split: PlanSplit,
    /// Draw-state cache verdicts in plan, cumulative:
    /// a hit skips the link, layout and pipeline
    /// selection a miss ran whole.
    pub(super) draw_state_hits: u64,
    pub(super) draw_state_misses: u64,
    /// Planned draw states held across scenes and
    /// frames, see [`DrawStateCache`].
    pub(super) draw_states: DrawStateCache,
    /// Submit time split by family, cumulative and
    /// differenced per chain for the timing line.
    pub(super) submit_split: SubmitSplit,
    /// Recycled descriptor set-plan buffers, see
    /// [`SetPlanSpares`].
    pub(super) set_plan_spares: SetPlanSpares,
    /// Recycled submit lists, see [`SubmitSpares`].
    pub(super) submit_spares: SubmitSpares,
    /// Guest pipeline lookup outcomes and miss costs, see
    /// [`PipeStats`].
    pub(super) pipe_stats: PipeStats,
    /// Shared SPIR-V words by program spelling, see
    /// [`CachedSpirv`].
    pub(super) spirv_cache: Vec<CachedSpirv>,
    pub(super) render_passes: Vec<RenderPasses>,
    pub(super) seed_pipelines: Vec<CachedSeed>,
    pub(super) alpha_fix: Option<CachedAlphaFix>,
    pub(super) clip: ClipVerdict,
    pub(super) retained: RetainedTargets,
    /// Committed depth-stencil surfaces, the pending store a
    /// chain stages into until it drew whole, and the sampled
    /// store holding surfaces a later pass in the chain samples
    /// but the guest never stored.
    pub(super) depth: DepthStore<DepthImage>,
    pub(super) pending_depth: DepthStore<DepthImage>,
    pub(super) sampled_depth: DepthStore<DepthImage>,
    pub(super) depth_converts: Vec<CachedDepthConvert>,
    pub(super) colour_converts: Vec<CachedColourConvert>,
    pub(super) guest_decodes: Vec<CachedGuestDecode>,
    pub(super) guest_encodes: Vec<CachedGuestEncode>,
    pub(super) plane_patches: Vec<CachedPlanePatch>,
    pub(super) expands: Vec<CachedExpand>,
    /// Uploaded texture images retained across scenes.
    pub(super) textures: TextureCache<CachedTextureImage>,
    /// Repacked vertices and clamped indices retained
    /// across scenes by source identity.
    pub(super) vertices: VertexCache,
    /// Recycled per-draw plan buffers, see [`PlanSpares`].
    pub(super) spares: PlanSpares,
    /// Pooled synchronous readback objects, see
    /// [`ReadbackPool`]: interior-mutable because the
    /// materialisation closures borrow it shared beside
    /// the retained store they fill.
    pub(super) readback: std::cell::RefCell<ReadbackPool>,
    /// Pipeline compilation cache shared by every pipeline
    /// this state creates; null when its creation failed.
    pub(super) pipeline_cache: vk::PipelineCache,
    /// Persistence for that cache where a cache directory
    /// was given; `None` keeps it in memory only.
    pub(super) driver_cache: Option<DriverCacheStore>,
}

impl Drop for GxmState {
    fn drop(&mut self) {
        let device = &self.device;
        // SAFETY: the contract on `GxmSceneRenderer` is that it is
        // dropped before the device its caches were created on, so the
        // device is still live here; idling first means nothing
        // submitted through the caches still runs.
        let _ = unsafe { device.device_wait_idle() };
        self.readback.borrow_mut().destroy(device);
        for pipeline in &self.pipelines {
            pipeline.destroy(device);
        }
        // SAFETY: as above; samplers and the passes were created on this
        // device and nothing uses them after the idle.
        unsafe {
            for (sampler, _) in self.samplers.values() {
                device.destroy_sampler(*sampler, None);
            }
            for passes in &self.render_passes {
                passes.destroy(device);
            }
        }
        for seed in &self.seed_pipelines {
            seed.destroy(device);
        }
        if let Some(alpha_fix) = &self.alpha_fix {
            alpha_fix.destroy(device);
        }
        for convert in &self.depth_converts {
            convert.destroy(device);
        }
        for convert in &self.colour_converts {
            convert.destroy(device);
        }
        for decode in &self.guest_decodes {
            decode.destroy(device);
        }
        for encode in &self.guest_encodes {
            encode.destroy(device);
        }
        for patch in &self.plane_patches {
            patch.destroy(device);
        }
        for expand in &self.expands {
            expand.destroy(device);
        }
        for texture in self.textures.drain() {
            texture.destroy(device);
        }
        self.vertices.destroy_all(device);
        if let Some(store) = &mut self.driver_cache {
            store.save_final(device, self.pipeline_cache, self.pipelines_created);
        }
        if self.pipeline_cache != vk::PipelineCache::null() {
            // SAFETY: created on this device and idled above.
            unsafe { device.destroy_pipeline_cache(self.pipeline_cache, None) };
        }
        self.retained.discard(&mut |image| image.destroy(device));
        self.depth.discard(&mut |image| image.destroy(device));
        self.pending_depth
            .discard(&mut |image| image.destroy(device));
        self.sampled_depth
            .discard(&mut |image| image.destroy(device));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn byte_plan(copies: Vec<ByteCopy>, row_bytes: u32, offset: u64) -> ColourSamplePlan {
        ColourSamplePlan::Byte {
            copies,
            row_bytes,
            components: 0,
            offset,
            texel_bytes: 4,
            patch: Vec::new(),
            decode: None,
            encodes: Vec::new(),
        }
    }

    fn copy(width: u32, pitch_px: u32, rows: u32, shift: u64) -> ByteCopy {
        ByteCopy {
            source: ColourRef {
                image: vk::Image::null(),
                view: vk::ImageView::null(),
                present_view: vk::ImageView::null(),
                sample_views: [vk::ImageView::null(); 2],
                width,
                height: rows,
                kind: ColourKind::Unorm8,
                guest_format: 0,
                sampleable: false,
            },
            guest_bpp: 4,
            pitch_px,
            rows,
            shift,
            encode: None,
        }
    }

    #[test]
    fn byte_rows_covered_proves_only_written_tight_rows() {
        // Descriptor rows of 400 tight bytes at a 512 pitch
        // from offset 16; one wider-pitched surface's rows
        // cover them across row boundaries, and the padding
        // the upload never reads may stay unwritten.
        let plan = byte_plan(vec![copy(144, 144, 10, 0)], 512, 16);
        assert!(plan.byte_rows_covered(100, 10));
        // The same surface rows short leaves the last
        // descriptor rows to the zero grace.
        let plan = byte_plan(vec![copy(144, 144, 8, 0)], 512, 16);
        assert!(!plan.byte_rows_covered(100, 10));
        // A narrower surface leaves a gap in every row.
        let plan = byte_plan(vec![copy(50, 128, 10, 0)], 512, 16);
        assert!(!plan.byte_rows_covered(100, 10));
        // Two surfaces jointly cover one tight row.
        let plan = byte_plan(vec![copy(5, 5, 1, 0), copy(5, 5, 1, 20)], 40, 0);
        assert!(plan.byte_rows_covered(10, 1));
        // No copies cover nothing.
        let plan = byte_plan(Vec::new(), 40, 0);
        assert!(!plan.byte_rows_covered(10, 1));
    }

    #[test]
    fn only_always_without_write_skips_the_depth_test() {
        for func in 0..8u32 {
            assert!(depth_test_needed(func << 22, true), "func {func} writes");
            assert_eq!(
                depth_test_needed(func << 22, false),
                func != 7,
                "func {func} without write"
            );
        }
        // Padding bits outside the function field decide
        // nothing.
        assert!(!depth_test_needed((7 << 22) | 0x3f_ffff, false));
    }

    #[test]
    fn refusal_counts_name_every_reason_once() {
        let mut refusals = [0u64; IneligibleReason::ALL.len()];
        for (slot, reason) in IneligibleReason::ALL.iter().enumerate() {
            assert_eq!(reason.index(), slot, "{}", reason.as_str());
        }
        assert_eq!(refusal_counts(&refusals), "none");
        refusals[IneligibleReason::StoreWindow.index()] = 3;
        refusals[IneligibleReason::ChainShape.index()] = 1;
        assert_eq!(refusal_counts(&refusals), "store window:3 chain shape:1");
    }

    fn pipeline_key() -> PipelineKey {
        PipelineKey {
            vprog: Arc::from(&[1u8, 2, 3][..]),
            fprog: Arc::from(&[4u8, 5][..]),
            patched: Arc::from(&[][..]),
            colour_masked_off: false,
            attr_interface: 0,
            vertex_layout: vec![(0, 0, vk::Format::R32G32B32A32_SFLOAT)],
            sampler_units: vec![0],
            vertex_sampler_units: Vec::new(),
            mem_windows: [None, Some(true)],
            vsa_lanes: 2,
            fsa_lanes: 3,
            blend_state: [0; 7],
            fragment_program_enabled: true,
            depth_write: true,
            depth_func: 0,
            depth_bias: (0, 0),
            cull_mode: 0,
            stencil: [0; 14],
            two_sided: false,
            depth_format: vk::Format::D32_SFLOAT,
            colour: ColourKind::Unorm8,
            alpha_single: false,
            needs_dest: false,
            dest_input: false,
            dual_source: false,
            dest_blend: None,
            primitive: 0,
            samples: 1,
            depth_clamp: false,
            depth_only: false,
            depthless: false,
        }
    }

    /// The sampler downgrade table: linear asks on a format the
    /// device cannot filter linearly fall to nearest whole with
    /// anisotropy 1; all-linear on a supported format takes the
    /// cap; any nearest leg or a zero mip filter keeps
    /// anisotropy at 1 while the linear legs stay linear.
    /// The scaled final pass's resolve and seed, exact:
    /// box means round, nearest blocks replicate.
    #[test]
    fn scaled_resolve_and_seed_are_exact() {
        // One guest texel from four scaled: (0 + 64 + 128
        // + 255) / 4 rounds to 112.
        let scaled: Vec<u8> = [0u8, 64, 128, 255]
            .iter()
            .flat_map(|&r| [r, 255, 0, 255])
            .collect();
        assert_eq!(box_downscale_2x(&scaled, 1, 1, false), vec![112, 255, 0, 255]);
        // A solid guest texel upscales to its exact block
        // and resolves back to itself, either spelling.
        let guest = vec![10u8, 20, 30, 40, 200, 210, 220, 230];
        let up = upscale_nearest_2x(&guest, 2, 1);
        assert_eq!(up.len(), guest.len() * 4);
        assert_eq!(box_downscale_2x(&up, 2, 1, false), guest);
        assert_eq!(box_downscale_2x(&up, 2, 1, true), guest);
        // sRGB bytes average in linear space: one, two and
        // three white texels of four resolve to 137, 188
        // and 225, not the byte means 64, 128 and 191.
        // Alpha averages plain under either spelling.
        for (white, want) in [(1usize, 137u8), (2, 188), (3, 225)] {
            let scaled: Vec<u8> = (0..4)
                .flat_map(|i| {
                    let v = if i < white { 255 } else { 0 };
                    [v, v, v, [0u8, 64, 128, 255][i]]
                })
                .collect();
            assert_eq!(
                box_downscale_2x(&scaled, 1, 1, true),
                vec![want, want, want, 112],
                "{white} white of four"
            );
        }
    }

    #[test]
    fn sampler_key_downgrades_only_what_the_device_cannot_filter() {
        // (min, mag, mip, supported, cap) -> (min, mag, mip, aniso)
        let cases: [((bool, bool, u32, bool, u32), (bool, bool, bool, u32)); 8] = [
            // All-linear ask, unsupported format: nearest whole.
            ((true, true, 1, false, 16), (false, false, false, 1)),
            // All-linear ask, supported: linear whole, cap taken.
            ((true, true, 1, true, 16), (true, true, true, 16)),
            ((true, true, 2, true, 4), (true, true, true, 4)),
            // Nearest minification keeps anisotropy at 1:
            // the guest may be sampling data exactly.
            ((false, true, 1, true, 16), (false, true, true, 1)),
            // Nearest magnification does not withhold it:
            // anisotropy is a minification footprint, and
            // min-linear with mag-nearest is the common
            // guest pairing.
            ((true, false, 1, true, 16), (true, false, true, 16)),
            // Mip filter zero: no mip linear, no anisotropy.
            ((true, true, 0, true, 16), (true, true, false, 1)),
            // Nearest ask stays nearest even where linear works.
            ((false, false, 0, true, 16), (false, false, false, 1)),
            // Cap 1 (the device behaviour) stays 1 all-linear.
            ((true, true, 1, true, 1), (true, true, true, 1)),
        ];
        for ((min, mag, mip, supported, cap), want) in cases {
            let key = sampler_key(min, mag, mip, supported, cap, 2, 3, 1, 4);
            assert_eq!(
                (key.min_linear, key.mag_linear, key.mip_linear, key.anisotropy),
                want,
                "min {min} mag {mag} mip {mip} supported {supported} cap {cap}"
            );
            // Addressing and LOD pass through untouched.
            assert_eq!((key.addr_u, key.addr_v, key.lod_min), (2, 3, 1));
            assert_eq!(key.max_lod_bits, 3.0f32.to_bits());
        }
        // A single-level chain clamps max LOD to zero.
        let key = sampler_key(true, true, 1, true, 8, 0, 0, 0, 1);
        assert_eq!(key.max_lod_bits, 0.0f32.to_bits());
        assert_eq!(key.anisotropy, 8);
    }

    #[test]
    fn absorb_key_recycles_the_key_lists_cleared() {
        // A pipeline-cache hit must hand the key's lists
        // back as spares in their own allocations, cleared,
        // so the next draw refills instead of allocating.
        let key = pipeline_key();
        let layout_ptr = key.vertex_layout.as_ptr();
        let sampler_ptr = key.sampler_units.as_ptr();
        let mut spares = PlanSpares::default();
        spares.absorb_key(key);
        assert!(spares.vertex_layout.is_empty());
        assert_eq!(spares.vertex_layout.as_ptr(), layout_ptr);
        assert!(spares.sampler_units.is_empty());
        assert_eq!(spares.sampler_units.as_ptr(), sampler_ptr);
        assert!(spares.vertex_sampler_units.is_empty());
    }

    #[test]
    fn absorb_scene_recycles_the_scene_buffers_cleared() {
        // A submitted scene must hand its arena, staging,
        // draw, texture and geometry buffers back as
        // spares in their own allocations, cleared, so
        // the next scene refills instead of allocating.
        let mut planned = PlannedScene {
            depth_only: false,
            depth_unused: false,
            width: 1,
            height: 1,
            scale: 1,
            colour: ColourKind::Unorm8,
            guest_format: 0,
            depth_format: vk::Format::D24_UNORM_S8_UINT,
            samples: 1,
            stored_width: 1,
            stored_height: 1,
            raw_msaa: false,
            expand: None,
            self_start: Vec::new(),
            dest_input: false,
            start: ColourStart::Clear([0.0; 4]),
            adopt_colour: false,
            adopt_depth: false,
            readback: false,
            retain_colour: false,
            depth_load: None,
            depth_store: None,
            depth_sample_store: None,
            stencil_addr: 0,
            depth_store_sampleable: false,
            colour_addr: 0,
            colour_range: 0,
            writes_colour: false,
            depth_clear: 1.0,
            stencil_clear: 0,
            draws: Vec::with_capacity(4),
            textures: Vec::with_capacity(2),
            arena: Vec::with_capacity(64),
            geometry: HashMap::new(),
            dynamic_packed: HashMap::new(),
            sa_banks: HashMap::new(),
            sa_dedup_hits: 0,
            sa_dedup_bytes: 0,
            window_blocks: HashMap::new(),
            window_buckets: Vec::new(),
            window_dedup_hits: 0,
            window_dedup_bytes: 0,
            window_fills: Vec::new(),
            depth_blocks: HashMap::new(),
            depth_dedup_hits: 0,
            depth_dedup_bytes: 0,
            arena_bytes: ArenaBytes::default(),
            dynamic_clamped: HashMap::new(),
            staging: Vec::with_capacity(32),
            staging_len: 0,
            staging_writes: Vec::with_capacity(2),
        };
        // Family placements count exact, padding apart:
        // geometry 12 at 0, SA 16 aligned to 16 (pad 4),
        // a zero tail of 8, window 20 at 40, depth 112
        // aligned to 64 (pad 4).
        assert_eq!(
            planned
                .arena_reserve(ArenaFamily::Geometry, 12, 4)
                .expect("geometry"),
            0
        );
        assert_eq!(
            planned.arena_reserve(ArenaFamily::Sa, 16, 16).expect("sa"),
            16
        );
        planned.arena_append_zero(ArenaFamily::Geometry, 8);
        assert_eq!(
            planned
                .arena_reserve(ArenaFamily::Window, 20, 4)
                .expect("window"),
            40
        );
        assert_eq!(
            planned
                .arena_reserve(ArenaFamily::Depth, 112, 64)
                .expect("depth"),
            64
        );
        assert_eq!(
            planned.arena_bytes,
            ArenaBytes {
                geometry: 20,
                sa: 16,
                window: 20,
                depth: 112,
                pad: 8,
            }
        );
        assert_eq!(planned.arena_bytes.total(), planned.arena.len() as u64);
        assert_eq!(planned.arena.len(), 176);
        // Staging pieces interleave direct and filled:
        // the plain copy records its source and copies
        // nothing into the filled list, the produced
        // pieces land there packed, and every piece
        // keeps the logical offset the old whole-list
        // staging gave it, alignment padding included.
        let decode = Texels::ready(vec![9; 8]);
        assert_eq!(
            planned.staging_direct(decode, 2..6, 4).expect("direct"),
            0
        );
        assert!(planned.staging.is_empty(), "direct copied in planning");
        assert_eq!(planned.staging_push(&[4, 5], 4).expect("filled"), 4);
        assert_eq!(
            planned.staging_built(4, |staging| staging.extend_from_slice(&[7, 7, 7])),
            8
        );
        assert_eq!(planned.staging_len, 11);
        assert_eq!(planned.staging, [4, 5, 7, 7, 7], "filled bytes only");
        // The submit write, replayed into a buffer,
        // lands every piece exact at its offset.
        let mut mapped = vec![0u8; planned.staging_len];
        for write in &planned.staging_writes {
            match &write.source {
                StagingSource::Filled(range) => {
                    mapped[write.dst..write.dst + range.len()]
                        .copy_from_slice(&planned.staging[range.clone()]);
                }
                StagingSource::Direct(source, range) => {
                    mapped[write.dst..write.dst + range.len()]
                        .copy_from_slice(&source[range.clone()]);
                }
            }
        }
        assert_eq!(mapped, [9, 9, 9, 9, 4, 5, 0, 0, 7, 7, 7]);
        planned
            .geometry
            .insert((7, 3), (Arc::from(&[1u8, 2, 3][..]), 16));
        let arena_ptr = planned.arena.as_ptr();
        let staging_ptr = planned.staging.as_ptr();
        let mut spares = PlanSpares::default();
        spares.absorb_scene(&mut planned);
        assert!(planned.arena.is_empty() && planned.staging.is_empty());
        assert!(spares.arena.is_empty());
        assert_eq!(spares.arena.as_ptr(), arena_ptr);
        assert!(spares.staging.is_empty());
        assert_eq!(spares.staging.as_ptr(), staging_ptr);
        assert_eq!(planned.staging_len, 0);
        assert!(planned.staging_writes.is_empty());
        assert!(spares.staging_writes.is_empty());
        assert!(spares.draws.is_empty() && spares.textures.is_empty());
        assert!(spares.geometry.is_empty());
        assert!(spares.dynamic_packed.is_empty() && spares.dynamic_clamped.is_empty());
    }

    #[test]
    fn dedup_clear_empties_every_index_keeping_allocations() {
        let mut dedup = TextureDedup::default();
        dedup.identity.insert((1, 2, 3, 4, 5, 6), 0);
        dedup.direct.insert((1, 2, 3), 1);
        dedup.convert.insert(9, vec![2, 3]);
        dedup.self_window.insert(
            (
                4,
                4,
                0,
                ColourConvertSpec {
                    surface_base: 0,
                    colour_selector: 0,
                    descriptor_base: 0,
                    descriptor_selector: 0,
                    float_source: false,
                    src_offset: (0, 0),
                    byte_map: [0; 4],
                    float_output: false,
                },
                false,
                SelfWindowSource::Start,
            ),
            3,
        );
        dedup.depth.insert(
            (
                0,
                4,
                4,
                DepthSampleSpec {
                    plane: DepthPlane::Depth,
                    base_format: 0x12,
                    selector: 0,
                },
                7,
                1,
                false,
            ),
            4,
        );
        let identity_cap = dedup.identity.capacity();
        dedup.clear();
        assert!(dedup.identity.is_empty() && dedup.direct.is_empty());
        assert!(dedup.self_window.is_empty() && dedup.depth.is_empty());
        assert!(dedup.convert.is_empty());
        assert_eq!(dedup.identity.capacity(), identity_cap);
    }

    #[test]
    fn pipeline_index_hash_buckets_equal_keys_together() {
        let key = pipeline_key();
        // Equal content in fresh allocations: equality
        // holds and the bucket must too, or the index
        // would miss a pipeline the scan found.
        let twin = pipeline_key();
        assert!(key == twin);
        assert_eq!(key.index_hash(), twin.index_hash());
        // A differing scalar field lands elsewhere, so
        // buckets stay narrow.
        let mut other = pipeline_key();
        other.stencil[3] = 7;
        assert!(key != other);
        assert_ne!(key.index_hash(), other.index_hash());
        let mut other = pipeline_key();
        other.vertex_layout[0].2 = vk::Format::R8G8B8A8_UNORM;
        assert_ne!(key.index_hash(), other.index_hash());
    }

    #[test]
    fn alpha_single_blend_spellings_canonicalise_together() {
        // Creation spells the alpha equation's saturate
        // factor as one and its destination-alpha factors
        // as the stored channel, so those spellings and
        // the direct ones are one canonical key; the
        // colour equation an alpha-single target never
        // blends with drops whole.
        let mut saturate = pipeline_key();
        saturate.alpha_single = true;
        saturate.blend_state = [15, 1, 1, 11, 11, 10, 8];
        saturate.canonicalize();
        assert_eq!(saturate.blend_state, [1, 0, 1, 0, 0, 1, 6]);
        let mut direct = pipeline_key();
        direct.alpha_single = true;
        direct.blend_state = [15, 1, 1, 4, 5, 1, 6];
        direct.canonicalize();
        assert!(saturate == direct);
        assert_eq!(saturate.index_hash(), direct.index_hash());
        // A plain target keeps saturate in both equations.
        let mut plain = pipeline_key();
        plain.blend_state = [15, 1, 1, 10, 0, 10, 0];
        plain.canonicalize();
        assert_eq!(plain.blend_state, [15, 1, 1, 10, 0, 10, 0]);
    }
}
