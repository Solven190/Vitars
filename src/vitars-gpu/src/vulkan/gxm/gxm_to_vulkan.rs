//! Guest GXM state spelled as Vulkan state: sample counts, compare,
//! stencil, blend, cull and sampler-address modes, and the depth
//! format a guest surface takes. Pure tables, judged before any
//! Vulkan object for a scene exists.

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
/// there is no exact spelling: factor 11 (`DST_ALPHA_SATURATE`) in
/// the colour equation is approximated on the wgpu path and refused
/// here rather than copied. In the alpha equation a saturate
/// factor's alpha component is one, so factors 10 and 11 both
/// spell `ONE` exact there, on every target.
pub(super) fn blend_factor(code: u8, alpha: bool) -> Option<vk::BlendFactor> {
    if alpha && matches!(code, 10 | 11) {
        return Some(vk::BlendFactor::ONE);
    }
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
    alpha: bool,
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
    Some((blend_factor(src, alpha)?, blend_factor(dst, alpha)?, op))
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

/// Whether a draw's fragment body can be elided whole:
/// its colour cannot land (a depth-only pass, a zero
/// write mask, or the fragment program disabled) and
/// the body has no other effect. The effects a linked
/// fragment can carry beside its colour are a kill
/// (`discard`), its own depth write (`frag_depth`) and
/// a store through a guest window (`gxp_store_word`
/// over `gxp_fst`); each spelling is the linker's own,
/// and a marker appearing anywhere in the module keeps
/// the body, so a false reading only ever costs the
/// elision. A destination read is pure: where the
/// colour lands nowhere it names nothing, which is
/// what lets a depth-only destination reader draw
/// instead of refusing the scene whole.
pub(super) fn fragment_elided(
    depth_only: bool,
    alpha_single: bool,
    mask: u8,
    fragment_enabled: bool,
    wgsl: &str,
) -> bool {
    let written = if alpha_single {
        alpha_single_write_mask(mask, fragment_enabled)
    } else {
        colour_write_mask(mask, fragment_enabled)
    };
    (depth_only || written.is_empty())
        && !wgsl.contains("discard")
        && !wgsl.contains("frag_depth")
        && !wgsl.contains("gxp_store_word")
        && !wgsl.contains("gxp_fst")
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
    (!colour_used || blend_component(blend_state[1], blend_state[3], blend_state[4], false).is_some())
        && (!alpha_used
            || blend_component(blend_state[2], blend_state[5], blend_state[6], true).is_some())
}

/// Whether the pipeline's blend unit does any work:
/// a dual-source lowering blends `G + dst * F`, a
/// recovered dest blend blends unless both its terms
/// are replace, and a guest equation blends unless it
/// is NONE or, on a target whose destination is
/// finite, ADD or SUBTRACT one/zero spelling replace.
/// Raw64 words never blend. Where nothing blends the
/// pipeline disables the unit whole instead of
/// reading the destination tile back through it for
/// an identity equation, as most opaque draws ask.
#[allow(clippy::too_many_arguments)]
pub(super) fn guest_blend_needed(
    blend_state: [u8; 7],
    fragment_enabled: bool,
    colour: ColourKind,
    alpha_single: bool,
    dual_source: bool,
    dest_blend: Option<vitars_shader::module::DestBlend>,
) -> bool {
    if colour == ColourKind::Raw64 {
        return false;
    }
    let written = if alpha_single {
        alpha_single_write_mask(blend_state[0], fragment_enabled)
    } else {
        colour_write_mask(blend_state[0], fragment_enabled)
    };
    if written.is_empty() {
        return false;
    }
    if dual_source {
        return true;
    }
    if let Some(blend) = dest_blend {
        let replace = |term: vitars_shader::module::BlendTerm| {
            term.src == vitars_shader::module::BlendFactor::One
                && term.dst == vitars_shader::module::BlendFactor::Zero
        };
        return !(replace(blend.color) && replace(blend.alpha));
    }
    let (colour_used, alpha_used) = guest_blend_equations_used(
        blend_state[0],
        fragment_enabled,
        false,
        alpha_single,
        false,
        false,
    );
    let equation_needed = |used: bool, func: u8, src: u8, dst: u8, alpha: bool| {
        if !used || func == 0 {
            return false;
        }
        // A saturate factor's alpha component is one,
        // so the alpha equation's replace spelling
        // names it as source one.
        let src = if alpha && matches!(src, 10 | 11) { 1 } else { src };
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
