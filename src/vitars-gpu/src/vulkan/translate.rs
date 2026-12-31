//! GXM to Vulkan translation tables: formats, blend, depth and
//! stencil, raster and sampler state. Pure: guest state in, Vulkan
//! state out, no device handles, so every arm is unit-testable
//! without a GPU. First file of the renderer restructure
//! (`docs/vulkan-restructure.md`, gate 3); the old renderer calls
//! these tables through its `gxm_to_vulkan` re-export, so the
//! spelling a scene gets today is the spelling written here.
//! A `None` arm is a refusal: the caller names it, this file only
//! says there is no exact spelling.

use ash::vk;
use vitars_platform::gpu::RttTarget;
use vitars_platform::knobs::MsaaMode;
use vitars_shader::module::BlendFactor as DestBlendFactor;

// Formats and sample counts

/// The Vulkan format one guest colour surface rasterises into:
/// the 64-bit pair as raw register words, float surfaces as
/// RGBA16F so values above one survive, ordinary surfaces as
/// RGBA8, sRGB where gamma writes are asked for. The precedence
/// is the old renderer's: raw64 first, then float, then gamma.
pub(crate) fn colour_format(raw64: bool, float: bool, gamma: bool) -> vk::Format {
    if raw64 {
        vk::Format::R32G32_UINT
    } else if float {
        vk::Format::R16G16B16A16_SFLOAT
    } else if gamma {
        vk::Format::R8G8B8A8_SRGB
    } else {
        vk::Format::R8G8B8A8_UNORM
    }
}

/// The depth format a GXM scene attachment takes. Where guest
/// stencil state must have somewhere to land, a stencil-capable
/// format comes first. Where nothing in the scene touches
/// stencil - the caller judges that whole - float depth alone
/// comes first: its depth values are the depth-stencil format's
/// own, at half the texel, and no stencil plane is loaded,
/// tested, written or stored. `None` where no offered format
/// carries the depth-stencil attachment feature.
pub(crate) fn choose_gxm_depth_format(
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

pub(crate) fn depth_aspect(format: vk::Format) -> vk::ImageAspectFlags {
    if matches!(
        format,
        vk::Format::D32_SFLOAT_S8_UINT | vk::Format::D24_UNORM_S8_UINT
    ) {
        vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL
    } else {
        vk::ImageAspectFlags::DEPTH
    }
}

pub(crate) fn has_stencil(format: vk::Format) -> bool {
    depth_aspect(format).contains(vk::ImageAspectFlags::STENCIL)
}

/// The sample count one target rasterises at, or `None` when its
/// multisample state has no exact spelling here. The guest mode
/// is the native decision - 0 = NONE, 1 = 2X, 2 = 4X, exactly -
/// and the anti-aliasing setting may force one sample or a count
/// of its own. A forced count never replaces the guest's on a
/// surface storing raw samples: its stored extent is that
/// count's sample grid, so the decision itself lives in
/// `MsaaMode::samples`, shared with the wgpu path, and this is
/// its Vulkan spelling.
pub(crate) fn target_sample_count(
    multisample: u32,
    msaa_downscale: bool,
    mode: MsaaMode,
) -> Option<u32> {
    mode.samples(multisample, msaa_downscale)
}

/// One sample count as its Vulkan flag. Only the counts
/// [`target_sample_count`] names reach here; anything else
/// spells one sample rather than refusing a second time.
pub(crate) fn sample_flags(samples: u32) -> vk::SampleCountFlags {
    match samples {
        2 => vk::SampleCountFlags::TYPE_2,
        4 => vk::SampleCountFlags::TYPE_4,
        _ => vk::SampleCountFlags::TYPE_1,
    }
}

// Primitive and raster state

/// One guest primitive encoding as a Vulkan topology, or `None`
/// where the family has no exact spelling here and the scene
/// refuses by name. Strips, fans and triangle edges arrive
/// already expanded into the index list by the builder, so they
/// spell the same list topology as their plain family.
pub(crate) fn primitive_topology(primitive: u32) -> Option<vk::PrimitiveTopology> {
    Some(match primitive {
        0x0000_0000 | 0x0C00_0000 | 0x1000_0000 => vk::PrimitiveTopology::TRIANGLE_LIST,
        0x0400_0000 | 0x1400_0000 => vk::PrimitiveTopology::LINE_LIST,
        0x0800_0000 => vk::PrimitiveTopology::POINT_LIST,
        _ => return None,
    })
}

/// Indices in one whole primitive of this family, or `None`
/// where the encoding is unknown: assembly there is not this
/// judgement's to guess. A trailing partial primitive assembles
/// nothing on hardware.
pub(crate) fn primitive_index_multiple(primitive: u32) -> Option<u32> {
    Some(match primitive {
        0x0400_0000 | 0x1400_0000 => 2,
        0x0800_0000 => 1,
        0x0000_0000 | 0x0C00_0000 | 0x1000_0000 => 3,
        _ => return None,
    })
}

/// Whether this primitive family rasterises faces, so culling
/// and depth bias apply to it. Lines and points have no faces;
/// an unknown encoding answers as the old pipeline did - the
/// gate refuses it before a pipeline is built from it.
pub(crate) fn primitive_has_faces(primitive: u32) -> bool {
    !matches!(primitive, 0x0400_0000 | 0x0800_0000 | 0x1400_0000)
}

/// Guest draws rasterise filled: there is no guest polygon mode
/// state to translate, and line and point families reach their
/// shape through the topology above.
pub(crate) const POLYGON_MODE: vk::PolygonMode = vk::PolygonMode::FILL;

/// Counter-clockwise front, as under wgpu: the clip fixup's Y
/// flip already reverses winding before the positive-height
/// viewport, so the guest cull mapping below, the stencil faces
/// and the shader's `front_facing` keep the measured wgpu sense;
/// a clockwise front would flip them a second time.
pub(crate) const FRONT_FACE: vk::FrontFace = vk::FrontFace::COUNTER_CLOCKWISE;

/// The guest cull mode as Vulkan cull flags, against
/// [`FRONT_FACE`]: guest CW discards the back face, guest CCW
/// the front. An unknown mode refuses rather than drawing both
/// windings.
pub(crate) fn cull_flags(mode: u32) -> Option<vk::CullModeFlags> {
    Some(match mode {
        0 => vk::CullModeFlags::NONE,
        1 => vk::CullModeFlags::BACK,
        2 => vk::CullModeFlags::FRONT,
        _ => return None,
    })
}

// Depth and stencil

/// Guest compare function (depth bits 24:22, stencil bits 27:25
/// share the order) as a Vulkan compare op. The wgpu mapping is
/// the same table; this is its Vulkan spelling, table-tested so
/// the two cannot drift silently.
pub(crate) fn compare_op(code: u32) -> vk::CompareOp {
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

/// Whether a draw's depth state needs the depth test itself: a
/// write lands only through a passing test, and every function
/// but ALWAYS can reject. ALWAYS with no write passes every
/// fragment and stores nothing, so the pipeline disables the
/// test whole; the stencil test beside it is independent.
pub(crate) fn depth_test_needed(depth_func: u32, depth_write: bool) -> bool {
    depth_write || (depth_func >> 22) & 0x7 != 7
}

pub(crate) fn stencil_op(code: u32) -> vk::StencilOp {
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

/// Whether raw stencil words are the guest default (always,
/// keep), so they need no stencil attachment to be reproduced.
pub(crate) fn stencil_is_default(words: &[u32; 14], two_sided: bool) -> bool {
    let face = |o: usize| {
        (words[o] >> 25) & 0x7 == 7 && words[o + 1..o + 4].iter().all(|op| op & 0x7 == 0)
    };
    face(0) && (!two_sided || face(7))
}

pub(crate) fn stencil_face(words: &[u32; 14], offset: usize) -> vk::StencilOpState {
    vk::StencilOpState::default()
        .fail_op(stencil_op(words[offset + 1]))
        .pass_op(stencil_op(words[offset + 3]))
        .depth_fail_op(stencil_op(words[offset + 2]))
        .compare_op(compare_op(words[offset] >> 25))
        .compare_mask(words[offset + 4] & 0xff)
        .write_mask(words[offset + 5] & 0xff)
        .reference(words[offset + 6] & 0xff)
}

// Blend and colour writes

/// One guest blend factor as a Vulkan blend factor, or `None`
/// where there is no exact spelling: factor 11
/// (`DST_ALPHA_SATURATE`) in the colour equation is approximated
/// on the wgpu path and refused here rather than copied. In the
/// alpha equation a saturate factor's alpha component is one,
/// so factors 10 and 11 both spell `ONE` exact there.
pub(crate) fn blend_factor(code: u8, alpha: bool) -> Option<vk::BlendFactor> {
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

/// One factor of a recovered destination blend, as the linker
/// spells it, in Vulkan terms.
pub(crate) fn dest_blend_factor(factor: DestBlendFactor) -> vk::BlendFactor {
    match factor {
        DestBlendFactor::Zero => vk::BlendFactor::ZERO,
        DestBlendFactor::One => vk::BlendFactor::ONE,
        DestBlendFactor::Src => vk::BlendFactor::SRC_COLOR,
        DestBlendFactor::SrcAlpha => vk::BlendFactor::SRC_ALPHA,
        DestBlendFactor::OneMinusSrcAlpha => vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
    }
}

/// One guest blend component. `NONE` replaces the component;
/// `MIN` and `MAX` take their operands unscaled. An unknown
/// function refuses rather than defaulting to add.
pub(crate) fn blend_component(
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

/// The guest colour write mask: bit 0 alpha, 1 red, 2 green,
/// 3 blue.
pub(crate) fn colour_write_mask(mask: u8, fragment_enabled: bool) -> vk::ColorComponentFlags {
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

/// The write mask for a single-channel ALPHA target: the stored
/// alpha lives in the host's red channel, and the guest writes
/// it only where its alpha write bit (bit 0, as
/// [`colour_write_mask`] spells it) is set.
pub(crate) fn alpha_single_write_mask(mask: u8, fragment_enabled: bool) -> vk::ColorComponentFlags {
    if colour_write_mask(mask, fragment_enabled).contains(vk::ColorComponentFlags::A) {
        vk::ColorComponentFlags::R
    } else {
        vk::ColorComponentFlags::empty()
    }
}

/// Which guest blend equations a pipeline actually blends with,
/// `(colour, alpha)`: neither where a dual-source or recovered
/// dest blend replaces both, blending is disabled on a raw64
/// target, or no channel is written (mask 0, or the fragment
/// program disabled); the alpha equation alone on an
/// alpha-single target, whose stored channel it blends; and
/// otherwise each equation only where its channels are written.
/// An equation outside this is never evaluated, so an
/// unspellable factor in it - factor 11 - refuses nothing.
#[allow(clippy::too_many_arguments)]
pub(crate) fn guest_blend_equations_used(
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

/// Whether every guest blend equation the pipeline blends with
/// (see [`guest_blend_equations_used`]) has an exact Vulkan
/// spelling. `blend_state` is mask, colour function, alpha
/// function, colour source and destination, alpha source and
/// destination, as the guest states them.
#[allow(clippy::too_many_arguments)]
pub(crate) fn guest_blend_state_spellable(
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
    (!colour_used
        || blend_component(blend_state[1], blend_state[3], blend_state[4], false).is_some())
        && (!alpha_used
            || blend_component(blend_state[2], blend_state[5], blend_state[6], true).is_some())
}

// Sampler state

/// One guest texture address mode as a Vulkan address mode.
/// Full-border clamp (5) reads the border colour outside the
/// texture - transparent black, as the sampler spells it -
/// where clamp-to-edge would smear the edge texel across a
/// projected lookup's outside. Ignore-border clamp (6) is
/// clamp-to-edge by name. Half-border clamp (7) has no Vulkan
/// spelling: its outside is half border, half edge under linear
/// filtering, so it keeps clamp-to-edge and stays counted as
/// silent state. Past the guest's eight modes there is no
/// spelling.
pub(crate) fn address_mode(mode: u32) -> Option<vk::SamplerAddressMode> {
    Some(match mode {
        0 | 4 => vk::SamplerAddressMode::REPEAT,
        1 => vk::SamplerAddressMode::MIRRORED_REPEAT,
        2 | 6 | 7 => vk::SamplerAddressMode::CLAMP_TO_EDGE,
        3 => vk::SamplerAddressMode::MIRROR_CLAMP_TO_EDGE,
        5 => vk::SamplerAddressMode::CLAMP_TO_BORDER,
        _ => return None,
    })
}

/// One guest address mode as the sampler spells it on
/// this device: mirror clamp exact only where creation
/// enabled it, mirrored repeat where the device never
/// granted the exact mode.
pub(crate) fn sampler_address_mode(mode: u32, mirror_clamp: bool) -> Option<vk::SamplerAddressMode> {
    if mode == 3 && !mirror_clamp {
        Some(vk::SamplerAddressMode::MIRRORED_REPEAT)
    } else {
        address_mode(mode)
    }
}

/// One guest filter ask as a Vulkan filter. The caller has
/// already judged whether the planned format filters linearly
/// on this device; nearest is the exact fallback, never a
/// refusal.
pub(crate) fn sampler_filter(linear: bool) -> vk::Filter {
    if linear {
        vk::Filter::LINEAR
    } else {
        vk::Filter::NEAREST
    }
}

/// The mip filter ask as a Vulkan mipmap mode, under the same
/// judgement as [`sampler_filter`].
pub(crate) fn sampler_mipmap_mode(linear: bool) -> vk::SamplerMipmapMode {
    if linear {
        vk::SamplerMipmapMode::LINEAR
    } else {
        vk::SamplerMipmapMode::NEAREST
    }
}

// Colour surface kind, blend need and packed vertex rows

/// The attachment one guest colour surface rasterises into, as
/// the wgpu chain holds it: ordinary and packed 32-bit-or-narrower
/// surfaces as RGBA8 (sRGB when gamma writes are asked for),
/// float surfaces as RGBA16F so values above one survive, and
/// the 64-bit pair as raw register words. Readback bytes are
/// this attachment's own, which is what a later reinterpreted
/// sample names.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum ColourKind {
    Unorm8,
    Srgb8,
    Float16,
    Raw64,
}

impl ColourKind {
    pub(crate) fn of(target: &RttTarget) -> Self {
        Self::of_format(target.format, target.gamma)
    }
    /// The kind a colour format and gamma spell alone,
    /// for a holder of neither a target nor a surface:
    /// a chain entry stands at the raster extent, so
    /// spelling it as either identity only to ask its
    /// kind would name a surface it is not.
    pub(crate) fn of_format(format: u32, gamma: bool) -> Self {
        if vitars_platform::gpu::raw64_color_format(format) {
            Self::Raw64
        } else if vitars_platform::gpu::float_color_format(format) {
            Self::Float16
        } else if gamma {
            Self::Srgb8
        } else {
            Self::Unorm8
        }
    }
    pub(crate) fn format(self) -> vk::Format {
        colour_format(
            self == Self::Raw64,
            self == Self::Float16,
            self == Self::Srgb8,
        )
    }
    pub(crate) fn bytes_per_texel(self) -> usize {
        match self {
            Self::Unorm8 | Self::Srgb8 => 4,
            Self::Float16 | Self::Raw64 => 8,
        }
    }
    /// Bytes the tight readback of a `width` x `height`
    /// attachment of this kind occupies: eight a texel for
    /// the float and raw64 kinds, four for the byte kinds.
    pub(crate) fn readback_size(self, width: u32, height: u32) -> u64 {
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
    pub(crate) fn clear_value(self, clear: [f32; 4]) -> [f32; 4] {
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
        [
            decode(clear[0]),
            decode(clear[1]),
            decode(clear[2]),
            clear[3],
        ]
    }
    pub(crate) fn alpha_single(self, target: &RttTarget) -> bool {
        self == Self::Unorm8 && crate::gpu_state::alpha_single_color_format(target.format)
    }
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
pub(crate) fn guest_blend_needed(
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

/// whole where it fetches natively, the repacked lane
/// otherwise. A function of the format alone, so pipeline
/// creation derives the row stride from the key's layout
/// exactly as planning packed it.
pub(crate) fn packed_attr_bytes(format: vk::Format) -> u32 {
    use vk::Format as F;
    match format {
        F::R8_USCALED | F::R8_SSCALED | F::R8_UNORM | F::R8_SNORM | F::R8_UINT | F::R8_SINT => 1,
        F::R8G8_USCALED
        | F::R8G8_SSCALED
        | F::R8G8_UNORM
        | F::R8G8_SNORM
        | F::R16_USCALED
        | F::R16_SSCALED
        | F::R16_UNORM
        | F::R16_SNORM
        | F::R16_SFLOAT
        | F::R8G8_UINT
        | F::R8G8_SINT
        | F::R16_UINT
        | F::R16_SINT => 2,
        F::R8G8B8_USCALED
        | F::R8G8B8_SSCALED
        | F::R8G8B8_UNORM
        | F::R8G8B8_SNORM
        | F::R8G8B8_UINT
        | F::R8G8B8_SINT => 3,
        F::R8G8B8A8_USCALED
        | F::R8G8B8A8_SSCALED
        | F::R8G8B8A8_UNORM
        | F::R8G8B8A8_SNORM
        | F::R16G16_USCALED
        | F::R16G16_SSCALED
        | F::R16G16_UNORM
        | F::R16G16_SNORM
        | F::R16G16_SFLOAT
        | F::R32_SFLOAT
        | F::R8G8B8A8_UINT
        | F::R8G8B8A8_SINT
        | F::R16G16_UINT
        | F::R16G16_SINT => 4,
        F::R16G16B16_USCALED
        | F::R16G16B16_SSCALED
        | F::R16G16B16_UNORM
        | F::R16G16B16_SNORM
        | F::R16G16B16_SFLOAT
        | F::R16G16B16_UINT
        | F::R16G16B16_SINT => 6,
        F::R16G16B16A16_USCALED
        | F::R16G16B16A16_SSCALED
        | F::R16G16B16A16_UNORM
        | F::R16G16B16A16_SNORM
        | F::R16G16B16A16_SFLOAT
        | F::R32G32_SFLOAT
        | F::R16G16B16A16_UINT
        | F::R16G16B16A16_SINT => 8,
        F::R32G32B32_SFLOAT => 12,
        // The repacked lane, and anything unlisted: a full
        // vec4<f32> is the only other spelling packed.
        _ => 16,
    }
}

/// The packed row stride for a layout: each attribute at
/// a four-aligned offset, the row four-aligned whole. No
/// attribute keeps the zero vec4 row it always had.
pub(crate) fn packed_stride_of(attrs: impl Iterator<Item = (u32, vk::Format)>) -> u32 {
    let mut end = 0u32;
    let mut any = false;
    for (offset, format) in attrs {
        any = true;
        end = end.max(offset + packed_attr_bytes(format));
    }
    if any { end.next_multiple_of(4) } else { 16 }
}

#[cfg(test)]
#[path = "translate_tests.rs"]
mod tests;
