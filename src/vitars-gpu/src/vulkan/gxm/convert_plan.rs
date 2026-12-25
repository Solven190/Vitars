//! The conversion spelling for a surface sampled under another
//! descriptor: convert, byte-view and guest-decode plans, and
//! planning the converted binding a scene samples through.

use super::texture_plan::linear_proof_holds;
use super::*;
use crate::gxm::float_guest_chain_present;

/// The colour selector as the conversion shader spells
/// it: a value the surface's encode reads identically to
/// another normalises onto it, so the pipeline cache keys
/// the generated shader and not the spelling.
fn normalised_colour_selector(base: u32, sel: u32) -> u32 {
    match base {
        // The four-lane permutations: every value routes
        // the lanes differently.
        0x0000_0000 | 0x5000_0000 | 0x6000_0000 | 0xD080_0000 | 0xE080_0000 => sel,
        // Selector 1 alone swaps the outer lanes.
        0x1000_0000 | 0x4000_0000 | 0x6080_0000 | 0xA080_0000 | 0x2100_0000 | 0x3100_0000
        | 0x4100_0000 => u32::from(sel == 1),
        // U5U6U5: selector 0 alone swaps them.
        0x3000_0000 => u32::from(sel != 0),
        // One and two lanes in order: no selector at all.
        _ => 0,
    }
}

/// The descriptor selector as the conversion shader
/// spells it, normalised the same way.
fn normalised_descriptor_selector(base_format: u32, sel: u32) -> u32 {
    match base_format {
        // SWIZZLE1: every value routes differently.
        0x00 | 0x01 | 0x09..=0x0b | 0x12 | 0x13 | 0x17 | 0x18 => sel,
        // SWIZZLE2: 0, 6 and 7 are the one routing.
        0x07 | 0x08 | 0x0f..=0x11 => {
            if sel <= 5 {
                sel
            } else {
                0
            }
        }
        // SWIZZLE4: past 3 is the identity routing.
        0x02 | 0x03 | 0x0c | 0x0d | 0x14 | 0x16 => {
            if sel <= 3 {
                sel
            } else {
                0
            }
        }
        // U5U6U5: selector 0 alone swaps the outer lanes.
        0x05 => u32::from(sel != 0),
        // Selector 1 alone swaps or reorders.
        _ => u32::from(sel == 1),
    }
}

/// The conversion spelling for `surface` sampled under
/// `texture`, or `None` where the CPU overlay keeps it:
/// another pitch or texel width, a descriptor this one
/// surface's tight rows do not wholly cover, or a raw64
/// surface whose words no
/// float texture load spells. The descriptor names a
/// translated sub-rectangle of the surface's own texels
/// at its own pitch - the whole surface at offset zero,
/// or a window deep inside a large target - so the
/// conversion shader replays the overlay per texel
/// exactly, loading the source texel the translation
/// names: encode the attachment lane as the surface
/// format packs it, decode those guest bytes as the
/// descriptor format reads them. A texel width that
/// differs would shift every later texel's bytes across
/// surface texels, which no per-texel shader spells, so
/// that spelling keeps the reconstruction whole, as does
/// a composite two surfaces wrote between them.
pub(super) fn convert_spec(
    texture: &GxmTexture,
    surface: &TargetSurface,
) -> Option<super::retained_colour::ColourConvertSpec> {
    convert_spec_inner(texture, surface, false)
}

/// [`convert_spec`] for a window of the reader's own
/// target: a rectangle judgement, so the byte-mapped
/// drift arm below never spells it.
pub(super) fn convert_spec_window(
    texture: &GxmTexture,
    surface: &TargetSurface,
) -> Option<super::retained_colour::ColourConvertSpec> {
    convert_spec_inner(texture, surface, true)
}

fn convert_spec_inner(
    texture: &GxmTexture,
    surface: &TargetSurface,
    window: bool,
) -> Option<super::retained_colour::ColourConvertSpec> {
    let kind = kind_of(
        surface.addr,
        surface.width,
        surface.height,
        surface.stride_px,
        surface.format,
        surface.gamma,
    );
    let base = surface.format & 0xF180_0000;
    if kind == ColourKind::Raw64
        || !encode_supported(kind, surface.format)
        || !(texture.texel == TexelSeam::Rgba8
            || (descriptor_is_wide(texture.base_format)
                && texture.texel == TexelSeam::Rgba16Float))
        || texture.width == 0
        || texture.height == 0
        || texture.faces != 1
        || texture.compressed.is_some()
        || texture.planar_yuv.is_some()
        || !raw_payload_is_identity(texture)
        || !descriptor_supported(texture)
        // A half or float surface's NaN payload does not
        // survive the texture load and repack the encode
        // spells, where the CPU encode copies the raw
        // bits: only a descriptor decoding the same float
        // lane, whose byte a NaN lands on either way,
        // converts. Packed float lanes quantise through
        // packed_word and carry no payload to lose.
        || (kind == ColourKind::Float16
            && matches!(base, 0xF000_0000 | 0x0080_0000 | 0x1080_0000)
            && !matches!(texture.base_format, 0x0b | 0x11 | 0x12 | 0x13))
        // A declared mip chain converts where
        // `convert_chain_levels` honours it, judged by
        // the caller against the image it writes; a
        // self window keeps the refusal it always had,
        // its attachment window generating no chain.
        || (window && mips_for_texture(texture))
        || float_guest_chain_present(texture)
    {
        return None;
    }
    let bpp = guest_bytes_per_pixel(surface.format)? as u128;
    if descriptor_bytes(texture.base_format) != Some(bpp as usize) {
        return None;
    }
    // The single-source translation, in wide arithmetic:
    // the descriptor starts a whole number of guest texels
    // into the surface, its rows run at the guest pitch,
    // and every row lands inside the surface's tight row
    // it names, so this surface alone tight-covers the
    // descriptor whole.
    let pitch = surface.stride_px.max(surface.width) as u128 * bpp;
    let offset = texture.data_addr.checked_sub(surface.addr)? as u128;
    if pitch == 0 || !offset.is_multiple_of(bpp) {
        return None;
    }
    let translated = texture.row_bytes as u128 == pitch
        && offset % pitch + texture.width as u128 * bpp <= surface.width as u128 * bpp
        && offset / pitch + texture.height as u128 <= surface.height as u128;
    // A descriptor pitched differently from the surface
    // it names - the logged 360x204 tight-row view over a
    // 384-stride surface - reads the surface's byte
    // space row by row, drifting through pitch padding
    // the overlay spells as zero guest bytes. The shader
    // replays that byte space exactly where the
    // descriptor is anchored at the surface (the
    // overlay's zero grace) and its last texel stays
    // inside the surface span plus one pitch row. A
    // self-window is a rectangle judgement, so the
    // window spelling never takes this arm.
    let stride_px = surface.stride_px.max(surface.width) as u128;
    let row_texels = texture.row_bytes as u128 / bpp;
    let last_texel =
        offset / bpp + (texture.height as u128 - 1) * row_texels + texture.width as u128;
    let byte_mapped = !window
        && (texture.row_bytes as u128).is_multiple_of(bpp)
        && row_texels >= texture.width as u128
        && offset <= TARGET_SAMPLE_SLACK as u128
        && surface.width > 0
        && surface.height > 0
        && last_texel <= stride_px * (surface.height as u128 + 1);
    if !translated && !byte_mapped {
        return None;
    }
    let (src_offset, byte_map) = if translated {
        (
            (
                u32::try_from(offset % pitch / bpp).ok()?,
                u32::try_from(offset / pitch).ok()?,
            ),
            [0; 4],
        )
    } else {
        (
            (u32::try_from(offset / bpp).ok()?, 0),
            [
                u32::try_from(row_texels).ok()?,
                u32::try_from(stride_px).ok()?,
                surface.width,
                surface.height,
            ],
        )
    };
    Some(super::retained_colour::ColourConvertSpec {
        surface_base: base,
        colour_selector: normalised_colour_selector(base, (surface.format >> 20) & 3),
        descriptor_base: texture.base_format,
        descriptor_selector: normalised_descriptor_selector(texture.base_format, selector(texture)),
        float_source: kind == ColourKind::Float16,
        src_offset,
        byte_map,
        float_output: false,
    })
}

/// One surface's part in a byte-view conversion: its
/// index in the surfaces judged, its tight width, its
/// guest bytes a pixel, its guest pitch in pixels, the
/// rows of it the descriptor's byte space can touch,
/// and the guest encode spelling its rows land
/// through where no copy spells them.
pub(super) struct ByteViewPart {
    pub(super) index: usize,
    pub(super) width: u32,
    pub(super) guest_bpp: u32,
    pub(super) pitch_px: u32,
    pub(super) rows: u32,
    pub(super) shift: u64,
    pub(super) encode: Option<super::GuestEncodeSpec>,
}

/// How one surface's tight rows land in the scratch
/// byte space: copied whole where its encode is the
/// identity byte layout, encoded through its guest
/// encode spelling where it packs, permutes or narrows
/// its lanes. A NaN-capable float surface encodes
/// from its raw half bits, so a NaN's sign and
/// payload land as the CPU encode copies them; the
/// packed-float formats spell no NaN and encode from
/// their lanes' values, as the conversion shader
/// already spells them.
fn guest_encode_part(
    kind: ColourKind,
    format: u32,
) -> Option<Option<super::GuestEncodeSpec>> {
    if encode_is_identity(kind, format) {
        return Some(None);
    }
    let base = format & 0xF180_0000;
    Some(Some(super::GuestEncodeSpec {
        surface_base: base,
        colour_selector: normalised_colour_selector(base, (format >> 20) & 3),
        float_source: kind == ColourKind::Float16,
        raw_halves: kind == ColourKind::Float16
            && matches!(base, 0xF000_0000 | 0x0080_0000 | 0x1080_0000),
    }))
}

/// The copies that build `texture`'s byte view of
/// `surfaces` on the GPU, the lane routing its sample
/// view spells, and where in the scratch byte space
/// the descriptor's rows start and how wide its texels
/// are, or `None` where the CPU overlay keeps it. The
/// descriptor spells guest lanes an image format
/// holds whole - one, two or four byte lanes, the
/// signed and float 16-bit lanes, or the single-float
/// word, under their selector
/// routing, signed lanes as SNORM, or the half and
/// word seams - and the overlay covers it:
/// image-to-buffer-to-image copies and guest encodes
/// then land each surface's tight rows where
/// the overlay paints them, in pass order, each at its
/// own guest pitch and at its address relative to the
/// earliest byte either side names - a surface
/// reformatted over a wider-pitched one overwrites the
/// first part of the byte space contiguously, an offset
/// descriptor reads the same space shifted, and a
/// descriptor row narrower than the surface pitch reads
/// across the surface's row padding exactly as the
/// overlay's byte space spells it. The scratch holds the
/// whole space, so a copied row running past the
/// descriptor's last byte is harmless.
pub(super) fn byte_view_parts(
    texture: &GxmTexture,
    surfaces: &[TargetSurface],
) -> Option<(Vec<ByteViewPart>, u32, u64, u32)> {
    byte_view_parts_mixed(texture, surfaces, &[])
}

/// [`byte_view_parts`] where plane injections cover the
/// descriptor bytes the colour overlay does not: the
/// copies paint the colour byte space as always and the
/// patch writes the injected bytes over it, so coverage
/// is the overlay's plus the injections' guest
/// intervals, judged by the one overlay judgement.
pub(super) fn byte_view_parts_mixed(
    texture: &GxmTexture,
    surfaces: &[TargetSurface],
    injected: &[(u128, u128)],
) -> Option<(Vec<ByteViewPart>, u32, u64, u32)> {
    let (texel_bytes, components) = byte_view_routing(texture)?;
    byte_space_parts(texture, surfaces, injected, texel_bytes, components, true)
}

/// The decode spelling for `texture`, where the guest
/// decode pass spells its decode whole: every
/// descriptor the overlay reconstruction spells,
/// save the two-float word whose exact lanes no
/// decode output holds - its byte view already
/// serves selector zero, the only selector the seam
/// check admits. Gamma rides the byte image's sRGB
/// view after the decode, alpha linear as the CPU
/// upload spells it, and a wide descriptor's gamma
/// clears as the reconstruction clears it.
pub(super) fn guest_decode_spec(texture: &GxmTexture) -> Option<super::GuestDecodeSpec> {
    (descriptor_supported(texture) && texture.base_format != 0x1e).then_some(
        super::GuestDecodeSpec {
            base_format: texture.base_format,
            selector: normalised_descriptor_selector(texture.base_format, selector(texture)),
            float_texels: false,
            byte_texels: false,
            raw_texels: false,
        },
    )
}

/// [`byte_view_parts`] for the guest decode pass: the
/// same copies and coverage, at the descriptor's own
/// texel width, with no lane routing - the decode
/// shader routes - and no alignment owed: it reads
/// guest bytes at any offset and row pitch the
/// overlay spells.
pub(super) fn guest_decode_parts(
    texture: &GxmTexture,
    surfaces: &[TargetSurface],
) -> Option<(Vec<ByteViewPart>, u32, u64, u32)> {
    guest_decode_parts_mixed(texture, surfaces, &[])
}

/// [`guest_decode_parts`] where plane injections
/// cover the descriptor bytes the colour overlay
/// does not, as [`byte_view_parts_mixed`] spells it.
pub(super) fn guest_decode_parts_mixed(
    texture: &GxmTexture,
    surfaces: &[TargetSurface],
    injected: &[(u128, u128)],
) -> Option<(Vec<ByteViewPart>, u32, u64, u32)> {
    guest_decode_spec(texture)?;
    let texel_bytes = u32::try_from(descriptor_bytes(texture.base_format)?).ok()?;
    byte_space_parts(texture, surfaces, injected, texel_bytes, 0, false)
}

/// The parts landing the descriptor's guest byte
/// space in scratch, judged whole: the overlay covers
/// it, every surface it touches copies or encodes
/// exact, and each copy lands at whole attachment
/// texels - an encode writes guest bytes at any
/// offset, so it owes no alignment. `aligned` is the
/// plain byte view's upload alignment, which the
/// decode pass does not owe.
fn byte_space_parts(
    texture: &GxmTexture,
    surfaces: &[TargetSurface],
    injected: &[(u128, u128)],
    texel_bytes: u32,
    components: u32,
    aligned: bool,
) -> Option<(Vec<ByteViewPart>, u32, u64, u32)> {
    // A declared mip chain is the caller's judgement
    // against the image the parts land in
    // (`convert_chain_levels`); the parts spell level 0
    // either way.
    if (aligned && !texture.row_bytes.is_multiple_of(texel_bytes))
        || float_guest_chain_present(texture)
        || !overlay_shape(texture, surfaces)
            .is_some_and(|shape| overlay_covers(&shape, surfaces, injected))
    {
        return None;
    }
    let touching: Vec<usize> = surfaces
        .iter()
        .enumerate()
        .filter(|(_, surface)| surface_tight_intersects_descriptor(texture, surface))
        .map(|(index, _)| index)
        .collect();
    if touching.is_empty() {
        return None;
    }
    // The scratch byte space starts at the earliest byte
    // the descriptor or a touching surface names, so
    // every copy and the upload land at a plain offset.
    let origin = touching
        .iter()
        .map(|&index| surfaces[index].addr)
        .min()
        .unwrap()
        .min(texture.data_addr);
    let offset = u64::from(texture.data_addr - origin);
    if aligned && !offset.is_multiple_of(u64::from(texel_bytes)) {
        return None;
    }
    // The descriptor's byte space the scratch buffer
    // holds: its offset, every tight row at its pitch,
    // the last row tight only.
    let scratch = offset as u128
        + (texture.height as u128 - 1) * texture.row_bytes as u128
        + texture.width as u128 * texel_bytes as u128;
    let mut parts = Vec::new();
    for index in touching {
        let surface = &surfaces[index];
        let geometry = SurfaceGeometry::new(*surface)?;
        let encode = guest_encode_part(geometry.kind, surface.format)?;
        let shift = u64::from(surface.addr - origin);
        // A copy lands whole texels: its offset must spell
        // whole attachment texels, as the upload's must.
        if encode.is_none()
            && !shift.is_multiple_of(geometry.kind.bytes_per_texel() as u64)
        {
            return None;
        }
        // Rows starting inside the byte space, capped by
        // the surface's own height: a narrower-pitched
        // surface contributes more rows than the
        // descriptor has, a wider-pitched one fewer.
        let rows = if (shift as u128) < scratch {
            ((scratch - 1 - shift as u128) / geometry.pitch + 1).min(surface.height as u128)
        } else {
            0
        };
        if rows == 0 {
            continue;
        }
        parts.push(ByteViewPart {
            index,
            width: surface.width,
            guest_bpp: geometry.guest_bpp as u32,
            pitch_px: surface.stride_px.max(surface.width),
            rows: u32::try_from(rows).ok()?,
            shift,
            encode,
        });
    }
    if parts.is_empty() {
        return None;
    }
    Some((parts, components, offset, texel_bytes))
}

/// A byte descriptor's texel width and lane routing, or
/// `None` where no image format spells its decode: the
/// routing packs three bits a channel in Vulkan
/// component-swizzle order (zero, one, R, G, B, A as
/// 1..=6), zero whole for the identity routing. Signed
/// lanes sample as SNORM - Vulkan's max(c/127, -1) is
/// the signed decode whole, -128 clamp included - on
/// the half seam the wide spelling carries. Gamma
/// refuses the narrow lanes: their sRGB formats are
/// not ones a device owes, where the four-lane sRGB
/// image decodes before the view routes and the
/// overlay routes bytes first, so a selector moving
/// alpha across that boundary keeps the reconstruction
/// and colour lanes permuting among themselves stay
/// exact. The unsigned 16-bit lanes keep the
/// reconstruction: their established byte seam
/// quantises to eight bits, where an R16 UNORM image
/// would sample the whole lane and spell a different
/// picture from every other path. Gamma refuses the
/// word lanes as it refuses the narrow ones. F32
/// samples through R32 float, whose decode is the
/// lane whole, under SWIZZLE1; the magnitude,
/// unsigned and signed 32-bit words have no such
/// format, and the packed-float words' image formats
/// spell an all-ones exponent as infinity or NaN
/// where the established decode spells it finite, so
/// those keep the reconstruction.
fn byte_view_routing(texture: &GxmTexture) -> Option<(u32, u32)> {
    let sel = selector(texture);
    let pack = |lanes: [u32; 4]| {
        if lanes == [3, 4, 5, 6] {
            0
        } else {
            1 + (lanes[0] | lanes[1] << 3 | lanes[2] << 6 | lanes[3] << 9)
        }
    };
    // SWIZZLE1 over the one lane, fills included.
    let swizzle1 = pack(match sel {
        0 => [3, 1, 1, 2],
        1 => [3, 1, 1, 1],
        2 => [3, 2, 2, 2],
        3 => [3, 3, 3, 3],
        4 => [3, 3, 3, 1],
        5 => [3, 3, 3, 2],
        6 => [1, 1, 1, 3],
        _ => [2, 2, 2, 3],
    });
    // SWIZZLE2 over the two lanes; past 5 is selector 0.
    let swizzle2 = pack(match sel {
        1 => [3, 4, 1, 1],
        2 => [3, 3, 3, 4],
        3 => [4, 4, 4, 3],
        4 => [3, 4, 3, 4],
        5 => [4, 3, 1, 1],
        _ => [3, 4, 1, 2],
    });
    // SWIZZLE4 over memory-order lanes; past 3 identity.
    let swizzle4 = pack(match sel {
        1 => [5, 4, 3, 6],
        2 => [6, 5, 4, 3],
        3 => [4, 5, 6, 3],
        _ => [3, 4, 5, 6],
    });
    Some(match (texture.base_format, texture.texel) {
        (0x00, TexelSeam::Rgba8) if !texture.gamma => (1, swizzle1),
        (0x01, TexelSeam::Rgba16Float) if !texture.gamma => (1, swizzle1),
        (0x07, TexelSeam::Rgba8) if !texture.gamma => (2, swizzle2),
        (0x08, TexelSeam::Rgba16Float) if !texture.gamma => (2, swizzle2),
        // U8U8U8U8: alpha crosses at selectors 2 and 3.
        (0x0c, TexelSeam::Rgba8) if !(texture.gamma && matches!(sel, 2 | 3)) => {
            (4, swizzle4)
        }
        (0x0d, TexelSeam::Rgba16Float) if !texture.gamma => (4, swizzle4),
        // S16 and F16: one 16-bit lane under SWIZZLE1.
        (0x0a | 0x0b, TexelSeam::Rgba16Float) if !texture.gamma => (2, swizzle1),
        // S16S16 and F16F16: two lanes under SWIZZLE2.
        (0x10 | 0x11, TexelSeam::Rgba16Float) if !texture.gamma => (4, swizzle2),
        // S16S16S16S16 and F16F16F16F16 under SWIZZLE4.
        (0x1b | 0x1d, TexelSeam::Rgba16Float) if !texture.gamma => (8, swizzle4),
        (0x1e, TexelSeam::Rg32Float) if sel == 0 && !texture.gamma => (8, 0),
        // F32: one float lane under SWIZZLE1.
        (0x12, TexelSeam::Rgba8 | TexelSeam::Rgba16Float) if !texture.gamma => (4, swizzle1),
        _ => return None,
    })
}


impl GxmSceneRenderer {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn plan_convert_texture(
        &mut self,
        device: &Device,
        target: &RttTarget,
        texture: &GxmTexture,
        convert: &ConvertBind,
        cube_sampler: bool,
        keep_earlier: bool,
        limits: &vk::PhysicalDeviceLimits,
        planned: &mut PlannedScene,
        dedup: &mut TextureDedup,
    ) -> PlanResult<usize> {
        // A spelling no view binds directly converts from
        // the retained images in this scene's command
        // buffer: one surface through the conversion
        // shader, a byte view through copies. A square
        // spelling on a cube sampler converts into a cube
        // image, the one face replicated over its six
        // layers at submit, as the reconstructed upload
        // replicated it. The checks an upload of the
        // reconstructed texels would face still refuse
        // whole, so eligibility does not move.
        let sample_format = match &convert {
            ConvertBind::Byte { format, .. } => *format,
            ConvertBind::Shader { spec, .. }
                if descriptor_is_wide(spec.descriptor_base) =>
            {
                vk::Format::R16G16B16A16_SFLOAT
            }
            _ if texture.gamma => vk::Format::R8G8B8A8_SRGB,
            _ => vk::Format::R8G8B8A8_UNORM,
        };
        let target_bytes =
            target_bytes(target);
        // The image the conversion writes: mutable
        // UNORM under a shader conversion, whose gamma
        // view samples it as sRGB; the binding's own
        // format under a byte view, uploaded whole.
        let cube = cube_sampler;
        let (image_format, usage, flags) = match &convert {
            ConvertBind::Shader { spec, .. }
                if descriptor_is_wide(spec.descriptor_base) =>
            (
                vk::Format::R16G16B16A16_SFLOAT,
                vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::COLOR_ATTACHMENT,
                vk::ImageCreateFlags::empty(),
            ),
            ConvertBind::Shader { .. } => (
                vk::Format::R8G8B8A8_UNORM,
                vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::COLOR_ATTACHMENT,
                vk::ImageCreateFlags::MUTABLE_FORMAT,
            ),
            // A guest decode writes its image as a
            // shader conversion does: mutable UNORM
            // under gamma, whose sRGB view samples
            // it, half texels whole for a float
            // spelling.
            ConvertBind::Byte {
                decode: Some(spec),
                ..
            } => (
                guest_decode_format(*spec),
                vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::COLOR_ATTACHMENT,
                if spec.float_output() {
                    vk::ImageCreateFlags::empty()
                } else {
                    vk::ImageCreateFlags::MUTABLE_FORMAT
                },
            ),
            ConvertBind::Byte { .. } => (
                sample_format,
                vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
                vk::ImageCreateFlags::empty(),
            ),
        };
        // The declared mip chain substitution judged
        // this image can generate, as the reconstructed
        // upload generated it; one level where the
        // descriptor declares none.
        let levels =
            convert_chain_levels(texture, image_format, self.convert_support).unwrap_or(1);
        // Replication copies layer 0 over the other
        // five and generation blits each level down
        // from the one below: either takes transfers
        // both ways beside the conversion usage.
        let (usage, flags) = if cube || levels > 1 {
            (
                usage
                    | vk::ImageUsageFlags::TRANSFER_SRC
                    | vk::ImageUsageFlags::TRANSFER_DST,
                if cube {
                    flags | vk::ImageCreateFlags::CUBE_COMPATIBLE
                } else {
                    flags
                },
            )
        } else {
            (usage, flags)
        };
        let linear = texture_filter_linear(texture, levels)
            && linear_filter_supported(device, sample_format);
        // Per-binding checks before the dedup, device
        // proofs after it, as on the direct path.
        let refused = || {
            note_texture_refusal(format!(
                "converted retained sample cube {cube_sampler} addr {:#x} {}x{} target {:#x} sample_format {sample_format:?}",
                texture.data_addr, texture.width, texture.height, target.data_addr
            ));
            IneligibleReason::Texture
        };
        if (cube && texture.width != texture.height)
            || texture.width
                > if cube {
                    limits.max_image_dimension_cube
                } else {
                    limits.max_image_dimension2_d
                }
            || texture.height
                > if cube {
                    limits.max_image_dimension_cube
                } else {
                    limits.max_image_dimension2_d
                }
            || (cube && limits.max_image_array_layers < 6)
            || (!keep_earlier && own_surface_sample_refused(texture, target.data_addr, target_bytes))
            || address_mode(texture.addr_mode_u).is_none()
            || address_mode(texture.addr_mode_v).is_none()
        {
            return Err(refused().into());
        }
        // One conversion a scene however many draws bind
        // the spelling: the sources and spec name it.
        let same = |planned: &PlannedTexture| {
            planned.width == texture.width
                && planned.height == texture.height
                && planned.levels == levels
                && planned.cube == cube
                && planned.format == sample_format
                && match (&planned.colour_sample, &convert) {
                    (
                        Some(ColourSamplePlan::Shader {
                            spec,
                            source,
                            gamma,
                            ..
                        }),
                        ConvertBind::Shader {
                            spec: wanted,
                            source: wanted_source,
                        },
                    ) => {
                        spec == wanted
                            && source.image == wanted_source.image
                            && *gamma == texture.gamma
                    }
                    (
                        Some(ColourSamplePlan::Byte {
                            copies,
                            row_bytes,
                            components,
                            offset,
                            texel_bytes,
                            patch,
                            decode,
                            ..
                        }),
                        ConvertBind::Byte {
                            copies: wanted,
                            row_bytes: wanted_row,
                            components: wanted_components,
                            offset: wanted_offset,
                            texel_bytes: wanted_texel_bytes,
                            patch: wanted_patch,
                            decode: wanted_decode,
                            ..
                        },
                    ) => {
                        decode.map(|held| held.spec) == *wanted_decode
                            && row_bytes == wanted_row
                            && components == wanted_components
                            && offset == wanted_offset
                            && texel_bytes == wanted_texel_bytes
                            && copies.len() == wanted.len()
                            && copies.iter().zip(wanted).all(|(held, wanted)| {
                                held.source.image == wanted.source.image
                                    && held.guest_bpp == wanted.guest_bpp
                                    && held.pitch_px == wanted.pitch_px
                                    && held.rows == wanted.rows
                                    && held.shift == wanted.shift
                                    && held.encode == wanted.encode
                            })
                            && patch.len() == wanted_patch.len()
                            && patch.iter().zip(wanted_patch).all(|(held, wanted)| {
                                held.group.writer == wanted.writer
                                    && held.group.stencil == wanted.stencil
                                    && held.group.source.image == wanted.source.image
                                    && held.group.bytes == wanted.bytes
                            })
                    }
                    _ => false,
                }
        };
        let dedup_hash = convert_dedup_hash(
            texture.width,
            texture.height,
            levels,
            texture.gamma,
            cube,
            sample_format,
            convert,
        );
        let held = dedup
            .convert
            .get(&dedup_hash)
            .and_then(|bucket| bucket.iter().copied().find(|&i| same(&planned.textures[i])));
        if let Some(index) = held {
            if !linear_proof_holds(
                device,
                &mut planned.textures[index],
                sample_format,
                linear,
            ) {
                return Err(refused().into());
            }
            return Ok(index);
        }
        if !converted_format_usable(
            device.format_features(sample_format),
            linear,
            matches!(
                &convert,
                ConvertBind::Shader { spec, .. }
                    if descriptor_is_wide(spec.descriptor_base)
            ) || matches!(
                &convert,
                ConvertBind::Byte {
                    decode: Some(spec),
                    ..
                } if spec.float_output()
            ),
        ) || !device
                .image_format_properties(image_format, usage, flags)
                .is_some_and(|properties| {
                    texture.width <= properties.max_extent.width
                        && texture.height <= properties.max_extent.height
                        && levels <= properties.max_mip_levels
                })
        {
            return Err(refused().into());
        }
        // The bind is cloned only here, on a miss: a
        // repeat binding borrowed it whole.
        let colour_sample = match convert {
            ConvertBind::Shader { spec, source } => ColourSamplePlan::Shader {
                spec: *spec,
                source: *source,
                gamma: texture.gamma,
                convert: self.colour_convert(device, *spec)?,
            },
            ConvertBind::Byte {
                copies,
                row_bytes,
                components,
                offset,
                texel_bytes,
                patch,
                decode,
                ..
            } => {
                // Each patch group's entries ride the
                // arena as storage the dispatch reads,
                // at the device's storage offset
                // alignment; the pipeline was probed at
                // substitution, so this only names it.
                let mut planned_patch = Vec::with_capacity(patch.len());
                for group in patch {
                    let entries_bytes = (group.bytes.len() * 16) as u64;
                    // SAFETY: each entry's four words
                    // write its sixteen bytes whole,
                    // every entry of the reservation.
                    let entries_offset = unsafe {
                        planned.arena_reserve_filled(
                            ArenaFamily::Depth,
                            entries_bytes as usize,
                            limits.min_storage_buffer_offset_alignment as usize,
                            |entries| {
                                for (byte, entry) in
                                    group.bytes.iter().zip(entries.chunks_exact_mut(16))
                                {
                                    for (word, value) in entry
                                        .chunks_exact_mut(4)
                                        .zip([byte.dst, byte.x, byte.y, byte.lane])
                                    {
                                        word.copy_from_slice(&value.to_le_bytes());
                                    }
                                }
                            },
                        )?
                    };
                    planned_patch.push(PlannedPlanePatch {
                        group: group.clone(),
                        pipeline: self.plane_patch(device, group.spec())?,
                        entries_offset,
                        entries_bytes,
                    });
                }
                ColourSamplePlan::Byte {
                    copies: copies.clone(),
                    row_bytes: *row_bytes,
                    components: *components,
                    offset: *offset,
                    texel_bytes: *texel_bytes,
                    patch: planned_patch,
                    // The encode pipelines were probed
                    // at substitution, so this only
                    // names them, aligned with the
                    // copies they dispatch for.
                    encodes: copies
                        .iter()
                        .map(|copy| match copy.encode {
                            Some(spec) => self.guest_encode(device, spec).map(Some),
                            None => Ok(None),
                        })
                        .collect::<PlanResult<Vec<_>>>()?,
                    // The pipeline was probed at
                    // substitution, so this only
                    // names it.
                    decode: match decode {
                        Some(spec) => Some(PlannedGuestDecode {
                            spec: *spec,
                            pipeline: self.guest_decode(device, *spec)?,
                        }),
                        None => None,
                    },
                }
            }
        };
        let index = planned.textures.len();
        planned.textures.push(PlannedTexture {
            width: texture.width,
            height: texture.height,
            levels,
            layers: if cube { 6 } else { 1 },
            cube,
            format: sample_format,
            source_len: 0,
            source_id: None,
            copies: Vec::new(),
            depth_sample: None,
            colour_sample: Some(colour_sample),
            cache_key: None,
            cached: None,
            direct: false,
            linear_proven: linear,
            upload_bytes: 0,
            generate_mips: levels > 1,
        });
        dedup.convert.entry(dedup_hash).or_default().push(index);
        Ok(index)
    }
}
