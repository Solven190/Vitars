//! Planned texture shape: staging copies, format usability
//! and the guest byte counts a texture plan names.

use super::super::*;

/// One staging-to-image copy of a planned texture: one mip
/// level of one array layer, at its staging offset.
#[derive(Clone, Copy)]
pub(in super::super) struct PlannedCopy {
    pub(in super::super) offset: u64,
    pub(in super::super) width: u32,
    pub(in super::super) height: u32,
    pub(in super::super) level: u32,
    pub(in super::super) layer: u32,
}

/// One texture image a scene uploads or converts, deduplicated
/// within the scene.
pub(in super::super) struct PlannedTexture {
    pub(in super::super) width: u32,
    pub(in super::super) height: u32,
    pub(in super::super) levels: u32,
    /// Array layers: six for a cube map, one otherwise.
    pub(in super::super) layers: u32,
    pub(in super::super) cube: bool,
    pub(in super::super) format: vk::Format,
    pub(in super::super) source_len: usize,
    /// The decode this image uploads, when it uploads one:
    /// a repeat bind of the same decode dedupes by identity,
    /// and its resident bytes verify a dedupe hit against
    /// the actual pixels instead of trusting the texture
    /// key alone, so no second copy of level 0 is kept.
    /// `None` for a conversion, whose dedupe names its
    /// spec and source image instead.
    pub(in super::super) source_id: Option<Texels>,
    pub(in super::super) copies: Vec<PlannedCopy>,
    /// The retained depth-stencil surface this image is converted
    /// from before the pass, when the binding samples one.
    pub(in super::super) depth_sample: Option<DepthSamplePlan>,
    /// The retained colour surface this image is converted
    /// from before the pass, when the binding samples one
    /// under a spelling no view binds directly.
    pub(in super::super) colour_sample: Option<ColourSamplePlan>,
    /// The retained-image cache entry this texture uploads
    /// into, or `None` for a depth conversion and the dummy
    /// texel, which are never retained.
    pub(in super::super) cache_key: Option<TextureCacheKey>,
    /// The retained image and view a cache hit samples
    /// instead of uploading: `copies` is then empty, and
    /// the image rests in shader-read-only layout.
    pub(in super::super) cached: Option<(vk::Image, vk::ImageView)>,
    /// A retained colour image bound directly: `cached`
    /// names it, it rests in transfer-source layout rather
    /// than shader-readable, and the pass returns it there.
    pub(in super::super) direct: bool,
    /// The format's linear-filtering proof already ran for
    /// this planned texture: a repeat binding dedupes
    /// before the device proofs, and only a linear binding
    /// against an unproven entry re-runs that one check.
    pub(in super::super) linear_proven: bool,
    /// Image bytes the retained cache accounts, the whole
    /// mip chain included however it was produced.
    pub(in super::super) upload_bytes: u64,
    /// The mip chain is generated on the GPU by blitting
    /// each level down from the one above, so staging
    /// carries level 0 alone. False where the device
    /// cannot blit the format linearly: the chain is then
    /// built on the CPU into staging whole, as before.
    pub(in super::super) generate_mips: bool,
}

/// The upload shape of one bound texture: the Vulkan format
/// its texel seam spells, the layers and levels its image
/// takes, and the decoded byte count that shape expects.
pub(in super::super) struct TextureShape {
    pub(in super::super) format: vk::Format,
    /// Image array layers: six for a cube, one otherwise.
    pub(in super::super) layers: u32,
    /// Faces the decoded source actually carries: one for a
    /// flat texture replicated onto a cube sampler's faces.
    pub(in super::super) faces: u32,
    pub(in super::super) cube: bool,
    pub(in super::super) levels: u32,
    pub(in super::super) bytes_per_texel: usize,
    pub(in super::super) expected_bytes: usize,
    /// The decoded RG32F lanes respell as half float on
    /// upload: `format` is then R16G16_SFLOAT and staging
    /// carries four bytes a texel, while `bytes_per_texel`
    /// and `expected_bytes` still name the decoded source.
    /// Set by the planner, which alone knows the device;
    /// `texture_shape` leaves it false.
    pub(in super::super) half_convert: bool,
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
pub(in super::super) fn texture_shape(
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
pub(in super::super) fn mip_generation_supported(features: vk::FormatFeatureFlags) -> bool {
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
pub(in super::super) fn rg32_upload_format(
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
pub(in super::super) fn rg32_to_half_into(dst: &mut [u8], src: &[u8]) {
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
pub(in super::super) fn texture_filter_linear(texture: &GxmTexture, levels: u32) -> bool {
    texture.min_filter_linear
        || texture.mag_filter_linear
        || (texture.mip_filter != 0 && levels > 1)
}

/// Whether `format` can be sampled with linear filtering
/// on this device.
pub(in super::super) fn linear_filter_supported(device: &Device, format: vk::Format) -> bool {
    device
        .format_features(format)
        .contains(vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR)
}

/// Whether a format's optimal-tiling features carry an
/// uploaded sampled image, filtering linearly when asked.
pub(in super::super) fn texture_format_usable(features: vk::FormatFeatureFlags, linear: bool) -> bool {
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
pub(in super::super) fn converted_format_usable(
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
pub(in super::super) fn texture_format_fits(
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
pub(in super::super) fn texture_guest_bytes(texture: &GxmTexture) -> u64 {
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
pub(in super::super) fn plan_dummy_texture(planned: &mut PlannedScene, cube: bool) -> PlanResult<usize> {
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
