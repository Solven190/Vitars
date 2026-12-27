//! The conversion spelling for a surface sampled under another descriptor, and planning the converted binding. Recorded split of `scene.rs` (the restructure's convert sub-plan slice, `docs/vulkan-restructure.md`, gate 3).

use super::Device;
use super::refusal::IneligibleReason;
use super::refusal::note_texture_refusal;
use super::scene_convert_bind::own_surface_sample_refused;
use super::scene_convert_chain::convert_chain_levels;
use super::scene_convert_chain::linear_proof_holds;
use super::scene_convert_support::guest_decode_format;
use super::scene_draw_gate::linear_filter_supported;
use super::scene_draw_shape::surface_kind;
use super::scene_gates::PlanResult;
use super::scene_plan_scene::PlannedScene;
use super::scene_plan_shape::TargetSurface;
use super::scene_plan_shape::surface_pitch_px;
use super::scene_plan_shape::target_bytes;
use super::scene_plan_spares::ArenaFamily;
use super::scene_plan_surface::ConvertBind;
use super::scene_plan_texture::ColourSamplePlan;
use super::scene_plan_texture::PlannedGuestDecode;
use super::scene_plan_texture::PlannedPlanePatch;
use super::scene_plan_texture::PlannedTexture;
use super::scene_plan_texture::TextureDedup;
use super::scene_plan_texture::convert_dedup_hash;
use super::scene_target_encode::raw_payload_is_identity;
use super::scene_target_spelling::TARGET_SAMPLE_SLACK;
use super::scene_target_spelling::descriptor_bytes;
use super::scene_target_spelling::descriptor_is_wide;
use super::scene_target_spelling::descriptor_supported;
use super::scene_target_spelling::encode_supported;
use super::scene_target_spelling::guest_bytes_per_pixel;
use super::scene_target_spelling::selector;
use super::scene_texture_host::TexturePlanHost;
use super::scene_texture_shape::converted_format_usable;
use super::scene_texture_shape::texture_filter_linear;
use super::translate::ColourKind;
use super::translate::address_mode;
use crate::gxm::float_guest_chain_present;
use crate::gxm::mips_for_texture;
use ash::vk;
use vitars_platform::gpu::GxmTexture;
use vitars_platform::gpu::RttTarget;
use vitars_platform::gpu::TexelSeam;

/// The colour selector as the conversion shader spells
/// it: a value the surface's encode reads identically to
/// another normalises onto it, so the pipeline cache keys
/// the generated shader and not the spelling.
pub(crate) fn normalised_colour_selector(base: u32, sel: u32) -> u32 {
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
pub(crate) fn normalised_descriptor_selector(base_format: u32, sel: u32) -> u32 {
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
pub(crate) fn convert_spec(
    texture: &GxmTexture,
    surface: &TargetSurface,
) -> Option<crate::vulkan::scene_plan_surface::ColourConvertSpec> {
    convert_spec_inner(texture, surface, false)
}

/// [`convert_spec`] for a window of the reader's own
/// target: a rectangle judgement, so the byte-mapped
/// drift arm below never spells it.
pub(crate) fn convert_spec_window(
    texture: &GxmTexture,
    surface: &TargetSurface,
) -> Option<crate::vulkan::scene_plan_surface::ColourConvertSpec> {
    convert_spec_inner(texture, surface, true)
}

fn convert_spec_inner(
    texture: &GxmTexture,
    surface: &TargetSurface,
    window: bool,
) -> Option<crate::vulkan::scene_plan_surface::ColourConvertSpec> {
    let kind = surface_kind(surface);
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
    let pitch = surface_pitch_px(surface) as u128 * bpp;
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
    let stride_px = surface_pitch_px(surface) as u128;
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
    Some(crate::vulkan::scene_plan_surface::ColourConvertSpec {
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

#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_convert_texture(
    host: &mut impl TexturePlanHost,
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
        ConvertBind::Shader { spec, .. } if descriptor_is_wide(spec.descriptor_base) => {
            vk::Format::R16G16B16A16_SFLOAT
        }
        _ if texture.gamma => vk::Format::R8G8B8A8_SRGB,
        _ => vk::Format::R8G8B8A8_UNORM,
    };
    let target_bytes = target_bytes(target);
    // The image the conversion writes: mutable
    // UNORM under a shader conversion, whose gamma
    // view samples it as sRGB; the binding's own
    // format under a byte view, uploaded whole.
    let cube = cube_sampler;
    let (image_format, usage, flags) = match &convert {
        ConvertBind::Shader { spec, .. } if descriptor_is_wide(spec.descriptor_base) => (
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
            decode: Some(spec), ..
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
    let levels = convert_chain_levels(texture, image_format, host.convert_support()).unwrap_or(1);
    // Replication copies layer 0 over the other
    // five and generation blits each level down
    // from the one below: either takes transfers
    // both ways beside the conversion usage.
    let (usage, flags) = if cube || levels > 1 {
        (
            usage | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST,
            if cube {
                flags | vk::ImageCreateFlags::CUBE_COMPATIBLE
            } else {
                flags
            },
        )
    } else {
        (usage, flags)
    };
    let linear =
        texture_filter_linear(texture, levels) && linear_filter_supported(device, sample_format);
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
                    spec == wanted && source.image == wanted_source.image && *gamma == texture.gamma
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
        if !linear_proof_holds(device, &mut planned.textures[index], sample_format, linear) {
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
            convert: host.colour_convert(device, *spec)?,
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
                    pipeline: host.plane_patch(device, group.spec())?,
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
                        Some(spec) => host.guest_encode(device, spec).map(Some),
                        None => Ok(None),
                    })
                    .collect::<PlanResult<Vec<_>>>()?,
                // The pipeline was probed at
                // substitution, so this only
                // names it.
                decode: match decode {
                    Some(spec) => Some(PlannedGuestDecode {
                        spec: *spec,
                        pipeline: host.guest_decode(device, *spec)?,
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
