//! Dual-run texture shapes, written from zero for the
//! refounded renderer: the same descriptors through the
//! proven judgements and through `texture`, comparing
//! the shape and sampler spellings, the staged bytes and
//! copies, the CPU mip chain and the half conversion
//! exactly, and pixels on lavapipe where a shape
//! records. A difference here is a graphics difference,
//! never averaged away.

use ash::vk;
use vitars_platform::gpu::{GuestMips, GxmTexture, TexelSeam, Texels};

use super::*;
use crate::gxm::{
    build_mip_chain_into as proven_chain, guest_chain_selected as proven_guest_chain,
};
use crate::gxm::{guest_levels_rule, guest_mip_bytes as proven_guest_bytes};
use crate::vulkan::scene_draw_state_plan::effective_lod_min as proven_lod_min;
use crate::vulkan::scene_plan_texture::{
    anisotropy_cap as proven_aniso_cap, anisotropy_ceiling as proven_aniso_ceiling, sampler_key,
};
use crate::vulkan::scene_texture_shape::{
    mip_generation_supported, rg32_to_half_into as proven_half, rg32_upload_format,
    texture_filter_linear, texture_format_usable, texture_shape,
};
use crate::vulkan::shader::wgsl_to_spirv;
use crate::vulkan::translate::{
    address_mode as proven_address, sampler_filter, sampler_mipmap_mode,
};

/// The Vulkan format one refounded upload spelling
/// names, written from the format definitions so the
/// comparison against the proven spelling is two
/// readings agreeing.
fn vk_format(format: UploadFormat) -> vk::Format {
    match format {
        UploadFormat::Rgba8Unorm => vk::Format::R8G8B8A8_UNORM,
        UploadFormat::Rgba8Srgb => vk::Format::R8G8B8A8_SRGB,
        UploadFormat::Rgba16Float => vk::Format::R16G16B16A16_SFLOAT,
        UploadFormat::Rg32Float => vk::Format::R32G32_SFLOAT,
        UploadFormat::Rg16Float => vk::Format::R16G16_SFLOAT,
    }
}

fn vk_address(mode: AddressMode) -> vk::SamplerAddressMode {
    match mode {
        AddressMode::Repeat => vk::SamplerAddressMode::REPEAT,
        AddressMode::MirroredRepeat => vk::SamplerAddressMode::MIRRORED_REPEAT,
        AddressMode::ClampToEdge => vk::SamplerAddressMode::CLAMP_TO_EDGE,
        AddressMode::MirrorClampToEdge => vk::SamplerAddressMode::MIRROR_CLAMP_TO_EDGE,
        AddressMode::ClampToBorder => vk::SamplerAddressMode::CLAMP_TO_BORDER,
    }
}

fn descriptor() -> Descriptor {
    Descriptor {
        width: 64,
        height: 32,
        faces: 1,
        seam: TexelSeam::Rgba8,
        gamma: false,
        base_format: 0x0c,
        min_filter_linear: true,
        mag_filter_linear: false,
        addr_mode_u: 0,
        addr_mode_v: 2,
        lod_min: 0,
        levels: 1,
        mip_filter: 1,
        row_bytes: 256,
        raw_linear: None,
        guest_bytes_unwritten: false,
        guest_mips: None,
    }
}

fn limits() -> TextureLimits {
    TextureLimits {
        max_dimension_2d: 4096,
        max_dimension_cube: 2048,
        max_array_layers: 256,
    }
}

fn vk_limits() -> vk::PhysicalDeviceLimits {
    vk::PhysicalDeviceLimits {
        max_image_dimension2_d: 4096,
        max_image_dimension_cube: 2048,
        max_image_array_layers: 256,
        ..Default::default()
    }
}

/// The proven descriptor for the same shape, composed
/// as the capture composes it.
fn proven_texture(desc: &Descriptor) -> GxmTexture {
    GxmTexture {
        key: 1,
        data_addr: 0x8000,
        width: desc.width,
        height: desc.height,
        faces: desc.faces,
        rgba: Texels::ready(vec![0; desc.width as usize * desc.height as usize * 4]),
        texel: desc.seam,
        base_format: desc.base_format,
        swizzle: 0,
        guest_bytes_unwritten: desc.guest_bytes_unwritten,
        row_bytes: desc.width * 4,
        min_filter_linear: desc.min_filter_linear,
        mag_filter_linear: desc.mag_filter_linear,
        addr_mode_u: desc.addr_mode_u,
        addr_mode_v: desc.addr_mode_v,
        lod_min: desc.lod_min,
        gamma: desc.gamma,
        levels: desc.levels,
        mip_filter: desc.mip_filter,
        compressed: None,
        raw: None,
        planar_yuv: None,
        guest_mips: desc.guest_mips.map(|(levels, bytes)| GuestMips {
            levels,
            bytes,
            texels: Texels::ready(vec![0; bytes]),
        }),
    }
}

#[test]
fn descriptor_shapes_match_the_proven_shape_exactly() {
    // The proven predicates read the diagnostic knobs
    // from the environment once; the shipped spelling
    // stands them on, and this comparison is against
    // that spelling.
    assert!(guest_levels_rule(), "guest-levels knob off in this run");
    let mut shapes = Vec::new();
    for seam in [
        TexelSeam::Rgba8,
        TexelSeam::Rgba16Float,
        TexelSeam::Rg32Float,
    ] {
        for gamma in [false, true] {
            for levels in [0, 1, 2, 4, 99] {
                let mut desc = descriptor();
                desc.seam = seam;
                desc.gamma = gamma;
                desc.levels = levels;
                shapes.push(desc);
            }
        }
    }
    // Cube faces, a replicated flat face, face 0 on a 2D
    // sampler, a video frame, extents at and past the
    // limits, and face counts no sampler names.
    let mut cube = descriptor();
    cube.width = 64;
    cube.height = 64;
    cube.faces = 6;
    cube.levels = 4;
    shapes.push(cube);
    let mut video = descriptor();
    video.base_format = 0x90;
    video.levels = 4;
    shapes.push(video);
    for (width, height, faces) in [
        (0, 32, 1),
        (64, 0, 1),
        (4096, 32, 1),
        (4097, 32, 1),
        (64, 64, 3),
        (64, 64, 0),
        (2049, 2049, 6),
        (64, 32, 6),
    ] {
        let mut desc = descriptor();
        desc.width = width;
        desc.height = height;
        desc.faces = faces;
        shapes.push(desc);
    }
    for desc in &shapes {
        for cube_sampler in [false, true] {
            let mine = judge_descriptor(
                desc,
                cube_sampler,
                limits(),
                Claims::default(),
                MipKnobs::default(),
            );
            let theirs = texture_shape(&proven_texture(desc), cube_sampler, &vk_limits());
            match (mine, theirs) {
                (Ok(shape), Some(proven)) => {
                    assert_eq!(vk_format(shape.format), proven.format, "{desc:?} format");
                    assert_eq!(shape.layers, proven.layers, "{desc:?} layers");
                    assert_eq!(shape.faces, proven.faces, "{desc:?} faces");
                    assert_eq!(shape.cube, proven.cube, "{desc:?} cube");
                    assert_eq!(shape.levels, proven.levels, "{desc:?} levels");
                    assert_eq!(
                        shape.bytes_per_texel, proven.bytes_per_texel,
                        "{desc:?} texel bytes"
                    );
                    assert_eq!(
                        shape.expected_bytes, proven.expected_bytes,
                        "{desc:?} expected bytes"
                    );
                    assert_eq!(shape.half_convert, proven.half_convert, "{desc:?} half");
                }
                (Err(refusal), None) => {
                    assert_eq!(refusal.reason, IneligibleReason::Texture, "{desc:?}");
                }
                (mine, theirs) => panic!(
                    "{desc:?} cube_sampler {cube_sampler}: mine {mine:?}, proven shape {}",
                    theirs.is_some()
                ),
            }
        }
    }
    // Address modes: every guest mode spells, past them
    // the descriptor refuses as SamplerState, as the
    // proven table answers.
    for mode in 0..12u32 {
        assert_eq!(
            address_mode(mode).map(vk_address),
            proven_address(mode),
            "address mode {mode}"
        );
        let mut desc = descriptor();
        desc.addr_mode_u = mode;
        let judged = judge_descriptor(
            &desc,
            false,
            limits(),
            Claims::default(),
            MipKnobs::default(),
        );
        assert_eq!(
            judged.is_ok(),
            proven_address(mode).is_some(),
            "mode {mode}"
        );
        if let Err(refusal) = judged {
            assert_eq!(refusal.reason, IneligibleReason::SamplerState);
        }
    }
}

#[test]
fn sampler_spelling_matches_the_proven_key_exactly() {
    for min in [false, true] {
        for mag in [false, true] {
            for mip in [0, 1] {
                for supported in [false, true] {
                    for levels in [1, 4] {
                        let mut desc = descriptor();
                        desc.min_filter_linear = min;
                        desc.mag_filter_linear = mag;
                        desc.mip_filter = mip;
                        desc.addr_mode_u = 5;
                        desc.addr_mode_v = 3;
                        desc.lod_min = 9;
                        let mine = judge_sampler(&desc, levels, supported, 8, true);
                        let theirs = sampler_key(
                            min,
                            mag,
                            mip,
                            supported,
                            8,
                            5,
                            3,
                            proven_lod_min(9, levels),
                            levels,
                        );
                        assert_eq!(mine.min_linear, theirs.min_linear);
                        assert_eq!(mine.mag_linear, theirs.mag_linear);
                        assert_eq!(mine.mip_linear, theirs.mip_linear);
                        assert_eq!(mine.lod_min, theirs.lod_min);
                        assert_eq!(mine.max_lod_bits, theirs.max_lod_bits);
                        assert_eq!(mine.anisotropy, theirs.anisotropy);
                        assert_eq!(
                            vk_address(mine.addr_u),
                            proven_address(theirs.addr_u).expect("spelled")
                        );
                        assert_eq!(
                            vk_address(mine.addr_v),
                            proven_address(theirs.addr_v).expect("spelled")
                        );
                        // The create-info spellings of the
                        // filter legs agree with the proven
                        // translation table.
                        assert_eq!(
                            sampler_filter(mine.min_linear),
                            if mine.min_linear {
                                vk::Filter::LINEAR
                            } else {
                                vk::Filter::NEAREST
                            }
                        );
                        assert_eq!(
                            sampler_mipmap_mode(mine.mip_linear),
                            if mine.mip_linear {
                                vk::SamplerMipmapMode::LINEAR
                            } else {
                                vk::SamplerMipmapMode::NEAREST
                            }
                        );
                    }
                }
            }
        }
    }
    for supported in [false, true] {
        for limit in [0.0f32, 0.5, 1.0, 7.5, 16.0] {
            assert_eq!(
                anisotropy_ceiling(supported, limit),
                proven_aniso_ceiling(supported, limit)
            );
            for settings in [0, 1, 4, 16, 99] {
                assert_eq!(
                    anisotropy_cap(settings, limit),
                    proven_aniso_cap(settings, limit)
                );
            }
        }
    }
    for lod_min in [0, 1, 15, 16, 99] {
        for levels in [0, 1, 4, 16] {
            assert_eq!(
                effective_lod_min(lod_min, levels),
                proven_lod_min(lod_min, levels)
            );
        }
    }
    // The linear ask at each level count.
    for levels in [1, 2, 4] {
        let desc = descriptor();
        assert_eq!(
            filter_linear(&desc, levels),
            texture_filter_linear(&proven_texture(&desc), levels)
        );
    }
}

#[test]
fn format_and_mip_verdicts_match_the_proven_gates() {
    let feature_sets = [
        vk::FormatFeatureFlags::empty(),
        vk::FormatFeatureFlags::SAMPLED_IMAGE,
        vk::FormatFeatureFlags::SAMPLED_IMAGE | vk::FormatFeatureFlags::TRANSFER_DST,
        vk::FormatFeatureFlags::SAMPLED_IMAGE
            | vk::FormatFeatureFlags::TRANSFER_DST
            | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR,
        vk::FormatFeatureFlags::SAMPLED_IMAGE
            | vk::FormatFeatureFlags::TRANSFER_SRC
            | vk::FormatFeatureFlags::TRANSFER_DST
            | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR
            | vk::FormatFeatureFlags::BLIT_SRC
            | vk::FormatFeatureFlags::BLIT_DST,
        vk::FormatFeatureFlags::BLIT_SRC | vk::FormatFeatureFlags::BLIT_DST,
    ];
    let plain = |flags: vk::FormatFeatureFlags| FormatFeatures {
        sampled: flags.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE),
        colour_attachment: flags.contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT),
        transfer_src: flags.contains(vk::FormatFeatureFlags::TRANSFER_SRC),
        transfer_dst: flags.contains(vk::FormatFeatureFlags::TRANSFER_DST),
        filter_linear: flags.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR),
        blit_src: flags.contains(vk::FormatFeatureFlags::BLIT_SRC),
        blit_dst: flags.contains(vk::FormatFeatureFlags::BLIT_DST),
    };
    for flags in feature_sets {
        for linear in [false, true] {
            assert_eq!(
                plain(flags).usable(linear),
                texture_format_usable(flags, linear),
                "{flags:?} linear {linear}"
            );
        }
        assert_eq!(
            plain(flags).generates_mips(),
            mip_generation_supported(flags),
            "{flags:?} generation"
        );
    }
    // Generation stands stricter than the proven gate
    // where the chain's image transfers back out: a
    // format blitting and filtering whole but short
    // transfer-source generates nothing here, the
    // chain downgrading or building on the CPU
    // instead of creating the image short a use.
    let blit_only = vk::FormatFeatureFlags::SAMPLED_IMAGE
        | vk::FormatFeatureFlags::TRANSFER_DST
        | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR
        | vk::FormatFeatureFlags::BLIT_SRC
        | vk::FormatFeatureFlags::BLIT_DST;
    assert!(mip_generation_supported(blit_only));
    assert!(!plain(blit_only).generates_mips());
    // The owned image's uses whole, spelling by
    // spelling: a conversion destination attaches
    // where it samples and transfers only beside a
    // chain, a patch or generated chain transfers
    // back out, a plain upload only receives.
    assert_eq!(
        owned_image_use(true, 1, false, false),
        ImageUse {
            sampled: true,
            colour_attachment: true,
            transfer_src: false,
            transfer_dst: false,
        }
    );
    assert_eq!(
        owned_image_use(true, 4, false, true),
        ImageUse {
            sampled: true,
            colour_attachment: true,
            transfer_src: true,
            transfer_dst: true,
        }
    );
    assert_eq!(
        owned_image_use(false, 1, true, false),
        ImageUse {
            sampled: true,
            colour_attachment: false,
            transfer_src: true,
            transfer_dst: true,
        }
    );
    assert_eq!(
        owned_image_use(false, 4, false, false),
        ImageUse {
            sampled: true,
            colour_attachment: false,
            transfer_src: false,
            transfer_dst: true,
        }
    );
    // The format gate judges exactly those uses: a
    // conversion destination short colour attachment
    // refuses however usable its upload spelling
    // stands, and one short transfer-destination
    // stands whole at one level where no transfer
    // touches it.
    let upload_only = plain(
        vk::FormatFeatureFlags::SAMPLED_IMAGE | vk::FormatFeatureFlags::TRANSFER_DST,
    );
    assert!(upload_only.usable(false));
    assert!(
        judge_format(false, upload_only, owned_image_use(true, 1, false, false), true)
            .is_err()
    );
    let attaching = FormatFeatures {
        sampled: true,
        colour_attachment: true,
        ..FormatFeatures::default()
    };
    assert!(
        judge_format(false, attaching, owned_image_use(true, 1, false, false), true)
            .is_ok()
    );
    assert!(
        judge_format(false, attaching, owned_image_use(true, 4, false, true), true)
            .is_err()
    );
    // The RG32F respelling at every feature answer.
    for ask in [false, true] {
        for exact in feature_sets {
            for half in feature_sets {
                let features = |format: UploadFormat| match format {
                    UploadFormat::Rg32Float => plain(exact),
                    _ => plain(half),
                };
                let (format, convert) = rg32_spelling(ask, features);
                let (proven_format, proven_convert) =
                    rg32_upload_format(ask, |format| match format {
                        vk::Format::R32G32_SFLOAT => exact,
                        _ => half,
                    });
                assert_eq!(vk_format(format), proven_format, "ask {ask}");
                assert_eq!(convert, proven_convert, "ask {ask}");
            }
        }
    }
    // The guest chain selection and its byte price.
    for levels in [1, 2, 4] {
        for held in [
            None,
            Some((levels, 0)),
            Some((levels, 1234)),
            Some((9, 1234)),
        ] {
            assert_eq!(
                guest_chain_selected(MipKnobs::default(), levels, held, 1234),
                proven_guest_chain(true, levels, held, 1234),
                "levels {levels} held {held:?}"
            );
        }
        assert_eq!(
            guest_mip_bytes(64, 32, levels, 4, 6),
            proven_guest_bytes(64, 32, levels, 4, 6)
        );
    }
}

#[test]
fn mip_chain_and_half_bytes_match_the_proven_build_exactly() {
    for (width, height, faces, cap) in [
        (64, 64, 1, u32::MAX),
        (63, 31, 1, u32::MAX),
        (17, 9, 1, 3),
        (16, 16, 6, 4),
        (1, 1, 1, u32::MAX),
        (3, 1, 1, u32::MAX),
        (128, 2, 1, 2),
    ] {
        let level0: Vec<u8> = (0..width as usize * height as usize * faces as usize * 4)
            .map(|i| (i.wrapping_mul(37) ^ (i >> 3)) as u8)
            .collect();
        for srgb in [false, true] {
            let mut theirs = Vec::new();
            let proven_levels = proven_chain(&mut theirs, width, height, faces, &level0, srgb, cap);
            let mut mine = vec![0xffu8; theirs.len()];
            let levels = build_mip_chain_into(&mut mine, width, height, faces, &level0, srgb, cap);
            assert_eq!(levels, proven_levels, "{width}x{height} srgb {srgb}");
            assert_eq!(
                mine, theirs,
                "{width}x{height}x{faces} srgb {srgb} chain bytes"
            );
        }
    }
    // Half conversion, awkward lanes included.
    let lanes: Vec<u8> = [0.0f32, 1.0, -2.5, 65504.0, 1e30, f32::NAN, 0.1, -0.0]
        .iter()
        .flat_map(|lane| lane.to_le_bytes())
        .collect();
    let mut mine = vec![0xffu8; lanes.len() / 2];
    rg32_to_half_into(&mut mine, &lanes);
    let mut theirs = vec![0xffu8; lanes.len() / 2];
    proven_half(&mut theirs, &lanes);
    assert_eq!(mine, theirs, "half bytes");
}

/// One upload shape through the plan and the staging
/// writer, answering the plan and the staged bytes the
/// copies name.
fn stage_shape(
    desc: &Descriptor,
    shape: &Shape,
    verdict: MipVerdict,
    level0: &[u8],
    guest_mips: Option<&[u8]>,
) -> (UploadPlan, Vec<u8>) {
    let mut ring = StagingRing::default();
    let plan = plan_upload(
        &mut ring,
        desc,
        shape,
        verdict,
        guest_mips.map(|mips| mips.len()),
    )
    .expect("upload plan");
    let mut staging = vec![0xa5u8; ring.head() as usize];
    stage_into(&mut staging, level0, guest_mips, desc, shape, &plan);
    (plan, staging)
}

#[test]
fn upload_copies_and_staged_bytes_match_each_branch() {
    let knobs = MipKnobs::default();
    // Level 0 alone, flat: one piece, one copy, the
    // decode whole in staging.
    let desc = descriptor();
    let shape = judge_descriptor(&desc, false, limits(), Claims::default(), knobs).expect("shape");
    let level0: Vec<u8> = (0..shape.expected_bytes).map(|i| i as u8).collect();
    let (plan, staging) = stage_shape(&desc, &shape, MipVerdict::default(), &level0, None);
    assert_eq!(plan.copies.len(), 1);
    assert_eq!(plan.copies[0].offset, 0);
    assert_eq!(staging, level0);
    assert_eq!(plan.chain_bytes, shape.expected_bytes);

    // A declared chain nobody authored and no blit: the
    // CPU chain in one piece, bytes the proven builder's.
    let mut desc = descriptor();
    desc.levels = 4;
    let shape = judge_descriptor(&desc, false, limits(), Claims::default(), knobs).expect("shape");
    assert_eq!(shape.levels, 4);
    let level0: Vec<u8> = (0..shape.expected_bytes)
        .map(|i| (i.wrapping_mul(29)) as u8)
        .collect();
    let (plan, staging) = stage_shape(&desc, &shape, MipVerdict::default(), &level0, None);
    let mut theirs = Vec::new();
    proven_chain(
        &mut theirs,
        desc.width,
        desc.height,
        1,
        &level0,
        desc.gamma,
        shape.levels,
    );
    assert_eq!(staging, theirs, "cpu chain staging");
    assert_eq!(plan.chain_bytes, theirs.len());
    assert_eq!(plan.copies.len(), 4);
    let mut cursor = 0u64;
    for (level, copy) in plan.copies.iter().enumerate() {
        assert_eq!(copy.offset, cursor, "level {level} offset");
        assert_eq!(copy.level, level as u32);
        cursor += u64::from(copy.width) * u64::from(copy.height) * 4;
    }

    // Generation on the GPU: staging carries level 0
    // alone, the chain accounting still names the whole.
    let verdict = MipVerdict {
        guest_chain: false,
        generate: true,
    };
    let (plan, staging) = stage_shape(&desc, &shape, verdict, &level0, None);
    assert_eq!(plan.copies.len(), 1);
    assert_eq!(staging, level0);
    assert_eq!(plan.chain_bytes, theirs.len());

    // The guest's own chain: level for level per face,
    // the decode then the guest levels, each piece at
    // the texel alignment.
    let guest_bytes = guest_mip_bytes(desc.width, desc.height, shape.levels, 4, 1);

    desc.guest_mips = Some((shape.levels, guest_bytes));
    let guest: Vec<u8> = (0..guest_bytes)
        .map(|i| (i.wrapping_mul(13)) as u8)
        .collect();
    let verdict = MipVerdict {
        guest_chain: true,
        generate: false,
    };
    let (plan, staging) = stage_shape(&desc, &shape, verdict, &level0, Some(&guest));
    assert_eq!(plan.copies.len(), 4);
    let mut expected = level0.clone();
    expected.extend_from_slice(&guest);
    assert_eq!(staging, expected, "guest chain staging");
    // A short guest chain refuses whole, ring unmoved.
    let mut ring = StagingRing::default();
    let refused = plan_upload(&mut ring, &desc, &shape, verdict, Some(guest_bytes - 4));
    assert_eq!(
        refused.expect_err("short chain").reason,
        IneligibleReason::Texture
    );
    assert_eq!(ring.head(), 0);

    // A flat face replicated over a cube sampler stages
    // once; six layers copy from the one staging.
    let mut desc = descriptor();
    desc.height = desc.width;
    let shape = judge_descriptor(&desc, true, limits(), Claims::default(), knobs).expect("shape");
    let level0: Vec<u8> = (0..shape.expected_bytes).map(|i| i as u8).collect();
    let (plan, staging) = stage_shape(&desc, &shape, MipVerdict::default(), &level0, None);
    assert_eq!(plan.pieces.len(), 1);
    assert_eq!(plan.copies.len(), 6);
    assert!(plan.copies.iter().all(|copy| copy.offset == 0));
    assert_eq!(staging, level0);

    // Six cube faces with a CPU chain: layer-major, each
    // face's chain whole before the next.
    let mut desc = descriptor();
    desc.width = 32;
    desc.height = 32;
    desc.faces = 6;
    desc.levels = 3;
    let shape = judge_descriptor(&desc, true, limits(), Claims::default(), knobs).expect("shape");
    let level0: Vec<u8> = (0..shape.expected_bytes)
        .map(|i| (i.wrapping_mul(7)) as u8)
        .collect();
    let (plan, staging) = stage_shape(&desc, &shape, MipVerdict::default(), &level0, None);
    let mut theirs = Vec::new();
    proven_chain(&mut theirs, 32, 32, 6, &level0, false, 3);
    assert_eq!(staging, theirs, "cube chain staging");
    assert_eq!(plan.copies.len(), 18);
    assert_eq!(plan.copies[3].layer, 1);
    assert_eq!(plan.copies[3].offset, plan.chain_bytes as u64);

    // The half respelling: staging carries half lanes,
    // the proven conversion's bytes, level 0 and guest
    // chain alike.
    let mut desc = descriptor();
    desc.seam = TexelSeam::Rg32Float;
    desc.levels = 2;
    let mut shape =
        judge_descriptor(&desc, false, limits(), Claims::default(), knobs).expect("shape");
    shape.format = UploadFormat::Rg16Float;
    shape.half_convert = true;
    let level0: Vec<u8> = (0..shape.expected_bytes)
        .map(|i| (i.wrapping_mul(11)) as u8)
        .collect();
    // Generation carries the chain; staging is level 0.
    let verdict = MipVerdict {
        guest_chain: false,
        generate: true,
    };
    let (plan, staging) = stage_shape(&desc, &shape, verdict, &level0, None);
    let mut theirs = vec![0u8; level0.len() / 2];
    proven_half(&mut theirs, &level0);
    assert_eq!(staging, theirs, "half level 0 staging");
    assert_eq!(plan.chain_bytes, (64 * 32 + 32 * 16) * 4);
    let guest_bytes = guest_mip_bytes(64, 32, 2, 8, 1);
    desc.guest_mips = Some((2, guest_bytes));
    let guest: Vec<u8> = (0..guest_bytes)
        .map(|i| (i.wrapping_mul(5)) as u8)
        .collect();
    let verdict = MipVerdict {
        guest_chain: true,
        generate: false,
    };
    let (plan, staging) = stage_shape(&desc, &shape, verdict, &level0, Some(&guest));
    let mut expected = theirs.clone();
    let mut guest_half = vec![0u8; guest.len() / 2];
    proven_half(&mut guest_half, &guest);
    expected.extend_from_slice(&guest_half);
    assert_eq!(staging, expected, "half guest chain staging");
    assert_eq!(plan.copies[1].offset, theirs.len() as u64);

    // Past the ring's cap the upload refuses by name.
    let mut ring = StagingRing::new(1024);
    let desc = descriptor();
    let shape = judge_descriptor(&desc, false, limits(), Claims::default(), knobs).expect("shape");
    assert_eq!(
        plan_upload(&mut ring, &desc, &shape, MipVerdict::default(), None)
            .expect_err("past the cap")
            .reason,
        IneligibleReason::ResourceLimit
    );
}

#[test]
fn mip_judgement_downgrades_a_float_chain_nobody_carries() {
    let knobs = MipKnobs::default();
    let all = FormatFeatures {
        sampled: true,
        colour_attachment: true,
        transfer_src: true,
        transfer_dst: true,
        filter_linear: true,
        blit_src: true,
        blit_dst: true,
    };
    let none = FormatFeatures::default();
    // A float chain the device blits stands, generating.
    let mut desc = descriptor();
    desc.seam = TexelSeam::Rgba16Float;
    desc.levels = 4;
    let mut shape =
        judge_descriptor(&desc, false, limits(), Claims::default(), knobs).expect("shape");
    let verdict = judge_mips(&desc, &mut shape, knobs, |_| all, |_, _| true);
    assert_eq!(shape.levels, 4);
    assert!(verdict.generate && !verdict.guest_chain);
    // No blit and no guest chain: one level, no refusal.
    let mut shape =
        judge_descriptor(&desc, false, limits(), Claims::default(), knobs).expect("shape");
    let verdict = judge_mips(&desc, &mut shape, knobs, |_| none, |_, _| true);
    assert_eq!(shape.levels, 1);
    assert!(!verdict.generate);
    // The byte seam keeps its CPU chain where the blit
    // is missing.
    let mut desc = descriptor();
    desc.levels = 4;
    let mut shape =
        judge_descriptor(&desc, false, limits(), Claims::default(), knobs).expect("shape");
    let verdict = judge_mips(&desc, &mut shape, knobs, |_| none, |_, _| true);
    assert_eq!(shape.levels, 4);
    assert!(verdict.cpu_chain(shape.levels));
    // RG32F: a mip-linear ask respells to half where the
    // exact lanes cannot filter, and the downgrade to
    // one level hands the exact lanes back where nothing
    // else asks linear.
    let mut desc = descriptor();
    desc.seam = TexelSeam::Rg32Float;
    desc.min_filter_linear = false;
    desc.mag_filter_linear = false;
    desc.levels = 4;
    let features = |format: UploadFormat| match format {
        UploadFormat::Rg16Float => FormatFeatures {
            sampled: true,
            colour_attachment: false,
            transfer_src: false,
            transfer_dst: true,
            filter_linear: true,
            blit_src: false,
            blit_dst: false,
        },
        _ => FormatFeatures {
            sampled: true,
            transfer_dst: true,
            ..FormatFeatures::default()
        },
    };
    let mut shape =
        judge_descriptor(&desc, false, limits(), Claims::default(), knobs).expect("shape");
    let verdict = judge_mips(&desc, &mut shape, knobs, features, |_, _| true);
    assert_eq!(shape.levels, 1, "no blit, no guest chain");
    assert!(!verdict.generate);
    assert_eq!(shape.format, UploadFormat::Rg32Float);
    assert!(!shape.half_convert);
}

/// One pixel shape: the descriptor, its texels, and the
/// UV rectangle the quad samples through.
struct PixelShape {
    name: &'static str,
    desc: Descriptor,
    level0: Vec<u8>,
    guest_mips: Option<Vec<u8>>,
    uv: [f32; 4],
    lod_bias: f32,
}

const SOURCE: &str = "struct VsOut { @builtin(position) position: vec4<f32>, \
     @location(0) uv: vec2<f32> }\n\
     @vertex fn vs_main(@location(0) position: vec2<f32>, \
     @location(1) uv: vec2<f32>) -> VsOut {\n\
     \x20 var out: VsOut;\n\
     \x20 out.position = vec4<f32>(position, 0.5, 1.0);\n\
     \x20 out.uv = uv;\n\
     \x20 return out;\n}\n\
     @group(0) @binding(0) var tex: texture_2d<f32>;\n\
     @group(0) @binding(1) var samp: sampler;\n\
     @fragment fn fs_main(@location(0) uv: vec2<f32>) \
     -> @location(0) vec4<f32> { return textureSampleBias(tex, samp, uv, LOD_BIAS); }";

fn checker(width: u32, height: u32) -> Vec<u8> {
    let mut texels = Vec::with_capacity(width as usize * height as usize * 4);
    for y in 0..height {
        for x in 0..width {
            let bright = (x / 4 + y / 4) % 2 == 0;
            texels.extend_from_slice(if bright {
                &[240, 180, 60, 255]
            } else {
                &[30, 60, 200, 255]
            });
        }
    }
    texels
}

#[test]
fn texture_pixel_shapes_match_the_proven_picture_on_a_device() {
    let mut shapes = Vec::new();
    // Repeat past the edge, nearest.
    let mut desc = descriptor();
    desc.width = 32;
    desc.height = 32;
    desc.min_filter_linear = false;
    desc.mag_filter_linear = false;
    shapes.push(PixelShape {
        name: "repeat nearest",
        desc,
        level0: checker(32, 32),
        guest_mips: None,
        uv: [-0.5, -0.5, 1.5, 1.5],
        lod_bias: 0.0,
    });
    // Gamma: the sRGB spelling decodes before filtering.

    desc.gamma = true;
    desc.min_filter_linear = true;
    desc.mag_filter_linear = true;
    desc.addr_mode_u = 2;
    desc.addr_mode_v = 2;
    shapes.push(PixelShape {
        name: "gamma linear",
        desc,
        level0: checker(32, 32),
        guest_mips: None,
        uv: [0.0, 0.0, 1.0, 1.0],
        lod_bias: 0.0,
    });
    // The same texels without gamma, for the pinned
    // difference below.

    desc.gamma = false;
    shapes.push(PixelShape {
        name: "plain linear",
        desc,
        level0: checker(32, 32),
        guest_mips: None,
        uv: [0.0, 0.0, 1.0, 1.0],
        lod_bias: 0.0,
    });
    // Full-border clamp: outside reads transparent
    // black, not the smeared edge.
    let mut desc = descriptor();
    desc.width = 32;
    desc.height = 32;
    desc.addr_mode_u = 5;
    desc.addr_mode_v = 5;
    shapes.push(PixelShape {
        name: "border clamp",
        desc,
        level0: checker(32, 32),
        guest_mips: None,
        uv: [-0.5, -0.5, 1.5, 1.5],
        lod_bias: 0.0,
    });
    // A declared chain built on the CPU, sampled two
    // levels down by bias.
    let mut desc = descriptor();
    desc.width = 64;
    desc.height = 64;
    desc.levels = 4;
    desc.addr_mode_u = 2;
    desc.addr_mode_v = 2;
    shapes.push(PixelShape {
        name: "cpu chain biased",
        desc,
        level0: checker(64, 64),
        guest_mips: None,
        uv: [0.0, 0.0, 1.0, 1.0],
        lod_bias: 2.0,
    });
    // The guest's own chain: level 1 a flat colour the
    // generated chain would never spell, sampled there.
    let guest_bytes = guest_mip_bytes(64, 64, 2, 4, 1);

    desc.levels = 2;
    desc.guest_mips = Some((2, guest_bytes));
    shapes.push(PixelShape {
        name: "guest chain biased",
        desc,
        level0: checker(64, 64),
        guest_mips: Some([20, 220, 90, 255].repeat(guest_bytes / 4)),
        uv: [0.0, 0.0, 1.0, 1.0],
        lod_bias: 1.0,
    });

    let mut pictures = Vec::new();
    for shape in &shapes {
        let judged = judge_descriptor(
            &shape.desc,
            false,
            limits(),
            Claims::default(),
            MipKnobs::default(),
        )
        .expect("shape");
        let mut judged = judged;
        let features = FormatFeatures {
            sampled: true,
            colour_attachment: false,
            transfer_src: false,
            transfer_dst: true,
            filter_linear: true,
            blit_src: false,
            blit_dst: false,
        };
        let verdict = judge_mips(
            &shape.desc,
            &mut judged,
            MipKnobs::default(),
            |_| features,
            |_, _| true,
        );
        let sampler = judge_sampler(&shape.desc, judged.levels, true, 1, true);
        let mut ring = StagingRing::default();
        let plan = plan_upload(
            &mut ring,
            &shape.desc,
            &judged,
            verdict,
            shape.guest_mips.as_ref().map(|mips| mips.len()),
        )
        .expect("upload plan");
        let mut staging = vec![0u8; ring.head() as usize];
        stage_into(
            &mut staging,
            &shape.level0,
            shape.guest_mips.as_deref(),
            &shape.desc,
            &judged,
            &plan,
        );
        // The proven spelling of the same shape: its
        // shape format and its sampler key, staged by
        // the same copies, so the picture compares the
        // spellings and nothing else.
        let proven =
            texture_shape(&proven_texture(&shape.desc), false, &vk_limits()).expect("proven shape");
        assert_eq!(
            vk_format(judged.format),
            proven.format,
            "{} format",
            shape.name
        );
        assert_eq!(judged.levels, proven.levels, "{} levels", shape.name);
        let key = sampler_key(
            shape.desc.min_filter_linear,
            shape.desc.mag_filter_linear,
            shape.desc.mip_filter,
            true,
            1,
            shape.desc.addr_mode_u,
            shape.desc.addr_mode_v,
            proven_lod_min(shape.desc.lod_min, judged.levels),
            judged.levels,
        );
        let source = SOURCE.replace("LOD_BIAS", &format!("{:.1}", shape.lod_bias));
        let words = wgsl_to_spirv(&source).expect("module words");
        let Some(mine) = render(&words, &judged, &plan, &staging, sampler, shape.uv) else {
            return; // no device and none required: words above still ran
        };
        let proven_sampler = SamplerState {
            min_linear: key.min_linear,
            mag_linear: key.mag_linear,
            mip_linear: key.mip_linear,
            addr_u: address_mode(key.addr_u).expect("spelled"),
            addr_v: address_mode(key.addr_v).expect("spelled"),
            lod_min: key.lod_min,
            max_lod_bits: key.max_lod_bits,
            anisotropy: key.anisotropy,
        };
        let theirs = render(&words, &judged, &plan, &staging, proven_sampler, shape.uv)
            .expect("device stood for the first picture");
        assert_eq!(mine, theirs, "{} picture differs", shape.name);
        assert!(
            mine.chunks(4).any(|px| px != [0, 0, 0, 255]),
            "{} drew nothing",
            shape.name
        );
        pictures.push((shape.name, mine));
    }
    // Gamma is not a no-op: the sRGB spelling's picture
    // differs from the plain one's, pinned.
    let gamma = &pictures
        .iter()
        .find(|(name, _)| *name == "gamma linear")
        .expect("gamma picture")
        .1;
    let plain = &pictures
        .iter()
        .find(|(name, _)| *name == "plain linear")
        .expect("plain picture")
        .1;
    assert_ne!(gamma, plain, "gamma spelling drew the plain picture");
    // The border shape's corners read the border, not
    // the edge texel.
    let border = &pictures
        .iter()
        .find(|(name, _)| *name == "border clamp")
        .expect("border picture")
        .1;
    assert_eq!(&border[0..4], &[0, 0, 0, 0], "border corner");
}

/// Record one shape's upload and sampler on a real
/// device and read the 16x16 picture back exact. `None`
/// only where no Vulkan device exists and none is
/// required.
fn render(
    words: &[u32],
    shape: &Shape,
    plan: &UploadPlan,
    staging: &[u8],
    sampler: SamplerState,
    uv: [f32; 4],
) -> Option<Vec<u8>> {
    let (width, height) = (16u32, 16u32);
    let required = std::env::var("VITARS_REQUIRE_VULKAN").is_ok_and(|value| {
        !matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "no" | "off"
        )
    });
    let entry = match unsafe { ash::Entry::load() } {
        Ok(entry) => entry,
        Err(why) => {
            assert!(!required, "Vulkan required but loader failed: {why}");
            return None;
        }
    };
    let instance = unsafe {
        entry.create_instance(
            &vk::InstanceCreateInfo::default()
                .application_info(&vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_0)),
            None,
        )
    }
    .expect("instance");
    let found = unsafe { instance.enumerate_physical_devices() }
        .expect("devices")
        .into_iter()
        .find_map(|physical| {
            let families =
                unsafe { instance.get_physical_device_queue_family_properties(physical) };
            families
                .iter()
                .position(|f| f.queue_flags.contains(vk::QueueFlags::GRAPHICS))
                .map(|family| (physical, family as u32))
        });
    let (physical, family) = match found {
        Some(found) => found,
        None => {
            assert!(!required, "Vulkan required but no graphics device");
            unsafe { instance.destroy_instance(None) };
            return None;
        }
    };
    let priorities = [1.0f32];
    let device = unsafe {
        instance.create_device(
            physical,
            &vk::DeviceCreateInfo::default().queue_create_infos(&[
                vk::DeviceQueueCreateInfo::default()
                    .queue_family_index(family)
                    .queue_priorities(&priorities),
            ]),
            None,
        )
    }
    .expect("device");
    let queue = unsafe { device.get_device_queue(family, 0) };
    let memory = unsafe { instance.get_physical_device_memory_properties(physical) };
    let memory_type = |bits: u32, wanted: vk::MemoryPropertyFlags| {
        (0..memory.memory_type_count)
            .find(|i| {
                bits & (1 << i) != 0
                    && memory.memory_types[*i as usize]
                        .property_flags
                        .contains(wanted)
            })
            .expect("memory type")
    };
    let allocate = |requirements: vk::MemoryRequirements, wanted: vk::MemoryPropertyFlags| {
        unsafe {
            device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(requirements.size)
                    .memory_type_index(memory_type(requirements.memory_type_bits, wanted)),
                None,
            )
        }
        .expect("memory")
    };
    let host_buffer = |size: u64, usage: vk::BufferUsageFlags| {
        let buffer = unsafe {
            device.create_buffer(
                &vk::BufferCreateInfo::default().size(size).usage(usage),
                None,
            )
        }
        .expect("buffer");
        let memory = allocate(
            unsafe { device.get_buffer_memory_requirements(buffer) },
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        );
        unsafe { device.bind_buffer_memory(buffer, memory, 0) }.expect("bind buffer");
        (buffer, memory)
    };
    let write = |memory: vk::DeviceMemory, bytes: &[u8]| {
        let mapped = unsafe {
            device.map_memory(memory, 0, bytes.len() as u64, vk::MemoryMapFlags::empty())
        }
        .expect("map") as *mut u8;
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), mapped, bytes.len()) };
        unsafe { device.unmap_memory(memory) };
    };

    // The sampled image the plan uploads into.
    let tex_width = plan.copies[0].width;
    let tex_height = plan.copies[0].height;
    let image = unsafe {
        device.create_image(
            &vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(vk_format(shape.format))
                .extent(vk::Extent3D {
                    width: tex_width,
                    height: tex_height,
                    depth: 1,
                })
                .mip_levels(shape.levels)
                .array_layers(shape.layers)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST)
                .initial_layout(vk::ImageLayout::UNDEFINED),
            None,
        )
    }
    .expect("texture image");
    let image_memory = allocate(
        unsafe { device.get_image_memory_requirements(image) },
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    );
    unsafe { device.bind_image_memory(image, image_memory, 0) }.expect("bind texture");
    let tex_range = vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        base_mip_level: 0,
        level_count: shape.levels,
        base_array_layer: 0,
        layer_count: shape.layers,
    };
    let tex_view = unsafe {
        device.create_image_view(
            &vk::ImageViewCreateInfo::default()
                .image(image)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(vk_format(shape.format))
                .subresource_range(tex_range),
            None,
        )
    }
    .expect("texture view");
    let sampler_handle = unsafe {
        device.create_sampler(
            &vk::SamplerCreateInfo::default()
                .mag_filter(sampler_filter(sampler.mag_linear))
                .min_filter(sampler_filter(sampler.min_linear))
                .mipmap_mode(sampler_mipmap_mode(sampler.mip_linear))
                .address_mode_u(vk_address(sampler.addr_u))
                .address_mode_v(vk_address(sampler.addr_v))
                .address_mode_w(vk::SamplerAddressMode::REPEAT)
                .mip_lod_bias(0.0)
                .min_lod(sampler.lod_min as f32)
                .max_lod(f32::from_bits(sampler.max_lod_bits))
                .border_color(vk::BorderColor::FLOAT_TRANSPARENT_BLACK)
                .anisotropy_enable(sampler.anisotropy > 1)
                .max_anisotropy(sampler.anisotropy.max(1) as f32),
            None,
        )
    }
    .expect("sampler");

    // The colour target and its pass.
    let target = unsafe {
        device.create_image(
            &vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(vk::Format::R8G8B8A8_UNORM)
                .extent(vk::Extent3D {
                    width,
                    height,
                    depth: 1,
                })
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC)
                .initial_layout(vk::ImageLayout::UNDEFINED),
            None,
        )
    }
    .expect("target image");
    let target_memory = allocate(
        unsafe { device.get_image_memory_requirements(target) },
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    );
    unsafe { device.bind_image_memory(target, target_memory, 0) }.expect("bind target");
    let colour_range = vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: 0,
        layer_count: 1,
    };
    let target_view = unsafe {
        device.create_image_view(
            &vk::ImageViewCreateInfo::default()
                .image(target)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(vk::Format::R8G8B8A8_UNORM)
                .subresource_range(colour_range),
            None,
        )
    }
    .expect("target view");
    let render_pass = unsafe {
        device.create_render_pass(
            &vk::RenderPassCreateInfo::default()
                .attachments(&[vk::AttachmentDescription::default()
                    .format(vk::Format::R8G8B8A8_UNORM)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .initial_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .final_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)])
                .subpasses(&[vk::SubpassDescription::default()
                    .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
                    .color_attachments(&[vk::AttachmentReference {
                        attachment: 0,
                        layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    }])]),
            None,
        )
    }
    .expect("render pass");
    let framebuffer = unsafe {
        device.create_framebuffer(
            &vk::FramebufferCreateInfo::default()
                .render_pass(render_pass)
                .attachments(&[target_view])
                .width(width)
                .height(height)
                .layers(1),
            None,
        )
    }
    .expect("framebuffer");

    // Quad corners: position and uv.
    let corners: [[f32; 4]; 4] = [
        [-1.0, -1.0, uv[0], uv[1]],
        [1.0, -1.0, uv[2], uv[1]],
        [-1.0, 1.0, uv[0], uv[3]],
        [1.0, 1.0, uv[2], uv[3]],
    ];
    let vertices: Vec<u8> = corners
        .iter()
        .flat_map(|corner| corner.iter().flat_map(|value| value.to_le_bytes()))
        .collect();
    let (vertex_buffer, vertex_memory) =
        host_buffer(vertices.len() as u64, vk::BufferUsageFlags::VERTEX_BUFFER);
    write(vertex_memory, &vertices);
    let (staging_buffer, staging_memory) =
        host_buffer(staging.len() as u64, vk::BufferUsageFlags::TRANSFER_SRC);
    write(staging_memory, staging);
    let (readback, readback_memory) = host_buffer(
        u64::from(width) * u64::from(height) * 4,
        vk::BufferUsageFlags::TRANSFER_DST,
    );

    let module = unsafe {
        device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(words), None)
    }
    .expect("module");
    let set_layout = unsafe {
        device.create_descriptor_set_layout(
            &vk::DescriptorSetLayoutCreateInfo::default().bindings(&[
                vk::DescriptorSetLayoutBinding::default()
                    .binding(0)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(1)
                    .descriptor_type(vk::DescriptorType::SAMPLER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            ]),
            None,
        )
    }
    .expect("set layout");
    let pipeline_layout = unsafe {
        device.create_pipeline_layout(
            &vk::PipelineLayoutCreateInfo::default().set_layouts(&[set_layout]),
            None,
        )
    }
    .expect("pipeline layout");
    let pool = unsafe {
        device.create_descriptor_pool(
            &vk::DescriptorPoolCreateInfo::default()
                .max_sets(1)
                .pool_sizes(&[
                    vk::DescriptorPoolSize::default()
                        .ty(vk::DescriptorType::SAMPLED_IMAGE)
                        .descriptor_count(1),
                    vk::DescriptorPoolSize::default()
                        .ty(vk::DescriptorType::SAMPLER)
                        .descriptor_count(1),
                ]),
            None,
        )
    }
    .expect("descriptor pool");
    let set = unsafe {
        device.allocate_descriptor_sets(
            &vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(pool)
                .set_layouts(&[set_layout]),
        )
    }
    .expect("descriptor set")[0];
    unsafe {
        device.update_descriptor_sets(
            &[
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .image_info(&[vk::DescriptorImageInfo::default()
                        .image_view(tex_view)
                        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)]),
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::SAMPLER)
                    .image_info(&[vk::DescriptorImageInfo::default().sampler(sampler_handle)]),
            ],
            &[],
        )
    };
    let (vs_name, fs_name) = (c"vs_main", c"fs_main");
    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(module)
            .name(vs_name),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(module)
            .name(fs_name),
    ];
    let bindings = [vk::VertexInputBindingDescription::default()
        .binding(0)
        .stride(16)
        .input_rate(vk::VertexInputRate::VERTEX)];
    let attributes = [
        vk::VertexInputAttributeDescription::default()
            .location(0)
            .binding(0)
            .format(vk::Format::R32G32_SFLOAT)
            .offset(0),
        vk::VertexInputAttributeDescription::default()
            .location(1)
            .binding(0)
            .format(vk::Format::R32G32_SFLOAT)
            .offset(8),
    ];
    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(&bindings)
        .vertex_attribute_descriptions(&attributes);
    let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_STRIP);
    let viewport = vk::Viewport {
        x: 0.0,
        y: 0.0,
        width: width as f32,
        height: height as f32,
        min_depth: 0.0,
        max_depth: 1.0,
    };
    let scissor = vk::Rect2D {
        offset: vk::Offset2D { x: 0, y: 0 },
        extent: vk::Extent2D { width, height },
    };
    let viewport_state = vk::PipelineViewportStateCreateInfo::default()
        .viewports(std::slice::from_ref(&viewport))
        .scissors(std::slice::from_ref(&scissor));
    let raster = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .line_width(1.0);
    let multisample = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let blend_attachment = vk::PipelineColorBlendAttachmentState::default()
        .color_write_mask(vk::ColorComponentFlags::RGBA);
    let blend = vk::PipelineColorBlendStateCreateInfo::default()
        .attachments(std::slice::from_ref(&blend_attachment));
    let pipeline = unsafe {
        device.create_graphics_pipelines(
            vk::PipelineCache::null(),
            &[vk::GraphicsPipelineCreateInfo::default()
                .stages(&stages)
                .vertex_input_state(&vertex_input)
                .input_assembly_state(&input_assembly)
                .viewport_state(&viewport_state)
                .rasterization_state(&raster)
                .multisample_state(&multisample)
                .color_blend_state(&blend)
                .layout(pipeline_layout)
                .render_pass(render_pass)
                .subpass(0)],
            None,
        )
    }
    .expect("pipeline")[0];

    let command_pool = unsafe {
        device.create_command_pool(
            &vk::CommandPoolCreateInfo::default().queue_family_index(family),
            None,
        )
    }
    .expect("command pool");
    let command = unsafe {
        device.allocate_command_buffers(
            &vk::CommandBufferAllocateInfo::default()
                .command_pool(command_pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1),
        )
    }
    .expect("command buffer")[0];
    unsafe {
        device
            .begin_command_buffer(command, &vk::CommandBufferBeginInfo::default())
            .expect("begin");
        let barrier = |image: vk::Image,
                       range: vk::ImageSubresourceRange,
                       old: vk::ImageLayout,
                       new: vk::ImageLayout| {
            vk::ImageMemoryBarrier::default()
                .image(image)
                .subresource_range(range)
                .old_layout(old)
                .new_layout(new)
                .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
                .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
        };
        device.cmd_pipeline_barrier(
            command,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[
                barrier(
                    image,
                    tex_range,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                ),
                barrier(
                    target,
                    colour_range,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                ),
            ],
        );
        let regions: Vec<vk::BufferImageCopy> = plan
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
        device.cmd_copy_buffer_to_image(
            command,
            staging_buffer,
            image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &regions,
        );
        device.cmd_pipeline_barrier(
            command,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[barrier(
                image,
                tex_range,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            )],
        );
        device.cmd_begin_render_pass(
            command,
            &vk::RenderPassBeginInfo::default()
                .render_pass(render_pass)
                .framebuffer(framebuffer)
                .render_area(scissor)
                .clear_values(&[vk::ClearValue {
                    color: vk::ClearColorValue {
                        float32: [0.0, 0.0, 0.0, 1.0],
                    },
                }]),
            vk::SubpassContents::INLINE,
        );
        device.cmd_bind_pipeline(command, vk::PipelineBindPoint::GRAPHICS, pipeline);
        device.cmd_bind_descriptor_sets(
            command,
            vk::PipelineBindPoint::GRAPHICS,
            pipeline_layout,
            0,
            &[set],
            &[],
        );
        device.cmd_bind_vertex_buffers(command, 0, &[vertex_buffer], &[0]);
        device.cmd_draw(command, 4, 1, 0, 0);
        device.cmd_end_render_pass(command);
        device.cmd_pipeline_barrier(
            command,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[barrier(
                target,
                colour_range,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            )],
        );
        device.cmd_copy_image_to_buffer(
            command,
            target,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            readback,
            &[vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_extent(vk::Extent3D {
                    width,
                    height,
                    depth: 1,
                })],
        );
        device.end_command_buffer(command).expect("end");
    }
    let fence =
        unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }.expect("fence");
    unsafe {
        device
            .queue_submit(
                queue,
                &[vk::SubmitInfo::default().command_buffers(&[command])],
                fence,
            )
            .expect("submit");
        device
            .wait_for_fences(&[fence], true, u64::MAX)
            .expect("fence wait");
    }
    let picture = {
        let size = width as usize * height as usize * 4;
        let mapped = unsafe {
            device.map_memory(readback_memory, 0, size as u64, vk::MemoryMapFlags::empty())
        }
        .expect("map readback") as *const u8;
        let picture = unsafe { std::slice::from_raw_parts(mapped, size) }.to_vec();
        unsafe { device.unmap_memory(readback_memory) };
        picture
    };
    unsafe {
        device.destroy_fence(fence, None);
        device.destroy_command_pool(command_pool, None);
        device.destroy_pipeline(pipeline, None);
        device.destroy_descriptor_pool(pool, None);
        device.destroy_pipeline_layout(pipeline_layout, None);
        device.destroy_descriptor_set_layout(set_layout, None);
        device.destroy_shader_module(module, None);
        for (buffer, memory) in [
            (vertex_buffer, vertex_memory),
            (staging_buffer, staging_memory),
            (readback, readback_memory),
        ] {
            device.destroy_buffer(buffer, None);
            device.free_memory(memory, None);
        }
        device.destroy_framebuffer(framebuffer, None);
        device.destroy_render_pass(render_pass, None);
        device.destroy_image_view(target_view, None);
        device.destroy_image(target, None);
        device.free_memory(target_memory, None);
        device.destroy_sampler(sampler_handle, None);
        device.destroy_image_view(tex_view, None);
        device.destroy_image(image, None);
        device.free_memory(image_memory, None);
        device.destroy_device(None);
        instance.destroy_instance(None);
    }
    Some(picture)
}

/// Speed shape, run explicitly: the CPU chain build and
/// the descriptor-plus-sampler judgement, refounded
/// against proven, on this host only. It prices the
/// judgement shape, not Mali or phone frame times.
#[test]
#[ignore = "bench: run with --ignored"]
fn bench_chain_and_judgement_against_proven() {
    let level0 = checker(512, 512);
    let rounds = 20;
    let start = std::time::Instant::now();
    let mut bytes = 0usize;
    for _ in 0..rounds {
        let mut out = Vec::new();
        proven_chain(&mut out, 512, 512, 1, &level0, true, u32::MAX);
        bytes += out.len();
    }
    let proven = start.elapsed();
    let chain_len = bytes / rounds;
    let start = std::time::Instant::now();
    for _ in 0..rounds {
        let mut out = vec![0u8; chain_len];
        build_mip_chain_into(&mut out, 512, 512, 1, &level0, true, u32::MAX);
        std::hint::black_box(&out);
    }
    eprintln!(
        "mip chain 512x512 srgb x{rounds}: proven {proven:?}, refounded {:?}",
        start.elapsed()
    );

    let desc = descriptor();
    let proven_tex = proven_texture(&desc);
    let rounds = 100_000;
    let start = std::time::Instant::now();
    let mut levels = 0u32;
    for _ in 0..rounds {
        let shape = texture_shape(&proven_tex, false, &vk_limits()).expect("shape");
        let key = sampler_key(true, false, 1, true, 8, 0, 2, 0, shape.levels);
        levels += shape.levels + key.anisotropy;
    }
    let proven = start.elapsed();
    let start = std::time::Instant::now();
    let mut mine_levels = 0u32;
    for _ in 0..rounds {
        let shape = judge_descriptor(
            &desc,
            false,
            limits(),
            Claims::default(),
            MipKnobs::default(),
        )
        .expect("shape");
        let state = judge_sampler(&desc, shape.levels, true, 8, true);
        mine_levels += shape.levels + state.anisotropy;
    }
    eprintln!(
        "descriptor+sampler x{rounds}: proven {proven:?}, refounded {:?}",
        start.elapsed()
    );
    assert_eq!(levels, mine_levels);
}
