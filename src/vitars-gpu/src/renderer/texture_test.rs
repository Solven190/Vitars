//! texture judgement shapes standing on their own
//! spelled expectations.

use vitars_platform::gpu::TexelSeam;

use super::*;

/// The Vulkan format one refounded upload spelling
/// names, written from the format definitions so the
/// comparison against the proven spelling is two
/// readings agreeing.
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

fn limits() -> TextureLimits {
    TextureLimits {
        max_dimension_2d: 4096,
        max_dimension_cube: 2048,
        max_array_layers: 256,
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
