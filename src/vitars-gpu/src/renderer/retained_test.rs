//! retained judgement shapes standing on their own
//! spelled expectations.

use super::*;

#[test]
fn sampled_case_order_and_materialisation_escape() {
    let base = SampleFacts {
        held: true,
        covers: true,
        ..SampleFacts::default()
    };
    assert_eq!(
        judge_sample_case(&base, Materialisation::default()),
        SampleCase::OverlayCpu(Materialisation::default())
    );
    assert_eq!(
        judge_sample_case(
            &SampleFacts {
                reads_dest: true,
                dest_input: true,
                ..base
            },
            Materialisation::default()
        ),
        SampleCase::DestInput
    );
    assert_eq!(
        judge_sample_case(
            &SampleFacts {
                self_window: Some(SelfDecision::Convert(SelfWindowSource::Live)),
                direct: Some(0),
                ..base
            },
            Materialisation::default()
        ),
        SampleCase::SelfWindow(SelfWindowSource::Live)
    );
    assert_eq!(
        judge_sample_case(
            &SampleFacts {
                plane_intersects: true,
                direct: Some(0),
                ..base
            },
            Materialisation::default()
        ),
        SampleCase::Refuse,
        "a plane byte no plan spells refuses before colour"
    );
    assert_eq!(
        judge_sample_case(
            &SampleFacts {
                plane_intersects: true,
                mixed: Some(true),
                ..base
            },
            Materialisation::default()
        ),
        SampleCase::Mixed
    );
    assert_eq!(
        judge_sample_case(
            &SampleFacts {
                held: false,
                ..base
            },
            Materialisation::default()
        ),
        SampleCase::Leave
    );
    assert_eq!(
        judge_sample_case(
            &SampleFacts {
                covers: false,
                ..base
            },
            Materialisation::default()
        ),
        SampleCase::Refuse
    );
    // Materialisation: only touching GPU-only surfaces cross.
    let desc = descriptor(0x1000, 8, 4);
    let held_set = vec![
        HeldColour {
            gpu: true,
            cpu: false,
            reference: true,
            ..held(key(0x1000, 8, 4))
        },
        HeldColour {
            gpu: true,
            cpu: true,
            reference: true,
            ..held(key(0x1000, 4, 4))
        },
        HeldColour {
            gpu: true,
            cpu: false,
            reference: false,
            ..held(key(0x9000, 8, 4))
        },
    ];
    let escape = materialisation_needed(&desc, &held_set, true);
    assert!(escape.noted);
    assert_eq!(escape.needed, vec![0]);
    assert_eq!(
        materialisation_needed(&desc, &held_set, false),
        Materialisation::default(),
        "no cover, no crossing"
    );
    // Direct candidate: a later touching surface blocks it.
    let direct_held = vec![
        HeldColour {
            direct_view: true,
            ..held(key(0x1000, 8, 4))
        },
        held(key(0x1000, 4, 4)),
    ];
    assert_eq!(direct_candidate(&desc, &direct_held, |_| true), None);
    assert_eq!(
        direct_candidate(&desc, &direct_held[..1], |_| true),
        Some(0)
    );
}

fn key(addr: u32, width: u32, height: u32) -> ColourKey {
    ColourKey {
        addr,
        width,
        height,
        stride_px: width,
        format: 0,
        gamma: false,
    }
}

fn descriptor(addr: u32, width: u32, height: u32) -> SampleDescriptor {
    SampleDescriptor {
        addr,
        width,
        height,
        faces: 1,
        compressed: false,
        planar_yuv: false,
        raw_identity: true,
        supported: true,
        row_bytes: width * 4,
        base_format: 0x0c,
        selector: 0,
        seam_bytes: 4,
        seam: Seam::Byte,
        gamma: false,
        mips: false,
        float_chain: false,
        guest_unwritten: true,
        colour_anchored: false,
    }
}

#[test]
fn grace_covers_padding_only_with_unwritten_witness() {
    // Writer 8 wide at stride 16; descriptor reads the
    // tight half and the pitch padding whole.
    let writer = ColourKey {
        stride_px: 16,
        ..key(0x1000, 8, 4)
    };
    let mut desc = descriptor(0x1000, 16, 4);
    desc.row_bytes = 64;
    let shape = overlay_shape(&desc, &[writer]).expect("shape");
    assert!(overlay_covers(&shape, &[writer], &[]), "unwritten grace");
    desc.guest_unwritten = false;
    let shape = overlay_shape(&desc, &[writer]).expect("shape");
    assert!(
        !overlay_covers(&shape, &[writer], &[]),
        "written padding is guest data, never zero grace"
    );
}

fn held(key: ColourKey) -> HeldColour {
    HeldColour {
        key,
        gpu: false,
        cpu: true,
        reference: false,
        direct_view: false,
    }
}

#[test]
fn row_aligned_conversion_walks_the_descriptor_rows() {
    // The phone log's heavy shapes whole: a plain
    // 1440x408 surface read as 720x408 half texels at
    // the same row pitch, then composed with a second
    // writer over its right half and read back at
    // 1440x408 from both sources.
    let half = Some(RetainedSpelling::Convert {
        base_format: 0x1b,
        selector: 0,
    });
    let plain = key(0x400000, 1440, 408);
    let shape = direct_convert_window(&[plain], 0x400000, 720, 408, 1440 * 4, half)
        .expect("half conversion stands");
    assert!(shape.row_aligned, "one source at the row pitch");
    assert!(!shape.aligned, "the texel widths differ");
    let right = ColourKey {
        stride_px: 1440,
        ..key(0x400000 + 720 * 4, 720, 408)
    };
    let composed = direct_convert_window(&[plain, right], 0x400000, 720, 408, 1440 * 4, half)
        .expect("composed conversion stands");
    assert!(composed.row_aligned, "both sources at the row pitch");
    let bytes = direct_convert_window(
        &[plain, right],
        0x400000,
        1440,
        408,
        1440 * 4,
        Some(RetainedSpelling::Convert {
            base_format: 0x0d,
            selector: 0,
        }),
    )
    .expect("byte conversion stands");
    assert!(bytes.row_aligned, "the byte reading walks the rows too");
    assert_eq!(
        direct_convert_origin(composed.sources().nth(1).expect("right source")),
        Some((-720, 0)),
        "the right writer starts before the descriptor"
    );
    // A descriptor starting at the right half wraps
    // into the next source row: no single column
    // origin spells it, so the gather stands.
    let wrapped = direct_convert_window(
        &[plain],
        0x400000 + 720 * 4,
        1440,
        408,
        1440 * 4,
        Some(RetainedSpelling::Convert {
            base_format: 0x0d,
            selector: 0,
        }),
    )
    .expect("wrapped conversion stands");
    assert!(!wrapped.row_aligned, "a wrapping window gathers");
    // A pitch apart from the descriptor's row pitch
    // gathers, however exact the columns stand.
    let pitched = direct_convert_window(&[plain], 0x400000, 720, 408, 720 * 8 + 64, half)
        .expect("pitched conversion stands");
    assert!(!pitched.row_aligned, "another pitch gathers");
}

#[test]
fn direct_exact_fail_mask_names_each_condition() {
    let surface = key(0x1000, 8, 4);
    let spelling = Some(RetainedSpelling::Convert {
        base_format: 0x0d,
        selector: 0,
    });
    let mask = |addr, width, height, row_bytes, gamma, spelling| {
        direct_exact_fail_mask(surface, addr, width, height, row_bytes, gamma, spelling)
    };
    assert_eq!(mask(0x1000, 8, 4, 32, false, spelling), 0);
    assert!(direct_exact(surface, 0x1000, 8, 4, 32, false, spelling));
    assert_eq!(mask(0x1004, 8, 4, 32, false, spelling), 2, "address");
    assert_eq!(mask(0x1000, 4, 4, 32, false, spelling), 4, "extent");
    assert_eq!(mask(0x1000, 8, 4, 16, false, spelling), 8, "pitch");
    assert_eq!(
        mask(
            0x1000,
            8,
            4,
            32,
            false,
            Some(RetainedSpelling::Convert {
                base_format: 0x00,
                selector: 0,
            })
        ),
        1,
        "pairing"
    );
    assert_eq!(
        mask(
            0x1000,
            8,
            4,
            32,
            true,
            Some(RetainedSpelling::Convert {
                base_format: 0x0f,
                selector: 0,
            })
        ),
        16,
        "gamma"
    );
}
