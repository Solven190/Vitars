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
    }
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
