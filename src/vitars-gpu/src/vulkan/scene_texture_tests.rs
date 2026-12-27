//! Oracle tests for the texture, depth, seed, convert
//! and sample sub-plans beside the old renderer: the
//! judgements the dual-run harness cannot see, because
//! both its spellings run the same sub-plans.

use vitars_platform::gpu::RttTarget;

use super::scene_convert_plan::{normalised_colour_selector, normalised_descriptor_selector};
use super::scene_overlay_cover::OverlayVerdict;
use super::scene_plan_shape::TargetSurface;
use super::scene_retained_colour::LiveColour;
use super::scene_seed_plan::{SeedJudgement, SeedNeed};
use super::scene_target_spelling::{descriptor_bytes, target_descriptor};

fn target(addr: u32, format: u32) -> RttTarget {
    RttTarget {
        data_addr: addr,
        width: 64,
        height: 64,
        format,
        gamma: false,
        msaa_downscale: false,
        multisample: 0,
        stride_px: 64,
    }
}

fn surface(addr: u32, format: u32) -> TargetSurface {
    TargetSurface {
        addr,
        width: 64,
        height: 64,
        stride_px: 64,
        format,
        gamma: false,
    }
}

#[test]
fn seed_need_names_none_exempt_and_required() {
    let target = target(0x1000, 0);
    // Nothing earlier: no seed owed.
    assert_eq!(SeedJudgement::new(&target, &[]).need, SeedNeed::None);
    // The exact surface again: its image seeds whole.
    let exact = [LiveColour::new(surface(0x1000, 0))];
    assert_eq!(SeedJudgement::new(&target, &exact).need, SeedNeed::None);
    // The same extent under another format: exempt, it
    // loads its own retained image and never seeds.
    let reformat = [LiveColour::new(surface(0x1000, 0x1000_0000))];
    assert_eq!(
        SeedJudgement::new(&target, &reformat).need,
        SeedNeed::Exempt
    );
    // A shifted writer into the tight rows: required.
    let shifted = [LiveColour::new(surface(0x1100, 0))];
    assert_eq!(
        SeedJudgement::new(&target, &shifted).need,
        SeedNeed::Required
    );
    // A writer the latest exact surface composed over
    // is held by that image: no seed owed again.
    let composed = [
        LiveColour::new(surface(0x1100, 0)),
        LiveColour::new(surface(0x1000, 0)),
    ];
    assert_eq!(SeedJudgement::new(&target, &composed).need, SeedNeed::None);
}

#[test]
fn selector_normalisation_keys_the_routing_not_the_spelling() {
    // Four-lane permutations: every value routes.
    for sel in 0..8 {
        assert_eq!(normalised_colour_selector(0, sel), sel);
    }
    // Selector 1 alone swaps the outer lanes.
    assert_eq!(normalised_colour_selector(0x1000_0000, 1), 1);
    assert_eq!(normalised_colour_selector(0x1000_0000, 3), 0);
    // U5U6U5: selector 0 alone swaps them.
    assert_eq!(normalised_colour_selector(0x3000_0000, 0), 0);
    assert_eq!(normalised_colour_selector(0x3000_0000, 2), 1);
    // One and two lanes: no selector at all.
    assert_eq!(normalised_colour_selector(0x2000_0000, 5), 0);
    // Descriptor SWIZZLE2: 6 and 7 are the 0 routing.
    assert_eq!(normalised_descriptor_selector(0x07, 5), 5);
    assert_eq!(normalised_descriptor_selector(0x07, 6), 0);
    assert_eq!(normalised_descriptor_selector(0x07, 7), 0);
    // Descriptor SWIZZLE4: past 3 is the identity.
    assert_eq!(normalised_descriptor_selector(0x0c, 3), 3);
    assert_eq!(normalised_descriptor_selector(0x0c, 4), 0);
}

#[test]
fn descriptor_bytes_prices_every_established_base() {
    assert_eq!(descriptor_bytes(0x00), Some(1));
    assert_eq!(descriptor_bytes(0x02), Some(2));
    assert_eq!(descriptor_bytes(0x98), Some(3));
    assert_eq!(descriptor_bytes(0x0c), Some(4));
    assert_eq!(descriptor_bytes(0x1b), Some(8));
    assert_eq!(descriptor_bytes(0x20), None);
    assert_eq!(descriptor_bytes(0x97), None);
}

#[test]
fn overlay_verdict_covers_exact_and_refuses_a_gap() {
    let target = target(0x1000, 0);
    let descriptor = target_descriptor(&target).expect("descriptor");
    let exact = [surface(0x1000, 0)];
    assert!(OverlayVerdict::default().covers(&descriptor, &exact, &[]));
    // Half the rows alone leave a gap the verdict
    // refuses, however the shape spells.
    let mut half = surface(0x1000, 0);
    half.height = 32;
    assert!(!OverlayVerdict::default().covers(&descriptor, &[half], &[]));
    // A surface elsewhere covers nothing.
    let elsewhere = [surface(0x40_0000, 0)];
    assert!(!OverlayVerdict::default().covers(&descriptor, &elsewhere, &[]));
}
