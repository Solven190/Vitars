//! Oracle tests for the sub-plan slice: the draw
//! gate's three answers, the drawn rects a
//! self-window reader judges, the zero-bias mask,
//! and the depth-store and encode
//! identity judgements that moved with the draw
//! and state sub-plans. The dual-run harness
//! compares the drawn and refused scenes whole;
//! these pin the judgements inside one draw's plan
//! the harness cannot separate.

use std::sync::Arc;

use vitars_platform::gpu::{GxmTexture, GxpTex, TexelSeam, Texels};

use super::oracle_fixtures::{draw, scene};
use super::refusal::IneligibleReason;
use super::scene_draw_gate::draw_gate;
use super::scene_draw_loop::DrawnRects;
use super::scene_draw_shape::{depth_store_range, encode_is_identity};
use super::scene_draw_state::zero_bias_units;
use super::scene_gates::PlanError;
use super::translate::ColourKind;

#[test]
fn the_draw_gate_refuses_skips_and_passes_by_name() {
    let whole = draw([1.0; 4]);
    let gxp = whole.gxp.as_ref().expect("gxp");
    assert_eq!(draw_gate(&whole, gxp).expect("gate"), Some(()));

    // An unknown primitive family refuses by name,
    // before the empty-draw skip below it.
    let mut bad = draw([1.0; 4]);
    bad.gxp.as_mut().expect("gxp").primitive = 0xffff_ffff;
    bad.gxp.as_mut().expect("gxp").index_count = 0;
    assert!(matches!(
        draw_gate(&bad, bad.gxp.as_ref().expect("gxp")),
        Err(PlanError::Ineligible(IneligibleReason::Primitive))
    ));

    // A draw assembling no whole primitive skips
    // whole, whatever its state.
    let mut partial = draw([1.0; 4]);
    partial.gxp.as_mut().expect("gxp").index_count = 2;
    assert_eq!(
        draw_gate(&partial, partial.gxp.as_ref().expect("gxp")).expect("gate"),
        None
    );

    // A fragment store window refuses whole: no
    // mirror serves it on this path yet.
    let mut storing = draw([1.0; 4]);
    storing.gxp.as_mut().expect("gxp").frag_store_windows =
        vec![(0x9000, Arc::from([0u8; 16]))];
    assert!(matches!(
        draw_gate(&storing, storing.gxp.as_ref().expect("gxp")),
        Err(PlanError::Ineligible(IneligibleReason::StoreWindow))
    ));
}

#[test]
fn drawn_rects_cover_exactly_what_earlier_draws_wrote() {
    let mut rects = DrawnRects::default();
    assert!(!rects.wrote(0, 0, 8, 4));
    // The fixture draw's viewport covers the whole
    // 8x4 target; a repeat of the rect just held
    // earns no second entry.
    let whole = draw([1.0; 4]);
    rects.push_draw(&whole, 8, 4);
    rects.push_draw(&whole, 8, 4);
    assert_eq!(rects.held(), 1);
    assert!(rects.wrote(0, 0, 8, 4));
    assert!(rects.wrote(7, 3, 1, 1));
    // Touching the edge is not covering: a window
    // past the target's right edge reads nothing
    // the draw wrote.
    assert!(!rects.wrote(8, 0, 1, 4));
    assert!(!rects.wrote(0, 4, 8, 1));
}

#[test]
fn zero_bias_units_names_only_units_bound_at_zero_alone() {
    let mut bound = draw([1.0; 4]);
    let tex = |unit: u8, lod_bias: f32| GxpTex {
        unit,
        lod_bias,
        tex: GxmTexture {
            key: 1,
            data_addr: 0x8000,
            width: 1,
            height: 1,
            faces: 1,
            rgba: Texels::ready(vec![0; 4]),
            texel: TexelSeam::Rgba8,
            base_format: 0,
            swizzle: 0,
            guest_bytes_unwritten: false,
            row_bytes: 4,
            min_filter_linear: false,
            mag_filter_linear: false,
            addr_mode_u: 2,
            addr_mode_v: 2,
            lod_min: 0,
            gamma: false,
            levels: 1,
            mip_filter: 0,
            compressed: None,
            raw: None,
            planar_yuv: None,
            guest_mips: None,
        },
    };
    bound.gxp.as_mut().expect("gxp").textures =
        Arc::from([tex(0, 0.0), tex(1, 0.5), tex(2, 0.0), tex(2, -1.0), tex(63, 0.0)]);
    // Unit 1 is biased, unit 2 bound at both zero
    // and a bias is biased whole, and units 0 and
    // 63 stand at exactly zero.
    assert_eq!(
        zero_bias_units(bound.gxp.as_ref().expect("gxp")),
        (1u64 << 0) | (1u64 << 63)
    );
    // A unit past the mask names nothing.
    bound.gxp.as_mut().expect("gxp").textures = Arc::from([tex(64, 0.0)]);
    assert_eq!(zero_bias_units(bound.gxp.as_ref().expect("gxp")), 0);
}

#[test]
fn a_depth_store_range_names_only_a_storing_scene() {
    let mut storing = scene(vec![draw([1.0; 4])]);
    storing.depth_addr = 0x2000;
    storing.zls_control = 0x4;
    // The 8x4 target at one sample, four bytes a
    // sample.
    assert_eq!(depth_store_range(&storing, true), Some((0x2000, 8 * 4 * 4)));
    // Each gate alone names no range: ZLS off, no
    // depth address, no draws, the store bit clear.
    assert_eq!(depth_store_range(&storing, false), None);
    let mut unnamed = storing.clone();
    unnamed.depth_addr = 0;
    assert_eq!(depth_store_range(&unnamed, true), None);
    let mut empty = storing.clone();
    empty.draws.clear();
    assert_eq!(depth_store_range(&empty, true), None);
    let mut not_storing = storing.clone();
    not_storing.zls_control = 0;
    assert_eq!(depth_store_range(&not_storing, true), None);
    // A scene with no target and no stated depth
    // extent spells no range either.
    let mut depth_only = storing;
    depth_only.target = None;
    depth_only.depth_extent = None;
    assert_eq!(depth_store_range(&depth_only, true), None);
}

#[test]
fn encode_identity_holds_only_where_the_bytes_stand() {
    // The raw64 attachment holds the guest words
    // themselves, whatever the format spelling.
    assert!(encode_is_identity(ColourKind::Raw64, 0xffff_ffff));
    // The four-byte formats at selector zero hold
    // the readback's own channel order.
    assert!(encode_is_identity(ColourKind::Unorm8, 0x0000_0000));
    assert!(encode_is_identity(ColourKind::Srgb8, 0xd080_0000));
    // A selector past zero permutes the channels,
    // and a half attachment never encodes identity.
    assert!(!encode_is_identity(ColourKind::Unorm8, 0x0010_0000));
    assert!(!encode_is_identity(ColourKind::Float16, 0x0000_0000));
}
