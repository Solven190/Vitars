//! Oracle tests for the record-sequencing and
//! sampled-surface slice: the pure spellings recording
//! and substitution read, pinned exact so the move
//! cannot drift a dispatch, a store judgement or a
//! scaled seed.

use super::oracle_fixtures::{draw, scene};
use super::scene_earlier_pass::depth_store_acts;
use super::scene_resources::{box_downscale_2x, colour_store_unread, upscale_nearest_2x};
use super::scene_scratch_record::guest_encode_dispatch;

#[test]
fn guest_encode_dispatch_groups_narrow_texels() {
    // One-byte texels group four to a thread, two-byte
    // two, wider one each; 64 threads a group column.
    assert_eq!(guest_encode_dispatch(256, 4, 1), (1, 4));
    assert_eq!(guest_encode_dispatch(257, 4, 1), (2, 4));
    assert_eq!(guest_encode_dispatch(128, 2, 2), (1, 2));
    assert_eq!(guest_encode_dispatch(64, 1, 4), (1, 1));
    assert_eq!(guest_encode_dispatch(65, 1, 8), (2, 1));
}

#[test]
fn colour_store_unread_names_only_the_discarded_store() {
    // A colour pass that neither retains nor reads back
    // discards its store; any reader, retention or a
    // depth-only pass (no colour store at all) does not.
    assert!(colour_store_unread(false, false, false));
    assert!(!colour_store_unread(false, true, false));
    assert!(!colour_store_unread(false, false, true));
    assert!(!colour_store_unread(true, false, false));
}

#[test]
fn depth_store_acts_needs_draws_an_address_and_the_store_bit() {
    let mut stored = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    stored.depth_addr = 0x8000;
    stored.zls_control = 0x4;
    assert!(depth_store_acts(&stored));
    let mut load_only = stored.clone();
    load_only.zls_control = 0x2;
    assert!(!depth_store_acts(&load_only));
    let mut unnamed = stored.clone();
    unnamed.depth_addr = 0;
    assert!(!depth_store_acts(&unnamed));
    let mut empty = stored;
    empty.draws.clear();
    assert!(!depth_store_acts(&empty));
}

#[test]
fn scaled_seed_and_readback_round_trip_exact() {
    // Nearest upscale makes each texel its exact 2x2
    // block; the box resolve of that picture is the
    // texel again, in both colour spaces.
    let pixels: Vec<u8> = vec![255, 0, 0, 255, 0, 255, 0, 255];
    let upscaled = upscale_nearest_2x(&pixels, 2, 1);
    assert_eq!(upscaled.len(), 2 * 1 * 16);
    assert_eq!(&upscaled[0..4], &[255, 0, 0, 255]);
    assert_eq!(&upscaled[8..12], &[0, 255, 0, 255]);
    assert_eq!(box_downscale_2x(&upscaled, 2, 1, false), pixels);
    assert_eq!(box_downscale_2x(&upscaled, 2, 1, true), pixels);
}
