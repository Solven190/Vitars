//! Oracle tests for the texture cache module: the
//! cap, key shape and miss-reason arithmetic the old
//! tree spelled across four files, pinned exact so
//! the one spelling cannot drift what hits, what
//! uploads or what a miss is charged to. The
//! retention behaviour itself stays pinned by the
//! old renderer's texture cache tests, which call
//! this module through the re-exports.

use vitars_platform::gpu::Texels;

use super::texture_cache::{
    EVICTED_RING_CAP, TEXTURE_CACHE_CAP_BYTES, TextureCache, TextureCacheKey,
    TextureMissReasons,
};

fn key(identity: u64) -> TextureCacheKey {
    TextureCacheKey {
        identity,
        width: 4,
        height: 4,
        format: 44,
        layers: 1,
        levels: 1,
    }
}

#[test]
fn the_cap_and_ring_bound_are_the_measured_ones() {
    // The phone-measured working set priced the cap
    // at 256 MiB of GPU image bytes; the evicted ring
    // remembers 4096 evictions for the miss charge.
    assert_eq!(TEXTURE_CACHE_CAP_BYTES, 256 * 1024 * 1024);
    assert_eq!(EVICTED_RING_CAP, 4096);
}

#[test]
fn every_key_field_names_a_different_texture() {
    let base = key(7);
    assert!(base == key(7));
    let mut other = base;
    other.identity = 8;
    assert!(base != other);
    let mut other = base;
    other.width = 8;
    assert!(base != other);
    let mut other = base;
    other.height = 8;
    assert!(base != other);
    let mut other = base;
    other.format = 45;
    assert!(base != other);
    let mut other = base;
    other.layers = 6;
    assert!(base != other);
    let mut other = base;
    other.levels = 3;
    assert!(base != other);
}

#[test]
fn miss_reasons_difference_per_reason() {
    let earlier = TextureMissReasons {
        evicted: 3,
        content_changed: 2,
        key_changed: 1,
        never_seen: 4,
    };
    let later = TextureMissReasons {
        evicted: 10,
        content_changed: 2,
        key_changed: 5,
        never_seen: 9,
    };
    let split = later.since(earlier);
    assert_eq!(split.evicted, 7);
    assert_eq!(split.content_changed, 0);
    assert_eq!(split.key_changed, 4);
    assert_eq!(split.never_seen, 5);
}

#[test]
fn drain_returns_every_payload_and_zeroes_the_bytes() {
    let mut cache = TextureCache::new(1024);
    let seven = Texels::ready(vec![7; 16]);
    let eight = Texels::ready(vec![8; 16]);
    assert!(cache.insert(key(1), 16, Some(seven), 16, "a").is_empty());
    assert!(cache.insert(key(2), 16, Some(eight), 32, "b").is_empty());
    assert_eq!(cache.bytes(), 48);
    assert_eq!(cache.promotions(), 2);
    let mut drained = cache.drain();
    drained.sort_unstable();
    assert_eq!(drained, ["a", "b"]);
    assert_eq!(cache.bytes(), 0);
    // The cumulative counters survive the drain: a
    // chain differencing them must not read the drain
    // as negative promotions or evictions.
    assert_eq!(cache.promotions(), 2);
    assert_eq!(cache.evictions(), 0);
    assert!(cache.drain().is_empty());
}
