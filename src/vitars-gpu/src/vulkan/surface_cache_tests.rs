//! Oracle tests for the retained surface store:
//! the cap, age, record order and overlap
//! retirement the colour and depth stores each
//! spelled before, pinned exact so the one
//! spelling cannot drift either kind's retention.

use super::{GuestRange, SURFACE_TTL_FRAMES, SurfaceStore, ranges_overlap};

/// A store keyed by guest address alone, holding
/// a payload number: the identity a kind spells
/// around the address is its own, the bookkeeping
/// under test is the store's.
fn store(cap: usize) -> SurfaceStore<u32, u32> {
    SurfaceStore::with_cap(cap)
}

#[test]
fn guest_ranges_overlap_exactly_as_priced() {
    // Adjacent surfaces share no byte; one byte
    // into the neighbour overlaps.
    assert!(!ranges_overlap(0x1000, 0x80, 0x1080, 0x80));
    assert!(ranges_overlap(0x1000, 0x81, 0x1080, 0x80));
    assert!(ranges_overlap(0x1080, 0x80, 0x1000, 0x81));
    // Address zero names no surface, either side.
    assert!(!ranges_overlap(0, 0x80, 0x1000, 0x80));
    assert!(!ranges_overlap(0x1000, 0x80, 0, 0x80));
    // An extent past the address space saturates
    // instead of wrapping under its start.
    assert!(GuestRange::new(0xffff_f000, u64::MAX)
        .overlaps(GuestRange::new(0xffff_f800, 0x80)));
    assert!(!GuestRange::new(0x1000, 0x80)
        .overlaps(GuestRange::new(0xffff_f000, u64::MAX)));
}

#[test]
fn a_capped_record_replaces_clears_and_refuses_oversize() {
    let mut destroyed: Vec<u32> = Vec::new();
    let mut surfaces = store(512);
    surfaces.insert_capped(0x1000, 1, 256, &mut |p| destroyed.push(p));
    // Replacing the same surface destroys the one
    // it supersedes without double-counting bytes.
    surfaces.insert_capped(0x1000, 2, 256, &mut |p| destroyed.push(p));
    assert_eq!(destroyed, [1]);
    assert_eq!(surfaces.bytes, 256);
    // Past the cap the store clears wholesale: the
    // older surface goes, the record stands alone.
    surfaces.insert_capped(0x2000, 3, 512, &mut |p| destroyed.push(p));
    assert_eq!(destroyed, [1, 2]);
    assert_eq!(surfaces.bytes, 512);
    assert_eq!(surfaces.entries.len(), 1);
    // A surface larger than the cap is never kept,
    // and the surface it replaced does not stand
    // behind it.
    surfaces.insert_capped(0x2000, 4, 513, &mut |p| destroyed.push(p));
    assert_eq!(destroyed, [1, 2, 3, 4]);
    assert_eq!(surfaces.bytes, 0);
    assert!(surfaces.entries.is_empty());
}

#[test]
fn a_staged_surface_ignores_the_cap_until_commit() {
    let mut destroyed: Vec<u32> = Vec::new();
    let mut surfaces = store(512);
    // Staging holds past the cap whole: a later
    // pass in the chain may still load it, and the
    // cap is a commit-time bound.
    surfaces.insert_uncapped(0x1000, 1, 512, &mut |p| destroyed.push(p));
    surfaces.insert_uncapped(0x2000, 2, 512, &mut |p| destroyed.push(p));
    assert!(destroyed.is_empty());
    assert_eq!(surfaces.bytes, 1024);
    // Restaging replaces in place, as staging the
    // same depth surface always did.
    surfaces.insert_uncapped(0x1000, 3, 256, &mut |p| destroyed.push(p));
    assert_eq!(destroyed, [1]);
    assert_eq!(surfaces.bytes, 768);
}

#[test]
fn an_untouched_surface_ages_out_and_a_touched_one_stays() {
    let mut destroyed: Vec<u32> = Vec::new();
    let mut surfaces = store(512);
    surfaces.insert_capped(0x1000, 1, 256, &mut |p| destroyed.push(p));
    surfaces.insert_capped(0x2000, 2, 256, &mut |p| destroyed.push(p));
    // At the horizon exactly both still stand; the
    // touch renews one, and a frame past it the
    // untouched surface drops alone.
    for _ in 0..SURFACE_TTL_FRAMES {
        surfaces.age_frame(&mut |p| destroyed.push(p));
    }
    assert_eq!(surfaces.entries.len(), 2);
    surfaces.touch_entry(&0x2000);
    surfaces.age_frame(&mut |p| destroyed.push(p));
    assert_eq!(destroyed, [1]);
    assert_eq!(surfaces.bytes, 256);
    for _ in 0..SURFACE_TTL_FRAMES {
        surfaces.age_frame(&mut |p| destroyed.push(p));
    }
    assert_eq!(destroyed, [1, 2]);
    assert_eq!(surfaces.bytes, 0);
}

#[test]
fn overlap_retirement_spares_the_surface_it_names() {
    let mut destroyed: Vec<u32> = Vec::new();
    let mut surfaces = store(4096);
    for (addr, payload) in [(0x1000, 1), (0x1040, 2), (0x2000, 3)] {
        surfaces.insert_capped(addr, payload, 256, &mut |p| destroyed.push(p));
    }
    // A write over the first two surfaces retires
    // both, sparing the one the same pass staged;
    // the distant surface stands.
    let written = GuestRange::new(0x1000, 0x80);
    surfaces.remove_where(
        |addr, _| *addr != 0x1040 && written.overlaps(GuestRange::new(*addr, 0x80)),
        &mut |p| destroyed.push(p),
    );
    assert_eq!(destroyed, [1]);
    assert_eq!(surfaces.bytes, 512);
    assert!(surfaces.entries.contains_key(&0x1040));
    assert!(surfaces.entries.contains_key(&0x2000));
}

#[test]
fn record_order_answers_the_overlay_and_the_commit() {
    let mut destroyed: Vec<u32> = Vec::new();
    let mut surfaces = store(4096);
    // Overlapping identities stay in the store:
    // the overlay reads them in record order, and
    // the latest is the surface a first pass loads.
    for (addr, payload) in [(0x1000, 1), (0x1040, 2), (0x2000, 3)] {
        surfaces.insert_capped(addr, payload, 256, &mut |p| destroyed.push(p));
    }
    let sample = GuestRange::new(0x1000, 0x100);
    let overlapping = |addr: &u32, _: &super::SurfaceEntry<u32>| {
        sample.overlaps(GuestRange::new(*addr, 0x80))
    };
    assert_eq!(surfaces.keys_in_order(overlapping), [0x1000, 0x1040]);
    assert_eq!(surfaces.latest_key(overlapping), Some(0x1040));
    // A commit drains in staging order, a restaged
    // surface taking its latest pass's place, never
    // hash order; the bytes drain with it.
    surfaces.insert_uncapped(0x1000, 4, 256, &mut |p| destroyed.push(p));
    let drained: Vec<u32> = surfaces
        .drain_in_order()
        .into_iter()
        .map(|(_, entry)| entry.value)
        .collect();
    assert_eq!(drained, [2, 3, 4]);
    assert_eq!(surfaces.bytes, 0);
    assert!(surfaces.entries.is_empty());
}

#[test]
fn taking_and_discarding_account_every_byte() {
    let mut destroyed: Vec<u32> = Vec::new();
    let mut surfaces = store(4096);
    surfaces.insert_capped(0x1000, 1, 256, &mut |p| destroyed.push(p));
    surfaces.insert_capped(0x2000, 2, 128, &mut |p| destroyed.push(p));
    // An in-place load takes its surface whole:
    // nothing is destroyed, the bytes leave with
    // it, and taking it again answers nothing.
    let taken = surfaces.take_entry(&0x1000).expect("surface held");
    assert_eq!(taken.value, 1);
    assert_eq!(taken.bytes, 256);
    assert!(destroyed.is_empty());
    assert_eq!(surfaces.bytes, 128);
    assert!(surfaces.take_entry(&0x1000).is_none());
    surfaces.discard_all(&mut |p| destroyed.push(p));
    assert_eq!(destroyed, [2]);
    assert_eq!(surfaces.bytes, 0);
    assert!(surfaces.entries.is_empty());
}
