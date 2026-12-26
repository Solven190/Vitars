//! Oracle tests for the frame slot and the upload
//! ring: the placement arithmetic the scene arena
//! already reserves through, the segment's refusal
//! and rewind discipline, and the slot's signaled
//! first wait, pinned exact so the restructure
//! cannot drift an offset or a sync state.

use super::{FrameSlot, UploadRing};
use crate::vulkan::open_device_or_skip;

#[test]
fn placement_pads_to_alignment_and_counts_the_padding() {
    assert_eq!(UploadRing::place(0, 4, 8, 64), Some((0, 4)));
    assert_eq!(UploadRing::place(3, 4, 8, 64), Some((8, 12)));
    assert_eq!(UploadRing::place(12, 1, 1, 64), Some((12, 13)));
    // An alignment of zero is one, never a panic or a
    // divide by zero: the arena spells it so today.
    assert_eq!(UploadRing::place(5, 2, 0, 64), Some((5, 7)));
}

#[test]
fn placement_refuses_past_the_capacity_and_on_overflow() {
    assert_eq!(UploadRing::place(60, 4, 1, 64), Some((60, 64)));
    assert_eq!(UploadRing::place(60, 5, 1, 64), None);
    // Alignment padding alone can push the end past.
    assert_eq!(UploadRing::place(61, 1, 8, 64), None);
    assert_eq!(UploadRing::place(u64::MAX - 1, 4, 8, u64::MAX), None);
    assert_eq!(UploadRing::place(0, u64::MAX, 1, 64), None);
}

#[test]
fn a_segment_reserves_without_allocating_and_rewinds_whole() {
    let mut ring = UploadRing::new(64);
    assert_eq!(ring.allocate(4, 8), Some(0));
    assert_eq!(ring.allocate(4, 8), Some(8));
    assert_eq!(ring.used(), 12);
    assert_eq!(ring.remaining(), 52);
    // A reservation that does not fit refuses and
    // leaves the head where it stood.
    assert_eq!(ring.allocate(53, 1), None);
    assert_eq!(ring.used(), 12);
    assert_eq!(ring.allocate(52, 1), Some(12));
    assert_eq!(ring.remaining(), 0);
    // The count is reservations, not buffers: three
    // reservations, still the one segment.
    assert_eq!(ring.allocations(), 3);
    ring.rewind();
    assert_eq!(ring.used(), 0);
    assert_eq!(ring.allocate(64, 1), Some(0));
    assert_eq!(ring.allocations(), 4);
}

#[test]
fn a_fresh_slot_waits_at_once_and_is_not_broken() {
    let Some(device) = open_device_or_skip() else {
        return;
    };
    let slot = FrameSlot::new(&device).expect("slot opens on the chosen device");
    assert!(!slot.broken());
    // Signaled at creation: the first frame's wait
    // passes without any submit, as the present
    // cycle's first acquire relies on.
    slot.wait(&device).expect("signaled fence waits");
    slot.destroy(device.handle());
}
