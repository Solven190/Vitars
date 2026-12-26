//! Oracle tests for the scene lifecycle: the phase
//! discipline the old tree kept as a flag and three
//! handle sites, the batch fence rule, and the ring
//! segments' claim and rewind, pinned exact so the
//! restructure cannot drift a submit order or a
//! segment extent.

use super::{SceneCommands, ScenePhase, SceneRing, submit_batch};
use crate::vulkan::open_device_or_skip;

#[test]
fn an_empty_pair_stands_idle_and_unsubmitted() {
    let commands = SceneCommands::empty();
    assert_eq!(commands.phase(), ScenePhase::Idle);
    assert!(!commands.submitted());
}

#[test]
fn an_empty_ring_claims_nothing_and_refuses_whole() {
    let mut ring = SceneRing::empty();
    assert_eq!(ring.claimed(), [0, 0, 0]);
    // No segment holds a byte, so any claim refuses
    // and claims nothing in the segments that fit.
    assert!(!ring.claim([0, 1, 0]));
    assert_eq!(ring.claimed(), [0, 0, 0]);
    assert!(ring.claim([0, 0, 0]));
    assert_eq!(ring.claimed(), [0, 0, 0]);
}

#[test]
fn a_scene_records_submits_and_recycles_through_its_phases() {
    let Some(device) = open_device_or_skip() else {
        return;
    };
    let mut commands = SceneCommands::empty();
    commands.open(&device).expect("pair opens");
    assert_eq!(commands.phase(), ScenePhase::Idle);
    commands
        .begin_prerender(device.handle())
        .expect("prerender begins");
    assert_eq!(commands.phase(), ScenePhase::Prerender);
    commands.begin_render();
    assert_eq!(commands.phase(), ScenePhase::Render);
    commands
        .end_recording(device.handle())
        .expect("recording ends");
    assert_eq!(commands.phase(), ScenePhase::Recorded);
    assert!(!commands.submitted());
    // A single scene submits and waits its own
    // fence at finish, as `draw_scene` always did.
    commands.complete(&device, false).expect("scene finishes");
    assert_eq!(commands.phase(), ScenePhase::Finished);
    assert!(!commands.submitted());
    assert!(commands.recycle_reset(device.handle()));
    assert_eq!(commands.phase(), ScenePhase::Idle);
    commands.destroy(device.handle());
}

#[test]
fn a_batch_fences_only_its_last_scene() {
    let Some(device) = open_device_or_skip() else {
        return;
    };
    let mut first = SceneCommands::empty();
    let mut last = SceneCommands::empty();
    for commands in [&mut first, &mut last] {
        commands.open(&device).expect("pair opens");
        commands
            .begin_prerender(device.handle())
            .expect("prerender begins");
        commands.begin_render();
        commands
            .end_recording(device.handle())
            .expect("recording ends");
    }
    submit_batch(&device, &mut [&mut first, &mut last]).expect("batch submits");
    assert!(first.submitted());
    assert!(last.submitted());
    // Only the last fence was submitted with the
    // batch; queue order proves the first done with
    // it, so the first finishes waited and never
    // waits its own unsignaled fence.
    last.complete(&device, false).expect("last finishes");
    first.complete(&device, true).expect("first finishes");
    assert_eq!(first.phase(), ScenePhase::Finished);
    assert_eq!(last.phase(), ScenePhase::Finished);
    first.destroy(device.handle());
    last.destroy(device.handle());
}

#[test]
fn an_empty_batch_submits_nothing() {
    let Some(device) = open_device_or_skip() else {
        return;
    };
    submit_batch(&device, &mut []).expect("empty batch is no submit");
}

#[test]
fn ring_segments_claim_refuse_and_rewind_whole() {
    let Some(device) = open_device_or_skip() else {
        return;
    };
    let mut ring = SceneRing::empty();
    ring.create(&device, [64, 32, 16]).expect("ring creates");
    assert_eq!(ring.claimed(), [0, 0, 0]);
    // One segment past its capacity refuses the
    // claim whole: the segments that fit claim
    // nothing either.
    assert!(!ring.claim([64, 33, 16]));
    assert_eq!(ring.claimed(), [0, 0, 0]);
    assert!(ring.claim([32, 16, 8]));
    assert_eq!(ring.claimed(), [32, 16, 8]);
    // The rest of each segment still claims, exact
    // to capacity and no further.
    assert!(ring.claim([32, 16, 8]));
    assert_eq!(ring.claimed(), [64, 32, 16]);
    assert!(!ring.claim([1, 0, 0]));
    ring.rewind();
    assert_eq!(ring.claimed(), [0, 0, 0]);
    assert!(ring.claim([64, 32, 16]));
    ring.destroy(device.handle());
}

#[test]
fn ring_writes_land_in_their_mappings() {
    let Some(device) = open_device_or_skip() else {
        return;
    };
    let mut ring = SceneRing::empty();
    ring.create(&device, [64, 32, 16]).expect("ring creates");
    ring.write_arena(4, &[1, 2, 3]);
    ring.write_staging(2, &[7, 8]);
    // SAFETY: the mappings are host-visible and
    // coherent, sized for the reads, and nothing
    // submitted names them.
    let arena = unsafe { std::slice::from_raw_parts(ring.arena_mapped() as *const u8, 8) };
    assert_eq!(&arena[4..7], [1, 2, 3]);
    // SAFETY: as the arena mapping above.
    let staging =
        unsafe { std::slice::from_raw_parts(ring.staging_mapped() as *const u8, 4) };
    assert_eq!(&staging[2..4], [7, 8]);
    assert_ne!(ring.readback_mapped(), 0);
    assert_ne!(ring.arena_buffer(), ash::vk::Buffer::null());
    assert_ne!(ring.staging_buffer(), ash::vk::Buffer::null());
    assert_ne!(ring.readback_buffer(), ash::vk::Buffer::null());
    ring.destroy(device.handle());
}
