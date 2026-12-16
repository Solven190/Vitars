use super::*;
use crate::host_calls::VitaState;
use crate::world::DeterministicWorld;
use crate::{SliceMemory, VFP_ARG_COUNT};
use crate::REG_COUNT;

/// Dispatch one NID with the given r0..r3 and report the outcome's kind. The
/// distinction under test is coarse (does this count a display frame or not), so
/// the outcome is reduced to a name rather than compared structurally.
fn outcome_of(nid_lib: u32, nid_fn: u32, args: [u32; 4]) -> &'static str {
    let mut regs = [0u32; REG_COUNT];
    regs[..4].copy_from_slice(&args);
    let mut vfp = [0u32; VFP_ARG_COUNT];
    let mut bytes = vec![0u8; 4096];
    let mut st = VitaState::new(0, 4096, Box::new(DeterministicWorld::default()));
    // The frame/yield distinction only exists under the preemptive scheduler; the
    // single-worker model has nothing to yield to and returns Continue throughout.
    st.set_preemptive(true);
    let mut mem = SliceMemory(&mut bytes);
    let mut ctx = crate::host_calls::GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
    match dispatch(nid_lib, nid_fn, &mut ctx, &mut st) {
        SvcOutcome::Flip => "Flip",
        SvcOutcome::Reschedule => "Reschedule",
        SvcOutcome::Block => "Block",
        SvcOutcome::Continue => "Continue",
        SvcOutcome::Halt => "Halt",
        SvcOutcome::ThreadExit => "ThreadExit",
        SvcOutcome::CallGuest => "CallGuest",
        SvcOutcome::Fatal(m) => panic!("dispatch refused the call: {m}"),
    }
}

/// A voluntary yield is NOT a display frame. `sceKernelDelayThread(0)` and
/// `sceDisplayWaitVblankStartMulti(0)` both mean "give someone else the CPU"
/// and a worker can spin on either thousands of times between two rendered
/// frames. Counting them as frames inflates the frame clock by an arbitrary,
/// title-dependent factor, which silently desynchronises every frame-keyed
/// input script from the game it is driving (a scripted button press lands in a
/// fraction of a game frame and the guest never samples it) and makes every
/// per-frame timing figure meaningless. Only `sceGxmDisplayQueueAddEntry` -
/// the guest handing a finished frame to scanout - ends a frame.
#[test]
fn only_a_display_queue_entry_counts_as_a_frame_boundary() {
    // A yield with NOBODY TO YIELD TO returns to the caller - see
    // `VitaState::yield_would_repick_this_thread`. The probe's state has one thread and no
    // pending wake, so this is that case; what the test is about is that it is not a FRAME.
    assert_eq!(
        outcome_of(nid::lib::SCE_THREADMGR, tm_nid::DELAY_THREAD, [0, 0, 0, 0]),
        "Continue",
        "delayThread(0) is a plain yield, not a frame"
    );
    assert_eq!(
        outcome_of(
            nid::lib::SCE_DISPLAY_USER,
            display_nid::WAIT_VBLANK_START_MULTI,
            [0, 0, 0, 0]
        ),
        "Reschedule",
        "waitVblankStartMulti(0) asks for no wait at all, so it is not a frame"
    );
    // A real (nonzero) wait still parks the thread on the virtual clock.
    assert_eq!(
        outcome_of(
            nid::lib::SCE_THREADMGR,
            tm_nid::DELAY_THREAD,
            [1000, 0, 0, 0]
        ),
        "Block",
        "a real delay parks the caller"
    );
    assert_eq!(
        outcome_of(
            nid::lib::SCE_GXM,
            gxm_nid::DISPLAY_QUEUE_ADD_ENTRY,
            [0, 0, 0, 0]
        ),
        "Flip",
        "queueing a finished frame for scanout IS the frame boundary"
    );
}
