/// The parallel run's forwarding policy: which host calls must run on the worker
/// that owns their backing object.
use super::*;
use crate::nid::{
    audio as au, display as d, gxm as g, iofilemgr as io, lwsync as lw, services as sv,
    videodec as vd,
};

#[test]
fn the_calls_that_reach_the_owning_worker_are_forwarded_and_the_frame_path_is_not() {
    for n in [io::IO_READ, vd::AVCDEC_DECODE, vd::AVCDEC_CREATE_DECODER] {
        assert!(
            smp_owner_only(n),
            "{} must run on the owning worker",
            crate::nid::name(n)
        );
    }
    // With a storage view on every guest worker, a file read runs where it is made; the
    // decoder still needs the owning worker.
    assert!(
        !smp_forwarded(io::IO_READ, true),
        "a file read is local when storage is shared"
    );
    assert!(
        smp_forwarded(vd::AVCDEC_DECODE, true),
        "a decode is forwarded whatever storage is"
    );
    // The frame's own traffic runs where it is made: forwarding it would put every draw
    // behind a round trip to the run worker. Audio output writes a shared ring through
    // per-worker views, and a common dialog's status is host state - both are polled
    // every frame, and a forward parks the poller until the present is over.
    for n in [
        g::DRAW,
        g::DRAW_PRECOMPUTED,
        lw::LOCK_LW_MUTEX,
        d::GET_VCOUNT,
        au::OUT_OUTPUT,
        sv::SAVEDATA_DIALOG_GET_STATUS,
        sv::NP_TROPHY_SETUP_DIALOG_GET_STATUS,
        sv::APPUTIL_SYSTEM_PARAM_GET_INT,
    ] {
        assert!(
            !smp_owner_only(n),
            "{} must not be forwarded",
            crate::nid::name(n)
        );
    }
}
