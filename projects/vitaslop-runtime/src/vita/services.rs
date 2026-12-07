//! System and online services touched during boot: SceSysmodule, SceNetCtl,
//! SceNpManager / SceNpBasic, SceRtc, SceMotion, ScePower, SceSharedFb,
//! SceAppMgr, SceNpTrophy, SceCoredump and SceLibJson.
//!
//! SceHttp / SceSsl live in `vita::http` and `vita::net`, not here; there is
//! no libult handler in this tree. The per-service modules below hold the
//! handlers; this file only declares them and keeps `inline_op`, the one
//! cross-service function (it answers the transpiler's inline question for
//! NIDs across several services).
//!
//! None of these have a backing service off-console, and the engine is offline by
//! design. The faithful model is "initialized but offline": every init succeeds so
//! the title proceeds past its startup checks, connection state reads as
//! disconnected, and callback registration succeeds but the callback never fires
//! (there is no network event to deliver). This keeps a title on its offline path -
//! menus and gameplay - without waiting on a connection that will never come.

use crate::SvcOutcome;
use crate::host_calls::{GuestCall, GuestCtx, Ptr, VitaState};
use crate::hostcall;

pub mod app_util;
pub mod sysmodule;
pub mod netctl;
pub mod np;
pub mod common_dialog;
pub mod rtc;
pub mod motion;
pub mod power;
pub mod shared_fb;
pub mod appmgr;
pub mod coredump;
pub mod trophy;
pub mod json;
pub mod common;

/// Which of this module's NIDs the transpiler may emit INLINE.
///
/// # `sceRtcGetCurrentTick` is a timed wait's inner loop
/// It writes a 64-bit tick through a pointer and returns 0, which is exactly
/// [`InlineOp::StoreMirrorPair`] - the shape `sceKernelGetProcessTime` already uses. It earns
/// the form by COUNT: **1,094,210 calls over 800 frames of a fighting title's opening movie,
/// 1,368 a frame, all from ONE call site** that polls the tick until an event flag fires. That
/// is seven times the next item in that phase, and at ~20 us a crossing on the user's phone it
/// is most of the movie's 45.8 ms frame.
///
/// # The single-thread arm is REFUSED, and that is the mirror contract, not caution
/// A mirrored value must not change while guest code runs. Under the preemptive scheduler the
/// tick is a pure function of the virtual clock, which advances only between resumes. Under the
/// bring-up single-thread model [`VitaState::guest_wall_us`] returns the HOST's wall clock,
/// which advances continuously - so there is no word the block could hold that is the call's
/// answer, and the handler stays the definition.
pub(crate) fn inline_op(func_nid: u32, preemptive: bool) -> Option<vitaslop_transpiler::InlineOp> {
    use crate::nid::services as sv;
    use crate::vita::mirror::SLOT_RTC_LO;
    match func_nid {
        sv::RTC_GET_CURRENT_TICK if preemptive => {
            Some(vitaslop_transpiler::InlineOp::StoreMirrorPair { slot: SLOT_RTC_LO })
        }
        _ => None,
    }
}
