//! System and online services touched during boot: SceSysmodule, SceNetCtl,
//! SceNpManager / SceNpBasic, SceRtc, SceMotion, ScePower, SceSharedFb,
//! SceAppMgr, SceNpTrophy, SceCoredump and SceLibJson.
//!
//! SceHttp / SceSsl live in `vita::http` and `vita::net`, not here; there is
//! no libult handler in this tree. The per-service modules below hold the
//! handlers; this file only declares them.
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
