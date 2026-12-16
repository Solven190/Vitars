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

#[path = "services/app_util.rs"]
pub mod app_util;
#[path = "services/sysmodule.rs"]
pub mod sysmodule;
#[path = "services/netctl.rs"]
pub mod netctl;
#[path = "services/np.rs"]
pub mod np;
#[path = "services/common_dialog.rs"]
pub mod common_dialog;
#[path = "services/rtc.rs"]
pub mod rtc;
#[path = "services/motion.rs"]
pub mod motion;
#[path = "services/power.rs"]
pub mod power;
#[path = "services/shared_fb.rs"]
pub mod shared_fb;
#[path = "services/appmgr.rs"]
pub mod appmgr;
#[path = "services/coredump.rs"]
pub mod coredump;
#[path = "services/trophy.rs"]
pub mod trophy;
#[path = "services/json.rs"]
pub mod json;
#[path = "services/common.rs"]
pub mod common;
