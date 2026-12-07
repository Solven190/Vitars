//! SceSysmodule: module-loaded queries.

use super::*;

/// SceSysmodule "module is loaded" status.
const SCE_SYSMODULE_LOADED: i32 = 0;

/// int sceSysmoduleIsLoaded(SceSysmoduleModuleId id)
/// Report every queried module as already loaded, so the title does not block on a
/// load we cannot perform (the modules it needs are linked in already).
#[hostcall]
pub(in crate::vita) fn sysmodule_is_loaded(_st: &mut VitaState, _id: u32) -> i32 {
    SCE_SYSMODULE_LOADED
}
