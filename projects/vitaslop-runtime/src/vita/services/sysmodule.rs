//! SceSysmodule: load / unload / is-loaded for the system modules.

use super::*;

/// SceSysmodule "module is loaded" status.
const SCE_SYSMODULE_LOADED: i32 = 0;
/// `SCE_SYSMODULE_ERROR_INVALID_VALUE`: an id outside the module table.
const SCE_SYSMODULE_ERROR_INVALID_VALUE: i32 = 0x805A_1000u32 as i32;
/// The highest valid `SceSysmoduleModuleId`.
const SYSMODULE_ID_MAX: u32 = 0x55;

/// The error for an out-of-table id, or `None` for a valid one. Id 0 names no
/// module and anything past the table's end is not a module either; both are
/// refused rather than reported loaded, so a title probing with a stale or
/// invented id takes its own error path.
fn invalid_id(id: u32) -> Option<i32> {
    (id == 0 || id > SYSMODULE_ID_MAX).then_some(SCE_SYSMODULE_ERROR_INVALID_VALUE)
}

/// Log each (operation, id) pair the first time it is seen, with the running
/// count of distinct pairs: a census of which system modules titles actually
/// ask for, without a line per call.
fn census(op: &'static str, id: u32) {
    use std::collections::BTreeSet;
    use std::sync::Mutex;
    static SEEN: Mutex<BTreeSet<(&'static str, u32)>> = Mutex::new(BTreeSet::new());
    let Ok(mut seen) = SEEN.lock() else { return };
    if seen.insert((op, id)) {
        tracing::info!(
            target: "vitaslop::status",
            "sysmodule census: {op} id={id:#x} ({} distinct request(s) so far)",
            seen.len(),
        );
    }
}

/// int sceSysmoduleIsLoaded(SceSysmoduleModuleId id)
/// Report every valid module as already loaded, so the title does not block on
/// a load we cannot perform (the modules it needs are linked in already).
#[hostcall]
pub(in crate::vita) fn sysmodule_is_loaded(_st: &mut VitaState, id: u32) -> i32 {
    census("is-loaded", id);
    invalid_id(id).unwrap_or(SCE_SYSMODULE_LOADED)
}

/// int sceSysmoduleLoadModule(SceSysmoduleModuleId id)
/// The requested module is already linked into the image, so a load of a valid
/// id succeeds; an out-of-table id is refused.
#[hostcall]
pub(in crate::vita) fn sysmodule_load_module(_st: &mut VitaState, id: u32) -> i32 {
    census("load", id);
    invalid_id(id).unwrap_or(0)
}

/// int sceSysmoduleUnloadModule(SceSysmoduleModuleId id)
/// Unloading is accepted for a valid id (nothing was separately loaded, so
/// nothing has to be handed back); an out-of-table id is refused.
#[hostcall]
pub(in crate::vita) fn sysmodule_unload_module(_st: &mut VitaState, id: u32) -> i32 {
    census("unload", id);
    invalid_id(id).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn id_bounds() {
        assert_eq!(invalid_id(0), Some(SCE_SYSMODULE_ERROR_INVALID_VALUE));
        assert_eq!(invalid_id(1), None);
        assert_eq!(invalid_id(0x55), None);
        assert_eq!(invalid_id(0x56), Some(SCE_SYSMODULE_ERROR_INVALID_VALUE));
        assert_eq!(SCE_SYSMODULE_ERROR_INVALID_VALUE as u32, 0x805A_1000);
    }
}
