//! SceSysmodule: load / unload / is-loaded for the system modules.

use super::*;

/// SceSysmodule "module is loaded" status.
const SCE_SYSMODULE_LOADED: i32 = 0;
/// `SCE_SYSMODULE_ERROR_UNLOADED`: a valid module currently unloaded.
const SCE_SYSMODULE_ERROR_UNLOADED: i32 = 0x805A_1001u32 as i32;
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

// Load state
fn is_loaded(unloaded: &[u32], id: u32) -> i32 {
    if let Some(error) = invalid_id(id) {
        error
    } else if unloaded.contains(&id) {
        SCE_SYSMODULE_ERROR_UNLOADED
    } else {
        SCE_SYSMODULE_LOADED
    }
}

fn load(unloaded: &mut Vec<u32>, id: u32) -> i32 {
    if let Some(error) = invalid_id(id) {
        return error;
    }
    unloaded.retain(|&loaded_id| loaded_id != id);
    0
}

fn unload(unloaded: &mut Vec<u32>, id: u32) -> i32 {
    if let Some(error) = invalid_id(id) {
        return error;
    }
    if !unloaded.contains(&id) {
        unloaded.push(id);
    }
    0
}

/// int sceSysmoduleIsLoaded(SceSysmoduleModuleId id)
#[hostcall]
pub(in crate::vita) fn sysmodule_is_loaded(st: &mut VitaState, id: u32) -> i32 {
    census("is-loaded", id);
    is_loaded(&st.sysmodule_unloaded, id)
}

/// int sceSysmoduleLoadModule(SceSysmoduleModuleId id)
#[hostcall]
pub(in crate::vita) fn sysmodule_load_module(st: &mut VitaState, id: u32) -> i32 {
    census("load", id);
    load(&mut st.sysmodule_unloaded, id)
}

/// int sceSysmoduleUnloadModule(SceSysmoduleModuleId id)
#[hostcall]
pub(in crate::vita) fn sysmodule_unload_module(st: &mut VitaState, id: u32) -> i32 {
    census("unload", id);
    unload(&mut st.sysmodule_unloaded, id)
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
        assert_eq!(SCE_SYSMODULE_ERROR_UNLOADED as u32, 0x805A_1001);
    }

    #[test]
    fn unload_and_load_state() {
        let mut st = VitaState::new(
            0,
            0x1000,
            Box::new(crate::world::DeterministicWorld::default()),
        );
        assert!(st.sysmodule_unloaded.is_empty());
        assert_eq!(is_loaded(&st.sysmodule_unloaded, 1), SCE_SYSMODULE_LOADED);
        assert_eq!(unload(&mut st.sysmodule_unloaded, 1), 0);
        assert_eq!(unload(&mut st.sysmodule_unloaded, 1), 0);
        assert_eq!(st.sysmodule_unloaded, vec![1]);
        assert_eq!(
            is_loaded(&st.sysmodule_unloaded, 1),
            SCE_SYSMODULE_ERROR_UNLOADED
        );
        assert_eq!(is_loaded(&st.sysmodule_unloaded, 2), SCE_SYSMODULE_LOADED);
        assert_eq!(load(&mut st.sysmodule_unloaded, 1), 0);
        assert_eq!(is_loaded(&st.sysmodule_unloaded, 1), SCE_SYSMODULE_LOADED);
        for id in [0, 0x56] {
            assert_eq!(
                is_loaded(&st.sysmodule_unloaded, id),
                SCE_SYSMODULE_ERROR_INVALID_VALUE
            );
            assert_eq!(
                unload(&mut st.sysmodule_unloaded, id),
                SCE_SYSMODULE_ERROR_INVALID_VALUE
            );
            assert_eq!(
                load(&mut st.sysmodule_unloaded, id),
                SCE_SYSMODULE_ERROR_INVALID_VALUE
            );
        }
        assert!(st.sysmodule_unloaded.is_empty());
    }
}
