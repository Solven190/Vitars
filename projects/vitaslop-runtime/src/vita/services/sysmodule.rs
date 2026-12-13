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
/// Internal module ids sit above this base (`SceSysmoduleInternalModuleId`).
const SYSMODULE_INTERNAL_BASE: u32 = 0x8000_0000;
/// The highest published internal id above the base.
const SYSMODULE_INTERNAL_ID_MAX: u32 = 0x29;

/// The error for an out-of-table id, or `None` for a valid one. Id 0 names no
/// module and anything past the table's end is not a module either; both are
/// refused rather than reported loaded, so a title probing with a stale or
/// invented id takes its own error path.
fn invalid_id(id: u32) -> Option<i32> {
    (id == 0 || id > SYSMODULE_ID_MAX).then_some(SCE_SYSMODULE_ERROR_INVALID_VALUE)
}

/// The error for an id outside the published internal table, or `None`
/// for a published one. The table has two gaps (0x19 and 0x1C name no
/// module), so membership is checked, not just the range.
fn invalid_internal_id(id: u32) -> Option<i32> {
    let n = id.wrapping_sub(SYSMODULE_INTERNAL_BASE);
    let published = (1..=SYSMODULE_INTERNAL_ID_MAX).contains(&n) && n != 0x19 && n != 0x1C;
    (!published).then_some(SCE_SYSMODULE_ERROR_INVALID_VALUE)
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

// Load state. Public and internal ids never collide (the internal
// table sits above 0x8000_0000), so one unloaded list serves both.
fn is_loaded_checked(unloaded: &[u32], id: u32, invalid: Option<i32>) -> i32 {
    if let Some(error) = invalid {
        error
    } else if unloaded.contains(&id) {
        SCE_SYSMODULE_ERROR_UNLOADED
    } else {
        SCE_SYSMODULE_LOADED
    }
}

fn load_checked(unloaded: &mut Vec<u32>, id: u32, invalid: Option<i32>) -> i32 {
    if let Some(error) = invalid {
        return error;
    }
    unloaded.retain(|&loaded_id| loaded_id != id);
    0
}

fn unload_checked(unloaded: &mut Vec<u32>, id: u32, invalid: Option<i32>) -> i32 {
    if let Some(error) = invalid {
        return error;
    }
    if !unloaded.contains(&id) {
        unloaded.push(id);
    }
    0
}

fn is_loaded(unloaded: &[u32], id: u32) -> i32 {
    is_loaded_checked(unloaded, id, invalid_id(id))
}

fn load(unloaded: &mut Vec<u32>, id: u32) -> i32 {
    load_checked(unloaded, id, invalid_id(id))
}

fn unload(unloaded: &mut Vec<u32>, id: u32) -> i32 {
    unload_checked(unloaded, id, invalid_id(id))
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

/// int sceSysmoduleIsLoadedInternal(SceSysmoduleInternalModuleId id)
#[hostcall]
pub(in crate::vita) fn sysmodule_is_loaded_internal(st: &mut VitaState, id: u32) -> i32 {
    census("internal-is-loaded", id);
    is_loaded_checked(&st.sysmodule_unloaded, id, invalid_internal_id(id))
}

/// int sceSysmoduleLoadModuleInternal(SceSysmoduleInternalModuleId id)
#[hostcall]
pub(in crate::vita) fn sysmodule_load_module_internal(st: &mut VitaState, id: u32) -> i32 {
    census("internal-load", id);
    load_checked(&mut st.sysmodule_unloaded, id, invalid_internal_id(id))
}

/// int sceSysmoduleUnloadModuleInternal(SceSysmoduleInternalModuleId id)
#[hostcall]
pub(in crate::vita) fn sysmodule_unload_module_internal(st: &mut VitaState, id: u32) -> i32 {
    census("internal-unload", id);
    unload_checked(&mut st.sysmodule_unloaded, id, invalid_internal_id(id))
}

/// int sceSysmoduleLoadModuleInternalWithArg(SceSysmoduleInternalModuleId id,
/// SceSize args, void *argp, const SceSysmoduleOpt *option)
///
/// The module is already linked in, so there is no module start to pass
/// arguments to; the argument block and option are accepted unread, as
/// their result semantics are unpublished.
#[hostcall]
pub(in crate::vita) fn sysmodule_load_module_internal_with_arg(
    st: &mut VitaState,
    id: u32,
    _args: u32,
    _argp: Ptr,
    _option: Ptr,
) -> i32 {
    census("internal-load-with-arg", id);
    load_checked(&mut st.sysmodule_unloaded, id, invalid_internal_id(id))
}

/// int sceSysmoduleUnloadModuleInternalWithArg(SceSysmoduleInternalModuleId id,
/// SceSize args, void *argp, const SceSysmoduleOpt *option)
#[hostcall]
pub(in crate::vita) fn sysmodule_unload_module_internal_with_arg(
    st: &mut VitaState,
    id: u32,
    _args: u32,
    _argp: Ptr,
    _option: Ptr,
) -> i32 {
    census("internal-unload-with-arg", id);
    unload_checked(&mut st.sysmodule_unloaded, id, invalid_internal_id(id))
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

#[cfg(test)]
mod sysmodule_internal_tests {
    use crate::host_calls::{GuestCtx, VitaState};
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, SvcOutcome, VFP_ARG_COUNT};
    use vitaslop_transpiler::abi::REG_COUNT;

    #[test]
    fn sysmodule_internal_modules_dispatch_with_lifecycle() {
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0u8; 0x400];
        // Sentinel in the SceSysmoduleOpt block the WithArg calls point at.
        b[0x110..0x114].copy_from_slice(&0x5A5A_5A5Au32.to_le_bytes());
        let run = |st: &mut VitaState, b: &mut [u8], nid: u32, args: &[u32]| -> i32 {
            let mut regs = [0u32; REG_COUNT];
            regs[13] = 0x3F0;
            regs[..args.len()].copy_from_slice(args);
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let outcome = super::super::super::dispatch(0, nid, &mut ctx, st);
            assert!(
                matches!(outcome, SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            regs[0] as i32
        };
        // Published family codes (psp2/sysmodule.h).
        let invalid = 0x805A_1000u32 as i32;
        let unloaded = 0x805A_1001u32 as i32;
        // Internal ids are the published 0x800000xx table.
        let jpeg_arm = 0x8000_0003;
        let jpeg_enc_arm = 0x8000_0001;
        // Already linked in, like the public modules: loaded, unload,
        // reported unloaded, unload again, load, loaded.
        assert_eq!(run(&mut st, &mut b, 0x09A4_AF1D, &[jpeg_arm]), 0);
        assert_eq!(run(&mut st, &mut b, 0xFF20_6B19, &[jpeg_arm]), 0);
        assert_eq!(run(&mut st, &mut b, 0x09A4_AF1D, &[jpeg_arm]), unloaded);
        assert_eq!(run(&mut st, &mut b, 0xFF20_6B19, &[jpeg_arm]), 0);
        assert_eq!(run(&mut st, &mut b, 0x2399_BF45, &[jpeg_arm]), 0);
        assert_eq!(run(&mut st, &mut b, 0x09A4_AF1D, &[jpeg_arm]), 0);
        // The WithArg forms drive the same lifecycle; the option block
        // is not written (its result semantics are unpublished).
        assert_eq!(
            run(&mut st, &mut b, 0xA2F4_0C4C, &[jpeg_enc_arm, 0, 0, 0x110]),
            0
        );
        assert_eq!(run(&mut st, &mut b, 0x09A4_AF1D, &[jpeg_enc_arm]), unloaded);
        assert_eq!(
            run(
                &mut st,
                &mut b,
                0xC3C2_6339,
                &[jpeg_enc_arm, 4, 0x100, 0x110]
            ),
            0
        );
        assert_eq!(run(&mut st, &mut b, 0x09A4_AF1D, &[jpeg_enc_arm]), 0);
        assert_eq!(
            u32::from_le_bytes(b[0x110..0x114].try_into().unwrap()),
            0x5A5A_5A5A
        );
        // Table edges and the ids around the published gaps are valid.
        for id in [
            0x8000_0018,
            0x8000_001A,
            0x8000_001B,
            0x8000_001D,
            0x8000_0025,
            0x8000_0026,
            0x8000_0029,
        ] {
            assert_eq!(run(&mut st, &mut b, 0x09A4_AF1D, &[id]), 0, "{id:#x}");
        }
        // Gaps in the published table, out-of-table ids, and public ids
        // through the internal entry points are refused, with no state
        // change behind them.
        for id in [
            0,
            1,
            0x55,
            0x8000_0000,
            0x8000_0019,
            0x8000_001C,
            0x8000_002A,
        ] {
            assert_eq!(run(&mut st, &mut b, 0x09A4_AF1D, &[id]), invalid, "{id:#x}");
            assert_eq!(run(&mut st, &mut b, 0x2399_BF45, &[id]), invalid, "{id:#x}");
            assert_eq!(run(&mut st, &mut b, 0xFF20_6B19, &[id]), invalid, "{id:#x}");
            assert_eq!(
                run(&mut st, &mut b, 0xC3C2_6339, &[id, 0, 0, 0]),
                invalid,
                "{id:#x}"
            );
            assert_eq!(
                run(&mut st, &mut b, 0xA2F4_0C4C, &[id, 0, 0, 0]),
                invalid,
                "{id:#x}"
            );
        }
        // The public namespace beside it is untouched.
        assert_eq!(run(&mut st, &mut b, 0x5309_9B7A, &[1]), 0);
        assert_eq!(run(&mut st, &mut b, 0x09A4_AF1D, &[jpeg_arm]), 0);
    }
}
