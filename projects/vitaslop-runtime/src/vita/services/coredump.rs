//! SceCoredump: coredump-handler registration.

use super::*;

/// `SCE_COREDUMP_ERROR_INVALID` (`psp2/coredump.h`): invalid handler, stack size
/// or handler argument, or failure to allocate the handler stack.
const SCE_COREDUMP_ERROR_INVALID: i32 = 0x800A_0000u32 as i32;

/// `SCE_COREDUMP_ERROR_NO_HANDLER` (`psp2/coredump.h`): no handler is registered.
const SCE_COREDUMP_ERROR_NO_HANDLER: i32 = 0x800A_0001u32 as i32;

/// `SCE_COREDUMP_ERROR_ALREADY_REGISTERED` (`psp2/coredump.h`): a handler is
/// already registered for this process.
const SCE_COREDUMP_ERROR_ALREADY_REGISTERED: i32 = 0x800A_0002u32 as i32;

/// `SCE_COREDUMP_ERROR_NO_USER_DATA` (`psp2/coredump_nounlink.h`): no user-data
/// capture is active.
const SCE_COREDUMP_ERROR_NO_USER_DATA: i32 = 0x800A_0003u32 as i32;

/// Smallest stack the handler thread may be given (`psp2/coredump.h`).
const COREDUMP_HANDLER_MIN_STACK: u32 = 0x1000;

/// int sceCoredumpRegisterCoredumpHandler(SceCoredumpHandler handler,
///     SceSize stack_size, void *handler_arg)
///
/// Register the callback that appends application data to a coredump. The
/// handler runs on a dedicated user thread with the requested stack; FW 3.60
/// waits up to three seconds for it, the target is suspended while it runs, and
/// the callback must not issue ordinary system calls.
///
/// The handler is recorded, not run: a coredump is a crash path, and this engine
/// takes none. What the title can observe - the registration itself, the
/// double-register refusal, the unregister - is all modelled. A non-NULL
/// `handler_arg` is probed for exactly 4 readable bytes at registration time, as
/// the header documents; an unreadable one refuses the registration.
#[hostcall]
pub(in crate::vita) fn register_coredump_handler(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    handler: Ptr,
    stack_size: u32,
    handler_arg: Ptr,
) -> i32 {
    if handler.is_null()
        || stack_size < COREDUMP_HANDLER_MIN_STACK
        || (!handler_arg.is_null() && ctx.read_bytes(handler_arg.addr(), 4).len() != 4)
    {
        SCE_COREDUMP_ERROR_INVALID
    } else if st.coredump_handler.is_some() {
        SCE_COREDUMP_ERROR_ALREADY_REGISTERED
    } else {
        st.coredump_handler = Some((handler.addr(), stack_size, handler_arg.addr()));
        0
    }
}

/// int sceCoredumpUnregisterCoredumpHandler(void)
///
/// Drop the registered handler. With nothing registered the call reports so
/// rather than succeeding: a title that unregisters twice is told the second
/// time, as on hardware.
#[hostcall]
pub(in crate::vita) fn unregister_coredump_handler(st: &mut VitaState) -> i32 {
    if st.coredump_handler.take().is_some() {
        0
    } else {
        SCE_COREDUMP_ERROR_NO_HANDLER
    }
}

/// int sceCoredumpWriteUserData(const void *data, SceSize size)
///
/// Append bytes to the current coredump's user-data section, from inside a
/// `SceCoredumpHandler`. All calls by one handler share a 0x4000-byte buffer, and
/// a call that does not fit appends only what fits.
///
/// No coredump path ever runs here, so no user-data capture is ever active, and
/// this always reports that - the header's own error for the case. Returning a
/// byte count would claim bytes were appended to a dump that was never taken.
/// The arguments are not even read: with no capture there is nothing to append
/// to, whatever they point at.
#[hostcall]
pub(in crate::vita) fn write_user_data(_st: &mut VitaState) -> i32 {
    SCE_COREDUMP_ERROR_NO_USER_DATA
}

// --- SceNp: the offline account surface ---------------------------------------
//
// There is no PSN account and no network here, and the ONE thing every call below has
// in common is that pretending otherwise is worse than refusing: a title handed a
// fabricated ticket, friend list or entitlement acts on it - it unlocks content, or it
// waits for a session that will never arrive. Every call therefore reports the same
// truth the console reports to a signed-out user, which is a path titles do handle.

#[cfg(test)]
mod coredump_tests {
    //! The coredump registration through the real dispatch: argument validation,
    //! the double-register refusal, the unregister round-trip, and the user-data
    //! append reporting that no capture is ever active.
    use crate::host_calls::{GuestCtx, VitaState};
    use crate::nid::coredump as cd;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use vitaslop_transpiler::abi::REG_COUNT;

    fn call(st: &mut VitaState, bytes: &mut [u8], lib: u32, nid: u32, args: &[u32]) -> i32 {
        let mut regs = [0u32; REG_COUNT];
        regs[..args.len()].copy_from_slice(args);
        let mut vfp = [0u32; VFP_ARG_COUNT];
        let mut mem = SliceMemory(bytes);
        let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
        crate::vita::dispatch(lib, nid, &mut ctx, st);
        regs[0] as i32
    }

    #[test]
    fn register_unregister_round_trip() {
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0u8; 0x400];
        let lib = 0xA143_A77F;
        assert_eq!(
            call(&mut st, &mut b, lib, cd::REGISTER_COREDUMP_HANDLER, &[0, 0x1000, 0]),
            super::SCE_COREDUMP_ERROR_INVALID,
            "null handler"
        );
        assert_eq!(
            call(
                &mut st,
                &mut b,
                lib,
                cd::REGISTER_COREDUMP_HANDLER,
                &[0x8100_1001, 0x800, 0]
            ),
            super::SCE_COREDUMP_ERROR_INVALID,
            "stack below the minimum"
        );
        assert_eq!(
            call(
                &mut st,
                &mut b,
                lib,
                cd::REGISTER_COREDUMP_HANDLER,
                &[0x8100_1001, 0x1000, 0x400]
            ),
            super::SCE_COREDUMP_ERROR_INVALID,
            "handler_arg past the end of memory"
        );
        assert_eq!(
            call(
                &mut st,
                &mut b,
                lib,
                cd::REGISTER_COREDUMP_HANDLER,
                &[0x8100_1001, 0x1000, 0]
            ),
            0
        );
        assert_eq!(
            call(
                &mut st,
                &mut b,
                lib,
                cd::REGISTER_COREDUMP_HANDLER,
                &[0x8100_1001, 0x1000, 0]
            ),
            super::SCE_COREDUMP_ERROR_ALREADY_REGISTERED
        );
        assert_eq!(
            call(&mut st, &mut b, 0x2646_E9D8, cd::WRITE_USER_DATA, &[0x100, 4]),
            super::SCE_COREDUMP_ERROR_NO_USER_DATA,
            "no capture is ever active"
        );
        assert_eq!(
            call(&mut st, &mut b, lib, cd::UNREGISTER_COREDUMP_HANDLER, &[]),
            0
        );
        assert_eq!(
            call(&mut st, &mut b, lib, cd::UNREGISTER_COREDUMP_HANDLER, &[]),
            super::SCE_COREDUMP_ERROR_NO_HANDLER
        );
    }
}
