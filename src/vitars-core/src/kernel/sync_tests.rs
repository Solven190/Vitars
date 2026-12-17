use super::*;

#[cfg(test)]
mod zero_timeout_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{REG_COUNT, SP};
    use crate::{SliceMemory, VFP_ARG_COUNT};

    /// A preemptive state and a guest image, with the registers a call arrives with.
    fn with<R>(f: impl FnOnce(&mut GuestCtx, &mut VitaState) -> R) -> R {
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        st.set_preemptive(true);
        st.set_current(1);
        let mut regs = [0u32; REG_COUNT];
        let mut vfp = [0u32; VFP_ARG_COUNT];
        let mut bytes = vec![0u8; 0x4000];
        let mut mem = SliceMemory(&mut bytes);
        let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
        f(&mut ctx, &mut st)
    }

    /// Guest address of the `SceUInt32` a polling caller points `pTimeout` at.
    const TIMEOUT_PTR: u32 = 0x900;
    /// Guest address of `sceKernelWaitEventFlag`'s `outBits`.
    const OUT_PTR: u32 = 0x910;
    /// A stack pointer for the one call whose `pTimeout` is a STACK argument.
    const SP_ADDR: u32 = 0xA00;

    #[test]
    fn a_mutex_count_below_one_is_refused_without_taking_it() {
        with(|ctx, st| {
            let id = st.create_mutex(ctx, "m", 0, 0);
            for count in [0u32, (-1i32) as u32] {
                ctx.regs[0] = id as u32;
                ctx.regs[1] = count;
                ctx.regs[2] = 0;
                assert!(matches!(lock_mutex(ctx, st, false), SvcOutcome::Continue));
                assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_ILLEGAL_COUNT);
            }
            assert_eq!(
                st.mutex_info(ctx, id).expect("a live mutex").3,
                0,
                "a refused count takes no level"
            );
            // An unknown id still reports itself first.
            ctx.regs[0] = (id + 0x1000) as u32;
            ctx.regs[1] = 0;
            assert!(matches!(lock_mutex(ctx, st, false), SvcOutcome::Continue));
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_MUTEX_ID);
        });
        // A fresh context per call, as dispatch builds one: the hostcall
        // marshalling cursor is per-call state.
        for count in [0u32, (-1i32) as u32] {
            with(|ctx, st| {
                let id = st.create_mutex(ctx, "m", 0, 0);
                ctx.regs[0] = id as u32;
                ctx.regs[1] = count;
                unlock_mutex(ctx, st);
                assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_ILLEGAL_COUNT);
            });
        }
    }

    #[test]
    fn a_mutex_init_count_the_kernel_refuses_creates_nothing() {
        for (attr, init) in [(0u32, -1i32), (0, 2)] {
            with(|ctx, st| {
                ctx.regs[0] = 0; // no name
                ctx.regs[1] = attr;
                ctx.regs[2] = init as u32;
                ctx.regs[3] = 0;
                create_mutex(ctx, st);
                assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_ILLEGAL_COUNT);
            });
        }
        // The same depth with the recursive attribute is a held mutex.
        with(|ctx, st| {
            st.set_current(1);
            ctx.regs[0] = 0;
            ctx.regs[1] = SCE_KERNEL_MUTEX_ATTR_RECURSIVE;
            ctx.regs[2] = 2;
            ctx.regs[3] = 0;
            create_mutex(ctx, st);
            let id = ctx.regs[0] as i32;
            assert!(id > 0, "created, got {id:#x}");
            assert_eq!(
                st.mutex_info(ctx, id).map(|info| (info.2, info.3, info.4)),
                Some((2, 2, 1))
            );
        });
        // Single-thread model: ownership is not tracked, so the depth is
        // recorded but not seeded - it must not freeze in the info report.
        with(|ctx, st| {
            st.set_preemptive(false);
            ctx.regs[0] = 0;
            ctx.regs[1] = 0;
            ctx.regs[2] = 1;
            ctx.regs[3] = 0;
            create_mutex(ctx, st);
            let id = ctx.regs[0] as i32;
            assert!(id > 0, "created, got {id:#x}");
            assert_eq!(
                st.mutex_info(ctx, id).map(|info| (info.2, info.3, info.4)),
                Some((1, 0, 0))
            );
        });
    }

    #[test]
    fn recursive_attribute_is_enforced_for_mutexes() {
        with(|ctx, st| {
            let id = st.create_mutex(ctx, "m", 0, 0);
            ctx.regs[0] = id as u32;
            ctx.regs[1] = 2;
            ctx.regs[2] = 0;
            assert!(matches!(lock_mutex(ctx, st, false), SvcOutcome::Continue));
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_ILLEGAL_COUNT);
            ctx.regs[0] = id as u32;
            ctx.regs[1] = 1;
            ctx.regs[2] = 0;
            assert!(matches!(lock_mutex(ctx, st, false), SvcOutcome::Continue));
            assert_eq!(ctx.regs[0], 0);
            ctx.regs[0] = id as u32;
            ctx.regs[1] = 1;
            ctx.regs[2] = 0;
            assert!(matches!(lock_mutex(ctx, st, false), SvcOutcome::Continue));
            assert_eq!(ctx.regs[0], 0x8002_8142, "MUTEX_RECURSIVE");
            assert_eq!(st.mutex_info(ctx, id).expect("live").3, 1);
            ctx.regs[0] = id as u32;
            ctx.regs[1] = 1;
            assert!(matches!(lock_mutex(ctx, st, true), SvcOutcome::Continue));
            assert_eq!(ctx.regs[0], 0x8002_8142);
        });
        with(|ctx, st| {
            let id = st.create_mutex(ctx, "m", 0, 0);
            ctx.regs[0] = id as u32;
            ctx.regs[1] = 1;
            ctx.regs[2] = 0;
            assert!(matches!(lock_mutex(ctx, st, false), SvcOutcome::Continue));
            assert_eq!(ctx.regs[0], 0);
            ctx.regs[0] = id as u32;
            ctx.regs[1] = 2;
            unlock_mutex(ctx, st);
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_ILLEGAL_COUNT);
            assert_eq!(st.mutex_info(ctx, id).expect("live").3, 1);
        });
        with(|ctx, st| {
            let id = st.create_mutex(ctx, "m", SCE_KERNEL_MUTEX_ATTR_RECURSIVE, 0);
            ctx.regs[0] = id as u32;
            ctx.regs[1] = 2;
            ctx.regs[2] = 0;
            assert!(matches!(lock_mutex(ctx, st, false), SvcOutcome::Continue));
            assert_eq!(ctx.regs[0], 0);
            assert_eq!(st.mutex_info(ctx, id).expect("live").3, 2);
        });
    }

    /// THE WHOLE POINT. A POINTER TO ZERO IS NOT A NULL POINTER.
    ///
    /// Null `pTimeout` means "park until signalled"; a pointer to the value 0 means "do not
    /// wait at all". This engine read a zero as infinite and parked every polling caller
    /// forever - MEASURED as a retail sports title's `LoopSimulation` polling an asset
    /// manager's semaphore through `EA::Thread::Semaphore::Wait(kTimeoutImmediate)` and never
    /// coming back.
    ///
    /// Asserted on the OUTCOME and the return value, not on a log line: a diagnostic can be
    /// right while the behaviour is wrong, and it is the `SvcOutcome::Block` that is the park.
    #[test]
    fn a_semaphore_poll_times_out_and_does_not_park() {
        with(|ctx, st| {
            let id = st.create_sema("poll", 0, 0, 1);
            ctx.write_u32(TIMEOUT_PTR, 0);
            ctx.regs[0] = id as u32;
            ctx.regs[1] = 1;
            ctx.regs[2] = TIMEOUT_PTR;
            let out = wait_sema(ctx, st, false);
            assert!(matches!(out, SvcOutcome::Continue), "a poll must NOT park");
            assert_eq!(
                ctx.regs[0], SCE_KERNEL_ERROR_WAIT_TIMEOUT,
                "and must say why"
            );

            // The count being available is still a plain success through the same path.
            st.sema_signal(id, 1);
            ctx.regs[0] = id as u32;
            ctx.regs[1] = 1;
            ctx.regs[2] = TIMEOUT_PTR;
            assert!(matches!(wait_sema(ctx, st, false), SvcOutcome::Continue));
            assert_eq!(ctx.regs[0], 0, "an available count is taken, not refused");
        });
    }

    #[test]
    fn an_illegal_semaphore_wait_count_is_refused_without_taking_it() {
        with(|ctx, st| {
            let id = st.create_sema("counts", 0, 1, 2);
            for signal in [0i32, -1, 3] {
                ctx.write_u32(TIMEOUT_PTR, 123);
                ctx.regs[0] = id as u32;
                ctx.regs[1] = signal as u32;
                ctx.regs[2] = TIMEOUT_PTR;
                assert!(matches!(wait_sema(ctx, st, false), SvcOutcome::Continue));
                assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_ILLEGAL_COUNT);
                assert_eq!(ctx.read_u32(TIMEOUT_PTR), 123, "timeout untouched");
                assert_eq!(st.sema_info(id).map(|i| i.3), Some(1), "count untouched");
            }
        });
        // The poll form refuses the same counts. One hostcall per `with`:
        // the argument cursor is per-call in production.
        for signal in [0i32, -1, 3] {
            with(|ctx, st| {
                let id = st.create_sema("counts", 0, 1, 2);
                ctx.regs[0] = id as u32;
                ctx.regs[1] = signal as u32;
                poll_sema(ctx, st);
                assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_ILLEGAL_COUNT);
                assert_eq!(st.sema_info(id).map(|i| i.3), Some(1), "count untouched");
            });
        }
        with(|ctx, st| {
            let id = st.create_sema("counts", 0, 1, 2);
            // The CB spelling validates before any callback delivery or park.
            ctx.regs[0] = id as u32;
            ctx.regs[1] = 0;
            ctx.regs[2] = 0;
            assert!(matches!(wait_sema(ctx, st, true), SvcOutcome::Continue));
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_ILLEGAL_COUNT);
            // An unknown id is still the unknown-id error, not the count error.
            ctx.regs[0] = 0x1234;
            ctx.regs[1] = 0;
            ctx.regs[2] = 0;
            assert!(matches!(wait_sema(ctx, st, false), SvcOutcome::Continue));
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_SEMA_ID);
            // The single-thread model refuses the same calls the same way.
            st.set_preemptive(false);
            ctx.regs[0] = 0x1234;
            ctx.regs[1] = 0;
            ctx.regs[2] = 0;
            assert!(matches!(wait_sema(ctx, st, false), SvcOutcome::Continue));
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_SEMA_ID);
            ctx.regs[0] = id as u32;
            ctx.regs[1] = u32::MAX;
            ctx.regs[2] = 0;
            assert!(matches!(wait_sema(ctx, st, false), SvcOutcome::Continue));
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_ILLEGAL_COUNT);
            assert_eq!(st.sema_info(id).map(|i| i.3), Some(1), "count untouched");
            // A count equal to the maximum is legal: it waits, it is not refused.
            st.set_preemptive(true);
            ctx.write_u32(TIMEOUT_PTR, 0);
            ctx.regs[0] = id as u32;
            ctx.regs[1] = 2;
            ctx.regs[2] = TIMEOUT_PTR;
            assert!(matches!(wait_sema(ctx, st, false), SvcOutcome::Continue));
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_WAIT_TIMEOUT);
        });
        // An opened alias names the same maximum; its illegal count is refused.
        with(|ctx, st| {
            let id = st.create_sema("counts", 0x80, 1, 2);
            let alias = st.open_sema("counts").expect("an openable sema");
            ctx.regs[0] = alias as u32;
            ctx.regs[1] = 3;
            ctx.regs[2] = 0;
            assert!(matches!(wait_sema(ctx, st, false), SvcOutcome::Continue));
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_ILLEGAL_COUNT);
            assert_eq!(st.sema_info(id).map(|i| i.3), Some(1), "count untouched");
        });
    }

    /// The NEGATIVE CONTROL for all four, and the reason the fix is an `Option` rather than a
    /// second comparison against 0: a null `pTimeout` must still park forever. Without this
    /// the fix could pass its own tests by never blocking at all.
    #[test]
    fn a_null_timeout_still_parks_forever() {
        with(|ctx, st| {
            let id = st.create_sema("wait", 0, 0, 1);
            ctx.regs[0] = id as u32;
            ctx.regs[1] = 1;
            ctx.regs[2] = 0; // NULL - wait forever
            assert!(
                matches!(wait_sema(ctx, st, false), SvcOutcome::Block),
                "null still parks"
            );
        });
    }

    /// Signalling a cond that does not exist is refused, in every variant -
    /// never-created and deleted alike - while a live cond signals fine.
    #[test]
    fn signalling_an_unknown_cond_is_refused() {
        with(|ctx, st| {
            // The refusal is not gated on the preemptive model.
            st.set_preemptive(false);
            ctx.regs[0] = 0x1234;
            signal_cond(ctx, st, false);
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_COND_ID);
            st.set_preemptive(true);
            for all in [false, true] {
                ctx.regs[0] = 0x1234;
                signal_cond(ctx, st, all);
                assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_COND_ID);
            }
            ctx.regs[0] = 0x1234;
            ctx.regs[1] = 2;
            signal_cond_to(ctx, st);
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_COND_ID);

            let mutex = st.create_mutex(ctx, "m", 0, 0);
            let id = st.create_cond("", 0, mutex);
            ctx.regs[0] = id as u32;
            signal_cond(ctx, st, false);
            assert_eq!(ctx.regs[0], 0, "a live cond signals fine");
            ctx.regs[0] = id as u32;
            ctx.regs[1] = 2;
            signal_cond_to(ctx, st);
            assert_eq!(ctx.regs[0], 0, "a live cond signals to a non-waiter fine");

            ctx.regs[0] = id as u32;
            delete_cond(ctx, st);
            assert_eq!(ctx.regs[0], 0);
            ctx.regs[0] = id as u32;
            signal_cond(ctx, st, true);
            assert_eq!(
                ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_COND_ID,
                "a deleted cond is unknown again"
            );
        });
    }

    /// Setting or clearing an event flag that does not exist is refused, as
    /// info and delete already do; the wait keeps its degenerate-model
    /// answer. One hostcall per `with`:
    /// the argument cursor is per-call in production and does not reset here.
    #[test]
    fn setting_an_unknown_event_flag_is_refused() {
        with(|ctx, st| {
            st.set_preemptive(false);
            ctx.regs[0] = 0x1234;
            ctx.regs[1] = 1;
            set_event_flag(ctx, st);
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_EVF_ID);
        });
        with(|ctx, st| {
            ctx.regs[0] = 0x1234;
            ctx.regs[1] = 0;
            clear_event_flag(ctx, st);
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_EVF_ID);
        });
        with(|ctx, st| {
            let id = st.create_event_flag(0);
            ctx.regs[0] = id as u32;
            ctx.regs[1] = 1;
            set_event_flag(ctx, st);
            assert_eq!(ctx.regs[0], 0, "a live flag sets fine");
            assert_eq!(st.event_pattern(id), 1);
        });
        with(|ctx, st| {
            let id = st.create_event_flag(1);
            ctx.regs[0] = id as u32;
            ctx.regs[1] = 0;
            clear_event_flag(ctx, st);
            assert_eq!(ctx.regs[0], 0, "a live flag clears fine");
            assert_eq!(st.event_pattern(id), 0);
        });
        with(|ctx, st| {
            let id = st.create_event_flag(0);
            assert!(st.delete_event_flag(id));
            ctx.regs[0] = id as u32;
            ctx.regs[1] = 1;
            set_event_flag(ctx, st);
            assert_eq!(
                ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_EVF_ID,
                "a deleted flag is unknown again"
            );
        });
    }

    /// Polling an event flag that does not exist is refused in both models,
    /// not answered `EVF_COND` or degenerate success; a live flag keeps both
    /// of its answers. One hostcall per `with`.
    #[test]
    fn polling_an_unknown_event_flag_is_refused() {
        for preemptive in [true, false] {
            with(|ctx, st| {
                st.set_preemptive(preemptive);
                ctx.write_u32(OUT_PTR, 0xdead_beef);
                ctx.regs[0] = 0x1234;
                ctx.regs[1] = 1;
                ctx.regs[2] = 0;
                ctx.regs[3] = OUT_PTR;
                poll_event_flag(ctx, st);
                assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_EVF_ID);
                assert_eq!(ctx.read_u32(OUT_PTR), 0xdead_beef, "no pattern written");
            });
        }
        with(|ctx, st| {
            let id = st.create_event_flag(0b1010);
            ctx.write_u32(OUT_PTR, 0xdead_beef);
            ctx.regs[0] = id as u32;
            ctx.regs[1] = 1;
            ctx.regs[2] = 0;
            ctx.regs[3] = OUT_PTR;
            poll_event_flag(ctx, st);
            assert_eq!(
                ctx.regs[0], SCE_KERNEL_ERROR_EVF_COND,
                "a live unsatisfied flag still reports its condition"
            );
            assert_eq!(ctx.read_u32(OUT_PTR), 0b1010, "failed poll reports current pattern");
        });
        with(|ctx, st| {
            let id = st.create_event_flag(1);
            ctx.regs[0] = id as u32;
            ctx.regs[1] = 1;
            ctx.regs[2] = 0;
            ctx.regs[3] = OUT_PTR;
            poll_event_flag(ctx, st);
            assert_eq!(ctx.regs[0], 0, "a live satisfied flag polls fine");
            assert_eq!(ctx.read_u32(OUT_PTR), 1);
        });
        with(|ctx, st| {
            st.set_preemptive(false);
            let id = st.create_event_flag(1);
            ctx.regs[0] = id as u32;
            ctx.regs[1] = 1;
            ctx.regs[2] = 0;
            ctx.regs[3] = OUT_PTR;
            poll_event_flag(ctx, st);
            assert_eq!(ctx.regs[0], 0, "the degenerate live answer is unchanged");
            assert_eq!(ctx.read_u32(OUT_PTR), 1);
        });
        with(|ctx, st| {
            let id = st.create_event_flag(0);
            assert!(st.delete_event_flag(id));
            ctx.regs[0] = id as u32;
            ctx.regs[1] = 1;
            ctx.regs[2] = 0;
            ctx.regs[3] = OUT_PTR;
            poll_event_flag(ctx, st);
            assert_eq!(
                ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_EVF_ID,
                "a deleted flag is unknown again"
            );
        });
    }

    /// A simple event shares the pattern storage but is its own UID kind:
    /// every event-flag entry point refuses it (as cancel and close already
    /// did), leaving it live and untouched for its own family. The reverse
    /// already held and is pinned here too. One hostcall per `with`.
    #[test]
    fn event_flag_apis_refuse_a_simple_event_uid() {
        with(|ctx, st| {
            let id = st.create_simple_event(0, 0b0010);
            ctx.regs[0] = id as u32;
            ctx.regs[1] = 0b0100;
            set_event_flag(ctx, st);
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_EVF_ID);
            assert_eq!(st.event_pattern(id), 0b0010, "pattern untouched");
        });
        with(|ctx, st| {
            let id = st.create_simple_event(0, 0b0010);
            ctx.regs[0] = id as u32;
            ctx.regs[1] = 0;
            clear_event_flag(ctx, st);
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_EVF_ID);
            assert_eq!(st.event_pattern(id), 0b0010, "pattern untouched");
        });
        for preemptive in [true, false] {
            with(|ctx, st| {
                st.set_preemptive(preemptive);
                let id = st.create_simple_event(0, 0b0010);
                ctx.write_u32(OUT_PTR, 0xdead_beef);
                ctx.regs[0] = id as u32;
                ctx.regs[1] = 0b0010;
                ctx.regs[2] = 0;
                ctx.regs[3] = OUT_PTR;
                poll_event_flag(ctx, st);
                assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_EVF_ID);
                assert_eq!(ctx.read_u32(OUT_PTR), 0xdead_beef, "no pattern written");
            });
            with(|ctx, st| {
                st.set_preemptive(preemptive);
                let id = st.create_simple_event(0, 0b0010);
                ctx.write_u32(OUT_PTR, 0xdead_beef);
                ctx.regs[0] = id as u32;
                ctx.regs[1] = 0b0010;
                ctx.regs[2] = 0;
                ctx.regs[3] = OUT_PTR;
                assert!(matches!(
                    wait_event_flag(ctx, st, false),
                    SvcOutcome::Continue
                ));
                assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_EVF_ID);
                assert_eq!(ctx.read_u32(OUT_PTR), 0xdead_beef, "no pattern written");
            });
        }
        // A timer is refused too, creator and opened UID alike, in both
        // models; the opened UID has no pattern record of its own.
        for preemptive in [true, false] {
            with(|ctx, st| {
                st.set_preemptive(preemptive);
                let timer = st.create_timer("t", 0x80);
                let alias = st.open_timer("t").expect("an openable timer");
                for id in [timer, alias] {
                    ctx.write_u32(OUT_PTR, 0xdead_beef);
                    ctx.regs[0] = id as u32;
                    ctx.regs[1] = 0b0010;
                    ctx.regs[2] = 0;
                    ctx.regs[3] = OUT_PTR;
                    assert!(matches!(
                        wait_event_flag(ctx, st, false),
                        SvcOutcome::Continue
                    ));
                    assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_EVF_ID);
                    assert_eq!(ctx.read_u32(OUT_PTR), 0xdead_beef, "no pattern written");
                }
            });
        }
        with(|ctx, st| {
            let id = st.create_simple_event(0, 0b0010);
            ctx.write_u32(OUT_PTR, 0x38);
            ctx.regs[0] = id as u32;
            ctx.regs[1] = OUT_PTR;
            assert!(matches!(get_event_flag_info(ctx, st), SvcOutcome::Continue));
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_EVF_ID);
        });
        with(|_ctx, st| {
            let id = st.create_simple_event(0, 0b0010);
            assert!(!st.delete_event_flag(id), "delete refuses the wrong kind");
            assert!(st.simple_event_mode(id).is_some(), "still live");
            assert_eq!(st.event_pattern(id), 0b0010, "pattern untouched");
            assert!(st.delete_simple_event_releasing_waiters(id));
        });
        // Open-by-name does not cross kinds either: a named simple event is
        // not an openable event flag.
        with(|_ctx, st| {
            let id = st.create_simple_event(0, 0);
            st.name_event_flag(id, "shared");
            assert_eq!(st.open_event_flag("shared"), None);
            assert!(st.simple_event_mode(id).is_some(), "still live");
        });
        // Reverse: an event flag is refused by the simple-event family.
        with(|ctx, st| {
            let id = st.create_event_flag(0b0010);
            ctx.regs[0] = id as u32;
            ctx.regs[1] = 0b0010;
            ctx.regs[2] = 0;
            ctx.regs[3] = 0;
            set_event(ctx, st);
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_EVF_ID);
            assert_eq!(st.event_pattern(id), 0b0010, "pattern untouched");
        });
        with(|ctx, st| {
            let id = st.create_event_flag(0b0010);
            ctx.regs[0] = id as u32;
            delete_simple_event(ctx, st);
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_EVF_ID);
            assert!(st.evf_exists(id), "still live");
        });
    }

    /// Cancelling an event flag releases its parked waiters with WAIT_CANCEL
    /// and sets the pattern; refusals write nothing.
    #[test]
    fn cancelling_an_event_flag_releases_waiters_and_sets_the_pattern() {
        // First call through dispatch with the raw NID: unhandled before this batch.
        with(|ctx, st| {
            let id = st.create_event_flag(0b0001);
            st.set_current(2);
            st.evf_block(id, 0b0010, 0, 0x1100, 0, 0, false);
            st.set_current(3);
            st.evf_block(id, 0b0100, 0, 0x1110, 0, 0, false);
            st.set_current(9);
            ctx.write_u32(OUT_PTR, 42);
            ctx.regs[0] = id as u32;
            ctx.regs[1] = 0b1000;
            ctx.regs[2] = OUT_PTR;
            assert!(matches!(
                super::super::super::dispatch(0, 0x2A12_D9B7, ctx, st),
                SvcOutcome::Continue
            ));
            assert_eq!(ctx.regs[0], 0);
            assert_eq!(ctx.read_u32(OUT_PTR), 2, "both waiters reported");
            assert_eq!(st.take_wakes(), vec![2, 3]);
            assert_eq!(st.take_resume_code(2), Some(0x8002_8007), "WAIT_CANCEL");
            assert_eq!(st.take_resume_code(3), Some(0x8002_8007), "WAIT_CANCEL");
            assert_eq!(st.event_pattern(id), 0b1000, "the pattern is replaced");
            let writes = st.take_stat_writes();
            assert!(writes.contains(&(0x1100, 0b1000)), "cancel outBits is the set pattern");
            assert!(writes.contains(&(0x1110, 0b1000)), "each waiter gets the set pattern");
        });
        // The count pointer is optional, and a flag with no waiters reports none.
        with(|ctx, st| {
            let id = st.create_event_flag(0);
            ctx.regs[0] = id as u32;
            ctx.regs[1] = 0b0110;
            ctx.regs[2] = 0;
            cancel_event_flag(ctx, st);
            assert_eq!(ctx.regs[0], 0);
            assert_eq!(st.event_pattern(id), 0b0110);
        });
        // Unknown, wrong-family, simple-event and deleted ids are refused.
        with(|ctx, st| {
            ctx.write_u32(OUT_PTR, 42);
            ctx.regs[0] = 0x7777;
            ctx.regs[1] = 1;
            ctx.regs[2] = OUT_PTR;
            cancel_event_flag(ctx, st);
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_EVF_ID);
            assert_eq!(ctx.read_u32(OUT_PTR), 42, "refusal writes nothing");
        });
        with(|ctx, st| {
            let sema = st.create_sema("s", 0, 0, 1);
            ctx.write_u32(OUT_PTR, 42);
            ctx.regs[0] = sema as u32;
            ctx.regs[1] = 1;
            ctx.regs[2] = OUT_PTR;
            cancel_event_flag(ctx, st);
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_EVF_ID);
            assert_eq!(ctx.read_u32(OUT_PTR), 42, "refusal writes nothing");
        });
        with(|ctx, st| {
            let id = st.create_simple_event(0, 0);
            ctx.write_u32(OUT_PTR, 42);
            ctx.regs[0] = id as u32;
            ctx.regs[1] = 1;
            ctx.regs[2] = OUT_PTR;
            cancel_event_flag(ctx, st);
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_EVF_ID);
            assert_eq!(ctx.read_u32(OUT_PTR), 42, "refusal writes nothing");
            assert_eq!(st.event_pattern(id), 0, "the simple event is untouched");
        });
        with(|ctx, st| {
            let id = st.create_event_flag(0);
            assert!(st.delete_event_flag(id));
            ctx.write_u32(OUT_PTR, 42);
            ctx.regs[0] = id as u32;
            ctx.regs[1] = 1;
            ctx.regs[2] = OUT_PTR;
            cancel_event_flag(ctx, st);
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_EVF_ID);
            assert_eq!(ctx.read_u32(OUT_PTR), 42, "refusal writes nothing");
        });
    }

    /// Cancelling a semaphore releases its parked waiters with WAIT_CANCEL,
    /// not success, and resets the count without consuming it for them.
    #[test]
    fn cancelling_a_semaphore_releases_waiters_with_wait_cancel() {
        with(|ctx, st| {
            let id = st.create_sema("s", 0, 1, 4);
            st.set_current(2);
            st.sema_block_callback(id, 3, Some(st.now_us() + 5_000), false, 0x1100);
            st.set_current(3);
            st.sema_block(id, 2, 0);
            st.set_current(9);
            ctx.write_u32(OUT_PTR, 42);
            ctx.regs[0] = id as u32;
            ctx.regs[1] = 2;
            ctx.regs[2] = OUT_PTR;
            cancel_sema(ctx, st);
            assert_eq!(ctx.regs[0], 0);
            assert_eq!(ctx.read_u32(OUT_PTR), 2, "both waiters reported");
            assert_eq!(st.take_wakes(), vec![2, 3]);
            assert_eq!(st.take_resume_code(2), Some(0x8002_8007), "WAIT_CANCEL");
            assert_eq!(st.take_resume_code(3), Some(0x8002_8007), "WAIT_CANCEL");
            assert_eq!(
                st.sema_info(id).expect("a live semaphore").3,
                2,
                "the set count stands"
            );
            assert!(
                st.take_stat_writes().contains(&(0x1100, 5_000)),
                "remaining timeout written on cancel"
            );
        });
        // A negative set count restores the initial count.
        with(|ctx, st| {
            let id = st.create_sema("s", 0, 3, 4);
            st.set_current(2);
            st.sema_block(id, 4, 0);
            st.set_current(9);
            ctx.regs[0] = id as u32;
            ctx.regs[1] = u32::MAX;
            ctx.regs[2] = 0;
            cancel_sema(ctx, st);
            assert_eq!(ctx.regs[0], 0);
            assert_eq!(st.take_resume_code(2), Some(0x8002_8007), "WAIT_CANCEL");
            assert_eq!(st.sema_info(id).expect("a live semaphore").3, 3);
        });
    }

    /// Cancelling a semaphore sets its count; an id that names no semaphore is
    /// refused with the semaphore family's unknown-id error and writes nothing.
    #[test]
    fn cancelling_a_semaphore_refuses_ids_that_name_no_semaphore() {
        // A live semaphore still cancels and reports no waiters.
        with(|ctx, st| {
            let id = st.create_sema("s", 0, 0, 2);
            ctx.write_u32(OUT_PTR, 42);
            ctx.regs[0] = id as u32;
            ctx.regs[1] = 1;
            ctx.regs[2] = OUT_PTR;
            cancel_sema(ctx, st);
            assert_eq!(ctx.regs[0], 0);
            assert_eq!(ctx.read_u32(OUT_PTR), 0, "no waiters reported");
            assert_eq!(st.sema_info(id).expect("a live semaphore").3, 1);
        });
        // Unknown, wrong-family and deleted ids report the semaphore error.
        with(|ctx, st| {
            ctx.write_u32(OUT_PTR, 42);
            ctx.regs[0] = 0x7777;
            ctx.regs[1] = 1;
            ctx.regs[2] = OUT_PTR;
            cancel_sema(ctx, st);
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_SEMA_ID);
            assert_eq!(ctx.read_u32(OUT_PTR), 42, "refusal writes nothing");
        });
        with(|ctx, st| {
            let timer = st.create_timer("t", 0);
            ctx.write_u32(OUT_PTR, 42);
            ctx.regs[0] = timer as u32;
            ctx.regs[1] = 1;
            ctx.regs[2] = OUT_PTR;
            cancel_sema(ctx, st);
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_SEMA_ID);
            assert_eq!(ctx.read_u32(OUT_PTR), 42, "refusal writes nothing");
            assert!(st.timer_time_us(timer).is_some(), "the timer is untouched");
        });
        with(|ctx, st| {
            let id = st.create_sema("s", 0, 0, 1);
            assert!(st.delete_sema(id));
            ctx.write_u32(OUT_PTR, 42);
            ctx.regs[0] = id as u32;
            ctx.regs[1] = 1;
            ctx.regs[2] = OUT_PTR;
            cancel_sema(ctx, st);
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_SEMA_ID);
            assert_eq!(ctx.read_u32(OUT_PTR), 42, "refusal writes nothing");
        });
    }

    /// The callback spellings of the rwlock locks take the same lock as the
    /// plain ones; ids naming no rwlock are refused with the family error.
    #[test]
    fn locking_an_rwlock_with_callbacks_takes_the_same_lock() {
        // First call through dispatch with the raw NID: unhandled before this batch.
        with(|ctx, st| {
            let id = st.create_rwlock("rw", 0);
            ctx.regs[0] = id as u32;
            ctx.regs[1] = 0;
            assert!(matches!(
                super::super::super::dispatch(0, 0x2D4A_62B7, ctx, st),
                SvcOutcome::Continue
            ));
            assert_eq!(ctx.regs[0], 0);
            assert_eq!(st.rwlock_info(id).expect("a live rwlock").2, 1);
        });
        with(|ctx, st| {
            let id = st.create_rwlock("rw", 0);
            ctx.regs[0] = id as u32;
            ctx.regs[1] = 0;
            assert!(matches!(
                super::super::super::dispatch(0, 0xA477_7082, ctx, st),
                SvcOutcome::Continue
            ));
            assert_eq!(ctx.regs[0], 0);
            let info = st.rwlock_info(id).expect("a live rwlock");
            assert_eq!((info.2, info.3), (1, 1), "the caller holds the write lock");
        });
        // Unknown, wrong-family and deleted ids report the rwlock error.
        for nid in [0x2D4A_62B7u32, 0xA477_7082] {
            with(|ctx, st| {
                ctx.regs[0] = 0x7777;
                ctx.regs[1] = 0;
                assert!(matches!(
                    super::super::super::dispatch(0, nid, ctx, st),
                    SvcOutcome::Continue
                ));
                assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_RW_LOCK_ID);
            });
            with(|ctx, st| {
                let timer = st.create_timer("t", 0);
                ctx.regs[0] = timer as u32;
                ctx.regs[1] = 0;
                assert!(matches!(
                    super::super::super::dispatch(0, nid, ctx, st),
                    SvcOutcome::Continue
                ));
                assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_RW_LOCK_ID);
                assert!(st.timer_time_us(timer).is_some(), "the timer is untouched");
            });
            with(|ctx, st| {
                let id = st.create_rwlock("rw", 0);
                assert!(st.delete_rwlock(id));
                ctx.regs[0] = id as u32;
                ctx.regs[1] = 0;
                assert!(matches!(
                    super::super::super::dispatch(0, nid, ctx, st),
                    SvcOutcome::Continue
                ));
                assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_RW_LOCK_ID);
            });
        }
    }

    /// The callback spelling of the cond wait is the same wait: a live cond
    /// polls with WAIT_TIMEOUT, unknown and deleted ids are refused.
    #[test]
    fn waiting_on_a_cond_with_callbacks_is_the_same_wait() {
        // First call through dispatch with the raw NID: unhandled before this batch.
        with(|ctx, st| {
            let mutex = st.create_mutex(ctx, "m", 0, 0);
            let id = st.create_cond("", 0, mutex);
            ctx.regs[0] = id as u32;
            ctx.regs[1] = TIMEOUT_PTR;
            assert!(matches!(
                super::super::super::dispatch(0, 0x4CE4_2CE2, ctx, st),
                SvcOutcome::Continue
            ));
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_WAIT_TIMEOUT);
        });
        with(|ctx, st| {
            ctx.regs[0] = 0x7777;
            ctx.regs[1] = 0;
            assert!(matches!(
                super::super::super::dispatch(0, 0x4CE4_2CE2, ctx, st),
                SvcOutcome::Continue
            ));
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_COND_ID);
        });
        with(|ctx, st| {
            let mutex = st.create_mutex(ctx, "m", 0, 0);
            let id = st.create_cond("", 0, mutex);
            ctx.regs[0] = id as u32;
            delete_cond(ctx, st);
            assert_eq!(ctx.regs[0], 0);
            ctx.regs[0] = id as u32;
            ctx.regs[1] = 0;
            assert!(matches!(
                super::super::super::dispatch(0, 0x4CE4_2CE2, ctx, st),
                SvcOutcome::Continue
            ));
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_COND_ID);
        });
    }

    /// Cancelling a mutex releases its parked lockers with WAIT_CANCEL and resets
    /// the lock to the caller's count; refusals write nothing and leave it untouched.
    #[test]
    fn cancelling_a_mutex_releases_waiters_and_resets_the_lock() {
        // First call through dispatch with the raw NID: unhandled before this batch.
        // A third party cancels a held, contended table mutex to a depth of one.
        with(|ctx, st| {
            st.set_mutex_table(0x2000);
            let id = st.create_mutex(ctx, "m", 0, 0);
            assert!(st.mutex_lock(ctx, id), "thread 1 holds it");
            st.set_current(2);
            assert!(!st.mutex_lock(ctx, id), "thread 2 parks on it");
            st.set_current(3);
            assert!(!st.mutex_lock(ctx, id), "thread 3 parks on it");
            st.set_current(9);
            ctx.write_u32(OUT_PTR, 42);
            ctx.regs[0] = id as u32;
            ctx.regs[1] = 1;
            ctx.regs[2] = OUT_PTR;
            assert!(matches!(
                super::super::super::dispatch(0, 0x2144_890D, ctx, st),
                SvcOutcome::Continue
            ));
            assert_eq!(ctx.regs[0], 0);
            assert_eq!(ctx.read_u32(OUT_PTR), 2, "both waiters reported");
            assert_eq!(st.take_wakes(), vec![2, 3]);
            assert_eq!(st.take_resume_code(2), Some(0x8002_8007), "WAIT_CANCEL");
            assert_eq!(st.take_resume_code(3), Some(0x8002_8007), "WAIT_CANCEL");
            let info = st.mutex_info(ctx, id).expect("a live mutex");
            assert_eq!((info.3, info.4, info.5), (1, 9, 0), "caller owns it now");
            let entry = crate::vita::kmutex::entry_addr(0x2000, id);
            assert_eq!(
                ctx.read_u32(entry + crate::vita::kmutex::off::WAITERS),
                0,
                "the table waiter count is republished"
            );
        });
        // A count at or below zero leaves the mutex free, whoever held it.
        for new_count in [0, -1] {
            with(|ctx, st| {
                let id = st.create_mutex(ctx, "m", 0, 0);
                assert!(st.mutex_lock(ctx, id));
                st.set_current(2);
                assert!(!st.mutex_lock(ctx, id));
                st.set_current(9);
                ctx.regs[0] = id as u32;
                ctx.regs[1] = new_count as u32;
                ctx.regs[2] = OUT_PTR;
                cancel_mutex(ctx, st);
                assert_eq!(ctx.regs[0], 0);
                assert_eq!(ctx.read_u32(OUT_PTR), 1);
                assert_eq!(st.take_resume_code(2), Some(0x8002_8007));
                let info = st.mutex_info(ctx, id).expect("a live mutex");
                assert_eq!((info.3, info.4, info.5), (0, 0, 0), "free, nobody waiting");
            });
        }
        // A recursive mutex resets to the deeper count; a non-recursive one refuses
        // that depth, writes nothing, and keeps its owner and waiter.
        with(|ctx, st| {
            let id = st.create_mutex(ctx, "m", SCE_KERNEL_MUTEX_ATTR_RECURSIVE, 0);
            st.set_current(9);
            ctx.regs[0] = id as u32;
            ctx.regs[1] = 2;
            ctx.regs[2] = 0; // the count pointer is optional
            cancel_mutex(ctx, st);
            assert_eq!(ctx.regs[0], 0);
            let info = st.mutex_info(ctx, id).expect("a live mutex");
            assert_eq!((info.3, info.4), (2, 9));
        });
        with(|ctx, st| {
            let id = st.create_mutex(ctx, "m", 0, 0);
            assert!(st.mutex_lock(ctx, id), "thread 1 holds it");
            st.set_current(2);
            assert!(!st.mutex_lock(ctx, id), "thread 2 parks on it");
            st.set_current(9);
            ctx.write_u32(OUT_PTR, 42);
            ctx.regs[0] = id as u32;
            ctx.regs[1] = 2;
            ctx.regs[2] = OUT_PTR;
            cancel_mutex(ctx, st);
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_ILLEGAL_COUNT);
            assert_eq!(ctx.read_u32(OUT_PTR), 42, "refusal writes nothing");
            assert!(st.take_wakes().is_empty(), "the waiter stays parked");
            let info = st.mutex_info(ctx, id).expect("a live mutex");
            assert_eq!((info.3, info.4, info.5), (1, 1, 1), "untouched");
        });
        // Unknown, wrong-family and deleted ids report the mutex family's error.
        with(|ctx, st| {
            ctx.write_u32(OUT_PTR, 42);
            ctx.regs[0] = 0x7777;
            ctx.regs[1] = 0;
            ctx.regs[2] = OUT_PTR;
            cancel_mutex(ctx, st);
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_MUTEX_ID);
            assert_eq!(ctx.read_u32(OUT_PTR), 42, "refusal writes nothing");
        });
        with(|ctx, st| {
            let sema = st.create_sema("s", 0, 0, 1);
            ctx.write_u32(OUT_PTR, 42);
            ctx.regs[0] = sema as u32;
            ctx.regs[1] = 0;
            ctx.regs[2] = OUT_PTR;
            cancel_mutex(ctx, st);
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_MUTEX_ID);
            assert_eq!(ctx.read_u32(OUT_PTR), 42, "refusal writes nothing");
            assert!(st.sema_exists(sema), "the semaphore is untouched");
        });
        with(|ctx, st| {
            let id = st.create_mutex(ctx, "m", 0, 0);
            assert!(st.delete_mutex(ctx, id));
            ctx.write_u32(OUT_PTR, 42);
            ctx.regs[0] = id as u32;
            ctx.regs[1] = 0;
            ctx.regs[2] = OUT_PTR;
            cancel_mutex(ctx, st);
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_MUTEX_ID);
            assert_eq!(ctx.read_u32(OUT_PTR), 42, "refusal writes nothing");
        });
        // Single-thread model: ownership is not tracked, so a positive count is
        // accepted and reported with no waiters, but no depth is seeded.
        with(|ctx, st| {
            st.set_preemptive(false);
            let id = st.create_mutex(ctx, "m", 0, 0);
            ctx.regs[0] = id as u32;
            ctx.regs[1] = 1;
            ctx.regs[2] = OUT_PTR;
            cancel_mutex(ctx, st);
            assert_eq!(ctx.regs[0], 0);
            assert_eq!(ctx.read_u32(OUT_PTR), 0);
            let info = st.mutex_info(ctx, id).expect("a live mutex");
            assert_eq!((info.3, info.4), (0, 0), "no frozen depth");
        });
        // A cond waiter queued re-acquiring keeps its own resume code.
        with(|ctx, st| {
            let mutex = st.create_mutex(ctx, "m", 0, 0);
            let cond = st.create_cond("", 0, mutex);
            st.set_current(2);
            assert!(st.mutex_lock(ctx, mutex));
            st.cond_wait(ctx, cond, 0);
            st.set_current(1);
            assert!(st.mutex_lock(ctx, mutex), "thread 1 takes the released mutex");
            st.cond_signal(ctx, cond, false);
            st.set_current(9);
            ctx.regs[0] = mutex as u32;
            ctx.regs[1] = 0;
            ctx.regs[2] = OUT_PTR;
            cancel_mutex(ctx, st);
            assert_eq!(ctx.regs[0], 0);
            assert_eq!(ctx.read_u32(OUT_PTR), 1);
            assert_eq!(st.take_wakes(), vec![2]);
            assert_eq!(st.take_resume_code(2), Some(0x8002_8007));
            assert_eq!(st.take_resume_code(2), None, "no stale second code");
        });
    }

    /// Cancelling a reader/writer lock releases its parked lockers with
    /// WAIT_CANCEL, split by mode, and resets the lock; a failed cancel zeroes
    /// both counts and leaves the lock untouched.
    #[test]
    fn cancelling_an_rwlock_releases_waiters_and_resets_the_lock() {
        use crate::host_calls::RwLockResult as R;
        // First call through dispatch with the raw NID: unhandled before this batch.
        // A third party cancels a read-held lock with writers and a reader parked.
        with(|ctx, st| {
            let id = st.create_rwlock("rw", 0);
            assert_eq!(st.rwlock_try(id, false), R::Done, "thread 1 reads");
            st.set_current(2);
            assert_eq!(st.rwlock_try(id, true), R::Busy);
            st.rwlock_block(id, true, None);
            st.set_current(3);
            assert_eq!(st.rwlock_try(id, false), R::Busy, "a writer is queued");
            st.rwlock_block(id, false, None);
            st.set_current(4);
            assert_eq!(st.rwlock_try(id, true), R::Busy);
            st.rwlock_block(id, true, None);
            st.set_current(9);
            ctx.write_u32(OUT_PTR, 42);
            ctx.write_u32(OUT_PTR + 4, 43);
            ctx.regs[0] = id as u32;
            ctx.regs[1] = OUT_PTR;
            ctx.regs[2] = OUT_PTR + 4;
            ctx.regs[3] = 0;
            assert!(matches!(
                super::super::super::dispatch(0, 0x190C_A94B, ctx, st),
                SvcOutcome::Continue
            ));
            assert_eq!(ctx.regs[0], 0);
            assert_eq!(ctx.read_u32(OUT_PTR), 1, "one reader released");
            assert_eq!(ctx.read_u32(OUT_PTR + 4), 2, "two writers released");
            assert_eq!(st.take_wakes(), vec![2, 4, 3], "writers first");
            for thid in [2, 3, 4] {
                assert_eq!(st.take_resume_code(thid), Some(0x8002_8007), "WAIT_CANCEL");
                assert_eq!(st.take_resume_code(thid), None, "no stale second code");
            }
            let info = st.rwlock_info(id).expect("a live rwlock");
            assert_eq!((info.2, info.3, info.4, info.5), (0, 0, 0, 0), "free");
            st.set_current(1);
            assert_eq!(st.rwlock_unlock(id, false), R::NotOwned, "holders dropped");
            st.set_current(5);
            assert_eq!(st.rwlock_try(id, true), R::Done, "a writer gets in now");
        });
        // Flag 1 leaves the caller holding the write lock, whoever held it; the
        // count pointers are optional.
        with(|ctx, st| {
            let id = st.create_rwlock("rw", 0);
            assert_eq!(st.rwlock_try(id, false), R::Done, "thread 1 reads");
            st.set_current(2);
            assert_eq!(st.rwlock_try(id, false), R::Done, "thread 2 reads");
            st.set_current(3);
            assert_eq!(st.rwlock_try(id, true), R::Busy);
            st.rwlock_block(id, true, None);
            st.set_current(9);
            ctx.regs[0] = id as u32;
            ctx.regs[1] = 0;
            ctx.regs[2] = 0;
            ctx.regs[3] = 1;
            cancel_rwlock(ctx, st);
            assert_eq!(ctx.regs[0], 0);
            assert_eq!(st.take_wakes(), vec![3]);
            assert_eq!(st.take_resume_code(3), Some(0x8002_8007));
            let info = st.rwlock_info(id).expect("a live rwlock");
            assert_eq!((info.2, info.3), (1, 9), "the caller writes now");
            st.set_current(1);
            assert_eq!(st.rwlock_unlock(id, false), R::NotOwned, "readers dropped");
            st.set_current(9);
            assert_eq!(st.rwlock_unlock(id, true), R::Done);
        });
        // The caller already holding it is no obstacle, recursive or not: the
        // reset replaces its hold with exactly one write level under flag 1.
        with(|ctx, st| {
            let id = st.create_rwlock("rw", 0);
            st.set_current(9);
            assert_eq!(st.rwlock_try(id, false), R::Done, "the caller reads");
            st.set_current(2);
            assert_eq!(st.rwlock_try(id, true), R::Busy);
            st.rwlock_block(id, true, None);
            st.set_current(9);
            ctx.write_u32(OUT_PTR, 42);
            ctx.regs[0] = id as u32;
            ctx.regs[1] = 0;
            ctx.regs[2] = OUT_PTR;
            ctx.regs[3] = 1;
            cancel_rwlock(ctx, st);
            assert_eq!(ctx.regs[0], 0);
            assert_eq!(ctx.read_u32(OUT_PTR), 1, "one writer released");
            let info = st.rwlock_info(id).expect("a live rwlock");
            assert_eq!((info.2, info.3), (1, 9), "read hold replaced by write");
        });
        with(|ctx, st| {
            let id = st.create_rwlock("rw", 0x02);
            st.set_current(9);
            assert_eq!(st.rwlock_try(id, true), R::Done);
            assert_eq!(st.rwlock_try(id, true), R::Done);
            assert_eq!(st.rwlock_try(id, false), R::Done);
            ctx.regs[0] = id as u32;
            ctx.regs[1] = 0;
            ctx.regs[2] = 0;
            ctx.regs[3] = 1;
            cancel_rwlock(ctx, st);
            assert_eq!(ctx.regs[0], 0);
            let info = st.rwlock_info(id).expect("a live rwlock");
            assert_eq!((info.2, info.3), (1, 9), "depth reset to one");
        });
        // Flag 0 frees a lock the caller itself writes.
        with(|ctx, st| {
            let id = st.create_rwlock("rw", 0);
            st.set_current(9);
            assert_eq!(st.rwlock_try(id, true), R::Done);
            st.set_current(2);
            assert_eq!(st.rwlock_try(id, false), R::Busy);
            st.rwlock_block(id, false, None);
            st.set_current(9);
            ctx.regs[0] = id as u32;
            ctx.regs[1] = OUT_PTR;
            ctx.regs[2] = 0;
            ctx.regs[3] = 0;
            cancel_rwlock(ctx, st);
            assert_eq!(ctx.regs[0], 0);
            assert_eq!(ctx.read_u32(OUT_PTR), 1, "one reader released");
            let info = st.rwlock_info(id).expect("a live rwlock");
            assert_eq!((info.2, info.3), (0, 0), "free");
        });
        // A flag outside 0 and 1 is refused, compared unsigned; the counts read
        // 0 and the holder and waiter are untouched.
        for flag in [2u32, (-1i32) as u32] {
            with(|ctx, st| {
                let id = st.create_rwlock("rw", 0);
                assert_eq!(st.rwlock_try(id, true), R::Done, "thread 1 writes");
                st.set_current(2);
                assert_eq!(st.rwlock_try(id, false), R::Busy);
                st.rwlock_block(id, false, None);
                st.set_current(9);
                ctx.write_u32(OUT_PTR, 42);
                ctx.write_u32(OUT_PTR + 4, 43);
                ctx.regs[0] = id as u32;
                ctx.regs[1] = OUT_PTR;
                ctx.regs[2] = OUT_PTR + 4;
                ctx.regs[3] = flag;
                cancel_rwlock(ctx, st);
                assert_eq!(ctx.regs[0], 0x8002_000A, "INVALID_FLAGS");
                assert_eq!(ctx.read_u32(OUT_PTR), 0, "counts read 0 on failure");
                assert_eq!(ctx.read_u32(OUT_PTR + 4), 0, "counts read 0 on failure");
                assert!(st.take_wakes().is_empty(), "the waiter stays parked");
                let info = st.rwlock_info(id).expect("a live rwlock");
                assert_eq!((info.2, info.3, info.4), (1, 1, 1), "untouched");
            });
        }
        // Unknown, wrong-family and deleted ids report the rwlock family's
        // error and zero the counts. The flag is checked once the uid names an
        // object and before its class: a wrong-family uid with a bad flag
        // reports the flag, a uid naming nothing reports itself unknown.
        with(|ctx, st| {
            ctx.write_u32(OUT_PTR, 42);
            ctx.write_u32(OUT_PTR + 4, 43);
            ctx.regs[0] = 0x7777;
            ctx.regs[1] = OUT_PTR;
            ctx.regs[2] = OUT_PTR + 4;
            ctx.regs[3] = 0;
            cancel_rwlock(ctx, st);
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_RW_LOCK_ID);
            assert_eq!(ctx.read_u32(OUT_PTR), 0);
            assert_eq!(ctx.read_u32(OUT_PTR + 4), 0);
        });
        with(|ctx, st| {
            ctx.regs[0] = 0x7777;
            ctx.regs[1] = OUT_PTR;
            ctx.regs[2] = OUT_PTR + 4;
            ctx.regs[3] = 2;
            cancel_rwlock(ctx, st);
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_RW_LOCK_ID);
        });
        with(|ctx, st| {
            let sema = st.create_sema("s", 0, 0, 1);
            ctx.write_u32(OUT_PTR, 42);
            ctx.regs[0] = sema as u32;
            ctx.regs[1] = OUT_PTR;
            ctx.regs[2] = 0;
            ctx.regs[3] = 0;
            cancel_rwlock(ctx, st);
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_RW_LOCK_ID);
            assert_eq!(ctx.read_u32(OUT_PTR), 0);
            assert!(st.sema_exists(sema), "the semaphore is untouched");
        });
        with(|ctx, st| {
            let sema = st.create_sema("s", 0, 0, 1);
            ctx.regs[0] = sema as u32;
            ctx.regs[1] = 0;
            ctx.regs[2] = 0;
            ctx.regs[3] = 2;
            cancel_rwlock(ctx, st);
            assert_eq!(ctx.regs[0], 0x8002_000A, "INVALID_FLAGS");
            assert!(st.sema_exists(sema), "the semaphore is untouched");
        });
        with(|ctx, st| {
            let timer = st.create_timer("t", 0);
            ctx.regs[0] = timer as u32;
            ctx.regs[1] = 0;
            ctx.regs[2] = 0;
            ctx.regs[3] = 2;
            cancel_rwlock(ctx, st);
            assert_eq!(ctx.regs[0], 0x8002_000A, "INVALID_FLAGS");
            assert!(st.timer_time_us(timer).is_some(), "the timer is untouched");
        });
        with(|ctx, st| {
            let id = st.create_rwlock("rw", 0);
            assert!(st.delete_rwlock(id));
            ctx.write_u32(OUT_PTR, 42);
            ctx.regs[0] = id as u32;
            ctx.regs[1] = OUT_PTR;
            ctx.regs[2] = 0;
            ctx.regs[3] = 2;
            cancel_rwlock(ctx, st);
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_RW_LOCK_ID);
            assert_eq!(ctx.read_u32(OUT_PTR), 0);
        });
        // Single-thread model: ownership is not tracked, so flag 1 is accepted
        // and reports no waiters, but no write hold is seeded; an unknown id is
        // still refused.
        with(|ctx, st| {
            st.set_preemptive(false);
            let id = st.create_rwlock("rw", 0);
            ctx.write_u32(OUT_PTR, 42);
            ctx.write_u32(OUT_PTR + 4, 43);
            ctx.regs[0] = id as u32;
            ctx.regs[1] = OUT_PTR;
            ctx.regs[2] = OUT_PTR + 4;
            ctx.regs[3] = 1;
            cancel_rwlock(ctx, st);
            assert_eq!(ctx.regs[0], 0);
            assert_eq!(ctx.read_u32(OUT_PTR), 0);
            assert_eq!(ctx.read_u32(OUT_PTR + 4), 0);
            let info = st.rwlock_info(id).expect("a live rwlock");
            assert_eq!((info.2, info.3), (0, 0), "no frozen hold");
        });
        with(|ctx, st| {
            st.set_preemptive(false);
            ctx.regs[0] = 0x7777;
            ctx.regs[1] = 0;
            ctx.regs[2] = 0;
            ctx.regs[3] = 0;
            cancel_rwlock(ctx, st);
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_RW_LOCK_ID);
        });
    }

    /// Deleting a kernel object destroys it: parked waiters are released with
    /// WAIT_DELETE, later operations report the id unknown, and a second delete
    /// reports it too. Close, by contrast, drops only a reference and keeps the
    /// object live.
    #[test]
    fn deleting_sync_objects_releases_waiters_and_forgets_them() {
        // Mutex: table entry freed, parked locker released.
        with(|ctx, st| {
            st.set_mutex_table(0x2000);
            let id = st.create_mutex(ctx, "m", 0, 0);
            let entry = crate::vita::kmutex::entry_addr(0x2000, id);
            assert_eq!(ctx.read_u32(entry), id as u32, "the entry is claimed");
            assert!(st.mutex_lock(ctx, id), "thread 1 holds it");
            st.set_current(2);
            assert!(!st.mutex_lock(ctx, id), "thread 2 parks on it");
            st.set_current(1);
            ctx.regs[0] = id as u32;
            delete_mutex(ctx, st);
            assert_eq!(ctx.regs[0], 0);
            assert_eq!(st.take_wakes(), vec![2]);
            assert_eq!(
                st.take_resume_code(2),
                Some(crate::host_calls::SCE_KERNEL_ERROR_WAIT_DELETE)
            );
            assert!(st.mutex_info(ctx, id).is_none(), "the record is gone");
            assert_eq!(ctx.read_u32(entry), 0, "the table entry is freed");
            ctx.regs[0] = id as u32;
            delete_mutex(ctx, st);
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_MUTEX_ID);
        });
        // Semaphore: parked waiter released, name no longer resolves.
        with(|ctx, st| {
            let id = st.create_sema("s", 0, 0, 1);
            st.set_current(2);
            st.sema_block(id, 1, 0);
            st.set_current(1);
            assert!(st.delete_sema(id));
            assert_eq!(st.take_wakes(), vec![2]);
            assert_eq!(
                st.take_resume_code(2),
                Some(crate::host_calls::SCE_KERNEL_ERROR_WAIT_DELETE)
            );
            assert!(!st.sema_exists(id));
            assert_eq!(st.sema_by_name("s"), None);
            assert!(!st.delete_sema(id), "a second delete reports unknown");
            let _ = ctx;
        });
        // Cond: waiter released with WAIT_DELETE_COND, mutex not re-acquired.
        with(|ctx, st| {
            let mutex = st.create_mutex(ctx, "m", 0, 0);
            let id = st.create_cond("", 0, mutex);
            st.set_current(2);
            assert!(st.mutex_lock(ctx, mutex));
            st.cond_wait(ctx, id, 0);
            st.set_current(1);
            ctx.regs[0] = id as u32;
            delete_cond(ctx, st);
            assert_eq!(ctx.regs[0], 0);
            assert_eq!(st.take_wakes(), vec![2]);
            assert_eq!(st.take_resume_code(2), Some(0x8002_81A4));
            assert_eq!(
                st.mutex_info(ctx, mutex).expect("a live mutex").4,
                0,
                "delete does not re-acquire the mutex"
            );
            assert!(!st.cond_exists(id));
            ctx.regs[0] = id as u32;
            delete_cond(ctx, st);
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_COND_ID);
        });
        // Event flag: parked waiter released, flag forgotten.
        with(|ctx, st| {
            let id = st.create_event_flag(0b1010);
            st.set_current(2);
            st.evf_block(id, 1, 0, 0x1100, 0, 0, false);
            st.set_current(1);
            st.event_set(id, 0b0100);
            assert!(st.delete_event_flag(id));
            assert_eq!(st.take_wakes(), vec![2]);
            assert_eq!(
                st.take_resume_code(2),
                Some(crate::host_calls::SCE_KERNEL_ERROR_WAIT_DELETE)
            );
            assert!(
                st.take_stat_writes().contains(&(0x1100, 0b1110)),
                "delete reports current pattern"
            );
            assert!(!st.evf_exists(id));
            assert!(!st.delete_event_flag(id));
            let _ = ctx;
        });
        // Cond deleted under contention, then its mutex deleted: the waiter
        // keeps exactly its WAIT_DELETE_COND code, no stale second code.
        with(|ctx, st| {
            let mutex = st.create_mutex(ctx, "m", 0, 0);
            let cond = st.create_cond("", 0, mutex);
            st.set_current(2);
            assert!(st.mutex_lock(ctx, mutex));
            st.cond_wait(ctx, cond, 0);
            st.set_current(1);
            assert!(
                st.mutex_lock(ctx, mutex),
                "thread 1 takes the released mutex"
            );
            ctx.regs[0] = cond as u32;
            delete_cond(ctx, st);
            assert_eq!(ctx.regs[0], 0);
            ctx.regs[0] = mutex as u32;
            delete_mutex(ctx, st);
            assert_eq!(ctx.regs[0], 0);
            assert_eq!(st.take_wakes(), vec![2]);
            assert_eq!(st.take_resume_code(2), Some(0x8002_81A4));
            assert_eq!(st.take_resume_code(2), None, "no stale second code");
        });
        // Deleting the only UID destroys the object.
        with(|ctx, st| {
            let id = st.create_mutex(ctx, "m", 0, 0);
            ctx.regs[0] = id as u32;
            delete_mutex(ctx, st);
            assert_eq!(ctx.regs[0], 0);
            assert!(
                !st.mutex_exists(id),
                "deleting the last UID destroys the object"
            );
        });
    }

    /// Closing a creating UID is refused; closing an id
    /// that names no object of the family - never created or already deleted - is
    /// refused with that family's unknown-id error. One hostcall per fresh context,
    /// as dispatch builds one: the marshalling cursor is per-call state.
    #[test]
    fn closing_an_unknown_sync_object_is_refused() {
        // A creating UID is not closable: close refuses it as unknown and
        // the object stays live.
        with(|ctx, st| {
            let id = st.create_sema("s", 0, 0, 1);
            ctx.regs[0] = id as u32;
            close_sema(ctx, st);
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_SEMA_ID);
            assert!(st.sema_exists(id));
        });
        with(|ctx, st| {
            let id = st.create_event_flag(0);
            ctx.regs[0] = id as u32;
            close_event_flag(ctx, st);
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_EVF_ID);
            assert!(st.evf_exists(id));
        });
        with(|ctx, st| {
            let mutex = st.create_mutex(ctx, "m", 0, 0);
            let id = st.create_cond("", 0, mutex);
            ctx.regs[0] = id as u32;
            close_cond(ctx, st);
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_COND_ID);
            assert!(st.cond_exists(id));
        });
        with(|ctx, st| {
            let id = st.create_rwlock("r", 0);
            ctx.regs[0] = id as u32;
            close_rwlock(ctx, st);
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_RW_LOCK_ID);
            assert!(st.rwlock_info(id).is_some());
        });
        with(|ctx, st| {
            // A timer's creating uid is not closable either.
            let id = st.create_timer("t", 0);
            ctx.regs[0] = id as u32;
            close_timer(ctx, st);
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_TIMER_ID);
            assert!(st.timer_time_us(id).is_some());
        });
        // Unknown ids are refused per family.
        with(|ctx, st| {
            ctx.regs[0] = 0x7777;
            close_mutex(ctx, st);
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_MUTEX_ID);
        });
        with(|ctx, st| {
            ctx.regs[0] = 0x7777;
            close_sema(ctx, st);
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_SEMA_ID);
        });
        with(|ctx, st| {
            ctx.regs[0] = 0x7777;
            close_event_flag(ctx, st);
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_EVF_ID);
        });
        with(|ctx, st| {
            ctx.regs[0] = 0x7777;
            close_cond(ctx, st);
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_COND_ID);
        });
        with(|ctx, st| {
            ctx.regs[0] = 0x7777;
            close_rwlock(ctx, st);
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_RW_LOCK_ID);
        });
        with(|ctx, st| {
            ctx.regs[0] = 0x7777;
            close_timer(ctx, st);
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_TIMER_ID);
        });
        // A simple event is not an event flag, despite the shared storage.
        with(|ctx, st| {
            let id = st.create_simple_event(0, 0);
            ctx.regs[0] = id as u32;
            close_event_flag(ctx, st);
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_EVF_ID);
            assert!(st.simple_event_mode(id).is_some());
        });
        // A deleted object is unknown again.
        with(|ctx, st| {
            let mutex = st.create_mutex(ctx, "m", 0, 0);
            let id = st.create_cond("", 0, mutex);
            assert!(st.delete_cond(ctx, id));
            ctx.regs[0] = id as u32;
            close_cond(ctx, st);
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_COND_ID);
        });
        with(|ctx, st| {
            let id = st.create_rwlock("r", 0);
            assert!(st.delete_rwlock(id));
            ctx.regs[0] = id as u32;
            close_rwlock(ctx, st);
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_RW_LOCK_ID);
        });
        with(|ctx, st| {
            let id = st.create_timer("t", 0);
            assert!(st.timer_delete(id));
            ctx.regs[0] = id as u32;
            close_timer(ctx, st);
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_TIMER_ID);
        });
    }

    /// A cond poll must not park - and must not RELEASE THE MUTEX either. A timed-out cond
    /// wait re-acquires its mutex before returning, so the state a poll leaves behind has to
    /// be the state it arrived with; dropping the mutex and handing back a timeout would be a
    /// silent unlock the caller never asked for.
    #[test]
    fn a_cond_poll_times_out_without_releasing_the_mutex() {
        with(|ctx, st| {
            let mutex = st.create_mutex(ctx, "m", 0, 0);
            let id = st.create_cond("", 0, mutex);
            assert!(st.mutex_lock(ctx, mutex), "the caller holds it going in");
            ctx.write_u32(TIMEOUT_PTR, 0);
            ctx.regs[0] = id as u32;
            ctx.regs[1] = TIMEOUT_PTR;
            let out = wait_cond(ctx, st, false);
            assert!(matches!(out, SvcOutcome::Continue), "a poll must NOT park");
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_WAIT_TIMEOUT);
            let owner = st.mutex_info(ctx, mutex).expect("a live mutex").4;
            assert_eq!(
                owner, 1,
                "the mutex is still ours - a poll must not unlock it"
            );
        });
    }

    /// An event-flag poll whose bits are not set times out rather than parking. NOT
    /// `SCE_KERNEL_ERROR_EVF_COND`: that is `sceKernelPollEventFlag`'s own answer, and this is
    /// a WAIT whose deadline is now, so it must agree with the deadline path.
    #[test]
    fn an_event_flag_poll_times_out_and_does_not_park() {
        with(|ctx, st| {
            let id = st.create_event_flag(0);
            ctx.write_u32(TIMEOUT_PTR, 0);
            ctx.regs[0] = id as u32;
            ctx.regs[1] = 1; // waiting on bit 0, which is clear
            ctx.regs[2] = 0;
            ctx.regs[3] = OUT_PTR;
            // `pTimeout` is argument FIVE, so AAPCS puts it on the STACK, not in r4 -
            // `GuestCtx::arg(4)` reads `[sp]`. Getting this wrong is what the first run of
            // this test caught, and it would have silently tested nothing.
            ctx.regs[SP] = SP_ADDR;
            ctx.write_u32(SP_ADDR, TIMEOUT_PTR);
            let out = wait_event_flag(ctx, st, false);
            assert!(matches!(out, SvcOutcome::Continue), "a poll must NOT park");
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_WAIT_TIMEOUT);

            // A pattern that IS satisfied still succeeds through the same call.
            st.event_set_wake(id, 1);
            ctx.regs[0] = id as u32;
            ctx.regs[1] = 1;
            ctx.regs[2] = 0;
            ctx.regs[3] = OUT_PTR;
            ctx.regs[SP] = SP_ADDR;
            ctx.write_u32(SP_ADDR, TIMEOUT_PTR);
            assert!(matches!(wait_event_flag(ctx, st, false), SvcOutcome::Continue));
            assert_eq!(ctx.regs[0], 0, "a satisfied wait is not a timeout");
        });
    }
}

#[cfg(test)]
mod rwlock_tests {
    use super::*;
    use crate::host_calls::RwLockResult as R;
    use crate::world::DeterministicWorld;

    const RECURSIVE: u32 = 0x02;

    fn state() -> VitaState {
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        st.set_preemptive(true);
        st.set_current(1);
        st
    }

    fn as_thread(st: &mut VitaState, thid: i32) -> &mut VitaState {
        st.set_current(thid);
        st
    }

    /// Readers share; a writer parks behind them and is let in, and woken, by the LAST
    /// reader's release - not the first.
    #[test]
    fn readers_share_and_the_last_release_admits_a_writer() {
        let mut st = state();
        let id = st.create_rwlock("l", 0);
        assert_eq!(as_thread(&mut st, 1).rwlock_try(id, false), R::Done);
        assert_eq!(as_thread(&mut st, 2).rwlock_try(id, false), R::Done);
        assert_eq!(as_thread(&mut st, 3).rwlock_try(id, true), R::Busy);
        st.rwlock_block(id, true, None);
        assert_eq!(as_thread(&mut st, 1).rwlock_unlock(id, false), R::Done);
        assert!(st.take_wakes().is_empty(), "one reader still holds it");
        assert_eq!(as_thread(&mut st, 2).rwlock_unlock(id, false), R::Done);
        assert_eq!(st.take_wakes(), vec![3]);
        // Thread 3 now OWNS it for writing: its release is legal, another thread's is not.
        assert_eq!(as_thread(&mut st, 1).rwlock_unlock(id, true), R::NotOwned);
        assert_eq!(as_thread(&mut st, 3).rwlock_unlock(id, true), R::Done);
    }

    /// A queued writer holds back a reader that arrives after it, and the reader gets in once
    /// the writer has been and gone.
    #[test]
    fn a_queued_writer_is_not_overtaken_by_a_later_reader() {
        let mut st = state();
        let id = st.create_rwlock("l", 0);
        assert_eq!(as_thread(&mut st, 1).rwlock_try(id, false), R::Done);
        assert_eq!(as_thread(&mut st, 2).rwlock_try(id, true), R::Busy);
        st.rwlock_block(id, true, None);
        assert_eq!(as_thread(&mut st, 3).rwlock_try(id, false), R::Busy);
        st.rwlock_block(id, false, None);
        as_thread(&mut st, 1).rwlock_unlock(id, false);
        assert_eq!(st.take_wakes(), vec![2], "the writer first");
        as_thread(&mut st, 2).rwlock_unlock(id, true);
        assert_eq!(st.take_wakes(), vec![3]);
    }

    /// Re-taking a NON-recursive lock is refused with the kernel's error rather than parking
    /// the thread on itself; a recursive one nests, read under write included.
    #[test]
    fn recursion_follows_the_attribute() {
        let mut st = state();
        let plain = st.create_rwlock("p", 0);
        assert_eq!(st.rwlock_try(plain, true), R::Done);
        assert_eq!(st.rwlock_try(plain, true), R::Recursive);
        assert_eq!(st.rwlock_try(plain, false), R::Recursive);
        let rec = st.create_rwlock("r", RECURSIVE);
        assert_eq!(st.rwlock_try(rec, true), R::Done);
        assert_eq!(st.rwlock_try(rec, true), R::Done);
        assert_eq!(st.rwlock_try(rec, false), R::Done);
        assert_eq!(st.rwlock_unlock(rec, false), R::Done);
        assert_eq!(st.rwlock_unlock(rec, true), R::Done);
        assert_eq!(
            as_thread(&mut st, 2).rwlock_try(rec, false),
            R::Busy,
            "still write-held once"
        );
        assert_eq!(as_thread(&mut st, 1).rwlock_unlock(rec, true), R::Done);
        assert_eq!(as_thread(&mut st, 2).rwlock_try(rec, false), R::Done);
    }

    /// A timed writer that gives up leaves the queue with WAIT_TIMEOUT, and the reader it was
    /// holding back is let in by its leaving.
    #[test]
    fn a_timed_out_writer_releases_the_readers_behind_it() {
        let mut st = state();
        let id = st.create_rwlock("l", 0);
        assert_eq!(as_thread(&mut st, 1).rwlock_try(id, false), R::Done);
        assert_eq!(as_thread(&mut st, 2).rwlock_try(id, true), R::Busy);
        st.rwlock_block(id, true, Some(100));
        assert_eq!(as_thread(&mut st, 3).rwlock_try(id, false), R::Busy);
        st.rwlock_block(id, false, None);
        let now = st.now_us();
        st.advance_time_to(now + 100);
        let mut woke = st.take_wakes();
        woke.sort();
        assert_eq!(woke, vec![2, 3]);
        assert_eq!(st.take_resume_code(2), Some(SCE_KERNEL_ERROR_WAIT_TIMEOUT));
        assert_eq!(
            st.take_resume_code(3),
            None,
            "the reader was GRANTED, not timed out"
        );
    }

    /// Deleting a lock with parked lockers releases them with WAIT_DELETE.
    #[test]
    fn delete_wakes_the_parked_with_wait_delete() {
        let mut st = state();
        let id = st.create_rwlock("l", 0);
        assert_eq!(st.rwlock_try(id, true), R::Done);
        assert_eq!(as_thread(&mut st, 2).rwlock_try(id, true), R::Busy);
        st.rwlock_block(id, true, None);
        assert!(st.delete_rwlock(id));
        assert_eq!(st.take_wakes(), vec![2]);
        assert_eq!(
            st.take_resume_code(2),
            Some(crate::host_calls::SCE_KERNEL_ERROR_WAIT_DELETE)
        );
        assert_eq!(st.rwlock_try(id, false), R::Unknown);
    }
}

#[cfg(test)]
mod rwlock_info_tests {
    use super::*;
    use crate::REG_COUNT;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};

    const INFO: u32 = 0x1000;

    /// The info struct reads back the lock's live holders and its parked threads split by
    /// mode, at the published offsets; an unknown id is refused.
    #[test]
    fn info_reports_holders_and_waiters_by_mode() {
        // A FRESH context per call: `#[hostcall]` reads its arguments through the context's
        // cursor, so a reused one would hand the second call the first call's tail.
        fn info(bytes: &mut [u8], st: &mut VitaState, id: u32) -> u32 {
            let mut regs = [0u32; REG_COUNT];
            let mut vfp = [0u32; VFP_ARG_COUNT];
            (regs[0], regs[1]) = (id, INFO);
            let mut mem = SliceMemory(bytes);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            get_rwlock_info(&mut ctx, st);
            regs[0]
        }
        let word = |b: &[u8], a: u32| {
            u32::from_le_bytes(b[a as usize..a as usize + 4].try_into().unwrap())
        };
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        st.set_preemptive(true);
        let mut bytes = vec![0u8; 0x4000];
        let id = st.create_rwlock("Lock", 0x02);
        st.set_current(1);
        st.rwlock_try(id, true);
        st.rwlock_try(id, true);
        st.set_current(2);
        st.rwlock_block(id, false, None);
        st.set_current(3);
        st.rwlock_block(id, true, None);
        st.set_current(4);
        st.rwlock_block(id, false, None);
        let end = (INFO + RW_LOCK_INFO_SIZE) as usize;
        bytes[end..end + 4].copy_from_slice(&0xdead_beefu32.to_le_bytes());
        assert_eq!(info(&mut bytes, &mut st, id as u32), 0);
        assert_eq!(word(&bytes, INFO), RW_LOCK_INFO_SIZE);
        assert_eq!(word(&bytes, INFO + 4), id as u32);
        assert_eq!(&bytes[INFO as usize + 8..INFO as usize + 13], b"Lock\0");
        assert_eq!(word(&bytes, INFO + 0x28), 0x02, "attr");
        assert_eq!(word(&bytes, INFO + 0x2c), 2, "the writer's recursion depth");
        assert_eq!(word(&bytes, INFO + 0x30), 1, "writeOwnerId");
        assert_eq!(word(&bytes, INFO + 0x34), 2, "readers parked");
        assert_eq!(word(&bytes, INFO + 0x38), 1, "writers parked");
        assert_eq!(word(&bytes, INFO + RW_LOCK_INFO_SIZE), 0xdead_beef);

        // Released, then shared by two readers: the count is theirs and no thread writes.
        let mut st2 = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        st2.set_preemptive(true);
        let id2 = st2.create_rwlock("R", 0);
        st2.set_current(5);
        st2.rwlock_try(id2, false);
        st2.set_current(6);
        st2.rwlock_try(id2, false);
        assert_eq!(info(&mut bytes, &mut st2, id2 as u32), 0);
        assert_eq!(word(&bytes, INFO + 0x2c), 2);
        assert_eq!(word(&bytes, INFO + 0x30), 0);

        assert_eq!(
            info(&mut bytes, &mut st, 0x7777),
            SCE_KERNEL_ERROR_UNKNOWN_RW_LOCK_ID
        );
    }
}

#[cfg(test)]
mod cond_info_tests {
    use super::*;
    use crate::REG_COUNT;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};

    const INFO: u32 = 0x1000;

    #[test]
    fn info_reports_live_fields_and_refuses_unknown_ids() {
        fn info(bytes: &mut [u8], st: &mut VitaState, id: u32, addr: u32) -> u32 {
            let mut regs = [0u32; REG_COUNT];
            let mut vfp = [0u32; VFP_ARG_COUNT];
            (regs[0], regs[1]) = (id, addr);
            let mut mem = SliceMemory(bytes);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            get_cond_info(&mut ctx, st);
            regs[0]
        }
        let word = |b: &[u8], a: u32| {
            u32::from_le_bytes(b[a as usize..a as usize + 4].try_into().unwrap())
        };
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        st.set_preemptive(true);
        let mut bytes = vec![0xffu8; 0x4000];
        let (mutex, cond, sema) = {
            let mut regs = [0u32; REG_COUNT];
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(&mut bytes);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let mutex = st.create_mutex(&mut ctx, "m", 0, 0);
            let cond = st.create_cond("12345678901234567890123456789012345", 0x2002, mutex);
            let sema = st.create_sema("s", 0, 0, 1);
            st.set_current(2);
            st.cond_wait(&mut ctx, cond, 0);
            st.set_current(3);
            st.cond_wait(&mut ctx, cond, 0);
            (mutex, cond, sema)
        };
        let end = (INFO + COND_INFO_SIZE) as usize;
        bytes[end..end + 4].copy_from_slice(&0xdead_beefu32.to_le_bytes());
        {
            let mut regs = [0u32; REG_COUNT];
            let mut vfp = [0u32; VFP_ARG_COUNT];
            (regs[0], regs[1]) = (cond as u32, INFO);
            let mut mem = SliceMemory(&mut bytes);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            assert!(matches!(
                super::super::super::dispatch(0, 0x6864_DCE2, &mut ctx, &mut st),
                SvcOutcome::Continue
            ));
            assert_eq!(regs[0], 0);
        }
        assert_eq!(word(&bytes, INFO), COND_INFO_SIZE);
        assert_eq!(word(&bytes, INFO + 4), cond as u32);
        assert_eq!(
            &bytes[INFO as usize + 8..INFO as usize + 40],
            b"1234567890123456789012345678901\0"
        );
        assert_eq!(word(&bytes, INFO + 0x28), 0x2002, "attr");
        assert_eq!(word(&bytes, INFO + 0x2c), mutex as u32, "mutexId");
        assert_eq!(word(&bytes, INFO + 0x30), 2, "numWaitThreads");
        assert_eq!(word(&bytes, INFO + COND_INFO_SIZE), 0xdead_beef);

        {
            let mut regs = [0u32; REG_COUNT];
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(&mut bytes);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            st.cond_signal(&mut ctx, cond, false);
        }
        assert_eq!(info(&mut bytes, &mut st, cond as u32, INFO), 0);
        assert_eq!(word(&bytes, INFO + 0x30), 1, "waiter count is live");

        for id in [0x7777, mutex as u32, sema as u32] {
            assert_eq!(
                info(&mut bytes, &mut st, id, INFO),
                SCE_KERNEL_ERROR_UNKNOWN_COND_ID
            );
        }
        assert_eq!(
            info(&mut bytes, &mut st, cond as u32, 0),
            SCE_KERNEL_ERROR_UNKNOWN_COND_ID
        );

        {
            let mut regs = [0u32; REG_COUNT];
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(&mut bytes);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            assert!(st.delete_cond(&mut ctx, cond));
        }
        assert_eq!(
            info(&mut bytes, &mut st, cond as u32, INFO),
            SCE_KERNEL_ERROR_UNKNOWN_COND_ID,
            "a deleted cond is unknown again"
        );
    }

    /// A cond wait releases exactly one mutex level and takes one back:
    /// a recursive owner at depth 2 still owns at depth 1 while parked
    /// (the mutex is never free for another thread) and returns to
    /// depth 2 on signal. Not the POSIX full release/restore.
    #[test]
    fn cond_wait_releases_one_mutex_level_only() {
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        st.set_preemptive(true);
        let mut bytes = vec![0u8; 0x4000];
        let mut regs = [0u32; REG_COUNT];
        let mut vfp = [0u32; VFP_ARG_COUNT];
        let mut mem = SliceMemory(&mut bytes);
        let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
        st.set_current(2);
        let mutex = st.create_mutex(&mut ctx, "m", 0x02, 0);
        assert!(st.mutex_lock(&mut ctx, mutex));
        assert!(st.mutex_lock(&mut ctx, mutex));
        let cond = st.create_cond("", 0, mutex);
        st.cond_wait(&mut ctx, cond, 0);
        let info = st.mutex_info(&ctx, mutex).expect("a live mutex");
        assert_eq!((info.3, info.4), (1, 2), "still owned at depth 1 while parked");
        st.set_current(1);
        assert!(st.mutex_contended(&ctx, mutex), "never free during the wait");
        st.cond_signal(&mut ctx, cond, false);
        assert_eq!(st.take_wakes(), vec![2]);
        let info = st.mutex_info(&ctx, mutex).expect("a live mutex");
        assert_eq!((info.3, info.4), (2, 2), "one level taken back on signal");
    }
}

#[cfg(test)]
mod timer_info_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{REG_COUNT, SP};
    use crate::{SliceMemory, VFP_ARG_COUNT};

    const INFO: u32 = 0x1000;

    #[test]
    fn info_reports_live_fields_and_refuses_unknown_ids() {
        fn info(bytes: &mut [u8], st: &mut VitaState, id: u32, addr: u32) -> u32 {
            let mut regs = [0u32; REG_COUNT];
            let mut vfp = [0u32; VFP_ARG_COUNT];
            (regs[0], regs[1]) = (id, addr);
            let mut mem = SliceMemory(bytes);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            get_timer_info(&mut ctx, st);
            regs[0]
        }
        let word = |b: &[u8], a: u32| {
            u32::from_le_bytes(b[a as usize..a as usize + 4].try_into().unwrap())
        };
        let wide = |b: &[u8], a: u32| {
            u64::from_le_bytes(b[a as usize..a as usize + 8].try_into().unwrap())
        };
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        st.charge_cpu_quantum(100_000);
        let timer = st.create_timer("12345678901234567890123456789012345", 0x1234);
        let sema = st.create_sema("s", 0, 0, 1);
        assert_eq!(st.timer_set_time_us(timer, 7_000), Some(0));
        let mut bytes = vec![0xffu8; 0x4000];
        bytes[INFO as usize..INFO as usize + 4].copy_from_slice(&TIMER_INFO_SIZE.to_le_bytes());
        let end = (INFO + TIMER_INFO_SIZE) as usize;
        bytes[end..end + 4].copy_from_slice(&0xdead_beefu32.to_le_bytes());
        {
            let mut regs = [0u32; REG_COUNT];
            let mut vfp = [0u32; VFP_ARG_COUNT];
            (regs[0], regs[1]) = (timer as u32, INFO);
            let mut mem = SliceMemory(&mut bytes);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            assert!(matches!(
                super::super::super::dispatch(0, 0x7E35_E10A, &mut ctx, &mut st),
                SvcOutcome::Continue
            ));
            assert_eq!(regs[0], 0);
        }
        assert_eq!(word(&bytes, INFO), TIMER_INFO_SIZE);
        assert_eq!(word(&bytes, INFO + 4), timer as u32);
        assert_eq!(
            &bytes[INFO as usize + 8..INFO as usize + 40],
            b"1234567890123456789012345678901\0"
        );
        assert_eq!(word(&bytes, INFO + 40), 0x1234, "attr");
        assert_eq!(word(&bytes, INFO + 44), 0, "active while stopped");
        assert_eq!(wide(&bytes, INFO + 48), 7_000, "base while stopped");
        assert_eq!(wide(&bytes, INFO + 56), 7_000, "current while stopped");
        for at in [64, 72] {
            assert_eq!(wide(&bytes, INFO + at), 0, "no event armed");
        }
        for at in [80, 84, 88, 92] {
            assert_eq!(word(&bytes, INFO + at), 0);
        }
        assert_eq!(word(&bytes, INFO + TIMER_INFO_SIZE), 0xdead_beef);

        assert_eq!(st.timer_start(timer), Some(false));
        st.charge_cpu_quantum(5_000);
        assert_eq!(info(&mut bytes, &mut st, timer as u32, INFO), 0);
        assert_eq!(word(&bytes, INFO + 44), 1, "active while running");
        assert_eq!(wide(&bytes, INFO + 48), 93_000, "base while running");
        assert_eq!(wide(&bytes, INFO + 56), 12_000, "current while running");

        assert_eq!(st.timer_stop(timer), Some(true));
        assert_eq!(info(&mut bytes, &mut st, timer as u32, INFO), 0);
        assert_eq!(word(&bytes, INFO + 44), 0);
        assert_eq!(wide(&bytes, INFO + 48), 12_000, "base banks on stop");
        assert_eq!(wide(&bytes, INFO + 56), 12_000);

        // A shorter declared struct bounds the copy and keeps its size word.
        bytes[INFO as usize..INFO as usize + 16].fill(0xff);
        bytes[INFO as usize..INFO as usize + 4].copy_from_slice(&8u32.to_le_bytes());
        assert_eq!(info(&mut bytes, &mut st, timer as u32, INFO), 0);
        assert_eq!(word(&bytes, INFO), 8);
        assert_eq!(word(&bytes, INFO + 4), timer as u32);
        assert_eq!(bytes[INFO as usize + 8], 0xff, "past the declared size");

        for id in [0x7777, sema as u32] {
            assert_eq!(
                info(&mut bytes, &mut st, id, INFO),
                SCE_KERNEL_ERROR_UNKNOWN_TIMER_ID
            );
        }
        assert_eq!(
            info(&mut bytes, &mut st, timer as u32, 0),
            SCE_KERNEL_ERROR_UNKNOWN_TIMER_ID
        );
        assert!(st.timer_delete(timer));
        assert_eq!(
            info(&mut bytes, &mut st, timer as u32, INFO),
            SCE_KERNEL_ERROR_UNKNOWN_TIMER_ID,
            "a deleted timer is unknown again"
        );
    }

    #[test]
    fn set_time_writes_back_previous_and_refuses_unknown_ids() {
        fn set(bytes: &mut [u8], st: &mut VitaState, id: u32, addr: u32) -> u32 {
            let mut regs = [0u32; REG_COUNT];
            let mut vfp = [0u32; VFP_ARG_COUNT];
            (regs[0], regs[1]) = (id, addr);
            let mut mem = SliceMemory(bytes);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            set_timer_time(&mut ctx, st);
            regs[0]
        }
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        st.charge_cpu_quantum(100_000);
        let timer = st.create_timer("t", 0);
        let sema = st.create_sema("s", 0, 0, 1);
        let mut bytes = vec![0u8; 0x4000];
        let put = |b: &mut [u8], v: u64| {
            b[INFO as usize..INFO as usize + 8].copy_from_slice(&v.to_le_bytes());
        };
        let get =
            |b: &[u8]| u64::from_le_bytes(b[INFO as usize..INFO as usize + 8].try_into().unwrap());

        // First call through dispatch with the raw NID: unhandled before this batch.
        put(&mut bytes, 7_000);
        {
            let mut regs = [0u32; REG_COUNT];
            let mut vfp = [0u32; VFP_ARG_COUNT];
            (regs[0], regs[1]) = (timer as u32, INFO);
            let mut mem = SliceMemory(&mut bytes);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            assert!(matches!(
                super::super::super::dispatch(0, 0xFFAD_717F, &mut ctx, &mut st),
                SvcOutcome::Continue
            ));
            assert_eq!(regs[0], 0);
        }
        assert_eq!(get(&bytes), 0, "previous count written back");
        assert_eq!(st.timer_time_us(timer), Some(7_000));

        // A running timer keeps counting from the new count.
        assert_eq!(st.timer_start(timer), Some(false));
        st.charge_cpu_quantum(5_000);
        put(&mut bytes, 1_000);
        assert_eq!(set(&mut bytes, &mut st, timer as u32, INFO), 0);
        assert_eq!(get(&bytes), 12_000, "previous live count");
        st.charge_cpu_quantum(2_000);
        assert_eq!(st.timer_time_us(timer), Some(3_000));
        assert_eq!(st.timer_stop(timer), Some(true));

        for id in [0x7777, sema as u32] {
            put(&mut bytes, 42);
            assert_eq!(
                set(&mut bytes, &mut st, id, INFO),
                SCE_KERNEL_ERROR_UNKNOWN_TIMER_ID
            );
            assert_eq!(get(&bytes), 42, "refusal writes nothing");
        }
        assert_eq!(
            set(&mut bytes, &mut st, timer as u32, 0),
            SCE_KERNEL_ERROR_ILLEGAL_ADDR
        );
        assert_eq!(st.timer_time_us(timer), Some(3_000), "null changes nothing");
        assert!(st.timer_delete(timer));
        put(&mut bytes, 42);
        assert_eq!(
            set(&mut bytes, &mut st, timer as u32, INFO),
            SCE_KERNEL_ERROR_UNKNOWN_TIMER_ID,
            "a deleted timer is unknown again"
        );
        assert_eq!(get(&bytes), 42);
    }

    #[test]
    fn base_is_zero_stopped_and_reference_time_running() {
        fn base(bytes: &mut [u8], st: &mut VitaState, id: u32, addr: u32) -> u32 {
            let mut regs = [0u32; REG_COUNT];
            let mut vfp = [0u32; VFP_ARG_COUNT];
            (regs[0], regs[1]) = (id, addr);
            let mut mem = SliceMemory(bytes);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            get_timer_base(&mut ctx, st);
            regs[0]
        }
        let wide =
            |b: &[u8]| u64::from_le_bytes(b[INFO as usize..INFO as usize + 8].try_into().unwrap());
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        st.charge_cpu_quantum(100_000);
        let timer = st.create_timer("t", 0);
        let sema = st.create_sema("s", 0, 0, 1);
        assert_eq!(st.timer_set_time_us(timer, 7_000), Some(0));
        let mut bytes = vec![0xffu8; 0x4000];

        // First call through dispatch with the raw NID: unhandled before this batch.
        {
            let mut regs = [0u32; REG_COUNT];
            let mut vfp = [0u32; VFP_ARG_COUNT];
            (regs[0], regs[1]) = (timer as u32, INFO);
            let mut mem = SliceMemory(&mut bytes);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            assert!(matches!(
                super::super::super::dispatch(0, 0x1F59_E04D, &mut ctx, &mut st),
                SvcOutcome::Continue
            ));
            assert_eq!(regs[0], 0);
        }
        assert_eq!(wide(&bytes), 0, "stopped with a banked count");

        assert_eq!(st.timer_start(timer), Some(false));
        st.charge_cpu_quantum(5_000);
        assert_eq!(base(&mut bytes, &mut st, timer as u32, INFO), 0);
        assert_eq!(wide(&bytes), 93_000, "100000 start less 7000 banked");

        assert_eq!(st.timer_stop(timer), Some(true));
        assert_eq!(base(&mut bytes, &mut st, timer as u32, INFO), 0);
        assert_eq!(wide(&bytes), 0, "stopped again");

        for id in [0x7777, sema as u32] {
            bytes[INFO as usize..INFO as usize + 8].copy_from_slice(&42u64.to_le_bytes());
            assert_eq!(
                base(&mut bytes, &mut st, id, INFO),
                SCE_KERNEL_ERROR_UNKNOWN_TIMER_ID
            );
            assert_eq!(wide(&bytes), 42, "refusal writes nothing");
        }
        assert_eq!(
            base(&mut bytes, &mut st, timer as u32, 0),
            SCE_KERNEL_ERROR_ILLEGAL_ADDR
        );
        assert!(st.timer_delete(timer));
        bytes[INFO as usize..INFO as usize + 8].copy_from_slice(&42u64.to_le_bytes());
        assert_eq!(
            base(&mut bytes, &mut st, timer as u32, INFO),
            SCE_KERNEL_ERROR_UNKNOWN_TIMER_ID,
            "a deleted timer is unknown again"
        );
        assert_eq!(wide(&bytes), 42);
    }

    #[test]
    fn cancel_reports_no_waits_and_keeps_counting() {
        fn cancel(bytes: &mut [u8], st: &mut VitaState, id: u32, addr: u32) -> u32 {
            let mut regs = [0u32; REG_COUNT];
            let mut vfp = [0u32; VFP_ARG_COUNT];
            (regs[0], regs[1]) = (id, addr);
            let mut mem = SliceMemory(bytes);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            cancel_timer(&mut ctx, st);
            regs[0]
        }
        let word =
            |b: &[u8]| u32::from_le_bytes(b[INFO as usize..INFO as usize + 4].try_into().unwrap());
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let timer = st.create_timer("t", 0);
        let sema = st.create_sema("s", 0, 0, 1);
        let mut bytes = vec![0xffu8; 0x4000];

        // First call through dispatch with the raw NID: unhandled before this batch.
        {
            let mut regs = [0u32; REG_COUNT];
            let mut vfp = [0u32; VFP_ARG_COUNT];
            (regs[0], regs[1]) = (timer as u32, INFO);
            let mut mem = SliceMemory(&mut bytes);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            assert!(matches!(
                super::super::super::dispatch(0, 0x9CCF_768C, &mut ctx, &mut st),
                SvcOutcome::Continue
            ));
            assert_eq!(regs[0], 0);
        }
        assert_eq!(word(&bytes), 0, "no waits exist to cancel");

        // Cancel does not stop the count, and the count pointer is optional.
        assert_eq!(st.timer_start(timer), Some(false));
        st.charge_cpu_quantum(5_000);
        assert_eq!(cancel(&mut bytes, &mut st, timer as u32, 0), 0);
        st.charge_cpu_quantum(2_000);
        assert_eq!(st.timer_time_us(timer), Some(7_000), "still counting");
        assert_eq!(st.timer_stop(timer), Some(true));

        for id in [0x7777, sema as u32] {
            bytes[INFO as usize..INFO as usize + 4].copy_from_slice(&42u32.to_le_bytes());
            assert_eq!(
                cancel(&mut bytes, &mut st, id, INFO),
                SCE_KERNEL_ERROR_UNKNOWN_TIMER_ID
            );
            assert_eq!(word(&bytes), 42, "refusal writes nothing");
        }
        assert!(st.timer_delete(timer));
        bytes[INFO as usize..INFO as usize + 4].copy_from_slice(&42u32.to_le_bytes());
        assert_eq!(
            cancel(&mut bytes, &mut st, timer as u32, INFO),
            SCE_KERNEL_ERROR_UNKNOWN_TIMER_ID,
            "a deleted timer is unknown again"
        );
        assert_eq!(word(&bytes), 42);
    }

    #[test]
    fn timer_event_arms_fires_repeats_pulses_and_cancels() {
        const INFO: u32 = 0x1000;
        fn call(
            bytes: &mut [u8],
            st: &mut VitaState,
            nid: u32,
            regs_in: [u32; 5],
        ) -> (SvcOutcome, [u32; 5]) {
            let mut regs = [0u32; REG_COUNT];
            regs[..5].copy_from_slice(&regs_in);
            regs[SP] = 0xA00;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(bytes);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::super::dispatch(0, nid, &mut ctx, st);
            (out, regs[..5].try_into().unwrap())
        }
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        st.set_preemptive(true);
        st.set_current(1);
        let timer = st.create_timer("t", 0) as u32;
        let sema = st.create_sema("s", 0, 0, 1) as u32;
        let mut bytes = vec![0u8; 0x4000];
        let put = |b: &mut [u8], v: u64| {
            b[INFO as usize..INFO as usize + 8].copy_from_slice(&v.to_le_bytes());
        };
        let get =
            |b: &[u8]| u64::from_le_bytes(b[INFO as usize..INFO as usize + 8].try_into().unwrap());
        assert_eq!(st.timer_start(timer as i32), Some(false));

        // First call through dispatch with the raw NID: unhandled before this batch.
        put(&mut bytes, 5_000);
        let (out, regs) = call(&mut bytes, &mut st, 0x621D_293B, [timer, 0, INFO, 1, 0]);
        assert!(matches!(out, SvcOutcome::Continue));
        assert_eq!(regs[0], 0);
        let (_, regs) = call(&mut bytes, &mut st, 0x75B1_EB3E, [timer, INFO, 0, 0, 0]);
        assert_eq!(regs[0], 0);
        assert_eq!(get(&bytes), 5_000, "remaining before firing");

        // Poll before the deadline, then park a waiter on the timer.
        let (_, regs) = call(
            &mut bytes,
            &mut st,
            0x241F_3634,
            [timer, 0x8000, INFO, 0, 0],
        );
        assert_eq!(regs[0], SCE_KERNEL_ERROR_EVF_COND);
        let (out, _) = call(
            &mut bytes,
            &mut st,
            0x120F_03AF,
            [timer, 0x8000, INFO, 0, 0],
        );
        assert!(matches!(out, SvcOutcome::Block), "wait parks");
        assert_eq!(
            st.earliest_lwcond_deadline(),
            Some(st.now_us() + 5_000),
            "the armed event is a scheduler deadline"
        );
        st.advance_time_to(st.now_us() + 5_000);
        assert_eq!(st.take_wakes(), vec![1], "the event woke the waiter");
        let (_, regs) = call(
            &mut bytes,
            &mut st,
            0x241F_3634,
            [timer, 0x8000, INFO, 0, 0],
        );
        assert_eq!(regs[0], 0, "set-type event leaves the pattern set");

        // Repeat: clear, let two intervals elapse at once, it fires again.
        let (_, regs) = call(&mut bytes, &mut st, 0x7B2A_4B28, [timer, 0, 0, 0, 0]);
        assert_eq!(regs[0], 0);
        st.advance_time_to(st.now_us() + 10_000);
        let (_, regs) = call(
            &mut bytes,
            &mut st,
            0x241F_3634,
            [timer, 0x8000, INFO, 0, 0],
        );
        assert_eq!(regs[0], 0, "repeating event fired again");
        let (_, _) = call(&mut bytes, &mut st, 0x75B1_EB3E, [timer, INFO, 0, 0, 0]);
        assert!((1..=5_000).contains(&get(&bytes)), "next schedule is ahead");

        // Pulse: wakes the waiter without leaving the pattern set.
        call(&mut bytes, &mut st, 0x7B2A_4B28, [timer, 0, 0, 0, 0]);
        put(&mut bytes, 3_000);
        let (_, regs) = call(&mut bytes, &mut st, 0x621D_293B, [timer, 1, INFO, 0, 0]);
        assert_eq!(regs[0], 0);
        st.set_current(2);
        let (out, _) = call(
            &mut bytes,
            &mut st,
            0x120F_03AF,
            [timer, 0x8000, INFO, 0, 0],
        );
        assert!(matches!(out, SvcOutcome::Block));
        st.advance_time_to(st.now_us() + 3_000);
        assert_eq!(st.take_wakes(), vec![2], "pulse woke the waiter");
        let (_, regs) = call(
            &mut bytes,
            &mut st,
            0x241F_3634,
            [timer, 0x8000, INFO, 0, 0],
        );
        assert_eq!(
            regs[0], SCE_KERNEL_ERROR_EVF_COND,
            "pulse leaves nothing set"
        );

        // Cancel disarms and releases the waiter with WAIT_CANCEL.
        put(&mut bytes, 60_000);
        call(&mut bytes, &mut st, 0x621D_293B, [timer, 0, INFO, 0, 0]);
        st.set_current(3);
        let (out, _) = call(
            &mut bytes,
            &mut st,
            0x120F_03AF,
            [timer, 0x8000, INFO, 0, 0],
        );
        assert!(matches!(out, SvcOutcome::Block));
        let (_, regs) = call(&mut bytes, &mut st, 0x9CCF_768C, [timer, INFO, 0, 0, 0]);
        assert_eq!(regs[0], 0);
        assert_eq!(
            u32::from_le_bytes(bytes[INFO as usize..INFO as usize + 4].try_into().unwrap()),
            1,
            "one waiter cancelled"
        );
        assert_eq!(st.take_wakes(), vec![3]);
        assert_eq!(st.take_resume_code(3), Some(0x8002_8007));
        call(&mut bytes, &mut st, 0x75B1_EB3E, [timer, INFO, 0, 0, 0]);
        assert_eq!(get(&bytes), 0, "disarmed");

        // Refusals write nothing and arm nothing.
        put(&mut bytes, 1_000);
        for (id, kind, addr) in [
            (0x7777, 0, INFO),
            (sema, 0, INFO),
            (timer, 0, 0),
            (timer, 2, INFO),
        ] {
            let (_, regs) = call(&mut bytes, &mut st, 0x621D_293B, [id, kind, addr, 0, 0]);
            assert_ne!(regs[0], 0, "refused arm id={id:#x} kind={kind}");
        }
        let (_, regs) = call(&mut bytes, &mut st, 0x75B1_EB3E, [timer, 0, 0, 0, 0]);
        assert_ne!(regs[0], 0, "null remaining pointer refused");
        // A timer is not an event flag.
        let (_, regs) = call(&mut bytes, &mut st, 0xEC94_DFF7, [timer, 0x8000, 0, 0, 0]);
        assert_eq!(regs[0], SCE_KERNEL_ERROR_UNKNOWN_EVF_ID);

        // Stopped: the schedule pauses with the count.
        assert_eq!(st.timer_stop(timer as i32), Some(true));
        put(&mut bytes, 4_000);
        call(&mut bytes, &mut st, 0x621D_293B, [timer, 0, INFO, 0, 0]);
        st.advance_time_to(st.now_us() + 100_000);
        let (_, regs) = call(
            &mut bytes,
            &mut st,
            0x241F_3634,
            [timer, 0x8000, INFO, 0, 0],
        );
        assert_eq!(
            regs[0], SCE_KERNEL_ERROR_EVF_COND,
            "stopped timer does not fire"
        );
        assert_eq!(st.timer_start(timer as i32), Some(false));
        st.advance_time_to(st.now_us() + 4_000);
        let (_, regs) = call(
            &mut bytes,
            &mut st,
            0x241F_3634,
            [timer, 0x8000, INFO, 0, 0],
        );
        assert_eq!(regs[0], 0, "fires once the count reaches the schedule");

        // Delete releases a waiter with WAIT_DELETE; the uid is unknown after.
        call(&mut bytes, &mut st, 0x7B2A_4B28, [timer, 0, 0, 0, 0]);
        put(&mut bytes, 60_000);
        call(&mut bytes, &mut st, 0x621D_293B, [timer, 0, INFO, 0, 0]);
        st.set_current(4);
        let (out, _) = call(
            &mut bytes,
            &mut st,
            0x120F_03AF,
            [timer, 0x8000, INFO, 0, 0],
        );
        assert!(matches!(out, SvcOutcome::Block));
        assert!(st.timer_delete(timer as i32));
        assert_eq!(st.take_wakes(), vec![4]);
        assert_eq!(st.take_resume_code(4), Some(0x8002_8006));
        assert!(
            st.take_stat_writes().contains(&(INFO, 0x10)),
            "delete result is EVENT_ERROR"
        );
        let (_, regs) = call(
            &mut bytes,
            &mut st,
            0x241F_3634,
            [timer, 0x8000, INFO, 0, 0],
        );
        assert_eq!(regs[0], SCE_KERNEL_ERROR_UNKNOWN_EVF_ID);
    }

    #[test]
    fn timer_event_deadline_and_pulse_auto_reset() {
        const INFO: u32 = 0x1000;
        fn call(
            bytes: &mut [u8],
            st: &mut VitaState,
            nid: u32,
            regs_in: [u32; 4],
        ) -> (SvcOutcome, u32) {
            let mut regs = [0u32; REG_COUNT];
            regs[..4].copy_from_slice(&regs_in);
            regs[SP] = 0xA00;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(bytes);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::super::dispatch(0, nid, &mut ctx, st);
            (out, regs[0])
        }
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        st.set_preemptive(true);
        st.set_current(1);
        let mut bytes = vec![0u8; 0x4000];
        let put = |b: &mut [u8], v: u64| {
            b[INFO as usize..INFO as usize + 8].copy_from_slice(&v.to_le_bytes());
        };

        // The earliest armed timer has no waiter; the later one's deadline must
        // still reach the scheduler.
        let early = st.create_timer("early", 0);
        let late = st.create_timer("late", 0);
        assert_eq!(st.timer_start(early), Some(false));
        assert_eq!(st.timer_start(late), Some(false));
        put(&mut bytes, 1_000);
        call(&mut bytes, &mut st, 0x621D_293B, [early as u32, 0, INFO, 0]);
        put(&mut bytes, 9_000);
        call(&mut bytes, &mut st, 0x621D_293B, [late as u32, 0, INFO, 0]);
        let (out, _) = call(
            &mut bytes,
            &mut st,
            0x120F_03AF,
            [late as u32, 0x8000, INFO, 0],
        );
        assert!(matches!(out, SvcOutcome::Block));
        assert_eq!(st.earliest_lwcond_deadline(), Some(st.now_us() + 9_000));

        // Exact refusal codes from psp2/kernel/error.h.
        let (_, r) = call(&mut bytes, &mut st, 0x621D_293B, [late as u32, 0, 0, 0]);
        assert_eq!(r, 0x8002_0006, "ILLEGAL_ADDR");
        put(&mut bytes, 1_000);
        let (_, r) = call(&mut bytes, &mut st, 0x621D_293B, [late as u32, 2, INFO, 0]);
        assert_eq!(r, 0x8002_000C, "ILLEGAL_TYPE");

        // Pulse on an auto-reset timer releases one waiter, not every waiter.
        let auto = st.create_timer("auto", 0x100);
        assert_eq!(st.timer_start(auto), Some(false));
        put(&mut bytes, 2_000);
        call(&mut bytes, &mut st, 0x621D_293B, [auto as u32, 1, INFO, 0]);
        for thid in [2, 3] {
            st.set_current(thid);
            let (out, _) = call(
                &mut bytes,
                &mut st,
                0x120F_03AF,
                [auto as u32, 0x8000, INFO, 0],
            );
            assert!(matches!(out, SvcOutcome::Block));
        }
        st.advance_time_to(st.now_us() + 2_000);
        assert_eq!(st.take_wakes(), vec![2], "one pulse, one waiter");
    }

    #[test]
    fn wide_base_and_set_time_round_trip_and_refuse_unknown() {
        fn call(st: &mut VitaState, nid: u32, regs_in: [u32; 4]) -> [u32; 4] {
            let mut regs = [0u32; REG_COUNT];
            regs[..4].copy_from_slice(&regs_in);
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut bytes = vec![0u8; 0x4000];
            let mut mem = SliceMemory(&mut bytes);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            assert!(matches!(
                super::super::super::dispatch(0, nid, &mut ctx, st),
                SvcOutcome::Continue
            ));
            regs[..4].try_into().unwrap()
        }
        let wide = |r: [u32; 4]| u64::from(r[0]) | (u64::from(r[1]) << 32);
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        st.charge_cpu_quantum(100_000);
        let timer = st.create_timer("t", 0);
        let sema = st.create_sema("s", 0, 0, 1);

        // First calls through dispatch with the raw NIDs: unhandled before this batch.
        // The set takes its count from r2:r3, high word included.
        let banked = (3u64 << 32) | 7_000;
        let r = call(
            &mut st,
            0x273B_4A4D,
            [timer as u32, 0, banked as u32, (banked >> 32) as u32],
        );
        assert_eq!(r[0], 0);
        assert_eq!(st.timer_time_us(timer), Some(banked));
        let r = call(&mut st, 0x5DBC_1960, [timer as u32, 0, 0, 0]);
        assert_eq!(wide(r), 0, "stopped with a banked count");

        assert_eq!(st.timer_set_time_us(timer, 7_000), Some(banked));
        assert_eq!(st.timer_start(timer), Some(false));
        st.charge_cpu_quantum(5_000);
        let r = call(&mut st, 0x5DBC_1960, [timer as u32, 0, 0, 0]);
        assert_eq!(wide(r), 93_000, "100000 start less 7000 banked");
        let r = call(&mut st, 0x273B_4A4D, [timer as u32, 0, 1_000, 0]);
        assert_eq!(r[0], 0);
        st.charge_cpu_quantum(2_000);
        assert_eq!(st.timer_time_us(timer), Some(3_000), "keeps counting");
        assert_eq!(st.timer_stop(timer), Some(true));
        let r = call(&mut st, 0x5DBC_1960, [timer as u32, 0, 0, 0]);
        assert_eq!(wide(r), 0, "stopped again");

        for id in [0x7777, sema as u32] {
            let r = call(&mut st, 0x5DBC_1960, [id, 0, 0, 0]);
            assert_eq!(wide(r), 0, "unknown base reads zero");
            let r = call(&mut st, 0x273B_4A4D, [id, 0, 1, 0]);
            assert_eq!(r[0], SCE_KERNEL_ERROR_UNKNOWN_TIMER_ID);
        }
        assert!(st.timer_delete(timer));
        let r = call(&mut st, 0x5DBC_1960, [timer as u32, 0, 0, 0]);
        assert_eq!(wide(r), 0, "a deleted timer is unknown again");
        let r = call(&mut st, 0x273B_4A4D, [timer as u32, 0, 1, 0]);
        assert_eq!(r[0], SCE_KERNEL_ERROR_UNKNOWN_TIMER_ID);
    }

    #[test]
    fn get_timer_time_requires_a_non_null_output() {
        // `sceKernelGetTimerTime(timer_id, timer_time)`, dispatched by
        // raw NID: the published header makes the output pointer
        // non-NULL, so a null one is refused instead of succeeding.
        const GET_TIMER_TIME: u32 = 0x381D_C300;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let timer = st.create_timer("t", 0);
        assert_eq!(st.timer_set_time_us(timer, 7_000), Some(0));
        let mut bytes = vec![0xA5u8; 0x4000];
        let run = |st: &mut VitaState, bytes: &mut [u8], id: u32, out: u32| {
            let mut regs = [0u32; REG_COUNT];
            (regs[0], regs[1]) = (id, out);
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(bytes);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            assert!(matches!(
                super::super::super::dispatch(0, GET_TIMER_TIME, &mut ctx, st),
                SvcOutcome::Continue
            ));
            regs[0]
        };
        assert_eq!(run(&mut st, &mut bytes, timer as u32, INFO), 0);
        assert_eq!(
            u64::from_le_bytes(bytes[INFO as usize..INFO as usize + 8].try_into().unwrap()),
            7_000
        );
        assert_eq!(
            run(&mut st, &mut bytes, timer as u32, 0),
            SCE_KERNEL_ERROR_ILLEGAL_ADDR,
            "null output refused"
        );
        bytes[INFO as usize..INFO as usize + 8].fill(0xA5);
        assert_eq!(
            run(&mut st, &mut bytes, 0x7777, INFO),
            SCE_KERNEL_ERROR_UNKNOWN_TIMER_ID
        );
        assert!(bytes[INFO as usize..INFO as usize + 8]
            .iter()
            .all(|&x| x == 0xA5));
        assert_eq!(
            run(&mut st, &mut bytes, 0x7777, 0),
            SCE_KERNEL_ERROR_UNKNOWN_TIMER_ID,
            "unknown id wins over the null output"
        );
    }

    #[test]
    fn get_timer_base_answers_null_output_with_address_error() {
        // `sceKernelGetTimerBase(timer_id, base_time)`, dispatched by
        // raw NID: the published header makes the output pointer
        // non-NULL, so a null one gets the address error its sibling
        // timer reads answer, not the unknown-timer error.
        const GET_TIMER_BASE: u32 = 0x1F59_E04D;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let timer = st.create_timer("t", 0);
        assert_eq!(st.timer_set_time_us(timer, 7_000), Some(0));
        let mut bytes = vec![0xA5u8; 0x4000];
        let run = |st: &mut VitaState, bytes: &mut [u8], id: u32, out: u32| {
            let mut regs = [0u32; REG_COUNT];
            (regs[0], regs[1]) = (id, out);
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(bytes);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            assert!(matches!(
                super::super::super::dispatch(0, GET_TIMER_BASE, &mut ctx, st),
                SvcOutcome::Continue
            ));
            regs[0]
        };
        assert_eq!(run(&mut st, &mut bytes, timer as u32, INFO), 0);
        assert_eq!(
            u64::from_le_bytes(bytes[INFO as usize..INFO as usize + 8].try_into().unwrap()),
            0,
            "stopped with a banked count"
        );
        assert_eq!(
            run(&mut st, &mut bytes, timer as u32, 0),
            SCE_KERNEL_ERROR_ILLEGAL_ADDR,
            "null output refused"
        );
        bytes[INFO as usize..INFO as usize + 8].fill(0xA5);
        assert_eq!(
            run(&mut st, &mut bytes, 0x7777, INFO),
            SCE_KERNEL_ERROR_UNKNOWN_TIMER_ID
        );
        assert!(bytes[INFO as usize..INFO as usize + 8]
            .iter()
            .all(|&x| x == 0xA5));
        assert_eq!(
            run(&mut st, &mut bytes, 0x7777, 0),
            SCE_KERNEL_ERROR_UNKNOWN_TIMER_ID,
            "unknown id wins over the null output"
        );
    }

    #[test]
    fn set_timer_time_answers_null_pointer_with_address_error() {
        // `sceKernelSetTimerTime(timer_id, timer_time)`, dispatched by
        // raw NID: the published header makes the pointer non-NULL, so
        // a null one gets the address error its sibling timer calls
        // answer, not the unknown-timer error.
        const SET_TIMER_TIME: u32 = 0xFFAD_717F;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let timer = st.create_timer("t", 0);
        assert_eq!(st.timer_set_time_us(timer, 7_000), Some(0));
        let mut bytes = vec![0xA5u8; 0x4000];
        bytes[INFO as usize..INFO as usize + 8].copy_from_slice(&9_000u64.to_le_bytes());
        let run = |st: &mut VitaState, bytes: &mut [u8], id: u32, addr: u32| {
            let mut regs = [0u32; REG_COUNT];
            (regs[0], regs[1]) = (id, addr);
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(bytes);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            assert!(matches!(
                super::super::super::dispatch(0, SET_TIMER_TIME, &mut ctx, st),
                SvcOutcome::Continue
            ));
            regs[0]
        };
        assert_eq!(run(&mut st, &mut bytes, timer as u32, INFO), 0);
        assert_eq!(
            u64::from_le_bytes(bytes[INFO as usize..INFO as usize + 8].try_into().unwrap()),
            7_000,
            "previous count written back"
        );
        assert_eq!(st.timer_time_us(timer), Some(9_000));
        assert_eq!(
            run(&mut st, &mut bytes, timer as u32, 0),
            SCE_KERNEL_ERROR_ILLEGAL_ADDR,
            "null pointer refused"
        );
        assert_eq!(st.timer_time_us(timer), Some(9_000), "null changes nothing");
        bytes[INFO as usize..INFO as usize + 8].copy_from_slice(&42u64.to_le_bytes());
        assert_eq!(
            run(&mut st, &mut bytes, 0x7777, INFO),
            SCE_KERNEL_ERROR_UNKNOWN_TIMER_ID
        );
        assert_eq!(
            u64::from_le_bytes(bytes[INFO as usize..INFO as usize + 8].try_into().unwrap()),
            42,
            "refusal writes nothing"
        );
        assert_eq!(
            run(&mut st, &mut bytes, 0x7777, 0),
            SCE_KERNEL_ERROR_UNKNOWN_TIMER_ID,
            "unknown id wins over the null pointer"
        );
    }
}

#[cfg(test)]
mod event_flag_info_tests {
    use super::*;
    use crate::REG_COUNT;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};

    const INFO: u32 = 0x1000;

    /// The struct reads back the flag's own record at the vitasdk offsets, the caller's
    /// `size` is left alone, and an unknown uid is refused rather than answered with zeros.
    #[test]
    fn info_reports_the_flag_at_the_published_offsets() {
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut regs = [0u32; REG_COUNT];
        let mut vfp = [0u32; VFP_ARG_COUNT];
        let mut bytes = vec![0u8; 0x4000];
        let mut mem = SliceMemory(&mut bytes);
        let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
        let id = st.create_event_flag(0x5);
        st.name_event_flag(id, "Flag");
        st.record_event_flag_params(id, 0x200, 0x5);
        st.event_set(id, 0x30);
        ctx.write_u32(INFO, EVENT_FLAG_INFO_BYTES);
        ctx.write_u32(INFO + EVENT_FLAG_INFO_BYTES, 0xdead_beef); // the word past the struct
        (ctx.regs[0], ctx.regs[1]) = (id as u32, INFO);
        assert!(matches!(
            get_event_flag_info(&mut ctx, &mut st),
            SvcOutcome::Continue
        ));
        assert_eq!(ctx.regs[0], 0);
        assert_eq!(
            ctx.read_u32(INFO),
            EVENT_FLAG_INFO_BYTES,
            "size is the caller's"
        );
        assert_eq!(ctx.read_u32(INFO + 4), id as u32);
        assert_eq!(ctx.read_bytes(INFO + 8, 5), b"Flag\0");
        assert_eq!(ctx.read_u32(INFO + 0x28), 0x200, "attr");
        assert_eq!(ctx.read_u32(INFO + 0x2c), 0x5, "initPattern");
        assert_eq!(ctx.read_u32(INFO + 0x30), 0x35, "currentPattern");
        assert_eq!(ctx.read_u32(INFO + 0x34), 0, "numWaitThreads");
        assert_eq!(
            ctx.read_u32(INFO + EVENT_FLAG_INFO_BYTES),
            0xdead_beef,
            "nothing past the struct"
        );

        (ctx.regs[0], ctx.regs[1]) = (0x7777, INFO);
        assert!(matches!(
            get_event_flag_info(&mut ctx, &mut st),
            SvcOutcome::Continue
        ));
        assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_EVF_ID);
    }
}

#[cfg(test)]
mod simple_event_poll_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{REG_COUNT, SP};
    use crate::{SliceMemory, VFP_ARG_COUNT};

    const OUT: u32 = 0x900;
    const DATA: u32 = 0x910;
    const TIMEOUT: u32 = 0x920;
    const SP_ADDR: u32 = 0xA00;

    fn with<R>(f: impl FnOnce(&mut GuestCtx, &mut VitaState) -> R) -> R {
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        st.set_preemptive(true);
        st.set_current(1);
        let mut regs = [0u32; REG_COUNT];
        let mut vfp = [0u32; VFP_ARG_COUNT];
        let mut bytes = vec![0u8; 0x4000];
        let mut mem = SliceMemory(&mut bytes);
        let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
        f(&mut ctx, &mut st)
    }

    fn poll(ctx: &mut GuestCtx, st: &mut VitaState, uid: i32, bits: u32) -> u32 {
        ctx.regs[0] = uid as u32;
        ctx.regs[1] = bits;
        ctx.regs[2] = OUT;
        ctx.regs[3] = DATA;
        poll_event(ctx, st);
        ctx.regs[0]
    }

    // WaitEvent args; the timeout pointer is the fifth, on the stack.
    fn wait(
        ctx: &mut GuestCtx,
        st: &mut VitaState,
        uid: i32,
        bits: u32,
        timeout_us: Option<u32>,
    ) -> SvcOutcome {
        ctx.regs[0] = uid as u32;
        ctx.regs[1] = bits;
        ctx.regs[2] = OUT;
        ctx.regs[3] = DATA;
        ctx.regs[SP] = SP_ADDR;
        match timeout_us {
            Some(us) => {
                ctx.write_u32(TIMEOUT, us);
                ctx.write_u32(SP_ADDR, TIMEOUT);
            }
            None => ctx.write_u32(SP_ADDR, 0),
        }
        wait_event(ctx, st, false)
    }

    /// Unsatisfied: EVF_COND, a zero result pattern, and user data untouched. Satisfied:
    /// result pattern and user data, and the auto-reset clear applies, so a
    /// second poll is unsatisfied again.
    #[test]
    fn poll_event_reports_cond_then_match_and_auto_resets() {
        with(|ctx, st| {
            let uid = st.create_simple_event(VitaState::SIMPLE_EVENT_AUTO_RESET, 0x2);
            ctx.write_u32(OUT, 0xdead_beef);
            ctx.write_u32(DATA, 0xdead_beef);
            assert_eq!(poll(ctx, st, uid, 0x1), SCE_KERNEL_ERROR_EVF_COND);
            assert_eq!(ctx.read_u32(OUT), 0, "zero result on a failed poll");
            assert_eq!(
                ctx.read_u32(DATA),
                0xdead_beef,
                "no user data on a failed poll"
            );

            st.set_simple_event_data(uid, 0x1122_3344_5566_7788);
            st.event_set(uid, 0x3);
            assert_eq!(poll(ctx, st, uid, 0x1), 0);
            assert_eq!(ctx.read_u32(OUT), 0x1, "matched bits only");
            assert_eq!(ctx.read_u32(DATA), 0x5566_7788);
            assert_eq!(ctx.read_u32(DATA + 4), 0x1122_3344);
            ctx.write_u32(OUT, 0xdead_beef);
            assert_eq!(
                poll(ctx, st, uid, 0x1),
                SCE_KERNEL_ERROR_EVF_COND,
                "auto-reset cleared the matched bit"
            );
            assert_eq!(ctx.read_u32(OUT), 0, "failed poll zeroes result");
            assert_eq!(poll(ctx, st, uid, 0x2), 0, "unmatched bit survives");
            assert_eq!(ctx.read_u32(OUT), 0x2);
            let timer = st.create_timer("t", 0);
            ctx.write_u32(OUT, 0xdead_beef);
            ctx.write_u32(DATA, 0xdead_beef);
            assert_eq!(poll(ctx, st, timer, 0x1), SCE_KERNEL_ERROR_EVF_COND);
            assert_eq!(ctx.read_u32(OUT), 0, "timer failed poll zeroes result");
            assert_eq!(ctx.read_u32(DATA), 0xdead_beef, "timer user data untouched");
            ctx.write_u32(OUT, 0xdead_beef);
            assert_eq!(poll(ctx, st, 0x7777, 0x1), SCE_KERNEL_ERROR_UNKNOWN_EVF_ID);
            assert_eq!(
                ctx.read_u32(OUT),
                0xdead_beef,
                "unknown poll writes nothing"
            );
        });
    }

    /// Immediate match: matched bits only, auto-clear removes only those,
    /// and the timeout word is left unchanged.
    #[test]
    fn wait_event_immediate_match_reports_matched_bits_only() {
        with(|ctx, st| {
            let uid = st.create_simple_event(VitaState::SIMPLE_EVENT_AUTO_RESET, 0b110);
            assert!(matches!(
                wait(ctx, st, uid, 0b101, Some(5_000)),
                SvcOutcome::Continue
            ));
            assert_eq!(ctx.regs[0], 0);
            assert_eq!(ctx.read_u32(OUT), 0b100, "matched bits only");
            assert_eq!(st.event_pattern(uid), 0b010, "unmatched bit survives");
            assert_eq!(ctx.read_u32(TIMEOUT), 5_000, "timeout unchanged");

            // Without auto-clear the pattern is left intact.
            let plain = st.create_simple_event(0, 0b110);
            assert!(matches!(
                wait(ctx, st, plain, 0b100, None),
                SvcOutcome::Continue
            ));
            assert_eq!(ctx.read_u32(OUT), 0b100);
            assert_eq!(st.event_pattern(plain), 0b110);
        });
    }

    /// Parked match: matched bits and the remaining timeout are delivered
    /// through the stat-write channel at wake.
    #[test]
    fn wait_event_parked_wake_reports_matched_bits_and_remaining() {
        with(|ctx, st| {
            let uid = st.create_simple_event(VitaState::SIMPLE_EVENT_AUTO_RESET, 0b010);
            st.set_simple_event_data(uid, 0x1122_3344_5566_7788);
            assert!(matches!(
                wait(ctx, st, uid, 0b101, Some(5_000)),
                SvcOutcome::Block
            ));
            st.advance_time_to(st.now_us() + 2_000);
            assert!(st.take_wakes().is_empty(), "still parked");
            st.set_current(2);
            st.event_set_wake(uid, 0b111);
            assert_eq!(st.take_wakes(), vec![1]);
            assert_eq!(
                st.take_stat_writes(),
                vec![
                    (OUT, 0b101),
                    (DATA, 0x5566_7788),
                    (DATA + 4, 0x1122_3344),
                    (TIMEOUT, 3_000),
                ]
            );
            assert_eq!(st.event_pattern(uid), 0b010, "unmatched bit survives");
        });
    }

    /// Expiry writes 0 into the timeout word; a zero-timeout poll and the
    /// single-thread model answer WAIT_TIMEOUT without parking.
    #[test]
    fn wait_event_expiry_writes_zero_remaining() {
        with(|ctx, st| {
            let uid = st.create_simple_event(0, 0b010);
            assert!(matches!(
                wait(ctx, st, uid, 0b101, Some(500)),
                SvcOutcome::Block
            ));
            st.advance_time_to(st.now_us() + 500);
            assert_eq!(st.take_wakes(), vec![1]);
            let writes = st.take_stat_writes();
            assert!(writes.contains(&(OUT, 0)), "expiry result pattern is zero");
            assert!(writes.contains(&(TIMEOUT, 0)), "expired timeout reads 0");
            assert!(
                writes
                    .iter()
                    .all(|&(addr, _)| addr != DATA && addr != DATA + 4),
                "expiry leaves user data untouched"
            );
            assert_eq!(st.take_resume_code(1), Some(SCE_KERNEL_ERROR_WAIT_TIMEOUT));

            ctx.write_u32(OUT, 0xdead_beef);
            ctx.write_u32(DATA, 0xdead_beef);
            assert!(matches!(
                wait(ctx, st, uid, 0b101, Some(0)),
                SvcOutcome::Continue
            ));
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_WAIT_TIMEOUT);
            assert_eq!(ctx.read_u32(OUT), 0, "zero-timeout result pattern is zero");
            assert_eq!(ctx.read_u32(DATA), 0xdead_beef, "user data untouched");
            assert_eq!(ctx.read_u32(TIMEOUT), 0);

            st.set_preemptive(false);
            ctx.write_u32(OUT, 0xdead_beef);
            assert!(matches!(
                wait(ctx, st, uid, 0b101, Some(5_000)),
                SvcOutcome::Continue
            ));
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_WAIT_TIMEOUT);
            assert_eq!(ctx.read_u32(OUT), 0, "degenerate expiry result is zero");
            assert_eq!(ctx.read_u32(TIMEOUT), 0, "expired timeout reads 0");
        });
    }

    /// Cancel and delete release a blocked wait with its remaining timeout.
    #[test]
    fn wait_event_cancel_and_delete_write_remaining() {
        with(|ctx, st| {
            let timer = st.create_timer("t", 0);
            assert!(matches!(
                wait(ctx, st, timer, 0x8000, Some(4_000)),
                SvcOutcome::Block
            ));
            st.advance_time_to(st.now_us() + 1_500);
            assert_eq!(st.timer_cancel(timer), Some(1));
            assert_eq!(st.take_wakes(), vec![1]);
            assert_eq!(
                st.take_stat_writes(),
                vec![(OUT, 0x10), (DATA, 0), (DATA + 4, 0), (TIMEOUT, 2_500)],
                "timer cancel reports EVENT_ERROR and zeroed user data"
            );

            let uid = st.create_simple_event(VitaState::SIMPLE_EVENT_AUTO_RESET, 0);
            st.set_current(1);
            assert!(matches!(
                wait(ctx, st, uid, 0b001, Some(4_000)),
                SvcOutcome::Block
            ));
            st.advance_time_to(st.now_us() + 1_000);
            st.set_current(2);
            ctx.regs[0] = uid as u32;
            delete_simple_event(ctx, st);
            assert_eq!(ctx.regs[0], 0);
            assert_eq!(st.take_wakes(), vec![1]);
            assert!(
                st.take_stat_writes().contains(&(TIMEOUT, 3_000)),
                "delete delivers the remaining timeout"
            );
        });
    }

    /// A timer pulse wakes with matched bits only, clears only those from
    /// the stored pattern, and reports the remaining timeout.
    #[test]
    fn wait_event_timer_pulse_reports_matched_bits_and_remaining() {
        with(|ctx, st| {
            let timer = st.create_timer("t", VitaState::SIMPLE_EVENT_AUTO_RESET);
            assert_eq!(st.timer_start(timer), Some(false));
            assert_eq!(st.timer_set_event(timer, true, 2_000, false), Some(()));
            st.event_set(timer, 0b1_0000);
            assert!(matches!(
                wait(ctx, st, timer, 0x8001, Some(5_000)),
                SvcOutcome::Block
            ));
            st.advance_time_to(st.now_us() + 2_000);
            assert_eq!(st.take_wakes(), vec![1]);
            assert_eq!(
                st.take_stat_writes(),
                vec![(OUT, 0x8000), (DATA, 0), (DATA + 4, 0), (TIMEOUT, 3_000)]
            );
            assert_eq!(st.event_pattern(timer), 0b1_0000, "unmatched bit survives");
        });
    }

    /// Deleting an event releases its parked waiters (auto-reset included)
    /// instead of parking them for good.
    #[test]
    fn delete_simple_event_releases_waiters() {
        with(|ctx, st| {
            let uid = st.create_simple_event(VitaState::SIMPLE_EVENT_AUTO_RESET, 0);
            let mode = st.simple_event_mode(uid).unwrap();
            for (thid, out, data) in [(2, 0x1100, 0x1200), (3, 0x1110, 0x1210)] {
                st.set_current(thid);
                st.simple_event_block(uid, 0x1, mode, out, data, 0, 0, false);
            }
            // A zero wait pattern no set can satisfy is released too.
            st.set_current(4);
            st.simple_event_block(uid, 0, mode, 0x1120, 0x1220, 0, 0, false);
            // A waiter for the delete system bit is satisfied by the delete.
            st.set_current(5);
            st.simple_event_block(uid, 0x8, mode, 0x1130, 0x1230, 0, 0, false);
            // Auto-reset: the first delete waiter consumes the bit, so a
            // second one is released with WAIT_DELETE like the rest.
            st.set_current(6);
            st.simple_event_block(uid, 0x8, mode, 0x1140, 0x1240, 0, 0, false);
            st.set_simple_event_data(uid, 0x1122_3344_5566_7788);
            st.set_current(1);
            ctx.regs[0] = uid as u32;
            delete_simple_event(ctx, st);
            assert_eq!(ctx.regs[0], 0);
            let mut woke = st.take_wakes();
            woke.sort_unstable();
            assert_eq!(woke, vec![2, 3, 4, 5, 6]);
            let writes = st.take_stat_writes();
            for (out, data) in [
                (0x1100, 0x1200),
                (0x1110, 0x1210),
                (0x1120, 0x1220),
                (0x1140, 0x1240),
            ] {
                assert!(
                    writes.contains(&(out, 0x10)),
                    "delete result is EVENT_ERROR"
                );
                assert!(writes.contains(&(data, 0)) && writes.contains(&(data + 4, 0)));
            }
            assert!(writes.contains(&(0x1130, 0x8)), "delete bit reported");
            assert!(
                writes.contains(&(0x1230, 1)) && writes.contains(&(0x1234, 1)),
                "delete notification data is deleter thread and process, not stale data"
            );
            assert_eq!(st.take_resume_code(5), None, "delete bit wait succeeds");
            for thid in [2, 3, 4, 6] {
                assert_eq!(
                    st.take_resume_code(thid),
                    Some(crate::host_calls::SCE_KERNEL_ERROR_WAIT_DELETE)
                );
            }
            assert_eq!(poll(ctx, st, uid, 0x1), SCE_KERNEL_ERROR_UNKNOWN_EVF_ID);
        });
    }

    /// Closing a timer's last reference deletes it for its waiters, with
    /// the same EVENT_ERROR result as an explicit delete.
    #[test]
    fn close_timer_last_reference_reports_event_error() {
        with(|ctx, st| {
            let timer = st.create_timer("t", 0x80);
            let alias = st.open_timer("t").expect("an openable timer");
            let mode = st.timer_event_mode(timer).unwrap();
            st.set_current(2);
            st.simple_event_block(timer, 0x8000, mode, 0x1100, 0x1200, 0, 0, false);
            st.set_current(1);
            assert!(st.timer_delete(timer));
            assert!(st.take_wakes().is_empty(), "opened UID keeps it live");
            assert!(st.close_timer(alias));
            assert_eq!(st.take_wakes(), vec![2]);
            assert_eq!(
                st.take_resume_code(2),
                Some(crate::host_calls::SCE_KERNEL_ERROR_WAIT_DELETE)
            );
            let writes = st.take_stat_writes();
            assert!(
                writes.contains(&(0x1100, 0x10)),
                "delete result is EVENT_ERROR"
            );
            assert!(writes.contains(&(0x1200, 0)) && writes.contains(&(0x1204, 0)));
            let _ = ctx;
        });
    }
}

#[cfg(test)]
mod open_sync_tests {
    use super::*;
    use crate::REG_COUNT;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};

    const OPENABLE: u32 = 0x80;
    const NAME: u32 = 0x900;

    fn call(
        bytes: &mut [u8],
        st: &mut VitaState,
        handler: fn(&mut GuestCtx, &mut VitaState),
        args: [u32; 4],
    ) -> u32 {
        let mut regs = [0u32; REG_COUNT];
        regs[..4].copy_from_slice(&args);
        let mut vfp = [0u32; VFP_ARG_COUNT];
        let mut mem = SliceMemory(bytes);
        let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
        handler(&mut ctx, st);
        regs[0]
    }

    /// Open-by-name resolves only a live object created openable: a private
    /// same-name object neither shadows it nor becomes visible after delete.
    #[test]
    fn open_resolves_only_live_openable_named_sync_objects() {
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        st.set_preemptive(true);
        st.set_current(1);
        let mut bytes = vec![0u8; 0x4000];
        bytes[NAME as usize..NAME as usize + 7].copy_from_slice(b"shared\0");

        let _private_sema = st.create_sema("shared", 0, 0, 1);
        let sema = st.create_sema("shared", OPENABLE, 0, 1);
        let (mutex, _private_mutex) = {
            let mut regs = [0u32; REG_COUNT];
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(&mut bytes);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let private = st.create_mutex(&mut ctx, "shared", 0, 0);
            let open = st.create_mutex(&mut ctx, "shared", OPENABLE, 0);
            (open, private)
        };
        let _private_rwlock = st.create_rwlock("shared", 0);
        let rwlock = st.create_rwlock("shared", OPENABLE);
        let _private_cond = st.create_cond("shared", 0, mutex);
        let cond = call(
            &mut bytes,
            &mut st,
            create_cond,
            [NAME, OPENABLE, mutex as u32, 0],
        ) as i32;
        let private_evf = st.create_event_flag(0);
        st.name_event_flag(private_evf, "shared");
        st.record_event_flag_params(private_evf, 0, 0);
        let evf = st.create_event_flag(0);
        st.name_event_flag(evf, "shared");
        st.record_event_flag_params(evf, OPENABLE, 0);

        // Each open mints a fresh UID naming the openable object.
        let sema_alias = call(&mut bytes, &mut st, open_sema, [NAME, 0, 0, 0]) as i32;
        assert_ne!(sema_alias, sema);
        assert!(st.sema_exists(sema_alias));
        let mutex_alias = call(&mut bytes, &mut st, open_mutex, [NAME, 0, 0, 0]) as i32;
        assert_ne!(mutex_alias, mutex);
        assert!(st.mutex_exists(mutex_alias));
        let cond_alias = call(&mut bytes, &mut st, open_cond, [NAME, 0, 0, 0]) as i32;
        assert_ne!(cond_alias, cond);
        assert!(st.cond_exists(cond_alias));
        let rwlock_alias = call(&mut bytes, &mut st, open_rwlock, [NAME, 0, 0, 0]) as i32;
        assert_ne!(rwlock_alias, rwlock);
        assert!(st.rwlock_info(rwlock_alias).is_some());
        let evf_alias = call(&mut bytes, &mut st, open_event_flag, [NAME, 0, 0, 0]) as i32;
        assert_ne!(evf_alias, evf);
        assert!(st.evf_exists(evf_alias));
        assert_eq!(
            call(&mut bytes, &mut st, open_mutex, [0, 0, 0, 0]),
            SCE_KERNEL_ERROR_UNKNOWN_MUTEX_ID
        );

        assert!(st.delete_sema(sema));
        assert!(st.delete_rwlock(rwlock));
        assert!(st.delete_event_flag(evf));
        {
            let mut regs = [0u32; REG_COUNT];
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(&mut bytes);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            assert!(st.delete_cond(&mut ctx, cond));
            assert!(st.delete_mutex(&mut ctx, mutex));
        }
        // Deleting each creator leaves its opened UID live and the name
        // still resolving to the object; closing the opened UIDs ends them.
        assert_eq!(st.sema_by_name("shared"), Some(sema));
        assert!(st.sema_exists(sema_alias));
        assert_eq!(
            call(
                &mut bytes,
                &mut st,
                close_sema,
                [sema_alias as u32, 0, 0, 0]
            ),
            0
        );
        assert_eq!(
            call(
                &mut bytes,
                &mut st,
                close_rwlock,
                [rwlock_alias as u32, 0, 0, 0]
            ),
            0
        );
        assert_eq!(
            call(
                &mut bytes,
                &mut st,
                close_event_flag,
                [evf_alias as u32, 0, 0, 0]
            ),
            0
        );
        assert_eq!(
            call(
                &mut bytes,
                &mut st,
                close_cond,
                [cond_alias as u32, 0, 0, 0]
            ),
            0
        );
        assert_eq!(
            call(
                &mut bytes,
                &mut st,
                close_mutex,
                [mutex_alias as u32, 0, 0, 0]
            ),
            0
        );
        assert_eq!(st.sema_by_name("shared"), None);
        assert_eq!(st.mutex_by_name("shared"), None);
        assert_eq!(st.cond_by_name("shared"), None);
        assert_eq!(st.rwlock_by_name("shared"), None);
        assert_eq!(st.event_flag_by_name("shared"), None);
    }

    /// Each open mints its own UID for the same object, as timers already do:
    /// operations through any UID share the object, close releases only that
    /// UID, and the last close destroys it and releases its waiters.
    #[test]
    fn open_mints_alias_uids_and_close_counts_references() {
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        st.set_preemptive(true);
        st.set_current(1);
        let mut bytes = vec![0u8; 0x4000];
        bytes[NAME as usize..NAME as usize + 7].copy_from_slice(b"shared\0");

        let sema = st.create_sema("shared", OPENABLE, 0, 2);
        let alias = call(&mut bytes, &mut st, open_sema, [NAME, 0, 0, 0]) as i32;
        assert_ne!(alias, sema, "open returns a fresh UID, not the creator's");
        assert!(st.sema_exists(alias));
        st.sema_signal_wake(alias, 1);
        assert!(st.sema_try_acquire(sema, 1), "both UIDs share one count");
        // Deleting the creator's UID leaves the alias live and the deleted UID unknown.
        assert!(st.delete_sema(sema));
        assert!(!st.sema_exists(sema));
        assert!(st.sema_exists(alias));
        assert_eq!(
            call(&mut bytes, &mut st, close_sema, [sema as u32, 0, 0, 0]),
            SCE_KERNEL_ERROR_UNKNOWN_SEMA_ID,
            "close of a deleted creator is refused"
        );
        // A wrong-family close neither succeeds nor consumes the reference.
        assert_eq!(
            call(&mut bytes, &mut st, close_mutex, [alias as u32, 0, 0, 0]),
            SCE_KERNEL_ERROR_UNKNOWN_MUTEX_ID
        );
        assert!(st.sema_exists(alias));
        // The last close destroys the object.
        assert_eq!(
            call(&mut bytes, &mut st, close_sema, [alias as u32, 0, 0, 0]),
            0
        );
        assert!(!st.sema_exists(alias));
        assert_eq!(st.sema_by_name("shared"), None);

        // A waiter parked through an alias is released by the last close.
        let evf = st.create_event_flag(0);
        st.name_event_flag(evf, "shared");
        st.record_event_flag_params(evf, OPENABLE, 0);
        let evf_alias = call(&mut bytes, &mut st, open_event_flag, [NAME, 0, 0, 0]) as i32;
        assert_ne!(evf_alias, evf);
        st.set_current(2);
        st.evf_block(evf_alias, 0x1, 0, 0x1100, 0, 0, false);
        st.set_current(1);
        assert!(st.delete_event_flag(evf));
        assert!(st.take_wakes().is_empty(), "alias still holds the flag");
        assert_eq!(
            call(
                &mut bytes,
                &mut st,
                close_event_flag,
                [evf_alias as u32, 0, 0, 0]
            ),
            0
        );
        assert_eq!(st.take_wakes(), vec![2]);
        assert_eq!(
            st.take_resume_code(2),
            Some(crate::host_calls::SCE_KERNEL_ERROR_WAIT_DELETE)
        );
        assert!(!st.evf_exists(evf_alias));

        // Mutex and cond aliases share the object the same way, and a cond
        // bound through a mutex alias binds the mutex itself.
        let mutex = call(&mut bytes, &mut st, create_mutex, [NAME, OPENABLE, 0, 0]) as i32;
        let mutex_alias = call(&mut bytes, &mut st, open_mutex, [NAME, 0, 0, 0]) as i32;
        assert_ne!(mutex_alias, mutex);
        let cond = call(
            &mut bytes,
            &mut st,
            create_cond,
            [NAME, OPENABLE, mutex_alias as u32, 0],
        ) as i32;
        assert_eq!(st.cond_info(cond).expect("a live cond").2, mutex);
        let cond_alias = call(&mut bytes, &mut st, open_cond, [NAME, 0, 0, 0]) as i32;
        assert_ne!(cond_alias, cond);
        assert_eq!(
            call(&mut bytes, &mut st, delete_cond, [cond as u32, 0, 0, 0]),
            0
        );
        assert!(!st.cond_exists(cond));
        assert!(st.cond_exists(cond_alias));
        assert_eq!(
            call(
                &mut bytes,
                &mut st,
                close_cond,
                [cond_alias as u32, 0, 0, 0]
            ),
            0
        );
        assert!(!st.cond_exists(cond_alias));
        assert_eq!(
            call(&mut bytes, &mut st, delete_mutex, [mutex as u32, 0, 0, 0]),
            0
        );
        assert!(!st.mutex_exists(mutex));
        assert!(st.mutex_exists(mutex_alias));
        assert_eq!(
            call(
                &mut bytes,
                &mut st,
                close_mutex,
                [mutex_alias as u32, 0, 0, 0]
            ),
            0
        );
        assert!(!st.mutex_exists(mutex_alias));

        // Message pipes count references the same way.
        let pipe = st.new_uid();
        st.msg_pipe_create(pipe, "shared", OPENABLE, 64);
        let pipe_alias = st.open_msg_pipe("shared").expect("an openable pipe");
        assert_ne!(pipe_alias, pipe);
        st.msg_pipe_mut(pipe_alias)
            .expect("a live pipe")
            .extend([7u8]);
        assert_eq!(st.msg_pipe(pipe).map(|p| p.len()), Some(1));
        assert_eq!(st.delete_msg_pipe(pipe), Some(false));
        assert!(st.msg_pipe(pipe).is_none());
        assert!(st.msg_pipe(pipe_alias).is_some());
        assert!(st.close_msg_pipe(pipe_alias));
        assert!(st.msg_pipe(pipe_alias).is_none());
        assert!(!st.close_msg_pipe(pipe_alias));

        // A receiver parked through an alias after the creating UID was
        // deleted parks on the pipe itself, and the last close releases it.
        let pipe = st.new_uid();
        st.msg_pipe_create(pipe, "shared", OPENABLE, 64);
        let pipe_alias = st.open_msg_pipe("shared").expect("an openable pipe");
        assert_eq!(st.delete_msg_pipe(pipe), Some(false));
        st.set_current(2);
        st.msgpipe_block(pipe_alias, 0x200, 4, true, 0, None);
        st.set_current(1);
        assert_eq!(
            st.msg_pipe_info(pipe_alias).map(|i| i.4),
            Some(1),
            "the receiver is parked on the pipe, not on a deleted UID"
        );
        assert_eq!(
            st.delete_msg_pipe(pipe_alias),
            None,
            "delete refuses an opened UID"
        );
        assert!(st.close_msg_pipe(pipe_alias));
        assert_eq!(st.take_wakes(), vec![2]);

        // Delete through an alias is refused; deleting the creator and
        // closing the alias ends the lock.
        let rwlock = st.create_rwlock("shared", OPENABLE);
        let rw_alias = call(&mut bytes, &mut st, open_rwlock, [NAME, 0, 0, 0]) as i32;
        assert_ne!(rw_alias, rwlock);
        assert!(!st.delete_rwlock(rw_alias));
        assert!(st.rwlock_info(rw_alias).is_some());
        assert!(st.delete_rwlock(rwlock));
        assert!(st.rwlock_info(rwlock).is_none());
        assert!(st.rwlock_info(rw_alias).is_some());
        assert_eq!(
            call(
                &mut bytes,
                &mut st,
                close_rwlock,
                [rw_alias as u32, 0, 0, 0]
            ),
            0
        );
        assert!(st.rwlock_info(rw_alias).is_none());
    }

    /// Delete ends the creating UID and close ends an opened one; each
    /// refuses the other kind with the family's unknown-id error and
    /// consumes nothing. Deleting the creator while an opened UID lives
    /// leaves the object live for that UID, and its last close destroys it.
    #[test]
    fn delete_takes_creator_uid_and_close_takes_opened_uid() {
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        st.set_preemptive(true);
        st.set_current(1);
        let mut bytes = vec![0u8; 0x4000];
        bytes[NAME as usize..NAME as usize + 7].copy_from_slice(b"shared\0");

        let sema = st.create_sema("shared", OPENABLE, 0, 2);
        let alias = call(&mut bytes, &mut st, open_sema, [NAME, 0, 0, 0]) as i32;
        assert_eq!(
            call(&mut bytes, &mut st, close_sema, [sema as u32, 0, 0, 0]),
            SCE_KERNEL_ERROR_UNKNOWN_SEMA_ID,
            "close refuses the creating UID"
        );
        assert!(st.sema_exists(sema), "refusal consumes nothing");
        assert!(!st.delete_sema(alias), "delete refuses an opened UID");
        assert!(st.sema_exists(alias), "refusal consumes nothing");
        assert!(st.delete_sema(sema), "delete ends the creating UID");
        assert!(!st.sema_exists(sema));
        assert!(st.sema_exists(alias), "opened UID keeps the object live");
        assert!(!st.delete_sema(sema), "creator already gone");
        assert_eq!(
            call(&mut bytes, &mut st, close_sema, [alias as u32, 0, 0, 0]),
            0
        );
        assert!(!st.sema_exists(alias), "last close destroys it");

        // Timers follow the same kind rule.
        let timer = st.create_timer("shared", OPENABLE);
        let timer_alias = st.open_timer("shared").expect("an openable timer");
        assert!(!st.close_timer(timer), "close refuses the creating UID");
        assert!(st.timer_exists(timer));
        assert!(
            !st.timer_delete(timer_alias),
            "delete refuses an opened UID"
        );
        assert!(st.timer_exists(timer_alias));
        assert!(st.timer_delete(timer), "delete ends the creating UID");
        assert!(!st.timer_exists(timer));
        assert!(st.timer_exists(timer_alias), "opened UID keeps it live");
        assert!(st.close_timer(timer_alias), "last close destroys it");
        assert!(!st.timer_exists(timer_alias));
    }

    #[test]
    fn underscore_mutex_spellings_dispatch_like_sce_forms() {
        // Underscore mutex exports: same signatures as the sce forms.
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        st.set_preemptive(true);
        st.set_current(1);
        let mut bytes = vec![0u8; 0x4000];
        bytes[0x100..0x104].copy_from_slice(b"mtx\0");
        let run = |st: &mut VitaState, bytes: &mut [u8], nid: u32, args: [u32; 4]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..4].copy_from_slice(&args);
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(bytes);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::super::dispatch(0, nid, &mut ctx, st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            regs[0] as i32
        };
        // _sceKernelCreateMutex (recursive, init 0), lock both spellings.
        let id = run(&mut st, &mut bytes, 0x9266_7AE5, [0x100, 2, 0, 0]);
        assert!(id > 0, "create mutex {id:#x}");
        assert_eq!(
            run(&mut st, &mut bytes, 0x7FA9_45AD, [id as u32, 1, 0, 0]),
            0
        );
        assert_eq!(
            run(&mut st, &mut bytes, 0xDB9F_5333, [id as u32, 1, 0, 0]),
            0
        );
        // _sceKernelCreateLwMutex / LockLwMutex / DeleteLwMutex.
        assert_eq!(
            run(&mut st, &mut bytes, 0xB84E_F718, [0x400, 0x100, 2, 0]),
            0
        );
        assert_eq!(run(&mut st, &mut bytes, 0x9C57_2180, [0x400, 1, 0, 0]), 0);
        assert_eq!(run(&mut st, &mut bytes, 0x9126_2C5F, [0x400, 0, 0, 0]), 0);
    }

    #[test]
    fn underscore_cond_spellings_dispatch_like_sce_forms() {
        // Underscore cond exports: same signatures as the sce forms.
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        st.set_preemptive(true);
        st.set_current(1);
        let mut bytes = vec![0u8; 0x4000];
        bytes[0x100..0x104].copy_from_slice(b"mtx\0");
        bytes[0x200..0x205].copy_from_slice(b"cond\0");
        // Timeout word at 0x300 stays zero: a poll, answered WAIT_TIMEOUT.
        let run = |st: &mut VitaState, bytes: &mut [u8], nid: u32, args: [u32; 4]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..4].copy_from_slice(&args);
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(bytes);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::super::dispatch(0, nid, &mut ctx, st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            regs[0] as i32
        };
        // sceKernelCreateMutex, then _sceKernelCreateCond on it.
        let mutex = run(&mut st, &mut bytes, 0xED53_334A, [0x100, 2, 0, 0]);
        assert!(mutex > 0, "create mutex {mutex:#x}");
        let cond = run(
            &mut st,
            &mut bytes,
            0xCC14_FA59,
            [0x200, 0, mutex as u32, 0],
        );
        assert!(cond > 0, "create cond {cond:#x}");
        // Both wait spellings poll to WAIT_TIMEOUT without parking.
        let timeout = SCE_KERNEL_ERROR_WAIT_TIMEOUT as i32;
        assert_eq!(
            run(&mut st, &mut bytes, 0x0407_95C7, [cond as u32, 0x300, 0, 0]),
            timeout
        );
        assert_eq!(
            run(&mut st, &mut bytes, 0x452B_0AB3, [cond as u32, 0x300, 0, 0]),
            timeout
        );
    }

    #[test]
    fn underscore_sema_spellings_dispatch_like_sce_forms() {
        // Underscore semaphore exports: same signatures as the sce forms.
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        st.set_preemptive(true);
        st.set_current(1);
        let mut bytes = vec![0u8; 0x4000];
        bytes[0x100..0x105].copy_from_slice(b"sema\0");
        // Timeout word at 0x300 stays zero: a poll, answered WAIT_TIMEOUT.
        // Waiter word at 0x304 starts as a sentinel the cancel must overwrite.
        bytes[0x304..0x308].copy_from_slice(&0x7FFF_FFFFu32.to_le_bytes());
        let run = |st: &mut VitaState, bytes: &mut [u8], nid: u32, args: [u32; 4]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..4].copy_from_slice(&args);
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(bytes);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::super::dispatch(0, nid, &mut ctx, st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            regs[0] as i32
        };
        // sceKernelCreateSema, init 2 of max 4; both wait spellings take one.
        let sema = run(&mut st, &mut bytes, 0x1BD6_7366, [0x100, 0, 2, 4]);
        assert!(sema > 0, "create sema {sema:#x}");
        assert_eq!(
            run(&mut st, &mut bytes, 0x4538_9B6B, [sema as u32, 1, 0x300, 0]),
            0
        );
        assert_eq!(
            run(&mut st, &mut bytes, 0xF8E0_6784, [sema as u32, 1, 0x300, 0]),
            0
        );
        // Count is now zero: both spellings poll to WAIT_TIMEOUT.
        let timeout = SCE_KERNEL_ERROR_WAIT_TIMEOUT as i32;
        assert_eq!(
            run(&mut st, &mut bytes, 0x4538_9B6B, [sema as u32, 1, 0x300, 0]),
            timeout
        );
        assert_eq!(
            run(&mut st, &mut bytes, 0xF8E0_6784, [sema as u32, 1, 0x300, 0]),
            timeout
        );
        // _sceKernelCancelSema resets the count to 3, reporting no waiters.
        assert_eq!(
            run(&mut st, &mut bytes, 0x1CAF_805D, [sema as u32, 3, 0x304, 0]),
            0
        );
        assert_eq!(
            u32::from_le_bytes(bytes[0x304..0x308].try_into().unwrap()),
            0
        );
        // The reset count is really there: a wait for 3 succeeds at once.
        assert_eq!(
            run(&mut st, &mut bytes, 0x4538_9B6B, [sema as u32, 3, 0x300, 0]),
            0
        );
    }

    #[test]
    fn underscore_event_flag_spellings_dispatch_like_sce_forms() {
        // Underscore event flag exports: same signatures as the sce forms.
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        st.set_preemptive(true);
        st.set_current(1);
        let mut bytes = vec![0u8; 0x4000];
        bytes[0x100..0x105].copy_from_slice(b"evf\0\0");
        // Out word at 0x300 and waiter word at 0x304 start as sentinels.
        // Timeout word at 0x308 stays zero: a poll, answered WAIT_TIMEOUT.
        bytes[0x300..0x304].copy_from_slice(&0x7FFF_FFFFu32.to_le_bytes());
        bytes[0x304..0x308].copy_from_slice(&0x7FFF_FFFFu32.to_le_bytes());
        let run = |st: &mut VitaState, bytes: &mut [u8], nid: u32, args: [u32; 5]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..4].copy_from_slice(&args[..4]);
            // The fifth argument rides the stack.
            regs[13] = 0x380;
            bytes[0x380..0x384].copy_from_slice(&args[4].to_le_bytes());
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(bytes);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::super::dispatch(0, nid, &mut ctx, st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            regs[0] as i32
        };
        // _sceKernelCreateEventFlag, initial pattern 0b101.
        let evf = run(&mut st, &mut bytes, 0x38AA_5E8E, [0x100, 0, 0b101, 0, 0]);
        assert!(evf > 0, "create event flag {evf:#x}");
        // _sceKernelPollEventFlag: bit 0 set, out receives the pattern.
        assert_eq!(
            run(&mut st, &mut bytes, 0xDAB1_B1C8, [evf as u32, 0b001, 0, 0x300, 0]),
            0
        );
        assert_eq!(
            u32::from_le_bytes(bytes[0x300..0x304].try_into().unwrap()),
            0b101
        );
        // Bit 1 is clear: the poll refuses instead of parking.
        assert_eq!(
            run(&mut st, &mut bytes, 0xDAB1_B1C8, [evf as u32, 0b010, 0, 0x300, 0]),
            SCE_KERNEL_ERROR_EVF_COND as i32
        );
        // _sceKernelWaitEventFlagCB with a zero timeout word polls the same way,
        // reporting the current pattern through outBits on expiry.
        bytes[0x300..0x304].copy_from_slice(&0x7FFF_FFFFu32.to_le_bytes());
        let timeout = SCE_KERNEL_ERROR_WAIT_TIMEOUT as i32;
        assert_eq!(
            run(
                &mut st,
                &mut bytes,
                0x401E_0C68,
                [evf as u32, 0b010, 0, 0x300, 0x308]
            ),
            timeout
        );
        assert_eq!(
            u32::from_le_bytes(bytes[0x300..0x304].try_into().unwrap()),
            0b101,
            "zero-timeout expiry reports the current pattern"
        );
        assert_eq!(
            run(
                &mut st,
                &mut bytes,
                0x401E_0C68,
                [evf as u32, 0b100, 0, 0x300, 0x308]
            ),
            0
        );
        // _sceKernelCancelEventFlag sets the pattern, reporting no waiters.
        assert_eq!(
            run(&mut st, &mut bytes, 0xF76F_3056, [evf as u32, 0b010, 0x304, 0, 0]),
            0
        );
        assert_eq!(
            u32::from_le_bytes(bytes[0x304..0x308].try_into().unwrap()),
            0
        );
        // The cancel pattern is really there: bit 1 now polls satisfied.
        assert_eq!(
            run(&mut st, &mut bytes, 0xDAB1_B1C8, [evf as u32, 0b010, 0, 0x300, 0]),
            0
        );
        assert_eq!(
            u32::from_le_bytes(bytes[0x300..0x304].try_into().unwrap()),
            0b010
        );
    }

    #[test]
    fn underscore_rwlock_spellings_dispatch_like_sce_forms() {
        // Underscore rwlock exports: same signatures as the sce forms.
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        st.set_preemptive(true);
        st.set_current(1);
        let mut bytes = vec![0u8; 0x4000];
        bytes[0x100..0x103].copy_from_slice(b"rw\0");
        // Timeout word at 0x300 stays zero: a poll, answered WAIT_TIMEOUT.
        let run = |st: &mut VitaState, bytes: &mut [u8], nid: u32, args: [u32; 4]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..4].copy_from_slice(&args);
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(bytes);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::super::dispatch(0, nid, &mut ctx, st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            regs[0] as i32
        };
        // _sceKernelCreateRWLock, recursive, no options.
        let id = run(&mut st, &mut bytes, 0xB187_7F5E, [0x100, 2, 0, 0]);
        assert!(id > 0, "create rwlock {id:#x}");
        // Both read spellings take the lock, depth two for this thread.
        assert_eq!(run(&mut st, &mut bytes, 0x7EB9_E8B5, [id as u32, 0, 0, 0]), 0);
        assert_eq!(run(&mut st, &mut bytes, 0x5D86_D763, [id as u32, 0, 0, 0]), 0);
        let info = st.rwlock_info(id).expect("a live rwlock");
        assert_eq!((info.2, info.3), (2, 0), "two reads, no writer");
        // Both write spellings upgrade the same recursive lock.
        assert_eq!(run(&mut st, &mut bytes, 0x8019_1FAA, [id as u32, 0, 0, 0]), 0);
        assert_eq!(run(&mut st, &mut bytes, 0xDBD0_9B09, [id as u32, 0, 0, 0]), 0);
        let info = st.rwlock_info(id).expect("a live rwlock");
        assert_eq!((info.2, info.3), (2, 1), "write depth two, caller owns it");
        // No underscore unlock exists: the sce forms release both depths.
        for _ in 0..2 {
            assert_eq!(run(&mut st, &mut bytes, 0xB415_1397, [id as u32, 0, 0, 0]), 0);
            assert_eq!(run(&mut st, &mut bytes, 0x3EF9_1145, [id as u32, 0, 0, 0]), 0);
        }
        assert_eq!(st.rwlock_info(id).expect("a live rwlock").2, 0);
        // Another thread writes; this one polls both CB spellings in vain.
        st.set_current(2);
        assert_eq!(run(&mut st, &mut bytes, 0x8019_1FAA, [id as u32, 0, 0, 0]), 0);
        st.set_current(1);
        let timeout = SCE_KERNEL_ERROR_WAIT_TIMEOUT as i32;
        assert_eq!(
            run(&mut st, &mut bytes, 0x5D86_D763, [id as u32, 0x300, 0, 0]),
            timeout
        );
        assert_eq!(
            run(&mut st, &mut bytes, 0xDBD0_9B09, [id as u32, 0x300, 0, 0]),
            timeout
        );
        // Once released, the plain read spelling takes it again.
        st.set_current(2);
        assert_eq!(run(&mut st, &mut bytes, 0xB415_1397, [id as u32, 0, 0, 0]), 0);
        st.set_current(1);
        assert_eq!(run(&mut st, &mut bytes, 0x7EB9_E8B5, [id as u32, 0, 0, 0]), 0);
        assert_eq!(run(&mut st, &mut bytes, 0x3EF9_1145, [id as u32, 0, 0, 0]), 0);
        // An unknown id is refused with the family error, not success.
        assert_eq!(
            run(&mut st, &mut bytes, 0x7EB9_E8B5, [0x7777, 0, 0, 0]),
            SCE_KERNEL_ERROR_UNKNOWN_RW_LOCK_ID as i32
        );
    }

    #[test]
    fn underscore_timer_appmgr_spellings_dispatch_like_sce_forms() {
        // Underscore timer/appmgr exports: same signatures as the sce forms.
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        st.set_current(1);
        let mut bytes = vec![0xA5u8; 0x4000];
        bytes[0x100..0x103].copy_from_slice(b"tm\0");
        let run = |st: &mut VitaState, bytes: &mut [u8], nid: u32, args: [u32; 3]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..3].copy_from_slice(&args);
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(bytes);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::super::dispatch(0, nid, &mut ctx, st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            regs[0] as i32
        };
        // _sceKernelCreateTimer makes a real timer the sce form can read.
        let id = run(&mut st, &mut bytes, 0x79BA_0A6D, [0x100, 0, 0]);
        assert!(id > 0, "create timer {id:#x}");
        assert_eq!(run(&mut st, &mut bytes, 0x381D_C300, [id as u32, 0x300, 0]), 0);
        assert_eq!(&bytes[0x300..0x308], &[0u8; 8], "fresh timer reads zero");
        // _sceAppMgrReceiveSystemEvent zeroes the 64-byte event, no more.
        assert_eq!(run(&mut st, &mut bytes, 0x7240_375B, [0x400, 0, 0]), 0);
        assert_eq!(&bytes[0x400..0x440], &[0u8; 64]);
        assert_eq!(bytes[0x440], 0xA5, "past the event is untouched");
        // __sceAppMgrGetAppState zeroes len bytes, capped at the struct.
        assert_eq!(
            run(&mut st, &mut bytes, 0x210C_0046, [0x500, 0x80, 0x0360_0011]),
            0
        );
        assert_eq!(&bytes[0x500..0x580], &[0u8; 0x80]);
        assert_eq!(bytes[0x580], 0xA5, "past the state is untouched");
        assert_eq!(run(&mut st, &mut bytes, 0x210C_0046, [0, 0x80, 0]), 0);
    }

    #[test]
    fn underscore_get_mutex_info_requires_full_info_size() {
        // `_sceKernelGetMutexInfo(id, info, opt)` requires the opt block,
        // whose info_size is the number of bytes to copy to and from info
        // and whose unused word is ignored; only the full 0x3C-byte info
        // is answered, exactly as the sce form.
        const INVALID_ARGUMENT: i32 = 0x8002_0005u32 as i32;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        st.set_preemptive(true);
        st.set_current(1);
        let mut bytes = vec![0xA5u8; 0x4000];
        bytes[0x100..0x104].copy_from_slice(b"mtx\0");
        let run = |st: &mut VitaState, bytes: &mut [u8], nid: u32, args: [u32; 4]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..4].copy_from_slice(&args);
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(bytes);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::super::dispatch(0, nid, &mut ctx, st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            regs[0] as i32
        };
        let w = |bytes: &[u8], a: usize| u32::from_le_bytes(bytes[a..a + 4].try_into().unwrap());
        let put = |bytes: &mut [u8], a: usize, v: u32| {
            bytes[a..a + 4].copy_from_slice(&v.to_le_bytes());
        };
        // sceKernelCreateMutex, recursive, init count 1.
        let id = run(&mut st, &mut bytes, 0xED53_334A, [0x100, 2, 1, 0]);
        assert!(id > 0, "create mutex {id:#x}");
        // Opt block at 0x400: { info_size, unused sentinel }.
        put(&mut bytes, 0x404, 0xDEAD_BEEF);
        // A null opt block is refused, writing nothing.
        assert_eq!(
            run(&mut st, &mut bytes, 0xE8CC_3DF0, [id as u32, 0x300, 0, 0]),
            INVALID_ARGUMENT
        );
        assert_eq!(&bytes[0x300..0x33C], &[0xA5u8; 0x3C]);
        // A partial or oversized info_size is refused, writing nothing.
        for size in [0x38u32, 0x40] {
            put(&mut bytes, 0x400, size);
            assert_eq!(
                run(
                    &mut st,
                    &mut bytes,
                    0xE8CC_3DF0,
                    [id as u32, 0x300, 0x400, 0]
                ),
                INVALID_ARGUMENT
            );
            assert_eq!(&bytes[0x300..0x33C], &[0xA5u8; 0x3C]);
        }
        // The full size answers exactly as the sce form.
        put(&mut bytes, 0x400, 0x3C);
        assert_eq!(
            run(
                &mut st,
                &mut bytes,
                0xE8CC_3DF0,
                [id as u32, 0x300, 0x400, 0]
            ),
            0
        );
        assert_eq!((w(&bytes, 0x300), w(&bytes, 0x304)), (0x3C, id as u32));
        assert_eq!(&bytes[0x308..0x30C], b"mtx\0");
        assert_eq!(
            (
                w(&bytes, 0x328),
                w(&bytes, 0x32C),
                w(&bytes, 0x330),
                w(&bytes, 0x334),
                w(&bytes, 0x338)
            ),
            (2, 1, 1, 1, 0),
            "attr, init, current, owner, waiters"
        );
        assert_eq!(bytes[0x33C], 0xA5, "past the info is untouched");
        assert_eq!(w(&bytes, 0x404), 0xDEAD_BEEF, "unused word untouched");
        // An unknown id and a null info keep the sce form's answer.
        put(&mut bytes, 0x300, 0xA5A5_A5A5);
        assert_eq!(
            run(&mut st, &mut bytes, 0xE8CC_3DF0, [0x7777, 0x300, 0x400, 0]),
            SCE_KERNEL_ERROR_UNKNOWN_MUTEX_ID as i32
        );
        assert_eq!(w(&bytes, 0x300), 0xA5A5_A5A5);
        assert_eq!(
            run(&mut st, &mut bytes, 0xE8CC_3DF0, [id as u32, 0, 0x400, 0]),
            SCE_KERNEL_ERROR_UNKNOWN_MUTEX_ID as i32
        );
    }

    /// Info through an opened UID reports the opened attribute bit
    /// (0x80000) over the creation attr; through the creating UID it does
    /// not, even while opened UIDs are live.
    #[test]
    fn info_through_opened_uid_reports_opened_attr() {
        const OPENED: u32 = 0x0008_0000;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        st.set_preemptive(true);
        st.set_current(1);
        let mut bytes = vec![0u8; 0x4000];

        let sema = st.create_sema("shared", OPENABLE, 0, 1);
        let sema_alias = st.open_sema("shared").expect("openable sema");
        assert_eq!(st.sema_info(sema).map(|i| i.1), Some(OPENABLE));
        assert_eq!(
            st.sema_info(sema_alias).map(|i| i.1),
            Some(OPENABLE | OPENED)
        );

        let mutex = {
            let mut regs = [0u32; REG_COUNT];
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(&mut bytes);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            st.create_mutex(&mut ctx, "shared", OPENABLE, 0)
        };
        let mutex_alias = st.open_mutex("shared").expect("openable mutex");
        let mut regs = [0u32; REG_COUNT];
        let mut vfp = [0u32; VFP_ARG_COUNT];
        let mut mem = SliceMemory(&mut bytes);
        let ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
        assert_eq!(st.mutex_info(&ctx, mutex).map(|i| i.1), Some(OPENABLE));
        assert_eq!(
            st.mutex_info(&ctx, mutex_alias).map(|i| i.1),
            Some(OPENABLE | OPENED)
        );

        let rwlock = st.create_rwlock("shared", OPENABLE);
        let rwlock_alias = st.open_rwlock("shared").expect("openable rwlock");
        assert_eq!(st.rwlock_info(rwlock).map(|i| i.1), Some(OPENABLE));
        assert_eq!(
            st.rwlock_info(rwlock_alias).map(|i| i.1),
            Some(OPENABLE | OPENED)
        );

        let evf = st.create_event_flag(0);
        st.name_event_flag(evf, "shared");
        st.record_event_flag_params(evf, OPENABLE, 0);
        let evf_alias = st.open_event_flag("shared").expect("openable evf");
        assert_eq!(st.event_flag_info(evf).map(|i| i.0), Some(OPENABLE));
        assert_eq!(
            st.event_flag_info(evf_alias).map(|i| i.0),
            Some(OPENABLE | OPENED)
        );

        let pipe = st.new_uid();
        st.msg_pipe_create(pipe, "shared", OPENABLE, 16);
        let pipe_alias = st.open_msg_pipe("shared").expect("openable pipe");
        assert_eq!(st.msg_pipe_info(pipe).map(|i| i.1), Some(OPENABLE));
        assert_eq!(
            st.msg_pipe_info(pipe_alias).map(|i| i.1),
            Some(OPENABLE | OPENED)
        );

        // Cond info is the exception: it reports the creation attr
        // through either UID, with no opened bit.
        let cond = st.create_cond("shared", OPENABLE, mutex);
        let cond_alias = st.open_cond("shared").expect("openable cond");
        assert_eq!(st.cond_info(cond).map(|i| i.1), Some(OPENABLE));
        assert_eq!(st.cond_info(cond_alias).map(|i| i.1), Some(OPENABLE));

        let timer = st.create_timer("shared", OPENABLE);
        let timer_alias = st.open_timer("shared").expect("named timer");
        assert_eq!(st.timer_info(timer).map(|i| i.1), Some(OPENABLE));
        assert_eq!(
            st.timer_info(timer_alias).map(|i| i.1),
            Some(OPENABLE | OPENED)
        );

        // Deleting the creating UID makes its info unknown while the
        // opened UID still reports, opened bit included.
        assert!(st.delete_sema(sema));
        assert!(st.sema_info(sema).is_none());
        assert_eq!(
            st.sema_info(sema_alias).map(|i| i.1),
            Some(OPENABLE | OPENED)
        );
        assert!(st.timer_delete(timer));
        assert!(st.timer_info(timer).is_none());
        assert_eq!(
            st.timer_info(timer_alias).map(|i| i.1),
            Some(OPENABLE | OPENED)
        );
    }
}

#[cfg(test)]
mod timer_callback_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{REG_COUNT, SP, SliceMemory, VFP_ARG_COUNT};

    fn call(bytes: &mut [u8], st: &mut VitaState, nid: u32, args: [u32; 5]) -> (SvcOutcome, u32) {
        let mut regs = [0u32; REG_COUNT];
        regs[..5].copy_from_slice(&args);
        regs[SP] = 0xA00;
        // The fifth argument arrives on the stack.
        bytes[0xA00..0xA04].copy_from_slice(&args[4].to_le_bytes());
        let mut vfp = [0u32; VFP_ARG_COUNT];
        let mut mem = SliceMemory(bytes);
        let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
        let out = super::super::super::dispatch(0, nid, &mut ctx, st);
        (out, regs[0])
    }

    fn state() -> VitaState {
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        st.set_preemptive(true);
        st.set_current(1);
        st
    }

    #[test]
    fn timer_open_mints_alias_and_close_releases_only_it() {
        let mut st = state();
        let mut bytes = vec![0u8; 0x4000];
        bytes[0x2000..0x2002].copy_from_slice(b"t\0");
        let timer = st.create_timer("t", 0);
        let (_, alias) = call(&mut bytes, &mut st, 0xB6E2_86E7, [0x2000, 0, 0, 0, 0]);
        let alias = alias as i32;
        assert!(alias > 0 && alias != timer, "each open has its own uid");
        assert_eq!(st.timer_start(alias), Some(false));
        st.charge_cpu_quantum(3_000);
        assert_eq!(
            st.timer_time_us(timer),
            Some(3_000),
            "alias is the same timer"
        );
        let (_, r) = call(&mut bytes, &mut st, 0xACE6_0E4A, [alias as u32, 0, 0, 0, 0]);
        assert_eq!(r, 0);
        assert_eq!(st.timer_time_us(alias), None, "closed alias is unknown");
        assert_eq!(
            st.timer_time_us(timer),
            Some(3_000),
            "creator uid stays live"
        );
        let (_, r) = call(&mut bytes, &mut st, 0xACE6_0E4A, [alias as u32, 0, 0, 0, 0]);
        assert_eq!(r, 0x8002_8241, "double close is unknown timer");
        // Delete through an alias is refused; deleting the creator leaves
        // the alias live, and closing it destroys the timer.
        let (_, alias2) = call(&mut bytes, &mut st, 0xB6E2_86E7, [0x2000, 0, 0, 0, 0]);
        let (_, r) = call(&mut bytes, &mut st, 0xAB1E_42C4, [alias2, 0, 0, 0, 0]);
        assert_eq!(r, 0x8002_8241, "delete refuses an opened uid");
        let (_, r) = call(&mut bytes, &mut st, 0xAB1E_42C4, [timer as u32, 0, 0, 0, 0]);
        assert_eq!(r, 0);
        assert_eq!(st.timer_time_us(timer), None);
        assert!(
            st.timer_time_us(alias2 as i32).is_some(),
            "alias keeps it live"
        );
        let (_, r) = call(&mut bytes, &mut st, 0xACE6_0E4A, [alias2, 0, 0, 0, 0]);
        assert_eq!(r, 0);
        assert_eq!(st.timer_time_us(alias2 as i32), None);
        let (_, r) = call(&mut bytes, &mut st, 0xB6E2_86E7, [0x2000, 0, 0, 0, 0]);
        assert_eq!(r, 0x8002_8241, "destroyed timer no longer opens by name");
        // Deleting the only uid destroys the timer.
        bytes[0x2000..0x2002].copy_from_slice(b"u\0");
        let last = st.create_timer("u", 0);
        let (_, r) = call(&mut bytes, &mut st, 0xAB1E_42C4, [last as u32, 0, 0, 0, 0]);
        assert_eq!(r, 0);
        assert_eq!(st.timer_time_us(last), None);
    }

    #[test]
    fn wait_event_cb_delivers_pending_callback_then_resumes_wait() {
        let mut st = state();
        let mut bytes = vec![0u8; 0x4000];
        let timer = st.create_timer("t", 0);
        assert_eq!(st.timer_start(timer), Some(false));
        st.timer_set_event(timer, false, 5_000, false).unwrap();
        let cb = st.kcb_create("cb".into(), 0x3000, 0x1234);
        assert!(st.kcb_notify(cb, 77));
        bytes[0x1000..0x1004].copy_from_slice(&60_000u32.to_le_bytes());
        let (out, _) = call(
            &mut bytes,
            &mut st,
            0xA049_0795,
            [timer as u32, 0x8000, 0x1100, 0, 0x1000],
        );
        assert!(matches!(out, SvcOutcome::Block));
        let spawns = st.take_spawns();
        assert_eq!(spawns.len(), 1, "pending callback delivered first");
        assert_eq!(spawns[0].entry, 0x3000);
        assert_eq!(spawns[0].arg_len, cb as u32);
        assert_eq!(spawns[0].arg_ptr, 1, "notify count");
        assert_eq!(spawns[0].r2, 77, "notify arg");
        assert_eq!(spawns[0].r3, 0x1234, "common");
        assert!(st.take_wakes().is_empty(), "owner parked for callback");
        // Callback returns: the wait resumes instead of returning to the guest.
        st.set_thread_exit(spawns[0].thid, 0);
        assert!(
            st.take_wakes().is_empty(),
            "wait resumed, owner still parked"
        );
        st.advance_time_to(st.now_us() + 5_000);
        assert_eq!(
            st.take_wakes(),
            vec![1],
            "timer event releases resumed wait"
        );
        assert_eq!(
            u32::from_le_bytes(bytes[0x1100..0x1104].try_into().unwrap()),
            0,
            "result written through stat channel, checked below"
        );
        assert!(st.take_stat_writes().contains(&(0x1100, 0x8000)));
    }

    #[test]
    fn wait_event_cb_notify_interrupts_parked_wait_deadline_runs() {
        let mut st = state();
        let mut bytes = vec![0u8; 0x4000];
        let timer = st.create_timer("t", 0);
        assert_eq!(st.timer_start(timer), Some(false));
        st.timer_set_event(timer, true, 50_000, false).unwrap();
        st.event_set(timer, 0x1);
        let cb = st.kcb_create("cb".into(), 0x3000, 0);
        bytes[0x1000..0x1004].copy_from_slice(&10_000u32.to_le_bytes());
        let (out, _) = call(
            &mut bytes,
            &mut st,
            0xA049_0795,
            [timer as u32, 0x8000, 0x1100, 0, 0x1000],
        );
        assert!(matches!(out, SvcOutcome::Block));
        assert!(st.take_spawns().is_empty());
        st.advance_time_to(st.now_us() + 4_000);
        st.set_current(2);
        let (_, r) = call(&mut bytes, &mut st, 0xA468_3592, [cb as u32, 9, 0, 0, 0]);
        assert_eq!(r, 0);
        let spawns = st.take_spawns();
        assert_eq!(spawns.len(), 1, "notify interrupts the CB wait");
        assert!(st.take_wakes().is_empty(), "owner not released to guest");
        // Callback delivery counts against the one deadline for the call.
        st.advance_time_to(st.now_us() + 20_000);
        st.set_thread_exit(spawns[0].thid, 0);
        assert_eq!(st.take_wakes(), vec![1]);
        assert_eq!(st.take_resume_code(1), Some(0x8002_8005));
        let writes = st.take_stat_writes();
        assert!(writes.contains(&(0x1100, 0)), "CB expiry result pattern is zero");
        assert!(writes.contains(&(0x1000, 0)));
    }

    #[test]
    fn wait_event_cb_pulse_during_delivery_is_lost() {
        let mut st = state();
        let mut bytes = vec![0u8; 0x4000];
        let timer = st.create_timer("t", 0x100);
        assert_eq!(st.timer_start(timer), Some(false));
        st.timer_set_event(timer, true, 5_000, false).unwrap();
        let cb = st.kcb_create("cb".into(), 0x3000, 0);
        assert!(st.kcb_notify(cb, 1));
        bytes[0x1000..0x1004].copy_from_slice(&60_000u32.to_le_bytes());
        let (out, _) = call(
            &mut bytes,
            &mut st,
            0xA049_0795,
            [timer as u32, 0x8000, 0x1100, 0, 0x1000],
        );
        assert!(matches!(out, SvcOutcome::Block));
        let spawns = st.take_spawns();
        assert_eq!(spawns.len(), 1);
        assert_eq!(st.timer_waiter_count(timer), 1, "interrupted waiter counted");
        // The waiter is off the queue while the callback runs, so the pulse
        // does not see it and a cancel misses it too; the wait requeues.
        st.advance_time_to(st.now_us() + 5_000);
        assert_eq!(st.timer_cancel(timer), Some(0));
        st.set_thread_exit(spawns[0].thid, 0);
        assert!(st.take_wakes().is_empty(), "pulse lost, wait resumed");
        assert_eq!(st.timer_cancel(timer), Some(1), "queued again");
        assert_eq!(st.take_wakes(), vec![1]);
        assert_eq!(st.take_resume_code(1), Some(0x8002_8007));
    }

    #[test]
    fn failed_cancel_event_flag_does_not_release_interrupted_wait() {
        let mut st = state();
        let mut bytes = vec![0u8; 0x4000];
        let ev = st.create_simple_event(0, 0);
        let cb = st.kcb_create("cb".into(), 0x3000, 0);
        assert!(st.kcb_notify(cb, 1));
        let (out, _) = call(
            &mut bytes,
            &mut st,
            0xA049_0795,
            [ev as u32, 0x1, 0x1100, 0, 0],
        );
        assert!(matches!(out, SvcOutcome::Block));
        let spawns = st.take_spawns();
        assert_eq!(st.cancel_event_flag(ev, 0), None, "simple event refused");
        st.set_thread_exit(spawns[0].thid, 0);
        assert!(st.take_wakes().is_empty(), "wait resumed, not cancelled");
        st.event_set_wake(ev, 0x1);
        assert_eq!(st.take_wakes(), vec![1]);
    }

    #[test]
    fn wait_event_flag_cb_delivers_pending_then_resumes() {
        let mut st = state();
        let mut bytes = vec![0u8; 0x4000];
        let ev = st.create_event_flag(0);
        let cb = st.kcb_create("cb".into(), 0x3000, 0);
        assert!(st.kcb_notify(cb, 3));
        // WaitEventFlagCB nid from the sync table.
        let (out, _) = call(
            &mut bytes,
            &mut st,
            crate::nid::sync::WAIT_EVENT_FLAG_CB,
            [ev as u32, 0x2, 0, 0x1100, 0],
        );
        assert!(matches!(out, SvcOutcome::Block));
        let spawns = st.take_spawns();
        assert_eq!(spawns.len(), 1);
        st.set_thread_exit(spawns[0].thid, 0);
        assert!(st.take_wakes().is_empty());
        st.event_set_wake(ev, 0x2);
        assert_eq!(st.take_wakes(), vec![1]);
        assert!(st.take_stat_writes().contains(&(0x1100, 0x2)));
    }

    #[test]
    fn wait_event_flag_cb_cancel_during_delivery_misses_waiter() {
        let mut st = state();
        let mut bytes = vec![0u8; 0x4000];
        let ev = st.create_event_flag(0);
        let cb = st.kcb_create("cb".into(), 0x3000, 0);
        assert!(st.kcb_notify(cb, 3));
        bytes[0x1000..0x1004].copy_from_slice(&60_000u32.to_le_bytes());
        let (out, _) = call(
            &mut bytes,
            &mut st,
            crate::nid::sync::WAIT_EVENT_FLAG_CB,
            [ev as u32, 0x2, 0, 0x1100, 0x1000],
        );
        assert!(matches!(out, SvcOutcome::Block));
        let spawns = st.take_spawns();
        assert_eq!(spawns.len(), 1);
        // Off the queue during delivery: the cancel releases nobody, and
        // the pattern it sets is what the resumed wait re-examines.
        assert_eq!(st.cancel_event_flag(ev, 0x2), Some(0));
        st.set_thread_exit(spawns[0].thid, 0);
        assert_eq!(st.take_wakes(), vec![1]);
        assert_eq!(st.take_resume_code(1), None, "set pattern satisfies");
        assert!(st.take_stat_writes().contains(&(0x1100, 0x2)));

        // Unsatisfied and expired by resumption: WAIT_TIMEOUT, and outBits
        // is the pattern the cancel set while the waiter was off-queue.
        let mut st = state();
        let ev = st.create_event_flag(0);
        let cb = st.kcb_create("cb".into(), 0x3000, 0);
        assert!(st.kcb_notify(cb, 3));
        bytes[0x1000..0x1004].copy_from_slice(&5_000u32.to_le_bytes());
        let (out, _) = call(
            &mut bytes,
            &mut st,
            crate::nid::sync::WAIT_EVENT_FLAG_CB,
            [ev as u32, 0x2, 0, 0x1100, 0x1000],
        );
        assert!(matches!(out, SvcOutcome::Block));
        let spawns = st.take_spawns();
        assert_eq!(st.cancel_event_flag(ev, 0x4), Some(0), "cancel misses waiter");
        st.advance_time_to(st.now_us() + 10_000);
        st.set_thread_exit(spawns[0].thid, 0);
        assert_eq!(st.take_wakes(), vec![1]);
        assert_eq!(st.take_resume_code(1), Some(0x8002_8005), "WAIT_TIMEOUT");
        let writes = st.take_stat_writes();
        assert!(writes.contains(&(0x1100, 0x4)), "timeout outBits is set pattern");
        assert!(writes.contains(&(0x1000, 0)), "timeout word is zero");
    }

    #[test]
    fn wait_event_flag_cb_delete_during_delivery_ends_wait() {
        let mut st = state();
        let mut bytes = vec![0u8; 0x4000];
        let ev = st.create_event_flag(0b1010);
        let cb = st.kcb_create("cb".into(), 0x3000, 0);
        assert!(st.kcb_notify(cb, 3));
        let (out, _) = call(
            &mut bytes,
            &mut st,
            crate::nid::sync::WAIT_EVENT_FLAG_CB,
            [ev as u32, 0x1, 0, 0x1100, 0],
        );
        assert!(matches!(out, SvcOutcome::Block));
        let spawns = st.take_spawns();
        assert_eq!(spawns.len(), 1);
        st.event_set(ev, 0b0100);
        assert!(st.delete_event_flag(ev));
        st.set_thread_exit(spawns[0].thid, 0);
        assert_eq!(st.take_wakes(), vec![1]);
        assert_eq!(st.take_resume_code(1), Some(0x8002_8006));
        assert!(
            st.take_stat_writes().contains(&(0x1100, 0b1110)),
            "delete reports current pattern"
        );
    }

    #[test]
    fn wait_event_flag_cb_refuses_a_simple_event_uid() {
        let mut st = state();
        let mut bytes = vec![0u8; 0x4000];
        let ev = st.create_simple_event(0, 0b0010);
        let cb = st.kcb_create("cb".into(), 0x3000, 0);
        assert!(st.kcb_notify(cb, 3));
        let (out, r0) = call(
            &mut bytes,
            &mut st,
            crate::nid::sync::WAIT_EVENT_FLAG_CB,
            [ev as u32, 0x1, 0, 0x1100, 0],
        );
        assert!(matches!(out, SvcOutcome::Continue));
        assert_eq!(r0, SCE_KERNEL_ERROR_UNKNOWN_EVF_ID);
        assert!(st.take_spawns().is_empty(), "no callback delivery");
        assert!(st.simple_event_mode(ev).is_some(), "still live");
    }

    #[test]
    fn wait_event_cb_delete_during_delivery_reports_event_error() {
        let mut st = state();
        let mut bytes = vec![0u8; 0x4000];
        let ev = st.create_simple_event(0, 0);
        let cb = st.kcb_create("cb".into(), 0x3000, 0);
        assert!(st.kcb_notify(cb, 3));
        let (out, _) = call(
            &mut bytes,
            &mut st,
            0xA049_0795,
            [ev as u32, 0x1, 0x1100, 0x1200, 0],
        );
        assert!(matches!(out, SvcOutcome::Block));
        let spawns = st.take_spawns();
        assert_eq!(spawns.len(), 1);
        assert!(st.delete_simple_event_releasing_waiters(ev));
        st.set_thread_exit(spawns[0].thid, 0);
        assert_eq!(st.take_wakes(), vec![1]);
        assert_eq!(st.take_resume_code(1), Some(0x8002_8006));
        let writes = st.take_stat_writes();
        assert!(writes.contains(&(0x1100, 0x10)), "delete result is EVENT_ERROR");
        assert!(writes.contains(&(0x1200, 0)) && writes.contains(&(0x1204, 0)));

        // A delete-bit waiter off-queue during delivery misses the delete
        // notification and ends with WAIT_DELETE on resumption.
        let mut st = state();
        let ev = st.create_simple_event(0, 0);
        let cb = st.kcb_create("cb".into(), 0x3000, 0);
        assert!(st.kcb_notify(cb, 3));
        let (out, _) = call(
            &mut bytes,
            &mut st,
            0xA049_0795,
            [ev as u32, 0x8, 0x1100, 0x1200, 0],
        );
        assert!(matches!(out, SvcOutcome::Block));
        let spawns = st.take_spawns();
        assert!(st.delete_simple_event_releasing_waiters(ev));
        st.set_thread_exit(spawns[0].thid, 0);
        assert_eq!(st.take_wakes(), vec![1]);
        assert_eq!(st.take_resume_code(1), Some(0x8002_8006));
        assert!(st.take_stat_writes().contains(&(0x1100, 0x10)));
    }

    #[test]
    fn wait_sema_cb_delivers_pending_then_resumes_wait() {
        let mut st = state();
        let mut bytes = vec![0u8; 0x4000];
        let sema = st.create_sema("s", 0, 0, 1);
        let cb = st.kcb_create("cb".into(), 0x3000, 0);
        assert!(st.kcb_notify(cb, 3));
        let (out, _) = call(
            &mut bytes,
            &mut st,
            crate::nid::libkernel::WAIT_SEMA_CB,
            [sema as u32, 1, 0, 0, 0],
        );
        assert!(matches!(out, SvcOutcome::Block));
        let spawns = st.take_spawns();
        assert_eq!(spawns.len(), 1, "pending callback delivered first");
        // At delivery exit the current thread is the delivery thread; the
        // requeued waiter must still be the owner.
        st.set_current(spawns[0].thid);
        st.set_thread_exit(spawns[0].thid, 0);
        st.set_current(1);
        assert!(st.take_wakes().is_empty(), "wait resumed, owner parked");
        st.sema_signal_wake(sema, 1);
        assert_eq!(st.take_wakes(), vec![1]);
        assert_eq!(st.sema_info(sema).map(|i| i.3), Some(0), "count consumed");
    }

    /// A CB wait through an alias whose creating UID is already deleted
    /// waits on the live object; resumption must not report WAIT_DELETE.
    #[test]
    fn wait_cb_through_alias_after_creator_delete_waits_on_live_object() {
        let mut st = state();
        let mut bytes = vec![0u8; 0x4000];
        let sema = st.create_sema("s", 0x80, 0, 1);
        let alias = st.open_sema("s").expect("an openable sema");
        assert!(st.delete_sema(sema));
        let cb = st.kcb_create("cb".into(), 0x3000, 0);
        assert!(st.kcb_notify(cb, 3));
        let (out, _) = call(
            &mut bytes,
            &mut st,
            crate::nid::libkernel::WAIT_SEMA_CB,
            [alias as u32, 1, 0, 0, 0],
        );
        assert!(matches!(out, SvcOutcome::Block));
        let spawns = st.take_spawns();
        assert_eq!(spawns.len(), 1, "pending callback delivered first");
        st.set_thread_exit(spawns[0].thid, 0);
        assert!(st.take_wakes().is_empty(), "wait resumed on the live sema");
        assert_eq!(st.take_resume_code(1), None, "no false WAIT_DELETE");
        st.sema_signal_wake(alias, 1);
        assert_eq!(st.take_wakes(), vec![1]);

        // The cond form releases its mutex for the callback and queues again.
        let mut st = state();
        let (mutex, cond, cond_alias) = {
            let mut regs = [0u32; crate::REG_COUNT];
            let mut vfp = [0u32; crate::VFP_ARG_COUNT];
            let mut mem = crate::SliceMemory(&mut bytes);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let mutex = st.create_mutex(&mut ctx, "m", 0, 0);
            assert!(st.mutex_lock(&mut ctx, mutex));
            let cond = st.create_cond("c", 0x80, mutex);
            let cond_alias = st.open_cond("c").expect("an openable cond");
            assert!(st.delete_cond(&mut ctx, cond));
            (mutex, cond, cond_alias)
        };
        let _ = cond;
        let cb = st.kcb_create("cb".into(), 0x3000, 0);
        assert!(st.kcb_notify(cb, 1));
        let (out, _) = call(
            &mut bytes,
            &mut st,
            crate::nid::sync::WAIT_COND_CB,
            [cond_alias as u32, 0, 0, 0, 0],
        );
        assert!(matches!(out, SvcOutcome::Block));
        let spawns = st.take_spawns();
        assert_eq!(spawns.len(), 1, "pending callback delivered first");
        {
            let mut regs = [0u32; crate::REG_COUNT];
            let mut vfp = [0u32; crate::VFP_ARG_COUNT];
            let mut mem = crate::SliceMemory(&mut bytes);
            let ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            assert_eq!(
                st.mutex_info(&ctx, mutex).map(|i| i.4),
                Some(0),
                "mutex released for the wait, callback included"
            );
        }
        st.set_thread_exit(spawns[0].thid, 0);
        assert!(st.take_wakes().is_empty(), "wait resumed on the live cond");
        assert_eq!(st.take_resume_code(1), None, "no false WAIT_DELETE_COND");
        assert_eq!(st.cond_info(cond_alias).map(|i| i.3), Some(1));
    }

    #[test]
    fn wait_sema_cb_notify_interrupts_parked_wait_deadline_runs() {
        let mut st = state();
        let mut bytes = vec![0u8; 0x4000];
        let sema = st.create_sema("s", 0, 0, 1);
        let cb = st.kcb_create("cb".into(), 0x3000, 0);
        bytes[0x1000..0x1004].copy_from_slice(&10_000u32.to_le_bytes());
        let (out, _) = call(
            &mut bytes,
            &mut st,
            crate::nid::libkernel::WAIT_SEMA_CB,
            [sema as u32, 1, 0x1000, 0, 0],
        );
        assert!(matches!(out, SvcOutcome::Block));
        assert!(st.take_spawns().is_empty());
        st.advance_time_to(st.now_us() + 4_000);
        st.set_current(2);
        let (_, r) = call(&mut bytes, &mut st, 0xA468_3592, [cb as u32, 9, 0, 0, 0]);
        assert_eq!(r, 0);
        let spawns = st.take_spawns();
        assert_eq!(spawns.len(), 1, "notify interrupts the CB wait");
        assert!(st.take_wakes().is_empty(), "owner not released to guest");
        // Callback delivery counts against the one deadline for the call.
        st.advance_time_to(st.now_us() + 20_000);
        st.set_thread_exit(spawns[0].thid, 0);
        assert_eq!(st.take_wakes(), vec![1]);
        assert_eq!(st.take_resume_code(1), Some(0x8002_8005));
        assert!(st.take_stat_writes().contains(&(0x1000, 0)));
    }

    #[test]
    fn wait_sema_cb_signal_and_delete_during_delivery() {
        // Signal during delivery satisfies the interrupted wait.
        let mut st = state();
        let mut bytes = vec![0u8; 0x4000];
        let sema = st.create_sema("s", 0, 0, 1);
        let cb = st.kcb_create("cb".into(), 0x3000, 0);
        assert!(st.kcb_notify(cb, 1));
        let (out, _) = call(
            &mut bytes,
            &mut st,
            crate::nid::libkernel::WAIT_SEMA_CB,
            [sema as u32, 1, 0, 0, 0],
        );
        assert!(matches!(out, SvcOutcome::Block));
        let spawns = st.take_spawns();
        st.sema_signal_wake(sema, 1);
        assert!(st.take_wakes().is_empty(), "release waits for the callback");
        assert_eq!(
            st.sema_info(sema).map(|i| i.5),
            Some(0),
            "waiter is off-queue during delivery"
        );
        st.set_thread_exit(spawns[0].thid, 0);
        assert_eq!(st.take_wakes(), vec![1]);
        assert_eq!(st.take_resume_code(1), None);
        assert_eq!(st.sema_info(sema).map(|i| i.3), Some(0), "count consumed");

        // Delete during delivery releases with WAIT_DELETE on resumption.
        let mut st = state();
        let sema = st.create_sema("s", 0, 0, 1);
        let cb = st.kcb_create("cb".into(), 0x3000, 0);
        assert!(st.kcb_notify(cb, 1));
        let (out, _) = call(
            &mut bytes,
            &mut st,
            crate::nid::libkernel::WAIT_SEMA_CB,
            [sema as u32, 1, 0, 0, 0],
        );
        assert!(matches!(out, SvcOutcome::Block));
        let spawns = st.take_spawns();
        assert!(st.delete_sema(sema));
        assert!(st.take_wakes().is_empty());
        st.set_thread_exit(spawns[0].thid, 0);
        assert_eq!(st.take_wakes(), vec![1]);
        assert_eq!(st.take_resume_code(1), Some(0x8002_8006));
    }

    #[test]
    fn wait_cond_cb_delivers_pending_and_signal_during_delivery() {
        let mut st = state();
        let mut bytes = vec![0u8; 0x4000];
        let (mutex, cond) = {
            let mut regs = [0u32; crate::REG_COUNT];
            let mut vfp = [0u32; crate::VFP_ARG_COUNT];
            let mut mem = crate::SliceMemory(&mut bytes);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let mutex = st.create_mutex(&mut ctx, "m", 0, 0);
            assert!(st.mutex_lock(&mut ctx, mutex));
            (mutex, st.create_cond("", 0, mutex))
        };
        let cb = st.kcb_create("cb".into(), 0x3000, 0);
        assert!(st.kcb_notify(cb, 1));
        let (out, _) = call(
            &mut bytes,
            &mut st,
            crate::nid::sync::WAIT_COND_CB,
            [cond as u32, 0, 0, 0, 0],
        );
        assert!(matches!(out, SvcOutcome::Block));
        let spawns = st.take_spawns();
        assert_eq!(spawns.len(), 1, "pending callback delivered first");
        // The mutex is released for the wait, callback included.
        {
            let mut regs = [0u32; crate::REG_COUNT];
            let mut vfp = [0u32; crate::VFP_ARG_COUNT];
            let mut mem = crate::SliceMemory(&mut bytes);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            assert_eq!(st.mutex_info(&ctx, mutex).map(|i| i.4), Some(0));
            st.cond_signal(&mut ctx, cond, false);
        }
        assert!(st.take_wakes().is_empty());
        assert_eq!(st.cond_info(cond).map(|i| i.3), Some(0), "off-queue");
        st.set_thread_exit(spawns[0].thid, 0);
        // The signal during delivery is lost; the wait queues again.
        assert!(st.take_wakes().is_empty());
        assert_eq!(st.cond_info(cond).map(|i| i.3), Some(1));
        {
            let mut regs = [0u32; crate::REG_COUNT];
            let mut vfp = [0u32; crate::VFP_ARG_COUNT];
            let mut mem = crate::SliceMemory(&mut bytes);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            assert_eq!(st.mutex_info(&ctx, mutex).map(|i| i.4), Some(0));
            st.cond_signal(&mut ctx, cond, false);
            assert_eq!(
                st.mutex_info(&ctx, mutex).map(|i| i.4),
                Some(1),
                "mutex re-acquired before the wait returns"
            );
        }
        assert_eq!(st.take_wakes(), vec![1]);
    }

    #[test]
    fn wait_thread_end_cb_delivers_pending_and_exit_during_delivery() {
        let mut st = state();
        let mut bytes = vec![0u8; 0x4000];
        let worker = st.create_thread(0x2000, 0x1000, 0x8e, 0, 0);
        st.start_thread(worker, 0, 0).unwrap();
        let _ = st.take_spawns();
        let cb = st.kcb_create("cb".into(), 0x3000, 0);
        assert!(st.kcb_notify(cb, 1));
        let (out, _) = call(
            &mut bytes,
            &mut st,
            crate::nid::libkernel::WAIT_THREAD_END_CB,
            [worker as u32, 0x1100, 0, 0, 0],
        );
        assert!(matches!(out, SvcOutcome::Block));
        let spawns = st.take_spawns();
        assert_eq!(spawns.len(), 1, "pending callback delivered first");
        st.set_thread_exit(worker, 7);
        assert!(st.take_wakes().is_empty(), "release waits for the callback");
        st.set_thread_exit(spawns[0].thid, 0);
        assert_eq!(st.take_wakes(), vec![1]);
        assert!(st.take_stat_writes().contains(&(0x1100, 7)));
    }

    #[test]
    fn wait_thread_end_cb_notify_interrupts_parked_join() {
        let mut st = state();
        let mut bytes = vec![0u8; 0x4000];
        let worker = st.create_thread(0x2000, 0x1000, 0x8e, 0, 0);
        st.start_thread(worker, 0, 0).unwrap();
        let _ = st.take_spawns();
        let cb = st.kcb_create("cb".into(), 0x3000, 0);
        let (out, _) = call(
            &mut bytes,
            &mut st,
            crate::nid::libkernel::WAIT_THREAD_END_CB,
            [worker as u32, 0x1100, 0, 0, 0],
        );
        assert!(matches!(out, SvcOutcome::Block));
        assert!(st.take_spawns().is_empty());
        st.set_current(2);
        let (_, r) = call(&mut bytes, &mut st, 0xA468_3592, [cb as u32, 9, 0, 0, 0]);
        assert_eq!(r, 0);
        let spawns = st.take_spawns();
        assert_eq!(spawns.len(), 1, "notify interrupts the CB join");
        st.set_thread_exit(spawns[0].thid, 0);
        assert!(st.take_wakes().is_empty(), "join resumed, owner parked");
        st.set_thread_exit(worker, 5);
        assert_eq!(st.take_wakes(), vec![1]);
        assert!(st.take_stat_writes().contains(&(0x1100, 5)));
    }

    #[test]
    fn wait_cond_cb_notify_interrupts_deadline_runs() {
        let mut st = state();
        let mut bytes = vec![0u8; 0x4000];
        let (mutex, cond) = {
            let mut regs = [0u32; crate::REG_COUNT];
            let mut vfp = [0u32; crate::VFP_ARG_COUNT];
            let mut mem = crate::SliceMemory(&mut bytes);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let mutex = st.create_mutex(&mut ctx, "m", 0, 0);
            assert!(st.mutex_lock(&mut ctx, mutex));
            (mutex, st.create_cond("", 0, mutex))
        };
        let cb = st.kcb_create("cb".into(), 0x3000, 0);
        bytes[0x1000..0x1004].copy_from_slice(&10_000u32.to_le_bytes());
        let (out, _) = call(
            &mut bytes,
            &mut st,
            crate::nid::sync::WAIT_COND_CB,
            [cond as u32, 0x1000, 0, 0, 0],
        );
        assert!(matches!(out, SvcOutcome::Block));
        assert!(st.take_spawns().is_empty());
        st.advance_time_to(st.now_us() + 4_000);
        st.set_current(2);
        let (_, r) = call(&mut bytes, &mut st, 0xA468_3592, [cb as u32, 9, 0, 0, 0]);
        assert_eq!(r, 0);
        let spawns = st.take_spawns();
        assert_eq!(spawns.len(), 1, "notify interrupts the CB cond wait");
        st.advance_time_to(st.now_us() + 20_000);
        st.set_thread_exit(spawns[0].thid, 0);
        {
            let mut regs = [0u32; crate::REG_COUNT];
            let mut vfp = [0u32; crate::VFP_ARG_COUNT];
            let mut mem = crate::SliceMemory(&mut bytes);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            st.resolve_deferred_lwmutex(&mut ctx);
            assert_eq!(st.mutex_info(&ctx, mutex).map(|i| i.4), Some(1));
        }
        assert_eq!(st.take_wakes(), vec![1]);
        assert_eq!(st.take_resume_code(1), Some(0x8002_8005));
    }

    #[test]
    fn wait_sema_cb_cancel_during_delivery_misses_offqueue_waiter() {
        let mut st = state();
        let mut bytes = vec![0u8; 0x4000];
        let sema = st.create_sema("s", 0, 0, 1);
        let cb = st.kcb_create("cb".into(), 0x3000, 0);
        assert!(st.kcb_notify(cb, 1));
        let (out, _) = call(
            &mut bytes,
            &mut st,
            crate::nid::libkernel::WAIT_SEMA_CB,
            [sema as u32, 1, 0, 0, 0],
        );
        assert!(matches!(out, SvcOutcome::Block));
        let spawns = st.take_spawns();
        assert_eq!(st.sema_cancel(sema, 0), Some(0), "off-queue, not counted");
        st.set_thread_exit(spawns[0].thid, 0);
        assert!(st.take_wakes().is_empty(), "wait re-examined and requeued");
        st.sema_signal_wake(sema, 1);
        assert_eq!(st.take_wakes(), vec![1]);
        assert_eq!(st.sema_info(sema).map(|i| i.3), Some(0));
    }

    #[test]
    fn wait_thread_end_cb_restart_during_delivery_requeues_join() {
        let mut st = state();
        let mut bytes = vec![0u8; 0x4000];
        let worker = st.create_thread(0x2000, 0x1000, 0x8e, 0, 0);
        st.start_thread(worker, 0, 0).unwrap();
        let _ = st.take_spawns();
        let cb = st.kcb_create("cb".into(), 0x3000, 0);
        assert!(st.kcb_notify(cb, 1));
        let (out, _) = call(
            &mut bytes,
            &mut st,
            crate::nid::libkernel::WAIT_THREAD_END_CB,
            [worker as u32, 0x1100, 0, 0, 0],
        );
        assert!(matches!(out, SvcOutcome::Block));
        let spawns = st.take_spawns();
        st.set_thread_exit(worker, 7);
        st.start_thread(worker, 0, 0).unwrap();
        let _ = st.take_spawns();
        st.set_thread_exit(spawns[0].thid, 0);
        assert!(st.take_wakes().is_empty(), "target running again: requeued");
        st.set_thread_exit(worker, 9);
        assert_eq!(st.take_wakes(), vec![1]);
        assert!(st.take_stat_writes().contains(&(0x1100, 9)));
    }

    #[test]
    fn wait_thread_end_timeout_expires_and_zero_polls() {
        let mut st = state();
        let mut bytes = vec![0u8; 0x4000];
        let worker = st.create_thread(0x2000, 0x1000, 0x8e, 0, 0);
        st.start_thread(worker, 0, 0).unwrap();
        let _ = st.take_spawns();
        bytes[0x1000..0x1004].copy_from_slice(&0u32.to_le_bytes());
        let (out, r) = call(
            &mut bytes,
            &mut st,
            crate::nid::libkernel::WAIT_THREAD_END,
            [worker as u32, 0x1100, 0x1000, 0, 0],
        );
        assert!(matches!(out, SvcOutcome::Continue));
        assert_eq!(r, 0x8002_8005);
        bytes[0x1000..0x1004].copy_from_slice(&5_000u32.to_le_bytes());
        let (out, _) = call(
            &mut bytes,
            &mut st,
            crate::nid::libkernel::WAIT_THREAD_END,
            [worker as u32, 0x1100, 0x1000, 0, 0],
        );
        assert!(matches!(out, SvcOutcome::Block));
        st.advance_time_to(st.now_us() + 5_000);
        assert_eq!(st.take_wakes(), vec![1]);
        assert_eq!(st.take_resume_code(1), Some(0x8002_8005));
        let writes = st.take_stat_writes();
        assert!(writes.contains(&(0x1000, 0)), "timeout word zeroed");
        assert!(!writes.iter().any(|&(a, _)| a == 0x1100), "stat untouched");
    }

    #[test]
    fn wait_cond_cb_delete_during_delivery_does_not_relock() {
        let mut st = state();
        let mut bytes = vec![0u8; 0x4000];
        let (mutex, cond) = {
            let mut regs = [0u32; crate::REG_COUNT];
            let mut vfp = [0u32; crate::VFP_ARG_COUNT];
            let mut mem = crate::SliceMemory(&mut bytes);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let mutex = st.create_mutex(&mut ctx, "m", 0, 0);
            assert!(st.mutex_lock(&mut ctx, mutex));
            (mutex, st.create_cond("", 0, mutex))
        };
        let cb = st.kcb_create("cb".into(), 0x3000, 0);
        assert!(st.kcb_notify(cb, 1));
        let (out, _) = call(
            &mut bytes,
            &mut st,
            crate::nid::sync::WAIT_COND_CB,
            [cond as u32, 0, 0, 0, 0],
        );
        assert!(matches!(out, SvcOutcome::Block));
        let spawns = st.take_spawns();
        {
            let mut regs = [0u32; crate::REG_COUNT];
            let mut vfp = [0u32; crate::VFP_ARG_COUNT];
            let mut mem = crate::SliceMemory(&mut bytes);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            assert!(st.delete_cond(&mut ctx, cond));
        }
        st.set_thread_exit(spawns[0].thid, 0);
        assert_eq!(st.take_wakes(), vec![1]);
        assert_eq!(st.take_resume_code(1), Some(0x8002_81A4));
        let mut regs = [0u32; crate::REG_COUNT];
        let mut vfp = [0u32; crate::VFP_ARG_COUNT];
        let mut mem = crate::SliceMemory(&mut bytes);
        let ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
        assert_eq!(st.mutex_info(&ctx, mutex).map(|i| i.4), Some(0));
    }

    #[test]
    fn wait_sema_cb_zero_timeout_delivers_then_times_out() {
        let mut st = state();
        let mut bytes = vec![0u8; 0x4000];
        let sema = st.create_sema("s", 0, 0, 1);
        let cb = st.kcb_create("cb".into(), 0x3000, 0);
        assert!(st.kcb_notify(cb, 1));
        bytes[0x1000..0x1004].copy_from_slice(&0u32.to_le_bytes());
        let (out, _) = call(
            &mut bytes,
            &mut st,
            crate::nid::libkernel::WAIT_SEMA_CB,
            [sema as u32, 1, 0x1000, 0, 0],
        );
        assert!(matches!(out, SvcOutcome::Block));
        let spawns = st.take_spawns();
        assert_eq!(spawns.len(), 1);
        st.set_thread_exit(spawns[0].thid, 0);
        assert_eq!(st.take_wakes(), vec![1]);
        assert_eq!(st.take_resume_code(1), Some(0x8002_8005));
    }
}
