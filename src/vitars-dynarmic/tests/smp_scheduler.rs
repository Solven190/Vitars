//! The parallel scheduler over the real engine: three guest threads
//! LDREX/STREX-incrementing one shared word lose none, on the baton
//! and resumed at once alike. The quantum is small enough that every
//! thread preempts many times, so picks, folds and drains all run
//! while peers are mid-resume.
#![cfg(feature = "dynarmic-runtime")]

use std::sync::{Arc, Mutex};

use vitars_core::host_calls::GuestMemory as RuntimeMemory;
use vitars_core::sched::{RunReport, Scheduler, MAX_ROUNDS};
use vitars_core::{ImportDispatch, Reentry, SvcOutcome};
use vitars_dynarmic::backend::DEFAULT_CODE_CACHE;
use vitars_dynarmic::engine::DynarmicEngine;

const BASE: u32 = 0x1_0000;
const COUNTER: u32 = BASE + 0x8000;
const EACH: u32 = 60_000;

struct Mock {
    spawns: Vec<Reentry>,
}

impl ImportDispatch for Mock {
    fn dispatch(
        &mut self,
        _index: u32,
        _regs: &mut [u32; 16],
        _vfp: &mut [u32; 16],
        _mem: &mut dyn RuntimeMemory,
        _base: u32,
    ) -> SvcOutcome {
        SvcOutcome::Continue
    }
    fn take_spawns(&mut self) -> Vec<Reentry> {
        std::mem::take(&mut self.spawns)
    }
}

fn run(parallel: bool) -> (RunReport, Option<u32>, u64) {
    let mut code = vec![0u8; 0x40];
    let mut put = |off: usize, word: u32| {
        code[off..off + 4].copy_from_slice(&word.to_le_bytes());
    };
    put(0x00, 0xE308_1000); // movw r1, #0x8000
    put(0x04, 0xE340_1001); // movt r1, #1        ; r1 = COUNTER
    put(0x08, 0xE191_2F9F); // loop: ldrex r2, [r1]
    put(0x0C, 0xE282_2001); // add r2, r2, #1
    put(0x10, 0xE181_3F92); // strex r3, r2, [r1]
    put(0x14, 0xE353_0000); // cmp r3, #0
    put(0x18, 0x1AFF_FFFA); // bne loop
    put(0x1C, 0xE250_0001); // subs r0, r0, #1
    put(0x20, 0x1AFF_FFF8); // bne loop
    put(0x24, 0xE3A0_0007); // mov r0, #7
    put(0x28, 0xE12F_FF1E); // bx lr

    let spawns = (0..2)
        .map(|i| Reentry {
            entry: BASE,
            arg_len: EACH,
            arg_ptr: 0,
            r2: 0,
            r3: 0,
            stack_top: BASE + 0x3_0000 + (i + 1) * 0x8000,
            thid: 0x41 + i as i32,
            priority: 0xA0,
        })
        .collect();
    let host = Arc::new(Mutex::new(Mock { spawns }));
    let engine = DynarmicEngine::new(
        &code,
        BASE,
        0x4_0000,
        &[],
        &[],
        &[],
        false,
        host.clone(),
        20_000,
        DEFAULT_CODE_CACHE,
        256,
    )
    .expect("engine");
    let main = engine
        .spawn_main_seq(&[BASE], [EACH, 0, 0, 0], BASE + 0x3_0000, 0x40, 0xA0)
        .expect("main thread");
    let mut sched = Scheduler::new(engine, host, main);
    let report = if parallel {
        sched.run_frames_parallel(u64::MAX, MAX_ROUNDS, 3, || false)
    } else {
        sched.run()
    };
    let counter = sched.engine().try_read_word(COUNTER);
    (report, counter, sched.rounds_total())
}

#[test]
fn parallel_scheduler_loses_no_exclusive_increment() {
    let (report, counter, rounds) = run(true);
    assert_eq!(report, RunReport::Finished(7));
    assert_eq!(counter, Some(3 * EACH), "no increment lost in parallel");
    assert!(rounds > 10, "preemptions actually happened: {rounds}");
}

#[test]
fn baton_scheduler_loses_no_exclusive_increment() {
    let (report, counter, _) = run(false);
    assert_eq!(report, RunReport::Finished(7));
    assert_eq!(counter, Some(3 * EACH), "no increment lost on the baton");
}
