//! Scheduler contract through a mock service host: import dispatch,
//! Block/Flip/Quantum stops, and a CallGuest round trip.
#![cfg(feature = "dynarmic-runtime")]

use std::sync::{Arc, Mutex};

use vitaslop_dynarmic::engine::DynarmicEngine;
use vitaslop_runtime::host_calls::GuestMemory as RuntimeMemory;
use vitaslop_runtime::sched::{RunReport, Scheduler};
use vitaslop_runtime::{GuestCall, ImportDispatch, SvcOutcome};

const BASE: u32 = 0x1_0000;
const STUB: u32 = 0x2_0000;
const GUEST_FN: u32 = BASE + 0x100;

#[derive(Default)]
struct Mock {
    calls: Vec<u32>,
    blocked_once: bool,
    guest_call_pending: bool,
    guest_call_result: Option<(u32, u32)>,
}

impl ImportDispatch for Mock {
    fn dispatch(
        &mut self,
        index: u32,
        regs: &mut [u32; 16],
        _vfp: &mut [u32; 16],
        _mem: &mut dyn RuntimeMemory,
        _base: u32,
    ) -> SvcOutcome {
        self.calls.push(index);
        match index {
            0 => {
                regs[0] += 1;
                SvcOutcome::Continue
            }
            1 if !self.blocked_once => {
                self.blocked_once = true;
                SvcOutcome::Block
            }
            2 => {
                assert_eq!(regs[0], 0x1234, "resume code applied after Block");
                SvcOutcome::Flip
            }
            3 if self.guest_call_result.is_none() => {
                self.guest_call_pending = true;
                SvcOutcome::CallGuest
            }
            _ => SvcOutcome::Continue,
        }
    }
    fn take_guest_call(&mut self, _thid: i32) -> Option<GuestCall> {
        if self.guest_call_pending {
            self.guest_call_pending = false;
            Some(GuestCall {
                entry: GUEST_FN,
                args: vec![41],
            })
        } else {
            None
        }
    }
    fn guest_call_returned(
        &mut self,
        _thid: i32,
        r0: u32,
        r1: u32,
        _mem: &dyn RuntimeMemory,
        _base: u32,
    ) {
        self.guest_call_result = Some((r0, r1));
    }
    fn take_resume_code(&mut self, _thid: i32) -> Option<u32> {
        // Timed-wait timeout code applied after the Block wake.
        if self.blocked_once {
            Some(0x1234)
        } else {
            None
        }
    }
    fn take_wakes(&mut self) -> Vec<i32> {
        // Wake the blocked main thread immediately on next drain.
        if self.blocked_once {
            vec![0x40]
        } else {
            Vec::new()
        }
    }
}

fn bl(pc: u32, target: u32) -> u32 {
    0xEB00_0000 | ((target.wrapping_sub(pc).wrapping_sub(8) >> 2) & 0x00FF_FFFF)
}

#[test]
fn scheduler_contract_block_flip_call_guest() {
    let mut code = vec![0u8; 0x200];
    let mut put = |off: usize, word: u32| {
        code[off..off + 4].copy_from_slice(&word.to_le_bytes());
    };
    put(0x00, 0xE92D_4000); // push {lr}
    put(0x04, bl(BASE + 4, STUB)); // import 0: r0 += 1
    put(0x08, bl(BASE + 8, STUB + 4)); // import 1: Block once
    put(0x0C, bl(BASE + 0xC, STUB + 8)); // import 2: Flip
    put(0x10, bl(BASE + 0x10, STUB + 0xC)); // import 3: CallGuest
    put(0x14, 0xE3A0_0007); // mov r0, #7
    put(0x18, 0xE8BD_8000); // pop {pc}
    put(0x100, 0xE280_0001); // guest fn: add r0, r0, #1
    put(0x104, 0xE12F_FF1E); // bx lr

    let host = Arc::new(Mutex::new(Mock::default()));
    let externs: Vec<(u32, u32)> = (0..4).map(|i| (STUB + i * 4, i)).collect();
    let engine = DynarmicEngine::with_defaults(&code, BASE, 0x4_0000, &externs, &[], host.clone())
        .expect("engine");
    let main = engine
        .spawn_main(BASE, BASE + 0x3_0000, 0x40, 0xA0)
        .expect("main");
    let mut scheduler = Scheduler::new(engine, host.clone(), main);
    let first = scheduler.run_frames(1, 10_000);
    assert_eq!(first, RunReport::FramesReached(1), "flip stop");
    let second = scheduler.run_frames(u64::MAX, 10_000);
    assert_eq!(second, RunReport::Finished(7), "clean finish");
    let mock = host.lock().unwrap();
    assert_eq!(mock.calls, vec![0, 1, 2, 3, 3], "dispatch order");
    assert_eq!(mock.guest_call_result, Some((42, 0)), "call guest r0");
}

#[test]
fn thumb_entry_returns_and_redirect_thumb() {
    // Thumb entry that simply returns, plus an ARM main calling a
    // Thumb redirect target.
    let mut code = vec![0u8; 0x400];
    let put16 = |code: &mut [u8], off: usize, half: u16| {
        code[off..off + 2].copy_from_slice(&half.to_le_bytes());
    };
    let put32 = |code: &mut [u8], off: usize, word: u32| {
        code[off..off + 4].copy_from_slice(&word.to_le_bytes());
    };
    // Thumb entry at BASE: movs r0, #9; bx lr
    put16(&mut code, 0x00, 0x2009);
    put16(&mut code, 0x02, 0x4770);
    // ARM main at BASE+0x40: push {lr}; bl stub; mov r0, #7; pop {pc}
    put32(&mut code, 0x40, 0xE92D_4000);
    put32(&mut code, 0x44, bl(BASE + 0x44, STUB));
    put32(&mut code, 0x48, 0xE3A0_0007);
    put32(&mut code, 0x4C, 0xE8BD_8000);
    // Thumb target at BASE+0x100: movs r0, #5; bx lr
    put16(&mut code, 0x100, 0x2005);
    put16(&mut code, 0x102, 0x4770);

    let host = Arc::new(Mutex::new(Mock::default()));
    let engine = DynarmicEngine::with_defaults(
        &code,
        BASE,
        0x4_0000,
        &[],
        &[(STUB, BASE + 0x100, true)],
        host.clone(),
    )
    .expect("engine");
    let main = engine
        .spawn_main(BASE | 1, BASE + 0x3_0000, 0x40, 0xA0)
        .expect("main");
    let mut scheduler = Scheduler::new(engine, host.clone(), main);
    assert_eq!(
        scheduler.run_frames(u64::MAX, 10_000),
        RunReport::Finished(9),
        "thumb entry return"
    );
    let engine = DynarmicEngine::with_defaults(
        &code,
        BASE,
        0x4_0000,
        &[],
        &[(STUB, BASE + 0x100, true)],
        host.clone(),
    )
    .expect("engine");
    let main = engine
        .spawn_main(BASE + 0x40, BASE + 0x3_0000, 0x40, 0xA0)
        .expect("main");
    let mut scheduler = Scheduler::new(engine, host, main);
    assert_eq!(
        scheduler.run_frames(u64::MAX, 10_000),
        RunReport::Finished(7),
        "redirect to thumb target and back"
    );
}

#[test]
fn quantum_spans_import_exits() {
    // Guest loops on a Continue import forever; one resume must
    // suspend at the quantum instead of spinning inside resume.
    let mut code = vec![0u8; 0x200];
    let mut put = |off: usize, word: u32| {
        code[off..off + 4].copy_from_slice(&word.to_le_bytes());
    };
    put(0x00, bl(BASE, STUB)); // import 0: r0 += 1, Continue
    put(0x04, 0xEAFF_FFFE); // b BASE
    let host = Arc::new(Mutex::new(Mock::default()));
    let engine =
        DynarmicEngine::with_defaults(&code, BASE, 0x4_0000, &[(STUB, 0)], &[], host.clone())
            .expect("engine");
    let main = engine
        .spawn_main(BASE, BASE + 0x3_0000, 0x40, 0xA0)
        .expect("main");
    let mut scheduler = Scheduler::new(engine, host.clone(), main);
    // Bounded rounds: each resume burns one quantum and suspends.
    assert_eq!(
        scheduler.run_frames(u64::MAX, 20),
        RunReport::RoundLimit,
        "quantum preempts across import exits"
    );
    let calls = host.lock().unwrap().calls.len();
    assert!(
        calls > 0 && calls < 20_000_000,
        "bounded dispatches: {calls}"
    );
}
