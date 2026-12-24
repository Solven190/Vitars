//! Scheduler contract through a mock service host: import dispatch,
//! Block/Flip/Quantum stops, and a CallGuest round trip.
#![cfg(feature = "dynarmic-runtime")]

use std::sync::{Arc, Mutex};

use

 vitars_core::host_calls::GuestMemory as RuntimeMemory;
use vitars_core::sched::{
    FiberEnd, GuestEngine, GuestThread, RunReport, Scheduler, ThreadStep
};
use vitars_core::{GuestCall, ImportDispatch, Reentry, SvcOutcome};
use vitars_dynarmic::backend::DEFAULT_CODE_CACHE;
use vitars_dynarmic::engine::DynarmicEngine;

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

const TLS_BASE: u32 = BASE + 0x3_8000;
const EXIT_HANDLER: u32 = BASE + 0x300;
const STACK_TOP: u32 = BASE + 0x3_0000;

/// One recorded import dispatch: index, r0..r3, r4..r7, sp, s0.
#[derive(Debug)]
struct Seen {
    index: u32,
    args: [u32; 4],
    r4: u32,
    r5: u32,
    r6: u32,
    r7: u32,
    sp: u32,
    vfp0: u32,
}

/// Mock for entry-sequence tests. Import indices: 0 record/Continue,
/// 1 Block once, 2 Flip, 3 CallGuest once, 4 ThreadExit, 5 Halt,
/// 6 Fatal, 7 loop counter (r0 += 1, not recorded).
#[derive(Default)]
struct SeqMock {
    events: Vec<String>,
    seen: Vec<Seen>,
    tls_calls: usize,
    loop_calls: usize,
    blocked_once: bool,
    guest_call_pending: bool,
    guest_call_result: Option<(u32, u32)>,
    exit_handlers: bool,
    return_calls: usize,
}

impl ImportDispatch for SeqMock {
    fn dispatch(
        &mut self,
        index: u32,
        regs: &mut [u32; 16],
        vfp: &mut [u32; 16],
        _mem: &mut dyn RuntimeMemory,
        _base: u32,
    ) -> SvcOutcome {
        if index == 7 {
            self.loop_calls += 1;
            regs[0] += 1;
            return SvcOutcome::Continue;
        }
        self.seen.push(Seen {
            index,
            args: [regs[0], regs[1], regs[2], regs[3]],
            r4: regs[4],
            r5: regs[5],
            r6: regs[6],
            r7: regs[7],
            sp: regs[13],
            vfp0: vfp[0],
        });
        match index {
            0 => {
                vfp[0] = 0xABCD_0001;
                SvcOutcome::Continue
            }
            1 if !self.blocked_once => {
                self.blocked_once = true;
                SvcOutcome::Block
            }
            2 => SvcOutcome::Flip,
            3 if self.guest_call_result.is_none() => {
                self.guest_call_pending = true;
                SvcOutcome::CallGuest
            }
            4 => SvcOutcome::ThreadExit,
            5 => SvcOutcome::Halt,
            6 => SvcOutcome::Fatal("boom".into()),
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
        self.blocked_once.then_some(0x1234)
    }
    fn take_wakes(&mut self) -> Vec<i32> {
        // Wake the main thread immediately: a Block or a Flip parks
        // it until the host's next vblank/wake drain.
        vec![0x40]
    }
    fn thread_tls_base(&mut self, _thid: i32) -> (u32, u32, u32) {
        self.tls_calls += 1;
        self.events.push("tls".into());
        (TLS_BASE, BASE + 0x200, 8)
    }
    fn thread_entry_starting(&mut self, _thid: i32, last: bool) {
        self.events.push(format!("starting:{last}"));
    }
    fn thread_return_calls(&mut self, thid: i32, code: u32) -> Vec<GuestCall> {
        self.return_calls += 1;
        self.events.push(format!("return_calls:{code}"));
        if self.exit_handlers && self.return_calls == 1 {
            vec![GuestCall {
                entry: EXIT_HANDLER,
                args: vec![8, thid as u32, code, 0xC0FF_EE00],
            }]
        } else {
            Vec::new()
        }
    }
}

fn arm(code: &mut [u8], off: usize, word: u32) {
    code[off..off + 4].copy_from_slice(&word.to_le_bytes());
}

fn thumb16(code: &mut [u8], off: usize, half: u16) {
    code[off..off + 2].copy_from_slice(&half.to_le_bytes());
}

fn seq_externs() -> Vec<(u32, u32)> {
    (0..8).map(|i| (STUB + i * 4, i)).collect()
}

#[test]
fn main_seq_return_and_thread_exit_advance() {
    let mut code = vec![0u8; 0x400];
    // TLS init image at BASE+0x200.
    arm(&mut code, 0x200, 0x1111_2222);
    // Entry 1 (BASE): set r4, bump TLS word, move the thread
    // pointer through TPIDRURW, record, return 11 (discarded).
    arm(&mut code, 0x00, 0xE92D_4000); // push {lr}
    arm(&mut code, 0x04, 0xE3A0_405A); // mov r4, #0x5a
    arm(&mut code, 0x08, 0xEE1D_5F70); // mrc p15, 0, r5, c13, c0, 3 (TP)
    arm(&mut code, 0x0C, 0xE595_6000); // ldr r6, [r5]
    arm(&mut code, 0x10, 0xE286_6001); // add r6, r6, #1
    arm(&mut code, 0x14, 0xE585_6000); // str r6, [r5]
    arm(&mut code, 0x18, 0xE285_0004); // add r0, r5, #4
    arm(&mut code, 0x1C, 0xEE0D_0F50); // mcr p15, 0, r0, c13, c0, 2 (TPIDRURW)
    arm(&mut code, 0x20, 0xE3A0_0000); // mov r0, #0
    arm(&mut code, 0x24, bl(BASE + 0x24, STUB)); // import 0: record
    arm(&mut code, 0x28, 0xE3A0_000B); // mov r0, #11
    arm(&mut code, 0x2C, 0xE8BD_8000); // pop {pc}
    // Entry 2 (BASE+0x40): re-read TP/TLS/TPIDRURW, record, then
    // ThreadExit (import 4) advances to the last entry. The two
    // spellings alias, so TPIDRURO reads entry 1's moved pointer
    // and the bumped TLS word is at TP-4.
    arm(&mut code, 0x40, 0xE92D_4000); // push {lr}
    arm(&mut code, 0x44, 0xEE1D_5F70); // mrc TP -> r5
    arm(&mut code, 0x48, 0xE515_6004); // ldr r6, [r5, #-4]
    arm(&mut code, 0x4C, 0xEE1D_7F50); // mrc TPIDRURW -> r7
    arm(&mut code, 0x50, bl(BASE + 0x50, STUB)); // import 0: record
    arm(&mut code, 0x54, bl(BASE + 0x54, STUB + 16)); // import 4: ThreadExit
    arm(&mut code, 0x58, 0xE3A0_0063); // mov r0, #99 (unreached)
    arm(&mut code, 0x5C, 0xE8BD_8000); // pop {pc}
    // Entry 3, last (BASE+0x80): record (launch args here), return 33.
    arm(&mut code, 0x80, 0xE92D_4000); // push {lr}
    arm(&mut code, 0x84, bl(BASE + 0x84, STUB)); // import 0: record
    arm(&mut code, 0x88, 0xE3A0_0021); // mov r0, #33
    arm(&mut code, 0x8C, 0xE8BD_8000); // pop {pc}
    // EXIT handler (BASE+0x300): record, return 99 (discarded).
    arm(&mut code, 0x300, 0xE92D_4000); // push {lr}
    arm(&mut code, 0x304, bl(EXIT_HANDLER + 4, STUB)); // import 0: record
    arm(&mut code, 0x308, 0xE3A0_0063); // mov r0, #99
    arm(&mut code, 0x30C, 0xE8BD_8000); // pop {pc}

    let host = Arc::new(Mutex::new(SeqMock {
        exit_handlers: true,
        ..SeqMock::default()
    }));
    let engine =
        DynarmicEngine::with_defaults(&code, BASE, 0x4_0000, &seq_externs(), &[], host.clone())
            .expect("engine");
    let main = engine
        .spawn_main_seq(
            &[BASE, BASE + 0x40, BASE + 0x80],
            [0xA0, 0xA1, 0xA2, 0xA3],
            STACK_TOP,
            0x40,
            0xA0,
        )
        .expect("main seq");
    let mut scheduler = Scheduler::new(engine, host.clone(), main);
    assert_eq!(
        scheduler.run_frames(u64::MAX, 10_000),
        RunReport::Finished(33),
        "last entry's return code, not an intermediate's or handler's"
    );
    let mock = host.lock().unwrap();
    assert_eq!(mock.tls_calls, 1, "TLS allocated once for the sequence");
    assert_eq!(
        mock.events,
        vec![
            "tls",
            "starting:false",
            "starting:false",
            "starting:true",
            "return_calls:33"
        ],
        "entry-starting false..true, EXIT only after the last entry"
    );
    assert_eq!(mock.return_calls, 1);
    // Records: entry1, entry2, ThreadExit dispatch, entry3, handler.
    assert_eq!(mock.seen.len(), 5, "{:?}", mock.seen);
    let (e1, e2, exit, e3, handler) = (
        &mock.seen[0],
        &mock.seen[1],
        &mock.seen[2],
        &mock.seen[3],
        &mock.seen[4],
    );
    assert_eq!(e1.args, [0; 4], "no launch args on intermediate entries");
    assert_eq!(e1.r4, 0x5A);
    assert_eq!(e1.r5, TLS_BASE, "TPIDRURO is the TLS block");
    assert_eq!(e1.r6, 0x1111_2223, "TLS init image seeded, then bumped");
    assert_eq!(e2.args, [0; 4], "args zeroed again on entry 2");
    assert_eq!(e2.r4, 0x5A, "registers preserved across entries");
    assert_eq!(
        e2.r5,
        TLS_BASE + 4,
        "TPIDRURW write preserved and read back via TPIDRURO"
    );
    assert_eq!(
        e2.r6, 0x1111_2223,
        "TLS not re-seeded: entry 1's write survives"
    );
    assert_eq!(e2.r7, TLS_BASE + 4, "TPIDRURW aliases TPIDRURO");
    assert_eq!(e2.vfp0, 0xABCD_0001, "VFP preserved across entries");
    assert_eq!(exit.index, 4, "entry 2 ended via ThreadExit");
    assert_eq!(e3.args, [0xA0, 0xA1, 0xA2, 0xA3], "args only on last");
    assert_eq!(e3.r4, 0x5A, "registers preserved into the last entry");
    assert_eq!(e3.r6, 0x1111_2223);
    assert_eq!(e3.vfp0, 0xABCD_0001, "VFP preserved into the last entry");
    assert_eq!(e1.sp, STACK_TOP - 4);
    assert_eq!(e2.sp, STACK_TOP - 4, "fresh stack per entry");
    assert_eq!(e3.sp, STACK_TOP - 4, "fresh stack on the last entry");
    assert_eq!(
        handler.args,
        [8, 0x40, 33, 0xC0FF_EE00],
        "EXIT handler seeded after the last entry"
    );
}

#[test]
fn main_seq_block_flip_call_guest_quantum_resume() {
    let mut code = vec![0u8; 0x400];
    // Intermediate entry: Block, Flip, CallGuest, then a 50-trip
    // import loop that a tiny quantum must preempt repeatedly.
    arm(&mut code, 0x00, 0xE92D_4000); // push {lr}
    arm(&mut code, 0x04, bl(BASE + 4, STUB + 4)); // import 1: Block once
    arm(&mut code, 0x08, bl(BASE + 8, STUB + 8)); // import 2: Flip
    arm(&mut code, 0x0C, bl(BASE + 0xC, STUB + 12)); // import 3: CallGuest
    arm(&mut code, 0x10, 0xE3A0_0000); // mov r0, #0
    arm(&mut code, 0x14, bl(BASE + 0x14, STUB + 28)); // loop: import 7, r0 += 1
    arm(&mut code, 0x18, 0xE350_0032); // cmp r0, #50
    // blt loop (BASE+0x14)
    arm(&mut code, 0x1C, 0xBAFF_FFFC);
    arm(&mut code, 0x20, 0xE3A0_0005); // mov r0, #5
    arm(&mut code, 0x24, 0xE8BD_8000); // pop {pc}
    // Last entry: return 7.
    arm(&mut code, 0x40, 0xE3A0_0007); // mov r0, #7
    arm(&mut code, 0x44, 0xE12F_FF1E); // bx lr
    // Guest function for CallGuest: r0 += 1; bx lr.
    arm(&mut code, 0x100, 0xE280_0001);
    arm(&mut code, 0x104, 0xE12F_FF1E);

    let host = Arc::new(Mutex::new(SeqMock::default()));
    // Tiny quantum: the intermediate loop suspends many times and
    // must resume the same entry without re-notifying or re-seeding.
    let engine = DynarmicEngine::new(
        &code,
        BASE,
        0x4_0000,
        &seq_externs(),
        &[],
        &[],
        false,
        host.clone(),
        64,
        DEFAULT_CODE_CACHE,
        16,
    )
    .expect("engine");
    let main = engine
        .spawn_main_seq(&[BASE, BASE + 0x40], [0; 4], STACK_TOP, 0x40, 0xA0)
        .expect("main seq");
    let mut scheduler = Scheduler::new(engine, host.clone(), main);
    assert_eq!(
        scheduler.run_frames(1, 100_000),
        RunReport::FramesReached(1),
        "flip inside the intermediate entry"
    );
    assert_eq!(
        scheduler.run_frames(u64::MAX, 100_000),
        RunReport::Finished(7),
        "sequence finishes after block/flip/call/quantum resumes"
    );
    let mock = host.lock().unwrap();
    assert_eq!(mock.tls_calls, 1);
    assert_eq!(
        mock.events,
        vec!["tls", "starting:false", "starting:true", "return_calls:7"],
        "suspends do not re-notify; EXIT asked only after the last entry"
    );
    assert_eq!(mock.guest_call_result, Some((42, 0)), "CallGuest in seq");
    assert_eq!(mock.loop_calls, 50, "quantum resumed the loop exactly");
    // Flip dispatch saw the resume code applied after the Block.
    let flip = mock.seen.iter().find(|s| s.index == 2).expect("flip seen");
    assert_eq!(flip.args[0], 0x1234, "resume code after Block in seq");
}

#[test]
fn main_seq_halt_fatal_finish_thread_exit_last() {
    // Intermediate Halt/Fatal finish the thread; the next entry and
    // EXIT handlers never run. ThreadExit on the last entry ends it.
    for (stub_index, mov_r0, expect) in [
        (5u32, 0xE3A0_0037u32, "halt"), // mov r0, #55; Halt
        (6, 0xE3A0_0037, "fatal"),      // mov r0, #55; Fatal
        (4, 0xE3A0_002C, "exit-last"),  // mov r0, #44; ThreadExit (last)
    ] {
        let mut code = vec![0u8; 0x400];
        let (first, second) = if expect == "exit-last" {
            // Entry 1 returns, entry 2 (last) exits itself.
            arm(&mut code, 0x00, 0xE3A0_0001); // mov r0, #1
            arm(&mut code, 0x04, 0xE12F_FF1E); // bx lr
            arm(&mut code, 0x40, mov_r0);
            arm(&mut code, 0x44, bl(BASE + 0x44, STUB + stub_index * 4));
            (BASE, BASE + 0x40)
        } else {
            arm(&mut code, 0x00, 0xE92D_4000); // push {lr}
            arm(&mut code, 0x04, mov_r0);
            arm(&mut code, 0x08, bl(BASE + 8, STUB + stub_index * 4));
            arm(&mut code, 0x40, 0xE3A0_0007); // mov r0, #7 (must not run)
            arm(&mut code, 0x44, 0xE12F_FF1E); // bx lr
            (BASE, BASE + 0x40)
        };
        let host = Arc::new(Mutex::new(SeqMock {
            exit_handlers: true,
            ..SeqMock::default()
        }));
        let engine =
            DynarmicEngine::with_defaults(&code, BASE, 0x4_0000, &seq_externs(), &[], host.clone())
                .expect("engine");
        let main = engine
            .spawn_main_seq(&[first, second], [0; 4], STACK_TOP, 0x40, 0xA0)
            .expect("main seq");
        let mut scheduler = Scheduler::new(engine, host.clone(), main);
        let report = scheduler.run_frames(u64::MAX, 10_000);
        let mock = host.lock().unwrap();
        match expect {
            "halt" => {
                assert_eq!(report, RunReport::Finished(55), "halt code");
                assert_eq!(mock.events, vec!["tls", "starting:false"]);
            }
            "fatal" => {
                assert!(
                    matches!(&report, RunReport::Error(m) if m.contains("boom")),
                    "fatal report: {report:?}"
                );
                assert_eq!(mock.events, vec!["tls", "starting:false"]);
            }
            _ => {
                assert_eq!(report, RunReport::Finished(44), "thread exit code");
                assert_eq!(
                    mock.events,
                    vec!["tls", "starting:false", "starting:true"],
                    "no engine EXIT pass after ThreadExit"
                );
            }
        }
        assert_eq!(mock.return_calls, 0, "{expect}: no EXIT handlers owed");
    }
    // Empty sequence is rejected.
    let host = Arc::new(Mutex::new(SeqMock::default()));
    let engine =
        DynarmicEngine::with_defaults(&[0u8; 16], BASE, 0x4_0000, &[], &[], host).expect("engine");
    assert!(
        engine
            .spawn_main_seq(&[], [0; 4], STACK_TOP, 0x40, 0xA0)
            .is_none()
    );
}

#[test]
fn redirect_trap_preserves_guest_memory_and_conflicts_rejected() {
    let mut code = vec![0u8; 0x1_0010];
    arm(&mut code, 0x00, 0xE92D_4000); // push {lr}
    arm(&mut code, 0x04, bl(BASE + 4, STUB)); // bl redirect stub
    arm(&mut code, 0x08, 0xE3A0_0007); // mov r0, #7
    arm(&mut code, 0x0C, 0xE8BD_8000); // pop {pc}
    thumb16(&mut code, 0x100, 0x2005); // thumb target: movs r0, #5
    thumb16(&mut code, 0x102, 0x4770); // bx lr
    // Sentinels in the stub word and the word after it: the trap
    // is synthesized on fetch, so neither may be patched.
    arm(&mut code, (STUB - BASE) as usize, 0x1111_2222);
    arm(&mut code, (STUB - BASE + 4) as usize, 0x3333_4444);
    let target = BASE + 0x100;

    let host = Arc::new(Mutex::new(SeqMock::default()));
    // Identical duplicates deduplicate, for redirects and externs;
    // a Thumb bit on a stub address normalizes away.
    let engine = DynarmicEngine::with_defaults(
        &code,
        BASE,
        0x4_0000,
        &[(STUB + 0x40, 0), (STUB + 0x41, 0)],
        &[(STUB, target, true), (STUB | 1, target | 1, false)],
        host.clone(),
    )
    .expect("identical duplicates accepted");
    assert_eq!(
        engine.read_guest(STUB, 8),
        [0x1111_2222u32.to_le_bytes(), 0x3333_4444u32.to_le_bytes()].concat(),
        "stub and stub+4 keep the image's bytes: no veneer is patched"
    );
    assert_eq!(engine.try_read_word(STUB + 4), Some(0x3333_4444));
    let main = engine
        .spawn_main(BASE, STACK_TOP, 0x40, 0xA0)
        .expect("main");
    let mut scheduler = Scheduler::new(engine.clone(), host.clone(), main);
    assert_eq!(
        scheduler.run_frames(u64::MAX, 10_000),
        RunReport::Finished(7),
        "redirect trap reaches the Thumb target and returns"
    );
    assert_eq!(
        engine.read_guest(STUB, 8),
        [0x1111_2222u32.to_le_bytes(), 0x3333_4444u32.to_le_bytes()].concat(),
        "running through the stub does not patch it either"
    );

    // Conflicts are rejected at construction.
    let reject = |externs: &[(u32, u32)], redirects: &[(u32, u32, bool)]| {
        DynarmicEngine::with_defaults(&code, BASE, 0x4_0000, externs, redirects, host.clone())
            .is_none()
    };
    let accept = |externs: &[(u32, u32)], redirects: &[(u32, u32, bool)]| {
        DynarmicEngine::with_defaults(&code, BASE, 0x4_0000, externs, redirects, host.clone())
            .is_some()
    };
    assert!(
        reject(&[], &[(STUB, target, true), (STUB, target + 4, true)]),
        "same stub, different target"
    );
    assert!(
        reject(&[], &[(STUB, target, true), (STUB, target, false)]),
        "same stub, different thumb"
    );
    assert!(
        reject(&[(STUB, 0)], &[(STUB, target, true)]),
        "extern and redirect share a stub"
    );
    assert!(reject(&[(STUB, 0), (STUB, 1)], &[]), "extern conflict");
    assert!(
        reject(&[], &[(STUB, target, true), (STUB + 2, target, true)]),
        "two stubs sharing one aligned word"
    );
    assert!(
        reject(&[(STUB + 2, 0)], &[(STUB, target, true)]),
        "extern 2 bytes from a redirect stub"
    );
    assert!(
        reject(&[(0xFFFF_0000, 0)], &[]),
        "stub on the return sentinel"
    );
    assert!(
        reject(&[], &[(0xFFFF_0002, target, true)]),
        "stub in the return sentinel's word"
    );
    // Neighbours are ordinary stubs now: nothing is patched, so
    // stub+4 needs no literal slot.
    assert!(
        accept(&[(STUB + 4, 0)], &[(STUB, target, true)]),
        "extern at stub+4"
    );
    assert!(
        accept(&[], &[(STUB, target, true), (STUB + 4, target, true)]),
        "redirect at stub+4"
    );
    assert!(
        accept(&[], &[(STUB + 2, target, true)]),
        "a lone 2-mod-4 stub"
    );
    // Stubs outside guest memory trap on fetch just the same, and
    // import indices have no immediate-width limit.
    assert!(
        accept(&[], &[(BASE + 0x3_FFFC, target, true)]),
        "stub at memory end"
    );
    assert!(accept(&[], &[(BASE - 4, target, true)]), "stub below base");
    assert!(accept(&[(STUB, u32::MAX)], &[]), "largest import index");
}

#[test]
fn thumb_entries_force_thumb_thread_entries() {
    let mut code = vec![0u8; 0x400];
    thumb16(&mut code, 0x00, 0x2001); // movs r0, #1
    thumb16(&mut code, 0x02, 0x4770); // bx lr
    thumb16(&mut code, 0x40, 0x200C); // movs r0, #12
    thumb16(&mut code, 0x42, 0x4770); // bx lr
    let host = Arc::new(Mutex::new(SeqMock::default()));
    // Retail shape: entry addresses are even (Thumb bit stripped),
    // thumb_entries says they are Thumb anyway.
    let mut engine = DynarmicEngine::new(
        &code,
        BASE,
        0x4_0000,
        &[],
        &[],
        &[],
        true,
        host.clone(),
        1_000_000,
        DEFAULT_CODE_CACHE,
        16,
    )
    .expect("engine");
    let main = engine
        .spawn_main_seq(&[BASE, BASE + 0x40], [0; 4], STACK_TOP, 0x40, 0xA0)
        .expect("main seq");
    let mut scheduler = Scheduler::new(engine.clone(), host.clone(), main);
    assert_eq!(
        scheduler.run_frames(u64::MAX, 10_000),
        RunReport::Finished(12),
        "even sequence entries run as Thumb"
    );
    // A spawned worker entry (host strips the bit the same way).
    let mut worker = engine
        .spawn(&Reentry {
            entry: BASE + 0x40,
            arg_len: 0,
            arg_ptr: 0,
            r2: 0,
            r3: 0,
            stack_top: STACK_TOP,
            thid: 0x41,
            priority: 0xA0,
        })
        .expect("worker");
    assert!(
        matches!(
            worker.resume(),
            ThreadStep::Finished(FiberEnd::Returned(12))
        ),
        "even spawned entry runs as Thumb"
    );
}

#[test]
fn clone_host_and_guest_memory_accessors() {
    let mut code = vec![0u8; 0x400];
    arm(&mut code, 0x00, 0xE92D_4000); // push {lr}
    arm(&mut code, 0x04, bl(BASE + 4, STUB + 8)); // import 2: Flip
    arm(&mut code, 0x08, 0xE3A0_0007); // mov r0, #7 (patched later)
    arm(&mut code, 0x0C, 0xE8BD_8000); // pop {pc}
    let host = Arc::new(Mutex::new(SeqMock::default()));
    let engine =
        DynarmicEngine::with_defaults(&code, BASE, 0x4_0000, &seq_externs(), &[], host.clone())
            .expect("engine");
    let clone = engine.clone();
    assert!(Arc::ptr_eq(&clone.host_handle(), &host), "shared host");
    assert_eq!(clone.guest_region(), (BASE, 0x4_0000));
    assert_eq!(clone.read_guest(BASE + 8, 4), 0xE3A0_0007u32.to_le_bytes());
    assert_eq!(clone.try_read_word(BASE + 8), Some(0xE3A0_0007));
    assert_eq!(clone.try_read_word(BASE + 0x4_0000), None, "past end");
    assert_eq!(clone.try_read_word(BASE - 4), None, "below base");
    assert!(clone.read_guest(BASE + 0x4_0000, 4).is_empty(), "OOB read");
    let mut buf = [0xEEu8; 4];
    assert!(clone.read_guest_into(BASE + 8, &mut buf));
    assert_eq!(buf, 0xE3A0_0007u32.to_le_bytes());
    assert!(
        !clone.read_guest_into(BASE + 0x4_0000, &mut buf),
        "OOB bulk read"
    );
    assert_eq!(buf, 0xE3A0_0007u32.to_le_bytes(), "buf untouched on OOB");
    clone.write_guest(BASE + 0x4_0000, &[1, 2, 3, 4]); // dropped, no panic

    let main = engine
        .spawn_main(BASE, STACK_TOP, 0x40, 0xA0)
        .expect("main");
    let mut scheduler = Scheduler::new(engine, host.clone(), main);
    assert_eq!(scheduler.run_frames(1, 10_000), RunReport::FramesReached(1));
    // Patch the next instruction through the clone while the
    // scheduler owns the other handle; invalidation must apply.
    clone.write_guest(BASE + 8, &0xE3A0_0015u32.to_le_bytes()); // mov r0, #21
    assert_eq!(clone.try_read_word(BASE + 8), Some(0xE3A0_0015));
    assert_eq!(
        scheduler.run_frames(u64::MAX, 10_000),
        RunReport::Finished(21),
        "write through clone is executed after invalidation"
    );
}

/// ARM `blx` immediate: switch to Thumb at `target`.
fn blx_arm(pc: u32, target: u32) -> u32 {
    let offset = target.wrapping_sub(pc).wrapping_sub(8) as i32;
    assert!(offset % 2 == 0);
    0xFA00_0000 | (((offset >> 1) & 1) as u32) << 24 | ((offset >> 2) as u32 & 0x00FF_FFFF)
}

/// Thumb-32 branch halves. `kind` selects the second-halfword
/// opcode: BL 0xD000, BLX 0xC000, B.W 0x9000.
fn thumb32_branch(pc: u32, target: u32, kind: u16) -> [u16; 2] {
    let offset = if kind == 0xC000 {
        // BLX measures from Align(pc + 4, 4) and lands word-aligned.
        assert!(target.is_multiple_of(4));
        target as i32 - ((pc + 4) & !3) as i32
    } else {
        target as i32 - pc as i32 - 4
    };
    assert!(offset % 2 == 0, "branch offset {offset:#x}");
    let field = (offset >> 1) as u32 & 0x00FF_FFFF;
    let (s, i1, i2) = ((field >> 23) & 1, (field >> 22) & 1, (field >> 21) & 1);
    let hi = (field >> 11) & 0x3FF;
    let lo = field & 0x7FF;
    if kind == 0xC000 {
        assert!(lo & 1 == 0, "BLX low bit must be zero");
    }
    let j1 = u32::from(i1 == s);
    let j2 = u32::from(i2 == s);
    [
        (0xF000 | (s << 10) | hi) as u16,
        (kind as u32 | (j1 << 13) | (j2 << 11) | lo) as u16,
    ]
}

fn bl_thumb(pc: u32, target: u32) -> [u16; 2] {
    thumb32_branch(pc, target, 0xD000)
}
fn blx_thumb(pc: u32, target: u32) -> [u16; 2] {
    thumb32_branch(pc, target, 0xC000)
}
fn b_thumb_w(pc: u32, target: u32) -> [u16; 2] {
    thumb32_branch(pc, target, 0x9000)
}
/// ARM unconditional branch.
fn b_arm(pc: u32, target: u32) -> u32 {
    0xEA00_0000 | ((target.wrapping_sub(pc).wrapping_sub(8) >> 2) & 0x00FF_FFFF)
}

fn put_thumb32(code: &mut [u8], off: usize, halves: [u16; 2]) {
    thumb16(code, off, halves[0]);
    thumb16(code, off + 2, halves[1]);
}

/// Records every dispatch's full register file; each import adds 1
/// to r0, except index 999, which asks for a guest call once and
/// then answers with the guest call's result.
#[derive(Default)]
struct TrapMock {
    seen: Vec<(u32, [u32; 16])>,
    guest_call_entry: u32,
    guest_call_pending: bool,
    guest_call_result: Option<(u32, u32)>,
}

impl ImportDispatch for TrapMock {
    fn dispatch(
        &mut self,
        index: u32,
        regs: &mut [u32; 16],
        _vfp: &mut [u32; 16],
        _mem: &mut dyn RuntimeMemory,
        _base: u32,
    ) -> SvcOutcome {
        self.seen.push((index, *regs));
        if index == 999 {
            if let Some((r0, _)) = self.guest_call_result {
                regs[0] = r0;
                return SvcOutcome::Continue;
            }
            self.guest_call_pending = true;
            return SvcOutcome::CallGuest;
        }
        regs[0] += 1;
        SvcOutcome::Continue
    }
    fn take_guest_call(&mut self, _thid: i32) -> Option<GuestCall> {
        if self.guest_call_pending {
            self.guest_call_pending = false;
            Some(GuestCall {
                entry: self.guest_call_entry,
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
}

#[test]
fn dual_mode_extern_and_redirect_calls() {
    // One stub set entered from Thumb and from ARM, by bl and by
    // the mode-switching blx, including indices past any SVC
    // immediate, an adjacent stub at stub+4, and 2-mod-4 stubs.
    const THUMB_FN: u32 = BASE + 0x200;
    const ARM_FN: u32 = BASE + 0x300;
    let externs: [(u32, u32); 4] = [
        (STUB, 300),
        (STUB + 4, 301),
        (STUB + 0x10, 70_000),
        (STUB + 0x42, 303),
    ];
    let redirects: [(u32, u32, bool); 4] = [
        (STUB + 0x20, THUMB_FN, true),
        (STUB + 0x24, ARM_FN, false),
        (STUB + 0x30, ARM_FN, false),
        (STUB + 0x52, THUMB_FN, true),
    ];
    let mut code = vec![0u8; (STUB - BASE + 0x60) as usize];
    // Sentinel pattern over the whole stub region: traps are
    // synthesized on fetch, so every byte must survive both runs.
    for off in (0..0x60).step_by(4) {
        arm(
            &mut code,
            (STUB - BASE) as usize + off,
            0xA500_0000 | off as u32,
        );
    }
    // Thumb callee: r0 += 10, r1 = r12, bx lr.
    thumb16(&mut code, 0x200, 0x300A); // adds r0, #10
    thumb16(&mut code, 0x202, 0x4661); // mov r1, r12
    thumb16(&mut code, 0x204, 0x4770); // bx lr
    // ARM callee: r0 += 20, r1 = r12, bx lr.
    arm(&mut code, 0x300, 0xE280_0014);
    arm(&mut code, 0x304, 0xE1A0_100C);
    arm(&mut code, 0x308, 0xE12F_FF1E);

    // Thumb main at BASE. r4 = r12 = 0x44 across every call.
    thumb16(&mut code, 0x00, 0xB500); // push {lr}
    thumb16(&mut code, 0x02, 0x2444); // movs r4, #0x44
    thumb16(&mut code, 0x04, 0x46A4); // mov r12, r4
    thumb16(&mut code, 0x06, 0x2000); // movs r0, #0
    let thumb_calls: [(usize, [u16; 2]); 8] = [
        (0x08, bl_thumb(BASE + 0x08, STUB)),
        (0x0C, bl_thumb(BASE + 0x0C, STUB + 4)),
        (0x10, blx_thumb(BASE + 0x10, STUB + 0x10)),
        (0x14, bl_thumb(BASE + 0x14, STUB + 0x20)),
        (0x18, blx_thumb(BASE + 0x18, STUB + 0x30)),
        (0x1C, bl_thumb(BASE + 0x1C, STUB + 0x24)),
        (0x20, bl_thumb(BASE + 0x20, STUB + 0x42)),
        (0x24, bl_thumb(BASE + 0x24, STUB + 0x52)),
    ];
    for (off, halves) in thumb_calls {
        put_thumb32(&mut code, off, halves);
    }
    thumb16(&mut code, 0x28, 0xBD00); // pop {pc}

    // ARM main at BASE+0x80, same sequence mirrored. r4 = r12 = 0x55.
    arm(&mut code, 0x80, 0xE92D_4000); // push {lr}
    arm(&mut code, 0x84, 0xE3A0_4055); // mov r4, #0x55
    arm(&mut code, 0x88, 0xE1A0_C004); // mov r12, r4
    arm(&mut code, 0x8C, 0xE3A0_0000); // mov r0, #0
    let arm_calls: [(usize, u32); 8] = [
        (0x90, bl(BASE + 0x90, STUB)),
        (0x94, bl(BASE + 0x94, STUB + 4)),
        (0x98, blx_arm(BASE + 0x98, STUB + 0x10)),
        (0x9C, blx_arm(BASE + 0x9C, STUB + 0x20)),
        (0xA0, bl(BASE + 0xA0, STUB + 0x30)),
        (0xA4, bl(BASE + 0xA4, STUB + 0x24)),
        // 2-mod-4 stubs are Thumb-entry only (an ARM branch to one
        // aligns the PC down to stub-2), so ARM reaches them by blx.
        (0xA8, blx_arm(BASE + 0xA8, STUB + 0x42)),
        (0xAC, blx_arm(BASE + 0xAC, STUB + 0x52)),
    ];
    for (off, word) in arm_calls {
        arm(&mut code, off, word);
    }
    arm(&mut code, 0xB0, 0xE8BD_8000); // pop {pc}

    // 1+1+1 (externs) +10+20+20 (redirects) +1 (2-mod-4 extern)
    // +10 (2-mod-4 redirect) = 64 either way.
    for (entry, thumb_main, marker) in [(BASE | 1, true, 0x44u32), (BASE + 0x80, false, 0x55)] {
        let host = Arc::new(Mutex::new(TrapMock::default()));
        let engine = DynarmicEngine::with_defaults(
            &code,
            BASE,
            0x4_0000,
            &externs,
            &redirects,
            host.clone(),
        )
        .expect("engine");
        let main = engine
            .spawn_main(entry, STACK_TOP, 0x40, 0xA0)
            .expect("main");
        let mut scheduler = Scheduler::new(engine.clone(), host.clone(), main);
        assert_eq!(
            scheduler.run_frames(u64::MAX, 10_000),
            RunReport::Finished(64),
            "dual-mode sequence from {} main",
            if thumb_main { "Thumb" } else { "ARM" }
        );
        let mock = host.lock().unwrap();
        let indices: Vec<u32> = mock.seen.iter().map(|(i, _)| *i).collect();
        assert_eq!(
            indices,
            vec![300, 301, 70_000, 303],
            "index from PC, not immediate"
        );
        // PC past the SVC names the stub: +2 entered in Thumb, +4
        // in ARM. The blx calls flip which one applies.
        let want_pcs: Vec<u32> = if thumb_main {
            vec![STUB + 2, STUB + 6, STUB + 0x14, STUB + 0x44]
        } else {
            vec![STUB + 4, STUB + 8, STUB + 0x12, STUB + 0x44]
        };
        let pcs: Vec<u32> = mock.seen.iter().map(|(_, regs)| regs[15]).collect();
        assert_eq!(pcs, want_pcs, "stub identity from PC");
        for (_, regs) in &mock.seen {
            assert_eq!(regs[4], marker, "r4 preserved into dispatch");
            assert_eq!(regs[12], marker, "r12 preserved into dispatch");
            assert_eq!(
                regs[14] & 1,
                u32::from(thumb_main),
                "lr carries the caller's mode for the return"
            );
        }
        drop(mock);
        // The stub region's bytes are the image's own after running.
        let mut want = Vec::new();
        for off in (0..0x60).step_by(4) {
            want.extend_from_slice(&(0xA500_0000u32 | off as u32).to_le_bytes());
        }
        assert_eq!(engine.read_guest(STUB, 0x60), want, "stub bytes preserved");
    }
}

#[test]
fn tail_branches_to_stubs_return_to_the_caller() {
    // A tail branch (b / b.w) into a stub leaves lr pointing at
    // the original caller: the extern dispatch and the redirect
    // jump must both honour it, in both modes.
    const THUMB_FN: u32 = BASE + 0x200;
    const ARM_FN: u32 = BASE + 0x300;
    let mut code = vec![0u8; 0x400];
    thumb16(&mut code, 0x200, 0x300A); // adds r0, #10
    thumb16(&mut code, 0x202, 0x4770); // bx lr
    arm(&mut code, 0x300, 0xE280_0014); // add r0, r0, #20
    arm(&mut code, 0x304, 0xE12F_FF1E); // bx lr

    // Thumb main -> tail b.w to extern (r0 5 -> 6).
    thumb16(&mut code, 0x00, 0xB500); // push {lr}
    thumb16(&mut code, 0x02, 0x2005); // movs r0, #5
    put_thumb32(&mut code, 0x04, bl_thumb(BASE + 0x04, BASE + 0x40));
    thumb16(&mut code, 0x08, 0xBD00); // pop {pc}
    put_thumb32(&mut code, 0x40, b_thumb_w(BASE + 0x40, STUB));
    // ARM main -> tail b to redirect-to-Thumb (r0 0 -> 10).
    arm(&mut code, 0x80, 0xE92D_4000); // push {lr}
    arm(&mut code, 0x84, 0xE3A0_0000); // mov r0, #0
    arm(&mut code, 0x88, bl(BASE + 0x88, BASE + 0xC0));
    arm(&mut code, 0x8C, 0xE8BD_8000); // pop {pc}
    arm(&mut code, 0xC0, b_arm(BASE + 0xC0, STUB + 0x10));
    // Thumb main -> tail b.w to redirect-to-ARM (r0 0 -> 20).
    thumb16(&mut code, 0x100, 0xB500); // push {lr}
    thumb16(&mut code, 0x102, 0x2000); // movs r0, #0
    put_thumb32(&mut code, 0x104, bl_thumb(BASE + 0x104, BASE + 0x140));
    thumb16(&mut code, 0x108, 0xBD00); // pop {pc}
    put_thumb32(&mut code, 0x140, b_thumb_w(BASE + 0x140, STUB + 0x20));
    // ARM main -> tail b to extern (r0 5 -> 6).
    arm(&mut code, 0x180, 0xE92D_4000); // push {lr}
    arm(&mut code, 0x184, 0xE3A0_0005); // mov r0, #5
    arm(&mut code, 0x188, bl(BASE + 0x188, BASE + 0x1C0));
    arm(&mut code, 0x18C, 0xE8BD_8000); // pop {pc}
    arm(&mut code, 0x1C0, b_arm(BASE + 0x1C0, STUB));

    let externs = [(STUB, 300)];
    let redirects = [(STUB + 0x10, THUMB_FN, true), (STUB + 0x20, ARM_FN, false)];
    for (entry, want) in [
        (BASE | 1, 6),
        (BASE + 0x80, 10),
        (BASE + 0x101, 20),
        (BASE + 0x180, 6),
    ] {
        let host = Arc::new(Mutex::new(TrapMock::default()));
        let engine = DynarmicEngine::with_defaults(
            &code,
            BASE,
            0x4_0000,
            &externs,
            &redirects,
            host.clone(),
        )
        .expect("engine");
        let main = engine
            .spawn_main(entry, STACK_TOP, 0x40, 0xA0)
            .expect("main");
        let mut scheduler = Scheduler::new(engine, host, main);
        assert_eq!(
            scheduler.run_frames(u64::MAX, 10_000),
            RunReport::Finished(want),
            "tail branch entry {entry:#x}"
        );
    }
}

#[test]
fn thumb_call_guest_and_mov_pc_lr_return() {
    // CallGuest from a Thumb caller, guest function in Thumb
    // returning with `mov pc, lr` (no interworking: the return
    // sentinel is reached still in Thumb state).
    let mut code = vec![0u8; 0x400];
    thumb16(&mut code, 0x00, 0xB500); // push {lr}
    thumb16(&mut code, 0x02, 0x2001); // movs r0, #1
    put_thumb32(&mut code, 0x04, bl_thumb(BASE + 0x04, STUB));
    thumb16(&mut code, 0x08, 0xBD00); // pop {pc}
    // Guest function at BASE+0x200: r0 += 1; mov pc, lr.
    thumb16(&mut code, 0x200, 0x3001); // adds r0, #1
    thumb16(&mut code, 0x202, 0x46F7); // mov pc, lr
    // Plain Thumb entry returning the same way at BASE+0x40.
    thumb16(&mut code, 0x40, 0x2009); // movs r0, #9
    thumb16(&mut code, 0x42, 0x46F7); // mov pc, lr

    let host = Arc::new(Mutex::new(TrapMock {
        guest_call_entry: (BASE + 0x200) | 1,
        ..TrapMock::default()
    }));
    let engine =
        DynarmicEngine::with_defaults(&code, BASE, 0x4_0000, &[(STUB, 999)], &[], host.clone())
            .expect("engine");
    let main = engine
        .spawn_main(BASE | 1, STACK_TOP, 0x40, 0xA0)
        .expect("main");
    let mut scheduler = Scheduler::new(engine.clone(), host.clone(), main);
    assert_eq!(
        scheduler.run_frames(u64::MAX, 10_000),
        RunReport::Finished(42),
        "CallGuest round trip from Thumb"
    );
    {
        let mock = host.lock().unwrap();
        assert_eq!(mock.guest_call_result, Some((42, 0)));
        assert_eq!(mock.seen.len(), 2, "dispatch, guest call, re-dispatch");
    }
    let main = engine
        .spawn_main(BASE + 0x41, STACK_TOP, 0x40, 0xA0)
        .expect("main");
    let mut scheduler = Scheduler::new(engine, host, main);
    assert_eq!(
        scheduler.run_frames(u64::MAX, 10_000),
        RunReport::Finished(9),
        "Thumb mov pc, lr reaches the return trap"
    );
}

#[test]
fn stubs_outside_guest_memory_and_genuine_svc() {
    // Stubs need not lie in guest memory: fetch synthesis is the
    // whole mechanism. A genuine guest SVC, even with a trap
    // marker immediate, is not a stub and stays an error.
    let mut code = vec![0u8; 0x400];
    thumb16(&mut code, 0x00, 0xB500); // push {lr}
    thumb16(&mut code, 0x02, 0x2000); // movs r0, #0
    put_thumb32(&mut code, 0x04, bl_thumb(BASE + 0x04, BASE - 0x1000));
    put_thumb32(&mut code, 0x08, bl_thumb(BASE + 0x08, BASE - 0x0FF0));
    thumb16(&mut code, 0x0C, 0xBD00); // pop {pc}
    thumb16(&mut code, 0x200, 0x300A); // adds r0, #10
    thumb16(&mut code, 0x202, 0x4770); // bx lr
    // Genuine SVCs: Thumb marker immediate, ARM marker immediate.
    thumb16(&mut code, 0x40, 0xDFA5); // svc #0xA5
    thumb16(&mut code, 0x42, 0x4770); // bx lr
    arm(&mut code, 0x80, 0xEF5A_DFA5); // svc #0x5ADFA5
    arm(&mut code, 0x84, 0xE12F_FF1E); // bx lr

    let host = Arc::new(Mutex::new(TrapMock::default()));
    let engine = DynarmicEngine::with_defaults(
        &code,
        BASE,
        0x4_0000,
        &[(BASE - 0x1000, 300)],
        &[(BASE - 0x0FF0, BASE + 0x200, true)],
        host.clone(),
    )
    .expect("engine");
    let main = engine
        .spawn_main(BASE | 1, STACK_TOP, 0x40, 0xA0)
        .expect("main");
    let mut scheduler = Scheduler::new(engine.clone(), host.clone(), main);
    assert_eq!(
        scheduler.run_frames(u64::MAX, 10_000),
        RunReport::Finished(11),
        "extern and redirect stubs below the image"
    );
    for entry in [BASE + 0x41, BASE + 0x80] {
        let main = engine
            .spawn_main(entry, STACK_TOP, 0x40, 0xA0)
            .expect("main");
        let mut scheduler = Scheduler::new(engine.clone(), host.clone(), main);
        assert!(
            matches!(scheduler.run_frames(u64::MAX, 10_000), RunReport::Error(_)),
            "genuine SVC at {entry:#x} is not a trap"
        );
    }
}

#[test]
fn dual_mode_same_engine_redirect_chains_and_cycle() {
    // The same stub entered in both modes on one engine (compiled
    // blocks are keyed by mode), redirect chains through other
    // stubs, and a redirect cycle preempting at the quantum
    // instead of spinning inside one resume.
    let mut code = vec![0u8; 0x400];
    // Thumb main: bl extern; pop {pc}
    thumb16(&mut code, 0x00, 0xB500);
    thumb16(&mut code, 0x02, 0x2000);
    put_thumb32(&mut code, 0x04, bl_thumb(BASE + 0x04, STUB));
    thumb16(&mut code, 0x08, 0xBD00);
    // ARM main: bl extern; bl redirect-to-extern (Thumb entry);
    // pop {pc}. r0: 0 -> 1 -> 2.
    arm(&mut code, 0x40, 0xE92D_4000);
    arm(&mut code, 0x44, 0xE3A0_0000);
    arm(&mut code, 0x48, bl(BASE + 0x48, STUB));
    arm(&mut code, 0x4C, bl(BASE + 0x4C, STUB + 0x10));
    arm(&mut code, 0x50, 0xE8BD_8000);
    // Thumb main: bl redirect-to-redirect-to-extern. r0: 0 -> 1.
    thumb16(&mut code, 0x80, 0xB500);
    thumb16(&mut code, 0x82, 0x2000);
    put_thumb32(&mut code, 0x84, bl_thumb(BASE + 0x84, STUB + 0x20));
    thumb16(&mut code, 0x88, 0xBD00);
    // ARM entry into a self-redirect cycle.
    arm(&mut code, 0xC0, bl(BASE + 0xC0, STUB + 0x30));

    let host = Arc::new(Mutex::new(TrapMock::default()));
    let engine = DynarmicEngine::with_defaults(
        &code,
        BASE,
        0x4_0000,
        &[(STUB, 300)],
        &[
            (STUB + 0x10, STUB, true),
            (STUB + 0x20, STUB + 0x10, false),
            (STUB + 0x30, STUB + 0x30, false),
        ],
        host.clone(),
    )
    .expect("engine");
    for (entry, want) in [(BASE | 1, 1), (BASE + 0x40, 2), (BASE + 0x81, 1)] {
        let main = engine
            .spawn_main(entry, STACK_TOP, 0x40, 0xA0)
            .expect("main");
        let mut scheduler = Scheduler::new(engine.clone(), host.clone(), main);
        assert_eq!(
            scheduler.run_frames(u64::MAX, 10_000),
            RunReport::Finished(want),
            "entry {entry:#x}"
        );
    }
    {
        let mock = host.lock().unwrap();
        let pcs: Vec<u32> = mock.seen.iter().map(|(_, regs)| regs[15]).collect();
        assert_eq!(
            pcs,
            vec![STUB + 2, STUB + 4, STUB + 2, STUB + 2],
            "same stub traps in the mode it was entered in, chains included"
        );
    }
    let main = engine
        .spawn_main(BASE + 0xC0, STACK_TOP, 0x40, 0xA0)
        .expect("main");
    let mut scheduler = Scheduler::new(engine, host, main);
    assert_eq!(
        scheduler.run_frames(u64::MAX, 5),
        RunReport::RoundLimit,
        "redirect cycle suspends at the quantum"
    );
}

#[test]
fn predicated_branch_to_redirect_stub() {
    // A predicated tail branch (last IT slot, the only legal
    // branch-in-IT shape) into a redirect stub reaches the callee
    // unpredicated: its second instruction runs even though the
    // first cleared the EQ flag the IT block was predicated on.
    let mut code = vec![0u8; 0x400];
    // Thumb main: push {lr}; movs r0, #0; bl tail; adds r0, r0, r1; pop {pc}
    thumb16(&mut code, 0x00, 0xB500);
    thumb16(&mut code, 0x02, 0x2000);
    put_thumb32(&mut code, 0x04, bl_thumb(BASE + 0x04, BASE + 0x40));
    thumb16(&mut code, 0x08, 0x1840); // adds r0, r0, r1
    thumb16(&mut code, 0x0A, 0xBD00);
    // Tail at BASE+0x40: cmp r0, #0; it eq; b.w redirect
    thumb16(&mut code, 0x40, 0x2800); // cmp r0, #0
    thumb16(&mut code, 0x42, 0xBF08); // it eq
    put_thumb32(&mut code, 0x44, b_thumb_w(BASE + 0x44, STUB));
    // Callee at BASE+0x200: adds r0, #10 (flags -> NE); movs r1, #7; bx lr
    thumb16(&mut code, 0x200, 0x300A);
    thumb16(&mut code, 0x202, 0x2107);
    thumb16(&mut code, 0x204, 0x4770);

    let host = Arc::new(Mutex::new(TrapMock::default()));
    let engine = DynarmicEngine::with_defaults(
        &code,
        BASE,
        0x4_0000,
        &[],
        &[(STUB, BASE + 0x200, true)],
        host.clone(),
    )
    .expect("engine");
    let main = engine
        .spawn_main(BASE | 1, STACK_TOP, 0x40, 0xA0)
        .expect("main");
    let mut scheduler = Scheduler::new(engine, host, main);
    assert_eq!(
        scheduler.run_frames(u64::MAX, 10_000),
        RunReport::Finished(17),
        "callee runs unpredicated after the redirect jump"
    );
}

/// Host for memory-coherence tests: import 9 patches the guest
/// function at `GUEST_FN` with `patch_word` through the dispatch
/// memory; every other import just continues.
#[derive(Default)]
struct CoherenceMock {
    patch_word: u32,
}

impl ImportDispatch for CoherenceMock {
    fn dispatch(
        &mut self,
        index: u32,
        _regs: &mut [u32; 16],
        _vfp: &mut [u32; 16],
        mem: &mut dyn RuntimeMemory,
        base: u32,
    ) -> SvcOutcome {
        if index == 9 {
            mem.write((GUEST_FN - base) as usize, &self.patch_word.to_le_bytes());
        }
        SvcOutcome::Continue
    }
}

fn coherence_engine(
    code: &[u8],
    externs: &[(u32, u32)],
    host: Arc<Mutex<CoherenceMock>>,
    quantum_ticks: u64,
) -> DynarmicEngine<CoherenceMock> {
    DynarmicEngine::new(
        code,
        BASE,
        0x4_0000,
        externs,
        &[],
        &[],
        false,
        host,
        quantum_ticks,
        DEFAULT_CODE_CACHE,
        256,
    )
    .expect("engine")
}

fn run_to_finish<H: ImportDispatch>(
    thread: &mut vitars_dynarmic::engine::DynarmicThread<H>,
) -> u32 {
    for _ in 0..100_000 {
        match thread.resume() {
            ThreadStep::Finished(FiberEnd::Returned(code)) => return code,
            ThreadStep::Finished(_) => panic!("thread ended without returning"),
            ThreadStep::Suspended(_) => {}
        }
    }
    panic!("thread never finished");
}

#[test]
fn exclusive_monitor_clears_across_resume() {
    // ldrex, burn several quanta spinning, then strex. The monitor
    // record must not survive a resume boundary (the old engine
    // clears it before every resume, as a kernel CLREX would), so
    // the strex fails and the word is untouched. Inside one resume
    // the same sequence succeeds, including across an import exit.
    const DATA: u32 = BASE + 0x800;
    let mut code = vec![0u8; 0x900];
    let mut put = |off: usize, word: u32| {
        code[off..off + 4].copy_from_slice(&word.to_le_bytes());
    };
    put(0x00, 0xE190_2F9F); // ldrex r2, [r0]
    put(0x04, 0xE282_2001); // add r2, r2, #1
    put(0x08, 0xE3A0_40C8); // mov r4, #200
    put(0x0C, 0xE254_4001); // subs r4, r4, #1
    put(0x10, 0x1AFF_FFFD); // bne 0x0C
    put(0x14, 0xE180_3F92); // strex r3, r2, [r0]
    put(0x18, 0xE1A0_0003); // mov r0, r3
    put(0x1C, 0xE12F_FF1E); // bx lr
    put(0x800, 41);

    for (quantum, want_status, want_data) in [(50u64, 1u32, 41u32), (506_586, 0, 42)] {
        let host = Arc::new(Mutex::new(CoherenceMock::default()));
        let engine = coherence_engine(&code, &[], host, quantum);
        let mut main = engine
            .spawn_main_seq(&[BASE], [DATA, 0, 0, 0], STACK_TOP, 0x40, 0xA0)
            .expect("main");
        assert_eq!(
            run_to_finish(&mut main),
            want_status,
            "strex status at quantum {quantum}"
        );
        assert_eq!(
            engine.read_guest(DATA, 4),
            want_data.to_le_bytes(),
            "data word at quantum {quantum}"
        );
    }

    // An import exit inside one resume is not a context switch:
    // ldrex; import; strex still succeeds.
    let mut code = vec![0u8; 0x900];
    let mut put = |off: usize, word: u32| {
        code[off..off + 4].copy_from_slice(&word.to_le_bytes());
    };
    put(0x00, 0xE92D_4000); // push {lr}
    put(0x04, 0xE190_2F9F); // ldrex r2, [r0]
    put(0x08, 0xE282_2001); // add r2, r2, #1
    put(0x0C, bl(BASE + 0x0C, STUB)); // import 0: Continue
    put(0x10, 0xE180_3F92); // strex r3, r2, [r0]
    put(0x14, 0xE1A0_0003); // mov r0, r3
    put(0x18, 0xE8BD_8000); // pop {pc}
    put(0x800, 41);
    let host = Arc::new(Mutex::new(CoherenceMock::default()));
    let engine = coherence_engine(&code, &[(STUB, 0)], host, 506_586);
    let mut main = engine
        .spawn_main_seq(&[BASE], [DATA, 0, 0, 0], STACK_TOP, 0x40, 0xA0)
        .expect("main");
    assert_eq!(run_to_finish(&mut main), 0, "strex across import succeeds");
    assert_eq!(engine.read_guest(DATA, 4), 42u32.to_le_bytes());
}

/// Main that calls `GUEST_FN` (mov r0, #1), patches its first word
/// to `mov r0, #2`, executes `boundary` at 0x14 (then an ISB when
/// `isb`, the architecturally required half of a cache-maintenance
/// sequence), calls it again and returns r0.
fn patching_code(boundary: u32, isb: bool) -> Vec<u8> {
    let mut code = vec![0u8; 0x400];
    let mut put = |off: usize, word: u32| {
        code[off..off + 4].copy_from_slice(&word.to_le_bytes());
    };
    put(0x00, 0xE92D_4000); // push {lr}
    put(0x04, bl(BASE + 4, GUEST_FN));
    put(0x08, 0xE59F_1018); // ldr r1, [pc, #0x18] -> GUEST_FN
    put(0x0C, 0xE59F_2018); // ldr r2, [pc, #0x18] -> mov r0, #2
    put(0x10, 0xE581_2000); // str r2, [r1]
    put(0x14, boundary);
    put(0x18, if isb { 0xF57F_F06F } else { 0xE1A0_0000 }); // isb / mov r0, r0
    put(0x1C, bl(BASE + 0x1C, GUEST_FN));
    put(0x20, 0xE8BD_8000); // pop {pc}
    put(0x28, GUEST_FN);
    put(0x2C, 0xE3A0_0002); // mov r0, #2
    put(0x100, 0xE3A0_0001); // guest fn: mov r0, #1
    put(0x104, 0xE12F_FF1E); // bx lr
    code
}

#[test]
fn guest_code_patch_seen_after_boundary() {
    // Guest store patches already-executed code; after an import
    // boundary the next call must run the new word, not the stale
    // compiled block.
    let code = patching_code(bl(BASE + 0x14, STUB), false);
    let host = Arc::new(Mutex::new(CoherenceMock::default()));
    let engine = coherence_engine(&code, &[(STUB, 0)], host, 506_586);
    let mut main = engine
        .spawn_main(BASE, STACK_TOP, 0x40, 0xA0)
        .expect("main");
    assert_eq!(run_to_finish(&mut main), 2, "patched code executes");
}

#[test]
fn host_dispatch_code_patch_seen_on_return() {
    // The host patches already-executed code through the dispatch
    // memory; the guest must run the new word after the import
    // returns.
    let mut code = vec![0u8; 0x400];
    let mut put = |off: usize, word: u32| {
        code[off..off + 4].copy_from_slice(&word.to_le_bytes());
    };
    put(0x00, 0xE92D_4000); // push {lr}
    put(0x04, bl(BASE + 4, GUEST_FN));
    put(0x08, bl(BASE + 8, STUB)); // import 9: host patches guest fn
    put(0x0C, bl(BASE + 0x0C, GUEST_FN));
    put(0x10, 0xE8BD_8000); // pop {pc}
    put(0x100, 0xE3A0_0001); // guest fn: mov r0, #1
    put(0x104, 0xE12F_FF1E); // bx lr
    let host = Arc::new(Mutex::new(CoherenceMock {
        patch_word: 0xE3A0_0003, // mov r0, #3
    }));
    let engine = coherence_engine(&code, &[(STUB, 9)], host, 506_586);
    let mut main = engine
        .spawn_main(BASE, STACK_TOP, 0x40, 0xA0)
        .expect("main");
    assert_eq!(run_to_finish(&mut main), 3, "host-patched code executes");
}

#[test]
fn cp15_cache_maintenance_invalidates_code() {
    // ICIMVAU (by address, r1 = patched function) and ICIALLU
    // (whole I-cache), each followed by the ISB the architecture
    // requires, must drop the stale compiled block even with no
    // import boundary between patch and re-execution.
    for (name, boundary) in [
        ("ICIMVAU", 0xEE07_1F35), // mcr p15, 0, r1, c7, c5, 1
        ("ICIALLU", 0xEE07_0F15), // mcr p15, 0, r0, c7, c5, 0
    ] {
        let code = patching_code(boundary, true);
        let host = Arc::new(Mutex::new(CoherenceMock::default()));
        let engine = coherence_engine(&code, &[], host, 506_586);
        let mut main = engine
            .spawn_main(BASE, STACK_TOP, 0x40, 0xA0)
            .expect("main");
        assert_eq!(run_to_finish(&mut main), 2, "{name} invalidates");
    }

    // Without an ISB, maintenance still takes effect at the next
    // block boundary: patch, maintenance, branch over a nop to the
    // call. No import exit and no ISB clear-all can mask a missing
    // invalidation here; only the CP15 op itself drops the block.
    // The inner-shareable whole-cache forms (c7, c1) are the ones
    // real cache-flush sequences use, so they are covered here and
    // not only behind an ISB.
    for (name, boundary) in [
        ("ICIMVAU", 0xEE07_1F35),   // mcr p15, 0, r1, c7, c5, 1
        ("ICIALLU", 0xEE07_0F15),   // mcr p15, 0, r0, c7, c5, 0
        ("BPIALL", 0xEE07_0FD5),    // mcr p15, 0, r0, c7, c5, 6
        ("ICIALLUIS", 0xEE07_0F11), // mcr p15, 0, r0, c7, c1, 0
        ("BPIALLIS", 0xEE07_0FD1),  // mcr p15, 0, r0, c7, c1, 6
    ] {
        let mut code = vec![0u8; 0x400];
        let mut put = |off: usize, word: u32| {
            code[off..off + 4].copy_from_slice(&word.to_le_bytes());
        };
        put(0x00, 0xE92D_4000); // push {lr}
        put(0x04, bl(BASE + 4, GUEST_FN));
        put(0x08, 0xE59F_101C); // ldr r1, [pc, #0x1C] -> GUEST_FN
        put(0x0C, 0xE59F_201C); // ldr r2, [pc, #0x1C] -> mov r0, #2
        put(0x10, 0xE581_2000); // str r2, [r1]
        put(0x14, boundary);
        put(0x18, 0xEA00_0000); // b 0x20
        put(0x1C, 0xE1A0_0000); // mov r0, r0 (skipped)
        put(0x20, bl(BASE + 0x20, GUEST_FN));
        put(0x24, 0xE8BD_8000); // pop {pc}
        put(0x2C, GUEST_FN);
        put(0x30, 0xE3A0_0002); // mov r0, #2
        put(0x100, 0xE3A0_0001); // guest fn: mov r0, #1
        put(0x104, 0xE12F_FF1E); // bx lr
        let host = Arc::new(Mutex::new(CoherenceMock::default()));
        let engine = coherence_engine(&code, &[], host, 506_586);
        let mut main = engine
            .spawn_main(BASE, STACK_TOP, 0x40, 0xA0)
            .expect("main");
        assert_eq!(run_to_finish(&mut main), 2, "{name} alone invalidates");
    }
}

#[test]
fn page_table_data_access_and_boundary_fault() {
    // Data pages are mapped in the page table; code pages, page
    // straddles and out-of-region accesses keep callback semantics.
    const DATA: u32 = BASE + 0x8000;
    let mut code = vec![0u8; 0x100];
    let mut put = |off: usize, word: u32| {
        code[off..off + 4].copy_from_slice(&word.to_le_bytes());
    };
    put(0x00, 0xE1A0_7001); // mov r7, r1 (straddle address)
    put(0x04, 0xE3A0_102A); // mov r1, #42
    put(0x08, 0xE580_1000); // str r1, [r0]
    put(0x0C, 0xE590_2000); // ldr r2, [r0]
    put(0x10, 0xE280_3A01); // add r3, r0, #0x1000
    put(0x14, 0xE583_2000); // str r2, [r3]
    put(0x18, 0xE593_4000); // ldr r4, [r3]
    put(0x1C, 0xE1C0_10B1); // strh r1, [r0, #1] (unaligned, in-page)
    put(0x20, 0xE1D0_50B1); // ldrh r5, [r0, #1]
    put(0x24, 0xE587_1000); // str r1, [r7] (straddles into next page)
    put(0x28, 0xE597_2000); // ldr r2, [r7]
    put(0x2C, 0xE352_002A); // cmp r2, #42
    put(0x30, 0x13A0_0001); // movne r0, #1
    put(0x34, 0x112F_FF1E); // bxne lr
    put(0x38, 0xE354_002A); // cmp r4, #42
    put(0x3C, 0x13A0_0002); // movne r0, #2
    put(0x40, 0x112F_FF1E); // bxne lr
    put(0x44, 0xE355_002A); // cmp r5, #42
    put(0x48, 0x13A0_0003); // movne r0, #3
    put(0x4C, 0x112F_FF1E); // bxne lr
    put(0x50, 0xE3A0_0000); // mov r0, #0
    put(0x54, 0xE12F_FF1E); // bx lr
    let host = Arc::new(Mutex::new(CoherenceMock::default()));
    let engine = coherence_engine(&code, &[], host, 506_586);
    let mut main = engine
        .spawn_main_seq(&[BASE], [DATA, DATA + 0xFFE, 0, 0], STACK_TOP, 0x40, 0xA0)
        .expect("main");
    assert_eq!(run_to_finish(&mut main), 0, "page-table data access");
    assert_eq!(engine.read_guest(DATA, 4), [42, 42, 0, 0]);
    // The straddling store's high half overwrote the word at
    // DATA + 0x1000 with zeros.
    assert_eq!(engine.read_guest(DATA + 0x1000, 4), [0, 0, 0, 0]);
    assert_eq!(engine.read_guest(DATA + 0xFFE, 4), 42u32.to_le_bytes());

    // A load just past the guest region faults precisely instead
    // of reading host heap through a mapped last page.
    let mut code = vec![0u8; 0x100];
    code[0..4].copy_from_slice(&0xE590_0000u32.to_le_bytes()); // ldr r0, [r0]
    code[4..8].copy_from_slice(&0xE12F_FF1Eu32.to_le_bytes()); // bx lr
    let host = Arc::new(Mutex::new(CoherenceMock::default()));
    let engine = coherence_engine(&code, &[], host, 506_586);
    let mut main = engine
        .spawn_main_seq(&[BASE], [BASE + 0x4_0000, 0, 0, 0], STACK_TOP, 0x40, 0xA0)
        .expect("main");
    match main.resume() {
        ThreadStep::Finished(FiberEnd::Error(why)) => {
            assert!(why.contains("MemoryFault"), "fault named: {why}");
        }
        ThreadStep::Finished(_) => panic!("out-of-region load returned"),
        ThreadStep::Suspended(_) => panic!("out-of-region load suspended"),
    }

    // A word store straddling the region end faults atomically:
    // the in-region half must not commit through the page table.
    let mut code = vec![0u8; 0x100];
    code[0..4].copy_from_slice(&0xE3A0_102Au32.to_le_bytes()); // mov r1, #42
    code[4..8].copy_from_slice(&0xE580_1000u32.to_le_bytes()); // str r1, [r0]
    code[8..12].copy_from_slice(&0xE12F_FF1Eu32.to_le_bytes()); // bx lr
    let host = Arc::new(Mutex::new(CoherenceMock::default()));
    let engine = coherence_engine(&code, &[], host, 506_586);
    let mut main = engine
        .spawn_main_seq(
            &[BASE],
            [BASE + 0x4_0000 - 2, 0, 0, 0],
            STACK_TOP,
            0x40,
            0xA0,
        )
        .expect("main");
    match main.resume() {
        ThreadStep::Finished(FiberEnd::Error(why)) => {
            assert!(why.contains("MemoryFault"), "fault named: {why}");
        }
        ThreadStep::Finished(_) => panic!("straddling store returned"),
        ThreadStep::Suspended(_) => panic!("straddling store suspended"),
    }
    assert_eq!(
        engine.read_guest(BASE + 0x4_0000 - 2, 2),
        [0, 0],
        "no partial straddle write"
    );

    // An unaligned guest base gets no page table and keeps the
    // callback-only model.
    let mut code = vec![0u8; 0x100];
    code[0..4].copy_from_slice(&0xE3A0_002Au32.to_le_bytes()); // mov r0, #42
    code[4..8].copy_from_slice(&0xE12F_FF1Eu32.to_le_bytes()); // bx lr
    let host = Arc::new(Mutex::new(Mock::default()));
    let engine = DynarmicEngine::with_defaults(&code, BASE + 2, 0x4_0000, &[], &[], host)
        .expect("unaligned-base engine");
    let mut main = engine
        .spawn_main(BASE + 2, STACK_TOP, 0x40, 0xA0)
        .expect("main");
    assert_eq!(run_to_finish(&mut main), 42, "callback-only fallback runs");
}

#[derive(Default)]
struct DirtyMock {
    stamp: u8,
    answers: Vec<(Option<bool>, Option<bool>)>,
}

impl ImportDispatch for DirtyMock {
    fn dispatch(
        &mut self,
        index: u32,
        regs: &mut [u32; 16],
        _vfp: &mut [u32; 16],
        mem: &mut dyn RuntimeMemory,
        _base: u32,
    ) -> SvcOutcome {
        // The texture page at rebased 0x8000, an untouched
        // neighbour at 0xa000.
        match index {
            0 => {
                let (stamp, wrapped) = mem.bump_dirty_epoch().expect("stamps provided");
                assert!(!wrapped);
                self.stamp = stamp;
                mem.protect_range(0x8000, 0x1000);
                mem.protect_range(0xa000, 0x1000);
                // Clean before the guest runs again.
                self.answers.push((
                    mem.dirty_since(0x8000, 0x1000, stamp),
                    mem.dirty_since(0xa000, 0x1000, stamp),
                ));
            }
            1 => {
                self.answers.push((
                    mem.dirty_since(0x8000, 0x1000, self.stamp),
                    mem.dirty_since(0xa000, 0x1000, self.stamp),
                ));
                // Host writes stamp too.
                mem.write(0xa004, &[7]);
                self.answers.push((
                    mem.dirty_since(0x8000, 0x1000, self.stamp),
                    mem.dirty_since(0xa000, 0x1000, self.stamp),
                ));
            }
            _ => {}
        }
        regs[0] = 0;
        SvcOutcome::Continue
    }
}

#[test]
fn protected_page_guest_store_stamps_dirty() {
    let mut code = vec![0u8; 0x200];
    let mut put = |off: usize, word: u32| {
        code[off..off + 4].copy_from_slice(&word.to_le_bytes());
    };
    put(0x00, 0xE92D_4000); // push {lr}
    put(0x04, bl(BASE + 4, STUB)); // import 0: arm + protect
    put(0x08, 0xE59F_1010); // ldr r1, [pc, #0x10] -> BASE+0x8000
    put(0x0C, 0xE3A0_205A); // mov r2, #0x5a
    put(0x10, 0xE581_2000); // str r2, [r1] (through the page table)
    put(0x14, bl(BASE + 0x14, STUB + 4)); // import 1: check
    put(0x18, 0xE3A0_0007); // mov r0, #7
    put(0x1C, 0xE8BD_8000); // pop {pc}
    put(0x20, BASE + 0x8000);
    let host = Arc::new(Mutex::new(DirtyMock::default()));
    let engine = DynarmicEngine::with_defaults(
        &code,
        BASE,
        0x4_0000,
        &[(STUB, 0), (STUB + 4, 1)],
        &[],
        host.clone(),
    )
    .expect("engine");
    let main = engine
        .spawn_main(BASE, BASE + 0x3_0000, 0x40, 0xA0)
        .expect("main");
    let mut scheduler = Scheduler::new(engine, host.clone(), main);
    assert_eq!(
        scheduler.run_frames(u64::MAX, 10_000),
        RunReport::Finished(7)
    );
    assert_eq!(
        host.lock().unwrap().answers,
        vec![
            (Some(false), Some(false)),
            (Some(true), Some(false)),
            (Some(true), Some(true)),
        ],
        "guest store and host write both stamp; untouched page stays clean"
    );
}

/// Fast imports: a context setter and a cached GetThreadId are
/// answered in the engine (the host never sees them), an unknown
/// import still crosses, and the counters split the two.
#[derive(Default)]
struct FastMock {
    calls: Vec<u32>,
}

impl ImportDispatch for FastMock {
    fn dispatch(
        &mut self,
        index: u32,
        regs: &mut [u32; 16],
        _vfp: &mut [u32; 16],
        _mem: &mut dyn RuntimeMemory,
        _base: u32,
    ) -> SvcOutcome {
        self.calls.push(index);
        regs[0] = match index {
            // First GetThreadId answer; a second host answer would
            // differ, so a stale-cache or no-cache run shows.
            2 if self.calls.iter().filter(|&&c| c == 2).count() == 1 => 0x777,
            2 => 0x888,
            _ => 0x111,
        };
        SvcOutcome::Continue
    }
}

fn fast_engine(context: u32) -> (DynarmicEngine<FastMock>, Arc<Mutex<FastMock>>) {
    let mut code = vec![0u8; 0x100];
    let mut put = |off: usize, word: u32| {
        code[off..off + 4].copy_from_slice(&word.to_le_bytes());
    };
    put(0x00, 0xE92D_4000); // push {lr}
    put(0x04, 0xE59F_0074); // ldr r0, [pc, #0x74] -> literal at 0x80
    put(0x08, 0xE3A0_1007); // mov r1, #7
    put(0x0C, bl(BASE + 0xC, STUB)); // import 0: sceGxmSetCullMode
    put(0x10, 0xE59F_0068); // ldr r0, [pc, #0x68]
    put(0x14, 0xE3A0_1009); // mov r1, #9
    put(0x18, bl(BASE + 0x18, STUB + 4)); // import 1: unknown NID
    put(0x1C, bl(BASE + 0x1C, STUB + 8)); // import 2: sceKernelGetThreadId
    put(0x20, bl(BASE + 0x20, STUB + 8)); // again: cached, fast
    put(0x24, 0xE8BD_8000); // pop {pc}
    put(0x80, context);
    let host = Arc::new(Mutex::new(FastMock::default()));
    let externs: Vec<(u32, u32)> = (0..3).map(|i| (STUB + i * 4, i)).collect();
    let import_nids = [
        (0, vitars_core::nid::gxm::SET_CULL_MODE),
        (0, 0xDEAD_BEEF),
        (0, vitars_core::nid::libkernel::GET_THREAD_ID),
    ];
    let engine = DynarmicEngine::new(
        &code,
        BASE,
        0x4_0000,
        &externs,
        &[],
        &import_nids,
        false,
        host.clone(),
        1_000_000,
        DEFAULT_CODE_CACHE,
        16,
    )
    .expect("engine");
    (engine, host)
}

#[test]
fn fast_imports_skip_the_host() {
    const CTX: u32 = BASE + 0x8000;
    let (engine, host) = fast_engine(CTX);
    let main = engine
        .spawn_main(BASE, BASE + 0x3_0000, 0x40, 0xA0)
        .expect("main");
    let mut scheduler = Scheduler::new(engine.clone(), host.clone(), main);
    assert_eq!(
        scheduler.run_frames(u64::MAX, 10_000),
        RunReport::Finished(0x777),
        "second GetThreadId returns the cached id"
    );
    assert_eq!(
        host.lock().unwrap().calls,
        vec![1, 2],
        "only the unknown import and the first GetThreadId cross"
    );
    let word = engine.read_guest(CTX + 4, 4);
    assert_eq!(
        u32::from_le_bytes(word.try_into().unwrap()),
        7,
        "cull mode stored by the fast path"
    );
    assert_eq!(engine.imports_total(), 4, "fast imports still count as imports");
    assert_eq!(engine.guest_stats()[13], 2, "two fast imports");
}

#[test]
fn fast_import_on_a_code_page_falls_back() {
    // The context sits in the page the entry code was fetched from:
    // the store would touch a code page, so the host path runs.
    let (engine, host) = fast_engine(BASE + 0x40);
    let main = engine
        .spawn_main(BASE, BASE + 0x3_0000, 0x40, 0xA0)
        .expect("main");
    let mut scheduler = Scheduler::new(engine.clone(), host.clone(), main);
    assert_eq!(
        scheduler.run_frames(u64::MAX, 10_000),
        RunReport::Finished(0x777)
    );
    assert_eq!(
        host.lock().unwrap().calls,
        vec![0, 1, 2],
        "the setter crossed to the host"
    );
    assert_eq!(engine.guest_stats()[13], 1, "only the cached GetThreadId was fast");
}

/// Phase-B fast imports: a texture bind and a uniform reserve
/// are answered in the engine once a host dispatch has reported
/// the adopted context; before that the bind crosses whole.
#[derive(Default)]
struct PhaseBMock {
    calls: Vec<u32>,
}

const PHASE_B_CTX: u32 = BASE + 0x8000;
const PHASE_B_TEX: u32 = BASE + 0x9000;
const PHASE_B_OUT: u32 = BASE + 0x9100;
const PHASE_B_HANDLE: u32 = BASE + 0x9200;
const PHASE_B_RING: u32 = BASE + 0xA000;

impl ImportDispatch for PhaseBMock {
    fn dispatch(
        &mut self,
        index: u32,
        regs: &mut [u32; 16],
        _vfp: &mut [u32; 16],
        mem: &mut dyn RuntimeMemory,
        base: u32,
    ) -> SvcOutcome {
        self.calls.push(index);
        // The fixtures a real host would have laid down: texture
        // control words, a stamped program handle bound in the
        // context, and the uniform ring.
        use vitars_core::vita::gxmctx::off;
        let mut put = |addr: u32, value: u32| {
            mem.write((addr - base) as usize, &value.to_le_bytes());
        };
        for (i, w) in [0xaaaa_0001u32, 0xbbbb_0002, 0xcccc_0003, 0xdddd_0004]
            .iter()
            .enumerate()
        {
            put(PHASE_B_TEX + i as u32 * 4, *w);
        }
        put(PHASE_B_HANDLE, 0x5658_5047); // gxmprog MAGIC
        put(PHASE_B_HANDLE + 4, 64); // uniform size
        put(PHASE_B_HANDLE + 8, 256); // uniform alloc floor
        put(PHASE_B_HANDLE + 12, BASE + 0x9300); // header
        put(PHASE_B_CTX + off::VERTEX_PROGRAM, PHASE_B_HANDLE);
        put(PHASE_B_CTX + off::UNIFORM_RING_BASE, PHASE_B_RING);
        put(PHASE_B_CTX + off::UNIFORM_RING_END, PHASE_B_RING + 0x2000);
        put(PHASE_B_CTX + off::UNIFORM_RING_CURSOR, PHASE_B_RING);
        regs[0] = 0;
        SvcOutcome::Continue
    }

    fn gxm_context(&self) -> u32 {
        PHASE_B_CTX
    }
}

#[test]
fn phase_b_fast_imports_skip_the_host_once_cached() {
    let mut code = vec![0u8; 0x100];
    let mut put = |off: usize, word: u32| {
        code[off..off + 4].copy_from_slice(&word.to_le_bytes());
    };
    put(0x00, 0xE92D_4000); // push {lr}
    put(0x04, 0xE59F_0074); // ldr r0, ctx
    put(0x08, 0xE3A0_1003); // mov r1, #3 (unit)
    put(0x0C, 0xE59F_2070); // ldr r2, texture
    put(0x10, bl(BASE + 0x10, STUB + 4)); // SetFragmentTexture: crosses, cache fills
    put(0x14, 0xE59F_0064); // ldr r0, ctx
    put(0x18, 0xE3A0_1003); // mov r1, #3
    put(0x1C, 0xE59F_2060); // ldr r2, texture
    put(0x20, bl(BASE + 0x20, STUB + 4)); // SetFragmentTexture: fast
    put(0x24, 0xE59F_0054); // ldr r0, ctx
    put(0x28, 0xE59F_1058); // ldr r1, out
    put(0x2C, bl(BASE + 0x2C, STUB + 8)); // ReserveVertexDefaultUniformBuffer: fast
    put(0x30, 0xE8BD_8000); // pop {pc}
    put(0x80, PHASE_B_CTX);
    put(0x84, PHASE_B_TEX);
    put(0x88, PHASE_B_OUT);
    let host = Arc::new(Mutex::new(PhaseBMock::default()));
    let externs: Vec<(u32, u32)> = (0..3).map(|i| (STUB + i * 4, i)).collect();
    let import_nids = [
        (0, 0xDEAD_BEEF),
        (0, vitars_core::nid::gxm::SET_FRAGMENT_TEXTURE),
        (
            0,
            vitars_core::nid::gxm::RESERVE_VERTEX_DEFAULT_UNIFORM_BUFFER,
        ),
    ];
    let engine = DynarmicEngine::new(
        &code,
        BASE,
        0x4_0000,
        &externs,
        &[],
        &import_nids,
        false,
        host.clone(),
        1_000_000,
        DEFAULT_CODE_CACHE,
        16,
    )
    .expect("engine");
    let main = engine
        .spawn_main(BASE, BASE + 0x3_0000, 0x40, 0xA0)
        .expect("main");
    let mut scheduler = Scheduler::new(engine.clone(), host.clone(), main);
    assert_eq!(scheduler.run_frames(u64::MAX, 10_000), RunReport::Finished(0));
    assert_eq!(
        host.lock().unwrap().calls,
        vec![1],
        "only the first bind crosses; the cached bind and reserve are fast"
    );
    assert_eq!(engine.guest_stats()[13], 2, "two phase-B fast imports");
    let word = |addr: u32| {
        u32::from_le_bytes(engine.read_guest(addr, 4).try_into().unwrap())
    };
    use vitars_core::vita::gxmctx::off;
    let slot = PHASE_B_CTX + off::TEXTURES + 3 * 24;
    assert_eq!(word(slot), PHASE_B_TEX);
    assert_eq!(word(slot + 4), 0xaaaa_0001);
    assert_eq!(word(slot + 16), 0xdddd_0004);
    assert_eq!(word(slot + 20), 0, "not from a precomputed state");
    assert_eq!(word(PHASE_B_OUT), PHASE_B_RING, "reserve hands back the ring cursor");
    assert_eq!(
        word(PHASE_B_CTX + off::UNIFORM_RING_CURSOR),
        PHASE_B_RING + 256,
        "cursor bumped by the alloc floor"
    );
    assert_eq!(word(PHASE_B_CTX + off::VERTEX_UNIFORM), PHASE_B_RING);
    assert_eq!(word(PHASE_B_CTX + off::VERTEX_UNIFORM + 4), 64);
    assert_eq!(word(PHASE_B_CTX + off::VERTEX_UNIFORM + 8), BASE + 0x9300);
}

/// Fast clock imports: the cache fills after a host dispatch,
/// refreshes when a later dispatch moves the clock, drops at the
/// resume boundary, and never fills when the host reports no
/// cacheable clock. Imports: 0 unknown (moves the clock), 1
/// GetProcessTimeWide, 2 GetProcessTimeLow, 3 GetProcessTime,
/// 4 LibcClock, 5 unknown that blocks once.
#[derive(Default)]
struct ClockMock {
    calls: Vec<u32>,
    clock: Option<u64>,
    blocked: bool,
    woke: bool,
}

const CLOCK_T1: u64 = 0x0000_0001_1111_1111;
const CLOCK_T2: u64 = 0x0000_0002_2222_2222;
const CLOCK_T3: u64 = 0x0000_0003_3333_3333;
const CLOCK_T4: u64 = 0x0000_0004_4444_4444;

impl ImportDispatch for ClockMock {
    fn dispatch(
        &mut self,
        index: u32,
        regs: &mut [u32; 16],
        _vfp: &mut [u32; 16],
        mem: &mut dyn RuntimeMemory,
        base: u32,
    ) -> SvcOutcome {
        self.calls.push(index);
        // The host answer a crossed clock spelling gets: the wide
        // pair for 1, the truncated word for 2 and 4, both words
        // through r0 for 3. A host with no cacheable clock still
        // answers, from a value the cache must never serve.
        let t = self.clock.unwrap_or(CLOCK_T3);
        match index {
            0 => {
                self.clock = Some(CLOCK_T2);
                regs[0] = 0;
                SvcOutcome::Continue
            }
            1 => {
                regs[0] = t as u32;
                regs[1] = (t >> 32) as u32;
                SvcOutcome::Continue
            }
            3 => {
                mem.write((regs[0] - base) as usize, &(t as u32).to_le_bytes());
                mem.write(
                    (regs[0] + 4 - base) as usize,
                    &((t >> 32) as u32).to_le_bytes(),
                );
                regs[0] = 0;
                SvcOutcome::Continue
            }
            5 => {
                self.clock = Some(CLOCK_T3);
                self.blocked = true;
                SvcOutcome::Block
            }
            _ => {
                regs[0] = t as u32;
                SvcOutcome::Continue
            }
        }
    }

    fn fast_clock_us(&self) -> Option<u64> {
        self.clock
    }

    fn take_wakes(&mut self) -> Vec<i32> {
        // The clock moves again while the thread is suspended, as a
        // scheduler charge would move it: only a dropped cache
        // keeps the next read from serving the pre-block value.
        if self.blocked && !self.woke {
            self.woke = true;
            self.clock = Some(CLOCK_T4);
            vec![0x40]
        } else {
            Vec::new()
        }
    }
}

fn clock_engine(
    code: &[u8],
    host: Arc<Mutex<ClockMock>>,
) -> DynarmicEngine<ClockMock> {
    let externs: Vec<(u32, u32)> = (0..6).map(|i| (STUB + i * 4, i)).collect();
    let import_nids = [
        (0, 0xDEAD_BEEF),
        (0, vitars_core::nid::libkernel::GET_PROCESS_TIME_WIDE),
        (0, vitars_core::nid::libkernel::GET_PROCESS_TIME_LOW),
        (0, vitars_core::nid::libkernel::GET_PROCESS_TIME),
        (0, vitars_core::nid::processmgr::LIBC_CLOCK),
        (0, 0xDEAD_BEE0),
    ];
    DynarmicEngine::new(
        code,
        BASE,
        0x4_0000,
        &externs,
        &[],
        &import_nids,
        false,
        host,
        1_000_000,
        DEFAULT_CODE_CACHE,
        16,
    )
    .expect("engine")
}

#[test]
fn fast_clock_reads_refresh_after_dispatch_and_drop_at_resume() {
    const BUF: u32 = BASE + 0x8000;
    let mut code = vec![0u8; 0x100];
    let mut put = |off: usize, word: u32| {
        code[off..off + 4].copy_from_slice(&word.to_le_bytes());
    };
    // Each read's r0/r1 pair is stored at r4, which then advances
    // one slot; the store form writes its own slot and its return
    // value lands in the slot after.
    put(0x00, 0xE92D_4000); // push {lr}
    put(0x04, 0xE59F_4074); // ldr r4, [pc, #0x74] -> BUF at 0x80
    put(0x08, bl(BASE + 0x08, STUB + 4)); // wide: crosses, fills cache
    put(0x0C, 0xE584_0000); // str r0, [r4]
    put(0x10, 0xE584_1004); // str r1, [r4, #4]
    put(0x14, 0xE284_4008); // add r4, r4, #8
    put(0x18, bl(BASE + 0x18, STUB + 4)); // wide: fast, same clock
    put(0x1C, 0xE584_0000);
    put(0x20, 0xE584_1004);
    put(0x24, 0xE284_4008);
    put(0x28, bl(BASE + 0x28, STUB)); // unknown: host moves the clock
    put(0x2C, bl(BASE + 0x2C, STUB + 4)); // wide: fast, refreshed clock
    put(0x30, 0xE584_0000);
    put(0x34, 0xE584_1004);
    put(0x38, 0xE284_4008);
    put(0x3C, bl(BASE + 0x3C, STUB + 8)); // low: fast, r1 stays
    put(0x40, 0xE584_0000);
    put(0x44, 0xE584_1004);
    put(0x48, 0xE284_4008);
    put(0x4C, 0xE1A0_0004); // mov r0, r4
    put(0x50, bl(BASE + 0x50, STUB + 12)); // store form: fast
    put(0x54, 0xE584_0008); // str r0, [r4, #8] (the return value)
    put(0x58, 0xE284_4010); // add r4, r4, #16
    put(0x5C, bl(BASE + 0x5C, STUB + 16)); // LibcClock: fast, r1 stays
    put(0x60, 0xE584_0000);
    put(0x64, 0xE584_1004);
    put(0x68, 0xE284_4008);
    put(0x6C, bl(BASE + 0x6C, STUB + 20)); // blocks; clock moves twice
    put(0x70, bl(BASE + 0x70, STUB + 4)); // wide: cache dropped, crosses
    put(0x74, 0xE584_0000);
    put(0x78, 0xE584_1004);
    put(0x7C, 0xE8BD_8000); // pop {pc}
    put(0x80, BUF);
    let host = Arc::new(Mutex::new(ClockMock {
        clock: Some(CLOCK_T1),
        ..ClockMock::default()
    }));
    let engine = clock_engine(&code, host.clone());
    let main = engine
        .spawn_main(BASE, BASE + 0x3_0000, 0x40, 0xA0)
        .expect("main");
    let mut scheduler = Scheduler::new(engine.clone(), host.clone(), main);
    assert_eq!(
        scheduler.run_frames(u64::MAX, 10_000),
        RunReport::Finished(CLOCK_T4 as u32)
    );
    assert_eq!(
        host.lock().unwrap().calls,
        vec![1, 0, 5, 1],
        "only the first wide, the clock-moving unknown, the block \
         and the post-resume wide cross"
    );
    assert_eq!(engine.guest_stats()[13], 5, "five fast clock reads");
    let words: Vec<u32> = engine
        .read_guest(BUF, 64)
        .chunks_exact(4)
        .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
        .collect();
    let pair = |t: u64| [t as u32, (t >> 32) as u32];
    let mut want = Vec::new();
    want.extend(pair(CLOCK_T1)); // crossed wide
    want.extend(pair(CLOCK_T1)); // fast wide, cache exact
    want.extend(pair(CLOCK_T2)); // fast wide after refresh
    want.extend(pair(CLOCK_T2)); // fast low, high word untouched
    want.extend(pair(CLOCK_T2)); // fast store form
    want.extend([0, 0]); // its return value, then untouched
    want.extend(pair(CLOCK_T2)); // fast LibcClock, high untouched
    want.extend(pair(CLOCK_T4)); // crossed wide after the resume
    assert_eq!(words, want);
}

#[test]
fn clock_reads_cross_when_no_clock_is_cacheable() {
    let mut code = vec![0u8; 0x100];
    let mut put = |off: usize, word: u32| {
        code[off..off + 4].copy_from_slice(&word.to_le_bytes());
    };
    put(0x00, 0xE92D_4000); // push {lr}
    put(0x04, bl(BASE + 0x04, STUB + 4)); // wide: crosses
    put(0x08, bl(BASE + 0x08, STUB + 4)); // wide: crosses again
    put(0x0C, bl(BASE + 0x0C, STUB + 16)); // LibcClock: crosses
    put(0x10, 0xE8BD_8000); // pop {pc}
    // No cacheable clock, as in the run-to-completion host: the
    // refresh after each dispatch still reports none.
    let host = Arc::new(Mutex::new(ClockMock::default()));
    let engine = clock_engine(&code, host.clone());
    let main = engine
        .spawn_main(BASE, BASE + 0x3_0000, 0x40, 0xA0)
        .expect("main");
    let mut scheduler = Scheduler::new(engine.clone(), host.clone(), main);
    assert_eq!(
        scheduler.run_frames(u64::MAX, 10_000),
        RunReport::Finished(CLOCK_T3 as u32)
    );
    assert_eq!(host.lock().unwrap().calls, vec![1, 1, 4]);
    assert_eq!(engine.guest_stats()[13], 0, "no fast clock reads");
}

/// Mock for inline-import equivalence: 0 Continue (r0 and s0
/// bump), 1 Block once, 2 Flip, 3 CallGuest once, 4 ThreadExit,
/// 5 Halt, 6 Fatal, 7 Reschedule, 8 lr redirect to a Thumb
/// target, 9 host code patch.
#[derive(Default)]
struct InlineMock {
    calls: Vec<u32>,
    blocked_once: bool,
    guest_call_pending: bool,
    guest_call_result: Option<(u32, u32)>,
}

impl ImportDispatch for InlineMock {
    fn dispatch(
        &mut self,
        index: u32,
        regs: &mut [u32; 16],
        vfp: &mut [u32; 16],
        mem: &mut dyn RuntimeMemory,
        base: u32,
    ) -> SvcOutcome {
        self.calls.push(index);
        match index {
            0 => {
                regs[0] += 1;
                vfp[0] = vfp[0].wrapping_add(0x10);
                SvcOutcome::Continue
            }
            1 if !self.blocked_once => {
                self.blocked_once = true;
                SvcOutcome::Block
            }
            2 => SvcOutcome::Flip,
            3 if self.guest_call_result.is_none() => {
                self.guest_call_pending = true;
                SvcOutcome::CallGuest
            }
            3 => {
                regs[0] = self.guest_call_result.map_or(0, |(r0, _)| r0);
                SvcOutcome::Continue
            }
            4 => SvcOutcome::ThreadExit,
            5 => SvcOutcome::Halt,
            6 => SvcOutcome::Fatal("boom".into()),
            7 => SvcOutcome::Reschedule,
            8 => {
                regs[0] = 55;
                regs[14] = (BASE + 0x80) | 1;
                SvcOutcome::Continue
            }
            9 => {
                mem.write(
                    (GUEST_FN - base) as usize,
                    &0xE3A0_0003u32.to_le_bytes(), // mov r0, #3
                );
                SvcOutcome::Continue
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
        self.blocked_once.then_some(0x1234)
    }
    fn take_wakes(&mut self) -> Vec<i32> {
        vec![0x40]
    }
}

fn inline_externs() -> Vec<(u32, u32)> {
    (0..10).map(|i| (STUB + i * 4, i)).collect()
}

/// One scenario run with inline dispatch on or off: the report,
/// the dispatch order, and the guest counters.
fn run_inline_scenario(
    inline: bool,
    code: &[u8],
    entry: u32,
    externs: &[(u32, u32)],
    redirects: &[(u32, u32, bool)],
) -> (RunReport, Vec<u32>, [u64; 15]) {
    let host = Arc::new(Mutex::new(InlineMock::default()));
    let engine =
        DynarmicEngine::with_defaults(code, BASE, 0x4_0000, externs, redirects, host.clone())
            .expect("engine");
    engine.set_inline_imports(inline);
    let main = engine
        .spawn_main(entry, STACK_TOP, 0x40, 0xA0)
        .expect("main");
    let mut scheduler = Scheduler::new(engine.clone(), host.clone(), main);
    let report = scheduler.run_frames(u64::MAX, 10_000);
    let calls = host.lock().unwrap().calls.clone();
    (report, calls, engine.guest_stats())
}

/// ARM main: push {lr}; bl stub `first`; optionally bl stub
/// `second`; pop {pc}. r0 starts at `r0`.
fn arm_two_imports(first: u32, second: Option<u32>, r0: u32) -> Vec<u8> {
    let mut code = vec![0u8; 0x400];
    arm(&mut code, 0x00, 0xE92D_4000); // push {lr}
    arm(&mut code, 0x04, 0xE3A0_0000 | r0); // mov r0, #r0
    arm(&mut code, 0x08, bl(BASE + 0x08, STUB + first * 4));
    let mut at = 0x0C;
    if let Some(second) = second {
        arm(&mut code, at, bl(BASE + at as u32, STUB + second * 4));
        at += 4;
    }
    arm(&mut code, at, 0xE8BD_8000); // pop {pc}
    arm(&mut code, 0x100, 0xE280_0001); // guest fn: add r0, r0, #1
    arm(&mut code, 0x104, 0xE12F_FF1E); // bx lr
    code
}

#[test]
fn inline_imports_match_exit_dispatch() {
    let externs = inline_externs();
    // Every outcome, plus redirect, host and guest code patches:
    // inline and exit dispatch must agree on the report and the
    // dispatch order. Non-Continue outcomes dispatch once, in
    // the callback, and are never re-dispatched after the halt.
    let mut scenarios: Vec<(&str, Vec<u8>, u32, Vec<(u32, u32)>, Vec<(u32, u32, bool)>)> =
        Vec::new();
    let mut add = |name: &'static str, code: Vec<u8>, entry: u32| {
        scenarios.push((name, code, entry, externs.clone(), Vec::new()));
    };
    add("continue", arm_two_imports(0, Some(0), 0), BASE);
    add("block", arm_two_imports(1, Some(0), 0), BASE);
    add("flip", arm_two_imports(2, Some(0), 5), BASE);
    add("call guest", arm_two_imports(3, None, 0), BASE);
    add("thread exit", arm_two_imports(4, Some(0), 34), BASE);
    add("halt", arm_two_imports(5, Some(0), 33), BASE);
    add("fatal", arm_two_imports(6, Some(0), 0), BASE);
    add("reschedule", arm_two_imports(7, Some(0), 5), BASE);
    // lr modification: the import returns into a Thumb target
    // that sets r0 and pops the saved lr.
    let mut code = arm_two_imports(8, None, 0);
    thumb16(&mut code, 0x80, 0x2038); // movs r0, #56
    thumb16(&mut code, 0x82, 0xBD00); // pop {pc}
    add("lr redirect", code, BASE);
    // Host code patch mid-import, then re-execute the function.
    let mut code = vec![0u8; 0x400];
    arm(&mut code, 0x00, 0xE92D_4000); // push {lr}
    arm(&mut code, 0x04, bl(BASE + 4, GUEST_FN));
    arm(&mut code, 0x08, bl(BASE + 8, STUB + 9 * 4));
    arm(&mut code, 0x0C, bl(BASE + 0x0C, GUEST_FN));
    arm(&mut code, 0x10, 0xE8BD_8000); // pop {pc}
    arm(&mut code, 0x100, 0xE3A0_0001); // mov r0, #1
    arm(&mut code, 0x104, 0xE12F_FF1E); // bx lr
    add("host code patch", code, BASE);
    // Guest code patch, import boundary, re-execute.
    add(
        "guest code patch",
        patching_code(bl(BASE + 0x14, STUB), false),
        BASE,
    );
    // Thumb Continue imports, s0 read back at the end (ARM).
    let mut code = vec![0u8; 0x400];
    thumb16(&mut code, 0x00, 0xB500); // push {lr}
    thumb16(&mut code, 0x02, 0x2000); // movs r0, #0
    put_thumb32(&mut code, 0x04, bl_thumb(BASE + 0x04, STUB));
    put_thumb32(&mut code, 0x08, bl_thumb(BASE + 0x08, STUB));
    thumb16(&mut code, 0x0C, 0xBD00); // pop {pc}
    add("thumb continue", code, BASE | 1);
    let mut code = arm_two_imports(0, Some(0), 0);
    arm(&mut code, 0x10, 0xEE10_0A10); // vmov r0, s0
    arm(&mut code, 0x14, 0xE8BD_8000); // pop {pc}
    add("s0 modification", code, BASE);
    // Redirect trap to a Thumb target, then a Continue import.
    let mut code = arm_two_imports(0, None, 0);
    arm(&mut code, 0x08, bl(BASE + 0x08, STUB + 0x40)); // redirect stub
    arm(&mut code, 0x0C, bl(BASE + 0x0C, STUB)); // import 0
    arm(&mut code, 0x10, 0xE8BD_8000); // pop {pc}
    thumb16(&mut code, 0x80, 0x2005); // movs r0, #5
    thumb16(&mut code, 0x82, 0x4770); // bx lr
    scenarios.push((
        "redirect",
        code,
        BASE,
        externs.clone(),
        vec![(STUB + 0x40, BASE + 0x80, true)],
    ));
    // IT block: the extern stub falls through as the single IT
    // slot, so the SVC is predicated and the IT state in the
    // descriptor must advance past it exactly: taken, the
    // import runs and returns after the block; not taken, no
    // dispatch and execution falls through.
    for (name, cmp_imm, want) in [("it taken", 0u16, 1u32), ("it not taken", 1, 0)] {
        let mut code = vec![0u8; 0x400];
        thumb16(&mut code, 0x00, 0xB500); // push {lr}
        thumb16(&mut code, 0x02, 0x2000); // movs r0, #0
        thumb16(&mut code, 0x04, 0x4904); // ldr r1, [pc, #16] -> 0x18
        thumb16(&mut code, 0x06, 0xBF00); // nop
        put_thumb32(&mut code, 0x08, [0xEA4F, 0x0E01]); // mov.w lr, r1
        thumb16(&mut code, 0x0C, 0x2800 | cmp_imm); // cmp r0, #imm
        thumb16(&mut code, 0x0E, 0xBF00); // nop
        thumb16(&mut code, 0x10, 0xBF08); // it eq
        // 0x12 is the extern stub itself (synthesized svc, EQ
        // slot), at 2 mod 4 so the pop after it is past the
        // stub's synthesized trap word.
        thumb16(&mut code, 0x14, 0xBD00); // pop {pc}
        arm(&mut code, 0x18, BASE + 0x15); // return after the IT block
        let (report, calls, _) =
            run_inline_scenario(true, &code, BASE | 1, &[(BASE + 0x12, 0)], &[]);
        assert_eq!(report, RunReport::Finished(want), "{name} inline");
        assert_eq!(calls, if want == 1 { vec![0] } else { vec![] }, "{name}");
        scenarios.push((name, code, BASE | 1, vec![(BASE + 0x12, 0)], Vec::new()));
    }

    for (name, code, entry, externs, redirects) in &scenarios {
        let (on_report, on_calls, on_stats) =
            run_inline_scenario(true, code, *entry, externs, redirects);
        let (off_report, off_calls, off_stats) =
            run_inline_scenario(false, code, *entry, externs, redirects);
        assert_eq!(on_report, off_report, "{name}: report");
        assert_eq!(on_calls, off_calls, "{name}: dispatch order");
        assert_eq!(off_stats[14], 0, "{name}: nothing inline when off");
        assert!(
            on_stats[11] <= off_stats[11],
            "{name}: inline runs {} > exit runs {}",
            on_stats[11],
            off_stats[11]
        );
    }
    // The Continue scenarios really took the inline path.
    let (_, _, stats) = run_inline_scenario(
        true,
        &arm_two_imports(0, Some(0), 0),
        BASE,
        &externs,
        &[],
    );
    assert_eq!(stats[14], 2, "two inline imports");
}

#[test]
fn inline_imports_collapse_backend_runs() {
    // 100k Continue imports in one quantum: inline, the backend
    // runs a handful of times; off, it exits per import.
    let loop_code = |count: u32| {
        let mut code = vec![0u8; 0x400];
        arm(&mut code, 0x00, 0xE92D_4000); // push {lr}
        arm(&mut code, 0x04, 0xE59F_1010); // ldr r1, [pc, #16] -> 0x1C
        arm(&mut code, 0x08, 0xE3A0_0000); // mov r0, #0
        arm(&mut code, 0x0C, bl(BASE + 0x0C, STUB)); // import 0
        arm(&mut code, 0x10, 0xE251_1001); // subs r1, r1, #1
        arm(&mut code, 0x14, 0x1AFF_FFFC); // bne 0x0C
        arm(&mut code, 0x18, 0xE8BD_8000); // pop {pc}
        arm(&mut code, 0x1C, count);
        code
    };
    let (report, calls, stats) =
        run_inline_scenario(true, &loop_code(100_000), BASE, &inline_externs(), &[]);
    assert_eq!(report, RunReport::Finished(100_000));
    assert_eq!(calls.len(), 100_000, "every import dispatched");
    assert_eq!(stats[14], 100_000, "every import inline");
    assert!(
        stats[11] <= 8,
        "backend runs collapsed: {} runs for 100k imports",
        stats[11]
    );
    let (report, calls, stats) =
        run_inline_scenario(false, &loop_code(10_000), BASE, &inline_externs(), &[]);
    assert_eq!(report, RunReport::Finished(10_000));
    assert_eq!(calls.len(), 10_000);
    assert_eq!(stats[14], 0, "nothing inline when off");
    assert!(
        stats[11] >= 10_000,
        "exit dispatch runs per import: {}",
        stats[11]
    );
}

#[test]
fn inline_imports_still_preempt_at_the_quantum() {
    // A guest looping on a Continue import forever: inline
    // dispatch must not defeat the quantum.
    let mut code = vec![0u8; 0x200];
    arm(&mut code, 0x00, bl(BASE, STUB));
    arm(&mut code, 0x04, 0xEAFF_FFFE); // b BASE
    let host = Arc::new(Mutex::new(InlineMock::default()));
    let engine = DynarmicEngine::new(
        &code,
        BASE,
        0x4_0000,
        &inline_externs(),
        &[],
        &[],
        false,
        host.clone(),
        1_000,
        DEFAULT_CODE_CACHE,
        16,
    )
    .expect("engine");
    let mut main = engine
        .spawn_main(BASE, STACK_TOP, 0x40, 0xA0)
        .expect("main");
    assert!(
        matches!(main.resume(), ThreadStep::Suspended(_)),
        "quantum suspends the inline loop"
    );
    let calls = host.lock().unwrap().calls.len();
    assert!(calls > 0 && calls < 10_000, "bounded dispatches: {calls}");
    assert_eq!(
        engine.guest_stats()[14] as usize,
        calls,
        "the bounded dispatches were inline"
    );
}

#[test]
fn inline_redirects_collapse_backend_runs() {
    // 1000 redirect calls in one quantum: inline, the whole loop
    // is one backend run; an exit per redirect would be 1001 (one
    // run to each redirect, plus the run that returns).
    let mut code = vec![0u8; 0x400];
    arm(&mut code, 0x00, 0xE92D_4000); // push {lr}
    arm(&mut code, 0x04, 0xE59F_1010); // ldr r1, [pc, #16] -> 0x1C
    arm(&mut code, 0x08, 0xE3A0_0000); // mov r0, #0
    arm(&mut code, 0x0C, bl(BASE + 0x0C, STUB)); // redirect stub
    arm(&mut code, 0x10, 0xE251_1001); // subs r1, r1, #1
    arm(&mut code, 0x14, 0x1AFF_FFFC); // bne 0x0C
    arm(&mut code, 0x18, 0xE8BD_8000); // pop {pc}
    arm(&mut code, 0x1C, 1000);
    arm(&mut code, 0x100, 0xE280_0001); // target: add r0, r0, #1
    arm(&mut code, 0x104, 0xE12F_FF1E); // bx lr
    let (report, calls, stats) =
        run_inline_scenario(true, &code, BASE, &[], &[(STUB, GUEST_FN, false)]);
    assert_eq!(report, RunReport::Finished(1000));
    assert!(calls.is_empty(), "no import dispatched");
    assert_eq!(stats[11], 1, "1000 redirects in one backend run");
}

#[test]
fn inline_redirect_halts_after_guest_code_write() {
    // The guest patches the already-executed target, then calls it
    // through a redirect stub: the jump must halt so the stale
    // block is invalidated before the target runs again, exactly
    // as an exit-per-redirect would. Two backend runs prove the
    // halt; the result proves the patched word ran.
    let code = patching_code(bl(BASE + 0x14, STUB), false);
    let (report, calls, stats) =
        run_inline_scenario(true, &code, BASE, &[], &[(STUB, GUEST_FN, false)]);
    assert_eq!(report, RunReport::Finished(2), "patched code executes");
    assert!(calls.is_empty(), "no import dispatched");
    assert_eq!(stats[11], 2, "redirect halted for invalidation");
}

#[test]
fn inline_self_redirect_still_preempts_at_the_quantum() {
    // A stub redirecting to itself forever: the inline jump must
    // not defeat the quantum, and the whole bounded spin is one
    // backend run.
    let mut code = vec![0u8; 0x200];
    arm(&mut code, 0x00, bl(BASE, STUB));
    let host = Arc::new(Mutex::new(InlineMock::default()));
    let engine = DynarmicEngine::new(
        &code,
        BASE,
        0x4_0000,
        &[],
        &[(STUB, STUB, false)],
        &[],
        false,
        host,
        1_000,
        DEFAULT_CODE_CACHE,
        16,
    )
    .expect("engine");
    let mut main = engine
        .spawn_main(BASE, STACK_TOP, 0x40, 0xA0)
        .expect("main");
    assert!(
        matches!(main.resume(), ThreadStep::Suspended(_)),
        "quantum suspends the self-redirect"
    );
    assert_eq!(engine.guest_stats()[11], 1, "one backend run");
}

#[test]
fn inline_handler_leaves_genuine_svc_an_error() {
    // A genuine guest SVC, even with a trap marker immediate, is
    // not dispatched by the inline handler.
    let mut code = vec![0u8; 0x400];
    thumb16(&mut code, 0x00, 0xDFA5); // svc #0xA5
    thumb16(&mut code, 0x02, 0x4770); // bx lr
    arm(&mut code, 0x40, 0xEF5A_DFA5); // svc #0x5ADFA5
    arm(&mut code, 0x44, 0xE12F_FF1E); // bx lr
    for entry in [BASE | 1, BASE + 0x40] {
        for inline in [true, false] {
            let (report, calls, _) =
                run_inline_scenario(inline, &code, entry, &inline_externs(), &[]);
            assert!(
                matches!(report, RunReport::Error(_)),
                "genuine SVC at {entry:#x} inline={inline}: {report:?}"
            );
            assert!(calls.is_empty(), "nothing dispatched");
        }
    }
}

/// The stamp map lent without guest memory: a worker thread
/// answers dirty questions and advances the epoch over the same
/// tracker host writes stamp, holding no guest-memory lock.
#[test]
fn stamp_map_is_lent_without_guest_memory() {
    let host = Arc::new(Mutex::new(Mock::default()));
    let engine =
        DynarmicEngine::with_defaults(&[0u8; 16], BASE, 0x4_0000, &[], &[], host).expect("engine");
    let stamps = engine.stamp_handle();
    assert_eq!(stamps.base(), BASE, "map paired with the region base");
    let map = stamps.map();
    let (stamp, wrapped) = map.bump_epoch().expect("epoch");
    assert!(!wrapped);
    assert_eq!(map.dirty_since(0x8000, 0x1000, stamp), Some(false));
    // A host write over a page no establishment armed stamps
    // nothing and registers no landing: no snapshot covers
    // those bytes, so no proof can call them clean over it.
    // The armed-page form stamps under one landing, pinned in
    // the tracker's own tests.
    let before = map.stamp_activity();
    engine.write_guest(BASE + 0x8000, &[1, 2, 3, 4]);
    assert_eq!(map.dirty_since(0x8000, 0x1000, stamp), Some(false));
    let after = map.stamp_activity();
    assert!(after.quiescent());
    assert_eq!(after.completed, before.completed);
    // From another thread, as a proving worker would: arm the
    // next epoch and the page reads clean against it.
    let worker = std::thread::spawn(move || {
        let map = stamps.map();
        let (next, wrapped) = map.bump_epoch().expect("epoch");
        assert!(!wrapped);
        assert_eq!(map.epoch(), Some(next));
        map.dirty_since(0x8000, 0x1000, next)
    });
    assert_eq!(worker.join().expect("worker"), Some(false));
}
/// Guest memory is shared without a resume-long lock: while one
/// guest thread spins inside a single resume (a quantum too large
/// to preempt it), the host reads its counter live and stops it by
/// writing the flag it polls. With the old resume-long memory lock
/// every read during the resume came back `None` and the write
/// waited for the guest to finish on its own.
#[test]
fn host_reads_and_writes_guest_memory_during_a_resume() {
    const COUNTER: u32 = BASE + 0x8000;
    const FLAG: u32 = BASE + 0x8004;
    const LIMIT: u32 = 300_000_000;
    let mut code = vec![0u8; 0x40];
    let mut put = |off: usize, word: u32| {
        code[off..off + 4].copy_from_slice(&word.to_le_bytes());
    };
    put(0x00, 0xE308_1000); // movw r1, #0x8000
    put(0x04, 0xE340_1001); // movt r1, #1        ; r1 = COUNTER
    put(0x08, 0xE30A_3300); // movw r3, #0xA300
    put(0x0C, 0xE341_31E1); // movt r3, #0x11E1   ; r3 = LIMIT
    put(0x10, 0xE591_2004); // loop: ldr r2, [r1, #4]  ; flag
    put(0x14, 0xE352_0000); // cmp r2, #0
    put(0x18, 0x1A00_0004); // bne done
    put(0x1C, 0xE591_2000); // ldr r2, [r1]
    put(0x20, 0xE282_2001); // add r2, r2, #1
    put(0x24, 0xE581_2000); // str r2, [r1]
    put(0x28, 0xE152_0003); // cmp r2, r3
    put(0x2C, 0x1AFF_FFF7); // bne loop
    put(0x30, 0xE3A0_0007); // done: mov r0, #7
    put(0x34, 0xE12F_FF1E); // bx lr

    let host = Arc::new(Mutex::new(Mock::default()));
    let engine = DynarmicEngine::new(
        &code,
        BASE,
        0x4_0000,
        &[],
        &[],
        &[],
        false,
        host,
        1 << 62,
        DEFAULT_CODE_CACHE,
        256,
    )
    .expect("engine");
    let mut guest = engine
        .spawn_main(BASE, BASE + 0x3_0000, 0x40, 0xA0)
        .expect("main");
    let (done_tx, done_rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _ = done_tx.send(guest.resume());
    });
    // Poll the counter until it is seen moving while the resume is
    // still in flight.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
    let mut first_seen = None;
    let mut live = false;
    while std::time::Instant::now() < deadline {
        if done_rx.try_recv().is_ok() {
            break;
        }
        if let Some(value) = engine.try_read_word(COUNTER).filter(|&v| v > 0) {
            match first_seen {
                None => first_seen = Some(value),
                Some(first) if value > first => {
                    live = true;
                    break;
                }
                Some(_) => {}
            }
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    assert!(
        live,
        "counter never read live during the resume (first seen {first_seen:?})"
    );
    engine.write_guest(FLAG, &1u32.to_le_bytes());
    let step = done_rx
        .recv_timeout(std::time::Duration::from_secs(20))
        .expect("guest stops on the host-written flag");
    assert!(
        matches!(step, ThreadStep::Finished(FiberEnd::Returned(7))),
        "guest did not return 7"
    );
    let counter = engine.try_read_word(COUNTER).expect("counter in region");
    assert!(
        counter > 0 && counter < LIMIT,
        "host write stopped the guest early at {counter}"
    );
}

/// Two guest threads resumed at once on two host threads share one
/// guest memory: LDREX/STREX increments of one word lose none.
/// The scheduler still runs its baton; this is the substrate it
/// would stand on, exercised directly.
#[test]
fn concurrent_guest_threads_share_memory_exactly() {
    const COUNTER: u32 = BASE + 0x8000;
    const EACH: u32 = 50_000;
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

    let host = Arc::new(Mutex::new(Mock::default()));
    let mut engine = DynarmicEngine::new(
        &code,
        BASE,
        0x4_0000,
        &[],
        &[],
        &[],
        false,
        host,
        1 << 62,
        DEFAULT_CODE_CACHE,
        256,
    )
    .expect("engine");
    let mut guests = Vec::new();
    for i in 0..2 {
        let guest = engine
            .spawn(&Reentry {
                entry: BASE,
                arg_len: EACH,
                arg_ptr: 0,
                r2: 0,
                r3: 0,
                stack_top: BASE + 0x3_0000 + i * 0x8000,
                thid: 0x40 + i as i32,
                priority: 0xA0,
            })
            .expect("guest thread");
        guests.push(guest);
    }
    let steps: Vec<ThreadStep> = std::thread::scope(|scope| {
        let handles: Vec<_> = guests
            .iter_mut()
            .map(|guest| scope.spawn(move || guest.resume()))
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("guest host thread"))
            .collect()
    });
    for step in &steps {
        assert!(
            matches!(step, ThreadStep::Finished(FiberEnd::Returned(7))),
            "guest did not return 7"
        );
    }
    assert_eq!(
        engine.try_read_word(COUNTER),
        Some(2 * EACH),
        "no exclusive increment lost"
    );
}

/// Ranges the resolver-memory test asks every view about: clean,
/// guest-stored, worker-written, authored, CAS/stored, stack, and
/// the one-page overhang neighbours of each.
const RESOLVER_RANGES: &[(usize, usize)] = &[
    (0x7000, 0x1000),
    (0x8000, 0x1000),
    (0x9000, 0x1000),
    (0xa000, 0x1000),
    (0xb000, 0x1000),
    (0xc000, 0x1000),
    (0xd000, 0x1000),
    (0xe000, 0x1000),
    (0xf000, 0x1000),
    (0x8000, 0),
    (0x8ffc, 8),
    (0x0000, 0x1000),
];

#[derive(Default)]
struct ResolverMock {
    stamp: u8,
    answers: Vec<Option<bool>>,
}

impl ImportDispatch for ResolverMock {
    fn dispatch(
        &mut self,
        _index: u32,
        regs: &mut [u32; 16],
        _vfp: &mut [u32; 16],
        mem: &mut dyn RuntimeMemory,
        _base: u32,
    ) -> SvcOutcome {
        // The dispatch memory's answers, recorded inside the
        // guest's host call, for the lent view to match exactly.
        self.answers = RESOLVER_RANGES
            .iter()
            .map(|&(off, len)| mem.dirty_since(off, len, self.stamp))
            .collect();
        regs[0] = 0;
        SvcOutcome::Continue
    }
}

/// The lendable resolver view: moved to a worker thread, it reads
/// and borrows host-written bytes, arms pages so the guest's own
/// store stamps, writes with the dispatch memory's stamp
/// discipline (the guest then reads the worker's word), and
/// answers dirty questions exactly as the dispatch memory does,
/// one-page overhang included.
#[test]
fn resolver_memory_lends_to_a_worker_thread() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<vitars_dynarmic::engine::ResolverMemory>();

    let mut code = vec![0u8; 0x200];
    let mut put = |off: usize, word: u32| {
        code[off..off + 4].copy_from_slice(&word.to_le_bytes());
    };
    put(0x00, 0xE92D_4000); // push {lr}
    put(0x04, 0xE59F_1018); // ldr r1, [pc, #0x18] -> BASE+0x8000
    put(0x08, 0xE3A0_205A); // mov r2, #0x5a
    put(0x0C, 0xE581_2000); // str r2, [r1]
    put(0x10, bl(BASE + 0x10, STUB)); // import 0: record dispatch answers
    put(0x14, 0xE59F_100C); // ldr r1, [pc, #0xc] -> BASE+0xa000
    put(0x18, 0xE591_0000); // ldr r0, [r1] (the worker's word)
    put(0x1C, 0xE280_0007); // add r0, r0, #7
    put(0x20, 0xE8BD_8000); // pop {pc}
    put(0x24, BASE + 0x8000);
    put(0x28, BASE + 0xa000);
    let host = Arc::new(Mutex::new(ResolverMock::default()));
    let engine = DynarmicEngine::with_defaults(
        &code,
        BASE,
        0x4_0000,
        &[(STUB, 0)],
        &[],
        host.clone(),
    )
    .expect("engine");
    // Host-path bytes for the worker to read and borrow.
    engine.write_guest(BASE + 0x9000, &[9, 8, 7, 6]);

    let view = engine.resolver_memory();
    assert_eq!(view.base(), BASE, "view paired with the region base");
    let (view, stamp) = std::thread::spawn(move || {
        let mut view = view;
        assert_eq!(view.len(), 0x4_0000);
        assert!(view.direct(), "in-process bytes lend in place");
        assert!(!view.is_empty());
        let mut buf = [0u8; 4];
        view.read(0x9000, &mut buf);
        assert_eq!(buf, [9, 8, 7, 6], "host-written bytes read back");
        assert_eq!(view.borrow(0x9000, 4), Some(&[9, 8, 7, 6][..]));
        assert_eq!(view.read_u32(0x9000), 0x0607_0809);
        assert_eq!(view.read_u16(0x9000), 0x0809);
        assert_eq!(view.borrow(0x4_0000, 1), None, "past the region");
        assert_eq!(view.borrow(0x3_ffff, 2), None, "straddling the end");

        // An authored picture: pre-stamp, then the unstamped
        // write, exactly as the dispatch memory authors.
        view.protect_range(0xd000, 0x1000);
        view.stamp_authored_range(0xd000, 4);
        view.write_authored(0xd000, &[0xaa; 4]);

        let (stamp, wrapped) = view.bump_dirty_epoch().expect("stamps provided");
        assert!(!wrapped);
        assert_eq!(view.dirty_epoch(), Some(stamp));
        assert_eq!(
            view.dirty_since(0xd000, 0x1000, stamp),
            Some(false),
            "the authored write stamps nothing at the recorded epoch"
        );
        assert_eq!(
            view.dirty_since(0xd000, 0x1000, stamp - 1),
            Some(true),
            "the authored pre-stamp dirties older proofs"
        );

        // Arm the pages the guest and the worker write next.
        view.protect_range(0x8000, 0x1000);
        view.protect_range(0xa000, 0x1000);
        view.protect_range(0xe000, 0x1000);
        assert_eq!(view.dirty_since(0x8000, 0x1000, stamp), Some(false));

        // Worker writes stamp armed pages, as dispatch writes do.
        view.write_u32(0xa000, 42);
        assert_eq!(view.dirty_since(0xa000, 0x1000, stamp), Some(true));
        assert_eq!(view.cas_u32(0xe000, 999, 1), 0, "mismatch stores nothing");
        assert_eq!(
            view.dirty_since(0xe000, 0x1000, stamp),
            Some(true),
            "a CAS stamps before the swap whether or not it stores"
        );
        assert_eq!(view.cas_u32(0xe000, 0, 0x1234), 0);
        assert_eq!(view.load_u32_seqcst(0xe000), 0x1234);
        view.store_u32_seqcst(0xe004, 0x5678);
        assert_eq!(view.read_u32(0xe004), 0x5678);

        view.note_stack_range(0xf000, 0x1000);
        assert_eq!(view.dirty_since(0xf000, 0x1000, stamp), Some(true));

        // The stamp map is present and answers as the view does.
        let map = view.stamp_map().expect("stamp map lent with the view");
        for &(off, len) in RESOLVER_RANGES {
            assert_eq!(
                map.dirty_since(off, len, stamp),
                view.dirty_since(off, len, stamp),
                "stamp map and view agree at {off:#x}+{len:#x}"
            );
        }
        assert!(view.stamp_activity_range(0x8000, 0x1000).quiescent());
        (view, stamp)
    })
    .join()
    .expect("worker thread");

    // The worker's bytes are the guest's bytes.
    assert_eq!(engine.read_guest(BASE + 0xa000, 4), 42u32.to_le_bytes());
    assert_eq!(engine.read_guest(BASE + 0xd000, 4), [0xaa; 4]);

    host.lock().unwrap().stamp = stamp;
    let main = engine
        .spawn_main(BASE, BASE + 0x3_0000, 0x40, 0xA0)
        .expect("main");
    let mut scheduler = Scheduler::new(engine, host.clone(), main);
    assert_eq!(
        scheduler.run_frames(u64::MAX, 10_000),
        RunReport::Finished(49),
        "guest stored, then read the worker's 42 and added 7"
    );

    // Dirty answers match the dispatch memory's, range for range,
    // and name the mechanism each one rests on.
    let dispatch = host.lock().unwrap().answers.clone();
    let lent: Vec<Option<bool>> = RESOLVER_RANGES
        .iter()
        .map(|&(off, len)| view.dirty_since(off, len, stamp))
        .collect();
    assert_eq!(lent, dispatch, "lent view matches dispatch memory");
    assert_eq!(
        lent,
        vec![
            Some(false), // 0x7000 untouched, page below clean
            Some(true),  // 0x8000 guest store through the armed page
            Some(true),  // 0x9000 one-page overhang from 0x8000 alone
            Some(true),  // 0xa000 worker write
            Some(true),  // 0xb000 one-page overhang from 0xa000 alone
            Some(false), // 0xc000 untouched, page below clean
            Some(false), // 0xd000 authored picture
            Some(true),  // 0xe000 CAS and SeqCst store
            Some(true),  // 0xf000 registered stack
            Some(false), // empty range
            Some(true),  // straddling the guest-stored page
            Some(true),  // code page: the literal load stamps it
        ]
    );
    // The guest's stored word, read and borrowed through the view.
    assert_eq!(view.read_u32(0x8000), 0x5a);
    assert_eq!(view.borrow(0x8000, 4), Some(&0x5au32.to_le_bytes()[..]));
    // Runs: the guest-stored page and its overhang neighbour.
    let mut runs = Vec::new();
    assert_eq!(
        view.dirty_runs_since(0x7000, 0x3000, stamp, &mut runs),
        Some(())
    );
    assert_eq!(runs, vec![(0x1000, 0x3000)]);

    // Epoch renumbering from another thread preserves the answers.
    let view = std::thread::spawn(move || {
        assert_eq!(view.rebase_dirty_epoch(stamp), Some(1));
        assert_eq!(view.dirty_epoch(), Some(1));
        assert_eq!(view.dirty_since(0x8000, 0x1000, 1), Some(true));
        assert_eq!(view.dirty_since(0xc000, 0x1000, 1), Some(false));
        view
    })
    .join()
    .expect("rebase thread");
    drop(view);
}
