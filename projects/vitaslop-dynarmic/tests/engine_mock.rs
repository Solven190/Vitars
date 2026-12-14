//! Scheduler contract through a mock service host: import dispatch,
//! Block/Flip/Quantum stops, and a CallGuest round trip.
#![cfg(feature = "dynarmic-runtime")]

use std::sync::{Arc, Mutex};

use vitaslop_dynarmic::backend::DEFAULT_CODE_CACHE;
use vitaslop_dynarmic::engine::DynarmicEngine;
use vitaslop_runtime::host_calls::GuestMemory as RuntimeMemory;
use vitaslop_runtime::sched::{
    FiberEnd, GuestEngine, GuestThread, RunReport, Scheduler, ThreadStep,
};
use vitaslop_runtime::{GuestCall, ImportDispatch, Reentry, SvcOutcome};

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
fn redirect_veneer_patched_and_conflicts_rejected() {
    let mut code = vec![0u8; 0x400];
    arm(&mut code, 0x00, 0xE92D_4000); // push {lr}
    arm(&mut code, 0x04, bl(BASE + 4, STUB)); // bl redirect stub
    arm(&mut code, 0x08, 0xE3A0_0007); // mov r0, #7
    arm(&mut code, 0x0C, 0xE8BD_8000); // pop {pc}
    thumb16(&mut code, 0x100, 0x2005); // thumb target: movs r0, #5
    thumb16(&mut code, 0x102, 0x4770); // bx lr
    let target = BASE + 0x100;

    let host = Arc::new(Mutex::new(SeqMock::default()));
    // Identical duplicates deduplicate, for redirects and externs.
    let engine = DynarmicEngine::with_defaults(
        &code,
        BASE,
        0x4_0000,
        &[(STUB + 0x40, 0), (STUB + 0x40, 0)],
        &[(STUB, target, true), (STUB, target, true)],
        host.clone(),
    )
    .expect("identical duplicates accepted");
    // The veneer lives in guest memory: ldr pc, [pc, #-4]; literal.
    let veneer = engine.read_guest(STUB, 8);
    assert_eq!(
        veneer,
        [0xE51F_F004u32.to_le_bytes(), (target | 1).to_le_bytes()].concat(),
        "8-byte ldr pc veneer patched into engine memory"
    );
    assert_eq!(engine.try_read_word(STUB + 4), Some(target | 1));
    let main = engine
        .spawn_main(BASE, STACK_TOP, 0x40, 0xA0)
        .expect("main");
    let mut scheduler = Scheduler::new(engine, host.clone(), main);
    assert_eq!(
        scheduler.run_frames(u64::MAX, 10_000),
        RunReport::Finished(7),
        "redirect veneer reaches the Thumb target and returns"
    );

    // Conflicts are rejected at construction.
    let reject = |externs: &[(u32, u32)], redirects: &[(u32, u32, bool)]| {
        DynarmicEngine::with_defaults(&code, BASE, 0x4_0000, externs, redirects, host.clone())
            .is_none()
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
        reject(&[], &[(STUB, target, true), (STUB + 4, target, true)]),
        "redirect on another's literal"
    );
    assert!(
        reject(&[(STUB + 4, 0)], &[(STUB, target, true)]),
        "extern on the literal"
    );
    assert!(
        reject(&[(STUB, 0)], &[(STUB, target, true)]),
        "extern on the stub"
    );
    assert!(reject(&[(STUB, 0), (STUB, 1)], &[]), "extern conflict");
    assert!(
        reject(&[], &[(BASE + 0x3_FFFC, target, true)]),
        "veneer past memory end"
    );
    assert!(
        reject(&[], &[(BASE - 4, target, true)]),
        "veneer below base"
    );
    assert!(reject(&[], &[(STUB + 2, target, true)]), "unaligned stub");
    // stub+8 is free again: the veneer is only 8 bytes.
    assert!(
        DynarmicEngine::with_defaults(
            &code,
            BASE,
            0x4_0000,
            &[(STUB + 8, 0)],
            &[(STUB, target, true)],
            host.clone(),
        )
        .is_some(),
        "extern at stub+8 does not conflict"
    );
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
