//! Preemptive scheduler substrate test.
//!
//! Drives [`vitaslop_native::ThreadedScheduler`] with a hand-built ARM guest (three
//! functions: `main`, worker `A`, worker `B`) and a mock host that speaks the
//! preemptive `ImportDispatch` protocol (spawn / block / wake / thread-exit /
//! process-halt). It proves the whole substrate end to end WITHOUT the Vita NID
//! stack: two workers really run as their own guest threads over one shared memory
//! while `main` is parked, a thread blocks on an empty semaphore and is woken by
//! another thread's signal, `main` blocks joining a worker and resumes when it
//! ends, and the observable interleaving is exactly the deterministic order the
//! cooperative round-robin dictates.
//!
//! The guest calls stubs with `bl <stub>`: Dynarmic traps every `bl` to a
//! stub address in the import map as a host call. Each function saves `lr`
//! on its stack first, as real code does, and returns with `pop {pc}`.

use std::collections::HashSet;

use vitaslop_native::{RunReport, ThreadSpawn, ThreadedScheduler};
use vitaslop_runtime::{GuestCall, GuestMemory, ImportDispatch, SvcOutcome, VFP_ARG_COUNT};
use vitaslop_transpiler::Extern;
use vitaslop_transpiler::abi::REG_COUNT;

const BASE: u32 = 0x1_0000;
const MEM_BYTES: u32 = 0x10_0000;

// Guest thread entry addresses (ARM, so bit 0 is clear).
const MAIN: u32 = 0x1_0000;
const WORKER_A: u32 = 0x1_0100;
const WORKER_B: u32 = 0x1_0200;

// Guest thread ids the mock assigns. The scheduler gives the main thread id 0.
const TH_A: i32 = 1;
const TH_B: i32 = 2;

// Dense import indices (the `bl` stub each function calls maps to one of these).
mod imp {
    pub const SPAWN_A: u32 = 0;
    pub const SPAWN_B: u32 = 1;
    pub const JOIN_A: u32 = 2;
    pub const JOIN_B: u32 = 3;
    pub const WRITE_M: u32 = 4;
    pub const EXIT: u32 = 5;
    pub const WAIT_SEMA: u32 = 6;
    pub const WRITE_A: u32 = 7;
    pub const WRITE_B: u32 = 8;
    pub const SIGNAL_SEMA: u32 = 9;
}

/// The stub address each import index lives at (any address in the map works; the
/// `bl` traps on fetch at the stub as a host call). Kept apart from the code
/// image so it is obviously never decoded as guest code.
const STUB_BASE: u32 = 0x2_0000;
fn stub(index: u32) -> u32 {
    STUB_BASE + index * 4
}

/// `bl <target>` (ARM): the architectural target is
/// `addr + 8 + (imm24 << 2)`, so the raw `imm24` encodes
/// `(target - addr - 8) >> 2`.
fn bl(addr: u32, target: u32) -> u32 {
    let imm24 = ((target.wrapping_sub(addr).wrapping_sub(8)) >> 2) & 0x00FF_FFFF;
    0xEB00_0000 | imm24
}

/// `bx lr` (ARM).
const BX_LR: u32 = 0xE12F_FF1E;

/// Build the guest image: `main` at 0, `A` at 0x100, `B` at 0x200 (offsets from
/// BASE), each a run of import calls ending in `bx lr`.
fn build_guest() -> Vec<u8> {
    // Cover up to B's last instruction.
    let mut code = vec![0u8; 0x220];
    let put = |code: &mut Vec<u8>, off: u32, word: u32| {
        code[off as usize..off as usize + 4].copy_from_slice(&word.to_le_bytes());
    };
    let at = |guest: u32| guest; // offsets equal guest addr - BASE below

    // main: spawn A, spawn B, join A, join B, write 'M', exit process.
    // Each thread saves `lr` around its import calls, as real code does:
    // a `bl` overwrites it, so a bare `bx lr` at the end would loop.
    const PUSH_LR: u32 = 0xE92D_4000;
    const POP_PC: u32 = 0xE8BD_8000;
    let m = at(MAIN - BASE);
    put(&mut code, m, PUSH_LR);
    put(&mut code, m + 4, bl(MAIN + 4, stub(imp::SPAWN_A)));
    put(&mut code, m + 8, bl(MAIN + 8, stub(imp::SPAWN_B)));
    put(&mut code, m + 12, bl(MAIN + 12, stub(imp::JOIN_A)));
    put(&mut code, m + 16, bl(MAIN + 16, stub(imp::JOIN_B)));
    put(&mut code, m + 20, bl(MAIN + 20, stub(imp::WRITE_M)));
    put(&mut code, m + 24, bl(MAIN + 24, stub(imp::EXIT)));
    put(&mut code, m + 28, POP_PC);

    // A (the waiter): wait on the semaphore, then write 'A'.
    let a = at(WORKER_A - BASE);
    put(&mut code, a, PUSH_LR);
    put(&mut code, a + 4, bl(WORKER_A + 4, stub(imp::WAIT_SEMA)));
    put(&mut code, a + 8, bl(WORKER_A + 8, stub(imp::WRITE_A)));
    put(&mut code, a + 12, POP_PC);

    // B (the signaller): write 'B', then signal the semaphore (waking A).
    let b = at(WORKER_B - BASE);
    put(&mut code, b, PUSH_LR);
    put(&mut code, b + 4, bl(WORKER_B + 4, stub(imp::WRITE_B)));
    put(&mut code, b + 8, bl(WORKER_B + 8, stub(imp::SIGNAL_SEMA)));
    put(&mut code, b + 12, POP_PC);

    code
}

/// The externs table: every stub address -> its dense import index.
fn build_externs() -> Vec<Extern> {
    (0..10)
        .map(|i| Extern {
            addr: stub(i),
            import: i,
        })
        .collect()
}

/// The mock host: a tiny kernel that speaks the preemptive `ImportDispatch`
/// protocol. It tracks a semaphore, a shared output log, and the wait/wake
/// bookkeeping the scheduler drains.
#[derive(Default)]
struct MockKernel {
    log: Vec<u8>,
    current: i32,
    sema_count: i32,
    sema_waiters: Vec<i32>,
    /// (waiter thid, target thid) for threads parked in a join.
    join_waiters: Vec<(i32, i32)>,
    finished: HashSet<i32>,
    pending_spawns: Vec<ThreadSpawn>,
    pending_wakes: Vec<i32>,
}

impl MockKernel {
    /// A distinct stack top per worker; each guest function pushes `lr`.
    fn stack_for(thid: i32) -> u32 {
        BASE + MEM_BYTES - (thid as u32) * 0x1000
    }

    fn spawn(&mut self, entry: u32, thid: i32) {
        self.pending_spawns.push(ThreadSpawn {
            entry,
            arg_len: 0,
            arg_ptr: 0,
            r2: 0,
            r3: 0,
            stack_top: Self::stack_for(thid),
            thid,
            priority: vitaslop_runtime::host_calls::DEFAULT_THREAD_PRIORITY,
        });
    }

    /// Join `target`: continue if it already finished, else park the current
    /// thread until it does.
    fn join(&mut self, target: i32) -> SvcOutcome {
        if self.finished.contains(&target) {
            SvcOutcome::Continue
        } else {
            self.join_waiters.push((self.current, target));
            SvcOutcome::Block
        }
    }
}

impl ImportDispatch for MockKernel {
    fn dispatch(
        &mut self,
        index: u32,
        _regs: &mut [u32; REG_COUNT],
        _vfp: &mut [u32; VFP_ARG_COUNT],
        _mem: &mut dyn GuestMemory,
        _base: u32,
    ) -> SvcOutcome {
        match index {
            imp::SPAWN_A => {
                self.spawn(WORKER_A, TH_A);
                SvcOutcome::Continue
            }
            imp::SPAWN_B => {
                self.spawn(WORKER_B, TH_B);
                SvcOutcome::Continue
            }
            imp::JOIN_A => self.join(TH_A),
            imp::JOIN_B => self.join(TH_B),
            imp::WRITE_M => {
                self.log.push(b'M');
                SvcOutcome::Continue
            }
            imp::EXIT => SvcOutcome::Halt,
            imp::WAIT_SEMA => {
                if self.sema_count > 0 {
                    self.sema_count -= 1;
                    SvcOutcome::Continue
                } else {
                    self.sema_waiters.push(self.current);
                    SvcOutcome::Block
                }
            }
            imp::WRITE_A => {
                self.log.push(b'A');
                SvcOutcome::Continue
            }
            imp::WRITE_B => {
                self.log.push(b'B');
                SvcOutcome::Continue
            }
            imp::SIGNAL_SEMA => {
                self.sema_count += 1;
                // Release one waiter if any is parked (it consumes the token).
                if let Some(w) = self.sema_waiters.pop() {
                    self.sema_count -= 1;
                    self.pending_wakes.push(w);
                }
                SvcOutcome::Continue
            }
            other => panic!("unexpected import index {other}"),
        }
    }

    fn set_current_thread(&mut self, thid: i32) {
        self.current = thid;
    }

    fn take_spawns(&mut self) -> Vec<ThreadSpawn> {
        std::mem::take(&mut self.pending_spawns)
    }

    fn take_wakes(&mut self) -> Vec<i32> {
        std::mem::take(&mut self.pending_wakes)
    }

    fn set_thread_exit(&mut self, thid: i32, _code: u32) {
        self.finished.insert(thid);
        // Wake anyone joined on this thread.
        let (wake, keep): (Vec<_>, Vec<_>) = self
            .join_waiters
            .drain(..)
            .partition(|(_, target)| *target == thid);
        self.join_waiters = keep;
        for (waiter, _) in wake {
            self.pending_wakes.push(waiter);
        }
    }
}

#[test]
fn preemptive_block_wake_spawn_ordering() {
    let code = build_guest();
    let externs = build_externs();
    let mut sched = ThreadedScheduler::new(
        &code,
        BASE,
        false, // ARM
        &[MAIN, WORKER_A, WORKER_B],
        &externs,
        MEM_BYTES,
        MockKernel::default(),
    )
    .expect("build scheduler");

    let report = sched.run();
    assert_eq!(
        report,
        RunReport::Finished(0),
        "process should halt cleanly"
    );

    // The only interleaving the cooperative round-robin allows:
    //  - main spawns A and B, then blocks joining A;
    //  - A runs, blocks on the empty semaphore;
    //  - B runs to completion, writing 'B' and signalling (waking A);
    //  - A resumes, writes 'A', ends (waking main's join);
    //  - main resumes, join B is already done, writes 'M', exits.
    // So the shared log is exactly "BAM": B before A (A was blocked on the sema B
    // signalled) and M last (main was blocked joining until both workers ended).
    let log = String::from_utf8(sched.host().log.clone()).unwrap();
    assert_eq!(
        log, "BAM",
        "observed interleaving proves real blocking and wakeups"
    );
}

/// A mock host whose one thread owes one EXIT handler when it returns from its entry, and
/// whose only import exits the process.
#[derive(Default)]
struct ExitHandlerKernel {
    handed_out: bool,
    handler_ran: bool,
}

const HANDLER: u32 = 0x1_0100;

impl ImportDispatch for ExitHandlerKernel {
    fn dispatch(
        &mut self,
        index: u32,
        _regs: &mut [u32; REG_COUNT],
        _vfp: &mut [u32; VFP_ARG_COUNT],
        _mem: &mut dyn GuestMemory,
        _base: u32,
    ) -> SvcOutcome {
        match index {
            imp::EXIT => {
                self.handler_ran = true;
                SvcOutcome::Halt
            }
            other => panic!("unexpected import index {other}"),
        }
    }

    fn thread_return_calls(&mut self, _thid: i32, code: u32) -> Vec<GuestCall> {
        if std::mem::replace(&mut self.handed_out, true) {
            return Vec::new();
        }
        vec![GuestCall {
            entry: HANDLER,
            args: vec![vitaslop_runtime::host_calls::THREAD_EVENT_EXIT, 0, code, 0],
        }]
    }
}

/// An EXIT handler that exits the process ends it with the code IT exits with, not the code
/// the thread's entry returned: the entry returns 5, its handler exits the process with 0.
#[test]
fn exit_handler_process_exit_reports_its_own_code() {
    const MOV_R0_5: u32 = 0xE3A0_0005;
    const MOV_R0_0: u32 = 0xE3A0_0000;
    let mut code = vec![0u8; 0x110];
    let mut put = |off: u32, word: u32| {
        code[off as usize..off as usize + 4].copy_from_slice(&word.to_le_bytes())
    };
    // main: return 5.
    put(MAIN - BASE, MOV_R0_5);
    put(MAIN - BASE + 4, BX_LR);
    // The handler: exit the process with 0.
    put(HANDLER - BASE, MOV_R0_0);
    put(HANDLER - BASE + 4, bl(HANDLER + 4, stub(imp::EXIT)));
    put(HANDLER - BASE + 8, BX_LR);

    let mut sched = ThreadedScheduler::new(
        &code,
        BASE,
        false, // ARM
        &[MAIN, HANDLER],
        &build_externs(),
        MEM_BYTES,
        ExitHandlerKernel::default(),
    )
    .expect("build scheduler");

    let report = sched.run();
    assert!(sched.host().handler_ran, "the EXIT handler should have run");
    assert_eq!(
        report,
        RunReport::Finished(0),
        "the handler's process exit code, not the entry's 5"
    );
}
