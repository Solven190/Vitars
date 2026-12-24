//! Scheduler-level guest throughput, baton against parallel: three
//! guest threads (the Vita's core count) each incrementing its own
//! counter cell, main plus two spawned through the host. Two
//! workloads price the two serial shares separately:
//!
//! - `pure`: no host calls, so the baton serializes all guest work
//!   and the parallel loop should divide it by the core count.
//! - `hostcall`: an import every 256 iterations, so every thread
//!   also queues on the one host lock; what survives of the speedup
//!   is what the per-import lock leaves.
//!
//! The quantum is production's, so rounds, picks, folds and drains
//! are charged exactly as a title pays them. Counters are verified
//! every run; a wrong total panics instead of timing a broken run.
//! Read the speedup against the host's CPU quota: on a 1.5-CPU
//! quota box three guest threads cannot divide by three, and the
//! measured 1.28x pure / 1.33x hostcall is that ceiling, not the
//! scheduler's.
//!
//! Run: `cargo run --release -p vitars-dynarmic --features
//! dynarmic-runtime --example smp_scheduler_bench -- [iters]`

use std::sync::{Arc, Mutex};
use std::time::Instant;

use vitars_core::host_calls::GuestMemory as RuntimeMemory;
use vitars_core::sched::{RunReport, Scheduler, MAX_ROUNDS};
use vitars_core::{ImportDispatch, Reentry, SvcOutcome};
use vitars_dynarmic::backend::DEFAULT_CODE_CACHE;
use vitars_dynarmic::engine::DynarmicEngine;

const BASE: u32 = 0x1_0000;
const STUB: u32 = BASE + 0x1000;
const THREADS: u32 = 3;
/// Production's quantum: 506,586 ticks (see `dynarmic_quantum_ticks`).
const QUANTUM_TICKS: u64 = 506_586;

struct Mock {
    spawns: Vec<Reentry>,
    imports: u64,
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
        self.imports += 1;
        SvcOutcome::Continue
    }
    fn take_spawns(&mut self) -> Vec<Reentry> {
        std::mem::take(&mut self.spawns)
    }
}

fn bl(pc: u32, target: u32) -> u32 {
    0xEB00_0000 | ((target.wrapping_sub(pc).wrapping_sub(8) >> 2) & 0x00FF_FFFF)
}

/// r0 = counter cell, r1 = iterations. With `hostcall`, an import
/// every 256 iterations.
fn guest_code(hostcall: bool) -> Vec<u8> {
    let mut words: Vec<u32> = vec![
        0xE1A0_400E, // mov r4, lr (the import bl overwrites lr)
        0xE3A0_2000, // mov r2, #0
        0xE590_3000, // loop: ldr r3, [r0]
        0xE283_3001, // add r3, r3, #1
        0xE580_3000, // str r3, [r0]
        0xE282_2001, // add r2, r2, #1
    ];
    if hostcall {
        words.push(0xE312_00FF); // tst r2, #0xff
        let bl_at = BASE + (words.len() as u32) * 4 + 4;
        words.push(0x1A00_0000); // bne +0 (skip the bl unless r2 % 256 == 0)
        words.push(bl(bl_at, STUB)); // bl import
        let beq = words.len() - 2;
        words[beq] = 0x1A00_0000; // bne next-but-one: offset 0 skips one word
    }
    words.push(0xE152_0001); // cmp r2, r1
    // bne loop (word 1): offset from the branch's own index.
    let offset = 2i32 - words.len() as i32 - 2;
    words.push(0x1A00_0000 | (offset as u32 & 0x00FF_FFFF));
    words.push(0xE1A0_0002); // mov r0, r2
    words.push(0xE12F_FF14); // bx r4
    let mut code = vec![0u8; 0x40];
    for (i, word) in words.iter().enumerate() {
        code[i * 4..i * 4 + 4].copy_from_slice(&word.to_le_bytes());
    }
    code
}

fn run_once(hostcall: bool, iters: u32, parallel: bool) -> (f64, u64, u64) {
    let cell = |i: u32| BASE + 0x8000 + i * 0x1000;
    let spawns = (1..THREADS)
        .map(|i| Reentry {
            entry: BASE,
            arg_len: cell(i),
            arg_ptr: iters,
            r2: 0,
            r3: 0,
            stack_top: BASE + 0x3_0000 + i * 0x8000,
            thid: 0x40 + i as i32,
            priority: 0xA0,
        })
        .collect();
    let host = Arc::new(Mutex::new(Mock {
        spawns,
        imports: 0,
    }));
    let engine = DynarmicEngine::new(
        &guest_code(hostcall),
        BASE,
        0x4_0000,
        &[(STUB, 0)],
        &[],
        &[],
        false,
        host.clone(),
        QUANTUM_TICKS,
        DEFAULT_CODE_CACHE,
        256,
    )
    .expect("engine");
    let main = engine
        .spawn_main_seq(&[BASE], [cell(0), iters, 0, 0], BASE + 0x3_0000, 0x40, 0xA0)
        .expect("main thread");
    let mut sched = Scheduler::new(engine, host.clone(), main);
    let start = Instant::now();
    let report = if parallel {
        sched.run_frames_parallel(u64::MAX, MAX_ROUNDS, THREADS as usize, || false)
    } else {
        sched.run()
    };
    let ms = start.elapsed().as_secs_f64() * 1e3;
    assert_eq!(report, RunReport::Finished(iters), "main exit code");
    for i in 0..THREADS {
        assert_eq!(
            sched.engine().try_read_word(cell(i)),
            Some(iters),
            "counter {i} exact"
        );
    }
    (ms, sched.rounds_total(), host.lock().unwrap().imports)
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
    values[values.len() / 2]
}

fn main() {
    let iters: u32 = std::env::args()
        .nth(1)
        .and_then(|arg| arg.parse().ok())
        .unwrap_or(60_000_000);
    for hostcall in [false, true] {
        // Warm code caches on a short run, untimed.
        run_once(hostcall, iters / 100, true);
        let mut baton = Vec::new();
        let mut smp = Vec::new();
        let (mut rounds, mut imports) = (0, 0);
        for _ in 0..7 {
            baton.push(run_once(hostcall, iters, false).0);
            let (ms, r, imp) = run_once(hostcall, iters, true);
            smp.push(ms);
            rounds = r;
            imports = imp;
        }
        let (baton, smp) = (median(baton), median(smp));
        println!(
            "{}: baton {baton:.1} ms, smp {smp:.1} ms, speedup {:.2}x \
             ({THREADS} threads x {iters} iters, {rounds} rounds, {imports} imports)",
            if hostcall { "hostcall" } else { "pure    " },
            baton / smp
        );
    }
}
