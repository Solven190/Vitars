//! Pure-guest throughput, one guest thread against two resumed at
//! once on two host threads over one shared guest memory. Each
//! guest increments its own counter cell in a tight loop (page-table
//! loads and stores, no host calls), so the pair's wall time is the
//! shared-memory substrate's whole story: serialized resumes pay
//! both loops one after another, concurrent resumes pay one.
//!
//! Run: `cargo run --release -p vitars-dynarmic --features
//! dynarmic-runtime --example shared_guest_bench -- [iters] [separate]`
//! (`separate` is the control: two engines, two memories).

use std::sync::{Arc, Mutex};
use std::time::Instant;

use vitars_core::host_calls::GuestMemory as RuntimeMemory;
use vitars_core::sched::{GuestEngine, GuestThread};
use vitars_core::{ImportDispatch, Reentry, SvcOutcome};
use vitars_dynarmic::backend::DEFAULT_CODE_CACHE;
use vitars_dynarmic::engine::DynarmicEngine;

const BASE: u32 = 0x1_0000;

struct Mock;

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
}

fn make_engine() -> DynarmicEngine<Mock> {
    // r0 = counter cell, r1 = iterations.
    let words: [u32; 9] = [
        0xE3A0_2000, // mov r2, #0
        0xE590_3000, // loop: ldr r3, [r0]
        0xE283_3001, // add r3, r3, #1
        0xE580_3000, // str r3, [r0]
        0xE282_2001, // add r2, r2, #1
        0xE152_0001, // cmp r2, r1
        0x1AFF_FFF9, // bne loop
        0xE1A0_0002, // mov r0, r2
        0xE12F_FF1E, // bx lr
    ];
    let mut code = vec![0u8; 0x40];
    for (i, word) in words.iter().enumerate() {
        code[i * 4..i * 4 + 4].copy_from_slice(&word.to_le_bytes());
    }
    let host = Arc::new(Mutex::new(Mock));
    DynarmicEngine::new(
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
    .expect("engine")
}

fn spawn_guests(
    engine: &mut DynarmicEngine<Mock>,
    iters: u32,
) -> Vec<vitars_dynarmic::engine::DynarmicThread<Mock>> {
    (0..2)
        .map(|i| {
            engine
                .spawn(&Reentry {
                    entry: BASE,
                    arg_len: BASE + 0x8000 + i * 0x1000,
                    arg_ptr: iters,
                    r2: 0,
                    r3: 0,
                    stack_top: BASE + 0x3_0000 + i * 0x8000,
                    thid: 0x40 + i as i32,
                    priority: 0xA0,
                })
                .expect("guest thread")
        })
        .collect()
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
    // Warm both backends' code caches on a short run, untimed.
    let mut engine = make_engine();
    for guest in &mut spawn_guests(&mut engine, iters / 100) {
        guest.resume();
    }

    let mut single = Vec::new();
    let mut pair = Vec::new();
    for _ in 0..9 {
        let mut guests = spawn_guests(&mut engine, iters);
        let start = Instant::now();
        guests[0].resume();
        single.push(start.elapsed().as_secs_f64() * 1e3);
        drop(guests);

        let start = Instant::now();
        if std::env::args().nth(2).as_deref() == Some("separate") {
            // Control: two engines, two memories, same guest work.
            let mut engines = [make_engine(), make_engine()];
            let mut guests: Vec<_> = engines
                .iter_mut()
                .map(|e| spawn_guests(e, iters).into_iter().next().expect("guest"))
                .collect();
            std::thread::scope(|scope| {
                for guest in &mut guests {
                    scope.spawn(move || guest.resume());
                }
            });
        } else {
            let mut guests = spawn_guests(&mut engine, iters);
            std::thread::scope(|scope| {
                for guest in &mut guests {
                    scope.spawn(move || guest.resume());
                }
            });
        }
        pair.push(start.elapsed().as_secs_f64() * 1e3);
    }
    // The host CPU is shared and throttled in bursts, so the
    // minimum is the least-throttled sample and the median names
    // the typical one; both are printed.
    let single_min = single.iter().copied().fold(f64::MAX, f64::min);
    let pair_min = pair.iter().copied().fold(f64::MAX, f64::min);
    let single_ms = median(single);
    let pair_ms = median(pair);
    println!("iters per guest: {iters}");
    println!(
        "single guest: {single_ms:.2} ms ({:.1} Miter/s)",
        f64::from(iters) / single_ms / 1e3
    );
    println!(
        "pair concurrent: {pair_ms:.2} ms ({:.1} Miter/s aggregate, {:.2}x single wall)",
        2.0 * f64::from(iters) / pair_ms / 1e3,
        pair_ms / single_ms
    );
    println!(
        "best of 9: single {single_min:.2} ms, pair {pair_min:.2} ms ({:.2}x single wall)",
        pair_min / single_min
    );
}
