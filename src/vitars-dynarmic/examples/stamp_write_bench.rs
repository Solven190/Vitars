//! Stamp-landing cost per host/fast write, protected page against
//! unprotected: a guest loop of fast scalar imports (context page
//! never armed), a host `write_guest` loop over an unarmed page,
//! and the same host loop over a page a dispatch armed first (the
//! control that must keep stamping). A fourth arm proves a
//! 256 KiB range from the stamp map while a writer thread lands
//! stamps on an armed page far from it - the proving worker
//! beside a running guest - and counts how many proofs the
//! landing accounting declines.
//!
//! Run: `cargo run --release -p vitars-dynarmic --features
//! dynarmic-runtime --example stamp_write_bench -- [iters]`

use std::sync::{Arc, Mutex};
use std::time::Instant;

use vitars_core::host_calls::GuestMemory as RuntimeMemory;
use vitars_core::sched::{GuestEngine, GuestThread, ThreadStep};
use vitars_core::{ImportDispatch, Reentry, SvcOutcome};
use vitars_dynarmic::backend::DEFAULT_CODE_CACHE;
use vitars_dynarmic::engine::DynarmicEngine;

const BASE: u32 = 0x1_0000;
const STUB: u32 = BASE + 0x1000;
const CTX: u32 = BASE + 0x8000;
const ARMED: u32 = BASE + 0x1_0000;
/// The proof arm's range and its far armed page: disjoint
/// accounting spans, as a texture and the guest's heap are.
const PROOF_OFF: usize = 0x8_0000;
const PROOF_LEN: usize = 0x4_0000;
const FAR_ARMED: u32 = BASE + 0x18_0000;
/// `sceGxmSetCullMode`, a fast scalar context setter.
const SET_CULL_MODE: u32 = 0xE1CA_72AE;

struct Mock;

impl ImportDispatch for Mock {
    fn dispatch(
        &mut self,
        _index: u32,
        _regs: &mut [u32; 16],
        _vfp: &mut [u32; 16],
        mem: &mut dyn RuntimeMemory,
        base: u32,
    ) -> SvcOutcome {
        // Arm the control page the way a snapshot establishment
        // does, so host writes over it keep paying the stamp.
        mem.protect_range((ARMED - base) as usize, 4);
        mem.protect_range((FAR_ARMED - base) as usize, 4);
        SvcOutcome::Continue
    }
}

fn make_engine() -> DynarmicEngine<Mock> {
    // r0 = context, r1 = iterations. Direct `bl` to the stub,
    // as the engine mock guests spell it.
    fn bl(pc: u32, target: u32) -> u32 {
        0xEB00_0000 | ((target.wrapping_sub(pc).wrapping_sub(8) >> 2) & 0x00FF_FFFF)
    }
    let words: [u32; 12] = [
        0xE92D_4000, // push {lr}
        0xE1A0_4000, // mov r4, r0
        0xE1A0_5001, // mov r5, r1
        0xE3A0_2000, // mov r2, #0
        0xE1A0_0004, // loop: mov r0, r4
        0xE1A0_1002, // mov r1, r2
        bl(BASE + 24, STUB),
        0xE282_2001, // add r2, r2, #1
        0xE152_0005, // cmp r2, r5
        0x1AFF_FFF9, // bne loop
        0xE1A0_0002, // mov r0, r2
        0xE8BD_8000, // pop {pc}
    ];
    let mut code = vec![0u8; 0x80];
    for (i, word) in words.iter().enumerate() {
        code[i * 4..i * 4 + 4].copy_from_slice(&word.to_le_bytes());
    }
    // Arm entry at BASE + 0x40: one host dispatch, then return.
    code[0x40..0x44].copy_from_slice(&0xE92D_4000u32.to_le_bytes()); // push {lr}
    code[0x44..0x48].copy_from_slice(&bl(BASE + 0x44, STUB + 4).to_le_bytes());
    code[0x48..0x4C].copy_from_slice(&0xE8BD_8000u32.to_le_bytes()); // pop {pc}
    DynarmicEngine::new(
        &code,
        BASE,
        0x20_0000,
        &[(STUB, 0), (STUB + 4, 1)],
        &[],
        &[(0, SET_CULL_MODE), (0, 0)],
        false,
        Arc::new(Mutex::new(Mock)),
        vitars_dynarmic::engine::DEFAULT_QUANTUM_TICKS,
        DEFAULT_CODE_CACHE,
        256,
    )
    .expect("engine")
}

fn run(guest: &mut vitars_dynarmic::engine::DynarmicThread<Mock>) {
    loop {
        if matches!(guest.resume(), ThreadStep::Finished(_)) {
            break;
        }
    }
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
    values[values.len() / 2]
}

fn main() {
    let iters: u32 = std::env::args()
        .nth(1)
        .and_then(|arg| arg.parse().ok())
        .unwrap_or(2_000_000);
    let mut engine = make_engine();
    // Warm the code cache, and arm the control page through one
    // host dispatch (the second stub has no fast form).
    let spawn = |engine: &mut DynarmicEngine<Mock>, entry: u32, ctx: u32, n: u32| {
        engine
            .spawn(&Reentry {
                entry,
                arg_len: ctx,
                arg_ptr: n,
                r2: 0,
                r3: 0,
                stack_top: BASE + 0x1F_0000,
                thid: 0x40,
                priority: 0xA0,
            })
            .expect("guest thread")
    };
    run(&mut spawn(&mut engine, BASE + 0x40, CTX, 1));
    run(&mut spawn(&mut engine, BASE, CTX, (iters / 100).max(1)));

    let mut fast = Vec::new();
    let mut host_free = Vec::new();
    let mut host_armed = Vec::new();
    for _ in 0..9 {
        let start = Instant::now();
        run(&mut spawn(&mut engine, BASE, CTX, iters));
        fast.push(start.elapsed().as_secs_f64() * 1e9 / f64::from(iters));

        let start = Instant::now();
        for i in 0..iters {
            engine.write_guest(CTX, &i.to_le_bytes());
        }
        host_free.push(start.elapsed().as_secs_f64() * 1e9 / f64::from(iters));

        let start = Instant::now();
        for i in 0..iters {
            engine.write_guest(ARMED, &i.to_le_bytes());
        }
        host_armed.push(start.elapsed().as_secs_f64() * 1e9 / f64::from(iters));
    }
    // Proof arm: a writer landing stamps on the far armed
    // page throughout, the prover validating activity over
    // its range either side of the dirty scan, exactly as
    // the snapshot proof does. Declines are proofs the
    // accounting refused; each one in the real path is a
    // retry and then a miss.
    let proofs = (iters / 10).max(1);
    let mut proof_ns = Vec::new();
    let mut proof_declines = Vec::new();
    for _ in 0..9 {
        let stop = std::sync::atomic::AtomicBool::new(false);
        let (elapsed, declines) = std::thread::scope(|scope| {
            scope.spawn(|| {
                let mut i = 0u32;
                while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                    engine.write_guest(FAR_ARMED, &i.to_le_bytes());
                    i = i.wrapping_add(1);
                }
            });
            let stamps = engine.stamp_handle();
            let map = stamps.map();
            let start = Instant::now();
            let mut declines = 0u32;
            for _ in 0..proofs {
                let before = map.stamp_activity_range(PROOF_OFF, PROOF_LEN);
                if !before.quiescent() {
                    declines += 1;
                    continue;
                }
                let _clean = map.dirty_since(PROOF_OFF, PROOF_LEN, 1);
                if map.stamp_activity_range(PROOF_OFF, PROOF_LEN) != before {
                    declines += 1;
                }
            }
            let elapsed = start.elapsed();
            stop.store(true, std::sync::atomic::Ordering::Relaxed);
            (elapsed, declines)
        });
        proof_ns.push(elapsed.as_secs_f64() * 1e9 / f64::from(proofs));
        proof_declines.push(f64::from(declines) * 100.0 / f64::from(proofs));
    }

    println!("iters per arm: {iters}");
    println!("fast scalar import loop: {:.1} ns/import", median(fast));
    println!("host write, unarmed page: {:.1} ns/write", median(host_free));
    println!("host write, armed page: {:.1} ns/write", median(host_armed));
    println!(
        "proof beside far landings: {:.1} ns/proof, {:.1}% declined",
        median(proof_ns),
        median(proof_declines)
    );
}
