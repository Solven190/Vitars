//! ARM register reuse across straight-line runs, calls, predicated bodies
//! and loops, on Dynarmic.
//!
//! The ARM conformance corpus is one instruction per case. These programs
//! check a register read and written over and over, a value that must
//! survive a call, a value written on only one side of a predicated
//! instruction, and a loop whose back edge carries a register. Every
//! program runs twice and both runs' register files and NZCV are compared
//! against each other AND against a hand-computed expectation.

use vitaslop_native::{HostAbi, RunResult, run};

const BASE: u32 = 0x10000;

/// Run one program twice, assert the two runs agree exactly, and return
/// the (common) result.
fn both_arms(code: &[u8], thumb: bool, in_regs: &[(usize, u32)]) -> RunResult {
    let abi = HostAbi::default();
    let plain = run(code, BASE, BASE, thumb, &[], in_regs, &abi).expect("run");
    let again = run(code, BASE, BASE, thumb, &[], in_regs, &abi).expect("run again");
    assert_eq!(
        plain.regs, again.regs,
        "second run diverged: first {:x?} second {:x?}",
        plain.regs, again.regs
    );
    assert_eq!(
        (plain.flags.n, plain.flags.z, plain.flags.c, plain.flags.v),
        (again.flags.n, again.flags.z, again.flags.c, again.flags.v),
        "second run NZCV diverged"
    );
    plain
}

/// One register read and written over and over with no branch between.
#[test]
fn a_straight_run_of_reuse_computes_the_same_value() {
    // add r0,r0,r1 x6 ; bx lr.  r0 = r0 + 6*r1.
    const ADD: [u8; 4] = [0x01, 0x00, 0x80, 0xe0]; // add r0, r0, r1
    const BX_LR: [u8; 4] = [0x1e, 0xff, 0x2f, 0xe1];
    let mut code = Vec::new();
    for _ in 0..6 {
        code.extend_from_slice(&ADD);
    }
    code.extend_from_slice(&BX_LR);

    let r = both_arms(&code, false, &[(0, 100), (1, 7)]);
    assert_eq!(r.regs[0], 100 + 6 * 7, "r0 = r0 + 6*r1");
    assert_eq!(r.regs[1], 7, "r1 untouched");
}

/// A run that ends in a CALL: the callee must see the built value and the
/// caller must see the callee's.
#[test]
fn a_value_survives_a_call_that_rewrites_it() {
    // caller at 0x10000: push {lr}; 3x add r0,r0,r1; bl callee;
    // add r0,r0,r1; pop {pc}. Callee adds 1000 to r0 - it must see the
    // built value, and the caller must see the callee's.
    let code: [u8; 36] = [
        0x00, 0x40, 0x2d, 0xe9, // push {lr}
        0x01, 0x00, 0x80, 0xe0, // add r0, r0, r1
        0x01, 0x00, 0x80, 0xe0, // add r0, r0, r1
        0x01, 0x00, 0x80, 0xe0, // add r0, r0, r1
        0x01, 0x00, 0x00, 0xeb, // bl callee
        0x01, 0x00, 0x80, 0xe0, // add r0, r0, r1
        0x00, 0x80, 0xbd, 0xe8, // pop {pc}
        0x02, 0x00, 0x80, 0xe0, // callee: add r0, r0, r2
        0x1e, 0xff, 0x2f, 0xe1, // bx  lr
    ];

    let r = both_arms(&code, false, &[(0, 5), (1, 2), (2, 1000)]);
    assert_eq!(
        r.regs[0],
        5 + 2 + 2 + 2 + 1000 + 2,
        "the call must see and be seen"
    );
}

/// Heavy reuse on both sides of a call, reading r0 first after it.
#[test]
fn after_a_call_a_reused_register_sees_the_callee_write() {
    // caller: push {lr}; 3x add r0,r0,r1; bl callee; 3x add r0,r0,r1; pop {pc}
    // callee: add r0,r0,r2 ; bx lr        (r2 = 1000)
    let code: [u8; 44] = [
        0x00, 0x40, 0x2d, 0xe9, // push {lr}
        0x01, 0x00, 0x80, 0xe0, // add r0, r0, r1
        0x01, 0x00, 0x80, 0xe0, // add r0, r0, r1
        0x01, 0x00, 0x80, 0xe0, // add r0, r0, r1
        0x03, 0x00, 0x00, 0xeb, // bl callee
        0x01, 0x00, 0x80, 0xe0, // add r0, r0, r1
        0x01, 0x00, 0x80, 0xe0, // add r0, r0, r1
        0x01, 0x00, 0x80, 0xe0, // add r0, r0, r1
        0x00, 0x80, 0xbd, 0xe8, // pop {pc}
        0x02, 0x00, 0x80, 0xe0, // callee: add r0, r0, r2
        0x1e, 0xff, 0x2f, 0xe1, // bx  lr
    ];

    let r = both_arms(&code, false, &[(0, 5), (1, 2), (2, 1000)]);
    assert_eq!(
        r.regs[0],
        5 + 3 * 2 + 1000 + 3 * 2,
        "the callee's write must be seen"
    );
}

/// A predicated body followed by heavy reuse, taken and not taken.
#[test]
fn after_a_predicated_body_a_reused_register_is_correct() {
    // cmp r1,#0 ; addne r0,r0,#7 x3 ; add r0,r0,#1 x3 ; bx lr
    let code: [u8; 32] = [
        0x00, 0x00, 0x51, 0xe3, // cmp   r1, #0
        0x07, 0x00, 0x80, 0x12, // addne r0, r0, #7
        0x07, 0x00, 0x80, 0x12, // addne r0, r0, #7
        0x07, 0x00, 0x80, 0x12, // addne r0, r0, #7
        0x01, 0x00, 0x80, 0xe2, // add   r0, r0, #1
        0x01, 0x00, 0x80, 0xe2, // add   r0, r0, #1
        0x01, 0x00, 0x80, 0xe2, // add   r0, r0, #1
        0x1e, 0xff, 0x2f, 0xe1, // bx    lr
    ];

    let taken = both_arms(&code, false, &[(0, 10), (1, 1)]);
    assert_eq!(taken.regs[0], 10 + 3 * 7 + 3, "predicate true");

    let not_taken = both_arms(&code, false, &[(0, 10), (1, 0)]);
    assert_eq!(not_taken.regs[0], 10 + 3, "predicate false");
}

/// A register written on only one side of a predicated instruction.
#[test]
fn a_predicated_write_is_not_carried_across_the_join() {
    // cmp r1,#0 ; addne r0,r0,#7 ; add r0,r0,#1 ; add r0,r0,#1 ; bx lr
    let code: [u8; 20] = [
        0x00, 0x00, 0x51, 0xe3, // cmp  r1, #0
        0x07, 0x00, 0x80, 0x12, // addne r0, r0, #7
        0x01, 0x00, 0x80, 0xe2, // add  r0, r0, #1
        0x01, 0x00, 0x80, 0xe2, // add  r0, r0, #1
        0x1e, 0xff, 0x2f, 0xe1, // bx   lr
    ];

    let taken = both_arms(&code, false, &[(0, 10), (1, 1)]);
    assert_eq!(
        taken.regs[0],
        10 + 7 + 1 + 1,
        "predicate true: the addne runs"
    );

    let not_taken = both_arms(&code, false, &[(0, 10), (1, 0)]);
    assert_eq!(
        not_taken.regs[0],
        10 + 1 + 1,
        "predicate false: the addne does not"
    );
}

/// A loop: counter and accumulator correct on every turn.
#[test]
fn a_loop_carries_its_registers_across_the_back_edge() {
    // loop: add r0,r0,r1 ; add r0,r0,r1 ; subs r2,r2,#1 ; bne loop ; bx lr
    let code: [u8; 20] = [
        0x01, 0x00, 0x80, 0xe0, // add  r0, r0, r1
        0x01, 0x00, 0x80, 0xe0, // add  r0, r0, r1
        0x01, 0x20, 0x52, 0xe2, // subs r2, r2, #1
        0xfb, 0xff, 0xff, 0x1a, // bne  -> start
        0x1e, 0xff, 0x2f, 0xe1, // bx   lr
    ];

    let r = both_arms(&code, false, &[(0, 0), (1, 3), (2, 5)]);
    assert_eq!(r.regs[0], 2 * 3 * 5, "five turns of two adds of r1");
    assert_eq!(r.regs[2], 0, "the counter ran out");
    assert!(r.flags.z, "subs to zero sets Z");
}

/// Memory traffic interleaved with register reuse.
#[test]
fn stores_and_loads_interleave_with_a_reuse_run() {
    // str r1,[r0] ; ldr r2,[r0] ; add r2,r2,r1 ; add r2,r2,r1 ; str r2,[r0,#4]
    // ldr r3,[r0,#4] ; add r3,r3,r2 ; bx lr
    let code: [u8; 32] = [
        0x00, 0x10, 0x80, 0xe5, // str r1, [r0]
        0x00, 0x20, 0x90, 0xe5, // ldr r2, [r0]
        0x01, 0x20, 0x82, 0xe0, // add r2, r2, r1
        0x01, 0x20, 0x82, 0xe0, // add r2, r2, r1
        0x04, 0x20, 0x80, 0xe5, // str r2, [r0, #4]
        0x04, 0x30, 0x90, 0xe5, // ldr r3, [r0, #4]
        0x02, 0x30, 0x83, 0xe0, // add r3, r3, r2
        0x1e, 0xff, 0x2f, 0xe1, // bx  lr
    ];

    // r0 points at scratch guest memory well clear of the code.
    let addr = BASE + 0x1000;
    let r = both_arms(&code, false, &[(0, addr), (1, 11)]);
    assert_eq!(r.regs[2], 11 + 11 + 11, "r2 = [r0] + 2*r1");
    assert_eq!(r.regs[3], 33 + 33, "r3 = [r0+4] + r2");
}
