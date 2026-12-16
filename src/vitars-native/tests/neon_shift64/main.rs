//! `vshl.u64` / `vshl.s64` by REGISTER: a 64-bit lane shifted by the signed low byte of the
//! matching lane of the amount register - see `transpiler::emit::emit_shift_reg_64`.
//!
//! It was refused as unsupported, which made the whole block trap; a retail title's
//! bit-stream reader (`vshl.u64 d1, d0, d1`) hit it as soon as a new game started. Every
//! expectation here is hand-computed from the architecture's definition, including the
//! cases a 32-bit lane walk would get wrong (a shift that crosses the word boundary) and the
//! out-of-range amounts.
//!
//! The saturating register form (`vqshl`) is exercised at every lane width below: a left
//! shift that overflows clamps to the lane maximum (or minimum, for a negative signed
//! lane), a shift by the lane width or more clamps a nonzero lane the same way and
//! leaves zero at zero, and a negative amount shifts right exactly as `vshl` does.

//! Known Dynarmic divergences: the FPSCR/FTZ, estimate and refusal
//! cases marked `#[ignore]` below encode the retired transpiler's
//! semantics, which Dynarmic does not match today (its FPSCR is
//! approximate). They are kept, ignored, as the record of that gap
//! rather than deleted or weakened to pass.

use vitars_native::{HostAbi, Vm, DEFAULT_MEM_BYTES};

const BASE: u32 = 0x10000;

/// Run `vshl.{u,s}64 d1, d0, d1; bx lr` with d0 = `x` and d1 = `amount`, returning d1.
fn vshl64(signed: bool, x: u64, amount: u64) -> u64 {
    // The instruction as the title encodes it: `31 ff 00 14` is `vshl.u64 d1, d0, d1`; the
    // U bit is bit 12 of the first halfword, so `ef31` is the signed form.
    let first: u16 = if signed { 0xef31 } else { 0xff31 };
    let code: Vec<u8> = [first, 0x1400, 0x4770].iter().flat_map(|h| h.to_le_bytes()).collect();
    let abi = HostAbi::default();
    let mut vm = Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
    let words = [x as u32, (x >> 32) as u32, amount as u32, (amount >> 32) as u32];
    for (n, w) in words.iter().enumerate() {
        vm.set_s(n as u8, f32::from_bits(*w));
    }
    vm.call(BASE).expect("run");
    // The source is left alone.
    assert_eq!(vm.get_s_bits(0), x as u32);
    assert_eq!(vm.get_s_bits(1), (x >> 32) as u32);
    u64::from(vm.get_s_bits(2)) | (u64::from(vm.get_s_bits(3)) << 32)
}

/// An amount is the SIGNED LOW BYTE of its lane; the rest of the lane is ignored.
fn amt(n: i8) -> u64 {
    0xdead_beef_0000_0000 | u64::from(n as u8)
}

/// Run `vqshl.{s,u}<bits> d2, d0, d1; bx lr` with d0 = `x` and d1 = `amount`, returning d2.
/// Thumb form: `111 U 1111 0 D size Vn` / `Vd 0100 N Q M 1 Vm`, here Vn = d1 (the amounts),
/// Vd = d2, Vm = d0 (the values), D/N/Q/M clear.
fn vqshl(signed: bool, bits: u32, x: u64, amount: u64) -> u64 {
    let size: u16 = match bits {
        8 => 0,
        16 => 1,
        32 => 2,
        64 => 3,
        _ => unreachable!(),
    };
    let first: u16 = 0xef01 | if signed { 0 } else { 0x1000 } | (size << 4);
    let code: Vec<u8> = [first, 0x2410, 0x4770].iter().flat_map(|h| h.to_le_bytes()).collect();
    let abi = HostAbi::default();
    let mut vm = Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
    let words = [x as u32, (x >> 32) as u32, amount as u32, (amount >> 32) as u32];
    for (n, w) in words.iter().enumerate() {
        vm.set_s(n as u8, f32::from_bits(*w));
    }
    vm.call(BASE).expect("run");
    u64::from(vm.get_s_bits(4)) | (u64::from(vm.get_s_bits(5)) << 32)
}

fn pack8(lanes: [i8; 8]) -> u64 {
    u64::from_le_bytes(lanes.map(|l| l as u8))
}
fn pack16(lanes: [i16; 4]) -> u64 {
    lanes.iter().enumerate().fold(0u64, |a, (i, l)| a | (u64::from(*l as u16) << (16 * i)))
}
fn pack32(lanes: [u32; 2]) -> u64 {
    u64::from(lanes[0]) | (u64::from(lanes[1]) << 32)
}

/// Run one Thumb NEON instruction with q0 = (`lo`, `hi`), returning d2.
fn neon64(hw1: u16, hw2: u16, lo: u64, hi: u64) -> u64 {
    let code: Vec<u8> = [hw1, hw2, 0x4770].iter().flat_map(|h| h.to_le_bytes()).collect();
    let abi = HostAbi::default();
    let mut vm = Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
    for (n, w) in [lo as u32, (lo >> 32) as u32, hi as u32, (hi >> 32) as u32].iter().enumerate() {
        vm.set_s(n as u8, f32::from_bits(*w));
    }
    vm.call(BASE).expect("run");
    u64::from(vm.get_s_bits(4)) | (u64::from(vm.get_s_bits(5)) << 32)
}

/// Run one Thumb NEON instruction, then `vmrs r0, fpscr; bx lr`, returning FPSCR.
fn fpscr_after_neon64(hw1: u16, hw2: u16, lo: u64, hi: u64) -> u32 {
    let code: Vec<u8> = [hw1, hw2, 0xeef1u16, 0x0a10, 0x4770]
        .iter()
        .flat_map(|h| h.to_le_bytes())
        .collect();
    let abi = HostAbi::default();
    let mut vm = Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
    for (n, w) in [lo as u32, (lo >> 32) as u32, hi as u32, (hi >> 32) as u32].iter().enumerate() {
        vm.set_s(n as u8, f32::from_bits(*w));
    }
    vm.call(BASE).expect("run");
    vm.get_reg(0)
}


/// Run one Thumb NEON instruction, then `vmrs r0, fpscr; bx lr`, returning the D2 result
/// bits and FPSCR. Seeds S0-S3 from `lo`/`hi` (D0/D1 = Q0).
fn neon_fpscr64(hw1: u16, hw2: u16, lo: u64, hi: u64) -> (u64, u32) {
    let code: Vec<u8> = [hw1, hw2, 0xeef1u16, 0x0a10, 0x4770]
        .iter()
        .flat_map(|h| h.to_le_bytes())
        .collect();
    let abi = HostAbi::default();
    let mut vm =
        Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
    for (n, w) in [lo as u32, (lo >> 32) as u32, hi as u32, (hi >> 32) as u32].iter().enumerate() {
        vm.set_s(n as u8, f32::from_bits(*w));
    }
    vm.call(BASE).expect("run");
    (
        u64::from(vm.get_s_bits(4)) | (u64::from(vm.get_s_bits(5)) << 32),
        vm.get_reg(0),
    )
}

/// Same as [`neon_fpscr64`], but the result is a quadword (Q1 = D2/D3 = S4-S7).
fn neon_fpscr_q(hw1: u16, hw2: u16, lo: u64, hi: u64) -> (u64, u64, u32) {
    let code: Vec<u8> = [hw1, hw2, 0xeef1u16, 0x0a10, 0x4770]
        .iter()
        .flat_map(|h| h.to_le_bytes())
        .collect();
    let abi = HostAbi::default();
    let mut vm =
        Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
    for (n, w) in [lo as u32, (lo >> 32) as u32, hi as u32, (hi >> 32) as u32].iter().enumerate() {
        vm.set_s(n as u8, f32::from_bits(*w));
    }
    vm.call(BASE).expect("run");
    (
        u64::from(vm.get_s_bits(4)) | (u64::from(vm.get_s_bits(5)) << 32),
        u64::from(vm.get_s_bits(6)) | (u64::from(vm.get_s_bits(7)) << 32),
        vm.get_reg(0),
    )
}

mod shifts;
mod fpscr_flags;
mod fpscr_modes;
mod fpscr_rounding;
