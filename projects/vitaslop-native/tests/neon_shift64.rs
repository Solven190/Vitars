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

use vitaslop_native::{HostAbi, Vm, DEFAULT_MEM_BYTES};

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

#[test]
fn unsigned_left_and_right() {
    let x = 0x8000_0000_0000_0001;
    assert_eq!(vshl64(false, x, amt(4)), 0x10);
    assert_eq!(vshl64(false, x, amt(-4)), 0x0800_0000_0000_0000);
    assert_eq!(vshl64(false, x, amt(0)), x);
}

#[test]
fn a_shift_crosses_the_word_boundary() {
    assert_eq!(vshl64(false, 1, amt(36)), 1 << 36);
    assert_eq!(vshl64(false, 0x0000_0010_0000_0000, amt(-33)), 0x8);
    assert_eq!(vshl64(false, 0xffff_ffff, amt(63)), 0x8000_0000_0000_0000);
}

#[test]
fn sixty_four_or_more_clears_or_fills_with_the_sign() {
    let x = 0x8000_0000_0000_0001;
    assert_eq!(vshl64(false, x, amt(64)), 0);
    assert_eq!(vshl64(false, x, amt(-64)), 0);
    assert_eq!(vshl64(false, x, amt(127)), 0);
    assert_eq!(vshl64(true, x, amt(-64)), u64::MAX);
    assert_eq!(vshl64(true, x, amt(-128)), u64::MAX);
    assert_eq!(vshl64(true, 0x7000_0000_0000_0000, amt(-100)), 0);
}

#[test]
fn signed_right_is_arithmetic() {
    let x = 0x8000_0000_0000_0001;
    assert_eq!(vshl64(true, x, amt(-4)), 0xf800_0000_0000_0000);
    assert_eq!(vshl64(true, x, amt(4)), 0x10);
    assert_eq!(vshl64(true, 0x4000_0000_0000_0000, amt(-62)), 1);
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

#[test]
fn vqshl_s8_clamps_overflow_and_wide_shifts() {
    // 64<<1 and 127<<1 clamp to the maximum rather than wrapping negative; -64<<1 lands
    // exactly on the minimum; -65<<1 and -128<<1 clamp to it. A shift of 8 or more
    // leaves zero at zero and clamps a nonzero lane by its sign.
    let x = pack8([64, -64, -65, 127, -128, 0, 1, -1]);
    let a = pack8([1, 1, 1, 1, 1, 8, 8, 100]);
    assert_eq!(vqshl(true, 8, x, a), pack8([127, -128, -128, 127, -128, 0, 127, -128]));
    // Negative amounts shift right arithmetically, unsaturated: -128>>1, 127>>1, and
    // a right shift past the width fills with the sign.
    let x = pack8([-128, 127, 64, -65, -1, 1, 0, -128]);
    let a = pack8([-1, -1, -1, -1, -8, -8, -8, -100]);
    assert_eq!(vqshl(true, 8, x, a), pack8([-64, 63, 32, -33, -1, 0, 0, -1]));
}

#[test]
fn vqshl_u8_clamps_to_the_maximum() {
    // 128<<1 and 255<<1 clamp; 64<<1 = 128 fits exactly; zero shifted by 8 stays zero
    // while 1 shifted by 8 clamps; negative amounts shift right logically.
    let x = u64::from_le_bytes([128, 255, 0, 1, 200, 64, 255, 255]);
    let a = pack8([1, 1, 8, 8, 0, 1, -1, -8]);
    assert_eq!(vqshl(false, 8, x, a), u64::from_le_bytes([255, 255, 0, 255, 200, 128, 127, 0]));
}

#[test]
fn vqshl_s16_clamps_by_sign() {
    let x = pack16([16384, -16385, 0, -1]);
    let a = pack16([1, 1, 16, 17]);
    assert_eq!(vqshl(true, 16, x, a), pack16([32767, -32768, 0, -32768]));
    let x = pack16([-32768, 32767, 0, 12345]);
    let a = pack16([-1, -15, -16, 0]);
    assert_eq!(vqshl(true, 16, x, a), pack16([-16384, 0, 0, 12345]));
}

#[test]
fn vqshl_32_clamps_and_reads_only_the_amount_low_byte() {
    // The amount lanes carry garbage above the low byte, which must be ignored.
    let amt32 = |n: i8| 0xdead_be00 | u32::from(n as u8);
    // u32: 0x8000_0000<<1 clamps, zero shifted by 32 stays zero.
    let x = pack32([0x8000_0000, 0]);
    assert_eq!(vqshl(false, 32, x, pack32([amt32(1), amt32(32)])), pack32([u32::MAX, 0]));
    // u32: 0x4000_0000<<1 fits exactly, 5 shifted by 100 clamps.
    let x = pack32([0x4000_0000, 5]);
    assert_eq!(vqshl(false, 32, x, pack32([amt32(1), amt32(100)])), pack32([0x8000_0000, u32::MAX]));
    // u32 negative amounts: logical right, past the width to zero.
    let x = pack32([0x8000_0000, u32::MAX]);
    assert_eq!(vqshl(false, 32, x, pack32([amt32(-1), amt32(-32)])), pack32([0x4000_0000, 0]));
    // s32: both signs clamp.
    let x = pack32([0x4000_0000, (-0x4000_0001i32) as u32]);
    assert_eq!(
        vqshl(true, 32, x, pack32([amt32(1), amt32(1)])),
        pack32([i32::MAX as u32, i32::MIN as u32])
    );
}

#[test]
fn vqshl_64_clamps_by_sign() {
    let max = i64::MAX as u64;
    let min = i64::MIN as u64;
    // s64 overflow both ways; -(2^62)<<1 lands exactly on the minimum.
    assert_eq!(vqshl(true, 64, 1 << 62, amt(1)), max);
    assert_eq!(vqshl(true, 64, (-(1i64 << 62)) as u64, amt(1)), min);
    assert_eq!(vqshl(true, 64, (-(1i64 << 62) - 1) as u64, amt(1)), min);
    assert_eq!(vqshl(true, 64, max, amt(1)), max);
    assert_eq!(vqshl(true, 64, min, amt(1)), min);
    // s64 shift by 64 or more: zero stays zero, nonzero clamps by sign.
    assert_eq!(vqshl(true, 64, 0, amt(64)), 0);
    assert_eq!(vqshl(true, 64, 5, amt(64)), max);
    assert_eq!(vqshl(true, 64, (-5i64) as u64, amt(127)), min);
    // s64 negative amounts: arithmetic right, past the width fills with the sign.
    assert_eq!(vqshl(true, 64, min, amt(-1)), 0xc000_0000_0000_0000);
    assert_eq!(vqshl(true, 64, max, amt(-63)), 0);
    assert_eq!(vqshl(true, 64, u64::MAX, amt(-100)), u64::MAX);
    // u64: overflow and wide shifts clamp to all-ones, zero stays zero, right is logical.
    assert_eq!(vqshl(false, 64, 1 << 63, amt(1)), u64::MAX);
    assert_eq!(vqshl(false, 64, 0, amt(64)), 0);
    assert_eq!(vqshl(false, 64, 1, amt(64)), u64::MAX);
    assert_eq!(vqshl(false, 64, u64::MAX, amt(-1)), u64::MAX >> 1);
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

#[test]
fn vqadd_vqsub_64_clamp_both_signs() {
    let max = i64::MAX as u64;
    let min = i64::MIN as u64;
    // vqadd.s64 / vqsub.s64 d2, d0, d1
    assert_eq!(neon64(0xef30, 0x2011, max, 1), max);
    assert_eq!(neon64(0xef30, 0x2011, min, u64::MAX), min);
    assert_eq!(neon64(0xef30, 0x2011, max - 1, 1), max);
    assert_eq!(neon64(0xef30, 0x2211, min, 1), min);
    assert_eq!(neon64(0xef30, 0x2211, max, u64::MAX), max);
    // vqadd.u64 / vqsub.u64 d2, d0, d1
    assert_eq!(neon64(0xff30, 0x2011, u64::MAX, 1), u64::MAX);
    assert_eq!(neon64(0xff30, 0x2011, u64::MAX - 1, 1), u64::MAX);
    assert_eq!(neon64(0xff30, 0x2211, 0, 1), 0);
    assert_eq!(neon64(0xff30, 0x2211, 5, 5), 0);
}

#[test]
fn vqmovn_64_to_32_clamps_each_lane() {
    // vqmovn.s64 d2, q0: lanes above i32::MAX and below i32::MIN clamp.
    assert_eq!(
        neon64(0xffba, 0x2280, 0x1_0000_0000, (-0x8000_0001i64) as u64),
        pack32([i32::MAX as u32, i32::MIN as u32])
    );
    assert_eq!(neon64(0xffba, 0x2280, 123, (-456i64) as u64), pack32([123, (-456i32) as u32]));
    // vqmovn.u64 d2, q0: a lane above i64::MAX is large, not negative.
    assert_eq!(
        neon64(0xffba, 0x22c0, u64::MAX, 0x8000_0000),
        pack32([u32::MAX, 0x8000_0000])
    );
    // vqmovun.s64 d2, q0: negative clamps to zero.
    assert_eq!(
        neon64(0xffba, 0x2240, (-1i64) as u64, 0x1_0000_0000),
        pack32([0, u32::MAX])
    );
}

#[test]
fn vqshrn_64_to_32_shifts_then_clamps() {
    // vqshrn.s64 d2, q0, #1
    assert_eq!(
        neon64(0xefbf, 0x2910, i64::MAX as u64, i64::MIN as u64),
        pack32([i32::MAX as u32, i32::MIN as u32])
    );
    // vqshrn.s64 d2, q0, #32: exact i32 bounds survive.
    assert_eq!(
        neon64(0xefa0, 0x2910, 0x7fff_ffff_0000_0000, 0x8000_0000_0000_0000),
        pack32([i32::MAX as u32, i32::MIN as u32])
    );
    // vqshrn.u64 d2, q0, #1: the unsigned source above i64::MAX clamps high.
    assert_eq!(
        neon64(0xffbf, 0x2910, u64::MAX, 0xffff_ffff),
        pack32([u32::MAX, 0x7fff_ffff])
    );
    // vqshrun.s64 d2, q0, #1: negative becomes zero, large positive clamps.
    assert_eq!(
        neon64(0xffbf, 0x2810, (-2i64) as u64, i64::MAX as u64),
        pack32([0, u32::MAX])
    );
    // vqrshrn.s64 d2, q0, #1: the rounding bit rounds 3>>1 up to 2.
    assert_eq!(neon64(0xefbf, 0x2950, 3, 5), pack32([2, 3]));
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

#[test]
fn fpscr_qc_tracks_saturation_and_write_clears_it() {
    const QC: u32 = 1 << 27;
    let max = i64::MAX as u64;
    // vqadd.s64 landing exactly on the maximum does not saturate; one past it does.
    assert_eq!(fpscr_after_neon64(0xef30, 0x2011, max - 1, 1) & QC, 0);
    assert_eq!(fpscr_after_neon64(0xef30, 0x2011, max, 1) & QC, QC);
    // Ordinary signed 32/64-bit add/sub results do not saturate: only the sign bit
    // of their overflow-test mask signals saturation, not its low bits.
    assert_eq!(fpscr_after_neon64(0xef20, 0x2011, pack32([5, 5]), pack32([3, 3])) & QC, 0);
    assert_eq!(fpscr_after_neon64(0xef20, 0x2211, pack32([5, 5]), pack32([3, 3])) & QC, 0);
    assert_eq!(fpscr_after_neon64(0xef30, 0x2011, 5, 3) & QC, 0);
    assert_eq!(fpscr_after_neon64(0xef30, 0x2211, 5, 3) & QC, 0);
    // vqadd.s8 saturation in a narrow lane sets it too.
    assert_eq!(fpscr_after_neon64(0xef00, 0x2011, 127, 1) & QC, QC);
    // vqmovn.s64 exact i32 bounds do not saturate; a clamped lane does.
    assert_eq!(
        fpscr_after_neon64(0xffba, 0x2280, i64::from(i32::MAX) as u64, i64::from(i32::MIN) as u64)
            & QC,
        0
    );
    assert_eq!(fpscr_after_neon64(0xffba, 0x2280, 0x1_0000_0000, 0) & QC, QC);

    // Saturate, run a non-saturating vqadd (QC is sticky), clear FPSCR from r1 = 0,
    // then read it back. A second sequence writes NZCV+QC and reads the same bits.
    for (seed, want) in [(0u32, 0u32), (0xf800_0000, 0xf800_0000)] {
        let code: Vec<u8> = [
            0xef30u16, 0x2011, // vqadd.s64 d2, d0, d1 (saturates for the seeds below)
            0xef33, 0x2013, // vqadd.s64 d2, d3, d3 (zero; QC is sticky)
            0xeee1, 0x1a10, // vmsr fpscr, r1
            0xeef1, 0x0a10, // vmrs r0, fpscr
            0x4770,
        ]
        .iter()
        .flat_map(|h| h.to_le_bytes())
        .collect();
        let abi = HostAbi::default();
        let mut vm =
            Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
        vm.set_s(0, f32::from_bits(max as u32));
        vm.set_s(1, f32::from_bits((max >> 32) as u32));
        vm.set_s(2, f32::from_bits(1));
        vm.set_reg(1, seed);
        vm.call(BASE).expect("run");
        assert_eq!(vm.get_reg(0), want);
    }
}

#[test]
fn fpscr_control_and_cumulative_bits_round_trip() {
    // vmsr fpscr, r1; vmrs r0, fpscr; bx lr
    let run = |seed: u32| {
        let code: Vec<u8> = [0xeee1u16, 0x1a10, 0xeef1, 0x0a10, 0x4770]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let abi = HostAbi::default();
        let mut vm =
            Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
        vm.set_reg(1, seed);
        vm.call(BASE).expect("run");
        vm.get_reg(0)
    };
    // AHP/DN/FZ/RMode and the cumulative exception flags survive the round
    // trip, so a rounding-mode write reads back as written.
    assert_eq!(run(0x07c0_009f), 0x07c0_009f);
    assert_eq!(run(0x0040_0000), 0x0040_0000); // RMode = round towards +inf
    // Stride/Len are preserved too; the Cortex-A9 reserved bits (19, 15:8,
    // 6:5) read as zero even when written as ones.
    assert_eq!(run(u32::MAX), 0xfff7_009f);
    assert_eq!(run(0x0008_ff60), 0);
    // Clearing the register clears every preserved bit.
    assert_eq!(run(0), 0);
}

#[test]
fn fpscr_ioc_tracks_signaling_compare_nan() {
    const IOC: u32 = 1;
    const V: u32 = 1 << 28;
    let run32 = |hw1: u16, hw2: u16, a: u32, b: u32| {
        let code: Vec<u8> = [hw1, hw2, 0xeef1u16, 0x0a10, 0x4770]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let abi = HostAbi::default();
        let mut vm =
            Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
        vm.set_s(0, f32::from_bits(a));
        vm.set_s(1, f32::from_bits(b));
        vm.call(BASE).expect("run");
        vm.get_reg(0)
    };
    let qnan = 0x7fc0_0000;
    let snan = 0x7f80_0001;
    let one = 1.0f32.to_bits();
    // vcmp.f32 s0, s1: quiet NaN is unordered without IOC; signaling NaN sets IOC.
    assert_eq!(run32(0xeeb4, 0x0a60, qnan, one) & (V | IOC), V);
    assert_eq!(run32(0xeeb4, 0x0a60, 0x7fc0_0001, one) & (V | IOC), V);
    assert_eq!(run32(0xeeb4, 0x0a60, one, snan) & (V | IOC), V | IOC);
    // vcmpe.f32 s0, s1 signals for either NaN kind.
    assert_eq!(run32(0xeeb4, 0x0ae0, qnan, one) & (V | IOC), V | IOC);
    // vcmpe.f32 s0, #0 with a finite operand sets neither.
    assert_eq!(run32(0xeeb5, 0x0ac0, one, 0) & (V | IOC), 0);
    // The #0 forms follow the same rule, and a negative sNaN still signals.
    assert_eq!(run32(0xeeb5, 0x0a40, qnan, 0) & (V | IOC), V);
    assert_eq!(run32(0xeeb5, 0x0a40, snan | 0x8000_0000, 0) & (V | IOC), V | IOC);
    assert_eq!(run32(0xeeb5, 0x0ac0, qnan, 0) & (V | IOC), V | IOC);

    let run64 = |hw2: u16, a: u64, b: u64| {
        let code: Vec<u8> = [0xeeb4u16, hw2, 0xeef1, 0x0a10, 0x4770]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let abi = HostAbi::default();
        let mut vm =
            Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
        for (n, w) in [a as u32, (a >> 32) as u32, b as u32, (b >> 32) as u32]
            .iter()
            .enumerate()
        {
            vm.set_s(n as u8, f32::from_bits(*w));
        }
        vm.call(BASE).expect("run");
        vm.get_reg(0)
    };
    // vcmp.f64 d0, d1 and vcmpe.f64 d0, d1 follow the same rule.
    assert_eq!(
        run64(0x0b41, 0x7ff8_0000_0000_0000, 1.0f64.to_bits()) & (V | IOC),
        V
    );
    assert_eq!(
        run64(0x0b41, 0x7ff8_0000_0000_0001, 1.0f64.to_bits()) & (V | IOC),
        V
    );
    assert_eq!(
        run64(0x0b41, 0x7ff0_0000_0000_0001, 1.0f64.to_bits()) & (V | IOC),
        V | IOC
    );
    assert_eq!(
        run64(0x0bc1, 0x7ff8_0000_0000_0000, 1.0f64.to_bits()) & (V | IOC),
        V | IOC
    );
}

#[test]
fn fpscr_division_raises_dzc_and_ioc() {
    const IOC: u32 = 1;
    const DZC: u32 = 1 << 1;
    // vdiv.f32 s7, s0, s1; vmrs r0, fpscr; bx lr
    let run32 = |a: u32, b: u32| {
        let code: Vec<u8> = [0xeec0u16, 0x3a20, 0xeef1, 0x0a10, 0x4770]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let abi = HostAbi::default();
        let mut vm =
            Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
        vm.set_s(0, f32::from_bits(a));
        vm.set_s(1, f32::from_bits(b));
        vm.call(BASE).expect("run");
        vm.get_reg(0)
    };
    let one = 1.0f32.to_bits();
    let inf = f32::INFINITY.to_bits();
    assert_eq!(run32(one, 0) & (IOC | DZC), DZC);
    assert_eq!(run32(one | 0x8000_0000, 0x8000_0000) & (IOC | DZC), DZC);
    assert_eq!(run32(1, 0) & (IOC | DZC), DZC); // denormal dividend
    assert_eq!(run32(0, 0) & (IOC | DZC), IOC);
    assert_eq!(run32(inf, inf) & (IOC | DZC), IOC);
    assert_eq!(run32(inf, 0) & (IOC | DZC), 0);
    assert_eq!(run32(0x7fc0_0000, 0) & (IOC | DZC), 0); // quiet NaN
    assert_eq!(run32(one, 0x7f80_0001) & (IOC | DZC), IOC); // signaling NaN
    assert_eq!(run32(one, one) & (IOC | DZC), 0);

    // vdiv.f64 d2, d0, d1; vmrs r0, fpscr; bx lr
    let run64 = |a: u64, b: u64| {
        let code: Vec<u8> = [0xee80u16, 0x2b01, 0xeef1, 0x0a10, 0x4770]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let abi = HostAbi::default();
        let mut vm =
            Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
        for (n, w) in [a as u32, (a >> 32) as u32, b as u32, (b >> 32) as u32]
            .iter()
            .enumerate()
        {
            vm.set_s(n as u8, f32::from_bits(*w));
        }
        vm.call(BASE).expect("run");
        vm.get_reg(0)
    };
    let one = 1.0f64.to_bits();
    let inf = f64::INFINITY.to_bits();
    assert_eq!(run64(one, 0) & (IOC | DZC), DZC);
    assert_eq!(run64(0, 0) & (IOC | DZC), IOC);
    assert_eq!(run64(inf, inf) & (IOC | DZC), IOC);
    assert_eq!(run64(inf, 0) & (IOC | DZC), 0);
    assert_eq!(run64(0x7ff8_0000_0000_0000, 0) & (IOC | DZC), 0);
    assert_eq!(run64(one, 0x7ff0_0000_0000_0001) & (IOC | DZC), IOC);
    assert_eq!(run64(one, one) & (IOC | DZC), 0);
}

#[test]
fn fpscr_arithmetic_raises_ioc() {
    const IOC: u32 = 1;
    // vadd/vsub/vmul.f32 s7, s0, s1; vmrs r0, fpscr; bx lr
    let run32 = |hw1: u16, hw2: u16, a: u32, b: u32| {
        let code: Vec<u8> = [hw1, hw2, 0xeef1, 0x0a10, 0x4770]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let abi = HostAbi::default();
        let mut vm =
            Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
        vm.set_s(0, f32::from_bits(a));
        vm.set_s(1, f32::from_bits(b));
        vm.call(BASE).expect("run");
        vm.get_reg(0) & IOC
    };
    let one = 1.0f32.to_bits();
    let inf = f32::INFINITY.to_bits();
    let ninf = inf | 0x8000_0000;
    // vadd: opposite-sign infinities and sNaN signal; same-sign and qNaN do not.
    assert_eq!(run32(0xee70, 0x3a20, inf, ninf), IOC);
    assert_eq!(run32(0xee70, 0x3a20, inf, inf), 0);
    assert_eq!(run32(0xee70, 0x3a20, one, 0x7f80_0001), IOC);
    assert_eq!(run32(0xee70, 0x3a20, 0x7fc0_0000, one), 0);
    assert_eq!(run32(0xee70, 0x3a20, one, one), 0);
    // vsub: same-sign infinities signal; opposite-sign do not.
    assert_eq!(run32(0xee70, 0x3a60, inf, inf), IOC);
    assert_eq!(run32(0xee70, 0x3a60, ninf, ninf), IOC);
    assert_eq!(run32(0xee70, 0x3a60, inf, ninf), 0);
    // vmul: zero times infinity signals either way; sNaN signals; qNaN does not.
    assert_eq!(run32(0xee60, 0x3a20, 0, inf), IOC);
    assert_eq!(run32(0xee60, 0x3a20, ninf, 0x8000_0000), IOC);
    assert_eq!(run32(0xee60, 0x3a20, 0x7f80_0001, one), IOC);
    assert_eq!(run32(0xee60, 0x3a20, 0x7fc0_0000, 0), 0);
    assert_eq!(run32(0xee60, 0x3a20, one, one), 0);

    // vadd/vsub/vmul.f64 d2, d0, d1; vmrs r0, fpscr; bx lr
    let run64 = |hw1: u16, hw2: u16, a: u64, b: u64| {
        let code: Vec<u8> = [hw1, hw2, 0xeef1, 0x0a10, 0x4770]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let abi = HostAbi::default();
        let mut vm =
            Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
        for (n, w) in [a as u32, (a >> 32) as u32, b as u32, (b >> 32) as u32]
            .iter()
            .enumerate()
        {
            vm.set_s(n as u8, f32::from_bits(*w));
        }
        vm.call(BASE).expect("run");
        vm.get_reg(0) & IOC
    };
    let one = 1.0f64.to_bits();
    let inf = f64::INFINITY.to_bits();
    let ninf = inf | 0x8000_0000_0000_0000;
    assert_eq!(run64(0xee30, 0x2b01, inf, ninf), IOC);
    assert_eq!(run64(0xee30, 0x2b01, inf, inf), 0);
    assert_eq!(run64(0xee30, 0x2b41, inf, inf), IOC);
    assert_eq!(run64(0xee30, 0x2b41, inf, ninf), 0);
    assert_eq!(run64(0xee20, 0x2b01, 0, inf), IOC);
    assert_eq!(run64(0xee20, 0x2b01, one, 0x7ff0_0000_0000_0001), IOC);
    assert_eq!(run64(0xee20, 0x2b01, 0x7ff8_0000_0000_0000, 0), 0);
    assert_eq!(run64(0xee30, 0x2b01, one, one), 0);
}

#[test]
fn fpscr_mul_acc_and_sqrt_raise_ioc() {
    const IOC: u32 = 1;
    // vmla family/vnmul.f32 s7, s0, s1 and vsqrt.f32 s7, s0; vmrs r0, fpscr; bx lr
    let run32 = |hw1: u16, hw2: u16, acc: u32, a: u32, b: u32| {
        let code: Vec<u8> = [hw1, hw2, 0xeef1, 0x0a10, 0x4770]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let abi = HostAbi::default();
        let mut vm =
            Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
        vm.set_s(7, f32::from_bits(acc));
        vm.set_s(0, f32::from_bits(a));
        vm.set_s(1, f32::from_bits(b));
        vm.call(BASE).expect("run");
        vm.get_reg(0) & IOC
    };
    let one = 1.0f32.to_bits();
    let inf = f32::INFINITY.to_bits();
    let ninf = inf | 0x8000_0000;
    // vmla: accumulator and product infinities signal only with opposite signs.
    assert_eq!(run32(0xee40, 0x3a20, inf, one, ninf), IOC);
    assert_eq!(run32(0xee40, 0x3a20, inf, one, inf), 0);
    assert_eq!(run32(0xee40, 0x3a20, one, 0, inf), IOC);
    assert_eq!(run32(0xee40, 0x3a20, 0x7f80_0001, one, one), IOC);
    assert_eq!(run32(0xee40, 0x3a20, 0x7fc0_0000, one, inf), 0);
    // vmls subtracts the product; vnmla negates both terms; vnmls negates
    // only the accumulator.
    assert_eq!(run32(0xee40, 0x3a60, inf, one, inf), IOC);
    assert_eq!(run32(0xee40, 0x3a60, inf, one, ninf), 0);
    assert_eq!(run32(0xee50, 0x3a60, inf, one, inf), 0);
    assert_eq!(run32(0xee50, 0x3a60, inf, one, ninf), IOC);
    assert_eq!(run32(0xee50, 0x3a20, inf, one, inf), IOC);
    assert_eq!(run32(0xee50, 0x3a20, ninf, one, inf), 0);
    // vnmul follows vmul invalid rules.
    assert_eq!(run32(0xee60, 0x3a60, one, 0, inf), IOC);
    assert_eq!(run32(0xee60, 0x3a60, one, 0x7fc0_0000, 0), 0);
    assert_eq!(run32(0xee60, 0x3a60, one, one, 0x7f80_0001), IOC);
    assert_eq!(run32(0xee60, 0x3a60, one, one, one), 0);
    // vsqrt: negative nonzero signals; -0 and quiet NaN do not.
    assert_eq!(run32(0xeef1, 0x3ac0, one, one | 0x8000_0000, 0), IOC);
    assert_eq!(run32(0xeef1, 0x3ac0, one, ninf, 0), IOC);
    assert_eq!(run32(0xeef1, 0x3ac0, one, 0x8000_0000, 0), 0);
    assert_eq!(run32(0xeef1, 0x3ac0, one, 0xffc0_0000, 0), 0);
    assert_eq!(run32(0xeef1, 0x3ac0, one, 0x7f80_0001, 0), IOC);
    assert_eq!(run32(0xeef1, 0x3ac0, one, one, 0), 0);

    // vmla family/vnmul.f64 d2, d0, d1 and vsqrt.f64 d2, d0; vmrs r0, fpscr; bx lr
    let run64 = |hw1: u16, hw2: u16, acc: u64, a: u64, b: u64| {
        let code: Vec<u8> = [hw1, hw2, 0xeef1, 0x0a10, 0x4770]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let abi = HostAbi::default();
        let mut vm =
            Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
        for (n, w) in [
            a as u32,
            (a >> 32) as u32,
            b as u32,
            (b >> 32) as u32,
            acc as u32,
            (acc >> 32) as u32,
        ]
        .iter()
        .enumerate()
        {
            vm.set_s(n as u8, f32::from_bits(*w));
        }
        vm.call(BASE).expect("run");
        vm.get_reg(0) & IOC
    };
    let one = 1.0f64.to_bits();
    let inf = f64::INFINITY.to_bits();
    let ninf = inf | 0x8000_0000_0000_0000;
    assert_eq!(run64(0xee00, 0x2b01, inf, one, ninf), IOC);
    assert_eq!(run64(0xee00, 0x2b01, inf, one, inf), 0);
    assert_eq!(run64(0xee10, 0x2b01, inf, one, inf), IOC);
    assert_eq!(run64(0xee00, 0x2b01, one, 0, inf), IOC);
    assert_eq!(run64(0xee00, 0x2b01, 0x7ff8_0000_0000_0000, one, inf), 0);
    assert_eq!(run64(0xee20, 0x2b41, one, 0, inf), IOC);
    assert_eq!(run64(0xee20, 0x2b41, one, one, 0x7ff0_0000_0000_0001), IOC);
    assert_eq!(run64(0xeeb1, 0x2bc0, one, one | 0x8000_0000_0000_0000, 0), IOC);
    assert_eq!(run64(0xeeb1, 0x2bc0, one, 0x8000_0000_0000_0000, 0), 0);
    assert_eq!(run64(0xeeb1, 0x2bc0, one, 0xfff8_0000_0000_0000, 0), 0);
    assert_eq!(run64(0xeeb1, 0x2bc0, one, 0x7ff0_0000_0000_0001, 0), IOC);
}

#[test]
fn fpscr_conversions_raise_ioc() {
    const IOC: u32 = 1;
    // vcvt forms into s7/d2 from s0/d0; vmrs r0, fpscr; bx lr
    let run32 = |hw1: u16, hw2: u16, a: u32| {
        let code: Vec<u8> = [hw1, hw2, 0xeef1, 0x0a10, 0x4770]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let abi = HostAbi::default();
        let mut vm =
            Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
        vm.set_s(0, f32::from_bits(a));
        vm.call(BASE).expect("run");
        vm.get_reg(0) & IOC
    };
    let one = 1.0f32.to_bits();
    let inf = f32::INFINITY.to_bits();
    // vcvt.s32.f32 / vcvt.u32.f32: any NaN or infinity signals; finite does not.
    assert_eq!(run32(0xeefd, 0x3ac0, 0x7fc0_0000), IOC);
    assert_eq!(run32(0xeefd, 0x3ac0, 0x7f80_0001), IOC);
    assert_eq!(run32(0xeefc, 0x3ac0, inf), IOC);
    assert_eq!(run32(0xeefd, 0x3ac0, inf | 0x8000_0000), IOC);
    assert_eq!(run32(0xeefd, 0x3ac0, one), 0);
    // Finite overflow signals; the truncating boundary values do not.
    assert_eq!(run32(0xeefd, 0x3ac0, 2_147_483_648.0f32.to_bits()), IOC);
    assert_eq!(run32(0xeefd, 0x3ac0, 0x4eff_ffff), 0);
    assert_eq!(run32(0xeefd, 0x3ac0, (-2_147_483_648.0f32).to_bits()), 0);
    assert_eq!(run32(0xeefd, 0x3ac0, 0xcf00_0001), IOC);
    assert_eq!(run32(0xeefc, 0x3ac0, 4_294_967_296.0f32.to_bits()), IOC);
    assert_eq!(run32(0xeefc, 0x3ac0, 0x4f7f_ffff), 0);
    assert_eq!(run32(0xeefc, 0x3ac0, (-1.0f32).to_bits()), IOC);
    assert_eq!(run32(0xeefc, 0x3ac0, (-0.5f32).to_bits()), 0);
    // vcvt.f64.f32: only a signaling NaN signals.
    assert_eq!(run32(0xeeb7, 0x2ac0, 0x7f80_0001), IOC);
    assert_eq!(run32(0xeeb7, 0x2ac0, 0x7fc0_0000), 0);
    assert_eq!(run32(0xeeb7, 0x2ac0, inf), 0);
    assert_eq!(run32(0xeeb7, 0x2ac0, one), 0);

    let run64 = |hw1: u16, hw2: u16, a: u64| {
        let code: Vec<u8> = [hw1, hw2, 0xeef1, 0x0a10, 0x4770]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let abi = HostAbi::default();
        let mut vm =
            Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
        vm.set_s(0, f32::from_bits(a as u32));
        vm.set_s(1, f32::from_bits((a >> 32) as u32));
        vm.call(BASE).expect("run");
        vm.get_reg(0) & IOC
    };
    let one = 1.0f64.to_bits();
    let inf = f64::INFINITY.to_bits();
    // vcvt.s32.f64 / vcvt.u32.f64: any NaN or infinity signals; finite does not.
    assert_eq!(run64(0xeefd, 0x3bc0, 0x7ff8_0000_0000_0000), IOC);
    assert_eq!(run64(0xeefc, 0x3bc0, inf), IOC);
    assert_eq!(run64(0xeefd, 0x3bc0, one), 0);
    // Finite overflow signals; fractions truncating into range do not.
    assert_eq!(run64(0xeefd, 0x3bc0, 2_147_483_648.0f64.to_bits()), IOC);
    assert_eq!(run64(0xeefd, 0x3bc0, (-2_147_483_648.5f64).to_bits()), 0);
    assert_eq!(run64(0xeefd, 0x3bc0, (-2_147_483_649.0f64).to_bits()), IOC);
    assert_eq!(run64(0xeefc, 0x3bc0, 4_294_967_296.0f64.to_bits()), IOC);
    assert_eq!(run64(0xeefc, 0x3bc0, 4_294_967_295.5f64.to_bits()), 0);
    assert_eq!(run64(0xeefc, 0x3bc0, (-1.0f64).to_bits()), IOC);
    assert_eq!(run64(0xeefc, 0x3bc0, (-0.5f64).to_bits()), 0);
    // vcvt.f32.f64: only a signaling NaN signals.
    assert_eq!(run64(0xeef7, 0x3bc0, 0x7ff0_0000_0000_0001), IOC);
    assert_eq!(run64(0xeef7, 0x3bc0, 0x7ff8_0000_0000_0000), 0);
    assert_eq!(run64(0xeef7, 0x3bc0, inf), 0);
    assert_eq!(run64(0xeef7, 0x3bc0, one), 0);
}

#[test]
fn fpscr_conversions_raise_ixc() {
    const IOC: u32 = 1;
    const OFC: u32 = 1 << 2;
    const UFC: u32 = 1 << 3;
    const IXC: u32 = 1 << 4;
    // vcvt forms into s7/d2 from s0/d0; vmrs r0, fpscr; bx lr
    let run32 = |hw1: u16, hw2: u16, a: u32| {
        let code: Vec<u8> = [hw1, hw2, 0xeef1, 0x0a10, 0x4770]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let abi = HostAbi::default();
        let mut vm =
            Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
        vm.set_s(0, f32::from_bits(a));
        vm.call(BASE).expect("run");
        vm.get_reg(0) & (IOC | IXC)
    };
    // vcvt.{s,u}32.f32: a discarded fraction is inexact; invalid is not.
    assert_eq!(run32(0xeefd, 0x3ac0, 1.5f32.to_bits()), IXC);
    assert_eq!(run32(0xeefd, 0x3ac0, (-0.5f32).to_bits()), IXC);
    assert_eq!(run32(0xeefd, 0x3ac0, 1.0f32.to_bits()), 0);
    assert_eq!(run32(0xeefd, 0x3ac0, 2_147_483_648.0f32.to_bits()), IOC);
    assert_eq!(run32(0xeefd, 0x3ac0, 0x7fc0_0000), IOC);
    assert_eq!(run32(0xeefc, 0x3ac0, (-0.5f32).to_bits()), IXC);
    assert_eq!(run32(0xeefc, 0x3ac0, (-1.0f32).to_bits()), IOC);
    // vcvt.f32.{s,u}32: an integer past f32 precision rounds inexactly.
    assert_eq!(run32(0xeef8, 0x3ac0, 16_777_217), IXC);
    assert_eq!(run32(0xeef8, 0x3ac0, 16_777_216), 0);
    assert_eq!(run32(0xeef8, 0x3a40, u32::MAX), IXC);
    assert_eq!(run32(0xeef8, 0x3a40, 1), 0);
    // vcvt.f64.f32 widening is exact.
    assert_eq!(run32(0xeeb7, 0x2ac0, 1.1f32.to_bits()), 0);

    let run64 = |hw1: u16, hw2: u16, a: u64| {
        let code: Vec<u8> = [hw1, hw2, 0xeef1, 0x0a10, 0x4770]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let abi = HostAbi::default();
        let mut vm =
            Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
        vm.set_s(0, f32::from_bits(a as u32));
        vm.set_s(1, f32::from_bits((a >> 32) as u32));
        vm.call(BASE).expect("run");
        vm.get_reg(0) & (IOC | OFC | UFC | IXC)
    };
    // vcvt.{s,u}32.f64: a discarded fraction is inexact; invalid is not.
    assert_eq!(run64(0xeefd, 0x3bc0, 1.5f64.to_bits()), IXC);
    assert_eq!(run64(0xeefd, 0x3bc0, (-2_147_483_648.5f64).to_bits()), IXC);
    assert_eq!(run64(0xeefd, 0x3bc0, 2_147_483_648.0f64.to_bits()), IOC);
    assert_eq!(run64(0xeefc, 0x3bc0, 4_294_967_295.5f64.to_bits()), IXC);
    assert_eq!(run64(0xeefc, 0x3bc0, (-1.0f64).to_bits()), IOC);
    // vcvt.f32.f64: rounding is inexact; overflow and underflow add OFC/UFC.
    assert_eq!(run64(0xeef7, 0x3bc0, 1.1f64.to_bits()), IXC);
    assert_eq!(run64(0xeef7, 0x3bc0, 1.5f64.to_bits()), 0);
    assert_eq!(run64(0xeef7, 0x3bc0, 1e300f64.to_bits()), OFC | IXC);
    assert_eq!(run64(0xeef7, 0x3bc0, (-1e300f64).to_bits()), OFC | IXC);
    assert_eq!(run64(0xeef7, 0x3bc0, f64::INFINITY.to_bits()), 0);
    assert_eq!(run64(0xeef7, 0x3bc0, (f32::MAX as f64).to_bits()), 0);
    // Above f32::MAX but rounding back to it is inexact, not overflow.
    assert_eq!(
        run64(0xeef7, 0x3bc0, ((f32::MAX as f64) + 1e30).to_bits()),
        IXC
    );
    assert_eq!(run64(0xeef7, 0x3bc0, 1e-50f64.to_bits()), UFC | IXC);
    assert_eq!(run64(0xeef7, 0x3bc0, (-1e-50f64).to_bits()), UFC | IXC);
    // Tiny before rounding, even when it rounds up to the minimum normal.
    let below_min_normal = (f32::MIN_POSITIVE as f64) * (1.0 - f64::EPSILON);
    assert_eq!(run64(0xeef7, 0x3bc0, below_min_normal.to_bits()), UFC | IXC);
    // Exact tiny results do not underflow.
    assert_eq!(
        run64(0xeef7, 0x3bc0, (f32::from_bits(1) as f64).to_bits()),
        0
    );
    assert_eq!(
        run64(
            0xeef7,
            0x3bc0,
            (f32::from_bits(0x007f_ffff) as f64).to_bits()
        ),
        0
    );
    assert_eq!(
        run64(0xeef7, 0x3bc0, (f32::MIN_POSITIVE as f64).to_bits()),
        0
    );
    assert_eq!(run64(0xeef7, 0x3bc0, 0x7ff8_0000_0000_0000), 0);
    assert_eq!(run64(0xeef7, 0x3bc0, 0x7ff0_0000_0000_0001), IOC);
}

#[test]
fn fpscr_arithmetic_overflow_raises_ofc_and_ixc() {
    const IOC: u32 = 1;
    const DZC: u32 = 1 << 1;
    const OFC: u32 = 1 << 2;
    const IXC: u32 = 1 << 4;
    const MASK: u32 = IOC | DZC | OFC | IXC;
    // vadd/vsub/vmul/vdiv/vnmul.f32 s7, s0, s1; vmrs r0, fpscr; bx lr
    let run32 = |hw1: u16, hw2: u16, a: u32, b: u32| {
        let code: Vec<u8> = [hw1, hw2, 0xeef1, 0x0a10, 0x4770]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let abi = HostAbi::default();
        let mut vm =
            Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
        vm.set_s(0, f32::from_bits(a));
        vm.set_s(1, f32::from_bits(b));
        vm.call(BASE).expect("run");
        vm.get_reg(0) & MASK
    };
    let max = f32::MAX.to_bits();
    let nmax = max | 0x8000_0000;
    let one = 1.0f32.to_bits();
    let two = 2.0f32.to_bits();
    let half = 0.5f32.to_bits();
    let inf = f32::INFINITY.to_bits();
    let ninf = inf | 0x8000_0000;
    // Finite operands overflowing to infinity raise OFC with IXC.
    assert_eq!(run32(0xee70, 0x3a20, max, max), OFC | IXC); // vadd
    assert_eq!(run32(0xee70, 0x3a20, nmax, nmax), OFC | IXC);
    assert_eq!(run32(0xee70, 0x3a60, max, nmax), OFC | IXC); // vsub
    assert_eq!(run32(0xee60, 0x3a20, max, two), OFC | IXC); // vmul
    assert_eq!(run32(0xee60, 0x3a60, max, two), OFC | IXC); // vnmul
    assert_eq!(run32(0xeec0, 0x3a20, max, half), OFC | IXC); // vdiv
    // An infinite result from an infinite operand is not overflow.
    assert_eq!(run32(0xee70, 0x3a20, inf, one), 0);
    assert_eq!(run32(0xee60, 0x3a20, inf, two), 0);
    assert_eq!(run32(0xeec0, 0x3a20, inf, one), 0);
    // Invalid and divide-by-zero results raise only their own flag.
    assert_eq!(run32(0xee70, 0x3a20, inf, ninf), IOC);
    assert_eq!(run32(0xee60, 0x3a20, 0, inf), IOC);
    assert_eq!(run32(0xeec0, 0x3a20, one, 0), DZC);
    assert_eq!(run32(0xee70, 0x3a20, 0x7f80_0001, one), IOC); // sNaN
    assert_eq!(run32(0xee70, 0x3a20, 0x7fc0_0000, one), 0); // qNaN
    // Finite results at the range edge raise nothing here.
    assert_eq!(run32(0xee70, 0x3a20, max, 0), 0);
    assert_eq!(run32(0xee60, 0x3a20, max, one), 0);
    assert_eq!(run32(0xeec0, 0x3a20, max, one), 0);

    // vadd/vsub/vmul/vdiv/vnmul.f64 d2, d0, d1; vmrs r0, fpscr; bx lr
    let run64 = |hw1: u16, hw2: u16, a: u64, b: u64| {
        let code: Vec<u8> = [hw1, hw2, 0xeef1, 0x0a10, 0x4770]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let abi = HostAbi::default();
        let mut vm =
            Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
        for (n, w) in [a as u32, (a >> 32) as u32, b as u32, (b >> 32) as u32]
            .iter()
            .enumerate()
        {
            vm.set_s(n as u8, f32::from_bits(*w));
        }
        vm.call(BASE).expect("run");
        vm.get_reg(0) & MASK
    };
    let max = f64::MAX.to_bits();
    let nmax = max | 0x8000_0000_0000_0000;
    let one = 1.0f64.to_bits();
    let two = 2.0f64.to_bits();
    let half = 0.5f64.to_bits();
    let inf = f64::INFINITY.to_bits();
    let ninf = inf | 0x8000_0000_0000_0000;
    assert_eq!(run64(0xee30, 0x2b01, max, max), OFC | IXC); // vadd
    assert_eq!(run64(0xee30, 0x2b01, nmax, nmax), OFC | IXC);
    assert_eq!(run64(0xee30, 0x2b41, max, nmax), OFC | IXC); // vsub
    assert_eq!(run64(0xee20, 0x2b01, max, two), OFC | IXC); // vmul
    assert_eq!(run64(0xee20, 0x2b41, max, two), OFC | IXC); // vnmul
    assert_eq!(run64(0xee80, 0x2b01, max, half), OFC | IXC); // vdiv
    assert_eq!(run64(0xee30, 0x2b01, inf, one), 0);
    assert_eq!(run64(0xee20, 0x2b01, inf, two), 0);
    assert_eq!(run64(0xee80, 0x2b01, inf, one), 0);
    assert_eq!(run64(0xee30, 0x2b01, inf, ninf), IOC);
    assert_eq!(run64(0xee20, 0x2b01, 0, inf), IOC);
    assert_eq!(run64(0xee80, 0x2b01, one, 0), DZC);
    assert_eq!(run64(0xee30, 0x2b01, 0x7ff0_0000_0000_0001, one), IOC);
    assert_eq!(run64(0xee30, 0x2b01, 0x7ff8_0000_0000_0000, one), 0);
    assert_eq!(run64(0xee30, 0x2b01, max, 0), 0);
    assert_eq!(run64(0xee20, 0x2b01, max, one), 0);
    assert_eq!(run64(0xee80, 0x2b01, max, one), 0);
}

#[test]
fn fpscr_mul_acc_overflow_raises_ofc_ixc_and_ioc() {
    const IOC: u32 = 1;
    const OFC: u32 = 1 << 2;
    const IXC: u32 = 1 << 4;
    const MASK: u32 = IOC | OFC | IXC;
    // vmla family.f32 s7, s0, s1; vmrs r0, fpscr; bx lr
    let run32 = |hw1: u16, hw2: u16, acc: u32, a: u32, b: u32| {
        let code: Vec<u8> = [hw1, hw2, 0xeef1, 0x0a10, 0x4770]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let abi = HostAbi::default();
        let mut vm =
            Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
        vm.set_s(7, f32::from_bits(acc));
        vm.set_s(0, f32::from_bits(a));
        vm.set_s(1, f32::from_bits(b));
        vm.call(BASE).expect("run");
        vm.get_reg(0) & MASK
    };
    let max = f32::MAX.to_bits();
    let nmax = max | 0x8000_0000;
    let one = 1.0f32.to_bits();
    let two = 2.0f32.to_bits();
    let inf = f32::INFINITY.to_bits();
    let ninf = inf | 0x8000_0000;
    // A finite product overflowing to infinity raises OFC with IXC.
    assert_eq!(run32(0xee40, 0x3a20, one, max, two), OFC | IXC); // vmla
    // Against an opposite-sign infinite accumulator it also raises IOC.
    assert_eq!(run32(0xee40, 0x3a20, ninf, max, two), IOC | OFC | IXC);
    assert_eq!(run32(0xee40, 0x3a20, inf, max, two), OFC | IXC);
    assert_eq!(run32(0xee40, 0x3a60, inf, max, two), IOC | OFC | IXC); // vmls
    // A finite accumulator and product whose sum overflows raises OFC/IXC.
    assert_eq!(run32(0xee40, 0x3a20, max, one, max), OFC | IXC);
    assert_eq!(run32(0xee40, 0x3a60, max, one, nmax), OFC | IXC); // vmls
    assert_eq!(run32(0xee50, 0x3a60, nmax, one, nmax), OFC | IXC); // vnmla
    assert_eq!(run32(0xee50, 0x3a20, nmax, one, max), OFC | IXC); // vnmls
    // An infinite product from an infinite operand is not overflow.
    assert_eq!(run32(0xee40, 0x3a20, one, inf, two), 0);
    assert_eq!(run32(0xee40, 0x3a20, inf, one, one), 0);
    // Invalid product and signaling accumulator keep their IOC.
    assert_eq!(run32(0xee40, 0x3a20, one, 0, inf), IOC);
    assert_eq!(run32(0xee40, 0x3a20, 0x7f80_0001, max, two), IOC | OFC | IXC);
    assert_eq!(run32(0xee40, 0x3a20, 0x7fc0_0000, max, two), OFC | IXC);

    // vmla/vmls.f64 d2, d0, d1; vmrs r0, fpscr; bx lr
    let run64 = |hw1: u16, hw2: u16, acc: u64, a: u64, b: u64| {
        let code: Vec<u8> = [hw1, hw2, 0xeef1, 0x0a10, 0x4770]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let abi = HostAbi::default();
        let mut vm =
            Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
        for (n, w) in [
            a as u32,
            (a >> 32) as u32,
            b as u32,
            (b >> 32) as u32,
            acc as u32,
            (acc >> 32) as u32,
        ]
        .iter()
        .enumerate()
        {
            vm.set_s(n as u8, f32::from_bits(*w));
        }
        vm.call(BASE).expect("run");
        vm.get_reg(0) & MASK
    };
    let max = f64::MAX.to_bits();
    let nmax = max | 0x8000_0000_0000_0000;
    let one = 1.0f64.to_bits();
    let two = 2.0f64.to_bits();
    let inf = f64::INFINITY.to_bits();
    let ninf = inf | 0x8000_0000_0000_0000;
    assert_eq!(run64(0xee00, 0x2b01, one, max, two), OFC | IXC); // vmla
    assert_eq!(run64(0xee00, 0x2b01, ninf, max, two), IOC | OFC | IXC);
    assert_eq!(run64(0xee00, 0x2b01, inf, max, two), OFC | IXC);
    assert_eq!(run64(0xee00, 0x2b01, max, one, max), OFC | IXC);
    assert_eq!(run64(0xee10, 0x2b01, max, one, nmax), OFC | IXC); // vmls
    assert_eq!(run64(0xee00, 0x2b01, one, inf, two), 0);
    assert_eq!(run64(0xee00, 0x2b01, inf, one, one), 0);
    assert_eq!(run64(0xee00, 0x2b01, one, 0, inf), IOC);
}

#[test]
fn fpscr_mul_inexact_raises_ixc() {
    const IOC: u32 = 1;
    const OFC: u32 = 1 << 2;
    const UFC: u32 = 1 << 3;
    const IXC: u32 = 1 << 4;
    const MASK: u32 = IOC | OFC | UFC | IXC;
    // vmul/vnmul.f32 s7, s0, s1; vmrs r0, fpscr; bx lr
    let run32 = |hw2: u16, a: u32, b: u32| {
        let code: Vec<u8> = [0xee60, hw2, 0xeef1, 0x0a10, 0x4770]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let abi = HostAbi::default();
        let mut vm =
            Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
        vm.set_s(0, f32::from_bits(a));
        vm.set_s(1, f32::from_bits(b));
        vm.call(BASE).expect("run");
        vm.get_reg(0) & MASK
    };
    let one = 1.0f32.to_bits();
    let inf = f32::INFINITY.to_bits();
    // An inexact product raises IXC; an exact one raises nothing.
    assert_eq!(run32(0x3a20, 1.1f32.to_bits(), 1.1f32.to_bits()), IXC);
    assert_eq!(run32(0x3a60, 1.1f32.to_bits(), 1.1f32.to_bits()), IXC); // vnmul
    assert_eq!(run32(0x3a20, (-1.1f32).to_bits(), 1.1f32.to_bits()), IXC);
    assert_eq!(run32(0x3a20, 1.5f32.to_bits(), 1.5f32.to_bits()), 0);
    assert_eq!(run32(0x3a20, 0, 1.1f32.to_bits()), 0);
    // A subnormal result rounded from 1.5 ulp is tiny and inexact.
    assert_eq!(run32(0x3a20, 1, 1.5f32.to_bits()), UFC | IXC);
    assert_eq!(run32(0x3a60, 1, 0.5f32.to_bits()), UFC | IXC); // vnmul to zero
    // An exact tiny product does not underflow.
    assert_eq!(run32(0x3a20, 2, 0.5f32.to_bits()), 0);
    assert_eq!(run32(0x3a20, 2f32.powi(-126).to_bits(), 0.5f32.to_bits()), 0);
    // Rounding up to the minimum normal underflows only when the exact
    // product is below it, not when it is above it.
    let above_min = (f32::MIN_POSITIVE * (1.0 + f32::EPSILON)).to_bits();
    assert_eq!(run32(0x3a20, above_min, (1.0 - 2f32.powi(-23)).to_bits()), UFC | IXC);
    assert_eq!(run32(0x3a20, above_min, (1.0 - 2f32.powi(-24)).to_bits()), IXC);
    assert_eq!(run32(0x3a20, f32::MIN_POSITIVE.to_bits(), one), 0);
    // Overflow, invalid, and NaN cases keep only their own flags.
    assert_eq!(
        run32(0x3a20, f32::MAX.to_bits(), 2.0f32.to_bits()),
        OFC | IXC
    );
    assert_eq!(run32(0x3a20, inf, one), 0);
    assert_eq!(run32(0x3a20, 0, inf), IOC);
    assert_eq!(run32(0x3a20, 0x7f80_0001, one), IOC); // sNaN
    assert_eq!(run32(0x3a20, 0x7fc0_0000, one), 0); // qNaN

    // vmul/vnmul.f64 d2, d0, d1; vmrs r0, fpscr; bx lr
    let run64 = |hw2: u16, a: u64, b: u64| {
        let code: Vec<u8> = [0xee20, hw2, 0xeef1, 0x0a10, 0x4770]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let abi = HostAbi::default();
        let mut vm =
            Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
        for (n, w) in [a as u32, (a >> 32) as u32, b as u32, (b >> 32) as u32]
            .iter()
            .enumerate()
        {
            vm.set_s(n as u8, f32::from_bits(*w));
        }
        vm.call(BASE).expect("run");
        vm.get_reg(0) & MASK
    };
    let one = 1.0f64.to_bits();
    let inf = f64::INFINITY.to_bits();
    assert_eq!(run64(0x2b01, 1.1f64.to_bits(), 1.1f64.to_bits()), IXC);
    assert_eq!(run64(0x2b41, 1.1f64.to_bits(), 1.1f64.to_bits()), IXC); // vnmul
    // Same-register operands (squaring) take the same path.
    assert_eq!(run64(0x2b00, 1.1f64.to_bits(), 1.1f64.to_bits()), IXC);
    assert_eq!(run64(0x2b40, 1.1f64.to_bits(), 1.1f64.to_bits()), IXC);
    assert_eq!(run64(0x2b01, (-1.1f64).to_bits(), 1.1f64.to_bits()), IXC);
    assert_eq!(run64(0x2b01, 1.5f64.to_bits(), 1.5f64.to_bits()), 0);
    // (1 + 2^-26)^2 fits in 53 bits; (1 + 2^-27)^2 does not.
    let edge = (1.0 + 2f64.powi(-26)).to_bits();
    assert_eq!(run64(0x2b01, edge, edge), 0);
    let past = (1.0 + 2f64.powi(-27)).to_bits();
    assert_eq!(run64(0x2b01, past, past), IXC);
    assert_eq!(run64(0x2b01, 0, 1.1f64.to_bits()), 0);
    // A large operand scaled by a power of two stays exact or inexact by mantissa.
    assert_eq!(run64(0x2b01, f64::MAX.to_bits(), 0.5f64.to_bits()), 0);
    let big = ((1.0 + 2f64.powi(-27)) * 2f64.powi(500)).to_bits();
    let small = ((1.0 + 2f64.powi(-27)) * 2f64.powi(-500)).to_bits();
    assert_eq!(run64(0x2b01, big, small), IXC);
    // Subnormal operands and results: granularity loss is inexact even when
    // the significand product fits, and exact subnormal products are silent.
    let half = 0.5f64.to_bits();
    assert_eq!(run64(0x2b01, 1, half), UFC | IXC); // underflows to zero
    assert_eq!(run64(0x2b41, 1, half), UFC | IXC); // vnmul
    assert_eq!(run64(0x2b01, 1 | 0x8000_0000_0000_0000, half), UFC | IXC);
    assert_eq!(run64(0x2b01, 1, 1.5f64.to_bits()), UFC | IXC); // 1.5 ulp rounds up
    assert_eq!(run64(0x2b01, 3, half), UFC | IXC);
    assert_eq!(run64(0x2b01, 0x000f_ffff_ffff_ffff, 1.5f64.to_bits()), IXC); // exact above minimum normal
    assert_eq!(run64(0x2b01, 0x000f_ffff_ffff_ffff, 2.0f64.to_bits()), 0);
    assert_eq!(run64(0x2b01, 1 << 51, 3.0f64.to_bits()), 0);
    let tiny = 2f64.powi(-537).to_bits();
    assert_eq!(run64(0x2b01, tiny, tiny), 0); // exact subnormal product
    let min_normal = 2f64.powi(-1022).to_bits();
    assert_eq!(run64(0x2b01, min_normal, half), 0);
    assert_eq!(run64(0x2b01, min_normal, 1.5f64.to_bits()), 0);
    // Rounding up to the minimum normal underflows only when the exact
    // product is below it, not when it is above it.
    let above_min = (f64::MIN_POSITIVE * (1.0 + f64::EPSILON)).to_bits();
    assert_eq!(run64(0x2b01, above_min, (1.0 - 2f64.powi(-52)).to_bits()), UFC | IXC);
    assert_eq!(run64(0x2b01, above_min, (1.0 - 2f64.powi(-53)).to_bits()), IXC);
    // The boundary test is sign-symmetric: a negative product above the
    // minimum normal in magnitude rounds to it without underflowing.
    let nabove_min = above_min | 0x8000_0000_0000_0000;
    assert_eq!(run64(0x2b01, nabove_min, (1.0 - 2f64.powi(-52)).to_bits()), UFC | IXC);
    assert_eq!(run64(0x2b01, nabove_min, (1.0 - 2f64.powi(-53)).to_bits()), IXC);
    assert_eq!(run64(0x2b01, above_min, (-(1.0 - 2f64.powi(-52))).to_bits()), UFC | IXC);
    assert_eq!(run64(0x2b41, nabove_min, (1.0 - 2f64.powi(-53)).to_bits()), IXC); // vnmul flips the sign
    assert_eq!(run64(0x2b01, min_normal, one), 0);
    let coarse = ((1.0 + 2f64.powi(-52)) * 2f64.powi(-500)).to_bits();
    assert_eq!(run64(0x2b01, coarse, 2f64.powi(-600).to_bits()), UFC | IXC);
    assert_eq!(
        run64(0x2b01, f64::MAX.to_bits(), 2.0f64.to_bits()),
        OFC | IXC
    );
    assert_eq!(run64(0x2b01, inf, one), 0);
    assert_eq!(run64(0x2b01, 0, inf), IOC);
    assert_eq!(run64(0x2b01, 0x7ff0_0000_0000_0001, one), IOC); // sNaN
    assert_eq!(run64(0x2b01, 0x7ff8_0000_0000_0000, one), 0); // qNaN
}

#[test]
fn fpscr_add_sub_inexact_raises_ixc() {
    const IOC: u32 = 1;
    const OFC: u32 = 1 << 2;
    const UFC: u32 = 1 << 3;
    const IXC: u32 = 1 << 4;
    const MASK: u32 = IOC | OFC | UFC | IXC;
    // vadd/vsub.f32 s7, s0, s1; vmrs r0, fpscr; bx lr
    let run32 = |hw2: u16, a: u32, b: u32| {
        let code: Vec<u8> = [0xee70, hw2, 0xeef1, 0x0a10, 0x4770]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let abi = HostAbi::default();
        let mut vm =
            Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
        vm.set_s(0, f32::from_bits(a));
        vm.set_s(1, f32::from_bits(b));
        vm.call(BASE).expect("run");
        vm.get_reg(0) & MASK
    };
    let one = 1.0f32.to_bits();
    let inf = f32::INFINITY.to_bits();
    // 1 + 2^-24 is a tie that rounds back to 1; 1 + 2^-23 is exact.
    assert_eq!(run32(0x3a20, one, 2f32.powi(-24).to_bits()), IXC);
    assert_eq!(run32(0x3a20, one, 2f32.powi(-23).to_bits()), 0);
    // A tiny operand lost entirely is still inexact, either operation.
    assert_eq!(run32(0x3a20, one, 1), IXC);
    assert_eq!(run32(0x3a60, one, 1), IXC);
    assert_eq!(run32(0x3a60, one, 2f32.powi(-24).to_bits()), 0); // exact below 1
    assert_eq!(run32(0x3a60, one, 2f32.powi(-25).to_bits()), IXC);
    assert_eq!(run32(0x3a60, 1.5f32.to_bits(), 0.5f32.to_bits()), 0);
    assert_eq!(run32(0x3a20, f32::MAX.to_bits(), one), IXC);
    // Overflow, invalid, and NaN cases keep only their own flags.
    assert_eq!(run32(0x3a20, f32::MAX.to_bits(), f32::MAX.to_bits()), OFC | IXC);
    assert_eq!(run32(0x3a20, inf, inf | 0x8000_0000), IOC);
    assert_eq!(run32(0x3a20, inf, one), 0);
    assert_eq!(run32(0x3a20, 0x7f80_0001, one), IOC);
    assert_eq!(run32(0x3a20, 0x7fc0_0000, one), 0);
    // Tiny exact results are silent: no UFC on add/sub, either sign or operation.
    let min_normal = 2f32.powi(-126).to_bits();
    let max_subnormal = min_normal - 1;
    // Cancellation to one subnormal ulp, both signs and both operations.
    assert_eq!(run32(0x3a60, min_normal, max_subnormal), 0);
    assert_eq!(run32(0x3a20, min_normal, max_subnormal | 0x8000_0000), 0);
    assert_eq!(run32(0x3a20, min_normal | 0x8000_0000, max_subnormal), 0);
    assert_eq!(
        run32(
            0x3a60,
            min_normal | 0x8000_0000,
            max_subnormal | 0x8000_0000
        ),
        0
    );
    // The minimum normal itself, reached from below or above, both signs.
    assert_eq!(run32(0x3a20, max_subnormal, 1), 0);
    assert_eq!(
        run32(0x3a20, max_subnormal | 0x8000_0000, 1 | 0x8000_0000),
        0
    );
    assert_eq!(run32(0x3a60, min_normal, 1), 0);
    assert_eq!(run32(0x3a20, min_normal | 0x8000_0000, 1), 0);
    assert_eq!(run32(0x3a20, min_normal, 1), 0);
    // Inexact just above the minimum normal raises IXC only, both signs.
    assert_eq!(run32(0x3a20, 2f32.powi(-125).to_bits(), 1), IXC);
    assert_eq!(
        run32(
            0x3a20,
            2f32.powi(-125).to_bits() | 0x8000_0000,
            1 | 0x8000_0000
        ),
        IXC
    );
    // Underflow to zero and subnormal sums are exact, hence silent.
    assert_eq!(run32(0x3a20, 1, 1 | 0x8000_0000), 0);
    assert_eq!(run32(0x3a60, 1, 1), 0);
    assert_eq!(run32(0x3a20, 1, 1), 0);

    // vadd/vsub.f64 d2, d0, d1; vmrs r0, fpscr; bx lr
    let run64 = |hw2: u16, a: u64, b: u64| {
        let code: Vec<u8> = [0xee30, hw2, 0xeef1, 0x0a10, 0x4770]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let abi = HostAbi::default();
        let mut vm =
            Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
        for (n, w) in [a as u32, (a >> 32) as u32, b as u32, (b >> 32) as u32]
            .iter()
            .enumerate()
        {
            vm.set_s(n as u8, f32::from_bits(*w));
        }
        vm.call(BASE).expect("run");
        vm.get_reg(0) & MASK
    };
    let one = 1.0f64.to_bits();
    let inf = f64::INFINITY.to_bits();
    assert_eq!(run64(0x2b01, one, 2f64.powi(-53).to_bits()), IXC);
    assert_eq!(run64(0x2b01, one, 2f64.powi(-52).to_bits()), 0);
    assert_eq!(run64(0x2b01, one, 1), IXC);
    assert_eq!(run64(0x2b41, one, 1), IXC);
    assert_eq!(run64(0x2b41, one, 2f64.powi(-53).to_bits()), 0); // exact below 1
    assert_eq!(run64(0x2b41, one, 2f64.powi(-54).to_bits()), IXC);
    assert_eq!(run64(0x2b41, 1.5f64.to_bits(), 0.5f64.to_bits()), 0);
    assert_eq!(run64(0x2b01, f64::MAX.to_bits(), one), IXC);
    // Cancellation to a subnormal is exact: both operands are multiples of it.
    let min_normal = 2f64.powi(-1022).to_bits();
    assert_eq!(run64(0x2b41, min_normal, min_normal - 1), 0);
    // Tiny exact results are silent: no UFC on add/sub, either sign or operation.
    let max_subnormal = min_normal - 1;
    assert_eq!(
        run64(0x2b01, min_normal, max_subnormal | 0x8000_0000_0000_0000),
        0
    );
    assert_eq!(
        run64(0x2b01, min_normal | 0x8000_0000_0000_0000, max_subnormal),
        0
    );
    assert_eq!(
        run64(
            0x2b41,
            min_normal | 0x8000_0000_0000_0000,
            max_subnormal | 0x8000_0000_0000_0000
        ),
        0
    );
    // The minimum normal itself, reached from below or above, both signs.
    assert_eq!(run64(0x2b01, max_subnormal, 1), 0);
    assert_eq!(
        run64(
            0x2b01,
            max_subnormal | 0x8000_0000_0000_0000,
            1 | 0x8000_0000_0000_0000
        ),
        0
    );
    assert_eq!(run64(0x2b01, min_normal | 0x8000_0000_0000_0000, 1), 0);
    assert_eq!(run64(0x2b01, min_normal, 1), 0);
    // Inexact just above the minimum normal raises IXC only, both signs.
    assert_eq!(run64(0x2b01, 2f64.powi(-1021).to_bits(), 1), IXC);
    assert_eq!(
        run64(
            0x2b01,
            2f64.powi(-1021).to_bits() | 0x8000_0000_0000_0000,
            1 | 0x8000_0000_0000_0000
        ),
        IXC
    );
    // Underflow to zero and subnormal sums are exact, hence silent.
    assert_eq!(run64(0x2b01, 1, 1 | 0x8000_0000_0000_0000), 0);
    assert_eq!(run64(0x2b41, 1, 1), 0);
    assert_eq!(run64(0x2b01, 1, 1), 0);
    assert_eq!(run64(0x2b01, f64::MAX.to_bits(), f64::MAX.to_bits()), OFC | IXC);
    assert_eq!(run64(0x2b01, inf, inf | 0x8000_0000_0000_0000), IOC);
    assert_eq!(run64(0x2b01, inf, one), 0);
    assert_eq!(run64(0x2b01, 0x7ff0_0000_0000_0001, one), IOC);
    assert_eq!(run64(0x2b01, 0x7ff8_0000_0000_0000, one), 0);
}

#[test]
fn fpscr_div_sqrt_inexact_raises_ixc() {
    const IOC: u32 = 1;
    const DZC: u32 = 1 << 1;
    const OFC: u32 = 1 << 2;
    const UFC: u32 = 1 << 3;
    const IXC: u32 = 1 << 4;
    const MASK: u32 = IOC | DZC | OFC | UFC | IXC;
    // vdiv.f32 s7, s0, s1 and vsqrt.f32 s7, s0; vmrs r0, fpscr; bx lr
    let run32 = |hw1: u16, hw2: u16, a: u32, b: u32| {
        let code: Vec<u8> = [hw1, hw2, 0xeef1, 0x0a10, 0x4770]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let abi = HostAbi::default();
        let mut vm =
            Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
        vm.set_s(0, f32::from_bits(a));
        vm.set_s(1, f32::from_bits(b));
        vm.call(BASE).expect("run");
        vm.get_reg(0) & MASK
    };
    let div32 = |a: u32, b: u32| run32(0xeec0, 0x3a20, a, b);
    let sqrt32 = |a: u32| run32(0xeef1, 0x3ac0, a, 0);
    let one = 1.0f32.to_bits();
    let inf = f32::INFINITY.to_bits();
    // An inexact quotient raises IXC; an exact one raises nothing.
    assert_eq!(div32(one, 3.0f32.to_bits()), IXC);
    assert_eq!(div32((-1.0f32).to_bits(), 3.0f32.to_bits()), IXC);
    assert_eq!(div32(one, 2.0f32.to_bits()), 0);
    assert_eq!(div32(3.0f32.to_bits(), 2.0f32.to_bits()), 0);
    assert_eq!(div32(0, 3.0f32.to_bits()), 0);
    assert_eq!(div32(one, inf), 0);
    // A tiny inexact quotient raises IXC and UFC; an exact tiny one is silent.
    let min_normal = 2f32.powi(-126).to_bits();
    assert_eq!(div32(min_normal, 2.0f32.to_bits()), 0);
    assert_eq!(div32(min_normal, 3.0f32.to_bits()), IXC | UFC);
    assert_eq!(div32(1, 2.0f32.to_bits()), IXC | UFC); // minimum subnormal / 2 underflows to zero
    assert_eq!(div32(1, 3.0f32.to_bits()), IXC | UFC);
    assert_eq!(div32(1, 3), IXC); // subnormal divisor; quotient 1/3 is normal
    assert_eq!(div32(2, 3), IXC); // subnormal divisor; quotient 2/3 is normal
    assert_eq!(div32(6, 2.0f32.to_bits()), 0); // exact 3 subnormal ulps
    assert_eq!(div32(1 | 0x8000_0000, 2.0f32.to_bits()), IXC | UFC); // negative
    assert_eq!(div32(min_normal, 1.0f32.to_bits()), 0); // quotient is exactly the minimum normal
    // Exact quotient half a subnormal ulp below the minimum normal rounds up
    // to it, and is still tiny and inexact.
    assert_eq!(div32(0x00ff_ffff, 2.0f32.to_bits()), IXC | UFC);
    // Overflow, divide-by-zero, invalid, and NaN cases keep only their flags.
    assert_eq!(div32(f32::MAX.to_bits(), 0.5f32.to_bits()), OFC | IXC);
    assert_eq!(div32(one, 0), DZC);
    assert_eq!(div32(0, 0), IOC);
    assert_eq!(div32(inf, inf), IOC);
    assert_eq!(div32(inf, 2.0f32.to_bits()), 0);
    assert_eq!(div32(0x7f80_0001, one), IOC); // sNaN
    assert_eq!(div32(0x7fc0_0000, one), 0); // qNaN
    // An inexact root raises IXC; an exact one raises nothing. No root is
    // tiny: the root of the smallest subnormal is far above the minimum
    // normal, so UFC stays silent.
    assert_eq!(sqrt32(2.0f32.to_bits()), IXC);
    assert_eq!(sqrt32(f32::MAX.to_bits()), IXC);
    assert_eq!(sqrt32(1), IXC); // root of the minimum subnormal
    assert_eq!(sqrt32(3), IXC); // inexact root of a subnormal
    assert_eq!(sqrt32(4.0f32.to_bits()), 0);
    assert_eq!(sqrt32(0.25f32.to_bits()), 0);
    assert_eq!(sqrt32(0), 0);
    assert_eq!(sqrt32(0x8000_0000), 0);
    assert_eq!(sqrt32(inf), 0);
    assert_eq!(sqrt32(one | 0x8000_0000), IOC);
    assert_eq!(sqrt32(0x7f80_0001), IOC); // sNaN
    assert_eq!(sqrt32(0x7fc0_0000), 0); // qNaN

    // vdiv.f64 d2, d0, d1 and vsqrt.f64 d2, d0; vmrs r0, fpscr; bx lr
    let run64 = |hw1: u16, hw2: u16, a: u64, b: u64| {
        let code: Vec<u8> = [hw1, hw2, 0xeef1, 0x0a10, 0x4770]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let abi = HostAbi::default();
        let mut vm =
            Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
        for (n, w) in [a as u32, (a >> 32) as u32, b as u32, (b >> 32) as u32]
            .iter()
            .enumerate()
        {
            vm.set_s(n as u8, f32::from_bits(*w));
        }
        vm.call(BASE).expect("run");
        vm.get_reg(0) & MASK
    };
    let div64 = |a: u64, b: u64| run64(0xee80, 0x2b01, a, b);
    let sqrt64 = |a: u64| run64(0xeeb1, 0x2bc0, a, 0);
    let one = 1.0f64.to_bits();
    let inf = f64::INFINITY.to_bits();
    // 1/3 rounds back to 1 when multiplied out, so only the residual shows it.
    assert_eq!(div64(one, 3.0f64.to_bits()), IXC);
    assert_eq!(div64((-1.0f64).to_bits(), 3.0f64.to_bits()), IXC);
    assert_eq!(div64(one, 2.0f64.to_bits()), 0);
    assert_eq!(div64(3.0f64.to_bits(), 2.0f64.to_bits()), 0);
    assert_eq!(div64(0, 3.0f64.to_bits()), 0);
    assert_eq!(div64(one, inf), 0);
    assert_eq!(div64(f64::MAX.to_bits(), 2.0f64.to_bits()), 0);
    let min_normal = 2f64.powi(-1022).to_bits();
    assert_eq!(div64(min_normal, 2.0f64.to_bits()), 0);
    // Tiny inexact quotients raise IXC and UFC, including underflow of
    // 1 ulp / 2 to zero; exact ones stay silent. Subnormal divisors give
    // normal quotients, so they raise IXC only.
    assert_eq!(div64(min_normal, 3.0f64.to_bits()), IXC | UFC);
    assert_eq!(div64(2, 1.5f64.to_bits()), IXC | UFC);
    assert_eq!(div64(2 | (1 << 63), 1.5f64.to_bits()), IXC | UFC);
    assert_eq!(div64(3, 2.0f64.to_bits()), IXC | UFC);
    assert_eq!(div64(1, 2.0f64.to_bits()), IXC | UFC);
    assert_eq!(div64(6, 2.0f64.to_bits()), 0);
    assert_eq!(div64(1, 3), IXC);
    assert_eq!(div64(2, 3), IXC);
    assert_eq!(div64(2, 1), 0);
    assert_eq!(div64(0, 1), 0);
    assert_eq!(div64(min_normal, 1.0f64.to_bits()), 0); // quotient is exactly the minimum normal
    // Exact quotient half a subnormal ulp below the minimum normal rounds up
    // to it, and is still tiny and inexact.
    assert_eq!(div64(0x001f_ffff_ffff_ffff, 2.0f64.to_bits()), IXC | UFC);
    // At the d == -1022 boundary the tiny test compares significand
    // magnitudes: 1.75/3.0 gives |q| = (7/6)*2^-1022 (not tiny, IXC
    // only) and 1.25/3.0 gives |q| = (5/6)*2^-1022 (tiny, IXC | UFC),
    // in every sign combination. The signed compare used to invert the
    // both-negative case and decide the mixed-sign cases by sign alone.
    let neg = 1u64 << 63;
    assert_eq!(div64(0x002c_0000_0000_0000, 0x4008_0000_0000_0000), IXC);
    assert_eq!(
        div64(0x0024_0000_0000_0000, 0x4008_0000_0000_0000),
        IXC | UFC
    );
    assert_eq!(
        div64(0x002c_0000_0000_0000 | neg, 0x4008_0000_0000_0000 | neg),
        IXC
    );
    assert_eq!(
        div64(0x0024_0000_0000_0000 | neg, 0x4008_0000_0000_0000 | neg),
        IXC | UFC
    );
    assert_eq!(
        div64(0x002c_0000_0000_0000 | neg, 0x4008_0000_0000_0000),
        IXC
    );
    assert_eq!(
        div64(0x0024_0000_0000_0000 | neg, 0x4008_0000_0000_0000),
        IXC | UFC
    );
    assert_eq!(
        div64(0x002c_0000_0000_0000, 0x4008_0000_0000_0000 | neg),
        IXC
    );
    assert_eq!(
        div64(0x0024_0000_0000_0000, 0x4008_0000_0000_0000 | neg),
        IXC | UFC
    );
    // Tiny quotient from a subnormal dividend and a small divisor.
    assert_eq!(div64(2, 0x3cc2_0000_0000_0000), IXC | UFC);
    assert_eq!(div64(f64::MAX.to_bits(), 0.5f64.to_bits()), OFC | IXC);
    assert_eq!(div64(one, 0), DZC);
    assert_eq!(div64(0, 0), IOC);
    assert_eq!(div64(inf, inf), IOC);
    assert_eq!(div64(inf, 2.0f64.to_bits()), 0);
    assert_eq!(div64(0x7ff0_0000_0000_0001, one), IOC); // sNaN
    assert_eq!(div64(0x7ff8_0000_0000_0000, one), 0); // qNaN
    assert_eq!(sqrt64(2.0f64.to_bits()), IXC);
    assert_eq!(sqrt64(f64::MAX.to_bits()), IXC);
    // The root of 3 subnormal ulps is inexact; of 1 ulp it is exact. No root
    // is tiny: the root of the smallest subnormal is far above the minimum
    // normal, so UFC stays silent.
    assert_eq!(sqrt64(3), IXC);
    assert_eq!(sqrt64(1), 0);
    // A coarse root whose exact square falls between subnormal values.
    assert_eq!(sqrt64(0x0000_0000_0400_0002), IXC);
    assert_eq!(sqrt64(1 << 50), 0); // exact coarse root of a subnormal
    assert_eq!(sqrt64(4.0f64.to_bits()), 0);
    assert_eq!(sqrt64(0.25f64.to_bits()), 0);
    assert_eq!(sqrt64(0), 0);
    assert_eq!(sqrt64(0x8000_0000_0000_0000), 0);
    assert_eq!(sqrt64(inf), 0);
    assert_eq!(sqrt64(one | 0x8000_0000_0000_0000), IOC);
    assert_eq!(sqrt64(0x7ff0_0000_0000_0001), IOC); // sNaN
    assert_eq!(sqrt64(0x7ff8_0000_0000_0000), 0); // qNaN
}

#[test]
fn fpscr_mul_acc_inexact_raises_ixc() {
    const IOC: u32 = 1;
    const OFC: u32 = 1 << 2;
    const UFC: u32 = 1 << 3;
    const IXC: u32 = 1 << 4;
    const MASK: u32 = IOC | OFC | UFC | IXC;
    // vmla family.f32 s7, s0, s1; vmrs r0, fpscr; bx lr
    let run32 = |hw1: u16, hw2: u16, acc: u32, a: u32, b: u32| {
        let code: Vec<u8> = [hw1, hw2, 0xeef1, 0x0a10, 0x4770]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let abi = HostAbi::default();
        let mut vm =
            Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
        vm.set_s(7, f32::from_bits(acc));
        vm.set_s(0, f32::from_bits(a));
        vm.set_s(1, f32::from_bits(b));
        vm.call(BASE).expect("run");
        vm.get_reg(0) & MASK
    };
    let one = 1.0f32.to_bits();
    let neg_one = one | 0x8000_0000;
    let inf = f32::INFINITY.to_bits();
    let p24 = 2f32.powi(-24).to_bits();
    let p25 = 2f32.powi(-25).to_bits();
    // An inexact product raises IXC even when the accumulate step is exact.
    assert_eq!(run32(0xee40, 0x3a20, 0, 1.1f32.to_bits(), 1.1f32.to_bits()), IXC);
    // An inexact accumulate step raises IXC even when the product is exact.
    assert_eq!(run32(0xee40, 0x3a20, one, one, p24), IXC); // 1 + 2^-24 ties
    assert_eq!(run32(0xee40, 0x3a20, one, one, 1), IXC); // tiny product lost
    assert_eq!(run32(0xee40, 0x3a60, one, one, p25), IXC); // vmls: 1 - 2^-25
    assert_eq!(run32(0xee50, 0x3a60, one, one, p24), IXC); // vnmla: -1 - 2^-24
    assert_eq!(run32(0xee50, 0x3a20, neg_one, one, p24), IXC); // vnmls: 1 + 2^-24
    // Exact product and accumulate steps raise nothing.
    assert_eq!(run32(0xee40, 0x3a20, one, 2.0f32.to_bits(), 3.0f32.to_bits()), 0);
    assert_eq!(run32(0xee40, 0x3a60, one, one, p24), 0); // 1 - 2^-24 is exact
    assert_eq!(run32(0xee40, 0x3a20, 1, one, 1), 0); // subnormal sum is exact
    // A subnormal product that rounds raises UFC with IXC, regardless of
    // the accumulator.
    assert_eq!(run32(0xee40, 0x3a20, 0, 3, 0.5f32.to_bits()), UFC | IXC);
    assert_eq!(run32(0xee40, 0x3a20, inf, 3, 0.5f32.to_bits()), UFC | IXC);
    // The product step signals regardless of the accumulator.
    assert_eq!(run32(0xee40, 0x3a20, inf, 1.1f32.to_bits(), 1.1f32.to_bits()), IXC);
    assert_eq!(run32(0xee40, 0x3a20, 0x7fc0_0000, 1.1f32.to_bits(), 1.1f32.to_bits()), IXC);
    assert_eq!(
        run32(0xee40, 0x3a20, 0x7f80_0001, 1.1f32.to_bits(), 1.1f32.to_bits()),
        IOC | IXC
    );
    // Invalid or infinite products keep only their existing flags.
    assert_eq!(run32(0xee40, 0x3a20, one, 0, inf), IOC);
    assert_eq!(run32(0xee40, 0x3a20, one, inf, 2.0f32.to_bits()), 0);
    assert_eq!(run32(0xee40, 0x3a20, inf, one, one), 0);
    assert_eq!(
        run32(0xee40, 0x3a20, f32::MAX.to_bits(), one, f32::MAX.to_bits()),
        OFC | IXC
    );

    // vmla family.f64 d2, d0, d1; vmrs r0, fpscr; bx lr
    let run64 = |hw1: u16, hw2: u16, acc: u64, a: u64, b: u64| {
        let code: Vec<u8> = [hw1, hw2, 0xeef1, 0x0a10, 0x4770]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let abi = HostAbi::default();
        let mut vm =
            Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
        for (n, w) in [
            a as u32,
            (a >> 32) as u32,
            b as u32,
            (b >> 32) as u32,
            acc as u32,
            (acc >> 32) as u32,
        ]
        .iter()
        .enumerate()
        {
            vm.set_s(n as u8, f32::from_bits(*w));
        }
        vm.call(BASE).expect("run");
        vm.get_reg(0) & MASK
    };
    let one = 1.0f64.to_bits();
    let neg_one = one | 0x8000_0000_0000_0000;
    let inf = f64::INFINITY.to_bits();
    let p53 = 2f64.powi(-53).to_bits();
    let p54 = 2f64.powi(-54).to_bits();
    assert_eq!(run64(0xee00, 0x2b01, 0, 1.1f64.to_bits(), 1.1f64.to_bits()), IXC);
    assert_eq!(run64(0xee00, 0x2b01, one, one, p53), IXC); // 1 + 2^-53 ties
    assert_eq!(run64(0xee00, 0x2b01, one, one, 1), IXC); // tiny product lost
    assert_eq!(run64(0xee00, 0x2b41, one, one, p54), IXC); // vmls: 1 - 2^-54
    assert_eq!(run64(0xee10, 0x2b41, one, one, p53), IXC); // vnmla
    assert_eq!(run64(0xee10, 0x2b01, neg_one, one, p53), IXC); // vnmls
    assert_eq!(run64(0xee00, 0x2b01, one, 2.0f64.to_bits(), 3.0f64.to_bits()), 0);
    assert_eq!(run64(0xee00, 0x2b41, one, one, p53), 0); // 1 - 2^-53 is exact
    assert_eq!(run64(0xee00, 0x2b01, 1, one, 1), 0); // subnormal sum is exact
    // A subnormal product step that underflows to zero raises UFC/IXC.
    assert_eq!(run64(0xee00, 0x2b01, 0, 1, 0.5f64.to_bits()), UFC | IXC);
    // The f64 product-step boundary is sign-symmetric in magnitude.
    let above_min = (f64::MIN_POSITIVE * (1.0 + f64::EPSILON)).to_bits();
    let nabove_min = above_min | 0x8000_0000_0000_0000;
    assert_eq!(run64(0xee00, 0x2b01, 0, nabove_min, (1.0 - 2f64.powi(-52)).to_bits()), UFC | IXC);
    assert_eq!(run64(0xee00, 0x2b01, 0, nabove_min, (1.0 - 2f64.powi(-53)).to_bits()), IXC);
    assert_eq!(run64(0xee00, 0x2b01, inf, 1.1f64.to_bits(), 1.1f64.to_bits()), IXC);
    assert_eq!(run64(0xee00, 0x2b01, one, 0, inf), IOC);
    assert_eq!(run64(0xee00, 0x2b01, one, inf, 2.0f64.to_bits()), 0);
    assert_eq!(run64(0xee00, 0x2b01, inf, one, one), 0);
}
