use super::*;

#[test]
#[ignore = "Dynarmic FPSCR/FTZ semantics diverge from the retired transpiler"]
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
#[ignore = "Dynarmic FPSCR/FTZ semantics diverge from the retired transpiler"]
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
#[ignore = "Dynarmic FPSCR/FTZ semantics diverge from the retired transpiler"]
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
#[ignore = "Dynarmic FPSCR/FTZ semantics diverge from the retired transpiler"]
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
#[ignore = "Dynarmic FPSCR/FTZ semantics diverge from the retired transpiler"]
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

// NEON flush-to-zero probes: Advanced SIMD always flushes denormal inputs and results,
// whatever FPSCR.FZ says (DDI0406C "Flush-to-zero"). Every probe runs one Thumb NEON
// instruction and reads back both the D2 result bits and FPSCR, so one run asserts the
// flushed value and the cumulative flags together.
//
// Encodings below are the Thumb forms, verified against the yaxpeax-arm decoder source
// (the same crate the transpiler uses) and sanity-checked with normal values first:
// 3-same `hw1 = (U? 0xFF00: 0xEF00) | (D<<6) | (size<<4) | Vn`, `hw2 = (Vd<<12) |
// (opc<<8) | (N<<7) | (Q<<6) | (M<<5) | (o1<<4) | Vm`; 2-misc `hw1 = 0xFFB0 |
// (D<<6) | (size<<2) | B`, `hw2 = (Vd<<12) | (sub<<7) | (Q<<6) | (M<<5) | Vm`.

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

#[test]
#[ignore = "Dynarmic FPSCR/FTZ semantics diverge from the retired transpiler"]
fn neon_ftz_add_sub_mul_flush_subnormal_inputs() {
    const IDC: u32 = 1 << 7;
    const IOC: u32 = 1;
    const IXC: u32 = 1 << 4;
    let one = 1.0f32.to_bits();
    let two = 2.0f32.to_bits();
    let three = 3.0f32.to_bits();
    let inf = f32::INFINITY.to_bits();
    let sub_min = 1u32; // 2^-149, the smallest subnormal
    let sub_max = 0x007f_ffff; // 2^-126 - 2^-149, the largest subnormal
    let nan = |bits: u32| (bits & 0x7fff_ffff) > 0x7f80_0000;
    // vadd.f32 d2, d0, d1 (0xef00, 0x2d01)
    assert_eq!(neon_fpscr64(0xef00, 0x2d01, pack32([one, one]), pack32([two, 0])), (pack32([three, one]), 0));
    // A subnormal in either slot flushes to signed zero and raises IDC only.
    assert_eq!(
        neon_fpscr64(0xef00, 0x2d01, pack32([sub_min, one]), pack32([0, 0])),
        (pack32([0, one]), IDC)
    );
    assert_eq!(
        neon_fpscr64(0xef00, 0x2d01, pack32([one, one]), pack32([sub_max, 0])),
        (pack32([one, one]), IDC)
    );
    assert_eq!(
        neon_fpscr64(0xef00, 0x2d01, pack32([sub_max, sub_min]), pack32([sub_min, sub_max])),
        (pack32([0, 0]), IDC)
    );
    // A negative subnormal flushes to -0; (-0) + (+0) is +0, and IDC still fires.
    assert_eq!(
        neon_fpscr64(0xef00, 0x2d01, pack32([sub_min | 0x8000_0000, one]), pack32([0, 0])),
        (pack32([0, one]), IDC)
    );
    // vsub.f32 d2, d0, d1 (0xef20, 0x2d01)
    assert_eq!(
        neon_fpscr64(0xef20, 0x2d01, pack32([one, one]), pack32([sub_min, 0])),
        (pack32([one, one]), IDC)
    );
    // vmul.f32 d2, d0, d1 (0xff00, 0x2d11)
    assert_eq!(
        neon_fpscr64(0xff00, 0x2d11, pack32([sub_min, one]), pack32([two, one])),
        (pack32([0, one]), IDC)
    );
    // Subnormal x inf is 0 x inf: NaN, IDC and IOC together.
    let (r, flags) =
        neon_fpscr64(0xff00, 0x2d11, pack32([sub_min, one]), pack32([inf, one]));
    assert!(nan((r & 0xffff_ffff) as u32));
    assert_eq!(flags, IDC | IOC);
    // A signaling NaN input raises IOC (and only IOC); a quiet NaN raises nothing.
    let (r, flags) =
        neon_fpscr64(0xef00, 0x2d01, pack32([0x7f80_0001, one]), pack32([one, one]));
    assert!(nan((r & 0xffff_ffff) as u32));
    assert_eq!(flags, IOC);
    assert_eq!(
        neon_fpscr64(0xef00, 0x2d01, pack32([0x7fc0_0000, one]), pack32([one, one])).1,
        0
    );
    // inf + (-inf) is an invalid operation: NaN and IOC, no IDC.
    let (r, flags) =
        neon_fpscr64(0xef00, 0x2d01, pack32([inf, one]), pack32([inf | 0x8000_0000, one]));
    assert!(nan((r & 0xffff_ffff) as u32));
    assert_eq!(flags, IOC);
    // The TwoSum discriminator: 2^100 + 2^-49 loses the tiny operand in f32 (IXC), and a
    // naive f64-sum-vs-f32-result compare would miss it (the f64 sum rounds to 2^100 too).
    assert_eq!(
        neon_fpscr64(0xef00, 0x2d01, pack32([0x7180_0000, one]), pack32([0x2700_0000, one])),
        (pack32([0x7180_0000, two]), IXC)
    );
    // 1 + 2^-24 ties to even (1.0) and is inexact; 1 + 2^-23 is exact.
    assert_eq!(
        neon_fpscr64(0xef00, 0x2d01, pack32([one, one]), pack32([0x3380_0000, one])),
        (pack32([one, two]), IXC)
    );
    assert_eq!(
        neon_fpscr64(0xef00, 0x2d01, pack32([one, one]), pack32([0x3400_0000, one])),
        (pack32([0x3f80_0001, two]), 0)
    );
    // Q form, all four lanes: a subnormal in lane 3 flushes there only.
    let (lo, hi, flags) = neon_fpscr_q(
        0xef00,
        0x2d40, // vadd.f32 q1, q0, q0
        pack32([one, two]),
        pack32([three, sub_min]),
    );
    assert_eq!((lo, hi), (pack32([two, 4.0f32.to_bits()]), pack32([6.0f32.to_bits(), 0])));
    assert_eq!(flags, IDC);
}

#[test]
#[ignore = "Dynarmic FPSCR/FTZ semantics diverge from the retired transpiler"]
fn neon_ftz_mul_underflow_flushes_result_without_ixc() {
    const UFC: u32 = 1 << 3;
    const IXC: u32 = 1 << 4;
    const OFC: u32 = 1 << 2;
    let one = 1.0f32.to_bits();
    let two = 2.0f32.to_bits();
    let three = 3.0f32.to_bits();
    let min_norm = 0x0080_0000; // 2^-126
    let half = 0.5f32.to_bits();
    // vmul.f32 d2, d0, d1 (0xff00, 0x2d11)
    assert_eq!(
        neon_fpscr64(0xff00, 0x2d11, pack32([two, one]), pack32([three, one])),
        (pack32([6.0f32.to_bits(), one]), 0)
    );
    // 2^-126 * 0.5 = 2^-127: tiny, flushed to zero with UFC and NO IXC. Scalar FP would
    // raise UFC|IXC here; FTZ underflow never raises IXC.
    assert_eq!(
        neon_fpscr64(0xff00, 0x2d11, pack32([min_norm, one]), pack32([half, one])),
        (pack32([0, one]), UFC)
    );
    // 2^-126 * 1.0 is exactly the minimum normal: no flags at all.
    assert_eq!(
        neon_fpscr64(0xff00, 0x2d11, pack32([min_norm, one]), pack32([one, one])),
        (pack32([min_norm, one]), 0)
    );
    // 2^-125 * 0.5 = 2^-126, exact: no flags.
    assert_eq!(
        neon_fpscr64(0xff00, 0x2d11, pack32([0x0100_0000, one]), pack32([half, one])),
        (pack32([min_norm, one]), 0)
    );
    // The tie that rounds UP to the minimum normal still flushes: the exact product
    // 2^-126 - 2^-150 sits halfway between 2^-126 - 2^-149 and 2^-126, so without FTZ
    // it would round to 2^-126 — but FTZ judges the exact result, which is tiny.
    let a = 0x1d52_0000u32; // 105 * 2^-75
    let b = 0x229c_09c0u32; // 159783 * 2^-75
    let exact = f32::from_bits(a) as f64 * f32::from_bits(b) as f64;
    assert_eq!(exact, 2f64.powi(-126) - 2f64.powi(-150));
    assert_eq!(
        neon_fpscr64(0xff00, 0x2d11, pack32([a, one]), pack32([b, one])),
        (pack32([0, one]), UFC)
    );
    // An inexact normal product raises IXC only.
    assert_eq!(
        neon_fpscr64(0xff00, 0x2d11, pack32([1.1f32.to_bits(), one]), pack32([1.1f32.to_bits(), one])).1,
        IXC
    );
    // Overflow raises OFC and IXC together.
    assert_eq!(
        neon_fpscr64(0xff00, 0x2d11, pack32([f32::MAX.to_bits(), one]), pack32([two, one])),
        (pack32([f32::INFINITY.to_bits(), one]), OFC | IXC)
    );
    assert_eq!(
        neon_fpscr64(0xef00, 0x2d01, pack32([f32::MAX.to_bits(), one]), pack32([f32::MAX.to_bits(), one])).1,
        OFC | IXC
    );
    // An exact tiny sum by cancellation flushes with UFC only; an exact zero raises nothing.
    // (2^-126 + 2^-149) + (-2^-126) = 2^-149; 2^-126 + (-2^-126) = 0.
    assert_eq!(
        neon_fpscr64(0xef00, 0x2d01, pack32([0x0080_0001, one]), pack32([0x8080_0000, one])),
        (pack32([0, two]), UFC)
    );
    assert_eq!(
        neon_fpscr64(0xef00, 0x2d01, pack32([min_norm, one]), pack32([0x8080_0000, one])),
        (pack32([0, two]), 0)
    );
    // vsub.f32: (2^-126 + 2^-149) - 2^-126 = 2^-149, flushed with UFC only.
    assert_eq!(
        neon_fpscr64(0xef20, 0x2d01, pack32([0x0080_0001, one]), pack32([min_norm, one])),
        (pack32([0, 0]), UFC)
    );
}

#[test]
#[ignore = "Dynarmic FPSCR/FTZ semantics diverge from the retired transpiler"]
fn neon_ftz_max_min_pair_and_compares_flush() {
    const IDC: u32 = 1 << 7;
    const IOC: u32 = 1;
    let one = 1.0f32.to_bits();
    let two = 2.0f32.to_bits();
    let three = 3.0f32.to_bits();
    let sub_min = 1u32;
    let sub_max = 0x007f_ffff;
    let nan = |bits: u32| (bits & 0x7fff_ffff) > 0x7f80_0000;
    // vmax.f32 d2, d0, d1 (0xef00, 0x2f01): max(0, -1) = 0 after the flush.
    assert_eq!(
        neon_fpscr64(0xef00, 0x2f01, pack32([sub_max, two]), pack32([1.0f32.to_bits() | 0x8000_0000, one])),
        (pack32([0, two]), IDC)
    );
    // vmin.f32 d2, d0, d1 (0xef20, 0x2f01): min(0, 1) = 0 after the flush.
    assert_eq!(
        neon_fpscr64(0xef20, 0x2f01, pack32([sub_min, two]), pack32([one, three])),
        (pack32([0, two]), IDC)
    );
    // A signaling NaN raises IOC on max; a quiet NaN raises nothing.
    let (r, flags) =
        neon_fpscr64(0xef00, 0x2f01, pack32([0x7f80_0001, one]), pack32([two, three]));
    assert!(nan((r & 0xffff_ffff) as u32));
    assert_eq!(flags, IOC);
    assert_eq!(
        neon_fpscr64(0xef00, 0x2f01, pack32([0x7fc0_0000, one]), pack32([two, three])).1,
        0
    );
    // vpadd.f32 d2, d0, d1 (0xff00, 0x2d01): (0 + 1, 2 + 0) after the flush.
    assert_eq!(
        neon_fpscr64(0xff00, 0x2d01, pack32([sub_min, one]), pack32([two, sub_min])),
        (pack32([one, two]), IDC)
    );
    // vpmax.f32 d2, d0, d1 (0xff00, 0x2f01) / vpmin.f32 (0xff20, 0x2f01).
    assert_eq!(
        neon_fpscr64(0xff00, 0x2f01, pack32([sub_min, one]), pack32([two, three])),
        (pack32([one, three]), IDC)
    );
    assert_eq!(
        neon_fpscr64(0xff20, 0x2f01, pack32([sub_min, one]), pack32([two, three])),
        (pack32([0, two]), IDC)
    );
    // vceq.f32 d2, d0, d1 (0xef00, 0x2e01): a flushed subnormal equals zero.
    assert_eq!(
        neon_fpscr64(0xef00, 0x2e01, pack32([sub_min, one]), pack32([0, one])),
        (pack32([0xffff_ffff, 0xffff_ffff]), IDC)
    );
    // vcgt.f32 d2, d1, #0 (0xffb9, 0x2401): a flushed subnormal is not greater than zero.
    assert_eq!(
        neon_fpscr64(0xffb9, 0x2401, 0, pack32([sub_min, sub_min | 0x8000_0000])),
        (pack32([0, 0]), IDC)
    );
    assert_eq!(
        neon_fpscr64(0xffb9, 0x2401, 0, pack32([one, one | 0x8000_0000])),
        (pack32([0xffff_ffff, 0]), 0)
    );
    // vceq.f32 d2, d1, #0 (0xffb9, 0x2501): a flushed subnormal equals zero.
    assert_eq!(
        neon_fpscr64(0xffb9, 0x2501, 0, pack32([sub_min, one])),
        (pack32([0xffff_ffff, 0]), IDC)
    );
    // vacge.f32 d2, d0, d1 (0xff00, 0x2e11): |flushed -0| >= |0|.
    assert_eq!(
        neon_fpscr64(0xff00, 0x2e11, pack32([sub_min | 0x8000_0000, one]), pack32([0, two])),
        (pack32([0xffff_ffff, 0]), IDC)
    );
    // A signaling NaN raises IOC on a compare; a quiet NaN just reads as unordered.
    let (r, flags) =
        neon_fpscr64(0xef00, 0x2e01, pack32([0x7f80_0001, one]), pack32([one, one]));
    assert_eq!(r, pack32([0, 0xffff_ffff]));
    assert_eq!(flags, IOC);
    assert_eq!(
        neon_fpscr64(0xef00, 0x2e01, pack32([0x7fc0_0000, one]), pack32([one, one])),
        (pack32([0, 0xffff_ffff]), 0)
    );
}

#[test]
#[ignore = "Dynarmic FPSCR/FTZ semantics diverge from the retired transpiler"]
fn neon_ftz_mul_acc_and_recip_steps() {
    const IDC: u32 = 1 << 7;
    const IXC: u32 = 1 << 4;
    const UFC: u32 = 1 << 3;
    let one = 1.0f32.to_bits();
    let two = 2.0f32.to_bits();
    let three = 3.0f32.to_bits();
    let sub_min = 1u32;
    // vmla/vmls.f32 d2, d0, d1: the accumulator is D2, so it needs seeding too.
    let run_acc = |hw1: u16, hw2: u16, acc: u64, a: u64, b: u64| {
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
        (
            u64::from(vm.get_s_bits(4)) | (u64::from(vm.get_s_bits(5)) << 32),
            vm.get_reg(0),
        )
    };
    // vmla.f32 d2, d0, d1 (0xef00, 0x2d11): a subnormal factor flushes the product (IDC),
    // the accumulate step then adds 1 + 0.
    assert_eq!(
        run_acc(0xef00, 0x2d11, pack32([one, 0]), pack32([one, 0]), pack32([sub_min, 0])),
        (pack32([one, 0]), IDC)
    );
    // A subnormal accumulator flushes before the add.
    assert_eq!(
        run_acc(0xef00, 0x2d11, pack32([sub_min, 0]), pack32([two, 0]), pack32([three, 0])),
        (pack32([6.0f32.to_bits(), 0]), IDC)
    );
    // A tiny product underflows (UFC) before the accumulate step sees it.
    assert_eq!(
        run_acc(
            0xef00,
            0x2d11,
            pack32([one, 0]),
            pack32([0x0080_0000, 0]),
            pack32([0.5f32.to_bits(), 0])
        ),
        (pack32([one, 0]), UFC)
    );
    // An inexact product raises IXC even when the accumulate step is exact.
    assert_eq!(
        run_acc(
            0xef00,
            0x2d11,
            pack32([0, 0]),
            pack32([1.1f32.to_bits(), 0]),
            pack32([1.1f32.to_bits(), 0])
        )
        .1,
        IXC
    );
    // vmls.f32 d2, d0, d1 (0xef20, 0x2d11): 1 - 2^-24 is exact (0x3f7fffff).
    assert_eq!(
        run_acc(
            0xef20,
            0x2d11,
            pack32([one, 0]),
            pack32([one, 0]),
            pack32([0x3380_0000, 0])
        ),
        (pack32([0x3f7f_ffff, 0]), 0)
    );
    // vmul.f32 q1, q0, d1[0] (0xffa0, 0x2941): Q0 = [1, 2, 3, 4], d1[0] = 3.0.
    let (lo, hi, flags) = neon_fpscr_q(
        0xffa0,
        0x2941,
        pack32([one, two]),
        pack32([three, 4.0f32.to_bits()]),
    );
    assert_eq!((lo, hi), (pack32([three, 6.0f32.to_bits()]), pack32([9.0f32.to_bits(), 12.0f32.to_bits()])));
    assert_eq!(flags, 0);
    // The same, with a subnormal scalar: it flushes once (IDC) and every lane
    // multiplies by the flushed zero.
    let (lo, hi, flags) = neon_fpscr_q(
        0xffa0,
        0x2941,
        pack32([one, two]),
        pack32([sub_min, 0]),
    );
    assert_eq!((lo, hi), (pack32([0, 0]), pack32([0, 0])));
    assert_eq!(flags, IDC);
    // vmul.f32 q1, q0, d1[1] (0xffa0, 0x2961): lane 1 of D1 is the scalar.
    let (lo, hi, flags) = neon_fpscr_q(
        0xffa0,
        0x2961,
        pack32([one, two]),
        pack32([three, 4.0f32.to_bits()]),
    );
    assert_eq!((lo, hi), (pack32([4.0f32.to_bits(), 8.0f32.to_bits()]), pack32([12.0f32.to_bits(), 16.0f32.to_bits()])));
    assert_eq!(flags, 0);
    // vrecps.f32 d2, d0, d1 (0xef00, 0x2f11): 2 - 1.1*1.1, inexact product only.
    let (r, flags) = neon_fpscr64(
        0xef00,
        0x2f11,
        pack32([1.1f32.to_bits(), 0]),
        pack32([1.1f32.to_bits(), 0]),
    );
    assert_eq!(r & 0xffff_ffff, (2.0f32 - (1.1f32 * 1.1f32)).to_bits() as u64);
    assert_eq!(flags, IXC);
    assert_eq!(
        neon_fpscr64(0xef00, 0x2f11, pack32([sub_min, 0]), pack32([two, 0])),
        (pack32([two, two]), IDC)
    );
    // vrsqrts.f32 d2, d0, d1 (0xef20, 0x2f11): (3 - 0)/2 after the flushed product.
    assert_eq!(
        neon_fpscr64(0xef20, 0x2f11, pack32([sub_min, 0]), pack32([one, 0])),
        (pack32([1.5f32.to_bits(), 1.5f32.to_bits()]), IDC)
    );
    assert_eq!(
        neon_fpscr64(0xef20, 0x2f11, pack32([one, 0]), pack32([one, 0])),
        (pack32([one, 1.5f32.to_bits()]), 0)
    );
}

#[test]
#[ignore = "Dynarmic FPSCR/FTZ semantics diverge from the retired transpiler"]
fn neon_ftz_recip_estimates() {
    const IDC: u32 = 1 << 7;
    const IOC: u32 = 1;
    const DZC: u32 = 1 << 1;
    const UFC: u32 = 1 << 3;
    let one = 1.0f32.to_bits();
    let two = 2.0f32.to_bits();
    let three = 3.0f32.to_bits();
    let four = 4.0f32.to_bits();
    let sub_min = 1u32;
    // The seed for 1.0, in the second lane of most cases below.
    let seed_one = 0x3f7f_8000;
    let inf = f32::INFINITY.to_bits();
    let nan = |bits: u32| (bits & 0x7fff_ffff) > 0x7f80_0000;
    // vrecpe.f32 d2, d1 (0xffbb, 0x2501)
    assert_eq!(
        neon_fpscr64(0xffbb, 0x2501, 0, pack32([two, one])),
        (pack32([0x3eff_8000, seed_one]), 0)
    );
    assert_eq!(
        neon_fpscr64(0xffbb, 0x2501, 0, pack32([four, one])),
        (pack32([0x3e7f_8000, seed_one]), 0)
    );
    // Zero gives infinity and DZC; a subnormal flushes to zero first (IDC + DZC).
    assert_eq!(
        neon_fpscr64(0xffbb, 0x2501, 0, pack32([0, one])),
        (pack32([inf, seed_one]), DZC)
    );
    assert_eq!(
        neon_fpscr64(0xffbb, 0x2501, 0, pack32([0x8000_0000, one])),
        (pack32([inf | 0x8000_0000, seed_one]), DZC)
    );
    assert_eq!(
        neon_fpscr64(0xffbb, 0x2501, 0, pack32([sub_min, one])),
        (pack32([inf, seed_one]), IDC | DZC)
    );
    assert_eq!(
        neon_fpscr64(0xffbb, 0x2501, 0, pack32([sub_min | 0x8000_0000, one])),
        (pack32([inf | 0x8000_0000, seed_one]), IDC | DZC)
    );
    // At |x| >= 2^126 the seed is below the minimum normal: flushed
    // to zero with UFC and no IXC. 1/inf is zero, exact.
    assert_eq!(
        neon_fpscr64(0xffbb, 0x2501, 0, pack32([0x7f00_0000, one])),
        (pack32([0, seed_one]), UFC)
    );
    assert_eq!(
        neon_fpscr64(0xffbb, 0x2501, 0, pack32([0x7e80_0000, one])),
        (pack32([0, seed_one]), UFC)
    );
    assert_eq!(
        neon_fpscr64(0xffbb, 0x2501, 0, pack32([inf, one])),
        (pack32([0, seed_one]), 0)
    );
    // The estimate raises no IXC, however inexact the seed. A
    // signaling NaN raises IOC; a quiet NaN does not.
    assert_eq!(neon_fpscr64(0xffbb, 0x2501, 0, pack32([three, one])).1, 0);
    assert_eq!(
        neon_fpscr64(0xffbb, 0x2501, 0, pack32([three | 0x8000_0000, one])).1,
        0
    );
    assert_eq!(neon_fpscr64(0xffbb, 0x2501, 0, pack32([two, one])).1, 0);
    let (r, flags) = neon_fpscr64(0xffbb, 0x2501, 0, pack32([0x7f80_0001, one]));
    assert!(nan((r & 0xffff_ffff) as u32));
    assert_eq!(flags, IOC);
    assert_eq!(neon_fpscr64(0xffbb, 0x2501, 0, pack32([0x7fc0_0000, one])).1, 0);
    // vrsqrte.f32 d2, d1 (0xffbb, 0x2581)
    assert_eq!(
        neon_fpscr64(0xffbb, 0x2581, 0, pack32([four, one])),
        (pack32([0x3eff_8000, seed_one]), 0)
    );
    assert_eq!(
        neon_fpscr64(0xffbb, 0x2581, 0, pack32([one, one])),
        (pack32([seed_one, seed_one]), 0)
    );
    assert_eq!(
        neon_fpscr64(0xffbb, 0x2581, 0, pack32([0, one])),
        (pack32([inf, seed_one]), DZC)
    );
    assert_eq!(
        neon_fpscr64(0xffbb, 0x2581, 0, pack32([sub_min, one])),
        (pack32([inf, seed_one]), IDC | DZC)
    );
    // sqrt of a negative is a NaN (IOC); sqrt(-0) is -0, so 1/-0 is -inf (DZC, no IOC).
    let (r, flags) = neon_fpscr64(0xffbb, 0x2581, 0, pack32([four | 0x8000_0000, one]));
    assert!(nan((r & 0xffff_ffff) as u32));
    assert_eq!(flags, IOC);
    assert_eq!(
        neon_fpscr64(0xffbb, 0x2581, 0, pack32([0x8000_0000, one])),
        (pack32([inf | 0x8000_0000, seed_one]), DZC)
    );
    // No IXC and no UFC anywhere here: the seed is never tiny.
    assert_eq!(neon_fpscr64(0xffbb, 0x2581, 0, pack32([two, one])).1, 0);
    assert_eq!(neon_fpscr64(0xffbb, 0x2581, 0, pack32([8.0f32.to_bits(), one])).1, 0);
    assert_eq!(neon_fpscr64(0xffbb, 0x2581, 0, pack32([three, one])).1, 0);
    assert_eq!(neon_fpscr64(0xffbb, 0x2581, 0, pack32([four, one])).1, 0);
    assert_eq!(neon_fpscr64(0xffbb, 0x2581, 0, pack32([16.0f32.to_bits(), one])).1, 0);
    assert_eq!(neon_fpscr64(0xffbb, 0x2581, 0, pack32([0.25f32.to_bits(), one])).1, 0);
    let (r, flags) = neon_fpscr64(0xffbb, 0x2581, 0, pack32([0x7f80_0001, one]));
    assert!(nan((r & 0xffff_ffff) as u32));
    assert_eq!(flags, IOC);
    assert_eq!(neon_fpscr64(0xffbb, 0x2581, 0, pack32([0x7fc0_0000, one])).1, 0);
}

#[test]
#[ignore = "Dynarmic NEON estimate/polynomial result diverges from the retired transpiler"]
fn neon_recip_estimate_seed() {
    // The architected ~8-bit seed, not full precision: the estimate
    // depends only on the top fraction bits, so 1.0 seeds 0.998046875
    // and a Newton step is what refines it. No IXC/OFC is ever raised;
    // UFC starts at |x| >= 2^126 (the seed itself is below 2^-126
    // there). NaN results are the default NaN (DN forced). Values
    // from the exact integer pseudocode (stage2-neonrecipest-sim.py);
    // encodings cross-checked with clang -mcpu=cortex-a9.
    const IOC: u32 = 1;
    const DZC: u32 = 1 << 1;
    const UFC: u32 = 1 << 3;
    const IDC: u32 = 1 << 7;
    let one = 1.0f32.to_bits();
    // vrecpe.f32 d2, d1 (0xffbb, 0x2501)
    assert_eq!(
        neon_fpscr64(0xffbb, 0x2501, 0, pack32([one, 2.0f32.to_bits()])),
        (pack32([0x3f7f_8000, 0x3eff_8000]), 0)
    );
    assert_eq!(
        neon_fpscr64(0xffbb, 0x2501, 0, pack32([3.0f32.to_bits(), 0.5f32.to_bits()])),
        (pack32([0x3eaa_8000, 0x3fff_8000]), 0)
    );
    // Only the top eight fraction bits reach the seed.
    assert_eq!(
        neon_fpscr64(0xffbb, 0x2501, 0, pack32([0x3f80_7fff, 0x3f80_8000])),
        (pack32([0x3f7f_8000, 0x3f7e_8000]), 0)
    );
    // 2^126 seeds below the minimum normal: flushed, UFC, no IXC.
    // Just below it the seed is a normal just above 2^-126.
    assert_eq!(
        neon_fpscr64(0xffbb, 0x2501, 0, pack32([0x7e80_0000, 0xfe80_0000])),
        (pack32([0, 0x8000_0000]), UFC)
    );
    assert_eq!(
        neon_fpscr64(0xffbb, 0x2501, 0, pack32([0x7e7f_ffff, one])).1,
        0
    );
    // Smallest normal seeds near 2^126, no overflow; zero and the
    // flushed subnormal give signed infinity with DZC (and IDC).
    assert_eq!(
        neon_fpscr64(0xffbb, 0x2501, 0, pack32([0x0080_0000, one])),
        (pack32([0x7e7f_8000, 0x3f7f_8000]), 0)
    );
    assert_eq!(
        neon_fpscr64(0xffbb, 0x2501, 0, pack32([0x7f80_0001, 0xffc0_0000])),
        (pack32([0x7fc0_0000, 0x7fc0_0000]), IOC)
    );
    // vrsqrte.f32 d2, d1 (0xffbb, 0x2581): exponent parity picks the
    // scaled range, so 2.0 and 8.0 seed through the odd arm.
    assert_eq!(
        neon_fpscr64(0xffbb, 0x2581, 0, pack32([one, 2.0f32.to_bits()])),
        (pack32([0x3f7f_8000, 0x3f34_8000]), 0)
    );
    assert_eq!(
        neon_fpscr64(0xffbb, 0x2581, 0, pack32([4.0f32.to_bits(), 16.0f32.to_bits()])),
        (pack32([0x3eff_8000, 0x3e7f_8000]), 0)
    );
    assert_eq!(
        neon_fpscr64(0xffbb, 0x2581, 0, pack32([3.0f32.to_bits(), 8.0f32.to_bits()])),
        (pack32([0x3f13_8000, 0x3eb4_8000]), 0)
    );
    // Negative finite and -inf are the default NaN with IOC; -0 and a
    // flushed negative subnormal are -inf with DZC (and IDC), no IOC.
    assert_eq!(
        neon_fpscr64(0xffbb, 0x2581, 0, pack32([0xc080_0000, 0xff80_0000])),
        (pack32([0x7fc0_0000, 0x7fc0_0000]), IOC)
    );
    assert_eq!(
        neon_fpscr64(0xffbb, 0x2581, 0, pack32([0x8000_0000, 0x8000_0001])),
        (pack32([0xff80_0000, 0xff80_0000]), DZC | IDC)
    );
    assert_eq!(
        neon_fpscr64(0xffbb, 0x2581, 0, pack32([0x7f80_0000, one])),
        (pack32([0, 0x3f7f_8000]), 0)
    );
    // Unsigned forms share the seed core and raise no flags:
    // vrecpe.u32 d2, d1 (0xffbb, 0x2401), vrsqrte.u32 (0xffbb, 0x2481).
    assert_eq!(
        neon_fpscr64(0xffbb, 0x2401, 0, pack32([0x8000_0000, 0xc000_0000])),
        (pack32([0xff80_0000, 0xaa80_0000]), 0)
    );
    assert_eq!(
        neon_fpscr64(0xffbb, 0x2401, 0, pack32([0x7fff_ffff, 0xffff_ffff])),
        (pack32([0xffff_ffff, 0x8000_0000]), 0)
    );
    assert_eq!(
        neon_fpscr64(0xffbb, 0x2481, 0, pack32([0x4000_0000, 0x8000_0000])),
        (pack32([0xff80_0000, 0xb480_0000]), 0)
    );
    assert_eq!(
        neon_fpscr64(0xffbb, 0x2481, 0, pack32([0x3fff_ffff, 0xffff_ffff])),
        (pack32([0xffff_ffff, 0x8000_0000]), 0)
    );
    // Quad forms: vrecpe.f32 q1, q0 (0xffbb, 0x2540) and
    // vrecpe.u32 q1, q0 (0xffbb, 0x2440), all four lanes seeded.
    assert_eq!(
        neon_fpscr_q(
            0xffbb,
            0x2540,
            pack32([one, 2.0f32.to_bits()]),
            pack32([4.0f32.to_bits(), 0.5f32.to_bits()])
        ),
        (
            pack32([0x3f7f_8000, 0x3eff_8000]),
            pack32([0x3e7f_8000, 0x3fff_8000]),
            0
        )
    );
    assert_eq!(
        neon_fpscr_q(
            0xffbb,
            0x2440,
            pack32([0x8000_0000, 0]),
            pack32([0xc000_0000, 0xffff_ffff])
        ),
        (
            pack32([0xff80_0000, 0xffff_ffff]),
            pack32([0xaa80_0000, 0x8000_0000]),
            0
        )
    );
}

#[test]
#[ignore = "Dynarmic NEON estimate/polynomial result diverges from the retired transpiler"]
fn neon_polynomial_multiply_p8() {
    // Carry-less (GF(2)) byte multiply: each result bit is the XOR of the
    // operand bit pairs at that degree, no carries. `vmul.p8` keeps the low
    // byte, `vmull.p8` widens each pair to a 16-bit lane. Integer operation:
    // FPSCR is untouched. Encodings cross-checked with clang -mcpu=cortex-a9.
    let a = u64::from_le_bytes([0xff, 0x80, 0x57, 0x01, 0x00, 0x53, 0x1b, 0x80]);
    let b = u64::from_le_bytes([0xff, 0x80, 0x83, 0xff, 0xff, 0xca, 0x02, 0x02]);
    // vmul.p8 d2, d0, d1 (0xff00, 0x2911): low bytes of
    // 0x5555, 0x4000, 0x2b79, 0x00ff, 0, 0x3f7e, 0x0036, 0x0100.
    assert_eq!(
        neon_fpscr64(0xff00, 0x2911, a, b),
        (
            u64::from_le_bytes([0x55, 0x00, 0x79, 0xff, 0x00, 0x7e, 0x36, 0x00]),
            0
        )
    );
    // vmull.p8 q1, d0, d1 (0xef80, 0x2e01): the full widening products,
    // one 16-bit lane per byte pair, in order.
    assert_eq!(
        neon_fpscr_q(0xef80, 0x2e01, a, b),
        (
            u64::from_le_bytes([0x55, 0x55, 0x00, 0x40, 0x79, 0x2b, 0xff, 0x00]),
            u64::from_le_bytes([0x00, 0x00, 0x7e, 0x3f, 0x36, 0x00, 0x00, 0x01]),
            0
        )
    );
    // vmul.p8 q2, q0, q1 (0xff00, 0x4952): all sixteen lanes, and the
    // aliased vmul.p8 q0, q0, q1 (0xff00, 0x0952) reads both sources
    // before writing the destination.
    let qa: [u8; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
    let qb: [u8; 16] = [
        0xff, 0x80, 0x83, 0x01, 0x53, 0xca, 0x1b, 0x02, 0xff, 0x80, 0x83, 0x01, 0x53, 0xca, 0x1b,
        0x02,
    ];
    let want: [u8; 16] = [
        0x00, 0x80, 0x06, 0x03, 0x4c, 0xe2, 0x5a, 0x0e, 0xf8, 0x80, 0x1e, 0x0b, 0xd4, 0xb2, 0x82,
        0x1e,
    ];
    for (hw2, dst) in [(0x4952u16, 8u8), (0x0952, 0)] {
        let code: Vec<u8> = [0xff00, hw2, 0x4770]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let abi = HostAbi::default();
        let mut vm =
            Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
        for (n, bytes) in qa.chunks(4).chain(qb.chunks(4)).enumerate() {
            vm.set_s(
                n as u8,
                f32::from_bits(u32::from_le_bytes(bytes.try_into().unwrap())),
            );
        }
        vm.call(BASE).expect("run");
        for (n, bytes) in want.chunks(4).enumerate() {
            assert_eq!(
                vm.get_s_bits(dst + n as u8),
                u32::from_le_bytes(bytes.try_into().unwrap())
            );
        }
    }
    // The same word in ARM mode: vmul.p8 d2, d0, d1; bx lr.
    let code: Vec<u8> = [0xf300_2911u32, 0xe12f_ff1e]
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    let abi = HostAbi::default();
    let mut vm =
        Vm::new(&code, BASE, false, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
    for (n, w) in [a as u32, (a >> 32) as u32, b as u32, (b >> 32) as u32]
        .iter()
        .enumerate()
    {
        vm.set_s(n as u8, f32::from_bits(*w));
    }
    vm.call(BASE).expect("run");
    assert_eq!(
        u64::from(vm.get_s_bits(4)) | (u64::from(vm.get_s_bits(5)) << 32),
        u64::from_le_bytes([0x55, 0x00, 0x79, 0xff, 0x00, 0x7e, 0x36, 0x00])
    );
    // No .p16 form exists on this core, and the long form has no U variant:
    // size != 0 or U set stays refused rather than running as something else.
    assert!(neon_refused(0xff10, 0x2911)); // vmul.p16 shape (size 01)
    assert!(neon_refused(0xef90, 0x2e01)); // vmull.p16 shape (size 01)
    assert!(neon_refused(0xff80, 0x2e01)); // vmull.p8 with U set
    assert!(neon_refused(0xef80, 0x2d01)); // vmull opcode 1101, unallocated
}

#[test]
#[ignore = "Dynarmic FPSCR/FTZ semantics diverge from the retired transpiler"]
fn neon_ftz_conversions_and_abs_neg() {
    const IDC: u32 = 1 << 7;
    let sub_min = 1u32;
    let sub_max = 0x007f_ffff;
    // vcvt.s32.f32 d2, d1 (0xffbb, 0x2701): subnormal inputs flush to zero (IDC).
    assert_eq!(
        neon_fpscr64(0xffbb, 0x2701, 0, pack32([sub_min, sub_max | 0x8000_0000])),
        (pack32([0, 0]), IDC)
    );
    assert_eq!(
        neon_fpscr64(
            0xffbb,
            0x2701,
            0,
            pack32([1.5f32.to_bits(), (-1.5f32).to_bits()])
        ),
        (pack32([1, (-1i32) as u32]), 1 << 4)
    );
    // vcvt.u32.f32 d2, d1 (0xffbb, 0x2781).
    assert_eq!(
        neon_fpscr64(0xffbb, 0x2781, 0, pack32([sub_min, 2.5f32.to_bits()])),
        (pack32([0, 2]), IDC | (1 << 4))
    );
    // vcvt.f32.s32 d2, d1 (0xffbb, 0x2601): integer inputs raise nothing, even when
    // their bit patterns look subnormal as floats.
    assert_eq!(
        neon_fpscr64(0xffbb, 0x2601, 0, pack32([1, (-1i32) as u32])),
        (pack32([1.0f32.to_bits(), (-1.0f32).to_bits()]), 0)
    );
    // vcvt.f16.f32 d2, q0 (0xffb6, 0x2600): subnormals become f16 zero (IDC); 2^-14 is
    // the smallest normal half.
    assert_eq!(
        neon_fpscr64(
            0xffb6,
            0x2600,
            pack32([sub_min, 1.0f32.to_bits()]),
            pack32([sub_min | 0x8000_0000, 0x3880_0000])
        ),
        (0x0400_8000_3c00_0000, IDC)
    );
    assert_eq!(
        neon_fpscr64(
            0xffb6,
            0x2600,
            pack32([1.0f32.to_bits(), 2.0f32.to_bits()]),
            pack32([0.5f32.to_bits(), (-1.0f32).to_bits()])
        ),
        (0xbc00_3800_4000_3c00, 0)
    );
    // vcvt.f32.f16 q1, d1 (0xffb6, 0x2701): half inputs NEVER flush — the smallest
    // subnormal half converts to 2^-24 with no IDC.
    let (lo, hi, flags) = neon_fpscr_q(
        0xffb6,
        0x2701,
        0,
        0x0000_8001_3c00_0001, // halves [0x0001, 0x3c00, 0x8001, 0x0000]
    );
    assert_eq!(
        (lo, hi),
        (
            pack32([0x3380_0000, 0x3f80_0000]),
            pack32([0xb380_0000, 0])
        )
    );
    assert_eq!(flags, 0);
    // vabs.f32 d2, d1 (0xffb9, 0x2701) and vneg.f32 d2, d1 (0xffb9, 0x2781) are not
    // floating-point operations: subnormals survive, untouched, with no flags — not
    // even IDC, and no IOC for a signaling NaN.
    assert_eq!(
        neon_fpscr64(0xffb9, 0x2701, 0, pack32([sub_min | 0x8000_0000, 1.0f32.to_bits()])),
        (pack32([sub_min, 1.0f32.to_bits()]), 0)
    );
    assert_eq!(
        neon_fpscr64(0xffb9, 0x2781, 0, pack32([sub_min, (-1.0f32).to_bits()])),
        (pack32([sub_min | 0x8000_0000, 1.0f32.to_bits()]), 0)
    );
    assert_eq!(
        neon_fpscr64(0xffb9, 0x2701, 0, pack32([0x7f80_0001, 1.0f32.to_bits()])),
        (pack32([0x7f80_0001, 1.0f32.to_bits()]), 0)
    );
}

#[test]
#[ignore = "Dynarmic FPSCR/FTZ semantics diverge from the retired transpiler"]
fn neon_ftz_vabd_f32() {
    const IDC: u32 = 1 << 7;
    const IOC: u32 = 1;
    const OFC: u32 = 1 << 2;
    const UFC: u32 = 1 << 3;
    const IXC: u32 = 1 << 4;
    let one = 1.0f32.to_bits();
    let two = 2.0f32.to_bits();
    let three = 3.0f32.to_bits();
    let inf = f32::INFINITY.to_bits();
    let sub_min = 1u32; // 2^-149, the smallest subnormal
    let sub_max = 0x007f_ffff; // 2^-126 - 2^-149, the largest subnormal
    let min_norm = 0x0080_0000; // 2^-126
    let nan = |bits: u32| (bits & 0x7fff_ffff) > 0x7f80_0000;
    // vabd.f32 d2, d0, d1 (0xff20, 0x2d01): |a - b|, the difference judged exactly
    // as for vsub, then the absolute value. Lane 1 is the (1, 1) -> +0 control.
    assert_eq!(
        neon_fpscr64(0xff20, 0x2d01, pack32([three, one]), pack32([one, one])),
        (pack32([two, 0]), 0)
    );
    assert_eq!(
        neon_fpscr64(0xff20, 0x2d01, pack32([one, one]), pack32([three, one])),
        (pack32([two, 0]), 0)
    );
    // A subnormal in either slot flushes to signed zero and raises IDC only; the
    // flushed difference is an exact zero either way.
    assert_eq!(
        neon_fpscr64(0xff20, 0x2d01, pack32([sub_min, one]), pack32([0, one])),
        (pack32([0, 0]), IDC)
    );
    assert_eq!(
        neon_fpscr64(0xff20, 0x2d01, pack32([0, one]), pack32([sub_min, one])),
        (pack32([0, 0]), IDC)
    );
    assert_eq!(
        neon_fpscr64(0xff20, 0x2d01, pack32([sub_max, one]), pack32([0, one])),
        (pack32([0, 0]), IDC)
    );
    assert_eq!(
        neon_fpscr64(0xff20, 0x2d01, pack32([sub_min | 0x8000_0000, one]), pack32([0, one])),
        (pack32([0, 0]), IDC)
    );
    assert_eq!(
        neon_fpscr64(0xff20, 0x2d01, pack32([0, one]), pack32([sub_max | 0x8000_0000, one])),
        (pack32([0, 0]), IDC)
    );
    assert_eq!(
        neon_fpscr64(0xff20, 0x2d01, pack32([sub_max, one]), pack32([sub_min, one])),
        (pack32([0, 0]), IDC)
    );
    // Overflow: |MAX - (-MAX)| is +inf with OFC and IXC together, either sign order.
    assert_eq!(
        neon_fpscr64(0xff20, 0x2d01, pack32([f32::MAX.to_bits(), one]), pack32([f32::MAX.to_bits() | 0x8000_0000, one])),
        (pack32([inf, 0]), OFC | IXC)
    );
    assert_eq!(
        neon_fpscr64(0xff20, 0x2d01, pack32([f32::MAX.to_bits() | 0x8000_0000, one]), pack32([f32::MAX.to_bits(), one])),
        (pack32([inf, 0]), OFC | IXC)
    );
    // Opposite infinities subtract to an infinity: no OFC (an input is not finite).
    assert_eq!(
        neon_fpscr64(0xff20, 0x2d01, pack32([inf, one]), pack32([inf | 0x8000_0000, one])),
        (pack32([inf, 0]), 0)
    );
    assert_eq!(
        neon_fpscr64(0xff20, 0x2d01, pack32([inf | 0x8000_0000, one]), pack32([inf, one])),
        (pack32([inf, 0]), 0)
    );
    // Equal infinities subtract to NaN: IOC, no IDC.
    let (r, flags) =
        neon_fpscr64(0xff20, 0x2d01, pack32([inf, one]), pack32([inf, one]));
    assert!(nan((r & 0xffff_ffff) as u32));
    assert_eq!(flags, IOC);
    let (r, flags) = neon_fpscr64(
        0xff20,
        0x2d01,
        pack32([inf | 0x8000_0000, one]),
        pack32([inf | 0x8000_0000, one]),
    );
    assert!(nan((r & 0xffff_ffff) as u32));
    assert_eq!(flags, IOC);
    // A signaling NaN input raises IOC (and only IOC); a quiet NaN raises nothing.
    let (r, flags) =
        neon_fpscr64(0xff20, 0x2d01, pack32([0x7f80_0001, one]), pack32([one, one]));
    assert!(nan((r & 0xffff_ffff) as u32));
    assert_eq!(flags, IOC);
    let (r, flags) =
        neon_fpscr64(0xff20, 0x2d01, pack32([one, one]), pack32([0x7f80_0001, one]));
    assert!(nan((r & 0xffff_ffff) as u32));
    assert_eq!(flags, IOC);
    assert_eq!(
        neon_fpscr64(0xff20, 0x2d01, pack32([0x7fc0_0000, one]), pack32([one, one])).1,
        0
    );
    assert_eq!(
        neon_fpscr64(0xff20, 0x2d01, pack32([one, one]), pack32([0x7fc0_0000, one])).1,
        0
    );
    // An exact tiny difference flushes to +0 with UFC and NO IXC, either sign:
    // (2^-126 + 2^-149) - 2^-126 = 2^-149, and the reverse is -2^-149.
    assert_eq!(
        neon_fpscr64(0xff20, 0x2d01, pack32([0x0080_0001, one]), pack32([min_norm, one])),
        (pack32([0, 0]), UFC)
    );
    assert_eq!(
        neon_fpscr64(0xff20, 0x2d01, pack32([min_norm, one]), pack32([0x0080_0001, one])),
        (pack32([0, 0]), UFC)
    );
    // Just above the minimum normal the difference is exact and raises nothing.
    assert_eq!(
        neon_fpscr64(0xff20, 0x2d01, pack32([0x0080_0001, one]), pack32([0, one])),
        (pack32([0x0080_0001, 0]), 0)
    );
    // Equal inputs give +0 silently, whatever the zeros' signs.
    assert_eq!(
        neon_fpscr64(0xff20, 0x2d01, pack32([one, one]), pack32([one, one])),
        (pack32([0, 0]), 0)
    );
    assert_eq!(
        neon_fpscr64(0xff20, 0x2d01, pack32([0x8000_0000, one]), pack32([0, one])),
        (pack32([0, 0]), 0)
    );
    assert_eq!(
        neon_fpscr64(0xff20, 0x2d01, pack32([0, one]), pack32([0x8000_0000, one])),
        (pack32([0, 0]), 0)
    );
    // An inexact normal difference raises IXC only: 1 - (-2^-24) ties to 1.0, and
    // (2^-126 + 2^-149) - (-2^-126) = 2^-125 + 2^-149 ties to 2^-125.
    assert_eq!(
        neon_fpscr64(0xff20, 0x2d01, pack32([one, one]), pack32([0x3380_0000 | 0x8000_0000, one])),
        (pack32([one, 0]), IXC)
    );
    assert_eq!(
        neon_fpscr64(0xff20, 0x2d01, pack32([0x0080_0001, one]), pack32([min_norm | 0x8000_0000, one])),
        (pack32([0x0100_0000, 0]), IXC)
    );
    // Q form, all four lanes: vabd.f32 q2, q0, q1 (0xff20, 0x4d42). Q1 needs seeding
    // too, so this runs its own closure over S0-S7 and reads back Q2 (S8-S11).
    let run_q = |a_lo: u64, a_hi: u64, b_lo: u64, b_hi: u64| {
        let code: Vec<u8> = [0xff20u16, 0x4d42, 0xeef1, 0x0a10, 0x4770]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let abi = HostAbi::default();
        let mut vm =
            Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
        for (n, w) in [
            a_lo as u32,
            (a_lo >> 32) as u32,
            a_hi as u32,
            (a_hi >> 32) as u32,
            b_lo as u32,
            (b_lo >> 32) as u32,
            b_hi as u32,
            (b_hi >> 32) as u32,
        ]
        .iter()
        .enumerate()
        {
            vm.set_s(n as u8, f32::from_bits(*w));
        }
        vm.call(BASE).expect("run");
        (
            u64::from(vm.get_s_bits(8)) | (u64::from(vm.get_s_bits(9)) << 32),
            u64::from(vm.get_s_bits(10)) | (u64::from(vm.get_s_bits(11)) << 32),
            vm.get_reg(0),
        )
    };
    let (lo, hi, flags) = run_q(
        pack32([three, (-1.0f32).to_bits()]),
        pack32([sub_min, (-2.0f32).to_bits()]),
        pack32([one, three]),
        pack32([0, (-5.0f32).to_bits()]),
    );
    assert_eq!((lo, hi), (pack32([two, 4.0f32.to_bits()]), pack32([0, three])));
    assert_eq!(flags, IDC);
}

/// Run `vabdl/vabal.{s,u}32 q2, d0, d1; bx lr`, returning Q2 as two i64 lanes.
/// Thumb 3-different-lengths form (yaxpeax-arm rev `1f09ab4`, `decode_neon_3diff`):
/// `hw1 = (U ? 0xffa0 : 0xefa0) | Vn`, `hw2 = 0x4000 | (B << 8) | Vm`, with
/// U = bit12 of hw1 (the sign), size `0b10` (32-bit), B = 0b0111 for VABDL and
/// 0b0101 for VABAL, Vd = 4 (Q2), Vn = 0 (d0), Vm = 1 (d1), bit6 of hw2 = 0
/// (the 3-diff route). Q2 is used so the VABAL accumulator does not overlap
/// either source; the aliasing case below uses Q0 on purpose.
fn vabd_wide32(signed: bool, acc: bool, a: [u32; 2], b: [u32; 2], acc_init: [u64; 2]) -> [u64; 2] {
    let hw1: u16 = if signed { 0xefa0 } else { 0xffa0 };
    let hw2: u16 = 0x4000 | ((if acc { 0b0101 } else { 0b0111 }) << 8) | 0x0001;
    let code: Vec<u8> = [hw1, hw2, 0x4770]
        .iter()
        .flat_map(|h| h.to_le_bytes())
        .collect();
    let abi = HostAbi::default();
    let mut vm =
        Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
    // S0-S1 = a (d0), S2-S3 = b (d1), S8-S11 = the destination (Q2), which is
    // also the VABAL accumulator.
    for (n, w) in [0u8, 1, 2, 3, 8, 9, 10, 11].iter().zip(
        [
            a[0],
            a[1],
            b[0],
            b[1],
            acc_init[0] as u32,
            (acc_init[0] >> 32) as u32,
            acc_init[1] as u32,
            (acc_init[1] >> 32) as u32,
        ]
        .iter(),
    ) {
        vm.set_s(*n, f32::from_bits(*w));
    }
    vm.call(BASE).expect("run");
    [
        u64::from(vm.get_s_bits(8)) | (u64::from(vm.get_s_bits(9)) << 32),
        u64::from(vm.get_s_bits(10)) | (u64::from(vm.get_s_bits(11)) << 32),
    ]
}

#[test]
fn neon_wide_abd_s32_u32() {
    // Expected values are computed here from the widened difference, not copied
    // from the emitter: s32 lanes sign-extend, u32 lanes zero-extend, the
    // difference is taken in i64 (it always fits), then the absolute value.
    let expect = |signed: bool, a: [u32; 2], b: [u32; 2], acc: [u64; 2]| {
        let mut out = [0u64; 2];
        for lane in 0..2 {
            let d = if signed {
                (a[lane] as i32 as i64 - b[lane] as i32 as i64).unsigned_abs()
            } else {
                (a[lane] as i64 - b[lane] as i64).unsigned_abs()
            };
            out[lane] = acc[lane].wrapping_add(d);
        }
        out
    };
    let zero = [0u64; 2];
    // s32 VABDL: ordinary values both orders, equal inputs, zero.
    assert_eq!(
        vabd_wide32(true, false, [3, (-1i32) as u32], [1, 3], zero),
        expect(true, [3, (-1i32) as u32], [1, 3], zero)
    );
    assert_eq!(
        vabd_wide32(true, false, [1, 3], [3, (-1i32) as u32], zero),
        [2, 4]
    );
    assert_eq!(vabd_wide32(true, false, [5, 5], [5, 5], zero), [0, 0]);
    assert_eq!(vabd_wide32(true, false, [0, 0], [0, 0], zero), [0, 0]);
    // s32 VABDL: the INT32_MIN extremes. |INT32_MIN - 0| = 2^31, and
    // |INT32_MIN - INT32_MAX| = 2^32 - 1: both need the full 64-bit lane, and
    // neither fits in the 32-bit element the narrow VABD would produce.
    assert_eq!(
        vabd_wide32(
            true,
            false,
            [i32::MIN as u32, i32::MAX as u32],
            [0, 0],
            zero
        ),
        [0x8000_0000, 0x7fff_ffff]
    );
    assert_eq!(
        vabd_wide32(
            true,
            false,
            [i32::MIN as u32, 5],
            [i32::MAX as u32, (-5i32) as u32],
            zero
        ),
        [0xffff_ffff, 10]
    );
    assert_eq!(
        vabd_wide32(true, false, [0, (-1i32) as u32], [0, 0], zero),
        [0, 1]
    );
    // u32 VABDL: the unsigned extremes mirror the signed ones.
    assert_eq!(
        vabd_wide32(false, false, [0, 5], [u32::MAX, 0], zero),
        [0xffff_ffff, 5]
    );
    assert_eq!(
        vabd_wide32(false, false, [0x8000_0000, 1], [0, u32::MAX], zero),
        [0x8000_0000, 0xffff_fffe]
    );
    assert_eq!(vabd_wide32(false, false, [7, 7], [7, 7], zero), [0, 0]);
    // s32 VABAL: the accumulator adds the widened difference, including an
    // INT32_MIN lane and a wrap past i64::MAX (VABAL wraps, it does not saturate).
    assert_eq!(
        vabd_wide32(true, true, [3, (-1i32) as u32], [1, 3], [100, 1000]),
        [102, 1004]
    );
    assert_eq!(
        vabd_wide32(
            true,
            true,
            [i32::MIN as u32, i32::MIN as u32],
            [0, 0],
            [0, 5]
        ),
        [0x8000_0000, 0x8000_0005]
    );
    assert_eq!(
        vabd_wide32(true, true, [1, 0], [0, 0], [i64::MAX as u64, 7]),
        [i64::MIN as u64, 7]
    );
    // u32 VABAL, including a wrap past u64::MAX.
    assert_eq!(
        vabd_wide32(false, true, [0, 10], [u32::MAX, 0], [1, 2]),
        [0x1_0000_0000, 12]
    );
    assert_eq!(
        vabd_wide32(false, true, [1, 0], [0, 0], [u64::MAX, 0]),
        [0, 0]
    );
    // Aliasing: `vabal.s32 q0, d0, d1` reads the accumulator from Q0 itself,
    // whose low half IS the first source (d0). The emitter copies both sources
    // to locals before reading the accumulator, so the accumulate must see the
    // original Q0: low lane = d0's bits as an i64, high lane = d1's bits.
    // (0xefa0, 0x0501): VABAL, Vd = 0 (Q0), Vm = 1 (d1).
    let code: Vec<u8> = [0xefa0u16, 0x0501, 0x4770]
        .iter()
        .flat_map(|h| h.to_le_bytes())
        .collect();
    let abi = HostAbi::default();
    let mut vm =
        Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
    for (n, w) in [3u32, (-1i32) as u32, 1, 3].iter().enumerate() {
        vm.set_s(n as u8, f32::from_bits(*w));
    }
    vm.call(BASE).expect("run");
    let lo = u64::from(vm.get_s_bits(0)) | (u64::from(vm.get_s_bits(1)) << 32);
    let hi = u64::from(vm.get_s_bits(2)) | (u64::from(vm.get_s_bits(3)) << 32);
    assert_eq!(lo, 0xffff_ffff_0000_0003u64.wrapping_add(2));
    assert_eq!(hi, 0x0000_0003_0000_0001u64.wrapping_add(4));
}

/// Run `vpaddl/vpadal.{s,u}32 d2, d0; bx lr`, returning d2 as one i64 lane.
/// Thumb two-register-misc form (yaxpeax-arm rev `1f09ab4`,
/// `decode_neon_2misc`): `hw1 = 0xffb8` (size bits[3:2] = `0b10` -> 32-bit,
/// class bit set), `hw2 = (Vd << 12) | (sub << 7) | Vm`, with sub `0b00100` /
/// `0b00101` for VPADDL s/u and `0b01100` / `0b01101` for VPADAL s/u. All four
/// D-form words below are cross-checked against NDK r28c clang
/// `-march=armv7-a -mfpu=neon` objdump output.
fn vpadl32_d(signed: bool, acc: bool, a: [u32; 2], acc_init: u64) -> u64 {
    let sub: u16 = match (acc, signed) {
        (false, true) => 0b00100,
        (false, false) => 0b00101,
        (true, true) => 0b01100,
        (true, false) => 0b01101,
    };
    let hw2: u16 = (2 << 12) | (sub << 7);
    let code: Vec<u8> = [0xffb8u16, hw2, 0x4770]
        .iter()
        .flat_map(|h| h.to_le_bytes())
        .collect();
    let abi = HostAbi::default();
    let mut vm =
        Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
    // S0-S1 = a (d0), S4-S5 = the destination (d2), also the VPADAL accumulator.
    for (n, w) in [a[0], a[1], acc_init as u32, (acc_init >> 32) as u32]
        .iter()
        .enumerate()
    {
        let s = if n < 2 { n } else { n + 2 };
        vm.set_s(s as u8, f32::from_bits(*w));
    }
    vm.call(BASE).expect("run");
    u64::from(vm.get_s_bits(4)) | (u64::from(vm.get_s_bits(5)) << 32)
}

/// Run `vpaddl/vpadal.{s,u}32 q2, q0; bx lr`, returning Q2 as two i64 lanes.
/// Same encoding as `vpadl32_d` with the Q bit (hw2 bit6) set and Vd = 4 (Q2).
fn vpadl32_q(signed: bool, acc: bool, a: [u32; 4], acc_init: [u64; 2]) -> [u64; 2] {
    let sub: u16 = match (acc, signed) {
        (false, true) => 0b00100,
        (false, false) => 0b00101,
        (true, true) => 0b01100,
        (true, false) => 0b01101,
    };
    let hw2: u16 = (4 << 12) | (sub << 7) | (1 << 6);
    let code: Vec<u8> = [0xffb8u16, hw2, 0x4770]
        .iter()
        .flat_map(|h| h.to_le_bytes())
        .collect();
    let abi = HostAbi::default();
    let mut vm =
        Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
    // S0-S3 = a (q0), S8-S11 = the destination (Q2), also the VPADAL accumulator.
    for (n, w) in [0u8, 1, 2, 3, 8, 9, 10, 11].iter().zip(
        [
            a[0],
            a[1],
            a[2],
            a[3],
            acc_init[0] as u32,
            (acc_init[0] >> 32) as u32,
            acc_init[1] as u32,
            (acc_init[1] >> 32) as u32,
        ]
        .iter(),
    ) {
        vm.set_s(*n, f32::from_bits(*w));
    }
    vm.call(BASE).expect("run");
    [
        u64::from(vm.get_s_bits(8)) | (u64::from(vm.get_s_bits(9)) << 32),
        u64::from(vm.get_s_bits(10)) | (u64::from(vm.get_s_bits(11)) << 32),
    ]
}

#[test]
fn neon_pairlong_s32_u32() {
    // Expected values are computed here from the widened pairwise sums, not
    // copied from the emitter: s32 lanes sign-extend, u32 lanes zero-extend,
    // each adjacent pair adds in i64 (it always fits), VPADAL adds the
    // accumulator with wrapping arithmetic.
    let expect = |signed: bool, a: &[u32], acc: &[u64]| -> Vec<u64> {
        a.chunks(2)
            .enumerate()
            .map(|(j, pair)| {
                let ext = |w: u32| -> i64 {
                    if signed {
                        w as i32 as i64
                    } else {
                        w as i64
                    }
                };
                acc[j].wrapping_add((ext(pair[0]) + ext(pair[1])) as u64)
            })
            .collect()
    };
    let zero1 = [0u64; 1];
    let zero2 = [0u64; 2];
    // D-form VPADDL s32: ordinary values both orders, equal inputs, zero.
    assert_eq!(
        vpadl32_d(true, false, [3, (-1i32) as u32], 0),
        expect(true, &[3, (-1i32) as u32], &zero1)[0]
    );
    assert_eq!(vpadl32_d(true, false, [(-1i32) as u32, 3], 0), 2);
    assert_eq!(vpadl32_d(true, false, [5, 5], 0), 10);
    assert_eq!(vpadl32_d(true, false, [0, 0], 0), 0);
    // D-form VPADDL s32: the INT32_MIN extremes. [MIN, MIN] sums to -2^32,
    // [MIN, MAX] to -1, [MAX, MAX] to 2^32 - 2: none fits in the 32-bit
    // element the narrow VPADD would produce.
    assert_eq!(
        vpadl32_d(true, false, [i32::MIN as u32, i32::MIN as u32], 0),
        0xffff_ffff_0000_0000
    );
    assert_eq!(
        vpadl32_d(true, false, [i32::MIN as u32, i32::MAX as u32], 0),
        u64::MAX
    );
    assert_eq!(
        vpadl32_d(true, false, [i32::MAX as u32, i32::MAX as u32], 0),
        0xffff_fffe
    );
    assert_eq!(
        vpadl32_d(true, false, [i32::MIN as u32, 0], 0),
        0xffff_ffff_8000_0000
    );
    // D-form VPADDL u32: the unsigned extremes mirror the signed ones.
    assert_eq!(vpadl32_d(false, false, [0, u32::MAX], 0), 0xffff_ffff);
    assert_eq!(
        vpadl32_d(false, false, [u32::MAX, u32::MAX], 0),
        0x1_ffff_fffe
    );
    assert_eq!(vpadl32_d(false, false, [0x8000_0000, 0], 0), 0x8000_0000);
    assert_eq!(vpadl32_d(false, false, [7, 7], 0), 14);
    // D-form VPADAL s32: the accumulator adds the widened sum, including a
    // wrap past i64::MAX (VPADAL wraps, it does not saturate).
    assert_eq!(
        vpadl32_d(true, true, [3, (-1i32) as u32], 100),
        expect(true, &[3, (-1i32) as u32], &[100])[0]
    );
    assert_eq!(
        vpadl32_d(true, true, [i32::MIN as u32, i32::MIN as u32], 0),
        0xffff_ffff_0000_0000
    );
    assert_eq!(
        vpadl32_d(true, true, [1, 0], i64::MAX as u64),
        i64::MIN as u64
    );
    assert_eq!(vpadl32_d(true, true, [1, 1], u64::MAX), 1);
    // D-form VPADAL u32, including a wrap past u64::MAX.
    assert_eq!(vpadl32_d(false, true, [0, u32::MAX], 1), 0x1_0000_0000);
    assert_eq!(vpadl32_d(false, true, [1, 0], u64::MAX), 0);
    // Q-form VPADDL: four lanes widen into two i64 lanes.
    // [MIN, MAX] -> -1, [3, -1] -> 2.
    assert_eq!(
        vpadl32_q(
            true,
            false,
            [i32::MIN as u32, i32::MAX as u32, 3, (-1i32) as u32],
            zero2
        ),
        [u64::MAX, 2]
    );
    assert_eq!(
        vpadl32_q(false, false, [0, u32::MAX, u32::MAX, u32::MAX], zero2),
        [0xffff_ffff, 0x1_ffff_fffe]
    );
    // Q-form VPADAL, including a wrap in the high lane only.
    assert_eq!(vpadl32_q(true, true, [1, 2, 3, 4], [10, 20]), [13, 27]);
    assert_eq!(
        vpadl32_q(true, true, [0, 0, 1, 0], [0, i64::MAX as u64]),
        [0, i64::MIN as u64]
    );
    // Aliasing: `vpadal.s32 d0, d0` reads the accumulator from d0 itself, whose
    // bits ARE the source lanes. The emitter parks the source before reading
    // the accumulator, so the accumulate must see the original d0:
    // low = 0xffff_ffff_0000_0003 + 2. (0xffb8, 0x0600): VPADAL, Vd = 0, Vm = 0.
    let code: Vec<u8> = [0xffb8u16, 0x0600, 0x4770]
        .iter()
        .flat_map(|h| h.to_le_bytes())
        .collect();
    let abi = HostAbi::default();
    let mut vm =
        Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
    for (n, w) in [3u32, (-1i32) as u32].iter().enumerate() {
        vm.set_s(n as u8, f32::from_bits(*w));
    }
    vm.call(BASE).expect("run");
    assert_eq!(
        u64::from(vm.get_s_bits(0)) | (u64::from(vm.get_s_bits(1)) << 32),
        0xffff_ffff_0000_0005
    );
    // Aliasing, Q-form: `vpadal.s32 q0, q0` (0xffb8, 0x0640). Accumulator
    // lanes are the original q0 as i64s; pair sums are [2, 4].
    let code: Vec<u8> = [0xffb8u16, 0x0640, 0x4770]
        .iter()
        .flat_map(|h| h.to_le_bytes())
        .collect();
    let mut vm =
        Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
    for (n, w) in [3u32, (-1i32) as u32, 1, 3].iter().enumerate() {
        vm.set_s(n as u8, f32::from_bits(*w));
    }
    vm.call(BASE).expect("run");
    assert_eq!(
        u64::from(vm.get_s_bits(0)) | (u64::from(vm.get_s_bits(1)) << 32),
        0xffff_ffff_0000_0005
    );
    assert_eq!(
        u64::from(vm.get_s_bits(2)) | (u64::from(vm.get_s_bits(3)) << 32),
        0x0000_0003_0000_0005
    );
    // 8/16-bit control: the pre-existing path is untouched.
    // `vpaddl.s16 d2, d0`: lanes [1, 2, 3, 4] widen into [3, 7].
    assert_eq!(
        neon64(0xffb4, 0x2200, pack16([1, 2, 3, 4]), 0),
        pack32([3, 7])
    );
    // Integer NEON never touches the FPSCR cumulative bits: a VPADDL over
    // subnormal float bit patterns leaves FPSCR at 0.
    assert_eq!(
        fpscr_after_neon64(0xffb8, 0x2200, 0x0000_0001_0000_0001, 0),
        0
    );
}

/// True when the transpiler refuses to build a VM for one Thumb NEON
/// instruction (the whole block fails at build time, it does not trap at run).
fn neon_refused(hw1: u16, hw2: u16) -> bool {
    let code: Vec<u8> = [hw1, hw2, 0x4770]
        .iter()
        .flat_map(|h| h.to_le_bytes())
        .collect();
    let abi = HostAbi::default();
    Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).is_err()
}

/// `vabs.s64` / `vneg.s64` are not ARMv7 NEON instructions: the decoder lifts
/// them as `Unary` with a 64-bit element, but the assembler rejects both, and
/// the emitter would run them as `i64x2.abs` / `i64x2.neg`. The gate refuses
/// the 64-bit form. Thumb two-register-misc form (yaxpeax-arm rev `1f09ab4`,
/// `decode_neon_2misc`): `hw1 = 0xffbd` (size bits[3:2] = `0b11` -> 64-bit,
/// B bits[1:0] = `0b01`), `hw2 = (Vd << 12) | (sub << 7) | Vm` with sub
/// `0b00110` for VABS and `0b00111` for VNEG. The rejected words below are the
/// s32 control words with only the size field changed, cross-checked against
/// NDK r28c clang objdump output for the s32 forms.
#[test]
#[ignore = "transpiler refusal expectation; Dynarmic decodes differently"]
fn vabs_vneg_s64_refused_while_s32_and_f32_run() {
    assert!(neon_refused(0xffbd, 0x2300)); // vabs.s64 d2, d0
    assert!(neon_refused(0xffbd, 0x2380)); // vneg.s64 d2, d0
    assert!(neon_refused(0xffbd, 0x2340)); // vabs.s64 q2, q0 (Q bit set)

    // Controls: the 32-bit integer and f32 forms still build and run.
    assert_eq!(
        neon64(0xffb9, 0x2300, pack32([(-5i32) as u32, 7]), 0),
        pack32([5, 7])
    );
    assert_eq!(
        neon64(0xffb9, 0x2380, pack32([(-5i32) as u32, 7]), 0),
        pack32([5, (-7i32) as u32])
    );
    assert_eq!(
        neon64(
            0xffb9,
            0x2700,
            pack32([(-1.5f32).to_bits(), 2.5f32.to_bits()]),
            0
        ),
        pack32([(1.5f32).to_bits(), 2.5f32.to_bits()])
    );
}

/// `vacge.f16` / `vacgt.f16` are not ARMv7 NEON instructions on this target
/// (no half-precision arithmetic): the decoder lifts them as `CmpAbs`, but
/// the assembler rejects both, and the emitter would run them as f32 lane
/// compares over f16 lanes. The gate refuses the f16 form. Thumb
/// three-same form (yaxpeax-arm rev `1f09ab4`, `decode_neon_3same` compare
/// table): `hw1 = 0xff10` for VACGE / `0xff30` for VACGT (size bits[5:4] =
/// `0b01` / `0b11` -> f16, U bit12 set), `hw2 = 0x2e11` (Vd = 2, B = `1110`,
/// bit4 = 1, Vm = 1). The rejected words below are the f32 control words
/// with only the size field changed, cross-checked against NDK r28c clang
/// objdump output for the f32 forms.
#[test]
#[ignore = "transpiler refusal expectation; Dynarmic decodes differently"]
fn vacge_vacgt_f16_refused_while_f32_runs() {
    assert!(neon_refused(0xff10, 0x2e11)); // vacge.f16 d2, d0, d1
    assert!(neon_refused(0xff30, 0x2e11)); // vacgt.f16 d2, d0, d1
    assert!(neon_refused(0xff10, 0x2e51)); // vacge.f16 q2, q0, q1 (Q bit set)

    // Controls: the f32 forms still build and run: a = [2.0, 1.0],
    // b = [1.0, 1.0], so `|a| >= |b|` is [true, true] and `|a| > |b|` is
    // [true, false].
    let a = pack32([2.0f32.to_bits(), 1.0f32.to_bits()]);
    let b = pack32([1.0f32.to_bits(), 1.0f32.to_bits()]);
    assert_eq!(neon64(0xff00, 0x2e11, a, b), pack32([u32::MAX, u32::MAX]));
    assert_eq!(neon64(0xff20, 0x2e11, a, b), pack32([u32::MAX, 0]));
}

