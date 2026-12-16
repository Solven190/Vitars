use super::*;

#[test]
fn fpscr_half_narrow_rmode() {
    // FPSCR.RMode (bits 23:22) for the scalar f32 -> f16 narrow,
    // DDI0406C FPSingleToHalf (A2-91) and "Floating-point
    // exceptions": RN ties to even, RP toward +inf, RM toward -inf,
    // RZ toward zero, in both AHP modes. Overflow is judged on the
    // result after rounding with unbounded exponent range, so the
    // threshold moves: RN at 65520, rounding away from zero just
    // above the 65504 maximum, truncating at 65536 (Table 2.8's
    // MaxNorm default); AHP saturation likewise at 131040, just
    // above 131008, or 131072, raising IOC only. Tininess is
    // judged before rounding, so UFC is mode-independent. NaN and
    // infinity inputs do not read RMode, widening is exact in every
    // mode, and NEON stays RN under the standard FPSCR value.
    // Expectations pre-computed with exact arithmetic over
    // structured, boundary and random finite values in all modes
    // (stage2-fpscr-halfrmode-sim.py).
    const IOC: u32 = 1;
    const OFC: u32 = 1 << 2;
    const UFC: u32 = 1 << 3;
    const IXC: u32 = 1 << 4;
    const IDC: u32 = 1 << 7;
    const AHP: u32 = 1 << 26;
    const DN: u32 = 1 << 25;
    const RP: u32 = 1 << 22;
    const RM: u32 = 2 << 22;
    const RZ: u32 = 3 << 22;
    const FLAGS: u32 = IOC | (1 << 1) | OFC | UFC | IXC | IDC;
    // Scalar narrowing vcvtb.f16.f32 s7, s0 (0xeef3, 0x3a40).
    let narrow = |seed: u32, a: u32| -> (u32, u32) {
        let code: Vec<u8> = [0xeee1u16, 0x1a10, 0xeef3, 0x3a40, 0xeef1, 0x0a10, 0x4770]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let abi = HostAbi::default();
        let mut vm =
            Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
        vm.set_reg(1, seed);
        vm.set_s(0, f32::from_bits(a));
        vm.call(BASE).expect("run");
        (vm.get_s_bits(7) & 0xffff, vm.get_reg(0) & FLAGS)
    };
    // Scalar narrowing vcvtt.f16.f32 s7, s0 (0xeef3, 0x3ac0), top
    // half, s7 preset.
    let narrow_top = |seed: u32, a: u32, s7init: u32| -> (u32, u32) {
        let code: Vec<u8> = [0xeee1u16, 0x1a10, 0xeef3, 0x3ac0, 0xeef1, 0x0a10, 0x4770]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let abi = HostAbi::default();
        let mut vm =
            Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
        vm.set_reg(1, seed);
        vm.set_s(0, f32::from_bits(a));
        vm.set_s(7, f32::from_bits(s7init));
        vm.call(BASE).expect("run");
        (vm.get_s_bits(7), vm.get_reg(0) & FLAGS)
    };
    // Aliasing vcvtb.f16.f32 s0, s0 (0xeeb3, 0x0a40).
    let alias = |seed: u32, a: u32| -> (u32, u32) {
        let code: Vec<u8> = [0xeee1u16, 0x1a10, 0xeeb3, 0x0a40, 0xeef1, 0x0a10, 0x4770]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let abi = HostAbi::default();
        let mut vm =
            Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
        vm.set_reg(1, seed);
        vm.set_s(0, f32::from_bits(a));
        vm.call(BASE).expect("run");
        (vm.get_s_bits(0), vm.get_reg(0) & FLAGS)
    };
    // Scalar widening vcvtb.f32.f16 s7, s0 (0xeef2, 0x3a40).
    let widen = |seed: u32, a: u32| -> (u32, u32) {
        let code: Vec<u8> = [0xeee1u16, 0x1a10, 0xeef2, 0x3a40, 0xeef1, 0x0a10, 0x4770]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let abi = HostAbi::default();
        let mut vm =
            Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
        vm.set_reg(1, seed);
        vm.set_s(0, f32::from_bits(a));
        vm.call(BASE).expect("run");
        (vm.get_s_bits(7), vm.get_reg(0) & FLAGS)
    };

    // Controls: exact values raise no IXC in any mode, and RN is
    // unchanged.
    assert_eq!(narrow(0, 0x3f80_1000), (0x3c00, IXC)); // RN tie to even
    assert_eq!(narrow(RP, 0x3f80_0000), (0x3c00, 0)); // 1.0 exact
    assert_eq!(narrow(RM, 0xbf80_0000), (0xbc00, 0));
    assert_eq!(narrow(RP, 0x477f_e000), (0x7bff, 0)); // 65504 exact
    assert_eq!(narrow(RM, 0xc77f_e000), (0xfbff, 0));
    assert_eq!(narrow(RZ, 0x8000_0000), (0x8000, 0)); // -0
    // Ties and inexact normals, both signs: the directed modes
    // break the tie toward their infinity or toward zero.
    assert_eq!(narrow(RP, 0x3f80_1000), (0x3c01, IXC));
    assert_eq!(narrow(RM, 0x3f80_1000), (0x3c00, IXC));
    assert_eq!(narrow(RZ, 0x3f80_1000), (0x3c00, IXC));
    assert_eq!(narrow(RP, 0xbf80_1000), (0xbc00, IXC));
    assert_eq!(narrow(RM, 0xbf80_1000), (0xbc01, IXC));
    assert_eq!(narrow(RZ, 0xbf80_1000), (0xbc00, IXC));
    assert_eq!(narrow(RP, 0x3f80_3000), (0x3c02, IXC)); // tie, odd kept
    assert_eq!(narrow(RZ, 0x3f80_3000), (0x3c01, IXC));
    assert_eq!(narrow(RP, 0xbf80_3000), (0xbc01, IXC));
    assert_eq!(narrow(RM, 0xbf80_3000), (0xbc02, IXC));
    assert_eq!(narrow(RP, 0x3f80_0800), (0x3c01, IXC)); // below the tie
    assert_eq!(narrow(RZ, 0x3f80_0800), (0x3c00, IXC));
    assert_eq!(narrow(RM, 0xbf80_0800), (0xbc01, IXC));
    assert_eq!(narrow(RZ, 0x3f80_1800), (0x3c00, IXC)); // past the tie
    // Overflow, AHP=0: just above 65504 overflows only when
    // rounding away from zero; 65520 only under RN and away from
    // zero; 65536 in every mode, to infinity or the maximum.
    assert_eq!(narrow(RP, 0x477f_e001), (0x7c00, OFC | IXC));
    assert_eq!(narrow(RM, 0x477f_e001), (0x7bff, IXC));
    assert_eq!(narrow(RZ, 0x477f_e001), (0x7bff, IXC));
    assert_eq!(narrow(RP, 0xc77f_e001), (0xfbff, IXC));
    assert_eq!(narrow(RM, 0xc77f_e001), (0xfc00, OFC | IXC));
    assert_eq!(narrow(RZ, 0xc77f_e001), (0xfbff, IXC));
    assert_eq!(narrow(RP, 0x477f_f000), (0x7c00, OFC | IXC)); // 65520
    assert_eq!(narrow(RM, 0x477f_f000), (0x7bff, IXC));
    assert_eq!(narrow(RZ, 0x477f_f000), (0x7bff, IXC));
    assert_eq!(narrow(RP, 0xc77f_f000), (0xfbff, IXC));
    assert_eq!(narrow(RM, 0xc77f_f000), (0xfc00, OFC | IXC));
    assert_eq!(narrow(RZ, 0xc77f_f000), (0xfbff, IXC));
    assert_eq!(narrow(RP, 0x4780_0000), (0x7c00, OFC | IXC)); // 65536
    assert_eq!(narrow(RM, 0x4780_0000), (0x7bff, OFC | IXC));
    assert_eq!(narrow(RZ, 0x4780_0000), (0x7bff, OFC | IXC));
    assert_eq!(narrow(RP, 0xc780_0000), (0xfbff, OFC | IXC));
    assert_eq!(narrow(RM, 0xc780_0000), (0xfc00, OFC | IXC));
    assert_eq!(narrow(RZ, 0xc780_0000), (0xfbff, OFC | IXC));
    assert_eq!(narrow(RZ, 0x4780_1000), (0x7bff, OFC | IXC)); // 65568
    assert_eq!(narrow(RZ, 0x7f7f_ffff), (0x7bff, OFC | IXC)); // max f32
    assert_eq!(narrow(RP, 0xff7f_ffff), (0xfbff, OFC | IXC));
    assert_eq!(narrow(RM, 0xff7f_ffff), (0xfc00, OFC | IXC));
    // Tiny inputs: tininess before rounding in every mode, so
    // UFC+IXC throughout; the directed result may be the minimum
    // subnormal, the minimum normal, or a signed zero.
    assert_eq!(narrow(RP, 0x387f_e000), (0x0400, UFC | IXC)); // midpoint
    assert_eq!(narrow(RM, 0x387f_e000), (0x03ff, UFC | IXC));
    assert_eq!(narrow(RZ, 0x387f_e000), (0x03ff, UFC | IXC));
    assert_eq!(narrow(RP, 0xb87f_e000), (0x83ff, UFC | IXC));
    assert_eq!(narrow(RM, 0xb87f_e000), (0x8400, UFC | IXC));
    assert_eq!(narrow(RZ, 0xb87f_e000), (0x83ff, UFC | IXC));
    assert_eq!(narrow(RP, 0x3300_0000), (0x0001, UFC | IXC)); // 2^-25
    assert_eq!(narrow(RM, 0x3300_0000), (0x0000, UFC | IXC));
    assert_eq!(narrow(RZ, 0x3300_0000), (0x0000, UFC | IXC));
    assert_eq!(narrow(RP, 0xb300_0000), (0x8000, UFC | IXC));
    assert_eq!(narrow(RM, 0xb300_0000), (0x8001, UFC | IXC));
    assert_eq!(narrow(RP, 0x0000_0001), (0x0001, UFC | IXC)); // f32 subnormal
    assert_eq!(narrow(RZ, 0x0000_0001), (0x0000, UFC | IXC));
    assert_eq!(narrow(RM, 0x8000_0001), (0x8001, UFC | IXC));
    assert_eq!(narrow(RP, 0x8000_0001), (0x8000, UFC | IXC));
    assert_eq!(narrow(RP, 0x3380_0000), (0x0001, 0)); // 2^-24 exact
    assert_eq!(narrow(RM, 0x387f_c000), (0x03ff, 0)); // max subnormal
    assert_eq!(narrow(RZ, 0x3880_0080), (0x0400, IXC)); // above 2^-14
    assert_eq!(narrow(RP, 0x3880_0080), (0x0401, IXC));
    assert_eq!(narrow(RP, 0xb880_0080), (0x8400, IXC));
    assert_eq!(narrow(RZ, 0x33c0_0000), (0x0001, UFC | IXC)); // 3*2^-25
    assert_eq!(narrow(RP, 0x33c0_0000), (0x0002, UFC | IXC));
    // AHP: directed rounding in the exponent-31 range, and the
    // saturation threshold moves as the overflow one does; a
    // truncating value between 131008 and 131072 yields the
    // maximum with IXC only, saturation itself IOC only.
    assert_eq!(narrow(AHP | RP, 0x4780_1000), (0x7c01, IXC)); // 65568 tie
    assert_eq!(narrow(AHP | RZ, 0x4780_1000), (0x7c00, IXC));
    assert_eq!(narrow(AHP | RM, 0xc780_1000), (0xfc01, IXC));
    assert_eq!(narrow(AHP | RP, 0xc780_1000), (0xfc00, IXC));
    assert_eq!(narrow(AHP | RP, 0x477f_e001), (0x7c00, IXC)); // past 65504
    assert_eq!(narrow(AHP | RZ, 0x477f_f000), (0x7bff, IXC)); // 65520
    assert_eq!(narrow(AHP | RP, 0x477f_f000), (0x7c00, IXC));
    assert_eq!(narrow(AHP | RM, 0xc77f_f000), (0xfc00, IXC));
    assert_eq!(narrow(AHP | RP, 0xc77f_f000), (0xfbff, IXC));
    assert_eq!(narrow(AHP | RP, 0x47ff_e001), (0x7fff, IOC)); // past 131008
    assert_eq!(narrow(AHP | RM, 0x47ff_e001), (0x7fff, IXC));
    assert_eq!(narrow(AHP | RZ, 0x47ff_e001), (0x7fff, IXC));
    assert_eq!(narrow(AHP | RP, 0xc7ff_e001), (0xffff, IXC));
    assert_eq!(narrow(AHP | RM, 0xc7ff_e001), (0xffff, IOC));
    assert_eq!(narrow(AHP | RP, 0x47ff_f000), (0x7fff, IOC)); // 131040
    assert_eq!(narrow(AHP | RZ, 0x47ff_f000), (0x7fff, IXC));
    assert_eq!(narrow(AHP | RP, 0xc7ff_f000), (0xffff, IXC));
    assert_eq!(narrow(AHP | RM, 0xc7ff_f000), (0xffff, IOC));
    assert_eq!(narrow(AHP | RZ, 0x4800_0000), (0x7fff, IOC)); // 131072
    assert_eq!(narrow(AHP | RP, 0x4800_0000), (0x7fff, IOC));
    assert_eq!(narrow(AHP | RP, 0xc800_0000), (0xffff, IOC));
    assert_eq!(narrow(AHP | RP, 0x47ff_e000), (0x7fff, 0)); // 131008 exact
    assert_eq!(narrow(AHP | RP, 0x3300_0000), (0x0001, UFC | IXC));
    assert_eq!(narrow(AHP | RM, 0xb300_0000), (0x8001, UFC | IXC));
    // NaN and infinity inputs ignore RMode, DN and AHP included.
    assert_eq!(narrow(RP, 0x7f80_0000), (0x7c00, 0));
    assert_eq!(narrow(RZ, 0xff80_0000), (0xfc00, 0));
    assert_eq!(narrow(RM, 0x7fc0_0001), (0x7e00, 0));
    assert_eq!(narrow(RP, 0x7f80_0001), (0x7e00, IOC)); // signaling
    assert_eq!(narrow(DN | RZ, 0xffc0_0001), (0x7e00, 0));
    assert_eq!(narrow(AHP | RP, 0x7f80_0000), (0x7fff, IOC));
    assert_eq!(narrow(AHP | RZ, 0xff80_0000), (0xffff, IOC));
    assert_eq!(narrow(AHP | RM, 0x7fc0_0001), (0x0000, IOC));
    // vcvtt keeps the low half; aliasing reads the input first.
    assert_eq!(narrow_top(RP, 0x3f80_1000, 0xbeef), (0x3c01_beef, IXC));
    assert_eq!(narrow_top(AHP | RZ, 0x47ff_f000, 0xbeef), (0x7fff_beef, IXC));
    assert_eq!(alias(RP, 0x3f80_1000), (0x3f80_3c01, IXC));
    assert_eq!(alias(RZ, 0x4780_0000), (0x4780_7bff, OFC | IXC));
    // Widening is exact: RMode changes neither value nor flags.
    assert_eq!(widen(RP, 0x3c01), (0x3f80_2000, 0));
    assert_eq!(widen(RZ, 0x0001), (0x3380_0000, 0));
    assert_eq!(widen(AHP | RM, 0x7fff), (0x47ff_e000, 0));
    assert_eq!(widen(RP, 0x7c00), (0x7f80_0000, 0));
    // NEON vcvt.f16.f32 d2, q0 (0xffb6, 0x2600) stays RN under a
    // seeded RMode, lanes bit-identical to the RN result.
    let neon = |seed: u32, lanes: [u32; 4]| -> ([u16; 4], u32) {
        let code: Vec<u8> = [0xeee1u16, 0x1a10, 0xffb6, 0x2600, 0xeef1, 0x0a10, 0x4770]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let abi = HostAbi::default();
        let mut vm =
            Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
        vm.set_reg(1, seed);
        for (n, w) in lanes.iter().enumerate() {
            vm.set_s(n as u8, f32::from_bits(*w));
        }
        vm.set_s(4, f32::from_bits(0xdead_beef));
        vm.set_s(5, f32::from_bits(0xdead_beef));
        vm.call(BASE).expect("run");
        let (lo, hi) = (vm.get_s_bits(4), vm.get_s_bits(5));
        (
            [lo as u16, (lo >> 16) as u16, hi as u16, (hi >> 16) as u16],
            vm.get_reg(0) & FLAGS,
        )
    };
    assert_eq!(
        neon(RP, [0x3f80_1000, 0x477f_e001, 0x3300_0000, 0xbf80_1000]),
        ([0x3c00, 0x7bff, 0x0000, 0xbc00], IXC | UFC)
    );
    assert_eq!(
        neon(AHP | RZ, [0x47ff_e001, 0x4780_1000, 0x3f80_0000, 0x8000_0000]),
        ([0x7fff, 0x7c00, 0x3c00, 0x8000], IXC)
    );
}

#[test]
#[ignore = "Dynarmic FPSCR/FTZ semantics diverge from the retired transpiler"]
fn fpscr_add_sub_rmode() {
    // FPSCR.RMode (bits 23:22) for scalar vadd/vsub, f32 and f64,
    // DDI0406C "Floating-point arithmetic" and "Floating-point
    // exceptions": RN ties to even, RP toward +inf, RM toward -inf,
    // RZ toward zero. Overflow is judged on the result after
    // rounding with unbounded exponent range, so the threshold
    // moves: RN at the midpoint above the maximum finite value, a
    // ceil-magnitude mode just above the maximum (to infinity), a
    // truncate-magnitude mode at the next grid point past it (to
    // the maximum, Table 2.8's MaxNorm default; below that grid
    // point the maximum with IXC only). IXC is mode-independent,
    // UFC keeps tininess before rounding (an inexact tiny sum
    // cannot occur: an exact sum below the minimum normal is a
    // multiple of the minimum subnormal), and an exact zero from
    // opposite-sign operands is -0 under RM, +0 otherwise. FZ
    // flushes inputs first (IDC) and a tiny exact result after
    // (UFC, no IXC); DN canonicalizes NaN results in every mode;
    // NEON add/subtract stays RN under the standard FPSCR value.
    // Expectations pre-computed with exact arithmetic over
    // structured and random operand pairs in all modes
    // (stage2-fpscr-rmodeadd-sim.py).
    const IOC: u32 = 1;
    const OFC: u32 = 1 << 2;
    const UFC: u32 = 1 << 3;
    const IXC: u32 = 1 << 4;
    const IDC: u32 = 1 << 7;
    const DN: u32 = 1 << 25;
    const FZ: u32 = 1 << 24;
    const RP: u32 = 1 << 22;
    const RM: u32 = 2 << 22;
    const RZ: u32 = 3 << 22;
    const FLAGS: u32 = IOC | (1 << 1) | OFC | UFC | IXC | IDC;
    // vmsr fpscr, r1; vadd/vsub.f32 s7, s0, s1; vmrs r0, fpscr; bx lr
    let add32 = |seed: u32, sub: bool, a: u32, b: u32| -> (u32, u32) {
        let hw2: u16 = if sub { 0x3a60 } else { 0x3a20 };
        let code: Vec<u8> = [0xeee1u16, 0x1a10, 0xee70, hw2, 0xeef1, 0x0a10, 0x4770]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let abi = HostAbi::default();
        let mut vm =
            Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
        vm.set_reg(1, seed);
        vm.set_s(0, f32::from_bits(a));
        vm.set_s(1, f32::from_bits(b));
        vm.call(BASE).expect("run");
        (vm.get_s_bits(7), vm.get_reg(0) & FLAGS)
    };
    // vmsr fpscr, r1; vadd/vsub.f64 d2, d0, d1; vmrs r0, fpscr; bx lr
    let add64 = |seed: u32, sub: bool, a: u64, b: u64| -> (u64, u32) {
        let hw2: u16 = if sub { 0x2b41 } else { 0x2b01 };
        let code: Vec<u8> = [0xeee1u16, 0x1a10, 0xee30, hw2, 0xeef1, 0x0a10, 0x4770]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let abi = HostAbi::default();
        let mut vm =
            Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
        vm.set_reg(1, seed);
        for (n, w) in [a as u32, (a >> 32) as u32, b as u32, (b >> 32) as u32]
            .iter()
            .enumerate()
        {
            vm.set_s(n as u8, f32::from_bits(*w));
        }
        vm.call(BASE).expect("run");
        (
            u64::from(vm.get_s_bits(4)) | (u64::from(vm.get_s_bits(5)) << 32),
            vm.get_reg(0) & FLAGS,
        )
    };
    let one = 0x3f80_0000u32;
    let max = 0x7f7f_ffffu32;
    let inf = 0x7f80_0000u32;
    // Controls: exact results and RN are unchanged in every mode.
    assert_eq!(add32(0, false, one, 0x3380_0000), (one, IXC)); // RN tie to even
    assert_eq!(add32(RP, false, one, one), (0x4000_0000, 0));
    assert_eq!(add32(RM, true, one, 0x3f00_0000), (0x3f00_0000, 0));
    assert_eq!(add32(RZ, false, max, 0), (max, 0));
    assert_eq!(add32(RP, false, 0x0080_0000, 0x007f_ffff), (0x00ff_ffff, 0));
    // Ties and lost tiny operands, both signs: the directed modes
    // break the tie toward their infinity or toward zero, and a
    // tiny operand lost under RN still steps the directed result.
    assert_eq!(add32(RP, false, one, 0x3380_0000), (one + 1, IXC)); // 1 + 2^-24
    assert_eq!(add32(RM, false, one, 0x3380_0000), (one, IXC));
    assert_eq!(add32(RZ, false, one, 0x3380_0000), (one, IXC));
    assert_eq!(add32(RP, false, one + 1, 0x3380_0000), (one + 2, IXC)); // tie, odd kept
    assert_eq!(add32(RZ, false, one + 1, 0x3380_0000), (one + 1, IXC));
    assert_eq!(add32(RM, false, one + 1, 0x3380_0000), (one + 1, IXC));
    assert_eq!(add32(RP, false, one, 0x3380_0001), (one + 1, IXC)); // past the tie
    assert_eq!(add32(RZ, false, one, 0x3380_0001), (one, IXC));
    assert_eq!(add32(RP, false, one, 1), (one + 1, IXC)); // 1 + min subnormal
    assert_eq!(add32(RZ, false, one, 1), (one, IXC));
    assert_eq!(add32(RM, true, one, 0x3300_0000), (0x3f7f_ffff, IXC)); // 1 - 2^-25
    assert_eq!(add32(RP, true, one, 0x3300_0000), (one, IXC));
    assert_eq!(add32(RZ, true, one, 0x3300_0000), (0x3f7f_ffff, IXC));
    assert_eq!(add32(RM, true, one | 0x8000_0000, 1), (0xbf80_0001, IXC)); // -1 - tiny
    assert_eq!(add32(RP, true, one | 0x8000_0000, 1), (0xbf80_0000, IXC));
    assert_eq!(add32(RZ, true, one | 0x8000_0000, 1), (0xbf80_0000, IXC));
    assert_eq!(add32(RP, true, one | 0x8000_0000, 0x3380_0000), (0xbf80_0000, IXC));
    assert_eq!(add32(RM, true, one | 0x8000_0000, 0x3380_0000), (0xbf80_0001, IXC));
    assert_eq!(add32(RZ, true, one | 0x8000_0000, 0x3380_0000), (0xbf80_0000, IXC));
    // Overflow: just above the maximum overflows only rounding
    // away from zero; the midpoint only under RN and away from
    // zero; the next grid point in every mode, to infinity or the
    // maximum. 2^102/2^103/2^104 are the quarter/half/full ulp of
    // the maximum.
    assert_eq!(add32(RP, false, max, 0x7280_0000), (inf, OFC | IXC));
    assert_eq!(add32(RM, false, max, 0x7280_0000), (max, IXC));
    assert_eq!(add32(RZ, false, max, 0x7280_0000), (max, IXC));
    assert_eq!(add32(RP, false, max, one), (inf, OFC | IXC));
    assert_eq!(add32(RP, false, max, 0x7300_0000), (inf, OFC | IXC)); // midpoint
    assert_eq!(add32(RM, false, max, 0x7300_0000), (max, IXC));
    assert_eq!(add32(RZ, false, max, 0x7300_0000), (max, IXC));
    assert_eq!(add32(0, false, max, 0x7300_0000), (inf, OFC | IXC));
    assert_eq!(add32(RP, false, max, 0x7380_0000), (inf, OFC | IXC)); // next grid
    assert_eq!(add32(RM, false, max, 0x7380_0000), (max, OFC | IXC));
    assert_eq!(add32(RZ, false, max, 0x7380_0000), (max, OFC | IXC));
    assert_eq!(add32(RZ, false, max, max), (max, OFC | IXC));
    assert_eq!(add32(RP, false, max, max), (inf, OFC | IXC));
    assert_eq!(add32(RP, true, max | 0x8000_0000, 0x7280_0000), (max | 0x8000_0000, IXC));
    assert_eq!(add32(RM, true, max | 0x8000_0000, 0x7280_0000), (inf | 0x8000_0000, OFC | IXC));
    assert_eq!(add32(RZ, true, max | 0x8000_0000, 0x7300_0000), (max | 0x8000_0000, IXC));
    assert_eq!(add32(RP, true, max | 0x8000_0000, 0x7380_0000), (max | 0x8000_0000, OFC | IXC));
    assert_eq!(add32(RM, true, max | 0x8000_0000, max), (inf | 0x8000_0000, OFC | IXC));
    // Tiny and subnormal results are exact in every mode: no UFC,
    // no IXC, no step. Inexact just above the minimum normal
    // raises IXC only.
    assert_eq!(add32(RP, true, 0x0080_0000, 0x007f_ffff), (1, 0));
    assert_eq!(add32(RM, true, 0x0080_0000, 0x007f_ffff), (1, 0));
    assert_eq!(add32(RZ, false, 0x007f_ffff, 1), (0x0080_0000, 0));
    assert_eq!(add32(RP, false, 0x0100_0000, 1), (0x0100_0001, IXC));
    assert_eq!(add32(RZ, false, 0x0100_0000, 1), (0x0100_0000, IXC));
    assert_eq!(add32(RM, true, 0x0100_0000, 1), (0x00ff_ffff, 0));
    // Exact zeros: opposite-sign operands give -0 under RM only;
    // same-sign zeros keep their sign in every mode.
    assert_eq!(add32(RM, true, one, one), (0x8000_0000, 0));
    assert_eq!(add32(RP, true, one, one), (0, 0));
    assert_eq!(add32(RZ, true, one, one), (0, 0));
    assert_eq!(add32(0, true, one, one), (0, 0));
    assert_eq!(add32(RM, false, 0, 0x8000_0000), (0x8000_0000, 0));
    assert_eq!(add32(RP, false, 0, 0x8000_0000), (0, 0));
    assert_eq!(add32(RM, false, 0x8000_0000, 0x8000_0000), (0x8000_0000, 0));
    assert_eq!(add32(RZ, false, 0x8000_0000, 0x8000_0000), (0x8000_0000, 0));
    assert_eq!(add32(RM, true, 0x8000_0000, 0), (0x8000_0000, 0));
    assert_eq!(add32(RM, true, 0, 0x8000_0000), (0, 0)); // +0 - (-0) = +0
    // Infinity and NaN operands ignore RMode; DN canonicalizes
    // the NaN result in every mode, IOC unchanged.
    assert_eq!(add32(RZ, false, inf, one), (inf, 0));
    assert_eq!(add32(RM, false, inf, one), (inf, 0));
    assert_eq!(add32(RP, false, inf | 0x8000_0000, one), (inf | 0x8000_0000, 0));
    let (r, flags) = add32(RP, true, inf, inf);
    assert!((r & 0x7fff_ffff) > inf);
    assert_eq!(flags, IOC);
    assert_eq!(add32(DN | RP, true, inf, inf), (0x7fc0_0000, IOC));
    assert_eq!(add32(DN | RZ, false, 0x7f80_0001, one), (0x7fc0_0000, IOC));
    assert_eq!(add32(DN | RM, false, 0xffc0_0001, one), (0x7fc0_0000, 0));
    let (r, flags) = add32(RZ, false, 0x7f80_0001, one);
    assert!((r & 0x7fff_ffff) > inf);
    assert_eq!(flags, IOC);
    // FZ composes: inputs flush first (IDC, judged on the flushed
    // operands), a tiny exact result flushes after with UFC and
    // no IXC, its sign the exact sum's in every mode.
    assert_eq!(add32(FZ | RP, false, 1, one), (one, IDC));
    assert_eq!(add32(FZ | RM, true, 0x0080_0000, 0x007f_ffff), (0x0080_0000, IDC));
    assert_eq!(add32(FZ | RP, true, 0x0100_0000, 0x00ff_ffff), (0, UFC));
    assert_eq!(add32(FZ | RM, true, 0x0100_0000, 0x00ff_ffff), (0, UFC));
    assert_eq!(add32(FZ | RM, false, 0x8100_0000, 0x00ff_ffff), (0x8000_0000, UFC));
    assert_eq!(add32(FZ | RP, false, 0x8100_0000, 0x00ff_ffff), (0x8000_0000, UFC));
    assert_eq!(add32(FZ | RM, true, one, one), (0x8000_0000, 0));
    assert_eq!(add32(FZ | DN | RP, true, inf, inf), (0x7fc0_0000, IOC));
    // Aliasing: the destination may be either operand, including
    // the RM exact-zero case.
    let alias32 = |seed: u32, hw1: u16, hw2: u16, a: u32, b: u32| -> (u32, u32, u32) {
        let code: Vec<u8> = [0xeee1u16, 0x1a10, hw1, hw2, 0xeef1, 0x0a10, 0x4770]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let abi = HostAbi::default();
        let mut vm =
            Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
        vm.set_reg(1, seed);
        vm.set_s(0, f32::from_bits(a));
        vm.set_s(1, f32::from_bits(b));
        vm.call(BASE).expect("run");
        (vm.get_s_bits(0), vm.get_s_bits(1), vm.get_reg(0) & FLAGS)
    };
    // vadd.f32 s0, s0, s1 (0xee30, 0x0a20); vadd.f32 s1, s0, s1
    // (0xee70, 0x0a20); vsub forms differ by 0x40 in the second
    // halfword.
    assert_eq!(alias32(RP, 0xee30, 0x0a20, one, 0x3380_0000), (one + 1, 0x3380_0000, IXC));
    assert_eq!(alias32(RP, 0xee70, 0x0a20, one, 1), (one, one + 1, IXC));
    assert_eq!(alias32(RM, 0xee30, 0x0a60, one, one), (0x8000_0000, one, 0));
    assert_eq!(alias32(RZ, 0xee70, 0x0a20, max, 0x7300_0000), (max, max, IXC));
    // vmul rounds per RMode (see fpscr_mul_rmode): (1 + 2^-12)^2
    // ties half an ulp above the even neighbour, so RP steps up.
    let mul32 = |seed: u32, a: u32, b: u32| -> (u32, u32) {
        let code: Vec<u8> = [0xeee1u16, 0x1a10, 0xee60, 0x3a20, 0xeef1, 0x0a10, 0x4770]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let abi = HostAbi::default();
        let mut vm =
            Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
        vm.set_reg(1, seed);
        vm.set_s(0, f32::from_bits(a));
        vm.set_s(1, f32::from_bits(b));
        vm.call(BASE).expect("run");
        (vm.get_s_bits(7), vm.get_reg(0) & FLAGS)
    };
    assert_eq!(mul32(RP, 0x3f80_0800, 0x3f80_0800), (0x3f80_1001, IXC));

    // Double precision: the same rules on the f64 grid.
    let one64 = 0x3ff0_0000_0000_0000u64;
    let max64 = 0x7fef_ffff_ffff_ffffu64;
    let inf64 = 0x7ff0_0000_0000_0000u64;
    assert_eq!(add64(0, false, one64, 0x3ca0_0000_0000_0000), (one64, IXC)); // RN tie
    assert_eq!(add64(RP, false, one64, one64), (0x4000_0000_0000_0000, 0));
    assert_eq!(add64(RP, false, one64, 0x3ca0_0000_0000_0000), (one64 + 1, IXC));
    assert_eq!(add64(RM, false, one64, 0x3ca0_0000_0000_0000), (one64, IXC));
    assert_eq!(add64(RZ, false, one64 + 1, 0x3ca0_0000_0000_0000), (one64 + 1, IXC));
    assert_eq!(add64(RP, false, one64 + 1, 0x3ca0_0000_0000_0000), (one64 + 2, IXC));
    assert_eq!(add64(RP, false, one64, 1), (one64 + 1, IXC)); // 1 + min subnormal
    assert_eq!(add64(RM, true, one64, 0x3c90_0000_0000_0000), (0x3fef_ffff_ffff_ffff, IXC));
    assert_eq!(add64(RP, true, one64, 0x3c90_0000_0000_0000), (one64, IXC));
    // Overflow: 2^969/2^970/2^971 are the quarter/half/full ulp of
    // the maximum.
    assert_eq!(add64(RP, false, max64, 0x7c80_0000_0000_0000), (inf64, OFC | IXC));
    assert_eq!(add64(RM, false, max64, 0x7c80_0000_0000_0000), (max64, IXC));
    assert_eq!(add64(RZ, false, max64, 0x7c90_0000_0000_0000), (max64, IXC)); // midpoint
    assert_eq!(add64(0, false, max64, 0x7c90_0000_0000_0000), (inf64, OFC | IXC));
    assert_eq!(add64(RZ, false, max64, 0x7ca0_0000_0000_0000), (max64, OFC | IXC));
    assert_eq!(add64(RM, false, max64, max64), (max64, OFC | IXC));
    assert_eq!(add64(RP, true, max64 | 0x8000_0000_0000_0000, 0x7c80_0000_0000_0000),
        (max64 | 0x8000_0000_0000_0000, IXC));
    assert_eq!(add64(RM, true, max64 | 0x8000_0000_0000_0000, 0x7c80_0000_0000_0000),
        (inf64 | 0x8000_0000_0000_0000, OFC | IXC));
    assert_eq!(add64(RP, true, max64 | 0x8000_0000_0000_0000, 0x7ca0_0000_0000_0000),
        (max64 | 0x8000_0000_0000_0000, OFC | IXC));
    // Near-maximum opposite-sign cancellation: the exact sum is a
    // tie half an ulp below the RN result in magnitude, with one
    // operand at the maximum. The TwoSum intermediate `s - a`
    // overflows when the smaller operand comes first, so the
    // direction must not be read from an unordered error term;
    // both operand orders, add and subtract forms, and all modes
    // must agree. Flags are IXC throughout (no OFC: the sum is
    // far below the overflow threshold).
    let near = 0x7fd0_0000_0000_0003u64;
    let sign64 = 0x8000_0000_0000_0000u64;
    assert_eq!(add64(RP, true, near, max64), (0xffe7_ffff_ffff_fffd, IXC));
    assert_eq!(add64(RZ, true, near, max64), (0xffe7_ffff_ffff_fffd, IXC));
    assert_eq!(add64(RM, true, near, max64), (0xffe7_ffff_ffff_fffe, IXC));
    assert_eq!(add64(0, true, near, max64), (0xffe7_ffff_ffff_fffe, IXC));
    assert_eq!(add64(RP, false, near, max64 | sign64), (0xffe7_ffff_ffff_fffd, IXC));
    assert_eq!(add64(RZ, false, near, max64 | sign64), (0xffe7_ffff_ffff_fffd, IXC));
    assert_eq!(add64(RM, false, near, max64 | sign64), (0xffe7_ffff_ffff_fffe, IXC));
    assert_eq!(add64(RM, true, near | sign64, max64 | sign64), (0x7fe7_ffff_ffff_fffd, IXC));
    assert_eq!(add64(RZ, true, near | sign64, max64 | sign64), (0x7fe7_ffff_ffff_fffd, IXC));
    assert_eq!(add64(RP, true, near | sign64, max64 | sign64), (0x7fe7_ffff_ffff_fffe, IXC));
    assert_eq!(add64(RM, false, near | sign64, max64), (0x7fe7_ffff_ffff_fffd, IXC));
    assert_eq!(add64(RZ, false, near | sign64, max64), (0x7fe7_ffff_ffff_fffd, IXC));
    assert_eq!(add64(RP, false, near | sign64, max64), (0x7fe7_ffff_ffff_fffe, IXC));
    // Same sums with the maximum first.
    assert_eq!(add64(RM, true, max64, near), (0x7fe7_ffff_ffff_fffd, IXC));
    assert_eq!(add64(RZ, true, max64, near), (0x7fe7_ffff_ffff_fffd, IXC));
    assert_eq!(add64(RP, true, max64, near), (0x7fe7_ffff_ffff_fffe, IXC));
    assert_eq!(add64(RP, false, max64 | sign64, near), (0xffe7_ffff_ffff_fffd, IXC));
    assert_eq!(add64(RZ, false, max64 | sign64, near), (0xffe7_ffff_ffff_fffd, IXC));
    assert_eq!(add64(RM, false, max64 | sign64, near), (0xffe7_ffff_ffff_fffe, IXC));
    assert_eq!(add64(RP, true, max64 | sign64, near | sign64), (0xffe7_ffff_ffff_fffd, IXC));
    assert_eq!(add64(RZ, true, max64 | sign64, near | sign64), (0xffe7_ffff_ffff_fffd, IXC));
    // Other exponents and fractions in the same family.
    assert_eq!(add64(RP, true, 0x7fc0_0000_0000_0006, max64), (0xffeb_ffff_ffff_fffd, IXC));
    assert_eq!(add64(RZ, true, 0x7fc0_0000_0000_0006, max64), (0xffeb_ffff_ffff_fffd, IXC));
    assert_eq!(add64(RP, true, 0x7fd0_0000_0000_0007, max64), (0xffe7_ffff_ffff_fffb, IXC));
    assert_eq!(add64(RZ, false, 0x7fd8_0000_0000_0003, max64 | sign64),
        (0xffe3_ffff_ffff_fffd, IXC));
    // Tiny exact, exact zero, infinity and NaN as in f32.
    assert_eq!(add64(RP, true, 0x0010_0000_0000_0000, 0x000f_ffff_ffff_ffff), (1, 0));
    assert_eq!(add64(RP, false, 0x0020_0000_0000_0000, 1), (0x0020_0000_0000_0001, IXC));
    assert_eq!(add64(RM, true, one64, one64), (0x8000_0000_0000_0000, 0));
    assert_eq!(add64(RP, false, 0, 0x8000_0000_0000_0000), (0, 0));
    assert_eq!(add64(RZ, false, inf64, one64), (inf64, 0));
    assert_eq!(add64(DN | RM, true, inf64, inf64), (0x7ff8_0000_0000_0000, IOC));
    assert_eq!(add64(DN | RP, false, 0x7ff0_0000_0000_0001, one64),
        (0x7ff8_0000_0000_0000, IOC));
    assert_eq!(add64(FZ | RP, false, 1, one64), (one64, IDC));
    assert_eq!(add64(FZ | RM, false, 0x8020_0000_0000_0000, 0x001f_ffff_ffff_ffff),
        (0x8000_0000_0000_0000, UFC));
    // Aliasing vadd.f64 d0, d0, d1 (0xee30, 0x0b01).
    let code: Vec<u8> = [0xeee1u16, 0x1a10, 0xee30, 0x0b01, 0xeef1, 0x0a10, 0x4770]
        .iter()
        .flat_map(|h| h.to_le_bytes())
        .collect();
    let abi = HostAbi::default();
    let mut vm =
        Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
    vm.set_reg(1, RP);
    for (n, w) in [one64 as u32, (one64 >> 32) as u32, 1, 0].iter().enumerate() {
        vm.set_s(n as u8, f32::from_bits(*w));
    }
    vm.call(BASE).expect("run");
    assert_eq!(
        u64::from(vm.get_s_bits(0)) | (u64::from(vm.get_s_bits(1)) << 32),
        one64 + 1
    );
    assert_eq!(vm.get_reg(0) & FLAGS, IXC);
    // NEON vadd.f32 d2, d0, d1 (0xef00, 0x2d01) stays RN under a
    // seeded RMode, lanes bit-identical to the RN result.
    let neon = |seed: u32, lo: u64, hi: u64| -> (u64, u32) {
        let code: Vec<u8> = [0xeee1u16, 0x1a10, 0xef00, 0x2d01, 0xeef1, 0x0a10, 0x4770]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let abi = HostAbi::default();
        let mut vm =
            Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
        vm.set_reg(1, seed);
        for (n, w) in [lo as u32, (lo >> 32) as u32, hi as u32, (hi >> 32) as u32]
            .iter()
            .enumerate()
        {
            vm.set_s(n as u8, f32::from_bits(*w));
        }
        vm.call(BASE).expect("run");
        (
            u64::from(vm.get_s_bits(4)) | (u64::from(vm.get_s_bits(5)) << 32),
            vm.get_reg(0) & FLAGS,
        )
    };
    assert_eq!(
        neon(RP, pack32([one, max]), pack32([0x3380_0000, 0x7280_0000])),
        (pack32([one, max]), IXC)
    );
    assert_eq!(
        neon(RM, pack32([one, 0]), pack32([one | 0x8000_0000, 0x8000_0000])),
        (pack32([0, 0]), 0)
    );
}

#[test]
#[ignore = "Dynarmic FPSCR/FTZ semantics diverge from the retired transpiler"]
fn fpscr_mul_rmode() {
    // FPSCR.RMode (bits 23:22) for scalar vmul/vnmul, f32 and f64,
    // DDI0406C "Floating-point arithmetic" and "Floating-point
    // exceptions": RN ties to even, RP toward +inf, RM toward -inf,
    // RZ toward zero. vnmul negates the rounded product
    // (FPNeg(FPMul(...))), so the product rounds under its own
    // sign before the flip. Overflow is judged on the result after
    // rounding with unbounded exponent range, so the threshold
    // moves: RN at the midpoint above the maximum finite value, a
    // ceil-magnitude mode just above the maximum (to infinity), a
    // truncate-magnitude mode at the next grid point past it (to
    // the maximum; below that grid point the maximum with IXC
    // only, even past the midpoint where RN is already infinity).
    // IXC is mode-independent, UFC keeps tininess before rounding
    // (an inexact tiny product does occur here, unlike add/sub),
    // and a zero product keeps the xor sign in every mode. FZ
    // flushes inputs first (IDC) and a tiny exact product after
    // (UFC, no IXC); DN canonicalizes NaN results in every mode;
    // NEON multiply stays RN under the standard FPSCR value.
    // Expectations pre-computed with exact arithmetic over
    // structured and random operand pairs in all modes
    // (stage2-fpscr-rmodemul-sim.py).
    const IOC: u32 = 1;
    const OFC: u32 = 1 << 2;
    const UFC: u32 = 1 << 3;
    const IXC: u32 = 1 << 4;
    const IDC: u32 = 1 << 7;
    const DN: u32 = 1 << 25;
    const FZ: u32 = 1 << 24;
    const RP: u32 = 1 << 22;
    const RM: u32 = 2 << 22;
    const RZ: u32 = 3 << 22;
    const FLAGS: u32 = IOC | (1 << 1) | OFC | UFC | IXC | IDC;
    // vmsr fpscr, r1; vmul/vnmul.f32 s7, s0, s1; vmrs r0, fpscr; bx lr
    let mul32 = |seed: u32, neg: bool, a: u32, b: u32| -> (u32, u32) {
        let hw2: u16 = if neg { 0x3a60 } else { 0x3a20 };
        let code: Vec<u8> = [0xeee1u16, 0x1a10, 0xee60, hw2, 0xeef1, 0x0a10, 0x4770]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let abi = HostAbi::default();
        let mut vm =
            Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
        vm.set_reg(1, seed);
        vm.set_s(0, f32::from_bits(a));
        vm.set_s(1, f32::from_bits(b));
        vm.call(BASE).expect("run");
        (vm.get_s_bits(7), vm.get_reg(0) & FLAGS)
    };
    // vmsr fpscr, r1; vmul/vnmul.f64 d2, d0, d1; vmrs r0, fpscr; bx lr
    let mul64 = |seed: u32, neg: bool, a: u64, b: u64| -> (u64, u32) {
        let hw2: u16 = if neg { 0x2b41 } else { 0x2b01 };
        let code: Vec<u8> = [0xeee1u16, 0x1a10, 0xee20, hw2, 0xeef1, 0x0a10, 0x4770]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let abi = HostAbi::default();
        let mut vm =
            Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
        vm.set_reg(1, seed);
        for (n, w) in [a as u32, (a >> 32) as u32, b as u32, (b >> 32) as u32]
            .iter()
            .enumerate()
        {
            vm.set_s(n as u8, f32::from_bits(*w));
        }
        vm.call(BASE).expect("run");
        (
            u64::from(vm.get_s_bits(4)) | (u64::from(vm.get_s_bits(5)) << 32),
            vm.get_reg(0) & FLAGS,
        )
    };
    let one = 0x3f80_0000u32;
    let max = 0x7f7f_ffffu32;
    let inf = 0x7f80_0000u32;
    let sign = 0x8000_0000u32;
    // Controls: exact products and RN are unchanged in every mode.
    assert_eq!(mul32(0, false, 0x3f80_0800, 0x3f80_0800), (0x3f80_1000, IXC)); // RN tie
    assert_eq!(mul32(RP, false, one, one), (one, 0));
    assert_eq!(mul32(RM, false, 0x4000_0000, 0x3f00_0000), (one, 0));
    assert_eq!(mul32(RZ, false, max, one), (max, 0));
    assert_eq!(mul32(RP, false, 0x0080_0000, 0x3f00_0000), (0x0040_0000, 0)); // exact tiny
    // Ties, both signs: (1 + 2^-12)^2 = 1 + 2^-11 + 2^-24 ties
    // half an ulp above the even neighbour.
    assert_eq!(mul32(RP, false, 0x3f80_0800, 0x3f80_0800), (0x3f80_1001, IXC));
    assert_eq!(mul32(RM, false, 0x3f80_0800, 0x3f80_0800), (0x3f80_1000, IXC));
    assert_eq!(mul32(RZ, false, 0x3f80_0800, 0x3f80_0800), (0x3f80_1000, IXC));
    assert_eq!(mul32(RP, false, 0xbf80_0800, 0x3f80_0800), (0xbf80_1000, IXC));
    assert_eq!(mul32(RM, false, 0xbf80_0800, 0x3f80_0800), (0xbf80_1001, IXC));
    assert_eq!(mul32(RZ, false, 0xbf80_0800, 0x3f80_0800), (0xbf80_1000, IXC));
    // vnmul negates after rounding: RP steps the positive product
    // up and then flips, where rounding the negated exact product
    // toward +inf would keep the lower magnitude.
    assert_eq!(mul32(RP, true, 0x3f80_0800, 0x3f80_0800), (0xbf80_1001, IXC));
    assert_eq!(mul32(RM, true, 0x3f80_0800, 0x3f80_0800), (0xbf80_1000, IXC));
    assert_eq!(mul32(RZ, true, 0x3f80_0800, 0x3f80_0800), (0xbf80_1000, IXC));
    assert_eq!(mul32(RP, true, 0xbf80_0800, 0x3f80_0800), (0x3f80_1000, IXC));
    assert_eq!(mul32(RM, true, 0xbf80_0800, 0x3f80_0800), (0x3f80_1001, IXC));
    // Overflow: just above the maximum overflows only rounding
    // away from zero; between the midpoint and the next grid
    // point a truncating mode gives the maximum with IXC only;
    // at and past the next grid point every mode overflows, to
    // infinity or the maximum.
    assert_eq!(mul32(RP, false, 0x5f41_4c34, 0x5fa9_855b), (inf, OFC | IXC)); // max + 0.26 ulp
    assert_eq!(mul32(RM, false, 0x5f41_4c34, 0x5fa9_855b), (max, IXC));
    assert_eq!(mul32(RZ, false, 0x5f41_4c34, 0x5fa9_855b), (max, IXC));
    assert_eq!(mul32(0, false, 0x5f41_4c34, 0x5fa9_855b), (max, IXC));
    assert_eq!(mul32(RP, false, max - 1, one + 1), (inf, OFC | IXC)); // max + ~1 ulp
    assert_eq!(mul32(RM, false, max - 1, one + 1), (max, IXC));
    assert_eq!(mul32(RZ, false, max - 1, one + 1), (max, IXC));
    assert_eq!(mul32(0, false, max - 1, one + 1), (inf, OFC | IXC));
    assert_eq!(mul32(RP, false, (max - 1) | sign, one + 1), (max | sign, IXC));
    assert_eq!(mul32(RM, false, (max - 1) | sign, one + 1), (inf | sign, OFC | IXC));
    assert_eq!(mul32(RZ, false, (max - 1) | sign, one + 1), (max | sign, IXC));
    assert_eq!(mul32(RZ, false, 0x7f00_0000, 0x4000_0000), (max, OFC | IXC)); // next grid
    assert_eq!(mul32(RP, false, 0x7f00_0000, 0x4000_0000), (inf, OFC | IXC));
    assert_eq!(mul32(RZ, false, max, one + 1), (max, OFC | IXC)); // past next grid
    assert_eq!(mul32(RM, false, max | sign, 0x4000_0000), (inf | sign, OFC | IXC));
    assert_eq!(mul32(RP, true, max - 1, one + 1), (inf | sign, OFC | IXC)); // vnmul
    assert_eq!(mul32(RZ, true, max - 1, one + 1), (max | sign, IXC));
    // Just below the maximum: inexact, no OFC, directed step
    // lands on the maximum or one ulp below it.
    assert_eq!(mul32(RP, false, 0x5f7f_fffd, 0x5f80_0001), (max, IXC));
    assert_eq!(mul32(RZ, false, 0x5f7f_fffd, 0x5f80_0001), (max - 1, IXC));
    assert_eq!(mul32(RM, false, 0xdf7f_fffd, 0x5f80_0001), (max | sign, IXC));
    assert_eq!(mul32(RP, false, 0xdf7f_fffd, 0x5f80_0001), ((max - 1) | sign, IXC));
    // Tiny and subnormal products: inexact tiny raises UFC|IXC in
    // every mode, including a ceil-magnitude step up to the
    // minimum normal and a truncating step down to a signed zero.
    assert_eq!(mul32(0, false, 0x0080_0000, 0x3f7f_ffff), (0x0080_0000, UFC | IXC));
    assert_eq!(mul32(RP, false, 0x0080_0000, 0x3f7f_ffff), (0x0080_0000, UFC | IXC));
    assert_eq!(mul32(RM, false, 0x0080_0000, 0x3f7f_ffff), (0x007f_ffff, UFC | IXC));
    assert_eq!(mul32(RZ, false, 0x0080_0000, 0x3f7f_ffff), (0x007f_ffff, UFC | IXC));
    assert_eq!(mul32(RP, false, 0x8080_0000, 0x3f7f_ffff), (0x807f_ffff, UFC | IXC));
    assert_eq!(mul32(RM, false, 0x8080_0000, 0x3f7f_ffff), (0x8080_0000, UFC | IXC));
    assert_eq!(mul32(RP, false, 1, 0x3f7f_ffff), (1, UFC | IXC));
    assert_eq!(mul32(RM, false, 1, 0x3f7f_ffff), (0, UFC | IXC));
    assert_eq!(mul32(RZ, false, 1, 0x3f7f_ffff), (0, UFC | IXC));
    assert_eq!(mul32(RP, false, 1 | sign, 0x3f7f_ffff), (sign, UFC | IXC));
    assert_eq!(mul32(RM, false, 1 | sign, 0x3f7f_ffff), (1 | sign, UFC | IXC));
    // 3 * 0.5 ties between 1 and 2 minimum subnormals.
    assert_eq!(mul32(0, false, 3, 0x3f00_0000), (2, UFC | IXC));
    assert_eq!(mul32(RP, false, 3, 0x3f00_0000), (2, UFC | IXC));
    assert_eq!(mul32(RZ, false, 3, 0x3f00_0000), (1, UFC | IXC));
    assert_eq!(mul32(RP, false, 3 | sign, 0x3f00_0000), (1 | sign, UFC | IXC));
    assert_eq!(mul32(RM, false, 3 | sign, 0x3f00_0000), (2 | sign, UFC | IXC));
    assert_eq!(mul32(RP, true, 3, 0x3f00_0000), (2 | sign, UFC | IXC)); // vnmul
    // Exact zeros keep the xor sign in every mode, RM included.
    assert_eq!(mul32(RM, false, 0, 0xbf80_0000), (sign, 0));
    assert_eq!(mul32(RP, false, 0, 0xbf80_0000), (sign, 0));
    assert_eq!(mul32(RZ, false, sign, 0xbf80_0000), (0, 0));
    assert_eq!(mul32(RM, true, 0, one), (sign, 0)); // vnmul flips +0
    assert_eq!(mul32(RP, true, sign, one), (0, 0));
    // Infinity and NaN operands ignore RMode; 0 * inf is IOC;
    // DN canonicalizes the NaN result in every mode.
    assert_eq!(mul32(RZ, false, inf, 0x4000_0000), (inf, 0));
    assert_eq!(mul32(RP, false, inf | sign, 0x4000_0000), (inf | sign, 0));
    let (r, flags) = mul32(RP, false, 0, inf);
    assert!((r & 0x7fff_ffff) > inf);
    assert_eq!(flags, IOC);
    assert_eq!(mul32(DN | RP, false, 0, inf), (0x7fc0_0000, IOC));
    assert_eq!(mul32(DN | RZ, false, 0x7f80_0001, one), (0x7fc0_0000, IOC));
    assert_eq!(mul32(DN | RM, true, 0xffc0_0001, one), (0x7fc0_0000, 0));
    let (r, flags) = mul32(RZ, false, 0x7f80_0001, one);
    assert!((r & 0x7fff_ffff) > inf);
    assert_eq!(flags, IOC);
    // FZ composes: inputs flush first (IDC, judged on the flushed
    // operands), a tiny product flushes after with UFC and no
    // IXC, its sign the product's in every mode.
    assert_eq!(mul32(FZ | RP, false, 1, 0x4000_0000), (0, IDC));
    assert_eq!(mul32(FZ | RM, false, 1 | sign, 0x4000_0000), (sign, IDC));
    assert_eq!(mul32(FZ | RP, false, 0x0080_0000, 0x3f00_0000), (0, UFC));
    assert_eq!(mul32(FZ | RM, false, 0x8080_0000, 0x3f00_0000), (sign, UFC));
    assert_eq!(mul32(FZ | RP, false, 0x0080_0000, 0x3f7f_ffff), (0, UFC));
    assert_eq!(mul32(FZ | RP, true, 0x0080_0000, 0x3f00_0000), (sign, UFC)); // vnmul
    assert_eq!(mul32(FZ | DN | RP, false, 0, inf), (0x7fc0_0000, IOC));
    // Aliasing: the destination may be either operand.
    let alias32 = |seed: u32, hw1: u16, hw2: u16, a: u32, b: u32| -> (u32, u32, u32) {
        let code: Vec<u8> = [0xeee1u16, 0x1a10, hw1, hw2, 0xeef1, 0x0a10, 0x4770]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let abi = HostAbi::default();
        let mut vm =
            Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
        vm.set_reg(1, seed);
        vm.set_s(0, f32::from_bits(a));
        vm.set_s(1, f32::from_bits(b));
        vm.call(BASE).expect("run");
        (vm.get_s_bits(0), vm.get_s_bits(1), vm.get_reg(0) & FLAGS)
    };
    // vmul.f32 s0, s0, s1 (0xee20, 0x0a20); vmul.f32 s1, s0, s1
    // (0xee60, 0x0a20).
    assert_eq!(
        alias32(RP, 0xee20, 0x0a20, 0x3f80_0800, 0x3f80_0800),
        (0x3f80_1001, 0x3f80_0800, IXC)
    );
    assert_eq!(
        alias32(RP, 0xee60, 0x0a20, 0x3f80_0800, 0x3f80_0800),
        (0x3f80_0800, 0x3f80_1001, IXC)
    );
    assert_eq!(alias32(RZ, 0xee20, 0x0a20, max - 1, one + 1), (max, one + 1, IXC));
    // vdiv rounds per RMode (see fpscr_div_sqrt_rmode):
    // (1 + 2^-12) / (1 - 2^-12) rounds down under RN and RP
    // steps up.
    let div32 = |seed: u32, a: u32, b: u32| -> (u32, u32) {
        let code: Vec<u8> = [0xeee1u16, 0x1a10, 0xeec0, 0x3a20, 0xeef1, 0x0a10, 0x4770]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let abi = HostAbi::default();
        let mut vm =
            Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
        vm.set_reg(1, seed);
        vm.set_s(0, f32::from_bits(a));
        vm.set_s(1, f32::from_bits(b));
        vm.call(BASE).expect("run");
        (vm.get_s_bits(7), vm.get_reg(0) & FLAGS)
    };
    assert_eq!(div32(RP, 0x3f80_0800, 0x3f7f_f800), (0x3f80_0c01, IXC));

    // Double precision: the same rules on the f64 grid.
    let one64 = 0x3ff0_0000_0000_0000u64;
    let max64 = 0x7fef_ffff_ffff_ffffu64;
    let inf64 = 0x7ff0_0000_0000_0000u64;
    let sign64 = 0x8000_0000_0000_0000u64;
    // (1 + 2^-26)(1 + 2^-27) ties half an ulp above the even
    // neighbour 1 + 3 * 2^-27.
    let tie_a = 0x3ff0_0000_0400_0000u64;
    let tie_b = 0x3ff0_0000_0200_0000u64;
    assert_eq!(mul64(0, false, tie_a, tie_b), (0x3ff0_0000_0600_0000, IXC));
    assert_eq!(mul64(RP, false, tie_a, tie_b), (0x3ff0_0000_0600_0001, IXC));
    assert_eq!(mul64(RM, false, tie_a, tie_b), (0x3ff0_0000_0600_0000, IXC));
    assert_eq!(mul64(RZ, false, tie_a, tie_b), (0x3ff0_0000_0600_0000, IXC));
    assert_eq!(mul64(RP, false, tie_a | sign64, tie_b), (0xbff0_0000_0600_0000, IXC));
    assert_eq!(mul64(RM, false, tie_a | sign64, tie_b), (0xbff0_0000_0600_0001, IXC));
    assert_eq!(mul64(RP, true, tie_a, tie_b), (0xbff0_0000_0600_0001, IXC)); // vnmul
    assert_eq!(mul64(RP, false, one64, one64), (one64, 0));
    // Overflow band, just above the maximum, next grid, beyond.
    assert_eq!(
        mul64(RP, false, 0x5fe6_b7f3_c9e9_c616, 0x5ff6_8960_fa2a_be6d),
        (inf64, OFC | IXC)
    ); // max + 0.05 ulp
    assert_eq!(
        mul64(RZ, false, 0x5fe6_b7f3_c9e9_c616, 0x5ff6_8960_fa2a_be6d),
        (max64, IXC)
    );
    assert_eq!(mul64(RP, false, max64 - 1, one64 + 1), (inf64, OFC | IXC));
    assert_eq!(mul64(RM, false, max64 - 1, one64 + 1), (max64, IXC));
    assert_eq!(mul64(RZ, false, max64 - 1, one64 + 1), (max64, IXC));
    assert_eq!(mul64(0, false, max64 - 1, one64 + 1), (inf64, OFC | IXC));
    assert_eq!(mul64(RP, false, (max64 - 1) | sign64, one64 + 1), (max64 | sign64, IXC));
    assert_eq!(mul64(RM, false, (max64 - 1) | sign64, one64 + 1), (inf64 | sign64, OFC | IXC));
    assert_eq!(mul64(RZ, false, 0x7fe0_0000_0000_0000, 0x4000_0000_0000_0000),
        (max64, OFC | IXC));
    assert_eq!(mul64(RZ, false, max64, one64 + 1), (max64, OFC | IXC));
    assert_eq!(mul64(RP, false, 0x5fef_ffff_ffff_fffd, 0x5ff0_0000_0000_0001), (max64, IXC));
    assert_eq!(
        mul64(RZ, false, 0x5fef_ffff_ffff_fffd, 0x5ff0_0000_0000_0001),
        (max64 - 1, IXC)
    );
    // Tiny and subnormal products, exact zero, infinity and NaN.
    assert_eq!(mul64(RP, false, 0x0010_0000_0000_0000, 0x3fef_ffff_ffff_ffff),
        (0x0010_0000_0000_0000, UFC | IXC));
    assert_eq!(mul64(RM, false, 0x0010_0000_0000_0000, 0x3fef_ffff_ffff_ffff),
        (0x000f_ffff_ffff_ffff, UFC | IXC));
    assert_eq!(mul64(RP, false, 1, 0x3fef_ffff_ffff_ffff), (1, UFC | IXC));
    assert_eq!(mul64(RZ, false, 1, 0x3fef_ffff_ffff_ffff), (0, UFC | IXC));
    assert_eq!(mul64(RM, false, 1 | sign64, 0x3fef_ffff_ffff_ffff), (1 | sign64, UFC | IXC));
    // Both operands tiny subnormals: the exact product is far
    // below half the minimum subnormal, so the RN result is zero
    // and a ceil-magnitude mode steps up to the minimum subnormal
    // while a truncating mode keeps the signed zero (UFC|IXC in
    // every mode). The effective-exponent sum k reaches -2148 for
    // 1 * 1; the boundary cases pin k = -2098 (1<<25 squared),
    // -2099 (1<<25 by 1<<24) and -2100 (1<<24 squared).
    assert_eq!(mul64(0, false, 1, 1), (0, UFC | IXC));
    assert_eq!(mul64(RP, false, 1, 1), (1, UFC | IXC));
    assert_eq!(mul64(RM, false, 1, 1), (0, UFC | IXC));
    assert_eq!(mul64(RZ, false, 1, 1), (0, UFC | IXC));
    assert_eq!(mul64(0, false, 1 | sign64, 1), (sign64, UFC | IXC));
    assert_eq!(mul64(RP, false, 1 | sign64, 1), (sign64, UFC | IXC));
    assert_eq!(mul64(RM, false, 1 | sign64, 1), (1 | sign64, UFC | IXC));
    assert_eq!(mul64(RZ, false, 1 | sign64, 1), (sign64, UFC | IXC));
    assert_eq!(mul64(RP, false, 1 | sign64, 1 | sign64), (1, UFC | IXC));
    assert_eq!(mul64(RZ, false, 1 | sign64, 1 | sign64), (0, UFC | IXC));
    assert_eq!(mul64(0, true, 1, 1), (sign64, UFC | IXC)); // vnmul
    assert_eq!(mul64(RP, true, 1, 1), (1 | sign64, UFC | IXC));
    assert_eq!(mul64(RM, true, 1, 1), (sign64, UFC | IXC));
    assert_eq!(mul64(RZ, true, 1, 1), (sign64, UFC | IXC));
    assert_eq!(mul64(RP, true, 1 | sign64, 1), (0, UFC | IXC));
    assert_eq!(mul64(RM, true, 1 | sign64, 1), (1, UFC | IXC));
    assert_eq!(mul64(RZ, true, 1 | sign64, 1), (0, UFC | IXC));
    assert_eq!(mul64(RP, false, 1 << 25, 1 << 25), (1, UFC | IXC)); // k = -2098
    assert_eq!(mul64(RZ, false, 1 << 25, 1 << 25), (0, UFC | IXC));
    assert_eq!(mul64(RP, false, 1 << 25, 1 << 24), (1, UFC | IXC)); // k = -2099
    assert_eq!(mul64(RM, false, 1 << 25, 1 << 24), (0, UFC | IXC));
    assert_eq!(mul64(RZ, false, 1 << 25, 1 << 24), (0, UFC | IXC));
    assert_eq!(mul64(0, false, 1 << 24, 1 << 24), (0, UFC | IXC)); // k = -2100
    assert_eq!(mul64(RP, false, 1 << 24, 1 << 24), (1, UFC | IXC));
    assert_eq!(mul64(RZ, false, 1 << 24, 1 << 24), (0, UFC | IXC));
    assert_eq!(mul64(RP, true, 1 << 24, 1 << 24), (1 | sign64, UFC | IXC));
    assert_eq!(mul64(RZ, true, 1 << 24, 1 << 24), (sign64, UFC | IXC));
    assert_eq!(mul64(RP, false, 1, 1 << 10), (1, UFC | IXC)); // k = -2138
    assert_eq!(mul64(RZ, false, (1 << 20) | 1, (1 << 20) | 1), (0, UFC | IXC));
    assert_eq!(mul64(RP, false, (1 << 20) | 1, (1 << 20) | 1), (1, UFC | IXC));
    // DN does not canonicalize the signed zero or the minimum
    // subnormal; FZ flushes both tiny inputs first (IDC only).
    assert_eq!(mul64(DN | RP, false, 1, 1), (1, UFC | IXC));
    assert_eq!(mul64(DN | RZ, false, 1, 1), (0, UFC | IXC));
    assert_eq!(mul64(FZ | RP, false, 1, 1), (0, IDC));
    assert_eq!(mul64(RZ, false, 3, 0x3fe0_0000_0000_0000), (1, UFC | IXC));
    assert_eq!(mul64(RP, false, 3 | sign64, 0x3fe0_0000_0000_0000), (1 | sign64, UFC | IXC));
    assert_eq!(mul64(RM, false, 0, one64 | sign64), (sign64, 0));
    assert_eq!(mul64(RZ, false, inf64, 0x4000_0000_0000_0000), (inf64, 0));
    assert_eq!(mul64(DN | RP, false, 0, inf64), (0x7ff8_0000_0000_0000, IOC));
    assert_eq!(mul64(DN | RM, true, 0x7ff0_0000_0000_0001, one64),
        (0x7ff8_0000_0000_0000, IOC));
    assert_eq!(mul64(FZ | RP, false, 1, 0x4000_0000_0000_0000), (0, IDC));
    assert_eq!(mul64(FZ | RM, false, 0x8010_0000_0000_0000, 0x3fe0_0000_0000_0000),
        (sign64, UFC));
    // Aliasing vmul.f64 d0, d0, d1 (0xee20, 0x0b01).
    let code: Vec<u8> = [0xeee1u16, 0x1a10, 0xee20, 0x0b01, 0xeef1, 0x0a10, 0x4770]
        .iter()
        .flat_map(|h| h.to_le_bytes())
        .collect();
    let abi = HostAbi::default();
    let mut vm =
        Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
    vm.set_reg(1, RP);
    for (n, w) in [tie_a as u32, (tie_a >> 32) as u32, tie_b as u32, (tie_b >> 32) as u32]
        .iter()
        .enumerate()
    {
        vm.set_s(n as u8, f32::from_bits(*w));
    }
    vm.call(BASE).expect("run");
    assert_eq!(
        u64::from(vm.get_s_bits(0)) | (u64::from(vm.get_s_bits(1)) << 32),
        0x3ff0_0000_0600_0001
    );
    assert_eq!(vm.get_reg(0) & FLAGS, IXC);
    // NEON vmul.f32 d2, d0, d1 (0xff00, 0x2d11) stays RN under a
    // seeded RMode, lanes bit-identical to the RN result.
    let neon = |seed: u32, lo: u64, hi: u64| -> (u64, u32) {
        let code: Vec<u8> = [0xeee1u16, 0x1a10, 0xff00, 0x2d11, 0xeef1, 0x0a10, 0x4770]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let abi = HostAbi::default();
        let mut vm =
            Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
        vm.set_reg(1, seed);
        for (n, w) in [lo as u32, (lo >> 32) as u32, hi as u32, (hi >> 32) as u32]
            .iter()
            .enumerate()
        {
            vm.set_s(n as u8, f32::from_bits(*w));
        }
        vm.call(BASE).expect("run");
        (
            u64::from(vm.get_s_bits(4)) | (u64::from(vm.get_s_bits(5)) << 32),
            vm.get_reg(0) & FLAGS,
        )
    };
    assert_eq!(
        neon(RP, pack32([0x3f80_0800, max]), pack32([0x3f80_0800, 0x4000_0000])),
        (pack32([0x3f80_1000, inf]), OFC | IXC)
    );
    assert_eq!(
        neon(RM, pack32([one, 0]), pack32([one | sign, sign])),
        (pack32([one | sign, sign]), 0)
    );
}

#[test]
#[ignore = "Dynarmic FPSCR/FTZ semantics diverge from the retired transpiler"]
fn fpscr_div_sqrt_rmode() {
    // FPSCR.RMode (bits 23:22) for scalar vdiv/vsqrt, f32 and f64,
    // DDI0406C "Floating-point arithmetic" and "Floating-point
    // exceptions": RN ties to even, RP toward +inf, RM toward -inf,
    // RZ toward zero. Divide overflow is judged on the result
    // after rounding with unbounded exponent range, but the band
    // between the maximum finite value and the next grid point is
    // empty for a quotient of format significands, so every mode
    // overflows exactly at the next grid point, to infinity
    // rounding away from zero or RN and to the maximum truncating,
    // always OFC|IXC; just below the maximum is IXC only. A root
    // cannot overflow and is never tiny (the root of the minimum
    // subnormal is far above the minimum normal), so vsqrt raises
    // no OFC and no UFC; RP alone rounds a positive root away from
    // zero, RM/RZ truncate it, and sqrt(-0) is -0 in every mode.
    // A quotient tie exists only on the subnormal grid; a root tie
    // is impossible. IXC is mode-independent, UFC keeps tininess
    // before rounding for divide, DZC/IOC do not read the mode, an
    // exact zero quotient keeps the xor sign, FZ flushes inputs
    // first (IDC; a flushed divisor divides by zero, a flushed
    // negative root operand gives -0) and a tiny exact quotient
    // after (UFC, no IXC), DN canonicalizes NaN results in every
    // mode, and the NEON reciprocal estimates stay RN under the
    // standard FPSCR value. Expectations pre-computed with exact
    // arithmetic over structured and random operands in all modes
    // (stage2-fpscr-rmodedivsqrt-sim.py).
    const IOC: u32 = 1;
    const DZC: u32 = 1 << 1;
    const OFC: u32 = 1 << 2;
    const UFC: u32 = 1 << 3;
    const IXC: u32 = 1 << 4;
    const IDC: u32 = 1 << 7;
    const DN: u32 = 1 << 25;
    const FZ: u32 = 1 << 24;
    const RP: u32 = 1 << 22;
    const RM: u32 = 2 << 22;
    const RZ: u32 = 3 << 22;
    const FLAGS: u32 = IOC | DZC | OFC | UFC | IXC | IDC;
    // vmsr fpscr, r1; vdiv.f32 s7, s0, s1 / vsqrt.f32 s7, s0;
    // vmrs r0, fpscr; bx lr
    let div32 = |seed: u32, a: u32, b: u32| -> (u32, u32) {
        let code: Vec<u8> = [0xeee1u16, 0x1a10, 0xeec0, 0x3a20, 0xeef1, 0x0a10, 0x4770]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let abi = HostAbi::default();
        let mut vm =
            Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
        vm.set_reg(1, seed);
        vm.set_s(0, f32::from_bits(a));
        vm.set_s(1, f32::from_bits(b));
        vm.call(BASE).expect("run");
        (vm.get_s_bits(7), vm.get_reg(0) & FLAGS)
    };
    let sqrt32 = |seed: u32, a: u32| -> (u32, u32) {
        let code: Vec<u8> = [0xeee1u16, 0x1a10, 0xeef1, 0x3ac0, 0xeef1, 0x0a10, 0x4770]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let abi = HostAbi::default();
        let mut vm =
            Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
        vm.set_reg(1, seed);
        vm.set_s(0, f32::from_bits(a));
        vm.call(BASE).expect("run");
        (vm.get_s_bits(7), vm.get_reg(0) & FLAGS)
    };
    let one = 0x3f80_0000u32;
    let max = 0x7f7f_ffffu32;
    let inf = 0x7f80_0000u32;
    let sign = 0x8000_0000u32;
    let three = 0x4040_0000u32;
    // Controls: exact quotients/roots and RN are unchanged.
    assert_eq!(div32(0, one, three), (0x3eaa_aaab, IXC)); // RN 1/3
    assert_eq!(div32(RP, one, one), (one, 0));
    assert_eq!(div32(RM, three, 0x4000_0000), (0x3fc0_0000, 0));
    assert_eq!(sqrt32(0, 0x4000_0000), (0x3fb5_04f3, IXC)); // RN sqrt(2)
    assert_eq!(sqrt32(RP, 0x4080_0000), (0x4000_0000, 0)); // sqrt(4)
    assert_eq!(sqrt32(RZ, 0x3e80_0000), (0x3f00_0000, 0)); // sqrt(1/4)
    // Direction, both signs: 1/3 rounds up under RN (the exact
    // quotient is below the RN result), 2/3 rounds down, so the
    // truncating modes step down on the first and the
    // ceil-magnitude modes step up on the second.
    assert_eq!(div32(RP, one, three), (0x3eaa_aaab, IXC));
    assert_eq!(div32(RM, one, three), (0x3eaa_aaaa, IXC));
    assert_eq!(div32(RZ, one, three), (0x3eaa_aaaa, IXC));
    assert_eq!(div32(RP, one | sign, three), (0xbeaa_aaaa, IXC));
    assert_eq!(div32(RM, one | sign, three), (0xbeaa_aaab, IXC));
    assert_eq!(div32(RZ, one | sign, three), (0xbeaa_aaaa, IXC));
    assert_eq!(div32(RP, 0x4000_0000, three), (0x3f2a_aaab, IXC)); // 2/3
    assert_eq!(div32(RZ, 0x4000_0000, three), (0x3f2a_aaaa, IXC));
    assert_eq!(div32(RP, 0x3f80_0800, 0x3f7f_f800), (0x3f80_0c01, IXC));
    assert_eq!(div32(RZ, 0x3f80_0800, 0x3f7f_f800), (0x3f80_0c00, IXC));
    // Overflow: max / (1 - 2^-24) is exactly the next grid point
    // 2^128, so every mode overflows; (max - 1 ulp) / (1 - 2^-24)
    // is just below the maximum, inexact with no OFC, and a
    // truncating mode steps down from the RN maximum.
    assert_eq!(div32(0, max, 0x3f7f_ffff), (inf, OFC | IXC));
    assert_eq!(div32(RP, max, 0x3f7f_ffff), (inf, OFC | IXC));
    assert_eq!(div32(RM, max, 0x3f7f_ffff), (max, OFC | IXC));
    assert_eq!(div32(RZ, max, 0x3f7f_ffff), (max, OFC | IXC));
    assert_eq!(div32(RP, max | sign, 0x3f7f_ffff), (max | sign, OFC | IXC));
    assert_eq!(div32(RM, max | sign, 0x3f7f_ffff), (inf | sign, OFC | IXC));
    assert_eq!(div32(RP, max - 1, 0x3f7f_ffff), (max, IXC));
    assert_eq!(div32(RM, max - 1, 0x3f7f_ffff), (max - 1, IXC));
    assert_eq!(div32(RZ, max - 1, 0x3f7f_ffff), (max - 1, IXC));
    assert_eq!(div32(RZ, max, 1), (max, OFC | IXC)); // huge quotient
    assert_eq!(div32(RP, max, max), (one, 0)); // both huge, exact
    // Tiny and subnormal quotients: UFC|IXC in every mode,
    // including a ceil-magnitude step to the minimum subnormal
    // from an RN zero and the subnormal-grid tie 3/2 ulp.
    assert_eq!(div32(0, 1, 0x4000_0000), (0, UFC | IXC)); // tie to even zero
    assert_eq!(div32(RP, 1, 0x4000_0000), (1, UFC | IXC));
    assert_eq!(div32(RM, 1, 0x4000_0000), (0, UFC | IXC));
    assert_eq!(div32(RP, 1 | sign, 0x4000_0000), (sign, UFC | IXC));
    assert_eq!(div32(RM, 1 | sign, 0x4000_0000), (1 | sign, UFC | IXC));
    assert_eq!(div32(0, 3, 0x4000_0000), (2, UFC | IXC)); // tie, even kept
    assert_eq!(div32(RP, 3, 0x4000_0000), (2, UFC | IXC));
    assert_eq!(div32(RZ, 3, 0x4000_0000), (1, UFC | IXC));
    assert_eq!(div32(RP, 3 | sign, 0x4000_0000), (1 | sign, UFC | IXC));
    assert_eq!(div32(RM, 3 | sign, 0x4000_0000), (2 | sign, UFC | IXC));
    assert_eq!(div32(RP, 0x0080_0000, three), (0x002a_aaab, UFC | IXC));
    assert_eq!(div32(RZ, 0x0080_0000, three), (0x002a_aaaa, UFC | IXC));
    assert_eq!(div32(RP, 1, max), (1, UFC | IXC)); // tiny by huge
    assert_eq!(div32(RZ, 1, max), (0, UFC | IXC));
    assert_eq!(div32(RM, 1 | sign, max), (1 | sign, UFC | IXC));
    assert_eq!(div32(RP, 1, 3), (0x3eaa_aaab, IXC)); // both subnormal
    assert_eq!(div32(RZ, 1, 3), (0x3eaa_aaaa, IXC));
    assert_eq!(div32(RP, 1, 1), (one, 0)); // both tiny, exact
    // Exact zeros keep the xor sign in every mode, RM included;
    // divide by zero is DZC and 0/0, inf/inf are IOC, mode-free.
    assert_eq!(div32(RM, 0, one | sign), (sign, 0));
    assert_eq!(div32(RP, sign, one | sign), (0, 0));
    assert_eq!(div32(RZ, one, inf), (0, 0));
    assert_eq!(div32(RM, one | sign, inf), (sign, 0));
    assert_eq!(div32(RZ, one, 0), (inf, DZC));
    assert_eq!(div32(RP, one | sign, sign), (inf, DZC));
    assert_eq!(div32(DN | RP, 0, 0), (0x7fc0_0000, IOC));
    assert_eq!(div32(DN | RZ, inf, inf), (0x7fc0_0000, IOC));
    assert_eq!(div32(RZ, inf, 0x4000_0000), (inf, 0)); // operand inf stays
    assert_eq!(div32(RM, inf | sign, 0x4000_0000), (inf | sign, 0));
    let (r, flags) = div32(RP, 0x7f80_0001, one);
    assert!((r & 0x7fff_ffff) > inf);
    assert_eq!(flags, IOC);
    assert_eq!(div32(DN | RM, 0xffc0_0001, one), (0x7fc0_0000, 0));
    // Roots: RP steps up, RM/RZ step down or keep, by the exact
    // square against the operand; subnormal operands root to
    // normal results with IXC only, never UFC.
    assert_eq!(sqrt32(RP, 0x4000_0000), (0x3fb5_04f4, IXC)); // sqrt(2)
    assert_eq!(sqrt32(RM, 0x4000_0000), (0x3fb5_04f3, IXC));
    assert_eq!(sqrt32(RZ, 0x4000_0000), (0x3fb5_04f3, IXC));
    assert_eq!(sqrt32(RP, three), (0x3fdd_b3d8, IXC)); // sqrt(3)
    assert_eq!(sqrt32(RZ, three), (0x3fdd_b3d7, IXC));
    assert_eq!(sqrt32(RP, 1), (0x1a35_04f4, IXC)); // min subnormal
    assert_eq!(sqrt32(RZ, 1), (0x1a35_04f3, IXC));
    assert_eq!(sqrt32(RP, 3), (0x1a9c_c471, IXC));
    assert_eq!(sqrt32(RM, 3), (0x1a9c_c470, IXC));
    assert_eq!(sqrt32(RP, max), (0x5f80_0000, IXC)); // ceil to 2^64
    assert_eq!(sqrt32(RZ, max), (0x5f7f_ffff, IXC));
    assert_eq!(sqrt32(RP, 0x0080_0000), (0x2000_0000, 0)); // exact
    assert_eq!(sqrt32(RM, 0), (0, 0));
    assert_eq!(sqrt32(RM, sign), (sign, 0)); // sqrt(-0) = -0
    assert_eq!(sqrt32(RP, sign), (sign, 0));
    assert_eq!(sqrt32(RZ, inf), (inf, 0));
    assert_eq!(sqrt32(DN | RP, one | sign), (0x7fc0_0000, IOC));
    assert_eq!(sqrt32(DN | RZ, 0x7f80_0001), (0x7fc0_0000, IOC));
    assert_eq!(sqrt32(DN | RM, 0xffc0_0001), (0x7fc0_0000, 0));
    let (r, flags) = sqrt32(RP, one | sign);
    assert!((r & 0x7fff_ffff) > inf);
    assert_eq!(flags, IOC);
    // FZ composes: inputs flush first (IDC, judged on the flushed
    // operands), a tiny exact quotient flushes after with UFC and
    // no IXC, its sign the quotient's in every mode.
    assert_eq!(div32(FZ | RP, one, 1), (inf, DZC | IDC)); // flushed divisor
    assert_eq!(div32(FZ | RM, 1, one), (0, IDC)); // flushed dividend
    assert_eq!(div32(FZ | DN | RP, 1, 1), (0x7fc0_0000, IOC | IDC)); // both flush
    assert_eq!(div32(FZ | RP, 0x0080_0000, 0x4000_0000), (0, UFC));
    assert_eq!(div32(FZ | RM, 0x8080_0000, 0x4000_0000), (sign, UFC));
    assert_eq!(div32(FZ | RP, 0x0080_0000, three), (0, UFC));
    assert_eq!(sqrt32(FZ | RP, 1), (0, IDC)); // flushed root operand
    assert_eq!(sqrt32(FZ | RM, 1 | sign), (sign, IDC)); // -0, no IOC
    assert_eq!(sqrt32(FZ | DN | RP, one | sign), (0x7fc0_0000, IOC));
    // Aliasing: the destination may be either operand.
    // vdiv.f32 s0, s0, s1 (0xee80, 0x0a20); vdiv.f32 s1, s0, s1
    // (0xeec0, 0x0a20); vsqrt.f32 s0, s0 (0xeeb1, 0x0ac0).
    let alias32 = |seed: u32, hw1: u16, hw2: u16, a: u32, b: u32| -> (u32, u32, u32) {
        let code: Vec<u8> = [0xeee1u16, 0x1a10, hw1, hw2, 0xeef1, 0x0a10, 0x4770]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let abi = HostAbi::default();
        let mut vm =
            Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
        vm.set_reg(1, seed);
        vm.set_s(0, f32::from_bits(a));
        vm.set_s(1, f32::from_bits(b));
        vm.call(BASE).expect("run");
        (vm.get_s_bits(0), vm.get_s_bits(1), vm.get_reg(0) & FLAGS)
    };
    assert_eq!(alias32(RZ, 0xee80, 0x0a20, one, three), (0x3eaa_aaaa, three, IXC));
    assert_eq!(alias32(RZ, 0xeec0, 0x0a20, one, three), (one, 0x3eaa_aaaa, IXC));
    assert_eq!(alias32(RP, 0xeeb1, 0x0ac0, 0x4000_0000, three),
        (0x3fb5_04f4, three, IXC));

    // Double precision: the same rules on the f64 grid.
    // vmsr fpscr, r1; vdiv.f64 d2, d0, d1 / vsqrt.f64 d2, d0;
    // vmrs r0, fpscr; bx lr
    let div64 = |seed: u32, a: u64, b: u64| -> (u64, u32) {
        let code: Vec<u8> = [0xeee1u16, 0x1a10, 0xee80, 0x2b01, 0xeef1, 0x0a10, 0x4770]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let abi = HostAbi::default();
        let mut vm =
            Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
        vm.set_reg(1, seed);
        for (n, w) in [a as u32, (a >> 32) as u32, b as u32, (b >> 32) as u32]
            .iter()
            .enumerate()
        {
            vm.set_s(n as u8, f32::from_bits(*w));
        }
        vm.call(BASE).expect("run");
        (
            u64::from(vm.get_s_bits(4)) | (u64::from(vm.get_s_bits(5)) << 32),
            vm.get_reg(0) & FLAGS,
        )
    };
    let sqrt64 = |seed: u32, a: u64| -> (u64, u32) {
        let code: Vec<u8> = [0xeee1u16, 0x1a10, 0xeeb1, 0x2bc0, 0xeef1, 0x0a10, 0x4770]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let abi = HostAbi::default();
        let mut vm =
            Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
        vm.set_reg(1, seed);
        for (n, w) in [a as u32, (a >> 32) as u32].iter().enumerate() {
            vm.set_s(n as u8, f32::from_bits(*w));
        }
        vm.call(BASE).expect("run");
        (
            u64::from(vm.get_s_bits(4)) | (u64::from(vm.get_s_bits(5)) << 32),
            vm.get_reg(0) & FLAGS,
        )
    };
    let one64 = 0x3ff0_0000_0000_0000u64;
    let max64 = 0x7fef_ffff_ffff_ffffu64;
    let inf64 = 0x7ff0_0000_0000_0000u64;
    let sign64 = 0x8000_0000_0000_0000u64;
    let three64 = 0x4008_0000_0000_0000u64;
    // 1/3 rounds down under RN in f64 (up in f32), so RP steps up
    // and the truncating modes keep the RN result.
    assert_eq!(div64(0, one64, three64), (0x3fd5_5555_5555_5555, IXC));
    assert_eq!(div64(RP, one64, three64), (0x3fd5_5555_5555_5556, IXC));
    assert_eq!(div64(RM, one64, three64), (0x3fd5_5555_5555_5555, IXC));
    assert_eq!(div64(RZ, one64, three64), (0x3fd5_5555_5555_5555, IXC));
    assert_eq!(div64(RP, one64 | sign64, three64), (0xbfd5_5555_5555_5555, IXC));
    assert_eq!(div64(RM, one64 | sign64, three64), (0xbfd5_5555_5555_5556, IXC));
    assert_eq!(div64(RP, one64, one64), (one64, 0));
    // Overflow at the next grid point exactly, as in f32:
    // max / (1 - 2^-53) is 2^1024; one ulp less of dividend is
    // just below the maximum.
    assert_eq!(div64(0, max64, 0x3fef_ffff_ffff_ffff), (inf64, OFC | IXC));
    assert_eq!(div64(RP, max64, 0x3fef_ffff_ffff_ffff), (inf64, OFC | IXC));
    assert_eq!(div64(RM, max64, 0x3fef_ffff_ffff_ffff), (max64, OFC | IXC));
    assert_eq!(div64(RZ, max64, 0x3fef_ffff_ffff_ffff), (max64, OFC | IXC));
    assert_eq!(div64(RP, max64 - 1, 0x3fef_ffff_ffff_ffff), (max64, IXC));
    assert_eq!(div64(RZ, max64 - 1, 0x3fef_ffff_ffff_ffff), (max64 - 1, IXC));
    assert_eq!(div64(RZ, max64, 1), (max64, OFC | IXC)); // huge by tiny
    assert_eq!(div64(RP, max64, max64), (one64, 0)); // both huge
    assert_eq!(div64(RP, max64 - 1, max64), (one64 - 1, IXC)); // just below 1
    assert_eq!(div64(RZ, max64 - 1, max64), (one64 - 2, IXC));
    // Tiny and subnormal quotients, both-tiny and tiny-by-huge
    // families: UFC|IXC in every mode.
    assert_eq!(div64(0, 1, 0x4000_0000_0000_0000), (0, UFC | IXC)); // tie
    assert_eq!(div64(RP, 1, 0x4000_0000_0000_0000), (1, UFC | IXC));
    assert_eq!(div64(RZ, 3, 0x4000_0000_0000_0000), (1, UFC | IXC)); // tie
    assert_eq!(div64(RP, 3, 0x4000_0000_0000_0000), (2, UFC | IXC));
    assert_eq!(div64(RP, 1, max64), (1, UFC | IXC));
    assert_eq!(div64(RZ, 1, max64), (0, UFC | IXC));
    assert_eq!(div64(RM, 1 | sign64, max64), (1 | sign64, UFC | IXC));
    assert_eq!(div64(RP, 1, 3), (0x3fd5_5555_5555_5556, IXC)); // both tiny
    assert_eq!(div64(RZ, 1, 3), (0x3fd5_5555_5555_5555, IXC));
    assert_eq!(div64(RP, 3, 2), (0x3ff8_0000_0000_0000, 0)); // exact 3/2
    assert_eq!(div64(RP, 0x0010_0000_0000_0000, three64),
        (0x0005_5555_5555_5556, UFC | IXC));
    assert_eq!(div64(RZ, 0x0010_0000_0000_0000, three64),
        (0x0005_5555_5555_5555, UFC | IXC));
    // Exact zero, DZC, IOC, infinity and NaN as in f32.
    assert_eq!(div64(RM, 0, one64 | sign64), (sign64, 0));
    assert_eq!(div64(RZ, one64, 0), (inf64, DZC));
    assert_eq!(div64(DN | RP, 0, 0), (0x7ff8_0000_0000_0000, IOC));
    assert_eq!(div64(DN | RZ, inf64, inf64), (0x7ff8_0000_0000_0000, IOC));
    assert_eq!(div64(RZ, inf64, 0x4000_0000_0000_0000), (inf64, 0));
    assert_eq!(div64(DN | RM, 0xfff8_0000_0000_0001, one64),
        (0x7ff8_0000_0000_0000, 0));
    // Roots: sqrt(2) rounds up under RN in f64 (down in f32), so
    // RP keeps it and RM/RZ step down; sqrt(3) the other way.
    assert_eq!(sqrt64(0, 0x4000_0000_0000_0000), (0x3ff6_a09e_667f_3bcd, IXC));
    assert_eq!(sqrt64(RP, 0x4000_0000_0000_0000), (0x3ff6_a09e_667f_3bcd, IXC));
    assert_eq!(sqrt64(RM, 0x4000_0000_0000_0000), (0x3ff6_a09e_667f_3bcc, IXC));
    assert_eq!(sqrt64(RZ, 0x4000_0000_0000_0000), (0x3ff6_a09e_667f_3bcc, IXC));
    assert_eq!(sqrt64(RP, three64), (0x3ffb_b67a_e858_4cab, IXC));
    assert_eq!(sqrt64(RZ, three64), (0x3ffb_b67a_e858_4caa, IXC));
    assert_eq!(sqrt64(RP, 3), (0x1e6b_b67a_e858_4cab, IXC)); // subnormal
    assert_eq!(sqrt64(RZ, 3), (0x1e6b_b67a_e858_4caa, IXC));
    assert_eq!(sqrt64(RP, 1), (0x1e60_0000_0000_0000, 0)); // exact coarse
    assert_eq!(sqrt64(RZ, 1), (0x1e60_0000_0000_0000, 0));
    assert_eq!(sqrt64(RP, max64), (0x5ff0_0000_0000_0000, IXC)); // 2^512
    assert_eq!(sqrt64(RZ, max64), (0x5fef_ffff_ffff_ffff, IXC));
    assert_eq!(sqrt64(RP, 0x000f_ffff_ffff_ffff), (0x1fff_ffff_ffff_ffff, IXC));
    assert_eq!(sqrt64(RZ, 0x000f_ffff_ffff_ffff), (0x1fff_ffff_ffff_fffe, IXC));
    assert_eq!(sqrt64(RM, sign64), (sign64, 0)); // sqrt(-0) = -0
    assert_eq!(sqrt64(RZ, inf64), (inf64, 0));
    assert_eq!(sqrt64(DN | RP, one64 | sign64), (0x7ff8_0000_0000_0000, IOC));
    assert_eq!(sqrt64(DN | RZ, 0x7ff0_0000_0000_0001),
        (0x7ff8_0000_0000_0000, IOC));
    // FZ composes as in f32.
    assert_eq!(div64(FZ | RP, one64, 1), (inf64, DZC | IDC));
    assert_eq!(div64(FZ | RM, 1, one64), (0, IDC));
    assert_eq!(div64(FZ | RP, 0x0010_0000_0000_0000, 0x4000_0000_0000_0000),
        (0, UFC));
    assert_eq!(sqrt64(FZ | RP, 1), (0, IDC));
    assert_eq!(sqrt64(FZ | RM, 1 | sign64), (sign64, IDC));
    // Aliasing vdiv.f64 d0, d0, d1 (0xee80, 0x0b01), vdiv.f64
    // d1, d0, d1 (0xee80, 0x1b01) and vsqrt.f64 d0, d0
    // (0xeeb1, 0x0bc0).
    let alias64 = |seed: u32, hw1: u16, hw2: u16, a: u64, b: u64| -> (u64, u64, u32) {
        let code: Vec<u8> = [0xeee1u16, 0x1a10, hw1, hw2, 0xeef1, 0x0a10, 0x4770]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let abi = HostAbi::default();
        let mut vm =
            Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
        vm.set_reg(1, seed);
        for (n, w) in [a as u32, (a >> 32) as u32, b as u32, (b >> 32) as u32]
            .iter()
            .enumerate()
        {
            vm.set_s(n as u8, f32::from_bits(*w));
        }
        vm.call(BASE).expect("run");
        (
            u64::from(vm.get_s_bits(0)) | (u64::from(vm.get_s_bits(1)) << 32),
            u64::from(vm.get_s_bits(2)) | (u64::from(vm.get_s_bits(3)) << 32),
            vm.get_reg(0) & FLAGS,
        )
    };
    assert_eq!(alias64(RP, 0xee80, 0x0b01, one64, three64),
        (0x3fd5_5555_5555_5556, three64, IXC));
    assert_eq!(alias64(RP, 0xee80, 0x1b01, one64, three64),
        (one64, 0x3fd5_5555_5555_5556, IXC));
    assert_eq!(alias64(RZ, 0xeeb1, 0x0bc0, 0x4000_0000_0000_0000, three64),
        (0x3ff6_a09e_667f_3bcc, three64, IXC));
    // NEON vrecpe.f32 d2, d1 (0xffbb, 0x2501) and vrsqrte.f32
    // d2, d1 (0xffbb, 0x2581) stay RN under a seeded RMode
    // (standard FPSCR value), bit-identical to the unseeded run.
    let neon = |seed: u32, hw2: u16, lo: u64| -> (u64, u32) {
        let code: Vec<u8> = [0xeee1u16, 0x1a10, 0xffbb, hw2, 0xeef1, 0x0a10, 0x4770]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let abi = HostAbi::default();
        let mut vm =
            Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
        vm.set_reg(1, seed);
        for (n, w) in [lo as u32, (lo >> 32) as u32].iter().enumerate() {
            vm.set_s(2 + n as u8, f32::from_bits(*w));
        }
        vm.call(BASE).expect("run");
        (
            u64::from(vm.get_s_bits(4)) | (u64::from(vm.get_s_bits(5)) << 32),
            vm.get_reg(0) & FLAGS,
        )
    };
    assert_eq!(neon(RP, 0x2501, pack32([three, one])), neon(0, 0x2501, pack32([three, one])));
    assert_eq!(neon(RM, 0x2581, pack32([three, one])), neon(0, 0x2581, pack32([three, one])));
    assert_eq!(neon(RZ, 0x2501, pack32([0x4000_0000, one])),
        (pack32([0x3eff_8000, 0x3f7f_8000]), 0));
}

#[test]
#[ignore = "Dynarmic FPSCR/FTZ semantics diverge from the retired transpiler"]
fn fpscr_mul_acc_rmode() {
    // FPSCR.RMode (bits 23:22) for scalar multiply-accumulate
    // (vmla/vmls/vnmla/vnmls, f32 and f64), DDI0406C: the
    // product rounds first under its own sign, the accumulate
    // step is FPAdd of the possibly negated accumulator and the
    // possibly negated rounded product, and each step rounds
    // per RMode with its own overflow threshold, IXC and UFC.
    // A negation flips an already-rounded product, so RP/RM
    // are never swapped for the subtract forms. The accumulate
    // IOC test reads the directed product: a truncating
    // overflow product is the maximum against an opposite
    // infinity (no IOC), a ceil-magnitude one is an infinity
    // (IOC) even when RN kept the maximum. An exact zero sum
    // of opposite-sign terms is -0 under RM only. FZ flushes
    // inputs first, a tiny product between the steps and a
    // tiny exact sum after it (UFC, no IXC for the flushed
    // step); DN canonicalizes NaN results in every mode; NEON
    // multiply-accumulate stays RN under the standard FPSCR
    // value. Expectations pre-computed with exact arithmetic
    // (stage2-fpscr-rmodemac-sim.py).
    const IOC: u32 = 1;
    const OFC: u32 = 1 << 2;
    const UFC: u32 = 1 << 3;
    const IXC: u32 = 1 << 4;
    const IDC: u32 = 1 << 7;
    const DN: u32 = 1 << 25;
    const FZ: u32 = 1 << 24;
    const RP: u32 = 1 << 22;
    const RM: u32 = 2 << 22;
    const RZ: u32 = 3 << 22;
    const FLAGS: u32 = IOC | (1 << 1) | OFC | UFC | IXC | IDC;
    // vmsr fpscr, r1; vmla family.f32 s7, s0, s1; vmrs r0, fpscr.
    // Form: 0 vmla, 1 vmls, 2 vnmla, 3 vnmls.
    let mac32 = |seed: u32, form: usize, acc: u32, a: u32, b: u32| -> (u32, u32) {
        let (hw1, hw2): (u16, u16) = match form {
            0 => (0xee40, 0x3a20),
            1 => (0xee40, 0x3a60),
            2 => (0xee50, 0x3a60),
            _ => (0xee50, 0x3a20),
        };
        let code: Vec<u8> = [0xeee1u16, 0x1a10, hw1, hw2, 0xeef1, 0x0a10, 0x4770]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let abi = HostAbi::default();
        let mut vm =
            Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
        vm.set_reg(1, seed);
        vm.set_s(7, f32::from_bits(acc));
        vm.set_s(0, f32::from_bits(a));
        vm.set_s(1, f32::from_bits(b));
        vm.call(BASE).expect("run");
        (vm.get_s_bits(7), vm.get_reg(0) & FLAGS)
    };
    // vmsr fpscr, r1; vmla family.f64 d2, d0, d1; vmrs r0, fpscr.
    let mac64 = |seed: u32, form: usize, acc: u64, a: u64, b: u64| -> (u64, u32) {
        let (hw1, hw2): (u16, u16) = match form {
            0 => (0xee00, 0x2b01),
            1 => (0xee00, 0x2b41),
            2 => (0xee10, 0x2b41),
            _ => (0xee10, 0x2b01),
        };
        let code: Vec<u8> = [0xeee1u16, 0x1a10, hw1, hw2, 0xeef1, 0x0a10, 0x4770]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let abi = HostAbi::default();
        let mut vm =
            Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
        vm.set_reg(1, seed);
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
            vm.get_reg(0) & FLAGS,
        )
    };
    let one = 0x3f80_0000u32;
    let max = 0x7f7f_ffffu32;
    let inf = 0x7f80_0000u32;
    let sign = 0x8000_0000u32;
    let tie = 0x3f80_0800u32; // 1 + 2^-12; squared ties half an ulp up
    // Controls: exact steps and RN are unchanged in every mode.
    assert_eq!(mac32(RP, 0, one, one, one), (0x4000_0000, 0));
    assert_eq!(mac32(RP, 1, one, one, one), (0, 0));
    assert_eq!(mac32(0, 0, 0, tie, tie), (0x3f80_1000, IXC)); // RN product tie
    // Product step: RP steps the positive product up before the
    // accumulate step, and the subtract forms negate that
    // rounded product (bf80_1001, not the bf80_1000 rounding
    // the negated exact product toward +inf would give).
    assert_eq!(mac32(RP, 0, 0, tie, tie), (0x3f80_1001, IXC));
    assert_eq!(mac32(RM, 0, 0, tie, tie), (0x3f80_1000, IXC));
    assert_eq!(mac32(RZ, 0, 0, tie, tie), (0x3f80_1000, IXC));
    assert_eq!(mac32(RP, 1, 0, tie, tie), (0xbf80_1001, IXC));
    assert_eq!(mac32(RM, 1, 0, tie, tie), (0xbf80_1000, IXC));
    assert_eq!(mac32(RP, 2, 0, tie, tie), (0xbf80_1001, IXC));
    assert_eq!(mac32(RM, 2, 0, tie, tie), (0xbf80_1000, IXC));
    assert_eq!(mac32(RP, 3, 0, tie, tie), (0x3f80_1001, IXC));
    assert_eq!(mac32(RZ, 3, 0, tie, tie), (0x3f80_1000, IXC));
    // Accumulate step: 1 + 2^-24 ties; vnmla is -1 - 2^-24.
    assert_eq!(mac32(RP, 0, one, one, 0x3380_0000), (one + 1, IXC));
    assert_eq!(mac32(RM, 0, one, one, 0x3380_0000), (one, IXC));
    assert_eq!(mac32(RZ, 0, one, one, 0x3380_0000), (one, IXC));
    assert_eq!(mac32(RP, 2, one, one, 0x3380_0000), (one | sign, IXC));
    assert_eq!(mac32(RM, 2, one, one, 0x3380_0000), ((one + 1) | sign, IXC));
    assert_eq!(mac32(RP, 1, one, one, 0x3380_0000), (0x3f7f_ffff, 0)); // exact
    // Both steps inexact: the directed product feeds the sum,
    // and for vnmla the two roundings pull opposite ways.
    assert_eq!(mac32(RP, 0, one, tie, tie), (0x4000_0801, IXC));
    assert_eq!(mac32(RM, 0, one, tie, tie), (0x4000_0800, IXC));
    assert_eq!(mac32(RP, 2, one, tie, tie), (0xc000_0800, IXC));
    assert_eq!(mac32(RM, 2, one, tie, tie), (0xc000_0800, IXC));
    // Product overflow: (max - 1 ulp) * (1 + 2^-23) is past the
    // midpoint above the maximum. Truncating modes give the
    // maximum with IXC only, and against an opposite infinity
    // that maximum does not signal IOC; RN/RP give infinity
    // with OFC|IXC and do signal.
    assert_eq!(mac32(0, 0, 0, max - 1, one + 1), (inf, OFC | IXC));
    assert_eq!(mac32(RP, 0, 0, max - 1, one + 1), (inf, OFC | IXC));
    assert_eq!(mac32(RM, 0, 0, max - 1, one + 1), (max, IXC));
    assert_eq!(mac32(RZ, 0, 0, max - 1, one + 1), (max, IXC));
    let (r, flags) = mac32(RP, 0, inf | sign, max - 1, one + 1);
    assert!((r & 0x7fff_ffff) > inf); // NaN class; payload is wasm's at DN=0
    assert_eq!(flags, IOC | OFC | IXC);
    assert_eq!(mac32(RM, 0, inf | sign, max - 1, one + 1), (inf | sign, IXC));
    assert_eq!(mac32(RZ, 1, inf, max - 1, one + 1), (inf, IXC));
    let (r, flags) = mac32(RP, 1, inf, max - 1, one + 1);
    assert!((r & 0x7fff_ffff) > inf);
    assert_eq!(flags, IOC | OFC | IXC);
    // Just above the maximum (max + 0.26 ulp): only the
    // ceil-magnitude mode overflows, and only it signals
    // against the opposite infinity.
    assert_eq!(mac32(RP, 0, 0, 0x5f41_4c34, 0x5fa9_855b), (inf, OFC | IXC));
    assert_eq!(mac32(RM, 0, 0, 0x5f41_4c34, 0x5fa9_855b), (max, IXC));
    let (r, flags) = mac32(RP, 0, inf | sign, 0x5f41_4c34, 0x5fa9_855b);
    assert!((r & 0x7fff_ffff) > inf);
    assert_eq!(flags, IOC | OFC | IXC);
    assert_eq!(mac32(0, 0, inf | sign, 0x5f41_4c34, 0x5fa9_855b), (inf | sign, IXC));
    // Accumulate overflow: maximum plus a quarter/half/full
    // ulp of the maximum (exact products).
    assert_eq!(mac32(RP, 0, max, one, 0x7280_0000), (inf, OFC | IXC));
    assert_eq!(mac32(RM, 0, max, one, 0x7280_0000), (max, IXC));
    assert_eq!(mac32(0, 0, max, one, 0x7300_0000), (inf, OFC | IXC)); // midpoint
    assert_eq!(mac32(RZ, 0, max, one, 0x7300_0000), (max, IXC));
    assert_eq!(mac32(RZ, 0, max, one, 0x7380_0000), (max, OFC | IXC)); // next grid
    assert_eq!(mac32(RP, 0, max, one, 0x7380_0000), (inf, OFC | IXC));
    // Both steps overflow: truncating product is the maximum,
    // then maximum + maximum overflows the accumulate step.
    assert_eq!(mac32(RZ, 0, max, max - 1, one + 1), (max, OFC | IXC));
    assert_eq!(mac32(RP, 0, max, max - 1, one + 1), (inf, OFC | IXC));
    // Tiny products: UFC|IXC in every mode, including a
    // ceil-magnitude step to the minimum normal and a
    // truncating step to a signed zero; the directed product
    // then feeds the accumulate step (1 + tiny steps under RP).
    assert_eq!(mac32(RP, 0, 0, 0x0080_0000, 0x3f7f_ffff), (0x0080_0000, UFC | IXC));
    assert_eq!(mac32(RM, 0, 0, 0x0080_0000, 0x3f7f_ffff), (0x007f_ffff, UFC | IXC));
    assert_eq!(mac32(RP, 0, one, 0x0080_0000, 0x3f7f_ffff), (one + 1, UFC | IXC));
    assert_eq!(mac32(RM, 0, one, 0x0080_0000, 0x3f7f_ffff), (one, UFC | IXC));
    assert_eq!(mac32(RP, 0, 0, 1, 0x3f7f_ffff), (1, UFC | IXC));
    assert_eq!(mac32(RM, 0, 0, 1, 0x3f7f_ffff), (0, UFC | IXC));
    assert_eq!(mac32(RP, 0, 0, 3, 0x3f00_0000), (2, UFC | IXC)); // subnormal tie
    assert_eq!(mac32(RZ, 0, 0, 3, 0x3f00_0000), (1, UFC | IXC));
    // Exact zero sums: opposite-sign terms give -0 under RM
    // only, same-sign zeros keep their sign in every mode.
    assert_eq!(mac32(RM, 1, one, one, one), (sign, 0)); // 1 - 1
    assert_eq!(mac32(RP, 1, one, one, one), (0, 0));
    assert_eq!(mac32(RM, 3, one, one, one), (sign, 0)); // -1 + 1
    assert_eq!(mac32(RZ, 3, one, one, one), (0, 0));
    assert_eq!(mac32(RM, 0, sign, 0, one), (sign, 0)); // -0 + +0
    assert_eq!(mac32(RP, 0, sign, 0, one), (0, 0));
    assert_eq!(mac32(RM, 2, 0, 0, one), (sign, 0)); // -0 + -0
    assert_eq!(mac32(RP, 2, 0, 0, one), (sign, 0));
    assert_eq!(mac32(RM, 1, sign, 0, one), (sign, 0)); // -0 + -0
    // FZ composes in both steps: subnormal inputs flush
    // (IDC), a tiny product flushes between the steps and a
    // tiny exact sum after it (UFC, no IXC), in every mode.
    assert_eq!(mac32(FZ | RP, 0, 0, 0x0080_0000, 0x3f00_0000), (0, UFC));
    assert_eq!(mac32(FZ | RM, 0, 0, 0x0080_0000, 0x3f7f_ffff), (0, UFC));
    assert_eq!(mac32(FZ | RP, 0, 1, one, one), (one, IDC)); // subnormal acc
    assert_eq!(mac32(FZ | RM, 0, 0, 1, one), (0, IDC)); // subnormal factor
    assert_eq!(mac32(FZ | RP, 0, 0x0080_0000, 0x8080_0001, one), (sign, UFC));
    assert_eq!(mac32(FZ | RM, 3, 0, 0x0080_0000, 0x3f00_0000), (sign, UFC));
    assert_eq!(mac32(FZ | RP, 3, 0, 0x0080_0000, 0x3f00_0000), (0, UFC));
    assert_eq!(mac32(FZ | RP, 2, 0, 0x0080_0000, 0x3f00_0000), (sign, UFC));
    // Infinity and NaN operands ignore RMode; DN
    // canonicalizes the NaN result; the product step still
    // raises IXC against a quiet-NaN accumulator.
    assert_eq!(mac32(RZ, 0, one, inf, 0x4000_0000), (inf, 0));
    assert_eq!(mac32(RP, 0, inf, one, inf), (inf, 0));
    assert_eq!(mac32(DN | RP, 0, one, 0, inf), (0x7fc0_0000, IOC));
    assert_eq!(mac32(DN | RZ, 0, 0x7f80_0001, one, one), (0x7fc0_0000, IOC));
    assert_eq!(mac32(RP, 0, 0x7fc0_0001, tie, tie).1, IXC);
    let (r, flags) = mac32(RZ, 0, one, 0, inf);
    assert!((r & 0x7fff_ffff) > inf);
    assert_eq!(flags, IOC);
    // Aliasing: the accumulator may be a product operand.
    // vmla.f32 s0, s0, s1 (0xee00, 0x0a20); vmla.f32 s1, s0, s1
    // is (0xee40, 0x0a20) with the result in s1.
    let alias32 = |seed: u32, hw1: u16, hw2: u16, a: u32, b: u32| -> (u32, u32, u32) {
        let code: Vec<u8> = [0xeee1u16, 0x1a10, hw1, hw2, 0xeef1, 0x0a10, 0x4770]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let abi = HostAbi::default();
        let mut vm =
            Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
        vm.set_reg(1, seed);
        vm.set_s(0, f32::from_bits(a));
        vm.set_s(1, f32::from_bits(b));
        vm.call(BASE).expect("run");
        (vm.get_s_bits(0), vm.get_s_bits(1), vm.get_reg(0) & FLAGS)
    };
    assert_eq!(alias32(RP, 0xee00, 0x0a20, tie, tie), (0x4000_0c01, tie, IXC));
    assert_eq!(alias32(RP, 0xee40, 0x0a20, tie, tie), (tie, 0x4000_0c01, IXC));

    // Double precision: the same rules on the f64 grid.
    let one64 = 0x3ff0_0000_0000_0000u64;
    let max64 = 0x7fef_ffff_ffff_ffffu64;
    let inf64 = 0x7ff0_0000_0000_0000u64;
    let sign64 = 0x8000_0000_0000_0000u64;
    // (1 + 2^-26)(1 + 2^-27) ties half an ulp above the even
    // neighbour 1 + 3 * 2^-27.
    let tie_a = 0x3ff0_0000_0400_0000u64;
    let tie_b = 0x3ff0_0000_0200_0000u64;
    assert_eq!(mac64(0, 0, 0, tie_a, tie_b), (0x3ff0_0000_0600_0000, IXC));
    assert_eq!(mac64(RP, 0, 0, tie_a, tie_b), (0x3ff0_0000_0600_0001, IXC));
    assert_eq!(mac64(RM, 0, 0, tie_a, tie_b), (0x3ff0_0000_0600_0000, IXC));
    assert_eq!(mac64(RP, 1, 0, tie_a, tie_b), (0xbff0_0000_0600_0001, IXC));
    assert_eq!(mac64(RP, 2, 0, tie_a, tie_b), (0xbff0_0000_0600_0001, IXC));
    assert_eq!(mac64(RM, 3, 0, tie_a, tie_b), (0x3ff0_0000_0600_0000, IXC));
    // Accumulate tie 1 + 2^-53, and both steps inexact.
    assert_eq!(mac64(RP, 0, one64, one64, 0x3ca0_0000_0000_0000), (one64 + 1, IXC));
    assert_eq!(mac64(RM, 0, one64, one64, 0x3ca0_0000_0000_0000), (one64, IXC));
    assert_eq!(mac64(RM, 2, one64, one64, 0x3ca0_0000_0000_0000),
        ((one64 + 1) | sign64, IXC));
    assert_eq!(mac64(RP, 0, one64, tie_a, tie_b), (0x4000_0000_0300_0001, IXC));
    assert_eq!(mac64(RM, 0, one64, tie_a, tie_b), (0x4000_0000_0300_0000, IXC));
    // Product overflow against an opposite infinity, and
    // accumulate overflow at the quarter/midpoint ulp.
    let (r, flags) = mac64(RP, 0, inf64 | sign64, max64 - 1, one64 + 1);
    assert!((r & 0x7fff_ffff_ffff_ffff) > inf64);
    assert_eq!(flags, IOC | OFC | IXC);
    assert_eq!(mac64(RM, 0, inf64 | sign64, max64 - 1, one64 + 1), (inf64 | sign64, IXC));
    assert_eq!(mac64(RP, 0, max64, one64, 0x7c80_0000_0000_0000), (inf64, OFC | IXC));
    assert_eq!(mac64(RM, 0, max64, one64, 0x7c80_0000_0000_0000), (max64, IXC));
    assert_eq!(mac64(RZ, 0, max64, one64, 0x7c90_0000_0000_0000), (max64, IXC));
    // Tiny products, both-subnormal included: a
    // ceil-magnitude mode steps up to the minimum subnormal
    // (negated after rounding for vnmla), truncating modes
    // keep the signed zero; UFC|IXC in every mode.
    assert_eq!(mac64(RP, 0, 0, 1, 1), (1, UFC | IXC));
    assert_eq!(mac64(RM, 0, 0, 1, 1), (0, UFC | IXC));
    assert_eq!(mac64(RP, 2, 0, 1, 1), (sign64 | 1, UFC | IXC));
    assert_eq!(mac64(RZ, 2, 0, 1, 1), (sign64, UFC | IXC));
    assert_eq!(mac64(RP, 0, one64, 1, 1), (one64 + 1, UFC | IXC));
    assert_eq!(mac64(RM, 0, 0, 0x0010_0000_0000_0000, 0x3fef_ffff_ffff_ffff),
        (0x000f_ffff_ffff_ffff, UFC | IXC));
    // Exact zero sign and FZ composition, as in f32.
    assert_eq!(mac64(RM, 1, one64, one64, one64), (sign64, 0));
    assert_eq!(mac64(RP, 1, one64, one64, one64), (0, 0));
    assert_eq!(mac64(FZ | RP, 0, 0, 0x0010_0000_0000_0000, 0x3fe0_0000_0000_0000),
        (0, UFC));
    assert_eq!(mac64(FZ | RM, 0, 0x0010_0000_0000_0000, 0x8010_0000_0000_0001, one64),
        (sign64, UFC));
    assert_eq!(mac64(DN | RP, 0, one64, 0, inf64), (0x7ff8_0000_0000_0000, IOC));
    // Aliasing vmla.f64 d0, d0, d1 (0xee00, 0x0b01).
    let code: Vec<u8> = [0xeee1u16, 0x1a10, 0xee00, 0x0b01, 0xeef1, 0x0a10, 0x4770]
        .iter()
        .flat_map(|h| h.to_le_bytes())
        .collect();
    let abi = HostAbi::default();
    let mut vm =
        Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
    vm.set_reg(1, RP);
    for (n, w) in [tie_a as u32, (tie_a >> 32) as u32, tie_b as u32, (tie_b >> 32) as u32]
        .iter()
        .enumerate()
    {
        vm.set_s(n as u8, f32::from_bits(*w));
    }
    vm.call(BASE).expect("run");
    assert_eq!(
        u64::from(vm.get_s_bits(0)) | (u64::from(vm.get_s_bits(1)) << 32),
        0x4000_0000_0500_0001
    );
    assert_eq!(vm.get_reg(0) & FLAGS, IXC);
    // NEON vmla.f32 d2, d0, d1 (0xef00, 0x2d11) stays RN
    // under a seeded RMode, lanes bit-identical to RN.
    let neon = |seed: u32, acc: u64, a: u64, b: u64| -> (u64, u32) {
        let code: Vec<u8> = [0xeee1u16, 0x1a10, 0xef00, 0x2d11, 0xeef1, 0x0a10, 0x4770]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let abi = HostAbi::default();
        let mut vm =
            Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
        vm.set_reg(1, seed);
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
            vm.get_reg(0) & FLAGS,
        )
    };
    assert_eq!(
        neon(RP, pack32([0, one]), pack32([tie, one]), pack32([tie, 0x3380_0000])),
        (pack32([0x3f80_1000, one]), IXC)
    );
    assert_eq!(
        neon(RM, pack32([0, one]), pack32([tie, one]), pack32([tie, 0x3380_0000])),
        (pack32([0x3f80_1000, one]), IXC)
    );
}

#[test]
#[ignore = "Dynarmic FPSCR/FTZ semantics diverge from the retired transpiler"]
fn fpscr_flush_to_zero_convert() {
    const IOC: u32 = 1;
    const OFC: u32 = 1 << 2;
    const UFC: u32 = 1 << 3;
    const IXC: u32 = 1 << 4;
    const IDC: u32 = 1 << 7;
    const FZ: u32 = 1 << 24;
    const FLAGS: u32 = IOC | OFC | UFC | IXC | IDC;
    // Run `vmsr fpscr, r1` (seed), one f32-source conversion writing s7,
    // `vmrs r0, fpscr`. Returns (s7 bits, fpscr, s0 bits): the last pins
    // that a flushed source register keeps its subnormal bits.
    let run32 = |hw1: u16, hw2: u16, seed: u32, a: u32| -> (u32, u32, u32) {
        let code: Vec<u8> = [0xeee1u16, 0x1a10, hw1, hw2, 0xeef1, 0x0a10, 0x4770]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let abi = HostAbi::default();
        let mut vm =
            Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
        vm.set_reg(1, seed);
        vm.set_s(0, f32::from_bits(a));
        vm.call(BASE).expect("run");
        (vm.get_s_bits(7), vm.get_reg(0) & FLAGS, vm.get_s_bits(0))
    };
    // f32-source conversion widening to d2: (d2 low, d2 high, fpscr, s0).
    let run32to64 = |hw1: u16, hw2: u16, seed: u32, a: u32| -> (u32, u32, u32, u32) {
        let code: Vec<u8> = [0xeee1u16, 0x1a10, hw1, hw2, 0xeef1, 0x0a10, 0x4770]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let abi = HostAbi::default();
        let mut vm =
            Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
        vm.set_reg(1, seed);
        vm.set_s(0, f32::from_bits(a));
        vm.call(BASE).expect("run");
        (
            vm.get_s_bits(4),
            vm.get_s_bits(5),
            vm.get_reg(0) & FLAGS,
            vm.get_s_bits(0),
        )
    };
    // f64-source conversion from d0 writing s7: (s7 bits, fpscr, s0, s1).
    let run64 = |hw1: u16, hw2: u16, seed: u32, a: u64| -> (u32, u32, u32, u32) {
        let code: Vec<u8> = [0xeee1u16, 0x1a10, hw1, hw2, 0xeef1, 0x0a10, 0x4770]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let abi = HostAbi::default();
        let mut vm =
            Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
        vm.set_reg(1, seed);
        vm.set_s(0, f32::from_bits(a as u32));
        vm.set_s(1, f32::from_bits((a >> 32) as u32));
        vm.call(BASE).expect("run");
        (
            vm.get_s_bits(7),
            vm.get_reg(0) & FLAGS,
            vm.get_s_bits(0),
            vm.get_s_bits(1),
        )
    };
    // Integer-source conversion widening to d2: (d2 low, d2 high, fpscr).
    let runint64 = |hw1: u16, hw2: u16, seed: u32, a: u32| -> (u32, u32, u32) {
        let code: Vec<u8> = [0xeee1u16, 0x1a10, hw1, hw2, 0xeef1, 0x0a10, 0x4770]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let abi = HostAbi::default();
        let mut vm =
            Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
        vm.set_reg(1, seed);
        vm.set_s(0, f32::from_bits(a));
        vm.call(BASE).expect("run");
        (vm.get_s_bits(4), vm.get_s_bits(5), vm.get_reg(0) & FLAGS)
    };
    // Aliasing: seed FZ, s0 = a, s1 = b, one conversion, (s0, s1, fpscr).
    let run32_alias = |hw1: u16, hw2: u16, a: u32, b: u32| -> (u32, u32, u32) {
        let code: Vec<u8> = [0xeee1u16, 0x1a10, hw1, hw2, 0xeef1, 0x0a10, 0x4770]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let abi = HostAbi::default();
        let mut vm =
            Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
        vm.set_reg(1, FZ);
        vm.set_s(0, f32::from_bits(a));
        vm.set_s(1, f32::from_bits(b));
        vm.call(BASE).expect("run");
        (vm.get_s_bits(0), vm.get_s_bits(1), vm.get_reg(0) & FLAGS)
    };
    // f64 aliasing: seed FZ, d0 = (s1, s0), one conversion, (s0, s1, fpscr).
    let run64_alias = |hw1: u16, hw2: u16, lo: u32, hi: u32| -> (u32, u32, u32) {
        let code: Vec<u8> = [0xeee1u16, 0x1a10, hw1, hw2, 0xeef1, 0x0a10, 0x4770]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let abi = HostAbi::default();
        let mut vm =
            Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
        vm.set_reg(1, FZ);
        vm.set_s(0, f32::from_bits(lo));
        vm.set_s(1, f32::from_bits(hi));
        vm.call(BASE).expect("run");
        (vm.get_s_bits(0), vm.get_s_bits(1), vm.get_reg(0) & FLAGS)
    };
    let one = 1.0f32.to_bits();
    let inf = f32::INFINITY.to_bits();
    // vcvt.s32.f32 s7, s0 (0xeefd, 0x3ac0): a flushed subnormal converts to
    // 0 with IDC and no IXC; without FZ the same value converts to 0 with
    // IXC (the fraction is discarded), which is the discriminator.
    assert_eq!(run32(0xeefd, 0x3ac0, FZ, 1), (0, IDC, 1));
    assert_eq!(run32(0xeefd, 0x3ac0, FZ, 0x8000_0001), (0, IDC, 0x8000_0001));
    assert_eq!(run32(0xeefd, 0x3ac0, FZ, 0x007f_ffff), (0, IDC, 0x007f_ffff));
    assert_eq!(run32(0xeefd, 0x3ac0, FZ, 1.5f32.to_bits()), (1, IXC, 1.5f32.to_bits()));
    assert_eq!(
        run32(0xeefd, 0x3ac0, FZ, 2_147_483_648.0f32.to_bits()),
        (0x7fff_ffff, IOC, 2_147_483_648.0f32.to_bits())
    );
    assert_eq!(run32(0xeefd, 0x3ac0, FZ, (-0.5f32).to_bits()), (0, IXC, (-0.5f32).to_bits()));
    assert_eq!(run32(0xeefd, 0x3ac0, 0, 1), (0, IXC, 1));
    assert_eq!(run32(0xeefd, 0x3ac0, 0, 0x8000_0001), (0, IXC, 0x8000_0001));
    // vcvt.u32.f32 s7, s0 (0xeefc, 0x3ac0): a flushed negative subnormal
    // is -0, not a negative value, so no IOC; without FZ it is IXC.
    assert_eq!(run32(0xeefc, 0x3ac0, FZ, 1), (0, IDC, 1));
    assert_eq!(run32(0xeefc, 0x3ac0, FZ, 0x8000_0001), (0, IDC, 0x8000_0001));
    assert_eq!(run32(0xeefc, 0x3ac0, FZ, (-0.5f32).to_bits()), (0, IXC, (-0.5f32).to_bits()));
    assert_eq!(run32(0xeefc, 0x3ac0, FZ, (-1.0f32).to_bits()), (0, IOC, (-1.0f32).to_bits()));
    assert_eq!(run32(0xeefc, 0x3ac0, 0, 1), (0, IXC, 1));
    // vcvt.f32.s32 / vcvt.f32.u32 s7, s0 (0xeef8, 0x3ac0 / 0x3a40): the
    // input is an integer, so FZ changes nothing and raises nothing new.
    assert_eq!(
        run32(0xeef8, 0x3ac0, FZ, 16_777_217),
        (16_777_216.0f32.to_bits(), IXC, 16_777_217)
    );
    assert_eq!(run32(0xeef8, 0x3ac0, FZ, 1), (one, 0, 1));
    assert_eq!(
        run32(0xeef8, 0x3a40, FZ, u32::MAX),
        (4_294_967_296.0f32.to_bits(), IXC, u32::MAX)
    );
    // vcvt.f64.f32 d2, s0 (0xeeb7, 0x2ac0): a flushed subnormal widens to
    // a signed zero with IDC; widening itself is exact and raises nothing.
    assert_eq!(run32to64(0xeeb7, 0x2ac0, FZ, 1), (0, 0, IDC, 1));
    assert_eq!(
        run32to64(0xeeb7, 0x2ac0, FZ, 0x8000_0001),
        (0, 0x8000_0000, IDC, 0x8000_0001)
    );
    assert_eq!(
        run32to64(0xeeb7, 0x2ac0, FZ, 0x7f80_0001),
        (0x2000_0000, 0x7ff8_0000, IOC, 0x7f80_0001)
    );
    assert_eq!(
        run32to64(0xeeb7, 0x2ac0, FZ, 1.1f32.to_bits()),
        (0xa000_0000, 0x3ff1_9999, 0, 1.1f32.to_bits())
    );
    // Without FZ the subnormal survives the widening exactly (2^-149).
    assert_eq!(
        run32to64(0xeeb7, 0x2ac0, 0, 1),
        (0, 0x36a0_0000, 0, 1)
    );
    // vcvt.s32.f64 s7, d0 (0xeefd, 0x3bc0) and vcvt.u32.f64 (0xeefc, 0x3bc0):
    // the f64 twins of the f32 int conversions, with the same flush rule.
    assert_eq!(run64(0xeefd, 0x3bc0, FZ, 1), (0, IDC, 1, 0));
    assert_eq!(
        run64(0xeefd, 0x3bc0, FZ, 0x8000_0000_0000_0001),
        (0, IDC, 1, 0x8000_0000)
    );
    assert_eq!(
        run64(0xeefd, 0x3bc0, FZ, 2_147_483_648.0f64.to_bits()),
        (0x7fff_ffff, IOC, 0, 0x41e0_0000)
    );
    assert_eq!(run64(0xeefd, 0x3bc0, FZ, 1.5f64.to_bits()), (1, IXC, 0, 0x3ff8_0000));
    assert_eq!(run64(0xeefd, 0x3bc0, 0, 1), (0, IXC, 1, 0));
    assert_eq!(
        run64(0xeefd, 0x3bc0, FZ, (-0.5f64).to_bits()),
        (0, IXC, 0, 0xbfe0_0000)
    );
    assert_eq!(run64(0xeefc, 0x3bc0, FZ, 1), (0, IDC, 1, 0));
    assert_eq!(
        run64(0xeefc, 0x3bc0, FZ, 0x8000_0000_0000_0001),
        (0, IDC, 1, 0x8000_0000)
    );
    assert_eq!(run64(0xeefc, 0x3bc0, FZ, (-1.0f64).to_bits()), (0, IOC, 0, 0xbff0_0000));
    assert_eq!(run64(0xeefc, 0x3bc0, 0, 1), (0, IXC, 1, 0));
    // vcvt.f32.f64 s7, d0 (0xeef7, 0x3bc0): the narrowing. An exact-tiny
    // value flushes with UFC and no IXC; so does an inexact-tiny one, and
    // the IXC a non-FZ run raises is suppressed. A subnormal f64 input
    // flushes first (IDC), so its result is an exact zero with no UFC.
    let below_min = (f32::MIN_POSITIVE as f64) * (1.0 - f64::EPSILON);
    assert_eq!(
        run64(0xeef7, 0x3bc0, FZ, (2f64.powi(-127)).to_bits()),
        (0, UFC, 0, 0x3800_0000)
    );
    assert_eq!(
        run64(0xeef7, 0x3bc0, FZ, (-2f64.powi(-127)).to_bits()),
        (0x8000_0000, UFC, 0, 0xb800_0000)
    );
    assert_eq!(
        run64(0xeef7, 0x3bc0, FZ, below_min.to_bits()),
        (0, UFC, 0xffff_fffe, 0x380f_ffff)
    );
    assert_eq!(run64(0xeef7, 0x3bc0, FZ, 1e-50f64.to_bits()), (0, UFC, 0x4ad4_b81f, 0x358d_ee7a));
    assert_eq!(run64(0xeef7, 0x3bc0, FZ, 1), (0, IDC, 1, 0));
    assert_eq!(
        run64(0xeef7, 0x3bc0, FZ, 0x8000_0000_0000_0001),
        (0x8000_0000, IDC, 1, 0x8000_0000)
    );
    assert_eq!(
        run64(0xeef7, 0x3bc0, FZ, (f32::MIN_POSITIVE as f64).to_bits()),
        (0x0080_0000, 0, 0, 0x3810_0000)
    );
    assert_eq!(
        run64(0xeef7, 0x3bc0, FZ, 1e300f64.to_bits()),
        (inf, OFC | IXC, 0x8800_759c, 0x7e37_e43c)
    );
    assert_eq!(
        run64(0xeef7, 0x3bc0, FZ, 1.1f64.to_bits()),
        (1.1f32.to_bits(), IXC, 0x9999_999a, 0x3ff1_9999)
    );
    assert_eq!(
        run64(0xeef7, 0x3bc0, FZ, 1.5f64.to_bits()),
        (1.5f32.to_bits(), 0, 0, 0x3ff8_0000)
    );
    assert_eq!(
        run64(0xeef7, 0x3bc0, FZ, 0x7ff0_0000_0000_0001),
        (0x7fc0_0000, IOC, 1, 0x7ff0_0000)
    );
    assert_eq!(
        run64(0xeef7, 0x3bc0, FZ, 0x7ff8_0000_0000_0000),
        (0x7fc0_0000, 0, 0, 0x7ff8_0000)
    );
    assert_eq!(
        run64(0xeef7, 0x3bc0, FZ, f64::INFINITY.to_bits()),
        (inf, 0, 0, 0x7ff0_0000)
    );
    assert_eq!(
        run64(0xeef7, 0x3bc0, FZ, (-0.0f64).to_bits()),
        (0x8000_0000, 0, 0, 0x8000_0000)
    );
    assert_eq!(
        run64(
            0xeef7,
            0x3bc0,
            FZ,
            (f32::from_bits(0x007f_ffff) as f64).to_bits()
        ),
        (0, UFC, 0xc000_0000, 0x380f_ffff)
    );
    // FZ=0 controls for the narrowing: exact-tiny survives with no flags,
    // inexact-tiny raises UFC|IXC, and a subnormal input demotes to zero
    // with UFC|IXC (tiny before rounding and inexact).
    assert_eq!(
        run64(0xeef7, 0x3bc0, 0, (2f64.powi(-127)).to_bits()),
        (0x0040_0000, 0, 0, 0x3800_0000)
    );
    assert_eq!(
        run64(0xeef7, 0x3bc0, 0, below_min.to_bits()),
        (0x0080_0000, UFC | IXC, 0xffff_fffe, 0x380f_ffff)
    );
    assert_eq!(
        run64(0xeef7, 0x3bc0, 0, 1e-50f64.to_bits()),
        (0, UFC | IXC, 0x4ad4_b81f, 0x358d_ee7a)
    );
    assert_eq!(run64(0xeef7, 0x3bc0, 0, 1), (0, UFC | IXC, 1, 0));
    assert_eq!(
        run64(
            0xeef7,
            0x3bc0,
            0,
            (f32::from_bits(0x007f_ffff) as f64).to_bits()
        ),
        (0x007f_ffff, 0, 0xc000_0000, 0x380f_ffff)
    );
    // vcvt.f64.s32 / vcvt.f64.u32 d2, s0 (0xeeb8, 0x2bc0 / 0x2b00): the
    // integer input is never flushed and the conversion is always exact.
    assert_eq!(runint64(0xeeb8, 0x2bc0, FZ, 3), (0, 0x4008_0000, 0));
    assert_eq!(
        runint64(0xeeb8, 0x2bc0, FZ, (-2i32) as u32),
        (0, 0xc000_0000, 0)
    );
    assert_eq!(
        runint64(0xeeb8, 0x2b40, FZ, u32::MAX),
        (0xffe0_0000, 0x41ef_ffff, 0)
    );
    // Aliasing: the destination may be the source. vcvt.s32.f32 s0, s0 is
    // (0xeebd, 0x0ac0) and s1, s1 is (0xeefd, 0x0ae0); the flushed result
    // lands in the destination and the restore must not overwrite it.
    assert_eq!(run32_alias(0xeebd, 0x0ac0, 1, 0), (0, 0, IDC));
    assert_eq!(run32_alias(0xeefd, 0x0ae0, 0, 1), (0, 0, IDC));
    assert_eq!(run32_alias(0xeebd, 0x0ae0, 0, 1), (0, 1, IDC));
    // vcvt.s32.f64 s0, d0 is (0xeebd, 0x0bc0) and s1, d0 is (0xeefd,
    // 0x0b80): s0/s1 are the halves of d0, so restoring d0 after the
    // conversion would overwrite the integer result.
    assert_eq!(run64_alias(0xeebd, 0x0bc0, 1, 0), (0, 0, IDC));
    assert_eq!(run64_alias(0xeefd, 0x0bc0, 1, 0x8000_0000), (1, 0, IDC));
    // The other half of the source double is untouched by the
    // conversion and keeps its bits: s0, d0 with d0 = -2^-1074 leaves
    // s1 = 0x80000000 (the flushed high half is restored, not the
    // result in s0).
    assert_eq!(
        run64_alias(0xeebd, 0x0bc0, 1, 0x8000_0000),
        (0, 0x8000_0000, IDC)
    );
    // vcvt.f64.f32 d0, s0 is (0xeeb7, 0x0ac0) and d0, s1 is (0xeeb7,
    // 0x0ae0): the source is a half of the destination double, so
    // restoring it would corrupt the widened zero.
    assert_eq!(run64_alias(0xeeb7, 0x0ac0, 1, 0), (0, 0, IDC));
    assert_eq!(run64_alias(0xeeb7, 0x0ae0, 0, 1), (0, 0, IDC));
    // vcvt.f32.f64 s0, d0 is (0xeeb7, 0x0bc0) and s1, d0 is (0xeef7,
    // 0x0b80): the destination is a half of the source double, so
    // restoring the double would overwrite the narrowed result.
    assert_eq!(run64_alias(0xeeb7, 0x0bc0, 1, 0), (0, 0, IDC));
    assert_eq!(
        run64_alias(0xeef7, 0x0bc0, 0, 0x3800_0000),
        (0, 0, UFC)
    );
    // The other half of the source double keeps its bits here too:
    // s0, d0 with d0 = 2^-127 leaves s1 = 0x38000000.
    assert_eq!(
        run64_alias(0xeeb7, 0x0bc0, 0, 0x3800_0000),
        (0, 0x3800_0000, UFC)
    );
    // Half-precision conversions: FZ has no effect on them (the control
    // is FZ16, ARMv8-only), so a subnormal half widens exactly with no
    // IDC, and a value that is a subnormal half survives the narrowing.
    // vcvtb.f32.f16 s7, s0 (0xeef2, 0x3a40): 0x0001 -> 2^-24.
    assert_eq!(run32(0xeef2, 0x3a40, FZ, 1), (0x3380_0000, 0, 1));
    assert_eq!(run32(0xeef2, 0x3a40, 0, 1), (0x3380_0000, 0, 1));
    // vcvtb.f16.f32 s7, s0 (0xeef3, 0x3a40): 2^-24 -> 0x0001 in the low
    // half of s7.
    let half32 = |hw1: u16, hw2: u16, seed: u32, a: u32| -> (u32, u32) {
        let code: Vec<u8> = [0xeee1u16, 0x1a10, hw1, hw2, 0xeef1, 0x0a10, 0x4770]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let abi = HostAbi::default();
        let mut vm =
            Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
        vm.set_reg(1, seed);
        vm.set_s(0, f32::from_bits(a));
        vm.call(BASE).expect("run");
        (vm.get_s_bits(7) & 0xffff, vm.get_reg(0) & FLAGS)
    };
    assert_eq!(
        half32(0xeef3, 0x3a40, FZ, (2f32.powi(-24)).to_bits()),
        (0x0001, 0)
    );
    assert_eq!(
        half32(0xeef3, 0x3a40, 0, (2f32.powi(-24)).to_bits()),
        (0x0001, 0)
    );
}

#[test]
#[ignore = "Dynarmic FPSCR/FTZ semantics diverge from the retired transpiler"]
fn fpscr_rmode_vcvtr() {
    const IOC: u32 = 1;
    const IXC: u32 = 1 << 4;
    const IDC: u32 = 1 << 7;
    const FZ: u32 = 1 << 24;
    const RN: u32 = 0;
    const RP: u32 = 1 << 22;
    const RM: u32 = 2 << 22;
    const RZ: u32 = 3 << 22;
    const FLAGS: u32 = IOC | IXC | IDC;
    const MODES: [u32; 4] = [RN, RP, RM, RZ];
    // Run `vmsr fpscr, r1` (seed), one vcvtr writing s7, `vmrs r0, fpscr`.
    // Returns (s7 bits, fpscr, s0 bits). `vcvtr` is `vcvt` with word bit 7
    // clear, so the encodings below are the `vcvt` ones with 0x80 less in
    // the second halfword.
    let run32 = |hw1: u16, hw2: u16, seed: u32, a: u32| -> (u32, u32, u32) {
        let code: Vec<u8> = [0xeee1u16, 0x1a10, hw1, hw2, 0xeef1, 0x0a10, 0x4770]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let abi = HostAbi::default();
        let mut vm =
            Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
        vm.set_reg(1, seed);
        vm.set_s(0, f32::from_bits(a));
        vm.call(BASE).expect("run");
        (vm.get_s_bits(7), vm.get_reg(0) & FLAGS, vm.get_s_bits(0))
    };
    // f64-source vcvtr from d0 writing s7: (s7 bits, fpscr, s0, s1).
    let run64 = |hw1: u16, hw2: u16, seed: u32, a: u64| -> (u32, u32, u32, u32) {
        let code: Vec<u8> = [0xeee1u16, 0x1a10, hw1, hw2, 0xeef1, 0x0a10, 0x4770]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let abi = HostAbi::default();
        let mut vm =
            Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
        vm.set_reg(1, seed);
        vm.set_s(0, f32::from_bits(a as u32));
        vm.set_s(1, f32::from_bits((a >> 32) as u32));
        vm.call(BASE).expect("run");
        (
            vm.get_s_bits(7),
            vm.get_reg(0) & FLAGS,
            vm.get_s_bits(0),
            vm.get_s_bits(1),
        )
    };
    // Aliasing with a seed: s0 = a, s1 = b, one conversion, (s0, s1, fpscr).
    let run32a = |hw1: u16, hw2: u16, seed: u32, a: u32, b: u32| -> (u32, u32, u32) {
        let code: Vec<u8> = [0xeee1u16, 0x1a10, hw1, hw2, 0xeef1, 0x0a10, 0x4770]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let abi = HostAbi::default();
        let mut vm =
            Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
        vm.set_reg(1, seed);
        vm.set_s(0, f32::from_bits(a));
        vm.set_s(1, f32::from_bits(b));
        vm.call(BASE).expect("run");
        (vm.get_s_bits(0), vm.get_s_bits(1), vm.get_reg(0) & FLAGS)
    };
    // f64 aliasing with a seed: d0 = (s1, s0), one conversion, (s0, s1, fpscr).
    let run64a = |hw1: u16, hw2: u16, seed: u32, lo: u32, hi: u32| -> (u32, u32, u32) {
        let code: Vec<u8> = [0xeee1u16, 0x1a10, hw1, hw2, 0xeef1, 0x0a10, 0x4770]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let abi = HostAbi::default();
        let mut vm =
            Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
        vm.set_reg(1, seed);
        vm.set_s(0, f32::from_bits(lo));
        vm.set_s(1, f32::from_bits(hi));
        vm.call(BASE).expect("run");
        (vm.get_s_bits(0), vm.get_s_bits(1), vm.get_reg(0) & FLAGS)
    };
    // vcvtr.s32.f32 s7, s0 (0xeefd, 0x3a40): exact .5 ties under every
    // mode. RN ties to even (0.5 -> 0, 1.5 -> 2, 2.5 -> 2, 3.5 -> 4);
    // RP/RM round up/down; RZ truncates like vcvt. Every tie is inexact.
    for (a, want) in [
        (0x3fc0_0000, [2, 2, 1, 1]), // 1.5
        (0x3f00_0000u32, [0u32, 1, 0, 0]), // 0.5
        (0x4020_0000, [2, 3, 2, 2]), // 2.5
        (0x4060_0000, [4, 4, 3, 3]), // 3.5
        (0xbf00_0000, [0, 0, 0xffff_ffff, 0]), // -0.5
        (0xbfc0_0000, [0xffff_fffe, 0xffff_ffff, 0xffff_fffe, 0xffff_ffff]), // -1.5
        (0xc020_0000, [0xffff_fffe, 0xffff_fffe, 0xffff_fffd, 0xffff_fffe]), // -2.5
        (0xc060_0000, [0xffff_fffc, 0xffff_fffd, 0xffff_fffc, 0xffff_fffd]), // -3.5
    ] {
        for (i, mode) in MODES.iter().enumerate() {
            assert_eq!(run32(0xeefd, 0x3a40, *mode, a), (want[i], IXC, a));
        }
    }
    // Exact integers round to themselves with no flags, in every mode.
    for mode in MODES {
        assert_eq!(
            run32(0xeefd, 0x3a40, mode, 1.0f32.to_bits()),
            (1, 0, 1.0f32.to_bits())
        );
        assert_eq!(
            run32(0xeefd, 0x3a40, mode, (-1.0f32).to_bits()),
            (0xffff_ffff, 0, (-1.0f32).to_bits())
        );
        assert_eq!(run32(0xeefd, 0x3a40, mode, 0), (0, 0, 0));
        assert_eq!(run32(0xeefd, 0x3a40, mode, 0x8000_0000), (0, 0, 0x8000_0000));
    }
    // Overflow is judged on the rounded value: 2^31 and just below -2^31
    // are IOC in every mode; the largest f32 below 2^31 is exact.
    for mode in MODES {
        assert_eq!(
            run32(0xeefd, 0x3a40, mode, 2_147_483_648.0f32.to_bits()),
            (0x7fff_ffff, IOC, 2_147_483_648.0f32.to_bits())
        );
        assert_eq!(
            run32(0xeefd, 0x3a40, mode, 0xcf00_0001),
            (0x8000_0000, IOC, 0xcf00_0001)
        );
    }
    assert_eq!(run32(0xeefd, 0x3a40, RN, 0x4eff_ffff), (0x7fff_ff80, 0, 0x4eff_ffff));
    assert_eq!(
        run32(0xeefd, 0x3a40, RN, (-2_147_483_648.0f32).to_bits()),
        (0x8000_0000, 0, (-2_147_483_648.0f32).to_bits())
    );
    // NaN and infinities are IOC with the saturating result, in every mode.
    assert_eq!(run32(0xeefd, 0x3a40, RN, 0x7fc0_0000), (0, IOC, 0x7fc0_0000));
    assert_eq!(run32(0xeefd, 0x3a40, RP, 0x7f80_0001), (0, IOC, 0x7f80_0001));
    assert_eq!(
        run32(0xeefd, 0x3a40, RM, f32::INFINITY.to_bits()),
        (0x7fff_ffff, IOC, f32::INFINITY.to_bits())
    );
    assert_eq!(
        run32(0xeefd, 0x3a40, RZ, (-f32::INFINITY).to_bits()),
        (0x8000_0000, IOC, (-f32::INFINITY).to_bits())
    );
    // A subnormal rounds like any tiny value with FZ=0 (RP rounds 2^-149
    // up to 1, RM rounds -2^-149 down to -1); with FZ=1 it flushes to a
    // signed zero first, so every mode gives 0 with IDC and no IXC.
    assert_eq!(run32(0xeefd, 0x3a40, RN, 1), (0, IXC, 1));
    assert_eq!(run32(0xeefd, 0x3a40, RP, 1), (1, IXC, 1));
    assert_eq!(run32(0xeefd, 0x3a40, RM, 1), (0, IXC, 1));
    assert_eq!(run32(0xeefd, 0x3a40, RZ, 1), (0, IXC, 1));
    assert_eq!(run32(0xeefd, 0x3a40, RP, 0x007f_ffff), (1, IXC, 0x007f_ffff));
    assert_eq!(run32(0xeefd, 0x3a40, RM, 0x8000_0001), (0xffff_ffff, IXC, 0x8000_0001));
    assert_eq!(run32(0xeefd, 0x3a40, RP, 0x8000_0001), (0, IXC, 0x8000_0001));
    for mode in MODES {
        assert_eq!(run32(0xeefd, 0x3a40, FZ | mode, 1), (0, IDC, 1));
        assert_eq!(
            run32(0xeefd, 0x3a40, FZ | mode, 0x007f_ffff),
            (0, IDC, 0x007f_ffff)
        );
        assert_eq!(
            run32(0xeefd, 0x3a40, FZ | mode, 0x8000_0001),
            (0, IDC, 0x8000_0001)
        );
    }
    // vcvtr.u32.f32 s7, s0 (0xeefc, 0x3a40): a negative value that rounds
    // to -1 is IOC, one that rounds to -0 is IXC.
    for (a, want) in [
        (0x3f00_0000u32, [(0u32, IXC), (1, IXC), (0, IXC), (0, IXC)]), // 0.5
        (0x3fc0_0000, [(2, IXC), (2, IXC), (1, IXC), (1, IXC)]), // 1.5
        (0xbf00_0000, [(0, IXC), (0, IXC), (0, IOC), (0, IXC)]), // -0.5
        (0xbf66_6666, [(0, IOC), (0, IXC), (0, IOC), (0, IXC)]), // -0.9
    ] {
        for (i, mode) in MODES.iter().enumerate() {
            assert_eq!(run32(0xeefc, 0x3a40, *mode, a), (want[i].0, want[i].1, a));
        }
    }
    assert_eq!(run32(0xeefc, 0x3a40, RN, (-1.0f32).to_bits()), (0, IOC, (-1.0f32).to_bits()));
    assert_eq!(run32(0xeefc, 0x3a40, RN, 0x4f7f_ffff), (0xffff_ff00, 0, 0x4f7f_ffff));
    for mode in MODES {
        assert_eq!(
            run32(0xeefc, 0x3a40, mode, 4_294_967_296.0f32.to_bits()),
            (0xffff_ffff, IOC, 4_294_967_296.0f32.to_bits())
        );
    }
    assert_eq!(run32(0xeefc, 0x3a40, RN, 0x7fc0_0000), (0, IOC, 0x7fc0_0000));
    assert_eq!(
        run32(0xeefc, 0x3a40, RP, f32::INFINITY.to_bits()),
        (0xffff_ffff, IOC, f32::INFINITY.to_bits())
    );
    assert_eq!(
        run32(0xeefc, 0x3a40, RM, (-f32::INFINITY).to_bits()),
        (0, IOC, (-f32::INFINITY).to_bits())
    );
    assert_eq!(run32(0xeefc, 0x3a40, RN, 1), (0, IXC, 1));
    assert_eq!(run32(0xeefc, 0x3a40, RP, 1), (1, IXC, 1));
    assert_eq!(run32(0xeefc, 0x3a40, RP, 0x8000_0001), (0, IXC, 0x8000_0001));
    assert_eq!(run32(0xeefc, 0x3a40, RM, 0x8000_0001), (0, IOC, 0x8000_0001));
    for mode in MODES {
        assert_eq!(run32(0xeefc, 0x3a40, FZ | mode, 1), (0, IDC, 1));
        assert_eq!(run32(0xeefc, 0x3a40, FZ | mode, 0x8000_0001), (0, IDC, 0x8000_0001));
    }
    // vcvtr.s32.f64 s7, d0 (0xeefd, 0x3b40): the f64 ties, and the
    // overflow edge 2147483647.5, which RN/RP round out of range (IOC)
    // while RM/RZ keep in range (IXC).
    for (a, want) in [
        (0x3fe0_0000_0000_0000u64, [0u32, 1, 0, 0]), // 0.5
        (0x3ff8_0000_0000_0000, [2, 2, 1, 1]), // 1.5
        (0x4004_0000_0000_0000, [2, 3, 2, 2]), // 2.5
        (0xbfe0_0000_0000_0000, [0, 0, 0xffff_ffff, 0]), // -0.5
        (0xbff8_0000_0000_0000, [0xffff_fffe, 0xffff_ffff, 0xffff_fffe, 0xffff_ffff]), // -1.5
    ] {
        for (i, mode) in MODES.iter().enumerate() {
            assert_eq!(
                run64(0xeefd, 0x3b40, *mode, a),
                (want[i], IXC, a as u32, (a >> 32) as u32)
            );
        }
    }
    for (i, mode) in MODES.iter().enumerate() {
        let want = [
            (0x7fff_ffffu32, IOC),
            (0x7fff_ffff, IOC),
            (0x7fff_ffff, IXC),
            (0x7fff_ffff, IXC),
        ][i];
        assert_eq!(
            run64(0xeefd, 0x3b40, *mode, 0x41df_ffff_ffe0_0000),
            (want.0, want.1, 0xffe0_0000, 0x41df_ffff)
        );
    }
    for (i, mode) in MODES.iter().enumerate() {
        let want = [
            (0x8000_0000u32, IXC),
            (0x8000_0000, IXC),
            (0x8000_0000, IOC),
            (0x8000_0000, IXC),
        ][i];
        assert_eq!(
            run64(0xeefd, 0x3b40, *mode, 0xc1e0_0000_0010_0000),
            (want.0, want.1, 0x0010_0000, 0xc1e0_0000)
        );
    }
    for mode in MODES {
        assert_eq!(
            run64(0xeefd, 0x3b40, mode, 0xc1e0_0000_0020_0000),
            (0x8000_0000, IOC, 0x0020_0000, 0xc1e0_0000)
        );
        assert_eq!(
            run64(0xeefd, 0x3b40, mode, 2_147_483_648.0f64.to_bits()),
            (0x7fff_ffff, IOC, 0, 0x41e0_0000)
        );
    }
    assert_eq!(
        run64(0xeefd, 0x3b40, RN, 0x7ff8_0000_0000_0000),
        (0, IOC, 0, 0x7ff8_0000)
    );
    assert_eq!(
        run64(0xeefd, 0x3b40, RP, f64::INFINITY.to_bits()),
        (0x7fff_ffff, IOC, 0, 0x7ff0_0000)
    );
    assert_eq!(
        run64(0xeefd, 0x3b40, RM, (-f64::INFINITY).to_bits()),
        (0x8000_0000, IOC, 0, 0xfff0_0000)
    );
    assert_eq!(run64(0xeefd, 0x3b40, RN, 1), (0, IXC, 1, 0));
    assert_eq!(run64(0xeefd, 0x3b40, RP, 1), (1, IXC, 1, 0));
    assert_eq!(run64(0xeefd, 0x3b40, RM, 0x8000_0000_0000_0001), (0xffff_ffff, IXC, 1, 0x8000_0000));
    assert_eq!(run64(0xeefd, 0x3b40, RP, 0x8000_0000_0000_0001), (0, IXC, 1, 0x8000_0000));
    for mode in MODES {
        assert_eq!(run64(0xeefd, 0x3b40, FZ | mode, 1), (0, IDC, 1, 0));
        assert_eq!(
            run64(0xeefd, 0x3b40, FZ | mode, 0x8000_0000_0000_0001),
            (0, IDC, 1, 0x8000_0000)
        );
    }
    // vcvtr.u32.f64 s7, d0 (0xeefc, 0x3b40): the unsigned f64 edges.
    for (a, want) in [
        (0x3fe0_0000_0000_0000u64, [(0u32, IXC), (1, IXC), (0, IXC), (0, IXC)]), // 0.5
        (0x3ff8_0000_0000_0000, [(2, IXC), (2, IXC), (1, IXC), (1, IXC)]), // 1.5
        (0xbfe0_0000_0000_0000, [(0, IXC), (0, IXC), (0, IOC), (0, IXC)]), // -0.5
        (0xbfeccccc_cccccccd, [(0, IOC), (0, IXC), (0, IOC), (0, IXC)]), // -0.9
    ] {
        for (i, mode) in MODES.iter().enumerate() {
            assert_eq!(
                run64(0xeefc, 0x3b40, *mode, a),
                (want[i].0, want[i].1, a as u32, (a >> 32) as u32)
            );
        }
    }
    assert_eq!(
        run64(0xeefc, 0x3b40, RN, (-1.0f64).to_bits()),
        (0, IOC, 0, 0xbff0_0000)
    );
    for (i, mode) in MODES.iter().enumerate() {
        let want = [
            (0xffff_ffffu32, IOC),
            (0xffff_ffff, IOC),
            (0xffff_ffff, IXC),
            (0xffff_ffff, IXC),
        ][i];
        assert_eq!(
            run64(0xeefc, 0x3b40, *mode, 0x41ef_ffff_fff0_0000),
            (want.0, want.1, 0xfff0_0000, 0x41ef_ffff)
        );
    }
    assert_eq!(
        run64(0xeefc, 0x3b40, RN, 0x41ef_ffff_ffff_ffff),
        (0xffff_ffff, IOC, 0xffff_ffff, 0x41ef_ffff)
    );
    assert_eq!(
        run64(0xeefc, 0x3b40, RM, 0x41ef_ffff_ffff_ffff),
        (0xffff_ffff, IXC, 0xffff_ffff, 0x41ef_ffff)
    );
    assert_eq!(
        run64(0xeefc, 0x3b40, RN, 4_294_967_296.0f64.to_bits()),
        (0xffff_ffff, IOC, 0, 0x41f0_0000)
    );
    assert_eq!(
        run64(0xeefc, 0x3b40, RN, 0x7ff8_0000_0000_0000),
        (0, IOC, 0, 0x7ff8_0000)
    );
    assert_eq!(
        run64(0xeefc, 0x3b40, RP, f64::INFINITY.to_bits()),
        (0xffff_ffff, IOC, 0, 0x7ff0_0000)
    );
    assert_eq!(run64(0xeefc, 0x3b40, RP, 1), (1, IXC, 1, 0));
    assert_eq!(run64(0xeefc, 0x3b40, RM, 0x8000_0000_0000_0001), (0, IOC, 1, 0x8000_0000));
    for mode in MODES {
        assert_eq!(run64(0xeefc, 0x3b40, FZ | mode, 1), (0, IDC, 1, 0));
        assert_eq!(
            run64(0xeefc, 0x3b40, FZ | mode, 0x8000_0000_0000_0001),
            (0, IDC, 1, 0x8000_0000)
        );
    }
    // Plain `vcvt` ignores RMode: it still truncates, even with RP/RM set.
    assert_eq!(
        run32(0xeefd, 0x3ac0, RP, 1.5f32.to_bits()),
        (1, IXC, 1.5f32.to_bits())
    );
    assert_eq!(
        run32(0xeefd, 0x3ac0, RM, (-0.5f32).to_bits()),
        (0, IXC, (-0.5f32).to_bits())
    );
    assert_eq!(
        run64(0xeefd, 0x3bc0, RP, 0x41df_ffff_ffe0_0000),
        (0x7fff_ffff, IXC, 0xffe0_0000, 0x41df_ffff)
    );
    // Aliasing: the destination may be the source. vcvtr.s32.f32 s0, s0
    // is (0xeebd, 0x0a40) and s1, s0 is (0xeefd, 0x0a40); the rounded
    // result lands in the destination and the source keeps its bits when
    // it is not the destination.
    assert_eq!(run32a(0xeebd, 0x0a40, RP, 1.5f32.to_bits(), 0), (2, 0, IXC));
    assert_eq!(
        run32a(0xeefd, 0x0a40, RP, 1.5f32.to_bits(), 0),
        (1.5f32.to_bits(), 2, IXC)
    );
    assert_eq!(run32a(0xeebd, 0x0a40, FZ | RM, 1, 0), (0, 0, IDC));
    // vcvtr.s32.f64 s0, d0 is (0xeebd, 0x0b40) and s1, d0 is (0xeefd,
    // 0x0b40): the destination is one half of the source double, and the
    // other half keeps its bits.
    assert_eq!(run64a(0xeebd, 0x0b40, RM, 0, 0xbff8_0000), (0xffff_fffe, 0xbff8_0000, IXC));
    assert_eq!(run64a(0xeefd, 0x0b40, FZ | RN, 1, 0x8000_0000), (1, 0, IDC));
}

#[test]
#[ignore = "Dynarmic FPSCR/FTZ semantics diverge from the retired transpiler"]
fn fpscr_narrow_rmode() {
    // FPSCR.RMode (bits 23:22) for scalar vcvt.f32.f64, DDI0406C:
    // RN nearest ties-to-even, RP toward +inf, RM toward -inf, RZ
    // toward zero. Overflow is judged after rounding with
    // unbounded exponent: RN at the midpoint above the maximum,
    // ceil-magnitude just above the maximum to infinity,
    // truncate-magnitude at 2^128 to the maximum with OFC+IXC and
    // below it the maximum with IXC only. IXC is mode-independent;
    // UFC is tiny before rounding plus inexact in every mode,
    // including rounding up to the minimum normal; an exact
    // subnormal multiple raises neither. FZ flushes a subnormal
    // f64 input first (IDC only) and a result tiny before
    // rounding after it (UFC, never IXC), even when the directed
    // result is the minimum normal. DN canonicalizes NaN in
    // every mode, a signaling NaN raises IOC, widening is exact,
    // and NEON narrowing stays RN under the standard FPSCR
    // value. Expectations pre-computed with exact arithmetic
    // (stage2-fpscr-rmodenarrow-sim.py).
    const IOC: u32 = 1;
    const OFC: u32 = 1 << 2;
    const UFC: u32 = 1 << 3;
    const IXC: u32 = 1 << 4;
    const IDC: u32 = 1 << 7;
    const DN: u32 = 1 << 25;
    const FZ: u32 = 1 << 24;
    const RN: u32 = 0;
    const RP: u32 = 1 << 22;
    const RM: u32 = 2 << 22;
    const RZ: u32 = 3 << 22;
    const FLAGS: u32 = IOC | OFC | UFC | IXC | IDC;
    // vmsr fpscr, r1; vcvt.f32.f64 s7, d0 (0xeef7, 0x3bc0);
    // vmrs r0, fpscr. Returns (s7 bits, fpscr flags).
    let narrow = |seed: u32, a: u64| -> (u32, u32) {
        let code: Vec<u8> = [0xeee1u16, 0x1a10, 0xeef7, 0x3bc0, 0xeef1, 0x0a10, 0x4770]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let abi = HostAbi::default();
        let mut vm =
            Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
        vm.set_reg(1, seed);
        vm.set_s(0, f32::from_bits(a as u32));
        vm.set_s(1, f32::from_bits((a >> 32) as u32));
        vm.call(BASE).expect("run");
        (vm.get_s_bits(7), vm.get_reg(0) & FLAGS)
    };
    // Exact and RN controls first: exact values never step or
    // raise IXC in any mode, and the zero sign is preserved.
    for mode in [RN, RP, RM, RZ] {
        assert_eq!(narrow(mode, 0x3ff8_0000_0000_0000), (0x3fc0_0000, 0)); // 1.5
        assert_eq!(narrow(mode, 0xbff8_0000_0000_0000), (0xbfc0_0000, 0));
        assert_eq!(narrow(mode, 0), (0, 0));
        assert_eq!(narrow(mode, 0x8000_0000_0000_0000), (0x8000_0000, 0));
        assert_eq!(narrow(mode, 0x47ef_ffff_e000_0000), (0x7f7f_ffff, 0)); // max
        assert_eq!(narrow(mode, 0x36a0_0000_0000_0000), (1, 0)); // 2^-149 exact
        assert_eq!(narrow(mode, 0x380f_ffff_c000_0000), (0x007f_ffff, 0));
    }
    assert_eq!(narrow(RN, 0x3ff0_0000_1000_0000), (0x3f80_0000, IXC)); // tie
    // Directed direction, both signs: ties and near-ties.
    assert_eq!(narrow(RP, 0x3ff0_0000_1000_0000), (0x3f80_0001, IXC));
    assert_eq!(narrow(RM, 0x3ff0_0000_1000_0000), (0x3f80_0000, IXC));
    assert_eq!(narrow(RZ, 0x3ff0_0000_1000_0000), (0x3f80_0000, IXC));
    assert_eq!(narrow(RP, 0xbff0_0000_1000_0000), (0xbf80_0000, IXC));
    assert_eq!(narrow(RM, 0xbff0_0000_1000_0000), (0xbf80_0001, IXC));
    assert_eq!(narrow(RZ, 0xbff0_0000_1000_0000), (0xbf80_0000, IXC));
    assert_eq!(narrow(RP, 0x3ff0_0000_0800_0000), (0x3f80_0001, IXC)); // 1+2^-25
    assert_eq!(narrow(RM, 0xbff0_0000_0800_0000), (0xbf80_0001, IXC));
    assert_eq!(narrow(RN, 0x3ff0_0000_3000_0000), (0x3f80_0002, IXC)); // tie, odd
    assert_eq!(narrow(RP, 0x3ff0_0000_3000_0000), (0x3f80_0002, IXC));
    assert_eq!(narrow(RM, 0x3ff0_0000_3000_0000), (0x3f80_0001, IXC));
    assert_eq!(narrow(RZ, 0xbff0_0000_3000_0000), (0xbf80_0001, IXC));
    assert_eq!(narrow(RN, 0x3fef_ffff_f000_0000), (0x3f80_0000, IXC)); // 1-2^-25
    assert_eq!(narrow(RM, 0x3fef_ffff_f000_0000), (0x3f7f_ffff, IXC));
    assert_eq!(narrow(RP, 0xbfef_ffff_f000_0000), (0xbf7f_ffff, IXC));
    // Overflow bands per mode and sign.
    assert_eq!(narrow(RN, 0x47ef_ffff_e000_0002), (0x7f7f_ffff, IXC)); // past max
    assert_eq!(narrow(RP, 0x47ef_ffff_e000_0002), (0x7f80_0000, OFC | IXC));
    assert_eq!(narrow(RM, 0x47ef_ffff_e000_0002), (0x7f7f_ffff, IXC));
    assert_eq!(narrow(RZ, 0x47ef_ffff_e000_0002), (0x7f7f_ffff, IXC));
    assert_eq!(narrow(RP, 0xc7ef_ffff_e000_0002), (0xff7f_ffff, IXC));
    assert_eq!(narrow(RM, 0xc7ef_ffff_e000_0002), (0xff80_0000, OFC | IXC));
    assert_eq!(narrow(RZ, 0xc7ef_ffff_e200_0000), (0xff7f_ffff, IXC));
    assert_eq!(narrow(RN, 0x47ef_ffff_efff_fffe), (0x7f7f_ffff, IXC)); // below midpoint
    assert_eq!(narrow(RP, 0x47ef_ffff_efff_fffe), (0x7f80_0000, OFC | IXC));
    assert_eq!(narrow(RN, 0x47ef_ffff_f000_0000), (0x7f80_0000, OFC | IXC)); // midpoint
    assert_eq!(narrow(RP, 0x47ef_ffff_f000_0000), (0x7f80_0000, OFC | IXC));
    assert_eq!(narrow(RM, 0x47ef_ffff_f000_0000), (0x7f7f_ffff, IXC));
    assert_eq!(narrow(RZ, 0x47ef_ffff_f000_0000), (0x7f7f_ffff, IXC));
    assert_eq!(narrow(RP, 0xc7ef_ffff_f000_0000), (0xff7f_ffff, IXC));
    assert_eq!(narrow(RM, 0xc7ef_ffff_f000_0000), (0xff80_0000, OFC | IXC));
    assert_eq!(narrow(RZ, 0x47ef_ffff_ffff_fffe), (0x7f7f_ffff, IXC)); // below 2^128
    assert_eq!(narrow(RN, 0x47ef_ffff_ffff_fffe), (0x7f80_0000, OFC | IXC));
    assert_eq!(narrow(RZ, 0x47f0_0000_0000_0000), (0x7f7f_ffff, OFC | IXC)); // 2^128
    assert_eq!(narrow(RM, 0x47f0_0000_0000_0000), (0x7f7f_ffff, OFC | IXC));
    assert_eq!(narrow(RP, 0xc7f0_0000_0000_0000), (0xff7f_ffff, OFC | IXC));
    assert_eq!(narrow(RP, 0x47f0_0000_0000_0000), (0x7f80_0000, OFC | IXC));
    assert_eq!(narrow(RZ, 0x4c70_0000_0000_0000), (0x7f7f_ffff, OFC | IXC)); // 2^200
    assert_eq!(narrow(RM, 0xcc70_0000_0000_0000), (0xff80_0000, OFC | IXC));
    // Tiny inputs: UFC+IXC in every mode, directed result may be
    // a signed zero, a subnormal, or the minimum normal.
    assert_eq!(narrow(RN, 0x3690_0000_0000_0000), (0, UFC | IXC)); // 2^-150 tie
    assert_eq!(narrow(RP, 0x3690_0000_0000_0000), (1, UFC | IXC));
    assert_eq!(narrow(RM, 0x3690_0000_0000_0000), (0, UFC | IXC));
    assert_eq!(narrow(RZ, 0xb690_0000_0000_0000), (0x8000_0000, UFC | IXC));
    assert_eq!(narrow(RM, 0xb690_0000_0000_0000), (0x8000_0001, UFC | IXC));
    assert_eq!(narrow(RP, 0xb690_0000_0000_0000), (0x8000_0000, UFC | IXC));
    assert_eq!(narrow(RN, 0x3698_0000_0000_0000), (1, UFC | IXC)); // 3*2^-151
    assert_eq!(narrow(RZ, 0x3698_0000_0000_0000), (0, UFC | IXC));
    assert_eq!(narrow(RP, 0x36a8_0000_0000_0000), (2, UFC | IXC)); // 3*2^-150 tie
    assert_eq!(narrow(RM, 0x36a8_0000_0000_0000), (1, UFC | IXC));
    assert_eq!(narrow(RN, 0x380f_ffff_e000_0000), (0x0080_0000, UFC | IXC)); // midpoint
    assert_eq!(narrow(RP, 0x380f_ffff_e000_0000), (0x0080_0000, UFC | IXC));
    assert_eq!(narrow(RM, 0x380f_ffff_e000_0000), (0x007f_ffff, UFC | IXC));
    assert_eq!(narrow(RZ, 0xb80f_ffff_e000_0000), (0x807f_ffff, UFC | IXC));
    assert_eq!(narrow(RM, 0xb80f_ffff_e000_0000), (0x8080_0000, UFC | IXC));
    assert_eq!(narrow(RP, 0x380f_ffff_fff8_0000), (0x0080_0000, UFC | IXC));
    assert_eq!(narrow(RZ, 0x380f_ffff_fff8_0000), (0x007f_ffff, UFC | IXC));
    assert_eq!(narrow(RP, 1), (1, UFC | IXC)); // f64 subnormal input
    assert_eq!(narrow(RZ, 1), (0, UFC | IXC));
    assert_eq!(narrow(RM, 0x8000_0000_0000_0001), (0x8000_0001, UFC | IXC));
    // Infinity and NaN ignore RMode; DN canonicalizes, sNaN IOC.
    for mode in [RN, RP, RM, RZ] {
        assert_eq!(narrow(mode, 0x7ff0_0000_0000_0000), (0x7f80_0000, 0));
        assert_eq!(narrow(mode, 0xfff0_0000_0000_0000), (0xff80_0000, 0));
        assert_eq!(narrow(DN | mode, 0xfff8_0000_0000_0001), (0x7fc0_0000, 0));
        assert_eq!(narrow(DN | mode, 0x7ff0_0000_0000_0001), (0x7fc0_0000, IOC));
        assert_eq!(narrow(mode, 0x7ff0_0000_0000_0001).1, IOC);
    }
    // FZ: subnormal f64 input flushes first (IDC only, exact
    // zero out); a tiny result flushes after (UFC, no IXC) even
    // when directed rounding reaches the minimum normal or the
    // minimum subnormal, and exact-tiny flushes too.
    for mode in [RN, RP, RM, RZ] {
        assert_eq!(narrow(FZ | mode, 1), (0, IDC));
        assert_eq!(narrow(FZ | mode, 0x8000_0000_0000_0001), (0x8000_0000, IDC));
        assert_eq!(narrow(FZ | mode, 0x3800_0000_0000_0000), (0, UFC)); // 2^-127 exact
        assert_eq!(narrow(FZ | mode, 0x380f_ffff_e000_0000), (0, UFC)); // midpoint
        assert_eq!(narrow(FZ | mode, 0x380f_ffff_fff8_0000), (0, UFC));
    }
    assert_eq!(narrow(FZ | RP, 0x3690_0000_0000_0000), (0, UFC));
    assert_eq!(narrow(FZ | RM, 0xb690_0000_0000_0000), (0x8000_0000, UFC));
    assert_eq!(narrow(FZ | RP, 0x47ef_ffff_e000_0002), (0x7f80_0000, OFC | IXC));
    assert_eq!(narrow(FZ | RZ, 0x47f0_0000_0000_0000), (0x7f7f_ffff, OFC | IXC));
    // Aliasing: vcvt.f32.f64 s0, d0 is (0xeeb7, 0x0bc0) and
    // s1, d0 is (0xeef7, 0x0bc0); the other half keeps its bits.
    let alias = |hw1: u16, hw2: u16, seed: u32, a: u64| -> (u32, u32, u32) {
        let code: Vec<u8> = [0xeee1u16, 0x1a10, hw1, hw2, 0xeef1, 0x0a10, 0x4770]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let abi = HostAbi::default();
        let mut vm =
            Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
        vm.set_reg(1, seed);
        vm.set_s(0, f32::from_bits(a as u32));
        vm.set_s(1, f32::from_bits((a >> 32) as u32));
        vm.call(BASE).expect("run");
        (vm.get_s_bits(0), vm.get_s_bits(1), vm.get_reg(0) & FLAGS)
    };
    assert_eq!(
        alias(0xeeb7, 0x0bc0, RP, 0x3ff0_0000_1000_0000),
        (0x3f80_0001, 0x3ff0_0000, IXC)
    );
    assert_eq!(
        alias(0xeef7, 0x0bc0, RM, 0xbff0_0000_1000_0000),
        (0x1000_0000, 0xbf80_0001, IXC)
    );
    assert_eq!(
        alias(0xeeb7, 0x0bc0, FZ | RP, 0x380f_ffff_e000_0000),
        (0, 0x380f_ffff, UFC)
    );
    // Widening vcvt.f64.f32 d2, s0 (0xeeb7, 0x2ac0) is exact:
    // RMode changes neither value nor flags.
    let widen = |seed: u32, a: u32| -> (u32, u32, u32) {
        let code: Vec<u8> = [0xeee1u16, 0x1a10, 0xeeb7, 0x2ac0, 0xeef1, 0x0a10, 0x4770]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let abi = HostAbi::default();
        let mut vm =
            Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
        vm.set_reg(1, seed);
        vm.set_s(0, f32::from_bits(a));
        vm.call(BASE).expect("run");
        (vm.get_s_bits(4), vm.get_s_bits(5), vm.get_reg(0) & FLAGS)
    };
    assert_eq!(widen(RP, 0x3f80_0001), (0x2000_0000, 0x3ff0_0000, 0));
    assert_eq!(widen(RZ, 1), (0, 0x36a0_0000, 0));
    assert_eq!(widen(RM, 0x7f7f_ffff), (0xe000_0000, 0x47ef_ffff, 0));
    // NEON vcvt.f16.f32 d2, q0 (0xffb6, 0x2600) stays RN under a
    // seeded RMode, lanes bit-identical to the RN result.
    let neon = |seed: u32, lanes: [u32; 4]| -> ([u16; 4], u32) {
        let code: Vec<u8> = [0xeee1u16, 0x1a10, 0xffb6, 0x2600, 0xeef1, 0x0a10, 0x4770]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let abi = HostAbi::default();
        let mut vm =
            Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
        vm.set_reg(1, seed);
        for (n, w) in lanes.iter().enumerate() {
            vm.set_s(n as u8, f32::from_bits(*w));
        }
        vm.set_s(4, f32::from_bits(0xdead_beef));
        vm.set_s(5, f32::from_bits(0xdead_beef));
        vm.call(BASE).expect("run");
        let (lo, hi) = (vm.get_s_bits(4), vm.get_s_bits(5));
        (
            [lo as u16, (lo >> 16) as u16, hi as u16, (hi >> 16) as u16],
            vm.get_reg(0) & FLAGS,
        )
    };
    assert_eq!(
        neon(RP, [0x3f80_1000, 0x477f_e001, 0x3300_0000, 0xbf80_1000]),
        ([0x3c00, 0x7bff, 0x0000, 0xbc00], IXC | UFC)
    );
    assert_eq!(
        neon(RM, [0x3f80_1000, 0x477f_e001, 0x3300_0000, 0xbf80_1000]),
        ([0x3c00, 0x7bff, 0x0000, 0xbc00], IXC | UFC)
    );
}

#[test]
fn fpscr_intconv_rmode() {
    // FPSCR.RMode (bits 23:22) for scalar vcvt.f32.s32/u32,
    // DDI0406C: RN nearest ties-to-even, RP toward +inf, RM
    // toward -inf, RZ toward zero. IXC iff inexact, in every
    // mode; no OFC or UFC (a nonzero result magnitude is in
    // [1, 2^32]); FZ and DN change nothing (no denormal or NaN
    // is possible); zero is positive. vcvt.f64.s32/u32 is exact
    // in every mode and raises nothing. NEON integer-to-float,
    // plain and fixed-point, stays RN under the standard FPSCR
    // value. Expectations pre-computed with exact arithmetic
    // (stage2-fpscr-rmodeintconv-sim.py).
    const IOC: u32 = 1;
    const OFC: u32 = 1 << 2;
    const UFC: u32 = 1 << 3;
    const IXC: u32 = 1 << 4;
    const IDC: u32 = 1 << 7;
    const DN: u32 = 1 << 25;
    const FZ: u32 = 1 << 24;
    const RN: u32 = 0;
    const RP: u32 = 1 << 22;
    const RM: u32 = 2 << 22;
    const RZ: u32 = 3 << 22;
    const FLAGS: u32 = IOC | OFC | UFC | IXC | IDC;
    // vmsr fpscr, r1; vcvt.f32.s32 s7, s0 (0xeef8, 0x3ac0) or
    // vcvt.f32.u32 s7, s0 (0xeef8, 0x3a40); vmrs r0, fpscr.
    // Returns (s7 bits, fpscr flags, s0 bits).
    let conv32 = |hw2: u16, seed: u32, a: u32| -> (u32, u32, u32) {
        let code: Vec<u8> = [0xeee1u16, 0x1a10, 0xeef8, hw2, 0xeef1, 0x0a10, 0x4770]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let abi = HostAbi::default();
        let mut vm =
            Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
        vm.set_reg(1, seed);
        vm.set_s(0, f32::from_bits(a));
        vm.call(BASE).expect("run");
        (vm.get_s_bits(7), vm.get_reg(0) & FLAGS, vm.get_s_bits(0))
    };
    let s32c = |seed: u32, a: i32| conv32(0x3ac0, seed, a as u32);
    let u32c = |seed: u32, a: u32| conv32(0x3a40, seed, a);
    // Exact and RN controls first: exact integers never step or
    // raise IXC in any mode, and zero is positive.
    for mode in [RN, RP, RM, RZ] {
        assert_eq!(s32c(mode, 0), (0, 0, 0));
        assert_eq!(s32c(mode, 1), (0x3f80_0000, 0, 1));
        assert_eq!(s32c(mode, -1), (0xbf80_0000, 0, u32::MAX));
        assert_eq!(s32c(mode, 16_777_216), (0x4b80_0000, 0, 16_777_216));
        assert_eq!(s32c(mode, 16_777_218), (0x4b80_0001, 0, 16_777_218));
        assert_eq!(s32c(mode, i32::MIN), (0xcf00_0000, 0, 0x8000_0000));
        assert_eq!(u32c(mode, 0), (0, 0, 0));
        assert_eq!(u32c(mode, 1 << 31), (0x4f00_0000, 0, 1 << 31));
    }
    assert_eq!(s32c(RN, 16_777_217), (0x4b80_0000, IXC, 16_777_217)); // tie
    // Directed direction, both signs: ties and near-ties. A
    // negative input truncates in magnitude under RP and ceils
    // under RM, the mirror of a positive one.
    assert_eq!(s32c(RP, 16_777_217).0, 0x4b80_0001);
    assert_eq!(s32c(RM, 16_777_217).0, 0x4b80_0000);
    assert_eq!(s32c(RZ, 16_777_217).0, 0x4b80_0000);
    assert_eq!(s32c(RP, -16_777_217).0, 0xcb80_0000);
    assert_eq!(s32c(RM, -16_777_217).0, 0xcb80_0001);
    assert_eq!(s32c(RZ, -16_777_217).0, 0xcb80_0000);
    assert_eq!(s32c(RN, 16_777_219).0, 0x4b80_0002); // tie, odd
    assert_eq!(s32c(RP, 16_777_219).0, 0x4b80_0002);
    assert_eq!(s32c(RM, 16_777_219).0, 0x4b80_0001);
    assert_eq!(s32c(RZ, -16_777_219).0, 0xcb80_0001);
    assert_eq!(s32c(RP, -16_777_219).0, 0xcb80_0001);
    assert_eq!(s32c(RM, -16_777_219).0, 0xcb80_0002);
    // Below half an ulp RN rounds down; above half it rounds up.
    assert_eq!(s32c(RN, 100_663_298).0, 0x4cc0_0000);
    assert_eq!(s32c(RP, 100_663_298).0, 0x4cc0_0001);
    assert_eq!(s32c(RM, -100_663_298).0, 0xccc0_0001);
    assert_eq!(s32c(RN, 1_073_741_889).0, 0x4e80_0001);
    assert_eq!(s32c(RZ, 1_073_741_889).0, 0x4e80_0000);
    assert_eq!(s32c(RP, -1_073_741_889).0, 0xce80_0000);
    // Range edges: s32 max and u32 max round up to a power of
    // two under RN/RP and step down under RM/RZ, IXC only, no
    // OFC; s32 min is exact (above).
    for mode in [RN, RP] {
        assert_eq!(s32c(mode, i32::MAX).0, 0x4f00_0000);
        assert_eq!(u32c(mode, u32::MAX).0, 0x4f80_0000);
    }
    for mode in [RM, RZ] {
        assert_eq!(s32c(mode, i32::MAX), (0x4eff_ffff, IXC, i32::MAX as u32));
        assert_eq!(u32c(mode, u32::MAX), (0x4f7f_ffff, IXC, u32::MAX));
        assert_eq!(u32c(mode, u32::MAX - 1).0, 0x4f7f_ffff);
    }
    assert_eq!(s32c(RP, i32::MIN + 1).0, 0xceff_ffff);
    assert_eq!(s32c(RM, i32::MIN + 1).0, 0xcf00_0000);
    assert_eq!(s32c(RZ, i32::MIN + 1).0, 0xceff_ffff);
    // IXC is mode-independent and nothing else fires, under FZ
    // and DN as well; the directed value still steps.
    for mode in [RN, RP, RM, RZ] {
        assert_eq!(s32c(FZ | DN | mode, 16_777_217).1, IXC);
        assert_eq!(u32c(FZ | DN | mode, u32::MAX).1, IXC);
        assert_eq!(s32c(FZ | DN | mode, 1).1, 0);
    }
    assert_eq!(s32c(FZ | DN | RP, 16_777_217).0, 0x4b80_0001);
    assert_eq!(s32c(FZ | DN | RM, -16_777_217).0, 0xcb80_0001);
    // vcvt.f64.s32 d2, s0 (0xeeb8, 0x2bc0) and vcvt.f64.u32
    // (0xeeb8, 0x2b40) are exact in every mode: no step, no IXC,
    // even for values inexact in f32 and at the range edges.
    let conv64 = |hw2: u16, seed: u32, a: u32| -> (u32, u32, u32) {
        let code: Vec<u8> = [0xeee1u16, 0x1a10, 0xeeb8, hw2, 0xeef1, 0x0a10, 0x4770]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let abi = HostAbi::default();
        let mut vm =
            Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
        vm.set_reg(1, seed);
        vm.set_s(0, f32::from_bits(a));
        vm.call(BASE).expect("run");
        (vm.get_s_bits(4), vm.get_s_bits(5), vm.get_reg(0) & FLAGS)
    };
    for mode in [RN, RP, RM, RZ] {
        assert_eq!(
            conv64(0x2bc0, mode, 16_777_217),
            (0x1000_0000, 0x4170_0000, 0)
        );
        assert_eq!(conv64(0x2bc0, mode, i32::MIN as u32), (0, 0xc1e0_0000, 0));
        assert_eq!(conv64(0x2bc0, mode, i32::MAX as u32), (0xffc0_0000, 0x41df_ffff, 0));
        assert_eq!(conv64(0x2b40, mode, u32::MAX), (0xffe0_0000, 0x41ef_ffff, 0));
        assert_eq!(conv64(0x2b40, FZ | DN | mode, 0), (0, 0, 0));
    }
    // Aliasing: vcvt.f32.s32 s0, s0 is (0xeeb8, 0x0ac0) and
    // vcvt.f32.u32 s1, s1 is (0xeef8, 0x0a60); the operand is
    // read before the destination is written.
    let alias = |hw1: u16, hw2: u16, seed: u32, a: u32, which: u8| -> (u32, u32) {
        let code: Vec<u8> = [0xeee1u16, 0x1a10, hw1, hw2, 0xeef1, 0x0a10, 0x4770]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let abi = HostAbi::default();
        let mut vm =
            Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
        vm.set_reg(1, seed);
        vm.set_s(which, f32::from_bits(a));
        vm.call(BASE).expect("run");
        (vm.get_s_bits(which), vm.get_reg(0) & FLAGS)
    };
    assert_eq!(alias(0xeeb8, 0x0ac0, RP, 16_777_217, 0), (0x4b80_0001, IXC));
    assert_eq!(alias(0xeef8, 0x0a60, RZ, u32::MAX, 1), (0x4f7f_ffff, IXC));
    // NEON vcvt.f32.s32 q1, q0 (0xffbb, 0x2640), vcvt.f32.u32
    // (0xffbb, 0x26c0) and fixed-point vcvt.f32.s32 q1, q0, #8
    // (0xefb8, 0x2e50) stay RN under a seeded RMode, lanes
    // bit-identical to the RN result, raising IXC for the inexact lanes.
    let neon = |hw1: u16, hw2: u16, seed: u32, lanes: [u32; 4]| -> ([u32; 4], u32) {
        let code: Vec<u8> = [0xeee1u16, 0x1a10, hw1, hw2, 0xeef1, 0x0a10, 0x4770]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let abi = HostAbi::default();
        let mut vm =
            Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
        vm.set_reg(1, seed);
        for (n, w) in lanes.iter().enumerate() {
            vm.set_s(n as u8, f32::from_bits(*w));
        }
        vm.call(BASE).expect("run");
        (
            [
                vm.get_s_bits(4),
                vm.get_s_bits(5),
                vm.get_s_bits(6),
                vm.get_s_bits(7),
            ],
            vm.get_reg(0) & FLAGS,
        )
    };
    let lanes = [16_777_217, (-16_777_217i32) as u32, 16_777_219, 0];
    let rn_lanes = [0x4b80_0000, 0xcb80_0000, 0x4b80_0002, 0];
    assert_eq!(neon(0xffbb, 0x2640, RP, lanes), (rn_lanes, IXC));
    assert_eq!(neon(0xffbb, 0x2640, RM, lanes), (rn_lanes, IXC));
    assert_eq!(
        neon(0xffbb, 0x26c0, RZ, [u32::MAX, 16_777_217, 1, 0]),
        ([0x4f80_0000, 0x4b80_0000, 0x3f80_0000, 0], IXC)
    );
    // Fixed-point #8: 16777217/256 is a tie at 65536, RN even.
    assert_eq!(
        neon(
            0xefb8,
            0x2e50,
            RP,
            [16_777_217, 256, 0, (-16_777_217i32) as u32]
        ),
        ([0x4780_0000, 0x3f80_0000, 0, 0xc780_0000], IXC)
    );
}

#[test]
#[ignore = "Dynarmic FPSCR/FTZ semantics diverge from the retired transpiler"]
fn neon_vcvt_int_flags() {
    const IOC: u32 = 1;
    const IXC: u32 = 1 << 4;
    const IDC: u32 = 1 << 7;
    let f = |x: f32| x.to_bits();
    let inf = f32::INFINITY.to_bits();
    let qnan = 0x7fc0_0000;
    let snan = 0x7f80_0001;
    // vcvt.s32.f32 d2, d1 (0xffbb, 0x2701): a discarded fraction is
    // inexact; an exact lane raises nothing.
    assert_eq!(
        neon_fpscr64(0xffbb, 0x2701, 0, pack32([f(1.5), f(-1.5)])),
        (pack32([1, (-1i32) as u32]), IXC)
    );
    assert_eq!(
        neon_fpscr64(0xffbb, 0x2701, 0, pack32([f(2.0), f(-2.0)])),
        (pack32([2, (-2i32) as u32]), 0)
    );
    assert_eq!(
        neon_fpscr64(0xffbb, 0x2701, 0, pack32([f(-0.5), f(0.5)])),
        (pack32([0, 0]), IXC)
    );
    // Any NaN or infinity is invalid, never inexact; the result
    // saturates (NaN to zero).
    assert_eq!(
        neon_fpscr64(0xffbb, 0x2701, 0, pack32([qnan, inf])),
        (pack32([0, i32::MAX as u32]), IOC)
    );
    assert_eq!(
        neon_fpscr64(0xffbb, 0x2701, 0, pack32([snan, inf | 0x8000_0000])),
        (pack32([0, i32::MIN as u32]), IOC)
    );
    // 2^31 overflows the signed range; -2^31 is exact. The largest
    // f32 below 2^31 converts exactly; the next below -2^31 is
    // invalid and saturates.
    assert_eq!(
        neon_fpscr64(0xffbb, 0x2701, 0, pack32([f(2_147_483_648.0), f(-2_147_483_648.0)])),
        (pack32([i32::MAX as u32, i32::MIN as u32]), IOC)
    );
    assert_eq!(
        neon_fpscr64(0xffbb, 0x2701, 0, pack32([0x4eff_ffff, 0xcf00_0001])),
        (pack32([2_147_483_520, i32::MIN as u32]), IOC)
    );
    // A flushed subnormal lane adds IDC beside the other lane's IXC.
    assert_eq!(
        neon_fpscr64(0xffbb, 0x2701, 0, pack32([1, f(1.5)])),
        (pack32([0, 1]), IDC | IXC)
    );
    // vcvt.u32.f32 d2, d1 (0xffbb, 0x2781): -1 is invalid, -0.5
    // truncates into range and is only inexact.
    assert_eq!(
        neon_fpscr64(0xffbb, 0x2781, 0, pack32([f(-1.0), f(2.0)])),
        (pack32([0, 2]), IOC)
    );
    assert_eq!(
        neon_fpscr64(0xffbb, 0x2781, 0, pack32([f(-0.5), f(2.0)])),
        (pack32([0, 2]), IXC)
    );
    assert_eq!(
        neon_fpscr64(0xffbb, 0x2781, 0, pack32([f(4_294_967_296.0), 0x4f7f_ffff])),
        (pack32([u32::MAX, 4_294_967_040]), IOC)
    );
    assert_eq!(
        neon_fpscr64(0xffbb, 0x2781, 0, pack32([qnan, inf | 0x8000_0000])),
        (pack32([0, 0]), IOC)
    );
    // Quadword lanes accumulate across both halves.
    assert_eq!(
        neon_fpscr_q(
            0xffbb,
            0x2740,
            pack32([f(1.5), f(2.0)]),
            pack32([qnan, 1])
        ),
        (pack32([1, 2]), pack32([0, 0]), IOC | IXC | IDC)
    );
    // Fixed-point vcvt.s32.f32 q1, q0, #8 (0xefb8, 0x2f50): the
    // scaled value 1.5 truncates inexactly, 1.0 exactly.
    assert_eq!(
        neon_fpscr_q(
            0xefb8,
            0x2f50,
            pack32([f(1.5 / 256.0), f(1.0 / 256.0)]),
            pack32([f(-1.5 / 256.0), 0])
        ),
        (pack32([1, 1]), pack32([(-1i32) as u32, 0]), IXC)
    );
    // Scaled 2^31 is invalid; scaled -2^31 is exact.
    assert_eq!(
        neon_fpscr_q(
            0xefb8,
            0x2f50,
            pack32([f(8_388_608.0), f(-8_388_608.0)]),
            pack32([f(1.0 / 256.0), 0])
        ),
        (
            pack32([i32::MAX as u32, i32::MIN as u32]),
            pack32([1, 0]),
            IOC
        )
    );
    // Fixed-point #32: 0.5 scales to 2^31 (invalid), -0.5 to the
    // exact minimum, 2^-33 to a discarded half.
    assert_eq!(
        neon_fpscr_q(
            0xefa0,
            0x2f50,
            pack32([f(0.5), f(-0.5)]),
            pack32([0x2e80_0000, 0])
        ),
        (
            pack32([i32::MAX as u32, i32::MIN as u32]),
            pack32([0, 0]),
            IOC | IXC
        )
    );
    // A scale that overflows f32 still saturates with IOC only.
    assert_eq!(
        neon_fpscr_q(
            0xefa0,
            0x2f50,
            pack32([f(1.0e30), f(-1.0e30)]),
            pack32([0, 0])
        ),
        (
            pack32([i32::MAX as u32, i32::MIN as u32]),
            pack32([0, 0]),
            IOC
        )
    );
    // Fixed-point vcvt.u32.f32 q1, q0, #8 (0xffb8, 0x2f50): scaled
    // -1 is invalid; scaled -0.5 is only inexact.
    assert_eq!(
        neon_fpscr_q(
            0xffb8,
            0x2f50,
            pack32([f(-1.0 / 256.0), f(2.0 / 256.0)]),
            pack32([0, 0])
        ),
        (pack32([0, 2]), pack32([0, 0]), IOC)
    );
    assert_eq!(
        neon_fpscr_q(
            0xffb8,
            0x2f50,
            pack32([f(-0.5 / 256.0), f(2.0 / 256.0)]),
            pack32([0, 0])
        ),
        (pack32([0, 2]), pack32([0, 0]), IXC)
    );
    // vcvt.f32.s32 d2, d1 (0xffbb, 0x2601): an integer that does not
    // fit the f32 significand is inexact, the power of two is exact.
    assert_eq!(
        neon_fpscr64(0xffbb, 0x2601, 0, pack32([16_777_217, 16_777_216])),
        (pack32([0x4b80_0000, 0x4b80_0000]), IXC)
    );
    assert_eq!(
        neon_fpscr64(
            0xffbb,
            0x2601,
            0,
            pack32([i32::MAX as u32, i32::MIN as u32])
        ),
        (pack32([0x4f00_0000, 0xcf00_0000]), IXC)
    );
    // vcvt.f32.u32 d2, d1 (0xffbb, 0x2681).
    assert_eq!(
        neon_fpscr64(0xffbb, 0x2681, 0, pack32([u32::MAX, 16_777_217])),
        (pack32([0x4f80_0000, 0x4b80_0000]), IXC)
    );
    assert_eq!(
        neon_fpscr64(0xffbb, 0x2681, 0, pack32([1, 0])),
        (pack32([f(1.0), 0]), 0)
    );
    // An inexact lane in either quadword half raises IXC.
    assert_eq!(
        neon_fpscr_q(
            0xffbb,
            0x2640,
            pack32([1, 2]),
            pack32([3, 16_777_217])
        ),
        (pack32([f(1.0), f(2.0)]), pack32([f(3.0), 0x4b80_0000]), IXC)
    );
    assert_eq!(
        neon_fpscr_q(
            0xffbb,
            0x2640,
            pack32([1, 16_777_217]),
            pack32([3, 4])
        ),
        (pack32([f(1.0), 0x4b80_0000]), pack32([f(3.0), f(4.0)]), IXC)
    );
    // Fixed-point vcvt.f32.s32 q1, q0, #8 (0xefb8, 0x2e50): the exact
    // power-of-two scale keeps the plain inexactness.
    assert_eq!(
        neon_fpscr_q(
            0xefb8,
            0x2e50,
            pack32([16_777_217, 256]),
            pack32([0, (-16_777_217i32) as u32])
        ),
        (pack32([0x4780_0000, f(1.0)]), pack32([0, 0xc780_0000]), IXC)
    );
    // Fixed-point #32: 1 scales exactly to 2^-32; the inexact lane
    // still raises IXC and lands on 2^-8.
    assert_eq!(
        neon_fpscr_q(
            0xefa0,
            0x2e50,
            pack32([1, 16_777_217]),
            pack32([0, 0])
        ),
        (pack32([0x2f80_0000, 0x3b80_0000]), pack32([0, 0]), IXC)
    );
    // Aliasing q0, q0 in both directions, with a seeded cumulative
    // IOC that an exact conversion must preserve.
    let alias = |hw1: u16, hw2: u16, seed: u32, lanes: [u32; 4]| -> ([u32; 4], u32) {
        let code: Vec<u8> = [0xeee1u16, 0x1a10, hw1, hw2, 0xeef1, 0x0a10, 0x4770]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let abi = HostAbi::default();
        let mut vm =
            Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
        vm.set_reg(1, seed);
        for (n, w) in lanes.iter().enumerate() {
            vm.set_s(n as u8, f32::from_bits(*w));
        }
        vm.call(BASE).expect("run");
        (
            [
                vm.get_s_bits(0),
                vm.get_s_bits(1),
                vm.get_s_bits(2),
                vm.get_s_bits(3),
            ],
            vm.get_reg(0),
        )
    };
    // vcvt.s32.f32 q0, q0 (0xffbb, 0x0740).
    assert_eq!(
        alias(0xffbb, 0x0740, IOC, [f(2.0), f(-2.0), 0, f(0.5)]),
        ([2, (-2i32) as u32, 0, 0], IOC | IXC)
    );
    // vcvt.f32.s32 q0, q0 (0xffbb, 0x0640).
    assert_eq!(
        alias(0xffbb, 0x0640, IOC, [2, (-2i32) as u32, 0, 16_777_217]),
        ([f(2.0), f(-2.0), 0, 0x4b80_0000], IOC | IXC)
    );
}
