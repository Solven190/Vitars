use super::*;

/// Scalar FPSCR flush-to-zero (`FZ`, bit 24): with FZ=1 a subnormal input is
/// read as a signed zero (IDC), every other exception is judged on the
/// flushed inputs, and a result that is tiny before rounding is replaced by
/// a signed zero (UFC, never IXC). With FZ=0 nothing flushes. ARM ARM
/// DDI0406C, "Floating-point exceptions" and "Flush-to-zero": the IOC/DZC
/// tests are made after flush-to-zero processing, a flushed output raises
/// UFC, and the inexact criteria differ in flush-to-zero mode (no IXC for
/// a flushed result). `vabs`/`vneg`/`vmov` are not floating-point
/// operations and are untouched; multiply-accumulate and the conversions
/// are a separate batch.
#[test]
#[ignore = "Dynarmic FPSCR/FTZ semantics diverge from the retired transpiler"]
fn fpscr_flush_to_zero_scalar() {
    const IOC: u32 = 1;
    const DZC: u32 = 1 << 1;
    const OFC: u32 = 1 << 2;
    const UFC: u32 = 1 << 3;
    const IXC: u32 = 1 << 4;
    const IDC: u32 = 1 << 7;
    const FZ: u32 = 1 << 24;
    const N: u32 = 1 << 31;
    const Z: u32 = 1 << 30;
    const C: u32 = 1 << 29;
    const V: u32 = 1 << 28;
    const FLAGS: u32 = IOC | DZC | OFC | UFC | IXC | IDC;
    // Run `vmsr fpscr, r1` (seed), one f32 op writing s7, `vmrs r0, fpscr`.
    // Returns (s7 bits, fpscr, s0 bits, s1 bits): the last two pin that a
    // flushed source register keeps its subnormal bits.
    let run32 = |hw1: u16, hw2: u16, seed: u32, a: u32, b: u32| -> (u32, u32, u32, u32) {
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
        (
            vm.get_s_bits(7),
            vm.get_reg(0) & FLAGS,
            vm.get_s_bits(0),
            vm.get_s_bits(1),
        )
    };
    let flags32 = |hw1: u16, hw2: u16, seed: u32, a: u32, b: u32| -> u32 {
        run32(hw1, hw2, seed, a, b).1 & FLAGS
    };
    let one = 1.0f32.to_bits();
    let inf = f32::INFINITY.to_bits();
    let min_normal = 2f32.powi(-126).to_bits();
    // vadd.f32 s7, s0, s1 (0xee70, 0x3a20); vsub (0xee70, 0x3a60).
    // A flushed input reads as a signed zero; the source keeps its bits.
    assert_eq!(run32(0xee70, 0x3a20, FZ, 1, 0), (0, IDC, 1, 0));
    assert_eq!(
        run32(0xee70, 0x3a20, FZ, 0x8000_0001, 0),
        (0, IDC, 0x8000_0001, 0)
    );
    assert_eq!(run32(0xee70, 0x3a20, FZ, 1, 0x8000_0001), (0, IDC, 1, 0x8000_0001));
    // vsub.f32 s7, s0, s1 (0xee70, 0x3a60): the same flush rules, via the
    // subtraction path. An exact tiny difference flushes with UFC, no IXC.
    assert_eq!(
        flags32(0xee70, 0x3a60, FZ, min_normal, 0x0080_0001),
        UFC
    );
    assert_eq!(
        run32(0xee70, 0x3a60, FZ, min_normal, 0x0080_0001).0,
        0x8000_0000
    );
    assert_eq!(run32(0xee70, 0x3a60, FZ, 1, 1), (0, IDC, 1, 1));
    // An exact tiny sum flushes with UFC and no IXC. min_normal plus
    // -(min_normal + 2^-149) is exactly -2^-149; both operands are normal.
    assert_eq!(
        flags32(0xee70, 0x3a20, FZ, min_normal, 0x8080_0001),
        UFC
    );
    assert_eq!(
        run32(0xee70, 0x3a20, FZ, min_normal, 0x8080_0001).0,
        0x8000_0000
    );
    // A normal sum is untouched by FZ: inexact just above the minimum
    // normal raises IXC only, exactly as with FZ=0. (2^-125 plus the normal
    // 2^-126 + 2^-149 is a half-ULP tie, so it is inexact but not tiny.)
    assert_eq!(
        flags32(0xee70, 0x3a20, FZ, 2f32.powi(-125).to_bits(), 0x0080_0001),
        IXC
    );
    assert_eq!(flags32(0xee70, 0x3a20, FZ, one, 2f32.to_bits()), 0);
    // vmul.f32 s7, s0, s1 (0xee60, 0x3a20).
    // Exact tiny product: flush, UFC, no IXC, no IDC.
    assert_eq!(
        run32(0xee60, 0x3a20, FZ, min_normal, 0.5f32.to_bits()),
        (0, UFC, min_normal, 0.5f32.to_bits())
    );
    // Inexact tiny product: flush, UFC, and the IXC a non-FZ run raises is
    // suppressed. (1 + 2^-23) * 2^-64 * 2^-64 = 2^-128 + 2^-151.
    assert_eq!(
        flags32(0xee60, 0x3a20, FZ, 0x1f80_0001, 0x1f80_0000),
        UFC
    );
    assert_eq!(run32(0xee60, 0x3a20, FZ, 0x1f80_0001, 0x1f80_0000).0, 0);
    // Boundary: exact product 2^-126 - 2^-150 rounds (ties to even) to the
    // minimum normal without FZ, but it is tiny before rounding, so FZ
    // flushes it with UFC and no IXC. a = (2^24 - 1) * 2^-87, b = 2^-63.
    assert_eq!(
        flags32(0xee60, 0x3a20, FZ, 0x1fff_ffff, 0x2000_0000),
        UFC
    );
    assert_eq!(run32(0xee60, 0x3a20, FZ, 0x1fff_ffff, 0x2000_0000).0, 0);
    assert_eq!(flags32(0xee60, 0x3a20, 0, 0x1fff_ffff, 0x2000_0000), UFC | IXC);
    assert_eq!(run32(0xee60, 0x3a20, 0, 0x1fff_ffff, 0x2000_0000).0, min_normal);
    // A flushed input turns 0 * inf into an invalid operation.
    assert_eq!(flags32(0xee60, 0x3a20, FZ, 1, inf), IOC | IDC);
    // vnmul.f32 s7, s0, s1 (0xee60, 0x3a60): the flushed product negates.
    assert_eq!(
        run32(0xee60, 0x3a60, FZ, 0x1f80_0001, 0x1f80_0000),
        (0x8000_0000, UFC, 0x1f80_0001, 0x1f80_0000)
    );
    assert_eq!(
        run32(0xee60, 0x3a60, FZ, min_normal, 0.5f32.to_bits()),
        (0x8000_0000, UFC, min_normal, 0.5f32.to_bits())
    );
    // vdiv.f32 s7, s0, s1 (0xeec0, 0x3a20).
    // A flushed divisor divides by zero; a flushed dividend is zero.
    assert_eq!(
        run32(0xeec0, 0x3a20, FZ, one, 1),
        (inf, DZC | IDC, one, 1)
    );
    assert_eq!(run32(0xeec0, 0x3a20, FZ, 1, one), (0, IDC, 1, one));
    assert_eq!(flags32(0xeec0, 0x3a20, FZ, one, 0), DZC);
    // Inexact tiny quotient: (1 + 2^-23) * 2^-100 / 2^30 flushes, UFC, no IXC.
    assert_eq!(
        flags32(0xeec0, 0x3a20, FZ, 0x0d80_0001, 0x4e80_0000),
        UFC
    );
    assert_eq!(run32(0xeec0, 0x3a20, FZ, 0x0d80_0001, 0x4e80_0000).0, 0);
    // vsqrt.f32 s7, s0 (0xeef1, 0x3ac0).
    // A negative subnormal flushes to -0, so the root is -0 with no IOC.
    assert_eq!(run32(0xeef1, 0x3ac0, FZ, 1, 0), (0, IDC, 1, 0));
    assert_eq!(
        run32(0xeef1, 0x3ac0, FZ, 0x8000_0001, 0),
        (0x8000_0000, IDC, 0x8000_0001, 0)
    );
    assert_eq!(flags32(0xeef1, 0x3ac0, FZ, 0x8000_0001, 0), IDC);
    assert_eq!(flags32(0xeef1, 0x3ac0, 0, 0x8000_0001, 0), IOC);
    // A normal inexact root still raises IXC only.
    assert_eq!(flags32(0xeef1, 0x3ac0, FZ, 2f32.to_bits(), 0), IXC);
    // vcmp.f32 s0, s1 (0xeeb4, 0x0a60): flushed inputs compare as zeros.
    let cmp32 = |seed: u32, a: u32, b: u32| -> u32 {
        let code: Vec<u8> = [0xeee1u16, 0x1a10, 0xeeb4, 0x0a60, 0xeef1, 0x0a10, 0x4770]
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
        vm.get_reg(0)
    };
    assert_eq!(cmp32(FZ, 1, 0) & (N | Z | C | V | IDC), Z | C | IDC);
    assert_eq!(cmp32(FZ, 1, 0x8000_0001) & (N | Z | C | V | IDC), Z | C | IDC);
    assert_eq!(cmp32(FZ, one, 2f32.to_bits()) & (N | Z | C | V | IDC), N);
    assert_eq!(cmp32(FZ, 0x7f80_0001, one) & (V | IOC | IDC), V | IOC);
    assert_eq!(cmp32(0, 1, 0) & (N | Z | C | V | IDC), C);
    // The destination may be an operand: vadd.f32 s0, s0, s1 is
    // (0xee30, 0x0a20) and vadd.f32 s1, s0, s1 is (0xee70, 0x0a20)
    // (yaxpeax-arm `decode_vfp`: Sd = (Vd << 1) | D, D = word bit 22).
    // The result lands in the destination, the other operand keeps its bits.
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
    assert_eq!(run32_alias(0xee30, 0x0a20, 1, 0), (0, 0, IDC));
    assert_eq!(
        run32_alias(0xee70, 0x0a20, one, 1),
        (one, one, IDC)
    );
    // The FZ bit itself survives the operation: 1 + 2 is exact, so the raw
    // FPSCR after it is exactly the vmsr seed.
    let code: Vec<u8> = [0xeee1u16, 0x1a10, 0xee70, 0x3a20, 0xeef1, 0x0a10, 0x4770]
        .iter()
        .flat_map(|h| h.to_le_bytes())
        .collect();
    let abi = HostAbi::default();
    let mut vm =
        Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
    vm.set_reg(1, FZ);
    vm.set_s(0, f32::from_bits(one));
    vm.set_s(1, f32::from_bits(2f32.to_bits()));
    vm.call(BASE).expect("run");
    assert_eq!(vm.get_s_bits(7), 3f32.to_bits());
    assert_eq!(vm.get_reg(0), FZ);
    // FZ=0 controls: nothing flushes, subnormals survive, no IDC.
    assert_eq!(
        run32(0xee60, 0x3a20, 0, min_normal, 0.5f32.to_bits()),
        (0x0040_0000, 0, min_normal, 0.5f32.to_bits())
    );
    assert_eq!(run32(0xee70, 0x3a20, 0, 1, 0), (1, 0, 1, 0));
    assert_eq!(flags32(0xeec0, 0x3a20, 0, one, 1), OFC | IXC);
    assert_eq!(flags32(0xee60, 0x3a20, 0, 0x1f80_0001, 0x1f80_0000), UFC | IXC);

    // Double precision: vadd/vsub/vmul/vdiv/vnmul.f64 d2, d0, d1;
    // vsqrt.f64 d2, d0; vcmp.f64 d0, d1.
    let run64 = |hw1: u16, hw2: u16, seed: u32, a: u64, b: u64| -> (u64, u32) {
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
            u64::from(vm.get_s_bits(4)) | (u64::from(vm.get_s_bits(5)) << 32),
            vm.get_reg(0) & FLAGS,
        )
    };
    let one64 = 1.0f64.to_bits();
    let inf64 = f64::INFINITY.to_bits();
    let min_normal64 = 2f64.powi(-1022).to_bits();
    // vadd.f64 (0xee30, 0x2b01): exact tiny sum flushes, UFC, no IXC.
    // min_normal plus -(min_normal + 2^-1074) is exactly -2^-1074.
    assert_eq!(
        run64(0xee30, 0x2b01, FZ, min_normal64, 0x8010_0000_0000_0001),
        (0x8000_0000_0000_0000, UFC)
    );
    // vmul.f64 (0xee20, 0x2b01): exact and inexact tiny products flush.
    assert_eq!(
        run64(0xee20, 0x2b01, FZ, min_normal64, 0.5f64.to_bits()),
        (0, UFC)
    );
    assert_eq!(
        run64(
            0xee20,
            0x2b01,
            FZ,
            0x1ff0_0000_0000_0001,
            0x1ff0_0000_0000_0000
        ),
        (0, UFC)
    );
    // A flushed input turns 0 * inf into an invalid operation.
    assert_eq!(
        run64(0xee20, 0x2b01, FZ, 1, inf64).1,
        IOC | IDC
    );
    // vnmul.f64 (0xee20, 0x2b41): the flushed product negates to -0.
    assert_eq!(
        run64(0xee20, 0x2b41, FZ, min_normal64, 0.5f64.to_bits()),
        (0x8000_0000_0000_0000, UFC)
    );
    // vdiv.f64 (0xee80, 0x2b01): a flushed divisor divides by zero.
    assert_eq!(
        run64(0xee80, 0x2b01, FZ, one64, 1),
        (inf64, DZC | IDC)
    );
    assert_eq!(run64(0xee80, 0x2b01, FZ, 1, one64), (0, IDC));
    // vsqrt.f64 (0xeeb1, 0x2bc0): a negative subnormal flushes to -0.
    assert_eq!(
        run64(0xeeb1, 0x2bc0, FZ, 0x8000_0000_0000_0001, 0),
        (0x8000_0000_0000_0000, IDC)
    );
    assert_eq!(run64(0xeeb1, 0x2bc0, 0, 0x8000_0000_0000_0001, 0).1, IOC);
    // vcmp.f64 d0, d1 (0xeeb4, 0x0b41): flushed inputs compare as zeros.
    let cmp64 = |seed: u32, a: u64, b: u64| -> u32 {
        let code: Vec<u8> = [0xeee1u16, 0x1a10, 0xeeb4, 0x0b41, 0xeef1, 0x0a10, 0x4770]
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
        vm.get_reg(0)
    };
    assert_eq!(cmp64(FZ, 1, 0) & (N | Z | C | V | IDC), Z | C | IDC);
    assert_eq!(cmp64(0, 1, 0) & (N | Z | C | V | IDC), C);
    // The destination may be an operand: vadd.f64 d0, d0, d1 is
    // (0xee30, 0x0b01); the flushed sum lands in d0.
    let code: Vec<u8> = [0xeee1u16, 0x1a10, 0xee30, 0x0b01, 0xeef1, 0x0a10, 0x4770]
        .iter()
        .flat_map(|h| h.to_le_bytes())
        .collect();
    let abi = HostAbi::default();
    let mut vm =
        Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
    vm.set_reg(1, FZ);
    vm.set_s(0, f32::from_bits(1));
    vm.set_s(1, f32::from_bits(0));
    vm.set_s(2, f32::from_bits(0));
    vm.set_s(3, f32::from_bits(0));
    vm.call(BASE).expect("run");
    assert_eq!(vm.get_s_bits(0), 0);
    assert_eq!(vm.get_s_bits(1), 0);
    assert_eq!(vm.get_reg(0) & FLAGS, IDC);
    // FZ=0 control: the tiny product survives as a subnormal, silently.
    assert_eq!(
        run64(0xee20, 0x2b01, 0, min_normal64, 0.5f64.to_bits()),
        (0x0008_0000_0000_0000, 0)
    );
}

#[test]
#[ignore = "Dynarmic FPSCR/FTZ semantics diverge from the retired transpiler"]
fn fpscr_flush_to_zero_mulacc() {
    const IOC: u32 = 1;
    const OFC: u32 = 1 << 2;
    const UFC: u32 = 1 << 3;
    const IXC: u32 = 1 << 4;
    const IDC: u32 = 1 << 7;
    const FZ: u32 = 1 << 24;
    const FLAGS: u32 = IOC | OFC | UFC | IXC | IDC;
    // Run `vmsr fpscr, r1` (seed), one f32 mul-acc writing s7, `vmrs r0,
    // fpscr`. Returns (s7 bits, fpscr, s0 bits, s1 bits): the last two pin
    // that a flushed source register keeps its subnormal bits.
    let run32 = |hw1: u16, hw2: u16, seed: u32, acc: u32, a: u32, b: u32| -> (u32, u32, u32, u32) {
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
        (
            vm.get_s_bits(7),
            vm.get_reg(0) & FLAGS,
            vm.get_s_bits(0),
            vm.get_s_bits(1),
        )
    };
    let flags32 = |hw1: u16, hw2: u16, seed: u32, acc: u32, a: u32, b: u32| -> u32 {
        run32(hw1, hw2, seed, acc, a, b).1 & FLAGS
    };
    let one = 1.0f32.to_bits();
    let inf = f32::INFINITY.to_bits();
    let min_normal = 2f32.powi(-126).to_bits();
    // vmla.f32 s7, s0, s1 (0xee40, 0x3a20); vmls (0xee40, 0x3a60);
    // vnmla (0xee50, 0x3a60); vnmls (0xee50, 0x3a20).
    // A subnormal product operand flushes to a signed zero with IDC, and
    // a subnormal accumulator does too; both sources keep their bits.
    assert_eq!(run32(0xee40, 0x3a20, FZ, 0, 1, one), (0, IDC, 1, one));
    assert_eq!(
        run32(0xee40, 0x3a20, FZ, 1, one, one),
        (one, IDC, one, one)
    );
    assert_eq!(
        run32(0xee40, 0x3a20, FZ, 0x8000_0001, one, one),
        (one, IDC, one, one)
    );
    assert_eq!(run32(0xee40, 0x3a20, FZ, 1, 1, one), (0, IDC, 1, one));
    // An exact tiny product flushes between the steps: the accumulate
    // step sees a signed zero, so acc + 0 is exact and raises UFC only.
    assert_eq!(
        run32(0xee40, 0x3a20, FZ, 0, min_normal, 0.5f32.to_bits()),
        (0, UFC, min_normal, 0.5f32.to_bits())
    );
    assert_eq!(
        run32(0xee40, 0x3a20, FZ, one, min_normal, 0.5f32.to_bits()),
        (one, UFC, min_normal, 0.5f32.to_bits())
    );
    // An inexact tiny product flushes the same way: the IXC the
    // accumulate step would raise for the lost tiny product is
    // suppressed, because the accumulate step runs on the flushed zero.
    // (1 + 2^-23) * 2^-64 * 2^-64 = 2^-128 + 2^-151.
    assert_eq!(
        run32(0xee40, 0x3a20, FZ, 0, 0x1f80_0001, 0x1f80_0000),
        (0, UFC, 0x1f80_0001, 0x1f80_0000)
    );
    assert_eq!(
        run32(0xee40, 0x3a20, FZ, one, 0x1f80_0001, 0x1f80_0000),
        (one, UFC, 0x1f80_0001, 0x1f80_0000)
    );
    assert_eq!(
        run32(0xee40, 0x3a60, FZ, one, 0x1f80_0001, 0x1f80_0000),
        (one, UFC, 0x1f80_0001, 0x1f80_0000)
    );
    // An exact tiny accumulate sum flushes with UFC and no IXC: the
    // product itself is normal, only the sum is tiny. min_normal plus
    // -(min_normal + 2^-149) is exactly -2^-149. This is the case the
    // old dead-slice proof said could never fire at FZ=0; at FZ=1 the
    // flush makes it UFC.
    assert_eq!(
        run32(0xee40, 0x3a20, FZ, min_normal, 0x8080_0001, one),
        (0x8000_0000, UFC, 0x8080_0001, one)
    );
    assert_eq!(
        run32(0xee40, 0x3a60, FZ, min_normal, 0x0080_0001, one),
        (0x8000_0000, UFC, 0x0080_0001, one)
    );
    assert_eq!(
        run32(0xee50, 0x3a60, FZ, 0x8080_0000, 0x0080_0001, one),
        (0x8000_0000, UFC, 0x0080_0001, one)
    );
    assert_eq!(
        run32(0xee50, 0x3a20, FZ, 0x8080_0000, 0x8080_0001, one),
        (0x8000_0000, UFC, 0x8080_0001, one)
    );
    assert_eq!(
        run32(0xee40, 0x3a20, 0, min_normal, 0x8080_0001, one),
        (0x8000_0001, 0, 0x8080_0001, one)
    );
    // A flushed input turns 0 * inf into an invalid operation, and an
    // infinite accumulator against an opposite-sign infinite product
    // does the same, with no IDC.
    assert_eq!(
        flags32(0xee40, 0x3a20, FZ, one, 1, inf),
        IOC | IDC
    );
    assert_eq!(
        flags32(0xee40, 0x3a20, FZ, inf, 0xff80_0000, one),
        IOC
    );
    assert_eq!(
        flags32(0xee40, 0x3a60, FZ, inf, inf, one),
        IOC
    );
    // Boundary product: exact 2^-126 - 2^-150 rounds (ties to even) to
    // the minimum normal without FZ, but it is tiny before rounding, so
    // FZ flushes it with UFC and no IXC. a = (2^24 - 1) * 2^-87,
    // b = 2^-63.
    assert_eq!(
        run32(0xee40, 0x3a20, FZ, 0, 0x1fff_ffff, 0x2000_0000),
        (0, UFC, 0x1fff_ffff, 0x2000_0000)
    );
    assert_eq!(
        run32(0xee40, 0x3a20, FZ, one, 0x1fff_ffff, 0x2000_0000),
        (one, UFC, 0x1fff_ffff, 0x2000_0000)
    );
    assert_eq!(
        run32(0xee40, 0x3a20, 0, 0, 0x1fff_ffff, 0x2000_0000),
        (min_normal, UFC | IXC, 0x1fff_ffff, 0x2000_0000)
    );
    // A non-tiny inexact accumulate step still raises IXC under FZ.
    assert_eq!(
        run32(0xee40, 0x3a20, FZ, one, one, 2f32.powi(-24).to_bits()),
        (one, IXC, one, 2f32.powi(-24).to_bits())
    );
    // vnmla/vnmls sign of the flushed product: -0 - (+0) is -0,
    // -0 + (+0) is +0 under round-to-nearest.
    assert_eq!(
        run32(0xee50, 0x3a60, FZ, 0, min_normal, 0.5f32.to_bits()),
        (0x8000_0000, UFC, min_normal, 0.5f32.to_bits())
    );
    assert_eq!(
        run32(0xee50, 0x3a20, FZ, 0, min_normal, 0.5f32.to_bits()),
        (0, UFC, min_normal, 0.5f32.to_bits())
    );
    // The destination may be an operand: vmla.f32 s0, s0, s1 is
    // (0xee00, 0x0a20) and vmla.f32 s1, s0, s1 is (0xee40, 0x0a20).
    // The accumulator is also the product operand there, so the flush
    // and restore must not corrupt it before the add, and must not
    // restore over the result.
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
    assert_eq!(run32_alias(0xee00, 0x0a20, 1, one), (0, one, IDC));
    assert_eq!(run32_alias(0xee40, 0x0a20, 1, one), (1, one, IDC));
    assert_eq!(
        run32_alias(0xee00, 0x0a20, min_normal, 0xbf80_0001),
        (0x8000_0000, 0xbf80_0001, UFC)
    );
    assert_eq!(
        run32_alias(0xee40, 0x0a20, 0xbf80_0001, min_normal),
        (0xbf80_0001, 0x8000_0000, UFC)
    );
    // FZ=0 controls: nothing flushes, tiny products and sums survive.
    assert_eq!(
        run32(0xee40, 0x3a20, 0, 0, min_normal, 0.5f32.to_bits()),
        (0x0040_0000, 0, min_normal, 0.5f32.to_bits())
    );
    assert_eq!(
        run32(0xee40, 0x3a20, 0, 0, 0x1f80_0001, 0x1f80_0000),
        (0x0020_0000, UFC | IXC, 0x1f80_0001, 0x1f80_0000)
    );
    assert_eq!(
        run32(0xee40, 0x3a20, 0, one, one, 2f32.powi(-24).to_bits()),
        (one, IXC, one, 2f32.powi(-24).to_bits())
    );

    // Double precision: vmla/vmls/vnmla/vnmls.f64 d2, d0, d1 are
    // (0xee00, 0x2b01), (0xee00, 0x2b41), (0xee10, 0x2b41), (0xee10, 0x2b01).
    let run64 = |hw1: u16, hw2: u16, seed: u32, acc: u64, a: u64, b: u64| -> (u64, u32) {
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
    let flags64 = |hw1: u16, hw2: u16, seed: u32, acc: u64, a: u64, b: u64| -> u32 {
        run64(hw1, hw2, seed, acc, a, b).1 & FLAGS
    };
    let one64 = 1.0f64.to_bits();
    let inf64 = f64::INFINITY.to_bits();
    let min_normal64 = 2f64.powi(-1022).to_bits();
    assert_eq!(run64(0xee00, 0x2b01, FZ, 0, 1, one64), (0, IDC));
    assert_eq!(
        run64(0xee00, 0x2b01, FZ, 1, one64, one64),
        (one64, IDC)
    );
    assert_eq!(
        run64(0xee00, 0x2b01, FZ, 0, min_normal64, 0.5f64.to_bits()),
        (0, UFC)
    );
    assert_eq!(
        run64(0xee00, 0x2b01, FZ, one64, min_normal64, 0.5f64.to_bits()),
        (one64, UFC)
    );
    assert_eq!(
        run64(
            0xee00,
            0x2b01,
            FZ,
            0,
            0x1ff0_0000_0000_0001,
            0x1ff0_0000_0000_0000
        ),
        (0, UFC)
    );
    assert_eq!(
        run64(
            0xee00,
            0x2b01,
            FZ,
            one64,
            0x1ff0_0000_0000_0001,
            0x1ff0_0000_0000_0000
        ),
        (one64, UFC)
    );
    // min_normal plus -(min_normal + 2^-1074) is exactly -2^-1074.
    assert_eq!(
        run64(0xee00, 0x2b01, FZ, min_normal64, 0x8010_0000_0000_0001, one64),
        (0x8000_0000_0000_0000, UFC)
    );
    assert_eq!(
        run64(0xee00, 0x2b41, FZ, min_normal64, 0x0010_0000_0000_0001, one64),
        (0x8000_0000_0000_0000, UFC)
    );
    assert_eq!(
        run64(0xee10, 0x2b41, FZ, 0x8010_0000_0000_0000, 0x0010_0000_0000_0001, one64),
        (0x8000_0000_0000_0000, UFC)
    );
    assert_eq!(
        run64(0xee00, 0x2b01, 0, min_normal64, 0x8010_0000_0000_0001, one64),
        (0x8000_0000_0000_0001, 0)
    );
    assert_eq!(
        flags64(0xee00, 0x2b01, FZ, one64, 1, inf64),
        IOC | IDC
    );
    // Boundary product: above_min * (1 - 2^-52) is tiny and inexact, so
    // it flushes under FZ and raises UFC|IXC without it; above_min *
    // (1 - 2^-53) is above the minimum normal, so IXC only either way.
    let above_min = (f64::MIN_POSITIVE * (1.0 + f64::EPSILON)).to_bits();
    assert_eq!(
        run64(0xee00, 0x2b01, FZ, 0, above_min, (1.0 - 2f64.powi(-52)).to_bits()),
        (0, UFC)
    );
    assert_eq!(
        run64(0xee00, 0x2b01, FZ, one64, above_min, (1.0 - 2f64.powi(-52)).to_bits()),
        (one64, UFC)
    );
    assert_eq!(
        run64(0xee00, 0x2b01, 0, 0, above_min, (1.0 - 2f64.powi(-52)).to_bits()),
        (min_normal64, UFC | IXC)
    );
    assert_eq!(
        run64(0xee00, 0x2b01, FZ, 0, above_min, (1.0 - 2f64.powi(-53)).to_bits()),
        (min_normal64, IXC)
    );
    // The destination may be an operand: vmla.f64 d0, d0, d1 is
    // (0xee00, 0x0b01); the flushed accumulate sum lands in d0.
    let code: Vec<u8> = [0xeee1u16, 0x1a10, 0xee00, 0x0b01, 0xeef1, 0x0a10, 0x4770]
        .iter()
        .flat_map(|h| h.to_le_bytes())
        .collect();
    let abi = HostAbi::default();
    let mut vm =
        Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
    vm.set_reg(1, FZ);
    for (n, w) in [
        min_normal64 as u32,
        (min_normal64 >> 32) as u32,
        0x0000_0001,
        0xbff0_0000,
    ]
    .iter()
    .enumerate()
    {
        vm.set_s(n as u8, f32::from_bits(*w));
    }
    vm.call(BASE).expect("run");
    assert_eq!(
        u64::from(vm.get_s_bits(0)) | (u64::from(vm.get_s_bits(1)) << 32),
        0x8000_0000_0000_0000
    );
    assert_eq!(vm.get_reg(0) & FLAGS, UFC);
    // FZ=0 controls: the tiny product and sum survive as subnormals.
    assert_eq!(
        run64(0xee00, 0x2b01, 0, 0, min_normal64, 0.5f64.to_bits()),
        (0x0008_0000_0000_0000, 0)
    );
    assert_eq!(
        run64(0xee00, 0x2b01, FZ, one64, one64, 2f64.powi(-53).to_bits()),
        (one64, IXC)
    );
}

#[test]
#[ignore = "Dynarmic FPSCR/FTZ semantics diverge from the retired transpiler"]
fn fpscr_default_nan_scalar() {
    const IOC: u32 = 1;
    const DZC: u32 = 1 << 1;
    const OFC: u32 = 1 << 2;
    const UFC: u32 = 1 << 3;
    const IXC: u32 = 1 << 4;
    const IDC: u32 = 1 << 7;
    const DN: u32 = 1 << 25;
    const FZ: u32 = 1 << 24;
    const FLAGS: u32 = IOC | DZC | OFC | UFC | IXC | IDC;
    const DEF_NAN32: u32 = 0x7fc0_0000;
    const DEF_NAN64: u64 = 0x7ff8_0000_0000_0000;
    // Run `vmsr fpscr, r1` (seed), one f32 op writing s7, `vmrs r0, fpscr`.
    // Returns (s7 bits, fpscr, s0 bits, s1 bits): the last two pin that a
    // flushed source register keeps its subnormal bits.
    let run32 = |hw1: u16, hw2: u16, seed: u32, a: u32, b: u32| -> (u32, u32, u32, u32) {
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
        (
            vm.get_s_bits(7),
            vm.get_reg(0) & FLAGS,
            vm.get_s_bits(0),
            vm.get_s_bits(1),
        )
    };
    let flags32 = |hw1: u16, hw2: u16, seed: u32, a: u32, b: u32| -> u32 {
        run32(hw1, hw2, seed, a, b).1 & FLAGS
    };
    let is_nan32 = |bits: u32| (bits & 0x7f80_0000) == 0x7f80_0000 && (bits & 0x007f_ffff) != 0;
    let one = 1.0f32.to_bits();
    let two = 2.0f32.to_bits();
    let inf = f32::INFINITY.to_bits();
    let ninf = 0xff80_0000u32;
    let qnan = 0x7fc0_0001u32;
    let qnan_all = 0x7fff_ffffu32;
    let qnan_neg = 0xffc0_0001u32;
    let snan = 0x7f80_0001u32;
    let snan_big = 0x7fbfffffu32;
    let snan_neg = 0xff80_0001u32;
    // vadd.f32 s7, s0, s1 (0xee70, 0x3a20): a NaN input gives the default
    // NaN under DN, whatever its sign or payload; a signaling NaN also
    // raises IOC, a quiet one does not.
    assert_eq!(run32(0xee70, 0x3a20, DN, qnan, one), (DEF_NAN32, 0, qnan, one));
    assert_eq!(
        run32(0xee70, 0x3a20, DN, qnan_all, one),
        (DEF_NAN32, 0, qnan_all, one)
    );
    assert_eq!(
        run32(0xee70, 0x3a20, DN, qnan_neg, one),
        (DEF_NAN32, 0, qnan_neg, one)
    );
    assert_eq!(run32(0xee70, 0x3a20, DN, one, qnan), (DEF_NAN32, 0, one, qnan));
    assert_eq!(run32(0xee70, 0x3a20, DN, qnan, qnan), (DEF_NAN32, 0, qnan, qnan));
    assert_eq!(
        run32(0xee70, 0x3a20, DN, snan, one),
        (DEF_NAN32, IOC, snan, one)
    );
    assert_eq!(
        run32(0xee70, 0x3a20, DN, snan_big, one),
        (DEF_NAN32, IOC, snan_big, one)
    );
    assert_eq!(
        run32(0xee70, 0x3a20, DN, snan_neg, one),
        (DEF_NAN32, IOC, snan_neg, one)
    );
    assert_eq!(run32(0xee70, 0x3a20, DN, one, snan), (DEF_NAN32, IOC, one, snan));
    // An invalid add (opposite infinities) gives the default NaN with IOC.
    assert_eq!(
        run32(0xee70, 0x3a20, DN, inf, ninf),
        (DEF_NAN32, IOC, inf, ninf)
    );
    assert_eq!(
        run32(0xee70, 0x3a20, DN, ninf, inf),
        (DEF_NAN32, IOC, ninf, inf)
    );
    // Same-sign infinities and ordinary values are untouched by DN.
    assert_eq!(run32(0xee70, 0x3a20, DN, inf, inf), (inf, 0, inf, inf));
    assert_eq!(run32(0xee70, 0x3a20, DN, one, inf), (inf, 0, one, inf));
    assert_eq!(run32(0xee70, 0x3a20, DN, one, two), (0x4040_0000, 0, one, two));
    assert_eq!(run32(0xee70, 0x3a20, DN, 0, 0x8000_0000), (0, 0, 0, 0x8000_0000));
    assert_eq!(
        run32(0xee70, 0x3a20, DN, 0x8000_0000, 0x8000_0000),
        (0x8000_0000, 0, 0x8000_0000, 0x8000_0000)
    );
    // vsub.f32 s7, s0, s1 (0xee70, 0x3a60): same NaN rules, invalid on
    // same-sign infinities.
    assert_eq!(run32(0xee70, 0x3a60, DN, qnan, one), (DEF_NAN32, 0, qnan, one));
    assert_eq!(run32(0xee70, 0x3a60, DN, one, qnan), (DEF_NAN32, 0, one, qnan));
    assert_eq!(
        run32(0xee70, 0x3a60, DN, snan, one),
        (DEF_NAN32, IOC, snan, one)
    );
    assert_eq!(
        run32(0xee70, 0x3a60, DN, inf, inf),
        (DEF_NAN32, IOC, inf, inf)
    );
    assert_eq!(run32(0xee70, 0x3a60, DN, inf, ninf), (inf, 0, inf, ninf));
    assert_eq!(run32(0xee70, 0x3a60, DN, one, two), (0xbf80_0000, 0, one, two));
    assert_eq!(run32(0xee70, 0x3a60, DN, 0, 0), (0, 0, 0, 0));
    assert_eq!(
        run32(0xee70, 0x3a60, DN, 0x8000_0000, 0),
        (0x8000_0000, 0, 0x8000_0000, 0)
    );
    // vmul.f32 s7, s0, s1 (0xee60, 0x3a20): 0 * inf is invalid.
    assert_eq!(run32(0xee60, 0x3a20, DN, qnan, one), (DEF_NAN32, 0, qnan, one));
    assert_eq!(run32(0xee60, 0x3a20, DN, one, qnan), (DEF_NAN32, 0, one, qnan));
    assert_eq!(
        run32(0xee60, 0x3a20, DN, snan, one),
        (DEF_NAN32, IOC, snan, one)
    );
    assert_eq!(
        run32(0xee60, 0x3a20, DN, 0, inf),
        (DEF_NAN32, IOC, 0, inf)
    );
    assert_eq!(
        run32(0xee60, 0x3a20, DN, inf, 0),
        (DEF_NAN32, IOC, inf, 0)
    );
    assert_eq!(run32(0xee60, 0x3a20, DN, inf, two), (inf, 0, inf, two));
    assert_eq!(run32(0xee60, 0x3a20, DN, one, two), (two, 0, one, two));
    // vnmul.f32 s7, s0, s1 (0xee60, 0x3a60): the negated product's NaN
    // is still the (positive) default NaN under DN.
    assert_eq!(run32(0xee60, 0x3a60, DN, qnan, one), (DEF_NAN32, 0, qnan, one));
    assert_eq!(
        run32(0xee60, 0x3a60, DN, snan, one),
        (DEF_NAN32, IOC, snan, one)
    );
    assert_eq!(
        run32(0xee60, 0x3a60, DN, 0, inf),
        (DEF_NAN32, IOC, 0, inf)
    );
    assert_eq!(run32(0xee60, 0x3a60, DN, one, inf), (ninf, 0, one, inf));
    assert_eq!(run32(0xee60, 0x3a60, DN, one, two), (0xC000_0000, 0, one, two));
    // vdiv.f32 s7, s0, s1 (0xeec0, 0x3a20): 0/0 and inf/inf are invalid;
    // a finite dividend over zero divides by zero, over infinity is an
    // exact zero.
    assert_eq!(run32(0xeec0, 0x3a20, DN, qnan, one), (DEF_NAN32, 0, qnan, one));
    assert_eq!(run32(0xeec0, 0x3a20, DN, one, qnan), (DEF_NAN32, 0, one, qnan));
    assert_eq!(
        run32(0xeec0, 0x3a20, DN, snan, one),
        (DEF_NAN32, IOC, snan, one)
    );
    assert_eq!(run32(0xeec0, 0x3a20, DN, 0, 0), (DEF_NAN32, IOC, 0, 0));
    assert_eq!(
        run32(0xeec0, 0x3a20, DN, inf, inf),
        (DEF_NAN32, IOC, inf, inf)
    );
    assert_eq!(run32(0xeec0, 0x3a20, DN, one, 0), (inf, DZC, one, 0));
    assert_eq!(run32(0xeec0, 0x3a20, DN, one, inf), (0, 0, one, inf));
    assert_eq!(run32(0xeec0, 0x3a20, DN, 0, inf), (0, 0, 0, inf));
    assert_eq!(run32(0xeec0, 0x3a20, DN, inf, one), (inf, 0, inf, one));
    assert_eq!(run32(0xeec0, 0x3a20, DN, one, one), (one, 0, one, one));
    // vsqrt.f32 s7, s0 (0xeef1, 0x3ac0): a negative operand is invalid;
    // infinities and zeros pass through.
    assert_eq!(run32(0xeef1, 0x3ac0, DN, qnan, 0), (DEF_NAN32, 0, qnan, 0));
    assert_eq!(run32(0xeef1, 0x3ac0, DN, snan, 0), (DEF_NAN32, IOC, snan, 0));
    assert_eq!(
        run32(0xeef1, 0x3ac0, DN, 0xbf80_0000, 0),
        (DEF_NAN32, IOC, 0xbf80_0000, 0)
    );
    assert_eq!(
        run32(0xeef1, 0x3ac0, DN, ninf, 0),
        (DEF_NAN32, IOC, ninf, 0)
    );
    assert_eq!(run32(0xeef1, 0x3ac0, DN, inf, 0), (inf, 0, inf, 0));
    assert_eq!(run32(0xeef1, 0x3ac0, DN, 0, 0), (0, 0, 0, 0));
    assert_eq!(
        run32(0xeef1, 0x3ac0, DN, 0x8000_0000, 0),
        (0x8000_0000, 0, 0x8000_0000, 0)
    );
    assert_eq!(run32(0xeef1, 0x3ac0, DN, one, 0), (one, 0, one, 0));
    assert_eq!(
        run32(0xeef1, 0x3ac0, DN, two, 0),
        (0x3fb5_04f3, IXC, two, 0)
    );
    // DN=0 controls: the same NaN cases give a NaN (payload unspecified)
    // with the same flags, so DN changes the result bits, never the flags.
    assert!(is_nan32(run32(0xee70, 0x3a20, 0, qnan, one).0));
    assert_eq!(flags32(0xee70, 0x3a20, 0, qnan, one), 0);
    assert!(is_nan32(run32(0xee70, 0x3a20, 0, snan, one).0));
    assert_eq!(flags32(0xee70, 0x3a20, 0, snan, one), IOC);
    assert!(is_nan32(run32(0xee60, 0x3a20, 0, 0, inf).0));
    assert_eq!(flags32(0xee60, 0x3a20, 0, 0, inf), IOC);
    assert!(is_nan32(run32(0xeec0, 0x3a20, 0, 0, 0).0));
    assert_eq!(flags32(0xeec0, 0x3a20, 0, 0, 0), IOC);
    assert!(is_nan32(run32(0xeef1, 0x3ac0, 0, 0xbf80_0000, 0).0));
    assert_eq!(flags32(0xeef1, 0x3ac0, 0, 0xbf80_0000, 0), IOC);
    assert!(is_nan32(run32(0xee60, 0x3a60, 0, qnan, one).0));
    // FZ interaction: a flushed subnormal input reads as a signed zero
    // with IDC and never becomes a NaN; a flushed input can still make
    // the operation invalid, and then DN canonicalizes that NaN.
    assert_eq!(
        run32(0xee70, 0x3a20, DN | FZ, 1, one),
        (one, IDC, 1, one)
    );
    assert_eq!(
        run32(0xee70, 0x3a20, DN | FZ, 0x8000_0001, 0),
        (0, IDC, 0x8000_0001, 0)
    );
    assert_eq!(
        run32(0xee60, 0x3a20, DN | FZ, 1, inf),
        (DEF_NAN32, IOC | IDC, 1, inf)
    );
    assert_eq!(
        run32(0xeec0, 0x3a20, DN | FZ, one, 1),
        (inf, DZC | IDC, one, 1)
    );
    assert_eq!(
        run32(0xeec0, 0x3a20, DN | FZ, one, qnan),
        (DEF_NAN32, 0, one, qnan)
    );
    assert_eq!(
        run32(0xeec0, 0x3a20, DN | FZ, one, inf),
        (0, 0, one, inf)
    );
    assert_eq!(
        run32(0xeef1, 0x3ac0, DN | FZ, 0x8000_0001, 0),
        (0x8000_0000, IDC, 0x8000_0001, 0)
    );
    // A tiny product still flushes to a signed zero with UFC under
    // DN|FZ: it is a zero, not a NaN.
    let min_normal = 2f32.powi(-126).to_bits();
    assert_eq!(
        run32(0xee60, 0x3a20, DN | FZ, min_normal, 0.5f32.to_bits()),
        (0, UFC, min_normal, 0.5f32.to_bits())
    );
    // The destination may be an operand: vadd.f32 s0, s0, s1 is
    // (0xee30, 0x0a20) and vadd.f32 s1, s0, s1 is (0xee70, 0x0a20).
    // The default NaN lands in the destination, the other operand
    // keeps its bits.
    let run32_alias = |hw1: u16, hw2: u16, seed: u32, a: u32, b: u32| -> (u32, u32, u32) {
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
    assert_eq!(
        run32_alias(0xee30, 0x0a20, DN, qnan, one),
        (DEF_NAN32, one, 0)
    );
    assert_eq!(
        run32_alias(0xee70, 0x0a20, DN, one, qnan),
        (one, DEF_NAN32, 0)
    );
    // The DN bit itself survives the operation: 1 + 2 is exact, so the raw
    // FPSCR after it is exactly the vmsr seed.
    let code: Vec<u8> = [0xeee1u16, 0x1a10, 0xee70, 0x3a20, 0xeef1, 0x0a10, 0x4770]
        .iter()
        .flat_map(|h| h.to_le_bytes())
        .collect();
    let abi = HostAbi::default();
    let mut vm =
        Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
    vm.set_reg(1, DN);
    vm.set_s(0, f32::from_bits(one));
    vm.set_s(1, f32::from_bits(two));
    vm.call(BASE).expect("run");
    assert_eq!(vm.get_s_bits(7), 0x4040_0000);
    assert_eq!(vm.get_reg(0), DN);

    // Double precision: vadd/vsub/vmul/vdiv/vnmul.f64 d2, d0, d1;
    // vsqrt.f64 d2, d0.
    let run64 = |hw1: u16, hw2: u16, seed: u32, a: u64, b: u64| -> (u64, u32) {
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
            u64::from(vm.get_s_bits(4)) | (u64::from(vm.get_s_bits(5)) << 32),
            vm.get_reg(0) & FLAGS,
        )
    };
    let flags64 = |hw1: u16, hw2: u16, seed: u32, a: u64, b: u64| -> u32 {
        run64(hw1, hw2, seed, a, b).1 & FLAGS
    };
    let is_nan64 =
        |bits: u64| (bits & 0x7ff0_0000_0000_0000) == 0x7ff0_0000_0000_0000 && (bits & 0x000f_ffff_ffff_ffff) != 0;
    let one64 = 1.0f64.to_bits();
    let two64 = 2.0f64.to_bits();
    let inf64 = f64::INFINITY.to_bits();
    let ninf64 = 0xfff0_0000_0000_0000u64;
    let qnan64 = 0x7ff8_0000_0000_0001u64;
    let qnan64_all = 0x7fff_ffff_ffff_ffffu64;
    let qnan64_neg = 0xfff8_0000_0000_0001u64;
    let snan64 = 0x7ff0_0000_0000_0001u64;
    let snan64_big = 0x7ff7_ffff_ffff_ffffu64;
    let snan64_neg = 0xfff0_0000_0000_0001u64;
    // vadd.f64 (0xee30, 0x2b01).
    assert_eq!(
        run64(0xee30, 0x2b01, DN, qnan64, one64),
        (DEF_NAN64, 0)
    );
    assert_eq!(
        run64(0xee30, 0x2b01, DN, qnan64_all, one64),
        (DEF_NAN64, 0)
    );
    assert_eq!(
        run64(0xee30, 0x2b01, DN, qnan64_neg, one64),
        (DEF_NAN64, 0)
    );
    assert_eq!(
        run64(0xee30, 0x2b01, DN, one64, qnan64),
        (DEF_NAN64, 0)
    );
    assert_eq!(
        run64(0xee30, 0x2b01, DN, snan64, one64),
        (DEF_NAN64, IOC)
    );
    assert_eq!(
        run64(0xee30, 0x2b01, DN, snan64_big, one64),
        (DEF_NAN64, IOC)
    );
    assert_eq!(
        run64(0xee30, 0x2b01, DN, snan64_neg, one64),
        (DEF_NAN64, IOC)
    );
    assert_eq!(
        run64(0xee30, 0x2b01, DN, inf64, ninf64),
        (DEF_NAN64, IOC)
    );
    assert_eq!(run64(0xee30, 0x2b01, DN, inf64, inf64), (inf64, 0));
    assert_eq!(
        run64(0xee30, 0x2b01, DN, one64, two64),
        (0x4008_0000_0000_0000, 0)
    );
    // vsub.f64 (0xee30, 0x2b41).
    assert_eq!(
        run64(0xee30, 0x2b41, DN, qnan64, one64),
        (DEF_NAN64, 0)
    );
    assert_eq!(
        run64(0xee30, 0x2b41, DN, snan64, one64),
        (DEF_NAN64, IOC)
    );
    assert_eq!(
        run64(0xee30, 0x2b41, DN, inf64, inf64),
        (DEF_NAN64, IOC)
    );
    assert_eq!(run64(0xee30, 0x2b41, DN, inf64, ninf64), (inf64, 0));
    assert_eq!(
        run64(0xee30, 0x2b41, DN, one64, two64),
        (0xbff0_0000_0000_0000, 0)
    );
    // vmul.f64 (0xee20, 0x2b01).
    assert_eq!(
        run64(0xee20, 0x2b01, DN, qnan64, one64),
        (DEF_NAN64, 0)
    );
    assert_eq!(
        run64(0xee20, 0x2b01, DN, snan64, one64),
        (DEF_NAN64, IOC)
    );
    assert_eq!(run64(0xee20, 0x2b01, DN, 0, inf64), (DEF_NAN64, IOC));
    assert_eq!(run64(0xee20, 0x2b01, DN, inf64, 0), (DEF_NAN64, IOC));
    assert_eq!(run64(0xee20, 0x2b01, DN, inf64, two64), (inf64, 0));
    // vnmul.f64 (0xee20, 0x2b41): the negated NaN is the positive default.
    assert_eq!(
        run64(0xee20, 0x2b41, DN, qnan64, one64),
        (DEF_NAN64, 0)
    );
    assert_eq!(
        run64(0xee20, 0x2b41, DN, 0, inf64),
        (DEF_NAN64, IOC)
    );
    assert_eq!(
        run64(0xee20, 0x2b41, DN, one64, inf64),
        (ninf64, 0)
    );
    // vdiv.f64 (0xee80, 0x2b01).
    assert_eq!(
        run64(0xee80, 0x2b01, DN, qnan64, one64),
        (DEF_NAN64, 0)
    );
    assert_eq!(
        run64(0xee80, 0x2b01, DN, one64, qnan64),
        (DEF_NAN64, 0)
    );
    assert_eq!(
        run64(0xee80, 0x2b01, DN, snan64, one64),
        (DEF_NAN64, IOC)
    );
    assert_eq!(run64(0xee80, 0x2b01, DN, 0, 0), (DEF_NAN64, IOC));
    assert_eq!(run64(0xee80, 0x2b01, DN, inf64, inf64), (DEF_NAN64, IOC));
    assert_eq!(run64(0xee80, 0x2b01, DN, one64, 0), (inf64, DZC));
    assert_eq!(run64(0xee80, 0x2b01, DN, one64, inf64), (0, 0));
    assert_eq!(run64(0xee80, 0x2b01, DN, 0, inf64), (0, 0));
    assert_eq!(run64(0xee80, 0x2b01, DN, inf64, one64), (inf64, 0));
    // vsqrt.f64 (0xeeb1, 0x2bc0).
    assert_eq!(
        run64(0xeeb1, 0x2bc0, DN, qnan64, 0),
        (DEF_NAN64, 0)
    );
    assert_eq!(
        run64(0xeeb1, 0x2bc0, DN, snan64, 0),
        (DEF_NAN64, IOC)
    );
    assert_eq!(
        run64(0xeeb1, 0x2bc0, DN, 0xbff0_0000_0000_0000, 0),
        (DEF_NAN64, IOC)
    );
    assert_eq!(
        run64(0xeeb1, 0x2bc0, DN, ninf64, 0),
        (DEF_NAN64, IOC)
    );
    assert_eq!(run64(0xeeb1, 0x2bc0, DN, inf64, 0), (inf64, 0));
    assert_eq!(run64(0xeeb1, 0x2bc0, DN, 0, 0), (0, 0));
    assert_eq!(
        run64(0xeeb1, 0x2bc0, DN, 0x8000_0000_0000_0000, 0),
        (0x8000_0000_0000_0000, 0)
    );
    assert_eq!(run64(0xeeb1, 0x2bc0, DN, one64, 0), (one64, 0));
    assert_eq!(
        run64(0xeeb1, 0x2bc0, DN, two64, 0),
        (0x3ff6_a09e_667f_3bcd, IXC)
    );
    // DN=0 controls: a NaN with the same flags.
    assert!(is_nan64(run64(0xee30, 0x2b01, 0, qnan64, one64).0));
    assert_eq!(flags64(0xee30, 0x2b01, 0, qnan64, one64), 0);
    assert!(is_nan64(run64(0xee30, 0x2b01, 0, snan64, one64).0));
    assert_eq!(flags64(0xee30, 0x2b01, 0, snan64, one64), IOC);
    assert!(is_nan64(run64(0xee80, 0x2b01, 0, 0, 0).0));
    assert_eq!(flags64(0xee80, 0x2b01, 0, 0, 0), IOC);
    // FZ interaction: a NaN divisor at FZ=1 is not tiny, so the quotient
    // stays a NaN (and DN canonicalizes it); an infinite divisor gives
    // an exact zero with no spurious UFC.
    assert_eq!(
        run64(0xee80, 0x2b01, DN | FZ, one64, qnan64),
        (DEF_NAN64, 0)
    );
    assert_eq!(
        run64(0xee80, 0x2b01, DN | FZ, one64, snan64),
        (DEF_NAN64, IOC)
    );
    assert_eq!(
        run64(0xee80, 0x2b01, DN | FZ, one64, inf64),
        (0, 0)
    );
    assert_eq!(
        run64(0xee80, 0x2b01, DN | FZ, one64, 1),
        (inf64, DZC | IDC)
    );
    assert_eq!(
        run64(0xeeb1, 0x2bc0, DN | FZ, 0x8000_0000_0000_0001, 0),
        (0x8000_0000_0000_0000, IDC)
    );
    let min_normal64 = 2f64.powi(-1022).to_bits();
    assert_eq!(
        run64(0xee20, 0x2b01, DN | FZ, min_normal64, 0.5f64.to_bits()),
        (0, UFC)
    );
    // The destination may be an operand: vadd.f64 d0, d0, d1 is
    // (0xee30, 0x0b01) and vdiv.f64 d0, d0, d1 is (0xee80, 0x0b01).
    let run64_alias = |hw1: u16, hw2: u16, seed: u32, a: u64, b: u64| -> (u64, u32) {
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
            vm.get_reg(0) & FLAGS,
        )
    };
    assert_eq!(
        run64_alias(0xee30, 0x0b01, DN, qnan64, one64),
        (DEF_NAN64, 0)
    );
    assert_eq!(
        run64_alias(0xee80, 0x0b01, DN, one64, 0),
        (inf64, DZC)
    );

    // Multiply-accumulate, f32: vmla/vmls/vnmla/vnmls.f32 s7, s0, s1 are
    // (0xee40, 0x3a20), (0xee40, 0x3a60), (0xee50, 0x3a60), (0xee50, 0x3a20).
    let run32_acc =
        |hw1: u16, hw2: u16, seed: u32, acc: u32, a: u32, b: u32| -> (u32, u32, u32, u32) {
            let code: Vec<u8> = [0xeee1u16, 0x1a10, hw1, hw2, 0xeef1, 0x0a10, 0x4770]
                .iter()
                .flat_map(|h| h.to_le_bytes())
                .collect();
            let abi = HostAbi::default();
            let mut vm = Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi)
                .expect("build vm");
            vm.set_reg(1, seed);
            vm.set_s(7, f32::from_bits(acc));
            vm.set_s(0, f32::from_bits(a));
            vm.set_s(1, f32::from_bits(b));
            vm.call(BASE).expect("run");
            (
                vm.get_s_bits(7),
                vm.get_reg(0) & FLAGS,
                vm.get_s_bits(0),
                vm.get_s_bits(1),
            )
        };
    // A NaN in any of the three operands gives the default NaN.
    assert_eq!(
        run32_acc(0xee40, 0x3a20, DN, qnan, one, one),
        (DEF_NAN32, 0, one, one)
    );
    assert_eq!(
        run32_acc(0xee40, 0x3a20, DN, one, qnan, one),
        (DEF_NAN32, 0, qnan, one)
    );
    assert_eq!(
        run32_acc(0xee40, 0x3a20, DN, one, one, qnan),
        (DEF_NAN32, 0, one, qnan)
    );
    assert_eq!(
        run32_acc(0xee40, 0x3a20, DN, snan, one, one),
        (DEF_NAN32, IOC, one, one)
    );
    assert_eq!(
        run32_acc(0xee40, 0x3a20, DN, one, snan, one),
        (DEF_NAN32, IOC, snan, one)
    );
    assert_eq!(
        run32_acc(0xee40, 0x3a20, DN, one, one, snan),
        (DEF_NAN32, IOC, one, snan)
    );
    // An invalid product (0 * inf) and an invalid accumulate step
    // (infinite accumulator against an opposite-sign infinite product)
    // both give the default NaN with IOC.
    assert_eq!(
        run32_acc(0xee40, 0x3a20, DN, one, 0, inf),
        (DEF_NAN32, IOC, 0, inf)
    );
    assert_eq!(
        run32_acc(0xee40, 0x3a20, DN, inf, ninf, one),
        (DEF_NAN32, IOC, ninf, one)
    );
    assert_eq!(
        run32_acc(0xee40, 0x3a60, DN, inf, inf, one),
        (DEF_NAN32, IOC, inf, one)
    );
    // A same-sign infinite accumulate is an infinity. An infinite
    // product from an infinite operand is not overflow, so no OFC/IXC;
    // a finite product overflowing to infinity raises OFC|IXC.
    assert_eq!(
        run32_acc(0xee40, 0x3a20, DN, inf, one, inf),
        (inf, 0, one, inf)
    );
    assert_eq!(
        run32_acc(0xee40, 0x3a20, DN, inf, f32::MAX.to_bits(), two),
        (inf, OFC | IXC, f32::MAX.to_bits(), two)
    );
    assert_eq!(
        run32_acc(0xee40, 0x3a20, DN, one, f32::MAX.to_bits(), two),
        (inf, OFC | IXC, f32::MAX.to_bits(), two)
    );
    assert_eq!(
        run32_acc(0xee40, 0x3a20, DN, one, one, one),
        (two, 0, one, one)
    );
    assert_eq!(
        run32_acc(0xee40, 0x3a60, DN, one, one, one),
        (0, 0, one, one)
    );
    assert_eq!(
        run32_acc(0xee50, 0x3a20, DN, one, one, one),
        (0, 0, one, one)
    );
    assert_eq!(
        run32_acc(0xee50, 0x3a60, DN, one, one, one),
        (0xC000_0000, 0, one, one)
    );
    // DN=0 control: a NaN accumulator gives a NaN with no flags.
    assert!(is_nan32(run32_acc(0xee40, 0x3a20, 0, qnan, one, one).0));
    // FZ interaction: a flushed subnormal accumulator or product operand
    // keeps the sum finite, and a tiny product still flushes with UFC.
    assert_eq!(
        run32_acc(0xee40, 0x3a20, DN | FZ, 1, one, one),
        (one, IDC, one, one)
    );
    assert_eq!(
        run32_acc(0xee40, 0x3a20, DN | FZ, one, 1, inf),
        (DEF_NAN32, IOC | IDC, 1, inf)
    );
    assert_eq!(
        run32_acc(0xee40, 0x3a20, DN | FZ, 0, min_normal, 0.5f32.to_bits()),
        (0, UFC, min_normal, 0.5f32.to_bits())
    );
    // The destination may be an operand: vmla.f32 s0, s0, s1 is
    // (0xee00, 0x0a20): the accumulator is also a product operand, so a
    // NaN there poisons both steps and the default NaN lands in s0.
    assert_eq!(
        run32_alias(0xee00, 0x0a20, DN, qnan, one),
        (DEF_NAN32, one, 0)
    );

    // Multiply-accumulate, f64: vmla/vmls/vnmla/vnmls.f64 d2, d0, d1 are
    // (0xee00, 0x2b01), (0xee00, 0x2b41), (0xee10, 0x2b41), (0xee10, 0x2b01).
    let run64_acc =
        |hw1: u16, hw2: u16, seed: u32, acc: u64, a: u64, b: u64| -> (u64, u32) {
            let code: Vec<u8> = [0xeee1u16, 0x1a10, hw1, hw2, 0xeef1, 0x0a10, 0x4770]
                .iter()
                .flat_map(|h| h.to_le_bytes())
                .collect();
            let abi = HostAbi::default();
            let mut vm = Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi)
                .expect("build vm");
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
        run64_acc(0xee00, 0x2b01, DN, qnan64, one64, one64),
        (DEF_NAN64, 0)
    );
    assert_eq!(
        run64_acc(0xee00, 0x2b01, DN, one64, qnan64, one64),
        (DEF_NAN64, 0)
    );
    assert_eq!(
        run64_acc(0xee00, 0x2b01, DN, snan64, one64, one64),
        (DEF_NAN64, IOC)
    );
    assert_eq!(
        run64_acc(0xee00, 0x2b01, DN, one64, 0, inf64),
        (DEF_NAN64, IOC)
    );
    assert_eq!(
        run64_acc(0xee00, 0x2b01, DN, inf64, ninf64, one64),
        (DEF_NAN64, IOC)
    );
    assert_eq!(
        run64_acc(0xee00, 0x2b41, DN, inf64, inf64, one64),
        (DEF_NAN64, IOC)
    );
    assert_eq!(
        run64_acc(0xee00, 0x2b01, DN, one64, one64, one64),
        (two64, 0)
    );
    assert_eq!(
        run64_acc(0xee10, 0x2b41, DN, one64, one64, one64),
        (0xc000_0000_0000_0000, 0)
    );
    assert!(is_nan64(run64_acc(0xee00, 0x2b01, 0, qnan64, one64, one64).0));
    assert_eq!(
        run64_acc(0xee00, 0x2b01, DN | FZ, 1, one64, one64),
        (one64, IDC)
    );
    assert_eq!(
        run64_acc(0xee00, 0x2b01, DN | FZ, 0, min_normal64, 0.5f64.to_bits()),
        (0, UFC)
    );
    // The destination may be an operand: vmla.f64 d0, d0, d1 is
    // (0xee00, 0x0b01).
    assert_eq!(
        run64_alias(0xee00, 0x0b01, DN, qnan64, one64),
        (DEF_NAN64, 0)
    );
}

#[test]
#[ignore = "Dynarmic FPSCR/FTZ semantics diverge from the retired transpiler"]
fn fpscr_default_nan_convert() {
    const IOC: u32 = 1;
    const OFC: u32 = 1 << 2;
    const UFC: u32 = 1 << 3;
    const IXC: u32 = 1 << 4;
    const IDC: u32 = 1 << 7;
    const DN: u32 = 1 << 25;
    const FZ: u32 = 1 << 24;
    const FLAGS: u32 = IOC | OFC | UFC | IXC | IDC;
    const N_FLAG: u32 = 1 << 31;
    const Z_FLAG: u32 = 1 << 30;
    const C_FLAG: u32 = 1 << 29;
    const V_FLAG: u32 = 1 << 28;
    const CMP_FLAGS: u32 = N_FLAG | Z_FLAG | C_FLAG | V_FLAG | IOC;
    const DEF_NAN32: u32 = 0x7fc0_0000;
    // Run `vmsr fpscr, r1` (seed), one f32-source conversion writing s7,
    // `vmrs r0, fpscr`. Returns (s7 bits, fpscr, s0 bits).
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
    // Compare with a seed: `vmsr fpscr, r1`, one vcmp/vcmpe, `vmrs r0,
    // fpscr`; returns the full FPSCR so the DN bit itself is visible.
    let run_cmp = |hw1: u16, hw2: u16, seed: u32, a: u32, b: u32| -> u32 {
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
        vm.get_reg(0)
    };
    let run_cmp64 = |hw2: u16, seed: u32, a: u64, b: u64| -> u32 {
        let code: Vec<u8> = [0xeee1u16, 0x1a10, 0xeeb4, hw2, 0xeef1, 0x0a10, 0x4770]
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
        vm.get_reg(0)
    };
    // Half-precision result: the low 16 bits of s7.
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
    let one = 1.0f32.to_bits();
    let two = 2.0f32.to_bits();
    let one64 = 1.0f64.to_bits();
    let inf = f32::INFINITY.to_bits();
    let inf64 = f64::INFINITY.to_bits();
    let qnan = 0x7fc0_0001u32;
    let qnan_all = 0x7fff_ffffu32;
    let qnan_neg = 0xffc0_0001u32;
    let qnan_hipay = 0x7fe0_0000u32;
    let snan = 0x7f80_0001u32;
    let snan_big = 0x7fbfffffu32;
    let snan_neg = 0xff80_0001u32;
    let qnan64 = 0x7ff8_0000_0000_0001u64;
    let qnan64_all = 0x7fff_ffff_ffff_ffffu64;
    let qnan64_neg = 0xfff8_0000_0000_0001u64;
    let qnan64_hipay = 0x7ffc_0000_0000_0000u64;
    let qnan64_midpay = 0x7ff8_0000_0000_0000u64 | (1 << 40);
    let snan64 = 0x7ff0_0000_0000_0001u64;
    let snan64_big = 0x7ff7_ffff_ffff_ffffu64;
    let snan64_neg = 0xfff0_0000_0000_0001u64;

    // Widening: vcvt.f64.f32 d2, s0 (0xeeb7, 0x2ac0). Under DN a NaN
    // input gives the default NaN 0x7FF8000000000000 whatever its sign
    // or payload; a signaling NaN also raises IOC. Non-NaN values are
    // untouched by DN.
    assert_eq!(
        run32to64(0xeeb7, 0x2ac0, DN, qnan),
        (0, 0x7ff8_0000, 0, qnan)
    );
    assert_eq!(
        run32to64(0xeeb7, 0x2ac0, DN, qnan_all),
        (0, 0x7ff8_0000, 0, qnan_all)
    );
    assert_eq!(
        run32to64(0xeeb7, 0x2ac0, DN, qnan_neg),
        (0, 0x7ff8_0000, 0, qnan_neg)
    );
    assert_eq!(
        run32to64(0xeeb7, 0x2ac0, DN, qnan_hipay),
        (0, 0x7ff8_0000, 0, qnan_hipay)
    );
    assert_eq!(
        run32to64(0xeeb7, 0x2ac0, DN, snan),
        (0, 0x7ff8_0000, IOC, snan)
    );
    assert_eq!(
        run32to64(0xeeb7, 0x2ac0, DN, snan_big),
        (0, 0x7ff8_0000, IOC, snan_big)
    );
    assert_eq!(
        run32to64(0xeeb7, 0x2ac0, DN, snan_neg),
        (0, 0x7ff8_0000, IOC, snan_neg)
    );
    assert_eq!(
        run32to64(0xeeb7, 0x2ac0, DN, inf),
        (0, 0x7ff0_0000, 0, inf)
    );
    assert_eq!(
        run32to64(0xeeb7, 0x2ac0, DN, 0xff80_0000),
        (0, 0xfff0_0000, 0, 0xff80_0000)
    );
    assert_eq!(run32to64(0xeeb7, 0x2ac0, DN, one), (0, 0x3ff0_0000, 0, one));
    assert_eq!(
        run32to64(0xeeb7, 0x2ac0, DN, 0x8000_0000),
        (0, 0x8000_0000, 0, 0x8000_0000)
    );
    // DN=0 controls: the widened NaN keeps its sign and payload
    // (FPSingleToDouble: sign : exp : 1 : operand<21:0> : Zeros(29)),
    // with the same flags.
    assert_eq!(
        run32to64(0xeeb7, 0x2ac0, 0, qnan),
        (0x2000_0000, 0x7ff8_0000, 0, qnan)
    );
    assert_eq!(
        run32to64(0xeeb7, 0x2ac0, 0, qnan_all),
        (0xe000_0000, 0x7fff_ffff, 0, qnan_all)
    );
    assert_eq!(
        run32to64(0xeeb7, 0x2ac0, 0, qnan_neg),
        (0x2000_0000, 0xfff8_0000, 0, qnan_neg)
    );
    assert_eq!(
        run32to64(0xeeb7, 0x2ac0, 0, qnan_hipay),
        (0, 0x7ffc_0000, 0, qnan_hipay)
    );
    assert_eq!(
        run32to64(0xeeb7, 0x2ac0, 0, snan),
        (0x2000_0000, 0x7ff8_0000, IOC, snan)
    );
    // FZ interaction: a flushed subnormal widens to a signed zero with
    // IDC and never becomes a NaN; a NaN input is not subnormal, so DN
    // still canonicalizes it at FZ=1.
    assert_eq!(
        run32to64(0xeeb7, 0x2ac0, DN | FZ, 1),
        (0, 0, IDC, 1)
    );
    assert_eq!(
        run32to64(0xeeb7, 0x2ac0, DN | FZ, qnan),
        (0, 0x7ff8_0000, 0, qnan)
    );
    assert_eq!(
        run32to64(0xeeb7, 0x2ac0, DN | FZ, snan),
        (0, 0x7ff8_0000, IOC, snan)
    );
    // The destination may be the source: vcvt.f64.f32 d0, s0 is
    // (0xeeb7, 0x0ac0) and d0, s1 is (0xeeb7, 0x0ae0); the source is a
    // half of the destination double, so the default NaN lands in d0.
    assert_eq!(
        run64a(0xeeb7, 0x0ac0, DN, qnan, 0),
        (0, 0x7ff8_0000, 0)
    );
    assert_eq!(
        run64a(0xeeb7, 0x0ae0, DN, 0, qnan),
        (0, 0x7ff8_0000, 0)
    );
    // The DN bit itself survives the conversion: widening 1.0 is exact,
    // so the raw FPSCR after it is exactly the vmsr seed.
    let code: Vec<u8> = [0xeee1u16, 0x1a10, 0xeeb7, 0x2ac0, 0xeef1, 0x0a10, 0x4770]
        .iter()
        .flat_map(|h| h.to_le_bytes())
        .collect();
    let abi = HostAbi::default();
    let mut vm =
        Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
    vm.set_reg(1, DN);
    vm.set_s(0, f32::from_bits(one));
    vm.call(BASE).expect("run");
    assert_eq!(vm.get_s_bits(4), 0);
    assert_eq!(vm.get_s_bits(5), 0x3ff0_0000);
    assert_eq!(vm.get_reg(0), DN);

    // Narrowing: vcvt.f32.f64 s7, d0 (0xeef7, 0x3bc0). Under DN a NaN
    // input gives the default NaN 0x7FC00000 whatever its sign or
    // payload; a signaling NaN also raises IOC.
    assert_eq!(
        run64(0xeef7, 0x3bc0, DN, qnan64),
        (DEF_NAN32, 0, 1, 0x7ff8_0000)
    );
    assert_eq!(
        run64(0xeef7, 0x3bc0, DN, qnan64_all),
        (DEF_NAN32, 0, 0xffff_ffff, 0x7fff_ffff)
    );
    assert_eq!(
        run64(0xeef7, 0x3bc0, DN, qnan64_neg),
        (DEF_NAN32, 0, 1, 0xfff8_0000)
    );
    assert_eq!(
        run64(0xeef7, 0x3bc0, DN, qnan64_hipay),
        (DEF_NAN32, 0, 0, 0x7ffc_0000)
    );
    assert_eq!(
        run64(0xeef7, 0x3bc0, DN, qnan64_midpay),
        (DEF_NAN32, 0, 0, 0x7ff8_0100)
    );
    assert_eq!(
        run64(0xeef7, 0x3bc0, DN, snan64),
        (DEF_NAN32, IOC, 1, 0x7ff0_0000)
    );
    assert_eq!(
        run64(0xeef7, 0x3bc0, DN, snan64_big),
        (DEF_NAN32, IOC, 0xffff_ffff, 0x7ff7_ffff)
    );
    assert_eq!(
        run64(0xeef7, 0x3bc0, DN, snan64_neg),
        (DEF_NAN32, IOC, 1, 0xfff0_0000)
    );
    assert_eq!(
        run64(0xeef7, 0x3bc0, DN, inf64),
        (inf, 0, 0, 0x7ff0_0000)
    );
    assert_eq!(
        run64(0xeef7, 0x3bc0, DN, one64),
        (one, 0, 0, 0x3ff0_0000)
    );
    assert_eq!(
        run64(0xeef7, 0x3bc0, DN, 1.1f64.to_bits()),
        (1.1f32.to_bits(), IXC, 0x9999_999a, 0x3ff1_9999)
    );
    assert_eq!(
        run64(0xeef7, 0x3bc0, DN, 1.5f64.to_bits()),
        (1.5f32.to_bits(), 0, 0, 0x3ff8_0000)
    );
    assert_eq!(
        run64(0xeef7, 0x3bc0, DN, 1e300f64.to_bits()),
        (inf, OFC | IXC, 0x8800_759c, 0x7e37_e43c)
    );
    // DN=0 controls: the narrowed NaN keeps its sign and the top of
    // its payload (FPDoubleToSingle: sign : exp : 1 : operand<50:29>),
    // with the same flags.
    assert_eq!(
        run64(0xeef7, 0x3bc0, 0, qnan64_hipay),
        (0x7fe0_0000, 0, 0, 0x7ffc_0000)
    );
    assert_eq!(
        run64(0xeef7, 0x3bc0, 0, qnan64_all),
        (0x7fff_ffff, 0, 0xffff_ffff, 0x7fff_ffff)
    );
    assert_eq!(
        run64(0xeef7, 0x3bc0, 0, qnan64_neg),
        (0xffc0_0000, 0, 1, 0xfff8_0000)
    );
    assert_eq!(
        run64(0xeef7, 0x3bc0, 0, snan64_big),
        (0x7fff_ffff, IOC, 0xffff_ffff, 0x7ff7_ffff)
    );
    assert_eq!(
        run64(0xeef7, 0x3bc0, 0, qnan64),
        (DEF_NAN32, 0, 1, 0x7ff8_0000)
    );
    // FZ interaction: a flushed subnormal input demotes to a signed
    // zero with IDC; a tiny result still flushes with UFC; a NaN input
    // is not subnormal, so DN still canonicalizes it at FZ=1.
    assert_eq!(
        run64(0xeef7, 0x3bc0, DN | FZ, 1),
        (0, IDC, 1, 0)
    );
    assert_eq!(
        run64(0xeef7, 0x3bc0, DN | FZ, (2f64.powi(-127)).to_bits()),
        (0, UFC, 0, 0x3800_0000)
    );
    assert_eq!(
        run64(0xeef7, 0x3bc0, DN | FZ, 1e-50f64.to_bits()),
        (0, UFC, 0x4ad4_b81f, 0x358d_ee7a)
    );
    assert_eq!(
        run64(0xeef7, 0x3bc0, DN | FZ, qnan64),
        (DEF_NAN32, 0, 1, 0x7ff8_0000)
    );
    assert_eq!(
        run64(0xeef7, 0x3bc0, DN | FZ, snan64),
        (DEF_NAN32, IOC, 1, 0x7ff0_0000)
    );
    assert_eq!(
        run64(0xeef7, 0x3bc0, 0, 1e-50f64.to_bits()),
        (0, UFC | IXC, 0x4ad4_b81f, 0x358d_ee7a)
    );
    let below_min = (f32::MIN_POSITIVE as f64) * (1.0 - f64::EPSILON);
    assert_eq!(
        run64(0xeef7, 0x3bc0, DN, below_min.to_bits()),
        (0x0080_0000, UFC | IXC, 0xffff_fffe, 0x380f_ffff)
    );
    // The destination may be a half of the source: vcvt.f32.f64 s0, d0
    // is (0xeeb7, 0x0bc0) and s1, d0 is (0xeef7, 0x0bc0); the default
    // NaN lands in the destination half and the other half keeps its
    // bits. (The FZ probe's comment next to its s1 case misspells the
    // second halfword as 0x0b80; that encoding writes neither half.
    // Its code uses 0x0bc0.)
    assert_eq!(
        run64a(0xeeb7, 0x0bc0, DN, 1, 0x7ff8_0000),
        (DEF_NAN32, 0x7ff8_0000, 0)
    );
    assert_eq!(
        run64a(0xeef7, 0x0bc0, DN, 1, 0x7ff8_0000),
        (1, DEF_NAN32, 0)
    );

    // Float->int: DN must NOT change anything. FPToFixed never reads
    // DN: a NaN input raises IOC and yields 0 under DN=0 and DN=1,
    // and every other case agrees exactly too.
    // vcvt.s32.f32 s7, s0 (0xeefd, 0x3ac0).
    assert_eq!(run32(0xeefd, 0x3ac0, DN, 0x7fc0_0000), (0, IOC, 0x7fc0_0000));
    assert_eq!(run32(0xeefd, 0x3ac0, 0, 0x7fc0_0000), (0, IOC, 0x7fc0_0000));
    assert_eq!(run32(0xeefd, 0x3ac0, DN, snan), (0, IOC, snan));
    assert_eq!(run32(0xeefd, 0x3ac0, 0, snan), (0, IOC, snan));
    assert_eq!(run32(0xeefd, 0x3ac0, DN, 0xffc0_0000), (0, IOC, 0xffc0_0000));
    assert_eq!(run32(0xeefd, 0x3ac0, DN, inf), (0x7fff_ffff, IOC, inf));
    assert_eq!(
        run32(0xeefd, 0x3ac0, DN, 1.5f32.to_bits()),
        (1, IXC, 1.5f32.to_bits())
    );
    assert_eq!(
        run32(0xeefd, 0x3ac0, DN, 2_147_483_648.0f32.to_bits()),
        (0x7fff_ffff, IOC, 2_147_483_648.0f32.to_bits())
    );
    // vcvt.u32.f32 s7, s0 (0xeefc, 0x3ac0).
    assert_eq!(run32(0xeefc, 0x3ac0, DN, 0x7fc0_0000), (0, IOC, 0x7fc0_0000));
    assert_eq!(run32(0xeefc, 0x3ac0, 0, 0x7fc0_0000), (0, IOC, 0x7fc0_0000));
    assert_eq!(run32(0xeefc, 0x3ac0, DN, snan), (0, IOC, snan));
    assert_eq!(run32(0xeefc, 0x3ac0, DN, (-1.0f32).to_bits()), (0, IOC, (-1.0f32).to_bits()));
    assert_eq!(
        run32(0xeefc, 0x3ac0, DN, 4_294_967_296.0f32.to_bits()),
        (0xffff_ffff, IOC, 4_294_967_296.0f32.to_bits())
    );
    // vcvtr.s32.f32 s7, s0 (0xeefd, 0x3a40) and vcvtr.u32.f32
    // (0xeefc, 0x3a40): rounding mode does not change the NaN rule.
    assert_eq!(run32(0xeefd, 0x3a40, DN, 0x7fc0_0000), (0, IOC, 0x7fc0_0000));
    assert_eq!(run32(0xeefd, 0x3a40, 0, 0x7fc0_0000), (0, IOC, 0x7fc0_0000));
    assert_eq!(run32(0xeefd, 0x3a40, DN, snan), (0, IOC, snan));
    assert_eq!(run32(0xeefc, 0x3a40, DN, snan), (0, IOC, snan));
    assert_eq!(run32(0xeefd, 0x3a40, DN, inf), (0x7fff_ffff, IOC, inf));
    // vcvt.s32.f64 s7, d0 (0xeefd, 0x3bc0) and vcvt.u32.f64
    // (0xeefc, 0x3bc0).
    assert_eq!(
        run64(0xeefd, 0x3bc0, DN, qnan64),
        (0, IOC, 1, 0x7ff8_0000)
    );
    assert_eq!(
        run64(0xeefd, 0x3bc0, 0, qnan64),
        (0, IOC, 1, 0x7ff8_0000)
    );
    assert_eq!(
        run64(0xeefd, 0x3bc0, DN, snan64),
        (0, IOC, 1, 0x7ff0_0000)
    );
    assert_eq!(
        run64(0xeefc, 0x3bc0, DN, qnan64),
        (0, IOC, 1, 0x7ff8_0000)
    );
    assert_eq!(
        run64(0xeefc, 0x3bc0, DN, (-1.0f64).to_bits()),
        (0, IOC, 0, 0xbff0_0000)
    );
    assert_eq!(
        run64(0xeefd, 0x3bc0, DN, 1.5f64.to_bits()),
        (1, IXC, 0, 0x3ff8_0000)
    );
    // vcvtr.s32.f64 s7, d0 (0xeefd, 0x3b40).
    assert_eq!(
        run64(0xeefd, 0x3b40, DN, qnan64),
        (0, IOC, 1, 0x7ff8_0000)
    );
    assert_eq!(
        run64(0xeefd, 0x3b40, 0, qnan64),
        (0, IOC, 1, 0x7ff8_0000)
    );

    // Int->float: no NaN can ever be produced, so DN changes nothing.
    // vcvt.f32.s32 s7, s0 (0xeef8, 0x3ac0) and vcvt.f32.u32
    // (0xeef8, 0x3a40).
    assert_eq!(
        run32(0xeef8, 0x3ac0, DN, 16_777_217),
        (16_777_216.0f32.to_bits(), IXC, 16_777_217)
    );
    assert_eq!(run32(0xeef8, 0x3ac0, DN, 1), (one, 0, 1));
    assert_eq!(
        run32(0xeef8, 0x3a40, DN, u32::MAX),
        (4_294_967_296.0f32.to_bits(), IXC, u32::MAX)
    );
    // vcvt.f64.s32 d2, s0 (0xeeb8, 0x2bc0) and vcvt.f64.u32
    // (0xeeb8, 0x2b40).
    assert_eq!(runint64(0xeeb8, 0x2bc0, DN, 3), (0, 0x4008_0000, 0));
    assert_eq!(
        runint64(0xeeb8, 0x2bc0, DN, (-2i32) as u32),
        (0, 0xc000_0000, 0)
    );
    assert_eq!(
        runint64(0xeeb8, 0x2b40, DN, u32::MAX),
        (0xffe0_0000, 0x41ef_ffff, 0)
    );

    // Compares: DN provably has no effect. FPCompare reads only the
    // operand classes and the signaling flag: a NaN operand is
    // unordered (N=0,Z=0,C=1,V=1) and raises IOC iff it is signaling
    // or the compare is signaling (vcmpe). The same flags come back
    // under DN=0 and DN=1, and the DN bit itself survives in the
    // FPSCR readback.
    // vcmp.f32 s0, s1 (0xeeb4, 0x0a60).
    assert_eq!(
        run_cmp(0xeeb4, 0x0a60, DN, 0x7fc0_0000, one) & CMP_FLAGS,
        C_FLAG | V_FLAG
    );
    assert_eq!(
        run_cmp(0xeeb4, 0x0a60, 0, 0x7fc0_0000, one) & CMP_FLAGS,
        C_FLAG | V_FLAG
    );
    assert_eq!(
        run_cmp(0xeeb4, 0x0a60, DN, snan, one) & CMP_FLAGS,
        C_FLAG | V_FLAG | IOC
    );
    assert_eq!(
        run_cmp(0xeeb4, 0x0a60, 0, snan, one) & CMP_FLAGS,
        C_FLAG | V_FLAG | IOC
    );
    assert_eq!(
        run_cmp(0xeeb4, 0x0a60, DN, one, 0x7fc0_0000) & CMP_FLAGS,
        C_FLAG | V_FLAG
    );
    assert_eq!(
        run_cmp(0xeeb4, 0x0a60, DN, one, one) & CMP_FLAGS,
        Z_FLAG | C_FLAG
    );
    assert_eq!(
        run_cmp(0xeeb4, 0x0a60, DN, one, two) & CMP_FLAGS,
        N_FLAG
    );
    assert_eq!(
        run_cmp(0xeeb4, 0x0a60, DN, two, one) & CMP_FLAGS,
        C_FLAG
    );
    // vcmpe.f32 s0, s1 (0xeeb4, 0x0ae0): either NaN kind signals.
    assert_eq!(
        run_cmp(0xeeb4, 0x0ae0, DN, 0x7fc0_0000, one) & CMP_FLAGS,
        C_FLAG | V_FLAG | IOC
    );
    assert_eq!(
        run_cmp(0xeeb4, 0x0ae0, 0, 0x7fc0_0000, one) & CMP_FLAGS,
        C_FLAG | V_FLAG | IOC
    );
    assert_eq!(
        run_cmp(0xeeb4, 0x0ae0, DN, one, one) & CMP_FLAGS,
        Z_FLAG | C_FLAG
    );
    // vcmp.f32 s0, #0 (0xeeb5, 0x0a40) and vcmpe.f32 s0, #0
    // (0xeeb5, 0x0ac0).
    assert_eq!(
        run_cmp(0xeeb5, 0x0a40, DN, 0x7fc0_0000, 0) & CMP_FLAGS,
        C_FLAG | V_FLAG
    );
    assert_eq!(
        run_cmp(0xeeb5, 0x0a40, 0, 0x7fc0_0000, 0) & CMP_FLAGS,
        C_FLAG | V_FLAG
    );
    assert_eq!(
        run_cmp(0xeeb5, 0x0a40, DN, snan | 0x8000_0000, 0) & CMP_FLAGS,
        C_FLAG | V_FLAG | IOC
    );
    assert_eq!(
        run_cmp(0xeeb5, 0x0ac0, DN, 0x7fc0_0000, 0) & CMP_FLAGS,
        C_FLAG | V_FLAG | IOC
    );
    assert_eq!(
        run_cmp(0xeeb5, 0x0ac0, 0, 0x7fc0_0000, 0) & CMP_FLAGS,
        C_FLAG | V_FLAG | IOC
    );
    // vcmp.f64 d0, d1 (0xeeb4, 0x0b41) and vcmpe.f64 (0xeeb4, 0x0bc1).
    assert_eq!(
        run_cmp64(0x0b41, DN, 0x7ff8_0000_0000_0000, one64) & CMP_FLAGS,
        C_FLAG | V_FLAG
    );
    assert_eq!(
        run_cmp64(0x0b41, 0, 0x7ff8_0000_0000_0000, one64) & CMP_FLAGS,
        C_FLAG | V_FLAG
    );
    assert_eq!(
        run_cmp64(0x0b41, DN, snan64, one64) & CMP_FLAGS,
        C_FLAG | V_FLAG | IOC
    );
    assert_eq!(
        run_cmp64(0x0b41, 0, snan64, one64) & CMP_FLAGS,
        C_FLAG | V_FLAG | IOC
    );
    assert_eq!(
        run_cmp64(0x0bc1, DN, 0x7ff8_0000_0000_0000, one64) & CMP_FLAGS,
        C_FLAG | V_FLAG | IOC
    );
    assert_eq!(
        run_cmp64(0x0bc1, 0, 0x7ff8_0000_0000_0000, one64) & CMP_FLAGS,
        C_FLAG | V_FLAG | IOC
    );
    assert_eq!(
        run_cmp64(0x0b41, DN, one64, one64) & CMP_FLAGS,
        Z_FLAG | C_FLAG
    );
    // The full FPSCR after a vcmp of a quiet NaN under DN is exactly
    // DN | C | V: the DN bit survives and no cumulative flag is set.
    assert_eq!(run_cmp(0xeeb4, 0x0a60, DN, 0x7fc0_0000, one), DN | C_FLAG | V_FLAG);
    assert_eq!(
        run_cmp(0xeeb4, 0x0ae0, DN, 0x7fc0_0000, one),
        DN | C_FLAG | V_FLAG | IOC
    );

    // Half-precision conversions: FPHalfToSingle / FPSingleToHalf
    // (DDI0406C A2-90/91) test fpscr_val<25>, so under DN=1 a NaN input
    // gives the default NaN (f32 0x7FC00000, f16 0x7E00), and a
    // signaling NaN input raises IOC in either direction, DN or not.
    // Under DN=0 the f16->f32 arm propagates a quiet NaN exactly
    // (sign : exp : 1 : operand<8:0> : Zeros(13)) and quiets a
    // signaling one (0x7C01 -> 0x7FC02000, not the 0x7F802000 the raw
    // multiply gives). The f32->f16 arm propagates the NaN payload
    // under DN=0 (sign : '11111' : '1' : operand<21:13>, so
    // 0x7FFFFFFF -> 0x7FFF).
    // vcvtb.f32.f16 s7, s0 (0xeef2, 0x3a40): the half is the low 16
    // bits of s0.
    assert_eq!(run32(0xeef2, 0x3a40, DN, 0x7e00), (DEF_NAN32, 0, 0x7e00));
    assert_eq!(run32(0xeef2, 0x3a40, 0, 0x7e00), (DEF_NAN32, 0, 0x7e00));
    assert_eq!(run32(0xeef2, 0x3a40, DN, 0x7c00), (inf, 0, 0x7c00));
    assert_eq!(run32(0xeef2, 0x3a40, DN, 0x0001), (0x3380_0000, 0, 0x0001));
    assert_eq!(run32(0xeef2, 0x3a40, DN, 0x3c00), (one, 0, 0x3c00));
    assert_eq!(run32(0xeef2, 0x3a40, DN, 0x7e01), (DEF_NAN32, 0, 0x7e01));
    assert_eq!(run32(0xeef2, 0x3a40, 0, 0x7e01), (0x7fc0_2000, 0, 0x7e01));
    assert_eq!(run32(0xeef2, 0x3a40, DN, 0x7fff), (DEF_NAN32, 0, 0x7fff));
    assert_eq!(run32(0xeef2, 0x3a40, 0, 0x7fff), (0x7fff_e000, 0, 0x7fff));
    assert_eq!(run32(0xeef2, 0x3a40, DN, 0xfe01), (DEF_NAN32, 0, 0xfe01));
    assert_eq!(run32(0xeef2, 0x3a40, 0, 0xfe01), (0xffc0_2000, 0, 0xfe01));
    // A signaling half NaN widens to the quieted NaN with IOC, and to
    // the default NaN with IOC under DN.
    assert_eq!(run32(0xeef2, 0x3a40, DN, 0x7c01), (DEF_NAN32, IOC, 0x7c01));
    assert_eq!(run32(0xeef2, 0x3a40, 0, 0x7c01), (0x7fc0_2000, IOC, 0x7c01));
    assert_eq!(run32(0xeef2, 0x3a40, DN, 0xfc01), (DEF_NAN32, IOC, 0xfc01));
    assert_eq!(run32(0xeef2, 0x3a40, 0, 0xfc01), (0xffc0_2000, IOC, 0xfc01));
    // vcvtb.f16.f32 s7, s0 (0xeef3, 0x3a40): the half lands in the low
    // 16 bits of s7. Under DN a NaN input gives the default half NaN
    // 0x7E00 whatever its sign or payload; a signaling NaN also
    // raises IOC. Under DN=0 the NaN payload propagates instead.
    assert_eq!(half32(0xeef3, 0x3a40, DN, 0x7fc0_0000), (0x7e00, 0));
    assert_eq!(half32(0xeef3, 0x3a40, 0, 0x7fc0_0000), (0x7e00, 0));
    assert_eq!(half32(0xeef3, 0x3a40, DN, qnan), (0x7e00, 0));
    assert_eq!(half32(0xeef3, 0x3a40, 0, qnan), (0x7e00, 0));
    assert_eq!(half32(0xeef3, 0x3a40, DN, qnan_all), (0x7e00, 0));
    assert_eq!(half32(0xeef3, 0x3a40, 0, qnan_all), (0x7fff, 0));
    assert_eq!(half32(0xeef3, 0x3a40, DN, snan), (0x7e00, IOC));
    assert_eq!(half32(0xeef3, 0x3a40, 0, snan), (0x7e00, IOC));
    assert_eq!(half32(0xeef3, 0x3a40, DN, snan_big), (0x7e00, IOC));
    assert_eq!(half32(0xeef3, 0x3a40, 0, snan_big), (0x7fff, IOC));
    assert_eq!(half32(0xeef3, 0x3a40, DN, qnan_neg), (0x7e00, 0));
    assert_eq!(half32(0xeef3, 0x3a40, 0, qnan_neg), (0xfe00, 0));
    assert_eq!(half32(0xeef3, 0x3a40, DN, snan_neg), (0x7e00, IOC));
    assert_eq!(half32(0xeef3, 0x3a40, 0, snan_neg), (0xfe00, IOC));
    assert_eq!(
        half32(0xeef3, 0x3a40, DN, (2f32.powi(-24)).to_bits()),
        (0x0001, 0)
    );
}

#[test]
#[ignore = "Dynarmic FPSCR/FTZ semantics diverge from the retired transpiler"]
fn fpscr_default_nan_half() {
    // FPSCR.DN (bit 25) and signaling-NaN handling for the scalar
    // half-precision conversions, DDI0406C A2-90/91 (FPHalfToSingle /
    // FPSingleToHalf). Every expectation was pre-computed with exact bit
    // arithmetic (see stage2-fpscr-dnhalf-sim.py): the widening arm was
    // checked exhaustively over all 65536 halves at both DN values.
    const IOC: u32 = 1;
    const DN: u32 = 1 << 25;
    const FZ: u32 = 1 << 24;
    const FLAGS: u32 = IOC | (1 << 2) | (1 << 3) | (1 << 4) | (1 << 7);
    const DEF_NAN32: u32 = 0x7fc0_0000;
    const DEF_NAN16: u32 = 0x7e00;
    // Run `vmsr fpscr, r1`, one half conversion writing s7, `vmrs r0,
    // fpscr`. Returns (s7 bits, fpscr, s0 bits).
    let run_wide = |hw1: u16, hw2: u16, seed: u32, a: u32| -> (u32, u32, u32) {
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
    // Narrowing to the low half of s7: (s7 low half, fpscr).
    let run_narrow = |hw1: u16, hw2: u16, seed: u32, a: u32| -> (u32, u32) {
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
    // Narrowing to the TOP half of s7 with s7 preset: (s7 bits, fpscr).
    // The preset's low half must survive the conversion untouched.
    let run_narrow_top =
        |hw1: u16, hw2: u16, seed: u32, a: u32, s7init: u32| -> (u32, u32) {
            let code: Vec<u8> = [0xeee1u16, 0x1a10, hw1, hw2, 0xeef1, 0x0a10, 0x4770]
                .iter()
                .flat_map(|h| h.to_le_bytes())
                .collect();
            let abi = HostAbi::default();
            let mut vm = Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi)
                .expect("build vm");
            vm.set_reg(1, seed);
            vm.set_s(0, f32::from_bits(a));
            vm.set_s(7, f32::from_bits(s7init));
            vm.call(BASE).expect("run");
            (vm.get_s_bits(7), vm.get_reg(0) & FLAGS)
        };
    // Aliasing: one conversion writing the source register itself.
    // Returns (s0 bits, fpscr).
    let run_alias = |hw1: u16, hw2: u16, seed: u32, a: u32| -> (u32, u32) {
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
        (vm.get_s_bits(0), vm.get_reg(0) & FLAGS)
    };
    let one = 1.0f32.to_bits();
    let inf = f32::INFINITY.to_bits();
    let qnan = 0x7fc0_0001u32;
    let qnan_neg = 0xffc0_0001u32;
    let snan = 0x7f80_0001u32;
    let snan_neg = 0xff80_0001u32;

    // Widening: vcvtb.f32.f16 s7, s0 (0xeef2, 0x3a40). Under DN every
    // NaN input gives the default NaN 0x7FC00000; a signaling NaN
    // also raises IOC. Non-NaN values are untouched by DN.
    assert_eq!(run_wide(0xeef2, 0x3a40, DN, 0x7e00), (DEF_NAN32, 0, 0x7e00));
    assert_eq!(run_wide(0xeef2, 0x3a40, DN, 0x7e01), (DEF_NAN32, 0, 0x7e01));
    assert_eq!(run_wide(0xeef2, 0x3a40, DN, 0x7fff), (DEF_NAN32, 0, 0x7fff));
    assert_eq!(run_wide(0xeef2, 0x3a40, DN, 0xfe01), (DEF_NAN32, 0, 0xfe01));
    assert_eq!(run_wide(0xeef2, 0x3a40, DN, 0x7c01), (DEF_NAN32, IOC, 0x7c01));
    assert_eq!(run_wide(0xeef2, 0x3a40, DN, 0x7cff), (DEF_NAN32, IOC, 0x7cff));
    assert_eq!(run_wide(0xeef2, 0x3a40, DN, 0xfc01), (DEF_NAN32, IOC, 0xfc01));
    assert_eq!(run_wide(0xeef2, 0x3a40, DN, 0x7c00), (inf, 0, 0x7c00));
    assert_eq!(run_wide(0xeef2, 0x3a40, DN, 0xfc00), (0xff80_0000, 0, 0xfc00));
    assert_eq!(run_wide(0xeef2, 0x3a40, DN, 0x7bff), (0x477f_e000, 0, 0x7bff));
    // DN=0 controls: a quiet NaN propagates exactly, a signaling NaN
    // is quieted (0x7C01 -> 0x7FC02000, 0x7CFF -> 0x7FDFE000) with IOC.
    assert_eq!(run_wide(0xeef2, 0x3a40, 0, 0x7e01), (0x7fc0_2000, 0, 0x7e01));
    assert_eq!(run_wide(0xeef2, 0x3a40, 0, 0x7fff), (0x7fff_e000, 0, 0x7fff));
    assert_eq!(run_wide(0xeef2, 0x3a40, 0, 0xfe01), (0xffc0_2000, 0, 0xfe01));
    assert_eq!(run_wide(0xeef2, 0x3a40, 0, 0x7c01), (0x7fc0_2000, IOC, 0x7c01));
    assert_eq!(run_wide(0xeef2, 0x3a40, 0, 0x7cff), (0x7fdf_e000, IOC, 0x7cff));
    assert_eq!(run_wide(0xeef2, 0x3a40, 0, 0xfc01), (0xffc0_2000, IOC, 0xfc01));
    assert_eq!(run_wide(0xeef2, 0x3a40, 0, 0x7c00), (inf, 0, 0x7c00));
    // FZ has no effect on half-precision: a subnormal half still
    // converts (no IDC), and a NaN input is handled exactly as at FZ=0.
    assert_eq!(
        run_wide(0xeef2, 0x3a40, DN | FZ, 0x0001),
        (0x3380_0000, 0, 0x0001)
    );
    assert_eq!(
        run_wide(0xeef2, 0x3a40, DN | FZ, 0x8001),
        (0xb380_0000, 0, 0x8001)
    );
    assert_eq!(
        run_wide(0xeef2, 0x3a40, DN | FZ, 0x7c01),
        (DEF_NAN32, IOC, 0x7c01)
    );
    // vcvtt.f32.f16 s7, s0 (0xeef2, 0x3ac0) reads the TOP half: the
    // bottom half is ignored, so a signaling NaN there raises nothing.
    assert_eq!(
        run_wide(0xeef2, 0x3ac0, DN, 0x7c01_3c00),
        (DEF_NAN32, IOC, 0x7c01_3c00)
    );
    assert_eq!(
        run_wide(0xeef2, 0x3ac0, DN, 0x3c00_7c01),
        (one, 0, 0x3c00_7c01)
    );
    assert_eq!(
        run_wide(0xeef2, 0x3ac0, 0, 0x7e01_3c00),
        (0x7fc0_2000, 0, 0x7e01_3c00)
    );
    // Aliasing: vcvtb.f32.f16 s0, s0 (0xeeb2, 0x0a40) reads the half
    // before overwriting the register.
    assert_eq!(run_alias(0xeeb2, 0x0a40, DN, 0x7c01), (DEF_NAN32, IOC));
    assert_eq!(run_alias(0xeeb2, 0x0a40, 0, 0x7c01), (0x7fc0_2000, IOC));
    assert_eq!(run_alias(0xeeb2, 0x0a40, DN, 0x3c00), (one, 0));
    // The DN bit itself survives the conversion: widening the half 1.0
    // (0x3C00 in the low half of s0) is exact, so the raw FPSCR after
    // it is exactly the vmsr seed.
    let code: Vec<u8> = [0xeee1u16, 0x1a10, 0xeef2, 0x3a40, 0xeef1, 0x0a10, 0x4770]
        .iter()
        .flat_map(|h| h.to_le_bytes())
        .collect();
    let abi = HostAbi::default();
    let mut vm =
        Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
    vm.set_reg(1, DN);
    vm.set_s(0, f32::from_bits(0x3c00));
    vm.call(BASE).expect("run");
    assert_eq!(vm.get_s_bits(7), one);
    assert_eq!(vm.get_reg(0), DN);

    // Narrowing: vcvtb.f16.f32 s7, s0 (0xeef3, 0x3a40). Under DN every
    // NaN input gives the default half NaN 0x7E00; a signaling NaN
    // also raises IOC. Infinities and finite values are untouched.
    assert_eq!(run_narrow(0xeef3, 0x3a40, DN, 0x7fc0_0000), (DEF_NAN16, 0));
    assert_eq!(run_narrow(0xeef3, 0x3a40, DN, qnan), (DEF_NAN16, 0));
    assert_eq!(
        run_narrow(0xeef3, 0x3a40, DN, 0x7fff_ffff),
        (DEF_NAN16, 0)
    );
    assert_eq!(run_narrow(0xeef3, 0x3a40, DN, qnan_neg), (DEF_NAN16, 0));
    assert_eq!(run_narrow(0xeef3, 0x3a40, DN, snan), (DEF_NAN16, IOC));
    assert_eq!(
        run_narrow(0xeef3, 0x3a40, DN, 0x7fbfffff),
        (DEF_NAN16, IOC)
    );
    assert_eq!(run_narrow(0xeef3, 0x3a40, DN, snan_neg), (DEF_NAN16, IOC));
    assert_eq!(run_narrow(0xeef3, 0x3a40, DN, inf), (0x7c00, 0));
    assert_eq!(run_narrow(0xeef3, 0x3a40, DN, 0xff80_0000), (0xfc00, 0));
    assert_eq!(run_narrow(0xeef3, 0x3a40, DN, one), (0x3c00, 0));
    // DN=0 controls: the NaN payload propagates (operand<21:13>).
    assert_eq!(run_narrow(0xeef3, 0x3a40, 0, 0x7fc0_0000), (0x7e00, 0));
    assert_eq!(run_narrow(0xeef3, 0x3a40, 0, 0x7fff_ffff), (0x7fff, 0));
    assert_eq!(run_narrow(0xeef3, 0x3a40, 0, qnan_neg), (0xfe00, 0));
    assert_eq!(run_narrow(0xeef3, 0x3a40, 0, snan), (0x7e00, IOC));
    assert_eq!(run_narrow(0xeef3, 0x3a40, 0, snan_neg), (0xfe00, IOC));
    // FZ has no effect here either: a subnormal f32 input is not
    // flushed (2^-24 still narrows to the f16 subnormal 0x0001), and
    // a NaN input is handled exactly as at FZ=0.
    assert_eq!(
        run_narrow(0xeef3, 0x3a40, DN | FZ, (2f32.powi(-24)).to_bits()),
        (0x0001, 0)
    );
    assert_eq!(run_narrow(0xeef3, 0x3a40, DN | FZ, snan), (DEF_NAN16, IOC));
    // vcvtt.f16.f32 s7, s0 (0xeef3, 0x3ac0) writes the TOP half and
    // keeps the low half of s7 (here 0xBEEF).
    assert_eq!(
        run_narrow_top(0xeef3, 0x3ac0, DN, qnan_neg, 0xbeef),
        (0x7e00_beef, 0)
    );
    assert_eq!(
        run_narrow_top(0xeef3, 0x3ac0, 0, snan, 0xbeef),
        (0x7e00_beef, IOC)
    );
    assert_eq!(
        run_narrow_top(0xeef3, 0x3ac0, 0, one, 0xbeef),
        (0x3c00_beef, 0)
    );
    // Aliasing: vcvtb.f16.f32 s0, s0 (0xeeb3, 0x0a40) reads the f32
    // before overwriting it and keeps the other half of s0.
    assert_eq!(
        run_alias(0xeeb3, 0x0a40, DN, qnan_neg),
        (0xffc0_7e00, 0)
    );
    assert_eq!(run_alias(0xeeb3, 0x0a40, DN, snan), (0x7f80_7e00, IOC));
    assert_eq!(run_alias(0xeeb3, 0x0a40, 0, one), (0x3f80_3c00, 0));
}

#[test]
#[ignore = "Dynarmic FPSCR/FTZ semantics diverge from the retired transpiler"]
fn fpscr_alternative_half() {
    // FPSCR.AHP (bit 26) for the scalar half-precision conversions,
    // DDI0406C A2-90/91 (FPHalfToSingle / FPSingleToHalf). With AHP set
    // the half format has no infinity or NaN encoding: exponent 31 is a
    // large normal up to 131008. Every expectation was pre-computed
    // with exact arithmetic (see stage2-fpscr-ahphalf-sim.py): widening
    // was checked exhaustively over all 65536 halves at both AHP and DN
    // values, narrowing exhaustively over the 65536..131072 binade.
    const IOC: u32 = 1;
    const OFC: u32 = 1 << 2;
    const IXC: u32 = 1 << 4;
    const AHP: u32 = 1 << 26;
    const DN: u32 = 1 << 25;
    const FZ: u32 = 1 << 24;
    const RP: u32 = 1 << 22;
    const FLAGS: u32 = IOC | (1 << 2) | (1 << 3) | (1 << 4) | (1 << 7);
    // Run `vmsr fpscr, r1`, one half conversion writing s7, `vmrs r0,
    // fpscr`. Returns (s7 bits, fpscr flags, s0 bits).
    let run_wide = |hw1: u16, hw2: u16, seed: u32, a: u32| -> (u32, u32, u32) {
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
    // Narrowing to the low half of s7: (s7 low half, fpscr flags).
    let run_narrow = |hw1: u16, hw2: u16, seed: u32, a: u32| -> (u32, u32) {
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
    // Narrowing to the TOP half of s7 with s7 preset: (s7 bits, flags).
    let run_narrow_top =
        |hw1: u16, hw2: u16, seed: u32, a: u32, s7init: u32| -> (u32, u32) {
            let code: Vec<u8> = [0xeee1u16, 0x1a10, hw1, hw2, 0xeef1, 0x0a10, 0x4770]
                .iter()
                .flat_map(|h| h.to_le_bytes())
                .collect();
            let abi = HostAbi::default();
            let mut vm = Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi)
                .expect("build vm");
            vm.set_reg(1, seed);
            vm.set_s(0, f32::from_bits(a));
            vm.set_s(7, f32::from_bits(s7init));
            vm.call(BASE).expect("run");
            (vm.get_s_bits(7), vm.get_reg(0) & FLAGS)
        };
    // Aliasing: one conversion writing the source register itself.
    // Returns (s0 bits, fpscr flags).
    let run_alias = |hw1: u16, hw2: u16, seed: u32, a: u32| -> (u32, u32) {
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
        (vm.get_s_bits(0), vm.get_reg(0) & FLAGS)
    };
    let one = 1.0f32.to_bits();
    let inf = f32::INFINITY.to_bits();
    let qnan = 0x7fc0_0001u32;
    let qnan_neg = 0xffc0_0001u32;
    let snan = 0x7f80_0001u32;
    let snan_neg = 0xff80_0001u32;

    // Widening: vcvtb.f32.f16 s7, s0 (0xeef2, 0x3a40). Under AHP an
    // exponent-31 half is a large normal: 0x7C00 is 65536, not an
    // infinity, and 0x7FFF is the 131008 maximum. No IOC is raised for
    // the pattern itself, and DN changes nothing (no NaN result).
    assert_eq!(run_wide(0xeef2, 0x3a40, AHP, 0x7c00), (0x4780_0000, 0, 0x7c00));
    assert_eq!(run_wide(0xeef2, 0x3a40, AHP, 0x7fff), (0x47ff_e000, 0, 0x7fff));
    assert_eq!(run_wide(0xeef2, 0x3a40, AHP, 0xfc00), (0xc780_0000, 0, 0xfc00));
    assert_eq!(run_wide(0xeef2, 0x3a40, AHP, 0xffff), (0xc7ff_e000, 0, 0xffff));
    assert_eq!(run_wide(0xeef2, 0x3a40, AHP, 0x7c01), (0x4780_2000, 0, 0x7c01));
    assert_eq!(run_wide(0xeef2, 0x3a40, AHP, 0x7e00), (0x47c0_0000, 0, 0x7e00));
    assert_eq!(run_wide(0xeef2, 0x3a40, AHP, 0xfe01), (0xc7c0_2000, 0, 0xfe01));
    assert_eq!(
        run_wide(0xeef2, 0x3a40, AHP | DN, 0x7c01),
        (0x4780_2000, 0, 0x7c01)
    );
    assert_eq!(
        run_wide(0xeef2, 0x3a40, AHP | DN, 0x7fff),
        (0x47ff_e000, 0, 0x7fff)
    );
    // Below exponent 31 AHP changes nothing, and FZ still has no
    // effect on half-precision.
    assert_eq!(run_wide(0xeef2, 0x3a40, AHP, 0x7bff), (0x477f_e000, 0, 0x7bff));
    assert_eq!(run_wide(0xeef2, 0x3a40, AHP, 0x3c00), (one, 0, 0x3c00));
    assert_eq!(
        run_wide(0xeef2, 0x3a40, AHP | FZ, 0x0001),
        (0x3380_0000, 0, 0x0001)
    );
    // AHP=0 controls: the stacked-base IEEE behavior is bit-identical.
    assert_eq!(run_wide(0xeef2, 0x3a40, 0, 0x7c00), (inf, 0, 0x7c00));
    assert_eq!(run_wide(0xeef2, 0x3a40, 0, 0x7c01), (0x7fc0_2000, IOC, 0x7c01));
    assert_eq!(run_wide(0xeef2, 0x3a40, DN, 0x7fff), (0x7fc0_0000, 0, 0x7fff));
    // vcvtt.f32.f16 s7, s0 (0xeef2, 0x3ac0) reads the TOP half: the
    // bottom half is ignored, exponent-31 or not.
    assert_eq!(
        run_wide(0xeef2, 0x3ac0, AHP, 0x7fff_3c00),
        (0x47ff_e000, 0, 0x7fff_3c00)
    );
    assert_eq!(
        run_wide(0xeef2, 0x3ac0, AHP, 0x3c00_7fff),
        (one, 0, 0x3c00_7fff)
    );
    // Aliasing: vcvtb.f32.f16 s0, s0 (0xeeb2, 0x0a40).
    assert_eq!(run_alias(0xeeb2, 0x0a40, AHP, 0x7fff), (0x47ff_e000, 0));
    assert_eq!(run_alias(0xeeb2, 0x0a40, AHP | DN, 0x7c01), (0x4780_2000, 0));
    // The AHP bit itself survives the conversion: widening 1.0 is
    // exact, so the raw FPSCR after it is exactly the vmsr seed.
    let code: Vec<u8> = [0xeee1u16, 0x1a10, 0xeef2, 0x3a40, 0xeef1, 0x0a10, 0x4770]
        .iter()
        .flat_map(|h| h.to_le_bytes())
        .collect();
    let abi = HostAbi::default();
    let mut vm =
        Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
    vm.set_reg(1, AHP | DN);
    vm.set_s(0, f32::from_bits(0x3c00));
    vm.call(BASE).expect("run");
    assert_eq!(vm.get_s_bits(7), one);
    assert_eq!(vm.get_reg(0), AHP | DN);

    // Narrowing: vcvtb.f16.f32 s7, s0 (0xeef3, 0x3a40). Under AHP a
    // NaN input gives zero with IOC, whatever its sign, payload, or
    // the DN bit; an infinity saturates to the largest half with IOC.
    assert_eq!(run_narrow(0xeef3, 0x3a40, AHP, qnan), (0x0000, IOC));
    assert_eq!(run_narrow(0xeef3, 0x3a40, AHP, qnan_neg), (0x0000, IOC));
    assert_eq!(run_narrow(0xeef3, 0x3a40, AHP, snan), (0x0000, IOC));
    assert_eq!(run_narrow(0xeef3, 0x3a40, AHP, snan_neg), (0x0000, IOC));
    assert_eq!(run_narrow(0xeef3, 0x3a40, AHP, 0x7fff_ffff), (0x0000, IOC));
    assert_eq!(run_narrow(0xeef3, 0x3a40, AHP | DN, qnan), (0x0000, IOC));
    assert_eq!(run_narrow(0xeef3, 0x3a40, AHP | DN, qnan_neg), (0x0000, IOC));
    assert_eq!(run_narrow(0xeef3, 0x3a40, AHP, inf), (0x7fff, IOC));
    assert_eq!(run_narrow(0xeef3, 0x3a40, AHP, 0xff80_0000), (0xffff, IOC));
    assert_eq!(run_narrow(0xeef3, 0x3a40, AHP | DN, inf), (0x7fff, IOC));
    // Finite values: the IEEE maximum and the 65520 rounding boundary
    // behave as before (0x7C00 is 65536 in this format), then the
    // exponent-31 encodings take over up to the 131008 maximum.
    assert_eq!(run_narrow(0xeef3, 0x3a40, AHP, one), (0x3c00, 0));
    assert_eq!(run_narrow(0xeef3, 0x3a40, AHP, 0x477f_e000), (0x7bff, 0));
    assert_eq!(run_narrow(0xeef3, 0x3a40, AHP, 0x477f_efff), (0x7bff, IXC));
    assert_eq!(run_narrow(0xeef3, 0x3a40, AHP, 0x477f_f000), (0x7c00, IXC));
    assert_eq!(run_narrow(0xeef3, 0x3a40, AHP, 0x4780_0000), (0x7c00, 0));
    assert_eq!(run_narrow(0xeef3, 0x3a40, AHP, 0x4780_2000), (0x7c01, 0));
    // Round-to-nearest-even ties in the exponent-31 binade (spacing
    // 64): 65568 ties to the even 0x7C00, 65632 ties to the even
    // 0x7C02.
    assert_eq!(run_narrow(0xeef3, 0x3a40, AHP, 0x4780_1000), (0x7c00, IXC));
    assert_eq!(run_narrow(0xeef3, 0x3a40, AHP, 0x4780_3000), (0x7c02, IXC));
    assert_eq!(run_narrow(0xeef3, 0x3a40, AHP, 0xc780_0000), (0xfc00, 0));
    // The maximum itself and values just below the 131040 overflow
    // threshold round to it with no IOC; at and past the threshold
    // the result saturates with IOC.
    assert_eq!(run_narrow(0xeef3, 0x3a40, AHP, 0x47ff_e000), (0x7fff, 0));
    assert_eq!(run_narrow(0xeef3, 0x3a40, AHP, 0x47ff_efff), (0x7fff, IXC));
    assert_eq!(run_narrow(0xeef3, 0x3a40, AHP, 0xc7ff_e000), (0xffff, 0));
    assert_eq!(run_narrow(0xeef3, 0x3a40, AHP, 0x47ff_f000), (0x7fff, IOC));
    assert_eq!(run_narrow(0xeef3, 0x3a40, AHP, 0x4800_0000), (0x7fff, IOC));
    assert_eq!(run_narrow(0xeef3, 0x3a40, AHP, 0x7f7f_ffff), (0x7fff, IOC));
    assert_eq!(run_narrow(0xeef3, 0x3a40, AHP, 0xc7ff_f000), (0xffff, IOC));
    // FZ has no effect here either.
    assert_eq!(
        run_narrow(0xeef3, 0x3a40, AHP | FZ, (2f32.powi(-24)).to_bits()),
        (0x0001, 0)
    );
    assert_eq!(run_narrow(0xeef3, 0x3a40, AHP | FZ, qnan), (0x0000, IOC));
    // RMode applies in the alternative format too: under RP the
    // 65568 tie rounds up to 0x7C01.
    assert_eq!(run_narrow(0xeef3, 0x3a40, AHP | RP, 0x4780_1000), (0x7c01, IXC));
    // AHP=0 controls: IEEE behavior, DN, and NaN payload propagation.
    assert_eq!(run_narrow(0xeef3, 0x3a40, 0, inf), (0x7c00, 0));
    assert_eq!(run_narrow(0xeef3, 0x3a40, 0, 0x4780_0000), (0x7c00, OFC | IXC));
    assert_eq!(run_narrow(0xeef3, 0x3a40, 0, qnan_neg), (0xfe00, 0));
    assert_eq!(run_narrow(0xeef3, 0x3a40, DN, qnan_neg), (0x7e00, 0));
    assert_eq!(run_narrow(0xeef3, 0x3a40, 0, 0x7fff_ffff), (0x7fff, 0));
    // vcvtt.f16.f32 s7, s0 (0xeef3, 0x3ac0) writes the TOP half and
    // keeps the low half of s7 (here 0xBEEF).
    assert_eq!(
        run_narrow_top(0xeef3, 0x3ac0, AHP, qnan_neg, 0xbeef),
        (0x0000_beef, IOC)
    );
    assert_eq!(
        run_narrow_top(0xeef3, 0x3ac0, AHP, inf, 0xbeef),
        (0x7fff_beef, IOC)
    );
    assert_eq!(
        run_narrow_top(0xeef3, 0x3ac0, AHP, 0x4780_2000, 0xbeef),
        (0x7c01_beef, 0)
    );
    // Aliasing: vcvtb.f16.f32 s0, s0 (0xeeb3, 0x0a40) reads the f32
    // before overwriting it and keeps the other half of s0.
    assert_eq!(run_alias(0xeeb3, 0x0a40, AHP, qnan_neg), (0xffc0_0000, IOC));
    assert_eq!(run_alias(0xeeb3, 0x0a40, AHP, inf), (0x7f80_7fff, IOC));
    assert_eq!(run_alias(0xeeb3, 0x0a40, AHP, 0x4780_2000), (0x4780_7c01, 0));
}

#[test]
#[ignore = "Dynarmic FPSCR/FTZ semantics diverge from the retired transpiler"]
fn fpscr_half_nan_payload() {
    // Scalar f32->f16 NaN payload propagation, FPSingleToHalf
    // (DDI0406C A2-91): with AHP=0 and DN=0 a NaN input narrows to
    // sign : '11111' : '1' : operand<21:13> - the quiet bit is forced
    // (a signaling NaN quiets and raises IOC), the low 13 payload
    // bits are dropped, and the fraction is never zero. DN=1 gives
    // the default NaN 0x7E00 and AHP=1 gives zero with IOC, whatever
    // the payload. Expectations pre-computed exhaustively over every
    // f32 NaN fraction, both signs (stage2-fpscr-halfpayload-sim.py).
    // The NEON lanes differ: their standard FPSCR value forces DN,
    // so no payload propagates there (see fpscr_neon_half).
    const IOC: u32 = 1;
    const AHP: u32 = 1 << 26;
    const DN: u32 = 1 << 25;
    const FZ: u32 = 1 << 24;
    const FLAGS: u32 = IOC | (1 << 2) | (1 << 3) | (1 << 4) | (1 << 7);
    // Narrowing vcvtb.f16.f32 s7, s0 (0xeef3, 0x3a40) to the low half
    // of s7: (s7 low half, fpscr flags).
    let run_narrow = |seed: u32, a: u32| -> (u32, u32) {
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
    // Narrowing vcvtt.f16.f32 s7, s0 (0xeef3, 0x3ac0) to the TOP half
    // of s7 with s7 preset: (s7 bits, fpscr flags).
    let run_narrow_top = |seed: u32, a: u32, s7init: u32| -> (u32, u32) {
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
    // Aliasing vcvtb.f16.f32 s0, s0 (0xeeb3, 0x0a40): (s0 bits, flags).
    let run_alias = |seed: u32, a: u32| -> (u32, u32) {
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

    // Controls the stacked base already got right: the smallest quiet
    // NaN and a payload entirely in the dropped low 13 bits.
    assert_eq!(run_narrow(0, 0x7fc0_0000), (0x7e00, 0));
    assert_eq!(run_narrow(0, 0x7fc0_1fff), (0x7e00, 0));
    // Payload extremes and single payload bits, both signs.
    assert_eq!(run_narrow(0, 0x7fff_ffff), (0x7fff, 0));
    assert_eq!(run_narrow(0, 0xffff_ffff), (0xffff, 0));
    assert_eq!(run_narrow(0, 0x7fc0_2000), (0x7e01, 0));
    assert_eq!(run_narrow(0, 0x7fe0_0000), (0x7f00, 0));
    assert_eq!(run_narrow(0, 0xffc0_0001), (0xfe00, 0));
    // Signaling NaNs quiet with IOC; the payload still propagates.
    assert_eq!(run_narrow(0, 0x7f80_0001), (0x7e00, IOC));
    assert_eq!(run_narrow(0, 0x7fbf_ffff), (0x7fff, IOC));
    assert_eq!(run_narrow(0, 0x7f9f_ffff), (0x7eff, IOC));
    assert_eq!(run_narrow(0, 0xffbf_ffff), (0xffff, IOC));
    assert_eq!(run_narrow(0, 0xff80_0001), (0xfe00, IOC));
    // DN=1: the default NaN wins over any payload, sign included.
    assert_eq!(run_narrow(DN, 0x7fff_ffff), (0x7e00, 0));
    assert_eq!(run_narrow(DN, 0xffff_ffff), (0x7e00, 0));
    assert_eq!(run_narrow(DN, 0x7fbf_ffff), (0x7e00, IOC));
    // AHP=1: zero with IOC wins over the payload and over DN.
    assert_eq!(run_narrow(AHP, 0x7fff_ffff), (0x0000, IOC));
    assert_eq!(run_narrow(AHP | DN, 0xffff_ffff), (0x0000, IOC));
    // FZ has no effect on half-precision: payload and subnormal kept.
    assert_eq!(run_narrow(FZ, 0x7fff_ffff), (0x7fff, 0));
    assert_eq!(
        run_narrow(FZ, (2f32.powi(-24)).to_bits()),
        (0x0001, 0)
    );
    // Finite values and infinities are untouched by the fixup.
    assert_eq!(run_narrow(0, 0x7f80_0000), (0x7c00, 0));
    assert_eq!(run_narrow(0, 0xff80_0000), (0xfc00, 0));
    assert_eq!(run_narrow(0, 0x477f_e000), (0x7bff, 0));
    assert_eq!(run_narrow(0, 1.0f32.to_bits()), (0x3c00, 0));
    // vcvtt writes the top half and keeps the low half of s7.
    assert_eq!(
        run_narrow_top(0, 0x7fff_ffff, 0xbeef),
        (0x7fff_beef, 0)
    );
    assert_eq!(
        run_narrow_top(DN, 0x7fff_ffff, 0xbeef),
        (0x7e00_beef, 0)
    );
    // Aliasing: the input is read before s0 is overwritten, and the
    // other half of s0 keeps its bits.
    assert_eq!(run_alias(0, 0xffdf_ffff), (0xffdf_feff, 0));
    assert_eq!(run_alias(0, 0x7fbf_ffff), (0x7fbf_7fff, IOC));
}

#[test]
#[ignore = "Dynarmic FPSCR/FTZ semantics diverge from the retired transpiler"]
fn fpscr_neon_half() {
    // NEON half conversions (vcvt.f32.f16 Qd, Dm and vcvt.f16.f32
    // Dd, Qm; there is no two-lane form) run with the standard FPSCR
    // value '00000' : FPSCR.AHP : '11' : Zeros(24): AHP is the real
    // bit, DN and FZ are always set, RMode is always RN. So a NaN
    // lane always gives the default NaN under AHP=0 (sign and payload
    // dropped, seeded DN irrelevant), a signaling NaN lane raises
    // IOC once however many lanes signal, and under AHP=1 the
    // alternative format applies per lane exactly as in the scalar
    // arms. Lanes are independent. Half subnormals never flush;
    // f32 subnormal inputs flush with IDC. Expectations
    // pre-computed exhaustively (stage2-fpscr-neonhalf-sim.py).
    const IOC: u32 = 1;
    const OFC: u32 = 1 << 2;
    const IXC: u32 = 1 << 4;
    const IDC: u32 = 1 << 7;
    const FLAGS: u32 = IOC | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 4) | IDC;
    const AHP: u32 = 1 << 26;
    const DN: u32 = 1 << 25;
    const FZ: u32 = 1 << 24;
    const RP: u32 = 1 << 22;
    const DEF32: u32 = 0x7fc0_0000;
    // vcvt.f32.f16 q1, d1 (0xffb6, 0x2701): halves in d1, f32 lanes
    // in q1. Returns (lanes, fpscr flags).
    let widen = |seed: u32, halves: [u16; 4]| -> ([u32; 4], u32) {
        let code: Vec<u8> = [0xeee1u16, 0x1a10, 0xffb6, 0x2701, 0xeef1, 0x0a10, 0x4770]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let abi = HostAbi::default();
        let mut vm =
            Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
        vm.set_reg(1, seed);
        vm.set_s(2, f32::from_bits(u32::from(halves[0]) | (u32::from(halves[1]) << 16)));
        vm.set_s(3, f32::from_bits(u32::from(halves[2]) | (u32::from(halves[3]) << 16)));
        for n in 4..8 {
            vm.set_s(n, f32::from_bits(0xdead_beef));
        }
        vm.call(BASE).expect("run");
        (
            [vm.get_s_bits(4), vm.get_s_bits(5), vm.get_s_bits(6), vm.get_s_bits(7)],
            vm.get_reg(0) & FLAGS,
        )
    };
    // vcvt.f16.f32 d2, q0 (0xffb6, 0x2600): f32 lanes in q0, halves
    // in d2. Returns (halves, fpscr flags).
    let narrow = |seed: u32, lanes: [u32; 4]| -> ([u16; 4], u32) {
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

    // Controls: finite, infinity and subnormal-half lanes.
    assert_eq!(
        widen(0, [0x3c00, 0x7c00, 0xfc00, 0x0001]),
        ([0x3f80_0000, 0x7f80_0000, 0xff80_0000, 0x3380_0000], 0)
    );
    assert_eq!(
        narrow(0, [0x7f80_0000, 0xff80_0000, 0x3f80_0000, 0x8000_0000]),
        ([0x7c00, 0xfc00, 0x3c00, 0x8000], 0)
    );
    // Mixed NaN lanes: every NaN gives the default NaN, the finite
    // lane is exact, and the one signaling lane raises IOC.
    assert_eq!(
        widen(0, [0x7fff, 0x7c01, 0xfe00, 0x3c00]),
        ([DEF32, DEF32, DEF32, 0x3f80_0000], IOC)
    );
    // The seeded DN, FZ and RMode cannot change that: DN is forced.
    assert_eq!(
        widen(DN | FZ | RP, [0x7fff, 0x7c01, 0xfe00, 0x3c00]),
        ([DEF32, DEF32, DEF32, 0x3f80_0000], IOC)
    );
    // Quiet NaNs alone raise nothing, payload extremes included.
    assert_eq!(
        widen(0, [0x7e00, 0x7fff, 0xfe00, 0xffff]),
        ([DEF32, DEF32, DEF32, DEF32], 0)
    );
    // A signaling NaN in one lane only: IOC, other lanes exact.
    assert_eq!(
        widen(0, [0x3c00, 0x4000, 0x7c01, 0xbc00]),
        ([0x3f80_0000, 0x4000_0000, DEF32, 0xbf80_0000], IOC)
    );
    // AHP widening: exponent-31 lanes are large normals, no IOC,
    // and DN seeded alongside changes nothing.
    assert_eq!(
        widen(AHP, [0x7c00, 0x7fff, 0xfc01, 0xffff]),
        ([0x4780_0000, 0x47ff_e000, 0xc780_2000, 0xc7ff_e000], 0)
    );
    assert_eq!(
        widen(AHP | DN, [0x7c00, 0x7fff, 0xfc01, 0xffff]),
        ([0x4780_0000, 0x47ff_e000, 0xc780_2000, 0xc7ff_e000], 0)
    );
    // AHP with FZ seeded: half subnormals still never flush.
    assert_eq!(
        widen(AHP | FZ, [0x0001, 0x8001, 0x03ff, 0x0400]),
        ([0x3380_0000, 0xb380_0000, 0x387f_c000, 0x3880_0000], 0)
    );
    assert_eq!(
        widen(AHP, [0x8000, 0x0000, 0x7bff, 0xfbff]),
        ([0x8000_0000, 0, 0x477f_e000, 0xc77f_e000], 0)
    );

    // Narrowing mixed NaN lanes: default half NaN, sign dropped.
    assert_eq!(
        narrow(0, [0x7fff_ffff, 0xffc0_0000, 0x7f80_0001, 0x3f80_0000]),
        ([0x7e00, 0x7e00, 0x7e00, 0x3c00], IOC)
    );
    assert_eq!(
        narrow(DN | FZ | RP, [0x7fff_ffff, 0xffc0_0000, 0x7f80_0001, 0x3f80_0000]),
        ([0x7e00, 0x7e00, 0x7e00, 0x3c00], IOC)
    );
    // Quiet NaNs alone raise nothing.
    assert_eq!(
        narrow(0, [0x7fc0_0000, 0xffff_ffff, 0x7fe0_0000, 0xffc0_2000]),
        ([0x7e00, 0x7e00, 0x7e00, 0x7e00], 0)
    );
    // A signaling NaN in one lane only: IOC, other lanes exact.
    assert_eq!(
        narrow(0, [0x3f80_0000, 0x4000_0000, 0x7f9f_ffff, 0xbf80_0000]),
        ([0x3c00, 0x4000, 0x7e00, 0xbc00], IOC)
    );
    // Finite overflow to infinity (65520 ties up) raises OFC and
    // IXC, as in the scalar arm; the infinity lanes raise nothing.
    assert_eq!(
        narrow(0, [0x7f80_0000, 0xff80_0000, 0x477f_f000, 0x477f_e000]),
        ([0x7c00, 0xfc00, 0x7c00, 0x7bff], OFC | IXC)
    );
    // f32 subnormal inputs flush with IDC even with FZ seeded clear;
    // the smallest normal half and 2^-24 stay exact.
    assert_eq!(
        narrow(0, [0x0000_0001, 0x8000_0001, 0x3880_0000, 0x3380_0000]),
        ([0x0000, 0x8000, 0x0400, 0x0001], IDC)
    );
    // RMode is forced to RN: ties at 1.0 round to even under RP,
    // inexact either way.
    assert_eq!(
        narrow(RP, [0x3f80_1000, 0x3f80_3000, 0x3f80_0000, 0xbf80_1000]),
        ([0x3c00, 0x3c02, 0x3c00, 0xbc00], IXC)
    );
    // AHP narrowing: NaN to zero, infinity and the 131040 threshold
    // saturate, IOC in each case.
    assert_eq!(
        narrow(AHP, [0x7fff_ffff, 0x7f80_0000, 0xff80_0000, 0x47ff_f000]),
        ([0x0000, 0x7fff, 0xffff, 0x7fff], IOC)
    );
    assert_eq!(
        narrow(AHP | DN, [0xffff_ffff, 0xc7ff_f000, 0x4780_0000, 0xc780_0000]),
        ([0x0000, 0xffff, 0x7c00, 0xfc00], IOC)
    );
    // AHP exponent-31 rounding: RN ties to even (65568, 65632), the
    // 65520 midpoint rounds to 0x7C00, just below 131040 rounds to
    // the maximum; none of these raises IOC, all are inexact.
    assert_eq!(
        narrow(AHP, [0x4780_1000, 0x4780_3000, 0x477f_f000, 0x47ff_efff]),
        ([0x7c00, 0x7c02, 0x7c00, 0x7fff], IXC)
    );
    // AHP negative saturation boundary and a flushed subnormal lane:
    // the lane below 131040 is inexact, the flushed lane IDC only.
    assert_eq!(
        narrow(AHP, [0xc7ff_efff, 0x477f_e000, 0x3f80_0000, 0x0000_0001]),
        ([0xffff, 0x7bff, 0x3c00, 0x0000], IDC | IXC)
    );

    // Aliasing widening vcvt.f32.f16 q0, d0 (0xffb6, 0x0700): the
    // destination quadword covers the source doubleword.
    let widen_alias = |seed: u32, halves: [u16; 4]| -> ([u32; 4], u32) {
        let code: Vec<u8> = [0xeee1u16, 0x1a10, 0xffb6, 0x0700, 0xeef1, 0x0a10, 0x4770]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let abi = HostAbi::default();
        let mut vm =
            Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
        vm.set_reg(1, seed);
        vm.set_s(0, f32::from_bits(u32::from(halves[0]) | (u32::from(halves[1]) << 16)));
        vm.set_s(1, f32::from_bits(u32::from(halves[2]) | (u32::from(halves[3]) << 16)));
        vm.set_s(2, f32::from_bits(0xdead_beef));
        vm.set_s(3, f32::from_bits(0xdead_beef));
        vm.call(BASE).expect("run");
        (
            [vm.get_s_bits(0), vm.get_s_bits(1), vm.get_s_bits(2), vm.get_s_bits(3)],
            vm.get_reg(0) & FLAGS,
        )
    };
    assert_eq!(
        widen_alias(0, [0x7c01, 0x3c00, 0xffff, 0x7c00]),
        ([DEF32, 0x3f80_0000, DEF32, 0x7f80_0000], IOC)
    );
    assert_eq!(
        widen_alias(AHP, [0x7c01, 0x3c00, 0xffff, 0x7c00]),
        ([0x4780_2000, 0x3f80_0000, 0xc7ff_e000, 0x4780_0000], 0)
    );
    // Aliasing narrowing vcvt.f16.f32 d0, q0 (0xffb6, 0x0600): the
    // destination doubleword is the low half of the source quadword;
    // the high half (s2, s3) keeps its bits.
    let narrow_alias = |seed: u32, lanes: [u32; 4]| -> ([u16; 4], u32, u32, u32) {
        let code: Vec<u8> = [0xeee1u16, 0x1a10, 0xffb6, 0x0600, 0xeef1, 0x0a10, 0x4770]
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
        let (lo, hi) = (vm.get_s_bits(0), vm.get_s_bits(1));
        (
            [lo as u16, (lo >> 16) as u16, hi as u16, (hi >> 16) as u16],
            vm.get_reg(0) & FLAGS,
            vm.get_s_bits(2),
            vm.get_s_bits(3),
        )
    };
    assert_eq!(
        narrow_alias(0, [0x7f80_0001, 0x3f80_0000, 0xffff_ffff, 0x7f80_0000]),
        ([0x7e00, 0x3c00, 0x7e00, 0x7c00], IOC, 0xffff_ffff, 0x7f80_0000)
    );
    assert_eq!(
        narrow_alias(AHP, [0x7f80_0001, 0x4780_0000, 0xffff_ffff, 0x7f80_0000]),
        ([0x0000, 0x7c00, 0x0000, 0x7fff], IOC, 0xffff_ffff, 0x7f80_0000)
    );
}

#[test]
#[ignore = "Dynarmic FPSCR/FTZ semantics diverge from the retired transpiler"]
fn fpscr_half_narrow_flags() {
    // FPSCR.OFC/UFC/IXC for f32 -> f16 narrowing, scalar and NEON,
    // DDI0406C "Floating-point exceptions" and FPSingleToHalf
    // (A2-91): OFC when the rounded result exceeds the largest
    // normal half (65520 and up, AHP=0), UFC when the result is
    // tiny before rounding (below 2^-14) and inexact, IXC when it
    // is inexact. The only combinations are OFC+IXC and UFC+IXC,
    // so an AHP saturation raises IOC only; an infinity or quiet
    // NaN input under AHP=0 raises none of them. Widening is exact
    // and raises none of them. Expectations pre-computed with exact
    // arithmetic over boundary binades and random finite values
    // (stage2-fpscr-halfflags-sim.py).
    const IOC: u32 = 1;
    const OFC: u32 = 1 << 2;
    const UFC: u32 = 1 << 3;
    const IXC: u32 = 1 << 4;
    const IDC: u32 = 1 << 7;
    const AHP: u32 = 1 << 26;
    const DN: u32 = 1 << 25;
    const FZ: u32 = 1 << 24;
    const RP: u32 = 1 << 22;
    const FLAGS: u32 = IOC | (1 << 1) | OFC | UFC | IXC | IDC;
    // Scalar narrowing vcvtb.f16.f32 s7, s0 (0xeef3, 0x3a40) to the
    // low half of s7: (s7 low half, fpscr flags).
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
    // Scalar narrowing vcvtt.f16.f32 s7, s0 (0xeef3, 0x3ac0) to the
    // TOP half of s7 with s7 preset: (s7 bits, fpscr flags).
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
    // Aliasing vcvtb.f16.f32 s0, s0 (0xeeb3, 0x0a40): (s0, flags).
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

    // Controls: exact results, infinity and quiet NaN raise none of
    // OFC/UFC/IXC. Exact subnormal halves raise no UFC.
    assert_eq!(narrow(0, 0x3f80_0000), (0x3c00, 0)); // 1.0
    assert_eq!(narrow(0, 0x477f_e000), (0x7bff, 0)); // 65504, maximum
    assert_eq!(narrow(0, 0x7f80_0000), (0x7c00, 0)); // infinity
    assert_eq!(narrow(0, 0xff80_0000), (0xfc00, 0));
    assert_eq!(narrow(0, 0x7fc0_0000), (0x7e00, 0)); // quiet NaN
    assert_eq!(narrow(0, 0x7f80_0001), (0x7e00, IOC)); // signaling
    assert_eq!(narrow(0, 0x3880_0000), (0x0400, 0)); // 2^-14, min normal
    assert_eq!(narrow(0, 0x3380_0000), (0x0001, 0)); // 2^-24, exact
    assert_eq!(narrow(0, 0x387f_c000), (0x03ff, 0)); // max subnormal
    assert_eq!(narrow(0, 0x8000_0000), (0x8000, 0)); // -0
    // A pre-existing cumulative flag survives an exact conversion.
    assert_eq!(narrow(IXC, 0x3f80_0000), (0x3c00, IXC));

    // Overflow: 65520 is the midpoint above 65504 and ties to
    // infinity; just below it rounds to the maximum, inexact only.
    assert_eq!(narrow(0, 0x477f_f000), (0x7c00, OFC | IXC)); // 65520
    assert_eq!(narrow(0, 0x477f_efff), (0x7bff, IXC));
    assert_eq!(narrow(0, 0x4780_0000), (0x7c00, OFC | IXC)); // 65536
    assert_eq!(narrow(0, 0xc77f_f000), (0xfc00, OFC | IXC)); // -65520
    assert_eq!(narrow(0, 0x7f7f_ffff), (0x7c00, OFC | IXC)); // max f32
    assert_eq!(narrow(DN, 0x477f_f000), (0x7c00, OFC | IXC));
    // Inexact normal results: ties at 1.0 round to even under RN,
    // and up under RP.
    assert_eq!(narrow(0, 0x3f80_1000), (0x3c00, IXC));
    assert_eq!(narrow(0, 0x3f80_3000), (0x3c02, IXC));
    assert_eq!(narrow(RP, 0x3f80_1000), (0x3c01, IXC));
    assert_eq!(narrow(0, 0x3fc0_0000), (0x3e00, 0)); // 1.5, exact
    // Underflow: tininess is judged before rounding, so the
    // midpoint below 2^-14 rounds up to the minimum normal and
    // still raises UFC. Just above 2^-14 is IXC only.
    assert_eq!(narrow(0, 0x387f_e000), (0x0400, UFC | IXC)); // midpoint
    assert_eq!(narrow(0, 0x387f_c100), (0x03ff, UFC | IXC));
    assert_eq!(narrow(0, 0x3300_0000), (0x0000, UFC | IXC)); // 2^-25
    assert_eq!(narrow(0, 0x33c0_0000), (0x0002, UFC | IXC)); // 3*2^-25
    assert_eq!(narrow(0, 0xb300_0000), (0x8000, UFC | IXC)); // -2^-25
    assert_eq!(narrow(0, 0x3880_0080), (0x0400, IXC));
    // A subnormal f32 input is not flushed in the scalar arm (FZ
    // does not govern half-precision): it underflows, no IDC.
    assert_eq!(narrow(0, 0x0000_0001), (0x0000, UFC | IXC));
    assert_eq!(narrow(FZ, 0x0000_0001), (0x0000, UFC | IXC));
    assert_eq!(narrow(FZ, 0x3380_0000), (0x0001, 0));

    // AHP: the alternative range reaches 131008. In-range inexact
    // results raise IXC; saturation at 131040, infinity and NaN
    // raise IOC only, never OFC or IXC.
    assert_eq!(narrow(AHP, 0x477f_f000), (0x7c00, IXC)); // 65520
    assert_eq!(narrow(AHP, 0x4780_0000), (0x7c00, 0)); // 65536, exact
    assert_eq!(narrow(AHP, 0x4780_1000), (0x7c00, IXC)); // 65568 tie
    assert_eq!(narrow(AHP, 0x47ff_e000), (0x7fff, 0)); // 131008, exact
    assert_eq!(narrow(AHP, 0x47ff_efff), (0x7fff, IXC));
    assert_eq!(narrow(AHP, 0x47ff_f000), (0x7fff, IOC)); // 131040
    assert_eq!(narrow(AHP | DN, 0x47ff_f000), (0x7fff, IOC));
    assert_eq!(narrow(AHP, 0x7f80_0000), (0x7fff, IOC)); // infinity
    assert_eq!(narrow(AHP, 0x7fc0_0000), (0x0000, IOC)); // quiet NaN
    assert_eq!(narrow(AHP, 0x3300_0000), (0x0000, UFC | IXC)); // tiny
    // vcvtt writes the top half and keeps the low half; aliasing
    // reads the input before overwriting it.
    assert_eq!(narrow_top(0, 0x477f_f000, 0xbeef), (0x7c00_beef, OFC | IXC));
    assert_eq!(narrow_top(AHP, 0x47ff_f000, 0xbeef), (0x7fff_beef, IOC));
    assert_eq!(alias(0, 0x477f_f000), (0x477f_7c00, OFC | IXC));
    assert_eq!(alias(0, 0x3300_0000), (0x3300_0000, UFC | IXC));

    // NEON vcvt.f16.f32 d2, q0 (0xffb6, 0x2600): (halves, flags).
    // The standard FPSCR value forces DN/FZ/RN; AHP is real. Flags
    // are cumulative over lanes, judged on the flushed input.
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
    // Controls: exact, infinity, quiet NaN and exact subnormal
    // lanes raise nothing.
    assert_eq!(
        neon(0, [0x3f80_0000, 0x7f80_0000, 0x7fc0_0000, 0x3380_0000]),
        ([0x3c00, 0x7c00, 0x7e00, 0x0001], 0)
    );
    // Mixed lanes: overflow, inexact, tiny and exact together.
    assert_eq!(
        neon(0, [0x477f_f000, 0x3f80_1000, 0x3300_0000, 0x3f80_0000]),
        ([0x7c00, 0x3c00, 0x0000, 0x3c00], OFC | UFC | IXC)
    );
    // One tiny inexact lane; the midpoint below 2^-14 rounds up to
    // the minimum normal and still raises UFC.
    assert_eq!(
        neon(0, [0x3f80_0000, 0x4000_0000, 0x387f_e000, 0xbf80_0000]),
        ([0x3c00, 0x4000, 0x0400, 0xbc00], UFC | IXC)
    );
    // A flushed f32 subnormal lane raises IDC only, no UFC/IXC.
    assert_eq!(
        neon(0, [0x0000_0001, 0x3f80_0000, 0x3380_0000, 0x3880_0000]),
        ([0x0000, 0x3c00, 0x0001, 0x0400], IDC)
    );
    // Seeded DN/FZ/RMode cannot change the standard value.
    assert_eq!(
        neon(DN | FZ | RP, [0x477f_f000, 0x3f80_1000, 0x3f80_0000, 0x3f80_0000]),
        ([0x7c00, 0x3c00, 0x3c00, 0x3c00], OFC | IXC)
    );
    // AHP lanes: saturation is IOC only, in-range inexact is IXC,
    // tiny is UFC+IXC; together they accumulate once each.
    assert_eq!(
        neon(AHP, [0x47ff_f000, 0x4780_0000, 0x47ff_e000, 0x3f80_0000]),
        ([0x7fff, 0x7c00, 0x7fff, 0x3c00], IOC)
    );
    assert_eq!(
        neon(AHP, [0x47ff_f000, 0x4780_1000, 0x3300_0000, 0x7fc0_0000]),
        ([0x7fff, 0x7c00, 0x0000, 0x0000], IOC | UFC | IXC)
    );
    assert_eq!(
        neon(AHP, [0x477f_f000, 0x4780_0000, 0x3f80_0000, 0x8000_0000]),
        ([0x7c00, 0x7c00, 0x3c00, 0x8000], IXC)
    );
    // Aliasing vcvt.f16.f32 d0, q0 (0xffb6, 0x0600): the high half
    // of q0 keeps its bits.
    let code: Vec<u8> = [0xeee1u16, 0x1a10, 0xffb6, 0x0600, 0xeef1, 0x0a10, 0x4770]
        .iter()
        .flat_map(|h| h.to_le_bytes())
        .collect();
    let abi = HostAbi::default();
    let mut vm =
        Vm::new(&code, BASE, true, &[BASE], &[], DEFAULT_MEM_BYTES, &abi).expect("build vm");
    vm.set_reg(1, 0);
    for (n, w) in [0x477f_f000u32, 0x3300_0000, 0x3f80_0000, 0x4000_0000]
        .iter()
        .enumerate()
    {
        vm.set_s(n as u8, f32::from_bits(*w));
    }
    vm.call(BASE).expect("run");
    assert_eq!(vm.get_s_bits(0), 0x0000_7c00);
    assert_eq!(vm.get_s_bits(2), 0x3f80_0000);
    assert_eq!(vm.get_reg(0) & FLAGS, OFC | UFC | IXC);
}

