use super::*;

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

#[test]
#[ignore = "transpiler-only 64-bit saturating form; Dynarmic raises undefined"]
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

