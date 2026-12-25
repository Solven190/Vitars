//! One guest texel decoded to the half lanes a sample
//! reads: float colour formats, the S8 table and rows,
//! and the wide descriptor spelling through the shared
//! unclamped decoder.

use super::*;

use crate::gxm::f32_to_half;

/// One unsigned small-float lane as the half it widens
/// to: the lane and the half share their 5-bit exponent
/// field, so the mantissa widens by a shift alone,
/// subnormals included. An exponent of 31 spells a
/// value past the half range and rounds to infinity, as
/// the float decode and narrowing landed it.
fn small_float_half(bits: u32, mant: u32) -> u16 {
    if bits >> mant == 0x1f {
        return 0x7c00;
    }
    (bits << (10 - mant)) as u16
}

/// One guest texel of a float colour format as the half
/// lanes its attachment holds: packed-float lanes unpack
/// to their values, lanes the format does not store read
/// as the texture decode routes them - zero, and alpha
/// one. `None` for a base no float target spells. The
/// packed lanes widen on the bits, as the wide
/// descriptor decode spells them: through f32 and back
/// priced every texel of a float target's seed, the
/// measured 720x408 U2F10F10F10 chain's own shape.
pub(super) fn decode_float_texel(base_format: u32, sel: u32, guest: &[u8]) -> Option<[u16; 4]> {
    let byte = |i: usize| guest.get(i).copied().unwrap_or(0);
    let word16 = |i: usize| u16::from_le_bytes([byte(i * 2), byte(i * 2 + 1)]);
    let word32 = u32::from_le_bytes([byte(0), byte(1), byte(2), byte(3)]);
    let one = 0x3c00;
    Some(match base_format {
        // F16 and F16F16 carry their halves' bits whole.
        0x0b => [word16(0), 0, 0, one],
        0x11 => [word16(0), word16(1), 0, one],
        // F32 rounds to the attachment's half.
        0x12 => [f32_to_half(f32::from_bits(word32)), 0, 0, one],
        // SE5M9M9M9 under its shared exponent, opaque,
        // widened lane by lane on the bits.
        0x19 => {
            let m = |sh: u32| {
                vitars_platform::gpu::se5_lane_to_half((word32 >> sh) & 0x1ff, word32 >> 27)
            };
            if sel == 1 {
                [m(18), m(9), m(0), one]
            } else {
                [m(0), m(9), m(18), one]
            }
        }
        // F11F11F10: selector 1 puts red in the 10-bit
        // lane at the top, as the decoder reads it.
        0x1a => {
            let c0 = small_float_half(word32 & 0x7ff, 6);
            let c1 = small_float_half((word32 >> 11) & 0x7ff, 6);
            let c2 = small_float_half((word32 >> 22) & 0x3ff, 5);
            if sel == 1 {
                [c2, c1, c0, one]
            } else {
                [c0, c1, c2, one]
            }
        }
        // U2F10F10F10 under a 2-bit unorm alpha.
        0x9a => {
            let ten = |sh: u32| small_float_half((word32 >> sh) & 0x3ff, 5);
            // The 2-bit alpha over three, as halves.
            let a = [0, 0x3555, 0x3955, one][((word32 >> 30) & 0x3) as usize];
            if sel == 1 {
                [ten(20), ten(10), ten(0), a]
            } else {
                [ten(0), ten(10), ten(20), a]
            }
        }
        _ => return None,
    })
}

/// Guest rows of a packed float format decoded to half
/// texels in `out`, the base and selector judged once a
/// row set rather than a texel. False where the base is
/// not packed float, leaving `out` for the texel decode.
pub(super) fn decode_float_rows(
    base_format: u32,
    sel: u32,
    guest_rows: &[u8],
    desc_bpp: usize,
    out: &mut [u8],
) -> bool {
    if !matches!(base_format, 0x19 | 0x1a | 0x9a) || desc_bpp < 4 {
        return false;
    }
    let one = 0x3c00u16;
    for (guest, at) in guest_rows
        .chunks_exact(desc_bpp)
        .zip(out.chunks_exact_mut(8))
    {
        let word = u32::from_le_bytes([guest[0], guest[1], guest[2], guest[3]]);
        let lanes: [u16; 4] = match base_format {
            0x19 => {
                let m = |sh: u32| {
                    vitars_platform::gpu::se5_lane_to_half((word >> sh) & 0x1ff, word >> 27)
                };
                if sel == 1 {
                    [m(18), m(9), m(0), one]
                } else {
                    [m(0), m(9), m(18), one]
                }
            }
            0x1a => {
                let c0 = small_float_half(word & 0x7ff, 6);
                let c1 = small_float_half((word >> 11) & 0x7ff, 6);
                let c2 = small_float_half((word >> 22) & 0x3ff, 5);
                if sel == 1 {
                    [c2, c1, c0, one]
                } else {
                    [c0, c1, c2, one]
                }
            }
            _ => {
                let ten = |sh: u32| small_float_half((word >> sh) & 0x3ff, 5);
                let a = [0, 0x3555, 0x3955, one][((word >> 30) & 0x3) as usize];
                if sel == 1 {
                    [ten(20), ten(10), ten(0), a]
                } else {
                    [ten(0), ten(10), ten(20), a]
                }
            }
        };
        let packed = u64::from(lanes[0])
            | u64::from(lanes[1]) << 16
            | u64::from(lanes[2]) << 32
            | u64::from(lanes[3]) << 48;
        at.copy_from_slice(&packed.to_le_bytes());
    }
    true
}

/// Every S8 byte as the half lane a sample reads: the
/// shared decoder's signed-normalised value,
/// `((b as i8) as f32 / 127.0).max(-1.0)`, rounded to
/// half by the same encoder, so a table lane is the
/// float lane bit for bit - -128 clamping to -1 whole.
pub(super) fn snorm8_half_table() -> &'static [u16; 256] {
    static TABLE: std::sync::OnceLock<[u16; 256]> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        let mut table = [0u16; 256];
        for (byte, lane) in table.iter_mut().enumerate() {
            *lane =
                vitars_platform::gpu::f32_to_half(((byte as u8 as i8) as f32 / 127.0).max(-1.0));
        }
        table
    })
}

/// One guest texel of an S8 descriptor format - S8,
/// S8S8, S8S8S8S8, S8S8S8 - as half lanes from
/// `table`, routed by the selector exactly as the
/// shared decoder routes them, fills included. `None`
/// for a base whose lanes are not S8 bytes.
fn decode_snorm8_texel(
    table: &[u16; 256],
    base_format: u32,
    sel: u32,
    guest: &[u8],
) -> Option<[u16; 4]> {
    let lane = |i: usize| table[guest.get(i).copied().unwrap_or(0) as usize];
    let (zero, one) = (table[0], table[0x7f]);
    Some(match base_format {
        // S8 under SWIZZLE1.
        0x01 => {
            let r = lane(0);
            match sel {
                0 => [r, zero, zero, one],
                1 => [r, zero, zero, zero],
                2 => [r, one, one, one],
                3 => [r, r, r, r],
                4 => [r, r, r, zero],
                5 => [r, r, r, one],
                6 => [zero, zero, zero, r],
                _ => [one, one, one, r],
            }
        }
        // S8S8 under SWIZZLE2.
        0x08 => {
            let (r, g) = (lane(0), lane(1));
            match sel {
                1 => [r, g, zero, zero],
                2 => [r, r, r, g],
                3 => [g, g, g, r],
                4 => [r, g, r, g],
                5 => [g, r, zero, zero],
                _ => [r, g, zero, one],
            }
        }
        // S8S8S8S8 under SWIZZLE4.
        0x0d => swizzle4_u16(lane(0), lane(1), lane(2), lane(3), sel),
        // S8S8S8: opaque, selector 1 swaps the outer lanes.
        0x99 => {
            if sel == 1 {
                [lane(2), lane(1), lane(0), one]
            } else {
                [lane(0), lane(1), lane(2), one]
            }
        }
        _ => return None,
    })
}

/// Guest rows of an S8 descriptor decoded to half
/// texels in `out`, the table fetched once a row set
/// rather than a texel. False where the base is not
/// S8, leaving `out` for the float decode.
pub(super) fn decode_snorm8_rows(
    base_format: u32,
    sel: u32,
    guest_rows: &[u8],
    desc_bpp: usize,
    out: &mut [u8],
) -> bool {
    if !matches!(base_format, 0x01 | 0x08 | 0x0d | 0x99) {
        return false;
    }
    let table = snorm8_half_table();
    for (texel, dst) in guest_rows
        .chunks_exact(desc_bpp)
        .zip(out.chunks_exact_mut(8))
    {
        let lanes =
            decode_snorm8_texel(table, base_format, sel, texel).expect("S8 base checked above");
        for (lane, dst) in lanes.iter().zip(dst.chunks_exact_mut(2)) {
            dst.copy_from_slice(&lane.to_le_bytes());
        }
    }
    true
}

/// One S16 lane as the half a sample reads: its
/// signed-normalised value over 32767, clamped at -1,
/// rounded to half on the integers alone. The
/// magnitude's leading bit names the half exponent
/// field - the value sits below the next power of two
/// whole, the largest magnitude spelling one itself -
/// and the significand is the magnitude scaled by
/// 2^(25-field) over 32767, rounded to nearest even,
/// a lone unit landing in the subnormals. One
/// magnitude is spelled by name: 32759 over 32767 sits
/// just below the midpoint under one, where the f32
/// quotient the shared decoder forms rounds up onto
/// that midpoint and ties to one, so the float
/// spelling reads one there and the direct scaling
/// alone would read the half below it. Dividing in
/// f32 and narrowing back priced every lane of an
/// S16 surface's substitute reconstruction, four
/// lanes a texel at S16S16S16S16.
fn snorm16_half(raw: u16) -> u16 {
    let value = raw as i16;
    if value == i16::MIN {
        return 0xbc00;
    }
    let sign = if value < 0 { 0x8000 } else { 0 };
    let magnitude = u32::from(value.unsigned_abs());
    match magnitude {
        0 => 0,
        32759 | 32767 => sign | 0x3c00,
        1 => sign | 512,
        _ => {
            let field = 31 - magnitude.leading_zeros();
            let scaled = magnitude << (25 - field);
            let mut significand = scaled / 32767;
            let remainder = scaled % 32767;
            if 2 * remainder > 32767 || (2 * remainder == 32767 && significand & 1 == 1) {
                significand += 1;
            }
            if significand == 2048 {
                sign | (((field + 1) << 10) as u16)
            } else {
                sign | ((field << 10) | (significand - 1024)) as u16
            }
        }
    }
}

/// One S32 lane as the half a sample reads: its
/// signed-normalised value over 2^31-1, clamped at
/// -1. The shared decoder forms that quotient in f64,
/// narrows it to f32 and narrows again to half, and
/// the intermediate f32 rounding is observable at the
/// half midpoints, so the spelling rounds the ratio
/// to a 24-bit significand on the integers - the
/// magnitude scaled by 2^(54-leading bit) over
/// 2^31-1, rounded to nearest even - and spells the
/// f32 those bits name for the one narrowing left.
/// The f64 division priced every texel of an S32
/// surface's substitute reconstruction.
fn snorm32_half(raw: u32) -> u16 {
    let value = raw as i32;
    if value == i32::MIN {
        return 0xbc00;
    }
    let sign = if value < 0 { 0x8000_0000 } else { 0 };
    let magnitude = u64::from(value.unsigned_abs());
    if magnitude == 0 {
        return 0;
    }
    if magnitude == 0x7fff_ffff {
        return (sign >> 16) as u16 | 0x3c00;
    }
    let lead = 63 - magnitude.leading_zeros();
    let scaled = magnitude << (54 - lead);
    let mut significand = scaled / 0x7fff_ffff;
    let remainder = scaled % 0x7fff_ffff;
    if 2 * remainder > 0x7fff_ffff || (2 * remainder == 0x7fff_ffff && significand & 1 == 1) {
        significand += 1;
    }
    let mut exponent = lead as i32 - 31;
    if significand == 1 << 24 {
        significand >>= 1;
        exponent += 1;
    }
    let bits = sign | (((exponent + 127) as u32) << 23) | (significand as u32 - (1 << 23));
    vitars_platform::gpu::f32_to_half(f32::from_bits(bits))
}

/// A positive ratio at or below one as the half it
/// rounds to, nearest even, on the integers: the
/// compile-time spelling behind the S5 and U6 tables
/// below, whose lanes are finite and small.
const fn ratio_half(numerator: u32, denominator: u32) -> u16 {
    if numerator == 0 {
        return 0;
    }
    if numerator >= denominator {
        return 0x3c00;
    }
    // The exponent field whose binade holds the ratio,
    // judged by cross-multiplying its bounds.
    let mut field = 15u32;
    while numerator << (15 - field) < denominator {
        field -= 1;
    }
    while numerator << (14 - field) >= denominator {
        field += 1;
    }
    let scaled = numerator << (25 - field);
    let mut significand = scaled / denominator;
    let remainder = scaled % denominator;
    if 2 * remainder > denominator || (2 * remainder == denominator && significand & 1 == 1) {
        significand += 1;
    }
    if significand == 2048 {
        ((field + 1) << 10) as u16
    } else {
        ((field << 10) | (significand - 1024)) as u16
    }
}

/// Every S5 lane as the half a sample reads: its
/// signed value over 15, clamped at -1, tabled by
/// [`ratio_half`] at compile time, as the S8 halves
/// are tabled beside their decode.
const S5_HALF: [u16; 32] = {
    let mut table = [0u16; 32];
    let mut lane = 0;
    while lane < 32 {
        table[lane] = if lane == 16 {
            0xbc00
        } else if lane > 16 {
            0x8000 | ratio_half(32 - lane as u32, 15)
        } else {
            ratio_half(lane as u32, 15)
        };
        lane += 1;
    }
    table
};

/// Every U6 lane as the half a sample reads: its
/// value over 63, tabled by [`ratio_half`] at compile
/// time beside [`S5_HALF`].
const U6_HALF: [u16; 64] = {
    let mut table = [0u16; 64];
    let mut lane = 0;
    while lane < 64 {
        table[lane] = ratio_half(lane as u32, 63);
        lane += 1;
    }
    table
};

/// Route one half lane to RGBA per SWIZZLE1, the
/// fills the shared decoder routes beside it.
fn swizzle1_half(r: u16, sel: u32) -> [u16; 4] {
    let (zero, one) = (0, 0x3c00);
    match sel {
        0 => [r, zero, zero, one],
        1 => [r, zero, zero, zero],
        2 => [r, one, one, one],
        3 => [r, r, r, r],
        4 => [r, r, r, zero],
        5 => [r, r, r, one],
        6 => [zero, zero, zero, r],
        _ => [one, one, one, r],
    }
}

/// Route two half lanes to RGBA per SWIZZLE2, the
/// fills the shared decoder routes beside them.
fn swizzle2_half(r: u16, g: u16, sel: u32) -> [u16; 4] {
    let (zero, one) = (0, 0x3c00);
    match sel {
        1 => [r, g, zero, zero],
        2 => [r, r, r, g],
        3 => [g, g, g, r],
        4 => [r, g, r, g],
        5 => [g, r, zero, zero],
        _ => [r, g, zero, one],
    }
}

/// One guest texel of a wide descriptor format as the
/// half lanes a sample reads: the same routing and
/// fills the shared unclamped decoder routes, signed
/// lanes keeping their sign, each lane widened on
/// the bits or the integers rather than through that
/// decoder's f32 lanes and back. A lane past the
/// half range rounds to infinity, as the float
/// attachment spelling does. The S8 bases take the
/// table above: every lane they spell is one of its
/// 256 halves. A signed block base has no guest
/// texel of its own and reads zero, as the shared
/// decoder's refusal landed it.
pub(super) fn decode_wide_descriptor_texel(base_format: u32, sel: u32, guest: &[u8]) -> [u16; 4] {
    if let Some(lanes) = decode_snorm8_texel(snorm8_half_table(), base_format, sel, guest) {
        return lanes;
    }
    // The packed small-float and shared-exponent bases
    // widen lane by lane on the bits: through the shared
    // f32 decoder and back to half priced every texel of
    // a float surface's substitute reconstruction, where
    // the encode beside it had already paid a conversion
    // a lane.
    if base_format == 0x19 {
        let byte = |i: usize| guest.get(i).copied().unwrap_or(0);
        let word32 = u32::from_le_bytes([byte(0), byte(1), byte(2), byte(3)]);
        let m = |sh: u32| {
            vitars_platform::gpu::se5_lane_to_half((word32 >> sh) & 0x1ff, word32 >> 27)
        };
        return if sel == 1 {
            [m(18), m(9), m(0), 0x3c00]
        } else {
            [m(0), m(9), m(18), 0x3c00]
        };
    }
    if matches!(base_format, 0x1a | 0x9a) {
        let byte = |i: usize| guest.get(i).copied().unwrap_or(0);
        let word32 = u32::from_le_bytes([byte(0), byte(1), byte(2), byte(3)]);
        let one = 0x3c00;
        return if base_format == 0x1a {
            let c0 = small_float_half(word32 & 0x7ff, 6);
            let c1 = small_float_half((word32 >> 11) & 0x7ff, 6);
            let c2 = small_float_half((word32 >> 22) & 0x3ff, 5);
            if sel == 1 {
                [c2, c1, c0, one]
            } else {
                [c0, c1, c2, one]
            }
        } else {
            let ten = |sh: u32| small_float_half((word32 >> sh) & 0x3ff, 5);
            // The 2-bit alpha over three, as halves.
            let a = [0, 0x3555, 0x3955, one][((word32 >> 30) & 0x3) as usize];
            if sel == 1 {
                [ten(20), ten(10), ten(0), a]
            } else {
                [ten(0), ten(10), ten(20), a]
            }
        };
    }
    // The remaining wide bases widen lane by lane
    // beside the packed spellings: F16 lanes are the
    // half texel whole but for a NaN, whose payload
    // the shared decoder's widening canonicalises
    // before the narrowing lands it; F32 narrows once
    // with its fills spelled as halves rather than
    // converted beside it; S16 and S32 spell their
    // normalised ratios on the integers; and S5S5U6
    // reads its finite lanes from their tables.
    // Through the shared f32 decoder and back priced
    // every texel of these surfaces' substitute
    // reconstruction - a division a signed lane, a
    // widening and a narrowing a float lane, and the
    // fills converted a texel with them.
    let byte = |i: usize| guest.get(i).copied().unwrap_or(0);
    let word16 = |i: usize| u16::from_le_bytes([byte(i * 2), byte(i * 2 + 1)]);
    let word32 = u32::from_le_bytes([byte(0), byte(1), byte(2), byte(3)]);
    let half = |raw: u16| {
        if raw & 0x7c00 == 0x7c00 && raw & 0x03ff != 0 {
            (raw & 0x8000) | 0x7e00
        } else {
            raw
        }
    };
    match base_format {
        0x0b => swizzle1_half(half(word16(0)), sel),
        0x0a => swizzle1_half(snorm16_half(word16(0)), sel),
        0x11 => swizzle2_half(half(word16(0)), half(word16(1)), sel),
        0x10 => swizzle2_half(snorm16_half(word16(0)), snorm16_half(word16(1)), sel),
        0x12 => swizzle1_half(
            vitars_platform::gpu::f32_to_half(f32::from_bits(word32)),
            sel,
        ),
        // F32M by magnitude: the sign bit is a flag,
        // cleared before the one narrowing.
        0x13 => swizzle1_half(
            vitars_platform::gpu::f32_to_half(f32::from_bits(word32 & 0x7fff_ffff)),
            sel,
        ),
        0x18 => swizzle1_half(snorm32_half(word32), sel),
        0x06 => {
            let w = u32::from(word16(0));
            let hi = S5_HALF[((w >> 11) & 0x1f) as usize];
            let mid = S5_HALF[((w >> 6) & 0x1f) as usize];
            let lo = U6_HALF[(w & 0x3f) as usize];
            if sel == 1 {
                [hi, mid, lo, 0x3c00]
            } else {
                [lo, mid, hi, 0x3c00]
            }
        }
        0x1d => swizzle4_u16(
            snorm16_half(word16(0)),
            snorm16_half(word16(1)),
            snorm16_half(word16(2)),
            snorm16_half(word16(3)),
            sel,
        ),
        _ => [0; 4],
    }
}
