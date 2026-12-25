//! Guest texel encode and decode: one texel between its
//! RGBA bytes and the guest format spelling at a selector.

use super::*;

use crate::gxm::{f32_to_half, half_to_f32};

/// An 8-bit surface's texel from its RGBA bytes: the
/// inverse of the equivalent texture format's decode at
/// the same selector, quantised as the core writeback
/// quantises where it has an encoder.
pub(super) fn encode_texel_bytes(base: u32, sel: u32, px: &[u8], out: &mut [u8]) {
    let (r, g, b, a) = (px[0], px[1], px[2], px[3]);
    let v = |c: u8| c as f32 / 255.0;
    match base {
        // Four byte lanes permuted by the selector.
        0x0000_0000 | 0xD080_0000 | 0xE080_0000 => {
            put(out, &inverse_swizzle4([r, g, b, a], sel));
        }
        0x1000_0000 => {
            // U8U8U8: BGR at selector 0, RGB at 1.
            if sel == 1 {
                put(out, &[b, g, r]);
            } else {
                put(out, &[r, g, b]);
            }
        }
        0x3000_0000 => {
            // U5U6U5.
            let (hi, lo) = if sel == 0 { (b, r) } else { (r, b) };
            let w = (quantise(hi, 31) << 11) | (quantise(g, 63) << 5) | quantise(lo, 31);
            put(out, &(w as u16).to_le_bytes());
        }
        0x4000_0000 => {
            // U1U5U5U5.
            let (hi, mid, lo) = if sel == 1 { (r, g, b) } else { (b, g, r) };
            let w = (quantise(a, 1) << 15)
                | (quantise(hi, 31) << 10)
                | (quantise(mid, 31) << 5)
                | quantise(lo, 31);
            put(out, &(w as u16).to_le_bytes());
        }
        0x5000_0000 => {
            // U4U4U4U4: nibble lanes in memory order.
            let lanes = inverse_swizzle4([r, g, b, a], sel);
            let w = quantise(lanes[0], 15)
                | (quantise(lanes[1], 15) << 4)
                | (quantise(lanes[2], 15) << 8)
                | (quantise(lanes[3], 15) << 12);
            put(out, &(w as u16).to_le_bytes());
        }
        0x6000_0000 => {
            // U8U3U3U2: lanes MSB to LSB 8/3/3/2.
            let lanes = inverse_swizzle4([r, g, b, a], sel);
            let w = (lanes[3] as u32) << 8
                | (quantise(lanes[2], 7) << 5)
                | (quantise(lanes[1], 7) << 2)
                | quantise(lanes[0], 3);
            put(out, &(w as u16).to_le_bytes());
        }
        0xF000_0000 => put(out, &f32_to_half(v(r)).to_le_bytes()),
        0x0080_0000 => {
            put(out, &f32_to_half(v(r)).to_le_bytes());
            put(&mut out[2..], &f32_to_half(v(g)).to_le_bytes());
        }
        0x1080_0000 => put(out, &v(r).to_le_bytes()),
        0x2080_0000 => put(out, &snorm(r, 32767).to_le_bytes()),
        0x3080_0000 => {
            put(out, &snorm(r, 32767).to_le_bytes());
            put(&mut out[2..], &snorm(g, 32767).to_le_bytes());
        }
        0x4080_0000 => put(out, &((r as u16) * 257).to_le_bytes()),
        0x5080_0000 => {
            put(out, &((r as u16) * 257).to_le_bytes());
            put(&mut out[2..], &((g as u16) * 257).to_le_bytes());
        }
        0x6080_0000 => {
            // U2U10U10U10.
            let (hi, mid, lo) = if sel == 1 { (r, g, b) } else { (b, g, r) };
            let w = (quantise(a, 3) << 30)
                | (quantise(hi, 1023) << 20)
                | (quantise(mid, 1023) << 10)
                | quantise(lo, 1023);
            put(out, &w.to_le_bytes());
        }
        // The single-channel family takes red, in memory
        // order. S8's byte is the raw lane the decoder
        // routes, as the core decoder reads it.
        0x8080_0000 | 0x9080_0000 => out[0] = r,
        0xA080_0000 => {
            // S5S5U6: signed 5-bit lanes over a 6-bit lane.
            let (hi, lo) = if sel == 1 { (r, b) } else { (b, r) };
            let w = (signed5(hi) << 11) | (signed5(g) << 6) | quantise(lo, 63);
            put(out, &(w as u16).to_le_bytes());
        }
        0xB080_0000 => put(out, &[r, g]),
        0xC080_0000 => {
            out[0] = snorm(r, 127) as u8;
            out[1] = snorm(g, 127) as u8;
        }
        0x2100_0000 => {
            let (l0, l1, l2) = if sel == 1 { (b, g, r) } else { (r, g, b) };
            let w = unsigned_float(v(l0), 6)
                | (unsigned_float(v(l1), 6) << 11)
                | (unsigned_float(v(l2), 5) << 22);
            put(out, &w.to_le_bytes());
        }
        0x3100_0000 => put(out, &encode_se5([r, g, b], sel).to_le_bytes()),
        0x4100_0000 => {
            // U2F10F10F10 from bytes: the lane word whose
            // decode is nearest the byte, as the core
            // writeback tables it.
            let table = ten_bit_nearest();
            let (hi, mid, lo) = if sel == 1 { (r, g, b) } else { (b, g, r) };
            let w = (quantise(a, 3) << 30)
                | ((table[hi as usize] as u32) << 20)
                | ((table[mid as usize] as u32) << 10)
                | table[lo as usize] as u32;
            put(out, &w.to_le_bytes());
        }
        _ => {}
    }
}

/// `c` quantised to `max`, rounded as the core writeback
/// rounds its packed lanes.
pub(super) fn quantise(c: u8, max: u32) -> u32 {
    (c as u32 * max + 127) / 255
}

/// `c` as a signed-normalised lane of maximum `max`: the
/// attachment holds only the positive half, which is the
/// half the decoder maps back onto the byte range.
pub(super) fn snorm(c: u8, max: i32) -> i16 {
    ((c as i32 * max + 127) / 255) as i16
}

/// `c` as a signed 5-bit lane, the inverse of the
/// decoder's [-1, 1] to byte mapping.
pub(super) fn signed5(c: u8) -> u32 {
    let s = ((c as f32 / 255.0 * 2.0 - 1.0) * 15.0).round() as i32;
    (s.clamp(-15, 15) as u32) & 0x1f
}

/// SE5M9M9M9: three 9-bit mantissas under a shared 5-bit
/// exponent, the finest exponent the largest channel
/// fits, so the decode lands nearest the rendered bytes.
/// SE5M9M9M9 from float lanes in memory order: the
/// finest exponent the largest lane fits, negatives
/// clamped to zero as the format has no sign.
pub(super) fn encode_se5_float(lanes: [f32; 3]) -> u32 {
    for exp in 0..=31u32 {
        let scale = f32::from_bits((151 - exp) << 23);
        let m = lanes.map(|v| (v.max(0.0) * scale).round() as u32);
        if m.iter().all(|m| *m <= 0x1ff) {
            return (exp << 27) | (m[2] << 18) | (m[1] << 9) | m[0];
        }
    }
    (31 << 27) | (0x1ff << 18) | (0x1ff << 9) | 0x1ff
}

pub(super) fn encode_se5(rgb: [u8; 3], sel: u32) -> u32 {
    // Mantissa lanes in memory order, low to high.
    let lanes = if sel == 1 {
        [rgb[2], rgb[1], rgb[0]]
    } else {
        rgb
    };
    for exp in 0..=31u32 {
        let scale = f32::from_bits((151 - exp) << 23);
        let m = lanes.map(|c| (c as f32 / 255.0 * scale).round() as u32);
        if m.iter().all(|m| *m <= 0x1ff) {
            return (exp << 27) | (m[2] << 18) | (m[1] << 9) | m[0];
        }
    }
    0
}

/// `v` as an unsigned small float - 5 exponent bits (bias
/// 15) over `mant` mantissa bits, no sign - rounded to
/// nearest, as the core writeback packs the float lanes.
pub(super) fn unsigned_float(v: f32, mant: u32) -> u32 {
    if v.is_nan() || v <= 0.0 {
        return 0;
    }
    let max_finite = (30 << mant) | ((1 << mant) - 1);
    let bits = v.to_bits();
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let frac = bits & 0x7f_ffff;
    let (full, shift) = if exp >= 1 {
        ((exp as u32) << 23 | frac, 23 - mant)
    } else {
        let s = (23 - mant) as i32 + 1 - exp;
        if s >= 32 {
            return 0;
        }
        (frac | 0x80_0000, s as u32)
    };
    let r = (full + (1 << (shift - 1))) >> shift;
    r.min(max_finite)
}

/// For each byte, the 10-bit float word whose decode is
/// nearest it; ties take the smaller word.
pub(super) fn ten_bit_nearest() -> &'static [u16; 256] {
    static T: std::sync::OnceLock<[u16; 256]> = std::sync::OnceLock::new();
    T.get_or_init(|| {
        let mut best = [0u16; 256];
        let mut err = [i32::MAX; 256];
        for word in 0u16..1024 {
            let decoded = decode_ten_bit_float(word) as i32;
            for (c, (b, e)) in best.iter_mut().zip(err.iter_mut()).enumerate() {
                let d = (decoded - c as i32).abs();
                if d < *e {
                    *e = d;
                    *b = word;
                }
            }
        }
        best
    })
}

/// One 10-bit lane of U2F10F10F10 as the decoder reads it.
pub(super) fn ten_bit_float(bits: u16) -> f32 {
    let (exp, mant) = (bits >> 5, bits & 0x1f);
    // Powers of two by exponent field, exact as `powi`.
    if exp == 0 {
        mant as f32 * f32::from_bits(108 << 23)
    } else {
        (1.0 + mant as f32 / 32.0) * f32::from_bits(((exp as u32) + 112) << 23)
    }
}

pub(super) fn decode_ten_bit_float(bits: u16) -> u8 {
    (ten_bit_float(bits).clamp(0.0, 1.0) * 255.0).round() as u8
}

/// One unsigned small-float lane - 5 exponent bits (bias
/// 15) over `mant_bits` mantissa bits, no sign - as the
/// decoder reads it.
pub(super) fn small_float(bits: u32, mant_bits: u32) -> f32 {
    let exp = bits >> mant_bits;
    let mant = bits & ((1 << mant_bits) - 1);
    let scale = (1u32 << mant_bits) as f32;
    if exp == 0 {
        mant as f32 / scale * f32::from_bits(113 << 23)
    } else {
        (1.0 + mant as f32 / scale) * f32::from_bits((exp + 112) << 23)
    }
}

// Descriptor decode: guest bytes to seam texel, mirroring
// the core texture decoder's uncompressed arms.

pub(super) fn decode_texel(base_format: u32, sel: u32, seam: TexelSeam, guest: &[u8], out: &mut [u8]) {
    match seam {
        TexelSeam::Rgba16Float if descriptor_is_wide(base_format) => {
            let lanes = decode_wide_descriptor_texel(base_format, sel, guest);
            for (i, l) in lanes.iter().enumerate() {
                out[i * 2..i * 2 + 2].copy_from_slice(&l.to_le_bytes());
            }
        }
        TexelSeam::Rgba16Float => {
            let lane = |i: usize| {
                u16::from_le_bytes([
                    guest.get(i * 2).copied().unwrap_or(0),
                    guest.get(i * 2 + 1).copied().unwrap_or(0),
                ])
            };
            for (i, l) in swizzle4_u16(lane(0), lane(1), lane(2), lane(3), sel)
                .iter()
                .enumerate()
            {
                out[i * 2..i * 2 + 2].copy_from_slice(&l.to_le_bytes());
            }
        }
        TexelSeam::Rg32Float => out.copy_from_slice(&guest[..8]),
        TexelSeam::Rgba8 => out.copy_from_slice(&decode_rgba8(base_format, sel, guest)),
    }
}

pub(super) fn decode_rgba8(base_format: u32, sel: u32, guest: &[u8]) -> [u8; 4] {
    let byte = |i: usize| guest.get(i).copied().unwrap_or(0);
    let word16 = |i: usize| u16::from_le_bytes([byte(i * 2), byte(i * 2 + 1)]);
    let word32 = |i: usize| {
        u32::from_le_bytes([
            byte(i * 4),
            byte(i * 4 + 1),
            byte(i * 4 + 2),
            byte(i * 4 + 3),
        ])
    };
    let clamp_byte = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
    match base_format {
        // U8U8U8 / S8S8S8: opaque, BGR at selector 0.
        0x98 | 0x99 => {
            let (b0, b1, b2) = (byte(0), byte(1), byte(2));
            if sel == 1 {
                [b2, b1, b0, 255]
            } else {
                [b0, b1, b2, 255]
            }
        }
        // Two 16-bit lanes: U16U16 / S16S16 / F16F16.
        0x0f..=0x11 => {
            let lane = |i: usize| {
                let raw = word16(i);
                let v = match base_format {
                    0x0f => raw as f32 / 65535.0,
                    0x10 => ((raw as i16) as f32 / 32767.0).max(0.0),
                    _ => half_to_f32(raw),
                };
                clamp_byte(v)
            };
            swizzle2(lane(0), lane(1), sel)
        }
        // Single 32-bit lane: F32 / F32M / U32 / S32.
        0x12 | 0x13 | 0x17 | 0x18 => {
            let raw = word32(0);
            let v = match base_format {
                0x12 => f32::from_bits(raw),
                0x13 => f32::from_bits(raw).abs(),
                0x17 => raw as f32 / u32::MAX as f32,
                _ => ((raw as i32) as f32 / i32::MAX as f32).max(0.0),
            };
            swizzle1(clamp_byte(v), sel)
        }
        // X8U24: stencil byte over 24-bit depth.
        0x15 => {
            let raw = word32(0);
            let d = ((raw & 0x00ff_ffff) as f32 / 16_777_215.0 * 255.0).round() as u8;
            let s = (raw >> 24) as u8;
            if sel == 1 {
                [d, s, 0, 255]
            } else {
                [s, d, 0, 255]
            }
        }
        // U2U10U10U10.
        0x0e => {
            let w = word32(0);
            let ten = |sh: u32| ((((w >> sh) & 0x3ff) as f32 / 1023.0) * 255.0).round() as u8;
            let a = (((w >> 30) & 0x3) as f32 / 3.0 * 255.0).round() as u8;
            if sel == 1 {
                [ten(20), ten(10), ten(0), a]
            } else {
                [ten(0), ten(10), ten(20), a]
            }
        }
        // U2F10F10F10.
        0x9a => {
            let w = word32(0);
            let ten = |sh: u32| decode_ten_bit_float(((w >> sh) & 0x3ff) as u16);
            let a = (((w >> 30) & 0x3) as f32 / 3.0 * 255.0).round() as u8;
            if sel == 1 {
                [ten(20), ten(10), ten(0), a]
            } else {
                [ten(0), ten(10), ten(20), a]
            }
        }
        // F11F11F10.
        0x1a => {
            let w = word32(0);
            let c0 = small_float(w & 0x7ff, 6);
            let c1 = small_float((w >> 11) & 0x7ff, 6);
            let c2 = small_float((w >> 22) & 0x3ff, 5);
            if sel == 1 {
                [clamp_byte(c2), clamp_byte(c1), clamp_byte(c0), 255]
            } else {
                [clamp_byte(c0), clamp_byte(c1), clamp_byte(c2), 255]
            }
        }
        // SE5M9M9M9.
        0x19 => {
            let w = word32(0);
            let scale = f32::from_bits(((w >> 27) + 103) << 23);
            let m = |sh: u32| (((w >> sh) & 0x1ff) as f32 * scale).clamp(0.0, 1.0);
            if sel == 1 {
                [clamp_byte(m(18)), clamp_byte(m(9)), clamp_byte(m(0)), 255]
            } else {
                [clamp_byte(m(0)), clamp_byte(m(9)), clamp_byte(m(18)), 255]
            }
        }
        // Four byte lanes: U8U8U8U8 and its siblings.
        0x0c..=0x1a => swizzle4(byte(0), byte(1), byte(2), byte(3), sel),
        // U8U3U3U2.
        0x03 => {
            let w = word16(0);
            let b3 = (w >> 8) as u8;
            let b2 = ((((w >> 5) & 0x7) as u32 * 255) / 7) as u8;
            let b1 = ((((w >> 2) & 0x7) as u32 * 255) / 7) as u8;
            let b0 = (((w & 0x3) as u32 * 255) / 3) as u8;
            swizzle4(b0, b1, b2, b3, sel)
        }
        // S5S5U6.
        0x06 => {
            let w = word16(0);
            let s5 = |v: u32| {
                let s = if v & 0x10 != 0 {
                    v as i32 - 32
                } else {
                    v as i32
                };
                (((s as f32 / 15.0).clamp(-1.0, 1.0) * 0.5 + 0.5) * 255.0).round() as u8
            };
            let hi = s5((w >> 11) as u32 & 0x1f);
            let mid = s5((w >> 6) as u32 & 0x1f);
            let lo = (((w & 0x3f) as u32 * 255) / 63) as u8;
            if sel == 1 {
                [hi, mid, lo, 255]
            } else {
                [lo, mid, hi, 255]
            }
        }
        // Two byte lanes: U8U8 / S8S8.
        0x07 | 0x08 => {
            let lane = |b: u8| {
                if base_format == 0x08 {
                    (((b as i8) as f32 / 127.0).max(0.0) * 255.0).round() as u8
                } else {
                    b
                }
            };
            swizzle2(lane(byte(0)), lane(byte(1)), sel)
        }
        // Single 16-bit lane: U16 / S16 / F16.
        0x09..=0x0b => {
            let raw = word16(0);
            let lane = match base_format {
                0x09 => unorm16_to_u8(raw),
                0x0a => snorm16_to_u8(raw),
                _ => clamp_byte(half_to_f32(raw)),
            };
            swizzle1(lane, sel)
        }
        // Two 32-bit lanes on the byte seam: U32U32, and
        // F32F32 spelled off its seam, which the seam check
        // refuses before here.
        0x1e | 0x1f => {
            let lane = |i: usize| {
                let raw = word32(i);
                let v = if base_format == 0x1e {
                    f32::from_bits(raw)
                } else {
                    raw as f32 / u32::MAX as f32
                };
                clamp_byte(v)
            };
            swizzle2(lane(0), lane(1), sel)
        }
        // U1U5U5U5.
        0x04 => {
            let w = word16(0);
            let a = if w & 0x8000 != 0 { 255 } else { 0 };
            let hi = (((w >> 10) & 0x1f) as u32 * 255 / 31) as u8;
            let mid = (((w >> 5) & 0x1f) as u32 * 255 / 31) as u8;
            let lo = ((w & 0x1f) as u32 * 255 / 31) as u8;
            if sel == 1 {
                [hi, mid, lo, a]
            } else {
                [lo, mid, hi, a]
            }
        }
        // U5U6U5.
        0x05 => {
            let w = word16(0);
            let hi = (((w >> 11) & 0x1f) as u32 * 255 / 31) as u8;
            let g = (((w >> 5) & 0x3f) as u32 * 255 / 63) as u8;
            let lo = ((w & 0x1f) as u32 * 255 / 31) as u8;
            if sel == 0 {
                [lo, g, hi, 255]
            } else {
                [hi, g, lo, 255]
            }
        }
        // U4U4U4U4.
        0x02 => {
            let w = word16(0);
            let n = |sh: u32| (((w >> sh) & 0xf) as u32 * 255 / 15) as u8;
            swizzle4(n(0), n(4), n(8), n(12), sel)
        }
        // Four 16-bit lanes on the byte seam: U16U16U16U16
        // and S16S16S16S16; F16F16F16F16 rides the half
        // seam and never reaches here.
        0x1b..=0x1d => {
            let lane = |i: usize| {
                let raw = word16(i);
                match base_format {
                    0x1b => clamp_byte(half_to_f32(raw)),
                    0x1c => unorm16_to_u8(raw),
                    _ => snorm16_to_u8(raw),
                }
            };
            swizzle4(lane(0), lane(1), lane(2), lane(3), sel)
        }
        // Single byte lane: U8 / S8, the raw byte routed.
        0x00 | 0x01 => swizzle1(byte(0), sel),
        _ => [255, 0, 255, 255],
    }
}

pub(super) fn unorm16_to_u8(raw: u16) -> u8 {
    ((raw as u32 * 255 + 32767) / 65535) as u8
}

pub(super) fn snorm16_to_u8(raw: u16) -> u8 {
    let v = raw as i16;
    if v <= 0 {
        return 0;
    }
    ((v as u32 * 255 + 16383) / 32767) as u8
}

/// Route one lane to RGBA per SWIZZLE1, naming its
/// components high to low as the core decoder reads them.
pub(super) fn swizzle1(r: u8, sel: u32) -> [u8; 4] {
    match sel {
        0 => [r, 0, 0, 255],
        1 => [r, 0, 0, 0],
        2 => [r, 255, 255, 255],
        3 => [r, r, r, r],
        4 => [r, r, r, 0],
        5 => [r, r, r, 255],
        6 => [0, 0, 0, r],
        _ => [255, 255, 255, r],
    }
}

/// Route two lanes to RGBA per SWIZZLE2, high to low.
pub(super) fn swizzle2(r: u8, g: u8, sel: u32) -> [u8; 4] {
    match sel {
        1 => [r, g, 0, 0],
        2 => [r, r, r, g],
        3 => [g, g, g, r],
        4 => [r, g, r, g],
        5 => [g, r, 0, 0],
        _ => [r, g, 0, 255],
    }
}

/// Permute memory-order lanes into RGBA per SWIZZLE4.
pub(super) fn swizzle4(b0: u8, b1: u8, b2: u8, b3: u8, sel: u32) -> [u8; 4] {
    match sel {
        1 => [b2, b1, b0, b3],
        2 => [b3, b2, b1, b0],
        3 => [b1, b2, b3, b0],
        _ => [b0, b1, b2, b3],
    }
}

pub(super) fn swizzle4_u16(l0: u16, l1: u16, l2: u16, l3: u16, sel: u32) -> [u16; 4] {
    match sel {
        1 => [l2, l1, l0, l3],
        2 => [l3, l2, l1, l0],
        3 => [l1, l2, l3, l0],
        _ => [l0, l1, l2, l3],
    }
}

/// Memory-order lanes whose SWIZZLE4 decode is `rgba`.
pub(super) fn inverse_swizzle4(rgba: [u8; 4], sel: u32) -> [u8; 4] {
    let [r, g, b, a] = rgba;
    match sel {
        1 => [b, g, r, a],
        2 => [a, b, g, r],
        3 => [a, r, g, b],
        _ => [r, g, b, a],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every colour format, encoded from its attachment and
    /// decoded through the texture form of the same format
    /// at the same selector, reads back the rendered
    /// colour within the format's own quantisation. The
    /// table is the colour-to-texture mapping the core
    /// builder uses for a surface's background texture.
    #[test]
    fn colour_formats_round_trip_through_their_texture_form() {
        // (colour base, kind, texture base, selectors,
        // channels carried, tolerance)
        let table: &[(u32, ColourKind, u32, &[u32], [bool; 4], u8)] = &[
            (
                0x0000_0000,
                ColourKind::Unorm8,
                0x0c,
                &[0, 1, 2, 3],
                [true; 4],
                0,
            ),
            (
                0x1000_0000,
                ColourKind::Unorm8,
                0x98,
                &[0, 1],
                [true, true, true, false],
                0,
            ),
            (
                0x3000_0000,
                ColourKind::Unorm8,
                0x05,
                &[0, 1],
                [true, true, true, false],
                8,
            ),
            (0x4000_0000, ColourKind::Unorm8, 0x04, &[0, 1], [true; 4], 8),
            (
                0x5000_0000,
                ColourKind::Unorm8,
                0x02,
                &[0, 1, 2, 3],
                [true; 4],
                9,
            ),
            (
                0x6000_0000,
                ColourKind::Unorm8,
                0x03,
                &[0, 1, 2, 3],
                [true; 4],
                43,
            ),
            (
                0xF000_0000,
                ColourKind::Float16,
                0x0b,
                &[0],
                [true, false, false, false],
                0,
            ),
            (
                0x0080_0000,
                ColourKind::Float16,
                0x11,
                &[0],
                [true, true, false, false],
                0,
            ),
            (
                0x1080_0000,
                ColourKind::Float16,
                0x12,
                &[0],
                [true, false, false, false],
                0,
            ),
            (
                0x2080_0000,
                ColourKind::Unorm8,
                0x0a,
                &[0],
                [true, false, false, false],
                1,
            ),
            (
                0x3080_0000,
                ColourKind::Unorm8,
                0x10,
                &[0],
                [true, true, false, false],
                1,
            ),
            (
                0x4080_0000,
                ColourKind::Unorm8,
                0x09,
                &[0],
                [true, false, false, false],
                0,
            ),
            (
                0x5080_0000,
                ColourKind::Unorm8,
                0x0f,
                &[0],
                [true, true, false, false],
                0,
            ),
            (0x6080_0000, ColourKind::Unorm8, 0x0e, &[0, 1], [true; 4], 1),
            (
                0x8080_0000,
                ColourKind::Unorm8,
                0x00,
                &[0],
                [true, false, false, false],
                0,
            ),
            (
                0x9080_0000,
                ColourKind::Unorm8,
                0x01,
                &[0],
                [true, false, false, false],
                0,
            ),
            (
                0xA080_0000,
                ColourKind::Unorm8,
                0x06,
                &[0, 1],
                [true, true, true, false],
                9,
            ),
            (
                0xB080_0000,
                ColourKind::Unorm8,
                0x07,
                &[0],
                [true, true, false, false],
                0,
            ),
            (
                0xC080_0000,
                ColourKind::Unorm8,
                0x08,
                &[0],
                [true, true, false, false],
                2,
            ),
            (
                0xD080_0000,
                ColourKind::Unorm8,
                0x14,
                &[0, 1, 2, 3],
                [true; 4],
                0,
            ),
            (
                0xE080_0000,
                ColourKind::Unorm8,
                0x0d,
                &[0, 1, 2, 3],
                [true; 4],
                0,
            ),
            (
                0x2100_0000,
                ColourKind::Float16,
                0x1a,
                &[0, 1],
                [true, true, true, false],
                0,
            ),
            (
                0x3100_0000,
                ColourKind::Unorm8,
                0x19,
                &[0, 1],
                [true, true, true, false],
                2,
            ),
            (
                0x4100_0000,
                ColourKind::Float16,
                0x9a,
                &[0, 1],
                [true; 4],
                0,
            ),
            // The float formats on an 8-bit attachment, the
            // spelling with float targets turned off.
            (
                0xF000_0000,
                ColourKind::Unorm8,
                0x0b,
                &[0],
                [true, false, false, false],
                1,
            ),
            (
                0x0080_0000,
                ColourKind::Unorm8,
                0x11,
                &[0],
                [true, true, false, false],
                1,
            ),
            (
                0x1080_0000,
                ColourKind::Unorm8,
                0x12,
                &[0],
                [true, false, false, false],
                1,
            ),
            (
                0x2100_0000,
                ColourKind::Unorm8,
                0x1a,
                &[0, 1],
                [true, true, true, false],
                4,
            ),
            (0x4100_0000, ColourKind::Unorm8, 0x9a, &[0, 1], [true; 4], 4),
        ];
        for &(base, kind, tex_base, selectors, carried, tolerance) in table {
            // The guest width agrees with the surface pricing.
            assert_eq!(
                guest_bytes_per_pixel(base).map(|bpp| bpp as u32),
                crate::gpu_state::gxm_color_bytes_per_pixel(base),
                "colour format {base:#010x}"
            );
            assert!(encode_supported(kind, base), "colour format {base:#010x}");
            for &sel in selectors {
                let format = base | (sel << 20);
                // A float attachment holds halves; the pixel
                // is (1, 1/2, 1/4, 1) there and the nearest
                // bytes on an 8-bit attachment.
                let (px, want): (Vec<u8>, [u8; 4]) = match kind {
                    ColourKind::Float16 => (
                        [0x3c00u16, 0x3800, 0x3400, 0x3c00]
                            .iter()
                            .flat_map(|h| h.to_le_bytes())
                            .collect(),
                        [255, 128, 64, 255],
                    ),
                    _ => (vec![200, 100, 50, 255], [200, 100, 50, 255]),
                };
                let mut guest = vec![0u8; guest_bytes_per_pixel(base).expect("sized")];
                encode_texel(kind, format, &px, &mut guest);
                let decoded = decode_rgba8(tex_base, sel, &guest);
                for channel in 0..4 {
                    if carried[channel] {
                        assert!(
                            decoded[channel].abs_diff(want[channel]) <= tolerance,
                            "colour format {format:#010x} tex {tex_base:#x} channel \
                             {channel}: decoded {decoded:?}, want {want:?}"
                        );
                    }
                }
            }
        }
        // The raw64 pair: guest words in, the same words
        // out, permuted by the half seam's selector.
        let px: Vec<u8> = (0..8).collect();
        for base in [0x0100_0000, 0x1100_0000] {
            let mut guest = vec![0u8; 8];
            encode_texel(ColourKind::Raw64, base, &px, &mut guest);
            assert_eq!(guest, px);
        }
        let mut out = [0u8; 8];
        decode_texel(0x1b, 1, TexelSeam::Rgba16Float, &px, &mut out);
        assert_eq!(out, [4, 5, 2, 3, 0, 1, 6, 7]);
        decode_texel(0x1e, 0, TexelSeam::Rg32Float, &px, &mut out);
        assert_eq!(out, px[..]);
    }

    /// The S8 table is the float decode bit for bit:
    /// every byte in every lane of every S8 base, at
    /// every selector, against the shared decoder
    /// rounded to half - the path the table replaces.
    #[test]
    fn snorm8_table_matches_float_decode_for_every_byte() {
        let table = snorm8_half_table();
        for byte in 0..=255u8 {
            assert_eq!(
                table[byte as usize],
                vitars_platform::gpu::f32_to_half(((byte as i8) as f32 / 127.0).max(-1.0)),
                "byte {byte:#04x}"
            );
        }
        for base_format in [0x01, 0x08, 0x0d, 0x99] {
            for sel in 0..=7 {
                for byte in 0..=255u8 {
                    // Each lane sweeps all 256 bytes as
                    // `byte` does, at its own phase.
                    let guest = [byte, 255 - byte, byte ^ 0xa5, byte ^ 0x3c];
                    let guest = &guest[..descriptor_bytes(base_format).expect("sized")];
                    let want = vitars_platform::gpu::decode_wide_texel(base_format, sel, guest)
                        .expect("wide base")
                        .map(vitars_platform::gpu::f32_to_half);
                    assert_eq!(
                        decode_wide_descriptor_texel(base_format, sel, guest),
                        want,
                        "base {base_format:#04x} sel {sel} guest {guest:02x?}"
                    );
                }
                // A guest shorter than the texel reads
                // zeroes past its end, as the float
                // decode does.
                for len in 0..descriptor_bytes(base_format).expect("sized") {
                    let guest = [0x80u8, 0x7f, 0xc0, 0x01];
                    let want =
                        vitars_platform::gpu::decode_wide_texel(base_format, sel, &guest[..len])
                            .expect("wide base")
                            .map(vitars_platform::gpu::f32_to_half);
                    assert_eq!(
                        decode_wide_descriptor_texel(base_format, sel, &guest[..len]),
                        want,
                        "base {base_format:#04x} sel {sel} len {len}"
                    );
                }
            }
        }
    }

    /// Synthetic bench: the logged 1440x408 S8S8S8S8
    /// shape decoded to half texels, the float decode
    /// a texel against the table rows, median a round.
    /// Ignored: run explicitly, in the profile named.
    #[test]
    #[ignore = "bench: run explicitly with --ignored"]
    fn bench_snorm8_rows_1440x408() {
        let (width, height) = (1440usize, 408usize);
        let guest: Vec<u8> = (0..width * height * 4)
            .map(|i| (i.wrapping_mul(37).wrapping_add(11) >> 3) as u8)
            .collect();
        let rounds = 30;
        let mut old_out = vec![0u8; width * height * 8];
        let mut new_out = vec![0u8; width * height * 8];
        let mut times = [Vec::new(), Vec::new()];
        for round in 0..rounds + 3 {
            let started = std::time::Instant::now();
            for (texel, dst) in guest.chunks_exact(4).zip(old_out.chunks_exact_mut(8)) {
                let lanes = vitars_platform::gpu::decode_wide_texel(0x0d, 0, texel)
                    .unwrap_or([0.0; 4])
                    .map(vitars_platform::gpu::f32_to_half);
                for (lane, dst) in lanes.iter().zip(dst.chunks_exact_mut(2)) {
                    dst.copy_from_slice(&lane.to_le_bytes());
                }
            }
            std::hint::black_box(&old_out);
            if round >= 3 {
                times[0].push(started.elapsed());
            }
            let started = std::time::Instant::now();
            assert!(decode_snorm8_rows(0x0d, 0, &guest, 4, &mut new_out));
            std::hint::black_box(&new_out);
            if round >= 3 {
                times[1].push(started.elapsed());
            }
        }
        assert_eq!(new_out, old_out);
        for (name, times) in ["float", "table"].into_iter().zip(times.iter_mut()) {
            times.sort();
            eprintln!(
                "bench snorm8 {name} decode 1440x408: median {:.3}ms",
                times[rounds / 2].as_secs_f64() * 1000.0
            );
        }
    }
}
