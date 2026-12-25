//! Decoding one guest texel into its seam form: the
//! descriptor decode mirroring the core texture
//! decoder's uncompressed arms, wide and 8-bit.

use super::super::*;

use crate::gxm::half_to_f32;

// Descriptor decode: guest bytes to seam texel, mirroring
// the core texture decoder's uncompressed arms.

pub(in super::super) fn decode_texel(base_format: u32, sel: u32, seam: TexelSeam, guest: &[u8], out: &mut [u8]) {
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

#[inline]
pub(in super::super) fn decode_rgba8(base_format: u32, sel: u32, guest: &[u8]) -> [u8; 4] {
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
        // Two 16-bit lanes: U16U16 / S16S16 / F16F16,
        // their lanes reduced to the byte on the bits.
        0x0f..=0x11 => {
            let lane = |i: usize| {
                let raw = word16(i);
                match base_format {
                    0x0f => unorm16_to_u8(raw),
                    0x10 => snorm16_to_u8(raw),
                    _ => vitars_platform::gpu::half_lane_to_byte(raw),
                }
            };
            swizzle2(lane(0), lane(1), sel)
        }
        // Single 32-bit lane: F32 / F32M / U32 / S32,
        // its lane reduced to the byte on the bits;
        // F32M clears its flag sign first.
        0x12 | 0x13 | 0x17 | 0x18 => {
            let raw = word32(0);
            let lane = match base_format {
                0x12 => vitars_platform::gpu::f32_lane_to_byte(raw),
                0x13 => vitars_platform::gpu::f32_lane_to_byte(raw & 0x7fff_ffff),
                0x17 => vitars_platform::gpu::unorm32_to_byte(raw),
                _ => vitars_platform::gpu::snorm32_to_byte(raw),
            };
            swizzle1(lane, sel)
        }
        // X8U24: stencil byte over 24-bit depth, the
        // depth reduced to the byte on the bits.
        0x15 => {
            let raw = word32(0);
            let d = vitars_platform::gpu::unorm24_to_byte(raw & 0x00ff_ffff);
            let s = (raw >> 24) as u8;
            if sel == 1 {
                [d, s, 0, 255]
            } else {
                [s, d, 0, 255]
            }
        }
        // U2U10U10U10, its lanes tabled to the byte and
        // the 2-bit alpha by its four bytes.
        0x0e => {
            let w = word32(0);
            let ten = |sh: u32| vitars_platform::gpu::unorm10_to_byte(w >> sh);
            let a = [0, 85, 170, 255][((w >> 30) & 0x3) as usize];
            if sel == 1 {
                [ten(20), ten(10), ten(0), a]
            } else {
                [ten(0), ten(10), ten(20), a]
            }
        }
        // U2F10F10F10, its lanes clamped to the byte on
        // the bits and the 2-bit alpha by its four bytes.
        0x9a => {
            let w = word32(0);
            let ten = |sh: u32| {
                vitars_platform::gpu::small_float_lane_to_byte((w >> sh) & 0x3ff, 5)
            };
            let a = [0, 85, 170, 255][((w >> 30) & 0x3) as usize];
            if sel == 1 {
                [ten(20), ten(10), ten(0), a]
            } else {
                [ten(0), ten(10), ten(20), a]
            }
        }
        // F11F11F10, its lanes clamped to the byte on
        // the bits.
        0x1a => {
            let w = word32(0);
            let c0 = vitars_platform::gpu::small_float_lane_to_byte(w & 0x7ff, 6);
            let c1 = vitars_platform::gpu::small_float_lane_to_byte((w >> 11) & 0x7ff, 6);
            let c2 = vitars_platform::gpu::small_float_lane_to_byte((w >> 22) & 0x3ff, 5);
            if sel == 1 {
                [c2, c1, c0, 255]
            } else {
                [c0, c1, c2, 255]
            }
        }
        // SE5M9M9M9, its lanes clamped to the byte on
        // the bits.
        0x19 => {
            let w = word32(0);
            let m = |sh: u32| vitars_platform::gpu::se5_lane_to_byte((w >> sh) & 0x1ff, w >> 27);
            if sel == 1 {
                [m(18), m(9), m(0), 255]
            } else {
                [m(0), m(9), m(18), 255]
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
                if base_format == 0x1e {
                    vitars_platform::gpu::f32_lane_to_byte(raw)
                } else {
                    vitars_platform::gpu::unorm32_to_byte(raw)
                }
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
