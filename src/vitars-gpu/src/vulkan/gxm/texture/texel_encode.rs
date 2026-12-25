//! Encoding one 8-bit surface texel into its guest
//! format spelling at a selector: the inverse of the
//! equivalent texture format's decode.

use super::super::*;

/// An 8-bit surface's texel from its RGBA bytes: the
/// inverse of the equivalent texture format's decode at
/// the same selector, quantised as the core writeback
/// quantises where it has an encoder.
pub(in super::super) fn encode_texel_bytes(base: u32, sel: u32, px: &[u8], out: &mut [u8]) {
    let (r, g, b, a) = (px[0], px[1], px[2], px[3]);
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
        // The float formats on a byte attachment, their
        // lanes spelled from the byte on the bits.
        0xF000_0000 => put(out, &vitars_platform::gpu::unorm8_to_half(r).to_le_bytes()),
        0x0080_0000 => {
            put(out, &vitars_platform::gpu::unorm8_to_half(r).to_le_bytes());
            put(
                &mut out[2..],
                &vitars_platform::gpu::unorm8_to_half(g).to_le_bytes(),
            );
        }
        0x1080_0000 => put(out, &vitars_platform::gpu::unorm8_to_f32(r).to_le_bytes()),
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
            let w = vitars_platform::gpu::unorm8_to_unsigned_float(l0, 6)
                | (vitars_platform::gpu::unorm8_to_unsigned_float(l1, 6) << 11)
                | (vitars_platform::gpu::unorm8_to_unsigned_float(l2, 5) << 22);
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
