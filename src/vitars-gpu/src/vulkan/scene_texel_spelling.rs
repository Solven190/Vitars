//! The guest texel decode and encode spellings a texture format names. Recorded split of `texture_cache.rs` (the restructure's texture sub-plan slice, `docs/vulkan-restructure.md`, gate 3).

use super::scene_target_encode::decode_is_identity;
use super::scene_target_encode::put;
use super::scene_target_spelling::descriptor_is_wide;
use super::scene_target_spelling::filled;
use super::scene_target_spelling::selector;
use super::scene_target_texel_decode::decode_float_rows;
use super::scene_target_texel_decode::decode_snorm8_rows;
use super::scene_target_texel_decode::decode_wide_descriptor_texel;
use vitars_platform::gpu::GxmTexture;
use vitars_platform::gpu::TexelSeam;

// Descriptor decode: guest bytes to seam texel, mirroring
// the core texture decoder's uncompressed arms.

pub(crate) fn decode_texel(
    base_format: u32,
    sel: u32,
    seam: TexelSeam,
    guest: &[u8],
    out: &mut [u8],
) {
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
pub(crate) fn decode_rgba8(base_format: u32, sel: u32, guest: &[u8]) -> [u8; 4] {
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
            let ten =
                |sh: u32| vitars_platform::gpu::small_float_lane_to_byte((w >> sh) & 0x3ff, 5);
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
        // S5S5U6, its signed lanes tabled to the byte
        // on the bits.
        0x06 => {
            let w = word16(0);
            let hi = vitars_platform::gpu::snorm5_to_byte((w >> 11) as u32);
            let mid = vitars_platform::gpu::snorm5_to_byte((w >> 6) as u32);
            let lo = (((w & 0x3f) as u32 * 255) / 63) as u8;
            if sel == 1 {
                [hi, mid, lo, 255]
            } else {
                [lo, mid, hi, 255]
            }
        }
        // Two byte lanes: U8U8 / S8S8, the signed lanes
        // tabled to the byte on the bits.
        0x07 | 0x08 => {
            let lane = |b: u8| {
                if base_format == 0x08 {
                    vitars_platform::gpu::snorm8_to_byte(b)
                } else {
                    b
                }
            };
            swizzle2(lane(byte(0)), lane(byte(1)), sel)
        }
        // Single 16-bit lane: U16 / S16 / F16, its lane
        // reduced to the byte on the bits.
        0x09..=0x0b => {
            let raw = word16(0);
            let lane = match base_format {
                0x09 => unorm16_to_u8(raw),
                0x0a => snorm16_to_u8(raw),
                _ => vitars_platform::gpu::half_lane_to_byte(raw),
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
        // seam and never reaches here, its lanes reduced
        // to the byte on the bits beside the others.
        0x1b..=0x1d => {
            let lane = |i: usize| {
                let raw = word16(i);
                match base_format {
                    0x1b => vitars_platform::gpu::half_lane_to_byte(raw),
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

/// An 8-bit surface's texel from its RGBA bytes: the
/// inverse of the equivalent texture format's decode at
/// the same selector, quantised as the core writeback
/// quantises where it has an encoder.
pub(crate) fn encode_texel_bytes(base: u32, sel: u32, px: &[u8], out: &mut [u8]) {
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

/// Guest rows decoded under the descriptor's own format
/// and swizzle, to the seam the caller substitutes. The
/// overlay paint sizes the guest rows to the descriptor
/// whole, so the decode writes every output texel and
/// the surface lands in a filled buffer with no zero
/// pass under bytes it replaces; a row set short of the
/// descriptor still reads its missing texels as zero,
/// as the zeroed buffer spelled them. The extent
/// multiply is plain: the overlay judgement already
/// bounded the descriptor's seam bytes to the
/// reconstruction budget, and the wide spelling at
/// eight bytes a texel sits within twice it.
pub(crate) fn decode_guest_rows(
    texture: &GxmTexture,
    guest_rows: Vec<u8>,
    desc_bpp: usize,
) -> Option<Vec<u8>> {
    if decode_is_identity(texture) {
        return Some(guest_rows);
    }
    let sel = selector(texture);
    let texels = texture.width as usize * texture.height as usize;
    let written = (guest_rows.len() / desc_bpp).min(texels);
    // A wide descriptor spells half texels on either
    // seam: the byte seam substitutes them, the half
    // seam already holds them.
    if descriptor_is_wide(texture.base_format)
        && matches!(texture.texel, TexelSeam::Rgba8 | TexelSeam::Rgba16Float)
    {
        // SAFETY: the row and texel decodes write each
        // written texel whole and read none of `out`;
        // the tail past them is zeroed in the fill.
        return unsafe {
            filled(texels * 8, |out| {
                // The packed-float bases decode a row set
                // at a time, as the seed beside this path
                // spells them: the texel decode re-judged
                // the base and fetched the S8 table a
                // texel, pricing every texel of a float
                // surface's reconstruction.
                if !decode_float_rows(texture.base_format, sel, &guest_rows, desc_bpp, out)
                    && !decode_snorm8_rows(texture.base_format, sel, &guest_rows, desc_bpp, out)
                {
                    for (texel, dst) in guest_rows
                        .chunks_exact(desc_bpp)
                        .zip(out.chunks_exact_mut(8))
                    {
                        let lanes = decode_wide_descriptor_texel(texture.base_format, sel, texel);
                        let packed = u64::from(lanes[0])
                            | u64::from(lanes[1]) << 16
                            | u64::from(lanes[2]) << 32
                            | u64::from(lanes[3]) << 48;
                        dst.copy_from_slice(&packed.to_le_bytes());
                    }
                }
                out[written * 8..].fill(0);
            })
        };
    }
    let seam_bpp = texture.texel.bytes_per_texel();
    // SAFETY: `decode_texel` writes each written texel
    // whole and reads none of `out`; the tail past them
    // is zeroed in the fill.
    unsafe {
        filled(texels * seam_bpp, |out| {
            for (texel, dst) in guest_rows
                .chunks_exact(desc_bpp)
                .zip(out.chunks_exact_mut(seam_bpp))
            {
                decode_texel(texture.base_format, sel, texture.texel, texel, dst);
            }
            out[written * seam_bpp..].fill(0);
        })
    }
}

/// `c` quantised to `max`, rounded as the core writeback
/// rounds its packed lanes.
pub(crate) fn quantise(c: u8, max: u32) -> u32 {
    (c as u32 * max + 127) / 255
}

/// `c` as a signed-normalised lane of maximum `max`: the
/// attachment holds only the positive half, which is the
/// half the decoder maps back onto the byte range.
pub(crate) fn snorm(c: u8, max: i32) -> i16 {
    ((c as i32 * max + 127) / 255) as i16
}

/// `c` as a signed 5-bit lane, the inverse of the
/// decoder's [-1, 1] to byte mapping.
pub(crate) fn signed5(c: u8) -> u32 {
    let s = ((c as f32 / 255.0 * 2.0 - 1.0) * 15.0).round() as i32;
    (s.clamp(-15, 15) as u32) & 0x1f
}

/// SE5M9M9M9 from rendered bytes: three 9-bit
/// mantissas under the finest shared 5-bit exponent
/// the largest channel fits, so the decode lands
/// nearest the bytes. The candidate exponent is the
/// largest byte's leading bit, eight past it,
/// corrected by the one step the 511.5 mantissa bound
/// allows, and each mantissa is its byte scaled by
/// 2^(24-exp) over 255, rounded half up on the
/// integers alone: the float search from exponent
/// zero priced every texel of a byte surface's
/// substitute encode at up to sixteen roundings a
/// lane. The half spelling beside it is
/// `vitars_platform::gpu::halves_to_se5`.
pub(crate) fn encode_se5(rgb: [u8; 3], sel: u32) -> u32 {
    // Mantissa lanes in memory order, low to high.
    let lanes = if sel == 1 {
        [rgb[2], rgb[1], rgb[0]]
    } else {
        rgb
    };
    let top = lanes[0].max(lanes[1]).max(lanes[2]);
    if top == 0 {
        return 0;
    }
    let mut exp = 31 - u32::from(top).leading_zeros() + 8;
    // Only the largest byte can pass the bound, so it
    // alone judges the correction.
    if ((u64::from(top) << (24 - exp)) + 127) / 255 > 0x1ff {
        exp += 1;
    }
    let m = lanes.map(|c| ((u64::from(c) << (24 - exp)) + 127) / 255);
    (exp << 27) | ((m[2] as u32) << 18) | ((m[1] as u32) << 9) | m[0] as u32
}

/// For each byte, the 10-bit float word whose decode is
/// nearest it; ties take the smaller word.
pub(crate) fn ten_bit_nearest() -> &'static [u16; 256] {
    static T: std::sync::OnceLock<[u16; 256]> = std::sync::OnceLock::new();
    T.get_or_init(|| {
        let mut best = [0u16; 256];
        let mut err = [i32::MAX; 256];
        for word in 0u16..1024 {
            let decoded = vitars_platform::gpu::small_float_lane_to_byte(u32::from(word), 5) as i32;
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

pub(crate) fn unorm16_to_u8(raw: u16) -> u8 {
    ((raw as u32 * 255 + 32767) / 65535) as u8
}

pub(crate) fn snorm16_to_u8(raw: u16) -> u8 {
    (((raw as i16).max(0) as u32 * 255 + 16383) / 32767) as u8
}

/// Route one lane to RGBA per SWIZZLE1, naming its
/// components high to low as the core decoder reads them.
pub(crate) fn swizzle1(r: u8, sel: u32) -> [u8; 4] {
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
pub(crate) fn swizzle2(r: u8, g: u8, sel: u32) -> [u8; 4] {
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
pub(crate) fn swizzle4(b0: u8, b1: u8, b2: u8, b3: u8, sel: u32) -> [u8; 4] {
    match sel {
        1 => [b2, b1, b0, b3],
        2 => [b3, b2, b1, b0],
        3 => [b1, b2, b3, b0],
        _ => [b0, b1, b2, b3],
    }
}

pub(crate) fn swizzle4_u16(l0: u16, l1: u16, l2: u16, l3: u16, sel: u32) -> [u16; 4] {
    match sel {
        1 => [l2, l1, l0, l3],
        2 => [l3, l2, l1, l0],
        3 => [l1, l2, l3, l0],
        _ => [l0, l1, l2, l3],
    }
}

/// Memory-order lanes whose SWIZZLE4 decode is `rgba`.
pub(crate) fn inverse_swizzle4(rgba: [u8; 4], sel: u32) -> [u8; 4] {
    let [r, g, b, a] = rgba;
    match sel {
        1 => [b, g, r, a],
        2 => [a, b, g, r],
        3 => [a, r, g, b],
        _ => [r, g, b, a],
    }
}
