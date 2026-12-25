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

/// One guest texel of a wide descriptor format as the
/// half lanes a sample reads, through the shared
/// unclamped decoder: the same routing and fills the
/// ordinary texture decode uses, signed lanes keeping
/// their sign. A lane past the half range rounds to
/// infinity, as the float attachment spelling does.
/// The S8 bases take the table above instead: every
/// lane they spell is one of its 256 halves.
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
    vitars_platform::gpu::decode_wide_texel(base_format, sel, guest)
        .unwrap_or([0.0; 4])
        .map(vitars_platform::gpu::f32_to_half)
}
