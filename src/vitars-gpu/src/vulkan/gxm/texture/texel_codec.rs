//! Guest texel encode and decode: one texel between its
//! RGBA bytes and the guest format spelling at a selector.

/// `c` quantised to `max`, rounded as the core writeback
/// rounds its packed lanes.
pub(in super::super) fn quantise(c: u8, max: u32) -> u32 {
    (c as u32 * max + 127) / 255
}

/// `c` as a signed-normalised lane of maximum `max`: the
/// attachment holds only the positive half, which is the
/// half the decoder maps back onto the byte range.
pub(in super::super) fn snorm(c: u8, max: i32) -> i16 {
    ((c as i32 * max + 127) / 255) as i16
}

/// `c` as a signed 5-bit lane, the inverse of the
/// decoder's [-1, 1] to byte mapping.
pub(in super::super) fn signed5(c: u8) -> u32 {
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
pub(in super::super) fn encode_se5(rgb: [u8; 3], sel: u32) -> u32 {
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

/// `v` as an unsigned small float - 5 exponent bits (bias
/// 15) over `mant` mantissa bits, no sign - rounded to
/// nearest, as the core writeback packs the float lanes.
pub(in super::super) fn unsigned_float(v: f32, mant: u32) -> u32 {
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
pub(in super::super) fn ten_bit_nearest() -> &'static [u16; 256] {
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
pub(in super::super) fn ten_bit_float(bits: u16) -> f32 {
    let (exp, mant) = (bits >> 5, bits & 0x1f);
    // Powers of two by exponent field, exact as `powi`.
    if exp == 0 {
        mant as f32 * f32::from_bits(108 << 23)
    } else {
        (1.0 + mant as f32 / 32.0) * f32::from_bits(((exp as u32) + 112) << 23)
    }
}

pub(in super::super) fn decode_ten_bit_float(bits: u16) -> u8 {
    (ten_bit_float(bits).clamp(0.0, 1.0) * 255.0).round() as u8
}

/// One unsigned small-float lane - 5 exponent bits (bias
/// 15) over `mant_bits` mantissa bits, no sign - as the
/// decoder reads it.
pub(in super::super) fn small_float(bits: u32, mant_bits: u32) -> f32 {
    let exp = bits >> mant_bits;
    let mant = bits & ((1 << mant_bits) - 1);
    let scale = (1u32 << mant_bits) as f32;
    if exp == 0 {
        mant as f32 / scale * f32::from_bits(113 << 23)
    } else {
        (1.0 + mant as f32 / scale) * f32::from_bits((exp + 112) << 23)
    }
}

pub(in super::super) fn unorm16_to_u8(raw: u16) -> u8 {
    ((raw as u32 * 255 + 32767) / 65535) as u8
}

pub(in super::super) fn snorm16_to_u8(raw: u16) -> u8 {
    let v = raw as i16;
    if v <= 0 {
        return 0;
    }
    ((v as u32 * 255 + 16383) / 32767) as u8
}

/// Route one lane to RGBA per SWIZZLE1, naming its
/// components high to low as the core decoder reads them.
pub(in super::super) fn swizzle1(r: u8, sel: u32) -> [u8; 4] {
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
pub(in super::super) fn swizzle2(r: u8, g: u8, sel: u32) -> [u8; 4] {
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
pub(in super::super) fn swizzle4(b0: u8, b1: u8, b2: u8, b3: u8, sel: u32) -> [u8; 4] {
    match sel {
        1 => [b2, b1, b0, b3],
        2 => [b3, b2, b1, b0],
        3 => [b1, b2, b3, b0],
        _ => [b0, b1, b2, b3],
    }
}

pub(in super::super) fn swizzle4_u16(l0: u16, l1: u16, l2: u16, l3: u16, sel: u32) -> [u16; 4] {
    match sel {
        1 => [l2, l1, l0, l3],
        2 => [l3, l2, l1, l0],
        3 => [l1, l2, l3, l0],
        _ => [l0, l1, l2, l3],
    }
}

/// Memory-order lanes whose SWIZZLE4 decode is `rgba`.
pub(in super::super) fn inverse_swizzle4(rgba: [u8; 4], sel: u32) -> [u8; 4] {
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
    use super::super::texel_decode::*;
    use super::super::super::*;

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

    /// The packed small-float widening is the float
    /// decode bit for bit: every lane value of F11F11F10
    /// and U2F10F10F10 in every position, the 2-bit alpha
    /// and the selector swap included, against the shared
    /// decoder rounded to half - the path it replaces.
    #[test]
    fn small_float_widening_matches_float_decode_for_every_lane() {
        let want = |base_format: u32, sel: u32, guest: &[u8]| {
            vitars_platform::gpu::decode_wide_texel(base_format, sel, guest)
                .expect("wide base")
                .map(vitars_platform::gpu::f32_to_half)
        };
        for sel in [0, 1, 2] {
            for lane in 0..2048u32 {
                for word in [
                    lane,
                    lane << 11,
                    (lane & 0x3ff) << 22,
                    lane | lane << 11 | (lane & 0x3ff) << 22,
                ] {
                    let guest = word.to_le_bytes();
                    assert_eq!(
                        decode_wide_descriptor_texel(0x1a, sel, &guest),
                        want(0x1a, sel, &guest),
                        "f11 sel {sel} word {word:#010x}"
                    );
                }
            }
            for lane in 0..1024u32 {
                for alpha in 0..4u32 {
                    let word = alpha << 30 | lane | lane << 10 | lane << 20;
                    let guest = word.to_le_bytes();
                    assert_eq!(
                        decode_wide_descriptor_texel(0x9a, sel, &guest),
                        want(0x9a, sel, &guest),
                        "u2f10 sel {sel} word {word:#010x}"
                    );
                }
            }
            // A guest shorter than the texel reads zeroes
            // past its end, as the float decode does.
            for base_format in [0x1a, 0x9a] {
                for len in 0..4 {
                    let guest = [0xffu8, 0x7f, 0xc0, 0x01];
                    assert_eq!(
                        decode_wide_descriptor_texel(base_format, sel, &guest[..len]),
                        want(base_format, sel, &guest[..len]),
                        "base {base_format:#04x} sel {sel} len {len}"
                    );
                }
            }
        }
    }

    /// The SE5M9M9M9 byte encode and both decodes are
    /// the float spellings bit for bit: every byte in
    /// every position beside companions and every
    /// mantissa under every shared exponent in every
    /// position, the selector swap and a short guest
    /// included, against the exponent search and the
    /// shared decoder - the paths they replace. The
    /// half encode and lane widenings sweep whole in
    /// the platform oracle beside their helpers.
    #[test]
    fn se5_byte_spelling_matches_float_search_and_decode() {
        let search = |lanes: [u8; 3], sel: u32| {
            let ordered = if sel == 1 {
                [lanes[2], lanes[1], lanes[0]]
            } else {
                lanes
            };
            for exp in 0..=31u32 {
                let scale = f32::from_bits((151 - exp) << 23);
                let m = ordered.map(|c| (c as f32 / 255.0 * scale).round() as u32);
                if m.iter().all(|m| *m <= 0x1ff) {
                    return (exp << 27) | (m[2] << 18) | (m[1] << 9) | m[0];
                }
            }
            0
        };
        for sel in [0, 1, 2] {
            for a in 0..=255u8 {
                for lanes in [[a, a / 2, 255 - a], [0, a, 0], [255, a, a ^ 0xa5]] {
                    assert_eq!(
                        encode_se5(lanes, sel),
                        search(lanes, sel),
                        "sel {sel} lanes {lanes:?}"
                    );
                }
            }
            for exp in 0..=31u32 {
                for mantissa in 0..=0x1ffu32 {
                    for word in [
                        (exp << 27) | mantissa,
                        (exp << 27) | (mantissa << 9),
                        (exp << 27) | (mantissa << 18),
                        (exp << 27) | mantissa | (mantissa << 9) | (mantissa << 18),
                    ] {
                        let guest = word.to_le_bytes();
                        let want = vitars_platform::gpu::decode_wide_texel(0x19, sel, &guest)
                            .expect("wide base")
                            .map(vitars_platform::gpu::f32_to_half);
                        assert_eq!(
                            decode_wide_descriptor_texel(0x19, sel, &guest),
                            want,
                            "wide sel {sel} word {word:#010x}"
                        );
                        assert_eq!(
                            decode_float_texel(0x19, sel, &guest),
                            Some(want),
                            "float sel {sel} word {word:#010x}"
                        );
                        let scale = f32::from_bits((exp + 103) << 23);
                        let byte = |sh: u32| {
                            ((((word >> sh) & 0x1ff) as f32 * scale).clamp(0.0, 1.0) * 255.0)
                                .round() as u8
                        };
                        let want = if sel == 1 {
                            [byte(18), byte(9), byte(0), 255]
                        } else {
                            [byte(0), byte(9), byte(18), 255]
                        };
                        assert_eq!(
                            decode_rgba8(0x19, sel, &guest),
                            want,
                            "byte sel {sel} word {word:#010x}"
                        );
                    }
                }
            }
            // A guest shorter than the texel reads zeroes
            // past its end, as the float decode does.
            for len in 0..4 {
                let guest = [0xffu8, 0x7f, 0xc0, 0x01];
                let want = vitars_platform::gpu::decode_wide_texel(0x19, sel, &guest[..len])
                    .expect("wide base")
                    .map(vitars_platform::gpu::f32_to_half);
                assert_eq!(
                    decode_wide_descriptor_texel(0x19, sel, &guest[..len]),
                    want,
                    "sel {sel} len {len}"
                );
            }
        }
    }

    /// Synthetic bench: SE5M9M9M9 encode and decode at
    /// the overlay reconstruction shapes, the float
    /// search and widening a texel against the
    /// bit-direct spelling, median a round. Ignored:
    /// run explicitly, in the profile named.
    #[test]
    #[ignore = "bench: run explicitly with --ignored"]
    fn bench_se5_encode_decode_shapes() {
        let search = |lanes: [f32; 3]| {
            for exp in 0..=31u32 {
                let scale = f32::from_bits((151 - exp) << 23);
                let m = lanes.map(|v| (v.max(0.0) * scale).round() as u32);
                if m.iter().all(|m| *m <= 0x1ff) {
                    return (exp << 27) | (m[2] << 18) | (m[1] << 9) | m[0];
                }
            }
            (31 << 27) | (0x1ff << 18) | (0x1ff << 9) | 0x1ff
        };
        for (width, height) in [(720usize, 408usize), (960, 544), (360, 204), (64, 64)] {
            let count = width * height;
            let halves: Vec<[u16; 3]> = (0..count)
                .map(|i| {
                    let x = (i.wrapping_mul(2_654_435_761) >> 8) as u16;
                    [
                        0x3400 | (x & 0x3ff),
                        0x3800 | ((x >> 3) & 0x3ff),
                        0x3000 | ((x >> 6) & 0x3ff),
                    ]
                })
                .collect();
            let bytes: Vec<[u8; 3]> = (0..count)
                .map(|i| {
                    let x = i.wrapping_mul(2_654_435_761) >> 8;
                    [x as u8, (x >> 8) as u8, (x >> 16) as u8]
                })
                .collect();
            let words: Vec<u32> = halves
                .iter()
                .map(|lanes| vitars_platform::gpu::halves_to_se5(*lanes))
                .collect();
            let bench = |name: &str, mut run: Box<dyn FnMut() -> u64>| {
                for _ in 0..3 {
                    std::hint::black_box(run());
                }
                let mut times = Vec::new();
                for _ in 0..31 {
                    let started = std::time::Instant::now();
                    std::hint::black_box(run());
                    times.push(started.elapsed().as_secs_f64() * 1000.0);
                }
                times.sort_by(f64::total_cmp);
                eprintln!("bench se5 {width}x{height} {name}: median {:.3}ms", times[15]);
            };
            bench(
                "encode halves float",
                Box::new(|| {
                    halves
                        .iter()
                        .map(|lanes| {
                            u64::from(search(lanes.map(vitars_platform::gpu::half_to_f32)))
                        })
                        .sum()
                }),
            );
            bench(
                "encode halves bits",
                Box::new(|| {
                    halves
                        .iter()
                        .map(|lanes| u64::from(vitars_platform::gpu::halves_to_se5(*lanes)))
                        .sum()
                }),
            );
            bench(
                "encode bytes float",
                Box::new(|| {
                    bytes
                        .iter()
                        .map(|lanes| u64::from(search(lanes.map(|c| c as f32 / 255.0))))
                        .sum()
                }),
            );
            bench(
                "encode bytes bits",
                Box::new(|| bytes.iter().map(|lanes| u64::from(encode_se5(*lanes, 0))).sum()),
            );
            bench(
                "decode half float",
                Box::new(|| {
                    words
                        .iter()
                        .map(|word| {
                            let scale = f32::from_bits(((word >> 27) + 103) << 23);
                            [0u32, 9, 18]
                                .iter()
                                .map(|sh| {
                                    u64::from(vitars_platform::gpu::f32_to_half(
                                        ((word >> sh) & 0x1ff) as f32 * scale,
                                    ))
                                })
                                .sum::<u64>()
                        })
                        .sum()
                }),
            );
            bench(
                "decode half bits",
                Box::new(|| {
                    words
                        .iter()
                        .map(|word| {
                            [0u32, 9, 18]
                                .iter()
                                .map(|sh| {
                                    u64::from(vitars_platform::gpu::se5_lane_to_half(
                                        (word >> sh) & 0x1ff,
                                        word >> 27,
                                    ))
                                })
                                .sum::<u64>()
                        })
                        .sum()
                }),
            );
            bench(
                "roundtrip float",
                Box::new(|| {
                    halves
                        .iter()
                        .map(|lanes| {
                            let word = search(lanes.map(vitars_platform::gpu::half_to_f32));
                            let scale = f32::from_bits(((word >> 27) + 103) << 23);
                            [0u32, 9, 18]
                                .iter()
                                .map(|sh| {
                                    u64::from(vitars_platform::gpu::f32_to_half(
                                        ((word >> sh) & 0x1ff) as f32 * scale,
                                    ))
                                })
                                .sum::<u64>()
                        })
                        .sum()
                }),
            );
            bench(
                "roundtrip bits",
                Box::new(|| {
                    halves
                        .iter()
                        .map(|lanes| {
                            let word = vitars_platform::gpu::halves_to_se5(*lanes);
                            [0u32, 9, 18]
                                .iter()
                                .map(|sh| {
                                    u64::from(vitars_platform::gpu::se5_lane_to_half(
                                        (word >> sh) & 0x1ff,
                                        word >> 27,
                                    ))
                                })
                                .sum::<u64>()
                        })
                        .sum()
                }),
            );
        }
    }

    /// The float seed decode is the float spelling bit
    /// for bit: every packed lane value of F11F11F10 and
    /// U2F10F10F10 in every position, the selector swap,
    /// the 2-bit alpha, exponent 31 and a short guest
    /// included, against the shared decoder rounded to
    /// half with the unstored alpha at one.
    #[test]
    fn float_seed_decode_matches_float_spelling_for_every_lane() {
        for sel in [0, 1, 2] {
            for lane in 0..2048u32 {
                for word in [
                    lane,
                    lane << 11,
                    (lane & 0x3ff) << 22,
                    lane | lane << 11 | (lane & 0x3ff) << 22,
                ] {
                    let guest = word.to_le_bytes();
                    let mut want = vitars_platform::gpu::decode_wide_texel(0x1a, sel, &guest)
                        .expect("wide base")
                        .map(vitars_platform::gpu::f32_to_half);
                    want[3] = 0x3c00;
                    assert_eq!(
                        decode_float_texel(0x1a, sel, &guest),
                        Some(want),
                        "f11 sel {sel} word {word:#010x}"
                    );
                }
            }
            for lane in 0..1024u32 {
                for alpha in 0..4u32 {
                    let word = alpha << 30 | lane | lane << 10 | lane << 20;
                    let guest = word.to_le_bytes();
                    let want = vitars_platform::gpu::decode_wide_texel(0x9a, sel, &guest)
                        .expect("wide base")
                        .map(vitars_platform::gpu::f32_to_half);
                    assert_eq!(
                        decode_float_texel(0x9a, sel, &guest),
                        Some(want),
                        "u2f10 sel {sel} word {word:#010x}"
                    );
                }
            }
            for base_format in [0x1a, 0x9a] {
                for len in 0..4 {
                    let guest = [0xffu8, 0x7f, 0xc0, 0x01];
                    assert!(decode_float_texel(base_format, sel, &guest[..len]).is_some());
                }
            }
        }
        // The row spelling lands the texel spelling's
        // lanes, packed, for every packed base.
        for base_format in [0x19, 0x1a, 0x9a] {
            for sel in [0, 1] {
                let guest: Vec<u8> = (0..1024u32)
                    .flat_map(|lane| {
                        (lane | lane << 10 | lane << 20 | (lane & 3) << 30).to_le_bytes()
                    })
                    .collect();
                let mut out = vec![0u8; 1024 * 8];
                assert!(decode_float_rows(base_format, sel, &guest, 4, &mut out));
                for (texel, at) in guest.chunks_exact(4).zip(out.chunks_exact(8)) {
                    let lanes = decode_float_texel(base_format, sel, texel).expect("float base");
                    for (lane, dst) in lanes.iter().zip(at.chunks_exact(2)) {
                        assert_eq!(dst, lane.to_le_bytes());
                    }
                }
            }
        }
        assert!(!decode_float_rows(0x12, 0, &[0; 4], 4, &mut [0; 8]));
    }

    /// Synthetic bench: a float target's seed decode at
    /// the measured 720x408 U2F10F10F10 shape and its
    /// window shapes, the f32 widening a texel against
    /// the seed decode, median a round. Ignored: run
    /// explicitly, in the profile named.
    #[test]
    #[ignore = "bench: run explicitly with --ignored"]
    fn bench_float_seed_decode_shapes() {
        for (width, height) in [(720usize, 408usize), (960, 544), (360, 204), (64, 64)] {
            let count = width * height;
            let words: Vec<u32> = (0..count)
                .map(|i| {
                    let x = (i as u32).wrapping_mul(2_654_435_761) >> 8;
                    (x & 0x3ff) | ((x >> 3) & 0x3ff) << 10 | ((x >> 6) & 0x3ff) << 20
                        | (x & 3) << 30
                })
                .collect();
            let bench = |name: &str, mut run: Box<dyn FnMut() -> u64>| {
                for _ in 0..3 {
                    std::hint::black_box(run());
                }
                let mut times = Vec::new();
                for _ in 0..31 {
                    let started = std::time::Instant::now();
                    std::hint::black_box(run());
                    times.push(started.elapsed().as_secs_f64() * 1000.0);
                }
                times.sort_by(f64::total_cmp);
                eprintln!(
                    "bench float seed {width}x{height} {name}: median {:.3}ms",
                    times[15]
                );
            };
            bench(
                "decode f32",
                Box::new(|| {
                    words
                        .iter()
                        .map(|word| {
                            let ten = |sh: u32| {
                                u64::from(vitars_platform::gpu::f32_to_half(ten_bit_float(
                                    ((word >> sh) & 0x3ff) as u16,
                                )))
                            };
                            ten(0) + ten(10) + ten(20)
                                + u64::from(vitars_platform::gpu::f32_to_half(
                                    ((word >> 30) & 0x3) as f32 / 3.0,
                                ))
                        })
                        .sum()
                }),
            );
            let guest: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
            let mut out = vec![0u8; count * 8];
            bench(
                "decode seed",
                Box::new(move || {
                    assert!(decode_float_rows(0x9a, 0, &guest, 4, &mut out));
                    out.iter().map(|byte| u64::from(*byte)).sum()
                }),
            );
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
