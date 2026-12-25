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

/// For each byte, the 10-bit float word whose decode is
/// nearest it; ties take the smaller word.
pub(in super::super) fn ten_bit_nearest() -> &'static [u16; 256] {
    static T: std::sync::OnceLock<[u16; 256]> = std::sync::OnceLock::new();
    T.get_or_init(|| {
        let mut best = [0u16; 256];
        let mut err = [i32::MAX; 256];
        for word in 0u16..1024 {
            let decoded =
                vitars_platform::gpu::small_float_lane_to_byte(u32::from(word), 5) as i32;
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

pub(in super::super) fn unorm16_to_u8(raw: u16) -> u8 {
    ((raw as u32 * 255 + 32767) / 65535) as u8
}

pub(in super::super) fn snorm16_to_u8(raw: u16) -> u8 {
    (((raw as i16).max(0) as u32 * 255 + 16383) / 32767) as u8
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

    /// The packed-float byte seam and the byte
    /// attachment's float encode are the float spellings
    /// bit for bit: every lane value of F11F11F10 and
    /// U2F10F10F10 in every position through the byte
    /// decode, selector swap, 2-bit alpha, exponent 31
    /// and a short guest included, and every byte in
    /// every lane through the F16, F16F16, F32 and
    /// F11F11F10 encodes against the division by 255 and
    /// narrowing - the paths they replace. The lane and
    /// byte helpers sweep whole in the platform oracle
    /// beside them; SE5M9M9M9 and the U2F10F10F10 table
    /// already spelled theirs on the bits.
    #[test]
    fn packed_float_byte_seam_and_encode_match_float_spelling() {
        use super::super::texel_encode::encode_texel_bytes;
        let small = |bits: u32, mant: u32| -> f32 {
            let exp = bits >> mant;
            let frac = bits & ((1 << mant) - 1);
            let scale = (1u32 << mant) as f32;
            if exp == 0 {
                frac as f32 / scale * f32::from_bits(113 << 23)
            } else {
                (1.0 + frac as f32 / scale) * f32::from_bits((exp + 112) << 23)
            }
        };
        let clamp_byte = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
        for sel in [0, 1, 2] {
            for lane in 0..2048u32 {
                for word in [
                    lane,
                    lane << 11,
                    (lane & 0x3ff) << 22,
                    lane | lane << 11 | (lane & 0x3ff) << 22,
                ] {
                    let c0 = clamp_byte(small(word & 0x7ff, 6));
                    let c1 = clamp_byte(small((word >> 11) & 0x7ff, 6));
                    let c2 = clamp_byte(small((word >> 22) & 0x3ff, 5));
                    let want = if sel == 1 {
                        [c2, c1, c0, 255]
                    } else {
                        [c0, c1, c2, 255]
                    };
                    assert_eq!(
                        decode_rgba8(0x1a, sel, &word.to_le_bytes()),
                        want,
                        "f11 sel {sel} word {word:#010x}"
                    );
                }
            }
            for lane in 0..1024u32 {
                for alpha in 0..4u32 {
                    let word = alpha << 30 | lane | lane << 10 | lane << 20;
                    let ten = clamp_byte(small(lane, 5));
                    let a = (alpha as f32 / 3.0 * 255.0).round() as u8;
                    assert_eq!(
                        decode_rgba8(0x9a, sel, &word.to_le_bytes()),
                        [ten, ten, ten, a],
                        "u2f10 sel {sel} word {word:#010x}"
                    );
                }
            }
            for base_format in [0x1a, 0x9a] {
                for len in 0..4 {
                    let guest = [0xffu8, 0x7f, 0xc0, 0x01];
                    let mut padded = [0u8; 4];
                    padded[..len].copy_from_slice(&guest[..len]);
                    assert_eq!(
                        decode_rgba8(base_format, sel, &guest[..len]),
                        decode_rgba8(base_format, sel, &padded),
                        "base {base_format:#04x} sel {sel} len {len}"
                    );
                }
            }
        }
        let unsigned_float = |v: f32, mant: u32| {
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
            ((full + (1 << (shift - 1))) >> shift).min(max_finite)
        };
        for sel in [0, 1, 2] {
            for c in 0..=255u8 {
                let px = [c, 255 - c, c ^ 0xa5, 255];
                let v = |lane: u8| lane as f32 / 255.0;
                let mut out = [0u8; 4];
                encode_texel_bytes(0xF000_0000, sel, &px, &mut out);
                assert_eq!(
                    out[..2],
                    vitars_platform::gpu::f32_to_half(v(px[0])).to_le_bytes(),
                    "f16 sel {sel} byte {c}"
                );
                encode_texel_bytes(0x0080_0000, sel, &px, &mut out);
                assert_eq!(
                    out[..2],
                    vitars_platform::gpu::f32_to_half(v(px[0])).to_le_bytes(),
                    "f16f16 sel {sel} byte {c}"
                );
                assert_eq!(
                    out[2..],
                    vitars_platform::gpu::f32_to_half(v(px[1])).to_le_bytes(),
                    "f16f16 sel {sel} byte {c}"
                );
                encode_texel_bytes(0x1080_0000, sel, &px, &mut out);
                assert_eq!(out, v(px[0]).to_le_bytes(), "f32 sel {sel} byte {c}");
                let (l0, l1, l2) = if sel == 1 {
                    (px[2], px[1], px[0])
                } else {
                    (px[0], px[1], px[2])
                };
                let want = unsigned_float(v(l0), 6)
                    | (unsigned_float(v(l1), 6) << 11)
                    | (unsigned_float(v(l2), 5) << 22);
                encode_texel_bytes(0x2100_0000, sel, &px, &mut out);
                assert_eq!(out, want.to_le_bytes(), "f11 sel {sel} byte {c}");
            }
        }
    }

    /// Synthetic bench: the packed-float byte decode and
    /// the byte attachment's float encode at the measured
    /// 720x408 shape and its window shapes, the f32
    /// widening and division a texel against the
    /// bit-direct spelling, median a round. Ignored: run
    /// explicitly, in the profile named.
    #[test]
    #[ignore = "bench: run explicitly with --ignored"]
    fn bench_packed_float_byte_shapes() {
        use super::super::texel_encode::encode_texel_bytes;
        for (width, height) in [(720usize, 408usize), (960, 544), (360, 204), (64, 64)] {
            let count = width * height;
            let words: Vec<u32> = (0..count)
                .map(|i| {
                    let x = (i as u32).wrapping_mul(2_654_435_761) >> 8;
                    let lane11 = |sh: u32| ((10 + ((x >> sh) % 6)) << 6) | ((x >> sh) & 0x3f);
                    let lane10 = (10 + ((x >> 9) % 6)) << 5 | ((x >> 9) & 0x1f);
                    lane11(0) | (lane11(5) << 11) | (lane10 << 22)
                })
                .collect();
            let guest: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
            let bytes: Vec<[u8; 4]> = (0..count)
                .map(|i| {
                    let x = i.wrapping_mul(2_654_435_761) >> 8;
                    [x as u8, (x >> 8) as u8, (x >> 16) as u8, 255]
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
                    "bench packed byte {width}x{height} {name}: median {:.3}ms",
                    times[15]
                );
            };
            bench(
                "decode f32",
                Box::new(move || {
                    let small = |bits: u32, mant: u32| -> f32 {
                        let exp = bits >> mant;
                        let frac = bits & ((1 << mant) - 1);
                        let scale = (1u32 << mant) as f32;
                        if exp == 0 {
                            frac as f32 / scale * f32::from_bits(113 << 23)
                        } else {
                            (1.0 + frac as f32 / scale) * f32::from_bits((exp + 112) << 23)
                        }
                    };
                    let clamp_byte = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u64;
                    words
                        .iter()
                        .map(|word| {
                            clamp_byte(small(word & 0x7ff, 6))
                                + clamp_byte(small((word >> 11) & 0x7ff, 6))
                                + clamp_byte(small((word >> 22) & 0x3ff, 5))
                        })
                        .sum()
                }),
            );
            bench(
                "decode bits",
                Box::new(move || {
                    guest
                        .chunks_exact(4)
                        .map(|texel| {
                            decode_rgba8(0x1a, 0, texel)
                                .iter()
                                .map(|byte| u64::from(*byte))
                                .sum::<u64>()
                        })
                        .sum()
                }),
            );
            let encode_bytes = bytes.clone();
            bench(
                "encode f11 f32",
                Box::new(move || {
                    let unsigned_float = |v: f32, mant: u32| {
                        if v <= 0.0 {
                            return 0;
                        }
                        let bits = v.to_bits();
                        let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
                        let frac = bits & 0x7f_ffff;
                        let (full, shift) = if exp >= 1 {
                            ((exp as u32) << 23 | frac, 23 - mant)
                        } else {
                            (frac | 0x80_0000, ((23 - mant) as i32 + 1 - exp) as u32)
                        };
                        (full + (1 << (shift - 1))) >> shift
                    };
                    encode_bytes
                        .iter()
                        .map(|px| {
                            let v = |lane: u8| lane as f32 / 255.0;
                            u64::from(
                                unsigned_float(v(px[0]), 6)
                                    | (unsigned_float(v(px[1]), 6) << 11)
                                    | (unsigned_float(v(px[2]), 5) << 22),
                            )
                        })
                        .sum()
                }),
            );
            bench(
                "encode f11 bits",
                Box::new(move || {
                    let mut out = [0u8; 4];
                    bytes
                        .iter()
                        .map(|px| {
                            encode_texel_bytes(0x2100_0000, 0, px, &mut out);
                            u64::from(u32::from_le_bytes(out))
                        })
                        .sum()
                }),
            );
        }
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
                                let bits = (word >> sh) & 0x3ff;
                                let (exp, mant) = (bits >> 5, bits & 0x1f);
                                let v = if exp == 0 {
                                    mant as f32 * f32::from_bits(108 << 23)
                                } else {
                                    (1.0 + mant as f32 / 32.0)
                                        * f32::from_bits((exp + 112) << 23)
                                };
                                u64::from(vitars_platform::gpu::f32_to_half(v))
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

    /// The wide bases past the S8 and packed-float
    /// spellings - F16, S16, F32, S32 and S5S5U6 in
    /// their lane counts - widen to half bit for bit as
    /// the shared float decoder rounded to half does:
    /// every 16-bit lane value, every S5S5U6 word,
    /// structured F32 exponents and mantissa boundaries,
    /// S32 values at every half midpoint and a
    /// deterministic sweep, at every selector shape and
    /// short guest included.
    #[test]
    fn wide_half_widening_matches_float_decode() {
        let want = |base_format: u32, sel: u32, guest: &[u8]| {
            vitars_platform::gpu::decode_wide_texel(base_format, sel, guest)
                .expect("wide base")
                .map(vitars_platform::gpu::f32_to_half)
        };
        for base_format in [0x0b, 0x0a, 0x11, 0x10, 0x1d] {
            let size = descriptor_bytes(base_format).expect("sized");
            for sel in [0, 1, 2, 3] {
                for raw in 0..=u16::MAX {
                    let lanes = [raw, raw ^ 0xa5a5, !raw, raw.rotate_left(7)];
                    let guest: Vec<u8> =
                        lanes.iter().flat_map(|lane| lane.to_le_bytes()).collect();
                    assert_eq!(
                        decode_wide_descriptor_texel(base_format, sel, &guest[..size]),
                        want(base_format, sel, &guest[..size]),
                        "base {base_format:#04x} sel {sel} raw {raw:#06x}"
                    );
                }
            }
        }
        for sel in [0, 1, 2] {
            for word in 0..=u16::MAX {
                let guest = word.to_le_bytes();
                assert_eq!(
                    decode_wide_descriptor_texel(0x06, sel, &guest),
                    want(0x06, sel, &guest),
                    "s5 sel {sel} word {word:#06x}"
                );
            }
        }
        for base_format in [0x12, 0x13] {
            for sel in 0..=7 {
                for sign in [0, 0x8000_0000] {
                    for exp in 0..=255u32 {
                        for mant in [0, 1, 0xfff, 0x1000, 0x1fff, 0x400000, 0x7fffff] {
                            let guest = (sign | (exp << 23) | mant).to_le_bytes();
                            assert_eq!(
                                decode_wide_descriptor_texel(base_format, sel, &guest),
                                want(base_format, sel, &guest),
                                "base {base_format:#04x} sel {sel} guest {guest:02x?}"
                            );
                        }
                    }
                }
            }
        }
        let mut s32_values: Vec<i64> = vec![0, 1, -1, 63, 64, 65, -64, i64::from(i32::MAX)];
        for k in 0..31 {
            for d in [-2, -1, 0, 1, 2] {
                s32_values.push((1i64 << k) + d);
            }
        }
        for half in 0..0x3c00u16 {
            let mid = (f64::from(vitars_platform::gpu::half_to_f32(half))
                + f64::from(vitars_platform::gpu::half_to_f32(half + 1)))
                / 2.0;
            let at = (mid * f64::from(i32::MAX)) as i64;
            for d in -2..=2 {
                s32_values.push(at + d);
            }
        }
        let mut state = 0x2545_f491u32;
        for _ in 0..50_000 {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            s32_values.push(i64::from(state as i32));
        }
        for sel in [0, 3, 6] {
            for value in &s32_values {
                for signed in [*value, -*value] {
                    let guest = (signed as i32).to_le_bytes();
                    assert_eq!(
                        decode_wide_descriptor_texel(0x18, sel, &guest),
                        want(0x18, sel, &guest),
                        "s32 sel {sel} value {signed}"
                    );
                }
            }
        }
        for base_format in [0x0b, 0x0a, 0x11, 0x10, 0x12, 0x13, 0x18, 0x06, 0x1d] {
            let size = descriptor_bytes(base_format).expect("sized");
            for sel in 0..=7 {
                for len in 0..size {
                    let guest = [0xffu8, 0x7f, 0xc0, 0x01, 0x80, 0x3c, 0xa5, 0x5a];
                    assert_eq!(
                        decode_wide_descriptor_texel(base_format, sel, &guest[..len]),
                        want(base_format, sel, &guest[..len]),
                        "base {base_format:#04x} sel {sel} len {len}"
                    );
                }
            }
        }
    }

    /// Synthetic bench: the wide bases past the S8 and
    /// packed-float spellings decoded to half texels at
    /// the overlay reconstruction shapes, the float
    /// decode a texel against the descriptor decode,
    /// median a round. Ignored: run explicitly, in the
    /// profile named.
    #[test]
    #[ignore = "bench: run explicitly with --ignored"]
    fn bench_wide_half_decode_shapes() {
        for (width, height) in [(720usize, 408usize), (960, 544), (360, 204), (64, 64)] {
            let count = width * height;
            for base_format in [0x1d, 0x11, 0x06, 0x18] {
                let size = descriptor_bytes(base_format).expect("sized");
                let guest: Vec<u8> = (0..count * size)
                    .map(|i| {
                        let x = (i as u32).wrapping_mul(2_654_435_761) >> 8;
                        (x >> ((i % 4) * 8)) as u8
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
                        "bench wide half {width}x{height} base {base_format:#04x} {name}: median {:.3}ms",
                        times[15]
                    );
                };
                let float_guest = guest.clone();
                bench(
                    "decode f32",
                    Box::new(move || {
                        float_guest
                            .chunks_exact(size)
                            .map(|texel| {
                                vitars_platform::gpu::decode_wide_texel(
                                    base_format,
                                    0,
                                    texel,
                                )
                                .unwrap_or([0.0; 4])
                                .map(vitars_platform::gpu::f32_to_half)
                                .iter()
                                .map(|lane| u64::from(*lane))
                                .sum::<u64>()
                            })
                            .sum()
                    }),
                );
                bench(
                    "decode half",
                    Box::new(move || {
                        guest
                            .chunks_exact(size)
                            .map(|texel| {
                                decode_wide_descriptor_texel(base_format, 0, texel)
                                    .iter()
                                    .map(|lane| u64::from(*lane))
                                    .sum::<u64>()
                            })
                            .sum()
                    }),
                );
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

    /// The byte-seam arms past the packed-float
    /// spellings - U16U16, the single 32-bit lanes,
    /// X8U24, U2U10U10U10 and F32F32/U32U32 - decode
    /// bit for bit as the float spellings did: every
    /// 16-bit lane value in both positions, structured
    /// 32-bit values at every byte midpoint and
    /// exponent boundary, every 10-bit lane in every
    /// position, selector shapes and short guests
    /// included. The lane helpers sweep whole in the
    /// platform oracle beside them.
    #[test]
    fn byte_seam_arms_match_float_decode() {
        let clamp_byte = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
        for base_format in [0x0f, 0x10, 0x11] {
            for sel in [0, 1, 5] {
                for raw in 0..=u16::MAX {
                    let lanes = [raw, raw ^ 0xa5a5];
                    let guest: Vec<u8> =
                        lanes.iter().flat_map(|lane| lane.to_le_bytes()).collect();
                    let byte = |lane: u16| {
                        clamp_byte(match base_format {
                            0x0f => lane as f32 / 65535.0,
                            0x10 => ((lane as i16) as f32 / 32767.0).max(0.0),
                            _ => vitars_platform::gpu::half_to_f32(lane),
                        })
                    };
                    let (r, g) = (byte(lanes[0]), byte(lanes[1]));
                    let want = match sel {
                        1 => [r, g, 0, 0],
                        5 => [g, r, 0, 0],
                        _ => [r, g, 0, 255],
                    };
                    assert_eq!(
                        decode_rgba8(base_format, sel, &guest),
                        want,
                        "base {base_format:#04x} sel {sel} raw {raw:#06x}"
                    );
                }
            }
        }
        let mut values: Vec<u32> = vec![0, 1, u32::MAX, 0x8000_0000, 0x7f80_0000, 0x7fc0_0000];
        for k in 0..255u64 {
            let mid = ((2 * k + 1) as f32 / 510.0).to_bits();
            for d in -2i64..=2 {
                values.push((mid as i64 + d) as u32);
            }
            for scale in [31u32, 32] {
                let centre = (2 * k + 1) * (1u64 << scale) / 510;
                for d in -2i64..=2 {
                    values.push((centre as i64 + d) as u32);
                }
            }
        }
        for exp in 0..256u32 {
            for mant in [0, 1, 0x40_0000, 0x7f_ffff] {
                for sign in [0, 0x8000_0000] {
                    values.push(sign | (exp << 23) | mant);
                }
            }
        }
        let mut state = 0x2545_f491u32;
        for _ in 0..50_000 {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            values.push(state);
        }
        let lane32 = |base_format: u32, raw: u32| {
            clamp_byte(match base_format {
                0x12 | 0x1e => f32::from_bits(raw),
                0x13 => f32::from_bits(raw).abs(),
                0x17 | 0x1f => raw as f32 / u32::MAX as f32,
                _ => ((raw as i32) as f32 / i32::MAX as f32).max(0.0),
            })
        };
        for base_format in [0x12, 0x13, 0x17, 0x18] {
            for sel in [0, 3, 6] {
                for &raw in &values {
                    let r = lane32(base_format, raw);
                    let want = match sel {
                        3 => [r, r, r, r],
                        6 => [0, 0, 0, r],
                        _ => [r, 0, 0, 255],
                    };
                    assert_eq!(
                        decode_rgba8(base_format, sel, &raw.to_le_bytes()),
                        want,
                        "base {base_format:#04x} sel {sel} raw {raw:#010x}"
                    );
                }
            }
        }
        for base_format in [0x1e, 0x1f] {
            for sel in [0, 1, 5] {
                for &raw in &values {
                    let lanes = [raw, raw ^ 0xa5a5_a5a5];
                    let guest: Vec<u8> =
                        lanes.iter().flat_map(|lane| lane.to_le_bytes()).collect();
                    let (r, g) = (lane32(base_format, lanes[0]), lane32(base_format, lanes[1]));
                    let want = match sel {
                        1 => [r, g, 0, 0],
                        5 => [g, r, 0, 0],
                        _ => [r, g, 0, 255],
                    };
                    assert_eq!(
                        decode_rgba8(base_format, sel, &guest),
                        want,
                        "base {base_format:#04x} sel {sel} raw {raw:#010x}"
                    );
                }
            }
        }
        for sel in [0, 1, 2] {
            let mut depths: Vec<u32> = (0..1 << 24).step_by(9973).collect();
            for k in 0..255u32 {
                let centre = (2 * k + 1) * 65_793 / 2;
                for d in -2i64..=2 {
                    depths.push((centre as i64 + d) as u32);
                }
            }
            for depth in depths {
                for stencil in [0u32, 1, 0xa5, 0xff] {
                    let word = stencil << 24 | depth;
                    let d = (depth as f32 / 16_777_215.0 * 255.0).round() as u8;
                    let want = if sel == 1 {
                        [d, stencil as u8, 0, 255]
                    } else {
                        [stencil as u8, d, 0, 255]
                    };
                    assert_eq!(
                        decode_rgba8(0x15, sel, &word.to_le_bytes()),
                        want,
                        "x8u24 sel {sel} word {word:#010x}"
                    );
                }
            }
            for lane in 0..1024u32 {
                for alpha in 0..4u32 {
                    for word in [
                        alpha << 30 | lane,
                        alpha << 30 | lane << 10,
                        alpha << 30 | lane << 20,
                        alpha << 30 | lane | lane << 10 | lane << 20,
                    ] {
                        let ten = |sh: u32| {
                            (((word >> sh) & 0x3ff) as f32 / 1023.0 * 255.0).round() as u8
                        };
                        let a = ((word >> 30) as f32 / 3.0 * 255.0).round() as u8;
                        let want = if sel == 1 {
                            [ten(20), ten(10), ten(0), a]
                        } else {
                            [ten(0), ten(10), ten(20), a]
                        };
                        assert_eq!(
                            decode_rgba8(0x0e, sel, &word.to_le_bytes()),
                            want,
                            "u2u10 sel {sel} word {word:#010x}"
                        );
                    }
                }
            }
        }
        for base_format in [0x0f, 0x10, 0x11, 0x12, 0x13, 0x17, 0x18, 0x15, 0x0e, 0x1e, 0x1f] {
            let size = descriptor_bytes(base_format).expect("sized");
            for sel in 0..=7 {
                for len in 0..size {
                    let guest = [0xffu8, 0x7f, 0xc0, 0x01, 0x80, 0x3c, 0xa5, 0x5a];
                    let mut padded = [0u8; 8];
                    padded[..len].copy_from_slice(&guest[..len]);
                    assert_eq!(
                        decode_rgba8(base_format, sel, &guest[..len]),
                        decode_rgba8(base_format, sel, &padded[..size]),
                        "base {base_format:#04x} sel {sel} len {len}"
                    );
                }
            }
        }
    }

    /// The byte seam's last float arms - S5S5U6,
    /// S8S8 and the single and four-lane F16 -
    /// decode bit for bit as the float spellings
    /// did: every S5S5U6 word, every S8S8 byte pair,
    /// every half in the single lane and in each of
    /// the four positions, selector shapes and short
    /// guests included. The lane helpers sweep whole
    /// in the platform oracle beside them.
    #[test]
    fn residual_byte_arms_match_float_decode() {
        let clamp_byte = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
        let s5 = |v: u32| {
            let s = if v & 0x10 != 0 {
                v as i32 - 32
            } else {
                v as i32
            };
            (((s as f32 / 15.0).clamp(-1.0, 1.0) * 0.5 + 0.5) * 255.0).round() as u8
        };
        for sel in [0, 1, 2] {
            for word in 0..=u16::MAX {
                let hi = s5((word >> 11) as u32 & 0x1f);
                let mid = s5((word >> 6) as u32 & 0x1f);
                let lo = (((word & 0x3f) as u32 * 255) / 63) as u8;
                let want = if sel == 1 {
                    [hi, mid, lo, 255]
                } else {
                    [lo, mid, hi, 255]
                };
                assert_eq!(
                    decode_rgba8(0x06, sel, &word.to_le_bytes()),
                    want,
                    "s5s5u6 sel {sel} word {word:#06x}"
                );
            }
        }
        for sel in [0, 1, 5] {
            for word in 0..=u16::MAX {
                let lane = |b: u8| (((b as i8) as f32 / 127.0).max(0.0) * 255.0).round() as u8;
                let (r, g) = (lane(word as u8), lane((word >> 8) as u8));
                let want = match sel {
                    1 => [r, g, 0, 0],
                    5 => [g, r, 0, 0],
                    _ => [r, g, 0, 255],
                };
                assert_eq!(
                    decode_rgba8(0x08, sel, &word.to_le_bytes()),
                    want,
                    "s8s8 sel {sel} word {word:#06x}"
                );
            }
        }
        for sel in [0, 3, 6] {
            for raw in 0..=u16::MAX {
                let r = clamp_byte(vitars_platform::gpu::half_to_f32(raw));
                let want = match sel {
                    3 => [r, r, r, r],
                    6 => [0, 0, 0, r],
                    _ => [r, 0, 0, 255],
                };
                assert_eq!(
                    decode_rgba8(0x0b, sel, &raw.to_le_bytes()),
                    want,
                    "f16 sel {sel} raw {raw:#06x}"
                );
            }
        }
        for sel in [0, 1, 2, 3] {
            for raw in 0..=u16::MAX {
                let lanes = [raw, raw ^ 0xa5a5, raw.rotate_left(5), !raw];
                let guest: Vec<u8> =
                    lanes.iter().flat_map(|lane| lane.to_le_bytes()).collect();
                let b: Vec<u8> = lanes
                    .iter()
                    .map(|lane| clamp_byte(vitars_platform::gpu::half_to_f32(*lane)))
                    .collect();
                let want = match sel {
                    1 => [b[2], b[1], b[0], b[3]],
                    2 => [b[3], b[2], b[1], b[0]],
                    3 => [b[1], b[2], b[3], b[0]],
                    _ => [b[0], b[1], b[2], b[3]],
                };
                assert_eq!(
                    decode_rgba8(0x1b, sel, &guest),
                    want,
                    "f16x4 sel {sel} raw {raw:#06x}"
                );
            }
        }
        for base_format in [0x06, 0x08, 0x0b, 0x1b] {
            let size = descriptor_bytes(base_format).expect("sized");
            for sel in 0..=7 {
                for len in 0..size {
                    let guest = [0xffu8, 0x7f, 0xc0, 0x01, 0x80, 0x3c, 0xa5, 0x5a];
                    let mut padded = [0u8; 8];
                    padded[..len].copy_from_slice(&guest[..len]);
                    assert_eq!(
                        decode_rgba8(base_format, sel, &guest[..len]),
                        decode_rgba8(base_format, sel, &padded[..size]),
                        "base {base_format:#04x} sel {sel} len {len}"
                    );
                }
            }
        }
    }

    /// Synthetic bench: the byte-seam arms past the
    /// packed-float spellings decoded at the overlay
    /// reconstruction shapes, the float lanes a texel
    /// against the byte decode, median a round.
    /// Ignored: run explicitly, in the profile named.
    #[test]
    #[ignore = "bench: run explicitly with --ignored"]
    fn bench_byte_seam_decode_shapes() {
        for (width, height) in [(720usize, 408usize), (960, 544), (360, 204), (64, 64)] {
            let count = width * height;
            for base_format in [0x0f, 0x17, 0x15, 0x0e, 0x1e, 0x1f, 0x06, 0x08, 0x0b, 0x1b] {
                let size = descriptor_bytes(base_format).expect("sized");
                let words: Vec<u32> = (0..count * size / 4)
                    .map(|i| {
                        let x = (i as u32).wrapping_mul(2_654_435_761) >> 8;
                        if base_format == 0x1e {
                            ((118 + x % 9) << 23) | (x & 0x7f_ffff)
                        } else {
                            x
                        }
                    })
                    .collect();
                let guest: Vec<u8> =
                    words.iter().flat_map(|word| word.to_le_bytes()).collect();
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
                        "bench byte seam {width}x{height} base {base_format:#04x} {name}: median {:.3}ms",
                        times[15]
                    );
                };
                let float_guest = guest.clone();
                bench(
                    "decode f32",
                    Box::new(move || {
                        let clamp_byte =
                            |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u64;
                        float_guest
                            .chunks_exact(size)
                            .map(|texel| {
                                let word32 = |i: usize| {
                                    u32::from_le_bytes([
                                        texel[i * 4],
                                        texel[i * 4 + 1],
                                        texel[i * 4 + 2],
                                        texel[i * 4 + 3],
                                    ])
                                };
                                match base_format {
                                    0x0f => {
                                        let lane = |i: usize| {
                                            clamp_byte(
                                                u16::from_le_bytes([
                                                    texel[i * 2],
                                                    texel[i * 2 + 1],
                                                ]) as f32
                                                    / 65535.0,
                                            )
                                        };
                                        lane(0) + lane(1) + 255
                                    }
                                    0x17 => {
                                        clamp_byte(word32(0) as f32 / u32::MAX as f32) + 255
                                    }
                                    0x15 => {
                                        let raw = word32(0);
                                        ((raw & 0x00ff_ffff) as f32 / 16_777_215.0 * 255.0)
                                            .round() as u64
                                            + u64::from(raw >> 24)
                                            + 255
                                    }
                                    0x0e => {
                                        let w = word32(0);
                                        let ten = |sh: u32| {
                                            (((w >> sh) & 0x3ff) as f32 / 1023.0 * 255.0)
                                                .round() as u64
                                        };
                                        ten(0) + ten(10) + ten(20)
                                            + ((w >> 30) as f32 / 3.0 * 255.0).round() as u64
                                    }
                                    0x1e => {
                                        clamp_byte(f32::from_bits(word32(0)))
                                            + clamp_byte(f32::from_bits(word32(1)))
                                            + 255
                                    }
                                    0x1f => {
                                        clamp_byte(word32(0) as f32 / u32::MAX as f32)
                                            + clamp_byte(word32(1) as f32 / u32::MAX as f32)
                                            + 255
                                    }
                                    0x06 => {
                                        let w =
                                            u16::from_le_bytes([texel[0], texel[1]]) as u32;
                                        let s5 = |v: u32| {
                                            let s = if v & 0x10 != 0 {
                                                v as i32 - 32
                                            } else {
                                                v as i32
                                            };
                                            (((s as f32 / 15.0).clamp(-1.0, 1.0) * 0.5
                                                + 0.5)
                                                * 255.0)
                                                .round() as u64
                                        };
                                        s5((w >> 11) & 0x1f)
                                            + s5((w >> 6) & 0x1f)
                                            + u64::from(((w & 0x3f) * 255) / 63)
                                            + 255
                                    }
                                    0x08 => {
                                        let lane = |b: u8| {
                                            (((b as i8) as f32 / 127.0).max(0.0) * 255.0)
                                                .round() as u64
                                        };
                                        lane(texel[0]) + lane(texel[1]) + 255
                                    }
                                    0x0b => {
                                        clamp_byte(vitars_platform::gpu::half_to_f32(
                                            u16::from_le_bytes([texel[0], texel[1]]),
                                        )) + 255
                                    }
                                    _ => (0..4)
                                        .map(|i| {
                                            clamp_byte(vitars_platform::gpu::half_to_f32(
                                                u16::from_le_bytes([
                                                    texel[i * 2],
                                                    texel[i * 2 + 1],
                                                ]),
                                            ))
                                        })
                                        .sum(),
                                }
                            })
                            .sum()
                    }),
                );
                bench(
                    "decode bits",
                    Box::new(move || {
                        guest
                            .chunks_exact(size)
                            .map(|texel| {
                                decode_rgba8(base_format, 0, texel)
                                    .iter()
                                    .map(|byte| u64::from(*byte))
                                    .sum::<u64>()
                            })
                            .sum()
                    }),
                );
            }
        }
    }
}
