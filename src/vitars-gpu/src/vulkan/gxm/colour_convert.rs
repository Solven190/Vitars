//! Converting a retained surface to the guest texel a
//! descriptor declares over it, on the GPU.
//!
//! The retained image holds halves or bytes whatever the
//! guest format packed, so no view spells the guest texel
//! where the format packs, drops or permutes lanes, and a
//! direct bind would invent values the overlay never
//! spelled: HDR past one, a garbage alpha lane, lanes the
//! format drops. The conversion shader instead replays
//! the overlay per texel exactly - encode the attachment
//! lane into the surface format's guest bytes as the CPU
//! encode spells it, decode those bytes under the
//! descriptor's base format and selector as the CPU
//! decode spells it - a byte descriptor clamped to the
//! byte, a float descriptor written as half texels with
//! its HDR and small lanes whole - so the sampled image
//! is the reconstruction, produced where the
//! surface already rests instead of across a fence wait
//! and the CPU. A byte surface reads through its UNORM
//! view, so an sRGB surface's raw bytes recover exactly
//! as the readback held them.

use super::*;

/// Memory-order lanes whose SWIZZLE4 decode is the
/// attachment's RGBA, as the CPU encode names them.
fn inverse_swizzle4_lanes(sel: u32) -> [&'static str; 4] {
    match sel {
        1 => ["b", "g", "r", "a"],
        2 => ["a", "b", "g", "r"],
        3 => ["a", "r", "g", "b"],
        _ => ["r", "g", "b", "a"],
    }
}

/// WGSL statements spelling the low `bytes` of `word` as
/// the guest bytes `g0` and up, little-endian as guest
/// memory holds them.
fn guest_bytes(word: &str, bytes: usize) -> String {
    let mut out = format!("let w = {word};\n");
    for i in 0..bytes {
        if i == 0 {
            out.push_str("g0 = w & 0xffu;\n");
        } else {
            out.push_str(&format!("g{i} = (w >> {}u) & 0xffu;\n", i * 8));
        }
    }
    out
}

/// The encode half of a conversion: WGSL statements
/// writing the surface format's guest bytes into `g0`
/// and up, from the byte lanes `r`..`a` a byte surface
/// recovered or the halves `c` a float surface loaded,
/// mirroring the CPU encode table lane for lane.
pub(super) fn colour_encode_wgsl(spec: ColourConvertSpec) -> String {
    let cs = spec.colour_selector;
    if spec.float_source {
        return match spec.surface_base {
            // F16 and F16F16 carry their halves' bits.
            0xF000_0000 => guest_bytes("half_bits(c.r)", 2),
            0x0080_0000 => guest_bytes("half_bits(c.r) | (half_bits(c.g) << 16u)", 4),
            // F32 carries the widened red lane's bits.
            0x1080_0000 => guest_bytes("bitcast<u32>(c.r)", 4),
            // F11F11F10: selector 1 puts red in the 10-bit
            // lane at the top; alpha is not stored.
            0x2100_0000 => {
                let (l0, l1, l2) = if cs == 1 {
                    ("c.b", "c.g", "c.r")
                } else {
                    ("c.r", "c.g", "c.b")
                };
                guest_bytes(
                    &format!(
                        "packed_word({l0}, 6u) | (packed_word({l1}, 6u) << 11u) \
                         | (packed_word({l2}, 5u) << 22u)"
                    ),
                    4,
                )
            }
            // SE5M9M9M9: the finest shared exponent the
            // largest lane fits, lanes past one kept.
            0x3100_0000 => {
                let lanes = if cs == 1 {
                    ["c.b", "c.g", "c.r"]
                } else {
                    ["c.r", "c.g", "c.b"]
                };
                format!(
                    "var se5 = (31u << 27u) | (0x1ffu << 18u) | (0x1ffu << 9u) | 0x1ffu;\n\
                     for (var exp = 0u; exp <= 31u; exp++) {{\n\
                         let scale = exp2(24.0 - f32(exp));\n\
                         let m0 = u32(floor(max({}, 0.0) * scale + 0.5));\n\
                         let m1 = u32(floor(max({}, 0.0) * scale + 0.5));\n\
                         let m2 = u32(floor(max({}, 0.0) * scale + 0.5));\n\
                         if (m0 <= 0x1ffu && m1 <= 0x1ffu && m2 <= 0x1ffu) {{\n\
                             se5 = (exp << 27u) | (m2 << 18u) | (m1 << 9u) | m0;\n\
                             break;\n\
                         }}\n\
                     }}\n\
                     {}",
                    lanes[0],
                    lanes[1],
                    lanes[2],
                    guest_bytes("se5", 4)
                )
            }
            // U2F10F10F10 under a 2-bit unorm alpha, red
            // at the top under selector 1.
            _ => {
                let (hi, mid, lo) = if cs == 1 {
                    ("c.r", "c.g", "c.b")
                } else {
                    ("c.b", "c.g", "c.r")
                };
                guest_bytes(
                    &format!(
                        "(u32(floor(clamped(c.a) * 3.0 + 0.5)) << 30u) \
                         | (packed_word({hi}, 5u) << 20u) \
                         | (packed_word({mid}, 5u) << 10u) | packed_word({lo}, 5u)"
                    ),
                    4,
                )
            }
        };
    }
    match spec.surface_base {
        // Four byte lanes permuted by the selector.
        0x0000_0000 | 0xD080_0000 | 0xE080_0000 => {
            let lanes = inverse_swizzle4_lanes(cs);
            format!(
                "g0 = {}; g1 = {}; g2 = {}; g3 = {};\n",
                lanes[0], lanes[1], lanes[2], lanes[3]
            )
        }
        // U8U8U8: BGR at selector 0, RGB at 1.
        0x1000_0000 => {
            if cs == 1 {
                "g0 = b; g1 = g; g2 = r;\n".to_string()
            } else {
                "g0 = r; g1 = g; g2 = b;\n".to_string()
            }
        }
        // U5U6U5.
        0x3000_0000 => {
            let (hi, lo) = if cs == 0 { ("b", "r") } else { ("r", "b") };
            guest_bytes(
                &format!(
                    "(quantise({hi}, 31u) << 11u) | (quantise(g, 63u) << 5u) \
                     | quantise({lo}, 31u)"
                ),
                2,
            )
        }
        // U1U5U5U5.
        0x4000_0000 => {
            let (hi, mid, lo) = if cs == 1 {
                ("r", "g", "b")
            } else {
                ("b", "g", "r")
            };
            guest_bytes(
                &format!(
                    "(quantise(a, 1u) << 15u) | (quantise({hi}, 31u) << 10u) \
                     | (quantise({mid}, 31u) << 5u) | quantise({lo}, 31u)"
                ),
                2,
            )
        }
        // U4U4U4U4: nibble lanes in memory order.
        0x5000_0000 => {
            let lanes = inverse_swizzle4_lanes(cs);
            guest_bytes(
                &format!(
                    "quantise({}, 15u) | (quantise({}, 15u) << 4u) \
                     | (quantise({}, 15u) << 8u) | (quantise({}, 15u) << 12u)",
                    lanes[0], lanes[1], lanes[2], lanes[3]
                ),
                2,
            )
        }
        // U8U3U3U2: lanes MSB to LSB 8/3/3/2.
        0x6000_0000 => {
            let lanes = inverse_swizzle4_lanes(cs);
            guest_bytes(
                &format!(
                    "({} << 8u) | (quantise({}, 7u) << 5u) \
                     | (quantise({}, 7u) << 2u) | quantise({}, 3u)",
                    lanes[3], lanes[2], lanes[1], lanes[0]
                ),
                2,
            )
        }
        // The float formats on a byte attachment, the
        // spelling with float targets turned off.
        0xF000_0000 => guest_bytes("half_bits(f32(r) / 255.0)", 2),
        0x0080_0000 => guest_bytes(
            "half_bits(f32(r) / 255.0) | (half_bits(f32(g) / 255.0) << 16u)",
            4,
        ),
        0x1080_0000 => guest_bytes("bitcast<u32>(f32(r) / 255.0)", 4),
        // S16 and S16S16: the positive half the decoder
        // maps back onto the byte range, as `quantise`
        // spells the CPU's signed-normalised lane.
        0x2080_0000 => guest_bytes("quantise(r, 32767u)", 2),
        0x3080_0000 => guest_bytes("quantise(r, 32767u) | (quantise(g, 32767u) << 16u)", 4),
        // U16 and U16U16.
        0x4080_0000 => guest_bytes("r * 257u", 2),
        0x5080_0000 => guest_bytes("(r * 257u) | ((g * 257u) << 16u)", 4),
        // U2U10U10U10.
        0x6080_0000 => {
            let (hi, mid, lo) = if cs == 1 {
                ("r", "g", "b")
            } else {
                ("b", "g", "r")
            };
            guest_bytes(
                &format!(
                    "(quantise(a, 3u) << 30u) | (quantise({hi}, 1023u) << 20u) \
                     | (quantise({mid}, 1023u) << 10u) | quantise({lo}, 1023u)"
                ),
                4,
            )
        }
        // U8 and S8 take red, in memory order.
        0x8080_0000 | 0x9080_0000 => "g0 = r;\n".to_string(),
        // S5S5U6: signed 5-bit lanes over a 6-bit lane.
        0xA080_0000 => {
            let (hi, lo) = if cs == 1 { ("r", "b") } else { ("b", "r") };
            guest_bytes(
                &format!("(signed5({hi}) << 11u) | (signed5(g) << 6u) | quantise({lo}, 63u)"),
                2,
            )
        }
        // U8U8 in memory order; S8S8 quantised as the
        // CPU's signed-normalised byte lane.
        0xB080_0000 => "g0 = r; g1 = g;\n".to_string(),
        0xC080_0000 => "g0 = quantise(r, 127u); g1 = quantise(g, 127u);\n".to_string(),
        // F11F11F10 from bytes.
        0x2100_0000 => {
            let (l0, l1, l2) = if cs == 1 {
                ("b", "g", "r")
            } else {
                ("r", "g", "b")
            };
            guest_bytes(
                &format!(
                    "packed_word(f32({l0}) / 255.0, 6u) \
                     | (packed_word(f32({l1}) / 255.0, 6u) << 11u) \
                     | (packed_word(f32({l2}) / 255.0, 5u) << 22u)"
                ),
                4,
            )
        }
        // SE5M9M9M9: the finest shared exponent the
        // largest channel fits, as the CPU encode walks
        // it, so the decode lands nearest the bytes.
        0x3100_0000 => {
            let lanes = if cs == 1 {
                ["b", "g", "r"]
            } else {
                ["r", "g", "b"]
            };
            format!(
                "var se5 = 0u;\n\
                 for (var exp = 0u; exp <= 31u; exp++) {{\n\
                     let scale = exp2(24.0 - f32(exp));\n\
                     let m0 = u32(floor(f32({}) / 255.0 * scale + 0.5));\n\
                     let m1 = u32(floor(f32({}) / 255.0 * scale + 0.5));\n\
                     let m2 = u32(floor(f32({}) / 255.0 * scale + 0.5));\n\
                     if (m0 <= 0x1ffu && m1 <= 0x1ffu && m2 <= 0x1ffu) {{\n\
                         se5 = (exp << 27u) | (m2 << 18u) | (m1 << 9u) | m0;\n\
                         break;\n\
                     }}\n\
                 }}\n\
                 {}",
                lanes[0],
                lanes[1],
                lanes[2],
                guest_bytes("se5", 4)
            )
        }
        // U2F10F10F10 from bytes: the lane word whose
        // decode is nearest the byte, ties to the
        // smaller word, as the CPU tables it.
        _ => {
            let (hi, mid, lo) = if cs == 1 {
                ("r", "g", "b")
            } else {
                ("b", "g", "r")
            };
            guest_bytes(
                &format!(
                    "(quantise(a, 3u) << 30u) | (ten_bit_nearest({hi}) << 20u) \
                     | (ten_bit_nearest({mid}) << 10u) | ten_bit_nearest({lo})"
                ),
                4,
            )
        }
    }
}

/// SWIZZLE1 over one decoded lane, as the CPU decode
/// spells it.
fn swizzle1_wgsl(lane: &str, sel: u32) -> String {
    match sel {
        0 => format!("vec4<u32>({lane}, 0u, 0u, 255u)"),
        1 => format!("vec4<u32>({lane}, 0u, 0u, 0u)"),
        2 => format!("vec4<u32>({lane}, 255u, 255u, 255u)"),
        3 => format!("vec4<u32>({lane}, {lane}, {lane}, {lane})"),
        4 => format!("vec4<u32>({lane}, {lane}, {lane}, 0u)"),
        5 => format!("vec4<u32>({lane}, {lane}, {lane}, 255u)"),
        6 => format!("vec4<u32>(0u, 0u, 0u, {lane})"),
        _ => format!("vec4<u32>(255u, 255u, 255u, {lane})"),
    }
}

/// SWIZZLE2 over two decoded lanes.
fn swizzle2_wgsl(r: &str, g: &str, sel: u32) -> String {
    match sel {
        1 => format!("vec4<u32>({r}, {g}, 0u, 0u)"),
        2 => format!("vec4<u32>({r}, {r}, {r}, {g})"),
        3 => format!("vec4<u32>({g}, {g}, {g}, {r})"),
        4 => format!("vec4<u32>({r}, {g}, {r}, {g})"),
        5 => format!("vec4<u32>({g}, {r}, 0u, 0u)"),
        _ => format!("vec4<u32>({r}, {g}, 0u, 255u)"),
    }
}

/// SWIZZLE4 over memory-order lanes.
fn swizzle4_wgsl(lanes: [&str; 4], sel: u32) -> String {
    let [b0, b1, b2, b3] = lanes;
    match sel {
        1 => format!("vec4<u32>({b2}, {b1}, {b0}, {b3})"),
        2 => format!("vec4<u32>({b3}, {b2}, {b1}, {b0})"),
        3 => format!("vec4<u32>({b1}, {b2}, {b3}, {b0})"),
        _ => format!("vec4<u32>({b0}, {b1}, {b2}, {b3})"),
    }
}

/// SWIZZLE1 over one float lane, the byte routing with
/// float fills.
fn swizzle1_f_wgsl(lane: &str, sel: u32) -> String {
    match sel {
        0 => format!("vec4<f32>({lane}, 0.0, 0.0, 1.0)"),
        1 => format!("vec4<f32>({lane}, 0.0, 0.0, 0.0)"),
        2 => format!("vec4<f32>({lane}, 1.0, 1.0, 1.0)"),
        3 => format!("vec4<f32>({lane}, {lane}, {lane}, {lane})"),
        4 => format!("vec4<f32>({lane}, {lane}, {lane}, 0.0)"),
        5 => format!("vec4<f32>({lane}, {lane}, {lane}, 1.0)"),
        6 => format!("vec4<f32>(0.0, 0.0, 0.0, {lane})"),
        _ => format!("vec4<f32>(1.0, 1.0, 1.0, {lane})"),
    }
}

/// SWIZZLE2 over two float lanes, the byte routing with
/// float fills.
fn swizzle2_f_wgsl(r: &str, g: &str, sel: u32) -> String {
    match sel {
        1 => format!("vec4<f32>({r}, {g}, 0.0, 0.0)"),
        2 => format!("vec4<f32>({r}, {r}, {r}, {g})"),
        3 => format!("vec4<f32>({g}, {g}, {g}, {r})"),
        4 => format!("vec4<f32>({r}, {g}, {r}, {g})"),
        5 => format!("vec4<f32>({g}, {r}, 0.0, 0.0)"),
        _ => format!("vec4<f32>({r}, {g}, 0.0, 1.0)"),
    }
}

/// SWIZZLE4 over memory-order float lanes.
fn swizzle4_f_wgsl(lanes: [&str; 4], sel: u32) -> String {
    let [b0, b1, b2, b3] = lanes;
    match sel {
        1 => format!("vec4<f32>({b2}, {b1}, {b0}, {b3})"),
        2 => format!("vec4<f32>({b3}, {b2}, {b1}, {b0})"),
        3 => format!("vec4<f32>({b1}, {b2}, {b3}, {b0})"),
        _ => format!("vec4<f32>({b0}, {b1}, {b2}, {b3})"),
    }
}

/// The decode half of a wide descriptor's conversion: a
/// WGSL `vec4<f32>` expression over the guest bytes, the
/// lane values themselves unclamped, as the CPU float
/// decode spells them. The conversion writes half
/// texels, so HDR past one and lanes below a byte step
/// reach the sampler whole.
fn colour_decode_float_wgsl(spec: ColourConvertSpec) -> String {
    let ts = spec.descriptor_selector;
    match spec.descriptor_base {
        // F16: one lane under SWIZZLE1.
        0x0b => swizzle1_f_wgsl("half_value(w16)", ts),
        // F16F16: two lanes under SWIZZLE2.
        0x11 => swizzle2_f_wgsl("half_value(w16)", "half_value(w32 >> 16u)", ts),
        // F32 and F32M: one lane, the latter by magnitude.
        0x12 => swizzle1_f_wgsl("bitcast<f32>(w32)", ts),
        0x13 => swizzle1_f_wgsl("abs(bitcast<f32>(w32))", ts),
        // SE5M9M9M9 under its shared exponent, opaque.
        0x19 => {
            let m = |sh: u32| format!("se5_value((w32 >> {sh}u) & 0x1ffu, w32 >> 27u)");
            if ts == 1 {
                format!("vec4<f32>({}, {}, {}, 1.0)", m(18), m(9), m(0))
            } else {
                format!("vec4<f32>({}, {}, {}, 1.0)", m(0), m(9), m(18))
            }
        }
        // F11F11F10: opaque, the 10-bit lane at the top.
        0x1a => {
            let c0 = "f11_value(w32 & 0x7ffu, 6u)";
            let c1 = "f11_value((w32 >> 11u) & 0x7ffu, 6u)";
            let c2 = "f11_value((w32 >> 22u) & 0x3ffu, 5u)";
            if ts == 1 {
                format!("vec4<f32>({c2}, {c1}, {c0}, 1.0)")
            } else {
                format!("vec4<f32>({c0}, {c1}, {c2}, 1.0)")
            }
        }
        // Signed lanes keep their sign, as the shared
        // CPU decoder spells them.
        0x01 => swizzle1_f_wgsl("max(f32(bitcast<i32>(g0 << 24u) >> 24u) / 127.0, -1.0)", ts),
        0x08 => swizzle2_f_wgsl(
            "max(f32(bitcast<i32>(g0 << 24u) >> 24u) / 127.0, -1.0)",
            "max(f32(bitcast<i32>(g1 << 24u) >> 24u) / 127.0, -1.0)",
            ts,
        ),
        0x0a => swizzle1_f_wgsl(
            "max(f32(bitcast<i32>(w16 << 16u) >> 16u) / 32767.0, -1.0)",
            ts,
        ),
        0x10 => swizzle2_f_wgsl(
            "max(f32(bitcast<i32>(w16 << 16u) >> 16u) / 32767.0, -1.0)",
            "max(f32(bitcast<i32>(w32 & 0xffff0000u) >> 16u) / 32767.0, -1.0)",
            ts,
        ),
        0x18 => swizzle1_f_wgsl("max(f32(bitcast<i32>(w32)) / 2147483647.0, -1.0)", ts),
        0x06 => {
            let s5 = |sh: u32| {
                format!(
                    "clamp(f32(bitcast<i32>(((w16 >> {sh}u) & 0x1fu) << 27u) >> 27u) / 15.0, -1.0, 1.0)"
                )
            };
            let lo = "f32(w16 & 0x3fu) / 63.0";
            if ts == 1 {
                format!("vec4<f32>({}, {}, {lo}, 1.0)", s5(11), s5(6))
            } else {
                format!("vec4<f32>({lo}, {}, {}, 1.0)", s5(6), s5(11))
            }
        }
        0x0d => swizzle4_f_wgsl(
            [
                "max(f32(bitcast<i32>(g0 << 24u) >> 24u) / 127.0, -1.0)",
                "max(f32(bitcast<i32>(g1 << 24u) >> 24u) / 127.0, -1.0)",
                "max(f32(bitcast<i32>(g2 << 24u) >> 24u) / 127.0, -1.0)",
                "max(f32(bitcast<i32>(g3 << 24u) >> 24u) / 127.0, -1.0)",
            ],
            ts,
        ),
        0x1d => swizzle4_f_wgsl(
            [
                "max(f32(bitcast<i32>(w16 << 16u) >> 16u) / 32767.0, -1.0)",
                "max(f32(bitcast<i32>(w32 & 0xffff0000u) >> 16u) / 32767.0, -1.0)",
                // The high lanes an 8-byte descriptor
                // carries: the conversion shader reads
                // zeroes there, the guest decode the
                // scratch's second word.
                "max(f32(bitcast<i32>(w32hi << 16u) >> 16u) / 32767.0, -1.0)",
                "max(f32(bitcast<i32>(w32hi & 0xffff0000u) >> 16u) / 32767.0, -1.0)",
            ],
            ts,
        ),
        // F16F16F16F16: four half lanes whole.
        0x1b => swizzle4_f_wgsl(
            [
                "half_value(w16)",
                "half_value(w32 >> 16u)",
                "half_value(w32hi)",
                "half_value(w32hi >> 16u)",
            ],
            ts,
        ),
        0x99 => {
            let lane = |g: &str| format!("max(f32(bitcast<i32>({g} << 24u) >> 24u) / 127.0, -1.0)");
            if ts == 1 {
                format!("vec4<f32>({}, {}, {}, 1.0)", lane("g2"), lane("g1"), lane("g0"))
            } else {
                format!("vec4<f32>({}, {}, {}, 1.0)", lane("g0"), lane("g1"), lane("g2"))
            }
        }
        // U2F10F10F10 under a 2-bit unorm alpha.
        _ => {
            let ten = |sh: u32| format!("ten_bit_value((w32 >> {sh}u) & 0x3ffu)");
            let a = "f32((w32 >> 30u) & 0x3u) / 3.0";
            if ts == 1 {
                format!("vec4<f32>({}, {}, {}, {a})", ten(20), ten(10), ten(0))
            } else {
                format!("vec4<f32>({}, {}, {}, {a})", ten(0), ten(10), ten(20))
            }
        }
    }
}

/// The decode half of a conversion: a WGSL expression
/// over the guest bytes `g0`..`g3` and their words `w16`
/// and `w32`, spelling the descriptor texel's bytes as
/// the CPU decode table spells them, truncations and
/// roundings included.
fn colour_decode_wgsl(spec: ColourConvertSpec) -> String {
    let ts = spec.descriptor_selector;
    match spec.descriptor_base {
        // U8U8U8 / S8S8S8: opaque, BGR at selector 0.
        0x98 | 0x99 => {
            if ts == 1 {
                "vec4<u32>(g2, g1, g0, 255u)".to_string()
            } else {
                "vec4<u32>(g0, g1, g2, 255u)".to_string()
            }
        }
        // Two 16-bit lanes: U16U16 / S16S16 / F16F16.
        0x0f..=0x11 => {
            let lane = |raw: &str| match spec.descriptor_base {
                0x0f => format!("unorm16_byte({raw})"),
                0x10 => format!("snorm16_byte({raw})"),
                _ => format!("clamp_byte(half_value({raw}))"),
            };
            swizzle2_wgsl(&lane("w16"), &lane("(w32 >> 16u)"), ts)
        }
        // Single 32-bit lane: F32 / F32M / U32 / S32.
        0x12 | 0x13 | 0x17 | 0x18 => {
            let lane = match spec.descriptor_base {
                0x12 => "clamp_byte(bitcast<f32>(w32))",
                0x13 => "clamp_byte(abs(bitcast<f32>(w32)))",
                0x17 => "clamp_byte(f32(w32) / 4294967295.0)",
                _ => "clamp_byte(max(f32(bitcast<i32>(w32)) / 2147483647.0, 0.0))",
            };
            swizzle1_wgsl(lane, ts)
        }
        // X8U24: stencil byte over 24-bit depth.
        0x15 => {
            let d = "u32(floor(f32(w32 & 0xffffffu) / 16777215.0 * 255.0 + 0.5))";
            if ts == 1 {
                format!("vec4<u32>({d}, w32 >> 24u, 0u, 255u)")
            } else {
                format!("vec4<u32>(w32 >> 24u, {d}, 0u, 255u)")
            }
        }
        // U2U10U10U10, its lanes rounded to the byte.
        0x0e => {
            let ten = |sh: u32| {
                format!("u32(floor(f32((w32 >> {sh}u) & 0x3ffu) / 1023.0 * 255.0 + 0.5))")
            };
            let a = "((w32 >> 30u) & 0x3u) * 85u";
            if ts == 1 {
                format!("vec4<u32>({}, {}, {}, {a})", ten(20), ten(10), ten(0))
            } else {
                format!("vec4<u32>({}, {}, {}, {a})", ten(0), ten(10), ten(20))
            }
        }
        // U2F10F10F10.
        0x9a => {
            let ten = |sh: u32| format!("ten_bit_byte((w32 >> {sh}u) & 0x3ffu)");
            let a = "((w32 >> 30u) & 0x3u) * 85u";
            if ts == 1 {
                format!("vec4<u32>({}, {}, {}, {a})", ten(20), ten(10), ten(0))
            } else {
                format!("vec4<u32>({}, {}, {}, {a})", ten(0), ten(10), ten(20))
            }
        }
        // F11F11F10: opaque, the 10-bit lane at the top.
        0x1a => {
            let c0 = "f11_byte(w32 & 0x7ffu, 6u)";
            let c1 = "f11_byte((w32 >> 11u) & 0x7ffu, 6u)";
            let c2 = "f11_byte((w32 >> 22u) & 0x3ffu, 5u)";
            if ts == 1 {
                format!("vec4<u32>({c2}, {c1}, {c0}, 255u)")
            } else {
                format!("vec4<u32>({c0}, {c1}, {c2}, 255u)")
            }
        }
        // SE5M9M9M9 under its shared exponent.
        0x19 => {
            let m = |sh: u32| format!("se5_byte((w32 >> {sh}u) & 0x1ffu, w32 >> 27u)");
            if ts == 1 {
                format!("vec4<u32>({}, {}, {}, 255u)", m(18), m(9), m(0))
            } else {
                format!("vec4<u32>({}, {}, {}, 255u)", m(0), m(9), m(18))
            }
        }
        // Four byte lanes: U8U8U8U8 and its siblings.
        0x0c | 0x0d | 0x14 | 0x16 => swizzle4_wgsl(["g0", "g1", "g2", "g3"], ts),
        // U8U3U3U2, its packed lanes truncated to the byte.
        0x03 => swizzle4_wgsl(
            [
                "((w16 & 0x3u) * 255u) / 3u",
                "(((w16 >> 2u) & 0x7u) * 255u) / 7u",
                "(((w16 >> 5u) & 0x7u) * 255u) / 7u",
                "w16 >> 8u",
            ],
            ts,
        ),
        // S5S5U6.
        0x06 => {
            let hi = "s5_byte((w16 >> 11u) & 0x1fu)";
            let mid = "s5_byte((w16 >> 6u) & 0x1fu)";
            let lo = "((w16 & 0x3fu) * 255u) / 63u";
            if ts == 1 {
                format!("vec4<u32>({hi}, {mid}, {lo}, 255u)")
            } else {
                format!("vec4<u32>({lo}, {mid}, {hi}, 255u)")
            }
        }
        // Two byte lanes: U8U8 / S8S8.
        0x07 | 0x08 => {
            if spec.descriptor_base == 0x08 {
                swizzle2_wgsl("s8_byte(g0)", "s8_byte(g1)", ts)
            } else {
                swizzle2_wgsl("g0", "g1", ts)
            }
        }
        // Single 16-bit lane: U16 / S16 / F16.
        0x09..=0x0b => {
            let lane = match spec.descriptor_base {
                0x09 => "unorm16_byte(w16)",
                0x0a => "snorm16_byte(w16)",
                _ => "clamp_byte(half_value(w16))",
            };
            swizzle1_wgsl(lane, ts)
        }
        // U1U5U5U5, its lanes truncated to the byte.
        0x04 => {
            let a = "select(0u, 255u, (w16 & 0x8000u) != 0u)";
            let hi = "(((w16 >> 10u) & 0x1fu) * 255u) / 31u";
            let mid = "(((w16 >> 5u) & 0x1fu) * 255u) / 31u";
            let lo = "((w16 & 0x1fu) * 255u) / 31u";
            if ts == 1 {
                format!("vec4<u32>({hi}, {mid}, {lo}, {a})")
            } else {
                format!("vec4<u32>({lo}, {mid}, {hi}, {a})")
            }
        }
        // U5U6U5, truncated the same way.
        0x05 => {
            let hi = "(((w16 >> 11u) & 0x1fu) * 255u) / 31u";
            let g = "(((w16 >> 5u) & 0x3fu) * 255u) / 63u";
            let lo = "((w16 & 0x1fu) * 255u) / 31u";
            if ts == 0 {
                format!("vec4<u32>({lo}, {g}, {hi}, 255u)")
            } else {
                format!("vec4<u32>({hi}, {g}, {lo}, 255u)")
            }
        }
        // U4U4U4U4 nibble lanes in memory order.
        0x02 => swizzle4_wgsl(
            [
                "((w16 & 0xfu) * 255u) / 15u",
                "(((w16 >> 4u) & 0xfu) * 255u) / 15u",
                "(((w16 >> 8u) & 0xfu) * 255u) / 15u",
                "(((w16 >> 12u) & 0xfu) * 255u) / 15u",
            ],
            ts,
        ),
        // Four 16-bit lanes on the byte seam:
        // U16U16U16U16 quantised, F16F16F16F16 clamped,
        // S16S16S16S16 signed-quantised.
        0x1b..=0x1d => {
            let lane = |raw: &str| match spec.descriptor_base {
                0x1b => format!("clamp_byte(half_value({raw}))"),
                0x1c => format!("unorm16_byte({raw})"),
                _ => format!("snorm16_byte({raw})"),
            };
            swizzle4_wgsl(
                [
                    &lane("w16"),
                    &lane("(w32 >> 16u)"),
                    &lane("w32hi"),
                    &lane("(w32hi >> 16u)"),
                ],
                ts,
            )
        }
        // Two 32-bit lanes on the byte seam: F32F32
        // clamped, U32U32 scaled by its whole range.
        0x1e | 0x1f => {
            let lane = |raw: &str| {
                if spec.descriptor_base == 0x1e {
                    format!("clamp_byte(bitcast<f32>({raw}))")
                } else {
                    format!("clamp_byte(f32({raw}) / 4294967295.0)")
                }
            };
            swizzle2_wgsl(&lane("w32"), &lane("w32hi"), ts)
        }
        // Single byte lane: U8 / S8, the raw byte routed.
        0x00 | 0x01 => swizzle1_wgsl("g0", ts),
        // A spelling the eligibility gate never builds:
        // the CPU decode's own refusal colour.
        _ => "vec4<u32>(255u, 0u, 255u, 255u)".to_string(),
    }
}

/// The image format a conversion for `spec` writes and
/// the sampler reads: half texels where the descriptor
/// is float, the byte image otherwise.
pub(super) fn convert_format(spec: ColourConvertSpec) -> vk::Format {
    if descriptor_is_wide(spec.descriptor_base) || spec.float_output {
        vk::Format::R16G16B16A16_SFLOAT
    } else {
        vk::Format::R8G8B8A8_UNORM
    }
}

/// The lane helpers both conversion shaders spell:
/// quantising, packing and decoding a guest lane
/// exactly as the CPU tables spell it. The byte
/// clamp rounds half up on the fraction itself, as
/// the CPU round does, where adding a half first
/// would round the largest value below a half up
/// whole; the S5 lane is its 32 CPU bytes tabled,
/// its float spelling's ties included.
pub(super) const CONVERT_HELPERS: &str = r#"
    fn clamped(v: f32) -> f32 {
    return min(select(0.0, v, v > 0.0), 1.0);
    }
    fn clamp_byte(v: f32) -> u32 {
    let x = clamped(v) * 255.0;
    let f = floor(x);
    return u32(f) + select(0u, 1u, x - f >= 0.5);
    }
    fn quantise(c: u32, max: u32) -> u32 {
    return (c * max + 127u) / 255u;
    }
    fn signed5(c: u32) -> u32 {
    let x = (f32(c) / 255.0 * 2.0 - 1.0) * 15.0;
    let s = i32(sign(x) * floor(abs(x) + 0.5));
    return u32(clamp(s, -15, 15)) & 0x1fu;
    }
    fn half_bits(v: f32) -> u32 {
    return pack2x16float(vec2<f32>(v, 0.0)) & 0xffffu;
    }
    fn half_value(bits: u32) -> f32 {
    return unpack2x16float(bits).x;
    }
    fn packed_word(v: f32, mant: u32) -> u32 {
    if (!(v > 0.0)) { return 0u; }
    let max_finite = (30u << mant) | ((1u << mant) - 1u);
    let bits = bitcast<u32>(v);
    let exp = i32((bits >> 23u) & 0xffu) - 112;
    if (exp >= 31) { return max_finite; }
    let frac = bits & 0x7fffffu;
    var full: u32;
    var shift: u32;
    if (exp >= 1) {
    full = (u32(exp) << 23u) | frac;
    shift = 23u - mant;
    } else {
    let s = i32(23u - mant) + 1 - exp;
    if (s >= 32) { return 0u; }
    full = frac | 0x800000u;
    shift = u32(s);
    }
    return min((full + (1u << (shift - 1u))) >> shift, max_finite);
    }
    fn ten_bit_value(bits: u32) -> f32 {
    let exp = bits >> 5u;
    let mant = bits & 0x1fu;
    if (exp == 0u) {
    return f32(mant) * exp2(-19.0);
    }
    return (1.0 + f32(mant) / 32.0) * exp2(f32(exp) - 15.0);
    }
    fn ten_bit_byte(bits: u32) -> u32 {
    return clamp_byte(ten_bit_value(bits));
    }
    fn f11_value(bits: u32, mant: u32) -> f32 {
    let exp = bits >> mant;
    let frac = f32(bits & ((1u << mant) - 1u)) / f32(1u << mant);
    if (exp == 0u) {
    return frac * exp2(-14.0);
    }
    return (1.0 + frac) * exp2(f32(exp) - 15.0);
    }
    fn f11_byte(bits: u32, mant: u32) -> u32 {
    return clamp_byte(f11_value(bits, mant));
    }
    fn se5_value(m: u32, exp: u32) -> f32 {
    return f32(m) * exp2(f32(exp) - 24.0);
    }
    fn se5_byte(m: u32, exp: u32) -> u32 {
    return clamp_byte(se5_value(m, exp));
    }
    fn unorm16_byte(raw: u32) -> u32 {
    return (raw * 255u + 32767u) / 65535u;
    }
    fn snorm16_byte(raw: u32) -> u32 {
    let v = bitcast<i32>(raw << 16u) >> 16u;
    if (v <= 0) { return 0u; }
    return (u32(v) * 255u + 16383u) / 32767u;
    }
    fn s5_byte(v: u32) -> u32 {
    const S5_BYTE: array<u32, 32> = array<u32, 32>(
    128u, 136u, 145u, 153u, 162u, 170u, 179u, 187u,
    196u, 204u, 213u, 221u, 230u, 238u, 247u, 255u,
    0u, 0u, 8u, 17u, 25u, 34u, 42u, 51u,
    59u, 68u, 77u, 85u, 94u, 102u, 111u, 119u);
    return S5_BYTE[v & 31u];
    }
    fn s8_byte(b: u32) -> u32 {
    let s = bitcast<i32>(b << 24u) >> 24u;
    return clamp_byte(f32(s) / 127.0);
    }
"#;

/// The byte-source U2F10 encode's nearest-word table
/// as WGSL, where the spelling needs it: a search per
/// lane per texel would cost more than the
/// materialisation the conversion replaces.
pub(super) fn ten_bit_table_wgsl(float_source: bool, surface_base: u32) -> String {
    if float_source || surface_base != 0x4100_0000 {
        return String::new();
    }
    let words: Vec<String> = ten_bit_nearest()
        .iter()
        .map(|word| format!("{word}u"))
        .collect();
    format!(
        "const TEN_BIT_NEAREST: array<u32, 256> = array<u32, 256>({});\n\
         fn ten_bit_nearest(c: u32) -> u32 {{ return TEN_BIT_NEAREST[c]; }}\n",
        words.join(", ")
    )
}

/// The byte lanes a byte surface recovered, as WGSL
/// statements naming `r`..`a`: the byte over 255,
/// scaled back and rounded, is the byte the readback
/// held.
pub(super) fn byte_lanes_wgsl() -> &'static str {
    "let r = u32(floor(clamped(c.r) * 255.0 + 0.5));\n\
     let g = u32(floor(clamped(c.g) * 255.0 + 0.5));\n\
     let b = u32(floor(clamped(c.b) * 255.0 + 0.5));\n\
     let a = u32(floor(clamped(c.a) * 255.0 + 0.5));\n"
}

/// The conversion shader for one spec: a fullscreen
/// triangle loading each texel of the retained surface
/// the descriptor's window names - the destination texel
/// translated by the spec's source offset - and writing
/// the guest texel the binding declares,
/// quantised as the CPU reconstruction spells it.
/// Pre-rounding to the byte in the shader makes the
/// UNORM store exact whatever the hardware conversion's
/// tie rule; `floor(x + 0.5)` rounds half away from zero
/// as the CPU tables do, where WGSL `round` would take
/// ties to even.
pub(super) fn colour_convert_wgsl(spec: ColourConvertSpec) -> String {
    // A byte surface's lanes recover exactly from the
    // normalised load: the byte over 255, scaled back
    // and rounded, is the byte the readback held.
    let lanes = if spec.float_source {
        String::new()
    } else {
        byte_lanes_wgsl().to_string()
    };
    let ten_table = ten_bit_table_wgsl(spec.float_source, spec.surface_base);
    // The window's translation, baked into the load: at
    // offset zero the shader is the one it always was.
    // A byte-mapped descriptor reads the surface's byte
    // space at its own pitch: the texel index divides by
    // the surface stride, and a texel landing in pitch
    // padding or past the surface is zero guest bytes,
    // exactly as the CPU overlay spells it - so the
    // encode is discarded there, not the load alone.
    let (load, zero_pad) = if spec.byte_map != [0; 4] {
        let [_, _, width, height] = spec.byte_map;
        (
            format!(
                "textureLoad(src_tex, vec2<i32>(i32(min(src_x, {}u)), \
                 i32(min(src_y, {}u))), 0)",
                width - 1,
                height - 1
            ),
            "if (!inside) { g0 = 0u; g1 = 0u; g2 = 0u; g3 = 0u; }\n".to_string(),
        )
    } else if spec.src_offset == (0, 0) {
        (
            "textureLoad(src_tex, vec2<i32>(pos.xy), 0)".to_string(),
            String::new(),
        )
    } else {
        (
            format!(
                "textureLoad(src_tex, vec2<i32>(pos.xy) + vec2<i32>({}, {}), 0)",
                spec.src_offset.0, spec.src_offset.1
            ),
            String::new(),
        )
    };
    let byte_index = if spec.byte_map != [0; 4] {
        let [row_texels, stride_px, width, height] = spec.byte_map;
        format!(
            "let texel = {}u + u32(pos.y) * {row_texels}u + u32(pos.x);\n\
             let src_x = texel % {stride_px}u;\n\
             let src_y = texel / {stride_px}u;\n\
             let inside = src_x < {width}u && src_y < {height}u;\n",
            spec.src_offset.0
        )
    } else {
        String::new()
    };
    format!(
        "@group(0) @binding(0) var src_tex: texture_2d<f32>;\n\
         {ten_table}\
         {helpers}\
         @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {{\n\
             let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));\n\
             return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);\n\
         }}\n\
         @fragment fn fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {{\n\
             {byte_index}\
             let c = {load};\n\
             {lanes}\
             var g0 = 0u;\n\
             var g1 = 0u;\n\
             var g2 = 0u;\n\
             var g3 = 0u;\n\
             {encode}\
             {zero_pad}\
             let w16 = g0 | (g1 << 8u);\n\
             let w32 = w16 | (g2 << 16u) | (g3 << 24u);\n\
             let w32hi = 0u;\n\
             return {decode};\n\
         }}\n",
        helpers = CONVERT_HELPERS,
        encode = colour_encode_wgsl(spec),
        decode = if descriptor_is_wide(spec.descriptor_base) || spec.float_output {
            colour_decode_float_wgsl(spec)
        } else {
            format!("vec4<f32>({}) / 255.0", colour_decode_wgsl(spec))
        },
    )
}

impl GxmSceneRenderer {
    /// The cached conversion pipeline for `spec`, creating
    /// it on a miss. Substitution probes this first, so by
    /// planning the pipeline is held and this only answers
    /// its index.
    pub(super) fn colour_convert(
        &mut self,
        device: &Device,
        spec: ColourConvertSpec,
    ) -> PlanResult<usize> {
        let held = self.state.colour_converts.len();
        let index = colour_convert_pipeline(
            &mut self.state.colour_converts,
            self.state.pipeline_cache,
            device,
            spec,
        )?;
        if self.state.colour_converts.len() > held {
            self.state.pipelines_created += 1;
        }
        Ok(index)
    }
}

/// The cached conversion pipeline for `spec` in
/// `converts`, creating it on a miss. Creation failure
/// frees exactly what was made; the caller at
/// substitution reads any failure as "keep the CPU
/// reconstruction", never a refusal the reconstruction
/// would not have made.
pub(super) fn colour_convert_pipeline(
    converts: &mut Vec<CachedColourConvert>,
    pipeline_cache: vk::PipelineCache,
    device: &Device,
    spec: ColourConvertSpec,
) -> PlanResult<usize> {
    if let Some(index) = converts.iter().position(|convert| convert.spec == spec) {
        return Ok(index);
    }
    if converts.len() >= 128 {
        return refuse(IneligibleReason::ResourceLimit);
    }
    let words = wgsl_to_spirv(&colour_convert_wgsl(spec))
        .map_err(|_| refuse_err(IneligibleReason::LinkFailed))?;
    let (set_layout, module, layout, pipeline, render_pass) = build_convert_pipeline(
        device,
        pipeline_cache,
        &words,
        convert_format(spec),
        vk::DescriptorType::SAMPLED_IMAGE,
        0,
    )?;
    converts.push(CachedColourConvert {
        spec,
        set_layout,
        module,
        layout,
        pipeline,
        render_pass,
    });
    Ok(converts.len() - 1)
}

/// The raw half texel a NaN-capable descriptor seeds
/// its float attachment with, as the CPU seed spells
/// it: F16 and F16F16 carry their halves' bits whole,
/// sign and NaN payload included, and F32 rounds to
/// the attachment's half in integer arithmetic, a NaN
/// word saturating to signed infinity as the CPU
/// conversion spells it. The lanes the format does
/// not store read zero and alpha one.
fn colour_decode_raw_wgsl(spec: GuestDecodeSpec) -> String {
    match spec.base_format {
        0x11 => "vec4<u32>(w16, w32 >> 16u, 0u, 0x3c00u)".to_string(),
        0x12 => "vec4<u32>(f32_half_bits(w32), 0u, 0u, 0x3c00u)".to_string(),
        _ => "vec4<u32>(w16, 0u, 0u, 0x3c00u)".to_string(),
    }
}

/// The guest decode shader for one spelling: a
/// fullscreen triangle reading each descriptor texel's
/// guest bytes from the scratch byte space the byte
/// view's copies landed - at the push constants' offset
/// and row pitch - and writing the texel the CPU
/// reconstruction writes, half lanes whole for a wide
/// descriptor, the quantised byte otherwise, and the
/// raw half bits through the attachment's integer
/// view where a NaN-capable float seed spells them.
/// Only the descriptor's own bytes read, so a texel
/// at the scratch's end never names a byte past it.
pub(super) fn guest_decode_wgsl(spec: GuestDecodeSpec) -> String {
    let convert = ColourConvertSpec {
        surface_base: 0,
        colour_selector: 0,
        descriptor_base: spec.base_format,
        descriptor_selector: spec.selector,
        float_source: false,
        src_offset: (0, 0),
        byte_map: [0; 4],
        float_output: false,
    };
    let bytes = descriptor_bytes(spec.base_format).unwrap_or(4);
    let mut guest = String::new();
    for i in 0..8 {
        if i < bytes {
            guest.push_str(&format!("let g{i} = guest_byte(at + {i}u);\n"));
        } else {
            guest.push_str(&format!("let g{i} = 0u;\n"));
        }
    }
    format!(
        "struct Push {{ offset: u32, row_bytes: u32, texel_bytes: u32, pad: u32 }}\n\
         var<immediate> push: Push;\n\
         @group(0) @binding(0) var<storage, read> guest: array<u32>;\n\
         {helpers}\
         {raw_helper}\
         fn guest_byte(at: u32) -> u32 {{\n\
             return (guest[at >> 2u] >> ((at & 3u) * 8u)) & 0xffu;\n\
         }}\n\
         @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {{\n\
             let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));\n\
             return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);\n\
         }}\n\
         @fragment fn fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<{lane}> {{\n\
             let at = push.offset + u32(pos.y) * push.row_bytes\n\
                 + u32(pos.x) * push.texel_bytes;\n\
             {guest}\
             let w16 = g0 | (g1 << 8u);\n\
             let w32 = w16 | (g2 << 16u) | (g3 << 24u);\n\
             let w32hi = g4 | (g5 << 8u) | (g6 << 16u) | (g7 << 24u);\n\
             return {decode};\n\
         }}\n",
        helpers = CONVERT_HELPERS,
        raw_helper = if spec.raw_texels {
            "fn f32_half_bits(bits: u32) -> u32 {\n\
                 let sign = (bits >> 16u) & 0x8000u;\n\
                 var mant = bits & 0x7fffffu;\n\
                 let exp = i32((bits >> 23u) & 0xffu) - 127 + 15;\n\
                 if (exp >= 31) { return sign | 0x7c00u; }\n\
                 if (exp <= 0) {\n\
                     if (exp < -10) { return sign; }\n\
                     mant |= 0x800000u;\n\
                     let shift = u32(14 - exp);\n\
                     let half = mant >> shift;\n\
                     let rem = mant & ((1u << shift) - 1u);\n\
                     let tie = 1u << (shift - 1u);\n\
                     let round = select(0u, 1u, rem > tie || (rem == tie && (half & 1u) == 1u));\n\
                     return sign | (half + round);\n\
                 }\n\
                 let half = (u32(exp) << 10u) | (mant >> 13u);\n\
                 let rem = mant & 0x1fffu;\n\
                 let round = select(0u, 1u, rem > 0x1000u || (rem == 0x1000u && ((mant >> 13u) & 1u) == 1u));\n\
                 return sign | (half + round);\n\
             }\n"
        } else {
            ""
        },
        lane = if spec.raw_texels { "u32" } else { "f32" },
        decode = if spec.raw_texels {
            colour_decode_raw_wgsl(spec)
        } else if spec.float_output() {
            colour_decode_float_wgsl(convert)
        } else {
            format!("vec4<f32>({}) / 255.0", colour_decode_wgsl(convert))
        },
    )
}

/// The image format a guest decode writes: half texels
/// where the descriptor's lanes are float, the byte
/// image otherwise - the reconstruction's own upload
/// spelling, gamma through its sRGB view - and the
/// integer spelling of the half texels where a
/// NaN-capable float seed writes their bits whole.
pub(super) fn guest_decode_format(spec: GuestDecodeSpec) -> vk::Format {
    if spec.raw_texels {
        vk::Format::R16G16B16A16_UINT
    } else if spec.float_output() {
        vk::Format::R16G16B16A16_SFLOAT
    } else {
        vk::Format::R8G8B8A8_UNORM
    }
}

impl GxmSceneRenderer {
    /// The cached guest decode pipeline for `spec`,
    /// creating it on a miss, as
    /// [`Self::colour_convert`] spells it.
    pub(super) fn guest_decode(
        &mut self,
        device: &Device,
        spec: GuestDecodeSpec,
    ) -> PlanResult<usize> {
        let held = self.state.guest_decodes.len();
        let index = guest_decode_pipeline(
            &mut self.state.guest_decodes,
            self.state.pipeline_cache,
            device,
            spec,
        )?;
        if self.state.guest_decodes.len() > held {
            self.state.pipelines_created += 1;
        }
        Ok(index)
    }
}

/// The cached guest decode pipeline for `spec` in
/// `decodes`, creating it on a miss; creation failure
/// frees exactly what was made, and the caller at
/// substitution keeps the CPU reconstruction.
pub(super) fn guest_decode_pipeline(
    decodes: &mut Vec<CachedGuestDecode>,
    pipeline_cache: vk::PipelineCache,
    device: &Device,
    spec: GuestDecodeSpec,
) -> PlanResult<usize> {
    if let Some(index) = decodes.iter().position(|decode| decode.spec == spec) {
        return Ok(index);
    }
    if decodes.len() >= 128 {
        return refuse(IneligibleReason::ResourceLimit);
    }
    let words = wgsl_to_spirv(&guest_decode_wgsl(spec))
        .map_err(|_| refuse_err(IneligibleReason::LinkFailed))?;
    let (set_layout, module, layout, pipeline, render_pass) = build_convert_pipeline(
        device,
        pipeline_cache,
        &words,
        guest_decode_format(spec),
        vk::DescriptorType::STORAGE_BUFFER,
        16,
    )?;
    decodes.push(CachedGuestDecode {
        spec,
        set_layout,
        module,
        layout,
        pipeline,
        render_pass,
    });
    Ok(decodes.len() - 1)
}

/// One conversion pipeline whole - set layout, module,
/// layout, pipeline and its single-attachment pass -
/// from its words, the attachment format it writes,
/// the one fragment binding it reads and its push
/// constant bytes. Creation failure frees exactly
/// what was made.
fn build_convert_pipeline(
    device: &Device,
    pipeline_cache: vk::PipelineCache,
    words: &[u32],
    format: vk::Format,
    binding: vk::DescriptorType,
    push_bytes: u32,
) -> PlanResult<(
    vk::DescriptorSetLayout,
    vk::ShaderModule,
    vk::PipelineLayout,
    vk::Pipeline,
    vk::RenderPass,
)> {
    let d = device.handle().clone();
    let mut set_layout = vk::DescriptorSetLayout::null();
    let mut module = vk::ShaderModule::null();
    let mut layout = vk::PipelineLayout::null();
    let mut render_pass = vk::RenderPass::null();
    let built = (|| -> PlanResult<vk::Pipeline> {
        set_layout = descriptor_layout(
            &d,
            &[(0, binding, vk::ShaderStageFlags::FRAGMENT)],
        )?;
        let module_info = vk::ShaderModuleCreateInfo::default().code(words);
        // SAFETY: module_info and the words it borrows outlive the call.
        module =
            unsafe { d.create_shader_module(&module_info, None) }.map_err(VulkanError::from)?;
        let set_layouts = [set_layout];
        let push_ranges = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::FRAGMENT)
            .offset(0)
            .size(push_bytes)];
        let layout_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&set_layouts)
            .push_constant_ranges(if push_bytes == 0 {
                &[][..]
            } else {
                &push_ranges[..]
            });
        // SAFETY: layout_info and the layouts it borrows outlive the call.
        layout =
            unsafe { d.create_pipeline_layout(&layout_info, None) }.map_err(VulkanError::from)?;
        // One attachment - RGBA8 for a byte descriptor,
        // half texels for a float one - stored, left in
        // attachment layout for the caller's barrier
        // to make it shader-readable, as the depth
        // conversion leaves its own. The fullscreen
        // triangle writes every texel, so the load
        // discards instead of clearing first.
        let attachments = [vk::AttachmentDescription::default()
            .format(format)
            .samples(vk::SampleCountFlags::TYPE_1)
            .load_op(vk::AttachmentLoadOp::DONT_CARE)
            .store_op(vk::AttachmentStoreOp::STORE)
            .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
            .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
            .initial_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .final_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
        let colour_refs = [vk::AttachmentReference::default()
            .attachment(0)
            .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
        let subpasses = [vk::SubpassDescription::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .color_attachments(&colour_refs)];
        let dependencies = [
            vk::SubpassDependency::default()
                .src_subpass(vk::SUBPASS_EXTERNAL)
                .dst_subpass(0)
                .src_stage_mask(
                    vk::PipelineStageFlags::FRAGMENT_SHADER
                        | vk::PipelineStageFlags::TRANSFER
                        | vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                )
                .dst_stage_mask(
                    vk::PipelineStageFlags::FRAGMENT_SHADER
                        | vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                )
                .src_access_mask(
                    vk::AccessFlags::SHADER_READ
                        | vk::AccessFlags::TRANSFER_WRITE
                        | vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                )
                .dst_access_mask(
                    vk::AccessFlags::SHADER_READ
                        | vk::AccessFlags::COLOR_ATTACHMENT_READ
                        | vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                ),
            vk::SubpassDependency::default()
                .src_subpass(0)
                .dst_subpass(vk::SUBPASS_EXTERNAL)
                .src_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
                .dst_stage_mask(
                    vk::PipelineStageFlags::VERTEX_SHADER | vk::PipelineStageFlags::FRAGMENT_SHADER,
                )
                .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ),
        ];
        let pass_info = vk::RenderPassCreateInfo::default()
            .attachments(&attachments)
            .subpasses(&subpasses)
            .dependencies(&dependencies);
        // SAFETY: pass_info and everything it borrows outlive the call.
        render_pass =
            unsafe { d.create_render_pass(&pass_info, None) }.map_err(VulkanError::from)?;
        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(module)
                .name(c"vs"),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(module)
                .name(c"fs"),
        ];
        let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
        let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let viewport_state = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        let rasterizer = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(vk::CullModeFlags::NONE)
            .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
            .line_width(1.0);
        let multisample = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(false)
            .depth_write_enable(false)
            .stencil_test_enable(false);
        let blend_attachments = [vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(false)
            .color_write_mask(vk::ColorComponentFlags::RGBA)];
        let blend =
            vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_attachments);
        let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);
        let pipeline_info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vertex_input)
            .input_assembly_state(&input_assembly)
            .viewport_state(&viewport_state)
            .rasterization_state(&rasterizer)
            .multisample_state(&multisample)
            .depth_stencil_state(&depth_stencil)
            .color_blend_state(&blend)
            .dynamic_state(&dynamic)
            .layout(layout)
            .render_pass(render_pass)
            .subpass(0);
        // SAFETY: pipeline_info and everything it borrows
        // outlive the call.
        let pipelines =
            unsafe { d.create_graphics_pipelines(pipeline_cache, &[pipeline_info], None) }
                .map_err(|(_, e)| VulkanError::from(e))?;
        Ok(pipelines[0])
    })();
    match built {
        Ok(pipeline) => Ok((set_layout, module, layout, pipeline, render_pass)),
        Err(error) => {
            // SAFETY: creation failed partway; nothing was
            // submitted naming these handles.
            unsafe {
                if render_pass != vk::RenderPass::null() {
                    d.destroy_render_pass(render_pass, None);
                }
                if layout != vk::PipelineLayout::null() {
                    d.destroy_pipeline_layout(layout, None);
                }
                if module != vk::ShaderModule::null() {
                    d.destroy_shader_module(module, None);
                }
                if set_layout != vk::DescriptorSetLayout::null() {
                    d.destroy_descriptor_set_layout(set_layout, None);
                }
            }
            Err(error)
        }
    }
}
