//! Decoding guest bytes into the texel a descriptor
//! declares, on the GPU: the scratch byte space a
//! composite overlay landed in, read back through the
//! conversion shader's decode half so no surface
//! crosses to the CPU for its reconstruction. The
//! decode arms themselves live here too, shared
//! with the retained-surface conversion.
//! Recorded split of `scene.rs` (the restructure's
//! ownership and chain slice, `docs/vulkan-restructure.md`,
//! gate 3).

use super::Device;
use super::refusal::IneligibleReason;
use super::scene_aux::AuxShared;
use super::scene_convert_support::guest_decode_format;
use super::scene_gates::PlanResult;
use super::scene_gates::refuse;
use super::scene_plan_surface::ColourConvertSpec;
use super::scene_plan_surface::GuestDecodeSpec;
use super::scene_renderer::GxmSceneRenderer;
use super::scene_sample_plan::CachedGuestDecode;
use super::scene_target_spelling::descriptor_bytes;
use ash::vk;

use super::scene_colour_convert::{build_convert_pipeline, convert_helpers_wgsl};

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
pub(crate) fn colour_decode_float_wgsl(spec: ColourConvertSpec) -> String {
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
                format!(
                    "vec4<f32>({}, {}, {}, 1.0)",
                    lane("g2"),
                    lane("g1"),
                    lane("g0")
                )
            } else {
                format!(
                    "vec4<f32>({}, {}, {}, 1.0)",
                    lane("g0"),
                    lane("g1"),
                    lane("g2")
                )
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
pub(crate) fn colour_decode_wgsl(spec: ColourConvertSpec) -> String {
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
                    &lane("(w32hi & 0xffffu)"),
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
pub(crate) fn guest_decode_wgsl(spec: GuestDecodeSpec) -> String {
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
        helpers = convert_helpers_wgsl(&if spec.raw_texels {
            colour_decode_raw_wgsl(spec)
        } else if spec.float_output() {
            colour_decode_float_wgsl(convert)
        } else {
            colour_decode_wgsl(convert)
        }),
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

impl GxmSceneRenderer {
    /// The cached guest decode pipeline for `spec`,
    /// creating it on a miss, as
    /// [`Self::colour_convert`] spells it.
    pub(crate) fn guest_decode(
        &mut self,
        device: &Device,
        spec: GuestDecodeSpec,
    ) -> PlanResult<usize> {
        let held = self.state.guest_decodes.len();
        let index = guest_decode_pipeline(
            &mut self.state.guest_decodes,
            &self.state.aux,
            self.state.pipeline.driver,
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
/// `decodes`, creating it on a miss through the shared
/// auxiliary objects; the caller at
/// substitution keeps the CPU reconstruction.
pub(crate) fn guest_decode_pipeline(
    decodes: &mut Vec<CachedGuestDecode>,
    aux: &std::cell::RefCell<AuxShared>,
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
    let (set_layout, layout, pipeline, render_pass) = build_convert_pipeline(
        aux,
        device,
        pipeline_cache,
        &guest_decode_wgsl(spec),
        guest_decode_format(spec),
        vk::DescriptorType::STORAGE_BUFFER,
        16,
    )?;
    decodes.push(CachedGuestDecode {
        spec,
        set_layout,
        layout,
        pipeline,
        render_pass,
    });
    Ok(decodes.len() - 1)
}
