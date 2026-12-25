//! Encoding a composite writer's guest bytes on the GPU.
//!
//! A descriptor or seed overlay two surfaces wrote
//! between them lands in the scratch byte space in pass
//! order: identity-encoded writers copy there whole,
//! but a packed, permuted, single-channel or
//! packed-float writer's guest bytes are no copy's, so
//! the composite materialised every surface it touched
//! behind a fence, encoded and reconstructed on the
//! CPU and uploaded the result. The encode dispatch
//! instead replays that writer's guest encode per
//! texel - the conversion shader's own encode arms,
//! lane for lane as the CPU encode spells them - and
//! writes its tight rows into the scratch where the
//! overlay paints them, between the copies around it.
//! The byte view or guest decode then reads the
//! composite whole, and no surface crosses to the CPU.
//! A NaN-capable float writer encodes from its raw
//! half bits through the integer view, never a float
//! load a repack could canonicalise. A spelling the
//! encode cannot spell - a device without the
//! support, a pipeline the cache cannot build -
//! keeps the CPU overlay whole. The encode arms
//! themselves live here too, shared with the
//! retained-surface conversion.

use super::colour_convert::{CONVERT_HELPERS, byte_lanes_wgsl, ten_bit_table_wgsl};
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


/// Threads one encode dispatch launches for a part:
/// a one- or two-byte guest texel groups the texels
/// sharing a scratch word under one thread, so the
/// word lands in one store instead of two atomics a
/// texel contending for it; wider texels keep a
/// thread each. The shader derives the same grouping
/// from the push constants, so the two spellings of
/// the count must agree.
pub(super) fn guest_encode_threads(width: u32, rows: u32, guest_bpp: u32) -> u32 {
    let group = match guest_bpp {
        1 => 4,
        2 => 2,
        _ => 1,
    };
    width.div_ceil(group) * rows
}

/// Widening one raw half to the f32 bits the CPU
/// encode spells: subnormals normalised, infinity
/// signed, a NaN canonical with its sign, as the CPU
/// half widening spells each.
const WIDEN_HALF_WGSL: &str = "fn widen_half(h: u32) -> u32 {\n\
     let sign = (h & 0x8000u) << 16u;\n\
     let exp = (h >> 10u) & 0x1fu;\n\
     let mant = h & 0x3ffu;\n\
     if (exp == 0u) {\n\
         if (mant == 0u) { return sign; }\n\
         var m = mant;\n\
         var e = 113u;\n\
         while ((m & 0x400u) == 0u) { m <<= 1u; e -= 1u; }\n\
         return sign | (e << 23u) | ((m & 0x3ffu) << 13u);\n\
     }\n\
     if (exp == 31u) {\n\
         if (mant == 0u) { return sign | 0x7f800000u; }\n\
         return sign | 0x7fc00000u;\n\
     }\n\
     return sign | ((exp + 112u) << 23u) | (mant << 13u);\n\
 }\n";

/// The encode compute shader for one spelling: one
/// thread a scratch word's worth of surface texels
/// (see [`guest_encode_threads`]), loading each from
/// the retained image - a byte surface through its
/// UNORM view, so an sRGB surface's raw bytes recover
/// as the readback held them, a NaN-capable float
/// surface through its integer view, so its halves'
/// raw bits recover whole - encoding its guest
/// bytes and writing the group's bytes into the
/// scratch at the push constants' shift and guest
/// pitch. A full aligned word lands in one atomic
/// store; a partial group at a row's end, an unaligned
/// group and a wider texel write each word chunk they
/// touch under an atomic mask, so bytes outside the
/// group keep the writer beneath. A part's groups are
/// disjoint, and the recording barriers order
/// overlapping parts in pass order, so the latest
/// writer wins whole.
pub(super) fn guest_encode_wgsl(spec: GuestEncodeSpec) -> String {
    let convert = ColourConvertSpec {
        surface_base: spec.surface_base,
        colour_selector: spec.colour_selector,
        descriptor_base: 0,
        descriptor_selector: 0,
        float_source: spec.float_source,
        src_offset: (0, 0),
        byte_map: [0; 4],
        float_output: false,
    };
    let lanes = if spec.float_source {
        String::new()
    } else {
        byte_lanes_wgsl().to_string()
    };
    // Raw halves: the integer view's first word holds
    // the red and green halves whole, as the CPU
    // encode copies them; F32 widens the red half in
    // integer arithmetic, never through a float load.
    let (src_type, helpers, texel) = if spec.raw_halves {
        let word = match spec.surface_base {
            0xF000_0000 => "raw.x & 0xffffu",
            0x1080_0000 => "widen_half(raw.x & 0xffffu)",
            _ => "raw.x",
        };
        (
            "u32",
            WIDEN_HALF_WGSL.to_string(),
            format!(
                "let raw = textureLoad(src_tex, vec2<i32>(i32(x), i32(y)), 0);\n\
                 var g0 = 0u;\n\
                 var g1 = 0u;\n\
                 var g2 = 0u;\n\
                 var g3 = 0u;\n\
                 let w = {word};\n\
                 g0 = w & 0xffu;\n\
                 g1 = (w >> 8u) & 0xffu;\n\
                 g2 = (w >> 16u) & 0xffu;\n\
                 g3 = (w >> 24u) & 0xffu;\n"
            ),
        )
    } else {
        (
            "f32",
            format!(
                "{}{}",
                ten_bit_table_wgsl(spec.float_source, spec.surface_base),
                CONVERT_HELPERS
            ),
            format!(
                "let c = textureLoad(src_tex, vec2<i32>(i32(x), i32(y)), 0);\n\
                 {lanes}\
                 var g0 = 0u;\n\
                 var g1 = 0u;\n\
                 var g2 = 0u;\n\
                 var g3 = 0u;\n\
                 {}",
                colour_encode_wgsl(convert)
            ),
        )
    };
    format!(
        "struct Push {{ shift: u32, pitch_bytes: u32, width: u32, rows: u32, \
             guest_bpp: u32, pad: u32 }}\n\
         var<immediate> push: Push;\n\
         @group(0) @binding(0) var<storage, read_write> scratch: array<atomic<u32>>;\n\
         @group(0) @binding(1) var src_tex: texture_2d<{src_type}>;\n\
         {helpers}\
         @compute @workgroup_size(64) fn cs(\
             @builtin(global_invocation_id) id: vec3<u32>) {{\n\
             var group = 1u;\n\
             if (push.guest_bpp == 1u) {{ group = 4u; }}\n\
             else if (push.guest_bpp == 2u) {{ group = 2u; }}\n\
             let groups = (push.width + group - 1u) / group;\n\
             if (id.x >= groups * push.rows) {{ return; }}\n\
             let x0 = (id.x % groups) * group;\n\
             let y = id.x / groups;\n\
             var word = 0u;\n\
             var count = 0u;\n\
             for (var k = 0u; k < group; k++) {{\n\
                 let x = x0 + k;\n\
                 if (x >= push.width) {{ break; }}\n\
                 {texel}\
                 word |= (g0 | (g1 << 8u) | (g2 << 16u) | (g3 << 24u)) \
                     << (count * 8u);\n\
                 count += push.guest_bpp;\n\
             }}\n\
             let at = push.shift + y * push.pitch_bytes + x0 * push.guest_bpp;\n\
             var done = 0u;\n\
             while (done < count) {{\n\
                 let byte_at = at + done;\n\
                 let shift = (byte_at & 3u) * 8u;\n\
                 let chunk = min(count - done, 4u - (byte_at & 3u));\n\
                 let bits = (word >> (done * 8u)) << shift;\n\
                 if (chunk == 4u) {{\n\
                     atomicStore(&scratch[byte_at >> 2u], bits);\n\
                 }} else {{\n\
                     let mask = ((1u << (chunk * 8u)) - 1u) << shift;\n\
                     atomicAnd(&scratch[byte_at >> 2u], ~mask);\n\
                     atomicOr(&scratch[byte_at >> 2u], bits & mask);\n\
                 }}\n\
                 done += chunk;\n\
             }}\n\
         }}\n"
    )
}

/// One cached encode pipeline, by spelling.
pub(super) struct CachedGuestEncode {
    pub(super) spec: GuestEncodeSpec,
    pub(super) set_layout: vk::DescriptorSetLayout,
    pub(super) module: vk::ShaderModule,
    pub(super) layout: vk::PipelineLayout,
    pub(super) pipeline: vk::Pipeline,
}

impl CachedGuestEncode {
    pub(super) fn destroy(&self, device: &ash::Device) {
        // SAFETY: the owner idled the device first, and
        // every handle here was created on it by
        // `guest_encode_pipeline`.
        unsafe {
            device.destroy_pipeline(self.pipeline, None);
            device.destroy_pipeline_layout(self.layout, None);
            device.destroy_shader_module(self.module, None);
            device.destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}

impl GxmSceneRenderer {
    /// The cached encode pipeline for `spec`, creating
    /// it on a miss. Substitution probes this first, so
    /// by planning the pipeline is held and this only
    /// answers its index.
    pub(super) fn guest_encode(
        &mut self,
        device: &Device,
        spec: GuestEncodeSpec,
    ) -> PlanResult<usize> {
        let held = self.state.guest_encodes.len();
        let index = guest_encode_pipeline(
            &mut self.state.guest_encodes,
            self.state.pipeline_cache,
            device,
            spec,
        )?;
        if self.state.guest_encodes.len() > held {
            self.state.pipelines_created += 1;
        }
        Ok(index)
    }
}

/// The cached encode pipeline for `spec` in `encodes`,
/// creating it on a miss. Creation failure frees
/// exactly what was made; the caller at substitution
/// reads any failure as "keep the CPU overlay", never
/// a refusal the overlay would not have made.
pub(super) fn guest_encode_pipeline(
    encodes: &mut Vec<CachedGuestEncode>,
    pipeline_cache: vk::PipelineCache,
    device: &Device,
    spec: GuestEncodeSpec,
) -> PlanResult<usize> {
    if let Some(index) = encodes.iter().position(|encode| encode.spec == spec) {
        return Ok(index);
    }
    if encodes.len() >= 64 {
        return refuse(IneligibleReason::ResourceLimit);
    }
    let words = wgsl_to_spirv(&guest_encode_wgsl(spec))
        .map_err(|_| refuse_err(IneligibleReason::LinkFailed))?;
    let d = device.handle().clone();
    let mut set_layout = vk::DescriptorSetLayout::null();
    let mut module = vk::ShaderModule::null();
    let mut layout = vk::PipelineLayout::null();
    let built = (|| -> PlanResult<vk::Pipeline> {
        set_layout = descriptor_layout(
            &d,
            &[
                (
                    0,
                    vk::DescriptorType::STORAGE_BUFFER,
                    vk::ShaderStageFlags::COMPUTE,
                ),
                (
                    1,
                    vk::DescriptorType::SAMPLED_IMAGE,
                    vk::ShaderStageFlags::COMPUTE,
                ),
            ],
        )?;
        let module_info = vk::ShaderModuleCreateInfo::default().code(&words);
        // SAFETY: module_info and the words it borrows outlive the call.
        module =
            unsafe { d.create_shader_module(&module_info, None) }.map_err(VulkanError::from)?;
        let set_layouts = [set_layout];
        let push_ranges = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(24)];
        let layout_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&set_layouts)
            .push_constant_ranges(&push_ranges);
        // SAFETY: layout_info and the layouts it borrows outlive the call.
        layout =
            unsafe { d.create_pipeline_layout(&layout_info, None) }.map_err(VulkanError::from)?;
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(c"cs");
        let pipeline_info = vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(layout);
        // SAFETY: pipeline_info and everything it borrows
        // outlive the call.
        let pipelines =
            unsafe { d.create_compute_pipelines(pipeline_cache, &[pipeline_info], None) }
                .map_err(|(_, e)| VulkanError::from(e))?;
        Ok(pipelines[0])
    })();
    match built {
        Ok(pipeline) => {
            encodes.push(CachedGuestEncode {
                spec,
                set_layout,
                module,
                layout,
                pipeline,
            });
            Ok(encodes.len() - 1)
        }
        Err(error) => {
            // SAFETY: creation failed partway; nothing was
            // submitted naming these handles.
            unsafe {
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
