//! Decoding guest bytes into the texel a descriptor
//! declares, on the GPU: the scratch byte space a
//! composite overlay landed in, read back through the
//! conversion shader's decode half so no surface
//! crosses to the CPU for its reconstruction.

use super::colour_convert::{
    build_convert_pipeline, colour_decode_float_wgsl, colour_decode_wgsl, CONVERT_HELPERS,
};
use super::*;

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
