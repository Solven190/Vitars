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

use super::guest_decode::{colour_decode_float_wgsl, colour_decode_wgsl};
use super::guest_encode::colour_encode_wgsl;
use super::*;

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
/// its float spelling's ties included. A packed
/// float lane's scale is a power of two, spelled
/// as its biased exponent field in bits where an
/// `exp2` a lane is a special-function sequence a
/// texel, and the SE5M9 word's finest shared
/// exponent follows from the largest lane's own
/// exponent - the candidate sixteen past it,
/// corrected by the one step the 511.5 mantissa
/// bound allows, saturating where the CPU search
/// fell off its end - where the search paid that
/// sequence up to thirty-two times a texel.
/// One lane helper a spelling may call, by the name
/// its call sites spell.
const CONVERT_HELPER_TABLE: &[(&str, &str)] = &[
    ("clamped", r#"    fn clamped(v: f32) -> f32 {
    return min(select(0.0, v, v > 0.0), 1.0);
    }
"#),
    ("clamp_byte", r#"    fn clamp_byte(v: f32) -> u32 {
    let x = clamped(v) * 255.0;
    let f = floor(x);
    return u32(f) + select(0u, 1u, x - f >= 0.5);
    }
"#),
    ("quantise", r#"    fn quantise(c: u32, max: u32) -> u32 {
    return (c * max + 127u) / 255u;
    }
"#),
    ("signed5", r#"    fn signed5(c: u32) -> u32 {
    let x = (f32(c) / 255.0 * 2.0 - 1.0) * 15.0;
    let s = i32(sign(x) * floor(abs(x) + 0.5));
    return u32(clamp(s, -15, 15)) & 0x1fu;
    }
"#),
    ("half_bits", r#"    fn half_bits(v: f32) -> u32 {
    return pack2x16float(vec2<f32>(v, 0.0)) & 0xffffu;
    }
"#),
    ("half_value", r#"    fn half_value(bits: u32) -> f32 {
    return unpack2x16float(bits).x;
    }
"#),
    ("packed_word", r#"    fn packed_word(v: f32, mant: u32) -> u32 {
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
"#),
    ("pow2_scale", r#"    fn pow2_scale(biased: u32) -> f32 {
    return bitcast<f32>(biased << 23u);
    }
"#),
    ("ten_bit_value", r#"    fn ten_bit_value(bits: u32) -> f32 {
    let exp = bits >> 5u;
    let mant = bits & 0x1fu;
    if (exp == 0u) {
    return f32(mant) * pow2_scale(108u);
    }
    return (1.0 + f32(mant) * 0.03125) * pow2_scale(exp + 112u);
    }
"#),
    ("ten_bit_byte", r#"    fn ten_bit_byte(bits: u32) -> u32 {
    return clamp_byte(ten_bit_value(bits));
    }
"#),
    ("f11_value", r#"    fn f11_value(bits: u32, mant: u32) -> f32 {
    let exp = bits >> mant;
    let frac = f32(bits & ((1u << mant) - 1u)) * pow2_scale(127u - mant);
    if (exp == 0u) {
    return frac * pow2_scale(113u);
    }
    return (1.0 + frac) * pow2_scale(exp + 112u);
    }
"#),
    ("f11_byte", r#"    fn f11_byte(bits: u32, mant: u32) -> u32 {
    return clamp_byte(f11_value(bits, mant));
    }
"#),
    ("se5_value", r#"    fn se5_value(m: u32, exp: u32) -> f32 {
    return f32(m) * pow2_scale(exp + 103u);
    }
"#),
    ("se5_word", r#"    fn se5_word(a0: f32, a1: f32, a2: f32) -> u32 {
    let x0 = max(a0, 0.0);
    let x1 = max(a1, 0.0);
    let x2 = max(a2, 0.0);
    let c0 = select(x0, 0.0, x0 != x0);
    let c1 = select(x1, 0.0, x1 != x1);
    let c2 = select(x2, 0.0, x2 != x2);
    let top = max(c0, max(c1, c2));
    let e = i32((bitcast<u32>(top) >> 23u) & 0xffu) - 127;
    var exp = u32(clamp(e + 16, 0, 31));
    var scale = pow2_scale(151u - exp);
    var m0 = u32(floor(c0 * scale + 0.5));
    var m1 = u32(floor(c1 * scale + 0.5));
    var m2 = u32(floor(c2 * scale + 0.5));
    if (m0 > 0x1ffu || m1 > 0x1ffu || m2 > 0x1ffu) {
    if (exp == 31u) {
    return (31u << 27u) | (0x1ffu << 18u) | (0x1ffu << 9u) | 0x1ffu;
    }
    exp += 1u;
    scale = pow2_scale(151u - exp);
    m0 = u32(floor(c0 * scale + 0.5));
    m1 = u32(floor(c1 * scale + 0.5));
    m2 = u32(floor(c2 * scale + 0.5));
    }
    return (exp << 27u) | (m2 << 18u) | (m1 << 9u) | m0;
    }
"#),
    ("se5_byte", r#"    fn se5_byte(m: u32, exp: u32) -> u32 {
    return clamp_byte(se5_value(m, exp));
    }
"#),
    ("unorm16_byte", r#"    fn unorm16_byte(raw: u32) -> u32 {
    return (raw * 255u + 32767u) / 65535u;
    }
"#),
    ("snorm16_byte", r#"    fn snorm16_byte(raw: u32) -> u32 {
    let v = bitcast<i32>(raw << 16u) >> 16u;
    if (v <= 0) { return 0u; }
    return (u32(v) * 255u + 16383u) / 32767u;
    }
"#),
    ("s5_byte", r#"    fn s5_byte(v: u32) -> u32 {
    const S5_BYTE: array<u32, 32> = array<u32, 32>(
    128u, 136u, 145u, 153u, 162u, 170u, 179u, 187u,
    196u, 204u, 213u, 221u, 230u, 238u, 247u, 255u,
    0u, 0u, 8u, 17u, 25u, 34u, 42u, 51u,
    59u, 68u, 77u, 85u, 94u, 102u, 111u, 119u);
    return S5_BYTE[v & 31u];
    }
"#),
    ("s8_byte", r#"    fn s8_byte(b: u32) -> u32 {
    let s = bitcast<i32>(b << 24u) >> 24u;
    return clamp_byte(f32(s) / 127.0);
    }
"#),
];

/// The lane helpers `body` calls, their own callees
/// with them, in table order: a spelling splices
/// only its own helpers, where the whole block rode
/// every convert, decode and encode variant and
/// naga keeps an uncalled function in the module,
/// so the driver compiled every lane spelling a
/// variant - 3117 SPIR-V words and 22 functions for
/// a byte copy and a ten-bit decode. A call names
/// its helper whole: the name stands before its
/// parenthesis with no identifier character before
/// it, so `f32_half_bits(` never summons
/// `half_bits`.
pub(super) fn convert_helpers_wgsl(body: &str) -> String {
    let calls = |text: &str, name: &str| {
        text.match_indices(name).any(|(at, _)| {
            text[at + name.len()..].starts_with('(')
                && (at == 0
                    || !text[..at]
                        .chars()
                        .next_back()
                        .is_some_and(|c| c.is_ascii_alphanumeric() || c == '_'))
        })
    };
    let mut kept = vec![false; CONVERT_HELPER_TABLE.len()];
    let mut work = body.to_string();
    loop {
        let mut grew = false;
        for (at, (name, text)) in CONVERT_HELPER_TABLE.iter().enumerate() {
            if !kept[at] && calls(&work, name) {
                kept[at] = true;
                work.push_str(text);
                grew = true;
            }
        }
        if !grew {
            break;
        }
    }
    CONVERT_HELPER_TABLE
        .iter()
        .zip(&kept)
        .filter(|(_, kept)| **kept)
        .map(|((_, text), _)| *text)
        .collect()
}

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
    // The window's translation pushes per conversion:
    // the shader spelling is the format conversion
    // alone, plain or byte-mapped, and every window
    // geometry of it shares the one pipeline. A
    // byte-mapped descriptor reads the surface's byte
    // space at its own pitch: the texel index divides
    // by the surface stride, and a texel landing in
    // pitch padding or past the surface is zero guest
    // bytes, exactly as the CPU overlay spells it - so
    // the encode is discarded there, not the load alone.
    // The division spells the stride's reciprocal,
    // pushed beside it, corrected by the one step the
    // bound allows: a texel index a surface spells
    // stays under stride * (height + 1) at the surface
    // extent cap, so the true row stays under 4097 and
    // the float product lands within a thousandth of
    // it, never a whole row out. An integer division
    // by the runtime stride is a software sequence a
    // texel on the phone's GPU, paid every conversion.
    let (load, zero_pad, byte_index) = if spec.byte_map != [0; 4] {
        (
            "textureLoad(src_tex, vec2<i32>(i32(min(src_x, push.width - 1u)), \
             i32(min(src_y, push.height - 1u))), 0)"
                .to_string(),
            "if (!inside) { g0 = 0u; g1 = 0u; g2 = 0u; g3 = 0u; }\n".to_string(),
            "let texel = push.offset.x + u32(pos.y) * push.row_texels + u32(pos.x);\n\
             var src_y = u32(f32(texel) * push.inv_stride);\n\
             if ((src_y + 1u) * push.stride_px <= texel) { src_y += 1u; }\n\
             if (src_y * push.stride_px > texel) { src_y -= 1u; }\n\
             let src_x = texel - src_y * push.stride_px;\n\
             let inside = src_x < push.width && src_y < push.height;\n"
                .to_string(),
        )
    } else {
        (
            "textureLoad(src_tex, vec2<i32>(pos.xy) + vec2<i32>(push.offset), 0)".to_string(),
            String::new(),
            String::new(),
        )
    };
    format!(
        "@group(0) @binding(0) var src_tex: texture_2d<f32>;\n\
         struct ConvertPush {{ offset: vec2<u32>, row_texels: u32, stride_px: u32, width: u32, height: u32, inv_stride: f32 }}\n\
         var<immediate> push: ConvertPush;\n\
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
        helpers = convert_helpers_wgsl(&format!(
            "{lanes}{}{}",
            colour_encode_wgsl(spec),
            if descriptor_is_wide(spec.descriptor_base) || spec.float_output {
                colour_decode_float_wgsl(spec)
            } else {
                colour_decode_wgsl(spec)
            }
        )),
        encode = colour_encode_wgsl(spec),
        decode = if descriptor_is_wide(spec.descriptor_base) || spec.float_output {
            colour_decode_float_wgsl(spec)
        } else {
            format!("vec4<f32>({}) / 255.0", colour_decode_wgsl(spec))
        },
    )
}

/// Push one conversion's window geometry: the source
/// offset and, byte-mapped, the row texels, surface
/// stride and extent the load divides by and the
/// stride's reciprocal it divides with, in the
/// shader's `ConvertPush` order. The caller is
/// recording inside its safety contract, the pipeline
/// and its layout already bound.
pub(super) unsafe fn record_convert_push(
    d: &ash::Device,
    command: vk::CommandBuffer,
    layout: vk::PipelineLayout,
    spec: ColourConvertSpec,
) {
    let mut push = [0u8; 28];
    for (slot, value) in push.chunks_exact_mut(4).zip([
        spec.src_offset.0,
        spec.src_offset.1,
        spec.byte_map[0],
        spec.byte_map[1],
        spec.byte_map[2],
        spec.byte_map[3],
        if spec.byte_map[1] == 0 {
            0
        } else {
            (1.0f32 / spec.byte_map[1] as f32).to_bits()
        },
    ]) {
        slot.copy_from_slice(&value.to_le_bytes());
    }
    // SAFETY: as the caller's recording contract.
    unsafe {
        d.cmd_push_constants(command, layout, vk::ShaderStageFlags::FRAGMENT, 0, &push);
    }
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
            &self.state.aux,
            self.state.pipeline.driver,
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
/// `converts`, creating it on a miss through the shared
/// auxiliary objects; the caller at
/// substitution reads any failure as "keep the CPU
/// reconstruction", never a refusal the reconstruction
/// would not have made.
pub(super) fn colour_convert_pipeline(
    converts: &mut Vec<CachedColourConvert>,
    aux: &std::cell::RefCell<AuxShared>,
    pipeline_cache: vk::PipelineCache,
    device: &Device,
    spec: ColourConvertSpec,
) -> PlanResult<usize> {
    // Creation reads the pipeline spec alone; the
    // window geometry pushes at record.
    let spec = spec.pipeline_spec();
    if let Some(index) = converts.iter().position(|convert| convert.spec == spec) {
        return Ok(index);
    }
    if converts.len() >= 128 {
        return refuse(IneligibleReason::ResourceLimit);
    }
    let (set_layout, layout, pipeline, render_pass) = build_convert_pipeline(
        aux,
        device,
        pipeline_cache,
        &colour_convert_wgsl(spec),
        convert_format(spec),
        vk::DescriptorType::SAMPLED_IMAGE,
        28,
    )?;
    converts.push(CachedColourConvert {
        spec,
        set_layout,
        layout,
        pipeline,
        render_pass,
    });
    Ok(converts.len() - 1)
}

/// One conversion pipeline from its shader spelling, the
/// attachment format it writes, the one fragment binding
/// it reads and its push constant bytes, through the
/// shared auxiliary objects: the set and pipeline layouts,
/// the module and the single-attachment pass are the
/// shared cache's, so a variant creates its pipeline
/// alone and a refused creation destroys none of them.
pub(super) fn build_convert_pipeline(
    aux: &std::cell::RefCell<AuxShared>,
    device: &Device,
    pipeline_cache: vk::PipelineCache,
    wgsl: &str,
    format: vk::Format,
    binding: vk::DescriptorType,
    push_bytes: u32,
) -> PlanResult<(
    vk::DescriptorSetLayout,
    vk::PipelineLayout,
    vk::Pipeline,
    vk::RenderPass,
)> {
    let d = device.handle().clone();
    let (set_layout, module, layout, render_pass) = {
        let mut aux = aux.borrow_mut();
        let set_layout =
            aux.set_layout(
                &d,
                &[(0, binding, vk::ShaderStageFlags::FRAGMENT)],
            )?;
        let module = aux.module(&d, wgsl)?;
        let layout = aux.pipeline_layout(
            &d,
            set_layout,
            vk::ShaderStageFlags::FRAGMENT,
            push_bytes,
        )?;
        let render_pass = aux.render_pass(&d, format, AuxPass::Convert)?;
        (set_layout, module, layout, render_pass)
    };
    let built = (|| -> PlanResult<vk::Pipeline> {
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
    let pipeline = built?;
    Ok((set_layout, layout, pipeline, render_pass))
}
