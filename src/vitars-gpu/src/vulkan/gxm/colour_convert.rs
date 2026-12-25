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
    let (load, zero_pad, byte_index) = if spec.byte_map != [0; 4] {
        (
            "textureLoad(src_tex, vec2<i32>(i32(min(src_x, push.width - 1u)), \
             i32(min(src_y, push.height - 1u))), 0)"
                .to_string(),
            "if (!inside) { g0 = 0u; g1 = 0u; g2 = 0u; g3 = 0u; }\n".to_string(),
            "let texel = push.offset.x + u32(pos.y) * push.row_texels + u32(pos.x);\n\
             let src_x = texel % push.stride_px;\n\
             let src_y = texel / push.stride_px;\n\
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
         struct ConvertPush {{ offset: vec2<u32>, row_texels: u32, stride_px: u32, width: u32, height: u32 }}\n\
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
        helpers = CONVERT_HELPERS,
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
/// stride and extent the load divides by, in the
/// shader's `ConvertPush` order. The caller is
/// recording inside its safety contract, the pipeline
/// and its layout already bound.
pub(super) unsafe fn record_convert_push(
    d: &ash::Device,
    command: vk::CommandBuffer,
    layout: vk::PipelineLayout,
    spec: ColourConvertSpec,
) {
    let mut push = [0u8; 24];
    for (slot, value) in push.chunks_exact_mut(4).zip([
        spec.src_offset.0,
        spec.src_offset.1,
        spec.byte_map[0],
        spec.byte_map[1],
        spec.byte_map[2],
        spec.byte_map[3],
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
    // Creation reads the pipeline spec alone; the
    // window geometry pushes at record.
    let spec = spec.pipeline_spec();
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
        24,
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

/// One conversion pipeline whole - set layout, module,
/// layout, pipeline and its single-attachment pass -
/// from its words, the attachment format it writes,
/// the one fragment binding it reads and its push
/// constant bytes. Creation failure frees exactly
/// what was made.
pub(super) fn build_convert_pipeline(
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
