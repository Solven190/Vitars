//! Converting a retained float surface to the guest texel
//! its own texture form declares, on the GPU.
//!
//! The retained image holds halves whatever the guest
//! format packed, so no view spells the guest texel and a
//! direct bind would invent values the overlay never
//! spelled: HDR past one, a garbage alpha lane, lanes the
//! format drops. The conversion shader instead replays
//! the overlay's encode-then-decode quantisation exactly -
//! pack each lane as the guest format packs it, decode it
//! back, clamp to the byte - so the sampled image is the
//! reconstruction, produced where the surface already
//! rests instead of across a fence wait and the CPU.

use super::*;

/// The channel routing a conversion writes, as a WGSL
/// expression over the loaded texel `c`: each lane first
/// quantised as its guest format spells it, then routed
/// as the descriptor selector reads it.
fn colour_convert_routing(spec: ColourConvertSpec) -> String {
    let cs = spec.colour_selector;
    let ts = spec.descriptor_selector;
    // SWIZZLE1 over one quantised lane, as the CPU decode
    // spells it.
    let swizzle1 = |lane: &str| match ts {
        0 => format!("vec4<f32>({lane}, 0.0, 0.0, 1.0)"),
        1 => format!("vec4<f32>({lane}, 0.0, 0.0, 0.0)"),
        2 => format!("vec4<f32>({lane}, 1.0, 1.0, 1.0)"),
        3 => format!("vec4<f32>({lane}, {lane}, {lane}, {lane})"),
        4 => format!("vec4<f32>({lane}, {lane}, {lane}, 0.0)"),
        5 => format!("vec4<f32>({lane}, {lane}, {lane}, 1.0)"),
        6 => format!("vec4<f32>(0.0, 0.0, 0.0, {lane})"),
        _ => format!("vec4<f32>(1.0, 1.0, 1.0, {lane})"),
    };
    // SWIZZLE2 over two quantised lanes.
    let swizzle2 = |r: &str, g: &str| match ts {
        1 => format!("vec4<f32>({r}, {g}, 0.0, 0.0)"),
        2 => format!("vec4<f32>({r}, {r}, {r}, {g})"),
        3 => format!("vec4<f32>({g}, {g}, {g}, {r})"),
        4 => format!("vec4<f32>({r}, {g}, {r}, {g})"),
        5 => format!("vec4<f32>({g}, {r}, 0.0, 0.0)"),
        _ => format!("vec4<f32>({r}, {g}, 0.0, 1.0)"),
    };
    match spec.surface_base {
        // F16 and F32 carry the red lane alone.
        0xF000_0000 | 0x1080_0000 => swizzle1("byte(c.r)"),
        // F16F16 carries red and green.
        0x0080_0000 => swizzle2("byte(c.r)", "byte(c.g)"),
        // F11F11F10: the 10-bit lane is the one the colour
        // selector put at the top - red under selector 1,
        // blue otherwise - and the descriptor selector
        // swaps red and blue back where only one of them
        // is selector 1, as the CPU encode and decode read
        // every other selector as the unswapped order.
        // Alpha is not stored; the guest texel is opaque.
        0x2100_0000 => {
            let (r_mant, b_mant) = if cs == 1 { (5, 6) } else { (6, 5) };
            let r = format!("packed(c.r, {r_mant}u)");
            let b = format!("packed(c.b, {b_mant}u)");
            if (cs == 1) == (ts == 1) {
                format!("vec4<f32>({r}, packed(c.g, 6u), {b}, 1.0)")
            } else {
                format!("vec4<f32>({b}, packed(c.g, 6u), {r}, 1.0)")
            }
        }
        // U2F10F10F10: three 10-bit lanes under a 2-bit
        // unorm alpha, red at the top under selector 1.
        _ => {
            let alpha = "floor(clamped(c.a) * 3.0 + 0.5) / 3.0";
            if (cs == 1) == (ts == 1) {
                format!("vec4<f32>(packed(c.r, 5u), packed(c.g, 5u), packed(c.b, 5u), {alpha})")
            } else {
                format!("vec4<f32>(packed(c.b, 5u), packed(c.g, 5u), packed(c.r, 5u), {alpha})")
            }
        }
    }
}

/// The conversion shader for one spec: a fullscreen
/// triangle loading each texel of the retained float
/// surface and writing the guest texel the binding
/// declares, quantised as the CPU reconstruction spells
/// it. Pre-rounding to the byte in the shader makes the
/// UNORM store exact whatever the hardware conversion's
/// tie rule; `floor(x + 0.5)` rounds half away from zero
/// as the CPU decode does, where WGSL `round` would take
/// ties to even.
pub(super) fn colour_convert_wgsl(spec: ColourConvertSpec) -> String {
    format!(
        "@group(0) @binding(0) var src_tex: texture_2d<f32>;\n\
         fn clamped(v: f32) -> f32 {{\n\
             return min(select(0.0, v, v > 0.0), 1.0);\n\
         }}\n\
         fn byte(v: f32) -> f32 {{\n\
             return floor(clamped(v) * 255.0 + 0.5) / 255.0;\n\
         }}\n\
         fn packed(v: f32, mant: u32) -> f32 {{\n\
             if (!(v > 0.0)) {{ return 0.0; }}\n\
             let max_finite = (30u << mant) | ((1u << mant) - 1u);\n\
             let bits = bitcast<u32>(v);\n\
             let exp = i32((bits >> 23u) & 0xffu) - 112;\n\
             if (exp >= 31) {{ return byte(decode_packed(max_finite, mant)); }}\n\
             let frac = bits & 0x7fffffu;\n\
             var full: u32;\n\
             var shift: u32;\n\
             if (exp >= 1) {{\n\
                 full = (u32(exp) << 23u) | frac;\n\
                 shift = 23u - mant;\n\
             }} else {{\n\
                 let s = i32(23u - mant) + 1 - exp;\n\
                 if (s >= 32) {{ return 0.0; }}\n\
                 full = frac | 0x800000u;\n\
                 shift = u32(s);\n\
             }}\n\
             let u = min((full + (1u << (shift - 1u))) >> shift, max_finite);\n\
             return byte(decode_packed(u, mant));\n\
         }}\n\
         fn decode_packed(u: u32, mant: u32) -> f32 {{\n\
             let exp = u >> mant;\n\
             let frac = f32(u & ((1u << mant) - 1u)) / f32(1u << mant);\n\
             if (exp == 0u) {{ return frac * 0.00006103515625; }}\n\
             return (1.0 + frac) * exp2(f32(exp) - 15.0);\n\
         }}\n\
         @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {{\n\
             let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));\n\
             return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);\n\
         }}\n\
         @fragment fn fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {{\n\
             let c = textureLoad(src_tex, vec2<i32>(pos.xy), 0);\n\
             return {};\n\
         }}\n",
        colour_convert_routing(spec)
    )
}

impl GxmSceneRenderer {
    /// The cached conversion pipeline for `spec`, creating
    /// it on a miss. Creation failure frees exactly what
    /// was made.
    pub(super) fn colour_convert(
        &mut self,
        device: &Device,
        spec: ColourConvertSpec,
    ) -> PlanResult<usize> {
        if let Some(index) = self
            .state
            .colour_converts
            .iter()
            .position(|convert| convert.spec == spec)
        {
            return Ok(index);
        }
        if self.state.colour_converts.len() >= 128 {
            return refuse(IneligibleReason::ResourceLimit);
        }
        let words = wgsl_to_spirv(&colour_convert_wgsl(spec))
            .map_err(|_| refuse_err(IneligibleReason::LinkFailed))?;
        let d = device.handle().clone();
        let mut set_layout = vk::DescriptorSetLayout::null();
        let mut module = vk::ShaderModule::null();
        let mut layout = vk::PipelineLayout::null();
        let mut render_pass = vk::RenderPass::null();
        let built = (|| -> PlanResult<vk::Pipeline> {
            set_layout = descriptor_layout(
                &d,
                &[(
                    0,
                    vk::DescriptorType::SAMPLED_IMAGE,
                    vk::ShaderStageFlags::FRAGMENT,
                )],
            )?;
            let module_info = vk::ShaderModuleCreateInfo::default().code(&words);
            // SAFETY: module_info and the words it borrows outlive the call.
            module =
                unsafe { d.create_shader_module(&module_info, None) }.map_err(VulkanError::from)?;
            let set_layouts = [set_layout];
            let layout_info = vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts);
            // SAFETY: layout_info and the layouts it borrows outlive the call.
            layout = unsafe { d.create_pipeline_layout(&layout_info, None) }
                .map_err(VulkanError::from)?;
            // One RGBA8 attachment, cleared and stored, left
            // in attachment layout for the caller's barrier
            // to make it shader-readable, as the depth
            // conversion leaves its own.
            let attachments = [vk::AttachmentDescription::default()
                .format(vk::Format::R8G8B8A8_UNORM)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(vk::AttachmentLoadOp::CLEAR)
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
                        vk::PipelineStageFlags::VERTEX_SHADER
                            | vk::PipelineStageFlags::FRAGMENT_SHADER,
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
            let dynamic =
                vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);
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
            let pipelines = unsafe {
                d.create_graphics_pipelines(self.state.pipeline_cache, &[pipeline_info], None)
            }
            .map_err(|(_, e)| VulkanError::from(e))?;
            Ok(pipelines[0])
        })();
        match built {
            Ok(pipeline) => {
                self.state.colour_converts.push(CachedColourConvert {
                    spec,
                    set_layout,
                    module,
                    layout,
                    pipeline,
                    render_pass,
                });
                Ok(self.state.colour_converts.len() - 1)
            }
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
}
