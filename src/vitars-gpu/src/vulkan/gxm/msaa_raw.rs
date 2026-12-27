//! Raw-sample multisample storage: the stored extent a
//! target without the downscale resolve keeps in guest
//! memory, and the per-sample expansion that fills its
//! retained image.
//!
//! A multisampled target whose colour surface stores raw
//! samples holds every sample in guest memory at the
//! stored extent: 4x as a 2x2 grid per raster texel, 2x
//! as a 2x1 grid (the depth surface of a 2x target is
//! twice the colour's width, which is the same layout).
//! The retained image carries that stored extent, so a
//! later descriptor sampling the raw grid binds it
//! exactly and a later composition contracts it back
//! into the samples. Sample order within the grid is
//! row-major - sample 0 top-left, then right, then the
//! next row - matching the Vulkan standard sample
//! positions' order; nothing in the repository documents
//! the guest's own order, so that mapping is an
//! assumption, stated here rather than buried.

use super::*;

/// Where sample `sample` of a `samples`-count target
/// sits in its stored grid, row-major.
#[cfg(test)]
pub(super) fn sample_offset(samples: u32, sample: u32) -> (u32, u32) {
    let (scale_x, _) = sample_scale_for_count(samples);
    (sample % scale_x, sample / scale_x)
}

/// The expansion shader: a fullscreen triangle over the
/// stored extent loading each stored texel's own sample
/// out of the multisampled attachment.
pub(super) fn expand_wgsl(samples: u32) -> String {
    let (scale_x, scale_y) = sample_scale_for_count(samples);
    format!(
        "@group(0) @binding(0) var src_tex: texture_multisampled_2d<f32>;\n\
         @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {{\n\
             let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));\n\
             return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);\n\
         }}\n\
         @fragment fn fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {{\n\
             let at = vec2<u32>(pos.xy);\n\
             let pixel = vec2<i32>(at / vec2<u32>({scale_x}u, {scale_y}u));\n\
             let sample = (at.y % {scale_y}u) * {scale_x}u + (at.x % {scale_x}u);\n\
             return textureLoad(src_tex, pixel, sample);\n\
         }}\n"
    )
}

/// One cached expansion pipeline: the multisampled
/// attachment sampled per stored texel into a
/// single-sample image of the same colour kind.
pub(super) struct CachedExpand {
    pub(super) samples: u32,
    pub(super) kind: ColourKind,
    pub(super) set_layout: vk::DescriptorSetLayout,
    pub(super) layout: vk::PipelineLayout,
    pub(super) pipeline: vk::Pipeline,
    pub(super) render_pass: vk::RenderPass,
}

impl CachedExpand {
    pub(super) fn destroy(&self, device: &ash::Device) {
        // SAFETY: the owner idled the device first, and
        // the pipeline was created on it by
        // `expand_pipeline`. The layouts, module and pass
        // are shared auxiliary entries and outlive it.
        unsafe {
            device.destroy_pipeline(self.pipeline, None);
        }
    }
}

impl GxmSceneRenderer {
    /// The cached expansion pipeline for `samples` into
    /// a `kind` image, creating it on a miss.
    pub(super) fn expand_pipeline(
        &mut self,
        device: &Device,
        samples: u32,
        kind: ColourKind,
    ) -> PlanResult<usize> {
        if let Some(index) = self
            .state
            .expands
            .iter()
            .position(|expand| expand.samples == samples && expand.kind == kind)
        {
            return Ok(index);
        }
        let d = device.handle().clone();
        let (set_layout, module, layout, render_pass) = {
            let mut aux = self.state.aux.borrow_mut();
            let set_layout = aux.set_layout(
                &d,
                &[(
                    0,
                    vk::DescriptorType::SAMPLED_IMAGE,
                    vk::ShaderStageFlags::FRAGMENT,
                )],
            )?;
            let module = aux.module(&d, &expand_wgsl(samples))?;
            let layout =
                aux.pipeline_layout(
                    &d,
                    set_layout,
                    vk::ShaderStageFlags::FRAGMENT,
                    0,
                )?;
            // One single-sample attachment of the surface's
            // kind, as the conversion pass spells it: an
            // sRGB kind decodes on the sampled load and
            // encodes on the store, the roundtrip the
            // composition seed already relies on.
            let render_pass =
                aux.render_pass(&d, kind.format(), AuxPass::Convert)?;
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
            let pipelines =
                unsafe { d.create_graphics_pipelines(self.state.pipeline.driver, &[pipeline_info], None) }
                    .map_err(|(_, e)| VulkanError::from(e))?;
            Ok(pipelines[0])
        })();
        let pipeline = built?;
        self.state.pipelines_created += 1;
        self.state.expands.push(CachedExpand {
            samples,
            kind,
            set_layout,
            layout,
            pipeline,
            render_pass,
        });
        Ok(self.state.expands.len() - 1)
    }
}
