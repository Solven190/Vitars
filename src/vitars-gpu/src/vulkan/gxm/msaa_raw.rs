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

/// The stored-grid scale of a guest multisample mode:
/// 2x stores two samples side by side, 4x a 2x2 grid.
/// `None` for single-sample and unknown modes.
pub(super) fn sample_scale(mode: u32) -> Option<(u32, u32)> {
    match mode {
        1 => Some((2, 1)),
        2 => Some((2, 2)),
        _ => None,
    }
}

/// The stored-grid scale of a rasterisation sample
/// count, the same mapping by count.
pub(super) fn sample_scale_for_count(samples: u32) -> (u32, u32) {
    match samples {
        2 => (2, 1),
        4 => (2, 2),
        _ => (1, 1),
    }
}

/// Whether `target` stores raw samples in guest memory:
/// a multisampled mode without the downscale resolve,
/// actually rasterised multisampled. Anti-aliasing off
/// forces one sample on both paths, so under it the
/// surface is the resolved image as the wgpu path keeps
/// it; a forced count keeps the guest count here, so the
/// raw grid is still the guest's. A raw64 surface
/// rasterises single-sample here either way.
pub(super) fn raw_msaa(target: &RttTarget) -> bool {
    !target.msaa_downscale
        && sample_scale(target.multisample).is_some()
        && target_sample_count(
            target.multisample,
            target.msaa_downscale,
            vitars_platform::knobs::msaa_mode(),
        )
        .is_some_and(|samples| samples > 1)
        && !vitars_platform::gpu::raw64_color_format(target.format)
}

/// The extent `target`'s colour surface occupies in
/// guest memory and in its retained image: the stored
/// sample grid for a raw multisample target, the raster
/// extent otherwise.
pub(super) fn stored_extent(target: &RttTarget) -> (u32, u32) {
    if raw_msaa(target) {
        let (scale_x, scale_y) = sample_scale(target.multisample).expect("raw mode scales");
        (
            target.width.saturating_mul(scale_x),
            target.height.saturating_mul(scale_y),
        )
    } else {
        (target.width, target.height)
    }
}

/// A scene's raw stored facts as planning holds them:
/// whether the pass is raw at all - a scene whose draws
/// all skip is exactly its clear, so its stored grid is
/// never written and the pass is not raw whatever the
/// target stores - and the stored extent the pass
/// plans at, the sample grid where raw, the raster
/// extent otherwise.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct RawStored {
    pub(super) raw: bool,
    pub(super) width: u32,
    pub(super) height: u32,
}

impl RawStored {
    pub(super) fn assemble(target: &RttTarget, draws_anything: bool) -> Self {
        let raw = draws_anything && raw_msaa(target);
        let (width, height) = if raw {
            stored_extent(target)
        } else {
            (target.width, target.height)
        };
        Self { raw, width, height }
    }
}

/// The sample count a scene rasterises at: one for a
/// raw64 surface, the anti-aliasing setting's decision
/// otherwise, one where the guest mode is unknown and
/// planning refuses by name anyway.
pub(super) fn scene_samples(target: &RttTarget) -> u32 {
    if vitars_platform::gpu::raw64_color_format(target.format) {
        1
    } else {
        target_sample_count(
            target.multisample,
            target.msaa_downscale,
            vitars_platform::knobs::msaa_mode(),
        )
        .unwrap_or(1)
    }
}

/// The guest byte range `target`'s colour surface
/// occupies, priced at its stored extent.
pub(super) fn target_bytes(target: &RttTarget) -> u64 {
    let (width, height) = stored_extent(target);
    surface_bytes(target.stride_px, width, height, target.format)
}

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
    pub(super) module: vk::ShaderModule,
    pub(super) layout: vk::PipelineLayout,
    pub(super) pipeline: vk::Pipeline,
    pub(super) render_pass: vk::RenderPass,
}

impl CachedExpand {
    pub(super) fn destroy(&self, device: &ash::Device) {
        // SAFETY: the owner idled the device first, and every
        // handle here was created on it by `expand_pipeline`.
        unsafe {
            device.destroy_pipeline(self.pipeline, None);
            device.destroy_pipeline_layout(self.layout, None);
            device.destroy_shader_module(self.module, None);
            device.destroy_descriptor_set_layout(self.set_layout, None);
            device.destroy_render_pass(self.render_pass, None);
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
        let words = wgsl_to_spirv(&expand_wgsl(samples))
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
            layout =
                unsafe { d.create_pipeline_layout(&layout_info, None) }.map_err(VulkanError::from)?;
            // One single-sample attachment of the surface's
            // kind, stored, left in attachment layout for
            // the caller's barrier. The fullscreen triangle
            // writes every stored texel, so the load
            // discards. An sRGB kind decodes on the sampled
            // load and encodes on the store, the roundtrip
            // the composition seed already relies on.
            let attachments = [vk::AttachmentDescription::default()
                .format(kind.format())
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
            let pipelines =
                unsafe { d.create_graphics_pipelines(self.state.pipeline_cache, &[pipeline_info], None) }
                    .map_err(|(_, e)| VulkanError::from(e))?;
            Ok(pipelines[0])
        })();
        match built {
            Ok(pipeline) => {
                self.state.pipelines_created += 1;
                self.state.expands.push(CachedExpand {
                    samples,
                    kind,
                    set_layout,
                    module,
                    layout,
                    pipeline,
                    render_pass,
                });
                Ok(self.state.expands.len() - 1)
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
