//! Sampler, seed and alpha-fix pipelines: the small
//! cached Vulkan objects a pass binds beside its draws.
//! Recorded split of `scene.rs` (the restructure's
//! ownership and chain slice, `docs/vulkan-restructure.md`,
//! gate 3).

use super::Device;
use super::VulkanError;
use super::refusal::IneligibleReason;
use super::refusal::note_refusal;
use super::scene_gates::PlanError;
use super::scene_gates::PlanResult;
use super::scene_gates::refuse;
use super::scene_live_state::SAMPLER_CACHE_HARD_CAP;
#[cfg(test)]
use super::scene_plan::note_sampler_probe;
use super::scene_plan_shape::sample_scale_for_count;
use super::scene_plan_texture::SamplerKey;
use super::scene_record_host::CachedAlphaFix;
use super::scene_record_host::CachedSeed;
use super::scene_renderer::GxmSceneRenderer;
use super::shader::create_shader_module;
use super::shader::wgsl_to_spirv;
use super::translate::ColourKind;
use super::translate::sample_flags;
use super::translate::sampler_address_mode;
use super::translate::sampler_filter;
use super::translate::sampler_mipmap_mode;
use ash::vk;

impl GxmSceneRenderer {
    /// The sampler for `key`, created on its first
    /// sighting. A state this scene already probed
    /// answers from the scene memo beside the index,
    /// stamping the same eviction tick a probe
    /// stamped; a state new to the scene probes the
    /// index, which still creates and refuses exact.
    /// The memo stands only under 32 states, past
    /// which its scan would cost what the probe does
    /// and the scene probes direct.
    pub(crate) fn sampler(
        &mut self,
        device: &Device,
        key: SamplerKey,
        memo: &mut Vec<(SamplerKey, usize)>,
    ) -> PlanResult<vk::Sampler> {
        let memoised = memo.len() < 32;
        if memoised && let Some(&(_, index)) = memo.iter().find(|(held, _)| *held == key) {
            debug_assert_eq!(self.state.samplers[index].0, key);
            self.state.cache_tick += 1;
            self.state.samplers[index].2 = self.state.cache_tick;
            return Ok(self.state.samplers[index].1);
        }
        #[cfg(test)]
        note_sampler_probe();
        if let Some(&index) = self.state.sampler_index.get(&key) {
            self.state.cache_tick += 1;
            self.state.samplers[index].2 = self.state.cache_tick;
            if memoised {
                memo.push((key, index));
            }
            return Ok(self.state.samplers[index].1);
        }
        // Past the soft cap the cache grows until the next
        // chain begin evicts its coldest; only the hard
        // cap refuses.
        if self.state.samplers.len() >= SAMPLER_CACHE_HARD_CAP {
            return refuse(IneligibleReason::ResourceLimit);
        }
        let info = vk::SamplerCreateInfo::default()
            .mag_filter(sampler_filter(key.mag_linear))
            .min_filter(sampler_filter(key.min_linear))
            .mipmap_mode(sampler_mipmap_mode(key.mip_linear))
            .address_mode_u(
                sampler_address_mode(key.addr_u, device.sampler_mirror_clamp_to_edge())
                    .ok_or_else(|| {
                        note_refusal(
                            IneligibleReason::SamplerState,
                            format!("addr modes {} {}", key.addr_u, key.addr_v),
                        );
                        IneligibleReason::SamplerState
                    })?,
            )
            .address_mode_v(
                sampler_address_mode(key.addr_v, device.sampler_mirror_clamp_to_edge())
                    .ok_or_else(|| {
                        note_refusal(
                            IneligibleReason::SamplerState,
                            format!("addr modes {} {}", key.addr_u, key.addr_v),
                        );
                        IneligibleReason::SamplerState
                    })?,
            )
            .address_mode_w(vk::SamplerAddressMode::REPEAT)
            .mip_lod_bias(0.0)
            .min_lod(key.lod_min as f32)
            .max_lod(f32::from_bits(key.max_lod_bits))
            .border_color(vk::BorderColor::FLOAT_TRANSPARENT_BLACK)
            .anisotropy_enable(key.anisotropy > 1)
            .max_anisotropy(key.anisotropy.max(1) as f32);
        // SAFETY: info outlives the call.
        let sampler =
            unsafe { device.handle().create_sampler(&info, None) }.map_err(VulkanError::from)?;
        self.state.cache_tick += 1;
        self.state.samplers_created += 1;
        if key.addr_u == 3 || key.addr_v == 3 {
            if device.sampler_mirror_clamp_to_edge() {
                self.state.mirror_clamp_exact += 1;
            } else {
                self.state.mirror_clamp_fallback += 1;
            }
        }
        let index = self.state.samplers.len();
        self.state
            .samplers
            .push((key, sampler, self.state.cache_tick));
        self.state.sampler_index.insert(key, index);
        if memoised {
            memo.push((key, index));
        }
        Ok(sampler)
    }
    /// The cached composition-seed pipeline for one sample
    /// count and depth format, creating it against
    /// `render_pass` on a miss through the shared auxiliary
    /// objects. An alpha fix on a raw64 seed spells nothing
    /// in its shader, so it is the raw pipeline.
    pub(crate) fn seed_pipeline(
        &mut self,
        device: &Device,
        samples: u32,
        depth_format: vk::Format,
        depthless: bool,
        colour: ColourKind,
        alpha_fix: bool,
        raw: bool,
        render_pass: vk::RenderPass,
    ) -> Result<usize, VulkanError> {
        // A depthless seed names no depth format, and a
        // raw64 seed's shader never reads the alpha fix.
        let alpha_fix = alpha_fix && colour != ColourKind::Raw64;
        let depth_format = if depthless {
            vk::Format::D32_SFLOAT
        } else {
            depth_format
        };
        if let Some(index) = self.state.seed_pipelines.iter().position(|seed| {
            seed.samples == samples
                && seed.depth_format == depth_format
                && seed.depthless == depthless
                && seed.colour == colour
                && seed.alpha_fix == alpha_fix
                && seed.raw == raw
        }) {
            return Ok(index);
        }
        // The retained texel, loaded exactly: no filtering can
        // invent a colour the retained image does not hold.
        // An F11F11F10 seed forces the alpha lane its guest
        // format never stored, preserving the RGB halves.
        // A raw seed contracts the stored grid: each
        // sample loads its own stored texel, row-major.
        // A resolved seed loads the one texel into every
        // sample.
        let (scale_x, scale_y) = sample_scale_for_count(samples);
        let at = if raw {
            format!(
                "vec2<i32>(vec2<u32>(pos.xy) * vec2<u32>({scale_x}u, {scale_y}u) + vec2<u32>(sample % {scale_x}u, sample / {scale_x}u))"
            )
        } else {
            "vec2<i32>(pos.xy)".to_string()
        };
        let sample_param = if raw {
            ", @builtin(sample_index) sample: u32"
        } else {
            ""
        };
        let (tex_ty, out_ty, load) = if colour == ColourKind::Raw64 {
            (
                "texture_2d<u32>",
                "vec2<u32>",
                format!("textureLoad(seed_tex, {at}, 0).xy"),
            )
        } else if alpha_fix {
            (
                "texture_2d<f32>",
                "vec4<f32>",
                format!("vec4<f32>(textureLoad(seed_tex, {at}, 0).rgb, 1.0)"),
            )
        } else {
            (
                "texture_2d<f32>",
                "vec4<f32>",
                format!("textureLoad(seed_tex, {at}, 0)"),
            )
        };
        let wgsl = format!(
            "@group(0) @binding(0) var seed_tex: {tex_ty};
             @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {{
                 let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
                 return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
             }}
             @fragment fn fs(@builtin(position) pos: vec4<f32>{sample_param}) -> @location(0) {out_ty} {{
                 return {load};
             }}"
        );
        let d = device.handle().clone();
        let (set_layout, module, layout) = {
            let mut aux = self.state.aux.borrow_mut();
            let set_layout = aux.set_layout(
                &d,
                &[(
                    0,
                    vk::DescriptorType::SAMPLED_IMAGE,
                    vk::ShaderStageFlags::FRAGMENT,
                )],
            )?;
            // The seed has no CPU fallback spelling: a
            // refused translation is the shader error it
            // always was, not a plan refusal.
            let module = aux.module(&d, &wgsl).map_err(|error| match error {
                PlanError::Vulkan(error) => error,
                PlanError::Ineligible(_) => {
                    VulkanError::Shader("seed shader link failed".to_string())
                }
            })?;
            let layout = aux.pipeline_layout(&d, set_layout, vk::ShaderStageFlags::FRAGMENT, 0)?;
            (set_layout, module, layout)
        };
        let built = (|| -> Result<vk::Pipeline, VulkanError> {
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
            // One fragment per pixel writes every covered
            // sample, which is the seed: each sample starts
            // from the retained texel, not from a share of it.
            // A raw seed names its sample, so it shades once
            // per sample; planning refuses it where the
            // device cannot.
            let multisample = vk::PipelineMultisampleStateCreateInfo::default()
                .rasterization_samples(sample_flags(samples))
                .sample_shading_enable(raw)
                .min_sample_shading(if raw { 1.0 } else { 0.0 });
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
            // outlive the call; the pass is the scene's own.
            let pipelines = unsafe {
                d.create_graphics_pipelines(self.state.pipeline.driver, &[pipeline_info], None)
            }
            .map_err(|(_, e)| VulkanError::from(e))?;
            Ok(pipelines[0])
        })();
        let pipeline = built?;
        self.state.pipelines_created += 1;
        self.state.seed_pipelines.push(CachedSeed {
            samples,
            depth_format,
            depthless,
            colour,
            alpha_fix,
            raw,
            set_layout,
            layout,
            pipeline,
        });
        Ok(self.state.seed_pipelines.len() - 1)
    }

    /// The cached alpha-fix pipeline and its render pass,
    /// created on first use: one float attachment loaded
    /// and stored in attachment layout, a fullscreen draw
    /// writing alpha one through an alpha-only mask.
    /// Creation failure frees exactly what was made.
    pub(crate) fn alpha_fix_pipeline(
        &mut self,
        device: &Device,
    ) -> Result<(vk::RenderPass, vk::Pipeline), VulkanError> {
        if let Some(alpha_fix) = &self.state.alpha_fix {
            return Ok((alpha_fix.render_pass, alpha_fix.pipeline));
        }
        let words = wgsl_to_spirv(
            "@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
                 let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
                 return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
             }
             @fragment fn fs() -> @location(0) vec4<f32> {
                 return vec4<f32>(0.0, 0.0, 0.0, 1.0);
             }",
        )?;
        let d = device.handle().clone();
        let mut module = vk::ShaderModule::null();
        let mut layout = vk::PipelineLayout::null();
        let mut render_pass = vk::RenderPass::null();
        let built = (|| -> Result<vk::Pipeline, VulkanError> {
            module = create_shader_module(&d, &words)?;
            let layout_info = vk::PipelineLayoutCreateInfo::default();
            // SAFETY: layout_info outlives the call.
            layout = unsafe { d.create_pipeline_layout(&layout_info, None) }?;
            let attachments = [vk::AttachmentDescription::default()
                .format(ColourKind::Float16.format())
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(vk::AttachmentLoadOp::LOAD)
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
                        vk::PipelineStageFlags::TRANSFER
                            | vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    )
                    .dst_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
                    .src_access_mask(
                        vk::AccessFlags::TRANSFER_WRITE | vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                    )
                    .dst_access_mask(
                        vk::AccessFlags::COLOR_ATTACHMENT_READ
                            | vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                    ),
                vk::SubpassDependency::default()
                    .src_subpass(0)
                    .dst_subpass(vk::SUBPASS_EXTERNAL)
                    .src_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
                    .dst_stage_mask(
                        vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                            | vk::PipelineStageFlags::FRAGMENT_SHADER,
                    )
                    .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
                    .dst_access_mask(
                        vk::AccessFlags::COLOR_ATTACHMENT_READ
                            | vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                            | vk::AccessFlags::SHADER_READ,
                    ),
            ];
            let pass_info = vk::RenderPassCreateInfo::default()
                .attachments(&attachments)
                .subpasses(&subpasses)
                .dependencies(&dependencies);
            // SAFETY: pass_info and everything it borrows outlive the call.
            render_pass = unsafe { d.create_render_pass(&pass_info, None) }?;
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
            // Alpha alone: the RGB halves the seed loaded
            // are the surface, preserved whole.
            let blend_attachments = [vk::PipelineColorBlendAttachmentState::default()
                .blend_enable(false)
                .color_write_mask(vk::ColorComponentFlags::A)];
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
                d.create_graphics_pipelines(self.state.pipeline.driver, &[pipeline_info], None)
            }
            .map_err(|(_, e)| VulkanError::from(e))?;
            Ok(pipelines[0])
        })();
        match built {
            Ok(pipeline) => {
                self.state.pipelines_created += 1;
                self.state.alpha_fix = Some(CachedAlphaFix {
                    module,
                    layout,
                    pipeline,
                    render_pass,
                });
                Ok((render_pass, pipeline))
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
                }
                Err(error)
            }
        }
    }
}
