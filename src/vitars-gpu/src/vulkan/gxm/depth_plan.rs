//! Planning depth and stencil plane samples and their
//! conversion from the retained surface.

use super::*;

use ash::vk::Handle as _;

/// Whether a retained depth surface may carry sampled
/// usage at `samples`: the format samples, and sampled
/// usage itself carries the count. A format sampling
/// only single-sample must not gain sampled usage on a
/// multisampled image, however it attaches.
pub(super) fn depth_sampleable(
    device: &Device,
    format: vk::Format,
    samples: u32,
) -> bool {
    sampled_counts_carry(
        device
            .format_features(format)
            .contains(vk::FormatFeatureFlags::SAMPLED_IMAGE),
        device.image_sample_counts(
            format,
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
                | vk::ImageUsageFlags::TRANSFER_SRC
                | vk::ImageUsageFlags::TRANSFER_DST
                | vk::ImageUsageFlags::SAMPLED,
        ),
        samples,
    )
}

/// The count judgement behind [`depth_sampleable`].
pub(super) fn sampled_counts_carry(
    sampled_feature: bool,
    counts: Option<vk::SampleCountFlags>,
    samples: u32,
) -> bool {
    sampled_feature
        && (samples == 1
            || counts.is_some_and(|counts| counts.contains(sample_flags(samples))))
}

/// Whether a depth or stencil plane sample filters
/// linearly within its one converted level. Mip
/// filtering alone does not count: the conversion
/// carries a single level and the sampler's max lod
/// is zero, so no mip blend ever happens, and a
/// mip-only ask must not force the half-float
/// spelling or a refusal.
fn depth_sample_linear(
    min_filter_linear: bool,
    mag_filter_linear: bool,
    mip_filter: u32,
) -> bool {
    let _ = mip_filter;
    min_filter_linear || mag_filter_linear
}

/// The converted image's format: the first candidate
/// the device can attach and sample, filtering
/// linearly where the binding asks. Where no
/// candidate filters linearly, the first attachable
/// sampled candidate still serves and the sampler
/// downgrades to nearest, as every other planned
/// texture's sampler does, instead of refusing the
/// whole chain for a filtering nicety. `None` only
/// where no candidate attaches and samples at all.
fn depth_convert_format(
    candidates: &[vk::Format],
    linear: bool,
    features: impl Fn(vk::Format) -> vk::FormatFeatureFlags,
) -> Option<vk::Format> {
    let usable = |format: &vk::Format, linear: bool| {
        let features = features(*format);
        features.contains(
            vk::FormatFeatureFlags::COLOR_ATTACHMENT
                | vk::FormatFeatureFlags::SAMPLED_IMAGE,
        ) && (!linear
            || features.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR))
    };
    candidates
        .iter()
        .find(|format| usable(format, linear))
        .or_else(|| candidates.iter().find(|format| usable(format, false)))
        .copied()
}

impl GxmSceneRenderer {
    /// Plan a depth or stencil plane sample against the
    /// retained surface it names, or `None` when no retained
    /// surface answers it. The converted image carries the
    /// guest texel exactly: a float image for a depth lane -
    /// 32-bit where the device filters it or the binding
    /// points, half float where linear filtering needs it, as
    /// on the wgpu chain, and the exact 32-bit spelling
    /// sampled nearest where neither filters - and RGBA8
    /// for a stencil byte.
    pub(super) fn plan_depth_texture(
        &mut self,
        device: &Device,
        scene: &RenderScene,
        target: &RttTarget,
        texture: &GxmTexture,
        spec: DepthSampleSpec,
        limits: &vk::PhysicalDeviceLimits,
        planned: &mut PlannedScene,
        dedup: &mut TextureDedup,
    ) -> PlanResult<Option<usize>> {
        let Some((source, key, image)) = depth_sample_lookup(
            &self.state.sampled_depth,
            &self.state.pending_depth,
            &self.state.depth,
            texture.data_addr,
            texture.width,
            texture.height,
            spec.plane,
        )
        .map(|(source, key, image)| (source, key, image.image)) else {
            return Ok(None);
        };
        // A surface this chain wrote answers whatever guest
        // memory holds; one only an earlier frame retained
        // needs the unwritten witness, or a recycled
        // allocation the guest wrote would sample stale depth.
        if source == DepthSampleSource::Committed && !texture.guest_bytes_unwritten {
            return Ok(None);
        }
        // The conversion snapshots the retained surface before
        // the pass, so sampling the depth this pass also loads
        // and tests against is exact. Writing colour over the
        // plane being sampled, or naming the pass's other
        // plane, is not: which surface the binding means stops
        // being provable, so the scene refuses whole. A
        // depth-only pass plans through an extent-only target
        // at address zero: it writes no colour surface, so
        // its colour range is zero and a low guest plane
        // cannot overlap it however wide the extent prices.
        let colour_bytes = if target.data_addr == 0 {
            0
        } else {
            target_bytes(target)
        };
        let texture_bytes = (texture.row_bytes as u64).saturating_mul(texture.height as u64);
        let other_plane = match spec.plane {
            DepthPlane::Depth => scene.stencil_addr,
            DepthPlane::Stencil => scene.depth_addr,
        };
        if texture.width > limits.max_image_dimension2_d
            || texture.height > limits.max_image_dimension2_d
            || ranges_overlap(
                texture.data_addr,
                texture_bytes,
                target.data_addr,
                colour_bytes,
            )
            || (other_plane != 0 && texture.data_addr == other_plane)
        {
            note_texture_refusal(format!(
                "depth sample overlap tex {:#x} {}x{} target {:#x} other plane {:#x}",
                texture.data_addr, texture.width, texture.height, target.data_addr, other_plane
            ));
            return Err(IneligibleReason::Texture.into());
        }
        let source_format = vk::Format::from_raw(key.3);
        // The writer only created sampled usage where it
        // carries the surface's count; where it does not,
        // the conversion has no exact spelling.
        if !depth_sampleable(device, source_format, key.4) {
            return refuse_detail(
                IneligibleReason::DepthLoad,
                format!(
                    "depth sample format {source_format:?} samples {} cannot sample per-sample",
                    key.4
                ),
            );
        }
        if spec.needs_stencil() && !has_stencil(source_format) {
            return refuse(IneligibleReason::StencilState);
        }
        let linear = depth_sample_linear(
            texture.min_filter_linear,
            texture.mag_filter_linear,
            texture.mip_filter,
        );
        let candidates: &[vk::Format] = match spec.plane {
            DepthPlane::Stencil => &[vk::Format::R8G8B8A8_UNORM],
            DepthPlane::Depth => &[
                vk::Format::R32G32B32A32_SFLOAT,
                vk::Format::R16G16B16A16_SFLOAT,
            ],
        };
        let format = depth_convert_format(candidates, linear, |format| {
            device.format_features(format)
        })
        .ok_or_else(|| {
            note_texture_refusal(format!(
                "depth convert format none linear {linear} plane {:?}",
                spec.plane
            ));
            IneligibleReason::Texture
        })?;
        let source_samples = key.4;
        let expand = source_samples > 1
            && (texture.width != key.1 || texture.height != key.2);
        let dedup_key = (
            format.as_raw(),
            texture.width,
            texture.height,
            spec,
            image.as_raw(),
            source_samples,
            expand,
        );
        if let Some(&index) = dedup.depth.get(&dedup_key) {
            return Ok(Some(index));
        }
        let convert = self.depth_convert(device, spec, format, source_samples, expand)?;
        match source {
            DepthSampleSource::Sampled => self.state.sampled_depth.touch(&key),
            DepthSampleSource::Pending => self.state.pending_depth.touch(&key),
            DepthSampleSource::Committed => self.state.depth.touch(&key),
        }
        let index = planned.textures.len();
        planned.textures.push(PlannedTexture {
            width: texture.width,
            height: texture.height,
            levels: 1,
            layers: 1,
            cube: false,
            format,
            source_len: 0,
            source_id: None,
            copies: Vec::new(),
            depth_sample: Some(DepthSamplePlan {
                spec,
                source: image,
                source_format,
                convert,
            }),
            colour_sample: None,
            cache_key: None,
            cached: None,
            direct: false,
            linear_proven: false,
            upload_bytes: 0,
            generate_mips: false,
        });
        dedup.depth.entry(dedup_key).or_insert(index);
        Ok(Some(index))
    }

    /// The cached conversion pipeline for `spec` writing
    /// `format`, creating it on a miss. Creation failure frees
    /// exactly what was made.
    pub(super) fn depth_convert(
        &mut self,
        device: &Device,
        spec: DepthSampleSpec,
        format: vk::Format,
        samples: u32,
        expand: bool,
    ) -> PlanResult<usize> {
        if let Some(index) = self.state.depth_converts.iter().position(|convert| {
            convert.spec == spec
                && convert.format == format
                && convert.samples == samples
                && convert.expand == expand
        }) {
            return Ok(index);
        }
        if self.state.depth_converts.len() >= 128 {
            return refuse(IneligibleReason::ResourceLimit);
        }
        let words = wgsl_to_spirv(&depth_convert_wgsl(spec, samples, expand))
            .map_err(|_| refuse_err(IneligibleReason::LinkFailed))?;
        let d = device.handle().clone();
        let mut set_layout = vk::DescriptorSetLayout::null();
        let mut module = vk::ShaderModule::null();
        let mut layout = vk::PipelineLayout::null();
        let mut render_pass = vk::RenderPass::null();
        let built = (|| -> PlanResult<vk::Pipeline> {
            let mut bindings = Vec::with_capacity(2);
            if spec.needs_depth() {
                bindings.push((
                    0,
                    vk::DescriptorType::SAMPLED_IMAGE,
                    vk::ShaderStageFlags::FRAGMENT,
                ));
            }
            if spec.needs_stencil() {
                bindings.push((
                    1,
                    vk::DescriptorType::SAMPLED_IMAGE,
                    vk::ShaderStageFlags::FRAGMENT,
                ));
            }
            set_layout = descriptor_layout(&d, &bindings)?;
            let module_info = vk::ShaderModuleCreateInfo::default().code(&words);
            // SAFETY: module_info and the words it borrows outlive the call.
            module =
                unsafe { d.create_shader_module(&module_info, None) }.map_err(VulkanError::from)?;
            let set_layouts = [set_layout];
            let layout_info = vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts);
            // SAFETY: layout_info and the layouts it borrows outlive the call.
            layout = unsafe { d.create_pipeline_layout(&layout_info, None) }
                .map_err(VulkanError::from)?;
            // One colour attachment, stored, left in
            // attachment layout for the caller's barrier to make
            // it shader-readable. Entry and exit dependencies
            // state the edges the explicit barriers also state:
            // the retained surface's last write against the
            // fragment read, and the conversion write against
            // the sampling pass.
            // The fullscreen triangle writes every texel,
            // so the load discards instead of clearing.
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
                    .dst_stage_mask(vk::PipelineStageFlags::FRAGMENT_SHADER)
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
                self.state.pipelines_created += 1;
                self.state.depth_converts.push(CachedDepthConvert {
                    spec,
                    format,
                    samples,
                    expand,
                    set_layout,
                    module,
                    layout,
                    pipeline,
                    render_pass,
                });
                Ok(self.state.depth_converts.len() - 1)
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

/// One plane of an expanded multisample depth writeback:
/// the conversion that fills a single-sample image at the
/// stored extent and the buffer range its copy lands in.
struct ExpandedPlane {
    depth: bool,
    texel_bytes: u64,
    offset: u64,
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
    framebuffer: vk::Framebuffer,
    source_view: vk::ImageView,
    set: vk::DescriptorSet,
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    render_pass: vk::RenderPass,
    set_layout: vk::DescriptorSetLayout,
}

impl GxmSceneRenderer {
    /// Read a multisampled stored depth-stencil surface
    /// back at its stored sample grid, expanding each
    /// plane per sample through the depth conversion into
    /// a single-sample image the copy can name - a
    /// multisampled image has no buffer copy spelling.
    /// Depth expands as exact f32 window depth and stencil
    /// as its byte, so the guest encoding the
    /// single-sample copy feeds spells every format the
    /// same. `None` where the stored extent is past the
    /// device's frame limit - a legal raster extent
    /// doubles at the grid, within the texel cap - or
    /// where the device cannot sample the retained format
    /// per sample or attach an exact expansion format:
    /// the surface stays retained on the GPU, named once,
    /// never half-written.
    pub(super) fn read_msaa_depth_writeback(
        &mut self,
        device: &Device,
        plan: DepthWritebackPlan,
        source: vk::Image,
        source_format: vk::Format,
    ) -> Result<Option<GxmDepthWriteback>, VulkanError> {
        if check_target_extent(device, plan.width, plan.height).is_err() {
            note_once(format!(
                "depth writeback held back at {:#x}: stored extent {}x{} \
                 past the device frame limit, so no expansion image \
                 can frame it",
                plan.depth_addr, plan.width, plan.height
            ));
            return Ok(None);
        }
        if !depth_sampleable(device, source_format, plan.samples) {
            note_once(format!(
                "depth writeback held back at {:#x}: format {source_format:?} \
                 cannot sample {} samples per sample",
                plan.depth_addr, plan.samples
            ));
            return Ok(None);
        }
        // The exact expansion format each plane attaches:
        // the tight spelling where the device attaches it,
        // the wide one whose first lane carries the same
        // value otherwise.
        let attachable = |candidates: &[(vk::Format, u64)]| {
            candidates.iter().copied().find(|(format, _)| {
                device
                    .format_features(*format)
                    .contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT)
            })
        };
        let depth_out = plan.write_depth.then(|| {
            attachable(&[
                (vk::Format::R32_SFLOAT, 4),
                (vk::Format::R32G32B32A32_SFLOAT, 16),
            ])
        });
        let stencil_out = plan.write_stencil.then(|| {
            attachable(&[(vk::Format::R8_UNORM, 1), (vk::Format::R8G8B8A8_UNORM, 4)])
        });
        if depth_out == Some(None) || stencil_out == Some(None) {
            note_once(format!(
                "depth writeback held back at {:#x}: no exact expansion \
                 format attaches (depth {}, stencil {})",
                plan.depth_addr,
                depth_out.is_some_and(|out| out.is_some()),
                stencil_out.is_some_and(|out| out.is_some())
            ));
            return Ok(None);
        }
        let texels = u64::from(plan.width) * u64::from(plan.height);
        let d = device.handle().clone();
        let mut planes: Vec<ExpandedPlane> = Vec::new();
        let mut pool = vk::DescriptorPool::null();
        let mut buffer = vk::Buffer::null();
        let mut buffer_memory = vk::DeviceMemory::null();
        let mut leaked = false;
        let run = (|| -> Result<Vec<u8>, VulkanError> {
            let mut offset = 0u64;
            for (depth, out, spec, aspect) in [
                (
                    true,
                    depth_out.flatten(),
                    DepthSampleSpec {
                        plane: DepthPlane::Depth,
                        base_format: 0x12,
                        selector: 0,
                    },
                    vk::ImageAspectFlags::DEPTH,
                ),
                (
                    false,
                    stencil_out.flatten(),
                    DepthSampleSpec {
                        plane: DepthPlane::Stencil,
                        base_format: 0x00,
                        selector: 0,
                    },
                    vk::ImageAspectFlags::STENCIL,
                ),
            ] {
                let Some((format, texel_bytes)) = out else {
                    continue;
                };
                let convert = match self.depth_convert(device, spec, format, plan.samples, true)
                {
                    Ok(convert) => convert,
                    Err(PlanError::Vulkan(error)) => return Err(error),
                    Err(PlanError::Ineligible(reason)) => {
                        note_once(format!(
                            "depth writeback held back at {:#x}: expansion \
                             conversion refused {}",
                            plan.depth_addr,
                            reason.as_str()
                        ));
                        return Ok(Vec::new());
                    }
                };
                let convert = &self.state.depth_converts[convert];
                let (pipeline, layout, render_pass, set_layout) = (
                    convert.pipeline,
                    convert.layout,
                    convert.render_pass,
                    convert.set_layout,
                );
                let (image, memory, view) = create_image(
                    device,
                    plan.width,
                    plan.height,
                    format,
                    vk::ImageUsageFlags::COLOR_ATTACHMENT
                        | vk::ImageUsageFlags::TRANSFER_SRC,
                    vk::ImageAspectFlags::COLOR,
                )?;
                // The framebuffer and source view join the
                // plane whole; a failure making either frees
                // the image with the rest below.
                let attachments = [view];
                let framebuffer_info = vk::FramebufferCreateInfo::default()
                    .render_pass(render_pass)
                    .attachments(&attachments)
                    .width(plan.width)
                    .height(plan.height)
                    .layers(1);
                // SAFETY: framebuffer_info outlives the call.
                let framebuffer = match unsafe { d.create_framebuffer(&framebuffer_info, None) }
                {
                    Ok(framebuffer) => framebuffer,
                    Err(error) => {
                        // SAFETY: nothing submitted names these.
                        unsafe {
                            d.destroy_image_view(view, None);
                            d.destroy_image(image, None);
                            d.free_memory(memory, None);
                        }
                        return Err(error.into());
                    }
                };
                let view_info = vk::ImageViewCreateInfo::default()
                    .image(source)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(source_format)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: aspect,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    });
                // SAFETY: view_info outlives the call and
                // names the retained surface.
                let source_view = match unsafe { d.create_image_view(&view_info, None) } {
                    Ok(source_view) => source_view,
                    Err(error) => {
                        // SAFETY: nothing submitted names these.
                        unsafe {
                            d.destroy_framebuffer(framebuffer, None);
                            d.destroy_image_view(view, None);
                            d.destroy_image(image, None);
                            d.free_memory(memory, None);
                        }
                        return Err(error.into());
                    }
                };
                planes.push(ExpandedPlane {
                    depth,
                    texel_bytes,
                    offset,
                    image,
                    memory,
                    view,
                    framebuffer,
                    source_view,
                    set: vk::DescriptorSet::null(),
                    pipeline,
                    layout,
                    render_pass,
                    set_layout,
                });
                offset += (texels * texel_bytes).div_ceil(4) * 4;
            }
            if planes.is_empty() {
                return Ok(Vec::new());
            }
            let total = offset.max(16);
            (buffer, buffer_memory) =
                host_buffer(device, total, vk::BufferUsageFlags::TRANSFER_DST)?;
            let pool_sizes = [vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count(planes.len() as u32)];
            let pool_info = vk::DescriptorPoolCreateInfo::default()
                .pool_sizes(&pool_sizes)
                .max_sets(planes.len() as u32);
            // SAFETY: pool_info outlives the call.
            pool = unsafe { d.create_descriptor_pool(&pool_info, None) }?;
            // Each plane's set is its conversion's: depth
            // binds at 0, stencil at 1, as the conversion
            // shader declares.
            for plane in &mut planes {
                let layouts = [plane.set_layout];
                let set_info = vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(pool)
                    .set_layouts(&layouts);
                // SAFETY: set_info outlives the call; the
                // pool holds a set and descriptor a plane.
                plane.set = unsafe { d.allocate_descriptor_sets(&set_info) }?[0];
                let image_info = [vk::DescriptorImageInfo::default()
                    .image_view(plane.source_view)
                    .image_layout(vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL)];
                let writes = [vk::WriteDescriptorSet::default()
                    .dst_set(plane.set)
                    .dst_binding(if plane.depth { 0 } else { 1 })
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .image_info(&image_info)];
                // SAFETY: writes and the infos they borrow
                // outlive the call.
                unsafe { d.update_descriptor_sets(&writes, &[]) };
            }
            let family = device
                .candidate()
                .graphics_family
                .expect("selection only picks a graphics family");
            let command_pool_info =
                vk::CommandPoolCreateInfo::default().queue_family_index(family);
            // SAFETY: command_pool_info outlives the call.
            let command_pool = unsafe { d.create_command_pool(&command_pool_info, None) }?;
            let result = (|| -> Result<Vec<u8>, VulkanError> {
                let command_info = vk::CommandBufferAllocateInfo::default()
                    .command_pool(command_pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1);
                // SAFETY: command_info outlives the call.
                let command = unsafe { d.allocate_command_buffers(&command_info) }?[0];
                let begin_info = vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
                // SAFETY: the command buffer was just allocated.
                unsafe { d.begin_command_buffer(command, &begin_info) }?;
                let barrier = |src_stage: vk::PipelineStageFlags,
                               dst_stage: vk::PipelineStageFlags,
                               src_access: vk::AccessFlags,
                               dst_access: vk::AccessFlags,
                               old: vk::ImageLayout,
                               new: vk::ImageLayout,
                               image: vk::Image,
                               aspect: vk::ImageAspectFlags| {
                    let barriers = [vk::ImageMemoryBarrier::default()
                        .src_access_mask(src_access)
                        .dst_access_mask(dst_access)
                        .old_layout(old)
                        .new_layout(new)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(image)
                        .subresource_range(vk::ImageSubresourceRange {
                            aspect_mask: aspect,
                            base_mip_level: 0,
                            level_count: 1,
                            base_array_layer: 0,
                            layer_count: 1,
                        })];
                    // SAFETY: recording on the live command buffer.
                    unsafe {
                        d.cmd_pipeline_barrier(
                            command,
                            src_stage,
                            dst_stage,
                            vk::DependencyFlags::empty(),
                            &[],
                            &[],
                            &barriers,
                        );
                    }
                };
                // The retained surface rests in transfer-source
                // layout; the expansion reads it read-only and
                // restores it, as a depth conversion in a
                // scene does.
                barrier(
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::AccessFlags::TRANSFER_READ,
                    vk::AccessFlags::SHADER_READ,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                    source,
                    depth_aspect(source_format),
                );
                for plane in &planes {
                    barrier(
                        vk::PipelineStageFlags::TOP_OF_PIPE,
                        vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                        vk::AccessFlags::empty(),
                        vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                        vk::ImageLayout::UNDEFINED,
                        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                        plane.image,
                        vk::ImageAspectFlags::COLOR,
                    );
                    let pass_begin = vk::RenderPassBeginInfo::default()
                        .render_pass(plane.render_pass)
                        .framebuffer(plane.framebuffer)
                        .render_area(vk::Rect2D {
                            offset: vk::Offset2D { x: 0, y: 0 },
                            extent: vk::Extent2D {
                                width: plan.width,
                                height: plan.height,
                            },
                        });
                    // SAFETY: recording on the live command
                    // buffer; every handle named outlives the
                    // fence wait below.
                    unsafe {
                        d.cmd_begin_render_pass(
                            command,
                            &pass_begin,
                            vk::SubpassContents::INLINE,
                        );
                        d.cmd_bind_pipeline(
                            command,
                            vk::PipelineBindPoint::GRAPHICS,
                            plane.pipeline,
                        );
                        d.cmd_bind_descriptor_sets(
                            command,
                            vk::PipelineBindPoint::GRAPHICS,
                            plane.layout,
                            0,
                            &[plane.set],
                            &[],
                        );
                        d.cmd_set_viewport(
                            command,
                            0,
                            &[vk::Viewport {
                                x: 0.0,
                                y: 0.0,
                                width: plan.width as f32,
                                height: plan.height as f32,
                                min_depth: 0.0,
                                max_depth: 1.0,
                            }],
                        );
                        d.cmd_set_scissor(
                            command,
                            0,
                            &[vk::Rect2D {
                                offset: vk::Offset2D { x: 0, y: 0 },
                                extent: vk::Extent2D {
                                    width: plan.width,
                                    height: plan.height,
                                },
                            }],
                        );
                        d.cmd_draw(command, 3, 1, 0, 0);
                        d.cmd_end_render_pass(command);
                    }
                    barrier(
                        vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                        vk::AccessFlags::TRANSFER_READ,
                        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        plane.image,
                        vk::ImageAspectFlags::COLOR,
                    );
                    let regions = [vk::BufferImageCopy::default()
                        .buffer_offset(plane.offset)
                        .buffer_row_length(plan.width)
                        .buffer_image_height(plan.height)
                        .image_subresource(vk::ImageSubresourceLayers {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            mip_level: 0,
                            base_array_layer: 0,
                            layer_count: 1,
                        })
                        .image_extent(vk::Extent3D {
                            width: plan.width,
                            height: plan.height,
                            depth: 1,
                        })];
                    // SAFETY: recording on the live command buffer.
                    unsafe {
                        d.cmd_copy_image_to_buffer(
                            command,
                            plane.image,
                            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                            buffer,
                            &regions,
                        );
                    }
                }
                barrier(
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::SHADER_READ,
                    vk::AccessFlags::TRANSFER_READ,
                    vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    source,
                    depth_aspect(source_format),
                );
                // SAFETY: recording is complete.
                unsafe { d.end_command_buffer(command) }?;
                let fence_info = vk::FenceCreateInfo::default();
                // SAFETY: fence_info outlives the call.
                let fence = unsafe { d.create_fence(&fence_info, None) }?;
                let commands = [command];
                let submit = vk::SubmitInfo::default().command_buffers(&commands);
                let submitted = {
                    let _queue = device.lock_queue();
                    // SAFETY: submit outlives the call; the
                    // queue lock is held and everything
                    // recorded outlives the fence wait.
                    let sent =
                        unsafe { d.queue_submit(device.graphics_queue(), &[submit], fence) };
                    match sent {
                        Ok(()) => {
                            // SAFETY: the fence was just
                            // submitted on this device.
                            unsafe { d.wait_for_fences(&[fence], true, u64::MAX) }
                        }
                        Err(error) => Err(error),
                    }
                };
                if submitted.is_err() {
                    // The expansion may still be executing:
                    // idle before anything it names is
                    // destroyed, and leak rather than destroy
                    // in flight if even that fails. The
                    // retained surface's layout is then
                    // unknown, so the error propagates and
                    // the chain invalidates it whole.
                    // SAFETY: device_wait_idle is valid here.
                    if unsafe { d.device_wait_idle() }.is_err() {
                        leaked = true;
                        return Err(VulkanError::from(submitted.expect_err("checked above")));
                    }
                }
                // SAFETY: the fence is waited, never
                // submitted, or the device is idle.
                unsafe { d.destroy_fence(fence, None) };
                submitted?;
                // SAFETY: host-visible coherent memory, and
                // the fence proves the copies finished.
                let bytes = unsafe {
                    let mapped =
                        d.map_memory(buffer_memory, 0, total, vk::MemoryMapFlags::empty())?;
                    let bytes =
                        std::slice::from_raw_parts(mapped.cast::<u8>(), total as usize).to_vec();
                    d.unmap_memory(buffer_memory);
                    bytes
                };
                Ok(bytes)
            })();
            if !leaked {
                // SAFETY: the pool's command buffer is
                // finished or was never submitted.
                unsafe { d.destroy_command_pool(command_pool, None) };
            }
            result
        })();
        if !leaked {
            // SAFETY: every handle here is finished or was
            // never submitted; the retained surface is not
            // among them.
            unsafe {
                for plane in &planes {
                    d.destroy_framebuffer(plane.framebuffer, None);
                    d.destroy_image_view(plane.source_view, None);
                    d.destroy_image_view(plane.view, None);
                    d.destroy_image(plane.image, None);
                    d.free_memory(plane.memory, None);
                }
                if pool != vk::DescriptorPool::null() {
                    d.destroy_descriptor_pool(pool, None);
                }
                if buffer != vk::Buffer::null() {
                    d.destroy_buffer(buffer, None);
                    d.free_memory(buffer_memory, None);
                }
            }
        }
        let copied = run?;
        if copied.is_empty() {
            return Ok(None);
        }
        // Each plane's first lane whole: f32 depth words,
        // stencil bytes, at the stored extent.
        let lane = |depth: bool, width: usize| -> Vec<u8> {
            let Some(plane) = planes.iter().find(|plane| plane.depth == depth) else {
                return Vec::new();
            };
            let stride = plane.texel_bytes as usize;
            let start = plane.offset as usize;
            copied[start..start + texels as usize * stride]
                .chunks_exact(stride)
                .flat_map(|texel| texel[..width].iter().copied())
                .collect()
        };
        let copied_depth = lane(true, 4);
        let copied_stencil = lane(false, 1);
        let depth = if plan.write_depth {
            match encode_guest_depth(
                plan.guest_format,
                vk::Format::D32_SFLOAT,
                &copied_depth,
                &copied_stencil,
                texels as usize,
            ) {
                Some(depth) => depth,
                None => return Ok(None),
            }
        } else {
            Vec::new()
        };
        let stencil = if plan.write_stencil && plan.guest_format != 0x0126_6000 {
            copied_stencil
        } else {
            Vec::new()
        };
        Ok(Some(GxmDepthWriteback {
            depth_addr: plan.depth_addr,
            stencil_addr: plan.stencil_addr,
            width: plan.width,
            height: plan.height,
            stride_samples: plan.stride_samples,
            depth_sample_bytes: if plan.guest_format == 0x0244_4000 { 2 } else { 4 },
            depth,
            stencil,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::{depth_convert_format, depth_sample_linear};
    use ash::vk;

    #[test]
    fn mip_filtering_alone_never_asks_for_linear() {
        // (min, mag, mip, linear): only min/mag decide.
        let table = [
            (false, false, 0, false),
            (false, false, 1, false),
            (true, false, 0, true),
            (false, true, 0, true),
            (true, true, 1, true),
        ];
        for (min, mag, mip, linear) in table {
            assert_eq!(
                depth_sample_linear(min, mag, mip),
                linear,
                "min {min} mag {mag} mip {mip}"
            );
        }
    }

    #[test]
    fn convert_format_falls_back_instead_of_refusing() {
        use vk::FormatFeatureFlags as F;
        let attach_sample = F::COLOR_ATTACHMENT | F::SAMPLED_IMAGE;
        let filtering = attach_sample | F::SAMPLED_IMAGE_FILTER_LINEAR;
        let depth = [
            vk::Format::R32G32B32A32_SFLOAT,
            vk::Format::R16G16B16A16_SFLOAT,
        ];
        // (linear, 32-bit features, 16-bit features, chosen)
        let table = [
            // Linear and both filter: the exact spelling.
            (true, filtering, filtering, Some(depth[0])),
            // Linear and only half float filters: half float.
            (true, attach_sample, filtering, Some(depth[1])),
            // Linear and neither filters: the exact spelling
            // sampled nearest, not a chain refusal.
            (true, attach_sample, attach_sample, Some(depth[0])),
            // Linear, 32-bit cannot attach, 16-bit cannot
            // filter: the first attachable sampled format.
            (true, F::SAMPLED_IMAGE, attach_sample, Some(depth[1])),
            // Nearest never pays for filtering support.
            (false, attach_sample, filtering, Some(depth[0])),
            // Nothing attaches and samples: no format.
            (true, F::SAMPLED_IMAGE, F::COLOR_ATTACHMENT, None),
            (false, F::empty(), F::empty(), None),
        ];
        for (linear, wide, half, chosen) in table {
            let features = |format| {
                if format == depth[0] {
                    wide
                } else {
                    half
                }
            };
            assert_eq!(
                depth_convert_format(&depth, linear, features),
                chosen,
                "linear {linear} wide {wide:?} half {half:?}"
            );
        }
        // The stencil spelling falls back the same way.
        assert_eq!(
            depth_convert_format(&[vk::Format::R8G8B8A8_UNORM], true, |_| attach_sample),
            Some(vk::Format::R8G8B8A8_UNORM)
        );
    }
}
