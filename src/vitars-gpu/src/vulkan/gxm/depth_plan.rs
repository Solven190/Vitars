//! Planning depth and stencil plane samples and their
//! conversion from the retained surface.

use super::*;

use ash::vk::Handle as _;

/// One depth plane conversion's dedup identity: its
/// format and extent, the sample spec, and the source
/// image, its sample count and the expansion.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct DepthDedupKey {
    pub(super) format: i32,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) spec: DepthSampleSpec,
    pub(super) image: u64,
    pub(super) source_samples: u32,
    pub(super) expand: bool,
}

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

/// The scene's depth attachment format and whether
/// anything in it can touch a stencil plane: a named
/// stencil surface, a draw whose stencil state is not
/// the guest default (a draw without a program refuses
/// whole later, and keeps the stencil spelling it
/// refused under), a depth hand-off whose retained
/// surface a later load or sample may name either
/// plane of, or a surface retained for a later sample.
/// The hand-off's presence is `depth_intent`'s own
/// judgement, which the format choice feeds only
/// through the retained key. Where no stencil stands,
/// the attachment is float depth alone (see
/// `choose_gxm_depth_format`): the stencil plane of
/// the eight-byte texel was cleared, loaded and stored
/// for no reader, every pass. The format must attach
/// at the scene's sample count as well as at all: a
/// multisampled pass whose preferred format stops at
/// one sample takes the next format that carries the
/// count, and a device with none answers `None` so
/// the caller refuses the multisampling by name
/// rather than rasterising single-sample under a
/// multisampled target.
pub(super) fn scene_depth_format(
    device: &Device,
    scene: &RenderScene,
    target: &RttTarget,
    retain_depth_sample: bool,
    samples: u32,
) -> Option<(vk::Format, bool)> {
    let stencil_needed = scene.stencil_addr != 0
        || retain_depth_sample
        || (crate::gpu_state::zls_on()
            && scene.depth_addr != 0
            && !scene.draws.is_empty()
            && scene.zls_control & 0x6 != 0)
        || scene
            .draws
            .iter()
            .filter(|draw| draw_rasterises_in(draw, target.width, target.height))
            .any(|draw| {
                draw.gxp
                    .as_ref()
                    .is_none_or(|gxp| !stencil_is_default(&gxp.stencil, gxp.two_sided))
            });
    let depth_candidates = [
        vk::Format::D32_SFLOAT_S8_UINT,
        vk::Format::D24_UNORM_S8_UINT,
        vk::Format::D32_SFLOAT,
        vk::Format::D16_UNORM,
    ];
    let depth_format = choose_gxm_depth_format(
        &depth_candidates.map(|format| {
            let features = if samples == 1
                || device
                    .image_sample_counts(format, vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)
                    .is_some_and(|counts| counts.contains(sample_flags(samples)))
            {
                device.format_features(format)
            } else {
                vk::FormatFeatureFlags::empty()
            };
            (format, features)
        }),
        stencil_needed,
    )?;
    Some((depth_format, stencil_needed))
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
        let source_format = vk::Format::from_raw(key.format);
        // The writer only created sampled usage where it
        // carries the surface's count; where it does not,
        // the conversion has no exact spelling.
        if !depth_sampleable(device, source_format, key.samples) {
            return refuse_detail(
                IneligibleReason::DepthLoad,
                format!(
                    "depth sample format {source_format:?} samples {} cannot sample per-sample",
                    key.samples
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
        let source_samples = key.samples;
        let expand = source_samples > 1
            && (texture.width != key.width || texture.height != key.height);
        let dedup_key = DepthDedupKey {
            format: format.as_raw(),
            width: texture.width,
            height: texture.height,
            spec,
            image: image.as_raw(),
            source_samples,
            expand,
        };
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
