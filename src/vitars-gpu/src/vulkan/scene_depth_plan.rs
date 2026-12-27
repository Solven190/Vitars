//! Planning depth and stencil plane samples, their conversion pipeline and its shader spelling. Recorded split of `scene.rs` (the restructure's depth sub-plan slice, `docs/vulkan-restructure.md`, gate 3).

use super::Device;
use super::VulkanError;
use super::refusal::IneligibleReason;
use super::refusal::note_texture_refusal;
use super::scene_aux::AuxPass;
use super::scene_gates::PlanResult;
use super::scene_gates::refuse;
use super::scene_gates::refuse_detail;
use super::scene_plan_depth::depth_sampleable;
use super::scene_plan_scene::PlannedScene;
use super::scene_plan_shape::sample_scale_for_count;
use super::scene_plan_shape::target_bytes;
use super::scene_plan_surface::DepthPlane;
use super::scene_plan_surface::DepthSampleSpec;
use super::scene_plan_texture::DepthDedupKey;
use super::scene_plan_texture::DepthSamplePlan;
use super::scene_plan_texture::PlannedTexture;
use super::scene_plan_texture::TextureDedup;
use super::scene_sample_plan::CachedDepthConvert;
use super::scene_sample_plan::DepthSampleSource;
use super::scene_texture_host::TexturePlanHost;
use super::surface_cache::ranges_overlap;
use super::translate::has_stencil;
use ash::vk;
use ash::vk::Handle as _;
use vitars_platform::gpu::GxmTexture;
use vitars_platform::gpu::RenderScene;
use vitars_platform::gpu::RttTarget;

/// Whether a depth or stencil plane sample filters
/// linearly within its one converted level. Mip
/// filtering alone does not count: the conversion
/// carries a single level and the sampler's max lod
/// is zero, so no mip blend ever happens, and a
/// mip-only ask must not force the half-float
/// spelling or a refusal.
fn depth_sample_linear(min_filter_linear: bool, mag_filter_linear: bool, mip_filter: u32) -> bool {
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
            vk::FormatFeatureFlags::COLOR_ATTACHMENT | vk::FormatFeatureFlags::SAMPLED_IMAGE,
        ) && (!linear || features.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR))
    };
    candidates
        .iter()
        .find(|format| usable(format, linear))
        .or_else(|| candidates.iter().find(|format| usable(format, false)))
        .copied()
}

/// Plan a depth or stencil plane sample against the
/// retained surface it names, or `None` when no retained
/// surface answers it. The converted image carries the
/// guest texel exactly: a float image for a depth lane -
/// 32-bit where the device filters it or the binding
/// points, half float where linear filtering needs it, as
/// on the wgpu chain, and the exact 32-bit spelling
/// sampled nearest where neither filters - and RGBA8
/// for a stencil byte.
pub(crate) fn plan_depth_texture(
    host: &mut impl TexturePlanHost,
    device: &Device,
    scene: &RenderScene,
    target: &RttTarget,
    texture: &GxmTexture,
    spec: DepthSampleSpec,
    limits: &vk::PhysicalDeviceLimits,
    planned: &mut PlannedScene,
    dedup: &mut TextureDedup,
) -> PlanResult<Option<usize>> {
    let Some((source, key, image)) = host.depth_sample_lookup(texture, spec.plane) else {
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
    let format = depth_convert_format(candidates, linear, |format| device.format_features(format))
        .ok_or_else(|| {
            note_texture_refusal(format!(
                "depth convert format none linear {linear} plane {:?}",
                spec.plane
            ));
            IneligibleReason::Texture
        })?;
    let source_samples = key.samples;
    let expand = source_samples > 1 && (texture.width != key.width || texture.height != key.height);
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
    let convert = depth_convert(host, device, spec, format, source_samples, expand)?;
    host.touch_depth(source, &key);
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
/// `format`, creating it on a miss through the shared
/// auxiliary objects. An expand at one sample spells
/// the plain load, so it is the plain pipeline.
pub(crate) fn depth_convert(
    host: &mut impl TexturePlanHost,
    device: &Device,
    spec: DepthSampleSpec,
    format: vk::Format,
    samples: u32,
    expand: bool,
) -> PlanResult<usize> {
    let expand = expand && samples > 1;
    if let Some(index) = host.depth_converts().iter().position(|convert| {
        convert.spec == spec
            && convert.format == format
            && convert.samples == samples
            && convert.expand == expand
    }) {
        return Ok(index);
    }
    if host.depth_converts().len() >= 128 {
        return refuse(IneligibleReason::ResourceLimit);
    }
    let d = device.handle().clone();
    let (set_layout, module, layout, render_pass) = {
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
        let mut aux = host.aux().borrow_mut();
        let set_layout = aux.set_layout(&d, &bindings)?;
        let module = aux.module(&d, &depth_convert_wgsl(spec, samples, expand))?;
        let layout = aux.pipeline_layout(&d, set_layout, vk::ShaderStageFlags::FRAGMENT, 0)?;
        let render_pass = aux.render_pass(&d, format, AuxPass::Depth)?;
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
            unsafe { d.create_graphics_pipelines(host.driver_cache(), &[pipeline_info], None) }
                .map_err(|(_, e)| VulkanError::from(e))?;
        Ok(pipelines[0])
    })();
    let pipeline = built?;
    host.note_pipeline_created();
    host.depth_converts().push(CachedDepthConvert {
        spec,
        format,
        samples,
        expand,
        set_layout,
        layout,
        pipeline,
        render_pass,
    });
    Ok(host.depth_converts().len() - 1)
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
                if format == depth[0] { wide } else { half }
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

/// The channel routing a conversion writes, as a WGSL
/// expression over `d` (the depth lane) and `s` (the stencil
/// lane, normalised). The single-lane table is SWIZZLE1 as
/// the CPU decode spells it; X8U24 routes its two lanes SD
/// or DS over a depth quantised to the 24 bits the guest
/// texel holds, and U16 its one lane over the 16 bits.
pub(crate) fn depth_convert_routing(spec: DepthSampleSpec) -> String {
    let swizzle1 = |lane: &str| match spec.selector {
        0 => format!("vec4<f32>({lane}, 0.0, 0.0, 1.0)"),
        1 => format!("vec4<f32>({lane}, 0.0, 0.0, 0.0)"),
        2 => format!("vec4<f32>({lane}, 1.0, 1.0, 1.0)"),
        3 => format!("vec4<f32>({lane}, {lane}, {lane}, {lane})"),
        4 => format!("vec4<f32>({lane}, {lane}, {lane}, 0.0)"),
        5 => format!("vec4<f32>({lane}, {lane}, {lane}, 1.0)"),
        6 => format!("vec4<f32>(0.0, 0.0, 0.0, {lane})"),
        _ => format!("vec4<f32>(1.0, 1.0, 1.0, {lane})"),
    };
    match (spec.plane, spec.base_format) {
        (DepthPlane::Stencil, _) => swizzle1("s"),
        // F32M's sign bit is a flag over the magnitude; a stored
        // depth is never negative, so the lane is the value.
        (DepthPlane::Depth, 0x12 | 0x13) => swizzle1("d"),
        (DepthPlane::Depth, 0x09) => swizzle1("d16"),
        (DepthPlane::Depth, _) if spec.selector == 1 => "vec4<f32>(d24, s, 0.0, 1.0)".to_string(),
        (DepthPlane::Depth, _) => "vec4<f32>(s, d24, 0.0, 1.0)".to_string(),
    }
}

/// The conversion shader for one spec: a fullscreen triangle
/// loading each texel of the retained surface's depth and
/// stencil aspects and writing the guest texel the binding
/// declares. The stored depth is already the guest's window
/// depth - the clip fixup writes the viewport mapping, not a
/// range remap - so no re-encoding stands between the
/// attachment and the sample.
pub(crate) fn depth_convert_wgsl(spec: DepthSampleSpec, samples: u32, expand: bool) -> String {
    // A multisampled source loads per sample: the stored
    // grid's own sample where the descriptor names it,
    // sample zero at the raster extent otherwise.
    let (scale_x, scale_y) = sample_scale_for_count(samples);
    let mut wgsl = String::new();
    if spec.needs_depth() {
        wgsl.push_str(if samples > 1 {
            "@group(0) @binding(0) var depth_tex: texture_depth_multisampled_2d;
"
        } else {
            "@group(0) @binding(0) var depth_tex: texture_depth_2d;
"
        });
    }
    if spec.needs_stencil() {
        wgsl.push_str(if samples > 1 {
            "@group(0) @binding(1) var stencil_tex: texture_multisampled_2d<u32>;
"
        } else {
            "@group(0) @binding(1) var stencil_tex: texture_2d<u32>;
"
        });
    }
    wgsl.push_str(
        "@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
             let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
             return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
         }
         @fragment fn fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
",
    );
    if expand && samples > 1 {
        wgsl.push_str(&format!(
            "    let grid = vec2<u32>(pos.xy);
             let at = vec2<i32>(grid / vec2<u32>({scale_x}u, {scale_y}u));
             let sample = (grid.y % {scale_y}u) * {scale_x}u + (grid.x % {scale_x}u);
"
        ));
    } else {
        wgsl.push_str(
            "    let at = vec2<i32>(pos.xy);
             let sample = 0u;
",
        );
    }
    if spec.needs_depth() {
        wgsl.push_str(
            "    let d = textureLoad(depth_tex, at, sample);
",
        );
        if spec.base_format == 0x15 {
            wgsl.push_str(
                "    let d24 = round(clamp(d, 0.0, 1.0) * 16777215.0) / 16777215.0;
",
            );
        }
        if spec.base_format == 0x09 {
            wgsl.push_str(
                "    let d16 = round(clamp(d, 0.0, 1.0) * 65535.0) / 65535.0;
",
            );
        }
    }
    if spec.needs_stencil() {
        wgsl.push_str(
            "    let s = f32(textureLoad(stencil_tex, at, sample).r) / 255.0;
",
        );
    }
    wgsl.push_str(&format!(
        "    return {};
}}
",
        depth_convert_routing(spec)
    ));
    wgsl
}
