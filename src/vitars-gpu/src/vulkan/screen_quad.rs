//! The present quad: its vertices, filter shaders and
//! push spelling's pipeline, layout and sampler,
//! split from `screen` by responsibility. The quad is
//! one triangle pair at one depth, so its pipeline
//! tests and writes no depth and the pass it draws
//! through carries no depth attachment.

use std::sync::OnceLock;

use ash::vk;

use super::VulkanError;
use super::device::Device;
use super::device_resources::check_target_extent;
use super::screen_scene::DrawResources;
use super::shader::{create_shader_module, wgsl_to_spirv};
use crate::present_scale::{
    present_fsr_wgsl, present_fxaa_wgsl, present_tap_wgsl, present_variant,
};

/// The textured scene's shaders, in the same WGSL form: clip position and
/// texture coordinate arrive per vertex, and the fragment stage samples
/// the bound texture, the pieces a GXM textured draw needs beyond the
/// solid one. Sampling follows the present filter Settings named,
/// as the wgpu present scaler spells it: sharp bilinear (the
/// default) keeps a source texel's exact colour inside it and
/// blends across the seam between two texels over exactly one
/// output pixel, so the panel picture scaled to the screen stays
/// crisp without nearest dropping or doubling columns; bilinear is
/// the plain linear resample, and nearest takes the nearest texel
/// whole. Each filter draws through its own shader variant - the
/// simple filters share one with no FXAA or FSR body in it, so the
/// default present compiles and runs none of that code instead of
/// carrying both bodies behind a runtime branch. The source extent
/// and the filter mode arrive as a push constant (WGSL
/// `immediate`), and the texels-per-output-pixel footprint comes
/// from the uv derivatives: each source axis takes the length of
/// its texel coordinate's screen gradient, so a quarter turn or
/// mirror of the present quad - which exchanges or negates the
/// derivative components - leaves the footprint, and the picture,
/// unchanged. That footprint is constant over the quad,
/// so the record pushes its inverse beside the source
/// extent's: the default present then spells the seam
/// with multiplies, and derivatives, lengths and
/// divisions a panel pixel remain only the fallback for
/// a scene whose triangles share no one footprint.
macro_rules! textured_head_wgsl {
    () => {
        "
@group(0) @binding(0) var tex: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
struct PresentPush { params: vec4<f32>, scale: vec4<f32> }
var<immediate> push: PresentPush;

struct VertexOut {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_main(@location(0) position: vec3<f32>, @location(1) uv: vec2<f32>) -> VertexOut {
    var out: VertexOut;
    out.position = vec4<f32>(position, 1.0);
    out.uv = uv;
    return out;
}
"
    };
}

/// The fragment opening every variant shares: the source
/// extent the push constant carries and this output pixel's
/// centre in source texel units.
macro_rules! textured_fragment_wgsl {
    () => {
        "
@fragment
fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    let src = max(push.params.xy, vec2<f32>(1.0));
    let texel = uv * src;
"
    };
}

/// The simple filters: mode 1 is plain bilinear at the quad's
/// own uv, mode 2 snaps to the centre of the texel this pixel
/// falls in (the linear sampler then returns that texel
/// whole), and mode 0 is the sharp-bilinear seam sample.
pub(crate) const TEXTURED_SIMPLE_WGSL: &str = concat!(
    textured_head_wgsl!(),
    textured_fragment_wgsl!(),
    "
    // The nearest source-texel seam; within half an output pixel of
    // it the sample slides across the seam linearly (one output
    // pixel of blend), elsewhere it sits on a texel centre. The
    // pushed scale is the inverse of the footprint capped at one
    // texel per output pixel: past the cap (a downscale) the seam
    // pull would only drag samples onto texel boundaries, and the
    // cap makes the arithmetic plain bilinear.
    var sample_uv = uv;
    if (push.params.z > 1.5) {
        sample_uv = (floor(texel) + vec2<f32>(0.5)) * push.scale.zw;
    } else if (push.params.z > 0.5) {
        sample_uv = uv;
    } else if (push.scale.x > 0.0) {
        let seam = floor(texel + vec2<f32>(0.5));
        let offset = clamp((texel - seam) * push.scale.xy, vec2<f32>(-0.5), vec2<f32>(0.5));
        sample_uv = (seam + offset) * push.scale.zw;
    } else {
        let seam = floor(texel + vec2<f32>(0.5));
        // No one footprint spells this scene: the uv
        // derivatives name it a pixel, as before. The
        // floor keeps a constant uv (zero footprint) off
        // a division by zero; it then snaps to the
        // nearest texel centre.
        let dx = dpdx(texel);
        let dy = dpdy(texel);
        let footprint = vec2<f32>(
            length(vec2<f32>(dx.x, dy.x)),
            length(vec2<f32>(dx.y, dy.y)),
        );
        let scale = clamp(footprint, vec2<f32>(1e-6), vec2<f32>(1.0));
        let offset = clamp((texel - seam) / scale, vec2<f32>(-0.5), vec2<f32>(0.5));
        sample_uv = (seam + offset) * push.scale.zw;
    }
    let c = textureSampleLevel(tex, samp, sample_uv, 0.0);
    return vec4<f32>(clamp(c.rgb, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
"
);

/// FXAA over the source texels at this pixel's centre, so a
/// turned or mirrored quad filters the same picture.
pub(crate) const TEXTURED_FXAA_WGSL: &str = concat!(
    textured_head_wgsl!(),
    present_tap_wgsl!(),
    present_fxaa_wgsl!(),
    textured_fragment_wgsl!(),
    "
    let c = present_fxaa(texel, src, push.scale.zw);
    return vec4<f32>(clamp(c.rgb, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
"
);

/// FSR reconstruction over the source texels at this pixel's
/// centre, so a turned or mirrored quad filters the same
/// picture.
pub(crate) const TEXTURED_FSR_WGSL: &str = concat!(
    textured_head_wgsl!(),
    present_tap_wgsl!(),
    present_fsr_wgsl!(),
    textured_fragment_wgsl!(),
    "
    let c = present_fsr(texel, src, push.scale.zw);
    return vec4<f32>(clamp(c.rgb, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
"
);

/// The textured shader for `filter`'s variant.
pub(crate) fn textured_wgsl(filter: vitars_platform::knobs::PresentFilter) -> &'static str {
    [
        TEXTURED_SIMPLE_WGSL,
        TEXTURED_FXAA_WGSL,
        TEXTURED_FSR_WGSL,
    ][present_variant(filter)]
}

/// One vertex of a textured scene: clip-space position (z is the depth
/// the depth test compares, 0 near to 1 far) and the texture coordinate
/// the fragment stage samples at.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SceneVertex {
    pub position: [f32; 3],
    pub uv: [f32; 2],
}

/// Bytes per packed vertex: three position floats then two uv floats,
/// the layout the pipeline's vertex attributes describe.
pub(crate) const VERTEX_STRIDE: u32 = 20;

pub(crate) fn pack_vertices(vertices: &[SceneVertex]) -> Vec<u8> {
    let mut packed = Vec::with_capacity(vertices.len() * VERTEX_STRIDE as usize);
    for vertex in vertices {
        for value in vertex.position.iter().chain(&vertex.uv) {
            packed.extend_from_slice(&value.to_ne_bytes());
        }
    }
    packed
}

/// Refuse a scene that cannot draw what it claims before any Vulkan
/// object exists: whole triangles only, finite coordinates, and exactly
/// the texture bytes its extent names.
pub(crate) fn validate_scene(
    vertices: &[SceneVertex],
    texture_width: u32,
    texture_height: u32,
    texture_rgba: &[u8],
) -> Result<(), VulkanError> {
    if vertices.is_empty() || !vertices.len().is_multiple_of(3) {
        return Err(VulkanError::InvalidDraw(
            "vertices do not form whole triangles",
        ));
    }
    if u32::try_from(vertices.len()).is_err() {
        return Err(VulkanError::InvalidDraw("too many vertices"));
    }
    if vertices
        .iter()
        .any(|v| v.position.iter().chain(&v.uv).any(|c| !c.is_finite()))
    {
        return Err(VulkanError::InvalidDraw("vertex coordinate is not finite"));
    }
    let expected = u64::from(texture_width)
        .checked_mul(u64::from(texture_height))
        .and_then(|texels| texels.checked_mul(4));
    if texture_width == 0 || texture_height == 0 || expected != Some(texture_rgba.len() as u64) {
        return Err(VulkanError::InvalidDraw(
            "texture bytes do not match its extent",
        ));
    }
    Ok(())
}

/// Refuse a scene the device cannot draw before any Vulkan object or
/// swapchain acquire: the scene's own shape, then the texture extent
/// against the device limit.
pub(crate) fn check_scene(
    device: &Device,
    vertices: &[SceneVertex],
    texture_width: u32,
    texture_height: u32,
    texture_rgba: &[u8],
) -> Result<(), VulkanError> {
    validate_scene(vertices, texture_width, texture_height, texture_rgba)?;
    let limits = device.limits();
    if texture_width > limits.max_image_dimension2_d
        || texture_height > limits.max_image_dimension2_d
    {
        return Err(VulkanError::InvalidDraw(
            "texture extent exceeds the device limit",
        ));
    }
    Ok(())
}

/// The textured scene's SPIR-V per filter variant, translated
/// once: the WGSL is a constant, so re-running naga on every
/// presented CPU frame was pure waste. A translation failure
/// is cached too and reported each time.
pub(crate) fn textured_spirv(
    filter: vitars_platform::knobs::PresentFilter,
) -> Result<&'static [u32], VulkanError> {
    static WORDS: [OnceLock<Result<Vec<u32>, String>>; 3] =
        [OnceLock::new(), OnceLock::new(), OnceLock::new()];
    match WORDS[present_variant(filter)]
        .get_or_init(|| wgsl_to_spirv(textured_wgsl(filter)).map_err(|e| e.to_string()))
    {
        Ok(words) => Ok(words),
        Err(message) => Err(VulkanError::Shader(message.clone())),
    }
}

/// The textured scene's static pipeline resources, cached across
/// presents: descriptor layout, sampler, shader module, pipeline
/// layout and pipeline depend only on the target extent, render
/// pass and present-filter variant, so a CPU frame presented
/// every vsync must not recreate (and
/// recompile) them. The owner destroys the cache only once no
/// submission through it can still run: after the frame fence, a
/// device idle, or a resize that idled first.
pub(crate) struct ScenePipeline {
    pub(crate) device: ash::Device,
    pub(crate) extent: vk::Extent2D,
    pub(crate) render_pass: vk::RenderPass,
    pub(crate) variant: usize,
    pub(crate) descriptor_layout: vk::DescriptorSetLayout,
    pub(crate) sampler: vk::Sampler,
    pub(crate) shader_module: vk::ShaderModule,
    pub(crate) pipeline_layout: vk::PipelineLayout,
    pub(crate) pipeline: vk::Pipeline,
}

impl ScenePipeline {
    /// Whether this cache was built for exactly this target and
    /// filter: a new extent bakes a new viewport, a recreated
    /// swapchain's render pass is a different object even at the
    /// same size, and a filter from another variant draws
    /// through another shader. Filters inside the simple
    /// variant share the pipeline; only the pushed mode changes.
    pub(crate) fn matches(
        &self,
        extent: vk::Extent2D,
        render_pass: vk::RenderPass,
        filter: vitars_platform::knobs::PresentFilter,
    ) -> bool {
        pipeline_matches(self.extent, self.render_pass, extent, render_pass)
            && self.variant == present_variant(filter)
    }
}

/// Whether a pipeline built for one target serves another: extent and
/// render pass must both be the very same.
pub(crate) fn pipeline_matches(
    cached_extent: vk::Extent2D,
    cached_pass: vk::RenderPass,
    extent: vk::Extent2D,
    render_pass: vk::RenderPass,
) -> bool {
    cached_extent == extent && cached_pass == render_pass
}

impl Drop for ScenePipeline {
    fn drop(&mut self) {
        // SAFETY: every handle was created on this device by
        // `create_scene_pipeline`, and the owner guarantees nothing
        // submitted through it is still running.
        unsafe {
            let d = &self.device;
            d.destroy_pipeline(self.pipeline, None);
            d.destroy_shader_module(self.shader_module, None);
            d.destroy_pipeline_layout(self.pipeline_layout, None);
            d.destroy_sampler(self.sampler, None);
            d.destroy_descriptor_set_layout(self.descriptor_layout, None);
        }
    }
}

/// The scene's descriptor layout: binding 0 is the texture, binding 1
/// its sampler, as in the WGSL.
pub(crate) fn create_descriptor_layout(d: &ash::Device) -> Result<vk::DescriptorSetLayout, VulkanError> {
    let bindings = [
        vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        vk::DescriptorSetLayoutBinding::default()
            .binding(1)
            .descriptor_type(vk::DescriptorType::SAMPLER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT),
    ];
    let layout_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
    // SAFETY: layout_info and its bindings outlive the call.
    Ok(unsafe { d.create_descriptor_set_layout(&layout_info, None) }?)
}

/// The present quad's sampler: linear both ways, clamped, matching the
/// wgpu present scaler. Every present filter rides it: sharp
/// bilinear sits on texel centres inside a texel and crosses a seam
/// over one output pixel, which the linear sampler blends; nearest
/// snaps to a texel centre, which it returns whole; bilinear samples
/// the quad's uv as it stands.
pub(crate) fn create_sampler(d: &ash::Device) -> Result<vk::Sampler, VulkanError> {
    let sampler_info = vk::SamplerCreateInfo::default()
        .mag_filter(vk::Filter::LINEAR)
        .min_filter(vk::Filter::LINEAR)
        .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
        .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        .border_color(vk::BorderColor::FLOAT_TRANSPARENT_BLACK);
    // SAFETY: sampler_info outlives the call.
    Ok(unsafe { d.create_sampler(&sampler_info, None) }?)
}

/// Build the cached present pipeline for a target at `extent`
/// drawn through `render_pass`: one quad at one depth, so the
/// pipeline tests and writes no depth and the pass it draws
/// through carries no depth attachment. Partial creation frees
/// exactly what was made, the same contract `DrawResources`
/// gives a scene.
pub(crate) fn create_scene_pipeline(
    device: &Device,
    extent: vk::Extent2D,
    render_pass: vk::RenderPass,
    filter: vitars_platform::knobs::PresentFilter,
) -> Result<ScenePipeline, VulkanError> {
    check_target_extent(device, extent.width, extent.height)?;
    let d = device.handle();
    let mut res = DrawResources::new(d);
    res.descriptor_layout = create_descriptor_layout(d)?;
    res.sampler = create_sampler(d)?;
    create_textured_pipeline(
        d,
        extent,
        render_pass,
        res.descriptor_layout,
        false,
        filter,
        &mut res,
    )?;
    // The cache takes the handles; the scratch owner must not destroy
    // them on its way out.
    Ok(ScenePipeline {
        device: d.clone(),
        extent,
        render_pass,
        variant: present_variant(filter),
        descriptor_layout: std::mem::replace(
            &mut res.descriptor_layout,
            vk::DescriptorSetLayout::null(),
        ),
        sampler: std::mem::replace(&mut res.sampler, vk::Sampler::null()),
        shader_module: std::mem::replace(&mut res.shader_module, vk::ShaderModule::null()),
        pipeline_layout: std::mem::replace(&mut res.pipeline_layout, vk::PipelineLayout::null()),
        pipeline: std::mem::replace(&mut res.pipeline, vk::Pipeline::null()),
    })
}

/// Create the textured pipeline into `res` against `descriptor_layout`:
/// shader module from the cached SPIR-V, pipeline layout, then the
/// pipeline with the vertex layout `pack_vertices` writes. `depth`
/// is the offscreen scene's depth test and write; the present
/// quad passes false, as its pass has no depth attachment.
pub(crate) fn create_textured_pipeline(
    d: &ash::Device,
    extent: vk::Extent2D,
    render_pass: vk::RenderPass,
    descriptor_layout: vk::DescriptorSetLayout,
    depth: bool,
    filter: vitars_platform::knobs::PresentFilter,
    res: &mut DrawResources,
) -> Result<(), VulkanError> {
    let words = textured_spirv(filter)?;
    res.shader_module = create_shader_module(d, words)?;
    let set_layouts = [descriptor_layout];
    // The fragment stage's source extent, present filter
    // mode and seam scale, thirty-two bytes every device
    // carries (the push-constant floor is 128).
    let push_ranges = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::FRAGMENT)
        .offset(0)
        .size(32)];
    let pipeline_layout_info = vk::PipelineLayoutCreateInfo::default()
        .set_layouts(&set_layouts)
        .push_constant_ranges(&push_ranges);
    // SAFETY: pipeline_layout_info outlives the call.
    res.pipeline_layout = unsafe { d.create_pipeline_layout(&pipeline_layout_info, None) }?;
    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(res.shader_module)
            .name(c"vs_main"),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(res.shader_module)
            .name(c"fs_main"),
    ];
    let vertex_bindings = [vk::VertexInputBindingDescription::default()
        .binding(0)
        .stride(VERTEX_STRIDE)
        .input_rate(vk::VertexInputRate::VERTEX)];
    let vertex_attributes = [
        vk::VertexInputAttributeDescription::default()
            .location(0)
            .binding(0)
            .format(vk::Format::R32G32B32_SFLOAT)
            .offset(0),
        vk::VertexInputAttributeDescription::default()
            .location(1)
            .binding(0)
            .format(vk::Format::R32G32_SFLOAT)
            .offset(12),
    ];
    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(&vertex_bindings)
        .vertex_attribute_descriptions(&vertex_attributes);
    let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let viewport = vk::Viewport {
        x: 0.0,
        y: 0.0,
        width: extent.width as f32,
        height: extent.height as f32,
        min_depth: 0.0,
        max_depth: 1.0,
    };
    let viewports = [viewport];
    let scissor = vk::Rect2D {
        offset: vk::Offset2D { x: 0, y: 0 },
        extent,
    };
    let scissors = [scissor];
    let viewport_state = vk::PipelineViewportStateCreateInfo::default()
        .viewports(&viewports)
        .scissors(&scissors);
    let rasterizer = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::NONE)
        .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
        .line_width(1.0);
    let multisample = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(depth)
        .depth_write_enable(depth)
        .depth_compare_op(vk::CompareOp::LESS);
    let blend_attachments = [vk::PipelineColorBlendAttachmentState::default()
        .blend_enable(false)
        .color_write_mask(vk::ColorComponentFlags::RGBA)];
    let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_attachments);
    let pipeline_info = vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&input_assembly)
        .viewport_state(&viewport_state)
        .rasterization_state(&rasterizer)
        .multisample_state(&multisample)
        .depth_stencil_state(&depth_stencil)
        .color_blend_state(&blend)
        .layout(res.pipeline_layout)
        .render_pass(render_pass)
        .subpass(0);
    // SAFETY: pipeline_info and everything it borrows outlive the call.
    res.pipeline =
        unsafe { d.create_graphics_pipelines(vk::PipelineCache::null(), &[pipeline_info], None) }
            .map_err(|(_, e)| VulkanError::from(e))?[0];
    Ok(())
}
