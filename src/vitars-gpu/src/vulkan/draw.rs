//! First GXM draws on the direct Vulkan path, into an offscreen colour
//! target read back to the CPU: a solid-colour fullscreen triangle, then
//! a textured scene drawn from a vertex buffer against a depth
//! attachment.
//!
//! This is the shape every later GXM slice grows from: the guest shader
//! arrives as WGSL (the recompiler's output form), is translated to SPIR-V
//! here, and a real graphics pipeline draws it. The scene's resources
//! are separate from its target, so the swapchain draws the same scene
//! into an acquired image. The Android loop presents through here
//! by default - an eligible single-scene
//! GXM frame drawing on the guest pipelines in `gxm`, every other
//! frame as the whole-frame software picture - with wgpu as the
//! fallback, so a host without Vulkan, and every run with the
//! setting off, keeps rendering exactly as before.

use std::sync::OnceLock;

use ash::vk;

use super::{Device, VulkanError};

use crate::present_scale::present_filter_wgsl;

/// The solid draw's shaders, in the WGSL form the GXP recompiler emits.
/// The vertex stage covers the target with one triangle from the vertex
/// index alone (no vertex buffer), and the fragment stage returns the
/// uniform colour, so the draw proves pipeline, uniform and submission
/// without depending on guest vertex data yet.
const SOLID_WGSL: &str = "
struct Uniforms { colour: vec4<f32> }
@group(0) @binding(0) var<uniform> uniforms: Uniforms;

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    return vec4<f32>(positions[index], 0.0, 1.0);
}

@fragment
fn fs_main() -> @location(0) vec4<f32> {
    return uniforms.colour;
}
";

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
/// whole. The source extent and the filter mode arrive as a push
/// constant (WGSL `immediate`), and the texels-per-output-pixel
/// footprint comes from the uv
/// derivatives: each source axis takes the length of its texel
/// coordinate's screen gradient, so a quarter turn or mirror of the
/// present quad - which exchanges or negates the derivative
/// components - leaves the footprint, and the picture, unchanged.
const TEXTURED_WGSL: &str = concat!(
    "
@group(0) @binding(0) var tex: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
var<immediate> params: vec4<f32>;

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

",
    present_filter_wgsl!(),
    "
@fragment
fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    let src = max(params.xy, vec2<f32>(1.0));
    // This output pixel's centre in source texel units, and how many
    // texels one output pixel spans along each source axis.
    let texel = uv * src;
    let dx = dpdx(texel);
    let dy = dpdy(texel);
    let footprint = vec2<f32>(
        length(vec2<f32>(dx.x, dy.x)),
        length(vec2<f32>(dx.y, dy.y)),
    );
    // Capped at one texel per output pixel: past it (a downscale)
    // the seam pull would only drag samples onto texel boundaries,
    // and the cap makes the arithmetic below plain bilinear. The
    // floor keeps a constant uv (zero footprint) off a division by
    // zero; it then snaps to the nearest texel centre.
    let scale = clamp(footprint, vec2<f32>(1e-6), vec2<f32>(1.0));
    // The nearest source-texel seam; within half an output pixel of
    // it the sample slides across the seam linearly (one output
    // pixel of blend), elsewhere it sits on a texel centre.
    let seam = floor(texel + vec2<f32>(0.5));
    let offset = clamp((texel - seam) / scale, vec2<f32>(-0.5), vec2<f32>(0.5));
    // Mode 4 is FSR reconstruction and mode 3 FXAA, both over
    // the source texels at this pixel's centre, so a turned or
    // mirrored quad filters the same picture. Mode 1 is plain
    // bilinear at the quad's own uv, mode 2 snaps to the centre
    // of the texel this pixel falls in (the linear sampler then
    // returns that texel whole), and mode 0 is the
    // sharp-bilinear seam sample above.
    var c = vec4<f32>(0.0);
    if (params.z > 3.5) {
        c = present_fsr(texel, src);
    } else if (params.z > 2.5) {
        c = present_fxaa(texel, src);
    } else {
        var sample_uv = (seam + offset) / src;
        if (params.z > 1.5) {
            sample_uv = (floor(texel) + vec2<f32>(0.5)) / src;
        } else if (params.z > 0.5) {
            sample_uv = uv;
        }
        c = textureSampleLevel(tex, samp, sample_uv, 0.0);
    }
    return vec4<f32>(clamp(c.rgb, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
"
);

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
const VERTEX_STRIDE: u32 = 20;

fn pack_vertices(vertices: &[SceneVertex]) -> Vec<u8> {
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
fn validate_scene(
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

/// The depth format and aspect a scene attachment on this device takes.
pub(crate) fn device_depth_format(
    device: &Device,
) -> Result<(vk::Format, vk::ImageAspectFlags), VulkanError> {
    let candidates = [
        vk::Format::D32_SFLOAT,
        vk::Format::D32_SFLOAT_S8_UINT,
        vk::Format::D24_UNORM_S8_UINT,
        vk::Format::D16_UNORM,
    ];
    let offered: Vec<(vk::Format, vk::FormatFeatureFlags)> = candidates
        .iter()
        .map(|format| {
            // SAFETY: the physical device came from this device's instance.
            let props = unsafe {
                device
                    .instance
                    .instance
                    .get_physical_device_format_properties(device.physical_device(), *format)
            };
            (*format, props.optimal_tiling_features)
        })
        .collect();
    let format = choose_depth_format(&offered)
        .ok_or(VulkanError::InvalidDraw("no depth attachment format"))?;
    let aspect = if matches!(
        format,
        vk::Format::D32_SFLOAT_S8_UINT | vk::Format::D24_UNORM_S8_UINT
    ) {
        vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL
    } else {
        vk::ImageAspectFlags::DEPTH
    };
    Ok((format, aspect))
}

/// The depth format the scene's attachment takes: float depth where the
/// device offers it as an attachment (the wgpu renderer's own choice),
/// then the packed depth-stencil and 16-bit forms. A format the device
/// cannot attach is never chosen, whatever else it can do.
fn choose_depth_format(offered: &[(vk::Format, vk::FormatFeatureFlags)]) -> Option<vk::Format> {
    const PREFERRED: [vk::Format; 4] = [
        vk::Format::D32_SFLOAT,
        vk::Format::D32_SFLOAT_S8_UINT,
        vk::Format::D24_UNORM_S8_UINT,
        vk::Format::D16_UNORM,
    ];
    PREFERRED.into_iter().find(|format| {
        offered.iter().any(|(candidate, features)| {
            candidate == format
                && features.contains(vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT)
        })
    })
}

/// Translate WGSL to the SPIR-V words a Vulkan shader module takes. The
/// module is validated before translation, so a shader the recompiler
/// would not have shipped is refused here with its reason, never handed
/// to the driver to reject opaquely. The direct shaders are authored in
/// Vulkan clip space, so Naga's WebGPU coordinate adjustment, which
/// negates position y by default, is off: left on it double-flipped
/// guest scenes against the clip fixup's own y negation, and the
/// present quad had to pre-flip to compensate.
pub(crate) fn wgsl_to_spirv(wgsl: &str) -> Result<Vec<u32>, VulkanError> {
    let module =
        naga::front::wgsl::parse_str(wgsl).map_err(|e| VulkanError::Shader(e.to_string()))?;
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .map_err(|e| VulkanError::Shader(e.to_string()))?;
    let mut options = naga::back::spv::Options {
        // Float16 types need SPIR-V 1.3, which a device
        // offering shader float16 (Vulkan 1.1 or newer)
        // accepts; everything else stays at the 1.0 floor
        // every device here was opened against.
        lang_version: if wgsl.contains("enable f16") {
            (1, 3)
        } else {
            (1, 0)
        },
        // No forced loop bounding. Naga's default wraps
        // every loop in a 64-bit iteration counter - a
        // vec2 load, compare, decrement and store on
        // EVERY iteration, plus an extra break block -
        // as a WebGPU safety measure against shaders
        // that never terminate. These shaders are the
        // guest's own and the renderer's conversions:
        // a guest loop that never terminates hangs the
        // console's GPU too, and the counter's bound is
        // 2^64 iterations, which no watchdog lets a draw
        // reach, so the counter changes no terminating
        // program's result. It only taxes every
        // iteration of every guest tap, bone and
        // conversion loop, and its extra block stands
        // between the driver and unrolling a fixed-trip
        // loop.
        force_loop_bounding: false,
        ..Default::default()
    };
    options
        .flags
        .remove(naga::back::spv::WriterFlags::ADJUST_COORDINATE_SPACE);
    naga::back::spv::write_vec(&module, &info, &options, None)
        .map_err(|e| VulkanError::Shader(e.to_string()))
}

/// Memory type the resource may use (`type_bits`) carrying every
/// wanted property, or `None` when the device offers none. A
/// host-visible allocation prefers a cached type, then a
/// device-local one: the first coherent type a driver lists is
/// commonly the uncached one, and every arena, staging and
/// readback byte crosses the CPU through this choice. Coherence
/// stays required where the caller asked for it, so no flush or
/// invalidate appears either way.
fn choose_memory_type(
    type_bits: u32,
    wanted: vk::MemoryPropertyFlags,
    offered: &[vk::MemoryType],
) -> Option<u32> {
    let score = |flags: vk::MemoryPropertyFlags| {
        if !wanted.contains(vk::MemoryPropertyFlags::HOST_VISIBLE) {
            return 0;
        }
        u32::from(flags.contains(vk::MemoryPropertyFlags::HOST_CACHED)) * 2
            + u32::from(flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL))
    };
    // Earliest type wins a tie, as first-match always did:
    // a later equally scored type may sit on a smaller heap.
    let mut best: Option<(u32, u32)> = None;
    for (index, kind) in offered.iter().enumerate() {
        if type_bits & (1u32 << index) == 0 || !kind.property_flags.contains(wanted) {
            continue;
        }
        let scored = score(kind.property_flags);
        if best.is_none_or(|(_, held)| scored > held) {
            best = Some((index as u32, scored));
        }
    }
    best.map(|(index, _)| index)
}

/// The textured scene's SPIR-V, translated once: the WGSL is a
/// constant, so re-running naga on every presented CPU frame was pure
/// waste. A translation failure is cached too and reported each time.
fn textured_spirv() -> Result<&'static [u32], VulkanError> {
    static WORDS: OnceLock<Result<Vec<u32>, String>> = OnceLock::new();
    match WORDS.get_or_init(|| wgsl_to_spirv(TEXTURED_WGSL).map_err(|e| e.to_string())) {
        Ok(words) => Ok(words),
        Err(message) => Err(VulkanError::Shader(message.clone())),
    }
}

/// Everything one draw creates, destroyed in reverse order on drop
/// after the device goes idle, so an error at any step frees exactly what
/// was made. Handles start null and are filled as creation proceeds.
struct DrawResources {
    device: ash::Device,
    image: vk::Image,
    image_memory: vk::DeviceMemory,
    image_view: vk::ImageView,
    uniform_buffer: vk::Buffer,
    uniform_memory: vk::DeviceMemory,
    vertex_buffer: vk::Buffer,
    vertex_memory: vk::DeviceMemory,
    staging_buffer: vk::Buffer,
    staging_memory: vk::DeviceMemory,
    /// Persistent host mappings of the vertex and staging
    /// memories, as addresses (0 when unmapped): a retained
    /// present scene rewrites them per frame with no map or
    /// unmap call. Unmapped in drop before the frees.
    vertex_mapped: usize,
    staging_mapped: usize,
    texture_image: vk::Image,
    texture_memory: vk::DeviceMemory,
    texture_view: vk::ImageView,
    sampler: vk::Sampler,
    depth_image: vk::Image,
    depth_memory: vk::DeviceMemory,
    depth_view: vk::ImageView,
    readback_buffer: vk::Buffer,
    readback_memory: vk::DeviceMemory,
    descriptor_layout: vk::DescriptorSetLayout,
    descriptor_pool: vk::DescriptorPool,
    pipeline_layout: vk::PipelineLayout,
    render_pass: vk::RenderPass,
    framebuffer: vk::Framebuffer,
    shader_module: vk::ShaderModule,
    pipeline: vk::Pipeline,
    command_pool: vk::CommandPool,
    fence: vk::Fence,
    /// Submitted but the fence wait has not succeeded yet: drop must idle
    /// the device before destroying anything the submission may still use.
    submitted: bool,
}

impl DrawResources {
    fn new(device: &ash::Device) -> Self {
        Self {
            device: device.clone(),
            image: vk::Image::null(),
            image_memory: vk::DeviceMemory::null(),
            image_view: vk::ImageView::null(),
            uniform_buffer: vk::Buffer::null(),
            uniform_memory: vk::DeviceMemory::null(),
            vertex_buffer: vk::Buffer::null(),
            vertex_memory: vk::DeviceMemory::null(),
            staging_buffer: vk::Buffer::null(),
            staging_memory: vk::DeviceMemory::null(),
            vertex_mapped: 0,
            staging_mapped: 0,
            texture_image: vk::Image::null(),
            texture_memory: vk::DeviceMemory::null(),
            texture_view: vk::ImageView::null(),
            sampler: vk::Sampler::null(),
            depth_image: vk::Image::null(),
            depth_memory: vk::DeviceMemory::null(),
            depth_view: vk::ImageView::null(),
            readback_buffer: vk::Buffer::null(),
            readback_memory: vk::DeviceMemory::null(),
            descriptor_layout: vk::DescriptorSetLayout::null(),
            descriptor_pool: vk::DescriptorPool::null(),
            pipeline_layout: vk::PipelineLayout::null(),
            render_pass: vk::RenderPass::null(),
            framebuffer: vk::Framebuffer::null(),
            shader_module: vk::ShaderModule::null(),
            pipeline: vk::Pipeline::null(),
            command_pool: vk::CommandPool::null(),
            fence: vk::Fence::null(),
            submitted: false,
        }
    }
}

impl Drop for DrawResources {
    fn drop(&mut self) {
        if self.submitted {
            // The fence wait failed, so the submission may still be
            // running; idle before destroying anything it uses. On a lost
            // device the wait errors and the destroys below are still the
            // permitted teardown.
            // SAFETY: the device is live; its owner outlives this struct.
            let _ = unsafe { self.device.device_wait_idle() };
        }
        // SAFETY: every non-null handle below was created on this device by
        // the draw that owns this struct, nothing submitted is still
        // running (fence waited, or idled above, or never submitted), and
        // each destroy runs once because the handles are only ever
        // filled, never replaced.
        unsafe {
            let d = &self.device;
            if self.fence != vk::Fence::null() {
                d.destroy_fence(self.fence, None);
            }
            if self.command_pool != vk::CommandPool::null() {
                d.destroy_command_pool(self.command_pool, None);
            }
            if self.pipeline != vk::Pipeline::null() {
                d.destroy_pipeline(self.pipeline, None);
            }
            if self.shader_module != vk::ShaderModule::null() {
                d.destroy_shader_module(self.shader_module, None);
            }
            if self.framebuffer != vk::Framebuffer::null() {
                d.destroy_framebuffer(self.framebuffer, None);
            }
            if self.render_pass != vk::RenderPass::null() {
                d.destroy_render_pass(self.render_pass, None);
            }
            if self.pipeline_layout != vk::PipelineLayout::null() {
                d.destroy_pipeline_layout(self.pipeline_layout, None);
            }
            if self.descriptor_pool != vk::DescriptorPool::null() {
                d.destroy_descriptor_pool(self.descriptor_pool, None);
            }
            if self.descriptor_layout != vk::DescriptorSetLayout::null() {
                d.destroy_descriptor_set_layout(self.descriptor_layout, None);
            }
            if self.readback_buffer != vk::Buffer::null() {
                d.destroy_buffer(self.readback_buffer, None);
            }
            if self.readback_memory != vk::DeviceMemory::null() {
                d.free_memory(self.readback_memory, None);
            }
            if self.uniform_buffer != vk::Buffer::null() {
                d.destroy_buffer(self.uniform_buffer, None);
            }
            if self.uniform_memory != vk::DeviceMemory::null() {
                d.free_memory(self.uniform_memory, None);
            }
            if self.sampler != vk::Sampler::null() {
                d.destroy_sampler(self.sampler, None);
            }
            if self.texture_view != vk::ImageView::null() {
                d.destroy_image_view(self.texture_view, None);
            }
            if self.texture_image != vk::Image::null() {
                d.destroy_image(self.texture_image, None);
            }
            if self.texture_memory != vk::DeviceMemory::null() {
                d.free_memory(self.texture_memory, None);
            }
            if self.depth_view != vk::ImageView::null() {
                d.destroy_image_view(self.depth_view, None);
            }
            if self.depth_image != vk::Image::null() {
                d.destroy_image(self.depth_image, None);
            }
            if self.depth_memory != vk::DeviceMemory::null() {
                d.free_memory(self.depth_memory, None);
            }
            if self.staging_mapped != 0 {
                d.unmap_memory(self.staging_memory);
            }
            if self.staging_buffer != vk::Buffer::null() {
                d.destroy_buffer(self.staging_buffer, None);
            }
            if self.staging_memory != vk::DeviceMemory::null() {
                d.free_memory(self.staging_memory, None);
            }
            if self.vertex_mapped != 0 {
                d.unmap_memory(self.vertex_memory);
            }
            if self.vertex_buffer != vk::Buffer::null() {
                d.destroy_buffer(self.vertex_buffer, None);
            }
            if self.vertex_memory != vk::DeviceMemory::null() {
                d.free_memory(self.vertex_memory, None);
            }
            if self.image_view != vk::ImageView::null() {
                d.destroy_image_view(self.image_view, None);
            }
            if self.image != vk::Image::null() {
                d.destroy_image(self.image, None);
            }
            if self.image_memory != vk::DeviceMemory::null() {
                d.free_memory(self.image_memory, None);
            }
        }
    }
}

/// Allocate memory for one resource and bind it. `wanted` is required;
/// there is no silent fallback to a memory kind the caller did not ask
/// for, because a readback buffer that is not host-visible would read
/// garbage instead of failing.
fn allocate(
    device: &Device,
    requirements: vk::MemoryRequirements,
    wanted: vk::MemoryPropertyFlags,
) -> Result<vk::DeviceMemory, VulkanError> {
    // SAFETY: the physical device came from this device's instance.
    let offered = unsafe {
        device
            .instance
            .instance
            .get_physical_device_memory_properties(device.physical_device())
    };
    let types = &offered.memory_types[..offered.memory_type_count as usize];
    let index = choose_memory_type(requirements.memory_type_bits, wanted, types)
        .ok_or(VulkanError::NoMemoryType)?;
    let info = vk::MemoryAllocateInfo::default()
        .allocation_size(requirements.size)
        .memory_type_index(index);
    // SAFETY: info outlives the call and the size is the requirement's own.
    Ok(unsafe { device.handle().allocate_memory(&info, None) }?)
}

/// Create a host-visible buffer of `size` bytes: the uniform, vertex,
/// staging and readback buffers are each written or read by the CPU
/// exactly once per draw.
pub(crate) fn host_buffer(
    device: &Device,
    size: u64,
    usage: vk::BufferUsageFlags,
) -> Result<(vk::Buffer, vk::DeviceMemory), VulkanError> {
    let info = vk::BufferCreateInfo::default()
        .size(size)
        .usage(usage)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    // SAFETY: info outlives the call.
    let buffer = unsafe { device.handle().create_buffer(&info, None) }?;
    let bound = (|| {
        // SAFETY: buffer was just created on this device.
        let requirements = unsafe { device.handle().get_buffer_memory_requirements(buffer) };
        let memory = allocate(
            device,
            requirements,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        // SAFETY: memory was allocated for this buffer's requirements.
        unsafe { device.handle().bind_buffer_memory(buffer, memory, 0) }.map_err(|e| {
            // SAFETY: the bind failed, so nothing uses the memory.
            unsafe { device.handle().free_memory(memory, None) };
            VulkanError::from(e)
        })?;
        Ok(memory)
    })();
    match bound {
        Ok(memory) => Ok((buffer, memory)),
        Err(error) => {
            // SAFETY: the buffer was never bound or submitted.
            unsafe { device.handle().destroy_buffer(buffer, None) };
            Err(error)
        }
    }
}

/// Refuse a target extent the device cannot frame, before anything is
/// created for it.
pub(crate) fn check_target_extent(
    device: &Device, width: u32, height: u32,
) -> Result<(), VulkanError> {
    if width == 0 || height == 0 {
        return Err(VulkanError::InvalidExtent);
    }
    // SAFETY: the physical device came from this device's instance.
    let limits = unsafe {
        device
            .instance
            .instance
            .get_physical_device_properties(device.physical_device())
    }
    .limits;
    let max_width = limits
        .max_image_dimension2_d
        .min(limits.max_framebuffer_width)
        .min(limits.max_viewport_dimensions[0]);
    let max_height = limits
        .max_image_dimension2_d
        .min(limits.max_framebuffer_height)
        .min(limits.max_viewport_dimensions[1]);
    if width > max_width || height > max_height {
        return Err(VulkanError::InvalidExtent);
    }
    Ok(())
}

/// Create one optimally tiled 2D image with its memory bound and a view
/// over the whole of it, freeing whatever was made if a later step
/// fails. Device-local memory is preferred; any kind the image accepts
/// is the fallback, as on a unified-memory phone the distinction is
/// nominal.
pub(crate) fn create_image(
    device: &Device,
    width: u32,
    height: u32,
    format: vk::Format,
    usage: vk::ImageUsageFlags,
    aspect: vk::ImageAspectFlags,
) -> Result<(vk::Image, vk::DeviceMemory, vk::ImageView), VulkanError> {
    create_image_levels(device, width, height, 1, format, usage, aspect)
}

/// [`create_image`] with mutable format, so a second view may
/// reinterpret the texels (an sRGB surface presented through
/// a UNORM view, byte for byte).
pub(crate) fn create_image_mutable(
    device: &Device,
    width: u32,
    height: u32,
    format: vk::Format,
    usage: vk::ImageUsageFlags,
    aspect: vk::ImageAspectFlags,
) -> Result<(vk::Image, vk::DeviceMemory, vk::ImageView), VulkanError> {
    create_image_full(
        device,
        width,
        height,
        1,
        1,
        false,
        format,
        usage,
        aspect,
        vk::SampleCountFlags::TYPE_1,
        vk::ImageCreateFlags::MUTABLE_FORMAT,
    )
}

/// [`create_image_layers`] over a mutable-format image: a
/// cube conversion writes layer 0 through its UNORM view
/// and samples the six layers through the gamma view.
#[allow(clippy::too_many_arguments)]
pub(crate) fn create_image_layers_mutable(
    device: &Device,
    width: u32,
    height: u32,
    levels: u32,
    layers: u32,
    cube: bool,
    format: vk::Format,
    usage: vk::ImageUsageFlags,
    aspect: vk::ImageAspectFlags,
) -> Result<(vk::Image, vk::DeviceMemory, vk::ImageView), VulkanError> {
    if layers == 0 || (cube && (layers != 6 || width != height)) {
        return Err(VulkanError::InvalidDraw(
            "layered image needs layers, and a cube six square ones",
        ));
    }
    create_image_full(
        device,
        width,
        height,
        levels,
        layers,
        cube,
        format,
        usage,
        aspect,
        vk::SampleCountFlags::TYPE_1,
        vk::ImageCreateFlags::MUTABLE_FORMAT,
    )
}

/// [`create_image`] at a multisample count: one level, as a
/// multisampled attachment has no mip chain to sample.
pub(crate) fn create_image_samples(
    device: &Device,
    width: u32,
    height: u32,
    format: vk::Format,
    usage: vk::ImageUsageFlags,
    aspect: vk::ImageAspectFlags,
    samples: vk::SampleCountFlags,
) -> Result<(vk::Image, vk::DeviceMemory, vk::ImageView), VulkanError> {
    create_image_full(
        device, width, height, 1, 1, false, format, usage, aspect, samples,
        vk::ImageCreateFlags::empty(),
    )
}

/// [`create_image`] with a mip chain: the view covers every level, as a
/// sampled guest texture's sampler expects.
pub(crate) fn create_image_levels(
    device: &Device,
    width: u32,
    height: u32,
    levels: u32,
    format: vk::Format,
    usage: vk::ImageUsageFlags,
    aspect: vk::ImageAspectFlags,
) -> Result<(vk::Image, vk::DeviceMemory, vk::ImageView), VulkanError> {
    create_image_full(
        device,
        width,
        height,
        levels,
        1,
        false,
        format,
        usage,
        aspect,
        vk::SampleCountFlags::TYPE_1,
        vk::ImageCreateFlags::empty(),
    )
}

/// [`create_image_levels`] over `layers` array layers, viewed
/// as a cube map when `cube` - six square layers, as a cube
/// view requires - and as an ordinary 2D image otherwise.
#[allow(clippy::too_many_arguments)]
pub(crate) fn create_image_layers(
    device: &Device,
    width: u32,
    height: u32,
    levels: u32,
    layers: u32,
    cube: bool,
    format: vk::Format,
    usage: vk::ImageUsageFlags,
    aspect: vk::ImageAspectFlags,
) -> Result<(vk::Image, vk::DeviceMemory, vk::ImageView), VulkanError> {
    if layers == 0 || (cube && (layers != 6 || width != height)) {
        return Err(VulkanError::InvalidDraw(
            "layered image needs layers, and a cube six square ones",
        ));
    }
    create_image_full(
        device,
        width,
        height,
        levels,
        layers,
        cube,
        format,
        usage,
        aspect,
        vk::SampleCountFlags::TYPE_1,
        vk::ImageCreateFlags::empty(),
    )
}

#[allow(clippy::too_many_arguments)]
fn create_image_full(
    device: &Device,
    width: u32,
    height: u32,
    levels: u32,
    layers: u32,
    cube: bool,
    format: vk::Format,
    usage: vk::ImageUsageFlags,
    aspect: vk::ImageAspectFlags,
    samples: vk::SampleCountFlags,
    flags: vk::ImageCreateFlags,
) -> Result<(vk::Image, vk::DeviceMemory, vk::ImageView), VulkanError> {
    let d = device.handle();
    let image_info = vk::ImageCreateInfo::default()
        .flags(
            flags
                | if cube {
            vk::ImageCreateFlags::CUBE_COMPATIBLE
        } else {
            vk::ImageCreateFlags::empty()
                },
        )
        .image_type(vk::ImageType::TYPE_2D)
        .format(format)
        .extent(vk::Extent3D {
            width,
            height,
            depth: 1,
        })
        .mip_levels(levels.max(1))
        .array_layers(layers.max(1))
        .samples(samples)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(usage)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .initial_layout(vk::ImageLayout::UNDEFINED);
    // SAFETY: image_info outlives the call.
    let image = unsafe { d.create_image(&image_info, None) }?;
    let bound = (|| {
        // SAFETY: image was just created on this device.
        let requirements = unsafe { d.get_image_memory_requirements(image) };
        let memory = allocate(device, requirements, vk::MemoryPropertyFlags::DEVICE_LOCAL)
            .or_else(|_| allocate(device, requirements, vk::MemoryPropertyFlags::empty()))?;
        // SAFETY: memory was allocated for this image's requirements.
        unsafe { d.bind_image_memory(image, memory, 0) }.map_err(|e| {
            // SAFETY: the bind failed, so nothing uses the memory.
            unsafe { d.free_memory(memory, None) };
            VulkanError::from(e)
        })?;
        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(if cube {
                vk::ImageViewType::CUBE
            } else {
                vk::ImageViewType::TYPE_2D
            })
            .format(format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: aspect,
                base_mip_level: 0,
                level_count: levels.max(1),
                base_array_layer: 0,
                layer_count: layers.max(1),
            });
        // SAFETY: view_info outlives the call and names the bound image.
        match unsafe { d.create_image_view(&view_info, None) } {
            Ok(view) => Ok((memory, view)),
            Err(error) => {
                // SAFETY: the view failed, so nothing uses the memory.
                unsafe { d.free_memory(memory, None) };
                Err(VulkanError::from(error))
            }
        }
    })();
    match bound {
        Ok((memory, view)) => Ok((image, memory, view)),
        Err(error) => {
            // SAFETY: the image was never submitted.
            unsafe { d.destroy_image(image, None) };
            Err(error)
        }
    }
}

/// Write `bytes` into host-visible coherent memory sized for exactly
/// them, once, before submission.
pub(crate) fn write_host(
    device: &Device, memory: vk::DeviceMemory, bytes: &[u8],
) -> Result<(), VulkanError> {
    let d = device.handle();
    // SAFETY: the memory is host-visible and coherent, sized for exactly
    // these bytes by its creator, and nothing else maps it.
    unsafe {
        let mapped = d.map_memory(memory, 0, bytes.len() as u64, vk::MemoryMapFlags::empty())?;
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), mapped.cast::<u8>(), bytes.len());
        d.unmap_memory(memory);
    }
    Ok(())
}

/// Copy `bytes` into a persistent host mapping. The mapping
/// is host-visible and coherent and sized for the write, and
/// no submission names the buffer while this runs.
fn write_mapped(mapped: usize, bytes: &[u8]) {
    debug_assert!(mapped != 0);
    // SAFETY: as above.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), mapped as *mut u8, bytes.len());
    }
}

/// Submit the one recorded command buffer, wait its fence, and read the
/// readback buffer's `size` bytes back. These slices prove draws; they
/// do not yet pace frames.
fn submit_and_readback(
    device: &Device,
    res: &mut DrawResources,
    command: vk::CommandBuffer,
    size: u64,
) -> Result<Vec<u8>, VulkanError> {
    let d = device.handle();
    let fence_info = vk::FenceCreateInfo::default();
    // SAFETY: fence_info outlives the call.
    res.fence = unsafe { d.create_fence(&fence_info, None) }?;
    let commands = [command];
    let submit = vk::SubmitInfo::default().command_buffers(&commands);
    {
        // The queue's external synchronization, held across submit and
        // wait so no other thread submits into the same queue meanwhile.
        let _queue = device.lock_queue();
        res.submitted = true;
        // SAFETY: submit outlives the call; the queue is the device's
        // graphics queue, held under its lock, and everything recorded
        // outlives the fence wait below.
        unsafe { d.queue_submit(device.graphics_queue(), &[submit], res.fence) }?;
        // SAFETY: the fence was just submitted on this device.
        unsafe { d.wait_for_fences(&[res.fence], true, u64::MAX) }?;
        res.submitted = false;
    }
    // SAFETY: the readback memory is host-visible and coherent, the fence
    // proves the copy finished, and nothing else maps it.
    let pixels = unsafe {
        let mapped = d.map_memory(res.readback_memory, 0, size, vk::MemoryMapFlags::empty())?;
        let pixels = std::slice::from_raw_parts(mapped.cast::<u8>(), size as usize).to_vec();
        d.unmap_memory(res.readback_memory);
        pixels
    };
    Ok(pixels)
}

/// Draw `colour` over a `width`×`height` offscreen target in the guest
/// frame's own format (RGBA8 UNORM, matching the swapchain choice) and
/// read the pixels back, row-major, four bytes per texel. The pass clears
/// to transparent black first, so for any other colour a readback equal
/// to `colour` proves the triangle covered the target, not merely that
/// the pass cleared it.
pub fn draw_solid_colour(
    device: &Device,
    width: u32,
    height: u32,
    colour: [f32; 4],
) -> Result<Vec<u8>, VulkanError> {
    check_target_extent(device, width, height)?;
    let d = device.handle();
    let mut res = DrawResources::new(d);
    let format = vk::Format::R8G8B8A8_UNORM;

    // Colour target.
    (res.image, res.image_memory, res.image_view) = create_image(
        device,
        width,
        height,
        format,
        vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        vk::ImageAspectFlags::COLOR,
    )?;

    // Fragment uniform: the colour, written once before submission.
    let uniform_size = std::mem::size_of::<[f32; 4]>() as u64;
    (res.uniform_buffer, res.uniform_memory) =
        host_buffer(device, uniform_size, vk::BufferUsageFlags::UNIFORM_BUFFER)?;
    let colour_bytes: Vec<u8> = colour.iter().flat_map(|c| c.to_ne_bytes()).collect();
    write_host(device, res.uniform_memory, &colour_bytes)?;

    // Readback buffer, one tightly packed row after another.
    let readback_size = u64::from(width)
        .checked_mul(u64::from(height))
        .and_then(|texels| texels.checked_mul(4))
        .ok_or(VulkanError::InvalidExtent)?;
    (res.readback_buffer, res.readback_memory) =
        host_buffer(device, readback_size, vk::BufferUsageFlags::TRANSFER_DST)?;

    // Descriptor: binding 0 is the fragment uniform, as in the WGSL.
    let binding = vk::DescriptorSetLayoutBinding::default()
        .binding(0)
        .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
        .descriptor_count(1)
        .stage_flags(vk::ShaderStageFlags::FRAGMENT);
    let bindings = [binding];
    let layout_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
    // SAFETY: layout_info and its bindings outlive the call.
    res.descriptor_layout = unsafe { d.create_descriptor_set_layout(&layout_info, None) }?;
    let pool_size = vk::DescriptorPoolSize::default()
        .ty(vk::DescriptorType::UNIFORM_BUFFER)
        .descriptor_count(1);
    let pool_sizes = [pool_size];
    let pool_info = vk::DescriptorPoolCreateInfo::default()
        .pool_sizes(&pool_sizes)
        .max_sets(1);
    // SAFETY: pool_info and its sizes outlive the call.
    res.descriptor_pool = unsafe { d.create_descriptor_pool(&pool_info, None) }?;
    let layouts = [res.descriptor_layout];
    let set_info = vk::DescriptorSetAllocateInfo::default()
        .descriptor_pool(res.descriptor_pool)
        .set_layouts(&layouts);
    // SAFETY: set_info outlives the call; the pool holds one such set.
    let descriptor_set = unsafe { d.allocate_descriptor_sets(&set_info) }?[0];
    let buffer_info = vk::DescriptorBufferInfo::default()
        .buffer(res.uniform_buffer)
        .offset(0)
        .range(uniform_size);
    let buffer_infos = [buffer_info];
    let write = vk::WriteDescriptorSet::default()
        .dst_set(descriptor_set)
        .dst_binding(0)
        .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
        .buffer_info(&buffer_infos);
    // SAFETY: write and the buffer info it borrows outlive the call, and
    // the set is not in use yet.
    unsafe { d.update_descriptor_sets(&[write], &[]) };

    // Render pass: clear, draw, leave the image ready to copy out.
    let attachment = vk::AttachmentDescription::default()
        .format(format)
        .samples(vk::SampleCountFlags::TYPE_1)
        .load_op(vk::AttachmentLoadOp::CLEAR)
        .store_op(vk::AttachmentStoreOp::STORE)
        .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
        .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
        .initial_layout(vk::ImageLayout::UNDEFINED)
        .final_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
    let attachments = [attachment];
    let colour_ref = vk::AttachmentReference::default()
        .attachment(0)
        .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL);
    let colour_refs = [colour_ref];
    let subpass = vk::SubpassDescription::default()
        .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
        .color_attachments(&colour_refs);
    let subpasses = [subpass];
    // The copy-out after the pass reads what the draw wrote: without this
    // dependency the implicit exit dependency orders nothing for a
    // transfer read, and a tile-based GPU may copy stale texels.
    let dependency = vk::SubpassDependency::default()
        .src_subpass(0)
        .dst_subpass(vk::SUBPASS_EXTERNAL)
        .src_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
        .dst_stage_mask(vk::PipelineStageFlags::TRANSFER)
        .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
        .dst_access_mask(vk::AccessFlags::TRANSFER_READ);
    let dependencies = [dependency];
    let pass_info = vk::RenderPassCreateInfo::default()
        .attachments(&attachments)
        .subpasses(&subpasses)
        .dependencies(&dependencies);
    // SAFETY: pass_info and everything it borrows outlive the call.
    res.render_pass = unsafe { d.create_render_pass(&pass_info, None) }?;
    let views = [res.image_view];
    let framebuffer_info = vk::FramebufferCreateInfo::default()
        .render_pass(res.render_pass)
        .attachments(&views)
        .width(width)
        .height(height)
        .layers(1);
    // SAFETY: framebuffer_info outlives the call and names the live view.
    res.framebuffer = unsafe { d.create_framebuffer(&framebuffer_info, None) }?;

    // Pipeline from the translated WGSL.
    let words = wgsl_to_spirv(SOLID_WGSL)?;
    let module_info = vk::ShaderModuleCreateInfo::default().code(&words);
    // SAFETY: module_info and the words it borrows outlive the call.
    res.shader_module = unsafe { d.create_shader_module(&module_info, None) }?;
    let set_layouts = [res.descriptor_layout];
    let pipeline_layout_info = vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts);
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
    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
    let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let viewport = vk::Viewport {
        x: 0.0,
        y: 0.0,
        width: width as f32,
        height: height as f32,
        min_depth: 0.0,
        max_depth: 1.0,
    };
    let viewports = [viewport];
    let scissor = vk::Rect2D {
        offset: vk::Offset2D { x: 0, y: 0 },
        extent: vk::Extent2D { width, height },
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
    let blend_attachment = vk::PipelineColorBlendAttachmentState::default()
        .blend_enable(false)
        .color_write_mask(vk::ColorComponentFlags::RGBA);
    let blend_attachments = [blend_attachment];
    let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_attachments);
    let pipeline_info = vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&input_assembly)
        .viewport_state(&viewport_state)
        .rasterization_state(&rasterizer)
        .multisample_state(&multisample)
        .color_blend_state(&blend)
        .layout(res.pipeline_layout)
        .render_pass(res.render_pass)
        .subpass(0);
    // SAFETY: pipeline_info and everything it borrows outlive the call.
    res.pipeline =
        unsafe { d.create_graphics_pipelines(vk::PipelineCache::null(), &[pipeline_info], None) }
            .map_err(|(_, e)| VulkanError::from(e))?[0];

    // Record: pass, draw three vertices, copy the target out.
    let family = device
        .candidate()
        .graphics_family
        .expect("selection only picks a graphics family");
    let pool_info = vk::CommandPoolCreateInfo::default().queue_family_index(family);
    // SAFETY: pool_info outlives the call.
    res.command_pool = unsafe { d.create_command_pool(&pool_info, None) }?;
    let command_info = vk::CommandBufferAllocateInfo::default()
        .command_pool(res.command_pool)
        .level(vk::CommandBufferLevel::PRIMARY)
        .command_buffer_count(1);
    // SAFETY: command_info outlives the call.
    let command = unsafe { d.allocate_command_buffers(&command_info) }?[0];
    let begin_info =
        vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
    // SAFETY: the command buffer was just allocated and is not recording.
    unsafe { d.begin_command_buffer(command, &begin_info) }?;
    let clear = vk::ClearValue {
        color: vk::ClearColorValue {
            float32: [0.0, 0.0, 0.0, 0.0],
        },
    };
    let clears = [clear];
    let pass_begin = vk::RenderPassBeginInfo::default()
        .render_pass(res.render_pass)
        .framebuffer(res.framebuffer)
        .render_area(scissor)
        .clear_values(&clears);
    // SAFETY: recording on the live command buffer; the pass, framebuffer
    // and pipeline outlive the submission through `res`.
    unsafe {
        d.cmd_begin_render_pass(command, &pass_begin, vk::SubpassContents::INLINE);
        d.cmd_bind_pipeline(command, vk::PipelineBindPoint::GRAPHICS, res.pipeline);
        d.cmd_bind_descriptor_sets(
            command,
            vk::PipelineBindPoint::GRAPHICS,
            res.pipeline_layout,
            0,
            &[descriptor_set],
            &[],
        );
        d.cmd_draw(command, 3, 1, 0, 0);
        d.cmd_end_render_pass(command);
        let region = vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .image_extent(vk::Extent3D {
                width,
                height,
                depth: 1,
            });
        d.cmd_copy_image_to_buffer(
            command,
            res.image,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            res.readback_buffer,
            &[region],
        );
        d.end_command_buffer(command)?;
    }

    submit_and_readback(device, &mut res, command, readback_size)
}

/// One textured scene's own resources: vertex buffer, sampled texture
/// with its staging upload, descriptors and pipeline. The colour and
/// depth attachments belong to the target, offscreen or swapchain, so
/// the same scene draws into either; the pipeline is created against
/// the target's render pass and extent, which is what makes it
/// compatible with that target's framebuffers.
///
/// `submitted` records that a submission may still be using these
/// resources: the owner clears it only after the submission's fence or
/// a device idle, and dropping with it set idles first.
pub(crate) struct SceneDraw {
    res: DrawResources,
    /// The pipeline and layout the draw binds: owned by `res` when the
    /// scene created them, or by the caller's cache, which outlives
    /// every scene drawn through it.
    pipeline: vk::Pipeline,
    pipeline_layout: vk::PipelineLayout,
    descriptor_set: vk::DescriptorSet,
    vertex_count: u32,
    /// Vertex bytes the buffer holds: a retained scene
    /// rewrites up to this many without recreating it.
    vertex_capacity: usize,
    texture_width: u32,
    texture_height: u32,
    /// The view the descriptor currently names: the scene's
    /// own texture, or an external final image presented
    /// without a CPU roundtrip.
    bound_view: vk::ImageView,
    sampler: vk::Sampler,
    pub(crate) submitted: bool,
}

impl Drop for SceneDraw {
    fn drop(&mut self) {
        if self.submitted {
            // SAFETY: the device is live; its owner outlives this struct.
            let _ = unsafe { self.res.device.device_wait_idle() };
        }
    }
}

/// The textured scene's static pipeline resources, cached across
/// presents: descriptor layout, sampler, shader module, pipeline
/// layout and pipeline depend only on the target extent and render
/// pass, so a CPU frame presented every vsync must not recreate (and
/// recompile) them. The owner destroys the cache only once no
/// submission through it can still run: after the frame fence, a
/// device idle, or a resize that idled first.
pub(crate) struct ScenePipeline {
    device: ash::Device,
    extent: vk::Extent2D,
    render_pass: vk::RenderPass,
    descriptor_layout: vk::DescriptorSetLayout,
    sampler: vk::Sampler,
    shader_module: vk::ShaderModule,
    pipeline_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
}

impl ScenePipeline {
    /// Whether this cache was built for exactly this target: a new
    /// extent bakes a new viewport, and a recreated swapchain's render
    /// pass is a different object even at the same size.
    pub(crate) fn matches(&self, extent: vk::Extent2D, render_pass: vk::RenderPass) -> bool {
        pipeline_matches(self.extent, self.render_pass, extent, render_pass)
    }
}

/// Whether a pipeline built for one target serves another: extent and
/// render pass must both be the very same.
fn pipeline_matches(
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
fn create_descriptor_layout(d: &ash::Device) -> Result<vk::DescriptorSetLayout, VulkanError> {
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
fn create_sampler(d: &ash::Device) -> Result<vk::Sampler, VulkanError> {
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
        &mut res,
    )?;
    // The cache takes the handles; the scratch owner must not destroy
    // them on its way out.
    Ok(ScenePipeline {
        device: d.clone(),
        extent,
        render_pass,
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
fn create_textured_pipeline(
    d: &ash::Device,
    extent: vk::Extent2D,
    render_pass: vk::RenderPass,
    descriptor_layout: vk::DescriptorSetLayout,
    depth: bool,
    res: &mut DrawResources,
) -> Result<(), VulkanError> {
    let words = textured_spirv()?;
    let module_info = vk::ShaderModuleCreateInfo::default().code(words);
    // SAFETY: module_info and the words it borrows outlive the call.
    res.shader_module = unsafe { d.create_shader_module(&module_info, None) }?;
    let set_layouts = [descriptor_layout];
    // The fragment stage's source extent and present filter mode,
    // sixteen bytes every device carries (the push-constant floor
    // is 128).
    let push_ranges = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::FRAGMENT)
        .offset(0)
        .size(16)];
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

/// Create a scene's resources for a target at `extent` drawn through
/// `render_pass`, whose attachment formats the pipeline therefore
/// matches. The texture itself is RGBA8 whatever the target format is,
/// as guest textures arrive decoded that way.
#[allow(clippy::too_many_arguments)]
pub(crate) fn create_scene(
    device: &Device,
    extent: vk::Extent2D,
    render_pass: vk::RenderPass,
    vertices: &[SceneVertex],
    texture_width: u32,
    texture_height: u32,
    texture_rgba: &[u8],
    cached: Option<&ScenePipeline>,
) -> Result<SceneDraw, VulkanError> {
    check_scene(
        device,
        vertices,
        texture_width,
        texture_height,
        texture_rgba,
    )?;
    check_target_extent(device, extent.width, extent.height)?;
    let d = device.handle();
    let mut res = DrawResources::new(d);

    (res.texture_image, res.texture_memory, res.texture_view) = create_image(
        device,
        texture_width,
        texture_height,
        vk::Format::R8G8B8A8_UNORM,
        vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
        vk::ImageAspectFlags::COLOR,
    )?;
    let sampler = match cached {
        Some(cache) => cache.sampler,
        None => {
            res.sampler = create_sampler(d)?;
            res.sampler
        }
    };

    // Vertex buffer and texture staging, mapped once for
    // the scene's life so a retained present scene rewrites
    // them per frame with no map or unmap call.
    let packed = pack_vertices(vertices);
    (res.vertex_buffer, res.vertex_memory) = host_buffer(
        device,
        packed.len() as u64,
        vk::BufferUsageFlags::VERTEX_BUFFER,
    )?;
    // SAFETY: host-visible coherent memory sized for the
    // write, mapped by nothing else.
    res.vertex_mapped = unsafe {
        d.map_memory(
            res.vertex_memory,
            0,
            packed.len() as u64,
            vk::MemoryMapFlags::empty(),
        )
    }? as usize;
    write_mapped(res.vertex_mapped, &packed);
    (res.staging_buffer, res.staging_memory) = host_buffer(
        device,
        texture_rgba.len() as u64,
        vk::BufferUsageFlags::TRANSFER_SRC,
    )?;
    // SAFETY: as above.
    res.staging_mapped = unsafe {
        d.map_memory(
            res.staging_memory,
            0,
            texture_rgba.len() as u64,
            vk::MemoryMapFlags::empty(),
        )
    }? as usize;
    write_mapped(res.staging_mapped, texture_rgba);

    // Descriptors: binding 0 is the texture, binding 1 its sampler, as
    // in the WGSL. The layout itself comes from the cache when the
    // caller keeps one.
    let descriptor_layout = match cached {
        Some(cache) => cache.descriptor_layout,
        None => {
            res.descriptor_layout = create_descriptor_layout(d)?;
            res.descriptor_layout
        }
    };
    let pool_sizes = [
        vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::SAMPLED_IMAGE)
            .descriptor_count(1),
        vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::SAMPLER)
            .descriptor_count(1),
    ];
    let pool_info = vk::DescriptorPoolCreateInfo::default()
        .pool_sizes(&pool_sizes)
        .max_sets(1);
    // SAFETY: pool_info and its sizes outlive the call.
    res.descriptor_pool = unsafe { d.create_descriptor_pool(&pool_info, None) }?;
    let layouts = [descriptor_layout];
    let set_info = vk::DescriptorSetAllocateInfo::default()
        .descriptor_pool(res.descriptor_pool)
        .set_layouts(&layouts);
    // SAFETY: set_info outlives the call; the pool holds one such set.
    let descriptor_set = unsafe { d.allocate_descriptor_sets(&set_info) }?[0];
    let image_infos = [vk::DescriptorImageInfo::default()
        .sampler(sampler)
        .image_view(res.texture_view)
        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
    let writes = [
        vk::WriteDescriptorSet::default()
            .dst_set(descriptor_set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
            .image_info(&image_infos),
        vk::WriteDescriptorSet::default()
            .dst_set(descriptor_set)
            .dst_binding(1)
            .descriptor_type(vk::DescriptorType::SAMPLER)
            .image_info(&image_infos),
    ];
    // SAFETY: writes and the image info they borrow outlive the call, and
    // the set is not in use yet.
    unsafe { d.update_descriptor_sets(&writes, &[]) };

    // The pipeline comes from the cache when the caller keeps one;
    // only the per-frame texture, buffers and descriptor set above
    // are created per scene either way.
    let (pipeline, pipeline_layout) = match cached {
        Some(cache) => (cache.pipeline, cache.pipeline_layout),
        None => {
            create_textured_pipeline(
                d,
                extent,
                render_pass,
                descriptor_layout,
                true,
                &mut res,
            )?;
            (res.pipeline, res.pipeline_layout)
        }
    };

    let texture_view = res.texture_view;
    Ok(SceneDraw {
        res,
        pipeline,
        pipeline_layout,
        descriptor_set,
        vertex_count: vertices.len() as u32,
        vertex_capacity: packed.len(),
        texture_width,
        texture_height,
        bound_view: texture_view,
        sampler,
        submitted: false,
    })
}

impl SceneDraw {
    /// Whether this retained scene can present `vertices`
    /// sampling a `width`x`height` texture through `cache`
    /// without recreating anything: same pipeline and layout
    /// (so the descriptor set still names the cache's sampler
    /// under its layout), same texture extent, and room for
    /// the vertices.
    pub(crate) fn reusable(
        &self,
        cache: &ScenePipeline,
        vertices: usize,
        width: u32,
        height: u32,
    ) -> bool {
        self.pipeline == cache.pipeline
            && self.pipeline_layout == cache.pipeline_layout
            && self.texture_width == width
            && self.texture_height == height
            && vertices * VERTEX_STRIDE as usize <= self.vertex_capacity
    }

    /// Rewrite the vertices, and the staging texture when
    /// `texture_rgba` is given. The caller waited the fence
    /// of the last submission naming this scene, so nothing
    /// submitted reads either buffer while this runs.
    /// Whether this scene can present external images through
    /// `cache`: pipeline and vertex room only, as the sampled
    /// view is rewritten per present.
    pub(crate) fn reusable_external(&self, cache: &ScenePipeline, vertices: usize) -> bool {
        self.pipeline == cache.pipeline
            && self.pipeline_layout == cache.pipeline_layout
            && vertices * VERTEX_STRIDE as usize <= self.vertex_capacity
    }

    /// Point the descriptor at `view` (or back at the scene's
    /// own texture when it is that view). The caller waited
    /// the fence of the last submission naming this scene.
    pub(crate) fn bind_view(&mut self, view: vk::ImageView) {
        // Always rewrite: a destroyed view's handle value can be
        // recycled by the next final image, and equality would
        // leave the descriptor naming the destroyed view.
        let image_infos = [vk::DescriptorImageInfo::default()
            .sampler(self.sampler)
            .image_view(view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(self.descriptor_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .image_info(&image_infos),
            vk::WriteDescriptorSet::default()
                .dst_set(self.descriptor_set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .image_info(&image_infos),
        ];
        // SAFETY: writes outlive the call; the set is not in
        // use (fence waited by the caller).
        unsafe { self.res.device.update_descriptor_sets(&writes, &[]) };
        self.bound_view = view;
    }

    /// The scene's own texture view, to bind back after an
    /// external present.
    pub(crate) fn own_view(&self) -> vk::ImageView {
        self.res.texture_view
    }

    pub(crate) fn rewrite(&mut self, vertices: &[SceneVertex], texture_rgba: Option<&[u8]>) {
        write_mapped(self.res.vertex_mapped, &pack_vertices(vertices));
        self.vertex_count = vertices.len() as u32;
        if let Some(rgba) = texture_rgba {
            write_mapped(self.res.staging_mapped, rgba);
        }
    }

    /// Record the scene into `command`, which the caller has begun:
    /// upload the texture, then clear `framebuffer` to `clear_colour`
    /// (and far depth where `depth_clear` names a pass carrying a
    /// depth attachment) and draw the vertices through `render_pass`.
    /// `source` is the extent of the image the descriptor names -
    /// the scene's own texture, or an external final image whose
    /// extent the retained scene's dummy texture does not carry -
    /// pushed with `filter`, the present filter Settings named, for
    /// the present scaler. The caller ends the
    /// command buffer and owns submission; an offscreen caller
    /// records its copy-out after this, a presenting caller leaves
    /// the image ready to present through the pass's final layout.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record(
        &self,
        device: &Device,
        command: vk::CommandBuffer,
        render_pass: vk::RenderPass,
        framebuffer: vk::Framebuffer,
        extent: vk::Extent2D,
        clear_colour: [f32; 4],
        upload: bool,
        depth_clear: bool,
        source: (u32, u32),
        filter: vitars_platform::knobs::PresentFilter,
    ) {
        let d = device.handle();
        let texture_range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        // SAFETY: recording on the live command buffer; every resource named
        // outlives the submission through the scene and its target.
        unsafe {
            if upload {
                // The staging write was host-side; make it visible to the
                // transfer, and the texture ready to receive it.
                d.cmd_pipeline_barrier(
                    command,
                    vk::PipelineStageFlags::HOST,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[vk::ImageMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::HOST_WRITE)
                        .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                        .old_layout(vk::ImageLayout::UNDEFINED)
                        .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(self.res.texture_image)
                        .subresource_range(texture_range)],
                );
                d.cmd_copy_buffer_to_image(
                    command,
                    self.res.staging_buffer,
                    self.res.texture_image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &[vk::BufferImageCopy::default()
                        .image_subresource(vk::ImageSubresourceLayers {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            mip_level: 0,
                            base_array_layer: 0,
                            layer_count: 1,
                        })
                        .image_extent(vk::Extent3D {
                            width: self.texture_width,
                            height: self.texture_height,
                            depth: 1,
                        })],
                );
                // The upload must finish before the fragment stage samples it.
                d.cmd_pipeline_barrier(
                    command,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[vk::ImageMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                        .dst_access_mask(vk::AccessFlags::SHADER_READ)
                        .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                        .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(self.res.texture_image)
                        .subresource_range(texture_range)],
                );
            }
            // Without an upload the texture already rests in
            // shader-read-only layout holding this picture:
            // a retained frame re-presented pays no transfer.
            let clears = [
                vk::ClearValue {
                    color: vk::ClearColorValue {
                        float32: clear_colour,
                    },
                },
                vk::ClearValue {
                    depth_stencil: vk::ClearDepthStencilValue {
                        depth: 1.0,
                        stencil: 0,
                    },
                },
            ];
            // A colour-only pass names one clear; the depth
            // clear rides only where an attachment reads it.
            let clears = &clears[..if depth_clear { 2 } else { 1 }];
            let pass_begin = vk::RenderPassBeginInfo::default()
                .render_pass(render_pass)
                .framebuffer(framebuffer)
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent,
                })
                .clear_values(clears);
            d.cmd_begin_render_pass(command, &pass_begin, vk::SubpassContents::INLINE);
            d.cmd_bind_pipeline(command, vk::PipelineBindPoint::GRAPHICS, self.pipeline);
            d.cmd_bind_descriptor_sets(
                command,
                vk::PipelineBindPoint::GRAPHICS,
                self.pipeline_layout,
                0,
                &[self.descriptor_set],
                &[],
            );
            d.cmd_bind_vertex_buffers(command, 0, &[self.res.vertex_buffer], &[0]);
            d.cmd_push_constants(
                command,
                self.pipeline_layout,
                vk::ShaderStageFlags::FRAGMENT,
                0,
                &present_push(source, filter),
            );
            d.cmd_draw(command, self.vertex_count, 1, 0, 0);
            d.cmd_end_render_pass(command);
        }
    }

    /// Record presenting an external image that rests in
    /// transfer-source layout: transition it to shader-read,
    /// draw the quad sampling it (the descriptor already
    /// names its view), and transition it back, so its owner
    /// finds the resting layout it expects.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_image(
        &self,
        device: &Device,
        command: vk::CommandBuffer,
        render_pass: vk::RenderPass,
        framebuffer: vk::Framebuffer,
        extent: vk::Extent2D,
        clear_colour: [f32; 4],
        image: vk::Image,
        source: (u32, u32),
        filter: vitars_platform::knobs::PresentFilter,
    ) {
        let d = device.handle();
        let range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        let barrier = |old, new, src_access, dst_access| {
            vk::ImageMemoryBarrier::default()
                .src_access_mask(src_access)
                .dst_access_mask(dst_access)
                .old_layout(old)
                .new_layout(new)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(image)
                .subresource_range(range)
        };
        // SAFETY: recording on the live command buffer; the
        // image outlives the submission through its owner,
        // whose next use waits this present's fence.
        unsafe {
            d.cmd_pipeline_barrier(
                command,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[barrier(
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::AccessFlags::TRANSFER_READ,
                    vk::AccessFlags::SHADER_READ,
                )],
            );
        }
        self.record(
            device,
            command,
            render_pass,
            framebuffer,
            extent,
            clear_colour,
            false,
            false,
            source,
            filter,
        );
        // SAFETY: as above.
        unsafe {
            d.cmd_pipeline_barrier(
                command,
                vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[barrier(
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::AccessFlags::SHADER_READ,
                    vk::AccessFlags::TRANSFER_READ,
                )],
            );
        }
    }
}

/// The present quad's push constant: source extent, the present
/// filter's mode, and a cleared spare slot, matching the fragment
/// stage's `params`.
fn present_push(
    source: (u32, u32),
    filter: vitars_platform::knobs::PresentFilter,
) -> [u8; 16] {
    let mut push = [0u8; 16];
    for (i, v) in [source.0 as f32, source.1 as f32, filter.mode(), 0.0]
        .into_iter()
        .enumerate()
    {
        push[i * 4..i * 4 + 4].copy_from_slice(&v.to_ne_bytes());
    }
    push
}

/// Draw a textured scene over a `width`×`height` offscreen target and
/// read the pixels back, row-major, four bytes per texel. Vertices are
/// drawn in order as triangles from a vertex buffer, sampling the RGBA8
/// texture (sharp-bilinear, the default present filter, clamped)
/// through the fragment stage, against a
/// depth attachment cleared to far and tested less-than with writes on:
/// a nearer triangle drawn first keeps its texels against a farther one
/// drawn over it, which is the order a GXM scene's opaque draws rely on.
pub fn draw_textured_scene(
    device: &Device,
    width: u32,
    height: u32,
    vertices: &[SceneVertex],
    texture_width: u32,
    texture_height: u32,
    texture_rgba: &[u8],
) -> Result<Vec<u8>, VulkanError> {
    draw_textured_scene_format(
        device,
        width,
        height,
        vk::Format::R8G8B8A8_UNORM,
        vertices,
        texture_width,
        texture_height,
        texture_rgba,
        vitars_platform::knobs::PresentFilter::SharpBilinear,
    )
}

/// [`draw_textured_scene`] at a named present filter, so the pixel
/// tests can prove each mode without touching the process-wide knob
/// other tests read.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn draw_textured_scene_filtered(
    device: &Device,
    width: u32,
    height: u32,
    vertices: &[SceneVertex],
    texture_width: u32,
    texture_height: u32,
    texture_rgba: &[u8],
    filter: vitars_platform::knobs::PresentFilter,
) -> Result<Vec<u8>, VulkanError> {
    draw_textured_scene_format(
        device,
        width,
        height,
        vk::Format::R8G8B8A8_UNORM,
        vertices,
        texture_width,
        texture_height,
        texture_rgba,
        filter,
    )
}

/// The offscreen scene draw at a chosen colour format, so the pipeline
/// a swapchain format needs is proven on a host target before a surface
/// exists. Readback bytes are in the format's own channel order.
#[allow(clippy::too_many_arguments)]
fn draw_textured_scene_format(
    device: &Device,
    width: u32,
    height: u32,
    format: vk::Format,
    vertices: &[SceneVertex],
    texture_width: u32,
    texture_height: u32,
    texture_rgba: &[u8],
    filter: vitars_platform::knobs::PresentFilter,
) -> Result<Vec<u8>, VulkanError> {
    check_scene(
        device,
        vertices,
        texture_width,
        texture_height,
        texture_rgba,
    )?;
    check_target_extent(device, width, height)?;
    let (depth_format, depth_aspect) = device_depth_format(device)?;
    let d = device.handle();
    let mut res = DrawResources::new(d);

    // Colour and depth targets.
    (res.image, res.image_memory, res.image_view) = create_image(
        device,
        width,
        height,
        format,
        vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        vk::ImageAspectFlags::COLOR,
    )?;
    (res.depth_image, res.depth_memory, res.depth_view) = create_image(
        device,
        width,
        height,
        depth_format,
        vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
        depth_aspect,
    )?;

    // Readback buffer, one tightly packed row after another.
    let readback_size = u64::from(width)
        .checked_mul(u64::from(height))
        .and_then(|texels| texels.checked_mul(4))
        .ok_or(VulkanError::InvalidExtent)?;
    (res.readback_buffer, res.readback_memory) =
        host_buffer(device, readback_size, vk::BufferUsageFlags::TRANSFER_DST)?;

    // Render pass: clear colour and depth, draw, leave the colour image
    // ready to copy out. The depth contents are not read back.
    let attachments = [
        vk::AttachmentDescription::default()
            .format(format)
            .samples(vk::SampleCountFlags::TYPE_1)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
            .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .final_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL),
        vk::AttachmentDescription::default()
            .format(depth_format)
            .samples(vk::SampleCountFlags::TYPE_1)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::DONT_CARE)
            .stencil_load_op(vk::AttachmentLoadOp::CLEAR)
            .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .final_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
    ];
    let colour_refs = [vk::AttachmentReference::default()
        .attachment(0)
        .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
    let depth_ref = vk::AttachmentReference::default()
        .attachment(1)
        .layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
    let subpasses = [vk::SubpassDescription::default()
        .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
        .color_attachments(&colour_refs)
        .depth_stencil_attachment(&depth_ref)];
    // Entry: the clears and the depth test must not race anything before
    // the pass. Exit: the copy-out reads what the draw wrote, as in the
    // solid draw.
    let dependencies = [
        vk::SubpassDependency::default()
            .src_subpass(vk::SUBPASS_EXTERNAL)
            .dst_subpass(0)
            .src_stage_mask(
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                    | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                    | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
            )
            .dst_stage_mask(
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                    | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                    | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
            )
            .src_access_mask(
                vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                    | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
            )
            .dst_access_mask(
                vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                    | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
            ),
        vk::SubpassDependency::default()
            .src_subpass(0)
            .dst_subpass(vk::SUBPASS_EXTERNAL)
            .src_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
            .dst_stage_mask(vk::PipelineStageFlags::TRANSFER)
            .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
            .dst_access_mask(vk::AccessFlags::TRANSFER_READ),
    ];
    let pass_info = vk::RenderPassCreateInfo::default()
        .attachments(&attachments)
        .subpasses(&subpasses)
        .dependencies(&dependencies);
    // SAFETY: pass_info and everything it borrows outlive the call.
    res.render_pass = unsafe { d.create_render_pass(&pass_info, None) }?;
    let views = [res.image_view, res.depth_view];
    let framebuffer_info = vk::FramebufferCreateInfo::default()
        .render_pass(res.render_pass)
        .attachments(&views)
        .width(width)
        .height(height)
        .layers(1);
    // SAFETY: framebuffer_info outlives the call and names the live views.
    res.framebuffer = unsafe { d.create_framebuffer(&framebuffer_info, None) }?;

    let extent = vk::Extent2D { width, height };
    let mut scene = create_scene(
        device,
        extent,
        res.render_pass,
        vertices,
        texture_width,
        texture_height,
        texture_rgba,
        None,
    )?;

    // Record the scene, then copy the target out.
    let family = device
        .candidate()
        .graphics_family
        .expect("selection only picks a graphics family");
    let pool_info = vk::CommandPoolCreateInfo::default().queue_family_index(family);
    // SAFETY: pool_info outlives the call.
    res.command_pool = unsafe { d.create_command_pool(&pool_info, None) }?;
    let command_info = vk::CommandBufferAllocateInfo::default()
        .command_pool(res.command_pool)
        .level(vk::CommandBufferLevel::PRIMARY)
        .command_buffer_count(1);
    // SAFETY: command_info outlives the call.
    let command = unsafe { d.allocate_command_buffers(&command_info) }?[0];
    let begin_info =
        vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
    // SAFETY: the command buffer was just allocated and is not recording.
    unsafe { d.begin_command_buffer(command, &begin_info) }?;
    scene.record(
        device,
        command,
        res.render_pass,
        res.framebuffer,
        extent,
        [0.0, 0.0, 0.0, 0.0],
        true,
        true,
        (texture_width, texture_height),
        filter,
    );
    // SAFETY: recording continues on the live command buffer; the target
    // outlives the submission through the scene and its target.
    unsafe {
        d.cmd_copy_image_to_buffer(
            command,
            res.image,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            res.readback_buffer,
            &[vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_extent(vk::Extent3D {
                    width,
                    height,
                    depth: 1,
                })],
        );
        d.end_command_buffer(command)?;
    }
    scene.submitted = true;
    let pixels = submit_and_readback(device, &mut res, command, readback_size);
    if pixels.is_ok() {
        // The fence wait inside proved the submission finished.
        scene.submitted = false;
    }
    pixels
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_solid_wgsl_translates_to_spirv() {
        let words = wgsl_to_spirv(SOLID_WGSL).expect("solid WGSL translates");
        // SPIR-V magic, then a version word: the module a driver would get.
        assert_eq!(words.first(), Some(&0x0723_0203));
        assert!(
            words.len() > 20,
            "a real module, not a stub: {} words",
            words.len()
        );
    }

    #[test]
    fn dual_source_wgsl_carries_the_index_decoration() {
        // The second blend source is SPIR-V `Index 1` on the
        // location-0 output; without it the driver blends the
        // wrong term however the pipeline is spelled.
        let words = wgsl_to_spirv(
            "enable dual_source_blending;\n\
             struct Out { @location(0) @blend_src(0) g: vec4<f32>, \
                          @location(0) @blend_src(1) f: vec4<f32> }\n\
             @vertex fn vs_main() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }\n\
             @fragment fn fs_main() -> Out { return Out(vec4<f32>(1.0), vec4<f32>(0.5)); }",
        )
        .expect("dual-source WGSL translates");
        // OpDecorate (71), decoration Index (32), value 1.
        assert!(
            words.windows(4).any(|w| w[0] >> 16 == 4 && w[0] & 0xffff == 71 && w[2] == 32 && w[3] == 1),
            "no Index 1 decoration in {words:x?}"
        );
    }

    #[test]
    fn f16_wgsl_carries_the_float16_capability() {
        // The native narrowing arm is only usable if the
        // module the driver gets declares Float16; without
        // the capability the feature enablement is inert.
        let words = wgsl_to_spirv(
            "enable f16;\n\
             @vertex fn vs_main() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }\n\
             @fragment fn fs_main(@location(0) v: f32) -> @location(0) vec4<f32> { \
                 return vec4<f32>(f32(f16(v))); }",
        )
        .expect("f16 WGSL translates");
        // OpCapability (17), capability Float16 (9).
        assert!(
            words.windows(2).any(|w| w[0] >> 16 == 2 && w[0] & 0xffff == 17 && w[1] == 9),
            "no Float16 capability in {words:x?}"
        );
    }

    #[test]
    fn a_guest_loop_carries_no_iteration_counter() {
        // Naga's default loop bounding wraps the loop in
        // a 64-bit counter checked every iteration: an
        // OpIEqual (170) of the counter halves against
        // zero, an OpAll (155) over them, and the
        // decrement store. The guest loop below compares
        // nothing for equality, so either opcode in its
        // module is the counter. The loop itself must
        // survive: OpLoopMerge (246) stays.
        let words = wgsl_to_spirv(
            "@group(0) @binding(0) var<uniform> n: u32;\n\
             @vertex fn vs_main() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }\n\
             @fragment fn fs_main(@location(0) v: f32) -> @location(0) vec4<f32> { \
                 var acc = v; var k = 0u; \
                 loop { if (k >= n) { break; } acc = acc * 1.0001 + v; k += 1u; } \
                 return vec4<f32>(acc); }",
        )
        .expect("loop WGSL translates");
        let mut ops = Vec::new();
        let mut at = 5;
        while at < words.len() {
            ops.push(words[at] & 0xffff);
            at += ((words[at] >> 16).max(1)) as usize;
        }
        assert!(ops.contains(&246), "the loop itself is gone: {ops:?}");
        assert!(
            !ops.contains(&155) && !ops.contains(&170),
            "a loop-bound counter rides every iteration: {ops:?}"
        );
    }

    #[test]
    fn broken_wgsl_is_refused_with_its_reason() {
        match wgsl_to_spirv("@fragment fn fs_main() -> @location(0) vec4<f32> { nope }") {
            Err(VulkanError::Shader(why)) => assert!(!why.is_empty()),
            other => panic!("expected the shader refused, got {other:?}"),
        }
    }

    #[test]
    fn memory_type_must_be_usable_and_carry_every_wanted_property() {
        let offered = [
            vk::MemoryType {
                property_flags: vk::MemoryPropertyFlags::DEVICE_LOCAL,
                heap_index: 0,
            },
            vk::MemoryType {
                property_flags: vk::MemoryPropertyFlags::HOST_VISIBLE,
                heap_index: 1,
            },
            vk::MemoryType {
                property_flags: vk::MemoryPropertyFlags::HOST_VISIBLE
                    | vk::MemoryPropertyFlags::HOST_COHERENT,
                heap_index: 1,
            },
        ];
        let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        assert_eq!(choose_memory_type(0b111, host, &offered), Some(2));
        // Type 2 not usable for this resource: no fallback to type 1,
        // which lacks coherence.
        assert_eq!(choose_memory_type(0b011, host, &offered), None);
        assert_eq!(
            choose_memory_type(0b111, vk::MemoryPropertyFlags::DEVICE_LOCAL, &offered),
            Some(0)
        );
        // A cached coherent type listed after the uncached one
        // wins for a host allocation; device-local breaks the
        // tie between two cached types.
        let offered = [
            vk::MemoryType {
                property_flags: host,
                heap_index: 1,
            },
            vk::MemoryType {
                property_flags: host | vk::MemoryPropertyFlags::HOST_CACHED,
                heap_index: 1,
            },
            vk::MemoryType {
                property_flags: host
                    | vk::MemoryPropertyFlags::HOST_CACHED
                    | vk::MemoryPropertyFlags::DEVICE_LOCAL,
                heap_index: 0,
            },
        ];
        assert_eq!(choose_memory_type(0b111, host, &offered), Some(2));
        assert_eq!(choose_memory_type(0b011, host, &offered), Some(1));
        // A tie keeps the earliest type, and a device-local
        // ask scores nothing, so it too keeps first-match.
        let tied = [
            vk::MemoryType {
                property_flags: vk::MemoryPropertyFlags::DEVICE_LOCAL,
                heap_index: 0,
            },
            vk::MemoryType {
                property_flags: vk::MemoryPropertyFlags::DEVICE_LOCAL
                    | vk::MemoryPropertyFlags::HOST_VISIBLE,
                heap_index: 0,
            },
        ];
        assert_eq!(
            choose_memory_type(0b11, vk::MemoryPropertyFlags::DEVICE_LOCAL, &tied),
            Some(0)
        );
    }

    /// The real loader, where the host has one: the drawn colour must come
    /// back in every texel, proving pipeline, uniform, submission and
    /// readback together. Hosts without Vulkan skip, like the probe tests.
    #[test]
    fn the_host_draws_a_solid_colour_and_reads_it_back() {
        match Device::open() {
            Ok(device) => {
                let pixels = draw_solid_colour(&device, 8, 4, [1.0, 0.5, 0.0, 1.0])
                    .expect("solid draw on the host device");
                assert_eq!(pixels.len(), 8 * 4 * 4);
                for texel in pixels.chunks_exact(4) {
                    assert_eq!(texel, [255, 128, 0, 255], "every texel drawn");
                }
                match draw_solid_colour(&device, 0, 4, [0.0; 4]) {
                    Err(VulkanError::InvalidExtent) => {}
                    other => panic!("expected a zero extent refused, got {other:?}"),
                }
            }
            Err(VulkanError::LoaderUnavailable(why)) => {
                eprintln!("no usable Vulkan on this host - skipping: {why}");
            }
            Err(VulkanError::NoGraphicsDevice) => {
                eprintln!("Vulkan present but no graphics device - skipping");
            }
            Err(other) => panic!("Vulkan device open failed: {other}"),
        }
    }

    fn vertex(x: f32, y: f32, z: f32, u: f32) -> SceneVertex {
        SceneVertex {
            position: [x, y, z],
            uv: [u, 0.5],
        }
    }

    #[test]
    fn the_textured_wgsl_translates_to_spirv() {
        let words = wgsl_to_spirv(TEXTURED_WGSL).expect("textured WGSL translates");
        assert_eq!(words.first(), Some(&0x0723_0203));
        assert!(words.len() > 20, "a real module: {} words", words.len());
        // The direct shaders are authored in Vulkan clip space,
        // so translation must not negate position y for WebGPU:
        // an OpFNegate (127) in the vertex function is that
        // flip, which double-flipped guest scenes against
        // their own clip fixup. The fragment present filters
        // negate legitimately, so the ban is vertex-scoped:
        // find the vertex entry point's function id, then walk
        // that function alone.
        let mut vertex_fn = None;
        let mut at = 5;
        while at < words.len() {
            let (op, len) = (words[at] & 0xffff, (words[at] >> 16).max(1) as usize);
            if op == 15 && words[at + 1] == 0 {
                vertex_fn = Some(words[at + 2]);
            }
            at += len;
        }
        let vertex_fn = vertex_fn.expect("a vertex entry point");
        let mut in_vertex = false;
        let mut at = 5;
        while at < words.len() {
            let (op, len) = (words[at] & 0xffff, (words[at] >> 16).max(1) as usize);
            match op {
                // OpFunction: result id is the third word.
                54 => in_vertex = words[at + 2] == vertex_fn,
                56 => in_vertex = false,
                127 if in_vertex => panic!("no OpFNegate epilogue in the vertex function"),
                _ => {}
            }
            at += len;
        }
    }

    #[test]
    fn the_textured_spirv_is_translated_once_and_shared() {
        let first = textured_spirv().expect("textured WGSL translates");
        let second = textured_spirv().expect("cached translation");
        assert_eq!(first.first(), Some(&0x0723_0203));
        assert!(std::ptr::eq(first, second), "the same cached words");
    }

    #[test]
    fn a_cached_pipeline_matches_only_its_extent_and_render_pass() {
        use ash::vk::Handle;
        let extent = vk::Extent2D {
            width: 960,
            height: 544,
        };
        let pass = vk::RenderPass::from_raw(7);
        assert!(pipeline_matches(extent, pass, extent, pass));
        assert!(!pipeline_matches(
            extent,
            pass,
            vk::Extent2D {
                width: 544,
                height: 960
            },
            pass
        ));
        assert!(!pipeline_matches(
            extent,
            pass,
            extent,
            vk::RenderPass::from_raw(8)
        ));
    }

    #[test]
    fn vertices_pack_position_then_uv_at_the_pipeline_stride() {
        let packed = pack_vertices(&[vertex(1.0, -2.0, 0.25, 0.75)]);
        assert_eq!(packed.len(), VERTEX_STRIDE as usize);
        let word = |offset: usize| {
            f32::from_ne_bytes(packed[offset..offset + 4].try_into().expect("four bytes"))
        };
        assert_eq!([word(0), word(4), word(8)], [1.0, -2.0, 0.25]);
        assert_eq!([word(12), word(16)], [0.75, 0.5]);
    }

    #[test]
    fn a_scene_with_no_whole_triangle_or_a_short_texture_is_refused() {
        let tri = [vertex(0.0, 0.0, 0.5, 0.0); 3];
        assert!(validate_scene(&tri, 1, 1, &[0, 0, 0, 255]).is_ok());
        assert!(validate_scene(&[], 1, 1, &[0, 0, 0, 255]).is_err());
        assert!(validate_scene(&tri[..2], 1, 1, &[0, 0, 0, 255]).is_err());
        assert!(validate_scene(&tri, 2, 1, &[0, 0, 0, 255]).is_err());
        assert!(validate_scene(&tri, 0, 1, &[]).is_err());
        let mut bent = tri;
        bent[1].position[0] = f32::NAN;
        assert!(validate_scene(&bent, 1, 1, &[0, 0, 0, 255]).is_err());
    }

    #[test]
    fn depth_format_prefers_float_and_needs_attachment_support() {
        let attach = vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT;
        let sampled = vk::FormatFeatureFlags::SAMPLED_IMAGE;
        assert_eq!(
            choose_depth_format(&[
                (vk::Format::D32_SFLOAT, attach),
                (vk::Format::D16_UNORM, attach),
            ]),
            Some(vk::Format::D32_SFLOAT)
        );
        assert_eq!(
            choose_depth_format(&[
                (vk::Format::D32_SFLOAT, sampled),
                (vk::Format::D24_UNORM_S8_UINT, attach),
            ]),
            Some(vk::Format::D24_UNORM_S8_UINT)
        );
        assert_eq!(
            choose_depth_format(&[(vk::Format::D32_SFLOAT, sampled)]),
            None
        );
    }

    /// The real loader, where the host has one: a near red quad drawn
    /// first must keep the left half against a far green triangle drawn
    /// over it, proving the vertex buffer, the sampled texture and the
    /// depth test together. Hosts without Vulkan skip.
    #[test]
    fn the_host_draws_a_textured_scene_with_depth() {
        match Device::open() {
            Ok(device) => {
                // Left half, near, sampling the red texel; then a far
                // fullscreen triangle sampling the green texel.
                let near = [
                    vertex(-1.0, -1.0, 0.25, 0.25),
                    vertex(0.0, -1.0, 0.25, 0.25),
                    vertex(-1.0, 1.0, 0.25, 0.25),
                    vertex(0.0, -1.0, 0.25, 0.25),
                    vertex(0.0, 1.0, 0.25, 0.25),
                    vertex(-1.0, 1.0, 0.25, 0.25),
                ];
                let far = [
                    vertex(-1.0, -1.0, 0.75, 0.75),
                    vertex(3.0, -1.0, 0.75, 0.75),
                    vertex(-1.0, 3.0, 0.75, 0.75),
                ];
                let vertices: Vec<SceneVertex> = near.into_iter().chain(far).collect();
                let texture = [255, 0, 0, 255, 0, 255, 0, 255];
                let pixels = draw_textured_scene(&device, 8, 4, &vertices, 2, 1, &texture)
                    .expect("textured scene on the host device");
                assert_eq!(pixels.len(), 8 * 4 * 4);
                for (index, texel) in pixels.chunks_exact(4).enumerate() {
                    let expected: [u8; 4] = if index % 8 < 4 {
                        [255, 0, 0, 255]
                    } else {
                        [0, 255, 0, 255]
                    };
                    assert_eq!(texel, expected, "texel {index}");
                }
            }
            Err(VulkanError::LoaderUnavailable(why)) => {
                eprintln!("no usable Vulkan on this host - skipping: {why}");
            }
            Err(VulkanError::NoGraphicsDevice) => {
                eprintln!("Vulkan present but no graphics device - skipping");
            }
            Err(other) => panic!("Vulkan device open failed: {other}"),
        }
    }

    /// The present scaler is sharp-bilinear: a 2x1 black/white
    /// picture scaled to 7 or 8 output pixels keeps every
    /// interior pixel pure, blending across the source seam
    /// over at most one output pixel, where plain bilinear
    /// spreads the blend over several. The same holds with
    /// the quad turned a quarter turn (1x7 and 1x8), as a
    /// rotated swapchain presents it. Hosts without Vulkan
    /// skip.
    #[test]
    fn the_host_present_scaler_blends_only_at_the_seam() {
        match Device::open() {
            Ok(device) => {
                let quad = |turned: bool| {
                    let corners = [
                        (-1.0, -1.0, 0.0, 0.0),
                        (1.0, -1.0, 1.0, 0.0),
                        (-1.0, 1.0, 0.0, 1.0),
                        (1.0, -1.0, 1.0, 0.0),
                        (1.0, 1.0, 1.0, 1.0),
                        (-1.0, 1.0, 0.0, 1.0),
                    ];
                    corners.map(|(x, y, u, v)| SceneVertex {
                        position: [x, y, 0.5],
                        // Turned: u runs down the screen and v
                        // across it, as the inverse presentation
                        // transform leaves a quarter-turned quad.
                        uv: if turned { [v, u] } else { [u, v] },
                    })
                };
                let texture = [0, 0, 0, 255, 255, 255, 255, 255];
                for turned in [false, true] {
                    for size in [7, 8] {
                        let (width, height) = if turned { (1, size) } else { (size, 1) };
                        let pixels = draw_textured_scene(
                            &device,
                            width,
                            height,
                            &quad(turned),
                            2,
                            1,
                            &texture,
                        )
                        .expect("present scaler scene on the host device");
                        let values: Vec<u8> = pixels
                            .chunks_exact(4)
                            .map(|texel| {
                                assert_eq!(
                                    [texel[1], texel[2], texel[3]],
                                    [texel[0], texel[0], 255],
                                    "grey opaque texel"
                                );
                                texel[0]
                            })
                            .collect();
                        assert_eq!(values.len(), size as usize);
                        assert_eq!(values.first(), Some(&0), "black interior: {values:?}");
                        assert_eq!(values.last(), Some(&255), "white interior: {values:?}");
                        assert!(
                            values.windows(2).all(|pair| pair[0] <= pair[1]),
                            "one black-to-white transition: {values:?}"
                        );
                        let blended =
                            values.iter().filter(|value| **value != 0 && **value != 255).count();
                        assert!(
                            blended <= 1,
                            "at most one blended seam pixel, turned {turned} size {size}: {values:?}"
                        );
                    }
                }
            }
            Err(VulkanError::LoaderUnavailable(why)) => {
                eprintln!("no usable Vulkan on this host - skipping: {why}");
            }
            Err(VulkanError::NoGraphicsDevice) => {
                eprintln!("Vulkan present but no graphics device - skipping");
            }
            Err(other) => panic!("Vulkan device open failed: {other}"),
        }
    }

    #[test]
    fn the_present_push_carries_the_filter_mode() {
        use vitars_platform::knobs::PresentFilter;
        for (filter, mode) in [
            (PresentFilter::SharpBilinear, 0.0f32),
            (PresentFilter::Bilinear, 1.0),
            (PresentFilter::Nearest, 2.0),
            (PresentFilter::Fxaa, 3.0),
            (PresentFilter::Fsr, 4.0),
        ] {
            let push = present_push((960, 544), filter);
            let slot = |i: usize| f32::from_ne_bytes(push[i * 4..i * 4 + 4].try_into().unwrap());
            assert_eq!([slot(0), slot(1)], [960.0, 544.0], "{filter:?} source");
            assert_eq!(slot(2), mode, "{filter:?} mode slot");
            assert_eq!(slot(3), 0.0, "{filter:?} spare slot stays clear");
        }
        // The shader the pipeline builds branches on that slot.
        assert!(TEXTURED_WGSL.contains("params.z > 3.5"), "fsr branch");
        assert!(TEXTURED_WGSL.contains("params.z > 2.5"), "fxaa branch");
        assert!(TEXTURED_WGSL.contains("params.z > 1.5"), "nearest branch");
        assert!(TEXTURED_WGSL.contains("params.z > 0.5"), "bilinear branch");
    }

    /// Each present filter on the host device (lavapipe on the work
    /// host): a 2x1 black/white picture scaled to 7 output pixels,
    /// flat and quarter-turned. Nearest is pure texels with the step
    /// at the seam pixel, sharp bilinear blends only that one seam
    /// pixel, and plain bilinear spreads the blend over several.
    /// Hosts without Vulkan skip.
    #[test]
    fn each_present_filter_scales_the_present_quad_its_own_way() {
        use vitars_platform::knobs::PresentFilter;
        match Device::open() {
            Ok(device) => {
                let quad = |turned: bool| {
                    let corners = [
                        (-1.0, -1.0, 0.0, 0.0),
                        (1.0, -1.0, 1.0, 0.0),
                        (-1.0, 1.0, 0.0, 1.0),
                        (1.0, -1.0, 1.0, 0.0),
                        (1.0, 1.0, 1.0, 1.0),
                        (-1.0, 1.0, 0.0, 1.0),
                    ];
                    corners.map(|(x, y, u, v)| SceneVertex {
                        position: [x, y, 0.5],
                        uv: if turned { [v, u] } else { [u, v] },
                    })
                };
                let texture = [0, 0, 0, 255, 255, 255, 255, 255];
                let scale = |filter: PresentFilter, turned: bool| -> Vec<u8> {
                    let (width, height) = if turned { (1, 7) } else { (7, 1) };
                    let pixels = draw_textured_scene_filtered(
                        &device,
                        width,
                        height,
                        &quad(turned),
                        2,
                        1,
                        &texture,
                        filter,
                    )
                    .expect("present filter scene on the host device");
                    pixels
                        .chunks_exact(4)
                        .map(|texel| {
                            assert_eq!(
                                [texel[1], texel[2], texel[3]],
                                [texel[0], texel[0], 255],
                                "grey opaque texel"
                            );
                            texel[0]
                        })
                        .collect()
                };
                for turned in [false, true] {
                    assert_eq!(
                        scale(PresentFilter::Nearest, turned),
                        [0, 0, 0, 255, 255, 255, 255],
                        "nearest: pure texels, the step at the seam pixel, turned {turned}"
                    );
                    let sharp = scale(PresentFilter::SharpBilinear, turned);
                    assert_eq!(&sharp[..3], [0, 0, 0], "sharp interior black: {sharp:?}");
                    assert_eq!(&sharp[4..], [255, 255, 255], "sharp interior white: {sharp:?}");
                    assert!(
                        (120..=136).contains(&sharp[3]),
                        "sharp blends only the seam pixel, near half, turned {turned}: {sharp:?}"
                    );
                    let bilinear = scale(PresentFilter::Bilinear, turned);
                    let blended = bilinear
                        .iter()
                        .filter(|value| **value != 0 && **value != 255)
                        .count();
                    assert!(
                        blended >= 3,
                        "bilinear spreads the blend over several pixels, turned {turned}: {bilinear:?}"
                    );
                    assert!(
                        bilinear.windows(2).all(|pair| pair[0] <= pair[1]),
                        "one black-to-white transition, turned {turned}: {bilinear:?}"
                    );
                }
            }
            Err(VulkanError::LoaderUnavailable(why)) => {
                eprintln!("no usable Vulkan on this host - skipping: {why}");
            }
            Err(VulkanError::NoGraphicsDevice) => {
                eprintln!("Vulkan present but no graphics device - skipping");
            }
            Err(other) => panic!("Vulkan device open failed: {other}"),
        }
    }

    /// FXAA and FSR on the host device (lavapipe on the work
    /// host): a diagonal staircase gains intermediate texels
    /// under both where nearest steps, FSR keeps a step edge
    /// sharper than bilinear, and a flat picture comes back
    /// exact under both. Hosts without Vulkan skip.
    #[test]
    fn fxaa_and_fsr_filter_the_present_quad() {
        use vitars_platform::knobs::PresentFilter;
        let device = match Device::open() {
            Ok(device) => device,
            Err(VulkanError::LoaderUnavailable(why)) => {
                eprintln!("no usable Vulkan on this host - skipping: {why}");
                return;
            }
            Err(VulkanError::NoGraphicsDevice) => {
                eprintln!("Vulkan present but no graphics device - skipping");
                return;
            }
            Err(other) => panic!("Vulkan device open failed: {other}"),
        };
        let quad = [
            (-1.0, -1.0, 0.0, 0.0),
            (1.0, -1.0, 1.0, 0.0),
            (-1.0, 1.0, 0.0, 1.0),
            (1.0, -1.0, 1.0, 0.0),
            (1.0, 1.0, 1.0, 1.0),
            (-1.0, 1.0, 0.0, 1.0),
        ]
        .map(|(x, y, u, v)| SceneVertex {
            position: [x, y, 0.5],
            uv: [u, v],
        });
        let grey = |pixels: &[u8]| -> Vec<u8> {
            pixels
                .chunks_exact(4)
                .map(|texel| {
                    assert_eq!(
                        [texel[1], texel[2], texel[3]],
                        [texel[0], texel[0], 255],
                        "grey opaque texel"
                    );
                    texel[0]
                })
                .collect()
        };
        // An 8x8 diagonal half-plane scaled to 32x32.
        let mut diagonal = Vec::new();
        for y in 0..8 {
            for x in 0..8 {
                let v = if x > y { 255 } else { 0 };
                diagonal.extend_from_slice(&[v, v, v, 255]);
            }
        }
        let scale = |filter: PresentFilter, texture: &[u8], tw: u32, th: u32, w: u32, h: u32| {
            grey(
                &draw_textured_scene_filtered(&device, w, h, &quad, tw, th, texture, filter)
                    .expect("present filter scene on the host device"),
            )
        };
        let intermediate = |values: &[u8]| {
            values.iter().filter(|v| **v != 0 && **v != 255).count()
        };
        let nearest = scale(PresentFilter::Nearest, &diagonal, 8, 8, 32, 32);
        assert_eq!(intermediate(&nearest), 0, "nearest steps: {nearest:?}");
        for filter in [PresentFilter::Fxaa, PresentFilter::Fsr] {
            let values = scale(filter, &diagonal, 8, 8, 32, 32);
            assert!(
                intermediate(&values) >= 16,
                "{filter:?} smooths the diagonal staircase: {} intermediate texels",
                intermediate(&values)
            );
            assert!(values.contains(&0), "{filter:?} keeps black");
            assert!(values.contains(&255), "{filter:?} keeps white");
        }
        // A flat picture is exact under both filters.
        let flat = [128u8, 128, 128, 255].repeat(16);
        for filter in [PresentFilter::Fxaa, PresentFilter::Fsr] {
            let values = scale(filter, &flat, 4, 4, 16, 16);
            assert!(
                values.iter().all(|v| *v == 128),
                "{filter:?} flat picture exact: {values:?}"
            );
        }
        // A 2x1 step scaled to 7: FSR's transition is no wider
        // than bilinear's and its seam neighbours sit closer to
        // the extremes.
        let step = [0, 0, 0, 255, 255, 255, 255, 255];
        let bilinear = scale(PresentFilter::Bilinear, &step, 2, 1, 7, 1);
        let fsr = scale(PresentFilter::Fsr, &step, 2, 1, 7, 1);
        assert!(
            fsr.windows(2).all(|pair| pair[0] <= pair[1]),
            "fsr one transition: {fsr:?}"
        );
        assert!(
            intermediate(&fsr) <= intermediate(&bilinear),
            "fsr transition no wider than bilinear: fsr {fsr:?} bilinear {bilinear:?}"
        );
        assert!(
            fsr[2] <= bilinear[2] && fsr[4] >= bilinear[4],
            "fsr seam neighbours closer to the extremes: fsr {fsr:?} bilinear {bilinear:?}"
        );
    }

    /// Two scenes through one cached pipeline bind the very same
    /// pipeline and own none of it: dropping a scene must not destroy
    /// what the next present still draws through. Hosts without
    /// Vulkan skip.
    #[test]
    fn the_host_reuses_one_cached_pipeline_across_scenes() {
        match Device::open() {
            Ok(device) => {
                let (depth_format, _) = device_depth_format(&device).expect("a depth format");
                let attachments = [
                    vk::AttachmentDescription::default()
                        .format(vk::Format::R8G8B8A8_UNORM)
                        .samples(vk::SampleCountFlags::TYPE_1)
                        .load_op(vk::AttachmentLoadOp::CLEAR)
                        .store_op(vk::AttachmentStoreOp::STORE)
                        .initial_layout(vk::ImageLayout::UNDEFINED)
                        .final_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL),
                    vk::AttachmentDescription::default()
                        .format(depth_format)
                        .samples(vk::SampleCountFlags::TYPE_1)
                        .load_op(vk::AttachmentLoadOp::CLEAR)
                        .store_op(vk::AttachmentStoreOp::DONT_CARE)
                        .initial_layout(vk::ImageLayout::UNDEFINED)
                        .final_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
                ];
                let colour_refs = [vk::AttachmentReference::default()
                    .attachment(0)
                    .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
                let depth_ref = vk::AttachmentReference::default()
                    .attachment(1)
                    .layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
                let subpasses = [vk::SubpassDescription::default()
                    .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
                    .color_attachments(&colour_refs)
                    .depth_stencil_attachment(&depth_ref)];
                let pass_info = vk::RenderPassCreateInfo::default()
                    .attachments(&attachments)
                    .subpasses(&subpasses);
                let d = device.handle();
                // SAFETY: pass_info and everything it borrows outlive
                // the call; the pass is destroyed below, after the
                // cache built against it.
                let render_pass =
                    unsafe { d.create_render_pass(&pass_info, None) }.expect("render pass");
                let extent = vk::Extent2D {
                    width: 8,
                    height: 4,
                };
                let cache =
                    create_scene_pipeline(&device, extent, render_pass).expect("cached pipeline");
                assert!(cache.matches(extent, render_pass));
                let vertices = [
                    vertex(-1.0, -1.0, 0.5, 0.25),
                    vertex(3.0, -1.0, 0.5, 0.25),
                    vertex(-1.0, 3.0, 0.5, 0.25),
                ];
                let texture = [255, 0, 0, 255];
                for _ in 0..2 {
                    let scene = create_scene(
                        &device,
                        extent,
                        render_pass,
                        &vertices,
                        1,
                        1,
                        &texture,
                        Some(&cache),
                    )
                    .expect("scene through the cache");
                    assert_eq!(scene.pipeline, cache.pipeline);
                    assert_eq!(scene.pipeline_layout, cache.pipeline_layout);
                    assert_eq!(scene.res.pipeline, vk::Pipeline::null());
                    assert_eq!(scene.res.sampler, vk::Sampler::null());
                    assert_eq!(scene.res.descriptor_layout, vk::DescriptorSetLayout::null());
                    drop(scene);
                }
                drop(cache);
                // SAFETY: nothing was submitted, and the cache built
                // against this pass is gone above.
                unsafe { d.destroy_render_pass(render_pass, None) };
            }
            Err(VulkanError::LoaderUnavailable(why)) => {
                eprintln!("no usable Vulkan on this host - skipping: {why}");
            }
            Err(VulkanError::NoGraphicsDevice) => {
                eprintln!("Vulkan present but no graphics device - skipping");
            }
            Err(other) => panic!("Vulkan device open failed: {other}"),
        }
    }

    /// The present quad through a colour-only pass, as the
    /// swapchain now spells it: cached depthless pipeline, one
    /// clear, exact texels read back. A depth attachment beside
    /// it cleared and tested a panel of depth nothing read.
    /// Hosts without Vulkan skip.
    #[test]
    fn the_host_presents_the_quad_through_a_colour_only_pass() {
        match Device::open() {
            Ok(device) => {
                let (width, height) = (8u32, 4u32);
                let extent = vk::Extent2D { width, height };
                let d = device.handle();
                let mut res = DrawResources::new(d);
                (res.image, res.image_memory, res.image_view) = create_image(
                    &device,
                    width,
                    height,
                    vk::Format::R8G8B8A8_UNORM,
                    vk::ImageUsageFlags::COLOR_ATTACHMENT
                        | vk::ImageUsageFlags::TRANSFER_SRC,
                    vk::ImageAspectFlags::COLOR,
                )
                .expect("colour target");
                let readback_size = u64::from(width * height * 4);
                (res.readback_buffer, res.readback_memory) =
                    host_buffer(&device, readback_size, vk::BufferUsageFlags::TRANSFER_DST)
                        .expect("readback buffer");
                let attachments = [vk::AttachmentDescription::default()
                    .format(vk::Format::R8G8B8A8_UNORM)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .initial_layout(vk::ImageLayout::UNDEFINED)
                    .final_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)];
                let colour_refs = [vk::AttachmentReference::default()
                    .attachment(0)
                    .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
                let subpasses = [vk::SubpassDescription::default()
                    .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
                    .color_attachments(&colour_refs)];
                let dependencies = [vk::SubpassDependency::default()
                    .src_subpass(0)
                    .dst_subpass(vk::SUBPASS_EXTERNAL)
                    .src_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
                    .dst_stage_mask(vk::PipelineStageFlags::TRANSFER)
                    .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
                    .dst_access_mask(vk::AccessFlags::TRANSFER_READ)];
                let pass_info = vk::RenderPassCreateInfo::default()
                    .attachments(&attachments)
                    .subpasses(&subpasses)
                    .dependencies(&dependencies);
                // SAFETY: pass_info and everything it borrows
                // outlive the call; res owns the pass.
                res.render_pass =
                    unsafe { d.create_render_pass(&pass_info, None) }.expect("render pass");
                let views = [res.image_view];
                let framebuffer_info = vk::FramebufferCreateInfo::default()
                    .render_pass(res.render_pass)
                    .attachments(&views)
                    .width(width)
                    .height(height)
                    .layers(1);
                // SAFETY: framebuffer_info outlives the call and
                // names the live colour view alone.
                res.framebuffer =
                    unsafe { d.create_framebuffer(&framebuffer_info, None) }
                        .expect("framebuffer");
                let cache = create_scene_pipeline(&device, extent, res.render_pass)
                    .expect("present pipeline");
                // Left half red, right half green, one quad.
                let corners = [
                    (-1.0, -1.0, 0.0, 0.0),
                    (1.0, -1.0, 1.0, 0.0),
                    (-1.0, 1.0, 0.0, 1.0),
                    (1.0, -1.0, 1.0, 0.0),
                    (1.0, 1.0, 1.0, 1.0),
                    (-1.0, 1.0, 0.0, 1.0),
                ];
                let vertices: Vec<SceneVertex> = corners
                    .into_iter()
                    .map(|(x, y, u, v)| SceneVertex {
                        position: [x, y, 0.5],
                        uv: [u, v],
                    })
                    .collect();
                let texture = [255, 0, 0, 255, 0, 255, 0, 255];
                let mut scene = create_scene(
                    &device,
                    extent,
                    res.render_pass,
                    &vertices,
                    2,
                    1,
                    &texture,
                    Some(&cache),
                )
                .expect("present scene");
                let family = device
                    .candidate()
                    .graphics_family
                    .expect("selection only picks a graphics family");
                let pool_info =
                    vk::CommandPoolCreateInfo::default().queue_family_index(family);
                // SAFETY: pool_info outlives the call.
                res.command_pool =
                    unsafe { d.create_command_pool(&pool_info, None) }.expect("pool");
                let command_info = vk::CommandBufferAllocateInfo::default()
                    .command_pool(res.command_pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1);
                // SAFETY: command_info outlives the call.
                let command = unsafe { d.allocate_command_buffers(&command_info) }
                    .expect("command")[0];
                let begin_info = vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
                // SAFETY: the command buffer was just allocated.
                unsafe { d.begin_command_buffer(command, &begin_info) }.expect("begin");
                scene.record(
                    &device,
                    command,
                    res.render_pass,
                    res.framebuffer,
                    extent,
                    [0.0, 0.0, 1.0, 1.0],
                    true,
                    false,
                    (2, 1),
                    vitars_platform::knobs::PresentFilter::Nearest,
                );
                // SAFETY: recording continues; the target
                // outlives the submission through res.
                unsafe {
                    d.cmd_copy_image_to_buffer(
                        command,
                        res.image,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        res.readback_buffer,
                        &[vk::BufferImageCopy::default()
                            .image_subresource(vk::ImageSubresourceLayers {
                                aspect_mask: vk::ImageAspectFlags::COLOR,
                                mip_level: 0,
                                base_array_layer: 0,
                                layer_count: 1,
                            })
                            .image_extent(vk::Extent3D {
                                width,
                                height,
                                depth: 1,
                            })],
                    );
                    d.end_command_buffer(command).expect("end");
                }
                scene.submitted = true;
                let pixels = submit_and_readback(&device, &mut res, command, readback_size)
                    .expect("present readback");
                scene.submitted = false;
                for (index, texel) in pixels.chunks_exact(4).enumerate() {
                    let expected: [u8; 4] = if index % 8 < 4 {
                        [255, 0, 0, 255]
                    } else {
                        [0, 255, 0, 255]
                    };
                    assert_eq!(texel, expected, "texel {index}");
                }
                drop(scene);
                drop(cache);
            }
            Err(VulkanError::LoaderUnavailable(why)) => {
                eprintln!("no usable Vulkan on this host - skipping: {why}");
            }
            Err(VulkanError::NoGraphicsDevice) => {
                eprintln!("Vulkan present but no graphics device - skipping");
            }
            Err(other) => panic!("Vulkan device open failed: {other}"),
        }
    }

    /// Panel-sized present quad, colour-only against the
    /// colour-plus-depth pass it replaced: median submit to
    /// fence a present. Ignored: a bench, run explicitly.
    /// Lavapipe numbers price the software rasteriser, not
    /// Mali tile traffic; the traffic removed is one depth
    /// clear, test and write a panel texel a present.
    #[test]
    #[ignore = "bench: run explicitly with --ignored"]
    fn bench_present_quad_panel_depth() {
        let Ok(device) = Device::open() else { return };
        let (width, height) = (1080u32, 2400u32);
        let extent = vk::Extent2D { width, height };
        let corners = [
            (-1.0, -1.0, 0.0, 0.0),
            (1.0, -1.0, 1.0, 0.0),
            (-1.0, 1.0, 0.0, 1.0),
            (1.0, -1.0, 1.0, 0.0),
            (1.0, 1.0, 1.0, 1.0),
            (-1.0, 1.0, 0.0, 1.0),
        ];
        let vertices: Vec<SceneVertex> = corners
            .into_iter()
            .map(|(x, y, u, v)| SceneVertex {
                position: [x, y, 0.5],
                uv: [u, v],
            })
            .collect();
        let texture = [255, 0, 0, 255, 0, 255, 0, 255];
        let run = |depth: bool| -> f64 {
            let d = device.handle();
            let mut res = DrawResources::new(d);
            (res.image, res.image_memory, res.image_view) = create_image(
                &device,
                width,
                height,
                vk::Format::R8G8B8A8_UNORM,
                vk::ImageUsageFlags::COLOR_ATTACHMENT,
                vk::ImageAspectFlags::COLOR,
            )
            .expect("colour target");
            let mut attachments = vec![vk::AttachmentDescription::default()
                .format(vk::Format::R8G8B8A8_UNORM)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .initial_layout(vk::ImageLayout::UNDEFINED)
                .final_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
            let colour_refs = [vk::AttachmentReference::default()
                .attachment(0)
                .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
            let depth_ref = vk::AttachmentReference::default()
                .attachment(1)
                .layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
            let mut subpass = vk::SubpassDescription::default()
                .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
                .color_attachments(&colour_refs);
            if depth {
                let (depth_format, depth_aspect) =
                    device_depth_format(&device).expect("depth format");
                (res.depth_image, res.depth_memory, res.depth_view) = create_image(
                    &device,
                    width,
                    height,
                    depth_format,
                    vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
                    depth_aspect,
                )
                .expect("depth target");
                attachments.push(
                    vk::AttachmentDescription::default()
                        .format(depth_format)
                        .samples(vk::SampleCountFlags::TYPE_1)
                        .load_op(vk::AttachmentLoadOp::CLEAR)
                        .store_op(vk::AttachmentStoreOp::DONT_CARE)
                        .stencil_load_op(vk::AttachmentLoadOp::CLEAR)
                        .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                        .initial_layout(vk::ImageLayout::UNDEFINED)
                        .final_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
                );
                subpass = subpass.depth_stencil_attachment(&depth_ref);
            }
            let subpasses = [subpass];
            let pass_info = vk::RenderPassCreateInfo::default()
                .attachments(&attachments)
                .subpasses(&subpasses);
            // SAFETY: pass_info outlives the call; res owns it.
            res.render_pass =
                unsafe { d.create_render_pass(&pass_info, None) }.expect("render pass");
            let views: Vec<vk::ImageView> = if depth {
                vec![res.image_view, res.depth_view]
            } else {
                vec![res.image_view]
            };
            let framebuffer_info = vk::FramebufferCreateInfo::default()
                .render_pass(res.render_pass)
                .attachments(&views)
                .width(width)
                .height(height)
                .layers(1);
            // SAFETY: framebuffer_info outlives the call.
            res.framebuffer =
                unsafe { d.create_framebuffer(&framebuffer_info, None) }.expect("framebuffer");
            // The old arm's pipeline tested depth; the new
            // arm's cached present pipeline does not. An
            // uncached scene spells the old arm whole.
            let cache = (!depth).then(|| {
                create_scene_pipeline(&device, extent, res.render_pass)
                    .expect("present pipeline")
            });
            let mut scene = create_scene(
                &device,
                extent,
                res.render_pass,
                &vertices,
                2,
                1,
                &texture,
                cache.as_ref(),
            )
            .expect("present scene");
            let family = device
                .candidate()
                .graphics_family
                .expect("selection only picks a graphics family");
            let pool_info = vk::CommandPoolCreateInfo::default()
                .queue_family_index(family)
                .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
            // SAFETY: pool_info outlives the call.
            res.command_pool =
                unsafe { d.create_command_pool(&pool_info, None) }.expect("pool");
            let command_info = vk::CommandBufferAllocateInfo::default()
                .command_pool(res.command_pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1);
            // SAFETY: command_info outlives the call.
            let command =
                unsafe { d.allocate_command_buffers(&command_info) }.expect("command")[0];
            let fence_info = vk::FenceCreateInfo::default();
            // SAFETY: fence_info outlives the call.
            res.fence = unsafe { d.create_fence(&fence_info, None) }.expect("fence");
            let mut times = Vec::new();
            for round in 0..23 {
                // SAFETY: the previous fence wait proved the
                // command buffer and scene free to reuse.
                unsafe {
                    d.reset_command_buffer(command, vk::CommandBufferResetFlags::empty())
                        .expect("reset command");
                    d.begin_command_buffer(command, &vk::CommandBufferBeginInfo::default())
                        .expect("begin");
                }
                scene.record(
                    &device,
                    command,
                    res.render_pass,
                    res.framebuffer,
                    extent,
                    [0.0, 0.0, 1.0, 1.0],
                    round == 0,
                    depth,
                    (2, 1),
                    vitars_platform::knobs::PresentFilter::SharpBilinear,
                );
                // SAFETY: recording is complete.
                unsafe { d.end_command_buffer(command) }.expect("end");
                let commands = [command];
                let submit = vk::SubmitInfo::default().command_buffers(&commands);
                let started = std::time::Instant::now();
                {
                    let _queue = device.lock_queue();
                    scene.submitted = true;
                    // SAFETY: submit outlives the call and the
                    // queue lock is held.
                    unsafe {
                        d.queue_submit(device.graphics_queue(), &[submit], res.fence)
                    }
                    .expect("submit");
                    // SAFETY: the fence was just submitted.
                    unsafe { d.wait_for_fences(&[res.fence], true, u64::MAX) }
                        .expect("wait");
                    scene.submitted = false;
                }
                if round >= 2 {
                    times.push(started.elapsed().as_secs_f64() * 1000.0);
                }
                // SAFETY: the fence wait proved it signalled.
                unsafe { d.reset_fences(&[res.fence]) }.expect("reset fence");
            }
            drop(scene);
            drop(cache);
            times.sort_by(f64::total_cmp);
            times[times.len() / 2]
        };
        let with_depth = run(true);
        let colour_only = run(false);
        eprintln!(
            "bench present quad 1080x2400: colour+depth median {with_depth:.3}ms, \
             colour-only median {colour_only:.3}ms"
        );
    }

    /// The swapchain may offer BGRA where the offscreen target is RGBA:
    /// the same scene must draw through a pipeline created for that
    /// format, with readback bytes in BGRA order. Hosts without Vulkan
    /// skip.
    #[test]
    fn the_host_draws_a_textured_scene_into_a_bgra_target() {
        match Device::open() {
            Ok(device) => {
                let vertices = [
                    vertex(-1.0, -1.0, 0.5, 0.25),
                    vertex(3.0, -1.0, 0.5, 0.25),
                    vertex(-1.0, 3.0, 0.5, 0.25),
                ];
                let texture = [255, 0, 0, 255, 0, 255, 0, 255];
                let pixels = draw_textured_scene_format(
                    &device,
                    4,
                    2,
                    vk::Format::B8G8R8A8_UNORM,
                    &vertices,
                    2,
                    1,
                    &texture,
                    vitars_platform::knobs::PresentFilter::SharpBilinear,
                )
                .expect("textured scene into a BGRA target");
                for texel in pixels.chunks_exact(4) {
                    assert_eq!(texel, [0, 0, 255, 255], "red in BGRA order");
                }
            }
            Err(VulkanError::LoaderUnavailable(why)) => {
                eprintln!("no usable Vulkan on this host - skipping: {why}");
            }
            Err(VulkanError::NoGraphicsDevice) => {
                eprintln!("Vulkan present but no graphics device - skipping");
            }
            Err(other) => panic!("Vulkan device open failed: {other}"),
        }
    }
}
