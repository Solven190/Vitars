//! First GXM draw on the direct Vulkan path: a solid-colour fullscreen
//! triangle into an offscreen colour target, read back to the CPU.
//!
//! This is the shape every later GXM slice grows from: the guest shader
//! arrives as WGSL (the recompiler's output form), is translated to SPIR-V
//! here, and a real graphics pipeline draws it with a fragment uniform
//! buffer, exactly the pieces a GXM scene's solid/clear draw needs. The
//! wgpu renderer still draws every shipped frame; nothing wires this in
//! yet, so a host without Vulkan keeps rendering exactly as before.

use ash::vk;

use super::{Device, VulkanError};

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

/// Translate WGSL to the SPIR-V words a Vulkan shader module takes. The
/// module is validated before translation, so a shader the recompiler
/// would not have shipped is refused here with its reason, never handed
/// to the driver to reject opaquely.
fn wgsl_to_spirv(wgsl: &str) -> Result<Vec<u32>, VulkanError> {
    let module =
        naga::front::wgsl::parse_str(wgsl).map_err(|e| VulkanError::Shader(e.to_string()))?;
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .map_err(|e| VulkanError::Shader(e.to_string()))?;
    let options = naga::back::spv::Options {
        lang_version: (1, 0),
        ..Default::default()
    };
    naga::back::spv::write_vec(&module, &info, &options, None)
        .map_err(|e| VulkanError::Shader(e.to_string()))
}

/// First memory type the resource may use (`type_bits`) carrying every
/// wanted property, or `None` when the device offers none.
fn choose_memory_type(
    type_bits: u32,
    wanted: vk::MemoryPropertyFlags,
    offered: &[vk::MemoryType],
) -> Option<u32> {
    offered.iter().enumerate().find_map(|(index, kind)| {
        let usable = type_bits & (1u32 << index) != 0;
        (usable && kind.property_flags.contains(wanted)).then_some(index as u32)
    })
}

/// Everything one solid draw creates, destroyed in reverse order on drop
/// after the device goes idle, so an error at any step frees exactly what
/// was made. Handles start null and are filled as creation proceeds.
struct DrawResources {
    device: ash::Device,
    image: vk::Image,
    image_memory: vk::DeviceMemory,
    image_view: vk::ImageView,
    uniform_buffer: vk::Buffer,
    uniform_memory: vk::DeviceMemory,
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

/// Create a host-visible buffer of `size` bytes, for the uniform and the
/// readback: both are written or read by the CPU exactly once per draw.
fn host_buffer(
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
    let d = device.handle();
    let mut res = DrawResources::new(d);
    let format = vk::Format::R8G8B8A8_UNORM;

    // Colour target.
    let image_info = vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .format(format)
        .extent(vk::Extent3D {
            width,
            height,
            depth: 1,
        })
        .mip_levels(1)
        .array_layers(1)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .initial_layout(vk::ImageLayout::UNDEFINED);
    // SAFETY: image_info outlives the call.
    res.image = unsafe { d.create_image(&image_info, None) }?;
    // SAFETY: image was just created on this device.
    let requirements = unsafe { d.get_image_memory_requirements(res.image) };
    res.image_memory = allocate(device, requirements, vk::MemoryPropertyFlags::DEVICE_LOCAL)
        .or_else(|_| allocate(device, requirements, vk::MemoryPropertyFlags::empty()))?;
    // SAFETY: memory was allocated for this image's requirements.
    unsafe { d.bind_image_memory(res.image, res.image_memory, 0) }?;
    let view_info = vk::ImageViewCreateInfo::default()
        .image(res.image)
        .view_type(vk::ImageViewType::TYPE_2D)
        .format(format)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        });
    // SAFETY: view_info outlives the call and names the bound image.
    res.image_view = unsafe { d.create_image_view(&view_info, None) }?;

    // Fragment uniform: the colour, written once before submission.
    let uniform_size = std::mem::size_of::<[f32; 4]>() as u64;
    (res.uniform_buffer, res.uniform_memory) =
        host_buffer(device, uniform_size, vk::BufferUsageFlags::UNIFORM_BUFFER)?;
    // SAFETY: the uniform memory is host-visible and coherent, sized for
    // exactly the colour, and nothing else maps it.
    unsafe {
        let mapped = d.map_memory(
            res.uniform_memory,
            0,
            uniform_size,
            vk::MemoryMapFlags::empty(),
        )?;
        std::ptr::copy_nonoverlapping(colour.as_ptr(), mapped.cast::<f32>(), 4);
        d.unmap_memory(res.uniform_memory);
    }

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

    // Submit once and wait the fence: this slice proves the draw, it does
    // not yet pace frames.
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
        let mapped = d.map_memory(
            res.readback_memory,
            0,
            readback_size,
            vk::MemoryMapFlags::empty(),
        )?;
        let pixels =
            std::slice::from_raw_parts(mapped.cast::<u8>(), readback_size as usize).to_vec();
        d.unmap_memory(res.readback_memory);
        pixels
    };
    Ok(pixels)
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
}
