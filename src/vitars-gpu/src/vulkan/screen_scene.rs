//! The retained present scene: the resources one
//! present creates, destroyed in reverse order, and
//! the scene built over them, split from `screen` by
//! responsibility. Its layout and pool are the quad's
//! own, one sampled image and one sampler.

use ash::vk;

use super::VulkanError;
use super::device::Device;
use super::device_resources::{check_target_extent, create_image, host_buffer};
use super::screen_quad::{
    ScenePipeline, SceneVertex, check_scene, create_descriptor_layout,
    create_sampler, create_textured_pipeline, pack_vertices,
};
use crate::present_scale::present_variant;

/// Everything one draw creates, destroyed in reverse order on drop
/// after the device goes idle, so an error at any step frees exactly what
/// was made. Handles start null and are filled as creation proceeds.
pub(crate) struct DrawResources {
    pub(crate) device: ash::Device,
    pub(crate) image: vk::Image,
    pub(crate) image_memory: vk::DeviceMemory,
    pub(crate) image_view: vk::ImageView,
    pub(crate) uniform_buffer: vk::Buffer,
    pub(crate) uniform_memory: vk::DeviceMemory,
    pub(crate) vertex_buffer: vk::Buffer,
    pub(crate) vertex_memory: vk::DeviceMemory,
    pub(crate) staging_buffer: vk::Buffer,
    pub(crate) staging_memory: vk::DeviceMemory,
    /// Persistent host mappings of the vertex and staging
    /// memories, as addresses (0 when unmapped): a retained
    /// present scene rewrites them per frame with no map or
    /// unmap call. Unmapped in drop before the frees.
    pub(crate) vertex_mapped: usize,
    pub(crate) staging_mapped: usize,
    pub(crate) texture_image: vk::Image,
    pub(crate) texture_memory: vk::DeviceMemory,
    pub(crate) texture_view: vk::ImageView,
    pub(crate) sampler: vk::Sampler,
    pub(crate) depth_image: vk::Image,
    pub(crate) depth_memory: vk::DeviceMemory,
    pub(crate) depth_view: vk::ImageView,
    pub(crate) readback_buffer: vk::Buffer,
    pub(crate) readback_memory: vk::DeviceMemory,
    pub(crate) descriptor_layout: vk::DescriptorSetLayout,
    pub(crate) descriptor_pool: vk::DescriptorPool,
    pub(crate) pipeline_layout: vk::PipelineLayout,
    pub(crate) render_pass: vk::RenderPass,
    pub(crate) framebuffer: vk::Framebuffer,
    pub(crate) shader_module: vk::ShaderModule,
    pub(crate) pipeline: vk::Pipeline,
    pub(crate) command_pool: vk::CommandPool,
    pub(crate) fence: vk::Fence,
    /// Submitted but the fence wait has not succeeded yet: drop must idle
    /// the device before destroying anything the submission may still use.
    pub(crate) submitted: bool,
}

impl DrawResources {
    pub(crate) fn new(device: &ash::Device) -> Self {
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

/// Copy `bytes` into a persistent host mapping. The mapping
/// is host-visible and coherent and sized for the write, and
/// no submission names the buffer while this runs.
pub(crate) fn write_mapped(mapped: usize, bytes: &[u8]) {
    debug_assert!(mapped != 0);
    // SAFETY: as above.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), mapped as *mut u8, bytes.len());
    }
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
    pub(crate) res: DrawResources,
    /// The pipeline and layout the draw binds: owned by `res` when the
    /// scene created them, or by the caller's cache, which outlives
    /// every scene drawn through it.
    pub(crate) pipeline: vk::Pipeline,
    pub(crate) pipeline_layout: vk::PipelineLayout,
    pub(crate) descriptor_set: vk::DescriptorSet,
    pub(crate) vertex_count: u32,
    /// The vertices as last written, for the seam
    /// footprint the record pushes.
    pub(crate) vertices: Vec<SceneVertex>,
    /// Vertex bytes the buffer holds: a retained scene
    /// rewrites up to this many without recreating it.
    pub(crate) vertex_capacity: usize,
    pub(crate) texture_width: u32,
    pub(crate) texture_height: u32,
    /// The view the descriptor currently names: the scene's
    /// own texture, or an external final image presented
    /// without a CPU roundtrip.
    pub(crate) bound_view: vk::ImageView,
    pub(crate) sampler: vk::Sampler,
    /// The present-filter variant the pipeline was built
    /// for: a record naming another variant would draw the
    /// wrong filter, so it is refused by assertion there.
    pub(crate) variant: usize,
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
    filter: vitars_platform::knobs::PresentFilter,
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
                filter,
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
        vertices: vertices.to_vec(),
        vertex_capacity: packed.len(),
        texture_width,
        texture_height,
        bound_view: texture_view,
        sampler,
        variant: present_variant(filter),
        submitted: false,
    })
}
