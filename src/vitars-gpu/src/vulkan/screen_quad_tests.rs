//! Oracle tests for the present quad: pipeline,
//! packing, refusal and host draws moved whole from
//! the old draw, with the offscreen scene fixture
//! they and the filter tests record through.

use ash::vk;

use super::VulkanError;
use super::device::Device;
use super::device_resources::{check_target_extent, create_image, host_buffer};
use super::frame::{
    allocate_primary_command, begin_command, create_command_pool, create_fence, submit_locked,
    wait_fence,
};
use super::screen_quad::{
    SceneVertex, TEXTURED_SIMPLE_WGSL, VERTEX_STRIDE, check_scene, create_scene_pipeline,
    pack_vertices, pipeline_matches, textured_spirv, validate_scene,
};
use super::screen_scene::{DrawResources, create_scene};
use super::shader::wgsl_to_spirv;
use super::skip_without_device;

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
pub(crate) fn choose_depth_format(offered: &[(vk::Format, vk::FormatFeatureFlags)]) -> Option<vk::Format> {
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

/// Submit the one recorded command buffer, wait its fence, and read the
/// readback buffer's `size` bytes back. These slices prove draws; they
/// do not yet pace frames.
pub(crate) fn submit_and_readback(
    device: &Device,
    res: &mut DrawResources,
    command: vk::CommandBuffer,
    size: u64,
) -> Result<Vec<u8>, VulkanError> {
    let d = device.handle();
    res.fence = create_fence(d, false)?;
    let commands = [command];
    let submit = vk::SubmitInfo::default().command_buffers(&commands);
    {
        // The queue's external synchronization, held across submit and
        // wait so no other thread submits into the same queue meanwhile.
        let queue = device.lock_queue();
        res.submitted = true;
        // Everything recorded outlives the fence wait below.
        submit_locked(device, &queue, &[submit], res.fence)?;
        wait_fence(d, res.fence)?;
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

/// The offscreen textured scene at a named present filter, so the
/// pixel tests can prove each mode without touching the process-wide
/// knob other tests read.
#[allow(clippy::too_many_arguments)]
pub(crate) fn draw_textured_scene_filtered(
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
pub(crate) fn draw_textured_scene_format(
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
        filter,
    )?;

    // Record the scene, then copy the target out.
    res.command_pool = create_command_pool(device, false)?;
    let command = allocate_primary_command(d, res.command_pool)?;
    begin_command(d, command, true)?;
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

/// The proven present quad offscreen in its swapchain
/// spelling: colour-only pass, depthless cached
/// pipeline, clear transparent black, read back exact.
/// The scene fixture above carries a depth attachment
/// the present pass never does, and a heavy filter's
/// interpolation rounding can tell the two apart, so a
/// present dual-run compares against this spelling.
#[allow(clippy::too_many_arguments)]
pub(crate) fn draw_present_quad_format(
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
    let d = device.handle();
    let mut res = DrawResources::new(d);
    (res.image, res.image_memory, res.image_view) = create_image(
        device,
        width,
        height,
        format,
        vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        vk::ImageAspectFlags::COLOR,
    )?;
    let readback_size = u64::from(width)
        .checked_mul(u64::from(height))
        .and_then(|texels| texels.checked_mul(4))
        .ok_or(VulkanError::InvalidExtent)?;
    (res.readback_buffer, res.readback_memory) =
        host_buffer(device, readback_size, vk::BufferUsageFlags::TRANSFER_DST)?;
    let attachments = [vk::AttachmentDescription::default()
        .format(format)
        .samples(vk::SampleCountFlags::TYPE_1)
        .load_op(vk::AttachmentLoadOp::CLEAR)
        .store_op(vk::AttachmentStoreOp::STORE)
        .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
        .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
        .initial_layout(vk::ImageLayout::UNDEFINED)
        .final_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)];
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
            .src_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
            .dst_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
            .dst_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE),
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
    let views = [res.image_view];
    let framebuffer_info = vk::FramebufferCreateInfo::default()
        .render_pass(res.render_pass)
        .attachments(&views)
        .width(width)
        .height(height)
        .layers(1);
    // SAFETY: framebuffer_info outlives the call and names the live view.
    res.framebuffer = unsafe { d.create_framebuffer(&framebuffer_info, None) }?;
    let extent = vk::Extent2D { width, height };
    let cache = create_scene_pipeline(device, extent, res.render_pass, filter)?;
    let mut scene = create_scene(
        device,
        extent,
        res.render_pass,
        vertices,
        texture_width,
        texture_height,
        texture_rgba,
        Some(&cache),
        filter,
    )?;
    res.command_pool = create_command_pool(device, false)?;
    let command = allocate_primary_command(d, res.command_pool)?;
    begin_command(d, command, true)?;
    scene.record(
        device,
        command,
        res.render_pass,
        res.framebuffer,
        extent,
        [0.0, 0.0, 0.0, 0.0],
        true,
        false,
        (texture_width, texture_height),
        filter,
    );
    // SAFETY: recording continues on the live command buffer; the
    // target outlives the submission through res.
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
        scene.submitted = false;
    }
    pixels
}

pub(crate) fn vertex(x: f32, y: f32, z: f32, u: f32) -> SceneVertex {
    SceneVertex {
        position: [x, y, z],
        uv: [u, 0.5],
    }
}

#[test]
fn the_textured_wgsl_translates_to_spirv() {
    let words = wgsl_to_spirv(TEXTURED_SIMPLE_WGSL).expect("textured WGSL translates");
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
    use vitars_platform::knobs::PresentFilter;
    let first =
        textured_spirv(PresentFilter::SharpBilinear).expect("textured WGSL translates");
    let second =
        textured_spirv(PresentFilter::Bilinear).expect("cached translation");
    let fxaa = textured_spirv(PresentFilter::Fxaa).expect("fxaa WGSL translates");
    assert_eq!(first.first(), Some(&0x0723_0203));
    assert!(
        std::ptr::eq(first, second),
        "the simple filters share the cached words"
    );
    assert!(!std::ptr::eq(first, fxaa), "fxaa is its own module");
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
            let pixels = draw_textured_scene_filtered(
                &device,
                8,
                4,
                &vertices,
                2,
                1,
                &texture,
                vitars_platform::knobs::PresentFilter::SharpBilinear,
            )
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
        Err(error) => skip_without_device(error),
    }
}

