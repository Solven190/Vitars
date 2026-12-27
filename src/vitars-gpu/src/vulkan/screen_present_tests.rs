//! Oracle tests for the present path on a host
//! device: cached pipeline reuse, the colour-only
//! pass, the panel-depth bench and the BGRA target,
//! moved whole from the old draw.

use ash::vk;

use super::device::Device;
use super::device_resources::{create_image, host_buffer};
use super::screen_quad::{SceneVertex, create_scene_pipeline};
use super::screen_quad_tests::{
    device_depth_format, draw_textured_scene_format, submit_and_readback, vertex,
};
use super::screen_scene::{DrawResources, create_scene};
use super::{open_device_or_skip, skip_without_device};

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
                create_scene_pipeline(
                    &device,
                    extent,
                    render_pass,
                    vitars_platform::knobs::PresentFilter::SharpBilinear,
                )
                .expect("cached pipeline");
            assert!(cache.matches(
                extent,
                render_pass,
                vitars_platform::knobs::PresentFilter::Bilinear
            ));
            assert!(!cache.matches(
                extent,
                render_pass,
                vitars_platform::knobs::PresentFilter::Fxaa
            ));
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
                    vitars_platform::knobs::PresentFilter::SharpBilinear,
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
        Err(error) => skip_without_device(error),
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
            let cache = create_scene_pipeline(
                &device,
                extent,
                res.render_pass,
                vitars_platform::knobs::PresentFilter::Nearest,
            )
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
                vitars_platform::knobs::PresentFilter::Nearest,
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
        Err(error) => skip_without_device(error),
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
    let Some(device) = open_device_or_skip() else { return };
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
            create_scene_pipeline(
                &device,
                extent,
                res.render_pass,
                vitars_platform::knobs::PresentFilter::SharpBilinear,
            )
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
            vitars_platform::knobs::PresentFilter::SharpBilinear,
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
        Err(error) => skip_without_device(error),
    }
}
