//! Clear and triangle pixel shapes on a real device,
//! written from zero for the refounded renderer: recorded
//! through the new scene lifecycle and compared byte for
//! byte against the proven renderer's picture of the
//! equivalent guest scene. The verdict shapes live in
//! `dual_run_shapes_test.rs`.

use vitars_platform::gpu::RenderScene;

use super::super::scene::SceneRecorder;
use super::*;
use crate::vulkan::oracle_fixtures::{draw, knob_read_lock, open_device, scene, vertices_at};
use crate::vulkan::{Device, GxmSceneOutcome, GxmSceneRenderer};

/// Record one pixel shape through the refounded scene
/// lifecycle on the shared device: prerender transitions
/// the offscreen image, render clears and optionally draws
/// one triangle, the pair submits in order, pixels read
/// back exact. This is the only drawing the foundation can
/// spell today; guest state joins when recording wires to
/// guest scenes.
fn refounded_pixels(
    clear: [f32; 4],
    triangle: Option<([[f32; 2]; 3], [f32; 4])>,
) -> Option<Vec<u8>> {
    use ash::vk;
    const WIDTH: u32 = 8;
    const HEIGHT: u32 = 4;

    let required = std::env::var("VITARS_REQUIRE_VULKAN").is_ok_and(|value| {
        !matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "no" | "off"
        )
    });
    let entry = match unsafe { ash::Entry::load() } {
        Ok(entry) => entry,
        Err(why) => {
            assert!(!required, "Vulkan required but loader failed: {why}");
            return None;
        }
    };
    let instance = unsafe {
        entry.create_instance(
            &vk::InstanceCreateInfo::default()
                .application_info(&vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_0)),
            None,
        )
    }
    .expect("instance");
    let found = unsafe { instance.enumerate_physical_devices() }
        .expect("devices")
        .into_iter()
        .find_map(|physical| {
            let families =
                unsafe { instance.get_physical_device_queue_family_properties(physical) };
            families
                .iter()
                .position(|f| f.queue_flags.contains(vk::QueueFlags::GRAPHICS))
                .map(|family| (physical, family as u32))
        });
    let (physical, family) = match found {
        Some(found) => found,
        None => {
            assert!(!required, "Vulkan required but no graphics device");
            unsafe { instance.destroy_instance(None) };
            return None;
        }
    };
    let priorities = [1.0f32];
    let device = unsafe {
        instance.create_device(
            physical,
            &vk::DeviceCreateInfo::default().queue_create_infos(&[
                vk::DeviceQueueCreateInfo::default()
                    .queue_family_index(family)
                    .queue_priorities(&priorities),
            ]),
            None,
        )
    }
    .expect("device");
    let queue = unsafe { device.get_device_queue(family, 0) };
    let memory = unsafe { instance.get_physical_device_memory_properties(physical) };
    let memory_type = |bits: u32, wanted: vk::MemoryPropertyFlags| {
        (0..memory.memory_type_count)
            .find(|i| {
                bits & (1 << i) != 0
                    && memory.memory_types[*i as usize]
                        .property_flags
                        .contains(wanted)
            })
            .expect("memory type")
    };
    let allocate = |requirements: vk::MemoryRequirements, wanted: vk::MemoryPropertyFlags| {
        unsafe {
            device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(requirements.size)
                    .memory_type_index(memory_type(requirements.memory_type_bits, wanted)),
                None,
            )
        }
        .expect("memory")
    };

    let image = unsafe {
        device.create_image(
            &vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(vk::Format::R8G8B8A8_UNORM)
                .extent(vk::Extent3D {
                    width: WIDTH,
                    height: HEIGHT,
                    depth: 1,
                })
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC)
                .initial_layout(vk::ImageLayout::UNDEFINED),
            None,
        )
    }
    .expect("image");
    let image_memory = allocate(
        unsafe { device.get_image_memory_requirements(image) },
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    );
    unsafe { device.bind_image_memory(image, image_memory, 0) }.expect("bind image");
    let colour_range = vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: 0,
        layer_count: 1,
    };
    let view = unsafe {
        device.create_image_view(
            &vk::ImageViewCreateInfo::default()
                .image(image)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(vk::Format::R8G8B8A8_UNORM)
                .subresource_range(colour_range),
            None,
        )
    }
    .expect("view");
    let render_pass = unsafe {
        device.create_render_pass(
            &vk::RenderPassCreateInfo::default()
                .attachments(&[vk::AttachmentDescription::default()
                    .format(vk::Format::R8G8B8A8_UNORM)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .initial_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .final_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)])
                .subpasses(&[vk::SubpassDescription::default()
                    .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
                    .color_attachments(&[vk::AttachmentReference {
                        attachment: 0,
                        layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    }])]),
            None,
        )
    }
    .expect("render pass");
    let framebuffer = unsafe {
        device.create_framebuffer(
            &vk::FramebufferCreateInfo::default()
                .render_pass(render_pass)
                .attachments(&[view])
                .width(WIDTH)
                .height(HEIGHT)
                .layers(1),
            None,
        )
    }
    .expect("framebuffer");

    // One triangle where the shape names one, positions and
    // colour baked from the shape.
    let mut shader_modules = Vec::new();
    let mut pipeline = vk::Pipeline::null();
    let mut layout = vk::PipelineLayout::null();
    if let Some((positions, colour)) = triangle {
        let spirv = |wgsl: &str, stage: naga::ShaderStage, entry_point: &str| {
            let module = naga::front::wgsl::parse_str(wgsl).expect("wgsl");
            let info = naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .expect("validate");
            let mut options = naga::back::spv::Options {
                lang_version: (1, 0),
                ..Default::default()
            };
            options
                .flags
                .remove(naga::back::spv::WriterFlags::ADJUST_COORDINATE_SPACE);
            let pipeline = naga::back::spv::PipelineOptions {
                shader_stage: stage,
                entry_point: entry_point.to_string(),
            };
            naga::back::spv::write_vec(&module, &info, &options, Some(&pipeline)).expect("spirv")
        };
        let vertex_wgsl = format!(
            "@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {{\n\
             var pos = array<vec2<f32>, 3>(vec2<f32>({}, {}), vec2<f32>({}, {}), vec2<f32>({}, {}));\n\
             return vec4<f32>(pos[i], 0.0, 1.0); }}",
            positions[0][0],
            positions[0][1],
            positions[1][0],
            positions[1][1],
            positions[2][0],
            positions[2][1]
        );
        let fragment_wgsl = format!(
            "@fragment fn fs() -> @location(0) vec4<f32> {{\n\
             return vec4<f32>({}, {}, {}, {}); }}",
            colour[0], colour[1], colour[2], colour[3]
        );
        for (wgsl, stage, entry_point) in [
            (vertex_wgsl, naga::ShaderStage::Vertex, "vs"),
            (fragment_wgsl, naga::ShaderStage::Fragment, "fs"),
        ] {
            let words = spirv(&wgsl, stage, entry_point);
            shader_modules.push(
                unsafe {
                    device.create_shader_module(
                        &vk::ShaderModuleCreateInfo::default().code(&words),
                        None,
                    )
                }
                .expect("shader module"),
            );
        }
        layout = unsafe {
            device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default(), None)
        }
        .expect("pipeline layout");
        let (vs_name, fs_name) = (c"vs", c"fs");
        pipeline = unsafe {
            device.create_graphics_pipelines(
                vk::PipelineCache::null(),
                &[vk::GraphicsPipelineCreateInfo::default()
                    .stages(&[
                        vk::PipelineShaderStageCreateInfo::default()
                            .stage(vk::ShaderStageFlags::VERTEX)
                            .module(shader_modules[0])
                            .name(vs_name),
                        vk::PipelineShaderStageCreateInfo::default()
                            .stage(vk::ShaderStageFlags::FRAGMENT)
                            .module(shader_modules[1])
                            .name(fs_name),
                    ])
                    .vertex_input_state(&vk::PipelineVertexInputStateCreateInfo::default())
                    .input_assembly_state(
                        &vk::PipelineInputAssemblyStateCreateInfo::default()
                            .topology(vk::PrimitiveTopology::TRIANGLE_LIST),
                    )
                    .viewport_state(
                        &vk::PipelineViewportStateCreateInfo::default()
                            .viewports(&[vk::Viewport {
                                x: 0.0,
                                y: 0.0,
                                width: WIDTH as f32,
                                height: HEIGHT as f32,
                                min_depth: 0.0,
                                max_depth: 1.0,
                            }])
                            .scissors(&[vk::Rect2D {
                                offset: vk::Offset2D { x: 0, y: 0 },
                                extent: vk::Extent2D {
                                    width: WIDTH,
                                    height: HEIGHT,
                                },
                            }]),
                    )
                    .rasterization_state(
                        &vk::PipelineRasterizationStateCreateInfo::default()
                            .polygon_mode(vk::PolygonMode::FILL)
                            .cull_mode(vk::CullModeFlags::NONE)
                            .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
                            .line_width(1.0),
                    )
                    .multisample_state(
                        &vk::PipelineMultisampleStateCreateInfo::default()
                            .rasterization_samples(vk::SampleCountFlags::TYPE_1),
                    )
                    .color_blend_state(
                        &vk::PipelineColorBlendStateCreateInfo::default()
                            .attachments(&[vk::PipelineColorBlendAttachmentState::default()
                                .color_write_mask(vk::ColorComponentFlags::RGBA)]),
                    )
                    .layout(layout)
                    .render_pass(render_pass)],
                None,
            )
        }
        .expect("pipeline")[0];
    }

    let buffer = unsafe {
        device.create_buffer(
            &vk::BufferCreateInfo::default()
                .size((WIDTH * HEIGHT * 4) as u64)
                .usage(vk::BufferUsageFlags::TRANSFER_DST),
            None,
        )
    }
    .expect("buffer");
    let buffer_memory = allocate(
        unsafe { device.get_buffer_memory_requirements(buffer) },
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    );
    unsafe { device.bind_buffer_memory(buffer, buffer_memory, 0) }.expect("bind buffer");

    let pool = unsafe {
        device.create_command_pool(
            &vk::CommandPoolCreateInfo::default().queue_family_index(family),
            None,
        )
    }
    .expect("command pool");
    let buffers = unsafe {
        device.allocate_command_buffers(
            &vk::CommandBufferAllocateInfo::default()
                .command_pool(pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(2),
        )
    }
    .expect("command pair");
    let (prerender, render) = (buffers[0], buffers[1]);
    let barrier = |from: vk::ImageLayout, to: vk::ImageLayout| {
        vk::ImageMemoryBarrier::default()
            .old_layout(from)
            .new_layout(to)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(image)
            .subresource_range(colour_range)
    };

    // The lifecycle admits each step as it records, exactly
    // as the wired renderer will.
    let mut recorder = SceneRecorder::new();
    recorder.begin().expect("begin");
    unsafe {
        device
            .begin_command_buffer(prerender, &vk::CommandBufferBeginInfo::default())
            .expect("begin prerender");
        device.cmd_pipeline_barrier(
            prerender,
            vk::PipelineStageFlags::TOP_OF_PIPE,
            vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[barrier(
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            )
            .dst_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)],
        );
        device.end_command_buffer(prerender).expect("end prerender");
    }
    recorder.note_prerender_op().expect("transition counted");
    recorder.finish_prerender().expect("render opens");
    unsafe {
        device
            .begin_command_buffer(render, &vk::CommandBufferBeginInfo::default())
            .expect("begin render");
        device.cmd_begin_render_pass(
            render,
            &vk::RenderPassBeginInfo::default()
                .render_pass(render_pass)
                .framebuffer(framebuffer)
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent: vk::Extent2D {
                        width: WIDTH,
                        height: HEIGHT,
                    },
                })
                .clear_values(&[vk::ClearValue {
                    color: vk::ClearColorValue { float32: clear },
                }]),
            vk::SubpassContents::INLINE,
        );
    }
    recorder.begin_pass().expect("pass");
    if triangle.is_some() {
        unsafe {
            device.cmd_bind_pipeline(render, vk::PipelineBindPoint::GRAPHICS, pipeline);
            device.cmd_draw(render, 3, 1, 0, 0);
        }
        assert_eq!(recorder.note_draw(), Ok(0));
    }
    unsafe { device.cmd_end_render_pass(render) };
    recorder.end_pass().expect("close pass");
    unsafe {
        device.cmd_pipeline_barrier(
            render,
            vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
            vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[barrier(
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            )
            .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
            .dst_access_mask(vk::AccessFlags::TRANSFER_READ)],
        );
        device.cmd_copy_image_to_buffer(
            render,
            image,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            buffer,
            &[vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_extent(vk::Extent3D {
                    width: WIDTH,
                    height: HEIGHT,
                    depth: 1,
                })],
        );
        device.end_command_buffer(render).expect("end render");
    }
    recorder.end_scene().expect("end scene");
    let fence =
        unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }.expect("fence");
    unsafe {
        device
            .queue_submit(
                queue,
                &[vk::SubmitInfo::default().command_buffers(&[prerender, render])],
                fence,
            )
            .expect("submit pair");
        device
            .wait_for_fences(&[fence], true, u64::MAX)
            .expect("fence");
    }
    recorder.mark_submitted().expect("submitted");

    let pixels = unsafe {
        let mapped = device
            .map_memory(
                buffer_memory,
                0,
                (WIDTH * HEIGHT * 4) as u64,
                vk::MemoryMapFlags::empty(),
            )
            .expect("map readback");
        let pixels =
            std::slice::from_raw_parts(mapped.cast::<u8>(), (WIDTH * HEIGHT * 4) as usize).to_vec();
        device.unmap_memory(buffer_memory);
        pixels
    };

    unsafe {
        device.destroy_fence(fence, None);
        device.destroy_command_pool(pool, None);
        device.destroy_buffer(buffer, None);
        device.free_memory(buffer_memory, None);
        if pipeline != vk::Pipeline::null() {
            device.destroy_pipeline(pipeline, None);
            device.destroy_pipeline_layout(layout, None);
            for module in shader_modules {
                device.destroy_shader_module(module, None);
            }
        }
        device.destroy_framebuffer(framebuffer, None);
        device.destroy_render_pass(render_pass, None);
        device.destroy_image_view(view, None);
        device.destroy_image(image, None);
        device.free_memory(image_memory, None);
        device.destroy_device(None);
        instance.destroy_instance(None);
    }
    Some(pixels)
}

fn proven_pixels(device: &Device, scene: &RenderScene, clear: [f32; 4]) -> Vec<u8> {
    let mut renderer = GxmSceneRenderer::new(device);
    match renderer
        .draw_scene(device, scene, clear)
        .expect("dual-run proven pixels")
    {
        GxmSceneOutcome::Drawn(pixels) => pixels,
        GxmSceneOutcome::Ineligible(reason) => {
            panic!("dual-run pixel shape refused: {}", reason.as_str())
        }
    }
}

#[test]
fn clear_and_triangle_pixels_agree_exactly() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut report = DualRunReport::new();
    let colour = [0.25, 0.5, 0.75, 1.0];

    // Clear only: the empty guest scene against the new
    // lifecycle recording no draw.
    let proven = proven_pixels(&device, &scene(vec![]), [1.0, 0.0, 0.0, 1.0]);
    let Some(refounded) = refounded_pixels([1.0, 0.0, 0.0, 1.0], None) else {
        return;
    };
    let diff = report.record_pixels(8, 4, &proven, &refounded);
    assert!(diff.agrees(), "clear-only pixel difference: {diff:?}");

    // Fullscreen triangle: the solid guest draw against
    // the same triangle through the new lifecycle.
    let proven = proven_pixels(&device, &scene(vec![draw(colour)]), [0.0, 0.0, 0.0, 1.0]);
    let refounded = refounded_pixels(
        [0.0, 0.0, 0.0, 1.0],
        Some(([[-1.0, -1.0], [3.0, -1.0], [-1.0, 3.0]], colour)),
    )
    .expect("device opened for the clear shape");
    let diff = report.record_pixels(8, 4, &proven, &refounded);
    assert!(
        diff.agrees(),
        "fullscreen triangle pixel difference: {diff:?}"
    );

    // Centred triangle over a red clear: coverage edges
    // and orientation, not only a filled picture. The
    // guest positions are Y-up and the proven picture
    // flips them into framebuffer rows; the refounded
    // spelling flips Y by hand here because the
    // orientation transform is recording wiring that does
    // not exist yet (named in `super::REMAINING`), and
    // this shape is what will catch it when it lands.
    let positions = [[-0.5, 0.5], [0.5, 0.5], [0.0, -0.5]];
    let mut centred = draw(colour);
    centred.gxp.as_mut().expect("gxp").vertices = vertices_at(
        [
            [-0.5, -0.5, 0.0, 1.0],
            [0.5, -0.5, 0.0, 1.0],
            [0.0, 0.5, 0.0, 1.0],
        ],
        colour,
    )
    .into();
    let proven = proven_pixels(&device, &scene(vec![centred]), [1.0, 0.0, 0.0, 1.0]);
    let refounded = refounded_pixels([1.0, 0.0, 0.0, 1.0], Some((positions, colour)))
        .expect("device opened for the clear shape");
    let diff = report.record_pixels(8, 4, &proven, &refounded);
    assert!(diff.agrees(), "centred triangle pixel difference: {diff:?}");

    eprintln!("{}", report.summary());
    assert_eq!(report.pixel_shapes(), 3);
    assert_eq!(report.differing_pixels(), 0);
    assert_eq!(report.differing_bytes(), 0);
}
