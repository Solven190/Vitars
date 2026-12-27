//! The scene lifecycle against a real device, written from
//! zero for the refounded renderer: prerender transitions an
//! offscreen image, render clears it and draws one triangle,
//! the pair submits in order, and the readback pixels are
//! exact. Skips where no Vulkan device opens, unless
//! `VITARS_REQUIRE_VULKAN` requires one, so a gate run never
//! reads green on a host that drew nothing.

use super::*;

/// The lifecycle against a real device: prerender
/// transitions an offscreen image, render clears it and
/// draws one triangle, the pair submits in order, and
/// the readback pixels are exact. Skips where no Vulkan
/// device opens, unless the gate requires one.
#[test]
fn the_pair_records_a_clear_and_triangle_on_a_real_device() {
    use ash::vk;
    const SIZE: u32 = 64;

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
            eprintln!("no Vulkan loader on this host - skipping: {why}");
            return;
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
            eprintln!("Vulkan present but no graphics device - skipping");
            unsafe { instance.destroy_instance(None) };
            return;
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

    // Offscreen colour image and its view.
    let image = unsafe {
        device.create_image(
            &vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(vk::Format::R8G8B8A8_UNORM)
                .extent(vk::Extent3D {
                    width: SIZE,
                    height: SIZE,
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
    let image_memory = unsafe {
        let requirements = device.get_image_memory_requirements(image);
        device.allocate_memory(
            &vk::MemoryAllocateInfo::default()
                .allocation_size(requirements.size)
                .memory_type_index(memory_type(
                    requirements.memory_type_bits,
                    vk::MemoryPropertyFlags::DEVICE_LOCAL,
                )),
            None,
        )
    }
    .expect("image memory");
    unsafe { device.bind_image_memory(image, image_memory, 0) }.expect("bind image");
    let view = unsafe {
        device.create_image_view(
            &vk::ImageViewCreateInfo::default()
                .image(image)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(vk::Format::R8G8B8A8_UNORM)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                }),
            None,
        )
    }
    .expect("view");

    // Render pass: clear to red, keep the layout prerender
    // transitioned to.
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
                .width(SIZE)
                .height(SIZE)
                .layers(1),
            None,
        )
    }
    .expect("framebuffer");

    // One triangle, positions from the vertex index.
    let spirv = |wgsl: &str, stage: naga::ShaderStage, entry_point: &str| {
        let module = naga::front::wgsl::parse_str(wgsl).expect("wgsl");
        let info = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .expect("validate");
        // SPIR-V 1.0, the floor spelling: this test opens a
        // Vulkan 1.0 instance on purpose.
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
    let shader_module = |words: &[u32]| {
        unsafe {
            device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(words), None)
        }
        .expect("shader module")
    };
    let vertex = shader_module(&spirv(
        "@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {\n\
         var pos = array<vec2<f32>, 3>(vec2<f32>(-0.5, -0.5), vec2<f32>(0.5, -0.5), vec2<f32>(0.0, 0.5));\n\
         return vec4<f32>(pos[i], 0.0, 1.0); }",
        naga::ShaderStage::Vertex,
        "vs",
    ));
    let fragment = shader_module(&spirv(
        "@fragment fn fs() -> @location(0) vec4<f32> {\n\
         return vec4<f32>(0.25, 0.5, 0.75, 1.0); }",
        naga::ShaderStage::Fragment,
        "fs",
    ));
    let layout =
        unsafe { device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default(), None) }
            .expect("pipeline layout");
    let (vs_name, fs_name) = (c"vs", c"fs");
    let pipeline = unsafe {
        device.create_graphics_pipelines(
            vk::PipelineCache::null(),
            &[vk::GraphicsPipelineCreateInfo::default()
                .stages(&[
                    vk::PipelineShaderStageCreateInfo::default()
                        .stage(vk::ShaderStageFlags::VERTEX)
                        .module(vertex)
                        .name(vs_name),
                    vk::PipelineShaderStageCreateInfo::default()
                        .stage(vk::ShaderStageFlags::FRAGMENT)
                        .module(fragment)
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
                            width: SIZE as f32,
                            height: SIZE as f32,
                            min_depth: 0.0,
                            max_depth: 1.0,
                        }])
                        .scissors(&[vk::Rect2D {
                            offset: vk::Offset2D { x: 0, y: 0 },
                            extent: vk::Extent2D {
                                width: SIZE,
                                height: SIZE,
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

    // Host-visible readback buffer.
    let buffer = unsafe {
        device.create_buffer(
            &vk::BufferCreateInfo::default()
                .size((SIZE * SIZE * 4) as u64)
                .usage(vk::BufferUsageFlags::TRANSFER_DST),
            None,
        )
    }
    .expect("buffer");
    let buffer_memory = unsafe {
        let requirements = device.get_buffer_memory_requirements(buffer);
        device.allocate_memory(
            &vk::MemoryAllocateInfo::default()
                .allocation_size(requirements.size)
                .memory_type_index(memory_type(
                    requirements.memory_type_bits,
                    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                )),
            None,
        )
    }
    .expect("buffer memory");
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
    let colour_range = vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: 0,
        layer_count: 1,
    };
    let barrier = |from: vk::ImageLayout, to: vk::ImageLayout| {
        vk::ImageMemoryBarrier::default()
            .old_layout(from)
            .new_layout(to)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(image)
            .subresource_range(colour_range)
    };

    // The state machine admits each step as it records.
    let mut scene = SceneRecorder::new();
    scene.begin().expect("begin");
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
    scene.note_prerender_op().expect("transition counted");
    scene.finish_prerender().expect("render opens");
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
                        width: SIZE,
                        height: SIZE,
                    },
                })
                .clear_values(&[vk::ClearValue {
                    color: vk::ClearColorValue {
                        float32: [1.0, 0.0, 0.0, 1.0],
                    },
                }]),
            vk::SubpassContents::INLINE,
        );
    }
    scene.begin_pass().expect("pass");
    unsafe {
        device.cmd_bind_pipeline(render, vk::PipelineBindPoint::GRAPHICS, pipeline);
        device.cmd_draw(render, 3, 1, 0, 0);
    }
    assert_eq!(scene.note_draw(), Ok(0));
    unsafe { device.cmd_end_render_pass(render) };
    scene.end_pass().expect("close pass");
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
                    width: SIZE,
                    height: SIZE,
                    depth: 1,
                })],
        );
        device.end_command_buffer(render).expect("end render");
    }
    scene.end_scene().expect("end scene");
    assert_eq!(
        scene.submit_order(),
        Ok([CommandBufferRole::Prerender, CommandBufferRole::Render])
    );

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
    scene.mark_submitted().expect("submitted");
    assert_eq!(scene.scenes_submitted(), 1);

    let pixels = unsafe {
        let mapped = device
            .map_memory(
                buffer_memory,
                0,
                (SIZE * SIZE * 4) as u64,
                vk::MemoryMapFlags::empty(),
            )
            .expect("map readback");
        let pixels =
            std::slice::from_raw_parts(mapped.cast::<u8>(), (SIZE * SIZE * 4) as usize).to_vec();
        device.unmap_memory(buffer_memory);
        pixels
    };
    let pixel = |x: u32, y: u32| {
        let at = ((y * SIZE + x) * 4) as usize;
        [pixels[at], pixels[at + 1], pixels[at + 2], pixels[at + 3]]
    };
    assert_eq!(pixel(0, 0), [255, 0, 0, 255], "corner is the exact clear");
    assert_eq!(
        pixel(SIZE / 2, SIZE / 2),
        [64, 128, 191, 255],
        "centre is the exact triangle colour"
    );

    unsafe {
        device.destroy_fence(fence, None);
        device.destroy_command_pool(pool, None);
        device.destroy_buffer(buffer, None);
        device.free_memory(buffer_memory, None);
        device.destroy_pipeline(pipeline, None);
        device.destroy_pipeline_layout(layout, None);
        device.destroy_shader_module(vertex, None);
        device.destroy_shader_module(fragment, None);
        device.destroy_framebuffer(framebuffer, None);
        device.destroy_render_pass(render_pass, None);
        device.destroy_image_view(view, None);
        device.destroy_image(image, None);
        device.free_memory(image_memory, None);
        device.destroy_device(None);
        instance.destroy_instance(None);
    }
}
