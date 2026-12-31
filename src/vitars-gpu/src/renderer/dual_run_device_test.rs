//! Clear and triangle pixel shapes on a real device,
//! written from zero for the refounded renderer: recorded
//! through the new scene lifecycle and compared byte for
//! byte against the proven renderer's picture of the
//! equivalent guest scene. The verdict shapes live in
//! `dual_run_shapes_test.rs`.

use vitars_platform::gpu::{RegionClip, RenderScene, SCE_GXM_VIEWPORT_DISABLED};

use super::super::scene::SceneRecorder;
use super::super::transform::{DrawTransform, GuestGeometry, Orientation, SceneTransform, judge};
use super::*;
use crate::vulkan::oracle_fixtures::{draw, knob_read_lock, open_device, scene, vertices_at};
use crate::vulkan::{Device, GxmSceneOutcome, GxmSceneRenderer};

/// One pixel shape the refounded lifecycle spells:
/// extent, clear, triangles in corrected clip space at
/// one colour, and the viewport and scissor recording
/// binds. Where a judged transform spells the shape, the
/// scene begins under its context and the draw notes
/// against it, exactly as wired recording will.
struct RefoundedShape {
    width: u32,
    height: u32,
    clear: [f32; 4],
    triangles: Vec<[[f32; 2]; 3]>,
    colour: [f32; 4],
    viewport: [f32; 4],
    scissor: [i32; 4],
    transform: Option<DrawTransform>,
}

impl RefoundedShape {
    /// The plain 8x4 shape: whole-target viewport and
    /// scissor, no judged transform.
    fn plain(clear: [f32; 4], triangle: Option<([[f32; 2]; 3], [f32; 4])>) -> Self {
        let (triangles, colour) = match triangle {
            Some((positions, colour)) => (vec![positions], colour),
            None => (Vec::new(), [0.0; 4]),
        };
        Self {
            width: 8,
            height: 4,
            clear,
            triangles,
            colour,
            viewport: [0.0, 0.0, 8.0, 4.0],
            scissor: [0, 0, 8, 4],
            transform: None,
        }
    }

    /// A shape spelled by a judged transform: guest clip
    /// positions corrected by its clip factors, viewport
    /// and scissor bound from its rectangles.
    fn transformed(
        clear: [f32; 4],
        guest_positions: [[f32; 4]; 3],
        colour: [f32; 4],
        transform: DrawTransform,
    ) -> Self {
        let (width, height) = transform.context.target_extent();
        Self {
            width,
            height,
            clear,
            triangles: vec![guest_positions.map(|position| {
                let corrected = transform.clip.apply(position);
                [corrected[0] / corrected[3], corrected[1] / corrected[3]]
            })],
            colour,
            viewport: transform.viewport,
            scissor: transform.scissor,
            transform: Some(transform),
        }
    }
}

/// Record one pixel shape through the refounded scene
/// lifecycle on the shared device: prerender transitions
/// the offscreen image, render clears and draws the
/// shape's triangles under its viewport and scissor, the
/// pair submits in order, pixels read back exact. Guest
/// shaders, attributes and textures join when recording
/// wires to guest scenes; geometry state already spells
/// through the judged transform.
fn refounded_pixels(shape: &RefoundedShape) -> Option<Vec<u8>> {
    use ash::vk;
    let (width, height) = (shape.width, shape.height);
    let (clear, colour) = (shape.clear, shape.colour);
    let triangle = (!shape.triangles.is_empty()).then(|| (shape.triangles.clone(), colour));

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
                    width,
                    height,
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
                .width(width)
                .height(height)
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
    if let Some((triangles, colour)) = &triangle {
        let positions: Vec<[f32; 2]> = triangles.iter().flatten().copied().collect();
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
        let spelled: Vec<String> = positions
            .iter()
            .map(|position| format!("vec2<f32>({}, {})", position[0], position[1]))
            .collect();
        let vertex_wgsl = format!(
            "@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {{\n\
             var pos = array<vec2<f32>, {}>({});\n\
             return vec4<f32>(pos[i], 0.0, 1.0); }}",
            positions.len(),
            spelled.join(", ")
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
                            .viewport_count(1)
                            .scissor_count(1),
                    )
                    .dynamic_state(
                        &vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&[
                            vk::DynamicState::VIEWPORT,
                            vk::DynamicState::SCISSOR,
                        ]),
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
                .size((width * height * 4) as u64)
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
    match &shape.transform {
        Some(transform) => recorder
            .begin_transformed(transform.context)
            .expect("begin transformed"),
        None => recorder.begin().expect("begin"),
    }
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
                        width,
                        height,
                    },
                })
                .clear_values(&[vk::ClearValue {
                    color: vk::ClearColorValue { float32: clear },
                }]),
            vk::SubpassContents::INLINE,
        );
    }
    recorder.begin_pass().expect("pass");
    if let Some((triangles, _)) = &triangle {
        unsafe {
            device.cmd_bind_pipeline(render, vk::PipelineBindPoint::GRAPHICS, pipeline);
            device.cmd_set_viewport(
                render,
                0,
                &[vk::Viewport {
                    x: shape.viewport[0],
                    y: shape.viewport[1],
                    width: shape.viewport[2],
                    height: shape.viewport[3],
                    min_depth: 0.0,
                    max_depth: 1.0,
                }],
            );
            device.cmd_set_scissor(
                render,
                0,
                &[vk::Rect2D {
                    offset: vk::Offset2D {
                        x: shape.scissor[0],
                        y: shape.scissor[1],
                    },
                    extent: vk::Extent2D {
                        width: shape.scissor[2] as u32,
                        height: shape.scissor[3] as u32,
                    },
                }],
            );
            device.cmd_draw(render, (triangles.len() * 3) as u32, 1, 0, 0);
        }
        match &shape.transform {
            Some(transform) => assert_eq!(recorder.note_transformed_draw(transform), Ok(0)),
            None => assert_eq!(recorder.note_draw(), Ok(0)),
        }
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
                    width,
                    height,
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
                (width * height * 4) as u64,
                vk::MemoryMapFlags::empty(),
            )
            .expect("map readback");
        let pixels =
            std::slice::from_raw_parts(mapped.cast::<u8>(), (width * height * 4) as usize).to_vec();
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
    let Some(refounded) = refounded_pixels(&RefoundedShape::plain([1.0, 0.0, 0.0, 1.0], None))
    else {
        return;
    };
    let diff = report.record_pixels(8, 4, &proven, &refounded);
    assert!(diff.agrees(), "clear-only pixel difference: {diff:?}");

    // Fullscreen triangle: the solid guest draw against
    // the same triangle through the new lifecycle.
    let proven = proven_pixels(&device, &scene(vec![draw(colour)]), [0.0, 0.0, 0.0, 1.0]);
    let refounded = refounded_pixels(&RefoundedShape::plain(
        [0.0, 0.0, 0.0, 1.0],
        Some(([[-1.0, -1.0], [3.0, -1.0], [-1.0, 3.0]], colour)),
    ))
    .expect("device opened for the clear shape");
    let diff = report.record_pixels(8, 4, &proven, &refounded);
    assert!(
        diff.agrees(),
        "fullscreen triangle pixel difference: {diff:?}"
    );

    // Centred triangle over a red clear: coverage edges
    // and the vertical sense, not only a filled picture.
    // The guest positions are Y-up and the proven picture
    // flips them into framebuffer rows; the refounded
    // spelling takes the flip from the judged transform,
    // spelled once in `transform`.
    let guest_positions = [
        [-0.5, -0.5, 0.0, 1.0],
        [0.5, -0.5, 0.0, 1.0],
        [0.0, 0.5, 0.0, 1.0],
    ];
    let mut centred = draw(colour);
    centred.gxp.as_mut().expect("gxp").vertices = vertices_at(guest_positions, colour).into();
    let proven = proven_pixels(&device, &scene(vec![centred]), [1.0, 0.0, 0.0, 1.0]);
    let transform = judge(
        SceneTransform {
            orientation: Orientation::Identity,
            guest_extent: (8, 4),
            scale: 1,
            viewport_limits: super::super::transform::ViewportLimits::FLOOR,
        },
        &GuestGeometry {
            viewport_enable: 0,
            viewport: [4.0, 4.0, 2.0, -2.0, 0.5, 0.5],
            region_clip: RegionClip {
                mode: RegionClip::NONE,
                rect: [0; 4],
            },
        },
    )
    .expect("centred transform");
    let refounded = refounded_pixels(&RefoundedShape::transformed(
        [1.0, 0.0, 0.0, 1.0],
        guest_positions,
        colour,
        transform,
    ))
    .expect("device opened for the clear shape");
    let diff = report.record_pixels(8, 4, &proven, &refounded);
    assert!(diff.agrees(), "centred triangle pixel difference: {diff:?}");

    eprintln!("{}", report.summary());
    assert_eq!(report.pixel_shapes(), 3);
    assert_eq!(report.differing_pixels(), 0);
    assert_eq!(report.differing_bytes(), 0);
}

/// One guest geometry shape spelled both ways: the proven
/// renderer judges the guest descriptor, the refounded
/// lifecycle records the same guest positions under the
/// judged transform. Exact pixels or the shape names its
/// first differing pixel.
fn guest_shape_agrees(
    report: &mut DualRunReport,
    device: &Device,
    name: &str,
    guest_positions: [[f32; 4]; 3],
    viewport: [f32; 6],
    viewport_enable: u32,
    region_clip: RegionClip,
) {
    let colour = [0.25, 0.5, 0.75, 1.0];
    let clear = [1.0, 0.0, 0.0, 1.0];
    let mut guest = draw(colour);
    {
        let gxp = guest.gxp.as_mut().expect("gxp");
        gxp.vertices = vertices_at(guest_positions, colour).into();
        gxp.viewport = viewport;
        gxp.viewport_enable = viewport_enable;
    }
    guest.viewport = viewport;
    guest.viewport_enable = viewport_enable;
    guest.region_clip = region_clip;
    let proven = proven_pixels(device, &scene(vec![guest]), clear);
    let transform = judge(
        SceneTransform {
            orientation: Orientation::Identity,
            guest_extent: (8, 4),
            scale: 1,
            viewport_limits: super::super::transform::ViewportLimits::FLOOR,
        },
        &GuestGeometry {
            viewport_enable,
            viewport,
            region_clip,
        },
    )
    .expect("judged transform");
    let refounded = refounded_pixels(&RefoundedShape::transformed(
        clear,
        guest_positions,
        colour,
        transform,
    ))
    .expect("device opened for the guest shape");
    let diff = report.record_pixels(8, 4, &proven, &refounded);
    assert!(diff.agrees(), "{name} pixel difference: {diff:?}");
}

#[test]
fn transform_pixels_agree_exactly() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut report = DualRunReport::new();
    let no_clip = RegionClip {
        mode: RegionClip::NONE,
        rect: [0; 4],
    };
    let triangle = [
        [-0.75, 0.75, 0.0, 1.0],
        [0.75, 0.75, 0.0, 1.0],
        [0.0, -0.75, 0.0, 1.0],
    ];

    // Mirrored pass: positive yScale in a top-left quarter
    // viewport. The rectangle stands, the sense flips.
    guest_shape_agrees(
        &mut report,
        &device,
        "mirrored viewport",
        triangle,
        [2.0, 2.0, 1.0, 1.0, 0.5, 0.5],
        0,
        no_clip,
    );
    // Negative xScale in the bottom-right quarter: the
    // magnitude spells the rectangle, no mirror rides it.
    guest_shape_agrees(
        &mut report,
        &device,
        "negative xScale viewport",
        triangle,
        [6.0, -2.0, 3.0, -1.0, 0.5, 0.5],
        0,
        no_clip,
    );
    // Region clip scissor, both enabled modes keeping the
    // inside of the inclusive rectangle.
    for (name, mode) in [
        ("region clip inside", RegionClip::INSIDE),
        ("region clip outside", RegionClip::OUTSIDE),
    ] {
        guest_shape_agrees(
            &mut report,
            &device,
            name,
            [
                [-1.0, -1.0, 0.0, 1.0],
                [3.0, -1.0, 0.0, 1.0],
                [-1.0, 3.0, 0.0, 1.0],
            ],
            [4.0, 4.0, 2.0, -2.0, 0.5, 0.5],
            0,
            RegionClip {
                mode,
                rect: [1, 1, 6, 2],
            },
        );
    }
    // A foreign region clip, written for a larger target,
    // is not honoured on either side.
    guest_shape_agrees(
        &mut report,
        &device,
        "foreign region clip",
        triangle,
        [4.0, 4.0, 2.0, -2.0, 0.5, 0.5],
        0,
        RegionClip {
            mode: RegionClip::INSIDE,
            rect: [0, 0, 1023, 127],
        },
    );
    // Disabled viewport: positions stand in window pixels,
    // y down, the stale registers ignored.
    guest_shape_agrees(
        &mut report,
        &device,
        "window pixels",
        [
            [1.0, 1.0, 0.0, 1.0],
            [7.0, 1.0, 0.0, 1.0],
            [4.0, 3.0, 0.0, 1.0],
        ],
        [4.0, 4.0, 2.0, -2.0, 0.5, 0.5],
        SCE_GXM_VIEWPORT_DISABLED,
        no_clip,
    );

    // Orientation, all eight, against the proven present
    // transform spelling and in pixels: an asymmetric
    // rectangle drawn into the image extent (portrait
    // under the quarter turns) through the inverse
    // orientation once, then placed on the display by the
    // engine's transform, must land byte-identical to the
    // identity picture.
    let colour = [0.25, 0.5, 0.75, 1.0];
    let clear = [1.0, 0.0, 0.0, 1.0];
    // Display rectangle x 1..5, y 1..3 of 8x4, in display
    // clip space (x right, y down).
    let rect = [[-0.75, -0.5], [0.25, -0.5], [0.25, 0.5], [-0.75, 0.5]];
    let quad = |corners: [[f32; 2]; 4]| {
        vec![
            [corners[0], corners[1], corners[2]],
            [corners[0], corners[2], corners[3]],
        ]
    };
    let reference = refounded_pixels(&RefoundedShape {
        width: 8,
        height: 4,
        clear,
        triangles: quad(rect),
        colour,
        viewport: [0.0, 0.0, 8.0, 4.0],
        scissor: [0, 0, 8, 4],
        transform: None,
    })
    .expect("identity picture");
    for orientation in Orientation::ALL {
        // The proven spelling, flag and inverse alike.
        let proven = crate::vulkan::PresentTransform::from_flag(
            ash::vk::SurfaceTransformFlagsKHR::from_raw(orientation.flag_bits()),
        )
        .expect("proven orientation");
        assert_eq!(proven.swaps_axes(), orientation.swaps_axes());
        for point in [[-1.0, -1.0], [0.25, 0.75]] {
            assert_eq!(proven.inverse_clip(point), orientation.inverse_clip(point));
            assert_eq!(proven.apply_clip(point), orientation.apply_clip(point));
        }
        let (image_width, image_height) = orientation.image_extent((8, 4));
        let image = refounded_pixels(&RefoundedShape {
            width: image_width,
            height: image_height,
            clear,
            triangles: quad(rect.map(|corner| orientation.inverse_clip(corner))),
            colour,
            viewport: [0.0, 0.0, image_width as f32, image_height as f32],
            scissor: [0, 0, image_width as i32, image_height as i32],
            transform: None,
        })
        .expect("oriented picture");
        // The engine places each image pixel on the
        // display; walk the display and read the image
        // pixel whose centre the inverse orientation
        // names.
        let mut placed = vec![0u8; 8 * 4 * 4];
        for y in 0..4u32 {
            for x in 0..8u32 {
                let display = [
                    -1.0 + (2 * x + 1) as f32 / 8.0,
                    -1.0 + (2 * y + 1) as f32 / 4.0,
                ];
                let at = orientation.inverse_clip(display);
                let ix = ((at[0] + 1.0) * image_width as f32 / 2.0).floor() as u32;
                let iy = ((at[1] + 1.0) * image_height as f32 / 2.0).floor() as u32;
                let from = ((iy * image_width + ix) * 4) as usize;
                let to = ((y * 8 + x) * 4) as usize;
                placed[to..to + 4].copy_from_slice(&image[from..from + 4]);
            }
        }
        let diff = report.record_pixels(8, 4, &reference, &placed);
        assert!(
            diff.agrees(),
            "{orientation:?} placed picture difference: {diff:?}"
        );
    }

    eprintln!("{}", report.summary());
    assert_eq!(report.pixel_shapes(), 6 + 8);
    assert_eq!(report.differing_pixels(), 0);
    assert_eq!(report.differing_bytes(), 0);
}
