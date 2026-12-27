//! Dual-run shader shapes, written from zero for the
//! refounded renderer: the same module sources through
//! the proven translation and through `shader`, comparing
//! SPIR-V words exactly where the spelling is the same
//! judgement, the binding layout against the proven
//! guest set bindings, and pixels on lavapipe where a
//! shape records. A difference here is a graphics
//! difference, never averaged away.

use super::*;
use crate::gxm::{ZFix, inject_clip_fixup};
use crate::vulkan::descriptors::guest_set_bindings;
use crate::vulkan::shader::{wgsl_to_spirv, wgsl_to_spirv_entry};

fn device() -> ShaderDevice {
    ShaderDevice {
        shader_float16: true,
        depth_clamp: true,
        spirv_1_3: true,
    }
}

/// The proven guest translation, composed as its pipeline
/// cache composes it: clip fixup for Vulkan, diagnostics
/// hoisted, entry selection for an elided fragment.
fn proven_guest_words(source: &str, spelling: Spelling) -> Vec<u32> {
    let cut = if spelling.fragment_elided {
        match source.find("\nstruct FsIn {") {
            Some(at) => &source[..at],
            None => source,
        }
    } else {
        source
    };
    let patched = inject_clip_fixup(
        cut,
        ZFix::Viewport,
        true,
        false,
        None,
        true,
        Some(!spelling.depth_clamp.pipeline_enable()),
    )
    .expect("proven clip fixup");
    let hoisted = vitars_shader::wgsl::hoist_diagnostics(&patched);
    wgsl_to_spirv_entry(&hoisted, spelling.fragment_elided.then_some("vs_main"))
        .expect("proven words")
}

const GUEST: &str = "struct GxpDepth { range: vec4<f32>, fit: vec4<f32>, \
     vp: vec4<f32>, tex_bias: array<vec4<f32>, 4> };\n\
     @group(3) @binding(0) var<uniform> gxp_depth: GxpDepth;\n\
     struct VsOut { @builtin(position) position: vec4<f32>, \
                    @location(0) colour: vec4<f32> }\n\
     @vertex fn vs_main(@location(0) position: vec4<f32>) -> VsOut {\n\
     \x20 var out: VsOut;\n\
     \x20 out.position = position;\n\
     \x20 out.colour = vec4<f32>(1.0, 0.5, 0.25, 1.0);\n\
     \x20 return out;\n}\n\
     struct FsIn { @location(0) colour: vec4<f32> }\n\
     @fragment fn fs_main(in: FsIn) -> @location(0) vec4<f32> { return in.colour; }";

#[test]
fn plain_module_words_match_the_proven_translation_exactly() {
    let shapes = [
        (
            "plain pair",
            "@vertex fn vs_main() -> @builtin(position) vec4<f32> \
                 { return vec4<f32>(0.0); }\n\
             @fragment fn fs_main() -> @location(0) vec4<f32> \
                 { return vec4<f32>(1.0); }",
        ),
        (
            "f16 pair",
            "enable f16;\n\
             @vertex fn vs_main() -> @builtin(position) vec4<f32> \
                 { return vec4<f32>(0.0); }\n\
             @fragment fn fs_main(@location(0) v: f32) \
                 -> @location(0) vec4<f32> { \
                 return vec4<f32>(f32(f16(v))); }",
        ),
        (
            "loop pair",
            "@group(0) @binding(0) var<uniform> n: u32;\n\
             @vertex fn vs_main() -> @builtin(position) vec4<f32> \
                 { return vec4<f32>(0.0); }\n\
             @fragment fn fs_main(@location(0) v: f32) \
                 -> @location(0) vec4<f32> { \
                 var acc = v; var k = 0u; \
                 loop { if (k >= n) { break; } acc = acc * 1.0001 + v; k += 1u; } \
                 return vec4<f32>(acc); }",
        ),
        (
            "dual-source pair",
            "enable dual_source_blending;\n\
             struct Out { @location(0) @blend_src(0) g: vec4<f32>, \
                          @location(0) @blend_src(1) f: vec4<f32> }\n\
             @vertex fn vs_main() -> @builtin(position) vec4<f32> \
                 { return vec4<f32>(0.0); }\n\
             @fragment fn fs_main() -> Out \
                 { return Out(vec4<f32>(1.0), vec4<f32>(0.5)); }",
        ),
        ("trivial fragment", TRIVIAL_FRAGMENT_WGSL),
    ];
    for (name, wgsl) in shapes {
        assert_eq!(
            translate(wgsl, None).expect("refounded words"),
            wgsl_to_spirv(wgsl).expect("proven words"),
            "{name} words differ"
        );
    }
    // One named entry alone, the elided spelling.
    let pair = "@group(0) @binding(0) var<uniform> n: f32;\n\
         @vertex fn vs_main() -> @builtin(position) vec4<f32> \
             { return vec4<f32>(0.0); }\n\
         @fragment fn fs_main() -> @location(0) vec4<f32> \
             { return vec4<f32>(n); }";
    assert_eq!(
        translate(pair, Some(Entry::Vertex("vs_main"))).expect("refounded entry"),
        wgsl_to_spirv_entry(pair, Some("vs_main")).expect("proven entry"),
    );
}

#[test]
fn guest_module_words_match_the_proven_spelling() {
    for depth_clamp in [DepthClamp::Rasteriser, DepthClamp::ShaderVertex] {
        for fragment_elided in [false, true] {
            let spelling = Spelling {
                depth_clamp,
                fragment_elided,
                dest: DestInput::None,
            };
            let refounded = translate_guest(GUEST, spelling, device()).expect("refounded guest");
            let proven = proven_guest_words(GUEST, spelling);
            assert_eq!(
                refounded, proven,
                "guest words differ: {depth_clamp:?} elided={fragment_elided}"
            );
        }
    }
}

#[test]
fn the_binding_layout_matches_the_proven_guest_sets() {
    use ash::vk;
    let kind = |kind: DescriptorKind| match kind {
        DescriptorKind::Uniform => vk::DescriptorType::UNIFORM_BUFFER,
        DescriptorKind::UniformDynamic => vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC,
        DescriptorKind::Storage => vk::DescriptorType::STORAGE_BUFFER,
        DescriptorKind::StorageDynamic => vk::DescriptorType::STORAGE_BUFFER_DYNAMIC,
        DescriptorKind::SampledImage => vk::DescriptorType::SAMPLED_IMAGE,
        DescriptorKind::Sampler => vk::DescriptorType::SAMPLER,
        DescriptorKind::InputAttachment => vk::DescriptorType::INPUT_ATTACHMENT,
    };
    let stage = |stage: Stage| match stage {
        Stage::Vertex => vk::ShaderStageFlags::VERTEX,
        Stage::Fragment => vk::ShaderStageFlags::FRAGMENT,
        Stage::Both => vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
    };
    let shapes = [
        BindingShape::default(),
        BindingShape {
            vertex_sa_lanes: 16,
            fragment_sa_lanes: 8,
            mem_windows: [Some(true), Some(false)],
            fragment_samplers: 3,
            vertex_samplers: 2,
            needs_dest: true,
            dest_input: true,
            max_uniform_dynamic: 2,
            max_storage_dynamic: 1,
        },
        BindingShape {
            vertex_sa_lanes: 0,
            fragment_sa_lanes: 4,
            mem_windows: [None, Some(true)],
            fragment_samplers: 1,
            vertex_samplers: 0,
            needs_dest: true,
            dest_input: false,
            max_uniform_dynamic: 1,
            max_storage_dynamic: 4,
        },
        BindingShape {
            vertex_sa_lanes: 4,
            fragment_sa_lanes: 0,
            mem_windows: [Some(false), None],
            fragment_samplers: 0,
            vertex_samplers: 1,
            needs_dest: false,
            dest_input: false,
            max_uniform_dynamic: 8,
            max_storage_dynamic: 0,
        },
    ];
    for shape in shapes {
        let judged = guest_bindings(&shape);
        let (proven, dynamic) = guest_set_bindings(
            shape.max_uniform_dynamic,
            shape.max_storage_dynamic,
            shape.vertex_sa_lanes,
            shape.fragment_sa_lanes,
            shape.mem_windows,
            shape.fragment_samplers,
            shape.vertex_samplers,
            shape.needs_dest,
            shape.dest_input,
        );
        assert_eq!(judged.dynamic, dynamic, "{shape:?}");
        for set in 0..4 {
            let refounded: Vec<_> = judged.sets[set]
                .iter()
                .map(|binding| (binding.binding, kind(binding.kind), stage(binding.stage)))
                .collect();
            assert_eq!(refounded, proven[set], "set {set} of {shape:?}");
        }
    }
}

/// One guest pixel shape: positions baked into the module
/// source, the clip block lanes the draw binds, and the
/// spelling both sides translate under.
#[derive(Clone, Copy)]
struct PixelShape {
    name: &'static str,
    positions: [[f32; 4]; 3],
    /// range, fit, vp lanes of the clip block.
    clip_block: [[f32; 4]; 3],
    depth_clamp: DepthClamp,
}

fn guest_source(positions: [[f32; 4]; 3]) -> String {
    let spelled: Vec<String> = positions
        .iter()
        .map(|p| format!("vec4<f32>({}, {}, {}, {})", p[0], p[1], p[2], p[3]))
        .collect();
    format!(
        "struct GxpDepth {{ range: vec4<f32>, fit: vec4<f32>, \
             vp: vec4<f32>, tex_bias: array<vec4<f32>, 4> }};\n\
         @group(3) @binding(0) var<uniform> gxp_depth: GxpDepth;\n\
         struct VsOut {{ @builtin(position) position: vec4<f32>, \
                        @location(0) colour: vec4<f32> }}\n\
         @vertex fn vs_main(@builtin(vertex_index) i: u32) -> VsOut {{\n\
         \x20 var pos = array<vec4<f32>, 3>({});\n\
         \x20 var out: VsOut;\n\
         \x20 out.position = pos[i];\n\
         \x20 out.colour = vec4<f32>(1.0, 0.5, 0.25, 1.0);\n\
         \x20 return out;\n}}\n\
         @fragment fn fs_main(@location(0) colour: vec4<f32>) \
             -> @location(0) vec4<f32> {{ return colour; }}",
        spelled.join(", ")
    )
}

#[test]
fn guest_pixel_shapes_match_the_proven_picture_on_a_device() {
    // Ordinary clip space, identity depth, y sense +1.
    let ordinary = PixelShape {
        name: "ordinary",
        positions: [
            [-0.75, -0.75, 0.5, 1.0],
            [0.75, -0.75, 0.5, 1.0],
            [0.0, 0.75, 0.5, 1.0],
        ],
        clip_block: [
            [0.0, 1.0, 1.0, 3.0],
            [0.0, 0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
        ],
        depth_clamp: DepthClamp::Rasteriser,
    };
    // Negative w in front of the camera, flip-w correction.
    let flip_w = PixelShape {
        name: "flip w",
        positions: [
            [-0.75, -0.75, -0.5, -1.0],
            [0.75, -0.75, -0.5, -1.0],
            [0.0, 0.75, -0.5, -1.0],
        ],
        clip_block: [
            [0.0, 1.0, 2.0, 3.0],
            [0.0, 0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
        ],
        depth_clamp: DepthClamp::Rasteriser,
    };
    // The same geometry under whole-vector negation: a
    // different render from flip-w, pinned apart.
    let negate = PixelShape {
        name: "negate whole",
        clip_block: [
            [0.0, 1.0, -1.0, 3.0],
            [0.0, 0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
        ],
        ..flip_w
    };
    // Window pixels over an 8x4 target, viewport disabled.
    let window = PixelShape {
        name: "window pixels",
        positions: [
            [1.0, 3.5, 0.5, 1.0],
            [7.0, 3.5, 0.5, 1.0],
            [4.0, 0.5, 0.5, 1.0],
        ],
        clip_block: [
            [0.0, 1.0, 1.0, 3.0],
            [0.0, 0.0, 1.0, 0.0],
            [1.0, 1.0, 2.0 / 8.0, 2.0 / 4.0],
        ],
        depth_clamp: DepthClamp::Rasteriser,
    };
    // Depth past the far plane: the shader clamp arm
    // keeps the triangle, the rasteriser arm keeps it
    // per fragment, and both pictures must agree with
    // the proven spelling of each arm.
    let clamped_shader = PixelShape {
        name: "depth clamp in shader",
        positions: [
            [-0.75, -0.75, 2.0, 1.0],
            [0.75, -0.75, 2.0, 1.0],
            [0.0, 0.75, 2.0, 1.0],
        ],
        clip_block: ordinary.clip_block,
        depth_clamp: DepthClamp::ShaderVertex,
    };
    let clamped_rasteriser = PixelShape {
        name: "depth clamp in rasteriser",
        positions: clamped_shader.positions,
        clip_block: ordinary.clip_block,
        depth_clamp: DepthClamp::Rasteriser,
    };
    let shapes = [
        ordinary,
        flip_w,
        negate,
        window,
        clamped_shader,
        clamped_rasteriser,
    ];
    let mut pictures = Vec::new();
    for shape in &shapes {
        let spelling = Spelling {
            depth_clamp: shape.depth_clamp,
            fragment_elided: false,
            dest: DestInput::None,
        };
        let source = guest_source(shape.positions);
        let refounded_words =
            translate_guest(&source, spelling, device()).expect("refounded words");
        let proven_words = proven_guest_words(&source, spelling);
        assert_eq!(refounded_words, proven_words, "{} words", shape.name);
        let Some(refounded) = render(&refounded_words, shape) else {
            return; // no device and none required: words above still ran
        };
        let proven = render(&proven_words, shape).expect("device for proven");
        assert_eq!(refounded, proven, "{} pixels differ", shape.name);
        assert!(
            refounded.chunks(4).any(|px| px != [0, 0, 0, 255]),
            "{} drew nothing",
            shape.name
        );
        pictures.push((shape.name, refounded));
    }
    // Flip-w and negate-whole are different renders of
    // the same geometry, and the depth-clamp arms land
    // on the same picture for a flat triangle.
    let picture = |name: &str| {
        &pictures
            .iter()
            .find(|(shape, _)| *shape == name)
            .expect("shape ran")
            .1
    };
    assert_ne!(picture("flip w"), picture("negate whole"));
    assert_eq!(
        picture("depth clamp in shader"),
        picture("depth clamp in rasteriser")
    );
}

/// Record one shape's words on a real device and read
/// the 8x4 picture back exact. `None` only where no
/// Vulkan device exists and none is required.
fn render(words: &[u32], shape: &PixelShape) -> Option<Vec<u8>> {
    use ash::vk;
    let (width, height) = (8u32, 4u32);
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
    let features = unsafe { instance.get_physical_device_features(physical) };
    let depth_clamp = shape.depth_clamp.pipeline_enable() && features.depth_clamp == vk::TRUE;
    if shape.depth_clamp.pipeline_enable() {
        assert!(
            depth_clamp || !required,
            "device has no depth-clamp feature for the rasteriser arm"
        );
        if !depth_clamp {
            unsafe { instance.destroy_instance(None) };
            return None;
        }
    }
    let priorities = [1.0f32];
    let enabled = vk::PhysicalDeviceFeatures::default().depth_clamp(depth_clamp);
    let device = unsafe {
        instance.create_device(
            physical,
            &vk::DeviceCreateInfo::default()
                .queue_create_infos(&[vk::DeviceQueueCreateInfo::default()
                    .queue_family_index(family)
                    .queue_priorities(&priorities)])
                .enabled_features(&enabled),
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

    // The clip block at set 3 binding 0, empty layouts
    // before it so the set number stands.
    let clip_bytes: Vec<u8> = shape
        .clip_block
        .iter()
        .chain(std::iter::repeat_n(&[0.0f32; 4], 4))
        .flatten()
        .flat_map(|lane| lane.to_le_bytes())
        .collect();
    let uniform = unsafe {
        device.create_buffer(
            &vk::BufferCreateInfo::default()
                .size(clip_bytes.len() as u64)
                .usage(vk::BufferUsageFlags::UNIFORM_BUFFER),
            None,
        )
    }
    .expect("uniform buffer");
    let uniform_memory = allocate(
        unsafe { device.get_buffer_memory_requirements(uniform) },
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    );
    unsafe { device.bind_buffer_memory(uniform, uniform_memory, 0) }.expect("bind uniform");
    let mapped = unsafe {
        device.map_memory(
            uniform_memory,
            0,
            clip_bytes.len() as u64,
            vk::MemoryMapFlags::empty(),
        )
    }
    .expect("map uniform") as *mut u8;
    unsafe { std::ptr::copy_nonoverlapping(clip_bytes.as_ptr(), mapped, clip_bytes.len()) };
    unsafe { device.unmap_memory(uniform_memory) };

    let empty_layout = unsafe {
        device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default(), None)
    }
    .expect("empty layout");
    let clip_layout = unsafe {
        device.create_descriptor_set_layout(
            &vk::DescriptorSetLayoutCreateInfo::default().bindings(&[
                vk::DescriptorSetLayoutBinding::default()
                    .binding(CLIP_BLOCK.binding)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT),
            ]),
            None,
        )
    }
    .expect("clip layout");
    let pool = unsafe {
        device.create_descriptor_pool(
            &vk::DescriptorPoolCreateInfo::default()
                .pool_sizes(&[vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::UNIFORM_BUFFER)
                    .descriptor_count(1)])
                .max_sets(1),
            None,
        )
    }
    .expect("descriptor pool");
    let set = unsafe {
        device.allocate_descriptor_sets(
            &vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(pool)
                .set_layouts(&[clip_layout]),
        )
    }
    .expect("descriptor set")[0];
    let buffer_info = [vk::DescriptorBufferInfo::default()
        .buffer(uniform)
        .offset(0)
        .range(clip_bytes.len() as u64)];
    unsafe {
        device.update_descriptor_sets(
            &[vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(CLIP_BLOCK.binding)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .buffer_info(&buffer_info)],
            &[],
        )
    };

    let module = unsafe {
        device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(words), None)
    }
    .expect("shader module");
    let layout = unsafe {
        device.create_pipeline_layout(
            &vk::PipelineLayoutCreateInfo::default().set_layouts(&[
                empty_layout,
                empty_layout,
                empty_layout,
                clip_layout,
            ]),
            None,
        )
    }
    .expect("pipeline layout");
    let (vs_name, fs_name) = (c"vs_main", c"fs_main");
    let pipeline = unsafe {
        device.create_graphics_pipelines(
            vk::PipelineCache::null(),
            &[vk::GraphicsPipelineCreateInfo::default()
                .stages(&[
                    vk::PipelineShaderStageCreateInfo::default()
                        .stage(vk::ShaderStageFlags::VERTEX)
                        .module(module)
                        .name(vs_name),
                    vk::PipelineShaderStageCreateInfo::default()
                        .stage(vk::ShaderStageFlags::FRAGMENT)
                        .module(module)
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
                    &vk::PipelineDynamicStateCreateInfo::default()
                        .dynamic_states(&[vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR]),
                )
                .rasterization_state(
                    &vk::PipelineRasterizationStateCreateInfo::default()
                        .polygon_mode(vk::PolygonMode::FILL)
                        .cull_mode(vk::CullModeFlags::NONE)
                        .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
                        .depth_clamp_enable(depth_clamp)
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

    let readback = unsafe {
        device.create_buffer(
            &vk::BufferCreateInfo::default()
                .size((width * height * 4) as u64)
                .usage(vk::BufferUsageFlags::TRANSFER_DST),
            None,
        )
    }
    .expect("readback buffer");
    let readback_memory = allocate(
        unsafe { device.get_buffer_memory_requirements(readback) },
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    );
    unsafe { device.bind_buffer_memory(readback, readback_memory, 0) }.expect("bind readback");

    let command_pool = unsafe {
        device.create_command_pool(
            &vk::CommandPoolCreateInfo::default().queue_family_index(family),
            None,
        )
    }
    .expect("command pool");
    let command = unsafe {
        device.allocate_command_buffers(
            &vk::CommandBufferAllocateInfo::default()
                .command_pool(command_pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1),
        )
    }
    .expect("command buffer")[0];
    unsafe {
        device
            .begin_command_buffer(command, &vk::CommandBufferBeginInfo::default())
            .expect("begin");
        device.cmd_pipeline_barrier(
            command,
            vk::PipelineStageFlags::TOP_OF_PIPE,
            vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(image)
                .subresource_range(colour_range)],
        );
        device.cmd_begin_render_pass(
            command,
            &vk::RenderPassBeginInfo::default()
                .render_pass(render_pass)
                .framebuffer(framebuffer)
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent: vk::Extent2D { width, height },
                })
                .clear_values(&[vk::ClearValue {
                    color: vk::ClearColorValue {
                        float32: [0.0, 0.0, 0.0, 1.0],
                    },
                }]),
            vk::SubpassContents::INLINE,
        );
        device.cmd_bind_pipeline(command, vk::PipelineBindPoint::GRAPHICS, pipeline);
        device.cmd_bind_descriptor_sets(
            command,
            vk::PipelineBindPoint::GRAPHICS,
            layout,
            CLIP_BLOCK.set,
            &[set],
            &[],
        );
        device.cmd_set_viewport(
            command,
            0,
            &[vk::Viewport {
                x: 0.0,
                y: 0.0,
                width: width as f32,
                height: height as f32,
                min_depth: 0.0,
                max_depth: 1.0,
            }],
        );
        device.cmd_set_scissor(
            command,
            0,
            &[vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D { width, height },
            }],
        );
        device.cmd_draw(command, 3, 1, 0, 0);
        device.cmd_end_render_pass(command);
        device.cmd_pipeline_barrier(
            command,
            vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
            vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(image)
                .subresource_range(colour_range)],
        );
        device.cmd_copy_image_to_buffer(
            command,
            image,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            readback,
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
        device.end_command_buffer(command).expect("end");
        let fence = device
            .create_fence(&vk::FenceCreateInfo::default(), None)
            .expect("fence");
        device
            .queue_submit(
                queue,
                &[vk::SubmitInfo::default().command_buffers(&[command])],
                fence,
            )
            .expect("submit");
        device
            .wait_for_fences(&[fence], true, u64::MAX)
            .expect("wait");
        device.destroy_fence(fence, None);
    }
    let mapped = unsafe {
        device.map_memory(
            readback_memory,
            0,
            (width * height * 4) as u64,
            vk::MemoryMapFlags::empty(),
        )
    }
    .expect("map readback") as *const u8;
    let pixels =
        unsafe { std::slice::from_raw_parts(mapped, (width * height * 4) as usize) }.to_vec();
    unsafe {
        device.unmap_memory(readback_memory);
        device.destroy_command_pool(command_pool, None);
        device.destroy_buffer(readback, None);
        device.free_memory(readback_memory, None);
        device.destroy_pipeline(pipeline, None);
        device.destroy_pipeline_layout(layout, None);
        device.destroy_shader_module(module, None);
        device.destroy_descriptor_pool(pool, None);
        device.destroy_descriptor_set_layout(clip_layout, None);
        device.destroy_descriptor_set_layout(empty_layout, None);
        device.destroy_buffer(uniform, None);
        device.free_memory(uniform_memory, None);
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
