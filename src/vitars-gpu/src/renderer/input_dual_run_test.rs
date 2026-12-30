//! Dual-run input-attachment shapes, written from zero
//! for the refounded renderer: the same gate facts,
//! module sources and pass spellings through the proven
//! judgement and through `input`, comparing the gate
//! answer and seam order, the rewritten SPIR-V words
//! exactly, refusals whole, and pixels on lavapipe
//! where a reader draw consumes an earlier draw
//! through the attachment itself. A difference here is
//! a graphics difference, never averaged away.

use super::*;
use crate::gxm::{ZFix, inject_clip_fixup};
use crate::renderer::shader::{
    DepthClamp, DestInput, ShaderDevice, Spelling, translate, translate_guest,
};
use crate::vulkan::scene_gates::DestInputGate;
use crate::vulkan::shader::{dest_input_spirv, wgsl_to_spirv, wgsl_to_spirv_entry};

#[test]
fn the_gate_matches_the_proven_gate_and_seam_order() {
    // At one sample the gate is the proven gate whole.
    // At two or four it widens past it deliberately:
    // the multisampled reader reads in place where
    // every other fact allows, and the proven gate's
    // single-sample denial is the only difference.
    for depth_only in [false, true] {
        for samples in [1, 2, 4] {
            for raw_colour in [false, true] {
                for per_stage in [0, 1, 2] {
                    for set in [0, 1] {
                        for enabled_answer in [false, true] {
                            for format_answer in [false, true] {
                                for reader_answer in [false, true] {
                                    let at = format!(
                                        "depth_only={depth_only} samples={samples} \
                                         raw={raw_colour} per_stage={per_stage} set={set} \
                                         enabled={enabled_answer} format={format_answer} \
                                         reader={reader_answer}"
                                    );
                                    let mine_seams = std::cell::RefCell::new(Vec::new());
                                    let mine = InputGate {
                                        depth_only,
                                        samples,
                                        raw_colour,
                                        per_stage_input_attachments: per_stage,
                                        set_input_attachments: set,
                                    }
                                    .allows(
                                        || {
                                            mine_seams.borrow_mut().push("enabled");
                                            enabled_answer
                                        },
                                        || {
                                            mine_seams.borrow_mut().push("format");
                                            format_answer
                                        },
                                        || {
                                            mine_seams.borrow_mut().push("reader");
                                            reader_answer
                                        },
                                    );
                                    let proven_seams = std::cell::RefCell::new(Vec::new());
                                    let proven = DestInputGate {
                                        depth_only,
                                        samples,
                                        raw_colour,
                                        per_stage_input_attachments: per_stage,
                                        set_input_attachments: set,
                                    }
                                    .allows(
                                        || {
                                            proven_seams.borrow_mut().push("enabled");
                                            enabled_answer
                                        },
                                        || {
                                            proven_seams.borrow_mut().push("format");
                                            format_answer
                                        },
                                        || {
                                            proven_seams.borrow_mut().push("reader");
                                            reader_answer
                                        },
                                    );
                                    if samples == 1 {
                                        assert_eq!(mine, proven, "{at}");
                                        assert_eq!(
                                            mine_seams.into_inner(),
                                            proven_seams.into_inner(),
                                            "seam order: {at}"
                                        );
                                    } else {
                                        assert_eq!(
                                            mine,
                                            !depth_only
                                                && enabled_answer
                                                && !raw_colour
                                                && format_answer
                                                && per_stage >= 1
                                                && set >= 1
                                                && reader_answer,
                                            "{at}"
                                        );
                                        assert!(!proven, "proven denies multisample: {at}");
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn the_required_usage_matches_the_proven_format_query() {
    use ash::vk;
    let mapped = [
        (
            ColourUsage::COLOUR_ATTACHMENT,
            vk::ImageUsageFlags::COLOR_ATTACHMENT,
        ),
        (
            ColourUsage::INPUT_ATTACHMENT,
            vk::ImageUsageFlags::INPUT_ATTACHMENT,
        ),
        (ColourUsage::TRANSFER_SRC, vk::ImageUsageFlags::TRANSFER_SRC),
        (ColourUsage::TRANSFER_DST, vk::ImageUsageFlags::TRANSFER_DST),
        (ColourUsage::SAMPLED, vk::ImageUsageFlags::SAMPLED),
    ]
    .iter()
    .filter(|(mine, _)| ColourUsage::REQUIRED_FOR_INPUT.contains(*mine))
    .fold(vk::ImageUsageFlags::empty(), |all, (_, proven)| {
        all | *proven
    });
    assert_eq!(
        mapped,
        vk::ImageUsageFlags::COLOR_ATTACHMENT
            | vk::ImageUsageFlags::INPUT_ATTACHMENT
            | vk::ImageUsageFlags::TRANSFER_SRC
            | vk::ImageUsageFlags::TRANSFER_DST
            | vk::ImageUsageFlags::SAMPLED
    );
}

#[test]
fn the_pass_spelling_matches_the_proven_pass() {
    use ash::vk;
    let layout = |layout: Layout| match layout {
        Layout::ColourAttachmentOptimal => vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        Layout::ShaderReadOnlyOptimal => vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        Layout::General => vk::ImageLayout::GENERAL,
    };
    let stages = |stages: Stages| {
        let mut out = vk::PipelineStageFlags::empty();
        if stages.0 & Stages::FRAGMENT_SHADER.0 != 0 {
            out |= vk::PipelineStageFlags::FRAGMENT_SHADER;
        }
        if stages.0 & Stages::COLOUR_ATTACHMENT_OUTPUT.0 != 0 {
            out |= vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT;
        }
        out
    };
    let accesses = |accesses: Accesses| {
        let mut out = vk::AccessFlags::empty();
        if accesses.0 & Accesses::COLOUR_ATTACHMENT_READ.0 != 0 {
            out |= vk::AccessFlags::COLOR_ATTACHMENT_READ;
        }
        if accesses.0 & Accesses::COLOUR_ATTACHMENT_WRITE.0 != 0 {
            out |= vk::AccessFlags::COLOR_ATTACHMENT_WRITE;
        }
        if accesses.0 & Accesses::INPUT_ATTACHMENT_READ.0 != 0 {
            out |= vk::AccessFlags::INPUT_ATTACHMENT_READ;
        }
        out
    };

    let plain = PassSpelling::judge(false);
    assert_eq!(
        layout(plain.colour.layout),
        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
    );
    assert!(plain.input.is_none() && plain.self_dependency.is_none());
    assert_eq!(
        layout(plain.dest_descriptor_layout),
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
    );

    let input = PassSpelling::judge(true);
    assert_eq!(input.colour.attachment, 0);
    assert_eq!(layout(input.colour.layout), vk::ImageLayout::GENERAL);
    let reference = input.input.expect("input reference");
    assert_eq!(
        (reference.attachment, layout(reference.layout)),
        (0, vk::ImageLayout::GENERAL)
    );
    assert_eq!(
        layout(input.dest_descriptor_layout),
        vk::ImageLayout::GENERAL
    );
    let dependency = input.self_dependency.expect("self-dependency");
    // The proven pass's self-dependency, field by field.
    assert_eq!(dependency.src_subpass, 0);
    assert_eq!(dependency.dst_subpass, 0);
    assert_eq!(
        stages(dependency.src_stages),
        vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
    );
    assert_eq!(
        stages(dependency.dst_stages),
        vk::PipelineStageFlags::FRAGMENT_SHADER | vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
    );
    assert_eq!(
        accesses(dependency.src_accesses),
        vk::AccessFlags::COLOR_ATTACHMENT_WRITE
    );
    assert_eq!(
        accesses(dependency.dst_accesses),
        vk::AccessFlags::INPUT_ATTACHMENT_READ
            | vk::AccessFlags::COLOR_ATTACHMENT_READ
            | vk::AccessFlags::COLOR_ATTACHMENT_WRITE
    );
    assert!(dependency.by_region);

    let barrier = reader_barrier(true, true).expect("reader barrier");
    assert_eq!(
        stages(barrier.src_stages),
        vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
    );
    assert_eq!(
        stages(barrier.dst_stages),
        vk::PipelineStageFlags::FRAGMENT_SHADER
    );
    assert_eq!(
        accesses(barrier.src_accesses),
        vk::AccessFlags::COLOR_ATTACHMENT_WRITE
    );
    assert_eq!(
        accesses(barrier.dst_accesses),
        vk::AccessFlags::INPUT_ATTACHMENT_READ
    );
    assert!(barrier.by_region);
    assert!(reader_barrier(true, false).is_none());
    assert!(reader_barrier(false, true).is_none());
    assert!(reader_barrier(false, false).is_none());
}

/// Reader shapes the linker can spell: the destination
/// declared at set 3 binding 1 and fetched, beside
/// whatever else the fragment does.
const SHAPES: &[(&str, &str)] = &[
    (
        "reader beside a sampled texture",
        "@group(2) @binding(0) var tex: texture_2d<f32>;\n\
         @group(2) @binding(1) var samp: sampler;\n\
         @group(3) @binding(1) var gxp_dst: texture_2d<f32>;\n\
         @vertex fn vs_main() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }\n\
         @fragment fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {\n\
         \x20 let dst = textureLoad(gxp_dst, vec2<i32>(pos.xy), 0);\n\
         \x20 let sampled = textureSample(tex, samp, pos.xy / 960.0);\n\
         \x20 return dst + sampled;\n}",
    ),
    (
        "destination alone",
        "@group(3) @binding(1) var gxp_dst: texture_2d<f32>;\n\
         @fragment fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {\n\
         \x20 return textureLoad(gxp_dst, vec2<i32>(pos.xy), 0) * 0.5;\n}",
    ),
    (
        "two fetches at two levels",
        "@group(3) @binding(1) var gxp_dst: texture_2d<f32>;\n\
         @fragment fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {\n\
         \x20 let a = textureLoad(gxp_dst, vec2<i32>(pos.xy), 0);\n\
         \x20 let b = textureLoad(gxp_dst, vec2<i32>(pos.xy) + vec2<i32>(1, 0), 1);\n\
         \x20 return a + b;\n}",
    ),
    (
        "fetch in a loop and a branch",
        "@group(3) @binding(1) var gxp_dst: texture_2d<f32>;\n\
         @group(1) @binding(0) var<uniform> n: u32;\n\
         @fragment fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {\n\
         \x20 var acc = vec4<f32>(0.0);\n\
         \x20 for (var k = 0u; k < n; k += 1u) {\n\
         \x20   if (k % 2u == 0u) {\n\
         \x20     acc += textureLoad(gxp_dst, vec2<i32>(pos.xy) + vec2<i32>(i32(k), 0), 0);\n\
         \x20   }\n\
         \x20 }\n\
         \x20 return acc;\n}",
    ),
    (
        "multisampled destination by sample index",
        "@group(3) @binding(1) var gxp_dst: texture_multisampled_2d<f32>;\n\
         @fragment fn fs_main(@builtin(position) pos: vec4<f32>,\n\
         \x20 @builtin(sample_index) sample: u32) -> @location(0) vec4<f32> {\n\
         \x20 return textureLoad(gxp_dst, vec2<i32>(pos.xy), i32(sample));\n}",
    ),
    (
        "multisampled destination at a fixed sample",
        "@group(3) @binding(1) var gxp_dst: texture_multisampled_2d<f32>;\n\
         @fragment fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {\n\
         \x20 return textureLoad(gxp_dst, vec2<i32>(pos.xy), 2);\n}",
    ),
    (
        "integer destination",
        "@group(3) @binding(1) var gxp_dst: texture_2d<u32>;\n\
         @fragment fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {\n\
         \x20 return vec4<f32>(textureLoad(gxp_dst, vec2<i32>(pos.xy), 0)) / 255.0;\n}",
    ),
    (
        "signed destination",
        "@group(3) @binding(1) var gxp_dst: texture_2d<i32>;\n\
         @fragment fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {\n\
         \x20 return vec4<f32>(textureLoad(gxp_dst, vec2<i32>(pos.xy), 0)) / 255.0;\n}",
    ),
    (
        "f16 reader",
        "enable f16;\n\
         @group(3) @binding(1) var gxp_dst: texture_2d<f32>;\n\
         @fragment fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {\n\
         \x20 let dst = textureLoad(gxp_dst, vec2<i32>(pos.xy), 0);\n\
         \x20 return vec4<f32>(f32(f16(dst.x)), dst.yzw);\n}",
    ),
    (
        "reader through a helper",
        "@group(3) @binding(1) var gxp_dst: texture_2d<f32>;\n\
         fn read_dst(at: vec2<i32>) -> vec4<f32> {\n\
         \x20 return textureLoad(gxp_dst, at, 0);\n}\n\
         @fragment fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {\n\
         \x20 return read_dst(vec2<i32>(pos.xy)) + read_dst(vec2<i32>(0, 0));\n}",
    ),
    (
        "reader beside many textures",
        "@group(2) @binding(0) var t0: texture_2d<f32>;\n\
         @group(2) @binding(1) var s0: sampler;\n\
         @group(2) @binding(2) var t1: texture_2d<f32>;\n\
         @group(2) @binding(3) var s1: sampler;\n\
         @group(3) @binding(0) var<uniform> clip: vec4<f32>;\n\
         @group(3) @binding(1) var gxp_dst: texture_2d<f32>;\n\
         @fragment fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {\n\
         \x20 let uv = pos.xy / 960.0;\n\
         \x20 return textureLoad(gxp_dst, vec2<i32>(pos.xy), 0)\n\
         \x20   + textureSample(t0, s0, uv) + textureSample(t1, s1, uv) + clip;\n}",
    ),
];

#[test]
fn rewritten_words_match_the_proven_rewrite_exactly() {
    for (name, wgsl) in SHAPES {
        let words = translate(wgsl, None).expect("refounded words");
        assert_eq!(
            words,
            wgsl_to_spirv(wgsl).expect("proven words"),
            "{name} base"
        );
        for multisampled in [false, true] {
            let mine = rewrite_destination(&words, multisampled);
            let proven = dest_input_spirv(&words, multisampled);
            assert_eq!(
                mine.ok(),
                proven,
                "{name} multisampled={multisampled} words differ"
            );
        }
    }
}

#[test]
fn unrecognised_shapes_refuse_where_the_proven_rewrite_refuses() {
    let shapes: &[(&str, &str)] = &[
        (
            "no destination",
            "@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }",
        ),
        (
            "destination sampled, not fetched",
            "@group(2) @binding(1) var samp: sampler;\n\
             @group(3) @binding(1) var gxp_dst: texture_2d<f32>;\n\
             @fragment fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {\n\
             \x20 return textureSample(gxp_dst, samp, pos.xy / 960.0);\n}",
        ),
        (
            "destination at another binding",
            "@group(3) @binding(2) var other: texture_2d<f32>;\n\
             @fragment fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {\n\
             \x20 return textureLoad(other, vec2<i32>(pos.xy), 0);\n}",
        ),
        (
            "destination in another set",
            "@group(2) @binding(1) var other: texture_2d<f32>;\n\
             @fragment fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {\n\
             \x20 return textureLoad(other, vec2<i32>(pos.xy), 0);\n}",
        ),
        (
            "cube destination",
            "@group(3) @binding(1) var gxp_dst: texture_cube<f32>;\n\
             @group(2) @binding(1) var samp: sampler;\n\
             @fragment fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {\n\
             \x20 return textureSample(gxp_dst, samp, vec3<f32>(pos.xy, 1.0));\n}",
        ),
    ];
    for (name, wgsl) in shapes {
        let words = translate(wgsl, None).expect("words");
        for multisampled in [false, true] {
            assert!(
                rewrite_destination(&words, multisampled).is_err(),
                "{name} multisampled={multisampled}: refounded rewrote"
            );
            assert!(
                dest_input_spirv(&words, multisampled).is_none(),
                "{name} multisampled={multisampled}: proven rewrote"
            );
        }
    }
    // Malformed modules and mutations of a reader.
    let reader = translate(SHAPES[1].1, None).expect("reader words");
    let mut mutations: Vec<(&str, Vec<u32>)> = vec![
        ("empty", Vec::new()),
        ("zeros", vec![0; 8]),
        ("header alone", reader[..5].to_vec()),
    ];
    let mut bad_magic = reader.clone();
    bad_magic[0] = 0;
    mutations.push(("bad magic", bad_magic));
    let mut zero_len = reader.clone();
    zero_len[5] &= 0xffff;
    mutations.push(("zero instruction length", zero_len));
    let mut overflow_len = reader.clone();
    overflow_len[5] = (0xffff << 16) | (overflow_len[5] & 0xffff);
    mutations.push(("instruction length past the end", overflow_len));
    for (name, words) in &mutations {
        assert!(
            rewrite_destination(words, false).is_err(),
            "{name}: refounded rewrote"
        );
        assert!(
            dest_input_spirv(words, false).is_none(),
            "{name}: proven rewrote"
        );
    }
}

const GUEST_DEST: &str = "struct GxpDepth { range: vec4<f32>, fit: vec4<f32>, \
     vp: vec4<f32>, tex_bias: array<vec4<f32>, 4> };\n\
     @group(3) @binding(0) var<uniform> gxp_depth: GxpDepth;\n\
     @group(3) @binding(1) var gxp_dst: texture_2d<f32>;\n\
     struct VsOut { @builtin(position) position: vec4<f32>, \
                    @location(0) colour: vec4<f32> }\n\
     @vertex fn vs_main(@location(0) position: vec4<f32>) -> VsOut {\n\
     \x20 var out: VsOut;\n\
     \x20 out.position = position;\n\
     \x20 out.colour = vec4<f32>(0.25, 0.0, 0.0, 0.0);\n\
     \x20 return out;\n}\n\
     struct FsIn { @location(0) colour: vec4<f32> }\n\
     @fragment fn fs_main(in: FsIn, @builtin(position) pos: vec4<f32>) \
         -> @location(0) vec4<f32> {\n\
     \x20 return textureLoad(gxp_dst, vec2<i32>(pos.xy), 0) + in.colour;\n}";

fn device() -> ShaderDevice {
    ShaderDevice {
        shader_float16: true,
        depth_clamp: true,
        spirv_1_3: true,
    }
}

/// The proven guest translation with the destination
/// rewrite, composed as its pipeline cache composes it.
fn proven_guest_dest_words(spelling: Spelling) -> Option<Vec<u32>> {
    let cut = if spelling.fragment_elided {
        match GUEST_DEST.find("\nstruct FsIn {") {
            Some(at) => &GUEST_DEST[..at],
            None => GUEST_DEST,
        }
    } else {
        GUEST_DEST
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
    let words = wgsl_to_spirv_entry(&hoisted, spelling.fragment_elided.then_some("vs_main"))
        .expect("proven words");
    match spelling.dest {
        DestInput::None => Some(words),
        dest => dest_input_spirv(&words, dest == DestInput::Multisample),
    }
}

#[test]
fn guest_dest_words_match_the_proven_spelling() {
    for depth_clamp in [DepthClamp::Rasteriser, DepthClamp::ShaderVertex] {
        for dest in [DestInput::None, DestInput::Single, DestInput::Multisample] {
            let spelling = Spelling {
                depth_clamp,
                fragment_elided: false,
                dest,
            };
            assert_eq!(
                translate_guest(GUEST_DEST, spelling, device()).ok(),
                proven_guest_dest_words(spelling),
                "guest dest words differ: {depth_clamp:?} {dest:?}"
            );
        }
        // An elided fragment reads nothing: the rewrite
        // finds no destination in the vertex words and
        // both sides refuse whole.
        let spelling = Spelling {
            depth_clamp,
            fragment_elided: true,
            dest: DestInput::Single,
        };
        assert!(translate_guest(GUEST_DEST, spelling, device()).is_err());
        assert!(proven_guest_dest_words(spelling).is_none());
    }
}

/// One side of the pixel comparison: which rewrite and
/// which pass spelling record the reader.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Side {
    Refounded,
    Proven,
}

/// Record two fullscreen draws on lavapipe: a solid
/// first draw, then a reader that adds a quarter red
/// to the destination it reads in place. The picture
/// proves the feedback: reading the clear instead of
/// the first draw, or a stale copy, spells a different
/// red. `samples` above one resolves a multisampled
/// attachment whose reader names its sample.
fn reader_pixels(side: Side, samples: u32) -> Option<Vec<u8>> {
    use ash::vk;
    let (width, height) = (8u32, 4u32);
    let entry = unsafe { ash::Entry::load() }.ok()?;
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
    let memory_type = |bits: u32, wanted: vk::MemoryPropertyFlags| {
        let props = unsafe { instance.get_physical_device_memory_properties(physical) };
        (0..props.memory_type_count)
            .find(|&index| {
                bits & (1 << index) != 0
                    && props.memory_types[index as usize]
                        .property_flags
                        .contains(wanted)
            })
            .expect("memory type")
    };
    let allocate = |req: vk::MemoryRequirements, wanted: vk::MemoryPropertyFlags| unsafe {
        device.allocate_memory(
            &vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(memory_type(req.memory_type_bits, wanted)),
            None,
        )
    }
    .expect("memory");
    let make_image = |sample_count: vk::SampleCountFlags, usage: vk::ImageUsageFlags| {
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
                    .samples(sample_count)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(usage)
                    .initial_layout(vk::ImageLayout::UNDEFINED),
                None,
            )
        }
        .expect("image");
        let memory = allocate(
            unsafe { device.get_image_memory_requirements(image) },
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        );
        unsafe { device.bind_image_memory(image, memory, 0) }.expect("bind image");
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
        (image, memory, view)
    };
    let sample_flags = match samples {
        1 => vk::SampleCountFlags::TYPE_1,
        4 => vk::SampleCountFlags::TYPE_4,
        _ => unreachable!("spelled samples"),
    };
    let (colour, colour_memory, colour_view) = make_image(
        sample_flags,
        vk::ImageUsageFlags::COLOR_ATTACHMENT
            | vk::ImageUsageFlags::INPUT_ATTACHMENT
            | vk::ImageUsageFlags::TRANSFER_SRC,
    );
    let resolve = (samples > 1).then(|| {
        make_image(
            vk::SampleCountFlags::TYPE_1,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        )
    });
    let readback_image = resolve.map_or(colour, |(image, _, _)| image);

    // The pass spelling under test: the refounded
    // judgement mapped, or the proven pass's values.
    let spelling = PassSpelling::judge(true);
    let (colour_layout, input_layout, descriptor_layout, dependency) = match side {
        Side::Refounded => {
            let layout = |layout: Layout| match layout {
                Layout::General => vk::ImageLayout::GENERAL,
                Layout::ColourAttachmentOptimal => vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                Layout::ShaderReadOnlyOptimal => vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            };
            let dep = spelling.self_dependency.expect("self-dependency");
            let stages = |stages: Stages| {
                let mut out = vk::PipelineStageFlags::empty();
                if stages.0 & Stages::FRAGMENT_SHADER.0 != 0 {
                    out |= vk::PipelineStageFlags::FRAGMENT_SHADER;
                }
                if stages.0 & Stages::COLOUR_ATTACHMENT_OUTPUT.0 != 0 {
                    out |= vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT;
                }
                out
            };
            let accesses = |accesses: Accesses| {
                let mut out = vk::AccessFlags::empty();
                if accesses.0 & Accesses::COLOUR_ATTACHMENT_READ.0 != 0 {
                    out |= vk::AccessFlags::COLOR_ATTACHMENT_READ;
                }
                if accesses.0 & Accesses::COLOUR_ATTACHMENT_WRITE.0 != 0 {
                    out |= vk::AccessFlags::COLOR_ATTACHMENT_WRITE;
                }
                if accesses.0 & Accesses::INPUT_ATTACHMENT_READ.0 != 0 {
                    out |= vk::AccessFlags::INPUT_ATTACHMENT_READ;
                }
                out
            };
            (
                layout(spelling.colour.layout),
                layout(spelling.input.expect("input").layout),
                layout(spelling.dest_descriptor_layout),
                vk::SubpassDependency::default()
                    .src_subpass(dep.src_subpass)
                    .dst_subpass(dep.dst_subpass)
                    .src_stage_mask(stages(dep.src_stages))
                    .dst_stage_mask(stages(dep.dst_stages))
                    .src_access_mask(accesses(dep.src_accesses))
                    .dst_access_mask(accesses(dep.dst_accesses))
                    .dependency_flags(if dep.by_region {
                        vk::DependencyFlags::BY_REGION
                    } else {
                        vk::DependencyFlags::empty()
                    }),
            )
        }
        Side::Proven => (
            vk::ImageLayout::GENERAL,
            vk::ImageLayout::GENERAL,
            vk::ImageLayout::GENERAL,
            vk::SubpassDependency::default()
                .src_subpass(0)
                .dst_subpass(0)
                .src_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
                .dst_stage_mask(
                    vk::PipelineStageFlags::FRAGMENT_SHADER
                        | vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                )
                .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
                .dst_access_mask(
                    vk::AccessFlags::INPUT_ATTACHMENT_READ
                        | vk::AccessFlags::COLOR_ATTACHMENT_READ
                        | vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                )
                .dependency_flags(vk::DependencyFlags::BY_REGION),
        ),
    };
    let mut attachments = vec![
        vk::AttachmentDescription::default()
            .format(vk::Format::R8G8B8A8_UNORM)
            .samples(sample_flags)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .initial_layout(colour_layout)
            .final_layout(colour_layout),
    ];
    if samples > 1 {
        attachments.push(
            vk::AttachmentDescription::default()
                .format(vk::Format::R8G8B8A8_UNORM)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(vk::AttachmentLoadOp::DONT_CARE)
                .store_op(vk::AttachmentStoreOp::STORE)
                .initial_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .final_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL),
        );
    }
    let colour_refs = [vk::AttachmentReference::default()
        .attachment(0)
        .layout(colour_layout)];
    let input_refs = [vk::AttachmentReference::default()
        .attachment(0)
        .layout(input_layout)];
    let resolve_refs = [vk::AttachmentReference::default()
        .attachment(1)
        .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
    let mut subpass = vk::SubpassDescription::default()
        .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
        .color_attachments(&colour_refs)
        .input_attachments(&input_refs);
    if samples > 1 {
        subpass = subpass.resolve_attachments(&resolve_refs);
    }
    let render_pass = unsafe {
        device.create_render_pass(
            &vk::RenderPassCreateInfo::default()
                .attachments(&attachments)
                .subpasses(&[subpass])
                .dependencies(&[dependency]),
            None,
        )
    }
    .expect("render pass");
    let mut views = vec![colour_view];
    if let Some((_, _, view)) = resolve {
        views.push(view);
    }
    let framebuffer = unsafe {
        device.create_framebuffer(
            &vk::FramebufferCreateInfo::default()
                .render_pass(render_pass)
                .attachments(&views)
                .width(width)
                .height(height)
                .layers(1),
            None,
        )
    }
    .expect("framebuffer");

    let vertex = "@vertex fn vs_main(@builtin(vertex_index) i: u32) \
         -> @builtin(position) vec4<f32> {\n\
         \x20 var p = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), \
         vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));\n\
         \x20 return vec4<f32>(p[i], 0.0, 1.0);\n}\n";
    let solid_wgsl = format!(
        "{vertex}@fragment fn fs_main() -> @location(0) vec4<f32> \
         {{ return vec4<f32>(0.25, 0.5, 0.75, 1.0); }}"
    );
    let reader_wgsl = if samples > 1 {
        format!(
            "{vertex}@group(3) @binding(1) var gxp_dst: texture_multisampled_2d<f32>;\n\
             @fragment fn fs_main(@builtin(position) pos: vec4<f32>,\n\
             \x20 @builtin(sample_index) sample: u32) -> @location(0) vec4<f32> {{\n\
             \x20 return textureLoad(gxp_dst, vec2<i32>(pos.xy), i32(sample))\n\
             \x20   + vec4<f32>(0.25, 0.0, 0.0, 0.0);\n}}"
        )
    } else {
        format!(
            "{vertex}@group(3) @binding(1) var gxp_dst: texture_2d<f32>;\n\
             @fragment fn fs_main(@builtin(position) pos: vec4<f32>) \
             -> @location(0) vec4<f32> {{\n\
             \x20 return textureLoad(gxp_dst, vec2<i32>(pos.xy), 0)\n\
             \x20   + vec4<f32>(0.25, 0.0, 0.0, 0.0);\n}}"
        )
    };
    let solid_words = translate(&solid_wgsl, None).expect("solid words");
    let reader_base = translate(&reader_wgsl, None).expect("reader words");
    let reader_words = match side {
        Side::Refounded => {
            rewrite_destination(&reader_base, samples > 1).expect("refounded rewrite")
        }
        Side::Proven => dest_input_spirv(&reader_base, samples > 1).expect("proven rewrite"),
    };
    let make_module = |words: &[u32]| {
        unsafe {
            device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(words), None)
        }
        .expect("module")
    };
    let solid_module = make_module(&solid_words);
    let reader_module = make_module(&reader_words);

    let empty_layout = unsafe {
        device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default(), None)
    }
    .expect("empty layout");
    let dest_layout = unsafe {
        device.create_descriptor_set_layout(
            &vk::DescriptorSetLayoutCreateInfo::default().bindings(&[
                vk::DescriptorSetLayoutBinding::default()
                    .binding(DESTINATION.binding)
                    .descriptor_type(vk::DescriptorType::INPUT_ATTACHMENT)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            ]),
            None,
        )
    }
    .expect("dest layout");
    let pool = unsafe {
        device.create_descriptor_pool(
            &vk::DescriptorPoolCreateInfo::default()
                .pool_sizes(&[vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::INPUT_ATTACHMENT)
                    .descriptor_count(1)])
                .max_sets(1),
            None,
        )
    }
    .expect("pool");
    let set = unsafe {
        device.allocate_descriptor_sets(
            &vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(pool)
                .set_layouts(&[dest_layout]),
        )
    }
    .expect("set")[0];
    let image_info = [vk::DescriptorImageInfo::default()
        .image_view(colour_view)
        .image_layout(descriptor_layout)];
    unsafe {
        device.update_descriptor_sets(
            &[vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(DESTINATION.binding)
                .descriptor_type(vk::DescriptorType::INPUT_ATTACHMENT)
                .image_info(&image_info)],
            &[],
        )
    };
    let layout = unsafe {
        device.create_pipeline_layout(
            &vk::PipelineLayoutCreateInfo::default().set_layouts(&[
                empty_layout,
                empty_layout,
                empty_layout,
                dest_layout,
            ]),
            None,
        )
    }
    .expect("pipeline layout");
    let make_pipeline = |module: vk::ShaderModule| {
        let (vs, fs) = (c"vs_main", c"fs_main");
        unsafe {
            device.create_graphics_pipelines(
                vk::PipelineCache::null(),
                &[vk::GraphicsPipelineCreateInfo::default()
                    .stages(&[
                        vk::PipelineShaderStageCreateInfo::default()
                            .stage(vk::ShaderStageFlags::VERTEX)
                            .module(module)
                            .name(vs),
                        vk::PipelineShaderStageCreateInfo::default()
                            .stage(vk::ShaderStageFlags::FRAGMENT)
                            .module(module)
                            .name(fs),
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
                            .rasterization_samples(sample_flags),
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
        .expect("pipeline")[0]
    };
    let solid_pipeline = make_pipeline(solid_module);
    let reader_pipeline = make_pipeline(reader_module);

    let readback = unsafe {
        device.create_buffer(
            &vk::BufferCreateInfo::default()
                .size((width * height * 4) as u64)
                .usage(vk::BufferUsageFlags::TRANSFER_DST),
            None,
        )
    }
    .expect("readback");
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
    .expect("command")[0];
    let colour_range = vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: 0,
        layer_count: 1,
    };
    unsafe {
        device
            .begin_command_buffer(command, &vk::CommandBufferBeginInfo::default())
            .expect("begin");
        let mut barriers = vec![
            vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(colour_layout)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(colour)
                .subresource_range(colour_range),
        ];
        if let Some((image, _, _)) = resolve {
            barriers.push(
                vk::ImageMemoryBarrier::default()
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(image)
                    .subresource_range(colour_range),
            );
        }
        device.cmd_pipeline_barrier(
            command,
            vk::PipelineStageFlags::TOP_OF_PIPE,
            vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &barriers,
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
        device.cmd_bind_pipeline(command, vk::PipelineBindPoint::GRAPHICS, solid_pipeline);
        device.cmd_draw(command, 3, 1, 0, 0);
        // The reader barrier under test, spelled from
        // the side's judgement.
        let (src_stages, dst_stages, src_access, dst_access) = match side {
            Side::Refounded => {
                let barrier = reader_barrier(true, true).expect("reader barrier");
                let stages = |stages: Stages| {
                    let mut out = vk::PipelineStageFlags::empty();
                    if stages.0 & Stages::FRAGMENT_SHADER.0 != 0 {
                        out |= vk::PipelineStageFlags::FRAGMENT_SHADER;
                    }
                    if stages.0 & Stages::COLOUR_ATTACHMENT_OUTPUT.0 != 0 {
                        out |= vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT;
                    }
                    out
                };
                let accesses = |accesses: Accesses| {
                    let mut out = vk::AccessFlags::empty();
                    if accesses.0 & Accesses::COLOUR_ATTACHMENT_WRITE.0 != 0 {
                        out |= vk::AccessFlags::COLOR_ATTACHMENT_WRITE;
                    }
                    if accesses.0 & Accesses::INPUT_ATTACHMENT_READ.0 != 0 {
                        out |= vk::AccessFlags::INPUT_ATTACHMENT_READ;
                    }
                    out
                };
                (
                    stages(barrier.src_stages),
                    stages(barrier.dst_stages),
                    accesses(barrier.src_accesses),
                    accesses(barrier.dst_accesses),
                )
            }
            Side::Proven => (
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                vk::AccessFlags::INPUT_ATTACHMENT_READ,
            ),
        };
        device.cmd_pipeline_barrier(
            command,
            src_stages,
            dst_stages,
            vk::DependencyFlags::BY_REGION,
            &[vk::MemoryBarrier::default()
                .src_access_mask(src_access)
                .dst_access_mask(dst_access)],
            &[],
            &[],
        );
        device.cmd_bind_pipeline(command, vk::PipelineBindPoint::GRAPHICS, reader_pipeline);
        device.cmd_bind_descriptor_sets(
            command,
            vk::PipelineBindPoint::GRAPHICS,
            layout,
            DESTINATION.set,
            &[set],
            &[],
        );
        device.cmd_draw(command, 3, 1, 0, 0);
        device.cmd_end_render_pass(command);
        let final_layout = if samples > 1 {
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
        } else {
            colour_layout
        };
        device.cmd_pipeline_barrier(
            command,
            vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
            vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[vk::ImageMemoryBarrier::default()
                .old_layout(final_layout)
                .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(readback_image)
                .subresource_range(colour_range)],
        );
        device.cmd_copy_image_to_buffer(
            command,
            readback_image,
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
        device.destroy_pipeline(reader_pipeline, None);
        device.destroy_pipeline(solid_pipeline, None);
        device.destroy_pipeline_layout(layout, None);
        device.destroy_descriptor_pool(pool, None);
        device.destroy_descriptor_set_layout(dest_layout, None);
        device.destroy_descriptor_set_layout(empty_layout, None);
        device.destroy_shader_module(reader_module, None);
        device.destroy_shader_module(solid_module, None);
        device.destroy_framebuffer(framebuffer, None);
        device.destroy_render_pass(render_pass, None);
        if let Some((image, memory, view)) = resolve {
            device.destroy_image_view(view, None);
            device.destroy_image(image, None);
            device.free_memory(memory, None);
        }
        device.destroy_image_view(colour_view, None);
        device.destroy_image(colour, None);
        device.free_memory(colour_memory, None);
        device.destroy_device(None);
        instance.destroy_instance(None);
    }
    Some(pixels)
}

#[test]
fn reader_pixels_match_the_proven_picture_on_lavapipe() {
    for samples in [1, 4] {
        let Some(mine) = reader_pixels(Side::Refounded, samples) else {
            eprintln!("no Vulkan device: input-attachment pixels skipped");
            return;
        };
        let proven = reader_pixels(Side::Proven, samples).expect("proven device");
        assert_eq!(mine, proven, "samples={samples} reader picture differs");
        // The solid (0.25, 0.5, 0.75) read back and
        // raised by a quarter red: every pixel spells
        // the feedback, not the black clear.
        for pixel in mine.chunks_exact(4) {
            assert!(
                (126..=130).contains(&pixel[0])
                    && (126..=130).contains(&pixel[1])
                    && (189..=193).contains(&pixel[2])
                    && pixel[3] == 255,
                "samples={samples} pixel {pixel:?} is not the destination read"
            );
        }
    }
}
