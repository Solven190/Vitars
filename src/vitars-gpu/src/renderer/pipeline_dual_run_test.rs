//! Dual-run pipeline shapes, written from zero for the
//! refounded renderer: the same requests through the
//! proven key, creation spelling, cache caps and
//! driver-cache persistence and through `pipeline`,
//! comparing identity, spelling, refusals, eviction
//! and loaded bytes exactly, and pixels on lavapipe
//! where a spelling records. A difference here is a
//! graphics difference, never averaged away.

use ash::vk;

use super::super::shader::{DescriptorKind, Stage};
use super::super::state::{ColourKind, DepthFormat, DestBlend, DestFactor, DestTerm};
use super::super::vertex::{FetchFormat, FetchKind};
use super::tests::request;
use super::*;
use crate::vulkan::descriptors::guest_set_bindings;
use crate::vulkan::oracle_fixtures::{draw, knob_read_lock, open_device, scene};
use crate::vulkan::pipeline_cache::{
    DYNAMIC_STATES as PROVEN_DYNAMIC, PIPELINE_CACHE_CAP as PROVEN_CAP,
    PIPELINE_CACHE_HARD_CAP as PROVEN_HARD_CAP, PipelineCache as ProvenCache,
    eviction_count as proven_eviction_count,
};
use crate::vulkan::pipeline_key::{PipelineKey as ProvenKey, VertexLayoutAttr};
use crate::vulkan::pipeline_spirv::DestInput as ProvenDestInput;
use crate::vulkan::translate::{
    ColourKind as ProvenColour, FRONT_FACE, POLYGON_MODE, alpha_single_write_mask, blend_component,
    colour_write_mask, compare_op, cull_flags, depth_test_needed, dest_blend_factor,
    guest_blend_equations_used, guest_blend_needed, packed_stride_of, primitive_has_faces,
    primitive_topology, sample_flags, stencil_face, stencil_is_default,
};
use crate::vulkan::{GxmSceneOutcome, GxmSceneRenderer};

fn vk_format(format: FetchFormat) -> vk::Format {
    // Only the shapes below spell attributes; the full
    // fetch table stands in the vertex dual-run.
    match (format.kind, format.component_bytes, format.components) {
        (FetchKind::RepackedFloat, 4, 4) => vk::Format::R32G32B32A32_SFLOAT,
        (FetchKind::Unorm, 1, 4) => vk::Format::R8G8B8A8_UNORM,
        (FetchKind::Float16, 2, 2) => vk::Format::R16G16_SFLOAT,
        (FetchKind::Uint, 1, 1) => vk::Format::R8_UINT,
        other => panic!("unspelled fetch format {other:?}"),
    }
}

fn proven_colour(colour: ColourKind) -> ProvenColour {
    match colour {
        ColourKind::Unorm8 => ProvenColour::Unorm8,
        ColourKind::Srgb8 => ProvenColour::Srgb8,
        ColourKind::Float16 => ProvenColour::Float16,
        ColourKind::Raw64 => ProvenColour::Raw64,
    }
}

fn shader_dest(dest: DestBlend) -> vitars_shader::module::DestBlend {
    let factor = |factor: DestFactor| match factor {
        DestFactor::Zero => vitars_shader::module::BlendFactor::Zero,
        DestFactor::One => vitars_shader::module::BlendFactor::One,
        DestFactor::Src => vitars_shader::module::BlendFactor::Src,
        DestFactor::SrcAlpha => vitars_shader::module::BlendFactor::SrcAlpha,
        DestFactor::OneMinusSrcAlpha => vitars_shader::module::BlendFactor::OneMinusSrcAlpha,
    };
    vitars_shader::module::DestBlend {
        color: vitars_shader::module::BlendTerm {
            src: factor(dest.colour.src),
            dst: factor(dest.colour.dst),
        },
        alpha: vitars_shader::module::BlendTerm {
            src: factor(dest.alpha.src),
            dst: factor(dest.alpha.dst),
        },
    }
}

/// The proven key for one request, composed as the
/// proven plan composes it, canonicalised by the
/// proven spelling.
fn proven_key(request: &PipelineRequest) -> ProvenKey {
    let mut key = ProvenKey {
        vprog: request.vertex_program.clone(),
        fprog: request.fragment_program.clone(),
        patched: request.patched_program.clone(),
        colour_masked_off: request.colour_masked_off,
        attr_interface: request.attribute_interface,
        vertex_layout: request
            .attributes
            .iter()
            .map(|attr| VertexLayoutAttr {
                location: attr.location,
                offset: attr.offset,
                format: vk_format(attr.format),
            })
            .collect(),
        sampler_units: request.sampler_units.clone(),
        vertex_sampler_units: request.vertex_sampler_units.clone(),
        mem_windows: request.mem_windows,
        vsa_lanes: request.vertex_sa_lanes,
        fsa_lanes: request.fragment_sa_lanes,
        blend_state: request.guest.blend_state,
        fragment_program_enabled: request.guest.fragment_enabled,
        depth_write: request.guest.depth_write,
        depth_func: request.guest.depth_func,
        depth_bias: request.guest.depth_bias,
        cull_mode: request.guest.cull_mode,
        stencil: request.guest.stencil,
        two_sided: request.guest.two_sided,
        depth_format: vk::Format::from_raw(request.scene.depth_format.word() as i32),
        colour: proven_colour(request.scene.colour),
        alpha_single: request.scene.alpha_single,
        needs_dest: request.needs_dest,
        dest_input: request.dest_input,
        dual_source: request.scene.dual_source,
        dest_blend: request.scene.dest_blend.map(shader_dest),
        primitive: request.guest.primitive,
        samples: request.samples,
        depth_clamp: request.scene.device_depth_clamp,
        depth_only: request.scene.depth_only,
        depthless: request.scene.depthless,
        fragment_elided: request.fragment_elided,
        zero_bias_units: request.zero_bias_units,
    };
    key.canonicalize();
    key
}

fn shapes() -> Vec<PipelineRequest> {
    let dest = DestBlend {
        colour: DestTerm {
            src: DestFactor::SrcAlpha,
            dst: DestFactor::OneMinusSrcAlpha,
        },
        alpha: DestTerm {
            src: DestFactor::One,
            dst: DestFactor::Zero,
        },
    };
    let mut shapes = vec![request()];
    for depth_only in [false, true] {
        for depthless in [false, true] {
            for colour in [
                ColourKind::Unorm8,
                ColourKind::Srgb8,
                ColourKind::Float16,
                ColourKind::Raw64,
            ] {
                for alpha_single in [false, true] {
                    let mut shape = request();
                    shape.scene.depth_only = depth_only;
                    shape.scene.depthless = depthless;
                    shape.scene.colour = colour;
                    shape.scene.alpha_single = alpha_single;
                    shape.scene.dest_blend = Some(dest);
                    shape.guest.blend_state = [0x1f, 1, 2, 4, 5, 8, 9];
                    shape.guest.depth_func = 0xffff_ffff;
                    shape.guest.depth_bias = (3, 5);
                    shape.guest.stencil = [
                        (2 << 25) | 0x123,
                        0x1f3,
                        0x102,
                        0x201,
                        0x1ff,
                        0x2f0,
                        7,
                        (5 << 25) | 9,
                        6,
                        7,
                        0,
                        0x1ff,
                        0x3c,
                        9,
                    ];
                    shape.guest.two_sided = true;
                    shape.samples = 4;
                    shape.needs_dest = true;
                    shape.dest_input = true;
                    shapes.push(shape);
                }
            }
        }
    }
    let mut line = request();
    line.guest.primitive = 0x1400_0000;
    line.guest.cull_mode = 2;
    line.guest.depth_bias = (1, 1);
    shapes.push(line);
    let mut point = request();
    point.guest.primitive = 0x0800_0000;
    shapes.push(point);
    let mut masked = request();
    masked.guest.blend_state = [0, 1, 1, 4, 5, 4, 5];
    masked.scene.dual_source = true;
    masked.colour_masked_off = true;
    shapes.push(masked);
    let mut minmax = request();
    minmax.guest.blend_state = [15, 4, 5, 11, 200, 11, 200];
    shapes.push(minmax);
    let mut elided = request();
    elided.fragment_elided = true;
    elided.zero_bias_units = u64::MAX;
    elided.sampler_units = vec![0, 3, 63, 64];
    shapes.push(elided);
    let mut biased = request();
    biased.sampler_units = vec![3, 7];
    biased.vertex_sampler_units = vec![1];
    biased.zero_bias_units = (1 << 3) | (1 << 5) | (1 << 7);
    shapes.push(biased);
    let mut row = request();
    row.attributes = vec![
        AttributeSpelling {
            location: 0,
            offset: 0,
            format: FetchFormat {
                kind: FetchKind::Unorm,
                components: 4,
                component_bytes: 1,
            },
        },
        AttributeSpelling {
            location: 2,
            offset: 4,
            format: FetchFormat {
                kind: FetchKind::Float16,
                components: 2,
                component_bytes: 2,
            },
        },
        AttributeSpelling {
            location: 5,
            offset: 8,
            format: FetchFormat {
                kind: FetchKind::Uint,
                components: 1,
                component_bytes: 1,
            },
        },
    ];
    shapes.push(row);
    let mut empty_row = request();
    empty_row.attributes = Vec::new();
    shapes.push(empty_row);
    let mut clamp = request();
    clamp.scene.device_depth_clamp = true;
    clamp.scene.depth_format = DepthFormat::D32S8;
    shapes.push(clamp);
    shapes
}

#[test]
fn identity_matches_the_proven_canonical_key_exactly() {
    for shape in shapes() {
        let mine = shape.canonicalise();
        let theirs = proven_key(&shape);
        let at = format!("{shape:?}");
        assert_eq!(mine.vertex_program, theirs.vprog, "{at}");
        assert_eq!(mine.fragment_program, theirs.fprog, "{at}");
        assert_eq!(mine.patched_program, theirs.patched, "{at}");
        assert_eq!(mine.colour_masked_off, theirs.colour_masked_off, "{at}");
        assert_eq!(mine.attribute_interface, theirs.attr_interface, "{at}");
        assert_eq!(mine.attributes.len(), theirs.vertex_layout.len(), "{at}");
        for (attr, proven) in mine.attributes.iter().zip(&theirs.vertex_layout) {
            assert_eq!(attr.location, proven.location, "{at}");
            assert_eq!(attr.offset, proven.offset, "{at}");
            assert_eq!(vk_format(attr.format), proven.format, "{at}");
        }
        assert_eq!(mine.sampler_count, theirs.sampler_units.len(), "{at}");
        assert!(theirs.sampler_units.iter().all(|unit| *unit == 0), "{at}");
        assert_eq!(
            mine.vertex_sampler_count,
            theirs.vertex_sampler_units.len(),
            "{at}"
        );
        assert_eq!(mine.mem_windows, theirs.mem_windows, "{at}");
        assert_eq!(mine.vertex_sa_lanes, theirs.vsa_lanes, "{at}");
        assert_eq!(mine.fragment_sa_lanes, theirs.fsa_lanes, "{at}");
        let guest = &mine.canonical.guest;
        assert_eq!(guest.blend_state, theirs.blend_state, "{at}");
        assert_eq!(
            guest.fragment_enabled, theirs.fragment_program_enabled,
            "{at}"
        );
        assert_eq!(guest.depth_write, theirs.depth_write, "{at}");
        assert_eq!(guest.depth_func, theirs.depth_func, "{at}");
        assert_eq!(guest.depth_bias, theirs.depth_bias, "{at}");
        assert_eq!(guest.cull_mode, theirs.cull_mode, "{at}");
        assert_eq!(guest.stencil, theirs.stencil, "{at}");
        assert_eq!(guest.two_sided, theirs.two_sided, "{at}");
        assert_eq!(guest.primitive, theirs.primitive, "{at}");
        assert_eq!(proven_colour(mine.canonical.colour), theirs.colour, "{at}");
        assert_eq!(mine.canonical.alpha_single, theirs.alpha_single, "{at}");
        assert_eq!(
            vk::Format::from_raw(mine.canonical.depth_format.word() as i32),
            theirs.depth_format,
            "{at}"
        );
        assert_eq!(mine.needs_dest, theirs.needs_dest, "{at}");
        assert_eq!(mine.dest_input, theirs.dest_input, "{at}");
        assert_eq!(mine.canonical.dual_source, theirs.dual_source, "{at}");
        assert_eq!(
            mine.canonical.dest_blend.map(shader_dest),
            theirs.dest_blend,
            "{at}"
        );
        assert_eq!(mine.samples, theirs.samples, "{at}");
        assert_eq!(mine.depth_clamp, theirs.depth_clamp, "{at}");
        assert_eq!(mine.depth_only, theirs.depth_only, "{at}");
        assert_eq!(mine.depthless, theirs.depthless, "{at}");
        assert_eq!(mine.fragment_elided, theirs.fragment_elided, "{at}");
        assert_eq!(mine.zero_bias_units, theirs.zero_bias_units, "{at}");
        // Equal identities bucket together on both
        // sides, and a canonical twin hits both caches.
        let twin = shape.canonicalise();
        assert_eq!(mine.index_hash(), twin.index_hash(), "{at}");
        assert_eq!(theirs.index_hash(), proven_key(&shape).index_hash(), "{at}");
    }
}

/// The proven creation spelling for one canonical key,
/// composed as the proven pipeline creation composes
/// it, refusals included. `Err` is the refusal family.
#[allow(clippy::type_complexity)]
fn proven_spelling(
    key: &ProvenKey,
) -> Result<
    (
        u32,
        vk::PrimitiveTopology,
        vk::CullModeFlags,
        bool,
        vk::SampleCountFlags,
        bool,
        vk::StencilOpState,
        vk::StencilOpState,
        Option<(bool, [u32; 6], u32)>,
    ),
    IneligibleReason,
> {
    let stride = packed_stride_of(
        key.vertex_layout
            .iter()
            .map(|attr| (attr.offset, attr.format)),
    );
    let topology =
        primitive_topology(key.primitive).unwrap_or(vk::PrimitiveTopology::TRIANGLE_LIST);
    let has_faces = primitive_has_faces(key.primitive);
    let cull = if has_faces {
        cull_flags(key.cull_mode).ok_or(IneligibleReason::BlendState)?
    } else {
        vk::CullModeFlags::NONE
    };
    let bias =
        has_faces && key.depth_bias != (0, 0) && depth_test_needed(key.depth_func, key.depth_write);
    let sample_shading =
        key.samples > 1 && key.needs_dest && !key.dual_source && !key.fragment_elided;
    let front = stencil_face(&key.stencil, 0);
    let back = if key.two_sided {
        stencil_face(&key.stencil, 7)
    } else {
        front
    };
    let [
        _,
        color_func,
        alpha_func,
        color_src,
        color_dst,
        alpha_src,
        alpha_dst,
    ] = key.blend_state;
    let (colour_used, alpha_used) = guest_blend_equations_used(
        key.blend_state[0],
        key.fragment_program_enabled,
        key.colour == ProvenColour::Raw64,
        key.alpha_single,
        key.dual_source,
        key.dest_blend.is_some(),
    );
    let replace = (
        vk::BlendFactor::ONE,
        vk::BlendFactor::ZERO,
        vk::BlendOp::ADD,
    );
    let (cs, cd, co) = if colour_used {
        blend_component(color_func, color_src, color_dst, false)
            .ok_or(IneligibleReason::BlendState)?
    } else {
        replace
    };
    let (asrc, adst, ao) = if alpha_used {
        blend_component(alpha_func, alpha_src, alpha_dst, true)
            .ok_or(IneligibleReason::BlendState)?
    } else {
        replace
    };
    let (cs, cd, co, asrc, adst, ao) = if key.dual_source {
        (
            vk::BlendFactor::ONE,
            vk::BlendFactor::SRC1_COLOR,
            vk::BlendOp::ADD,
            vk::BlendFactor::ONE,
            vk::BlendFactor::SRC1_ALPHA,
            vk::BlendOp::ADD,
        )
    } else {
        match key.dest_blend {
            Some(blend) => (
                dest_blend_factor(blend.color.src),
                dest_blend_factor(blend.color.dst),
                vk::BlendOp::ADD,
                dest_blend_factor(blend.alpha.src),
                dest_blend_factor(blend.alpha.dst),
                vk::BlendOp::ADD,
            ),
            None => (cs, cd, co, asrc, adst, ao),
        }
    };
    let (cs, cd, co, asrc, adst, ao) = if key.alpha_single {
        let red = |f: vk::BlendFactor| match f {
            vk::BlendFactor::DST_ALPHA => vk::BlendFactor::DST_COLOR,
            vk::BlendFactor::ONE_MINUS_DST_ALPHA => vk::BlendFactor::ONE_MINUS_DST_COLOR,
            other => other,
        };
        (red(asrc), red(adst), ao, red(asrc), red(adst), ao)
    } else {
        (cs, cd, co, asrc, adst, ao)
    };
    let mask = if key.alpha_single {
        alpha_single_write_mask(key.blend_state[0], key.fragment_program_enabled)
    } else {
        colour_write_mask(key.blend_state[0], key.fragment_program_enabled)
    };
    let blend = (!key.depth_only).then(|| {
        (
            guest_blend_needed(
                key.blend_state,
                key.fragment_program_enabled,
                key.colour,
                key.alpha_single,
                key.dual_source,
                key.dest_blend,
            ),
            [
                cs.as_raw() as u32,
                cd.as_raw() as u32,
                co.as_raw() as u32,
                asrc.as_raw() as u32,
                adst.as_raw() as u32,
                ao.as_raw() as u32,
            ],
            mask.as_raw(),
        )
    });
    Ok((
        stride,
        topology,
        cull,
        bias,
        sample_flags(key.samples),
        sample_shading,
        front,
        back,
        blend,
    ))
}

#[test]
fn spelling_matches_the_proven_creation_exactly() {
    assert_eq!(POLYGON_MODE, vk::PolygonMode::FILL);
    assert_eq!(FRONT_FACE, vk::FrontFace::COUNTER_CLOCKWISE);
    assert_eq!(
        DYNAMIC_STATES.map(|state| state.word()),
        PROVEN_DYNAMIC.map(|state| state.as_raw() as u32)
    );
    let mut shapes = shapes();
    let mut bad_cull = request();
    bad_cull.guest.cull_mode = 9;
    shapes.push(bad_cull);
    let mut bad_blend = request();
    bad_blend.guest.blend_state = [0x0f, 1, 1, 11, 0, 1, 0];
    shapes.push(bad_blend);
    let mut bad_func = request();
    bad_func.guest.blend_state = [0x0f, 9, 1, 1, 0, 1, 0];
    shapes.push(bad_func);
    for shape in &shapes {
        let identity = shape.canonicalise();
        let theirs_key = proven_key(shape);
        let at = format!("{shape:?}");
        match (spell(&identity, 8, 4), proven_spelling(&theirs_key)) {
            (Ok(mine), Ok(theirs)) => {
                assert_eq!(mine.vertex_stride, theirs.0, "{at} stride");
                assert_eq!(
                    mine.topology.word(),
                    theirs.1.as_raw() as u32,
                    "{at} topology"
                );
                assert_eq!(mine.rasteriser.cull.word(), theirs.2.as_raw(), "{at} cull");
                assert_eq!(mine.rasteriser.depth_bias_enable, theirs.3, "{at} bias");
                assert_eq!(
                    mine.rasteriser.depth_bias_constant, theirs_key.depth_bias.1 as f32,
                    "{at} bias constant"
                );
                assert_eq!(
                    mine.rasteriser.depth_bias_slope, theirs_key.depth_bias.0 as f32,
                    "{at} bias slope"
                );
                assert_eq!(mine.rasteriser.depth_clamp, theirs_key.depth_clamp, "{at}");
                assert!(mine.rasteriser.polygon_fill, "{at}");
                assert!(mine.rasteriser.front_counter_clockwise, "{at}");
                assert_eq!(mine.rasteriser.line_width, 1.0, "{at}");
                assert_eq!(mine.multisample.samples, theirs.4.as_raw(), "{at} samples");
                assert_eq!(mine.multisample.sample_shading, theirs.5, "{at} shading");
                assert_eq!(
                    mine.multisample.min_sample_shading,
                    if theirs.5 { 1.0 } else { 0.0 },
                    "{at}"
                );
                assert!(!mine.multisample.alpha_to_coverage, "{at}");
                assert!(!mine.multisample.alpha_to_one, "{at}");
                assert_eq!(
                    mine.depth_stencil.depth_test,
                    depth_test_needed(theirs_key.depth_func, theirs_key.depth_write),
                    "{at} depth test"
                );
                assert_eq!(
                    mine.depth_stencil.depth_write, theirs_key.depth_write,
                    "{at}"
                );
                assert_eq!(
                    mine.depth_stencil.depth_compare.word(),
                    compare_op(theirs_key.depth_func >> 22).as_raw() as u32,
                    "{at} compare"
                );
                assert_eq!(
                    mine.depth_stencil.stencil_test,
                    !stencil_is_default(&theirs_key.stencil, theirs_key.two_sided),
                    "{at} stencil test"
                );
                for (face, proven) in [
                    (mine.depth_stencil.front, theirs.6),
                    (mine.depth_stencil.back, theirs.7),
                ] {
                    assert_eq!(face.fail.word(), proven.fail_op.as_raw() as u32, "{at}");
                    assert_eq!(face.pass.word(), proven.pass_op.as_raw() as u32, "{at}");
                    assert_eq!(
                        face.depth_fail.word(),
                        proven.depth_fail_op.as_raw() as u32,
                        "{at}"
                    );
                    assert_eq!(
                        face.compare.word(),
                        proven.compare_op.as_raw() as u32,
                        "{at}"
                    );
                    assert_eq!(face.compare_mask, proven.compare_mask, "{at}");
                    assert_eq!(face.write_mask, proven.write_mask, "{at}");
                    assert_eq!(face.reference, proven.reference, "{at}");
                }
                match (mine.blend, theirs.8) {
                    (None, None) => {}
                    (Some(blend), Some((enable, words, mask))) => {
                        assert_eq!(blend.enable, enable, "{at} blend enable");
                        assert_eq!(
                            [
                                blend.colour.src.word(),
                                blend.colour.dst.word(),
                                blend.colour.op.word(),
                                blend.alpha.src.word(),
                                blend.alpha.dst.word(),
                                blend.alpha.op.word(),
                            ],
                            words,
                            "{at} blend words"
                        );
                        assert_eq!(blend.write_mask, mask, "{at} write mask");
                    }
                    (mine, theirs) => panic!("{at}: blend {mine:?} vs {theirs:?}"),
                }
                assert_eq!(mine.stages[0].entry, "vs_main", "{at}");
                assert_eq!(mine.stages[1].entry, "fs_main", "{at}");
                assert_eq!(mine.stages[1].trivial, theirs_key.fragment_elided, "{at}");
                assert_eq!((mine.viewport_count, mine.scissor_count), (1, 1), "{at}");
                assert_eq!(mine.subpass, 0, "{at}");
                assert!(!mine.logic_op_enable, "{at}");
                assert_eq!(mine.blend_constants, [0.0; 4], "{at}");
                // The binding layout and module spelling
                // the pipeline stands on, against the
                // proven guest bindings and dest spelling.
                let (proven_bindings, proven_dynamic) = guest_set_bindings(
                    8,
                    4,
                    theirs_key.vsa_lanes,
                    theirs_key.fsa_lanes,
                    theirs_key.mem_windows,
                    theirs_key.sampler_units.len(),
                    theirs_key.vertex_sampler_units.len(),
                    theirs_key.needs_dest,
                    theirs_key.dest_input,
                );
                assert_eq!(mine.bindings.dynamic, proven_dynamic, "{at} dynamic");
                for (set, proven_set) in mine.bindings.sets.iter().zip(&proven_bindings) {
                    assert_eq!(set.len(), proven_set.len(), "{at} set size");
                    for (binding, proven) in set.iter().zip(proven_set) {
                        assert_eq!(binding.binding, proven.0, "{at}");
                        let kind = match binding.kind {
                            DescriptorKind::Uniform => vk::DescriptorType::UNIFORM_BUFFER,
                            DescriptorKind::UniformDynamic => {
                                vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC
                            }
                            DescriptorKind::Storage => vk::DescriptorType::STORAGE_BUFFER,
                            DescriptorKind::StorageDynamic => {
                                vk::DescriptorType::STORAGE_BUFFER_DYNAMIC
                            }
                            DescriptorKind::SampledImage => vk::DescriptorType::SAMPLED_IMAGE,
                            DescriptorKind::Sampler => vk::DescriptorType::SAMPLER,
                            DescriptorKind::InputAttachment => vk::DescriptorType::INPUT_ATTACHMENT,
                        };
                        assert_eq!(kind, proven.1, "{at} binding kind");
                        let stage = match binding.stage {
                            Stage::Vertex => vk::ShaderStageFlags::VERTEX,
                            Stage::Fragment => vk::ShaderStageFlags::FRAGMENT,
                            Stage::Both => {
                                vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT
                            }
                        };
                        assert_eq!(stage, proven.2, "{at} binding stage");
                    }
                }
                assert_eq!(
                    format!("{:?}", mine.module.dest),
                    format!("{:?}", ProvenDestInput::of(&theirs_key)),
                    "{at} dest spelling"
                );
            }
            (Err(mine), Err(theirs)) => {
                assert_eq!(mine.reason, theirs, "{at} refusal family");
            }
            (mine, theirs) => panic!("{at}: spelling {mine:?} vs proven {theirs:?}"),
        }
    }
    // Plain layouts where the device carries no dynamic
    // counts, on both sides.
    let identity = request().canonicalise();
    let mine = identity.bindings(0, 0);
    let (theirs, dynamic) = guest_set_bindings(0, 0, 2, 3, [None, Some(true)], 1, 0, false, false);
    assert_eq!(mine.dynamic, dynamic);
    assert!(!mine.dynamic);
    assert_eq!(
        mine.sets.iter().map(Vec::len).collect::<Vec<_>>(),
        theirs.iter().map(Vec::len).collect::<Vec<_>>()
    );
}

#[test]
fn cache_caps_and_eviction_match_the_proven_cache() {
    assert_eq!(PIPELINE_CACHE_CAP, PROVEN_CAP);
    assert_eq!(PIPELINE_CACHE_HARD_CAP, PROVEN_HARD_CAP);
    for len in [
        0,
        1,
        PROVEN_CAP - 1,
        PROVEN_CAP,
        PROVEN_CAP + 100,
        PROVEN_HARD_CAP,
    ] {
        assert_eq!(
            eviction_count(len, PIPELINE_CACHE_CAP),
            proven_eviction_count(len, PROVEN_CAP),
            "len {len}"
        );
    }
    // The proven lookup answers the same places: a held
    // key hits, a same-bucket stranger and an absent
    // key miss, on both caches.
    let mut proven = ProvenCache::new(vk::PipelineCache::null(), None);
    let held = proven_key(&request());
    proven.index.entry(held.index_hash()).or_default().push(0);
    proven
        .pipelines
        .push(crate::vulkan::pipeline_cache::CachedPipeline {
            key: held,
            last_used: 1,
            dynamic: false,
            layouts: [vk::DescriptorSetLayout::null(); 4],
            layout: vk::PipelineLayout::null(),
            pipeline: vk::Pipeline::null(),
        });
    let mut mine: PipelineCache<u32> = PipelineCache::new();
    mine.insert(request().canonicalise(), false, 0);
    let mut stranger = request();
    stranger.vertex_program = Arc::from(&[9u8, 8, 7][..]);
    let mut absent = request();
    absent.samples = 4;
    for shape in [request(), stranger, absent] {
        assert_eq!(
            mine.find(&shape.canonicalise()),
            proven.find(&proven_key(&shape)),
            "{shape:?}"
        );
    }
    // Eviction order over a refreshed sequence: the
    // coldest quarter goes, the refreshed survives, and
    // survivors answer at their new places.
    let mut cache: PipelineCache<u32> = PipelineCache::new();
    for place in 0..PIPELINE_CACHE_CAP {
        let mut variant = request();
        variant.attribute_interface = place as u64;
        cache.insert(variant.canonicalise(), false, place as u32);
    }
    for warm in [0u64, 5, 100] {
        let mut shape = request();
        shape.attribute_interface = warm;
        assert!(matches!(cache.probe(&shape), Probe::Hit(_)));
    }
    let eviction = cache.evict_at_begin(false, true);
    assert_eq!(eviction.handles.len(), PIPELINE_CACHE_CAP / 4);
    for warm in [0u32, 5, 100] {
        assert!(!eviction.handles.contains(&warm), "warm {warm} survives");
    }
    assert!(eviction.handles.contains(&1));
    assert_eq!(cache.stats().evicted, (PIPELINE_CACHE_CAP / 4) as u64);
}

/// Pixels through a pipeline created from the spelling
/// alone on lavapipe: a blended fullscreen triangle
/// under dynamic viewport, scissor and stencil
/// reference, against the proven renderer's picture of
/// the equivalent guest draw.
#[test]
fn spelling_pixels_match_the_proven_picture_on_a_device() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    // The proven picture: red at half alpha blended
    // over black.
    let mut blended = draw([1.0, 0.0, 0.0, 0.5]);
    blended.gxp.as_mut().expect("gxp").blend_state = [15, 1, 1, 4, 5, 4, 5];
    let mut renderer = GxmSceneRenderer::new(&device);
    let proven = match renderer
        .draw_scene(&device, &scene(vec![blended]), [0.0, 0.0, 0.0, 1.0])
        .expect("proven draw")
    {
        GxmSceneOutcome::Drawn(pixels) => pixels,
        GxmSceneOutcome::Ineligible(reason) => panic!("proven refused: {}", reason.as_str()),
    };
    drop(renderer);

    // The same state as a request, spelled and created
    // through the cache: a canonical twin (sampler unit
    // renamed) hits the one pipeline.
    let mut shape = request();
    shape.guest.blend_state = [15, 1, 1, 4, 5, 4, 5];
    shape.guest.depth_write = false;
    shape.guest.depth_func = 7 << 22;
    shape.vertex_sa_lanes = 0;
    shape.fragment_sa_lanes = 0;
    shape.mem_windows = [None, None];
    shape.sampler_units = Vec::new();
    let identity = shape.canonicalise();
    let spelling = spell(&identity, 8, 4).expect("spelling");
    let mut cache: PipelineCache<usize> = PipelineCache::new();
    cache.insert(identity, spelling.bindings.dynamic, 0);
    let mut twin = shape.clone();
    twin.sampler_units = Vec::new();
    twin.guest.stencil[6] = 0x42;
    assert!(matches!(cache.probe(&twin), Probe::Hit(0)));

    let pixels = spelling_pixels(&spelling).expect("device opened for the proven draw");
    assert_eq!(pixels.len(), proven.len());
    assert_eq!(pixels, proven, "spelling picture against proven");
}

/// Record one fullscreen triangle through a pipeline
/// created from `spelling` on a fresh lavapipe device,
/// 8x4, black clear, red at half alpha.
fn spelling_pixels(spelling: &CreationSpelling) -> Option<Vec<u8>> {
    let (width, height) = (8u32, 4u32);
    let entry = match unsafe { ash::Entry::load() } {
        Ok(entry) => entry,
        Err(_) => return None,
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
    let make_buffer = |size: u64, usage: vk::BufferUsageFlags| {
        let buffer = unsafe {
            device.create_buffer(
                &vk::BufferCreateInfo::default().size(size).usage(usage),
                None,
            )
        }
        .expect("buffer");
        let req = unsafe { device.get_buffer_memory_requirements(buffer) };
        let memory = unsafe {
            device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(memory_type(
                        req.memory_type_bits,
                        vk::MemoryPropertyFlags::HOST_VISIBLE
                            | vk::MemoryPropertyFlags::HOST_COHERENT,
                    )),
                None,
            )
        }
        .expect("buffer memory");
        unsafe { device.bind_buffer_memory(buffer, memory, 0) }.expect("bind buffer");
        (buffer, memory)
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
    let req = unsafe { device.get_image_memory_requirements(image) };
    let image_memory = unsafe {
        device.allocate_memory(
            &vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(memory_type(
                    req.memory_type_bits,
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
    let attachment = vk::AttachmentDescription::default()
        .format(vk::Format::R8G8B8A8_UNORM)
        .samples(vk::SampleCountFlags::TYPE_1)
        .load_op(vk::AttachmentLoadOp::CLEAR)
        .store_op(vk::AttachmentStoreOp::STORE)
        .initial_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
        .final_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL);
    let reference = vk::AttachmentReference::default()
        .attachment(0)
        .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL);
    let references = [reference];
    let subpass = vk::SubpassDescription::default()
        .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
        .color_attachments(&references);
    let render_pass = unsafe {
        device.create_render_pass(
            &vk::RenderPassCreateInfo::default()
                .attachments(&[attachment])
                .subpasses(&[subpass]),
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

    let words = super::super::shader::translate(
        "@vertex fn vs_main(@location(0) pos: vec4<f32>) -> @builtin(position) vec4<f32> \
         { return pos; } \
         @fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0, 0.0, 0.0, 0.5); }",
        None,
    )
    .expect("words");
    let module = unsafe {
        device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
    }
    .expect("module");
    let layout =
        unsafe { device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default(), None) }
            .expect("layout");
    let blend = spelling.blend.expect("blend attachment");
    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(module)
            .name(c"vs_main"),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(module)
            .name(c"fs_main"),
    ];
    let bindings = [vk::VertexInputBindingDescription::default()
        .binding(0)
        .stride(spelling.vertex_stride)
        .input_rate(vk::VertexInputRate::VERTEX)];
    let attributes: Vec<_> = spelling
        .attributes
        .iter()
        .map(|attr| {
            vk::VertexInputAttributeDescription::default()
                .location(attr.location)
                .binding(0)
                .format(vk_format(attr.format))
                .offset(attr.offset)
        })
        .collect();
    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(&bindings)
        .vertex_attribute_descriptions(&attributes);
    let dynamic: Vec<_> = spelling
        .dynamic_states
        .iter()
        .map(|state| vk::DynamicState::from_raw(state.word() as i32))
        .collect();
    let pipeline = unsafe {
        device.create_graphics_pipelines(
            vk::PipelineCache::null(),
            &[vk::GraphicsPipelineCreateInfo::default()
                .stages(&stages)
                .vertex_input_state(&vertex_input)
                .input_assembly_state(
                    &vk::PipelineInputAssemblyStateCreateInfo::default().topology(
                        vk::PrimitiveTopology::from_raw(spelling.topology.word() as i32),
                    ),
                )
                .viewport_state(
                    &vk::PipelineViewportStateCreateInfo::default()
                        .viewport_count(spelling.viewport_count)
                        .scissor_count(spelling.scissor_count),
                )
                .rasterization_state(
                    &vk::PipelineRasterizationStateCreateInfo::default()
                        .depth_clamp_enable(spelling.rasteriser.depth_clamp)
                        .polygon_mode(vk::PolygonMode::FILL)
                        .cull_mode(vk::CullModeFlags::from_raw(spelling.rasteriser.cull.word()))
                        .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
                        .line_width(spelling.rasteriser.line_width),
                )
                .multisample_state(
                    &vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(
                        vk::SampleCountFlags::from_raw(spelling.multisample.samples),
                    ),
                )
                .depth_stencil_state(
                    &vk::PipelineDepthStencilStateCreateInfo::default()
                        .depth_test_enable(spelling.depth_stencil.depth_test)
                        .depth_write_enable(spelling.depth_stencil.depth_write),
                )
                .color_blend_state(
                    &vk::PipelineColorBlendStateCreateInfo::default().attachments(&[
                        vk::PipelineColorBlendAttachmentState::default()
                            .blend_enable(blend.enable)
                            .src_color_blend_factor(vk::BlendFactor::from_raw(
                                blend.colour.src.word() as i32,
                            ))
                            .dst_color_blend_factor(vk::BlendFactor::from_raw(
                                blend.colour.dst.word() as i32,
                            ))
                            .color_blend_op(vk::BlendOp::from_raw(blend.colour.op.word() as i32))
                            .src_alpha_blend_factor(vk::BlendFactor::from_raw(
                                blend.alpha.src.word() as i32,
                            ))
                            .dst_alpha_blend_factor(vk::BlendFactor::from_raw(
                                blend.alpha.dst.word() as i32,
                            ))
                            .alpha_blend_op(vk::BlendOp::from_raw(blend.alpha.op.word() as i32))
                            .color_write_mask(vk::ColorComponentFlags::from_raw(blend.write_mask)),
                    ]),
                )
                .dynamic_state(
                    &vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic),
                )
                .layout(layout)
                .render_pass(render_pass)
                .subpass(spelling.subpass)],
            None,
        )
    }
    .expect("pipeline")[0];

    let vertices: [f32; 12] = [
        -1.0, -1.0, 0.0, 1.0, 3.0, -1.0, 0.0, 1.0, -1.0, 3.0, 0.0, 1.0,
    ];
    let (vertex_buffer, vertex_memory) = make_buffer(
        (vertices.len() * 4) as u64,
        vk::BufferUsageFlags::VERTEX_BUFFER,
    );
    unsafe {
        let mapped = device
            .map_memory(
                vertex_memory,
                0,
                (vertices.len() * 4) as u64,
                vk::MemoryMapFlags::empty(),
            )
            .expect("map vertices") as *mut f32;
        std::ptr::copy_nonoverlapping(vertices.as_ptr(), mapped, vertices.len());
        device.unmap_memory(vertex_memory);
    }
    let (readback, readback_memory) = make_buffer(
        u64::from(width * height * 4),
        vk::BufferUsageFlags::TRANSFER_DST,
    );
    let pool = unsafe {
        device.create_command_pool(
            &vk::CommandPoolCreateInfo::default().queue_family_index(family),
            None,
        )
    }
    .expect("pool");
    let command = unsafe {
        device.allocate_command_buffers(
            &vk::CommandBufferAllocateInfo::default()
                .command_pool(pool)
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
        device.cmd_bind_vertex_buffers(command, 0, &[vertex_buffer], &[0]);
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
        device.cmd_set_stencil_reference(command, vk::StencilFaceFlags::FRONT_AND_BACK, 0x42);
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
            u64::from(width * height * 4),
            vk::MemoryMapFlags::empty(),
        )
    }
    .expect("map readback") as *const u8;
    let pixels =
        unsafe { std::slice::from_raw_parts(mapped, (width * height * 4) as usize) }.to_vec();
    unsafe {
        device.unmap_memory(readback_memory);
        device.destroy_command_pool(pool, None);
        device.destroy_buffer(readback, None);
        device.free_memory(readback_memory, None);
        device.destroy_buffer(vertex_buffer, None);
        device.free_memory(vertex_memory, None);
        device.destroy_pipeline(pipeline, None);
        device.destroy_pipeline_layout(layout, None);
        device.destroy_shader_module(module, None);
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

/// Driver-cache persistence against the proven
/// renderer on lavapipe: cold draws persist, warm
/// loads the same bytes our judgement accepts, a
/// foreign header and a truncated file start cold on
/// both sides and the drop rewrites a valid file.
#[test]
fn driver_persistence_matches_the_proven_renderer_on_a_device() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let (vendor_id, device_id, uuid) = device.pipeline_cache_identity();
    let identity = DriverCacheIdentity {
        vendor_id,
        device_id,
        uuid,
    };
    let dir = std::env::temp_dir().join(format!(
        "vitars-pipeline-driver-cache-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("cache dir");
    let file = dir.join(DRIVER_CACHE_FILE);
    let draw_once = |renderer: &mut GxmSceneRenderer| match renderer
        .draw_scene(
            &device,
            &scene(vec![draw([1.0, 0.0, 0.0, 1.0])]),
            [0.0, 0.0, 0.0, 1.0],
        )
        .expect("draw")
    {
        GxmSceneOutcome::Drawn(pixels) => {
            assert!(pixels.chunks_exact(4).all(|t| t == [255, 0, 0, 255]));
        }
        GxmSceneOutcome::Ineligible(reason) => {
            panic!("refused: {}", reason.as_str())
        }
    };

    let mut cold = GxmSceneRenderer::with_cache_dir(&device, &dir);
    assert_eq!(cold.driver_cache_loaded_bytes(), 0);
    draw_once(&mut cold);
    drop(cold);
    let saved = std::fs::read(&file).expect("persisted cache");
    assert_eq!(
        judge_loaded_file(saved.len() as u64, &saved, identity),
        Ok(saved.len()),
        "our judgement accepts the proven file whole"
    );

    let mut warm = GxmSceneRenderer::with_cache_dir(&device, &dir);
    assert_eq!(warm.driver_cache_loaded_bytes(), saved.len());
    draw_once(&mut warm);
    drop(warm);

    let mut foreign = saved.clone();
    foreign[8] ^= 0xff;
    assert!(matches!(
        judge_loaded_file(foreign.len() as u64, &foreign, identity),
        Err(ColdStart::Header(HeaderRefusal::Vendor { .. }))
    ));
    std::fs::write(&file, &foreign).expect("foreign cache");
    let mut rejected = GxmSceneRenderer::with_cache_dir(&device, &dir);
    assert_eq!(rejected.driver_cache_loaded_bytes(), 0);
    draw_once(&mut rejected);
    drop(rejected);
    let rewritten = std::fs::read(&file).expect("rewritten cache");
    assert_eq!(
        judge_loaded_file(rewritten.len() as u64, &rewritten, identity),
        Ok(rewritten.len())
    );

    let truncated = &saved[..10];
    assert!(matches!(
        judge_loaded_file(truncated.len() as u64, truncated, identity),
        Err(ColdStart::Header(HeaderRefusal::Short { bytes: 10 }))
    ));
    std::fs::write(&file, truncated).expect("truncated cache");
    let mut truncated_renderer = GxmSceneRenderer::with_cache_dir(&device, &dir);
    assert_eq!(truncated_renderer.driver_cache_loaded_bytes(), 0);
    draw_once(&mut truncated_renderer);
    drop(truncated_renderer);

    let _ = std::fs::remove_dir_all(&dir);
}
