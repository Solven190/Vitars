//! Oracle tests for the translation tables: every arm the old
//! renderer spells, including the refusal arms, pinned exact so
//! the restructure cannot drift a mapping silently.

use ash::vk;
use vitars_platform::knobs::MsaaMode;
use vitars_shader::module::BlendFactor as DestBlendFactor;

use super::{
    FRONT_FACE, POLYGON_MODE, address_mode, alpha_single_write_mask, blend_component, blend_factor,
    choose_gxm_depth_format, colour_format, colour_write_mask, compare_op, cull_flags,
    depth_aspect, depth_test_needed, dest_blend_factor, guest_blend_equations_used,
    guest_blend_state_spellable, has_stencil, primitive_has_faces, primitive_index_multiple,
    primitive_topology, sample_flags, sampler_address_mode, sampler_filter, sampler_mipmap_mode,
    stencil_face, stencil_is_default, stencil_op, target_sample_count,
};

#[test]
fn colour_format_precedence_is_raw64_then_float_then_gamma() {
    assert_eq!(colour_format(true, true, true), vk::Format::R32G32_UINT);
    assert_eq!(colour_format(true, false, false), vk::Format::R32G32_UINT);
    assert_eq!(
        colour_format(false, true, true),
        vk::Format::R16G16B16A16_SFLOAT
    );
    assert_eq!(colour_format(false, false, true), vk::Format::R8G8B8A8_SRGB);
    assert_eq!(
        colour_format(false, false, false),
        vk::Format::R8G8B8A8_UNORM
    );
}

#[test]
fn depth_format_preference_and_refusal() {
    let attach = vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT;
    let all = [
        (vk::Format::D16_UNORM, attach),
        (vk::Format::D32_SFLOAT, attach),
        (vk::Format::D24_UNORM_S8_UINT, attach),
        (vk::Format::D32_SFLOAT_S8_UINT, attach),
    ];
    assert_eq!(
        choose_gxm_depth_format(&all, true),
        Some(vk::Format::D32_SFLOAT_S8_UINT)
    );
    assert_eq!(
        choose_gxm_depth_format(&all, false),
        Some(vk::Format::D32_SFLOAT)
    );
    // Without the float format the stencil-free order still
    // prefers a stencil format over D16.
    assert_eq!(
        choose_gxm_depth_format(&all[..1], false),
        Some(vk::Format::D16_UNORM)
    );
    assert_eq!(
        choose_gxm_depth_format(
            &[
                (vk::Format::D16_UNORM, attach),
                (vk::Format::D24_UNORM_S8_UINT, attach),
            ],
            false
        ),
        Some(vk::Format::D24_UNORM_S8_UINT)
    );
    // Offered without the attachment feature, or not offered at
    // all, refuses.
    assert_eq!(
        choose_gxm_depth_format(
            &[(
                vk::Format::D32_SFLOAT_S8_UINT,
                vk::FormatFeatureFlags::SAMPLED_IMAGE
            )],
            true
        ),
        None
    );
    assert_eq!(choose_gxm_depth_format(&[], true), None);
    assert_eq!(choose_gxm_depth_format(&[], false), None);
}

#[test]
fn depth_aspect_names_the_stencil_plane() {
    for format in [
        vk::Format::D32_SFLOAT_S8_UINT,
        vk::Format::D24_UNORM_S8_UINT,
    ] {
        assert_eq!(
            depth_aspect(format),
            vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL
        );
        assert!(has_stencil(format));
    }
    for format in [
        vk::Format::D32_SFLOAT,
        vk::Format::D16_UNORM,
        vk::Format::R8G8B8A8_UNORM,
    ] {
        assert_eq!(depth_aspect(format), vk::ImageAspectFlags::DEPTH);
        assert!(!has_stencil(format));
    }
}

#[test]
fn sample_counts_spell_exact_and_refuse_unknown_guest_modes() {
    assert_eq!(target_sample_count(0, false, MsaaMode::Native), Some(1));
    assert_eq!(target_sample_count(1, false, MsaaMode::Native), Some(2));
    assert_eq!(target_sample_count(2, false, MsaaMode::Native), Some(4));
    assert_eq!(target_sample_count(3, false, MsaaMode::Native), None);
    assert_eq!(target_sample_count(u32::MAX, true, MsaaMode::Off), None);
    assert_eq!(sample_flags(1), vk::SampleCountFlags::TYPE_1);
    assert_eq!(sample_flags(2), vk::SampleCountFlags::TYPE_2);
    assert_eq!(sample_flags(4), vk::SampleCountFlags::TYPE_4);
    assert_eq!(sample_flags(8), vk::SampleCountFlags::TYPE_1);
}

#[test]
fn primitive_families_topology_multiple_and_faces() {
    let triangles = [0x0000_0000, 0x0C00_0000, 0x1000_0000];
    let lines = [0x0400_0000, 0x1400_0000];
    for primitive in triangles {
        assert_eq!(
            primitive_topology(primitive),
            Some(vk::PrimitiveTopology::TRIANGLE_LIST)
        );
        assert_eq!(primitive_index_multiple(primitive), Some(3));
        assert!(primitive_has_faces(primitive));
    }
    for primitive in lines {
        assert_eq!(
            primitive_topology(primitive),
            Some(vk::PrimitiveTopology::LINE_LIST)
        );
        assert_eq!(primitive_index_multiple(primitive), Some(2));
        assert!(!primitive_has_faces(primitive));
    }
    assert_eq!(
        primitive_topology(0x0800_0000),
        Some(vk::PrimitiveTopology::POINT_LIST)
    );
    assert_eq!(primitive_index_multiple(0x0800_0000), Some(1));
    assert!(!primitive_has_faces(0x0800_0000));
    for primitive in [0x1800_0000, 0x0000_0001, u32::MAX] {
        assert_eq!(primitive_topology(primitive), None);
        assert_eq!(primitive_index_multiple(primitive), None);
        // The old pipeline answered faces for an unknown
        // encoding; the gate refuses it before that matters.
        assert!(primitive_has_faces(primitive));
    }
}

#[test]
fn raster_constants_and_cull_modes() {
    assert_eq!(POLYGON_MODE, vk::PolygonMode::FILL);
    assert_eq!(FRONT_FACE, vk::FrontFace::COUNTER_CLOCKWISE);
    assert_eq!(cull_flags(0), Some(vk::CullModeFlags::NONE));
    assert_eq!(cull_flags(1), Some(vk::CullModeFlags::BACK));
    assert_eq!(cull_flags(2), Some(vk::CullModeFlags::FRONT));
    assert_eq!(cull_flags(3), None);
    assert_eq!(cull_flags(u32::MAX), None);
}

#[test]
fn compare_and_stencil_ops_cover_every_code() {
    let compares = [
        vk::CompareOp::NEVER,
        vk::CompareOp::LESS,
        vk::CompareOp::EQUAL,
        vk::CompareOp::LESS_OR_EQUAL,
        vk::CompareOp::GREATER,
        vk::CompareOp::NOT_EQUAL,
        vk::CompareOp::GREATER_OR_EQUAL,
        vk::CompareOp::ALWAYS,
    ];
    let ops = [
        vk::StencilOp::KEEP,
        vk::StencilOp::ZERO,
        vk::StencilOp::REPLACE,
        vk::StencilOp::INCREMENT_AND_CLAMP,
        vk::StencilOp::DECREMENT_AND_CLAMP,
        vk::StencilOp::INVERT,
        vk::StencilOp::INCREMENT_AND_WRAP,
        vk::StencilOp::DECREMENT_AND_WRAP,
    ];
    for code in 0..8 {
        assert_eq!(compare_op(code), compares[code as usize]);
        assert_eq!(stencil_op(code), ops[code as usize]);
        // Only the low three bits name the operation.
        assert_eq!(compare_op(code | 0xF8), compares[code as usize]);
        assert_eq!(stencil_op(code | 0xF8), ops[code as usize]);
    }
}

#[test]
fn depth_test_needed_only_for_write_or_rejecting_compare() {
    for code in 0..8 {
        let func = code << 22;
        assert!(depth_test_needed(func, true), "code {code} writes");
        assert_eq!(depth_test_needed(func, false), code != 7, "code {code}");
    }
}

#[test]
fn stencil_default_and_face_words() {
    let mut words = [0u32; 14];
    words[0] = 7 << 25;
    words[7] = 7 << 25;
    assert!(stencil_is_default(&words, false));
    assert!(stencil_is_default(&words, true));
    words[1] = 2;
    assert!(!stencil_is_default(&words, false));
    words[1] = 0;
    words[7] = 1 << 25;
    assert!(stencil_is_default(&words, false));
    assert!(!stencil_is_default(&words, true));

    // Fail, depth-fail and pass ops sit at +1, +2, +3; masks and
    // reference keep only their low byte.
    let mut face_words = [0u32; 14];
    face_words[7] = 3 << 25;
    face_words[8] = 1;
    face_words[9] = 5;
    face_words[10] = 2;
    face_words[11] = 0x1AB;
    face_words[12] = 0x1CD;
    face_words[13] = 0x1EF;
    let face = stencil_face(&face_words, 7);
    assert_eq!(face.fail_op, vk::StencilOp::ZERO);
    assert_eq!(face.depth_fail_op, vk::StencilOp::INVERT);
    assert_eq!(face.pass_op, vk::StencilOp::REPLACE);
    assert_eq!(face.compare_op, vk::CompareOp::LESS_OR_EQUAL);
    assert_eq!(face.compare_mask, 0xAB);
    assert_eq!(face.write_mask, 0xCD);
    assert_eq!(face.reference, 0xEF);
}

#[test]
fn blend_factors_cover_every_code_and_refuse_saturate_colour() {
    let colour = [
        vk::BlendFactor::ZERO,
        vk::BlendFactor::ONE,
        vk::BlendFactor::SRC_COLOR,
        vk::BlendFactor::ONE_MINUS_SRC_COLOR,
        vk::BlendFactor::SRC_ALPHA,
        vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
        vk::BlendFactor::DST_COLOR,
        vk::BlendFactor::ONE_MINUS_DST_COLOR,
        vk::BlendFactor::DST_ALPHA,
        vk::BlendFactor::ONE_MINUS_DST_ALPHA,
        vk::BlendFactor::SRC_ALPHA_SATURATE,
    ];
    for (code, want) in colour.into_iter().enumerate() {
        assert_eq!(blend_factor(code as u8, false), Some(want), "code {code}");
        let alpha_want = if code == 10 {
            vk::BlendFactor::ONE
        } else {
            want
        };
        assert_eq!(
            blend_factor(code as u8, true),
            Some(alpha_want),
            "alpha code {code}"
        );
    }
    assert_eq!(blend_factor(11, false), None);
    assert_eq!(blend_factor(11, true), Some(vk::BlendFactor::ONE));
    assert_eq!(blend_factor(12, false), None);
    assert_eq!(blend_factor(12, true), None);
    assert_eq!(blend_factor(u8::MAX, true), None);
}

#[test]
fn dest_blend_factors_spell_exact() {
    assert_eq!(
        dest_blend_factor(DestBlendFactor::Zero),
        vk::BlendFactor::ZERO
    );
    assert_eq!(
        dest_blend_factor(DestBlendFactor::One),
        vk::BlendFactor::ONE
    );
    assert_eq!(
        dest_blend_factor(DestBlendFactor::Src),
        vk::BlendFactor::SRC_COLOR
    );
    assert_eq!(
        dest_blend_factor(DestBlendFactor::SrcAlpha),
        vk::BlendFactor::SRC_ALPHA
    );
    assert_eq!(
        dest_blend_factor(DestBlendFactor::OneMinusSrcAlpha),
        vk::BlendFactor::ONE_MINUS_SRC_ALPHA
    );
}

#[test]
fn blend_components_cover_every_function() {
    // NONE replaces whatever factors it carries, even refused
    // ones.
    assert_eq!(
        blend_component(0, 11, 11, false),
        Some((
            vk::BlendFactor::ONE,
            vk::BlendFactor::ZERO,
            vk::BlendOp::ADD
        ))
    );
    for (func, op) in [
        (1, vk::BlendOp::ADD),
        (2, vk::BlendOp::SUBTRACT),
        (3, vk::BlendOp::REVERSE_SUBTRACT),
    ] {
        assert_eq!(
            blend_component(func, 4, 5, false),
            Some((
                vk::BlendFactor::SRC_ALPHA,
                vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
                op
            ))
        );
    }
    // MIN and MAX take their operands unscaled.
    for (func, op) in [(4, vk::BlendOp::MIN), (5, vk::BlendOp::MAX)] {
        assert_eq!(
            blend_component(func, 11, 11, false),
            Some((vk::BlendFactor::ONE, vk::BlendFactor::ONE, op))
        );
    }
    assert_eq!(blend_component(6, 1, 1, false), None);
    assert_eq!(blend_component(u8::MAX, 1, 1, true), None);
    // A refused factor refuses the component in colour, and
    // spells one in alpha.
    assert_eq!(blend_component(1, 11, 0, false), None);
    assert_eq!(blend_component(1, 1, 11, false), None);
    assert_eq!(
        blend_component(1, 11, 0, true),
        Some((
            vk::BlendFactor::ONE,
            vk::BlendFactor::ZERO,
            vk::BlendOp::ADD
        ))
    );
}

#[test]
fn write_masks_name_each_channel() {
    assert_eq!(colour_write_mask(0, true), vk::ColorComponentFlags::empty());
    assert_eq!(colour_write_mask(0x1, true), vk::ColorComponentFlags::A);
    assert_eq!(colour_write_mask(0x2, true), vk::ColorComponentFlags::R);
    assert_eq!(colour_write_mask(0x4, true), vk::ColorComponentFlags::G);
    assert_eq!(colour_write_mask(0x8, true), vk::ColorComponentFlags::B);
    assert_eq!(colour_write_mask(0xF, true), vk::ColorComponentFlags::RGBA);
    assert_eq!(
        colour_write_mask(0xF, false),
        vk::ColorComponentFlags::empty()
    );
    // Bits past the guest's four name nothing.
    assert_eq!(
        colour_write_mask(0xF0, true),
        vk::ColorComponentFlags::empty()
    );
    assert_eq!(
        alpha_single_write_mask(0x1, true),
        vk::ColorComponentFlags::R
    );
    assert_eq!(
        alpha_single_write_mask(0xE, true),
        vk::ColorComponentFlags::empty()
    );
    assert_eq!(
        alpha_single_write_mask(0x1, false),
        vk::ColorComponentFlags::empty()
    );
}

#[test]
fn blend_equations_used_follow_written_channels() {
    let used = |mask, enabled, raw64, alpha_single, dual, dest| {
        guest_blend_equations_used(mask, enabled, raw64, alpha_single, dual, dest)
    };
    assert_eq!(used(0xF, true, false, false, false, false), (true, true));
    assert_eq!(used(0xE, true, false, false, false, false), (true, false));
    assert_eq!(used(0x1, true, false, false, false, false), (false, true));
    assert_eq!(used(0, true, false, false, false, false), (false, false));
    assert_eq!(used(0xF, false, false, false, false, false), (false, false));
    assert_eq!(used(0xF, true, true, false, false, false), (false, false));
    assert_eq!(used(0xF, true, false, false, true, false), (false, false));
    assert_eq!(used(0xF, true, false, false, false, true), (false, false));
    assert_eq!(used(0xF, true, false, true, false, false), (false, true));
    assert_eq!(used(0xE, true, false, true, false, false), (false, false));
}

#[test]
fn blend_state_spellable_only_judges_used_equations() {
    // Mask, colour func, alpha func, colour src/dst, alpha
    // src/dst. Factor 11 in the colour equation refuses only
    // where colour is written.
    let state = [0xF, 1, 1, 11, 0, 1, 0];
    assert!(!guest_blend_state_spellable(
        state, true, false, false, false, false
    ));
    let alpha_only = [0x1, 1, 1, 11, 0, 11, 0];
    assert!(guest_blend_state_spellable(
        alpha_only, true, false, false, false, false
    ));
    // Replaced equations refuse nothing, whatever they carry.
    assert!(guest_blend_state_spellable(
        state, true, true, false, false, false
    ));
    assert!(guest_blend_state_spellable(
        state, true, false, false, true, false
    ));
    // An unknown function in a used equation refuses.
    let unknown = [0xF, 6, 1, 1, 0, 1, 0];
    assert!(!guest_blend_state_spellable(
        unknown, true, false, false, false, false
    ));
}

#[test]
fn sampler_address_modes_and_filters() {
    let modes = [
        vk::SamplerAddressMode::REPEAT,
        vk::SamplerAddressMode::MIRRORED_REPEAT,
        vk::SamplerAddressMode::CLAMP_TO_EDGE,
        vk::SamplerAddressMode::MIRROR_CLAMP_TO_EDGE,
        vk::SamplerAddressMode::REPEAT,
        vk::SamplerAddressMode::CLAMP_TO_BORDER,
        vk::SamplerAddressMode::CLAMP_TO_EDGE,
        vk::SamplerAddressMode::CLAMP_TO_EDGE,
    ];
    for (mode, want) in modes.into_iter().enumerate() {
        assert_eq!(address_mode(mode as u32), Some(want), "mode {mode}");
    }
    assert_eq!(address_mode(8), None);
    assert_eq!(address_mode(u32::MAX), None);
    // Mirror clamp spells exact only where creation
    // enabled it; elsewhere the sampler falls back to
    // mirrored repeat instead of naming a mode the
    // device never granted.
    assert_eq!(
        sampler_address_mode(3, true),
        Some(vk::SamplerAddressMode::MIRROR_CLAMP_TO_EDGE)
    );
    assert_eq!(
        sampler_address_mode(3, false),
        Some(vk::SamplerAddressMode::MIRRORED_REPEAT)
    );
    assert_eq!(
        sampler_address_mode(2, false),
        Some(vk::SamplerAddressMode::CLAMP_TO_EDGE)
    );
    assert_eq!(sampler_filter(true), vk::Filter::LINEAR);
    assert_eq!(sampler_filter(false), vk::Filter::NEAREST);
    assert_eq!(sampler_mipmap_mode(true), vk::SamplerMipmapMode::LINEAR);
    assert_eq!(sampler_mipmap_mode(false), vk::SamplerMipmapMode::NEAREST);
}
