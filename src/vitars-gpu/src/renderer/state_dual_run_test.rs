//! Dual-run depth, stencil and blend shapes, written
//! from zero for the refounded renderer: the same guest
//! state through the proven judgements and through
//! `state`, comparing every translated word, refusal,
//! canonical spelling and attachment operation exactly,
//! and pixels on lavapipe where a shape records. A
//! difference here is a graphics difference, never
//! averaged away.

use std::sync::Arc;

use ash::vk;

use super::*;
use crate::vulkan::oracle_fixtures::{draw, scene};
use crate::vulkan::pipeline_key::PipelineKey as ProvenKey;
use crate::vulkan::scene_depth_store::depth_intent as proven_intent;
use crate::vulkan::scene_draw_shape::depth_store_range as proven_store_range;
use crate::vulkan::scene_gates::DepthUnusedGate;
use crate::vulkan::scene_pass_cache::pass_attachments;
use crate::vulkan::scene_plan_depth::sampled_counts_carry as proven_counts_carry;
use crate::vulkan::scene_surface_gates::{DepthHandoffGate, DepthSampleStoreGate};
use crate::vulkan::shader::wgsl_to_spirv;
use crate::vulkan::translate::{
    ColourKind as ProvenColour, alpha_single_write_mask as proven_alpha_mask,
    blend_component as proven_component, blend_factor as proven_factor, choose_gxm_depth_format,
    colour_write_mask as proven_mask, compare_op as proven_compare, cull_flags as proven_cull,
    depth_aspect, depth_test_needed as proven_depth_needed,
    dest_blend_factor as proven_dest_factor, guest_blend_equations_used as proven_used,
    guest_blend_needed as proven_needed, guest_blend_state_spellable as proven_spellable,
    has_stencil as proven_has_stencil, primitive_has_faces as proven_faces,
    stencil_face as proven_face, stencil_is_default as proven_default,
    stencil_op as proven_stencil_op,
};

fn vk_compare(op: CompareOp) -> vk::CompareOp {
    match op {
        CompareOp::Never => vk::CompareOp::NEVER,
        CompareOp::Less => vk::CompareOp::LESS,
        CompareOp::Equal => vk::CompareOp::EQUAL,
        CompareOp::LessOrEqual => vk::CompareOp::LESS_OR_EQUAL,
        CompareOp::Greater => vk::CompareOp::GREATER,
        CompareOp::NotEqual => vk::CompareOp::NOT_EQUAL,
        CompareOp::GreaterOrEqual => vk::CompareOp::GREATER_OR_EQUAL,
        CompareOp::Always => vk::CompareOp::ALWAYS,
    }
}

fn vk_stencil_op(op: StencilOp) -> vk::StencilOp {
    match op {
        StencilOp::Keep => vk::StencilOp::KEEP,
        StencilOp::Zero => vk::StencilOp::ZERO,
        StencilOp::Replace => vk::StencilOp::REPLACE,
        StencilOp::IncrementAndClamp => vk::StencilOp::INCREMENT_AND_CLAMP,
        StencilOp::DecrementAndClamp => vk::StencilOp::DECREMENT_AND_CLAMP,
        StencilOp::Invert => vk::StencilOp::INVERT,
        StencilOp::IncrementAndWrap => vk::StencilOp::INCREMENT_AND_WRAP,
        StencilOp::DecrementAndWrap => vk::StencilOp::DECREMENT_AND_WRAP,
    }
}

fn vk_factor(factor: BlendFactor) -> vk::BlendFactor {
    match factor {
        BlendFactor::Zero => vk::BlendFactor::ZERO,
        BlendFactor::One => vk::BlendFactor::ONE,
        BlendFactor::SrcColour => vk::BlendFactor::SRC_COLOR,
        BlendFactor::OneMinusSrcColour => vk::BlendFactor::ONE_MINUS_SRC_COLOR,
        BlendFactor::DstColour => vk::BlendFactor::DST_COLOR,
        BlendFactor::OneMinusDstColour => vk::BlendFactor::ONE_MINUS_DST_COLOR,
        BlendFactor::SrcAlpha => vk::BlendFactor::SRC_ALPHA,
        BlendFactor::OneMinusSrcAlpha => vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
        BlendFactor::DstAlpha => vk::BlendFactor::DST_ALPHA,
        BlendFactor::OneMinusDstAlpha => vk::BlendFactor::ONE_MINUS_DST_ALPHA,
        BlendFactor::SrcAlphaSaturate => vk::BlendFactor::SRC_ALPHA_SATURATE,
        BlendFactor::Src1Colour => vk::BlendFactor::SRC1_COLOR,
        BlendFactor::Src1Alpha => vk::BlendFactor::SRC1_ALPHA,
    }
}

fn vk_op(op: BlendOp) -> vk::BlendOp {
    match op {
        BlendOp::Add => vk::BlendOp::ADD,
        BlendOp::Subtract => vk::BlendOp::SUBTRACT,
        BlendOp::ReverseSubtract => vk::BlendOp::REVERSE_SUBTRACT,
        BlendOp::Min => vk::BlendOp::MIN,
        BlendOp::Max => vk::BlendOp::MAX,
    }
}

fn vk_colour(colour: ColourKind) -> ProvenColour {
    match colour {
        ColourKind::Unorm8 => ProvenColour::Unorm8,
        ColourKind::Srgb8 => ProvenColour::Srgb8,
        ColourKind::Float16 => ProvenColour::Float16,
        ColourKind::Raw64 => ProvenColour::Raw64,
    }
}

fn vk_depth_format(format: DepthFormat) -> vk::Format {
    match format {
        DepthFormat::D32S8 => vk::Format::D32_SFLOAT_S8_UINT,
        DepthFormat::D24S8 => vk::Format::D24_UNORM_S8_UINT,
        DepthFormat::D32 => vk::Format::D32_SFLOAT,
        DepthFormat::D16 => vk::Format::D16_UNORM,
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
    let term = |term: DestTerm| vitars_shader::module::BlendTerm {
        src: factor(term.src),
        dst: factor(term.dst),
    };
    vitars_shader::module::DestBlend {
        color: term(dest.colour),
        alpha: term(dest.alpha),
    }
}

fn guest() -> GuestState {
    GuestState {
        blend_state: [15, 1, 1, 4, 5, 4, 5],
        fragment_enabled: true,
        depth_write: true,
        depth_func: 1 << 22,
        depth_bias: (0, 0),
        cull_mode: 0,
        primitive: 0,
        stencil: DEFAULT_STENCIL,
        two_sided: false,
    }
}

fn scene_state() -> SceneState {
    SceneState {
        colour: ColourKind::Unorm8,
        alpha_single: false,
        alpha_fix: false,
        depth_format: DepthFormat::D32S8,
        depth_only: false,
        depthless: false,
        dual_source: false,
        dest_blend: None,
        device_depth_clamp: true,
    }
}

#[test]
fn translation_tables_match_the_proven_words_exactly() {
    for code in 0..64u32 {
        assert_eq!(
            vk_compare(compare_op(code)),
            proven_compare(code),
            "compare {code}"
        );
        assert_eq!(
            vk_stencil_op(stencil_op(code)),
            proven_stencil_op(code),
            "stencil op {code}"
        );
        assert_eq!(
            compare_op(code).word(),
            proven_compare(code).as_raw() as u32
        );
        assert_eq!(
            stencil_op(code).word(),
            proven_stencil_op(code).as_raw() as u32
        );
    }
    for code in 0..=255u8 {
        for alpha in [false, true] {
            assert_eq!(
                blend_factor(code, alpha).map(vk_factor),
                proven_factor(code, alpha),
                "factor {code} alpha {alpha}"
            );
            if let Some(factor) = blend_factor(code, alpha) {
                assert_eq!(factor.word(), vk_factor(factor).as_raw() as u32);
            }
        }
    }
    for func in 0..=255u8 {
        for (src, dst) in [(0u8, 0u8), (4, 5), (10, 11), (11, 10), (200, 3)] {
            for alpha in [false, true] {
                let mine = blend_component(func, src, dst, alpha);
                let theirs = proven_component(func, src, dst, alpha);
                assert_eq!(
                    mine.map(|eq| (vk_factor(eq.src), vk_factor(eq.dst), vk_op(eq.op))),
                    theirs,
                    "component {func} {src} {dst} alpha {alpha}"
                );
            }
        }
    }
    for factor in [
        DestFactor::Zero,
        DestFactor::One,
        DestFactor::Src,
        DestFactor::SrcAlpha,
        DestFactor::OneMinusSrcAlpha,
    ] {
        let dest = DestBlend {
            colour: DestTerm {
                src: factor,
                dst: factor,
            },
            alpha: DestTerm {
                src: factor,
                dst: factor,
            },
        };
        assert_eq!(
            vk_factor(factor.factor()),
            proven_dest_factor(shader_dest(dest).color.src),
            "dest factor {factor:?}"
        );
    }
    for mask in 0..=255u8 {
        for fragment in [false, true] {
            assert_eq!(
                colour_write_mask(mask, fragment),
                proven_mask(mask, fragment).as_raw(),
                "mask {mask} fragment {fragment}"
            );
            assert_eq!(
                alpha_single_write_mask(mask, fragment),
                proven_alpha_mask(mask, fragment).as_raw(),
                "alpha mask {mask} fragment {fragment}"
            );
        }
    }
    for mode in 0..8u32 {
        for faces in [false, true] {
            let mine = judge_cull(mode, faces);
            let theirs = if faces {
                proven_cull(mode)
            } else {
                Some(vk::CullModeFlags::NONE)
            };
            match (mine, theirs) {
                (Ok(cull), Some(flags)) => assert_eq!(cull.word(), flags.as_raw(), "cull {mode}"),
                (Err(refusal), None) => {
                    assert_eq!(refusal.reason, IneligibleReason::BlendState);
                    assert_eq!(refusal.detail, u64::from(mode));
                }
                (mine, theirs) => panic!("cull {mode} faces {faces}: {mine:?} vs {theirs:?}"),
            }
        }
    }
    for primitive in [
        0u32,
        0x0400_0000,
        0x0800_0000,
        0x0c00_0000,
        0x1000_0000,
        0x1400_0000,
        7,
    ] {
        assert_eq!(primitive_has_faces(primitive), proven_faces(primitive));
    }
    for colour in [
        ColourKind::Unorm8,
        ColourKind::Srgb8,
        ColourKind::Float16,
        ColourKind::Raw64,
    ] {
        assert_eq!(
            colour.format_word(),
            vk_colour(colour).format().as_raw() as u32,
            "colour {colour:?}"
        );
    }
    for format in [
        DepthFormat::D32S8,
        DepthFormat::D24S8,
        DepthFormat::D32,
        DepthFormat::D16,
    ] {
        assert_eq!(format.word(), vk_depth_format(format).as_raw() as u32);
        assert_eq!(
            format.has_stencil(),
            proven_has_stencil(vk_depth_format(format))
        );
        assert_eq!(
            format.aspect_word(),
            depth_aspect(vk_depth_format(format)).as_raw()
        );
    }
}

#[test]
fn stencil_faces_match_the_proven_spelling_exactly() {
    let mut words = [0u32; 14];
    for (index, word) in words.iter_mut().enumerate() {
        *word = 0xdead_0000 | (index as u32 * 37 + 11);
    }
    let shapes = [DEFAULT_STENCIL, words, [0; 14], [u32::MAX; 14], {
        let mut w = DEFAULT_STENCIL;
        w[7] = 0;
        w
    }];
    for words in shapes {
        for two_sided in [false, true] {
            assert_eq!(
                stencil_is_default(&words, two_sided),
                proven_default(&words, two_sided),
                "default {words:?} two {two_sided}"
            );
        }
        for offset in [0usize, 7] {
            let mine = stencil_face(&words, offset);
            let theirs = proven_face(&words, offset);
            assert_eq!(vk_stencil_op(mine.fail), theirs.fail_op);
            assert_eq!(vk_stencil_op(mine.pass), theirs.pass_op);
            assert_eq!(vk_stencil_op(mine.depth_fail), theirs.depth_fail_op);
            assert_eq!(vk_compare(mine.compare), theirs.compare_op);
            assert_eq!(mine.compare_mask, theirs.compare_mask);
            assert_eq!(mine.write_mask, theirs.write_mask);
            assert_eq!(mine.reference, theirs.reference);
        }
    }
}

#[test]
fn blend_judgements_match_the_proven_verdicts_exactly() {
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
    let replace_dest = DestBlend {
        colour: DestTerm {
            src: DestFactor::One,
            dst: DestFactor::Zero,
        },
        alpha: DestTerm {
            src: DestFactor::One,
            dst: DestFactor::Zero,
        },
    };
    let states: [[u8; 7]; 14] = [
        [15, 1, 1, 4, 5, 4, 5],
        [15, 0, 0, 11, 11, 11, 11],
        [15, 1, 1, 11, 5, 4, 5],
        [15, 1, 1, 4, 5, 11, 5],
        [1, 1, 1, 11, 5, 10, 5],
        [14, 1, 1, 4, 5, 11, 11],
        [0, 9, 9, 11, 11, 11, 11],
        [15, 4, 5, 11, 200, 11, 200],
        [15, 9, 1, 4, 5, 4, 5],
        [15, 1, 9, 4, 5, 4, 5],
        [15, 1, 2, 1, 0, 1, 0],
        [15, 2, 1, 1, 0, 10, 0],
        [15, 3, 3, 2, 6, 8, 9],
        [8, 1, 1, 4, 5, 4, 5],
    ];
    for blend_state in states {
        for fragment in [false, true] {
            for colour in [
                ColourKind::Unorm8,
                ColourKind::Srgb8,
                ColourKind::Float16,
                ColourKind::Raw64,
            ] {
                for alpha_single in [false, true] {
                    for dual in [false, true] {
                        for dest_blend in [None, Some(dest), Some(replace_dest)] {
                            let raw64 = colour.is_raw64();
                            assert_eq!(
                                equations_used(
                                    blend_state[0],
                                    fragment,
                                    raw64,
                                    alpha_single,
                                    false,
                                    dual,
                                    dest_blend.is_some()
                                ),
                                proven_used(
                                    blend_state[0],
                                    fragment,
                                    raw64,
                                    alpha_single,
                                    dual,
                                    dest_blend.is_some()
                                ),
                                "used {blend_state:?} {fragment} {colour:?} {alpha_single} {dual}"
                            );
                            assert_eq!(
                                judge_blend_spellable(
                                    blend_state,
                                    fragment,
                                    raw64,
                                    alpha_single,
                                    false,
                                    dual,
                                    dest_blend.is_some()
                                )
                                .is_ok(),
                                proven_spellable(
                                    blend_state,
                                    fragment,
                                    raw64,
                                    alpha_single,
                                    dual,
                                    dest_blend.is_some()
                                ),
                                "spellable {blend_state:?} {fragment} {colour:?} {alpha_single} {dual}"
                            );
                            assert_eq!(
                                blend_needed(
                                    blend_state,
                                    fragment,
                                    colour,
                                    alpha_single,
                                    false,
                                    dual,
                                    dest_blend
                                ),
                                proven_needed(
                                    blend_state,
                                    fragment,
                                    vk_colour(colour),
                                    alpha_single,
                                    dual,
                                    dest_blend.map(shader_dest)
                                ),
                                "needed {blend_state:?} {fragment} {colour:?} {alpha_single} {dual}"
                            );
                        }
                    }
                }
            }
        }
    }
}

/// The proven pipeline spelling of one draw state,
/// composed from the proven tables exactly as creation
/// composes it, for comparison against `judge_state`.
struct ProvenSpelling {
    depth_test: bool,
    depth_write: bool,
    compare: vk::CompareOp,
    bias_enable: bool,
    stencil_test: bool,
    front: vk::StencilOpState,
    back: vk::StencilOpState,
    blend: Option<(
        bool,
        (vk::BlendFactor, vk::BlendFactor, vk::BlendOp),
        (vk::BlendFactor, vk::BlendFactor, vk::BlendOp),
        u32,
    )>,
    cull: vk::CullModeFlags,
}

fn proven_spelling(guest: &GuestState, scene: &SceneState) -> ProvenSpelling {
    let has_faces = proven_faces(guest.primitive);
    let cull = if has_faces {
        proven_cull(guest.cull_mode).expect("cull judged")
    } else {
        vk::CullModeFlags::NONE
    };
    let front = proven_face(&guest.stencil, 0);
    let back = if guest.two_sided {
        proven_face(&guest.stencil, 7)
    } else {
        front
    };
    let (colour_used, alpha_used) = proven_used(
        guest.blend_state[0],
        guest.fragment_enabled,
        scene.colour.is_raw64(),
        scene.alpha_single,
        scene.dual_source,
        scene.dest_blend.is_some(),
    );
    let replace = (
        vk::BlendFactor::ONE,
        vk::BlendFactor::ZERO,
        vk::BlendOp::ADD,
    );
    let colour = if colour_used {
        proven_component(
            guest.blend_state[1],
            guest.blend_state[3],
            guest.blend_state[4],
            false,
        )
        .expect("spellable")
    } else {
        replace
    };
    let alpha = if alpha_used {
        proven_component(
            guest.blend_state[2],
            guest.blend_state[5],
            guest.blend_state[6],
            true,
        )
        .expect("spellable")
    } else {
        replace
    };
    let (colour, alpha) = if scene.dual_source {
        (
            (
                vk::BlendFactor::ONE,
                vk::BlendFactor::SRC1_COLOR,
                vk::BlendOp::ADD,
            ),
            (
                vk::BlendFactor::ONE,
                vk::BlendFactor::SRC1_ALPHA,
                vk::BlendOp::ADD,
            ),
        )
    } else if let Some(dest) = scene.dest_blend {
        let dest = shader_dest(dest);
        (
            (
                proven_dest_factor(dest.color.src),
                proven_dest_factor(dest.color.dst),
                vk::BlendOp::ADD,
            ),
            (
                proven_dest_factor(dest.alpha.src),
                proven_dest_factor(dest.alpha.dst),
                vk::BlendOp::ADD,
            ),
        )
    } else {
        (colour, alpha)
    };
    let (colour, alpha) = if scene.alpha_single {
        let red = |factor: vk::BlendFactor| match factor {
            vk::BlendFactor::DST_ALPHA => vk::BlendFactor::DST_COLOR,
            vk::BlendFactor::ONE_MINUS_DST_ALPHA => vk::BlendFactor::ONE_MINUS_DST_COLOR,
            other => other,
        };
        let respelled = (red(alpha.0), red(alpha.1), alpha.2);
        (respelled, respelled)
    } else {
        (colour, alpha)
    };
    ProvenSpelling {
        depth_test: proven_depth_needed(guest.depth_func, guest.depth_write),
        depth_write: guest.depth_write,
        compare: proven_compare(guest.depth_func >> 22),
        bias_enable: has_faces
            && guest.depth_bias != (0, 0)
            && proven_depth_needed(guest.depth_func, guest.depth_write),
        stencil_test: !proven_default(&guest.stencil, guest.two_sided),
        front,
        back,
        blend: (!scene.depth_only).then(|| {
            (
                proven_needed(
                    guest.blend_state,
                    guest.fragment_enabled,
                    vk_colour(scene.colour),
                    scene.alpha_single,
                    scene.dual_source,
                    scene.dest_blend.map(shader_dest),
                ),
                colour,
                alpha,
                if scene.alpha_single {
                    proven_alpha_mask(guest.blend_state[0], guest.fragment_enabled).as_raw()
                } else {
                    proven_mask(guest.blend_state[0], guest.fragment_enabled).as_raw()
                },
            )
        }),
        cull,
    }
}

#[test]
fn judged_state_matches_the_proven_pipeline_spelling_exactly() {
    let dest = DestBlend {
        colour: DestTerm {
            src: DestFactor::Src,
            dst: DestFactor::SrcAlpha,
        },
        alpha: DestTerm {
            src: DestFactor::Zero,
            dst: DestFactor::OneMinusSrcAlpha,
        },
    };
    let mut guests = Vec::new();
    for depth_func in [0u32, 1 << 22, 7 << 22, 0xffff_ffff] {
        for depth_write in [false, true] {
            let mut g = guest();
            g.depth_func = depth_func;
            g.depth_write = depth_write;
            g.depth_bias = (2, -3);
            guests.push(g);
        }
    }
    let mut two = guest();
    two.two_sided = true;
    two.stencil = [
        2 << 25,
        1,
        2,
        3,
        0x0f,
        0xf0,
        7,
        5 << 25,
        6,
        7,
        0,
        0xff,
        0x3c,
        9,
    ];
    two.cull_mode = 1;
    guests.push(two);
    let mut line = guest();
    line.primitive = 0x1400_0000;
    line.cull_mode = 9;
    line.depth_bias = (4, 4);
    guests.push(line);
    let mut masked = guest();
    masked.blend_state = [0, 1, 1, 4, 5, 4, 5];
    guests.push(masked);
    let mut disabled = guest();
    disabled.fragment_enabled = false;
    guests.push(disabled);

    for guest in &guests {
        for colour in [ColourKind::Unorm8, ColourKind::Float16, ColourKind::Raw64] {
            for alpha_single in [false, true] {
                for dual in [false, true] {
                    for dest_blend in [None, Some(dest)] {
                        for depth_only in [false, true] {
                            let mut scene = scene_state();
                            scene.colour = colour;
                            scene.alpha_single = alpha_single;
                            scene.dual_source = dual;
                            scene.dest_blend = dest_blend;
                            scene.depth_only = depth_only;
                            let mine = judge_state(guest, &scene).expect("judged");
                            let theirs = proven_spelling(guest, &scene);
                            let shape = format!("{guest:?} {scene:?}");
                            assert_eq!(mine.depth.test_enable, theirs.depth_test, "{shape}");
                            assert_eq!(mine.depth.write_enable, theirs.depth_write, "{shape}");
                            assert_eq!(vk_compare(mine.depth.compare), theirs.compare, "{shape}");
                            assert_eq!(mine.depth.bias_enable, theirs.bias_enable, "{shape}");
                            assert_eq!(mine.depth.bias_constant, guest.depth_bias.1 as f32);
                            assert_eq!(mine.depth.bias_slope, guest.depth_bias.0 as f32);
                            assert_eq!(mine.depth.bias_clamp, 0.0);
                            assert!(mine.depth.clamp_enable, "{shape}");
                            assert_eq!(mine.stencil.test_enable, theirs.stencil_test, "{shape}");
                            assert_eq!(
                                vk_stencil_op(mine.stencil.front.fail),
                                theirs.front.fail_op
                            );
                            assert_eq!(vk_stencil_op(mine.stencil.back.pass), theirs.back.pass_op);
                            assert_eq!(
                                mine.stencil.references,
                                (theirs.front.reference, theirs.back.reference),
                                "{shape}"
                            );
                            assert_eq!(mine.cull.word(), theirs.cull.as_raw(), "{shape}");
                            match (mine.blend, theirs.blend) {
                                (None, None) => {}
                                (Some(mine), Some((enable, colour, alpha, mask))) => {
                                    assert_eq!(mine.enable, enable, "{shape}");
                                    assert_eq!(
                                        (
                                            vk_factor(mine.colour.src),
                                            vk_factor(mine.colour.dst),
                                            vk_op(mine.colour.op)
                                        ),
                                        colour,
                                        "{shape}"
                                    );
                                    assert_eq!(
                                        (
                                            vk_factor(mine.alpha.src),
                                            vk_factor(mine.alpha.dst),
                                            vk_op(mine.alpha.op)
                                        ),
                                        alpha,
                                        "{shape}"
                                    );
                                    assert_eq!(mine.write_mask, mask, "{shape}");
                                    assert_eq!(
                                        judge_state(guest, &scene).expect("judged").blend_words(),
                                        [
                                            colour.0.as_raw() as u32,
                                            colour.1.as_raw() as u32,
                                            colour.2.as_raw() as u32,
                                            alpha.0.as_raw() as u32,
                                            alpha.1.as_raw() as u32,
                                            alpha.2.as_raw() as u32,
                                        ],
                                        "{shape} blend words"
                                    );
                                }
                                (mine, theirs) => panic!("{shape}: blend {mine:?} vs {theirs:?}"),
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn canonical_state_matches_the_proven_key_exactly() {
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
    let mut shapes: Vec<(GuestState, SceneState, CanonicalScene)> = Vec::new();
    for depth_only in [false, true] {
        for depthless in [false, true] {
            for colour in [ColourKind::Unorm8, ColourKind::Float16, ColourKind::Raw64] {
                for alpha_single in [false, true] {
                    let mut g = guest();
                    g.blend_state = [0x1f, 1, 2, 1, 0, 10, 0];
                    g.depth_func = 0xffff_ffff;
                    g.depth_bias = (3, 5);
                    g.stencil = [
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
                    shapes.push((
                        g,
                        SceneState {
                            colour,
                            alpha_single,
                            depth_only,
                            depthless,
                            dest_blend: Some(dest),
                            ..scene_state()
                        },
                        CanonicalScene {
                            depth_only,
                            depthless,
                            samples: 4,
                            needs_dest: true,
                        },
                    ));
                }
            }
        }
    }
    // One-sided, masked-off, min/max, line and dual
    // spellings beside the matrix above.
    let mut one = guest();
    one.stencil[0] = 2 << 25;
    one.stencil[3] = 2;
    one.stencil[7..].fill(0x77);
    shapes.push((one, scene_state(), CanonicalScene::default()));
    let mut masked = guest();
    masked.blend_state = [0, 1, 1, 4, 5, 4, 5];
    shapes.push((
        masked,
        SceneState {
            dual_source: true,
            ..scene_state()
        },
        CanonicalScene::default(),
    ));
    let mut minmax = guest();
    minmax.blend_state = [15, 4, 5, 11, 200, 11, 200];
    shapes.push((minmax, scene_state(), CanonicalScene::default()));
    let mut line = guest();
    line.primitive = 0x1400_0000;
    line.cull_mode = 2;
    line.depth_bias = (1, 1);
    shapes.push((line, scene_state(), CanonicalScene::default()));

    for (guest, scene, canonical_scene) in &shapes {
        let mine = canonicalise(guest, scene, *canonical_scene);
        let mut theirs = ProvenKey {
            vprog: Arc::from([]),
            fprog: Arc::from([]),
            patched: Arc::from([]),
            colour_masked_off: false,
            attr_interface: 0,
            vertex_layout: Vec::new(),
            sampler_units: Vec::new(),
            vertex_sampler_units: Vec::new(),
            mem_windows: [None, None],
            vsa_lanes: 0,
            fsa_lanes: 0,
            blend_state: guest.blend_state,
            fragment_program_enabled: guest.fragment_enabled,
            depth_write: guest.depth_write,
            depth_func: guest.depth_func,
            depth_bias: guest.depth_bias,
            cull_mode: guest.cull_mode,
            stencil: guest.stencil,
            two_sided: guest.two_sided,
            depth_format: vk_depth_format(scene.depth_format),
            colour: vk_colour(scene.colour),
            alpha_single: scene.alpha_single,
            needs_dest: canonical_scene.needs_dest,
            dest_input: false,
            dual_source: scene.dual_source,
            dest_blend: scene.dest_blend.map(shader_dest),
            primitive: guest.primitive,
            samples: canonical_scene.samples,
            depth_clamp: scene.device_depth_clamp,
            depth_only: canonical_scene.depth_only,
            depthless: canonical_scene.depthless,
            fragment_elided: false,
            zero_bias_units: 0,
        };
        theirs.canonicalize();
        let shape = format!("{guest:?} {scene:?} {canonical_scene:?}");
        assert_eq!(mine.guest.blend_state, theirs.blend_state, "{shape}");
        assert_eq!(
            mine.guest.fragment_enabled, theirs.fragment_program_enabled,
            "{shape}"
        );
        assert_eq!(mine.guest.depth_write, theirs.depth_write, "{shape}");
        assert_eq!(mine.guest.depth_func, theirs.depth_func, "{shape}");
        assert_eq!(mine.guest.depth_bias, theirs.depth_bias, "{shape}");
        assert_eq!(mine.guest.cull_mode, theirs.cull_mode, "{shape}");
        assert_eq!(mine.guest.stencil, theirs.stencil, "{shape}");
        assert_eq!(mine.guest.two_sided, theirs.two_sided, "{shape}");
        assert_eq!(mine.guest.primitive, theirs.primitive, "{shape}");
        assert_eq!(vk_colour(mine.colour), theirs.colour, "{shape}");
        assert_eq!(mine.alpha_single, theirs.alpha_single, "{shape}");
        assert_eq!(
            vk_depth_format(mine.depth_format),
            theirs.depth_format,
            "{shape}"
        );
        assert_eq!(mine.dual_source, theirs.dual_source, "{shape}");
        assert_eq!(
            mine.dest_blend.map(shader_dest),
            theirs.dest_blend,
            "{shape}"
        );
    }
}

#[test]
fn depth_format_and_counts_match_the_proven_choice_exactly() {
    let formats = [
        DepthFormat::D32S8,
        DepthFormat::D24S8,
        DepthFormat::D32,
        DepthFormat::D16,
    ];
    for stencil_needed in [false, true] {
        for offered_mask in 0..16u32 {
            let offered = |format: DepthFormat| {
                let index = formats.iter().position(|f| *f == format).expect("format");
                offered_mask & (1 << index) != 0
            };
            let mine = choose_depth_format(stencil_needed, offered);
            let theirs = choose_gxm_depth_format(
                &formats.map(|format| {
                    (
                        vk_depth_format(format),
                        if offered(format) {
                            vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT
                        } else {
                            vk::FormatFeatureFlags::empty()
                        },
                    )
                }),
                stencil_needed,
            );
            assert_eq!(mine.map(vk_depth_format), theirs, "mask {offered_mask}");
        }
    }
    for sampled in [false, true] {
        for counts in [None, Some(0u32), Some(0b10), Some(0b10100), Some(u32::MAX)] {
            for samples in [0u32, 1, 2, 4, 8] {
                let proven_counts = counts.map(|mask| {
                    let mut flags = vk::SampleCountFlags::empty();
                    if mask & (1 << 1) != 0 {
                        flags |= vk::SampleCountFlags::TYPE_1;
                    }
                    if mask & (1 << 2) != 0 {
                        flags |= vk::SampleCountFlags::TYPE_2;
                    }
                    if mask & (1 << 4) != 0 {
                        flags |= vk::SampleCountFlags::TYPE_4;
                    }
                    flags
                });
                assert_eq!(
                    sampled_counts_carry(sampled, counts, samples),
                    proven_counts_carry(sampled, proven_counts, samples),
                    "counts {counts:?} samples {samples}"
                );
            }
        }
    }
}

#[test]
fn depth_intent_and_store_range_match_the_proven_verdicts_exactly() {
    for zls_on in [false, true] {
        for depth_addr in [0u32, 0x4000] {
            for depth_load_addr in [0u32, 0x8000] {
                for zls_control in [0u32, 0x2, 0x4, 0x6, 0xffff_ffff] {
                    for has_draws in [false, true] {
                        for samples in [1u32, 2, 4] {
                            let facts = DepthIntentFacts {
                                zls_on,
                                depth_addr,
                                depth_load_addr,
                                zls_control,
                                has_draws,
                                width: 64,
                                height: 32,
                                format: DepthFormat::D24S8,
                                samples,
                            };
                            let mut proven_scene = scene(if has_draws {
                                vec![draw([1.0, 0.0, 0.0, 1.0])]
                            } else {
                                Vec::new()
                            });
                            proven_scene.depth_addr = depth_addr;
                            proven_scene.depth_load_addr = depth_load_addr;
                            proven_scene.zls_control = zls_control;
                            let theirs = proven_intent(
                                &proven_scene,
                                64,
                                32,
                                vk::Format::D24_UNORM_S8_UINT,
                                samples,
                                zls_on,
                            );
                            let mine = depth_intent(&facts);
                            let key = |key: Option<DepthSurfaceKey>| {
                                key.map(|key| {
                                    (
                                        key.addr,
                                        key.width,
                                        key.height,
                                        key.format.word(),
                                        key.samples,
                                    )
                                })
                            };
                            let proven_key =
                                |key: Option<crate::vulkan::scene_plan_surface::DepthKey>| {
                                    key.map(|key| {
                                        (
                                            key.addr,
                                            key.width,
                                            key.height,
                                            key.format as u32,
                                            key.samples,
                                        )
                                    })
                                };
                            assert_eq!(key(mine.load), proven_key(theirs.load), "{facts:?}");
                            assert_eq!(key(mine.store), proven_key(theirs.store), "{facts:?}");
                        }
                    }
                }
            }
        }
    }
    // The store range at the target extent, single
    // sample as the fixture spells it, and depth-only.
    for depth_only in [false, true] {
        let mut proven_scene = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
        proven_scene.depth_addr = 0x4000;
        proven_scene.zls_control = 0x4;
        if depth_only {
            proven_scene.target = None;
            proven_scene.depth_extent = Some((64, 32));
        } else if let Some(target) = proven_scene.target.as_mut() {
            target.width = 64;
            target.height = 32;
        }
        let facts = DepthIntentFacts {
            zls_on: true,
            depth_addr: 0x4000,
            depth_load_addr: 0,
            zls_control: 0x4,
            has_draws: true,
            width: 64,
            height: 32,
            format: DepthFormat::D32S8,
            samples: 1,
        };
        assert_eq!(
            depth_store_range(&facts),
            proven_store_range(&proven_scene, true),
            "depth_only {depth_only}"
        );
    }
}

#[test]
fn attachment_and_gate_verdicts_match_the_proven_spelling_exactly() {
    for depth_only in [false, true] {
        for depthless in [false, true] {
            for load_depth in [false, true] {
                for store_depth in [false, true] {
                    for preserve in [false, true] {
                        for samples in [1u32, 2, 4] {
                            let mine = depth_attachment(&DepthAttachmentFacts {
                                depth_only,
                                depthless,
                                load_depth,
                                store_depth,
                                preserve,
                            });
                            // The pass canonicalises depthless
                            // and depth-only before spelling
                            // attachments; mirror that here.
                            let canonical_depthless = depthless && !depth_only;
                            let attachments = pass_attachments(
                                vk::Format::D32_SFLOAT_S8_UINT,
                                ProvenColour::Unorm8,
                                samples,
                                false,
                                load_depth && !canonical_depthless,
                                store_depth && !canonical_depthless,
                                preserve,
                                depth_only,
                                canonical_depthless,
                                true,
                            );
                            let depth = attachments
                                .iter()
                                .find(|a| a.format == vk::Format::D32_SFLOAT_S8_UINT);
                            match (mine, depth) {
                                (None, None) => {}
                                (Some(mine), Some(theirs)) => {
                                    assert_eq!(mine.load.word(), theirs.load_op.as_raw() as u32);
                                    assert_eq!(mine.store.word(), theirs.store_op.as_raw() as u32);
                                    assert_eq!(
                                        mine.stencil_load.word(),
                                        theirs.stencil_load_op.as_raw() as u32
                                    );
                                    assert_eq!(
                                        mine.stencil_store.word(),
                                        theirs.stencil_store_op.as_raw() as u32
                                    );
                                    assert_eq!(
                                        mine.initial_attachment_layout,
                                        theirs.initial_layout
                                            == vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
                                    );
                                    assert_eq!(
                                        theirs.final_layout,
                                        vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
                                    );
                                }
                                (mine, theirs) => panic!(
                                    "attachment {depth_only} {depthless} {load_depth} {store_depth} {preserve}: {mine:?} vs {theirs:?}"
                                ),
                            }
                        }
                    }
                }
            }
        }
    }
    for depth_only in [false, true] {
        for stencil in [false, true] {
            for load in [false, true] {
                for store in [false, true] {
                    for sample_store in [false, true] {
                        for draw_needs in [false, true] {
                            let mine = DepthUnused {
                                depth_only,
                                stencil_needed: stencil,
                                load_asked: load,
                                store,
                                sample_store,
                            }
                            .allows(|| draw_needs);
                            let theirs = DepthUnusedGate {
                                depth_only,
                                stencil_needed: stencil,
                                depth_load: load,
                                depth_store: store,
                                depth_sample_store: sample_store,
                            }
                            .allows(|| draw_needs);
                            assert_eq!(mine, theirs);
                        }
                    }
                }
            }
        }
    }
    for retain in [false, true] {
        for guest_store in [false, true] {
            for named in [false, true] {
                assert_eq!(
                    depth_sample_store_stands(retain, guest_store, named),
                    DepthSampleStoreGate {
                        retain_depth_sample: retain,
                        guest_store,
                        depth_named: named,
                    }
                    .allows()
                );
            }
        }
    }
    // Hand-off refusals: mismatch and multisample
    // transfer refuse as TargetMsaa ahead of the
    // transfer-feature DepthLoad, in that order.
    for samples in [1u32, 2, 4] {
        for store in [false, true] {
            for load_served in [false, true] {
                for sample_store in [false, true] {
                    for mismatch in [false, true] {
                        for msaa_ok in [false, true] {
                            for transfer_ok in [false, true] {
                                let gate = DepthHandoffGate {
                                    samples,
                                    depth_store: store,
                                    depth_load: load_served,
                                    depth_sample_store: sample_store,
                                };
                                let proven_reason =
                                    if mismatch || gate.refuses_msaa_transfer(|| msaa_ok) {
                                        Some(IneligibleReason::TargetMsaa)
                                    } else if gate.refuses_transfer_features(if transfer_ok {
                                        vk::FormatFeatureFlags::TRANSFER_SRC
                                            | vk::FormatFeatureFlags::TRANSFER_DST
                                    } else {
                                        vk::FormatFeatureFlags::TRANSFER_SRC
                                    }) {
                                        Some(IneligibleReason::DepthLoad)
                                    } else {
                                        None
                                    };
                                let mine = DepthHandoff {
                                    samples,
                                    store,
                                    load_served,
                                    sample_store,
                                    load_mismatch: mismatch,
                                    load_addr: 0x4000,
                                }
                                .judge(|| msaa_ok, transfer_ok);
                                assert_eq!(
                                    mine.map_err(|refusal| refusal.reason),
                                    proven_reason.map_or(Ok(()), Err),
                                    "handoff {samples} {store} {load_served} {sample_store} {mismatch}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

/// One pixel draw: guest state, scene facts, vertices
/// (position xyz, colour rgba) and whether the fragment
/// emits a second blend source.
struct PixelDraw {
    guest: GuestState,
    scene: SceneState,
    vertices: Vec<[f32; 7]>,
    dual: bool,
}

fn quad(x0: f32, x1: f32, z: f32, colour: [f32; 4]) -> Vec<[f32; 7]> {
    let v = |x: f32, y: f32| [x, y, z, colour[0], colour[1], colour[2], colour[3]];
    vec![
        v(x0, -1.0),
        v(x1, -1.0),
        v(x0, 1.0),
        v(x1, -1.0),
        v(x1, 1.0),
        v(x0, 1.0),
    ]
}

fn reversed(mut vertices: Vec<[f32; 7]>) -> Vec<[f32; 7]> {
    for triangle in vertices.chunks_exact_mut(3) {
        triangle.swap(1, 2);
    }
    vertices
}

fn pixel_draw(vertices: Vec<[f32; 7]>) -> PixelDraw {
    let mut guest = guest();
    guest.blend_state = [15, 0, 0, 0, 0, 0, 0];
    PixelDraw {
        guest,
        scene: scene_state(),
        vertices,
        dual: false,
    }
}

fn stencil_words(front: (u32, u32, u32), back: (u32, u32, u32)) -> [u32; 14] {
    // (compare code, pass op, reference) a face; fail
    // and depth-fail keep, masks whole.
    let face = |(compare, pass, reference): (u32, u32, u32)| {
        [compare << 25, 0, 0, pass, 0xff, 0xff, reference]
    };
    let mut words = [0u32; 14];
    words[..7].copy_from_slice(&face(front));
    words[7..].copy_from_slice(&face(back));
    words
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Spelling {
    Mine,
    Proven,
}

/// The Vulkan pipeline state one spelling names, so the
/// picture compares the spellings and nothing else.
struct VkState {
    depth_test: bool,
    depth_write: bool,
    compare: vk::CompareOp,
    bias_enable: bool,
    bias_constant: f32,
    bias_slope: f32,
    clamp_enable: bool,
    stencil_test: bool,
    front: vk::StencilOpState,
    back: vk::StencilOpState,
    references: (u32, u32),
    blend: Option<(
        bool,
        (vk::BlendFactor, vk::BlendFactor, vk::BlendOp),
        (vk::BlendFactor, vk::BlendFactor, vk::BlendOp),
        u32,
    )>,
    cull: vk::CullModeFlags,
}

fn vk_face(face: StencilFace) -> vk::StencilOpState {
    vk::StencilOpState::default()
        .fail_op(vk_stencil_op(face.fail))
        .pass_op(vk_stencil_op(face.pass))
        .depth_fail_op(vk_stencil_op(face.depth_fail))
        .compare_op(vk_compare(face.compare))
        .compare_mask(face.compare_mask)
        .write_mask(face.write_mask)
        .reference(face.reference)
}

fn vk_state(draw: &PixelDraw, spelling: Spelling) -> VkState {
    match spelling {
        Spelling::Mine => {
            let judged = judge_state(&draw.guest, &draw.scene).expect("judged");
            VkState {
                depth_test: judged.depth.test_enable,
                depth_write: judged.depth.write_enable,
                compare: vk_compare(judged.depth.compare),
                bias_enable: judged.depth.bias_enable,
                bias_constant: judged.depth.bias_constant,
                bias_slope: judged.depth.bias_slope,
                clamp_enable: judged.depth.clamp_enable,
                stencil_test: judged.stencil.test_enable,
                front: vk_face(judged.stencil.front),
                back: vk_face(judged.stencil.back),
                references: judged.stencil.references,
                blend: judged.blend.map(|blend| {
                    (
                        blend.enable,
                        (
                            vk_factor(blend.colour.src),
                            vk_factor(blend.colour.dst),
                            vk_op(blend.colour.op),
                        ),
                        (
                            vk_factor(blend.alpha.src),
                            vk_factor(blend.alpha.dst),
                            vk_op(blend.alpha.op),
                        ),
                        blend.write_mask,
                    )
                }),
                cull: vk::CullModeFlags::from_raw(judged.cull.word()),
            }
        }
        Spelling::Proven => {
            let proven = proven_spelling(&draw.guest, &draw.scene);
            VkState {
                depth_test: proven.depth_test,
                depth_write: proven.depth_write,
                compare: proven.compare,
                bias_enable: proven.bias_enable,
                bias_constant: draw.guest.depth_bias.1 as f32,
                bias_slope: draw.guest.depth_bias.0 as f32,
                clamp_enable: draw.scene.device_depth_clamp,
                stencil_test: proven.stencil_test,
                front: proven.front,
                back: proven.back,
                references: (proven.front.reference, proven.back.reference),
                blend: proven.blend,
                cull: proven.cull,
            }
        }
    }
}

#[test]
fn state_pixel_shapes_match_the_proven_picture_on_a_device() {
    let mut shapes: Vec<(&str, Vec<PixelDraw>, Option<Vec<PixelDraw>>)> = Vec::new();

    // Depth, stencil and blend in one pass: a blended
    // red surface writes depth and stencil, a green
    // half passes both tests nearer, a blue half fails
    // depth behind it.
    let mut base = pixel_draw(quad(-1.0, 1.0, 0.5, [1.0, 0.0, 0.0, 0.5]));
    base.guest.blend_state = [15, 1, 1, 4, 5, 4, 5];
    base.guest.stencil = stencil_words((7, 2, 7), (7, 2, 7));
    let mut nearer = pixel_draw(quad(-1.0, 0.0, 0.25, [0.0, 1.0, 0.0, 0.5]));
    nearer.guest.blend_state = [15, 1, 1, 4, 5, 4, 5];
    nearer.guest.depth_write = false;
    nearer.guest.stencil = stencil_words((2, 0, 7), (2, 0, 7));
    let mut behind = pixel_draw(quad(0.0, 1.0, 0.75, [0.0, 0.0, 1.0, 1.0]));
    behind.guest.stencil = stencil_words((2, 0, 7), (2, 0, 7));
    shapes.push(("depth stencil blend", vec![base, nearer, behind], None));

    // Two-sided stencil: each winding replaces its own
    // reference, then each winding's test paints only
    // where its face wrote.
    let mut mark = pixel_draw(quad(-1.0, 1.0, 0.5, [1.0, 0.0, 0.0, 1.0]));
    mark.guest.two_sided = true;
    mark.guest.depth_write = false;
    mark.guest.depth_func = 7 << 22;
    mark.guest.stencil = stencil_words((7, 2, 3), (7, 2, 5));
    let mut mark_back = pixel_draw(reversed(quad(0.0, 1.0, 0.5, [1.0, 0.0, 0.0, 1.0])));
    mark_back.guest = mark.guest;
    let mut front_paint = pixel_draw(quad(-1.0, 1.0, 0.5, [0.0, 1.0, 0.0, 1.0]));
    front_paint.guest.two_sided = true;
    front_paint.guest.depth_write = false;
    front_paint.guest.depth_func = 7 << 22;
    front_paint.guest.stencil = stencil_words((2, 0, 3), (2, 0, 5));
    let mut back_paint = pixel_draw(reversed(quad(-1.0, 1.0, 0.5, [0.0, 0.0, 1.0, 1.0])));
    back_paint.guest = front_paint.guest;
    // The mark draws cover the left half in one winding
    // and the right in the other, whichever the device
    // calls front; the paints then split the picture.
    let mut mark_front = pixel_draw(quad(-1.0, 0.0, 0.5, [1.0, 0.0, 0.0, 1.0]));
    mark_front.guest = mark.guest;
    shapes.push((
        "two-sided stencil",
        vec![mark_front, mark_back, front_paint, back_paint],
        None,
    ));

    // A recovered destination blend replaces an
    // unspellable guest equation whole.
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
    let base = pixel_draw(quad(-1.0, 1.0, 0.5, [0.2, 0.4, 0.6, 1.0]));
    let mut recovered = pixel_draw(quad(-1.0, 1.0, 0.5, [1.0, 0.5, 0.0, 0.5]));
    recovered.guest.blend_state = [15, 1, 1, 11, 5, 4, 5];
    recovered.guest.depth_write = false;
    recovered.guest.depth_func = 7 << 22;
    recovered.scene.dest_blend = Some(dest);
    shapes.push(("destination blend", vec![base, recovered], None));

    // A dual-source lowering blends G + dst * F in the
    // unit, guest equation likewise replaced.
    let base = pixel_draw(quad(-1.0, 1.0, 0.5, [0.2, 0.4, 0.6, 1.0]));
    let mut dual = pixel_draw(quad(-1.0, 1.0, 0.5, [0.1, 0.2, 0.3, 0.4]));
    dual.guest.blend_state = [15, 1, 1, 11, 5, 4, 5];
    dual.guest.depth_write = false;
    dual.guest.depth_func = 7 << 22;
    dual.scene.dual_source = true;
    dual.dual = true;
    shapes.push(("dual source", vec![base, dual], None));

    // Depth clamp: a quad past the far plane clamps to
    // it and passes less-or-equal against the clear.
    let mut clamped = pixel_draw(quad(-1.0, 1.0, 1.5, [0.0, 1.0, 0.0, 1.0]));
    clamped.guest.depth_func = 3 << 22;
    shapes.push(("depth clamp", vec![clamped], None));

    // Single-channel alpha: the alpha equation blends
    // the stored red channel, green and blue untouched.
    let base = pixel_draw(quad(-1.0, 1.0, 0.5, [0.8, 0.1, 0.1, 1.0]));
    let mut single = pixel_draw(quad(-1.0, 1.0, 0.5, [0.2, 0.9, 0.9, 0.5]));
    single.guest.blend_state = [1, 1, 1, 4, 5, 8, 9];
    single.guest.depth_write = false;
    single.guest.depth_func = 7 << 22;
    single.scene.alpha_single = true;
    shapes.push(("alpha single", vec![base, single], None));

    // Cull: one winding of the two halves is discarded.
    let mut left = pixel_draw(quad(-1.0, 0.0, 0.5, [1.0, 0.0, 0.0, 1.0]));
    left.guest.cull_mode = 1;
    let mut right = pixel_draw(reversed(quad(0.0, 1.0, 0.5, [0.0, 1.0, 0.0, 1.0])));
    right.guest.cull_mode = 1;
    shapes.push(("cull", vec![left, right], None));

    // Depth bias: a sloped quad redrawn at its own
    // depth passes less only under a negative slope
    // bias.
    let sloped = |colour: [f32; 4]| {
        let v = |x: f32, y: f32| {
            let z = 0.5 + x * 0.1;
            [x, y, z, colour[0], colour[1], colour[2], colour[3]]
        };
        vec![
            v(-1.0, -1.0),
            v(1.0, -1.0),
            v(-1.0, 1.0),
            v(1.0, -1.0),
            v(1.0, 1.0),
            v(-1.0, 1.0),
        ]
    };
    let base = pixel_draw(sloped([1.0, 0.0, 0.0, 1.0]));
    let mut biased = pixel_draw(sloped([0.0, 0.0, 1.0, 1.0]));
    biased.guest.depth_bias = (-10, 0);
    shapes.push(("depth bias", vec![base, biased], None));

    // Load and store: the first pass stores colour,
    // depth and stencil; the resumed pass loads them
    // and tests against what stands.
    let mut first = pixel_draw(quad(-1.0, 1.0, 0.5, [1.0, 0.0, 0.0, 1.0]));
    first.guest.stencil = stencil_words((7, 2, 7), (7, 2, 7));
    let mut behind = pixel_draw(quad(-1.0, 1.0, 0.75, [0.0, 1.0, 0.0, 1.0]));
    behind.guest.stencil = stencil_words((2, 0, 7), (2, 0, 7));
    let mut nearer = pixel_draw(quad(-1.0, 0.0, 0.25, [0.0, 0.0, 1.0, 1.0]));
    nearer.guest.stencil = stencil_words((2, 0, 7), (2, 0, 7));
    shapes.push(("load store", vec![first], Some(vec![behind, nearer])));

    let mut pictures: Vec<(&str, Vec<u8>)> = Vec::new();
    for (name, draws, resumed) in &shapes {
        let Some(mine) = render(draws, resumed.as_deref(), Spelling::Mine) else {
            return; // no device and none required: words above still ran
        };
        let theirs = render(draws, resumed.as_deref(), Spelling::Proven)
            .expect("device stood for the first picture");
        assert_eq!(mine, theirs, "{name} picture differs");
        pictures.push((name, mine));
    }
    let picture = |name: &str| {
        &pictures
            .iter()
            .find(|(shape, _)| *shape == name)
            .expect("picture")
            .1
    };
    let pixel = |picture: &[u8], x: usize, y: usize| -> [u8; 4] {
        picture[(y * 16 + x) * 4..(y * 16 + x) * 4 + 4]
            .try_into()
            .expect("pixel")
    };
    // The nearer green half and the depth-failed red
    // half are different pictures, neither the clear.
    let depth = picture("depth stencil blend");
    assert_ne!(pixel(depth, 4, 8), pixel(depth, 12, 8));
    assert!(
        pixel(depth, 4, 8)[1] > 100,
        "green half {:?}",
        pixel(depth, 4, 8)
    );
    assert!(
        pixel(depth, 12, 8)[0] > 100,
        "red half {:?}",
        pixel(depth, 12, 8)
    );
    // Two-sided paints split the picture green and blue.
    let two = picture("two-sided stencil");
    let colours: std::collections::HashSet<[u8; 4]> = two
        .chunks_exact(4)
        .map(|px| px.try_into().expect("px"))
        .collect();
    assert!(
        colours.iter().any(|px| px[1] > 200),
        "green paint {colours:?}"
    );
    assert!(
        colours.iter().any(|px| px[2] > 200),
        "blue paint {colours:?}"
    );
    // Destination and dual-source blends are not the
    // same picture, and neither is the base alone.
    assert_ne!(picture("destination blend"), picture("dual source"));
    // The clamped quad drew; without the clamp spelling
    // it clips whole, pinned below by the variant.
    assert!(pixel(picture("depth clamp"), 8, 8)[1] > 200);
    // Alpha-single left green at the base value.
    let single = pixel(picture("alpha single"), 8, 8);
    assert!(single[1] < 60, "green untouched {single:?}");
    assert!(single[0] > 40 && single[0] < 160, "red blended {single:?}");
    // One cull half drew, the other stands clear.
    let cull = picture("cull");
    assert_ne!(pixel(cull, 4, 8), pixel(cull, 12, 8));
    // The biased redraw passed its own depth.
    assert!(pixel(picture("depth bias"), 8, 8)[2] > 200);
    // The resumed pass loaded depth and stencil: blue
    // nearer on the left, red standing on the right.
    let loaded = picture("load store");
    assert!(
        pixel(loaded, 4, 8)[2] > 200,
        "loaded left {:?}",
        pixel(loaded, 4, 8)
    );
    assert!(
        pixel(loaded, 12, 8)[0] > 200,
        "loaded right {:?}",
        pixel(loaded, 12, 8)
    );

    // The clamp variant: the same quad with the device
    // clamp spelled off clips whole, so the clamp
    // picture above is the clamp's doing.
    let mut unclamped = pixel_draw(quad(-1.0, 1.0, 1.5, [0.0, 1.0, 0.0, 1.0]));
    unclamped.guest.depth_func = 3 << 22;
    unclamped.scene.device_depth_clamp = false;
    let variant = render(&[unclamped], None, Spelling::Mine).expect("device stood");
    assert_ne!(variant, *picture("depth clamp"));
    assert!(
        pixel(&variant, 8, 8)[1] < 60,
        "clipped clear {:?}",
        pixel(&variant, 8, 8)
    );
}

/// Record one shape's draws on a real device under one
/// spelling and read the 16x16 picture back exact. A
/// resumed segment records in a second pass loading
/// colour, depth and stencil, its depth operations
/// spelled by the same side. `None` only where no
/// Vulkan device exists and none is required.
fn render(
    draws: &[PixelDraw],
    resumed: Option<&[PixelDraw]>,
    spelling: Spelling,
) -> Option<Vec<u8>> {
    let (width, height) = (16u32, 16u32);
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
    let supported = unsafe { instance.get_physical_device_features(physical) };
    let needs_dual = draws
        .iter()
        .chain(resumed.into_iter().flatten())
        .any(|draw| draw.dual);
    let needs_clamp = draws
        .iter()
        .chain(resumed.into_iter().flatten())
        .any(|draw| vk_state(draw, spelling).clamp_enable);
    if (needs_dual && supported.dual_src_blend == vk::FALSE)
        || (needs_clamp && supported.depth_clamp == vk::FALSE)
    {
        assert!(
            !required,
            "Vulkan required but dual-source or depth-clamp missing"
        );
        unsafe { instance.destroy_instance(None) };
        return None;
    }
    let features = vk::PhysicalDeviceFeatures::default()
        .dual_src_blend(supported.dual_src_blend == vk::TRUE)
        .depth_clamp(supported.depth_clamp == vk::TRUE);
    let priorities = [1.0f32];
    let device = unsafe {
        instance.create_device(
            physical,
            &vk::DeviceCreateInfo::default()
                .queue_create_infos(&[vk::DeviceQueueCreateInfo::default()
                    .queue_family_index(family)
                    .queue_priorities(&priorities)])
                .enabled_features(&features),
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
    let host_buffer = |size: u64, usage: vk::BufferUsageFlags| {
        let buffer = unsafe {
            device.create_buffer(
                &vk::BufferCreateInfo::default().size(size).usage(usage),
                None,
            )
        }
        .expect("buffer");
        let memory = allocate(
            unsafe { device.get_buffer_memory_requirements(buffer) },
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        );
        unsafe { device.bind_buffer_memory(buffer, memory, 0) }.expect("bind buffer");
        (buffer, memory)
    };
    let write = |memory: vk::DeviceMemory, bytes: &[u8]| {
        let mapped = unsafe {
            device.map_memory(memory, 0, bytes.len() as u64, vk::MemoryMapFlags::empty())
        }
        .expect("map") as *mut u8;
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), mapped, bytes.len()) };
        unsafe { device.unmap_memory(memory) };
    };
    let image = |format: vk::Format, usage: vk::ImageUsageFlags| {
        let image = unsafe {
            device.create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(format)
                    .extent(vk::Extent3D {
                        width,
                        height,
                        depth: 1,
                    })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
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
        (image, memory)
    };
    let view = |image: vk::Image, format: vk::Format, aspect: vk::ImageAspectFlags| {
        unsafe {
            device.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(format)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: aspect,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    }),
                None,
            )
        }
        .expect("view")
    };
    let (colour_image, colour_memory) = image(
        vk::Format::R8G8B8A8_UNORM,
        vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
    );
    let colour_view = view(
        colour_image,
        vk::Format::R8G8B8A8_UNORM,
        vk::ImageAspectFlags::COLOR,
    );
    let (depth_image, depth_memory) = image(
        vk::Format::D32_SFLOAT_S8_UINT,
        vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
    );
    let depth_view = view(
        depth_image,
        vk::Format::D32_SFLOAT_S8_UINT,
        vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
    );

    // The two passes: clear and store, then load and
    // store, the resumed depth operations spelled by
    // the side under test.
    let (load_op, store_op, stencil_load, stencil_store, initial_depth) = match spelling {
        Spelling::Mine => {
            let ops = depth_attachment(&DepthAttachmentFacts {
                load_depth: true,
                store_depth: true,
                ..DepthAttachmentFacts::default()
            })
            .expect("attachment");
            (
                vk::AttachmentLoadOp::from_raw(ops.load.word() as i32),
                vk::AttachmentStoreOp::from_raw(ops.store.word() as i32),
                vk::AttachmentLoadOp::from_raw(ops.stencil_load.word() as i32),
                vk::AttachmentStoreOp::from_raw(ops.stencil_store.word() as i32),
                if ops.initial_attachment_layout {
                    vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
                } else {
                    vk::ImageLayout::UNDEFINED
                },
            )
        }
        Spelling::Proven => {
            let attachments = pass_attachments(
                vk::Format::D32_SFLOAT_S8_UINT,
                ProvenColour::Unorm8,
                1,
                true,
                true,
                true,
                false,
                false,
                false,
                true,
            );
            let depth = attachments[1];
            (
                depth.load_op,
                depth.store_op,
                depth.stencil_load_op,
                depth.stencil_store_op,
                depth.initial_layout,
            )
        }
    };
    let pass = |colour_load: vk::AttachmentLoadOp,
                depth_load: vk::AttachmentLoadOp,
                depth_store: vk::AttachmentStoreOp,
                stencil_load: vk::AttachmentLoadOp,
                stencil_store: vk::AttachmentStoreOp,
                initial_colour: vk::ImageLayout,
                initial_depth: vk::ImageLayout| {
        unsafe {
            device.create_render_pass(
                &vk::RenderPassCreateInfo::default()
                    .attachments(&[
                        vk::AttachmentDescription::default()
                            .format(vk::Format::R8G8B8A8_UNORM)
                            .samples(vk::SampleCountFlags::TYPE_1)
                            .load_op(colour_load)
                            .store_op(vk::AttachmentStoreOp::STORE)
                            .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                            .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                            .initial_layout(initial_colour)
                            .final_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL),
                        vk::AttachmentDescription::default()
                            .format(vk::Format::D32_SFLOAT_S8_UINT)
                            .samples(vk::SampleCountFlags::TYPE_1)
                            .load_op(depth_load)
                            .store_op(depth_store)
                            .stencil_load_op(stencil_load)
                            .stencil_store_op(stencil_store)
                            .initial_layout(initial_depth)
                            .final_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
                    ])
                    .subpasses(&[vk::SubpassDescription::default()
                        .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
                        .color_attachments(&[vk::AttachmentReference {
                            attachment: 0,
                            layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                        }])
                        .depth_stencil_attachment(&vk::AttachmentReference {
                            attachment: 1,
                            layout: vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                        })]),
                None,
            )
        }
        .expect("render pass")
    };
    let clear_pass = pass(
        vk::AttachmentLoadOp::CLEAR,
        vk::AttachmentLoadOp::CLEAR,
        vk::AttachmentStoreOp::STORE,
        vk::AttachmentLoadOp::CLEAR,
        vk::AttachmentStoreOp::STORE,
        vk::ImageLayout::UNDEFINED,
        vk::ImageLayout::UNDEFINED,
    );
    let load_pass = pass(
        vk::AttachmentLoadOp::LOAD,
        load_op,
        store_op,
        stencil_load,
        stencil_store,
        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        initial_depth,
    );
    let framebuffer = |render_pass: vk::RenderPass| {
        unsafe {
            device.create_framebuffer(
                &vk::FramebufferCreateInfo::default()
                    .render_pass(render_pass)
                    .attachments(&[colour_view, depth_view])
                    .width(width)
                    .height(height)
                    .layers(1),
                None,
            )
        }
        .expect("framebuffer")
    };
    let clear_framebuffer = framebuffer(clear_pass);
    let load_framebuffer = framebuffer(load_pass);

    const VERTEX: &str = "struct VsOut { @builtin(position) position: vec4<f32>, \
         @location(0) colour: vec4<f32> }\n\
         @vertex fn vs_main(@location(0) position: vec3<f32>, \
         @location(1) colour: vec4<f32>) -> VsOut {\n\
         \x20 var out: VsOut;\n\
         \x20 out.position = vec4<f32>(position, 1.0);\n\
         \x20 out.colour = colour;\n\
         \x20 return out;\n}\n";
    let plain = format!(
        "{VERTEX}@fragment fn fs_main(@location(0) colour: vec4<f32>) \
         -> @location(0) vec4<f32> {{ return colour; }}"
    );
    let dual = format!(
        "enable dual_source_blending;\n{VERTEX}\
         struct Out {{ @location(0) @blend_src(0) g: vec4<f32>, \
                      @location(0) @blend_src(1) f: vec4<f32> }}\n\
         @fragment fn fs_main(@location(0) colour: vec4<f32>) -> Out \
         {{ return Out(colour, vec4<f32>(0.5, 0.25, 0.0, 0.5)); }}"
    );
    let module = |source: &str| {
        let words = wgsl_to_spirv(source).expect("module words");
        unsafe {
            device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
        }
        .expect("module")
    };
    let plain_module = module(&plain);
    let dual_module = module(&dual);
    let layout =
        unsafe { device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default(), None) }
            .expect("layout");

    let all: Vec<&PixelDraw> = draws.iter().chain(resumed.into_iter().flatten()).collect();
    let mut vertex_bytes = Vec::new();
    let mut offsets = Vec::new();
    for draw in &all {
        offsets.push((vertex_bytes.len() / 28) as u32);
        for vertex in &draw.vertices {
            for value in vertex {
                vertex_bytes.extend_from_slice(&value.to_le_bytes());
            }
        }
    }
    let (vertex_buffer, vertex_memory) = host_buffer(
        vertex_bytes.len() as u64,
        vk::BufferUsageFlags::VERTEX_BUFFER,
    );
    write(vertex_memory, &vertex_bytes);
    let (readback, readback_memory) = host_buffer(
        u64::from(width) * u64::from(height) * 4,
        vk::BufferUsageFlags::TRANSFER_DST,
    );

    let pipeline = |draw: &PixelDraw, render_pass: vk::RenderPass| {
        let state = vk_state(draw, spelling);
        let module = if draw.dual { dual_module } else { plain_module };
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
            .stride(28)
            .input_rate(vk::VertexInputRate::VERTEX)];
        let attributes = [
            vk::VertexInputAttributeDescription::default()
                .location(0)
                .binding(0)
                .format(vk::Format::R32G32B32_SFLOAT)
                .offset(0),
            vk::VertexInputAttributeDescription::default()
                .location(1)
                .binding(0)
                .format(vk::Format::R32G32B32A32_SFLOAT)
                .offset(12),
        ];
        let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&bindings)
            .vertex_attribute_descriptions(&attributes);
        let assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let viewport_state = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        let rasterizer = vk::PipelineRasterizationStateCreateInfo::default()
            .depth_clamp_enable(state.clamp_enable)
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(state.cull)
            .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
            .depth_bias_enable(state.bias_enable)
            .depth_bias_constant_factor(state.bias_constant)
            .depth_bias_slope_factor(state.bias_slope)
            .depth_bias_clamp(0.0)
            .line_width(1.0);
        let multisample = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(state.depth_test)
            .depth_write_enable(state.depth_write)
            .depth_compare_op(state.compare)
            .stencil_test_enable(state.stencil_test)
            .front(state.front)
            .back(state.back);
        let (enable, colour, alpha, mask) = state.blend.expect("colour attachment");
        let blend_attachments = [vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(enable)
            .src_color_blend_factor(colour.0)
            .dst_color_blend_factor(colour.1)
            .color_blend_op(colour.2)
            .src_alpha_blend_factor(alpha.0)
            .dst_alpha_blend_factor(alpha.1)
            .alpha_blend_op(alpha.2)
            .color_write_mask(vk::ColorComponentFlags::from_raw(mask))];
        let blend =
            vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_attachments);
        let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&[
            vk::DynamicState::VIEWPORT,
            vk::DynamicState::SCISSOR,
            vk::DynamicState::STENCIL_REFERENCE,
        ]);
        let info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vertex_input)
            .input_assembly_state(&assembly)
            .viewport_state(&viewport_state)
            .rasterization_state(&rasterizer)
            .multisample_state(&multisample)
            .depth_stencil_state(&depth_stencil)
            .color_blend_state(&blend)
            .dynamic_state(&dynamic)
            .layout(layout)
            .render_pass(render_pass)
            .subpass(0);
        let pipelines =
            unsafe { device.create_graphics_pipelines(vk::PipelineCache::null(), &[info], None) }
                .expect("pipeline");
        (pipelines[0], state.references)
    };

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
    unsafe { device.begin_command_buffer(command, &vk::CommandBufferBeginInfo::default()) }
        .expect("begin");
    let mut pipelines = Vec::new();
    let segment = |segment_draws: &[PixelDraw],
                   first: usize,
                   render_pass: vk::RenderPass,
                   framebuffer: vk::Framebuffer,
                   clears: &[vk::ClearValue],
                   pipelines: &mut Vec<vk::Pipeline>| {
        unsafe {
            device.cmd_begin_render_pass(
                command,
                &vk::RenderPassBeginInfo::default()
                    .render_pass(render_pass)
                    .framebuffer(framebuffer)
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D { width, height },
                    })
                    .clear_values(clears),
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
            device.cmd_bind_vertex_buffers(command, 0, &[vertex_buffer], &[0]);
        }
        for (index, draw) in segment_draws.iter().enumerate() {
            let (pipeline, references) = pipeline(draw, render_pass);
            pipelines.push(pipeline);
            unsafe {
                device.cmd_bind_pipeline(command, vk::PipelineBindPoint::GRAPHICS, pipeline);
                device.cmd_set_stencil_reference(
                    command,
                    vk::StencilFaceFlags::FRONT,
                    references.0,
                );
                device.cmd_set_stencil_reference(command, vk::StencilFaceFlags::BACK, references.1);
                device.cmd_draw(
                    command,
                    draw.vertices.len() as u32,
                    1,
                    offsets[first + index],
                    0,
                );
            }
        }
        unsafe { device.cmd_end_render_pass(command) };
    };
    let clears = [
        vk::ClearValue {
            color: vk::ClearColorValue {
                float32: [0.1, 0.1, 0.1, 1.0],
            },
        },
        vk::ClearValue {
            depth_stencil: vk::ClearDepthStencilValue {
                depth: depth_clear(1.0),
                stencil: 0,
            },
        },
    ];
    segment(
        draws,
        0,
        clear_pass,
        clear_framebuffer,
        &clears,
        &mut pipelines,
    );
    if let Some(resumed) = resumed {
        let barrier = |image: vk::Image,
                       aspect: vk::ImageAspectFlags,
                       layout: vk::ImageLayout,
                       access: vk::AccessFlags| {
            vk::ImageMemoryBarrier::default()
                .src_access_mask(access)
                .dst_access_mask(access)
                .old_layout(layout)
                .new_layout(layout)
                .image(image)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: aspect,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                })
        };
        unsafe {
            device.cmd_pipeline_barrier(
                command,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                    | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                    | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[
                    barrier(
                        colour_image,
                        vk::ImageAspectFlags::COLOR,
                        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                        vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                            | vk::AccessFlags::COLOR_ATTACHMENT_READ,
                    ),
                    barrier(
                        depth_image,
                        vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
                        vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                        vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE
                            | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ,
                    ),
                ],
            );
        }
        segment(
            resumed,
            draws.len(),
            load_pass,
            load_framebuffer,
            &clears,
            &mut pipelines,
        );
    }
    unsafe {
        device.cmd_pipeline_barrier(
            command,
            vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
            vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[vk::ImageMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
                .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
                .old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                .image(colour_image)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                })],
        );
        device.cmd_copy_image_to_buffer(
            command,
            colour_image,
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
    }
    let fence =
        unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }.expect("fence");
    unsafe {
        device
            .queue_submit(
                queue,
                &[vk::SubmitInfo::default().command_buffers(&[command])],
                fence,
            )
            .expect("submit");
        device
            .wait_for_fences(&[fence], true, u64::MAX)
            .expect("fence wait");
    }
    let mapped = unsafe {
        device.map_memory(
            readback_memory,
            0,
            u64::from(width) * u64::from(height) * 4,
            vk::MemoryMapFlags::empty(),
        )
    }
    .expect("map readback") as *const u8;
    let picture =
        unsafe { std::slice::from_raw_parts(mapped, (width * height * 4) as usize) }.to_vec();
    unsafe {
        device.unmap_memory(readback_memory);
        device.destroy_fence(fence, None);
        for pipeline in pipelines {
            device.destroy_pipeline(pipeline, None);
        }
        device.destroy_command_pool(pool, None);
        device.destroy_pipeline_layout(layout, None);
        device.destroy_shader_module(plain_module, None);
        device.destroy_shader_module(dual_module, None);
        device.destroy_framebuffer(clear_framebuffer, None);
        device.destroy_framebuffer(load_framebuffer, None);
        device.destroy_render_pass(clear_pass, None);
        device.destroy_render_pass(load_pass, None);
        device.destroy_image_view(colour_view, None);
        device.destroy_image_view(depth_view, None);
        device.destroy_image(colour_image, None);
        device.destroy_image(depth_image, None);
        device.free_memory(colour_memory, None);
        device.free_memory(depth_memory, None);
        device.destroy_buffer(vertex_buffer, None);
        device.destroy_buffer(readback, None);
        device.free_memory(vertex_memory, None);
        device.free_memory(readback_memory, None);
        device.destroy_device(None);
        instance.destroy_instance(None);
    }
    Some(picture)
}

/// Speed shape, run explicitly. Synthetic host bench:
/// one draw state judged whole, refounded against the
/// proven tables composed as creation composes them.
/// It prices the judgement, not a guest scene: no guest
/// draw records through the foundation yet.
#[test]
#[ignore = "bench: run with --ignored"]
fn bench_state_judgement_against_proven() {
    let mut guest = guest();
    guest.two_sided = true;
    guest.stencil = stencil_words((2, 2, 7), (3, 5, 9));
    guest.depth_bias = (2, -3);
    let scene = scene_state();
    let rounds = 100_000;
    let start = std::time::Instant::now();
    let mut words = 0u64;
    for _ in 0..rounds {
        let judged = judge_state(&guest, &scene).expect("judged");
        words += u64::from(judged.depth.compare.word()) + u64::from(judged.stencil.references.0);
    }
    let mine = start.elapsed();
    let start = std::time::Instant::now();
    for _ in 0..rounds {
        // The proven judgement whole, as the plan gate
        // and creation compose it: cull, stencil
        // attachment, blend spellability, then the
        // pipeline spelling.
        assert!(proven_cull(guest.cull_mode).is_some());
        assert!(!proven_default(&guest.stencil, guest.two_sided));
        assert!(proven_spellable(
            guest.blend_state,
            guest.fragment_enabled,
            false,
            false,
            false,
            false
        ));
        let proven = proven_spelling(&guest, &scene);
        words += proven.compare.as_raw() as u64 + u64::from(proven.front.reference);
    }
    eprintln!(
        "state judgement x{rounds}: refounded {mine:?}, proven {:?} (words {words})",
        start.elapsed()
    );
}

#[test]
fn scene_depth_format_and_sampleable_match_the_proven_device_verdicts() {
    use crate::vulkan::oracle_fixtures::{knob_read_lock, open_device};
    use crate::vulkan::scene_plan_depth::{depth_sampleable, scene_depth_format};
    use crate::vulkan::translate::sample_flags;

    let _knobs = knob_read_lock();
    let Some(device) = open_device() else {
        return; // no device and none required
    };
    // Stencil need and format choice whole, against the
    // proven scene judgement on this device: named
    // stencil, retained sample, hand-off bits, a
    // non-default stencil draw, a draw without a
    // program, and none of them, at each sample count.
    for samples in [1u32, 2, 4] {
        for shape in 0..6 {
            let mut proven_scene = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
            let target = proven_scene.target.expect("target");
            let mut need = StencilNeed {
                zls_on: crate::gpu_state::zls_on(),
                has_draws: true,
                ..StencilNeed::default()
            };
            let mut draws = vec![DrawStencil {
                rasterises: true,
                stencil: Some((DEFAULT_STENCIL, false)),
            }];
            let mut retain = false;
            match shape {
                0 => {}
                1 => {
                    proven_scene.stencil_addr = 0x5000;
                    need.stencil_named = true;
                }
                2 => {
                    retain = true;
                    need.retain_depth_sample = true;
                }
                3 => {
                    proven_scene.depth_addr = 0x4000;
                    proven_scene.zls_control = 0x4;
                    need.depth_named = true;
                    need.zls_control = 0x4;
                }
                4 => {
                    let mut words = DEFAULT_STENCIL;
                    words[0] = 2 << 25;
                    proven_scene.draws[0].gxp.as_mut().expect("gxp").stencil = words;
                    draws[0].stencil = Some((words, false));
                }
                _ => {
                    proven_scene.draws[0].gxp = None;
                    proven_scene.draws[0].index_count = 3;
                    draws[0].stencil = None;
                }
            }
            let mine_needed = stencil_needed(&need, draws);
            let theirs = scene_depth_format(&device, &proven_scene, &target, retain, samples);
            let mine = choose_depth_format(mine_needed, |format| {
                let vk_format = vk_depth_format(format);
                (samples == 1
                    || device
                        .image_sample_counts(
                            vk_format,
                            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
                        )
                        .is_some_and(|counts| counts.contains(sample_flags(samples))))
                    && device
                        .format_features(vk_format)
                        .contains(vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT)
            })
            .map(|format| (vk_depth_format(format), mine_needed));
            assert_eq!(mine, theirs, "samples {samples} shape {shape}");
        }
        for format in [
            DepthFormat::D32S8,
            DepthFormat::D24S8,
            DepthFormat::D32,
            DepthFormat::D16,
        ] {
            let vk_format = vk_depth_format(format);
            let counts = device.image_sample_counts(
                vk_format,
                vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
                    | vk::ImageUsageFlags::TRANSFER_SRC
                    | vk::ImageUsageFlags::TRANSFER_DST
                    | vk::ImageUsageFlags::SAMPLED,
            );
            let mask = counts.map(|counts| {
                let mut mask = 0u32;
                for count in [1u32, 2, 4] {
                    if counts.contains(sample_flags(count)) {
                        mask |= 1 << count;
                    }
                }
                mask
            });
            let mine = sampled_counts_carry(
                device
                    .format_features(vk_format)
                    .contains(vk::FormatFeatureFlags::SAMPLED_IMAGE),
                mask,
                samples,
            );
            assert_eq!(
                mine,
                depth_sampleable(&device, vk_format, samples),
                "sampleable {format:?} samples {samples}"
            );
        }
    }
}
