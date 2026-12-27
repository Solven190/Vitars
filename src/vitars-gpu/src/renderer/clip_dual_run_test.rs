//! Dual-run clip-w feed shapes, written from zero
//! for the refounded renderer: the same pairs, passes
//! and planned blocks through the proven measurement
//! and verdict and through `clip`, comparing stats
//! field by field, decisions and arena words exactly,
//! and pixels on lavapipe where the measured sign
//! reaches the shader. A difference here is a black
//! or mirrored pass, never averaged away.

use std::collections::HashMap;
use std::sync::Arc;

use vitars_platform::gpu::{
    GxmTexture, GxpAttr, GxpRecompile, GxpTex, RenderScene, TexelSeam, Texels,
};

use super::*;
use crate::gxm::{ClipStats, NegW, measure_clip};
use crate::vulkan::oracle_fixtures::{
    colour_fragment, draw, mem_vertex_program, sampler_vertex_program, scene, uniform_pair,
};
use crate::vulkan::scene_clip_verdict::{ClipVerdict, clip_sign, pair_key_value};

fn gxp_at(positions: &[[f32; 4]]) -> GxpRecompile {
    let mut gxp = draw([1.0, 0.0, 0.0, 1.0]).gxp.expect("gxp");
    let mut bytes = Vec::new();
    for position in positions {
        for value in position.iter().chain([1.0, 0.0, 0.0, 1.0].iter()) {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
    }
    gxp.vertices = bytes.into();
    gxp
}

fn bits(value: f32) -> u32 {
    value.to_bits()
}

fn assert_stats(name: &str, mine: &Option<Stats>, proven: &Option<ClipStats>) {
    match (mine, proven) {
        (None, None) => {}
        (Some(mine), Some(proven)) => {
            assert_eq!(mine.in_front, proven.in_front, "{name} in_front");
            assert_eq!(mine.behind, proven.behind, "{name} behind");
            assert_eq!(mine.sampled, proven.sampled, "{name} sampled");
            assert_eq!(mine.bbox.map(bits), proven.bbox.map(bits), "{name} bbox");
            assert_eq!(
                mine.depth_fit.map(|fit| (bits(fit.a), bits(fit.c))),
                proven.depth_fit.map(|(a, c)| (bits(a), bits(c))),
                "{name} depth fit"
            );
            assert_eq!(bits(mine.w_spread), bits(proven.w_spread), "{name} spread");
            assert_eq!(
                mine.first_vertex
                    .map(|(input, clip)| (input.map(bits), clip.map(bits))),
                proven
                    .first_vertex
                    .map(|(input, clip)| (input.map(bits), clip.map(bits))),
                "{name} first vertex"
            );
            assert_eq!(mine.mem_reads, proven.mem_reads, "{name} mem reads");
            assert_eq!(mine.mem_misses, proven.mem_misses, "{name} mem misses");
            assert_eq!(mine.first_miss, proven.first_miss, "{name} first miss");
            assert_eq!(mine.first_hit, proven.first_hit, "{name} first hit");
            assert_eq!(mine.window_bases, proven.window_bases, "{name} windows");
        }
        _ => panic!(
            "{name}: one side measured and the other did not: mine={} proven={}",
            mine.is_some(),
            proven.is_some()
        ),
    }
}

fn measure_both(name: &str, gxp: &GxpRecompile, key: u64) -> Measurement {
    let mut feed = ClipFeed::default();
    let (measurement, _) = feed.measure(gxp, key, Ask::default());
    let proven = measure_clip(gxp, key);
    assert_stats(name, &measurement.stats, &proven);
    measurement
}

const ORDINARY: [[f32; 4]; 3] = [
    [-0.5, -0.5, -0.5, 1.0],
    [0.5, 0.5, 0.0, 2.0],
    [0.0, 0.0, 1.0, 4.0],
];
const NEGATIVE: [[f32; 4]; 3] = [
    [0.5, 0.5, -1.5, -1.0],
    [-1.0, -1.0, -2.0, -2.0],
    [0.0, 0.0, -3.0, -4.0],
];

#[test]
fn measurement_matches_the_proven_stats_shape_by_shape() {
    let mut key = 0xC111_0000u64;
    let mut next = || {
        key += 1;
        key
    };
    let shapes: Vec<(&str, GxpRecompile)> = vec![
        ("ordinary perspective", gxp_at(&ORDINARY)),
        ("negative perspective", gxp_at(&NEGATIVE)),
        (
            "straddling the eye",
            gxp_at(&[ORDINARY[0], NEGATIVE[0], ORDINARY[2], NEGATIVE[2]]),
        ),
        (
            "constant w quad",
            gxp_at(&[
                [-1.0, -1.0, 0.0, 1.0],
                [1.0, -1.0, 0.0, 1.0],
                [1.0, 1.0, 0.0, 1.0],
                [-1.0, 1.0, 0.0, 1.0],
            ]),
        ),
        (
            "constant negative w quad",
            gxp_at(&[
                [-1.0, -1.0, 0.0, -1.0],
                [1.0, -1.0, 0.0, -1.0],
                [1.0, 1.0, 0.0, -1.0],
            ]),
        ),
        (
            "outside the frustum",
            gxp_at(
                &(0..32)
                    .map(|at| [10.0, 0.0, at as f32 * 0.1, 1.0 + (at % 3) as f32])
                    .collect::<Vec<_>>(),
            ),
        ),
        ("degenerate zero", gxp_at(&[[0.0; 4]; 32])),
        (
            "zero w beside perspective",
            gxp_at(&[[0.0, 0.0, 0.0, 0.0], ORDINARY[0], ORDINARY[2]]),
        ),
        (
            "nan position",
            gxp_at(&[[f32::NAN, 0.0, 0.0, 1.0], ORDINARY[0], ORDINARY[2]]),
        ),
        (
            "infinite w",
            gxp_at(&[[0.0, 0.0, 0.0, f32::INFINITY], ORDINARY[0], ORDINARY[2]]),
        ),
        ("one vertex", gxp_at(&[ORDINARY[0]])),
        (
            "sampled stride over a mesh",
            gxp_at(
                &(0..1000)
                    .map(|at| {
                        let w = 1.0 + (at % 7) as f32;
                        [0.1 * w, -0.2 * w, 0.5 * w - 1.0, w]
                    })
                    .collect::<Vec<_>>(),
            ),
        ),
        (
            "negative mesh sampled stride",
            gxp_at(
                &(0..777)
                    .map(|at| {
                        let w = -(1.0 + (at % 5) as f32);
                        [0.1 * w.abs(), 0.0, 0.5 * w - 1.0, w]
                    })
                    .collect::<Vec<_>>(),
            ),
        ),
    ];
    for (name, gxp) in &shapes {
        measure_both(name, gxp, next());
    }
    // The findings the caller logs, named per shape.
    let outside = measure_both(
        "outside finding",
        &gxp_at(
            &(0..32)
                .map(|at| [10.0, 0.0, 0.0, 1.0 + (at % 3) as f32])
                .collect::<Vec<_>>(),
        ),
        next(),
    );
    assert_eq!(outside.finding, Finding::OutsideFrustum);
    let degenerate = measure_both("degenerate finding", &gxp_at(&[[0.0; 4]; 32]), next());
    assert_eq!(degenerate.finding, Finding::Degenerate);
    let ordinary = measure_both("ordinary finding", &gxp_at(&ORDINARY), next());
    assert_eq!(ordinary.finding, Finding::Measured);
    assert_eq!(
        ordinary.stats.expect("stats").depth_fit,
        Some(DepthFit { a: 0.5, c: -1.0 }),
        "the fit the samples spell"
    );
}

#[test]
fn attribute_feed_matches_the_proven_measurement() {
    let mut key = 0xC222_0000u64;
    let mut next = || {
        key += 1;
        key
    };
    // Three-component position: the fetch fills w
    // with 1, and the measurement must read that 1.
    let mut gxp = gxp_at(&ORDINARY);
    let mut bytes = Vec::new();
    for position in [[-0.5f32, -0.5, 0.0], [0.5, 0.5, 0.0], [0.0, 0.0, 0.0]] {
        for value in position.iter().chain([1.0, 0.0, 0.0, 1.0].iter()) {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
    }
    gxp.vertices = bytes.into();
    gxp.vertex_stride = 28;
    gxp.attributes = Arc::from([
        GxpAttr {
            reg_index: 0,
            offset: 0,
            gxm_format: 9,
            components: 3,
        },
        GxpAttr {
            reg_index: 4,
            offset: 12,
            gxm_format: 9,
            components: 4,
        },
    ]);
    let measured = measure_both("three-component position", &gxp, next());
    assert_eq!(measured.stats.expect("stats").in_front, 3);

    // Two attributes packed two lanes apart: the
    // first one's fill must not overwrite the
    // second one's lanes.
    let mut gxp = gxp_at(&ORDINARY);
    let mut bytes = Vec::new();
    for vertex in [[0.5f32, 0.5, 0.0, 1.0], [-0.5, -0.5, 0.0, 2.0]] {
        for value in vertex {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
    }
    gxp.vertices = bytes.into();
    gxp.vertex_stride = 16;
    gxp.attributes = Arc::from([
        GxpAttr {
            reg_index: 0,
            offset: 0,
            gxm_format: 9,
            components: 2,
        },
        GxpAttr {
            reg_index: 2,
            offset: 8,
            gxm_format: 9,
            components: 2,
        },
    ]);
    measure_both("packed attribute lanes", &gxp, next());

    // Narrow and unknown formats, and a stream cut
    // mid-vertex.
    for (name, format, row) in [
        ("unorm8 position", 4u8, vec![128, 64, 0, 255]),
        ("snorm8 position", 5, vec![64, 192, 0, 127]),
        (
            "unknown format position",
            11,
            vec![0, 0, 128, 63, 0, 0, 0, 0],
        ),
    ] {
        let mut gxp = gxp_at(&ORDINARY);
        let mut bytes = Vec::new();
        for _ in 0..3 {
            bytes.extend_from_slice(&row);
            bytes.extend_from_slice(&[0u8; 16]);
        }
        gxp.vertex_stride = (row.len() + 16) as u32;
        gxp.vertices = bytes.into();
        gxp.attributes = Arc::from([
            GxpAttr {
                reg_index: 0,
                offset: 0,
                gxm_format: format,
                components: 4,
            },
            GxpAttr {
                reg_index: 4,
                offset: row.len() as u16,
                gxm_format: 9,
                components: 4,
            },
        ]);
        measure_both(name, &gxp, next());
    }
    let mut gxp = gxp_at(&ORDINARY);
    gxp.vertices = gxp.vertices[..40].into();
    measure_both("stream cut mid-vertex", &gxp, next());
    let mut gxp = gxp_at(&ORDINARY);
    gxp.vertices = Arc::from([]);
    let empty = measure_both("no vertices", &gxp, next());
    assert!(matches!(empty.finding, Finding::NotMeasured { .. }));
    let mut gxp = gxp_at(&ORDINARY);
    gxp.vertex_stride = 0;
    measure_both("zero stride", &gxp, next());
}

#[test]
fn program_shapes_match_the_proven_measurement() {
    let mut key = 0xC333_0000u64;
    let mut next = || {
        key += 1;
        key
    };
    // A blob that does not recompile, and a fragment
    // blob standing as the vertex program.
    let mut gxp = gxp_at(&ORDINARY);
    gxp.vprog = vec![0u8; 64].into();
    let bad = measure_both("bad blob", &gxp, next());
    assert!(matches!(bad.finding, Finding::NotMeasured { .. }));
    let mut gxp = gxp_at(&ORDINARY);
    gxp.vprog = colour_fragment().into();
    measure_both("fragment as vertex", &gxp, next());

    // The SA bank reaching the program.
    let (vertex, _) = uniform_pair();
    let mut gxp = gxp_at(&ORDINARY);
    gxp.vprog = vertex.into();
    let mut sa = vec![0u8; 128];
    for (lane, value) in [1.0f32, 0.5, 0.25, 1.0].iter().enumerate() {
        sa[(16 + lane) * 4..(17 + lane) * 4].copy_from_slice(&value.to_le_bytes());
    }
    gxp.vert_sa = sa.into();
    measure_both("uniform pair", &gxp, next());

    // Guest-memory windows: bound whole, bound short
    // so later words miss, and not bound at all.
    let mut gxp = gxp_at(&ORDINARY);
    gxp.vprog = mem_vertex_program().into();
    gxp.mem_windows = vec![(0x1000, vec![0u8; 64].into())];
    let bound = measure_both("memory window bound", &gxp, next());
    assert_eq!(bound.stats.expect("stats").mem_misses, 0);
    let mut short = gxp.clone();
    short.mem_windows = vec![(0x1000, vec![0u8; 8].into())];
    let short = measure_both("memory window short", &short, next());
    assert!(short.stats.expect("stats").mem_misses > 0);
    assert_eq!(short.finding, Finding::MemMisses);
    let mut unbound = gxp.clone();
    unbound.mem_windows = Vec::new();
    let unbound = measure_both("memory window unbound", &unbound, next());
    assert!(matches!(unbound.finding, Finding::NotMeasured { .. }));

    // A vertex texture fetch, bound and unbound, on
    // each texel seam.
    for (name, seam, texels) in [
        (
            "rgba8 vertex texture",
            TexelSeam::Rgba8,
            vec![255, 0, 0, 255, 0, 255, 0, 255],
        ),
        (
            "rgba16 vertex texture",
            TexelSeam::Rgba16Float,
            [0x3c00u16, 0, 0, 0x3c00, 0, 0x3c00, 0, 0x3c00]
                .iter()
                .flat_map(|half| half.to_le_bytes())
                .collect(),
        ),
        (
            "rg32 vertex texture",
            TexelSeam::Rg32Float,
            [1.0f32, 0.0, 0.0, 1.0]
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect(),
        ),
    ] {
        let mut gxp = gxp_at(&ORDINARY);
        gxp.vprog = sampler_vertex_program().into();
        gxp.vertex_textures = Arc::from([GxpTex {
            unit: 0,
            lod_bias: 0.0,
            tex: GxmTexture {
                key: 1,
                data_addr: 0x2000,
                width: 2,
                height: 1,
                faces: 1,
                rgba: Texels::ready(texels),
                texel: seam,
                base_format: 0,
                swizzle: 0,
                guest_bytes_unwritten: false,
                row_bytes: 8,
                min_filter_linear: false,
                mag_filter_linear: false,
                addr_mode_u: 2,
                addr_mode_v: 2,
                lod_min: 0,
                gamma: false,
                levels: 1,
                mip_filter: 0,
                compressed: None,
                raw: None,
                planar_yuv: None,
                guest_mips: None,
            },
        }]);
        measure_both(name, &gxp, next());
    }
    let mut gxp = gxp_at(&ORDINARY);
    gxp.vprog = sampler_vertex_program().into();
    measure_both("vertex texture unbound", &gxp, next());
}

#[test]
fn secondary_and_literals_match_the_proven_measurement() {
    use vitars_shader::gxpwrite::{self, ContainerSpec, ParamSpec, ProgramSpec, VertexOutputs};
    use vitars_shader::ir::{Bank, Op};
    use vitars_shader::usse::asm::{self, Dest, Src};
    // The secondary copies a scale into the register
    // the primary multiplies the position by; a
    // literal names the same register and must lose
    // to the secondary's write, as in the module.
    // Assembled over the ordinary banks: the
    // secondary decode forces every operand to SA,
    // so this spells sa16 = sa0.
    let secondary = vec![
        asm::mov(
            false,
            Dest::new(Bank::Temp, 16),
            [true; 4],
            Src::reg(Bank::PrimaryAttr, 0),
        )
        .expect("secondary mov"),
    ];
    let primary = vec![
        asm::alu(
            Op::Mul,
            false,
            Dest::new(Bank::Output, 0),
            [true; 4],
            Src::reg(Bank::PrimaryAttr, 0),
            Src::reg(Bank::SecondaryAttr, 16),
        )
        .expect("mul"),
        asm::mov(
            false,
            Dest::new(Bank::Output, 4),
            [true; 4],
            Src::reg(Bank::PrimaryAttr, 4),
        )
        .expect("mov colour"),
    ];
    let program = gxpwrite::write(
        &ProgramSpec::vertex(primary)
            .with_parameters(vec![
                ParamSpec::attribute("IN.position", 0, 4),
                ParamSpec::attribute("IN.color", 4, 4),
            ])
            .with_default_uniform_regs(16)
            .with_containers(vec![
                ContainerSpec {
                    index: 14,
                    base_sa: 0,
                    size_regs: 16,
                },
                ContainerSpec {
                    index: 16,
                    base_sa: 16,
                    size_regs: 4,
                },
            ])
            .with_registers(8, 20, 8)
            .with_outputs(VertexOutputs {
                color0: false,
                texcoords: vec![(0, 4)],
            })
            .with_secondary_code(secondary)
            .with_literals(vec![(16, 1.0f32.to_bits())]),
    );
    let mut gxp = gxp_at(&ORDINARY);
    gxp.vprog = program.into();
    let mut sa = vec![0u8; 128];
    for lane in 0..4 {
        sa[lane * 4..(lane + 1) * 4].copy_from_slice(&(-1.0f32).to_le_bytes());
    }
    gxp.vert_sa = sa.into();
    let measured = measure_both("secondary scale", &gxp, 0xC444_0001);
    let stats = measured.stats.expect("stats");
    assert_eq!(stats.behind, 3, "the secondary's -1 reaches the position");
    assert_eq!(stats.in_front, 0);
}

fn proven_verdict(mode: NegW) -> ClipVerdict {
    ClipVerdict {
        mode,
        by_key: HashMap::new(),
        retry: HashMap::new(),
        by_target: HashMap::new(),
        pair_keys: HashMap::new(),
    }
}

fn feed_draws(scene: &RenderScene) -> Vec<FeedDraw<'_>> {
    scene
        .draws
        .iter()
        .map(|draw| FeedDraw {
            gxp: draw.gxp.as_ref(),
            dual_source: false,
        })
        .collect()
}

fn scene_at(positions: &[[f32; 4]]) -> RenderScene {
    let mut draw = draw([1.0, 0.0, 0.0, 1.0]);
    draw.gxp = Some(gxp_at(positions));
    scene(vec![draw])
}

fn decide_both(
    name: &str,
    mine: &mut ClipFeed,
    proven: &mut ClipVerdict,
    scene: &RenderScene,
) -> Decision {
    let target = scene
        .target
        .as_ref()
        .map(|target| (target.data_addr, target.width, target.height));
    let decision = mine.decide(target, &feed_draws(scene));
    let (corrected, fit) = proven.decide(scene);
    assert_eq!(decision.corrected, corrected, "{name} corrected");
    assert_eq!(
        (bits(decision.depth_fit.a), bits(decision.depth_fit.c)),
        (bits(fit.0), bits(fit.1)),
        "{name} depth fit"
    );
    decision
}

#[test]
fn verdict_matches_the_proven_decision_pass_by_pass() {
    for (mode, proven_mode) in [
        (ClipWMode::Off, NegW::Off),
        (ClipWMode::Auto, NegW::Auto),
        (ClipWMode::Negate, NegW::Negate),
        (ClipWMode::Force, NegW::Force),
    ] {
        let mut mine = ClipFeed::new(mode, false);
        let mut proven = proven_verdict(proven_mode);
        for (name, positions) in [
            ("ordinary", &ORDINARY[..]),
            ("negative", &NEGATIVE[..]),
            ("constant quad", &[[0.0, 0.0, 0.0, 1.0]][..]),
            ("constant negative quad", &[[0.0, 0.0, 0.0, -1.0]][..]),
            ("outside", &[[10.0, 0.0, 0.0, 1.0]][..]),
        ] {
            // A fresh target extent a shape, so a
            // settled verdict cannot answer for the
            // next shape.
            let mut scene = scene_at(positions);
            scene.target.as_mut().expect("target").width +=
                positions.len() as u32 + name.len() as u32;
            decide_both(&format!("{mode:?} {name}"), &mut mine, &mut proven, &scene);
        }
    }

    // The golf shape in one pass: perspective draws
    // wholly behind beside a screen-space quad in
    // front. The quad cannot refute the projection.
    let mut world = draw([1.0, 0.0, 0.0, 1.0]);
    world.gxp = Some(gxp_at(&NEGATIVE));
    let mut quad = draw([0.0, 1.0, 0.0, 1.0]);
    quad.gxp = Some(gxp_at(&[
        [-1.0, -1.0, 0.0, 1.0],
        [1.0, -1.0, 0.0, 1.0],
        [1.0, 1.0, 0.0, 1.0],
        [-1.0, 1.0, 0.0, 1.0],
    ]));
    // A different pair, so its measurement stands
    // apart from the world's.
    quad.gxp.as_mut().expect("gxp").blend_state[0] = 14;
    let golf = scene(vec![world, quad]);
    let mut mine = ClipFeed::default();
    let mut proven = proven_verdict(NegW::Auto);
    let decision = decide_both("golf pass", &mut mine, &mut proven, &golf);
    assert!(decision.corrected);
    assert!(decision.split.is_some(), "the split is named");

    // A viewport-disabled draw carries no vote, a
    // draw without a pair carries none, and an
    // unmeasurable pair leaves the pass to its
    // other draws.
    let mut disabled = draw([1.0, 0.0, 0.0, 1.0]);
    let mut gxp = gxp_at(&NEGATIVE);
    gxp.viewport_enable = SCE_GXM_VIEWPORT_DISABLED;
    disabled.gxp = Some(gxp);
    let mut bare = draw([1.0, 0.0, 0.0, 1.0]);
    bare.gxp = None;
    let mut broken = draw([1.0, 0.0, 0.0, 1.0]);
    let mut gxp = gxp_at(&ORDINARY);
    gxp.vprog = vec![0u8; 64].into();
    broken.gxp = Some(gxp);
    let mixed = scene(vec![disabled, bare, broken]);
    let mut mine = ClipFeed::default();
    let mut proven = proven_verdict(NegW::Auto);
    let decision = decide_both("no voting draw", &mut mine, &mut proven, &mixed);
    assert!(!decision.corrected);
    assert_eq!(decision.measured, 1, "only the broken pair was interpreted");
}

#[test]
fn settled_and_retry_state_matches_the_proven_verdict() {
    // Settled by target address and extent: the
    // same target answers from the verdict, another
    // extent of the same address measures again.
    let negative = scene_at(&NEGATIVE);
    let ordinary = scene_at(&ORDINARY);
    let mut mine = ClipFeed::default();
    let mut proven = proven_verdict(NegW::Auto);
    let first = decide_both("settles", &mut mine, &mut proven, &negative);
    assert!(first.corrected && first.measured == 1);
    let settled = decide_both("settled answers", &mut mine, &mut proven, &ordinary);
    assert!(settled.corrected, "the settled verdict stands");
    assert_eq!(settled.measured, 0);
    let mut other_extent = scene_at(&ORDINARY);
    other_extent.target.as_mut().expect("target").height = 544;
    // Another pair, so the cached measurement of
    // the negative mesh cannot answer for it.
    other_extent.draws[0].gxp.as_mut().expect("gxp").blend_state[0] = 14;
    let remeasured = decide_both(
        "another extent measures",
        &mut mine,
        &mut proven,
        &other_extent,
    );
    assert!(!remeasured.corrected);
    assert_eq!(
        mine.depth_fit_for(0x1000),
        remeasured.depth_fit,
        "the fit by address follows the last settled pass"
    );
    assert_eq!(mine.depth_fit_for(0x9999), DepthFit::RECIP_W);

    // A pair measuring nothing is retried on
    // appearances 1, 2, 4, 8 and skipped between,
    // and the pass never settles on no evidence.
    let outside = scene_at(&[[10.0, 0.0, 0.0, 1.0], [10.0, 0.0, 1.0, 2.0]]);
    let mut mine = ClipFeed::default();
    let mut proven = proven_verdict(NegW::Auto);
    for appearance in 1..=8usize {
        let decision = decide_both(
            &format!("retry appearance {appearance}"),
            &mut mine,
            &mut proven,
            &outside,
        );
        assert_eq!(
            decision.measured,
            usize::from(appearance.is_power_of_two()),
            "appearance {appearance}"
        );
        assert!(!decision.corrected);
    }
    assert!(mine.by_target.is_empty() && proven.by_target.is_empty());

    // The knob's other arm measures every
    // appearance. The proven side reads its knob
    // once a process, so this arm is spelled here.
    let mut every = ClipFeed::new(ClipWMode::Auto, true);
    for appearance in 1..=4 {
        let decision = every.decide(Some((0x1000, 8, 4)), &feed_draws(&outside));
        assert_eq!(decision.measured, 1, "appearance {appearance}");
    }
}

#[test]
fn pair_key_matches_the_published_key() {
    let base = gxp_at(&ORDINARY);
    let mut variants: Vec<(&str, GxpRecompile, bool)> = vec![
        ("base", base.clone(), false),
        ("dual source", base.clone(), true),
    ];
    let mut blend = base.clone();
    blend.blend_state = [15, 1, 1, 4, 5, 4, 5];
    variants.push(("blend", blend, false));
    let mut depth = base.clone();
    depth.depth_write = false;
    depth.depth_func = 7 << 22;
    depth.depth_bias = (3, -2);
    depth.fragment_program_enabled = false;
    variants.push(("depth state", depth, false));
    let mut patched = base.clone();
    patched.fprog_patched_vprog = colour_fragment().into();
    variants.push(("patched against", patched, false));
    let mut mine = ClipFeed::default();
    let mut proven = proven_verdict(NegW::Auto);
    for (name, gxp, dual) in &variants {
        assert_eq!(
            mine.pair_key(gxp, *dual),
            pair_key_value(gxp, *dual),
            "{name} published key"
        );
        assert_eq!(
            mine.pair_key(gxp, *dual),
            proven.pair_key(gxp, *dual),
            "{name} memoised key"
        );
    }
    // The identity memo answers the same pair
    // without rehashing, and a changed state under
    // the same blobs is another identity.
    let first = mine.pair_key(&base, false);
    assert_eq!(mine.pair_key(&base.clone(), false), first);
}

#[test]
fn sign_words_match_the_proven_table() {
    for (mode, proven_mode) in [
        (ClipWMode::Off, NegW::Off),
        (ClipWMode::Auto, NegW::Auto),
        (ClipWMode::Negate, NegW::Negate),
        (ClipWMode::Force, NegW::Force),
    ] {
        for corrected in [false, true] {
            assert_eq!(
                mode.sign_word(corrected),
                clip_sign(corrected, proven_mode),
                "{mode:?} corrected={corrected}"
            );
        }
    }
}

fn planned_scene(
    draws: Vec<crate::vulkan::scene_plan::PlannedDraw>,
) -> crate::vulkan::scene_plan_scene::PlannedScene {
    use crate::vulkan::scene_plan::ColourStart;
    use crate::vulkan::scene_plan_scene::{PlannedScene, SceneAssembly};
    use crate::vulkan::scene_plan_spares::PlanSpares;
    use crate::vulkan::translate::ColourKind;
    let mut spares = PlanSpares::default();
    let mut planned = PlannedScene::assemble(
        SceneAssembly {
            depth_only: false,
            depth_unused: false,
            guest_width: 8,
            guest_height: 4,
            scale: 1,
            colour: ColourKind::Unorm8,
            guest_format: 0,
            depth_format: ash::vk::Format::D24_UNORM_S8_UINT,
            samples: 1,
            stored_width: 8,
            stored_height: 4,
            raw_msaa: false,
            expand: None,
            dest_input: false,
            start: ColourStart::Clear([0.0; 4]),
            adopt_colour: false,
            adopt_depth: false,
            readback: false,
            retain_colour: false,
            depth_load: None,
            depth_store: None,
            depth_sample_store: None,
            stencil_addr: 0,
            depth_store_sampleable: false,
            colour_addr: 0x1000,
            colour_bytes: 8 * 4 * 4,
            has_draws: true,
            depth_clear: 1.0,
            stencil_clear: 0,
            arena_reserve: 0,
            draw_count: draws.len(),
        },
        &mut spares,
    );
    planned.arena = vec![0xaa; 336];
    planned.draws = draws;
    planned
}

fn proven_planned_draw(
    pair_key: u64,
    viewport_enabled: bool,
    offset: u64,
) -> crate::vulkan::scene_plan::PlannedDraw {
    use crate::vulkan::draw::StencilRefs;
    crate::vulkan::scene_plan::PlannedDraw {
        pipeline: 0,
        vertex_buffer: None,
        vertex_offset: 0,
        packed_stride: 0,
        index_buffer: None,
        index_offset: 0,
        index_count: 0,
        index_type: ash::vk::IndexType::UINT16,
        uniforms: Vec::new(),
        textures: Vec::new(),
        viewport: ash::vk::Viewport::default(),
        scissor: ash::vk::Rect2D::default(),
        stencil_refs: StencilRefs { front: 0, back: 0 },
        depth_block_offset: offset,
        pair_key,
        viewport_enabled,
        needs_dest: false,
        self_refills: Vec::new(),
    }
}

#[test]
fn patch_plan_matches_the_proven_arena_words() {
    let shapes: Vec<(&str, ClipWMode, NegW, RenderScene, Vec<(u64, bool, u64)>)> = vec![
        (
            "force over pair arms",
            ClipWMode::Force,
            NegW::Force,
            scene_at(&ORDINARY),
            vec![(1, true, 0), (2, false, 112), (7, true, 224)],
        ),
        (
            "off corrects nothing",
            ClipWMode::Off,
            NegW::Off,
            scene_at(&NEGATIVE),
            vec![(1, true, 0)],
        ),
        (
            "measured negative",
            ClipWMode::Auto,
            NegW::Auto,
            scene_at(&NEGATIVE),
            vec![(1, true, 0), (1, true, 0), (2, false, 112)],
        ),
        (
            "measured negate",
            ClipWMode::Negate,
            NegW::Negate,
            scene_at(&NEGATIVE),
            vec![(1, true, 224)],
        ),
        (
            "measured ordinary",
            ClipWMode::Auto,
            NegW::Auto,
            scene_at(&ORDINARY),
            vec![(1, true, 112)],
        ),
    ];
    for (name, mode, proven_mode, scene, planned) in &shapes {
        let mut mine = ClipFeed::new(*mode, false);
        let mut proven = proven_verdict(*proven_mode);
        // Pair 7 measured in front with no
        // projection: it does not take the pass.
        mine.by_key.insert(
            7,
            Some(Stats {
                in_front: 3,
                ..Stats::default()
            }),
        );
        proven.by_key.insert(
            7,
            Some(ClipStats {
                in_front: 3,
                ..ClipStats::default()
            }),
        );
        let target = scene
            .target
            .as_ref()
            .map(|target| (target.data_addr, target.width, target.height));
        let mine_planned: Vec<PlannedDraw> = planned
            .iter()
            .map(|&(pair_key, viewport_enabled, block_offset)| PlannedDraw {
                pair_key,
                viewport_enabled,
                block_offset,
            })
            .collect();
        let mut arena = vec![0xaa; 336];
        let decision = mine
            .patch_plan(target, &feed_draws(scene), &mine_planned, &mut arena)
            .expect("planned");
        let mut proven_planned = planned_scene(
            planned
                .iter()
                .map(|&(key, viewport, offset)| proven_planned_draw(key, viewport, offset))
                .collect(),
        );
        proven.patch_planned(scene, &mut proven_planned);
        assert_eq!(arena, proven_planned.arena, "{name} arena");
        let _ = decision;
    }

    // An empty plan measures and settles nothing.
    let mut mine = ClipFeed::default();
    let mut arena = vec![0xaa; 112];
    let scene = scene_at(&NEGATIVE);
    assert!(
        mine.patch_plan(Some((0x1000, 8, 4)), &feed_draws(&scene), &[], &mut arena)
            .is_none()
    );
    assert!(arena.iter().all(|byte| *byte == 0xaa));
    assert!(mine.by_target.is_empty() && mine.by_key.is_empty());

    // The same verdict through the clip factors:
    // sign patched, fit beside it, other factors
    // standing.
    let clip = ClipTransform {
        y_sense: 1.0,
        window: None,
        depth_scale: 0.5,
        depth_offset: 0.5,
        depth_assumed: false,
        w_sign: 1.0,
    };
    let mut feed = ClipFeed::default();
    let scene = scene_at(&NEGATIVE);
    let decision = feed.decide(Some((0x1000, 8, 4)), &feed_draws(&scene));
    let (patched, fit) = feed.feed(&decision, 1, true, clip);
    assert_eq!(patched.w_sign, 2.0);
    assert_eq!(fit, DepthFit { a: 0.5, c: -1.0 });
    assert!(patched.same(ClipTransform {
        w_sign: 2.0,
        ..clip
    }));
    let (unpatched, _) = feed.feed(&decision, 1, false, clip);
    assert_eq!(unpatched.w_sign, 1.0, "viewport-disabled draw stands");
}

/// One negative-`w` triangle through the guest clip
/// fixup on lavapipe, with the sign word under test
/// in the clip block. `None` where no Vulkan device
/// opens, unless the gate requires one.
fn clip_pixels(sign: f32, proven_words: bool) -> Option<Vec<u8>> {
    use crate::gxm::{ZFix, inject_clip_fixup};
    use crate::renderer::shader::{DepthClamp, DestInput, ShaderDevice, Spelling, translate_guest};
    use crate::vulkan::shader::wgsl_to_spirv_entry;
    use ash::vk;
    const SIZE: u32 = 16;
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
                .position(|family| family.queue_flags.contains(vk::QueueFlags::GRAPHICS))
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
    let allocate = |requirements: vk::MemoryRequirements, wanted: vk::MemoryPropertyFlags| {
        let index = (0..memory.memory_type_count)
            .find(|index| {
                requirements.memory_type_bits & (1 << index) != 0
                    && memory.memory_types[*index as usize]
                        .property_flags
                        .contains(wanted)
            })
            .expect("memory type");
        unsafe {
            device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(requirements.size)
                    .memory_type_index(index),
                None,
            )
        }
        .expect("allocate")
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
    let image_memory = allocate(
        unsafe { device.get_image_memory_requirements(image) },
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    );
    unsafe { device.bind_image_memory(image, image_memory, 0) }.expect("bind image");
    let range = vk::ImageSubresourceRange {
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
                .subresource_range(range),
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
                .width(SIZE)
                .height(SIZE)
                .layers(1),
            None,
        )
    }
    .expect("framebuffer");

    let guest = "struct GxpDepth { range: vec4<f32>, fit: vec4<f32>, \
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
    let words = if proven_words {
        let patched =
            inject_clip_fixup(guest, ZFix::Viewport, true, false, None, true, Some(false))
                .expect("proven clip fixup");
        let hoisted = vitars_shader::wgsl::hoist_diagnostics(&patched);
        wgsl_to_spirv_entry(&hoisted, None).expect("proven words")
    } else {
        translate_guest(
            guest,
            Spelling {
                depth_clamp: DepthClamp::Rasteriser,
                fragment_elided: false,
                dest: DestInput::None,
            },
            ShaderDevice {
                shader_float16: true,
                depth_clamp: true,
                spirv_1_3: true,
            },
        )
        .expect("refounded words")
    };
    let module = unsafe {
        device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
    }
    .expect("module");
    let empty_layout = unsafe {
        device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default(), None)
    }
    .expect("empty layout");
    let clip_layout = unsafe {
        device.create_descriptor_set_layout(
            &vk::DescriptorSetLayoutCreateInfo::default().bindings(&[
                vk::DescriptorSetLayoutBinding::default()
                    .binding(0)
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
    .expect("pool");
    let set = unsafe {
        device.allocate_descriptor_sets(
            &vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(pool)
                .set_layouts(&[clip_layout]),
        )
    }
    .expect("set")[0];
    // The clip block as planning spells it, with the
    // sign word under test patched in.
    let mut block = [0.0f32; 28];
    block[SIGN_WORD] = sign;
    block[FIT_WORDS] = 0.5;
    block[FIT_WORDS + 1] = -1.0;
    block[6] = 0.5;
    block[7] = 0.5;
    block[8] = 1.0;
    let block_bytes: Vec<u8> = block.iter().flat_map(|value| value.to_le_bytes()).collect();
    let (uniform, uniform_memory) = host_buffer(
        block_bytes.len() as u64,
        vk::BufferUsageFlags::UNIFORM_BUFFER,
    );
    write(uniform_memory, &block_bytes);
    unsafe {
        device.update_descriptor_sets(
            &[vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .buffer_info(&[vk::DescriptorBufferInfo::default()
                    .buffer(uniform)
                    .offset(0)
                    .range(block_bytes.len() as u64)])],
            &[],
        )
    };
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
    let pipeline = unsafe {
        device.create_graphics_pipelines(
            vk::PipelineCache::null(),
            &[vk::GraphicsPipelineCreateInfo::default()
                .stages(&[
                    vk::PipelineShaderStageCreateInfo::default()
                        .stage(vk::ShaderStageFlags::VERTEX)
                        .module(module)
                        .name(c"vs_main"),
                    vk::PipelineShaderStageCreateInfo::default()
                        .stage(vk::ShaderStageFlags::FRAGMENT)
                        .module(module)
                        .name(c"fs_main"),
                ])
                .vertex_input_state(
                    &vk::PipelineVertexInputStateCreateInfo::default()
                        .vertex_binding_descriptions(&[vk::VertexInputBindingDescription::default(
                        )
                        .binding(0)
                        .stride(16)
                        .input_rate(vk::VertexInputRate::VERTEX)])
                        .vertex_attribute_descriptions(&[
                            vk::VertexInputAttributeDescription::default()
                                .location(0)
                                .binding(0)
                                .format(vk::Format::R32G32B32A32_SFLOAT)
                                .offset(0),
                        ]),
                )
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

    let positions: [[f32; 4]; 3] = [
        [-0.5, -0.5, 0.0, -1.0],
        [0.5, -0.5, 0.0, -1.0],
        [-0.5, 0.5, 0.0, -1.0],
    ];
    let vertex_bytes: Vec<u8> = positions
        .iter()
        .flat_map(|position| position.iter().flat_map(|value| value.to_le_bytes()))
        .collect();
    let (vertices, vertices_memory) = host_buffer(
        vertex_bytes.len() as u64,
        vk::BufferUsageFlags::VERTEX_BUFFER,
    );
    write(vertices_memory, &vertex_bytes);
    let (readback, readback_memory) = host_buffer(
        u64::from(SIZE * SIZE * 4),
        vk::BufferUsageFlags::TRANSFER_DST,
    );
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
                .subresource_range(range)],
        );
        device.cmd_begin_render_pass(
            command,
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
                width: SIZE as f32,
                height: SIZE as f32,
                min_depth: 0.0,
                max_depth: 1.0,
            }],
        );
        device.cmd_set_scissor(
            command,
            0,
            &[vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D {
                    width: SIZE,
                    height: SIZE,
                },
            }],
        );
        device.cmd_bind_pipeline(command, vk::PipelineBindPoint::GRAPHICS, pipeline);
        device.cmd_bind_descriptor_sets(
            command,
            vk::PipelineBindPoint::GRAPHICS,
            layout,
            3,
            &[set],
            &[],
        );
        device.cmd_bind_vertex_buffers(command, 0, &[vertices], &[0]);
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
                .subresource_range(range)],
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
                    width: SIZE,
                    height: SIZE,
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
            u64::from(SIZE * SIZE * 4),
            vk::MemoryMapFlags::empty(),
        )
    }
    .expect("map readback") as *const u8;
    let pixels = unsafe { std::slice::from_raw_parts(mapped, (SIZE * SIZE * 4) as usize) }.to_vec();
    unsafe {
        device.unmap_memory(readback_memory);
        device.destroy_command_pool(command_pool, None);
        device.destroy_buffer(readback, None);
        device.free_memory(readback_memory, None);
        device.destroy_buffer(vertices, None);
        device.free_memory(vertices_memory, None);
        device.destroy_buffer(uniform, None);
        device.free_memory(uniform_memory, None);
        device.destroy_pipeline(pipeline, None);
        device.destroy_pipeline_layout(layout, None);
        device.destroy_descriptor_pool(pool, None);
        device.destroy_descriptor_set_layout(clip_layout, None);
        device.destroy_descriptor_set_layout(empty_layout, None);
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

#[test]
fn measured_sign_pixels_match_the_proven_picture_on_lavapipe() {
    // The sign each mode's measured verdict feeds,
    // taken from a real negative pass both sides.
    let scene = scene_at(&NEGATIVE);
    let mut pictures = Vec::new();
    for (mode, proven_mode) in [
        (ClipWMode::Off, NegW::Off),
        (ClipWMode::Auto, NegW::Auto),
        (ClipWMode::Negate, NegW::Negate),
    ] {
        let mut mine = ClipFeed::new(mode, false);
        let decision = mine.decide(Some((0x1000, 8, 4)), &feed_draws(&scene));
        let sign = mode.sign_word(mine.draw_takes(&decision, 1, true));
        let mut proven = proven_verdict(proven_mode);
        let (corrected, _) = proven.decide(&scene);
        let proven_sign = clip_sign(corrected, proven_mode);
        assert_eq!(sign, proven_sign, "{mode:?} sign");
        let Some(mine_pixels) = clip_pixels(sign, false) else {
            eprintln!("no Vulkan device: clip-w pixels skipped");
            return;
        };
        let proven_pixels = clip_pixels(proven_sign, true).expect("proven device");
        assert_eq!(mine_pixels, proven_pixels, "{mode:?} picture differs");
        pictures.push((mode, mine_pixels));
    }
    let painted = |pixels: &[u8]| {
        pixels
            .chunks_exact(4)
            .filter(|pixel| pixel[0] > 200)
            .count()
    };
    // Uncorrected, the negative triangle clips away
    // whole: the clear stands. Corrected either way
    // it paints, and the two corrections paint
    // different pictures, as they must.
    assert_eq!(painted(&pictures[0].1), 0, "off paints nothing");
    assert!(painted(&pictures[1].1) > 8, "flip w paints");
    assert!(painted(&pictures[2].1) > 8, "negate paints");
    assert_ne!(pictures[1].1, pictures[2].1, "the corrections differ");
}

/// Speed shape, run explicitly. Synthetic: measuring
/// one pair over its mesh on this host only, plan
/// memo warm. It prices the interpretation, not a
/// frame, and no gain is claimed from it.
#[test]
#[ignore = "bench: run with --ignored"]
fn bench_measure_synthetic() {
    let positions: Vec<[f32; 4]> = (0..768)
        .map(|at| {
            let w = 1.0 + (at % 7) as f32;
            [0.1 * w, -0.2 * w, 0.5 * w - 1.0, w]
        })
        .collect();
    let gxp = gxp_at(&positions);
    let mut feed = ClipFeed::default();
    let rounds = 2_000;
    let start = std::time::Instant::now();
    for _ in 0..rounds {
        let (measurement, _) = feed.measure(&gxp, 1, Ask::default());
        std::hint::black_box(measurement.stats.expect("stats").sampled);
    }
    eprintln!("clip measure (synthetic): x{rounds} {:?}", start.elapsed());
}

#[test]
fn memos_caps_and_dump_stand_as_spelled() {
    // The plan memo keys by blob content: the same
    // program measured twice decodes once, another
    // program decodes again.
    let mut feed = ClipFeed::default();
    let gxp = gxp_at(&ORDINARY);
    feed.measure(&gxp, 1, Ask::default());
    feed.measure(&gxp, 2, Ask::default());
    assert_eq!(feed.plans.len(), 1);
    let mut other = gxp.clone();
    other.vprog = mem_vertex_program().into();
    other.mem_windows = vec![(0x1000, vec![0u8; 64].into())];
    feed.measure(&other, 3, Ask::default());
    assert_eq!(feed.plans.len(), 2);

    // The dump stands only where asked, with the
    // register state the diagnostic reads.
    let (_, dump) = feed.measure(&gxp, 4, Ask { dump: true });
    let dump = dump.expect("dump");
    assert_eq!(dump.sa_after_secondary.len(), 80);
    assert_eq!(dump.first_internal.len(), 12);
    assert_eq!(dump.first_temps.len(), 8);
    let (_, none) = feed.measure(&gxp, 5, Ask::default());
    assert!(none.is_none());

    // An outside pair measured again under one key
    // takes the louder arm the second time, as
    // spelled, with the same stats either way.
    let outside = gxp_at(
        &(0..32)
            .map(|at| [10.0, 0.0, 0.0, 1.0 + (at % 3) as f32])
            .collect::<Vec<_>>(),
    );
    let mut feed = ClipFeed::default();
    let (first, _) = feed.measure(&outside, 9, Ask::default());
    assert_eq!(first.finding, Finding::OutsideFrustum);
    let (second, _) = feed.measure(&outside, 9, Ask::default());
    assert_eq!(second.finding, Finding::Degenerate);
    assert_stats("outside again", &second.stats, &measure_clip(&outside, 9));

    // A settled-verdict memo at its cap clears
    // whole on the next settle, and the new verdict
    // stands.
    let mut feed = ClipFeed::default();
    for at in 0..TARGET_CAP as u32 {
        feed.by_target
            .insert((at, 8, 4), (false, DepthFit::RECIP_W));
    }
    let scene = scene_at(&NEGATIVE);
    let decision = feed.decide(Some((0x7777, 8, 4)), &feed_draws(&scene));
    assert!(decision.corrected);
    assert_eq!(feed.by_target.len(), 1);
    assert_eq!(
        feed.by_target.get(&(0x7777, 8, 4)),
        Some(&(true, decision.depth_fit))
    );
}
