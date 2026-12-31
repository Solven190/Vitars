//! clip judgement shapes standing on their own
//! spelled expectations.

use vitars_platform::gpu::{GxpRecompile, RenderScene};

use super::*;
use crate::renderer::clip_oracle::{ClipStats, measure_clip};
use crate::renderer::fixtures::{draw, mem_vertex_program, scene};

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

const ORDINARY: [[f32; 4]; 3] = [
    [-0.5, -0.5, -0.5, 1.0],
    [0.5, 0.5, 0.0, 2.0],
    [0.0, 0.0, 1.0, 4.0],
];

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

fn scene_at(positions: &[[f32; 4]]) -> RenderScene {
    let mut draw = draw([1.0, 0.0, 0.0, 1.0]);
    draw.gxp = Some(gxp_at(positions));
    scene(vec![draw])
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

const NEGATIVE: [[f32; 4]; 3] = [
    [0.5, 0.5, -1.5, -1.0],
    [-1.0, -1.0, -2.0, -2.0],
    [0.0, 0.0, -3.0, -4.0],
];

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

fn bits(value: f32) -> u32 {
    value.to_bits()
}
