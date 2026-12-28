//! Depth readback and writeback planning for guest
//! chains, written from zero for the refounded renderer
//! (`docs/vulkan-restructure.md`, restart 2026-12-27):
//! which passes owe guest memory their stored depth and
//! stencil planes, judged whole before any pass records
//! so each copy queues in the submission that painted
//! the plane and harvests at that chain's finish -
//! synchronously for an intermediate pass, at the
//! deferred finish for a held final pass, with no fresh
//! submission or fence serialised at the finish and no
//! deferral refused for owing one.
//!
//! The shape, stated exactly. A pass owes its planes
//! where the `msaa` judgement plans a writeback whole:
//! a FORCE_STOREd, linear, known-format depth surface
//! at a stride covering the stored extent, within the
//! caller's texel cap, rasterised at the guest count
//! (its planes hold that sample grid) or at one sample;
//! a forced count of its own is held back by name and
//! counted, never written at the wrong grid. A plan a
//! later pass overwrites - colour or a depth store,
//! either plane against either, judged by the
//! `retained` superseded rule - owes guest memory
//! nothing and queues no copy. A depth-only pass owes
//! its planes the same way, its plan riding the
//! presented colour entry at the chain finish. What
//! the device
//! cannot spell exact at harvest - a stencil plane its
//! depth format does not carry, a multisample expansion
//! it cannot sample or attach - is held back whole and
//! counted at the finish, never half-written.

use vitars_platform::gpu::RenderScene;

use super::msaa::{
    DepthWriteback, Setting, Writeback, WritebackFacts, WritebackTarget, judge_writeback,
    priced_samples,
};
use super::retained::{
    LaterWrite, WritebackPlanes, depth_writeback_superseded, guest_bytes_per_pixel,
};

/// One drawn pass's stored depth-stencil planes read
/// back for guest memory, tight rows in the guest
/// sample form: the depth plane at `depth_sample_bytes`
/// a sample (two for D16, four otherwise, the packed
/// S8D24 stencil riding its depth word), the separate
/// stencil plane a byte a sample where the format
/// names one. Empty where a plane does not write: an
/// S8 surface hands back stencil alone, a packed
/// surface no separate stencil.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GuestDepthWriteback {
    pub depth_addr: u32,
    pub stencil_addr: u32,
    pub width: u32,
    pub height: u32,
    pub stride_samples: u32,
    pub depth_sample_bytes: u32,
    pub depth: Vec<u8>,
    pub stencil: Vec<u8>,
}

/// One chain's depth writeback plans, by scene index:
/// the plan each pass queues, `None` where it owes
/// nothing or a later pass superseded it, and how many
/// plans a forced sample count held back by name.
pub struct ChainDepthPlans {
    pub plans: Vec<Option<DepthWriteback>>,
    pub held_back: u64,
}

/// Whether one scene's depth store stands at all: the
/// ZLS knob on, a depth surface named, draws standing
/// and the FORCE_STORE bit set, as the depth intent
/// judges its store arm.
fn store_stands(scene: &RenderScene, zls_on: bool) -> bool {
    zls_on && scene.depth_addr != 0 && !scene.draws.is_empty() && scene.zls_control & 0x4 != 0
}

/// The guest ranges one later pass writes, as the
/// superseded judgement reads them: its colour surface
/// at the stored extent where it draws, and its depth
/// store planes at their own stride and sample width
/// where the store stands.
fn later_write(scene: &RenderScene, drawn: bool, zls_on: bool, setting: Setting) -> LaterWrite {
    let colour = scene.target.as_ref().map(|target| {
        let samples = match target.multisample {
            1 => 2,
            2 => 4,
            _ => 1,
        };
        let stored = if target.msaa_downscale { 1 } else { samples };
        (
            target.data_addr,
            u64::from(target.stride_px.max(target.width))
                .saturating_mul(u64::from(target.height))
                .saturating_mul(guest_bytes_per_pixel(target.format).unwrap_or(4) as u64)
                .saturating_mul(stored),
        )
    });
    let depth_ranges = (drawn && store_stands(scene, zls_on)).then(|| {
        let (extent, samples) = match scene.target.as_ref() {
            Some(target) => (
                (target.width, target.height),
                priced_samples(
                    vitars_platform::gpu::raw64_color_format(target.format),
                    target.multisample,
                    target.msaa_downscale,
                    setting,
                ),
            ),
            None => (scene.depth_extent.unwrap_or((0, 0)), 1),
        };
        let (scale_x, scale_y): (u32, u32) = match samples {
            2 => (2, 1),
            4 => (2, 2),
            _ => (1, 1),
        };
        let stride = ((((scene.zls_control >> 3) & 0xff) + 1) * 32)
            .max(extent.0.saturating_mul(scale_x));
        let rows = |sample: u64| {
            u64::from(stride)
                .saturating_mul(sample)
                .saturating_mul(u64::from(extent.1) * u64::from(scale_y))
        };
        let (depth_sample, stencil_plane) = match scene.zls_control & 0x07EE_E000 {
            0x0002_2000 => (0, true),
            0x0126_6000 => (4, false),
            0x0244_4000 => (2, false),
            0x0004_4000 | 0x000C_C000 => (4, false),
            _ => (4, true),
        };
        [
            (scene.depth_addr, rows(depth_sample)),
            (
                if stencil_plane { scene.stencil_addr } else { 0 },
                if stencil_plane { rows(1) } else { 0 },
            ),
        ]
    });
    LaterWrite {
        colour,
        colour_draws: drawn,
        depth_ranges,
    }
}

/// Judge one whole chain's depth writebacks before any
/// pass records: every recording scene's plan by the
/// `msaa` judgement, superseded plans dropped by the
/// `retained` rule against every later recording pass -
/// a skipped pass writes no colour and stores no depth,
/// so it supersedes nothing - forced counts counted
/// held back. The caller queues each standing plan's
/// copy in its own pass, so the bytes harvest at the
/// finish the chain already owes.
pub fn judge_chain_depth(
    scenes: &[RenderScene],
    drawn: &[bool],
    cap_texels: u32,
    zls_on: bool,
    setting: Setting,
) -> ChainDepthPlans {
    let mut held_back = 0u64;
    let raw: Vec<Option<DepthWriteback>> = scenes
        .iter()
        .zip(drawn)
        .map(|(scene, drawn)| {
            if !drawn {
                return None;
            }
            match judge_writeback(&WritebackFacts {
                cap_texels,
                store_stands: store_stands(scene, zls_on),
                target: scene.target.as_ref().map(|target| WritebackTarget {
                    width: target.width,
                    height: target.height,
                    guest_mode: target.multisample,
                    downscale: target.msaa_downscale,
                    raw64: vitars_platform::gpu::raw64_color_format(target.format),
                }),
                depth_only_extent: scene.depth_extent,
                setting,
                zls_control: scene.zls_control,
                depth_addr: scene.depth_addr,
                stencil_addr: scene.stencil_addr,
            }) {
                Writeback::Plan(plan) => Some(plan),
                Writeback::HeldBack { .. } => {
                    held_back += 1;
                    None
                }
                Writeback::None => None,
            }
        })
        .collect();
    let later: Vec<LaterWrite> = scenes
        .iter()
        .zip(drawn)
        .map(|(scene, drawn)| later_write(scene, *drawn, zls_on, setting))
        .collect();
    let plans = raw
        .into_iter()
        .enumerate()
        .map(|(at, plan)| {
            plan.filter(|plan| {
                !depth_writeback_superseded(
                    &later[at + 1..],
                    &WritebackPlanes {
                        depth_addr: plan.depth_addr,
                        stencil_addr: plan.stencil_addr,
                        height: plan.height,
                        stride_samples: plan.stride_samples,
                        write_depth: plan.write_depth,
                        write_stencil: plan.write_stencil,
                        guest_format: plan.guest_format,
                    },
                )
            })
        })
        .collect();
    ChainDepthPlans { plans, held_back }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vitars_platform::gpu::RttTarget;

    fn storing(format: u32, depth_addr: u32, stencil_addr: u32) -> RenderScene {
        let mut scene = RenderScene {
            target: Some(RttTarget {
                data_addr: 0x1000,
                width: 8,
                height: 4,
                format: 0,
                gamma: false,
                msaa_downscale: false,
                multisample: 0,
                stride_px: 8,
            }),
            depth_addr,
            stencil_addr,
            // FORCE_STORE beside the guest format field;
            // stride field zero spells 32 samples.
            zls_control: format | 0x4,
            ..RenderScene::default()
        };
        scene
            .draws
            .push(crate::vulkan::oracle_fixtures::draw([1.0, 0.0, 0.0, 1.0]));
        scene
    }

    #[test]
    fn plans_stand_supersede_and_hold_back_by_name() {
        // DF32_S8 within the cap plans both planes.
        let chain = vec![storing(0x0006_6000, 0x8000, 0xc000)];
        let judged = judge_chain_depth(&chain, &[true], 32, true, Setting::Native);
        let plan = judged.plans[0].expect("plan stands");
        assert!(plan.write_depth && plan.write_stencil);
        assert_eq!((plan.width, plan.height, plan.stride_samples), (8, 4, 32));
        assert_eq!(judged.held_back, 0);
        // Past the cap, a tiled plane, an unknown format
        // and no FORCE_STORE each plan nothing.
        assert!(judge_chain_depth(&chain, &[true], 31, true, Setting::Native).plans[0].is_none());
        let mut tiled = chain.clone();
        tiled[0].zls_control |= 0x0001_1000;
        assert!(judge_chain_depth(&tiled, &[true], 32, true, Setting::Native).plans[0].is_none());
        let unknown = vec![storing(0, 0x8000, 0)];
        assert!(judge_chain_depth(&unknown, &[true], 32, true, Setting::Native).plans[0].is_none());
        let mut unstoring = chain.clone();
        unstoring[0].zls_control &= !0x4;
        assert!(judge_chain_depth(&unstoring, &[true], 32, true, Setting::Native).plans[0].is_none());
        // A later depth store over the same plane, and a
        // later colour surface over the stencil plane,
        // each supersede the plan whole.
        let mut later_store = storing(0x0006_6000, 0x8000, 0xd000);
        later_store.target.as_mut().expect("target").data_addr = 0x2000;
        let chain2 = vec![chain[0].clone(), later_store];
        assert!(judge_chain_depth(&chain2, &[true, true], 32, true, Setting::Native).plans[0].is_none());
        let mut later_colour = storing(0x0004_4000, 0x30000, 0);
        later_colour.target.as_mut().expect("target").data_addr = 0xc000;
        later_colour.zls_control &= !0x4;
        let chain3 = vec![chain[0].clone(), later_colour];
        assert!(judge_chain_depth(&chain3, &[true, true], 32, true, Setting::Native).plans[0].is_none());
        // A forced count of its own holds the writeback
        // back by name, counted, where the guest grid
        // stands at the guest count.
        let mut forced = storing(0x0004_4000, 0x8000, 0);
        forced.target.as_mut().expect("target").msaa_downscale = true;
        let judged =
            judge_chain_depth(&[forced], &[true], 4096, true, Setting::Force4);
        assert!(judged.plans[0].is_none());
        assert_eq!(judged.held_back, 1);
        // The same later store skipped records nothing
        // and supersedes nothing.
        let judged =
            judge_chain_depth(&chain2, &[true, false], 32, true, Setting::Native);
        assert!(judged.plans[0].is_some());
    }
}
