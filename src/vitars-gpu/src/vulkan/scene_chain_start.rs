//! The colour start of one chain pass, and recycling the live
//! images and invalidations a finished chain leaves behind.
//! Recorded split of `scene.rs` (the restructure's
//! ownership and chain slice, `docs/vulkan-restructure.md`,
//! gate 3).

use super::VulkanError;
use super::refusal::IneligibleReason;
use super::scene_chain_pending::ChainSceneMeta;
use super::scene_convert_support::ConvertSupport;
use super::scene_depth_image::depth_recycler;
use super::scene_gates::PlanResult;
use super::scene_gates::refuse_detail_keyed;
use super::scene_plan::ColourStart;
use super::scene_plan_shape::scene_samples;
use super::scene_plan_shape::stored_extent;
use super::scene_plan_shape::target_bytes;
use super::scene_plan_surface::ColourConvertSpec;
use super::scene_plan_surface::ColourRef;
use super::scene_plan_surface::GuestDecodeSpec;
use super::scene_plan_surface::GuestEncodeSpec;
use super::scene_renderer::GxmSceneRenderer;
use super::scene_retained_colour::LiveColour;
use super::scene_retained_colour::colour_recycler;
use super::scene_retained_colour::recycle_colour;
use super::scene_retained_targets::RetainedTargets;
use super::scene_retained_targets::retained_key;
use super::scene_seed_plan::OverlapSeed;
use super::scene_seed_plan::SeedJudgement;
use super::scene_seed_plan::gpu_seed_judged;
use super::scene_seed_plan::overlap_seed_judged;
use super::scene_seed_plan::seed_claimer_detail;
use super::scene_seed_plan::standing_detail;
use super::translate::ColourKind;
use std::sync::Arc;
use vitars_platform::gpu::RenderScene;
use vitars_platform::gpu::RttTarget;

impl GxmSceneRenderer {
    /// The colour start of one chain pass: the standing
    /// overlay's seed where an earlier surface wrote
    /// into its tight rows, the latest live image of its
    /// exact target, the retained image an earlier frame
    /// left there, or a clear. A required seed that does
    /// not spell, or an exact image no slot holds,
    /// refuses the chain: the stale or cleared fallback
    /// would render wrong pixels whole. The seed flag
    /// counts overlay seeds in the timing line. GPU images seed on the GPU,
    /// an F11F11F10 surface's unstored alpha lane forced
    /// there as the seed lands; a CPU seed's bytes carry
    /// it already.
    pub(crate) fn chain_start(
        retained: &mut RetainedTargets,
        target: &RttTarget,
        live: &mut [LiveColour],
        clear: [f32; 4],
        clear_every_frame: bool,
        materialize: &dyn Fn(&[ColourRef]) -> Result<Vec<Arc<[u8]>>, VulkanError>,
        support: ConvertSupport,
        convert_ready: &mut dyn FnMut(ColourConvertSpec) -> bool,
        decode_ready: &mut dyn FnMut(GuestDecodeSpec) -> bool,
        encode_ready: &mut dyn FnMut(GuestEncodeSpec) -> bool,
    ) -> PlanResult<(ColourStart, Option<usize>, bool)> {
        // The seed judgement spelled once for the
        // start: the need, the earlier surfaces and the
        // covers verdict the GPU seed, its decode parts
        // and the CPU seed behind a miss all answer
        // from, instead of each stage judging again.
        let mut judgement = SeedJudgement::new(target, live);
        // The GPU seed first, where it spells the
        // overlay exact: no fence, no reconstruction, no
        // upload. A miss leaves the CPU seed whole.
        if let Some(plan) = gpu_seed_judged(
            target,
            live,
            &mut judgement,
            support,
            convert_ready,
            decode_ready,
            encode_ready,
        ) {
            return Ok((ColourStart::LoadSeed(plan), None, true));
        }
        match overlap_seed_judged(target, live, &mut judgement, materialize)? {
            OverlapSeed::Bytes(bytes) => {
                return Ok((ColourStart::LoadCpu(bytes), None, true));
            }
            OverlapSeed::Refused => {
                // The earlier surfaces whose tight rows
                // wrote into this target, and the standing
                // overlay the seed would compose from:
                // naming the later target alone left the
                // claimer - the surface to answer - out
                // of the log whole. A refusal path, so
                // the claimer list formats here and the
                // detail carries it whole.
                return refuse_detail_keyed(
                    IneligibleReason::ChainShape,
                    format!(
                        "required overlay seed unavailable target {}x{} stride {} format {:#x} gamma {}",
                        target.width, target.height, target.stride_px, target.format, target.gamma
                    ),
                    || {
                        format!(
                            "required overlay seed unavailable target {:#x} {}x{} stride {} format {:#x} gamma {} {} {}",
                            target.data_addr,
                            target.width,
                            target.height,
                            target.stride_px,
                            target.format,
                            target.gamma,
                            seed_claimer_detail(target, &judgement.earlier),
                            standing_detail(&judgement.earlier)
                        )
                    },
                );
            }
            OverlapSeed::NotNeeded => {}
        }
        let (stored_width, stored_height) = stored_extent(target);
        if let Some((index, slot)) = live.iter_mut().enumerate().rev().find(|(_, slot)| {
            slot.standing
                && slot.surface.addr == target.data_addr
                && slot.surface.width == stored_width
                && slot.surface.height == stored_height
                && slot.surface.stride_px == target.stride_px
                && slot.surface.format == target.format
                && slot.surface.gamma == target.gamma
        }) {
            if let Some(gpu) = slot.gpu {
                return Ok((ColourStart::LoadGpu(gpu), Some(index), false));
            } else if let Some(cpu) = &slot.cpu {
                return Ok((ColourStart::LoadCpu(cpu.clone()), None, false));
            }
            return refuse_detail_keyed(
                IneligibleReason::ChainShape,
                format!(
                    "exact composition image missing target {}x{} stride {} format {:#x} gamma {}",
                    target.width, target.height, target.stride_px, target.format, target.gamma
                ),
                || {
                    format!(
                        "exact composition image missing target {:#x} {}x{} stride {} format {:#x} gamma {}",
                        target.data_addr,
                        target.width,
                        target.height,
                        target.stride_px,
                        target.format,
                        target.gamma
                    )
                },
            );
        }
        // Raw64 clears every frame: no cross-frame
        // accumulation of register words.
        if ColourKind::of(target) == ColourKind::Raw64 {
            return Ok((ColourStart::Clear([0.0; 4]), None, false));
        }
        Ok((
            retained.start(retained_key(target), clear, clear_every_frame),
            None,
            false,
        ))
    }

    /// Recycle every live image a refused or failed chain
    /// still owns. Callers drained the flights first, so
    /// nothing submitted names them.
    pub(crate) fn recycle_live(&mut self, live: &mut [LiveColour]) {
        let device = self.state.device.clone();
        for slot in live {
            if let Some(image) = slot.owned.take() {
                recycle_colour(&mut self.colour_pool, &device, image);
            }
        }
    }

    /// A refused chain is drawn whole by the software chain, so
    /// every surface it names stops being what this renderer
    /// retained under it: its colour targets, its depth and
    /// split-load surfaces and its stencil plane, each
    /// invalidating retained colour and depth alike, and its
    /// staged depth stores are discarded uncommitted.
    pub(crate) fn invalidate_chain(&mut self, scenes: &[RenderScene]) {
        let metas: Vec<ChainSceneMeta> = scenes.iter().map(ChainSceneMeta::of).collect();
        self.invalidate_metas(&metas);
    }

    /// `invalidate_chain` over the slim scene metadata a
    /// submitted chain carries to its finish, where the
    /// scenes themselves are gone.
    pub(crate) fn invalidate_metas(&mut self, metas: &[ChainSceneMeta]) {
        let device = self.state.device.clone();
        let mut destroy = depth_recycler(&mut self.depth_pool, device.clone());
        let mut destroy_colour = colour_recycler(&mut self.colour_pool, device.clone());
        self.state.pending_depth.discard(&mut destroy);
        self.state.sampled_depth.discard(&mut destroy);
        for scene in metas {
            if let Some(target) = &scene.target {
                self.state.retained.invalidate(target, &mut destroy_colour);
                let range = target_bytes(target);
                self.state
                    .depth
                    .invalidate_range(target.data_addr, range, &mut destroy);
            }
            // The depth surfaces at the target's extent, or the
            // extent a depth-only pass rasterised at, priced
            // widest: the meta spells no guest format, and
            // over-wide invalidation only retires a retained
            // surface early, where a claim priced this way
            // would refuse a neighbour whole.
            let (width, height) = scene
                .target
                .as_ref()
                .map(|target| (target.width, target.height))
                .or(scene.depth_extent)
                .unwrap_or((1, 1));
            let samples = scene.target.as_ref().map_or(1, scene_samples);
            let texels = (width as u64)
                .saturating_mul(height as u64)
                .saturating_mul(u64::from(samples));
            for (addr, range) in [
                (scene.depth_addr, texels.saturating_mul(4)),
                (scene.depth_load_addr, texels.saturating_mul(4)),
                (scene.stencil_addr, texels),
            ] {
                if addr != 0 {
                    self.state
                        .retained
                        .invalidate_range(addr, range, &mut destroy_colour);
                    self.state.depth.invalidate_range(addr, range, &mut destroy);
                }
            }
        }
        // Every caller drained the flights or holds none,
        // so the graveyard's images are unnamed now.
        drop(destroy);
        drop(destroy_colour);
        self.flush_graveyard();
    }
}
