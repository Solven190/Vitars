//! Submitting one whole chain: pass disposition, planning,
//! substitution and recording in submission order.
//! Recorded split of `scene.rs` (the restructure's
//! ownership and chain slice, `docs/vulkan-restructure.md`,
//! gate 3).

use super::Device;
use super::VulkanError;
use super::refusal::IneligibleReason;
use super::scene_chain_deferral::judge_chain_deferral;
use super::scene_chain_materialise::colour_materialiser;
use super::scene_chain_materialise::plane_materialiser;
use super::scene_chain_materialise::seed_materialiser;
use super::scene_chain_pending::ChainSceneMeta;
use super::scene_chain_pending::ChainSubmission;
use super::scene_chain_pending::PendingChain;
use super::scene_chain_probe::convert_probe;
use super::scene_chain_probe::decode_probe;
use super::scene_chain_probe::encode_probe;
use super::scene_chain_probe::plane_source_probe;
use super::scene_chain_retention::chain_readbacks;
use super::scene_chain_retention::chain_retains;
use super::scene_chain_shape::ClaimedStats;
use super::scene_chain_substitute::substitute_rendered_with_specs;
use super::scene_chain_timing::ChainTimingBaseline;
use super::scene_chain_timing::ChainTimingCounts;
use super::scene_conversion_count::count_conversions;
use super::scene_draw_gate::dummy_binds_total;
use super::scene_dry_run::note_dry_run_refusals;
use super::scene_earlier_pass::byte_writers;
use super::scene_earlier_pass::earlier_planes;
use super::scene_gates::PlanError;
use super::scene_pass_shape::ChainPass;
use super::scene_pass_shape::final_presentable;
use super::scene_plan::ColourStart;
use super::scene_plan::PassIntent;
use super::scene_plan::SeedPlan;
use super::scene_plan_surface::alpha_fix_needed;
use super::scene_renderer::GxmChainTarget;
use super::scene_renderer::GxmSceneRenderer;
use super::scene_resources::InFlight;
use super::scene_resources::SceneStats;
use super::scene_retained_colour::LiveColour;
use super::scene_retained_colour::colour_recycler;
use super::scene_sample_plan::retain_depth_flags;
use super::scene_self_window::SelfWindowSpecCache;
use super::scene_surface_diag::chain_draw_lines;
use super::scene_surface_diag::substitution_verdict_line;
use super::scene_surface_stats::ChainSurfaceDiag;
use super::scene_surface_stats::SURFACE_STATS_EVERY;
use super::translate::ColourKind;
use vitars_platform::gpu::RenderScene;

impl GxmSceneRenderer {
    pub(crate) fn submit_chain_inner(
        &mut self,
        device: &Device,
        scenes: &[RenderScene],
        clear: [f32; 4],
        depth_writeback_texels: u32,
    ) -> Result<ChainSubmission, VulkanError> {
        let submit_started = std::time::Instant::now();
        let retained_scans_before = self.state.retained.scans;
        if self.chain_pending {
            return Err(VulkanError::InvalidDraw(
                "chain submitted while the previous chain is unfinished",
            ));
        }
        // No chain is in flight at a chain begin, so the
        // graveyard empties and a full pipeline or sampler
        // cache evicts its coldest here instead of mid-chain.
        self.flush_graveyard();
        self.state.textures.begin_chain();
        if let Err(error) = self.evict_full_caches(device) {
            self.invalidate_chain(scenes);
            return Err(error);
        }
        self.state.save_driver_cache_if_due();
        {
            let device_handle = self.state.device.clone();
            let mut destroy_colour = colour_recycler(&mut self.colour_pool, device_handle.clone());
            self.state.retained.begin_frame(&mut destroy_colour);
            // The previous chain drained before returning,
            // so no submission can still name a resident
            // geometry buffer a cache clear retired.
            self.state.vertices.destroy_retired(&device_handle);
        }
        self.begin_depth_frame();
        // Skip the passes no side effect makes load-bearing
        // (see `drawn_passes`); a refusal there is the
        // chain's ineligible answer whole.
        let named = scenes;
        let Some(passes) = self.drawn_passes(named) else {
            return Ok(ChainSubmission::Ineligible(IneligibleReason::ChainShape));
        };
        // Borrow the chain as captured when every pass draws;
        // cloning every scene's draw list per frame was pure
        // CPU. Only a chain with a skipped pass pays the copy.
        let filtered: Vec<RenderScene>;
        let scenes: &[RenderScene] = if passes.iter().all(|pass| *pass == ChainPass::Draw) {
            scenes
        } else {
            filtered = named
                .iter()
                .zip(&passes)
                .filter(|(_, pass)| **pass == ChainPass::Draw)
                .map(|(scene, _)| scene.clone())
                .collect();
            &filtered
        };
        // Which passes a later sample or mixed reader
        // retains the depth of, read by the mixed byte
        // space a scene below. There is no chain-shape
        // preflight: substitution, the chain start and
        // planning judge each pass as it records, and a
        // refusal drains the flights, invalidates the
        // chain whole and falls back to software.
        let retain_depth = retain_depth_flags(scenes);
        // One self-window spelling cache a chain,
        // shared by substitution a scene.
        let mut self_specs = SelfWindowSpecCache::default();
        // Claimed bindings substitution serves, summed
        // over the chain's scenes for the timing line.
        let mut claimed_stats = ClaimedStats::default();
        // The presented pass in the drawn chain: the last
        // colour pass, with any trailing depth-only pass
        // behind it.
        let final_index = scenes
            .iter()
            .rposition(|scene| {
                scene
                    .target
                    .as_ref()
                    .is_some_and(|target| target.data_addr != 0)
            })
            .expect("a drawn colour pass stands");
        let final_addr = scenes[final_index]
            .target
            .as_ref()
            .map(|target| target.data_addr);
        let mut targets: Vec<GxmChainTarget> = Vec::with_capacity(scenes.len());
        // The chain's live surfaces, GPU-resident: a depth
        // store overlapping one ends its standing without
        // removing it from the outcome.
        let mut live: Vec<LiveColour> = Vec::with_capacity(scenes.len());
        let mut ranges: Vec<(u32, u64)> = Vec::with_capacity(scenes.len());
        // Only small writebacks cross to the CPU; every
        // surface a later pass or frame reads retains on
        // the GPU instead, and the final picture presents
        // from its retained image where its kind allows
        // byte-exact sampling. A raw64 final, or a format
        // the device cannot sample, keeps the readback
        // picture. The final readback also stays when a
        // small writeback could name the final target.
        let mut readbacks = chain_readbacks(scenes, depth_writeback_texels);
        let retains = chain_retains(scenes);
        let presentable = final_presentable(
            device,
            scenes,
            final_index,
            &retains,
            &mut readbacks,
            depth_writeback_texels,
        );
        // With `VITARS_SURFACE_STATS=1`, every thirtieth chain carries
        // the surface diagnostic: every pass reads back so the finish
        // can name the first zero surface, and the non-final scenes'
        // draw states are captured now. The original readback
        // selection travels with the chain so the diagnostic bytes are
        // cleared before commit and nothing downstream can tell. Off
        // by default: forcing every pass to read back one chain in
        // thirty is a diagnostic tax ordinary play must not pay.
        self.chains_submitted += 1;
        let surface_stats = vitars_platform::knobs::flag("VITARS_SURFACE_STATS")
            && self.chains_submitted.is_multiple_of(SURFACE_STATS_EVERY);
        let mut surface_diag = surface_stats.then(|| {
            let diag = ChainSurfaceDiag {
                chain: self.chains_submitted,
                readbacks: readbacks.clone(),
                draw_lines: chain_draw_lines(scenes),
                verdict_lines: Vec::new(),
                dummy_start: dummy_binds_total(),
            };
            for (scene, readback) in scenes.iter().zip(readbacks.iter_mut()) {
                *readback = scene.target.is_some();
            }
            diag
        });
        // Passes submitted but not yet waited, by target
        // index: each pass submits as soon as it is recorded,
        // so the GPU executes it while the CPU plans and
        // records the next, and their fences wait together
        // at the chain's end, instead of stalling the CPU
        // on every pass in turn. Recording every pass first
        // and submitting the batch at the end left the GPU
        // idle for the whole recording. Composition, exact
        // samples and the depth hand-off queue behind their
        // writer on the GPU: each pass registers its depth
        // store and retirements at submission, so planning
        // the next pass never waits a fence for bookkeeping.
        let flights: std::cell::RefCell<Vec<(Option<usize>, InFlight)>> =
            std::cell::RefCell::new(Vec::new());
        // Counted for the timing line: a record figure with
        // no draw or materialisation count cannot be split.
        let convert_support = self.convert_support;
        let materialisations = std::cell::Cell::new(0u64);
        // Substitution's materialisation wait, timed in
        // the closures below where the fence is: the
        // flush, the synchronous copy's wait and the
        // readback, against the reconstruction and clone
        // substitution times itself. The seed's
        // materialisations run outside substitution and
        // count by site alone, so the split sums to the
        // substitute figure it splits.
        let mat_wait = std::cell::Cell::new(std::time::Duration::ZERO);
        let mat_seed = std::cell::Cell::new(0u64);
        let conversions = std::cell::Cell::new(0u64);
        let shader_conversions = std::cell::Cell::new(0u64);
        let byte_conversions = std::cell::Cell::new(0u64);
        let f11_seeds = std::cell::Cell::new(0u64);
        let overlay_seeds = std::cell::Cell::new(0u64);
        let encode_parts = std::cell::Cell::new(0u64);
        let scene_stats = std::cell::Cell::new(SceneStats::default());
        let timing_baseline = ChainTimingBaseline::capture(self, retained_scans_before);
        let record_started = std::time::Instant::now();
        // The record split for the timing line: the two
        // buckets cover the loop whole, so their sum is the
        // record figure and the next log proves the split.
        let mut substitute_time = std::time::Duration::ZERO;
        for (index, scene) in scenes.iter().enumerate() {
            let substitute_started = std::time::Instant::now();
            let readback = &self.state.readback;
            let materialize =
                colour_materialiser(device, &flights, readback, &materialisations, &mat_wait);
            let seed_materialize =
                seed_materialiser(device, &flights, readback, &materialisations, &mat_seed);
            let pipelines_created = std::cell::Cell::new(0u64);
            let pipeline_cache = self.state.pipeline.driver;
            let mut convert_ready = convert_probe(
                &mut self.state.colour_converts,
                &self.state.aux,
                pipeline_cache,
                device,
                &pipelines_created,
            );
            let mut decode_ready = decode_probe(
                &mut self.state.guest_decodes,
                &self.state.aux,
                pipeline_cache,
                device,
                &pipelines_created,
            );
            let mut encode_ready = encode_probe(
                &mut self.state.guest_encodes,
                &self.state.aux,
                pipeline_cache,
                device,
                &pipelines_created,
            );
            // The mixed byte space the earlier passes
            // left: standing colour surfaces by their
            // live slot,
            // every earlier pass drawn (the chain filtered
            // to drawn passes above), planes retained by
            // store or by a later reader. Plane bytes
            // cross on demand like colour bytes, from the
            // retained depth surface the writer left.
            let mut slot = 0usize;
            let live_flags: Vec<bool> = scenes[..index]
                .iter()
                .map(|earlier| {
                    if earlier.target.is_some() {
                        let standing = live.get(slot).is_some_and(|held| held.standing);
                        slot += 1;
                        standing
                    } else {
                        false
                    }
                })
                .collect();
            let drew_flags = vec![true; index];
            let planes = earlier_planes(&scenes[..index]);
            let (_, writers) = byte_writers(
                &scenes[..index],
                &live_flags,
                &drew_flags,
                &retain_depth[..index],
            );
            let sampled_depth = &self.state.sampled_depth;
            let pending_depth = &self.state.pending_depth;
            let committed_depth = &self.state.depth;
            let plane_bytes = plane_materialiser(
                device,
                &flights,
                readback,
                sampled_depth,
                pending_depth,
                committed_depth,
                &materialisations,
                &mat_wait,
            );
            let mut plane_source = plane_source_probe(
                &mut self.state.plane_patches,
                &self.state.aux,
                pipeline_cache,
                device,
                sampled_depth,
                pending_depth,
                committed_depth,
                &pipelines_created,
            );
            let substituted_result = substitute_rendered_with_specs(
                scene,
                &mut live,
                &mut self.state.retained,
                &materialize,
                &mut convert_ready,
                convert_support,
                &writers,
                &planes,
                &plane_bytes,
                &mut plane_source,
                &mut decode_ready,
                &mut encode_ready,
                &mut self_specs,
            );
            self.state.pipelines_created += pipelines_created.get();
            let (substituted, direct, window_fills, claimed) = match substituted_result {
                Ok(pair) => pair,
                Err(PlanError::Ineligible(reason)) => {
                    note_dry_run_refusals(&scenes[index..], &retain_depth[index..], index);
                    // Earlier passes finish first before the
                    // chain invalidates whole.
                    drop((
                        convert_ready,
                        decode_ready,
                        encode_ready,
                        plane_source,
                        materialize,
                        seed_materialize,
                        plane_bytes,
                    ));
                    self.abandon_chain(
                        device,
                        &mut flights.borrow_mut(),
                        &mut targets,
                        &mut live,
                        scenes,
                    )?;
                    return Ok(ChainSubmission::Ineligible(reason));
                }
                Err(PlanError::Vulkan(error)) => {
                    drop((
                        convert_ready,
                        decode_ready,
                        encode_ready,
                        plane_source,
                        materialize,
                        seed_materialize,
                        plane_bytes,
                    ));
                    let _ = self.abandon_chain(
                        device,
                        &mut flights.borrow_mut(),
                        &mut targets,
                        &mut live,
                        scenes,
                    );
                    return Err(error);
                }
            };
            substitute_time += substitute_started.elapsed();
            claimed_stats.add(claimed);
            // The diagnostic chain names each binding's
            // substitution verdict: direct, converted,
            // CPU-reconstructed, or left to the guest
            // bytes / depth conversion at plan time.
            if let Some(diag) = surface_diag.as_mut()
                && index < 16
            {
                diag.verdict_lines
                    .push(substitution_verdict_line(scene, index, &direct));
            }
            // Everything left in the iteration: conversion
            // counting, chain start, planning, recording and
            // submitting the scene; the plan and submit
            // split accumulates inside `submit_scene_from`.
            {
                let counted = count_conversions(&direct);
                conversions.set(conversions.get() + counted.conversions);
                shader_conversions.set(shader_conversions.get() + counted.shader);
                byte_conversions.set(byte_conversions.get() + counted.byte);
                encode_parts.set(encode_parts.get() + counted.encode_parts);
            }
            let target = scene.target.as_ref();
            // Composition loads the target's latest image; a
            // first pass loads the image earlier frames left
            // in this exact target, clearing only when it is
            // new - the tiler loads the surface at scene
            // begin, and a title that wants a clear draws
            // one. The clear-every-frame knob gates
            // intermediates only: the presented image loads
            // across frames regardless.
            let is_final = target.is_some_and(|target| Some(target.data_addr) == final_addr);
            // A depth-only pass starts no colour surface:
            // the dummy clear names nothing it loads.
            let chain_start = match target {
                Some(target) => Self::chain_start(
                    &mut self.state.retained,
                    target,
                    &mut live,
                    if is_final {
                        clear
                    } else {
                        [0.0, 0.0, 0.0, 0.0]
                    },
                    !is_final && crate::gpu_state::rtt_clear_every_frame(),
                    &seed_materialize,
                    convert_support,
                    &mut convert_ready,
                    &mut decode_ready,
                    &mut encode_ready,
                ),
                None => Ok((ColourStart::Clear([0.0; 4]), None, false)),
            };
            let (start, live_source, seeded) = match chain_start {
                Ok(start) => start,
                Err(PlanError::Ineligible(reason)) => {
                    note_dry_run_refusals(&scenes[index..], &retain_depth[index..], index);
                    drop((
                        convert_ready,
                        decode_ready,
                        encode_ready,
                        plane_source,
                        materialize,
                        seed_materialize,
                        plane_bytes,
                    ));
                    self.abandon_chain(
                        device,
                        &mut flights.borrow_mut(),
                        &mut targets,
                        &mut live,
                        scenes,
                    )?;
                    return Ok(ChainSubmission::Ineligible(reason));
                }
                Err(PlanError::Vulkan(error)) => {
                    drop((
                        convert_ready,
                        decode_ready,
                        encode_ready,
                        plane_source,
                        materialize,
                        seed_materialize,
                        plane_bytes,
                    ));
                    let _ = self.abandon_chain(
                        device,
                        &mut flights.borrow_mut(),
                        &mut targets,
                        &mut live,
                        scenes,
                    );
                    return Err(error);
                }
            };
            // The probes hold the pipeline caches and
            // the materialisers the readback pool and
            // depth stores; substitution and the chain
            // start are their last readers.
            drop((
                convert_ready,
                decode_ready,
                encode_ready,
                plane_source,
                materialize,
                seed_materialize,
                plane_bytes,
            ));
            if seeded {
                overlay_seeds.set(overlay_seeds.get() + 1);
                if let ColourStart::LoadSeed(SeedPlan::Decode { copies, .. }) = &start {
                    encode_parts.set(
                        encode_parts.get()
                            + copies.iter().filter(|copy| copy.encode.is_some()).count() as u64,
                    );
                }
            }
            if target.is_some_and(|target| alpha_fix_needed(target.format, ColourKind::of(target)))
                && matches!(start, ColourStart::LoadGpu(_))
            {
                f11_seeds.set(f11_seeds.get() + 1);
            }
            // Internal resolution asks only of the final
            // pass, the one presented; planning keeps it
            // native where the shape is not provable, and
            // only a pass that actually scales readbacks
            // for its box resolve and drops GPU retention.
            let scale = if index == final_index && !surface_stats {
                vitars_platform::knobs::internal_resolution()
            } else {
                1
            };
            let intent = PassIntent {
                retain_depth_sample: retain_depth[index],
                readback: readbacks[index],
                retain_colour: retains[index],
                scale,
                // A GPU load renders in place where planning
                // allows it, instead of seeding a fresh
                // attachment with a whole-surface copy.
                adopt_colour: retains[index] && matches!(start, ColourStart::LoadGpu(_)),
            };
            match self.submit_scene_from(
                device,
                &substituted,
                start,
                intent,
                &direct,
                &window_fills,
            ) {
                Ok(Ok(flight)) => {
                    self.register_submitted_pass(
                        device,
                        scenes,
                        scene,
                        index,
                        final_index,
                        live_source,
                        flight,
                        &mut targets,
                        &mut live,
                        &mut ranges,
                        &flights,
                        &scene_stats,
                    )?;
                }
                Ok(Err(reason)) => {
                    note_dry_run_refusals(&scenes[index..], &retain_depth[index..], index);
                    self.abandon_chain(
                        device,
                        &mut flights.borrow_mut(),
                        &mut targets,
                        &mut live,
                        scenes,
                    )?;
                    return Ok(ChainSubmission::Ineligible(reason));
                }
                Err(error) => {
                    let _ = self.abandon_chain(
                        device,
                        &mut flights.borrow_mut(),
                        &mut targets,
                        &mut live,
                        scenes,
                    );
                    return Err(error);
                }
            }
        }
        let recorded = record_started.elapsed();
        let flights = flights.into_inner();
        let (predicted, depth_plans, refusal) = judge_chain_deferral(
            presentable,
            &flights,
            targets.len(),
            scenes,
            depth_writeback_texels,
            &live,
            self.state.retained.bytes,
        );
        let stats = scene_stats.get();
        let passes = flights.len() as u64;
        self.chain_pending = true;
        Ok(ChainSubmission::Drawn(PendingChain {
            flights,
            targets,
            live,
            metas: scenes.iter().map(ChainSceneMeta::of).collect(),
            depth_plans,
            presentable,
            readback_owed: readbacks.iter().any(|readback| *readback),
            predicted,
            refusal,
            surface_diag,
            timing: timing_baseline.finish(
                self,
                submit_started,
                record_started,
                ChainTimingCounts {
                    recorded,
                    substitute: substitute_time,
                    mat_wait: mat_wait.get(),
                    claimed: claimed_stats,
                    mat_seed: mat_seed.get(),
                    draws: scenes.iter().map(|scene| scene.draws.len() as u64).sum(),
                    passes,
                    materialisations: materialisations.get(),
                    conversions: conversions.get(),
                    shader_conversions: shader_conversions.get(),
                    byte_conversions: byte_conversions.get(),
                    f11_seeds: f11_seeds.get(),
                    overlay_seeds: overlay_seeds.get(),
                    encode_parts: encode_parts.get(),
                    stats,
                },
            ),
        }))
    }
}
