//! Submitting one whole chain: pass disposition, planning,
//! substitution and recording in submission order.

use super::*;

impl GxmSceneRenderer {
    pub(super) fn submit_chain_inner(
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
            let mut destroy_colour =
                colour_recycler(&mut self.colour_pool, device_handle.clone());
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
        let flights: std::cell::RefCell<Vec<(Option<usize>, InFlight)>> = std::cell::RefCell::new(Vec::new());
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
            // A CPU materialisation queues its copy on the same
            // queue, so the passes it reads must be submitted
            // first: flush the batch on demand, only then.
            let readback = &self.state.readback;
            let materialize = |colours: &[ColourRef]| {
                materialisations.set(materialisations.get() + colours.len() as u64);
                let started = std::time::Instant::now();
                let bytes = (|| {
                    flush_flights(device, &mut flights.borrow_mut())?;
                    materialise_colour(&mut readback.borrow_mut(), device, colours)
                })();
                mat_wait.set(mat_wait.get() + started.elapsed());
                bytes
            };
            // The seed's materialisations, counted by
            // site beside substitution's: same flush and
            // readback, outside the substitute split.
            let seed_materialize = |colours: &[ColourRef]| {
                materialisations.set(materialisations.get() + colours.len() as u64);
                mat_seed.set(mat_seed.get() + colours.len() as u64);
                flush_flights(device, &mut flights.borrow_mut())?;
                materialise_colour(&mut readback.borrow_mut(), device, colours)
            };
            // A conversion pipeline is probed at
            // substitution, where a full cache or a failed
            // compile still leaves the CPU overlay to
            // answer the binding instead of refusing the
            // scene the overlay would have drawn.
            let converts = &mut self.state.colour_converts;
            let pipelines_created = std::cell::Cell::new(0u64);
            let pipeline_cache = self.state.pipeline_cache;
            let mut convert_ready = |spec: ColourConvertSpec| {
                let held = converts.len();
                let ready = colour_convert_pipeline(converts, pipeline_cache, device, spec).is_ok();
                if converts.len() > held {
                    pipelines_created.set(pipelines_created.get() + 1);
                }
                if !ready {
                    note_once(format!(
                        "conversion pipeline unavailable spec surface {:#x} colour_selector {}                          descriptor {:#x} descriptor_selector {} float_source {} src_offset {:?};                          CPU reconstruction answers",
                        spec.surface_base,
                        spec.colour_selector,
                        spec.descriptor_base,
                        spec.descriptor_selector,
                        spec.float_source,
                        spec.src_offset
                    ));
                }
                ready
            };
            // The guest decode pipeline is probed the
            // same way, for the spellings no image
            // format spells whole.
            let decodes = &mut self.state.guest_decodes;
            let mut decode_ready = |spec: GuestDecodeSpec| {
                let held = decodes.len();
                let ready =
                    guest_decode_pipeline(decodes, pipeline_cache, device, spec).is_ok();
                if decodes.len() > held {
                    pipelines_created.set(pipelines_created.get() + 1);
                }
                if !ready {
                    note_once(format!(
                        "guest decode pipeline unavailable descriptor {:#x} selector {}; \
                         CPU reconstruction answers",
                        spec.base_format, spec.selector
                    ));
                }
                ready
            };
            // The guest encode pipeline is probed the
            // same way, for a composite's packed writer.
            let encodes = &mut self.state.guest_encodes;
            let mut encode_ready = |spec: GuestEncodeSpec| {
                let held = encodes.len();
                let ready =
                    guest_encode_pipeline(encodes, pipeline_cache, device, spec).is_ok();
                if encodes.len() > held {
                    pipelines_created.set(pipelines_created.get() + 1);
                }
                if !ready {
                    note_once(format!(
                        "guest encode pipeline unavailable surface {:#x} colour_selector {} \
                         float_source {}; CPU reconstruction answers",
                        spec.surface_base, spec.colour_selector, spec.float_source
                    ));
                }
                ready
            };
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
            let plane_bytes = |request: &PlaneRequest<'_>| {
                materialisations.set(materialisations.get() + 1);
                let started = std::time::Instant::now();
                let bytes = (|| {
                    flush_flights(device, &mut flights.borrow_mut())?;
                    read_plane_guest_bytes(
                        &mut readback.borrow_mut(),
                        device,
                        sampled_depth,
                        pending_depth,
                        committed_depth,
                        request,
                    )
                })();
                mat_wait.set(mat_wait.get() + started.elapsed());
                bytes
            };
            // The retained depth image a mixed patch reads,
            // resolved where the CPU crossing resolves it,
            // with its patch pipeline probed here: no image,
            // a format the device cannot sample, or a
            // pipeline the cache cannot build leaves the
            // CPU mixed reconstruction to answer.
            let patches = &mut self.state.plane_patches;
            let mut plane_source = |writer: &PlaneWriter, stencil: bool| {
                let (key, image) = plane_source_image(
                    sampled_depth,
                    pending_depth,
                    committed_depth,
                    writer,
                )?;
                let format = vk::Format::from_raw(key.3);
                if writer.writes_stencil() && !has_stencil(format) {
                    return None;
                }
                if !device
                    .format_features(format)
                    .contains(vk::FormatFeatureFlags::SAMPLED_IMAGE)
                {
                    return None;
                }
                let spec = PlanePatchSpec {
                    guest_format: writer.guest_format,
                    stencil,
                };
                let held = patches.len();
                let ready =
                    plane_patch_pipeline(patches, pipeline_cache, device, spec).is_ok();
                if patches.len() > held {
                    pipelines_created.set(pipelines_created.get() + 1);
                }
                if !ready {
                    note_once(format!(
                        "plane patch pipeline unavailable guest_format {:#x} stencil {}; \
                         CPU reconstruction answers",
                        writer.guest_format, stencil
                    ));
                    return None;
                }
                Some(PlaneSource { image, format })
            };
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
                conversions.set(conversions.get() + counted.0);
                shader_conversions.set(shader_conversions.get() + counted.1);
                byte_conversions.set(byte_conversions.get() + counted.2);
                encode_parts.set(encode_parts.get() + counted.3);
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
                    if is_final { clear } else { [0.0, 0.0, 0.0, 0.0] },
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
            if seeded {
                overlay_seeds.set(overlay_seeds.get() + 1);
                if let ColourStart::LoadSeed(SeedPlan::Decode { copies, .. }) = &start {
                    encode_parts.set(
                        encode_parts.get()
                            + copies.iter().filter(|copy| copy.encode.is_some()).count()
                                as u64,
                    );
                }
            }
            if target.is_some_and(|target| {
                alpha_fix_needed(target.format, ColourKind::of(target))
            }) && matches!(start, ColourStart::LoadGpu(_))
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
                adopt_colour: retains[index]
                    && matches!(start, ColourStart::LoadGpu(_)),
            };
            match self.submit_scene_from(device, &substituted, start, intent, &direct, &window_fills) {
                Ok(Ok(flight)) => {
                    // A depth-only pass returns no entry and
                    // stands no live colour slot; its flight
                    // names neither.
                    let mut flight_index = None;
                    if let Some(target) = scene.target.as_ref() {
                        flight_index = Some(targets.len());
                        targets.push(GxmChainTarget {
                        data_addr: target.data_addr,
                        width: target.width,
                        height: target.height,
                        stride_px: target.stride_px,
                        format: target.format,
                        gamma: target.gamma,
                        raw_msaa: raw_msaa(target),
                        // Filled by `drain_flights` where this
                        // pass reads back; empty where its
                        // colour stayed on the GPU.
                            rgba: Arc::from(&[][..]),
                            depth_writeback: Vec::new(),
                            final_image: None,
                        });
                    }
                    let mut stats = scene_stats.get();
                    stats.sets += flight.stats.sets;
                    stats.sets_reused += flight.stats.sets_reused;
                    stats.writes += flight.stats.writes;
                    stats.fallback_groups += flight.stats.fallback_groups;
                    stats.fallback_draws += flight.stats.fallback_draws;
                    stats.arena_bytes += flight.stats.arena_bytes;
                    stats.sa_dedup_hits += flight.stats.sa_dedup_hits;
                    stats.sa_dedup_bytes += flight.stats.sa_dedup_bytes;
                    stats.window_dedup_hits += flight.stats.window_dedup_hits;
                    stats.window_dedup_bytes += flight.stats.window_dedup_bytes;
                    stats.depth_dedup_hits += flight.stats.depth_dedup_hits;
                    stats.depth_dedup_bytes += flight.stats.depth_dedup_bytes;
                    stats.depth_unused_pixels += flight.stats.depth_unused_pixels;
                    stats.depth_unused_passes += flight.stats.depth_unused_passes;
                    stats.colour_store_unread_pixels += flight.stats.colour_store_unread_pixels;
                    stats.colour_store_unread_passes += flight.stats.colour_store_unread_passes;
                    stats.binds.add(flight.stats.binds);
                    scene_stats.set(stats);
                    if let Some(target) = scene.target.as_ref() {
                        let mut slot = LiveColour::new(TargetSurface::from(target));
                        slot.gpu = flight.colour_ref;
                        if flight.planned.adopt_colour {
                            slot.adopted_from = live_source;
                        }
                        live.push(slot);
                        ranges.push((target.data_addr, target_bytes(target)));
                    }
                    flights.borrow_mut().push((flight_index, flight));
                    // This pass's depth store is the later
                    // write over any colour image it overlaps,
                    // its own included: none of them is the
                    // surface a later pass composes onto or
                    // samples.
                    {
                        let mut standing: Vec<bool> =
                            live.iter().map(|slot| slot.standing).collect();
                        let keep =
                            (index >= final_index).then(|| live.len() - 1);
                        mark_depth_store_superseded(
                            &ranges,
                            &mut standing,
                            scene,
                            crate::gpu_state::zls_on(),
                            keep,
                        );
                        for (slot, standing) in live.iter_mut().zip(standing) {
                            slot.standing = standing;
                        }
                    }
                    // Submit now, not at the chain's end: the
                    // GPU runs this pass while the CPU plans
                    // and records the next. Queue order keeps
                    // every cross-pass barrier edge, and the
                    // fence still waits at drain.
                    if let Err(error) =
                        flush_flights(device, &mut flights.borrow_mut())
                    {
                        // A failed submit may never signal its
                        // fence, so draining could wait forever:
                        // dropping the flights idles the device
                        // through their resources instead, before
                        // anything they name is recycled.
                        flights.borrow_mut().clear();
                        self.recycle_live(&mut live);
                        self.invalidate_chain(scenes);
                        return Err(error);
                    }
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
