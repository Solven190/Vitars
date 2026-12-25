//! Submitting a planned scene and finishing a submitted one.

use super::*;


impl GxmSceneRenderer {
    /// Create the scene's resources, record uploads and draws,
    /// and submit without waiting: the caller decides when the
    /// fence is waited, so a chain's independent passes overlap
    /// the CPU planning of the next instead of stalling on
    /// every pass's readback in turn.
    pub(super) fn submit_scene(
        &mut self,
        device: &Device,
        planned: PlannedScene,
    ) -> Result<InFlight, VulkanError> {
        let mut spares = std::mem::take(&mut self.state.submit_spares);
        let (needs_dest, render_pass, resume_pass) =
            self.scene_render_passes(device, &planned)?;
        let d = device.handle().clone();
        let mut staged = StagedDepthImage {
            device: d.clone(),
            image: None,
        };
        let mut staged_colour = StagedColourImage {
            device: d.clone(),
            image: None,
        };
        let set_plan_started = std::time::Instant::now();
        // The scene's descriptor sets planned whole: shared
        // per judged group where dynamic offsets carry
        // them, texture sets deduplicated, counts exact
        // for the pool accounting below.
        let bindings: Vec<DrawBinding> = planned
            .draws
            .iter()
            .map(|draw| {
                let cached = &self.state.pipelines[draw.pipeline];
                DrawBinding {
                    pipeline: draw.pipeline,
                    dynamic: cached.dynamic,
                    samplers: (
                        cached.key.sampler_units.len(),
                        cached.key.vertex_sampler_units.len(),
                    ),
                    uniforms: &draw.uniforms,
                    textures: &draw.textures,
                    needs_dest: draw.needs_dest,
                }
            })
            .collect();
        let mut set_spares = std::mem::take(&mut self.state.set_plan_spares);
        let set_plan = plan_scene_sets(
            &bindings,
            planned.dest_input,
            planned.arena.len() as u64,
            &mut set_spares,
        );
        let set_plan_time = set_plan_started.elapsed();
        // The fixed resources come from the pool when a set of
        // this exact shape already drew whole, and are created
        // whole otherwise; either way they are this scene's
        // alone until it recycles or drops them.
        let needs = scene_needs(&planned, render_pass, needs_dest, &set_plan);
        // Best fit: the smallest pooled set that fits, so a
        // large set stays for the scene that needs it.
        let mut res = match self
            .pooled
            .iter()
            .enumerate()
            .filter(|(_, held)| held.meta.is_some_and(|meta| meta.fits(&needs)))
            .min_by_key(|(_, held)| {
                held.meta
                    .map(|meta| meta.buffers.iter().sum::<u64>())
                    .unwrap_or(u64::MAX)
            })
            .map(|(index, _)| index)
        {
            // Remove, not swap-remove: pool order is recycle
            // order, and eviction at recycle takes the front
            // as the longest idle set.
            Some(index) => self.pooled.remove(index),
            None => {
                self.state.resources_created += 1;
                create_scene_resources(device, &planned, &needs)?
            }
        };
        let direct_colour = self.stage_retained_images(
            device,
            &d,
            &planned,
            render_pass,
            &mut res,
            &mut staged,
            &mut staged_colour,
        )?;
        let (seed_offset, arena_write_time) = write_scene_uploads(&planned, &res);
        // The readback's own size, whatever scratch the
        // byte-view conversions stage through the same
        // buffer before it: capacity is not length.
        let readback_size = planned.colour.readback_size(planned.width, planned.height);

        let attach_views = self.build_texture_images(device, &planned, &mut res, &mut spares)?;

        let (seed_pipeline, alpha_fix, gpu_seed) = self.prepare_scene_seed(
            device,
            &d,
            &planned,
            render_pass,
            direct_colour,
            &mut res,
            &staged_colour,
        )?;
        let SceneSets {
            layouts,
            sets,
            sets_reused,
            group_sets,
            texture_sets,
            draw_sets,
            convert_count,
            alloc_time: mut alloc_update_time,
        } = self.allocate_scene_sets(
            &d,
            &planned,
            &set_plan,
            gpu_seed,
            seed_pipeline,
            &mut res,
            &mut spares,
        )?;
        let SceneSetInfos {
            convert_sets,
            patch_sets,
            encode_sets,
            seed_encode_sets,
            gpu_seed_set,
            seed_set,
            expand_set,
            buffer_infos,
            image_infos,
            convert_infos,
            convert_writes,
            patch_writes,
            decode_writes,
            writes_len,
            infos_time,
        } = self.build_scene_set_infos(
            &d,
            &planned,
            &set_plan,
            &sets,
            &group_sets,
            &texture_sets,
            convert_count,
            gpu_seed,
            seed_pipeline,
            direct_colour,
            &staged_colour,
            &attach_views,
            &mut res,
            &mut spares,
        )?;
        alloc_update_time += infos_time;
        let record_started = std::time::Instant::now();
        let command_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(res.command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: command_info outlives the call.
        let command = unsafe { d.allocate_command_buffers(&command_info) }?[0];
        let begin_info = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: the command buffer was just allocated.
        unsafe { d.begin_command_buffer(command, &begin_info) }?;
        let adopted_colour = match &planned.start {
            ColourStart::LoadGpu(colour) if planned.adopt_colour => Some(*colour),
            _ => None,
        };
        let store_image = staged
            .image
            .as_ref()
            .map(|image| image.image)
            .or_else(|| {
                planned
                    .adopt_depth
                    .then(|| planned.depth_load.expect("adopted depth loads").1)
            });
        let store_colour = staged_colour
            .image
            .as_ref()
            .map(|image| (image.image, image.initialized))
            .or_else(|| adopted_colour.map(|colour| (colour.image, true)));
        let colour_attachment = if planned.raw_msaa {
            res.colour_image
        } else {
            staged_colour
                .image
                .as_ref()
                .map(|image| image.image)
                .or_else(|| adopted_colour.map(|colour| colour.image))
                .unwrap_or(res.colour_image)
        };
        let depth_attachment = staged
            .image
            .as_ref()
            .map(|image| image.image)
            .or_else(|| {
                planned
                    .adopt_depth
                    .then(|| planned.depth_load.expect("adopted depth loads").1)
            })
            .unwrap_or(res.depth_image);
        let framebuffer = if res.direct_framebuffer != vk::Framebuffer::null() {
            res.direct_framebuffer
        } else {
            res.framebuffer
        };
        let binds = self.record(
            device,
            &planned,
            &res,
            render_pass,
            framebuffer,
            colour_attachment,
            depth_attachment,
            command,
            &draw_sets,
            &set_plan.offsets,
            &convert_sets,
            &patch_sets,
            &encode_sets,
            &seed_encode_sets,
            seed_offset,
            store_image,
            store_colour,
            seed_set,
            gpu_seed_set,
            resume_pass,
            alpha_fix,
            expand_set,
        );
        // SAFETY: recording continues on the live command buffer.
        unsafe { d.end_command_buffer(command) }?;
        let record_time = record_started.elapsed();
        self.state.submit_split.set_plan += set_plan_time;
        self.state.submit_split.alloc_update += alloc_update_time;
        self.state.submit_split.arena_write += arena_write_time;
        self.state.submit_split.record += record_time;

        // Recording only: the caller submits through
        // `flush_flights` in pass order, so queue order - and
        // every barrier's cross-submission edge - is unchanged
        // whether a pass submits at once or with its batch.
        res.command = command;
        let colour_ref = staged_colour
            .image
            .as_ref()
            .map(|image| image.reference(planned.guest_format))
            .or(adopted_colour);
        debug_assert_eq!(planned.arena_bytes.total(), planned.arena.len() as u64);
        let stats = SceneStats::of(
            &planned,
            sets.len() as u64,
            sets_reused,
            writes_len as u64,
            &set_plan,
            binds,
        );
        // The submit lists are dead once recording ends:
        // they return cleared for the next scene, with
        // the set plan's own buffers.
        set_spares.absorb(set_plan);
        self.state.set_plan_spares = set_spares;
        recycle(&mut spares.attach_views, attach_views);
        recycle(&mut spares.layouts, layouts);
        recycle(&mut spares.group_sets, group_sets);
        recycle(&mut spares.texture_sets, texture_sets);
        recycle(&mut spares.draw_sets, draw_sets);
        recycle(&mut spares.convert_sets, convert_sets);
        recycle(&mut spares.patch_sets, patch_sets);
        recycle(&mut spares.encode_sets, encode_sets);
        recycle(&mut spares.seed_encode_sets, seed_encode_sets);
        recycle(&mut spares.patch_writes, patch_writes);
        recycle(&mut spares.buffer_infos, buffer_infos);
        recycle(&mut spares.image_infos, image_infos);
        recycle(&mut spares.convert_infos, convert_infos);
        recycle(&mut spares.convert_writes, convert_writes);
        recycle(&mut spares.decode_writes, decode_writes);
        self.state.submit_spares = spares;
        // The scene's sets hold with its resources for
        // the next scene of the same spelling; an empty
        // spelling left the held sets standing above.
        if !sets.is_empty() {
            res.held_sets = sets;
        }
        // Register the pass in the surface stores now, at
        // submission, in the order its finish used to: the
        // depth store stages where the next pass's load or
        // sample already finds it, and the retirements drop
        // overlapped surfaces from lookup before the next
        // pass can name them. Retired images wait in the
        // graveyard for the drain, as this submission may
        // still name them. An in-place depth load takes its
        // surface out of whichever store holds the exact
        // image and registers it back under the store key;
        // an in-place colour load likewise leaves the
        // retained store, its ownership held by the flight.
        let adopted_depth = if planned.adopt_depth {
            let (key, image, _) = planned.depth_load.expect("adopted depth loads");
            if self
                .state
                .pending_depth
                .peek(&key)
                .is_some_and(|held| held.image == image)
            {
                self.state.pending_depth.take(&key)
            } else if self
                .state
                .depth
                .peek(&key)
                .is_some_and(|held| held.image == image)
            {
                self.state.depth.take(&key)
            } else {
                None
            }
        } else {
            None
        };
        debug_assert!(!planned.adopt_depth || adopted_depth.is_some());
        let adopted_colour = register_pass(
            &mut self.state.pending_depth,
            &mut self.state.depth,
            &mut self.state.sampled_depth,
            &mut self.state.retained,
            &mut self.graveyard.depth,
            &mut self.graveyard.colour,
            PassRegistration {
                depth_store: planned.depth_store,
                depth_sample_store: planned.depth_sample_store,
                depth_payload: staged.image.take().or(adopted_depth),
                stencil_addr: planned.stencil_addr,
                depth_bytes: depth_bytes(planned.width, planned.height, planned.samples),
                depth_load: planned.depth_load.map(|(key, _, _)| key),
                colour_write: planned
                    .writes_colour
                    .then_some((planned.colour_addr, planned.colour_range)),
                adopt_colour: match &planned.start {
                    ColourStart::LoadGpu(colour) if planned.adopt_colour => {
                        Some(colour.image)
                    }
                    _ => None,
                },
            },
        );
        Ok(InFlight {
            stats,
            planned,
            res,
            staged_colour,
            adopted_colour: StagedColourImage {
                device: d.clone(),
                image: adopted_colour,
            },
            colour_ref,
            readback_size,
        })
    }

}

