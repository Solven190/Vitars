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
        let scene_sets = self.allocate_scene_sets(
            &d,
            &planned,
            &set_plan,
            gpu_seed,
            seed_pipeline,
            &mut res,
            &mut spares,
        )?;
        let infos = self.build_scene_set_infos(
            &d,
            &planned,
            &set_plan,
            &scene_sets.sets,
            &scene_sets.group_sets,
            &scene_sets.texture_sets,
            scene_sets.convert_count,
            gpu_seed,
            seed_pipeline,
            direct_colour,
            &staged_colour,
            &attach_views,
            &mut res,
            &mut spares,
        )?;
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
            &scene_sets.draw_sets,
            &set_plan.offsets,
            &infos.convert_sets,
            &infos.patch_sets,
            &infos.encode_sets,
            &infos.seed_encode_sets,
            seed_offset,
            store_image,
            store_colour,
            infos.seed_set,
            infos.gpu_seed_set,
            resume_pass,
            alpha_fix,
            infos.expand_set,
        );
        let alloc_update_time = scene_sets.alloc_time;
        self.finish_recorded_scene(RecordedScene {
            device: d,
            planned,
            res,
            staged,
            staged_colour,
            adopted_colour,
            command,
            binds,
            sets: scene_sets,
            infos,
            attach_views,
            spares,
            set_spares,
            set_plan,
            set_plan_time,
            alloc_update_time: alloc_update_time,
            arena_write_time,
            record_started,
            readback_size,
        })
    }

}

