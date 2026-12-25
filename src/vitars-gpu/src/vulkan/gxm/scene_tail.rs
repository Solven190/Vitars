//! The tail of a scene submission: ending the recorded
//! command buffer, the submit split's accounting, the
//! submit lists returning to their spares, and the pass
//! registering in the surface stores before the next
//! pass plans, so the flight the caller holds already
//! names what later passes compose onto and sample.

use super::*;

/// One recorded scene whole, as `submit_scene` hands it
/// over once recording ends: its plan and resources, the
/// staged surfaces it rendered into, the sets and infos
/// recording bound, the spares their lists return to,
/// and the split times the tail accounts.
pub(super) struct RecordedScene {
    pub(super) device: ash::Device,
    pub(super) planned: PlannedScene,
    pub(super) res: SceneResources,
    pub(super) staged: StagedDepthImage,
    pub(super) staged_colour: StagedColourImage,
    pub(super) adopted_colour: Option<ColourRef>,
    pub(super) command: vk::CommandBuffer,
    pub(super) binds: BindCounts,
    pub(super) sets: SceneSets,
    pub(super) infos: SceneSetInfos,
    pub(super) attach_views: Vec<Option<vk::ImageView>>,
    pub(super) spares: SubmitSpares,
    pub(super) set_spares: SetPlanSpares,
    pub(super) set_plan: SceneSetPlan,
    pub(super) set_plan_time: std::time::Duration,
    pub(super) alloc_update_time: std::time::Duration,
    pub(super) arena_write_time: std::time::Duration,
    pub(super) record_started: std::time::Instant,
    pub(super) readback_size: u64,
}

impl GxmSceneRenderer {
    pub(super) fn finish_recorded_scene(
        &mut self,
        recorded: RecordedScene,
    ) -> Result<InFlight, VulkanError> {
        let RecordedScene {
            device: d,
            planned,
            mut res,
            mut staged,
            staged_colour,
            adopted_colour,
            command,
            binds,
            sets: scene_sets,
            infos,
            attach_views,
            mut spares,
            mut set_spares,
            set_plan,
            set_plan_time,
            alloc_update_time,
            arena_write_time,
            record_started,
            readback_size,
        } = recorded;
        let SceneSets {
            layouts,
            sets,
            sets_reused,
            group_sets,
            texture_sets,
            draw_sets,
            ..
        } = scene_sets;
        let SceneSetInfos {
            convert_sets,
            patch_sets,
            encode_sets,
            seed_encode_sets,
            buffer_infos,
            image_infos,
            convert_infos,
            convert_writes,
            patch_writes,
            decode_writes,
            writes_len,
            infos_time,
            ..
        } = infos;
        let alloc_update_time = alloc_update_time + infos_time;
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
