//! Gathering every descriptor set layout a scene
//! binds, in layout order. The pooled allocation,
//! reuse and rewind, the set lists and the write
//! batch live in `super::descriptor_scene`
//! (the restructure's tenth slice); gathering the
//! layouts stays here, naming the planned scene
//! and the auxiliary families in bind order.
//! Recorded split of `scene.rs` (the restructure's
//! ownership and chain slice, `docs/vulkan-restructure.md`,
//! gate 3).

use super::VulkanError;
use super::descriptor_plan::SceneSetPlan;
use super::descriptor_scene::SceneSets;
use super::descriptor_scene::scene_set_lists;
use super::descriptors::take_cleared;
use super::scene_plan::ColourStart;
use super::scene_plan::SeedPlan;
use super::scene_plan_scene::PlannedScene;
use super::scene_plan_texture::ColourSamplePlan;
use super::scene_renderer::GxmSceneRenderer;
use super::scene_resources::SceneResources;
use super::scene_resources::SubmitSpares;
use ash::vk;

impl GxmSceneRenderer {
    pub(crate) fn allocate_scene_sets(
        &mut self,
        d: &ash::Device,
        planned: &PlannedScene,
        set_plan: &SceneSetPlan,
        gpu_seed: Option<(usize, vk::Framebuffer)>,
        seed_pipeline: Option<usize>,
        res: &mut SceneResources,
        spares: &mut SubmitSpares,
    ) -> Result<SceneSets, VulkanError> {
        // Every descriptor set the scene binds, allocated in
        // one call and written in one update. Layout order:
        // sets 0, 1 and 3 a group, one a deduplicated
        // texture set, one a conversion, one the seed.
        let mut alloc_update_time = std::time::Duration::ZERO;
        let alloc_started = std::time::Instant::now();
        let convert_count = planned
            .textures
            .iter()
            .filter(|texture| {
                texture.depth_sample.is_some()
                    || matches!(
                        texture.colour_sample,
                        Some(
                            ColourSamplePlan::Shader { .. }
                                | ColourSamplePlan::SelfWindow { .. }
                                | ColourSamplePlan::Byte {
                                    decode: Some(_),
                                    ..
                                }
                        )
                    )
            })
            .count();
        let mut layouts = take_cleared(&mut spares.layouts);
        layouts.reserve(set_plan.sets as usize + convert_count + 1);
        for group in &set_plan.groups {
            let held = &self.state.pipeline.pipelines[group.pipeline].layouts;
            layouts.extend_from_slice(&[held[0], held[1], held[3]]);
        }
        for &rep in &set_plan.texture_sets {
            layouts.push(self.state.pipeline.pipelines[planned.draws[rep].pipeline].layouts[2]);
        }
        for texture in &planned.textures {
            if let Some(sample) = &texture.depth_sample {
                layouts.push(self.state.depth_converts[sample.convert].set_layout);
            } else if let Some(
                ColourSamplePlan::Shader { convert, .. }
                | ColourSamplePlan::SelfWindow { convert, .. },
            ) = &texture.colour_sample
            {
                layouts.push(self.state.colour_converts[*convert].set_layout);
            } else if let Some(ColourSamplePlan::Byte {
                decode: Some(decode),
                ..
            }) = &texture.colour_sample
            {
                layouts.push(self.state.guest_decodes[decode.pipeline].set_layout);
            }
        }
        for texture in &planned.textures {
            if let Some(ColourSamplePlan::Byte { patch, .. }) = &texture.colour_sample {
                for group in patch {
                    layouts.push(self.state.plane_patches[group.pipeline].set_layout);
                }
            }
        }
        // Guest encode sets, one a part a byte
        // conversion or the seed decode encodes: the
        // scratch as storage, the writer sampled.
        for texture in &planned.textures {
            if let Some(ColourSamplePlan::Byte { encodes, .. }) = &texture.colour_sample {
                for pipeline in encodes.iter().flatten() {
                    layouts.push(self.state.guest_encodes[*pipeline].set_layout);
                }
            }
        }
        if let ColourStart::LoadSeed(SeedPlan::Decode { copies, .. }) = &planned.start {
            for spec in copies.iter().filter_map(|copy| copy.encode) {
                let index = self
                    .state
                    .guest_encodes
                    .iter()
                    .position(|held| held.spec == spec)
                    .expect("seed encode probed at chain start");
                layouts.push(self.state.guest_encodes[index].set_layout);
            }
        }
        if let Some((index, _)) = gpu_seed {
            layouts.push(match &planned.start {
                ColourStart::LoadSeed(SeedPlan::Decode { .. }) => {
                    self.state.guest_decodes[index].set_layout
                }
                _ => self.state.colour_converts[index].set_layout,
            });
        }
        if let Some(index) = seed_pipeline {
            layouts.push(self.state.seed_pipelines[index].set_layout);
        }
        if let Some(index) = planned.expand {
            layouts.push(self.state.expands[index].set_layout);
        }
        // The pooled pool's held sets serve again
        // where this scene spells their layouts in
        // their order; a different spelling rewinds
        // the pool and allocates its own.
        let (sets, sets_reused) = res.descriptors.allocate(d, &layouts)?;
        let mut group_sets = take_cleared(&mut spares.group_sets);
        let mut texture_sets = take_cleared(&mut spares.texture_sets);
        let mut draw_sets = take_cleared(&mut spares.draw_sets);
        scene_set_lists(
            &sets,
            set_plan,
            &mut group_sets,
            &mut texture_sets,
            &mut draw_sets,
        );
        alloc_update_time += alloc_started.elapsed();
        Ok(SceneSets {
            layouts,
            sets,
            sets_reused,
            group_sets,
            texture_sets,
            draw_sets,
            convert_count,
            alloc_time: alloc_update_time,
        })
    }
}
