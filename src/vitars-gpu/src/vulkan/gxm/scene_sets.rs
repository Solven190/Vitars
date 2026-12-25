//! Allocating every descriptor set a scene binds, in
//! layout order, reusing the pooled set's held sets
//! where the spelling repeats.

use super::*;

/// One scene's allocated descriptor sets and the lists
/// naming them, with the conversion count and the
/// allocation time the submit split records.
pub(super) struct SceneSets {
    pub(super) layouts: Vec<vk::DescriptorSetLayout>,
    pub(super) sets: Vec<vk::DescriptorSet>,
    pub(super) sets_reused: u64,
    pub(super) group_sets: Vec<[vk::DescriptorSet; 3]>,
    pub(super) texture_sets: Vec<vk::DescriptorSet>,
    pub(super) draw_sets: Vec<[vk::DescriptorSet; 4]>,
    pub(super) convert_count: usize,
    pub(super) alloc_time: std::time::Duration,
}

impl GxmSceneRenderer {
    pub(super) fn allocate_scene_sets(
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
    let mut layouts = std::mem::take(&mut spares.layouts);
    layouts.clear();
    layouts.reserve(set_plan.sets as usize + convert_count + 1);
    for group in &set_plan.groups {
        let held = &self.state.pipelines[group.pipeline].layouts;
        layouts.extend_from_slice(&[held[0], held[1], held[3]]);
    }
    for &rep in &set_plan.texture_sets {
        layouts.push(self.state.pipelines[planned.draws[rep].pipeline].layouts[2]);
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
    // The pooled set's held descriptor sets serve
    // again where this scene spells their layouts in
    // their order: allocation was the submit split's
    // heavy family, a driver call a scene for sets a
    // steady chain respells whole. A different
    // spelling resets the pool - freeing the held
    // sets - and allocates its own, which then hold
    // for the next scene of that spelling. An empty
    // spelling leaves the held sets standing.
    let mut sets_reused = 0u64;
    let sets = if layouts.is_empty() {
        Vec::new()
    } else if res.held_epoch == self.state.layout_epoch
        && res.held_layouts == layouts
        && res.held_sets.len() == layouts.len()
    {
        sets_reused = layouts.len() as u64;
        std::mem::take(&mut res.held_sets)
    } else {
        if !res.held_sets.is_empty() {
            // SAFETY: the fence of the scene that last
            // bound the held sets was waited before
            // this set recycled, so nothing submitted
            // still names them or the pool.
            unsafe {
                d.reset_descriptor_pool(
                    res.descriptor_pool,
                    vk::DescriptorPoolResetFlags::empty(),
                )
            }?;
            res.held_sets.clear();
            res.held_layouts.clear();
        }
        let set_info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(res.descriptor_pool)
            .set_layouts(&layouts);
        // SAFETY: set_info outlives the call; the pool holds
        // at least these sets and descriptors.
        let allocated = unsafe { d.allocate_descriptor_sets(&set_info) }?;
        res.held_layouts.clone_from(&layouts);
        res.held_epoch = self.state.layout_epoch;
        allocated
    };
    let mut group_sets = std::mem::take(&mut spares.group_sets);
    group_sets.clear();
    group_sets.extend(
        sets.chunks_exact(3)
            .take(set_plan.groups.len())
            .map(|sets| [sets[0], sets[1], sets[2]]),
    );
    let mut texture_sets = std::mem::take(&mut spares.texture_sets);
    texture_sets.clear();
    texture_sets
        .extend_from_slice(&sets[set_plan.groups.len() * 3..set_plan.sets as usize]);
    let mut draw_sets = std::mem::take(&mut spares.draw_sets);
    draw_sets.clear();
    draw_sets.extend(planned.draws.iter().enumerate().map(|(index, _)| {
        let group = group_sets[set_plan.draw_group[index]];
        [
            group[0],
            group[1],
            texture_sets[set_plan.draw_texture_set[index]],
            group[2],
        ]
    }));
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

/// Every descriptor write the scene's sets take, spelled
/// whole and updated in one call: group buffers and the
/// destination binding, texture image and sampler pairs,
/// then conversion, patch, decode, seed and expand
/// writes. Returns the write count and the time spent,
/// for the submit split.
#[allow(clippy::too_many_arguments)]
pub(super) fn write_scene_sets(
    d: &ash::Device,
    planned: &PlannedScene,
    set_plan: &SceneSetPlan,
    group_sets: &[[vk::DescriptorSet; 3]],
    texture_sets: &[vk::DescriptorSet],
    buffer_infos: &[vk::DescriptorBufferInfo],
    image_infos: &[vk::DescriptorImageInfo],
    dest_info: &vk::DescriptorImageInfo,
    convert_writes: &[(vk::DescriptorSet, u32, usize)],
    convert_infos: &[vk::DescriptorImageInfo],
    patch_writes: &[(vk::DescriptorSet, u32, vk::DescriptorType, usize)],
    decode_writes: &[(vk::DescriptorSet, usize)],
    seed_set: Option<(usize, vk::DescriptorSet)>,
    seed_info: &vk::DescriptorImageInfo,
    expand_set: Option<(usize, vk::DescriptorSet, vk::Framebuffer)>,
    expand_info: &vk::DescriptorImageInfo,
) -> (usize, std::time::Duration) {
    let writes_started = std::time::Instant::now();
    let mut writes: Vec<vk::WriteDescriptorSet> = Vec::with_capacity(
        set_plan.writes as usize
            + convert_writes.len()
            + patch_writes.len()
            + decode_writes.len()
            + usize::from(seed_set.is_some())
            + usize::from(expand_set.is_some()),
    );
    let mut buffer_at = 0usize;
    for (group, sets) in set_plan.groups.iter().zip(group_sets) {
        for (set, binding, _, _, ty) in &group.bindings {
            // Group sets are 0, 1 and 3 in that order.
            let slot = if *set == 3 { 2 } else { *set as usize };
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(sets[slot])
                    .dst_binding(*binding)
                    .descriptor_type(*ty)
                    .buffer_info(std::slice::from_ref(&buffer_infos[buffer_at])),
            );
            buffer_at += 1;
        }
        if group.needs_dest {
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(sets[2])
                    .dst_binding(1)
                    .descriptor_type(if planned.dest_input {
                        vk::DescriptorType::INPUT_ATTACHMENT
                    } else {
                        vk::DescriptorType::SAMPLED_IMAGE
                    })
                    .image_info(std::slice::from_ref(dest_info)),
            );
        }
    }
    let mut image_at = 0usize;
    for (&rep, set) in set_plan.texture_sets.iter().zip(texture_sets) {
        for (binding, _, _) in &planned.draws[rep].textures {
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(*set)
                    .dst_binding(*binding)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .image_info(std::slice::from_ref(&image_infos[image_at])),
            );
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(*set)
                    .dst_binding(binding + 1)
                    .descriptor_type(vk::DescriptorType::SAMPLER)
                    .image_info(std::slice::from_ref(&image_infos[image_at])),
            );
            image_at += 1;
        }
    }
    debug_assert_eq!(writes.len(), set_plan.writes as usize);
    for (set, binding, info) in convert_writes {
        writes.push(
            vk::WriteDescriptorSet::default()
                .dst_set(*set)
                .dst_binding(*binding)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .image_info(std::slice::from_ref(&convert_infos[*info])),
        );
    }
    for (set, binding, ty, info) in patch_writes {
        let write = vk::WriteDescriptorSet::default()
            .dst_set(*set)
            .dst_binding(*binding)
            .descriptor_type(*ty);
        writes.push(if *ty == vk::DescriptorType::STORAGE_BUFFER {
            write.buffer_info(std::slice::from_ref(&buffer_infos[*info]))
        } else {
            write.image_info(std::slice::from_ref(&convert_infos[*info]))
        });
    }
    for (set, info) in decode_writes {
        writes.push(
            vk::WriteDescriptorSet::default()
                .dst_set(*set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(std::slice::from_ref(&buffer_infos[*info])),
        );
    }
    if let Some((_, set)) = seed_set {
        writes.push(
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .image_info(std::slice::from_ref(seed_info)),
        );
    }
    if let Some((_, set, _)) = expand_set {
        writes.push(
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .image_info(std::slice::from_ref(expand_info)),
        );
    }
    if !writes.is_empty() {
        // SAFETY: writes and the infos they borrow outlive
        // the call, and the sets are not in use yet.
        unsafe { d.update_descriptor_sets(&writes, &[]) };
    }

    (writes.len(), writes_started.elapsed())
}
