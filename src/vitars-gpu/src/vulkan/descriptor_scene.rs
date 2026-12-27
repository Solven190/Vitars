//! One scene's descriptor sets whole: the pooled
//! pool they allocate from and rewind in, the set
//! lists recording binds by, and every descriptor
//! write spelled whole and updated in one call.
//! Recorded split of `descriptors.rs` (the
//! restructure's tenth slice,
//! `docs/vulkan-restructure.md`, gate 3) so each
//! file stays inside its budget; the old renderer
//! gathers a scene's layouts in bind order and
//! builds its infos, which name the planned scene,
//! and calls everything here, so allocation order,
//! reuse, write order and counts are exactly what
//! they were before the move.

use ash::vk;

use super::VulkanError;
use super::descriptor_plan::{SceneSetPlan, TextureBind};
use super::descriptors::{
    allocate_descriptor_sets, create_descriptor_pool, destroy_descriptor_pool,
    update_descriptor_sets,
};

/// One scene resources set's descriptor pool and
/// the sets it holds: allocated from the pool for
/// `held_layouts`, kept with the pooled resources,
/// so a later scene spelling the same layouts in
/// the same order binds these again instead of
/// resetting the pool and allocating its sets
/// whole. Their contents are rewritten whole
/// before every bind, so nothing a previous scene
/// named is read through them. The pool is not
/// reset at recycle: a different spelling resets
/// it at its own allocation, after the fence of
/// the scene that last bound the held sets was
/// waited before the resources recycled, so
/// nothing submitted still names them or the pool.
#[derive(Default)]
pub(crate) struct SceneDescriptorPool {
    pool: vk::DescriptorPool,
    held_sets: Vec<vk::DescriptorSet>,
    held_layouts: Vec<vk::DescriptorSetLayout>,
}

impl SceneDescriptorPool {
    /// No pool yet: the resources stand empty until
    /// creation sizes one whole.
    pub(crate) fn empty() -> Self {
        Self::default()
    }

    /// Create the pool sized by the scene needs'
    /// descriptor counts and sets, as the resources
    /// are created whole.
    pub(crate) fn create(
        &mut self,
        device: &ash::Device,
        descriptors: [u32; 7],
        sets: u32,
    ) -> Result<(), VulkanError> {
        self.pool = create_descriptor_pool(device, descriptors, sets)?;
        Ok(())
    }

    /// The sets a scene binds for `layouts`, in
    /// layout order, and how many the pool already
    /// held: allocation was the submit split's heavy
    /// family, a driver call a scene for sets a
    /// steady chain respells whole. A different
    /// spelling resets the pool - freeing the held
    /// sets, the rewind - and allocates its own,
    /// which then hold for the next scene of that
    /// spelling. An empty spelling leaves the held
    /// sets standing and allocates none.
    pub(crate) fn allocate(
        &mut self,
        device: &ash::Device,
        layouts: &[vk::DescriptorSetLayout],
    ) -> Result<(Vec<vk::DescriptorSet>, u64), VulkanError> {
        if layouts.is_empty() {
            return Ok((Vec::new(), 0));
        }
        if self.held_layouts == layouts && self.held_sets.len() == layouts.len() {
            let reused = layouts.len() as u64;
            return Ok((std::mem::take(&mut self.held_sets), reused));
        }
        if !self.held_sets.is_empty() {
            // SAFETY: the fence of the scene that
            // last bound the held sets was waited
            // before these resources recycled, so
            // nothing submitted still names them or
            // the pool.
            unsafe {
                device.reset_descriptor_pool(self.pool, vk::DescriptorPoolResetFlags::empty())
            }?;
            self.held_sets.clear();
            self.held_layouts.clear();
        }
        let allocated = allocate_descriptor_sets(device, self.pool, layouts)?;
        self.held_layouts.clear();
        self.held_layouts.extend_from_slice(layouts);
        Ok((allocated, 0))
    }

    /// Hold a recorded scene's sets with its
    /// resources for the next scene of the same
    /// spelling; an empty spelling left the held
    /// sets standing at allocation and holds
    /// nothing here.
    pub(crate) fn hold(&mut self, sets: Vec<vk::DescriptorSet>) {
        if !sets.is_empty() {
            self.held_sets = sets;
        }
    }

    /// Sets held for reuse, as the allocation
    /// discipline leaves them.
    #[cfg(test)]
    pub(crate) fn held(&self) -> usize {
        self.held_sets.len()
    }

    /// Destroy the pool whole. The owner idled or
    /// fence-waited whatever named its sets, in
    /// the order the resources destroy.
    pub(crate) fn destroy(&self, device: &ash::Device) {
        destroy_descriptor_pool(device, self.pool);
    }
}

/// One scene's allocated descriptor sets and the
/// lists naming them, with the conversion count
/// and the allocation time the submit split
/// records.
pub(crate) struct SceneSets {
    pub(crate) layouts: Vec<vk::DescriptorSetLayout>,
    pub(crate) sets: Vec<vk::DescriptorSet>,
    pub(crate) sets_reused: u64,
    pub(crate) group_sets: Vec<[vk::DescriptorSet; 3]>,
    pub(crate) texture_sets: Vec<vk::DescriptorSet>,
    pub(crate) draw_sets: Vec<[vk::DescriptorSet; 4]>,
    pub(crate) convert_count: usize,
    pub(crate) alloc_time: std::time::Duration,
}

/// The set lists recording binds by, sliced from
/// the allocated sets in layout order: sets 0, 1
/// and 3 a group, one a deduplicated texture set,
/// and each draw's four sets by its group and
/// texture set. The lists stand cleared by the
/// caller's spares and refill here.
pub(crate) fn scene_set_lists(
    sets: &[vk::DescriptorSet],
    set_plan: &SceneSetPlan,
    group_sets: &mut Vec<[vk::DescriptorSet; 3]>,
    texture_sets: &mut Vec<vk::DescriptorSet>,
    draw_sets: &mut Vec<[vk::DescriptorSet; 4]>,
) {
    group_sets.extend(
        sets.chunks_exact(3)
            .take(set_plan.groups.len())
            .map(|sets| [sets[0], sets[1], sets[2]]),
    );
    texture_sets.extend_from_slice(&sets[set_plan.groups.len() * 3..set_plan.sets as usize]);
    draw_sets.extend(
        set_plan
            .draw_group
            .iter()
            .enumerate()
            .map(|(index, &group)| {
                let group = group_sets[group];
                [
                    group[0],
                    group[1],
                    texture_sets[set_plan.draw_texture_set[index]],
                    group[2],
                ]
            }),
    );
}

/// Every descriptor write the scene's sets take,
/// spelled whole in bind order: group buffers and
/// the destination binding, texture image and
/// sampler pairs, then conversion, patch, decode,
/// seed and expand writes. The infos the writes
/// borrow stand whole before this spells, so no
/// reallocation moves what a write names.
#[allow(clippy::too_many_arguments)]
pub(crate) fn scene_set_writes<'a>(
    dest_input: bool,
    draw_textures: impl Fn(usize) -> &'a [TextureBind],
    set_plan: &SceneSetPlan,
    group_sets: &[[vk::DescriptorSet; 3]],
    texture_sets: &[vk::DescriptorSet],
    buffer_infos: &'a [vk::DescriptorBufferInfo],
    image_infos: &'a [vk::DescriptorImageInfo],
    dest_info: &'a vk::DescriptorImageInfo,
    convert_writes: &[(vk::DescriptorSet, u32, usize)],
    convert_infos: &'a [vk::DescriptorImageInfo],
    patch_writes: &[(vk::DescriptorSet, u32, vk::DescriptorType, usize)],
    decode_writes: &[(vk::DescriptorSet, usize)],
    seed_set: Option<(usize, vk::DescriptorSet)>,
    seed_info: &'a vk::DescriptorImageInfo,
    expand_set: Option<(usize, vk::DescriptorSet, vk::Framebuffer)>,
    expand_info: &'a vk::DescriptorImageInfo,
) -> Vec<vk::WriteDescriptorSet<'a>> {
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
        for binding in &group.bindings {
            // Group sets are 0, 1 and 3 in that order.
            let slot = if binding.set == 3 {
                2
            } else {
                binding.set as usize
            };
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(sets[slot])
                    .dst_binding(binding.binding)
                    .descriptor_type(binding.ty)
                    .buffer_info(std::slice::from_ref(&buffer_infos[buffer_at])),
            );
            buffer_at += 1;
        }
        if group.needs_dest {
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(sets[2])
                    .dst_binding(1)
                    .descriptor_type(if dest_input {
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
        for held in draw_textures(rep) {
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(*set)
                    .dst_binding(held.binding)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .image_info(std::slice::from_ref(&image_infos[image_at])),
            );
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(*set)
                    .dst_binding(held.binding + 1)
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
    writes
}

/// Spell the scene's descriptor writes whole and
/// update them in one call, returning the write
/// count and the time spent, for the submit split.
#[allow(clippy::too_many_arguments)]
pub(crate) fn write_scene_sets<'a>(
    device: &ash::Device,
    dest_input: bool,
    draw_textures: impl Fn(usize) -> &'a [TextureBind],
    set_plan: &SceneSetPlan,
    group_sets: &[[vk::DescriptorSet; 3]],
    texture_sets: &[vk::DescriptorSet],
    buffer_infos: &'a [vk::DescriptorBufferInfo],
    image_infos: &'a [vk::DescriptorImageInfo],
    dest_info: &'a vk::DescriptorImageInfo,
    convert_writes: &[(vk::DescriptorSet, u32, usize)],
    convert_infos: &'a [vk::DescriptorImageInfo],
    patch_writes: &[(vk::DescriptorSet, u32, vk::DescriptorType, usize)],
    decode_writes: &[(vk::DescriptorSet, usize)],
    seed_set: Option<(usize, vk::DescriptorSet)>,
    seed_info: &'a vk::DescriptorImageInfo,
    expand_set: Option<(usize, vk::DescriptorSet, vk::Framebuffer)>,
    expand_info: &'a vk::DescriptorImageInfo,
) -> (usize, std::time::Duration) {
    let writes_started = std::time::Instant::now();
    let writes = scene_set_writes(
        dest_input,
        draw_textures,
        set_plan,
        group_sets,
        texture_sets,
        buffer_infos,
        image_infos,
        dest_info,
        convert_writes,
        convert_infos,
        patch_writes,
        decode_writes,
        seed_set,
        seed_info,
        expand_set,
        expand_info,
    );
    update_descriptor_sets(device, &writes);
    (writes.len(), writes_started.elapsed())
}
