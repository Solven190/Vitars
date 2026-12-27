//! Descriptor set planning for one scene, before
//! allocation: how draws group for shared sets, the
//! pad judgement a sharing group answers, and the
//! scene's sets planned whole. Recorded split of
//! `descriptors.rs` (the restructure's tenth slice,
//! `docs/vulkan-restructure.md`, gate 3) so each file
//! stays inside its budget; the old renderer calls
//! everything here, so grouping, pad, counts and
//! fallback are exactly what they were before the
//! move, spelled once instead of across the old
//! grouping, pad and sets files.
//!
//! A draw used to own four sets, so a chain allocated
//! and wrote over a thousand sets a frame for buffer
//! bindings that differ only in arena offset. Where
//! the device carries dynamic buffer descriptors,
//! draws of one group now share its sets 0, 1 and 3:
//! the shared descriptor names the arena at offset
//! zero with the group's largest range for that
//! binding, and each draw binds its own offsets
//! dynamically. A memory window's range varies per
//! draw, but its header bounds every access to the
//! draw's own block, so the larger shared range only
//! has to stay inside the buffer: the arena buffer
//! grows a tail pad for it. Groups form by pipeline,
//! destination need and binding shape, and are judged
//! one by one: a group whose pad passes the cap, or
//! whose layouts are not dynamic, splits a set a draw
//! while its neighbours keep sharing. Texture sets
//! deduplicate within the scene by their exact
//! contents and sampler split, in either mode.

use ash::vk;

use super::descriptors::{recycle, recycle_map, take_cleared, take_cleared_map};
use super::draw_sync::DynamicOffsets;

/// One sampled image a planned draw binds in set 2:
/// its binding, the planned texture index and the
/// sampler. The sampler binding follows the image
/// binding. The old renderer spells it
/// `PlannedTextureBind` through an alias, so planned
/// draws name it unchanged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TextureBind {
    pub(crate) binding: u32,
    pub(crate) texture: usize,
    pub(crate) sampler: vk::Sampler,
}

pub(crate) fn dynamic_type(ty: vk::DescriptorType, dynamic: bool) -> vk::DescriptorType {
    match (ty, dynamic) {
        (vk::DescriptorType::UNIFORM_BUFFER, true) => vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC,
        (vk::DescriptorType::STORAGE_BUFFER, true) => vk::DescriptorType::STORAGE_BUFFER_DYNAMIC,
        _ => ty,
    }
}

/// One buffer binding a draw names: its set and
/// binding numbers, the arena offset and range it
/// binds, and its descriptor type.
#[derive(Clone, Copy)]
pub(crate) struct Binding {
    pub(crate) set: u32,
    pub(crate) binding: u32,
    pub(crate) offset: u64,
    pub(crate) range: u64,
    pub(crate) ty: vk::DescriptorType,
}

/// One binding's place in a group's shape: set,
/// binding and descriptor type, without the offset
/// and range each draw spells its own.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct BindingShape {
    pub(crate) set: u32,
    pub(crate) binding: u32,
    pub(crate) ty: i32,
}

/// A candidate group's identity: pipeline, destination
/// need, and the ordered binding shape with its length.
/// Offsets and ranges differ a draw and ride the dynamic
/// offsets; the shape is what one shared set can spell.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct GroupKey {
    pub(crate) pipeline: usize,
    pub(crate) needs_dest: bool,
    pub(crate) shape: [BindingShape; 5],
    pub(crate) shape_len: usize,
}

/// One candidate group under judgement: its shared
/// ranges' worst arena overhang, its draw count, whether
/// it splits a set a draw, and its emitted group slot
/// once a draw has claimed it.
#[derive(Clone, Copy)]
pub(crate) struct Candidate {
    pub(crate) pad: u64,
    pub(crate) draws: u32,
    pub(crate) fallback: bool,
    pub(crate) slot: usize,
}

pub(crate) fn group_key(draw: &DrawBinding, bindings: &[Binding]) -> GroupKey {
    let mut shape = [BindingShape {
        set: 0,
        binding: 0,
        ty: 0,
    }; 5];
    for (slot, binding) in shape.iter_mut().zip(bindings) {
        *slot = BindingShape {
            set: binding.set,
            binding: binding.binding,
            ty: binding.ty.as_raw(),
        };
    }
    GroupKey {
        pipeline: draw.pipeline,
        needs_dest: draw.needs_dest,
        shape,
        shape_len: bindings.len(),
    }
}

/// A draw's buffer bindings in dynamic-offset order, in a
/// fixed array with their count: planning a scene
/// allocates none a draw.
#[derive(Clone, Copy)]
pub(crate) struct OrderedBindings {
    pub(crate) bindings: [Binding; 5],
    pub(crate) count: usize,
}

impl OrderedBindings {
    /// The bindings the count names, in order.
    pub(crate) fn as_slice(&self) -> &[Binding] {
        &self.bindings[..self.count]
    }
}

pub(crate) fn ordered(draw: &DrawBinding) -> OrderedBindings {
    let mut bindings = [Binding {
        set: 0,
        binding: 0,
        offset: 0,
        range: 0,
        ty: vk::DescriptorType::UNIFORM_BUFFER,
    }; 5];
    let count = draw.uniforms.len().min(5);
    for (slot, binding) in bindings.iter_mut().zip(draw.uniforms) {
        *slot = Binding {
            ty: dynamic_type(binding.ty, draw.dynamic),
            ..*binding
        };
    }
    bindings[..count].sort_by_key(|binding| (binding.set, binding.binding));
    OrderedBindings { bindings, count }
}

/// A hash of exactly what texture-set deduplication
/// compares: the sampler split and each texture binding's
/// binding number, texture index and sampler handle.
/// Fx-mixed, as the bucket map it probes is: planning
/// hashes it once a draw, and the exact compare still
/// decides a collision.
pub(crate) fn texture_set_hash(draw: &DrawBinding) -> u64 {
    use ash::vk::Handle as _;
    use std::hash::{Hash, Hasher};
    let mut hasher = vitars_platform::fasthash::FxHasher::default();
    draw.samplers.hash(&mut hasher);
    draw.textures.len().hash(&mut hasher);
    for held in draw.textures {
        (held.binding, held.texture, held.sampler.as_raw()).hash(&mut hasher);
    }
    hasher.finish()
}

/// Largest arena tail pad a shared range may ask for.
pub(crate) const PAD_CAP: u64 = 1 << 20;

/// Judge every candidate group's pad against the cap,
/// marking the groups that fall back, and return the
/// scene's arena pad with the fallback group and draw
/// counts the timing line names.
pub(crate) fn judge_group_pads(
    ordered_draws: &[OrderedBindings],
    draw_group: &[usize],
    candidates: &[SetGroup],
    candidate_state: &mut [Candidate],
    arena_len: u64,
) -> (u64, u32, u32) {
    // The pad judged a group: the shared range at a draw's
    // offset must stay in the buffer, so the group's tail
    // pad is its draws' worst overhang. Shape order aligns
    // a draw's bindings with the group's one for one.
    for (ordered, &slot) in ordered_draws.iter().zip(draw_group) {
        if candidate_state[slot].fallback {
            continue;
        }
        let pad = ordered
            .as_slice()
            .iter()
            .zip(&candidates[slot].bindings)
            .map(|(binding, held)| {
                binding
                    .offset
                    .saturating_add(held.range)
                    .saturating_sub(arena_len)
            })
            .max()
            .unwrap_or(0);
        let state = &mut candidate_state[slot];
        state.pad = state.pad.max(pad);
    }
    let mut arena_pad = 0u64;
    let mut fallback_groups = 0u32;
    let mut fallback_draws = 0u32;
    for state in candidate_state.iter_mut() {
        if state.pad > PAD_CAP {
            state.fallback = true;
        }
        if state.fallback {
            fallback_groups += 1;
            fallback_draws += state.draws;
        } else {
            arena_pad = arena_pad.max(state.pad);
        }
    }
    (arena_pad, fallback_groups, fallback_draws)
}

/// One draw's binding shape, borrowed from its plan and
/// pipeline.
pub(crate) struct DrawBinding<'a> {
    pub(crate) pipeline: usize,
    /// The pipeline's buffer layouts are dynamic types.
    pub(crate) dynamic: bool,
    /// Fragment and vertex sampler counts: set 2's layout
    /// stage split, which deduplication must respect.
    pub(crate) samplers: (usize, usize),
    pub(crate) uniforms: &'a [Binding],
    pub(crate) textures: &'a [TextureBind],
    pub(crate) needs_dest: bool,
}

/// One group of draws sharing sets 0, 1 and 3: a judged
/// group's draws where it shares, one draw where its
/// group fell back.
pub(crate) struct SetGroup {
    pub(crate) pipeline: usize,
    pub(crate) needs_dest: bool,
    /// Bindings in dynamic-offset order: set, then
    /// binding.
    pub(crate) bindings: Vec<Binding>,
}

/// The scene's draw descriptor sets, exact for pool
/// accounting: groups, deduplicated texture sets, per-draw
/// dynamic offsets, and the counts allocation and writes
/// will spend. Conversion and seed sets are the caller's.
pub(crate) struct SceneSetPlan {
    pub(crate) groups: Vec<SetGroup>,
    pub(crate) draw_group: Vec<usize>,
    /// Representative draw of each texture set.
    pub(crate) texture_sets: Vec<usize>,
    pub(crate) draw_texture_set: Vec<usize>,
    /// Dynamic offsets a draw binds, in binding order;
    /// empty where its layouts are not dynamic.
    pub(crate) offsets: Vec<DynamicOffsets>,
    /// Descriptor counts by pool slot: uniform, storage,
    /// sampled image, sampler, input attachment, dynamic
    /// uniform, dynamic storage. Destination bindings are
    /// included; conversion and seed are not.
    pub(crate) descriptors: [u32; 7],
    pub(crate) sets: u32,
    pub(crate) writes: u32,
    pub(crate) arena_pad: u64,
    /// Candidate groups that split a set a draw, and the
    /// draws in them: the fallback's frequency and cost,
    /// counted for the timing line.
    pub(crate) fallback_groups: u32,
    pub(crate) fallback_draws: u32,
}

/// Set-plan buffers kept for reuse: the plan's lists and
/// the planning maps return cleared, so a steady scene
/// allocates none of them. Bucket and binding lists
/// pool beside their owners.
#[derive(Default)]
pub(crate) struct SetPlanSpares {
    pub(crate) texture_buckets: vitars_platform::fasthash::FxHashMap<u64, Vec<usize>>,
    pub(crate) bucket_pool: Vec<Vec<usize>>,
    pub(crate) group_index: vitars_platform::fasthash::FxHashMap<GroupKey, usize>,
    pub(crate) ordered: Vec<OrderedBindings>,
    pub(crate) candidates: Vec<SetGroup>,
    pub(crate) candidate_state: Vec<Candidate>,
    pub(crate) groups: Vec<SetGroup>,
    pub(crate) binding_pool: Vec<Vec<Binding>>,
    pub(crate) draw_group: Vec<usize>,
    pub(crate) texture_sets: Vec<usize>,
    pub(crate) draw_texture_set: Vec<usize>,
    pub(crate) offsets: Vec<DynamicOffsets>,
}

impl SetPlanSpares {
    /// Take back a submitted scene's set plan, cleared
    /// for the next scene. The larger allocation stands
    /// where a spare already holds one.
    pub(crate) fn absorb(&mut self, plan: SceneSetPlan) {
        let SceneSetPlan {
            mut groups,
            draw_group,
            texture_sets,
            draw_texture_set,
            offsets,
            ..
        } = plan;
        for group in &mut groups {
            let bindings = take_cleared(&mut group.bindings);
            self.binding_pool.push(bindings);
        }
        recycle(&mut self.groups, groups);
        recycle(&mut self.draw_group, draw_group);
        recycle(&mut self.texture_sets, texture_sets);
        recycle(&mut self.draw_texture_set, draw_texture_set);
        recycle(&mut self.offsets, offsets);
    }

    fn bindings(&mut self) -> Vec<Binding> {
        let mut bindings = self.binding_pool.pop().unwrap_or_default();
        bindings.clear();
        bindings
    }
}

fn pool_slot(ty: vk::DescriptorType) -> usize {
    match ty {
        vk::DescriptorType::STORAGE_BUFFER => 1,
        vk::DescriptorType::SAMPLED_IMAGE => 2,
        vk::DescriptorType::SAMPLER => 3,
        vk::DescriptorType::INPUT_ATTACHMENT => 4,
        vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC => 5,
        vk::DescriptorType::STORAGE_BUFFER_DYNAMIC => 6,
        _ => 0,
    }
}

pub(crate) fn plan_scene_sets(
    draws: &[DrawBinding],
    dest_input: bool,
    arena_len: u64,
    spares: &mut SetPlanSpares,
) -> SceneSetPlan {
    // Texture sets deduplicate by sampler split and exact
    // contents: an identically defined layout is what makes
    // one set bindable under another pipeline. Bucketed by
    // a hash of exactly those fields, representatives in
    // insertion order, so the first exact match is the one
    // the linear scan found and a collision only compares.
    let mut texture_sets = take_cleared(&mut spares.texture_sets);
    let mut texture_buckets = take_cleared_map(&mut spares.texture_buckets);
    let mut draw_texture_set = take_cleared(&mut spares.draw_texture_set);
    draw_texture_set.reserve(draws.len());
    for (index, draw) in draws.iter().enumerate() {
        // One entry probe a draw: a repeat finds its
        // representative in the bucket it opens, a
        // first spelling places through that same
        // entry, never re-hashing the bucket hash.
        let hash = texture_set_hash(draw);
        let slot = match texture_buckets.entry(hash) {
            std::collections::hash_map::Entry::Occupied(mut entry) => {
                let found = entry.get().iter().copied().find(|&slot| {
                    let rep = &draws[texture_sets[slot]];
                    rep.samplers == draw.samplers && rep.textures == draw.textures
                });
                match found {
                    Some(slot) => slot,
                    None => {
                        texture_sets.push(index);
                        let slot = texture_sets.len() - 1;
                        entry.get_mut().push(slot);
                        slot
                    }
                }
            }
            std::collections::hash_map::Entry::Vacant(entry) => {
                texture_sets.push(index);
                let slot = texture_sets.len() - 1;
                let mut bucket = spares.bucket_pool.pop().unwrap_or_default();
                bucket.push(slot);
                entry.insert(bucket);
                slot
            }
        };
        draw_texture_set.push(slot);
    }

    // Each draw's bindings in dynamic-offset order, once:
    // the shared grouping, the pad, the offsets and the
    // fallback all read the same ordering.
    let mut ordered_draws = take_cleared(&mut spares.ordered);
    ordered_draws.extend(draws.iter().map(ordered));

    // Candidate groups by pipeline, destination need and
    // binding shape, indexed instead of rescanned for
    // every draw; candidate order is first-appearance.
    // A group shares its sets where every draw's layouts
    // are dynamic and its pad fits the cap; a group that
    // fails either splits a set a draw, alone.
    let mut candidates = take_cleared(&mut spares.candidates);
    let mut candidate_state = take_cleared(&mut spares.candidate_state);
    let mut groups = take_cleared(&mut spares.groups);
    let mut draw_group = take_cleared(&mut spares.draw_group);
    draw_group.reserve(draws.len());
    let mut group_index = take_cleared_map(&mut spares.group_index);
    for (draw, ordered) in draws.iter().zip(&ordered_draws) {
        let bindings = ordered.as_slice();
        let key = group_key(draw, bindings);
        // One entry probe a draw, as the texture
        // buckets above: a first group places through
        // the entry its probe opened.
        let slot = match group_index.entry(key) {
            std::collections::hash_map::Entry::Occupied(entry) => *entry.get(),
            std::collections::hash_map::Entry::Vacant(entry) => {
                let mut held = spares.bindings();
                held.extend(bindings.iter().map(|binding| Binding {
                    offset: 0,
                    ..*binding
                }));
                candidates.push(SetGroup {
                    pipeline: draw.pipeline,
                    needs_dest: draw.needs_dest,
                    bindings: held,
                });
                candidate_state.push(Candidate {
                    pad: 0,
                    draws: 0,
                    fallback: false,
                    slot: usize::MAX,
                });
                let slot = candidates.len() - 1;
                entry.insert(slot);
                slot
            }
        };
        // A draw whose layouts are not dynamic, or whose
        // bindings outrun the dynamic-offset array, refuses
        // sharing for its whole group: one shared set
        // cannot spell its descriptors.
        let state = &mut candidate_state[slot];
        state.draws += 1;
        state.fallback |= !(draw.dynamic && draw.uniforms.len() <= 5);
        for (held, new) in candidates[slot].bindings.iter_mut().zip(bindings) {
            held.range = held.range.max(new.range);
        }
        draw_group.push(slot);
    }
    recycle_map(&mut spares.group_index, group_index);
    let (arena_pad, fallback_groups, fallback_draws) = judge_group_pads(
        &ordered_draws,
        &draw_group,
        &candidates,
        &mut candidate_state,
        arena_len,
    );
    // Final groups in draw order: a sharing group emitted
    // at its first draw with its candidate bindings whole,
    // a fallen group a set a draw naming exact offsets
    // and binding zero dynamically. An all-sharing scene
    // and an all-fallback scene plan exactly as before.
    let mut offsets = take_cleared(&mut spares.offsets);
    offsets.reserve(draws.len());
    for (index, (draw, ordered)) in draws.iter().zip(&ordered_draws).enumerate() {
        let bindings = ordered.as_slice();
        let candidate = draw_group[index];
        if candidate_state[candidate].fallback {
            let mut held = spares.bindings();
            held.extend_from_slice(bindings);
            groups.push(SetGroup {
                pipeline: draw.pipeline,
                needs_dest: draw.needs_dest,
                bindings: held,
            });
            draw_group[index] = groups.len() - 1;
            offsets.push(DynamicOffsets {
                values: [0; 5],
                count: if draw.dynamic { ordered.count } else { 0 },
            });
        } else {
            if candidate_state[candidate].slot == usize::MAX {
                let held = std::mem::take(&mut candidates[candidate].bindings);
                groups.push(SetGroup {
                    pipeline: draw.pipeline,
                    needs_dest: draw.needs_dest,
                    bindings: held,
                });
                candidate_state[candidate].slot = groups.len() - 1;
            }
            draw_group[index] = candidate_state[candidate].slot;
            let mut dynamic = [0u32; 5];
            for (slot, binding) in dynamic.iter_mut().zip(bindings) {
                *slot = binding.offset as u32;
            }
            offsets.push(DynamicOffsets {
                values: dynamic,
                count: ordered.count,
            });
        }
    }
    // Candidate shells return cleared; a fallen group's
    // binding list pools, a sharing group's moved whole
    // into the plan and returns with it.
    for candidate in &mut candidates {
        let bindings = take_cleared(&mut candidate.bindings);
        if bindings.capacity() > 0 {
            spares.binding_pool.push(bindings);
        }
    }
    recycle(&mut spares.candidates, candidates);
    recycle(&mut spares.candidate_state, candidate_state);
    // Planning maps and the ordered list return cleared
    // with their capacities; bucket lists pool.
    for (_, mut bucket) in texture_buckets.drain() {
        bucket.clear();
        spares.bucket_pool.push(bucket);
    }
    recycle_map(&mut spares.texture_buckets, texture_buckets);
    recycle(&mut spares.ordered, ordered_draws);

    let mut descriptors = [0u32; 7];
    let mut writes = 0u32;
    for group in &groups {
        for binding in &group.bindings {
            descriptors[pool_slot(binding.ty)] += 1;
            writes += 1;
        }
        if group.needs_dest {
            descriptors[if dest_input { 4 } else { 2 }] += 1;
            writes += 1;
        }
    }
    for &rep in &texture_sets {
        let count = draws[rep].textures.len() as u32;
        descriptors[2] += count;
        descriptors[3] += count;
        writes += count * 2;
    }
    SceneSetPlan {
        sets: groups.len() as u32 * 3 + texture_sets.len() as u32,
        groups,
        draw_group,
        texture_sets,
        draw_texture_set,
        offsets,
        descriptors,
        writes,
        arena_pad,
        fallback_groups,
        fallback_draws,
    }
}
