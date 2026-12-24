//! Descriptor sets for one scene, planned before allocation.
//!
//! A draw used to own four sets, so a chain allocated and
//! wrote over a thousand sets a frame for buffer bindings
//! that differ only in arena offset. Where the device
//! carries dynamic buffer descriptors, draws of one group
//! now share its sets 0, 1 and 3: the shared descriptor
//! names the arena at offset zero with the group's largest
//! range for that binding, and each draw binds its own
//! offsets dynamically. A memory window's range varies per
//! draw, but its header bounds every access to the draw's
//! own block, so the larger shared range only has to stay
//! inside the buffer: the arena buffer grows a tail pad
//! for it. Groups form by pipeline, destination need and
//! binding shape, and are judged one by one: a group whose
//! pad passes the cap, or whose layouts are not dynamic,
//! splits a set a draw while its neighbours keep sharing.
//! Texture sets deduplicate within the scene by their
//! exact contents and sampler split, in either mode.

use super::*;

/// Largest arena tail pad a shared range may ask for.
const PAD_CAP: u64 = 1 << 20;

/// One draw's binding shape, borrowed from its plan and
/// pipeline.
pub(super) struct DrawBinding<'a> {
    pub(super) pipeline: usize,
    /// The pipeline's buffer layouts are dynamic types.
    pub(super) dynamic: bool,
    /// Fragment and vertex sampler counts: set 2's layout
    /// stage split, which deduplication must respect.
    pub(super) samplers: (usize, usize),
    pub(super) uniforms: &'a [(u32, u32, u64, u64, vk::DescriptorType)],
    pub(super) textures: &'a [(u32, usize, vk::Sampler)],
    pub(super) needs_dest: bool,
}

/// One group of draws sharing sets 0, 1 and 3: a judged
/// group's draws where it shares, one draw where its
/// group fell back.
pub(super) struct SetGroup {
    pub(super) pipeline: usize,
    pub(super) needs_dest: bool,
    /// `(set, binding, descriptor offset, range, type)` in
    /// dynamic-offset order: set, then binding.
    pub(super) bindings: Vec<Binding>,
}

/// The scene's draw descriptor sets, exact for pool
/// accounting: groups, deduplicated texture sets, per-draw
/// dynamic offsets, and the counts allocation and writes
/// will spend. Conversion and seed sets are the caller's.
pub(super) struct SceneSetPlan {
    pub(super) groups: Vec<SetGroup>,
    pub(super) draw_group: Vec<usize>,
    /// Representative draw of each texture set.
    pub(super) texture_sets: Vec<usize>,
    pub(super) draw_texture_set: Vec<usize>,
    /// Dynamic offsets a draw binds, in binding order;
    /// empty where its layouts are not dynamic.
    pub(super) offsets: Vec<([u32; 5], usize)>,
    /// Descriptor counts by pool slot: uniform, storage,
    /// sampled image, sampler, input attachment, dynamic
    /// uniform, dynamic storage. Destination bindings are
    /// included; conversion and seed are not.
    pub(super) descriptors: [u32; 7],
    pub(super) sets: u32,
    pub(super) writes: u32,
    pub(super) arena_pad: u64,
    /// Candidate groups that split a set a draw, and the
    /// draws in them: the fallback's frequency and cost,
    /// counted for the timing line.
    pub(super) fallback_groups: u32,
    pub(super) fallback_draws: u32,
}

/// Set-plan buffers kept for reuse: the plan's lists and
/// the planning maps return cleared, so a steady scene
/// allocates none of them. Bucket and binding lists
/// pool beside their owners.
#[derive(Default)]
pub(super) struct SetPlanSpares {
    texture_buckets: HashMap<u64, Vec<usize>>,
    bucket_pool: Vec<Vec<usize>>,
    group_index: HashMap<GroupKey, usize>,
    ordered: Vec<([Binding; 5], usize)>,
    candidates: Vec<SetGroup>,
    candidate_state: Vec<Candidate>,
    groups: Vec<SetGroup>,
    binding_pool: Vec<Vec<Binding>>,
    draw_group: Vec<usize>,
    texture_sets: Vec<usize>,
    draw_texture_set: Vec<usize>,
    offsets: Vec<([u32; 5], usize)>,
}

impl SetPlanSpares {
    /// Take back a submitted scene's set plan, cleared
    /// for the next scene. The larger allocation stands
    /// where a spare already holds one.
    pub(super) fn absorb(&mut self, plan: SceneSetPlan) {
        let SceneSetPlan {
            mut groups,
            draw_group,
            texture_sets,
            draw_texture_set,
            offsets,
            ..
        } = plan;
        for group in &mut groups {
            let mut bindings = std::mem::take(&mut group.bindings);
            bindings.clear();
            self.binding_pool.push(bindings);
        }
        groups.clear();
        if groups.capacity() >= self.groups.capacity() {
            self.groups = groups;
        }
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

/// Clear `list` into `spare`, keeping the larger
/// allocation.
pub(super) fn recycle<T>(spare: &mut Vec<T>, mut list: Vec<T>) {
    list.clear();
    if list.capacity() >= spare.capacity() {
        *spare = list;
    }
}

fn dynamic_type(ty: vk::DescriptorType, dynamic: bool) -> vk::DescriptorType {
    match (ty, dynamic) {
        (vk::DescriptorType::UNIFORM_BUFFER, true) => vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC,
        (vk::DescriptorType::STORAGE_BUFFER, true) => vk::DescriptorType::STORAGE_BUFFER_DYNAMIC,
        _ => ty,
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

type Binding = (u32, u32, u64, u64, vk::DescriptorType);

/// A candidate group's identity: pipeline, destination
/// need, and the ordered binding shape, `(set, binding,
/// type)` a binding with the shape's length. Offsets and
/// ranges differ a draw and ride the dynamic offsets; the
/// shape is what one shared set can spell.
type GroupKey = (usize, bool, [(u32, u32, i32); 5], usize);

/// One candidate group under judgement: its shared
/// ranges' worst arena overhang, its draw count, whether
/// it splits a set a draw, and its emitted group slot
/// once a draw has claimed it.
#[derive(Clone, Copy)]
struct Candidate {
    pad: u64,
    draws: u32,
    fallback: bool,
    slot: usize,
}

fn group_key(draw: &DrawBinding, bindings: &[Binding]) -> GroupKey {
    let mut shape = [(0, 0, 0); 5];
    for (slot, &(set, binding, _, _, ty)) in shape.iter_mut().zip(bindings) {
        *slot = (set, binding, ty.as_raw());
    }
    (draw.pipeline, draw.needs_dest, shape, bindings.len())
}

/// A draw's buffer bindings in dynamic-offset order, in a
/// fixed array: planning a scene allocates none a draw.
fn ordered(draw: &DrawBinding) -> ([Binding; 5], usize) {
    let mut bindings = [(0, 0, 0, 0, vk::DescriptorType::UNIFORM_BUFFER); 5];
    let count = draw.uniforms.len().min(5);
    for (slot, &(set, binding, offset, range, ty)) in bindings.iter_mut().zip(draw.uniforms) {
        *slot = (set, binding, offset, range, dynamic_type(ty, draw.dynamic));
    }
    bindings[..count].sort_by_key(|&(set, binding, ..)| (set, binding));
    (bindings, count)
}

/// A hash of exactly what texture-set deduplication
/// compares: the sampler split and each texture binding's
/// binding number, texture index and sampler handle.
fn texture_set_hash(draw: &DrawBinding) -> u64 {
    use ash::vk::Handle as _;
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    draw.samplers.hash(&mut hasher);
    draw.textures.len().hash(&mut hasher);
    for &(binding, texture, sampler) in draw.textures {
        (binding, texture, sampler.as_raw()).hash(&mut hasher);
    }
    hasher.finish()
}

pub(super) fn plan_scene_sets(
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
    let mut texture_sets = std::mem::take(&mut spares.texture_sets);
    texture_sets.clear();
    let mut texture_buckets = std::mem::take(&mut spares.texture_buckets);
    texture_buckets.clear();
    let mut draw_texture_set = std::mem::take(&mut spares.draw_texture_set);
    draw_texture_set.clear();
    draw_texture_set.reserve(draws.len());
    for (index, draw) in draws.iter().enumerate() {
        let hash = texture_set_hash(draw);
        let found = texture_buckets.get(&hash).and_then(|bucket| {
            bucket.iter().copied().find(|&slot| {
                let rep = &draws[texture_sets[slot]];
                rep.samplers == draw.samplers && rep.textures == draw.textures
            })
        });
        draw_texture_set.push(match found {
            Some(slot) => slot,
            None => {
                texture_sets.push(index);
                let slot = texture_sets.len() - 1;
                if let std::collections::hash_map::Entry::Vacant(entry) =
                    texture_buckets.entry(hash)
                {
                    let bucket = spares.bucket_pool.pop().unwrap_or_default();
                    entry.insert(bucket);
                }
                texture_buckets
                    .get_mut(&hash)
                    .expect("bucket inserted")
                    .push(slot);
                slot
            }
        });
    }

    // Each draw's bindings in dynamic-offset order, once:
    // the shared grouping, the pad, the offsets and the
    // fallback all read the same ordering.
    let mut ordered_draws = std::mem::take(&mut spares.ordered);
    ordered_draws.clear();
    ordered_draws.extend(draws.iter().map(ordered));

    // Candidate groups by pipeline, destination need and
    // binding shape, indexed instead of rescanned for
    // every draw; candidate order is first-appearance.
    // A group shares its sets where every draw's layouts
    // are dynamic and its pad fits the cap; a group that
    // fails either splits a set a draw, alone.
    let mut candidates = std::mem::take(&mut spares.candidates);
    candidates.clear();
    let mut candidate_state = std::mem::take(&mut spares.candidate_state);
    candidate_state.clear();
    let mut groups = std::mem::take(&mut spares.groups);
    groups.clear();
    let mut draw_group = std::mem::take(&mut spares.draw_group);
    draw_group.clear();
    draw_group.reserve(draws.len());
    let mut group_index = std::mem::take(&mut spares.group_index);
    group_index.clear();
    for (draw, (bindings, count)) in draws.iter().zip(&ordered_draws) {
        let bindings = &bindings[..*count];
        let key = group_key(draw, bindings);
        let slot = match group_index.get(&key) {
            Some(&slot) => slot,
            None => {
                let mut held = spares.bindings();
                held.extend(
                    bindings
                        .iter()
                        .map(|&(set, binding, _, range, ty)| (set, binding, 0, range, ty)),
                );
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
                group_index.insert(key, slot);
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
            held.3 = held.3.max(new.3);
        }
        draw_group.push(slot);
    }
    group_index.clear();
    spares.group_index = group_index;
    // The pad judged a group: the shared range at a draw's
    // offset must stay in the buffer, so the group's tail
    // pad is its draws' worst overhang. Shape order aligns
    // a draw's bindings with the group's one for one.
    for ((bindings, count), &slot) in ordered_draws.iter().zip(&draw_group) {
        if candidate_state[slot].fallback {
            continue;
        }
        let pad = bindings[..*count]
            .iter()
            .zip(&candidates[slot].bindings)
            .map(|(&(_, _, offset, _, _), held)| {
                offset.saturating_add(held.3).saturating_sub(arena_len)
            })
            .max()
            .unwrap_or(0);
        let state = &mut candidate_state[slot];
        state.pad = state.pad.max(pad);
    }
    let mut arena_pad = 0u64;
    let mut fallback_groups = 0u32;
    let mut fallback_draws = 0u32;
    for state in &mut candidate_state {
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
    // Final groups in draw order: a sharing group emitted
    // at its first draw with its candidate bindings whole,
    // a fallen group a set a draw naming exact offsets
    // and binding zero dynamically. An all-sharing scene
    // and an all-fallback scene plan exactly as before.
    let mut offsets = std::mem::take(&mut spares.offsets);
    offsets.clear();
    offsets.reserve(draws.len());
    for (index, (draw, (bindings, count))) in draws.iter().zip(&ordered_draws).enumerate() {
        let bindings = &bindings[..*count];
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
            offsets.push(([0; 5], if draw.dynamic { *count } else { 0 }));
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
            for (slot, &(_, _, offset, _, _)) in dynamic.iter_mut().zip(bindings) {
                *slot = offset as u32;
            }
            offsets.push((dynamic, *count));
        }
    }
    // Candidate shells return cleared; a fallen group's
    // binding list pools, a sharing group's moved whole
    // into the plan and returns with it.
    for candidate in &mut candidates {
        let mut bindings = std::mem::take(&mut candidate.bindings);
        if bindings.capacity() > 0 {
            bindings.clear();
            spares.binding_pool.push(bindings);
        }
    }
    candidates.clear();
    spares.candidates = candidates;
    candidate_state.clear();
    spares.candidate_state = candidate_state;
    // Planning maps and the ordered list return cleared
    // with their capacities; bucket lists pool.
    for (_, mut bucket) in texture_buckets.drain() {
        bucket.clear();
        spares.bucket_pool.push(bucket);
    }
    spares.texture_buckets = texture_buckets;
    ordered_draws.clear();
    spares.ordered = ordered_draws;

    let mut descriptors = [0u32; 7];
    let mut writes = 0u32;
    for group in &groups {
        for &(_, _, _, _, ty) in &group.bindings {
            descriptors[pool_slot(ty)] += 1;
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

#[cfg(test)]
mod tests {
    use super::*;

    fn draw<'a>(
        pipeline: usize,
        dynamic: bool,
        uniforms: &'a [(u32, u32, u64, u64, vk::DescriptorType)],
        textures: &'a [(u32, usize, vk::Sampler)],
    ) -> DrawBinding<'a> {
        DrawBinding {
            pipeline,
            dynamic,
            samplers: (textures.len(), 0),
            uniforms,
            textures,
            needs_dest: false,
        }
    }

    #[test]
    fn shared_groups_offsets_and_counts() {
        // Uniforms arrive SA, SA, window, depth; dynamic
        // offsets must order set 0, set 1, set 3 by binding.
        let uniform = vk::DescriptorType::UNIFORM_BUFFER;
        let storage = vk::DescriptorType::STORAGE_BUFFER;
        let first = [
            (0, 0, 256, 64, uniform),
            (1, 0, 512, 32, uniform),
            (1, 1, 1024, 100, storage),
            (3, 0, 2048, 112, uniform),
        ];
        let second = [
            (0, 0, 4096, 64, uniform),
            (1, 0, 4352, 32, uniform),
            (1, 1, 4608, 300, storage),
            (3, 0, 8192, 112, uniform),
        ];
        let sampler = vk::Sampler::null();
        let textures = [(0, 7, sampler)];
        let draws = [
            draw(3, true, &first, &textures),
            draw(3, true, &second, &textures),
            draw(3, true, &second, &[]),
        ];
        let plan = plan_scene_sets(&draws, false, 8200, &mut SetPlanSpares::default());
        assert_eq!(plan.groups.len(), 1);
        // Scene-max window range, descriptor at zero.
        assert_eq!(plan.groups[0].bindings[2].2, 0);
        assert_eq!(plan.groups[0].bindings[2].3, 300);
        assert_eq!(plan.offsets[0], ([256, 512, 1024, 2048, 0], 4));
        // The last depth block overhangs the arena end.
        assert_eq!(plan.arena_pad, 104);
        // One group of three sets, two texture sets.
        assert_eq!(plan.sets, 5);
        // Dynamic uniform x3, dynamic storage, one sampled
        // image and sampler from the deduplicated set.
        assert_eq!(plan.descriptors, [0, 0, 1, 1, 0, 3, 1]);
        assert_eq!(plan.writes, 4 + 2);
        assert_eq!(plan.draw_texture_set, [0, 0, 1]);
        assert_eq!((plan.fallback_groups, plan.fallback_draws), (0, 0));
    }

    #[test]
    fn pad_and_non_dynamic_fall_back() {
        let uniform = vk::DescriptorType::UNIFORM_BUFFER;
        let arena = PAD_CAP + 8192;
        let small = [
            (1, 1, arena - 16, 16, uniform),
            (3, 0, arena - 128, 112, uniform),
        ];
        let huge = [
            (1, 1, 512, PAD_CAP + 4096, uniform),
            (3, 0, 256, 112, uniform),
        ];
        let plan = plan_scene_sets(
            &[draw(1, true, &huge, &[]), draw(1, true, &small, &[])],
            false,
            arena,
            &mut SetPlanSpares::default(),
        );
        // The small block at the arena end, bound at the
        // huge shared range, overhangs past the pad cap.
        assert_eq!(plan.arena_pad, 0);
        assert_eq!(plan.groups.len(), 2);
        assert_eq!(plan.offsets[0].1, 2);
        assert_eq!(plan.descriptors[5], 4);
        assert_eq!((plan.fallback_groups, plan.fallback_draws), (1, 2));

        let plan = plan_scene_sets(&[draw(1, false, &small, &[])], false, arena, &mut SetPlanSpares::default());
        assert_eq!(plan.offsets[0].1, 0);
        assert_eq!(plan.descriptors, [2, 0, 0, 0, 0, 0, 0]);
        assert_eq!((plan.fallback_groups, plan.fallback_draws), (1, 1));
    }

    #[test]
    fn texture_split_and_dest_count() {
        let uniform = vk::DescriptorType::UNIFORM_BUFFER;
        let uniforms = [(3, 0, 0, 112, uniform)];
        let sampler = vk::Sampler::null();
        let textures = [(0, 1, sampler), (2, 2, sampler)];
        let mut a = draw(1, true, &uniforms, &textures);
        a.samplers = (2, 0);
        a.needs_dest = true;
        let mut b = draw(2, true, &uniforms, &textures);
        b.samplers = (1, 1);
        b.needs_dest = true;
        // Same contents, different stage split: two sets.
        // Destination input attachments count per group.
        let plan = plan_scene_sets(&[a, b], true, 4096, &mut SetPlanSpares::default());
        assert_eq!(plan.texture_sets.len(), 2);
        assert_eq!(plan.descriptors[4], 2);
        assert_eq!(plan.sets, 2 * 3 + 2);
    }

    #[test]
    fn interleaved_draws_keep_first_match_order() {
        // Pipelines and texture sets interleaved: groups
        // and representatives stay in first-appearance
        // order, and every repeat lands on its first match,
        // as the linear scans left them.
        let uniform = vk::DescriptorType::UNIFORM_BUFFER;
        let uniforms = [(3, 0, 0, 112, uniform)];
        let sampler = vk::Sampler::null();
        let a = [(0, 1, sampler)];
        let b = [(0, 2, sampler)];
        let c = [(0, 3, sampler)];
        let draws = [
            draw(10, true, &uniforms, &a),
            draw(20, true, &uniforms, &b),
            draw(10, true, &uniforms, &c),
            draw(30, true, &uniforms, &a),
            draw(20, true, &uniforms, &b),
            draw(10, true, &uniforms, &a),
        ];
        let plan = plan_scene_sets(&draws, false, 4096, &mut SetPlanSpares::default());
        assert_eq!(
            plan.groups.iter().map(|g| g.pipeline).collect::<Vec<_>>(),
            [10, 20, 30]
        );
        assert_eq!(plan.draw_group, [0, 1, 0, 2, 1, 0]);
        assert_eq!(plan.texture_sets, [0, 1, 2]);
        assert_eq!(plan.draw_texture_set, [0, 1, 2, 0, 1, 0]);
    }

    #[test]
    fn mixed_dest_and_shape_group_within_one_pipeline() {
        // One pipeline whose draws alternate destination
        // need: two shared groups, not a set a draw.
        let uniform = vk::DescriptorType::UNIFORM_BUFFER;
        let a = [(3, 0, 0, 112, uniform)];
        let b = [(3, 0, 4096, 112, uniform)];
        let mut draws = [
            draw(7, true, &a, &[]),
            draw(7, true, &b, &[]),
            draw(7, true, &b, &[]),
            draw(7, true, &a, &[]),
        ];
        draws[1].needs_dest = true;
        draws[3].needs_dest = true;
        let plan = plan_scene_sets(&draws, false, 8192, &mut SetPlanSpares::default());
        assert_eq!(plan.groups.len(), 2);
        assert_eq!(plan.draw_group, [0, 1, 0, 1]);
        assert!(!plan.groups[0].needs_dest && plan.groups[1].needs_dest);
        assert_eq!(plan.offsets[1], ([4096, 0, 0, 0, 0], 1));
        assert_eq!(plan.sets, 2 * 3 + 1);
        // One dynamic uniform a group, one destination
        // sampled image on the group that reads it.
        assert_eq!(plan.descriptors, [0, 0, 1, 0, 0, 2, 0]);
        assert_eq!(plan.writes, 3);
        assert_eq!((plan.fallback_groups, plan.fallback_draws), (0, 0));

        // The same pipeline spelling two binding shapes
        // groups by shape the same way.
        let wide = [(1, 0, 0, 32, uniform), (3, 0, 256, 112, uniform)];
        let draws = [
            draw(7, true, &a, &[]),
            draw(7, true, &wide, &[]),
            draw(7, true, &a, &[]),
            draw(7, true, &wide, &[]),
        ];
        let plan = plan_scene_sets(&draws, false, 8192, &mut SetPlanSpares::default());
        assert_eq!(plan.groups.len(), 2);
        assert_eq!(plan.draw_group, [0, 1, 0, 1]);
        assert_eq!(plan.groups[1].bindings.len(), 2);
    }

    #[test]
    fn pad_overflow_group_falls_back_alone() {
        // The first pipeline's shared range overhangs past
        // the pad cap; it alone splits a set a draw while
        // the sibling pipeline stays grouped, pad and all.
        let uniform = vk::DescriptorType::UNIFORM_BUFFER;
        let arena = PAD_CAP + 8192;
        let huge = [
            (1, 1, 512, PAD_CAP + 4096, uniform),
            (3, 0, 256, 112, uniform),
        ];
        let small = [
            (1, 1, arena - 16, 16, uniform),
            (3, 0, arena - 128, 112, uniform),
        ];
        let sibling_a = [(3, 0, 4096, 112, uniform)];
        let sibling_b = [(3, 0, arena - 64, 112, uniform)];
        let draws = [
            draw(1, true, &huge, &[]),
            draw(2, true, &sibling_a, &[]),
            draw(1, true, &small, &[]),
            draw(2, true, &sibling_b, &[]),
        ];
        let plan = plan_scene_sets(&draws, false, arena, &mut SetPlanSpares::default());
        assert_eq!(plan.groups.len(), 3);
        assert_eq!(plan.draw_group, [0, 1, 2, 1]);
        // The sibling's own overhang is the scene pad.
        assert_eq!(plan.arena_pad, 48);
        // Fallback draws name exact offsets in their sets
        // and bind zero dynamically; the sibling binds its
        // offsets against the shared set at zero.
        assert_eq!(plan.groups[0].bindings[0].2, 512);
        assert_eq!(plan.offsets[0], ([0; 5], 2));
        assert_eq!(plan.groups[1].bindings[0].2, 0);
        assert_eq!(plan.offsets[3], ([(arena - 64) as u32, 0, 0, 0, 0], 1));
        assert_eq!(plan.sets, 3 * 3 + 1);
        assert_eq!(plan.descriptors[5], 5);
        assert_eq!((plan.fallback_groups, plan.fallback_draws), (1, 2));
    }

    #[test]
    fn non_dynamic_group_does_not_unshare_the_scene() {
        // A pipeline without dynamic layouts splits a set
        // a draw; the dynamic sibling still shares.
        let uniform = vk::DescriptorType::UNIFORM_BUFFER;
        let a = [(3, 0, 0, 112, uniform)];
        let b = [(3, 0, 4096, 112, uniform)];
        let draws = [
            draw(1, false, &a, &[]),
            draw(2, true, &a, &[]),
            draw(1, false, &b, &[]),
            draw(2, true, &b, &[]),
        ];
        let plan = plan_scene_sets(&draws, false, 8192, &mut SetPlanSpares::default());
        assert_eq!(plan.groups.len(), 3);
        assert_eq!(plan.draw_group, [0, 1, 2, 1]);
        assert_eq!(plan.offsets[0].1, 0);
        assert_eq!(plan.offsets[3], ([4096, 0, 0, 0, 0], 1));
        // Two plain uniforms, one dynamic.
        assert_eq!(plan.descriptors, [2, 0, 0, 0, 0, 1, 0]);
        assert_eq!((plan.fallback_groups, plan.fallback_draws), (1, 2));
    }

    /// Synthetic thousand-draw mixed scene: eight
    /// pipelines alternating destination need, four
    /// bindings a draw. Prints planning time and the
    /// plan's sets and writes a scene.
    #[test]
    #[ignore = "bench: run explicitly with --ignored"]
    fn bench_plan_mixed_thousand_draws() {
        let uniform = vk::DescriptorType::UNIFORM_BUFFER;
        let storage = vk::DescriptorType::STORAGE_BUFFER;
        let blocks: Vec<[(u32, u32, u64, u64, vk::DescriptorType); 4]> = (0..1000u64)
            .map(|index| {
                let base = index * 256;
                [
                    (0, 0, base, 64, uniform),
                    (1, 0, base + 64, 32, uniform),
                    (1, 1, base + 96, 100 + index % 7 * 16, storage),
                    (3, 0, base + 128, 112, uniform),
                ]
            })
            .collect();
        let draws: Vec<DrawBinding> = blocks
            .iter()
            .enumerate()
            .map(|(index, uniforms)| DrawBinding {
                pipeline: index % 8,
                dynamic: true,
                samplers: (0, 0),
                uniforms,
                textures: &[],
                needs_dest: index / 8 % 2 == 0,
            })
            .collect();
        let arena = 1000 * 256 + 4096;
        let mut spares = SetPlanSpares::default();
        let mut groups = 0usize;
        let mut sets = 0u32;
        let mut writes = 0u32;
        for _ in 0..50 {
            let plan = plan_scene_sets(&draws, false, arena, &mut spares);
            groups = plan.groups.len();
            sets = plan.sets;
            writes = plan.writes;
            spares.absorb(plan);
        }
        let started = std::time::Instant::now();
        let rounds = 2000;
        let mut checksum = 0usize;
        for _ in 0..rounds {
            let plan = plan_scene_sets(&draws, false, arena, &mut spares);
            checksum += std::hint::black_box(plan.draw_group.len());
            spares.absorb(plan);
        }
        let per_plan = started.elapsed().as_nanos() as f64 / f64::from(rounds);
        println!(
            "plan mixed 1000 draws: {per_plan:.0} ns/plan, {groups} groups, \
             {sets} sets, {writes} writes (checksum {checksum})"
        );
    }

    #[test]
    fn spares_recycle_the_plan_buffers_cleared() {
        // A submitted plan hands its lists back cleared
        // in their own allocations, and the planning maps
        // keep their capacities, so the next scene
        // refills instead of allocating.
        let uniform = vk::DescriptorType::UNIFORM_BUFFER;
        let uniforms = [(3, 0, 0, 112, uniform)];
        let sampler = vk::Sampler::null();
        let textures = [(0, 1, sampler)];
        let draws = [
            draw(10, true, &uniforms, &textures),
            draw(20, true, &uniforms, &[]),
        ];
        let mut spares = SetPlanSpares::default();
        let plan = plan_scene_sets(&draws, false, 4096, &mut spares);
        assert_eq!(plan.sets, 2 * 3 + 2);
        let offsets_ptr = plan.offsets.as_ptr();
        let groups_ptr = plan.groups.as_ptr();
        assert!(spares.texture_buckets.capacity() > 0);
        assert!(spares.group_index.capacity() > 0);
        spares.absorb(plan);
        assert!(spares.offsets.is_empty() && spares.groups.is_empty());
        assert_eq!(spares.binding_pool.len(), 2);
        let plan = plan_scene_sets(&draws, false, 4096, &mut spares);
        assert_eq!(plan.sets, 2 * 3 + 2);
        assert_eq!(plan.offsets.as_ptr(), offsets_ptr);
        assert_eq!(plan.groups.as_ptr(), groups_ptr);
        assert_eq!(plan.draw_group, [0, 1]);
    }
}
