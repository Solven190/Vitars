//! How draws group for shared descriptor sets.
//!
//! The binding shape a candidate group is keyed by, the
//! dynamic-offset ordering its draws bind in, and the
//! texture-set hash deduplication buckets by: the
//! identities `descriptor_sets` plans with, kept apart
//! from the planning itself.

use super::*;

pub(super) fn dynamic_type(ty: vk::DescriptorType, dynamic: bool) -> vk::DescriptorType {
    match (ty, dynamic) {
        (vk::DescriptorType::UNIFORM_BUFFER, true) => vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC,
        (vk::DescriptorType::STORAGE_BUFFER, true) => vk::DescriptorType::STORAGE_BUFFER_DYNAMIC,
        _ => ty,
    }
}

pub(super) type Binding = (u32, u32, u64, u64, vk::DescriptorType);

/// A candidate group's identity: pipeline, destination
/// need, and the ordered binding shape, `(set, binding,
/// type)` a binding with the shape's length. Offsets and
/// ranges differ a draw and ride the dynamic offsets; the
/// shape is what one shared set can spell.
pub(super) type GroupKey = (usize, bool, [(u32, u32, i32); 5], usize);

/// One candidate group under judgement: its shared
/// ranges' worst arena overhang, its draw count, whether
/// it splits a set a draw, and its emitted group slot
/// once a draw has claimed it.
#[derive(Clone, Copy)]
pub(super) struct Candidate {
    pub(super) pad: u64,
    pub(super) draws: u32,
    pub(super) fallback: bool,
    pub(super) slot: usize,
}

pub(super) fn group_key(draw: &DrawBinding, bindings: &[Binding]) -> GroupKey {
    let mut shape = [(0, 0, 0); 5];
    for (slot, &(set, binding, _, _, ty)) in shape.iter_mut().zip(bindings) {
        *slot = (set, binding, ty.as_raw());
    }
    (draw.pipeline, draw.needs_dest, shape, bindings.len())
}

/// A draw's buffer bindings in dynamic-offset order, in a
/// fixed array: planning a scene allocates none a draw.
pub(super) fn ordered(draw: &DrawBinding) -> ([Binding; 5], usize) {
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
pub(super) fn texture_set_hash(draw: &DrawBinding) -> u64 {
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
