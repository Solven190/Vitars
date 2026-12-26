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

/// One buffer binding a draw names: its set and
/// binding numbers, the arena offset and range it
/// binds, and its descriptor type.
#[derive(Clone, Copy)]
pub(super) struct Binding {
    pub(super) set: u32,
    pub(super) binding: u32,
    pub(super) offset: u64,
    pub(super) range: u64,
    pub(super) ty: vk::DescriptorType,
}

/// One binding's place in a group's shape: set,
/// binding and descriptor type, without the offset
/// and range each draw spells its own.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct BindingShape {
    pub(super) set: u32,
    pub(super) binding: u32,
    pub(super) ty: i32,
}

/// A candidate group's identity: pipeline, destination
/// need, and the ordered binding shape with its length.
/// Offsets and ranges differ a draw and ride the dynamic
/// offsets; the shape is what one shared set can spell.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct GroupKey {
    pub(super) pipeline: usize,
    pub(super) needs_dest: bool,
    pub(super) shape: [BindingShape; 5],
    pub(super) shape_len: usize,
}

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
pub(super) struct OrderedBindings {
    pub(super) bindings: [Binding; 5],
    pub(super) count: usize,
}

impl OrderedBindings {
    /// The bindings the count names, in order.
    pub(super) fn as_slice(&self) -> &[Binding] {
        &self.bindings[..self.count]
    }
}

pub(super) fn ordered(draw: &DrawBinding) -> OrderedBindings {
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
pub(super) fn texture_set_hash(draw: &DrawBinding) -> u64 {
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
