//! Descriptor sets: the fixed set layouts every
//! pipeline binds through, the shared layout cache
//! guest and auxiliary pipelines stand on, and the
//! pooled scene sets' allocation and rewind
//! discipline. Tenth file of the renderer
//! restructure (`docs/vulkan-restructure.md`, gate
//! 3); the old renderer calls everything here, so
//! layout roles, bind order, set and write counts
//! and refusal names are exactly what they were
//! before the move, spelled once instead of across
//! the old grouping, pad and sets files, the scene
//! set allocation and writes, and the two layout
//! caches the guest and auxiliary pipelines each
//! kept. Recorded splits so each file stays inside
//! its budget: grouping, pad and set planning in
//! `descriptor_plan.rs`; the pooled scene pool, the
//! set lists and the write batch in
//! `descriptor_scene.rs`.
//!
//! Fixed set roles, defined once: set 0 the vertex
//! stage's uniforms, set 1 the fragment stage's,
//! set 2 the sampled images and samplers, set 3 the
//! depth block and the destination binding. Layouts
//! are shared by binding shape and stand whole until
//! the owner drops, so a pipeline variant creates
//! the pipeline alone and pooled sets reuse across
//! variants. Sets come from a pool scoped to the
//! scene resources that hold them and are rewound
//! only where a different spelling allocates after
//! the previous scene's fence was waited; no set is
//! freed individually, and descriptor writes batch
//! per scene into the pooled sets in one update.
//!
//! What stays in the old tree: gathering a scene's
//! layouts in bind order and building its descriptor
//! infos, which name the planned scene and the
//! auxiliary families; the auxiliary pipelines'
//! pipeline layouts, render passes and shader
//! modules, which are not descriptor work; and the
//! present quad's own layout and pool, which move
//! with `screen.rs`.

use std::collections::HashMap;

use ash::vk;

use super::VulkanError;

/// Clear `list` into `spare`, keeping the larger
/// allocation: a small scene never shrinks the next
/// large one's spare, and the spare always stands
/// empty for the next refill. The spare discipline
/// the descriptor plan and the old plan spares share,
/// spelled once here.
pub(crate) fn recycle<T>(spare: &mut Vec<T>, mut list: Vec<T>) {
    list.clear();
    if list.capacity() >= spare.capacity() {
        *spare = list;
    }
}

/// Take `spare`'s list out cleared for refill,
/// leaving the slot empty: the take half of the
/// spare discipline [`recycle`] returns under, so
/// a refill never spells take and clear apart.
pub(crate) fn take_cleared<T>(spare: &mut Vec<T>) -> Vec<T> {
    let mut list = std::mem::take(spare);
    list.clear();
    list
}

/// Take `spare`'s map out cleared for refill, as
/// [`take_cleared`] does for lists.
pub(crate) fn take_cleared_map<K, V, S: Default>(spare: &mut HashMap<K, V, S>) -> HashMap<K, V, S> {
    let mut map = std::mem::take(spare);
    map.clear();
    map
}

/// Clear `map` into `spare`, keeping the larger
/// allocation, as [`recycle`] does for lists.
pub(crate) fn recycle_map<K, V, S>(spare: &mut HashMap<K, V, S>, mut map: HashMap<K, V, S>) {
    map.clear();
    if map.capacity() >= spare.capacity() {
        *spare = map;
    }
}

/// One set layout binding: its binding number, its
/// descriptor type and the stages that read it. A
/// layout's shape is its bindings whole, in order.
pub(crate) type SetBinding = (u32, vk::DescriptorType, vk::ShaderStageFlags);

/// Descriptor layout for one set: uniform bindings
/// and sampled-image / sampler pairs exactly as the
/// linked module declares them. Empty groups still
/// get an (empty) layout, so set numbers never shift.
pub(crate) fn descriptor_layout(
    device: &ash::Device,
    bindings: &[SetBinding],
) -> Result<vk::DescriptorSetLayout, VulkanError> {
    let entries: Vec<vk::DescriptorSetLayoutBinding> = bindings
        .iter()
        .map(|(binding, ty, stages)| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(*binding)
                .descriptor_type(*ty)
                .descriptor_count(1)
                .stage_flags(*stages)
        })
        .collect();
    let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&entries);
    // SAFETY: info and its entries outlive the call.
    Ok(unsafe { device.create_descriptor_set_layout(&info, None) }?)
}

/// Descriptor set layouts by binding shape, shared
/// by every pipeline spelling that shape: the shape
/// alone decides the layout, so a variant remaking
/// it paid a driver creation for a handle its
/// sibling already held, and pooled descriptor sets
/// could never reuse across variants. Shapes are
/// bounded by the binding spellings planning makes,
/// so the cache stands whole until drop; pipeline
/// eviction destroys no layout a held set names.
/// The guest pipeline cache and the auxiliary
/// pipelines each hold one, as they each held their
/// own spelling of this cache before the move.
#[derive(Default)]
pub(crate) struct SetLayoutCache {
    layouts: Vec<(Vec<SetBinding>, vk::DescriptorSetLayout)>,
}

impl SetLayoutCache {
    /// The shared set layout for one binding shape,
    /// creating it on a miss.
    pub(crate) fn set_layout(
        &mut self,
        device: &ash::Device,
        bindings: &[SetBinding],
    ) -> Result<vk::DescriptorSetLayout, VulkanError> {
        if let Some((_, layout)) = self
            .layouts
            .iter()
            .find(|(shape, _)| shape.as_slice() == bindings)
        {
            return Ok(*layout);
        }
        let layout = descriptor_layout(device, bindings)?;
        self.layouts.push((bindings.to_vec(), layout));
        Ok(layout)
    }

    /// Layouts held, one a distinct binding shape:
    /// the count a variant that repeats a shape
    /// leaves standing.
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.layouts.len()
    }

    /// Destroy every shared layout. The owner idled
    /// the device and destroyed the pipelines naming
    /// them.
    pub(crate) fn destroy(&self, device: &ash::Device) {
        // SAFETY: as the caller's contract above;
        // every handle here was created on this
        // device.
        unsafe {
            for (_, layout) in &self.layouts {
                device.destroy_descriptor_set_layout(*layout, None);
            }
        }
    }
}

/// The guest pipeline's four fixed set layouts by
/// binding shape, and whether sets 0, 1 and 3 bind
/// buffers dynamically, so draws through the
/// pipeline can share them per scene. Dynamic
/// buffer descriptors where the device carries the
/// counts a set needs (two uniform, one storage):
/// the shader declares the same blocks, only the
/// layout type and bind offsets change.
///
/// Set 0/1: the stage's SA uniform at binding 0
/// when it has lanes, its memory window at binding
/// 1 when its program loads guest memory, uniform
/// or storage as the linked module declared it.
/// Set 2: fragment sampled-image / sampler pairs,
/// then the vertex pairs after them. Set 3: the
/// depth block at binding 0, and the destination
/// at binding 1 where the draw reads it, an input
/// attachment or a sampled image as judged.
#[allow(clippy::too_many_arguments)]
pub(crate) fn guest_set_bindings(
    max_uniform_dynamic: u32,
    max_storage_dynamic: u32,
    vsa_lanes: u32,
    fsa_lanes: u32,
    mem_windows: [Option<bool>; 2],
    sampler_units: usize,
    vertex_sampler_units: usize,
    needs_dest: bool,
    dest_input: bool,
) -> ([Vec<SetBinding>; 4], bool) {
    let dynamic = max_uniform_dynamic >= 2 && max_storage_dynamic >= 1;
    let uniform = if dynamic {
        vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC
    } else {
        vk::DescriptorType::UNIFORM_BUFFER
    };
    let vertex = vk::ShaderStageFlags::VERTEX;
    let fragment = vk::ShaderStageFlags::FRAGMENT;
    let stage_bindings = |lanes: u32, window: Option<bool>, stage| {
        let mut bindings = Vec::with_capacity(2);
        if lanes > 0 {
            bindings.push((0, uniform, stage));
        }
        if let Some(storage) = window {
            bindings.push((
                1,
                if storage {
                    if dynamic {
                        vk::DescriptorType::STORAGE_BUFFER_DYNAMIC
                    } else {
                        vk::DescriptorType::STORAGE_BUFFER
                    }
                } else {
                    uniform
                },
                stage,
            ));
        }
        bindings
    };
    let mut sampler_bindings = Vec::with_capacity((sampler_units + vertex_sampler_units) * 2);
    for i in 0..sampler_units as u32 {
        sampler_bindings.push((i * 2, vk::DescriptorType::SAMPLED_IMAGE, fragment));
        sampler_bindings.push((i * 2 + 1, vk::DescriptorType::SAMPLER, fragment));
    }
    let vertex_base = sampler_units as u32 * 2;
    for i in 0..vertex_sampler_units as u32 {
        sampler_bindings.push((
            vertex_base + i * 2,
            vk::DescriptorType::SAMPLED_IMAGE,
            vertex,
        ));
        sampler_bindings.push((vertex_base + i * 2 + 1, vk::DescriptorType::SAMPLER, vertex));
    }
    let mut depth_bindings = vec![(0, uniform, vertex | fragment)];
    if needs_dest {
        depth_bindings.push((
            1,
            if dest_input {
                vk::DescriptorType::INPUT_ATTACHMENT
            } else {
                vk::DescriptorType::SAMPLED_IMAGE
            },
            fragment,
        ));
    }
    (
        [
            stage_bindings(vsa_lanes, mem_windows[0], vertex),
            stage_bindings(fsa_lanes, mem_windows[1], fragment),
            sampler_bindings,
            depth_bindings,
        ],
        dynamic,
    )
}

/// A descriptor pool sized by descriptor counts by
/// pool slot - uniform, storage, sampled image,
/// sampler, input attachment, dynamic uniform,
/// dynamic storage, the order the set plan counts
/// in - and by sets. A slot the scene never binds
/// sizes no pool entry.
pub(crate) fn create_descriptor_pool(
    device: &ash::Device,
    descriptors: [u32; 7],
    sets: u32,
) -> Result<vk::DescriptorPool, VulkanError> {
    let pool_sizes: Vec<vk::DescriptorPoolSize> = [
        (vk::DescriptorType::UNIFORM_BUFFER, descriptors[0]),
        (vk::DescriptorType::STORAGE_BUFFER, descriptors[1]),
        (vk::DescriptorType::SAMPLED_IMAGE, descriptors[2]),
        (vk::DescriptorType::SAMPLER, descriptors[3]),
        (vk::DescriptorType::INPUT_ATTACHMENT, descriptors[4]),
        (vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC, descriptors[5]),
        (vk::DescriptorType::STORAGE_BUFFER_DYNAMIC, descriptors[6]),
    ]
    .into_iter()
    .filter(|(_, count)| *count > 0)
    .map(|(ty, count)| {
        vk::DescriptorPoolSize::default()
            .ty(ty)
            .descriptor_count(count)
    })
    .collect();
    let pool_info = vk::DescriptorPoolCreateInfo::default()
        .pool_sizes(&pool_sizes)
        .max_sets(sets);
    // SAFETY: pool_info and its sizes outlive the call.
    Ok(unsafe { device.create_descriptor_pool(&pool_info, None) }?)
}

/// Allocate sets for `layouts` from `pool` in one
/// call, in layout order. The pool holds at least
/// these sets and descriptors, as its sizing
/// judged.
pub(crate) fn allocate_descriptor_sets(
    device: &ash::Device,
    pool: vk::DescriptorPool,
    layouts: &[vk::DescriptorSetLayout],
) -> Result<Vec<vk::DescriptorSet>, VulkanError> {
    let set_info = vk::DescriptorSetAllocateInfo::default()
        .descriptor_pool(pool)
        .set_layouts(layouts);
    // SAFETY: set_info outlives the call; the pool
    // holds at least these sets and descriptors.
    Ok(unsafe { device.allocate_descriptor_sets(&set_info) }?)
}

/// Update descriptor sets in one call: the writes
/// and the infos they borrow outlive it, and the
/// sets are not in use yet. An empty batch is no
/// call, as a scene binding nothing writes nothing.
pub(crate) fn update_descriptor_sets(device: &ash::Device, writes: &[vk::WriteDescriptorSet]) {
    if !writes.is_empty() {
        // SAFETY: as the caller's contract above.
        unsafe { device.update_descriptor_sets(writes, &[]) };
    }
}

/// Destroy a descriptor pool, freeing its sets
/// whole; null is no pool. The owner idled or
/// fence-waited whatever named its sets.
pub(crate) fn destroy_descriptor_pool(device: &ash::Device, pool: vk::DescriptorPool) {
    if pool != vk::DescriptorPool::null() {
        // SAFETY: as the caller's contract above;
        // the pool was created on this device.
        unsafe { device.destroy_descriptor_pool(pool, None) };
    }
}
