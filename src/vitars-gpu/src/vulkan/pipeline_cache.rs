//! The pipeline cache: guest graphics pipelines by
//! canonical key, the shared SPIR-V translations and
//! layouts their variants stand on, and the driver
//! pipeline cache they compile through. Ninth file of
//! the renderer restructure
//! (`docs/vulkan-restructure.md`, gate 3); the old
//! renderer calls everything here, so what hits, what
//! compiles, what evicts and what refuses are exactly
//! what they were before the move, spelled once in the
//! new tree instead of across the old cache, key and
//! state files. Recorded splits so this file stays
//! inside its budget: the key in `pipeline_key.rs`,
//! the shared SPIR-V translations in
//! `pipeline_spirv.rs`, the persisted driver cache
//! file in `driver_cache.rs`.
//!
//! Compilation is synchronous on a miss, as it was: a
//! draw never waits on a compile that could have
//! started earlier only where planning already asked
//! for the pipeline at scene begin. Async compile and
//! pre-warming are later work measured against this
//! shape, not claimed here.
//!
//! What stays in the old tree: the auxiliary pipelines'
//! shared objects (`AuxShared`), whose set layouts are
//! descriptor work and move with `descriptors.rs`
//! next, and the plan spares a hit hands its key back
//! to, with the planned-draw types they recycle.

use std::sync::Arc;

use ash::vk;
use vitars_platform::fasthash::FxHashMap;

use super::driver_cache::DriverCacheStore;
use super::pipeline_key::PipelineKey;
use super::pipeline_spirv::{CachedSpirv, DestInput};
use super::refusal::{IneligibleReason, note_refusal, refusal_site_detail};
use super::translate::{
    ColourKind, FRONT_FACE, POLYGON_MODE, alpha_single_write_mask, blend_component,
    colour_write_mask, compare_op, cull_flags, depth_test_needed, dest_blend_factor,
    guest_blend_equations_used, guest_blend_needed, packed_stride_of, primitive_has_faces,
    primitive_topology, sample_flags, stencil_face, stencil_is_default,
};
use super::{Device, VulkanError};

/// Why a pipeline could not be served: a named refusal
/// the scene falls back whole for, or a Vulkan failure.
/// The old renderer maps it into its plan error at the
/// seam, so refusal names and counts are unchanged.
#[derive(Debug)]
pub(crate) enum PipelineError {
    Refused(IneligibleReason),
    Vulkan(VulkanError),
}

impl From<IneligibleReason> for PipelineError {
    fn from(reason: IneligibleReason) -> Self {
        Self::Refused(reason)
    }
}

impl From<VulkanError> for PipelineError {
    fn from(error: VulkanError) -> Self {
        Self::Vulkan(error)
    }
}

pub(crate) type PipelineResult<T> = Result<T, PipelineError>;

/// Every refusal logs its site, so no family can reach
/// the caller as a bare reason again.
#[track_caller]
fn refuse<T>(reason: IneligibleReason) -> PipelineResult<T> {
    let site = std::panic::Location::caller();
    note_refusal(reason, refusal_site_detail(site.file(), site.line()));
    Err(reason.into())
}

#[track_caller]
pub(crate) fn refuse_err(reason: IneligibleReason) -> IneligibleReason {
    let site = std::panic::Location::caller();
    note_refusal(reason, refusal_site_detail(site.file(), site.line()));
    reason
}

/// The state bound per draw instead of baked into a
/// pipeline, and therefore excluded from the key:
/// viewport, scissor and stencil reference.
pub(crate) const DYNAMIC_STATES: [vk::DynamicState; 3] = [
    vk::DynamicState::VIEWPORT,
    vk::DynamicState::SCISSOR,
    vk::DynamicState::STENCIL_REFERENCE,
];

/// Pipeline cache size a chain begins by evicting
/// past, and the hard size creation refuses past.
/// Eviction destroys objects in-flight submissions
/// name, so it runs only where no chain is in flight;
/// a chain crossing the soft size grows the cache
/// until the next chain begins instead of draining
/// for the cap. The hard size bounds that growth: a
/// single chain creating thousands of new pipelines
/// refuses by name, as a full cache always could.
/// Each cache evicts only its own coldest entries,
/// down to three quarters of its cap.
pub(crate) const PIPELINE_CACHE_CAP: usize = 512;
pub(crate) const PIPELINE_CACHE_HARD_CAP: usize = 4096;

/// How many of a cache's coldest entries a chain begin
/// evicts: none under the soft cap, else down to three
/// quarters of it, so eviction amortises instead of
/// firing every chain at the boundary.
pub(crate) fn eviction_count(len: usize, cap: usize) -> usize {
    if len >= cap { len - (cap - cap / 4) } else { 0 }
}

/// Descriptor layout for one set: uniform bindings and sampled-image /
/// sampler pairs exactly as the linked module declares them. Empty
/// groups still get an (empty) layout, so set numbers never shift.
pub(crate) fn descriptor_layout(
    device: &ash::Device,
    bindings: &[(u32, vk::DescriptorType, vk::ShaderStageFlags)],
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

pub(crate) struct CachedPipeline {
    pub(crate) key: PipelineKey,
    /// Cache tick of the last planning hit or creation:
    /// the eviction order at a chain begin.
    pub(crate) last_used: u64,
    /// Sets 0, 1 and 3 bind buffers dynamically, so draws
    /// through this pipeline can share them per scene.
    pub(crate) dynamic: bool,
    /// The shared set layouts and pipeline layout this
    /// pipeline was created through, owned by the state's
    /// shape caches, not by this entry: a state variant of
    /// the same shape names the same handles.
    pub(crate) layouts: [vk::DescriptorSetLayout; 4],
    pub(crate) layout: vk::PipelineLayout,
    pub(crate) pipeline: vk::Pipeline,
}

impl CachedPipeline {
    pub(crate) fn destroy(&self, device: &ash::Device) {
        // SAFETY: the owner idled the device first, and the
        // pipeline was created on it. The layouts and module
        // are shared cache entries and outlive this pipeline.
        unsafe {
            device.destroy_pipeline(self.pipeline, None);
        }
    }
}

/// Guest pipeline lookups split by outcome and by where a
/// miss spent its time: pipeline-cache hits against
/// misses, SPIR-V words served from the shared cache
/// against fresh translations, and the translation
/// (clip fixup, hoist, naga, destination rewrite) against
/// the driver's own layout, module and pipeline creation.
/// Cumulative and differenced per chain for the timing
/// line, so a chain whose pipe time stands up names
/// whether it is lookup churn, translation or the driver.
#[derive(Clone, Copy, Default)]
pub(crate) struct PipeStats {
    pub(crate) hits: u64,
    pub(crate) misses: u64,
    pub(crate) spirv_hits: u64,
    pub(crate) spirv_new: u64,
    pub(crate) naga: std::time::Duration,
    pub(crate) driver_create: std::time::Duration,
}

/// The pipeline cache whole: pipelines by canonical
/// key, the shared SPIR-V translations, set and
/// pipeline layouts their variants stand on, the
/// trivial fragment an elided draw binds, and the
/// driver pipeline cache every creation compiles
/// through with its persistence. One owner, as the
/// restructure's caches are: nothing else creates a
/// guest pipeline.
pub(crate) struct PipelineCache {
    pub(crate) pipelines: Vec<CachedPipeline>,
    /// Pipeline indices by `PipelineKey::index_hash`
    /// bucket, cleared with `pipelines` wherever it is.
    /// Fx-hashed: every pipe hit probes it once under
    /// the one integer the key already mixed.
    pub(crate) index: FxHashMap<u64, Vec<usize>>,
    /// Descriptor set layouts by binding shape, shared
    /// by every pipeline spelling that shape: the shape
    /// alone decides the layout, so a state variant
    /// remaking it paid a driver creation for a handle
    /// its sibling already held, and pooled descriptor
    /// sets could never reuse across variants. Shapes
    /// are bounded by the binding spellings planning
    /// makes, so the cache stands whole until drop;
    /// pipeline eviction destroys no layout a held set
    /// names.
    set_layouts: Vec<(
        Vec<(u32, vk::DescriptorType, vk::ShaderStageFlags)>,
        vk::DescriptorSetLayout,
    )>,
    /// Pipeline layouts by their four shared set
    /// layouts, shared likewise: descriptor sets bound
    /// through one stay bound across a pipeline change
    /// to another variant of the same layout.
    pipeline_layouts: Vec<([vk::DescriptorSetLayout; 4], vk::PipelineLayout)>,
    /// Shared SPIR-V words by program spelling, see
    /// [`CachedSpirv`].
    pub(crate) spirv: Vec<CachedSpirv>,
    /// Places in `spirv` by the spelling that names an
    /// entry: the linked program's allocation, the
    /// depth-clamp and destination-input spellings and
    /// the elided-fragment spelling. The entry holds
    /// the program's `Arc`, so its allocation cannot
    /// recycle under a different program while the
    /// index names it; a hit still proves identity by
    /// pointer before it serves. Rebuilt wherever
    /// eviction renumbers the entries.
    pub(crate) spirv_index: FxHashMap<(usize, bool, DestInput, bool), usize>,
    /// The shared trivial fragment module an elided
    /// draw binds, null until one first names it.
    /// Destroyed with the cache, after the pipelines
    /// naming it.
    pub(crate) trivial_fragment: vk::ShaderModule,
    /// Guest pipeline lookup outcomes and miss costs,
    /// see [`PipeStats`].
    pub(crate) stats: PipeStats,
    /// Driver pipeline cache shared by every pipeline
    /// this cache creates; null when its creation
    /// failed.
    pub(crate) driver: vk::PipelineCache,
    /// Persistence for that cache where a cache
    /// directory was given; `None` keeps it in memory
    /// only.
    driver_store: Option<DriverCacheStore>,
}

impl PipelineCache {
    pub(crate) fn new(driver: vk::PipelineCache, driver_store: Option<DriverCacheStore>) -> Self {
        Self {
            pipelines: Vec::new(),
            index: FxHashMap::with_capacity_and_hasher(128, Default::default()),
            set_layouts: Vec::new(),
            pipeline_layouts: Vec::new(),
            spirv: Vec::new(),
            spirv_index: FxHashMap::default(),
            trivial_fragment: vk::ShaderModule::null(),
            stats: PipeStats::default(),
            driver,
            driver_store,
        }
    }

    /// Pipelines held.
    pub(crate) fn len(&self) -> usize {
        self.pipelines.len()
    }

    /// Persisted driver-cache bytes loaded at creation;
    /// zero where no cache directory, no file, or a
    /// file whose header named another device.
    #[cfg(test)]
    pub(crate) fn driver_loaded_bytes(&self) -> usize {
        self.driver_store
            .as_ref()
            .map_or(0, DriverCacheStore::loaded_bytes)
    }

    /// The mid-run persistence check, at a chain or
    /// scene begin where no submission is in flight
    /// and every pipeline compiled so far is in the
    /// driver cache.
    pub(crate) fn save_driver_cache_if_due(
        &mut self,
        device: &ash::Device,
        pipelines_created: u64,
    ) {
        if let Some(store) = &mut self.driver_store {
            store.save_if_due(device, self.driver, pipelines_created);
        }
    }

    /// The held pipeline a canonical key hits, by index
    /// bucket then exact equality whole.
    pub(crate) fn find(&self, key: &PipelineKey) -> Option<usize> {
        self.index.get(&key.index_hash()).and_then(|bucket| {
            bucket
                .iter()
                .copied()
                .find(|&index| self.pipelines[index].key == *key)
        })
    }

    /// Evict the coldest `evict` pipelines, destroying
    /// them and rebuilding the index over the survivors'
    /// new places. The caller idled the device and
    /// clears whatever named pipelines by place.
    pub(crate) fn evict_coldest(&mut self, device: &ash::Device, evict: usize) {
        let mut order: Vec<usize> = (0..self.pipelines.len()).collect();
        order.sort_by_key(|&index| self.pipelines[index].last_used);
        let evicted: std::collections::HashSet<usize> = order[..evict].iter().copied().collect();
        let mut survivors = Vec::with_capacity(self.pipelines.len() - evict);
        for (index, pipeline) in self.pipelines.drain(..).enumerate() {
            if evicted.contains(&index) {
                pipeline.destroy(device);
            } else {
                survivors.push(pipeline);
            }
        }
        self.pipelines = survivors;
        self.index.clear();
        for (index, pipeline) in self.pipelines.iter().enumerate() {
            self.index
                .entry(pipeline.key.index_hash())
                .or_default()
                .push(index);
        }
    }

    /// Destroy the pipelines, shared layouts and shared
    /// modules. The owner idled the device first, in
    /// the order the old state destroyed them.
    pub(crate) fn destroy_pipelines(&self, device: &ash::Device) {
        for pipeline in &self.pipelines {
            pipeline.destroy(device);
        }
        // SAFETY: as the caller's contract above; the
        // shared layouts and modules were created on
        // this device, the pipelines naming them are
        // destroyed, and nothing uses them after the
        // idle.
        unsafe {
            for (_, layout) in &self.pipeline_layouts {
                device.destroy_pipeline_layout(*layout, None);
            }
            for (_, layout) in &self.set_layouts {
                device.destroy_descriptor_set_layout(*layout, None);
            }
            for entry in &self.spirv {
                entry.destroy_module(device);
            }
            if self.trivial_fragment != vk::ShaderModule::null() {
                device.destroy_shader_module(self.trivial_fragment, None);
            }
        }
    }

    /// Final driver-cache save and destruction, after
    /// every pipeline family has been destroyed.
    pub(crate) fn destroy_driver(&mut self, device: &ash::Device, pipelines_created: u64) {
        if let Some(store) = &mut self.driver_store {
            store.save_final(device, self.driver, pipelines_created);
        }
        if self.driver != vk::PipelineCache::null() {
            // SAFETY: created on this device and idled
            // by the owner above.
            unsafe { device.destroy_pipeline_cache(self.driver, None) };
        }
    }
}

impl PipelineCache {
    /// The shared set layout for one binding shape,
    /// creating it on a miss.
    pub(crate) fn set_layout(
        &mut self,
        device: &ash::Device,
        bindings: &[(u32, vk::DescriptorType, vk::ShaderStageFlags)],
    ) -> Result<vk::DescriptorSetLayout, VulkanError> {
        if let Some((_, layout)) = self
            .set_layouts
            .iter()
            .find(|(shape, _)| shape.as_slice() == bindings)
        {
            return Ok(*layout);
        }
        let layout = descriptor_layout(device, bindings)?;
        self.set_layouts.push((bindings.to_vec(), layout));
        Ok(layout)
    }

    /// The shared pipeline layout for four set layouts,
    /// creating it on a miss.
    pub(crate) fn pipeline_layout(
        &mut self,
        device: &ash::Device,
        layouts: [vk::DescriptorSetLayout; 4],
    ) -> Result<vk::PipelineLayout, VulkanError> {
        if let Some((_, layout)) = self
            .pipeline_layouts
            .iter()
            .find(|(shape, _)| *shape == layouts)
        {
            return Ok(*layout);
        }
        let info = vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts);
        // SAFETY: info and the layouts it borrows outlive the call.
        let layout =
            unsafe { device.create_pipeline_layout(&info, None) }.map_err(VulkanError::from)?;
        self.pipeline_layouts.push((layouts, layout));
        Ok(layout)
    }
}

impl PipelineCache {
    /// The cached pipeline for `key`, creating it through the
    /// shared module and layouts on a miss. A key the cache
    /// did not keep comes back beside the result for the
    /// caller to recycle into its plan spares, exactly as
    /// the old renderer absorbed it at each of these exits;
    /// a kept key returns `None` there.
    pub(crate) fn pipeline(
        &mut self,
        device: &Device,
        mut key: PipelineKey,
        linked: &Arc<vitars_shader::LinkedProgram>,
        render_pass: vk::RenderPass,
        tick: &mut u64,
        pipelines_created: &mut u64,
    ) -> (PipelineResult<usize>, Option<PipelineKey>) {
        // Creation reads the canonical key alone, so a
        // state spelling creation cannot tell from a
        // held one hits it instead of compiling again.
        key.canonicalize();
        let hash = key.index_hash();
        if let Some(index) = self.find(&key) {
            *tick += 1;
            self.pipelines[index].last_used = *tick;
            self.stats.hits += 1;
            return (Ok(index), Some(key));
        }
        self.stats.misses += 1;
        // Past the soft cap the cache grows until the next
        // chain begin evicts its coldest; only the hard
        // cap refuses.
        if self.pipelines.len() >= PIPELINE_CACHE_HARD_CAP {
            return (refuse(IneligibleReason::ResourceLimit), Some(key));
        }
        // The module is shared across this program's
        // pipeline-state variants; only the depth-clamp
        // and destination-input spellings divide the words
        // it was made from. The set and pipeline layouts are
        // shared by binding shape likewise, so a variant
        // creates the pipeline alone.
        let d = device.handle().clone();
        let module = match self.spirv_module(
            &d,
            tick,
            linked,
            key.depth_clamp,
            DestInput::of(&key),
            key.fragment_elided,
        ) {
            Ok(module) => module,
            Err(error) => {
                return (Err(error), Some(key));
            }
        };
        let fragment_module = if key.fragment_elided {
            match self.trivial_fragment_module(&d) {
                Ok(module) => module,
                Err(error) => {
                    return (Err(error), Some(key));
                }
            }
        } else {
            module
        };
        let driver_started = std::time::Instant::now();
        let shared =
            (|| -> PipelineResult<([vk::DescriptorSetLayout; 4], vk::PipelineLayout, bool)> {
                // Dynamic buffer descriptors where the device
                // carries the counts a set needs (two uniform, one
                // storage): the shader declares the same blocks,
                // only the layout type and bind offsets change.
                let limits = device.limits();
                let dynamic = limits.max_descriptor_set_uniform_buffers_dynamic >= 2
                    && limits.max_descriptor_set_storage_buffers_dynamic >= 1;
                let uniform = if dynamic {
                    vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC
                } else {
                    vk::DescriptorType::UNIFORM_BUFFER
                };
                let vertex = vk::ShaderStageFlags::VERTEX;
                let fragment = vk::ShaderStageFlags::FRAGMENT;
                // Set 0/1: the stage's SA uniform at binding 0 when
                // it has lanes, its memory window at binding 1 when
                // its program loads guest memory, uniform or storage
                // as the linked module declared it.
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
                let mut sampler_bindings = Vec::with_capacity(
                    (key.sampler_units.len() + key.vertex_sampler_units.len()) * 2,
                );
                for i in 0..key.sampler_units.len() as u32 {
                    sampler_bindings.push((i * 2, vk::DescriptorType::SAMPLED_IMAGE, fragment));
                    sampler_bindings.push((i * 2 + 1, vk::DescriptorType::SAMPLER, fragment));
                }
                let vertex_base = key.sampler_units.len() as u32 * 2;
                for i in 0..key.vertex_sampler_units.len() as u32 {
                    sampler_bindings.push((
                        vertex_base + i * 2,
                        vk::DescriptorType::SAMPLED_IMAGE,
                        vertex,
                    ));
                    sampler_bindings.push((
                        vertex_base + i * 2 + 1,
                        vk::DescriptorType::SAMPLER,
                        vertex,
                    ));
                }
                let mut depth_bindings = vec![(0, uniform, vertex | fragment)];
                if key.needs_dest {
                    depth_bindings.push((
                        1,
                        if key.dest_input {
                            vk::DescriptorType::INPUT_ATTACHMENT
                        } else {
                            vk::DescriptorType::SAMPLED_IMAGE
                        },
                        fragment,
                    ));
                }
                let layouts = [
                    self.set_layout(
                        &d,
                        &stage_bindings(key.vsa_lanes, key.mem_windows[0], vertex),
                    )?,
                    self.set_layout(
                        &d,
                        &stage_bindings(key.fsa_lanes, key.mem_windows[1], fragment),
                    )?,
                    self.set_layout(&d, &sampler_bindings)?,
                    self.set_layout(&d, &depth_bindings)?,
                ];
                let layout = self.pipeline_layout(&d, layouts)?;
                Ok((layouts, layout, dynamic))
            })();
        let (layouts, layout, dynamic) = match shared {
            Ok(shared) => shared,
            Err(error) => {
                self.stats.driver_create += driver_started.elapsed();
                return (Err(error), Some(key));
            }
        };
        let built = (|| -> PipelineResult<vk::Pipeline> {
            let vertex = vk::ShaderStageFlags::VERTEX;
            let fragment = vk::ShaderStageFlags::FRAGMENT;
            let stages = [
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vertex)
                    .module(module)
                    .name(c"vs_main"),
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(fragment)
                    .module(fragment_module)
                    .name(c"fs_main"),
            ];
            // Every attribute reads as vec4<f32> in the
            // linked module; the packed row spells each in
            // the guest format the vertex stage converts
            // exactly, or the repacked lane where it cannot
            // (see `vertex_pack`). The key carries the
            // spelling whole, so creation derives the row
            // stride planning packed by.
            let stride = packed_stride_of(
                key.vertex_layout
                    .iter()
                    .map(|attr| (attr.offset, attr.format)),
            );
            let vertex_bindings = [vk::VertexInputBindingDescription::default()
                .binding(0)
                .stride(stride)
                .input_rate(vk::VertexInputRate::VERTEX)];
            let vertex_attributes: Vec<vk::VertexInputAttributeDescription> = key
                .vertex_layout
                .iter()
                .map(|attr| {
                    vk::VertexInputAttributeDescription::default()
                        .location(attr.location)
                        .binding(0)
                        .format(attr.format)
                        .offset(attr.offset)
                })
                .collect();
            let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
                .vertex_binding_descriptions(&vertex_bindings)
                .vertex_attribute_descriptions(&vertex_attributes);
            // The gate refused an unknown primitive family
            // before planning; the fallback keeps the old
            // pipeline spelling for a key built past it.
            let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default().topology(
                primitive_topology(key.primitive).unwrap_or(vk::PrimitiveTopology::TRIANGLE_LIST),
            );
            // Viewport, scissor and stencil reference are per-draw.
            let viewport_state = vk::PipelineViewportStateCreateInfo::default()
                .viewport_count(1)
                .scissor_count(1);
            let has_faces = primitive_has_faces(key.primitive);
            let cull = if has_faces {
                cull_flags(key.cull_mode).ok_or_else(|| refuse_err(IneligibleReason::BlendState))?
            } else {
                vk::CullModeFlags::NONE
            };
            let rasterizer = vk::PipelineRasterizationStateCreateInfo::default()
                .depth_clamp_enable(key.depth_clamp)
                .polygon_mode(POLYGON_MODE)
                .cull_mode(cull)
                .front_face(FRONT_FACE)
                // Guest (factor, units) spelled as the wgpu path
                // spells them: slope factor, constant factor.
                .depth_bias_enable(
                    has_faces
                        && key.depth_bias != (0, 0)
                        && depth_test_needed(key.depth_func, key.depth_write),
                )
                .depth_bias_constant_factor(key.depth_bias.1 as f32)
                .depth_bias_slope_factor(key.depth_bias.0 as f32)
                .depth_bias_clamp(0.0)
                .line_width(1.0);
            // The guest's exact sample count, no
            // alpha-to-coverage, and per-sample shading only
            // where the fragment names its sample: a
            // multisampled destination read the dual-source
            // lowering did not take. Planning refuses that
            // draw where the device cannot shade per sample.
            let sample_shading =
                key.samples > 1 && key.needs_dest && !key.dual_source && !key.fragment_elided;
            let multisample = vk::PipelineMultisampleStateCreateInfo::default()
                .rasterization_samples(sample_flags(key.samples))
                .sample_shading_enable(sample_shading)
                .min_sample_shading(if sample_shading { 1.0 } else { 0.0 });
            let front = stencil_face(&key.stencil, 0);
            let back = if key.two_sided {
                stencil_face(&key.stencil, 7)
            } else {
                front
            };
            // ALWAYS with no write disables the test whole
            // (see `depth_test_needed`); the stencil test
            // beside it stands on its own state.
            let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
                .depth_test_enable(depth_test_needed(key.depth_func, key.depth_write))
                .depth_write_enable(key.depth_write)
                .depth_compare_op(compare_op(key.depth_func >> 22))
                .stencil_test_enable(!stencil_is_default(&key.stencil, key.two_sided))
                .front(front)
                .back(back);
            let [
                _mask,
                color_func,
                alpha_func,
                color_src,
                color_dst,
                alpha_src,
                alpha_dst,
            ] = key.blend_state;
            // Only an equation the pipeline blends with is
            // evaluated; an unused one takes replace, which
            // the overrides below overwrite or the write
            // mask and disabled blending discard.
            let (colour_used, alpha_used) = guest_blend_equations_used(
                key.blend_state[0],
                key.fragment_program_enabled,
                key.colour == ColourKind::Raw64,
                key.alpha_single,
                key.dual_source,
                key.dest_blend.is_some(),
            );
            let replace = (
                vk::BlendFactor::ONE,
                vk::BlendFactor::ZERO,
                vk::BlendOp::ADD,
            );
            let (cs, cd, co) = if colour_used {
                blend_component(color_func, color_src, color_dst, false)
                    .ok_or_else(|| refuse_err(IneligibleReason::BlendState))?
            } else {
                replace
            };
            let (asrc, adst, ao) = if alpha_used {
                blend_component(alpha_func, alpha_src, alpha_dst, true)
                    .ok_or_else(|| refuse_err(IneligibleReason::BlendState))?
            } else {
                replace
            };
            // A dual-source lowering wins over both, as on
            // the wgpu chain: the shader emits `G` and `F`,
            // and the ROP makes them `G + dst * F`. An ALU
            // blend the linker recovered wins over the guest
            // blend info: the shader emits only the source
            // term.
            let (cs, cd, co, asrc, adst, ao) = if key.dual_source {
                (
                    vk::BlendFactor::ONE,
                    vk::BlendFactor::SRC1_COLOR,
                    vk::BlendOp::ADD,
                    vk::BlendFactor::ONE,
                    vk::BlendFactor::SRC1_ALPHA,
                    vk::BlendOp::ADD,
                )
            } else {
                match key.dest_blend {
                    Some(blend) => (
                        dest_blend_factor(blend.color.src),
                        dest_blend_factor(blend.color.dst),
                        vk::BlendOp::ADD,
                        dest_blend_factor(blend.alpha.src),
                        dest_blend_factor(blend.alpha.dst),
                        vk::BlendOp::ADD,
                    ),
                    None => (cs, cd, co, asrc, adst, ao),
                }
            };
            // Raw64 words cannot blend; alpha-single blends its
            // one channel by the guest alpha equation, with
            // destination alpha read as that channel: copied
            // whole into the host colour equation it would
            // read the host destination alpha instead and lose
            // the term. The saturate factors already spell
            // one in the alpha equation (see `blend_factor`).
            let (cs, cd, co, asrc, adst, ao) = if key.alpha_single {
                let red = |f: vk::BlendFactor| match f {
                    vk::BlendFactor::DST_ALPHA => vk::BlendFactor::DST_COLOR,
                    vk::BlendFactor::ONE_MINUS_DST_ALPHA => vk::BlendFactor::ONE_MINUS_DST_COLOR,
                    other => other,
                };
                (red(asrc), red(adst), ao, red(asrc), red(adst), ao)
            } else {
                (cs, cd, co, asrc, adst, ao)
            };
            let mask = if key.alpha_single {
                alpha_single_write_mask(key.blend_state[0], key.fragment_program_enabled)
            } else {
                colour_write_mask(key.blend_state[0], key.fragment_program_enabled)
            };
            // A depth-only pipeline blends into no
            // attachment: the blend state list is empty
            // and the fragment colour output is discarded
            // by the pass.
            let blend_attachments = [vk::PipelineColorBlendAttachmentState::default()
                .blend_enable(guest_blend_needed(
                    key.blend_state,
                    key.fragment_program_enabled,
                    key.colour,
                    key.alpha_single,
                    key.dual_source,
                    key.dest_blend,
                ))
                .src_color_blend_factor(cs)
                .dst_color_blend_factor(cd)
                .color_blend_op(co)
                .src_alpha_blend_factor(asrc)
                .dst_alpha_blend_factor(adst)
                .alpha_blend_op(ao)
                .color_write_mask(mask)];
            let blend =
                vk::PipelineColorBlendStateCreateInfo::default().attachments(if key.depth_only {
                    &[]
                } else {
                    &blend_attachments
                });
            let dynamic =
                vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&DYNAMIC_STATES);
            let pipeline_info = vk::GraphicsPipelineCreateInfo::default()
                .stages(&stages)
                .vertex_input_state(&vertex_input)
                .input_assembly_state(&input_assembly)
                .viewport_state(&viewport_state)
                .rasterization_state(&rasterizer)
                .multisample_state(&multisample)
                .depth_stencil_state(&depth_stencil)
                .color_blend_state(&blend)
                .dynamic_state(&dynamic)
                .layout(layout)
                .render_pass(render_pass)
                .subpass(0);
            // SAFETY: pipeline_info and everything it borrows outlive
            // the call; the pass is the cached offscreen pass.
            let pipelines =
                unsafe { d.create_graphics_pipelines(self.driver, &[pipeline_info], None) }
                    .map_err(|(_, e)| VulkanError::from(e))?;
            Ok(pipelines[0])
        })();
        self.stats.driver_create += driver_started.elapsed();
        match built {
            Ok(pipeline) => {
                *tick += 1;
                *pipelines_created += 1;
                self.pipelines.push(CachedPipeline {
                    key,
                    last_used: *tick,
                    dynamic,
                    layouts,
                    layout,
                    pipeline,
                });
                let index = self.pipelines.len() - 1;
                self.index.entry(hash).or_default().push(index);
                (Ok(index), None)
            }
            Err(error) => {
                // The layouts and module are shared cache
                // entries; a refused pipeline destroys none
                // of them.
                (Err(error), Some(key))
            }
        }
    }
}
