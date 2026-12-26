//! Renderer state kept across scenes: pipeline, sampler
//! and clip-verdict caches and their teardown.

use super::*;

/// Pipeline, sampler and clip-verdict state kept across scenes. The
/// render passes are cached with them, one set per depth format
/// and sample count a scene has named: pipelines are created
/// against them and stay valid while their set is kept.
pub(super) struct GxmState {
    /// The device the caches were created on. A clone of its handle,
    /// not a borrow, so a renderer can be retained beside the
    /// presentation that owns the device.
    pub(super) device: ash::Device,
    pub(super) pipelines: Vec<CachedPipeline>,
    /// Descriptor set layouts by binding shape, shared by
    /// every pipeline spelling that shape: the shape alone
    /// decides the layout, so a state variant remaking it
    /// paid a driver creation for a handle its sibling
    /// already held, and pooled descriptor sets could
    /// never reuse across variants. Shapes are bounded by
    /// the binding spellings planning makes, so the cache
    /// stands whole until drop; pipeline eviction destroys
    /// no layout a held set names.
    pub(super) set_layouts:
        Vec<(Vec<(u32, vk::DescriptorType, vk::ShaderStageFlags)>, vk::DescriptorSetLayout)>,
    /// Pipeline layouts by their four shared set layouts,
    /// shared likewise: descriptor sets bound through one
    /// stay bound across a pipeline change to another
    /// variant of the same layout.
    pub(super) pipeline_layouts: Vec<([vk::DescriptorSetLayout; 4], vk::PipelineLayout)>,
    /// Pipeline indices by `PipelineKey::index_hash`
    /// bucket, cleared with `pipelines` wherever it is.
    /// Fx-hashed, as the window-block map is: every
    /// pipe hit probes it once under the one integer
    /// the key already mixed.
    pub(super) pipeline_index:
        vitars_platform::fasthash::FxHashMap<u64, Vec<usize>>,
    /// Samplers held, each with its key and the cache
    /// tick of its last planning hit or creation. The
    /// list stands beside its index as the pipelines
    /// stand beside theirs: a scene's sampler memo
    /// names a held sampler by its place here, so a
    /// repeat stamps the tick without re-probing the
    /// index, and eviction renumbers both together.
    pub(super) samplers: Vec<(SamplerKey, vk::Sampler, u64)>,
    /// Sampler places by key, rebuilt with `samplers`
    /// wherever eviction renumbers it.
    pub(super) sampler_index: vitars_platform::fasthash::FxHashMap<SamplerKey, usize>,
    /// Monotonic tick stamping pipeline and sampler use,
    /// so each cache evicts its own coldest entries.
    pub(super) cache_tick: u64,
    /// Creations since the renderer stood up, differenced
    /// per chain for the timing line: pipelines (guest,
    /// seed and conversion), samplers, render passes and
    /// pooled scene/converted resources a pool miss made.
    pub(super) pipelines_created: u64,
    pub(super) samplers_created: u64,
    pub(super) passes_created: u64,
    pub(super) resources_created: u64,
    pub(super) depth_images_created: u64,
    /// Ordinary-texture plan verdicts, cumulative and
    /// differenced per chain: dedup and retained-cache
    /// hits, misses that upload, and their upload bytes.
    /// Beside the forced-decode count they name whether
    /// plan time is decode, upload or neither.
    pub(super) texture_hits: u64,
    pub(super) texture_misses: u64,
    pub(super) texture_upload_bytes: u64,
    /// Plan time split by family, cumulative and
    /// differenced per chain for the timing line. The
    /// scene-level rest is plan minus these three.
    pub(super) plan_split: PlanSplit,
    /// Draw-state cache verdicts in plan, cumulative:
    /// a hit skips the link, layout and pipeline
    /// selection a miss ran whole.
    pub(super) draw_state_hits: u64,
    pub(super) draw_state_misses: u64,
    /// Planned draw states held across scenes and
    /// frames, see [`DrawStateCache`].
    pub(super) draw_states: DrawStateCache,
    /// Submit time split by family, cumulative and
    /// differenced per chain for the timing line.
    pub(super) submit_split: SubmitSplit,
    /// Recycled descriptor set-plan buffers, see
    /// [`SetPlanSpares`].
    pub(super) set_plan_spares: SetPlanSpares,
    /// Recycled submit lists, see [`SubmitSpares`].
    pub(super) submit_spares: SubmitSpares,
    /// Guest pipeline lookup outcomes and miss costs, see
    /// [`PipeStats`].
    pub(super) pipe_stats: PipeStats,
    /// Shared SPIR-V words by program spelling, see
    /// [`CachedSpirv`].
    pub(super) spirv_cache: Vec<CachedSpirv>,
    pub(super) spirv_index: vitars_platform::fasthash::FxHashMap<(usize, bool, DestInput, bool), usize>,
    /// The shared trivial fragment module an elided
    /// draw binds, null until one first names it.
    /// Destroyed with the state, after the pipelines
    /// naming it.
    pub(super) trivial_fragment: vk::ShaderModule,
    pub(super) render_passes: Vec<RenderPasses>,
    pub(super) seed_pipelines: Vec<CachedSeed>,
    pub(super) alpha_fix: Option<CachedAlphaFix>,
    pub(super) clip: ClipVerdict,
    pub(super) retained: RetainedTargets,
    /// Committed depth-stencil surfaces, the pending store a
    /// chain stages into until it drew whole, and the sampled
    /// store holding surfaces a later pass in the chain samples
    /// but the guest never stored.
    pub(super) depth: DepthStore<DepthImage>,
    pub(super) pending_depth: DepthStore<DepthImage>,
    pub(super) sampled_depth: DepthStore<DepthImage>,
    /// Objects auxiliary pipelines share across variants
    /// and families, see [`AuxShared`].
    pub(super) aux: std::cell::RefCell<AuxShared>,
    pub(super) depth_converts: Vec<CachedDepthConvert>,
    pub(super) colour_converts: Vec<CachedColourConvert>,
    pub(super) guest_decodes: Vec<CachedGuestDecode>,
    pub(super) guest_encodes: Vec<CachedGuestEncode>,
    pub(super) plane_patches: Vec<CachedPlanePatch>,
    pub(super) expands: Vec<CachedExpand>,
    /// Uploaded texture images retained across scenes.
    pub(super) textures: TextureCache<CachedTextureImage>,
    /// Repacked vertices and clamped indices retained
    /// across scenes by source identity.
    pub(super) vertices: VertexCache,
    /// Recycled per-draw plan buffers, see [`PlanSpares`].
    pub(super) spares: PlanSpares,
    /// Pooled synchronous readback objects, see
    /// [`ReadbackPool`]: interior-mutable because the
    /// materialisation closures borrow it shared beside
    /// the retained store they fill.
    pub(super) readback: std::cell::RefCell<ReadbackPool>,
    /// Pipeline compilation cache shared by every pipeline
    /// this state creates; null when its creation failed.
    pub(super) pipeline_cache: vk::PipelineCache,
    /// Persistence for that cache where a cache directory
    /// was given; `None` keeps it in memory only.
    pub(super) driver_cache: Option<DriverCacheStore>,
}

impl Drop for GxmState {
    fn drop(&mut self) {
        let device = &self.device;
        // SAFETY: the contract on `GxmSceneRenderer` is that it is
        // dropped before the device its caches were created on, so the
        // device is still live here; idling first means nothing
        // submitted through the caches still runs.
        let _ = unsafe { device.device_wait_idle() };
        self.readback.borrow_mut().destroy(device);
        for pipeline in &self.pipelines {
            pipeline.destroy(device);
        }
        // SAFETY: as above; the shared layouts and modules
        // were created on this device, the pipelines naming
        // them are destroyed, and nothing uses them after
        // the idle.
        unsafe {
            for (_, layout) in &self.pipeline_layouts {
                device.destroy_pipeline_layout(*layout, None);
            }
            for (_, layout) in &self.set_layouts {
                device.destroy_descriptor_set_layout(*layout, None);
            }
            for entry in &self.spirv_cache {
                entry.destroy_module(device);
            }
            if self.trivial_fragment != vk::ShaderModule::null() {
                device.destroy_shader_module(self.trivial_fragment, None);
            }
        }
        // SAFETY: as above; samplers and the passes were created on this
        // device and nothing uses them after the idle.
        unsafe {
            for (_, sampler, _) in &self.samplers {
                device.destroy_sampler(*sampler, None);
            }
            for passes in &self.render_passes {
                passes.destroy(device);
            }
        }
        for seed in &self.seed_pipelines {
            seed.destroy(device);
        }
        if let Some(alpha_fix) = &self.alpha_fix {
            alpha_fix.destroy(device);
        }
        for convert in &self.depth_converts {
            convert.destroy(device);
        }
        for convert in &self.colour_converts {
            convert.destroy(device);
        }
        for decode in &self.guest_decodes {
            decode.destroy(device);
        }
        for encode in &self.guest_encodes {
            encode.destroy(device);
        }
        for patch in &self.plane_patches {
            patch.destroy(device);
        }
        for expand in &self.expands {
            expand.destroy(device);
        }
        // The shared auxiliary layouts, passes and modules
        // outlive every pipeline naming them, destroyed
        // above.
        self.aux.borrow().destroy(device);
        for texture in self.textures.drain() {
            texture.destroy(device);
        }
        self.vertices.destroy_all(device);
        if let Some(store) = &mut self.driver_cache {
            store.save_final(device, self.pipeline_cache, self.pipelines_created);
        }
        if self.pipeline_cache != vk::PipelineCache::null() {
            // SAFETY: created on this device and idled above.
            unsafe { device.destroy_pipeline_cache(self.pipeline_cache, None) };
        }
        self.retained.discard(&mut |image| image.destroy(device));
        self.depth.discard(&mut |image| image.destroy(device));
        self.pending_depth
            .discard(&mut |image| image.destroy(device));
        self.sampled_depth
            .discard(&mut |image| image.destroy(device));
    }
}
