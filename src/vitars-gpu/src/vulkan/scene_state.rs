//! Renderer state kept across scenes: pipeline, sampler
//! and clip-verdict caches and their teardown.
//! Recorded split of `scene.rs` (the restructure's
//! ownership and chain slice, `docs/vulkan-restructure.md`,
//! gate 3).

use super::descriptor_plan::SetPlanSpares;
use super::pipeline_cache::PipelineCache;
use super::scene_aux::AuxShared;
use super::scene_clip_verdict::ClipVerdict;
use super::scene_depth_image::DepthImage;
use super::scene_depth_store::DepthStore;
use super::scene_draw_state::DrawStateCache;
use super::scene_plan::PlanSplit;
use super::scene_plan::RenderPasses;
use super::scene_plan::SubmitSplit;
use super::scene_plan_spares::PlanSpares;
use super::scene_plan_texture::SamplerKey;
use super::scene_plane_patch::CachedPlanePatch;
use super::scene_readback::ReadbackPool;
use super::scene_record_host::CachedAlphaFix;
use super::scene_record_host::CachedExpand;
use super::scene_record_host::CachedGuestEncode;
use super::scene_record_host::CachedSeed;
use super::scene_resources::SubmitSpares;
use super::scene_retained_targets::RetainedTargets;
use super::scene_sample_plan::CachedColourConvert;
use super::scene_sample_plan::CachedDepthConvert;
use super::scene_sample_plan::CachedGuestDecode;
use super::scene_vertex_cache::VertexCache;
use super::texture_cache::CachedTextureImage;
use super::texture_cache::TextureCache;
use ash::vk;

/// Pipeline, sampler and clip-verdict state kept across scenes. The
/// render passes are cached with them, one set per depth format
/// and sample count a scene has named: pipelines are created
/// against them and stay valid while their set is kept.
pub(crate) struct GxmState {
    /// The device the caches were created on. A clone of its handle,
    /// not a borrow, so a renderer can be retained beside the
    /// presentation that owns the device.
    pub(crate) device: ash::Device,
    /// Guest pipelines, shared translations and layouts
    /// and the driver cache, see [`PipelineCache`].
    pub(crate) pipeline: PipelineCache,
    /// Samplers held, each with its key and the cache
    /// tick of its last planning hit or creation. The
    /// list stands beside its index as the pipelines
    /// stand beside theirs: a scene's sampler memo
    /// names a held sampler by its place here, so a
    /// repeat stamps the tick without re-probing the
    /// index, and eviction renumbers both together.
    pub(crate) samplers: Vec<(SamplerKey, vk::Sampler, u64)>,
    /// Sampler places by key, rebuilt with `samplers`
    /// wherever eviction renumbers it.
    pub(crate) sampler_index: vitars_platform::fasthash::FxHashMap<SamplerKey, usize>,
    /// Monotonic tick stamping pipeline and sampler use,
    /// so each cache evicts its own coldest entries.
    pub(crate) cache_tick: u64,
    /// Creations since the renderer stood up, differenced
    /// per chain for the timing line: pipelines (guest,
    /// seed and conversion), samplers, render passes and
    /// pooled scene/converted resources a pool miss made.
    pub(crate) pipelines_created: u64,
    pub(crate) samplers_created: u64,
    pub(crate) passes_created: u64,
    pub(crate) resources_created: u64,
    pub(crate) depth_images_created: u64,
    /// Geometries whose submitted 32-bit indices stood
    /// wide enough to judge at the device limit, and
    /// how many of those refused whole past it.
    pub(crate) indexed_index_checked: u64,
    pub(crate) indexed_index_refused: u64,
    /// Mirror-clamp samplers created exact where the
    /// device enabled the mode, and as the mirrored
    /// repeat fallback where it did not.
    pub(crate) mirror_clamp_exact: u64,
    pub(crate) mirror_clamp_fallback: u64,
    /// Ordinary-texture plan verdicts, cumulative and
    /// differenced per chain: dedup and retained-cache
    /// hits, misses that upload, and their upload bytes.
    /// Beside the forced-decode count they name whether
    /// plan time is decode, upload or neither.
    pub(crate) texture_hits: u64,
    pub(crate) texture_misses: u64,
    pub(crate) texture_upload_bytes: u64,
    /// Plan time split by family, cumulative and
    /// differenced per chain for the timing line. The
    /// scene-level rest is plan minus these three.
    pub(crate) plan_split: PlanSplit,
    /// Draw-state cache verdicts in plan, cumulative:
    /// a hit skips the link, layout and pipeline
    /// selection a miss ran whole.
    pub(crate) draw_state_hits: u64,
    pub(crate) draw_state_misses: u64,
    /// Planned draw states held across scenes and
    /// frames, see [`DrawStateCache`].
    pub(crate) draw_states: DrawStateCache,
    /// Submit time split by family, cumulative and
    /// differenced per chain for the timing line.
    pub(crate) submit_split: SubmitSplit,
    /// Recycled descriptor set-plan buffers, see
    /// [`SetPlanSpares`].
    pub(crate) set_plan_spares: SetPlanSpares,
    /// Recycled submit lists, see [`SubmitSpares`].
    pub(crate) submit_spares: SubmitSpares,
    pub(crate) render_passes: Vec<RenderPasses>,
    pub(crate) seed_pipelines: Vec<CachedSeed>,
    pub(crate) alpha_fix: Option<CachedAlphaFix>,
    pub(crate) clip: ClipVerdict,
    pub(crate) retained: RetainedTargets,
    /// Committed depth-stencil surfaces, the pending store a
    /// chain stages into until it drew whole, and the sampled
    /// store holding surfaces a later pass in the chain samples
    /// but the guest never stored.
    pub(crate) depth: DepthStore<DepthImage>,
    pub(crate) pending_depth: DepthStore<DepthImage>,
    pub(crate) sampled_depth: DepthStore<DepthImage>,
    /// Objects auxiliary pipelines share across variants
    /// and families, see [`AuxShared`].
    pub(crate) aux: std::cell::RefCell<AuxShared>,
    pub(crate) depth_converts: Vec<CachedDepthConvert>,
    pub(crate) colour_converts: Vec<CachedColourConvert>,
    pub(crate) guest_decodes: Vec<CachedGuestDecode>,
    pub(crate) guest_encodes: Vec<CachedGuestEncode>,
    pub(crate) plane_patches: Vec<CachedPlanePatch>,
    pub(crate) expands: Vec<CachedExpand>,
    /// Uploaded texture images retained across scenes.
    pub(crate) textures: TextureCache<CachedTextureImage>,
    /// Repacked vertices and clamped indices retained
    /// across scenes by source identity.
    pub(crate) vertices: VertexCache,
    /// Recycled per-draw plan buffers, see [`PlanSpares`].
    pub(crate) spares: PlanSpares,
    /// Pooled synchronous readback objects, see
    /// [`ReadbackPool`]: interior-mutable because the
    /// materialisation closures borrow it shared beside
    /// the retained store they fill.
    pub(crate) readback: std::cell::RefCell<ReadbackPool>,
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
        self.pipeline.destroy_pipelines(device);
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
        self.pipeline.destroy_driver(device, self.pipelines_created);
        self.retained.discard(&mut |image| image.destroy(device));
        self.depth.discard(&mut |image| image.destroy(device));
        self.pending_depth
            .discard(&mut |image| image.destroy(device));
        self.sampled_depth
            .discard(&mut |image| image.destroy(device));
    }
}
