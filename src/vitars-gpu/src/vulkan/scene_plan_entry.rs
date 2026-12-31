//! Planning a scene before any Vulkan object for it
//! is created: the sequencing itself lives in
//! `super::scene_plan_sequence` (the
//! restructure's plan_scene sequencing slice,
//! `docs/vulkan-restructure.md`, gate 3), and this
//! file is the host it drives - the renderer state
//! behind each step that still lives in the old tree,
//! called at exactly the point sequencing always
//! reached it. The draw and state sub-plans stand in
//! the target tree and drive the state behind the
//! draw host seam below; the texture, depth, seed,
//! convert and sample sub-plans stand in the target
//! tree and drive the state behind the texture host
//! seam below - the retained colour and depth
//! stores, the auxiliary conversion caches and the
//! convert support - and the spares and the
//! clip verdict stay here until they move; the
//! document names them as the remainder.
//! Recorded split of `scene.rs` (the restructure's
//! ownership and chain slice, `docs/vulkan-restructure.md`,
//! gate 3).

use super::Device;
use super::VulkanError;
use super::pipeline_key::PipelineKey;
use super::scene_aux::AuxShared;
use super::scene_convert_support::ConvertSupport;
use super::scene_depth_store::resolve_depth;
use super::scene_draw_loop::DrawnRects;
use super::scene_draw_state::DrawStateCache;
use super::scene_gates::PlanResult;
use super::scene_plan::ColourStart;
use super::scene_plan::PassIntent;
use super::scene_plan::PlanSplit;
use super::scene_plan::WindowFills;
use super::scene_plan_plane::PlanePatchSpec;
use super::scene_plan_scene::PlannedScene;
use super::scene_plan_scene::SceneAssembly;
use super::scene_plan_shape::colour_surface_overlaps;
use super::scene_plan_spares::LayoutKey;
use super::scene_plan_spares::PlanSpares;
use super::scene_plan_surface::ColourConvertSpec;
use super::scene_plan_surface::DepthKey;
use super::scene_plan_surface::DepthPlane;
use super::scene_plan_surface::DirectBinds;
use super::scene_plan_surface::GuestDecodeSpec;
use super::scene_plan_surface::GuestEncodeSpec;
use super::scene_plan_surface::SampleBind;
use super::scene_plan_texture::SamplerKey;
use super::scene_plan_texture::TextureDedup;
use super::scene_renderer::GxmSceneRenderer;
use super::scene_retained_targets::RetainedKey;
use super::scene_sample_plan::CachedDepthConvert;
use super::scene_sample_plan::DepthSampleSource;
use super::scene_sample_plan::depth_sample_lookup;
use super::translate::ColourKind;
use ash::vk;
use std::sync::Arc;
use vitars_platform::gpu::GxmDraw;
use vitars_platform::gpu::GxmTexture;
use vitars_platform::gpu::GxpRecompile;
use vitars_platform::gpu::RenderScene;
use vitars_platform::gpu::RttTarget;

use super::scene_draw_host::{ClampedProbe, DrawPlanHost, PackedProbe};
use super::scene_plan_host::{DepthPlanResolution, ScenePlanHost};
use super::scene_plan_sequence::plan_scene_sequence;
use super::scene_texture_host::TexturePlanHost;

impl GxmSceneRenderer {
    /// Plan a whole scene, or refuse it whole. No scene
    /// resource is created here; pipelines and samplers
    /// may enter their caches, which is safe whether or
    /// not the scene then draws.
    pub(crate) fn plan_scene(
        &mut self,
        device: &Device,
        scene: &RenderScene,
        start: ColourStart,
        pass_intent: PassIntent,
        direct: &DirectBinds,
        window_fills: &WindowFills,
    ) -> PlanResult<PlannedScene> {
        plan_scene_sequence(
            self,
            device,
            scene,
            start,
            pass_intent,
            direct,
            window_fills,
        )
    }
}

impl ScenePlanHost for GxmSceneRenderer {
    fn expand_pipeline(
        &mut self,
        device: &Device,
        samples: u32,
        colour: ColourKind,
    ) -> PlanResult<usize> {
        // The inherent method, spelled through the type
        // so the trait method does not name itself.
        GxmSceneRenderer::expand_pipeline(self, device, samples, colour)
    }

    fn resolve_depth(
        &self,
        scene: &RenderScene,
        width: u32,
        height: u32,
        format: vk::Format,
        samples: u32,
    ) -> DepthPlanResolution {
        let resolved = resolve_depth(
            scene,
            width,
            height,
            format,
            samples,
            crate::gpu_state::zls_on(),
            &self.state.pending_depth,
            &self.state.depth,
        );
        DepthPlanResolution {
            load_asked: resolved.intent.load,
            load: resolved
                .load
                .map(|(key, image)| (key, image.image, image.view)),
            store: resolved.intent.store,
            mismatch: resolved.mismatch,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn render_pass_preserving(
        &mut self,
        device: &Device,
        depth_format: vk::Format,
        colour: ColourKind,
        samples: u32,
        load_colour: bool,
        load_depth: bool,
        store_depth: bool,
        preserve: bool,
        dest_input: bool,
        depth_only: bool,
        depthless: bool,
        store_colour: bool,
    ) -> Result<vk::RenderPass, VulkanError> {
        GxmSceneRenderer::render_pass_preserving(
            self,
            device,
            depth_format,
            colour,
            samples,
            load_colour,
            load_depth,
            store_depth,
            preserve,
            dest_input,
            depth_only,
            depthless,
            store_colour,
        )
    }

    fn assemble_planned(&mut self, assembly: SceneAssembly) -> PlannedScene {
        PlannedScene::assemble(assembly, &mut self.state.spares)
    }

    fn take_dedup(&mut self) -> TextureDedup {
        self.state.spares.take_dedup()
    }

    fn return_dedup(&mut self, dedup: TextureDedup) {
        self.state.spares.return_dedup(dedup);
    }

    fn take_draw_states(&mut self, device_raw: u64, emission_epoch: u64) -> DrawStateCache {
        DrawStateCache::take_restamped(&mut self.state.draw_states, device_raw, emission_epoch)
    }

    fn restore_draw_states(&mut self, states: DrawStateCache) {
        self.state.draw_states = states;
    }

    fn patch_clip(&mut self, scene: &RenderScene, planned: &mut PlannedScene) {
        self.state.clip.patch_planned(scene, planned);
    }
}

impl DrawPlanHost for GxmSceneRenderer {
    fn spares(&mut self) -> &mut PlanSpares {
        &mut self.state.spares
    }

    fn plan_split(&mut self) -> &mut PlanSplit {
        &mut self.state.plan_split
    }

    fn note_draw_state_hit(&mut self, pipeline: usize) {
        self.state.draw_state_hits += 1;
        // The pipeline hit the selection would have
        // counted, and its eviction tick, exactly as
        // `pipeline` counts a hit.
        self.state.cache_tick += 1;
        self.state.pipeline.pipelines[pipeline].last_used = self.state.cache_tick;
        self.state.pipeline.stats.hits += 1;
    }

    fn note_draw_state_miss(&mut self) {
        self.state.draw_state_misses += 1;
    }

    fn note_indexed_index_checked(&mut self, refused: bool) {
        self.state.indexed_index_checked += 1;
        if refused {
            self.state.indexed_index_refused += 1;
        }
    }

    fn clip_pair_key(&mut self, gxp: &GxpRecompile, dual_source: bool) -> u64 {
        self.state.clip.pair_key(gxp, dual_source)
    }

    fn pipeline(
        &mut self,
        device: &Device,
        key: PipelineKey,
        linked: &Arc<vitars_shader::LinkedProgram>,
        render_pass: vk::RenderPass,
    ) -> PlanResult<usize> {
        GxmSceneRenderer::pipeline(self, device, key, linked, render_pass)
    }

    fn sampler(
        &mut self,
        device: &Device,
        key: SamplerKey,
        memo: &mut Vec<(SamplerKey, usize)>,
    ) -> PlanResult<vk::Sampler> {
        GxmSceneRenderer::sampler(self, device, key, memo)
    }

    #[allow(clippy::too_many_arguments)]
    fn plan_texture(
        &mut self,
        device: &Device,
        scene: &RenderScene,
        target: &RttTarget,
        texture: &GxmTexture,
        cube_sampler: bool,
        limits: &vk::PhysicalDeviceLimits,
        planned: &mut PlannedScene,
        dedup: &mut TextureDedup,
        direct: Option<&SampleBind>,
        drawn: &DrawnRects,
        reader: &GxmDraw,
    ) -> PlanResult<usize> {
        super::scene_texture_plan::plan_texture(
            self,
            device,
            scene,
            target,
            texture,
            cube_sampler,
            limits,
            planned,
            dedup,
            direct,
            drawn,
            reader,
        )
    }

    fn probe_packed(
        &mut self,
        device: &Device,
        source: &Arc<[u8]>,
        stride: u32,
        tail_zero: usize,
        layout: LayoutKey,
        layout_hash: u64,
    ) -> PackedProbe {
        self.state
            .vertices
            .probe_packed(device, source, stride, tail_zero, layout, layout_hash)
    }

    fn note_packed_sighting(
        &mut self,
        source: &Arc<[u8]>,
        stride: u32,
        layout: &LayoutKey,
        layout_hash: u64,
    ) -> bool {
        self.state
            .vertices
            .note_packed_sighting(source, stride, layout, layout_hash)
    }

    fn insert_packed(
        &mut self,
        source: &Arc<[u8]>,
        stride: u32,
        layout: LayoutKey,
        layout_hash: u64,
        packed: Vec<u8>,
    ) -> (Arc<[u8]>, LayoutKey) {
        self.state
            .vertices
            .insert_packed(source, stride, layout, layout_hash, packed)
    }

    fn probe_clamped(
        &mut self,
        device: &Device,
        source: &Arc<[u8]>,
        index_u32: bool,
        vertex_count: usize,
    ) -> ClampedProbe {
        self.state
            .vertices
            .probe_clamped(device, source, index_u32, vertex_count)
    }

    fn note_clamped_sighting(
        &mut self,
        source: &Arc<[u8]>,
        index_u32: bool,
        vertex_count: usize,
    ) -> bool {
        self.state
            .vertices
            .note_clamped_sighting(source, index_u32, vertex_count)
    }

    fn insert_clamped(
        &mut self,
        source: &Arc<[u8]>,
        index_u32: bool,
        vertex_count: usize,
        clamped: Vec<u8>,
        any_clamped: bool,
    ) -> Arc<[u8]> {
        self.state
            .vertices
            .insert_clamped(source, index_u32, vertex_count, clamped, any_clamped)
    }
}

impl TexturePlanHost for GxmSceneRenderer {
    fn retained_overlaps_except(&self, addr: u32, bytes: u64, except: &RetainedKey) -> bool {
        self.state
            .retained
            .entries
            .keys()
            .any(|key| key != except && colour_surface_overlaps(addr, bytes, key))
    }

    fn retained_overlaps(&self, addr: u32, bytes: u64) -> bool {
        self.state
            .retained
            .entries
            .keys()
            .any(|key| colour_surface_overlaps(addr, bytes, key))
    }

    fn textures(
        &mut self,
    ) -> &mut super::texture_cache::TextureCache<super::texture_cache::CachedTextureImage> {
        &mut self.state.textures
    }

    fn note_texture_hit(&mut self) {
        self.state.texture_hits += 1;
    }

    fn note_texture_miss(&mut self) {
        self.state.texture_misses += 1;
    }

    fn note_texture_upload(&mut self, bytes: u64) {
        self.state.texture_upload_bytes += bytes;
    }

    fn convert_support(&self) -> ConvertSupport {
        self.convert_support
    }

    fn depth_sample_lookup(
        &self,
        texture: &GxmTexture,
        plane: DepthPlane,
    ) -> Option<(DepthSampleSource, DepthKey, vk::Image)> {
        depth_sample_lookup(
            &self.state.sampled_depth,
            &self.state.pending_depth,
            &self.state.depth,
            texture.data_addr,
            texture.width,
            texture.height,
            plane,
        )
        .map(|(source, key, image)| (source, key, image.image))
    }

    fn touch_depth(&mut self, source: DepthSampleSource, key: &DepthKey) {
        match source {
            DepthSampleSource::Sampled => self.state.sampled_depth.touch(key),
            DepthSampleSource::Pending => self.state.pending_depth.touch(key),
            DepthSampleSource::Committed => self.state.depth.touch(key),
        }
    }

    fn depth_converts(&mut self) -> &mut Vec<CachedDepthConvert> {
        &mut self.state.depth_converts
    }

    fn aux(&mut self) -> &std::cell::RefCell<AuxShared> {
        &self.state.aux
    }

    fn driver_cache(&self) -> vk::PipelineCache {
        self.state.pipeline.driver
    }

    fn note_pipeline_created(&mut self) {
        self.state.pipelines_created += 1;
    }

    fn colour_convert(&mut self, device: &Device, spec: ColourConvertSpec) -> PlanResult<usize> {
        GxmSceneRenderer::colour_convert(self, device, spec)
    }

    fn guest_decode(&mut self, device: &Device, spec: GuestDecodeSpec) -> PlanResult<usize> {
        GxmSceneRenderer::guest_decode(self, device, spec)
    }

    fn guest_encode(&mut self, device: &Device, spec: GuestEncodeSpec) -> PlanResult<usize> {
        GxmSceneRenderer::guest_encode(self, device, spec)
    }

    fn plane_patch(&mut self, device: &Device, spec: PlanePatchSpec) -> PlanResult<usize> {
        GxmSceneRenderer::plane_patch(self, device, spec)
    }
}
