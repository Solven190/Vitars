//! Planning a scene before any Vulkan object for it
//! is created: the sequencing itself lives in
//! `crate::vulkan::scene_plan_sequence` (the
//! restructure's plan_scene sequencing slice,
//! `docs/vulkan-restructure.md`, gate 3), and this
//! file is the host it drives - the renderer state
//! behind each step that still lives in the old tree,
//! called at exactly the point sequencing always
//! reached it. The draw and state sub-plans stand in
//! the target tree and drive the state behind the
//! draw host seam below; the texture, depth, seed,
//! convert and sample sub-plans behind `plan_texture`,
//! the sampled-surface spelling behind the self-window
//! judgement, the retained depth stores, the
//! auxiliary caches, the spares and the clip verdict
//! stay here until they move; the document names
//! them as the remainder.

use super::*;

use crate::vulkan::scene_draw_host::{ClampedProbe, DrawPlanHost, PackedProbe};
use crate::vulkan::scene_plan_host::{DepthPlanResolution, ScenePlanHost};
use crate::vulkan::scene_plan_sequence::plan_scene_sequence;

impl GxmSceneRenderer {
    /// Plan a whole scene, or refuse it whole. No scene
    /// resource is created here; pipelines and samplers
    /// may enter their caches, which is safe whether or
    /// not the scene then draws.
    pub(super) fn plan_scene(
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
    fn self_window_reader(
        &self,
        scene: &RenderScene,
        target: &RttTarget,
        samples: u32,
        colour: ColourKind,
    ) -> bool {
        scene
            .draws
            .iter()
            .filter(|draw| draw_rasterises_in(draw, target.width, target.height))
            .any(|draw| {
                draw.gxp.as_ref().is_some_and(|gxp| {
                    gxp.textures
                        .iter()
                        .chain(gxp.vertex_textures.iter())
                        .any(|bound| {
                            own_surface_sample_refused(
                                &bound.tex,
                                target.data_addr,
                                target_bytes(target),
                            ) && self_window_spec(&bound.tex, target, samples, colour, false)
                                .is_some()
                        })
                })
            })
    }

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
        GxmSceneRenderer::plan_texture(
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
