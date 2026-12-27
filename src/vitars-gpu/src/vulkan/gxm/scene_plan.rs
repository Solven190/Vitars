//! Planning a scene before any Vulkan object for it
//! is created: the sequencing itself lives in
//! `crate::vulkan::scene_plan_sequence` (the
//! restructure's plan_scene sequencing slice,
//! `docs/vulkan-restructure.md`, gate 3), and this
//! file is the host it drives - the renderer state
//! behind each step that still lives in the old tree,
//! called at exactly the point sequencing always
//! reached it. The sub-plans behind `plan_draws`
//! (draw, state, depth, seed, convert, sample), the
//! sampled-surface spelling behind the self-window
//! judgement, the retained depth stores, the
//! auxiliary caches, the spares, the draw-state cache
//! and the clip verdict stay here until they move;
//! the document names them as the remainder.

use super::*;

use crate::vulkan::scene_plan_host::{DepthPlanResolution, SceneDrawPlanFacts, ScenePlanHost};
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
    type DrawStates = DrawStateCache;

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

    fn plan_draws(
        &mut self,
        facts: SceneDrawPlanFacts<'_>,
        planned: &mut PlannedScene,
        dedup: &mut TextureDedup,
        draw_states: &mut DrawStateCache,
    ) -> PlanResult<()> {
        self.plan_scene_draws(
            DrawLoopFacts {
                device: facts.device,
                scene: facts.scene,
                target: facts.target,
                direct: facts.direct,
                anisotropy: facts.anisotropy,
                depth_format: facts.depth_format,
                render_pass: facts.render_pass,
                uniform_align: facts.uniform_align,
                limits: facts.limits,
                state_scene: facts.state_scene,
                state_scene_hash: facts.state_scene_hash,
                window_fills: facts.window_fills,
            },
            planned,
            dedup,
            draw_states,
        )
    }

    fn patch_clip(&mut self, scene: &RenderScene, planned: &mut PlannedScene) {
        self.state.clip.patch_planned(scene, planned);
    }
}
