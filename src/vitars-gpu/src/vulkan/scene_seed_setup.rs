//! Preparing a planned scene's composition seed: the
//! multisample seed pipeline, the single-sample alpha
//! fix pass, and the GPU overlap seed's framebuffer.
//! Recorded split of `scene.rs` (the restructure's
//! ownership and chain slice, `docs/vulkan-restructure.md`,
//! gate 3).

use super::Device;
use super::VulkanError;
use super::scene_plan::ColourStart;
use super::scene_plan::SeedPlan;
use super::scene_plan_scene::PlannedScene;
use super::scene_plan_surface::alpha_fix_needed;
use super::scene_renderer::GxmSceneRenderer;
use super::scene_resources::SceneResources;
use super::scene_resources::StagedColourImage;
use super::translate::ColourKind;
use ash::vk;

impl GxmSceneRenderer {
    pub(crate) fn prepare_scene_seed(
        &mut self,
        device: &Device,
        d: &ash::Device,
        planned: &PlannedScene,
        render_pass: vk::RenderPass,
        direct_colour: Option<vk::ImageView>,
        res: &mut SceneResources,
        staged_colour: &StagedColourImage,
    ) -> Result<
        (
            Option<usize>,
            Option<(vk::RenderPass, vk::Pipeline, vk::Framebuffer)>,
            Option<(usize, vk::Framebuffer)>,
        ),
        VulkanError,
    > {
        // The composition seed of a multisampled load: its
        // pipeline from the cache and one sampled-image set.
        let seed_pipeline = if planned.samples > 1 && planned.start.loads() {
            Some(self.seed_pipeline(
                device,
                planned.samples,
                planned.depth_format,
                planned.depth_unused,
                planned.colour,
                alpha_fix_needed(planned.guest_format, planned.colour)
                    && matches!(planned.start, ColourStart::LoadGpu(_)),
                planned.raw_msaa,
                render_pass,
            )?)
        } else {
            None
        };
        // A single-sample F11F11F10 GPU seed forces its
        // unstored alpha lane in a pass of its own before
        // the guest draws, over the attachment the seed
        // landed in; the framebuffer rides with the
        // conversion framebuffers for destruction.
        let alpha_fix = if planned.samples == 1
            && alpha_fix_needed(planned.guest_format, planned.colour)
            && matches!(planned.start, ColourStart::LoadGpu(_))
        {
            let (alpha_pass, alpha_pipeline) = self.alpha_fix_pipeline(device)?;
            let attachments = [direct_colour.unwrap_or(res.colour_view)];
            let framebuffer_info = vk::FramebufferCreateInfo::default()
                .render_pass(alpha_pass)
                .attachments(&attachments)
                .width(planned.width)
                .height(planned.height)
                .layers(1);
            // SAFETY: framebuffer_info outlives the call and
            // names the live colour attachment view.
            let framebuffer = unsafe { d.create_framebuffer(&framebuffer_info, None) }?;
            res.convert_framebuffers.push(framebuffer);
            Some((alpha_pass, alpha_pipeline, framebuffer))
        } else {
            None
        };
        // A GPU overlap seed writes the attachment
        // through its decode or conversion pipeline,
        // probed at chain start where the CPU seed could
        // still answer, so the cached pipeline is held.
        // An sRGB attachment takes the seed through its
        // UNORM view: the bytes land raw, as the CPU
        // seed's upload spelled them, never re-encoded.
        // A NaN-capable float attachment takes it
        // through its integer view: the half bits land
        // whole, a NaN's sign and payload included.
        let gpu_seed = match &planned.start {
            ColourStart::LoadSeed(plan) => {
                let (render_pass, pipeline) = match plan {
                    SeedPlan::Decode { spec, .. } => {
                        let index = self
                            .state
                            .guest_decodes
                            .iter()
                            .position(|held| held.spec == *spec)
                            .expect("seed decode probed at chain start");
                        (self.state.guest_decodes[index].render_pass, index)
                    }
                    SeedPlan::Convert { spec, .. } => {
                        let index = self
                            .state
                            .colour_converts
                            .iter()
                            .position(|held| held.spec == spec.pipeline_spec())
                            .expect("seed conversion probed at chain start");
                        (self.state.colour_converts[index].render_pass, index)
                    }
                };
                let reinterpret = if planned.colour == ColourKind::Srgb8 {
                    Some(vk::Format::R8G8B8A8_UNORM)
                } else if matches!(
                    plan,
                    SeedPlan::Decode { spec, .. } if spec.raw_texels
                ) {
                    Some(vk::Format::R16G16B16A16_UINT)
                } else {
                    None
                };
                let attach_view = if let Some(format) = reinterpret {
                    match staged_colour.image.as_ref() {
                        Some(image)
                            if format == vk::Format::R8G8B8A8_UNORM
                                && image.present_view != vk::ImageView::null() =>
                        {
                            image.present_view
                        }
                        staged => {
                            let info = vk::ImageViewCreateInfo::default()
                                .image(staged.map_or(res.colour_image, |image| image.image))
                                .view_type(vk::ImageViewType::TYPE_2D)
                                .format(format)
                                .subresource_range(vk::ImageSubresourceRange {
                                    aspect_mask: vk::ImageAspectFlags::COLOR,
                                    base_mip_level: 0,
                                    level_count: 1,
                                    base_array_layer: 0,
                                    layer_count: 1,
                                });
                            // SAFETY: info names the mutable-format
                            // attachment image, held by the staged
                            // guard or `res` through the fence.
                            let view = unsafe { d.create_image_view(&info, None) }?;
                            res.convert_views.push(view);
                            view
                        }
                    }
                } else {
                    direct_colour.unwrap_or(res.colour_view)
                };
                let attachments = [attach_view];
                let framebuffer_info = vk::FramebufferCreateInfo::default()
                    .render_pass(render_pass)
                    .attachments(&attachments)
                    .width(planned.width)
                    .height(planned.height)
                    .layers(1);
                // SAFETY: framebuffer_info outlives the call
                // and names the live attachment view.
                let framebuffer = unsafe { d.create_framebuffer(&framebuffer_info, None) }?;
                res.convert_framebuffers.push(framebuffer);
                Some((pipeline, framebuffer))
            }
            _ => None,
        };
        Ok((seed_pipeline, alpha_fix, gpu_seed))
    }
}
