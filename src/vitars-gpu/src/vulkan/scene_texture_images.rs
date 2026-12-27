//! Building a planned scene's texture images: cached and
//! converted images pooled by shape, uploads created whole,
//! with the attachment view each conversion writes through.
//! Recorded split of `scene.rs` (the restructure's
//! ownership and chain slice, `docs/vulkan-restructure.md`,
//! gate 3).

use super::Device;
use super::VulkanError;
use super::descriptors::take_cleared;
use super::device_resources::create_image_layers;
use super::scene_convert_support::convert_format;
use super::scene_convert_support::guest_decode_format;
use super::scene_converted_pool::create_converted_image;
use super::scene_converted_pool::take_pooled_converted;
use super::scene_plan_scene::PlannedScene;
use super::scene_plan_texture::ColourSamplePlan;
use super::scene_renderer::GxmSceneRenderer;
use super::scene_resources::ConvertedShape;
use super::scene_resources::SceneResources;
use super::scene_resources::SceneTexture;
use super::scene_resources::SubmitSpares;
use super::scene_target_spelling::descriptor_is_wide;
use ash::vk;

impl GxmSceneRenderer {
    pub(crate) fn build_texture_images(
        &mut self,
        device: &Device,
        planned: &PlannedScene,
        res: &mut SceneResources,
        spares: &mut SubmitSpares,
    ) -> Result<Vec<Option<vk::ImageView>>, VulkanError> {
        // Attachment views for gamma and cube conversions,
        // aligned with `planned.textures`: the sample view
        // in `res.textures` is sRGB or cube, the
        // framebuffer names the layer-0 view the
        // conversion writes through.
        let mut attach_views = take_cleared(&mut spares.attach_views);
        attach_views.reserve(planned.textures.len());
        res.textures.reserve(planned.textures.len());
        res.cached_textures.reserve(planned.textures.len());
        res.converted_at.reserve(planned.textures.len());
        for texture in &planned.textures {
            if let Some((image, view)) = texture.cached {
                res.textures.push(SceneTexture {
                    image,
                    memory: vk::DeviceMemory::null(),
                    view,
                });
                res.cached_textures.push(true);
                res.converted_at.push(None);
                attach_views.push(None);
                continue;
            }
            // A converted image is a colour attachment or a
            // transfer destination first and a sampled image
            // after, as an uploaded one is. It comes from
            // the pool by exact shape where a scene that
            // drew whole left one, and is created whole
            // otherwise; either way this scene owns it
            // until its fence returns it.
            let shape = match (&texture.colour_sample, &texture.depth_sample) {
                (
                    Some(
                        ColourSamplePlan::Shader {
                            spec,
                            gamma,
                            convert,
                            ..
                        }
                        | ColourSamplePlan::SelfWindow {
                            spec,
                            gamma,
                            convert,
                            ..
                        },
                    ),
                    _,
                ) => Some(ConvertedShape {
                    width: texture.width,
                    height: texture.height,
                    levels: texture.levels,
                    layers: texture.layers,
                    cube: texture.cube,
                    format: convert_format(*spec),
                    usage: vk::ImageUsageFlags::SAMPLED
                        | vk::ImageUsageFlags::COLOR_ATTACHMENT
                        | if texture.cube || texture.generate_mips {
                            vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST
                        } else {
                            vk::ImageUsageFlags::empty()
                        },
                    view_kind: if descriptor_is_wide(spec.descriptor_base) {
                        0
                    } else if *gamma {
                        1
                    } else {
                        2
                    },
                    render_pass: self.state.colour_converts[*convert].render_pass,
                }),
                (
                    Some(ColourSamplePlan::Byte {
                        components, decode, ..
                    }),
                    _,
                ) => Some(ConvertedShape {
                    width: texture.width,
                    height: texture.height,
                    levels: texture.levels,
                    layers: texture.layers,
                    cube: texture.cube,
                    // A guest decode writes the
                    // reconstruction's image whole: half
                    // texels, or the byte image sampled
                    // through its sRGB view under gamma.
                    format: match decode {
                        Some(decode) => guest_decode_format(decode.spec),
                        None => texture.format,
                    },
                    usage: vk::ImageUsageFlags::SAMPLED
                        | if decode.is_some() {
                            vk::ImageUsageFlags::COLOR_ATTACHMENT
                        } else {
                            vk::ImageUsageFlags::TRANSFER_DST
                        }
                        | if texture.cube || texture.generate_mips {
                            vk::ImageUsageFlags::TRANSFER_SRC
                                | if decode.is_some() {
                                    vk::ImageUsageFlags::TRANSFER_DST
                                } else {
                                    vk::ImageUsageFlags::empty()
                                }
                        } else {
                            vk::ImageUsageFlags::empty()
                        },
                    view_kind: match decode {
                        Some(decode) if decode.spec.float_output() => 0,
                        Some(_) if texture.format == vk::Format::R8G8B8A8_SRGB => 1,
                        Some(_) => 2,
                        None if *components == 0 => 0,
                        None => 2 + components,
                    },
                    render_pass: match decode {
                        Some(decode) => self.state.guest_decodes[decode.pipeline].render_pass,
                        None => vk::RenderPass::null(),
                    },
                }),
                (None, Some(sample)) => Some(ConvertedShape {
                    width: texture.width,
                    height: texture.height,
                    levels: texture.levels,
                    layers: texture.layers,
                    cube: texture.cube,
                    format: texture.format,
                    usage: vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::COLOR_ATTACHMENT,
                    view_kind: 0,
                    render_pass: self.state.depth_converts[sample.convert].render_pass,
                }),
                (None, None) => None,
            };
            if let Some(shape) = shape {
                let image = match take_pooled_converted(&mut self.convert_pool, shape) {
                    Some(image) => image,
                    None => {
                        self.state.resources_created += 1;
                        create_converted_image(device, shape)?
                    }
                };
                attach_views
                    .push((image.extra_view != vk::ImageView::null()).then_some(image.extra_view));
                res.textures.push(SceneTexture {
                    image: image.image,
                    memory: image.memory,
                    view: image.sample_view,
                });
                res.cached_textures.push(true);
                res.converted_at.push(Some(res.converted.len()));
                res.converted.push(image);
                continue;
            }
            res.cached_textures.push(false);
            res.converted_at.push(None);
            attach_views.push(None);
            let (image, memory, view) = create_image_layers(
                device,
                texture.width,
                texture.height,
                texture.levels,
                texture.layers,
                texture.cube,
                texture.format,
                vk::ImageUsageFlags::SAMPLED
                    | vk::ImageUsageFlags::TRANSFER_DST
                    | if texture.generate_mips {
                        vk::ImageUsageFlags::TRANSFER_SRC
                    } else {
                        vk::ImageUsageFlags::empty()
                    },
                vk::ImageAspectFlags::COLOR,
            )?;
            res.textures.push(SceneTexture {
                image,
                memory,
                view,
            });
        }
        Ok(attach_views)
    }
}
