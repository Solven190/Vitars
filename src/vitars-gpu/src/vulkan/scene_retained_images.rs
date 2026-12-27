//! Staging a planned scene's retained images: the depth
//! and colour surfaces it keeps, pooled by shape or created
//! whole, and the direct framebuffer over them.
//! Recorded split of `scene.rs` (the restructure's
//! ownership and chain slice, `docs/vulkan-restructure.md`,
//! gate 3).

use super::Device;
use super::VulkanError;
use super::device_resources::create_image;
use super::device_resources::create_image_mutable;
use super::device_resources::create_image_samples;
use super::scene_depth_image::DepthImage;
use super::scene_depth_image::take_pooled_depth;
use super::scene_plan::ColourStart;
use super::scene_plan::SeedPlan;
use super::scene_plan_scene::PlannedScene;
use super::scene_plan_shape::dest_input_format;
use super::scene_renderer::GxmSceneRenderer;
use super::scene_resources::SceneResources;
use super::scene_resources::StagedColourImage;
use super::scene_resources::StagedDepthImage;
use super::scene_retained_colour::ColourImage;
use super::scene_retained_colour::take_pooled_colour;
use super::translate::ColourKind;
use super::translate::depth_aspect;
use super::translate::sample_flags;
use ash::vk;

impl GxmSceneRenderer {
    pub(crate) fn stage_retained_images(
        &mut self,
        device: &Device,
        d: &ash::Device,
        planned: &PlannedScene,
        render_pass: vk::RenderPass,
        res: &mut SceneResources,
        staged: &mut StagedDepthImage,
        staged_colour: &mut StagedColourImage,
    ) -> Result<Option<vk::ImageView>, VulkanError> {
        // The image this scene's depth-stencil is retained in,
        // for a hand-off store or a later sample alike: pooled
        // by shape where a replaced surface left one, created
        // whole otherwise. The attachment usage stays because
        // a view may not be created over a transfer-only
        // image, and sampled usage rides along where the
        // format allows it, for a later conversion to read.
        // Its view is the depth attachment this scene renders
        // directly into, and it stages on with the image
        // instead of dying with `res` at the fence.
        if planned.adopt_depth {
            // The retained depth image is the attachment
            // itself, through the view it already holds;
            // ownership transfers at registration.
            let (_, _, view) = planned.depth_load.expect("adopted depth loads");
            res.direct_depth_view = view;
        } else if planned.depth_store.is_some() || planned.depth_sample_store.is_some() {
            staged.image = Some(
                match take_pooled_depth(
                    &mut self.depth_pool,
                    planned.width,
                    planned.height,
                    planned.depth_format,
                    planned.samples,
                    planned.depth_store_sampleable,
                ) {
                    Some(image) => image,
                    None => {
                        let (image, memory, view) = create_image_samples(
                            device,
                            planned.width,
                            planned.height,
                            planned.depth_format,
                            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
                                | vk::ImageUsageFlags::TRANSFER_SRC
                                | vk::ImageUsageFlags::TRANSFER_DST
                                | if planned.depth_store_sampleable {
                                    vk::ImageUsageFlags::SAMPLED
                                } else {
                                    vk::ImageUsageFlags::empty()
                                },
                            depth_aspect(planned.depth_format),
                            sample_flags(planned.samples),
                        )?;
                        self.state.depth_images_created += 1;
                        DepthImage {
                            image,
                            memory,
                            view,
                            width: planned.width,
                            height: planned.height,
                            format: planned.depth_format,
                            samples: planned.samples,
                            sampleable: planned.depth_store_sampleable,
                        }
                    }
                },
            );
            res.direct_depth_view = staged.image.as_ref().expect("staged above").view;
        }
        // The image this scene's colour is retained in, for
        // composition, sampling or the next frame: pooled by
        // shape where a replaced surface left one, created
        // whole otherwise. Sampled usage rides along where
        // the format allows it, for a direct sample.
        if planned.retain_colour && !planned.adopt_colour {
            // A raw64 surface samples through reinterpretation
            // views, so both spellings must sample on this
            // device before a direct bind may name it; where
            // one cannot, the CPU reconstruction answers.
            let sampleable = if planned.colour == ColourKind::Raw64 {
                [vk::Format::R16G16B16A16_SFLOAT, vk::Format::R32G32_SFLOAT]
                    .iter()
                    .all(|format| {
                        device
                            .format_features(*format)
                            .contains(vk::FormatFeatureFlags::SAMPLED_IMAGE)
                    })
            } else {
                device
                    .format_features(planned.colour.format())
                    .contains(vk::FormatFeatureFlags::SAMPLED_IMAGE)
            };
            // Only a NaN-capable float surface encodes
            // from its raw halves, so only its image pays
            // mutable format for the integer view; a raw
            // seed into this surface writes through the
            // integer view of the same image, so it pays
            // mutable format too, and a pooled image
            // serves it only where its integer view
            // proves the mutable creation.
            let raw_seed = matches!(
                &planned.start,
                ColourStart::LoadSeed(SeedPlan::Decode { spec, .. }) if spec.raw_texels
            );
            let raw_view = sampleable
                && planned.colour == ColourKind::Float16
                && self.convert_support.byte_encode_raw
                && matches!(
                    planned.guest_format & 0xF180_0000,
                    0xF000_0000 | 0x0080_0000 | 0x1080_0000
                );
            staged_colour.image = Some(
                match take_pooled_colour(
                    &mut self.colour_pool,
                    planned.stored_width,
                    planned.stored_height,
                    planned.colour,
                    sampleable,
                    raw_view || raw_seed,
                ) {
                    Some(image) => image,
                    None => {
                        let usage = vk::ImageUsageFlags::COLOR_ATTACHMENT
                            | vk::ImageUsageFlags::TRANSFER_SRC
                            | vk::ImageUsageFlags::TRANSFER_DST
                            | if planned.colour != ColourKind::Raw64
                                && dest_input_format(device, planned.colour)
                            {
                                vk::ImageUsageFlags::INPUT_ATTACHMENT
                            } else {
                                vk::ImageUsageFlags::empty()
                            }
                            | if sampleable {
                                vk::ImageUsageFlags::SAMPLED
                            } else {
                                vk::ImageUsageFlags::empty()
                            };
                        // An sRGB surface presents through a
                        // UNORM view of the same texels, a
                        // raw64 surface samples through half and
                        // float views of its words, and a float
                        // surface encodes or seeds through an
                        // integer view of its raw halves; each
                        // needs mutable format at creation, the
                        // float surface only where that encode
                        // or seed can run.
                        let (image, memory, view) = if planned.colour == ColourKind::Srgb8
                            || raw_seed
                            || (sampleable && (planned.colour != ColourKind::Float16 || raw_view))
                        {
                            create_image_mutable(
                                device,
                                planned.stored_width,
                                planned.stored_height,
                                planned.colour.format(),
                                usage,
                                vk::ImageAspectFlags::COLOR,
                            )?
                        } else {
                            create_image(
                                device,
                                planned.stored_width,
                                planned.stored_height,
                                planned.colour.format(),
                                usage,
                                vk::ImageAspectFlags::COLOR,
                            )?
                        };
                        let present_view = if !sampleable || planned.colour == ColourKind::Raw64 {
                            vk::ImageView::null()
                        } else if planned.colour == ColourKind::Srgb8 {
                            let info = vk::ImageViewCreateInfo::default()
                                .image(image)
                                .view_type(vk::ImageViewType::TYPE_2D)
                                .format(vk::Format::R8G8B8A8_UNORM)
                                .subresource_range(vk::ImageSubresourceRange {
                                    aspect_mask: vk::ImageAspectFlags::COLOR,
                                    base_mip_level: 0,
                                    level_count: 1,
                                    base_array_layer: 0,
                                    layer_count: 1,
                                });
                            // SAFETY: info names the bound image
                            // just created mutable-format.
                            match unsafe { d.create_image_view(&info, None) } {
                                Ok(view) => view,
                                Err(error) => {
                                    // SAFETY: nothing submitted
                                    // names the image yet.
                                    unsafe {
                                        d.destroy_image_view(view, None);
                                        d.destroy_image(image, None);
                                        d.free_memory(memory, None);
                                    }
                                    return Err(error.into());
                                }
                            }
                        } else {
                            view
                        };
                        let mut sample_views = [vk::ImageView::null(); 2];
                        if sampleable {
                            // A float surface whose guest format
                            // stores no alpha samples through an
                            // alpha-one view of the same texels,
                            // so a direct bind reads the alpha
                            // the guest format spells, not the
                            // fragment's; its second view is the
                            // integer spelling of its raw halves
                            // a NaN-capable encode reads.
                            let alpha_one = vk::ComponentMapping {
                                r: vk::ComponentSwizzle::R,
                                g: vk::ComponentSwizzle::G,
                                b: vk::ComponentSwizzle::B,
                                a: vk::ComponentSwizzle::ONE,
                            };
                            let identity = vk::ComponentMapping::default();
                            let views: &[(vk::Format, vk::ComponentMapping)] = match planned.colour
                            {
                                ColourKind::Raw64 => &[
                                    (vk::Format::R16G16B16A16_SFLOAT, identity),
                                    (vk::Format::R32G32_SFLOAT, identity),
                                ],
                                ColourKind::Unorm8 => &[(vk::Format::R8G8B8A8_SRGB, identity)],
                                ColourKind::Float16 if raw_view => &[
                                    (vk::Format::R16G16B16A16_SFLOAT, alpha_one),
                                    (vk::Format::R32G32_UINT, identity),
                                ],
                                ColourKind::Float16 => {
                                    &[(vk::Format::R16G16B16A16_SFLOAT, alpha_one)]
                                }
                                ColourKind::Srgb8 => &[],
                            };
                            for (slot, (format, components)) in sample_views.iter_mut().zip(views) {
                                let info = vk::ImageViewCreateInfo::default()
                                    .image(image)
                                    .view_type(vk::ImageViewType::TYPE_2D)
                                    .format(*format)
                                    .components(*components)
                                    .subresource_range(vk::ImageSubresourceRange {
                                        aspect_mask: vk::ImageAspectFlags::COLOR,
                                        base_mip_level: 0,
                                        level_count: 1,
                                        base_array_layer: 0,
                                        layer_count: 1,
                                    });
                                // SAFETY: info names the bound image
                                // just created mutable-format.
                                match unsafe { d.create_image_view(&info, None) } {
                                    Ok(created) => *slot = created,
                                    Err(error) => {
                                        // SAFETY: nothing submitted
                                        // names the image yet.
                                        unsafe {
                                            for created in sample_views {
                                                if created != vk::ImageView::null() {
                                                    d.destroy_image_view(created, None);
                                                }
                                            }
                                            if present_view != vk::ImageView::null()
                                                && present_view != view
                                            {
                                                d.destroy_image_view(present_view, None);
                                            }
                                            d.destroy_image_view(view, None);
                                            d.destroy_image(image, None);
                                            d.free_memory(memory, None);
                                        }
                                        return Err(error.into());
                                    }
                                }
                            }
                        }
                        ColourImage {
                            image,
                            memory,
                            view,
                            present_view,
                            sample_views,
                            width: planned.stored_width,
                            height: planned.stored_height,
                            kind: planned.colour,
                            sampleable,
                            initialized: false,
                        }
                    }
                },
            );
        }
        // Render directly into the retained images: the colour
        // attachment (or the multisample resolve target) is the
        // retained colour image itself and the depth attachment
        // is the staged retained depth, so no pass copies its
        // surface out whole after drawing - on a tiler each such
        // copy stored every tile, copied it and loaded it again.
        // A framebuffer over those views is this scene's alone;
        // the pooled attachments stay for passes retaining
        // nothing.
        // A raw pass resolves into the pooled picture and
        // expands into the retained grid after: the
        // retained image is no framebuffer attachment.
        let direct_colour = if planned.raw_msaa {
            None
        } else {
            staged_colour.image.as_ref().map(|image| image.view)
        }
        .or(match &planned.start {
            ColourStart::LoadGpu(colour) if planned.adopt_colour => Some(colour.view),
            _ => None,
        });
        let direct_depth =
            (res.direct_depth_view != vk::ImageView::null()).then_some(res.direct_depth_view);
        if direct_colour.is_some() || direct_depth.is_some() {
            let colour_view = direct_colour.unwrap_or(res.colour_view);
            let depth_view = direct_depth.unwrap_or(res.depth_view);
            // A depth-only framebuffer names the depth
            // view alone, a depthless one no depth view,
            // as their render passes do.
            let views = if planned.depth_only {
                vec![depth_view]
            } else if planned.depth_unused && planned.samples > 1 {
                vec![res.msaa_view, colour_view]
            } else if planned.depth_unused {
                vec![colour_view]
            } else if planned.samples > 1 {
                vec![res.msaa_view, depth_view, colour_view]
            } else {
                vec![colour_view, depth_view]
            };
            let framebuffer_info = vk::FramebufferCreateInfo::default()
                .render_pass(render_pass)
                .attachments(&views)
                .width(planned.width)
                .height(planned.height)
                .layers(1);
            // SAFETY: framebuffer_info outlives the call and
            // names live views of the pass's formats and counts;
            // the resume pass differs only in load/store ops, so
            // it is compatible with this framebuffer as it is
            // with the pooled one.
            res.direct_framebuffer = unsafe { d.create_framebuffer(&framebuffer_info, None) }?;
        }
        Ok(direct_colour)
    }
}
