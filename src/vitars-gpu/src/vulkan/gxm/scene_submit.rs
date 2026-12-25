//! Submitting a planned scene and finishing a submitted one.

use super::*;


impl GxmSceneRenderer {
    /// Create the scene's resources, record uploads and draws,
    /// and submit without waiting: the caller decides when the
    /// fence is waited, so a chain's independent passes overlap
    /// the CPU planning of the next instead of stalling on
    /// every pass's readback in turn.
    pub(super) fn submit_scene(
        &mut self,
        device: &Device,
        planned: PlannedScene,
    ) -> Result<InFlight, VulkanError> {
        let mut spares = std::mem::take(&mut self.state.submit_spares);
        // A multisampled composition load clears its samples
        // and seeds them inside the pass, so it takes the clear
        // variant; only a single-sample load loads its image.
        // Only a destination read the input attachment does
        // not serve splits the pass and pays the preserve
        // stores; an input-attachment scene draws in one
        // pass and discards what nothing later reads, as an
        // ordinary scene does.
        let needs_dest =
            !planned.dest_input && planned.draws.iter().any(|draw| draw.needs_dest);
        // A live self window cuts the pass before its
        // reader, as a destination copy does, and resumes
        // loading both attachments.
        let needs_cut = needs_dest
            || planned
                .draws
                .iter()
                .any(|draw| !draw.self_refills.is_empty());
        // A raw expansion samples the multisampled
        // attachment per sample after the pass, so its
        // samples must be stored, not discarded.
        let preserve = needs_cut || planned.expand.is_some();
        // A colour store no reader touches discards, but
        // only uncut: every segment of a cut stores, since
        // the resumed pass loads the colour the split left
        // and a later cut copies the attachment a resumed
        // segment ended. Preserve alone does not store a
        // single-sample colour, so the store is spelled.
        let colour_unread =
            colour_store_unread(planned.depth_only, planned.retain_colour, planned.readback);
        let render_pass = self.render_pass_preserving(
            device,
            planned.depth_format,
            planned.colour,
            planned.samples,
            (planned.start.loads() || !planned.self_start.is_empty())
                && planned.samples == 1,
            planned.depth_load.is_some(),
            planned.depth_store.is_some() || planned.depth_sample_store.is_some(),
            preserve,
            planned.dest_input,
            planned.depth_only,
            planned.depth_unused,
            !colour_unread || needs_cut,
        )?;
        // The resumed pass after a cut loads the attachments
        // exactly as the split left them.
        let resume_pass = if needs_cut {
            Some(self.render_pass_preserving(
                device,
                planned.depth_format,
                planned.colour,
                planned.samples,
                true,
                true,
                planned.depth_store.is_some() || planned.depth_sample_store.is_some(),
                true,
                planned.dest_input,
                planned.depth_only,
                planned.depth_unused,
                true,
            )?)
        } else {
            None
        };
        let d = device.handle().clone();
        let mut staged = StagedDepthImage {
            device: d.clone(),
            image: None,
        };
        let mut staged_colour = StagedColourImage {
            device: d.clone(),
            image: None,
        };
        let set_plan_started = std::time::Instant::now();
        // The scene's descriptor sets planned whole: shared
        // per judged group where dynamic offsets carry
        // them, texture sets deduplicated, counts exact
        // for the pool accounting below.
        let bindings: Vec<DrawBinding> = planned
            .draws
            .iter()
            .map(|draw| {
                let cached = &self.state.pipelines[draw.pipeline];
                DrawBinding {
                    pipeline: draw.pipeline,
                    dynamic: cached.dynamic,
                    samplers: (
                        cached.key.sampler_units.len(),
                        cached.key.vertex_sampler_units.len(),
                    ),
                    uniforms: &draw.uniforms,
                    textures: &draw.textures,
                    needs_dest: draw.needs_dest,
                }
            })
            .collect();
        let mut set_spares = std::mem::take(&mut self.state.set_plan_spares);
        let set_plan = plan_scene_sets(
            &bindings,
            planned.dest_input,
            planned.arena.len() as u64,
            &mut set_spares,
        );
        let set_plan_time = set_plan_started.elapsed();
        // The fixed resources come from the pool when a set of
        // this exact shape already drew whole, and are created
        // whole otherwise; either way they are this scene's
        // alone until it recycles or drops them.
        let needs = scene_needs(&planned, render_pass, needs_dest, &set_plan);
        // Best fit: the smallest pooled set that fits, so a
        // large set stays for the scene that needs it.
        let mut res = match self
            .pooled
            .iter()
            .enumerate()
            .filter(|(_, held)| held.meta.is_some_and(|meta| meta.fits(&needs)))
            .min_by_key(|(_, held)| {
                held.meta
                    .map(|meta| meta.buffers.iter().sum::<u64>())
                    .unwrap_or(u64::MAX)
            })
            .map(|(index, _)| index)
        {
            // Remove, not swap-remove: pool order is recycle
            // order, and eviction at recycle takes the front
            // as the longest idle set.
            Some(index) => self.pooled.remove(index),
            None => {
                self.state.resources_created += 1;
                create_scene_resources(device, &planned, &needs)?
            }
        };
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
            staged.image = Some(match take_pooled_depth(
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
            });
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
                [
                    vk::Format::R16G16B16A16_SFLOAT,
                    vk::Format::R32G32_SFLOAT,
                ]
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
                            || (sampleable
                                && (planned.colour != ColourKind::Float16 || raw_view))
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
                                ColourKind::Float16 if raw_view => {
                                    &[
                                        (vk::Format::R16G16B16A16_SFLOAT, alpha_one),
                                        (vk::Format::R32G32_UINT, identity),
                                    ]
                                }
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
                ColourStart::LoadGpu(colour) if planned.adopt_colour => {
                    Some(colour.view)
                }
                _ => None,
            });
        let direct_depth = (res.direct_depth_view != vk::ImageView::null())
            .then_some(res.direct_depth_view);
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
        // Texture staging first, then the composition seed: the
        // record step copies it from this offset into the colour
        // target before the load pass begins.
        let seed_offset = planned.staging_len as u64;
        // A scaled pass seeds from the guest surface
        // upscaled whole: nearest blocks, so the load is
        // the surface the guest left at the scaled extent.
        let seed_upscaled;
        let seed_bytes: &[u8] = match &planned.start {
            ColourStart::LoadCpu(pixels) if planned.scale > 1 => {
                seed_upscaled = upscale_nearest_2x(
                    pixels,
                    planned.stored_width,
                    planned.stored_height,
                );
                &seed_upscaled
            }
            ColourStart::LoadCpu(pixels) => pixels,
            ColourStart::Clear(_) | ColourStart::LoadGpu(_) | ColourStart::LoadSeed(_) => &[],
        };
        // Every mapped upload copy in one interval - arena,
        // texture staging and seed - so the split names the
        // whole host-to-mapping cost a scene pays, not the
        // arena's share of it. The seed's upscale above is
        // planning work and stays outside.
        let arena_write_started = std::time::Instant::now();
        if !planned.arena.is_empty() {
            write_mapped(res.mapped[0], 0, &planned.arena);
        }
        // Each staging piece from where its bytes live:
        // filled pieces from the staging list, plain
        // texture copies straight from the decode, the
        // one host copy those bytes make.
        for write in &planned.staging_writes {
            match &write.source {
                StagingSource::Filled(range) => {
                    write_mapped(res.mapped[1], write.dst, &planned.staging[range.clone()]);
                }
                StagingSource::Direct(source, range) => {
                    write_mapped(res.mapped[1], write.dst, &source[range.clone()]);
                }
            }
        }
        if !seed_bytes.is_empty() {
            write_mapped(res.mapped[1], seed_offset as usize, seed_bytes);
        }
        let arena_write_time = arena_write_started.elapsed();
        // The readback's own size, whatever scratch the
        // byte-view conversions stage through the same
        // buffer before it: capacity is not length.
        let readback_size = planned.colour.readback_size(planned.width, planned.height);

        // Attachment views for gamma and cube conversions,
        // aligned with `planned.textures`: the sample view
        // in `res.textures` is sRGB or cube, the
        // framebuffer names the layer-0 view the
        // conversion writes through.
        let mut attach_views = std::mem::take(&mut spares.attach_views);
        attach_views.clear();
        attach_views.reserve(planned.textures.len());
        res.textures.reserve(planned.textures.len());
        res.cached_textures.reserve(planned.textures.len());
        res.converted_at.reserve(planned.textures.len());
        for texture in &planned.textures {
            if let Some((image, view)) = texture.cached {
                res.textures.push((image, vk::DeviceMemory::null(), view));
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
                ) => {
                    Some(ConvertedShape {
                        width: texture.width,
                        height: texture.height,
                        levels: texture.levels,
                        layers: texture.layers,
                        cube: texture.cube,
                        format: convert_format(*spec),
                        usage: vk::ImageUsageFlags::SAMPLED
                            | vk::ImageUsageFlags::COLOR_ATTACHMENT
                            | if texture.cube || texture.generate_mips {
                                vk::ImageUsageFlags::TRANSFER_SRC
                                    | vk::ImageUsageFlags::TRANSFER_DST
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
                    })
                }
                (
                    Some(ColourSamplePlan::Byte {
                        components,
                        decode,
                        ..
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
                    usage: vk::ImageUsageFlags::SAMPLED
                        | vk::ImageUsageFlags::COLOR_ATTACHMENT,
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
                attach_views.push(
                    (image.extra_view != vk::ImageView::null()).then_some(image.extra_view),
                );
                res.textures.push((image.image, image.memory, image.sample_view));
                res.cached_textures.push(true);
                res.converted_at.push(Some(res.converted.len()));
                res.converted.push(image);
                continue;
            }
            res.cached_textures.push(false);
            res.converted_at.push(None);
            attach_views.push(None);
            res.textures.push(create_image_layers(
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
            )?);
        }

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
                            .position(|held| held.spec == *spec)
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
        // Every descriptor set the scene binds, allocated in
        // one call and written in one update. Layout order:
        // sets 0, 1 and 3 a group, one a deduplicated
        // texture set, one a conversion, one the seed.
        let mut alloc_update_time = std::time::Duration::ZERO;
        let alloc_started = std::time::Instant::now();
        let convert_count = planned
            .textures
            .iter()
            .filter(|texture| {
                texture.depth_sample.is_some()
                    || matches!(
                        texture.colour_sample,
                        Some(
                            ColourSamplePlan::Shader { .. }
                                | ColourSamplePlan::SelfWindow { .. }
                                | ColourSamplePlan::Byte {
                                    decode: Some(_),
                                    ..
                                }
                        )
                    )
            })
            .count();
        let mut layouts = std::mem::take(&mut spares.layouts);
        layouts.clear();
        layouts.reserve(set_plan.sets as usize + convert_count + 1);
        for group in &set_plan.groups {
            let held = &self.state.pipelines[group.pipeline].layouts;
            layouts.extend_from_slice(&[held[0], held[1], held[3]]);
        }
        for &rep in &set_plan.texture_sets {
            layouts.push(self.state.pipelines[planned.draws[rep].pipeline].layouts[2]);
        }
        for texture in &planned.textures {
            if let Some(sample) = &texture.depth_sample {
                layouts.push(self.state.depth_converts[sample.convert].set_layout);
            } else if let Some(
                ColourSamplePlan::Shader { convert, .. }
                | ColourSamplePlan::SelfWindow { convert, .. },
            ) = &texture.colour_sample
            {
                layouts.push(self.state.colour_converts[*convert].set_layout);
            } else if let Some(ColourSamplePlan::Byte {
                decode: Some(decode),
                ..
            }) = &texture.colour_sample
            {
                layouts.push(self.state.guest_decodes[decode.pipeline].set_layout);
            }
        }
        for texture in &planned.textures {
            if let Some(ColourSamplePlan::Byte { patch, .. }) = &texture.colour_sample {
                for group in patch {
                    layouts.push(self.state.plane_patches[group.pipeline].set_layout);
                }
            }
        }
        // Guest encode sets, one a part a byte
        // conversion or the seed decode encodes: the
        // scratch as storage, the writer sampled.
        for texture in &planned.textures {
            if let Some(ColourSamplePlan::Byte { encodes, .. }) = &texture.colour_sample {
                for pipeline in encodes.iter().flatten() {
                    layouts.push(self.state.guest_encodes[*pipeline].set_layout);
                }
            }
        }
        if let ColourStart::LoadSeed(SeedPlan::Decode { copies, .. }) = &planned.start {
            for spec in copies.iter().filter_map(|copy| copy.encode) {
                let index = self
                    .state
                    .guest_encodes
                    .iter()
                    .position(|held| held.spec == spec)
                    .expect("seed encode probed at chain start");
                layouts.push(self.state.guest_encodes[index].set_layout);
            }
        }
        if let Some((index, _)) = gpu_seed {
            layouts.push(match &planned.start {
                ColourStart::LoadSeed(SeedPlan::Decode { .. }) => {
                    self.state.guest_decodes[index].set_layout
                }
                _ => self.state.colour_converts[index].set_layout,
            });
        }
        if let Some(index) = seed_pipeline {
            layouts.push(self.state.seed_pipelines[index].set_layout);
        }
        if let Some(index) = planned.expand {
            layouts.push(self.state.expands[index].set_layout);
        }
        // The pooled set's held descriptor sets serve
        // again where this scene spells their layouts in
        // their order: allocation was the submit split's
        // heavy family, a driver call a scene for sets a
        // steady chain respells whole. A different
        // spelling resets the pool - freeing the held
        // sets - and allocates its own, which then hold
        // for the next scene of that spelling. An empty
        // spelling leaves the held sets standing.
        let mut sets_reused = 0u64;
        let sets = if layouts.is_empty() {
            Vec::new()
        } else if res.held_epoch == self.state.layout_epoch
            && res.held_layouts == layouts
            && res.held_sets.len() == layouts.len()
        {
            sets_reused = layouts.len() as u64;
            std::mem::take(&mut res.held_sets)
        } else {
            if !res.held_sets.is_empty() {
                // SAFETY: the fence of the scene that last
                // bound the held sets was waited before
                // this set recycled, so nothing submitted
                // still names them or the pool.
                unsafe {
                    d.reset_descriptor_pool(
                        res.descriptor_pool,
                        vk::DescriptorPoolResetFlags::empty(),
                    )
                }?;
                res.held_sets.clear();
                res.held_layouts.clear();
            }
            let set_info = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(res.descriptor_pool)
                .set_layouts(&layouts);
            // SAFETY: set_info outlives the call; the pool holds
            // at least these sets and descriptors.
            let allocated = unsafe { d.allocate_descriptor_sets(&set_info) }?;
            res.held_layouts.clone_from(&layouts);
            res.held_epoch = self.state.layout_epoch;
            allocated
        };
        let mut group_sets = std::mem::take(&mut spares.group_sets);
        group_sets.clear();
        group_sets.extend(
            sets.chunks_exact(3)
                .take(set_plan.groups.len())
                .map(|sets| [sets[0], sets[1], sets[2]]),
        );
        let mut texture_sets = std::mem::take(&mut spares.texture_sets);
        texture_sets.clear();
        texture_sets
            .extend_from_slice(&sets[set_plan.groups.len() * 3..set_plan.sets as usize]);
        let mut draw_sets = std::mem::take(&mut spares.draw_sets);
        draw_sets.clear();
        draw_sets.extend(planned.draws.iter().enumerate().map(|(index, _)| {
            let group = group_sets[set_plan.draw_group[index]];
            [
                group[0],
                group[1],
                texture_sets[set_plan.draw_texture_set[index]],
                group[2],
            ]
        }));
        alloc_update_time += alloc_started.elapsed();
        let mut convert_sets = std::mem::take(&mut spares.convert_sets);
        convert_sets.clear();
        convert_sets.reserve(planned.textures.len());
        let infos_started = std::time::Instant::now();
        // Infos first, whole, so the writes below can borrow
        // them without a reallocation moving what they name;
        // capacities are the plan's own counts, so no vec
        // here grows by doubling through a scene's draws.
        let uniform_count: usize =
            set_plan.groups.iter().map(|group| group.bindings.len()).sum();
        let bound_count: usize = set_plan
            .texture_sets
            .iter()
            .map(|&rep| planned.draws[rep].textures.len())
            .sum();
        let mut buffer_infos = std::mem::take(&mut spares.buffer_infos);
        buffer_infos.clear();
        buffer_infos.reserve(uniform_count);
        let mut image_infos = std::mem::take(&mut spares.image_infos);
        image_infos.clear();
        image_infos.reserve(bound_count);
        for group in &set_plan.groups {
            for (_, _, offset, range, _) in &group.bindings {
                buffer_infos.push(
                    vk::DescriptorBufferInfo::default()
                        .buffer(res.arena_buffer)
                        .offset(*offset)
                        .range(*range),
                );
            }
        }
        for &rep in &set_plan.texture_sets {
            for (_, texture, sampler) in &planned.draws[rep].textures {
                image_infos.push(
                    vk::DescriptorImageInfo::default()
                        .sampler(*sampler)
                        .image_view(res.textures[*texture].2)
                        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
                );
            }
        }
        alloc_update_time += infos_started.elapsed();
        // The destination binding: the copied attachment on
        // the split path, the colour attachment itself in
        // its general layout on the input-attachment path.
        let dest_info = if planned.dest_input {
            vk::DescriptorImageInfo::default()
                .image_view(direct_colour.unwrap_or(res.colour_view))
                .image_layout(vk::ImageLayout::GENERAL)
        } else {
            vk::DescriptorImageInfo::default()
                .image_view(res.dest_view)
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        };
        // Conversion source views and framebuffers, aligned
        // with `planned.textures`; their infos join the batch.
        // A depth conversion binds two source views, a
        // colour conversion one.
        let mut convert_infos = std::mem::take(&mut spares.convert_infos);
        convert_infos.clear();
        convert_infos.reserve(convert_count * 2);
        let mut convert_writes = std::mem::take(&mut spares.convert_writes);
        convert_writes.clear();
        convert_writes.reserve(convert_count * 2);
        let mut decode_writes = std::mem::take(&mut spares.decode_writes);
        decode_writes.clear();
        let mut next_set = set_plan.sets as usize;
        for (index, texture) in planned.textures.iter().enumerate() {
            if let Some(
                ColourSamplePlan::Shader {
                    source: _, convert, ..
                }
                | ColourSamplePlan::SelfWindow { convert, .. },
            ) = &texture.colour_sample
            {
                let convert = &self.state.colour_converts[*convert];
                let set = sets[next_set];
                next_set += 1;
                convert_writes.push((set, 0, convert_infos.len()));
                convert_infos.push(
                    vk::DescriptorImageInfo::default()
                        // An sRGB surface converts from its
                        // UNORM view: the shader recovers
                        // the raw bytes, not the decoded
                        // colour the sRGB view would spell.
                        // A self window converts from this
                        // pass's colour attachment itself.
                        .image_view(match &texture.colour_sample {
                            Some(ColourSamplePlan::Shader { source, .. })
                                if source.kind == ColourKind::Srgb8 =>
                            {
                                source.present_view
                            }
                            Some(ColourSamplePlan::Shader { source, .. }) => source.view,
                            _ => direct_colour.unwrap_or(res.colour_view),
                        })
                        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
                );
                let attach_view = attach_views[index].unwrap_or(res.textures[index].2);
                let converted = res.converted_at[index].expect("shader conversion converted");
                let framebuffer = converted_framebuffer(
                    &d,
                    &mut res.converted[converted],
                    convert.render_pass,
                    attach_view,
                )?;
                convert_sets.push(Some((set, framebuffer)));
                continue;
            }
            if let Some(ColourSamplePlan::Byte {
                row_bytes,
                offset,
                texel_bytes,
                decode: Some(decode),
                ..
            }) = &texture.colour_sample
            {
                // The decode binds the scratch from its
                // start, its range the descriptor's byte
                // space and the word its last byte names,
                // judged at substitution against the
                // storage range.
                let held = &self.state.guest_decodes[decode.pipeline];
                let set = sets[next_set];
                next_set += 1;
                decode_writes.push((set, buffer_infos.len()));
                buffer_infos.push(
                    vk::DescriptorBufferInfo::default()
                        .buffer(res.readback_buffer)
                        .offset(0)
                        .range(
                            *offset
                                + u64::from(texture.height.saturating_sub(1))
                                    * u64::from(*row_bytes)
                                + u64::from(texture.width) * u64::from(*texel_bytes)
                                + 3,
                        ),
                );
                let attach_view = attach_views[index].unwrap_or(res.textures[index].2);
                let converted = res.converted_at[index].expect("guest decode converted");
                let framebuffer = converted_framebuffer(
                    &d,
                    &mut res.converted[converted],
                    held.render_pass,
                    attach_view,
                )?;
                convert_sets.push(Some((set, framebuffer)));
                continue;
            }
            let Some(sample) = &texture.depth_sample else {
                convert_sets.push(None);
                continue;
            };
            let convert = &self.state.depth_converts[sample.convert];
            let set = sets[next_set];
            next_set += 1;
            for (binding, aspect, wanted) in [
                (0, vk::ImageAspectFlags::DEPTH, sample.spec.needs_depth()),
                (
                    1,
                    vk::ImageAspectFlags::STENCIL,
                    sample.spec.needs_stencil(),
                ),
            ] {
                if !wanted {
                    continue;
                }
                let view_info = vk::ImageViewCreateInfo::default()
                    .image(sample.source)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(sample.source_format)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: aspect,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    });
                // SAFETY: view_info outlives the call and names
                // the retained surface, which outlives the
                // submission through the depth stores.
                let view = unsafe { d.create_image_view(&view_info, None) }?;
                res.convert_views.push(view);
                convert_writes.push((set, binding, convert_infos.len()));
                convert_infos.push(
                    vk::DescriptorImageInfo::default()
                        .image_view(view)
                        .image_layout(vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL),
                );
            }
            let attach_view = res.textures[index].2;
            let converted = res.converted_at[index].expect("depth conversion converted");
            let framebuffer = converted_framebuffer(
                &d,
                &mut res.converted[converted],
                convert.render_pass,
                attach_view,
            )?;
            convert_sets.push(Some((set, framebuffer)));
        }
        // Plane patch sets, aligned with `planned.textures`:
        // the scratch and the group's arena entries as
        // storage, the plane aspects it loads as sampled
        // images through views this scene alone holds.
        let mut patch_sets = std::mem::take(&mut spares.patch_sets);
        patch_sets.clear();
        patch_sets.reserve(planned.textures.len());
        let mut patch_writes = std::mem::take(&mut spares.patch_writes);
        patch_writes.clear();
        for texture in &planned.textures {
            let mut held = Vec::new();
            if let Some(ColourSamplePlan::Byte { patch, .. }) = &texture.colour_sample {
                for group in patch {
                    let set = sets[next_set];
                    next_set += 1;
                    held.push(set);
                    patch_writes.push((
                        set,
                        0,
                        vk::DescriptorType::STORAGE_BUFFER,
                        buffer_infos.len(),
                    ));
                    buffer_infos.push(
                        vk::DescriptorBufferInfo::default()
                            .buffer(res.readback_buffer)
                            .offset(0)
                            .range(vk::WHOLE_SIZE),
                    );
                    patch_writes.push((
                        set,
                        1,
                        vk::DescriptorType::STORAGE_BUFFER,
                        buffer_infos.len(),
                    ));
                    buffer_infos.push(
                        vk::DescriptorBufferInfo::default()
                            .buffer(res.arena_buffer)
                            .offset(group.entries_offset)
                            .range(group.entries_bytes),
                    );
                    let spec = group.group.spec();
                    for (binding, aspect, wanted) in [
                        (2, vk::ImageAspectFlags::DEPTH, spec.needs_depth()),
                        (3, vk::ImageAspectFlags::STENCIL, spec.needs_stencil()),
                    ] {
                        if !wanted {
                            continue;
                        }
                        let view_info = vk::ImageViewCreateInfo::default()
                            .image(group.group.source.image)
                            .view_type(vk::ImageViewType::TYPE_2D)
                            .format(group.group.source.format)
                            .subresource_range(vk::ImageSubresourceRange {
                                aspect_mask: aspect,
                                base_mip_level: 0,
                                level_count: 1,
                                base_array_layer: 0,
                                layer_count: 1,
                            });
                        // SAFETY: view_info outlives the call and names
                        // the retained surface, which outlives the
                        // submission through the depth stores.
                        let view = unsafe { d.create_image_view(&view_info, None) }?;
                        res.convert_views.push(view);
                        patch_writes.push((
                            set,
                            binding,
                            vk::DescriptorType::SAMPLED_IMAGE,
                            convert_infos.len(),
                        ));
                        convert_infos.push(
                            vk::DescriptorImageInfo::default()
                                .image_view(view)
                                .image_layout(vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL),
                        );
                    }
                }
            }
            patch_sets.push(held);
        }
        // Guest encode sets, aligned with each texture's
        // copies and with the seed decode's: the scratch
        // as storage and the writer sampled through its
        // UNORM view where it is sRGB, as a conversion
        // reads it, or through its integer view where
        // the encode reads raw halves. Their writes ride
        // the patch write list, the same two descriptor
        // shapes.
        let mut encode_sets = std::mem::take(&mut spares.encode_sets);
        encode_sets.clear();
        encode_sets.reserve(planned.textures.len());
        let mut seed_encode_sets = std::mem::take(&mut spares.seed_encode_sets);
        seed_encode_sets.clear();
        // One encode set's two writes, spelled once for
        // a texture's parts and the seed decode's alike.
        let mut write_encode_set =
            |set: vk::DescriptorSet, source: ColourRef, spec: GuestEncodeSpec| {
            patch_writes.push((
                set,
                0,
                vk::DescriptorType::STORAGE_BUFFER,
                buffer_infos.len(),
            ));
            buffer_infos.push(
                vk::DescriptorBufferInfo::default()
                    .buffer(res.readback_buffer)
                    .offset(0)
                    .range(vk::WHOLE_SIZE),
            );
            patch_writes.push((
                set,
                1,
                vk::DescriptorType::SAMPLED_IMAGE,
                convert_infos.len(),
            ));
            convert_infos.push(
                vk::DescriptorImageInfo::default()
                    .image_view(if spec.raw_halves {
                        source.sample_views[1]
                    } else if source.kind == ColourKind::Srgb8 {
                        source.present_view
                    } else {
                        source.view
                    })
                    .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
            );
        };
        for texture in &planned.textures {
            let mut held = Vec::new();
            if let Some(ColourSamplePlan::Byte { copies, encodes, .. }) =
                &texture.colour_sample
            {
                for (copy, encode) in copies.iter().zip(encodes) {
                    if encode.is_none() {
                        held.push(None);
                        continue;
                    }
                    let set = sets[next_set];
                    next_set += 1;
                    held.push(Some(set));
                    write_encode_set(set, copy.source, copy.encode.expect("encode judged"));
                }
            }
            encode_sets.push(held);
        }
        if let ColourStart::LoadSeed(SeedPlan::Decode { copies, .. }) = &planned.start {
            for copy in copies {
                if copy.encode.is_none() {
                    seed_encode_sets.push(None);
                    continue;
                }
                let set = sets[next_set];
                next_set += 1;
                seed_encode_sets.push(Some(set));
                write_encode_set(set, copy.source, copy.encode.expect("encode judged"));
            }
        }
        // The GPU seed's set: the scratch as storage for
        // its decode, judged at chain start against the
        // storage range, or the converted surface sampled
        // through its UNORM view where it is sRGB.
        let gpu_seed_set = gpu_seed.map(|(pipeline, framebuffer)| {
            let set = sets[next_set];
            next_set += 1;
            match &planned.start {
                ColourStart::LoadSeed(SeedPlan::Decode {
                    row_bytes,
                    offset,
                    texel_bytes,
                    ..
                }) => {
                    decode_writes.push((set, buffer_infos.len()));
                    buffer_infos.push(
                        vk::DescriptorBufferInfo::default()
                            .buffer(res.readback_buffer)
                            .offset(0)
                            .range(
                                *offset
                                    + u64::from(planned.stored_height.saturating_sub(1))
                                        * u64::from(*row_bytes)
                                    + u64::from(planned.stored_width) * u64::from(*texel_bytes)
                                    + 3,
                            ),
                    );
                }
                ColourStart::LoadSeed(SeedPlan::Convert { source, .. }) => {
                    convert_writes.push((set, 0, convert_infos.len()));
                    convert_infos.push(
                        vk::DescriptorImageInfo::default()
                            .image_view(if source.kind == ColourKind::Srgb8 {
                                source.present_view
                            } else {
                                source.view
                            })
                            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
                    );
                }
                _ => {}
            }
            (pipeline, set, framebuffer)
        });
        // A sampleable retained image binds as the seed
        // texture itself; only a CPU seed or an unsampleable
        // image copies into the pooled seed image first.
        let seed_view = match &planned.start {
            ColourStart::LoadGpu(colour)
                if planned.start.seed_direct(planned.samples) =>
            {
                colour.view
            }
            _ => res.seed_view,
        };
        let seed_info = vk::DescriptorImageInfo::default()
            .image_view(seed_view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
        let seed_set = seed_pipeline.map(|index| {
            let set = sets[next_set];
            next_set += 1;
            (index, set)
        });
        // The raw expansion: the multisampled attachment
        // sampled per stored texel into the retained grid.
        let expand_set = match planned.expand {
            Some(index) => {
                let set = sets[next_set];
                next_set += 1;
                let expand = &self.state.expands[index];
                let attachments = [staged_colour
                    .image
                    .as_ref()
                    .expect("raw expansion retains")
                    .view];
                let framebuffer_info = vk::FramebufferCreateInfo::default()
                    .render_pass(expand.render_pass)
                    .attachments(&attachments)
                    .width(planned.stored_width)
                    .height(planned.stored_height)
                    .layers(1);
                // SAFETY: framebuffer_info outlives the call
                // and names the retained grid's live view.
                let framebuffer = unsafe { d.create_framebuffer(&framebuffer_info, None) }?;
                res.convert_framebuffers.push(framebuffer);
                Some((index, set, framebuffer))
            }
            None => None,
        };
        debug_assert_eq!(next_set, sets.len());
        let expand_info = vk::DescriptorImageInfo::default()
            .image_view(res.msaa_view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
        let writes_started = std::time::Instant::now();
        let mut writes: Vec<vk::WriteDescriptorSet> = Vec::with_capacity(
            set_plan.writes as usize
                + convert_writes.len()
                + patch_writes.len()
                + decode_writes.len()
                + usize::from(seed_set.is_some())
                + usize::from(expand_set.is_some()),
        );
        let mut buffer_at = 0usize;
        for (group, sets) in set_plan.groups.iter().zip(&group_sets) {
            for (set, binding, _, _, ty) in &group.bindings {
                // Group sets are 0, 1 and 3 in that order.
                let slot = if *set == 3 { 2 } else { *set as usize };
                writes.push(
                    vk::WriteDescriptorSet::default()
                        .dst_set(sets[slot])
                        .dst_binding(*binding)
                        .descriptor_type(*ty)
                        .buffer_info(std::slice::from_ref(&buffer_infos[buffer_at])),
                );
                buffer_at += 1;
            }
            if group.needs_dest {
                writes.push(
                    vk::WriteDescriptorSet::default()
                        .dst_set(sets[2])
                        .dst_binding(1)
                        .descriptor_type(if planned.dest_input {
                            vk::DescriptorType::INPUT_ATTACHMENT
                        } else {
                            vk::DescriptorType::SAMPLED_IMAGE
                        })
                        .image_info(std::slice::from_ref(&dest_info)),
                );
            }
        }
        let mut image_at = 0usize;
        for (&rep, set) in set_plan.texture_sets.iter().zip(&texture_sets) {
            for (binding, _, _) in &planned.draws[rep].textures {
                writes.push(
                    vk::WriteDescriptorSet::default()
                        .dst_set(*set)
                        .dst_binding(*binding)
                        .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                        .image_info(std::slice::from_ref(&image_infos[image_at])),
                );
                writes.push(
                    vk::WriteDescriptorSet::default()
                        .dst_set(*set)
                        .dst_binding(binding + 1)
                        .descriptor_type(vk::DescriptorType::SAMPLER)
                        .image_info(std::slice::from_ref(&image_infos[image_at])),
                );
                image_at += 1;
            }
        }
        debug_assert_eq!(writes.len(), set_plan.writes as usize);
        for (set, binding, info) in &convert_writes {
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(*set)
                    .dst_binding(*binding)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .image_info(std::slice::from_ref(&convert_infos[*info])),
            );
        }
        for (set, binding, ty, info) in &patch_writes {
            let write = vk::WriteDescriptorSet::default()
                .dst_set(*set)
                .dst_binding(*binding)
                .descriptor_type(*ty);
            writes.push(if *ty == vk::DescriptorType::STORAGE_BUFFER {
                write.buffer_info(std::slice::from_ref(&buffer_infos[*info]))
            } else {
                write.image_info(std::slice::from_ref(&convert_infos[*info]))
            });
        }
        for (set, info) in &decode_writes {
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(*set)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(std::slice::from_ref(&buffer_infos[*info])),
            );
        }
        if let Some((_, set)) = seed_set {
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .image_info(std::slice::from_ref(&seed_info)),
            );
        }
        if let Some((_, set, _)) = expand_set {
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .image_info(std::slice::from_ref(&expand_info)),
            );
        }
        if !writes.is_empty() {
            // SAFETY: writes and the infos they borrow outlive
            // the call, and the sets are not in use yet.
            unsafe { d.update_descriptor_sets(&writes, &[]) };
        }

        alloc_update_time += writes_started.elapsed();
        let record_started = std::time::Instant::now();
        let command_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(res.command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: command_info outlives the call.
        let command = unsafe { d.allocate_command_buffers(&command_info) }?[0];
        let begin_info = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: the command buffer was just allocated.
        unsafe { d.begin_command_buffer(command, &begin_info) }?;
        let adopted_colour = match &planned.start {
            ColourStart::LoadGpu(colour) if planned.adopt_colour => Some(*colour),
            _ => None,
        };
        let store_image = staged
            .image
            .as_ref()
            .map(|image| image.image)
            .or_else(|| {
                planned
                    .adopt_depth
                    .then(|| planned.depth_load.expect("adopted depth loads").1)
            });
        let store_colour = staged_colour
            .image
            .as_ref()
            .map(|image| (image.image, image.initialized))
            .or_else(|| adopted_colour.map(|colour| (colour.image, true)));
        let colour_attachment = if planned.raw_msaa {
            res.colour_image
        } else {
            staged_colour
                .image
                .as_ref()
                .map(|image| image.image)
                .or_else(|| adopted_colour.map(|colour| colour.image))
                .unwrap_or(res.colour_image)
        };
        let depth_attachment = staged
            .image
            .as_ref()
            .map(|image| image.image)
            .or_else(|| {
                planned
                    .adopt_depth
                    .then(|| planned.depth_load.expect("adopted depth loads").1)
            })
            .unwrap_or(res.depth_image);
        let framebuffer = if res.direct_framebuffer != vk::Framebuffer::null() {
            res.direct_framebuffer
        } else {
            res.framebuffer
        };
        let binds = self.record(
            device,
            &planned,
            &res,
            render_pass,
            framebuffer,
            colour_attachment,
            depth_attachment,
            command,
            &draw_sets,
            &set_plan.offsets,
            &convert_sets,
            &patch_sets,
            &encode_sets,
            &seed_encode_sets,
            seed_offset,
            store_image,
            store_colour,
            seed_set,
            gpu_seed_set,
            resume_pass,
            alpha_fix,
            expand_set,
        );
        // SAFETY: recording continues on the live command buffer.
        unsafe { d.end_command_buffer(command) }?;
        let record_time = record_started.elapsed();
        self.state.submit_split.set_plan += set_plan_time;
        self.state.submit_split.alloc_update += alloc_update_time;
        self.state.submit_split.arena_write += arena_write_time;
        self.state.submit_split.record += record_time;

        // Recording only: the caller submits through
        // `flush_flights` in pass order, so queue order - and
        // every barrier's cross-submission edge - is unchanged
        // whether a pass submits at once or with its batch.
        res.command = command;
        let colour_ref = staged_colour
            .image
            .as_ref()
            .map(|image| image.reference(planned.guest_format))
            .or(adopted_colour);
        debug_assert_eq!(planned.arena_bytes.total(), planned.arena.len() as u64);
        let stats = SceneStats {
            sets: sets.len() as u64,
            sets_reused,
            writes: writes.len() as u64,
            fallback_groups: set_plan.fallback_groups as u64,
            fallback_draws: set_plan.fallback_draws as u64,
            arena_bytes: planned.arena_bytes,
            sa_dedup_hits: planned.sa_dedup_hits,
            sa_dedup_bytes: planned.sa_dedup_bytes,
            window_dedup_hits: planned.window_dedup_hits,
            window_dedup_bytes: planned.window_dedup_bytes,
            depth_dedup_hits: planned.depth_dedup_hits,
            depth_dedup_bytes: planned.depth_dedup_bytes,
            depth_unused_pixels: if planned.depth_unused {
                u64::from(planned.width)
                    * u64::from(planned.height)
                    * u64::from(planned.samples)
            } else {
                0
            },
            depth_unused_passes: u64::from(planned.depth_unused),
            colour_store_unread_pixels: if colour_store_unread(
                planned.depth_only,
                planned.retain_colour,
                planned.readback,
            ) {
                u64::from(planned.width) * u64::from(planned.height)
            } else {
                0
            },
            colour_store_unread_passes: u64::from(colour_store_unread(
                planned.depth_only,
                planned.retain_colour,
                planned.readback,
            )),
            binds,
        };
        // The submit lists are dead once recording ends:
        // they return cleared for the next scene, with
        // the set plan's own buffers.
        set_spares.absorb(set_plan);
        self.state.set_plan_spares = set_spares;
        recycle(&mut spares.attach_views, attach_views);
        recycle(&mut spares.layouts, layouts);
        recycle(&mut spares.group_sets, group_sets);
        recycle(&mut spares.texture_sets, texture_sets);
        recycle(&mut spares.draw_sets, draw_sets);
        recycle(&mut spares.convert_sets, convert_sets);
        recycle(&mut spares.patch_sets, patch_sets);
        recycle(&mut spares.encode_sets, encode_sets);
        recycle(&mut spares.seed_encode_sets, seed_encode_sets);
        recycle(&mut spares.patch_writes, patch_writes);
        recycle(&mut spares.buffer_infos, buffer_infos);
        recycle(&mut spares.image_infos, image_infos);
        recycle(&mut spares.convert_infos, convert_infos);
        recycle(&mut spares.convert_writes, convert_writes);
        recycle(&mut spares.decode_writes, decode_writes);
        self.state.submit_spares = spares;
        // The scene's sets hold with its resources for
        // the next scene of the same spelling; an empty
        // spelling left the held sets standing above.
        if !sets.is_empty() {
            res.held_sets = sets;
        }
        // Register the pass in the surface stores now, at
        // submission, in the order its finish used to: the
        // depth store stages where the next pass's load or
        // sample already finds it, and the retirements drop
        // overlapped surfaces from lookup before the next
        // pass can name them. Retired images wait in the
        // graveyard for the drain, as this submission may
        // still name them. An in-place depth load takes its
        // surface out of whichever store holds the exact
        // image and registers it back under the store key;
        // an in-place colour load likewise leaves the
        // retained store, its ownership held by the flight.
        let adopted_depth = if planned.adopt_depth {
            let (key, image, _) = planned.depth_load.expect("adopted depth loads");
            if self
                .state
                .pending_depth
                .peek(&key)
                .is_some_and(|held| held.image == image)
            {
                self.state.pending_depth.take(&key)
            } else if self
                .state
                .depth
                .peek(&key)
                .is_some_and(|held| held.image == image)
            {
                self.state.depth.take(&key)
            } else {
                None
            }
        } else {
            None
        };
        debug_assert!(!planned.adopt_depth || adopted_depth.is_some());
        let adopted_colour = register_pass(
            &mut self.state.pending_depth,
            &mut self.state.depth,
            &mut self.state.sampled_depth,
            &mut self.state.retained,
            &mut self.graveyard.depth,
            &mut self.graveyard.colour,
            PassRegistration {
                depth_store: planned.depth_store,
                depth_sample_store: planned.depth_sample_store,
                depth_payload: staged.image.take().or(adopted_depth),
                stencil_addr: planned.stencil_addr,
                depth_bytes: depth_bytes(planned.width, planned.height, planned.samples),
                depth_load: planned.depth_load.map(|(key, _, _)| key),
                colour_write: planned
                    .writes_colour
                    .then_some((planned.colour_addr, planned.colour_range)),
                adopt_colour: match &planned.start {
                    ColourStart::LoadGpu(colour) if planned.adopt_colour => {
                        Some(colour.image)
                    }
                    _ => None,
                },
            },
        );
        Ok(InFlight {
            stats,
            planned,
            res,
            staged_colour,
            adopted_colour: StagedColourImage {
                device: d.clone(),
                image: adopted_colour,
            },
            colour_ref,
            readback_size,
        })
    }

    /// Wait one submitted scene's fence (unless the caller
    /// already waited every fence together) and confirm
    /// what submission already registered: texture uploads
    /// move into the retained cache, the retained colour
    /// hands on, and the readback crosses. Depth staging
    /// and retirements landed at submission, so nothing
    /// here re-stages or re-retires a surface a later pass
    /// already planned against.
    pub(super) fn finish_scene(
        &mut self,
        device: &Device,
        flight: InFlight,
        waited: bool,
    ) -> Result<(Vec<u8>, Option<ColourImage>), VulkanError> {
        // Binding order is drop order reversed: on an
        // error return the resources idle the submission
        // before either colour guard destroys its image.
        let InFlight {
            mut adopted_colour,
            mut staged_colour,
            mut res,
            mut planned,
            colour_ref: _,
            readback_size,
            stats: _,
        } = flight;
        let d = device.handle().clone();
        if !res.submitted {
            res.submitted = true;
            let commands = [res.command];
            let submit = vk::SubmitInfo::default().command_buffers(&commands);
            let _queue = device.lock_queue();
            // SAFETY: as `flush_flights`, for this one scene.
            unsafe { d.queue_submit(device.graphics_queue(), &[submit], res.fence) }?;
        }
        if !waited {
            // SAFETY: the fence was submitted on this device and
            // nothing has waited or reset it since.
            unsafe { d.wait_for_fences(&[res.fence], true, u64::MAX) }?;
        }
        res.submitted = false;
        // The fence proves this scene done, so its uploads
        // move into the retained cache. Whatever they evict
        // waits in the graveyard: a later pass in the chain
        // may have planned a hit on the evicted image, and
        // only the chain's drain proves it unnamed. A scene
        // that failed before the fence retains nothing: its
        // uploads die with `res` as they always did.
        for (index, texture) in planned.textures.iter_mut().enumerate() {
            let Some(key) = texture.cache_key else {
                continue;
            };
            if texture.cached.is_some() {
                continue;
            }
            let (image, memory, view) = res.textures[index];
            res.cached_textures[index] = true;
            let evicted = self.state.textures.insert(
                key,
                texture.source_len,
                texture.source_id.take(),
                texture.upload_bytes,
                CachedTextureImage {
                    image,
                    memory,
                    view,
                },
            );
            self.graveyard.textures.extend(evicted);
        }
        // The depth store, sampled retention and overlap
        // retirements registered at submission, before any
        // later pass planned; the fence only proves the GPU
        // work behind them done. A later refusal still
        // discards the staged stores uncommitted and
        // invalidates the named surfaces whole.
        // Only a pass the chain marked for the CPU reads
        // back; the rest hand their retained image on and
        // their pixels never cross.
        let mut pixels = if planned.readback {
            // SAFETY: the readback mapping is host-visible
            // and coherent, sized for the copy, and the
            // fence proves the copy finished.
            unsafe {
                std::slice::from_raw_parts(
                    res.mapped[2] as *const u8,
                    readback_size as usize
                )
                .to_vec()
            }
        } else {
            Vec::new()
        };
        fix_alpha_not_stored(planned.guest_format, &mut pixels);
        if planned.scale > 1 && !pixels.is_empty() {
            // The scaled attachment box-resolves to the
            // guest extent: writeback, present and the
            // retained CPU surface all name that extent.
            pixels = box_downscale_2x(
                &pixels,
                planned.width / planned.scale,
                planned.height / planned.scale,
                planned.colour == ColourKind::Srgb8,
            );
        }
        let mut retained = staged_colour
            .image
            .take()
            .or_else(|| adopted_colour.image.take());
        if let Some(image) = &mut retained {
            image.initialized = true;
        }
        recycle_scene_resources(&d, &mut self.pooled, &mut self.convert_pool, res);
        self.state.spares.absorb_scene(&mut planned);
        if !waited {
            // A single scene waited its own fence, so the
            // graveyard empties here; a chain's drain does
            // it once every flight finished.
            self.flush_graveyard();
        }
        Ok((pixels, retained))
    }

    /// Wait every in-flight fence together, then finish the
    /// passes in submission order into their target entries
    /// and empty the graveyard the drain just proved
    /// unnamed. One wait for the chain instead of one a
    /// pass: the GPU runs the passes back to back while
    /// the CPU planned ahead, and only the chain's end, a
    /// refusal, or an error forces this early. On a flush,
    /// fence or finish error the flights still held drop -
    /// idling the device through their resources - before
    /// the error returns, so no caller recycles live colour,
    /// invalidates the chain or flushes the graveyard under
    /// a submission still naming those images.
    pub(super) fn drain_flights(
        &mut self,
        device: &Device,
        flights: &mut Vec<(Option<usize>, InFlight)>,
        targets: &mut [GxmChainTarget],
        live: &mut [LiveColour],
    ) -> Result<(std::time::Duration, std::time::Duration), VulkanError> {
        let mut split = (std::time::Duration::ZERO, std::time::Duration::ZERO);
        idle_flights_on_error(flights, |flights| -> Result<(), VulkanError> {
            split = self.drain_flights_waited(device, flights, targets, live)?;
            Ok(())
        })?;
        Ok(split)
    }

    /// The drain split for the timing line: fence wait
    /// against finish CPU, so a held chain proves whether
    /// its GPU work overlapped the guest frame.
    fn drain_flights_waited(
        &mut self,
        device: &Device,
        flights: &mut Vec<(Option<usize>, InFlight)>,
        targets: &mut [GxmChainTarget],
        live: &mut [LiveColour],
    ) -> Result<(std::time::Duration, std::time::Duration), VulkanError> {
        let finish_started = std::time::Instant::now();
        if flights.is_empty() {
            self.flush_graveyard();
            return Ok((std::time::Duration::ZERO, finish_started.elapsed()));
        }
        flush_flights(device, flights)?;
        // Only the last fence was submitted with the batch;
        // queue order proves every earlier pass done with it.
        let fence = flights
            .last()
            .expect("flights checked non-empty")
            .1
            .res
            .fence;
        let fence_started = std::time::Instant::now();
        // SAFETY: the fence was submitted on this device and
        // has not been waited or reset since.
        unsafe {
            device
                .handle()
                .wait_for_fences(&[fence], true, u64::MAX)
        }?;
        let fence_wait = fence_started.elapsed();
        for (index, flight) in flights.drain(..) {
            let (pixels, retained) = self.finish_scene(device, flight, true)?;
            // A depth-only flight names no target entry
            // and no live slot: its depth registered at
            // submission and nothing colour-shaped lands.
            if let Some(index) = index {
                if !pixels.is_empty() {
                    targets[index].rgba = pixels.into();
                    // A raw readback is the resolved picture,
                    // not the stored sample grid the live slot
                    // names: only materialised grid bytes may
                    // stand as its CPU image.
                    if !targets[index].raw_msaa {
                        live[index].cpu = Some(targets[index].rgba.clone());
                    }
                }
                live[index].owned = retained;
            }
        }
        self.flush_graveyard();
        Ok((fence_wait, finish_started.elapsed() - fence_wait))
    }

}

