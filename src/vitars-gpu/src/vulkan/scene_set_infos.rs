//! Building every descriptor info a scene's sets bind
//! and writing the sets whole: group uniforms and
//! texture images first, then the destination,
//! conversion, patch, encode, seed and expand infos
//! in set order, so the write list borrows infos that
//! no reallocation can move.
//! Recorded split of `scene.rs` (the restructure's
//! ownership and chain slice, `docs/vulkan-restructure.md`,
//! gate 3).

use super::VulkanError;
use super::descriptor_plan::SceneSetPlan;
use super::descriptor_scene::write_scene_sets;
use super::descriptors::take_cleared;
use super::scene_converted_pool::converted_framebuffer;
use super::scene_depth_image::plane_aspect_view;
use super::scene_plan::ColourStart;
use super::scene_plan::SeedPlan;
use super::scene_plan_scene::PlannedScene;
use super::scene_plan_surface::ColourRef;
use super::scene_plan_surface::GuestEncodeSpec;
use super::scene_plan_texture::ColourSamplePlan;
use super::scene_renderer::GxmSceneRenderer;
use super::scene_resources::SceneResources;
use super::scene_resources::StagedColourImage;
use super::scene_resources::SubmitSpares;
use super::translate::ColourKind;
use ash::vk;

/// One scene's descriptor infos and the set lists
/// recording binds by them, with the write count and
/// the info-and-write time the submit split records.
/// The lists return to the spares once recording ends.
pub(crate) struct SceneSetInfos {
    pub(crate) convert_sets: Vec<Option<(vk::DescriptorSet, vk::Framebuffer)>>,
    pub(crate) patch_sets: Vec<Vec<vk::DescriptorSet>>,
    pub(crate) encode_sets: Vec<Vec<Option<vk::DescriptorSet>>>,
    pub(crate) seed_encode_sets: Vec<Option<vk::DescriptorSet>>,
    pub(crate) gpu_seed_set: Option<(usize, vk::DescriptorSet, vk::Framebuffer)>,
    pub(crate) seed_set: Option<(usize, vk::DescriptorSet)>,
    pub(crate) expand_set: Option<(usize, vk::DescriptorSet, vk::Framebuffer)>,
    pub(crate) buffer_infos: Vec<vk::DescriptorBufferInfo>,
    pub(crate) image_infos: Vec<vk::DescriptorImageInfo>,
    pub(crate) convert_infos: Vec<vk::DescriptorImageInfo>,
    pub(crate) convert_writes: Vec<(vk::DescriptorSet, u32, usize)>,
    pub(crate) patch_writes: Vec<(vk::DescriptorSet, u32, vk::DescriptorType, usize)>,
    pub(crate) decode_writes: Vec<(vk::DescriptorSet, usize)>,
    pub(crate) writes_len: usize,
    pub(crate) infos_time: std::time::Duration,
}

impl GxmSceneRenderer {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build_scene_set_infos(
        &mut self,
        d: &ash::Device,
        planned: &PlannedScene,
        set_plan: &SceneSetPlan,
        sets: &[vk::DescriptorSet],
        group_sets: &[[vk::DescriptorSet; 3]],
        texture_sets: &[vk::DescriptorSet],
        convert_count: usize,
        gpu_seed: Option<(usize, vk::Framebuffer)>,
        seed_pipeline: Option<usize>,
        direct_colour: Option<vk::ImageView>,
        staged_colour: &StagedColourImage,
        attach_views: &[Option<vk::ImageView>],
        res: &mut SceneResources,
        spares: &mut SubmitSpares,
    ) -> Result<SceneSetInfos, VulkanError> {
        let mut convert_sets = take_cleared(&mut spares.convert_sets);
        convert_sets.reserve(planned.textures.len());
        let infos_started = std::time::Instant::now();
        // Infos first, whole, so the writes below can borrow
        // them without a reallocation moving what they name;
        // capacities are the plan's own counts, so no vec
        // here grows by doubling through a scene's draws.
        let uniform_count: usize = set_plan
            .groups
            .iter()
            .map(|group| group.bindings.len())
            .sum();
        let bound_count: usize = set_plan
            .texture_sets
            .iter()
            .map(|&rep| planned.draws[rep].textures.len())
            .sum();
        let mut buffer_infos = take_cleared(&mut spares.buffer_infos);
        buffer_infos.reserve(uniform_count);
        let mut image_infos = take_cleared(&mut spares.image_infos);
        image_infos.reserve(bound_count);
        for group in &set_plan.groups {
            for binding in &group.bindings {
                buffer_infos.push(
                    vk::DescriptorBufferInfo::default()
                        .buffer(res.ring.arena_buffer())
                        .offset(binding.offset)
                        .range(binding.range),
                );
            }
        }
        for &rep in &set_plan.texture_sets {
            for held in &planned.draws[rep].textures {
                image_infos.push(
                    vk::DescriptorImageInfo::default()
                        .sampler(held.sampler)
                        .image_view(res.textures[held.texture].view)
                        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
                );
            }
        }
        let mut infos_time = infos_started.elapsed();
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
        let mut convert_infos = take_cleared(&mut spares.convert_infos);
        convert_infos.reserve(convert_count * 2);
        let mut convert_writes = take_cleared(&mut spares.convert_writes);
        convert_writes.reserve(convert_count * 2);
        let mut decode_writes = take_cleared(&mut spares.decode_writes);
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
                let attach_view = attach_views[index].unwrap_or(res.textures[index].view);
                let converted = res.converted_at[index].expect("shader conversion converted");
                let framebuffer = converted_framebuffer(
                    d,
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
                        .buffer(res.ring.readback_buffer())
                        .offset(0)
                        .range(
                            *offset
                                + u64::from(texture.height.saturating_sub(1))
                                    * u64::from(*row_bytes)
                                + u64::from(texture.width) * u64::from(*texel_bytes)
                                + 3,
                        ),
                );
                let attach_view = attach_views[index].unwrap_or(res.textures[index].view);
                let converted = res.converted_at[index].expect("guest decode converted");
                let framebuffer = converted_framebuffer(
                    d,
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
                let view = plane_aspect_view(d, sample.source, sample.source_format, aspect)?;
                res.convert_views.push(view);
                convert_writes.push((set, binding, convert_infos.len()));
                convert_infos.push(
                    vk::DescriptorImageInfo::default()
                        .image_view(view)
                        .image_layout(vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL),
                );
            }
            let attach_view = res.textures[index].view;
            let converted = res.converted_at[index].expect("depth conversion converted");
            let framebuffer = converted_framebuffer(
                d,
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
        let mut patch_sets = take_cleared(&mut spares.patch_sets);
        patch_sets.reserve(planned.textures.len());
        let mut patch_writes = take_cleared(&mut spares.patch_writes);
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
                            .buffer(res.ring.readback_buffer())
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
                            .buffer(res.ring.arena_buffer())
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
                        let view = plane_aspect_view(
                            d,
                            group.group.source.image,
                            group.group.source.format,
                            aspect,
                        )?;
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
        let mut encode_sets = take_cleared(&mut spares.encode_sets);
        encode_sets.reserve(planned.textures.len());
        let mut seed_encode_sets = take_cleared(&mut spares.seed_encode_sets);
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
                        .buffer(res.ring.readback_buffer())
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
            if let Some(ColourSamplePlan::Byte {
                copies, encodes, ..
            }) = &texture.colour_sample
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
                            .buffer(res.ring.readback_buffer())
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
            ColourStart::LoadGpu(colour) if planned.start.seed_direct(planned.samples) => {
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
        let (writes_len, writes_time) = write_scene_sets(
            d,
            planned.dest_input,
            |rep| planned.draws[rep].textures.as_slice(),
            set_plan,
            group_sets,
            texture_sets,
            &buffer_infos,
            &image_infos,
            &dest_info,
            &convert_writes,
            &convert_infos,
            &patch_writes,
            &decode_writes,
            seed_set,
            &seed_info,
            expand_set,
            &expand_info,
        );
        infos_time += writes_time;
        Ok(SceneSetInfos {
            convert_sets,
            patch_sets,
            encode_sets,
            seed_encode_sets,
            gpu_seed_set,
            seed_set,
            expand_set,
            buffer_infos,
            image_infos,
            convert_infos,
            convert_writes,
            patch_writes,
            decode_writes,
            writes_len,
            infos_time,
        })
    }
}
