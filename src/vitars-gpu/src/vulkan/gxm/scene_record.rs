//! Recording a planned scene into a command buffer: uploads,
//! converts, draws and readbacks, in the order the plan named.

use super::*;

impl GxmSceneRenderer {
    pub(super) fn record(
        &self,
        device: &Device,
        planned: &PlannedScene,
        res: &SceneResources,
        render_pass: vk::RenderPass,
        framebuffer: vk::Framebuffer,
        colour_attachment: vk::Image,
        depth_attachment: vk::Image,
        command: vk::CommandBuffer,
        draw_sets: &[[vk::DescriptorSet; 4]],
        draw_offsets: &[([u32; 5], usize)],
        convert_sets: &[Option<(vk::DescriptorSet, vk::Framebuffer)>],
        patch_sets: &[Vec<vk::DescriptorSet>],
        encode_sets: &[Vec<Option<vk::DescriptorSet>>],
        seed_encode_sets: &[Option<vk::DescriptorSet>],
        seed_offset: u64,
        store_image: Option<vk::Image>,
        store_colour: Option<(vk::Image, bool)>,
        seed_set: Option<(usize, vk::DescriptorSet)>,
        gpu_seed_set: Option<(usize, vk::DescriptorSet, vk::Framebuffer)>,
        resume_pass: Option<vk::RenderPass>,
        alpha_fix: Option<(vk::RenderPass, vk::Pipeline, vk::Framebuffer)>,
        expand_set: Option<(usize, vk::DescriptorSet, vk::Framebuffer)>,
    ) -> BindCounts {
        let d = device.handle();
        let binds;
        // SAFETY: recording on the live command buffer; every
        // resource named outlives the submission through its
        // owner: `res` and the staged and adopted colour guards
        // in the flight that carries this recording, the
        // pipeline, sampler, conversion, texture and resident
        // vertex caches, and the retained and depth stores. An
        // image a retirement already took out of those stores
        // while this recording may still name it sits in the
        // graveyard, destroyed or recycled only once the chain
        // drains or an error path drops the flights and idles
        // the device first. The load and conversion sources
        // rest in transfer-source layout, their last write made
        // visible by the writer's store barrier across
        // submissions on the same queue, and the store image
        // registers in its store at submission, before any
        // later pass plans against it.
        unsafe {
            let depth_barrier = |src_stage,
                                 dst_stage,
                                 src_access,
                                 dst_access,
                                 old_layout,
                                 new_layout,
                                 image,
                                 aspect| {
                record_depth_barrier(
                    d, command, src_stage, dst_stage, src_access, dst_access, old_layout,
                    new_layout, image, aspect,
                )
            };
            let colour_barrier = |src_stage,
                                  dst_stage,
                                  src_access,
                                  dst_access,
                                  old_layout,
                                  new_layout,
                                  image| {
                record_colour_barrier(
                    d, command, src_stage, dst_stage, src_access, dst_access, old_layout,
                    new_layout, image,
                )
            };
            let memory_barrier = |src_stage, dst_stage, src_access, dst_access| {
                record_memory_barrier(d, command, src_stage, dst_stage, src_access, dst_access)
            };
            record_window_fills(d, command, planned, res);
            let mut scratch_used = record_conversions(
                self,
                d,
                command,
                planned,
                res,
                convert_sets,
                patch_sets,
                encode_sets,
            );
            scratch_used = record_seed(
                self,
                d,
                command,
                planned,
                res,
                colour_attachment,
                seed_encode_sets,
                seed_offset,
                gpu_seed_set,
                scratch_used,
            );

            // The seed copy precedes the texture barriers:
            // a pass may sample the very surface it composes
            // onto, and the copy must read that image in its
            // resting layout before a direct bind moves it
            // to shader-read.
            record_texture_uploads(d, command, planned, res);

            // Depth load: the retained surface copied into the
            // attachment whole, then handed to the pass in
            // attachment layout for its LOAD operations. The
            // retained image itself stays in transfer-source
            // layout for the next load.
            if planned.adopt_depth {
                // In place, as colour: resting layout to
                // attachment layout, LOAD reads it there.
                depth_barrier(
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                        | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
                    vk::AccessFlags::TRANSFER_READ,
                    vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                        | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                    depth_attachment,
                    depth_aspect(planned.depth_format),
                );
            } else if let Some((_, source, _)) = planned.depth_load {
                // The retained image rests in transfer-source
                // layout; this states the store copy's write
                // against the load copy's read across submissions.
                depth_barrier(
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::TRANSFER_READ,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    source,
                    depth_aspect(planned.depth_format),
                );
                depth_barrier(
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::empty(),
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    depth_attachment,
                    depth_aspect(planned.depth_format),
                );
                d.cmd_copy_image(
                    command,
                    source,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    depth_attachment,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &depth_copy_regions(planned.depth_format, planned.width, planned.height),
                );
                depth_barrier(
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                        | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                        | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                    depth_attachment,
                    depth_aspect(planned.depth_format),
                );
            }

            // The F11F11F10 seed's alpha lane, forced to
            // one in place before the guest draws compose
            // onto the surface: the attachment rests in
            // attachment layout from its seed, and the
            // alpha-only write mask preserves the RGB
            // halves exactly.
            if let Some((alpha_pass, alpha_pipeline, alpha_framebuffer)) = alpha_fix {
                let clears = [vk::ClearValue {
                    color: vk::ClearColorValue { float32: [0.0; 4] },
                }];
                let pass_begin = vk::RenderPassBeginInfo::default()
                    .render_pass(alpha_pass)
                    .framebuffer(alpha_framebuffer)
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D {
                            width: planned.width,
                            height: planned.height,
                        },
                    })
                    .clear_values(&clears);
                d.cmd_begin_render_pass(command, &pass_begin, vk::SubpassContents::INLINE);
                d.cmd_bind_pipeline(command, vk::PipelineBindPoint::GRAPHICS, alpha_pipeline);
                d.cmd_set_viewport(
                    command,
                    0,
                    &[vk::Viewport {
                        x: 0.0,
                        y: 0.0,
                        width: planned.width as f32,
                        height: planned.height as f32,
                        min_depth: 0.0,
                        max_depth: 1.0,
                    }],
                );
                d.cmd_set_scissor(
                    command,
                    0,
                    &[vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D {
                            width: planned.width,
                            height: planned.height,
                        },
                    }],
                );
                d.cmd_draw(command, 3, 1, 0, 0);
                d.cmd_end_render_pass(command);
            }

            // Self windows the reader sees as the pass
            // found them convert before the pass, from
            // the seeded attachment or the clear
            // materialised into it; the pass then loads
            // the attachment either way.
            if !planned.self_start.is_empty() {
                if let ColourStart::Clear(clear) = planned.start {
                    colour_barrier(
                        vk::PipelineStageFlags::TOP_OF_PIPE,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::AccessFlags::empty(),
                        vk::AccessFlags::TRANSFER_WRITE,
                        vk::ImageLayout::UNDEFINED,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        colour_attachment,
                    );
                    let range = vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    };
                    d.cmd_clear_color_image(
                        command,
                        colour_attachment,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &vk::ClearColorValue {
                            float32: planned.colour.clear_value(clear),
                        },
                        &[range],
                    );
                    colour_barrier(
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::FRAGMENT_SHADER,
                        vk::AccessFlags::TRANSFER_WRITE,
                        vk::AccessFlags::SHADER_READ,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        colour_attachment,
                    );
                } else {
                    colour_barrier(
                        vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                        vk::PipelineStageFlags::FRAGMENT_SHADER,
                        vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                        vk::AccessFlags::SHADER_READ,
                        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        colour_attachment,
                    );
                }
                for &index in &planned.self_start {
                    record_self_convert(self, d, command, planned, res, convert_sets, index);
                }
                colour_barrier(
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags::SHADER_READ,
                    vk::AccessFlags::COLOR_ATTACHMENT_READ
                        | vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    colour_attachment,
                );
            }

            let clears = [
                vk::ClearValue {
                    color: if planned.colour == ColourKind::Raw64 {
                        vk::ClearColorValue { uint32: [0; 4] }
                    } else {
                        vk::ClearColorValue {
                        // Ignored under LOAD; named only for CLEAR.
                        float32: match planned.start {
                            ColourStart::Clear(clear) => planned.colour.clear_value(clear),
                            ColourStart::LoadGpu(_)
                            | ColourStart::LoadCpu(_)
                            | ColourStart::LoadSeed(_) => [0.0; 4],
                        },
                        }
                    },
                },
                vk::ClearValue {
                    depth_stencil: vk::ClearDepthStencilValue {
                        depth: planned.depth_clear,
                        stencil: planned.stencil_clear as u32,
                    },
                },
            ];
            // A depth-only pass clears its sole attachment,
            // the depth-stencil value alone; a depthless
            // pass clears colour alone.
            let clears: &[vk::ClearValue] = if planned.depth_only {
                &clears[1..]
            } else if planned.depth_unused {
                &clears[..1]
            } else {
                &clears
            };
            let pass_begin = vk::RenderPassBeginInfo::default()
                .render_pass(render_pass)
                .framebuffer(framebuffer)
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent: vk::Extent2D {
                        width: planned.width,
                        height: planned.height,
                    },
                })
                .clear_values(clears);
            d.cmd_begin_render_pass(command, &pass_begin, vk::SubpassContents::INLINE);
            // The multisampled composition seed: every sample
            // starts from the retained texel, so the guest draws
            // compose onto it and the resolve returns uncovered
            // texels exactly as retained.
            if let Some((index, set)) = seed_set {
                let seed = &self.state.seed_pipelines[index];
                d.cmd_bind_pipeline(command, vk::PipelineBindPoint::GRAPHICS, seed.pipeline);
                d.cmd_bind_descriptor_sets(
                    command,
                    vk::PipelineBindPoint::GRAPHICS,
                    seed.layout,
                    0,
                    &[set],
                    &[],
                );
                d.cmd_set_viewport(
                    command,
                    0,
                    &[vk::Viewport {
                        x: 0.0,
                        y: 0.0,
                        width: planned.width as f32,
                        height: planned.height as f32,
                        min_depth: 0.0,
                        max_depth: 1.0,
                    }],
                );
                d.cmd_set_scissor(
                    command,
                    0,
                    &[vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D {
                            width: planned.width,
                            height: planned.height,
                        },
                    }],
                );
                d.cmd_draw(command, 3, 1, 0, 0);
            }
            binds = record_draws(
                self,
                d,
                command,
                planned,
                res,
                framebuffer,
                colour_attachment,
                draw_sets,
                draw_offsets,
                convert_sets,
                resume_pass,
                clears,
            );
            d.cmd_end_render_pass(command);

            // Direct samples return their retained image to
            // its resting transfer-source layout, so the
            // next composition, sample or materialisation
            // finds it where it expects.
            let mut returned: Vec<vk::Image> = Vec::new();
            for (texture, (image, _, _)) in planned.textures.iter().zip(&res.textures) {
                if texture.direct && !returned.contains(image) {
                    returned.push(*image);
                    colour_barrier(
                        vk::PipelineStageFlags::VERTEX_SHADER
                            | vk::PipelineStageFlags::FRAGMENT_SHADER,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::AccessFlags::SHADER_READ,
                        vk::AccessFlags::TRANSFER_READ,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        *image,
                    );
                }
            }

            // A directly bound seed image returns to its
            // resting layout too, unless a direct sample of
            // the same image already returned it above.
            if planned.start.seed_direct(planned.samples)
                && let ColourStart::LoadGpu(colour) = &planned.start
                && !planned
                    .textures
                    .iter()
                    .zip(&res.textures)
                    .any(|(texture, (image, _, _))| {
                        texture.direct && *image == colour.image
                    })
            {
                colour_barrier(
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::SHADER_READ,
                    vk::AccessFlags::TRANSFER_READ,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    colour.image,
                );
            }

            // A raw pass expands its samples into the
            // retained grid, each stored texel loading its
            // own sample; the resolved picture beside it
            // is the readback and present form.
            if let Some((index, set, expand_framebuffer)) = expand_set
                && let Some((retained, initialized)) = store_colour
            {
                colour_barrier(
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                    vk::AccessFlags::SHADER_READ,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    res.msaa_image,
                );
                colour_barrier(
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    if initialized {
                        vk::AccessFlags::TRANSFER_READ
                    } else {
                        vk::AccessFlags::empty()
                    },
                    vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                    if initialized {
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL
                    } else {
                        vk::ImageLayout::UNDEFINED
                    },
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    retained,
                );
                let expand = &self.state.expands[index];
                let pass_begin = vk::RenderPassBeginInfo::default()
                    .render_pass(expand.render_pass)
                    .framebuffer(expand_framebuffer)
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D {
                            width: planned.stored_width,
                            height: planned.stored_height,
                        },
                    });
                d.cmd_begin_render_pass(command, &pass_begin, vk::SubpassContents::INLINE);
                d.cmd_bind_pipeline(command, vk::PipelineBindPoint::GRAPHICS, expand.pipeline);
                d.cmd_bind_descriptor_sets(
                    command,
                    vk::PipelineBindPoint::GRAPHICS,
                    expand.layout,
                    0,
                    &[set],
                    &[],
                );
                d.cmd_set_viewport(
                    command,
                    0,
                    &[vk::Viewport {
                        x: 0.0,
                        y: 0.0,
                        width: planned.stored_width as f32,
                        height: planned.stored_height as f32,
                        min_depth: 0.0,
                        max_depth: 1.0,
                    }],
                );
                d.cmd_set_scissor(
                    command,
                    0,
                    &[vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D {
                            width: planned.stored_width,
                            height: planned.stored_height,
                        },
                    }],
                );
                d.cmd_draw(command, 3, 1, 0, 0);
                d.cmd_end_render_pass(command);
                colour_barrier(
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                    vk::AccessFlags::TRANSFER_READ,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    retained,
                );
                colour_barrier(
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags::SHADER_READ,
                    vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    res.msaa_image,
                );
            }

            // The colour attachment rests in transfer-source
            // layout for composition, sampling or the next
            // frame: it is the retained image itself where the
            // pass retained, so nothing copies out whole; to
            // the CPU only where the final picture or a small
            // writeback needs the bytes. A pass neither
            // retains nor reads back copies nothing.
            if planned.readback || store_colour.is_some() {
                colour_barrier(
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                    vk::AccessFlags::TRANSFER_READ,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    colour_attachment,
                );
                if let Some((retained, initialized)) = store_colour
                    && retained != colour_attachment
                    && expand_set.is_none()
                {
                    colour_barrier(
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::TRANSFER,
                        if initialized {
                            vk::AccessFlags::TRANSFER_READ
                        } else {
                            vk::AccessFlags::empty()
                        },
                        vk::AccessFlags::TRANSFER_WRITE,
                        if initialized {
                            vk::ImageLayout::TRANSFER_SRC_OPTIMAL
                        } else {
                            vk::ImageLayout::UNDEFINED
                        },
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        retained,
                    );
                    d.cmd_copy_image(
                        command,
                        colour_attachment,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        retained,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &[vk::ImageCopy::default()
                            .src_subresource(vk::ImageSubresourceLayers {
                                aspect_mask: vk::ImageAspectFlags::COLOR,
                                mip_level: 0,
                                base_array_layer: 0,
                                layer_count: 1,
                            })
                            .dst_subresource(vk::ImageSubresourceLayers {
                                aspect_mask: vk::ImageAspectFlags::COLOR,
                                mip_level: 0,
                                base_array_layer: 0,
                                layer_count: 1,
                            })
                            .extent(vk::Extent3D {
                                width: planned.width,
                                height: planned.height,
                                depth: 1,
                            })],
                    );
                    colour_barrier(
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::AccessFlags::TRANSFER_WRITE,
                        vk::AccessFlags::TRANSFER_READ,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        retained,
                    );
                }
                if planned.readback {
                    // The scratch buffer's last byte-view read
                    // orders before this write reuses it.
                    if scratch_used {
                        memory_barrier(
                            vk::PipelineStageFlags::TRANSFER
                                | vk::PipelineStageFlags::FRAGMENT_SHADER
                                | vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::PipelineStageFlags::TRANSFER,
                            vk::AccessFlags::TRANSFER_READ
                                | vk::AccessFlags::SHADER_READ
                                | vk::AccessFlags::SHADER_WRITE,
                            vk::AccessFlags::TRANSFER_WRITE,
                        );
                    }
                    d.cmd_copy_image_to_buffer(
                        command,
                        colour_attachment,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        res.readback_buffer,
                        &[vk::BufferImageCopy::default()
                            .image_subresource(vk::ImageSubresourceLayers {
                                aspect_mask: vk::ImageAspectFlags::COLOR,
                                mip_level: 0,
                                base_array_layer: 0,
                                layer_count: 1,
                            })
                            .image_extent(vk::Extent3D {
                                width: planned.width,
                                height: planned.height,
                                depth: 1,
                            })],
                    );
                }
            }

            // Depth store: the attachment is the retained image
            // itself, resting in transfer-source layout for a
            // later load after this barrier; the copy below is
            // only for a pass whose attachment was not retained.
            // The barrier carries the fragment tests' writes to
            // the transfer read.
            if let Some(retained) = store_image {
                depth_barrier(
                    vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                        | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                        | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
                    vk::AccessFlags::TRANSFER_READ,
                    vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    depth_attachment,
                    depth_aspect(planned.depth_format),
                );
                if retained == depth_attachment {
                    // Already resting where a later load expects.
                } else {
                depth_barrier(
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::empty(),
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    retained,
                    depth_aspect(planned.depth_format),
                );
                d.cmd_copy_image(
                    command,
                    depth_attachment,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    retained,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &depth_copy_regions(planned.depth_format, planned.width, planned.height),
                );
                depth_barrier(
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::TRANSFER_READ,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    retained,
                    depth_aspect(planned.depth_format),
                );
                }
            }
        }
        binds
    }
}
