//! Recording the present quad: the retained scene's
//! reuse, descriptor rebind, rewrite and record, with
//! the push constant and seam scale it spells, split
//! from `screen` by responsibility.

use ash::vk;

use super::device::Device;
use super::screen_quad::{ScenePipeline, SceneVertex, VERTEX_STRIDE, pack_vertices};
use super::screen_scene::{SceneDraw, write_mapped};
use crate::present_scale::present_variant;

impl SceneDraw {
    /// Whether this retained scene can present `vertices`
    /// sampling a `width`x`height` texture through `cache`
    /// without recreating anything: same pipeline and layout
    /// (so the descriptor set still names the cache's sampler
    /// under its layout), same texture extent, and room for
    /// the vertices.
    pub(crate) fn reusable(
        &self,
        cache: &ScenePipeline,
        vertices: usize,
        width: u32,
        height: u32,
    ) -> bool {
        self.pipeline == cache.pipeline
            && self.pipeline_layout == cache.pipeline_layout
            && self.texture_width == width
            && self.texture_height == height
            && vertices * VERTEX_STRIDE as usize <= self.vertex_capacity
    }

    /// Rewrite the vertices, and the staging texture when
    /// `texture_rgba` is given. The caller waited the fence
    /// of the last submission naming this scene, so nothing
    /// submitted reads either buffer while this runs.
    /// Whether this scene can present external images through
    /// `cache`: pipeline and vertex room only, as the sampled
    /// view is rewritten per present.
    pub(crate) fn reusable_external(&self, cache: &ScenePipeline, vertices: usize) -> bool {
        self.pipeline == cache.pipeline
            && self.pipeline_layout == cache.pipeline_layout
            && vertices * VERTEX_STRIDE as usize <= self.vertex_capacity
    }

    /// Point the descriptor at `view` (or back at the scene's
    /// own texture when it is that view). The caller waited
    /// the fence of the last submission naming this scene.
    pub(crate) fn bind_view(&mut self, view: vk::ImageView) {
        // Always rewrite: a destroyed view's handle value can be
        // recycled by the next final image, and equality would
        // leave the descriptor naming the destroyed view.
        let image_infos = [vk::DescriptorImageInfo::default()
            .sampler(self.sampler)
            .image_view(view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(self.descriptor_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .image_info(&image_infos),
            vk::WriteDescriptorSet::default()
                .dst_set(self.descriptor_set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .image_info(&image_infos),
        ];
        // SAFETY: writes outlive the call; the set is not in
        // use (fence waited by the caller).
        unsafe { self.res.device.update_descriptor_sets(&writes, &[]) };
        self.bound_view = view;
    }

    /// The scene's own texture view, to bind back after an
    /// external present.
    pub(crate) fn own_view(&self) -> vk::ImageView {
        self.res.texture_view
    }

    pub(crate) fn rewrite(&mut self, vertices: &[SceneVertex], texture_rgba: Option<&[u8]>) {
        write_mapped(self.res.vertex_mapped, &pack_vertices(vertices));
        self.vertex_count = vertices.len() as u32;
        self.vertices.clear();
        self.vertices.extend_from_slice(vertices);
        if let Some(rgba) = texture_rgba {
            write_mapped(self.res.staging_mapped, rgba);
        }
    }

    /// Record the scene into `command`, which the caller has begun:
    /// upload the texture, then clear `framebuffer` to `clear_colour`
    /// (and far depth where `depth_clear` names a pass carrying a
    /// depth attachment) and draw the vertices through `render_pass`.
    /// `source` is the extent of the image the descriptor names -
    /// the scene's own texture, or an external final image whose
    /// extent the retained scene's dummy texture does not carry -
    /// pushed with `filter`, the present filter Settings named, for
    /// the present scaler. The caller ends the
    /// command buffer and owns submission; an offscreen caller
    /// records its copy-out after this, a presenting caller leaves
    /// the image ready to present through the pass's final layout.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record(
        &self,
        device: &Device,
        command: vk::CommandBuffer,
        render_pass: vk::RenderPass,
        framebuffer: vk::Framebuffer,
        extent: vk::Extent2D,
        clear_colour: [f32; 4],
        upload: bool,
        depth_clear: bool,
        source: (u32, u32),
        filter: vitars_platform::knobs::PresentFilter,
    ) {
        assert_eq!(
            self.variant,
            present_variant(filter),
            "the pipeline was built for another present-filter variant"
        );
        let d = device.handle();
        let texture_range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        // SAFETY: recording on the live command buffer; every resource named
        // outlives the submission through the scene and its target.
        unsafe {
            if upload {
                // The staging write was host-side; make it visible to the
                // transfer, and the texture ready to receive it.
                d.cmd_pipeline_barrier(
                    command,
                    vk::PipelineStageFlags::HOST,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[vk::ImageMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::HOST_WRITE)
                        .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                        .old_layout(vk::ImageLayout::UNDEFINED)
                        .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(self.res.texture_image)
                        .subresource_range(texture_range)],
                );
                d.cmd_copy_buffer_to_image(
                    command,
                    self.res.staging_buffer,
                    self.res.texture_image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &[vk::BufferImageCopy::default()
                        .image_subresource(vk::ImageSubresourceLayers {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            mip_level: 0,
                            base_array_layer: 0,
                            layer_count: 1,
                        })
                        .image_extent(vk::Extent3D {
                            width: self.texture_width,
                            height: self.texture_height,
                            depth: 1,
                        })],
                );
                // The upload must finish before the fragment stage samples it.
                d.cmd_pipeline_barrier(
                    command,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[vk::ImageMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                        .dst_access_mask(vk::AccessFlags::SHADER_READ)
                        .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                        .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(self.res.texture_image)
                        .subresource_range(texture_range)],
                );
            }
            // Without an upload the texture already rests in
            // shader-read-only layout holding this picture:
            // a retained frame re-presented pays no transfer.
            let clears = [
                vk::ClearValue {
                    color: vk::ClearColorValue {
                        float32: clear_colour,
                    },
                },
                vk::ClearValue {
                    depth_stencil: vk::ClearDepthStencilValue {
                        depth: 1.0,
                        stencil: 0,
                    },
                },
            ];
            // A colour-only pass names one clear; the depth
            // clear rides only where an attachment reads it.
            let clears = &clears[..if depth_clear { 2 } else { 1 }];
            let pass_begin = vk::RenderPassBeginInfo::default()
                .render_pass(render_pass)
                .framebuffer(framebuffer)
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent,
                })
                .clear_values(clears);
            d.cmd_begin_render_pass(command, &pass_begin, vk::SubpassContents::INLINE);
            d.cmd_bind_pipeline(command, vk::PipelineBindPoint::GRAPHICS, self.pipeline);
            d.cmd_bind_descriptor_sets(
                command,
                vk::PipelineBindPoint::GRAPHICS,
                self.pipeline_layout,
                0,
                &[self.descriptor_set],
                &[],
            );
            d.cmd_bind_vertex_buffers(command, 0, &[self.res.vertex_buffer], &[0]);
            d.cmd_push_constants(
                command,
                self.pipeline_layout,
                vk::ShaderStageFlags::FRAGMENT,
                0,
                &present_push(
                    source,
                    filter,
                    present_inv_scale(&self.vertices, extent, source),
                ),
            );
            d.cmd_draw(command, self.vertex_count, 1, 0, 0);
            d.cmd_end_render_pass(command);
        }
    }

    /// Record presenting an external image that rests in
    /// transfer-source layout: transition it to shader-read,
    /// draw the quad sampling it (the descriptor already
    /// names its view), and transition it back, so its owner
    /// finds the resting layout it expects.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_image(
        &self,
        device: &Device,
        command: vk::CommandBuffer,
        render_pass: vk::RenderPass,
        framebuffer: vk::Framebuffer,
        extent: vk::Extent2D,
        clear_colour: [f32; 4],
        image: vk::Image,
        source: (u32, u32),
        filter: vitars_platform::knobs::PresentFilter,
    ) {
        let d = device.handle();
        let range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        let barrier = |old, new, src_access, dst_access| {
            vk::ImageMemoryBarrier::default()
                .src_access_mask(src_access)
                .dst_access_mask(dst_access)
                .old_layout(old)
                .new_layout(new)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(image)
                .subresource_range(range)
        };
        // SAFETY: recording on the live command buffer; the
        // image outlives the submission through its owner,
        // whose next use waits this present's fence.
        unsafe {
            d.cmd_pipeline_barrier(
                command,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[barrier(
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::AccessFlags::TRANSFER_READ,
                    vk::AccessFlags::SHADER_READ,
                )],
            );
        }
        self.record(
            device,
            command,
            render_pass,
            framebuffer,
            extent,
            clear_colour,
            false,
            false,
            source,
            filter,
        );
        // SAFETY: as above.
        unsafe {
            d.cmd_pipeline_barrier(
                command,
                vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[barrier(
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::AccessFlags::SHADER_READ,
                    vk::AccessFlags::TRANSFER_READ,
                )],
            );
        }
    }
}

/// The present quad's push constant: source extent, the
/// present filter's mode and a cleared spare slot, then
/// the seam scale's inverse and the source extent's,
/// matching the fragment stage's `PresentPush`. A zero
/// inverse scale names the derivative fallback.
pub(crate) fn present_push(
    source: (u32, u32),
    filter: vitars_platform::knobs::PresentFilter,
    inv_scale: [f32; 2],
) -> [u8; 32] {
    let mut push = [0u8; 32];
    let values = [
        source.0 as f32,
        source.1 as f32,
        filter.mode(),
        0.0,
        inv_scale[0],
        inv_scale[1],
        1.0 / source.0.max(1) as f32,
        1.0 / source.1.max(1) as f32,
    ];
    for (i, v) in values.into_iter().enumerate() {
        push[i * 4..i * 4 + 4].copy_from_slice(&v.to_ne_bytes());
    }
    push
}

/// The inverse seam scale one scene spells whole: the
/// texel footprint a pixel, per source axis, capped as
/// the shader's derivative spelling caps it, inverted.
/// The footprint is constant over an affine triangle, so
/// a quad's two triangles agree; a scene whose triangles
/// disagree, or name no area, answers zero and the
/// shader takes its derivatives instead. Position is
/// clip space at w=1, as the vertex stage spells it, so
/// a pixel is the extent's share of the clip span.
pub(crate) fn present_inv_scale(
    vertices: &[SceneVertex],
    extent: vk::Extent2D,
    source: (u32, u32),
) -> [f32; 2] {
    let (width, height) = (f64::from(extent.width), f64::from(extent.height));
    let (src_w, src_h) = (f64::from(source.0.max(1)), f64::from(source.1.max(1)));
    let mut footprint: Option<[f64; 2]> = None;
    for triangle in vertices.chunks_exact(3) {
        let pixel = |v: &SceneVertex| {
            [
                (f64::from(v.position[0]) + 1.0) * 0.5 * width,
                (f64::from(v.position[1]) + 1.0) * 0.5 * height,
            ]
        };
        let texel = |v: &SceneVertex| [f64::from(v.uv[0]) * src_w, f64::from(v.uv[1]) * src_h];
        let (p0, p1, p2) = (pixel(&triangle[0]), pixel(&triangle[1]), pixel(&triangle[2]));
        let (t0, t1, t2) = (texel(&triangle[0]), texel(&triangle[1]), texel(&triangle[2]));
        let e1 = [p1[0] - p0[0], p1[1] - p0[1]];
        let e2 = [p2[0] - p0[0], p2[1] - p0[1]];
        let det = e1[0] * e2[1] - e1[1] * e2[0];
        if det == 0.0 || !det.is_finite() {
            continue;
        }
        let f1 = [t1[0] - t0[0], t1[1] - t0[1]];
        let f2 = [t2[0] - t0[0], t2[1] - t0[1]];
        // Texel gradient a pixel, per source axis: the
        // length the shader's derivatives spell.
        let grad = |axis: usize| {
            let dx = (f1[axis] * e2[1] - f2[axis] * e1[1]) / det;
            let dy = (f2[axis] * e1[0] - f1[axis] * e2[0]) / det;
            dx.hypot(dy)
        };
        let here = [grad(0), grad(1)];
        if !here.iter().all(|v| v.is_finite()) {
            return [0.0, 0.0];
        }
        match footprint {
            None => footprint = Some(here),
            Some(held) => {
                let agrees = held.iter().zip(&here).all(|(held, here)| {
                    (held - here).abs() <= 1e-6 * held.max(*here).max(1.0)
                });
                if !agrees {
                    return [0.0, 0.0];
                }
            }
        }
    }
    match footprint {
        Some(footprint) => footprint.map(|v| (1.0 / v.clamp(1e-6, 1.0)) as f32),
        None => [0.0, 0.0],
    }
}
