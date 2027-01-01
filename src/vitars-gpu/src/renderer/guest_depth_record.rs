//! Depth plane readback recording for the refounded
//! renderer, written from zero: the ash half of
//! `guest_depth`. A named writeback's copies queue in
//! the same submission as the pass that painted the
//! planes, after the render pass and before the depth
//! hand-off copy, so the bytes harvest at the finish
//! that chain already owes - a held final pass
//! included, with no fresh submission serialised at
//! its finish. One sample copies each aspect whole
//! into a host buffer; a multisampled surface expands
//! per sample through the `msaa` expansion spelling
//! into single-sample plane images the copy can name,
//! depth as exact f32 window depth and stencil as its
//! byte, so the guest encoding spells every format
//! the same. What the device cannot spell exact - a
//! stencil plane its depth format does not carry, an
//! expansion extent past its frame limit, a format it
//! cannot sample per sample or attach exact - prepares
//! nothing and harvests nothing: the surface stays
//! retained on the GPU, counted held back by the
//! caller, never half-written.

use ash::vk;

use super::super::guest_depth::GuestDepthWriteback;
use super::super::msaa::{
    DepthExpand, DepthExpandVerdict, DepthWriteback, depth_copy_texel_bytes, depth_expand_wgsl,
    encode_guest_depth, expand_spelling, judge_depth_expand,
};
use super::super::state::DepthFormat;
use super::super::texture::DepthSpelling;
use super::guest_pass::GuestScenePlan;
use super::guest_surface::{GuestAttachments, GuestImage};
use super::guest_surface_aux::{AuxCount, AuxDraw, aux_dependencies};
use super::{HostBuffer, Recorder, RecorderError};

/// One cached depth-expansion pass: a single colour
/// attachment at the plane's exact format, written
/// whole by a fullscreen triangle.
pub(super) struct DepthAuxPass {
    format_word: u32,
    pub(super) final_layout: vk::ImageLayout,
    pub(super) pass: vk::RenderPass,
}

/// One cached depth-expansion pipeline: the plane it
/// expands, at the source sample count, into the
/// destination format, binding its plane at the index
/// the expansion shader declares (depth 0, stencil 1).
pub(super) struct DepthAuxPipeline {
    samples: u32,
    depth: bool,
    format_word: u32,
    set_layout: vk::DescriptorSetLayout,
    pub(super) layout: vk::PipelineLayout,
    pub(super) pipeline: vk::Pipeline,
}

/// One scene's queued depth readback: the plan it
/// answers, the host buffer its copies land in, and
/// the expansion draws where multisampled. Transient
/// plane images, framebuffers and aspect views ride
/// the attachments and die after the fence.
pub(super) struct DepthReadback {
    plan: DepthWriteback,
    format: DepthFormat,
    held: HostBuffer,
    total: u64,
    expand: Option<DepthExpand>,
    draws: Vec<(bool, vk::Image, AuxDraw)>,
}

impl Recorder {
    /// Whether this device samples one depth format per
    /// sample at `samples` with every usage the depth
    /// attachment already carries: the expansion's
    /// source spelling, judged whole before an image
    /// gains sampled usage or a plan queues behind it.
    pub(crate) fn depth_sampleable(&self, format: DepthFormat, samples: u32) -> bool {
        let vk_format = vk::Format::from_raw(format.word() as i32);
        let features = unsafe {
            self.instance
                .get_physical_device_format_properties(self.physical, vk_format)
        }
        .optimal_tiling_features;
        super::super::state::sampled_counts_carry(
            features.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE),
            self.image_sample_counts(
                vk_format,
                vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
                    | vk::ImageUsageFlags::TRANSFER_SRC
                    | vk::ImageUsageFlags::TRANSFER_DST
                    | vk::ImageUsageFlags::SAMPLED,
            ),
            samples,
        )
    }

    /// The sampled usage a depth image gains where the
    /// device samples its format whole, so a later
    /// expansion can read it per sample; empty where it
    /// cannot, and the expansion then holds back.
    /// Whether a converted plane image's format
    /// generates a mip chain on this device: every
    /// level blits linearly down from the one below,
    /// transferring both ways beside the blit.
    pub(crate) fn depth_convert_generates_mips(&self, format_word: u32) -> bool {
        let features = unsafe {
            self.instance.get_physical_device_format_properties(
                self.physical,
                vk::Format::from_raw(format_word as i32),
            )
        }
        .optimal_tiling_features;
        features.contains(
            vk::FormatFeatureFlags::BLIT_SRC
                | vk::FormatFeatureFlags::BLIT_DST
                | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR
                | vk::FormatFeatureFlags::TRANSFER_SRC
                | vk::FormatFeatureFlags::TRANSFER_DST,
        )
    }

    pub(super) fn depth_sampled_usage(
        &self,
        format: DepthFormat,
        samples: u32,
    ) -> vk::ImageUsageFlags {
        if self.depth_sampleable(format, samples) {
            vk::ImageUsageFlags::SAMPLED
        } else {
            vk::ImageUsageFlags::empty()
        }
    }

    /// The converted image's format for one plane
    /// sample, and whether it filters linearly: the
    /// first candidate the device attaches and samples,
    /// filtering where the binding asks, storing only
    /// the lanes the spelling carries - the byte for a
    /// stencil byte, one float lane for a depth lane,
    /// the float pair for X8U24 - 32-bit where it
    /// filters or the binding points and half where
    /// linear needs it, the same per-lane precision
    /// the four-lane spelling held. Where no candidate
    /// filters, the first attachable sampled candidate
    /// serves and the sampler downgrades to nearest
    /// rather than refusing the chain. `None` only
    /// where no candidate attaches and samples.
    pub(crate) fn depth_convert_format(
        &self,
        spelling: DepthSpelling,
        linear: bool,
    ) -> Option<(u32, bool)> {
        let candidates: &[vk::Format] = if spelling.stencil_plane {
            &[vk::Format::R8_UNORM]
        } else if spelling.convert_lanes() == 2 {
            &[
                vk::Format::R32G32_SFLOAT,
                vk::Format::R16G16_SFLOAT,
            ]
        } else {
            &[
                vk::Format::R32_SFLOAT,
                vk::Format::R16_SFLOAT,
            ]
        };
        let features = |format: vk::Format| {
            unsafe {
                self.instance
                    .get_physical_device_format_properties(self.physical, format)
            }
            .optimal_tiling_features
        };
        let usable = |format: &vk::Format, linear: bool| {
            let features = features(*format);
            features.contains(
                vk::FormatFeatureFlags::COLOR_ATTACHMENT
                    | vk::FormatFeatureFlags::SAMPLED_IMAGE,
            ) && (!linear
                || features.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR))
        };
        candidates
            .iter()
            .find(|format| usable(format, linear))
            .or_else(|| candidates.iter().find(|format| usable(format, false)))
            .map(|format| {
                (
                    format.as_raw() as u32,
                    features(*format).contains(vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR),
                )
            })
    }

    pub(super) fn depth_aux_pass(
        &mut self,
        format_word: u32,
        final_layout: vk::ImageLayout,
    ) -> Result<vk::RenderPass, RecorderError> {
        if let Some(held) = self
            .guest_surfaces
            .depth_aux_passes
            .iter()
            .find(|held| held.format_word == format_word && held.final_layout == final_layout)
        {
            return Ok(held.pass);
        }
        let colour_ref = [vk::AttachmentReference {
            attachment: 0,
            layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        }];
        let pass = unsafe {
            self.device.create_render_pass(
                &vk::RenderPassCreateInfo::default()
                    .attachments(&[vk::AttachmentDescription::default()
                        .format(vk::Format::from_raw(format_word as i32))
                        .samples(vk::SampleCountFlags::TYPE_1)
                        .load_op(vk::AttachmentLoadOp::DONT_CARE)
                        .store_op(vk::AttachmentStoreOp::STORE)
                        .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                        .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                        .initial_layout(vk::ImageLayout::UNDEFINED)
                        .final_layout(final_layout)])
                    .subpasses(&[vk::SubpassDescription::default()
                        .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
                        .color_attachments(&colour_ref)])
                    .dependencies(&aux_dependencies(final_layout)),
                None,
            )
        }?;
        self.guest_surfaces.depth_aux_passes.push(DepthAuxPass {
            format_word,
            final_layout,
            pass,
        });
        Ok(pass)
    }

    fn depth_aux_pipeline(
        &mut self,
        samples: u32,
        depth: bool,
        format_word: u32,
        pass: vk::RenderPass,
    ) -> Result<usize, RecorderError> {
        if let Some(at) = self
            .guest_surfaces
            .depth_aux_pipelines
            .iter()
            .position(|held| {
                held.samples == samples && held.depth == depth && held.format_word == format_word
            })
        {
            return Ok(at);
        }
        let wgsl = depth_expand_wgsl(samples, depth);
        let (set_layout, layout, pipeline) = self.build_aux_pipeline(
            &wgsl,
            expand_spelling(),
            pass,
            if depth { &[0] } else { &[1] },
            vk::DescriptorType::SAMPLED_IMAGE,
            0,
        )?;
        self.guest_surfaces
            .depth_aux_pipelines
            .push(DepthAuxPipeline {
                samples,
                depth,
                format_word,
                set_layout,
                layout,
                pipeline,
            });
        Ok(self.guest_surfaces.depth_aux_pipelines.len() - 1)
    }

    /// Prepare one named writeback's readback whole, or
    /// `None` where the device cannot spell it exact
    /// and the surface stays retained, held back whole.
    /// Expansion plane images, framebuffers and aspect
    /// views join the scene's transient lists.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare_depth_readback(
        &mut self,
        plan: &GuestScenePlan,
        depth_image: vk::Image,
        attachment_sampleable: bool,
        pool: Option<vk::DescriptorPool>,
        transient: &mut Vec<GuestImage>,
        framebuffers: &mut Vec<vk::Framebuffer>,
        extra_views: &mut Vec<vk::ImageView>,
    ) -> Result<Option<DepthReadback>, RecorderError> {
        let (Some(writeback), Some(depth)) = (plan.depth_writeback, plan.depth) else {
            return Ok(None);
        };
        if writeback.write_stencil && !depth.format.has_stencil() {
            return Ok(None);
        }
        let texels = u64::from(writeback.width) * u64::from(writeback.height);
        if plan.samples == 1 {
            let depth_bytes = if writeback.write_depth {
                texels * depth_copy_texel_bytes(depth.format)
            } else {
                0
            };
            let total = (depth_bytes.div_ceil(4) * 4
                + if writeback.write_stencil { texels } else { 0 })
            .max(16);
            let held =
                self.take_host_buffer(total, vk::BufferUsageFlags::TRANSFER_DST)?;
            return Ok(Some(DepthReadback {
                plan: writeback,
                format: depth.format,
                held,
                total,
                expand: None,
                draws: Vec::new(),
            }));
        }
        let expand = match judge_depth_expand(
            &writeback,
            writeback.width <= self.max_image_dimension_2d()
                && writeback.height <= self.max_image_dimension_2d()
                && self
                    .viewport_limits()
                    .carries_extent(writeback.width, writeback.height)
                && self.framebuffer_carries(writeback.width, writeback.height),
            attachment_sampleable && self.depth_sampleable(depth.format, plan.samples),
            |format_word| {
                let features = unsafe {
                    self.instance.get_physical_device_format_properties(
                        self.physical,
                        vk::Format::from_raw(format_word as i32),
                    )
                }
                .optimal_tiling_features;
                features.contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT)
            },
        ) {
            DepthExpandVerdict::Expand(expand) => expand,
            DepthExpandVerdict::HeldBack(_) => return Ok(None),
        };
        self.judge_framebuffer("depth.readback", writeback.width, writeback.height, 1)?;
        let pool = pool.expect("expansion pool sized by the caller");
        let mut draws = Vec::new();
        for plane in [expand.depth, expand.stencil].into_iter().flatten() {
            let pass =
                self.depth_aux_pass(plane.format_word, vk::ImageLayout::TRANSFER_SRC_OPTIMAL)?;
            let at = self.depth_aux_pipeline(plan.samples, plane.depth, plane.format_word, pass)?;
            let (set_layout, layout, pipeline) = {
                let held = &self.guest_surfaces.depth_aux_pipelines[at];
                (held.set_layout, held.layout, held.pipeline)
            };
            let image = self.guest_image(
                vk::Format::from_raw(plane.format_word as i32),
                writeback.width,
                writeback.height,
                1,
                vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
                vk::ImageAspectFlags::COLOR,
                false,
            )?;
            let dest = (image.image, image.view);
            transient.push(image);
            let source_view = unsafe {
                self.device.create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(depth_image)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .format(vk::Format::from_raw(depth.format.word() as i32))
                        .subresource_range(vk::ImageSubresourceRange {
                            aspect_mask: if plane.depth {
                                vk::ImageAspectFlags::DEPTH
                            } else {
                                vk::ImageAspectFlags::STENCIL
                            },
                            base_mip_level: 0,
                            level_count: 1,
                            base_array_layer: 0,
                            layer_count: 1,
                        }),
                    None,
                )
            }?;
            extra_views.push(source_view);
            let set = unsafe {
                self.device.allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(pool)
                        .set_layouts(&[set_layout]),
                )
            }?[0];
            let image_info = [vk::DescriptorImageInfo::default()
                .image_view(source_view)
                .image_layout(vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL)];
            unsafe {
                self.device.update_descriptor_sets(
                    &[vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(if plane.depth { 0 } else { 1 })
                        .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                        .image_info(&image_info)],
                    &[],
                );
            }
            let framebuffer = unsafe {
                self.device.create_framebuffer(
                    &vk::FramebufferCreateInfo::default()
                        .render_pass(pass)
                        .attachments(&[dest.1])
                        .width(writeback.width)
                        .height(writeback.height)
                        .layers(1),
                    None,
                )
            }?;
            framebuffers.push(framebuffer);
            draws.push((
                plane.depth,
                dest.0,
                AuxDraw {
                    count: AuxCount::DepthReadback,
                    count_also: None,
                    pass,
                    framebuffer,
                    pipeline,
                    layout,
                    set,
                    width: writeback.width,
                    height: writeback.height,
                    area: None,
                    push: None,
                },
            ));
        }
        let held =
            self.take_host_buffer(expand.total_bytes, vk::BufferUsageFlags::TRANSFER_DST)?;
        Ok(Some(DepthReadback {
            plan: writeback,
            format: depth.format,
            held,
            total: expand.total_bytes,
            expand: Some(expand),
            draws,
        }))
    }

    /// Record one named writeback's copies into the open
    /// render command buffer, after the pass. Where the
    /// hand-off copy follows in the same recording the
    /// attachment stands in the layout that copy reads -
    /// transfer-source after a plain copy, read-only
    /// after a plane expansion - instead of returning to
    /// its attachment layout only for the hand-off to
    /// leave it again; where no hand-off stands it
    /// settles in its resting depth read-only layout
    /// whole, the layout commit records, and an
    /// expansion already left it there. A plain copy
    /// beside a hand-off transitions the store in its
    /// own barrier whole - the store stands untouched
    /// between the two copies, and both read the
    /// attachment in transfer-source - so no barrier
    /// stands between the copies draining the transfer
    /// stage only to move the store; the answer names
    /// that transition standing, and the hand-off
    /// records its own where it does not.
    pub(super) fn record_depth_readback(
        &self,
        command: vk::CommandBuffer,
        plan: &GuestScenePlan,
        attachments: &GuestAttachments,
        handoff: Option<(
            vk::Image,
            vk::ImageLayout,
            vk::PipelineStageFlags,
            vk::AccessFlags,
        )>,
    ) -> bool {
        let (Some(readback), Some(depth), Some(image)) = (
            &attachments.depth_readback,
            plan.depth,
            attachments.depth_image,
        ) else {
            return false;
        };
        let aspect = vk::ImageAspectFlags::from_raw(depth.format.aspect_word());
        let transition = |from: vk::ImageLayout,
                          to: vk::ImageLayout,
                          src_access: vk::AccessFlags,
                          dst_access: vk::AccessFlags,
                          image: vk::Image| {
            vk::ImageMemoryBarrier::default()
                .old_layout(from)
                .new_layout(to)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(image)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: aspect,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .src_access_mask(src_access)
                .dst_access_mask(dst_access)
        };
        let barrier = |from: vk::ImageLayout,
                       to: vk::ImageLayout,
                       src_stage: vk::PipelineStageFlags,
                       dst_stage: vk::PipelineStageFlags,
                       src_access: vk::AccessFlags,
                       dst_access: vk::AccessFlags,
                       image: vk::Image| unsafe {
            self.guest_barriers.set(self.guest_barriers.get() + 1);
            self.device.cmd_pipeline_barrier(
                command,
                src_stage,
                dst_stage,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[transition(from, to, src_access, dst_access, image)],
            );
        };
        let attachment_stages = vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
            | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS;
        let attachment_access = vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
            | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE;
        let writeback = readback.plan;
        let region = |aspect: vk::ImageAspectFlags, offset: u64| {
            vk::BufferImageCopy::default()
                .buffer_offset(offset)
                .buffer_row_length(writeback.width)
                .buffer_image_height(writeback.height)
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: aspect,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_extent(vk::Extent3D {
                    width: writeback.width,
                    height: writeback.height,
                    depth: 1,
                })
        };
        match &readback.expand {
            None => {
                self.note_aux(AuxCount::DepthReadback);
                // The attachment into the layout both
                // copies read and, beside a hand-off, its
                // store into the layout that copy writes,
                // in the one barrier before either copy.
                let mut transitions = vec![transition(
                    vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    attachment_access,
                    vk::AccessFlags::TRANSFER_READ,
                    image,
                )];
                let mut src_stage = attachment_stages;
                if let Some((store, store_layout, store_stage, store_access)) = handoff {
                    src_stage |= store_stage;
                    transitions.push(transition(
                        store_layout,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        store_access,
                        vk::AccessFlags::TRANSFER_WRITE,
                        store,
                    ));
                }
                unsafe {
                    self.guest_barriers.set(self.guest_barriers.get() + 1);
                    self.device.cmd_pipeline_barrier(
                        command,
                        src_stage,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &transitions,
                    );
                }
                let texels = u64::from(writeback.width) * u64::from(writeback.height);
                let mut regions = Vec::new();
                let mut offset = 0u64;
                if writeback.write_depth {
                    regions.push(region(vk::ImageAspectFlags::DEPTH, 0));
                    offset = (texels * depth_copy_texel_bytes(depth.format)).div_ceil(4) * 4;
                }
                if writeback.write_stencil {
                    regions.push(region(vk::ImageAspectFlags::STENCIL, offset));
                }
                unsafe {
                    self.device.cmd_copy_image_to_buffer(
                        command,
                        image,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        readback.held.buffer,
                        &regions,
                    );
                }
                if handoff.is_none() {
                    barrier(
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                        vk::PipelineStageFlags::TRANSFER,
                        attachment_stages
                            | vk::PipelineStageFlags::VERTEX_SHADER
                            | vk::PipelineStageFlags::FRAGMENT_SHADER,
                        vk::AccessFlags::TRANSFER_READ,
                        vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                            | vk::AccessFlags::SHADER_READ,
                        image,
                    );
                }
            }
            Some(expand) => {
                barrier(
                    vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                    vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                    attachment_stages,
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    attachment_access,
                    vk::AccessFlags::SHADER_READ,
                    image,
                );
                for (is_depth, dest, draw) in &readback.draws {
                    let plane = if *is_depth {
                        expand.depth.expect("depth plane drawn")
                    } else {
                        expand.stencil.expect("stencil plane drawn")
                    };
                    // The expansion pass leaves its plane
                    // in transfer-source layout whole, so
                    // the copy reads it with no barrier
                    // between the pass and the copy.
                    self.record_aux(command, draw);
                    unsafe {
                        self.device.cmd_copy_image_to_buffer(
                            command,
                            *dest,
                            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                            readback.held.buffer,
                            &[region(vk::ImageAspectFlags::COLOR, plane.offset)],
                        );
                    }
                }
                // No hand-off stands: the attachment
                // already rests depth read-only behind
                // its expansion whole, so no return
                // barrier stands here.
            }
        }
        readback.expand.is_none() && handoff.is_some()
    }

    /// The depth planes one finished scene queued,
    /// encoded in the guest sample form; `None` where
    /// no writeback was named or the device held it
    /// back whole at preparation.
    pub(super) fn harvest_depth_readback(
        &self,
        attachments: &GuestAttachments,
    ) -> Result<Option<GuestDepthWriteback>, RecorderError> {
        let Some(readback) = &attachments.depth_readback else {
            return Ok(None);
        };
        let copied = self.read_host(
            readback.held.mapped,
            readback.held.memory,
            readback.total as usize,
        )?;
        let plan = readback.plan;
        let texels = (plan.width * plan.height) as usize;
        let (copied_depth, copied_stencil, source) = match &readback.expand {
            None => {
                let depth_bytes = if plan.write_depth {
                    texels * depth_copy_texel_bytes(readback.format) as usize
                } else {
                    0
                };
                let stencil_at = depth_bytes.div_ceil(4) * 4;
                (
                    copied[..depth_bytes].to_vec(),
                    if plan.write_stencil {
                        copied[stencil_at..stencil_at + texels].to_vec()
                    } else {
                        Vec::new()
                    },
                    readback.format,
                )
            }
            Some(expand) => {
                // Each plane's first lane whole: f32 depth
                // words, stencil bytes, at the stored grid.
                let lane = |depth: bool, width: usize| -> Vec<u8> {
                    let plane = if depth { expand.depth } else { expand.stencil };
                    let Some(plane) = plane else {
                        return Vec::new();
                    };
                    let stride = plane.texel_bytes as usize;
                    let start = plane.offset as usize;
                    copied[start..start + texels * stride]
                        .chunks_exact(stride)
                        .flat_map(|texel| texel[..width].iter().copied())
                        .collect()
                };
                (lane(true, 4), lane(false, 1), DepthFormat::D32)
            }
        };
        let depth = if plan.write_depth {
            match encode_guest_depth(
                plan.guest_format,
                source,
                &copied_depth,
                &copied_stencil,
                texels,
            ) {
                Some(depth) => depth,
                None => return Ok(None),
            }
        } else {
            Vec::new()
        };
        // A packed surface's stencil already rode into
        // the depth word; only a separate plane writes
        // its own.
        let stencil = if plan.write_stencil && plan.guest_format != 0x0126_6000 {
            copied_stencil
        } else {
            Vec::new()
        };
        Ok(Some(GuestDepthWriteback {
            depth_addr: plan.depth_addr,
            stencil_addr: plan.stencil_addr,
            width: plan.width,
            height: plan.height,
            stride_samples: plan.stride_samples,
            depth_sample_bytes: if plan.guest_format == 0x0244_4000 {
                2
            } else {
                4
            },
            depth,
            stencil,
        }))
    }

    /// Destroy one readback's buffer after its fence.
    pub(super) fn destroy_depth_readback(&mut self, readback: DepthReadback) {
        self.release_host_buffer(readback.held);
    }

    /// Destroy the depth-expansion caches whole, at
    /// recorder drop after the device idles.
    pub(super) fn destroy_depth_aux(&mut self) {
        unsafe {
            for held in self.guest_surfaces.depth_aux_pipelines.drain(..) {
                self.device.destroy_pipeline(held.pipeline, None);
                self.device.destroy_pipeline_layout(held.layout, None);
                self.device
                    .destroy_descriptor_set_layout(held.set_layout, None);
            }
            for held in self.guest_surfaces.depth_aux_passes.drain(..) {
                self.device.destroy_render_pass(held.pass, None);
            }
        }
    }
}
