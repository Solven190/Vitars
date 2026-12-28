//! The guest final image presented in place, written
//! from zero for the refounded renderer: the retained
//! colour image a drawn chain left standing, sampled
//! by the present quad where it stands, with no CPU
//! roundtrip and no upload. Its identity is the
//! retained key at the generation its commit recorded;
//! a later scene writing or sampling the surface, or
//! retention retiring it, moves that generation or
//! removes the surface, and presenting the stale
//! identity refuses by name instead of sampling
//! another picture. The image rests in transfer-source
//! layout, transitions to shader-read for the quad and
//! returns, and the next chain waits the present fence
//! before it may overwrite or retire it. The retained
//! CPU picture identity in the quad stands untouched
//! across a final present, so a later CPU present of
//! that picture still uploads nothing. A raw final
//! stands stored as its sample grid: presenting it
//! resolves the grid into the picture extent on the
//! GPU first, a fullscreen pass averaging each
//! sample block whole texel by texel, and the quad
//! samples that resolved
//! image; the grid itself never moves or changes
//! layout, so the next chain finds it as it stood.

use ash::vk;

use super::super::present::{PresentPlan, PresentRefusal};
use super::super::retained::ColourKey;
use super::super::state::ColourKind;
use super::guest_surface_aux::{AuxCount, AuxDraw, AuxKind};
use super::{Recorder, RecorderError, colour_format, colour_range};

/// The resolved picture a raw final presents through:
/// one retained image at the picture extent with its
/// framebuffer and descriptor set, recreated only
/// where that extent, the grid's sample count or the
/// colour kind changes, after the present fence. Its
/// contents are rewritten whole by every raw present,
/// so no identity stands behind it. A gamma picture
/// resolves through its sRGB view, averaging the
/// grid's decoded samples and encoding whole, and
/// presents through the plain view beside it, so the
/// stored bytes reach the quad undecoded.
pub(super) struct PresentResolved {
    extent: (u32, u32),
    samples: u32,
    kind: ColourKind,
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
    attach_view: Option<vk::ImageView>,
    framebuffer: vk::Framebuffer,
    pool: vk::DescriptorPool,
    set: vk::DescriptorSet,
}

/// One raw grid resolving into the picture extent
/// before the quad samples it: the grid image to
/// transition around the resolve draw.
pub(super) struct FinalResolve {
    grid: vk::Image,
    draw: AuxDraw,
}

impl Recorder {
    /// Quad presents that sampled a guest final image
    /// in place, among the presents `present_counts`
    /// names: no upload stands behind any of them.
    pub fn present_final_count(&self) -> u64 {
        self.present_quad
            .as_ref()
            .map_or(0, |quad| quad.final_presents)
    }

    /// Stage one guest final image for the quad: the
    /// descriptor names the retained image's own view,
    /// so the quad samples the picture where the chain
    /// left it, with no upload and no CPU roundtrip.
    /// The retained CPU texture and the identity it
    /// holds stand untouched, so a later CPU present
    /// of that picture still uploads nothing. The
    /// caller waited the present fence, so nothing
    /// submitted reads the set this rewrites.
    pub(super) fn prepare_present_final(
        &mut self,
        plan: &PresentPlan,
        view: vk::ImageView,
    ) -> Result<(), RecorderError> {
        if self.present_quad.is_none() {
            self.present_quad = Some(self.create_present_quad(plan.source)?);
        }
        self.write_present_vertices(plan)?;
        self.bind_present_view(view);
        Ok(())
    }

    /// Stage one final image's quad source: the
    /// retained image itself where it stores the
    /// picture whole, or the resolved image a raw grid
    /// averages into at the picture extent. Returns
    /// the view the descriptor names, the image the
    /// quad samples and the resolve to record before
    /// it. A grid that does not divide into the
    /// picture by a raw count refuses whole. The
    /// caller waited the present fence, so a resolved
    /// image an earlier present sampled may retire or
    /// rewrite here.
    pub(super) fn stage_present_final(
        &mut self,
        key: ColourKey,
        picture: (u32, u32),
        image: vk::Image,
        view: vk::ImageView,
    ) -> Result<(vk::ImageView, vk::Image, Option<FinalResolve>), RecorderError> {
        if (key.width, key.height) == picture {
            return Ok((view, image, None));
        }
        let samples = match (key.width, key.height, picture) {
            (w, h, (pw, ph)) if pw != 0 && ph != 0 && w == pw * 2 && h == ph => 2,
            (w, h, (pw, ph)) if pw != 0 && ph != 0 && w == pw * 2 && h == ph * 2 => 4,
            _ => {
                return Err(RecorderError::PresentRefused(PresentRefusal::PictureShape));
            }
        };
        let kind = key.kind();
        let pass = self.aux_pass(AuxKind::Resolve { colour: kind }, 1)?;
        let at =
            self.aux_pipeline(AuxKind::Resolve { colour: kind }, samples, true, pass, false)?;
        let (set_layout, layout, pipeline) = {
            let held = &self.guest_surfaces.aux_pipelines[at];
            (held.set_layout, held.layout, held.pipeline)
        };
        self.ensure_present_resolved(picture, samples, kind, pass, set_layout)?;
        let resolved = self.present_resolved.as_ref().expect("ensured");
        let image_info = [vk::DescriptorImageInfo::default()
            .image_view(view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
        // SAFETY: the caller waited the present fence,
        // so nothing submitted reads the set this
        // rewrites; the grid view outlives the present
        // through the guest surface store.
        unsafe {
            self.device.update_descriptor_sets(
                &[vk::WriteDescriptorSet::default()
                    .dst_set(resolved.set)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .image_info(&image_info)],
                &[],
            );
        }
        Ok((
            resolved.view,
            resolved.image,
            Some(FinalResolve {
                grid: image,
                draw: AuxDraw {
                    count: AuxCount::Resolve,
                    pass,
                    framebuffer: resolved.framebuffer,
                    pipeline,
                    layout,
                    set: resolved.set,
                    width: picture.0,
                    height: picture.1,
                },
            }),
        ))
    }

    fn ensure_present_resolved(
        &mut self,
        extent: (u32, u32),
        samples: u32,
        kind: ColourKind,
        pass: vk::RenderPass,
        set_layout: vk::DescriptorSetLayout,
    ) -> Result<(), RecorderError> {
        if self.present_resolved.as_ref().is_some_and(|resolved| {
            resolved.extent == extent && resolved.samples == samples && resolved.kind == kind
        }) {
            return Ok(());
        }
        // The replacement stands whole before the old
        // image dies, and a failed build destroys its
        // partial objects.
        let built = (|| -> Result<PresentResolved, RecorderError> {
            let image = unsafe {
                self.device.create_image(
                    &vk::ImageCreateInfo::default()
                        .image_type(vk::ImageType::TYPE_2D)
                        .format(colour_format(kind))
                        .flags(if kind == ColourKind::Srgb8 {
                            vk::ImageCreateFlags::MUTABLE_FORMAT
                        } else {
                            vk::ImageCreateFlags::empty()
                        })
                        .extent(vk::Extent3D {
                            width: extent.0,
                            height: extent.1,
                            depth: 1,
                        })
                        .mip_levels(1)
                        .array_layers(1)
                        .samples(vk::SampleCountFlags::TYPE_1)
                        .tiling(vk::ImageTiling::OPTIMAL)
                        .usage(
                            vk::ImageUsageFlags::COLOR_ATTACHMENT
                                | vk::ImageUsageFlags::SAMPLED
                                | vk::ImageUsageFlags::TRANSFER_SRC,
                        )
                        .initial_layout(vk::ImageLayout::UNDEFINED),
                    None,
                )
            }?;
            let memory = match self.allocate(
                unsafe { self.device.get_image_memory_requirements(image) },
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            ) {
                Ok(memory) => memory,
                Err(why) => {
                    unsafe { self.device.destroy_image(image, None) };
                    return Err(why);
                }
            };
            if let Err(why) = unsafe { self.device.bind_image_memory(image, memory, 0) } {
                unsafe {
                    self.device.destroy_image(image, None);
                    self.device.free_memory(memory, None);
                }
                return Err(why.into());
            }
            let built = (|| -> Result<PresentResolved, RecorderError> {
                let make_view = |format: vk::Format| unsafe {
                    self.device.create_image_view(
                        &vk::ImageViewCreateInfo::default()
                            .image(image)
                            .view_type(vk::ImageViewType::TYPE_2D)
                            .format(format)
                            .subresource_range(colour_range()),
                        None,
                    )
                };
                let attach = make_view(colour_format(kind))?;
                let (view, attach_view) = if kind == ColourKind::Srgb8 {
                    match make_view(vk::Format::R8G8B8A8_UNORM) {
                        Ok(view) => (view, Some(attach)),
                        Err(why) => {
                            unsafe { self.device.destroy_image_view(attach, None) };
                            return Err(why.into());
                        }
                    }
                } else {
                    (attach, None)
                };
                let framebuffer = match unsafe {
                    self.device.create_framebuffer(
                        &vk::FramebufferCreateInfo::default()
                            .render_pass(pass)
                            .attachments(&[attach])
                            .width(extent.0)
                            .height(extent.1)
                            .layers(1),
                        None,
                    )
                } {
                    Ok(framebuffer) => framebuffer,
                    Err(why) => {
                        unsafe {
                            self.device.destroy_image_view(view, None);
                            if let Some(attach_view) = attach_view {
                                self.device.destroy_image_view(attach_view, None);
                            }
                        }
                        return Err(why.into());
                    }
                };
                let pool = match unsafe {
                    self.device.create_descriptor_pool(
                        &vk::DescriptorPoolCreateInfo::default()
                            .max_sets(1)
                            .pool_sizes(&[vk::DescriptorPoolSize {
                                ty: vk::DescriptorType::SAMPLED_IMAGE,
                                descriptor_count: 1,
                            }]),
                        None,
                    )
                } {
                    Ok(pool) => pool,
                    Err(why) => {
                        unsafe {
                            self.device.destroy_framebuffer(framebuffer, None);
                            self.device.destroy_image_view(view, None);
                            if let Some(attach_view) = attach_view {
                                self.device.destroy_image_view(attach_view, None);
                            }
                        }
                        return Err(why.into());
                    }
                };
                let set = match unsafe {
                    self.device.allocate_descriptor_sets(
                        &vk::DescriptorSetAllocateInfo::default()
                            .descriptor_pool(pool)
                            .set_layouts(&[set_layout]),
                    )
                } {
                    Ok(sets) => sets[0],
                    Err(why) => {
                        unsafe {
                            self.device.destroy_descriptor_pool(pool, None);
                            self.device.destroy_framebuffer(framebuffer, None);
                            self.device.destroy_image_view(view, None);
                            if let Some(attach_view) = attach_view {
                                self.device.destroy_image_view(attach_view, None);
                            }
                        }
                        return Err(why.into());
                    }
                };
                Ok(PresentResolved {
                    extent,
                    samples,
                    kind,
                    image,
                    memory,
                    view,
                    attach_view,
                    framebuffer,
                    pool,
                    set,
                })
            })();
            if built.is_err() {
                unsafe {
                    self.device.destroy_image(image, None);
                    self.device.free_memory(memory, None);
                }
            }
            built
        })()?;
        self.destroy_present_resolved();
        self.present_resolved = Some(built);
        Ok(())
    }

    /// Destroy the resolved image. The caller idled
    /// the device or waited the present fence first.
    pub(super) fn destroy_present_resolved(&mut self) {
        if let Some(resolved) = self.present_resolved.take() {
            unsafe {
                self.device.destroy_descriptor_pool(resolved.pool, None);
                self.device.destroy_framebuffer(resolved.framebuffer, None);
                self.device.destroy_image_view(resolved.view, None);
                if let Some(attach_view) = resolved.attach_view {
                    self.device.destroy_image_view(attach_view, None);
                }
                self.device.destroy_image(resolved.image, None);
                self.device.free_memory(resolved.memory, None);
            }
        }
    }

    /// Settle one final-image cycle: it counts among
    /// the quad presents and apart as a final present,
    /// and the retained CPU picture identity stands
    /// exactly as it stood, because the texture still
    /// holds those bytes.
    pub(super) fn finish_present_final(
        &mut self,
        outcome: Option<super::super::present::PresentOutcome>,
    ) {
        if let Some(quad) = &mut self.present_quad
            && outcome.is_some()
        {
            quad.presents += 1;
            quad.final_presents += 1;
        }
    }

    /// Record the quad sampling a guest final image in
    /// place: the retained image rests in
    /// transfer-source layout, transitions to
    /// shader-read for the quad, and returns to
    /// transfer-source after it, so its owner finds
    /// the resting layout the chain commit recorded.
    /// The descriptor already names its view. Where a
    /// raw grid resolves first, a fullscreen pass
    /// averages each sample block whole into the
    /// resolved image this samples, and the grid
    /// returns to its resting layout after it.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_present_final(
        &mut self,
        command: vk::CommandBuffer,
        pass: vk::RenderPass,
        framebuffer: vk::Framebuffer,
        extent: (u32, u32),
        format: vk::Format,
        plan: &PresentPlan,
        image: vk::Image,
        resolve: Option<FinalResolve>,
    ) -> Result<(), RecorderError> {
        let barrier = |from: vk::ImageLayout, to: vk::ImageLayout| {
            vk::ImageMemoryBarrier::default()
                .old_layout(from)
                .new_layout(to)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(image)
                .subresource_range(colour_range())
        };
        if let Some(resolve) = resolve {
            // SAFETY: recording on the live command
            // buffer; the grid outlives the submission
            // through the guest surface store and the
            // resolved image through the recorder, and
            // the next chain waits the present fence
            // before it may overwrite either. The
            // resolved contents are rewritten whole, so
            // its old layout stands undefined whatever a
            // failed earlier cycle left it in.
            let grid_barrier = |from: vk::ImageLayout, to: vk::ImageLayout| {
                vk::ImageMemoryBarrier::default()
                    .old_layout(from)
                    .new_layout(to)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(resolve.grid)
                    .subresource_range(colour_range())
            };
            unsafe {
                self.guest_barriers.set(self.guest_barriers.get() + 1);
                self.device.cmd_pipeline_barrier(
                    command,
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                        | vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[grid_barrier(
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    )
                    .src_access_mask(
                        vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                            | vk::AccessFlags::TRANSFER_READ,
                    )
                    .dst_access_mask(vk::AccessFlags::SHADER_READ)],
                );
            }
            self.record_aux(command, &resolve.draw);
            unsafe {
                self.guest_barriers.set(self.guest_barriers.get() + 1);
                self.device.cmd_pipeline_barrier(
                    command,
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                        | vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::PipelineStageFlags::FRAGMENT_SHADER | vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[
                        grid_barrier(
                            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        )
                        .src_access_mask(vk::AccessFlags::SHADER_READ)
                        .dst_access_mask(vk::AccessFlags::TRANSFER_READ),
                        barrier(
                            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        )
                        .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
                        .dst_access_mask(vk::AccessFlags::SHADER_READ),
                    ],
                );
            }
            self.record_present_quad(command, pass, framebuffer, extent, format, plan, false)?;
            unsafe {
                self.guest_barriers.set(self.guest_barriers.get() + 1);
                self.device.cmd_pipeline_barrier(
                    command,
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[barrier(
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    )
                    .src_access_mask(vk::AccessFlags::SHADER_READ)
                    .dst_access_mask(vk::AccessFlags::TRANSFER_READ)],
                );
            }
            return Ok(());
        }
        // SAFETY: recording on the live command buffer;
        // the retained image outlives the submission
        // through the guest surface store, and the next
        // chain waits the present fence before it may
        // overwrite or retire it.
        unsafe {
            self.guest_barriers.set(self.guest_barriers.get() + 1);
            self.device.cmd_pipeline_barrier(
                command,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[barrier(
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                )
                .src_access_mask(vk::AccessFlags::TRANSFER_READ)
                .dst_access_mask(vk::AccessFlags::SHADER_READ)],
            );
        }
        self.record_present_quad(command, pass, framebuffer, extent, format, plan, false)?;
        unsafe {
            self.guest_barriers.set(self.guest_barriers.get() + 1);
            self.device.cmd_pipeline_barrier(
                command,
                vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[barrier(
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                )
                .src_access_mask(vk::AccessFlags::SHADER_READ)
                .dst_access_mask(vk::AccessFlags::TRANSFER_READ)],
            );
        }
        Ok(())
    }

    /// The generation one retained colour surface
    /// stands at, where it stands at all: the sequence
    /// its last commit or sampled use recorded. A final
    /// image handed back at that generation presents
    /// only while the surface still stands there.
    pub(crate) fn guest_final_generation(&self, key: ColourKey) -> Option<u64> {
        self.guest_surfaces
            .colour
            .iter()
            .find(|surface| surface.key == key)
            .map(|surface| surface.last_used)
    }

    /// The retained colour image and view one final
    /// image presents in place, where the surface still
    /// stands at the generation it was handed back at
    /// and rests in the transfer-source layout the
    /// chain commit left it in. `None` where a later
    /// scene wrote or sampled it, or retention retired
    /// it: presenting then would sample another
    /// picture, so the caller refuses by name.
    pub(crate) fn guest_final_source(
        &self,
        key: ColourKey,
        generation: u64,
    ) -> Option<(vk::Image, vk::ImageView)> {
        self.guest_surfaces
            .colour
            .iter()
            .find(|surface| {
                surface.key == key
                    && surface.last_used == generation
                    && surface.layout == vk::ImageLayout::TRANSFER_SRC_OPTIMAL
            })
            .map(|surface| {
                (
                    surface.image.image,
                    surface.image.present_view.unwrap_or(surface.image.view),
                )
            })
    }
}
