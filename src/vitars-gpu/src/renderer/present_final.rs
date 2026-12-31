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
//! another picture. The image rests shader-read whole,
//! the layout the quad samples, so presenting flips
//! nothing around the quad, and the next chain waits
//! the present fence before it may overwrite or retire
//! it. The retained CPU picture identity in the quad stands untouched
//! across a final present, so a later CPU present of
//! that picture still uploads nothing. A raw final
//! stands stored as its sample grid: presenting it
//! resolves the grid into the picture extent on the
//! GPU first, a fullscreen pass averaging each
//! sample block whole texel by texel, and the quad
//! samples that resolved
//! image; the grid rests shader-read whole and never
//! changes layout, so the next chain finds it as it
//! stood.

use ash::vk;

use super::super::present::{PresentPlan, PresentRefusal};
use super::super::retained::ColourKey;
use super::super::state::ColourKind;
use super::guest_surface_aux::{AuxCount, AuxDraw, AuxKind, AuxPassSpelling};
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
    /// The resolve reads the pending multisample
    /// attachment itself, not its stored grid.
    msaa: bool,
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
    attach_view: Option<vk::ImageView>,
    framebuffer: vk::Framebuffer,
    pool: vk::DescriptorPool,
    set: vk::DescriptorSet,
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
    /// picture whole, through its plain view so the
    /// stored bytes reach the quad undecoded, or the
    /// resolved image a raw grid averages into at the
    /// picture extent, the grid read through its own
    /// view so a gamma grid's samples decode before
    /// they average and encode whole on the store.
    /// Returns the view the descriptor names and the
    /// resolve
    /// to record before the quad. A grid that does not
    /// divide into the picture by a raw count refuses
    /// whole. The
    /// caller waited the present fence, so a resolved
    /// image an earlier present sampled may retire or
    /// rewrite here.
    pub(super) fn stage_present_final(
        &mut self,
        key: ColourKey,
        picture: (u32, u32),
        views: (vk::ImageView, vk::ImageView, Option<(vk::ImageView, u32)>),
    ) -> Result<(vk::ImageView, Option<AuxDraw>), RecorderError> {
        if (key.width, key.height) == picture {
            return Ok((views.0, None));
        }
        let samples = match (key.width, key.height, picture) {
            (w, h, (pw, ph)) if pw != 0 && ph != 0 && w == pw * 2 && h == ph => 2,
            (w, h, (pw, ph)) if pw != 0 && ph != 0 && w == pw * 2 && h == ph * 2 => 4,
            _ => {
                return Err(RecorderError::PresentRefused(PresentRefusal::PictureShape));
            }
        };
        self.judge_whole_viewport("present.resolve", picture.0, picture.1)?;
        let kind = key.kind();
        // A pending raw picture resolves from its
        // samples direct, its grid never standing; a
        // materialised grid averages whole as before.
        let (aux_kind, source_view, msaa) = match views.2 {
            Some((view, pending_samples)) if pending_samples == samples => {
                (AuxKind::ResolveMsaa { colour: kind }, view, true)
            }
            _ => (AuxKind::Resolve { colour: kind }, views.1, false),
        };
        let pass = self.aux_pass(aux_kind, 1, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)?;
        let spelling = AuxPassSpelling::single(colour_format(kind), 1);
        let at = self.aux_pipeline(aux_kind, samples, true, pass, spelling)?;
        let (set_layout, layout, pipeline) = {
            let held = &self.guest_surfaces.aux_pipelines[at];
            (held.set_layout, held.layout, held.pipeline)
        };
        self.ensure_present_resolved(picture, samples, kind, msaa, pass, set_layout)?;
        let resolved = self.present_resolved.as_ref().expect("ensured");
        let image_info = [vk::DescriptorImageInfo::default()
            .image_view(source_view)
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
            Some(AuxDraw {
                count: AuxCount::ResolvePresent,
                count_also: None,
                pass,
                framebuffer: resolved.framebuffer,
                pipeline,
                layout,
                set: resolved.set,
                width: picture.0,
                height: picture.1,
                area: None,
                push: None,
            }),
        ))
    }

    fn ensure_present_resolved(
        &mut self,
        extent: (u32, u32),
        samples: u32,
        kind: ColourKind,
        msaa: bool,
        pass: vk::RenderPass,
        set_layout: vk::DescriptorSetLayout,
    ) -> Result<(), RecorderError> {
        if self.present_resolved.as_ref().is_some_and(|resolved| {
            resolved.extent == extent
                && resolved.samples == samples
                && resolved.kind == kind
                && resolved.msaa == msaa
        }) {
            return Ok(());
        }
        self.judge_framebuffer("present.resolve", extent.0, extent.1, 1)?;
        self.judge_image_use(
            colour_format(kind),
            extent.0,
            extent.1,
            1,
            1,
            1,
            vk::ImageUsageFlags::COLOR_ATTACHMENT
                | vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::TRANSFER_SRC,
            if kind == ColourKind::Srgb8 {
                vk::ImageCreateFlags::MUTABLE_FORMAT
            } else {
                vk::ImageCreateFlags::empty()
            },
        )?;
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
                    msaa,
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
    /// place: the retained image rests shader-read
    /// whole, the layout the quad samples, so no
    /// barrier flips it around the quad and its owner
    /// finds the resting layout the chain commit
    /// recorded. Where a raw grid resolves first, a
    /// fullscreen pass averages each sample block whole
    /// into the resolved image this samples: the grid
    /// rests shader-read for that pass, its external
    /// dependencies order the resolved picture before
    /// the quad, and neither image changes layout.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_present_final(
        &mut self,
        command: vk::CommandBuffer,
        pass: vk::RenderPass,
        framebuffer: vk::Framebuffer,
        extent: (u32, u32),
        format: vk::Format,
        plan: &PresentPlan,
        resolve: Option<AuxDraw>,
    ) -> Result<(), RecorderError> {
        if let Some(resolve) = &resolve {
            self.record_aux(command, resolve);
        }
        self.record_present_quad(command, pass, framebuffer, extent, format, plan, false)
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

    /// The retained colour views one final image
    /// presents in place - the plain view the quad
    /// samples stored bytes through, and the surface's
    /// own view a raw grid resolves through - where
    /// the surface still stands at the generation it
    /// was handed back at and rests in the shader-read
    /// layout the chain commit left it in. `None`
    /// where a later scene wrote or sampled it, or
    /// retention retired it: presenting then would
    /// sample another picture, so the caller refuses
    /// by name.
    pub(crate) fn guest_final_source(
        &self,
        key: ColourKey,
        generation: u64,
    ) -> Option<(vk::ImageView, vk::ImageView, Option<(vk::ImageView, u32)>)> {
        self.guest_surfaces
            .colour
            .iter()
            .find(|surface| {
                surface.key == key
                    && surface.last_used == generation
                    && surface.layout == vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
            })
            .map(|surface| {
                (
                    surface.image.present_view.unwrap_or(surface.image.view),
                    surface.image.view,
                    surface
                        .pending
                        .as_ref()
                        .map(|pending| (pending.image.view, pending.samples)),
                )
            })
    }
}
