//! The offscreen present target, written from zero
//! for the refounded renderer: the swapchain cycle's
//! colour-only spelling recorded into a retained
//! target and read back exact, so the quad and the
//! clear dual-run against the proven present on
//! lavapipe where no surface can open. The target is
//! recreated only where its extent or format changes,
//! after the present fence; the copy out rides the
//! pass's exit dependency.

use ash::vk;
use vitars_platform::knobs::PresentFilter;

use super::super::present::{
    PresentPlan, PresentRefusal, Scaling, judge_clear, judge_final_image, judge_picture,
};
use super::super::retained::ColourKey;
use super::super::transform::Orientation;
use super::{Recorder, RecorderError, colour_range};

/// The offscreen present target the dual-run shapes
/// record through: the swapchain pass's colour-only
/// spelling with a transfer final layout, read back
/// exact.
pub(super) struct PresentOffscreen {
    extent: (u32, u32),
    format: vk::Format,
    image: vk::Image,
    image_memory: vk::DeviceMemory,
    view: vk::ImageView,
    pass: vk::RenderPass,
    framebuffer: vk::Framebuffer,
    readback: vk::Buffer,
    readback_memory: vk::DeviceMemory,
    readback_mapped: usize,
}

impl Recorder {
    /// Present one CPU picture into an offscreen target
    /// at the display extent and read it back exact:
    /// the dual-run spelling of the swapchain cycle,
    /// judged and recorded whole as a present is, with
    /// the retained picture identity honoured across
    /// calls. Behind the knob with the rest of the
    /// recorder; nothing a phone can see changes.
    #[allow(clippy::too_many_arguments)]
    pub fn present_offscreen(
        &mut self,
        clear: [f32; 4],
        source: (u32, u32),
        picture_rgba: &[u8],
        picture: Option<u64>,
        display_extent: (u32, u32),
        orientation: Orientation,
        scaling: Scaling,
        filter: PresentFilter,
    ) -> Result<Vec<u8>, RecorderError> {
        self.present_offscreen_format(
            clear,
            source,
            picture_rgba,
            picture,
            display_extent,
            orientation,
            scaling,
            filter,
            vk::Format::R8G8B8A8_UNORM,
        )
    }

    /// As [`Recorder::present_offscreen`] into a target
    /// of `format`, so the pipeline a BGRA swapchain
    /// needs is proven on a host target before a
    /// surface exists. Readback bytes stand in the
    /// format's own channel order.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn present_offscreen_format(
        &mut self,
        clear: [f32; 4],
        source: (u32, u32),
        picture_rgba: &[u8],
        picture: Option<u64>,
        display_extent: (u32, u32),
        orientation: Orientation,
        scaling: Scaling,
        filter: PresentFilter,
        format: vk::Format,
    ) -> Result<Vec<u8>, RecorderError> {
        self.refuse_while_guest_flight()?;
        let plan = judge_picture(
            clear,
            source,
            picture_rgba.len(),
            display_extent,
            orientation,
            scaling,
            filter,
            self.max_image_dimension_2d,
            self.viewport_limits(),
        )
        .map_err(RecorderError::PresentRefused)?;
        self.wait_presented()?;
        let upload = self.prepare_present_quad(&plan, picture_rgba, picture)?;
        self.ensure_present_offscreen(plan.image_extent, format)?;
        let outcome = self.record_present_offscreen(&plan, upload, format);
        self.finish_present_picture(picture, upload, outcome.as_ref().ok().map(|_| {
            super::super::present::PresentOutcome::Presented
        }));
        outcome
    }

    /// Present one guest final image in place into an
    /// offscreen target at the display extent and read
    /// it back exact: the dual-run spelling of the
    /// swapchain final-image cycle, judged and
    /// recorded whole as that present is. A final image
    /// no longer standing at its generation refuses
    /// whole by name and records nothing.
    #[allow(clippy::too_many_arguments)]
    pub fn present_final_offscreen(
        &mut self,
        clear: [f32; 4],
        key: ColourKey,
        picture: (u32, u32),
        generation: u64,
        display_extent: (u32, u32),
        orientation: Orientation,
        scaling: Scaling,
        filter: PresentFilter,
    ) -> Result<Vec<u8>, RecorderError> {
        let plan = judge_final_image(
            clear,
            picture,
            display_extent,
            orientation,
            scaling,
            filter,
            self.max_image_dimension_2d,
            self.viewport_limits(),
        )
        .map_err(RecorderError::PresentRefused)?;
        let Some(views) = self.guest_final_source(key, generation) else {
            return Err(RecorderError::PresentRefused(
                PresentRefusal::FinalImageGone,
            ));
        };
        self.wait_presented()?;
        let (view, resolve) = self.stage_present_final(key, picture, views)?;
        self.prepare_present_final(&plan, view)?;
        let format = vk::Format::R8G8B8A8_UNORM;
        self.ensure_present_offscreen(plan.image_extent, format)?;
        let target = self.present_offscreen.as_ref().expect("ensured");
        let (pass, framebuffer, extent) = (target.pass, target.framebuffer, target.extent);
        let outcome = self.submit_present_offscreen(|recorder, command| {
            recorder.record_present_final(
                command, pass, framebuffer, extent, format, &plan, resolve,
            )
        });
        self.finish_present_final(outcome.as_ref().ok().map(|_| {
            super::super::present::PresentOutcome::Presented
        }));
        outcome
    }

    /// Clear an offscreen target at the image extent
    /// and read it back exact: the clear present's
    /// dual-run spelling.
    pub fn present_clear_offscreen(
        &mut self,
        clear: [f32; 4],
        extent: (u32, u32),
    ) -> Result<Vec<u8>, RecorderError> {
        self.refuse_while_guest_flight()?;
        let clear = judge_clear(clear).map_err(RecorderError::PresentRefused)?;
        if extent.0 == 0
            || extent.1 == 0
            || extent.0 > self.max_image_dimension_2d
            || extent.1 > self.max_image_dimension_2d
        {
            return Err(RecorderError::PresentRefused(PresentRefusal::NoDisplay));
        }
        self.wait_presented()?;
        self.ensure_present_offscreen(extent, vk::Format::R8G8B8A8_UNORM)?;
        let target = self.present_offscreen.as_ref().expect("ensured");
        let (pass, framebuffer) = (target.pass, target.framebuffer);
        self.submit_present_offscreen(|recorder, command| {
            recorder.record_present_clear(command, pass, framebuffer, extent, clear);
            Ok(())
        })
    }

    fn ensure_present_offscreen(
        &mut self,
        extent: (u32, u32),
        format: vk::Format,
    ) -> Result<(), RecorderError> {
        if self
            .present_offscreen
            .as_ref()
            .is_some_and(|target| target.extent == extent && target.format == format)
        {
            return Ok(());
        }
        self.judge_framebuffer("present.offscreen", extent.0, extent.1, 1)?;
        self.judge_image_use(
            format,
            extent.0,
            extent.1,
            1,
            1,
            1,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
            vk::ImageCreateFlags::empty(),
        )?;
        // The replacement stands whole before the old
        // target dies, and a failed build destroys its
        // partial objects: the retained target and the
        // ledger never disagree.
        let built = (|| -> Result<PresentOffscreen, RecorderError> {
            let image = unsafe {
                self.device.create_image(
                    &vk::ImageCreateInfo::default()
                        .image_type(vk::ImageType::TYPE_2D)
                        .format(format)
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
                                | vk::ImageUsageFlags::TRANSFER_SRC,
                        )
                        .initial_layout(vk::ImageLayout::UNDEFINED),
                    None,
                )
            }?;
            let image_memory = match self.allocate(
                unsafe { self.device.get_image_memory_requirements(image) },
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            ) {
                Ok(memory) => memory,
                Err(why) => {
                    unsafe { self.device.destroy_image(image, None) };
                    return Err(why);
                }
            };
            if let Err(why) =
                unsafe { self.device.bind_image_memory(image, image_memory, 0) }
            {
                unsafe {
                    self.device.destroy_image(image, None);
                    self.device.free_memory(image_memory, None);
                }
                return Err(why.into());
            }
            let view = match unsafe {
                self.device.create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(image)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .format(format)
                        .subresource_range(colour_range()),
                    None,
                )
            } {
                Ok(view) => view,
                Err(why) => {
                    unsafe {
                        self.device.destroy_image(image, None);
                        self.device.free_memory(image_memory, None);
                    }
                    return Err(why.into());
                }
            };
            let pass = match self.present_pass(format, vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
            {
                Ok(pass) => pass,
                Err(why) => {
                    unsafe {
                        self.device.destroy_image_view(view, None);
                        self.device.destroy_image(image, None);
                        self.device.free_memory(image_memory, None);
                    }
                    return Err(why);
                }
            };
            let framebuffer = match unsafe {
                self.device.create_framebuffer(
                    &vk::FramebufferCreateInfo::default()
                        .render_pass(pass)
                        .attachments(&[view])
                        .width(extent.0)
                        .height(extent.1)
                        .layers(1),
                    None,
                )
            } {
                Ok(framebuffer) => framebuffer,
                Err(why) => {
                    unsafe {
                        self.device.destroy_render_pass(pass, None);
                        self.device.destroy_image_view(view, None);
                        self.device.destroy_image(image, None);
                        self.device.free_memory(image_memory, None);
                    }
                    return Err(why.into());
                }
            };
            let (readback, readback_memory, readback_mapped) = match self.host_buffer(
                u64::from(extent.0) * u64::from(extent.1) * 4,
                vk::BufferUsageFlags::TRANSFER_DST,
            ) {
                Ok(readback) => readback,
                Err(why) => {
                    unsafe {
                        self.device.destroy_framebuffer(framebuffer, None);
                        self.device.destroy_render_pass(pass, None);
                        self.device.destroy_image_view(view, None);
                        self.device.destroy_image(image, None);
                        self.device.free_memory(image_memory, None);
                    }
                    return Err(why);
                }
            };
            Ok(PresentOffscreen {
                extent,
                format,
                image,
                image_memory,
                view,
                pass,
                framebuffer,
                readback,
                readback_memory,
                readback_mapped,
            })
        })()?;
        if let Some(target) = self.present_offscreen.replace(built) {
            self.destroy_present_offscreen(target);
        }
        Ok(())
    }

    fn record_present_offscreen(
        &mut self,
        plan: &PresentPlan,
        upload: bool,
        format: vk::Format,
    ) -> Result<Vec<u8>, RecorderError> {
        let target = self.present_offscreen.as_ref().expect("ensured");
        let (pass, framebuffer, extent) = (target.pass, target.framebuffer, target.extent);
        let plan = *plan;
        self.submit_present_offscreen(|recorder, command| {
            recorder.record_present_quad(
                command,
                pass,
                framebuffer,
                extent,
                format,
                &plan,
                upload,
            )
        })
    }

    /// Record into the offscreen present's own command
    /// buffer, copy the target out, submit behind its
    /// own fence and read the bytes back exact. Its
    /// command and fence stand apart from the guest
    /// pair, so a predicted final image presents queued
    /// behind its deferred chain on the same queue
    /// without resetting what that chain still owns.
    fn submit_present_offscreen(
        &mut self,
        record: impl FnOnce(&mut Self, vk::CommandBuffer) -> Result<(), RecorderError>,
    ) -> Result<Vec<u8>, RecorderError> {
        if self.present_command.is_none() {
            let command = unsafe {
                self.device.allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(self.render_pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1),
                )
            }?[0];
            let fence = match unsafe {
                self.device
                    .create_fence(&vk::FenceCreateInfo::default(), None)
            } {
                Ok(fence) => fence,
                Err(why) => {
                    unsafe {
                        self.device
                            .free_command_buffers(self.render_pool, &[command]);
                    }
                    return Err(why.into());
                }
            };
            self.present_command = Some((command, fence));
        }
        let (command, fence) = self.present_command.expect("present command ensured");
        let target = self.present_offscreen.as_ref().expect("ensured");
        let (extent, image, readback, readback_memory, readback_mapped) = (
            target.extent,
            target.image,
            target.readback,
            target.readback_memory,
            target.readback_mapped,
        );
        let outcome = (|| -> Result<(), RecorderError> {
            unsafe {
                self.device
                    .reset_command_buffer(command, vk::CommandBufferResetFlags::empty())?;
                self.device.begin_command_buffer(
                    command,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )?;
            }
            record(self, command)?;
            unsafe {
                self.device.cmd_copy_image_to_buffer(
                    command,
                    image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    readback,
                    &[vk::BufferImageCopy::default()
                        .image_subresource(vk::ImageSubresourceLayers {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            mip_level: 0,
                            base_array_layer: 0,
                            layer_count: 1,
                        })
                        .image_extent(vk::Extent3D {
                            width: extent.0,
                            height: extent.1,
                            depth: 1,
                        })],
                );
                self.device.end_command_buffer(command)?;
                self.device.reset_fences(&[fence])?;
                self.device.queue_submit(
                    self.queue,
                    &[vk::SubmitInfo::default().command_buffers(&[command])],
                    fence,
                )?;
                self.device.wait_for_fences(&[fence], true, u64::MAX)?;
            }
            Ok(())
        })();
        if outcome.is_err() {
            // Idle first: a submission may still stand
            // where the wait itself failed, and neither
            // the command buffer nor the fence may be
            // reset under it.
            unsafe {
                let _ = self.device.device_wait_idle();
            }
        }
        unsafe {
            let _ = self
                .device
                .reset_command_buffer(command, vk::CommandBufferResetFlags::empty());
            let _ = self.device.reset_fences(&[fence]);
        }
        outcome?;
        let size = (extent.0 * extent.1 * 4) as usize;
        self.read_host(readback_mapped, readback_memory, size)
    }

    fn destroy_present_offscreen(&self, target: PresentOffscreen) {
        self.unmap_host(target.readback_memory, target.readback_mapped);
        unsafe {
            self.device.destroy_framebuffer(target.framebuffer, None);
            self.device.destroy_render_pass(target.pass, None);
            self.device.destroy_image_view(target.view, None);
            self.device.destroy_image(target.image, None);
            self.device.free_memory(target.image_memory, None);
            self.device.destroy_buffer(target.readback, None);
            self.device.free_memory(target.readback_memory, None);
        }
    }

    /// Destroy the retained offscreen target where one
    /// stands. The caller idled the device first.
    pub(super) fn destroy_present_offscreen_state(&mut self) {
        if let Some(target) = self.present_offscreen.take() {
            self.destroy_present_offscreen(target);
        }
        if let Some((command, fence)) = self.present_command.take() {
            unsafe {
                self.device
                    .free_command_buffers(self.render_pool, &[command]);
                self.device.destroy_fence(fence, None);
            }
        }
    }
}
