//! Expanding a multisampled depth-stencil surface back
//! at its stored sample grid for the guest writeback.

use super::*;

/// One plane of an expanded multisample depth writeback:
/// the conversion that fills a single-sample image at the
/// stored extent and the buffer range its copy lands in.
struct ExpandedPlane {
    depth: bool,
    texel_bytes: u64,
    offset: u64,
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
    framebuffer: vk::Framebuffer,
    source_view: vk::ImageView,
    set: vk::DescriptorSet,
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    render_pass: vk::RenderPass,
    set_layout: vk::DescriptorSetLayout,
}

impl GxmSceneRenderer {
    /// Read a multisampled stored depth-stencil surface
    /// back at its stored sample grid, expanding each
    /// plane per sample through the depth conversion into
    /// a single-sample image the copy can name - a
    /// multisampled image has no buffer copy spelling.
    /// Depth expands as exact f32 window depth and stencil
    /// as its byte, so the guest encoding the
    /// single-sample copy feeds spells every format the
    /// same. `None` where the stored extent is past the
    /// device's frame limit - a legal raster extent
    /// doubles at the grid, within the texel cap - or
    /// where the device cannot sample the retained format
    /// per sample or attach an exact expansion format:
    /// the surface stays retained on the GPU, named once,
    /// never half-written.
    pub(super) fn read_msaa_depth_writeback(
        &mut self,
        device: &Device,
        plan: DepthWritebackPlan,
        source: vk::Image,
        source_format: vk::Format,
    ) -> Result<Option<GxmDepthWriteback>, VulkanError> {
        if check_target_extent(device, plan.width, plan.height).is_err() {
            note_once(format!(
                "depth writeback held back at {:#x}: stored extent {}x{} \
                 past the device frame limit, so no expansion image \
                 can frame it",
                plan.depth_addr, plan.width, plan.height
            ));
            return Ok(None);
        }
        if !depth_sampleable(device, source_format, plan.samples) {
            note_once(format!(
                "depth writeback held back at {:#x}: format {source_format:?} \
                 cannot sample {} samples per sample",
                plan.depth_addr, plan.samples
            ));
            return Ok(None);
        }
        // The exact expansion format each plane attaches:
        // the tight spelling where the device attaches it,
        // the wide one whose first lane carries the same
        // value otherwise.
        let attachable = |candidates: &[(vk::Format, u64)]| {
            candidates.iter().copied().find(|(format, _)| {
                device
                    .format_features(*format)
                    .contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT)
            })
        };
        let depth_out = plan.write_depth.then(|| {
            attachable(&[
                (vk::Format::R32_SFLOAT, 4),
                (vk::Format::R32G32B32A32_SFLOAT, 16),
            ])
        });
        let stencil_out = plan.write_stencil.then(|| {
            attachable(&[(vk::Format::R8_UNORM, 1), (vk::Format::R8G8B8A8_UNORM, 4)])
        });
        if depth_out == Some(None) || stencil_out == Some(None) {
            note_once(format!(
                "depth writeback held back at {:#x}: no exact expansion \
                 format attaches (depth {}, stencil {})",
                plan.depth_addr,
                depth_out.is_some_and(|out| out.is_some()),
                stencil_out.is_some_and(|out| out.is_some())
            ));
            return Ok(None);
        }
        let texels = u64::from(plan.width) * u64::from(plan.height);
        let d = device.handle().clone();
        let mut planes: Vec<ExpandedPlane> = Vec::new();
        let mut pool = vk::DescriptorPool::null();
        let mut buffer = vk::Buffer::null();
        let mut buffer_memory = vk::DeviceMemory::null();
        let mut leaked = false;
        let run = (|| -> Result<Vec<u8>, VulkanError> {
            let mut offset = 0u64;
            for (depth, out, spec, aspect) in [
                (
                    true,
                    depth_out.flatten(),
                    DepthSampleSpec {
                        plane: DepthPlane::Depth,
                        base_format: 0x12,
                        selector: 0,
                    },
                    vk::ImageAspectFlags::DEPTH,
                ),
                (
                    false,
                    stencil_out.flatten(),
                    DepthSampleSpec {
                        plane: DepthPlane::Stencil,
                        base_format: 0x00,
                        selector: 0,
                    },
                    vk::ImageAspectFlags::STENCIL,
                ),
            ] {
                let Some((format, texel_bytes)) = out else {
                    continue;
                };
                let convert = match self.depth_convert(device, spec, format, plan.samples, true)
                {
                    Ok(convert) => convert,
                    Err(PlanError::Vulkan(error)) => return Err(error),
                    Err(PlanError::Ineligible(reason)) => {
                        note_once(format!(
                            "depth writeback held back at {:#x}: expansion \
                             conversion refused {}",
                            plan.depth_addr,
                            reason.as_str()
                        ));
                        return Ok(Vec::new());
                    }
                };
                let convert = &self.state.depth_converts[convert];
                let (pipeline, layout, render_pass, set_layout) = (
                    convert.pipeline,
                    convert.layout,
                    convert.render_pass,
                    convert.set_layout,
                );
                let (image, memory, view) = create_image(
                    device,
                    plan.width,
                    plan.height,
                    format,
                    vk::ImageUsageFlags::COLOR_ATTACHMENT
                        | vk::ImageUsageFlags::TRANSFER_SRC,
                    vk::ImageAspectFlags::COLOR,
                )?;
                // The framebuffer and source view join the
                // plane whole; a failure making either frees
                // the image with the rest below.
                let attachments = [view];
                let framebuffer_info = vk::FramebufferCreateInfo::default()
                    .render_pass(render_pass)
                    .attachments(&attachments)
                    .width(plan.width)
                    .height(plan.height)
                    .layers(1);
                // SAFETY: framebuffer_info outlives the call.
                let framebuffer = match unsafe { d.create_framebuffer(&framebuffer_info, None) }
                {
                    Ok(framebuffer) => framebuffer,
                    Err(error) => {
                        // SAFETY: nothing submitted names these.
                        unsafe {
                            d.destroy_image_view(view, None);
                            d.destroy_image(image, None);
                            d.free_memory(memory, None);
                        }
                        return Err(error.into());
                    }
                };
                let view_info = vk::ImageViewCreateInfo::default()
                    .image(source)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(source_format)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: aspect,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    });
                // SAFETY: view_info outlives the call and
                // names the retained surface.
                let source_view = match unsafe { d.create_image_view(&view_info, None) } {
                    Ok(source_view) => source_view,
                    Err(error) => {
                        // SAFETY: nothing submitted names these.
                        unsafe {
                            d.destroy_framebuffer(framebuffer, None);
                            d.destroy_image_view(view, None);
                            d.destroy_image(image, None);
                            d.free_memory(memory, None);
                        }
                        return Err(error.into());
                    }
                };
                planes.push(ExpandedPlane {
                    depth,
                    texel_bytes,
                    offset,
                    image,
                    memory,
                    view,
                    framebuffer,
                    source_view,
                    set: vk::DescriptorSet::null(),
                    pipeline,
                    layout,
                    render_pass,
                    set_layout,
                });
                offset += (texels * texel_bytes).div_ceil(4) * 4;
            }
            if planes.is_empty() {
                return Ok(Vec::new());
            }
            let total = offset.max(16);
            (buffer, buffer_memory) =
                host_buffer(device, total, vk::BufferUsageFlags::TRANSFER_DST)?;
            let pool_sizes = [vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count(planes.len() as u32)];
            let pool_info = vk::DescriptorPoolCreateInfo::default()
                .pool_sizes(&pool_sizes)
                .max_sets(planes.len() as u32);
            // SAFETY: pool_info outlives the call.
            pool = unsafe { d.create_descriptor_pool(&pool_info, None) }?;
            // Each plane's set is its conversion's: depth
            // binds at 0, stencil at 1, as the conversion
            // shader declares.
            for plane in &mut planes {
                let layouts = [plane.set_layout];
                let set_info = vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(pool)
                    .set_layouts(&layouts);
                // SAFETY: set_info outlives the call; the
                // pool holds a set and descriptor a plane.
                plane.set = unsafe { d.allocate_descriptor_sets(&set_info) }?[0];
                let image_info = [vk::DescriptorImageInfo::default()
                    .image_view(plane.source_view)
                    .image_layout(vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL)];
                let writes = [vk::WriteDescriptorSet::default()
                    .dst_set(plane.set)
                    .dst_binding(if plane.depth { 0 } else { 1 })
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .image_info(&image_info)];
                // SAFETY: writes and the infos they borrow
                // outlive the call.
                unsafe { d.update_descriptor_sets(&writes, &[]) };
            }
            let family = device
                .candidate()
                .graphics_family
                .expect("selection only picks a graphics family");
            let command_pool_info =
                vk::CommandPoolCreateInfo::default().queue_family_index(family);
            // SAFETY: command_pool_info outlives the call.
            let command_pool = unsafe { d.create_command_pool(&command_pool_info, None) }?;
            let result = (|| -> Result<Vec<u8>, VulkanError> {
                let command_info = vk::CommandBufferAllocateInfo::default()
                    .command_pool(command_pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1);
                // SAFETY: command_info outlives the call.
                let command = unsafe { d.allocate_command_buffers(&command_info) }?[0];
                let begin_info = vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
                // SAFETY: the command buffer was just allocated.
                unsafe { d.begin_command_buffer(command, &begin_info) }?;
                let barrier = |src_stage: vk::PipelineStageFlags,
                               dst_stage: vk::PipelineStageFlags,
                               src_access: vk::AccessFlags,
                               dst_access: vk::AccessFlags,
                               old: vk::ImageLayout,
                               new: vk::ImageLayout,
                               image: vk::Image,
                               aspect: vk::ImageAspectFlags| {
                    let barriers = [vk::ImageMemoryBarrier::default()
                        .src_access_mask(src_access)
                        .dst_access_mask(dst_access)
                        .old_layout(old)
                        .new_layout(new)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(image)
                        .subresource_range(vk::ImageSubresourceRange {
                            aspect_mask: aspect,
                            base_mip_level: 0,
                            level_count: 1,
                            base_array_layer: 0,
                            layer_count: 1,
                        })];
                    // SAFETY: recording on the live command buffer.
                    unsafe {
                        d.cmd_pipeline_barrier(
                            command,
                            src_stage,
                            dst_stage,
                            vk::DependencyFlags::empty(),
                            &[],
                            &[],
                            &barriers,
                        );
                    }
                };
                // The retained surface rests in transfer-source
                // layout; the expansion reads it read-only and
                // restores it, as a depth conversion in a
                // scene does.
                barrier(
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::AccessFlags::TRANSFER_READ,
                    vk::AccessFlags::SHADER_READ,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                    source,
                    depth_aspect(source_format),
                );
                for plane in &planes {
                    barrier(
                        vk::PipelineStageFlags::TOP_OF_PIPE,
                        vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                        vk::AccessFlags::empty(),
                        vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                        vk::ImageLayout::UNDEFINED,
                        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                        plane.image,
                        vk::ImageAspectFlags::COLOR,
                    );
                    let pass_begin = vk::RenderPassBeginInfo::default()
                        .render_pass(plane.render_pass)
                        .framebuffer(plane.framebuffer)
                        .render_area(vk::Rect2D {
                            offset: vk::Offset2D { x: 0, y: 0 },
                            extent: vk::Extent2D {
                                width: plan.width,
                                height: plan.height,
                            },
                        });
                    // SAFETY: recording on the live command
                    // buffer; every handle named outlives the
                    // fence wait below.
                    unsafe {
                        d.cmd_begin_render_pass(
                            command,
                            &pass_begin,
                            vk::SubpassContents::INLINE,
                        );
                        d.cmd_bind_pipeline(
                            command,
                            vk::PipelineBindPoint::GRAPHICS,
                            plane.pipeline,
                        );
                        d.cmd_bind_descriptor_sets(
                            command,
                            vk::PipelineBindPoint::GRAPHICS,
                            plane.layout,
                            0,
                            &[plane.set],
                            &[],
                        );
                        d.cmd_set_viewport(
                            command,
                            0,
                            &[vk::Viewport {
                                x: 0.0,
                                y: 0.0,
                                width: plan.width as f32,
                                height: plan.height as f32,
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
                                    width: plan.width,
                                    height: plan.height,
                                },
                            }],
                        );
                        d.cmd_draw(command, 3, 1, 0, 0);
                        d.cmd_end_render_pass(command);
                    }
                    barrier(
                        vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                        vk::AccessFlags::TRANSFER_READ,
                        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        plane.image,
                        vk::ImageAspectFlags::COLOR,
                    );
                    let regions = [vk::BufferImageCopy::default()
                        .buffer_offset(plane.offset)
                        .buffer_row_length(plan.width)
                        .buffer_image_height(plan.height)
                        .image_subresource(vk::ImageSubresourceLayers {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            mip_level: 0,
                            base_array_layer: 0,
                            layer_count: 1,
                        })
                        .image_extent(vk::Extent3D {
                            width: plan.width,
                            height: plan.height,
                            depth: 1,
                        })];
                    // SAFETY: recording on the live command buffer.
                    unsafe {
                        d.cmd_copy_image_to_buffer(
                            command,
                            plane.image,
                            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                            buffer,
                            &regions,
                        );
                    }
                }
                barrier(
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::SHADER_READ,
                    vk::AccessFlags::TRANSFER_READ,
                    vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    source,
                    depth_aspect(source_format),
                );
                // SAFETY: recording is complete.
                unsafe { d.end_command_buffer(command) }?;
                let fence_info = vk::FenceCreateInfo::default();
                // SAFETY: fence_info outlives the call.
                let fence = unsafe { d.create_fence(&fence_info, None) }?;
                let commands = [command];
                let submit = vk::SubmitInfo::default().command_buffers(&commands);
                let submitted = {
                    let _queue = device.lock_queue();
                    // SAFETY: submit outlives the call; the
                    // queue lock is held and everything
                    // recorded outlives the fence wait.
                    let sent =
                        unsafe { d.queue_submit(device.graphics_queue(), &[submit], fence) };
                    match sent {
                        Ok(()) => {
                            // SAFETY: the fence was just
                            // submitted on this device.
                            unsafe { d.wait_for_fences(&[fence], true, u64::MAX) }
                        }
                        Err(error) => Err(error),
                    }
                };
                if submitted.is_err() {
                    // The expansion may still be executing:
                    // idle before anything it names is
                    // destroyed, and leak rather than destroy
                    // in flight if even that fails. The
                    // retained surface's layout is then
                    // unknown, so the error propagates and
                    // the chain invalidates it whole.
                    // SAFETY: device_wait_idle is valid here.
                    if unsafe { d.device_wait_idle() }.is_err() {
                        leaked = true;
                        return Err(VulkanError::from(submitted.expect_err("checked above")));
                    }
                }
                // SAFETY: the fence is waited, never
                // submitted, or the device is idle.
                unsafe { d.destroy_fence(fence, None) };
                submitted?;
                // SAFETY: host-visible coherent memory, and
                // the fence proves the copies finished.
                let bytes = unsafe {
                    let mapped =
                        d.map_memory(buffer_memory, 0, total, vk::MemoryMapFlags::empty())?;
                    let bytes =
                        std::slice::from_raw_parts(mapped.cast::<u8>(), total as usize).to_vec();
                    d.unmap_memory(buffer_memory);
                    bytes
                };
                Ok(bytes)
            })();
            if !leaked {
                // SAFETY: the pool's command buffer is
                // finished or was never submitted.
                unsafe { d.destroy_command_pool(command_pool, None) };
            }
            result
        })();
        if !leaked {
            // SAFETY: every handle here is finished or was
            // never submitted; the retained surface is not
            // among them.
            unsafe {
                for plane in &planes {
                    d.destroy_framebuffer(plane.framebuffer, None);
                    d.destroy_image_view(plane.source_view, None);
                    d.destroy_image_view(plane.view, None);
                    d.destroy_image(plane.image, None);
                    d.free_memory(plane.memory, None);
                }
                if pool != vk::DescriptorPool::null() {
                    d.destroy_descriptor_pool(pool, None);
                }
                if buffer != vk::Buffer::null() {
                    d.destroy_buffer(buffer, None);
                    d.free_memory(buffer_memory, None);
                }
            }
        }
        let copied = run?;
        if copied.is_empty() {
            return Ok(None);
        }
        // Each plane's first lane whole: f32 depth words,
        // stencil bytes, at the stored extent.
        let lane = |depth: bool, width: usize| -> Vec<u8> {
            let Some(plane) = planes.iter().find(|plane| plane.depth == depth) else {
                return Vec::new();
            };
            let stride = plane.texel_bytes as usize;
            let start = plane.offset as usize;
            copied[start..start + texels as usize * stride]
                .chunks_exact(stride)
                .flat_map(|texel| texel[..width].iter().copied())
                .collect()
        };
        let copied_depth = lane(true, 4);
        let copied_stencil = lane(false, 1);
        let depth = if plan.write_depth {
            match encode_guest_depth(
                plan.guest_format,
                vk::Format::D32_SFLOAT,
                &copied_depth,
                &copied_stencil,
                texels as usize,
            ) {
                Some(depth) => depth,
                None => return Ok(None),
            }
        } else {
            Vec::new()
        };
        let stencil = if plan.write_stencil && plan.guest_format != 0x0126_6000 {
            copied_stencil
        } else {
            Vec::new()
        };
        Ok(Some(GxmDepthWriteback {
            depth_addr: plan.depth_addr,
            stencil_addr: plan.stencil_addr,
            width: plan.width,
            height: plan.height,
            stride_samples: plan.stride_samples,
            depth_sample_bytes: if plan.guest_format == 0x0244_4000 { 2 } else { 4 },
            depth,
            stencil,
        }))
    }
}
