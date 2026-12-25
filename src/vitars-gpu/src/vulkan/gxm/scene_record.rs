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
        let mut binds = BindCounts::default();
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
            // One depth-stencil layout transition, both aspects
            // of the named format.
            let depth_barrier = |src_stage: vk::PipelineStageFlags,
                                 dst_stage: vk::PipelineStageFlags,
                                 src_access: vk::AccessFlags,
                                 dst_access: vk::AccessFlags,
                                 old_layout: vk::ImageLayout,
                                 new_layout: vk::ImageLayout,
                                 image: vk::Image,
                                 aspect: vk::ImageAspectFlags| {
                // A retained depth surface was written by the
                // fragment tests, not by a transfer: name that
                // write, and both shader stages as readers, so
                // the dependency chain never narrows to a
                // transfer scope a tiler may not flush from.
                let (src_stage, src_access) =
                    if src_access.contains(vk::AccessFlags::TRANSFER_READ)
                        || src_access.contains(vk::AccessFlags::TRANSFER_WRITE)
                    {
                        (
                            src_stage
                                | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                                | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
                            src_access
                                | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
                        )
                    } else {
                        (src_stage, src_access)
                    };
                let dst_stage = if dst_access.contains(vk::AccessFlags::SHADER_READ) {
                    dst_stage
                        | vk::PipelineStageFlags::VERTEX_SHADER
                        | vk::PipelineStageFlags::FRAGMENT_SHADER
                } else {
                    dst_stage
                };
                d.cmd_pipeline_barrier(
                    command,
                    src_stage,
                    dst_stage,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[vk::ImageMemoryBarrier::default()
                        .src_access_mask(src_access)
                        .dst_access_mask(dst_access)
                        .old_layout(old_layout)
                        .new_layout(new_layout)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(image)
                        .subresource_range(vk::ImageSubresourceRange {
                            aspect_mask: aspect,
                            base_mip_level: 0,
                            level_count: 1,
                            base_array_layer: 0,
                            layer_count: 1,
                        })],
                );
            };
            // One colour layout transition, for retained
            // images resting in transfer-source layout.
            let colour_barrier = |src_stage: vk::PipelineStageFlags,
                                  dst_stage: vk::PipelineStageFlags,
                                  src_access: vk::AccessFlags,
                                  dst_access: vk::AccessFlags,
                                  old_layout: vk::ImageLayout,
                                  new_layout: vk::ImageLayout,
                                  image: vk::Image| {
                    // A retained colour surface was written as
                    // an attachment, not by a transfer: name
                    // that write wherever a later consumer
                    // leaves the resting transfer layout, and
                    // name both shader stages wherever the
                    // consumer samples. A chain narrowed to
                    // transfer scopes alone left fullscreen
                    // passes sampling zero on the tiler while
                    // transfer readback held the picture.
                    let (src_stage, src_access) =
                        if src_access.contains(vk::AccessFlags::TRANSFER_READ) {
                            (
                                src_stage
                                    | vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                                src_access
                                    | vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                            )
                        } else {
                            (src_stage, src_access)
                        };
                    let (dst_stage, dst_access) =
                        if dst_access.contains(vk::AccessFlags::SHADER_READ) {
                            (
                                dst_stage
                                    | vk::PipelineStageFlags::VERTEX_SHADER
                                    | vk::PipelineStageFlags::FRAGMENT_SHADER,
                                dst_access,
                            )
                        } else if src_access
                            .contains(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
                            && dst_access.contains(vk::AccessFlags::TRANSFER_READ)
                        {
                            (
                                dst_stage
                                    | vk::PipelineStageFlags::VERTEX_SHADER
                                    | vk::PipelineStageFlags::FRAGMENT_SHADER,
                                dst_access | vk::AccessFlags::SHADER_READ,
                            )
                        } else {
                            (dst_stage, dst_access)
                        };
                    d.cmd_pipeline_barrier(
                        command,
                        src_stage,
                        dst_stage,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &[vk::ImageMemoryBarrier::default()
                            .src_access_mask(src_access)
                            .dst_access_mask(dst_access)
                            .old_layout(old_layout)
                            .new_layout(new_layout)
                            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .image(image)
                            .subresource_range(vk::ImageSubresourceRange {
                                aspect_mask: vk::ImageAspectFlags::COLOR,
                                base_mip_level: 0,
                                level_count: 1,
                                base_array_layer: 0,
                                layer_count: 1,
                            })],
                    );
                };
            // Colour conversions first, as depth conversions
            // below: the retained surface is read from its
            // resting transfer-source layout and restored
            // there, so composition, a direct bind and every
            // later scene find it where they expect. The
            // converted image is made shader-readable for
            // the pass, vertex samplers included.
            let memory_barrier = |src_stage, dst_stage, src_access, dst_access| {
                d.cmd_pipeline_barrier(
                    command,
                    src_stage,
                    dst_stage,
                    vk::DependencyFlags::empty(),
                    &[vk::MemoryBarrier::default()
                        .src_access_mask(src_access)
                        .dst_access_mask(dst_access)],
                    &[],
                    &[],
                );
            };
            // GPU window fills first: the host bytes they
            // overwrite are already in the arena, the
            // sources rest in transfer-source layout, and
            // the shaders read the filled blocks through
            // the same descriptors as every packed window.
            // Overlapping destinations keep pass order at
            // a barrier between them, so the latest writer
            // wins only where it covers.
            if !planned.window_fills.is_empty() {
                let arena_barrier = |src_stage, dst_stage, src_access, dst_access| {
                    d.cmd_pipeline_barrier(
                        command,
                        src_stage,
                        dst_stage,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[vk::BufferMemoryBarrier::default()
                            .buffer(res.arena_buffer)
                            .offset(0)
                            .size(vk::WHOLE_SIZE)
                            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .src_access_mask(src_access)
                            .dst_access_mask(dst_access)],
                        &[],
                    );
                };
                arena_barrier(
                    vk::PipelineStageFlags::HOST,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::HOST_WRITE,
                    vk::AccessFlags::TRANSFER_WRITE,
                );
                let mut written: Vec<(u64, u64)> = Vec::new();
                for fill in &planned.window_fills {
                    let span = (
                        fill.dst,
                        fill.dst
                            + u64::from(fill.rows - 1)
                                * u64::from(fill.row_pitch_px)
                                * u64::from(fill.texel_bytes)
                            + u64::from(fill.width) * u64::from(fill.texel_bytes),
                    );
                    if written
                        .iter()
                        .any(|&(start, end)| start < span.1 && span.0 < end)
                    {
                        arena_barrier(
                            vk::PipelineStageFlags::TRANSFER,
                            vk::PipelineStageFlags::TRANSFER,
                            vk::AccessFlags::TRANSFER_WRITE,
                            vk::AccessFlags::TRANSFER_WRITE,
                        );
                        written.clear();
                    }
                    written.push(span);
                    let region = vk::BufferImageCopy::default()
                        .buffer_offset(fill.dst)
                        .buffer_row_length(fill.row_pitch_px)
                        .buffer_image_height(fill.rows)
                        .image_subresource(
                            vk::ImageSubresourceLayers::default()
                                .aspect_mask(vk::ImageAspectFlags::COLOR)
                                .mip_level(0)
                                .base_array_layer(0)
                                .layer_count(1),
                        )
                        .image_offset(vk::Offset3D {
                            x: fill.x as i32,
                            y: fill.y as i32,
                            z: 0,
                        })
                        .image_extent(vk::Extent3D {
                            width: fill.width,
                            height: fill.rows,
                            depth: 1,
                        });
                    d.cmd_copy_image_to_buffer(
                        command,
                        fill.source.image,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        res.arena_buffer,
                        &[region],
                    );
                }
                arena_barrier(
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::VERTEX_SHADER
                        | vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::SHADER_READ,
                );
            }
            // Surfaces' tight rows landed in the scratch
            // byte space in pass order, each at its own
            // guest pitch and address, as the overlay
            // paints them: a byte conversion's descriptor
            // space and a GPU seed's alike. An identity
            // writer copies whole; a packed writer encodes
            // through its guest encode dispatch, its
            // source moved to shader-readable for the
            // dispatch and restored to its resting
            // transfer-source layout after, so composition,
            // a direct bind and every later scene find it
            // where they expect. The scratch clears first
            // where `fill` names it, so bytes only the
            // zero grace covers read zero. Sources rest in
            // transfer-source layout, their writes made
            // visible by the writer's store barrier: reads
            // here need no barrier against each other.
            // Parts paint in pass order where their
            // scratch spans race - overlap, or share a
            // word an encode rewrites whole; writes in
            // disjoint words commute, and the caller's
            // write-to-read barrier subsumes the last
            // part's ordering.
            // `encodes` aligns with `copies`: the encode
            // pipeline and set each part dispatches
            // through, `None` where it copies.
            let record_scratch_copies = |copies: &[ByteCopy],
                                         encodes: &[Option<(usize, vk::DescriptorSet)>],
                                         fill: Option<u64>| {
                if let Some(scratch) = fill {
                    // A fill size is a multiple of four
                    // or it is invalid: both scratch
                    // spellings already round their byte
                    // space up and the buffer is sized
                    // from that rounded count, so this
                    // rounding names the same fill.
                    d.cmd_fill_buffer(
                        command,
                        res.readback_buffer,
                        0,
                        scratch_fill_bytes(scratch),
                        0,
                    );
                    memory_barrier(
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::TRANSFER
                            | vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::AccessFlags::TRANSFER_WRITE,
                        vk::AccessFlags::TRANSFER_WRITE
                            | vk::AccessFlags::SHADER_READ
                            | vk::AccessFlags::SHADER_WRITE,
                    );
                }
                let mut written: Vec<(u64, u64)> = Vec::new();
                for (copy, encode) in copies.iter().zip(encodes) {
                    let span = (
                        copy.shift,
                        copy.shift
                            + u64::from(copy.rows)
                                * u64::from(copy.pitch_px)
                                * u64::from(copy.guest_bpp),
                    );
                    if written
                        .iter()
                        .any(|held| scratch_spans_race(span, *held))
                    {
                        memory_barrier(
                            vk::PipelineStageFlags::TRANSFER
                                | vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::PipelineStageFlags::TRANSFER
                                | vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::AccessFlags::TRANSFER_WRITE
                                | vk::AccessFlags::SHADER_WRITE,
                            vk::AccessFlags::TRANSFER_WRITE
                                | vk::AccessFlags::SHADER_READ
                                | vk::AccessFlags::SHADER_WRITE,
                        );
                    }
                    written.push(span);
                    if let Some((pipeline, set)) = encode {
                        colour_barrier(
                            vk::PipelineStageFlags::TRANSFER,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::AccessFlags::TRANSFER_READ,
                            vk::AccessFlags::SHADER_READ,
                            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                            copy.source.image,
                        );
                        let held = &self.state.guest_encodes[*pipeline];
                        d.cmd_bind_pipeline(
                            command,
                            vk::PipelineBindPoint::COMPUTE,
                            held.pipeline,
                        );
                        d.cmd_bind_descriptor_sets(
                            command,
                            vk::PipelineBindPoint::COMPUTE,
                            held.layout,
                            0,
                            &[*set],
                            &[],
                        );
                        let mut push = [0u8; 24];
                        for (slot, value) in push.chunks_exact_mut(4).zip([
                            u32::try_from(copy.shift).unwrap_or(u32::MAX),
                            copy.pitch_px * copy.guest_bpp,
                            copy.source.width,
                            copy.rows,
                            copy.guest_bpp,
                            0,
                        ]) {
                            slot.copy_from_slice(&value.to_le_bytes());
                        }
                        d.cmd_push_constants(
                            command,
                            held.layout,
                            vk::ShaderStageFlags::COMPUTE,
                            0,
                            &push,
                        );
                        d.cmd_dispatch(
                            command,
                            guest_encode_threads(copy.source.width, copy.rows, copy.guest_bpp)
                                .div_ceil(64),
                            1,
                            1,
                        );
                        colour_barrier(
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::PipelineStageFlags::TRANSFER,
                            vk::AccessFlags::SHADER_READ,
                            vk::AccessFlags::TRANSFER_READ,
                            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                            copy.source.image,
                        );
                        continue;
                    }
                    d.cmd_copy_image_to_buffer(
                        command,
                        copy.source.image,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        res.readback_buffer,
                        &[vk::BufferImageCopy::default()
                            .buffer_offset(copy.shift)
                            .buffer_row_length(copy.pitch_px)
                            .buffer_image_height(0)
                            .image_subresource(vk::ImageSubresourceLayers {
                                aspect_mask: vk::ImageAspectFlags::COLOR,
                                mip_level: 0,
                                base_array_layer: 0,
                                layer_count: 1,
                            })
                            .image_extent(vk::Extent3D {
                                width: copy.source.width,
                                height: copy.rows,
                                depth: 1,
                            })],
                    );
                }
            };
            // The scratch parts' writes made visible to
            // their reader: a copy's transfer write and an
            // encode's compute write alike.
            let scratch_write_barrier =
                |dst_stage: vk::PipelineStageFlags, dst_access: vk::AccessFlags| {
                    memory_barrier(
                        vk::PipelineStageFlags::TRANSFER
                            | vk::PipelineStageFlags::COMPUTE_SHADER,
                        dst_stage,
                        vk::AccessFlags::TRANSFER_WRITE | vk::AccessFlags::SHADER_WRITE,
                        dst_access,
                    );
                };
            let mut scratch_used = false;
            // Byte conversions first, while every source
            // still rests in transfer-source layout; shader
            // conversions then move each distinct source to
            // shader-read once for all its conversions and
            // restore it once, instead of a layout
            // round-trip a conversion. The two kinds write
            // distinct converted images and only read the
            // retained sources, so their order against each
            // other spells nothing.
            for ((((texture, (image, _, _)), convert_set), patch_sets), encode_sets) in planned
                .textures
                .iter()
                .zip(&res.textures)
                .zip(convert_sets)
                .zip(patch_sets)
                .zip(encode_sets)
            {
                let Some(sample @ ColourSamplePlan::Byte {
                    copies,
                    row_bytes,
                    offset,
                    texel_bytes,
                    patch,
                    decode,
                    encodes,
                    ..
                }) = &texture.colour_sample
                else {
                    continue;
                };
                // The byte view through the scratch
                // buffer, cleared first so bytes only
                // the zero grace covers read zero,
                // unless the copies write every tight
                // row the upload reads: each surface's
                // tight rows land at its own guest
                // pitch in pass order, as the overlay
                // paints them, then the buffer uploads
                // as the descriptor image. An encode
                // source returns to its resting layout
                // before its dispatch ends.
                if scratch_used {
                    // The last conversion read the scratch
                    // by transfer or by decode fragment,
                    // and its encodes wrote it by compute.
                    memory_barrier(
                        vk::PipelineStageFlags::TRANSFER
                            | vk::PipelineStageFlags::FRAGMENT_SHADER
                            | vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::TRANSFER
                            | vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::AccessFlags::TRANSFER_READ
                            | vk::AccessFlags::SHADER_READ
                            | vk::AccessFlags::SHADER_WRITE,
                        vk::AccessFlags::TRANSFER_WRITE
                            | vk::AccessFlags::SHADER_READ
                            | vk::AccessFlags::SHADER_WRITE,
                    );
                }
                scratch_used = true;
                let part_encodes: Vec<Option<(usize, vk::DescriptorSet)>> = encodes
                    .iter()
                    .zip(encode_sets)
                    .map(|(pipeline, set)| match (pipeline, set) {
                        (Some(pipeline), Some(set)) => Some((*pipeline, *set)),
                        _ => None,
                    })
                    .collect();
                record_scratch_copies(
                    copies,
                    &part_encodes,
                    (!sample.byte_rows_covered(texture.width, texture.height))
                        .then(|| sample.scratch_bytes(texture.width, texture.height)),
                );
                if patch.is_empty() {
                    if decode.is_some() {
                        scratch_write_barrier(
                            vk::PipelineStageFlags::FRAGMENT_SHADER,
                            vk::AccessFlags::SHADER_READ,
                        );
                    } else {
                        scratch_write_barrier(
                            vk::PipelineStageFlags::TRANSFER,
                            vk::AccessFlags::TRANSFER_READ,
                        );
                    }
                } else {
                    // The mixed patch: the copies' scratch
                    // writes and the host-written entries
                    // become visible to compute, each plane
                    // source moves to read-only for its
                    // dispatch and back to its resting
                    // layout after, and the patched scratch
                    // becomes visible to the upload. The
                    // sources queue behind their writers on
                    // this queue, so no fence stands between
                    // the plane and the patch.
                    d.cmd_pipeline_barrier(
                        command,
                        vk::PipelineStageFlags::TRANSFER
                            | vk::PipelineStageFlags::HOST
                            | vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[vk::MemoryBarrier::default()
                            .src_access_mask(
                                vk::AccessFlags::TRANSFER_WRITE
                                    | vk::AccessFlags::HOST_WRITE
                                    | vk::AccessFlags::SHADER_WRITE,
                            )
                            .dst_access_mask(
                                vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
                            )],
                        &[],
                        &[],
                    );
                    let mut patch_sources: Vec<(vk::Image, vk::Format)> = Vec::new();
                    for group in patch {
                        let source = (group.group.source.image, group.group.source.format);
                        if !patch_sources.contains(&source) {
                            patch_sources.push(source);
                            depth_barrier(
                                vk::PipelineStageFlags::TRANSFER,
                                vk::PipelineStageFlags::COMPUTE_SHADER,
                                vk::AccessFlags::TRANSFER_READ,
                                vk::AccessFlags::SHADER_READ,
                                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                                vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                                source.0,
                                depth_aspect(source.1),
                            );
                        }
                    }
                    for (group, set) in patch.iter().zip(patch_sets) {
                        let held = &self.state.plane_patches[group.pipeline];
                        d.cmd_bind_pipeline(
                            command,
                            vk::PipelineBindPoint::COMPUTE,
                            held.pipeline,
                        );
                        d.cmd_bind_descriptor_sets(
                            command,
                            vk::PipelineBindPoint::COMPUTE,
                            held.layout,
                            0,
                            &[*set],
                            &[],
                        );
                        d.cmd_dispatch(
                            command,
                            (group.group.bytes.len() as u32).div_ceil(64),
                            1,
                            1,
                        );
                    }
                    for source in patch_sources {
                        depth_barrier(
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::PipelineStageFlags::TRANSFER,
                            vk::AccessFlags::SHADER_READ,
                            vk::AccessFlags::TRANSFER_READ,
                            vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                            source.0,
                            depth_aspect(source.1),
                        );
                    }
                    if decode.is_some() {
                        memory_barrier(
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::PipelineStageFlags::FRAGMENT_SHADER,
                            vk::AccessFlags::SHADER_WRITE,
                            vk::AccessFlags::SHADER_READ,
                        );
                    } else {
                        memory_barrier(
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::PipelineStageFlags::TRANSFER,
                            vk::AccessFlags::SHADER_WRITE,
                            vk::AccessFlags::TRANSFER_READ,
                        );
                    }
                }
                if let Some(decode) = decode {
                    // The guest decode pass: the scratch
                    // byte space decoded per texel into
                    // the reconstruction's image, in
                    // place of the upload below.
                    let Some((set, framebuffer)) = convert_set else {
                        continue;
                    };
                    colour_barrier(
                        vk::PipelineStageFlags::TOP_OF_PIPE,
                        vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                        vk::AccessFlags::empty(),
                        vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                        vk::ImageLayout::UNDEFINED,
                        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                        *image,
                    );
                    let held = &self.state.guest_decodes[decode.pipeline];
                    let pass_begin = vk::RenderPassBeginInfo::default()
                        .render_pass(held.render_pass)
                        .framebuffer(*framebuffer)
                        .render_area(vk::Rect2D {
                            offset: vk::Offset2D { x: 0, y: 0 },
                            extent: vk::Extent2D {
                                width: texture.width,
                                height: texture.height,
                            },
                        });
                    d.cmd_begin_render_pass(command, &pass_begin, vk::SubpassContents::INLINE);
                    d.cmd_bind_pipeline(
                        command,
                        vk::PipelineBindPoint::GRAPHICS,
                        held.pipeline,
                    );
                    d.cmd_bind_descriptor_sets(
                        command,
                        vk::PipelineBindPoint::GRAPHICS,
                        held.layout,
                        0,
                        &[*set],
                        &[],
                    );
                    let mut push = [0u8; 16];
                    for (slot, value) in push.chunks_exact_mut(4).zip([
                        u32::try_from(*offset).unwrap_or(u32::MAX),
                        *row_bytes,
                        *texel_bytes,
                        0,
                    ]) {
                        slot.copy_from_slice(&value.to_le_bytes());
                    }
                    d.cmd_push_constants(
                        command,
                        held.layout,
                        vk::ShaderStageFlags::FRAGMENT,
                        0,
                        &push,
                    );
                    d.cmd_set_viewport(
                        command,
                        0,
                        &[vk::Viewport {
                            x: 0.0,
                            y: 0.0,
                            width: texture.width as f32,
                            height: texture.height as f32,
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
                                width: texture.width,
                                height: texture.height,
                            },
                        }],
                    );
                    d.cmd_draw(command, 3, 1, 0, 0);
                    d.cmd_end_render_pass(command);
                    finish_converted_image(
                        d,
                        command,
                        *image,
                        texture.width,
                        texture.height,
                        texture.levels,
                        texture.layers,
                        texture.cube,
                        vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                        vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    );
                    continue;
                }
                colour_barrier(
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::empty(),
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    *image,
                );
                d.cmd_copy_buffer_to_image(
                    command,
                    res.readback_buffer,
                    *image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &[vk::BufferImageCopy::default()
                        .buffer_offset(*offset)
                        .buffer_row_length(row_bytes / texel_bytes)
                        .buffer_image_height(0)
                        .image_subresource(vk::ImageSubresourceLayers {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            mip_level: 0,
                            base_array_layer: 0,
                            layer_count: 1,
                        })
                        .image_extent(vk::Extent3D {
                            width: texture.width,
                            height: texture.height,
                            depth: 1,
                        })],
                );
                finish_converted_image(
                    d,
                    command,
                    *image,
                    texture.width,
                    texture.height,
                    texture.levels,
                    texture.layers,
                    texture.cube,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                );
            }
            let mut shader_sources: Vec<vk::Image> = Vec::new();
            for (texture, convert_set) in planned.textures.iter().zip(convert_sets) {
                if let (Some(ColourSamplePlan::Shader { source, .. }), Some(_)) =
                    (&texture.colour_sample, convert_set)
                    && !shader_sources.contains(&source.image)
                {
                    shader_sources.push(source.image);
                    colour_barrier(
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::FRAGMENT_SHADER,
                        vk::AccessFlags::TRANSFER_READ,
                        vk::AccessFlags::SHADER_READ,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        source.image,
                    );
                }
            }
            for ((texture, (image, _, _)), convert_set) in
                planned.textures.iter().zip(&res.textures).zip(convert_sets)
            {
                let Some(ColourSamplePlan::Shader { convert, .. }) =
                    &texture.colour_sample
                else {
                    continue;
                };
                let Some((set, framebuffer)) = convert_set else {
                    continue;
                };
                colour_barrier(
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags::empty(),
                    vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    *image,
                );
                let convert = &self.state.colour_converts[*convert];
                let pass_begin = vk::RenderPassBeginInfo::default()
                    .render_pass(convert.render_pass)
                    .framebuffer(*framebuffer)
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D {
                            width: texture.width,
                            height: texture.height,
                        },
                    });
                d.cmd_begin_render_pass(command, &pass_begin, vk::SubpassContents::INLINE);
                d.cmd_bind_pipeline(
                    command,
                    vk::PipelineBindPoint::GRAPHICS,
                    convert.pipeline,
                );
                d.cmd_bind_descriptor_sets(
                    command,
                    vk::PipelineBindPoint::GRAPHICS,
                    convert.layout,
                    0,
                    &[*set],
                    &[],
                );
                d.cmd_set_viewport(
                    command,
                    0,
                    &[vk::Viewport {
                        x: 0.0,
                        y: 0.0,
                        width: texture.width as f32,
                        height: texture.height as f32,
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
                            width: texture.width,
                            height: texture.height,
                        },
                    }],
                );
                d.cmd_draw(command, 3, 1, 0, 0);
                d.cmd_end_render_pass(command);
                finish_converted_image(
                    d,
                    command,
                    *image,
                    texture.width,
                    texture.height,
                    texture.levels,
                    texture.layers,
                    texture.cube,
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                );
            }
            for source in shader_sources {
                colour_barrier(
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::SHADER_READ,
                    vk::AccessFlags::TRANSFER_READ,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    source,
                );
            }
            // Depth conversions first: the retained surface is
            // read in read-only layout and restored to its
            // resting transfer-source layout, so a depth load
            // later in this command buffer and every later
            // scene find it where they expect. The converted
            // image is made shader-readable for the pass.
            for ((texture, (image, _, _)), convert_set) in
                planned.textures.iter().zip(&res.textures).zip(convert_sets)
            {
                let (Some(sample), Some((set, framebuffer))) = (&texture.depth_sample, convert_set)
                else {
                    continue;
                };
                let convert = &self.state.depth_converts[sample.convert];
                depth_barrier(
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::SHADER_READ,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                    sample.source,
                    depth_aspect(sample.source_format),
                );
                let colour_range = vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                };
                d.cmd_pipeline_barrier(
                    command,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[vk::ImageMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::empty())
                        .dst_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
                        .old_layout(vk::ImageLayout::UNDEFINED)
                        .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(*image)
                        .subresource_range(colour_range)],
                );
                let pass_begin = vk::RenderPassBeginInfo::default()
                    .render_pass(convert.render_pass)
                    .framebuffer(*framebuffer)
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D {
                            width: texture.width,
                            height: texture.height,
                        },
                    });
                d.cmd_begin_render_pass(command, &pass_begin, vk::SubpassContents::INLINE);
                d.cmd_bind_pipeline(command, vk::PipelineBindPoint::GRAPHICS, convert.pipeline);
                d.cmd_bind_descriptor_sets(
                    command,
                    vk::PipelineBindPoint::GRAPHICS,
                    convert.layout,
                    0,
                    &[*set],
                    &[],
                );
                d.cmd_set_viewport(
                    command,
                    0,
                    &[vk::Viewport {
                        x: 0.0,
                        y: 0.0,
                        width: texture.width as f32,
                        height: texture.height as f32,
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
                            width: texture.width,
                            height: texture.height,
                        },
                    }],
                );
                d.cmd_draw(command, 3, 1, 0, 0);
                d.cmd_end_render_pass(command);
                d.cmd_pipeline_barrier(
                    command,
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[vk::ImageMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
                        .dst_access_mask(vk::AccessFlags::SHADER_READ)
                        .old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                        .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(*image)
                        .subresource_range(colour_range)],
                );
                depth_barrier(
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::SHADER_READ,
                    vk::AccessFlags::TRANSFER_READ,
                    vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    sample.source,
                    depth_aspect(sample.source_format),
                );
            }
            // Composition seed: the target's earlier image,
            // copied in whole before the pass, from its
            // retained GPU image or, for an F11F11F10 alpha
            // lane, from materialised bytes in staging. At
            // one sample it lands in the colour attachment
            // the load pass reads; under multisampling it
            // lands in the seed texture the seed draw writes
            // into every sample inside the pass.
            if planned.adopt_colour {
                // In place: the retained image rests in
                // transfer-source layout and the load pass
                // reads it as the attachment directly.
                colour_barrier(
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags::TRANSFER_READ,
                    vk::AccessFlags::COLOR_ATTACHMENT_READ
                        | vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    colour_attachment,
                );
            } else if planned.start.seed_direct(planned.samples) {
                // The retained image binds as the seed
                // texture itself: shader-readable for the
                // seed draw, returned after the pass below.
                if let ColourStart::LoadGpu(colour) = &planned.start {
                    colour_barrier(
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::FRAGMENT_SHADER,
                        vk::AccessFlags::TRANSFER_READ,
                        vk::AccessFlags::SHADER_READ,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        colour.image,
                    );
                }
            } else if let ColourStart::LoadSeed(plan) = &planned.start {
                // The standing overlay composed into the
                // attachment whole, in place of the CPU
                // seed's materialisation, reconstruction
                // and upload: surfaces copied and encoded
                // into scratch in pass order and decoded
                // under the target's descriptor, or the
                // one surface converted through its guest
                // encode and that decode. The attachment
                // rests in attachment layout after, as a
                // copied seed leaves it, for the load
                // pass and any self window to read.
                let (pipeline, set, framebuffer) = gpu_seed_set.expect("gpu seed set planned");
                let (render_pass, pipeline, layout) = match plan {
                    SeedPlan::Decode { copies, .. } => {
                        if scratch_used {
                            memory_barrier(
                                vk::PipelineStageFlags::TRANSFER
                                    | vk::PipelineStageFlags::FRAGMENT_SHADER
                                    | vk::PipelineStageFlags::COMPUTE_SHADER,
                                vk::PipelineStageFlags::TRANSFER
                                    | vk::PipelineStageFlags::COMPUTE_SHADER,
                                vk::AccessFlags::TRANSFER_READ
                                    | vk::AccessFlags::SHADER_READ
                                    | vk::AccessFlags::SHADER_WRITE,
                                vk::AccessFlags::TRANSFER_WRITE
                                    | vk::AccessFlags::SHADER_READ
                                    | vk::AccessFlags::SHADER_WRITE,
                            );
                        }
                        scratch_used = true;
                        let part_encodes: Vec<Option<(usize, vk::DescriptorSet)>> = copies
                            .iter()
                            .zip(seed_encode_sets)
                            .map(|(copy, set)| match (copy.encode, set) {
                                (Some(spec), Some(set)) => Some((
                                    self.state
                                        .guest_encodes
                                        .iter()
                                        .position(|held| held.spec == spec)
                                        .expect("seed encode probed at chain start"),
                                    *set,
                                )),
                                _ => None,
                            })
                            .collect();
                        record_scratch_copies(
                            copies,
                            &part_encodes,
                            Some(plan.scratch_bytes(planned.stored_width, planned.stored_height)),
                        );
                        scratch_write_barrier(
                            vk::PipelineStageFlags::FRAGMENT_SHADER,
                            vk::AccessFlags::SHADER_READ,
                        );
                        let held = &self.state.guest_decodes[pipeline];
                        (held.render_pass, held.pipeline, held.layout)
                    }
                    SeedPlan::Convert { source, .. } => {
                        colour_barrier(
                            vk::PipelineStageFlags::TRANSFER,
                            vk::PipelineStageFlags::FRAGMENT_SHADER,
                            vk::AccessFlags::TRANSFER_READ,
                            vk::AccessFlags::SHADER_READ,
                            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                            source.image,
                        );
                        let held = &self.state.colour_converts[pipeline];
                        (held.render_pass, held.pipeline, held.layout)
                    }
                };
                colour_barrier(
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags::empty(),
                    vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    colour_attachment,
                );
                let pass_begin = vk::RenderPassBeginInfo::default()
                    .render_pass(render_pass)
                    .framebuffer(framebuffer)
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D {
                            width: planned.width,
                            height: planned.height,
                        },
                    });
                d.cmd_begin_render_pass(command, &pass_begin, vk::SubpassContents::INLINE);
                d.cmd_bind_pipeline(command, vk::PipelineBindPoint::GRAPHICS, pipeline);
                d.cmd_bind_descriptor_sets(
                    command,
                    vk::PipelineBindPoint::GRAPHICS,
                    layout,
                    0,
                    &[set],
                    &[],
                );
                if let SeedPlan::Decode {
                    row_bytes,
                    offset,
                    texel_bytes,
                    ..
                } = plan
                {
                    let mut push = [0u8; 16];
                    for (slot, value) in push.chunks_exact_mut(4).zip([
                        u32::try_from(*offset).unwrap_or(u32::MAX),
                        *row_bytes,
                        *texel_bytes,
                        0,
                    ]) {
                        slot.copy_from_slice(&value.to_le_bytes());
                    }
                    d.cmd_push_constants(command, layout, vk::ShaderStageFlags::FRAGMENT, 0, &push);
                }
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
                if let SeedPlan::Convert { source, .. } = plan {
                    colour_barrier(
                        vk::PipelineStageFlags::FRAGMENT_SHADER,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::AccessFlags::SHADER_READ,
                        vk::AccessFlags::TRANSFER_READ,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        source.image,
                    );
                }
            } else if planned.start.loads() {
                let multisampled = planned.samples > 1;
                let image = if multisampled {
                    res.seed_image
                } else {
                    colour_attachment
                };
                colour_barrier(
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::empty(),
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    image,
                );
                match &planned.start {
                    ColourStart::LoadGpu(colour) if planned.scale > 1 => {
                        // The retained guest surface blits
                        // upscaled into the scaled attachment
                        // in exact nearest blocks, as the CPU
                        // seed upscales: the load is the
                        // surface the guest left, and a linear
                        // blit would blur its texel edges into
                        // values no pass wrote, which the box
                        // resolve then keeps.
                        d.cmd_blit_image(
                            command,
                            colour.image,
                            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                            image,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            &[vk::ImageBlit::default()
                                .src_subresource(vk::ImageSubresourceLayers {
                                    aspect_mask: vk::ImageAspectFlags::COLOR,
                                    mip_level: 0,
                                    base_array_layer: 0,
                                    layer_count: 1,
                                })
                                .src_offsets([
                                    vk::Offset3D { x: 0, y: 0, z: 0 },
                                    vk::Offset3D {
                                        x: planned.stored_width as i32,
                                        y: planned.stored_height as i32,
                                        z: 1,
                                    },
                                ])
                                .dst_subresource(vk::ImageSubresourceLayers {
                                    aspect_mask: vk::ImageAspectFlags::COLOR,
                                    mip_level: 0,
                                    base_array_layer: 0,
                                    layer_count: 1,
                                })
                                .dst_offsets([
                                    vk::Offset3D { x: 0, y: 0, z: 0 },
                                    vk::Offset3D {
                                        x: planned.width as i32,
                                        y: planned.height as i32,
                                        z: 1,
                                    },
                                ])],
                            vk::Filter::NEAREST,
                        );
                    }
                    ColourStart::LoadGpu(colour) => {
                        // The retained image rests in
                        // transfer-source layout, its store
                        // barrier having made the write
                        // visible to this read.
                        d.cmd_copy_image(
                            command,
                            colour.image,
                            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                            image,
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
                                    width: planned.stored_width,
                                    height: planned.stored_height,
                                    depth: 1,
                                })],
                        );
                    }
                    _ => {
                        d.cmd_copy_buffer_to_image(
                            command,
                            res.staging_buffer,
                            image,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            &[vk::BufferImageCopy::default()
                                .buffer_offset(seed_offset)
                                .image_subresource(vk::ImageSubresourceLayers {
                                    aspect_mask: vk::ImageAspectFlags::COLOR,
                                    mip_level: 0,
                                    base_array_layer: 0,
                                    layer_count: 1,
                                })
                                .image_extent(vk::Extent3D {
                                    // A scaled pass seeds at its
                                    // raster extent; a raw pass
                                    // seeds its stored sample grid.
                                    width: if planned.scale > 1 {
                                        planned.width
                                    } else {
                                        planned.stored_width
                                    },
                                    height: if planned.scale > 1 {
                                        planned.height
                                    } else {
                                        planned.stored_height
                                    },
                                    depth: 1,
                                })],
                        );
                    }
                }
                colour_barrier(
                    vk::PipelineStageFlags::TRANSFER,
                    if multisampled {
                        vk::PipelineStageFlags::FRAGMENT_SHADER
                    } else {
                        vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                    },
                    vk::AccessFlags::TRANSFER_WRITE,
                    if multisampled {
                        vk::AccessFlags::SHADER_READ
                    } else {
                        vk::AccessFlags::COLOR_ATTACHMENT_READ
                            | vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                    },
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    if multisampled {
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
                    } else {
                        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
                    },
                    image,
                );
            }

            // The seed copy precedes the texture barriers:
            // a pass may sample the very surface it composes
            // onto, and the copy must read that image in its
            // resting layout before a direct bind moves it
            // to shader-read.
            // Texture uploads: host staging to transfer, copy every
            // level of every layer, then make them shader-readable.
            let mut transitioned: Vec<vk::Image> = Vec::new();
            for (texture, (image, _, _)) in planned.textures.iter().zip(&res.textures) {
                if texture.depth_sample.is_some() || texture.colour_sample.is_some() {
                    continue;
                }
                let range = vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: texture.levels,
                    base_array_layer: 0,
                    layer_count: texture.layers,
                };
                if texture.cached.is_some() {
                    if texture.direct {
                        // A retained colour image rests in
                        // transfer-source layout; make it
                        // shader-readable for this pass. The
                        // writer's store barrier states the
                        // write against this read across
                        // submissions on the same queue. A
                        // directly bound seed image is already
                        // shader-readable from its seed barrier.
                        // One image bound through two views
                        // (gamma and its opposite) transitions
                        // once; the second barrier would name
                        // a layout it no longer rests in.
                        if transitioned.contains(image) {
                            continue;
                        }
                        transitioned.push(*image);
                        let seeded = planned.start.seed_direct(planned.samples)
                            && matches!(&planned.start,
                                ColourStart::LoadGpu(colour) if colour.image == *image);
                        colour_barrier(
                            if seeded {
                                vk::PipelineStageFlags::FRAGMENT_SHADER
                            } else {
                                vk::PipelineStageFlags::TRANSFER
                            },
                            vk::PipelineStageFlags::VERTEX_SHADER
                                | vk::PipelineStageFlags::FRAGMENT_SHADER,
                            if seeded {
                                vk::AccessFlags::SHADER_READ
                            } else {
                                vk::AccessFlags::TRANSFER_READ
                            },
                            vk::AccessFlags::SHADER_READ,
                            if seeded {
                                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
                            } else {
                                vk::ImageLayout::TRANSFER_SRC_OPTIMAL
                            },
                            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                            *image,
                        );
                        continue;
                    }
                    // A retained image rests shader-readable
                    // from its upload submission: it entered
                    // the cache only at that scene's waited
                    // fence, and nothing writes it again, so
                    // this scene's reads need no barrier
                    // against the upload or each other.
                    continue;
                }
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
                        .image(*image)
                        .subresource_range(range)],
                );
                let copies: Vec<vk::BufferImageCopy> = texture
                    .copies
                    .iter()
                    .map(|copy| {
                        vk::BufferImageCopy::default()
                            .buffer_offset(copy.offset)
                            .image_subresource(vk::ImageSubresourceLayers {
                                aspect_mask: vk::ImageAspectFlags::COLOR,
                                mip_level: copy.level,
                                base_array_layer: copy.layer,
                                layer_count: 1,
                            })
                            .image_extent(vk::Extent3D {
                                width: copy.width,
                                height: copy.height,
                                depth: 1,
                            })
                    })
                    .collect();
                d.cmd_copy_buffer_to_image(
                    command,
                    res.staging_buffer,
                    *image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &copies,
                );
                if texture.generate_mips {
                    // Level 0 is staged; every level above it
                    // is blitted down from the one below, in
                    // order, each source level handed to the
                    // shader once its blit has read it. The
                    // last level was only ever a destination.
                    let level_range = |level: u32| vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: level,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: texture.layers,
                    };
                    let level_barrier = |level: u32,
                                         src_access: vk::AccessFlags,
                                         dst_access: vk::AccessFlags,
                                         old_layout: vk::ImageLayout,
                                         new_layout: vk::ImageLayout| {
                        d.cmd_pipeline_barrier(
                            command,
                            vk::PipelineStageFlags::TRANSFER,
                            if new_layout == vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL {
                                vk::PipelineStageFlags::FRAGMENT_SHADER
                            } else {
                                vk::PipelineStageFlags::TRANSFER
                            },
                            vk::DependencyFlags::empty(),
                            &[],
                            &[],
                            &[vk::ImageMemoryBarrier::default()
                                .src_access_mask(src_access)
                                .dst_access_mask(dst_access)
                                .old_layout(old_layout)
                                .new_layout(new_layout)
                                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                .image(*image)
                                .subresource_range(level_range(level))],
                        );
                    };
                    for level in 1..texture.levels {
                        let (src_w, src_h) = (
                            (texture.width >> (level - 1)).max(1) as i32,
                            (texture.height >> (level - 1)).max(1) as i32,
                        );
                        let (dst_w, dst_h) = (
                            (texture.width >> level).max(1) as i32,
                            (texture.height >> level).max(1) as i32,
                        );
                        level_barrier(
                            level - 1,
                            vk::AccessFlags::TRANSFER_WRITE,
                            vk::AccessFlags::TRANSFER_READ,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        );
                        d.cmd_blit_image(
                            command,
                            *image,
                            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                            *image,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            &[vk::ImageBlit::default()
                                .src_subresource(vk::ImageSubresourceLayers {
                                    aspect_mask: vk::ImageAspectFlags::COLOR,
                                    mip_level: level - 1,
                                    base_array_layer: 0,
                                    layer_count: texture.layers,
                                })
                                .src_offsets([
                                    vk::Offset3D::default(),
                                    vk::Offset3D { x: src_w, y: src_h, z: 1 },
                                ])
                                .dst_subresource(vk::ImageSubresourceLayers {
                                    aspect_mask: vk::ImageAspectFlags::COLOR,
                                    mip_level: level,
                                    base_array_layer: 0,
                                    layer_count: texture.layers,
                                })
                                .dst_offsets([
                                    vk::Offset3D::default(),
                                    vk::Offset3D { x: dst_w, y: dst_h, z: 1 },
                                ])],
                            vk::Filter::LINEAR,
                        );
                        level_barrier(
                            level - 1,
                            vk::AccessFlags::TRANSFER_READ,
                            vk::AccessFlags::SHADER_READ,
                            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        );
                    }
                    level_barrier(
                        texture.levels - 1,
                        vk::AccessFlags::TRANSFER_WRITE,
                        vk::AccessFlags::SHADER_READ,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    );
                    continue;
                }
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
                        .image(*image)
                        .subresource_range(range)],
                );
            }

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
            // Destination reads split the pass: the attachment
            // as it stands before such a draw is copied whole
            // into the destination image the draw binds, then
            // the pass resumes loading both attachments. The
            // clear, load and seed make the first segment dirty
            // too, and every draw dirties the copy again.
            let mut dest_dirty = true;
            let mut dest_copied = false;
            // Dynamic state already bound: a run of draws
            // through one pipeline at one viewport rebinds
            // only its descriptor sets and buffers.
            let mut bound_pipeline: Option<usize> = None;
            let mut bound_sets: Option<(usize, [vk::DescriptorSet; 4], [u32; 5], usize)> = None;
            // Vertex and index binds judge apart: an index
            // placement moves `firstIndex`, not the bind,
            // and a vertex placement moves `vertexOffset`
            // past its bound remainder. Both stand across
            // a destination copy, which binds nothing, and
            // a self refill, whose conversion binds only
            // the pipeline, sets, viewport and scissor
            // reset below; stencil stands with them.
            let mut bound_vertex: Option<(vk::Buffer, u64)> = None;
            let mut bound_index: Option<(vk::Buffer, u64, vk::IndexType)> = None;
            let mut bound_viewport: Option<[u32; 6]> = None;
            let mut bound_scissor: Option<vk::Rect2D> = None;
            let mut bound_stencil: Option<(u32, u32)> = None;
            for ((draw, sets), offsets) in
                planned.draws.iter().zip(draw_sets).zip(draw_offsets)
            {
                if !draw.self_refills.is_empty() {
                    // A live self window refills from the
                    // attachment as the earlier draws left
                    // it: cut the pass, convert, resume
                    // loading colour and depth whole.
                    let resume = resume_pass.expect("planned with a self refill");
                    d.cmd_end_render_pass(command);
                    colour_barrier(
                        vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                        vk::PipelineStageFlags::FRAGMENT_SHADER,
                        vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                        vk::AccessFlags::SHADER_READ,
                        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        colour_attachment,
                    );
                    for &index in &draw.self_refills {
                        record_self_convert(
                            self, d, command, planned, res, convert_sets, index,
                        );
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
                    let resume_begin = vk::RenderPassBeginInfo::default()
                        .render_pass(resume)
                        .framebuffer(framebuffer)
                        .render_area(vk::Rect2D {
                            offset: vk::Offset2D { x: 0, y: 0 },
                            extent: vk::Extent2D {
                                width: planned.width,
                                height: planned.height,
                            },
                        })
                        .clear_values(clears);
                    d.cmd_begin_render_pass(command, &resume_begin, vk::SubpassContents::INLINE);
                    // The conversion bound its own pipeline,
                    // sets and dynamic viewport and scissor.
                    bound_pipeline = None;
                    bound_sets = None;
                    bound_viewport = None;
                    bound_scissor = None;
                }
                if draw.needs_dest && planned.dest_input {
                    // The input attachment reads the colour
                    // earlier draws wrote, in tile memory: a
                    // by-region barrier under the pass's
                    // self-dependency orders those writes
                    // before this fragment read, with no pass
                    // split and no surface copy.
                    let barrier = vk::MemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
                        .dst_access_mask(vk::AccessFlags::INPUT_ATTACHMENT_READ);
                    d.cmd_pipeline_barrier(
                        command,
                        vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                        vk::PipelineStageFlags::FRAGMENT_SHADER,
                        vk::DependencyFlags::BY_REGION,
                        &[barrier],
                        &[],
                        &[],
                    );
                }
                if draw.needs_dest && !planned.dest_input && dest_dirty {
                    let resume = resume_pass.expect("planned with a destination read");
                    d.cmd_end_render_pass(command);
                    let colour_range = vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    };
                    let source = if planned.samples > 1 {
                        res.msaa_image
                    } else {
                        colour_attachment
                    };
                    let barrier = |src_stage, dst_stage, src_access, dst_access, old, new, image| {
                        d.cmd_pipeline_barrier(
                            command,
                            src_stage,
                            dst_stage,
                            vk::DependencyFlags::empty(),
                            &[],
                            &[],
                            &[vk::ImageMemoryBarrier::default()
                                .src_access_mask(src_access)
                                .dst_access_mask(dst_access)
                                .old_layout(old)
                                .new_layout(new)
                                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                .image(image)
                                .subresource_range(colour_range)],
                        );
                    };
                    barrier(
                        vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                        vk::AccessFlags::TRANSFER_READ,
                        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        source,
                    );
                    barrier(
                        if dest_copied {
                            vk::PipelineStageFlags::FRAGMENT_SHADER
                        } else {
                            vk::PipelineStageFlags::TOP_OF_PIPE
                        },
                        vk::PipelineStageFlags::TRANSFER,
                        if dest_copied {
                            vk::AccessFlags::SHADER_READ
                        } else {
                            vk::AccessFlags::empty()
                        },
                        vk::AccessFlags::TRANSFER_WRITE,
                        if dest_copied {
                            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
                        } else {
                            vk::ImageLayout::UNDEFINED
                        },
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        res.dest_image,
                    );
                    d.cmd_copy_image(
                        command,
                        source,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        res.dest_image,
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
                    barrier(
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::FRAGMENT_SHADER,
                        vk::AccessFlags::TRANSFER_WRITE,
                        vk::AccessFlags::SHADER_READ,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        res.dest_image,
                    );
                    barrier(
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                        vk::AccessFlags::TRANSFER_READ,
                        vk::AccessFlags::COLOR_ATTACHMENT_READ
                            | vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                        source,
                    );
                    let resume_begin = vk::RenderPassBeginInfo::default()
                        .render_pass(resume)
                        .framebuffer(framebuffer)
                        .render_area(vk::Rect2D {
                            offset: vk::Offset2D { x: 0, y: 0 },
                            extent: vk::Extent2D {
                                width: planned.width,
                                height: planned.height,
                            },
                        })
                        .clear_values(clears);
                    d.cmd_begin_render_pass(command, &resume_begin, vk::SubpassContents::INLINE);
                    dest_copied = true;
                }
                let cached = &self.state.pipelines[draw.pipeline];
                if bound_pipeline != Some(draw.pipeline) {
                    d.cmd_bind_pipeline(
                        command,
                        vk::PipelineBindPoint::GRAPHICS,
                        cached.pipeline
                    );
                    bound_pipeline = Some(draw.pipeline);
                    binds.pipeline += 1;
                }
                // Shared sets rebind only where a handle or
                // a dynamic offset moved; a lone texture-set
                // change binds set 2 alone.
                let bound = (draw.pipeline, *sets, offsets.0, offsets.1);
                if bound_sets != Some(bound) {
                    let texture_only = bound_sets.is_some_and(|held| {
                        held.0 == bound.0
                            && held.1[0] == bound.1[0]
                            && held.1[1] == bound.1[1]
                            && held.1[3] == bound.1[3]
                            && held.2 == bound.2
                            && held.3 == bound.3
                    });
                    if texture_only {
                        d.cmd_bind_descriptor_sets(
                            command,
                            vk::PipelineBindPoint::GRAPHICS,
                            cached.layout,
                            2,
                            &sets[2..3],
                            &[],
                        );
                        binds.descriptor_texture += 1;
                    } else {
                        d.cmd_bind_descriptor_sets(
                            command,
                            vk::PipelineBindPoint::GRAPHICS,
                            cached.layout,
                            0,
                            sets,
                            &offsets.0[..offsets.1],
                        );
                        binds.descriptor_full += 1;
                    }
                    bound_sets = Some(bound);
                }
                let viewport = [
                    draw.viewport.x.to_bits(),
                    draw.viewport.y.to_bits(),
                    draw.viewport.width.to_bits(),
                    draw.viewport.height.to_bits(),
                    draw.viewport.min_depth.to_bits(),
                    draw.viewport.max_depth.to_bits(),
                ];
                if bound_viewport != Some(viewport) {
                    d.cmd_set_viewport(command, 0, &[draw.viewport]);
                    bound_viewport = Some(viewport);
                    binds.viewport += 1;
                }
                if bound_scissor != Some(draw.scissor) {
                    d.cmd_set_scissor(command, 0, &[draw.scissor]);
                    bound_scissor = Some(draw.scissor);
                    binds.scissor += 1;
                }
                if bound_stencil != Some(draw.stencil_refs) {
                    d.cmd_set_stencil_reference(
                        command,
                        vk::StencilFaceFlags::FRONT,
                        draw.stencil_refs.0,
                    );
                    d.cmd_set_stencil_reference(
                        command,
                        vk::StencilFaceFlags::BACK,
                        draw.stencil_refs.1,
                    );
                    bound_stencil = Some(draw.stencil_refs);
                    binds.stencil += 1;
                }
                let vertex_buffer = draw.vertex_buffer.unwrap_or(res.arena_buffer);
                let (vertex_bound, vertex_offset) =
                    vertex_bind(draw.vertex_offset, draw.packed_stride);
                if bound_vertex != Some((vertex_buffer, vertex_bound)) {
                    d.cmd_bind_vertex_buffers(command, 0, &[vertex_buffer], &[vertex_bound]);
                    bound_vertex = Some((vertex_buffer, vertex_bound));
                    binds.vertex += 1;
                }
                let index_buffer = draw.index_buffer.unwrap_or(res.arena_buffer);
                let (index_bound, first_index) =
                    index_bind(draw.index_offset, draw.index_type);
                if bound_index != Some((index_buffer, index_bound, draw.index_type)) {
                    d.cmd_bind_index_buffer(
                        command,
                        index_buffer,
                        index_bound,
                        draw.index_type,
                    );
                    bound_index = Some((index_buffer, index_bound, draw.index_type));
                    binds.index += 1;
                }
                d.cmd_draw_indexed(
                    command,
                    draw.index_count,
                    1,
                    first_index,
                    vertex_offset,
                    0,
                );
                dest_dirty = true;
            }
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

/// Convert one self window out of the colour attachment,
/// which the caller has already made shader-readable and
/// restores afterwards: the converted image is written
/// whole and made shader-readable for the reader. The
/// caller is recording on the live command buffer inside
/// `record`'s safety contract.
#[allow(clippy::too_many_arguments)]
unsafe fn record_self_convert(
    renderer: &GxmSceneRenderer,
    d: &ash::Device,
    command: vk::CommandBuffer,
    planned: &PlannedScene,
    res: &SceneResources,
    convert_sets: &[Option<(vk::DescriptorSet, vk::Framebuffer)>],
    index: usize,
) {
    let texture = &planned.textures[index];
    let Some(ColourSamplePlan::SelfWindow { convert, .. }) = &texture.colour_sample else {
        return;
    };
    let Some((set, framebuffer)) = convert_sets[index] else {
        return;
    };
    let image = res.textures[index].0;
    let range = vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: 0,
        layer_count: 1,
    };
    let barrier = |src_stage, dst_stage, src_access, dst_access, old_layout, new_layout| {
        // SAFETY: as the caller's recording contract.
        unsafe {
            d.cmd_pipeline_barrier(
                command,
                src_stage,
                dst_stage,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[vk::ImageMemoryBarrier::default()
                    .src_access_mask(src_access)
                    .dst_access_mask(dst_access)
                    .old_layout(old_layout)
                    .new_layout(new_layout)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(image)
                    .subresource_range(range)],
            );
        }
    };
    barrier(
        vk::PipelineStageFlags::FRAGMENT_SHADER,
        vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
        vk::AccessFlags::SHADER_READ,
        vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
        vk::ImageLayout::UNDEFINED,
        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
    );
    let convert = &renderer.state.colour_converts[*convert];
    let pass_begin = vk::RenderPassBeginInfo::default()
        .render_pass(convert.render_pass)
        .framebuffer(framebuffer)
        .render_area(vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D {
                width: texture.width,
                height: texture.height,
            },
        });
    // SAFETY: as the caller's recording contract.
    unsafe {
        d.cmd_begin_render_pass(command, &pass_begin, vk::SubpassContents::INLINE);
        d.cmd_bind_pipeline(command, vk::PipelineBindPoint::GRAPHICS, convert.pipeline);
        d.cmd_bind_descriptor_sets(
            command,
            vk::PipelineBindPoint::GRAPHICS,
            convert.layout,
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
                width: texture.width as f32,
                height: texture.height as f32,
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
                    width: texture.width,
                    height: texture.height,
                },
            }],
        );
        d.cmd_draw(command, 3, 1, 0, 0);
        d.cmd_end_render_pass(command);
    }
    barrier(
        vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
        vk::PipelineStageFlags::VERTEX_SHADER | vk::PipelineStageFlags::FRAGMENT_SHADER,
        vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
        vk::AccessFlags::SHADER_READ,
        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
    );
}
