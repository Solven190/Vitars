use super::*;

/// One image holding `pattern` tight rows, resting in
/// transfer-source layout as a retained surface does.
fn pattern_image(
    device: &Device,
    width: u32,
    height: u32,
    pattern: &[u8],
) -> (vk::Image, vk::DeviceMemory, vk::ImageView) {
    let (image, memory, view) = create_image(
        device,
        width,
        height,
        vk::Format::R8G8B8A8_UNORM,
        vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC,
        vk::ImageAspectFlags::COLOR,
    )
    .expect("image");
    let (buffer, staging) = host_buffer(
        device,
        pattern.len() as u64,
        vk::BufferUsageFlags::TRANSFER_SRC,
    )
    .expect("staging");
    let d = device.handle();
    // SAFETY: host-visible coherent staging, sized for the pattern.
    unsafe {
        let mapped = d
            .map_memory(staging, 0, pattern.len() as u64, vk::MemoryMapFlags::empty())
            .expect("map");
        std::ptr::copy_nonoverlapping(pattern.as_ptr(), mapped.cast::<u8>(), pattern.len());
        d.unmap_memory(staging);
    }
    let family = device.candidate().graphics_family.expect("family");
    let pool_info = vk::CommandPoolCreateInfo::default().queue_family_index(family);
    // SAFETY: pool_info outlives the call.
    let pool = unsafe { d.create_command_pool(&pool_info, None) }.expect("pool");
    let command_info = vk::CommandBufferAllocateInfo::default()
        .command_pool(pool)
        .level(vk::CommandBufferLevel::PRIMARY)
        .command_buffer_count(1);
    // SAFETY: command_info outlives the call.
    let command = unsafe { d.allocate_command_buffers(&command_info) }.expect("command")[0];
    let begin = vk::CommandBufferBeginInfo::default()
        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
    // SAFETY: fresh command buffer.
    unsafe { d.begin_command_buffer(command, &begin) }.expect("begin");
    let range = vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: 0,
        layer_count: 1,
    };
    let barrier = |old, new, src, dst| {
        vk::ImageMemoryBarrier::default()
            .src_access_mask(src)
            .dst_access_mask(dst)
            .old_layout(old)
            .new_layout(new)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(image)
            .subresource_range(range)
    };
    // SAFETY: recording on the live command buffer; the
    // image and staging outlive the fence wait below.
    unsafe {
        d.cmd_pipeline_barrier(
            command,
            vk::PipelineStageFlags::TOP_OF_PIPE,
            vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[barrier(
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::AccessFlags::empty(),
                vk::AccessFlags::TRANSFER_WRITE,
            )],
        );
        d.cmd_copy_buffer_to_image(
            command,
            buffer,
            image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &[vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_extent(vk::Extent3D {
                    width,
                    height,
                    depth: 1,
                })],
        );
        d.cmd_pipeline_barrier(
            command,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[barrier(
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::TRANSFER_READ,
            )],
        );
        d.end_command_buffer(command).expect("end");
    }
    let fence_info = vk::FenceCreateInfo::default();
    // SAFETY: fence_info outlives the call.
    let fence = unsafe { d.create_fence(&fence_info, None) }.expect("fence");
    let commands = [command];
    let submit = vk::SubmitInfo::default().command_buffers(&commands);
    {
        let _queue = device.lock_queue();
        // SAFETY: submit outlives the call; queue lock held.
        unsafe { d.queue_submit(device.graphics_queue(), &[submit], fence) }.expect("submit");
    }
    // SAFETY: the fence was submitted above.
    unsafe { d.wait_for_fences(&[fence], true, u64::MAX) }.expect("wait");
    // SAFETY: the fence proved the upload finished.
    unsafe {
        d.destroy_fence(fence, None);
        d.destroy_command_pool(pool, None);
        d.destroy_buffer(buffer, None);
        d.free_memory(staging, None);
    }
    (image, memory, view)
}

fn colour_ref(image: vk::Image, view: vk::ImageView, width: u32, height: u32) -> ColourRef {
    ColourRef {
        image,
        view,
        present_view: vk::ImageView::null(),
        sample_views: [vk::ImageView::null(); 2],
        width,
        height,
        kind: ColourKind::Unorm8,
        guest_format: 0,
        sampleable: false,
    }
}

fn destroy_pattern(device: &Device, image: (vk::Image, vk::DeviceMemory, vk::ImageView)) {
    let d = device.handle();
    // SAFETY: every copy naming it was fence-waited.
    unsafe {
        d.destroy_image_view(image.2, None);
        d.destroy_image(image.0, None);
        d.free_memory(image.1, None);
    }
}

/// A pair materialised together crosses in one
/// submission over one pooled allocation, byte for byte;
/// the next pair reuses both, and a smaller surface
/// after them neither reallocates nor reads stale bytes
/// past its own extent.
#[test]
fn pooled_batch_materialises_exact_pixels_in_one_submission() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let pattern = |seed: u32, texels: u32| -> Vec<u8> {
        (0..texels * 4)
            .map(|i| ((i * 7 + seed) % 251) as u8)
            .collect()
    };
    let a_pattern = pattern(3, 64 * 32);
    let b_pattern = pattern(91, 48 * 40);
    let a = pattern_image(&device, 64, 32, &a_pattern);
    let b = pattern_image(&device, 48, 40, &b_pattern);
    let refs = [
        colour_ref(a.0, a.2, 64, 32),
        colour_ref(b.0, b.2, 48, 40),
    ];
    let mut pool = ReadbackPool::new();
    for round in 0..2 {
        let bytes = materialise_colour(&mut pool, &device, &refs).expect("batch");
        assert_eq!(&*bytes[0], &a_pattern[..], "round {round} first");
        assert_eq!(&*bytes[1], &b_pattern[..], "round {round} second");
        assert_eq!(pool.submissions, round + 1, "one drain a pair");
        assert_eq!(pool.allocations, 1, "one pooled allocation");
    }
    // A single smaller surface reuses the pooled buffer
    // whole and returns only its own tight bytes.
    let bytes = materialise_colour(&mut pool, &device, &refs[1..]).expect("single");
    assert_eq!(&*bytes[0], &b_pattern[..]);
    assert_eq!(pool.allocations, 1);
    // Growing past the pooled capacity reallocates once
    // and still lands exact.
    let big_pattern = pattern(17, 256 * 128);
    let big = pattern_image(&device, 256, 128, &big_pattern);
    let bytes = materialise_colour(
        &mut pool,
        &device,
        &[colour_ref(big.0, big.2, 256, 128)],
    )
    .expect("grown");
    assert_eq!(&*bytes[0], &big_pattern[..]);
    assert_eq!(pool.allocations, 2);
    pool.destroy(device.handle());
    destroy_pattern(&device, a);
    destroy_pattern(&device, b);
    destroy_pattern(&device, big);
}

/// Depth-region copies ride the same pool: two
/// sub-rectangles of one image land at their offsets
/// exact, in one submission.
#[test]
fn pooled_depth_regions_land_exact() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let (width, height) = (32, 16);
    let pattern: Vec<u8> = (0..width * height * 4)
        .map(|i| (i % 251) as u8)
        .collect();
    let image = pattern_image(&device, width, height, &pattern);
    let region = |x: i32, y: i32, w: u32, h: u32, offset: u64| {
        vk::BufferImageCopy::default()
            .buffer_offset(offset)
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .image_offset(vk::Offset3D { x, y, z: 0 })
            .image_extent(vk::Extent3D {
                width: w,
                height: h,
                depth: 1,
            })
    };
    let regions = [region(4, 2, 8, 3, 0), region(0, 15, 32, 1, 96)];
    let mut pool = ReadbackPool::new();
    let copied = copy_depth_regions(&mut pool, &device, image.0, 224, &regions).expect("copy");
    let row = |y: usize, x: usize, w: usize| {
        &pattern[(y * width as usize + x) * 4..(y * width as usize + x + w) * 4]
    };
    assert_eq!(&copied[0..32], row(2, 4, 8));
    assert_eq!(&copied[32..64], row(3, 4, 8));
    assert_eq!(&copied[64..96], row(4, 4, 8));
    assert_eq!(&copied[96..224], row(15, 0, 32));
    assert_eq!(pool.submissions, 1);
    pool.destroy(device.handle());
    destroy_pattern(&device, image);
}

/// Synthetic bench, debug profile: two 960x544
/// materialisations a round, the phone log's steady
/// count, through the pooled batch.
#[test]
#[ignore = "bench: run explicitly with --ignored"]
fn bench_materialise_pair() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let (width, height) = (960, 544);
    let pattern: Vec<u8> = (0..width * height * 4)
        .map(|i| (i % 251) as u8)
        .collect();
    let a = pattern_image(&device, width, height, &pattern);
    let b = pattern_image(&device, width, height, &pattern);
    let refs = [
        colour_ref(a.0, a.2, width, height),
        colour_ref(b.0, b.2, width, height),
    ];
    let mut pool = ReadbackPool::new();
    // Warm the pool: steady state is the measured shape.
    materialise_colour(&mut pool, &device, &refs).expect("warm");
    let rounds = 60;
    let mut times = Vec::new();
    for _ in 0..rounds {
        let started = std::time::Instant::now();
        let bytes = materialise_colour(&mut pool, &device, &refs).expect("read");
        assert_eq!(&*bytes[0], &pattern[..]);
        assert_eq!(&*bytes[1], &pattern[..]);
        times.push(started.elapsed());
    }
    times.sort();
    eprintln!(
        "bench materialise pair pooled batch: median {:.3}ms",
        times[rounds / 2].as_secs_f64() * 1000.0
    );
    pool.destroy(device.handle());
    destroy_pattern(&device, a);
    destroy_pattern(&device, b);
}
