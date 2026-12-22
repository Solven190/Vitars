//! Synchronous image-to-CPU copies over pooled objects.
//!
//! A materialisation queues its copy behind every pass
//! already submitted and waits the fence, so the bytes
//! are the surface as last written; that drain is the
//! price of the consumer truly needing CPU bytes, and
//! nothing here removes it. What it removes is the
//! per-copy object churn around the drain: the stateless
//! copy created and destroyed a command pool, command
//! buffer, fence, buffer and a fresh device-memory
//! allocation for every surface, mapped and unmapped
//! it, and copied the bytes out twice. The pool keeps
//! one of each for the renderer's life, grows the
//! buffer only past the largest copy seen, stays
//! mapped, and lands each surface in one copy. Surfaces
//! one consumer needs together copy in one submission
//! behind one fence, so a composite overlay drains the
//! queue once, not once a surface.

use super::*;

/// One image's regions in a pooled copy: the image, its
/// copy regions naming offsets in the pooled buffer,
/// and whether the transfer-source resting layout needs
/// its visibility barrier before the copy (colour
/// surfaces do; a depth surface's store was made
/// visible by the fence its writer waited).
pub(super) type ReadbackCopy<'a> = (vk::Image, &'a [vk::BufferImageCopy], bool);

/// Renderer-lifetime objects for synchronous readbacks.
/// Every copy is fence-waited before it returns, so the
/// objects are never in flight between calls and reuse
/// needs no further proof. Destroyed by the state's
/// drop after its device idle, or after a failed copy
/// idled the device; a copy whose failure could not be
/// idled leaks its handles rather than destroying them
/// in flight, and the pool stands empty for the next.
pub(super) struct ReadbackPool {
    pool: vk::CommandPool,
    command: vk::CommandBuffer,
    fence: vk::Fence,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    /// Persistently mapped host memory, as an address:
    /// valid while `memory` stands, sized `capacity`.
    mapped: usize,
    capacity: u64,
    /// Submissions and buffer allocations so far: the
    /// counters a test pins one drain a batch and no
    /// steady-state allocation against.
    pub(super) submissions: u64,
    pub(super) allocations: u64,
}

impl ReadbackPool {
    pub(super) fn new() -> Self {
        Self {
            pool: vk::CommandPool::null(),
            command: vk::CommandBuffer::null(),
            fence: vk::Fence::null(),
            buffer: vk::Buffer::null(),
            memory: vk::DeviceMemory::null(),
            mapped: 0,
            capacity: 0,
            submissions: 0,
            allocations: 0,
        }
    }

    /// Destroy every pooled object. The caller idled
    /// the device, or every copy was fence-waited.
    pub(super) fn destroy(&mut self, device: &ash::Device) {
        // SAFETY: created on this device; nothing
        // submitted names them, per the caller contract.
        unsafe {
            if self.memory != vk::DeviceMemory::null() && self.mapped != 0 {
                device.unmap_memory(self.memory);
            }
            if self.fence != vk::Fence::null() {
                device.destroy_fence(self.fence, None);
            }
            if self.pool != vk::CommandPool::null() {
                device.destroy_command_pool(self.pool, None);
            }
            if self.buffer != vk::Buffer::null() {
                device.destroy_buffer(self.buffer, None);
            }
            if self.memory != vk::DeviceMemory::null() {
                device.free_memory(self.memory, None);
            }
        }
        *self = Self {
            submissions: self.submissions,
            allocations: self.allocations,
            ..Self::new()
        };
    }

    /// The pooled objects, created on first use and the
    /// buffer grown past `total` where it must: the
    /// previous copy was fence-waited, so the old buffer
    /// is unnamed when it is replaced.
    fn ensure(&mut self, device: &Device, total: u64) -> Result<(), VulkanError> {
        let d = device.handle();
        if self.pool == vk::CommandPool::null() {
            let family = device
                .candidate()
                .graphics_family
                .expect("selection only picks a graphics family");
            let pool_info = vk::CommandPoolCreateInfo::default()
                .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
                .queue_family_index(family);
            // SAFETY: pool_info outlives the call.
            self.pool = unsafe { d.create_command_pool(&pool_info, None) }?;
            let command_info = vk::CommandBufferAllocateInfo::default()
                .command_pool(self.pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1);
            // SAFETY: command_info outlives the call.
            self.command = match unsafe { d.allocate_command_buffers(&command_info) } {
                Ok(commands) => commands[0],
                Err(error) => {
                    self.destroy(d);
                    return Err(error.into());
                }
            };
            let fence_info = vk::FenceCreateInfo::default();
            // SAFETY: fence_info outlives the call.
            self.fence = match unsafe { d.create_fence(&fence_info, None) } {
                Ok(fence) => fence,
                Err(error) => {
                    self.destroy(d);
                    return Err(error.into());
                }
            };
        }
        if total > self.capacity {
            let (buffer, memory) =
                host_buffer(device, total, vk::BufferUsageFlags::TRANSFER_DST)?;
            // SAFETY: host-visible coherent memory, sized
            // for the buffer just bound to it.
            let mapped = match unsafe {
                d.map_memory(memory, 0, total, vk::MemoryMapFlags::empty())
            } {
                Ok(mapped) => mapped,
                Err(error) => {
                    // SAFETY: never submitted naming these.
                    unsafe {
                        d.destroy_buffer(buffer, None);
                        d.free_memory(memory, None);
                    }
                    return Err(error.into());
                }
            };
            // SAFETY: the previous copy was fence-waited,
            // so nothing names the replaced buffer.
            unsafe {
                if self.memory != vk::DeviceMemory::null() {
                    d.unmap_memory(self.memory);
                }
                if self.buffer != vk::Buffer::null() {
                    d.destroy_buffer(self.buffer, None);
                }
                if self.memory != vk::DeviceMemory::null() {
                    d.free_memory(self.memory, None);
                }
            }
            self.buffer = buffer;
            self.memory = memory;
            self.mapped = mapped as usize;
            self.capacity = total;
            self.allocations += 1;
        }
        Ok(())
    }

    /// Copy every image's regions into the pooled buffer
    /// in one submission and wait its fence: the copy
    /// queues behind any in-flight passes on the same
    /// queue, so the bytes are each surface as last
    /// written. The returned slice is the pooled buffer's
    /// first `total` bytes; the caller copies out what it
    /// keeps before the next copy reuses them.
    pub(super) fn copy_images(
        &mut self,
        device: &Device,
        copies: &[ReadbackCopy<'_>],
        total: u64,
    ) -> Result<&[u8], VulkanError> {
        let total = total.max(16);
        self.ensure(device, total)?;
        let d = device.handle().clone();
        let run = (|| -> Result<(), VulkanError> {
            // SAFETY: the previous copy was fence-waited,
            // so the command buffer is resettable and the
            // fence unsignalled-or-resettable.
            unsafe {
                d.reset_command_buffer(self.command, vk::CommandBufferResetFlags::empty())?;
                d.reset_fences(&[self.fence])?;
            }
            let begin_info = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            // SAFETY: the command buffer was just reset.
            unsafe { d.begin_command_buffer(self.command, &begin_info) }?;
            // SAFETY: recording on the live command
            // buffer; each image rests in transfer-source
            // layout and its owner outlives this
            // submission, whose fence is waited below.
            unsafe {
                for &(image, regions, barrier) in copies {
                    if barrier {
                        d.cmd_pipeline_barrier(
                            self.command,
                            vk::PipelineStageFlags::TRANSFER,
                            vk::PipelineStageFlags::TRANSFER,
                            vk::DependencyFlags::empty(),
                            &[],
                            &[],
                            &[vk::ImageMemoryBarrier::default()
                                .src_access_mask(vk::AccessFlags::TRANSFER_READ)
                                .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
                                .old_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                                .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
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
                    }
                    d.cmd_copy_image_to_buffer(
                        self.command,
                        image,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        self.buffer,
                        regions,
                    );
                }
                d.end_command_buffer(self.command)?;
            }
            let commands = [self.command];
            let submit = vk::SubmitInfo::default().command_buffers(&commands);
            self.submissions += 1;
            // The queue lock covers the submit only: holding
            // it across the fence wait stalls present
            // submission CPU-side for the whole drain, and a
            // fence wait needs no queue synchronisation.
            let submitted = {
                let _queue = device.lock_queue();
                // SAFETY: submit outlives the call and the
                // queue lock is held.
                unsafe { d.queue_submit(device.graphics_queue(), &[submit], self.fence) }
            };
            let submitted = match submitted {
                // SAFETY: the fence was submitted above.
                Ok(()) => unsafe { d.wait_for_fences(&[self.fence], true, u64::MAX) },
                Err(error) => Err(error),
            };
            submitted?;
            Ok(())
        })();
        if let Err(error) = run {
            // A failed submit or wait may leave the copy
            // in flight: idle before the pooled objects
            // are reused or destroyed, and leak them
            // rather than reuse in flight if even that
            // fails. The pool stands empty either way.
            // SAFETY: device_wait_idle is valid here.
            if unsafe { d.device_wait_idle() }.is_ok() {
                self.destroy(&d);
            } else {
                *self = Self {
                    submissions: self.submissions,
                    allocations: self.allocations,
                    ..Self::new()
                };
            }
            return Err(error);
        }
        // SAFETY: host-visible coherent memory, mapped
        // for `capacity` and the fence proved the copy
        // of `total` bytes finished.
        Ok(unsafe { std::slice::from_raw_parts(self.mapped as *const u8, total as usize) })
    }
}

/// Materialise retained colour images' tight bytes on
/// the CPU, for the consumers that truly need them: an
/// inexact sample reconstruction, a raw64 window or an
/// overlap seed. Surfaces one consumer needs together
/// copy in one submission behind one fence; callers
/// cache the bytes in the entries they came from, so a
/// surface crosses at most once a chain.
pub(super) fn materialise_colour(
    pool: &mut ReadbackPool,
    device: &Device,
    colours: &[ColourRef],
) -> Result<Vec<Arc<[u8]>>, VulkanError> {
    let mut regions: Vec<vk::BufferImageCopy> = Vec::with_capacity(colours.len());
    let mut spans: Vec<(u64, u64)> = Vec::with_capacity(colours.len());
    let mut total = 0u64;
    for colour in colours {
        // A copy offset aligns to the texel size; eight
        // covers every kind's.
        total = total.div_ceil(8) * 8;
        let size = colour.kind.readback_size(colour.width, colour.height);
        regions.push(
            vk::BufferImageCopy::default()
                .buffer_offset(total)
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_extent(vk::Extent3D {
                    width: colour.width,
                    height: colour.height,
                    depth: 1,
                }),
        );
        spans.push((total, size));
        total += size;
    }
    let copies: Vec<ReadbackCopy<'_>> = colours
        .iter()
        .zip(&regions)
        .map(|(colour, region)| (colour.image, std::slice::from_ref(region), true))
        .collect();
    let copied = pool.copy_images(device, &copies, total)?;
    Ok(colours
        .iter()
        .zip(&spans)
        .map(|(colour, &(offset, size))| {
            let mut bytes: Arc<[u8]> =
                Arc::from(&copied[offset as usize..(offset + size) as usize]);
            if let Some(pixels) = Arc::get_mut(&mut bytes) {
                fix_alpha_not_stored(colour.guest_format, pixels);
            }
            bytes
        })
        .collect())
}

/// Copy one depth image's regions to the CPU through
/// the pool, in guest-plane layout order the caller
/// laid out. No barrier: the retained image rests in
/// transfer-source layout, its store made visible by
/// the fence the drawing scene waited.
pub(super) fn copy_depth_regions(
    pool: &mut ReadbackPool,
    device: &Device,
    image: vk::Image,
    total: u64,
    regions: &[vk::BufferImageCopy],
) -> Result<Vec<u8>, VulkanError> {
    Ok(pool
        .copy_images(device, &[(image, regions, false)], total)?
        .to_vec())
}
