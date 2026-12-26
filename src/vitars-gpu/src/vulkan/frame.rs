//! Frame slots and the synchronisation every submit
//! shares: fences, semaphores, command pools and the
//! upload ring placement. Fourth file of the renderer
//! restructure (`docs/vulkan-restructure.md`, gate 3);
//! the old renderer calls everything here, so the slot
//! the present cycle reuses, the pools scene and
//! readback work allocate from, and the fence waits
//! that pace them are exactly what they were before
//! the move, spelled once. The GPU ring buffer itself
//! still lives with its old-tree owners (the scene
//! arena staging buffer and the readback buffer); what
//! moved here is the placement arithmetic they reserve
//! through, and the segment type the scene slice will
//! own a buffer with.

use std::sync::MutexGuard;

use ash::vk;

use super::VulkanError;
use super::device::Device;

/// Create a command pool on the device's one graphics
/// family. `reset_command_buffer` is the present and
/// readback shape, whose one command buffer is reset
/// and re-recorded each cycle; scene pools reset
/// whole at recycle and leave it off.
pub(crate) fn create_command_pool(
    device: &Device,
    reset_command_buffer: bool,
) -> Result<vk::CommandPool, VulkanError> {
    let family = device
        .candidate()
        .graphics_family
        .expect("selection only picks a graphics family");
    let mut pool_info = vk::CommandPoolCreateInfo::default().queue_family_index(family);
    if reset_command_buffer {
        pool_info = pool_info.flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
    }
    // SAFETY: pool_info outlives the call.
    Ok(unsafe { device.handle().create_command_pool(&pool_info, None) }?)
}

/// Allocate the one primary command buffer a pool
/// here carries. Every recording path in the old tree
/// allocates exactly one; a second buffer from the
/// same pool is a new shape, not a count change.
pub(crate) fn allocate_primary_command(
    device: &ash::Device,
    pool: vk::CommandPool,
) -> Result<vk::CommandBuffer, VulkanError> {
    let command_info = vk::CommandBufferAllocateInfo::default()
        .command_pool(pool)
        .level(vk::CommandBufferLevel::PRIMARY)
        .command_buffer_count(1);
    // SAFETY: command_info outlives the call and names
    // a live pool of this device.
    Ok(unsafe { device.allocate_command_buffers(&command_info) }?[0])
}

/// Create a fence, signaled where the first wait must
/// pass at once (the present slot) and unsignaled
/// where a submit is what signals it (scene,
/// readback and one-shot work).
pub(crate) fn create_fence(
    device: &ash::Device,
    signaled: bool,
) -> Result<vk::Fence, VulkanError> {
    let mut fence_info = vk::FenceCreateInfo::default();
    if signaled {
        fence_info = fence_info.flags(vk::FenceCreateFlags::SIGNALED);
    }
    // SAFETY: fence_info outlives the call.
    Ok(unsafe { device.create_fence(&fence_info, None) }?)
}

/// Create a binary semaphore: the acquire signal a
/// present submit waits, and the per-image finished
/// signal a present waits.
pub(crate) fn create_semaphore(
    device: &ash::Device,
) -> Result<vk::Semaphore, VulkanError> {
    let semaphore_info = vk::SemaphoreCreateInfo::default();
    // SAFETY: semaphore_info outlives the call.
    Ok(unsafe { device.create_semaphore(&semaphore_info, None) }?)
}

/// Wait one fence whole: the submit that signals it
/// is done, so everything it named may be reused,
/// recycled or destroyed. No timeout anywhere in the
/// old tree; a fence that never signals is a hang the
/// log names by the wait that never returned, not a
/// timeout recovery invented here.
pub(crate) fn wait_fence(
    device: &ash::Device,
    fence: vk::Fence,
) -> Result<(), vk::Result> {
    // SAFETY: the fence came from this device and
    // stays live for the wait.
    unsafe { device.wait_for_fences(&[fence], true, u64::MAX) }
}

/// Reset one fence for its next submit. The caller
/// has waited it, or never submitted it, since the
/// last reset; resetting a fence a pending submit
/// will signal is the caller's error to not make.
pub(crate) fn reset_fence(
    device: &ash::Device,
    fence: vk::Fence,
) -> Result<(), vk::Result> {
    // SAFETY: the fence is live and, per the caller
    // contract above, no pending submit signals it.
    unsafe { device.reset_fences(&[fence]) }
}

/// Reset one command buffer for re-recording. The
/// caller has waited the fence of the submit that
/// last ran it, so it is not pending.
pub(crate) fn reset_command(
    device: &ash::Device,
    command: vk::CommandBuffer,
) -> Result<(), vk::Result> {
    // SAFETY: per the caller contract above, the
    // buffer is complete and its pool allows the
    // individual reset.
    unsafe { device.reset_command_buffer(command, vk::CommandBufferResetFlags::empty()) }
}

/// Begin recording one primary command buffer.
/// `one_time` is the scene, readback and one-shot
/// shape, submitted once and then reset whole or
/// re-allocated; the present slot re-records its
/// buffer every cycle and leaves it off.
pub(crate) fn begin_command(
    device: &ash::Device,
    command: vk::CommandBuffer,
    one_time: bool,
) -> Result<(), vk::Result> {
    let mut begin_info = vk::CommandBufferBeginInfo::default();
    if one_time {
        begin_info = begin_info.flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
    }
    // SAFETY: begin_info outlives the call; the buffer
    // was just allocated or reset and is not recording.
    unsafe { device.begin_command_buffer(command, &begin_info) }
}

/// Submit under the queue lock the caller already
/// holds. The lock's scope is the caller's decision
/// and differs by path (submit only, submit and
/// present, submit and wait), so it is taken here as
/// proof, never acquired: acquiring it inside would
/// change which work another thread may interleave.
pub(crate) fn submit_locked(
    device: &Device,
    _queue: &MutexGuard<'_, ()>,
    submits: &[vk::SubmitInfo<'_>],
    fence: vk::Fence,
) -> Result<(), vk::Result> {
    // SAFETY: the submits and everything they borrow
    // outlive the call; the queue is the device's one
    // graphics queue, held under its lock by the
    // caller, and the fence is live or null.
    unsafe {
        device
            .handle()
            .queue_submit(device.graphics_queue(), submits, fence)
    }
}

/// The one frame in flight on the present path: its
/// command pool and buffer, the semaphore acquire
/// signals and the submit waits, and the fence that
/// says the previous submit finished before either
/// is reused. One slot is enough while the present
/// cycle waits its fence every frame; how many slots
/// the new renderer rotates is the scene and screen
/// slices' measurement to make, starting from this
/// shape.
pub(crate) struct FrameSlot {
    pool: vk::CommandPool,
    command: vk::CommandBuffer,
    available: vk::Semaphore,
    fence: vk::Fence,
    /// Recovery could not release an acquired image;
    /// the sync state is unknown, so presenting again
    /// refuses by name instead.
    broken: bool,
}

impl FrameSlot {
    pub(crate) fn new(device: &Device) -> Result<Self, VulkanError> {
        let d = device.handle();
        let pool = create_command_pool(device, true)?;
        let built = (|| {
            let command = allocate_primary_command(d, pool)?;
            let available = create_semaphore(d)?;
            // Signaled, so the first frame's wait
            // passes at once.
            let fence = match create_fence(d, true) {
                Ok(fence) => fence,
                Err(error) => {
                    // SAFETY: the semaphore was never
                    // submitted or waited.
                    unsafe { d.destroy_semaphore(available, None) };
                    return Err(error);
                }
            };
            Ok(Self {
                pool,
                command,
                available,
                fence,
                broken: false,
            })
        })();
        if built.is_err() {
            // SAFETY: nothing from the pool was
            // submitted.
            unsafe { d.destroy_command_pool(pool, None) };
        }
        built
    }

    /// The slot's one command buffer, re-recorded
    /// each cycle after [`Self::wait`].
    pub(crate) fn command(&self) -> vk::CommandBuffer {
        self.command
    }

    /// The semaphore acquire signals and the submit
    /// waits.
    pub(crate) fn available(&self) -> vk::Semaphore {
        self.available
    }

    /// The fence the submit signals and the next
    /// cycle waits.
    pub(crate) fn fence(&self) -> vk::Fence {
        self.fence
    }

    /// Whether recovery failed and presenting must
    /// refuse by name.
    pub(crate) fn broken(&self) -> bool {
        self.broken
    }

    /// Mark the slot broken: an acquired image could
    /// not be released, so its sync state is unknown.
    pub(crate) fn mark_broken(&mut self) {
        self.broken = true;
    }

    /// Wait the slot's fence: the previous submit is
    /// done, so its command buffer, semaphore and
    /// everything the submit named may be reused.
    pub(crate) fn wait(&self, device: &Device) -> Result<(), VulkanError> {
        Ok(wait_fence(device.handle(), self.fence)?)
    }

    /// Destroy everything the slot owns. The caller
    /// has waited the device idle, so nothing
    /// submitted still uses any of it.
    pub(crate) fn destroy(self, device: &ash::Device) {
        // SAFETY: the device is idle; the pool frees
        // its command buffer.
        unsafe {
            device.destroy_semaphore(self.available, None);
            device.destroy_fence(self.fence, None);
            device.destroy_command_pool(self.pool, None);
        }
    }
}

/// One frame slot's segment of an upload ring: a
/// fixed capacity reserved from the head at an
/// alignment, rewound whole only after the slot
/// fence signals. Reservations never wrap and never
/// allocate: one that does not fit answers `None`
/// and the caller takes its staged path, exactly as
/// an arena reservation past its cap refuses today.
/// The allocation count is the recording path's
/// oracle: a frame that reserves through the segment
/// allocates no buffer, however many reservations it
/// makes.
pub(crate) struct UploadRing {
    capacity: u64,
    head: u64,
    allocations: u64,
}

impl UploadRing {
    /// Where a reservation of `len` bytes at `align`
    /// lands after `head` in a segment of `capacity`:
    /// the aligned offset and the new head, or `None`
    /// where the aligned end passes the capacity or
    /// overflows. This is the one placement spelling;
    /// the scene arena reserves through it today, at
    /// its own cap, so its offsets cannot drift from
    /// the ring's.
    pub(crate) fn place(
        head: u64,
        len: u64,
        align: u64,
        capacity: u64,
    ) -> Option<(u64, u64)> {
        let offset = head.checked_next_multiple_of(align.max(1))?;
        let end = offset.checked_add(len)?;
        (end <= capacity).then_some((offset, end))
    }

    // Segment ownership lands with the scene slice,
    // which gives the slot its ring buffer; until
    // then the type is pinned by its oracle tests and
    // its placement is live through the arena.
    #[allow(dead_code)]
    pub(crate) fn new(capacity: u64) -> Self {
        Self {
            capacity,
            head: 0,
            allocations: 0,
        }
    }

    /// Reserve `len` bytes at `align`, answering the
    /// offset, or `None` where the segment cannot
    /// hold it and the head stands unchanged.
    #[allow(dead_code)]
    pub(crate) fn allocate(&mut self, len: u64, align: u64) -> Option<u64> {
        let (offset, end) = Self::place(self.head, len, align, self.capacity)?;
        self.head = end;
        self.allocations += 1;
        Some(offset)
    }

    /// Rewind the segment whole. The caller has
    /// waited the slot fence, so nothing submitted
    /// still reads the bytes being handed out again.
    #[allow(dead_code)]
    pub(crate) fn rewind(&mut self) {
        self.head = 0;
    }

    /// Bytes reserved since the last rewind,
    /// alignment padding included.
    #[allow(dead_code)]
    pub(crate) fn used(&self) -> u64 {
        self.head
    }

    /// Bytes left before a reservation must refuse
    /// or take the staged path.
    #[allow(dead_code)]
    pub(crate) fn remaining(&self) -> u64 {
        self.capacity - self.head
    }

    /// Reservations made since creation, across
    /// rewinds: the count a recording-path test pins
    /// against buffer allocations, which stay at the
    /// one segment however high this climbs.
    #[allow(dead_code)]
    pub(crate) fn allocations(&self) -> u64 {
        self.allocations
    }
}

#[cfg(test)]
#[path = "frame_tests.rs"]
mod tests;
