//! One resident geometry blob: a repacked vertex or
//! clamped index blob uploaded once into its own
//! host-visible buffer and bound from there ever after,
//! kept apart from the cache that decides which blobs
//! go resident and when their buffers retire.
//! Recorded split of `scene.rs` (the restructure's
//! ownership and chain slice, `docs/vulkan-restructure.md`,
//! gate 3).

use super::Device;
use super::device_resources::host_buffer;
use ash::vk;

/// One geometry blob uploaded once and bound from its own
/// buffer ever after.
#[derive(Clone, Copy)]
pub(crate) struct GpuBlob {
    pub(crate) buffer: vk::Buffer,
    pub(crate) memory: vk::DeviceMemory,
    pub(crate) len: usize,
}

impl GpuBlob {
    pub(crate) fn destroy(&self, device: &ash::Device) {
        // SAFETY: the owner drained or idled every submission
        // that could name this buffer first, and both handles
        // were created together by `upload_blob`.
        unsafe {
            device.destroy_buffer(self.buffer, None);
            device.free_memory(self.memory, None);
        }
    }
}

/// Upload `bytes` plus `tail_zero` zeroed bytes into a fresh
/// host-visible buffer of `usage`, or `None` where creation
/// or mapping failed and the arena path must serve instead.
/// The tail is the zero vertex a clamped index fetches, laid
/// out after the packed vertices exactly as the arena laid
/// it, so a resident draw needs no arena append.
pub(crate) fn upload_blob(
    device: &Device,
    bytes: &[u8],
    tail_zero: usize,
    usage: vk::BufferUsageFlags,
) -> Option<GpuBlob> {
    let size = bytes.len().checked_add(tail_zero)?;
    if size == 0 {
        return None;
    }
    let (buffer, memory) = host_buffer(device, size as u64, usage).ok()?;
    // SAFETY: the memory is host-visible and coherent, sized
    // `size`, and nothing else maps or submits it yet.
    let mapped = unsafe {
        device
            .handle()
            .map_memory(memory, 0, size as u64, vk::MemoryMapFlags::empty())
    };
    let mapped = match mapped {
        Ok(mapped) => mapped as *mut u8,
        Err(_) => {
            // SAFETY: the buffer was never submitted.
            unsafe {
                device.handle().destroy_buffer(buffer, None);
                device.handle().free_memory(memory, None);
            }
            return None;
        }
    };
    // SAFETY: the mapping covers `size` bytes, `bytes` fits
    // its head and the tail zeroing stays inside it.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), mapped, bytes.len());
        std::ptr::write_bytes(mapped.add(bytes.len()), 0, tail_zero);
        device.handle().unmap_memory(memory);
    }
    Some(GpuBlob {
        buffer,
        memory,
        len: size,
    })
}
