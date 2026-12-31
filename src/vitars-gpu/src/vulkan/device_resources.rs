//! Device-level resource creation shared by every
//! renderer family: memory choice, host buffers and
//! images with their views. Recorded split of
//! `device` by responsibility, landed with
//! `screen.rs`: these generic helpers lived in the
//! old `draw.rs` beside the present quad, and moving
//! them here frees the draw name for the per-draw
//! recording. Creation and failure cleanup spell
//! exactly what they spelled before.

use ash::vk;

use super::VulkanError;
use super::device::Device;

/// Memory type the resource may use (`type_bits`) carrying every
/// wanted property, or `None` when the device offers none. A
/// host-visible allocation prefers a cached type, then a
/// device-local one: the first coherent type a driver lists is
/// commonly the uncached one, and every arena, staging and
/// readback byte crosses the CPU through this choice. Coherence
/// stays required where the caller asked for it, so no flush or
/// invalidate appears either way. An allocation the CPU never
/// touches prefers the pure device-local type whole: the first
/// device-local type a unified-memory driver lists is commonly
/// the host-visible cached one, and a GPU-only surface, texture
/// or attachment standing there crosses the CPU cache however
/// GPU-only its use stands. A lazily allocated or protected
/// type stands only where the caller named it whole, so a
/// transient fallback to device-local never lands back on the
/// lazy type whose allocation just failed. A type stands
/// only where its heap holds the allocation whole beside
/// the live bytes already standing on that heap
/// (`heap_live`, empty where the caller tracks none): the
/// preferred cached device-local type commonly stands on a
/// narrow heap beside a wide host one, and naming it past
/// that heap - one wide allocation, or many small ones
/// whose sum crosses it - spells an allocation the driver
/// must refuse whole, where the next scored type on a heap
/// that holds it serves the same ask whole.
pub(crate) fn choose_memory_type(
    type_bits: u32,
    wanted: vk::MemoryPropertyFlags,
    size: u64,
    offered: &[vk::MemoryType],
    heaps: &[vk::MemoryHeap],
    heap_live: &[u64],
) -> Option<u32> {
    let score = |flags: vk::MemoryPropertyFlags| {
        let mut scored = if wanted.contains(vk::MemoryPropertyFlags::HOST_VISIBLE) {
            i32::from(flags.contains(vk::MemoryPropertyFlags::HOST_CACHED)) * 2
                + i32::from(flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL))
        } else {
            i32::from(flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)) * 2
                + i32::from(!flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE))
        };
        if flags.contains(vk::MemoryPropertyFlags::LAZILY_ALLOCATED)
            && !wanted.contains(vk::MemoryPropertyFlags::LAZILY_ALLOCATED)
        {
            scored -= 8;
        }
        if flags.contains(vk::MemoryPropertyFlags::PROTECTED)
            && !wanted.contains(vk::MemoryPropertyFlags::PROTECTED)
        {
            scored -= 8;
        }
        scored
    };
    // Earliest type wins a tie, as first-match always did:
    // a later equally scored type may sit on a smaller heap.
    let mut best: Option<(u32, i32)> = None;
    for (index, kind) in offered.iter().enumerate() {
        let heap_holds = heaps.get(kind.heap_index as usize).is_some_and(|heap| {
            heap_live
                .get(kind.heap_index as usize)
                .copied()
                .unwrap_or(0)
                .checked_add(size)
                .is_some_and(|standing| standing <= heap.size)
        });
        if type_bits & (1u32 << index) == 0
            || !kind.property_flags.contains(wanted)
            || !heap_holds
        {
            continue;
        }
        let scored = score(kind.property_flags);
        if best.is_none_or(|(_, held)| scored > held) {
            best = Some((index as u32, scored));
        }
    }
    best.map(|(index, _)| index)
}

/// Allocate memory for one resource and bind it. `wanted` is required;
/// there is no silent fallback to a memory kind the caller did not ask
/// for, because a readback buffer that is not host-visible would read
/// garbage instead of failing.
fn allocate(
    device: &Device,
    requirements: vk::MemoryRequirements,
    wanted: vk::MemoryPropertyFlags,
) -> Result<vk::DeviceMemory, VulkanError> {
    // SAFETY: the physical device came from this device's instance.
    let offered = unsafe {
        device
            .instance
            .instance
            .get_physical_device_memory_properties(device.physical_device())
    };
    let types = &offered.memory_types[..offered.memory_type_count as usize];
    let heaps = &offered.memory_heaps[..offered.memory_heap_count as usize];
    let index = choose_memory_type(
        requirements.memory_type_bits,
        wanted,
        requirements.size,
        types,
        heaps,
        &[],
    )
    .ok_or(VulkanError::NoMemoryType)?;
    let info = vk::MemoryAllocateInfo::default()
        .allocation_size(requirements.size)
        .memory_type_index(index);
    // SAFETY: info outlives the call and the size is the requirement's own.
    Ok(unsafe { device.handle().allocate_memory(&info, None) }?)
}

/// Create a host-visible buffer of `size` bytes: the uniform, vertex,
/// staging and readback buffers are each written or read by the CPU
/// exactly once per draw.
pub(crate) fn host_buffer(
    device: &Device,
    size: u64,
    usage: vk::BufferUsageFlags,
) -> Result<(vk::Buffer, vk::DeviceMemory), VulkanError> {
    let info = vk::BufferCreateInfo::default()
        .size(size)
        .usage(usage)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    // SAFETY: info outlives the call.
    let buffer = unsafe { device.handle().create_buffer(&info, None) }?;
    let bound = (|| {
        // SAFETY: buffer was just created on this device.
        let requirements = unsafe { device.handle().get_buffer_memory_requirements(buffer) };
        let memory = allocate(
            device,
            requirements,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        // SAFETY: memory was allocated for this buffer's requirements.
        unsafe { device.handle().bind_buffer_memory(buffer, memory, 0) }.map_err(|e| {
            // SAFETY: the bind failed, so nothing uses the memory.
            unsafe { device.handle().free_memory(memory, None) };
            VulkanError::from(e)
        })?;
        Ok(memory)
    })();
    match bound {
        Ok(memory) => Ok((buffer, memory)),
        Err(error) => {
            // SAFETY: the buffer was never bound or submitted.
            unsafe { device.handle().destroy_buffer(buffer, None) };
            Err(error)
        }
    }
}

/// Refuse a target extent the device cannot frame, before anything is
/// created for it.
pub(crate) fn check_target_extent(
    device: &Device, width: u32, height: u32,
) -> Result<(), VulkanError> {
    if width == 0 || height == 0 {
        return Err(VulkanError::InvalidExtent);
    }
    // SAFETY: the physical device came from this device's instance.
    let limits = unsafe {
        device
            .instance
            .instance
            .get_physical_device_properties(device.physical_device())
    }
    .limits;
    let max_width = limits
        .max_image_dimension2_d
        .min(limits.max_framebuffer_width)
        .min(limits.max_viewport_dimensions[0]);
    let max_height = limits
        .max_image_dimension2_d
        .min(limits.max_framebuffer_height)
        .min(limits.max_viewport_dimensions[1]);
    if width > max_width || height > max_height {
        return Err(VulkanError::InvalidExtent);
    }
    Ok(())
}

/// Create one optimally tiled 2D image with its memory bound and a view
/// over the whole of it, freeing whatever was made if a later step
/// fails. Device-local memory is preferred; any kind the image accepts
/// is the fallback, as on a unified-memory phone the distinction is
/// nominal.
pub(crate) fn create_image(
    device: &Device,
    width: u32,
    height: u32,
    format: vk::Format,
    usage: vk::ImageUsageFlags,
    aspect: vk::ImageAspectFlags,
) -> Result<(vk::Image, vk::DeviceMemory, vk::ImageView), VulkanError> {
    create_image_levels(device, width, height, 1, format, usage, aspect)
}

/// [`create_image`] with mutable format, so a second view may
/// reinterpret the texels (an sRGB surface presented through
/// a UNORM view, byte for byte).
pub(crate) fn create_image_mutable(
    device: &Device,
    width: u32,
    height: u32,
    format: vk::Format,
    usage: vk::ImageUsageFlags,
    aspect: vk::ImageAspectFlags,
) -> Result<(vk::Image, vk::DeviceMemory, vk::ImageView), VulkanError> {
    create_image_full(
        device,
        width,
        height,
        1,
        1,
        false,
        format,
        usage,
        aspect,
        vk::SampleCountFlags::TYPE_1,
        vk::ImageCreateFlags::MUTABLE_FORMAT,
    )
}

/// [`create_image_layers`] over a mutable-format image: a
/// cube conversion writes layer 0 through its UNORM view
/// and samples the six layers through the gamma view.
#[allow(clippy::too_many_arguments)]
pub(crate) fn create_image_layers_mutable(
    device: &Device,
    width: u32,
    height: u32,
    levels: u32,
    layers: u32,
    cube: bool,
    format: vk::Format,
    usage: vk::ImageUsageFlags,
    aspect: vk::ImageAspectFlags,
) -> Result<(vk::Image, vk::DeviceMemory, vk::ImageView), VulkanError> {
    if layers == 0 || (cube && (layers != 6 || width != height)) {
        return Err(VulkanError::InvalidDraw(
            "layered image needs layers, and a cube six square ones",
        ));
    }
    create_image_full(
        device,
        width,
        height,
        levels,
        layers,
        cube,
        format,
        usage,
        aspect,
        vk::SampleCountFlags::TYPE_1,
        vk::ImageCreateFlags::MUTABLE_FORMAT,
    )
}

/// [`create_image`] at a multisample count: one level, as a
/// multisampled attachment has no mip chain to sample.
pub(crate) fn create_image_samples(
    device: &Device,
    width: u32,
    height: u32,
    format: vk::Format,
    usage: vk::ImageUsageFlags,
    aspect: vk::ImageAspectFlags,
    samples: vk::SampleCountFlags,
) -> Result<(vk::Image, vk::DeviceMemory, vk::ImageView), VulkanError> {
    create_image_full(
        device, width, height, 1, 1, false, format, usage, aspect, samples,
        vk::ImageCreateFlags::empty(),
    )
}

/// [`create_image`] with a mip chain: the view covers every level, as a
/// sampled guest texture's sampler expects.
pub(crate) fn create_image_levels(
    device: &Device,
    width: u32,
    height: u32,
    levels: u32,
    format: vk::Format,
    usage: vk::ImageUsageFlags,
    aspect: vk::ImageAspectFlags,
) -> Result<(vk::Image, vk::DeviceMemory, vk::ImageView), VulkanError> {
    create_image_full(
        device,
        width,
        height,
        levels,
        1,
        false,
        format,
        usage,
        aspect,
        vk::SampleCountFlags::TYPE_1,
        vk::ImageCreateFlags::empty(),
    )
}

/// [`create_image_levels`] over `layers` array layers, viewed
/// as a cube map when `cube` - six square layers, as a cube
/// view requires - and as an ordinary 2D image otherwise.
#[allow(clippy::too_many_arguments)]
pub(crate) fn create_image_layers(
    device: &Device,
    width: u32,
    height: u32,
    levels: u32,
    layers: u32,
    cube: bool,
    format: vk::Format,
    usage: vk::ImageUsageFlags,
    aspect: vk::ImageAspectFlags,
) -> Result<(vk::Image, vk::DeviceMemory, vk::ImageView), VulkanError> {
    if layers == 0 || (cube && (layers != 6 || width != height)) {
        return Err(VulkanError::InvalidDraw(
            "layered image needs layers, and a cube six square ones",
        ));
    }
    create_image_full(
        device,
        width,
        height,
        levels,
        layers,
        cube,
        format,
        usage,
        aspect,
        vk::SampleCountFlags::TYPE_1,
        vk::ImageCreateFlags::empty(),
    )
}

#[allow(clippy::too_many_arguments)]
fn create_image_full(
    device: &Device,
    width: u32,
    height: u32,
    levels: u32,
    layers: u32,
    cube: bool,
    format: vk::Format,
    usage: vk::ImageUsageFlags,
    aspect: vk::ImageAspectFlags,
    samples: vk::SampleCountFlags,
    flags: vk::ImageCreateFlags,
) -> Result<(vk::Image, vk::DeviceMemory, vk::ImageView), VulkanError> {
    let d = device.handle();
    let image_info = vk::ImageCreateInfo::default()
        .flags(
            flags
                | if cube {
            vk::ImageCreateFlags::CUBE_COMPATIBLE
        } else {
            vk::ImageCreateFlags::empty()
                },
        )
        .image_type(vk::ImageType::TYPE_2D)
        .format(format)
        .extent(vk::Extent3D {
            width,
            height,
            depth: 1,
        })
        .mip_levels(levels.max(1))
        .array_layers(layers.max(1))
        .samples(samples)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(usage)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .initial_layout(vk::ImageLayout::UNDEFINED);
    // SAFETY: image_info outlives the call.
    let image = unsafe { d.create_image(&image_info, None) }?;
    let bound = (|| {
        // SAFETY: image was just created on this device.
        let requirements = unsafe { d.get_image_memory_requirements(image) };
        let memory = allocate(device, requirements, vk::MemoryPropertyFlags::DEVICE_LOCAL)
            .or_else(|_| allocate(device, requirements, vk::MemoryPropertyFlags::empty()))?;
        // SAFETY: memory was allocated for this image's requirements.
        unsafe { d.bind_image_memory(image, memory, 0) }.map_err(|e| {
            // SAFETY: the bind failed, so nothing uses the memory.
            unsafe { d.free_memory(memory, None) };
            VulkanError::from(e)
        })?;
        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(if cube {
                vk::ImageViewType::CUBE
            } else {
                vk::ImageViewType::TYPE_2D
            })
            .format(format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: aspect,
                base_mip_level: 0,
                level_count: levels.max(1),
                base_array_layer: 0,
                layer_count: layers.max(1),
            });
        // SAFETY: view_info outlives the call and names the bound image.
        match unsafe { d.create_image_view(&view_info, None) } {
            Ok(view) => Ok((memory, view)),
            Err(error) => {
                // SAFETY: the view failed, so nothing uses the memory.
                unsafe { d.free_memory(memory, None) };
                Err(VulkanError::from(error))
            }
        }
    })();
    match bound {
        Ok((memory, view)) => Ok((image, memory, view)),
        Err(error) => {
            // SAFETY: the image was never submitted.
            unsafe { d.destroy_image(image, None) };
            Err(error)
        }
    }
}

#[cfg(test)]
mod tests {
    use ash::vk;

    use super::choose_memory_type;

    #[test]
    fn memory_type_must_be_usable_and_carry_every_wanted_property() {
        let offered = [
            vk::MemoryType {
                property_flags: vk::MemoryPropertyFlags::DEVICE_LOCAL,
                heap_index: 0,
            },
            vk::MemoryType {
                property_flags: vk::MemoryPropertyFlags::HOST_VISIBLE,
                heap_index: 1,
            },
            vk::MemoryType {
                property_flags: vk::MemoryPropertyFlags::HOST_VISIBLE
                    | vk::MemoryPropertyFlags::HOST_COHERENT,
                heap_index: 1,
            },
        ];
        let heaps = [vk::MemoryHeap { size: u64::MAX, flags: vk::MemoryHeapFlags::empty() }; 2];
        let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        assert_eq!(choose_memory_type(0b111, host, 1, &offered, &heaps, &[]), Some(2));
        // Type 2 not usable for this resource: no fallback to type 1,
        // which lacks coherence.
        assert_eq!(choose_memory_type(0b011, host, 1, &offered, &heaps, &[]), None);
        assert_eq!(
            choose_memory_type(0b111, vk::MemoryPropertyFlags::DEVICE_LOCAL, 1, &offered, &heaps, &[]),
            Some(0)
        );
        // A cached coherent type listed after the uncached one
        // wins for a host allocation; device-local breaks the
        // tie between two cached types.
        let offered = [
            vk::MemoryType {
                property_flags: host,
                heap_index: 1,
            },
            vk::MemoryType {
                property_flags: host | vk::MemoryPropertyFlags::HOST_CACHED,
                heap_index: 1,
            },
            vk::MemoryType {
                property_flags: host
                    | vk::MemoryPropertyFlags::HOST_CACHED
                    | vk::MemoryPropertyFlags::DEVICE_LOCAL,
                heap_index: 0,
            },
        ];
        assert_eq!(choose_memory_type(0b111, host, 1, &offered, &heaps, &[]), Some(2));
        assert_eq!(choose_memory_type(0b011, host, 1, &offered, &heaps, &[]), Some(1));
        // A tie keeps the earliest type, and a device-local
        // ask stands on the pure type over a host-visible
        // one listed beside it.
        let tied = [
            vk::MemoryType {
                property_flags: vk::MemoryPropertyFlags::DEVICE_LOCAL,
                heap_index: 0,
            },
            vk::MemoryType {
                property_flags: vk::MemoryPropertyFlags::DEVICE_LOCAL
                    | vk::MemoryPropertyFlags::HOST_VISIBLE,
                heap_index: 0,
            },
        ];
        assert_eq!(
            choose_memory_type(0b11, vk::MemoryPropertyFlags::DEVICE_LOCAL, 1, &tied, &heaps, &[]),
            Some(0)
        );
    }

    #[test]
    fn a_device_local_ask_stands_device_local_alone() {
        let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        // The unified-memory spelling a driver commonly
        // lists first: device-local through the CPU cache,
        // the pure device-local type after it, a lazily
        // allocated type and a protected type beside them.
        let offered = [
            vk::MemoryType {
                property_flags: vk::MemoryPropertyFlags::DEVICE_LOCAL
                    | host
                    | vk::MemoryPropertyFlags::HOST_CACHED,
                heap_index: 0,
            },
            vk::MemoryType {
                property_flags: vk::MemoryPropertyFlags::DEVICE_LOCAL,
                heap_index: 0,
            },
            vk::MemoryType {
                property_flags: vk::MemoryPropertyFlags::DEVICE_LOCAL
                    | vk::MemoryPropertyFlags::LAZILY_ALLOCATED,
                heap_index: 0,
            },
            vk::MemoryType {
                property_flags: vk::MemoryPropertyFlags::DEVICE_LOCAL
                    | vk::MemoryPropertyFlags::PROTECTED,
                heap_index: 0,
            },
        ];
        let heaps = [vk::MemoryHeap { size: u64::MAX, flags: vk::MemoryHeapFlags::empty() }];
        // A GPU-only ask takes the pure type whole, never
        // the cached host type listed before it and never
        // a lazy or protected type it did not name.
        assert_eq!(
            choose_memory_type(0b1111, vk::MemoryPropertyFlags::DEVICE_LOCAL, 1, &offered, &heaps, &[]),
            Some(1)
        );
        // Where the pure type stands unusable for the
        // resource, the host-visible device-local type
        // stands instead of the lazy or protected one.
        assert_eq!(
            choose_memory_type(0b1101, vk::MemoryPropertyFlags::DEVICE_LOCAL, 1, &offered, &heaps, &[]),
            Some(0)
        );
        // A transient ask names lazily allocated whole and
        // takes that type, device-local beside it.
        assert_eq!(
            choose_memory_type(
                0b1111,
                vk::MemoryPropertyFlags::LAZILY_ALLOCATED,
                1,
                &offered,
                &heaps,
                &[],
            ),
            Some(2)
        );
        // The host ask keeps its cached device-local type
        // and never a protected one.
        assert_eq!(choose_memory_type(0b1111, host, 1, &offered, &heaps, &[]), Some(0));
    }

    #[test]
    fn a_memory_type_stands_only_where_its_heap_holds_the_allocation() {
        // The discrete spelling: a narrow device-local
        // heap a host-visible cached type also stands on,
        // beside a wide host heap. The preferred type
        // wins only where its heap holds the allocation
        // whole; past it the next scored type on a heap
        // that holds it stands instead of an allocation
        // size past the heap whole.
        let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let offered = [
            vk::MemoryType {
                property_flags: host
                    | vk::MemoryPropertyFlags::HOST_CACHED
                    | vk::MemoryPropertyFlags::DEVICE_LOCAL,
                heap_index: 0,
            },
            vk::MemoryType {
                property_flags: host | vk::MemoryPropertyFlags::HOST_CACHED,
                heap_index: 1,
            },
            vk::MemoryType {
                property_flags: vk::MemoryPropertyFlags::DEVICE_LOCAL,
                heap_index: 0,
            },
            vk::MemoryType {
                property_flags: vk::MemoryPropertyFlags::DEVICE_LOCAL | host,
                heap_index: 1,
            },
        ];
        let mib = 1024 * 1024;
        let heaps = [
            vk::MemoryHeap {
                size: 256 * mib,
                flags: vk::MemoryHeapFlags::DEVICE_LOCAL,
            },
            vk::MemoryHeap {
                size: 8 * 1024 * mib,
                flags: vk::MemoryHeapFlags::empty(),
            },
        ];
        // At the narrow heap whole the preferred host
        // type and the pure device-local type stand.
        assert_eq!(
            choose_memory_type(0b1111, host, 256 * mib, &offered, &heaps, &[]),
            Some(0)
        );
        assert_eq!(
            choose_memory_type(
                0b1111,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
                256 * mib,
                &offered,
                &heaps,
                &[],
            ),
            Some(2)
        );
        // Past it both asks fall to the wide heap whole
        // rather than naming a type whose heap cannot
        // hold the allocation.
        assert_eq!(
            choose_memory_type(0b1111, host, 512 * mib, &offered, &heaps, &[]),
            Some(1)
        );
        assert_eq!(
            choose_memory_type(
                0b1111,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
                512 * mib,
                &offered,
                &heaps,
                &[],
            ),
            Some(3)
        );
        // Past every heap no type stands whole.
        assert_eq!(
            choose_memory_type(0b1111, host, 16 * 1024 * mib, &offered, &heaps, &[]),
            None
        );
        // Cumulative whole: live bytes standing on the
        // narrow heap leave room for one allocation
        // exactly at its remainder, and one byte past
        // that remainder both asks fall to the wide heap
        // instead of naming a type whose heap the sum
        // already crosses whole.
        let live = [255 * mib, 0];
        assert_eq!(
            choose_memory_type(0b1111, host, mib, &offered, &heaps, &live),
            Some(0)
        );
        assert_eq!(
            choose_memory_type(0b1111, host, mib + 1, &offered, &heaps, &live),
            Some(1)
        );
        assert_eq!(
            choose_memory_type(
                0b1111,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
                mib + 1,
                &offered,
                &heaps,
                &live,
            ),
            Some(3)
        );
        // Past every heap cumulatively no type stands
        // whole, however small the allocation alone.
        let live = [256 * mib, 8 * 1024 * mib];
        assert_eq!(
            choose_memory_type(0b1111, host, 1, &offered, &heaps, &live),
            None
        );
    }
}
