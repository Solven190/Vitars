//! Memory-type choice for every allocation the renderer
//! makes, moved whole from the old direct-Vulkan tree at
//! its deletion: the scoring the recorder's allocations
//! already stood on, with its tests.

use ash::vk;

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
