//! The reconstruction budget: how far past a target a
//! descriptor may start and still take the zero grace,
//! the largest image reconstruction will build, and the
//! fallible zeroed allocation both are built through.

/// How far past a target's base a sampled texture may start
/// and still take the zero grace, matching the wgpu chain's
/// alias slack: one row of the widest panel, far short of
/// the next surface a title allocates. Past it, tight-row
/// coverage alone answers.
pub(super) const TARGET_SAMPLE_SLACK: u32 = 4096;

/// The largest descriptor image reconstruction will build,
/// the planning arena's own budget: past it the scene
/// refuses whole rather than allocating first.
pub(super) const TARGET_SAMPLE_MAX_BYTES: u64 = 512 * 1024 * 1024;

/// A zeroed buffer of `bytes`, or `None` when the
/// allocation cannot be made: a descriptor at the byte
/// budget refuses whole rather than aborting the process.
pub(super) fn zeroed(bytes: usize) -> Option<Vec<u8>> {
    let mut buffer = Vec::new();
    buffer.try_reserve_exact(bytes).ok()?;
    buffer.resize(bytes, 0);
    Some(buffer)
}

/// A buffer of `bytes` filled by `fill` in place, or
/// `None` when the allocation cannot be made: a writer
/// that overwrites every byte - the guest encode over
/// a whole surface - pays no zero-fill pass over bytes
/// it is about to replace, as the arena's filled
/// reservation spells it. The length extends only once
/// `fill` returns, so a panicking fill drops the
/// reservation whole.
///
/// # Safety
///
/// `fill` must write every byte of the slice it is
/// given and read none of it: the slice is spare
/// capacity whose bytes are uninitialised until `fill`
/// writes them, and the buffer's length then covers
/// them whole.
pub(super) unsafe fn filled(bytes: usize, fill: impl FnOnce(&mut [u8])) -> Option<Vec<u8>> {
    let mut buffer = Vec::new();
    buffer.try_reserve_exact(bytes).ok()?;
    let spare = &mut buffer.spare_capacity_mut()[..bytes];
    // SAFETY: `fill` writes every byte and reads none,
    // by the contract above; `MaybeUninit<u8>` and `u8`
    // share a layout, so the spare capacity is the
    // slice it fills. The length extends after, over
    // written bytes.
    fill(unsafe { &mut *(spare as *mut [std::mem::MaybeUninit<u8>] as *mut [u8]) });
    // SAFETY: `fill` returned, so the `bytes` spare
    // bytes are initialised, and the reservation above
    // sized the capacity for them whole.
    unsafe { buffer.set_len(bytes) };
    Some(buffer)
}

/// The first `bytes` of a reused scratch filled by
/// `fill` in place, or `None` when growing it cannot
/// be allocated: the overlay span scratch a resize
/// zero-filled on its first span and again whenever a
/// narrow span had truncated it before a wide one,
/// under bytes the span encode replaces whole. The
/// scratch keeps its widest length, so a narrow span
/// leaves the tail for the next wide one and no span
/// pays a zero pass or a fresh allocation. The length
/// extends only once `fill` returns, so a panicking
/// fill leaves the old length standing.
///
/// # Safety
///
/// `fill` must write every byte of the slice it is
/// given and read none of it: past the old length the
/// slice is spare capacity whose bytes are
/// uninitialised until `fill` writes them, and the
/// scratch's length then covers them whole.
pub(super) unsafe fn fill_scratch(
    scratch: &mut Vec<u8>,
    bytes: usize,
    fill: impl FnOnce(&mut [u8]),
) -> Option<()> {
    if bytes > scratch.len() {
        scratch.try_reserve_exact(bytes - scratch.len()).ok()?;
        // SAFETY: `fill` writes every byte and reads
        // none, by the contract above; the reservation
        // sized the capacity for `bytes` whole, and
        // `MaybeUninit<u8>` and `u8` share a layout, so
        // the allocation is the slice it fills. The
        // length extends after, over written bytes.
        fill(unsafe { std::slice::from_raw_parts_mut(scratch.as_mut_ptr(), bytes) });
        unsafe { scratch.set_len(bytes) };
    } else {
        fill(&mut scratch[..bytes]);
    }
    Some(())
}
