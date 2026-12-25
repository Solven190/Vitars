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
