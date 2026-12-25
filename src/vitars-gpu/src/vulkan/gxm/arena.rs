//! The scene arena: vertex, index and uniform bytes in
//! one host allocation, its family accounting for the
//! chain line, and the reservations planning places
//! through - zeroed where the writer leaves gaps,
//! filled in place where it overwrites every byte.

use super::*;

/// Which family one arena placement belongs to, for the
/// chain line's arena split.
#[derive(Clone, Copy)]
pub(super) enum ArenaFamily {
    Geometry,
    Sa,
    Window,
    Depth,
}

/// Arena bytes by family, alignment padding apart: the
/// five sum to the arena's length exact, so the chain
/// line names what the arena upload carries.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub(super) struct ArenaBytes {
    pub(super) geometry: u64,
    pub(super) sa: u64,
    pub(super) window: u64,
    pub(super) depth: u64,
    pub(super) pad: u64,
}

impl ArenaBytes {
    pub(super) fn total(self) -> u64 {
        self.geometry + self.sa + self.window + self.depth + self.pad
    }

    fn add(&mut self, family: ArenaFamily, bytes: u64) {
        match family {
            ArenaFamily::Geometry => self.geometry += bytes,
            ArenaFamily::Sa => self.sa += bytes,
            ArenaFamily::Window => self.window += bytes,
            ArenaFamily::Depth => self.depth += bytes,
        }
    }
}

impl std::ops::AddAssign for ArenaBytes {
    fn add_assign(&mut self, other: Self) {
        self.geometry += other.geometry;
        self.sa += other.sa;
        self.window += other.window;
        self.depth += other.depth;
        self.pad += other.pad;
    }
}

/// Reserve `len` zeroed bytes in an arena at `align`,
/// returning the offset: uniform blocks written in place
/// instead of through a temporary vector a draw. The
/// zeroing is load-bearing where the writer leaves gaps
/// or a tail unwritten - a window block's header lanes, an
/// SA bank shorter than its block, the zero vertex after
/// repacked geometry - so those reservations keep it.
pub(super) fn arena_reserve(arena: &mut Vec<u8>, len: usize, align: usize) -> PlanResult<u64> {
    let offset = arena.len().next_multiple_of(align.max(1));
    let end = offset
        .checked_add(len)
        .ok_or_else(|| refuse_err(IneligibleReason::ResourceLimit))?;
    if end > 512 * 1024 * 1024 {
        return refuse(IneligibleReason::ResourceLimit);
    }
    arena.resize(end, 0);
    Ok(offset as u64)
}

/// Reserve `len` bytes in an arena at `align`, filled by
/// `fill` in place, returning the offset: a writer that
/// overwrites every reserved byte - the RG32F half
/// conversion over a whole face - pays no zero-fill pass
/// over bytes it is about to replace. The alignment
/// padding before the reservation is still zeroed, and
/// the length extends only once `fill` returns, so a
/// panicking fill leaves the arena at the padding.
///
/// # Safety
///
/// `fill` must write every byte of the slice it is given
/// and read none of it: the slice is spare capacity whose
/// bytes are uninitialised until `fill` writes them, and
/// the arena's length then covers them whole.
pub(super) unsafe fn arena_reserve_filled(
    arena: &mut Vec<u8>,
    len: usize,
    align: usize,
    fill: impl FnOnce(&mut [u8]),
) -> PlanResult<u64> {
    let offset = arena.len().next_multiple_of(align.max(1));
    let end = offset
        .checked_add(len)
        .ok_or_else(|| refuse_err(IneligibleReason::ResourceLimit))?;
    if end > 512 * 1024 * 1024 {
        return refuse(IneligibleReason::ResourceLimit);
    }
    arena.resize(offset, 0);
    arena.reserve(len);
    let spare = &mut arena.spare_capacity_mut()[..len];
    // SAFETY: `fill` writes every byte and reads none, by
    // the contract above; `MaybeUninit<u8>` and `u8` share
    // a layout, so the spare capacity is the slice it
    // fills. The length extends after, over written bytes.
    fill(unsafe { &mut *(spare as *mut [std::mem::MaybeUninit<u8>] as *mut [u8]) });
    // SAFETY: `fill` returned, so the `len` spare bytes
    // past `offset` are initialised, and the reservation
    // above sized the capacity for `end` whole.
    unsafe { arena.set_len(end) };
    Ok(offset as u64)
}

impl PlannedScene {
    /// Reserve `len` zeroed arena bytes for `family` at
    /// `align`, counting the bytes and the alignment
    /// padding before them.
    pub(super) fn arena_reserve(
        &mut self,
        family: ArenaFamily,
        len: usize,
        align: usize,
    ) -> PlanResult<u64> {
        let before = self.arena.len() as u64;
        let offset = arena_reserve(&mut self.arena, len, align)?;
        self.arena_bytes.pad += offset - before;
        self.arena_bytes.add(family, len as u64);
        Ok(offset)
    }

    /// Reserve `len` arena bytes for `family` at
    /// `align`, filled by `fill` in place, counting the
    /// bytes and the alignment padding before them as
    /// [`Self::arena_reserve`] counts its zeroed
    /// reservation: a writer that overwrites every
    /// reserved byte - packed geometry, clamped indices,
    /// a depth block - pays no zero-fill pass over bytes
    /// it is about to replace. The logged chain's arena
    /// geometry alone runs to megabytes a chain, every
    /// byte of it copied or repacked over the zeros.
    ///
    /// # Safety
    ///
    /// `fill` must write every byte of the slice it is
    /// given and read none of it, as
    /// [`arena_reserve_filled`] requires.
    pub(super) unsafe fn arena_reserve_filled(
        &mut self,
        family: ArenaFamily,
        len: usize,
        align: usize,
        fill: impl FnOnce(&mut [u8]),
    ) -> PlanResult<u64> {
        let before = self.arena.len() as u64;
        // SAFETY: the caller's contract, forwarded.
        let offset = unsafe { arena_reserve_filled(&mut self.arena, len, align, fill)? };
        self.arena_bytes.pad += offset - before;
        self.arena_bytes.add(family, len as u64);
        Ok(offset)
    }

    /// Append `len` zeroed arena bytes for `family` with
    /// no alignment gap: the zero vertex after packed
    /// vertices, which must follow them exact.
    pub(super) fn arena_append_zero(&mut self, family: ArenaFamily, len: usize) {
        let tail = self.arena.len() + len;
        self.arena.resize(tail, 0);
        self.arena_bytes.add(family, len as u64);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_zeroed_reservation_pads_to_alignment() {
        let mut arena = vec![9u8; 3];
        let offset = arena_reserve(&mut arena, 4, 8).expect("reserves");
        assert_eq!(offset, 8);
        assert_eq!(&arena[..3], [9, 9, 9], "earlier bytes stand");
        assert!(arena[3..].iter().all(|byte| *byte == 0), "padding and reservation zeroed");
        let offset = arena_reserve(&mut arena, 1, 1).expect("reserves");
        assert_eq!(offset, 12);
        assert_eq!(arena.len(), 13);
    }

    #[test]
    fn a_filled_reservation_pads_zero_and_lands_the_fill() {
        let mut arena = vec![9u8; 3];
        // SAFETY: the fill writes every byte it is given.
        let offset = unsafe {
            arena_reserve_filled(&mut arena, 4, 8, |bytes| bytes.fill(7))
        }
        .expect("reserves");
        assert_eq!(offset, 8);
        assert!(arena[3..8].iter().all(|byte| *byte == 0), "padding zeroed");
        assert_eq!(&arena[8..], [7, 7, 7, 7]);
    }

    #[test]
    fn a_reservation_past_the_budget_refuses_unplaced() {
        let mut arena = vec![9u8; 3];
        assert!(arena_reserve(&mut arena, 512 * 1024 * 1024, 1).is_err());
        assert_eq!(arena, [9, 9, 9], "a refusal places nothing");
        // SAFETY: the fill never runs past the refusal.
        let filled = unsafe {
            arena_reserve_filled(&mut arena, usize::MAX, 1, |_| panic!("not filled"))
        };
        assert!(filled.is_err());
        assert_eq!(arena, [9, 9, 9]);
    }

    #[test]
    fn family_bytes_sum_with_the_padding() {
        let mut bytes = ArenaBytes::default();
        bytes.add(ArenaFamily::Geometry, 10);
        bytes.add(ArenaFamily::Sa, 4);
        bytes.add(ArenaFamily::Window, 2);
        bytes.add(ArenaFamily::Depth, 1);
        bytes.pad += 3;
        assert_eq!(bytes.total(), 20);
        let mut summed = ArenaBytes::default();
        summed += bytes;
        summed += bytes;
        assert_eq!(summed.total(), 40);
        assert_eq!(summed.geometry, 20);
    }
}
