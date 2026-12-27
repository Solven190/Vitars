//! Frame slots in flight, written from zero for the refounded
//! renderer (`docs/vulkan-restructure.md`, restart 2026-12-27).
//!
//! One slot owns everything that rotates per frame: its command
//! pool, descriptor pool and upload-ring segment in the finished
//! renderer. This file owns the bookkeeping those objects obey,
//! with no Vulkan handles, so the discipline is testable without
//! a device:
//!
//! - a slot is acquired free, recorded, submitted, and only
//!   becomes free again when its fence generation completes;
//! - rewinding a slot's pools before that completion is refused,
//!   never a wait on the whole device;
//! - when every slot is in flight, acquiring refuses. The caller
//!   applies backpressure to the guest instead of stalling here;
//! - allocations on the recording path are counted per slot, so
//!   a test can pin the target of zero per-draw allocation.
//!
//! The reference shape (Vita3K's renderer organisation, learned
//! from, never copied) fixes the number of frames in flight as a
//! small constant. Vitars starts at two and lets phone
//! measurement move it.

/// Frames in flight until phone measurement says otherwise.
pub const FRAMES_IN_FLIGHT: usize = 2;

/// Which slot a caller holds. Opaque outside this module: the
/// only way to name a slot is to acquire it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SlotId(usize);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SlotState {
    Free,
    Recording,
    Submitted { generation: u64 },
}

#[derive(Clone, Copy, Debug)]
struct Slot {
    state: SlotState,
    allocations: u64,
    rewinds: u64,
}

/// The rotating frame slots and the generation counter their
/// fences report against. Generations only grow, so a stale
/// completion can never free a slot a newer frame owns.
#[derive(Debug)]
pub struct FrameRing {
    slots: Vec<Slot>,
    next_generation: u64,
    refused_acquires: u64,
}

impl FrameRing {
    pub fn new(frames_in_flight: usize) -> Self {
        let count = frames_in_flight.max(1);
        Self {
            slots: vec![
                Slot {
                    state: SlotState::Free,
                    allocations: 0,
                    rewinds: 0,
                };
                count
            ],
            next_generation: 1,
            refused_acquires: 0,
        }
    }

    /// Take a free slot for recording, or refuse when every slot
    /// is still in flight. Refusal is counted: it is the
    /// backpressure signal the frame ledger reads.
    pub fn acquire(&mut self) -> Option<SlotId> {
        let index = self
            .slots
            .iter()
            .position(|slot| slot.state == SlotState::Free);
        match index {
            Some(index) => {
                self.slots[index].state = SlotState::Recording;
                self.slots[index].allocations = 0;
                Some(SlotId(index))
            }
            None => {
                self.refused_acquires += 1;
                None
            }
        }
    }

    /// Count one allocation made while recording into `slot`.
    /// The finished renderer targets zero per draw; the count
    /// exists so a regression is a number, not a feeling.
    pub fn note_allocation(&mut self, slot: SlotId) {
        if let Some(slot) = self.slots.get_mut(slot.0) {
            slot.allocations += 1;
        }
    }

    pub fn allocations(&self, slot: SlotId) -> u64 {
        self.slots.get(slot.0).map_or(0, |slot| slot.allocations)
    }

    /// Mark `slot` submitted and return the generation its fence
    /// will complete. Submitting a slot that is not recording is
    /// a caller bug and answers `None` without changing state.
    pub fn submit(&mut self, slot: SlotId) -> Option<u64> {
        let entry = self.slots.get_mut(slot.0)?;
        if entry.state != SlotState::Recording {
            return None;
        }
        let generation = self.next_generation;
        self.next_generation += 1;
        entry.state = SlotState::Submitted { generation };
        Some(generation)
    }

    /// A fence completed: free the slot that generation owned
    /// and rewind its pools. A generation no slot owns (stale,
    /// duplicated, or from before a reset) frees nothing.
    pub fn complete(&mut self, generation: u64) -> bool {
        let Some(slot) = self
            .slots
            .iter_mut()
            .find(|slot| slot.state == SlotState::Submitted { generation })
        else {
            return false;
        };
        slot.state = SlotState::Free;
        slot.rewinds += 1;
        true
    }

    /// Whether `slot` may be rewound now: only a free slot,
    /// which is to say only after its fence completed.
    pub fn may_rewind(&self, slot: SlotId) -> bool {
        self.slots
            .get(slot.0)
            .is_some_and(|slot| slot.state == SlotState::Free)
    }

    pub fn rewinds(&self, slot: SlotId) -> u64 {
        self.slots.get(slot.0).map_or(0, |slot| slot.rewinds)
    }

    pub fn in_flight(&self) -> usize {
        self.slots
            .iter()
            .filter(|slot| matches!(slot.state, SlotState::Submitted { .. }))
            .count()
    }

    pub fn refused_acquires(&self) -> u64 {
        self.refused_acquires
    }
}

impl Default for FrameRing {
    fn default() -> Self {
        Self::new(FRAMES_IN_FLIGHT)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_slot_frees_only_when_its_own_generation_completes() {
        let mut ring = FrameRing::new(2);
        let first = ring.acquire().expect("first slot");
        let second = ring.acquire().expect("second slot");
        assert!(ring.acquire().is_none(), "both slots held");
        assert_eq!(ring.refused_acquires(), 1);

        let gen_first = ring.submit(first).expect("submit first");
        let gen_second = ring.submit(second).expect("submit second");
        assert_ne!(gen_first, gen_second);
        assert_eq!(ring.in_flight(), 2);
        assert!(!ring.may_rewind(first));

        assert!(!ring.complete(gen_first + 100), "stale generation");
        assert_eq!(ring.in_flight(), 2);

        assert!(ring.complete(gen_second));
        assert!(ring.may_rewind(second));
        assert_eq!(ring.rewinds(second), 1);
        assert!(!ring.may_rewind(first), "first still in flight");

        let reused = ring.acquire().expect("completed slot reuses");
        assert_eq!(reused, second);
    }

    #[test]
    fn submitting_a_slot_that_is_not_recording_changes_nothing() {
        let mut ring = FrameRing::new(1);
        let slot = ring.acquire().expect("slot");
        let generation = ring.submit(slot).expect("submit");
        assert!(ring.submit(slot).is_none(), "double submit refused");
        assert_eq!(ring.in_flight(), 1);
        assert!(ring.complete(generation));
        assert!(ring.submit(slot).is_none(), "free slot cannot submit");
    }

    #[test]
    fn allocations_are_counted_per_recording_and_reset_on_acquire() {
        let mut ring = FrameRing::new(1);
        let slot = ring.acquire().expect("slot");
        ring.note_allocation(slot);
        ring.note_allocation(slot);
        assert_eq!(ring.allocations(slot), 2);
        let generation = ring.submit(slot).expect("submit");
        assert!(ring.complete(generation));
        let slot = ring.acquire().expect("reacquire");
        assert_eq!(ring.allocations(slot), 0);
    }

    #[test]
    fn zero_frames_in_flight_still_means_one_slot() {
        let mut ring = FrameRing::new(0);
        assert!(ring.acquire().is_some());
        assert!(ring.acquire().is_none());
    }
}
