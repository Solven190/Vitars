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
//! - when every slot is held, acquiring refuses. The caller
//!   applies backpressure to the guest instead of stalling here;
//! - a recording that is refused or fails before submission is
//!   abandoned back to free, so a refused scene cannot leak a
//!   slot forever;
//! - allocations on the recording path are counted per slot, so
//!   a test can pin the target of zero per-draw allocation.
//!
//! Handles carry the acquire generation. A stale handle from a
//! previous owner of the same slot can neither submit, abandon
//! nor charge allocations to the new owner: every operation
//! checks the generation before it touches state.
//!
//! Vocabulary, used consistently: a slot is *held* while
//! recording or submitted; *in flight* means submitted and
//! awaiting its fence, nothing else. [`FrameRing::held`] and
//! [`FrameRing::in_flight`] are different numbers on purpose.
//!
//! The reference shape (Vita3K's renderer organisation, learned
//! from, never copied) fixes the number of frames in flight as a
//! small constant. Vitars starts at two and lets phone
//! measurement move it.

/// Frames in flight until phone measurement says otherwise.
pub const FRAMES_IN_FLIGHT: usize = 2;

/// Which slot a caller holds, and which acquire of it. Opaque
/// outside this module: the only way to name a slot is to
/// acquire it, and the generation makes a previous owner's
/// handle powerless over the slot's next owner.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SlotId {
    index: usize,
    generation: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SlotState {
    Free,
    Recording,
    Submitted { fence_generation: u64 },
}

#[derive(Clone, Copy, Debug)]
struct Slot {
    state: SlotState,
    /// Generation of the current or last acquire. A handle
    /// naming any other generation is stale.
    owner_generation: u64,
    allocations: u64,
    rewinds: u64,
}

/// The rotating frame slots, the acquire generation counter
/// their handles report against, and the fence generation
/// counter submissions report against. Both only grow, so a
/// stale handle or a stale fence completion can never act on
/// a slot a newer frame owns.
#[derive(Debug)]
pub struct FrameRing {
    slots: Vec<Slot>,
    next_owner_generation: u64,
    next_fence_generation: u64,
    refused_acquires: u64,
    abandoned: u64,
}

impl FrameRing {
    pub fn new(frames_in_flight: usize) -> Self {
        let count = frames_in_flight.max(1);
        Self {
            slots: vec![
                Slot {
                    state: SlotState::Free,
                    owner_generation: 0,
                    allocations: 0,
                    rewinds: 0,
                };
                count
            ],
            next_owner_generation: 1,
            next_fence_generation: 1,
            refused_acquires: 0,
            abandoned: 0,
        }
    }

    /// The slot a handle names, only while that handle is the
    /// slot's current owner. Every operation goes through here.
    fn owned(&mut self, id: SlotId) -> Option<&mut Slot> {
        self.slots
            .get_mut(id.index)
            .filter(|slot| slot.owner_generation == id.generation && id.generation != 0)
    }

    fn owned_ref(&self, id: SlotId) -> Option<&Slot> {
        self.slots
            .get(id.index)
            .filter(|slot| slot.owner_generation == id.generation && id.generation != 0)
    }

    /// Take a free slot for recording, or refuse when every slot
    /// is held. Refusal is counted: it is the backpressure
    /// signal the frame ledger reads.
    pub fn acquire(&mut self) -> Option<SlotId> {
        let index = self
            .slots
            .iter()
            .position(|slot| slot.state == SlotState::Free);
        match index {
            Some(index) => {
                let generation = self.next_owner_generation;
                self.next_owner_generation += 1;
                let slot = &mut self.slots[index];
                slot.state = SlotState::Recording;
                slot.owner_generation = generation;
                slot.allocations = 0;
                Some(SlotId { index, generation })
            }
            None => {
                self.refused_acquires += 1;
                None
            }
        }
    }

    /// Count one allocation made while recording into `slot`.
    /// Only the current owner, only while recording: a stale
    /// handle or a submitted slot charges nothing and answers
    /// `false`. The finished renderer targets zero per draw;
    /// the count exists so a regression is a number, not a
    /// feeling.
    pub fn note_allocation(&mut self, id: SlotId) -> bool {
        match self.owned(id) {
            Some(slot) if slot.state == SlotState::Recording => {
                slot.allocations += 1;
                true
            }
            _ => false,
        }
    }

    pub fn allocations(&self, id: SlotId) -> u64 {
        self.owned_ref(id).map_or(0, |slot| slot.allocations)
    }

    /// Whether `slot` is recording under this handle: the
    /// only state draw recording may write into. A stale
    /// handle, a submitted slot and a free slot all answer
    /// false.
    pub fn is_recording(&self, id: SlotId) -> bool {
        self.owned_ref(id)
            .is_some_and(|slot| slot.state == SlotState::Recording)
    }

    /// Mark `slot` submitted and return the fence generation
    /// its completion will report. Submitting a slot that is
    /// not recording under this handle (stale, free, already
    /// submitted) is a caller bug and answers `None` without
    /// changing state.
    pub fn submit(&mut self, id: SlotId) -> Option<u64> {
        if self.owned(id)?.state != SlotState::Recording {
            return None;
        }
        let fence_generation = self.next_fence_generation;
        self.next_fence_generation += 1;
        self.owned(id)?.state = SlotState::Submitted { fence_generation };
        Some(fence_generation)
    }

    /// Give a recording slot back without submitting: the scene
    /// was refused whole, recording failed, or the caller
    /// changed its mind before any GPU work exists. The slot
    /// frees and its pools may rewind at once, because nothing
    /// was submitted for a fence to guard. Only the current
    /// owner while recording may abandon; a submitted slot
    /// frees through its fence alone.
    pub fn abandon(&mut self, id: SlotId) -> bool {
        match self.owned(id) {
            Some(slot) if slot.state == SlotState::Recording => {
                slot.state = SlotState::Free;
                slot.rewinds += 1;
            }
            _ => return false,
        }
        self.abandoned += 1;
        true
    }

    /// A fence completed: free the slot that fence generation
    /// owned and rewind its pools. A generation no slot owns
    /// (stale, duplicated, or from before a reset) frees
    /// nothing.
    pub fn complete(&mut self, fence_generation: u64) -> bool {
        let Some(slot) = self
            .slots
            .iter_mut()
            .find(|slot| slot.state == SlotState::Submitted { fence_generation })
        else {
            return false;
        };
        slot.state = SlotState::Free;
        slot.rewinds += 1;
        true
    }

    /// Whether `slot` may be rewound now: only a free slot
    /// under its last owner's handle, which is to say only
    /// after its fence completed or it was abandoned.
    pub fn may_rewind(&self, id: SlotId) -> bool {
        self.owned_ref(id)
            .is_some_and(|slot| slot.state == SlotState::Free)
    }

    pub fn rewinds(&self, id: SlotId) -> u64 {
        self.owned_ref(id).map_or(0, |slot| slot.rewinds)
    }

    /// Slots submitted and awaiting their fence. Recording
    /// slots are held, not in flight.
    pub fn in_flight(&self) -> usize {
        self.slots
            .iter()
            .filter(|slot| matches!(slot.state, SlotState::Submitted { .. }))
            .count()
    }

    /// Slots held by a caller: recording or submitted. When
    /// this reaches the slot count, acquiring refuses.
    pub fn held(&self) -> usize {
        self.slots
            .iter()
            .filter(|slot| slot.state != SlotState::Free)
            .count()
    }

    pub fn slot_count(&self) -> usize {
        self.slots.len()
    }

    pub fn refused_acquires(&self) -> u64 {
        self.refused_acquires
    }

    pub fn abandoned(&self) -> u64 {
        self.abandoned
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
    fn a_slot_frees_only_when_its_own_fence_completes() {
        let mut ring = FrameRing::new(2);
        let first = ring.acquire().expect("first slot");
        let second = ring.acquire().expect("second slot");
        assert!(ring.acquire().is_none(), "both slots held");
        assert_eq!(ring.refused_acquires(), 1);
        assert_eq!(ring.held(), 2);
        assert_eq!(ring.in_flight(), 0, "recording is not in flight");

        let fence_first = ring.submit(first).expect("submit first");
        let fence_second = ring.submit(second).expect("submit second");
        assert_ne!(fence_first, fence_second);
        assert_eq!(ring.in_flight(), 2);
        assert!(!ring.may_rewind(first));

        assert!(!ring.complete(fence_first + 100), "stale fence");
        assert_eq!(ring.in_flight(), 2);

        assert!(ring.complete(fence_second));
        assert!(ring.may_rewind(second));
        assert_eq!(ring.rewinds(second), 1);
        assert!(!ring.may_rewind(first), "first still in flight");

        let reused = ring.acquire().expect("completed slot reuses");
        assert_eq!(reused.index, second.index);
        assert_ne!(reused, second, "new owner, new generation");
    }

    #[test]
    fn a_stale_handle_cannot_act_on_the_new_owner() {
        let mut ring = FrameRing::new(1);
        let stale = ring.acquire().expect("first owner");
        let fence = ring.submit(stale).expect("submit");
        assert!(ring.complete(fence));
        let owner = ring.acquire().expect("second owner");
        assert_eq!(owner.index, stale.index);

        // Every stale operation refuses and changes nothing.
        assert!(!ring.note_allocation(stale));
        assert!(ring.submit(stale).is_none());
        assert!(!ring.abandon(stale));
        assert_eq!(ring.allocations(owner), 0);
        assert_eq!(ring.held(), 1);
        assert_eq!(ring.in_flight(), 0);

        // The real owner still works whole.
        assert!(ring.note_allocation(owner));
        assert_eq!(ring.allocations(owner), 1);
        assert!(ring.submit(owner).is_some());
        assert_eq!(ring.in_flight(), 1);
    }

    #[test]
    fn abandon_frees_a_recording_slot_and_nothing_else() {
        let mut ring = FrameRing::new(1);
        let slot = ring.acquire().expect("slot");
        assert!(ring.acquire().is_none(), "held while recording");
        assert!(ring.abandon(slot), "refused scene gives the slot back");
        assert_eq!(ring.abandoned(), 1);
        assert_eq!(ring.held(), 0);
        assert!(ring.may_rewind(slot));

        let slot = ring.acquire().expect("reacquire after abandon");
        let fence = ring.submit(slot).expect("submit");
        assert!(!ring.abandon(slot), "submitted frees by fence alone");
        assert_eq!(ring.in_flight(), 1);
        assert!(ring.complete(fence));
        assert!(!ring.abandon(slot), "free slot cannot abandon");
    }

    #[test]
    fn submitting_a_slot_that_is_not_recording_changes_nothing() {
        let mut ring = FrameRing::new(1);
        let slot = ring.acquire().expect("slot");
        let fence = ring.submit(slot).expect("submit");
        assert!(ring.submit(slot).is_none(), "double submit refused");
        assert_eq!(ring.in_flight(), 1);
        assert!(ring.complete(fence));
        assert!(ring.submit(slot).is_none(), "free slot cannot submit");
    }

    #[test]
    fn allocations_are_counted_only_while_recording() {
        let mut ring = FrameRing::new(1);
        let slot = ring.acquire().expect("slot");
        assert!(ring.note_allocation(slot));
        assert!(ring.note_allocation(slot));
        assert_eq!(ring.allocations(slot), 2);
        let fence = ring.submit(slot).expect("submit");
        assert!(!ring.note_allocation(slot), "submitted charges nothing");
        assert_eq!(ring.allocations(slot), 2);
        assert!(ring.complete(fence));
        let slot = ring.acquire().expect("reacquire");
        assert_eq!(ring.allocations(slot), 0);
    }

    #[test]
    fn zero_frames_in_flight_still_means_one_slot() {
        let mut ring = FrameRing::new(0);
        assert_eq!(ring.slot_count(), 1);
        assert!(ring.acquire().is_some());
        assert!(ring.acquire().is_none());
    }
}
