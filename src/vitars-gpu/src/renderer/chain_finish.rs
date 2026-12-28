//! Chain finish and deferral, written from zero for
//! the refounded renderer (`docs/vulkan-restructure.md`,
//! restart 2026-12-27): a submitted guest chain held
//! across the guest's next frame, its predicted final
//! image presenting queued behind it on the same
//! queue, and its finish - fence drain, readback
//! harvest, graveyard flush - owed at the next head
//! instead of stalling the present that submitted it.
//!
//! The shape, stated exactly. Every pass records into
//! its own command pair beside its siblings and
//! commits its retained surfaces at record with
//! retirements in the graveyard, so each pass plans
//! against the retained store the pass before it left
//! standing, and the whole chain submits once behind
//! one fence under one frame slot. Where the gate
//! allows, that submission stands without waiting and
//! hands back a [`GuestPendingChain`] carrying the
//! flight, the targets named so far and the predicted
//! final image at its committed generation. The
//! caller presents that image in place, lets the
//! guest build its next frame over the GPU work, and
//! finishes the chain at the next head: the fence
//! should already signal, the small colour readbacks
//! the chain named land then, one frame late under
//! the caller's fingerprint guard, and nothing the
//! submission named dies before that drain. One
//! unfinished chain at a time: a second submission,
//! a scene, an invalidation or a CPU picture present
//! while one stands held refuses by name, because
//! each would overwrite, retire or rewrite what the
//! held submission and its present still name. A
//! chain the gate refuses finishes synchronously at
//! submission, exactly as before the hold existed,
//! and its pending value carries the finished targets
//! and the refusal family that kept it synchronous.
//!
//! The gate, judged whole before the final pass
//! records: the final image presents directly (a raw
//! grid, a small final a writeback names and every
//! other readback picture cross by bytes at the
//! fence, so holding them would stall the present on
//! the harvest anyway), and the commit cannot clear
//! the retained store past its cap under the final
//! image being presented. A colour or depth readback
//! does not refuse the hold: each copy queues in the
//! pass that painted it (`guest_depth` plans the
//! depth planes whole before the chain records), so
//! the bytes harvest at the deferred finish with no
//! extra submission or fence. Nothing here is
//! reachable without the knob:
//! the proven renderer stays the Android default,
//! wgpu stays fallback, and Dynarmic is untouched.

use super::frame_ring::SlotId;
use super::guest::{GuestChainTarget, GuestFinalImage};
use super::recorder::GuestFlight;

/// Why a submitted chain may not be held across the
/// guest's next frame: the gate's verdict, counted in
/// the recorder summary by family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeferRefusal {
    /// The final image does not present directly, so
    /// the picture crosses by readback at the fence.
    NotPresentable,
    /// The commit could clear the retained store past
    /// its cap and evict the final image presenting.
    CommitCap,
}

impl DeferRefusal {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::NotPresentable => "final not presentable",
            Self::CommitCap => "commit could evict past the retained cap",
        }
    }

    /// The family's slot in the summary counts, in
    /// judgement precedence order.
    pub fn index(self) -> usize {
        match self {
            Self::NotPresentable => 0,
            Self::CommitCap => 1,
        }
    }
}

/// The deferral gate, judged whole before the final
/// pass records, in precedence order: presentable
/// first, then the cap. A depth writeback owed does
/// not refuse: its copy queues in its own pass and
/// harvests at the finish. The cap check is
/// conservative: retained bytes plus every record the
/// chain's commit makes must stay under the cap, so
/// no record can clear the store wholesale under the
/// final image, whatever replaced entries freed.
pub fn judge_deferral(
    presentable: bool,
    predicted: bool,
    retained_bytes: u64,
    record_bytes: u64,
    cap_bytes: u64,
) -> Option<DeferRefusal> {
    if !presentable || !predicted {
        Some(DeferRefusal::NotPresentable)
    } else if retained_bytes.saturating_add(record_bytes) > cap_bytes {
        Some(DeferRefusal::CommitCap)
    } else {
        None
    }
}

/// The slim scene identity a submitted chain carries
/// to its finish: invalidation on a failed drain
/// names these ranges, and nothing at the finish
/// needs a draw. The scenes themselves are not
/// cloned; their geometry bytes would copy whole
/// every frame.
#[derive(Clone, Copy, Debug)]
pub(super) struct ChainSceneMeta {
    pub(super) colour: Option<(u32, u64)>,
    pub(super) depth: [(u32, u64); 3],
}

/// One guest chain submitted whole and not yet
/// finished. Where the gate allowed the hold, the
/// final pass's flight stands submitted, its
/// predicted final image presents queued behind it,
/// and the finish is owed before another chain
/// submits; where the gate refused, the chain
/// already finished synchronously at submission and
/// the finish hands its targets back at once.
/// Dropping a held chain unfinished strands the
/// command pair and the frame slot, so the finish
/// is owed on every path.
pub struct GuestPendingChain {
    pub(super) targets: Vec<GuestChainTarget>,
    pub(super) flight: Option<GuestFlight>,
    pub(super) refusal: Option<DeferRefusal>,
    pub(super) predicted: Option<GuestFinalImage>,
    pub(super) metas: Vec<ChainSceneMeta>,
    pub(super) slot: Option<SlotId>,
    pub(super) fence_generation: Option<u64>,
    pub(super) draws: u64,
    pub(super) readback_owed: bool,
    /// Each pass named a depth writeback whose copy
    /// queued in the chain's one submission, in guest
    /// order: harvested and counted at the finish, held
    /// back whole where the device spelled no exact
    /// copy.
    pub(super) depth_named: Vec<bool>,
    /// The target entry each recording pass harvests
    /// into, in guest order: a colour pass its own
    /// entry, a depth-only pass the presented entry
    /// its writeback rides.
    pub(super) target_at: Vec<usize>,
    pub(super) submitted: std::time::Instant,
    pub(super) record_elapsed: std::time::Duration,
}

impl GuestPendingChain {
    /// Whether the gate allows holding this chain
    /// across the guest's next frame.
    pub fn deferrable(&self) -> bool {
        self.refusal.is_none() && self.flight.is_some()
    }

    /// Why the gate refused deferral, where it did.
    pub fn defer_refusal_reason(&self) -> Option<&'static str> {
        self.refusal.map(DeferRefusal::as_str)
    }

    /// The deferral refusal family, where the gate
    /// refused the hold.
    pub fn defer_refusal(&self) -> Option<DeferRefusal> {
        self.refusal
    }

    /// The final picture still on the GPU, as
    /// submission already knows it: the present quad
    /// samples it queued behind the chain, at the
    /// generation its submission commit recorded.
    /// `Some` exactly where the finished chain's last
    /// target carries that final image; the finish
    /// confirms the same identity.
    pub fn predicted_final_image(&self) -> Option<GuestFinalImage> {
        self.predicted
    }

    /// A small target's colour readback or a depth
    /// plane crosses at the finish: counted where the
    /// chain was held, so the summary proves the hold
    /// carried it.
    pub fn readback_owed(&self) -> bool {
        self.readback_owed
    }

    /// How long recording and submitting the chain
    /// took, before any finish drain: the serial cost
    /// the hold leaves in the present head.
    pub fn record_elapsed(&self) -> std::time::Duration {
        self.record_elapsed
    }

    /// How long the chain has stood held since
    /// submission: the guest frame it overlapped,
    /// read at the finish head.
    pub fn held_elapsed(&self) -> std::time::Duration {
        self.submitted.elapsed()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CAP: u64 = 128 * 1024 * 1024;

    #[test]
    fn the_gate_refuses_in_precedence_order_at_the_cap_edge() {
        // Presentable and predicted, nothing owed, room
        // under the cap: the hold stands.
        assert_eq!(judge_deferral(true, true, 0, 1024, CAP), None);
        // Not presentable, or presentable with no
        // predicted image standing: the picture crosses
        // by bytes, so the hold refuses first whatever
        // else stands.
        assert_eq!(
            judge_deferral(false, false, CAP, 1, CAP),
            Some(DeferRefusal::NotPresentable)
        );
        assert_eq!(
            judge_deferral(true, false, CAP, 1, CAP),
            Some(DeferRefusal::NotPresentable)
        );
        // A depth writeback owed is no gate input at
        // all: its copy queues in its pass and harvests
        // at the finish, so only the cap can refuse a
        // presentable predicted final.
        // The cap edge exact: retained plus records at
        // the cap holds, one byte past it refuses, and
        // a chain recording nothing holds at the cap.
        assert_eq!(judge_deferral(true, true, CAP - 1, 1, CAP), None);
        assert_eq!(
            judge_deferral(true, true, CAP, 1, CAP),
            Some(DeferRefusal::CommitCap)
        );
        assert_eq!(judge_deferral(true, true, CAP, 0, CAP), None);
        // The families name themselves and count in
        // precedence order.
        assert_eq!(DeferRefusal::NotPresentable.index(), 0);
        assert_eq!(DeferRefusal::CommitCap.index(), 1);
        assert!(DeferRefusal::NotPresentable.as_str().contains("presentable"));
    }
}
