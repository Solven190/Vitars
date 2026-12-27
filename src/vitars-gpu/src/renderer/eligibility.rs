//! Whole-scene eligibility, judged once, written from zero
//! for the refounded renderer (`docs/vulkan-restructure.md`,
//! restart 2026-12-27).
//!
//! The refusal contract does not change in the refoundation:
//! the same 21 families, the same names, the same counting,
//! defined once in `vulkan::refusal`. What changes is where
//! the judgement happens. The old shape re-judged eligibility
//! inside planning, substitution and recording, which is part
//! of why those walks cost what the phone ledger prices. Here
//! a scene is judged whole, once, before anything records:
//! eligible scenes record with no further refusal checks, and
//! a refused scene falls back whole with its first reason
//! named and counted, exactly as today. No partial scene is
//! ever recorded, and no file downstream invents a reason.
//!
//! The facts are gathered by the caller from guest state; this
//! file only judges them, in contract order, so precedence is
//! one readable list instead of an accident of call order.
//! That order is this foundation's decision, not a claim about
//! the old renderer's distributed judgement order: the
//! dual-run gate compares the refusal name scene by scene,
//! and any difference is a gate failure fixed by reordering
//! this list, never silently accepted.

use crate::vulkan::refusal::{record_refusal, IneligibleReason, RefusalCounts};

/// Everything the judgement reads, one fact per refusal
/// family, gathered before recording begins. A fact is `true`
/// when that family would refuse the scene.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SceneFacts {
    pub no_target: bool,
    pub target_msaa: bool,
    pub depth_load: bool,
    pub draw_without_gxp: bool,
    pub primitive: bool,
    pub memory_window: bool,
    pub store_window: bool,
    pub vertex_sampler: bool,
    pub destination_blend: bool,
    pub link_failed: bool,
    pub clip_fixup: bool,
    pub attribute: bool,
    pub index: bool,
    pub texture: bool,
    pub sampler_state: bool,
    pub blend_state: bool,
    pub stencil_state: bool,
    pub viewport: bool,
    pub diagnostic_knob: bool,
    pub resource_limit: bool,
    pub chain_shape: bool,
}

impl SceneFacts {
    /// The facts in refusal-contract order, paired with the
    /// family each one refuses under. This list is the
    /// precedence: the first true fact is the scene's reason.
    fn in_contract_order(&self) -> [(bool, IneligibleReason); 21] {
        use IneligibleReason as R;
        [
            (self.no_target, R::NoTarget),
            (self.target_msaa, R::TargetMsaa),
            (self.depth_load, R::DepthLoad),
            (self.draw_without_gxp, R::DrawWithoutGxp),
            (self.primitive, R::Primitive),
            (self.memory_window, R::MemoryWindow),
            (self.store_window, R::StoreWindow),
            (self.vertex_sampler, R::VertexSampler),
            (self.destination_blend, R::DestinationBlend),
            (self.link_failed, R::LinkFailed),
            (self.clip_fixup, R::ClipFixup),
            (self.attribute, R::Attribute),
            (self.index, R::Index),
            (self.texture, R::Texture),
            (self.sampler_state, R::SamplerState),
            (self.blend_state, R::BlendState),
            (self.stencil_state, R::StencilState),
            (self.viewport, R::Viewport),
            (self.diagnostic_knob, R::DiagnosticKnob),
            (self.resource_limit, R::ResourceLimit),
            (self.chain_shape, R::ChainShape),
        ]
    }
}

/// The verdict for one scene. Eligible records; refused falls
/// back whole under its first reason.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    Eligible,
    Refused(IneligibleReason),
}

/// Judge one scene whole. Pure: counting is the caller's, so
/// the same facts always answer the same verdict and a
/// dual-run comparison can replay them.
pub fn judge(facts: &SceneFacts) -> Verdict {
    for (refuses, reason) in facts.in_contract_order() {
        if refuses {
            return Verdict::Refused(reason);
        }
    }
    Verdict::Eligible
}

/// The running tally a frame log reads: scenes judged,
/// scenes eligible, refusals by family in contract order.
#[derive(Debug, Default)]
pub struct EligibilityLedger {
    judged: u64,
    eligible: u64,
    refusals: RefusalCounts,
}

impl EligibilityLedger {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn judge_and_count(&mut self, facts: &SceneFacts) -> Verdict {
        self.judged += 1;
        let verdict = judge(facts);
        match verdict {
            Verdict::Eligible => self.eligible += 1,
            Verdict::Refused(reason) => record_refusal(&mut self.refusals, reason),
        }
        verdict
    }

    pub fn judged(&self) -> u64 {
        self.judged
    }

    pub fn eligible(&self) -> u64 {
        self.eligible
    }

    pub fn refusals(&self) -> &RefusalCounts {
        &self.refusals
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_clean_scene_is_eligible() {
        assert_eq!(judge(&SceneFacts::default()), Verdict::Eligible);
    }

    #[test]
    fn the_first_family_in_contract_order_is_the_reason() {
        let facts = SceneFacts {
            texture: true,
            store_window: true,
            no_target: true,
            ..SceneFacts::default()
        };
        assert_eq!(
            judge(&facts),
            Verdict::Refused(IneligibleReason::NoTarget)
        );
        let facts = SceneFacts {
            no_target: false,
            ..facts
        };
        assert_eq!(
            judge(&facts),
            Verdict::Refused(IneligibleReason::StoreWindow)
        );
    }

    #[test]
    fn every_family_refuses_under_its_own_name() {
        // One scene per family, built by flipping one fact at a
        // time in contract order: the list and the enum cannot
        // drift apart without this failing.
        let setters: [fn(&mut SceneFacts); 21] = [
            |f| f.no_target = true,
            |f| f.target_msaa = true,
            |f| f.depth_load = true,
            |f| f.draw_without_gxp = true,
            |f| f.primitive = true,
            |f| f.memory_window = true,
            |f| f.store_window = true,
            |f| f.vertex_sampler = true,
            |f| f.destination_blend = true,
            |f| f.link_failed = true,
            |f| f.clip_fixup = true,
            |f| f.attribute = true,
            |f| f.index = true,
            |f| f.texture = true,
            |f| f.sampler_state = true,
            |f| f.blend_state = true,
            |f| f.stencil_state = true,
            |f| f.viewport = true,
            |f| f.diagnostic_knob = true,
            |f| f.resource_limit = true,
            |f| f.chain_shape = true,
        ];
        for (slot, set) in setters.iter().enumerate() {
            let mut facts = SceneFacts::default();
            set(&mut facts);
            assert_eq!(
                judge(&facts),
                Verdict::Refused(IneligibleReason::ALL[slot]),
                "slot {slot}"
            );
        }
    }

    #[test]
    fn the_ledger_counts_each_scene_once() {
        let mut ledger = EligibilityLedger::new();
        assert_eq!(
            ledger.judge_and_count(&SceneFacts::default()),
            Verdict::Eligible
        );
        let refused = SceneFacts {
            texture: true,
            ..SceneFacts::default()
        };
        ledger.judge_and_count(&refused);
        ledger.judge_and_count(&refused);
        assert_eq!(ledger.judged(), 3);
        assert_eq!(ledger.eligible(), 1);
        let texture_slot = IneligibleReason::ALL
            .iter()
            .position(|r| *r == IneligibleReason::Texture)
            .expect("texture family");
        assert_eq!(ledger.refusals()[texture_slot], 2);
        assert_eq!(ledger.refusals().iter().sum::<u64>(), 2);
    }
}
