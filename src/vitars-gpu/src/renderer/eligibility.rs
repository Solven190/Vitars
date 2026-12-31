//! Whole-scene eligibility, judged once, written from zero
//! for the refounded renderer (`docs/vulkan-restructure.md`,
//! restart 2026-12-27).
//!
//! The refusal contract does not change in the refoundation:
//! the same 21 families, the same names, the same counting,
//! defined once in `super::refusal`. What changes is where
//! the judgement happens. The old shape re-judged eligibility
//! inside planning, substitution and recording, which is part
//! of why those walks cost what the phone ledger prices. Here
//! a scene is judged whole, once, before anything records:
//! eligible scenes record with no further refusal checks, and
//! a refused scene falls back whole with its first reason
//! named and counted. No partial scene is ever recorded, and
//! no file downstream invents a reason.
//!
//! Precedence is one readable list, [`PRECEDENCE`], ordered
//! by each family's first firing site in the proven
//! renderer's distributed judgement, as the dual-run pair
//! matrix over the sixteen families a single scene can spell
//! measured it (2026-12-27): chain shape before scene gates,
//! the extent resource limit and the diagnostic knob before
//! target MSAA, per-draw gates before draw state, draw state
//! before geometry, textures and viewport last. It is not a
//! claim that one family order matches every proven site:
//! several families fire at more than one site and their
//! sites interleave (blend state at cull judgement before
//! the link and at the blend equation after it, resource
//! limit at the target extent before everything and at
//! sampler counts after texture judgement, store window at
//! the captured windows before draw state and at the linked
//! windows inside it), so no family order names every
//! two-family scene as the proven renderer does. The matrix
//! pins the residual differences by shape; they change the
//! refusal name and count only, never whether a scene
//! draws. Multi-draw scenes are the same limit in another
//! form: the proven renderer plans draws in guest order and
//! names the first refusing draw, where whole-scene facts
//! name the first family in this list.
//!
//! Facts carry their log detail. A fact is `None` when its
//! family does not refuse, and `Some(detail)` when it does,
//! where the detail word is the value the refusal log spells
//! (the offending format, count, address or knob, as the
//! family defines). Booleans would throw that spelling away
//! and the log would lose the condition's values.
//!
//! Three facts are not knowable before planning: LinkFailed,
//! ResourceLimit and ChainShape are decided by work planning
//! itself does. They are named [`LATE_FACTS`], judged by
//! [`judge_final`] after planning gathers them, and excluded
//! from [`judge_early`], which answers only what is knowable
//! before planning starts. A scene eligible early can still
//! refuse late; a scene refused early never reaches planning.

use crate::renderer::refusal::{IneligibleReason, RefusalCounts, record_refusal};

/// Everything the judgement reads, one fact per refusal
/// family. `Some(detail)` refuses under that family and
/// carries the detail word its log record spells.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SceneFacts {
    pub no_target: Option<u64>,
    pub target_msaa: Option<u64>,
    pub depth_load: Option<u64>,
    pub draw_without_gxp: Option<u64>,
    pub primitive: Option<u64>,
    pub memory_window: Option<u64>,
    pub store_window: Option<u64>,
    pub vertex_sampler: Option<u64>,
    pub destination_blend: Option<u64>,
    pub link_failed: Option<u64>,
    pub clip_fixup: Option<u64>,
    pub attribute: Option<u64>,
    pub index: Option<u64>,
    pub texture: Option<u64>,
    pub sampler_state: Option<u64>,
    pub blend_state: Option<u64>,
    pub stencil_state: Option<u64>,
    pub viewport: Option<u64>,
    pub diagnostic_knob: Option<u64>,
    pub resource_limit: Option<u64>,
    pub chain_shape: Option<u64>,
}

/// The families whose facts planning itself decides. Early
/// judgement cannot read them; final judgement must.
pub const LATE_FACTS: [IneligibleReason; 3] = [
    IneligibleReason::LinkFailed,
    IneligibleReason::ResourceLimit,
    IneligibleReason::ChainShape,
];

/// The precedence list: families in first-firing-site
/// order, as the module documentation names. The first
/// refusing fact in this order is the scene's reason.
pub const PRECEDENCE: [IneligibleReason; 21] = [
    IneligibleReason::ChainShape,
    IneligibleReason::NoTarget,
    IneligibleReason::ResourceLimit,
    IneligibleReason::DiagnosticKnob,
    IneligibleReason::TargetMsaa,
    IneligibleReason::DepthLoad,
    IneligibleReason::DrawWithoutGxp,
    IneligibleReason::Primitive,
    IneligibleReason::StoreWindow,
    IneligibleReason::BlendState,
    IneligibleReason::StencilState,
    IneligibleReason::LinkFailed,
    IneligibleReason::DestinationBlend,
    IneligibleReason::MemoryWindow,
    IneligibleReason::Attribute,
    IneligibleReason::Texture,
    IneligibleReason::VertexSampler,
    IneligibleReason::ClipFixup,
    IneligibleReason::Index,
    IneligibleReason::SamplerState,
    IneligibleReason::Viewport,
];

impl SceneFacts {
    /// The fact refusing under `reason`, if it refuses.
    pub fn fact(&self, reason: IneligibleReason) -> Option<u64> {
        use IneligibleReason as R;
        match reason {
            R::NoTarget => self.no_target,
            R::TargetMsaa => self.target_msaa,
            R::DepthLoad => self.depth_load,
            R::DrawWithoutGxp => self.draw_without_gxp,
            R::Primitive => self.primitive,
            R::MemoryWindow => self.memory_window,
            R::StoreWindow => self.store_window,
            R::VertexSampler => self.vertex_sampler,
            R::DestinationBlend => self.destination_blend,
            R::LinkFailed => self.link_failed,
            R::ClipFixup => self.clip_fixup,
            R::Attribute => self.attribute,
            R::Index => self.index,
            R::Texture => self.texture,
            R::SamplerState => self.sampler_state,
            R::BlendState => self.blend_state,
            R::StencilState => self.stencil_state,
            R::Viewport => self.viewport,
            R::DiagnosticKnob => self.diagnostic_knob,
            R::ResourceLimit => self.resource_limit,
            R::ChainShape => self.chain_shape,
        }
    }

    /// Record one family's refusing detail.
    pub(crate) fn set(&mut self, reason: IneligibleReason, detail: u64) {
        use IneligibleReason as R;
        match reason {
            R::NoTarget => self.no_target = Some(detail),
            R::TargetMsaa => self.target_msaa = Some(detail),
            R::DepthLoad => self.depth_load = Some(detail),
            R::DrawWithoutGxp => self.draw_without_gxp = Some(detail),
            R::Primitive => self.primitive = Some(detail),
            R::MemoryWindow => self.memory_window = Some(detail),
            R::StoreWindow => self.store_window = Some(detail),
            R::VertexSampler => self.vertex_sampler = Some(detail),
            R::DestinationBlend => self.destination_blend = Some(detail),
            R::LinkFailed => self.link_failed = Some(detail),
            R::ClipFixup => self.clip_fixup = Some(detail),
            R::Attribute => self.attribute = Some(detail),
            R::Index => self.index = Some(detail),
            R::Texture => self.texture = Some(detail),
            R::SamplerState => self.sampler_state = Some(detail),
            R::BlendState => self.blend_state = Some(detail),
            R::StencilState => self.stencil_state = Some(detail),
            R::Viewport => self.viewport = Some(detail),
            R::DiagnosticKnob => self.diagnostic_knob = Some(detail),
            R::ResourceLimit => self.resource_limit = Some(detail),
            R::ChainShape => self.chain_shape = Some(detail),
        }
    }

    fn judge(&self, include_late: bool) -> Verdict {
        for reason in PRECEDENCE {
            if !include_late && LATE_FACTS.contains(&reason) {
                continue;
            }
            if let Some(detail) = self.fact(reason) {
                return Verdict::Refused { reason, detail };
            }
        }
        Verdict::Eligible
    }
}

/// The verdict for one scene. Eligible records; refused falls
/// back whole under its first reason, with the detail word
/// the refusal log spells.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    Eligible,
    Refused {
        reason: IneligibleReason,
        detail: u64,
    },
}

impl Verdict {
    pub fn reason(&self) -> Option<IneligibleReason> {
        match self {
            Verdict::Eligible => None,
            Verdict::Refused { reason, .. } => Some(*reason),
        }
    }
}

/// Judge what is knowable before planning: every family
/// except [`LATE_FACTS`]. Eligible here means planning may
/// start, not that the scene will record.
pub fn judge_early(facts: &SceneFacts) -> Verdict {
    facts.judge(false)
}

/// Judge the whole scene once planning has gathered the late
/// facts. Pure: counting is the caller's, so the same facts
/// always answer the same verdict and a dual-run comparison
/// can replay them.
pub fn judge_final(facts: &SceneFacts) -> Verdict {
    facts.judge(true)
}

/// The running tally a frame log reads: scenes judged,
/// scenes eligible, refusals by family in refusal-contract order.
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

    /// Count one final verdict. Early verdicts are not
    /// counted: a scene is counted once, under its final
    /// reason, exactly as the refusal contract counts it.
    pub fn judge_and_count(&mut self, facts: &SceneFacts) -> Verdict {
        self.judged += 1;
        let verdict = judge_final(facts);
        match verdict {
            Verdict::Eligible => self.eligible += 1,
            Verdict::Refused { reason, .. } => record_refusal(&mut self.refusals, reason),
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
    fn a_clean_scene_is_eligible_early_and_final() {
        assert_eq!(judge_early(&SceneFacts::default()), Verdict::Eligible);
        assert_eq!(judge_final(&SceneFacts::default()), Verdict::Eligible);
    }

    #[test]
    fn the_first_family_in_precedence_order_is_the_reason_with_its_detail() {
        let facts = SceneFacts {
            texture: Some(0x44),
            store_window: Some(0x1000),
            no_target: Some(0),
            ..SceneFacts::default()
        };
        assert_eq!(
            judge_final(&facts),
            Verdict::Refused {
                reason: IneligibleReason::NoTarget,
                detail: 0
            }
        );
        let facts = SceneFacts {
            no_target: None,
            ..facts
        };
        assert_eq!(
            judge_final(&facts),
            Verdict::Refused {
                reason: IneligibleReason::StoreWindow,
                detail: 0x1000
            }
        );
    }

    #[test]
    fn late_facts_refuse_only_at_final_judgement() {
        // LinkFailed, ResourceLimit and ChainShape are decided
        // by planning: early judgement must not read them, and
        // final judgement must.
        for facts in [
            SceneFacts {
                link_failed: Some(9),
                ..SceneFacts::default()
            },
            SceneFacts {
                resource_limit: Some(9),
                ..SceneFacts::default()
            },
            SceneFacts {
                chain_shape: Some(9),
                ..SceneFacts::default()
            },
        ] {
            assert_eq!(judge_early(&facts), Verdict::Eligible);
            assert!(matches!(judge_final(&facts), Verdict::Refused { .. }));
        }
        // Early judgement excludes the late resource limit
        // and names the texture; final judgement names the
        // resource limit, whose extent site precedes every
        // per-draw family in precedence order.
        let facts = SceneFacts {
            texture: Some(1),
            resource_limit: Some(2),
            ..SceneFacts::default()
        };
        assert_eq!(
            judge_early(&facts).reason(),
            Some(IneligibleReason::Texture)
        );
        assert_eq!(
            judge_final(&facts).reason(),
            Some(IneligibleReason::ResourceLimit)
        );
    }

    #[test]
    fn every_family_refuses_under_its_own_name() {
        // One scene per family, built by setting one fact at a
        // time in precedence order: the list, the fact match
        // and the enum cannot drift apart without this
        // failing, and every family stands in the list once.
        let setters: [fn(&mut SceneFacts); 21] = [
            |f| f.chain_shape = Some(1),
            |f| f.no_target = Some(1),
            |f| f.resource_limit = Some(1),
            |f| f.diagnostic_knob = Some(1),
            |f| f.target_msaa = Some(1),
            |f| f.depth_load = Some(1),
            |f| f.draw_without_gxp = Some(1),
            |f| f.primitive = Some(1),
            |f| f.store_window = Some(1),
            |f| f.blend_state = Some(1),
            |f| f.stencil_state = Some(1),
            |f| f.link_failed = Some(1),
            |f| f.destination_blend = Some(1),
            |f| f.memory_window = Some(1),
            |f| f.attribute = Some(1),
            |f| f.texture = Some(1),
            |f| f.vertex_sampler = Some(1),
            |f| f.clip_fixup = Some(1),
            |f| f.index = Some(1),
            |f| f.sampler_state = Some(1),
            |f| f.viewport = Some(1),
        ];
        for (slot, set) in setters.iter().enumerate() {
            let mut facts = SceneFacts::default();
            set(&mut facts);
            assert_eq!(
                judge_final(&facts),
                Verdict::Refused {
                    reason: PRECEDENCE[slot],
                    detail: 1
                },
                "slot {slot}"
            );
        }
        for reason in IneligibleReason::ALL {
            assert!(PRECEDENCE.contains(&reason), "{reason:?} in precedence");
        }
    }

    #[test]
    fn the_ledger_counts_each_scene_once_under_its_final_reason() {
        let mut ledger = EligibilityLedger::new();
        assert_eq!(
            ledger.judge_and_count(&SceneFacts::default()),
            Verdict::Eligible
        );
        let refused = SceneFacts {
            texture: Some(3),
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
