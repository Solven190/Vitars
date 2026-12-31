//! Oracle tests for the refusal contract: every family,
//! its count slot and its log name pinned exact and in
//! order, so the restructure cannot drift a refusal name
//! or a count format silently. The spellings below are
//! the ones phone logs already carry.

use std::collections::HashSet;

use super::{
    IneligibleReason, RefusalCounts, record_refusal, refusal_counts, refusal_log_key,
    refusal_log_line, refusal_site_detail,
};

/// Every family with its log name, in refusal-count
/// order: the whole contract in one table.
const FAMILIES: [(IneligibleReason, &str); 21] = [
    (IneligibleReason::NoTarget, "no colour target"),
    (IneligibleReason::TargetMsaa, "target msaa"),
    (IneligibleReason::DepthLoad, "depth transfer"),
    (IneligibleReason::DrawWithoutGxp, "draw without gxp"),
    (IneligibleReason::Primitive, "primitive"),
    (IneligibleReason::MemoryWindow, "memory window"),
    (IneligibleReason::StoreWindow, "store window"),
    (IneligibleReason::VertexSampler, "vertex sampler"),
    (IneligibleReason::DestinationBlend, "destination blend"),
    (IneligibleReason::LinkFailed, "link failed"),
    (IneligibleReason::ClipFixup, "clip fixup"),
    (IneligibleReason::Attribute, "attribute"),
    (IneligibleReason::Index, "index"),
    (IneligibleReason::Texture, "texture"),
    (IneligibleReason::SamplerState, "sampler state"),
    (IneligibleReason::BlendState, "blend state"),
    (IneligibleReason::StencilState, "stencil state"),
    (IneligibleReason::Viewport, "viewport"),
    (IneligibleReason::DiagnosticKnob, "diagnostic knob"),
    (IneligibleReason::ResourceLimit, "resource limit"),
    (IneligibleReason::ChainShape, "chain shape"),
];

#[test]
fn every_family_is_named_once_in_count_order() {
    assert_eq!(IneligibleReason::ALL.len(), 21);
    let mut names = HashSet::new();
    for (slot, (reason, name)) in FAMILIES.iter().enumerate() {
        assert_eq!(IneligibleReason::ALL[slot], *reason, "slot {slot}");
        assert_eq!(reason.index(), slot, "{name}");
        assert_eq!(reason.as_str(), *name, "slot {slot}");
        assert!(names.insert(*name), "{name} named twice");
    }
}

#[test]
fn refusal_counts_spell_none_then_name_count_pairs_in_order() {
    let mut counts: RefusalCounts = [0; IneligibleReason::ALL.len()];
    assert_eq!(refusal_counts(&counts), "none");
    // Recorded out of order; spelled in count order,
    // nonzero only, one space between pairs.
    record_refusal(&mut counts, IneligibleReason::ChainShape);
    record_refusal(&mut counts, IneligibleReason::StoreWindow);
    record_refusal(&mut counts, IneligibleReason::StoreWindow);
    record_refusal(&mut counts, IneligibleReason::StoreWindow);
    record_refusal(&mut counts, IneligibleReason::NoTarget);
    assert_eq!(
        refusal_counts(&counts),
        "no colour target:1 store window:3 chain shape:1"
    );
    // A family at zero between nonzero families is
    // skipped whole, never spelled with a zero.
    counts[IneligibleReason::Texture.index()] = 12;
    assert_eq!(
        refusal_counts(&counts),
        "no colour target:1 store window:3 texture:12 chain shape:1"
    );
}

#[test]
fn recording_a_refusal_touches_only_its_own_slot() {
    for (reason, name) in FAMILIES {
        let mut counts: RefusalCounts = [0; IneligibleReason::ALL.len()];
        record_refusal(&mut counts, reason);
        record_refusal(&mut counts, reason);
        for (slot, count) in counts.iter().enumerate() {
            let expected = if slot == reason.index() { 2 } else { 0 };
            assert_eq!(*count, expected, "{name} slot {slot}");
        }
    }
}

#[test]
fn the_log_record_names_the_family_then_the_detail() {
    assert_eq!(
        refusal_log_line(IneligibleReason::Texture, "volume binding 64x64"),
        "gxm vulkan: refusal: texture: volume binding 64x64"
    );
    assert_eq!(
        refusal_log_line(IneligibleReason::DiagnosticKnob, "diagnostic knob set"),
        "gxm vulkan: refusal: diagnostic knob: diagnostic knob set"
    );
    // The dedup key carries the family first, so one
    // detail under two families logs under both.
    assert_eq!(
        refusal_log_key(IneligibleReason::Texture, "64x64"),
        "texture: 64x64"
    );
    assert_ne!(
        refusal_log_key(IneligibleReason::Texture, "64x64"),
        refusal_log_key(IneligibleReason::ChainShape, "64x64")
    );
}

#[test]
fn a_bare_refusal_site_spells_where_it_refused() {
    assert_eq!(
        refusal_site_detail("src/vitars-gpu/src/vulkan/gxm/scene_plan.rs", 92),
        "at src/vitars-gpu/src/vulkan/gxm/scene_plan.rs:92"
    );
}
