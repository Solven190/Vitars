//! Dual-run comparison harness, written from zero for the
//! refounded renderer (`docs/vulkan-restructure.md`, gate 4,
//! restart 2026-12-27).
//!
//! The gate this serves: the same scene shapes through the
//! proven direct-Vulkan renderer and through the refounded
//! foundation, comparing the refusal name and count scene by
//! scene and the pixels exactly, before the swap deletes the
//! old tree. A difference is reported by shape and family,
//! never averaged away: a precedence difference (both sides
//! refuse, under different families) and an eligibility
//! difference (one side draws, the other refuses) are
//! different failures and are tallied apart.
//!
//! What is comparable today, stated plainly. Guest
//! scenes record through the new lifecycle behind the
//! knob - shader, attribute, texture, state, retained
//! surfaces, chains, present and the deferred hold -
//! and pixels compare target for target against the
//! proven chain on the shapes that stand, named in
//! `swap_gate`. Verdicts
//! compare whole: a guest descriptor the proven renderer
//! judges, against the verdict [`super::facts::extract`]
//! derives from the same descriptor: extraction links
//! each draw and judges the earliest refusing site in
//! the proven order, guest draw order included, so the
//! multi-site families name the site that fires.
//! Extraction proves a fact only where the descriptor
//! and its stated context decide it and names the
//! families it cannot decide beside the facts, so a shape
//! can stand undecided by extraction: the proven family
//! is one extraction left open, ahead of any fact it did
//! prove in site order, and the shape is tallied
//! apart from agreements and from precedence differences,
//! named by shape either way. A precedence difference is
//! the graver naming failure the matrix exists to find:
//! both sides refuse, extraction proved its family, and
//! the proven renderer named another its order should
//! have reached later or decided. An eligibility
//! difference is graver still: extraction proved a
//! refusal the proven renderer drew through, or missed a
//! family it claims to decide. The detail word compares
//! where the proven site carries the shape: the shapes
//! test captures the proven refusal log line on its
//! thread and pins the extracted word inside it whole;
//! where the proven site logs its own file and line, the
//! extracted word spells the condition instead, and the
//! diagnostic lines past the refusal words stay named
//! in [`REMAINING`].
//!
//! [`REMAINING`] names exactly what is not yet comparable.
//! No raw logged-descriptor files live in this repository,
//! so fixtures reuse the oracle scene spellings, which are
//! the descriptor shapes the proven renderer's own tests
//! pin; when a phone log names a new shape, it lands here
//! as a fixture.

use super::eligibility::{SceneFacts, Verdict, judge_final};
use super::facts::ExtractedFacts;
use crate::vulkan::refusal::{IneligibleReason, RefusalCounts, record_refusal, refusal_counts};

/// What dual-run cannot compare yet, named so the gate
/// never reads greener than it is. Each entry closes when
/// the wiring slice it names lands and its shapes join the
/// fixtures; until then a zero tally covers only the
/// shapes actually run.
pub const REMAINING: &[&str] = &[
    "extraction undecided remainder where the caller cannot state its \
     entry whole: device limits past the Vulkan floors unstated, and \
     the arms no descriptor plus stated entry proves (a vertex-stage \
     exact self window beside a meeting surface, a depth-exact \
     spelling a retained plane might answer, a reconstruction \
     spelling extraction cannot price); stated whole, as the guest \
     entry states its retained store, cache occupancy, knobs and \
     pass disposition, the shadow its pre-chain store snapshot, \
     and the matrix entry the proven device beside an empty store, \
     the window overlap and packing, chain composition, depth \
     hand-off, texture and window staging pricing, the format \
     families, a bound texture naming its own target past the \
     self-window scan and the reconstruction judgement past an \
     exact standing answer decide, and a chain window refusal \
     spells its plane writers whole",
    "refusal detail-word spelling past the shapes whose proven site \
     carries the shape (own-target window, store window, primitive \
     and chain-window plane-writer words stand inside the captured \
     proven log lines whole; where the proven site logs file and \
     line the extracted word spells the condition instead)",
    "guest shapes outside the recorded shape: a \
     differing-pitch or multisampled own target, another texel width \
     over a self window, and a cube self window refuse whole named \
     instead of dual-running",
    "the DepthLoad, ClipFixup, StencilState, DiagnosticKnob and ChainShape \
     families as single-scene verdict shapes: each spells at its own \
     entry instead (the hand-off and stencil gates, the linked module, \
     the sample-count gate and extraction's stated knob, and chains); \
     extraction decides clip fixup and the diagnostic knob from the \
     descriptor, depth load from the stated retained store, and chain \
     shape from the stated disposition and seed store, undecided from \
     a descriptor alone",
    "precedence pairs no single descriptor spells together (a draw without \
     a shader pair against per-draw families, depth-only against target \
     families, one vertex program against two of its spellings) and \
     precedence shapes outside the spelled matrix",
    "multi-draw precedence past the eight spelled pairs (the first \
     refusing draw in guest order, site order inside it)",
    "the surface diagnostic's log spelling beside the proven chain \
     on a real title: substitution verdict, dummy-bind and raw \
     stored-grid lines spell on the sampled chain and the handed- \
     back targets clear exact, uncompared line for line against \
     the proven diagnostic on a phone log",
    "a real guest workload's speed old against new and phone frame times \
     (the synthetic six-pass workload benches on lavapipe only)",
    "phone proof of the wired loop, the hold and the pools on a real \
     title, and a real surface cycle headless lavapipe cannot exercise",
];

/// The exact difference between two pictures: how many
/// pixels differ in any channel, how many bytes differ,
/// and where the first differing pixel stands with both
/// sides' values. A size mismatch counts every pixel of
/// the larger picture past the smaller as differing, so a
/// wrong extent can never read as agreement.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PixelDiff {
    pub differing_pixels: usize,
    pub differing_bytes: usize,
    pub first: Option<FirstDifference>,
}

/// The first differing pixel, in row-major order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FirstDifference {
    pub x: u32,
    pub y: u32,
    pub proven: [u8; 4],
    pub refounded: [u8; 4],
}

impl PixelDiff {
    pub fn agrees(&self) -> bool {
        self.differing_pixels == 0 && self.differing_bytes == 0
    }
}

/// Compare two tight-row RGBA8 pictures exactly. No
/// tolerance: the swap preserves the picture byte for
/// byte, and a near miss is a difference with its count
/// and first location named.
pub fn compare_pixels(width: u32, height: u32, proven: &[u8], refounded: &[u8]) -> PixelDiff {
    let pixels = (width as usize).saturating_mul(height as usize);
    let declared = pixels * 4;
    // The agreeing case is the gate's steady state: one
    // slice comparison answers it whole.
    if proven.len() == declared && refounded.len() == declared && proven == refounded {
        return PixelDiff::default();
    }
    let mut diff = PixelDiff::default();
    for index in 0..pixels {
        let proven_px = pixel_at(proven, index * 4);
        let refounded_px = pixel_at(refounded, index * 4);
        if proven_px != refounded_px {
            diff.differing_pixels += 1;
            diff.differing_bytes += proven_px
                .iter()
                .zip(refounded_px.iter())
                .filter(|(a, b)| a != b)
                .count();
            if diff.first.is_none() {
                diff.first = Some(FirstDifference {
                    x: (index as u32) % width.max(1),
                    y: (index as u32) / width.max(1),
                    proven: proven_px,
                    refounded: refounded_px,
                });
            }
        }
    }
    // Bytes past the declared picture on either side are a
    // shape disagreement, counted, never ignored.
    let extra = proven.len().abs_diff(declared) + refounded.len().abs_diff(declared);
    if extra > 0 {
        diff.differing_bytes += extra;
        if diff.differing_pixels == 0 {
            diff.differing_pixels = extra.div_ceil(4);
        }
    }
    diff
}

fn pixel_at(pixels: &[u8], at: usize) -> [u8; 4] {
    match pixels.get(at..at + 4) {
        Some(bytes) => [bytes[0], bytes[1], bytes[2], bytes[3]],
        None => {
            let mut out = [0u8; 4];
            for (lane, byte) in out.iter_mut().enumerate() {
                *byte = pixels.get(at + lane).copied().unwrap_or(0);
            }
            out
        }
    }
}

/// How one shape's verdicts stand against each other.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Agreement {
    /// Both draw, or both refuse under the same family.
    Agree,
    /// Both refuse, under different families, and the
    /// proven family is not one extraction left undecided
    /// ahead of the extracted one: the foundation's
    /// precedence list and the proven renderer's
    /// distributed sites name this shape differently.
    /// Reported, never hidden.
    PrecedenceDifference,
    /// One side draws and the other refuses: the new
    /// renderer would refuse more, or less, than the proven
    /// one on this shape. The graver failure.
    EligibilityDifference,
    /// Extraction left the proven family undecided, ahead
    /// of any fact it proved in precedence order, or left
    /// a family open on a shape the proven renderer drew:
    /// the descriptor alone does not settle this shape, and
    /// it counts as neither agreement nor difference.
    UndecidedByExtraction,
}

/// One reported difference, by shape, with both families
/// named (`None` is the side that drew).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Difference {
    pub shape: String,
    pub proven: Option<IneligibleReason>,
    pub refounded: Option<IneligibleReason>,
}

/// The running gate tally: shapes compared, agreements,
/// each difference by shape, pixel differences, and the
/// refusal counts each side accumulated scene by scene in
/// the refusal contract's own slots.
#[derive(Debug, Default)]
pub struct DualRunReport {
    shapes: usize,
    agreements: usize,
    precedence_differences: Vec<Difference>,
    eligibility_differences: Vec<Difference>,
    undecided: Vec<Difference>,
    pixel_shapes: usize,
    differing_pixels: usize,
    differing_bytes: usize,
    proven_refusals: RefusalCounts,
    refounded_refusals: RefusalCounts,
}

impl DualRunReport {
    pub fn new() -> Self {
        Self::default()
    }

    /// Record one shape: the proven side's refusing family
    /// (`None` where it drew) against the foundation's
    /// verdict on the shape's facts. Counts each side's
    /// refusal under its own family, so a precedence
    /// difference shows in both tallies, not neither.
    pub fn record_verdict(
        &mut self,
        shape: &str,
        facts: &SceneFacts,
        proven: Option<IneligibleReason>,
    ) -> Agreement {
        self.shapes += 1;
        let refounded = judge_final(facts).reason();
        if let Some(reason) = proven {
            record_refusal(&mut self.proven_refusals, reason);
        }
        if let Some(reason) = refounded {
            record_refusal(&mut self.refounded_refusals, reason);
        }
        let agreement = match (proven, refounded) {
            (a, b) if a == b => Agreement::Agree,
            (Some(_), Some(_)) => Agreement::PrecedenceDifference,
            _ => Agreement::EligibilityDifference,
        };
        match agreement {
            Agreement::Agree => self.agreements += 1,
            Agreement::PrecedenceDifference => self.precedence_differences.push(Difference {
                shape: shape.to_string(),
                proven,
                refounded,
            }),
            Agreement::EligibilityDifference => self.eligibility_differences.push(Difference {
                shape: shape.to_string(),
                proven,
                refounded,
            }),
            Agreement::UndecidedByExtraction => {
                unreachable!("hand-spelled facts decide every family")
            }
        }
        agreement
    }

    /// Record one shape judged from extracted facts: the
    /// proven side's refusing family against the verdict
    /// on the facts extraction proved, with the families
    /// it left undecided deciding the classification where
    /// the descriptor alone cannot settle the shape. An
    /// undecided shape is named in the undecided list with
    /// both families, never folded into agreement.
    pub fn record_extracted(
        &mut self,
        shape: &str,
        extracted: &ExtractedFacts,
        proven: Option<IneligibleReason>,
    ) -> Agreement {
        self.shapes += 1;
        let refounded = extracted.reason();
        if let Some(reason) = proven {
            record_refusal(&mut self.proven_refusals, reason);
        }
        if let Some(reason) = refounded {
            record_refusal(&mut self.refounded_refusals, reason);
        }
        let agreement = match (proven, refounded) {
            (a, b) if a == b => {
                if a.is_none() && !extracted.undecided.is_empty() {
                    Agreement::UndecidedByExtraction
                } else {
                    Agreement::Agree
                }
            }
            (Some(proven_family), Some(_))
                if extracted
                    .undecided
                    .rank_of(proven_family)
                    .is_some_and(|rank| {
                        rank < extracted.verdict.as_ref().map_or(u32::MAX, |v| v.rank)
                    }) =>
            {
                Agreement::UndecidedByExtraction
            }
            (Some(_), Some(_)) => Agreement::PrecedenceDifference,
            (Some(proven_family), None) if extracted.undecided.contains(proven_family) => {
                Agreement::UndecidedByExtraction
            }
            _ => Agreement::EligibilityDifference,
        };
        match agreement {
            Agreement::Agree => self.agreements += 1,
            Agreement::PrecedenceDifference => self.precedence_differences.push(Difference {
                shape: shape.to_string(),
                proven,
                refounded,
            }),
            Agreement::EligibilityDifference => self.eligibility_differences.push(Difference {
                shape: shape.to_string(),
                proven,
                refounded,
            }),
            Agreement::UndecidedByExtraction => self.undecided.push(Difference {
                shape: shape.to_string(),
                proven,
                refounded,
            }),
        }
        agreement
    }

    /// Record one pixel shape's exact comparison and answer
    /// the difference, so the caller can name the first
    /// differing pixel in its failure.
    pub fn record_pixels(
        &mut self,
        width: u32,
        height: u32,
        proven: &[u8],
        refounded: &[u8],
    ) -> PixelDiff {
        let diff = compare_pixels(width, height, proven, refounded);
        self.pixel_shapes += 1;
        self.differing_pixels += diff.differing_pixels;
        self.differing_bytes += diff.differing_bytes;
        diff
    }

    pub fn shapes(&self) -> usize {
        self.shapes
    }

    pub fn agreements(&self) -> usize {
        self.agreements
    }

    pub fn precedence_differences(&self) -> &[Difference] {
        &self.precedence_differences
    }

    pub fn eligibility_differences(&self) -> &[Difference] {
        &self.eligibility_differences
    }

    /// Shapes extraction could not decide, by shape, with
    /// both families named (`None` is the side that drew,
    /// or extraction proving no fact).
    pub fn undecided(&self) -> &[Difference] {
        &self.undecided
    }

    pub fn pixel_shapes(&self) -> usize {
        self.pixel_shapes
    }

    pub fn differing_pixels(&self) -> usize {
        self.differing_pixels
    }

    pub fn differing_bytes(&self) -> usize {
        self.differing_bytes
    }

    /// Refusals one side accumulated under one family.
    pub fn proven_refusal_count(&self, reason: IneligibleReason) -> u64 {
        self.proven_refusals[reason.index()]
    }

    pub fn refounded_refusal_count(&self, reason: IneligibleReason) -> u64 {
        self.refounded_refusals[reason.index()]
    }

    /// Whether the two sides' refusal counts match slot by
    /// slot. A precedence difference breaks this even where
    /// the totals agree, which is the point of counting by
    /// family.
    pub fn refusal_counts_match(&self) -> bool {
        self.proven_refusals == self.refounded_refusals
    }

    /// The structured summary line a gate run logs: shapes,
    /// agreements, each difference class counted, pixel
    /// differences, and both sides' refusal counts by
    /// family name. Differences themselves are named by
    /// [`Self::precedence_differences`] and
    /// [`Self::eligibility_differences`], never only counted.
    pub fn summary(&self) -> String {
        format!(
            "dual-run: shapes={} agree={} precedence_differences={} \
             eligibility_differences={} undecided={} pixel_shapes={} \
             differing_pixels={} differing_bytes={} proven_refusals={} \
             refounded_refusals={}",
            self.shapes,
            self.agreements,
            self.precedence_differences.len(),
            self.eligibility_differences.len(),
            self.undecided.len(),
            self.pixel_shapes,
            self.differing_pixels,
            self.differing_bytes,
            refusal_counts(&self.proven_refusals),
            refusal_counts(&self.refounded_refusals),
        )
    }
}

/// The foundation's verdict as a refusing family (`None`
/// where the shape is eligible), the same spelling
/// [`DualRunReport::record_verdict`] takes for the proven
/// side.
pub fn refounded_reason(facts: &SceneFacts) -> Option<IneligibleReason> {
    match judge_final(facts) {
        Verdict::Eligible => None,
        Verdict::Refused { reason, .. } => Some(reason),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pixel_compare_is_exact_and_names_the_first_difference() {
        let picture: Vec<u8> = (0..8 * 4 * 4).map(|i| i as u8).collect();
        assert!(compare_pixels(8, 4, &picture, &picture).agrees());

        let mut mutated = picture.clone();
        mutated[(2 * 8 + 3) * 4 + 1] ^= 0xff;
        mutated[(3 * 8 + 7) * 4] ^= 0xff;
        mutated[(3 * 8 + 7) * 4 + 3] ^= 0xff;
        let diff = compare_pixels(8, 4, &picture, &mutated);
        assert_eq!(diff.differing_pixels, 2);
        assert_eq!(diff.differing_bytes, 3);
        let first = diff.first.expect("first difference");
        assert_eq!((first.x, first.y), (3, 2));
        assert_eq!(first.proven[1], picture[(2 * 8 + 3) * 4 + 1]);
        assert_eq!(first.refounded[1], mutated[(2 * 8 + 3) * 4 + 1]);

        // A short picture differs in every missing pixel,
        // and trailing bytes are counted, not ignored.
        let short = compare_pixels(8, 4, &picture, &picture[..16]);
        assert!(short.differing_pixels > 0 && !short.agrees());
        let mut long = picture.clone();
        long.extend_from_slice(&[1, 2, 3, 4]);
        let extra = compare_pixels(8, 4, &picture, &long);
        assert_eq!(extra.differing_bytes, 4);
        assert!(!extra.agrees());
    }

    #[test]
    fn the_report_separates_precedence_from_eligibility_and_counts_both_sides() {
        let mut report = DualRunReport::new();
        let clean = SceneFacts::default();
        assert_eq!(
            report.record_verdict("clean", &clean, None),
            Agreement::Agree
        );

        let texture = SceneFacts {
            texture: Some(0x44),
            ..SceneFacts::default()
        };
        assert_eq!(
            report.record_verdict("texture", &texture, Some(IneligibleReason::Texture)),
            Agreement::Agree
        );

        // Both refuse, different families: precedence, and
        // each side's count lands in its own slot. The
        // blend equation site stands after the link in the
        // proven renderer where the cull site stands before
        // it, so this shape names the multi-site residual.
        let two_facts = SceneFacts {
            blend_state: Some(11),
            link_failed: Some(64),
            ..SceneFacts::default()
        };
        assert_eq!(
            report.record_verdict(
                "link failed and blend state",
                &two_facts,
                Some(IneligibleReason::LinkFailed)
            ),
            Agreement::PrecedenceDifference
        );
        assert_eq!(
            report.precedence_differences(),
            [Difference {
                shape: "link failed and blend state".to_string(),
                proven: Some(IneligibleReason::LinkFailed),
                refounded: Some(IneligibleReason::BlendState),
            }]
        );
        assert_eq!(report.proven_refusal_count(IneligibleReason::LinkFailed), 1);
        assert_eq!(
            report.refounded_refusal_count(IneligibleReason::BlendState),
            1
        );
        assert!(!report.refusal_counts_match());

        // One side draws, the other refuses: eligibility,
        // tallied apart from precedence.
        assert_eq!(
            report.record_verdict(
                "clean but proven refused",
                &clean,
                Some(IneligibleReason::Texture)
            ),
            Agreement::EligibilityDifference
        );
        assert_eq!(report.eligibility_differences().len(), 1);
        assert_eq!(report.shapes(), 4);
        assert_eq!(report.agreements(), 2);

        let summary = report.summary();
        assert!(summary.contains("shapes=4"), "{summary}");
        assert!(summary.contains("precedence_differences=1"), "{summary}");
        assert!(summary.contains("eligibility_differences=1"), "{summary}");
        assert!(summary.contains("undecided=0"), "{summary}");
        assert!(summary.contains("texture:2"), "{summary}");
    }

    #[test]
    fn extracted_shapes_separate_undecided_from_difference() {
        use super::super::facts::{ExtractionContext, extract};
        use crate::vulkan::oracle_fixtures::{draw, scene};

        let context = ExtractionContext {
            single_scene: true,
            ..ExtractionContext::default()
        };
        let clean = extract(&scene(vec![draw([1.0, 0.0, 0.0, 1.0])]), &context);
        let mut report = DualRunReport::new();
        // Proven drew, extraction proved no fact but left
        // the resource remainder open where no device
        // stands stated: undecided, not agreement.
        assert_eq!(
            report.record_extracted("clean", &clean, None),
            Agreement::UndecidedByExtraction
        );
        // Proven refused under a family extraction left
        // undecided: undecided, named with both sides.
        assert_eq!(
            report.record_extracted(
                "clean resource",
                &clean,
                Some(IneligibleReason::ResourceLimit)
            ),
            Agreement::UndecidedByExtraction
        );
        // Proven refused under a family extraction claims
        // to decide and proved absent: eligibility.
        assert_eq!(
            report.record_extracted("clean primitive", &clean, Some(IneligibleReason::Primitive)),
            Agreement::EligibilityDifference
        );
        assert_eq!(report.undecided().len(), 2);
        assert_eq!(report.agreements(), 0);
        assert_eq!(
            report.undecided()[1],
            Difference {
                shape: "clean resource".to_string(),
                proven: Some(IneligibleReason::ResourceLimit),
                refounded: None,
            }
        );
        assert!(
            report.summary().contains("undecided=2"),
            "{}",
            report.summary()
        );
    }

    #[test]
    fn remaining_names_what_the_gate_cannot_see_yet() {
        // The honesty list is part of the gate: an empty or
        // vague list would let a zero tally claim the whole
        // renderer. Every entry names a concrete gap.
        assert!(REMAINING.len() >= 8);
        assert!(REMAINING.iter().all(|entry| entry.len() > 20));
        assert!(
            REMAINING
                .iter()
                .any(|entry| entry.contains("extraction undecided"))
        );
    }

    /// Speed shape, run explicitly. Synthetic: the exact
    /// pixel scan over one 960x544 picture and verdict
    /// recording over spelled facts, on this host only. It
    /// prices the harness, not either renderer: there
    /// is no old-against-new renderer speed in it, and
    /// this bench must not be read as one; the guest
    /// workload bench prices the renderers.
    #[test]
    #[ignore = "bench: run with --ignored"]
    fn bench_harness_compare_and_record_synthetic() {
        let (width, height) = (960u32, 544u32);
        let proven = vec![0x5au8; (width * height * 4) as usize];
        let mut refounded = proven.clone();
        refounded[12345] ^= 0xff;
        let rounds = 40;
        let start = std::time::Instant::now();
        let mut differing = 0usize;
        for _ in 0..rounds {
            differing += compare_pixels(width, height, &proven, &refounded).differing_pixels;
        }
        let compare_elapsed = start.elapsed();
        assert_eq!(differing, rounds);

        let facts = SceneFacts {
            texture: Some(0x44),
            ..SceneFacts::default()
        };
        let mut report = DualRunReport::new();
        let start = std::time::Instant::now();
        for _ in 0..100_000 {
            report.record_verdict("bench", &facts, Some(IneligibleReason::Texture));
        }
        eprintln!(
            "dual-run harness (synthetic): pixel compare 960x544 x{rounds} {compare_elapsed:?}, \
             verdict record x100000 {:?}",
            start.elapsed()
        );
        assert_eq!(report.agreements(), 100_000);
    }
}

#[cfg(test)]
#[path = "dual_run_shapes_test.rs"]
mod shapes_test;

#[cfg(test)]
#[path = "dual_run_device_test.rs"]
mod device_test;
