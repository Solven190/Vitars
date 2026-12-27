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
//! What is comparable today, stated plainly. The refounded
//! recording is not wired to guest scenes yet: nothing
//! extracts [`SceneFacts`] from a guest descriptor, and no
//! guest shader, attribute, texture or state records through
//! the new lifecycle. So the first comparable shapes are the
//! ones both sides can spell now, and the harness is built
//! so each later wiring slice adds shapes without changing
//! the comparison:
//!
//! - verdict shapes: a guest descriptor the proven renderer
//!   judges whole, against the same shape's facts spelled by
//!   hand in the fixture and judged by
//!   [`eligibility::judge_final`]. This proves the refusal
//!   names and counting agree and measures where precedence
//!   does not; it does
//!   not prove fact extraction, because the fixture spells
//!   the facts the extractor will one day derive. The detail
//!   word is not compared either: the proven outcome carries
//!   only the family, so detail spelling stays unproven
//!   until an outcome carries it;
//! - pixel shapes: clear-only and one triangle, recorded
//!   through the new scene lifecycle on a real device and
//!   compared byte for byte against the proven renderer's
//!   picture of the equivalent guest scene.
//!
//! [`REMAINING`] names exactly what is not yet comparable.
//! No raw logged-descriptor files live in this repository,
//! so fixtures reuse the oracle scene spellings, which are
//! the descriptor shapes the proven renderer's own tests
//! pin; when a phone log names a new shape, it lands here
//! as a fixture with its facts spelled beside it.

use super::eligibility::{SceneFacts, Verdict, judge_final};
use crate::vulkan::refusal::{IneligibleReason, RefusalCounts, record_refusal, refusal_counts};

/// What dual-run cannot compare yet, named so the gate
/// never reads greener than it is. Each entry closes when
/// the wiring slice it names lands and its shapes join the
/// fixtures; until then a zero tally covers only the
/// shapes actually run.
pub const REMAINING: &[&str] = &[
    "fact extraction from a guest descriptor (fixtures spell facts by hand)",
    "refusal detail-word spelling (the proven outcome carries only the family)",
    "guest shader pipeline recording (link, clip fixup, SA uniforms)",
    "vertex attributes and index buffers through the new recording",
    "textures, samplers and cube maps through the new recording",
    "depth, stencil, blend and viewport state through the new recording",
    "MSAA targets and the MSAA grid through the new recording",
    "retained surfaces, chains and substitution through the new recording",
    "destination blend and guest-memory windows through the new recording",
    "the DepthLoad, StoreWindow, ClipFixup, Texture, StencilState, \
     DiagnosticKnob and ChainShape families as verdict shapes",
    "the orientation and viewport transform (the centred-triangle shape \
     spells the Y flip by hand)",
    "the full precedence pair matrix over 21 families (11 differences \
     measured and pinned, reordering waits for the whole order)",
    "speed old against new on guest scenes (no guest scene records yet)",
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
    /// Both refuse, under different families: the
    /// foundation's contract-order precedence and the proven
    /// renderer's distributed order name this shape
    /// differently. Reported, never hidden; the fix is
    /// reordering the foundation's list to the proven
    /// precedence, decided from these shapes.
    PrecedenceDifference,
    /// One side draws and the other refuses: the new
    /// renderer would refuse more, or less, than the proven
    /// one on this shape. The graver failure.
    EligibilityDifference,
}

/// One reported difference, by shape, with both families
/// named (`None` is the side that drew).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Difference {
    pub shape: &'static str,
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
        shape: &'static str,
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
                shape,
                proven,
                refounded,
            }),
            Agreement::EligibilityDifference => self.eligibility_differences.push(Difference {
                shape,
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
             eligibility_differences={} pixel_shapes={} differing_pixels={} \
             differing_bytes={} proven_refusals={} refounded_refusals={}",
            self.shapes,
            self.agreements,
            self.precedence_differences.len(),
            self.eligibility_differences.len(),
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
        // each side's count lands in its own slot.
        let two_facts = SceneFacts {
            primitive: Some(0x1800_0000),
            resource_limit: Some(1_000_000),
            ..SceneFacts::default()
        };
        assert_eq!(
            report.record_verdict(
                "primitive and resource limit",
                &two_facts,
                Some(IneligibleReason::ResourceLimit)
            ),
            Agreement::PrecedenceDifference
        );
        assert_eq!(
            report.precedence_differences(),
            [Difference {
                shape: "primitive and resource limit",
                proven: Some(IneligibleReason::ResourceLimit),
                refounded: Some(IneligibleReason::Primitive),
            }]
        );
        assert_eq!(
            report.proven_refusal_count(IneligibleReason::ResourceLimit),
            1
        );
        assert_eq!(
            report.refounded_refusal_count(IneligibleReason::Primitive),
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
        assert!(summary.contains("texture:2"), "{summary}");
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
                .any(|entry| entry.contains("fact extraction"))
        );
    }

    /// Speed shape, run explicitly. Synthetic: the exact
    /// pixel scan over one 960x544 picture and verdict
    /// recording over spelled facts, on this host only. It
    /// prices the harness, not either renderer: no guest
    /// scene records through the foundation yet, so there
    /// is no old-against-new renderer speed to measure, and
    /// this bench must not be read as one.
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
