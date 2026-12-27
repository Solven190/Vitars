//! Oracle tests for the scene pass gates, moved
//! whole from the old scene gates file: each denying
//! fact pinned, and each cheap denial proven never
//! to reach the scan or query behind it. The plan
//! refusal plumbing beside the gates is pinned here
//! too: every source a planning refusal can arrive
//! from, spelled as the one error planning answers.

use ash::vk;

use super::VulkanError;
use super::pipeline_cache::PipelineError;
use super::refusal::IneligibleReason;
use super::scene_gates::{
    AdoptColourGate, ColourRequired, DepthUnusedGate, DestInputGate, PlanError, ScaleGate,
    ScaleGateFacts, SelfWindowGate,
};
use super::translate::ColourKind;

#[test]
fn plan_error_spells_each_refusal_source_once() {
    // A bare reason is the scene's refusal, unchanged.
    assert!(matches!(
        PlanError::from(IneligibleReason::TargetMsaa),
        PlanError::Ineligible(IneligibleReason::TargetMsaa)
    ));
    // A pipeline refusal is that same refusal, never a
    // Vulkan failure the caller would misread.
    assert!(matches!(
        PlanError::from(PipelineError::Refused(IneligibleReason::DiagnosticKnob)),
        PlanError::Ineligible(IneligibleReason::DiagnosticKnob)
    ));
    // A Vulkan failure, direct or through the pipeline
    // cache, stays a failure and never a refusal family.
    assert!(matches!(
        PlanError::from(VulkanError::InvalidExtent),
        PlanError::Vulkan(VulkanError::InvalidExtent)
    ));
    assert!(matches!(
        PlanError::from(PipelineError::Vulkan(VulkanError::InvalidExtent)),
        PlanError::Vulkan(VulkanError::InvalidExtent)
    ));
}

fn depth_gate() -> DepthUnusedGate {
    DepthUnusedGate {
        depth_only: false,
        stencil_needed: false,
        depth_load: false,
        depth_store: false,
        depth_sample_store: false,
    }
}

#[test]
fn depth_unused_allows_only_with_no_reader() {
    assert!(depth_gate().allows(|| false));
    assert!(!depth_gate().allows(|| true));
    for deny in [
        DepthUnusedGate {
            depth_only: true,
            ..depth_gate()
        },
        DepthUnusedGate {
            stencil_needed: true,
            ..depth_gate()
        },
        DepthUnusedGate {
            depth_load: true,
            ..depth_gate()
        },
        DepthUnusedGate {
            depth_store: true,
            ..depth_gate()
        },
        DepthUnusedGate {
            depth_sample_store: true,
            ..depth_gate()
        },
    ] {
        // A cheap denial never scans the draws.
        assert!(!deny.allows(|| panic!("draw scan reached")));
    }
}

fn scale_gate() -> ScaleGate {
    ScaleGate {
        depth_only: false,
        requested: true,
        draws_anything: true,
        samples: 1,
        raw: false,
        byte_colour: true,
        self_window: false,
        depth_handoff: false,
        extent_fits: true,
        seed_blits: true,
        seed_decodes: false,
    }
}

#[test]
fn scale_allows_only_the_provable_shape() {
    assert!(scale_gate().allows(|| (false, false)));
    assert!(!scale_gate().allows(|| (true, false)));
    assert!(!scale_gate().allows(|| (false, true)));
    for deny in [
        ScaleGate {
            depth_only: true,
            ..scale_gate()
        },
        ScaleGate {
            requested: false,
            ..scale_gate()
        },
        ScaleGate {
            draws_anything: false,
            ..scale_gate()
        },
        ScaleGate {
            samples: 4,
            ..scale_gate()
        },
        ScaleGate {
            raw: true,
            ..scale_gate()
        },
        ScaleGate {
            byte_colour: false,
            ..scale_gate()
        },
        ScaleGate {
            self_window: true,
            ..scale_gate()
        },
        ScaleGate {
            depth_handoff: true,
            ..scale_gate()
        },
    ] {
        // A cheap denial never scans the fragment programs.
        assert!(!deny.allows(|| panic!("fragment scan reached")));
    }
    for deny in [
        ScaleGate {
            extent_fits: false,
            ..scale_gate()
        },
        ScaleGate {
            seed_blits: false,
            ..scale_gate()
        },
        ScaleGate {
            seed_decodes: true,
            ..scale_gate()
        },
    ] {
        assert!(!deny.allows(|| (false, false)));
    }
}

fn scale_facts() -> ScaleGateFacts {
    ScaleGateFacts {
        depth_only: false,
        requested_scale: 2,
        draws_anything: true,
        samples: 1,
        raw: false,
        colour: ColourKind::Unorm8,
        self_window: false,
        depth_load: false,
        depth_store: false,
        depth_sample_store: false,
        width: 960,
        height: 544,
        colour_features: vk::FormatFeatureFlags::empty(),
        gpu_seed: false,
        decode_seed: false,
    }
}

#[test]
fn scale_gate_assembly_spells_every_derivation() {
    // The provable shape assembled whole: the
    // device extent is asked at the doubled shape,
    // and no GPU seed needs no blit feature.
    let gate = ScaleGate::assemble(scale_facts(), |width, height| {
        assert_eq!((width, height), (1920, 1088));
        true
    });
    assert!(gate.requested && gate.byte_colour && !gate.depth_handoff);
    assert!(gate.extent_fits && gate.seed_blits && !gate.seed_decodes);
    assert!(gate.allows(|| (false, false)));
    // Only a scale past native is the request.
    for (scale, requested) in [(0, false), (1, false), (2, true), (3, true)] {
        let gate = ScaleGate::assemble(
            ScaleGateFacts {
                requested_scale: scale,
                ..scale_facts()
            },
            |_, _| true,
        );
        assert_eq!(gate.requested, requested, "scale {scale}");
    }
    // Only the byte colour kinds box-resolve exact.
    for (colour, byte) in [
        (ColourKind::Unorm8, true),
        (ColourKind::Srgb8, true),
        (ColourKind::Float16, false),
        (ColourKind::Raw64, false),
    ] {
        let gate = ScaleGate::assemble(
            ScaleGateFacts {
                colour,
                ..scale_facts()
            },
            |_, _| true,
        );
        assert_eq!(gate.byte_colour, byte, "{colour:?}");
    }
    // A depth load, a store and a sampled
    // retention are each the hand-off alone.
    for facts in [
        ScaleGateFacts {
            depth_load: true,
            ..scale_facts()
        },
        ScaleGateFacts {
            depth_store: true,
            ..scale_facts()
        },
        ScaleGateFacts {
            depth_sample_store: true,
            ..scale_facts()
        },
    ] {
        assert!(ScaleGate::assemble(facts, |_, _| true).depth_handoff);
    }
    // The doubled extent at the surface cap fits
    // where the device carries it, and past the
    // cap on either axis the device is never asked.
    let cap = vitars_platform::gpu::MAX_SURFACE_EXTENT;
    let gate = ScaleGate::assemble(
        ScaleGateFacts {
            width: cap / 2,
            height: cap / 2,
            ..scale_facts()
        },
        |width, height| {
            assert_eq!((width, height), (cap, cap));
            true
        },
    );
    assert!(gate.extent_fits);
    for facts in [
        ScaleGateFacts {
            width: cap / 2 + 1,
            ..scale_facts()
        },
        ScaleGateFacts {
            height: cap / 2 + 1,
            ..scale_facts()
        },
    ] {
        let gate = ScaleGate::assemble(facts, |_, _| panic!("device extent reached"));
        assert!(!gate.extent_fits);
    }
    let gate = ScaleGate::assemble(scale_facts(), |_, _| false);
    assert!(!gate.extent_fits);
    // A GPU seed blits only where the format
    // blits both ways; a decode seed decodes
    // whatever the blit facts say.
    for (features, blits) in [
        (vk::FormatFeatureFlags::empty(), false),
        (vk::FormatFeatureFlags::BLIT_SRC, false),
        (vk::FormatFeatureFlags::BLIT_DST, false),
        (
            vk::FormatFeatureFlags::BLIT_SRC | vk::FormatFeatureFlags::BLIT_DST,
            true,
        ),
    ] {
        let gate = ScaleGate::assemble(
            ScaleGateFacts {
                colour_features: features,
                gpu_seed: true,
                ..scale_facts()
            },
            |_, _| true,
        );
        assert_eq!(gate.seed_blits, blits, "{features:?}");
        assert!(!gate.seed_decodes);
    }
    let gate = ScaleGate::assemble(
        ScaleGateFacts {
            decode_seed: true,
            ..scale_facts()
        },
        |_, _| true,
    );
    assert!(gate.seed_decodes && gate.seed_blits);
}

fn dest_gate() -> DestInputGate {
    DestInputGate {
        depth_only: false,
        samples: 1,
        raw_colour: false,
        per_stage_input_attachments: 1,
        set_input_attachments: 1,
    }
}

#[test]
fn dest_input_allows_only_the_servable_shape() {
    assert!(dest_gate().allows(|| true, || true, || true));
    // The knob, the format and the reader each deny
    // whole, and a denial never reaches the next seam.
    assert!(!dest_gate().allows(
        || false,
        || panic!("format query reached"),
        || panic!("reader scan reached")
    ));
    assert!(!dest_gate().allows(|| true, || false, || panic!("reader scan reached")));
    assert!(!dest_gate().allows(|| true, || true, || false));
    // A depth-only pass never reads the knob.
    assert!(!DestInputGate {
        depth_only: true,
        ..dest_gate()
    }
    .allows(
        || panic!("knob read reached"),
        || panic!("format query reached"),
        || panic!("reader scan reached")
    ));
    for deny in [
        DestInputGate {
            samples: 4,
            ..dest_gate()
        },
        DestInputGate {
            raw_colour: true,
            ..dest_gate()
        },
    ] {
        // Neither shape queries the device format.
        assert!(!deny.allows(|| true, || panic!("format query reached"), || {
            panic!("reader scan reached")
        }));
    }
    for deny in [
        DestInputGate {
            per_stage_input_attachments: 0,
            ..dest_gate()
        },
        DestInputGate {
            set_input_attachments: 0,
            ..dest_gate()
        },
    ] {
        // A device binding no input attachment never
        // scans the draws for a reader.
        assert!(!deny.allows(|| true, || true, || panic!("reader scan reached")));
    }
}

fn adopt_gate() -> AdoptColourGate {
    AdoptColourGate {
        depth_only: false,
        requested: true,
        scale: 1,
        self_window: false,
        samples: 1,
        retain_colour: true,
    }
}

#[test]
fn adopt_colour_allows_only_the_unbound_load() {
    assert!(adopt_gate().allows(|| true));
    assert!(!adopt_gate().allows(|| false));
    for deny in [
        AdoptColourGate {
            depth_only: true,
            ..adopt_gate()
        },
        AdoptColourGate {
            requested: false,
            ..adopt_gate()
        },
        AdoptColourGate {
            scale: 2,
            ..adopt_gate()
        },
        AdoptColourGate {
            self_window: true,
            ..adopt_gate()
        },
        AdoptColourGate {
            samples: 4,
            ..adopt_gate()
        },
        AdoptColourGate {
            retain_colour: false,
            ..adopt_gate()
        },
    ] {
        // A cheap denial never scans the direct binds.
        assert!(!deny.allows(|| panic!("bind scan reached")));
    }
}

#[test]
fn self_window_allows_only_the_single_sample_colour_pass() {
    let gate = || SelfWindowGate {
        depth_only: false,
        samples: 1,
    };
    assert!(gate().allows(|| true));
    assert!(!gate().allows(|| false));
    for deny in [
        SelfWindowGate {
            depth_only: true,
            ..gate()
        },
        SelfWindowGate {
            samples: 4,
            ..gate()
        },
    ] {
        // A cheap denial never scans the bound textures.
        assert!(!deny.allows(|| panic!("texture scan reached")));
    }
}

fn colour_required() -> ColourRequired {
    ColourRequired {
        raw_colour: false,
        loads: false,
        samples: 1,
        self_window: false,
    }
}

#[test]
fn colour_required_names_each_feature_fact() {
    use vk::FormatFeatureFlags as F;
    // A clearing single-sample pass attaches, blends
    // and reads back, and nothing more.
    assert_eq!(
        colour_required().flags(),
        F::COLOR_ATTACHMENT | F::TRANSFER_SRC | F::COLOR_ATTACHMENT_BLEND
    );
    // Raw64 words never blend.
    assert_eq!(
        ColourRequired {
            raw_colour: true,
            ..colour_required()
        }
        .flags(),
        F::COLOR_ATTACHMENT | F::TRANSFER_SRC
    );
    // A single-sample load takes the seeding copy;
    // a multisampled load also samples as its seed.
    assert_eq!(
        ColourRequired {
            loads: true,
            ..colour_required()
        }
        .flags(),
        F::COLOR_ATTACHMENT
            | F::TRANSFER_SRC
            | F::COLOR_ATTACHMENT_BLEND
            | F::TRANSFER_DST
    );
    assert_eq!(
        ColourRequired {
            loads: true,
            samples: 4,
            ..colour_required()
        }
        .flags(),
        F::COLOR_ATTACHMENT
            | F::TRANSFER_SRC
            | F::COLOR_ATTACHMENT_BLEND
            | F::TRANSFER_DST
            | F::SAMPLED_IMAGE
    );
    // Multisampling alone, clearing, samples nothing.
    assert_eq!(
        ColourRequired {
            samples: 4,
            ..colour_required()
        }
        .flags(),
        colour_required().flags()
    );
    // A self window samples the attachment it
    // converts out of, load or clear.
    assert_eq!(
        ColourRequired {
            self_window: true,
            ..colour_required()
        }
        .flags(),
        colour_required().flags() | F::SAMPLED_IMAGE
    );
}
