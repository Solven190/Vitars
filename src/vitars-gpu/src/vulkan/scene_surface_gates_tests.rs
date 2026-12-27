//! Oracle tests for the scene surface gates, moved
//! whole from the old scene gates file: each denying
//! fact pinned, each device query proven unreached
//! where a cheap fact already refuses, and the
//! assembly derivations spelled slot by slot.

use ash::vk;

use super::scene_surface_gates::{
    DepthHandoffGate, DepthSampleStoreGate, MsaaFramebufferGate, RawExpand, RawExpandGate,
    RawSeedGate, SampleCount, SampleCountGate, SceneLimitsGate,
};
use super::translate::ColourKind;

fn expand_gate() -> RawExpandGate {
    RawExpandGate {
        raw: true,
        retain_colour: true,
        sampled_feature: true,
    }
}

#[test]
fn raw_expand_refuses_only_a_retained_grid_it_cannot_sample() {
    assert_eq!(expand_gate().verdict(|| true), RawExpand::Expand);
    // Either device fact alone refuses whole: the
    // count query runs even where the format never
    // samples, as the planner ordered it.
    assert_eq!(expand_gate().verdict(|| false), RawExpand::Refuse);
    assert_eq!(
        RawExpandGate {
            sampled_feature: false,
            ..expand_gate()
        }
        .verdict(|| true),
        RawExpand::Refuse
    );
    assert_eq!(
        RawExpandGate {
            sampled_feature: false,
            ..expand_gate()
        }
        .verdict(|| false),
        RawExpand::Refuse
    );
    for skip in [
        RawExpandGate {
            raw: false,
            ..expand_gate()
        },
        RawExpandGate {
            retain_colour: false,
            ..expand_gate()
        },
    ] {
        // A pass keeping no grid never queries the
        // device, whatever its format samples.
        assert_eq!(
            skip.verdict(|| panic!("sample count query reached")),
            RawExpand::Skip
        );
    }
}

fn seed_gate() -> RawSeedGate {
    RawSeedGate {
        raw: true,
        loads: true,
    }
}

#[test]
fn raw_seed_refuses_only_a_load_it_cannot_shade_per_sample() {
    assert!(seed_gate().refuses(|| false));
    assert!(!seed_gate().refuses(|| true));
    for allow in [
        RawSeedGate {
            raw: false,
            ..seed_gate()
        },
        RawSeedGate {
            loads: false,
            ..seed_gate()
        },
    ] {
        // A clear, and a pass that is not raw, never
        // ask how the device shades.
        assert!(!allow.refuses(|| panic!("shading query reached")));
    }
}

fn sample_store_gate() -> DepthSampleStoreGate {
    DepthSampleStoreGate {
        retain_depth_sample: true,
        guest_store: false,
        depth_named: true,
    }
}

#[test]
fn depth_sample_store_retains_only_an_unstored_named_surface() {
    assert!(sample_store_gate().allows());
    for deny in [
        DepthSampleStoreGate {
            retain_depth_sample: false,
            ..sample_store_gate()
        },
        DepthSampleStoreGate {
            guest_store: true,
            ..sample_store_gate()
        },
        DepthSampleStoreGate {
            depth_named: false,
            ..sample_store_gate()
        },
    ] {
        assert!(!deny.allows());
    }
}

fn handoff_gate() -> DepthHandoffGate {
    DepthHandoffGate {
        samples: 4,
        depth_store: true,
        depth_load: false,
        depth_sample_store: false,
    }
}

#[test]
fn depth_handoff_refuses_only_a_transfer_it_cannot_serve() {
    use vk::FormatFeatureFlags as F;
    // Each hand-off arm alone copies through the
    // format, so each alone refuses both ways.
    for gate in [
        handoff_gate(),
        DepthHandoffGate {
            depth_store: false,
            depth_load: true,
            ..handoff_gate()
        },
        DepthHandoffGate {
            depth_store: false,
            depth_sample_store: true,
            ..handoff_gate()
        },
    ] {
        assert!(gate.refuses_msaa_transfer(|| false));
        assert!(!gate.refuses_msaa_transfer(|| true));
        // Either transfer direction missing refuses;
        // both together serve, extra features aside.
        assert!(gate.refuses_transfer_features(F::empty()));
        assert!(gate.refuses_transfer_features(F::TRANSFER_SRC));
        assert!(gate.refuses_transfer_features(F::TRANSFER_DST));
        assert!(!gate.refuses_transfer_features(F::TRANSFER_SRC | F::TRANSFER_DST));
        assert!(!gate
            .refuses_transfer_features(F::TRANSFER_SRC | F::TRANSFER_DST | F::SAMPLED_IMAGE));
    }
    // No hand-off copies nothing, whatever the
    // device carries, and never queries its counts.
    let none = DepthHandoffGate {
        depth_store: false,
        ..handoff_gate()
    };
    assert!(!none.refuses_msaa_transfer(|| panic!("sample count query reached")));
    assert!(!none.refuses_transfer_features(F::empty()));
    // A single-sample hand-off needs no per-sample
    // transfer count and never queries one, but its
    // copy still needs the transfer features.
    let single = DepthHandoffGate {
        samples: 1,
        ..handoff_gate()
    };
    assert!(!single.refuses_msaa_transfer(|| panic!("sample count query reached")));
    assert!(single.refuses_transfer_features(F::TRANSFER_SRC));
    assert!(!single.refuses_transfer_features(F::TRANSFER_SRC | F::TRANSFER_DST));
}

fn framebuffer_gate() -> MsaaFramebufferGate {
    use vk::SampleCountFlags as S;
    MsaaFramebufferGate {
        samples: 4,
        sample_flag: S::TYPE_4,
        framebuffer_colour: S::TYPE_1 | S::TYPE_2 | S::TYPE_4,
        framebuffer_depth: S::TYPE_1 | S::TYPE_2 | S::TYPE_4,
        framebuffer_stencil: S::TYPE_1 | S::TYPE_2 | S::TYPE_4,
        has_stencil: true,
    }
}

#[test]
fn msaa_framebuffer_refuses_only_a_count_it_cannot_attach() {
    use vk::SampleCountFlags as S;
    // The guest count alone, or among others, serves
    // every attachment kind.
    assert!(!framebuffer_gate().refuses(|| Some(S::TYPE_4)));
    assert!(!framebuffer_gate().refuses(|| Some(S::TYPE_1 | S::TYPE_2 | S::TYPE_4)));
    // A colour format the device cannot attach at
    // all, or only at another count, refuses whole:
    // the count is exact, never at-least.
    assert!(framebuffer_gate().refuses(|| None));
    assert!(framebuffer_gate().refuses(|| Some(S::empty())));
    assert!(framebuffer_gate().refuses(|| Some(S::TYPE_1 | S::TYPE_2)));
    // Each framebuffer limit missing the count
    // refuses on its own, stencil included where
    // the depth format carries a stencil plane.
    for deny in [
        MsaaFramebufferGate {
            framebuffer_colour: S::TYPE_1 | S::TYPE_2,
            ..framebuffer_gate()
        },
        MsaaFramebufferGate {
            framebuffer_depth: S::TYPE_1 | S::TYPE_2,
            ..framebuffer_gate()
        },
        MsaaFramebufferGate {
            framebuffer_stencil: S::TYPE_1 | S::TYPE_2,
            ..framebuffer_gate()
        },
    ] {
        // The colour query still runs first, as the
        // planner ordered it, even where a limit
        // already denies the count.
        let queried = std::cell::Cell::new(false);
        assert!(deny.refuses(|| {
            queried.set(true);
            Some(S::TYPE_4)
        }));
        assert!(queried.get());
    }
    // No stencil plane, no stencil limit to carry:
    // the same missing stencil count serves.
    assert!(!MsaaFramebufferGate {
        framebuffer_stencil: S::TYPE_1 | S::TYPE_2,
        has_stencil: false,
        ..framebuffer_gate()
    }
    .refuses(|| Some(S::TYPE_4)));
    // A two-sample guest count is its own flag, not
    // served by a four-sample promise.
    let two = || MsaaFramebufferGate {
        samples: 2,
        sample_flag: S::TYPE_2,
        framebuffer_colour: S::TYPE_2,
        framebuffer_depth: S::TYPE_2,
        framebuffer_stencil: S::TYPE_2,
        ..framebuffer_gate()
    };
    assert!(!two().refuses(|| Some(S::TYPE_2)));
    assert!(two().refuses(|| Some(S::TYPE_4)));
    // A single-sample pass asks none of it and never
    // queries the colour format, whatever the
    // limits carry.
    assert!(!MsaaFramebufferGate {
        samples: 1,
        sample_flag: S::TYPE_1,
        framebuffer_colour: S::empty(),
        framebuffer_depth: S::empty(),
        framebuffer_stencil: S::empty(),
        ..framebuffer_gate()
    }
    .refuses(|| panic!("sample count query reached")));
}

fn sample_count_gate() -> SampleCountGate {
    SampleCountGate {
        draws_anything: true,
        depth_only: false,
        raw_colour: false,
    }
}

#[test]
fn sample_count_takes_the_guest_count_only_where_it_is_spelled() {
    // The guest count stands as decided, at one
    // sample or many; an unspellable guest state
    // refuses by its own name.
    assert_eq!(
        sample_count_gate().verdict(|| false, || Some(4)),
        SampleCount::Samples(4)
    );
    assert_eq!(
        sample_count_gate().verdict(|| false, || Some(1)),
        SampleCount::Samples(1)
    );
    assert_eq!(
        sample_count_gate().verdict(|| false, || None),
        SampleCount::RefuseTargetMsaa
    );
    // A diagnostic knob refuses a drawing scene
    // whole, before any guest count is decided.
    assert_eq!(
        sample_count_gate().verdict(|| true, || panic!("guest count reached")),
        SampleCount::RefuseDiagnostic
    );
    // A depth-only pass and a raw64 surface each
    // stay single-sample and never decide a guest
    // count, knob unset.
    for single in [
        SampleCountGate {
            depth_only: true,
            ..sample_count_gate()
        },
        SampleCountGate {
            raw_colour: true,
            ..sample_count_gate()
        },
    ] {
        assert_eq!(
            single.verdict(|| false, || panic!("guest count reached")),
            SampleCount::Samples(1)
        );
    }
    // The knob still refuses those drawing scenes:
    // it is judged before the single-sample facts.
    assert_eq!(
        SampleCountGate {
            depth_only: true,
            ..sample_count_gate()
        }
        .verdict(|| true, || panic!("guest count reached")),
        SampleCount::RefuseDiagnostic
    );
    // A scene that draws nothing is exactly its
    // clear: single-sample, no knob read, no guest
    // count decided, whatever its shape.
    assert_eq!(
        SampleCountGate {
            draws_anything: false,
            ..sample_count_gate()
        }
        .verdict(
            || panic!("diagnostic knob reached"),
            || panic!("guest count reached")
        ),
        SampleCount::Samples(1)
    );
}

#[test]
fn scene_limits_refuse_only_past_each_named_bound() {
    let gate = || SceneLimitsGate { extent_cap: 4096 };
    // The extent at the cap serves; an empty axis
    // or either axis one past it refuses.
    assert!(!gate().extent_refuses(1, 1));
    assert!(!gate().extent_refuses(4096, 4096));
    assert!(gate().extent_refuses(0, 544));
    assert!(gate().extent_refuses(960, 0));
    assert!(gate().extent_refuses(4097, 544));
    assert!(gate().extent_refuses(960, 4097));
    // The cap is the gate's fact, not a constant
    // spelled twice.
    let small = || SceneLimitsGate { extent_cap: 8 };
    assert!(!small().extent_refuses(8, 8));
    assert!(small().extent_refuses(9, 8));
    // The stored grid refuses past the cap on
    // either axis and serves at it; it carries no
    // empty-axis arm, as the planner spelled it.
    assert!(!gate().stored_extent_refuses(4096, 4096));
    assert!(gate().stored_extent_refuses(4097, 544));
    assert!(gate().stored_extent_refuses(960, 4097));
    assert!(!gate().stored_extent_refuses(0, 0));
    // The draw bound itself plans; one past it
    // refuses, and an empty scene never does.
    let bound = (u32::MAX / 4) as usize;
    assert!(!gate().draw_count_refuses(0));
    assert!(!gate().draw_count_refuses(bound));
    assert!(gate().draw_count_refuses(bound + 1));
    // Four bound sets serve set 3; fewer refuse.
    assert!(!gate().descriptor_sets_refuse(4));
    assert!(!gate().descriptor_sets_refuse(8));
    assert!(gate().descriptor_sets_refuse(3));
    assert!(gate().descriptor_sets_refuse(0));
}

#[test]
fn head_gate_assembly_spells_every_derivation() {
    use vk::SampleCountFlags as S;
    // The standing cap is the surface cap: at it
    // a scene serves, one past it refuses.
    let cap = vitars_platform::gpu::MAX_SURFACE_EXTENT;
    assert!(!SceneLimitsGate::standing().extent_refuses(cap, cap));
    assert!(SceneLimitsGate::standing().extent_refuses(cap + 1, cap));
    // Only the raw colour kind spells the
    // single-sample fact; every other kind takes
    // the guest count the setting decides.
    assert_eq!(
        SampleCountGate::assemble(true, false, ColourKind::Raw64)
            .verdict(|| false, || panic!("guest count reached")),
        SampleCount::Samples(1)
    );
    for colour in [ColourKind::Unorm8, ColourKind::Srgb8, ColourKind::Float16] {
        assert_eq!(
            SampleCountGate::assemble(true, false, colour).verdict(|| false, || Some(4)),
            SampleCount::Samples(4),
            "{colour:?}"
        );
    }
    // Each framebuffer limit lands in its own
    // slot, the count spells its own flag, and
    // only a stencil format names a stencil plane.
    let mut limits = vk::PhysicalDeviceLimits::default();
    limits.framebuffer_color_sample_counts = S::TYPE_2;
    limits.framebuffer_depth_sample_counts = S::TYPE_4;
    limits.framebuffer_stencil_sample_counts = S::TYPE_1 | S::TYPE_4;
    let gate = MsaaFramebufferGate::assemble(4, limits, vk::Format::D24_UNORM_S8_UINT);
    assert_eq!(gate.samples, 4);
    assert_eq!(gate.sample_flag, S::TYPE_4);
    assert_eq!(gate.framebuffer_colour, S::TYPE_2);
    assert_eq!(gate.framebuffer_depth, S::TYPE_4);
    assert_eq!(gate.framebuffer_stencil, S::TYPE_1 | S::TYPE_4);
    assert!(gate.has_stencil);
    let gate = MsaaFramebufferGate::assemble(2, limits, vk::Format::D32_SFLOAT);
    assert_eq!(gate.sample_flag, S::TYPE_2);
    assert!(!gate.has_stencil);
}
