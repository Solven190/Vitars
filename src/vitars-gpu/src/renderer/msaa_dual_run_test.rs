//! Dual-run multisample shapes, written from zero for
//! the refounded renderer: the same guest multisample
//! state through the proven judgements and through
//! `msaa`, comparing every count, grid, verdict,
//! attachment operation, writeback plan and encoded
//! byte exactly, and pixels on lavapipe where a shape
//! records. A difference here is a graphics
//! difference, never averaged away.

use std::cell::Cell;

use ash::vk;
use vitars_platform::gpu::RttTarget;
use vitars_platform::knobs::MsaaMode;

use super::*;
use crate::vulkan::oracle_fixtures::{draw, flip_knob, knob_read_lock, knob_write_lock, scene};
use crate::vulkan::scene_depth_plan::depth_convert_wgsl;
use crate::vulkan::scene_depth_store::{
    depth_guest_bytes, encode_guest_depth as proven_encode, stencil_guest_bytes,
};
use crate::vulkan::scene_draw_shape::depth_store_range as proven_store_range;
use crate::vulkan::scene_gates::ColourRequired;
use crate::vulkan::scene_msaa_raw::{
    expand_wgsl as proven_expand_wgsl, sample_offset as proven_offset,
};
use crate::vulkan::scene_pass_cache::pass_attachments;
use crate::vulkan::scene_plan_shape::{
    RawStored, raw_msaa, sample_scale, sample_scale_for_count, scene_samples, stored_extent,
    target_bytes,
};
use crate::vulkan::scene_plan_surface::{
    DepthPlane, DepthSampleSpec, depth_bytes, depth_key_samples,
};
use crate::vulkan::scene_retained_targets::depth_writeback_plan_mode;
use crate::vulkan::scene_surface_gates::{
    MsaaFramebufferGate, RawExpand, RawExpandGate, RawSeedGate, SampleCount, SampleCountGate,
    SceneLimitsGate,
};
use crate::vulkan::shader::wgsl_to_spirv;
use crate::vulkan::translate::{ColourKind as ProvenColour, sample_flags, target_sample_count};

fn proven_setting(setting: Setting) -> MsaaMode {
    match setting {
        Setting::Native => MsaaMode::Native,
        Setting::Off => MsaaMode::Off,
        Setting::Force2 => MsaaMode::Force2,
        Setting::Force4 => MsaaMode::Force4,
    }
}

fn mine_setting(mode: MsaaMode) -> Setting {
    match mode {
        MsaaMode::Native => Setting::Native,
        MsaaMode::Off => Setting::Off,
        MsaaMode::Force2 => Setting::Force2,
        MsaaMode::Force4 => Setting::Force4,
    }
}

/// One sample-count mask in the bit-per-count spelling
/// `msaa` reads, from the proven Vulkan flags.
fn mask_of(flags: vk::SampleCountFlags) -> u32 {
    let mut mask = 0;
    for (flag, count) in [
        (vk::SampleCountFlags::TYPE_1, 1),
        (vk::SampleCountFlags::TYPE_2, 2),
        (vk::SampleCountFlags::TYPE_4, 4),
        (vk::SampleCountFlags::TYPE_8, 8),
        (vk::SampleCountFlags::TYPE_16, 16),
    ] {
        if flags.contains(flag) {
            mask |= 1 << count;
        }
    }
    mask
}

fn flags_of(mask: u32) -> vk::SampleCountFlags {
    let mut flags = vk::SampleCountFlags::empty();
    for (bit, flag) in [
        (1 << 1, vk::SampleCountFlags::TYPE_1),
        (1 << 2, vk::SampleCountFlags::TYPE_2),
        (1 << 4, vk::SampleCountFlags::TYPE_4),
        (1 << 8, vk::SampleCountFlags::TYPE_8),
    ] {
        if mask & bit != 0 {
            flags |= flag;
        }
    }
    flags
}

#[test]
fn setting_spellings_match_the_proven_knob_exactly() {
    for value in [
        "", "native", "off", "0", "1", "2", "4", "2x", "4x", "msaa2x", "msaa4x", " MSAA4X ", " 2 ",
        "3", "on", "yes", "force2",
    ] {
        assert_eq!(
            parse_setting(value),
            mine_setting(MsaaMode::parse(value)),
            "spelling {value:?}"
        );
    }
    // The no-multisample diagnostic wins over the named
    // setting, whole, against the proven global read.
    let _knob = knob_write_lock();
    for no_multisample in ["0", "1"] {
        let _flip = flip_knob("VITARS_GXM_NO_MULTISAMPLE", no_multisample, "0");
        for named in ["native", "off", "2", "4", "junk"] {
            let _named = flip_knob("VITARS_MSAA", named, "native");
            assert_eq!(
                setting(no_multisample == "1", Some(named)),
                mine_setting(vitars_platform::knobs::msaa_mode()),
                "no-msaa {no_multisample} named {named}"
            );
        }
    }
}

#[test]
fn sample_counts_match_the_proven_decision_exactly() {
    for mode in [0u32, 1, 2, 3, 4, u32::MAX] {
        assert_eq!(
            guest_samples(mode),
            match mode {
                0 => Some(1),
                1 => Some(2),
                2 => Some(4),
                _ => None,
            },
            "guest mode {mode}"
        );
        for downscale in [false, true] {
            for setting in [
                Setting::Native,
                Setting::Off,
                Setting::Force2,
                Setting::Force4,
            ] {
                assert_eq!(
                    sample_count(mode, downscale, setting),
                    target_sample_count(mode, downscale, proven_setting(setting)),
                    "mode {mode} downscale {downscale} setting {setting:?}"
                );
            }
        }
    }
    for samples in [0u32, 1, 2, 3, 4, 8, u32::MAX] {
        assert_eq!(
            vk::SampleCountFlags::from_raw(sample_flag_word(samples)),
            sample_flags(samples),
            "flag word {samples}"
        );
        for mask in [None, Some(0u32), Some(0b10), Some(0b10100), Some(u32::MAX)] {
            assert_eq!(
                counts_carry(mask, samples),
                mask.map(flags_of)
                    .is_some_and(|flags| flags.contains(sample_flags(samples))),
                "mask {mask:?} samples {samples}"
            );
        }
    }
}

#[test]
fn scene_count_judgement_matches_the_proven_gate_and_its_order() {
    for draws_anything in [false, true] {
        for depth_only in [false, true] {
            for raw64 in [false, true] {
                for guest_mode in [0u32, 1, 2, 3] {
                    for downscale in [false, true] {
                        for diagnostic in [false, true] {
                            for setting in [
                                Setting::Native,
                                Setting::Off,
                                Setting::Force2,
                                Setting::Force4,
                            ] {
                                let facts = SceneSampleFacts {
                                    draws_anything,
                                    depth_only,
                                    raw64,
                                    guest_mode,
                                    downscale,
                                };
                                let mine_diag = Cell::new(0);
                                let mine_setting_reads = Cell::new(0);
                                let mine = facts.judge(
                                    || {
                                        mine_diag.set(mine_diag.get() + 1);
                                        diagnostic
                                    },
                                    || {
                                        mine_setting_reads.set(mine_setting_reads.get() + 1);
                                        setting
                                    },
                                );
                                let colour = if raw64 {
                                    ProvenColour::Raw64
                                } else {
                                    ProvenColour::Unorm8
                                };
                                let theirs_diag = Cell::new(0);
                                let theirs_count = Cell::new(0);
                                let theirs =
                                    SampleCountGate::assemble(draws_anything, depth_only, colour)
                                        .verdict(
                                            || {
                                                theirs_diag.set(theirs_diag.get() + 1);
                                                diagnostic
                                            },
                                            || {
                                                theirs_count.set(theirs_count.get() + 1);
                                                target_sample_count(
                                                    guest_mode,
                                                    downscale,
                                                    proven_setting(setting),
                                                )
                                            },
                                        );
                                let shape = format!(
                                    "draws {draws_anything} depth-only {depth_only} raw64 {raw64} \
                                     mode {guest_mode} downscale {downscale} \
                                     diagnostic {diagnostic} setting {setting:?}"
                                );
                                match (mine, theirs) {
                                    (Ok(samples), SampleCount::Samples(theirs)) => {
                                        assert_eq!(samples, theirs, "{shape}")
                                    }
                                    (Err(refusal), SampleCount::RefuseDiagnostic) => {
                                        assert_eq!(
                                            refusal.reason,
                                            IneligibleReason::DiagnosticKnob,
                                            "{shape}"
                                        )
                                    }
                                    (Err(refusal), SampleCount::RefuseTargetMsaa) => {
                                        assert_eq!(
                                            refusal.reason,
                                            IneligibleReason::TargetMsaa,
                                            "{shape}"
                                        );
                                        assert_eq!(
                                            refusal.detail,
                                            u64::from(guest_mode),
                                            "{shape}"
                                        );
                                    }
                                    (mine, theirs) => {
                                        panic!("{shape}: mine {mine:?} theirs {theirs:?}")
                                    }
                                }
                                // The lazy order is the verdict's
                                // half: no knob read for a clear,
                                // no setting read where the count
                                // is already single-sample.
                                assert_eq!(mine_diag.get(), theirs_diag.get(), "{shape}");
                                assert_eq!(mine_setting_reads.get(), theirs_count.get(), "{shape}");
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn stored_grid_matches_the_proven_raw_shape_under_every_setting() {
    let _knob = knob_write_lock();
    for (named, setting) in [
        ("native", Setting::Native),
        ("off", Setting::Off),
        ("2", Setting::Force2),
        ("4", Setting::Force4),
    ] {
        let _flip = flip_knob("VITARS_MSAA", named, "native");
        let _no_msaa = flip_knob("VITARS_GXM_NO_MULTISAMPLE", "0", "0");
        for guest_mode in [0u32, 1, 2, 3] {
            for downscale in [false, true] {
                for format in [0u32, 0x2100_0000, 0x0100_0000, 0x1100_0000] {
                    for (width, height, stride_px) in
                        [(360u32, 204u32, 720u32), (8, 4, 8), (8, 4, 4), (1, 1, 1)]
                    {
                        let target = RttTarget {
                            data_addr: 0x1000,
                            width,
                            height,
                            format,
                            gamma: false,
                            msaa_downscale: downscale,
                            multisample: guest_mode,
                            stride_px,
                        };
                        let raw64 = vitars_platform::gpu::raw64_color_format(format);
                        let grid = TargetGrid {
                            width,
                            height,
                            guest_mode,
                            downscale,
                            raw64,
                            setting,
                        };
                        let shape = format!(
                            "setting {named} mode {guest_mode} downscale {downscale} \
                             format {format:#x} {width}x{height} stride {stride_px}"
                        );
                        assert_eq!(grid.raw(), raw_msaa(&target), "{shape}");
                        assert_eq!(grid.stored_extent(), stored_extent(&target), "{shape}");
                        assert_eq!(
                            priced_samples(raw64, guest_mode, downscale, setting),
                            scene_samples(&target),
                            "{shape}"
                        );
                        for draws_anything in [false, true] {
                            let mine = StoredGrid::assemble(grid, draws_anything);
                            let theirs = RawStored::assemble(&target, draws_anything);
                            assert_eq!(
                                (mine.raw, mine.width, mine.height),
                                (theirs.raw, theirs.width, theirs.height),
                                "{shape} draws {draws_anything}"
                            );
                        }
                        let bpp = u64::from(
                            crate::gpu_state::gxm_color_bytes_per_pixel(format).unwrap_or(4),
                        );
                        let (stored_width, stored_height) = grid.stored_extent();
                        assert_eq!(
                            surface_bytes(stored_width, stored_height, stride_px, bpp),
                            target_bytes(&target),
                            "{shape}"
                        );
                    }
                }
            }
        }
    }
    // The stored cap refuses past it, at it plans.
    let limits = SceneLimitsGate::standing();
    for (width, height) in [(4096u32, 4096u32), (4097, 4), (8, 8192), (0, 0)] {
        let grid = StoredGrid {
            raw: true,
            width,
            height,
        };
        assert_eq!(
            grid.judge_cap(vitars_platform::gpu::MAX_SURFACE_EXTENT)
                .is_err(),
            limits.stored_extent_refuses(width, height),
            "cap {width}x{height}"
        );
    }
}

#[test]
fn grid_mapping_matches_the_proven_sample_order() {
    for mode in [0u32, 1, 2, 3, u32::MAX] {
        assert_eq!(grid_scale_for_mode(mode), sample_scale(mode), "mode {mode}");
    }
    for samples in [0u32, 1, 2, 3, 4, 8] {
        assert_eq!(
            grid_scale(samples),
            sample_scale_for_count(samples),
            "samples {samples}"
        );
        for sample in 0..8u32 {
            assert_eq!(
                sample_offset(samples, sample),
                proven_offset(samples, sample),
                "samples {samples} sample {sample}"
            );
        }
    }
    // Expand and contract are inverses over the whole
    // grid, the property the round trip relies on.
    for samples in [1u32, 2, 4] {
        let (scale_x, scale_y) = grid_scale(samples);
        for stored_y in 0..4 * scale_y {
            for stored_x in 0..8 * scale_x {
                let ((pixel_x, pixel_y), sample) = expand_source(stored_x, stored_y, samples);
                assert_eq!(
                    contract_source(pixel_x, pixel_y, sample, samples),
                    (stored_x, stored_y),
                    "samples {samples} stored {stored_x},{stored_y}"
                );
            }
        }
    }
}

#[test]
fn expand_and_seed_verdicts_match_the_proven_gates_and_their_order() {
    for raw in [false, true] {
        for retain in [false, true] {
            for sampled_feature in [false, true] {
                for counts_ok in [false, true] {
                    let mine_calls = Cell::new(0);
                    let mine = judge_expand(raw, retain, sampled_feature, || {
                        mine_calls.set(mine_calls.get() + 1);
                        counts_ok
                    });
                    let theirs_calls = Cell::new(0);
                    let theirs = RawExpandGate {
                        raw,
                        retain_colour: retain,
                        sampled_feature,
                    }
                    .verdict(|| {
                        theirs_calls.set(theirs_calls.get() + 1);
                        counts_ok
                    });
                    let expected = match theirs {
                        RawExpand::Skip => ExpandVerdict::Skip,
                        RawExpand::Refuse => ExpandVerdict::Refuse,
                        RawExpand::Expand => ExpandVerdict::Expand,
                    };
                    assert_eq!(
                        mine, expected,
                        "raw {raw} retain {retain} feature {sampled_feature} counts {counts_ok}"
                    );
                    assert_eq!(mine_calls.get(), theirs_calls.get());
                }
            }
        }
        for loads in [false, true] {
            for sample_rate in [false, true] {
                let mine_calls = Cell::new(0);
                let mine = seed_refuses(raw, loads, || {
                    mine_calls.set(mine_calls.get() + 1);
                    sample_rate
                });
                let theirs_calls = Cell::new(0);
                let theirs = RawSeedGate { raw, loads }.refuses(|| {
                    theirs_calls.set(theirs_calls.get() + 1);
                    sample_rate
                });
                assert_eq!(mine, theirs, "raw {raw} loads {loads} rate {sample_rate}");
                assert_eq!(mine_calls.get(), theirs_calls.get());
            }
        }
    }
}

#[test]
fn framebuffer_and_colour_features_match_the_proven_gates() {
    let masks = [
        0u32,
        1 << 1,
        (1 << 1) | (1 << 2),
        (1 << 1) | (1 << 2) | (1 << 4),
        1 << 4,
        u32::MAX,
    ];
    for samples in [0u32, 1, 2, 3, 4, 8] {
        for has_stencil in [false, true] {
            for colour_mask in masks {
                for fb_colour in masks {
                    for fb_depth in masks {
                        for fb_stencil in masks {
                            let mine_calls = Cell::new(0);
                            let mine = judge_framebuffer(
                                samples,
                                has_stencil,
                                || {
                                    mine_calls.set(mine_calls.get() + 1);
                                    Some(colour_mask)
                                },
                                fb_colour,
                                fb_depth,
                                fb_stencil,
                            );
                            let theirs_calls = Cell::new(0);
                            let theirs = MsaaFramebufferGate {
                                samples,
                                sample_flag: sample_flags(samples),
                                framebuffer_colour: flags_of(fb_colour),
                                framebuffer_depth: flags_of(fb_depth),
                                framebuffer_stencil: flags_of(fb_stencil),
                                has_stencil,
                            }
                            .refuses(|| {
                                theirs_calls.set(theirs_calls.get() + 1);
                                Some(flags_of(colour_mask))
                            });
                            assert_eq!(
                                mine.is_err(),
                                theirs,
                                "samples {samples} stencil {has_stencil} colour {colour_mask:#b} \
                                 fb {fb_colour:#b}/{fb_depth:#b}/{fb_stencil:#b}"
                            );
                            assert_eq!(mine_calls.get(), theirs_calls.get());
                            if let Err(refusal) = mine {
                                assert_eq!(refusal.reason, IneligibleReason::TargetMsaa);
                                assert_eq!(refusal.detail, u64::from(samples));
                            }
                        }
                    }
                }
            }
        }
        // No colour counts at all refuses a multisample
        // pass and asks nothing of a single-sample one.
        let mine = judge_framebuffer(samples, false, || None, u32::MAX, u32::MAX, u32::MAX);
        let theirs = MsaaFramebufferGate {
            samples,
            sample_flag: sample_flags(samples),
            framebuffer_colour: vk::SampleCountFlags::TYPE_1
                | vk::SampleCountFlags::TYPE_2
                | vk::SampleCountFlags::TYPE_4,
            framebuffer_depth: vk::SampleCountFlags::TYPE_1
                | vk::SampleCountFlags::TYPE_2
                | vk::SampleCountFlags::TYPE_4,
            framebuffer_stencil: vk::SampleCountFlags::TYPE_1
                | vk::SampleCountFlags::TYPE_2
                | vk::SampleCountFlags::TYPE_4,
            has_stencil: false,
        }
        .refuses(|| None);
        assert_eq!(mine.is_err(), theirs, "no counts samples {samples}");
    }
    for raw64 in [false, true] {
        for loads in [false, true] {
            for samples in [1u32, 2, 4] {
                for self_window in [false, true] {
                    let mine = required_colour_features(raw64, loads, samples, self_window);
                    let theirs = ColourRequired {
                        raw_colour: raw64,
                        loads,
                        samples,
                        self_window,
                    }
                    .flags();
                    assert_eq!(
                        mine.attach,
                        theirs.contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT)
                    );
                    assert_eq!(
                        mine.blend,
                        theirs.contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT_BLEND)
                    );
                    assert_eq!(
                        mine.transfer_src,
                        theirs.contains(vk::FormatFeatureFlags::TRANSFER_SRC)
                    );
                    assert_eq!(
                        mine.transfer_dst,
                        theirs.contains(vk::FormatFeatureFlags::TRANSFER_DST)
                    );
                    assert_eq!(
                        mine.sampled,
                        theirs.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE),
                        "raw64 {raw64} loads {loads} samples {samples} window {self_window}"
                    );
                }
            }
        }
    }
}

fn ops_match(mine: &AttachmentOps, theirs: &vk::AttachmentDescription) -> bool {
    vk::SampleCountFlags::from_raw(sample_flag_word(mine.samples)) == theirs.samples
        && vk::AttachmentLoadOp::from_raw(mine.load.word() as i32) == theirs.load_op
        && vk::AttachmentStoreOp::from_raw(mine.store.word() as i32) == theirs.store_op
        && vk::AttachmentLoadOp::from_raw(mine.stencil_load.word() as i32) == theirs.stencil_load_op
        && vk::AttachmentStoreOp::from_raw(mine.stencil_store.word() as i32)
            == theirs.stencil_store_op
        && mine.initial_attachment_layout
            == (theirs.initial_layout == vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
        && theirs.final_layout == vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
}

#[test]
fn colour_and_resolve_attachments_match_the_proven_pass() {
    for samples in [1u32, 2, 3, 4] {
        for load_colour in [false, true] {
            for store_colour in [false, true] {
                for preserve in [false, true] {
                    for depth_only in [false, true] {
                        for depthless in [false, true] {
                            let mine = colour_attachments(
                                samples,
                                load_colour,
                                store_colour,
                                preserve,
                                depth_only,
                                depthless,
                            );
                            let theirs = pass_attachments(
                                vk::Format::D32_SFLOAT_S8_UINT,
                                ProvenColour::Unorm8,
                                samples,
                                load_colour,
                                false,
                                false,
                                preserve,
                                depth_only,
                                depthless,
                                store_colour,
                            );
                            let shape = format!(
                                "samples {samples} load {load_colour} store {store_colour} \
                                 preserve {preserve} depth-only {depth_only} depthless {depthless}"
                            );
                            match mine {
                                None => {
                                    assert!(depth_only, "{shape}");
                                    assert!(
                                        theirs.iter().all(|attachment| attachment.format
                                            != ProvenColour::Unorm8.format()),
                                        "{shape}"
                                    );
                                }
                                Some(judged) => {
                                    assert!(
                                        ops_match(&judged.colour, &theirs[0]),
                                        "{shape} colour {:?} theirs {:?}",
                                        judged.colour,
                                        theirs[0]
                                    );
                                    match judged.resolve {
                                        None => {
                                            assert_eq!(samples, 1, "{shape}");
                                            assert_eq!(
                                                theirs.len(),
                                                if depthless { 1 } else { 2 },
                                                "{shape}"
                                            );
                                        }
                                        Some(resolve) => {
                                            let at = resolve.index as usize;
                                            assert!(
                                                ops_match(&resolve.ops, &theirs[at]),
                                                "{shape} resolve {:?} theirs {:?}",
                                                resolve.ops,
                                                theirs[at]
                                            );
                                            assert_eq!(theirs.len(), at + 1, "{shape}");
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn depth_writeback_shape_matches_the_proven_plan_exactly() {
    let guest_formats = [
        0x0004_4000u32,
        0x000C_C000,
        0x0244_4000,
        0x0006_6000,
        0x000E_E000,
        0x0126_6000,
        0x0002_2000,
        0x0000_0000,
        0x07EE_E000,
    ];
    let mut held_back = 0;
    let mut planned = 0;
    for guest_mode in [0u32, 1, 2, 3] {
        for downscale in [false, true] {
            for format in [0u32, 0x0100_0000] {
                for setting in [
                    Setting::Native,
                    Setting::Off,
                    Setting::Force2,
                    Setting::Force4,
                ] {
                    for guest_format in guest_formats {
                        for stencil_addr in [0u32, 0x8000] {
                            for cap in [0u32, 31, 32, 127, 128, 65536] {
                                for stride_field in [0u32, 1, 255] {
                                    for type_bits in [0u32, 0x0001_0000, 0x0000_1000] {
                                        let mut proven_scene =
                                            scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
                                        {
                                            let target =
                                                proven_scene.target.as_mut().expect("target");
                                            target.multisample = guest_mode;
                                            target.msaa_downscale = downscale;
                                            target.format = format;
                                        }
                                        proven_scene.depth_addr = 0x4000;
                                        proven_scene.stencil_addr = stencil_addr;
                                        proven_scene.zls_control =
                                            guest_format | type_bits | (stride_field << 3) | 0x4;
                                        let theirs = depth_writeback_plan_mode(
                                            &proven_scene,
                                            true,
                                            cap,
                                            proven_setting(setting),
                                        );
                                        let facts = WritebackFacts {
                                            cap_texels: cap,
                                            store_stands: proven_store_range(&proven_scene, true)
                                                .is_some(),
                                            target: Some(WritebackTarget {
                                                width: 8,
                                                height: 4,
                                                guest_mode,
                                                downscale,
                                                raw64: vitars_platform::gpu::raw64_color_format(
                                                    format,
                                                ),
                                            }),
                                            depth_only_extent: None,
                                            setting,
                                            zls_control: proven_scene.zls_control,
                                            depth_addr: 0x4000,
                                            stencil_addr,
                                        };
                                        let mine = judge_writeback(&facts);
                                        let shape = format!(
                                            "mode {guest_mode} downscale {downscale} \
                                             format {format:#x} setting {setting:?} \
                                             guest {guest_format:#x} stencil {stencil_addr:#x} \
                                             cap {cap} stride {stride_field} type {type_bits:#x}"
                                        );
                                        match (mine, theirs) {
                                            (Writeback::Plan(plan), Some(theirs)) => {
                                                planned += 1;
                                                assert_eq!(
                                                    plan.depth_addr, theirs.depth_addr,
                                                    "{shape}"
                                                );
                                                assert_eq!(
                                                    plan.stencil_addr, theirs.stencil_addr,
                                                    "{shape}"
                                                );
                                                assert_eq!(plan.width, theirs.width, "{shape}");
                                                assert_eq!(plan.height, theirs.height, "{shape}");
                                                assert_eq!(
                                                    plan.stride_samples, theirs.stride_samples,
                                                    "{shape}"
                                                );
                                                assert_eq!(plan.samples, theirs.samples, "{shape}");
                                                assert_eq!(
                                                    plan.write_depth, theirs.write_depth,
                                                    "{shape}"
                                                );
                                                assert_eq!(
                                                    plan.write_stencil, theirs.write_stencil,
                                                    "{shape}"
                                                );
                                                assert_eq!(
                                                    plan.guest_format, theirs.guest_format,
                                                    "{shape}"
                                                );
                                            }
                                            (
                                                Writeback::HeldBack {
                                                    samples,
                                                    guest_samples,
                                                    ..
                                                },
                                                None,
                                            ) => {
                                                held_back += 1;
                                                assert!(
                                                    samples > 1 && samples != guest_samples,
                                                    "{shape}"
                                                );
                                            }
                                            (Writeback::None, None) => {}
                                            (mine, theirs) => {
                                                panic!("{shape}: mine {mine:?} theirs {theirs:?}")
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    assert!(planned > 100, "plans compared: {planned}");
    assert!(held_back > 0, "held-back shapes compared");

    // Depth-only and store-less shapes, against the
    // proven plan on the same scenes.
    for depth_extent in [None, Some((8u32, 4u32)), Some((0, 4)), Some((4097, 4))] {
        for zls_on in [false, true] {
            for store_bit in [0u32, 0x4] {
                let mut proven_scene = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
                proven_scene.target = None;
                proven_scene.depth_extent = depth_extent;
                proven_scene.depth_addr = 0x4000;
                proven_scene.stencil_addr = 0x8000;
                proven_scene.zls_control = 0x0006_6000 | store_bit;
                let theirs =
                    depth_writeback_plan_mode(&proven_scene, zls_on, 65536, MsaaMode::Native);
                let mine = judge_writeback(&WritebackFacts {
                    cap_texels: 65536,
                    store_stands: proven_store_range(&proven_scene, zls_on).is_some(),
                    target: None,
                    depth_only_extent: crate::vulkan::scene_plan_shape::depth_only_extent(
                        &proven_scene,
                    ),
                    setting: Setting::Native,
                    zls_control: proven_scene.zls_control,
                    depth_addr: 0x4000,
                    stencil_addr: 0x8000,
                });
                match (mine, theirs) {
                    (Writeback::Plan(plan), Some(theirs)) => {
                        assert_eq!(
                            (plan.width, plan.height, plan.samples),
                            (theirs.width, theirs.height, theirs.samples)
                        );
                    }
                    (Writeback::None, None) => {}
                    (mine, theirs) => panic!(
                        "depth-only {depth_extent:?} zls {zls_on} store {store_bit:#x}: \
                         mine {mine:?} theirs {theirs:?}"
                    ),
                }
            }
        }
    }
}

#[test]
fn depth_expand_planes_match_the_proven_candidates() {
    // The candidate spellings, tight then wide, as the
    // proven expansion chooses them.
    assert_eq!(vk::Format::R32_SFLOAT.as_raw() as u32, 100);
    assert_eq!(vk::Format::R32G32B32A32_SFLOAT.as_raw() as u32, 109);
    assert_eq!(vk::Format::R8_UNORM.as_raw() as u32, 9);
    assert_eq!(vk::Format::R8G8B8A8_UNORM.as_raw() as u32, 37);
    let plan = |write_depth: bool, write_stencil: bool| DepthWriteback {
        depth_addr: 0x4000,
        stencil_addr: 0x8000,
        width: 16,
        height: 8,
        stride_samples: 32,
        samples: 4,
        write_depth,
        write_stencil,
        guest_format: 0x0006_6000,
    };
    for write_depth in [false, true] {
        for write_stencil in [false, true] {
            for extent_fits in [false, true] {
                for sampleable in [false, true] {
                    for attach_mask in 0..16u32 {
                        let attachable = |word: u32| {
                            let bit = match word {
                                100 => 0,
                                109 => 1,
                                9 => 2,
                                37 => 3,
                                _ => 4,
                            };
                            attach_mask & (1 << bit) != 0
                        };
                        let mine = judge_depth_expand(
                            &plan(write_depth, write_stencil),
                            extent_fits,
                            sampleable,
                            attachable,
                        );
                        // The proven composition: extent,
                        // then sampleable, then each
                        // plane's first attachable
                        // candidate, offsets aligned to
                        // four bytes, total at least 16.
                        let choose = |candidates: [(u32, u64); 2]| {
                            candidates.into_iter().find(|(word, _)| attachable(*word))
                        };
                        let depth_out = write_depth.then(|| choose([(100, 4), (109, 16)]));
                        let stencil_out = write_stencil.then(|| choose([(9, 1), (37, 4)]));
                        let shape = format!(
                            "depth {write_depth} stencil {write_stencil} fits {extent_fits} \
                             sampleable {sampleable} attach {attach_mask:#b}"
                        );
                        if !extent_fits {
                            assert_eq!(
                                mine,
                                DepthExpandVerdict::HeldBack(ExpandHeldBack::ExtentPastDevice),
                                "{shape}"
                            );
                        } else if !sampleable {
                            assert_eq!(
                                mine,
                                DepthExpandVerdict::HeldBack(ExpandHeldBack::CannotSamplePerSample),
                                "{shape}"
                            );
                        } else if depth_out == Some(None) || stencil_out == Some(None) {
                            assert_eq!(
                                mine,
                                DepthExpandVerdict::HeldBack(ExpandHeldBack::NoExactFormat {
                                    depth: depth_out.is_some_and(|out| out.is_some()),
                                    stencil: stencil_out.is_some_and(|out| out.is_some()),
                                }),
                                "{shape}"
                            );
                        } else {
                            let DepthExpandVerdict::Expand(expand) = mine else {
                                panic!("{shape}: expansion stands, got {mine:?}");
                            };
                            let texels = 16u64 * 8;
                            let mut offset = 0u64;
                            for (plane, out, depth) in [
                                (expand.depth, depth_out.flatten(), true),
                                (expand.stencil, stencil_out.flatten(), false),
                            ] {
                                assert_eq!(
                                    plane.map(|plane| (
                                        plane.depth,
                                        plane.format_word,
                                        plane.texel_bytes,
                                        plane.offset
                                    )),
                                    out.map(|(word, bytes)| (depth, word, bytes, offset)),
                                    "{shape}"
                                );
                                if let Some((_, bytes)) = out {
                                    offset += (texels * bytes).div_ceil(4) * 4;
                                }
                            }
                            assert_eq!(expand.total_bytes, offset.max(16), "{shape}");
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn guest_depth_encoding_matches_the_proven_bytes_exactly() {
    let depths = [0.0f32, 0.25, 0.5, 1.0, 1.5, -0.5, f32::NAN, 0.1];
    let texels = depths.len();
    let stencil: Vec<u8> = (0..texels as u8).map(|i| i.wrapping_mul(37)).collect();
    let sources = [
        (DepthFormat::D32S8, vk::Format::D32_SFLOAT_S8_UINT),
        (DepthFormat::D32, vk::Format::D32_SFLOAT),
        (DepthFormat::D24S8, vk::Format::D24_UNORM_S8_UINT),
        (DepthFormat::D16, vk::Format::D16_UNORM),
    ];
    for (source, proven_format) in sources {
        assert_eq!(source.word(), proven_format.as_raw() as u32);
        assert_eq!(
            depth_copy_texel_bytes(source),
            crate::vulkan::scene_depth_store::depth_copy_texel_bytes(proven_format)
                .expect("copy bytes")
        );
        let copied: Vec<u8> = match source {
            DepthFormat::D16 => depths
                .iter()
                .flat_map(|depth| ((depth.clamp(0.0, 1.0) * 65_535.0).round() as u16).to_le_bytes())
                .collect(),
            DepthFormat::D24S8 => depths
                .iter()
                .enumerate()
                .flat_map(|(i, depth)| {
                    let depth24 = (depth.clamp(0.0, 1.0) * 16_777_215.0).round() as u32;
                    (depth24 | ((i as u32) << 24)).to_le_bytes()
                })
                .collect(),
            _ => depths
                .iter()
                .flat_map(|depth| depth.to_le_bytes())
                .collect(),
        };
        for guest_format in [
            0x0004_4000u32,
            0x000C_C000,
            0x0006_6000,
            0x000E_E000,
            0x0126_6000,
            0x0244_4000,
            0x0002_2000,
            0,
        ] {
            for (depth_bytes, stencil_bytes, count) in [
                (copied.as_slice(), stencil.as_slice(), texels),
                (&copied[..copied.len() - 1], stencil.as_slice(), texels),
                (copied.as_slice(), &stencil[..texels - 1], texels),
                (copied.as_slice(), stencil.as_slice(), texels + 1),
                (&[][..], &[][..], 0),
            ] {
                assert_eq!(
                    encode_guest_depth(guest_format, source, depth_bytes, stencil_bytes, count),
                    proven_encode(
                        guest_format,
                        proven_format,
                        depth_bytes,
                        stencil_bytes,
                        count
                    ),
                    "source {source:?} guest {guest_format:#x} count {count}"
                );
            }
        }
    }
    // Plane pricing at every count.
    for samples in [0u32, 1, 2, 4] {
        let key = depth_key_samples(0x4000, 8, 4, vk::Format::D32_SFLOAT_S8_UINT, samples);
        assert_eq!(plane_bytes(8, 4, samples, 4), depth_guest_bytes(key));
        assert_eq!(plane_bytes(8, 4, samples, 1), stencil_guest_bytes(key));
        assert_eq!(
            plane_bytes(8, 4, samples, 8),
            depth_bytes(8, 4, samples) as u64
        );
    }
}

#[test]
fn expand_contract_and_depth_shaders_compile_whole() {
    for samples in [1u32, 2, 4] {
        assert!(
            wgsl_to_spirv(&expand_wgsl(samples)).is_ok(),
            "expand {samples}"
        );
        assert!(
            wgsl_to_spirv(&proven_expand_wgsl(samples)).is_ok(),
            "proven expand {samples}"
        );
        for raw in [false, true] {
            for colour in [
                ColourKind::Unorm8,
                ColourKind::Srgb8,
                ColourKind::Float16,
                ColourKind::Raw64,
            ] {
                for alpha_fix in [false, true] {
                    assert!(
                        wgsl_to_spirv(&contract_wgsl(samples, raw, colour, alpha_fix, 1)).is_ok(),
                        "contract {samples} raw {raw} colour {colour:?} alpha {alpha_fix}"
                    );
                }
            }
            assert!(
                wgsl_to_spirv(&crop_wgsl(samples, raw)).is_ok(),
                "crop {samples} raw {raw}"
            );
            let spelling = contract_spelling(samples, raw);
            assert_eq!(spelling.samples, samples);
            assert_eq!(spelling.sample_shading, raw);
            assert_eq!(spelling.min_sample_shading, if raw { 1.0 } else { 0.0 });
            assert!(!spelling.alpha_to_coverage);
        }
        for depth in [true, false] {
            assert!(
                wgsl_to_spirv(&depth_expand_wgsl(samples, depth)).is_ok(),
                "depth expand {samples} depth {depth}"
            );
            let spec = DepthSampleSpec {
                plane: if depth {
                    DepthPlane::Depth
                } else {
                    DepthPlane::Stencil
                },
                base_format: if depth { 0x12 } else { 0x00 },
                selector: 0,
            };
            assert!(
                wgsl_to_spirv(&depth_convert_wgsl(spec, samples, true)).is_ok(),
                "proven depth expand {samples} depth {depth}"
            );
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Spelling {
    Mine,
    Proven,
}

struct Pictures {
    resolved4: Vec<u8>,
    expanded4: Vec<u8>,
    single: Vec<u8>,
    contracted: Vec<u8>,
    contracted_grid: Vec<u8>,
    depth_grid: Vec<u8>,
    stencil_grid: Vec<u8>,
}

/// The proven seed contract's arithmetic, spelled as
/// the oracle: each sample loads its own stored texel
/// row-major, a resolved seed the one texel.
fn proven_contract_wgsl(samples: u32, raw: bool) -> String {
    let (scale_x, scale_y) = sample_scale_for_count(samples);
    let at = if raw {
        format!(
            "vec2<i32>(vec2<u32>(pos.xy) * vec2<u32>({scale_x}u, {scale_y}u) + vec2<u32>(sample % {scale_x}u, sample / {scale_x}u))"
        )
    } else {
        "vec2<i32>(pos.xy)".to_string()
    };
    let sample_param = if raw {
        ", @builtin(sample_index) sample: u32"
    } else {
        ""
    };
    format!(
        "@group(0) @binding(0) var seed_tex: texture_2d<f32>;\n\
         @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {{\n\
         \x20   let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));\n\
         \x20   return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);\n\
         }}\n\
         @fragment fn fs(@builtin(position) pos: vec4<f32>{sample_param}) -> @location(0) vec4<f32> {{\n\
         \x20   return textureLoad(seed_tex, {at}, 0);\n\
         }}\n"
    )
}

struct Ctx {
    instance: ash::Instance,
    physical: vk::PhysicalDevice,
    device: ash::Device,
    queue: vk::Queue,
    family: u32,
    memory: vk::PhysicalDeviceMemoryProperties,
    images: Vec<(vk::Image, vk::DeviceMemory, vk::ImageView)>,
    extra_views: Vec<vk::ImageView>,
    buffers: Vec<(vk::Buffer, vk::DeviceMemory)>,
    pipelines: Vec<vk::Pipeline>,
    passes: Vec<vk::RenderPass>,
    framebuffers: Vec<vk::Framebuffer>,
    modules: Vec<vk::ShaderModule>,
    layouts: Vec<vk::PipelineLayout>,
    set_layouts: Vec<vk::DescriptorSetLayout>,
    pool: vk::DescriptorPool,
}

impl Ctx {
    fn memory_type(&self, bits: u32, wanted: vk::MemoryPropertyFlags) -> u32 {
        (0..self.memory.memory_type_count)
            .find(|i| {
                bits & (1 << i) != 0
                    && self.memory.memory_types[*i as usize]
                        .property_flags
                        .contains(wanted)
            })
            .expect("memory type")
    }

    fn allocate(
        &self,
        requirements: vk::MemoryRequirements,
        wanted: vk::MemoryPropertyFlags,
    ) -> vk::DeviceMemory {
        unsafe {
            self.device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(requirements.size)
                    .memory_type_index(self.memory_type(requirements.memory_type_bits, wanted)),
                None,
            )
        }
        .expect("memory")
    }

    fn buffer(&mut self, size: u64, usage: vk::BufferUsageFlags) -> (vk::Buffer, vk::DeviceMemory) {
        let buffer = unsafe {
            self.device.create_buffer(
                &vk::BufferCreateInfo::default().size(size).usage(usage),
                None,
            )
        }
        .expect("buffer");
        let memory = self.allocate(
            unsafe { self.device.get_buffer_memory_requirements(buffer) },
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        );
        unsafe { self.device.bind_buffer_memory(buffer, memory, 0) }.expect("bind buffer");
        self.buffers.push((buffer, memory));
        (buffer, memory)
    }

    fn write(&self, memory: vk::DeviceMemory, bytes: &[u8]) {
        let mapped = unsafe {
            self.device
                .map_memory(memory, 0, bytes.len() as u64, vk::MemoryMapFlags::empty())
        }
        .expect("map") as *mut u8;
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), mapped, bytes.len()) };
        unsafe { self.device.unmap_memory(memory) };
    }

    fn read(&self, memory: vk::DeviceMemory, size: usize) -> Vec<u8> {
        let mapped = unsafe {
            self.device
                .map_memory(memory, 0, size as u64, vk::MemoryMapFlags::empty())
        }
        .expect("map") as *const u8;
        let bytes = unsafe { std::slice::from_raw_parts(mapped, size) }.to_vec();
        unsafe { self.device.unmap_memory(memory) };
        bytes
    }

    fn image(
        &mut self,
        width: u32,
        height: u32,
        format: vk::Format,
        samples: vk::SampleCountFlags,
        usage: vk::ImageUsageFlags,
        aspect: vk::ImageAspectFlags,
    ) -> (vk::Image, vk::ImageView) {
        let image = unsafe {
            self.device.create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(format)
                    .extent(vk::Extent3D {
                        width,
                        height,
                        depth: 1,
                    })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(samples)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(usage)
                    .initial_layout(vk::ImageLayout::UNDEFINED),
                None,
            )
        }
        .expect("image");
        let memory = self.allocate(
            unsafe { self.device.get_image_memory_requirements(image) },
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        );
        unsafe { self.device.bind_image_memory(image, memory, 0) }.expect("bind image");
        let view = self.view(image, format, aspect);
        self.images.push((image, memory, view));
        (image, view)
    }

    fn view(
        &mut self,
        image: vk::Image,
        format: vk::Format,
        aspect: vk::ImageAspectFlags,
    ) -> vk::ImageView {
        let view = unsafe {
            self.device.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(format)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: aspect,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    }),
                None,
            )
        }
        .expect("view");
        self.extra_views.push(view);
        view
    }

    fn module(&mut self, source: &str) -> vk::ShaderModule {
        let words = wgsl_to_spirv(source).expect("module words");
        let module = unsafe {
            self.device
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
        }
        .expect("module");
        self.modules.push(module);
        module
    }

    fn set_layout(&mut self, binding: u32) -> vk::DescriptorSetLayout {
        let bindings = [vk::DescriptorSetLayoutBinding::default()
            .binding(binding)
            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT)];
        let layout = unsafe {
            self.device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )
        }
        .expect("set layout");
        self.set_layouts.push(layout);
        layout
    }

    fn pipeline_layout(
        &mut self,
        set_layout: Option<vk::DescriptorSetLayout>,
    ) -> vk::PipelineLayout {
        let layouts: Vec<vk::DescriptorSetLayout> = set_layout.into_iter().collect();
        let layout = unsafe {
            self.device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts),
                None,
            )
        }
        .expect("pipeline layout");
        self.layouts.push(layout);
        layout
    }

    fn descriptor(
        &self,
        set_layout: vk::DescriptorSetLayout,
        binding: u32,
        view: vk::ImageView,
        layout: vk::ImageLayout,
    ) -> vk::DescriptorSet {
        let layouts = [set_layout];
        let set = unsafe {
            self.device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(self.pool)
                    .set_layouts(&layouts),
            )
        }
        .expect("descriptor set")[0];
        let image_info = [vk::DescriptorImageInfo::default()
            .image_view(view)
            .image_layout(layout)];
        let writes = [vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(binding)
            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
            .image_info(&image_info)];
        unsafe { self.device.update_descriptor_sets(&writes, &[]) };
        set
    }

    fn render_pass(
        &mut self,
        attachments: &[vk::AttachmentDescription],
        depth: bool,
        resolve: bool,
    ) -> vk::RenderPass {
        let colour_refs = [vk::AttachmentReference::default()
            .attachment(0)
            .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
        let depth_ref = vk::AttachmentReference::default()
            .attachment(1)
            .layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
        let resolve_refs = [vk::AttachmentReference::default()
            .attachment(2)
            .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
        let mut subpass = vk::SubpassDescription::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .color_attachments(&colour_refs);
        if depth {
            subpass = subpass.depth_stencil_attachment(&depth_ref);
        }
        if resolve {
            subpass = subpass.resolve_attachments(&resolve_refs);
        }
        let pass = unsafe {
            self.device.create_render_pass(
                &vk::RenderPassCreateInfo::default()
                    .attachments(attachments)
                    .subpasses(&[subpass]),
                None,
            )
        }
        .expect("render pass");
        self.passes.push(pass);
        pass
    }

    fn framebuffer(
        &mut self,
        pass: vk::RenderPass,
        views: &[vk::ImageView],
        width: u32,
        height: u32,
    ) -> vk::Framebuffer {
        let framebuffer = unsafe {
            self.device.create_framebuffer(
                &vk::FramebufferCreateInfo::default()
                    .render_pass(pass)
                    .attachments(views)
                    .width(width)
                    .height(height)
                    .layers(1),
                None,
            )
        }
        .expect("framebuffer");
        self.framebuffers.push(framebuffer);
        framebuffer
    }

    #[allow(clippy::too_many_arguments)]
    fn pipeline(
        &mut self,
        pass: vk::RenderPass,
        module: vk::ShaderModule,
        layout: vk::PipelineLayout,
        samples: vk::SampleCountFlags,
        sample_shading: bool,
        vertex_input: bool,
        depth_stencil: bool,
    ) -> vk::Pipeline {
        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(module)
                .name(c"vs"),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(module)
                .name(c"fs"),
        ];
        let bindings = [vk::VertexInputBindingDescription::default()
            .binding(0)
            .stride(12)
            .input_rate(vk::VertexInputRate::VERTEX)];
        let attributes = [vk::VertexInputAttributeDescription::default()
            .location(0)
            .binding(0)
            .format(vk::Format::R32G32B32_SFLOAT)
            .offset(0)];
        let vertex_state = if vertex_input {
            vk::PipelineVertexInputStateCreateInfo::default()
                .vertex_binding_descriptions(&bindings)
                .vertex_attribute_descriptions(&attributes)
        } else {
            vk::PipelineVertexInputStateCreateInfo::default()
        };
        let assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let viewport_state = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        let rasterizer = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(vk::CullModeFlags::NONE)
            .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
            .line_width(1.0);
        let multisample = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(samples)
            .sample_shading_enable(sample_shading)
            .min_sample_shading(if sample_shading { 1.0 } else { 0.0 });
        let stencil_face = vk::StencilOpState::default()
            .fail_op(vk::StencilOp::KEEP)
            .pass_op(vk::StencilOp::REPLACE)
            .depth_fail_op(vk::StencilOp::KEEP)
            .compare_op(vk::CompareOp::ALWAYS)
            .compare_mask(0xff)
            .write_mask(0xff)
            .reference(90);
        let depth_state = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(depth_stencil)
            .depth_write_enable(depth_stencil)
            .depth_compare_op(vk::CompareOp::LESS_OR_EQUAL)
            .stencil_test_enable(depth_stencil)
            .front(stencil_face)
            .back(stencil_face);
        let blend_attachments = [vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(false)
            .color_write_mask(vk::ColorComponentFlags::RGBA)];
        let blend =
            vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_attachments);
        let dynamic = vk::PipelineDynamicStateCreateInfo::default()
            .dynamic_states(&[vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR]);
        let info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vertex_state)
            .input_assembly_state(&assembly)
            .viewport_state(&viewport_state)
            .rasterization_state(&rasterizer)
            .multisample_state(&multisample)
            .depth_stencil_state(&depth_state)
            .color_blend_state(&blend)
            .dynamic_state(&dynamic)
            .layout(layout)
            .render_pass(pass)
            .subpass(0);
        let pipeline = unsafe {
            self.device
                .create_graphics_pipelines(vk::PipelineCache::null(), &[info], None)
        }
        .expect("pipeline")[0];
        self.pipelines.push(pipeline);
        pipeline
    }

    fn format_features(&self, format: vk::Format) -> vk::FormatFeatureFlags {
        unsafe {
            self.instance
                .get_physical_device_format_properties(self.physical, format)
        }
        .optimal_tiling_features
    }

    fn image_sample_counts(
        &self,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
    ) -> Option<vk::SampleCountFlags> {
        unsafe {
            self.instance.get_physical_device_image_format_properties(
                self.physical,
                format,
                vk::ImageType::TYPE_2D,
                vk::ImageTiling::OPTIMAL,
                usage,
                vk::ImageCreateFlags::empty(),
            )
        }
        .ok()
        .map(|properties| properties.sample_counts)
    }

    fn destroy(self) {
        unsafe {
            self.device.device_wait_idle().expect("idle");
            for pipeline in self.pipelines {
                self.device.destroy_pipeline(pipeline, None);
            }
            for framebuffer in self.framebuffers {
                self.device.destroy_framebuffer(framebuffer, None);
            }
            for pass in self.passes {
                self.device.destroy_render_pass(pass, None);
            }
            for layout in self.layouts {
                self.device.destroy_pipeline_layout(layout, None);
            }
            for layout in self.set_layouts {
                self.device.destroy_descriptor_set_layout(layout, None);
            }
            self.device.destroy_descriptor_pool(self.pool, None);
            for module in self.modules {
                self.device.destroy_shader_module(module, None);
            }
            for view in self.extra_views {
                self.device.destroy_image_view(view, None);
            }
            for (image, memory, _) in self.images {
                self.device.destroy_image(image, None);
                self.device.free_memory(memory, None);
            }
            for (buffer, memory) in self.buffers {
                self.device.destroy_buffer(buffer, None);
                self.device.free_memory(memory, None);
            }
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

fn required_vulkan() -> bool {
    std::env::var("VITARS_REQUIRE_VULKAN").is_ok_and(|value| {
        !matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "no" | "off"
        )
    })
}

/// Record the multisample shapes on a real device
/// under one spelling and read every picture and byte
/// plane back exact. `None` only where no Vulkan
/// device carries the shapes and none is required.
fn render_pictures(spelling: Spelling) -> Option<Pictures> {
    let required = required_vulkan();
    let entry = match unsafe { ash::Entry::load() } {
        Ok(entry) => entry,
        Err(why) => {
            assert!(!required, "Vulkan required but loader failed: {why}");
            return None;
        }
    };
    let instance = unsafe {
        entry.create_instance(
            &vk::InstanceCreateInfo::default()
                .application_info(&vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_0)),
            None,
        )
    }
    .expect("instance");
    let found = unsafe { instance.enumerate_physical_devices() }
        .expect("devices")
        .into_iter()
        .find_map(|physical| {
            let families =
                unsafe { instance.get_physical_device_queue_family_properties(physical) };
            families
                .iter()
                .position(|f| f.queue_flags.contains(vk::QueueFlags::GRAPHICS))
                .map(|family| (physical, family as u32))
        });
    let (physical, family) = match found {
        Some(found) => found,
        None => {
            assert!(!required, "Vulkan required but no graphics device");
            unsafe { instance.destroy_instance(None) };
            return None;
        }
    };
    let supported = unsafe { instance.get_physical_device_features(physical) };
    if supported.sample_rate_shading == vk::FALSE {
        assert!(!required, "Vulkan required but sample-rate shading missing");
        unsafe { instance.destroy_instance(None) };
        return None;
    }
    let features = vk::PhysicalDeviceFeatures::default().sample_rate_shading(true);
    let priorities = [1.0f32];
    let device = unsafe {
        instance.create_device(
            physical,
            &vk::DeviceCreateInfo::default()
                .queue_create_infos(&[vk::DeviceQueueCreateInfo::default()
                    .queue_family_index(family)
                    .queue_priorities(&priorities)])
                .enabled_features(&features),
            None,
        )
    }
    .expect("device");
    let queue = unsafe { device.get_device_queue(family, 0) };
    let memory = unsafe { instance.get_physical_device_memory_properties(physical) };
    let limits = unsafe { instance.get_physical_device_properties(physical) }.limits;
    let pool_sizes = [vk::DescriptorPoolSize::default()
        .ty(vk::DescriptorType::SAMPLED_IMAGE)
        .descriptor_count(16)];
    let pool = unsafe {
        device.create_descriptor_pool(
            &vk::DescriptorPoolCreateInfo::default()
                .max_sets(16)
                .pool_sizes(&pool_sizes),
            None,
        )
    }
    .expect("pool");
    let mut ctx = Ctx {
        instance,
        physical,
        device,
        queue,
        family,
        memory,
        images: Vec::new(),
        extra_views: Vec::new(),
        buffers: Vec::new(),
        pipelines: Vec::new(),
        passes: Vec::new(),
        framebuffers: Vec::new(),
        modules: Vec::new(),
        layouts: Vec::new(),
        set_layouts: Vec::new(),
        pool,
    };

    // The verdicts the shapes stand under, judged by
    // the side under test against this device.
    let colour_format = vk::Format::R8G8B8A8_UNORM;
    let depth_format = vk::Format::D32_SFLOAT_S8_UINT;
    let samples = 4u32;
    let carries = match spelling {
        Spelling::Mine => judge_framebuffer(
            samples,
            true,
            || {
                ctx.image_sample_counts(colour_format, vk::ImageUsageFlags::COLOR_ATTACHMENT)
                    .map(mask_of)
            },
            mask_of(limits.framebuffer_color_sample_counts),
            mask_of(limits.framebuffer_depth_sample_counts),
            mask_of(limits.framebuffer_stencil_sample_counts),
        )
        .is_ok(),
        Spelling::Proven => {
            !MsaaFramebufferGate::assemble(samples, limits, depth_format).refuses(|| {
                ctx.image_sample_counts(colour_format, vk::ImageUsageFlags::COLOR_ATTACHMENT)
            })
        }
    };
    let expands = match spelling {
        Spelling::Mine => {
            judge_expand(
                true,
                true,
                ctx.format_features(colour_format)
                    .contains(vk::FormatFeatureFlags::SAMPLED_IMAGE),
                || {
                    ctx.image_sample_counts(colour_format, vk::ImageUsageFlags::SAMPLED)
                        .is_some_and(|counts| counts_carry(Some(mask_of(counts)), samples))
                },
            ) == ExpandVerdict::Expand
        }
        Spelling::Proven => {
            RawExpandGate {
                raw: true,
                retain_colour: true,
                sampled_feature: ctx
                    .format_features(colour_format)
                    .contains(vk::FormatFeatureFlags::SAMPLED_IMAGE),
            }
            .verdict(|| {
                ctx.image_sample_counts(colour_format, vk::ImageUsageFlags::SAMPLED)
                    .is_some_and(|counts| counts.contains(sample_flags(samples)))
            }) == RawExpand::Expand
        }
    };
    if !carries || !expands {
        assert!(
            !required,
            "Vulkan required but the device cannot carry {samples}x raw MSAA"
        );
        ctx.destroy();
        return None;
    }
    // The depth writeback shape and its expansion
    // planes, judged by the side under test.
    let (depth_out_format, stencil_out_format) = match spelling {
        Spelling::Mine => {
            let Writeback::Plan(plan) = judge_writeback(&WritebackFacts {
                cap_texels: 65536,
                store_stands: true,
                target: Some(WritebackTarget {
                    width: 8,
                    height: 4,
                    guest_mode: 2,
                    downscale: false,
                    raw64: false,
                }),
                depth_only_extent: None,
                setting: Setting::Native,
                zls_control: 0x0006_6000 | 0x4,
                depth_addr: 0x4000,
                stencil_addr: 0x8000,
            }) else {
                panic!("writeback plan stands");
            };
            assert_eq!((plan.width, plan.height, plan.samples), (16, 8, 4));
            let DepthExpandVerdict::Expand(expand) =
                judge_depth_expand(&plan, true, true, |word| {
                    ctx.format_features(vk::Format::from_raw(word as i32))
                        .contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT)
                })
            else {
                panic!("depth expansion stands");
            };
            (
                vk::Format::from_raw(expand.depth.expect("depth plane").format_word as i32),
                vk::Format::from_raw(expand.stencil.expect("stencil plane").format_word as i32),
            )
        }
        Spelling::Proven => {
            let mut proven_scene = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
            {
                let target = proven_scene.target.as_mut().expect("target");
                target.multisample = 2;
                target.msaa_downscale = false;
            }
            proven_scene.depth_addr = 0x4000;
            proven_scene.stencil_addr = 0x8000;
            proven_scene.zls_control = 0x0006_6000 | 0x4;
            let plan = depth_writeback_plan_mode(&proven_scene, true, 65536, MsaaMode::Native)
                .expect("writeback plan stands");
            assert_eq!((plan.width, plan.height, plan.samples), (16, 8, 4));
            let choose = |candidates: [vk::Format; 2]| {
                candidates
                    .into_iter()
                    .find(|format| {
                        ctx.format_features(*format)
                            .contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT)
                    })
                    .expect("exact expansion format attaches")
            };
            (
                choose([vk::Format::R32_SFLOAT, vk::Format::R32G32B32A32_SFLOAT]),
                choose([vk::Format::R8_UNORM, vk::Format::R8G8B8A8_UNORM]),
            )
        }
    };

    let flag = |samples: u32| match spelling {
        Spelling::Mine => vk::SampleCountFlags::from_raw(sample_flag_word(samples)),
        Spelling::Proven => sample_flags(samples),
    };
    let stored = |samples: u32| match spelling {
        Spelling::Mine => StoredGrid::assemble(
            TargetGrid {
                width: 8,
                height: 4,
                guest_mode: if samples == 4 { 2 } else { 1 },
                downscale: false,
                raw64: false,
                setting: Setting::Native,
            },
            true,
        ),
        Spelling::Proven => {
            let (scale_x, scale_y) = sample_scale_for_count(samples);
            StoredGrid {
                raw: true,
                width: 8 * scale_x,
                height: 4 * scale_y,
            }
        }
    };
    let msaa_attachments = |samples: u32| -> Vec<vk::AttachmentDescription> {
        match spelling {
            Spelling::Mine => {
                let judged = colour_attachments(samples, false, true, true, false, false)
                    .expect("colour stands");
                let depth = super::super::state::depth_attachment(
                    &super::super::state::DepthAttachmentFacts {
                        load_depth: false,
                        store_depth: true,
                        preserve: true,
                        ..Default::default()
                    },
                )
                .expect("depth stands");
                let description =
                    |format: vk::Format,
                     ops: &AttachmentOps,
                     initial: vk::ImageLayout,
                     final_layout: vk::ImageLayout| {
                        vk::AttachmentDescription::default()
                            .format(format)
                            .samples(flag(ops.samples))
                            .load_op(vk::AttachmentLoadOp::from_raw(ops.load.word() as i32))
                            .store_op(vk::AttachmentStoreOp::from_raw(ops.store.word() as i32))
                            .stencil_load_op(vk::AttachmentLoadOp::from_raw(
                                ops.stencil_load.word() as i32,
                            ))
                            .stencil_store_op(vk::AttachmentStoreOp::from_raw(
                                ops.stencil_store.word() as i32,
                            ))
                            .initial_layout(initial)
                            .final_layout(final_layout)
                    };
                let mut attachments = vec![
                    description(
                        colour_format,
                        &judged.colour,
                        vk::ImageLayout::UNDEFINED,
                        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    ),
                    vk::AttachmentDescription::default()
                        .format(depth_format)
                        .samples(flag(samples))
                        .load_op(vk::AttachmentLoadOp::from_raw(depth.load.word() as i32))
                        .store_op(vk::AttachmentStoreOp::from_raw(depth.store.word() as i32))
                        .stencil_load_op(vk::AttachmentLoadOp::from_raw(
                            depth.stencil_load.word() as i32
                        ))
                        .stencil_store_op(vk::AttachmentStoreOp::from_raw(
                            depth.stencil_store.word() as i32,
                        ))
                        .initial_layout(vk::ImageLayout::UNDEFINED)
                        .final_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
                ];
                if let Some(resolve) = judged.resolve {
                    attachments.push(description(
                        colour_format,
                        &resolve.ops,
                        vk::ImageLayout::UNDEFINED,
                        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    ));
                }
                attachments
            }
            Spelling::Proven => pass_attachments(
                depth_format,
                ProvenColour::Unorm8,
                samples,
                false,
                false,
                true,
                true,
                false,
                false,
                true,
            ),
        }
    };
    let single_attachment = |format: vk::Format| {
        vk::AttachmentDescription::default()
            .format(format)
            .samples(vk::SampleCountFlags::TYPE_1)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
            .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .final_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
    };

    let colour_usage = vk::ImageUsageFlags::COLOR_ATTACHMENT
        | vk::ImageUsageFlags::SAMPLED
        | vk::ImageUsageFlags::TRANSFER_SRC;
    let depth_usage = vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
        | vk::ImageUsageFlags::SAMPLED
        | vk::ImageUsageFlags::TRANSFER_SRC;
    let (msaa4, msaa4_view) = ctx.image(
        8,
        4,
        colour_format,
        flag(4),
        colour_usage,
        vk::ImageAspectFlags::COLOR,
    );
    let (depth4, depth4_view) = ctx.image(
        8,
        4,
        depth_format,
        flag(4),
        depth_usage,
        vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
    );
    let depth4_depth_view = ctx.view(depth4, depth_format, vk::ImageAspectFlags::DEPTH);
    let depth4_stencil_view = ctx.view(depth4, depth_format, vk::ImageAspectFlags::STENCIL);
    let (resolve4, resolve4_view) = ctx.image(
        8,
        4,
        colour_format,
        flag(1),
        colour_usage,
        vk::ImageAspectFlags::COLOR,
    );
    let grid4 = stored(4);
    let (grid4_image, grid4_view) = ctx.image(
        grid4.width,
        grid4.height,
        colour_format,
        flag(1),
        colour_usage,
        vk::ImageAspectFlags::COLOR,
    );
    let (depth_grid_image, depth_grid_view) = ctx.image(
        16,
        8,
        depth_out_format,
        flag(1),
        colour_usage,
        vk::ImageAspectFlags::COLOR,
    );
    let (stencil_grid_image, stencil_grid_view) = ctx.image(
        16,
        8,
        stencil_out_format,
        flag(1),
        colour_usage,
        vk::ImageAspectFlags::COLOR,
    );
    let (single_image, single_view) = ctx.image(
        8,
        4,
        colour_format,
        flag(1),
        colour_usage,
        vk::ImageAspectFlags::COLOR,
    );
    let (_single_depth, single_depth_view) = ctx.image(
        8,
        4,
        depth_format,
        flag(1),
        depth_usage,
        vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
    );
    let (seed_grid, seed_grid_view) = ctx.image(
        16,
        8,
        colour_format,
        flag(1),
        vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
        vk::ImageAspectFlags::COLOR,
    );
    let (contract_colour, contract_colour_view) = ctx.image(
        8,
        4,
        colour_format,
        flag(4),
        colour_usage,
        vk::ImageAspectFlags::COLOR,
    );
    let (_contract_depth, contract_depth_view) = ctx.image(
        8,
        4,
        depth_format,
        flag(4),
        depth_usage,
        vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
    );
    let (contract_resolve, contract_resolve_view) = ctx.image(
        8,
        4,
        colour_format,
        flag(1),
        colour_usage,
        vk::ImageAspectFlags::COLOR,
    );
    let (contracted_grid_image, contracted_grid_view) = ctx.image(
        16,
        8,
        colour_format,
        flag(1),
        colour_usage,
        vk::ImageAspectFlags::COLOR,
    );

    let pass4 = ctx.render_pass(&msaa_attachments(4), true, true);
    let pass1 = ctx.render_pass(&msaa_attachments(1), true, false);
    let expand_pass = ctx.render_pass(&[single_attachment(colour_format)], false, false);
    let depth_expand_pass = ctx.render_pass(&[single_attachment(depth_out_format)], false, false);
    let stencil_expand_pass =
        ctx.render_pass(&[single_attachment(stencil_out_format)], false, false);
    let framebuffer4 = ctx.framebuffer(pass4, &[msaa4_view, depth4_view, resolve4_view], 8, 4);
    let grid4_fb = ctx.framebuffer(expand_pass, &[grid4_view], grid4.width, grid4.height);
    let depth_grid_fb = ctx.framebuffer(depth_expand_pass, &[depth_grid_view], 16, 8);
    let stencil_grid_fb = ctx.framebuffer(stencil_expand_pass, &[stencil_grid_view], 16, 8);
    let framebuffer1 = ctx.framebuffer(pass1, &[single_view, single_depth_view], 8, 4);
    let contract_fb = ctx.framebuffer(
        pass4,
        &[
            contract_colour_view,
            contract_depth_view,
            contract_resolve_view,
        ],
        8,
        4,
    );
    let contracted_grid_fb = ctx.framebuffer(expand_pass, &[contracted_grid_view], 16, 8);

    let triangle_module = ctx.module(
        "@vertex fn vs(@location(0) position: vec3<f32>) -> @builtin(position) vec4<f32> {\n\
         \x20   return vec4<f32>(position, 1.0);\n\
         }\n\
         @fragment fn fs() -> @location(0) vec4<f32> { return vec4<f32>(1.0, 0.0, 0.0, 1.0); }\n",
    );
    let expand_module4 = ctx.module(&match spelling {
        Spelling::Mine => expand_wgsl(4),
        Spelling::Proven => proven_expand_wgsl(4),
    });
    let depth_expand_module = ctx.module(&match spelling {
        Spelling::Mine => depth_expand_wgsl(4, true),
        Spelling::Proven => depth_convert_wgsl(
            DepthSampleSpec {
                plane: DepthPlane::Depth,
                base_format: 0x12,
                selector: 0,
            },
            4,
            true,
        ),
    });
    let stencil_expand_module = ctx.module(&match spelling {
        Spelling::Mine => depth_expand_wgsl(4, false),
        Spelling::Proven => depth_convert_wgsl(
            DepthSampleSpec {
                plane: DepthPlane::Stencil,
                base_format: 0x00,
                selector: 0,
            },
            4,
            true,
        ),
    });
    let contract_module = ctx.module(&match spelling {
        Spelling::Mine => contract_wgsl(4, true, ColourKind::Unorm8, false, 1),
        Spelling::Proven => proven_contract_wgsl(4, true),
    });
    let plain_layout = ctx.pipeline_layout(None);
    let binding0 = ctx.set_layout(0);
    let binding1 = ctx.set_layout(1);
    let sampled_layout = ctx.pipeline_layout(Some(binding0));
    let stencil_layout = ctx.pipeline_layout(Some(binding1));
    let triangle4 = ctx.pipeline(
        pass4,
        triangle_module,
        plain_layout,
        flag(4),
        false,
        true,
        true,
    );
    let triangle1 = ctx.pipeline(
        pass1,
        triangle_module,
        plain_layout,
        flag(1),
        false,
        true,
        true,
    );
    let expand4 = ctx.pipeline(
        expand_pass,
        expand_module4,
        sampled_layout,
        flag(1),
        false,
        false,
        false,
    );
    let depth_expand = ctx.pipeline(
        depth_expand_pass,
        depth_expand_module,
        sampled_layout,
        flag(1),
        false,
        false,
        false,
    );
    let stencil_expand = ctx.pipeline(
        stencil_expand_pass,
        stencil_expand_module,
        stencil_layout,
        flag(1),
        false,
        false,
        false,
    );
    let contract_shading = match spelling {
        Spelling::Mine => contract_spelling(4, true).sample_shading,
        Spelling::Proven => true,
    };
    let contract = ctx.pipeline(
        pass4,
        contract_module,
        sampled_layout,
        flag(4),
        contract_shading,
        false,
        false,
    );

    let expand4_set = ctx.descriptor(
        binding0,
        0,
        msaa4_view,
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
    );
    let depth_set = ctx.descriptor(
        binding0,
        0,
        depth4_depth_view,
        vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
    );
    let stencil_set = ctx.descriptor(
        binding1,
        1,
        depth4_stencil_view,
        vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
    );
    let contract_set = ctx.descriptor(
        binding0,
        0,
        seed_grid_view,
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
    );
    let contracted_expand_set = ctx.descriptor(
        binding0,
        0,
        contract_colour_view,
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
    );

    let mut vertex_bytes = Vec::new();
    for vertex in [[-1.0f32, -1.0, 0.25], [1.0, -1.0, 0.25], [-1.0, 1.0, 0.25]] {
        for value in vertex {
            vertex_bytes.extend_from_slice(&value.to_le_bytes());
        }
    }
    let (vertex_buffer, vertex_memory) = ctx.buffer(
        vertex_bytes.len() as u64,
        vk::BufferUsageFlags::VERTEX_BUFFER,
    );
    ctx.write(vertex_memory, &vertex_bytes);
    // Distinct stored samples, row-major: red, green
    // over blue, white, at every raster texel.
    let sample_colours = [
        [255u8, 0, 0, 255],
        [0, 255, 0, 255],
        [0, 0, 255, 255],
        [255, 255, 255, 255],
    ];
    let mut seed_bytes = Vec::new();
    for y in 0..8usize {
        for x in 0..16usize {
            seed_bytes.extend_from_slice(&sample_colours[(y % 2) * 2 + (x % 2)]);
        }
    }
    let (seed_buffer, seed_memory) =
        ctx.buffer(seed_bytes.len() as u64, vk::BufferUsageFlags::TRANSFER_SRC);
    ctx.write(seed_memory, &seed_bytes);
    let readback = |ctx: &mut Ctx, size: usize| {
        let (buffer, memory) = ctx.buffer(size as u64, vk::BufferUsageFlags::TRANSFER_DST);
        (buffer, memory, size)
    };
    let resolved4_out = readback(&mut ctx, 8 * 4 * 4);
    let expanded4_out = readback(&mut ctx, (grid4.width * grid4.height * 4) as usize);
    let depth_grid_out = readback(&mut ctx, 16 * 8 * 4);
    let stencil_grid_out = readback(&mut ctx, 16 * 8);
    let single_out = readback(&mut ctx, 8 * 4 * 4);
    let contracted_out = readback(&mut ctx, 8 * 4 * 4);
    let contracted_grid_out = readback(&mut ctx, 16 * 8 * 4);

    let command_pool = unsafe {
        ctx.device.create_command_pool(
            &vk::CommandPoolCreateInfo::default().queue_family_index(ctx.family),
            None,
        )
    }
    .expect("command pool");
    let command = unsafe {
        ctx.device.allocate_command_buffers(
            &vk::CommandBufferAllocateInfo::default()
                .command_pool(command_pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1),
        )
    }
    .expect("command")[0];
    let d = &ctx.device;
    let barrier = |image: vk::Image,
                   aspect: vk::ImageAspectFlags,
                   old: vk::ImageLayout,
                   new: vk::ImageLayout,
                   src_stage: vk::PipelineStageFlags,
                   dst_stage: vk::PipelineStageFlags,
                   src_access: vk::AccessFlags,
                   dst_access: vk::AccessFlags| {
        let barriers = [vk::ImageMemoryBarrier::default()
            .src_access_mask(src_access)
            .dst_access_mask(dst_access)
            .old_layout(old)
            .new_layout(new)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(image)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: aspect,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            })];
        unsafe {
            d.cmd_pipeline_barrier(
                command,
                src_stage,
                dst_stage,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &barriers,
            );
        }
    };
    let begin = |pass: vk::RenderPass,
                 framebuffer: vk::Framebuffer,
                 width: u32,
                 height: u32,
                 clears: &[vk::ClearValue]| {
        unsafe {
            d.cmd_begin_render_pass(
                command,
                &vk::RenderPassBeginInfo::default()
                    .render_pass(pass)
                    .framebuffer(framebuffer)
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D { width, height },
                    })
                    .clear_values(clears),
                vk::SubpassContents::INLINE,
            );
            d.cmd_set_viewport(
                command,
                0,
                &[vk::Viewport {
                    x: 0.0,
                    y: 0.0,
                    width: width as f32,
                    height: height as f32,
                    min_depth: 0.0,
                    max_depth: 1.0,
                }],
            );
            d.cmd_set_scissor(
                command,
                0,
                &[vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent: vk::Extent2D { width, height },
                }],
            );
        }
    };
    let fullscreen =
        |pipeline: vk::Pipeline, layout: vk::PipelineLayout, set: vk::DescriptorSet| unsafe {
            d.cmd_bind_pipeline(command, vk::PipelineBindPoint::GRAPHICS, pipeline);
            d.cmd_bind_descriptor_sets(
                command,
                vk::PipelineBindPoint::GRAPHICS,
                layout,
                0,
                &[set],
                &[],
            );
            d.cmd_draw(command, 3, 1, 0, 0);
            d.cmd_end_render_pass(command);
        };
    let copy_out =
        |image: vk::Image, width: u32, height: u32, out: (vk::Buffer, vk::DeviceMemory, usize)| {
            barrier(
                image,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                vk::AccessFlags::TRANSFER_READ,
            );
            let regions = [vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_extent(vk::Extent3D {
                    width,
                    height,
                    depth: 1,
                })];
            unsafe {
                d.cmd_copy_image_to_buffer(
                    command,
                    image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    out.0,
                    &regions,
                );
            }
        };
    let blue = vk::ClearValue {
        color: vk::ClearColorValue {
            float32: [0.0, 0.0, 1.0, 1.0],
        },
    };
    let black = vk::ClearValue {
        color: vk::ClearColorValue {
            float32: [0.0, 0.0, 0.0, 1.0],
        },
    };
    let depth_clear = vk::ClearValue {
        depth_stencil: vk::ClearDepthStencilValue {
            depth: 1.0,
            stencil: 0,
        },
    };

    unsafe { d.begin_command_buffer(command, &vk::CommandBufferBeginInfo::default()) }
        .expect("begin");
    // Upload the distinct stored grid.
    barrier(
        seed_grid,
        vk::ImageAspectFlags::COLOR,
        vk::ImageLayout::UNDEFINED,
        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        vk::PipelineStageFlags::TOP_OF_PIPE,
        vk::PipelineStageFlags::TRANSFER,
        vk::AccessFlags::empty(),
        vk::AccessFlags::TRANSFER_WRITE,
    );
    let seed_regions = [vk::BufferImageCopy::default()
        .image_subresource(vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        })
        .image_extent(vk::Extent3D {
            width: 16,
            height: 8,
            depth: 1,
        })];
    unsafe {
        d.cmd_copy_buffer_to_image(
            command,
            seed_buffer,
            seed_grid,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &seed_regions,
        );
    }
    barrier(
        seed_grid,
        vk::ImageAspectFlags::COLOR,
        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        vk::PipelineStageFlags::TRANSFER,
        vk::PipelineStageFlags::FRAGMENT_SHADER,
        vk::AccessFlags::TRANSFER_WRITE,
        vk::AccessFlags::SHADER_READ,
    );

    // The 4x triangle, its resolve, expansion and the
    // depth and stencil planes expanded per sample.
    begin(pass4, framebuffer4, 8, 4, &[blue, depth_clear, black]);
    unsafe {
        d.cmd_bind_pipeline(command, vk::PipelineBindPoint::GRAPHICS, triangle4);
        d.cmd_bind_vertex_buffers(command, 0, &[vertex_buffer], &[0]);
        d.cmd_draw(command, 3, 1, 0, 0);
        d.cmd_end_render_pass(command);
    }
    copy_out(resolve4, 8, 4, resolved4_out);
    barrier(
        msaa4,
        vk::ImageAspectFlags::COLOR,
        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
        vk::PipelineStageFlags::FRAGMENT_SHADER,
        vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
        vk::AccessFlags::SHADER_READ,
    );
    barrier(
        depth4,
        vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
        vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
        vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
        vk::PipelineStageFlags::FRAGMENT_SHADER,
        vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
        vk::AccessFlags::SHADER_READ,
    );
    begin(expand_pass, grid4_fb, grid4.width, grid4.height, &[black]);
    fullscreen(expand4, sampled_layout, expand4_set);
    copy_out(grid4_image, grid4.width, grid4.height, expanded4_out);
    begin(depth_expand_pass, depth_grid_fb, 16, 8, &[black]);
    fullscreen(depth_expand, sampled_layout, depth_set);
    copy_out(depth_grid_image, 16, 8, depth_grid_out);
    begin(stencil_expand_pass, stencil_grid_fb, 16, 8, &[black]);
    fullscreen(stencil_expand, stencil_layout, stencil_set);
    copy_out(stencil_grid_image, 16, 8, stencil_grid_out);

    // The single-sample triangle the resolve differs
    // from at the diagonal.
    begin(pass1, framebuffer1, 8, 4, &[blue, depth_clear]);
    unsafe {
        d.cmd_bind_pipeline(command, vk::PipelineBindPoint::GRAPHICS, triangle1);
        d.cmd_bind_vertex_buffers(command, 0, &[vertex_buffer], &[0]);
        d.cmd_draw(command, 3, 1, 0, 0);
        d.cmd_end_render_pass(command);
    }
    copy_out(single_image, 8, 4, single_out);

    // Contract the distinct grid per sample, resolve
    // it, and expand it back whole.
    begin(pass4, contract_fb, 8, 4, &[black, depth_clear, black]);
    fullscreen(contract, sampled_layout, contract_set);
    copy_out(contract_resolve, 8, 4, contracted_out);
    barrier(
        contract_colour,
        vk::ImageAspectFlags::COLOR,
        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
        vk::PipelineStageFlags::FRAGMENT_SHADER,
        vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
        vk::AccessFlags::SHADER_READ,
    );
    begin(expand_pass, contracted_grid_fb, 16, 8, &[black]);
    fullscreen(expand4, sampled_layout, contracted_expand_set);
    copy_out(contracted_grid_image, 16, 8, contracted_grid_out);

    unsafe { d.end_command_buffer(command) }.expect("end");
    let fence = unsafe { d.create_fence(&vk::FenceCreateInfo::default(), None) }.expect("fence");
    let commands = [command];
    let submits = [vk::SubmitInfo::default().command_buffers(&commands)];
    unsafe { d.queue_submit(ctx.queue, &submits, fence) }.expect("submit");
    unsafe { d.wait_for_fences(&[fence], true, u64::MAX) }.expect("wait");
    unsafe {
        d.destroy_fence(fence, None);
        d.destroy_command_pool(command_pool, None);
    }
    let pictures = Pictures {
        resolved4: ctx.read(resolved4_out.1, resolved4_out.2),
        expanded4: ctx.read(expanded4_out.1, expanded4_out.2),
        depth_grid: ctx.read(depth_grid_out.1, depth_grid_out.2),
        stencil_grid: ctx.read(stencil_grid_out.1, stencil_grid_out.2),
        single: ctx.read(single_out.1, single_out.2),
        contracted: ctx.read(contracted_out.1, contracted_out.2),
        contracted_grid: ctx.read(contracted_grid_out.1, contracted_grid_out.2),
    };
    ctx.destroy();
    Some(pictures)
}

#[test]
fn msaa_pictures_match_the_proven_spelling_exactly() {
    // Lavapipe carries one and four samples only, so
    // the 2x shapes dual-run pure and compile above;
    // the pictures here are the 4x and single-sample
    // spellings a device here can record.
    let _knob = knob_read_lock();
    let Some(mine) = render_pictures(Spelling::Mine) else {
        return;
    };
    let proven = render_pictures(Spelling::Proven).expect("device stood for both spellings");
    for (name, mine, theirs) in [
        ("resolved 4x", &mine.resolved4, &proven.resolved4),
        ("expanded 4x grid", &mine.expanded4, &proven.expanded4),
        ("single sample", &mine.single, &proven.single),
        ("contracted resolve", &mine.contracted, &proven.contracted),
        (
            "contracted grid",
            &mine.contracted_grid,
            &proven.contracted_grid,
        ),
        ("depth grid bytes", &mine.depth_grid, &proven.depth_grid),
        (
            "stencil grid bytes",
            &mine.stencil_grid,
            &proven.stencil_grid,
        ),
    ] {
        assert_eq!(mine, theirs, "{name} differs byte for byte");
    }
    // The resolve is the samples averaged, not the
    // single-sample picture: the diagonal carries
    // intermediate texels neither pure colour spells.
    assert_ne!(mine.resolved4, mine.single);
    assert!(
        mine.resolved4
            .chunks_exact(4)
            .any(|px| px[0] > 0 && px[0] < 255 && px[2] > 0 && px[2] < 255),
        "resolved diagonal averages covered and clear samples"
    );
    // The expanded grid keeps the samples distinct:
    // pure red and pure blue stand inside it.
    assert!(
        mine.expanded4
            .chunks_exact(4)
            .any(|px| px == [255, 0, 0, 255])
    );
    assert!(
        mine.expanded4
            .chunks_exact(4)
            .any(|px| px == [0, 0, 255, 255])
    );
    // The contracted distinct samples average in the
    // resolve and expand back to the seeded grid whole.
    let average = &mine.contracted[0..4];
    assert!(
        average[..3]
            .iter()
            .all(|channel| (126..=129).contains(channel)),
        "distinct samples averaged, not sample zero repeated: {average:?}"
    );
    let sample_colours = [
        [255u8, 0, 0, 255],
        [0, 255, 0, 255],
        [0, 0, 255, 255],
        [255, 255, 255, 255],
    ];
    let mut seeded = Vec::new();
    for y in 0..8usize {
        for x in 0..16usize {
            seeded.extend_from_slice(&sample_colours[(y % 2) * 2 + (x % 2)]);
        }
    }
    assert_eq!(mine.contracted_grid, seeded, "grid round trip exact");
    // The depth grid spells the triangle depth and the
    // clear, per sample; the stencil grid its replace
    // value and zero.
    let depths: std::collections::HashSet<u32> = mine
        .depth_grid
        .chunks_exact(4)
        .map(|word| u32::from_le_bytes(word.try_into().expect("word")))
        .collect();
    assert_eq!(
        depths,
        [0.25f32.to_bits(), 1.0f32.to_bits()].into_iter().collect(),
        "depth samples exact"
    );
    let stencils: std::collections::HashSet<u8> = mine.stencil_grid.iter().copied().collect();
    assert_eq!(
        stencils,
        [0u8, 90].into_iter().collect(),
        "stencil samples exact"
    );
    // The guest encoding of the expanded planes is the
    // DF32_S8 writeback's own bytes, both spellings.
    let encoded = encode_guest_depth(
        0x0006_6000,
        DepthFormat::D32S8,
        &mine.depth_grid,
        &mine.stencil_grid,
        16 * 8,
    )
    .expect("encoded");
    assert_eq!(encoded, mine.depth_grid);
}

/// Speed shape, run explicitly. Synthetic host bench:
/// one scene's sample count, stored grid and resolve
/// verdicts judged whole, refounded against the proven
/// gates composed as planning composes them. It prices
/// the judgement, not a guest scene: no guest draw
/// records through the foundation yet.
#[test]
#[ignore = "bench: run with --ignored"]
fn bench_msaa_judgement_against_proven() {
    let _knob = knob_read_lock();
    let facts = SceneSampleFacts {
        draws_anything: true,
        depth_only: false,
        raw64: false,
        guest_mode: 2,
        downscale: false,
    };
    let target = TargetGrid {
        width: 960,
        height: 544,
        guest_mode: 2,
        downscale: false,
        raw64: false,
        setting: Setting::Native,
    };
    let proven_target = RttTarget {
        data_addr: 0x1000,
        width: 960,
        height: 544,
        format: 0,
        gamma: false,
        msaa_downscale: false,
        multisample: 2,
        stride_px: 1920,
    };
    let rounds = 100_000;
    let start = std::time::Instant::now();
    let mut words = 0u64;
    for _ in 0..rounds {
        let samples = facts.judge(|| false, || Setting::Native).expect("judged");
        let grid = StoredGrid::assemble(std::hint::black_box(target), true);
        grid.judge_cap(4096).expect("cap");
        judge_framebuffer(
            samples,
            true,
            || Some(u32::MAX),
            u32::MAX,
            u32::MAX,
            u32::MAX,
        )
        .expect("framebuffer");
        let attachments =
            colour_attachments(samples, false, true, true, false, false).expect("attachments");
        words += std::hint::black_box(u64::from(
            samples + grid.width + attachments.resolve.expect("resolve").index,
        ));
    }
    let mine = start.elapsed();
    let start = std::time::Instant::now();
    for _ in 0..rounds {
        let samples = match SampleCountGate::assemble(true, false, ProvenColour::Unorm8)
            .verdict(|| false, || target_sample_count(2, false, MsaaMode::Native))
        {
            SampleCount::Samples(samples) => samples,
            _ => panic!("judged"),
        };
        // The stored grid arithmetic the raw judgement
        // spells, without the global knob read the
        // proven assembly makes per scene: the bench
        // prices the judgement, not the knob lock.
        let (scale_x, scale_y) = sample_scale_for_count(samples);
        let stored = (
            std::hint::black_box(proven_target.width) * scale_x,
            proven_target.height * scale_y,
        );
        assert!(!SceneLimitsGate::standing().stored_extent_refuses(stored.0, stored.1));
        assert!(
            !MsaaFramebufferGate {
                samples,
                sample_flag: sample_flags(samples),
                framebuffer_colour: vk::SampleCountFlags::TYPE_1
                    | vk::SampleCountFlags::TYPE_2
                    | vk::SampleCountFlags::TYPE_4,
                framebuffer_depth: vk::SampleCountFlags::TYPE_1
                    | vk::SampleCountFlags::TYPE_2
                    | vk::SampleCountFlags::TYPE_4,
                framebuffer_stencil: vk::SampleCountFlags::TYPE_1
                    | vk::SampleCountFlags::TYPE_2
                    | vk::SampleCountFlags::TYPE_4,
                has_stencil: true,
            }
            .refuses(|| {
                Some(
                    vk::SampleCountFlags::TYPE_1
                        | vk::SampleCountFlags::TYPE_2
                        | vk::SampleCountFlags::TYPE_4,
                )
            })
        );
        let attachments = pass_attachments(
            vk::Format::D32_SFLOAT_S8_UINT,
            ProvenColour::Unorm8,
            samples,
            false,
            false,
            true,
            true,
            false,
            false,
            true,
        );
        words += std::hint::black_box(u64::from(samples + stored.0) + attachments.len() as u64);
    }
    eprintln!(
        "msaa judgement x{rounds}: refounded {mine:?}, proven {:?} (words {words})",
        start.elapsed()
    );
}

#[test]
fn guest_multisample_spelling_matches_the_proven_pipeline_state() {
    assert_eq!(
        expand_spelling(),
        MultisampleSpelling {
            samples: 1,
            sample_shading: false,
            min_sample_shading: 0.0,
            alpha_to_coverage: false,
        }
    );
    for samples in [1u32, 2, 4] {
        for reads_dest in [false, true] {
            for dual_source in [false, true] {
                for fragment_elided in [false, true] {
                    for sample_rate in [false, true] {
                        // The proven composition: creation
                        // shades per sample only for a
                        // multisampled destination read the
                        // dual-source lowering did not take
                        // in a standing fragment, and
                        // planning refuses that read whole
                        // where the device cannot shade per
                        // sample.
                        let per_sample =
                            samples > 1 && reads_dest && !dual_source && !fragment_elided;
                        let calls = Cell::new(0);
                        let mine = guest_spelling(
                            samples,
                            reads_dest,
                            dual_source,
                            fragment_elided,
                            || {
                                calls.set(calls.get() + 1);
                                sample_rate
                            },
                        );
                        assert_eq!(calls.get(), usize::from(per_sample));
                        if per_sample && !sample_rate {
                            let refusal = mine.expect_err("refused whole");
                            assert_eq!(refusal.reason, IneligibleReason::DestinationBlend);
                            assert_eq!(refusal.detail, u64::from(samples));
                        } else {
                            let spelling = mine.expect("spelling stands");
                            assert_eq!(spelling.samples, samples);
                            assert_eq!(spelling.sample_shading, per_sample);
                            assert_eq!(
                                spelling.min_sample_shading,
                                if per_sample { 1.0 } else { 0.0 }
                            );
                            assert!(!spelling.alpha_to_coverage);
                        }
                    }
                }
            }
        }
    }
}
