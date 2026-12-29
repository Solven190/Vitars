//! Dual-run retained-surface shapes, written from zero
//! for the refounded renderer: the same held surfaces,
//! descriptors and chains through the proven judgements
//! and through `retained`, comparing every start,
//! resolution, retain verdict, coverage, injection and
//! sampled case exactly, and pixels on lavapipe where a
//! shape records. A difference here is a graphics
//! difference, never averaged away.

use std::sync::Arc;

use ash::vk;
use vitars_platform::gpu::{GxmTexture, RegionClip, RenderScene, RttTarget, TexelSeam, Texels};

use super::*;
use crate::vulkan::oracle_fixtures::{draw, knob_read_lock, scene};
use crate::vulkan::scene_chain_retention::{
    chain_readbacks as proven_readbacks, chain_retains as proven_retains,
    painted_region_small as proven_painted,
};
use crate::vulkan::scene_depth_store::{
    DepthStore, depth_guest_bytes as proven_depth_bytes,
    depth_writeback_superseded as proven_writeback_superseded, mark_superseded as proven_mark,
    resolve_depth as proven_resolve, stencil_guest_bytes as proven_stencil_bytes,
};
use crate::vulkan::scene_direct_sample::direct_sample as proven_direct;
use crate::vulkan::scene_draw_loop::rect_covers_window as proven_rect_covers;
use crate::vulkan::scene_draw_shape::{
    depth_store_ranges as proven_store_ranges, encode_is_identity, surface_kind,
};
use crate::vulkan::scene_mixed_overlay::{
    ByteWriter as ProvenWriter, judge_mixed_plane, mixed_overlay_plan as proven_mixed,
};
use crate::vulkan::scene_overlay_cover::{
    descriptor_tight_intersects_range as proven_desc_tight, overlay_covers as proven_covers,
    overlay_shape as proven_shape, row_intervals as proven_rows,
    surface_tight_intersects_descriptor as proven_surface_tight,
};
use crate::vulkan::scene_plan::ColourStart as ProvenStart;
use crate::vulkan::scene_plan_plane::{PlaneLayout, PlaneWriter as ProvenPlane};
use crate::vulkan::scene_plan_shape::{
    TargetSurface, colour_surface_overlaps, raw_msaa, surface_bytes as proven_surface_bytes,
    surface_pitch_px, target_bytes,
};
use crate::vulkan::scene_plan_surface::{
    DepthKey as ProvenDepthKey, SelfWindowSource as ProvenSource, depth_key_samples,
    depth_load_adopts,
};
use crate::vulkan::scene_retained_colour::ColourImage;
use crate::vulkan::scene_retained_targets::{DepthWritebackPlan, RetainedTargets};
use crate::vulkan::scene_self_window::{
    SelfDecision as ProvenDecision, classify as proven_classify, self_window_spec as proven_spec,
    self_wins as proven_wins,
};
use crate::vulkan::scene_target_encode::{decode_is_identity, raw_payload_is_identity};
use crate::vulkan::scene_target_spelling::{
    descriptor_bytes as proven_desc_bytes, descriptor_supported, encode_supported as proven_encode,
    guest_bytes_per_pixel as proven_bpp,
};
use crate::vulkan::scene_texture_shape::texture_guest_bytes;
use crate::vulkan::translate::ColourKind as ProvenKind;

fn kind_of(kind: ColourKind) -> ProvenKind {
    match kind {
        ColourKind::Unorm8 => ProvenKind::Unorm8,
        ColourKind::Srgb8 => ProvenKind::Srgb8,
        ColourKind::Float16 => ProvenKind::Float16,
        ColourKind::Raw64 => ProvenKind::Raw64,
    }
}

fn mine_kind(kind: ProvenKind) -> ColourKind {
    match kind {
        ProvenKind::Unorm8 => ColourKind::Unorm8,
        ProvenKind::Srgb8 => ColourKind::Srgb8,
        ProvenKind::Float16 => ColourKind::Float16,
        ProvenKind::Raw64 => ColourKind::Raw64,
    }
}

fn key(addr: u32, width: u32, height: u32) -> ColourKey {
    ColourKey {
        addr,
        width,
        height,
        stride_px: width,
        format: 0,
        gamma: false,
    }
}

fn surface(key: ColourKey) -> TargetSurface {
    TargetSurface {
        addr: key.addr,
        width: key.width,
        height: key.height,
        stride_px: key.stride_px,
        format: key.format,
        gamma: key.gamma,
    }
}

fn held(key: ColourKey) -> HeldColour {
    HeldColour {
        key,
        gpu: false,
        cpu: true,
        reference: false,
        direct_view: false,
    }
}

fn descriptor(addr: u32, width: u32, height: u32) -> SampleDescriptor {
    SampleDescriptor {
        addr,
        width,
        height,
        faces: 1,
        compressed: false,
        planar_yuv: false,
        raw_identity: true,
        supported: true,
        row_bytes: width * 4,
        base_format: 0x0c,
        selector: 0,
        seam_bytes: 4,
        seam: Seam::Byte,
        gamma: false,
        mips: false,
        float_chain: false,
        guest_unwritten: true,
    }
}

fn texture(desc: &SampleDescriptor) -> GxmTexture {
    GxmTexture {
        key: 1,
        data_addr: desc.addr,
        width: desc.width,
        height: desc.height,
        faces: desc.faces,
        rgba: Texels::ready(vec![0; 4]),
        texel: if desc.seam_bytes == 8 {
            TexelSeam::Rgba16Float
        } else {
            TexelSeam::Rgba8
        },
        base_format: desc.base_format,
        swizzle: desc.selector << 12,
        guest_bytes_unwritten: desc.guest_unwritten,
        row_bytes: desc.row_bytes,
        min_filter_linear: false,
        mag_filter_linear: false,
        addr_mode_u: 0,
        addr_mode_v: 0,
        lod_min: 0,
        gamma: desc.gamma,
        levels: 1,
        mip_filter: 0,
        compressed: None,
        raw: None,
        planar_yuv: None,
        guest_mips: None,
    }
}

#[test]
fn byte_tables_match_the_proven_spelling_exactly() {
    for base in 0..=0x1fu32 {
        assert_eq!(
            descriptor_bytes(base),
            proven_desc_bytes(base),
            "base {base:#x}"
        );
    }
    assert_eq!(descriptor_bytes(0x98), proven_desc_bytes(0x98));
    assert_eq!(descriptor_bytes(0x9a), proven_desc_bytes(0x9a));
    for word in 0..=0xffu32 {
        let format = word << 24;
        assert_eq!(
            guest_bytes_per_pixel(format),
            proven_bpp(format),
            "format {format:#x}"
        );
        for kind in [
            ColourKind::Unorm8,
            ColourKind::Srgb8,
            ColourKind::Float16,
            ColourKind::Raw64,
        ] {
            assert_eq!(
                encode_supported(kind, format),
                proven_encode(kind_of(kind), format),
                "encode {kind:?} {format:#x}"
            );
        }
    }
}

#[test]
fn colour_identity_matches_the_proven_surface_exactly() {
    let _knob = knob_read_lock();
    for multisample in [0u32, 1, 2, 3] {
        for downscale in [false, true] {
            for format in [0u32, 0x0100_0000, 0x2100_0000] {
                let target = RttTarget {
                    data_addr: 0x4000,
                    width: 16,
                    height: 8,
                    format,
                    gamma: true,
                    msaa_downscale: downscale,
                    multisample,
                    stride_px: 20,
                };
                let proven = TargetSurface::from(&target);
                let mine = ColourKey::of_target(&TargetFacts {
                    addr: target.data_addr,
                    width: target.width,
                    height: target.height,
                    stride_px: target.stride_px,
                    format: target.format,
                    gamma: target.gamma,
                    raw: raw_msaa(&target),
                    guest_mode: multisample,
                });
                assert_eq!(surface(mine), proven, "mode {multisample} down {downscale}");
                assert_eq!(mine.bytes(), proven_surface_bytes(&proven));
                assert_eq!(mine.bytes(), target_bytes(&target));
                assert_eq!(mine.pitch_px(), surface_pitch_px(&proven));
            }
        }
    }
    // Overlap pricing, including the unknown-format arm.
    for format in [0u32, 0x8080_0000, 0x0100_0000, 0x7000_0000] {
        let mine = ColourKey {
            format,
            stride_px: 4,
            ..key(0x1000, 8, 4)
        };
        let proven = surface(mine);
        assert_eq!(
            mine.bytes(),
            proven_surface_bytes(&proven),
            "format {format:#x}"
        );
        for (addr, range) in [
            (0, 16),
            (0x1000, 0),
            (0x0ff0, 16),
            (0x1080, 16),
            (0x2000, 16),
        ] {
            assert_eq!(
                mine.overlaps_range(addr, range),
                colour_surface_overlaps(addr, range, &proven),
                "overlap {addr:#x} {range}"
            );
        }
    }
}

fn proven_store(held: &[HeldColour]) -> RetainedTargets {
    let mut store = RetainedTargets::new();
    for surface_held in held {
        let gpu = surface_held.gpu.then(|| ColourImage {
            image: vk::Image::null(),
            memory: vk::DeviceMemory::null(),
            view: vk::ImageView::null(),
            present_view: vk::ImageView::null(),
            sample_views: [vk::ImageView::null(); 2],
            width: surface_held.key.width,
            height: surface_held.key.height,
            kind: ProvenKind::Unorm8,
            sampleable: true,
            initialized: true,
        });
        let cpu = surface_held
            .cpu
            .then(|| Arc::from(vec![0u8; surface_held.key.bytes() as usize]));
        store.record(
            surface(surface_held.key),
            gpu,
            cpu,
            surface_held.key.bytes() as usize,
            &mut |_| {},
        );
    }
    store
}

#[test]
fn colour_start_overlay_and_invalidate_match_the_proven_store() {
    let base = key(0x1000, 8, 4);
    let wider = key(0x1000, 16, 4);
    let neighbour = key(0x1080, 8, 4);
    let cases: Vec<Vec<HeldColour>> = vec![
        vec![],
        vec![held(base)],
        vec![HeldColour {
            gpu: true,
            cpu: true,
            ..held(base)
        }],
        vec![HeldColour {
            gpu: true,
            cpu: false,
            ..held(base)
        }],
        vec![HeldColour {
            cpu: false,
            ..held(base)
        }],
        vec![held(base), held(wider)],
        vec![held(wider), held(base)],
        vec![held(base), held(neighbour)],
        vec![held(neighbour), held(base)],
    ];
    for held_set in &cases {
        for clear_every in [false, true] {
            let mut store = proven_store(held_set);
            let proven = store.start(surface(base), [0.25; 4], clear_every);
            let mine = colour_start(base, held_set, clear_every);
            let proven_kind = match proven {
                ProvenStart::Clear(_) => ColourStart::Clear,
                ProvenStart::LoadGpu(_) => {
                    ColourStart::LoadGpu(held_set.iter().position(|h| h.key == base).expect("held"))
                }
                ProvenStart::LoadCpu(_) => {
                    ColourStart::LoadCpu(held_set.iter().position(|h| h.key == base).expect("held"))
                }
                ProvenStart::LoadSeed(_) => panic!("no seed in the store start"),
            };
            assert_eq!(mine, proven_kind, "held {held_set:?} clear {clear_every}");
        }
        // Overlay keys in record order.
        let mut store = proven_store(held_set);
        let proven_keys = store.sample_overlay_keys(0x1000, 0x100);
        let mine_keys: Vec<TargetSurface> = overlay_keys(held_set, 0x1000, 0x100)
            .iter()
            .map(|&at| surface(held_set[at].key))
            .collect();
        assert_eq!(mine_keys, proven_keys, "overlay {held_set:?}");
        // Invalidation, with and without the kept composite.
        for keep in [None, Some(0x1000), Some(0x1080)] {
            let mut store = proven_store(held_set);
            store.invalidate_range_except_addr(0x1000, 0x100, keep, &mut |_| {});
            let dropped = invalidate_colour(held_set, 0x1000, 0x100, keep);
            let remaining: Vec<TargetSurface> = held_set
                .iter()
                .enumerate()
                .filter(|(at, _)| !dropped.contains(at))
                .map(|(_, h)| surface(h.key))
                .collect();
            assert_eq!(store.entries.len(), remaining.len(), "keep {keep:?}");
            for key_left in &remaining {
                assert!(store.entries.contains_key(key_left), "keep {keep:?}");
            }
        }
    }
}

fn depth_key(addr: u32, samples: u32) -> DepthKey {
    DepthKey {
        addr,
        width: 8,
        height: 4,
        format_word: vk::Format::D32_SFLOAT_S8_UINT.as_raw(),
        samples,
    }
}

fn proven_depth_key(key: DepthKey) -> ProvenDepthKey {
    depth_key_samples(
        key.addr,
        key.width,
        key.height,
        vk::Format::from_raw(key.format_word),
        key.samples,
    )
}

#[test]
fn depth_resolution_matches_the_proven_hand_off() {
    let exact = depth_key(0x8000, 1);
    let other_count = depth_key(0x8000, 4);
    let other_format = DepthKey {
        format_word: vk::Format::D16_UNORM.as_raw(),
        ..exact
    };
    let elsewhere = depth_key(0x9000, 4);
    let sets: Vec<(Vec<HeldDepth>, Vec<HeldDepth>)> = vec![
        (vec![], vec![]),
        (
            vec![HeldDepth {
                key: exact,
                stencil_addr: 0,
            }],
            vec![],
        ),
        (
            vec![],
            vec![HeldDepth {
                key: exact,
                stencil_addr: 0,
            }],
        ),
        (
            vec![HeldDepth {
                key: exact,
                stencil_addr: 0,
            }],
            vec![HeldDepth {
                key: exact,
                stencil_addr: 0,
            }],
        ),
        (
            vec![HeldDepth {
                key: other_count,
                stencil_addr: 0,
            }],
            vec![],
        ),
        (
            vec![],
            vec![HeldDepth {
                key: other_format,
                stencil_addr: 0,
            }],
        ),
        (
            vec![HeldDepth {
                key: elsewhere,
                stencil_addr: 0,
            }],
            vec![],
        ),
        (
            vec![HeldDepth {
                key: other_count,
                stencil_addr: 0,
            }],
            vec![HeldDepth {
                key: exact,
                stencil_addr: 0,
            }],
        ),
    ];
    for (pending, committed) in &sets {
        for zls in [0u32, 0x2, 0x4, 0x6] {
            for load_addr in [0u32, 0x8000] {
                let mut proven_scene = scene(vec![draw([0.0; 4])]);
                proven_scene.depth_addr = 0x8000;
                proven_scene.depth_load_addr = load_addr;
                proven_scene.zls_control = zls;
                let mut proven_pending: DepthStore<u32> = DepthStore::new();
                for (at, held_depth) in pending.iter().enumerate() {
                    proven_pending.stage(
                        proven_depth_key(held_depth.key),
                        held_depth.stencil_addr,
                        at as u32,
                        16,
                        &mut |_| {},
                    );
                }
                let mut proven_committed: DepthStore<u32> = DepthStore::new();
                for (at, held_depth) in committed.iter().enumerate() {
                    proven_committed.record(
                        proven_depth_key(held_depth.key),
                        held_depth.stencil_addr,
                        100 + at as u32,
                        16,
                        &mut |_| {},
                    );
                }
                let proven = proven_resolve(
                    &proven_scene,
                    8,
                    4,
                    vk::Format::D32_SFLOAT_S8_UINT,
                    1,
                    true,
                    &proven_pending,
                    &proven_committed,
                );
                let load = (zls & 0x2 != 0).then_some(exact);
                let store = (zls & 0x4 != 0).then_some(exact);
                let mine = resolve_depth(load, store, pending, committed);
                assert_eq!(
                    mine.load.is_some(),
                    proven.intent.load.is_some(),
                    "zls {zls}"
                );
                assert_eq!(
                    mine.store.is_some(),
                    proven.intent.store.is_some(),
                    "zls {zls}"
                );
                assert_eq!(
                    mine.adopt,
                    depth_load_adopts(proven.intent.load, proven.intent.store),
                    "adopt zls {zls}"
                );
                match mine.source {
                    DepthSource::NotAsked => {
                        assert!(proven.load.is_none() && proven.mismatch.is_none())
                    }
                    DepthSource::Pending(at) => {
                        assert_eq!(proven.load.map(|(_, held)| *held), Some(at as u32))
                    }
                    DepthSource::Committed(at) => {
                        assert_eq!(proven.load.map(|(_, held)| *held), Some(100 + at as u32))
                    }
                    DepthSource::Cleared => {
                        assert!(proven.load.is_none() && proven.mismatch.is_none())
                    }
                    DepthSource::Mismatch => assert!(proven.mismatch.is_some()),
                }
            }
        }
    }
    // Guest extents and invalidation, plane by plane.
    for samples in [0u32, 1, 2, 4] {
        let key = depth_key(0x8000, samples);
        assert_eq!(
            key.depth_guest_bytes(),
            proven_depth_bytes(proven_depth_key(key))
        );
        assert_eq!(
            key.stencil_guest_bytes(),
            proven_stencil_bytes(proven_depth_key(key))
        );
    }
    let held_set = vec![
        HeldDepth {
            key: exact,
            stencil_addr: 0xa000,
        },
        HeldDepth {
            key: elsewhere,
            stencil_addr: 0,
        },
    ];
    for (addr, range) in [(0x8000, 16), (0xa000, 16), (0x9000, 16), (0x7000, 16)] {
        let mut store: DepthStore<u32> = DepthStore::new();
        for (at, held_depth) in held_set.iter().enumerate() {
            store.stage(
                proven_depth_key(held_depth.key),
                held_depth.stencil_addr,
                at as u32,
                16,
                &mut |_| {},
            );
        }
        store.invalidate_range(addr, range, &mut |_| {});
        let dropped = invalidate_depth(&held_set, addr, range, None);
        assert_eq!(
            store.entries.len(),
            held_set.len() - dropped.len(),
            "range {addr:#x}"
        );
    }
    // A new store retires what it overwrites.
    let mut store: DepthStore<u32> = DepthStore::new();
    for (at, held_depth) in held_set.iter().enumerate() {
        store.stage(
            proven_depth_key(held_depth.key),
            held_depth.stencil_addr,
            at as u32,
            16,
            &mut |_| {},
        );
    }
    store.stage(
        proven_depth_key(depth_key(0x8000, 4)),
        0xa000,
        9,
        16,
        &mut |_| {},
    );
    let retired = depth_store_retires(&held_set, depth_key(0x8000, 4), 0xa000);
    assert_eq!(store.entries.len(), held_set.len() - retired.len() + 1);
}

#[test]
fn superseded_marking_matches_the_proven_judgement() {
    let ranges = [(0x1000, 128), (0x2000, 128), (0, 0), (0x1080, 64)];
    for keep in [None, Some(0), Some(3)] {
        for (addr, range) in [(0x1000, 128), (0x1040, 16), (0x3000, 16), (0, 16)] {
            let mut mine = [true; 4];
            let mut proven = [true; 4];
            mark_superseded(&ranges, &mut mine, addr, range, keep);
            proven_mark(&ranges, &mut proven, addr, range, keep);
            assert_eq!(mine, proven, "keep {keep:?} addr {addr:#x}");
        }
    }
    // Writeback superseded, colour and depth writers.
    for guest_format in [0x0006_6000u32, 0x0126_6000, 0x0244_4000] {
        let plan = WritebackPlanes {
            depth_addr: 0x8000,
            stencil_addr: 0xa000,
            height: 4,
            stride_samples: 8,
            write_depth: true,
            write_stencil: true,
            guest_format,
        };
        let proven_plan = DepthWritebackPlan {
            depth_addr: plan.depth_addr,
            stencil_addr: plan.stencil_addr,
            width: 8,
            height: plan.height,
            stride_samples: plan.stride_samples,
            samples: 1,
            write_depth: true,
            write_stencil: true,
            guest_format,
        };
        let later_cases: Vec<Vec<LaterWrite>> = vec![
            vec![],
            vec![LaterWrite {
                colour: Some((0x8000, 128)),
                colour_draws: true,
                depth_ranges: None,
            }],
            vec![LaterWrite {
                colour: Some((0x8000, 128)),
                colour_draws: false,
                depth_ranges: None,
            }],
            vec![LaterWrite {
                colour: Some((0xa000, 32)),
                colour_draws: true,
                depth_ranges: None,
            }],
            vec![LaterWrite {
                colour: None,
                colour_draws: false,
                depth_ranges: Some([(0x8000, 128), (0, 0)]),
            }],
            vec![LaterWrite {
                colour: Some((0x4000, 128)),
                colour_draws: true,
                depth_ranges: None,
            }],
        ];
        for later in &later_cases {
            let proven_scenes: Vec<RenderScene> = later
                .iter()
                .map(|write| {
                    let mut later_scene = scene(if write.colour_draws {
                        vec![draw([0.0; 4])]
                    } else {
                        vec![]
                    });
                    later_scene.target = write.colour.map(|(addr, _)| RttTarget {
                        data_addr: addr,
                        width: 8,
                        height: 4,
                        format: 0,
                        gamma: false,
                        msaa_downscale: false,
                        multisample: 0,
                        stride_px: 8,
                    });
                    if let Some(ranges) = write.depth_ranges {
                        later_scene.depth_addr = ranges[0].0;
                        later_scene.zls_control = 0x4 | guest_format;
                        later_scene.stencil_addr = ranges[1].0;
                    }
                    later_scene
                })
                .collect();
            // The proven depth ranges spell from the scene;
            // spell mine from the same scene so the compared
            // judgement is the supersede walk itself.
            let mine_later: Vec<LaterWrite> = later
                .iter()
                .zip(&proven_scenes)
                .map(|(write, later_scene)| LaterWrite {
                    depth_ranges: proven_store_ranges(later_scene, true),
                    ..*write
                })
                .collect();
            assert_eq!(
                depth_writeback_superseded(&mine_later, &plan),
                proven_writeback_superseded(&proven_scenes, true, &proven_plan),
                "format {guest_format:#x} later {later:?}"
            );
        }
    }
}

fn chain_scene(
    addr: Option<u32>,
    width: u32,
    height: u32,
    raw_mode: u32,
    read_addr: Option<u32>,
    depth_store: Option<u32>,
) -> RenderScene {
    let mut chain = scene(vec![draw([0.0; 4])]);
    chain.target = addr.map(|data_addr| RttTarget {
        data_addr,
        width,
        height,
        format: 0,
        gamma: false,
        msaa_downscale: false,
        multisample: raw_mode,
        stride_px: width,
    });
    if let Some(read) = read_addr {
        let gxp = chain.draws[0].gxp.as_mut().expect("gxp");
        gxp.mem_windows = vec![(read, Arc::from(vec![0u8; 128]))];
    }
    if let Some(depth_addr) = depth_store {
        chain.depth_addr = depth_addr;
        chain.zls_control = 0x4 | 0x0006_6000;
        chain.stencil_addr = depth_addr + 0x2000;
    }
    chain
}

fn pass_facts(chain: &RenderScene) -> PassFacts {
    let _knob = knob_read_lock();
    PassFacts {
        target: chain.target.as_ref().map(|target| PassTarget {
            key: ColourKey::of_target(&TargetFacts {
                addr: target.data_addr,
                width: target.width,
                height: target.height,
                stride_px: target.stride_px,
                format: target.format,
                gamma: target.gamma,
                raw: raw_msaa(target),
                guest_mode: target.multisample,
            }),
            width: target.width,
            height: target.height,
            raw: raw_msaa(target),
        }),
        reads: chain
            .draws
            .iter()
            .filter_map(|draw| draw.gxp.as_ref())
            .flat_map(|gxp| {
                gxp.textures
                    .iter()
                    .chain(gxp.vertex_textures.iter())
                    .map(|bound| (bound.tex.data_addr, texture_guest_bytes(&bound.tex)))
                    .chain(
                        gxp.mem_windows
                            .iter()
                            .chain(gxp.frag_mem_windows.iter())
                            .map(|window| (window.0, window.1.len() as u64)),
                    )
                    .collect::<Vec<_>>()
            })
            .collect(),
        depth_store_ranges: proven_store_ranges(chain, true),
        last_draw: chain.draws.last().map(|draw| PaintFacts {
            clip_bounds: matches!(
                draw.region_clip.mode,
                RegionClip::OUTSIDE | RegionClip::INSIDE
            )
            .then_some(draw.region_clip.rect),
            viewport_disabled: draw.viewport_enable
                == vitars_platform::gpu::SCE_GXM_VIEWPORT_DISABLED,
            viewport: [
                draw.viewport[0],
                draw.viewport[1],
                draw.viewport[2],
                draw.viewport[3],
            ],
        }),
    }
}

#[test]
fn chain_retention_matches_the_proven_chain() {
    let _knob = knob_read_lock();
    let chains: Vec<Vec<RenderScene>> = vec![
        vec![],
        vec![chain_scene(Some(0x1000), 8, 4, 0, None, None)],
        vec![
            chain_scene(Some(0x1000), 64, 64, 0, None, None),
            chain_scene(Some(0x2000), 8, 4, 0, None, None),
        ],
        vec![
            chain_scene(Some(0x1000), 64, 64, 0, None, None),
            chain_scene(Some(0x1000), 8, 4, 0, None, None),
        ],
        vec![
            chain_scene(Some(0x1000), 8, 4, 2, None, None),
            chain_scene(Some(0x2000), 8, 4, 0, None, None),
        ],
        vec![
            chain_scene(Some(0x1000), 64, 64, 0, None, Some(0x1000)),
            chain_scene(Some(0x2000), 8, 4, 0, None, None),
        ],
        vec![
            chain_scene(Some(0x1000), 64, 64, 0, None, None),
            chain_scene(Some(0x2000), 8, 4, 0, Some(0x1000), None),
        ],
        vec![
            chain_scene(Some(0x1000), 64, 64, 0, None, None),
            chain_scene(None, 8, 4, 0, None, Some(0x1000)),
        ],
        vec![
            chain_scene(Some(0x1000), 8, 4, 0, None, None),
            chain_scene(None, 8, 4, 0, None, None),
        ],
    ];
    for chain in &chains {
        let passes: Vec<PassFacts> = chain.iter().map(pass_facts).collect();
        for cap in [0u32, 32, 4096] {
            assert_eq!(
                chain_readbacks(&passes, cap),
                proven_readbacks(chain, cap),
                "readbacks cap {cap}"
            );
        }
        assert_eq!(chain_retains(&passes), proven_retains(chain), "retains");
    }
    // Painted region: clip, viewport, disabled, non-finite.
    for (mode, rect, viewport, disabled) in [
        (
            RegionClip::OUTSIDE,
            [0, 0, 3, 3],
            [32.0, 32.0, 32.0, -32.0],
            false,
        ),
        (
            RegionClip::INSIDE,
            [0, 0, 63, 63],
            [4.0, 4.0, 4.0, -4.0],
            false,
        ),
        (RegionClip::NONE, [0, 0, 3, 3], [4.0, 4.0, 4.0, -4.0], false),
        (RegionClip::NONE, [0, 0, 3, 3], [4.0, 4.0, 4.0, -4.0], true),
        (
            RegionClip::NONE,
            [0, 0, 3, 3],
            [f32::NAN, 4.0, 4.0, -4.0],
            false,
        ),
    ] {
        let mut chain = vec![chain_scene(Some(0x1000), 64, 64, 0, None, None)];
        chain[0].draws[0].region_clip = RegionClip { mode, rect };
        chain[0].draws[0].viewport = [viewport[0], viewport[1], viewport[2], viewport[3], 0.5, 0.5];
        chain[0].draws[0].viewport_enable = if disabled {
            vitars_platform::gpu::SCE_GXM_VIEWPORT_DISABLED
        } else {
            1
        };
        let passes: Vec<PassFacts> = chain.iter().map(pass_facts).collect();
        let target = chain[0].target.as_ref().expect("target");
        for cap in [16u32, 64, 4096] {
            assert_eq!(
                painted_region_small(&passes, 0x1000, cap),
                proven_painted(&chain, target, cap),
                "painted mode {mode:#x} cap {cap}"
            );
        }
    }
}

#[test]
fn overlay_coverage_matches_the_proven_judgement() {
    let surfaces = [
        key(0x1000, 8, 4),
        ColourKey {
            stride_px: 16,
            ..key(0x2000, 8, 4)
        },
        ColourKey {
            format: 0x7000_0000,
            ..key(0x3000, 8, 4)
        },
    ];
    let proven_surfaces: Vec<TargetSurface> = surfaces.iter().map(|key| surface(*key)).collect();
    let descriptors = [
        descriptor(0x1000, 8, 4),
        descriptor(0x1000, 4, 2),
        descriptor(0x1010, 8, 4),
        descriptor(0x2000, 16, 4),
        descriptor(0x2000, 16, 5),
        descriptor(0x3000, 8, 4),
        descriptor(0x9000, 8, 4),
        SampleDescriptor {
            faces: 6,
            ..descriptor(0x1000, 8, 4)
        },
        SampleDescriptor {
            row_bytes: 16,
            ..descriptor(0x1000, 8, 4)
        },
        SampleDescriptor {
            base_format: 0x20,
            ..descriptor(0x1000, 8, 4)
        },
        descriptor(0x1000 + ANCHOR_SLACK + 16, 4, 1),
    ];
    for desc in &descriptors {
        let tex = texture(desc);
        let mut mine_desc = *desc;
        mine_desc.supported = descriptor_supported(&tex);
        mine_desc.raw_identity = raw_payload_is_identity(&tex);
        let proven = proven_shape(&tex, &proven_surfaces);
        let mine = overlay_shape(&mine_desc, &surfaces);
        assert_eq!(mine.is_some(), proven.is_some(), "shape {desc:?}");
        if let (Some(mine_shape), Some(proven_shape)) = (&mine, &proven) {
            assert_eq!(mine_shape.rows().collect::<Vec<_>>(), proven_shape.rows);
            assert_eq!(mine_shape.anchored, proven_shape.anchored);
            assert_eq!(mine_shape.desc_bpp, proven_shape.desc_bpp);
            assert_eq!(
                overlay_covers(mine_shape, &surfaces, &[]),
                proven_covers(proven_shape, &proven_surfaces, &[]),
                "covers {desc:?}"
            );
        }
        for key in &surfaces {
            assert_eq!(
                surface_tight_intersects_descriptor(&mine_desc, key),
                proven_surface_tight(&tex, &surface(*key)),
                "tight {desc:?} {key:?}"
            );
        }
        for (addr, bytes) in [(0x1000, 128), (0x1080, 16), (0, 16), (0x1000, 0)] {
            assert_eq!(
                descriptor_tight_intersects_range(&mine_desc, addr, bytes),
                proven_desc_tight(&tex, addr, bytes),
                "desc tight {addr:#x}"
            );
        }
    }
    // Row intervals and their budget.
    for (base, pitch, width, height, lo, hi) in [
        (0x1000u128, 64u128, 32u128, 4u32, 0x1000u128, 0x1100u128),
        (0x1000, 64, 32, 4, 0x1020, 0x1080),
        (0x1000, 0, 32, 4, 0x1000, 0x1100),
        (0x1000, 64, 0, 4, 0x1000, 0x1100),
        (0x1000, 64, 32, 0, 0x1000, 0x1100),
    ] {
        let mut mine_budget = 16usize;
        let mut proven_budget = 16usize;
        assert_eq!(
            row_intervals(base, pitch, width, height, lo, hi, &mut mine_budget)
                .map(|rows| rows.collect::<Vec<_>>()),
            proven_rows(base, pitch, width, height, lo, hi, &mut proven_budget),
        );
        assert_eq!(mine_budget, proven_budget);
    }
}

fn plane(addr: u32, guest_format: u32, tiled: bool) -> PlaneWriter {
    PlaneWriter {
        depth_addr: addr,
        stencil_addr: addr + 0x2000,
        width: 8,
        height: 4,
        stride_samples: 8,
        guest_format,
        tiled,
    }
}

fn proven_plane(writer: PlaneWriter) -> ProvenPlane {
    ProvenPlane {
        depth_addr: writer.depth_addr,
        stencil_addr: writer.stencil_addr,
        width: writer.width,
        height: writer.height,
        stride_samples: writer.stride_samples,
        guest_format: writer.guest_format,
        layout: if writer.tiled {
            PlaneLayout::Tiled
        } else {
            PlaneLayout::Linear
        },
    }
}

#[test]
fn mixed_overlay_matches_the_proven_plan() {
    let surfaces = [key(0x1000, 8, 4)];
    let proven_surfaces = vec![surface(surfaces[0])];
    let desc = descriptor(0x1000, 8, 5);
    let tex = texture(&desc);
    let writers_cases: Vec<Vec<ByteWriter>> = vec![
        vec![ByteWriter::Colour(0)],
        vec![
            ByteWriter::Colour(0),
            ByteWriter::Plane {
                ranges: plane(0x1080, 0x0006_6000, false).ranges(),
                writer: Some(plane(0x1080, 0x0006_6000, false)),
            },
        ],
        vec![
            ByteWriter::Plane {
                ranges: plane(0x1080, 0x0006_6000, false).ranges(),
                writer: Some(plane(0x1080, 0x0006_6000, false)),
            },
            ByteWriter::Colour(0),
        ],
        vec![
            ByteWriter::Colour(0),
            ByteWriter::Plane {
                ranges: [(0x1080, 128), (0, 0)],
                writer: None,
            },
        ],
        vec![
            ByteWriter::Colour(0),
            ByteWriter::Plane {
                ranges: plane(0x1080, 0x0006_6000, true).ranges(),
                writer: Some(plane(0x1080, 0x0006_6000, true)),
            },
        ],
        vec![ByteWriter::Plane {
            ranges: plane(0x1000, 0x0006_6000, false).ranges(),
            writer: Some(plane(0x1000, 0x0006_6000, false)),
        }],
    ];
    for writers in &writers_cases {
        let proven_writers: Vec<ProvenWriter> = writers
            .iter()
            .map(|writer| match writer {
                ByteWriter::Colour(at) => ProvenWriter::Colour(*at),
                ByteWriter::Plane { ranges, writer } => ProvenWriter::Plane {
                    ranges: *ranges,
                    writer: writer.map(proven_plane),
                },
            })
            .collect();
        let mine = mixed_overlay_plan(&desc, &surfaces, writers);
        let proven = proven_mixed(&tex, &proven_surfaces, &proven_writers);
        assert_eq!(mine.is_some(), proven.is_some(), "mixed {writers:?}");
        if let (Some((mine_plan, _)), Some((proven_plan, _))) = (&mine, &proven) {
            assert_eq!(mine_plan.injections.len(), proven_plan.injections.len());
            for (mine_injection, proven_injection) in
                mine_plan.injections.iter().zip(&proven_plan.injections)
            {
                assert_eq!(mine_injection.stencil, proven_injection.stencil);
                assert_eq!(mine_injection.segments, proven_injection.segments);
                assert_eq!(
                    mine_injection.writer.depth_addr,
                    proven_injection.writer.depth_addr
                );
            }
        }
        // The mixed gate: plane intersection and refusal.
        let range = texture_guest_bytes(&tex);
        let gate = judge_mixed_plane(&tex, range, false, false, &proven_surfaces, &proven_writers);
        assert_eq!(
            plane_intersects(&desc, range, writers),
            gate.as_ref()
                .map(|(intersects, _, _, _)| *intersects)
                .unwrap_or(true),
            "plane intersects {writers:?}"
        );
        if plane_intersects(&desc, range, writers) && mine.is_none() {
            assert!(gate.is_err(), "unspelled plane byte refuses {writers:?}");
        }
    }
    // Plane writer spellings.
    for guest_format in [
        0x0002_2000u32,
        0x0006_6000,
        0x0126_6000,
        0x0244_4000,
        0x0004_4000,
    ] {
        for tiled in [false, true] {
            let mine = plane(0x8000, guest_format, tiled);
            let proven = proven_plane(mine);
            assert_eq!(mine.depth_sample_bytes(), proven.depth_sample_bytes());
            assert_eq!(mine.has_stencil_plane(), proven.has_stencil_plane());
            assert_eq!(mine.ranges(), proven.ranges());
            assert_eq!(
                mine.tiled_origin_bytes(false),
                proven.tiled_origin_bytes(false)
            );
            assert_eq!(
                mine.tiled_origin_bytes(true),
                proven.tiled_origin_bytes(true)
            );
        }
    }
}


#[test]
fn mixed_overlay_shapes_match_the_proven_plan() {
    // The shapes the guest serving spells, judged whole
    // against the proven plan: every guest plane format
    // in a depth tail, a stencil tail, a plane over the
    // colour rows and colour over the plane, a differing
    // pitch walking into the plane, stride padding past
    // the grace, a tiled writer past its origin segment,
    // no colour touch, and both caps.
    let surfaces = [key(0x1000, 8, 4)];
    let tail = descriptor(0x1000, 8, 5);
    let exact = descriptor(0x1000, 8, 4);
    let writer = |plane: PlaneWriter| ByteWriter::Plane {
        ranges: plane.ranges(),
        writer: Some(plane),
    };
    let mut cases: Vec<(SampleDescriptor, Vec<ColourKey>, Vec<ByteWriter>, &str)> = Vec::new();
    for guest_format in [
        0x0002_2000u32,
        0x0006_6000,
        0x000E_E000,
        0x0126_6000,
        0x0244_4000,
        0x0004_4000,
        0x000C_C000,
    ] {
        cases.push((
            tail,
            surfaces.to_vec(),
            vec![
                ByteWriter::Colour(0),
                writer(plane(0x1080, guest_format, false)),
            ],
            "depth tail format",
        ));
    }
    let mut stencil_tail = plane(0x6000, 0x0006_6000, false);
    stencil_tail.stencil_addr = 0x1080;
    cases.push((
        tail,
        surfaces.to_vec(),
        vec![ByteWriter::Colour(0), writer(stencil_tail)],
        "stencil tail",
    ));
    cases.push((
        exact,
        surfaces.to_vec(),
        vec![
            ByteWriter::Colour(0),
            writer(plane(0x1040, 0x0006_6000, false)),
        ],
        "plane over colour rows",
    ));
    cases.push((
        exact,
        surfaces.to_vec(),
        vec![
            writer(plane(0x1040, 0x0006_6000, false)),
            ByteWriter::Colour(0),
        ],
        "colour over plane rows",
    ));
    cases.push((
        SampleDescriptor {
            row_bytes: 48,
            ..descriptor(0x1000, 4, 4)
        },
        surfaces.to_vec(),
        vec![
            ByteWriter::Colour(0),
            writer(plane(0x1080, 0x0006_6000, false)),
        ],
        "differing pitch into the plane",
    ));
    let mut padded = plane(0x1080, 0x0006_6000, false);
    padded.stride_samples = 32;
    cases.push((
        descriptor(0x1000, 8, 6),
        surfaces.to_vec(),
        vec![ByteWriter::Colour(0), writer(padded)],
        "stride padding past the grace",
    ));
    cases.push((
        descriptor(0x1000, 8, 6),
        surfaces.to_vec(),
        vec![
            ByteWriter::Colour(0),
            writer(plane(0x1080, 0x0006_6000, true)),
        ],
        "tiled past the origin segment",
    ));
    cases.push((
        descriptor(0x1080, 8, 4),
        surfaces.to_vec(),
        vec![writer(plane(0x1080, 0x0006_6000, false))],
        "no colour touch",
    ));
    let big_plane = PlaneWriter {
        depth_addr: 0x1000,
        stencil_addr: 0x90000,
        width: 256,
        height: 256,
        stride_samples: 256,
        guest_format: 0x0004_4000,
        tiled: false,
    };
    cases.push((
        descriptor(0x1000, 256, 256),
        vec![key(0x1000, 256, 256)],
        vec![ByteWriter::Colour(0), writer(big_plane)],
        "past the byte cap",
    ));
    let many_segments = PlaneWriter {
        depth_addr: 0x90000,
        stencil_addr: 0x1000,
        width: 1,
        height: 17000,
        stride_samples: 4,
        guest_format: 0x0002_2000,
        tiled: false,
    };
    cases.push((
        descriptor(0x1000, 1, 17000),
        vec![key(0x1000, 1, 17000)],
        vec![ByteWriter::Colour(0), writer(many_segments)],
        "past the segment cap",
    ));
    for (desc, surfaces, writers, what) in &cases {
        let tex = texture(desc);
        let proven_surfaces: Vec<TargetSurface> =
            surfaces.iter().map(|key| surface(*key)).collect();
        let proven_writers: Vec<ProvenWriter> = writers
            .iter()
            .map(|writer| match writer {
                ByteWriter::Colour(at) => ProvenWriter::Colour(*at),
                ByteWriter::Plane { ranges, writer } => ProvenWriter::Plane {
                    ranges: *ranges,
                    writer: writer.map(proven_plane),
                },
            })
            .collect();
        let mine = mixed_overlay_plan(desc, surfaces, writers);
        let proven = proven_mixed(&tex, &proven_surfaces, &proven_writers);
        assert_eq!(mine.is_some(), proven.is_some(), "{what} stands");
        if let (Some((mine_plan, _)), Some((proven_plan, _))) = (&mine, &proven) {
            assert_eq!(
                mine_plan.injections.len(),
                proven_plan.injections.len(),
                "{what} injection count"
            );
            for (mine_injection, proven_injection) in
                mine_plan.injections.iter().zip(&proven_plan.injections)
            {
                assert_eq!(mine_injection.stencil, proven_injection.stencil, "{what}");
                assert_eq!(
                    mine_injection.segments, proven_injection.segments,
                    "{what} segments"
                );
            }
        }
    }
}

#[test]
fn self_window_and_direct_match_the_proven_judgement() {
    for written in [false, true] {
        for under in [false, true] {
            for earlier in [false, true] {
                for scene_start in [false, true] {
                    let mine = classify_self_window(written, under, earlier, scene_start);
                    let proven = proven_classify(written, under, earlier, scene_start);
                    let proven_mine = match proven {
                        ProvenDecision::KeepEarlier => SelfDecision::KeepEarlier,
                        ProvenDecision::Convert(ProvenSource::Start) => {
                            SelfDecision::Convert(SelfWindowSource::Start)
                        }
                        ProvenDecision::Convert(ProvenSource::Live) => {
                            SelfDecision::Convert(SelfWindowSource::Live)
                        }
                    };
                    assert_eq!(mine, proven_mine);
                    assert_eq!(
                        self_window_wins(written, under, scene_start),
                        proven_wins(written, under, scene_start)
                    );
                }
            }
        }
    }
    // Direct sample over spellings.
    let cases: Vec<(SampleDescriptor, ColourKey)> = vec![
        (descriptor(0x1000, 8, 4), key(0x1000, 8, 4)),
        (
            descriptor(0x1000, 8, 4),
            ColourKey {
                gamma: true,
                ..key(0x1000, 8, 4)
            },
        ),
        (
            SampleDescriptor {
                base_format: 0x1a,
                seam_bytes: 4,
                seam: Seam::Byte,
                ..descriptor(0x1000, 8, 4)
            },
            ColourKey {
                format: 0x2100_0000,
                ..key(0x1000, 8, 4)
            },
        ),
        (
            SampleDescriptor {
                base_format: 0x1b,
                seam_bytes: 8,
                seam: Seam::Half,
                row_bytes: 64,
                ..descriptor(0x1000, 8, 4)
            },
            ColourKey {
                format: 0x0100_0000,
                ..key(0x1000, 8, 4)
            },
        ),
        (descriptor(0x2000, 8, 4), key(0x1000, 8, 4)),
        (
            SampleDescriptor {
                faces: 6,
                ..descriptor(0x1000, 8, 4)
            },
            key(0x1000, 8, 4),
        ),
        (
            SampleDescriptor {
                row_bytes: 64,
                ..descriptor(0x1000, 8, 4)
            },
            key(0x1000, 8, 4),
        ),
    ];
    for (desc, key) in &cases {
        let mut tex = texture(desc);
        if desc.base_format == 0x1e {
            tex.texel = TexelSeam::Rg32Float;
        }
        let proven_surface = surface(*key);
        let kind = mine_kind(surface_kind(&proven_surface));
        let (own_word, own_exact) =
            vitars_platform::gpu::color_format_to_texture_format(key.format);
        let own = OwnSpelling {
            base_format: own_word >> 24,
            selector: (own_word >> 12) & 0x7,
            exact: own_exact,
        };
        let mut mine_desc = *desc;
        mine_desc.supported = descriptor_supported(&tex);
        mine_desc.raw_identity = raw_payload_is_identity(&tex);
        // Mips and float chain stand off in these spellings:
        // one declared level, no guest chain.
        assert_eq!(
            direct_sample(
                &mine_desc,
                key,
                own,
                decode_is_identity(&tex),
                encode_is_identity(kind_of(kind), key.format),
            ),
            proven_direct(&tex, &proven_surface),
            "direct {desc:?} {key:?}"
        );
    }
}

#[test]
fn sampled_case_order_and_materialisation_escape() {
    let base = SampleFacts {
        held: true,
        covers: true,
        ..SampleFacts::default()
    };
    assert_eq!(
        judge_sample_case(&base, Materialisation::default()),
        SampleCase::OverlayCpu(Materialisation::default())
    );
    assert_eq!(
        judge_sample_case(
            &SampleFacts {
                reads_dest: true,
                dest_input: true,
                ..base
            },
            Materialisation::default()
        ),
        SampleCase::DestInput
    );
    assert_eq!(
        judge_sample_case(
            &SampleFacts {
                self_window: Some(SelfDecision::Convert(SelfWindowSource::Live)),
                direct: Some(0),
                ..base
            },
            Materialisation::default()
        ),
        SampleCase::SelfWindow(SelfWindowSource::Live)
    );
    assert_eq!(
        judge_sample_case(
            &SampleFacts {
                plane_intersects: true,
                direct: Some(0),
                ..base
            },
            Materialisation::default()
        ),
        SampleCase::Refuse,
        "a plane byte no plan spells refuses before colour"
    );
    assert_eq!(
        judge_sample_case(
            &SampleFacts {
                plane_intersects: true,
                mixed: Some(true),
                ..base
            },
            Materialisation::default()
        ),
        SampleCase::Mixed
    );
    assert_eq!(
        judge_sample_case(
            &SampleFacts {
                held: false,
                ..base
            },
            Materialisation::default()
        ),
        SampleCase::Leave
    );
    assert_eq!(
        judge_sample_case(
            &SampleFacts {
                covers: false,
                ..base
            },
            Materialisation::default()
        ),
        SampleCase::Refuse
    );
    // Materialisation: only touching GPU-only surfaces cross.
    let desc = descriptor(0x1000, 8, 4);
    let held_set = vec![
        HeldColour {
            gpu: true,
            cpu: false,
            reference: true,
            ..held(key(0x1000, 8, 4))
        },
        HeldColour {
            gpu: true,
            cpu: true,
            reference: true,
            ..held(key(0x1000, 4, 4))
        },
        HeldColour {
            gpu: true,
            cpu: false,
            reference: false,
            ..held(key(0x9000, 8, 4))
        },
    ];
    let escape = materialisation_needed(&desc, &held_set, true);
    assert!(escape.noted);
    assert_eq!(escape.needed, vec![0]);
    assert_eq!(
        materialisation_needed(&desc, &held_set, false),
        Materialisation::default(),
        "no cover, no crossing"
    );
    // Direct candidate: a later touching surface blocks it.
    let direct_held = vec![
        HeldColour {
            direct_view: true,
            ..held(key(0x1000, 8, 4))
        },
        held(key(0x1000, 4, 4)),
    ];
    assert_eq!(direct_candidate(&desc, &direct_held, |_| true), None);
    assert_eq!(
        direct_candidate(&desc, &direct_held[..1], |_| true),
        Some(0)
    );
}

// Lavapipe pictures: retained colour load, depth
// FORCE load, and a retained sample against its
// materialised CPU bytes, each recorded under the
// refounded verdict and the proven verdict and read
// back exact.

struct Dev {
    // The loader stays loaded for the device's whole life.
    _entry: ash::Entry,
    instance: ash::Instance,
    device: ash::Device,
    queue: vk::Queue,
    family: u32,
    memory: vk::PhysicalDeviceMemoryProperties,
    images: Vec<(vk::Image, vk::DeviceMemory, vk::ImageView)>,
    buffers: Vec<(vk::Buffer, vk::DeviceMemory)>,
}

impl Dev {
    fn open() -> Option<Self> {
        let required = std::env::var("VITARS_REQUIRE_VULKAN").is_ok_and(|value| {
            !matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "0" | "false" | "no" | "off"
            )
        });
        let entry = match unsafe { ash::Entry::load() } {
            Ok(entry) => entry,
            Err(why) => {
                assert!(!required, "Vulkan required but loader failed: {why}");
                return None;
            }
        };
        let instance = unsafe {
            entry.create_instance(
                &vk::InstanceCreateInfo::default().application_info(
                    &vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_0),
                ),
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
        let Some((physical, family)) = found else {
            assert!(!required, "Vulkan required but no graphics device");
            unsafe { instance.destroy_instance(None) };
            return None;
        };
        let priorities = [1.0f32];
        let device = unsafe {
            instance.create_device(
                physical,
                &vk::DeviceCreateInfo::default().queue_create_infos(&[
                    vk::DeviceQueueCreateInfo::default()
                        .queue_family_index(family)
                        .queue_priorities(&priorities),
                ]),
                None,
            )
        }
        .expect("device");
        let queue = unsafe { device.get_device_queue(family, 0) };
        let memory = unsafe { instance.get_physical_device_memory_properties(physical) };
        Some(Self {
            _entry: entry,
            instance,
            device,
            queue,
            family,
            memory,
            images: Vec::new(),
            buffers: Vec::new(),
        })
    }

    fn allocate(&self, requirements: vk::MemoryRequirements, host: bool) -> vk::DeviceMemory {
        let wanted = if host {
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT
        } else {
            vk::MemoryPropertyFlags::DEVICE_LOCAL
        };
        let index = (0..self.memory.memory_type_count)
            .find(|i| {
                requirements.memory_type_bits & (1 << i) != 0
                    && self.memory.memory_types[*i as usize]
                        .property_flags
                        .contains(wanted)
            })
            .expect("memory type");
        unsafe {
            self.device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(requirements.size)
                    .memory_type_index(index),
                None,
            )
        }
        .expect("memory")
    }

    fn image(
        &mut self,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
        aspect: vk::ImageAspectFlags,
    ) -> (vk::Image, vk::ImageView) {
        let image = unsafe {
            self.device.create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(format)
                    .extent(vk::Extent3D {
                        width: 8,
                        height: 4,
                        depth: 1,
                    })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(usage)
                    .initial_layout(vk::ImageLayout::UNDEFINED),
                None,
            )
        }
        .expect("image");
        let memory = self.allocate(
            unsafe { self.device.get_image_memory_requirements(image) },
            false,
        );
        unsafe { self.device.bind_image_memory(image, memory, 0) }.expect("bind image");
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
        self.images.push((image, memory, view));
        (image, view)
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
            true,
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

    fn submit(&self, record: impl FnOnce(vk::CommandBuffer)) {
        let pool = unsafe {
            self.device.create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(self.family),
                None,
            )
        }
        .expect("pool");
        let cmd = unsafe {
            self.device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
        }
        .expect("cmd")[0];
        unsafe {
            self.device
                .begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())
                .expect("begin");
        }
        record(cmd);
        unsafe { self.device.end_command_buffer(cmd) }.expect("end");
        let fence = unsafe {
            self.device
                .create_fence(&vk::FenceCreateInfo::default(), None)
        }
        .expect("fence");
        unsafe {
            self.device
                .queue_submit(
                    self.queue,
                    &[vk::SubmitInfo::default().command_buffers(&[cmd])],
                    fence,
                )
                .expect("submit");
            self.device
                .wait_for_fences(&[fence], true, u64::MAX)
                .expect("fence wait");
            self.device.destroy_fence(fence, None);
            self.device.destroy_command_pool(pool, None);
        }
    }

    fn barrier(
        &self,
        cmd: vk::CommandBuffer,
        image: vk::Image,
        aspect: vk::ImageAspectFlags,
        old: vk::ImageLayout,
        new: vk::ImageLayout,
    ) {
        let barriers = [vk::ImageMemoryBarrier::default()
            .image(image)
            .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
            .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
            .old_layout(old)
            .new_layout(new)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: aspect,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            })];
        unsafe {
            self.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &barriers,
            );
        }
    }

    /// One colour pass over `view`: clear or load, store,
    /// with an optional half-width clear attachment.
    fn colour_pass(
        &self,
        view: vk::ImageView,
        load: bool,
        clear: [f32; 4],
        half_clear: Option<[f32; 4]>,
    ) {
        let attachment = vk::AttachmentDescription::default()
            .format(vk::Format::R8G8B8A8_UNORM)
            .samples(vk::SampleCountFlags::TYPE_1)
            .load_op(if load {
                vk::AttachmentLoadOp::LOAD
            } else {
                vk::AttachmentLoadOp::CLEAR
            })
            .store_op(vk::AttachmentStoreOp::STORE)
            .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
            .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
            .initial_layout(if load {
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
            } else {
                vk::ImageLayout::UNDEFINED
            })
            .final_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL);
        let colour_refs = [vk::AttachmentReference::default()
            .attachment(0)
            .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
        let subpass = vk::SubpassDescription::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .color_attachments(&colour_refs);
        let pass = unsafe {
            self.device.create_render_pass(
                &vk::RenderPassCreateInfo::default()
                    .attachments(&[attachment])
                    .subpasses(&[subpass]),
                None,
            )
        }
        .expect("pass");
        let framebuffer = unsafe {
            self.device.create_framebuffer(
                &vk::FramebufferCreateInfo::default()
                    .render_pass(pass)
                    .attachments(&[view])
                    .width(8)
                    .height(4)
                    .layers(1),
                None,
            )
        }
        .expect("framebuffer");
        self.submit(|cmd| {
            let clear_values = [vk::ClearValue {
                color: vk::ClearColorValue { float32: clear },
            }];
            unsafe {
                self.device.cmd_begin_render_pass(
                    cmd,
                    &vk::RenderPassBeginInfo::default()
                        .render_pass(pass)
                        .framebuffer(framebuffer)
                        .render_area(vk::Rect2D {
                            offset: vk::Offset2D { x: 0, y: 0 },
                            extent: vk::Extent2D {
                                width: 8,
                                height: 4,
                            },
                        })
                        .clear_values(&clear_values),
                    vk::SubpassContents::INLINE,
                );
                if let Some(half) = half_clear {
                    let clears = [vk::ClearAttachment::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .color_attachment(0)
                        .clear_value(vk::ClearValue {
                            color: vk::ClearColorValue { float32: half },
                        })];
                    let rects = [vk::ClearRect {
                        rect: vk::Rect2D {
                            offset: vk::Offset2D { x: 0, y: 0 },
                            extent: vk::Extent2D {
                                width: 4,
                                height: 4,
                            },
                        },
                        base_array_layer: 0,
                        layer_count: 1,
                    }];
                    self.device.cmd_clear_attachments(cmd, &clears, &rects);
                }
                self.device.cmd_end_render_pass(cmd);
            }
        });
        unsafe {
            self.device.destroy_framebuffer(framebuffer, None);
            self.device.destroy_render_pass(pass, None);
        }
    }

    fn read_colour(&mut self, image: vk::Image) -> Vec<u8> {
        let (buffer, memory) = self.buffer(8 * 4 * 4, vk::BufferUsageFlags::TRANSFER_DST);
        self.submit(|cmd| {
            self.barrier(
                cmd,
                image,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            );
            let copies = [vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_extent(vk::Extent3D {
                    width: 8,
                    height: 4,
                    depth: 1,
                })];
            unsafe {
                self.device.cmd_copy_image_to_buffer(
                    cmd,
                    image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    buffer,
                    &copies,
                );
            }
            self.barrier(
                cmd,
                image,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            );
        });
        self.read(memory, 8 * 4 * 4)
    }

    fn destroy(mut self) {
        unsafe {
            self.device.device_wait_idle().expect("idle");
            for (buffer, memory) in self.buffers.drain(..) {
                self.device.destroy_buffer(buffer, None);
                self.device.free_memory(memory, None);
            }
            for (image, memory, view) in self.images.drain(..) {
                self.device.destroy_image_view(view, None);
                self.device.destroy_image(image, None);
                self.device.free_memory(memory, None);
            }
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

#[test]
fn lavapipe_retained_load_and_materialised_sample_exact() {
    let Some(mut dev) = Dev::open() else {
        return;
    };
    let usage = vk::ImageUsageFlags::COLOR_ATTACHMENT
        | vk::ImageUsageFlags::SAMPLED
        | vk::ImageUsageFlags::TRANSFER_SRC
        | vk::ImageUsageFlags::TRANSFER_DST;
    // The verdicts, both spellings: the held surface loads.
    let held_set = vec![HeldColour {
        gpu: true,
        cpu: false,
        reference: true,
        direct_view: true,
        ..held(key(0x1000, 8, 4))
    }];
    assert_eq!(
        colour_start(key(0x1000, 8, 4), &held_set, false),
        ColourStart::LoadGpu(0)
    );
    let mut store = proven_store(&held_set);
    assert!(matches!(
        store.start(surface(key(0x1000, 8, 4)), [0.0; 4], false),
        ProvenStart::LoadGpu(_)
    ));
    // Retained colour: clear red, then load and clear the
    // left half green. The right half is the retained red.
    let (image, view) = dev.image(
        vk::Format::R8G8B8A8_UNORM,
        usage,
        vk::ImageAspectFlags::COLOR,
    );
    dev.colour_pass(view, false, [1.0, 0.0, 0.0, 1.0], None);
    dev.colour_pass(view, true, [0.0; 4], Some([0.0, 1.0, 0.0, 1.0]));
    let retained = dev.read_colour(image);
    let mut expected = Vec::new();
    for _y in 0..4 {
        for x in 0..8 {
            expected.extend_from_slice(if x < 4 {
                &[0, 255, 0, 255]
            } else {
                &[255, 0, 0, 255]
            });
        }
    }
    assert_eq!(retained, expected, "retained colour load exact");
    // Depth FORCE hand-off: clear 0.25 and store, load it
    // back, and copy the plane out exact.
    let resolution = resolve_depth(
        Some(depth_key(0x8000, 1)),
        Some(depth_key(0x8000, 1)),
        &[HeldDepth {
            key: depth_key(0x8000, 1),
            stencil_addr: 0,
        }],
        &[],
    );
    assert_eq!(resolution.source, DepthSource::Pending(0));
    assert!(resolution.adopt);
    let (depth_image, depth_view) = dev.image(
        vk::Format::D32_SFLOAT,
        vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        vk::ImageAspectFlags::DEPTH,
    );
    let depth_pass = |dev: &Dev, load: bool| {
        let attachment = vk::AttachmentDescription::default()
            .format(vk::Format::D32_SFLOAT)
            .samples(vk::SampleCountFlags::TYPE_1)
            .load_op(if load {
                vk::AttachmentLoadOp::LOAD
            } else {
                vk::AttachmentLoadOp::CLEAR
            })
            .store_op(vk::AttachmentStoreOp::STORE)
            .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
            .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
            .initial_layout(if load {
                vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
            } else {
                vk::ImageLayout::UNDEFINED
            })
            .final_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
        let depth_ref = vk::AttachmentReference::default()
            .attachment(0)
            .layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
        let subpass = vk::SubpassDescription::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .depth_stencil_attachment(&depth_ref);
        let pass = unsafe {
            dev.device.create_render_pass(
                &vk::RenderPassCreateInfo::default()
                    .attachments(&[attachment])
                    .subpasses(&[subpass]),
                None,
            )
        }
        .expect("depth pass");
        let framebuffer = unsafe {
            dev.device.create_framebuffer(
                &vk::FramebufferCreateInfo::default()
                    .render_pass(pass)
                    .attachments(&[depth_view])
                    .width(8)
                    .height(4)
                    .layers(1),
                None,
            )
        }
        .expect("depth framebuffer");
        dev.submit(|cmd| {
            let clear_values = [vk::ClearValue {
                depth_stencil: vk::ClearDepthStencilValue {
                    depth: 0.25,
                    stencil: 0,
                },
            }];
            unsafe {
                dev.device.cmd_begin_render_pass(
                    cmd,
                    &vk::RenderPassBeginInfo::default()
                        .render_pass(pass)
                        .framebuffer(framebuffer)
                        .render_area(vk::Rect2D {
                            offset: vk::Offset2D { x: 0, y: 0 },
                            extent: vk::Extent2D {
                                width: 8,
                                height: 4,
                            },
                        })
                        .clear_values(&clear_values),
                    vk::SubpassContents::INLINE,
                );
                dev.device.cmd_end_render_pass(cmd);
            }
        });
        unsafe {
            dev.device.destroy_framebuffer(framebuffer, None);
            dev.device.destroy_render_pass(pass, None);
        }
    };
    depth_pass(&dev, false);
    depth_pass(&dev, true);
    let (depth_buffer, depth_memory) = dev.buffer(8 * 4 * 4, vk::BufferUsageFlags::TRANSFER_DST);
    dev.submit(|cmd| {
        dev.barrier(
            cmd,
            depth_image,
            vk::ImageAspectFlags::DEPTH,
            vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        );
        let copies = [vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::DEPTH,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .image_extent(vk::Extent3D {
                width: 8,
                height: 4,
                depth: 1,
            })];
        unsafe {
            dev.device.cmd_copy_image_to_buffer(
                cmd,
                depth_image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                depth_buffer,
                &copies,
            );
        }
    });
    let depth_bytes = dev.read(depth_memory, 8 * 4 * 4);
    for texel in depth_bytes.chunks_exact(4) {
        assert_eq!(f32::from_le_bytes(texel.try_into().expect("depth")), 0.25);
    }
    // Materialised escape: the retained bytes cross to the
    // CPU and upload into a fresh image; sampling either
    // image whole gives the identical picture.
    let (uploaded, uploaded_view) = dev.image(
        vk::Format::R8G8B8A8_UNORM,
        usage,
        vk::ImageAspectFlags::COLOR,
    );
    let (staging, staging_memory) =
        dev.buffer(retained.len() as u64, vk::BufferUsageFlags::TRANSFER_SRC);
    dev.write(staging_memory, &retained);
    dev.submit(|cmd| {
        dev.barrier(
            cmd,
            uploaded,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        );
        let copies = [vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .image_extent(vk::Extent3D {
                width: 8,
                height: 4,
                depth: 1,
            })];
        unsafe {
            dev.device.cmd_copy_buffer_to_image(
                cmd,
                staging,
                uploaded,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &copies,
            );
        }
        dev.barrier(
            cmd,
            uploaded,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        );
    });
    let _ = uploaded_view;
    let materialised = dev.read_colour(uploaded);
    assert_eq!(materialised, retained, "materialised bytes exact");
    dev.destroy();
}

/// Speed shape, run explicitly. Synthetic: the retained
/// judgements over spelled held sets and chains on this
/// host only. It prices the judgement, not either
/// renderer: no guest scene records through the
/// foundation yet, so there is no old-against-new
/// renderer speed to measure, and this bench must not
/// be read as one.
/// The exact translated window over a plain RGBA8
/// target, judged against the proven conversion
/// spelling whole: the offset where one stands, and
/// no window where the pitch differs, the rectangle
/// crosses an edge, the address splits a texel or the
/// descriptor stands before the target.
#[test]
fn self_window_rect_matches_the_proven_spelling() {
    let own = key(0x1000, 8, 4);
    let target = RttTarget {
        data_addr: 0x1000,
        width: 8,
        height: 4,
        format: 0,
        gamma: false,
        msaa_downscale: false,
        multisample: 0,
        stride_px: 8,
    };
    for (addr, width, height, row) in [
        (0x1000, 8, 4, 32),
        (0x1000, 4, 2, 32),
        (0x1000 + 32 + 16, 4, 2, 32),
        (0x1000 + 16, 4, 4, 32),
        (0x1000, 4, 2, 16),
        (0x1000, 4, 2, 64),
        (0x1000 + 24, 4, 2, 32),
        (0x1000 + 96, 4, 2, 32),
        (0x1000 - 16, 4, 2, 32),
        (0x1000 + 2, 4, 2, 32),
        (0x1000, 8, 5, 32),
        (0x1000, 16, 2, 32),
    ] {
        for base in [0x0cu32, 0x14, 0x16, 0x0e, 0x0f, 0x15, 0x17] {
            let desc = SampleDescriptor {
                row_bytes: row,
                base_format: base,
                ..descriptor(addr, width, height)
            };
            let proven = proven_spec(&texture(&desc), &target, 1, ProvenKind::Unorm8, false)
                .map(|spec| spec.src_offset);
            assert_eq!(
                self_window_rect(addr, width, height, row, &own),
                proven,
                "addr {addr:#x} {width}x{height} row {row} base {base:#x}"
            );
        }
    }
    for rect in [
        (0.0, 0.0, 4.0, 4.0),
        (4.0, 0.0, 4.0, 4.0),
        (3.0, 0.0, 4.0, 4.0),
        (0.0, 2.0, 4.0, 2.0),
        (0.0, 0.0, 0.0, 4.0),
        (-2.0, -1.0, 3.0, 2.0),
    ] {
        assert_eq!(
            rect_covers_window(rect, 0, 0, 4, 2),
            proven_rect_covers(rect, 0, 0, 4, 2),
            "rect {rect:?}"
        );
    }
}

#[test]
#[ignore = "bench: run with --ignored"]
fn bench_retained_judgement_synthetic() {
    let held_set: Vec<HeldColour> = (0..64)
        .map(|at| held(key(0x1000 + at * 0x1000, 64, 64)))
        .collect();
    let desc = descriptor(0x1000, 64, 64);
    let surfaces: Vec<ColourKey> = held_set.iter().map(|h| h.key).collect();
    let started = std::time::Instant::now();
    let mut sink = 0usize;
    for _ in 0..10_000 {
        sink += overlay_keys(&held_set, 0x1000, 0x4000).len();
        let shape = overlay_shape(&desc, &surfaces[..1]).expect("shape");
        sink += usize::from(overlay_covers(&shape, &surfaces[..1], &[]));
    }
    eprintln!(
        "retained judgement x10k: {:?} (sink {sink})",
        started.elapsed()
    );
}
