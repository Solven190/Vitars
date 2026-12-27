use super::*;
use vitars_platform::gpu::{
    DrawSpace, GpuRawExpand, GuestMips, GxpAttr, GxpTex, RegionClip, RttTarget,
    SourceCodec, SrcLevel, Texels,
};
use vitars_shader::gxpwrite::{
    self, ContainerSpec, InterpolantSpec, ParamSpec, ProgramSpec, VertexOutputs,
};
use vitars_shader::ir::Bank;
use vitars_shader::usse::asm::{self, Dest, Src};

use crate::vulkan::oracle_fixtures::*;

/// One retained surface as the bookkeeping tests spell
/// it: address, stored extent, pitch, format and gamma.
fn retained_surface(
    addr: u32,
    width: u32,
    height: u32,
    stride_px: u32,
    format: u32,
    gamma: bool,
) -> RetainedKey {
    TargetSurface {
        addr,
        width,
        height,
        stride_px,
        format,
        gamma,
    }
}

/// Record a retained surface from CPU bytes alone, as the
/// bookkeeping tests spell it: no GPU image is held.
fn record_cpu(retained: &mut RetainedTargets, key: RetainedKey, rgba: Arc<[u8]>) {
    let bytes = rgba.len();
    retained.record(key, None, Some(rgba), bytes, &mut |_| {});
}

/// Substitution over live surfaces carrying CPU bytes:
/// nothing materialises, and no earlier plane stands.
fn substitute_cpu<'a>(
    scene: &'a RenderScene,
    rendered: &[GxmChainTarget],
    live: &[bool],
    retained: &mut RetainedTargets,
) -> Result<std::borrow::Cow<'a, RenderScene>, IneligibleReason> {
    let mut slots: Vec<LiveColour> = rendered
        .iter()
        .zip(live)
        .map(|(target, live)| {
            let mut slot = LiveColour::new(TargetSurface {
                addr: target.data_addr,
                width: target.width,
                height: target.height,
                stride_px: target.stride_px,
                format: target.format,
                gamma: target.gamma,
            });
            slot.standing = *live;
            slot.cpu = Some(target.rgba.clone());
            slot
        })
        .collect();
    match substitute_rendered(
        scene,
        &mut slots,
        retained,
        &|_| {
            Err(VulkanError::InvalidDraw(
                "no materialisation in substitution tests",
            ))
        },
        &mut |_| false,
        ConvertSupport::default(),
        &[],
        &|_| Ok(None),
    ) {
        Ok((scene, _)) => Ok(scene),
        Err(PlanError::Ineligible(reason)) => Err(reason),
        Err(PlanError::Vulkan(error)) => panic!("materialisation refused: {error}"),
    }
}

/// The chain sequencing verdict without a device, as
/// `draw_chain` reaches it: each pass's disposition,
/// then substitution and the overlap seed a scene over
/// the live surfaces the earlier drawn passes left,
/// GPU-resident with zero bytes behind them. Planning
/// and the presented-pass gate are not judged here.
fn chain_verdict(scenes: &[RenderScene]) -> Result<(), IneligibleReason> {
    chain_verdict_counted(scenes).map(|_| ())
}

/// [`chain_verdict`] with its claimed counters.
fn chain_verdict_counted(scenes: &[RenderScene]) -> Result<ClaimedStats, IneligibleReason> {
    let retain = retain_depth_flags(scenes);
    let colour_read = colour_read_flags(scenes);
    let final_colour = scenes
        .iter()
        .rposition(|scene| scene.target.as_ref().is_some_and(|t| t.data_addr != 0));
    let mut live: Vec<LiveColour> = Vec::new();
    let mut ranges: Vec<(u32, u64)> = Vec::new();
    let mut drew: Vec<bool> = Vec::new();
    let mut claimed = ClaimedStats::default();
    let materialize = |colours: &[ColourRef]| {
        Ok(colours
            .iter()
            .map(|colour| {
                Arc::from(
                    vec![
                        0u8;
                        (colour.width as usize)
                            .saturating_mul(colour.height as usize)
                            .saturating_mul(colour.kind.bytes_per_texel())
                    ]
                    .as_slice(),
                )
            })
            .collect())
    };
    for (index, scene) in scenes.iter().enumerate() {
        match chain_pass(scene, retain[index], colour_read[index]) {
            ChainPass::Skip => {
                drew.push(false);
                continue;
            }
            ChainPass::Refuse(_) => return Err(IneligibleReason::ChainShape),
            ChainPass::Draw => {}
        }
        let mut slot = 0usize;
        let live_flags: Vec<bool> = scenes[..index]
            .iter()
            .zip(&drew)
            .map(|(earlier, drew)| {
                if *drew && earlier.target.is_some() {
                    let standing = live.get(slot).is_some_and(|held| held.standing);
                    slot += 1;
                    standing
                } else {
                    false
                }
            })
            .collect();
        let (_, writers) = byte_writers(&scenes[..index], &live_flags, &drew, &retain[..index]);
        let planes = earlier_planes(
            scenes[..index]
                .iter()
                .zip(&drew)
                .filter(|(_, drew)| **drew)
                .map(|(scene, _)| scene),
        );
        let plane_bytes = |request: &PlaneRequest<'_>| {
            Ok(Some(PlaneBytes {
                segments: request
                    .ranges
                    .iter()
                    .map(|range| PlaneSegment {
                        stencil: range.stencil,
                        offset: range.offset,
                        bytes: vec![0; range.len],
                    })
                    .collect(),
                copied_bytes: 0,
            }))
        };
        match substitute_rendered_with_specs(
            scene,
            &mut live,
            &mut RetainedTargets::new(),
            &materialize,
            &mut |_| true,
            ConvertSupport {
                shader: true,
                float_shader: true,
                byte: true,
                byte_lane: true,
                byte_word_snorm: true,
                byte_word_float: true,
                byte_float32: true,
                byte_decode: false,
                byte_decode_range: 0,
                byte_encode: false,
                byte_encode_raw: false,
                raw_seed: false,
                mip_unorm: true,
                mip_srgb: true,
                mip_half: true,
            },
            &writers,
            &planes,
            &plane_bytes,
            &mut |_, _| None,
            &mut |_| false,
            &mut |_| false,
            &mut SelfWindowSpecCache::default(),
        ) {
            Ok((_, _, _, scene_claimed)) => claimed.add(scene_claimed),
            Err(PlanError::Ineligible(reason)) => return Err(reason),
            Err(PlanError::Vulkan(error)) => panic!("substitution failed: {error}"),
        }
        if let Some(target) = scene.target.as_ref() {
            match overlap_seed(target, &mut live, &materialize) {
                Ok(OverlapSeed::Refused) => return Err(IneligibleReason::ChainShape),
                Ok(_) => {}
                Err(error) => panic!("seed failed: {error}"),
            }
            let surface = TargetSurface::from(target);
            let mut held = LiveColour::new(surface);
            let mut gpu = null_colour(surface.width, surface.height);
            gpu.kind = surface_kind(&surface);
            held.gpu = Some(gpu.reference(surface.format));
            live.push(held);
            ranges.push((target.data_addr, target_bytes(target)));
        }
        drew.push(true);
        let mut standing: Vec<bool> = live.iter().map(|slot| slot.standing).collect();
        let keep = final_colour
            .filter(|final_at| index >= *final_at && !live.is_empty())
            .map(|_| live.len() - 1);
        mark_depth_store_superseded(
            &ranges,
            &mut standing,
            scene,
            crate::gpu_state::zls_on(),
            keep,
        );
        for (slot, standing) in live.iter_mut().zip(standing) {
            slot.standing = standing;
        }
    }
    Ok(claimed)
}

/// A retained GPU image with null handles: bookkeeping
/// tests count its destruction, never call Vulkan on it.
fn null_colour(width: u32, height: u32) -> ColourImage {
    ColourImage {
        image: vk::Image::null(),
        memory: vk::DeviceMemory::null(),
        view: vk::ImageView::null(),
        present_view: vk::ImageView::null(),
        sample_views: [vk::ImageView::null(); 2],
        width,
        height,
        kind: ColourKind::Unorm8,
        sampleable: true,
        initialized: true,
    }
}

mod bind_tests;
mod chain_tests;
mod depth_only_tests;
mod depth_tests;
mod draw_state_tests;
mod dual_run_tests;
mod driver_cache_tests;
mod gamma_stencil_pin_tests;
mod host_draw_tests;
mod readback_tests;
mod self_msaa_tests;
mod shape_perf_tests;
mod target_sample_tests;
mod texture_cache_tests;

#[test]
fn retain_depth_flags_match_the_exact_sample_rule() {
    // Writer at 8x4 with depth at 0x3000 and stencil at
    // 0x4000; a later pass binds each plane exactly, a
    // third binds the depth at the wrong extent, and a
    // fourth binds its own colour address as depth.
    let mut writer = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    writer.depth_addr = 0x3000;
    writer.stencil_addr = 0x4000;
    let bound = |addr: u32, width: u32, height: u32, base_format: u32| {
        let mut d = draw([0.0, 1.0, 0.0, 1.0]);
        let gxp = d.gxp.as_mut().expect("gxp");
        gxp.textures = Arc::from([GxpTex {
            unit: 0,
            lod_bias: 0.0,
            tex: GxmTexture {
                key: 1,
                data_addr: addr,
                width,
                height,
                faces: 1,
                rgba: Texels::ready(vec![0; (width * height * 4) as usize]),
                texel: TexelSeam::Rgba8,
                base_format,
                swizzle: 0,
                guest_bytes_unwritten: false,
                row_bytes: width * 4,
                min_filter_linear: false,
                mag_filter_linear: false,
                addr_mode_u: 2,
                addr_mode_v: 2,
                lod_min: 0,
                gamma: false,
                levels: 1,
                mip_filter: 0,
                compressed: None,
                raw: None,
                planar_yuv: None,
                guest_mips: None,
            },
        }]);
        scene(vec![d])
    };
    // Depth plane format 0x12 at the writer's extent.
    let depth_reader = bound(0x3000, 8, 4, 0x12);
    // Stencil plane format 0x00 at the writer's extent.
    let stencil_reader = bound(0x4000, 8, 4, 0x00);
    let wrong_extent = bound(0x3000, 4, 4, 0x12);
    let scenes = [writer.clone(), depth_reader];
    assert_eq!(retain_depth_flags(&scenes), vec![true, false]);
    let scenes = [writer.clone(), stencil_reader];
    assert_eq!(retain_depth_flags(&scenes), vec![true, false]);
    let scenes = [writer.clone(), wrong_extent];
    assert_eq!(retain_depth_flags(&scenes), vec![false, false]);
    // A reader before the writer retains nothing: only a
    // later pass samples an earlier surface.
    let scenes = [bound(0x3000, 8, 4, 0x12), writer.clone()];
    assert_eq!(retain_depth_flags(&scenes), vec![false, false]);
    // A depth-only writer names no colour target: its
    // plane extent is the depth extent it rasterised at,
    // and the exact reader retains it all the same. With
    // no extent stated, a reader naming the plane at any
    // extent retains it: the skip guard cannot prove the
    // sample is another surface's.
    let mut depth_only = writer;
    depth_only.target = None;
    depth_only.depth_extent = Some((8, 4));
    let scenes = [depth_only.clone(), bound(0x3000, 8, 4, 0x12)];
    assert_eq!(retain_depth_flags(&scenes), vec![true, false]);
    let scenes = [depth_only.clone(), bound(0x4000, 8, 4, 0x00)];
    assert_eq!(retain_depth_flags(&scenes), vec![true, false]);
    let scenes = [depth_only.clone(), bound(0x3000, 4, 4, 0x12)];
    assert_eq!(retain_depth_flags(&scenes), vec![false, false]);
    depth_only.depth_extent = None;
    let scenes = [depth_only, bound(0x3000, 4, 4, 0x12)];
    assert_eq!(retain_depth_flags(&scenes), vec![true, false]);
}

#[test]
fn plan_rest_is_what_the_timed_families_leave() {
    let ms = std::time::Duration::from_millis;
    assert_eq!(plan_rest(ms(22), ms(3), ms(5), ms(9)), ms(5));
    assert_eq!(plan_rest(ms(4), ms(3), ms(5), ms(9)), ms(0));
}
