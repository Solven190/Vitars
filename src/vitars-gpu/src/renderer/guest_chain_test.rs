//! Guest scene chains on a real device, written from
//! zero for the refounded renderer: passes in submission
//! order composing onto retained targets, sampling an
//! earlier target exact, handing depth off, skipping
//! exact empty passes and refusing whole where the
//! proven chain refuses, compared target for target
//! against the proven chain. Skips where no Vulkan
//! device opens, unless `VITARS_REQUIRE_VULKAN`
//! requires one.

use super::tests::{at_addr, eligible};
use super::*;
use crate::vulkan::oracle_fixtures::{
    colour_fragment, dest_fragment, dest_kill_fragment, draw, knob_read_lock, open_device,
    sampler_vertex_program, scene, textured_draw, uniform_pair, vertices_at,
};
use crate::vulkan::{Device, GxmChainOutcome, GxmChainTarget, GxmSceneRenderer};
use vitars_platform::gpu::{GxmDraw, Texels};
use vitars_platform::knobs::PresentFilter;

use super::super::present::{PresentRefusal, Scaling};
use super::super::recorder::RecorderError;
use super::super::transform::Orientation;


fn blended(colour: [f32; 4]) -> GxmDraw {
    let mut draw = eligible(draw(colour));
    // Src-over: colour src alpha over one-minus-src-alpha.
    draw.gxp.as_mut().expect("gxp").blend_state = [15, 1, 1, 4, 5, 1, 5];
    draw
}

fn proven_chain(
    renderer: &mut GxmSceneRenderer,
    device: &Device,
    chain: &[RenderScene],
    clear: [f32; 4],
    cap: u32,
) -> GxmChainOutcome {
    renderer
        .draw_chain(device, chain, clear, cap)
        .expect("proven chain")
}

/// The refounded targets against the proven ones whole:
/// every named field and byte, the depth writeback
/// planes harvested at the finish included, and the
/// final GPU image standing at both ends.
fn assert_same_targets(ours: &[GuestChainTarget], proven: &[GxmChainTarget], what: &str) {
    assert_eq!(ours.len(), proven.len(), "{what} target count");
    let count = ours.len();
    for (at, (ours, proven)) in ours.iter().zip(proven).enumerate() {
        assert_eq!(ours.data_addr, proven.data_addr, "{what} addr");
        assert_eq!(
            (ours.width, ours.height, ours.stride_px),
            (proven.width, proven.height, proven.stride_px),
            "{what} extent"
        );
        assert_eq!(
            (ours.format, ours.gamma, ours.raw_msaa),
            (proven.format, proven.gamma, proven.raw_msaa),
            "{what} kind"
        );
        assert_eq!(
            ours.depth_writeback.len(),
            proven.depth_writeback.len(),
            "{what} depth writeback count"
        );
        for (ours_depth, proven_depth) in ours.depth_writeback.iter().zip(&proven.depth_writeback) {
            assert_eq!(
                (
                    ours_depth.depth_addr,
                    ours_depth.stencil_addr,
                    ours_depth.width,
                    ours_depth.height,
                    ours_depth.stride_samples,
                    ours_depth.depth_sample_bytes,
                ),
                (
                    proven_depth.depth_addr,
                    proven_depth.stencil_addr,
                    proven_depth.width,
                    proven_depth.height,
                    proven_depth.stride_samples,
                    proven_depth.depth_sample_bytes,
                ),
                "{what} depth writeback shape"
            );
            assert_eq!(ours_depth.depth, proven_depth.depth, "{what} depth bytes");
            assert_eq!(
                ours_depth.stencil, proven_depth.stencil,
                "{what} stencil bytes"
            );
        }
        if at + 1 < count {
            assert!(
                ours.final_image.is_none(),
                "{what} intermediate final image"
            );
        }
        if ours.raw_msaa && at + 1 == count {
            // A raw final grid: where it presents in
            // place the final image names the stored
            // grid and the resolved picture and no bytes
            // stand behind it, the resolved pixels
            // comparing where the shape presents them,
            // the guest stride standing beside the grid
            // extent whatever pitch it names; where it
            // cannot, the resolved picture bytes stand
            // exact against the proven chain's.
            match ours.final_image {
                Some(image) => {
                    assert_eq!(
                        (image.width, image.height),
                        (ours.width, ours.height),
                        "{what} raw resolved extent"
                    );
                    assert_eq!(
                        image.stride_px, ours.stride_px,
                        "{what} raw guest stride"
                    );
                    assert!(image.stored_width > image.width, "{what} raw grid columns");
                    assert!(image.stored_height >= image.height, "{what} raw grid rows");
                    assert!(ours.rgba.is_empty(), "{what} raw final bytes dropped");
                }
                None => {
                    assert_eq!(
                        ours.rgba.as_slice(),
                        &*proven.rgba,
                        "{what} resolved picture bytes"
                    );
                }
            }
            continue;
        }
        match proven.final_image {
            Some(image) if proven.rgba.is_empty() => {
                // Both chains present the final GPU image
                // in place and drop its readback.
                let ours_image = ours.final_image.expect("final image stands");
                assert_eq!(
                    (ours_image.width, ours_image.height),
                    (image.width, image.height),
                    "{what} final image extent"
                );
                assert!(ours.rgba.is_empty(), "{what} final bytes dropped");
            }
            Some(_) | None => {
                assert!(ours.final_image.is_none(), "{what} no final image");
                assert_eq!(ours.rgba.as_slice(), &*proven.rgba, "{what} bytes");
            }
        }
    }
}

fn drawn(outcome: GxmChainOutcome) -> Vec<GxmChainTarget> {
    match outcome {
        GxmChainOutcome::Drawn(targets) => targets,
        GxmChainOutcome::Ineligible(reason) => {
            panic!("proven chain refused: {}", reason.as_str())
        }
    }
}

/// The final image presented in place at its own
/// extent, read back exact for the comparison.
fn final_pixels(guest: &mut GuestRecorder, target: &GuestChainTarget) -> Vec<u8> {
    guest
        .present_final_offscreen(
            [0.0, 0.0, 0.0, 1.0],
            target.final_image.expect("final image stands"),
            (target.width, target.height),
            Orientation::Identity,
            Scaling::Fit,
            PresentFilter::Nearest,
        )
        .expect("final presents")
}

#[test]
fn chains_compose_sample_and_name_their_targets() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 1.0, 1.0];

    // Compose: red stands, half blue blends over the
    // retained picture in the second pass. The first
    // entry names no bytes at this cap; the final does.
    let chain = vec![
        at_addr(scene(vec![eligible(draw([1.0, 0.0, 0.0, 1.0]))]), 0x1000),
        at_addr(scene(vec![blended([0.0, 0.0, 1.0, 0.5])]), 0x1000),
    ];
    let proven = drawn(proven_chain(&mut renderer, &device, &chain, clear, 64));
    let ours = guest.execute_chain(&chain, clear, 64).expect("compose");
    assert_same_targets(&ours, &proven, "compose");
    assert!(ours[0].rgba.is_empty(), "intermediate bytes unnamed");
    // The final target is small enough for a writeback
    // at this cap, so its bytes stand and no final
    // image does, as the proven chain hands back.
    assert!(!ours[1].rgba.is_empty(), "small final bytes named");
    assert!(ours[1].final_image.is_none(), "small final image dropped");

    // Sample an earlier target exact: the texture names
    // the red surface at its address and extent, and its
    // captured bytes are stale green that must not paint.
    let mut sample = eligible(textured_draw(2, 0.25, 0.75));
    {
        let tex =
            &mut std::sync::Arc::make_mut(&mut sample.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = 0x4000;
        tex.width = 8;
        tex.height = 4;
        tex.row_bytes = 32;
        tex.base_format = 0x0c;
        tex.guest_bytes_unwritten = true;
        tex.rgba = Texels::ready([0, 255, 0, 255].repeat(32));
    }
    let chain = vec![
        at_addr(scene(vec![eligible(draw([1.0, 0.0, 0.0, 1.0]))]), 0x4000),
        at_addr(scene(vec![sample]), 0x8000),
    ];
    let proven = drawn(proven_chain(&mut renderer, &device, &chain, clear, 0));
    let ours = guest.execute_chain(&chain, clear, 0).expect("sample");
    assert_same_targets(&ours, &proven, "sample earlier");
    let presented = final_pixels(&mut guest, &ours[1]);
    assert!(
        presented
            .chunks_exact(4)
            .all(|texel| texel == [255, 0, 0, 255]),
        "retained red paints, not stale green"
    );

    // An intermediate image clears transparent black,
    // not to the chain clear: half red over nothing,
    // sampled by the final pass, keeps its half alpha.
    let mut sample = eligible(textured_draw(2, 0.25, 0.75));
    {
        let tex =
            &mut std::sync::Arc::make_mut(&mut sample.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = 0xc000;
        tex.width = 8;
        tex.height = 4;
        tex.row_bytes = 32;
        tex.base_format = 0x0c;
        tex.guest_bytes_unwritten = true;
        tex.rgba = Texels::ready([0, 255, 0, 255].repeat(32));
    }
    let chain = vec![
        at_addr(scene(vec![blended([1.0, 0.0, 0.0, 0.5])]), 0xc000),
        at_addr(scene(vec![sample]), 0x10000),
    ];
    let proven = drawn(proven_chain(&mut renderer, &device, &chain, clear, 64));
    let ours = guest
        .execute_chain(&chain, clear, 64)
        .expect("intermediate");
    assert_same_targets(&ours, &proven, "intermediate clear");

    // A small latest target names its bytes for the
    // writeback beside the final pass.
    let mut small = at_addr(scene(vec![eligible(draw([0.0, 1.0, 0.0, 1.0]))]), 0x14000);
    {
        let target = small.target.as_mut().expect("target");
        target.width = 4;
        target.height = 2;
        target.stride_px = 4;
    }
    let chain = vec![
        small,
        at_addr(scene(vec![eligible(draw([0.0, 0.0, 1.0, 1.0]))]), 0x18000),
    ];
    let proven = drawn(proven_chain(&mut renderer, &device, &chain, clear, 16));
    let ours = guest.execute_chain(&chain, clear, 16).expect("small");
    assert_same_targets(&ours, &proven, "small writeback");
    assert_eq!(ours[0].rgba.len(), 4 * 2 * 4, "small bytes named");
    assert_eq!(guest.chains_recorded(), 4);
    assert_eq!(guest.chains_refused(), 0);
    eprintln!("{}", guest.summary());
}

#[test]
fn chains_draw_the_fixed_function_classification_whole() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 0.0, 1.0];

    // A real title's draw as the scene builder hands it
    // over: the fixed-function classification stands
    // beside the guest shader pair, an MVP space where
    // the parameter bank reaches sixteen floats, the
    // albedo texture named, the exposure carried, and
    // a strip primitive whose indices already stand
    // expanded. The guest shaders do the transform and
    // the shading, so none of that classification may
    // refuse the chain whole.
    let mut real = eligible(textured_draw(2, 0.25, 0.75));
    real.space = vitars_platform::gpu::DrawSpace::Mvp([0.0; 16]);
    real.texture = Some(
        real.gxp.as_ref().expect("gxp").textures[0]
            .tex
            .clone(),
    );
    real.exposure = 2.5;
    real.gxp.as_mut().expect("gxp").primitive = 0x0c00_0000;
    let chain = vec![at_addr(scene(vec![real]), 0x1000)];
    let proven = drawn(proven_chain(&mut renderer, &device, &chain, clear, 64));
    let ours = guest
        .execute_chain(&chain, clear, 64)
        .expect("classified draw records");
    assert_same_targets(&ours, &proven, "classified draw");
    assert_eq!(guest.chains_recorded(), 1);
    assert_eq!(guest.chains_refused(), 0);

    // A disabled fragment program writes no colour
    // and still records, as the proven chain spells it.
    let mut dark = eligible(draw([1.0, 0.0, 0.0, 1.0]));
    dark.gxp.as_mut().expect("gxp").fragment_program_enabled = false;
    let chain = vec![at_addr(scene(vec![dark]), 0x4000)];
    let proven = drawn(proven_chain(&mut renderer, &device, &chain, clear, 64));
    let ours = guest
        .execute_chain(&chain, clear, 64)
        .expect("dark draw records");
    assert_same_targets(&ours, &proven, "dark draw");
    assert_eq!(guest.chains_recorded(), 2);
    assert!(guest.summary().contains("unsupported_by=[]"));

    // A gameplay scene carries hundreds of classified
    // draws in one pass, not a handful.
    let mut many = eligible(textured_draw(2, 0.25, 0.75));
    many.space = vitars_platform::gpu::DrawSpace::Mvp([0.0; 16]);
    many.texture = Some(many.gxp.as_ref().expect("gxp").textures[0].tex.clone());
    many.exposure = 2.5;
    many.gxp.as_mut().expect("gxp").primitive = 0x0c00_0000;
    let chain = vec![at_addr(scene(vec![many; 200]), 0x8000)];
    let proven = drawn(proven_chain(&mut renderer, &device, &chain, clear, 64));
    let ours = guest
        .execute_chain(&chain, clear, 64)
        .expect("many draws record");
    assert_same_targets(&ours, &proven, "many draws");
    assert_eq!(guest.chains_recorded(), 3);
    assert_eq!(guest.chains_refused(), 0);
}

#[test]
fn chains_draw_lines_points_and_edges_by_topology() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 0.0, 1.0];

    // A line, point or edge draw as the builder hands it
    // over: its indices stand in segment or point order,
    // never expanded into triangles, so the pipeline
    // topology is the only spelling that draws it whole.
    // Eight segment indices and four point indices are no
    // multiple of three either.
    let corners = vertices_at(
        [
            [-0.75, -0.75, 0.0, 1.0],
            [0.75, -0.75, 0.0, 1.0],
            [0.75, 0.75, 0.0, 1.0],
            [-0.75, 0.75, 0.0, 1.0],
        ],
        [1.0, 0.0, 0.0, 1.0],
    );
    let shaped = |primitive: u32, indices: &[u32]| {
        let mut draw = eligible(draw([1.0, 0.0, 0.0, 1.0]));
        let gxp = draw.gxp.as_mut().expect("gxp");
        gxp.vertices = corners.clone().into();
        gxp.indices = indices
            .iter()
            .flat_map(|index| index.to_le_bytes())
            .collect::<Vec<_>>()
            .into();
        gxp.index_count = indices.len() as u32;
        gxp.primitive = primitive;
        draw
    };
    let segments = [0, 1, 1, 2, 2, 3, 3, 0];
    for (what, primitive, indices) in [
        ("line list", 0x0400_0000, &segments[..]),
        ("triangle edges", 0x1400_0000, &segments[..]),
        ("point list", 0x0800_0000, &[0, 1, 2, 3][..]),
    ] {
        let chain = vec![at_addr(
            scene(vec![shaped(primitive, indices)]),
            0x1000,
        )];
        let proven = drawn(proven_chain(&mut renderer, &device, &chain, clear, 64));
        let ours = guest.execute_chain(&chain, clear, 64).expect(what);
        assert_same_targets(&ours, &proven, what);
    }

    // A triangle beside a line under the same words and
    // state: neither pipeline may serve the other.
    let chain = vec![at_addr(
        scene(vec![
            shaped(0x0400_0000, &segments),
            shaped(0, &[0, 1, 2]),
            shaped(0x0800_0000, &[0, 1, 2, 3]),
            shaped(0, &[0, 2, 3]),
        ]),
        0x4000,
    )];
    let proven = drawn(proven_chain(&mut renderer, &device, &chain, clear, 64));
    let ours = guest
        .execute_chain(&chain, clear, 64)
        .expect("mixed topologies record");
    assert_same_targets(&ours, &proven, "mixed topologies");
    assert_eq!(guest.chains_recorded(), 4);
    assert_eq!(guest.chains_refused(), 0);
}

#[test]
fn chains_skip_exact_empty_passes_and_refuse_inexact_ones() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 0.0, 1.0];
    let red = at_addr(scene(vec![eligible(draw([1.0, 0.0, 0.0, 1.0]))]), 0x1000);
    let empty_same = at_addr(scene(vec![]), 0x1000);
    let empty_unnamed = at_addr(scene(vec![]), 0);
    let mut no_effective = at_addr(scene(vec![eligible(draw([0.0, 1.0, 0.0, 1.0]))]), 0x1000);
    no_effective.draws[0].gxp.as_mut().expect("gxp").index_count = 0;
    for (what, chain) in [
        ("empty before", vec![empty_same.clone(), red.clone()]),
        ("empty after", vec![red.clone(), empty_same.clone()]),
        (
            "empty unnamed after",
            vec![red.clone(), empty_same.clone(), empty_unnamed.clone()],
        ),
        ("no effective draw", vec![red.clone(), no_effective.clone()]),
    ] {
        let proven = drawn(proven_chain(&mut renderer, &device, &chain, clear, 64));
        let ours = guest.execute_chain(&chain, clear, 64).expect(what);
        assert_same_targets(&ours, &proven, what);
        assert_eq!(ours.len(), 1, "{what} returns the drawn pass alone");
    }

    // Inexact skips refuse whole under the chain family
    // on both renderers: a trailing empty pass naming
    // another surface, a pass whose draws all skip
    // carrying a depth store, a drawn pass naming no
    // address, and a chain drawing nothing.
    let empty_other = at_addr(scene(vec![]), 0x3000);
    let mut storing_skip = no_effective.clone();
    storing_skip.depth_addr = 0x9000;
    storing_skip.zls_control = 0x4;
    let unnamed_drawn = at_addr(scene(vec![eligible(draw([0.0, 1.0, 0.0, 1.0]))]), 0);
    for (what, chain) in [
        ("empty other", vec![red.clone(), empty_other]),
        ("storing skip", vec![red.clone(), storing_skip]),
        ("unnamed drawn", vec![red.clone(), unnamed_drawn]),
        ("all empty", vec![empty_same.clone()]),
        ("no passes", Vec::new()),
    ] {
        assert_eq!(
            proven_chain(&mut renderer, &device, &chain, clear, 64),
            GxmChainOutcome::Ineligible(IneligibleReason::ChainShape),
            "{what} proven"
        );
        assert!(
            matches!(
                guest.execute_chain(&chain, clear, 64),
                Err(GuestError::Refused {
                    reason: IneligibleReason::ChainShape,
                    ..
                })
            ),
            "{what} refounded"
        );
    }
    assert_eq!(guest.chains_refused(), 5);

    // A skipping pass a later draw samples records its
    // seeded start, exact or through a window over it;
    // a pass drawing into no named surface between
    // drawn passes skips exact; and a new surface at
    // the presented address clears to the chain clear
    // wherever it stands, so a blend over it lands
    // opaque where an intermediate surface's blend
    // keeps half alpha - single-sample and raw grid
    // alike.
    let sample_at = |addr: u32| {
        let mut sample = eligible(textured_draw(2, 0.25, 0.75));
        let tex =
            &mut std::sync::Arc::make_mut(&mut sample.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = addr;
        tex.width = 8;
        tex.height = 4;
        tex.row_bytes = 32;
        tex.base_format = 0x0c;
        tex.guest_bytes_unwritten = true;
        tex.rgba = Texels::ready([0, 255, 0, 255].repeat(32));
        sample
    };
    let mut skip_offset = no_effective.clone();
    skip_offset.target.as_mut().expect("target").data_addr = 0x1010;
    let mut targetless = scene(vec![eligible(draw([0.0, 1.0, 0.0, 1.0]))]);
    targetless.target = None;
    let raw_at = |draw: GxmDraw| {
        let mut shape = at_addr(scene(vec![draw]), 0x1000);
        let target = shape.target.as_mut().expect("target");
        target.multisample = 2;
        target.msaa_downscale = false;
        target.stride_px = 16;
        shape
    };
    let blue_clear = [0.0, 0.0, 1.0, 1.0];
    for (what, chain, chain_clear) in [
        (
            "skip sampled exact",
            vec![
                red.clone(),
                skip_offset.clone(),
                at_addr(scene(vec![sample_at(0x1010)]), 0x8000),
            ],
            clear,
        ),
        (
            "skip sampled window",
            vec![
                red.clone(),
                skip_offset.clone(),
                at_addr(scene(vec![sample_at(0x1000)]), 0x8000),
            ],
            clear,
        ),
        (
            "unnamed drawn middle",
            vec![
                red.clone(),
                at_addr(scene(vec![eligible(draw([0.0, 1.0, 0.0, 1.0]))]), 0),
                at_addr(scene(vec![blended([0.0, 0.0, 1.0, 0.5])]), 0x1000),
            ],
            clear,
        ),
        (
            "targetless drawn middle",
            vec![
                red.clone(),
                targetless,
                at_addr(scene(vec![blended([0.0, 0.0, 1.0, 0.5])]), 0x1000),
            ],
            clear,
        ),
        (
            "presented address clears whole",
            vec![
                at_addr(scene(vec![blended([1.0, 0.0, 0.0, 0.5])]), 0x1000),
                at_addr(scene(vec![eligible(draw([0.0, 0.0, 1.0, 1.0]))]), 0x8000),
                at_addr(scene(vec![blended([0.0, 1.0, 0.0, 0.5])]), 0x1000),
            ],
            blue_clear,
        ),
        (
            "raw presented address clears whole",
            vec![
                raw_at(blended([0.0, 1.0, 0.0, 0.5])),
                at_addr(scene(vec![eligible(draw([0.0, 0.0, 1.0, 1.0]))]), 0x8000),
                raw_at(blended([0.0, 0.0, 1.0, 0.5])),
            ],
            blue_clear,
        ),
    ] {
        let mut renderer = GxmSceneRenderer::new(&device);
        let mut guest = GuestRecorder::open().expect("guest opens");
        let proven = drawn(proven_chain(
            &mut renderer,
            &device,
            &chain,
            chain_clear,
            64,
        ));
        let ours = guest
            .execute_chain(&chain, chain_clear, 64)
            .unwrap_or_else(|why| panic!("{what}: refounded refused {why:?}"));
        assert_same_targets(&ours, &proven, what);
    }
}

#[test]
fn a_refused_chain_leaves_nothing_standing() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 1.0, 1.0];

    // Red records, then a pass both renderers refuse by
    // name: the chain hands nothing back on either.
    let mut unknown = at_addr(scene(vec![eligible(draw([0.0, 1.0, 0.0, 1.0]))]), 0x4000);
    unknown.target.as_mut().expect("target").multisample = 3;
    unknown.target.as_mut().expect("target").msaa_downscale = true;
    let chain = vec![
        at_addr(scene(vec![eligible(draw([1.0, 0.0, 0.0, 1.0]))]), 0x1000),
        unknown,
    ];
    assert_eq!(
        proven_chain(&mut renderer, &device, &chain, clear, 64),
        GxmChainOutcome::Ineligible(IneligibleReason::TargetMsaa),
        "proven refused chain"
    );
    assert!(
        matches!(
            guest.execute_chain(&chain, clear, 64),
            Err(GuestError::Refused {
                reason: IneligibleReason::TargetMsaa,
                ..
            })
        ),
        "refounded refused chain"
    );
    // The recorded first pass aborted unsubmitted: the
    // refused chain queued no submission at all.
    assert_eq!(
        guest.guest_submissions(),
        0,
        "refused chain submits nothing"
    );
    assert_eq!(guest.frames_held(), 0, "refused chain holds no slot");

    // Half green over the same target next: the red the
    // refused chain recorded stands on neither renderer,
    // so the blend lands on the clear alone.
    let chain = vec![at_addr(scene(vec![blended([0.0, 1.0, 0.0, 0.5])]), 0x1000)];
    let proven = drawn(proven_chain(&mut renderer, &device, &chain, clear, 64));
    let ours = guest
        .execute_chain(&chain, clear, 64)
        .expect("after refusal");
    assert_same_targets(&ours, &proven, "after refusal");
    assert_eq!(guest.guest_submissions(), 1, "one pass, one submission");
}

#[test]
fn a_chain_submits_once_however_many_passes_it_carries() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 1.0, 1.0];

    // Four passes composing and sampling across
    // targets: one submission and one fence carry the
    // whole chain, target for target with the proven
    // chain, and no slot or graveyard stands after it.
    let mut sample = eligible(textured_draw(2, 0.25, 0.75));
    {
        let tex =
            &mut std::sync::Arc::make_mut(&mut sample.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = 0x1000;
        tex.width = 8;
        tex.height = 4;
        tex.row_bytes = 32;
        tex.base_format = 0x0c;
        tex.guest_bytes_unwritten = true;
        tex.rgba = Texels::ready([0, 255, 0, 255].repeat(32));
    }
    let chain = vec![
        at_addr(scene(vec![eligible(draw([1.0, 0.0, 0.0, 1.0]))]), 0x1000),
        at_addr(scene(vec![blended([0.0, 0.0, 1.0, 0.5])]), 0x1000),
        at_addr(scene(vec![sample]), 0x8000),
        at_addr(scene(vec![blended([0.0, 1.0, 0.0, 0.5])]), 0x8000),
    ];
    let proven = drawn(proven_chain(&mut renderer, &device, &chain, clear, 64));
    let ours = guest.execute_chain(&chain, clear, 64).expect("four passes");
    assert_same_targets(&ours, &proven, "four passes one submission");
    assert_eq!(guest.guest_submissions(), 1, "four passes, one submission");
    assert_eq!(guest.frames_held(), 0, "slot completes at the finish");
    assert!(
        guest.summary().contains("submissions=1"),
        "{}",
        guest.summary()
    );

    // The same chain again reuses the pooled pairs'
    // shapes and submits once more, pixels exact.
    let proven = drawn(proven_chain(&mut renderer, &device, &chain, clear, 64));
    let ours = guest
        .execute_chain(&chain, clear, 64)
        .expect("four passes again");
    assert_same_targets(&ours, &proven, "four passes repeated");
    assert_eq!(
        guest.guest_submissions(),
        2,
        "second chain, second submission"
    );
}

#[test]
fn depth_hands_off_inside_a_chain() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 0.0, 1.0];
    let at_depth = |colour: [f32; 4], z: f32| {
        let mut draw = draw(colour);
        draw.gxp.as_mut().expect("gxp").vertices = vertices_at(
            [
                [-1.0, -1.0, z, 1.0],
                [3.0, -1.0, z, 1.0],
                [-1.0, 3.0, z, 1.0],
            ],
            colour,
        )
        .into();
        draw
    };
    // Near green stores its depth; far red loads it in
    // the next pass and is occluded whole.
    let mut store = at_addr(scene(vec![at_depth([0.0, 1.0, 0.0, 1.0], -1.0)]), 0x1000);
    store.depth_addr = 0x4000;
    store.zls_control = 0x4;
    let mut load = at_addr(scene(vec![at_depth([1.0, 0.0, 0.0, 1.0], 1.0)]), 0x8000);
    load.depth_addr = 0x4000;
    load.zls_control = 0x2;
    let chain = vec![store, load];
    let proven = drawn(proven_chain(&mut renderer, &device, &chain, clear, 0));
    let ours = guest.execute_chain(&chain, clear, 0).expect("depth chain");
    assert_same_targets(&ours, &proven, "depth hand-off");
    let presented = final_pixels(&mut guest, &ours[1]);
    assert!(
        presented
            .chunks_exact(4)
            .all(|texel| texel == [0, 0, 0, 255]),
        "far draw occluded by the stored depth"
    );
}

#[test]
fn inexact_and_own_target_samples_refuse_named() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let clear = [0.0, 0.0, 0.0, 1.0];
    let writer = at_addr(scene(vec![eligible(draw([1.0, 0.0, 0.0, 1.0]))]), 0x4000);
    guest
        .execute_chain(std::slice::from_ref(&writer), clear, 64)
        .expect("writer");

    // A texture running past the retained surface's
    // bytes and the grace row past them reads pixels
    // no upload spells and refuses whole named. One
    // naming the scene's own target exact stands as
    // its self window instead: the attachment as the
    // pass found it, the retained red whole.
    let sample_at = |addr: u32, width: u32, height: u32| {
        let mut sample = eligible(textured_draw(2, 0.25, 0.75));
        let tex =
            &mut std::sync::Arc::make_mut(&mut sample.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = addr;
        tex.width = width;
        tex.height = height;
        tex.row_bytes = width * 4;
        tex.base_format = 0x0c;
        tex.guest_bytes_unwritten = true;
        tex.rgba = Texels::ready(vec![0u8; (width * height * 4) as usize]);
        sample
    };
    let inexact = vec![at_addr(scene(vec![sample_at(0x4000, 4, 11)]), 0x8000)];
    assert!(matches!(
        guest.execute_chain(&inexact, clear, 64),
        Err(GuestError::Refused { detail, .. })
            if detail == "texture meets a retained surface inexactly"
    ));
    let own = vec![at_addr(scene(vec![sample_at(0x4000, 8, 4)]), 0x4000)];
    let targets = guest
        .execute_chain(&own, clear, 64)
        .expect("own exact window");
    assert!(
        targets[0]
            .rgba
            .chunks_exact(4)
            .all(|texel| texel == [255, 0, 0, 255]),
        "the loaded picture stands whole"
    );
    let _ = device;
}

#[test]
fn a_deferred_chain_presents_predicted_and_finishes_at_the_next_head() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 0.0, 1.0];

    // A small intermediate target names its writeback
    // bytes beside a presentable final: the colour
    // readback does not refuse the hold, because its
    // copy queues in the pass that painted it.
    let mut small = at_addr(scene(vec![eligible(draw([0.0, 1.0, 0.0, 1.0]))]), 0x14000);
    {
        let target = small.target.as_mut().expect("target");
        target.width = 4;
        target.height = 2;
        target.stride_px = 4;
    }
    let chain = vec![
        small,
        at_addr(scene(vec![eligible(draw([0.0, 0.0, 1.0, 1.0]))]), 0x18000),
    ];
    let proven = drawn(proven_chain(&mut renderer, &device, &chain, clear, 16));
    let pending = guest.submit_chain(&chain, clear, 16).expect("submit");
    assert!(pending.deferrable(), "gate allows the hold");
    assert_eq!(pending.defer_refusal_reason(), None);
    assert!(pending.readback_owed(), "small writeback crosses at finish");
    assert!(guest.chain_pending(), "one chain stands held");
    assert_eq!(guest.frames_held(), 1, "final slot stands submitted");
    let predicted = pending.predicted_final_image().expect("predicted image");

    // The predicted image presents in place queued
    // behind the unfinished chain, pixel-exact blue,
    // before any fence drain.
    let presented = guest
        .present_final_offscreen(
            clear,
            predicted,
            (8, 4),
            Orientation::Identity,
            Scaling::Fit,
            PresentFilter::Nearest,
        )
        .expect("predicted presents");
    assert!(
        presented
            .chunks_exact(4)
            .all(|texel| texel == [0, 0, 255, 255]),
        "predicted final image paints blue"
    );

    // One unfinished chain at a time: a second chain, a
    // CPU picture and an invalidation each refuse by
    // name while the hold stands, recording nothing.
    assert!(matches!(
        guest.execute_chain(&chain, clear, 16),
        Err(GuestError::Unsupported(
            "guest chain already pending its finish"
        ))
    ));
    assert!(matches!(
        guest.present_picture_offscreen(
            clear,
            (8, 4),
            &[0u8; 8 * 4 * 4],
            Some(1),
            (8, 4),
            Orientation::Identity,
            Scaling::Fit,
            PresentFilter::Nearest,
        ),
        Err(GuestError::Unsupported(
            "guest chain already pending its finish"
        ))
    ));
    assert!(matches!(
        guest.invalidate_scenes(&chain),
        Err(GuestError::Unsupported(
            "guest chain already pending its finish"
        ))
    ));
    assert!(guest.chain_pending(), "refusals leave the hold standing");

    // The finish at the next head hands back the same
    // targets the proven chain drew, intermediate
    // writeback bytes included, and frees the slot.
    let ours = guest.finish_chain(pending, true).expect("finish");
    assert_same_targets(&ours, &proven, "deferred chain");
    assert_eq!(
        ours[0].rgba,
        [0u8, 255, 0, 255].repeat(8),
        "small writeback bytes harvest exact"
    );
    assert_eq!(
        ours[1].final_image.expect("final image").generation,
        predicted.generation,
        "finish confirms the predicted identity"
    );
    assert!(!guest.chain_pending(), "finish drains the hold");
    assert_eq!(guest.frames_held(), 0, "slot frees at the fence");
    let summary = guest.summary();
    assert!(summary.contains("pending=0"), "{summary}");
    assert!(summary.contains("deferred=1"), "{summary}");
    assert!(summary.contains("finished_deferred=1"), "{summary}");
    assert!(summary.contains("deferred_readback=1"), "{summary}");
    assert!(summary.contains("graveyard=0"), "{summary}");

    // The next chain records over the same final
    // surface: command pair, fence and slot recycled
    // whole after the deferred finish.
    let chain = vec![at_addr(
        scene(vec![eligible(draw([1.0, 0.0, 0.0, 1.0]))]),
        0x18000,
    )];
    let ours = guest.execute_chain(&chain, clear, 0).expect("next chain");
    let presented = final_pixels(&mut guest, &ours[0]);
    assert!(
        presented
            .chunks_exact(4)
            .all(|texel| texel == [255, 0, 0, 255]),
        "next chain paints red over the held surface"
    );
    eprintln!("{}", guest.summary());
}

#[test]
fn the_gate_refuses_a_small_final_and_holds_a_depth_writeback() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 0.0, 1.0];

    // A small final a writeback names crosses by
    // bytes, so the hold refuses as not presentable
    // and the chain finishes at submission, target
    // for target with the proven chain.
    let chain = vec![at_addr(
        scene(vec![eligible(draw([1.0, 0.0, 0.0, 1.0]))]),
        0x1000,
    )];
    let proven = drawn(proven_chain(&mut renderer, &device, &chain, clear, 64));
    let pending = guest.submit_chain(&chain, clear, 64).expect("submit small");
    assert!(!pending.deferrable(), "small final does not hold");
    assert_eq!(
        pending.defer_refusal(),
        Some(super::super::chain_finish::DeferRefusal::NotPresentable)
    );
    assert!(pending.predicted_final_image().is_none());
    assert!(!guest.chain_pending(), "synchronous finish leaves no hold");
    let ours = guest.finish_chain(pending, false).expect("finish small");
    assert_same_targets(&ours, &proven, "small final synchronous");

    // A small depth store owes a depth writeback: its
    // copy queues in the pass that painted it, so the
    // hold stands, the predicted final presents behind
    // it, and the plane harvests at the finish exact
    // against the proven chain.
    let mut store = at_addr(scene(vec![eligible(draw([0.0, 1.0, 0.0, 1.0]))]), 0x4000);
    store.depth_addr = 0x8000;
    // DF32, linear, stride 32 samples, FORCE_STORE.
    store.zls_control = 0x0004_4000 | 0x4;
    let mut final_pass = at_addr(scene(vec![eligible(draw([0.0, 0.0, 1.0, 1.0]))]), 0xc000);
    {
        let target = final_pass.target.as_mut().expect("target");
        target.width = 16;
        target.height = 8;
        target.stride_px = 16;
        // The draw paints the whole larger target, so
        // no small painted region names a writeback
        // either: depth is the only writeback standing.
        final_pass.draws[0].viewport = [8.0, 8.0, 4.0, -4.0, 0.5, 0.5];
    }
    let chain = vec![store, final_pass];
    let proven = drawn(proven_chain(&mut renderer, &device, &chain, clear, 32));
    let pending = guest.submit_chain(&chain, clear, 32).expect("submit depth");
    assert!(pending.deferrable(), "depth writeback holds");
    assert_eq!(pending.defer_refusal(), None);
    assert!(pending.predicted_final_image().is_some());
    assert!(guest.chain_pending(), "depth chain held across the frame");
    let ours = guest.finish_chain(pending, true).expect("finish depth");
    assert_same_targets(&ours, &proven, "depth writeback harvested at finish");
    assert_eq!(ours[0].depth_writeback.len(), 1, "depth plane harvested");
    let summary = guest.summary();
    assert!(summary.contains("defer_refused=1/0"), "{summary}");
    assert!(summary.contains("deferred=1"), "{summary}");
    assert!(summary.contains("depth_writeback=1"), "{summary}");
    assert!(summary.contains("depth_held=0"), "{summary}");
    eprintln!("{summary}");
}

/// Speed shape, run explicitly: one two-pass chain -
/// write a target, sample it exact into the final pass -
/// through the refounded guest path and the proven
/// chain on this host, reused instances. Prices this
/// slice on lavapipe only; the guest speed gate stays
/// blocked until the phone measures it.
#[test]
#[ignore = "bench: run with --ignored"]
fn bench_guest_chain_against_proven() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let mut sample = eligible(textured_draw(2, 0.25, 0.75));
    {
        let tex =
            &mut std::sync::Arc::make_mut(&mut sample.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = 0x4000;
        tex.width = 8;
        tex.height = 4;
        tex.row_bytes = 32;
        tex.base_format = 0x0c;
        tex.guest_bytes_unwritten = true;
        tex.rgba = Texels::ready(vec![0u8; 8 * 4 * 4]);
    }
    let chain = vec![
        at_addr(scene(vec![eligible(draw([1.0, 0.0, 0.0, 1.0]))]), 0x4000),
        at_addr(scene(vec![sample]), 0x8000),
    ];
    guest.execute_chain(&chain, [0.0; 4], 16).expect("warmup");
    let rounds = 100;
    let start = std::time::Instant::now();
    let mut targets = Vec::new();
    for _ in 0..rounds {
        targets = guest
            .execute_chain(&chain, [0.0; 4], 16)
            .expect("bench guest");
    }
    let guest_elapsed = start.elapsed();
    // The same chain held across a guest frame each
    // round: submit without the fence drain, finish at
    // the next head. The record segment is the serial
    // cost the present head pays; the total prices the
    // same work with the drain moved, on lavapipe
    // where the GPU work itself runs on host threads.
    let start = std::time::Instant::now();
    let mut record_total = std::time::Duration::ZERO;
    for _ in 0..rounds {
        let pending = guest
            .submit_chain(&chain, [0.0; 4], 16)
            .expect("bench submit");
        assert!(pending.deferrable(), "bench chain holds");
        record_total += pending.record_elapsed();
        targets = guest.finish_chain(pending, true).expect("bench finish");
    }
    let deferred_elapsed = start.elapsed();
    // The final image presented in place, offscreen
    // with its readback: the swapchain cycle records
    // the same quad without that readback, so this is
    // an upper bound on the present's host cost, never
    // a phone frame time.
    let image = targets[1].final_image.expect("final image stands");
    let start = std::time::Instant::now();
    for _ in 0..rounds {
        guest
            .present_final_offscreen(
                [0.0; 4],
                image,
                (16, 8),
                Orientation::Identity,
                Scaling::Fit,
                PresentFilter::SharpBilinear,
            )
            .expect("bench present final");
    }
    let present_elapsed = start.elapsed();
    let mut renderer = GxmSceneRenderer::new(&device);
    renderer
        .draw_chain(&device, &chain, [0.0; 4], 16)
        .expect("warmup proven");
    let start = std::time::Instant::now();
    for _ in 0..rounds {
        renderer
            .draw_chain(&device, &chain, [0.0; 4], 16)
            .expect("bench proven");
    }
    let proven_elapsed = start.elapsed();
    eprintln!(
        "guest chain x{rounds} (lavapipe only): refounded {:?} ({:?}/chain), \
         deferred {:?} ({:?}/chain, record {:?}/chain), \
         present-final-offscreen {:?} ({:?}/present), \
         proven {:?} ({:?}/chain); {}",
        guest_elapsed,
        guest_elapsed / rounds,
        deferred_elapsed,
        deferred_elapsed / rounds,
        record_total / rounds,
        present_elapsed,
        present_elapsed / rounds,
        proven_elapsed,
        proven_elapsed / rounds,
        guest.summary()
    );
}

/// One summary counter whole, by its `name=` spelling.
fn summary_count(summary: &str, name: &str) -> u64 {
    summary
        .split_whitespace()
        .find_map(|word| word.strip_prefix(name)?.strip_prefix('='))
        .unwrap_or_else(|| panic!("summary names {name}: {summary}"))
        .parse()
        .expect("counter number")
}

/// Retained colour and depth rest in the layout their
/// readers name - shader-read and depth read-only - so
/// presenting the final image flips nothing around the
/// quad, a raw grid resolves with no flip either side,
/// and the depth resting transition rides the colour
/// tail barrier whole. Steady barrier counts a chain
/// plus its present, pixels exact either way.
#[test]
fn resting_reader_layout_presents_without_flip_flop() {
    let _knob = knob_read_lock();
    let Some(_device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let clear = [0.0, 0.0, 0.0, 1.0];

    // A plain final with a retained depth store beside
    // it: the tail leaves both surfaces resting where
    // their readers stand.
    let mut depth_scene = at_addr(scene(vec![eligible(draw([1.0, 0.0, 0.0, 1.0]))]), 0x1000);
    depth_scene.depth_addr = 0x4000;
    depth_scene.stencil_addr = 0x5000;
    depth_scene.zls_control = 0x0006_6000;
    let chain = vec![depth_scene];
    let targets = guest.execute_chain(&chain, clear, 0).expect("depth chain");
    assert!(targets[0].final_image.is_some(), "final image stands");
    let presented = final_pixels(&mut guest, &targets[0]);
    assert!(
        presented
            .chunks_exact(4)
            .all(|texel| texel == [255, 0, 0, 255]),
        "depth final presents exact"
    );
    let before = summary_count(&guest.summary(), "barriers");
    let targets = guest
        .execute_chain(&chain, clear, 0)
        .expect("depth chain steady");
    let presented = final_pixels(&mut guest, &targets[0]);
    assert!(
        presented
            .chunks_exact(4)
            .all(|texel| texel == [255, 0, 0, 255]),
        "depth final presents exact steady"
    );
    let depth_barriers = summary_count(&guest.summary(), "barriers") - before;
    eprintln!("resting depth chain plus present barriers: {depth_barriers}");
    // The pass transitions its attachments whole, so
    // the steady chain and its present stand no
    // explicit barrier at all.
    assert_eq!(depth_barriers, 0, "resting depth barrier count");

    // A raw final picture: its pending attachment
    // rests shader-read whole, the present resolve
    // averages its samples direct and the quad
    // samples the resolved picture, no expansion or
    // barrier flipping either image.
    let mut raw = at_addr(scene(vec![eligible(draw([0.0, 1.0, 0.0, 1.0]))]), 0x8000);
    {
        let target = raw.target.as_mut().expect("target");
        target.multisample = 2;
        target.msaa_downscale = false;
        target.stride_px = 16;
    }
    let chain = vec![raw];
    let targets = guest.execute_chain(&chain, clear, 0).expect("raw chain");
    assert!(targets[0].final_image.is_some(), "raw final image stands");
    let presented = final_pixels(&mut guest, &targets[0]);
    assert!(
        presented
            .chunks_exact(4)
            .all(|texel| texel == [0, 255, 0, 255]),
        "raw final presents exact"
    );
    let before = summary_count(&guest.summary(), "barriers");
    let targets = guest
        .execute_chain(&chain, clear, 0)
        .expect("raw chain steady");
    let presented = final_pixels(&mut guest, &targets[0]);
    assert!(
        presented
            .chunks_exact(4)
            .all(|texel| texel == [0, 255, 0, 255]),
        "raw final presents exact steady"
    );
    let raw_barriers = summary_count(&guest.summary(), "barriers") - before;
    eprintln!("resting raw chain plus present barriers: {raw_barriers}");
    assert_eq!(raw_barriers, 0, "resting raw barrier count");
}

/// A raw picture stands in its pending attachment
/// alone until a grid reader names it: presenting
/// resolves its samples direct with no expansion, a
/// composing pass adopts the attachment with no seed,
/// and sampling the stored grid materialises the
/// expansion once, in the reader's prerender.
#[test]
fn raw_expand_defers_until_a_grid_reader_names_it() {
    let _knob = knob_read_lock();
    let Some(_device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let clear = [0.0, 0.0, 0.0, 1.0];
    let raw = |draw: GxmDraw| {
        let mut shape = at_addr(scene(vec![draw]), 0x8000);
        let target = shape.target.as_mut().expect("target");
        target.multisample = 2;
        target.msaa_downscale = false;
        target.stride_px = 16;
        shape
    };

    let targets = guest
        .execute_chain(&[raw(eligible(draw([1.0, 0.0, 0.0, 1.0])))], clear, 0)
        .expect("raw chain");
    let presented = final_pixels(&mut guest, &targets[0]);
    assert!(
        presented
            .chunks_exact(4)
            .all(|texel| texel == [255, 0, 0, 255]),
        "pending raw presents exact"
    );
    let summary = guest.summary();
    assert_eq!(summary_count(&summary, "expand_partial"), 0, "{summary}");
    assert_eq!(summary_count(&summary, "aux_expand"), 0, "{summary}");
    assert_eq!(summary_count(&summary, "expand_deferred"), 1, "{summary}");
    assert_eq!(summary_count(&summary, "aux_resolve_present"), 1, "{summary}");

    // Compose over the pending picture: the attachment
    // loads whole, no seed contracts a grid first.
    let targets = guest
        .execute_chain(&[raw(blended([0.0, 0.0, 1.0, 0.5]))], clear, 0)
        .expect("raw compose chain");
    let presented = final_pixels(&mut guest, &targets[0]);
    assert!(
        presented
            .chunks_exact(4)
            .all(|texel| texel == [127, 0, 128, 255]),
        "adopted raw composes exact: {presented:?}"
    );
    let summary = guest.summary();
    assert_eq!(summary_count(&summary, "aux_expand"), 0, "{summary}");
    assert_eq!(summary_count(&summary, "aux_seed"), 0, "{summary}");
    assert_eq!(summary_count(&summary, "expand_adopted"), 1, "{summary}");
    assert_eq!(summary_count(&summary, "expand_deferred"), 2, "{summary}");

    // Sample the stored grid exact: the expansion
    // materialises once before the reader, and the
    // stale captured texels never paint.
    let mut sample = eligible(textured_draw(2, 0.25, 0.75));
    {
        let tex =
            &mut std::sync::Arc::make_mut(&mut sample.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = 0x8000;
        tex.width = 16;
        tex.height = 8;
        tex.row_bytes = 64;
        tex.base_format = 0x0c;
        tex.guest_bytes_unwritten = true;
        tex.rgba = Texels::ready([0, 255, 0, 255].repeat(128));
    }
    let targets = guest
        .execute_chain(&[at_addr(scene(vec![sample]), 0x9000)], clear, 0)
        .expect("grid sample chain");
    let presented = final_pixels(&mut guest, &targets[0]);
    assert!(
        presented
            .chunks_exact(4)
            .all(|texel| texel == [127, 0, 128, 255]),
        "materialised grid samples exact: {presented:?}"
    );
    let summary = guest.summary();
    assert_eq!(summary_count(&summary, "aux_expand"), 1, "{summary}");
    assert_eq!(summary_count(&summary, "expand_materialised"), 1, "{summary}");
}

/// A raw float picture storing no alpha lane adopts
/// its pending attachment whole: the alpha stands one
/// in every sample whatever the draws wrote, a blend
/// reading destination alpha reads that one inside the
/// pass and across the compose, and no seed contracts
/// a grid between the passes.
#[test]
fn a_raw_float_picture_without_alpha_adopts_its_samples() {
    let _knob = knob_read_lock();
    let Some(_device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let clear = [0.0, 0.0, 0.0, 0.0];
    let raw = |draws: Vec<GxmDraw>| {
        let mut shape = at_addr(scene(draws), 0x8000);
        let target = shape.target.as_mut().expect("target");
        target.format = 0x2100_0000;
        target.multisample = 2;
        target.msaa_downscale = false;
        target.stride_px = 16;
        shape
    };

    // Red written with alpha zero, then green blended
    // by destination alpha alone: the lane the format
    // never stored reads one, so green replaces red
    // whole instead of blending over a written zero.
    let mut by_dst_alpha = eligible(draw([0.0, 1.0, 0.0, 0.0]));
    by_dst_alpha.gxp.as_mut().expect("gxp").blend_state = [15, 1, 1, 8, 0, 1, 0];
    let targets = guest
        .execute_chain(
            &[raw(vec![
                eligible(draw([1.0, 0.0, 0.0, 0.0])),
                by_dst_alpha,
            ])],
            clear,
            0,
        )
        .expect("raw float chain");
    // A float raw final hands back its resolved
    // half-float bytes whole.
    let presented = &targets[0].rgba;
    assert!(
        presented
            .chunks_exact(8)
            .all(|texel| texel == [0, 0, 0, 60, 0, 0, 0, 60]),
        "destination alpha stands one: {presented:?}"
    );

    // Compose half blue over the pending samples: the
    // attachment loads whole, no expansion or seed
    // stands between the passes, and alpha stays one.
    let targets = guest
        .execute_chain(&[raw(vec![blended([0.0, 0.0, 1.0, 0.5])])], clear, 0)
        .expect("raw float compose");
    // The draw's alpha stands at its attribute byte,
    // 128/255, so green keeps 127/255 beside it.
    let presented = &targets[0].rgba;
    assert!(
        presented
            .chunks_exact(8)
            .all(|texel| texel == [0, 0, 247, 55, 4, 56, 0, 60]),
        "adopted float composes exact: {presented:?}"
    );
    let summary = guest.summary();
    assert_eq!(summary_count(&summary, "aux_expand"), 0, "{summary}");
    assert_eq!(summary_count(&summary, "aux_seed"), 0, "{summary}");
    assert_eq!(summary_count(&summary, "expand_adopted"), 1, "{summary}");
}

/// An overlay seed crop paints the pass's own samples
/// whole where its base needs no contract: a raw
/// compose adopts its pending samples and the crop
/// overwrites its rectangle alone, and a resolved
/// compose over the seed's zero grace clears to that
/// zero and paints its crops, neither materialising a
/// grid nor contracting a seed between the passes.
#[test]
fn seed_crops_paint_the_samples_without_a_contract() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let clear = [0.0, 0.0, 0.0, 1.0];

    // Raw red standing pending, a plain green surface
    // written over its grid's first two rows in the
    // same chain, then half blue composing over both:
    // the crops paint their rectangles over the loaded
    // samples whole, byte for byte as the proven chain
    // seeds the same composition.
    let raw = |draw: GxmDraw| {
        let mut shape = at_addr(scene(vec![draw]), 0x8000);
        let target = shape.target.as_mut().expect("target");
        target.multisample = 2;
        target.msaa_downscale = false;
        target.stride_px = 16;
        shape
    };
    let green = [0.0, 1.0, 0.0, 1.0];
    let quad: Vec<GxmDraw> = [
        [[-1.0, -1.0, 0.0, 1.0], [1.0, -1.0, 0.0, 1.0], [-1.0, 1.0, 0.0, 1.0]],
        [[1.0, -1.0, 0.0, 1.0], [1.0, 1.0, 0.0, 1.0], [-1.0, 1.0, 0.0, 1.0]],
    ]
    .into_iter()
    .map(|positions| {
        let mut draw = eligible(draw(green));
        draw.viewport = [2.0, 4.0, 2.0, -4.0, 0.5, 0.5];
        let gxp = draw.gxp.as_mut().expect("gxp");
        gxp.viewport = [2.0, 4.0, 2.0, -4.0, 0.5, 0.5];
        gxp.vertices = vertices_at(positions, green).into();
        draw
    })
    .collect();
    let mut neighbour = at_addr(scene(quad), 0x8000);
    {
        let target = neighbour.target.as_mut().expect("target");
        target.width = 4;
        target.height = 8;
        target.stride_px = 4;
    }
    let mut guest = GuestRecorder::open().expect("guest opens");
    let targets = guest
        .execute_chain(
            &[
                raw(eligible(draw([1.0, 0.0, 0.0, 1.0]))),
                neighbour.clone(),
                raw(blended([0.0, 0.0, 1.0, 0.5])),
            ],
            clear,
            0,
        )
        .expect("raw crop compose");
    let mut renderer = GxmSceneRenderer::new(&device);
    let proven = drawn(proven_chain(
        &mut renderer,
        &device,
        &[
            raw(eligible(draw([1.0, 0.0, 0.0, 1.0]))),
            neighbour.clone(),
            raw(blended([0.0, 0.0, 1.0, 0.5])),
        ],
        clear,
        64,
    ));
    let presented = final_pixels(&mut guest, &targets[2]);
    assert_eq!(presented, &*proven[2].rgba, "crop compose vs proven");
    for (at, texel) in presented.chunks_exact(4).enumerate() {
        let want = if at < 4 {
            [0, 127, 128, 255]
        } else if at < 8 {
            [64, 64, 128, 255]
        } else {
            [127, 0, 128, 255]
        };
        assert_eq!(texel, want, "crop compose texel {at}: {presented:?}");
    }
    let summary = guest.summary();
    assert!(summary_count(&summary, "aux_seed_crop") >= 1, "{summary}");
    assert_eq!(
        summary_count(&summary, "aux_seed"),
        summary_count(&summary, "aux_seed_crop"),
        "{summary}"
    );
    assert_eq!(summary_count(&summary, "expand_partial"), 1, "{summary}");
    assert_eq!(summary_count(&summary, "expand_materialised"), 0, "{summary}");
    assert_eq!(summary_count(&summary, "expand_adopted"), 1, "{summary}");

    // A resolved compose offset into the retained red,
    // its last row in the seed's zero grace: the crops
    // paint over a cleared zero base, byte for byte as
    // the proven chain seeds it, with no contract seed
    // standing between them.
    let mut over = at_addr(scene(vec![blended([0.0, 1.0, 0.0, 0.5])]), 0x1010);
    {
        let target = over.target.as_mut().expect("target");
        target.multisample = 2;
        target.msaa_downscale = true;
    }
    let chain = vec![
        at_addr(scene(vec![eligible(draw([1.0, 0.0, 0.0, 1.0]))]), 0x1000),
        over,
    ];
    let mut guest = GuestRecorder::open().expect("guest opens");
    let mut renderer = GxmSceneRenderer::new(&device);
    let proven = drawn(proven_chain(&mut renderer, &device, &chain, clear, 64));
    let ours = guest.execute_chain(&chain, clear, 64).expect("resolved crop");
    assert_same_targets(&ours, &proven, "resolved crop compose");
    let summary = guest.summary();
    assert!(summary_count(&summary, "aux_seed_crop") >= 1, "{summary}");
    assert_eq!(
        summary_count(&summary, "aux_seed"),
        summary_count(&summary, "aux_seed_crop"),
        "{summary}"
    );
    assert_eq!(summary_count(&summary, "aux_expand"), 0, "{summary}");
}

/// A byte or decode seed paints the pass's own
/// samples direct from the scratch its groups painted:
/// no copy back into the retained picture, no decode
/// conversion into it and no contract seed stands
/// between the groups and the draws, plain, gamma,
/// packed and float alike, resolved and raw.
/// Every shape compares byte for byte against the
/// proven chain, and the summary counts the direct
/// seed beside the seed family total.
#[test]
fn seed_bytes_and_decode_paint_the_samples_direct() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let clear = [0.0, 0.0, 0.0, 1.0];
    let green = [0.0, 1.0, 0.0, 0.5];
    // Two tones, so a byte shift or a wrong stored
    // texel shows in the seeded picture whole.
    let writer = |gamma: bool| {
        let mut left = eligible(draw([1.0, 0.0, 0.0, 1.0]));
        left.region_clip = vitars_platform::gpu::RegionClip {
            mode: vitars_platform::gpu::RegionClip::INSIDE,
            rect: [0, 0, 3, 3],
        };
        let mut shape = at_addr(
            scene(vec![eligible(draw([0.0, 0.0, 1.0, 1.0])), left]),
            0x1000,
        );
        shape.target.as_mut().expect("target").gamma = gamma;
        shape
    };
    let over = |addr: u32, format: u32, gamma: bool, raw: bool| {
        let mut shape = at_addr(scene(vec![blended(green)]), addr);
        let target = shape.target.as_mut().expect("target");
        target.format = format;
        target.gamma = gamma;
        target.multisample = 2;
        target.msaa_downscale = !raw;
        if raw {
            target.width = 4;
            target.height = 4;
            target.stride_px = 8;
        }
        shape
    };
    // A wider writer whose bytes cover a narrow or
    // wide target's whole seed rows.
    let wide_writer = {
        let mut shape = writer(false);
        let target = shape.target.as_mut().expect("target");
        target.width = 16;
        target.height = 8;
        target.stride_px = 16;
        shape
    };
    let mut plain = over(0x1002, 0, false, false);
    plain.depth_addr = 0x14000;
    plain.zls_control = 0x4;
    let shapes: Vec<(&str, Vec<RenderScene>)> = vec![
        ("plain byte seed direct", vec![writer(false), plain]),
        (
            "gamma byte seed direct",
            vec![writer(true), over(0x1002, 0, true, false)],
        ),
        (
            "float decode seed direct",
            vec![writer(false), over(0x1010, 0x2100_0000, false, false)],
        ),
        (
            "packed decode seed direct",
            vec![wide_writer, over(0x1010, 0x3000_0000, false, false)],
        ),
        (
            "raw byte seed direct",
            vec![
                writer(false),
                at_addr(scene(vec![eligible(draw([1.0, 0.0, 0.0, 1.0]))]), 0x1080),
                over(0x1002, 0, false, true),
            ],
        ),
    ];
    for (what, chain) in &shapes {
        let mut guest = GuestRecorder::open().expect("guest opens");
        let mut renderer = GxmSceneRenderer::new(&device);
        let proven = drawn(proven_chain(&mut renderer, &device, chain, clear, 64));
        let ours = guest
            .execute_chain(chain, clear, 64)
            .unwrap_or_else(|why| panic!("{what}: {why:?}"));
        assert_same_targets(&ours, &proven, what);
        let summary = guest.summary();
        assert_eq!(
            summary_count(&summary, "aux_seed_direct"),
            1,
            "{what}: {summary}"
        );
        assert_eq!(summary_count(&summary, "aux_seed"), 1, "{what}: {summary}");
        assert_eq!(
            summary_count(&summary, "aux_seed_decode"),
            0,
            "{what}: {summary}"
        );
        assert_eq!(
            summary_count(&summary, "aux_convert"),
            0,
            "{what}: {summary}"
        );
        assert_eq!(
            summary_count(&summary, "expand_materialised"),
            0,
            "{what}: {summary}"
        );
    }

    // A complete decode seed over a pending raw grid
    // materialises nothing whole: the grid stands
    // from an earlier chain, the plain writers over
    // its bytes stand as the seed's only groups, so
    // the pending samples the seed overwrites never
    // expand into the picture first.
    let raw_float = |draw: GxmDraw| {
        let mut shape = at_addr(scene(vec![draw]), 0x8000);
        let target = shape.target.as_mut().expect("target");
        target.format = 0x2100_0000;
        target.multisample = 2;
        target.msaa_downscale = false;
        target.stride_px = 16;
        shape
    };
    let mut covering = at_addr(scene(vec![eligible(draw([0.0, 0.0, 1.0, 1.0]))]), 0x8000);
    {
        let target = covering.target.as_mut().expect("target");
        target.width = 16;
        target.height = 8;
        target.stride_px = 16;
    }
    let mut neighbour = at_addr(scene(vec![eligible(draw(green))]), 0x8030);
    {
        let target = neighbour.target.as_mut().expect("target");
        target.width = 4;
        target.height = 8;
        target.stride_px = 16;
    }
    let first = vec![raw_float(eligible(draw([1.0, 0.0, 0.0, 1.0])))];
    let chain = vec![covering, neighbour, raw_float(blended(green))];
    let mut guest = GuestRecorder::open().expect("guest opens");
    let mut renderer = GxmSceneRenderer::new(&device);
    drawn(proven_chain(&mut renderer, &device, &first, clear, 64));
    let proven = drawn(proven_chain(&mut renderer, &device, &chain, clear, 64));
    guest
        .execute_chain(&first, clear, 64)
        .expect("pending grid stands");
    let ours = guest
        .execute_chain(&chain, clear, 64)
        .expect("complete seed over pending grid");
    assert_eq!(
        ours[2].rgba.as_slice(),
        &*proven[2].rgba,
        "complete seed over pending grid pixels"
    );
    let summary = guest.summary();
    assert_eq!(summary_count(&summary, "aux_seed_direct"), 1, "{summary}");
    assert_eq!(summary_count(&summary, "expand_materialised"), 0, "{summary}");
    assert_eq!(summary_count(&summary, "aux_expand"), 0, "{summary}");
}

/// A small reader of a pending raw grid expands only
/// the rectangle it reads: the pending attachment
/// stands for a later compose or present, a reader
/// inside the expanded rectangle expands nothing, and
/// a whole-grid reader still materialises the rest
/// once. The grid's right half is green and its left
/// red, so a partial expansion painting the wrong
/// samples shows in the small reader's pixels.
#[test]
fn a_small_grid_reader_expands_only_its_rectangle() {
    let _knob = knob_read_lock();
    let Some(_device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let clear = [0.0, 0.0, 0.0, 1.0];
    let mut left = eligible(draw([1.0, 0.0, 0.0, 1.0]));
    left.region_clip = vitars_platform::gpu::RegionClip {
        mode: vitars_platform::gpu::RegionClip::INSIDE,
        rect: [0, 0, 3, 3],
    };
    let mut raw = at_addr(
        scene(vec![eligible(draw([0.0, 1.0, 0.0, 1.0])), left]),
        0x8000,
    );
    {
        let target = raw.target.as_mut().expect("target");
        target.multisample = 2;
        target.msaa_downscale = false;
        target.stride_px = 16;
    }
    guest.execute_chain(&[raw], clear, 0).expect("raw chain");
    let summary = guest.summary();
    assert_eq!(summary_count(&summary, "aux_expand"), 0, "{summary}");
    assert_eq!(summary_count(&summary, "expand_deferred"), 1, "{summary}");

    // A 4x2 window over the grid's green right half:
    // one partial expansion, no whole materialisation.
    let sample = |addr: u32, width: u32, height: u32| {
        let mut sample = eligible(textured_draw(2, 0.25, 0.75));
        let tex =
            &mut std::sync::Arc::make_mut(&mut sample.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = addr;
        tex.width = width;
        tex.height = height;
        tex.row_bytes = 64;
        tex.base_format = 0x0c;
        tex.guest_bytes_unwritten = true;
        tex.rgba = Texels::ready(vec![0u8; (width * height * 4) as usize]);
        sample
    };
    let targets = guest
        .execute_chain(
            &[at_addr(scene(vec![sample(0x8020, 4, 2)]), 0x9000)],
            clear,
            0,
        )
        .expect("small grid reader");
    let presented = final_pixels(&mut guest, &targets[0]);
    assert!(
        presented
            .chunks_exact(4)
            .all(|texel| texel == [0, 255, 0, 255]),
        "small reader reads its green rectangle: {presented:?}"
    );
    let summary = guest.summary();
    assert_eq!(summary_count(&summary, "aux_expand"), 1, "{summary}");
    assert_eq!(summary_count(&summary, "expand_partial"), 1, "{summary}");
    assert_eq!(summary_count(&summary, "expand_materialised"), 0, "{summary}");

    // A narrower window inside the expanded rectangle
    // reads the standing grid texels: no second
    // expansion stands between it and its pixels.
    let targets = guest
        .execute_chain(
            &[at_addr(scene(vec![sample(0x8028, 2, 2)]), 0xa000)],
            clear,
            0,
        )
        .expect("contained grid reader");
    let presented = final_pixels(&mut guest, &targets[0]);
    assert!(
        presented
            .chunks_exact(4)
            .all(|texel| texel == [0, 255, 0, 255]),
        "contained reader reads the standing rectangle: {presented:?}"
    );
    let summary = guest.summary();
    assert_eq!(summary_count(&summary, "aux_expand"), 1, "{summary}");
    assert_eq!(summary_count(&summary, "expand_partial"), 1, "{summary}");

    // Composing over the picture adopts the pending
    // attachment the partial expansion kept, with no
    // seed and no further expansion between them.
    let mut compose = at_addr(scene(vec![blended([0.0, 0.0, 1.0, 0.5])]), 0x8000);
    {
        let target = compose.target.as_mut().expect("target");
        target.multisample = 2;
        target.msaa_downscale = false;
        target.stride_px = 16;
    }
    guest
        .execute_chain(&[compose], clear, 0)
        .expect("raw compose after partial");
    let summary = guest.summary();
    assert_eq!(summary_count(&summary, "aux_expand"), 1, "{summary}");
    assert_eq!(summary_count(&summary, "aux_seed"), 0, "{summary}");
    assert_eq!(summary_count(&summary, "expand_adopted"), 1, "{summary}");

    // The whole grid exact materialises once, and the
    // red left half the partial expansion never wrote
    // paints from the pending samples whole, composed
    // blue over both halves alike.
    let targets = guest
        .execute_chain(
            &[at_addr(scene(vec![sample(0x8000, 16, 8)]), 0xb000)],
            clear,
            0,
        )
        .expect("whole grid reader");
    let presented = final_pixels(&mut guest, &targets[0]);
    for (at, texel) in presented.chunks_exact(4).enumerate() {
        if at % 8 < 4 {
            assert_eq!(texel, [127, 0, 128, 255], "whole grid texel {at}");
        } else {
            assert!(
                texel[0] == 0 && texel[1] >= 127 && texel[2] == 128 && texel[3] == 255,
                "whole grid texel {at}: {presented:?}"
            );
        }
    }
    let summary = guest.summary();
    assert_eq!(summary_count(&summary, "aux_expand"), 2, "{summary}");
    assert_eq!(summary_count(&summary, "expand_materialised"), 1, "{summary}");

    // A single-sample pass at the grid extent loads
    // the pending picture whole: the grid
    // materialises for its load, its blue paints
    // where the draw stands, and the loaded red
    // stands everywhere the draw does not reach.
    let mut raw = at_addr(scene(vec![eligible(draw([1.0, 0.0, 0.0, 1.0]))]), 0x8000);
    {
        let target = raw.target.as_mut().expect("target");
        target.multisample = 2;
        target.msaa_downscale = false;
        target.stride_px = 16;
    }
    guest.execute_chain(&[raw], clear, 0).expect("raw again");
    let mut plain = at_addr(scene(vec![eligible(draw([0.0, 0.0, 1.0, 1.0]))]), 0x8000);
    {
        let target = plain.target.as_mut().expect("target");
        target.width = 16;
        target.height = 8;
        target.stride_px = 16;
    }
    let targets = guest
        .execute_chain(&[plain], clear, 0)
        .expect("plain over grid extent");
    let presented = final_pixels(&mut guest, &targets[0]);
    let red = presented
        .chunks_exact(4)
        .filter(|texel| texel[0] == 255 && texel[1] == 0 && texel[2] == 0)
        .count();
    assert!(
        presented.chunks_exact(4).all(|texel| {
            (texel[0] == 0 && texel[1] == 0 && texel[2] == 255)
                || (texel[0] == 255 && texel[1] == 0 && texel[2] == 0)
        }) && red > 0 && red < presented.len() / 4,
        "loaded red stands only where the draw leaves it ({red}): {presented:?}"
    );
    let summary = guest.summary();
    assert_eq!(summary_count(&summary, "expand_materialised"), 2, "{summary}");
}

#[test]
fn final_image_presents_in_place_and_refuses_stale() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let clear = [0.0, 0.0, 0.0, 1.0];
    // Left red, right green: an asymmetric picture, so a
    // wrong view, orientation, uv or scaling shows.
    let chain = vec![at_addr(
        scene(vec![eligible(textured_draw(2, 0.25, 0.75))]),
        0x1000,
    )];
    // The same scene read back whole is the CPU picture
    // the in-place present must match shape for shape.
    let cpu = guest.execute_scene(&chain[0], clear).expect("cpu picture");
    assert_eq!(cpu.len(), 8 * 4 * 4, "stored picture extent");
    let targets = guest.execute_chain(&chain, clear, 0).expect("chain");
    let image = targets[0].final_image.expect("final image stands");
    assert!(targets[0].rgba.is_empty(), "no final readback");
    for (display, orientation, scaling, filter) in [
        (
            (16, 8),
            Orientation::Identity,
            Scaling::Fit,
            PresentFilter::SharpBilinear,
        ),
        (
            (13, 7),
            Orientation::Identity,
            Scaling::Stretch,
            PresentFilter::Nearest,
        ),
        (
            (8, 16),
            Orientation::Rotate90,
            Scaling::Fit,
            PresentFilter::Bilinear,
        ),
        (
            (24, 16),
            Orientation::Identity,
            Scaling::Integer,
            PresentFilter::Fxaa,
        ),
    ] {
        let in_place = guest
            .present_final_offscreen(clear, image, display, orientation, scaling, filter)
            .expect("final presents in place");
        let uploaded = guest
            .present_picture_offscreen(
                clear,
                (8, 4),
                &cpu,
                Some(7),
                display,
                orientation,
                scaling,
                filter,
            )
            .expect("cpu presents");
        assert_eq!(
            in_place, uploaded,
            "{display:?} {orientation:?} {scaling:?}"
        );
    }
    // The final presents never uploaded, and the CPU
    // identity they sat between still stands: the same
    // identity with other bytes presents the retained
    // picture, not a re-upload.
    let retained = guest
        .present_picture_offscreen(
            clear,
            (8, 4),
            &[0u8; 8 * 4 * 4],
            Some(7),
            (8, 4),
            Orientation::Identity,
            Scaling::Fit,
            PresentFilter::Nearest,
        )
        .expect("retained cpu presents");
    let direct = guest
        .present_picture_offscreen(
            clear,
            (8, 4),
            &cpu,
            Some(8),
            (8, 4),
            Orientation::Identity,
            Scaling::Fit,
            PresentFilter::Nearest,
        )
        .expect("cpu presents");
    assert_eq!(retained, direct, "cpu identity survived final presents");
    assert!(
        guest.summary().contains("present_final=4"),
        "final presents counted: {}",
        guest.summary()
    );

    // A later chain writing the same surface moves its
    // generation: the stale identity refuses by name
    // and counts nothing, the fresh one presents.
    let chain = vec![at_addr(
        scene(vec![eligible(draw([0.0, 0.0, 1.0, 1.0]))]),
        0x1000,
    )];
    let targets = guest.execute_chain(&chain, clear, 0).expect("rewrite");
    let fresh = targets[0].final_image.expect("fresh final image");
    assert_ne!(fresh.generation, image.generation, "generation moved");
    assert!(matches!(
        guest.present_final_offscreen(
            clear,
            image,
            (8, 4),
            Orientation::Identity,
            Scaling::Fit,
            PresentFilter::Nearest,
        ),
        Err(GuestError::Recorder(RecorderError::PresentRefused(
            PresentRefusal::FinalImageGone
        )))
    ));
    assert!(
        guest.summary().contains("present_final=4"),
        "stale present counted nothing: {}",
        guest.summary()
    );
    let presented = final_pixels(&mut guest, &targets[0]);
    assert!(
        presented
            .chunks_exact(4)
            .all(|texel| texel == [0, 0, 255, 255]),
        "fresh final image presents"
    );

    // A raw final grid presents in place: its final
    // image names the stored grid, no bytes stand
    // behind it, and presenting resolves the grid on
    // the GPU. A diagonal edge leaves texels whose
    // samples disagree, so the resolved picture
    // compares the sample average whole against the
    // proven chain's resolved bytes. Lavapipe carries
    // no 2x framebuffer count, so the 2-sample raw
    // grid cannot dual-run here, as elsewhere.
    let mut edge = eligible(draw([1.0, 0.0, 0.0, 1.0]));
    edge.gxp.as_mut().expect("gxp").vertices = vertices_at(
        [
            [-1.0, -1.0, 0.0, 1.0],
            [0.13, -1.0, 0.0, 1.0],
            [-1.0, 1.0, 0.0, 1.0],
        ],
        [1.0, 0.0, 0.0, 1.0],
    )
    .into();
    let mut raw = at_addr(scene(vec![edge]), 0x4000);
    raw.target.as_mut().expect("target").multisample = 2;
    raw.target.as_mut().expect("target").msaa_downscale = false;
    raw.target.as_mut().expect("target").stride_px = 16;
    let chain = vec![raw];
    let mut renderer = GxmSceneRenderer::new(&device);
    let proven = drawn(proven_chain(&mut renderer, &device, &chain, clear, 64));
    let ours = guest.execute_chain(&chain, clear, 64).expect("raw chain");
    assert_same_targets(&ours, &proven, "raw final");
    assert!(ours[0].final_image.is_some(), "raw final image stands");
    assert!(ours[0].rgba.is_empty(), "raw grid bytes dropped");
    assert_eq!(
        final_pixels(&mut guest, &ours[0]).as_slice(),
        &*proven[0].rgba,
        "raw resolved picture exact"
    );
    // A gamma raw final at mid tones: the resolve
    // averages the grid's decoded samples and encodes
    // whole, so the presented bytes are the proven
    // resolved picture, never the encoded lanes
    // averaged and encoded a second time.
    let mut gamma_raw = at_addr(
        scene(vec![eligible(draw([0.25, 0.5, 0.75, 1.0]))]),
        0x8000,
    );
    {
        let target = gamma_raw.target.as_mut().expect("target");
        target.multisample = 2;
        target.msaa_downscale = false;
        target.stride_px = 16;
        target.gamma = true;
    }
    let chain = vec![gamma_raw];
    let proven = drawn(proven_chain(&mut renderer, &device, &chain, clear, 64));
    let ours = guest.execute_chain(&chain, clear, 64).expect("gamma raw chain");
    assert_eq!(
        final_pixels(&mut guest, &ours[0]).as_slice(),
        &*proven[0].rgba,
        "gamma raw resolved picture exact"
    );
    eprintln!("{}", guest.summary());
}

#[test]
fn transient_images_recycle_through_the_pool_by_shape() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 1.0, 1.0];

    // A multisample pass stands a transient attachment
    // beside its retained picture; finishing the chain
    // recycles it, and the next chain of the same shape
    // takes it from the pool instead of creating one.
    let mut shape = at_addr(scene(vec![eligible(draw([1.0, 0.0, 0.0, 1.0]))]), 0x1000);
    shape.target.as_mut().expect("target").multisample = 2;
    shape.target.as_mut().expect("target").msaa_downscale = true;
    let chain = vec![shape];
    let proven = drawn(proven_chain(&mut renderer, &device, &chain, clear, 64));
    let ours = guest.execute_chain(&chain, clear, 64).expect("first chain");
    assert_same_targets(&ours, &proven, "pool first");
    let summary = guest.summary();
    assert!(summary.contains("pool_reused=0"), "{summary}");
    assert!(
        !summary.contains("pool_transient=0"),
        "the multisample attachment stands transient whole: {summary}"
    );
    let ours = guest
        .execute_chain(&chain, clear, 64)
        .expect("second chain");
    assert_same_targets(&ours, &proven, "pool second");
    let summary = guest.summary();
    assert!(!summary.contains("pool_reused=0"), "{summary}");
    eprintln!("{summary}");
}

#[test]
fn a_swizzled_texture_samples_the_retained_surface_routed() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 0.0, 1.0];

    // Each four-lane selector over an exact retained
    // surface, spelled in the descriptor's selector
    // bits as the capture carries it: the sample's
    // lanes route whole as the guest decode routes
    // them, pixel-exact against the proven chain, and
    // the stale captured bytes never paint.
    for (selector, routed) in [
        (1, [191, 128, 64, 255]),
        (2, [255, 191, 128, 64]),
        (3, [128, 191, 255, 64]),
    ] {
        let writer = at_addr(scene(vec![eligible(draw([0.25, 0.5, 0.75, 1.0]))]), 0x4000);
        let mut sample = eligible(textured_draw(2, 0.25, 0.75));
        {
            let tex =
                &mut std::sync::Arc::make_mut(&mut sample.gxp.as_mut().expect("gxp").textures)[0]
                    .tex;
            tex.data_addr = 0x4000;
            tex.width = 8;
            tex.height = 4;
            tex.row_bytes = 32;
            tex.base_format = 0x0c;
            tex.swizzle = selector << 12;
            tex.guest_bytes_unwritten = true;
            tex.rgba = Texels::ready([0, 255, 0, 255].repeat(32));
        }
        let chain = vec![writer, at_addr(scene(vec![sample]), 0x8000)];
        let proven = drawn(proven_chain(&mut renderer, &device, &chain, clear, 64));
        let ours = guest
            .execute_chain(&chain, clear, 64)
            .expect("swizzle chain");
        assert_same_targets(&ours, &proven, "selector routed");
        assert!(
            ours[1].rgba.chunks_exact(4).all(|texel| texel == routed),
            "selector {selector} routed exact"
        );
    }
}

#[test]
fn a_window_texture_samples_inside_the_retained_surface() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 0.0, 1.0];

    // The writer paints its left half red and its right
    // half green. The reader names a 4x2 window four
    // texels in and one row down that surface, at the
    // surface's own row pitch, so only the green half
    // stands behind it; the stale captured bytes are
    // blue and must never paint.
    let writer = at_addr(scene(vec![eligible(textured_draw(2, 0.25, 0.75))]), 0x4000);
    let mut sample = eligible(textured_draw(2, 0.125, 0.875));
    {
        let tex =
            &mut std::sync::Arc::make_mut(&mut sample.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = 0x4000 + 8 * 4 + 4 * 4;
        tex.width = 4;
        tex.height = 2;
        tex.row_bytes = 32;
        tex.base_format = 0x0c;
        tex.guest_bytes_unwritten = true;
        tex.rgba = Texels::ready([0, 0, 255, 255].repeat(8));
    }
    let chain = vec![writer, at_addr(scene(vec![sample]), 0x8000)];
    let proven = drawn(proven_chain(&mut renderer, &device, &chain, clear, 64));
    let ours = guest
        .execute_chain(&chain, clear, 64)
        .expect("window chain");
    assert_same_targets(&ours, &proven, "window into retained");
    assert!(
        ours[1]
            .rgba
            .chunks_exact(4)
            .all(|texel| texel == [0, 255, 0, 255]),
        "window reads the green half exact"
    );

    // A window crossing the surface's bottom edge
    // names bytes no surface holds, and refuses named
    // rather than sampling past it.
    let mut crossing = eligible(textured_draw(2, 0.125, 0.875));
    {
        let tex =
            &mut std::sync::Arc::make_mut(&mut crossing.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = 0x4000 + 3 * 32 + 6 * 4;
        tex.width = 4;
        tex.height = 2;
        tex.row_bytes = 32;
        tex.base_format = 0x0c;
        tex.guest_bytes_unwritten = true;
        tex.rgba = Texels::ready([0, 0, 255, 255].repeat(8));
    }
    let chain = vec![
        at_addr(scene(vec![eligible(textured_draw(2, 0.25, 0.75))]), 0x4000),
        at_addr(scene(vec![crossing]), 0x8000),
    ];
    assert!(
        guest.execute_chain(&chain, clear, 64).is_err(),
        "a window crossing the edge refuses whole"
    );

    // A descriptor at a differing row pitch walks the
    // guest byte space diagonally: its first row reads
    // the surface's first four texels and its second,
    // forty bytes on, the next row's texels two to
    // five. Every tight row stands inside the retained
    // surface, so the overlay copies each row segment
    // out of it and the stale blue never paints,
    // pixel-exact against the proven chain.
    let mut pitched = eligible(textured_draw(2, 0.125, 0.875));
    {
        let gxp = pitched.gxp.as_mut().expect("gxp");
        let mut vertices = gxp.vertices.to_vec();
        for (corner, v) in [0.25f32, 0.25, 0.75, 0.75].into_iter().enumerate() {
            let at = corner * 32 + 20;
            vertices[at..at + 4].copy_from_slice(&v.to_le_bytes());
        }
        gxp.vertices = vertices.into();
        let tex = &mut std::sync::Arc::make_mut(&mut gxp.textures)[0].tex;
        tex.data_addr = 0x4000;
        tex.width = 4;
        tex.height = 2;
        tex.row_bytes = 40;
        tex.base_format = 0x0c;
        tex.guest_bytes_unwritten = true;
        tex.rgba = Texels::ready([0, 0, 255, 255].repeat(8));
    }
    let chain = vec![
        at_addr(scene(vec![eligible(textured_draw(2, 0.25, 0.75))]), 0x4000),
        at_addr(scene(vec![pitched]), 0x8000),
    ];
    let proven = drawn(proven_chain(&mut renderer, &device, &chain, clear, 64));
    let ours = guest
        .execute_chain(&chain, clear, 64)
        .expect("differing-pitch window chain");
    assert_same_targets(&ours, &proven, "differing-pitch window");
    assert!(
        ours[1]
            .rgba
            .chunks_exact(4)
            .all(|texel| texel == [255, 0, 0, 255] || texel == [0, 255, 0, 255])
            && ours[1]
                .rgba
                .chunks_exact(4)
                .any(|texel| texel == [0, 255, 0, 255]),
        "pitched rows read red then red and green, never stale blue"
    );
}

#[test]
fn a_window_over_two_retained_surfaces_samples_the_overlay() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 0.0, 1.0];

    // The first writer paints 8x4 red and green at
    // 0x4000; the second paints 8x2 blue over its lower
    // two guest rows at 0x4040. Both surfaces stand in
    // record order, so a descriptor over them samples
    // the overlay: the first surface where the second
    // never wrote, the second where it did. The stale
    // captured bytes are yellow and must never paint.
    let writers = || {
        let mut lower = at_addr(scene(vec![eligible(draw([0.0, 0.0, 1.0, 1.0]))]), 0x4040);
        lower.target.as_mut().expect("target").height = 2;
        vec![
            at_addr(scene(vec![eligible(textured_draw(2, 0.25, 0.75))]), 0x4000),
            lower,
        ]
    };
    let reader = |addr: u32, width: u32, height: u32| {
        let mut sample = eligible(textured_draw(2, 0.125, 0.875));
        let gxp = sample.gxp.as_mut().expect("gxp");
        // Vary v over the quad so the top and bottom
        // descriptor rows both stand in the picture.
        let mut vertices = gxp.vertices.to_vec();
        for (corner, v) in [0.125f32, 0.125, 0.875, 0.875].into_iter().enumerate() {
            let at = corner * 32 + 20;
            vertices[at..at + 4].copy_from_slice(&v.to_le_bytes());
        }
        gxp.vertices = vertices.into();
        let tex = &mut std::sync::Arc::make_mut(&mut gxp.textures)[0].tex;
        tex.data_addr = addr;
        tex.width = width;
        tex.height = height;
        tex.row_bytes = 32;
        tex.base_format = 0x0c;
        tex.guest_bytes_unwritten = true;
        tex.rgba = Texels::ready([255, 255, 0, 255].repeat((width * height) as usize));
        at_addr(scene(vec![sample]), 0x8000)
    };

    // A 4x4 window over the green half: green above,
    // the later blue below, pixel-exact against the
    // proven chain.
    let mut chain = writers();
    chain.push(reader(0x4010, 4, 4));
    let proven = drawn(proven_chain(&mut renderer, &device, &chain, clear, 64));
    let ours = guest
        .execute_chain(&chain, clear, 64)
        .expect("overlay chain");
    assert_same_targets(&ours, &proven, "window over two surfaces");
    let rows: Vec<[u8; 4]> = ours[2]
        .rgba
        .chunks_exact(32)
        .map(|row| row[..4].try_into().expect("texel"))
        .collect();
    assert!(
        rows.iter()
            .all(|texel| *texel == [0, 255, 0, 255] || *texel == [0, 0, 255, 255])
            && rows.contains(&[0, 255, 0, 255])
            && rows.contains(&[0, 0, 255, 255]),
        "overlay rows stand green and blue, never stale yellow: {rows:?}"
    );

    // The exact first surface with the second standing
    // over its lower rows samples the overlay too,
    // never the first surface whole and stale below.
    let mut chain = writers();
    chain.push(reader(0x4000, 8, 4));
    let proven = drawn(proven_chain(&mut renderer, &device, &chain, clear, 64));
    let ours = guest
        .execute_chain(&chain, clear, 64)
        .expect("exact overlay chain");
    assert_same_targets(&ours, &proven, "exact surface under an overlay");

    // A window running two rows past both surfaces
    // names bytes no overlay covers, and refuses whole
    // rather than sampling stale captured bytes there.
    let mut chain = writers();
    chain.push(reader(0x4010, 4, 6));
    assert!(
        guest.execute_chain(&chain, clear, 64).is_err(),
        "a window past the overlay refuses whole"
    );
}

#[test]
fn a_descriptor_one_row_past_the_retained_surface_samples_zero() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 0.0, 1.0];

    // The writer paints 8x4 red and green at 0x4000.
    // The reader names an 8x5 descriptor at the same
    // base: four rows stand in the retained surface and
    // the fifth stands one guest row past its end,
    // where the proven overlay's zero grace answers
    // transparent zero, never the stale blue captured
    // bytes. A constant v names the descriptor row
    // each reader samples whole: a covered row, then
    // the grace row.
    let reader = |height: u32, v: f32| {
        let mut sample = eligible(textured_draw(2, 0.0625, 0.9375));
        let gxp = sample.gxp.as_mut().expect("gxp");
        let mut vertices = gxp.vertices.to_vec();
        for (corner, v) in [v, v, v, v].into_iter().enumerate() {
            let at = corner * 32 + 20;
            vertices[at..at + 4].copy_from_slice(&v.to_le_bytes());
        }
        gxp.vertices = vertices.into();
        let tex = &mut std::sync::Arc::make_mut(&mut gxp.textures)[0].tex;
        tex.data_addr = 0x4000;
        tex.width = 8;
        tex.height = height;
        tex.row_bytes = 32;
        tex.base_format = 0x0c;
        tex.swizzle = 0;
        tex.guest_bytes_unwritten = true;
        tex.rgba = Texels::ready([0, 0, 255, 255].repeat((8 * height) as usize));
        at_addr(scene(vec![sample]), 0x8000)
    };
    let writer = || at_addr(scene(vec![eligible(textured_draw(2, 0.25, 0.75))]), 0x4000);

    for (v, grace_row) in [(0.5f32, false), (0.9, true)] {
        let chain = vec![writer(), reader(5, v)];
        let proven = drawn(proven_chain(&mut renderer, &device, &chain, clear, 64));
        let ours = guest
            .execute_chain(&chain, clear, 64)
            .expect("one row past the surface draws under the zero grace");
        assert_same_targets(&ours, &proven, "one row past the retained surface");
        for (x, texel) in ours[1].rgba.chunks_exact(4).enumerate() {
            let want: [u8; 4] = if grace_row {
                [0, 0, 0, 0]
            } else if x % 8 < 4 {
                [255, 0, 0, 255]
            } else {
                [0, 255, 0, 255]
            };
            assert_eq!(texel, want, "v {v} texel {x} stands exact");
        }
    }

    // Two rows past the surface stand past the grace:
    // the second names bytes no overlay covers, and
    // the chain refuses whole named inexact.
    let chain = vec![writer(), reader(6, 0.5)];
    let refused = guest
        .execute_chain(&chain, clear, 64)
        .expect_err("two rows past the surface refuse whole");
    assert!(
        format!("{refused:?}").contains("texture meets a retained surface inexactly"),
        "the refusal names the inexact meeting: {refused:?}"
    );
}

#[test]
fn another_base_format_over_the_retained_surface_converts() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 0.0, 1.0];

    // One exact descriptor over the retained surface in
    // each four-byte base format the byte seam spells,
    // at the selectors that route it differently: the
    // retained bytes decode as the descriptor declares,
    // pixel-exact against the proven chain, and the
    // stale captured bytes never paint. The writer's
    // lanes stand distinct so a routing or a packed
    // lane landing wrong names itself in the texel.
    let reader = |base: u32, selector: u32| {
        let mut sample = eligible(textured_draw(2, 0.0625, 0.0625));
        let tex =
            &mut std::sync::Arc::make_mut(&mut sample.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = 0x4000;
        tex.width = 8;
        tex.height = 4;
        tex.row_bytes = 32;
        tex.base_format = base;
        tex.swizzle = selector << 12;
        tex.guest_bytes_unwritten = true;
        tex.rgba = Texels::ready([255, 255, 0, 255].repeat(32));
        at_addr(scene(vec![sample]), 0x8000)
    };
    // Writer bytes [64, 128, 191, 128] a texel.
    let writer = || at_addr(scene(vec![eligible(draw([0.25, 0.5, 0.75, 0.5]))]), 0x4000);
    for (base, selector, want) in [
        // The four-byte siblings route their lanes as
        // the plain spelling does.
        (0x14, 1, [191, 128, 64, 128]),
        (0x16, 2, [128, 191, 128, 64]),
        // U2U10U10U10: packed lanes under a 2-bit alpha.
        (0x0e, 0, [16, 247, 3, 170]),
        (0x0e, 1, [3, 247, 16, 170]),
        // X8U24: the stencil byte over the depth lane.
        (0x15, 0, [128, 191, 0, 255]),
        (0x15, 1, [191, 128, 0, 255]),
        // U32: one lane under its selector routing.
        (0x17, 0, [128, 0, 0, 255]),
        (0x17, 7, [255, 255, 255, 128]),
    ] {
        let chain = vec![writer(), reader(base, selector)];
        let proven = drawn(proven_chain(&mut renderer, &device, &chain, clear, 64));
        let ours = guest
            .execute_chain(&chain, clear, 64)
            .unwrap_or_else(|why| panic!("base {base:#x} selector {selector}: {why:?}"));
        assert_same_targets(&ours, &proven, "converted exact");
        assert!(
            ours[1].rgba.chunks_exact(4).all(|texel| texel == want),
            "base {base:#x} selector {selector} decodes exact"
        );
    }
    // U16U16 over writer bytes [0, 128, 255, 64]: the
    // two 16-bit lanes quantise to 128 and 65, routed
    // by the two-lane selector.
    let writer = || at_addr(scene(vec![eligible(draw([0.0, 0.5, 1.0, 0.25]))]), 0x4000);
    for (selector, want) in [
        (0, [128, 65, 0, 255]),
        (2, [128, 128, 128, 65]),
        (5, [65, 128, 0, 0]),
    ] {
        let chain = vec![writer(), reader(0x0f, selector)];
        let proven = drawn(proven_chain(&mut renderer, &device, &chain, clear, 64));
        let ours = guest
            .execute_chain(&chain, clear, 64)
            .unwrap_or_else(|why| panic!("base 0x0f selector {selector}: {why:?}"));
        assert_same_targets(&ours, &proven, "converted U16U16");
        assert!(
            ours[1].rgba.chunks_exact(4).all(|texel| texel == want),
            "base 0x0f selector {selector} decodes exact"
        );
    }

    // A window inside the surface converts the same
    // way: the green half's bytes [0, 255, 0, 255] as
    // U16U16 lanes quantise to 254 and 254.
    let mut window = eligible(textured_draw(2, 0.125, 0.875));
    {
        let tex =
            &mut std::sync::Arc::make_mut(&mut window.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = 0x4000 + 8 * 4 + 4 * 4;
        tex.width = 4;
        tex.height = 2;
        tex.row_bytes = 32;
        tex.base_format = 0x0f;
        tex.guest_bytes_unwritten = true;
        tex.rgba = Texels::ready([255, 255, 0, 255].repeat(8));
    }
    let chain = vec![
        at_addr(scene(vec![eligible(textured_draw(2, 0.25, 0.75))]), 0x4000),
        at_addr(scene(vec![window]), 0x8000),
    ];
    let proven = drawn(proven_chain(&mut renderer, &device, &chain, clear, 64));
    let ours = guest
        .execute_chain(&chain, clear, 64)
        .expect("converted window");
    assert_same_targets(&ours, &proven, "converted window");
    assert!(
        ours[1]
            .rgba
            .chunks_exact(4)
            .all(|texel| texel == [254, 254, 0, 255]),
        "window converts the green half exact"
    );

    // The overlay of two surfaces converts whole: the
    // exact first surface under the second's lower rows
    // decodes as U32, the later surface winning where
    // it wrote, never the stale yellow.
    let mut lower = at_addr(scene(vec![eligible(draw([0.0, 0.0, 1.0, 1.0]))]), 0x4040);
    lower.target.as_mut().expect("target").height = 2;
    let chain = vec![
        at_addr(scene(vec![eligible(textured_draw(2, 0.25, 0.75))]), 0x4000),
        lower,
        reader(0x17, 0),
    ];
    let proven = drawn(proven_chain(&mut renderer, &device, &chain, clear, 64));
    let ours = guest
        .execute_chain(&chain, clear, 64)
        .expect("converted overlay");
    assert_same_targets(&ours, &proven, "converted overlay");
    assert!(
        ours[2]
            .rgba
            .chunks_exact(4)
            .all(|texel| texel != [255, 255, 0, 255]),
        "overlay converts, never stale yellow"
    );

    // The zero grace converts too: one row past the
    // surface stands zero bytes, which U16U16 decodes
    // opaque black, under the covered rows' conversion.
    let grace_reader = |v: f32| {
        let mut sample = eligible(textured_draw(2, 0.0625, 0.9375));
        let gxp = sample.gxp.as_mut().expect("gxp");
        let mut vertices = gxp.vertices.to_vec();
        for corner in 0..4 {
            let at = corner * 32 + 20;
            vertices[at..at + 4].copy_from_slice(&v.to_le_bytes());
        }
        gxp.vertices = vertices.into();
        let tex = &mut std::sync::Arc::make_mut(&mut gxp.textures)[0].tex;
        tex.data_addr = 0x4000;
        tex.width = 8;
        tex.height = 5;
        tex.row_bytes = 32;
        tex.base_format = 0x0f;
        tex.guest_bytes_unwritten = true;
        tex.rgba = Texels::ready([255, 255, 0, 255].repeat(40));
        at_addr(scene(vec![sample]), 0x8000)
    };
    for (v, grace_row) in [(0.5f32, false), (0.9, true)] {
        let chain = vec![
            at_addr(scene(vec![eligible(textured_draw(2, 0.25, 0.75))]), 0x4000),
            grace_reader(v),
        ];
        let proven = drawn(proven_chain(&mut renderer, &device, &chain, clear, 64));
        let ours = guest
            .execute_chain(&chain, clear, 64)
            .expect("converted grace chain");
        assert_same_targets(&ours, &proven, "converted grace");
        if grace_row {
            assert!(
                ours[1]
                    .rgba
                    .chunks_exact(4)
                    .all(|texel| texel == [0, 0, 0, 255]),
                "grace row decodes zero bytes exact"
            );
        }
    }

    // The one-byte plane spelling at the surface's
    // base decodes its reconstructed bytes whole, as
    // the depth-window slice spells it; a three-byte
    // or eight-byte descriptor over the four-byte
    // surface reconstructs and decodes whole too,
    // as the proven chain draws it; an eight-byte
    // descriptor over it still refuses whole named
    // inexact.
    {
        let mut sample = eligible(textured_draw(2, 0.0625, 0.0625));
        {
            let tex =
                &mut std::sync::Arc::make_mut(&mut sample.gxp.as_mut().expect("gxp").textures)[0]
                    .tex;
            tex.data_addr = 0x4000;
            tex.width = 32;
            tex.height = 4;
            tex.row_bytes = 32;
            tex.base_format = 0x00;
            tex.guest_bytes_unwritten = true;
            tex.rgba = Texels::ready(vec![255u8; 32 * 4 * 4]);
        }
        let chain = vec![
            at_addr(scene(vec![eligible(draw([1.0, 0.0, 0.0, 1.0]))]), 0x4000),
            at_addr(scene(vec![sample]), 0x8000),
        ];
        let proven = drawn(proven_chain(&mut renderer, &device, &chain, clear, 64));
        let ours = guest
            .execute_chain(&chain, clear, 64)
            .expect("one-byte spelling at the base draws");
        assert_same_targets(&ours, &proven, "one-byte spelling at the base");
    }
    for (base, width) in [(0x98u32, 8u32), (0x99, 8)] {
        let mut sample = eligible(textured_draw(2, 0.0625, 0.0625));
        {
            let tex =
                &mut std::sync::Arc::make_mut(&mut sample.gxp.as_mut().expect("gxp").textures)[0]
                    .tex;
            tex.data_addr = 0x4000;
            tex.width = width;
            tex.height = 4;
            tex.row_bytes = 32;
            tex.base_format = base;
            tex.guest_bytes_unwritten = true;
            tex.rgba = Texels::ready(vec![255u8; (width * 4 * 4) as usize]);
        }
        let chain = vec![
            at_addr(scene(vec![eligible(draw([1.0, 0.0, 0.0, 1.0]))]), 0x4000),
            at_addr(scene(vec![sample]), 0x8000),
        ];
        let proven = drawn(proven_chain(&mut renderer, &device, &chain, clear, 64));
        let ours = guest
            .execute_chain(&chain, clear, 64)
            .expect("another texel width draws whole");
        assert_same_targets(&ours, &proven, "another texel width");
    }
    {
        let mut sample = eligible(textured_draw(2, 0.0625, 0.0625));
        {
            let tex =
                &mut std::sync::Arc::make_mut(&mut sample.gxp.as_mut().expect("gxp").textures)[0]
                    .tex;
            tex.data_addr = 0x4000;
            tex.width = 4;
            tex.height = 4;
            tex.row_bytes = 32;
            tex.base_format = 0x1c;
            tex.guest_bytes_unwritten = true;
            tex.rgba = Texels::ready(vec![255u8; 64]);
        }
        let chain = vec![
            at_addr(scene(vec![eligible(draw([1.0, 0.0, 0.0, 1.0]))]), 0x4000),
            at_addr(scene(vec![sample]), 0x8000),
        ];
        let proven = drawn(proven_chain(&mut renderer, &device, &chain, clear, 64));
        let ours = guest
            .execute_chain(&chain, clear, 64)
            .expect("a wider descriptor texel reconstructs whole");
        assert_same_targets(&ours, &proven, "a wider descriptor texel");
    }
}

/// Speed shape, run explicitly. Synthetic lavapipe
/// workload: one six-pass chain - solid, blended
/// compose, retained sample, multisample downscale,
/// depth store and a final sample - through both
/// renderers whole, so the per-chain host cost reads
/// over more than one spelled shape. Host software
/// Vulkan in a debug profile: it bounds recording
/// cost and says nothing about phone frame time.
#[test]
#[ignore = "bench: run with --ignored"]
fn bench_guest_workload_against_proven() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let clear = [0.0, 0.0, 0.0, 1.0];
    let sample_at = |addr: u32| {
        let mut sample = eligible(textured_draw(2, 0.25, 0.75));
        let tex =
            &mut std::sync::Arc::make_mut(&mut sample.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = addr;
        tex.width = 8;
        tex.height = 4;
        tex.row_bytes = 32;
        tex.base_format = 0x0c;
        tex.guest_bytes_unwritten = true;
        tex.rgba = Texels::ready(vec![0u8; 8 * 4 * 4]);
        sample
    };
    let mut msaa = at_addr(scene(vec![eligible(draw([0.0, 1.0, 0.0, 1.0]))]), 0xc000);
    msaa.target.as_mut().expect("target").multisample = 2;
    msaa.target.as_mut().expect("target").msaa_downscale = true;
    let mut depth = at_addr(scene(vec![draw([0.0, 0.0, 1.0, 1.0])]), 0x10000);
    depth.depth_addr = 0x14000;
    depth.zls_control = 0x4;
    let chain = vec![
        at_addr(scene(vec![eligible(draw([1.0, 0.0, 0.0, 1.0]))]), 0x4000),
        at_addr(scene(vec![blended([0.0, 0.0, 1.0, 0.5])]), 0x4000),
        at_addr(scene(vec![sample_at(0x4000)]), 0x8000),
        msaa,
        depth,
        at_addr(scene(vec![sample_at(0xc000)]), 0x18000),
    ];
    let rounds = 100;
    guest.execute_chain(&chain, clear, 16).expect("warmup");
    let start = std::time::Instant::now();
    for _ in 0..rounds {
        guest.execute_chain(&chain, clear, 16).expect("bench guest");
    }
    let guest_elapsed = start.elapsed();
    let start = std::time::Instant::now();
    let mut record_total = std::time::Duration::ZERO;
    for _ in 0..rounds {
        let pending = guest.submit_chain(&chain, clear, 16).expect("bench submit");
        record_total += pending.record_elapsed();
        guest.finish_chain(pending, true).expect("bench finish");
    }
    let deferred_elapsed = start.elapsed();
    let mut renderer = GxmSceneRenderer::new(&device);
    drawn(proven_chain(&mut renderer, &device, &chain, clear, 16));
    let start = std::time::Instant::now();
    for _ in 0..rounds {
        drawn(proven_chain(&mut renderer, &device, &chain, clear, 16));
    }
    let proven_elapsed = start.elapsed();
    eprintln!(
        "guest workload x{rounds} (lavapipe only): refounded {:?} ({:?}/chain), \
         deferred {:?} ({:?}/chain, record {:?}/chain), \
         proven {:?} ({:?}/chain); {}",
        guest_elapsed,
        guest_elapsed / rounds,
        deferred_elapsed,
        deferred_elapsed / rounds,
        record_total / rounds,
        proven_elapsed,
        proven_elapsed / rounds,
        guest.summary()
    );
}

/// The summary a phone log carries names refused
/// chains by family with counts, not one total alone:
/// the default backend's refusals are the swap gate's
/// evidence, and a total cannot say which family keeps
/// the software picture standing.
#[test]
fn the_summary_names_refused_chains_by_reason_with_counts() {
    let _knob = knob_read_lock();
    let Some(_device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    for _ in 0..2 {
        let refused = guest.execute_chain(&[], [0.0, 0.0, 0.0, 1.0], 16);
        assert!(
            matches!(refused, Err(GuestError::Refused { .. })),
            "empty chain refuses whole"
        );
    }
    let summary = guest.summary();
    assert!(
        summary.contains("chains_refused=2"),
        "summary names the refused total: {summary}"
    );
    assert!(
        summary.contains("refused_by=[chain shape:2]"),
        "summary names refused chains by reason: {summary}"
    );
}

/// A steady chain allocates no host buffer twice: the
/// many-draw pass body stands in one arena whole, and
/// the second run of the same chain reuses that arena,
/// pixel for pixel, instead of recreating a uniform
/// and geometry buffer a draw.
#[test]
fn a_steady_chain_reuses_every_host_buffer_it_created() {
    let _knob = knob_read_lock();
    let Some(_device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let draws = (0..64)
        .map(|_| eligible(draw([1.0, 0.0, 0.0, 1.0])))
        .collect::<Vec<_>>();
    let chain = vec![at_addr(scene(draws), 0x4000)];
    let count = |summary: &str, name: &str| -> u64 {
        summary
            .split_whitespace()
            .find_map(|word| word.strip_prefix(name))
            .expect("summary count")
            .parse()
            .expect("summary count number")
    };
    let first = guest
        .execute_chain(&chain, [0.0, 0.0, 0.0, 1.0], 16)
        .expect("first chain");
    let after_first = guest.summary();
    let second = guest
        .execute_chain(&chain, [0.0, 0.0, 0.0, 1.0], 16)
        .expect("second chain");
    let after_second = guest.summary();
    assert_eq!(first[0].rgba, second[0].rgba, "steady chain pixels");
    let created_first = count(&after_first, "host_created=");
    assert_eq!(
        created_first, 1,
        "many-draw chain creates its one body arena: {after_first}"
    );
    // The second chain promotes its bodies resident
    // packed into a chunk or two whole, however many
    // distinct bodies it names; the third binds them
    // resident and creates and takes no host buffer
    // and no arena at all.
    assert!(
        count(&after_second, "body_resident=") > 64,
        "distinct bodies stand resident: {after_second}"
    );
    assert!(
        count(&after_second, "host_created=") - created_first <= 2,
        "promotion packs into chunks, not a buffer a body: {after_second}"
    );
    let third = guest
        .execute_chain(&chain, [0.0, 0.0, 0.0, 1.0], 16)
        .expect("third chain");
    let after_third = guest.summary();
    assert_eq!(first[0].rgba, third[0].rgba, "resident chain pixels");
    assert_eq!(
        count(&after_third, "host_created="),
        count(&after_second, "host_created="),
        "resident chain creates no host buffer: {after_third}"
    );
    assert_eq!(
        count(&after_third, "body_arenas="),
        count(&after_second, "body_arenas="),
        "resident chain takes no body arena: {after_third}"
    );
}

/// One retained serving a pass: eight draws sampling
/// the same retained surface copy and decode it once
/// in the prerender half and bind that one image,
/// pixel-exact against the proven chain, where every
/// draw rebuilt the whole serving before.
#[test]
fn a_retained_serving_copies_once_for_every_draw_in_a_pass() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let count = |summary: &str, name: &str| -> u64 {
        summary
            .split_whitespace()
            .find_map(|word| word.strip_prefix(name))
            .expect("summary count")
            .parse()
            .expect("summary count number")
    };
    let mut sample = eligible(textured_draw(2, 0.25, 0.75));
    let tex =
        &mut std::sync::Arc::make_mut(&mut sample.gxp.as_mut().expect("gxp").textures)[0].tex;
    tex.data_addr = 0x4000;
    tex.width = 8;
    tex.height = 4;
    tex.row_bytes = 32;
    tex.base_format = 0x0c;
    tex.guest_bytes_unwritten = true;
    tex.rgba = Texels::ready(vec![0u8; 8 * 4 * 4]);
    let chain = vec![
        at_addr(scene(vec![eligible(draw([1.0, 0.0, 0.0, 1.0]))]), 0x4000),
        at_addr(scene((0..8).map(|_| sample.clone()).collect()), 0x8000),
    ];
    let targets = guest
        .execute_chain(&chain, [0.0, 0.0, 0.0, 1.0], 16)
        .expect("retained serving chain");
    let summary = guest.summary();
    assert_eq!(count(&summary, "tex_servings="), 1, "{summary}");
    assert_eq!(count(&summary, "tex_serving_dedup="), 7, "{summary}");
    let mut renderer = GxmSceneRenderer::new(&device);
    let proven = drawn(proven_chain(
        &mut renderer,
        &device,
        &chain,
        [0.0, 0.0, 0.0, 1.0],
        16,
    ));
    assert_eq!(targets[1].rgba, &*proven[1].rgba, "serving pixels");

}

/// An exact retained surface binds direct at its own
/// stride, however wide the stride pads past the
/// width, and in every spelling a view decodes whole
/// - routed bytes, signed bytes and the two-lane
/// signed and float halves under their selectors -
/// with no copy, conversion or patch pass rebuilding
/// the serving a frame, pixel-exact against the
/// proven chain. The writer rewrites the surface
/// before every reader, so no pooled serving can
/// answer in the direct bind's place.
#[test]
fn an_exact_retained_surface_binds_direct_at_its_stride() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let mut renderer = GxmSceneRenderer::new(&device);
    let count = |summary: &str, name: &str| -> u64 {
        summary
            .split_whitespace()
            .find_map(|word| word.strip_prefix(name))
            .expect("summary count")
            .parse()
            .expect("summary count number")
    };
    // (surface format, surface gamma, descriptor base,
    // selector, seam, descriptor gamma, row bytes)
    for (format, gamma, base, selector, seam, tex_gamma, row_bytes) in [
        (0u32, false, 0x0cu32, 0u32, vitars_platform::gpu::TexelSeam::Rgba8, false, 64u32),
        (0, false, 0x0c, 1, vitars_platform::gpu::TexelSeam::Rgba8, false, 64),
        (0, false, 0x0d, 0, vitars_platform::gpu::TexelSeam::Rgba16Float, false, 64),
        (0, false, 0x0d, 2, vitars_platform::gpu::TexelSeam::Rgba16Float, false, 64),
        (0, false, 0x10, 0, vitars_platform::gpu::TexelSeam::Rgba16Float, false, 64),
        (0, false, 0x10, 3, vitars_platform::gpu::TexelSeam::Rgba16Float, false, 64),
        (0, false, 0x11, 0, vitars_platform::gpu::TexelSeam::Rgba16Float, false, 64),
        (0, false, 0x11, 5, vitars_platform::gpu::TexelSeam::Rgba16Float, false, 64),
        // Own spellings: plain under its swizzle, byte
        // across gamma, the identity-encode byte forms,
        // the packed floats (alpha one where no lane
        // stands) and both raw64 word forms.
        (0x0010_0000, false, 0x0c, 1, vitars_platform::gpu::TexelSeam::Rgba8, false, 64),
        (0, false, 0x0c, 4, vitars_platform::gpu::TexelSeam::Rgba8, false, 64),
        (0, true, 0x0c, 0, vitars_platform::gpu::TexelSeam::Rgba8, false, 64),
        (0, false, 0x0c, 0, vitars_platform::gpu::TexelSeam::Rgba8, true, 64),
        (0xD080_0000, false, 0x0c, 0, vitars_platform::gpu::TexelSeam::Rgba8, false, 64),
        (0xE080_0000, false, 0x0c, 0, vitars_platform::gpu::TexelSeam::Rgba8, true, 64),
        (0x2100_0000, false, 0x1a, 0, vitars_platform::gpu::TexelSeam::Rgba16Float, false, 64),
        (0x2110_0000, false, 0x1a, 1, vitars_platform::gpu::TexelSeam::Rgba16Float, false, 64),
        (0x3100_0000, false, 0x19, 0, vitars_platform::gpu::TexelSeam::Rgba16Float, false, 64),
        (0x4100_0000, false, 0x9a, 0, vitars_platform::gpu::TexelSeam::Rgba16Float, false, 64),
        (0x0100_0000, false, 0x1b, 0, vitars_platform::gpu::TexelSeam::Rgba16Float, false, 128),
        (0x0110_0000, false, 0x1b, 1, vitars_platform::gpu::TexelSeam::Rgba16Float, false, 128),
        (0x1100_0000, false, 0x1e, 0, vitars_platform::gpu::TexelSeam::Rg32Float, false, 128),
        // Reinterpretations a view format decodes whole
        // over the plain word or the raw64 words: the
        // ten-bit lanes both ways, unorm halves, the
        // float lane under its routing, unorm and signed
        // half quads, and a raw64 half quad under a
        // routing its own spelling does not name.
        (0, false, 0x0e, 0, vitars_platform::gpu::TexelSeam::Rgba8, false, 64),
        (0, false, 0x0e, 1, vitars_platform::gpu::TexelSeam::Rgba8, false, 64),
        (0, false, 0x0f, 0, vitars_platform::gpu::TexelSeam::Rgba8, false, 64),
        (0, false, 0x0f, 3, vitars_platform::gpu::TexelSeam::Rgba8, false, 64),
        (0, false, 0x12, 0, vitars_platform::gpu::TexelSeam::Rgba16Float, false, 64),
        (0, false, 0x12, 6, vitars_platform::gpu::TexelSeam::Rgba16Float, false, 64),
        (0, true, 0x0e, 0, vitars_platform::gpu::TexelSeam::Rgba8, false, 64),
        (0x0100_0000, false, 0x1c, 0, vitars_platform::gpu::TexelSeam::Rgba8, false, 128),
        (0x0100_0000, false, 0x1d, 2, vitars_platform::gpu::TexelSeam::Rgba16Float, false, 128),
        (0x0100_0000, false, 0x1b, 2, vitars_platform::gpu::TexelSeam::Rgba16Float, false, 128),
    ] {
        let mut writer = at_addr(
            scene(vec![eligible(draw([0.25, 0.5, 0.75, 0.125]))]),
            0x4000,
        );
        let target = writer.target.as_mut().expect("target");
        target.stride_px = 16;
        target.format = format;
        target.gamma = gamma;
        let mut sample = eligible(textured_draw(2, 0.0, 1.0));
        let tex =
            &mut std::sync::Arc::make_mut(&mut sample.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = 0x4000;
        tex.width = 8;
        tex.height = 4;
        tex.row_bytes = row_bytes;
        tex.base_format = base;
        tex.swizzle = selector << 12;
        tex.texel = seam;
        tex.gamma = tex_gamma;
        tex.guest_bytes_unwritten = true;
        tex.rgba = Texels::ready(vec![0u8; 8 * 4 * seam.bytes_per_texel()]);
        let chain = vec![writer, at_addr(scene(vec![sample]), 0x8000)];
        let targets = guest
            .execute_chain(&chain, [0.0, 0.0, 0.0, 1.0], 16)
            .expect("direct exact chain");
        let proven = drawn(proven_chain(
            &mut renderer,
            &device,
            &chain,
            [0.0, 0.0, 0.0, 1.0],
            16,
        ));
        assert_eq!(
            targets[1].rgba, &*proven[1].rgba,
            "direct {base:#x}/{selector} pixels"
        );
    }
    let summary = guest.summary();
    assert_eq!(count(&summary, "aux_convert="), 0, "{summary}");
    assert_eq!(count(&summary, "aux_patch="), 0, "{summary}");
}

/// A two-lane float descriptor over a retained plain
/// surface converts into the destination spelling the
/// device filtering names: the exact 32-bit lanes
/// where they filter linearly, the half lanes where a
/// linear ask meets a device that cannot filter the
/// wide lanes. The conversion pass attaches that
/// destination format whole, never the spelling the
/// descriptor's base alone guesses, and the summary
/// counts the half-lane destination where it stands,
/// so a phone log proves the respelled pass ran.
/// Pixel-exact against the proven chain.
#[test]
fn a_two_lane_float_conversion_names_its_destination_format() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let mut renderer = GxmSceneRenderer::new(&device);
    let count = |summary: &str, name: &str| -> u64 {
        summary
            .split_whitespace()
            .find_map(|word| word.strip_prefix(name))
            .expect("summary count")
            .parse()
            .expect("summary count number")
    };
    let writer = at_addr(scene(vec![eligible(draw([0.25, 0.5, 0.75, 0.125]))]), 0x4000);
    let mut sample = eligible(textured_draw(2, 0.125, 0.875));
    {
        let tex =
            &mut std::sync::Arc::make_mut(&mut sample.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = 0x4000;
        tex.width = 4;
        tex.height = 4;
        tex.row_bytes = 32;
        tex.base_format = 0x1e;
        tex.texel = vitars_platform::gpu::TexelSeam::Rg32Float;
        tex.min_filter_linear = true;
        tex.mag_filter_linear = true;
        tex.guest_bytes_unwritten = true;
        tex.rgba = Texels::ready(vec![0u8; 4 * 4 * 8]);
    }
    let chain = vec![writer, at_addr(scene(vec![sample]), 0x8000)];
    let targets = guest
        .execute_chain(&chain, [0.0, 0.0, 0.0, 1.0], 16)
        .expect("two-lane conversion chain");
    let proven = drawn(proven_chain(
        &mut renderer,
        &device,
        &chain,
        [0.0, 0.0, 0.0, 1.0],
        16,
    ));
    assert_eq!(targets[1].rgba, &*proven[1].rgba, "two-lane pixels");
    let summary = guest.summary();
    assert_eq!(count(&summary, "aux_convert="), 1, "{summary}");
    // The half-lane count stands named beside the
    // conversion total whatever spelling this device
    // chose; a device that cannot filter the wide
    // lanes counts the respelled destination here.
    let _ = count(&summary, "convert_rg16=");
}

/// Every guest image stands judged whole against the
/// format features and image answer its exact usage
/// asks: the retained colour picture sampled and
/// transferring both ways beside its attachment, the
/// conversion destination attaching where it samples,
/// and the plain upload kept resident transferring
/// back out. The summary counts the judged images so
/// a phone log proves the gate stands on the shapes
/// that create them. Pixel-exact against the proven
/// chain.
#[test]
fn guest_images_stand_judged_at_their_exact_usage() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let mut renderer = GxmSceneRenderer::new(&device);
    let count = |summary: &str, name: &str| -> u64 {
        summary
            .split_whitespace()
            .find_map(|word| word.strip_prefix(name))
            .expect("summary count")
            .parse()
            .expect("summary count number")
    };
    let writer = at_addr(scene(vec![eligible(draw([0.25, 0.5, 0.75, 0.125]))]), 0x4000);
    let mut convert = eligible(textured_draw(2, 0.125, 0.875));
    {
        let tex =
            &mut std::sync::Arc::make_mut(&mut convert.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = 0x4000;
        tex.width = 4;
        tex.height = 4;
        tex.row_bytes = 32;
        tex.base_format = 0x1e;
        tex.texel = vitars_platform::gpu::TexelSeam::Rg32Float;
        tex.min_filter_linear = true;
        tex.mag_filter_linear = true;
        tex.guest_bytes_unwritten = true;
        tex.rgba = Texels::ready(vec![0u8; 4 * 4 * 8]);
    }
    let upload = eligible(textured_draw(2, 0.25, 0.75));
    let chain = vec![
        writer,
        at_addr(scene(vec![convert, upload]), 0x8000),
    ];
    let targets = guest
        .execute_chain(&chain, [0.0, 0.0, 0.0, 1.0], 16)
        .expect("judged images chain");
    let proven = drawn(proven_chain(
        &mut renderer,
        &device,
        &chain,
        [0.0, 0.0, 0.0, 1.0],
        16,
    ));
    assert_eq!(targets[1].rgba, &*proven[1].rgba, "judged images pixels");
    let summary = guest.summary();
    assert_eq!(count(&summary, "aux_convert="), 1, "{summary}");
    assert!(count(&summary, "tex_cached=") >= 1, "{summary}");
    assert!(count(&summary, "retained_colour=") >= 1, "{summary}");
    assert!(count(&summary, "format_use_checked=") >= 3, "{summary}");
}

/// Every draw viewport stands judged whole against the
/// opened device's viewport limits, far edge included:
/// an ordinary chain draws pixel-exact against the
/// proven chain and the summary counts the judged
/// viewports, and a narrow rectangle far past any
/// device's bounds refuses whole under the viewport
/// family instead of recording a viewport no device
/// spells.
#[test]
fn draw_viewports_stand_judged_at_the_device_limits() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let mut renderer = GxmSceneRenderer::new(&device);
    let count = |summary: &str, name: &str| -> u64 {
        summary
            .split_whitespace()
            .find_map(|word| word.strip_prefix(name))
            .expect("summary count")
            .parse()
            .expect("summary count number")
    };
    let chain = vec![at_addr(
        scene(vec![
            eligible(draw([1.0, 0.0, 0.0, 1.0])),
            eligible(draw([0.0, 1.0, 0.0, 0.5])),
        ]),
        0x4000,
    )];
    let targets = guest
        .execute_chain(&chain, [0.0, 0.0, 0.0, 1.0], 16)
        .expect("judged viewports chain");
    let proven = drawn(proven_chain(
        &mut renderer,
        &device,
        &chain,
        [0.0, 0.0, 0.0, 1.0],
        16,
    ));
    assert_eq!(targets[0].rgba, &*proven[0].rgba, "judged viewport pixels");
    let summary = guest.summary();
    assert!(count(&summary, "viewport_checked=") >= 2, "{summary}");

    let mut far = eligible(draw([1.0, 0.0, 0.0, 1.0]));
    far.gxp.as_mut().expect("gxp").viewport = [1_000_000.0, 4.0, 2.0, -2.0, 0.5, 0.5];
    far.viewport = far.gxp.as_ref().expect("gxp").viewport;
    let chain = vec![at_addr(scene(vec![far]), 0x8000)];
    assert!(
        matches!(
            guest.execute_chain(&chain, [0.0, 0.0, 0.0, 1.0], 16),
            Err(GuestError::Refused {
                reason: IneligibleReason::Viewport,
                ..
            })
        ),
        "far viewport refuses whole"
    );
}

/// Every draw geometry stands judged whole against
/// the opened device's indexed-index limit, with the
/// full 32-bit range enabled where the device offers
/// it: a chain of 32-bit indexed draws paints
/// pixel-exact against the proven chain and the
/// summary counts the judged geometries beside the
/// limit and feature the device itself spells.
#[test]
fn indexed_draws_stand_judged_at_the_device_limit() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let mut renderer = GxmSceneRenderer::new(&device);
    let chain = vec![at_addr(
        scene(vec![
            eligible(draw([1.0, 0.0, 0.0, 1.0])),
            eligible(draw([0.0, 1.0, 0.0, 0.5])),
        ]),
        0x4000,
    )];
    let targets = guest
        .execute_chain(&chain, [0.0, 0.0, 0.0, 1.0], 16)
        .expect("judged indexed chain");
    let proven = drawn(proven_chain(
        &mut renderer,
        &device,
        &chain,
        [0.0, 0.0, 0.0, 1.0],
        16,
    ));
    assert_eq!(targets[0].rgba, &*proven[0].rgba, "judged indexed pixels");
    let summary = guest.summary();
    assert!(
        summary_count(&summary, "indexed_index_checked") >= 2,
        "{summary}"
    );
    assert!(
        summary_count(&summary, "indexed_index_max") >= (1 << 24) - 1,
        "{summary}"
    );
    let _ = summary_count(&summary, "full_draw_index_uint32");
}

/// Whole-extent viewports beside the guest draws - the
/// auxiliary passes and the present quad, each
/// rasterising at its destination extent whole - stand
/// judged against the opened device's viewport limits
/// before they record: a destination past the device's
/// viewport dimensions or its bounds range recorded a
/// viewport no device spells, however narrow every
/// guest draw's own rectangle stood. The chain and its
/// present draw pixel-exact and the summary counts the
/// whole-extent viewports judged.
#[test]
fn whole_extent_viewports_stand_judged_at_the_device_limits() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let mut renderer = GxmSceneRenderer::new(&device);
    let chain = vec![at_addr(
        scene(vec![
            eligible(draw([1.0, 0.0, 0.0, 1.0])),
            eligible(draw([0.0, 1.0, 0.0, 0.5])),
        ]),
        0x4000,
    )];
    let targets = guest
        .execute_chain(&chain, [0.0, 0.0, 0.0, 1.0], 16)
        .expect("whole viewport chain");
    let proven = drawn(proven_chain(
        &mut renderer,
        &device,
        &chain,
        [0.0, 0.0, 0.0, 1.0],
        16,
    ));
    assert_eq!(targets[0].rgba, &*proven[0].rgba, "whole viewport pixels");
    let presented = guest
        .present_picture_offscreen(
            [0.0, 0.0, 0.0, 1.0],
            (8, 4),
            &[255, 0, 0, 255].repeat(8 * 4),
            Some(1),
            (8, 4),
            Orientation::Identity,
            Scaling::Fit,
            PresentFilter::Nearest,
        )
        .expect("whole viewport present");
    assert!(
        presented
            .chunks_exact(4)
            .all(|texel| texel == [255, 0, 0, 255]),
        "whole viewport present paints exact"
    );
    let summary = guest.summary();
    assert!(
        summary_count(&summary, "whole_viewport_checked") >= 1,
        "{summary}"
    );
    // Every framebuffer extent stands judged at the
    // opened device's framebuffer limits whole, and
    // the summary names those limits so a phone log
    // proves which extent the device spells.
    assert!(
        summary_count(&summary, "framebuffer_checked") >= 1,
        "{summary}"
    );
    assert!(
        summary_count(&summary, "framebuffer_max_w") >= 4096
            && summary_count(&summary, "framebuffer_max_h") >= 4096
            && summary_count(&summary, "framebuffer_max_layers") >= 1,
        "{summary}"
    );
}

/// Uniform banks and clip blocks stand placed at the
/// opened device's own uniform limits, never a fixed
/// 65536-byte range at 256-byte alignment: a device
/// spelling a shorter range refuses a bank the fixed
/// range carried, one spelling a wider alignment
/// records offsets the fixed alignment misplaces, and
/// one spelling a narrower alignment packs the body
/// arena tighter than 256-byte slots. The chain draws
/// pixel-exact against the proven chain and the
/// summary names the alignment and range the device
/// itself spells.
#[test]
fn uniform_blocks_stand_at_the_device_limits() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let mut renderer = GxmSceneRenderer::new(&device);
    let count = |summary: &str, name: &str| -> u64 {
        summary
            .split_whitespace()
            .find_map(|word| word.strip_prefix(name))
            .expect("summary count")
            .parse()
            .expect("summary count number")
    };
    let chain = vec![at_addr(
        scene(vec![
            eligible(draw([1.0, 0.0, 0.0, 1.0])),
            eligible(draw([0.0, 1.0, 0.0, 0.5])),
        ]),
        0x4000,
    )];
    let targets = guest
        .execute_chain(&chain, [0.0, 0.0, 0.0, 1.0], 16)
        .expect("uniform limits chain");
    let proven = drawn(proven_chain(
        &mut renderer,
        &device,
        &chain,
        [0.0, 0.0, 0.0, 1.0],
        16,
    ));
    assert_eq!(targets[0].rgba, &*proven[0].rgba, "uniform limits pixels");
    let limits = device.limits();
    let summary = guest.summary();
    assert_eq!(
        count(&summary, "uniform_align="),
        limits.min_uniform_buffer_offset_alignment.max(16),
        "{summary}"
    );
    assert_eq!(
        count(&summary, "uniform_range="),
        u64::from(limits.max_uniform_buffer_range),
        "{summary}"
    );
    assert!(count(&summary, "body_arena_bytes=") > 0, "{summary}");
}

/// GPU-only images stand in the pure device-local
/// memory type where the device offers one whole,
/// never the host-visible cached type a unified-memory
/// driver lists first and never a lazily allocated or
/// protected type the ask did not name: every guest
/// surface, texture and attachment crossed the CPU
/// cache the host type names however GPU-only its use
/// stood. The chain draws pixel-exact against the
/// proven chain and the summary names the host and
/// device memory types the opened device spells.
#[test]
fn gpu_images_stand_in_the_device_local_memory_type() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let mut renderer = GxmSceneRenderer::new(&device);
    let chain = vec![at_addr(
        scene(vec![
            eligible(draw([1.0, 0.0, 0.0, 1.0])),
            eligible(draw([0.0, 1.0, 0.0, 0.5])),
        ]),
        0x4000,
    )];
    let targets = guest
        .execute_chain(&chain, [0.0, 0.0, 0.0, 1.0], 16)
        .expect("memory type chain");
    let proven = drawn(proven_chain(
        &mut renderer,
        &device,
        &chain,
        [0.0, 0.0, 0.0, 1.0],
        16,
    ));
    assert_eq!(targets[0].rgba, &*proven[0].rgba, "memory type pixels");
    let summary = guest.summary();
    for name in ["mem_host_type=", "mem_device_type="] {
        let named = summary
            .split_whitespace()
            .find_map(|word| word.strip_prefix(name))
            .unwrap_or_else(|| panic!("summary names {name}: {summary}"));
        named
            .parse::<i64>()
            .unwrap_or_else(|_| panic!("summary {name} number: {summary}"));
    }
}

/// The GPU timestamps bracketing a chain stand on
/// the queue family the chain submits to whole, at
/// that family's own valid-bit count: another
/// graphics family's bits spell nothing for the
/// opened queue, and a stamp read past its valid
/// bits or across their wrap misstates gpu_ms, the
/// number every performance judgement reads. The
/// chain draws pixel-exact against the proven chain
/// and the summary names the bits the opened
/// family's stamps carry, zero where it carries
/// none and no stamp records.
#[test]
fn gpu_timestamps_stand_on_the_submitting_family() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let mut renderer = GxmSceneRenderer::new(&device);
    let chain = vec![at_addr(
        scene(vec![
            eligible(draw([1.0, 0.0, 0.0, 1.0])),
            eligible(draw([0.0, 1.0, 0.0, 0.5])),
        ]),
        0x4000,
    )];
    let targets = guest
        .execute_chain(&chain, [0.0, 0.0, 0.0, 1.0], 16)
        .expect("timestamp chain");
    let proven = drawn(proven_chain(
        &mut renderer,
        &device,
        &chain,
        [0.0, 0.0, 0.0, 1.0],
        16,
    ));
    assert_eq!(targets[0].rgba, &*proven[0].rgba, "timestamp pixels");
    let summary = guest.summary();
    assert!(
        summary_count(&summary, "gpu_timestamp_bits") <= 64,
        "{summary}"
    );
}

/// A repeated chain stands on the descriptor bundles
/// its own scenes returned, in the order they
/// returned: taking the newest matching bundle hands
/// the first scene the last scene's bundle whole, so
/// every repeated chain rewrites the bindings whose
/// specs differ between scenes however steady the
/// chain stands. In return order each scene meets
/// its own bundle again and a steady chain writes
/// nothing, pixel-exact against the proven chain.
#[test]
fn a_repeated_chain_rewrites_no_descriptor() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let mut renderer = GxmSceneRenderer::new(&device);
    let count = |summary: &str, name: &str| -> u64 {
        summary
            .split_whitespace()
            .find_map(|word| word.strip_prefix(name))
            .expect("summary count")
            .parse()
            .expect("summary count number")
    };
    let chain = vec![
        at_addr(scene(vec![eligible(draw([1.0, 0.0, 0.0, 1.0]))]), 0x4000),
        at_addr(scene(vec![eligible(draw([0.0, 0.0, 1.0, 1.0]))]), 0x8000),
    ];
    for _ in 0..3 {
        guest
            .execute_chain(&chain, [0.0, 0.0, 0.0, 1.0], 16)
            .expect("repeated chain");
    }
    let before = guest.summary();
    let targets = guest
        .execute_chain(&chain, [0.0, 0.0, 0.0, 1.0], 16)
        .expect("steady chain");
    let proven = drawn(proven_chain(
        &mut renderer,
        &device,
        &chain,
        [0.0, 0.0, 0.0, 1.0],
        16,
    ));
    assert_eq!(targets[1].rgba, &*proven[1].rgba, "steady chain pixels");
    let after = guest.summary();
    assert_eq!(
        count(&after, "desc_writes=") - count(&before, "desc_writes="),
        0,
        "{after}"
    );
    assert!(
        count(&after, "desc_writes_skipped=") > count(&before, "desc_writes_skipped="),
        "{after}"
    );
}

/// Fresh SA banks every chain - the moving matrices
/// a gameplay frame carries - stand in the body
/// arena each scene took last chain, in return
/// order: taking the newest pooled arena hands the
/// first scene the last scene's buffer whole, so
/// every descriptor naming the arena rewrites on
/// identity alone however steady the offsets stand.
/// In return order the arena identity stands and a
/// steady chain writes nothing, pixel-exact against
/// the proven chain.
#[test]
fn fresh_banks_rewrite_no_descriptor() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let mut renderer = GxmSceneRenderer::new(&device);
    let count = |summary: &str, name: &str| -> u64 {
        summary
            .split_whitespace()
            .find_map(|word| word.strip_prefix(name))
            .expect("summary count")
            .parse()
            .expect("summary count number")
    };
    let chain = |shade: f32| {
        vec![
            at_addr(
                scene(vec![eligible(draw([shade, 0.0, 0.0, 1.0]))]),
                0x4000,
            ),
            at_addr(
                scene(vec![eligible(draw([0.0, 0.0, shade, 1.0]))]),
                0x8000,
            ),
        ]
    };
    for shade in [0.25, 0.5, 0.75] {
        guest
            .execute_chain(&chain(shade), [0.0, 0.0, 0.0, 1.0], 16)
            .expect("fresh banks chain");
    }
    let before = guest.summary();
    let steady = chain(1.0);
    let targets = guest
        .execute_chain(&steady, [0.0, 0.0, 0.0, 1.0], 16)
        .expect("steady fresh chain");
    let proven = drawn(proven_chain(
        &mut renderer,
        &device,
        &steady,
        [0.0, 0.0, 0.0, 1.0],
        16,
    ));
    assert_eq!(targets[1].rgba, &*proven[1].rgba, "fresh banks pixels");
    let after = guest.summary();
    assert_eq!(
        count(&after, "desc_writes=") - count(&before, "desc_writes="),
        0,
        "{after}"
    );
}

/// A conversion one retained surface tight-covers at
/// the descriptor's own texel width and pitch decodes
/// straight from that surface - encode then decode in
/// one shader load - with no raw image, crop copy,
/// patch or buffer roundtrip rebuilding the serving,
/// pixel-exact against the proven chain. The writer
/// rewrites the surface before every reader, so no
/// pooled serving answers in the direct convert's
/// place.
#[test]
fn a_tight_single_source_conversion_reads_the_surface_direct() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let mut renderer = GxmSceneRenderer::new(&device);
    let count = |summary: &str, name: &str| -> u64 {
        summary
            .split_whitespace()
            .find_map(|word| word.strip_prefix(name))
            .expect("summary count")
            .parse()
            .expect("summary count number")
    };
    // (surface format, surface gamma, descriptor addr,
    // width, height, row bytes, base, seam, gamma, selector)
    let cases = [
        // Packed window at an offset inside the surface.
        (0x3000_0000u32, false, 0x4024u32, 4u32, 2u32, 32u32, 0x05u32,
         vitars_platform::gpu::TexelSeam::Rgba8, false, 0),
        // Plain exact extent in a ten-bit spelling: a
        // view decodes it whole, so this case binds
        // direct and stands no conversion at all.
        (0, false, 0x4000, 8, 4, 64, 0x0e,
         vitars_platform::gpu::TexelSeam::Rgba8, false, 0),
        // Packed-float window read as bytes.
        (0x2100_0000, false, 0x4048, 4, 2, 64, 0x0c,
         vitars_platform::gpu::TexelSeam::Rgba8, false, 0),
        // Raw64 window read as four unorm halves.
        (0x0100_0000, false, 0x4090, 4, 2, 128, 0x1c,
         vitars_platform::gpu::TexelSeam::Rgba8, false, 0),
        // Gamma surface through its plain view whole.
        (0, true, 0x4000, 8, 4, 64, 0x0e,
         vitars_platform::gpu::TexelSeam::Rgba8, true, 0),
        // Routed byte windows over a signed-byte
        // surface: the direct decode routes once.
        (0xD080_0000, false, 0x4048, 4, 2, 64, 0x14,
         vitars_platform::gpu::TexelSeam::Rgba8, false, 1),
        (0xD080_0000, false, 0x4048, 4, 2, 64, 0x14,
         vitars_platform::gpu::TexelSeam::Rgba8, false, 2),
        (0xD080_0000, false, 0x4048, 4, 2, 64, 0x16,
         vitars_platform::gpu::TexelSeam::Rgba8, false, 3),
        // Plain window in a signed spelling.
        (0, false, 0x4048, 4, 2, 64, 0x0d,
         vitars_platform::gpu::TexelSeam::Rgba16Float, false, 0),
    ];
    for (index, (format, gamma, addr, width, height, row_bytes, base, seam, tex_gamma, selector)) in
        cases.into_iter().enumerate()
    {
        // Each case stands at its own address whole, so
        // one surface alone meets the descriptor.
        let base_addr = 0x4000 + index as u32 * 0x1_0000;
        let mut writer = at_addr(
            scene(vec![eligible(draw([0.25, 0.5, 0.75, 0.125]))]),
            base_addr,
        );
        let target = writer.target.as_mut().expect("target");
        target.stride_px = 16;
        target.format = format;
        target.gamma = gamma;
        let mut sample = eligible(textured_draw(2, 0.0, 1.0));
        let tex =
            &mut std::sync::Arc::make_mut(&mut sample.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = base_addr + (addr - 0x4000);
        tex.width = width;
        tex.height = height;
        tex.row_bytes = row_bytes;
        tex.base_format = base;
        tex.swizzle = selector << 12;
        tex.texel = seam;
        tex.gamma = tex_gamma;
        tex.guest_bytes_unwritten = true;
        tex.rgba = Texels::ready(vec![0u8; (width * height) as usize * seam.bytes_per_texel()]);
        let chain = vec![writer, at_addr(scene(vec![sample]), base_addr + 0x4000), at_addr(scene(vec![eligible(draw([0.0, 0.0, 0.0, 1.0]))]), base_addr + 0x8000)];
        let targets = guest
            .execute_chain(&chain, [0.0, 0.0, 0.0, 1.0], 64)
            .expect("direct convert chain");
        let proven = drawn(proven_chain(
            &mut renderer,
            &device,
            &chain,
            [0.0, 0.0, 0.0, 1.0],
            64,
        ));
        assert_eq!(
            targets[1].rgba, &*proven[1].rgba,
            "direct convert {format:#x}/{base:#x}/{selector} pixels ours={:?} proven={:?}", &targets[1].rgba[..16.min(targets[1].rgba.len())], &proven[1].rgba[..16.min(proven[1].rgba.len())]
        );
    }
    let summary = guest.summary();
    assert_eq!(count(&summary, "aux_patch="), 0, "{summary}");
    assert_eq!(
        count(&summary, "aux_convert="),
        cases.len() as u64 - 1,
        "{summary}"
    );
}

/// A conversion whose descriptor pitch or texel
/// width differs from the retained surface's - or
/// whose bytes stand composed of two surfaces, the
/// later overwriting the earlier where they overlap -
/// gathers its guest bytes direct from those
/// surfaces in one shader, selector applied once to
/// the assembled texel, with no crop copy, byte patch
/// or raw roundtrip rebuilding the serving,
/// pixel-exact against the proven chain. Every texel
/// stands its own colour, so a byte gathered from
/// the wrong row, lane or writer shows whole. Each
/// case stands at its own address and the writer
/// rewrites its surface before every reader, so no
/// pooled serving answers in the direct convert's
/// place.
#[test]
fn a_pitch_or_width_mismatched_conversion_gathers_direct() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let mut renderer = GxmSceneRenderer::new(&device);
    let count = |summary: &str, name: &str| -> u64 {
        summary
            .split_whitespace()
            .find_map(|word| word.strip_prefix(name))
            .expect("summary count")
            .parse()
            .expect("summary count number")
    };
    // One writer surface, every texel its own colour:
    // red by column, green by row, blue by both.
    let writer = |addr: u32, format: u32, gamma: bool, swap: bool| {
        let mut draws = Vec::new();
        for y in 0..4u32 {
            for x in 0..8u32 {
                let (r, g) = (x as f32 / 7.0, y as f32 / 3.0);
                let colour = if swap {
                    [g, r, (x + 2 * y) as f32 / 13.0, 1.0]
                } else {
                    [r, g, (2 * x + y) as f32 / 17.0, 0.25 + x as f32 / 10.0]
                };
                let mut texel = eligible(draw(colour));
                texel.region_clip = vitars_platform::gpu::RegionClip {
                    mode: vitars_platform::gpu::RegionClip::INSIDE,
                    rect: [x, y, x, y],
                };
                draws.push(texel);
            }
        }
        let mut shape = at_addr(scene(draws), addr);
        let target = shape.target.as_mut().expect("target");
        target.stride_px = 16;
        target.format = format;
        target.gamma = gamma;
        shape
    };
    let reader = |addr: u32,
                  offset: u32,
                  width: u32,
                  height: u32,
                  row_bytes: u32,
                  base: u32,
                  selector: u32,
                  seam: vitars_platform::gpu::TexelSeam,
                  gamma: bool| {
        let mut sample = eligible(textured_draw(2, 0.0, 1.0));
        let tex =
            &mut std::sync::Arc::make_mut(&mut sample.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = addr + offset;
        tex.width = width;
        tex.height = height;
        tex.row_bytes = row_bytes;
        tex.base_format = base;
        tex.swizzle = selector << 12;
        tex.texel = seam;
        tex.gamma = gamma;
        tex.guest_bytes_unwritten = true;
        tex.rgba = Texels::ready(vec![0u8; (width * height) as usize * seam.bytes_per_texel()]);
        at_addr(scene(vec![sample]), addr + 0x8000)
    };
    use vitars_platform::gpu::TexelSeam;
    // (surface format, surface gamma, descriptor
    // offset, width, height, row bytes, base,
    // selector, seam, descriptor gamma)
    let cases = [
        // Diagonal pitch: descriptor rows walk two
        // texels further into each surface row, at a
        // pitch no surface row spells, in a ten-bit
        // spelling over a gamma surface read through
        // its plain view whole.
        (0u32, true, 0u32, 2u32, 4u32, 72u32, 0x0eu32, 1u32,
         TexelSeam::Rgba8, true),
        // Wider pitch: descriptor rows land on every
        // second surface row, routed bytes over the
        // plain surface under its selector once.
        (0, false, 0, 8, 2, 128, 0x0c, 2, TexelSeam::Rgba8, false),
        // Wider descriptor texel: each routed texel
        // gathers two packed surface texels' bytes.
        (0x3000_0000, false, 0, 4, 2, 32, 0x0c, 1, TexelSeam::Rgba8, false),
        // Narrower descriptor texel at a narrower
        // pitch: packed texels gather across the plain
        // surface's first row whole.
        (0, false, 0, 8, 2, 16, 0x05, 1, TexelSeam::Rgba8, false),
        // Byte-unaligned descriptor over a gamma
        // surface: every texel crosses two stored
        // texels, its bytes as they stand.
        (0, true, 1, 4, 2, 64, 0x0c, 0, TexelSeam::Rgba8, false),
        // Eight-byte descriptor texel over the plain
        // surface: unorm halves gathered from two
        // stored texels a descriptor texel.
        (0, false, 0, 4, 2, 64, 0x1c, 3, TexelSeam::Rgba8, false),
        // One-byte descriptor texels at a pitch
        // between the surface's rows: the plane
        // spelling gathers its lane across the tight
        // rows whole.
        (0, false, 0, 8, 4, 72, 0x00, 3, TexelSeam::Rgba8, false),
    ];
    for (
        index,
        (format, gamma, offset, width, height, row_bytes, base, selector, seam, tex_gamma),
    ) in cases.into_iter().enumerate()
    {
        let addr = 0x1_0000 + index as u32 * 0x1_0000;
        let chain = vec![
            writer(addr, format, gamma, false),
            reader(addr, offset, width, height, row_bytes, base, selector, seam, tex_gamma),
        ];
        let targets = guest
            .execute_chain(&chain, [0.0, 0.0, 0.0, 1.0], 16)
            .expect("direct gather chain");
        let proven = drawn(proven_chain(
            &mut renderer,
            &device,
            &chain,
            [0.0, 0.0, 0.0, 1.0],
            16,
        ));
        assert_eq!(
            targets[1].rgba, &*proven[1].rgba,
            "direct gather {format:#x}/{base:#x} pixels"
        );
    }
    // A reader-only chain over a surface resting
    // shader-read from an earlier chain converts
    // direct with no same-layout source barrier:
    // the writer pass exit dependency already
    // orders the picture before fragment reads.
    let barriers_before = count(&guest.summary(), "barriers=");
    let chain = vec![reader(
        0x1_0000,
        0,
        2,
        4,
        72,
        0x0e,
        2,
        TexelSeam::Rgba8,
        true,
    )];
    let targets = guest
        .execute_chain(&chain, [0.0, 0.0, 0.0, 1.0], 16)
        .expect("resting direct gather chain");
    let proven = drawn(proven_chain(
        &mut renderer,
        &device,
        &chain,
        [0.0, 0.0, 0.0, 1.0],
        16,
    ));
    assert_eq!(targets[0].rgba, &*proven[0].rgba, "resting direct pixels");
    assert_eq!(
        count(&guest.summary(), "barriers=") - barriers_before,
        0,
        "{}",
        guest.summary()
    );
    let before = guest.summary();
    assert_eq!(count(&before, "aux_patch="), 0, "{before}");
    assert_eq!(
        count(&before, "aux_convert_direct="),
        cases.len() as u64 + 1,
        "{before}"
    );
    assert_eq!(
        count(&before, "aux_convert="),
        cases.len() as u64 + 1,
        "{before}"
    );
    // Composite: a packed surface written over the
    // plain surface's second descriptor row stands
    // last there, the plain surface answering the
    // first row whole; the gather takes each byte
    // from its last writer.
    let addr = 0x10_0000;
    let chain = vec![
        writer(addr, 0, false, false),
        writer(addr + 32, 0x3000_0000, false, true),
        reader(addr, 0, 4, 2, 32, 0x0c, 1, TexelSeam::Rgba8, false),
    ];
    let targets = guest
        .execute_chain(&chain, [0.0, 0.0, 0.0, 1.0], 16)
        .expect("direct composite chain");
    let proven = drawn(proven_chain(
        &mut renderer,
        &device,
        &chain,
        [0.0, 0.0, 0.0, 1.0],
        16,
    ));
    assert_eq!(
        targets[2].rgba, &*proven[2].rgba,
        "direct composite pixels"
    );
    // The composite reader itself patches nothing and
    // converts direct once; the packed writer's own
    // seed over the plain surface stands beside it in
    // the totals and is not the reader's roundtrip.
    let summary = guest.summary();
    assert_eq!(
        count(&summary, "aux_convert_direct="),
        count(&before, "aux_convert_direct=") + 1,
        "{summary}"
    );
    // A later writer covering only part of one guest
    // word, and a descriptor row running from the
    // tight rows into pitch padding whole: the word
    // gather must fall back to each byte's last writer
    // there, never taking the whole word from either
    // surface or the padding texels beside it.
    for (chain, what) in [
        (
            vec![
                writer(0x18_0000, 0, false, false),
                writer(0x18_0022, 0x3000_0000, false, true),
                reader(0x18_0000, 0, 4, 2, 32, 0x0d, 0, TexelSeam::Rgba16Float, false),
            ],
            "partial word composite",
        ),
        (
            vec![
                writer(0x1c_0000, 0, false, false),
                reader(0x1c_0000, 0, 16, 2, 64, 0x0d, 0, TexelSeam::Rgba16Float, false),
            ],
            "padding word grace",
        ),
    ] {
        let before = guest.summary();
        let targets = guest
            .execute_chain(&chain, [0.0, 0.0, 0.0, 1.0], 16)
            .expect("word edge chain");
        let proven = drawn(proven_chain(
            &mut renderer,
            &device,
            &chain,
            [0.0, 0.0, 0.0, 1.0],
            16,
        ));
        assert_eq!(
            targets[chain.len() - 1].rgba, &*proven[chain.len() - 1].rgba,
            "{what} pixels"
        );
        let summary = guest.summary();
        assert_eq!(
            count(&summary, "aux_convert_direct="),
            count(&before, "aux_convert_direct=") + 1,
            "{what}: {summary}"
        );
    }
}

/// A conversion the zero grace completes - tight
/// rows standing in the surface, the rest in its
/// pitch padding - gathers direct from the surface
/// whole, the gather's zero answering the padding
/// where the crop or byte patch over a zero base
/// and the raw roundtrip stood, and a meeting
/// surface touching pitch padding alone spends no
/// capped direct source beside the one surface
/// answering. Pixel-exact against the proven chain.
#[test]
fn a_grace_completed_conversion_gathers_direct() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let mut renderer = GxmSceneRenderer::new(&device);
    let count = |summary: &str, name: &str| -> u64 {
        summary
            .split_whitespace()
            .find_map(|word| word.strip_prefix(name))
            .expect("summary count")
            .parse()
            .expect("summary count number")
    };
    let writer = |addr: u32, format: u32| {
        let mut shape = at_addr(
            scene(vec![eligible(draw([0.25, 0.5, 0.75, 0.125]))]),
            addr,
        );
        let target = shape.target.as_mut().expect("target");
        target.stride_px = 16;
        target.format = format;
        shape
    };
    let reader = |addr: u32, width: u32, row_bytes: u32, target: u32| {
        let mut sample = eligible(textured_draw(2, 0.0, 1.0));
        let tex =
            &mut std::sync::Arc::make_mut(&mut sample.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = addr;
        tex.width = width;
        tex.height = 2;
        tex.row_bytes = row_bytes;
        tex.base_format = 0x05;
        tex.guest_bytes_unwritten = true;
        tex.rgba = Texels::ready(vec![0u8; (width * 2 * 4) as usize]);
        at_addr(scene(vec![sample]), target)
    };
    // Crops over the zero base: the descriptor rows
    // run from the plain surface's tight half into
    // its pitch padding whole.
    // Byte groups over the zero base: the same shape
    // over a packed surface no crop spells.
    for (chain, what) in [
        (
            vec![writer(0x1_0000, 0), reader(0x1_0010, 16, 64, 0x1_8000)],
            "grace crops",
        ),
        (
            vec![
                writer(0x2_0000, 0x3000_0000),
                reader(0x2_0008, 8, 32, 0x2_8000),
            ],
            "grace groups",
        ),
    ] {
        let targets = guest
            .execute_chain(&chain, [0.0, 0.0, 0.0, 1.0], 64)
            .expect("grace direct chain");
        let proven = drawn(proven_chain(
            &mut renderer,
            &device,
            &chain,
            [0.0, 0.0, 0.0, 1.0],
            64,
        ));
        assert_eq!(targets[1].rgba, &*proven[1].rgba, "{what} pixels");
    }
    let summary = guest.summary();
    assert_eq!(count(&summary, "aux_convert_direct="), 2, "{summary}");
    assert_eq!(count(&summary, "aux_convert="), 2, "{summary}");
    assert_eq!(count(&summary, "aux_patch="), 0, "{summary}");
    assert_eq!(count(&summary, "direct_convert_fail="), 0, "{summary}");
    // Four neighbours meet the descriptor's span in
    // its pitch padding alone; the plain surface
    // answering tight stands the one direct source.
    let neighbour = |addr: u32, width: u32, stride_px: u32, gamma: bool| {
        let mut shape = at_addr(
            scene(vec![eligible(draw([1.0, 0.0, 0.0, 1.0]))]),
            addr,
        );
        let target = shape.target.as_mut().expect("target");
        target.width = width;
        target.stride_px = stride_px;
        target.gamma = gamma;
        shape
    };
    let chain = vec![
        writer(0x4_0000, 0),
        neighbour(0x4_0010, 2, 16, false),
        neighbour(0x4_0010, 2, 16, true),
        neighbour(0x4_0010, 2, 8, false),
        neighbour(0x4_0018, 1, 16, false),
        reader(0x4_0000, 4, 32, 0x4_8000),
    ];
    let targets = guest
        .execute_chain(&chain, [0.0, 0.0, 0.0, 1.0], 64)
        .expect("padding neighbours chain");
    let proven = drawn(proven_chain(
        &mut renderer,
        &device,
        &chain,
        [0.0, 0.0, 0.0, 1.0],
        64,
    ));
    assert_eq!(targets[5].rgba, &*proven[5].rgba, "padding neighbours pixels");
    let summary = guest.summary();
    assert_eq!(count(&summary, "aux_convert_direct="), 3, "{summary}");
    assert_eq!(count(&summary, "direct_convert_fail="), 0, "{summary}");
}

/// A float depth lane binds the retained depth aspect
/// direct under its selectors, linear filtering
/// included, with no conversion pass rebuilding the
/// serving a frame, pixel-exact against the proven
/// chain. The writer rewrites the plane before every
/// reader, so no pooled serving answers instead.
#[test]
fn a_float_depth_lane_binds_the_retained_plane_direct() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let mut renderer = GxmSceneRenderer::new(&device);
    for (base, selector, linear) in [
        (0x12u32, 0u32, false),
        (0x12, 3, false),
        (0x12, 6, false),
        (0x12, 0, true),
        (0x09, 0, false),
        (0x09, 3, false),
        (0x09, 0, true),
    ] {
        let mut strip = draw([1.0, 0.0, 0.0, 1.0]);
        strip.region_clip = vitars_platform::gpu::RegionClip {
            mode: vitars_platform::gpu::RegionClip::INSIDE,
            rect: [0, 0, 3, 3],
        };
        let mut writer = at_addr(scene(vec![strip]), 0x1000);
        writer.depth_addr = 0x4000;
        writer.stencil_addr = 0x5000;
        writer.zls_control = 0x0006_6000 | 0x4;
        let mut sample = eligible(textured_draw(2, 0.0625, 0.9375));
        let tex =
            &mut std::sync::Arc::make_mut(&mut sample.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = 0x4000;
        tex.width = 8;
        tex.height = 4;
        tex.row_bytes = 32;
        tex.base_format = base;
        tex.swizzle = selector << 12;
        tex.min_filter_linear = linear;
        tex.mag_filter_linear = linear;
        tex.guest_bytes_unwritten = true;
        tex.rgba = Texels::ready([255, 255, 0, 255].repeat(32));
        let chain = vec![writer, at_addr(scene(vec![sample]), 0x8000)];
        let targets = guest
            .execute_chain(&chain, [0.0, 0.0, 0.0, 1.0], 16)
            .expect("direct depth chain");
        let proven = drawn(proven_chain(
            &mut renderer,
            &device,
            &chain,
            [0.0, 0.0, 0.0, 1.0],
            16,
        ));
        assert_eq!(
            targets[1].rgba, &*proven[1].rgba,
            "direct depth {selector}/{linear} pixels"
        );
    }
    let summary = guest.summary();
    assert!(
        summary.contains("aux_depth_convert=0"),
        "no depth conversion rebuilt: {summary}"
    );
}

/// One retained serving a chain: the same window plan
/// named in a later pass binds the first pass's image
/// where no intervening pass wrote its source, and
/// rebuilds whole where one wrote over that source,
/// pixel-exact against the proven chain either way,
/// where every pass rebuilt the serving before.
#[test]
fn a_retained_serving_stands_across_passes_until_its_source_is_written() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 0.0, 1.0];
    let count = |summary: &str, name: &str| -> u64 {
        summary
            .split_whitespace()
            .find_map(|word| word.strip_prefix(name))
            .expect("summary count")
            .parse()
            .expect("summary count number")
    };
    // A 4x2 window into the writer's green half, copied
    // into its own image in the prerender half; the
    // stale captured bytes are blue and never paint
    // where the retained surface answers.
    let mut sample = eligible(textured_draw(2, 0.125, 0.875));
    {
        let tex =
            &mut std::sync::Arc::make_mut(&mut sample.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = 0x4000 + 8 * 4 + 4 * 4;
        tex.width = 4;
        tex.height = 2;
        tex.row_bytes = 32;
        tex.base_format = 0x0c;
        tex.guest_bytes_unwritten = true;
        tex.rgba = Texels::ready([0, 0, 255, 255].repeat(8));
    }
    let samples = |draws: usize| (0..draws).map(|_| sample.clone()).collect::<Vec<_>>();

    // The serving built in the second pass stands for
    // the fourth: the third pass writes elsewhere, so
    // one serving and seven dedup binds serve eight
    // draws across both sampling passes.
    let chain = vec![
        at_addr(scene(vec![eligible(textured_draw(2, 0.25, 0.75))]), 0x4000),
        at_addr(scene(samples(4)), 0x8000),
        at_addr(scene(vec![eligible(draw([0.0, 0.0, 1.0, 1.0]))]), 0xc000),
        at_addr(scene(samples(4)), 0x10000),
    ];
    let targets = guest
        .execute_chain(&chain, clear, 64)
        .expect("cross-pass serving chain");
    let summary = guest.summary();
    assert_eq!(count(&summary, "tex_servings="), 1, "{summary}");
    assert_eq!(count(&summary, "tex_serving_dedup="), 7, "{summary}");
    // The window plan judges once for the chain: the
    // writer's own upload misses, the first sampling
    // pass misses, and the fourth pass replays that
    // judgement whole where the pass between wrote
    // elsewhere and the store over the window stands
    // as it judged.
    assert_eq!(count(&summary, "tex_plan_misses="), 2, "{summary}");
    assert_eq!(count(&summary, "tex_plan_hits="), 7, "{summary}");
    let proven = drawn(proven_chain(&mut renderer, &device, &chain, clear, 64));
    assert_same_targets(&targets, &proven, "cross-pass serving");

    // A pass writing over the source between the two
    // sampling passes retires the serving: the later
    // pass copies the blue surface the writer left,
    // never the green window the first pass copied.
    let chain = vec![
        at_addr(scene(samples(2)), 0x8000),
        at_addr(scene(vec![eligible(draw([0.0, 0.0, 1.0, 1.0]))]), 0x4000),
        at_addr(scene(samples(2)), 0x10000),
    ];
    let targets = guest
        .execute_chain(&chain, clear, 64)
        .expect("written-source serving chain");
    let summary = guest.summary();
    // The first sampling pass binds the serving pooled
    // from the chain before; the writer then retires
    // it and the last pass rebuilds one, so two
    // servings built whole across both chains.
    assert_eq!(count(&summary, "tex_servings="), 2, "{summary}");
    assert_eq!(count(&summary, "tex_serving_dedup="), 10, "{summary}");
    assert_eq!(count(&summary, "tex_serving_hits="), 2, "{summary}");
    // A new chain judges the window fresh, and the
    // writer over its source between the sampling
    // passes judges it fresh again: two more misses,
    // one hit a sampling pass beside them.
    assert_eq!(count(&summary, "tex_plan_misses="), 4, "{summary}");
    assert_eq!(count(&summary, "tex_plan_hits="), 9, "{summary}");
    let proven = drawn(proven_chain(&mut renderer, &device, &chain, clear, 64));
    assert_same_targets(&targets, &proven, "written-source serving");
    assert!(
        targets[2]
            .rgba
            .chunks_exact(4)
            .all(|texel| texel == [0, 0, 255, 255]),
        "the later pass samples the blue rewrite whole"
    );
}

/// One retained serving stages once a scene, not once
/// a draw: a grace reader carrying the guest's own
/// levels stages its zero base and those levels whole
/// for the first binding and plans empty for the rest,
/// as a self-window clear reader stages its clear
/// texels once, where planning staged both whole per
/// draw and filled the staging ring with copies of one
/// serving until the cap refused the chain. Changed
/// guest levels under the same window never dedup onto
/// the first binding's pixels.
#[test]
fn a_retained_serving_stages_once_per_scene_not_per_draw() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 0.0, 1.0];
    let count = |summary: &str, name: &str| -> u64 {
        summary
            .split_whitespace()
            .find_map(|word| word.strip_prefix(name))
            .unwrap_or_else(|| panic!("summary count {name}: {summary}"))
            .parse()
            .expect("summary count number")
    };
    // A 4x5 grace reader over the writer's 8x4 surface:
    // four rows copy out, the fifth stands zero under
    // them, and the guest levels below level 0 stage
    // after that base - 80 zero bytes and 20 level
    // bytes whole, the pinned sample reading the last
    // level the guest authored.
    let reader = |level: [u8; 4]| {
        let mut sample = eligible(textured_draw(2, 0.25, 0.75));
        let tex =
            &mut std::sync::Arc::make_mut(&mut sample.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.key = 0x5eed_0000 + u64::from(level[0]);
        tex.data_addr = 0x4000;
        tex.width = 4;
        tex.height = 5;
        tex.row_bytes = 32;
        tex.base_format = 0x0c;
        tex.swizzle = 0;
        tex.levels = 3;
        tex.mip_filter = 1;
        tex.min_filter_linear = true;
        tex.mag_filter_linear = true;
        tex.lod_min = 2;
        tex.guest_bytes_unwritten = true;
        tex.rgba = Texels::ready([0, 0, 255, 255].repeat(20));
        let mips = level.repeat(5);
        tex.guest_mips = Some(vitars_platform::gpu::GuestMips {
            levels: 3,
            bytes: mips.len(),
            texels: Texels::ready(mips),
        });
        sample
    };
    let chain = |level: [u8; 4]| {
        let sample = reader(level);
        vec![
            at_addr(scene(vec![eligible(draw([1.0, 0.0, 0.0, 1.0]))]), 0x4000),
            at_addr(scene((0..64).map(|_| sample.clone()).collect()), 0x8000),
        ]
    };
    let shape = chain([9, 99, 199, 255]);
    let targets = guest
        .execute_chain(&shape, clear, 64)
        .expect("grace serving chain");
    let summary = guest.summary();
    assert_eq!(count(&summary, "tex_serving_staged="), 20, "{summary}");
    assert_eq!(
        count(&summary, "tex_serving_staged_dedup="),
        63,
        "{summary}"
    );
    // The serving plan itself judges once a scene
    // too: the first binding misses and stages, and
    // every later binding replays its deduped plan
    // whole instead of judging the descriptor, the
    // claims and the staged serving afresh a draw.
    assert_eq!(count(&summary, "tex_plan_misses="), 1, "{summary}");
    assert_eq!(count(&summary, "tex_plan_hits="), 63, "{summary}");
    assert_eq!(count(&summary, "tex_servings="), 1, "{summary}");
    assert_eq!(count(&summary, "tex_serving_dedup="), 63, "{summary}");
    // Each later binding compares whole only the one
    // serving standing at its mix, never the pool.
    assert_eq!(count(&summary, "tex_serving_scanned="), 63, "{summary}");
    let proven = drawn(proven_chain(&mut renderer, &device, &shape, clear, 64));
    assert_same_targets(&targets, &proven, "grace serving staged once");

    // The reader alone again binds the pooled serving:
    // planning stages the first binding whole and no
    // other, that binding proves the pooled serving
    // under its stage, and no serving rebuilds.
    let shape = vec![shape[1].clone()];
    let targets = guest
        .execute_chain(&shape, clear, 64)
        .expect("pooled grace serving chain");
    let summary = guest.summary();
    assert_eq!(count(&summary, "tex_serving_staged="), 40, "{summary}");
    assert_eq!(
        count(&summary, "tex_serving_staged_dedup="),
        126,
        "{summary}"
    );
    assert_eq!(count(&summary, "tex_servings="), 1, "{summary}");
    let proven = drawn(proven_chain(&mut renderer, &device, &shape, clear, 64));
    assert_same_targets(&targets, &proven, "pooled grace serving");

    // Changed guest levels under the same window stage
    // and build their own serving whole: the empty
    // bindings answer from that serving, never the
    // pooled one's levels.
    let shape = chain([200, 30, 60, 255]);
    let targets = guest
        .execute_chain(&shape, clear, 64)
        .expect("changed levels serving chain");
    let summary = guest.summary();
    assert_eq!(count(&summary, "tex_serving_staged="), 60, "{summary}");
    assert_eq!(
        count(&summary, "tex_serving_staged_dedup="),
        189,
        "{summary}"
    );
    assert_eq!(count(&summary, "tex_servings="), 2, "{summary}");
    let proven = drawn(proven_chain(&mut renderer, &device, &shape, clear, 64));
    assert_same_targets(&targets, &proven, "changed levels serving");

    // The grace reader in two sampling scenes of one
    // chain, a pass writing elsewhere between them:
    // its plan judges in the first scene alone and
    // replays in the second, staging its guest levels
    // once a scene as a fresh judgement staged them,
    // the standing serving answering both scenes.
    let sample = reader([9, 99, 199, 255]);
    let shape = vec![
        at_addr(scene(vec![eligible(draw([1.0, 0.0, 0.0, 1.0]))]), 0x4000),
        at_addr(scene((0..64).map(|_| sample.clone()).collect()), 0x8000),
        at_addr(scene(vec![eligible(draw([0.0, 0.0, 1.0, 1.0]))]), 0xc000),
        at_addr(scene((0..64).map(|_| sample.clone()).collect()), 0x10000),
    ];
    let targets = guest
        .execute_chain(&shape, clear, 64)
        .expect("cross-scene grace serving chain");
    let summary = guest.summary();
    assert_eq!(count(&summary, "tex_plan_misses="), 4, "{summary}");
    assert_eq!(count(&summary, "tex_plan_hits="), 316, "{summary}");
    assert_eq!(count(&summary, "tex_serving_staged="), 100, "{summary}");
    assert_eq!(
        count(&summary, "tex_serving_staged_dedup="),
        315,
        "{summary}"
    );
    assert_eq!(count(&summary, "tex_servings="), 3, "{summary}");
    let proven = drawn(proven_chain(&mut renderer, &device, &shape, clear, 64));
    assert_same_targets(&targets, &proven, "cross-scene grace serving");

    // A self-window clear reader stages its clear
    // texels once for its scene however many draws
    // sample the window the pass found cleared.
    let mut guest = GuestRecorder::open().expect("guest opens");
    let mut sample = eligible(textured_draw(2, 0.25, 0.75));
    {
        let tex =
            &mut std::sync::Arc::make_mut(&mut sample.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = 0x1000;
        tex.width = 8;
        tex.height = 4;
        tex.row_bytes = 32;
        tex.base_format = 0x0c;
        tex.guest_bytes_unwritten = true;
        tex.rgba = Texels::ready([255, 255, 0, 255].repeat(32));
    }
    let shape = vec![at_addr(
        scene((0..64).map(|_| sample.clone()).collect()),
        0x1000,
    )];
    let clear = [0.5, 0.25, 0.0, 0.5];
    let targets = guest
        .execute_chain(&shape, clear, 64)
        .expect("self clear serving chain");
    let summary = guest.summary();
    assert_eq!(
        count(&summary, "tex_serving_staged="),
        8 * 4 * 4,
        "{summary}"
    );
    assert_eq!(
        count(&summary, "tex_serving_staged_dedup="),
        63,
        "{summary}"
    );
    assert_eq!(count(&summary, "tex_servings="), 1, "{summary}");
    assert_eq!(count(&summary, "tex_serving_dedup="), 63, "{summary}");
    // The clear plan itself judges once too: every
    // reader stands under its own window, so the
    // scene-start answer the first binding judged
    // replays whole beside its staged clear.
    assert_eq!(count(&summary, "tex_plan_misses="), 1, "{summary}");
    assert_eq!(count(&summary, "tex_plan_hits="), 63, "{summary}");
    let proven = drawn(proven_chain(&mut renderer, &device, &shape, clear, 64));
    assert_same_targets(&targets, &proven, "self clear serving staged once");
}

/// One depth scene whose draws differ only in depth
/// bias, so each names its own guest pipeline under
/// one binding shape.
fn bias_scene(variants: std::ops::Range<i32>) -> RenderScene {
    let draws = variants
        .map(|variant| {
            let mut draw = draw([1.0, 0.0, 0.0, 1.0]);
            draw.gxp.as_mut().expect("gxp").depth_bias = (0, variant + 1);
            draw
        })
        .collect();
    let mut shape = at_addr(scene(draws), 0x1000);
    shape.depth_addr = 0x4000;
    shape.zls_control = 0x4;
    shape
}

#[test]
fn the_pipeline_cache_evicts_its_coldest_quarter_whole() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 0.0, 1.0];

    // Six hundred variants stand past the proven soft
    // cap of 512 in one chain: the cache grows whole
    // for that chain, no clear under recorded work.
    let all = vec![bias_scene(0..600)];
    guest.execute_chain(&all, clear, 64).expect("600 variants");
    assert_eq!(guest.guest_pipelines_cached(), 600, "{}", guest.summary());

    // The next chain opens by evicting the coldest
    // down to three quarters of the cap, 384, so the
    // hottest 128 variants all hit and none rebuilds.
    let hot = vec![bias_scene(472..600)];
    let targets = guest.execute_chain(&hot, clear, 64).expect("hot variants");
    assert_eq!(guest.guest_pipelines_cached(), 384, "{}", guest.summary());
    let summary = guest.summary();
    let count = |name: &str| -> u64 {
        summary
            .split_whitespace()
            .find_map(|word| word.strip_prefix(name))
            .expect("summary count")
            .parse()
            .expect("summary count number")
    };
    assert_eq!(count("pipe_misses="), 600, "{summary}");
    assert_eq!(count("pipe_hits="), 128, "{summary}");
    assert_eq!(count("pipe_evicted="), 216, "{summary}");
    assert_eq!(count("layouts="), 1, "{summary}");
    let proven = drawn(proven_chain(&mut renderer, &device, &hot, clear, 64));
    assert_same_targets(&targets, &proven, "hot variants");

    // The coldest variant was evicted: it rebuilds
    // once, beside the survivors, pixels exact.
    let cold = vec![bias_scene(0..1)];
    let targets = guest.execute_chain(&cold, clear, 64).expect("cold variant");
    assert_eq!(guest.guest_pipelines_cached(), 385, "{}", guest.summary());
    let proven = drawn(proven_chain(&mut renderer, &device, &cold, clear, 64));
    assert_same_targets(&targets, &proven, "cold variant");

    // A single scene crossing the cap whole: eviction
    // never fires while its draws build, so no built
    // draw names a cleared or renumbered pipeline.
    let mut single = GuestRecorder::open().expect("single opens");
    let shape = bias_scene(0..300);
    let pixels = single.execute_scene(&shape, clear).expect("single scene");
    assert_eq!(single.guest_pipelines_cached(), 300, "{}", single.summary());
    let proven = drawn(proven_chain(&mut renderer, &device, &[shape], clear, 64));
    assert_eq!(pixels.as_slice(), &*proven[0].rgba, "single scene pixels");
}

/// Descriptor sets stand pooled whole: a steady
/// chain creates no descriptor pool, allocates no
/// draw set and writes none of its retained sets'
/// bindings whole, every desired spec already
/// standing in them, however many draws the pass
/// carries, pixel-exact against the proven chain,
/// where every pass allocated its sets whole and
/// its pool reset freed them at the finish. A pass
/// spelling a new layout sequence allocates its own
/// bundle beside the held ones, and the steady
/// chain still reuses its own after it.
#[test]
fn descriptor_pools_and_draw_sets_stand_pooled_whole() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let clear = [0.0, 0.0, 0.0, 1.0];
    let count = |summary: &str, name: &str| -> u64 {
        summary
            .split_whitespace()
            .find_map(|word| word.strip_prefix(name))
            .expect("summary count")
            .parse()
            .expect("summary count number")
    };
    let mut sample = eligible(textured_draw(2, 0.25, 0.75));
    let tex =
        &mut std::sync::Arc::make_mut(&mut sample.gxp.as_mut().expect("gxp").textures)[0].tex;
    tex.data_addr = 0x4000;
    tex.width = 8;
    tex.height = 4;
    tex.row_bytes = 32;
    tex.base_format = 0x0c;
    tex.guest_bytes_unwritten = true;
    tex.rgba = Texels::ready(vec![0u8; 8 * 4 * 4]);
    let chain = vec![
        at_addr(scene(vec![eligible(draw([1.0, 0.0, 0.0, 1.0]))]), 0x4000),
        at_addr(scene((0..32).map(|_| sample.clone()).collect()), 0x8000),
    ];
    guest.execute_chain(&chain, clear, 16).expect("first chain");
    let targets = guest.execute_chain(&chain, clear, 16).expect("second chain");
    let steady = guest.summary();
    let targets_again = guest.execute_chain(&chain, clear, 16).expect("third chain");
    let summary = guest.summary();
    assert_eq!(targets[1].rgba, targets_again[1].rgba, "steady pixels");
    assert_eq!(
        count(&summary, "desc_pools_created="),
        count(&steady, "desc_pools_created="),
        "steady chain creates no descriptor pool: {summary}"
    );
    assert_eq!(
        count(&summary, "desc_pools_reused=") - count(&steady, "desc_pools_reused="),
        2,
        "both pass pools stand reused: {summary}"
    );
    assert_eq!(
        count(&summary, "desc_set_allocs=") - count(&steady, "desc_set_allocs="),
        0,
        "steady chain allocates no draw sets: {summary}"
    );
    assert_eq!(
        count(&summary, "desc_sets_allocated=") - count(&steady, "desc_sets_allocated="),
        0,
        "steady chain allocates no set whole: {summary}"
    );
    assert_eq!(
        count(&summary, "desc_sets_reused=") - count(&steady, "desc_sets_reused="),
        132,
        "both passes reuse their retained sets whole: {summary}"
    );
    assert_eq!(
        count(&summary, "desc_set_bundles_held="),
        2,
        "one bundle a pass shape stands held: {summary}"
    );
    assert_eq!(
        count(&summary, "desc_sets_retained="),
        132,
        "every draw set stands retained: {summary}"
    );
    assert_eq!(
        count(&summary, "desc_set_updates=") - count(&steady, "desc_set_updates="),
        0,
        "a steady chain spells no draw-set update at all: {summary}"
    );
    assert_eq!(
        count(&summary, "desc_writes=") - count(&steady, "desc_writes="),
        0,
        "a steady chain writes no binding whole: {summary}"
    );
    assert_eq!(
        count(&summary, "desc_writes_skipped=") - count(&steady, "desc_writes_skipped="),
        count(&summary, "desc_writes_desired=") - count(&steady, "desc_writes_desired="),
        "every desired steady write already stands spelled: {summary}"
    );
    assert!(
        count(&summary, "desc_writes_desired=") > count(&steady, "desc_writes_desired="),
        "the steady chain still desires its writes whole: {summary}"
    );
    // A new layout sequence allocates its own bundle
    // beside the held ones; the steady chain after it
    // still reuses its own sets whole.
    let other = vec![at_addr(
        scene((0..16).map(|_| sample.clone()).collect()),
        0xc000,
    )];
    guest.execute_chain(&other, clear, 16).expect("other shape");
    let other_summary = guest.summary();
    assert_eq!(
        count(&other_summary, "desc_sets_allocated=") - count(&summary, "desc_sets_allocated="),
        64,
        "the new shape allocates its sets whole: {other_summary}"
    );
    assert_eq!(
        count(&other_summary, "desc_set_bundles_held="),
        3,
        "the new bundle stands beside the held ones: {other_summary}"
    );
    let _targets_again = guest.execute_chain(&chain, clear, 16).expect("steady again");
    let summary = guest.summary();
    assert_eq!(
        count(&summary, "desc_sets_allocated=") - count(&other_summary, "desc_sets_allocated="),
        0,
        "steady chain still allocates no set: {summary}"
    );
    assert_eq!(
        count(&summary, "desc_sets_reused=") - count(&other_summary, "desc_sets_reused="),
        132,
        "steady chain still reuses its sets whole: {summary}"
    );
    // Past sixteen held bundles the oldest destroys:
    // fourteen more shapes stand seventeen whole, the
    // other shape's bundle evicts, and its next pass
    // allocates those sets again beside the steady
    // chain's reused sets whole.
    for draws in 2..=15usize {
        let shape = vec![at_addr(
            scene((0..draws).map(|_| sample.clone()).collect()),
            0xc000,
        )];
        guest.execute_chain(&shape, clear, 16).expect("more shapes");
    }
    let full = guest.summary();
    assert_eq!(
        count(&full, "desc_set_bundles_held="),
        16,
        "held bundles stand at the cap: {full}"
    );
    let targets_again = guest.execute_chain(&chain, clear, 16).expect("surviving shapes");
    let summary = guest.summary();
    assert_eq!(
        count(&summary, "desc_sets_allocated=") - count(&full, "desc_sets_allocated="),
        0,
        "the surviving bundles allocate nothing: {summary}"
    );
    assert_eq!(
        count(&summary, "desc_sets_reused=") - count(&full, "desc_sets_reused="),
        132,
        "the surviving bundles still reuse whole: {summary}"
    );
    guest.execute_chain(&other, clear, 16).expect("evicted shape");
    let summary = guest.summary();
    assert_eq!(
        count(&summary, "desc_sets_allocated=") - count(&full, "desc_sets_allocated="),
        64,
        "the evicted bundle allocates again whole: {summary}"
    );
    let mut renderer = GxmSceneRenderer::new(&device);
    let proven = drawn(proven_chain(&mut renderer, &device, &chain, clear, 16));
    assert_same_targets(&targets_again, &proven, "pooled descriptor sets");
}

/// One pass body stands in one host arena whole: a
/// steady four-pass chain of 64 textured draws a pass
/// takes one arena a pass for every draw's SA banks,
/// clip block and geometry together where every draw
/// took three uniform buffers and a geometry buffer of
/// its own, the same bodies a second chain promotes
/// resident whole so a third chain takes no arena and
/// copies no body again, and a varied pass of distinct
/// strips and colours still draws pixel-exact against
/// the proven chain, so no placement aliases its
/// neighbour.
#[test]
fn a_pass_body_stands_in_one_host_arena_whole() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 0.0, 1.0];
    let count = |summary: &str, name: &str| -> u64 {
        summary
            .split_whitespace()
            .find_map(|word| word.strip_prefix(name))
            .expect("summary count")
            .parse()
            .expect("summary count number")
    };
    let sample = eligible(textured_draw(2, 0.25, 0.75));
    let chain = (0..4)
        .map(|pass| {
            at_addr(
                scene((0..64).map(|_| sample.clone()).collect()),
                0x4000 + pass * 0x4000,
            )
        })
        .collect::<Vec<_>>();
    guest
        .execute_chain(&chain, clear, 16)
        .expect("warmup chain");
    let warmup = guest.summary();
    assert_eq!(
        count(&warmup, "body_arenas="),
        1,
        "one body arena stands the chain's bodies first seen: {warmup}"
    );
    // The second chain names the same bodies again and
    // promotes them resident whole; the third binds
    // them resident, taking no arena and copying no
    // body across the CPU again.
    guest
        .execute_chain(&chain, clear, 16)
        .expect("promoting chain");
    let steady = guest.summary();
    assert!(
        count(&steady, "body_resident=") > 0,
        "bodies stand resident after their second chain: {steady}"
    );
    let targets = guest
        .execute_chain(&chain, clear, 16)
        .expect("steady chain");
    let summary = guest.summary();
    assert_eq!(
        count(&summary, "body_arenas=") - count(&steady, "body_arenas="),
        0,
        "a resident chain takes no body arena: {summary}"
    );
    assert_eq!(
        count(&summary, "body_arena_bytes=") - count(&steady, "body_arena_bytes="),
        0,
        "a resident chain copies no body bytes: {summary}"
    );
    assert!(
        count(&summary, "body_resident_hits=") > count(&steady, "body_resident_hits="),
        "resident bodies bind whole: {summary}"
    );
    let proven = drawn(proven_chain(&mut renderer, &device, &chain, clear, 16));
    assert_same_targets(&targets, &proven, "one arena a pass");
    // Distinct geometry and SA a draw: 32 strips at
    // their own places in their own colours, so a
    // placement reading its neighbour's bytes paints
    // the wrong strip whole.
    let strips = (0..32)
        .map(|at| {
            let left = -1.0 + at as f32 / 16.0;
            let colour = [at as f32 / 31.0, 1.0 - at as f32 / 31.0, 0.5, 1.0];
            let mut strip = eligible(draw(colour));
            strip.gxp.as_mut().expect("gxp").vertices = vertices_at(
                [
                    [left, -1.0, 0.0, 1.0],
                    [left + 0.0625, -1.0, 0.0, 1.0],
                    [left + 0.0625, 1.0, 0.0, 1.0],
                    [left, 1.0, 0.0, 1.0],
                ],
                colour,
            )
            .into();
            strip
        })
        .collect::<Vec<_>>();
    let varied = vec![at_addr(scene(strips), 0x20000)];
    let proven = drawn(proven_chain(&mut renderer, &device, &varied, clear, 16));
    let ours = guest
        .execute_chain(&varied, clear, 16)
        .expect("varied chain");
    assert_same_targets(&ours, &proven, "varied strips in one arena");
}

/// Descriptor-pool speed shape, run explicitly. Four
/// passes of 64 textured draws each sampling one plain
/// texture, through both renderers whole: retained
/// draw-set bundles reused across chains against the
/// proven pooled sets. Host software Vulkan only.
#[test]
#[ignore = "bench: run with --ignored"]
fn bench_guest_descriptor_sets_against_proven() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let clear = [0.0, 0.0, 0.0, 1.0];
    let sample = eligible(textured_draw(2, 0.25, 0.75));
    let chain = (0..4)
        .map(|pass| {
            at_addr(
                scene((0..64).map(|_| sample.clone()).collect()),
                0x4000 + pass * 0x4000,
            )
        })
        .collect::<Vec<_>>();
    let rounds = 20;
    guest.execute_chain(&chain, clear, 16).expect("warmup");
    let start = std::time::Instant::now();
    for _ in 0..rounds {
        guest.execute_chain(&chain, clear, 16).expect("bench guest");
    }
    let guest_elapsed = start.elapsed();
    let mut renderer = GxmSceneRenderer::new(&device);
    drawn(proven_chain(&mut renderer, &device, &chain, clear, 16));
    let start = std::time::Instant::now();
    for _ in 0..rounds {
        drawn(proven_chain(&mut renderer, &device, &chain, clear, 16));
    }
    let proven_elapsed = start.elapsed();
    eprintln!(
        "guest descriptor sets x{rounds} (lavapipe only, 4 passes, \
         256 draws): refounded {:?} ({:?}/chain), proven {:?} \
         ({:?}/chain); {}",
        guest_elapsed,
        guest_elapsed / rounds,
        proven_elapsed,
        proven_elapsed / rounds,
        guest.summary()
    );
}

/// Pipeline-cache speed shape, run explicitly. Two
/// 300-variant working sets alternate past the soft
/// cap: a whole clear rebuilds every pipeline a
/// chain, quarter eviction keeps most of each set
/// resident. Host software Vulkan only.
#[test]
#[ignore = "bench: run with --ignored"]
fn bench_guest_pipeline_cache_against_proven() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let clear = [0.0, 0.0, 0.0, 1.0];
    let sets = [vec![bias_scene(0..300)], vec![bias_scene(300..600)]];
    for set in &sets {
        guest.execute_chain(set, clear, 64).expect("warmup");
    }
    let rounds = 6;
    let start = std::time::Instant::now();
    for round in 0..rounds {
        guest
            .execute_chain(&sets[round % 2], clear, 64)
            .expect("bench guest");
    }
    let guest_elapsed = start.elapsed();
    let mut renderer = GxmSceneRenderer::new(&device);
    for set in &sets {
        drawn(proven_chain(&mut renderer, &device, set, clear, 64));
    }
    let start = std::time::Instant::now();
    for round in 0..rounds {
        drawn(proven_chain(
            &mut renderer,
            &device,
            &sets[round % 2],
            clear,
            64,
        ));
    }
    let proven_elapsed = start.elapsed();
    eprintln!(
        "guest pipeline cache x{rounds} (lavapipe only, alternating \
         300-variant sets): refounded {:?} ({:?}/chain), proven {:?} \
         ({:?}/chain); {}",
        guest_elapsed,
        guest_elapsed / rounds as u32,
        proven_elapsed,
        proven_elapsed / rounds as u32,
        guest.summary()
    );
}

/// Cross-pass serving speed shape, run explicitly.
/// Synthetic lavapipe workload at the Vita panel
/// extent: one retained picture and four passes
/// sampling the same half-extent window of it with
/// eight draws each, through both renderers whole.
/// Host software Vulkan: it bounds host recording and
/// submission cost and says nothing about phone frame
/// time.
#[test]
#[ignore = "bench: run with --ignored"]
fn bench_guest_cross_pass_serving_against_proven() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let clear = [0.0, 0.0, 0.0, 1.0];
    let big = |mut shape: RenderScene, addr: u32| {
        let target = shape.target.as_mut().expect("target");
        target.data_addr = addr;
        target.width = 960;
        target.height = 544;
        target.stride_px = 960;
        for draw in &mut shape.draws {
            draw.viewport = [480.0, 480.0, 272.0, -272.0, 0.5, 0.5];
            if let Some(gxp) = draw.gxp.as_mut() {
                gxp.viewport = draw.viewport;
            }
        }
        shape
    };
    let mut sample = eligible(textured_draw(2, 0.25, 0.75));
    {
        let tex =
            &mut std::sync::Arc::make_mut(&mut sample.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = 0x400000 + 272 * 960 * 4 + 480 * 4;
        tex.width = 480;
        tex.height = 272;
        tex.row_bytes = 960 * 4;
        tex.base_format = 0x0c;
        tex.guest_bytes_unwritten = true;
        tex.rgba = Texels::ready(vec![0u8; 480 * 272 * 4]);
    }
    let samples = (0..8).map(|_| sample.clone()).collect::<Vec<_>>();
    let chain = vec![
        big(
            scene(
                (0..8)
                    .map(|_| eligible(draw([1.0, 0.0, 0.0, 1.0])))
                    .collect(),
            ),
            0x400000,
        ),
        big(scene(samples.clone()), 0x800000),
        big(scene(samples.clone()), 0xc00000),
        big(scene(samples.clone()), 0x1000000),
        big(scene(samples), 0x1400000),
    ];
    let rounds = 10;
    guest.execute_chain(&chain, clear, 16).expect("warmup");
    let start = std::time::Instant::now();
    for _ in 0..rounds {
        guest.execute_chain(&chain, clear, 16).expect("bench guest");
    }
    let guest_elapsed = start.elapsed();
    let mut renderer = GxmSceneRenderer::new(&device);
    drawn(proven_chain(&mut renderer, &device, &chain, clear, 16));
    let start = std::time::Instant::now();
    for _ in 0..rounds {
        drawn(proven_chain(&mut renderer, &device, &chain, clear, 16));
    }
    let proven_elapsed = start.elapsed();
    eprintln!(
        "guest cross-pass serving x{rounds} (lavapipe only, 960x544, \
         5 passes, 40 draws): refounded {:?} ({:?}/chain), proven {:?} \
         ({:?}/chain); {}",
        guest_elapsed,
        guest_elapsed / rounds,
        proven_elapsed,
        proven_elapsed / rounds,
        guest.summary()
    );
}

/// Direct conversion speed shape, run explicitly.
/// Synthetic lavapipe workload at the phone log's
/// measured extents: a plain 1440x408 surface read as
/// 720x408 half texels from one source, then composed
/// with a second writer over its right half and read
/// as 1440x408 signed bytes from two sources, the
/// writers rewriting before every reader so no pooled
/// serving answers. Host software Vulkan: it bounds
/// the gather shader's host cost and says nothing
/// about phone frame time.
#[test]
#[ignore = "bench: run with --ignored"]
fn bench_guest_direct_convert_gather() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let _ = &device;
    let mut guest = GuestRecorder::open().expect("guest opens");
    let clear = [0.0, 0.0, 0.0, 1.0];
    let big = |mut shape: RenderScene, addr: u32, width: u32, height: u32, stride_px: u32| {
        let target = shape.target.as_mut().expect("target");
        target.data_addr = addr;
        target.width = width;
        target.height = height;
        target.stride_px = stride_px;
        for draw in &mut shape.draws {
            draw.viewport = [
                width as f32 / 2.0,
                width as f32 / 2.0,
                height as f32 / 2.0,
                -(height as f32) / 2.0,
                0.5,
                0.5,
            ];
            if let Some(gxp) = draw.gxp.as_mut() {
                gxp.viewport = draw.viewport;
            }
        }
        shape
    };
    let reader = |addr: u32, width: u32, base: u32, seam: vitars_platform::gpu::TexelSeam| {
        let mut sample = eligible(textured_draw(2, 0.0, 1.0));
        let tex =
            &mut std::sync::Arc::make_mut(&mut sample.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = 0x400000;
        tex.width = width;
        tex.height = 408;
        tex.row_bytes = 1440 * 4;
        tex.base_format = base;
        tex.texel = seam;
        tex.guest_bytes_unwritten = true;
        tex.rgba = Texels::ready(vec![0u8; (width * 408) as usize * seam.bytes_per_texel()]);
        big(scene(vec![sample]), addr, width, 408, width)
    };
    use vitars_platform::gpu::TexelSeam;
    let chain = vec![
        big(
            scene(vec![eligible(draw([0.25, 0.5, 0.75, 1.0]))]),
            0x400000,
            1440,
            408,
            1440,
        ),
        reader(0x800000, 720, 0x1b, TexelSeam::Rgba16Float),
        big(
            scene(vec![eligible(draw([0.75, 0.5, 0.25, 1.0]))]),
            0x400000 + 720 * 4,
            720,
            408,
            1440,
        ),
        reader(0xc00000, 1440, 0x0d, TexelSeam::Rgba16Float),
    ];
    let rounds = 10;
    guest.execute_chain(&chain, clear, 16).expect("warmup");
    let start = std::time::Instant::now();
    for _ in 0..rounds {
        guest.execute_chain(&chain, clear, 16).expect("bench guest");
    }
    let elapsed = start.elapsed();
    eprintln!(
        "guest direct convert gather x{rounds} (lavapipe only, \
         720x408 half from one source, 1440x408 signed from two): \
         {elapsed:?} ({:?}/chain); {}",
        elapsed / rounds,
        guest.summary()
    );
}

/// Heavy speed shape, run explicitly. Synthetic
/// lavapipe workload at the Vita panel extent: the
/// six-pass chain - solid, blended compose, retained
/// sample, multisample downscale, depth store and a
/// final sample - at 960x544 with 64 draws a pass,
/// through both renderers whole, record and finish
/// priced apart on the refounded side. Host software
/// Vulkan: it bounds host recording and submission
/// cost and says nothing about phone frame time.
#[test]
#[ignore = "bench: run with --ignored"]
fn bench_guest_heavy_workload_against_proven() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let clear = [0.0, 0.0, 0.0, 1.0];
    let big = |mut shape: RenderScene, addr: u32| {
        let target = shape.target.as_mut().expect("target");
        target.data_addr = addr;
        target.width = 960;
        target.height = 544;
        target.stride_px = 960;
        for draw in &mut shape.draws {
            draw.viewport = [480.0, 480.0, 272.0, -272.0, 0.5, 0.5];
            if let Some(gxp) = draw.gxp.as_mut() {
                gxp.viewport = draw.viewport;
            }
        }
        shape
    };
    let many = |draw: GxmDraw| (0..64).map(|_| draw.clone()).collect::<Vec<_>>();
    let sample_at = |addr: u32| {
        let mut sample = eligible(textured_draw(2, 0.25, 0.75));
        let tex =
            &mut std::sync::Arc::make_mut(&mut sample.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = addr;
        tex.width = 960;
        tex.height = 544;
        tex.row_bytes = 960 * 4;
        tex.base_format = 0x0c;
        tex.guest_bytes_unwritten = true;
        tex.rgba = Texels::ready(vec![0u8; 960 * 544 * 4]);
        sample
    };
    let mut msaa = big(
        scene(many(eligible(draw([0.0, 1.0, 0.0, 1.0])))),
        0x1c000000,
    );
    msaa.target.as_mut().expect("target").multisample = 2;
    msaa.target.as_mut().expect("target").msaa_downscale = true;
    let mut depth = big(scene(many(draw([0.0, 0.0, 1.0, 1.0]))), 0x20000000);
    depth.depth_addr = 0x1c00000;
    depth.zls_control = 0x4;
    let chain = vec![
        big(scene(many(eligible(draw([1.0, 0.0, 0.0, 1.0])))), 0x400000),
        big(scene(many(blended([0.0, 0.0, 1.0, 0.5]))), 0x400000),
        big(scene(many(sample_at(0x400000))), 0x800000),
        msaa,
        depth,
        big(scene(many(sample_at(0x1c000000))), 0x2000000),
    ];
    let rounds = 5;
    guest.execute_chain(&chain, clear, 16).expect("warmup");
    let start = std::time::Instant::now();
    for _ in 0..rounds {
        guest.execute_chain(&chain, clear, 16).expect("bench guest");
    }
    let guest_elapsed = start.elapsed();
    let mut record_total = std::time::Duration::ZERO;
    let mut finish_total = std::time::Duration::ZERO;
    for _ in 0..rounds {
        let pending = guest.submit_chain(&chain, clear, 16).expect("bench submit");
        record_total += pending.record_elapsed();
        let start = std::time::Instant::now();
        guest.finish_chain(pending, true).expect("bench finish");
        finish_total += start.elapsed();
    }
    let mut renderer = GxmSceneRenderer::new(&device);
    drawn(proven_chain(&mut renderer, &device, &chain, clear, 16));
    let start = std::time::Instant::now();
    for _ in 0..rounds {
        drawn(proven_chain(&mut renderer, &device, &chain, clear, 16));
    }
    let proven_elapsed = start.elapsed();
    eprintln!(
        "guest heavy workload x{rounds} (lavapipe only, 960x544, 6 passes, \
         384 draws): refounded {:?} ({:?}/chain, record {:?}/chain, \
         finish {:?}/chain), proven {:?} ({:?}/chain); {}",
        guest_elapsed,
        guest_elapsed / rounds,
        record_total / rounds,
        finish_total / rounds,
        proven_elapsed,
        proven_elapsed / rounds,
        guest.summary()
    );
}

#[test]
fn a_retained_depth_plane_samples_as_a_texture() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let clear = [0.0, 0.0, 0.0, 1.0];

    // The writer marks its left half at depth 0.5 and
    // stencil 255; the right half keeps the cleared
    // depth 1.0 and stencil 0. With FORCE_STORE the
    // surface stands retained for the chain and past
    // it; without, the chain retains it for the sample
    // alone and it ends with the chain, as the proven
    // sampled store does.
    let writer = |store: bool| {
        let mut strip = draw([1.0, 0.0, 0.0, 1.0]);
        strip.region_clip = vitars_platform::gpu::RegionClip {
            mode: vitars_platform::gpu::RegionClip::INSIDE,
            rect: [0, 0, 3, 3],
        };
        strip.gxp.as_mut().expect("gxp").stencil = [
            7 << 25,
            0,
            0,
            2,
            0xff,
            0xff,
            0xff,
            7 << 25,
            0,
            0,
            2,
            0xff,
            0xff,
            0xff,
        ];
        let mut writer = at_addr(scene(vec![strip]), 0x1000);
        writer.depth_addr = 0x4000;
        writer.stencil_addr = 0x5000;
        writer.zls_control = 0x0006_6000 | if store { 0x4 } else { 0 };
        writer
    };
    // One exact plane descriptor: the stale captured
    // texels are yellow and must never paint where the
    // retained plane answers.
    let reader = |addr: u32, width: u32, height: u32, row: u32, base: u32, selector: u32| {
        let mut sample = eligible(textured_draw(2, 0.0625, 0.9375));
        let tex =
            &mut std::sync::Arc::make_mut(&mut sample.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = addr;
        tex.width = width;
        tex.height = height;
        tex.row_bytes = row;
        tex.base_format = base;
        tex.swizzle = selector << 12;
        tex.guest_bytes_unwritten = true;
        tex.rgba = Texels::ready([255, 255, 0, 255].repeat((width * height) as usize));
        at_addr(scene(vec![sample]), 0x8000)
    };
    let halves = |pixels: &[u8], left: [u8; 4], right: [u8; 4], what: &str| {
        for (x, texel) in pixels.chunks_exact(4).take(8).enumerate() {
            assert_eq!(texel, if x < 4 { left } else { right }, "{what} texel {x}");
        }
    };

    // Every plane spelling the byte seam carries, at
    // the selectors that route it differently, stored
    // and retained-for-sample alike, pixel-exact
    // against the proven chain.
    for store in [true, false] {
        for (base, selector, addr, row, left, right, what) in [
            (
                0x15,
                0,
                0x4000,
                32,
                [255, 128, 0, 255],
                [0, 255, 0, 255],
                "x8u24 sd",
            ),
            (
                0x15,
                1,
                0x4000,
                32,
                [128, 255, 0, 255],
                [255, 0, 0, 255],
                "x8u24 ds",
            ),
            (
                0x09,
                0,
                0x4000,
                16,
                [128, 0, 0, 255],
                [255, 0, 0, 255],
                "u16",
            ),
            (
                0x09,
                3,
                0x4000,
                16,
                [128, 128, 128, 128],
                [255, 255, 255, 255],
                "u16 grey",
            ),
            (
                0x00,
                0,
                0x5000,
                8,
                [255, 0, 0, 255],
                [0, 0, 0, 255],
                "u8 stencil",
            ),
            (
                0x00,
                5,
                0x5000,
                8,
                [255, 255, 255, 255],
                [0, 0, 0, 255],
                "u8 stencil opaque",
            ),
            // The alpha-routed selectors stand in the
            // sampled view's mapping over the one stored
            // lane, constants and all.
            (
                0x00,
                6,
                0x5000,
                8,
                [0, 0, 0, 255],
                [0, 0, 0, 0],
                "u8 stencil alpha",
            ),
            (
                0x00,
                7,
                0x5000,
                8,
                [255, 255, 255, 255],
                [255, 255, 255, 0],
                "u8 stencil white alpha",
            ),
            (
                0x09,
                6,
                0x4000,
                16,
                [0, 0, 0, 128],
                [0, 0, 0, 255],
                "u16 alpha",
            ),
            // A wider row pitch is the surface's own
            // stride spelling; the texel grid is exact.
            (
                0x15,
                0,
                0x4000,
                64,
                [255, 128, 0, 255],
                [0, 255, 0, 255],
                "wide pitch",
            ),
        ] {
            let chain = vec![writer(store), reader(addr, 8, 4, row, base, selector)];
            let mut guest = GuestRecorder::open().expect("guest opens");
            let mut renderer = GxmSceneRenderer::new(&device);
            let proven = drawn(proven_chain(&mut renderer, &device, &chain, clear, 64));
            let ours = guest
                .execute_chain(&chain, clear, 64)
                .unwrap_or_else(|why| panic!("store {store} {what}: {why:?}"));
            assert_same_targets(&ours, &proven, what);
            halves(&ours[1].rgba, left, right, what);
        }
    }

    // The float spellings name the depth plane through
    // the half seam: the conversion writes the lane
    // whole, routed by the one-lane selector.
    for (base, selector, left, right, what) in [
        (0x12, 0, [128, 0, 0, 255], [255, 0, 0, 255], "f32"),
        (
            0x13,
            3,
            [128, 128, 128, 128],
            [255, 255, 255, 255],
            "f32m grey",
        ),
    ] {
        let mut sample = reader(0x4000, 8, 4, 32, base, selector);
        let tex =
            &mut std::sync::Arc::make_mut(&mut sample.draws[0].gxp.as_mut().expect("gxp").textures)
                [0]
            .tex;
        tex.texel = vitars_platform::gpu::TexelSeam::Rgba16Float;
        tex.rgba = Texels::ready([255, 255, 0, 255, 0, 0, 0, 0].repeat(32));
        let chain = vec![writer(true), sample];
        let mut guest = GuestRecorder::open().expect("guest opens");
        let mut renderer = GxmSceneRenderer::new(&device);
        let proven = drawn(proven_chain(&mut renderer, &device, &chain, clear, 64));
        let ours = guest
            .execute_chain(&chain, clear, 64)
            .unwrap_or_else(|why| panic!("{what}: {why:?}"));
        assert_same_targets(&ours, &proven, what);
        halves(&ours[1].rgba, left, right, what);
    }

    // A multisampled writer answers at the raster
    // extent from sample zero and at the stored grid
    // per sample, exact against the proven chain.
    for (width, height, row, what) in [(8, 4, 32, "msaa raster"), (16, 8, 64, "msaa stored")] {
        let mut msaa = writer(true);
        {
            let target = msaa.target.as_mut().expect("target");
            target.multisample = 2;
            target.msaa_downscale = true;
        }
        let chain = vec![msaa, reader(0x4000, width, height, row, 0x15, 0)];
        let mut guest = GuestRecorder::open().expect("guest opens");
        let mut renderer = GxmSceneRenderer::new(&device);
        let proven = drawn(proven_chain(&mut renderer, &device, &chain, clear, 64));
        let ours = guest
            .execute_chain(&chain, clear, 64)
            .unwrap_or_else(|why| panic!("{what}: {why:?}"));
        assert_same_targets(&ours, &proven, what);
        halves(&ours[1].rgba, [255, 128, 0, 255], [0, 255, 0, 255], what);
    }

    // Split load and store: the store surface samples
    // what the split pass left, and the load surface
    // still stands at its own address behind it.
    for (addr, right, what) in [
        (0x6000, [0, 128, 0, 255], "split store"),
        (0x4000, [0, 255, 0, 255], "split load"),
    ] {
        let mut split = at_addr(scene(vec![draw([0.0, 1.0, 0.0, 1.0])]), 0x2000);
        split.depth_addr = 0x6000;
        split.stencil_addr = 0x7000;
        split.depth_load_addr = 0x4000;
        split.zls_control = 0x0006_6000 | 0x6;
        let chain = vec![writer(true), split, reader(addr, 8, 4, 32, 0x15, 0)];
        let mut guest = GuestRecorder::open().expect("guest opens");
        let mut renderer = GxmSceneRenderer::new(&device);
        let proven = drawn(proven_chain(&mut renderer, &device, &chain, clear, 64));
        let ours = guest
            .execute_chain(&chain, clear, 64)
            .unwrap_or_else(|why| panic!("{what}: {why:?}"));
        assert_same_targets(&ours, &proven, what);
        halves(&ours[2].rgba, [255, 128, 0, 255], right, what);
    }

    // The reader loading and testing against the very
    // plane it samples reads the snapshot the
    // conversion took before the pass.
    {
        let mut own = reader(0x4000, 8, 4, 32, 0x15, 0);
        own.depth_addr = 0x4000;
        own.stencil_addr = 0x5000;
        own.zls_control = 0x0006_6000 | 0x6;
        let gxp = own.draws[0].gxp.as_mut().expect("gxp");
        gxp.depth_write = true;
        gxp.depth_func = 3 << 22;
        let chain = vec![writer(true), own];
        let mut guest = GuestRecorder::open().expect("guest opens");
        let mut renderer = GxmSceneRenderer::new(&device);
        let proven = drawn(proven_chain(&mut renderer, &device, &chain, clear, 64));
        let ours = guest.execute_chain(&chain, clear, 64).expect("own plane");
        assert_same_targets(&ours, &proven, "own plane");
        halves(
            &ours[1].rgba,
            [255, 128, 0, 255],
            [0, 255, 0, 255],
            "own plane",
        );
    }

    // Linear filtering interpolates the converted lane
    // whole at the step between the halves, as the
    // proven float conversion does, never the byte
    // quantisation of each side.
    {
        let mut sample = eligible(textured_draw(2, 0.5, 0.5));
        let tex =
            &mut std::sync::Arc::make_mut(&mut sample.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = 0x4000;
        tex.width = 8;
        tex.height = 4;
        tex.row_bytes = 32;
        tex.base_format = 0x15;
        tex.guest_bytes_unwritten = true;
        tex.min_filter_linear = true;
        tex.mag_filter_linear = true;
        tex.rgba = Texels::ready([255, 255, 0, 255].repeat(32));
        let chain = vec![writer(true), at_addr(scene(vec![sample]), 0x8000)];
        let mut guest = GuestRecorder::open().expect("guest opens");
        let mut renderer = GxmSceneRenderer::new(&device);
        let proven = drawn(proven_chain(&mut renderer, &device, &chain, clear, 64));
        let ours = guest.execute_chain(&chain, clear, 64).expect("linear");
        assert_same_targets(&ours, &proven, "linear depth");
        assert!(
            ours[1]
                .rgba
                .chunks_exact(4)
                .all(|texel| texel != [255, 255, 0, 255]),
            "linear reads the plane, never stale yellow"
        );
    }

    // Past the chain: a stored surface answers the next
    // chain where the guest bytes stand unwritten, and
    // the captured bytes stand where they do not - a
    // recycled allocation is never claimed. A surface
    // retained for the sample alone ends with its
    // chain the same way.
    for (store, unwritten, left, right, what) in [
        (
            true,
            true,
            [255, 128, 0, 255],
            [0, 255, 0, 255],
            "committed",
        ),
        (
            true,
            false,
            [255, 255, 0, 255],
            [255, 255, 0, 255],
            "recycled",
        ),
        (
            false,
            true,
            [255, 255, 0, 255],
            [255, 255, 0, 255],
            "sampled ends",
        ),
    ] {
        let mut guest = GuestRecorder::open().expect("guest opens");
        let mut renderer = GxmSceneRenderer::new(&device);
        let first = vec![writer(store)];
        let proven = drawn(proven_chain(&mut renderer, &device, &first, clear, 64));
        let ours = guest
            .execute_chain(&first, clear, 64)
            .expect("writer chain");
        assert_same_targets(&ours, &proven, what);
        let mut sample = reader(0x4000, 8, 4, 32, 0x15, 0);
        std::sync::Arc::make_mut(&mut sample.draws[0].gxp.as_mut().expect("gxp").textures)[0]
            .tex
            .guest_bytes_unwritten = unwritten;
        let second = vec![sample];
        let proven = drawn(proven_chain(&mut renderer, &device, &second, clear, 64));
        let ours = guest
            .execute_chain(&second, clear, 64)
            .unwrap_or_else(|why| panic!("{what}: {why:?}"));
        assert_same_targets(&ours, &proven, what);
        halves(&ours[0].rgba, left, right, what);
    }

    // Shapes the proven chain refuses whole refuse
    // here named: a selector no plane spelling routes,
    // a colour descriptor over the plane, a window
    // offset into it, a stencil descriptor naming the
    // depth plane, and an extent the surface does not
    // stand at.
    for (addr, width, height, row, base, selector, what) in [
        (0x4000, 8, 4, 32, 0x15, 2, "x8u24 selector 2"),
        (0x4000, 8, 4, 32, 0x0c, 0, "colour over depth"),
        (0x4010, 4, 4, 32, 0x15, 0, "window into depth"),
        (0x4000, 8, 4, 8, 0x00, 0, "stencil at depth"),
        (0x4000, 8, 2, 32, 0x15, 0, "extent mismatch"),
    ] {
        let chain = vec![
            writer(true),
            reader(addr, width, height, row, base, selector),
        ];
        let mut guest = GuestRecorder::open().expect("guest opens");
        let refused = guest
            .execute_chain(&chain, clear, 64)
            .expect_err("an unspellable plane descriptor refuses whole");
        assert!(
            matches!(
                refused,
                GuestError::Refused {
                    reason: IneligibleReason::Texture,
                    ..
                }
            ),
            "{what} refusal names the texture family: {refused:?}"
        );
    }
}

#[test]
fn a_mixed_descriptor_injects_the_plane_bytes_it_crosses() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let clear = [0.0, 0.0, 0.0, 1.0];

    // The colour writer paints 8x4 red and green at
    // 0x4000. The plane writer marks its left half at
    // depth 0.5 and stencil 255, the right half keeping
    // the cleared depth 1.0 and stencil 0, its planes
    // standing where the case names them. A descriptor
    // over the colour surface running one row into a
    // plane samples the colour rows whole and the plane
    // row's guest bytes in the last row, never the stale
    // yellow captured bytes: the depth row stands as the
    // f32 words themselves, the stencil row as its
    // packed bytes.
    let colour = || at_addr(scene(vec![eligible(textured_draw(2, 0.25, 0.75))]), 0x4000);
    let plane = |depth_addr: u32, stencil_addr: u32, zls: u32| {
        let mut strip = draw([1.0, 0.0, 0.0, 1.0]);
        strip.region_clip = vitars_platform::gpu::RegionClip {
            mode: vitars_platform::gpu::RegionClip::INSIDE,
            rect: [0, 0, 3, 3],
        };
        strip.gxp.as_mut().expect("gxp").stencil = [
            7 << 25,
            0,
            0,
            2,
            0xff,
            0xff,
            0xff,
            7 << 25,
            0,
            0,
            2,
            0xff,
            0xff,
            0xff,
        ];
        let mut writer = at_addr(scene(vec![strip]), 0x1000);
        writer.depth_addr = depth_addr;
        writer.stencil_addr = stencil_addr;
        writer.zls_control = zls;
        writer
    };
    // One reader at a constant v, naming the descriptor
    // row it samples whole.
    let reader = |width: u32, height: u32, row: u32, base: u32, v: f32| {
        let mut sample = eligible(textured_draw(2, 0.0625, 0.9375));
        let gxp = sample.gxp.as_mut().expect("gxp");
        let mut vertices = gxp.vertices.to_vec();
        for (corner, v) in [v, v, v, v].into_iter().enumerate() {
            let at = corner * 32 + 20;
            vertices[at..at + 4].copy_from_slice(&v.to_le_bytes());
        }
        gxp.vertices = vertices.into();
        let tex = &mut std::sync::Arc::make_mut(&mut gxp.textures)[0].tex;
        tex.data_addr = 0x4000;
        tex.width = width;
        tex.height = height;
        tex.row_bytes = row;
        tex.base_format = base;
        tex.swizzle = 0;
        tex.guest_bytes_unwritten = true;
        tex.rgba = Texels::ready([255, 255, 0, 255].repeat((width * height) as usize));
        at_addr(scene(vec![sample]), 0x8000)
    };
    let halves = |pixels: &[u8], left: [u8; 4], right: [u8; 4], what: &str| {
        for (x, texel) in pixels.chunks_exact(4).take(8).enumerate() {
            assert_eq!(texel, if x < 4 { left } else { right }, "{what} texel {x}");
        }
    };

    // A depth tail, stored and retained for the mixed
    // reader alone alike, and a tiled writer whose
    // origin segment alone injects the same row. The
    // colour row stands red and green; the plane row
    // stands the depth words byte for byte.
    for (zls, what) in [
        (0x0006_6000 | 0x4, "depth tail stored"),
        (0x0006_6000, "depth tail retained for the reader"),
        (0x0006_6000 | 0x0001_1000 | 0x4, "depth tail tiled origin"),
    ] {
        for (v, left, right, row_what) in [
            (0.5f32, [255, 0, 0, 255], [0, 255, 0, 255], "colour row"),
            (0.9, [0, 0, 0, 63], [0, 0, 128, 63], "plane row"),
        ] {
            let chain = vec![
                colour(),
                plane(0x4080, 0x5000, zls),
                reader(8, 5, 32, 0x0c, v),
            ];
            let mut guest = GuestRecorder::open().expect("guest opens");
            let mut renderer = GxmSceneRenderer::new(&device);
            let proven = drawn(proven_chain(&mut renderer, &device, &chain, clear, 64));
            let ours = guest
                .execute_chain(&chain, clear, 64)
                .unwrap_or_else(|why| panic!("{what} {row_what}: {why:?}"));
            assert_same_targets(&ours, &proven, what);
            halves(&ours[2].rgba, left, right, row_what);
        }
    }

    // A stencil tail: the last row stands the stencil
    // bytes packed four to a texel.
    {
        let chain = vec![
            colour(),
            plane(0x6000, 0x4080, 0x0006_6000 | 0x4),
            reader(8, 5, 32, 0x0c, 0.9),
        ];
        let mut guest = GuestRecorder::open().expect("guest opens");
        let mut renderer = GxmSceneRenderer::new(&device);
        let proven = drawn(proven_chain(&mut renderer, &device, &chain, clear, 64));
        let ours = guest
            .execute_chain(&chain, clear, 64)
            .expect("stencil tail chain");
        assert_same_targets(&ours, &proven, "stencil tail");
        let texels: Vec<[u8; 4]> = ours[2]
            .rgba
            .chunks_exact(4)
            .take(8)
            .map(|texel| texel.try_into().expect("texel"))
            .collect();
        assert_eq!(texels[0], [255, 255, 255, 255], "stencil bytes packed");
        assert_eq!(texels[1], [0, 0, 0, 0], "cleared stencil packed");
    }

    // A plane written over the colour surface's own
    // rows, retained for the reader alone: the exact
    // descriptor samples the plane bytes where the plane
    // wrote last and the colour where it never wrote,
    // never the surface whole and stale under the plane.
    for (v, left, right, what) in [
        (0.625f32, [0, 0, 0, 63], [0, 0, 128, 63], "overwritten row"),
        (
            0.875,
            [255, 0, 0, 255],
            [0, 255, 0, 255],
            "colour row below",
        ),
    ] {
        let chain = vec![
            colour(),
            plane(0x4040, 0x5000, 0x0006_6000),
            reader(8, 4, 32, 0x0c, v),
        ];
        let mut guest = GuestRecorder::open().expect("guest opens");
        let mut renderer = GxmSceneRenderer::new(&device);
        let proven = drawn(proven_chain(&mut renderer, &device, &chain, clear, 64));
        let ours = guest
            .execute_chain(&chain, clear, 64)
            .unwrap_or_else(|why| panic!("{what}: {why:?}"));
        assert_same_targets(&ours, &proven, what);
        halves(&ours[2].rgba, left, right, what);
    }

    // The same writers the other way round: the colour
    // pass writes last over the plane, so the exact
    // descriptor stands colour whole, as the proven
    // mixed plan injects nothing there.
    {
        let chain = vec![
            plane(0x4040, 0x5000, 0x0006_6000),
            colour(),
            reader(8, 4, 32, 0x0c, 0.625),
        ];
        let mut guest = GuestRecorder::open().expect("guest opens");
        let mut renderer = GxmSceneRenderer::new(&device);
        let proven = drawn(proven_chain(&mut renderer, &device, &chain, clear, 64));
        let ours = guest
            .execute_chain(&chain, clear, 64)
            .expect("colour written last chain");
        assert_same_targets(&ours, &proven, "colour written last");
        halves(
            &ours[2].rgba,
            [255, 0, 0, 255],
            [0, 255, 0, 255],
            "colour last",
        );
    }

    // A packed spelling over the mixed reconstruction
    // decodes the injected bytes with the colour rows:
    // X8U24 reads the depth word's top byte as its
    // stencil lane and the 24-bit depth under it.
    {
        let chain = vec![
            colour(),
            plane(0x4080, 0x5000, 0x0006_6000 | 0x4),
            reader(8, 5, 32, 0x15, 0.9),
        ];
        let mut guest = GuestRecorder::open().expect("guest opens");
        let mut renderer = GxmSceneRenderer::new(&device);
        let proven = drawn(proven_chain(&mut renderer, &device, &chain, clear, 64));
        let ours = guest
            .execute_chain(&chain, clear, 64)
            .expect("packed mixed chain");
        assert_same_targets(&ours, &proven, "packed mixed");
        halves(
            &ours[2].rgba,
            [63, 0, 0, 255],
            [63, 128, 0, 255],
            "x8u24 plane row",
        );
    }

    // A differing pitch walks diagonally into the plane:
    // the fourth row stands forty-eight bytes past the
    // third, inside the depth plane's first row.
    {
        let chain = vec![
            colour(),
            plane(0x4080, 0x5000, 0x0006_6000 | 0x4),
            reader(4, 4, 48, 0x0c, 0.875),
        ];
        let mut guest = GuestRecorder::open().expect("guest opens");
        let mut renderer = GxmSceneRenderer::new(&device);
        let proven = drawn(proven_chain(&mut renderer, &device, &chain, clear, 64));
        let ours = guest
            .execute_chain(&chain, clear, 64)
            .expect("differing-pitch mixed chain");
        assert_same_targets(&ours, &proven, "differing-pitch mixed");
        assert!(
            ours[2]
                .rgba
                .chunks_exact(4)
                .all(|texel| texel == [0, 0, 128, 63]),
            "the pitched row stands the plane's right half exact"
        );
    }

    // A multisampled plane writer spells no guest form
    // the injection reads: the crossing refuses whole
    // named, as the proven chain refuses it.
    {
        let mut msaa = plane(0x4080, 0x5000, 0x0006_6000 | 0x4);
        let target = msaa.target.as_mut().expect("target");
        target.multisample = 2;
        target.msaa_downscale = true;
        let chain = vec![colour(), msaa, reader(8, 5, 32, 0x0c, 0.9)];
        let mut guest = GuestRecorder::open().expect("guest opens");
        let refused = guest
            .execute_chain(&chain, clear, 64)
            .expect_err("a multisampled plane crossing refuses whole");
        assert!(
            matches!(
                refused,
                GuestError::Refused {
                    reason: IneligibleReason::Texture,
                    ..
                }
            ),
            "the refusal names the texture family: {refused:?}"
        );
    }
}

#[test]
fn a_self_window_samples_its_own_target() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    fn vp(draw: &mut GxmDraw, x: f32, y: f32, width: f32, height: f32) {
        let viewport = [
            x + width / 2.0,
            width / 2.0,
            y + height / 2.0,
            -height / 2.0,
            0.5,
            0.5,
        ];
        draw.viewport = viewport;
        draw.gxp.as_mut().expect("gxp").viewport = viewport;
    }
    fn reader(addr: u32, width: u32, height: u32, row: u32, base: u32) -> GxmDraw {
        let mut sample = eligible(textured_draw(2, 0.25, 0.75));
        let tex =
            &mut std::sync::Arc::make_mut(&mut sample.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = addr;
        tex.width = width;
        tex.height = height;
        tex.row_bytes = row;
        tex.base_format = base;
        tex.guest_bytes_unwritten = true;
        tex.rgba = Texels::ready([255, 255, 0, 255].repeat((width * height) as usize));
        sample
    }
    fn writer(colour: [f32; 4], x: f32, width: f32) -> GxmDraw {
        let mut draw = eligible(draw(colour));
        vp(&mut draw, x, 0.0, width, 4.0);
        draw
    }
    fn right(mut sample: GxmDraw) -> GxmDraw {
        vp(&mut sample, 4.0, 0.0, 4.0, 4.0);
        sample
    }
    let clear = [0.0, 0.0, 0.0, 1.0];
    // Every shape dual-runs whole against the proven
    // chain, target for target, on a fresh pair so no
    // retained surface answers for another shape.
    let run = |name: &str, chain: Vec<RenderScene>, clear: [f32; 4]| {
        let mut guest = GuestRecorder::open().expect("guest opens");
        let mut renderer = GxmSceneRenderer::new(&device);
        let proven = drawn(proven_chain(&mut renderer, &device, &chain, clear, 64));
        let ours = guest
            .execute_chain(&chain, clear, 64)
            .unwrap_or_else(|why| panic!("{name}: {why:?}"));
        assert_same_targets(&ours, &proven, name);
        ours
    };

    // The attachment as found: exact and window alike,
    // under the reader or beside it, the fractional
    // clear quantised whole and the stale yellow never
    // painting; a packed spelling decodes the clear's
    // bytes as the descriptor reads them.
    let targets = run(
        "exact start clear",
        vec![at_addr(scene(vec![reader(0x1000, 8, 4, 32, 0x0c)]), 0x1000)],
        [0.5, 0.25, 0.0, 0.5],
    );
    assert!(
        targets[0]
            .rgba
            .chunks_exact(4)
            .all(|texel| texel == [128, 64, 0, 128]),
        "exact window reads the clear"
    );
    run(
        "window start beside reader",
        vec![at_addr(
            scene(vec![right(reader(0x1000, 4, 2, 32, 0x0c))]),
            0x1000,
        )],
        clear,
    );
    run(
        "packed start clear",
        vec![at_addr(scene(vec![reader(0x1000, 8, 4, 32, 0x0f)]), 0x1000)],
        [0.5, 0.25, 0.0, 0.5],
    );

    // Live: the earlier draw wrote the window and the
    // reader beside it samples what it left, exact,
    // offset and in every four-byte spelling, routed
    // lanes and packed decodes alike; under its own
    // pixels the same reader reads the scene start.
    let targets = run(
        "live window",
        vec![at_addr(
            scene(vec![
                writer([1.0, 0.0, 0.0, 1.0], 0.0, 4.0),
                right(reader(0x1000, 4, 2, 32, 0x0c)),
            ]),
            0x1000,
        )],
        clear,
    );
    assert_eq!(
        &targets[0].rgba[28..32],
        [255, 0, 0, 255],
        "live red sampled"
    );
    let mut under = reader(0x1000, 4, 2, 32, 0x0c);
    vp(&mut under, 0.0, 0.0, 4.0, 4.0);
    let targets = run(
        "start under written",
        vec![at_addr(
            scene(vec![writer([1.0, 0.0, 0.0, 1.0], 0.0, 4.0), under]),
            0x1000,
        )],
        clear,
    );
    assert_eq!(
        &targets[0].rgba[0..4],
        [0, 0, 0, 255],
        "start clear sampled"
    );
    let mut offset = reader(0x1000 + 32 + 16, 4, 2, 32, 0x0c);
    vp(&mut offset, 0.0, 0.0, 4.0, 4.0);
    run(
        "offset window",
        vec![at_addr(
            scene(vec![writer([0.0, 1.0, 0.0, 1.0], 4.0, 4.0), offset]),
            0x1000,
        )],
        clear,
    );
    for base in [0x14u32, 0x16, 0x0e, 0x0f, 0x15, 0x17] {
        run(
            &format!("live base {base:#x}"),
            vec![at_addr(
                scene(vec![
                    writer([1.0, 0.0, 0.0, 1.0], 0.0, 4.0),
                    right(reader(0x1000, 4, 2, 32, base)),
                ]),
                0x1000,
            )],
            clear,
        );
    }
    let mut routed = right(reader(0x1000, 4, 2, 32, 0x0c));
    std::sync::Arc::make_mut(&mut routed.gxp.as_mut().expect("gxp").textures)[0]
        .tex
        .swizzle = 1 << 12;
    run(
        "live routed selector",
        vec![at_addr(
            scene(vec![writer([1.0, 0.0, 0.0, 1.0], 0.0, 4.0), routed]),
            0x1000,
        )],
        clear,
    );
    let mut linear = right(reader(0x1000, 4, 2, 32, 0x0c));
    {
        let tex =
            &mut std::sync::Arc::make_mut(&mut linear.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.min_filter_linear = true;
        tex.mag_filter_linear = true;
    }
    run(
        "live linear",
        vec![at_addr(
            scene(vec![writer([1.0, 0.0, 0.0, 1.0], 0.0, 4.0), linear]),
            0x1000,
        )],
        clear,
    );

    // Refill: each reader samples the attachment its
    // own predecessors left, the second reader the
    // green the first never saw.
    let mut first = reader(0x1000, 4, 2, 32, 0x0c);
    vp(&mut first, 4.0, 0.0, 4.0, 2.0);
    let mut second = reader(0x1000, 4, 2, 32, 0x0c);
    vp(&mut second, 4.0, 2.0, 4.0, 2.0);
    let targets = run(
        "refill twice",
        vec![at_addr(
            scene(vec![
                writer([1.0, 0.0, 0.0, 1.0], 0.0, 4.0),
                first,
                writer([0.0, 1.0, 0.0, 1.0], 0.0, 4.0),
                second,
            ]),
            0x1000,
        )],
        clear,
    );
    assert_eq!(
        &targets[0].rgba[28..32],
        [255, 0, 0, 255],
        "first refill red"
    );
    assert_eq!(
        &targets[0].rgba[(2 * 8 + 7) * 4..(2 * 8 + 7) * 4 + 4],
        [0, 255, 0, 255],
        "second refill green"
    );

    // An earlier pass's answer stands where this pass
    // neither wrote the window nor reads under it, and
    // the own attachment wins where it did either: live
    // over the earlier red, the loaded red at the start
    // under the reader.
    let earlier = || at_addr(scene(vec![eligible(draw([1.0, 0.0, 0.0, 1.0]))]), 0x1000);
    run(
        "earlier answer stands",
        vec![
            earlier(),
            at_addr(
                scene(vec![
                    writer([0.0, 0.0, 1.0, 1.0], 4.0, 4.0),
                    right(reader(0x1000, 4, 2, 32, 0x0c)),
                ]),
                0x1000,
            ),
        ],
        clear,
    );
    run(
        "written wins over earlier",
        vec![
            earlier(),
            at_addr(
                scene(vec![
                    writer([0.0, 1.0, 0.0, 1.0], 0.0, 4.0),
                    right(reader(0x1000, 4, 2, 32, 0x0c)),
                ]),
                0x1000,
            ),
        ],
        clear,
    );
    let mut under = reader(0x1000, 4, 2, 32, 0x0c);
    vp(&mut under, 0.0, 0.0, 4.0, 4.0);
    run(
        "under reads loaded start",
        vec![
            earlier(),
            at_addr(
                scene(vec![writer([0.0, 1.0, 0.0, 1.0], 0.0, 4.0), under]),
                0x1000,
            ),
        ],
        clear,
    );

    // Mixed precedence: a plane crossing the window's
    // rows answers where the own attachment does not
    // win, and the live or start attachment wins whole
    // where it does, the plane bytes never injecting
    // over it.
    let colour = || at_addr(scene(vec![eligible(textured_draw(2, 0.25, 0.75))]), 0x4000);
    let plane = || {
        let mut strip = draw([1.0, 0.0, 0.0, 1.0]);
        strip.region_clip = vitars_platform::gpu::RegionClip {
            mode: vitars_platform::gpu::RegionClip::INSIDE,
            rect: [0, 0, 3, 3],
        };
        strip.gxp.as_mut().expect("gxp").stencil = [
            7 << 25,
            0,
            0,
            2,
            0xff,
            0xff,
            0xff,
            7 << 25,
            0,
            0,
            2,
            0xff,
            0xff,
            0xff,
        ];
        let mut writer = at_addr(scene(vec![strip]), 0x1000);
        writer.depth_addr = 0x4020;
        writer.stencil_addr = 0x5000;
        writer.zls_control = 0x0006_6000;
        writer
    };
    run(
        "mixed earlier stands",
        vec![
            colour(),
            plane(),
            at_addr(
                scene(vec![
                    writer([0.0, 0.0, 1.0, 1.0], 4.0, 4.0),
                    right(reader(0x4000, 4, 2, 32, 0x0c)),
                ]),
                0x4000,
            ),
        ],
        clear,
    );
    run(
        "live wins over mixed",
        vec![
            colour(),
            plane(),
            at_addr(
                scene(vec![
                    writer([0.0, 1.0, 0.0, 1.0], 0.0, 4.0),
                    right(reader(0x4000, 4, 2, 32, 0x0c)),
                ]),
                0x4000,
            ),
        ],
        clear,
    );
    let mut under = reader(0x4000, 4, 2, 32, 0x0c);
    vp(&mut under, 0.0, 0.0, 4.0, 4.0);
    run(
        "start wins over mixed",
        vec![
            colour(),
            plane(),
            at_addr(
                scene(vec![writer([0.0, 1.0, 0.0, 1.0], 0.0, 4.0), under]),
                0x4000,
            ),
        ],
        clear,
    );

    // A destination reader beside the live reader, in
    // either order: the in-place read and the split
    // refill stand in one pass whole.
    let dest = |x: f32, y: f32, width: f32, height: f32| {
        let mut over = eligible(draw([0.0, 1.0, 0.0, 0.0]));
        over.gxp.as_mut().expect("gxp").fprog = dest_fragment().into();
        vp(&mut over, x, y, width, height);
        over
    };
    let mut sample = reader(0x1000, 4, 2, 32, 0x0c);
    vp(&mut sample, 4.0, 0.0, 4.0, 2.0);
    run(
        "live then destination",
        vec![at_addr(
            scene(vec![
                writer([1.0, 0.0, 0.0, 1.0], 0.0, 4.0),
                sample,
                dest(4.0, 2.0, 4.0, 2.0),
            ]),
            0x1000,
        )],
        clear,
    );
    run(
        "destination then live",
        vec![at_addr(
            scene(vec![
                writer([1.0, 0.0, 0.0, 1.0], 0.0, 4.0),
                dest(0.0, 0.0, 4.0, 4.0),
                right(reader(0x1000, 4, 2, 32, 0x0c)),
            ]),
            0x1000,
        )],
        clear,
    );

    // The vertex stage samples the live window the
    // same way, its fetch reading the refill.
    let mut vertex = right(reader(0x1000, 4, 2, 32, 0x0c));
    {
        let gxp = vertex.gxp.as_mut().expect("gxp");
        gxp.vprog = sampler_vertex_program().into();
        gxp.fprog = colour_fragment().into();
        gxp.vertex_textures = gxp.textures.clone();
        gxp.textures = std::sync::Arc::from([]);
    }
    run(
        "vertex live window",
        vec![at_addr(
            scene(vec![writer([1.0, 0.0, 0.0, 1.0], 0.0, 4.0), vertex]),
            0x1000,
        )],
        clear,
    );

    // A descriptor naming the pass's own depth plane
    // stands no self window: the captured bytes paint,
    // as the proven chain leaves them.
    let mut depth_own = at_addr(
        scene(vec![
            eligible(draw([0.0, 1.0, 0.0, 1.0])),
            reader(0x4000, 8, 4, 32, 0x15),
        ]),
        0x1000,
    );
    depth_own.depth_addr = 0x4000;
    depth_own.zls_control = 0x0126_6000 | 0x4;
    run("own depth plane captured", vec![depth_own], clear);

    // The single-scene entry serves the same window:
    // live beside the writer, the start under it.
    {
        for (name, sample) in [
            ("single live", right(reader(0x1000, 4, 2, 32, 0x0c))),
            ("single start", reader(0x1000, 4, 2, 32, 0x0c)),
        ] {
            let mut guest = GuestRecorder::open().expect("guest opens");
            let mut renderer = GxmSceneRenderer::new(&device);
            let shape = at_addr(
                scene(vec![writer([1.0, 0.0, 0.0, 1.0], 0.0, 4.0), sample]),
                0x1000,
            );
            let proven = match renderer
                .draw_scene(&device, &shape, clear)
                .expect("proven single")
            {
                crate::vulkan::GxmSceneOutcome::Drawn(pixels) => pixels,
                crate::vulkan::GxmSceneOutcome::Ineligible(reason) => {
                    panic!("{name} proven refused: {}", reason.as_str())
                }
            };
            let ours = guest.execute_scene(&shape, clear).expect(name);
            assert_eq!(ours, proven, "{name} pixels");
        }
    }

    // Shapes no window spells refuse whole named on
    // both: a differing pitch, another texel width, a
    // multisampled target, a rectangle crossing the
    // edge or standing past it, and a texel split.
    let mut msaa = at_addr(
        scene(vec![
            writer([1.0, 0.0, 0.0, 1.0], 0.0, 4.0),
            right(reader(0x1000, 4, 2, 32, 0x0c)),
        ]),
        0x1000,
    );
    {
        let target = msaa.target.as_mut().expect("target");
        target.multisample = 2;
        target.msaa_downscale = true;
    }
    let refusals: Vec<(&str, RenderScene)> = vec![
        (
            "differing pitch",
            at_addr(
                scene(vec![
                    writer([1.0, 0.0, 0.0, 1.0], 0.0, 4.0),
                    right(reader(0x1000, 4, 2, 16, 0x0c)),
                ]),
                0x1000,
            ),
        ),
        (
            "another texel width",
            at_addr(
                scene(vec![
                    writer([1.0, 0.0, 0.0, 1.0], 0.0, 4.0),
                    right(reader(0x1000, 4, 2, 32, 0x09)),
                ]),
                0x1000,
            ),
        ),
        ("multisampled target", msaa),
        (
            "crossing the edge",
            at_addr(
                scene(vec![
                    writer([1.0, 0.0, 0.0, 1.0], 0.0, 4.0),
                    right(reader(0x1000 + 24, 4, 2, 32, 0x0c)),
                ]),
                0x1000,
            ),
        ),
        (
            "grace row past the target",
            at_addr(
                scene(vec![
                    writer([1.0, 0.0, 0.0, 1.0], 0.0, 4.0),
                    right(reader(0x1000, 8, 5, 32, 0x0c)),
                ]),
                0x1000,
            ),
        ),
        (
            "split texel",
            at_addr(
                scene(vec![
                    writer([1.0, 0.0, 0.0, 1.0], 0.0, 4.0),
                    right(reader(0x1000 + 2, 4, 2, 32, 0x0c)),
                ]),
                0x1000,
            ),
        ),
    ];
    for (name, shape) in refusals {
        let chain = vec![shape];
        let mut renderer = GxmSceneRenderer::new(&device);
        assert_eq!(
            proven_chain(&mut renderer, &device, &chain, clear, 64),
            GxmChainOutcome::Ineligible(IneligibleReason::Texture),
            "{name} proven refuses"
        );
        let mut guest = GuestRecorder::open().expect("guest opens");
        assert!(
            matches!(
                guest.execute_chain(&chain, clear, 64),
                Err(GuestError::Refused { detail, .. })
                    if detail == "texture samples the scene's own target"
            ),
            "{name} refounded refuses named"
        );
    }

    // An earlier pass writing the same bytes answers
    // only the exact window: the same unspellable
    // shapes refuse whole named beside the writer
    // however whole the earlier red under them stands,
    // in either stage, as the proven chain refuses
    // them. The exact window beside the writer draws
    // the earlier red whole above.
    let mut msaa_earlier = at_addr(
        scene(vec![
            writer([0.0, 0.0, 1.0, 1.0], 4.0, 4.0),
            right(reader(0x1000, 4, 2, 32, 0x0c)),
        ]),
        0x1000,
    );
    {
        let target = msaa_earlier.target.as_mut().expect("target");
        target.multisample = 2;
        target.msaa_downscale = true;
    }
    let mut vertex_pitch = right(reader(0x1000, 4, 2, 16, 0x0c));
    {
        let gxp = vertex_pitch.gxp.as_mut().expect("gxp");
        gxp.vprog = sampler_vertex_program().into();
        gxp.fprog = colour_fragment().into();
        gxp.vertex_textures = gxp.textures.clone();
        gxp.textures = std::sync::Arc::from([]);
    }
    let beside = |sample: GxmDraw| {
        vec![
            earlier(),
            at_addr(
                scene(vec![writer([0.0, 0.0, 1.0, 1.0], 4.0, 4.0), sample]),
                0x1000,
            ),
        ]
    };
    for (name, chain) in [
        (
            "differing pitch earlier",
            beside(right(reader(0x1000, 4, 2, 16, 0x0c))),
        ),
        (
            "wide pitch earlier",
            beside(right(reader(0x1000, 4, 2, 48, 0x0c))),
        ),
        (
            "another texel width earlier",
            beside(right(reader(0x1000, 8, 2, 32, 0x09))),
        ),
        ("multisampled earlier", vec![earlier(), msaa_earlier]),
        (
            "crossing the edge earlier",
            beside(right(reader(0x1000 + 24, 4, 2, 32, 0x0c))),
        ),
        (
            "grace row earlier",
            beside(right(reader(0x1000, 8, 5, 32, 0x0c))),
        ),
        (
            "split texel earlier",
            beside(right(reader(0x1000 + 2, 4, 2, 32, 0x0c))),
        ),
        ("vertex differing pitch earlier", beside(vertex_pitch)),
    ] {
        let mut renderer = GxmSceneRenderer::new(&device);
        assert_eq!(
            proven_chain(&mut renderer, &device, &chain, clear, 64),
            GxmChainOutcome::Ineligible(IneligibleReason::Texture),
            "{name} proven refuses"
        );
        let mut guest = GuestRecorder::open().expect("guest opens");
        assert!(
            matches!(
                guest.execute_chain(&chain, clear, 64),
                Err(GuestError::Refused { detail, .. })
                    if detail == "texture samples the scene's own target"
            ),
            "{name} refounded refuses named"
        );
    }
}

#[test]
fn a_sampled_overlay_past_the_crop_cap_paints_in_guest_bytes() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let clear = [0.0, 0.0, 0.0, 1.0];

    // A reader naming a descriptor over retained colour
    // at `addr`, its tight rows walking `row_bytes` a
    // row, stale yellow captured bytes behind it.
    let reader = |addr: u32, width: u32, height: u32, row_bytes: u32, base: u32| {
        let mut sample = eligible(textured_draw(2, 0.0, 1.0));
        let gxp = sample.gxp.as_mut().expect("gxp");
        let mut vertices = gxp.vertices.to_vec();
        for (corner, v) in [0.0f32, 0.0, 1.0, 1.0].into_iter().enumerate() {
            let at = corner * 32 + 20;
            vertices[at..at + 4].copy_from_slice(&v.to_le_bytes());
        }
        gxp.vertices = vertices.into();
        let tex = &mut std::sync::Arc::make_mut(&mut gxp.textures)[0].tex;
        tex.data_addr = addr;
        tex.width = width;
        tex.height = height;
        tex.row_bytes = row_bytes;
        tex.base_format = base;
        tex.guest_bytes_unwritten = true;
        tex.rgba = Texels::ready([255, 255, 0, 255].repeat((width * height) as usize));
        sample
    };
    let sized = |mut shape: RenderScene, width: u32, height: u32| {
        let target = shape.target.as_mut().expect("target");
        target.width = width;
        target.height = height;
        target.stride_px = width;
        for draw in &mut shape.draws {
            let viewport = [
                width as f32 / 2.0,
                width as f32 / 2.0,
                height as f32 / 2.0,
                -(height as f32) / 2.0,
                0.5,
                0.5,
            ];
            draw.viewport = viewport;
            draw.gxp.as_mut().expect("gxp").viewport = viewport;
        }
        shape
    };
    let compare = |chain: &[RenderScene], cap: u32, what: &str| {
        let mut renderer = GxmSceneRenderer::new(&device);
        let proven = drawn(proven_chain(&mut renderer, &device, chain, clear, cap));
        let mut guest = GuestRecorder::open().expect("guest opens");
        let ours = guest
            .execute_chain(chain, clear, cap)
            .unwrap_or_else(|why| panic!("{what} refounded refused {why:?}"));
        assert_same_targets(&ours, &proven, what);
        ours
    };

    // The diagonal sampled overlay past the crop cap:
    // a 40x40 descriptor at a 41-texel pitch over the
    // 40x40 red-and-green writer walks each row a texel
    // further through it, some eighty rectangles where
    // the cap carries 64, its last row standing in the
    // grace past the surface's end.
    let writer = sized(
        at_addr(scene(vec![eligible(textured_draw(2, 0.25, 0.75))]), 0x4000),
        40,
        40,
    );
    let chain = vec![
        writer.clone(),
        sized(
            at_addr(scene(vec![reader(0x4000, 40, 40, 164, 0x0c)]), 0x80000),
            40,
            40,
        ),
    ];
    let ours = compare(&chain, 4096, "diagonal sampled overlay past crop cap");
    assert!(
        ours[1]
            .rgba
            .chunks_exact(4)
            .all(|texel| texel != [255, 255, 0, 255]),
        "stale yellow never paints"
    );

    // The same diagonal under a narrow conversion
    // spelling: eighty U16 texels a row stand in the
    // same guest bytes the routed descriptor read.
    let chain = vec![
        writer,
        sized(
            at_addr(scene(vec![reader(0x4000, 80, 40, 164, 0x09)]), 0x80000),
            40,
            40,
        ),
    ];
    compare(&chain, 4096, "diagonal narrow conversion past crop cap");

    // A narrow descriptor row splitting a word: five
    // U16 texels stand ten bytes a row, so each row
    // starts two bytes further into a word than the
    // last and no texel crop spells the meeting
    // segments whole.
    let writers = || {
        vec![at_addr(
            scene(vec![eligible(textured_draw(2, 0.25, 0.75))]),
            0x4000,
        )]
    };
    let mut chain = writers();
    chain.push(at_addr(scene(vec![reader(0x4000, 5, 4, 10, 0x09)]), 0x8000));
    compare(&chain, 64, "narrow row splitting a word");

    // A routed descriptor at a pitch splitting a word:
    // eight texels a row walking thirty-four bytes.
    let mut chain = writers();
    chain.push(at_addr(scene(vec![reader(0x4000, 8, 4, 34, 0x0c)]), 0x8000));
    compare(&chain, 64, "routed pitch splitting a word");

    // A routed descriptor two bytes into the surface.
    let mut chain = writers();
    chain.push(at_addr(scene(vec![reader(0x4002, 8, 4, 32, 0x0c)]), 0x8000));
    compare(&chain, 64, "routed descriptor splitting a word");

    // Two surfaces under a word-splitting pitch stand
    // in record order: the later blue overwrites the
    // red and green where its rows stand.
    let mut lower = at_addr(scene(vec![eligible(draw([0.0, 0.0, 1.0, 1.0]))]), 0x4040);
    lower.target.as_mut().expect("target").height = 2;
    let chain = vec![
        at_addr(scene(vec![eligible(textured_draw(2, 0.25, 0.75))]), 0x4000),
        lower,
        at_addr(scene(vec![reader(0x4000, 8, 4, 34, 0x0c)]), 0x8000),
    ];
    compare(&chain, 64, "two surfaces under a splitting pitch");

    // A narrower U8 row stands in guest bytes alike.
    let mut chain = writers();
    chain.push(at_addr(scene(vec![reader(0x4000, 9, 4, 9, 0x00)]), 0x8000));
    compare(&chain, 64, "narrow u8 row splitting a word");
    // A conversion two bytes into a word and a routed
    // descriptor one byte in stand byte-shifted alike.
    let mut chain = writers();
    chain.push(at_addr(scene(vec![reader(0x4002, 8, 4, 32, 0x0f)]), 0x8000));
    compare(&chain, 64, "conversion splitting a word");
    let mut chain = writers();
    chain.push(at_addr(scene(vec![reader(0x4001, 8, 4, 32, 0x0c)]), 0x8000));
    compare(&chain, 64, "routed descriptor one byte in");

    // An exact surface under a later neighbour, read
    // diagonally past the crop cap, copies out in
    // guest bytes in record order rather than binding
    // the stale whole.
    let mut neighbour = sized(
        at_addr(
            scene(vec![eligible(draw([0.0, 0.0, 1.0, 1.0]))]),
            0x4000 + 1640,
        ),
        20,
        20,
    );
    neighbour.target.as_mut().expect("target").stride_px = 40;
    let chain = vec![
        sized(
            at_addr(scene(vec![eligible(textured_draw(2, 0.25, 0.75))]), 0x4000),
            40,
            40,
        ),
        neighbour,
        sized(
            at_addr(scene(vec![reader(0x4000, 40, 40, 164, 0x0c)]), 0x80000),
            40,
            40,
        ),
    ];
    compare(&chain, 4096, "exact surface under a neighbour diagonally");

    // Gamma, a linear filter and mip chains stand
    // over the byte overlay as over the crops: gamma
    // reads the diagonal through the sRGB spelling,
    // the guest's own levels stand below the routed
    // reconstruction, and a packed conversion's chain
    // generates from its decode.
    fn tex_of(draw: &mut GxmDraw) -> &mut vitars_platform::gpu::GxmTexture {
        &mut std::sync::Arc::make_mut(&mut draw.gxp.as_mut().expect("gxp").textures)[0].tex
    }
    let diagonal_writer = || {
        sized(
            at_addr(scene(vec![eligible(textured_draw(2, 0.25, 0.75))]), 0x4000),
            40,
            40,
        )
    };
    let mut gamma = reader(0x4000, 40, 40, 164, 0x0c);
    tex_of(&mut gamma).gamma = true;
    tex_of(&mut gamma).min_filter_linear = true;
    tex_of(&mut gamma).mag_filter_linear = true;
    compare(
        &[
            diagonal_writer(),
            sized(at_addr(scene(vec![gamma]), 0x80000), 40, 40),
        ],
        4096,
        "gamma linear diagonal past crop cap",
    );
    let mut guest_mips = reader(0x4000, 40, 40, 164, 0x0c);
    {
        let tex = tex_of(&mut guest_mips);
        tex.levels = 3;
        tex.mip_filter = 1;
        tex.min_filter_linear = true;
        tex.mag_filter_linear = true;
        tex.lod_min = 2;
        let mips = [9, 99, 199, 255].repeat(500);
        tex.guest_mips = Some(vitars_platform::gpu::GuestMips {
            levels: 3,
            bytes: mips.len(),
            texels: Texels::ready(mips),
        });
    }
    compare(
        &[
            diagonal_writer(),
            sized(at_addr(scene(vec![guest_mips]), 0x80000), 40, 40),
        ],
        4096,
        "guest mip diagonal past crop cap",
    );
    let mut generated = reader(0x4000, 40, 40, 164, 0x0f);
    {
        let tex = tex_of(&mut generated);
        tex.levels = 3;
        tex.mip_filter = 1;
        tex.min_filter_linear = true;
        tex.mag_filter_linear = true;
        tex.lod_min = 2;
    }
    compare(
        &[
            diagonal_writer(),
            sized(at_addr(scene(vec![generated]), 0x80000), 40, 40),
        ],
        4096,
        "generated mip conversion past crop cap",
    );

    // A plane tail crossing under a word-splitting
    // pitch refuses whole under Texture on both,
    // where no crop spells the colour part: the colour
    // base stands at 0x4000, the plane writer's depth
    // rows begin in its tail at 0x4080, and the
    // descriptor's rows walk thirty-four bytes into
    // them.
    let mut strip = draw([1.0, 0.0, 0.0, 1.0]);
    strip.region_clip = vitars_platform::gpu::RegionClip {
        mode: vitars_platform::gpu::RegionClip::INSIDE,
        rect: [0, 0, 3, 3],
    };
    strip.gxp.as_mut().expect("gxp").stencil = [
        7 << 25,
        0,
        0,
        2,
        0xff,
        0xff,
        0xff,
        7 << 25,
        0,
        0,
        2,
        0xff,
        0xff,
        0xff,
    ];
    let mut plane = at_addr(scene(vec![strip]), 0x1000);
    plane.depth_addr = 0x4080;
    plane.stencil_addr = 0x5000;
    plane.zls_control = 0x0006_6000 | 0x4;
    plane.depth_clear = 1.0;
    let chain = vec![
        at_addr(scene(vec![eligible(draw([0.0, 1.0, 0.0, 1.0]))]), 0x4000),
        plane,
        at_addr(scene(vec![reader(0x4000, 8, 5, 34, 0x0c)]), 0x8000),
    ];
    let mut renderer = GxmSceneRenderer::new(&device);
    assert_eq!(
        proven_chain(&mut renderer, &device, &chain, clear, 64),
        GxmChainOutcome::Ineligible(IneligibleReason::Texture),
        "plane tail over a splitting pitch proven refuses"
    );
    let mut guest = GuestRecorder::open().expect("guest opens");
    assert!(
        matches!(
            guest.execute_chain(&chain, clear, 64),
            Err(GuestError::Refused {
                reason: IneligibleReason::Texture,
                ..
            })
        ),
        "plane tail over a splitting pitch refounded refuses under Texture"
    );

    // Past the grace the overlay refuses whole on both:
    // the diagonal descriptor four rows taller names
    // bytes no surface and no grace row holds.
    let writer = sized(
        at_addr(scene(vec![eligible(textured_draw(2, 0.25, 0.75))]), 0x4000),
        40,
        40,
    );
    let chain = vec![
        writer,
        sized(
            at_addr(scene(vec![reader(0x4000, 40, 44, 164, 0x0c)]), 0x80000),
            40,
            40,
        ),
    ];
    let mut renderer = GxmSceneRenderer::new(&device);
    assert_eq!(
        proven_chain(&mut renderer, &device, &chain, clear, 4096),
        GxmChainOutcome::Ineligible(IneligibleReason::Texture),
        "past grace proven refuses"
    );
    let mut guest = GuestRecorder::open().expect("guest opens");
    assert!(
        guest.execute_chain(&chain, clear, 4096).is_err(),
        "past grace refounded refuses"
    );
}

#[test]
fn depth_only_passes_draw_store_sample_and_refuse_exact() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let clear = [0.25, 0.5, 0.75, 0.5];
    let colour = |addr: u32, rgba: [f32; 4]| at_addr(scene(vec![eligible(draw(rgba))]), addr);
    let depth_only = |draws: Vec<GxmDraw>, bits: u32| {
        let mut shape = scene(draws);
        shape.target = None;
        shape.depth_addr = 0x4000;
        shape.stencil_addr = 0x5000;
        shape.depth_extent = Some((8, 4));
        shape.depth_clear = 0.25;
        shape.zls_control = 0x0006_6000 | bits;
        shape
    };
    let marking = || {
        let mut mark = draw([1.0, 0.0, 0.0, 1.0]);
        mark.region_clip = vitars_platform::gpu::RegionClip {
            mode: vitars_platform::gpu::RegionClip::INSIDE,
            rect: [0, 0, 3, 3],
        };
        mark
    };
    let skipping = || {
        let mut skip = eligible(draw([0.0, 1.0, 0.0, 1.0]));
        skip.gxp.as_mut().expect("gxp").index_count = 0;
        skip
    };
    let plane_reader = || {
        let mut sample = eligible(textured_draw(2, 0.0625, 0.9375));
        let tex =
            &mut std::sync::Arc::make_mut(&mut sample.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = 0x4000;
        tex.width = 8;
        tex.height = 4;
        tex.row_bytes = 32;
        tex.base_format = 0x15;
        tex.swizzle = 0;
        tex.guest_bytes_unwritten = true;
        tex.rgba = Texels::ready([255, 255, 0, 255].repeat(32));
        at_addr(scene(vec![sample]), 0x8000)
    };

    // A single depth-only scene draws its depth work and
    // hands back no colour bytes, empty, all-skip and
    // drawn alike.
    for (what, shape) in [
        ("empty", depth_only(vec![], 0x6)),
        ("all skip", depth_only(vec![skipping()], 0x6)),
        ("drawn", depth_only(vec![marking()], 0x6)),
    ] {
        let mut guest = GuestRecorder::open().expect("guest opens");
        let bytes = guest
            .execute_scene(&shape, clear)
            .unwrap_or_else(|why| panic!("{what} depth-only single: {why:?}"));
        assert!(bytes.is_empty(), "{what} depth-only bytes");
    }

    // In a chain the depth-only pass creates no colour
    // target. Its writeback rides the presented target,
    // in scene order, whether it stands before, between
    // or after the colour passes; where nothing stores
    // or samples its plane it skips exact.
    for (what, chain, targets, writebacks) in [
        (
            "store between",
            vec![
                colour(0x1000, [1.0, 0.0, 0.0, 1.0]),
                depth_only(vec![marking()], 0x4),
                colour(0x8000, [0.0, 0.0, 1.0, 1.0]),
            ],
            2,
            1,
        ),
        (
            "no store between",
            vec![
                colour(0x1000, [1.0, 0.0, 0.0, 1.0]),
                depth_only(vec![marking()], 0),
                colour(0x8000, [0.0, 0.0, 1.0, 1.0]),
            ],
            2,
            0,
        ),
        (
            "all skip store",
            vec![
                depth_only(vec![skipping()], 0x4),
                colour(0x8000, [0.0, 0.0, 1.0, 1.0]),
            ],
            1,
            1,
        ),
        (
            "trailing store",
            vec![
                colour(0x1000, [1.0, 0.0, 0.0, 1.0]),
                depth_only(vec![marking()], 0x4),
            ],
            1,
            1,
        ),
        (
            "empty exact sample",
            vec![depth_only(vec![], 0), plane_reader()],
            1,
            0,
        ),
        (
            "drawn exact sample",
            vec![depth_only(vec![marking()], 0), plane_reader()],
            1,
            0,
        ),
        (
            "all skip exact sample",
            vec![depth_only(vec![skipping()], 0), plane_reader()],
            1,
            0,
        ),
        (
            "load and store between",
            vec![
                colour(0x1000, [1.0, 0.0, 0.0, 1.0]),
                depth_only(vec![marking()], 0x6),
                colour(0x8000, [0.0, 0.0, 1.0, 1.0]),
            ],
            2,
            1,
        ),
    ] {
        let mut guest = GuestRecorder::open().expect("guest opens");
        let mut renderer = GxmSceneRenderer::new(&device);
        let proven = drawn(proven_chain(&mut renderer, &device, &chain, clear, 64));
        let ours = guest
            .execute_chain(&chain, clear, 64)
            .unwrap_or_else(|why| panic!("{what}: {why:?}"));
        assert_same_targets(&ours, &proven, what);
        assert_eq!(ours.len(), targets, "{what} colour targets");
        assert_eq!(
            ours.iter()
                .map(|target| target.depth_writeback.len())
                .sum::<usize>(),
            writebacks,
            "{what} depth writebacks"
        );
        if writebacks > 0 {
            assert_eq!(
                ours.last().expect("presented").depth_writeback.len(),
                1,
                "{what} writeback rides presented target"
            );
        }
    }

    // A depth-only chain with no presented colour pass,
    // and a trailing depth-only pass storing nothing,
    // refuse ChainShape whole on both chains.
    for (what, chain) in [
        ("depth only alone", vec![depth_only(vec![marking()], 0x4)]),
        (
            "trailing no store",
            vec![
                colour(0x1000, [1.0, 0.0, 0.0, 1.0]),
                depth_only(vec![marking()], 0),
            ],
        ),
    ] {
        let mut renderer = GxmSceneRenderer::new(&device);
        assert_eq!(
            proven_chain(&mut renderer, &device, &chain, clear, 64),
            GxmChainOutcome::Ineligible(IneligibleReason::ChainShape),
            "{what} proven"
        );
        let mut guest = GuestRecorder::open().expect("guest opens");
        assert!(
            matches!(
                guest.execute_chain(&chain, clear, 64),
                Err(GuestError::Refused {
                    reason: IneligibleReason::ChainShape,
                    ..
                })
            ),
            "{what} refounded"
        );
    }

    // The blend equation is judged before the pass
    // discards it. A pure destination reader draws
    // fragment-elided, its read landing nowhere; one
    // whose fragment can discard refuses whole.
    let mut dest = eligible(draw([0.0, 1.0, 0.0, 0.0]));
    dest.gxp.as_mut().expect("gxp").fprog = dest_fragment().into();
    let chain = vec![
        colour(0x1000, [1.0, 0.0, 0.0, 1.0]),
        depth_only(vec![dest], 0x4),
    ];
    let mut guest = GuestRecorder::open().expect("guest opens");
    let mut renderer = GxmSceneRenderer::new(&device);
    let proven = drawn(proven_chain(&mut renderer, &device, &chain, clear, 64));
    let ours = guest
        .execute_chain(&chain, clear, 64)
        .expect("pure destination reader elides");
    assert_same_targets(&ours, &proven, "pure destination reader");
    let mut bad_blend = eligible(draw([1.0, 0.0, 0.0, 1.0]));
    bad_blend.gxp.as_mut().expect("gxp").blend_state = [15, 9, 0, 0, 0, 0, 0];
    let mut dest_kill = eligible(draw([0.0, 1.0, 0.0, 0.0]));
    dest_kill.gxp.as_mut().expect("gxp").fprog = dest_kill_fragment().into();
    for (what, shape, reason) in [
        (
            "bad blend",
            depth_only(vec![bad_blend], 0x4),
            IneligibleReason::BlendState,
        ),
        (
            "destination reader with discard",
            depth_only(vec![dest_kill], 0x4),
            IneligibleReason::DestinationBlend,
        ),
    ] {
        let chain = vec![colour(0x1000, [1.0, 0.0, 0.0, 1.0]), shape];
        let mut renderer = GxmSceneRenderer::new(&device);
        assert_eq!(
            proven_chain(&mut renderer, &device, &chain, clear, 64),
            GxmChainOutcome::Ineligible(reason),
            "{what} proven"
        );
        let mut guest = GuestRecorder::open().expect("guest opens");
        assert!(
            matches!(
                guest.execute_chain(&chain, clear, 64),
                Err(GuestError::Refused { reason: got, .. }) if got == reason
            ),
            "{what} refounded"
        );
    }
}

#[test]
fn non_plain_targets_draw_present_compose_and_sample() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let clear = [0.25, 0.5, 0.75, 0.5];
    let shaped = |addr: u32, format: u32, gamma: bool, draws: Vec<GxmDraw>| {
        let mut shape = at_addr(scene(draws), addr);
        let target = shape.target.as_mut().expect("target");
        target.format = format;
        target.gamma = gamma;
        shape
    };
    let run = |what: &str, chain: &[RenderScene], cap: u32| {
        let mut guest = GuestRecorder::open().expect("guest opens");
        let mut renderer = GxmSceneRenderer::new(&device);
        let proven = drawn(proven_chain(&mut renderer, &device, chain, clear, cap));
        let ours = guest
            .execute_chain(chain, clear, cap)
            .unwrap_or_else(|why| panic!("{what}: {why:?}"));
        assert_same_targets(&ours, &proven, what);
        (guest, ours)
    };

    // Every colour kind draws solid, blended and empty
    // exact against the proven chain, at its own
    // readback width: byte kinds four bytes a texel,
    // float and raw64 eight.
    for (what, format, gamma, bytes) in [
        ("gamma", 0, true, 128),
        ("packed", 0x3000_0000, false, 128),
        ("gamma packed", 0x3000_0000, true, 128),
        ("alpha single", 0x8090_0000, false, 128),
        ("u8", 0x8080_0000, false, 128),
        ("unknown", 0x2000_0000, false, 128),
        ("f11", 0x2100_0000, false, 256),
        ("se5", 0x3100_0000, false, 256),
        ("f16", 0xF000_0000, false, 256),
        ("raw64", 0x0100_0000, false, 256),
        ("raw64 gamma", 0x0100_0000, true, 256),
    ] {
        for (shape, draws) in [
            ("solid", vec![eligible(draw(clear))]),
            ("blend", vec![blended([1.0, 0.0, 0.0, 0.5])]),
        ] {
            let chain = vec![shaped(0x1000, format, gamma, draws)];
            let (_, ours) = run(&format!("{what} {shape}"), &chain, 64);
            assert_eq!(ours[0].rgba.len(), bytes, "{what} {shape} readback");
            assert!(ours[0].final_image.is_none(), "{what} {shape} small final");
        }
        // An empty single scene returns its clear whole:
        // gamma decoded so the stored bytes spell the
        // clear, raw64 zero, float at half width with
        // the alpha lane whole where none is stored.
        let mut guest = GuestRecorder::open().expect("guest opens");
        let empty = guest
            .execute_scene(&shaped(0x1000, format, gamma, Vec::new()), clear)
            .unwrap_or_else(|why| panic!("{what} empty: {why:?}"));
        assert_eq!(empty.len(), bytes, "{what} empty readback");
        let first: &[u8] = if format == 0xF000_0000 {
            &[0, 52, 0, 56, 0, 58, 0, 56]
        } else if bytes == 256 && format != 0x0100_0000 {
            &[0, 52, 0, 56, 0, 58, 0, 60]
        } else if format == 0x0100_0000 {
            &[0; 8]
        } else if gamma {
            &[64, 127, 191, 128]
        } else {
            &[64, 128, 191, 128]
        };
        assert_eq!(&empty[..first.len()], first, "{what} empty clear");
    }

    // A presentable non-plain final presents in place;
    // raw64 keeps its bytes and hands back no image.
    for (what, format, gamma, first) in [
        ("gamma final", 0, true, Some([137, 188, 224, 255])),
        (
            "packed final",
            0x3000_0000,
            false,
            Some([64, 128, 191, 255]),
        ),
        (
            "alpha final",
            0x8090_0000,
            false,
            Some([128, 128, 191, 255]),
        ),
        ("float final", 0x2100_0000, false, Some([64, 128, 191, 255])),
        ("raw64 final", 0x0100_0000, false, None),
    ] {
        let chain = vec![shaped(0x1000, format, gamma, vec![eligible(draw(clear))])];
        let (mut guest, ours) = run(what, &chain, 0);
        match first {
            Some(first) => {
                assert!(ours[0].rgba.is_empty(), "{what} bytes dropped");
                let presented = final_pixels(&mut guest, &ours[0]);
                assert_eq!(&presented[..4], &first, "{what} presented texel");
            }
            None => {
                assert_eq!(ours[0].rgba.len(), 256, "{what} bytes kept");
                assert!(ours[0].final_image.is_none(), "{what} no final image");
            }
        }
    }

    // Exact compose loads the retained picture of the
    // same kind; a same-extent reformat clears or loads
    // its own identity and never seeds from the earlier
    // kind's bytes.
    for (what, first, second) in [
        (
            "gamma compose",
            shaped(0x1000, 0, true, vec![eligible(draw([1.0, 0.0, 0.0, 1.0]))]),
            shaped(0x1000, 0, true, vec![blended([0.0, 0.0, 1.0, 0.5])]),
        ),
        (
            "packed compose",
            shaped(
                0x1000,
                0x3000_0000,
                false,
                vec![eligible(draw([1.0, 0.0, 0.0, 1.0]))],
            ),
            shaped(
                0x1000,
                0x3000_0000,
                false,
                vec![blended([0.0, 0.0, 1.0, 0.5])],
            ),
        ),
        (
            "float compose",
            shaped(
                0x1000,
                0x2100_0000,
                false,
                vec![eligible(draw([2.0, 0.0, 0.0, 1.0]))],
            ),
            shaped(
                0x1000,
                0x2100_0000,
                false,
                vec![blended([0.0, 0.0, 1.0, 0.5])],
            ),
        ),
        (
            "raw64 compose",
            shaped(
                0x1000,
                0x0100_0000,
                false,
                vec![eligible(draw([1.0, 0.0, 0.0, 1.0]))],
            ),
            shaped(
                0x1000,
                0x0100_0000,
                false,
                vec![eligible(draw([0.0, 0.0, 1.0, 0.5]))],
            ),
        ),
        (
            "gamma to plain reformat",
            shaped(0x1000, 0, true, vec![eligible(draw([1.0, 0.0, 0.0, 1.0]))]),
            shaped(0x1000, 0, false, vec![blended([0.0, 0.0, 1.0, 0.5])]),
        ),
        (
            "plain to gamma reformat",
            shaped(0x1000, 0, false, vec![eligible(draw([1.0, 0.0, 0.0, 1.0]))]),
            shaped(0x1000, 0, true, vec![blended([0.0, 0.0, 1.0, 0.5])]),
        ),
        (
            "packed to plain reformat",
            shaped(
                0x1000,
                0x3000_0000,
                false,
                vec![eligible(draw([1.0, 0.0, 0.0, 1.0]))],
            ),
            shaped(0x1000, 0, false, vec![blended([0.0, 0.0, 1.0, 0.5])]),
        ),
    ] {
        run(what, &[first, second], 64);
    }

    // An exact sample binds the retained byte picture
    // through the descriptor's own spelling: gamma
    // bytes read plain, gamma bytes decoded, and plain
    // bytes decoded as gamma.
    let reader = |gamma: bool| {
        let mut sample = eligible(textured_draw(2, 0.25, 0.75));
        let tex =
            &mut std::sync::Arc::make_mut(&mut sample.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = 0x4000;
        tex.width = 8;
        tex.height = 4;
        tex.row_bytes = 32;
        tex.base_format = 0x0c;
        tex.gamma = gamma;
        tex.guest_bytes_unwritten = true;
        tex.rgba = Texels::ready([9, 9, 9, 255].repeat(32));
        at_addr(scene(vec![sample]), 0x8000)
    };
    for (what, writer, gamma) in [
        (
            "gamma writer plain sample",
            shaped(0x4000, 0, true, vec![eligible(draw(clear))]),
            false,
        ),
        (
            "gamma writer gamma sample",
            shaped(0x4000, 0, true, vec![eligible(draw(clear))]),
            true,
        ),
        (
            "plain writer gamma sample",
            shaped(0x4000, 0, false, vec![eligible(draw(clear))]),
            true,
        ),
    ] {
        run(what, &[writer, reader(gamma)], 64);
    }

    // A destination reader stands on every kind: in
    // place where the gate allows, by copy where raw
    // words name no input spelling.
    for (what, format, gamma) in [
        ("gamma destination", 0, true),
        ("float destination", 0x2100_0000, false),
        ("raw64 destination", 0x0100_0000, false),
    ] {
        let mut dest = eligible(draw([0.0, 1.0, 0.0, 0.0]));
        dest.gxp.as_mut().expect("gxp").fprog = dest_fragment().into();
        run(what, &[shaped(0x1000, format, gamma, vec![dest])], 64);
    }

    // Multisample counts judge by kind on this device:
    // gamma and float downscale draw or refuse
    // TargetMsaa exactly as the proven chain judges
    // the framebuffer count, and raw64 rasterises
    // single-sample whatever mode it names.
    for (what, format, gamma) in [("gamma msaa", 0, true), ("float msaa", 0x2100_0000, false)] {
        let mut shape = shaped(0x1000, format, gamma, vec![eligible(draw(clear))]);
        let target = shape.target.as_mut().expect("target");
        target.multisample = 2;
        target.msaa_downscale = true;
        let chain = vec![shape];
        let mut renderer = GxmSceneRenderer::new(&device);
        let proven = proven_chain(&mut renderer, &device, &chain, clear, 64);
        let mut guest = GuestRecorder::open().expect("guest opens");
        match proven {
            GxmChainOutcome::Drawn(proven) => {
                let ours = guest
                    .execute_chain(&chain, clear, 64)
                    .unwrap_or_else(|why| panic!("{what}: {why:?}"));
                assert_same_targets(&ours, &proven, what);
            }
            GxmChainOutcome::Ineligible(reason) => {
                assert_eq!(reason, IneligibleReason::TargetMsaa, "{what} proven");
                assert!(
                    matches!(
                        guest.execute_chain(&chain, clear, 64),
                        Err(GuestError::Refused {
                            reason: IneligibleReason::TargetMsaa,
                            ..
                        })
                    ),
                    "{what} refounded"
                );
            }
        }
    }
    let mut raw = shaped(0x1000, 0x0100_0000, false, vec![eligible(draw(clear))]);
    {
        let target = raw.target.as_mut().expect("target");
        target.multisample = 1;
        target.msaa_downscale = false;
        target.stride_px = 16;
    }
    let (_, ours) = run("raw64 multisample mode", &[raw], 64);
    assert!(!ours[0].raw_msaa, "raw64 stores no sample grid");
    assert_eq!(ours[0].rgba.len(), 256, "raw64 single-sample bytes");
}

/// Non-plain retained interactions whole: the overlay
/// seed into and out of packed, float, raw, alpha and
/// single-lane pictures, exact and overlay samples over
/// them in their own and foreign spellings, self
/// windows of a non-plain target, memory-window fills
/// from and into them, and mixed plane injections over
/// a non-plain colour reconstruction - each drawn
/// pixel for pixel as the proven chain draws it, each
/// refusal under its family.
#[test]
fn non_plain_retained_interactions() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let clear = [0.25, 0.5, 0.75, 0.5];
    let shaped = |addr: u32, format: u32, gamma: bool, draws: Vec<GxmDraw>| {
        let mut shape = at_addr(scene(draws), addr);
        let target = shape.target.as_mut().expect("target");
        target.format = format;
        target.gamma = gamma;
        shape
    };
    // Every shape against the proven chain whole:
    // drawn shapes pixel for pixel, refused shapes
    // under the same refusal family.
    let report = |what: &str, chain: &[RenderScene]| {
        let mut renderer = GxmSceneRenderer::new(&device);
        let proven = proven_chain(&mut renderer, &device, chain, clear, 4096);
        let mut guest = GuestRecorder::open().expect("guest opens");
        let ours = guest.execute_chain(chain, clear, 4096);
        match (proven, ours) {
            (GxmChainOutcome::Drawn(proven), Ok(ours)) => {
                assert_same_targets(&ours, &proven, what);
            }
            (GxmChainOutcome::Ineligible(reason), Err(why)) => {
                let GuestError::Refused { reason: ours, .. } = why else {
                    panic!("{what}: ours refused {why:?}, proven {}", reason.as_str());
                };
                assert_eq!(ours, reason, "{what} refusal family");
            }
            (GxmChainOutcome::Drawn(_), Err(why)) => {
                panic!("{what}: proven drawn, ours refused {why:?}");
            }
            (GxmChainOutcome::Ineligible(reason), Ok(_)) => {
                panic!("{what}: proven refused {}, ours drawn", reason.as_str());
            }
        }
    };
    // Seed: earlier writer, later overlapping target offset
    // by 16 bytes, blended so the seed shows.
    for (what, first_fmt, second_fmt) in [
        ("seed plain->packed", 0u32, 0x3000_0000u32),
        ("seed packed->plain", 0x3000_0000, 0),
        ("seed packed->packed", 0x3000_0000, 0x3000_0000),
        ("seed plain->float", 0, 0x2100_0000),
        ("seed float->plain", 0x2100_0000, 0),
        ("seed float->float", 0x2100_0000, 0x2100_0000),
        ("seed plain->raw64", 0, 0x0100_0000),
        ("seed raw64->plain", 0x0100_0000, 0),
        ("seed raw64->raw64", 0x0100_0000, 0x0100_0000),
        ("seed packed->float", 0x3000_0000, 0x2100_0000),
        ("seed float->packed", 0x2100_0000, 0x3000_0000),
        ("seed alpha->plain", 0x8090_0000, 0),
        ("seed plain->alpha", 0, 0x8090_0000),
        ("seed u8->plain", 0x8080_0000, 0),
        ("seed plain->u8", 0, 0x8080_0000),
        ("seed f16->plain", 0xF000_0000, 0),
        ("seed plain->f16", 0, 0xF000_0000),
    ] {
        let chain = vec![
            shaped(
                0x1000,
                first_fmt,
                false,
                vec![eligible(draw([1.0, 0.0, 0.0, 1.0]))],
            ),
            shaped(
                0x1010,
                second_fmt,
                false,
                vec![blended([0.0, 0.0, 1.0, 0.5])],
            ),
        ];
        report(what, &chain);
    }
    // Exact / overlay sample over a non-plain writer.
    let reader = |addr: u32, base: u32, width: u32, row_bytes: u32, seam_float: bool| {
        let mut sample = eligible(textured_draw(2, 0.25, 0.75));
        let tex =
            &mut std::sync::Arc::make_mut(&mut sample.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = addr;
        tex.width = width;
        tex.height = 4;
        tex.row_bytes = row_bytes;
        tex.base_format = base;
        tex.guest_bytes_unwritten = true;
        if seam_float {
            tex.texel = vitars_platform::gpu::TexelSeam::Rgba16Float;
            tex.rgba = Texels::ready(vec![0u8; (width * 4 * 8) as usize]);
        } else {
            tex.rgba = Texels::ready([9, 9, 9, 255].repeat((width * 4) as usize));
        }
        at_addr(scene(vec![sample]), 0x8000)
    };
    for (what, fmt, base, width, row, seam) in [
        (
            "sample packed exact own",
            0x3000_0000u32,
            0x05u32,
            8u32,
            16u32,
            false,
        ),
        ("sample packed as rgba8", 0x3000_0000, 0x0c, 4, 16, false),
        (
            "sample packed window rgba8",
            0x3000_0000,
            0x0c,
            8,
            32,
            false,
        ),
        ("sample float exact own", 0x2100_0000, 0x1a, 8, 32, false),
        ("sample float exact seam", 0x2100_0000, 0x1a, 8, 32, true),
        ("sample float as rgba8", 0x2100_0000, 0x0c, 8, 32, false),
        ("sample raw64 exact own", 0x0100_0000, 0x1b, 8, 64, true),
        ("sample raw64 as rgba8", 0x0100_0000, 0x0c, 8, 32, false),
        ("sample raw64 wide rgba8", 0x0100_0000, 0x0c, 16, 64, false),
        ("sample alpha exact own", 0x8090_0000, 0x00, 8, 8, false),
        ("sample u8 exact own", 0x8080_0000, 0x00, 8, 8, false),
        ("sample f16 exact own", 0xF000_0000, 0x0b, 8, 16, false),
    ] {
        let chain = vec![
            shaped(0x4000, fmt, false, vec![eligible(draw(clear))]),
            reader(0x4000, base, width, row, seam),
        ];
        report(what, &chain);
    }
    // Overlay sample: descriptor offset into the writer.
    for (what, fmt, base, width, row) in [
        (
            "overlay packed offset",
            0x3000_0000u32,
            0x05u32,
            4u32,
            16u32,
        ),
        ("overlay float offset", 0x2100_0000, 0x1a, 4, 32),
        ("overlay raw64 offset", 0x0100_0000, 0x0c, 8, 64),
    ] {
        let chain = vec![
            shaped(0x4000, fmt, false, vec![eligible(draw(clear))]),
            reader(0x4010, base, width, row, false),
        ];
        report(what, &chain);
    }
    let shaped = |addr: u32, format: u32, draws: Vec<GxmDraw>| shaped(addr, format, false, draws);
    // Self window: writer left half, reader right half
    // sampling the whole own target descriptor.
    let vp = |draw: &mut GxmDraw, x: f32, width: f32| {
        let viewport = [x + width / 2.0, width / 2.0, 2.0, -2.0, 0.5, 0.5];
        draw.viewport = viewport;
        draw.gxp.as_mut().expect("gxp").viewport = viewport;
    };
    for (what, format, base, row) in [
        ("self packed own", 0x3000_0000u32, 0x05u32, 16u32),
        ("self packed rgba8", 0x3000_0000, 0x0c, 32),
        ("self float own", 0x2100_0000, 0x1a, 32),
        ("self float rgba8", 0x2100_0000, 0x0c, 32),
        ("self raw64 own", 0x0100_0000, 0x1b, 64),
        ("self raw64 rgba8", 0x0100_0000, 0x0c, 32),
        ("self alpha own", 0x8090_0000, 0x00, 8),
        ("self u8 own", 0x8080_0000, 0x00, 8),
    ] {
        let mut writer = eligible(draw([1.0, 0.0, 0.0, 1.0]));
        vp(&mut writer, 0.0, 4.0);
        let mut sample = eligible(textured_draw(2, 0.25, 0.75));
        {
            let tex =
                &mut std::sync::Arc::make_mut(&mut sample.gxp.as_mut().expect("gxp").textures)[0]
                    .tex;
            tex.data_addr = 0x1000;
            tex.width = 8;
            tex.height = 4;
            tex.row_bytes = row;
            tex.base_format = base;
            tex.guest_bytes_unwritten = true;
            tex.rgba = Texels::ready([9, 9, 9, 255].repeat(32));
        }
        vp(&mut sample, 4.0, 4.0);
        report(what, &[shaped(0x1000, format, vec![writer, sample])]);
    }
    // Memory window fill over a retained non-plain surface,
    // and over a plain surface into a non-plain target.
    for (what, writer_fmt, reader_fmt) in [
        ("winfill packed source", 0x3000_0000u32, 0u32),
        ("winfill float source", 0x2100_0000, 0),
        ("winfill raw64 source", 0x0100_0000, 0),
        ("winfill alpha source", 0x8090_0000, 0),
        ("winfill plain into packed", 0, 0x3000_0000),
        ("winfill plain into float", 0, 0x2100_0000),
        ("winfill plain into raw64", 0, 0x0100_0000),
    ] {
        let mut reader = eligible(draw([1.0, 0.0, 0.0, 1.0]));
        {
            let gxp = reader.gxp.as_mut().expect("gxp");
            gxp.fprog = crate::vulkan::oracle_fixtures::mem_fragment_program().into();
            gxp.frag_mem_windows = vec![(0x4000, vec![0u8; 64].into())];
        }
        let chain = vec![
            shaped(
                0x4000,
                writer_fmt,
                vec![eligible(draw([0.0, 1.0, 0.0, 1.0]))],
            ),
            shaped(0x8000, reader_fmt, vec![reader]),
        ];
        report(what, &chain);
    }
    // Mixed: non-plain colour writer, depth tail, reader
    // descriptor crossing into the plane.
    for (what, format, width, row, base) in [
        ("mixed packed colour", 0x3000_0000u32, 8u32, 16u32, 0x05u32),
        ("mixed packed rgba8", 0x3000_0000, 4, 16, 0x0c),
        ("mixed float colour", 0x2100_0000, 8, 32, 0x1a),
        ("mixed float rgba8", 0x2100_0000, 8, 32, 0x0c),
        ("mixed raw64 rgba8", 0x0100_0000, 16, 64, 0x0c),
    ] {
        let colour = shaped(0x4000, format, vec![eligible(draw([1.0, 0.0, 0.0, 1.0]))]);
        let mut plane = at_addr(scene(vec![draw([0.0, 0.0, 1.0, 1.0])]), 0x1000);
        let tail = 0x4000 + row * 4;
        plane.depth_addr = tail;
        plane.stencil_addr = 0x5000;
        plane.zls_control = 0x0006_6000 | 0x4;
        let mut sample = eligible(textured_draw(2, 0.25, 0.75));
        {
            let tex =
                &mut std::sync::Arc::make_mut(&mut sample.gxp.as_mut().expect("gxp").textures)[0]
                    .tex;
            tex.data_addr = 0x4000;
            tex.width = width;
            tex.height = 5;
            tex.row_bytes = row;
            tex.base_format = base;
            tex.guest_bytes_unwritten = true;
            tex.rgba = Texels::ready([9, 9, 9, 255].repeat((width * 5) as usize));
        }
        let chain = vec![colour, plane, at_addr(scene(vec![sample]), 0x8000)];
        report(what, &chain);
    }
}

/// A descriptor texel wider than the retained surface's
/// own: the proven chain materialises the surface on
/// the CPU and reconstructs the descriptor's guest
/// bytes from it, so an eight-byte descriptor over a
/// plain, packed, float or alpha picture draws exact,
/// each base format through its own seam. A wrong seam
/// refuses under the proven family whole, and a raw64
/// seed over a plain writer stands as the proven chain
/// does.
#[test]
fn wider_descriptor_reconstructs_retained_bytes() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let clear = [0.0, 0.0, 0.0, 1.0];
    let report = |what: &str, chain: &[RenderScene]| {
        let mut renderer = GxmSceneRenderer::new(&device);
        let proven = proven_chain(&mut renderer, &device, chain, clear, 64);
        let mut guest = GuestRecorder::open().expect("guest opens");
        let ours = guest.execute_chain(chain, clear, 64);
        match (proven, ours) {
            (GxmChainOutcome::Drawn(proven), Ok(ours)) => {
                assert_same_targets(&ours, &proven, what);
            }
            (GxmChainOutcome::Ineligible(reason), Err(why)) => {
                let GuestError::Refused { reason: ours, .. } = why else {
                    panic!("{what}: ours refused {why:?}, proven {}", reason.as_str());
                };
                assert_eq!(ours, reason, "{what} refusal family");
            }
            (GxmChainOutcome::Drawn(_), Err(why)) => {
                panic!("{what}: proven drawn, ours refused {why:?}");
            }
            (GxmChainOutcome::Ineligible(reason), Ok(_)) => {
                panic!("{what}: proven refused {}, ours drawn", reason.as_str());
            }
        }
    };
    let writer = |format: u32| {
        let mut shape = at_addr(
            scene(vec![eligible(draw([0.25, 0.5, 0.75, 1.0]))]),
            0x4000,
        );
        shape.target.as_mut().expect("target").format = format;
        shape
    };
    let reader = |base: u32, seam: vitars_platform::gpu::TexelSeam, width: u32| {
        let mut sample = eligible(textured_draw(2, 0.125, 0.125));
        let tex =
            &mut std::sync::Arc::make_mut(&mut sample.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = 0x4000;
        tex.width = width;
        tex.height = 4;
        tex.row_bytes = width * 8;
        tex.base_format = base;
        tex.texel = seam;
        tex.guest_bytes_unwritten = true;
        tex.rgba = Texels::ready(vec![9u8; width as usize * 4 * seam.bytes_per_texel()]);
        at_addr(scene(vec![sample]), 0x8000)
    };
    use vitars_platform::gpu::TexelSeam;
    for (what, format, base, seam, width) in [
        ("plain under f16f16f16f16", 0, 0x1b, TexelSeam::Rgba16Float, 4),
        ("plain under u16x4", 0, 0x1c, TexelSeam::Rgba8, 4),
        ("plain under s16x4", 0, 0x1d, TexelSeam::Rgba16Float, 4),
        ("plain under f32f32", 0, 0x1e, TexelSeam::Rg32Float, 4),
        ("plain under u32x2", 0, 0x1f, TexelSeam::Rgba8, 4),
        ("packed under u16x4", 0x3000_0000, 0x1c, TexelSeam::Rgba8, 2),
        ("float under u16x4", 0x2100_0000, 0x1c, TexelSeam::Rgba8, 4),
        ("alpha under u16x4", 0x8090_0000, 0x1c, TexelSeam::Rgba8, 1),
    ] {
        report(what, &[writer(format), reader(base, seam, width)]);
    }
    // The seam the descriptor does not declare refuses
    // whole under the proven family, never decoding the
    // reconstructed bytes through the wrong lanes.
    report(
        "f16f16f16f16 through the byte seam",
        &[writer(0), reader(0x1b, TexelSeam::Rgba8, 4)],
    );
    report(
        "f32f32 through the byte seam",
        &[writer(0), reader(0x1e, TexelSeam::Rgba8, 4)],
    );
    // A raw64 seed over a plain writer: the seed
    // descriptor's texel is eight bytes over the
    // writer's four, the same wider reconstruction.
    let mut seed = at_addr(scene(vec![eligible(draw([0.0, 0.0, 1.0, 0.5]))]), 0x4000);
    {
        let target = seed.target.as_mut().expect("target");
        target.width = 4;
        target.height = 4;
        target.stride_px = 4;
        target.format = 0x0100_0000;
    }
    report("raw64 seed over plain writer", &[writer(0), seed]);
}

/// A raw multisample final by kind and stride: the
/// proven chain hands back the resolved picture bytes
/// whole - byte kinds four bytes a texel, float eight
/// with the alpha lane whole where none is stored -
/// and never a final image. A byte-kind grid may
/// present in place instead only where its resolved
/// pixels stand exact against those bytes, gamma
/// included; a float grid keeps its resolved bytes.
/// A stride past the stored grid width draws whole,
/// and a wide-stride grid still samples and composes
/// exact in the passes after it. A single raw scene
/// returns the same resolved bytes.
#[test]
fn raw_final_resolves_exact_by_kind_and_stride() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let clear = [0.0, 0.0, 0.0, 1.0];
    let edge = || {
        let mut shape = eligible(draw([1.0, 0.0, 0.0, 1.0]));
        shape.gxp.as_mut().expect("gxp").vertices = vertices_at(
            [[-1.0, -1.0, 0.0, 1.0], [0.13, -1.0, 0.0, 1.0], [-1.0, 1.0, 0.0, 1.0]],
            [1.0, 0.0, 0.0, 1.0],
        )
        .into();
        shape
    };
    let raw = |format: u32, gamma: bool, stride: u32, draws: Vec<GxmDraw>| {
        let mut shape = at_addr(scene(draws), 0x4000);
        let target = shape.target.as_mut().expect("target");
        target.multisample = 2;
        target.msaa_downscale = false;
        target.stride_px = stride;
        target.format = format;
        target.gamma = gamma;
        shape
    };
    for (what, format, gamma, stride) in [
        ("raw plain tight", 0, false, 16),
        ("raw plain wide stride", 0, false, 32),
        ("raw gamma tight", 0, true, 16),
        ("raw gamma wide stride", 0, true, 32),
        ("raw packed tight", 0x3000_0000, false, 16),
        ("raw packed wide stride", 0x3000_0000, false, 32),
        ("raw alpha tight", 0x8090_0000, false, 16),
        ("raw alpha wide stride", 0x8090_0000, false, 32),
        ("raw u8 tight", 0x8080_0000, false, 16),
        ("raw float tight", 0x2100_0000, false, 16),
        ("raw float wide stride", 0x2100_0000, false, 32),
    ] {
        let chain = vec![raw(format, gamma, stride, vec![edge()])];
        let mut renderer = GxmSceneRenderer::new(&device);
        let proven = drawn(proven_chain(&mut renderer, &device, &chain, clear, 64));
        let mut guest = GuestRecorder::open().expect("guest opens");
        let ours = guest
            .execute_chain(&chain, clear, 64)
            .unwrap_or_else(|why| panic!("{what}: {why:?}"));
        assert_eq!(ours.len(), 1, "{what} target count");
        assert!(ours[0].raw_msaa, "{what} raw grid stands");
        assert_eq!(ours[0].stride_px, stride, "{what} stride named");
        match ours[0].final_image {
            Some(_) => {
                assert!(ours[0].rgba.is_empty(), "{what} bytes dropped");
                let presented = final_pixels(&mut guest, &ours[0]);
                assert_eq!(
                    presented.as_slice(),
                    &*proven[0].rgba,
                    "{what} presented pixels exact"
                );
            }
            None => {
                assert_eq!(
                    ours[0].rgba.as_slice(),
                    &*proven[0].rgba,
                    "{what} resolved bytes exact"
                );
            }
        }
    }
    // A wide-stride grid samples exact at its stored
    // extent and composes over itself in the next pass.
    let mut sample = eligible(textured_draw(2, 0.25, 0.75));
    {
        let tex =
            &mut std::sync::Arc::make_mut(&mut sample.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = 0x4000;
        tex.width = 16;
        tex.height = 8;
        tex.row_bytes = 128;
        tex.base_format = 0x0c;
        tex.guest_bytes_unwritten = true;
        tex.rgba = Texels::ready([9, 9, 9, 255].repeat(16 * 8));
    }
    for (what, chain) in [
        (
            "wide raw grid sampled exact",
            vec![
                raw(0, false, 32, vec![edge()]),
                at_addr(scene(vec![sample]), 0x8000),
            ],
        ),
        (
            "wide raw grid composes",
            vec![
                raw(0, false, 32, vec![edge()]),
                raw(0, false, 32, vec![blended([0.0, 0.0, 1.0, 0.5])]),
            ],
        ),
    ] {
        let mut renderer = GxmSceneRenderer::new(&device);
        let proven = proven_chain(&mut renderer, &device, &chain, clear, 64);
        let mut guest = GuestRecorder::open().expect("guest opens");
        let ours = guest.execute_chain(&chain, clear, 64);
        match (proven, ours) {
            (GxmChainOutcome::Drawn(proven), Ok(ours)) => {
                assert_same_targets(&ours, &proven, what);
            }
            (GxmChainOutcome::Ineligible(reason), Err(why)) => {
                let GuestError::Refused { reason: ours, .. } = why else {
                    panic!("{what}: ours refused {why:?}, proven {}", reason.as_str());
                };
                assert_eq!(ours, reason, "{what} refusal family");
            }
            (GxmChainOutcome::Drawn(_), Err(why)) => {
                panic!("{what}: proven drawn, ours refused {why:?}");
            }
            (GxmChainOutcome::Ineligible(reason), Ok(_)) => {
                panic!("{what}: proven refused {}, ours drawn", reason.as_str());
            }
        }
    }
    // A single raw scene returns the resolved picture
    // bytes whole, gamma and float included.
    for (what, format, gamma, stride) in [
        ("single raw plain wide", 0, false, 32),
        ("single raw gamma", 0, true, 16),
        ("single raw float", 0x2100_0000, false, 16),
    ] {
        let shape = raw(format, gamma, stride, vec![edge()]);
        let mut renderer = GxmSceneRenderer::new(&device);
        let proven = match renderer
            .draw_scene(&device, &shape, clear)
            .expect("proven scene")
        {
            crate::vulkan::GxmSceneOutcome::Drawn(bytes) => bytes,
            crate::vulkan::GxmSceneOutcome::Ineligible(reason) => {
                panic!("{what}: proven refused {}", reason.as_str())
            }
        };
        let mut guest = GuestRecorder::open().expect("guest opens");
        let ours = guest
            .execute_scene(&shape, clear)
            .unwrap_or_else(|why| panic!("{what}: {why:?}"));
        assert_eq!(ours, proven, "{what} resolved bytes exact");
    }
}

#[test]
fn resolved_and_raw_msaa_passes_stand_their_own_pipelines() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let clear = [0.0, 0.0, 0.0, 1.0];
    // One draw whole in both spellings: a resolved
    // multisample pass carries a resolve attachment
    // and a raw pass carries none, so the passes are
    // not pipeline-compatible and one cached pipeline
    // cannot serve both, whichever records first.
    let shape = |addr: u32, downscale: bool| {
        let mut shape = at_addr(scene(vec![eligible(draw([1.0, 0.0, 0.0, 1.0]))]), addr);
        let target = shape.target.as_mut().expect("target");
        target.multisample = 2;
        target.msaa_downscale = downscale;
        shape
    };
    for (what, chain) in [
        (
            "resolved then raw",
            vec![shape(0x4000, true), shape(0x8000, false)],
        ),
        (
            "raw then resolved",
            vec![shape(0x4000, false), shape(0x8000, true)],
        ),
    ] {
        let mut renderer = GxmSceneRenderer::new(&device);
        let proven = drawn(proven_chain(&mut renderer, &device, &chain, clear, 64));
        let mut guest = GuestRecorder::open().expect("guest opens");
        let ours = guest
            .execute_chain(&chain, clear, 64)
            .unwrap_or_else(|why| panic!("{what}: {why:?}"));
        assert_same_targets(&ours, &proven, what);
        assert_eq!(
            guest.guest_pipelines_cached(),
            2,
            "{what}: each pass spelling stands its own pipeline"
        );
        assert!(
            guest.summary().contains("resolve_draws=1"),
            "{what}: the summary names the resolved draw"
        );
    }
}

#[test]
fn internal_resolution_and_surface_stats_read_back_whole() {
    use crate::vulkan::oracle_fixtures::{dest_fragment, flip_knob, knob_write_lock};
    let _knob = knob_write_lock();
    let Some(device) = open_device() else { return };
    let clear = [0.0, 0.0, 0.0, 1.0];
    let edge = |colour: [f32; 4]| {
        let mut shape = eligible(draw(colour));
        shape.gxp.as_mut().expect("gxp").vertices = vertices_at(
            [
                [-1.0, -1.0, 0.0, 1.0],
                [0.13, -1.0, 0.0, 1.0],
                [-1.0, 1.0, 0.0, 1.0],
            ],
            colour,
        )
        .into();
        shape
    };
    let run = |name: &str, chain: &[RenderScene], cap: u32| {
        let mut renderer = GxmSceneRenderer::new(&device);
        let proven = match proven_chain(&mut renderer, &device, chain, clear, cap) {
            GxmChainOutcome::Drawn(targets) => targets,
            GxmChainOutcome::Ineligible(reason) => {
                panic!("{name}: proven refused {}", reason.as_str())
            }
        };
        let mut guest = GuestRecorder::open().expect("guest opens");
        let ours = guest
            .execute_chain(chain, clear, cap)
            .unwrap_or_else(|why| panic!("{name}: {why:?}"));
        assert_same_targets(&ours, &proven, name);
        ours
    };
    let _scale = flip_knob("VITARS_INTERNAL_RESOLUTION", "2", "1");
    // The diagonal final at no writeback cap: the scaled
    // pass hands back its box-resolved bytes and no final
    // image, where the native pass presents in place.
    let ours = run(
        "scaled diagonal",
        &[at_addr(scene(vec![edge([1.0, 0.0, 0.0, 1.0])]), 0x1000)],
        0,
    );
    assert!(
        ours[0].final_image.is_none(),
        "scaled final crosses by bytes"
    );
    assert_eq!(ours[0].rgba.len(), 8 * 4 * 4, "guest extent bytes");
    assert!(
        ours[0]
            .rgba
            .chunks_exact(4)
            .any(|texel| texel[0] > 0 && texel[0] < 255),
        "box resolve spells intermediate texels"
    );
    // Gamma averages in linear space whole.
    let mut gamma = at_addr(scene(vec![edge([1.0, 1.0, 1.0, 1.0])]), 0x2000);
    gamma.target.as_mut().expect("target").gamma = true;
    run("scaled gamma", &[gamma], 0);
    // A wider guest stride still resolves to tight rows.
    let mut wide = at_addr(scene(vec![edge([1.0, 0.0, 0.0, 1.0])]), 0x3000);
    wide.target.as_mut().expect("target").stride_px = 16;
    run("scaled wide stride", &[wide], 0);
    // Composition in the chain: the earlier pass leaves a
    // hard edge, the scaled final seeds upscaled exact and
    // paints its diagonal over it.
    let mut half = eligible(draw([1.0, 0.0, 0.0, 1.0]));
    half.region_clip = vitars_platform::gpu::RegionClip {
        mode: vitars_platform::gpu::RegionClip::INSIDE,
        rect: [0, 0, 3, 3],
    };
    let mut corner = edge([0.0, 1.0, 0.0, 0.5]);
    corner.gxp.as_mut().expect("gxp").blend_state = [15, 1, 1, 4, 5, 1, 5];
    run(
        "scaled compose in chain",
        &[
            at_addr(scene(vec![half]), 0x4000),
            at_addr(scene(vec![corner]), 0x4000),
        ],
        0,
    );
    // The retained materialisation: a second chain over
    // the scaled surface seeds from the resolved picture
    // upscaled and resolves the same, and a native chain
    // after it composes over that picture exact.
    {
        let chain = [at_addr(scene(vec![edge([1.0, 0.0, 0.0, 1.0])]), 0x5000)];
        let mut renderer = GxmSceneRenderer::new(&device);
        let mut guest = GuestRecorder::open().expect("guest opens");
        for round in 0..2 {
            let proven = drawn(proven_chain(&mut renderer, &device, &chain, clear, 0));
            let ours = guest.execute_chain(&chain, clear, 0).expect("scaled again");
            assert_same_targets(&ours, &proven, "scaled retained seed");
            assert!(ours[0].final_image.is_none(), "round {round} bytes");
        }
    }
    // Shapes the gate keeps native draw exact beside it:
    // a destination reader, multisample downscale and
    // raw, float and packed finals.
    let mut reader = eligible(draw([0.0, 1.0, 0.0, 0.0]));
    reader.gxp.as_mut().expect("gxp").fprog = dest_fragment().into();
    run(
        "destination reader stays native",
        &[at_addr(
            scene(vec![eligible(draw([1.0, 0.0, 0.0, 1.0])), reader]),
            0x6000,
        )],
        64,
    );
    for (name, format, multisample, downscale) in [
        ("downscale stays native", 0, 2, true),
        ("raw stays native", 0, 2, false),
        ("float stays native", 0x2100_0000, 0, false),
        ("packed stays native", 0x3000_0000, 0, false),
    ] {
        let mut shape = at_addr(scene(vec![edge([1.0, 0.0, 0.0, 1.0])]), 0x7000);
        let target = shape.target.as_mut().expect("target");
        target.format = format;
        target.multisample = multisample;
        target.msaa_downscale = downscale;
        if multisample != 0 && !downscale {
            target.stride_px = 16;
        }
        run(name, &[shape], 64);
    }
    // A viewport sub-rectangle and region clip scale
    // whole with the pass.
    let mut clipped = edge([1.0, 0.0, 0.0, 1.0]);
    clipped.region_clip = vitars_platform::gpu::RegionClip {
        mode: vitars_platform::gpu::RegionClip::INSIDE,
        rect: [1, 0, 6, 3],
    };
    run(
        "scaled region clip",
        &[at_addr(scene(vec![clipped]), 0xa000)],
        0,
    );
    // Depth test and stencil inside the pass scale with
    // it; a depth store or load hands off at the guest
    // extent and stays native whole.
    run(
        "scaled depth test",
        &[at_addr(
            scene(vec![draw([1.0, 0.0, 0.0, 1.0]), edge([0.0, 1.0, 0.0, 1.0])]),
            0xb000,
        )],
        0,
    );
    for (name, zls) in [
        ("depth store stays native", 0x4),
        ("depth load stays native", 0x2),
    ] {
        let mut shape = at_addr(scene(vec![edge([1.0, 0.0, 0.0, 1.0])]), 0xc000);
        shape.depth_addr = 0x20000;
        shape.zls_control = zls;
        run(name, &[shape], 64);
    }
    // A textured final sampling an earlier retained
    // surface exact scales: the texture names the guest
    // extent and the pass rasterises doubled beside it.
    let mut sample = eligible(textured_draw(2, 0.0, 1.0));
    {
        let tex =
            &mut std::sync::Arc::make_mut(&mut sample.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = 0xd000;
        tex.width = 8;
        tex.height = 4;
        tex.row_bytes = 32;
        tex.base_format = 0x0c;
        tex.guest_bytes_unwritten = true;
        tex.rgba = Texels::ready([9, 9, 9, 255].repeat(8 * 4));
    }
    run(
        "scaled textured final",
        &[
            at_addr(scene(vec![eligible(draw([1.0, 0.0, 0.0, 1.0]))]), 0xd000),
            at_addr(scene(vec![sample]), 0xe000),
        ],
        0,
    );
    // An overlay seed final: an earlier pass wrote into
    // its tight rows at an offset, and the diagonal
    // blends over the seed the chain composes.
    let mut overlay = edge([0.0, 1.0, 0.0, 0.5]);
    overlay.gxp.as_mut().expect("gxp").blend_state = [15, 1, 1, 4, 5, 1, 5];
    run(
        "overlay seed final",
        &[
            at_addr(scene(vec![eligible(draw([1.0, 0.0, 0.0, 1.0]))]), 0xf000),
            at_addr(scene(vec![overlay]), 0xf010),
        ],
        0,
    );
    // A self-window final stays native: the window reads
    // the attachment at guest texels whole.
    let mut reader = eligible(textured_draw(2, 0.25, 0.75));
    {
        let tex =
            &mut std::sync::Arc::make_mut(&mut reader.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = 0x10000;
        tex.width = 4;
        tex.height = 2;
        tex.row_bytes = 32;
        tex.base_format = 0x0c;
        tex.guest_bytes_unwritten = true;
        tex.rgba = Texels::ready([255, 255, 0, 255].repeat(4 * 2));
    }
    run(
        "self window stays native",
        &[at_addr(
            scene(vec![eligible(draw([1.0, 0.0, 0.0, 1.0])), reader]),
            0x10000,
        )],
        64,
    );
    // A fragment reading its window POSITION stays
    // native: pixel coordinates would double whole.
    {
        use vitars_shader::gxpwrite::{
            ContainerSpec, InterpolantSpec, ProgramSpec, write as write_program,
        };
        use vitars_shader::ir::Bank;
        use vitars_shader::usse::asm::{self, Dest, PackFmt};
        let pack = asm::pack(
            Dest::new(Bank::Output, 0),
            PackFmt::U8,
            Bank::PrimaryAttr,
            0,
            PackFmt::F32,
            [0, 1, 2, 3],
            [true; 4],
            true,
        )
        .expect("pack");
        let position = write_program(
            &ProgramSpec::fragment(vec![pack])
                .with_interpolants(vec![InterpolantSpec {
                    usage: 0xd,
                    registers: 4,
                    half: false,
                }])
                .with_default_uniform_regs(16)
                .with_containers(vec![
                    ContainerSpec {
                        index: 14,
                        base_sa: 0,
                        size_regs: 16,
                    },
                    ContainerSpec {
                        index: 16,
                        base_sa: 16,
                        size_regs: 4,
                    },
                ])
                .with_registers(4, 20, 8),
        );
        let mut shape = edge([1.0, 0.0, 0.0, 1.0]);
        shape.gxp.as_mut().expect("gxp").fprog = position.into();
        run(
            "position fragment stays native",
            &[at_addr(scene(vec![shape]), 0x11000)],
            64,
        );
    }
    // The scaled surface sampled exact by the next
    // chain's final, and a small writeback cap naming
    // the scaled bytes whole beside it.
    {
        let mut renderer = GxmSceneRenderer::new(&device);
        let mut guest = GuestRecorder::open().expect("guest opens");
        let first = [at_addr(scene(vec![edge([1.0, 0.0, 0.0, 1.0])]), 0x12000)];
        let proven = drawn(proven_chain(&mut renderer, &device, &first, clear, 64));
        let ours = guest
            .execute_chain(&first, clear, 64)
            .expect("scaled small");
        assert_same_targets(&ours, &proven, "scaled small writeback");
        let mut sample = eligible(textured_draw(2, 0.0, 1.0));
        {
            let tex =
                &mut std::sync::Arc::make_mut(&mut sample.gxp.as_mut().expect("gxp").textures)[0]
                    .tex;
            tex.data_addr = 0x12000;
            tex.width = 8;
            tex.height = 4;
            tex.row_bytes = 32;
            tex.base_format = 0x0c;
            tex.guest_bytes_unwritten = true;
            tex.rgba = Texels::ready([9, 9, 9, 255].repeat(8 * 4));
        }
        let second = [at_addr(scene(vec![sample]), 0x13000)];
        let proven = drawn(proven_chain(&mut renderer, &device, &second, clear, 0));
        let ours = guest
            .execute_chain(&second, clear, 0)
            .expect("sample scaled");
        assert_same_targets(&ours, &proven, "scaled surface sampled exact");
    }
    // A single scene never scales: the setting asks only
    // of a chain's final pass.
    {
        let shape = at_addr(scene(vec![edge([1.0, 0.0, 0.0, 1.0])]), 0x14000);
        let mut renderer = GxmSceneRenderer::new(&device);
        let proven = match renderer.draw_scene(&device, &shape, clear).expect("proven") {
            crate::vulkan::GxmSceneOutcome::Drawn(bytes) => bytes,
            crate::vulkan::GxmSceneOutcome::Ineligible(reason) => {
                panic!("single scene refused: {}", reason.as_str())
            }
        };
        let mut guest = GuestRecorder::open().expect("guest opens");
        assert_eq!(
            guest.execute_scene(&shape, clear).expect("single native"),
            proven,
            "single scene stays native"
        );
    }
    // Surface stats: every thirtieth chain forces every
    // pass to read back, suppresses the scale that chain,
    // and hands the targets back exactly as an unsampled
    // chain would - presentable final image standing,
    // forced bytes cleared, readback owed at the finish.
    let _stats = flip_knob("VITARS_SURFACE_STATS", "1", "0");
    let chain = [
        at_addr(scene(vec![eligible(draw([1.0, 0.0, 0.0, 1.0]))]), 0x8000),
        at_addr(scene(vec![edge([0.0, 1.0, 0.0, 1.0])]), 0x9000),
    ];
    let mut guest = GuestRecorder::open().expect("guest opens");
    let mut renderer = GxmSceneRenderer::new(&device);
    for round in 1..=31u32 {
        let proven = drawn(proven_chain(&mut renderer, &device, &chain, clear, 0));
        let pending = guest.submit_chain(&chain, clear, 0).expect("stats chain");
        let owed = pending.readback_owed();
        let ours = guest.finish_chain(pending, false).expect("stats finish");
        assert_same_targets(&ours, &proven, "surface stats chain");
        if round == 30 {
            assert!(owed, "the sampled chain owes its forced readback");
            assert!(
                ours[0].rgba.is_empty() && ours[1].rgba.is_empty(),
                "forced bytes clear before handback"
            );
            assert!(
                ours[1].final_image.is_some(),
                "the sampled chain stays native and presents in place"
            );
        } else {
            assert!(
                ours[1].final_image.is_none() && !ours[1].rgba.is_empty(),
                "round {round} scales beside the diagnostic"
            );
        }
    }
    // Originally named small bytes keep whole through
    // the sampled chain: the diagnostic clears only
    // what it forced.
    {
        let chain = [
            at_addr(scene(vec![eligible(draw([1.0, 0.0, 0.0, 1.0]))]), 0x15000),
            at_addr(scene(vec![eligible(draw([0.0, 1.0, 0.0, 1.0]))]), 0x16000),
        ];
        let mut renderer = GxmSceneRenderer::new(&device);
        let mut guest = GuestRecorder::open().expect("guest opens");
        for round in 1..=30 {
            let proven = drawn(proven_chain(&mut renderer, &device, &chain, clear, 64));
            let ours = guest.execute_chain(&chain, clear, 64).expect("stats small");
            assert_same_targets(&ours, &proven, "stats small named keep");
            assert!(
                ours.iter().all(|target| !target.rgba.is_empty()),
                "round {round} named bytes stand"
            );
        }
    }
    // A sampled chain still holds deferred beside its
    // forced readback: the final image predicts whole
    // and the forced intermediate bytes clear at the
    // deferred finish.
    {
        let chain = [
            at_addr(scene(vec![eligible(draw([1.0, 0.0, 0.0, 1.0]))]), 0x17000),
            at_addr(scene(vec![eligible(draw([0.0, 1.0, 0.0, 1.0]))]), 0x18000),
        ];
        let mut guest = GuestRecorder::open().expect("guest opens");
        for _ in 1..30 {
            guest.execute_chain(&chain, clear, 0).expect("warm chain");
        }
        let pending = guest
            .submit_chain(&chain, clear, 0)
            .expect("sampled submit");
        assert!(pending.readback_owed(), "sampled readback owed");
        assert!(
            pending.predicted_final_image().is_some(),
            "sampled final predicts"
        );
        let targets = guest.finish_chain(pending, true).expect("sampled finish");
        assert!(targets[0].rgba.is_empty(), "forced bytes clear deferred");
        assert!(targets[1].final_image.is_some(), "final image stands");
    }
    // A depth-only pass and a raw intermediate in a
    // sampled chain: no entry is invented for the depth
    // pass and the raw forced bytes clear whole.
    {
        let mut depth_only = at_addr(scene(vec![eligible(draw([1.0, 0.0, 0.0, 1.0]))]), 0x19000);
        depth_only.target = None;
        depth_only.depth_addr = 0x20000;
        let mut raw = at_addr(scene(vec![eligible(draw([1.0, 0.0, 0.0, 1.0]))]), 0x1a000);
        raw.target.as_mut().expect("target").multisample = 2;
        let chain = [
            depth_only,
            raw,
            at_addr(scene(vec![eligible(draw([0.0, 1.0, 0.0, 1.0]))]), 0x1b000),
        ];
        let mut renderer = GxmSceneRenderer::new(&device);
        let mut guest = GuestRecorder::open().expect("guest opens");
        for _ in 1..=30 {
            let proven = drawn(proven_chain(&mut renderer, &device, &chain, clear, 0));
            let ours = guest.execute_chain(&chain, clear, 0).expect("stats shapes");
            assert_same_targets(&ours, &proven, "stats depth-only and raw");
        }
    }
}

#[test]
fn sampled_chain_spells_verdict_dummy_and_stored_grid_lines() {
    use crate::vulkan::oracle_fixtures::{flip_knob, knob_write_lock};
    let _knob = knob_write_lock();
    let Some(device) = open_device() else { return };
    let _stats = flip_knob("VITARS_SURFACE_STATS", "1", "0");
    // A raw intermediate, then a final sampling guest
    // bytes beside a declared unit nothing stands bound
    // at: the sampled chain spells its substitution
    // verdict, its dummy binds and the raw grid whole,
    // and hands the targets back exact beside proven.
    let mut raw = at_addr(scene(vec![eligible(draw([1.0, 0.0, 0.0, 1.0]))]), 0x21000);
    {
        let target = raw.target.as_mut().expect("target");
        target.multisample = 2;
        target.stride_px = 16;
    }
    let mut dummy = eligible(textured_draw(2, 0.25, 0.75));
    dummy.gxp.as_mut().expect("gxp").textures = std::sync::Arc::from([]);
    let chain = [
        raw,
        at_addr(
            scene(vec![eligible(textured_draw(2, 0.25, 0.75)), dummy]),
            0x22000,
        ),
    ];
    let clear = [0.0, 0.0, 0.0, 1.0];
    let mut renderer = GxmSceneRenderer::new(&device);
    let mut guest = GuestRecorder::open().expect("guest opens");
    for _ in 1..30 {
        let proven = drawn(proven_chain(&mut renderer, &device, &chain, clear, 0));
        let ours = guest.execute_chain(&chain, clear, 0).expect("warm chain");
        assert_same_targets(&ours, &proven, "diagnostic warm chain");
    }
    // Capture the sampled chain's diagnostic lines whole.
    use std::sync::{Arc as StdArc, Mutex};
    struct Capture(StdArc<Mutex<Vec<String>>>);
    struct Visitor(String);
    impl tracing::field::Visit for Visitor {
        fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
            if field.name() == "message" {
                self.0 = format!("{value:?}");
            }
        }
        fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
            if field.name() == "message" {
                self.0 = value.to_string();
            }
        }
    }
    impl tracing::Subscriber for Capture {
        fn enabled(&self, _: &tracing::Metadata<'_>) -> bool {
            true
        }
        fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
            tracing::span::Id::from_u64(1)
        }
        fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
        fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
        fn event(&self, event: &tracing::Event<'_>) {
            let mut visitor = Visitor(String::new());
            event.record(&mut visitor);
            if !visitor.0.is_empty() {
                self.0.lock().expect("capture").push(visitor.0);
            }
        }
        fn enter(&self, _: &tracing::span::Id) {}
        fn exit(&self, _: &tracing::span::Id) {}
    }
    let lines = StdArc::new(Mutex::new(Vec::new()));
    let ours = tracing::subscriber::with_default(Capture(lines.clone()), || {
        guest.execute_chain(&chain, clear, 0).expect("sampled chain")
    });
    let proven = drawn(proven_chain(&mut renderer, &device, &chain, clear, 0));
    assert_same_targets(&ours, &proven, "diagnostic sampled chain");
    assert!(ours[0].rgba.is_empty(), "forced raw bytes clear");
    let lines = lines.lock().expect("capture").clone();
    assert!(
        lines.iter().any(|line| line.contains(
            "surface diag chain 30 scene 1 substitution [d0f u0:leave d1f u0:dummy]"
        )),
        "verdict line in {lines:?}"
    );
    assert!(
        lines
            .iter()
            .any(|line| line.contains("surface diag chain 30 dummy-binds chain 1 total 30")),
        "dummy line in {lines:?}"
    );
    assert!(
        lines.iter().any(|line| {
            line.contains("surface diag chain 30 scene 0 stored-grid")
                && line.contains("nonzero-rgb")
                && !line.contains("nonzero-rgb 0 ")
        }),
        "stored grid line in {lines:?}"
    );
    assert!(
        guest.summary().contains("dummy_binds=30"),
        "{}",
        guest.summary()
    );
}

/// Per-draw planning shape, run explicitly: four
/// passes of 64 textured draws sampling one plain
/// texture through the refounded guest path and the
/// proven chain on this host, reused instances.
/// Prices per-draw planning and recording on lavapipe
/// only; the phone decides the felt gain.
#[test]
#[ignore = "bench: run with --ignored"]
fn bench_many_textured_draws_against_proven() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let one = eligible(textured_draw(2, 0.25, 0.75));
    let draws: Vec<_> = (0..64).map(|_| one.clone()).collect();
    let chain: Vec<_> = (0..4)
        .map(|pass| at_addr(scene(draws.clone()), 0x10000 + pass * 0x1000))
        .collect();
    let proven = drawn(proven_chain(
        &mut GxmSceneRenderer::new(&device),
        &device,
        &chain,
        [0.0; 4],
        64,
    ));
    let ours = guest.execute_chain(&chain, [0.0; 4], 64).expect("warmup");
    assert_same_targets(&ours, &proven, "many textured draws");
    let rounds = 20;
    let start = std::time::Instant::now();
    for _ in 0..rounds {
        guest.execute_chain(&chain, [0.0; 4], 64).expect("bench guest");
    }
    let guest_elapsed = start.elapsed();
    let mut renderer = GxmSceneRenderer::new(&device);
    renderer
        .draw_chain(&device, &chain, [0.0; 4], 64)
        .expect("warmup proven");
    let start = std::time::Instant::now();
    for _ in 0..rounds {
        renderer
            .draw_chain(&device, &chain, [0.0; 4], 64)
            .expect("bench proven");
    }
    let proven_elapsed = start.elapsed();
    eprintln!(
        "many textured draws x{rounds} (lavapipe only): refounded {:?} ({:?}/chain), \
         proven {:?} ({:?}/chain); {}",
        guest_elapsed,
        guest_elapsed / rounds,
        proven_elapsed,
        proven_elapsed / rounds,
        guest.summary()
    );
}

/// Draws naming identical descriptor contents bind
/// the first draw's sets whole: the descriptor bind
/// skips beside every other standing state, where a
/// fresh set a draw priced the driver a whole
/// descriptor load however many draws named the same
/// contents. Pixels stand exact against the proven
/// chain whole.
#[test]
fn identical_descriptor_contents_share_sets() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let one = eligible(textured_draw(2, 0.25, 0.75));
    let draws: Vec<_> = (0..64).map(|_| one.clone()).collect();
    let chain: Vec<_> = (0..4)
        .map(|pass| at_addr(scene(draws.clone()), 0x10000 + pass * 0x1000))
        .collect();
    let ours = guest.execute_chain(&chain, [0.0; 4], 64).expect("chain");
    let summary = guest.summary();
    let skips: u64 = summary
        .split_whitespace()
        .find_map(|word| word.strip_prefix("bind_skips="))
        .expect("summary count")
        .parse()
        .expect("summary count number");
    // Seven binds a draw can skip - viewport, scissor,
    // stencil where depth stands, pipeline, descriptor
    // sets, vertex and index - so 256 draws sharing
    // sets whole skip at least the descriptor bind of
    // every draw past each pass's first, beside the
    // state they already shared.
    assert!(skips >= 252 * 5, "shared sets skip binds: {summary}");
    // Only each pass's leader binds its sets, so only
    // its writes stand desired whole: a follower's own
    // sets bind nowhere, and spelling their writes
    // priced the flush and the driver a whole update
    // a draw for descriptors no draw reads.
    assert!(
        summary_count(&summary, "desc_writes_desired") <= 4 * 8,
        "follower writes stand undesired: {summary}"
    );
    assert!(
        summary_count(&summary, "desc_writes") <= 4 * 8,
        "follower writes stand unspelled: {summary}"
    );
    let mut renderer = GxmSceneRenderer::new(&device);
    let proven = drawn(proven_chain(&mut renderer, &device, &chain, [0.0; 4], 64));
    assert_same_targets(&ours, &proven, "shared descriptor sets");
}

/// Extraction judges one distinct draw shape once a
/// scene: 64 identical textured draws in each of four
/// passes extract four times whole and replay the
/// other 252, pixel-exact against the proven chain.
#[test]
fn extraction_judges_one_distinct_draw_once_a_scene() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let one = eligible(textured_draw(2, 0.25, 0.75));
    let draws: Vec<_> = (0..64).map(|_| one.clone()).collect();
    let chain: Vec<_> = (0..4)
        .map(|pass| at_addr(scene(draws.clone()), 0x10000 + pass * 0x1000))
        .collect();
    let ours = guest.execute_chain(&chain, [0.0; 4], 64).expect("chain");
    let summary = guest.summary();
    let count = |name: &str| -> u64 {
        summary
            .split_whitespace()
            .find_map(|word| word.strip_prefix(name))
            .expect("summary count")
            .parse()
            .expect("summary count number")
    };
    // The counters stand process-wide beside the dual
    // memo's, so a parallel test's extraction can only
    // add to them: this chain alone replays 252 draws
    // and judges four, one a pass.
    assert!(
        count("extract_draw_hits=") >= 252,
        "identical draws replay extraction: {summary}"
    );
    assert!(
        count("extract_draw_misses=") >= 4,
        "one extraction a pass: {summary}"
    );
    let mut renderer = GxmSceneRenderer::new(&device);
    let proven = drawn(proven_chain(&mut renderer, &device, &chain, [0.0; 4], 64));
    assert_same_targets(&ours, &proven, "extraction replay");
}

/// A bound texture judges once a chain: 64 identical
/// textured draws in each of four passes replay the
/// first resident plan whole beside the one upload
/// scene staging its texels, a draw differing in one
/// sampler word judges on its own, and a texture
/// naming the scene's own target replays only while
/// its window's answer stands in the same state,
/// judging fresh where a writer moves it from the
/// scene start to the live attachment. Pixel-exact
/// against the proven chain whole.
#[test]
fn a_bound_texture_judges_once_a_scene() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let count = |summary: &str, name: &str| -> u64 {
        summary
            .split_whitespace()
            .find_map(|word| word.strip_prefix(name))
            .expect("summary count")
            .parse()
            .expect("summary count number")
    };
    let one = eligible(textured_draw(2, 0.25, 0.75));
    let draws: Vec<_> = (0..64).map(|_| one.clone()).collect();
    let chain: Vec<_> = (0..4)
        .map(|pass| at_addr(scene(draws.clone()), 0x10000 + pass * 0x1000))
        .collect();
    let mut guest = GuestRecorder::open().expect("guest opens");
    let ours = guest.execute_chain(&chain, [0.0; 4], 64).expect("chain");
    let summary = guest.summary();
    // The first scene stages the upload once; its
    // resident plan then replays across every later
    // scene in the chain after identity re-proof.
    assert_eq!(
        count(&summary, "tex_plan_hits="),
        255,
        "identical draws replay the texture plan: {summary}"
    );
    assert_eq!(
        count(&summary, "tex_plan_misses="),
        1,
        "one judgement a chain: {summary}"
    );
    assert_eq!(
        count(&summary, "tex_staged="),
        8,
        "the upload staged once whole: {summary}"
    );
    let mut renderer = GxmSceneRenderer::new(&device);
    let proven = drawn(proven_chain(&mut renderer, &device, &chain, [0.0; 4], 64));
    assert_same_targets(&ours, &proven, "texture plan replay");

    // One sampler word apart, the same texels judge
    // under their own key: alternating draws replay
    // each shape's plan, never the other's.
    let mut other = one.clone();
    {
        let tex =
            &mut std::sync::Arc::make_mut(&mut other.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.mag_filter_linear = !tex.mag_filter_linear;
    }
    let alternating = vec![one.clone(), other.clone(), one.clone(), other];
    let chain = vec![at_addr(scene(alternating), 0x10000)];
    let mut guest = GuestRecorder::open().expect("guest opens");
    guest.execute_chain(&chain, [0.0; 4], 64).expect("warmup");
    guest.execute_chain(&chain, [0.0; 4], 64).expect("steady");
    let summary = guest.summary();
    // The warmup chain judges each shape once and
    // replays it once; the steady chain replays both
    // shapes whole from the first draw, the resident
    // memos standing across chains re-proved.
    assert_eq!(
        count(&summary, "tex_plan_hits="),
        6,
        "each sampler shape replays its own plan: {summary}"
    );
    assert_eq!(
        count(&summary, "tex_plan_misses="),
        2,
        "each sampler shape judges once whole: {summary}"
    );

    // A texture naming the pass's own target exact
    // replays while every reader stands under its
    // window: the scene-start answer cannot move
    // between those draws, however the written
    // rectangles grow beside it.
    let mut sample = eligible(textured_draw(2, 0.25, 0.75));
    {
        let tex =
            &mut std::sync::Arc::make_mut(&mut sample.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = 0x4000;
        tex.width = 8;
        tex.height = 4;
        tex.row_bytes = 32;
        tex.base_format = 0x0c;
        tex.guest_bytes_unwritten = true;
        tex.rgba = Texels::ready(vec![0u8; 8 * 4 * 4]);
    }
    let samples: Vec<_> = (0..4).map(|_| sample.clone()).collect();
    let chain = vec![
        at_addr(scene(vec![eligible(draw([1.0, 0.0, 0.0, 1.0]))]), 0x4000),
        at_addr(scene(samples), 0x4000),
    ];
    let mut guest = GuestRecorder::open().expect("guest opens");
    let ours = guest.execute_chain(&chain, [0.0; 4], 64).expect("own chain");
    let summary = guest.summary();
    assert_eq!(
        count(&summary, "tex_plan_hits="),
        3,
        "an own-target texture replays in one state: {summary}"
    );
    assert_eq!(
        count(&summary, "tex_plan_misses="),
        1,
        "an own-target texture judges once in one state: {summary}"
    );
    let proven = drawn(proven_chain(&mut renderer, &device, &chain, [0.0; 4], 64));
    assert_same_targets(&ours, &proven, "own-target texture replays in state");

    // Beside its window the same reader judges fresh
    // where a writer moves the window: two readers
    // sample the black scene start, the writer paints
    // the window red, and two readers sample it live,
    // so two judgements and two replays stand whole
    // and no stale start plan paints over the red. A
    // blue writer then repaints the window and the
    // replayed live plan refills from it whole, so
    // the last reader samples blue beside a third
    // replay and no judgement of its own.
    fn vp(draw: &mut GxmDraw, x: f32, width: f32) {
        let viewport = [x + width / 2.0, width / 2.0, 2.0, -2.0, 0.5, 0.5];
        draw.viewport = viewport;
        draw.gxp.as_mut().expect("gxp").viewport = viewport;
    }
    let mut beside = eligible(textured_draw(2, 0.25, 0.75));
    {
        let tex =
            &mut std::sync::Arc::make_mut(&mut beside.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = 0x1000;
        tex.width = 4;
        tex.height = 2;
        tex.row_bytes = 32;
        tex.base_format = 0x0c;
        tex.guest_bytes_unwritten = true;
        tex.rgba = Texels::ready([255, 255, 0, 255].repeat(8));
    }
    vp(&mut beside, 4.0, 4.0);
    let mut writer = eligible(draw([1.0, 0.0, 0.0, 1.0]));
    vp(&mut writer, 0.0, 4.0);
    let mut repaint = eligible(draw([0.0, 0.0, 1.0, 1.0]));
    vp(&mut repaint, 0.0, 4.0);
    let chain = vec![at_addr(
        scene(vec![
            beside.clone(),
            beside.clone(),
            writer,
            beside.clone(),
            beside.clone(),
            repaint,
            beside,
        ]),
        0x1000,
    )];
    let mut guest = GuestRecorder::open().expect("guest opens");
    let ours = guest.execute_chain(&chain, [0.0, 0.0, 0.0, 1.0], 64).expect("live chain");
    let summary = guest.summary();
    assert_eq!(
        count(&summary, "tex_plan_misses="),
        2,
        "the moved window judges fresh whole: {summary}"
    );
    assert_eq!(
        count(&summary, "tex_plan_hits="),
        3,
        "each standing state replays whole: {summary}"
    );
    assert_eq!(
        &ours[0].rgba[28..32],
        [0, 0, 255, 255],
        "the replayed live window refills blue whole"
    );
    let proven = drawn(proven_chain(
        &mut renderer,
        &device,
        &chain,
        [0.0, 0.0, 0.0, 1.0],
        64,
    ));
    assert_same_targets(&ours, &proven, "own-target window moves state");
}

/// One geometry packs once at the front: 64 identical
/// textured draws in each of four passes pack their
/// rows and clamp their indices once whole and replay
/// the packed geometry beside the other 255 draws,
/// pixel-exact against the proven chain, where every
/// draw judged its layout, packed its rows and copied
/// its indices whole before. A draw naming another
/// vertex allocation stands at the front in its turn
/// and never replays its neighbour's geometry.
#[test]
fn one_geometry_packs_once_at_the_front() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let count = |summary: &str, name: &str| -> u64 {
        summary
            .split_whitespace()
            .find_map(|word| word.strip_prefix(name))
            .expect("summary count")
            .parse()
            .expect("summary count number")
    };
    let one = eligible(textured_draw(2, 0.25, 0.75));
    let draws: Vec<_> = (0..64).map(|_| one.clone()).collect();
    let chain: Vec<_> = (0..4)
        .map(|pass| at_addr(scene(draws.clone()), 0x10000 + pass * 0x1000))
        .collect();
    let mut guest = GuestRecorder::open().expect("guest opens");
    let ours = guest.execute_chain(&chain, [0.0; 4], 64).expect("chain");
    let summary = guest.summary();
    assert_eq!(
        count(&summary, "geometry_front_hits="),
        255,
        "identical draws replay the packed geometry: {summary}"
    );
    assert_eq!(
        count(&summary, "geometry_front_misses="),
        1,
        "one geometry packs whole: {summary}"
    );
    let mut renderer = GxmSceneRenderer::new(&device);
    let proven = drawn(proven_chain(&mut renderer, &device, &chain, [0.0; 4], 64));
    assert_same_targets(&ours, &proven, "geometry front replay");

    // Another vertex allocation stands beside the
    // first in the cache: the same rows in a fresh
    // allocation alternating with the first pack once
    // each and replay their own entry after, so no
    // draw replays its neighbour's geometry and the
    // alternating set stops evicting itself.
    let mut fresh = one.clone();
    fresh.gxp.as_mut().expect("gxp").vertices =
        std::sync::Arc::from(&*one.gxp.as_ref().expect("gxp").vertices);
    let alternating = vec![one.clone(), fresh.clone(), one, fresh];
    let chain = vec![at_addr(scene(alternating), 0x10000)];
    let mut guest = GuestRecorder::open().expect("guest opens");
    let ours = guest.execute_chain(&chain, [0.0; 4], 64).expect("alternating");
    let summary = guest.summary();
    assert_eq!(
        count(&summary, "geometry_front_hits="),
        2,
        "each allocation replays its own entry: {summary}"
    );
    assert_eq!(
        count(&summary, "geometry_front_misses="),
        2,
        "each alternating geometry packs once: {summary}"
    );
    let proven = drawn(proven_chain(&mut renderer, &device, &chain, [0.0; 4], 64));
    assert_same_targets(&ours, &proven, "alternating allocations pack whole");
}

/// SA banks stand carried by reference: 64 identical
/// textured draws in each of four passes hand their
/// captured banks to recording whole, padded or
/// truncated only at the arena write, pixel-exact
/// against the proven chain, where planning
/// allocated and copied a padded bank a draw behind
/// a front a real title's fresh allocations missed
/// nearly every draw. A fresh allocation beside the
/// first, and banks shorter and longer than the
/// range they bind, stand exact beside it.
#[test]
fn uniform_banks_stand_carried_by_reference() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let count = |summary: &str, name: &str| -> u64 {
        summary
            .split_whitespace()
            .find_map(|word| word.strip_prefix(name))
            .expect("summary count")
            .parse()
            .expect("summary count number")
    };
    let one = eligible(textured_draw(2, 0.25, 0.75));
    let draws: Vec<_> = (0..64).map(|_| one.clone()).collect();
    let chain: Vec<_> = (0..4)
        .map(|pass| at_addr(scene(draws.clone()), 0x10000 + pass * 0x1000))
        .collect();
    let mut guest = GuestRecorder::open().expect("guest opens");
    let ours = guest.execute_chain(&chain, [0.0; 4], 64).expect("chain");
    let summary = guest.summary();
    assert_eq!(
        count(&summary, "uniform_banks_carried="),
        512,
        "both banks carried a draw: {summary}"
    );
    let mut renderer = GxmSceneRenderer::new(&device);
    let proven = drawn(proven_chain(&mut renderer, &device, &chain, [0.0; 4], 64));
    assert_same_targets(&ours, &proven, "uniform banks carried");

    // Fresh allocations alternating with the first,
    // and banks past and short of their bound range,
    // write exact beside them: the short bank reads
    // zeroes past its bytes and the long one binds
    // its range alone, as the padded copy spelled.
    let mut fresh = one.clone();
    fresh.gxp.as_mut().expect("gxp").frag_sa =
        std::sync::Arc::from(&*one.gxp.as_ref().expect("gxp").frag_sa);
    let mut short = one.clone();
    short.gxp.as_mut().expect("gxp").frag_sa = std::sync::Arc::from([0u8; 4]);
    let mut long = one.clone();
    long.gxp.as_mut().expect("gxp").vert_sa = std::sync::Arc::from(vec![0u8; 512]);
    let alternating = vec![one.clone(), fresh, short, long];
    let chain = vec![at_addr(scene(alternating), 0x10000)];
    let mut guest = GuestRecorder::open().expect("guest opens");
    let ours = guest.execute_chain(&chain, [0.0; 4], 64).expect("alternating");
    let summary = guest.summary();
    assert_eq!(
        count(&summary, "uniform_banks_carried="),
        8,
        "each draw carries both banks: {summary}"
    );
    let proven = drawn(proven_chain(&mut renderer, &device, &chain, [0.0; 4], 64));
    assert_same_targets(&ours, &proven, "fresh and uneven banks write whole");
}

/// One linked program stands at the front: 64
/// identical textured draws in each of four passes
/// prepare and call the link once whole and replay
/// the linked program beside the other 255 draws,
/// pixel-exact against the proven chain, where every
/// draw prepared its options and called the memoised
/// link whole before. A draw naming another fragment
/// allocation stands at the front in its turn and
/// never replays its neighbour's program.
#[test]
fn one_linked_program_stands_at_the_front() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let count = |summary: &str, name: &str| -> u64 {
        summary
            .split_whitespace()
            .find_map(|word| word.strip_prefix(name))
            .expect("summary count")
            .parse()
            .expect("summary count number")
    };
    let one = eligible(textured_draw(2, 0.25, 0.75));
    // A real title hands every draw fresh SA and
    // texture-set allocations under one program; the
    // link depends on neither allocation.
    let draws: Vec<_> = (0..64)
        .map(|_| {
            let mut draw = one.clone();
            let gxp = draw.gxp.as_mut().expect("gxp");
            gxp.frag_sa = std::sync::Arc::from(&*gxp.frag_sa);
            gxp.textures = std::sync::Arc::from(&*gxp.textures);
            draw
        })
        .collect();
    let chain: Vec<_> = (0..4)
        .map(|pass| at_addr(scene(draws.clone()), 0x10000 + pass * 0x1000))
        .collect();
    let mut guest = GuestRecorder::open().expect("guest opens");
    let ours = guest.execute_chain(&chain, [0.0; 4], 64).expect("chain");
    let summary = guest.summary();
    assert_eq!(
        count(&summary, "link_front_hits="),
        255,
        "identical draws replay the linked program: {summary}"
    );
    assert_eq!(
        count(&summary, "link_front_misses="),
        1,
        "one program links whole: {summary}"
    );
    let mut renderer = GxmSceneRenderer::new(&device);
    let proven = drawn(proven_chain(&mut renderer, &device, &chain, [0.0; 4], 64));
    assert_same_targets(&ours, &proven, "link front replay");

    // Another fragment allocation stands beside the
    // first in the cache: the same bytes in a fresh
    // allocation alternating with the first link once
    // each and replay their own entry after, so no
    // draw replays its neighbour's program.
    let mut fresh = one.clone();
    fresh.gxp.as_mut().expect("gxp").fprog =
        std::sync::Arc::from(&*one.gxp.as_ref().expect("gxp").fprog);
    let alternating = vec![one.clone(), fresh.clone(), one, fresh];
    let chain = vec![at_addr(scene(alternating), 0x10000)];
    let mut guest = GuestRecorder::open().expect("guest opens");
    let ours = guest.execute_chain(&chain, [0.0; 4], 64).expect("alternating");
    let summary = guest.summary();
    assert_eq!(
        count(&summary, "link_front_hits="),
        2,
        "each allocation replays its own entry: {summary}"
    );
    assert_eq!(
        count(&summary, "link_front_misses="),
        2,
        "each alternating program links once: {summary}"
    );
    let proven = drawn(proven_chain(&mut renderer, &device, &chain, [0.0; 4], 64));
    assert_same_targets(&ours, &proven, "alternating allocations link whole");
}

/// The patch entry bytes stand in one standing
/// scratch whole: a byte group's bounded entries and
/// a plane group's per-byte entries spell into it
/// reserved exact and cross into their host buffers,
/// and the same shapes at fresh addresses answer
/// from that capacity with no allocation beside it,
/// instead of a plane group's bytes growing from
/// empty through their doublings and a byte group
/// gathering its entries in a growing list beside
/// the exact bytes it copied them into, every group
/// a scene. Pixels stand exact against the proven
/// chain either way.
#[test]
fn patch_entry_bytes_stand_in_one_scratch_across_groups() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let clear = [0.0, 0.0, 0.0, 1.0];
    let mut guest = GuestRecorder::open().expect("guest opens");
    let count = |summary: &str, name: &str| -> u64 {
        summary
            .split_whitespace()
            .find_map(|word| word.strip_prefix(name))
            .unwrap_or_else(|| panic!("summary count {name}: {summary}"))
            .parse()
            .expect("summary count number")
    };
    let sized = |mut shape: RenderScene, width: u32, height: u32| {
        let target = shape.target.as_mut().expect("target");
        target.width = width;
        target.height = height;
        target.stride_px = width;
        for draw in &mut shape.draws {
            let viewport = [
                width as f32 / 2.0,
                width as f32 / 2.0,
                height as f32 / 2.0,
                -(height as f32) / 2.0,
                0.5,
                0.5,
            ];
            draw.viewport = viewport;
            draw.gxp.as_mut().expect("gxp").viewport = viewport;
        }
        shape
    };
    // The diagonal sampled overlay past the crop cap
    // at `base`: its byte group paints the meeting
    // segments whole in bounded entries.
    let diagonal = |base: u32| {
        let mut sample = eligible(textured_draw(2, 0.0, 1.0));
        let gxp = sample.gxp.as_mut().expect("gxp");
        let mut vertices = gxp.vertices.to_vec();
        for (corner, v) in [0.0f32, 0.0, 1.0, 1.0].into_iter().enumerate() {
            let at = corner * 32 + 20;
            vertices[at..at + 4].copy_from_slice(&v.to_le_bytes());
        }
        gxp.vertices = vertices.into();
        let tex = &mut std::sync::Arc::make_mut(&mut gxp.textures)[0].tex;
        tex.data_addr = base;
        tex.width = 40;
        tex.height = 40;
        tex.row_bytes = 164;
        tex.base_format = 0x0c;
        tex.guest_bytes_unwritten = true;
        tex.rgba = Texels::ready([255, 255, 0, 255].repeat(40 * 40));
        vec![
            sized(
                at_addr(scene(vec![eligible(textured_draw(2, 0.25, 0.75))]), base),
                40,
                40,
            ),
            sized(at_addr(scene(vec![sample]), base + 0x4_0000), 40, 40),
        ]
    };
    // The mixed descriptor at `base`: the colour rows
    // whole and the stored depth row injected byte
    // for byte in its last row.
    let mixed = |base: u32| {
        let mut strip = draw([1.0, 0.0, 0.0, 1.0]);
        strip.region_clip = vitars_platform::gpu::RegionClip {
            mode: vitars_platform::gpu::RegionClip::INSIDE,
            rect: [0, 0, 3, 3],
        };
        strip.gxp.as_mut().expect("gxp").stencil = [
            7 << 25,
            0,
            0,
            2,
            0xff,
            0xff,
            0xff,
            7 << 25,
            0,
            0,
            2,
            0xff,
            0xff,
            0xff,
        ];
        let mut plane = at_addr(scene(vec![strip]), base - 0x3000);
        plane.depth_addr = base + 0x80;
        plane.stencil_addr = base + 0x1000;
        plane.zls_control = 0x0006_6000 | 0x4;
        let mut sample = eligible(textured_draw(2, 0.0625, 0.9375));
        let gxp = sample.gxp.as_mut().expect("gxp");
        let mut vertices = gxp.vertices.to_vec();
        for corner in 0..4 {
            let at = corner * 32 + 20;
            vertices[at..at + 4].copy_from_slice(&0.9f32.to_le_bytes());
        }
        gxp.vertices = vertices.into();
        let tex = &mut std::sync::Arc::make_mut(&mut gxp.textures)[0].tex;
        tex.data_addr = base;
        tex.width = 8;
        tex.height = 5;
        tex.row_bytes = 32;
        tex.base_format = 0x0c;
        tex.swizzle = 0;
        tex.guest_bytes_unwritten = true;
        tex.rgba = Texels::ready([255, 255, 0, 255].repeat(8 * 5));
        vec![
            at_addr(scene(vec![eligible(textured_draw(2, 0.25, 0.75))]), base),
            plane,
            at_addr(scene(vec![sample]), base + 0x4000),
        ]
    };
    let run = |guest: &mut GuestRecorder, chain: &[RenderScene], cap: u32, what: &str| {
        let proven = drawn(proven_chain(
            &mut GxmSceneRenderer::new(&device),
            &device,
            chain,
            clear,
            cap,
        ));
        let ours = guest
            .execute_chain(chain, clear, cap)
            .unwrap_or_else(|why| panic!("{what} refounded refused {why:?}"));
        assert_same_targets(&ours, &proven, what);
    };

    run(&mut guest, &diagonal(0x4000), 4096, "diagonal byte group");
    run(&mut guest, &mixed(0x10_0000), 64, "mixed plane group");
    let summary = guest.summary();
    // Every patch dispatch stands judged at the
    // opened device's compute workgroup count limits
    // whole, and the summary names those limits so a
    // phone log proves which grid the device spells.
    assert_eq!(
        count(&summary, "patch_dispatch_checked="),
        count(&summary, "aux_patch="),
        "every patch dispatch judged at the device limits: {summary}"
    );
    assert!(
        count(&summary, "compute_group_max_x=") >= 65535
            && count(&summary, "compute_group_max_y=") >= 65535,
        "compute workgroup limits named whole: {summary}"
    );
    // Every patch's scratch and entry ranges stand
    // judged at the opened device's storage buffer
    // range whole, and the summary names that range
    // so a phone log proves which span the device
    // spells.
    assert_eq!(
        count(&summary, "patch_storage_checked="),
        count(&summary, "aux_patch="),
        "every patch storage range judged at the device limit: {summary}"
    );
    assert!(
        count(&summary, "storage_range=") >= 1 << 27,
        "storage buffer range named whole: {summary}"
    );
    // The diagonal's entry bytes reserve exact once;
    // the plane group's smaller entries answer from
    // the standing capacity whole.
    assert_eq!(
        count(&summary, "patch_entry_allocs="),
        1,
        "one exact reserve for both groups: {summary}"
    );
    assert_eq!(
        count(&summary, "patch_entry_reused="),
        1,
        "the plane group reuses the scratch whole: {summary}"
    );
    // The diagonal's 118 bounded entries at sixteen
    // bytes whole, reserved exact once past the plane
    // group's 512 entry bytes beside them.
    let bytes = count(&summary, "patch_entry_bytes=");
    assert_eq!(bytes, 118 * 16, "entry bytes reserved exact: {summary}");

    // The same shapes at fresh addresses build their
    // groups whole again and answer from the standing
    // scratch with no second allocation beside it.
    run(&mut guest, &diagonal(0x20_0000), 4096, "diagonal byte group again");
    let barriers_before = count(&guest.summary(), "barriers=");
    run(&mut guest, &mixed(0x30_0000), 64, "mixed plane group again");
    // The plane patch's first group transitions its
    // depth plane in the barrier ordering the scratch
    // copy before the compute patch, where a second
    // barrier stood consecutive behind it with no
    // work between.
    assert_eq!(
        count(&guest.summary(), "barriers=") - barriers_before,
        9,
        "mixed plane chain barriers: {}",
        guest.summary()
    );
    let summary = guest.summary();
    assert_eq!(
        count(&summary, "patch_entry_allocs="),
        1,
        "the scratch stands across scenes: {summary}"
    );
    assert_eq!(
        count(&summary, "patch_entry_bytes="),
        bytes,
        "no second entry allocation bytes: {summary}"
    );
    assert_eq!(
        count(&summary, "patch_entry_reused="),
        3,
        "both later groups reuse the scratch whole: {summary}"
    );
}

/// A texture's inner lists, the extraction
/// judgement's overlay lists and the plan's own
/// crop, injection and segment lists stand in
/// pooled shells whole, extraction's overlay
/// standing for planning beside it instead of
/// planning rebuilding the lists extraction already
/// spelled: the inner crops, aspect views and patch
/// and byte group lists reserve exact once, the plan
/// crops, overlay groups, injections and their
/// segments spell into shells planning takes and the
/// finish returns empty where it proved nothing
/// submitted names their contents, and the same
/// shapes at fresh addresses answer from those
/// shells with no second allocation, instead of
/// every list allocating and dying with its texture
/// or plan a scene, the aspect views and their
/// source pairs growing from empty beside them. The
/// source pairs spell in a standing array on the
/// stack, as the reference shape holds its aspect
/// views in named fields and its surface state in
/// its cache instead of gathering them afresh.
/// Pixels stand exact against the proven chain
/// either way.
#[test]
fn texture_inner_and_plan_lists_stand_in_pooled_shells_across_scenes() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let clear = [0.0, 0.0, 0.0, 1.0];
    let mut guest = GuestRecorder::open().expect("guest opens");
    let count = |summary: &str, name: &str| -> u64 {
        summary
            .split_whitespace()
            .find_map(|word| word.strip_prefix(name))
            .unwrap_or_else(|| panic!("summary count {name}: {summary}"))
            .parse()
            .expect("summary count number")
    };
    let sized = |mut shape: RenderScene, width: u32, height: u32| {
        let target = shape.target.as_mut().expect("target");
        target.width = width;
        target.height = height;
        target.stride_px = width;
        for draw in &mut shape.draws {
            let viewport = [
                width as f32 / 2.0,
                width as f32 / 2.0,
                height as f32 / 2.0,
                -(height as f32) / 2.0,
                0.5,
                0.5,
            ];
            draw.viewport = viewport;
            draw.gxp.as_mut().expect("gxp").viewport = viewport;
        }
        shape
    };
    // One exact retained depth plane sampled whole at
    // `base`: its aspect views stand over the retained
    // plane in the conversion.
    let depth = |base: u32| {
        let mut strip = draw([1.0, 0.0, 0.0, 1.0]);
        strip.region_clip = vitars_platform::gpu::RegionClip {
            mode: vitars_platform::gpu::RegionClip::INSIDE,
            rect: [0, 0, 3, 3],
        };
        strip.gxp.as_mut().expect("gxp").stencil = [
            7 << 25,
            0,
            0,
            2,
            0xff,
            0xff,
            0xff,
            7 << 25,
            0,
            0,
            2,
            0xff,
            0xff,
            0xff,
        ];
        let mut writer = at_addr(scene(vec![strip]), base);
        writer.depth_addr = base + 0x3000;
        writer.stencil_addr = base + 0x4000;
        writer.zls_control = 0x0006_6000 | 0x4;
        let mut sample = eligible(textured_draw(2, 0.0625, 0.9375));
        let tex =
            &mut std::sync::Arc::make_mut(&mut sample.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = base + 0x3000;
        tex.width = 8;
        tex.height = 4;
        tex.row_bytes = 32;
        tex.base_format = 0x15;
        tex.guest_bytes_unwritten = true;
        tex.rgba = Texels::ready([255, 255, 0, 255].repeat(8 * 4));
        vec![writer, at_addr(scene(vec![sample]), base + 0x7000)]
    };
    // A window over two retained surfaces at `base`:
    // its bytes gather direct from both whole.
    let window = |base: u32| {
        let mut lower = at_addr(
            scene(vec![eligible(draw([0.0, 0.0, 1.0, 1.0]))]),
            base + 0x40,
        );
        lower.target.as_mut().expect("target").height = 2;
        let mut sample = eligible(textured_draw(2, 0.125, 0.875));
        let gxp = sample.gxp.as_mut().expect("gxp");
        let mut vertices = gxp.vertices.to_vec();
        for (corner, v) in [0.125f32, 0.125, 0.875, 0.875].into_iter().enumerate() {
            let at = corner * 32 + 20;
            vertices[at..at + 4].copy_from_slice(&v.to_le_bytes());
        }
        gxp.vertices = vertices.into();
        let tex = &mut std::sync::Arc::make_mut(&mut gxp.textures)[0].tex;
        tex.data_addr = base + 0x10;
        tex.width = 4;
        tex.height = 4;
        tex.row_bytes = 32;
        tex.base_format = 0x0c;
        tex.guest_bytes_unwritten = true;
        tex.rgba = Texels::ready([255, 255, 0, 255].repeat(4 * 4));
        vec![
            at_addr(scene(vec![eligible(textured_draw(2, 0.25, 0.75))]), base),
            lower,
            at_addr(scene(vec![sample]), base + 0x4000),
        ]
    };
    // The diagonal sampled overlay past the crop cap
    // at `base`: its byte group paints the meeting
    // segments whole.
    let diagonal = |base: u32| {
        let mut sample = eligible(textured_draw(2, 0.0, 1.0));
        let gxp = sample.gxp.as_mut().expect("gxp");
        let mut vertices = gxp.vertices.to_vec();
        for (corner, v) in [0.0f32, 0.0, 1.0, 1.0].into_iter().enumerate() {
            let at = corner * 32 + 20;
            vertices[at..at + 4].copy_from_slice(&v.to_le_bytes());
        }
        gxp.vertices = vertices.into();
        let tex = &mut std::sync::Arc::make_mut(&mut gxp.textures)[0].tex;
        tex.data_addr = base;
        tex.width = 40;
        tex.height = 40;
        tex.row_bytes = 164;
        tex.base_format = 0x0c;
        tex.guest_bytes_unwritten = true;
        tex.rgba = Texels::ready([255, 255, 0, 255].repeat(40 * 40));
        vec![
            sized(
                at_addr(scene(vec![eligible(textured_draw(2, 0.25, 0.75))]), base),
                40,
                40,
            ),
            sized(at_addr(scene(vec![sample]), base + 0x4_0000), 40, 40),
        ]
    };
    // The mixed descriptor at `base`: the colour rows
    // whole and the stored depth row injected byte
    // for byte in its last row, its patch group and
    // aspect views standing over the retained plane.
    let mixed = |base: u32| {
        let mut strip = draw([1.0, 0.0, 0.0, 1.0]);
        strip.region_clip = vitars_platform::gpu::RegionClip {
            mode: vitars_platform::gpu::RegionClip::INSIDE,
            rect: [0, 0, 3, 3],
        };
        strip.gxp.as_mut().expect("gxp").stencil = [
            7 << 25,
            0,
            0,
            2,
            0xff,
            0xff,
            0xff,
            7 << 25,
            0,
            0,
            2,
            0xff,
            0xff,
            0xff,
        ];
        let mut plane = at_addr(scene(vec![strip]), base - 0x3000);
        plane.depth_addr = base + 0x80;
        plane.stencil_addr = base + 0x1000;
        plane.zls_control = 0x0006_6000 | 0x4;
        let mut sample = eligible(textured_draw(2, 0.0625, 0.9375));
        let gxp = sample.gxp.as_mut().expect("gxp");
        let mut vertices = gxp.vertices.to_vec();
        for corner in 0..4 {
            let at = corner * 32 + 20;
            vertices[at..at + 4].copy_from_slice(&0.9f32.to_le_bytes());
        }
        gxp.vertices = vertices.into();
        let tex = &mut std::sync::Arc::make_mut(&mut gxp.textures)[0].tex;
        tex.data_addr = base;
        tex.width = 8;
        tex.height = 5;
        tex.row_bytes = 32;
        tex.base_format = 0x0c;
        tex.swizzle = 0;
        tex.guest_bytes_unwritten = true;
        tex.rgba = Texels::ready([255, 255, 0, 255].repeat(8 * 5));
        vec![
            at_addr(scene(vec![eligible(textured_draw(2, 0.25, 0.75))]), base),
            plane,
            at_addr(scene(vec![sample]), base + 0x4000),
        ]
    };
    let run = |guest: &mut GuestRecorder, chain: &[RenderScene], cap: u32, what: &str| {
        let proven = drawn(proven_chain(
            &mut GxmSceneRenderer::new(&device),
            &device,
            chain,
            clear,
            cap,
        ));
        let ours = guest
            .execute_chain(chain, clear, cap)
            .unwrap_or_else(|why| panic!("{what} refounded refused {why:?}"));
        assert_same_targets(&ours, &proven, what);
    };
    let round = |guest: &mut GuestRecorder, shift: u32, what: &str| {
        run(guest, &depth(0x10_0000 + shift), 64, what);
        run(guest, &window(0x20_0000 + shift), 64, what);
        run(guest, &diagonal(0x30_0000 + shift), 4096, what);
        run(guest, &mixed(0x40_0000 + shift), 64, what);
    };

    round(&mut guest, 0, "inner lists first");
    let summary = guest.summary();
    // Five inner lists a round whole: the depth
    // conversion's views, the diagonal's byte group,
    // and the mixed descriptor's crop, patch group
    // and views; the window over two surfaces gathers
    // direct and stands no crop list beside them. The
    // mixed views answer from the depth shell standing
    // beside them, so four lists reserve exact once:
    // the views at two deep, the crop at two, and one
    // group a patch and byte list beside them, each
    // group carrying its draw's extra entry-chunk
    // sets beside the first where the storage range
    // spells them.
    assert_eq!(
        count(&summary, "inner_list_allocs="),
        5,
        "five exact reserves for six lists: {summary}"
    );
    assert_eq!(
        count(&summary, "inner_list_bytes="),
        384,
        "inner list bytes reserved exact: {summary}"
    );
    assert_eq!(
        count(&summary, "inner_list_reused="),
        0,
        "no inner shell stands whole first round: {summary}"
    );
    // The overlay lists a round whole: the window's
    // crops and the diagonal's refused crop attempt
    // and byte group and segments spell in extraction
    // into lent shells, twelve allocations where
    // thirteen stood fresh beside planning's own
    // rebuild of the same lists, and planning takes
    // both standing judgements whole instead of
    // walking the rows again beside them.
    assert_eq!(
        count(&summary, "overlay_allocs="),
        12,
        "overlay list allocations first round: {summary}"
    );
    assert_eq!(
        count(&summary, "overlay_bytes="),
        15264,
        "overlay list bytes first round: {summary}"
    );
    assert_eq!(
        count(&summary, "overlay_shared="),
        2,
        "planning takes both standing overlays whole: {summary}"
    );
    assert_eq!(
        count(&summary, "overlay_reused="),
        0,
        "no overlay shell stands whole first round: {summary}"
    );
    // The plan lists beside them a round whole: the
    // mixed descriptor's crops, injection and
    // segments extraction left undecided over its
    // plane, with the seed lists the chains'
    // composing passes spell beside them. Two lists
    // answer from shells an earlier chain in the
    // round returned whole, so two allocations stand
    // where fourteen stood with planning rebuilding
    // every overlay extraction had spelled.
    assert_eq!(
        count(&summary, "plan_list_allocs="),
        2,
        "plan list allocations first round: {summary}"
    );
    assert_eq!(
        count(&summary, "plan_list_bytes="),
        256,
        "plan list bytes first round: {summary}"
    );
    assert_eq!(
        count(&summary, "plan_list_reused="),
        2,
        "two plan lists reuse standing shells: {summary}"
    );
    // The mixed judgement's inner lists a round
    // whole: the ordered writers and their segment
    // shells, the claimed and injected intervals and
    // the plan's injections and their segments beside
    // them stand in shells reserving their spelled
    // counts once, and the unclaimed pieces, the
    // claimed merge and the blocked spans spell no
    // list a segment or writer beside them, where
    // twenty-six allocations and 4,000 bytes stood
    // fresh beside them.
    assert_eq!(
        count(&summary, "mixed_list_allocs="),
        7,
        "mixed inner list allocations first round: {summary}"
    );
    assert_eq!(
        count(&summary, "mixed_list_bytes="),
        1240,
        "mixed inner list bytes first round: {summary}"
    );
    assert_eq!(
        count(&summary, "mixed_list_reused="),
        0,
        "no mixed shell stands whole first round: {summary}"
    );
    // The row and cover temporaries a round whole:
    // descriptor and surface rows, geometries and
    // candidates generate where walked, crop and byte
    // cover judge by standing arrays and cursors, and
    // the one covered list reserves its exact upper
    // bound in a standing shell and merges in place,
    // where 125 allocations and 59,816 bytes stood
    // fresh beside them.
    assert_eq!(
        count(&summary, "row_cover_allocs="),
        3,
        "row cover allocations first round: {summary}"
    );
    assert_eq!(
        count(&summary, "row_cover_bytes="),
        1600,
        "row cover bytes first round: {summary}"
    );
    assert_eq!(
        count(&summary, "row_cover_reused="),
        5,
        "five covered lists reuse the standing shell: {summary}"
    );

    // The same shapes at fresh addresses build their
    // inner lists whole again and answer from the
    // pooled shells with no second allocation beside
    // them.
    round(&mut guest, 0x100_0000, "inner lists again");
    let summary = guest.summary();
    assert_eq!(
        count(&summary, "inner_list_allocs="),
        7,
        "the shells stand across scenes: {summary}"
    );
    assert_eq!(
        count(&summary, "inner_list_bytes="),
        416,
        "later inner list allocation bytes: {summary}"
    );
    assert_eq!(
        count(&summary, "inner_list_reused="),
        3,
        "three later lists reuse the shells whole: {summary}"
    );
    // The same overlay shapes at fresh addresses
    // spell into the shells the first round's plans
    // returned whole, the diagonal's refused crop
    // attempt included, and planning takes both
    // standing judgements again: no second overlay
    // allocation stands beside the first round's.
    assert_eq!(
        count(&summary, "overlay_allocs="),
        12,
        "the overlay shells stand across scenes: {summary}"
    );
    assert_eq!(
        count(&summary, "overlay_bytes="),
        15264,
        "no second overlay list allocation bytes: {summary}"
    );
    assert_eq!(
        count(&summary, "overlay_shared="),
        4,
        "planning takes both standing overlays again: {summary}"
    );
    assert_eq!(
        count(&summary, "overlay_reused="),
        4,
        "all four later overlay lists reuse the shells whole: {summary}"
    );
    // The same plan shapes at fresh addresses spell
    // every list into a standing shell whole: no
    // second plan list allocation stands beside the
    // first round's.
    assert_eq!(
        count(&summary, "plan_list_allocs="),
        2,
        "the plan shells stand across scenes: {summary}"
    );
    assert_eq!(
        count(&summary, "plan_list_bytes="),
        256,
        "no second plan list allocation bytes: {summary}"
    );
    assert_eq!(
        count(&summary, "plan_list_reused="),
        6,
        "all four later plan lists reuse the shells whole: {summary}"
    );
    // The same mixed shape at fresh addresses spells
    // its inner lists into the standing shells whole:
    // three allocations where a shell fell short of
    // the later judgement beside four lists a
    // standing capacity answered whole, where
    // sixty-three allocations and 10,112 bytes stood
    // fresh across both rounds beside them.
    assert_eq!(
        count(&summary, "mixed_list_allocs="),
        10,
        "the mixed shells stand across scenes: {summary}"
    );
    assert_eq!(
        count(&summary, "mixed_list_bytes="),
        2600,
        "mixed inner list bytes across both rounds: {summary}"
    );
    assert_eq!(
        count(&summary, "mixed_list_reused="),
        4,
        "four later mixed lists reuse the shells whole: {summary}"
    );
    // The same row and cover shapes at fresh
    // addresses generate their rows where walked and
    // answer every later covered list from the
    // standing shell whole, where 290 allocations and
    // 149,872 bytes stood fresh across both rounds
    // beside them.
    assert_eq!(
        count(&summary, "row_cover_allocs="),
        3,
        "the covered shell stands across scenes: {summary}"
    );
    assert_eq!(
        count(&summary, "row_cover_bytes="),
        1600,
        "no second row cover allocation bytes: {summary}"
    );
    assert_eq!(
        count(&summary, "row_cover_reused="),
        13,
        "eight later covered lists reuse the shell whole: {summary}"
    );
}

/// A repeated planning binding of one overlay
/// descriptor answers from the standing judgement
/// whole past the first take: extraction spells the
/// crops or byte groups once, every planning binding
/// of the scene shares that spelling into a pooled
/// shell beside it instead of the first take
/// consuming it and later bindings walking the rows
/// and surfaces again, and a later binding refusing
/// downstream of the overlay refuses by the same
/// name over the shared lists. The same shapes at
/// fresh addresses answer from the pooled shells
/// with no second allocation, as the reference shape
/// holds its surface state in its cache instead of
/// gathering it afresh. Pixels stand exact against
/// the proven chain either way.
#[test]
fn a_repeated_planning_binding_shares_the_standing_overlay_whole() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let clear = [0.0, 0.0, 0.0, 1.0];
    let mut guest = GuestRecorder::open().expect("guest opens");
    let count = |summary: &str, name: &str| -> u64 {
        summary
            .split_whitespace()
            .find_map(|word| word.strip_prefix(name))
            .unwrap_or_else(|| panic!("summary count {name}: {summary}"))
            .parse()
            .expect("summary count number")
    };
    let sized = |mut shape: RenderScene, width: u32, height: u32| {
        let target = shape.target.as_mut().expect("target");
        target.width = width;
        target.height = height;
        target.stride_px = width;
        for draw in &mut shape.draws {
            let viewport = [
                width as f32 / 2.0,
                width as f32 / 2.0,
                height as f32 / 2.0,
                -(height as f32) / 2.0,
                0.5,
                0.5,
            ];
            draw.viewport = viewport;
            draw.gxp.as_mut().expect("gxp").viewport = viewport;
        }
        shape
    };
    // A window over two retained surfaces at `base`,
    // sampled by three draws of one scene whole: its
    // bytes gather direct from both beside each.
    let window = |base: u32| {
        let mut lower = at_addr(
            scene(vec![eligible(draw([0.0, 0.0, 1.0, 1.0]))]),
            base + 0x40,
        );
        lower.target.as_mut().expect("target").height = 2;
        let mut sample = eligible(textured_draw(2, 0.125, 0.875));
        let gxp = sample.gxp.as_mut().expect("gxp");
        let mut vertices = gxp.vertices.to_vec();
        for (corner, v) in [0.125f32, 0.125, 0.875, 0.875].into_iter().enumerate() {
            let at = corner * 32 + 20;
            vertices[at..at + 4].copy_from_slice(&v.to_le_bytes());
        }
        gxp.vertices = vertices.into();
        let tex = &mut std::sync::Arc::make_mut(&mut gxp.textures)[0].tex;
        tex.data_addr = base + 0x10;
        tex.width = 4;
        tex.height = 4;
        tex.row_bytes = 32;
        tex.base_format = 0x0c;
        tex.guest_bytes_unwritten = true;
        tex.rgba = Texels::ready([255, 255, 0, 255].repeat(4 * 4));
        vec![
            at_addr(scene(vec![eligible(textured_draw(2, 0.25, 0.75))]), base),
            lower,
            at_addr(
                scene(vec![sample.clone(), sample.clone(), sample]),
                base + 0x4000,
            ),
        ]
    };
    // The diagonal sampled overlay past the crop cap
    // at `base`, sampled by three draws whole: its
    // byte group paints the meeting segments beside
    // each.
    let diagonal = |base: u32| {
        let mut sample = eligible(textured_draw(2, 0.0, 1.0));
        let gxp = sample.gxp.as_mut().expect("gxp");
        let mut vertices = gxp.vertices.to_vec();
        for (corner, v) in [0.0f32, 0.0, 1.0, 1.0].into_iter().enumerate() {
            let at = corner * 32 + 20;
            vertices[at..at + 4].copy_from_slice(&v.to_le_bytes());
        }
        gxp.vertices = vertices.into();
        let tex = &mut std::sync::Arc::make_mut(&mut gxp.textures)[0].tex;
        tex.data_addr = base;
        tex.width = 40;
        tex.height = 40;
        tex.row_bytes = 164;
        tex.base_format = 0x0c;
        tex.guest_bytes_unwritten = true;
        tex.rgba = Texels::ready([255, 255, 0, 255].repeat(40 * 40));
        vec![
            sized(
                at_addr(scene(vec![eligible(textured_draw(2, 0.25, 0.75))]), base),
                40,
                40,
            ),
            sized(
                at_addr(
                    scene(vec![sample.clone(), sample.clone(), sample]),
                    base + 0x4_0000,
                ),
                40,
                40,
            ),
        ]
    };
    let run = |guest: &mut GuestRecorder, chain: &[RenderScene], cap: u32, what: &str| {
        let proven = drawn(proven_chain(
            &mut GxmSceneRenderer::new(&device),
            &device,
            chain,
            clear,
            cap,
        ));
        let ours = guest
            .execute_chain(chain, clear, cap)
            .unwrap_or_else(|why| panic!("{what} refounded refused {why:?}"));
        assert_same_targets(&ours, &proven, what);
    };
    let round = |guest: &mut GuestRecorder, shift: u32, what: &str| {
        run(guest, &window(0x20_0000 + shift), 64, what);
        run(guest, &diagonal(0x30_0000 + shift), 4096, what);
    };

    round(&mut guest, 0, "repeated overlay first");
    let summary = guest.summary();
    // Each descriptor stands three planning bindings
    // whole beside extraction's three asks: the
    // standing judgement answers every one, the
    // first two sharing their lists into pooled
    // shells reserving exact once and the last
    // taking the standing lists whole, seven exact
    // reserves and 2,400 bytes where the first take
    // consumed the judgement and the later bindings
    // rebuilt their lists by growth in fifteen
    // allocations and 6,912 bytes beside it, six
    // shared asks standing where ten stand whole;
    // extraction dedup and the fronts answer the
    // repeated draws before the overlay is asked,
    // so two shared asks stand in the reconciled tree.
    // The serving plan replays whole beside them, so
    // the later bindings spell no overlay list at
    // all: one exact reserve of 192 bytes stands
    // where thirteen allocations of 6,528 bytes and
    // two shell reuses stood.
    assert_eq!(
        count(&summary, "overlay_shared="),
        2,
        "extraction and planning share every repeated ask: {summary}"
    );
    assert_eq!(
        count(&summary, "plan_list_allocs="),
        1,
        "repeated overlay plan list allocations first round: {summary}"
    );
    assert_eq!(
        count(&summary, "plan_list_bytes="),
        192,
        "repeated overlay plan list bytes first round: {summary}"
    );
    assert_eq!(
        count(&summary, "plan_list_reused="),
        0,
        "repeated overlay plan list reuses first round: {summary}"
    );

    // The same repeated shapes at fresh addresses
    // spell into the shells the first round's plans
    // and standing judgements returned whole: no
    // second allocation stands beside the first
    // round's, every later list reusing its shell.
    round(&mut guest, 0x100_0000, "repeated overlay again");
    let summary = guest.summary();
    assert_eq!(
        count(&summary, "overlay_shared="),
        4,
        "every repeated ask shares again: {summary}"
    );
    assert_eq!(
        count(&summary, "plan_list_allocs="),
        1,
        "the repeated overlay shells stand across scenes: {summary}"
    );
    assert_eq!(
        count(&summary, "plan_list_bytes="),
        192,
        "no second repeated overlay plan list bytes: {summary}"
    );
    assert_eq!(
        count(&summary, "plan_list_reused="),
        1,
        "every later repeated list reuses its shell: {summary}"
    );

    // A later binding of the window descriptor
    // declaring a mip chain no guest levels spell
    // refuses downstream of the shared crops by the
    // same name the rebuilt crops refused under,
    // the first binding planning whole beside it.
    let mut refusing = window(0x120_0000);
    let sample_scene = refusing.last_mut().expect("sample scene");
    sample_scene.draws.truncate(2);
    let tex = &mut std::sync::Arc::make_mut(
        &mut sample_scene.draws[1]
            .gxp
            .as_mut()
            .expect("gxp")
            .textures,
    )[0]
        .tex;
    tex.levels = 2;
    tex.guest_mips = None;
    assert!(matches!(
        guest.execute_chain(&refusing, clear, 64),
        Err(GuestError::Refused { detail, .. })
            if detail == "mip descriptor over retained colour without a guest chain"
    ));
    let summary = guest.summary();
    assert_eq!(
        count(&summary, "overlay_shared="),
        7,
        "the refusing binding shares the standing crops whole: {summary}"
    );
    assert_eq!(
        count(&summary, "plan_list_allocs="),
        2,
        "the refusing binding rebuilds no overlay list beside it: {summary}"
    );
}

/// A serving or staged plan stands in pooled shells
/// whole beside the plan it copies: the staged
/// skeleton and the held serving key share their
/// crops, byte groups, injections, upload copies and
/// source lists into shells a retired serving or a
/// cleared staged entry returned, reserving exact
/// once, and the texels a proof spells whole - the
/// guest levels by their decode handle, a clear by
/// its spelling - drop from the held key instead of
/// cloning beside it, as the reference shape holds
/// its surface state in its cache instead of
/// gathering it afresh. Changed levels and a changed
/// clear build their own serving whole, a mip
/// descriptor no guest chain spells refuses by the
/// same name, and pixels stand exact against the
/// proven chain either way.
#[test]
fn serving_and_staged_plan_clones_stand_in_pooled_shells() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let mut renderer = GxmSceneRenderer::new(&device);
    let count = |summary: &str, name: &str| -> u64 {
        summary
            .split_whitespace()
            .find_map(|word| word.strip_prefix(name))
            .unwrap_or_else(|| panic!("summary count {name}: {summary}"))
            .parse()
            .expect("summary count number")
    };
    let run = |guest: &mut GuestRecorder,
               renderer: &mut GxmSceneRenderer,
               chain: &[RenderScene],
               clear: [f32; 4],
               what: &str| {
        let ours = guest
            .execute_chain(chain, clear, 64)
            .unwrap_or_else(|why| panic!("{what} refounded refused {why:?}"));
        let proven = drawn(proven_chain(renderer, &device, chain, clear, 64));
        assert_same_targets(&ours, &proven, what);
    };
    // A 4x5 grace reader over the writer's 8x4
    // surface carrying the guest's own levels, as
    // the staged-once shape spells it: one crop, two
    // upload copies and 100 staged texels whole.
    let reader = |level: [u8; 4]| {
        let mut sample = eligible(textured_draw(2, 0.25, 0.75));
        let tex =
            &mut std::sync::Arc::make_mut(&mut sample.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.key = 0x5eed_0000 + u64::from(level[0]);
        tex.data_addr = 0x4000;
        tex.width = 4;
        tex.height = 5;
        tex.row_bytes = 32;
        tex.base_format = 0x0c;
        tex.swizzle = 0;
        tex.levels = 3;
        tex.mip_filter = 1;
        tex.min_filter_linear = true;
        tex.mag_filter_linear = true;
        tex.lod_min = 2;
        tex.guest_bytes_unwritten = true;
        tex.rgba = Texels::ready([0, 0, 255, 255].repeat(20));
        let mips = level.repeat(5);
        tex.guest_mips = Some(vitars_platform::gpu::GuestMips {
            levels: 3,
            bytes: mips.len(),
            texels: Texels::ready(mips),
        });
        sample
    };
    let grace = |level: [u8; 4]| {
        let sample = reader(level);
        vec![
            at_addr(scene(vec![eligible(draw([1.0, 0.0, 0.0, 1.0]))]), 0x4000),
            at_addr(scene(vec![sample.clone(), sample.clone(), sample]), 0x8000),
        ]
    };
    let clear = [0.0, 0.0, 0.0, 1.0];
    run(
        &mut guest,
        &mut renderer,
        &grace([9, 99, 199, 255]),
        clear,
        "serving plan clone first",
    );
    let summary = guest.summary();
    // The staged skeleton clones its crop and copies
    // and the serving key its crop, copies and colour
    // source whole, four exact reserves and 184
    // bytes beside the copy shell a deduped binding
    // returned, where the clones allocated beside them
    // and the key cloned the 100 proof-spelled texels
    // in a sixth allocation of 332 bytes whole.
    assert_eq!(
        count(&summary, "serving_plan_allocs="),
        4,
        "serving plan clone allocations first: {summary}"
    );
    assert_eq!(
        count(&summary, "serving_plan_bytes="),
        184,
        "serving plan clone bytes first: {summary}"
    );
    assert_eq!(
        count(&summary, "serving_plan_reused="),
        1,
        "serving plan clone reuses first: {summary}"
    );

    // The same chain again: the writer retires the
    // pooled serving into the graveyard the finish
    // flushes, so its crop and colour shells stand
    // for the chain after, and this chain's serving
    // clone reserves those two lists beside the
    // shells the staged clear and a deduped binding
    // returned whole.
    run(
        &mut guest,
        &mut renderer,
        &grace([9, 99, 199, 255]),
        clear,
        "serving plan clone again",
    );
    let summary = guest.summary();
    assert_eq!(
        count(&summary, "serving_plan_allocs="),
        6,
        "the retired serving shells stand for the next chain: {summary}"
    );
    assert_eq!(
        count(&summary, "serving_plan_bytes="),
        272,
        "only the graveyard-held lists reserve again: {summary}"
    );
    assert_eq!(
        count(&summary, "serving_plan_reused="),
        4,
        "the returned shells reuse whole beside them: {summary}"
    );

    // Changed guest levels under the same window
    // build their own serving whole from the returned
    // shells, never the pooled one's levels.
    run(
        &mut guest,
        &mut renderer,
        &grace([200, 30, 60, 255]),
        clear,
        "serving plan clone changed levels",
    );
    let summary = guest.summary();
    assert_eq!(
        count(&summary, "serving_plan_allocs="),
        6,
        "changed levels clone no list afresh: {summary}"
    );
    assert_eq!(
        count(&summary, "serving_plan_reused="),
        9,
        "changed levels reuse every shell: {summary}"
    );

    // A self-window clear reader stages its clear
    // texels once and the held key drops them under
    // the clear proof whole: no list and no texel
    // clones beside the empty staged skeleton. The
    // window again loads the surface the first
    // chain retained and crops it whole, its colour
    // source list reserving once beside the shells
    // the pooled servings still hold.
    let clear_window = || {
        let mut sample = eligible(textured_draw(2, 0.25, 0.75));
        let tex =
            &mut std::sync::Arc::make_mut(&mut sample.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = 0x1000;
        tex.width = 8;
        tex.height = 4;
        tex.row_bytes = 32;
        tex.base_format = 0x0c;
        tex.guest_bytes_unwritten = true;
        tex.rgba = Texels::ready([255, 255, 0, 255].repeat(32));
        vec![at_addr(
            scene(vec![sample.clone(), sample.clone(), sample]),
            0x1000,
        )]
    };
    run(
        &mut guest,
        &mut renderer,
        &clear_window(),
        [0.5, 0.25, 0.0, 0.5],
        "serving plan clone clear",
    );
    run(
        &mut guest,
        &mut renderer,
        &clear_window(),
        [0.25, 0.5, 0.75, 0.5],
        "serving plan clone changed clear",
    );
    let summary = guest.summary();
    assert_eq!(
        count(&summary, "serving_plan_allocs="),
        7,
        "the clear proof drops the key texels whole: {summary}"
    );
    assert_eq!(
        count(&summary, "serving_plan_bytes="),
        312,
        "no clear texel clone bytes: {summary}"
    );

    // A mip descriptor over the retained window no
    // guest chain spells refuses by the same name
    // over the shared lists, cloning nothing beside
    // the refusal.
    let mut refusing = grace([9, 99, 199, 255]);
    let tex = &mut std::sync::Arc::make_mut(
        &mut refusing[1].draws[0].gxp.as_mut().expect("gxp").textures,
    )[0]
    .tex;
    tex.guest_mips = None;
    assert!(matches!(
        guest.execute_chain(&refusing, clear, 64),
        Err(GuestError::Refused { detail, .. })
            if detail == "mip descriptor over retained colour without a guest chain"
    ));
    let summary = guest.summary();
    assert_eq!(
        count(&summary, "serving_plan_allocs="),
        7,
        "the refusing binding clones no list beside it: {summary}"
    );
}

/// One resident miss's staged texels stand in a
/// pooled shell whole: sixteen distinct textures
/// whose decode identity changes every pass miss
/// the resident cache every pass, as a dynamic
/// texture or one a small cache evicted does, and
/// their texel blocks return where the finish
/// proved nothing submitted names them, so the
/// second pass stages the same shape into the
/// standing shells instead of allocating and
/// zeroing a whole texture a miss afresh and
/// dropping it at the finish, as the reference
/// shape stages its uploads through standing
/// staging instead of gathering a heap block a
/// miss afresh. Changed colours over the reused
/// shells spell no stale texel whole, pixels stand
/// exact against the proven chain either way, and
/// a mip descriptor no guest chain spells refuses
/// by the same name beside them.
#[test]
fn resident_miss_texels_stand_in_pooled_shells_across_passes() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let mut renderer = GxmSceneRenderer::new(&device);
    let count = |summary: &str, name: &str| -> u64 {
        summary
            .split_whitespace()
            .find_map(|word| word.strip_prefix(name))
            .unwrap_or_else(|| panic!("summary count {name}: {summary}"))
            .parse()
            .expect("summary count number")
    };
    let shape = |base: u8| {
        let draws = (0..16u32)
            .map(|at| {
                let mut sample = eligible(textured_draw(2, 0.25, 0.75));
                let tex =
                    &mut std::sync::Arc::make_mut(&mut sample.gxp.as_mut().expect("gxp").textures)
                        [0]
                    .tex;
                tex.key = 0x5eed + u64::from(at);
                tex.data_addr = 0x2_0000 + at * 0x1_0000;
                tex.width = 64;
                tex.height = 64;
                tex.row_bytes = 256;
                tex.rgba = Texels::ready(
                    [
                        base.wrapping_add((at * 8) as u8),
                        base.wrapping_add(40).wrapping_add((at * 4) as u8),
                        base.wrapping_add(80),
                        255,
                    ]
                    .repeat(64 * 64),
                );
                sample
            })
            .collect();
        vec![scene(draws)]
    };
    let clear = [0.0, 0.0, 0.0, 1.0];
    for (chain, what) in [
        (shape(10), "texel shells first"),
        (shape(160), "texel shells reused"),
    ] {
        let ours = guest
            .execute_chain(&chain, clear, 64)
            .unwrap_or_else(|why| panic!("{what} refounded refused {why:?}"));
        let proven = drawn(proven_chain(&mut renderer, &device, &chain, clear, 64));
        assert_same_targets(&ours, &proven, what);
    }
    let summary = guest.summary();
    assert_eq!(
        count(&summary, "tex_staged="),
        2 * 16 * 64 * 64 * 4,
        "every pass misses and stages whole: {summary}"
    );
    assert_eq!(
        count(&summary, "texel_allocs="),
        16,
        "texels reserve once a miss shape: {summary}"
    );
    assert_eq!(
        count(&summary, "texel_bytes="),
        16 * 64 * 64 * 4,
        "texel capacity bytes exact: {summary}"
    );
    assert_eq!(
        count(&summary, "texel_reused="),
        16,
        "the second pass reuses every texel shell: {summary}"
    );

    // A mip descriptor over a retained window no
    // guest chain spells refuses by the same name
    // over the standing shells.
    let mut sample = eligible(textured_draw(2, 0.25, 0.75));
    let tex = &mut std::sync::Arc::make_mut(&mut sample.gxp.as_mut().expect("gxp").textures)[0].tex;
    tex.data_addr = 0x4000;
    tex.width = 4;
    tex.height = 5;
    tex.row_bytes = 32;
    tex.base_format = 0x0c;
    tex.levels = 3;
    tex.mip_filter = 1;
    tex.guest_bytes_unwritten = true;
    tex.rgba = Texels::ready([0, 0, 255, 255].repeat(20));
    let refusing = vec![
        at_addr(scene(vec![eligible(draw([1.0, 0.0, 0.0, 1.0]))]), 0x4000),
        at_addr(scene(vec![sample]), 0x8000),
    ];
    assert!(matches!(
        guest.execute_chain(&refusing, clear, 64),
        Err(GuestError::Refused { detail, .. })
            if detail == "mip descriptor over retained colour without a guest chain"
    ));
}

/// One pass's scene lists stand in pooled shells
/// whole: the linked judgement and destination
/// answer each rasterising draw stands under, the
/// dual-source verdict beside them and the written
/// rectangles the reader judgement walks return
/// where planning spent them, so the same shape
/// again reserves nothing beside the shells it
/// reuses, as the reference shape holds its
/// per-draw state across passes instead of
/// gathering a heap list a pass afresh. Changed
/// texture coordinates over the reused shells
/// spell no stale judgement whole, pixels stand
/// exact against the proven chain either way, and
/// a mip descriptor no guest chain spells refuses
/// by the same name beside them.
#[test]
fn scene_lists_stand_in_pooled_shells_across_passes() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let mut renderer = GxmSceneRenderer::new(&device);
    let count = |summary: &str, name: &str| -> u64 {
        summary
            .split_whitespace()
            .find_map(|word| word.strip_prefix(name))
            .unwrap_or_else(|| panic!("summary count {name}: {summary}"))
            .parse()
            .expect("summary count number")
    };
    let shape = |u: f32, v: f32| {
        let sample = eligible(textured_draw(2, u, v));
        vec![scene((0..64).map(|_| sample.clone()).collect())]
    };
    let clear = [0.0, 0.0, 0.0, 1.0];
    for (chain, what) in [
        (shape(0.25, 0.75), "scene list shells first"),
        (shape(0.75, 0.25), "scene list shells reused"),
    ] {
        let ours = guest
            .execute_chain(&chain, clear, 64)
            .unwrap_or_else(|why| panic!("{what} refounded refused {why:?}"));
        let proven = drawn(proven_chain(&mut renderer, &device, &chain, clear, 64));
        assert_same_targets(&ours, &proven, what);
    }
    let summary = guest.summary();
    assert_eq!(
        count(&summary, "scene_list_allocs="),
        4,
        "scene lists reserve once a pass shape: {summary}"
    );
    assert_eq!(
        count(&summary, "scene_list_bytes="),
        64 * (std::mem::size_of::<Option<LinkedJudgement>>()
            + std::mem::size_of::<Option<DestAnswer>>()
            + std::mem::size_of::<(f32, f32, f32, f32)>()
            + std::mem::size_of::<bool>()) as u64,
        "scene list capacity bytes exact: {summary}"
    );
    assert_eq!(
        count(&summary, "scene_list_reused="),
        4,
        "the second pass reuses every scene list shell: {summary}"
    );

    // A mip descriptor over a retained window no
    // guest chain spells refuses by the same name
    // over the standing shells.
    let mut sample = eligible(textured_draw(2, 0.25, 0.75));
    let tex = &mut std::sync::Arc::make_mut(&mut sample.gxp.as_mut().expect("gxp").textures)[0].tex;
    tex.data_addr = 0x4000;
    tex.width = 4;
    tex.height = 5;
    tex.row_bytes = 32;
    tex.base_format = 0x0c;
    tex.levels = 3;
    tex.mip_filter = 1;
    tex.guest_bytes_unwritten = true;
    tex.rgba = Texels::ready([0, 0, 255, 255].repeat(20));
    let refusing = vec![
        at_addr(scene(vec![eligible(draw([1.0, 0.0, 0.0, 1.0]))]), 0x4000),
        at_addr(scene(vec![sample]), 0x8000),
    ];
    assert!(matches!(
        guest.execute_chain(&refusing, clear, 64),
        Err(GuestError::Refused { detail, .. })
            if detail == "mip descriptor over retained colour without a guest chain"
    ));
}

/// Extraction's own judgement and answer lists stand
/// in pooled shells whole: the linked judgement and
/// destination answer each scene draw stands under
/// return where planning spent them, sharing the
/// scene lists' pools beside them, so the same shape
/// again reserves nothing beside the shells it
/// reuses, as the reference shape holds its per-draw
/// state across passes instead of gathering a heap
/// list a pass afresh. Changed texture coordinates
/// over the reused shells spell no stale judgement
/// whole, pixels stand exact against the proven
/// chain either way, and a mip descriptor no guest
/// chain spells refuses by the same name beside them.
#[test]
fn extraction_lists_stand_in_pooled_shells_across_passes() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let mut renderer = GxmSceneRenderer::new(&device);
    let count = |summary: &str, name: &str| -> u64 {
        summary
            .split_whitespace()
            .find_map(|word| word.strip_prefix(name))
            .unwrap_or_else(|| panic!("summary count {name}: {summary}"))
            .parse()
            .expect("summary count number")
    };
    let shape = |u: f32, v: f32| {
        let sample = eligible(textured_draw(2, u, v));
        vec![scene((0..64).map(|_| sample.clone()).collect())]
    };
    let clear = [0.0, 0.0, 0.0, 1.0];
    for (chain, what) in [
        (shape(0.25, 0.75), "extraction list shells first"),
        (shape(0.75, 0.25), "extraction list shells reused"),
    ] {
        let ours = guest
            .execute_chain(&chain, clear, 64)
            .unwrap_or_else(|why| panic!("{what} refounded refused {why:?}"));
        let proven = drawn(proven_chain(&mut renderer, &device, &chain, clear, 64));
        assert_same_targets(&ours, &proven, what);
    }
    let summary = guest.summary();
    assert_eq!(
        count(&summary, "extraction_list_allocs="),
        2,
        "extraction lists reserve once a pass shape: {summary}"
    );
    assert_eq!(
        count(&summary, "extraction_list_bytes="),
        64 * (std::mem::size_of::<Option<LinkedJudgement>>()
            + std::mem::size_of::<Option<DestAnswer>>()) as u64,
        "extraction list capacity bytes exact: {summary}"
    );
    assert_eq!(
        count(&summary, "extraction_list_reused="),
        2,
        "the second pass reuses every extraction list shell: {summary}"
    );
    assert_eq!(
        count(&summary, "scene_list_reused="),
        4,
        "the scene lists beside them still reuse whole: {summary}"
    );

    // A mip descriptor over a retained window no
    // guest chain spells refuses by the same name
    // over the standing shells.
    let mut sample = eligible(textured_draw(2, 0.25, 0.75));
    let tex = &mut std::sync::Arc::make_mut(&mut sample.gxp.as_mut().expect("gxp").textures)[0].tex;
    tex.data_addr = 0x4000;
    tex.width = 4;
    tex.height = 5;
    tex.row_bytes = 32;
    tex.base_format = 0x0c;
    tex.levels = 3;
    tex.mip_filter = 1;
    tex.guest_bytes_unwritten = true;
    tex.rgba = Texels::ready([0, 0, 255, 255].repeat(20));
    let refusing = vec![
        at_addr(scene(vec![eligible(draw([1.0, 0.0, 0.0, 1.0]))]), 0x4000),
        at_addr(scene(vec![sample]), 0x8000),
    ];
    assert!(matches!(
        guest.execute_chain(&refusing, clear, 64),
        Err(GuestError::Refused { detail, .. })
            if detail == "mip descriptor over retained colour without a guest chain"
    ));
}

/// A real-shaped chain whole: eight scenes of thirty
/// draws alternating two retained targets, the shape a
/// title's frame stands in. The pass owns its
/// attachment transitions, so no explicit barrier
/// stands around a scene's attachments, and one
/// distinct body places once for the chain however
/// many draws name it; pixels stand exact against the
/// proven chain.
#[test]
fn a_real_shaped_chain_stands_few_barriers_and_one_body() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let count = |summary: &str, name: &str| -> u64 {
        summary
            .split_whitespace()
            .find_map(|word| word.strip_prefix(name))
            .expect("summary count")
            .parse()
            .expect("summary count number")
    };
    let one = eligible(draw([0.25, 0.5, 0.75, 1.0]));
    let chain: Vec<RenderScene> = (0..8)
        .map(|scene_at| {
            at_addr(
                scene((0..30).map(|_| one.clone()).collect()),
                if scene_at % 2 == 0 { 0x4000 } else { 0x8000 },
            )
        })
        .collect();
    let targets = guest
        .execute_chain(&chain, [0.0, 0.0, 0.0, 1.0], 16)
        .expect("real-shaped chain");
    let summary = guest.summary();
    assert!(
        count(&summary, "barriers=") <= 8,
        "attachment transitions ride the pass: {summary}"
    );
    assert!(
        count(&summary, "body_arena_bytes=") <= 64 * 1024,
        "one distinct body places once: {summary}"
    );
    let mut renderer = GxmSceneRenderer::new(&device);
    let proven = drawn(proven_chain(
        &mut renderer,
        &device,
        &chain,
        [0.0, 0.0, 0.0, 1.0],
        16,
    ));
    assert_eq!(targets.len(), proven.len(), "target count");
    for (ours, proven) in targets.iter().zip(&proven) {
        assert_eq!(ours.rgba, &*proven.rgba, "real-shaped pixels");
    }
}

/// One draw as a real title hands it over: the same
/// programs, attributes and geometry allocations, but
/// fresh SA bank and texture-set allocations whose
/// contents move draw to draw, as capture snapshots
/// them. Extraction and the uniform body judge the
/// shape and the descriptor, never the allocation, so
/// a chain of these replays one judgement a pass
/// instead of judging every draw whole.
fn fresh_banks_draw(one: &GxmDraw, seed: u8) -> GxmDraw {
    let mut draw = one.clone();
    let gxp = draw.gxp.as_mut().expect("gxp");
    let mut vert_sa = gxp.vert_sa.to_vec();
    if let Some(byte) = vert_sa.get_mut(0) {
        *byte = seed;
    }
    gxp.vert_sa = vert_sa.into();
    let mut frag_sa = gxp.frag_sa.to_vec();
    if let Some(byte) = frag_sa.get_mut(0) {
        *byte = seed.wrapping_add(1);
    }
    gxp.frag_sa = frag_sa.into();
    gxp.textures = std::sync::Arc::from(&*gxp.textures);
    gxp.vertex_textures = std::sync::Arc::from(&*gxp.vertex_textures);
    draw
}

#[test]
fn fresh_bank_allocations_replay_extraction() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let count = |summary: &str, name: &str| -> u64 {
        summary
            .split_whitespace()
            .find_map(|word| word.strip_prefix(name))
            .expect("summary count")
            .parse()
            .expect("summary count number")
    };
    let one = eligible(textured_draw(2, 0.25, 0.75));
    let draws: Vec<_> = (0..64).map(|at| fresh_banks_draw(&one, at as u8)).collect();
    let chain: Vec<_> = (0..4)
        .map(|pass| at_addr(scene(draws.clone()), 0x10000 + pass * 0x1000))
        .collect();
    let mut guest = GuestRecorder::open().expect("guest opens");
    let ours = guest.execute_chain(&chain, [0.0; 4], 64).expect("chain");
    let summary = guest.summary();
    // The counters stand process-wide, so a parallel
    // test can only add: this chain alone replays 252
    // draws and judges four, one a pass, however fresh
    // each draw's bank and texture-set allocations are.
    assert!(
        count(&summary, "extract_draw_hits=") >= 252,
        "fresh allocations replay extraction: {summary}"
    );
    // The shape front answers words, state and the
    // pair key whole beside extraction: one shape
    // judges once, every later draw replays it, and
    // the resident texture plan judged on the first
    // draw stands for the chain whole.
    assert!(
        count(&summary, "shape_front_hits=") >= 252,
        "fresh allocations replay the shape: {summary}"
    );
    assert!(
        count(&summary, "shape_front_misses=") <= 4,
        "one shape judges once a pass at most: {summary}"
    );
    assert_eq!(
        count(&summary, "tex_plan_misses="),
        1,
        "one resident texture plan judges once: {summary}"
    );
    let mut renderer = GxmSceneRenderer::new(&device);
    let proven = drawn(proven_chain(&mut renderer, &device, &chain, [0.0; 4], 64));
    assert_same_targets(&ours, &proven, "fresh bank extraction replay");

    // Fresh banks a chain fill the seen maps past
    // their cap with bodies no later chain names:
    // the trim drops the unnamed whole instead of
    // sorting the map a chain, nothing fresh stands
    // resident, and the pixels stand exact however
    // many chains of them ran.
    for round in 0..40u8 {
        let draws: Vec<_> = (0..64)
            .map(|at| fresh_banks_draw(&one, round.wrapping_add(at as u8)))
            .collect();
        let chain: Vec<_> = (0..4)
            .map(|pass| at_addr(scene(draws.clone()), 0x10000 + pass * 0x1000))
            .collect();
        let ours = guest.execute_chain(&chain, [0.0; 4], 64).expect("fresh chain");
        assert_same_targets(&ours, &proven, "fresh bank chains past the seen cap");
    }
    let summary = guest.summary();
    assert!(
        count(&summary, "body_resident=") <= 4,
        "fresh banks never stand resident: {summary}"
    );
    // The resident texture memo and the shape stand
    // across chains whole, re-proved at every
    // replay: forty chains judge neither again.
    assert_eq!(
        count(&summary, "tex_plan_misses="),
        1,
        "resident texture plan stands across chains: {summary}"
    );
    // Each draw stage's sampler list stands in a
    // pooled shell whole: forty chains of 288 draws
    // take their fragment lists from shells a
    // finished chain returned, not a fresh allocation
    // a draw. The counters stand process-wide, so a
    // parallel test can only add beside it.
    assert!(
        count(&summary, "sampler_list_reused=") >= 288,
        "sampler lists stand in pooled shells: {summary}"
    );
    assert!(
        count(&summary, "shape_front_misses=") <= 4,
        "shape stands across chains: {summary}"
    );
    // A shared bank after the fresh flood still
    // promotes resident at its second naming whole.
    let draws: Vec<_> = (0..64).map(|_| one.clone()).collect();
    let chain: Vec<_> = (0..4)
        .map(|pass| at_addr(scene(draws.clone()), 0x10000 + pass * 0x1000))
        .collect();
    let ours = guest.execute_chain(&chain, [0.0; 4], 64).expect("shared chain");
    assert_same_targets(&ours, &proven, "shared banks after fresh flood");
    let arenas = count(&guest.summary(), "body_arenas=");
    let ours = guest.execute_chain(&chain, [0.0; 4], 64).expect("shared chain");
    assert_same_targets(&ours, &proven, "shared banks after fresh flood");
    let summary = guest.summary();
    assert_eq!(
        count(&summary, "body_arenas="),
        arenas,
        "shared banks promote resident after fresh flood: {summary}"
    );

    // A draw differing in one state word judges its
    // own shape beside the standing one: the depth
    // bias word separates it whole, its pixels stand
    // exact against the proven chain, and the shape
    // beside it replays untouched.
    let misses = count(&guest.summary(), "shape_front_misses=");
    let mut biased = one.clone();
    biased.gxp.as_mut().expect("gxp").depth_bias = (1, 0);
    let draws: Vec<_> = (0..64)
        .map(|at| {
            if at % 2 == 0 {
                one.clone()
            } else {
                biased.clone()
            }
        })
        .collect();
    let chain: Vec<_> = (0..4)
        .map(|pass| at_addr(scene(draws.clone()), 0x10000 + pass * 0x1000))
        .collect();
    let ours = guest.execute_chain(&chain, [0.0; 4], 64).expect("biased chain");
    let proven_biased = drawn(proven_chain(&mut renderer, &device, &chain, [0.0; 4], 64));
    assert_same_targets(&ours, &proven_biased, "differing state word judges its own shape");
    assert_eq!(
        count(&guest.summary(), "shape_front_misses="),
        misses + 1,
        "one differing state word judges once: {}",
        guest.summary()
    );

    // A draw whose descriptor differs in one word
    // judges on its own beside the replayed shape: an
    // address mode past the guest's eight refuses the
    // chain whole, never replaying its neighbour's
    // clean judgement.
    let mut bad = fresh_banks_draw(&one, 7);
    std::sync::Arc::make_mut(&mut bad.gxp.as_mut().expect("gxp").textures)[0]
        .tex
        .addr_mode_u = 9;
    let chain = vec![at_addr(scene(vec![one.clone(), bad]), 0x10000)];
    let mut guest = GuestRecorder::open().expect("guest opens");
    assert!(
        guest.execute_chain(&chain, [0.0; 4], 64).is_err(),
        "a differing descriptor refuses on its own judgement"
    );
}

/// Per-draw planning shape as a real title hands it
/// over, run explicitly: four passes of 72 textured
/// draws with fresh SA and texture-set allocations
/// every chain, beside the same chain over shared
/// allocations. Prices planning on lavapipe only; the
/// phone decides the felt gain.
#[test]
#[ignore = "bench: run with --ignored"]
fn bench_fresh_bank_draws() {
    let _knob = knob_read_lock();
    let Some(_device) = open_device() else { return };
    let one = eligible(textured_draw(2, 0.25, 0.75));
    let fresh_chain = |round: u8| -> Vec<RenderScene> {
        (0..4)
            .map(|pass| {
                let draws: Vec<_> = (0..72)
                    .map(|at| fresh_banks_draw(&one, round.wrapping_add(at as u8)))
                    .collect();
                at_addr(scene(draws), 0x10000 + pass * 0x1000)
            })
            .collect()
    };
    let mut guest = GuestRecorder::open().expect("guest opens");
    guest
        .execute_chain(&fresh_chain(0), [0.0; 4], 64)
        .expect("warmup");
    let rounds = 30u8;
    let mut elapsed = std::time::Duration::ZERO;
    for round in 0..rounds {
        let chain = fresh_chain(round);
        let start = std::time::Instant::now();
        guest.execute_chain(&chain, [0.0; 4], 64).expect("bench");
        elapsed += start.elapsed();
    }
    eprintln!(
        "fresh-bank draws x{rounds} (lavapipe only): {:?} ({:?}/chain); {}",
        elapsed,
        elapsed / u32::from(rounds),
        guest.summary()
    );
    let draws: Vec<_> = (0..72).map(|_| one.clone()).collect();
    let chain: Vec<_> = (0..4)
        .map(|pass| at_addr(scene(draws.clone()), 0x10000 + pass * 0x1000))
        .collect();
    let mut guest = GuestRecorder::open().expect("guest opens");
    guest.execute_chain(&chain, [0.0; 4], 64).expect("warmup");
    let start = std::time::Instant::now();
    for _ in 0..rounds {
        guest.execute_chain(&chain, [0.0; 4], 64).expect("bench");
    }
    let elapsed = start.elapsed();
    eprintln!(
        "shared-bank draws x{rounds} (lavapipe only): {:?} ({:?}/chain); {}",
        elapsed,
        elapsed / u32::from(rounds),
        guest.summary()
    );
}

/// Two consecutive draws whose descriptor contents
/// stand identical share one set of descriptor sets,
/// their SA banks differing only in the dynamic
/// offset the bind carries: the second draw must
/// still bind, or it reads the first draw's bank
/// whole and paints its colour instead of its own.
#[test]
fn shared_sets_bind_at_each_draws_own_bank() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let (vprog, fprog) = uniform_pair();
    let uniform = |colour: [f32; 4]| {
        let mut one = eligible(draw([1.0, 0.0, 0.0, 1.0]));
        let gxp = one.gxp.as_mut().expect("gxp");
        gxp.vprog = vprog.clone().into();
        gxp.fprog = fprog.clone().into();
        let mut sa = vec![0u8; 128];
        for (at, value) in colour.into_iter().enumerate() {
            sa[64 + at * 4..68 + at * 4].copy_from_slice(&value.to_le_bytes());
        }
        gxp.vert_sa = sa.clone().into();
        gxp.frag_sa = sa.into();
        one
    };
    // Green, then blue over the same triangle: the
    // standing picture is blue whole.
    let chain = vec![at_addr(
        scene(vec![
            uniform([0.0, 1.0, 0.0, 1.0]),
            uniform([0.0, 0.0, 1.0, 1.0]),
        ]),
        0x10000,
    )];
    let mut guest = GuestRecorder::open().expect("guest opens");
    let ours = guest.execute_chain(&chain, [0.0; 4], 64).expect("chain");
    let mut renderer = GxmSceneRenderer::new(&device);
    let proven = drawn(proven_chain(&mut renderer, &device, &chain, [0.0; 4], 64));
    assert_same_targets(&ours, &proven, "shared sets at each draw's own bank");
    assert_eq!(
        &ours[0].rgba[..4],
        &[0, 0, 255, 255],
        "the second draw paints its own bank: {:?}",
        &ours[0].rgba[..4]
    );
}

/// The plan split beside `plan_ms` whole: every scene
/// stands counted under setup, extraction and judgement,
/// every draw under each draw family, and the family
/// times sum back to the plan total they split, so a
/// phone log names the dominant family instead of one
/// total alone.
#[test]
fn summary_splits_plan_ms_by_family() {
    let _knob = knob_read_lock();
    let Some(_device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let chain = vec![
        at_addr(
            scene(vec![
                eligible(draw([1.0, 0.0, 0.0, 1.0])),
                eligible(textured_draw(2, 0.25, 0.75)),
            ]),
            0x1000,
        ),
        at_addr(scene(vec![eligible(draw([0.0, 0.0, 1.0, 1.0]))]), 0x8000),
    ];
    guest
        .execute_chain(&chain, [0.0, 0.0, 0.0, 1.0], 64)
        .expect("chain records");
    let summary = guest.summary();
    for (family, calls) in [
        ("plan_setup", 2),
        ("plan_extract", 2),
        ("plan_judge", 2),
        ("plan_link", 3),
        ("plan_window", 3),
        ("plan_shape", 3),
        ("plan_geom", 3),
        ("plan_tex", 3),
        ("plan_uniform", 3),
        ("plan_draw_other", 3),
    ] {
        assert_eq!(
            summary_count(&summary, &format!("{family}_calls")),
            calls,
            "{family} calls: {summary}"
        );
    }
    let ms = |name: &str| {
        summary
            .split_whitespace()
            .find_map(|word| word.strip_prefix(name)?.strip_prefix('='))
            .unwrap_or_else(|| panic!("summary names {name}: {summary}"))
            .parse::<f64>()
            .expect("millisecond number")
    };
    let split: f64 = [
        "plan_setup_ms",
        "plan_extract_ms",
        "plan_judge_ms",
        "plan_link_ms",
        "plan_window_ms",
        "plan_shape_ms",
        "plan_geom_ms",
        "plan_tex_ms",
        "plan_uniform_ms",
        "plan_draw_other_ms",
    ]
    .iter()
    .map(|name| ms(name))
    .sum();
    let plan = ms("plan_ms");
    assert!(
        (split - plan).abs() <= 1.0,
        "family split {split:.1}ms stands beside plan_ms {plan:.1}ms: {summary}"
    );
}

/// The opened device's format answers stand fixed
/// whole, so planning asks the driver each one once:
/// a second identical chain adds no physical-device
/// format query, however many scenes judge their
/// depth and colour formats and however many draws
/// judge the destination copy beside them.
#[test]
fn device_format_answers_stand_asked_once() {
    let _knob = knob_read_lock();
    let Some(_device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let draws: Vec<_> = (0..16)
        .map(|_| eligible(draw([1.0, 0.0, 0.0, 1.0])))
        .collect();
    let chain = vec![
        at_addr(scene(draws.clone()), 0x1000),
        at_addr(scene(draws), 0x8000),
    ];
    guest
        .execute_chain(&chain, [0.0, 0.0, 0.0, 1.0], 64)
        .expect("first chain records");
    let first = summary_count(&guest.summary(), "device_format_queries");
    assert!(first > 0, "planning asks the device: {}", guest.summary());
    guest
        .execute_chain(&chain, [0.0, 0.0, 0.0, 1.0], 64)
        .expect("second chain records");
    assert_eq!(
        summary_count(&guest.summary(), "device_format_queries"),
        first,
        "second chain re-asks the device: {}",
        guest.summary()
    );
}

/// Plan-family audit at the phone load shape, run
/// explicitly: eight scenes and 274 draws a chain -
/// the shape a Mali log prices at about 7.9 scenes and
/// 274 draws - mixing plain, blended and textured
/// draws over 75 distinct textures, so the summary's
/// plan split names the dominant CPU prep family at
/// real load instead of one total. Host lavapipe: it
/// bounds host planning cost and says nothing about
/// phone frame time.
#[test]
#[ignore = "bench: run with --ignored"]
fn bench_plan_families_at_phone_load() {
    let _knob = knob_read_lock();
    let Some(_device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let clear = [0.0, 0.0, 0.0, 1.0];
    // Programs and attributes stand shared by capture
    // design on a real title, so the templates clone:
    // a fresh program allocation a draw would price
    // extraction misses no phone chain pays.
    // Geometry at a real draw's size: 192 vertices and
    // 288 indices a draw, where the fixture quad's
    // three vertices price no packing a phone pays.
    let expand = |mut draw: GxmDraw| {
        let gxp = draw.gxp.as_mut().expect("gxp");
        let row = gxp.vertex_stride as usize;
        let rows = gxp.vertices.len() / row;
        let mut vertices = Vec::with_capacity(row * 192);
        for at in 0..192 {
            vertices.extend_from_slice(&gxp.vertices[(at % rows) * row..(at % rows + 1) * row]);
        }
        gxp.vertices = vertices.into();
        gxp.indices = (0..288u32)
            .flat_map(|at| (at % 192).to_le_bytes())
            .collect::<Vec<_>>()
            .into();
        gxp.index_count = 288;
        draw
    };
    let textured_template = expand(eligible(textured_draw(2, 0.25, 0.75)));
    let plain_template = expand(eligible(draw([1.0, 0.0, 0.0, 1.0])));
    let blended_template = expand(blended([0.0, 0.0, 1.0, 0.5]));
    // Vertex, index and bank allocations stand fresh a
    // draw on a real title, however shared its programs
    // stand: a cloned allocation would price front
    // hits no phone chain pays.
    let freshen = |mut draw: GxmDraw| {
        let gxp = draw.gxp.as_mut().expect("gxp");
        gxp.vertices = gxp.vertices.to_vec().into();
        gxp.indices = gxp.indices.to_vec().into();
        gxp.vert_sa = vec![0u8; 512].into();
        gxp.frag_sa = vec![0u8; 512].into();
        draw
    };
    // One decode allocation a distinct texture, shared
    // by every binding of it, as a captured title's
    // decode cache hands the same handle whole.
    let slot_texels: Vec<Texels> = (0..75)
        .map(|slot| Texels::ready(vec![slot as u8; 64 * 64 * 4]))
        .collect();
    let mut at = 0usize;
    let mut chain = Vec::new();
    for scene_at in 0..8 {
        let count = if scene_at < 6 { 34 } else { 35 };
        let mut draws = Vec::new();
        for _ in 0..count {
            let draw = match at % 3 {
                0 => {
                    let mut sample = freshen(textured_template.clone());
                    let tex = &mut std::sync::Arc::make_mut(
                        &mut sample.gxp.as_mut().expect("gxp").textures,
                    )[0]
                        .tex;
                    let slot = (at / 3) % 75;
                    tex.key = 0x5eed + slot as u64;
                    tex.data_addr = 0x40_0000 + slot as u32 * 0x1_0000;
                    tex.width = 64;
                    tex.height = 64;
                    tex.row_bytes = 256;
                    tex.rgba = slot_texels[slot].clone();
                    sample
                }
                1 => freshen(plain_template.clone()),
                _ => freshen(blended_template.clone()),
            };
            draws.push(draw);
            at += 1;
        }
        chain.push(at_addr(scene(draws), 0x1000 + scene_at as u32 * 0x8000));
    }
    assert_eq!(at, 274, "phone load draw count");
    guest.execute_chain(&chain, clear, 16).expect("warmup");
    let before = guest.summary();
    let rounds = 20;
    let start = std::time::Instant::now();
    for _ in 0..rounds {
        guest.execute_chain(&chain, clear, 16).expect("bench chain");
    }
    let elapsed = start.elapsed();
    let after = guest.summary();
    let ms = |summary: &str, name: &str| {
        summary
            .split_whitespace()
            .find_map(|word| word.strip_prefix(name)?.strip_prefix('='))
            .unwrap_or_else(|| panic!("summary names {name}"))
            .parse::<f64>()
            .expect("millisecond number")
    };
    let per_chain = |name: &str| (ms(&after, name) - ms(&before, name)) / rounds as f64;
    eprintln!(
        "plan families at phone load x{rounds} (lavapipe only, 8 scenes, 274 draws): \
         wall {:.2}ms/chain plan={:.2} setup={:.2} extract={:.2} judge={:.2} link={:.2} \
         window={:.2} shape={:.2} geom={:.2} tex={:.2} uniform={:.2} draw_other={:.2} \
         record={:.2} build={:.2} record_pass={:.2} submit={:.2} extract_hits={:.0} extract_misses={:.0} link_judgements={:.0} link_shared={:.0} tex_hits={:.0} tex_misses={:.0} format_queries={:.0}",
        elapsed.as_secs_f64() * 1000.0 / rounds as f64,
        per_chain("plan_ms"),
        per_chain("plan_setup_ms"),
        per_chain("plan_extract_ms"),
        per_chain("plan_judge_ms"),
        per_chain("plan_link_ms"),
        per_chain("plan_window_ms"),
        per_chain("plan_shape_ms"),
        per_chain("plan_geom_ms"),
        per_chain("plan_tex_ms"),
        per_chain("plan_uniform_ms"),
        per_chain("plan_draw_other_ms"),
        per_chain("record_ms"),
        per_chain("build_ms"),
        per_chain("record_pass_ms"),
        per_chain("submit_ms"),
        per_chain("extract_draw_hits"),
        per_chain("extract_draw_misses"),
        per_chain("link_judgements"),
        per_chain("link_shared"),
        per_chain("tex_plan_hits"),
        per_chain("tex_plan_misses"),
        per_chain("device_format_queries"),
    );
}
