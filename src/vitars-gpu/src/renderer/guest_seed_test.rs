//! The overlay seed on a real device, written from
//! zero for the refounded renderer: a chain pass
//! composing over a surface an earlier pass in its
//! chain wrote into its tight rows, past the exact
//! image, starts from the earlier surfaces' overlay
//! copied into its retained picture in record order,
//! over the transparent-zero base where the grace
//! answers the rest. Blended, destination-reading and
//! replacing passes seed alike, as the proven chain
//! seeds them; a required seed no spelling serves
//! exact refuses whole under ChainShape, and a surface
//! an earlier chain left standing is no seed writer.
//! Compared byte for byte against the proven chain on
//! lavapipe. Skips where no Vulkan device opens, unless
//! `VITARS_REQUIRE_VULKAN` requires one.

use super::*;
use crate::vulkan::oracle_fixtures::{
    dest_fragment, draw, knob_read_lock, open_device, scene, vertices_at,
};
use crate::vulkan::{Device, GxmChainOutcome, GxmSceneRenderer};
use vitars_platform::gpu::{GxmDraw, RegionClip};

fn eligible(mut draw: GxmDraw) -> GxmDraw {
    let gxp = draw.gxp.as_mut().expect("gxp");
    gxp.depth_write = false;
    gxp.depth_func = 7 << 22;
    draw
}

fn at_addr(mut shape: RenderScene, addr: u32) -> RenderScene {
    shape.target.as_mut().expect("target").data_addr = addr;
    shape
}

fn blended(colour: [f32; 4]) -> GxmDraw {
    let mut draw = eligible(draw(colour));
    draw.gxp.as_mut().expect("gxp").blend_state = [15, 1, 1, 4, 5, 1, 5];
    draw
}

fn strip(colour: [f32; 4], left: bool) -> Vec<GxmDraw> {
    let (x0, x1) = if left { (-1.0, 0.0) } else { (0.0, 1.0) };
    [
        [
            [x0, -1.0, 0.0, 1.0],
            [x1, -1.0, 0.0, 1.0],
            [x0, 1.0, 0.0, 1.0],
        ],
        [
            [x1, -1.0, 0.0, 1.0],
            [x1, 1.0, 0.0, 1.0],
            [x0, 1.0, 0.0, 1.0],
        ],
    ]
    .into_iter()
    .map(|positions| {
        let mut d = eligible(draw(colour));
        d.gxp.as_mut().expect("gxp").vertices = vertices_at(positions, colour).into();
        d
    })
    .collect()
}

fn sized(mut shape: RenderScene, width: u32, height: u32, stride_px: u32) -> RenderScene {
    let target = shape.target.as_mut().expect("target");
    target.width = width;
    target.height = height;
    target.stride_px = stride_px;
    shape
}

/// Both chains drawn, target for target and byte for
/// byte at this cap, where every target names bytes.
fn assert_same_chain(
    guest: &mut GuestRecorder,
    renderer: &mut GxmSceneRenderer,
    device: &Device,
    chain: &[RenderScene],
    clear: [f32; 4],
    what: &str,
) {
    let proven = match renderer
        .draw_chain(device, chain, clear, 64)
        .expect("proven chain")
    {
        GxmChainOutcome::Drawn(targets) => targets,
        GxmChainOutcome::Ineligible(reason) => {
            panic!("{what}: proven chain refused {}", reason.as_str())
        }
    };
    let ours = guest
        .execute_chain(chain, clear, 64)
        .unwrap_or_else(|why| panic!("{what}: refounded chain refused {why:?}"));
    assert_eq!(ours.len(), proven.len(), "{what} target count");
    for (ours, proven) in ours.iter().zip(&proven) {
        assert_eq!(ours.data_addr, proven.data_addr, "{what} addr");
        assert_eq!(
            ours.rgba.as_slice(),
            &*proven.rgba,
            "{what} bytes at {:#x}",
            proven.data_addr
        );
    }
}

#[test]
fn overlapping_composition_seeds_the_overlay_pixel_exact() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let clear = [0.0, 0.0, 0.0, 1.0];
    let red = at_addr(scene(vec![eligible(draw([1.0, 0.0, 0.0, 1.0]))]), 0x1000);
    let green = [0.0, 1.0, 0.0, 0.5];

    // The blended shapes the verdict slice refused
    // whole: offset into the retained surface, where
    // the last row stands in the grace past its end
    // and seeds transparent zero there, and smaller at
    // its address, each composing over the retained
    // red instead of the clear.
    let mut shapes: Vec<(&str, Vec<RenderScene>)> = vec![
        (
            "offset blended",
            vec![red.clone(), at_addr(scene(vec![blended(green)]), 0x1010)],
        ),
        (
            "smaller blended",
            vec![
                red.clone(),
                sized(at_addr(scene(vec![blended(green)]), 0x1000), 4, 4, 4),
            ],
        ),
        // A replacing pass seeds alike: the seed stands
        // where its geometry does not paint, the right
        // half and the clipped rows keeping the red.
        (
            "offset replacing strip",
            vec![
                red.clone(),
                at_addr(scene(strip([0.0, 1.0, 0.0, 1.0], true)), 0x1010),
            ],
        ),
    ];
    let mut clipped = eligible(draw([0.0, 1.0, 0.0, 1.0]));
    clipped.region_clip = RegionClip {
        mode: RegionClip::INSIDE,
        rect: [0, 0, 1, 3],
    };
    shapes.push((
        "smaller replacing clipped",
        vec![
            red.clone(),
            sized(at_addr(scene(vec![clipped]), 0x1000), 4, 4, 4),
        ],
    ));
    // The exact surface under a later smaller writer:
    // the seed is the overlay of both, the writer's
    // blue standing over the red where it painted.
    shapes.push((
        "exact after smaller writer blended",
        vec![
            red.clone(),
            sized(
                at_addr(scene(strip([0.0, 0.0, 1.0, 1.0], true)), 0x1000),
                4,
                4,
                4,
            ),
            at_addr(scene(vec![blended(green)]), 0x1000),
        ],
    ));
    // Two adjacent surfaces under one taller target:
    // the overlay copies each in record order.
    shapes.push((
        "two surfaces tall blended",
        vec![
            red.clone(),
            at_addr(scene(vec![eligible(draw([0.0, 0.0, 1.0, 1.0]))]), 0x1080),
            sized(at_addr(scene(vec![blended(green)]), 0x1000), 8, 8, 8),
        ],
    ));
    // A destination reader offset into the surface
    // reads the seeded picture as its operand, in
    // place or split, never the clear.
    let mut reader = eligible(draw([0.0, 1.0, 0.0, 0.0]));
    reader.gxp.as_mut().expect("gxp").fprog = dest_fragment().into();
    shapes.push((
        "destination reader offset",
        vec![red.clone(), at_addr(scene(vec![reader]), 0x1010)],
    ));
    // The seed over a transparent surface carries its
    // alpha whole: blending over the clear texels
    // lands at half alpha on both chains.
    shapes.push((
        "seed alpha stands whole",
        vec![
            at_addr(scene(strip([1.0, 0.0, 0.0, 1.0], true)), 0x1000),
            sized(at_addr(scene(vec![blended(green)]), 0x1010), 4, 4, 4),
        ],
    ));
    // Multisampled compositions seed the picture and
    // contract it into every sample, offset and
    // smaller alike.
    for (what, mut over) in [
        (
            "msaa smaller blended",
            sized(at_addr(scene(vec![blended(green)]), 0x1000), 4, 4, 4),
        ),
        (
            "msaa offset blended",
            at_addr(scene(vec![blended(green)]), 0x1010),
        ),
    ] {
        let target = over.target.as_mut().expect("target");
        target.multisample = 2;
        target.msaa_downscale = true;
        shapes.push((what, vec![red.clone(), over]));
    }
    // A smaller pass over a raw grid writer seeds from
    // the grid's stored texels as guest bytes lie.
    let mut raw_writer = at_addr(scene(vec![eligible(draw([1.0, 0.0, 0.0, 1.0]))]), 0x1000);
    {
        let target = raw_writer.target.as_mut().expect("target");
        target.multisample = 2;
        target.msaa_downscale = false;
        target.stride_px = 16;
    }
    shapes.push((
        "smaller over raw grid writer",
        vec![
            raw_writer,
            sized(at_addr(scene(vec![blended(green)]), 0x1000), 4, 4, 4),
        ],
    ));
    // A raw target the overlay covers whole seeds its
    // grid, contracts per sample and expands back; the
    // strip over its stored extent reads the result.
    let mut raw = sized(at_addr(scene(vec![blended(green)]), 0x1000), 4, 4, 8);
    {
        let target = raw.target.as_mut().expect("target");
        target.multisample = 2;
        target.msaa_downscale = false;
    }
    shapes.push((
        "raw covered blended",
        vec![
            red.clone(),
            at_addr(scene(vec![eligible(draw([1.0, 0.0, 0.0, 1.0]))]), 0x1080),
            raw,
            sized(
                at_addr(scene(strip([0.0, 0.0, 1.0, 1.0], false)), 0x1000),
                8,
                8,
                8,
            ),
        ],
    ));

    for (what, chain) in &shapes {
        let mut guest = GuestRecorder::open().expect("guest opens");
        let mut renderer = GxmSceneRenderer::new(&device);
        assert_same_chain(&mut guest, &mut renderer, &device, chain, clear, what);
    }

    // A surface an earlier chain left standing is no
    // seed writer: the next chain's offset composition
    // blends over the clear on both chains, the exact
    // load and the sample answering a retained overlap
    // instead.
    let mut guest = GuestRecorder::open().expect("guest opens");
    let mut renderer = GxmSceneRenderer::new(&device);
    assert_same_chain(
        &mut guest,
        &mut renderer,
        &device,
        std::slice::from_ref(&red),
        clear,
        "cross-chain writer",
    );
    assert_same_chain(
        &mut guest,
        &mut renderer,
        &device,
        &[at_addr(scene(vec![blended(green)]), 0x1010)],
        clear,
        "cross-chain offset blends over the clear",
    );
}

#[test]
fn a_required_seed_no_spelling_serves_refuses_chain_shape() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let clear = [0.0, 0.0, 0.0, 1.0];
    let red = at_addr(scene(vec![eligible(draw([1.0, 0.0, 0.0, 1.0]))]), 0x1000);
    let green = [0.0, 1.0, 0.0, 0.5];

    // Wider in stride, half past the surface, before
    // it, and a raw grid the overlay covers short: the
    // proven chain refuses ChainShape and this chain
    // names the same family whole, blended and
    // replacing alike.
    let mut raw = sized(at_addr(scene(vec![blended(green)]), 0x1000), 4, 4, 8);
    {
        let target = raw.target.as_mut().expect("target");
        target.multisample = 2;
        target.msaa_downscale = false;
    }
    for (what, second) in [
        (
            "wider stride blended",
            sized(at_addr(scene(vec![blended(green)]), 0x1000), 8, 4, 16),
        ),
        (
            "wider stride replacing",
            sized(
                at_addr(scene(vec![eligible(draw([0.0, 1.0, 0.0, 1.0]))]), 0x1000),
                8,
                4,
                16,
            ),
        ),
        (
            "half offset blended",
            at_addr(scene(vec![blended(green)]), 0x1040),
        ),
        (
            "before the surface blended",
            at_addr(scene(vec![blended(green)]), 0x0ff0),
        ),
        ("raw covered short", raw),
    ] {
        let chain = vec![red.clone(), second];
        let mut renderer = GxmSceneRenderer::new(&device);
        assert_eq!(
            renderer
                .draw_chain(&device, &chain, clear, 64)
                .expect("proven chain"),
            GxmChainOutcome::Ineligible(IneligibleReason::ChainShape),
            "{what} proven family"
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
            "{what} refounded family"
        );
    }

    // Named divergences, pinned by shape: a
    // texel-unaligned offset seeds byte-shifted on the
    // proven chain and refuses ChainShape here, where
    // the crops spell texel-aligned rectangles alone;
    // an empty pass at an inexact address draws on the
    // proven chain and refuses whole here. Neither
    // paints bytes neither renderer spells.
    for (what, chain) in [
        (
            "unaligned offset blended",
            vec![red.clone(), at_addr(scene(vec![blended(green)]), 0x1002)],
        ),
        (
            "empty offset pass",
            vec![
                red.clone(),
                at_addr(scene(vec![]), 0x1010),
                at_addr(scene(vec![blended(green)]), 0x1000),
            ],
        ),
    ] {
        let mut renderer = GxmSceneRenderer::new(&device);
        assert!(
            matches!(
                renderer
                    .draw_chain(&device, &chain, clear, 64)
                    .expect("proven chain"),
                GxmChainOutcome::Drawn(_)
            ),
            "{what} proven draws"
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
            "{what} refounded refuses ChainShape named"
        );
    }
}
