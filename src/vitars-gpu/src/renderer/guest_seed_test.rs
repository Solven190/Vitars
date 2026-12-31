//! The overlay seed on a real device, written from
//! zero for the refounded renderer: a chain pass
//! composing over a surface an earlier pass in its
//! chain wrote into its tight rows, past the exact
//! image, starts from the earlier surfaces' overlay
//! copied into its retained picture in record order,
//! over the transparent-zero base where the grace
//! answers the rest. Blended, destination-reading and
//! replacing passes seed alike, as the proven chain
//! seeds them, at whatever guest pitch the target
//! spells; a required seed no spelling serves exact
//! refuses whole under ChainShape, a surface an
//! earlier chain left standing is no seed writer, and
//! a pass whose draws all skip records its start where
//! a later pass reads its surface and skips exact
//! where nothing does.
//! Compared byte for byte against the proven chain on
//! lavapipe. Skips where no Vulkan device opens, unless
//! `VITARS_REQUIRE_VULKAN` requires one.

use super::super::present::Scaling;
use vitars_platform::knobs::PresentFilter;
use super::*;
use super::tests::{at_addr, eligible};
use crate::vulkan::oracle_fixtures::{
    dest_fragment, draw, knob_read_lock, open_device, scene, vertices_at,
};
use crate::vulkan::{Device, GxmChainOutcome, GxmSceneRenderer};
use vitars_platform::gpu::{GxmDraw, RegionClip};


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
    assert_same_chain_cap(guest, renderer, device, chain, clear, 64, what);
}

fn assert_same_chain_cap(
    guest: &mut GuestRecorder,
    renderer: &mut GxmSceneRenderer,
    device: &Device,
    chain: &[RenderScene],
    clear: [f32; 4],
    cap: u32,
    what: &str,
) {
    let proven = match renderer
        .draw_chain(device, chain, clear, cap)
        .expect("proven chain")
    {
        GxmChainOutcome::Drawn(targets) => targets,
        GxmChainOutcome::Ineligible(reason) => {
            panic!("{what}: proven chain refused {}", reason.as_str())
        }
    };
    let ours = guest
        .execute_chain(chain, clear, cap)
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
    // A wider-stride target the overlay covers whole
    // seeds at its guest pitch: its tight rows walk
    // diagonally through the two surfaces under it, the
    // picture standing tight at the raster extent,
    // blended, replacing and multisampled alike; a
    // stride under the width prices its pitch at the
    // width whole, as the proven chain prices it.
    let blue = at_addr(scene(vec![eligible(draw([0.0, 0.0, 1.0, 1.0]))]), 0x1080);
    shapes.push((
        "wider stride covered blended",
        vec![
            red.clone(),
            blue.clone(),
            sized(at_addr(scene(vec![blended(green)]), 0x1000), 8, 4, 16),
        ],
    ));
    shapes.push((
        "wider stride covered replacing strip",
        vec![
            red.clone(),
            blue.clone(),
            sized(
                at_addr(scene(strip([0.0, 1.0, 0.0, 1.0], true)), 0x1000),
                8,
                4,
                16,
            ),
        ],
    ));
    let mut wider_msaa = sized(at_addr(scene(vec![blended(green)]), 0x1000), 8, 4, 16);
    {
        let target = wider_msaa.target.as_mut().expect("target");
        target.multisample = 2;
        target.msaa_downscale = true;
    }
    shapes.push((
        "wider stride covered msaa blended",
        vec![red.clone(), blue.clone(), wider_msaa],
    ));
    shapes.push((
        "narrower stride covered blended",
        vec![
            red.clone(),
            sized(at_addr(scene(vec![blended(green)]), 0x1000), 8, 4, 4),
        ],
    ));
    // A texel-unaligned composition seeds byte-shifted
    // exactly as guest memory lies, at every byte
    // offset, blended and replacing alike; the
    // two-tone writer proves the shift carries across
    // texels, and a destination reader reads the
    // shifted picture as its operand.
    for (what, addr) in [
        ("unaligned one blended", 0x1001),
        ("unaligned two blended", 0x1002),
        ("unaligned three blended", 0x1003),
    ] {
        shapes.push((
            what,
            vec![red.clone(), at_addr(scene(vec![blended(green)]), addr)],
        ));
    }
    shapes.push((
        "unaligned replacing strip",
        vec![
            red.clone(),
            at_addr(scene(strip([0.0, 1.0, 0.0, 1.0], true)), 0x1002),
        ],
    ));
    shapes.push((
        "two-tone unaligned strip",
        vec![
            at_addr(
                scene(
                    [
                        strip([1.0, 0.0, 0.0, 1.0], true),
                        strip([0.0, 0.0, 1.0, 1.0], false),
                    ]
                    .concat(),
                ),
                0x1000,
            ),
            at_addr(scene(strip([0.0, 1.0, 0.0, 1.0], true)), 0x1002),
        ],
    ));
    let mut unaligned_reader = eligible(draw([0.0, 1.0, 0.0, 0.0]));
    unaligned_reader.gxp.as_mut().expect("gxp").fprog = dest_fragment().into();
    shapes.push((
        "destination reader unaligned",
        vec![red.clone(), at_addr(scene(vec![unaligned_reader]), 0x1002)],
    ));
    // The byte seed over the zero grace: the wider
    // writer's pitch padding answers zero where the
    // unaligned rows cross it, never the clear.
    shapes.push((
        "unaligned over grace padding",
        vec![
            sized(red.clone(), 8, 4, 16),
            at_addr(scene(vec![blended(green)]), 0x1002),
        ],
    ));
    // A narrower-stride writer seeds over at its
    // stored-width pitch, blended and replacing alike.
    shapes.push((
        "narrower stride writer blended",
        vec![
            sized(red.clone(), 8, 8, 4),
            at_addr(scene(vec![blended(green)]), 0x1000),
        ],
    ));
    shapes.push((
        "narrower stride writer replacing strip",
        vec![
            sized(red.clone(), 8, 8, 4),
            at_addr(scene(strip([0.0, 1.0, 0.0, 1.0], true)), 0x1000),
        ],
    ));
    // The exact surface under a smaller writer, then
    // an unaligned composition over both: the byte
    // groups paint in record order, the writer's blue
    // standing over the red where it painted.
    shapes.push((
        "unaligned after smaller writer blended",
        vec![
            red.clone(),
            sized(
                at_addr(scene(strip([0.0, 0.0, 1.0, 1.0], true)), 0x1000),
                4,
                4,
                4,
            ),
            at_addr(scene(vec![blended(green)]), 0x1002),
        ],
    ));
    // A multisampled unaligned composition seeds the
    // picture in bytes and contracts it into every
    // sample.
    let mut unaligned_msaa = at_addr(scene(vec![blended(green)]), 0x1002);
    {
        let target = unaligned_msaa.target.as_mut().expect("target");
        target.multisample = 2;
        target.msaa_downscale = true;
    }
    shapes.push(("unaligned msaa blended", vec![red.clone(), unaligned_msaa]));
    // A raw grid unaligned over two writers seeds its
    // stored grid in bytes, contracts per sample and
    // expands back under the strip after it.
    let mut unaligned_raw = sized(at_addr(scene(vec![blended(green)]), 0x1002), 4, 4, 8);
    {
        let target = unaligned_raw.target.as_mut().expect("target");
        target.multisample = 2;
        target.msaa_downscale = false;
    }
    shapes.push((
        "unaligned raw covered blended",
        vec![
            red.clone(),
            at_addr(scene(vec![eligible(draw([0.0, 0.0, 1.0, 1.0]))]), 0x1080),
            unaligned_raw,
            sized(
                at_addr(scene(strip([0.0, 0.0, 1.0, 1.0], false)), 0x1000),
                8,
                8,
                8,
            ),
        ],
    ));

    // An empty pass produces no pass at all, whatever
    // surface it names: offset into the retained
    // surface, another surface whole, before the drawn
    // passes or between them, and carrying depth bits
    // no drawn pass would act on, it skips exact and
    // the composition after it seeds as if it never
    // stood.
    let mut empty_storing = at_addr(scene(vec![]), 0x1010);
    empty_storing.depth_addr = 0x9000;
    empty_storing.zls_control = 0x4;
    shapes.push((
        "empty offset pass",
        vec![
            red.clone(),
            at_addr(scene(vec![]), 0x1010),
            at_addr(scene(vec![blended(green)]), 0x1000),
        ],
    ));
    shapes.push((
        "empty other before",
        vec![at_addr(scene(vec![]), 0x3000), red.clone()],
    ));
    shapes.push((
        "empty other middle",
        vec![
            red.clone(),
            at_addr(scene(vec![]), 0x3000),
            at_addr(scene(vec![blended(green)]), 0x1000),
        ],
    ));
    shapes.push((
        "empty storing middle",
        vec![
            red.clone(),
            empty_storing,
            at_addr(scene(vec![blended(green)]), 0x1000),
        ],
    ));
    let mut empty_depth = at_addr(scene(vec![]), 0x1010);
    empty_depth.depth_addr = 0x9000;
    empty_depth.zls_control = 0x6;
    empty_depth.depth_extent = Some((8, 4));
    shapes.push((
        "empty depth extent middle",
        vec![
            red.clone(),
            empty_depth,
            at_addr(scene(vec![blended(green)]), 0x1000),
        ],
    ));
    let mut empty_targetless = scene(vec![]);
    empty_targetless.target = None;
    shapes.push((
        "empty targetless middle",
        vec![
            red.clone(),
            empty_targetless,
            at_addr(scene(vec![blended(green)]), 0x1000),
        ],
    ));

    for (what, chain) in &shapes {
        let mut guest = GuestRecorder::open().expect("guest opens");
        let mut renderer = GxmSceneRenderer::new(&device);
        assert_same_chain(&mut guest, &mut renderer, &device, chain, clear, what);
    }

    // An overlay past the crop cap seeds whole as byte
    // segments: the diagonal pitch walks each row a
    // texel further through the surface under it, some
    // eighty rectangles where the cap carries 64, the
    // last row standing in the grace past its end.
    let mut diagonal_writer = sized(red.clone(), 40, 40, 40);
    let mut diagonal_over = sized(at_addr(scene(vec![blended(green)]), 0x1000), 40, 40, 41);
    for shape in [&mut diagonal_writer, &mut diagonal_over] {
        for draw in &mut shape.draws {
            draw.viewport = [20.0, 20.0, 20.0, -20.0, 0.5, 0.5];
            draw.gxp.as_mut().expect("gxp").viewport = draw.viewport;
        }
    }
    let chain = vec![diagonal_writer, diagonal_over];
    let mut guest = GuestRecorder::open().expect("guest opens");
    let mut renderer = GxmSceneRenderer::new(&device);
    assert_same_chain_cap(
        &mut guest,
        &mut renderer,
        &device,
        &chain,
        clear,
        4096,
        "diagonal past crop cap blended",
    );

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

    // A wider-stride surface standing alone retains at
    // its guest pitch and the exact pass after it loads
    // that picture whole, chain after chain.
    let mut guest = GuestRecorder::open().expect("guest opens");
    let mut renderer = GxmSceneRenderer::new(&device);
    assert_same_chain(
        &mut guest,
        &mut renderer,
        &device,
        &[sized(
            at_addr(scene(vec![eligible(draw([1.0, 0.0, 0.0, 1.0]))]), 0x1000),
            8,
            4,
            16,
        )],
        clear,
        "wider stride alone",
    );
    assert_same_chain(
        &mut guest,
        &mut renderer,
        &device,
        &[sized(
            at_addr(scene(vec![blended(green)]), 0x1000),
            8,
            4,
            16,
        )],
        clear,
        "wider stride exact load",
    );

    // A wider-stride final no writeback names presents
    // its tight picture in place: no bytes stand behind
    // it on either chain and the final image names the
    // guest pitch whole.
    let chain = [sized(
        at_addr(scene(vec![eligible(draw([1.0, 0.0, 0.0, 1.0]))]), 0x1000),
        8,
        4,
        16,
    )];
    let mut guest = GuestRecorder::open().expect("guest opens");
    let mut renderer = GxmSceneRenderer::new(&device);
    let proven = match renderer
        .draw_chain(&device, &chain, clear, 0)
        .expect("proven chain")
    {
        GxmChainOutcome::Drawn(targets) => targets,
        GxmChainOutcome::Ineligible(reason) => {
            panic!("wider final: proven refused {}", reason.as_str())
        }
    };
    assert!(
        proven.last().expect("proven final").rgba.is_empty(),
        "wider final proven bytes dropped"
    );
    let ours = guest
        .execute_chain(&chain, clear, 0)
        .expect("wider final refounded draws");
    let ours = ours.last().expect("refounded final");
    assert!(ours.rgba.is_empty(), "wider final bytes dropped");
    assert_eq!(
        ours.final_image.map(|image| image.stride_px),
        Some(16),
        "wider final image names its pitch"
    );

    // A raw grid at the raster stride under a later
    // writer seeds whole: its pitch prices beside the
    // stored width, the seeded picture contracts per
    // sample, and the byte-kind final presents its
    // grid resolved whole, texel for texel against
    // the proven resolved picture.
    let blue = at_addr(scene(vec![eligible(draw([0.0, 0.0, 1.0, 1.0]))]), 0x1080);
    let mut raw_raster = sized(at_addr(scene(vec![blended(green)]), 0x1000), 4, 4, 4);
    {
        let target = raw_raster.target.as_mut().expect("target");
        target.multisample = 2;
        target.msaa_downscale = false;
    }
    let chain = vec![red.clone(), blue, raw_raster];
    let mut guest = GuestRecorder::open().expect("guest opens");
    let mut renderer = GxmSceneRenderer::new(&device);
    let proven = match renderer
        .draw_chain(&device, &chain, clear, 64)
        .expect("proven chain")
    {
        GxmChainOutcome::Drawn(targets) => targets,
        GxmChainOutcome::Ineligible(reason) => {
            panic!("raw raster stride: proven refused {}", reason.as_str())
        }
    };
    let ours = guest
        .execute_chain(&chain, clear, 64)
        .expect("raw raster stride refounded draws");
    let proven_rgba = &proven.last().expect("proven final").rgba;
    let ours_final = ours.last().expect("refounded final");
    assert_eq!(proven_rgba.len(), 4 * 4 * 4, "raw resolved bytes");
    assert!(ours_final.rgba.is_empty(), "raw final bytes dropped");
    let image = ours_final.final_image.expect("raw final presents");
    assert_eq!(
        (image.stored_width, image.stored_height, image.stride_px),
        (8, 8, 4),
        "raw stored grid beside its guest stride"
    );
    let presented = guest
        .present_final_offscreen(
            clear,
            image,
            (ours_final.width, ours_final.height),
            Orientation::Identity,
            Scaling::Fit,
            PresentFilter::Nearest,
        )
        .expect("raw final presents");
    assert_eq!(
        presented.as_slice(),
        &**proven_rgba,
        "raw raster stride resolved picture"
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
        // A trailing empty pass naming another surface
        // whole than the presented pass - offset from
        // it, wider in stride at its address, smaller at
        // its address - leaves that surface's old
        // contents on screen and refuses whole on both
        // chains, where the same pass between drawn
        // passes skips exact.
        ("trailing empty offset", at_addr(scene(vec![]), 0x1010)),
        (
            "trailing empty wider stride",
            sized(at_addr(scene(vec![]), 0x1000), 8, 4, 16),
        ),
        (
            "trailing empty smaller",
            sized(at_addr(scene(vec![]), 0x1000), 4, 4, 4),
        ),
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

    // A raw grid wider than its stored extent, the
    // overlay covering it whole, refuses ChainShape on
    // both chains: the grid's pitch stands at its
    // stored width whole or not at all, where a stride
    // under it prices the pitch at the stored width
    // and draws.
    {
        let what = "raw wider than stored";
        let mut raw = sized(at_addr(scene(vec![blended(green)]), 0x1000), 4, 4, 16);
        {
            let target = raw.target.as_mut().expect("target");
            target.multisample = 2;
            target.msaa_downscale = false;
        }
        let chain = vec![
            red.clone(),
            at_addr(scene(vec![eligible(draw([0.0, 0.0, 1.0, 1.0]))]), 0x1080),
            raw,
        ];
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

    // The byte seed's own boundary, refused whole on
    // both chains: an unaligned writer no seed spells
    // over, an unaligned composition standing past
    // the grace, and a narrower-stride composition
    // whose rows run past the surface under it.
    for (what, chain) in [
        (
            "unaligned writer",
            vec![
                at_addr(scene(vec![eligible(draw([1.0, 0.0, 0.0, 1.0]))]), 0x1002),
                at_addr(scene(vec![blended(green)]), 0x1000),
            ],
        ),
        (
            "unaligned past grace",
            vec![red.clone(), at_addr(scene(vec![blended(green)]), 0x1072)],
        ),
        (
            "narrower stride composing tall",
            vec![
                red.clone(),
                sized(at_addr(scene(vec![blended(green)]), 0x1000), 8, 8, 4),
            ],
        ),
    ] {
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

    // A pass whose draws all skip records its start
    // where a later pass reads its surface - the seed
    // over the writer under it, the exact load, or the
    // clear its address spells - and skips exact where
    // nothing reads it, at whatever address it stands.
    // Zero indices, a partial primitive and a clip-all
    // draw skip alike; a depth load alone stands with
    // the clear, a depth store refuses whole, and a
    // start no seed spells refuses at the seed.
    let skipping = |addr: u32| {
        let mut shape =
            at_addr(scene(vec![eligible(draw([0.0, 1.0, 0.0, 1.0]))]), addr);
        shape.draws[0].gxp.as_mut().expect("gxp").index_count = 0;
        shape
    };
    let mut partial = skipping(0x1010);
    partial.draws[0].gxp.as_mut().expect("gxp").index_count = 2;
    let mut clipped =
        at_addr(scene(vec![eligible(draw([0.0, 1.0, 0.0, 1.0]))]), 0x1010);
    clipped.draws[0].region_clip.mode = RegionClip::ALL;
    let mut depth_load = skipping(0x1010);
    depth_load.depth_addr = 0x9000;
    depth_load.zls_control = 0x2;
    let mut msaa_skip = skipping(0x1010);
    {
        let target = msaa_skip.target.as_mut().expect("target");
        target.multisample = 2;
        target.msaa_downscale = true;
    }
    for (what, chain) in [
        (
            "skip offset read",
            vec![
                red.clone(),
                skipping(0x1010),
                at_addr(scene(vec![blended(green)]), 0x1000),
            ],
        ),
        (
            "skip exact read",
            vec![
                red.clone(),
                skipping(0x1000),
                at_addr(scene(vec![blended(green)]), 0x1000),
            ],
        ),
        (
            "skip exact clear read",
            vec![
                skipping(0x1000),
                at_addr(scene(vec![blended(green)]), 0x1000),
            ],
        ),
        (
            "partial primitive offset read",
            vec![
                red.clone(),
                partial,
                at_addr(scene(vec![blended(green)]), 0x1000),
            ],
        ),
        (
            "clip-all offset read",
            vec![
                red.clone(),
                clipped,
                at_addr(scene(vec![blended(green)]), 0x1000),
            ],
        ),
        (
            "skip depth load read",
            vec![
                red.clone(),
                depth_load,
                at_addr(scene(vec![blended(green)]), 0x1000),
            ],
        ),
        (
            "skip msaa read",
            vec![
                red.clone(),
                msaa_skip,
                at_addr(scene(vec![blended(green)]), 0x1000),
            ],
        ),
        (
            "skip offset unread",
            vec![
                red.clone(),
                skipping(0x1010),
                at_addr(
                    scene(vec![eligible(draw([0.0, 0.0, 1.0, 1.0]))]),
                    0x8000,
                ),
            ],
        ),
    ] {
        let mut renderer = GxmSceneRenderer::new(&device);
        let mut guest = GuestRecorder::open().expect("guest opens");
        assert_same_chain(&mut guest, &mut renderer, &device, &chain, clear, what);
    }
    let mut depth_store = skipping(0x1010);
    depth_store.depth_addr = 0x9000;
    depth_store.zls_control = 0x4;
    let mut raw_skip = skipping(0x1010);
    {
        let target = raw_skip.target.as_mut().expect("target");
        target.multisample = 2;
        target.msaa_downscale = false;
        target.stride_px = 16;
    }
    for (what, chain) in [
        (
            "skip offset seed short",
            vec![
                skipping(0x1010),
                at_addr(scene(vec![blended(green)]), 0x1000),
            ],
        ),
        (
            "skip depth store read",
            vec![
                red.clone(),
                depth_store,
                at_addr(scene(vec![blended(green)]), 0x1000),
            ],
        ),
        (
            "skip raw seed short",
            vec![
                red.clone(),
                raw_skip,
                at_addr(scene(vec![blended(green)]), 0x1000),
            ],
        ),
    ] {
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

    // A raw grid at the raster stride over the
    // exact-extent writer alone covers short at its
    // stored height and refuses ChainShape on both
    // chains; under a later writer both seed it whole
    // above.
    let mut raw_raster = sized(at_addr(scene(vec![blended(green)]), 0x1000), 4, 4, 4);
    {
        let target = raw_raster.target.as_mut().expect("target");
        target.multisample = 2;
        target.msaa_downscale = false;
    }
    let chain = vec![red.clone(), raw_raster];
    let mut renderer = GxmSceneRenderer::new(&device);
    assert_eq!(
        renderer
            .draw_chain(&device, &chain, clear, 64)
            .expect("proven chain"),
        GxmChainOutcome::Ineligible(IneligibleReason::ChainShape),
        "raw raster over exact writer proven family"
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
        "raw raster over exact writer refounded family"
    );
}

/// The multisample seed stands as the main pass's
/// first draw, not a separate fullscreen pass storing
/// the samples for the main pass to load back: a
/// depth-attached downscale composition and a raw
/// covered composition match the proven chain byte
/// for byte, and the summary splits the auxiliary
/// work by kind so a phone log prices each family.
#[test]
fn msaa_seed_in_pass_matches_proven_and_counts_aux_by_kind() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let clear = [0.0, 0.0, 0.0, 1.0];
    let red = at_addr(scene(vec![eligible(draw([1.0, 0.0, 0.0, 1.0]))]), 0x1000);
    let green = [0.0, 1.0, 0.0, 0.5];

    // Downscale composition over the exact surface,
    // depth attached beside the colour.
    let mut over = at_addr(scene(vec![blended(green)]), 0x1000);
    {
        let target = over.target.as_mut().expect("target");
        target.multisample = 2;
        target.msaa_downscale = true;
    }
    over.depth_addr = 0x14000;
    over.zls_control = 0x4;
    let mut guest = GuestRecorder::open().expect("guest opens");
    let mut renderer = GxmSceneRenderer::new(&device);
    assert_same_chain(
        &mut guest,
        &mut renderer,
        &device,
        &[red.clone(), over.clone()],
        clear,
        "msaa seed in pass with depth",
    );
    // The same composition mid-chain, a later writer
    // standing over its surface: the pass spelling
    // differs in the resolve's final layout alone, the
    // attachments a pipeline stands compatible with
    // whole the same, so the seed pipeline stands one.
    assert_same_chain(
        &mut guest,
        &mut renderer,
        &device,
        &[
            red.clone(),
            over,
            at_addr(scene(vec![eligible(draw([0.0, 0.0, 1.0, 1.0]))]), 0x1000),
        ],
        clear,
        "msaa seed in pass mid-chain",
    );
    let summary = guest.summary();
    for needle in [
        "aux_seed=2",
        "aux_pipelines=1",
        "aux_expand=0",
        "aux_resolve=0",
        "aux_convert=0",
        "aux_depth_convert=0",
        "aux_patch=0",
        "aux_patch_plane=0",
        "aux_patch_colour=0",
        "aux_depth_readback=0",
        "wait_present_ms=",
        "plan_ms=",
        "build_ms=",
        "record_pass_ms=",
        "submit_ms=",
        "direct_convert_fail=",
        "depth_direct_miss=",
    ] {
        assert!(summary.contains(needle), "summary names {needle}: {summary}");
    }

    // Raw covered composition: the seed crops paint
    // the samples inside the pass whole, no contract
    // seed standing, and the expansion writes the grid
    // back for the final load after it, both counted.
    let mut raw = sized(at_addr(scene(vec![blended(green)]), 0x1000), 4, 4, 8);
    {
        let target = raw.target.as_mut().expect("target");
        target.multisample = 2;
        target.msaa_downscale = false;
    }
    let mut guest = GuestRecorder::open().expect("guest opens");
    let mut renderer = GxmSceneRenderer::new(&device);
    assert_same_chain(
        &mut guest,
        &mut renderer,
        &device,
        &[
            red,
            at_addr(scene(vec![eligible(draw([1.0, 0.0, 0.0, 1.0]))]), 0x1080),
            raw,
            sized(
                at_addr(scene(strip([0.0, 0.0, 1.0, 1.0], false)), 0x1000),
                8,
                8,
                8,
            ),
        ],
        clear,
        "raw seed in pass",
    );
    let summary = guest.summary();
    assert!(
        summary.contains("aux_seed_crop=2"),
        "raw seed crops counted: {summary}"
    );
    assert!(summary.contains("aux_seed=2"), "raw seed counted: {summary}");
    assert!(
        summary.contains("aux_expand=1"),
        "raw expand counted: {summary}"
    );
}
