//! Cube guest textures on a real device, written from
//! zero for the refounded renderer: six captured faces
//! sampled by direction, one flat face replicated over
//! a cube sampler, face 0 of a cube on a plain sampler,
//! gamma, guest-authored and generated mip chains and
//! the float seams uploading whole, in either stage.
//! Compared byte for byte against the expected renderer
//! on lavapipe, the expected outcome judged first for
//! every shape. Skips where no Vulkan device opens,
//! unless `VITARS_REQUIRE_VULKAN` requires one.

use super::*;
use super::tests::eligible;
use crate::renderer::fixtures::{
    colour_fragment, cube_draw, draw, knob_read_lock, open_device,
    sampler_vertex_program_coords, scene, textured_draw,
};
use crate::renderer::golden::{ExpectedChain, ExpectedScene, GoldenRenderer};
use vitars_platform::gpu::{GuestMips, GxmDraw, GxmTexture, Texels};

const CLEAR: [f32; 4] = [0.0, 0.0, 0.0, 1.0];
const FACES: [[u8; 4]; 6] = [
    [255, 0, 0, 255],
    [0, 255, 0, 255],
    [0, 0, 255, 255],
    [255, 255, 0, 255],
    [0, 255, 255, 255],
    [255, 0, 255, 255],
];

fn tex_mut(draw: &mut GxmDraw) -> &mut GxmTexture {
    &mut std::sync::Arc::make_mut(&mut draw.gxp.as_mut().expect("gxp").textures)[0].tex
}

fn compare_scene(
    guest: &mut GuestRecorder,
    device: &GuestRecorder,
    shape: &RenderScene,
    what: &str,
) {
    let renderer = GoldenRenderer::new(device);
    let expected = match renderer.draw_scene(device, shape, CLEAR) {
        ExpectedScene::Drawn(pixels) => pixels,
        ExpectedScene::Ineligible(reason) => {
            panic!("{what} expected refused: {}", reason.as_str())
        }
    };
    let ours = guest
        .execute_scene(shape, CLEAR)
        .unwrap_or_else(|why| panic!("{what} refused: {why:?}"));
    assert_eq!(ours, expected, "{what} pixels");
    assert!(
        expected.chunks_exact(4).any(|texel| texel != [0, 0, 0, 255]),
        "{what} paints past the clear"
    );
}

fn compare_chain(
    guest: &mut GuestRecorder,
    renderer: &GoldenRenderer,
    device: &GuestRecorder,
    chain: &[RenderScene],
    what: &str,
) {
    let expected = match renderer.draw_chain(device, chain, CLEAR, 64) {
        ExpectedChain::Drawn(targets) => targets,
        ExpectedChain::Ineligible(reason) => {
            panic!("{what} expected refused: {}", reason.as_str())
        }
    };
    let ours = guest
        .execute_chain(chain, CLEAR, 64)
        .unwrap_or_else(|why| panic!("{what} refused: {why:?}"));
    assert_eq!(ours.len(), expected.len(), "{what} target count");
    for (ours, expected) in ours.iter().zip(&expected) {
        assert_eq!(ours.data_addr, expected.data_addr, "{what} addr");
        assert_eq!(ours.rgba.as_slice(), expected.rgba.as_slice(), "{what} bytes");
    }
}

fn refuse_scene(
    guest: &mut GuestRecorder,
    device: &GuestRecorder,
    shape: &RenderScene,
    what: &str,
) {
    let renderer = GoldenRenderer::new(device);
    match renderer.draw_scene(device, shape, CLEAR) {
        ExpectedScene::Ineligible(reason) => {
            assert_eq!(reason, IneligibleReason::Texture, "{what} expected")
        }
        ExpectedScene::Drawn(_) => panic!("{what} expected drew"),
    }
    match guest.execute_scene(shape, CLEAR) {
        Err(GuestError::Refused { reason, .. }) => {
            assert_eq!(reason, IneligibleReason::Texture, "{what} refounded")
        }
        other => panic!("{what} stands: {other:?}"),
    }
}

/// One 4x4 cube declaring three levels, sampled pinned
/// to its last level so the chain paints the picture.
fn mip_cube(guest_chain: bool) -> GxmDraw {
    let mut shape = eligible(cube_draw([1.0, 0.0, 0.0]));
    let tex = tex_mut(&mut shape);
    tex.width = 4;
    tex.height = 4;
    tex.row_bytes = 16;
    tex.levels = 3;
    tex.mip_filter = 1;
    tex.min_filter_linear = true;
    tex.mag_filter_linear = true;
    tex.lod_min = 2;
    tex.rgba = Texels::ready(
        FACES
            .into_iter()
            .flat_map(|face| face.repeat(16))
            .collect::<Vec<_>>(),
    );
    if guest_chain {
        // Per face: level 1 is 2x2, level 2 the one
        // texel the pinned sample must paint whole.
        let mut mips = Vec::new();
        for face in FACES {
            mips.extend_from_slice(&face.repeat(4));
            mips.extend_from_slice(&[face[0] / 2, face[1] / 2, 200, 255]);
        }
        tex.guest_mips = Some(GuestMips {
            levels: 3,
            bytes: mips.len(),
            texels: Texels::ready(mips),
        });
    }
    shape
}

#[test]
fn cube_textures_upload_whole_and_paint_exact() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let renderer = GoldenRenderer::new(&device);
    let mut guest = GuestRecorder::open().expect("guest opens");

    // Every face by its own direction, so a layer order
    // or face spelling mistake paints another colour.
    for direction in [
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ] {
        compare_scene(
            &mut guest,
            &device,
            &scene(vec![eligible(cube_draw(direction))]),
            "cube face by direction",
        );
    }

    // One flat square face replicates over every cube
    // face rather than refusing the scene whole.
    for direction in [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0]] {
        let mut shape = eligible(cube_draw(direction));
        let tex = tex_mut(&mut shape);
        tex.faces = 1;
        tex.rgba = Texels::ready([128, 64, 32, 255].repeat(4));
        compare_scene(&mut guest, &device, &scene(vec![shape]), "flat cube replicate");
    }

    // A plain sampler takes face 0 of a cube, square or
    // not: only the cube spelling names the square.
    for (width, height) in [(2, 2), (4, 2)] {
        let mut shape = eligible(textured_draw(2, 0.25, 0.25));
        let tex = tex_mut(&mut shape);
        tex.width = width;
        tex.height = height;
        tex.faces = 6;
        tex.row_bytes = width * 4;
        tex.rgba = Texels::ready(
            FACES
                .into_iter()
                .flat_map(|face| face.repeat((width * height) as usize))
                .collect::<Vec<_>>(),
        );
        compare_scene(&mut guest, &device, &scene(vec![shape]), "cube face 0 plain");
    }

    // Gamma through the sRGB spelling, the guest's own
    // mip chain as written and a generated chain
    // stopping at the guest count, pinned to the last
    // level whole.
    let mut shape = eligible(cube_draw([1.0, 0.0, 0.0]));
    {
        let tex = tex_mut(&mut shape);
        tex.gamma = true;
        tex.rgba = Texels::ready(
            FACES
                .into_iter()
                .flat_map(|_| [128, 64, 32, 255].repeat(4))
                .collect::<Vec<_>>(),
        );
    }
    compare_scene(&mut guest, &device, &scene(vec![shape]), "gamma cube");
    compare_scene(
        &mut guest,
        &device,
        &scene(vec![mip_cube(true)]),
        "guest mip cube",
    );
    compare_scene(
        &mut guest,
        &device,
        &scene(vec![mip_cube(false)]),
        "generated mip cube",
    );

    // The float seams upload whole over six faces: half
    // lanes and the two 32-bit lanes.
    let mut shape = eligible(cube_draw([-1.0, 0.0, 0.0]));
    {
        let tex = tex_mut(&mut shape);
        tex.texel = TexelSeam::Rgba16Float;
        tex.base_format = 0x1b;
        tex.row_bytes = 16;
        let lanes: [[u16; 4]; 6] = [
            [0x3c00, 0, 0, 0x3c00],
            [0, 0x3c00, 0, 0x3c00],
            [0, 0, 0x3c00, 0x3c00],
            [0x3c00, 0x3c00, 0, 0x3c00],
            [0, 0x3c00, 0x3c00, 0x3c00],
            [0x3c00, 0, 0x3c00, 0x3c00],
        ];
        tex.rgba = Texels::ready(
            lanes
                .into_iter()
                .flat_map(|face| {
                    face.repeat(4)
                        .into_iter()
                        .flat_map(|lane| lane.to_le_bytes())
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>(),
        );
    }
    compare_scene(&mut guest, &device, &scene(vec![shape]), "float16 cube");

    let mut shape = eligible(cube_draw([0.0, 1.0, 0.0]));
    {
        let tex = tex_mut(&mut shape);
        tex.texel = TexelSeam::Rg32Float;
        tex.base_format = 0x1e;
        tex.row_bytes = 16;
        let mut bytes = Vec::new();
        for face in 0..6 {
            for _ in 0..4 {
                for lane in [face as f32 / 5.0, 0.5] {
                    bytes.extend_from_slice(&lane.to_le_bytes());
                }
            }
        }
        tex.rgba = Texels::ready(bytes);
    }
    compare_scene(&mut guest, &device, &scene(vec![shape]), "rg32 cube");

    // The vertex stage samples the cube by the colour
    // attribute's direction and forwards the texel.
    let mut shape = eligible(cube_draw([0.0, 0.0, 1.0]));
    {
        let gxp = shape.gxp.as_mut().expect("gxp");
        gxp.vprog = sampler_vertex_program_coords(3, true).into();
        gxp.fprog = colour_fragment().into();
        gxp.vertex_textures = gxp.textures.clone();
        gxp.textures = std::sync::Arc::from([]);
    }
    compare_scene(&mut guest, &device, &scene(vec![shape]), "vertex cube");

    // A cube naming no retained bytes uploads whole
    // inside a chain beside an earlier pass.
    let writer = scene(vec![eligible(draw([0.5, 0.25, 0.125, 1.0]))]);
    let mut reader = scene(vec![eligible(cube_draw([1.0, 0.0, 0.0]))]);
    reader.target.as_mut().expect("target").data_addr = 0x3000;
    compare_chain(
        &mut guest,
        &renderer,
        &device,
        &[writer, reader],
        "cube upload in chain",
    );
    assert_eq!(guest.frames_held(), 0);
}

#[test]
fn cube_shapes_no_spelling_serves_refuse_whole() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let renderer = GoldenRenderer::new(&device);
    let mut guest = GuestRecorder::open().expect("guest opens");

    // A non-square cube, a flat non-square face over a
    // cube sampler and a face count no sampler names
    // refuse whole under Texture on both sides.
    for (width, height, faces, what) in [
        (4, 2, 6, "non-square cube"),
        (4, 2, 1, "flat non-square cube"),
        (2, 2, 3, "three faces"),
    ] {
        let mut shape = eligible(cube_draw([1.0, 0.0, 0.0]));
        let tex = tex_mut(&mut shape);
        tex.width = width;
        tex.height = height;
        tex.faces = faces;
        tex.row_bytes = width * 4;
        tex.rgba = Texels::ready(
            [255, 0, 0, 255].repeat((width * height * faces) as usize),
        );
        refuse_scene(&mut guest, &device, &scene(vec![shape]), what);
    }

    // A cube over retained colour an earlier pass in
    // its chain wrote, and a cube naming its own
    // pass's target, refuse whole under Texture: no
    // retained or self-window spelling serves six
    // faces here, as the expected chain refuses them.
    let writer = scene(vec![eligible(draw([0.5, 0.25, 0.125, 1.0]))]);
    let mut reader = eligible(cube_draw([1.0, 0.0, 0.0]));
    {
        let tex = tex_mut(&mut reader);
        tex.data_addr = 0x1000;
        tex.width = 4;
        tex.height = 4;
        tex.row_bytes = 32;
        tex.base_format = 0x0c;
        tex.guest_bytes_unwritten = true;
        tex.rgba = Texels::ready([255, 0, 255, 255].repeat(96));
    }
    let mut reader_scene = scene(vec![reader]);
    reader_scene.target.as_mut().expect("target").data_addr = 0x3000;
    let chain = [writer, reader_scene];
    match renderer.draw_chain(&device, &chain, CLEAR, 64) {
        ExpectedChain::Ineligible(reason) => {
            assert_eq!(reason, IneligibleReason::Texture, "retained cube expected")
        }
        ExpectedChain::Drawn(_) => panic!("retained cube expected drew"),
    }
    match guest.execute_chain(&chain, CLEAR, 64) {
        Err(GuestError::Refused { reason, .. }) => {
            assert_eq!(reason, IneligibleReason::Texture, "retained cube refounded")
        }
        other => panic!("retained cube stands: {other:?}"),
    }

    let mut own = eligible(cube_draw([1.0, 0.0, 0.0]));
    {
        let tex = tex_mut(&mut own);
        tex.data_addr = 0x1000;
        tex.width = 4;
        tex.height = 4;
        tex.row_bytes = 32;
        tex.base_format = 0x0c;
        tex.rgba = Texels::ready([255, 0, 255, 255].repeat(96));
    }
    refuse_scene(&mut guest, &device, &scene(vec![own]), "own-target cube");

    // An earlier pass writing the same bytes answers
    // no cube either: a cube naming its own target
    // over the earlier surface refuses whole under
    // Texture on both, never painting the earlier red.
    let mut own_earlier = eligible(cube_draw([1.0, 0.0, 0.0]));
    {
        let tex = tex_mut(&mut own_earlier);
        tex.data_addr = 0x1000;
        tex.width = 4;
        tex.height = 4;
        tex.row_bytes = 32;
        tex.base_format = 0x0c;
        tex.guest_bytes_unwritten = true;
        tex.rgba = Texels::ready([255, 0, 255, 255].repeat(96));
    }
    let chain = [
        scene(vec![eligible(draw([1.0, 0.0, 0.0, 1.0]))]),
        scene(vec![own_earlier]),
    ];
    match renderer.draw_chain(&device, &chain, CLEAR, 64) {
        ExpectedChain::Ineligible(reason) => {
            assert_eq!(reason, IneligibleReason::Texture, "own cube earlier expected")
        }
        ExpectedChain::Drawn(_) => panic!("own cube earlier expected drew"),
    }
    let mut guest = GuestRecorder::open().expect("guest opens");
    match guest.execute_chain(&chain, CLEAR, 64) {
        Err(GuestError::Refused { reason, .. }) => {
            assert_eq!(reason, IneligibleReason::Texture, "own cube earlier refounded")
        }
        other => panic!("own cube earlier stands: {other:?}"),
    }

    // The claim prices the cube whole: a writer over a
    // later face or the pitch padding alone, a depth
    // plane over a later face, the reader's own target
    // standing in a later face, and a plain sampler
    // naming six faces each refuse whole, where a
    // writer past the priced span and one flat face
    // replicated over the cube draw exact. A writer an
    // earlier chain committed claims the cube only
    // where the descriptor names its bytes unwritten.
    let writer_at = |addr: u32, width: u32, height: u32| {
        let mut shape = scene(vec![eligible(draw([0.5, 0.25, 0.125, 1.0]))]);
        let target = shape.target.as_mut().expect("target");
        target.data_addr = addr;
        target.width = width;
        target.height = height;
        target.stride_px = width;
        shape
    };
    let cube_reader = |row_bytes: u32, faces: u32, target_addr: u32| {
        let mut reader = eligible(cube_draw([1.0, 0.0, 0.0]));
        {
            let tex = tex_mut(&mut reader);
            tex.data_addr = 0x1000;
            tex.width = 4;
            tex.height = 4;
            tex.faces = faces;
            tex.row_bytes = row_bytes;
            tex.base_format = 0x0c;
            tex.guest_bytes_unwritten = true;
            tex.rgba =
                Texels::ready([255, 0, 255, 255].repeat(16 * faces as usize));
        }
        let mut shape = scene(vec![reader]);
        shape.target.as_mut().expect("target").data_addr = target_addr;
        shape
    };
    let mut plane_writer = writer_at(0x8000, 8, 4);
    plane_writer.depth_addr = 0x1100;
    plane_writer.zls_control = 0x0004_4000 | 0x4;
    let mut plain_reader = eligible(textured_draw(2, 0.25, 0.75));
    {
        let tex = tex_mut(&mut plain_reader);
        tex.data_addr = 0x1000;
        tex.width = 4;
        tex.height = 4;
        tex.faces = 6;
        tex.row_bytes = 32;
        tex.base_format = 0x0c;
        tex.guest_bytes_unwritten = true;
        tex.rgba = Texels::ready([255, 0, 255, 255].repeat(96));
    }
    let mut plain_scene = scene(vec![plain_reader]);
    plain_scene.target.as_mut().expect("target").data_addr = 0x3000;
    for (what, chain) in [
        (
            "writer second face",
            vec![writer_at(0x1080, 8, 4), cube_reader(32, 6, 0x3000)],
        ),
        (
            "writer last face",
            vec![writer_at(0x1280, 8, 4), cube_reader(32, 6, 0x3000)],
        ),
        (
            "plane second face",
            vec![plane_writer, cube_reader(32, 6, 0x3000)],
        ),
        (
            "plain sampler six faces",
            vec![writer_at(0x1080, 8, 4), plain_scene],
        ),
        (
            "writer face padding",
            vec![writer_at(0x1010, 4, 1), cube_reader(64, 6, 0x3000)],
        ),
        (
            "writer later face padding",
            vec![writer_at(0x1110, 4, 1), cube_reader(64, 6, 0x3000)],
        ),
        (
            "flat replicate padding",
            vec![writer_at(0x1010, 4, 1), cube_reader(64, 1, 0x3000)],
        ),
    ] {
            match renderer.draw_chain(&device, &chain, CLEAR, 64) {
            ExpectedChain::Ineligible(reason) => {
                assert_eq!(reason, IneligibleReason::Texture, "{what} expected")
            }
            ExpectedChain::Drawn(_) => panic!("{what} expected drew"),
        }
        let mut guest = GuestRecorder::open().expect("guest opens");
        match guest.execute_chain(&chain, CLEAR, 64) {
            Err(GuestError::Refused { reason, .. }) => {
                assert_eq!(reason, IneligibleReason::Texture, "{what} refounded")
            }
            other => panic!("{what} stands: {other:?}"),
        }
    }
    for (what, shape) in [
        ("own target second face", cube_reader(32, 6, 0x1080)),
        ("own target later padding", cube_reader(64, 6, 0x1110)),
    ] {
        let mut guest = GuestRecorder::open().expect("guest opens");
        refuse_scene(&mut guest, &device, &shape, what);
    }
    for (what, chain) in [
        (
            "writer past cube",
            vec![writer_at(0x1300, 8, 4), cube_reader(32, 6, 0x3000)],
        ),
        (
            "own target past cube",
            vec![cube_reader(32, 6, 0x1300)],
        ),
        (
            "flat replicate past face",
            vec![writer_at(0x1080, 8, 4), cube_reader(32, 1, 0x3000)],
        ),
    ] {
            let mut guest = GuestRecorder::open().expect("guest opens");
        compare_chain(&mut guest, &renderer, &device, &chain, what);
    }
    for unwritten in [true, false] {
        let mut reader = cube_reader(32, 6, 0x3000);
        tex_mut(&mut reader.draws[0]).guest_bytes_unwritten = unwritten;
            let mut guest = GuestRecorder::open().expect("guest opens");
        compare_chain(
            &mut guest,
            &renderer,
            &device,
            &[writer_at(0x1080, 8, 4)],
            "cross-chain writer",
        );
        if unwritten {
            match renderer
                .draw_chain(&device, &[reader.clone()], CLEAR, 64)
                
            {
                ExpectedChain::Ineligible(reason) => assert_eq!(
                    reason,
                    IneligibleReason::Texture,
                    "cross-chain unwritten expected"
                ),
                ExpectedChain::Drawn(_) => {
                    panic!("cross-chain unwritten expected drew")
                }
            }
            match guest.execute_chain(&[reader], CLEAR, 64) {
                Err(GuestError::Refused { reason, .. }) => assert_eq!(
                    reason,
                    IneligibleReason::Texture,
                    "cross-chain unwritten refounded"
                ),
                other => panic!("cross-chain unwritten stands: {other:?}"),
            }
        } else {
            compare_chain(
                &mut guest,
                &renderer,
                &device,
                &[reader],
                "cross-chain written",
            );
        }
    }
    assert_eq!(guest.frames_held(), 0);
}

#[test]
fn cube_claim_variants_price_and_refuse_whole() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let renderer = GoldenRenderer::new(&device);
    let writer_at = |addr: u32, width: u32, height: u32| {
        let mut shape = scene(vec![eligible(draw([0.5, 0.25, 0.125, 1.0]))]);
        let target = shape.target.as_mut().expect("target");
        target.data_addr = addr;
        target.width = width;
        target.height = height;
        target.stride_px = width;
        shape
    };
    // Cube reader at 0x10000, target 0x30000 unless named.
    let cube = |width: u32, row: u32, faces: u32, levels: u32, base: u32, target: u32| {
        let mut reader = eligible(cube_draw([1.0, 0.0, 0.0]));
        {
            let tex = tex_mut(&mut reader);
            tex.data_addr = 0x10000;
            tex.width = width;
            tex.height = width;
            tex.faces = faces;
            tex.row_bytes = row;
            tex.levels = levels;
            tex.base_format = base;
            tex.guest_bytes_unwritten = true;
            tex.rgba = Texels::ready([255, 0, 255, 255].repeat((width * width * faces) as usize));
        }
        let mut shape = scene(vec![reader]);
        shape.target.as_mut().expect("target").data_addr = target;
        shape
    };
    let plain = |unwritten: bool| {
        let mut reader = eligible(textured_draw(2, 0.25, 0.75));
        {
            let tex = tex_mut(&mut reader);
            tex.data_addr = 0x10000;
            tex.width = 4;
            tex.height = 4;
            tex.faces = 1;
            tex.row_bytes = 32;
            tex.base_format = 0x0c;
            tex.guest_bytes_unwritten = unwritten;
            tex.rgba = Texels::ready([255, 0, 255, 255].repeat(16));
        }
        let mut shape = scene(vec![reader]);
        shape.target.as_mut().expect("target").data_addr = 0x30000;
        shape
    };
    let refuse_chain = |chain: &[RenderScene], what: &str| {
            match renderer
            .draw_chain(&device, chain, CLEAR, 64)
            
        {
            ExpectedChain::Ineligible(reason) => {
                assert_eq!(reason, IneligibleReason::Texture, "{what} expected")
            }
            ExpectedChain::Drawn(_) => panic!("{what} expected drew"),
        }
        let mut guest = GuestRecorder::open().expect("guest opens");
        match guest.execute_chain(chain, CLEAR, 64) {
            Err(GuestError::Refused { reason, .. }) => {
                assert_eq!(reason, IneligibleReason::Texture, "{what} refounded")
            }
            other => panic!("{what} stands: {other:?}"),
        }
    };
    let draw_chain = |chain: &[RenderScene], what: &str| {
            let mut guest = GuestRecorder::open().expect("guest opens");
        compare_chain(&mut guest, &renderer, &device, chain, what);
    };
    // A compressed cube prices its blocks, not its
    // decoded rows: 16x16 UBC3 spans 256 bytes a face,
    // so a writer past 0x600 stands beside it whole
    // where pricing decoded rows refused by false
    // overlap, and its chain tail claims to 0x7e0.
    refuse_chain(
        &[writer_at(0x10100, 8, 4), cube(16, 64, 6, 1, 0x87, 0x30000)],
        "compressed writer inside",
    );
    draw_chain(
        &[writer_at(0x10600, 8, 4), cube(16, 64, 6, 1, 0x87, 0x30000)],
        "compressed writer past",
    );
    refuse_chain(
        &[writer_at(0x10600, 8, 4), cube(16, 64, 6, 3, 0x87, 0x30000)],
        "compressed mip writer in tail",
    );
    draw_chain(
        &[writer_at(0x10800, 8, 4), cube(16, 64, 6, 3, 0x87, 0x30000)],
        "compressed mip writer past",
    );
    // A plain mip cube prices its chain tail past
    // level 0's pitched rows, face by face to 0x540;
    // one flat face replicated prices one face to
    // 0xe0. The own target prices the same span.
    refuse_chain(
        &[writer_at(0x10400, 8, 4), cube(4, 32, 6, 3, 0x0c, 0x30000)],
        "plain mip writer in tail",
    );
    draw_chain(
        &[writer_at(0x10540, 8, 4), cube(4, 32, 6, 3, 0x0c, 0x30000)],
        "plain mip writer past",
    );
    refuse_chain(
        &[writer_at(0x10090, 4, 1), cube(4, 32, 1, 3, 0x0c, 0x30000)],
        "flat mip writer in tail",
    );
    draw_chain(
        &[writer_at(0x10100, 4, 1), cube(4, 32, 1, 3, 0x0c, 0x30000)],
        "flat mip writer past",
    );
    draw_chain(
        &[cube(16, 64, 6, 1, 0x87, 0x10600)],
        "compressed own target past",
    );
    refuse_chain(
        &[cube(4, 32, 6, 3, 0x0c, 0x10400)],
        "mip own target in tail",
    );
    // A retained surface in a single scene claims an
    // unwritten descriptor whole, cube and plain
    // alike, where no substitution serves it; a
    // written descriptor is a recycled allocation's
    // own bytes and draws exact, and a surface a
    // single scene wrote claims nothing after it.
    for (what, reader) in [
        ("single cube unwritten", cube(4, 32, 6, 1, 0x0c, 0x30000)),
        ("single plain unwritten", plain(true)),
    ] {
            let mut guest = GuestRecorder::open().expect("guest opens");
        let writer = [writer_at(0x10040, 8, 4)];
        let _ = renderer
            .draw_chain(&device, &writer, CLEAR, 64)
            ;
        let _ = guest
            .execute_chain(&writer, CLEAR, 64)
            .expect("guest writer");
        match renderer
            .draw_scene(&device, &reader, CLEAR)
            
        {
            ExpectedScene::Ineligible(reason) => {
                assert_eq!(reason, IneligibleReason::Texture, "{what} expected")
            }
            ExpectedScene::Drawn(_) => panic!("{what} expected drew"),
        }
        match guest.execute_scene(&reader, CLEAR) {
            Err(GuestError::Refused { reason, .. }) => {
                assert_eq!(reason, IneligibleReason::Texture, "{what} refounded")
            }
            other => panic!("{what} stands: {other:?}"),
        }
    }
    {
            let mut guest = GuestRecorder::open().expect("guest opens");
        let writer = [writer_at(0x10040, 8, 4)];
        let _ = renderer
            .draw_chain(&device, &writer, CLEAR, 64)
            ;
        let _ = guest
            .execute_chain(&writer, CLEAR, 64)
            .expect("guest writer");
        let reader = plain(false);
        let expected = match renderer
            .draw_scene(&device, &reader, CLEAR)
            
        {
            ExpectedScene::Drawn(pixels) => pixels,
            ExpectedScene::Ineligible(reason) => {
                panic!("single plain written expected refused: {}", reason.as_str())
            }
        };
        let ours = guest
            .execute_scene(&reader, CLEAR)
            .expect("single plain written draws");
        assert_eq!(ours, expected, "single plain written pixels");
    }
    {
        // A surface a single scene wrote claims
        // nothing: the next scene's unwritten cube
        // draws exact.
            let mut guest = GuestRecorder::open().expect("guest opens");
        let writer = writer_at(0x10000, 8, 4);
        let _ = renderer
            .draw_scene(&device, &writer, CLEAR)
            ;
        let _ = guest
            .execute_scene(&writer, CLEAR)
            .expect("guest single writer");
        let reader = cube(4, 32, 6, 1, 0x0c, 0x30000);
        let expected = match renderer
            .draw_scene(&device, &reader, CLEAR)
            
        {
            ExpectedScene::Drawn(pixels) => pixels,
            ExpectedScene::Ineligible(reason) => {
                panic!(
                    "single writer then cube expected refused: {}",
                    reason.as_str()
                )
            }
        };
        let ours = guest
            .execute_scene(&reader, CLEAR)
            .expect("single writer then cube draws");
        assert_eq!(ours, expected, "single writer then cube pixels");
    }
    // A colour surface a depth store superseded still
    // claims a cube descriptor no standing surface
    // answers, outside the plane's own range. A plain
    // descriptor draws its captured guest bytes whole
    // instead: the superseded picture no longer stands
    // and refusing every such chain whole collapsed a
    // transition to software frames.
    {
        let mut store = writer_at(0x20000, 8, 4);
        store.depth_addr = 0x10380;
        store.zls_control = 0x0004_4000 | 0x4;
        refuse_chain(
            &[
                writer_at(0x10000, 32, 8),
                store,
                cube(4, 32, 6, 1, 0x0c, 0x30000),
            ],
            "superseded cube",
        );
    }
    let drawn_guest_bytes = |chain: &[RenderScene], what: &str| {
        let mut guest = GuestRecorder::open().expect("guest opens");
        let targets = guest
            .execute_chain(chain, CLEAR, 64)
            .unwrap_or_else(|why| panic!("{what}: refused {why:?}"));
        let reader = targets
            .iter()
            .find(|target| target.data_addr == 0x30000)
            .expect("reader target");
        assert!(
            reader
                .rgba
                .chunks_exact(4)
                .all(|texel| texel == [255, 0, 255, 255]),
            "{what}: the captured guest bytes paint whole: {:?}",
            reader.rgba
        );
    };
    {
        let mut store = writer_at(0x20000, 8, 4);
        store.depth_addr = 0x10380;
        store.zls_control = 0x0004_4000 | 0x4;
        drawn_guest_bytes(
            &[writer_at(0x10000, 32, 8), store, plain(true)],
            "superseded plain",
        );
    }
    // A pass's own depth store supersedes its colour
    // where it is not the chain's final pass: a later
    // plain reader of that colour draws its guest
    // bytes whole the same way.
    let mut first = writer_at(0x10000, 32, 8);
    first.depth_addr = 0x10380;
    first.zls_control = 0x0004_4000 | 0x4;
    drawn_guest_bytes(
        &[first, plain(true), writer_at(0x40000, 8, 4)],
        "own store superseded",
    );
}
