//! The depth-window overlay on a real device, written
//! from zero for the refounded renderer: a descriptor
//! meeting a retained depth or stencil plane past the
//! exact shape - a window inside the plane, a differing
//! pitch, several planes and surfaces meeting, the
//! grace row - judged as the expected chain judges it.
//! Probing the expected chain first pinned the semantics
//! whole: a plane-shaped descriptor is a colour sample
//! only at a standing colour base, where the overlay
//! and mixed reconstruction spell it in every plane
//! spelling; away from that base touching standing
//! colour, or meeting a plane an earlier pass in the
//! chain wrote inexactly, it refuses whole under
//! Texture; and a plane only an earlier chain stored
//! claims nothing inexact, so the captured bytes stand
//! where no retained colour claim answers instead.
//! Compared byte for byte, refusal family for refusal
//! family, against the expected chain on lavapipe. Skips
//! where no Vulkan device opens, unless
//! `VITARS_REQUIRE_VULKAN` requires one.

use super::*;
use super::tests::{at_addr, eligible};
use crate::renderer::fixtures::{
    draw, knob_read_lock, open_device, scene, textured_draw,
};
use crate::renderer::golden::{ExpectedChain, GoldenRenderer};
use vitars_platform::gpu::Texels;


/// The plane writer: left half depth 0.5 and stencil
/// 255, right half the cleared depth and stencil 0, on
/// an 8x4 target. The depth plane's guest rows stand
/// at a 128-byte pitch, tight 32; the stencil plane's
/// at 32, tight 8.
fn writer(colour: u32, depth: u32, stencil: u32, zls: u32, clear: f32) -> RenderScene {
    let mut strip = draw([1.0, 0.0, 0.0, 1.0]);
    strip.region_clip = vitars_platform::gpu::RegionClip {
        mode: vitars_platform::gpu::RegionClip::INSIDE,
        rect: [0, 0, 3, 3],
    };
    strip.gxp.as_mut().expect("gxp").stencil =
        [7 << 25, 0, 0, 2, 0xff, 0xff, 0xff, 7 << 25, 0, 0, 2, 0xff, 0xff, 0xff];
    let mut writer = at_addr(scene(vec![strip]), colour);
    writer.depth_addr = depth;
    writer.stencil_addr = stencil;
    writer.zls_control = zls;
    writer.depth_clear = clear;
    writer
}

const DF32_S8_STORE: u32 = 0x0006_6000 | 0x4;

fn plane_writer() -> RenderScene {
    writer(0x1000, 0x4000, 0x5000, DF32_S8_STORE, 1.0)
}

fn colour_at(addr: u32) -> RenderScene {
    at_addr(scene(vec![eligible(draw([0.0, 1.0, 0.0, 1.0]))]), addr)
}

/// One reader sampling descriptor row `v` whole, its
/// captured texels stale yellow wherever they stand.
fn reader(
    addr: u32,
    width: u32,
    height: u32,
    row: u32,
    base: u32,
    selector: u32,
    v: f32,
) -> RenderScene {
    let mut sample = eligible(textured_draw(2, 0.0625, 0.9375));
    let gxp = sample.gxp.as_mut().expect("gxp");
    let mut vertices = gxp.vertices.to_vec();
    for corner in 0..4 {
        let at = corner * 32 + 20;
        vertices[at..at + 4].copy_from_slice(&v.to_le_bytes());
    }
    gxp.vertices = vertices.into();
    let tex = &mut std::sync::Arc::make_mut(&mut gxp.textures)[0].tex;
    tex.data_addr = addr;
    tex.width = width;
    tex.height = height;
    tex.row_bytes = row;
    tex.base_format = base;
    tex.swizzle = selector << 12;
    tex.guest_bytes_unwritten = true;
    tex.rgba = Texels::ready([255, 255, 0, 255].repeat((width * height) as usize));
    // The builder attaches a linear raw payload to every
    // plain four-byte descriptor it can expand on the GPU,
    // the logged 0x0c crossing included: model that payload
    // whole, never a bare descriptor the phone never sends.
    if matches!(base, 0x0c | 0x14 | 0x16) && row.is_multiple_of(4) {
        tex.raw = Some(vitars_platform::gpu::GpuRawExpand {
            src: [255, 255, 0, 255]
                .repeat((row as usize / 4) * height as usize)
                .into(),
            width,
            height,
            levels: 1,
            swizzle: selector,
            src_levels: vec![vitars_platform::gpu::SrcLevel {
                byte_offset: 0,
                width,
                height,
                blocks_x: row / 4,
                blocks_y: height,
                padded_x: width,
                padded_y: height,
                swizzled: false,
            }],
            codec: None,
        });
    }
    at_addr(scene(vec![sample]), 0x80000)
}

fn f32_reader(addr: u32, width: u32, height: u32, row: u32, v: f32) -> RenderScene {
    let mut read = reader(addr, width, height, row, 0x12, 0, v);
    let tex =
        &mut std::sync::Arc::make_mut(&mut read.draws[0].gxp.as_mut().expect("gxp").textures)[0]
            .tex;
    tex.texel = vitars_platform::gpu::TexelSeam::Rgba16Float;
    tex.rgba = Texels::ready([255, 255, 0, 255, 0, 0, 0, 0].repeat((width * height) as usize));
    read
}

fn written(mut read: RenderScene) -> RenderScene {
    std::sync::Arc::make_mut(&mut read.draws[0].gxp.as_mut().expect("gxp").textures)[0]
        .tex
        .guest_bytes_unwritten = false;
    read
}

const CLEAR: [f32; 4] = [0.0, 0.0, 0.0, 1.0];

/// Both chains drawn, target for target and byte for
/// byte; the final row stands as `want` where named.
fn drawn_same(device: &GuestRecorder, what: &str, chain: &[RenderScene], want: Option<[u8; 4]>) {
    let renderer = GoldenRenderer::new(device);
    let expected = match renderer
        .draw_chain(device, chain, CLEAR, 64)
        
    {
        ExpectedChain::Drawn(targets) => targets,
        ExpectedChain::Ineligible(reason) => {
            panic!("{what}: expected refused {}", reason.as_str())
        }
    };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let ours = guest
        .execute_chain(chain, CLEAR, 64)
        .unwrap_or_else(|why| panic!("{what}: refounded refused {why:?}"));
    assert_eq!(ours.len(), expected.len(), "{what} target count");
    for (ours, expected) in ours.iter().zip(&expected) {
        assert_eq!(ours.data_addr, expected.data_addr, "{what} addr");
        assert_eq!(
            (ours.width, ours.height, ours.stride_px),
            (expected.width, expected.height, expected.stride_px),
            "{what} extent"
        );
        assert_eq!(ours.rgba.as_slice(), expected.rgba.as_slice(), "{what} bytes");
    }
    if let Some(want) = want {
        assert!(
            ours
                .last()
                .expect("target")
                .rgba
                .chunks_exact(4)
                .take(8)
                .all(|texel| texel == want),
            "{what} final row stands {want:?}"
        );
    }
}

/// Both chains refuse whole under Texture.
fn refused_same(device: &GuestRecorder, what: &str, chain: &[RenderScene]) {
    let renderer = GoldenRenderer::new(device);
    match renderer.draw_chain(device, chain, CLEAR, 64) {
        ExpectedChain::Drawn(_) => panic!("{what}: expected drew"),
        ExpectedChain::Ineligible(reason) => {
            assert_eq!(reason, IneligibleReason::Texture, "{what} expected family")
        }
    }
    let mut guest = GuestRecorder::open().expect("guest opens");
    let refused = match guest.execute_chain(chain, CLEAR, 64) {
        Ok(_) => panic!("{what}: refounded drew"),
        Err(refused) => refused,
    };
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

/// The expected chain refuses whole under Texture,
/// consuming its recorded answer in order, where the
/// refounded chain now draws the crossing whole
/// beside it: the record stream stands in asking
/// order, so a shape drawn beyond the proven chain
/// still answers its record here.
fn golden_refused(device: &GuestRecorder, what: &str, chain: &[RenderScene]) {
    let renderer = GoldenRenderer::new(device);
    match renderer.draw_chain(device, chain, CLEAR, 64) {
        ExpectedChain::Drawn(_) => panic!("{what}: expected drew"),
        ExpectedChain::Ineligible(reason) => {
            assert_eq!(reason, IneligibleReason::Texture, "{what} expected family")
        }
    }
}

/// Two chains in sequence on both renderers: the first
/// draws on both, the second draws byte for byte.
fn cross_drawn(
    device: &GuestRecorder,
    what: &str,
    first: &[RenderScene],
    second: &[RenderScene],
    want: Option<[u8; 4]>,
) {
    let renderer = GoldenRenderer::new(device);
    let mut guest = GuestRecorder::open().expect("guest opens");
    let proven_first = match renderer
        .draw_chain(device, first, CLEAR, 64)
        
    {
        ExpectedChain::Drawn(targets) => targets,
        ExpectedChain::Ineligible(reason) => {
            panic!("{what}: expected first refused {}", reason.as_str())
        }
    };
    let ours_first = guest.execute_chain(first, CLEAR, 64).expect("first chain");
    assert_eq!(ours_first.len(), proven_first.len(), "{what} first count");
    let expected = match renderer
        .draw_chain(device, second, CLEAR, 64)
        
    {
        ExpectedChain::Drawn(targets) => targets,
        ExpectedChain::Ineligible(reason) => {
            panic!("{what}: expected refused {}", reason.as_str())
        }
    };
    let ours = guest
        .execute_chain(second, CLEAR, 64)
        .unwrap_or_else(|why| panic!("{what}: refounded refused {why:?}"));
    assert_eq!(ours.len(), expected.len(), "{what} target count");
    for (ours, expected) in ours.iter().zip(&expected) {
        assert_eq!(ours.rgba.as_slice(), expected.rgba.as_slice(), "{what} bytes");
    }
    if let Some(want) = want {
        assert!(
            ours
                .last()
                .expect("target")
                .rgba
                .chunks_exact(4)
                .take(8)
                .all(|texel| texel == want),
            "{what} final row stands {want:?}"
        );
    }
}

/// Two chains in sequence, the second refusing whole
/// under Texture on both.
fn cross_refused(
    device: &GuestRecorder,
    what: &str,
    first: &[RenderScene],
    second: &[RenderScene],
) {
    let renderer = GoldenRenderer::new(device);
    let mut guest = GuestRecorder::open().expect("guest opens");
    let _ = renderer.draw_chain(device, first, CLEAR, 64);
    let _ = guest.execute_chain(first, CLEAR, 64);
    match renderer
        .draw_chain(device, second, CLEAR, 64)
        
    {
        ExpectedChain::Drawn(_) => panic!("{what}: expected drew"),
        ExpectedChain::Ineligible(reason) => {
            assert_eq!(reason, IneligibleReason::Texture, "{what} expected family")
        }
    }
    let refused = guest
        .execute_chain(second, CLEAR, 64)
        .expect_err("refounded refuses whole");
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

#[test]
fn a_window_into_a_plane_refuses_whole_named() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let w = plane_writer;
    // Every inexact meeting with a plane an earlier
    // pass in the chain wrote refuses whole under
    // Texture on both chains: the window inside the
    // plane at its own pitch, a smaller extent, a
    // differing pitch walking the padding, the grace
    // row past the end and the padding itself, a wider
    // descriptor, one before the plane, a texel split,
    // a colour descriptor and a selector no plane
    // spelling routes, and every plane spelling alike.
    for (what, read) in [
        ("win right", reader(0x4010, 4, 4, 128, 0x15, 0, 0.125)),
        ("win left", reader(0x4000, 4, 4, 128, 0x15, 0, 0.125)),
        ("win mid", reader(0x4008, 4, 4, 128, 0x15, 0, 0.125)),
        ("win row1", reader(0x4080, 8, 2, 128, 0x15, 0, 0.25)),
        ("smaller h2 pitch128", reader(0x4000, 8, 2, 128, 0x15, 0, 0.25)),
        ("smaller h2 pitch32", reader(0x4000, 8, 2, 32, 0x15, 0, 0.25)),
        ("win right pitch32", reader(0x4010, 4, 4, 32, 0x15, 0, 0.125)),
        ("diff pitch16", reader(0x4000, 4, 8, 16, 0x15, 0, 0.1875)),
        ("grace past end", reader(0x4000, 8, 5, 128, 0x15, 0, 0.9)),
        ("grace padding", reader(0x4020, 8, 4, 128, 0x15, 0, 0.125)),
        ("wide", reader(0x4000, 16, 4, 128, 0x15, 0, 0.125)),
        ("before plane", reader(0x3f80, 8, 2, 128, 0x15, 0, 0.75)),
        ("unaligned +2", reader(0x4002, 4, 4, 128, 0x15, 0, 0.125)),
        ("unaligned +1", reader(0x4001, 4, 4, 128, 0x15, 0, 0.125)),
        ("u16 win", reader(0x4010, 4, 4, 128, 0x09, 0, 0.125)),
        ("stencil win right", reader(0x5004, 4, 4, 32, 0x00, 0, 0.125)),
        ("stencil win left", reader(0x5000, 4, 4, 32, 0x00, 0, 0.125)),
        ("stencil smaller", reader(0x5000, 8, 2, 32, 0x00, 0, 0.25)),
        ("stencil grace", reader(0x5000, 8, 5, 32, 0x00, 0, 0.9)),
        ("stencil at depth", reader(0x4010, 4, 4, 128, 0x00, 0, 0.125)),
        ("depth at stencil", reader(0x5010, 4, 4, 32, 0x15, 0, 0.125)),
        ("diag pitch96", reader(0x4000, 8, 6, 96, 0x15, 0, 0.25)),
        ("u8u8 exact", reader(0x4000, 8, 4, 16, 0x02, 0, 0.125)),
        ("exact pitch under tight", reader(0x4000, 8, 4, 16, 0x15, 0, 0.125)),
    ] {
        refused_same(&device, what, &[w(), read]);
    }
    // The same window where the writer never stored,
    // where it wrote multisampled or tiled, and under
    // the other guest plane formats, refuses the same.
    refused_same(
        &device,
        "win no-store",
        &[
            writer(0x1000, 0x4000, 0x5000, 0x0006_6000, 1.0),
            reader(0x4010, 4, 4, 128, 0x15, 0, 0.125),
        ],
    );
    let mut msaa = w();
    {
        let target = msaa.target.as_mut().expect("target");
        target.multisample = 2;
        target.msaa_downscale = true;
    }
    refused_same(
        &device,
        "msaa win",
        &[msaa, reader(0x4010, 4, 4, 128, 0x15, 0, 0.125)],
    );
    refused_same(
        &device,
        "tiled win",
        &[
            writer(0x1000, 0x4000, 0x5000, DF32_S8_STORE | 0x0001_1000, 1.0),
            reader(0x4010, 4, 4, 128, 0x15, 0, 0.125),
        ],
    );
    refused_same(
        &device,
        "d16 u16 win",
        &[
            writer(0x1000, 0x4000, 0, 0x0244_4000 | 0x4, 1.0),
            reader(0x4008, 4, 4, 64, 0x09, 0, 0.125),
        ],
    );
    refused_same(
        &device,
        "s8d24 win",
        &[
            writer(0x1000, 0x4000, 0, 0x0126_6000 | 0x4, 1.0),
            reader(0x4010, 4, 4, 128, 0x15, 0, 0.125),
        ],
    );
    refused_same(
        &device,
        "df32 u16 win",
        &[
            writer(0x1000, 0x4000, 0, 0x0004_4000 | 0x4, 1.0),
            reader(0x4010, 4, 4, 128, 0x09, 0, 0.125),
        ],
    );
    refused_same(
        &device,
        "f32 win",
        &[w(), f32_reader(0x4010, 4, 4, 128, 0.125)],
    );
    // A gamma or mip-chained window over the plane
    // refuses under the same family, never unnamed.
    for what in ["gamma win", "levels win"] {
        let mut read = reader(0x4010, 4, 4, 128, 0x15, 0, 0.125);
        let tex =
            &mut std::sync::Arc::make_mut(&mut read.draws[0].gxp.as_mut().expect("gxp").textures)
                [0]
                .tex;
        if what == "gamma win" {
            tex.gamma = true;
        } else {
            tex.levels = 2;
        }
        refused_same(&device, what, &[w(), read]);
    }
    // A depthless pass naming the plane still claims
    // it, and the reader loading its own plane while
    // sampling a window of it refuses the same.
    let mut depthless = colour_at(0x1000);
    depthless.depth_addr = 0x4000;
    depthless.zls_control = 0x0004_4000;
    refused_same(
        &device,
        "depthless naming plane",
        &[depthless, reader(0x4010, 4, 4, 128, 0x15, 0, 0.125)],
    );
    let mut own = reader(0x4010, 4, 4, 128, 0x15, 0, 0.125);
    own.depth_addr = 0x4000;
    own.stencil_addr = 0x5000;
    own.zls_control = 0x0006_6000 | 0x6;
    let gxp = own.draws[0].gxp.as_mut().expect("gxp");
    gxp.depth_write = true;
    gxp.depth_func = 3 << 22;
    refused_same(&device, "own plane win", &[w(), own]);
    // Two planes meeting one descriptor inexactly
    // refuse whole, as does one crossing into colour.
    refused_same(
        &device,
        "two planes",
        &[
            w(),
            writer(0x2000, 0x4200, 0x5200, DF32_S8_STORE, 0.25),
            reader(0x4000, 8, 8, 128, 0x15, 0, 0.8125),
        ],
    );
    refused_same(
        &device,
        "plane into colour",
        &[
            w(),
            colour_at(0x4200),
            reader(0x4000, 8, 8, 128, 0x15, 0, 0.8125),
        ],
    );
    // The exact shape at any pitch at or past the
    // tight row converts whole, the pitch spelling
    // nothing but the guest layout it replaces.
    for (what, read) in [
        ("exact pitch64", reader(0x4000, 8, 4, 64, 0x15, 0, 0.125)),
        ("exact pitch36", reader(0x4000, 8, 4, 36, 0x15, 0, 0.125)),
        ("exact pitch33", reader(0x4000, 8, 4, 33, 0x15, 0, 0.125)),
        ("stencil pitch12", reader(0x5000, 8, 4, 12, 0x00, 0, 0.125)),
        ("u16 pitch18", reader(0x4000, 8, 4, 18, 0x09, 0, 0.125)),
    ] {
        let bytes = drawn_bytes(&[w(), read], what);
        assert!(
            bytes
                .chunks_exact(4)
                .take(8)
                .all(|texel| texel != [255, 255, 0, 255]),
            "{what} never paints stale yellow: {bytes:?}"
        );
    }
    // The colour-spelled window over the plane draws
    // its plane bytes whole through the mixed plan,
    // where the plane-shaped spellings above refuse.
    let win = drawn_bytes(
        &[w(), reader(0x4010, 4, 4, 128, 0x0c, 0, 0.125)],
        "colour desc win",
    );
    assert!(
        win.chunks_exact(4)
            .take(8)
            .all(|texel| texel == [0, 0, 128, 63]),
        "the colour window stands the cleared depth bytes: {win:?}"
    );
    // The selector no plane spelling routes draws the
    // same window's bytes routed whole likewise.
    drawn_bytes(
        &[w(), reader(0x4010, 4, 4, 128, 0x15, 2, 0.125)],
        "sel2 win",
    );
    drawn_bytes(
        &[w(), reader(0x4010, 4, 4, 128, 0x02, 0, 0.125)],
        "u8u8 win",
    );
}

#[test]
fn a_plane_spelling_at_a_colour_base_overlays() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let w = plane_writer;
    // At a standing colour base the overlay spells a
    // plane-shaped descriptor whole: smaller than the
    // surface, over its grace row, and in the narrow
    // and float spellings decoding the reconstructed
    // bytes as the descriptor declares, selectors
    // routing the lane.
    for (what, read, want) in [
        (
            "x8u24 at base smaller",
            reader(0x4000, 4, 4, 32, 0x15, 0, 0.125),
            Some([255, 1, 0, 255]),
        ),
        (
            "x8u24 at base grace",
            reader(0x4000, 8, 5, 32, 0x15, 0, 0.9),
            Some([0, 0, 0, 255]),
        ),
        (
            "u16 at base exact",
            reader(0x4000, 8, 4, 16, 0x09, 0, 0.125),
            Some([254, 0, 0, 255]),
        ),
        (
            "u16 at base smaller",
            reader(0x4000, 4, 4, 32, 0x09, 0, 0.125),
            Some([254, 0, 0, 255]),
        ),
        (
            "u16 sel3 at base",
            reader(0x4000, 8, 4, 16, 0x09, 3, 0.125),
            Some([254, 254, 254, 254]),
        ),
        (
            "u16 at base grace",
            reader(0x4000, 16, 5, 32, 0x09, 0, 0.9),
            Some([0, 0, 0, 255]),
        ),
        ("u8 at base exact", reader(0x4000, 8, 4, 8, 0x00, 0, 0.125), None),
        (
            "u8 at base smaller",
            reader(0x4000, 4, 4, 32, 0x00, 0, 0.125),
            None,
        ),
        ("u8 sel5 at base", reader(0x4000, 8, 4, 8, 0x00, 5, 0.125), None),
    ] {
        drawn_same(&device, what, &[colour_at(0x4000), read], want);
    }
    drawn_same(
        &device,
        "f32 at base",
        &[colour_at(0x4000), f32_reader(0x4000, 8, 4, 32, 0.125)],
        Some([0, 0, 0, 255]),
    );
    // Crossing from the colour base into a plane tail
    // injects the plane bytes under the narrow
    // spellings alike, stored or retained for the
    // reader alone.
    for store in [true, false] {
        let zls = 0x0006_6000 | if store { 0x4 } else { 0 };
        drawn_same(
            &device,
            "u16 crossing plane tail",
            &[
                colour_at(0x4000),
                writer(0x1000, 0x4080, 0x5000, zls, 1.0),
                reader(0x4000, 16, 5, 32, 0x09, 0, 0.9),
            ],
            None,
        );
        drawn_same(
            &device,
            "u8 crossing plane tail",
            &[
                colour_at(0x4000),
                writer(0x1000, 0x4080, 0x5000, zls, 1.0),
                reader(0x4000, 32, 5, 32, 0x00, 0, 0.9),
            ],
            None,
        );
    }
    // Several planes meeting one descriptor at the
    // colour base, at the planes' own pitch, inject
    // in pass order under the colour and packed
    // spellings alike.
    let wide_colour = || {
        let mut colour = colour_at(0x4000);
        colour.target.as_mut().expect("target").stride_px = 32;
        colour
    };
    for (what, read) in [
        ("several planes v4", reader(0x4000, 8, 6, 128, 0x0c, 0, 0.75)),
        (
            "several planes v5",
            reader(0x4000, 8, 6, 128, 0x0c, 0, 0.9167),
        ),
        (
            "several planes x8u24",
            reader(0x4000, 8, 6, 128, 0x15, 0, 0.9167),
        ),
    ] {
        drawn_same(
            &device,
            what,
            &[
                wide_colour(),
                writer(0x1000, 0x4200, 0x5000, DF32_S8_STORE, 1.0),
                writer(0x2000, 0x4280, 0x5200, DF32_S8_STORE, 0.25),
                read,
            ],
            None,
        );
    }
    // The stencil tail under a packed spelling at the
    // base draws; depth and stencil tails one
    // descriptor cannot cover whole stand zero past
    // the injected tail instead of refusing.
    drawn_same(
        &device,
        "stencil tail x8u24 at base",
        &[
            colour_at(0x4000),
            writer(0x1000, 0x6000, 0x4080, DF32_S8_STORE, 1.0),
            reader(0x4000, 8, 5, 32, 0x15, 0, 0.9),
        ],
        None,
    );
    golden_refused(
        &device,
        "depth and stencil tails",
        &[
            colour_at(0x4000),
            writer(0x1000, 0x4080, 0x4100, DF32_S8_STORE, 1.0),
            reader(0x4000, 8, 6, 32, 0x0c, 0, 0.9167),
        ],
    );
    let tails = drawn_bytes(
        &[
            colour_at(0x4000),
            writer(0x1000, 0x4080, 0x4100, DF32_S8_STORE, 1.0),
            reader(0x4000, 8, 6, 32, 0x0c, 0, 0.9167),
        ],
        "depth and stencil tails",
    );
    assert!(
        tails
            .chunks_exact(4)
            .take(8)
            .all(|texel| texel == [0, 0, 0, 0]),
        "the uncovered tail row stands zero whole: {tails:?}"
    );
    // Away from the base, a plane-shaped window
    // touching standing colour refuses whole whatever
    // wrote last, and with no plane standing at all:
    // the descriptor reads colour bytes no plane
    // spelling serves away from the base it names.
    for (what, chain) in [
        (
            "x8u24 win colour only",
            vec![colour_at(0x4000), reader(0x4010, 4, 4, 32, 0x15, 0, 0.125)],
        ),
        (
            "u16 win colour only",
            vec![colour_at(0x4000), reader(0x4010, 4, 4, 32, 0x09, 0, 0.125)],
        ),
        (
            "u8 win colour only",
            vec![colour_at(0x4000), reader(0x4004, 4, 4, 32, 0x00, 0, 0.125)],
        ),
        (
            "colour last x8u24 win",
            vec![
                w(),
                colour_at(0x4000),
                reader(0x4010, 4, 4, 32, 0x15, 0, 0.125),
            ],
        ),
        (
            "colour last u16 win",
            vec![
                w(),
                colour_at(0x4000),
                reader(0x4010, 4, 4, 32, 0x09, 0, 0.125),
            ],
        ),
        (
            "plane last x8u24 win",
            vec![
                colour_at(0x4000),
                w(),
                reader(0x4010, 4, 4, 32, 0x15, 0, 0.125),
            ],
        ),
        (
            "grace plane x8u24 offset",
            vec![
                colour_at(0x4000),
                writer(0x1000, 0x4080, 0x5000, DF32_S8_STORE, 1.0),
                reader(0x4010, 4, 5, 32, 0x15, 0, 0.9),
            ],
        ),
    ] {
        refused_same(&device, what, &chain);
    }
    golden_refused(
        &device,
        "diag colour plane",
        &[
            colour_at(0x4000),
            writer(0x1000, 0x4080, 0x5000, DF32_S8_STORE, 1.0),
            reader(0x4000, 8, 4, 64, 0x0c, 0, 0.875),
        ],
    );
    refused_same(
        &device,
        "f32 win colour only",
        &[colour_at(0x4000), f32_reader(0x4010, 4, 4, 32, 0.125)],
    );
    // The colour-spelled window over the same bytes
    // draws where colour wrote last, and where the
    // plane did it injects the plane bytes it spells
    // and stands zero over the padding between them.
    // A diagonal colour descriptor crossing the plane
    // draws the same way, its last row in the plane's
    // stride padding standing zero whole.
    drawn_same(
        &device,
        "colour last colour desc win",
        &[
            w(),
            colour_at(0x4000),
            reader(0x4010, 4, 4, 32, 0x0c, 0, 0.125),
        ],
        Some([0, 255, 0, 255]),
    );
    let diag = drawn_bytes(
        &[
            colour_at(0x4000),
            writer(0x1000, 0x4080, 0x5000, DF32_S8_STORE, 1.0),
            reader(0x4000, 8, 4, 64, 0x0c, 0, 0.875),
        ],
        "diag colour plane",
    );
    assert!(
        diag.chunks_exact(4)
            .take(8)
            .all(|texel| texel == [0, 0, 0, 0]),
        "the diagonal padding row stands zero whole: {diag:?}"
    );
    golden_refused(
        &device,
        "plane last colour desc win",
        &[
            colour_at(0x4000),
            w(),
            reader(0x4010, 4, 4, 32, 0x0c, 0, 0.125),
        ],
    );
    let plane_last = drawn_bytes(
        &[
            colour_at(0x4000),
            w(),
            reader(0x4010, 4, 4, 32, 0x0c, 0, 0.125),
        ],
        "plane last colour desc win",
    );
    assert!(
        plane_last
            .chunks_exact(4)
            .take(8)
            .all(|texel| texel != [255, 255, 0, 255] && texel != [0, 255, 0, 255])
            && plane_last.chunks_exact(4).take(8).any(|texel| texel[2] > 0),
        "the plane bytes stand injected, never stale or colour: {plane_last:?}"
    );
}

#[test]
fn a_grace_row_beside_a_plane_draws_where_no_plane_byte_stands() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    // A plane standing only in the grace row's pitch
    // padding names no sampled byte: the descriptor
    // draws its colour rows and the zero grace row.
    let mut wide = colour_at(0x4000);
    wide.target.as_mut().expect("target").stride_px = 16;
    drawn_same(
        &device,
        "plane in grace padding",
        &[
            wide,
            writer(0x1000, 0x4120, 0x5000, DF32_S8_STORE, 1.0),
            reader(0x4000, 8, 5, 64, 0x0c, 0, 0.9),
        ],
        Some([0, 0, 0, 0]),
    );
    // A gamma reader crossing into an unstored plane
    // tail retains the writer and injects its bytes,
    // as a plain reader does: gamma routes the decoded
    // image, never which writer's bytes stand.
    let mut gamma = reader(0x4000, 8, 5, 32, 0x0c, 0, 0.9);
    std::sync::Arc::make_mut(&mut gamma.draws[0].gxp.as_mut().expect("gxp").textures)[0]
        .tex
        .gamma = true;
    drawn_same(
        &device,
        "gamma crossing unstored plane tail",
        &[
            colour_at(0x4000),
            writer(0x1000, 0x4080, 0x5000, 0x0006_6000, 1.0),
            gamma,
        ],
        None,
    );
}

#[test]
fn a_committed_plane_claims_nothing_inexact() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let yellow = Some([255, 255, 0, 255]);
    // A window over a plane only an earlier chain
    // stored samples the captured bytes, witness or
    // none, alone or after an unrelated pass, in every
    // spelling the byte seam carries.
    cross_drawn(
        &device,
        "cross win unwritten",
        &[plane_writer()],
        &[reader(0x4010, 4, 4, 128, 0x15, 0, 0.125)],
        yellow,
    );
    cross_drawn(
        &device,
        "cross win written",
        &[plane_writer()],
        &[written(reader(0x4010, 4, 4, 128, 0x15, 0, 0.125))],
        yellow,
    );
    cross_drawn(
        &device,
        "cross win after unrelated",
        &[plane_writer()],
        &[colour_at(0x9000), reader(0x4010, 4, 4, 128, 0x15, 0, 0.125)],
        yellow,
    );
    cross_drawn(
        &device,
        "cross stencil win",
        &[plane_writer()],
        &[reader(0x5004, 4, 4, 32, 0x00, 0, 0.125)],
        yellow,
    );
    cross_drawn(
        &device,
        "cross u16 win",
        &[plane_writer()],
        &[reader(0x4010, 4, 4, 128, 0x09, 0, 0.125)],
        yellow,
    );
    cross_drawn(
        &device,
        "cross colour desc win",
        &[plane_writer()],
        &[reader(0x4010, 4, 4, 128, 0x0c, 0, 0.125)],
        yellow,
    );
    // A committed colour surface claims only where
    // the guest bytes stand unwritten: the exact and
    // windowed colour samples answer there, the
    // captured bytes stand where they do not, and a
    // plane-shaped window over the claimed colour
    // refuses away from its base.
    cross_drawn(
        &device,
        "cross colour exact unwritten",
        &[colour_at(0x4000)],
        &[reader(0x4000, 8, 4, 32, 0x15, 0, 0.125)],
        Some([255, 1, 0, 255]),
    );
    cross_drawn(
        &device,
        "cross colour exact written",
        &[colour_at(0x4000)],
        &[written(reader(0x4000, 8, 4, 32, 0x15, 0, 0.125))],
        yellow,
    );
    cross_drawn(
        &device,
        "cross colour win unwritten",
        &[colour_at(0x4000)],
        &[reader(0x4010, 4, 4, 32, 0x0c, 0, 0.125)],
        Some([0, 255, 0, 255]),
    );
    cross_drawn(
        &device,
        "cross colour win written",
        &[colour_at(0x4000)],
        &[written(reader(0x4010, 4, 4, 32, 0x0c, 0, 0.125))],
        yellow,
    );
    cross_refused(
        &device,
        "cross colour win x8u24 unwritten",
        &[colour_at(0x4000)],
        &[reader(0x4010, 4, 4, 32, 0x15, 0, 0.125)],
    );
    cross_drawn(
        &device,
        "cross u16 at retained base unwritten",
        &[colour_at(0x4000)],
        &[reader(0x4000, 8, 4, 16, 0x09, 0, 0.125)],
        Some([254, 0, 0, 255]),
    );
    cross_drawn(
        &device,
        "cross u16 at retained base written",
        &[colour_at(0x4000)],
        &[written(reader(0x4000, 8, 4, 16, 0x09, 0, 0.125))],
        yellow,
    );
    // Colour and plane committed together: where the
    // plane wrote last the captured bytes stand, and
    // where colour did the claimed colour refuses the
    // plane-shaped window unwritten and answers
    // captured written.
    cross_drawn(
        &device,
        "cross plane last win",
        &[colour_at(0x4000), plane_writer()],
        &[reader(0x4010, 4, 4, 128, 0x15, 0, 0.125)],
        yellow,
    );
    cross_refused(
        &device,
        "cross colour last win unwritten",
        &[plane_writer(), colour_at(0x4000)],
        &[reader(0x4010, 4, 4, 32, 0x15, 0, 0.125)],
    );
    cross_drawn(
        &device,
        "cross colour last win written",
        &[plane_writer(), colour_at(0x4000)],
        &[written(reader(0x4010, 4, 4, 32, 0x15, 0, 0.125))],
        yellow,
    );
    // A committed plane tail injects nothing into a
    // later chain's crossing: the grace row stands
    // zero where the colour overlay ends.
    cross_drawn(
        &device,
        "cross plane tail grace",
        &[writer(0x1000, 0x4080, 0x5000, DF32_S8_STORE, 1.0)],
        &[colour_at(0x4000), reader(0x4000, 8, 5, 32, 0x0c, 0, 0.9)],
        Some([0, 0, 0, 0]),
    );
    // An empty pass naming a plane claims nothing,
    // and an ordinary pitched descriptor uploads its
    // captured texels at whatever pitch it spells.
    let mut empty = plane_writer();
    empty.draws.clear();
    drawn_same(
        &device,
        "empty plane writer win",
        &[empty, colour_at(0x9000), reader(0x4010, 4, 4, 128, 0x15, 0, 0.125)],
        yellow,
    );
    for (what, read) in [
        ("pitched upload", reader(0x4000, 4, 4, 128, 0x0c, 0, 0.125)),
        ("pitched u16 upload", reader(0x4000, 4, 4, 128, 0x09, 0, 0.125)),
        ("row under tight", reader(0x4000, 8, 4, 16, 0x0c, 0, 0.125)),
        ("row zero", reader(0x4000, 8, 4, 0, 0x0c, 0, 0.125)),
    ] {
        drawn_same(&device, what, &[read], yellow);
    }
}

/// One chain drawn whole on the refounded renderer
/// alone, its final target's bytes: the shapes below
/// stand past the frozen golden records, so their
/// pictures answer against the same chain spelled
/// without the crossing feature, byte for byte.
fn drawn_bytes(chain: &[RenderScene], what: &str) -> Vec<u8> {
    let mut guest = GuestRecorder::open().expect("guest opens");
    guest
        .execute_chain(chain, CLEAR, 64)
        .unwrap_or_else(|why| panic!("{what}: refused {why:?}"))
        .last()
        .expect("target")
        .rgba
        .clone()
}

#[test]
fn a_mip_or_msaa_crossing_draws_its_plane_bytes() {
    let _knob = knob_read_lock();
    let Some(_device) = open_device() else { return };
    // The plain crossing whole: colour rows, then the
    // grace row standing in an unstored plane's tail,
    // its bytes injected from the retained writer.
    let plain = drawn_bytes(
        &[
            colour_at(0x4000),
            writer(0x1000, 0x4080, 0x5000, 0x0006_6000, 1.0),
            reader(0x4000, 8, 5, 32, 0x0c, 0, 0.9),
        ],
        "plain crossing",
    );
    // A mip-chained reader crosses in the same byte
    // space: its declared levels route where the chain
    // generates, never which writer's bytes stand in
    // the base level. Guest-authored levels, a
    // generated chain over the routed spelling, a
    // generated chain over a packed conversion and a
    // gamma reader with guest levels all draw the
    // plain crossing's base picture whole, sampled at
    // the base level.
    let mip_reader = |base: u32, width: u32, gamma: bool, guest: bool| {
        let mut read = reader(0x4000, width, 5, 32, base, 0, 0.9);
        let tex =
            &mut std::sync::Arc::make_mut(&mut read.draws[0].gxp.as_mut().expect("gxp").textures)
                [0]
                .tex;
        tex.gamma = gamma;
        tex.levels = 2;
        tex.mip_filter = 1;
        tex.lod_min = 0;
        if guest {
            let mips = [9u8, 99, 199, 255].repeat(8);
            tex.guest_mips = Some(vitars_platform::gpu::GuestMips {
                levels: 2,
                bytes: mips.len(),
                texels: Texels::ready(mips),
            });
        }
        read
    };
    for (what, read, want) in [
        ("mip guest crossing", mip_reader(0x0c, 8, false, true), &plain),
        (
            "mip generated crossing",
            mip_reader(0x0c, 8, false, false),
            &plain,
        ),
    ] {
        let bytes = drawn_bytes(
            &[
                colour_at(0x4000),
                writer(0x1000, 0x4080, 0x5000, 0x0006_6000, 1.0),
                read,
            ],
            what,
        );
        assert_eq!(&bytes, want, "{what} draws the plain base picture");
    }
    let packed_plain = drawn_bytes(
        &[
            colour_at(0x4000),
            writer(0x1000, 0x4080, 0x5000, 0x0006_6000, 1.0),
            reader(0x4000, 8, 5, 32, 0x02, 0, 0.9),
        ],
        "packed crossing",
    );
    let packed_mip = drawn_bytes(
        &[
            colour_at(0x4000),
            writer(0x1000, 0x4080, 0x5000, 0x0006_6000, 1.0),
            mip_reader(0x02, 8, false, false),
        ],
        "mip packed crossing",
    );
    assert_eq!(packed_mip, packed_plain, "mip packed draws the plain base");
    let mut gamma = reader(0x4000, 8, 5, 32, 0x0c, 0, 0.9);
    std::sync::Arc::make_mut(&mut gamma.draws[0].gxp.as_mut().expect("gxp").textures)[0]
        .tex
        .gamma = true;
    let gamma_plain = drawn_bytes(
        &[
            colour_at(0x4000),
            writer(0x1000, 0x4080, 0x5000, 0x0006_6000, 1.0),
            gamma,
        ],
        "gamma crossing",
    );
    let gamma_mip = drawn_bytes(
        &[
            colour_at(0x4000),
            writer(0x1000, 0x4080, 0x5000, 0x0006_6000, 1.0),
            mip_reader(0x0c, 8, true, true),
        ],
        "gamma mip crossing",
    );
    assert_eq!(gamma_mip, gamma_plain, "gamma mip draws the plain base");
    // A multisampled writer's plane stands as its
    // stored sample grid: the grace row reads the
    // grid's first row, both samples of the drawn
    // left half, where the single-sample writer's row
    // reads the drawn half then the cleared half.
    let mut msaa = writer(0x1000, 0x4080, 0x5000, 0x0006_6000, 1.0);
    {
        let target = msaa.target.as_mut().expect("target");
        target.multisample = 2;
        target.msaa_downscale = true;
    }
    let msaa_bytes = drawn_bytes(
        &[colour_at(0x4000), msaa, reader(0x4000, 8, 5, 32, 0x0c, 0, 0.9)],
        "msaa writer crossing",
    );
    let plain_row: Vec<&[u8]> = plain.chunks_exact(4).take(8).collect();
    let msaa_row: Vec<&[u8]> = msaa_bytes.chunks_exact(4).take(8).collect();
    assert!(
        msaa_row.iter().all(|texel| *texel == plain_row[0]),
        "msaa grace row stands the drawn samples whole: {msaa_row:?} beside {plain_row:?}"
    );
    assert_ne!(
        plain_row[0], plain_row[7],
        "the plain row spells drawn then cleared"
    );
    // The stencil plane of a multisampled writer
    // crosses the same way, a byte a sample: the
    // grace row stands the drawn stencil whole.
    let mut msaa_stencil = writer(0x1000, 0x6000, 0x4080, 0x0006_6000, 1.0);
    {
        let target = msaa_stencil.target.as_mut().expect("target");
        target.multisample = 2;
        target.msaa_downscale = true;
    }
    let stencil_bytes = drawn_bytes(
        &[
            colour_at(0x4000),
            msaa_stencil,
            reader(0x4000, 8, 5, 32, 0x0c, 0, 0.9),
        ],
        "msaa stencil crossing",
    );
    let stencil_row: Vec<&[u8]> = stencil_bytes.chunks_exact(4).take(8).collect();
    assert!(
        stencil_row[..2]
            .iter()
            .all(|texel| *texel == [255, 255, 255, 255])
            && stencil_row[2..].iter().all(|texel| *texel == [0, 0, 0, 0]),
        "msaa stencil grace row stands drawn then grace zero: {stencil_row:?}"
    );
    // An exact plane under a mip descriptor converts
    // whole and generates below the conversion, the
    // base picture standing as the single-level
    // descriptor draws it, depth and stencil alike.
    for (what, read) in [
        ("depth exact mip", reader(0x4000, 8, 4, 128, 0x12, 0, 0.125)),
        ("stencil exact mip", reader(0x5000, 8, 4, 32, 0x00, 0, 0.125)),
    ] {
        let base = drawn_bytes(&[plane_writer(), read.clone()], what);
        let mut mip = read;
        let tex =
            &mut std::sync::Arc::make_mut(&mut mip.draws[0].gxp.as_mut().expect("gxp").textures)
                [0]
                .tex;
        tex.levels = 2;
        tex.mip_filter = 1;
        tex.lod_min = 0;
        let bytes = drawn_bytes(&[plane_writer(), mip], what);
        assert_eq!(bytes, base, "{what} draws the converted base picture");
    }
    // A generated mip chain over retained colour with
    // no plane crossing at all - the exact surface and
    // a window of it - copies the reconstruction out
    // and generates below it, drawing the base picture
    // the single-level descriptor draws.
    for (what, width, height) in [
        ("exact mip generated", 8, 4),
        ("window mip generated", 4, 4),
    ] {
        let mut read = mip_reader(0x0c, width, false, false);
        std::sync::Arc::make_mut(&mut read.draws[0].gxp.as_mut().expect("gxp").textures)[0]
            .tex
            .height = height;
        let bytes = drawn_bytes(&[colour_at(0x4000), read], what);
        let base = drawn_bytes(
            &[
                colour_at(0x4000),
                reader(0x4000, width, height, 32, 0x0c, 0, 0.9),
            ],
            "retained base",
        );
        assert_eq!(bytes, base, "{what} draws the retained base picture");
    }
}

#[test]
fn a_depthless_pass_naming_a_plane_claims_no_plane_byte() {
    let _knob = knob_read_lock();
    let Some(_device) = open_device() else { return };
    // A pass naming a stale depth address while no
    // draw touches depth or stencil and no hand-off
    // stands writes no plane byte: the grace row past
    // the colour surface draws zero whole instead of
    // refusing under a plane nobody wrote.
    let mut depthless = colour_at(0x9000);
    depthless.depth_addr = 0x4080;
    depthless.zls_control = DF32_S8_STORE & !0x4;
    let gxp = depthless.draws[0].gxp.as_mut().expect("gxp");
    gxp.depth_write = false;
    gxp.depth_func = 7 << 22;
    let bytes = drawn_bytes(
        &[
            colour_at(0x4000),
            depthless,
            reader(0x4000, 8, 5, 32, 0x0c, 0, 0.9),
        ],
        "depthless named plane grace",
    );
    assert!(
        bytes
            .chunks_exact(4)
            .take(8)
            .all(|texel| texel == [0, 0, 0, 0]),
        "the grace row stands zero where no plane byte was written: {bytes:?}"
    );
}

#[test]
fn a_colour_pass_over_a_chain_plane_keeps_its_writer() {
    let _knob = knob_read_lock();
    let Some(_device) = open_device() else { return };
    // Colour, a plane writer at the grace address, an
    // intervening colour pass over that address, then
    // a reader past both: the intervening colour wrote
    // last over its rows and the plane still answers
    // the row past it, stored or retained for the
    // reader alone. Retiring the chain-written plane
    // at the colour commit refused the reader whole.
    for (what, zls) in [("stored", DF32_S8_STORE), ("retained", 0x0006_6000)] {
        let past = drawn_bytes(
            &[
                colour_at(0x4000),
                writer(0x1000, 0x4080, 0x5000, zls, 1.0),
                colour_at(0x4080),
                reader(0x4000, 8, 9, 32, 0x0c, 0, 8.5 / 9.0),
            ],
            what,
        );
        // The plane's second row stands as its first:
        // the strip wrote both whole.
        let plain = drawn_bytes(
            &[
                colour_at(0x4000),
                writer(0x1000, 0x4080, 0x5000, zls, 1.0),
                reader(0x4000, 8, 5, 32, 0x0c, 0, 0.9),
            ],
            what,
        );
        assert_eq!(
            &past[..32],
            &plain[..32],
            "{what}: the row past the intervening colour stands the plane's bytes"
        );
        let over = drawn_bytes(
            &[
                colour_at(0x4000),
                writer(0x1000, 0x4080, 0x5000, zls, 1.0),
                colour_at(0x4080),
                reader(0x4000, 8, 9, 32, 0x0c, 0, 4.5 / 9.0),
            ],
            what,
        );
        assert!(
            over.chunks_exact(4)
                .take(8)
                .all(|texel| texel == [0, 255, 0, 255]),
            "{what}: the intervening colour wrote last over its rows: {over:?}"
        );
    }
}

#[test]
fn a_df32_s8_writer_naming_no_stencil_plane_still_injects() {
    let _knob = knob_read_lock();
    let Some(_device) = open_device() else { return };
    // DF32_S8 with no stencil address named: the depth
    // plane stands exact and injects its grace row as
    // the named-stencil spelling does, stored or
    // retained for the reader alone. Judging the
    // writer unknown refused the crossing whole.
    for (what, zls) in [("stored", DF32_S8_STORE), ("retained", 0x0006_6000)] {
        let unnamed = drawn_bytes(
            &[
                colour_at(0x4000),
                writer(0x1000, 0x4080, 0, zls, 1.0),
                reader(0x4000, 8, 5, 32, 0x0c, 0, 0.9),
            ],
            what,
        );
        let named = drawn_bytes(
            &[
                colour_at(0x4000),
                writer(0x1000, 0x4080, 0x5000, zls, 1.0),
                reader(0x4000, 8, 5, 32, 0x0c, 0, 0.9),
            ],
            what,
        );
        assert_eq!(unnamed, named, "{what}: depth bytes stand either way");
    }
}

#[test]
fn a_wide_reader_after_a_narrow_one_retains_its_writer() {
    let _knob = knob_read_lock();
    let Some(_device) = open_device() else { return };
    // Two readers at one address, extent and pitch in
    // different spellings: the narrow one's tight rows
    // miss the plane in its last row's padding, the
    // wide one's cross it. Deduplicating the later
    // readers without the base format dropped the wide
    // crossing, so its writer never retained and the
    // wide reader drew the colour bytes the plane
    // overwrote.
    let wide_row = |chain: &[RenderScene]| {
        let mut guest = GuestRecorder::open().expect("guest opens");
        guest
            .execute_chain(chain, CLEAR, 64)
            .unwrap_or_else(|why| panic!("wide after narrow: refused {why:?}"))
            .get(2)
            .expect("wide reader target")
            .rgba
            .clone()
    };
    let crossed = wide_row(&[
        colour_at(0x4000),
        writer(0x1000, 0x4070, 0x5000, 0x0006_6000, 1.0),
        reader(0x4000, 8, 4, 32, 0x0c, 0, 0.875),
        at_addr(reader(0x4000, 8, 4, 32, 0x00, 0, 0.125), 0x90000),
    ]);
    let alone = wide_row(&[
        colour_at(0x4000),
        writer(0x1000, 0x4070, 0x5000, 0x0006_6000, 1.0),
        reader(0x4000, 8, 4, 32, 0x0c, 0, 0.875),
    ]);
    assert_eq!(
        crossed, alone,
        "the wide reader stands its plane bytes whole either way"
    );
}

fn resized(mut shape: RenderScene, width: u32, height: u32) -> RenderScene {
    let target = shape.target.as_mut().expect("target");
    target.width = width;
    target.height = height;
    target.stride_px = width;
    shape
}

#[test]
fn a_large_crossing_draws_its_plane_bytes() {
    let _knob = knob_read_lock();
    let Some(_device) = open_device() else { return };
    // The plain crossing's grace row, for the exact
    // drawn and cleared depth bytes a crossing serves.
    let plain = drawn_bytes(
        &[
            colour_at(0x4000),
            writer(0x1000, 0x4080, 0x5000, 0x0006_6000, 1.0),
            reader(0x4000, 8, 5, 32, 0x0c, 0, 0.9),
        ],
        "plain crossing reference",
    );
    let drawn_texel: [u8; 4] = plain[..4].try_into().expect("texel");
    let cleared_texel: [u8; 4] = plain[28..32].try_into().expect("texel");
    assert_ne!(drawn_texel, cleared_texel);

    // A gameplay-size crossing: 256x16 colour rows, then
    // 80 rows of retained depth plane under one
    // 256x96 descriptor. The plane part alone stands
    // past the old 64KiB injection cap, which refused
    // the whole chain to a software frame.
    let large = drawn_bytes(
        &[
            resized(colour_at(0x4_0000), 256, 16),
            resized(
                writer(0x1_0000, 0x4_4000, 0x9_0000, 0x0006_6000, 1.0),
                256,
                80,
            ),
            reader(0x4_0000, 256, 96, 1024, 0x0c, 0, 95.5 / 96.0),
        ],
        "large crossing",
    );
    assert!(
        large
            .chunks_exact(4)
            .take(8)
            .all(|texel| texel == drawn_texel || texel == cleared_texel),
        "the large crossing's last row stands plane bytes, never stale yellow: {large:?}"
    );
    assert!(
        large
            .chunks_exact(4)
            .take(8)
            .any(|texel| texel == cleared_texel),
        "the large crossing serves the cleared depth bytes: {large:?}"
    );
}

#[test]
fn a_gameplay_crossing_draws_over_padding_and_blocked_planes() {
    let _knob = knob_read_lock();
    let Some(_device) = open_device() else { return };
    // The logged gameplay shape whole: a 1440x408
    // descriptor at row 5760 in format 0x0c over a
    // 720x408 colour surface, crossing past its end
    // into the retained depth plane standing after it,
    // nine writers in the byte space. The plane's
    // stride padding and a tiled plane's bytes past its
    // origin spell no injection, and neither may refuse
    // the chain whole: the colour rows and the plane
    // bytes an injection spells stand exact, the rest
    // stands on the zero base, never the stale captured
    // yellow and never a repeated picture.
    const BASE: u32 = 0x8ac5_fec0;
    const PLANE: u32 = BASE + 720 * 408 * 4;
    let full = |shape: RenderScene| {
        let mut shape = resized(shape, 720, 408);
        for draw in &mut shape.draws {
            draw.viewport = [360.0, 360.0, 204.0, -204.0, 0.5, 0.5];
            if let Some(gxp) = draw.gxp.as_mut() {
                gxp.viewport = draw.viewport;
            }
        }
        shape
    };
    let chain = |zls: u32, stencil_at_plane: bool, msaa: bool, read: RenderScene| {
        let mut plane_writer = full(writer(
            0x200_0000,
            if stencil_at_plane { 0x300_0000 } else { PLANE },
            if stencil_at_plane { PLANE } else { 0x300_0000 },
            zls,
            1.0,
        ));
        if msaa {
            let target = plane_writer.target.as_mut().expect("target");
            target.multisample = 2;
            target.msaa_downscale = true;
        }
        vec![
            colour_at(0x1000),
            colour_at(0x2000),
            colour_at(0x3000),
            colour_at(0x4000),
            colour_at(0x5000),
            colour_at(0x6000),
            full(colour_at(BASE)),
            plane_writer,
            read,
        ]
    };
    // A 736-sample plane stride: tight rows inject,
    // the 64 padding bytes a row stand zero.
    let strided = DF32_S8_STORE | (22 << 3);
    for (what, zls, stencil_at_plane, msaa) in [
        ("stride padding", strided, false, false),
        ("tiled plane", strided | 0x0001_1000, false, false),
        ("stencil plane", strided, true, false),
        ("msaa writer", DF32_S8_STORE, false, true),
    ] {
        let colour_row = drawn_bytes(
            &chain(
                zls,
                stencil_at_plane,
                msaa,
                reader(BASE, 1440, 408, 5760, 0x0c, 0, 0.25),
            ),
            what,
        );
        assert!(
            colour_row
                .chunks_exact(4)
                .take(8)
                .all(|texel| texel == [0, 255, 0, 255]),
            "{what}: the colour rows stand exact green: {colour_row:?}"
        );
        let plane_row = drawn_bytes(
            &chain(
                zls,
                stencil_at_plane,
                msaa,
                reader(BASE, 1440, 408, 5760, 0x0c, 0, 0.75),
            ),
            what,
        );
        assert!(
            plane_row
                .chunks_exact(4)
                .take(8)
                .all(|texel| texel != [255, 255, 0, 255]),
            "{what}: the plane rows never stand stale yellow: {plane_row:?}"
        );
        assert!(
            plane_row
                .chunks_exact(4)
                .take(8)
                .any(|texel| texel[2] > 0 || texel == [0, 0, 0, 0]),
            "{what}: the plane rows stand injected or zero: {plane_row:?}"
        );
    }
    // The same crossing under a blending reader: alpha
    // from the injected depth bytes blends over the
    // clear instead of refusing the chain.
    let mut blended = reader(BASE, 1440, 408, 5760, 0x0c, 0, 0.75);
    {
        let gxp = blended.draws[0].gxp.as_mut().expect("gxp");
        gxp.blend = true;
        gxp.blend_state = [15, 1, 1, 4, 5, 1, 5];
    }
    let blended_row = drawn_bytes(&chain(strided, false, false, blended), "blended crossing");
    assert!(
        blended_row
            .chunks_exact(4)
            .take(8)
            .all(|texel| texel != [255, 255, 0, 255]),
        "blended crossing never stands stale yellow: {blended_row:?}"
    );
    // A tiled plane standing over the colour surface
    // itself: its blocked bytes stand zero whole, and
    // the green it replaced never paints through them.
    let blocked_over = drawn_bytes(
        &[
            full(colour_at(BASE)),
            full(writer(
                0x200_0000,
                BASE,
                0x300_0000,
                DF32_S8_STORE | (22 << 3) | 0x0001_1000,
                1.0,
            )),
            reader(BASE, 1440, 408, 5760, 0x0c, 0, 0.25),
        ],
        "blocked over colour",
    );
    assert!(
        blocked_over
            .chunks_exact(4)
            .take(8)
            .all(|texel| texel == [0, 0, 0, 0]),
        "blocked bytes stand zero, never the colour under them: {blocked_over:?}"
    );
    // A packed conversion spelling crosses the same
    // byte space at its own texel width and draws.
    let packed = drawn_bytes(
        &chain(
            strided,
            false,
            false,
            reader(BASE, 2880, 408, 5760, 0x02, 0, 0.25),
        ),
        "packed crossing",
    );
    assert!(
        packed
            .chunks_exact(4)
            .take(8)
            .all(|texel| texel != [255, 255, 0, 255])
            && packed
                .chunks_exact(4)
                .take(8)
                .any(|texel| texel != [0, 0, 0, 0]),
        "packed crossing draws its colour bytes: {packed:?}"
    );
    // Written guest bytes keep refusing the short
    // crossing whole: their uncovered bytes hold data
    // no zero base may stand for.
    let mut guest = GuestRecorder::open().expect("guest opens");
    let refused = guest
        .execute_chain(
            &chain(
                strided,
                false,
                false,
                written(reader(BASE, 1440, 408, 5760, 0x0c, 0, 0.25)),
            ),
            CLEAR,
            64,
        )
        .expect_err("written crossing refuses whole");
    assert!(
        format!("{refused:?}").contains("coverage-short"),
        "written crossing names its family: {refused:?}"
    );
    // A swizzled raw payload is no identity layout: its
    // Morton order still refuses whole named, never a
    // row-linear reconstruction over permuted texels.
    let mut swizzled = reader(BASE, 1440, 408, 5760, 0x0c, 0, 0.25);
    {
        let tex =
            &mut std::sync::Arc::make_mut(&mut swizzled.draws[0].gxp.as_mut().expect("gxp").textures)
                [0]
                .tex;
        let raw = tex.raw.as_mut().expect("raw payload");
        raw.src_levels[0].swizzled = true;
        raw.src_levels[0].padded_x = 2048;
        raw.src_levels[0].padded_y = 512;
    }
    let mut guest = GuestRecorder::open().expect("guest opens");
    let refused = guest
        .execute_chain(&chain(strided, false, false, swizzled), CLEAR, 64)
        .expect_err("swizzled crossing refuses whole");
    assert!(
        format!("{refused:?}").contains("shape")
            && format!("{refused:?}").contains("swizzled=1"),
        "swizzled crossing names its layout: {refused:?}"
    );
}

#[test]
fn an_unwritten_superseded_claim_draws_its_guest_bytes() {
    let _knob = knob_read_lock();
    let Some(_device) = open_device() else { return };
    // The logged transition shape: a 512x256 colour
    // surface, a depth store overlapping its range past
    // the descriptor's rows superseding it whole, then
    // an unwritten 360x204 descriptor sampling it. The
    // claim refused every such chain whole; the guest
    // bytes the descriptor names stand uniform and
    // seed the upload instead.
    let mut store = colour_at(0x30_0000);
    store.depth_addr = 0x16_1a80;
    store.zls_control = 0x0004_4000 | 0x4;
    let bytes = drawn_bytes(
        &[
            resized(colour_at(0x10_0000), 512, 256),
            store,
            reader(0x10_0000, 360, 204, 1440, 0x0c, 0, 0.5),
        ],
        "unwritten superseded claim 360x204",
    );
    assert!(
        bytes
            .chunks_exact(4)
            .take(8)
            .all(|texel| texel == [255, 255, 0, 255]),
        "the descriptor draws its captured guest bytes: {bytes:?}"
    );
}

#[test]
fn a_repeated_plan_refusal_refuses_from_the_memo() {
    let _knob = knob_read_lock();
    let Some(_device) = open_device() else { return };
    // A descriptor naming its own target past its edge
    // refuses in planning, after the scenes before it
    // staged. The same exact chain again refuses from
    // the memo before any pass plans, under the same
    // name, instead of staging every draw to refuse at
    // the same site.
    let chain = [reader(0x8_0000, 16, 4, 64, 0x0c, 0, 0.125)];
    let mut guest = GuestRecorder::open().expect("guest opens");
    let first = guest
        .execute_chain(&chain, CLEAR, 64)
        .expect_err("first chain refuses in planning");
    for _ in 0..2 {
        let again = guest
            .execute_chain(&chain, CLEAR, 64)
            .expect_err("repeated chain refuses whole");
        let again = format!("{again:?}");
        assert!(
            again.contains(";memo=1")
                && again.replace(";memo=1", "") == format!("{first:?}"),
            "the memo refuses under the first refusal's name: {again} beside {first:?}"
        );
    }
    assert!(
        guest.summary().contains("refused_memo_hits=2"),
        "both repeats refused from the memo: {}",
        guest.summary()
    );
}

