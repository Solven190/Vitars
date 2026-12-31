//! The depth-window overlay on a real device, written
//! from zero for the refounded renderer: a descriptor
//! meeting a retained depth or stencil plane past the
//! exact shape - a window inside the plane, a differing
//! pitch, several planes and surfaces meeting, the
//! grace row - judged as the proven chain judges it.
//! Probing the proven chain first pinned the semantics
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
//! family, against the proven chain on lavapipe. Skips
//! where no Vulkan device opens, unless
//! `VITARS_REQUIRE_VULKAN` requires one.

use super::*;
use super::tests::{at_addr, eligible};
use crate::vulkan::oracle_fixtures::{
    draw, knob_read_lock, open_device, scene, textured_draw,
};
use crate::vulkan::{Device, GxmChainOutcome, GxmSceneRenderer};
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
fn drawn_same(device: &Device, what: &str, chain: &[RenderScene], want: Option<[u8; 4]>) {
    let mut renderer = GxmSceneRenderer::new(device);
    let proven = match renderer
        .draw_chain(device, chain, CLEAR, 64)
        .expect("proven chain")
    {
        GxmChainOutcome::Drawn(targets) => targets,
        GxmChainOutcome::Ineligible(reason) => {
            panic!("{what}: proven refused {}", reason.as_str())
        }
    };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let ours = guest
        .execute_chain(chain, CLEAR, 64)
        .unwrap_or_else(|why| panic!("{what}: refounded refused {why:?}"));
    assert_eq!(ours.len(), proven.len(), "{what} target count");
    for (ours, proven) in ours.iter().zip(&proven) {
        assert_eq!(ours.data_addr, proven.data_addr, "{what} addr");
        assert_eq!(
            (ours.width, ours.height, ours.stride_px),
            (proven.width, proven.height, proven.stride_px),
            "{what} extent"
        );
        assert_eq!(ours.rgba.as_slice(), &*proven.rgba, "{what} bytes");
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
fn refused_same(device: &Device, what: &str, chain: &[RenderScene]) {
    let mut renderer = GxmSceneRenderer::new(device);
    match renderer
        .draw_chain(device, chain, CLEAR, 64)
        .expect("proven chain")
    {
        GxmChainOutcome::Drawn(_) => panic!("{what}: proven drew"),
        GxmChainOutcome::Ineligible(reason) => {
            assert_eq!(reason, IneligibleReason::Texture, "{what} proven family")
        }
    }
    let mut guest = GuestRecorder::open().expect("guest opens");
    let refused = guest
        .execute_chain(chain, CLEAR, 64)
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

/// Two chains in sequence on both renderers: the first
/// draws on both, the second draws byte for byte.
fn cross_drawn(
    device: &Device,
    what: &str,
    first: &[RenderScene],
    second: &[RenderScene],
    want: Option<[u8; 4]>,
) {
    let mut renderer = GxmSceneRenderer::new(device);
    let mut guest = GuestRecorder::open().expect("guest opens");
    let proven_first = match renderer
        .draw_chain(device, first, CLEAR, 64)
        .expect("proven first")
    {
        GxmChainOutcome::Drawn(targets) => targets,
        GxmChainOutcome::Ineligible(reason) => {
            panic!("{what}: proven first refused {}", reason.as_str())
        }
    };
    let ours_first = guest.execute_chain(first, CLEAR, 64).expect("first chain");
    assert_eq!(ours_first.len(), proven_first.len(), "{what} first count");
    let proven = match renderer
        .draw_chain(device, second, CLEAR, 64)
        .expect("proven second")
    {
        GxmChainOutcome::Drawn(targets) => targets,
        GxmChainOutcome::Ineligible(reason) => {
            panic!("{what}: proven refused {}", reason.as_str())
        }
    };
    let ours = guest
        .execute_chain(second, CLEAR, 64)
        .unwrap_or_else(|why| panic!("{what}: refounded refused {why:?}"));
    assert_eq!(ours.len(), proven.len(), "{what} target count");
    for (ours, proven) in ours.iter().zip(&proven) {
        assert_eq!(ours.rgba.as_slice(), &*proven.rgba, "{what} bytes");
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
    device: &Device,
    what: &str,
    first: &[RenderScene],
    second: &[RenderScene],
) {
    let mut renderer = GxmSceneRenderer::new(device);
    let mut guest = GuestRecorder::open().expect("guest opens");
    let _ = renderer.draw_chain(device, first, CLEAR, 64);
    let _ = guest.execute_chain(first, CLEAR, 64);
    match renderer
        .draw_chain(device, second, CLEAR, 64)
        .expect("proven second")
    {
        GxmChainOutcome::Drawn(_) => panic!("{what}: proven drew"),
        GxmChainOutcome::Ineligible(reason) => {
            assert_eq!(reason, IneligibleReason::Texture, "{what} proven family")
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
        ("colour desc win", reader(0x4010, 4, 4, 128, 0x0c, 0, 0.125)),
        ("sel2 win", reader(0x4010, 4, 4, 128, 0x15, 2, 0.125)),
        ("u16 win", reader(0x4010, 4, 4, 128, 0x09, 0, 0.125)),
        ("stencil win right", reader(0x5004, 4, 4, 32, 0x00, 0, 0.125)),
        ("stencil win left", reader(0x5000, 4, 4, 32, 0x00, 0, 0.125)),
        ("stencil smaller", reader(0x5000, 8, 2, 32, 0x00, 0, 0.25)),
        ("stencil grace", reader(0x5000, 8, 5, 32, 0x00, 0, 0.9)),
        ("stencil at depth", reader(0x4010, 4, 4, 128, 0x00, 0, 0.125)),
        ("depth at stencil", reader(0x5010, 4, 4, 32, 0x15, 0, 0.125)),
        ("diag pitch96", reader(0x4000, 8, 6, 96, 0x15, 0, 0.25)),
        ("u8u8 exact", reader(0x4000, 8, 4, 16, 0x02, 0, 0.125)),
        ("u8u8 win", reader(0x4010, 4, 4, 128, 0x02, 0, 0.125)),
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
        drawn_same(&device, what, &[w(), read], None);
    }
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
    // descriptor cannot cover refuse whole.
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
    refused_same(
        &device,
        "depth and stencil tails",
        &[
            colour_at(0x4000),
            writer(0x1000, 0x4080, 0x4100, DF32_S8_STORE, 1.0),
            reader(0x4000, 8, 6, 32, 0x0c, 0, 0.9167),
        ],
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
            vec![w(), colour_at(0x4000), reader(0x4010, 4, 4, 32, 0x15, 0, 0.125)],
        ),
        (
            "colour last u16 win",
            vec![w(), colour_at(0x4000), reader(0x4010, 4, 4, 32, 0x09, 0, 0.125)],
        ),
        (
            "plane last x8u24 win",
            vec![colour_at(0x4000), w(), reader(0x4010, 4, 4, 32, 0x15, 0, 0.125)],
        ),
        (
            "grace plane x8u24 offset",
            vec![
                colour_at(0x4000),
                writer(0x1000, 0x4080, 0x5000, DF32_S8_STORE, 1.0),
                reader(0x4010, 4, 5, 32, 0x15, 0, 0.9),
            ],
        ),
        (
            "diag colour plane",
            vec![
                colour_at(0x4000),
                writer(0x1000, 0x4080, 0x5000, DF32_S8_STORE, 1.0),
                reader(0x4000, 8, 4, 64, 0x0c, 0, 0.875),
            ],
        ),
    ] {
        refused_same(&device, what, &chain);
    }
    refused_same(
        &device,
        "f32 win colour only",
        &[colour_at(0x4000), f32_reader(0x4010, 4, 4, 32, 0.125)],
    );
    // The colour-spelled window over the same bytes
    // draws where colour wrote last and refuses where
    // the plane did and no mixed plan covers it.
    drawn_same(
        &device,
        "colour last colour desc win",
        &[w(), colour_at(0x4000), reader(0x4010, 4, 4, 32, 0x0c, 0, 0.125)],
        Some([0, 255, 0, 255]),
    );
    refused_same(
        &device,
        "plane last colour desc win",
        &[colour_at(0x4000), w(), reader(0x4010, 4, 4, 32, 0x0c, 0, 0.125)],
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
