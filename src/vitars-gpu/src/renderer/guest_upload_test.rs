//! Upload-shaped guest textures on a real device,
//! written from zero for the refounded renderer: gamma
//! and mip-chained byte textures and the float seams
//! uploading their captured texels whole, the guest's
//! own chain where it authored one and a generated
//! chain where it did not, an exact retained surface
//! under a gamma descriptor, a gamma or mip window
//! over retained colour, and a captured float upload
//! over a plane an earlier chain committed. Compared
//! byte for byte against the expected renderer on
//! lavapipe. Skips where no Vulkan device opens, unless
//! `VITARS_REQUIRE_VULKAN` requires one.

use super::*;
use super::tests::{at_addr, eligible};
use crate::renderer::fixtures::{
    draw, knob_read_lock, open_device, scene, textured_draw,
};
use crate::renderer::golden::{ExpectedChain, ExpectedScene, GoldenRenderer};
use vitars_platform::gpu::{GuestMips, GxmDraw, GxmTexture, Texels};

const CLEAR: [f32; 4] = [0.0, 0.0, 0.0, 1.0];

fn tex_mut(draw: &mut GxmDraw) -> &mut GxmTexture {
    &mut std::sync::Arc::make_mut(&mut draw.gxp.as_mut().expect("gxp").textures)
        [0]
    .tex
}

fn golden_pixels(device: &GuestRecorder, shape: &RenderScene) -> Vec<u8> {
    let renderer = GoldenRenderer::new(device);
    match renderer.draw_scene(device, shape, CLEAR) {
        ExpectedScene::Drawn(pixels) => pixels,
        ExpectedScene::Ineligible(reason) => {
            panic!("expected refused upload shape: {}", reason.as_str())
        }
    }
}

fn compare_scene(
    guest: &mut GuestRecorder,
    device: &GuestRecorder,
    shape: &RenderScene,
    what: &str,
) {
    let expected = golden_pixels(device, shape);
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
    let expected = match renderer
        .draw_chain(device, chain, CLEAR, 64)
        
    {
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

/// One 4x4 byte texture declaring three levels, sampled
/// pinned to its last level so the chain itself, not
/// level 0, paints the picture.
fn mip_draw(gamma: bool, guest_chain: bool) -> GxmDraw {
    let mut shape = eligible(textured_draw(2, 0.0, 1.0));
    let tex = tex_mut(&mut shape);
    tex.width = 4;
    tex.height = 4;
    tex.row_bytes = 16;
    tex.gamma = gamma;
    tex.levels = 3;
    tex.mip_filter = 1;
    tex.min_filter_linear = true;
    tex.mag_filter_linear = true;
    tex.lod_min = 2;
    let mut level0 = Vec::new();
    for y in 0..4u8 {
        for x in 0..4u8 {
            level0.extend_from_slice(&[x * 60, y * 60, 200, 255]);
        }
    }
    tex.rgba = Texels::ready(level0);
    if guest_chain {
        // Level 1 is 2x2, level 2 the one texel the
        // pinned sample must paint whole.
        let mut mips = Vec::new();
        for texel in [
            [10, 20, 30, 255],
            [40, 50, 60, 255],
            [70, 80, 90, 255],
            [100, 110, 120, 255],
        ] {
            mips.extend_from_slice(&texel);
        }
        mips.extend_from_slice(&[12, 200, 90, 255]);
        tex.guest_mips = Some(GuestMips {
            levels: 3,
            bytes: mips.len(),
            texels: Texels::ready(mips),
        });
    }
    shape
}

fn half_texels(texels: &[[u16; 4]]) -> Vec<u8> {
    texels
        .iter()
        .flat_map(|texel| texel.iter().flat_map(|lane| lane.to_le_bytes()))
        .collect()
}

#[test]
fn gamma_mip_and_float_uploads_paint_exact() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");

    // Gamma alone: the sRGB spelling decodes each texel
    // before it paints, point and linear alike.
    for linear in [false, true] {
        let mut shape = eligible(textured_draw(2, 0.0, 1.0));
        let tex = tex_mut(&mut shape);
        tex.gamma = true;
        tex.min_filter_linear = linear;
        tex.mag_filter_linear = linear;
        tex.rgba = Texels::ready(vec![128, 64, 32, 255, 255, 128, 0, 255]);
        compare_scene(&mut guest, &device, &scene(vec![shape]), "gamma upload");
    }

    // Mip chains pinned to the last level: the guest's
    // own levels as written, a generated chain, and a
    // generated chain under gamma, whose levels average
    // in linear light.
    for (gamma, guest_chain, what) in [
        (false, true, "guest mip chain"),
        (false, false, "generated mip chain"),
        (true, false, "generated gamma mip chain"),
        (true, true, "guest gamma mip chain"),
    ] {
        compare_scene(
            &mut guest,
            &device,
            &scene(vec![mip_draw(gamma, guest_chain)]),
            what,
        );
    }

    // A declared chain the sampler may not filter
    // between still stands at its levels for the lod
    // clamp, and a one-level texture under a mip ask
    // keeps its one level.
    let mut shape = mip_draw(false, false);
    tex_mut(&mut shape).mip_filter = 0;
    compare_scene(
        &mut guest,
        &device,
        &scene(vec![shape]),
        "unfiltered mip chain",
    );

    // The float seams upload whole: half lanes and the
    // two 32-bit lanes, point and linear.
    for linear in [false, true] {
        let mut shape = eligible(textured_draw(2, 0.0, 1.0));
        let tex = tex_mut(&mut shape);
        tex.texel = TexelSeam::Rgba16Float;
        tex.base_format = 0x1b;
        tex.row_bytes = 16;
        tex.min_filter_linear = linear;
        tex.mag_filter_linear = linear;
        tex.rgba = Texels::ready(half_texels(&[
            [0x3c00, 0x3800, 0x3400, 0x3c00],
            [0x0000, 0x3c00, 0x3800, 0x3c00],
        ]));
        compare_scene(
            &mut guest,
            &device,
            &scene(vec![shape]),
            "float16 upload",
        );

        let mut shape = eligible(textured_draw(2, 0.0, 1.0));
        let tex = tex_mut(&mut shape);
        tex.texel = TexelSeam::Rg32Float;
        tex.base_format = 0x1e;
        tex.row_bytes = 16;
        tex.min_filter_linear = linear;
        tex.mag_filter_linear = linear;
        let mut bytes = Vec::new();
        for lane in [1.0f32, 0.5, 0.25, 1.0] {
            bytes.extend_from_slice(&lane.to_le_bytes());
        }
        tex.rgba = Texels::ready(bytes);
        compare_scene(&mut guest, &device, &scene(vec![shape]), "rg32 upload");
    }

    // A float chain declared and generated, pinned to
    // its last level.
    let mut shape = eligible(textured_draw(2, 0.0, 1.0));
    let tex = tex_mut(&mut shape);
    tex.width = 2;
    tex.height = 2;
    tex.texel = TexelSeam::Rgba16Float;
    tex.base_format = 0x1b;
    tex.row_bytes = 16;
    tex.levels = 2;
    tex.mip_filter = 1;
    tex.min_filter_linear = true;
    tex.mag_filter_linear = true;
    tex.lod_min = 1;
    tex.rgba = Texels::ready(half_texels(&[
        [0x3c00, 0x0000, 0x0000, 0x3c00],
        [0x0000, 0x3c00, 0x0000, 0x3c00],
        [0x0000, 0x0000, 0x3c00, 0x3c00],
        [0x3c00, 0x3c00, 0x3c00, 0x3c00],
    ]));
    compare_scene(&mut guest, &device, &scene(vec![shape]), "float mip chain");
}

#[test]
fn gamma_and_mip_windows_over_retained_colour_paint_exact() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let renderer = GoldenRenderer::new(&device);

    // An exact retained surface under a gamma
    // descriptor binds through the sRGB view of the
    // same texels; the stale captured bytes never paint.
    let writer = scene(vec![eligible(draw([0.5, 0.25, 0.125, 1.0]))]);
    let mut reader = eligible(textured_draw(2, 0.0, 1.0));
    {
        let tex = tex_mut(&mut reader);
        tex.data_addr = 0x1000;
        tex.width = 8;
        tex.height = 4;
        tex.base_format = 0x0c;
        tex.row_bytes = 32;
        tex.gamma = true;
        tex.guest_bytes_unwritten = true;
        tex.rgba = Texels::ready([255, 0, 255, 255].repeat(32));
    }
    compare_chain(
        &mut guest,
        &renderer,
        &device,
        &[writer.clone(), scene(vec![reader])],
        "gamma exact retained",
    );

    // An exact retained surface under a mip descriptor
    // stands its chain whole only where the guest
    // authored the levels below the reconstruction;
    // without them the expected chain refuses whole
    // under Texture, gamma or not, rather than
    // generating a chain over its own surface.
    for (gamma, guest_chain, what) in [
        (false, false, "mip exact retained generated"),
        (false, true, "mip exact retained guest chain"),
        (true, false, "gamma mip exact retained"),
    ] {
        let mut reader = eligible(textured_draw(2, 0.0, 1.0));
        let tex = tex_mut(&mut reader);
        tex.data_addr = 0x1000;
        tex.width = 8;
        tex.height = 4;
        tex.base_format = 0x0c;
        tex.row_bytes = 32;
        tex.gamma = gamma;
        tex.levels = 3;
        tex.mip_filter = 1;
        tex.min_filter_linear = true;
        tex.mag_filter_linear = true;
        tex.lod_min = 2;
        tex.guest_bytes_unwritten = true;
        tex.rgba = Texels::ready([255, 0, 255, 255].repeat(32));
        if guest_chain {
            // Level 1 is 4x2, level 2 is 2x1.
            let mips = [200, 30, 90, 255].repeat(10);
            tex.guest_mips = Some(GuestMips {
                levels: 3,
                bytes: mips.len(),
                texels: Texels::ready(mips),
            });
        }
        let chain = [writer.clone(), scene(vec![reader])];
        if guest_chain {
            compare_chain(&mut guest, &renderer, &device, &chain, what);
        } else {
            match renderer.draw_chain(&device, &chain, CLEAR, 64) {
                ExpectedChain::Ineligible(reason) => {
                    assert_eq!(reason, IneligibleReason::Texture, "{what} expected")
                }
                ExpectedChain::Drawn(_) => panic!("{what} expected drew"),
            }
            // Past the frozen record: the exact surface
            // copies out and its chain generates from
            // the reconstruction, pinned to the last
            // level, so the uniform picture stands
            // whole where the proven chain refused.
            let ours = guest
                .execute_chain(&chain, CLEAR, 64)
                .unwrap_or_else(|why| panic!("{what} draws past the record: {why:?}"));
            let row = &ours.last().expect("target").rgba;
            assert!(
                row.chunks_exact(4)
                    .all(|texel| texel == &row[..4] && texel[3] == 255),
                "{what} stands uniform whole: {row:?}"
            );
            if !gamma {
                assert_eq!(&row[..4], [128, 64, 32, 255], "{what} base colour");
            }
        }
    }

    // A gamma window and a mip window over the retained
    // picture copy the overlay out and spell it as the
    // descriptor asks; the mip window's chain generates
    // from the reconstruction, pinned to its last level.
    for (gamma, levels, guest_chain, what) in [
        (true, 1, false, "gamma window"),
        (false, 3, true, "mip window guest chain"),
        (false, 3, false, "mip window generated"),
        (true, 3, true, "gamma mip window guest chain"),
        (true, 3, false, "gamma mip window generated"),
    ] {
        let mut reader = eligible(textured_draw(2, 0.0, 1.0));
        let tex = tex_mut(&mut reader);
        tex.data_addr = 0x1000;
        tex.width = 4;
        tex.height = 4;
        tex.base_format = 0x0c;
        tex.row_bytes = 32;
        tex.gamma = gamma;
        tex.levels = levels;
        tex.mip_filter = 1;
        tex.min_filter_linear = true;
        tex.mag_filter_linear = true;
        tex.lod_min = levels - 1;
        tex.guest_bytes_unwritten = true;
        tex.rgba = Texels::ready([255, 0, 255, 255].repeat(16));
        if guest_chain {
            let mips = [9, 99, 199, 255].repeat(5);
            tex.guest_mips = Some(GuestMips {
                levels,
                bytes: mips.len(),
                texels: Texels::ready(mips),
            });
        }
        let chain = [writer.clone(), scene(vec![reader])];
        if levels > 1 && !guest_chain {
            // Past the frozen record, which refused a
            // declared chain nobody authored over
            // retained colour: the window copies out
            // and generates below the reconstruction,
            // pinned to its last level.
            match renderer.draw_chain(&device, &chain, CLEAR, 64) {
                ExpectedChain::Ineligible(reason) => {
                    assert_eq!(reason, IneligibleReason::Texture, "{what} expected")
                }
                ExpectedChain::Drawn(_) => panic!("{what} expected drew"),
            }
            let ours = guest
                .execute_chain(&chain, CLEAR, 64)
                .unwrap_or_else(|why| panic!("{what} draws past the record: {why:?}"));
            let row = &ours.last().expect("target").rgba;
            assert!(
                row.chunks_exact(4)
                    .all(|texel| texel == &row[..4] && texel[3] == 255),
                "{what} stands uniform whole: {row:?}"
            );
            if !gamma {
                assert_eq!(&row[..4], [128, 64, 32, 255], "{what} base colour");
            }
        } else {
            compare_chain(&mut guest, &renderer, &device, &chain, what);
        }
    }
}

#[test]
fn a_captured_float_upload_over_a_committed_plane_paints_exact() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let renderer = GoldenRenderer::new(&device);

    // An earlier chain stores a depth plane at 0x4000
    // and commits it; a later chain's plain float
    // descriptor at that address with captured texels
    // standing uploads them whole, the committed plane
    // claiming nothing inexact.
    let mut writer = scene(vec![eligible(draw([1.0, 0.0, 0.0, 1.0]))]);
    writer.depth_addr = 0x4000;
    writer.zls_control = 0x0004_4000 | 0x4;
    compare_chain(&mut guest, &renderer, &device, &[writer], "plane store");

    let mut reader = eligible(textured_draw(2, 0.0, 1.0));
    let tex = tex_mut(&mut reader);
    tex.data_addr = 0x4000;
    tex.texel = TexelSeam::Rgba16Float;
    tex.base_format = 0x1b;
    tex.row_bytes = 16;
    tex.rgba = Texels::ready(half_texels(&[
        [0x3800, 0x3400, 0x3c00, 0x3c00],
        [0x3c00, 0x3800, 0x0000, 0x3c00],
    ]));
    compare_chain(
        &mut guest,
        &renderer,
        &device,
        &[scene(vec![reader])],
        "float over committed plane",
    );

    // The same descriptor inside the chain that writes
    // the plane, at a window into it, refuses whole
    // under Texture on both sides: the plane this chain
    // wrote claims its bytes inexact.
    let mut writer = scene(vec![eligible(draw([1.0, 0.0, 0.0, 1.0]))]);
    writer.depth_addr = 0x4000;
    writer.zls_control = 0x0004_4000 | 0x4;
    let mut reader = eligible(textured_draw(2, 0.0, 1.0));
    let tex = tex_mut(&mut reader);
    tex.data_addr = 0x4010;
    tex.texel = TexelSeam::Rgba16Float;
    tex.base_format = 0x1b;
    tex.row_bytes = 16;
    tex.rgba = Texels::ready(half_texels(&[
        [0x3800, 0x3400, 0x3c00, 0x3c00],
        [0x3c00, 0x3800, 0x0000, 0x3c00],
    ]));
    let chain = [writer, scene(vec![reader])];
    match renderer
        .draw_chain(&device, &chain, CLEAR, 64)
        
    {
        ExpectedChain::Ineligible(reason) => {
            assert_eq!(reason, IneligibleReason::Texture, "expected family")
        }
        ExpectedChain::Drawn(_) => {
            panic!("expected drew a float window into its plane")
        }
    }
    match guest.execute_chain(&chain, CLEAR, 64) {
        Err(GuestError::Refused { reason, .. }) => {
            assert_eq!(reason, IneligibleReason::Texture, "refounded family")
        }
        other => panic!("float window into plane stands: {other:?}"),
    }
}

/// A plain uploaded texture stays resident: one upload
/// serves every draw naming it in a chain and every
/// later chain, the sampler beside it created once,
/// while changed texels under the same identity and a
/// gamma respelling of the same texels each upload
/// fresh, and a retained surface written over its
/// guest bytes invalidates the resident copy whole.
#[test]
fn a_plain_texture_uploads_once_and_hits_across_chains() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let count = |summary: &str, name: &str| -> u64 {
        summary
            .split_whitespace()
            .find_map(|word| word.strip_prefix(name))
            .unwrap_or_else(|| panic!("summary count {name}: {summary}"))
            .parse()
            .expect("summary count number")
    };
    let chain = |draw: GxmDraw| vec![scene((0..8).map(|_| draw.clone()).collect())];
    let plain = eligible(textured_draw(2, 0.25, 0.75));
    let first = guest
        .execute_chain(&chain(plain.clone()), CLEAR, 64)
        .expect("first chain");
    let after_first = guest.summary();
    assert_eq!(count(&after_first, "tex_misses="), 1, "{after_first}");
    assert_eq!(count(&after_first, "tex_uploads="), 1, "{after_first}");
    assert_eq!(count(&after_first, "tex_hits="), 7, "{after_first}");
    assert_eq!(count(&after_first, "samplers="), 1, "{after_first}");
    let second = guest
        .execute_chain(&chain(plain.clone()), CLEAR, 64)
        .expect("second chain");
    let after_second = guest.summary();
    assert_eq!(first[0].rgba, second[0].rgba, "resident pixels");
    assert_eq!(count(&after_second, "tex_misses="), 1, "{after_second}");
    assert_eq!(count(&after_second, "tex_uploads="), 1, "{after_second}");
    assert_eq!(count(&after_second, "tex_hits="), 15, "{after_second}");
    // The expected chain paints the same pixels.
    let renderer = GoldenRenderer::new(&device);
    let expected = match renderer
        .draw_chain(&device, &chain(plain.clone()), CLEAR, 64)
        
    {
        ExpectedChain::Drawn(targets) => targets,
        ExpectedChain::Ineligible(reason) => {
            panic!("expected refused resident shape: {}", reason.as_str())
        }
    };
    assert_eq!(second[0].rgba, &*expected[0].rgba, "expected pixels");
    // Changed texels under the same identity upload
    // fresh and paint the new colour, never the stale
    // resident copy.
    let mut changed = plain.clone();
    tex_mut(&mut changed).rgba = Texels::ready(vec![0, 0, 255, 255, 0, 0, 255, 255]);
    let third = guest
        .execute_chain(&chain(changed), CLEAR, 64)
        .expect("changed chain");
    let after_third = guest.summary();
    assert_eq!(count(&after_third, "tex_misses="), 2, "{after_third}");
    assert_eq!(count(&after_third, "tex_uploads="), 2, "{after_third}");
    assert_ne!(third[0].rgba, first[0].rgba, "changed pixels");
    // A gamma respelling of the original texels is its
    // own resident image beside the plain one.
    let mut gamma = plain.clone();
    tex_mut(&mut gamma).gamma = true;
    guest
        .execute_chain(&chain(gamma), CLEAR, 64)
        .expect("gamma chain");
    let after_gamma = guest.summary();
    assert_eq!(count(&after_gamma, "tex_misses="), 3, "{after_gamma}");
    assert_eq!(count(&after_gamma, "tex_cached="), 3, "{after_gamma}");
    // A retained surface written over the texture's
    // guest address invalidates every resident copy of
    // those bytes, plain, changed and gamma alike.
    let writer = at_addr(
        scene(vec![eligible(draw([0.0, 0.0, 1.0, 1.0]))]),
        0x2000,
    );
    guest
        .execute_chain(&[writer], CLEAR, 64)
        .expect("writer chain");
    let after_writer = guest.summary();
    assert_eq!(
        count(&after_writer, "tex_invalidated="),
        3,
        "{after_writer}"
    );
    assert_eq!(count(&after_writer, "tex_cached="), 0, "{after_writer}");
}

/// A resident hit expected by identity stages nothing
/// and forces no decode: planning answers from the
/// resident entry before any texel materialises, for
/// a plain texture, a guest mip chain rebuilt under
/// the chain identity its level-0 key derives, and a
/// generated gamma chain alike. Changed mip contents
/// under the same texture identity and address derive
/// a new chain identity and upload fresh. The miss
/// before each hit stages whole exactly as it always
/// has.
#[test]
fn a_resident_hit_stages_nothing_and_forces_no_decode() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let count = |summary: &str, name: &str| -> u64 {
        summary
            .split_whitespace()
            .find_map(|word| word.strip_prefix(name))
            .unwrap_or_else(|| panic!("summary count {name}: {summary}"))
            .parse()
            .expect("summary count number")
    };
    let chain = |draw: GxmDraw| vec![scene((0..8).map(|_| draw.clone()).collect())];

    // Plain: the second chain's decode panics if read,
    // so only the decode identity can prove its hits.
    let mut plain = eligible(textured_draw(2, 0.25, 0.75));
    tex_mut(&mut plain).rgba =
        Texels::lazy_with_id(0x1111, || vec![255, 0, 0, 255, 0, 255, 0, 255]);
    let first = guest
        .execute_chain(&chain(plain.clone()), CLEAR, 64)
        .expect("plain first chain");
    let staged = count(&guest.summary(), "tex_staged=");
    assert!(staged > 0, "the miss staged whole: {}", guest.summary());
    let mut unread = plain.clone();
    tex_mut(&mut unread).rgba =
        Texels::lazy_with_id(0x1111, || panic!("a resident hit forced the decode"));
    let second = guest
        .execute_chain(&chain(unread), CLEAR, 64)
        .expect("plain hit chain");
    assert_eq!(first[0].rgba, second[0].rgba, "plain hit pixels");
    assert_eq!(
        count(&guest.summary(), "tex_staged="),
        staged,
        "a plain hit staged texels: {}",
        guest.summary()
    );

    // Guest mip chain: level 0 and the guest levels
    // each by decode identity, neither read on the hit
    // chain, whose rebuilt handles share no allocation
    // with the upload's.
    let mut guest_chain = mip_draw(false, true);
    {
        let tex = tex_mut(&mut guest_chain);
        let level0 = tex.rgba.clone();
        tex.rgba = Texels::lazy_with_id(0x2222, move || (*level0).clone());
        let mips = tex.guest_mips.as_mut().expect("guest mips");
        let levels = mips.texels.clone();
        mips.texels = Texels::lazy_with_id(0x2223, move || (*levels).clone());
    }
    let first = guest
        .execute_chain(&chain(guest_chain.clone()), CLEAR, 64)
        .expect("guest chain first");
    let staged = count(&guest.summary(), "tex_staged=");
    let uploads = count(&guest.summary(), "tex_uploads=");
    let mut unread = guest_chain.clone();
    {
        let tex = tex_mut(&mut unread);
        tex.rgba =
            Texels::lazy_with_id(0x2222, || panic!("a guest-chain hit forced level 0"));
        tex.guest_mips.as_mut().expect("guest mips").texels =
            Texels::lazy_with_id(0x2223, || panic!("a guest-chain hit forced the levels"));
    }
    let second = guest
        .execute_chain(&chain(unread), CLEAR, 64)
        .expect("guest chain hit");
    assert_eq!(first[0].rgba, second[0].rgba, "guest chain hit pixels");
    assert_eq!(
        count(&guest.summary(), "tex_staged="),
        staged,
        "a guest-chain hit staged texels: {}",
        guest.summary()
    );
    assert_eq!(
        count(&guest.summary(), "tex_uploads="),
        uploads,
        "a guest-chain hit uploaded: {}",
        guest.summary()
    );
    // Changed mip contents under the same texture
    // identity and address: the new chain identity
    // misses whole, stages and uploads fresh, and the
    // pinned last level paints its new texel.
    let mut changed = guest_chain.clone();
    {
        let mut fresh = mip_draw(false, true);
        let tex = tex_mut(&mut changed);
        tex.rgba = tex_mut(&mut fresh).rgba.clone();
        let mips = tex.guest_mips.as_mut().expect("guest mips");
        let mut levels = (*mips.texels).clone();
        let last = levels.len() - 4;
        levels[last..].copy_from_slice(&[240, 30, 200, 255]);
        mips.texels = Texels::lazy_with_id(0x2224, move || levels.clone());
    }
    let changed_pixels = guest
        .execute_chain(&chain(changed), CLEAR, 64)
        .expect("changed guest chain");
    assert_ne!(changed_pixels[0].rgba, first[0].rgba, "changed mip pixels");
    assert_eq!(
        count(&guest.summary(), "tex_uploads="),
        uploads + 1,
        "changed mips uploaded fresh: {}",
        guest.summary()
    );
    assert!(
        count(&guest.summary(), "tex_staged=") > staged,
        "changed mips staged whole: {}",
        guest.summary()
    );

    // Generated gamma chain: the sRGB spelling and the
    // generated levels stand in the resident key, so
    // its hit stages no chain either.
    let mut gamma = mip_draw(true, false);
    {
        let tex = tex_mut(&mut gamma);
        let level0 = tex.rgba.clone();
        tex.rgba = Texels::lazy_with_id(0x3333, move || (*level0).clone());
    }
    let first = guest
        .execute_chain(&chain(gamma.clone()), CLEAR, 64)
        .expect("gamma chain first");
    let staged = count(&guest.summary(), "tex_staged=");
    let mut unread = gamma.clone();
    tex_mut(&mut unread).rgba =
        Texels::lazy_with_id(0x3333, || panic!("a gamma hit forced the decode"));
    let second = guest
        .execute_chain(&chain(unread), CLEAR, 64)
        .expect("gamma chain hit");
    assert_eq!(first[0].rgba, second[0].rgba, "gamma hit pixels");
    assert_eq!(
        count(&guest.summary(), "tex_staged="),
        staged,
        "a gamma hit staged texels: {}",
        guest.summary()
    );
    let _ = device;
}

/// One scene stages a resident texture once however
/// many draws bind it: planning runs whole before the
/// first draw records its upload into the resident
/// cache, so a later binding in the same scene stands
/// on that first upload instead of staging the texels
/// again a draw. Eighty distinct textures bound twice
/// each, interleaved past any small memo, stage once
/// each alike. Pixel-exact against the expected chain.
#[test]
fn a_scene_stages_one_resident_texture_once() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let count = |summary: &str, name: &str| -> u64 {
        summary
            .split_whitespace()
            .find_map(|word| word.strip_prefix(name))
            .unwrap_or_else(|| panic!("summary count {name}: {summary}"))
            .parse()
            .expect("summary count number")
    };
    let mut sample = eligible(textured_draw(2, 0.25, 0.75));
    {
        let tex = tex_mut(&mut sample);
        tex.data_addr = 0x400_0000;
        tex.width = 64;
        tex.height = 64;
        tex.row_bytes = 64 * 4;
        tex.rgba = Texels::ready(
            (0..64 * 64)
                .flat_map(|at| [(at % 251) as u8, (at % 241) as u8, 128, 255])
                .collect(),
        );
    }
    let chain = vec![scene((0..64).map(|_| sample.clone()).collect())];
    let ours = guest.execute_chain(&chain, CLEAR, 64).expect("first chain");
    let summary = guest.summary();
    assert_eq!(
        count(&summary, "tex_staged="),
        64 * 64 * 4,
        "one upload staged once for 64 draws: {summary}"
    );
    assert_eq!(count(&summary, "tex_uploads="), 1, "{summary}");
    assert_eq!(count(&summary, "tex_hits="), 63, "{summary}");
    assert_eq!(count(&summary, "tex_cached="), 1, "{summary}");
    assert_eq!(
        count(&summary, "knob_reads="),
        3,
        "planning knobs read once a scene, not per draw: {summary}"
    );
    let renderer = GoldenRenderer::new(&device);
    let expected = match renderer
        .draw_chain(&device, &chain, CLEAR, 64)
        
    {
        ExpectedChain::Drawn(targets) => targets,
        ExpectedChain::Ineligible(reason) => {
            panic!("expected refused: {}", reason.as_str())
        }
    };
    assert_eq!(ours[0].rgba.as_slice(), &*expected[0].rgba, "pixels");

    // Eighty distinct identities, each bound twice with
    // every first binding before any second: each stages
    // its own 8x8 texels once, never twice.
    let distinct: Vec<GxmDraw> = (0..80)
        .map(|at| {
            let mut draw = sample.clone();
            let tex = tex_mut(&mut draw);
            tex.key = 0x9000 + at;
            tex.width = 8;
            tex.height = 8;
            tex.row_bytes = 8 * 4;
            tex.rgba = Texels::ready([at as u8, 90, 160, 255].repeat(64));
            draw
        })
        .collect();
    let draws: Vec<GxmDraw> = distinct.iter().chain(&distinct).cloned().collect();
    let chain = vec![scene(draws)];
    guest.execute_chain(&chain, CLEAR, 64).expect("distinct chain");
    let summary = guest.summary();
    assert_eq!(
        count(&summary, "tex_staged="),
        64 * 64 * 4 + 80 * 8 * 8 * 4,
        "each distinct texture staged once: {summary}"
    );
    assert_eq!(count(&summary, "tex_uploads="), 81, "{summary}");

    // The same identity under a rebuilt identity-less
    // decode: identity proves nothing in planning, the
    // first binding stages whole and hits the pinned
    // copy at record, and the entry adopts that decode
    // so the other 63 bindings stand on it stripped
    // instead of staging to compare a draw.
    let mut rebuilt = sample.clone();
    tex_mut(&mut rebuilt).rgba = Texels::ready(
        (0..64 * 64)
            .flat_map(|at| [(at % 251) as u8, (at % 241) as u8, 128, 255])
            .collect(),
    );
    let chain = vec![scene((0..64).map(|_| rebuilt.clone()).collect())];
    let ours = guest.execute_chain(&chain, CLEAR, 64).expect("rebuilt chain");
    let summary = guest.summary();
    assert_eq!(
        count(&summary, "tex_staged="),
        64 * 64 * 4 + 80 * 8 * 8 * 4 + 64 * 64 * 4,
        "a rebuilt decode staged once: {summary}"
    );
    assert_eq!(count(&summary, "tex_uploads="), 81, "{summary}");
    assert_eq!(
        count(&summary, "knob_reads="),
        9,
        "each scene reads its knobs once more: {summary}"
    );
    assert_eq!(ours[0].rgba.as_slice(), &*expected[0].rgba, "rebuilt pixels");
}

/// A resident hit standing late in the cache answers
/// its place whole instead of scanning every entry
/// ahead of it a binding: sixty-four distinct textures
/// seed the cache, then sixty-four draws bind the last
/// one seeded, and sixty-four more alternate the first
/// and the last, each chain comparing a handful of
/// entries whole where the standing scan compared the
/// cache's whole working set a draw. Pixel-exact
/// against the expected chain whole.
#[test]
fn a_late_resident_hit_answers_by_place_not_by_scan() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let count = |summary: &str, name: &str| -> u64 {
        summary
            .split_whitespace()
            .find_map(|word| word.strip_prefix(name))
            .unwrap_or_else(|| panic!("summary count {name}: {summary}"))
            .parse()
            .expect("summary count number")
    };
    let distinct: Vec<GxmDraw> = (0..64u64)
        .map(|at| {
            let mut draw = eligible(textured_draw(2, 0.25, 0.75));
            let tex = tex_mut(&mut draw);
            tex.key = 0x7000 + at;
            tex.data_addr = 0x400_0000 + at as u32 * 0x1000;
            tex.width = 8;
            tex.height = 8;
            tex.row_bytes = 8 * 4;
            tex.rgba = Texels::ready([(at * 4) as u8, 90, 160, 255].repeat(64));
            draw
        })
        .collect();
    guest
        .execute_chain(&[scene(distinct.clone())], CLEAR, 64)
        .expect("seed chain");
    assert_eq!(
        count(&guest.summary(), "tex_cached="),
        64,
        "{}",
        guest.summary()
    );

    // The last texture seeded stands behind every other
    // entry: sixty-four bindings of it compare their
    // standing place, not the sixty-four entries ahead.
    let chain = vec![scene((0..64).map(|_| distinct[63].clone()).collect())];
    let scanned = count(&guest.summary(), "tex_scanned=");
    guest.execute_chain(&chain, CLEAR, 64).expect("late chain");
    let summary = guest.summary();
    assert!(
        count(&summary, "tex_scanned=") - scanned <= 192,
        "a late resident hit scanned the cache a draw: {summary}"
    );
    let renderer = GoldenRenderer::new(&device);
    compare_chain(&mut guest, &renderer, &device, &chain, "late resident");

    // Alternating the first and last entries stands the
    // same: each answers its own place whole, neither
    // evicting the other's answer a binding.
    let draws: Vec<GxmDraw> = (0..64)
        .map(|at| distinct[if at % 2 == 0 { 0 } else { 63 }].clone())
        .collect();
    let chain = vec![scene(draws)];
    let scanned = count(&guest.summary(), "tex_scanned=");
    guest.execute_chain(&chain, CLEAR, 64).expect("alternating chain");
    let summary = guest.summary();
    assert!(
        count(&summary, "tex_scanned=") - scanned <= 192,
        "alternating resident hits scanned the cache a draw: {summary}"
    );
    compare_chain(&mut guest, &renderer, &device, &chain, "alternating resident");
}

/// Plain-texture speed shape, run explicitly: one
/// 256x256 texture sampled by 64 draws a pass at
/// 960x544, the shape a gameplay pass carries, through
/// both renderers whole. Lavapipe only: it bounds host
/// recording, upload and submission cost and says
/// nothing about phone frame time.
#[test]
#[ignore = "bench: run with --ignored"]
fn bench_plain_texture_chain() {
    let _knob = knob_read_lock();
    let Some(_device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let mut sample = eligible(textured_draw(2, 0.25, 0.75));
    let tex = tex_mut(&mut sample);
    tex.data_addr = 0x400_0000;
    tex.width = 256;
    tex.height = 256;
    tex.row_bytes = 256 * 4;
    tex.rgba = Texels::ready(
        (0..256 * 256)
            .flat_map(|at| [(at % 251) as u8, (at % 241) as u8, 128, 255])
            .collect(),
    );
    let mut shape = scene((0..64).map(|_| sample.clone()).collect());
    let target = shape.target.as_mut().expect("target");
    target.width = 960;
    target.height = 544;
    target.stride_px = 960;
    for draw in &mut shape.draws {
        draw.viewport = [480.0, 480.0, 272.0, -272.0, 0.5, 0.5];
        if let Some(gxp) = draw.gxp.as_mut() {
            gxp.viewport = draw.viewport;
        }
    }
    let chain = vec![shape];
    let rounds = 20;
    guest.execute_chain(&chain, CLEAR, 64).expect("warmup");
    let start = std::time::Instant::now();
    for _ in 0..rounds {
        guest.execute_chain(&chain, CLEAR, 64).expect("bench guest");
    }
    let guest_elapsed = start.elapsed();
    eprintln!(
        "plain texture chain x{rounds} (lavapipe only, 960x544, 64 draws, \
         one 256x256 texture): refounded {:?} ({:?}/chain); {}",
        guest_elapsed,
        guest_elapsed / rounds,
        guest.summary()
    );
}
