//! Conversion spellings under gamma and mip chains on
//! a real device, written from zero for the refounded
//! renderer: a self window under gamma or a wide float
//! spelling, a mip-chained self window refusing whole
//! where no earlier answer stands, and gamma or a mip
//! chain over a packed or wide conversion of retained
//! colour, the guest's own levels below a packed decode
//! and a generated chain below either. Compared byte
//! for byte against the expected chain on lavapipe.
//! Skips where no Vulkan device opens, unless
//! `VITARS_REQUIRE_VULKAN` requires one.

use super::*;
use super::tests::{at_addr, eligible};
use crate::renderer::fixtures::{draw, knob_read_lock, open_device, scene, textured_draw};
use crate::renderer::golden::{ExpectedChain, GoldenRenderer};
use vitars_platform::gpu::{GuestMips, GxmDraw, GxmTexture, Texels};

const CLEAR: [f32; 4] = [0.0, 0.0, 0.0, 1.0];

fn tex_mut(draw: &mut GxmDraw) -> &mut GxmTexture {
    &mut std::sync::Arc::make_mut(&mut draw.gxp.as_mut().expect("gxp").textures)[0].tex
}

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

/// The chain drawn on both renderers whole, every
/// target's bytes exact.
fn compare(device: &GuestRecorder, chain: &[RenderScene], what: &str) -> Vec<GuestChainTarget> {
    let renderer = GoldenRenderer::new(device);
    let expected = match renderer
        .draw_chain(device, chain, CLEAR, 64)
        
    {
        ExpectedChain::Drawn(targets) => targets,
        ExpectedChain::Ineligible(reason) => {
            panic!("{what} expected refused: {}", reason.as_str())
        }
    };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let ours = guest
        .execute_chain(chain, CLEAR, 64)
        .unwrap_or_else(|why| panic!("{what} refused: {why:?}"));
    assert_eq!(ours.len(), expected.len(), "{what} target count");
    for (ours, expected) in ours.iter().zip(&expected) {
        assert_eq!(ours.data_addr, expected.data_addr, "{what} addr");
        assert_eq!(ours.rgba.as_slice(), expected.rgba.as_slice(), "{what} bytes");
    }
    ours
}

/// The chain refused under Texture on both renderers.
fn refuse(device: &GuestRecorder, chain: &[RenderScene], what: &str) {
    let renderer = GoldenRenderer::new(device);
    assert_eq!(
        renderer
            .draw_chain(device, chain, CLEAR, 64)
            ,
        ExpectedChain::Ineligible(IneligibleReason::Texture),
        "{what} expected refuses"
    );
    let mut guest = GuestRecorder::open().expect("guest opens");
    assert!(
        matches!(
            guest.execute_chain(chain, CLEAR, 64),
            Err(GuestError::Refused {
                reason: IneligibleReason::Texture,
                ..
            })
        ),
        "{what} refounded refuses under Texture"
    );
}

/// A reader of a 4x2 window at the target pitch,
/// standing on the right half beside the writer.
fn self_reader(base: u32) -> GxmDraw {
    let mut sample = eligible(textured_draw(2, 0.25, 0.75));
    let tex = tex_mut(&mut sample);
    tex.data_addr = 0x1000;
    tex.width = 4;
    tex.height = 2;
    tex.row_bytes = 32;
    tex.base_format = base;
    tex.guest_bytes_unwritten = true;
    tex.rgba = Texels::ready([255, 255, 0, 255].repeat(8));
    vp(&mut sample, 4.0, 0.0, 4.0, 4.0);
    sample
}

fn self_writer() -> GxmDraw {
    let mut draw = eligible(draw([0.5, 0.25, 0.125, 1.0]));
    vp(&mut draw, 0.0, 0.0, 4.0, 4.0);
    draw
}

fn self_chain(sample: GxmDraw) -> Vec<RenderScene> {
    vec![at_addr(scene(vec![self_writer(), sample]), 0x1000)]
}

/// Declare three levels on a 4x4 descriptor pinned to
/// the last, the guest's own levels below it where
/// asked: level 1 is 2x2, level 2 the one texel the
/// pinned sample paints whole.
fn mip(tex: &mut GxmTexture, guest_chain: bool) {
    tex.width = 4;
    tex.height = 4;
    tex.levels = 3;
    tex.mip_filter = 1;
    tex.min_filter_linear = true;
    tex.mag_filter_linear = true;
    tex.lod_min = 2;
    tex.rgba = Texels::ready([255, 255, 0, 255].repeat(16));
    if guest_chain {
        let mips = [9, 99, 199, 255].repeat(5);
        tex.guest_mips = Some(GuestMips {
            levels: 3,
            bytes: mips.len(),
            texels: Texels::ready(mips),
        });
    }
}

/// A reader over retained colour at 0x1000 in the next
/// pass: a 4x4 window at the surface pitch, or the
/// exact 8x4 surface where the width stands whole.
fn retained_reader(base: u32, width: u32) -> GxmDraw {
    let mut sample = eligible(textured_draw(2, 0.0, 1.0));
    let tex = tex_mut(&mut sample);
    tex.data_addr = 0x1000;
    tex.width = width;
    tex.height = 4;
    tex.row_bytes = 32;
    tex.base_format = base;
    tex.guest_bytes_unwritten = true;
    tex.rgba = Texels::ready([255, 0, 255, 255].repeat((width * 4) as usize));
    sample
}

fn retained_chain(sample: GxmDraw) -> Vec<RenderScene> {
    vec![
        at_addr(scene(vec![eligible(draw([0.5, 0.25, 0.125, 1.0]))]), 0x1000),
        at_addr(scene(vec![sample]), 0x2000),
    ]
}

#[test]
fn gamma_and_wide_self_windows_paint_exact() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };

    // Gamma live, routed and packed alike: the window
    // the writer left reads through the sRGB spelling,
    // point and linear, and the stale yellow never
    // paints.
    for base in [0x0cu32, 0x0f, 0x14] {
        let mut sample = self_reader(base);
        tex_mut(&mut sample).gamma = true;
        compare(
            &device,
            &self_chain(sample),
            &format!("self gamma {base:#x}"),
        );
        let mut sample = self_reader(base);
        let tex = tex_mut(&mut sample);
        tex.gamma = true;
        tex.min_filter_linear = true;
        tex.mag_filter_linear = true;
        compare(
            &device,
            &self_chain(sample),
            &format!("self gamma linear {base:#x}"),
        );
    }
    // Gamma at the scene start: under the reader the
    // clear stands, decoded as the descriptor asks.
    let mut sample = self_reader(0x0f);
    tex_mut(&mut sample).gamma = true;
    vp(&mut sample, 0.0, 0.0, 4.0, 4.0);
    compare(
        &device,
        &[at_addr(scene(vec![sample]), 0x1000)],
        "self gamma start",
    );

    // Every wide four-byte spelling live, on either
    // seam its descriptor carries, gamma naming no
    // float spelling beside it.
    for base in [0x0du32, 0x10, 0x11, 0x12, 0x13, 0x18, 0x19, 0x1a, 0x9a] {
        compare(
            &device,
            &self_chain(self_reader(base)),
            &format!("self wide byte {base:#x}"),
        );
        let mut sample = self_reader(base);
        let tex = tex_mut(&mut sample);
        tex.texel = TexelSeam::Rgba16Float;
        tex.rgba = Texels::ready(vec![0u8; 8 * 8]);
        compare(
            &device,
            &self_chain(sample),
            &format!("self wide half {base:#x}"),
        );
        let mut sample = self_reader(base);
        tex_mut(&mut sample).gamma = true;
        compare(
            &device,
            &self_chain(sample),
            &format!("self wide gamma {base:#x}"),
        );
    }
    // The wide selectors route whole: four-lane,
    // two-lane, one-lane and the outer swap alike.
    for (base, selector) in [
        (0x0du32, 1u32),
        (0x0d, 2),
        (0x0d, 3),
        (0x11, 2),
        (0x11, 5),
        (0x12, 3),
        (0x1a, 1),
        (0x19, 1),
        (0x9a, 1),
    ] {
        let mut sample = self_reader(base);
        tex_mut(&mut sample).swizzle = selector << 12;
        compare(
            &device,
            &self_chain(sample),
            &format!("self wide selector {base:#x}/{selector}"),
        );
    }
    // A wide window at the scene start decodes the
    // clear's words whole, and a float seam's declared
    // chain stands at the one level the window
    // converts.
    let mut sample = self_reader(0x1a);
    vp(&mut sample, 0.0, 0.0, 4.0, 4.0);
    compare(
        &device,
        &[at_addr(scene(vec![sample]), 0x1000)],
        "self wide start",
    );
    let mut sample = self_reader(0x1a);
    {
        let tex = tex_mut(&mut sample);
        tex.texel = TexelSeam::Rgba16Float;
        mip(tex, true);
        tex.texel = TexelSeam::Rgba16Float;
        tex.rgba = Texels::ready(vec![0u8; 16 * 8]);
        let mips = vec![0u8; 5 * 8];
        tex.guest_mips = Some(GuestMips {
            levels: 3,
            bytes: mips.len(),
            texels: Texels::ready(mips),
        });
    }
    compare(&device, &self_chain(sample), "self wide half mip");

    // An earlier answer stands beside the writer for
    // gamma and wide windows alike, where the pass
    // neither wrote the window nor reads under it.
    for base in [0x0cu32, 0x1a] {
        let mut sample = self_reader(base);
        tex_mut(&mut sample).gamma = base == 0x0c;
        let mut beside = eligible(draw([0.0, 0.0, 1.0, 1.0]));
        vp(&mut beside, 4.0, 0.0, 4.0, 4.0);
        compare(
            &device,
            &[
                at_addr(scene(vec![eligible(draw([1.0, 0.0, 0.0, 1.0]))]), 0x1000),
                at_addr(scene(vec![beside, sample]), 0x1000),
            ],
            &format!("self earlier beside {base:#x}"),
        );
    }
}

#[test]
fn mip_self_windows_refuse_where_no_earlier_answer_stands() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };

    // A mip-chained byte descriptor over its own
    // target refuses whole under Texture, routed,
    // packed, gamma and wide alike, the guest's own
    // levels or none: the attachment window generates
    // no chain.
    for base in [0x0cu32, 0x0f, 0x1a] {
        for guest_chain in [true, false] {
            let mut sample = self_reader(base);
            mip(tex_mut(&mut sample), guest_chain);
            refuse(
                &device,
                &self_chain(sample),
                &format!("self mip {base:#x} guest={guest_chain}"),
            );
            let mut sample = self_reader(base);
            let tex = tex_mut(&mut sample);
            mip(tex, guest_chain);
            tex.gamma = true;
            refuse(
                &device,
                &self_chain(sample),
                &format!("self gamma mip {base:#x} guest={guest_chain}"),
            );
        }
    }

    // Where an earlier pass answers the descriptor,
    // its chain stands whole beside the writer, over
    // the written window and under the reader alike.
    let earlier = |sample: GxmDraw, writer: GxmDraw| {
        vec![
            at_addr(scene(vec![eligible(draw([1.0, 0.0, 0.0, 1.0]))]), 0x1000),
            at_addr(scene(vec![writer, sample]), 0x1000),
        ]
    };
    let mut sample = self_reader(0x0c);
    mip(tex_mut(&mut sample), true);
    let mut beside = eligible(draw([0.0, 0.0, 1.0, 1.0]));
    vp(&mut beside, 4.0, 0.0, 4.0, 4.0);
    compare(&device, &earlier(sample, beside), "self mip earlier beside");
    let mut sample = self_reader(0x0c);
    mip(tex_mut(&mut sample), true);
    compare(
        &device,
        &earlier(sample, self_writer()),
        "self mip earlier written",
    );
    let mut sample = self_reader(0x0c);
    mip(tex_mut(&mut sample), true);
    vp(&mut sample, 0.0, 0.0, 4.0, 4.0);
    compare(
        &device,
        &earlier(sample, self_writer()),
        "self mip earlier under",
    );
}

#[test]
fn gamma_and_mip_over_packed_conversion_paint_exact() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };

    // Every packed spelling over a retained window:
    // gamma through the sRGB spelling, the guest's own
    // levels below the decode pinned to the last, a
    // generated chain where nobody authored one, and
    // both asks together.
    for base in [0x00u32, 0x09, 0x0e, 0x0f, 0x15, 0x17] {
        let mut sample = retained_reader(base, 4);
        tex_mut(&mut sample).gamma = true;
        compare(
            &device,
            &retained_chain(sample),
            &format!("packed gamma window {base:#x}"),
        );
        for guest_chain in [true, false] {
            let mut sample = retained_reader(base, 4);
            mip(tex_mut(&mut sample), guest_chain);
            compare(
                &device,
                &retained_chain(sample),
                &format!("packed mip window {base:#x} guest={guest_chain}"),
            );
        }
        let mut sample = retained_reader(base, 4);
        let tex = tex_mut(&mut sample);
        mip(tex, true);
        tex.gamma = true;
        compare(
            &device,
            &retained_chain(sample),
            &format!("packed gamma mip guest {base:#x}"),
        );
        let mut sample = retained_reader(base, 4);
        let tex = tex_mut(&mut sample);
        mip(tex, false);
        tex.gamma = true;
        compare(
            &device,
            &retained_chain(sample),
            &format!("packed gamma mip generated {base:#x}"),
        );
    }

    // The exact surface under a packed spelling spells
    // the same: gamma, the guest's chain, and a
    // generated chain gamma or not.
    let mut sample = retained_reader(0x0f, 8);
    tex_mut(&mut sample).gamma = true;
    compare(&device, &retained_chain(sample), "packed gamma exact");
    for (gamma, guest_chain, what) in [
        (false, true, "packed mip exact guest"),
        (false, false, "packed mip exact generated"),
        (true, false, "packed gamma mip exact generated"),
        (true, true, "packed gamma mip exact guest"),
    ] {
        let mut sample = retained_reader(0x0f, 8);
        let tex = tex_mut(&mut sample);
        tex.levels = 3;
        tex.mip_filter = 1;
        tex.min_filter_linear = true;
        tex.mag_filter_linear = true;
        tex.lod_min = 2;
        tex.gamma = gamma;
        if guest_chain {
            let mips = [9, 99, 199, 255].repeat(10);
            tex.guest_mips = Some(GuestMips {
                levels: 3,
                bytes: mips.len(),
                texels: Texels::ready(mips),
            });
        }
        compare(&device, &retained_chain(sample), what);
    }

    // A generated gamma chain over a gradient: the
    // levels average in the spelling's own space,
    // pinned to the last level whole.
    let mut top = eligible(draw([0.0, 0.0, 0.0, 1.0]));
    vp(&mut top, 0.0, 0.0, 8.0, 2.0);
    let mut bottom = eligible(draw([1.0, 1.0, 1.0, 1.0]));
    vp(&mut bottom, 0.0, 2.0, 8.0, 2.0);
    let mut sample = retained_reader(0x0f, 4);
    let tex = tex_mut(&mut sample);
    mip(tex, false);
    tex.gamma = true;
    compare(
        &device,
        &[
            at_addr(scene(vec![top, bottom]), 0x1000),
            at_addr(scene(vec![sample]), 0x2000),
        ],
        "packed gamma mip generated gradient",
    );

    // The zero grace under a packed spelling: one row
    // past the surface stands zero bytes under the
    // covered rows, gamma and the chain spelling the
    // reconstruction whole.
    for (gamma, guest_chain, what) in [
        (true, false, "packed gamma grace"),
        (false, true, "packed mip grace guest"),
        (true, false, "packed gamma mip grace generated"),
    ] {
        let mut sample = retained_reader(0x0f, 4);
        let tex = tex_mut(&mut sample);
        tex.height = 5;
        tex.rgba = Texels::ready([255, 0, 255, 255].repeat(20));
        if what != "packed gamma grace" {
            tex.levels = 3;
            tex.mip_filter = 1;
            tex.min_filter_linear = true;
            tex.mag_filter_linear = true;
            tex.lod_min = 2;
            if guest_chain {
                let mips = [9, 99, 199, 255].repeat(5);
                tex.guest_mips = Some(GuestMips {
                    levels: 3,
                    bytes: mips.len(),
                    texels: Texels::ready(mips),
                });
            }
        }
        tex.gamma = gamma;
        compare(&device, &retained_chain(sample), what);
    }
}

#[test]
fn gamma_and_mip_over_wide_conversion_paint_exact() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };

    // Every wide spelling over a retained window
    // decodes whole into the float image, gamma naming
    // no spelling beside it, and a declared chain
    // generates from the decode whether the guest
    // authored levels below it or not, pinned to the
    // last level whole.
    for base in [0x0du32, 0x10, 0x11, 0x12, 0x13, 0x18, 0x19, 0x1a, 0x9a] {
        compare(
            &device,
            &retained_chain(retained_reader(base, 4)),
            &format!("wide window {base:#x}"),
        );
        let mut sample = retained_reader(base, 4);
        tex_mut(&mut sample).gamma = true;
        compare(
            &device,
            &retained_chain(sample),
            &format!("wide gamma window {base:#x}"),
        );
        for guest_chain in [true, false] {
            let mut sample = retained_reader(base, 4);
            mip(tex_mut(&mut sample), guest_chain);
            compare(
                &device,
                &retained_chain(sample),
                &format!("wide mip window {base:#x} guest={guest_chain}"),
            );
        }
        let mut sample = retained_reader(base, 4);
        let tex = tex_mut(&mut sample);
        tex.texel = TexelSeam::Rgba16Float;
        tex.rgba = Texels::ready(vec![0u8; 16 * 8]);
        compare(
            &device,
            &retained_chain(sample),
            &format!("wide half window {base:#x}"),
        );
    }
    // The exact surface under a wide spelling, and a
    // wide chain over it.
    compare(
        &device,
        &retained_chain(retained_reader(0x1a, 8)),
        "wide exact",
    );
    let mut sample = retained_reader(0x1a, 8);
    let tex = tex_mut(&mut sample);
    tex.levels = 3;
    tex.mip_filter = 1;
    tex.min_filter_linear = true;
    tex.mag_filter_linear = true;
    tex.lod_min = 2;
    compare(&device, &retained_chain(sample), "wide mip exact generated");
}

/// A conversion whose source rewrites every chain
/// rebuilds its decode every chain - the pixels are
/// new - but its destination image and framebuffer
/// stand pooled by exact shape past the finish
/// fence, so steady chains create neither again.
/// The writer's colour changes each chain and the
/// one-lane reader's first row spells its bytes
/// whole, so a stale pooled picture paints wrong.
#[test]
fn a_rewritten_conversion_reuses_its_pooled_destination() {
    let _knob = knob_read_lock();
    let Some(_device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let count = |summary: &str, name: &str| -> u64 {
        summary
            .split_whitespace()
            .find_map(|word| word.strip_prefix(name))
            .unwrap_or_else(|| panic!("summary count {name} in {summary}"))
            .parse()
            .expect("summary count number")
    };
    let mut created = Vec::new();
    let mut reused = Vec::new();
    let mut fb_reused = Vec::new();
    let mut converts = Vec::new();
    for (colour, reds) in [
        ([1.0, 0.0, 0.0, 1.0], [255, 255, 0, 0, 0, 0, 255, 255]),
        ([0.0, 1.0, 0.0, 1.0], [0, 0, 255, 255, 0, 0, 255, 255]),
        ([0.0, 0.0, 1.0, 1.0], [0, 0, 0, 0, 255, 255, 255, 255]),
        ([1.0, 1.0, 1.0, 1.0], [255; 8]),
    ] {
        let chain = vec![
            at_addr(scene(vec![eligible(draw(colour))]), 0x1000),
            at_addr(scene(vec![retained_reader(0x00, 4)]), 0x2000),
        ];
        let ours = guest
            .execute_chain(&chain, CLEAR, 64)
            .expect("conversion chain");
        let row = &ours[1].rgba[..32];
        let got: Vec<u8> = row.chunks_exact(4).map(|texel| texel[0]).collect();
        assert_eq!(got, reds, "pooled destination pixels {colour:?}");
        assert!(
            row.chunks_exact(4)
                .all(|texel| texel[1] == 0 && texel[2] == 0 && texel[3] == 255),
            "one-lane routing {colour:?}: {row:?}"
        );
        let summary = guest.summary();
        created.push(count(&summary, "tex_img_created="));
        reused.push(count(&summary, "tex_img_reused="));
        fb_reused.push(count(&summary, "aux_fb_reused="));
        converts.push(count(&summary, "aux_convert="));
    }
    // The decode itself stands every chain; only the
    // allocation work drops out once the pool holds
    // the destination shape.
    assert!(
        converts.windows(2).all(|pair| pair[1] > pair[0]),
        "convert every chain {converts:?}"
    );
    assert_eq!(created[3], created[2], "no image created steady {created:?}");
    assert_eq!(created[2], created[1], "no image created steady {created:?}");
    assert!(reused[3] > reused[2], "image reused steady {reused:?}");
    assert!(reused[2] > reused[1], "image reused steady {reused:?}");
    assert!(fb_reused[3] > fb_reused[2], "framebuffer reused {fb_reused:?}");
}
