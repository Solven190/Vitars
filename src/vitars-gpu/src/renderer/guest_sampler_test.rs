//! Sampler units on a real device, written from zero
//! for the refounded renderer: a vertex program fetching
//! its colour from a bound texture, alone and beside a
//! fragment sampler, and either stage sampling more
//! than one unit, the pairs standing fragment first in
//! ascending unit order and vertex after them whole.
//! Compared byte for
//! byte against the proven renderer's picture of the
//! same scene on lavapipe. Skips where no Vulkan device
//! opens, unless `VITARS_REQUIRE_VULKAN` requires one.

use super::*;
use super::tests::eligible;
use crate::vulkan::oracle_fixtures::{
    colour_fragment, knob_read_lock, open_device, sampler_fragment, sampler_vertex_program, scene,
    textured_draw,
};
use crate::vulkan::{Device, GxmSceneOutcome, GxmSceneRenderer};
use vitars_platform::gpu::{GxmDraw, Texels};

fn proven_pixels(device: &Device, shape: &RenderScene, clear: [f32; 4]) -> Vec<u8> {
    let mut renderer = GxmSceneRenderer::new(device);
    match renderer
        .draw_scene(device, shape, clear)
        .expect("sampler proven pixels")
    {
        GxmSceneOutcome::Drawn(pixels) => pixels,
        GxmSceneOutcome::Ineligible(reason) => {
            panic!("sampler pixel shape refused: {}", reason.as_str())
        }
    }
}

/// The textured quad with its texture moved to the
/// vertex stage: the vertex program fetches at the
/// colour attribute's xy and forwards the texel, the
/// fragment paints the varying whole.
fn vertex_sampled(addr_mode: u32, uv_left: f32, uv_right: f32) -> GxmDraw {
    let mut shape = eligible(textured_draw(addr_mode, uv_left, uv_right));
    let gxp = shape.gxp.as_mut().expect("gxp");
    gxp.vprog = sampler_vertex_program().into();
    gxp.fprog = colour_fragment().into();
    gxp.vertex_textures = gxp.textures.clone();
    gxp.textures = std::sync::Arc::from([]);
    shape
}

/// A fragment program sampling unit 0, then unit 2 at
/// the first texel's coordinate: the second fetch
/// depends on the first, so a swapped pair order or a
/// binding by bound-list order paints differently.
fn two_unit_fragment() -> Vec<u8> {
    use vitars_shader::gxpwrite::{
        self, ContainerSpec, InterpolantSpec, ParamSpec, ProgramSpec,
    };
    use vitars_shader::ir::Bank;
    use vitars_shader::usse::asm::{self, Dest};
    let first = asm::tex(Dest::new(Bank::Temp, 0), 12, Bank::PrimaryAttr, 0, 2).expect("tex");
    let second = asm::tex(Dest::new(Bank::Temp, 4), 14, Bank::Temp, 0, 2).expect("tex");
    let pack = asm::pack(
        Dest::new(Bank::Output, 0),
        asm::PackFmt::U8,
        Bank::Temp,
        4,
        asm::PackFmt::F32,
        [0, 1, 2, 3],
        [true; 4],
        true,
    )
    .expect("pack");
    gxpwrite::write(
        &ProgramSpec::fragment(vec![first, second, pack])
            .with_parameters(vec![
                ParamSpec::sampler("tex0", 0),
                ParamSpec::sampler("tex2", 2),
            ])
            .with_interpolants(vec![InterpolantSpec::texcoord(0, 4)])
            .with_texture_control(vec![(4, 0), (8, 2)])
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
                ContainerSpec {
                    index: 19,
                    base_sa: 20,
                    size_regs: 12,
                },
            ])
            .with_registers(4, 32, 8),
    )
}

/// A vertex program sampling unit 1 at the colour
/// attribute, then unit 3 at the first texel's
/// coordinate, forwarding the second texel as the
/// varying the fragment samples at.
fn two_unit_vertex() -> Vec<u8> {
    use vitars_shader::gxpwrite::{
        self, ContainerSpec, ParamSpec, ProgramSpec, VertexOutputs,
    };
    use vitars_shader::ir::Bank;
    use vitars_shader::usse::asm::{self, Dest, Src};
    let (pa, o, t) = (Bank::PrimaryAttr, Bank::Output, Bank::Temp);
    gxpwrite::write(
        &ProgramSpec::vertex(vec![
            asm::tex(Dest::new(t, 0), 12, pa, 4, 2).expect("tex"),
            asm::tex(Dest::new(t, 4), 14, t, 0, 2).expect("tex"),
            asm::mov(false, Dest::new(o, 0), [true; 4], Src::reg(pa, 0)).expect("mov"),
            asm::mov(false, Dest::new(o, 4), [true; 4], Src::reg(t, 4)).expect("mov"),
        ])
        .with_parameters(vec![
            ParamSpec::attribute("IN.position", 0, 4),
            ParamSpec::attribute("IN.color", 4, 4),
            ParamSpec::sampler("tex1", 1),
            ParamSpec::sampler("tex3", 3),
        ])
        .with_texture_control(vec![(4, 1), (8, 3)])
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
            ContainerSpec {
                index: 19,
                base_sa: 20,
                size_regs: 12,
            },
        ])
        .with_registers(8, 32, 8)
        .with_outputs(VertexOutputs {
            color0: false,
            texcoords: vec![(0, 4)],
        }),
    )
}

#[test]
fn sampler_unit_scenes_record_pixel_exact_against_the_proven() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");

    // The fetch decides per vertex: the left vertices
    // read the red texel, the right the green, and the
    // varying carries the gradient between them.
    let mut shapes: Vec<(&str, RenderScene)> = vec![(
        "vertex sampler",
        scene(vec![vertex_sampled(2, 0.25, 0.75)]),
    )];
    // Linear filtering with repeat addressing past the
    // edge, judged on the vertex texture as on the
    // fragment one.
    let mut linear = vertex_sampled(0, -0.5, 1.5);
    {
        let tex = &mut std::sync::Arc::make_mut(
            &mut linear.gxp.as_mut().expect("gxp").vertex_textures,
        )[0]
        .tex;
        tex.min_filter_linear = true;
        tex.mag_filter_linear = true;
        tex.addr_mode_v = 0;
    }
    shapes.push(("vertex linear repeat", scene(vec![linear])));
    // Both stages sampling: the vertex texel encodes the
    // coordinate the fragment then samples at, crossed
    // (the left vertex texel names the green fragment
    // texel, the right names the red), so a swapped
    // pair order paints a different picture.
    let mut both = eligible(textured_draw(2, 0.25, 0.75));
    {
        let gxp = both.gxp.as_mut().expect("gxp");
        gxp.vprog = sampler_vertex_program().into();
        let mut vertex = gxp.textures.clone();
        std::sync::Arc::make_mut(&mut vertex)[0].tex.rgba =
            Texels::ready(vec![191, 128, 0, 255, 64, 128, 0, 255]);
        gxp.vertex_textures = vertex;
    }
    shapes.push(("both stages sample", scene(vec![both])));
    // A vertex-sampled draw beside a plain textured
    // draw: the second draw's fragment pair stands at
    // pair 0 again, its own layout whole.
    shapes.push((
        "vertex then fragment",
        scene(vec![
            vertex_sampled(2, 0.75, 0.75),
            eligible(textured_draw(2, 0.0, 1.0)),
        ]),
    ));

    // Two fragment units, bound in reverse unit order:
    // unit 0's texel encodes the coordinate unit 2 then
    // samples at, crossed, so the pairs must stand by
    // unit and not by the bound list.
    let mut two_fragment = eligible(textured_draw(2, 0.25, 0.75));
    {
        let gxp = two_fragment.gxp.as_mut().expect("gxp");
        gxp.fprog = two_unit_fragment().into();
        let gradient = gxp.textures[0].clone();
        let mut encoder = gradient.clone();
        encoder.unit = 0;
        encoder.tex.rgba = Texels::ready(vec![191, 128, 0, 255, 64, 128, 0, 255]);
        let mut second = gradient;
        second.unit = 2;
        gxp.textures = std::sync::Arc::from([second, encoder]);
    }
    shapes.push(("two fragment units", scene(vec![two_fragment])));
    // Two vertex units beside a fragment sampler: three
    // pairs, fragment first, each vertex fetch depending
    // on the one before it and the fragment fetch on
    // the varying they leave, crossed at every step.
    let mut three_pairs = eligible(textured_draw(2, 0.25, 0.75));
    {
        let gxp = three_pairs.gxp.as_mut().expect("gxp");
        gxp.vprog = two_unit_vertex().into();
        let gradient = gxp.textures[0].clone();
        let mut encoder = gradient.clone();
        encoder.unit = 1;
        encoder.tex.rgba = Texels::ready(vec![191, 128, 0, 255, 64, 128, 0, 255]);
        let mut second = gradient.clone();
        second.unit = 3;
        second.tex.rgba = Texels::ready(vec![191, 128, 0, 255, 64, 128, 0, 255]);
        gxp.vertex_textures = std::sync::Arc::from([second, encoder]);
    }
    shapes.push(("two vertex units and fragment", scene(vec![three_pairs])));
    // A one-coordinate fragment sampler over the same
    // texture, and a bound texture no sampler declares
    // beside the declared one: the extra binding is not
    // fetched, as on the proven path.
    let mut one_coord = eligible(textured_draw(2, 0.25, 0.75));
    one_coord.gxp.as_mut().expect("gxp").fprog = sampler_fragment(1, false).into();
    shapes.push(("one-coordinate sampler", scene(vec![one_coord])));
    let mut extra = eligible(textured_draw(2, 0.25, 0.75));
    {
        let gxp = extra.gxp.as_mut().expect("gxp");
        let declared = gxp.textures[0].clone();
        let mut undeclared = declared.clone();
        undeclared.unit = 5;
        undeclared.tex.rgba = Texels::ready(vec![0, 0, 255, 255, 0, 0, 255, 255]);
        let mut duplicate = declared.clone();
        duplicate.tex.rgba = Texels::ready(vec![0, 0, 255, 255, 0, 0, 255, 255]);
        gxp.textures = std::sync::Arc::from([declared, duplicate, undeclared]);
    }
    shapes.push(("extra bound textures", scene(vec![extra])));
    // A declared unit nothing binds fetches the 1x1
    // zero texel, either stage, a cube unit over its
    // six zero faces: the proven dummy bind whole.
    let mut unbound_fragment = eligible(textured_draw(2, 0.25, 0.75));
    unbound_fragment.gxp.as_mut().expect("gxp").textures = std::sync::Arc::from([]);
    shapes.push(("unbound fragment unit", scene(vec![unbound_fragment])));
    let mut unbound_vertex = vertex_sampled(2, 0.25, 0.75);
    unbound_vertex.gxp.as_mut().expect("gxp").vertex_textures = std::sync::Arc::from([]);
    shapes.push(("unbound vertex unit", scene(vec![unbound_vertex])));
    let mut unbound_cube = eligible(textured_draw(2, 0.25, 0.75));
    {
        let gxp = unbound_cube.gxp.as_mut().expect("gxp");
        gxp.fprog = sampler_fragment(3, true).into();
        gxp.textures = std::sync::Arc::from([]);
    }
    shapes.push(("unbound cube unit", scene(vec![unbound_cube])));
    let mut missing_second = eligible(textured_draw(2, 0.25, 0.75));
    missing_second.gxp.as_mut().expect("gxp").fprog = two_unit_fragment().into();
    shapes.push(("second unit unbound", scene(vec![missing_second])));
    // A declared unit past the clip block's bias lanes
    // samples at no bias, as the proven block spells it.
    let mut unit16 = eligible(textured_draw(2, 0.25, 0.75));
    {
        let gxp = unit16.gxp.as_mut().expect("gxp");
        gxp.fprog = two_unit_fragment().into();
        let first = gxp.textures[0].clone();
        let mut second = first.clone();
        second.unit = 16;
        second.lod_bias = 2.0;
        gxp.textures = std::sync::Arc::from([first, second]);
    }
    shapes.push(("unit past the bias lanes", scene(vec![unit16])));

    let shapes: Vec<(&str, RenderScene)> = shapes
        .into_iter()
        .enumerate()
        .map(|(at, (name, mut shape))| {
            shape.target.as_mut().expect("target").data_addr = 0x10000 + at as u32 * 0x1000;
            (name, shape)
        })
        .collect();
    for (name, shape) in &shapes {
        let recorded = guest
            .execute_scene(shape, [0.0, 0.0, 1.0, 1.0])
            .unwrap_or_else(|why| panic!("{name} records: {why:?}"));
        let proven = proven_pixels(&device, shape, [0.0, 0.0, 1.0, 1.0]);
        assert_eq!(recorded, proven, "{name} pixels");
        assert_eq!(guest.frames_held(), 0, "{name} slot released");
    }
    assert_eq!(guest.scenes_recorded(), shapes.len() as u64);
    assert_eq!(guest.scenes_refused(), 0);
    eprintln!("{}", guest.summary());
}

#[test]
fn mirror_clamp_spells_exactly_where_the_device_enabled_it() {
    let _knob = knob_read_lock();
    let Some(_device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    // The exact mode mirrors once in the negative
    // direction and clamps the absolute coordinate, so
    // far past either edge it saturates at the far
    // texel, where the mirrored-repeat fallback wraps
    // back to the near one: at u=-1.75 and u=1.75 exact
    // reads green and the fallback red. Either way the
    // sampler creation is valid whole.
    let exact = guest.sampler_mirror_clamp_to_edge();
    for (uv, exact_texel, fallback_texel) in [
        (-1.75, [0, 255, 0, 255], [255, 0, 0, 255]),
        (1.75, [0, 255, 0, 255], [255, 0, 0, 255]),
    ] {
        let shape = scene(vec![eligible(textured_draw(3, uv, uv))]);
        let pixels = guest
            .execute_scene(&shape, [0.0, 0.0, 1.0, 1.0])
            .expect("mirror clamp scene records");
        let want = if exact { exact_texel } else { fallback_texel };
        assert!(
            pixels.chunks_exact(4).all(|pixel| pixel == want),
            "u={uv} exact={exact} pixels {pixels:?}"
        );
        assert_eq!(guest.frames_held(), 0, "slot released");
    }
    assert_eq!(guest.scenes_recorded(), 2);
    assert_eq!(guest.scenes_refused(), 0);
}

#[test]
fn samplers_outside_the_shape_refuse_whole() {
    let _knob = knob_read_lock();
    let Some(_device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");

    // A face count no sampler names refuses whole
    // under Texture on the vertex stage, as on the
    // fragment stage; cube samplers themselves stand
    // in the cube tests whole.
    let mut faced = vertex_sampled(2, 0.25, 0.75);
    std::sync::Arc::make_mut(&mut faced.gxp.as_mut().expect("gxp").vertex_textures)[0]
        .tex
        .faces = 3;
    assert!(matches!(
        guest.execute_scene(&scene(vec![faced]), [0.0; 4]),
        Err(GuestError::Refused {
            reason: IneligibleReason::Texture,
            ..
        })
    ));
    assert_eq!(guest.scenes_recorded(), 0);
    assert_eq!(guest.scenes_refused(), 1);
    assert_eq!(guest.frames_held(), 0);
}

/// Speed shape, run explicitly: a vertex-sampled scene
/// and a both-stages scene through the refounded guest
/// path and the proven renderer on this host, reused
/// instances. Prices this slice on lavapipe only; the
/// guest speed gate stays blocked until guest
/// submission wires whole and the phone measures it.
#[test]
#[ignore = "bench: run with --ignored"]
fn bench_guest_vertex_sampler_scene_against_proven() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let mut both = eligible(textured_draw(2, 0.25, 0.75));
    {
        let gxp = both.gxp.as_mut().expect("gxp");
        gxp.vprog = sampler_vertex_program().into();
        gxp.vertex_textures = gxp.textures.clone();
    }
    let shape = scene(vec![vertex_sampled(2, 0.25, 0.75), both]);
    guest.execute_scene(&shape, [0.0; 4]).expect("warmup");
    let rounds = 100;
    let start = std::time::Instant::now();
    for _ in 0..rounds {
        guest
            .execute_scene(&shape, [0.0; 4])
            .expect("bench guest sampler");
    }
    let guest_elapsed = start.elapsed();
    let mut renderer = GxmSceneRenderer::new(&device);
    let start = std::time::Instant::now();
    for _ in 0..rounds {
        renderer
            .draw_scene(&device, &shape, [0.0; 4])
            .expect("bench proven sampler");
    }
    let proven_elapsed = start.elapsed();
    eprintln!(
        "guest vertex sampler scene x{rounds} (lavapipe only): refounded {:?} \
         ({:?}/scene), proven {:?} ({:?}/scene); {}",
        guest_elapsed,
        guest_elapsed / rounds,
        proven_elapsed,
        proven_elapsed / rounds,
        guest.summary()
    );
}
