//! Attribute formats on a real device, written from
//! zero for the refounded renderer: a guest draw whose
//! attributes fetch in their own formats and component
//! counts, surplus lanes fed the linker's fill, beside
//! a third attribute and an unbound one. Compared byte
//! for byte against the proven renderer's picture of
//! the same scene on lavapipe. Skips where no Vulkan
//! device opens, unless `VITARS_REQUIRE_VULKAN`
//! requires one.

use super::*;
use crate::vulkan::oracle_fixtures::{draw, knob_read_lock, open_device, scene};
use crate::vulkan::{Device, GxmSceneOutcome, GxmSceneRenderer};
use vitars_platform::gpu::{GxmDraw, GxpAttr};

fn proven_pixels(device: &Device, shape: &RenderScene, clear: [f32; 4]) -> Vec<u8> {
    let mut renderer = GxmSceneRenderer::new(device);
    match renderer
        .draw_scene(device, shape, clear)
        .expect("attribute proven pixels")
    {
        GxmSceneOutcome::Drawn(pixels) => pixels,
        GxmSceneOutcome::Ineligible(reason) => {
            panic!("attribute pixel shape refused: {}", reason.as_str())
        }
    }
}

fn eligible(mut draw: GxmDraw) -> GxmDraw {
    let gxp = draw.gxp.as_mut().expect("gxp");
    gxp.depth_write = false;
    gxp.depth_func = 7 << 22;
    draw
}

/// The oracle triangle with its vertex stream and
/// attribute bindings respelled whole: positions are
/// the fullscreen triangle's, each row the caller's
/// bytes beside them.
fn respelled(
    stride: u32,
    attributes: Vec<GxpAttr>,
    rows: [Vec<u8>; 3],
) -> GxmDraw {
    let mut shape = eligible(draw([0.0; 4]));
    let gxp = shape.gxp.as_mut().expect("gxp");
    gxp.vertex_stride = stride;
    gxp.attributes = attributes.into();
    gxp.vertices = rows.concat().into();
    shape
}

fn position() -> Vec<u8> {
    [[-1.0f32, -1.0, 0.0, 1.0], [3.0, -1.0, 0.0, 1.0], [-1.0, 3.0, 0.0, 1.0]]
        .into_iter()
        .flatten()
        .flat_map(f32::to_le_bytes)
        .collect()
}

/// One row a vertex: the position whole, then the same
/// colour bytes at every vertex.
fn colour_rows(colour: &[u8]) -> [Vec<u8>; 3] {
    let positions = position();
    std::array::from_fn(|at| {
        let mut row = positions[at * 16..at * 16 + 16].to_vec();
        row.extend_from_slice(colour);
        row
    })
}

fn attr(reg_index: u16, offset: u16, gxm_format: u8, components: u8) -> GxpAttr {
    GxpAttr {
        reg_index,
        offset,
        gxm_format,
        components,
    }
}

/// A vertex program reading three attributes: position,
/// and a colour summed from the two beside it, so the
/// third attribute's fetch decides the picture.
fn three_attribute_vertex() -> Vec<u8> {
    use vitars_shader::gxpwrite::{
        self, ContainerSpec, ParamSpec, ProgramSpec, VertexOutputs,
    };
    use vitars_shader::ir::{Bank, Op};
    use vitars_shader::usse::asm::{self, Dest, Src};
    let (pa, o) = (Bank::PrimaryAttr, Bank::Output);
    gxpwrite::write(
        &ProgramSpec::vertex(vec![
            asm::mov(false, Dest::new(o, 0), [true; 4], Src::reg(pa, 0)).expect("mov"),
            asm::alu(
                Op::Add,
                false,
                Dest::new(o, 4),
                [true; 4],
                Src::reg(pa, 4),
                Src::reg(pa, 8),
            )
            .expect("add"),
        ])
        .with_parameters(vec![
            ParamSpec::attribute("IN.position", 0, 4),
            ParamSpec::attribute("IN.color", 4, 4),
            ParamSpec::attribute("IN.extra", 8, 4),
        ])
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
        .with_registers(12, 20, 8)
        .with_outputs(VertexOutputs {
            color0: false,
            texcoords: vec![(0, 4)],
        }),
    )
}

#[test]
fn attribute_format_scenes_record_pixel_exact_against_the_proven() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");

    let half = |values: [u16; 4]| -> Vec<u8> {
        values.into_iter().flat_map(u16::to_le_bytes).collect()
    };
    let floats = |values: &[f32]| -> Vec<u8> {
        values.iter().flat_map(|value| value.to_le_bytes()).collect()
    };
    let mut shapes: Vec<(&str, RenderScene)> = vec![
        // Colour as unorm bytes: the division fetch.
        (
            "unorm8 colour",
            scene(vec![respelled(
                20,
                vec![attr(0, 0, 9, 4), attr(4, 16, 4, 4)],
                colour_rows(&[255, 128, 0, 255]),
            )]),
        ),
        // Colour as halves: the half fetch.
        (
            "f16 colour",
            scene(vec![respelled(
                24,
                vec![attr(0, 0, 9, 4), attr(4, 16, 8, 4)],
                colour_rows(&half([0x3c00, 0x3800, 0x0000, 0x3c00])),
            )]),
        ),
        // Colour bound at two components: the surplus
        // lanes take the linker's fill, not the fetch's
        // whole where the two differ.
        (
            "two-component colour",
            scene(vec![respelled(
                24,
                vec![attr(0, 0, 9, 4), attr(4, 16, 9, 2)],
                colour_rows(&floats(&[1.0, 0.5])),
            )]),
        ),
        // Colour as plain bytes at three components: the
        // widening fetch, integer-typed where the link
        // declares it so.
        (
            "scaled u8x3 colour",
            scene(vec![respelled(
                20,
                vec![attr(0, 0, 9, 4), attr(4, 16, 0, 3)],
                colour_rows(&[1, 0, 0, 0]),
            )]),
        ),
        // Colour as signed normalised bytes, the -128
        // lane clamping at -1.
        (
            "snorm8 colour",
            scene(vec![respelled(
                20,
                vec![attr(0, 0, 9, 4), attr(4, 16, 5, 4)],
                colour_rows(&[127, 128, 0, 127]),
            )]),
        ),
        // Colour as unorm shorts at two components.
        (
            "unorm16x2 colour",
            scene(vec![respelled(
                20,
                vec![attr(0, 0, 9, 4), attr(4, 16, 6, 2)],
                colour_rows(&[255, 255, 0, 128]),
            )]),
        ),
        // Position bound at two components beside a
        // whole colour: the surplus z and w are the
        // linker's fill.
        (
            "two-component position",
            scene(vec![respelled(
                24,
                vec![attr(0, 0, 9, 2), attr(4, 8, 9, 4)],
                std::array::from_fn(|at| {
                    let positions = [[-1.0f32, -1.0], [3.0, -1.0], [-1.0, 3.0]];
                    let mut row = floats(&positions[at]);
                    row.extend_from_slice(&floats(&[0.25, 0.5, 0.75, 1.0]));
                    row
                }),
            )]),
        ),
        // The colour attribute declared and nothing
        // bound at its lane: its fill stands whole.
        (
            "unbound colour",
            scene(vec![respelled(
                16,
                vec![attr(0, 0, 9, 4)],
                std::array::from_fn(|at| position()[at * 16..at * 16 + 16].to_vec()),
            )]),
        ),
    ];
    // Three attributes in two formats, the colour summed
    // from the unorm bytes and the float extra.
    let mut three = respelled(
        36,
        vec![attr(0, 0, 9, 4), attr(4, 16, 4, 4), attr(8, 20, 9, 4)],
        colour_rows(&[128, 0, 0, 255])
            .map(|mut row| {
                row.extend_from_slice(&floats(&[0.5, 0.25, 0.0, 0.0]));
                row
            }),
    );
    three.gxp.as_mut().expect("gxp").vprog = three_attribute_vertex().into();
    shapes.push(("three attributes", scene(vec![three])));

    let shapes: Vec<(&str, RenderScene)> = shapes
        .into_iter()
        .enumerate()
        .map(|(at, (name, mut shape))| {
            shape.target.as_mut().expect("target").data_addr = 0x20000 + at as u32 * 0x1000;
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
fn attributes_outside_the_shape_refuse_whole() {
    let _knob = knob_read_lock();
    let Some(_device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");

    // A guest format outside the eleven established
    // ones refuses under the attribute family, as on
    // the proven path, rather than guessing its width.
    let unknown = respelled(
        20,
        vec![attr(0, 0, 9, 4), attr(4, 16, 11, 4)],
        colour_rows(&[255, 0, 0, 255]),
    );
    assert!(matches!(
        guest.execute_scene(&scene(vec![unknown]), [0.0; 4]),
        Err(GuestError::Refused {
            reason: IneligibleReason::Attribute,
            ..
        })
    ));
    assert_eq!(guest.scenes_recorded(), 0);
    assert_eq!(guest.scenes_refused(), 1);
    assert_eq!(guest.frames_held(), 0);
}

/// Speed shape, run explicitly: an attribute-format
/// scene through the refounded guest path and the
/// proven renderer on this host, reused instances.
/// Prices this slice on lavapipe only; the guest speed
/// gate stays blocked until guest submission wires
/// whole and the phone measures it.
#[test]
#[ignore = "bench: run with --ignored"]
fn bench_guest_attribute_format_scene_against_proven() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let shape = scene(vec![
        respelled(
            20,
            vec![attr(0, 0, 9, 4), attr(4, 16, 4, 4)],
            colour_rows(&[255, 128, 0, 255]),
        ),
        respelled(
            24,
            vec![attr(0, 0, 9, 4), attr(4, 16, 8, 4)],
            colour_rows(&[0x00, 0x3c, 0x00, 0x38, 0x00, 0x00, 0x00, 0x3c]),
        ),
    ]);
    guest.execute_scene(&shape, [0.0; 4]).expect("warmup");
    let rounds = 100;
    let start = std::time::Instant::now();
    for _ in 0..rounds {
        guest
            .execute_scene(&shape, [0.0; 4])
            .expect("bench guest attributes");
    }
    let guest_elapsed = start.elapsed();
    let mut renderer = GxmSceneRenderer::new(&device);
    let start = std::time::Instant::now();
    for _ in 0..rounds {
        renderer
            .draw_scene(&device, &shape, [0.0; 4])
            .expect("bench proven attributes");
    }
    let proven_elapsed = start.elapsed();
    eprintln!(
        "guest attribute format scene x{rounds} (lavapipe only): refounded {:?} \
         ({:?}/scene), proven {:?} ({:?}/scene); {}",
        guest_elapsed,
        guest_elapsed / rounds,
        proven_elapsed,
        proven_elapsed / rounds,
        guest.summary()
    );
}
