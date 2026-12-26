//! Portable oracle fixtures: scene, draw and GXP program
//! builders plus the device and knob helpers the oracle
//! tests spell scenes with, over public types only, so
//! the same fixtures run against either renderer. The
//! old renderer's internal helpers (chain verdicts, CPU
//! substitution, retained bookkeeping) stay with its own
//! tests.

use std::sync::Arc;

use vitars_platform::gpu::{
    DrawSpace, GxmDraw, GxmMaterial, GxmTexture, GxpAttr, GxpRecompile, GxpTex, RegionClip,
    RenderScene, RttTarget, TexelSeam, Texels,
};
use vitars_shader::gxpwrite::{
    self, ContainerSpec, InterpolantSpec, ParamSpec, ProgramSpec, VertexOutputs,
};
use vitars_shader::ir::Bank;
use vitars_shader::usse::asm::{self, Dest, Src};

use super::{Device, GxmChainOutcome, GxmChainTarget, GxmSceneOutcome};

/// The graphics knobs a test can flip - MSAA, internal
/// resolution, texture anisotropy - are process-global
/// overrides, read per pass. A test that flips one holds
/// the write lock whole; every test that draws or plans
/// on a device holds the read lock whole, so no flip can
/// rasterise its scenes at a forced count, a scaled
/// extent or a raised anisotropy cap mid-verdict, while
/// read holders still run beside each other. The rule is
/// greppable: a device test with neither lock is a bug,
/// and a `set_override` outside [`flip_knob`] is a bug.
pub(crate) fn knob_lock() -> &'static std::sync::RwLock<()> {
    static LOCK: std::sync::RwLock<()> = std::sync::RwLock::new(());
    &LOCK
}

pub(crate) fn knob_read_lock() -> std::sync::RwLockReadGuard<'static, ()> {
    knob_lock()
        .read()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

pub(crate) fn knob_write_lock() -> std::sync::RwLockWriteGuard<'static, ()> {
    knob_lock()
        .write()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// One flipped knob, restored on drop - panic included,
/// where the manual restore it replaces left the forced
/// value standing for every later test in the process.
/// The caller holds the write lock whole; the guard
/// restores the value effective before the flip, or
/// `default` where none was set.
pub(crate) struct KnobFlip {
    name: &'static str,
    restore: String,
}

pub(crate) fn flip_knob(name: &'static str, value: &str, default: &str) -> KnobFlip {
    let restore = vitars_platform::knobs::var(name).unwrap_or_else(|_| default.to_string());
    vitars_platform::knobs::set_override(name, value);
    KnobFlip { name, restore }
}

impl Drop for KnobFlip {
    fn drop(&mut self) {
        vitars_platform::knobs::set_override(self.name, &self.restore);
    }
}

/// The shared device open: skips without Vulkan,
/// panics where `VITARS_REQUIRE_VULKAN` is set.
pub(crate) fn open_device() -> Option<Device> {
    super::open_device_or_skip()
}

pub(crate) fn vertex_program() -> Vec<u8> {
    let (pa, o) = (Bank::PrimaryAttr, Bank::Output);
    let mv = |dest: u8, src: u8| {
        asm::mov(false, Dest::new(o, dest), [true; 4], Src::reg(pa, src)).expect("mov")
    };
    gxpwrite::write(
        &ProgramSpec::vertex(vec![mv(0, 0), mv(4, 4)])
            .with_parameters(vec![
                ParamSpec::attribute("IN.position", 0, 4),
                ParamSpec::attribute("IN.color", 4, 4),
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
            .with_registers(8, 20, 8)
            .with_outputs(VertexOutputs {
                color0: false,
                texcoords: vec![(0, 4)],
            }),
    )
}

/// Destination plus the interpolated colour, written back
/// with no saturating pack: linear in the destination, so
/// dual-source eligible.
pub(crate) fn dual_dest_fragment() -> Vec<u8> {
    let add = asm::alu(
        vitars_shader::ir::Op::Add,
        false,
        Dest::new(Bank::Output, 0),
        [true; 4],
        Src::reg(Bank::Output, 0),
        Src::reg(Bank::PrimaryAttr, 0),
    )
    .expect("add");
    gxpwrite::write(
        &ProgramSpec::fragment(vec![add])
            .with_interpolants(vec![InterpolantSpec::texcoord(0, 4)])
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
    )
}

/// Destination times the interpolated colour, moved to the
/// output whole: the modulate shape `lower_dest_blend`
/// recovers as pipeline state, so the linked module carries
/// a dest blend and reads no destination.
pub(crate) fn modulate_dest_fragment() -> Vec<u8> {
    let mul = asm::alu(
        vitars_shader::ir::Op::Mul,
        false,
        Dest::new(Bank::Temp, 0),
        [true; 4],
        Src::reg(Bank::Output, 0),
        Src::reg(Bank::PrimaryAttr, 0),
    )
    .expect("mul");
    // A real VMOV epilogue: the tail match keys on it, where
    // `asm::mov` assembles an add of zero.
    let mov = asm::vmov(
        asm::MoveKind::Mov,
        false,
        Dest::new(Bank::Output, 0),
        [true; 4],
        (Bank::Temp, 0),
        [0, 1, 2, 3],
        None,
        None,
    )
    .expect("vmov");
    gxpwrite::write(
        &ProgramSpec::fragment(vec![mul, mov])
            .with_interpolants(vec![InterpolantSpec::texcoord(0, 4)])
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
    )
}

/// Colour is the destination plus the interpolated colour:
/// the output bank is read before it is written, so the
/// program declares the destination texture.
pub(crate) fn dest_fragment() -> Vec<u8> {
    let mul = asm::alu(
        vitars_shader::ir::Op::Mul,
        false,
        Dest::new(Bank::Temp, 0),
        [true; 4],
        Src::reg(Bank::Output, 0),
        Src::reg(Bank::Output, 0),
    )
    .expect("mul");
    let add = asm::alu(
        vitars_shader::ir::Op::Add,
        false,
        Dest::new(Bank::Temp, 0),
        [true; 4],
        Src::reg(Bank::Temp, 0),
        Src::reg(Bank::PrimaryAttr, 0),
    )
    .expect("add");
    let mov = asm::mov(false, Dest::new(Bank::Output, 0), [true; 4], Src::reg(Bank::Temp, 0)).expect("mov");
    gxpwrite::write(
        &ProgramSpec::fragment(vec![mul, add, mov])
            .with_interpolants(vec![InterpolantSpec::texcoord(0, 4)])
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
    )
}

/// The destination reader with a kill: its body has an
/// effect beyond the colour it computes, so a depth-only
/// pass cannot elide it whole.
pub(crate) fn dest_kill_fragment() -> Vec<u8> {
    let mul = asm::alu(
        vitars_shader::ir::Op::Mul,
        false,
        Dest::new(Bank::Temp, 0),
        [true; 4],
        Src::reg(Bank::Output, 0),
        Src::reg(Bank::Output, 0),
    )
    .expect("mul");
    let add = asm::alu(
        vitars_shader::ir::Op::Add,
        false,
        Dest::new(Bank::Temp, 0),
        [true; 4],
        Src::reg(Bank::Temp, 0),
        Src::reg(Bank::PrimaryAttr, 0),
    )
    .expect("add");
    let kill = asm::kill(vitars_shader::ir::Predicate::Always).expect("kill");
    let mov = asm::mov(
        false,
        Dest::new(Bank::Output, 0),
        [true; 4],
        Src::reg(Bank::Temp, 0),
    )
    .expect("mov");
    gxpwrite::write(
        &ProgramSpec::fragment(vec![mul, add, kill, mov])
            .with_interpolants(vec![InterpolantSpec::texcoord(0, 4)])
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
    )
}

pub(crate) fn colour_fragment() -> Vec<u8> {
    let pack = asm::pack(
        Dest::new(Bank::Output, 0),
        asm::PackFmt::U8,
        Bank::PrimaryAttr,
        0,
        asm::PackFmt::F32,
        [0, 1, 2, 3],
        [true; 4],
        true,
    )
    .expect("pack");
    gxpwrite::write(
        &ProgramSpec::fragment(vec![pack])
            .with_interpolants(vec![InterpolantSpec::texcoord(0, 4)])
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
    )
}

/// A heavy fragment: 256 multiply-adds chained through
/// one temp register over the interpolated colour, then
/// the colour pack. No kill, no depth write, no store:
/// its only effect is the colour it writes.
pub(crate) fn heavy_fragment() -> Vec<u8> {
    let mut words = Vec::new();
    for at in 0..256 {
        words.push(
            asm::mad(
                false,
                Dest::new(Bank::Temp, 0),
                [true, true, true, false],
                Src::reg(Bank::PrimaryAttr, 0),
                Src::reg(if at == 0 { Bank::PrimaryAttr } else { Bank::Temp }, 0),
                Src::reg(Bank::PrimaryAttr, 0),
            )
            .expect("mad"),
        );
    }
    words.push(
        asm::alu(
            vitars_shader::ir::Op::Add,
            false,
            Dest::new(Bank::Temp, 0),
            [false, false, false, true],
            Src::reg(Bank::PrimaryAttr, 0),
            Src::reg(Bank::PrimaryAttr, 0),
        )
        .expect("add"),
    );
    words.push(
        asm::pack(
            Dest::new(Bank::Output, 0),
            asm::PackFmt::U8,
            Bank::Temp,
            0,
            asm::PackFmt::F32,
            [0, 1, 2, 3],
            [true; 4],
            true,
        )
        .expect("pack"),
    );
    gxpwrite::write(
        &ProgramSpec::fragment(words)
            .with_interpolants(vec![InterpolantSpec::texcoord(0, 4)])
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
    )
}

pub(crate) fn texture_fragment() -> Vec<u8> {
    sampler_fragment(2, false)
}

pub(crate) fn cube_fragment() -> Vec<u8> {
    sampler_fragment(3, true)
}

pub(crate) fn sampler_fragment(coords: u8, cube: bool) -> Vec<u8> {
    let sample =
        asm::tex(Dest::new(Bank::Temp, 0), 12, Bank::PrimaryAttr, 0, coords).expect("tex");
    let mut sampler = ParamSpec::sampler("tex0", 0);
    sampler.sampler_cube = cube;
    let pack = asm::pack(
        Dest::new(Bank::Output, 0),
        asm::PackFmt::U8,
        Bank::Temp,
        0,
        asm::PackFmt::F32,
        [0, 1, 2, 3],
        [true; 4],
        true,
    )
    .expect("pack");
    gxpwrite::write(
        &ProgramSpec::fragment(vec![sample, pack])
            .with_parameters(vec![sampler])
            .with_interpolants(vec![InterpolantSpec::texcoord(0, 4)])
            .with_texture_control(vec![(4, 0)])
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
                    size_regs: 8,
                },
            ])
            .with_registers(4, 28, 8),
    )
}

/// A vertex program whose colour comes from a guest-memory
/// window: a 64-byte uniform buffer at GXM index 0, its pointer
/// in DATA slot 0 (`sa[20]`), loaded as one vec4 burst.
pub(crate) fn mem_vertex_program() -> Vec<u8> {
    use vitars_shader::usse::asm::IntSrc;
    let (pa, o, t) = (Bank::PrimaryAttr, Bank::Output, Bank::Temp);
    gxpwrite::write(
        &ProgramSpec::vertex(vec![
            asm::ldmem(
                Dest::new(t, 0),
                4,
                (Bank::SecondaryAttr, 20),
                IntSrc::Imm(0),
                IntSrc::Imm(0),
            )
            .expect("ldmem"),
            asm::mov(false, Dest::new(o, 0), [true; 4], Src::reg(pa, 0)).expect("mov"),
            asm::mov(false, Dest::new(o, 4), [true; 4], Src::reg(t, 0)).expect("mov"),
        ])
        .with_parameters(vec![
            ParamSpec::attribute("IN.position", 0, 4),
            ParamSpec::attribute("IN.color", 4, 4),
            ParamSpec::uniform_buffer("g_Colour", 0, 64),
        ])
        .with_ub_bindings(vec![(0, 0)])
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
                size_regs: 4,
            },
        ])
        .with_registers(8, 24, 8)
        .with_outputs(VertexOutputs {
            color0: false,
            texcoords: vec![(0, 4)],
        }),
    )
}

/// The fragment mirror: colour loaded from its own window.
pub(crate) fn mem_fragment_program() -> Vec<u8> {
    use vitars_shader::usse::asm::IntSrc;
    let t = Bank::Temp;
    let pack = asm::pack(
        Dest::new(Bank::Output, 0),
        asm::PackFmt::U8,
        t,
        0,
        asm::PackFmt::F32,
        [0, 1, 2, 3],
        [true; 4],
        true,
    )
    .expect("pack");
    gxpwrite::write(
        &ProgramSpec::fragment(vec![
            asm::ldmem(
                Dest::new(t, 0),
                4,
                (Bank::SecondaryAttr, 20),
                IntSrc::Imm(0),
                IntSrc::Imm(0),
            )
            .expect("ldmem"),
            pack,
        ])
        .with_parameters(vec![ParamSpec::uniform_buffer("g_Colour", 0, 64)])
        .with_ub_bindings(vec![(0, 0)])
        .with_interpolants(vec![InterpolantSpec::texcoord(0, 4)])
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
                size_regs: 4,
            },
        ])
        .with_registers(4, 24, 8),
    )
}

/// A vertex program sampling unit 0 at the colour attribute's
/// xy, forwarding the texel as the varying colour.
pub(crate) fn sampler_vertex_program() -> Vec<u8> {
    sampler_vertex_program_coords(2, false)
}

pub(crate) fn sampler_vertex_program_coords(coords: u8, cube: bool) -> Vec<u8> {
    let (pa, o, t) = (Bank::PrimaryAttr, Bank::Output, Bank::Temp);
    let mut sampler = ParamSpec::sampler("tex0", 0);
    sampler.sampler_cube = cube;
    gxpwrite::write(
        &ProgramSpec::vertex(vec![
            asm::tex(Dest::new(t, 0), 12, pa, 4, coords).expect("tex"),
            asm::mov(false, Dest::new(o, 0), [true; 4], Src::reg(pa, 0)).expect("mov"),
            asm::mov(false, Dest::new(o, 4), [true; 4], Src::reg(t, 0)).expect("mov"),
        ])
        .with_parameters(vec![
            ParamSpec::attribute("IN.position", 0, 4),
            ParamSpec::attribute("IN.color", 4, 4),
            sampler,
        ])
        .with_texture_control(vec![(4, 0)])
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
                size_regs: 8,
            },
        ])
        .with_registers(8, 28, 8)
        .with_outputs(VertexOutputs {
            color0: false,
            texcoords: vec![(0, 4)],
        }),
    )
}

pub(crate) fn uniform_pair() -> (Vec<u8>, Vec<u8>) {
    let vertex = gxpwrite::write(
        &ProgramSpec::vertex(vec![
            asm::mov(
                false,
                Dest::new(Bank::Output, 0),
                [true; 4],
                Src::reg(Bank::PrimaryAttr, 0),
            )
            .expect("mov"),
            asm::mov(
                false,
                Dest::new(Bank::Output, 4),
                [true; 4],
                Src::reg(Bank::SecondaryAttr, 16),
            )
            .expect("mov"),
        ])
        .with_parameters(vec![
            ParamSpec::attribute("IN.position", 0, 4),
            ParamSpec::uniform("u_colour", 16, 4),
        ])
        .with_default_uniform_regs(32)
        .with_containers(vec![
            ContainerSpec {
                index: 14,
                base_sa: 0,
                size_regs: 32,
            },
            ContainerSpec {
                index: 16,
                base_sa: 32,
                size_regs: 4,
            },
        ])
        .with_registers(4, 36, 8)
        .with_outputs(VertexOutputs {
            color0: false,
            texcoords: vec![(0, 4)],
        }),
    );
    let pack = asm::pack(
        Dest::new(Bank::Output, 0),
        asm::PackFmt::U8,
        Bank::SecondaryAttr,
        16,
        asm::PackFmt::F32,
        [0, 1, 2, 3],
        [true; 4],
        true,
    )
    .expect("pack");
    let fragment = gxpwrite::write(
        &ProgramSpec::fragment(vec![pack])
            .with_parameters(vec![ParamSpec::uniform("u_colour", 16, 4)])
            .with_interpolants(vec![InterpolantSpec::texcoord(0, 4)])
            .with_default_uniform_regs(32)
            .with_containers(vec![
                ContainerSpec {
                    index: 14,
                    base_sa: 0,
                    size_regs: 32,
                },
                ContainerSpec {
                    index: 16,
                    base_sa: 32,
                    size_regs: 4,
                },
            ])
            .with_registers(4, 36, 8),
    );
    (vertex, fragment)
}

pub(crate) fn vertices(colour: [f32; 4]) -> Vec<u8> {
    vertices_at(
        [
            [-1.0, -1.0, 0.0, 1.0],
            [3.0, -1.0, 0.0, 1.0],
            [-1.0, 3.0, 0.0, 1.0],
        ],
        colour,
    )
}

pub(crate) fn vertices_at<const N: usize>(positions: [[f32; 4]; N], colour: [f32; 4]) -> Vec<u8> {
    let mut out = Vec::new();
    for position in positions {
        for value in position.into_iter().chain(colour) {
            out.extend_from_slice(&value.to_le_bytes());
        }
    }
    out
}

pub(crate) fn textured_draw(addr_mode: u32, uv_left: f32, uv_right: f32) -> GxmDraw {
    let mut textured = draw([0.0; 4]);
    let gxp = textured.gxp.as_mut().expect("gxp");
    gxp.fprog = texture_fragment().into();
    let corners: [([f32; 4], [f32; 4]); 4] = [
        ([-1.0, -1.0, 0.0, 1.0], [uv_left, 0.5, 0.0, 1.0]),
        ([1.0, -1.0, 0.0, 1.0], [uv_right, 0.5, 0.0, 1.0]),
        ([1.0, 1.0, 0.0, 1.0], [uv_right, 0.5, 0.0, 1.0]),
        ([-1.0, 1.0, 0.0, 1.0], [uv_left, 0.5, 0.0, 1.0]),
    ];
    let mut bytes = Vec::new();
    for (position, uv) in corners {
        for value in position.into_iter().chain(uv) {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
    }
    gxp.vertices = bytes.into();
    gxp.indices = [0u32, 1, 2, 0, 2, 3]
        .iter()
        .flat_map(|i| i.to_le_bytes())
        .collect::<Vec<_>>()
        .into();
    gxp.index_count = 6;
    gxp.textures = Arc::from([GxpTex {
        unit: 0,
        lod_bias: 0.0,
        tex: GxmTexture {
            key: 0x5eed,
            data_addr: 0x2000,
            width: 2,
            height: 1,
            faces: 1,
            rgba: Texels::ready(vec![255, 0, 0, 255, 0, 255, 0, 255]),
            texel: TexelSeam::Rgba8,
            base_format: 0,
            swizzle: 0,
            guest_bytes_unwritten: false,
            row_bytes: 8,
            min_filter_linear: false,
            mag_filter_linear: false,
            addr_mode_u: addr_mode,
            addr_mode_v: 2,
            lod_min: 0,
            gamma: false,
            levels: 1,
            mip_filter: 0,
            compressed: None,
            raw: None,
            planar_yuv: None,
            guest_mips: None,
        },
    }]);
    textured
}

/// A fullscreen quad sampling a cube map along `direction`,
/// every face a solid colour in +X, -X, +Y, -Y, +Z, -Z
/// order.
pub(crate) fn cube_draw(direction: [f32; 3]) -> GxmDraw {
    let mut textured = textured_draw(2, 0.0, 0.0);
    let gxp = textured.gxp.as_mut().expect("gxp");
    gxp.fprog = cube_fragment().into();
    let corners: [[f32; 4]; 4] = [
        [-1.0, -1.0, 0.0, 1.0],
        [1.0, -1.0, 0.0, 1.0],
        [1.0, 1.0, 0.0, 1.0],
        [-1.0, 1.0, 0.0, 1.0],
    ];
    let mut bytes = Vec::new();
    for position in corners {
        for value in position
            .into_iter()
            .chain([direction[0], direction[1], direction[2], 1.0])
        {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
    }
    gxp.vertices = bytes.into();
    let faces: [[u8; 4]; 6] = [
        [255, 0, 0, 255],
        [0, 255, 0, 255],
        [0, 0, 255, 255],
        [255, 255, 0, 255],
        [0, 255, 255, 255],
        [255, 0, 255, 255],
    ];
    let tex = &mut Arc::make_mut(&mut gxp.textures)[0].tex;
    tex.width = 2;
    tex.height = 2;
    tex.faces = 6;
    tex.row_bytes = 8;
    tex.rgba = Texels::ready(faces.into_iter().flat_map(|face| face.repeat(4)).collect());
    textured
}

pub(crate) fn draw(colour: [f32; 4]) -> GxmDraw {
    let stencil = [
        7 << 25,
        0,
        0,
        0,
        0xff,
        0xff,
        0,
        7 << 25,
        0,
        0,
        0,
        0xff,
        0xff,
        0,
    ];
    GxmDraw {
        space: DrawSpace::Ndc,
        vertices: Vec::new(),
        indices: Vec::new(),
        index_count: 0,
        texture: None,
        material: GxmMaterial::default(),
        opaque: true,
        exposure: 1.0,
        gxp: Some(GxpRecompile {
            vprog: vertex_program().into(),
            fprog: colour_fragment().into(),
            fprog_patched_vprog: Arc::from([]),
            vert_sa: vec![0u8; 128].into(),
            frag_sa: vec![0u8; 128].into(),
            frag_sa_addr: 0,
            mem_windows: Vec::new(),
            frag_mem_windows: Vec::new(),
            frag_store_windows: Vec::new(),
            vertices: vertices(colour).into(),
            vertex_stride: 32,
            attributes: Arc::from([
                GxpAttr {
                    reg_index: 0,
                    offset: 0,
                    gxm_format: 9,
                    components: 4,
                },
                GxpAttr {
                    reg_index: 4,
                    offset: 16,
                    gxm_format: 9,
                    components: 4,
                },
            ]),
            indices: [0u32, 1, 2]
                .iter()
                .flat_map(|i| i.to_le_bytes())
                .collect::<Vec<_>>()
                .into(),
            index_count: 3,
            index_u32: true,
            primitive: 0,
            textures: Arc::from([]),
            vertex_textures: Arc::from([]),
            depth_write: true,
            depth_func: 3 << 22,
            depth_bias: (0, 0),
            cull_mode: 0,
            fragment_program_enabled: true,
            fprog_header: 0,
            blend: false,
            blend_state: [15, 0, 0, 0, 0, 0, 0],
            viewport: [4.0, 4.0, 2.0, -2.0, 0.5, 0.5],
            viewport_enable: 0,
            stencil,
            two_sided: false,
        }),
        shader_only: true,
        region_clip: RegionClip {
            mode: RegionClip::NONE,
            rect: [0; 4],
        },
        viewport: [4.0, 4.0, 2.0, -2.0, 0.5, 0.5],
        viewport_enable: 0,
        stencil,
        two_sided: false,
    }
}

pub(crate) fn scene(draws: Vec<GxmDraw>) -> RenderScene {
    RenderScene {
        draws,
        target: Some(RttTarget {
            data_addr: 0x1000,
            width: 8,
            height: 4,
            format: 0,
            gamma: false,
            msaa_downscale: false,
            multisample: 0,
            stride_px: 8,
        }),
        depth_clear: 1.0,
        ..RenderScene::default()
    }
}

pub(crate) fn drawn(outcome: GxmSceneOutcome) -> Vec<u8> {
    match outcome {
        GxmSceneOutcome::Drawn(pixels) => pixels,
        GxmSceneOutcome::Ineligible(reason) => panic!("scene refused: {}", reason.as_str()),
    }
}

pub(crate) fn chain_drawn(outcome: GxmChainOutcome) -> Vec<GxmChainTarget> {
    match outcome {
        GxmChainOutcome::Drawn(targets) => targets,
        GxmChainOutcome::Ineligible(reason) => {
            panic!("chain refused: {}", reason.as_str())
        }
    }
}

pub(crate) fn texel(pixels: &[u8], x: usize, y: usize) -> [u8; 4] {
    let at = (y * 8 + x) * 4;
    pixels[at..at + 4].try_into().expect("texel")
}
