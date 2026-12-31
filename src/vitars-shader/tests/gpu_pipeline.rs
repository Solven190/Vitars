//! SPIR-V translation validation for LINKED vertex+fragment modules.
//!
//! [`vitars_shader::link_programs`] emits one WGSL module carrying both
//! stages with a matched `@location` varying interface and a binding
//! namespace. WGSL is the recompiler's intermediate form: the Vulkan
//! renderer translates it with naga to SPIR-V, so this test proves a
//! linked module parses, validates and translates to SPIR-V words. It
//! does not prove a real pipeline or bind-group layout accepts it; the
//! Vulkan renderer's guest tests carry that.
//!
//! Game-derived shader bytes are a private oracle: this reads them from
//! `VITARS_GXP_DUMPS` and the pairings from `VITARS_GXP_PAIRS`, and
//! SKIPS cleanly when either is unset.

use std::fs;
use std::path::PathBuf;

use vitars_shader::{link_programs, LinkedProgram};

mod common;

fn translate_spirv(name: &str, wgsl: &str) -> Vec<u32> {
    let module = naga::front::wgsl::parse_str(wgsl)
        .unwrap_or_else(|e| panic!("{name}: linked module failed to parse: {e:?}\n{wgsl}"));
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap_or_else(|e| panic!("{name}: linked module failed validation: {e:?}\n{wgsl}"));
    naga::back::spv::write_vec(&module, &info, &naga::back::spv::Options::default(), None)
        .unwrap_or_else(|e| panic!("{name}: SPIR-V translation refused: {e:?}\n{wgsl}"))
}

fn build_pipeline(name: &str, linked: &LinkedProgram) {
    assert!(!translate_spirv(name, &linked.wgsl).is_empty(), "{name}: empty SPIR-V");
}

fn dump_dir() -> Option<PathBuf> {
    let v = std::env::var("VITARS_GXP_DUMPS").ok()?;
    if v.trim().is_empty() { None } else { Some(PathBuf::from(v)) }
}

#[test]
#[ignore = "requires VITARS_GXP_DUMPS + VITARS_GXP_PAIRS; run explicitly"]
fn linked_pairs_translate_to_spirv() {
    let Some(dir) = dump_dir() else {
        eprintln!("VITARS_GXP_DUMPS unset - skipping linked-module test");
        return;
    };
    let Ok(spec) = std::env::var("VITARS_GXP_PAIRS") else {
        eprintln!("set VITARS_GXP_PAIRS=\"vh:fh,...\" to translate real pairs");
        return;
    };
    let pairs: Vec<(String, String)> = spec
        .split(',')
        .filter_map(|p| p.split_once(':').map(|(v, f)| (v.trim().to_string(), f.trim().to_string())))
        .collect();
    let (mut built, mut fell_back) = (0u32, 0u32);
    for (vh, fh) in &pairs {
        let (Ok(vb), Ok(fb)) = (
            fs::read(dir.join(format!("vert_{vh}.gxp"))),
            fs::read(dir.join(format!("frag_{fh}.gxp"))),
        ) else {
            continue;
        };
        match link_programs(&vb, &fb) {
            Ok(linked) => {
                let name = format!("vert_{vh}+frag_{fh}");
                build_pipeline(&name, &linked);
                built += 1;
                eprintln!(
                    "  {name}  SPIR-V OK (attrs={} varyings v={}/f={} samplers={})",
                    linked.vertex_bindings.attributes.len(),
                    linked.vertex_varyings,
                    linked.fragment_varyings,
                    linked.fragment_bindings.samplers.len(),
                );
            }
            Err(_) => fell_back += 1,
        }
    }
    eprintln!("=> {built} linked pairs translated to SPIR-V; {fell_back} fell back (unlinkable)");
    assert!(built > 0, "no linkable pairs translated - check VITARS_GXP_PAIRS");
}

/// A program whose guest-memory windows outgrow a uniform binding
/// declares them as a read-only STORAGE array; that module must still
/// parse, validate and translate to SPIR-V.
#[test]
fn a_storage_window_module_translates_to_spirv() {
    use vitars_shader::gxpwrite::{self, ContainerSpec, ParamSpec, ProgramSpec, VertexOutputs};
    use vitars_shader::ir::Bank;
    use vitars_shader::usse::asm::{self, Dest, IntSrc};
    let t = Bank::Temp;
    let code = vec![
        asm::imad_step(false, false, Dest::new(t, 8), (Bank::PrimaryAttr, 0), IntSrc::Imm(16), IntSrc::Reg(Bank::SecondaryAttr, 20)).unwrap(),
        asm::ldmem(Dest::new(t, 0), 4, (t, 8), IntSrc::Imm(0), IntSrc::Imm(0)).unwrap(),
    ];
    let blob = gxpwrite::write(
        &ProgramSpec::vertex(code)
            .with_parameters(vec![
                ParamSpec::attribute("IN.position", 0, 4),
                ParamSpec::uniform_buffer("g_Grid", 0, 4 << 20),
            ])
            .with_default_uniform_regs(16)
            .with_containers(vec![
                ContainerSpec { index: 14, base_sa: 0, size_regs: 16 },
                ContainerSpec { index: 19, base_sa: 20, size_regs: 4 },
            ])
            .with_ub_bindings(vec![(0, 0)])
            .with_registers(8, 24, 16)
            .with_outputs(VertexOutputs { color0: false, texcoords: vec![(0, 4)] }),
    );
    let (_, module) = vitars_shader::recompile_vertex_module(&blob).expect("recompiles");
    assert!(vitars_shader::module::mem_window_storage(&module.bindings.mem_windows));
    assert!(!translate_spirv("storage-window", &module.wgsl).is_empty());
}

/// A fragment program that stores to guest memory: the authored pair
/// links with one store window and the linked module translates to
/// SPIR-V. The real-GPU store proof lives in the Vulkan renderer's
/// guest tests.
#[test]
fn a_storing_fragment_program_links_and_translates_to_spirv() {
    let (vblob, fblob) = common::tile_store_pair(48, 36);
    let linked = link_programs(&vblob, &fblob).expect("the storing pair links");
    assert_eq!(linked.fragment_bindings.store_windows.len(), 1);
    assert_eq!(linked.vertex_bindings.sa_lane_count, 0);
    assert!(!translate_spirv("storing-pair", &linked.wgsl).is_empty());
}
