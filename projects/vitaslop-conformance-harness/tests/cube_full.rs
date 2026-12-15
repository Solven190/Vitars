//! Whole-cube construction milestone: stand the cube up from its real entry
//! point (SceModuleInfo::module_start), including `main()` and all its
//! VFP/NEON leaf math. A clean `Vm::new` proves the Dynarmic backend accepts
//! the whole image - the gate for GXM capture.

use vitaslop_loader as loader;
use vitaslop_native::{HostAbi, Vm};

const CUBE: &[u8] =
    include_bytes!("../../vitaslop-conformance-suite-vita/cube-src/cube.velf");

#[test]
fn cube_constructs_from_entry() {
    let m = loader::load(CUBE).expect("load cube.velf");
    let inputs = m.program_inputs();

    let vm = Vm::new(
        &inputs.code,
        inputs.base,
        inputs.thumb_entry,
        &[m.entry & !1],
        &inputs.externs,
        inputs.mem_bytes,
        &HostAbi::default(),
    );

    match vm {
        Ok(_) => {}
        Err(e) => panic!("whole-cube construction failed: {e:?}"),
    }
}
