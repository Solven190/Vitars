//! End-to-end service proof: the hello velf through Dynarmic, the
//! real scheduler policy and the real Vita service layer. Same
//! golden as the Wasm harness test. `dynarmic-runtime` only.
#![cfg(feature = "dynarmic-runtime")]

use std::sync::{Arc, Mutex};

use vitaslop_dynarmic::engine::DynarmicEngine;
use vitaslop_loader as loader;
use vitaslop_runtime::host_calls::{DEFAULT_THREAD_PRIORITY, MAIN_THID};
use vitaslop_runtime::sched::{RunReport, Scheduler};
use vitaslop_runtime::{DeterministicWorld, VitaEnv};

const HELLO: &[u8] = include_bytes!("../../vitaslop-conformance-suite-vita/hello-src/hello.velf");

const EXPECTED: &str = "\
Hello, world
int=-42 uint=42 hex=beef HEX=BEEF oct=100
char=! str=vitaslop pct=%
width=[   42] zero=[00042] left=[42   ] plus=[+42]
ptr=0x81000000 six=1,2,3,4,5,6
float=1.500000 half=0.250000 neg=-3.500000
";

#[test]
fn hello_runs_through_dynarmic_services() {
    let module = loader::load(HELLO).expect("load hello.velf");
    let inputs = module.program_inputs();
    let imports: Vec<(u32, u32)> = module
        .imports
        .iter()
        .map(|i| (i.library_nid, i.func_nid))
        .collect();
    let externs: Vec<(u32, u32)> = inputs.externs.iter().map(|e| (e.addr, e.import)).collect();
    let world = Box::new(DeterministicWorld::default());
    let env = VitaEnv::new(imports, inputs.base, inputs.mem_bytes, world);
    let host = Arc::new(Mutex::new(env));
    let engine = DynarmicEngine::with_defaults(
        &inputs.code,
        inputs.base,
        inputs.mem_bytes,
        &externs,
        &[],
        host.clone(),
    )
    .expect("dynarmic engine");
    let stack_top = inputs.base + inputs.mem_bytes - 0x10_0000;
    let main = engine
        .spawn_main(module.entry, stack_top, MAIN_THID, DEFAULT_THREAD_PRIORITY)
        .expect("spawn main");
    let mut scheduler = Scheduler::new(engine, host.clone(), main);
    let report = scheduler.run_frames(u64::MAX, 100_000);
    let env = host.lock().unwrap();
    let cap = &env.state.capture;
    let output = String::from_utf8_lossy(&cap.stdout);
    eprintln!(
        "report={report:?} calls={} unimplemented={:?}\n---output---\n{output}------------",
        cap.call_count, cap.unimplemented
    );
    assert!(
        matches!(report, RunReport::Finished(_)),
        "run did not finish cleanly: {report:?}"
    );
    assert!(
        cap.unimplemented.is_empty(),
        "unimplemented NIDs: {:?}",
        cap.unimplemented
    );
    assert_eq!(output, EXPECTED);
}
