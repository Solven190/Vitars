//! Native host mechanisms shared by the desktop and Android hosts:
//! the retail boot path, the threaded scheduler over the Dynarmic CPU
//! engine, the single-thread run-to-completion [`Vm`], and the
//! render/save seams around them.
//!
//! Dynarmic is the only engine here; a title Dynarmic refuses to
//! construct is a boot error, not a fallback.

pub use vitars_runtime::{
    CtrlFrame, DeterministicWorld, Flags, GuestMemory, ImportDispatch, Record, Replay, RunResult,
    SvcOutcome, TouchFrame, VitaEnv, VitaState, World, WorldEvent, capture, nid,
    software_rasterizer,
};

/// Parallel guest threads on OS threads were a Wasm-engine shape
/// (shared linear memory, one instance per thread). Dynarmic runs
/// the deterministic baton, so this stub keeps one spelling for the
/// boot path and the presenters: asking for SMP is warned about and
/// ignored, never silently honoured.
pub mod smp {
    /// Whether this run asked for parallel guest threads. Always
    /// false; asking is warned about rather than silently dropped.
    pub fn enabled() -> bool {
        if vitars_runtime::knobs::flag("VITARS_SMP") {
            tracing::warn!(
                target: "vitars::status",
                "VITARS_SMP is set but Dynarmic runs the deterministic baton; SMP is ignored"
            );
        }
        false
    }

    /// The presenter's late-present handle. Never handed out on the
    /// one-at-a-time engine; the type exists so the presenter keeps
    /// one signature.
    pub struct LatePresent {
        _private: (),
    }

    impl LatePresent {
        pub fn begin(&self) {}
        pub fn end(&self) {}
    }

    /// Whether presents overlap the next frame's build. Never on the
    /// one-at-a-time engine.
    pub fn overlap() -> bool {
        false
    }
}

pub mod threaded;
pub use threaded::dump_block_hist;
pub use threaded::{RunReport, ThreadSpawn, ThreadedScheduler};

/// The retired compile cache's directory name inside a game
/// directory. Nothing writes it any more - Dynarmic compiles on
/// demand - but a walker of the game's files still skips it,
/// because a cache written by an older Wasm-engine build may be
/// sitting there and is not game content.
pub mod compile_cache {
    /// The pre-rename name, kept: the directory only ever exists in
    /// libraries written by older builds, under this exact name.
    pub const DIR: &str = "vitaslop-transpiled";
}

pub mod wgpu_render;
pub use wgpu_render::{GeneralRenderer, RenderSplit, WgpuRenderer, apply_rtt_writebacks};

pub mod observe;

pub mod watchdog;

pub mod perf;

/// The guest register file's size and stack-pointer index, and what a run
/// has translated at run time. The records are the runtime's; a Dynarmic
/// run translates nothing through the runtime-code path and reports the
/// default stats.
pub use vitars_runtime::{REG_COUNT, RuntimeStats, SP};

/// The disk backend for the guest's own saved state, through
/// `vitars_runtime::gamedata`, which is the only thing that decides what
/// a save contains.
pub mod gamedata_disk;
pub use gamedata_disk::SaveStore;

pub mod boot;
pub use boot::{BootContent, boot_retail, boot_retail_exec, boot_retail_exec_content};

pub mod vm;
pub use vm::{CallOutcome, DEFAULT_MEM_BYTES, HostAbi, SvcHandler, Vm, run, run_arm};


/// Errors standing a run up: the engine's own message. There is no
/// second engine to fall back to, so a construction failure is the
/// boot error.
#[derive(Debug)]
pub enum RunError {
    Engine(String),
}
