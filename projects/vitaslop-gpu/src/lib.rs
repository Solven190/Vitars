//! The GPU backend: the GXM renderer, the shared cube pipeline, the GPU
//! texture transcoder and the present scaler. Split out of `vitaslop-platform`,
//! which keeps only the neutral seam types every engine uses.
//!
//! The renderer diagnostics (`report!`, `report_warn!`, `report_status!`,
//! `report_knob!`) are defined here, at the crate root, so every module in
//! this crate sees them. `vitaslop-platform` keeps its own copies of the
//! first three for the diagnostics that stayed with the seam.


/// A renderer diagnostic, at `debug` on the `vitaslop::gxm` target.
///
/// # Why these are not `eprintln!`
/// This module is the SHARED render path: the same code draws the native pixel oracle
/// and the browser canvas. On wasm32 stderr is a no-op sink, so every `eprintln!` here
/// was discarded in the browser - including the recompiler's own per-scene verdict, the
/// one line that says whether a frame's draws were really recompiled or quietly fell
/// back. The engine that is hardest to inspect was the one reporting nothing, and a
/// black frame there was indistinguishable from a correct one.
///
/// Read them with `RUST_LOG=vitaslop::gxm=debug` natively, or
/// `VITASLOP_LOG=warn,vitaslop::gxm=debug` in the browser. Anything that means the
/// renderer DEGRADED - a fallback, a dropped draw, an approximated state - goes through
/// [`report_warn`] instead, so it survives the default `warn` filter on both engines
/// without anyone having to know to ask for it.
macro_rules! report {
    ($($arg:tt)*) => { tracing::debug!(target: "vitaslop::gxm", $($arg)*) };
}


/// A renderer diagnostic that means the output is WRONG or approximated. Always visible
/// at the default filter - see [`report`].
macro_rules! report_warn {
    ($($arg:tt)*) => { tracing::warn!(target: "vitaslop::gxm", $($arg)*) };
}


/// A STATUS line: something the panel should carry, that is NOT a defect.
///
/// # The rule this exists to enforce
/// A WARNING IS A CLAIM THAT SOMETHING IS BROKEN AND OWED A FIX. Before writing
/// `report_warn!`, ask what you would FIX on reading the line; if there is no answer, it is
/// status and belongs here. The frame's pass structure, a precompile count, a texture working
/// set, "the state is live", "the tallies are clean" - none of those are defects, and filing
/// them at `warn` made the one channel a phone has unreadable: the genuine findings sat
/// between twenty copies of a trace, and a user could not tell a defect from a heartbeat.
///
/// This is NOT a way to quieten an inconvenient warning. Lowering a real warning is silencing
/// it. Status rides at `info` on its own target, which the web logging layer forces ON
/// regardless of `VITASLOP_LOG` and renders in the panel's own STATUS section - so nothing
/// that used to be visible stops being visible. It is sorted, not hidden.
#[allow(unused_macros)]
macro_rules! report_status {
    ($($arg:tt)*) => { tracing::info!(target: "vitaslop::status", $($arg)*) };
}


/// The output of a diagnostic whose own KNOB is already the gate.
///
/// Emitted at `warn`, like [`report_warn`], and for a reason that is not about severity:
/// setting `VITASLOP_GXP_INPUTS_ORDER=all` is an unambiguous request for these lines, and
/// a second, invisible gate underneath it can only turn that request into silence. These
/// were `report!` (`debug`) while every documented repro command in the project's notes
/// says `VITASLOP_LOG=warn` - so the knob was set, the run completed, and the diagnostic
/// printed nothing, which reads exactly like "this draw never happened". It cost a run
/// here and, going by the notes, a good deal more than that elsewhere.
///
/// Use this ONLY where a knob has already decided the line should exist. A diagnostic that
/// fires on every draw regardless still belongs at `debug`.
macro_rules! report_knob {
    ($($arg:tt)*) => { tracing::warn!(target: "vitaslop::gxm", $($arg)*) };
}

pub use gpu_state::*;

pub mod cube_pipeline;
pub mod gpu_state;
pub mod gxm;
pub mod present_scale;
pub mod texenc;


pub use cube_pipeline::CubeRenderer;


pub use gxm::{
    buffer_write_largest_bytes, buffer_write_worst_run_us_kb, device_budget_rows, upload_volume,
    upload_transport,
    BudgetRow, WRITE_BUFFER_BUDGET_BYTES,
    take_worst_write_us,
    write_stall_census,
    GPU_SUBMITS_IN_FLIGHT,
    take_encode_work, peek_encode_work, run_encode_work, take_prepare_split, take_sampler_bg_counts, take_sampler_bg_pass,
    take_sampler_bg_prev,
    EncodePhases, EncodeWork, PrepareSplit,
    GxmRenderer, PipeFuture, PipelineWarm, PipelinesReady, pipe_rebuilds,
    vertex_plan_census_line,
};

// Re-exported at the crate root like the other `gxm` items above, so downstream crates call it as `vitaslop_gpu::take_arena_repeat`.
pub use gxm::take_arena_repeat;
