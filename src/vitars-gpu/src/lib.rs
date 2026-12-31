//! The GPU backend: the direct Vulkan renderer. Guest
//! shading is recompiled to WGSL as an intermediate form
//! and translated by naga to SPIR-V; WGSL names that
//! intermediate form, not a graphics backend. Split out
//! of `vitars-platform`, which keeps only the neutral
//! seam types every engine uses.
//!
//! The renderer diagnostics (`report!`, `report_warn!`, `report_status!`,
//! `report_knob!`) are defined here, at the crate root, so every module in
//! this crate sees them. `vitars-platform` keeps its own copies of the
//! first three for the diagnostics that stayed with the seam.


/// A renderer diagnostic, at `debug` on the `vitars::gxm` target.
///
/// # Why these are not `eprintln!`
/// Renderer diagnostics go through `tracing` so the Android shell can
/// route them by level and target - including the recompiler's own per-scene verdict,
/// the one line that says whether a frame's draws were really recompiled or quietly
/// fell back.
///
/// Read them with `RUST_LOG=vitars::gxm=debug`. Anything that means the
/// renderer DEGRADED - a fallback, a dropped draw, an approximated state - goes through
/// [`report_warn`] instead, so it survives the default `warn` filter
/// without anyone having to know to ask for it.
#[allow(unused_macros)]
macro_rules! report {
    ($($arg:tt)*) => { tracing::debug!(target: "vitars::gxm", $($arg)*) };
}


/// A renderer diagnostic that means the output is WRONG or approximated. Always visible
/// at the default filter - see [`report`].
#[allow(unused_macros)]
macro_rules! report_warn {
    ($($arg:tt)*) => { tracing::warn!(target: "vitars::gxm", $($arg)*) };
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
/// This is not a way to quieten an inconvenient warning. Lowering a real warning is
/// silencing it. Status rides at `info` on its own target, so hosts can show it
/// separately from defects without hiding it.
#[allow(unused_macros)]
macro_rules! report_status {
    ($($arg:tt)*) => { tracing::info!(target: "vitars::status", $($arg)*) };
}


/// The output of a diagnostic whose own KNOB is already the gate.
///
/// Emitted at `warn`, like [`report_warn`], and for a reason that is not about severity:
/// setting `VITARS_GXP_INPUTS_ORDER=all` is an unambiguous request for these lines, and
/// a second, invisible gate underneath it can only turn that request into silence. These
/// were `report!` (`debug`) while every documented repro command in the project's notes
/// says `VITARS_LOG=warn` - so the knob was set, the run completed, and the diagnostic
/// printed nothing, which reads exactly like "this draw never happened". It cost a run
/// here and, going by the notes, a good deal more than that elsewhere.
///
/// Use this ONLY where a knob has already decided the line should exist. A diagnostic that
/// fires on every draw regardless still belongs at `debug`.
#[allow(unused_macros)]
macro_rules! report_knob {
    ($($arg:tt)*) => { tracing::warn!(target: "vitars::gxm", $($arg)*) };
}

pub mod renderer;
