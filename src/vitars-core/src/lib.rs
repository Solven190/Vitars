//! The engine-agnostic Vita runtime: guest memory, the NID host-call dispatch,
//! the scheduler policy, and the multi-module linker. The concrete CPU engine
//! (Dynarmic, in `vitars-dynarmic`) lives outside this crate and drives it
//! through the [`ImportDispatch`] / [`GuestThread`] seams; what lives here is
//! the ABI-level logic every host shares - the register file shape, the host
//! handlers under `hle/`, and the outcome vocabulary ([`SvcOutcome`]) a handler
//! answers with.

// So `#[hostcall]`'s generated `::vitars_core::...` paths resolve inside this
// crate itself (the handlers under `hle/` that use the macro live here), not only in
// downstream crates.
extern crate self as vitars_core;

/// Guest core registers in the register file a host call arrives with: r0..r15,
/// with [`SP`] the stack pointer, r14 the link register and r15 the program
/// counter the engine reports for the call.
pub const REG_COUNT: usize = 16;

/// Index of the guest stack pointer (r13) in the register file.
pub const SP: usize = 13;

/// What a run translated at run time - for the report a host prints. The
/// Dynarmic engine translates on demand and reports no side modules, so a
/// current run leaves this at its default; the shape is kept because the
/// hosts' run reports carry it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RuntimeStats {
    pub entries: usize,
    /// Of `entries`, how many a discovery sweep guessed.
    pub swept: usize,
    pub modules: usize,
    pub busy_us: u64,
}

pub mod audio;
#[path = "gpu/bcenc.rs"]
pub mod bcenc;
#[path = "capture/capsule.rs"]
pub mod capsule;
#[path = "capture/capture.rs"]
pub mod capture;
#[path = "gpu/etcenc.rs"]
pub mod etcenc;
#[path = "kernel/fault.rs"]
pub mod fault;
/// The shared fast hasher, re-exported so this crate's own modules can say `crate::fasthash`.
/// It lives in `vitars-platform` because the renderer's per-draw maps want it just as much as
/// the capture's do.
pub use vitars_platform::fasthash;
#[path = "hle/call_table.rs"]
pub mod call_table;
#[path = "kernel/census.rs"]
pub mod census;
pub mod font;
#[path = "hle/io/gamedata.rs"]
pub mod gamedata;
#[path = "memory/guest_read.rs"]
pub mod guest_read;
#[path = "host/host_calls.rs"]
pub mod host_calls;
#[path = "host/knobs.rs"]
pub mod knobs;
#[path = "kernel/link.rs"]
pub mod link;
#[path = "media/mp4.rs"]
pub mod mp4;
#[path = "memory/mspace.rs"]
pub mod mspace;
pub mod nid;
#[path = "capture/observer.rs"]
pub mod observer;
#[path = "capture/perf.rs"]
pub mod perf;
#[path = "hle/io/psarc.rs"]
pub mod psarc;
#[path = "gpu/pvrtc.rs"]
pub mod pvrtc;
#[path = "gpu/rtt_writeback.rs"]
pub mod rtt_writeback;
#[path = "kernel/sched.rs"]
pub mod sched;
#[path = "gpu/software_rasterizer/mod.rs"]
pub mod software_rasterizer;
#[path = "capture/timeline.rs"]
pub mod timeline;
#[path = "hle/system/trophy.rs"]
pub mod trophy;
#[path = "hle/dispatch.rs"]
pub mod vita;
#[path = "host/world.rs"]
pub mod world;

pub use audio::{AudioFormat, AudioSink, NullSink};
pub use census::{CensusRow, CensusWindow};
pub use host_calls::{
    GuestCall, GuestCallResult, GuestCtx, GuestMemory, ImportDispatch, Ptr, Reentry, SliceMemory,
    StampActivity, StampHandle, StampMap,
    SvcDispatch, VFP_ARG_COUNT, VitaEnv, VitaState,
};
pub use sched::{
    FiberEnd, GuestEngine, GuestThread, IdleStep, RunReport, SchedCore, Scheduler, Stop,
    ThreadHandle, ThreadStep, WorkNotifier,
};
pub use timeline::{InputSegment, SharedTimeline, Timeline, TimelineWorld};
pub use world::{
    CameraFrame, CameraRequest, CaptureCancel, CtrlFrame, DeterministicWorld, HostNetwork,
    HostPower, LocationFix, LocationPermission, MAX_TOUCH_POINTS, MotionFrame, Record, Replay,
    ScreenshotConfig, TouchFrame, TouchPoint, World, WorldEvent,
};

/// Write a Vita host handler as a typed function; the macro generates the AAPCS-
/// VFP argument marshalling and return write. See [`vitars_hostcall`].
pub use vitars_hostcall::hostcall;

/// The N,Z,C,V condition flags read back after a run.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Flags {
    pub n: bool,
    pub z: bool,
    pub c: bool,
    pub v: bool,
}

/// Guest state read back after a run: the register file, condition flags, and
/// captured output.
pub struct RunResult {
    pub regs: [u32; REG_COUNT],
    pub flags: Flags,
    pub output: Vec<u8>,
}

/// What the host's `svc`/`import` handler tells the driver to do after a trap.
pub enum SvcOutcome {
    /// Keep running.
    Continue,
    /// **One display frame ended.** The guest queued a finished frame for scanout
    /// and on hardware would wait here for the flip, so the thread suspends and the
    /// scheduler counts a frame boundary. A host with no scheduler (the run-to-
    /// completion conformance and capture paths) treats this exactly like
    /// `Continue`, so the outcome is a safe hint, never a requirement.
    ///
    /// This is the ONLY outcome that counts a frame, and the distinction is
    /// load-bearing: the frame count paces frame-keyed input (a scripted timeline), bounds
    /// a run (`--max-frames`), names screenshots and is the x-axis of every timing
    /// figure. A plain "give someone else the CPU" yield - `sceKernelDelayThread(0)`,
    /// `sceDisplayWaitVblankStartMulti(0)` - is NOT a frame and must return
    /// [`Reschedule`](Self::Reschedule). Conflating the two lets one spinning worker
    /// inflate the frame count by an arbitrary factor, which desynchronises scripted
    /// input from the game entirely.
    Flip,
    /// The program asked to exit the whole process; unwind and stop the run.
    Halt,
    /// The calling thread must wait on an unavailable primitive (an empty
    /// semaphore, a held mutex, an unset event flag). The preemptive scheduler
    /// ([`vitars_native::ThreadedScheduler`]) parks this thread and runs another;
    /// the thread resumes - and its wait call returns - once another thread makes
    /// the primitive available (see [`ImportDispatch::take_wakes`]). A single-
    /// worker host never produces this (its uncontended waits succeed at once), and
    /// if one somehow received it, it treats it as [`Continue`](Self::Continue).
    ///
    /// [`vitars_native::ThreadedScheduler`]: https://docs.rs/vitars-native
    Block,
    /// The call serviced fine and the thread stays runnable, but the scheduler
    /// should re-pick now rather than let this thread run on. Two cases:
    ///
    /// - A host call made a higher-priority thread runnable (e.g.
    ///   `sceKernelStartThread` of a higher-priority worker): the real kernel
    ///   preempts the caller and runs it until it blocks, then resumes the caller.
    /// - The guest explicitly gave up the CPU without asking to sleep:
    ///   `sceKernelDelayThread(0)`, `sceDisplayWaitVblankStartMulti(0)`. These are
    ///   spin-and-yield loops, so the thread is put on the spin cooldown and every
    ///   peer runs before it does again.
    ///
    /// Neither counts a display frame - that is [`Flip`](Self::Flip) alone. A host
    /// with no scheduler treats this like [`Continue`](Self::Continue).
    Reschedule,
    /// The calling thread has ended (a worker returned, or called
    /// `sceKernelExitThread`), but the process keeps running. The preemptive
    /// scheduler finishes just this thread's fiber, keeping its siblings alive; the
    /// exit code is the guest's r0. A single-worker host has only the one thread,
    /// so it treats this exactly like [`Halt`](Self::Halt).
    ThreadExit,
    /// The host cannot faithfully service this call, so the run must stop LOUDLY
    /// rather than fake a result. The classic case is an unimplemented NID: silently
    /// returning 0 (a fake success) lets the guest proceed on a false premise and
    /// desync into a spin or corruption far from the cause. Every driver surfaces
    /// this as [`RunReport::Error`](crate::sched::RunReport::Error) with the message,
    /// which names the exact call - so the fix is "implement this NID", pinpointed.
    Fatal(String),
    /// THE CALL IS NOT FINISHED: IT NEEDS A GUEST FUNCTION RUN FIRST.
    ///
    /// A system library on the Vita runs in the CALLER's thread and may call back into the
    /// title mid-call - `sceMp4OpenFile` given the title's own file-I/O functions reads the
    /// movie THROUGH them, before it returns. The handler asked for one such call
    /// ([`VitaState::call_guest`]) and returned early with the register file untouched.
    ///
    /// The engine then: takes the call ([`ImportDispatch::take_guest_call`]), saves the whole
    /// register file, seeds the call ([`GuestCall::seed`]) on the caller's stack, runs it
    /// to completion on THIS thread (it may block and be rescheduled like any guest code),
    /// restores the file, reports r0/r1 ([`ImportDispatch::guest_call_returned`]) and
    /// dispatches the SAME selector again. The handler replays: every call it asked for
    /// before now answers from the record, and it either asks for the next one or finishes.
    /// See [`VitaState::call_guest`] for the replay contract a handler must keep.
    CallGuest,
}
