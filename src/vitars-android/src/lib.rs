//! Android host: JNI entry points over the native Dynarmic engine.
//! Dynarmic is the only CPU engine; there is no fallback.
//!
//! Kotlin drives the run from one render thread: `nativeBoot` once, then
//! `nativeRunFrames` + `nativePresent` per frame. Boot and guest execution
//! run on a dedicated worker thread with a large stack (see
//! `run_on_guest_worker`); the calling thread blocks for the result. Input
//! arrives on any thread through the atomic shared state. The guest never
//! calls back into Java.

/// EVERY ALLOCATION IS COUNTED, as on the desktop.
///
/// The boot's `RUST HEAP peaked` line reads these counters; without a
/// counting allocator here it always reads 0 MB, so a boot that dies for
/// memory leaves no heap number behind.
#[global_allocator]
static ALLOC: vitars_platform::heap::Counting<std::alloc::System> =
    vitars_platform::heap::Counting(std::alloc::System);

mod audio;
mod frame_timing;
mod gfx;
mod import;
mod jni_bridge;
mod logging;
mod present_pipe;

use std::ffi::c_void;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use jni::objects::{JByteArray, JClass, JIntArray, JLongArray, JObject, JShortArray, JString};
use jni::sys::{jboolean, jint, jlong};
use jni::{Env, EnvUnowned, Outcome};
// Android only: used solely by the feature-gated java_vm helper below.
#[cfg(all(target_os = "android", any(feature = "video", feature = "aac")))]
use jni::JavaVM;
use vitars_frontend::settings::effective;
use vitars_native::{
    BootContent, RunReport, SaveStore, ThreadedScheduler, VitaEnv, boot_retail_exec_content,
};
use vitars_platform::knobs::{OVERRIDABLE, set_override};
use vitars_core::capture::Scene;
use vitars_core::vita::services::common_dialog::SaveDataDialogPageKind;

use audio::{AudioRing, DEVICE_CHANNELS, DEVICE_SAMPLE_RATE, JniAudioSink};
use gfx::Gfx;
use present_pipe::{HeadResult, HeadStep, JoinTiming, PresentPipe};
use jni_bridge::{
    AndroidWorld, ImeSessionKind, SaveDataDialogKind, SaveDataDialogRequest, SaveDataSlotRequest,
    SharedInput,
};

/// Fuel units per scheduler quantum, matching the desktop retail value
/// (`vitars_core::host_calls::QUANTUM_FUEL`).
const QUANTUM_FUEL: u64 = 5_000_000;

/// Rounds per `run_frames` chunk. Pause, stop and the wall-clock budget are
/// checked between rounds inside the chunk; one resume can still overshoot.
const RUN_CHUNK_ROUNDS: u64 = 1024;

/// Wall-clock budget for one `nativeRunFrames` call.
const RUN_CALL_BUDGET: Duration = Duration::from_millis(50);

/// No display flip for this long while the guest runs is a stall worth one
/// snapshot in the log: which threads hold the CPU and what the rest wait on.
/// A title can load legitimately for minutes before its first flip, and from
/// outside that is indistinguishable from a spin-wait on a flag nobody sets;
/// the snapshot is what separates the two. Bounded: at most
/// [`STALL_MAX_REPORTS`] per stall episode, at least [`STALL_REPEAT`] apart,
/// each capped at [`STALL_MAX_LINES`] lines.
const STALL_AFTER: Duration = Duration::from_secs(20);
const STALL_REPEAT: Duration = Duration::from_secs(60);
const STALL_MAX_REPORTS: u32 = 3;
const STALL_MAX_LINES: usize = 80;

/// Guest worker stack. Boot and guest
/// execution run here, never on the ART coroutine thread that called
/// into JNI: that thread has no explicit stack size, while Dynarmic
/// translation/emission and Rust host dispatch both need deep frames
/// at different points in a run.
const GUEST_WORKER_STACK: usize = 32 * 1024 * 1024;

/// The shared PCM ring, reachable without the bridge lock so audio
/// polling never waits on the guest run.
fn shared_audio_ring() -> &'static Arc<AudioRing> {
    static RING: OnceLock<Arc<AudioRing>> = OnceLock::new();
    RING.get_or_init(|| Arc::new(AudioRing::default()))
}

/// All bridge state, behind one lock. The guest thread never takes this lock:
/// it only reads the atomic input state and writes the audio ring.
struct BridgeState {
    files_dir: String,
    cache_dir: String,
    version: String,
    game_dir: String,
    /// Save root passed at boot.
    save_root: String,
    scaling: gfx::Scaling,
    /// Scaling the last actual present used, so a settings change
    /// re-presents the retained picture even without a new flip.
    presented_scaling: Option<gfx::Scaling>,
    input: Arc<SharedInput>,
    audio_ring: Arc<AudioRing>,
    sched: Option<Arc<Mutex<ThreadedScheduler<VitaEnv>>>>,
    /// The running title's stamp prover worker, when spawned.
    /// Stopped wherever the scheduler it serves is dropped or
    /// the guest ends, so the process-wide attach flag never
    /// outlives its worker.
    stamp_worker: Option<StampWorker>,
    /// The running title's geometry worker, when spawned
    /// (default on, `VITARS_GEOMETRY_WORKER=0` opts out).
    geometry_worker: Option<GeometryWorker>,
    save: Option<SaveStore>,
    /// The present state, idle or in flight on the present worker.
    /// Taken out whole for a present, so joining a job never holds
    /// the bridge lock.
    pipe: PresentPipe<Returned>,
    /// What the pipe's backend is bound to, readable while a job
    /// holds the backend itself.
    pipe_meta: Option<PipeMeta>,
    last_cpu_frame: Option<vitars_core::capture::DisplayFrame>,
    renderer: Arc<Mutex<Option<vitars_native::GeneralRenderer>>>,
    last_error: String,
    /// Boot generation; shutdown bumps it.
    boot_epoch: u64,
    /// Boot in progress.
    booting: Arc<AtomicBool>,
    /// Pause gate: `nativeRunFrames` returns without running the guest while set.
    paused: Arc<AtomicBool>,
    /// Stop gate: `nativeRunFrames` returns between chunks while set.
    stop_requested: Arc<AtomicBool>,
    /// The run-end fault summary was already emitted for this boot.
    summary_emitted: bool,
    /// Stall-snapshot tracking: the boot and flip count the current no-flip
    /// episode belongs to, when it started, and how many snapshots it has
    /// already produced. See [`STALL_AFTER`].
    stall_epoch: u64,
    stall_frame: u64,
    stall_since: Option<Instant>,
    stall_reports: u32,
    stall_last_report: Option<Instant>,
}

impl Default for BridgeState {
    fn default() -> Self {
        BridgeState {
            files_dir: String::new(),
            cache_dir: String::new(),
            version: String::new(),
            game_dir: String::new(),
            save_root: String::new(),
            scaling: gfx::Scaling::Fit,
            presented_scaling: None,
            input: Arc::new(SharedInput::default()),
            audio_ring: shared_audio_ring().clone(),
            sched: None,
            stamp_worker: None,
            geometry_worker: None,
            save: None,
            pipe: PresentPipe::new(),
            pipe_meta: None,
            last_cpu_frame: None,
            renderer: Arc::new(Mutex::new(None)),
            last_error: String::new(),
            boot_epoch: 0,
            booting: Arc::new(AtomicBool::new(false)),
            paused: Arc::new(AtomicBool::new(false)),
            stop_requested: Arc::new(AtomicBool::new(false)),
            summary_emitted: false,
            stall_epoch: 0,
            stall_frame: 0,
            stall_since: None,
            stall_reports: 0,
            stall_last_report: None,
        }
    }
}

/// The present state the depth-1 pipe shuttles between the render
/// thread and the present worker: the backend, and how the last
/// pipelined job ended, surfaced at the next head.
struct Returned {
    gfx: Option<Gfx>,
    outcome: Option<JobOutcome>,
}

enum JobOutcome {
    Presented,
    /// The job's present failed; its picture may have skipped. The
    /// next head falls back to wgpu for its own frame.
    Failed(String),
    /// The job panicked; the backend went with it and the next
    /// present rebuilds from the surface.
    Panicked(String),
}

/// What the pipe's backend is bound to, so a present can decide
/// its path while a job holds the backend: same window, size,
/// backend and boot, or drain and present synchronously.
#[derive(Clone)]
struct PipeMeta {
    window: usize,
    width: u32,
    height: u32,
    vulkan: bool,
    epoch: u64,
    adapter: String,
}

impl PipeMeta {
    fn of(gfx: &Gfx, width: u32, height: u32, epoch: u64) -> Self {
        PipeMeta {
            window: gfx.window() as usize,
            width,
            height,
            vulkan: gfx.is_vulkan(),
            epoch,
            adapter: gfx.adapter_name().to_string(),
        }
    }
}

/// `VITARS_PRESENT_PIPELINE=0` presents synchronously on the render
/// thread, exactly as before the pipeline; unset pipelines one
/// eligible-scene Vulkan frame behind the guest, so the build,
/// record, submit and present quad overlap the next guest frame
/// at the cost of one frame of latency.
fn present_pipeline_enabled() -> bool {
    vitars_platform::knobs::flag_or("VITARS_PRESENT_PIPELINE", true)
}

/// Which present path one `nativePresent` takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PresentMode {
    /// Mid-frame slice: nothing new flipped, the retained picture
    /// is on the panel, and a job in flight must not be joined.
    MidFrame,
    /// One eligible-scene flip on the Vulkan backend: join the
    /// previous job, land owed and plan at the head, enqueue;
    /// the job finishes the held chain at its start.
    Pipeline,
    /// Everything else drains the job first and presents here:
    /// knob off, wgpu, CPU frame, retained flip, a flip backlog
    /// to catch up, resize, window, scaling or epoch change.
    Sync,
}

#[allow(clippy::too_many_arguments)]
fn present_mode(
    knob_on: bool,
    meta_matches: bool,
    vulkan: bool,
    resized: bool,
    scaling_changed: bool,
    flips: usize,
    oldest_scenes: usize,
    cpu_ready: bool,
) -> PresentMode {
    if meta_matches && !resized && !scaling_changed && flips == 0 && !cpu_ready {
        PresentMode::MidFrame
    } else if knob_on
        && meta_matches
        && vulkan
        && !resized
        && !scaling_changed
        && flips == 1
        && oldest_scenes > 0
        && !cpu_ready
    {
        PresentMode::Pipeline
    } else {
        PresentMode::Sync
    }
}

fn bridge() -> &'static Mutex<BridgeState> {
    static BRIDGE: OnceLock<Mutex<BridgeState>> = OnceLock::new();
    BRIDGE.get_or_init(|| Mutex::new(BridgeState::default()))
}

fn lock_bridge() -> std::sync::MutexGuard<'static, BridgeState> {
    bridge().lock().unwrap_or_else(|e| e.into_inner())
}

type GuestJob = Box<dyn FnOnce() + Send>;

/// The persistent guest worker: one thread for the process, spawned
/// on first use with [`GUEST_WORKER_STACK`]. `None` when the spawn
/// failed; callers then run inline rather than fail the boot or run.
fn guest_worker() -> Option<&'static Mutex<std::sync::mpsc::Sender<GuestJob>>> {
    static WORKER: OnceLock<Option<Mutex<std::sync::mpsc::Sender<GuestJob>>>> = OnceLock::new();
    WORKER
        .get_or_init(|| {
            let (sender, receiver) = std::sync::mpsc::channel::<GuestJob>();
            let spawned = std::thread::Builder::new()
                .name("vitars-guest".to_string())
                .stack_size(GUEST_WORKER_STACK)
                .spawn(move || {
                    guest_worker_id().get_or_init(|| std::thread::current().id());
                    while let Ok(job) = receiver.recv() {
                        job();
                    }
                });
            match spawned {
                Ok(_) => {
                    tracing::info!(
                        target: "vitars::status",
                        "guest worker: {} MiB stack",
                        GUEST_WORKER_STACK / (1024 * 1024)
                    );
                    Some(Mutex::new(sender))
                }
                Err(error) => {
                    tracing::warn!(
                        target: "vitars::status",
                        "guest worker spawn failed ({error}); running on the caller thread"
                    );
                    None
                }
            }
        })
        .as_ref()
}

fn guest_worker_id() -> &'static OnceLock<std::thread::ThreadId> {
    static ID: OnceLock<std::thread::ThreadId> = OnceLock::new();
    &ID
}

/// One title's stamp prover worker: proves each ended scene's
/// deferred texture sets from the engine's dirty stamps - and
/// a stamp miss by byte compare over lent guest memory - off
/// the guest thread, while the guest settles geometry itself.
/// See `vitars_core::host_calls::run_stamp_prover` for the lock
/// order that makes this safe where the full resolver was not.
struct StampWorker {
    post: Arc<vitars_core::host_calls::AsyncResolve>,
    join: std::thread::JoinHandle<()>,
}

impl StampWorker {
    /// Detach, stop and join. The attach flag goes first, so no
    /// new scene queues to a worker that is leaving; scenes
    /// already queued post back tex-failed and the guest settle
    /// proves them inline, so stopping mid-run loses nothing.
    fn stop(self) {
        vitars_core::host_calls::set_stamp_prover_attached(false);
        self.post.stop();
        if self.join.join().is_err() {
            tracing::warn!(
                target: "vitars::android",
                "stamp prover worker panicked outside a proof"
            );
        }
        tracing::info!(
            target: "vitars::status",
            "{}",
            self.post.stamp_stats().report()
        );
    }
}

/// Spawn the stamp prover for a scheduler about to be installed,
/// unless `VITARS_STAMP_PROVER=0`. Default on: the split-flag
/// design is proven by the core tests (queue cap, panic post,
/// bounded activity retry, slot released before the snapshot
/// lock, guest `begin_scene` preserved), and a set neither
/// stamps nor the compare can prove still falls to the guest
/// ladder at settle. `VITARS_STAMP_COMPARE=0` is the compare's
/// own arm back: the prover then proves from stamps alone and
/// every miss is the ladder's, as before the compare. It
/// follows the prover's default - on where the prover runs -
/// because the compare is the prover's miss half, not a
/// separate worker. The attach flag is set only once the
/// worker is up - set before a failed spawn, it would queue
/// scenes to nobody and hang the settle. Either way the log
/// names the arm this title ran.
fn spawn_stamp_prover(sched: &ThreadedScheduler<VitaEnv>) -> Option<StampWorker> {
    if !vitars_platform::knobs::flag_or("VITARS_STAMP_PROVER", true) {
        tracing::info!(
            target: "vitars::status",
            "stamp prover off (VITARS_STAMP_PROVER=0); deferred textures proven on the guest thread at settle"
        );
        return None;
    }
    let handles = sched.host().stamp_prover_handles();
    let post = handles.post();
    let stamps = sched.stamp_handle();
    let compare = vitars_platform::knobs::flag_or("VITARS_STAMP_COMPARE", true);
    let mut lent = compare.then(|| sched.resolver_memory());
    match std::thread::Builder::new()
        .name("vitars-stamp".to_string())
        .stack_size(4 * 1024 * 1024)
        .spawn(move || {
            vitars_core::host_calls::run_stamp_prover(
                handles,
                stamps,
                lent.as_mut().map(|(mem, base)| {
                    (mem as &mut dyn vitars_core::host_calls::GuestMemory, *base)
                }),
            )
        }) {
        Ok(join) => {
            vitars_core::host_calls::set_stamp_prover_attached(true);
            tracing::info!(
                target: "vitars::status",
                "stamp prover on (VITARS_STAMP_PROVER unset or on), compare offload {} (VITARS_STAMP_COMPARE {}); {}",
                if compare { "on" } else { "off" },
                if compare { "unset or on" } else { "=0" },
                vitars_core::host_calls::deferral_report()
            );
            Some(StampWorker { post, join })
        }
        Err(error) => {
            tracing::warn!(
                target: "vitars::status",
                "stamp prover spawn failed ({error}); deferred textures proven on the guest thread at settle"
            );
            None
        }
    }
}

/// One title's geometry worker: reads each flip's
/// tex-free geometry over lent guest memory while the
/// guest records the next frame. Shares the stamp
/// prover's hand-off and stop; see
/// `vitars_core::host_calls::run_geometry_worker`.
struct GeometryWorker {
    post: Arc<vitars_core::host_calls::AsyncResolve>,
    join: std::thread::JoinHandle<()>,
}

/// Spawn the geometry worker beside the stamp prover.
/// Default on (`VITARS_GEOMETRY_WORKER=0` is the arm
/// back): the flip settle's geometry read was serial
/// guest time inside the heaviest flip cost, and the
/// worker reads it beside the guest's next frame on
/// the flip-queues-the-frame contract - the present
/// head waits and applies before taking the frame, a
/// sync point settles through the guest, a tex-carrying
/// scene or a worker still busy settles inline whole,
/// and a posted job applies at the next flip instead
/// of declining it. Without the stamp prover textures
/// are proven at the draw, scenes are tex-free, and
/// flips still queue. Either way the log names the
/// arm this title ran, and the flip line's queued,
/// backpressure, worker and present-wait counters say
/// whether the overlap paid on the phone.
fn spawn_geometry_worker(sched: &ThreadedScheduler<VitaEnv>) -> Option<GeometryWorker> {
    if !vitars_platform::knobs::flag_or("VITARS_GEOMETRY_WORKER", true) {
        tracing::info!(
            target: "vitars::status",
            "geometry worker off (VITARS_GEOMETRY_WORKER=0); flip geometry read on the guest thread at settle"
        );
        return None;
    }
    let handles = sched.host().resolver_handles();
    let post = handles.post();
    let (mut mem, base) = sched.resolver_memory();
    match std::thread::Builder::new()
        .name("vitars-geometry".to_string())
        .stack_size(4 * 1024 * 1024)
        .spawn(move || vitars_core::host_calls::run_geometry_worker(handles, &mut mem, base))
    {
        Ok(join) => {
            vitars_core::host_calls::set_geometry_worker_attached(true);
            tracing::info!(
                target: "vitars::status",
                "geometry worker on (VITARS_GEOMETRY_WORKER unset or on); {}",
                vitars_core::host_calls::deferral_report()
            );
            Some(GeometryWorker { post, join })
        }
        Err(error) => {
            tracing::warn!(
                target: "vitars::status",
                "geometry worker spawn failed ({error}); flip geometry read on the guest thread at settle"
            );
            None
        }
    }
}

/// Stop the bridge's stamp prover and geometry worker, if
/// running. Both attach flags go first, so no flip or
/// scene queues to a leaving worker; the shared stop then
/// posts queued jobs back failed for the inline settle.
fn stop_stamp_worker(state: &mut BridgeState) {
    vitars_core::host_calls::set_geometry_worker_attached(false);
    let geometry = state.geometry_worker.take();
    if let Some(worker) = state.stamp_worker.take() {
        worker.stop();
    } else if let Some(worker) = &geometry {
        // No stamp prover to carry the shared stop; the
        // geometry worker's own handle carries it, without
        // locking the scheduler under the bridge lock.
        worker.post.stop();
    }
    if let Some(worker) = geometry
        && worker.join.join().is_err()
    {
        tracing::warn!(
            target: "vitars::android",
            "geometry worker panicked outside a compute"
        );
    }
}

/// Run `work` on the guest worker and block for its result, so the
/// caller's blocking, pause/stop and return semantics are unchanged.
/// A panic on the worker resumes on the caller, where the JNI guard
/// already turns it into an error code. A nested call from the
/// worker itself runs inline instead of deadlocking on its own queue.
fn run_on_guest_worker<T: Send + 'static>(work: impl FnOnce() -> T + Send + 'static) -> T {
    if guest_worker_id().get() == Some(&std::thread::current().id()) {
        return work();
    }
    let Some(sender) = guest_worker() else {
        return work();
    };
    let (result_sender, result_receiver) =
        std::sync::mpsc::channel::<Result<T, Box<dyn std::any::Any + Send>>>();
    let job: GuestJob = Box::new(move || {
        let result = catch_unwind(AssertUnwindSafe(work));
        let _ = result_sender.send(result);
    });
    {
        let sender = sender.lock().unwrap_or_else(|e| e.into_inner());
        if sender.send(job).is_err() {
            // The worker loop catches every job panic, so a dead
            // channel means the thread itself is gone; there is no
            // honest result to return.
            panic!("guest worker thread is gone");
        }
    }
    match result_receiver.recv() {
        Ok(Ok(value)) => value,
        Ok(Err(payload)) => std::panic::resume_unwind(payload),
        Err(_) => panic!("guest worker thread is gone"),
    }
}

/// Apply one title's knobs. Overrides are process-wide and sticky,
/// so an unnamed signature knob is forced off for this title.
fn apply_run_knobs(settings: &vitars_frontend::settings::Settings) {
    let knobs = settings.run_knobs();
    for (name, value) in &knobs {
        apply_knob(name, value);
    }
    if !knobs.contains_key("VITARS_SIGNATURE") {
        apply_knob("VITARS_SIGNATURE", "0");
    }
    // Overrides are sticky: a title that named the pipeline off
    // must not leave it off for the next title. The reset reads
    // the environment itself, not the override table: forcing
    // "1" here would override a process-wide
    // VITARS_PRESENT_PIPELINE=0 opt-out, since overrides are
    // consulted before the environment.
    if !knobs.contains_key("VITARS_PRESENT_PIPELINE") {
        let reset = pipeline_knob_reset(std::env::var("VITARS_PRESENT_PIPELINE").ok());
        apply_knob("VITARS_PRESENT_PIPELINE", &reset);
    }
    // Same sticky-override reset for the stamp prover: an unnamed
    // title gets the environment's value, else the default on.
    if !knobs.contains_key("VITARS_STAMP_PROVER") {
        let reset = pipeline_knob_reset(std::env::var("VITARS_STAMP_PROVER").ok());
        apply_knob("VITARS_STAMP_PROVER", &reset);
    }
    // Same reset for the compare offload, whose default
    // follows the prover's: on unless the environment says
    // otherwise, never a previous title's opt-out.
    if !knobs.contains_key("VITARS_STAMP_COMPARE") {
        let reset = pipeline_knob_reset(std::env::var("VITARS_STAMP_COMPARE").ok());
        apply_knob("VITARS_STAMP_COMPARE", &reset);
    }
    // Same reset for the geometry worker, whose default
    // follows the stamp prover's: on unless the
    // environment says otherwise, never a previous
    // title's opt-out.
    if !knobs.contains_key("VITARS_GEOMETRY_WORKER") {
        let reset = pipeline_knob_reset(std::env::var("VITARS_GEOMETRY_WORKER").ok());
        apply_knob("VITARS_GEOMETRY_WORKER", &reset);
    }
}

/// The pipeline knob value an unnamed title resets to: the
/// environment's own value where one is set, so an env opt-out
/// survives every title, else the default on.
fn pipeline_knob_reset(env_value: Option<String>) -> String {
    env_value.unwrap_or_else(|| "1".to_string())
}

/// Apply a knob only when the engine allows it from outside the environment.
fn apply_knob(name: &str, value: &str) -> bool {
    if !OVERRIDABLE.contains(&name) {
        tracing::warn!(target: "vitars::android", "knob {name} is not overridable, skipped");
        return false;
    }
    set_override(name, value);
    true
}

/// Clear a pending Java exception, if any.
fn clear_pending(env: &mut Env<'_>) {
    if env.exception_check() {
        env.exception_clear();
    }
}

/// Read a Kotlin string, empty on failure. `jni` 0.22 only hands out an `Env`
/// inside `with_env`, so the read runs in that callback.
fn read_string(env: &mut EnvUnowned, value: &JString) -> String {
    match env
        .with_env(|env| {
            let text = value.try_to_string(env);
            clear_pending(env);
            text
        })
        .into_outcome()
    {
        Outcome::Ok(text) => text,
        _ => String::new(),
    }
}

/// Build a Kotlin string; null on failure.
fn new_string<'local>(env: &mut EnvUnowned<'local>, value: &str) -> JString<'local> {
    match env
        .with_env(|env| {
            let text = env.new_string(value);
            clear_pending(env);
            text
        })
        .into_outcome()
    {
        Outcome::Ok(text) => text,
        _ => JString::null(),
    }
}

/// The JVM behind this thread's attachment, if the thread is attached.
// Android only: its only callers are the feature-gated registrations above.
#[cfg(all(target_os = "android", any(feature = "video", feature = "aac")))]
fn java_vm(env: &mut EnvUnowned) -> Option<JavaVM> {
    match env
        .with_env(|env| {
            let vm = env.get_java_vm();
            clear_pending(env);
            vm
        })
        .into_outcome()
    {
        Outcome::Ok(vm) => Some(vm),
        _ => None,
    }
}

/// Read a Java int array into a Rust vec; `None` when the array is unreadable.
fn read_int_array(env: &mut EnvUnowned, array: &JIntArray) -> Option<Vec<i32>> {
    match env
        .with_env(|env| -> Result<Option<Vec<i32>>, jni::errors::Error> {
            let result = (|| {
                let len = array.len(env)?;
                let mut raw = vec![0i32; len];
                array.get_region(env, 0, &mut raw)?;
                Ok(Some(raw))
            })();
            clear_pending(env);
            result
        })
        .into_outcome()
    {
        Outcome::Ok(data) => data,
        _ => None,
    }
}

/// Last bridge error, outside the bridge lock: the panic guard records
/// through here, and it must never wait on a lock the panicking body held.
fn last_error_store() -> &'static Mutex<String> {
    static LAST_ERROR: OnceLock<Mutex<String>> = OnceLock::new();
    LAST_ERROR.get_or_init(|| Mutex::new(String::new()))
}

fn record_error(message: String) {
    tracing::error!(target: "vitars::android", "{message}");
    *last_error_store().lock().unwrap_or_else(|e| e.into_inner()) = message;
}

fn clear_error(state: &mut BridgeState) {
    state.last_error.clear();
    last_error_store()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clear();
}

fn set_error(state: &mut BridgeState, message: String) {
    record_error(message.clone());
    state.last_error = message;
}

/// Merged fault summary for the run: host-side faults recorded on the state
/// first (recorded during the run, in run order), then scheduler-side faults
/// recorded at thread end.
fn fault_summary(sched: &ThreadedScheduler<VitaEnv>) -> String {
    let mut log = sched.host().state.faults.clone();
    log.append(&sched.fault_log());
    log.summary()
}

/// Emit the run-end fault summary, once per boot.
fn emit_fault_summary(state: &mut BridgeState, sched: &ThreadedScheduler<VitaEnv>) {
    if state.summary_emitted {
        return;
    }
    state.summary_emitted = true;
    logging::flush_guest_bytes();
    tracing::error!(target: "vitars::fault", "{}", fault_summary(sched));
}

/// Whether a no-flip episode that began `episode` ago, with `reports`
/// snapshots already taken and the last one `since_last` ago, earns another
/// snapshot now. See [`STALL_AFTER`].
fn stall_due(episode: Duration, reports: u32, since_last: Option<Duration>) -> bool {
    episode >= STALL_AFTER
        && reports < STALL_MAX_REPORTS
        && since_last.is_none_or(|since| since >= STALL_REPEAT)
}

/// Clear the current no-flip episode. Called on pause and resume as well as
/// on boot and LoadExec: the next running progress note starts the episode,
/// so paused, stopped, and boot or compile time does not count toward it.
fn reset_stall(state: &mut BridgeState) {
    state.stall_since = None;
    state.stall_reports = 0;
    state.stall_last_report = None;
}

/// Track display-flip progress across run calls and, when the guest runs
/// without flipping for [`STALL_AFTER`], log one bounded snapshot: flip
/// count, rounds, thread census, who holds the CPU, and what every live
/// thread waits on. Paused or stopped time does not count toward a stall,
/// and a new boot or a new flip starts a fresh episode.
fn note_flip_progress(
    state: &mut BridgeState,
    sched: &ThreadedScheduler<VitaEnv>,
    epoch: u64,
    running: bool,
) {
    let now = Instant::now();
    let frames = sched.frames();
    if state.stall_epoch != epoch || state.stall_frame != frames || !running {
        state.stall_epoch = epoch;
        state.stall_frame = frames;
        reset_stall(state);
        return;
    }
    let Some(since) = state.stall_since else {
        state.stall_since = Some(now);
        return;
    };
    let since_last = state
        .stall_last_report
        .map(|last| now.saturating_duration_since(last));
    if !stall_due(
        now.saturating_duration_since(since),
        state.stall_reports,
        since_last,
    ) {
        return;
    }
    state.stall_reports += 1;
    state.stall_last_report = Some(now);
    let (live, finished) = sched.thread_census();
    let mut lines: Vec<String> = vec![format!(
        "stall snapshot {} of {STALL_MAX_REPORTS}: no display flip for {}s at frame \
         {frames}, {} rounds, {live} live / {finished} finished threads, {} guest \
         instructions retired",
        state.stall_reports,
        now.saturating_duration_since(since).as_secs(),
        sched.rounds_total(),
        sched.arm_report(),
    )];
    let share = sched.cpu_share_report();
    let dump = sched.host().state.debug_sync_dump();
    let total = 1 + share.lines().count() + dump.lines().count();
    lines.extend(
        share
            .lines()
            .chain(dump.lines())
            .take(STALL_MAX_LINES - 2)
            .map(|line| line.chars().take(300).collect()),
    );
    if total > STALL_MAX_LINES - 1 {
        lines.push(format!(
            "... {} further lines omitted",
            total - (STALL_MAX_LINES - 1)
        ));
    }
    tracing::warn!(target: "vitars::status", "{}", lines.join("\n"));
}

/// Run a JNI body, turning a panic into `default` plus a recorded error
/// instead of unwinding across the JNI boundary.
fn guard<T>(name: &'static str, default: T, body: impl FnOnce() -> T) -> T {
    match catch_unwind(AssertUnwindSafe(body)) {
        Ok(value) => value,
        Err(_) => {
            record_error(format!("{name}: panic"));
            default
        }
    }
}

/// Run a string-returning JNI body; a panic yields an empty string.
fn guard_string<'local>(
    name: &'static str,
    mut env: EnvUnowned<'local>,
    body: impl FnOnce() -> String,
) -> JString<'local> {
    let text = match catch_unwind(AssertUnwindSafe(body)) {
        Ok(text) => text,
        Err(_) => {
            record_error(format!("{name}: panic"));
            String::new()
        }
    };
    new_string(&mut env, &text)
}

/// Boot flag reset on every exit path. Holds the atomic directly so the
/// drop never takes the bridge lock, including during panic unwinding.
struct ClearBootingOnDrop(Arc<AtomicBool>);

impl Drop for ClearBootingOnDrop {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

/// Flush saves; `force` skips the rate floor. Errors are logged, not fatal.
fn flush_save(save: &mut Option<SaveStore>, sched: &mut ThreadedScheduler<VitaEnv>, force: bool) {
    if let Some(save) = save.as_mut()
        && let Err(message) = save.flush(&mut sched.host().state, force)
    {
        tracing::warn!(target: "vitars::android", "save flush: {message}");
    }
}

// Lifecycle

/// Store dirs and version, arm the base knobs for the port.
///
/// # Safety
///
/// Called by the JVM through JNI with valid arguments: `env` is the JNI
/// environment of the calling thread, and every object argument is a valid
/// reference of its declared type.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_org_vitars_android_NativeBridge_nativeInit(
    env: EnvUnowned,
    _class: JClass,
    files_dir: JString,
    cache_dir: JString,
    version: JString,
) -> jboolean {
    guard("nativeInit", jboolean::from(false), move || {
        native_init(env, files_dir, cache_dir, version)
    })
}

fn native_init(
    mut env: EnvUnowned,
    files_dir: JString,
    cache_dir: JString,
    version: JString,
) -> jboolean {
    let mut state = lock_bridge();
    clear_error(&mut state);
    state.files_dir = read_string(&mut env, &files_dir);
    state.cache_dir = read_string(&mut env, &cache_dir);
    state.version = read_string(&mut env, &version);
    // The run log first: a fault anywhere below still leaves its cause behind.
    logging::install(&state.files_dir, &state.version);
    if state.files_dir.is_empty() || state.cache_dir.is_empty() {
        set_error(
            &mut state,
            "nativeInit: empty files or cache dir".to_string(),
        );
        return jboolean::from(false);
    }
    // JVM registration for the MediaCodec H.264/AAC backends. A failure
    // leaves movies silent; the error is recorded and init still succeeds.
    // Each registration is gated on its own Cargo feature, like the
    // platform forwarders it calls.
    #[cfg(all(target_os = "android", feature = "video"))]
    {
        match java_vm(&mut env) {
            Some(vm) => vitars_platform::video::set_android_java_vm(vm),
            None => set_error(
                &mut state,
                "nativeInit: JVM registration failed for video".to_string(),
            ),
        }
    }
    #[cfg(all(target_os = "android", feature = "aac"))]
    {
        match java_vm(&mut env) {
            Some(vm) => vitars_platform::audio_dec::set_android_java_vm(vm),
            None => set_error(
                &mut state,
                "nativeInit: JVM registration failed for audio".to_string(),
            ),
        }
    }
    // Base knobs before any title: SMP off until a boot applies
    // the title's settings, which name it in both arms.
    apply_knob("VITARS_FRAME_TOPUP", "0");
    apply_knob("VITARS_GXP_LIVE", "1");
    apply_knob("VITARS_SMP", "0");
    jboolean::from(true)
}

/// Boot a title from its extracted directory; install the audio sink, restore
/// saves and install the scene-completion hook. `token` is claimed as the
/// boot epoch before work starts; pass it back to `nativeShutdown`.
///
/// # Safety
///
/// Called by the JVM through JNI with valid arguments: `env` is the JNI
/// environment of the calling thread, and every object argument is a valid
/// reference of its declared type.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_org_vitars_android_NativeBridge_nativeBoot(
    env: EnvUnowned,
    _class: JClass,
    game_dir: JString,
    settings_json: JString,
    save_root: JString,
    token: jlong,
) -> jboolean {
    guard("nativeBoot", jboolean::from(false), move || {
        native_boot(env, game_dir, settings_json, save_root, token)
    })
}

fn boot_content(files_dir: &str, game_dir: &str) -> BootContent {
    let title_id = std::path::Path::new(game_dir)
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let root = std::path::Path::new(files_dir);
    import::recover_parents_if_idle(&[
        (&root.join("patch"), "update.json"),
        (&root.join("repatch"), "repatch.json"),
        (&root.join("addons").join(&title_id), "addon.json"),
    ]);
    let update = root.join("patch").join(&title_id);
    let repatch = root.join("repatch").join(&title_id);
    BootContent {
        title_id: title_id.clone(),
        addons: Some(root.join("addons").join(&title_id)),
        update: Some(update),
        repatch: Some(repatch),
    }
}

/// A title's settings patch (`titles/<title id>.json`), the
/// per-title fallback over the global record: only the keys the
/// person changed for that title, so `{"smp": false}` keeps one
/// title on the baton under a global SMP on. The id is the
/// library directory name, held to the same shape the Kotlin
/// library requires, so a crafted game dir cannot walk out of
/// the titles folder. A missing or unreadable patch is no patch.
fn title_settings_patch(files_dir: &str, title_id: &str) -> Option<serde_json::Value> {
    let valid = (1..=64).contains(&title_id.len())
        && title_id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-');
    if !valid {
        return None;
    }
    let text = std::fs::read_to_string(
        std::path::Path::new(files_dir)
            .join("titles")
            .join(format!("{title_id}.json")),
    )
    .ok()?;
    serde_json::from_str::<serde_json::Value>(&text)
        .ok()
        .filter(|v| v.is_object())
}

fn native_boot(
    mut env: EnvUnowned,
    game_dir: JString,
    settings_json: JString,
    save_root: JString,
    token: jlong,
) -> jboolean {
    let game_dir = read_string(&mut env, &game_dir);
    let settings_json = read_string(&mut env, &settings_json);
    let save_root = read_string(&mut env, &save_root);
    // Claim the boot synchronously, before queueing: a shutdown for
    // this token while the job waits must find the epoch claimed, and
    // a second boot must reject instead of queueing behind this one.
    {
        let mut state = lock_bridge();
        if state.booting.load(Ordering::Acquire) {
            set_error(
                &mut state,
                "nativeBoot: boot already in progress".to_string(),
            );
            return jboolean::from(false);
        }
        if state.sched.is_some() {
            set_error(
                &mut state,
                "nativeBoot: a title is already running".to_string(),
            );
            return jboolean::from(false);
        }
        if game_dir.is_empty() || save_root.is_empty() {
            set_error(
                &mut state,
                "nativeBoot: empty game dir or save root".to_string(),
            );
            return jboolean::from(false);
        }
        if token <= 0 {
            set_error(&mut state, "nativeBoot: invalid boot token".to_string());
            return jboolean::from(false);
        }
        // No scheduler is installed, so no stamp prover may be
        // either: stop a leftover rather than let its attach
        // flag queue this title's scenes to the old worker.
        stop_stamp_worker(&mut state);
        // A previous title's backend without a shutdown (its job
        // may still present): drain and release it under the lock,
        // so no writeback or picture crosses into this title.
        if state
            .pipe_meta
            .as_ref()
            .is_some_and(|meta| meta.epoch != token as u64)
        {
            state.pipe_meta = None;
            let pipe = std::mem::take(&mut state.pipe);
            state.pipe = release_pipe(pipe);
            if let Ok(mut renderer) = state.renderer.lock() {
                *renderer = None;
            }
        }
        state.boot_epoch = token as u64;
        clear_error(&mut state);
        state.last_cpu_frame = None;
        state.input.clear();
        state.audio_ring.clear();
        state.paused.store(false, Ordering::Release);
        state.stop_requested.store(false, Ordering::Release);
        state.summary_emitted = false;
        reset_stall(&mut state);
        state.booting.store(true, Ordering::Release);
    }
    let _booting = ClearBootingOnDrop(lock_bridge().booting.clone());
    // Boot on the guest worker too: it constructs the Dynarmic Jit
    // (prelude emission included) and spawns the main guest thread on
    // the same large-stack thread that will run the guest.
    run_on_guest_worker(move || native_boot_inner(game_dir, settings_json, save_root, token))
}

fn native_boot_inner(
    game_dir: String,
    settings_json: String,
    save_root: String,
    token: jlong,
) -> jboolean {
    let (input, audio_ring, renderer, epoch, files_dir) = {
        let state = lock_bridge();
        (
            state.input.clone(),
            state.audio_ring.clone(),
            state.renderer.clone(),
            token as u64,
            state.files_dir.clone(),
        )
    };
    // Settings: Kotlin passes the global record; this title's
    // patch overlays it here, so the per-title fallback (a title
    // kept off SMP under a global on, or the reverse) is decided
    // before the scheduler is built and frozen for the run.
    let content = boot_content(&files_dir, &game_dir);
    let patch = title_settings_patch(&files_dir, &content.title_id);
    let parsed = serde_json::from_str::<serde_json::Value>(&settings_json);
    if parsed.is_err() {
        set_error(
            &mut lock_bridge(),
            "boot: settings JSON unreadable, using defaults".to_string(),
        );
    }
    // An unreadable global record still honours the title patch
    // over the defaults, so a per-title SMP fallback survives it.
    let settings = parsed
        .map(|global| effective(&global, patch.as_ref()))
        .unwrap_or_else(|_| {
            effective(
                &serde_json::Value::Object(serde_json::Map::new()),
                patch.as_ref(),
            )
        });
    apply_run_knobs(&settings);
    tracing::info!(
        target: "vitars::android",
        "settings smp {} scaling {:?} anti-aliasing {:?} anisotropy {} vsync {} internal-resolution {:?} present-filter {:?}",
        settings.smp,
        settings.scaling,
        settings.anti_aliasing,
        settings.texture_anisotropy,
        settings.vsync,
        settings.internal_resolution,
        settings.present_filter
    );
    let scaling = match settings.scaling {
        vitars_frontend::settings::Scaling::Integer => gfx::Scaling::Integer,
        vitars_frontend::settings::Scaling::Stretch => gfx::Scaling::Stretch,
        vitars_frontend::settings::Scaling::Fit => gfx::Scaling::Fit,
    };
    let world = AndroidWorld::new(input);
    let mut sched = match boot_retail_exec_content(
        &game_dir,
        Box::new(world),
        QUANTUM_FUEL,
        None,
        Some(&content),
    ) {
        Ok(sched) => sched,
        Err(message) => {
            let mut state = lock_bridge();
            set_error(&mut state, format!("boot: {message}"));
            return jboolean::from(false);
        }
    };
    // Guest audio goes to the shared ring Kotlin polls.
    sched.host().state.audio = Box::new(JniAudioSink::new(audio_ring));
    install_completion_hook(&mut sched, renderer.clone());
    // Saves restore before the guest runs; a corrupt container fails the boot.
    // An imported title stores param.sfo under files/, a raw dump at the root.
    let sfo = std::fs::read(format!("{game_dir}/sce_sys/param.sfo"))
        .or_else(|_| std::fs::read(format!("{game_dir}/files/sce_sys/param.sfo")))
        .ok();
    let (title, _from_sfo) = SaveStore::title_for(&game_dir, sfo.as_deref());
    let mut save = SaveStore::new(std::path::Path::new(&save_root), &title);
    match save.restore(&mut sched.host().state) {
        Ok(report) => {
            if let Some(report) = report {
                tracing::info!(target: "vitars::android", "save restored for {title}: {report}");
            }
        }
        Err(message) => {
            let mut state = lock_bridge();
            set_error(&mut state, format!("save restore for {title}: {message}"));
            return jboolean::from(false);
        }
    }
    let mut state = lock_bridge();
    if state.boot_epoch != epoch {
        set_error(&mut state, "nativeBoot: shutdown during boot".to_string());
        return jboolean::from(false);
    }
    if state.sched.is_some() {
        set_error(
            &mut state,
            "nativeBoot: a title started while booting".to_string(),
        );
        return jboolean::from(false);
    }
    state.save = Some(save);
    // Spawned under the bridge lock, before the scheduler is
    // reachable by a run: the attach flag and the worker come up
    // together, and no EndScene can queue before either.
    state.stamp_worker = spawn_stamp_prover(&sched);
    state.geometry_worker = spawn_geometry_worker(&sched);
    state.sched = Some(Arc::new(Mutex::new(sched)));
    state.game_dir = game_dir;
    state.save_root = save_root;
    state.scaling = scaling;
    jboolean::from(true)
}

/// No determinism signature unless asked: folding hashes every
/// retired scene's geometry, and nothing on Android reads it.
fn apply_signature_policy(sched: &mut ThreadedScheduler<VitaEnv>) {
    sched
        .host()
        .state
        .capture
        .set_signature_wanted(vitars_core::knobs::flag("VITARS_SIGNATURE"));
}

/// Install the `sceGxmEndScene` hook on the shared renderer slot.
fn install_completion_hook(
    sched: &mut ThreadedScheduler<VitaEnv>,
    renderer: Arc<Mutex<Option<vitars_native::GeneralRenderer>>>,
) {
    apply_signature_policy(sched);
    let available = {
        let renderer = renderer.clone();
        move || renderer.lock().unwrap_or_else(|e| e.into_inner()).is_some()
    };
    let hook = move |scenes: &[Scene]| -> Option<Vec<(u32, u32, u32, Vec<u8>)>> {
        let mut slot = renderer.lock().unwrap_or_else(|e| e.into_inner());
        slot.as_mut().map(|renderer| renderer.complete_scenes(scenes))
    };
    let state = &mut sched.host().state;
    state.complete_scene_now = Some(Box::new(hook));
    state.complete_scene_available = Some(Box::new(available));
}

/// Run the guest for up to `max_frames` display frames. Returns 0 when the
/// frame target was reached, 1 finished, 2 error, 3 deadlock, 4 round limit.
/// A `sceAppMgrLoadExec` request reboots the requested title in place and
/// returns 0, so the player keeps running without a round trip to Kotlin.
///
/// # Safety
///
/// Called by the JVM through JNI with valid arguments: `env` is the JNI
/// environment of the calling thread, and every object argument is a valid
/// reference of its declared type.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_org_vitars_android_NativeBridge_nativeRunFrames(
    _env: EnvUnowned,
    _class: JClass,
    max_frames: jlong,
    max_rounds: jlong,
) -> jint {
    guard("nativeRunFrames", 2, move || {
        run_on_guest_worker(move || {
            let started = Instant::now();
            let code = native_run_frames(max_frames, max_rounds);
            frame_timing::record_guest(started.elapsed());
            code
        })
    })
}

fn native_run_frames(_max_frames: jlong, max_rounds: jlong) -> jint {
    let (sched, epoch, input) = {
        let mut state = lock_bridge();
        match state.sched.as_ref() {
            Some(sched) => (sched.clone(), state.boot_epoch, state.input.clone()),
            None => {
                set_error(&mut state, "runFrames: no title running".to_string());
                return 2;
            }
        }
    };
    // Absolute frame target, like the desktop front end.
    let target = {
        let mut sched = sched.lock().unwrap_or_else(|e| e.into_inner());
        // Guest-work counters for the frame timing split:
        // the delta since the last run is that run's work.
        // One host guard for both reads: a second guard
        // temporary would deadlock on the same mutex.
        let (import_classes, import_class_us, gxm_subs, gxm_sub_us, import_census) = {
            let host = sched.host();
            let (classes, class_us, subs, sub_us) = host.import_class_stats();
            (classes, class_us, subs, sub_us, host.import_census())
        };
        let jit = sched.guest_stats();
        frame_timing::record_guest_counters(
            sched.rounds_total(),
            sched.imports_total(),
            sched.arm_report(),
            import_classes,
            import_class_us,
            jit,
            gxm_subs,
            gxm_sub_us,
        );
        // The retired census window for the same previous run the
        // counters above just differenced.
        frame_timing::record_import_census(import_census);
        frame_timing::record_census(sched.census_take());
        sched.frames() + 1
    };
    let (paused, stop_requested) = {
        let state = lock_bridge();
        (state.paused.clone(), state.stop_requested.clone())
    };
    // The guest runs without the bridge lock, in round chunks: the lock
    // frees between chunks, and the call returns on the wall-clock budget.
    let (report, exec) = {
        let started = Instant::now();
        let mut remaining = max_rounds.max(0) as u64;
        let mut exec: Option<String> = None;
        loop {
            // Pause and stop gates, checked between chunks: a chunk already
            // running finishes first.
            if paused.load(Ordering::Acquire) || stop_requested.load(Ordering::Acquire) {
                break (RunReport::RoundLimit, exec);
            }
            let chunk = remaining.min(RUN_CHUNK_ROUNDS);
            if chunk == 0 {
                break (RunReport::RoundLimit, exec);
            }
            let (chunk_report, chunk_exec, stdout, ime_session, savedata_session) = {
                let mut sched = sched.lock().unwrap_or_else(|e| e.into_inner());
                let chunk_report = sched.run_frames_interruptible(target, chunk, || {
                    paused.load(Ordering::Acquire)
                        || stop_requested.load(Ordering::Acquire)
                        || started.elapsed() >= RUN_CALL_BUDGET
                });
                let chunk_exec = sched.host().state.exec_request.take();
                // Guest prints land in the run log with the rest of the faults.
                let stdout = std::mem::take(&mut sched.host().state.capture.stdout);
                let ime_session = if sched.host().state.ime_dialog.awaiting_answer() {
                    (
                        Some(ImeSessionKind::Dialog),
                        sched.host().state.ime_dialog.session_count(),
                    )
                } else if sched.host().state.ime.is_open() {
                    (
                        Some(ImeSessionKind::Keyboard),
                        sched.host().state.ime.session_count(),
                    )
                } else {
                    (None, 0)
                };
                let savedata = &sched.host().state.savedata_dialog;
                let savedata_session = if savedata.awaiting_answer() {
                    (
                        Some(SaveDataDialogRequest {
                            kind: match savedata.page_kind() {
                                SaveDataDialogPageKind::List => SaveDataDialogKind::List,
                                SaveDataDialogPageKind::Confirm => SaveDataDialogKind::Confirm,
                            },
                            disp_type: savedata.disp_type(),
                            title: savedata.list_title().to_string(),
                            slots: savedata
                                .choices()
                                .iter()
                                .map(|choice| SaveDataSlotRequest {
                                    id: choice.id,
                                    exists: choice.exists,
                                    title: choice.title.clone(),
                                    subtitle: choice.subtitle.clone(),
                                })
                                .collect(),
                        }),
                        savedata.session_count(),
                    )
                } else {
                    (None, 0)
                };
                (
                    chunk_report,
                    chunk_exec,
                    stdout,
                    ime_session,
                    savedata_session,
                )
            };
            logging::write_guest_bytes(&stdout);
            // Kotlin polls this to show the text entry dialog; recording it
            // here keeps that poll off the scheduler lock. The bridge lock
            // makes the epoch check and the publish atomic against shutdown.
            {
                let state = lock_bridge();
                if state.boot_epoch == epoch {
                    input.set_ime_session(ime_session.0, ime_session.1);
                    input.set_savedata_session(savedata_session.0, savedata_session.1);
                }
            }
            if chunk_exec.is_some() {
                exec = chunk_exec;
            }
            if !matches!(chunk_report, RunReport::RoundLimit) {
                break (chunk_report, exec);
            }
            remaining = remaining.saturating_sub(chunk);
            if remaining == 0 || started.elapsed() >= RUN_CALL_BUDGET {
                break (RunReport::RoundLimit, exec);
            }
            if lock_bridge().boot_epoch != epoch {
                set_error(
                    &mut lock_bridge(),
                    "runFrames: scheduler orphaned by shutdown".to_string(),
                );
                return 2;
            }
        }
    };
    {
        let mut state = lock_bridge();
        if state.boot_epoch == epoch {
            let running = matches!(report, RunReport::RoundLimit)
                && !paused.load(Ordering::Acquire)
                && !stop_requested.load(Ordering::Acquire);
            let sched = sched.lock().unwrap_or_else(|e| e.into_inner());
            note_flip_progress(&mut state, &sched, epoch, running);
        }
    }
    let load_exec = {
        let mut state = lock_bridge();
        // Orphaned scheduler; drop without touching state.
        if state.boot_epoch != epoch {
            set_error(
                &mut state,
                "runFrames: scheduler orphaned by shutdown".to_string(),
            );
            return 2;
        }
        // Error and deadlock reports win over an exec request.
        match report {
            RunReport::Error(message) => {
                set_error(&mut state, format!("guest error: {message}"));
                stop_stamp_worker(&mut state);
                let mut guard = sched.lock().unwrap_or_else(|e| e.into_inner());
                flush_save(&mut state.save, &mut guard, true);
                emit_fault_summary(&mut state, &guard);
                return 2;
            }
            RunReport::Deadlock(threads) => {
                set_error(&mut state, format!("guest deadlock: {threads:?}"));
                stop_stamp_worker(&mut state);
                let mut guard = sched.lock().unwrap_or_else(|e| e.into_inner());
                flush_save(&mut state.save, &mut guard, true);
                emit_fault_summary(&mut state, &guard);
                return 3;
            }
            _ => {}
        }
        let Some(path) = exec else {
            // Periodic flush during play; forced when the guest ends.
            let (code, force) = match report {
                RunReport::FramesReached(_) => {
                    clear_error(&mut state);
                    (0, false)
                }
                RunReport::Finished(code) => {
                    tracing::info!(target: "vitars::android", "guest finished (exit {code})");
                    clear_error(&mut state);
                    (1, true)
                }
                RunReport::RoundLimit => (4, false),
                RunReport::Error(_) | RunReport::Deadlock(_) => unreachable!(),
            };
            if code == 1 {
                stop_stamp_worker(&mut state);
            }
            let mut guard = sched.lock().unwrap_or_else(|e| e.into_inner());
            flush_save(&mut state.save, &mut guard, force);
            if code == 1 {
                emit_fault_summary(&mut state, &guard);
            }
            return code;
        };
        // The title exec'd into another executable: flush saves, drop the
        // old scheduler and boot the new title in place. The old
        // title's stamp prover stops first, so its attach flag
        // cannot queue the new title's scenes to the old worker.
        stop_stamp_worker(&mut state);
        if let Some(old) = state.sched.take() {
            {
                let mut guard = old.lock().unwrap_or_else(|e| e.into_inner());
                flush_save(&mut state.save, &mut guard, true);
            }
            // The present job and its writebacks belong to the old
            // guest: drain them before the new title boots.
            drain_pipe_finish(&mut state, &old);
        }
        let game_dir = state.game_dir.clone();
        let save_root = state.save_root.clone();
        let files_dir = state.files_dir.clone();
        let input = state.input.clone();
        input.clear();
        let audio_ring = state.audio_ring.clone();
        audio_ring.clear();
        let renderer = state.renderer.clone();
        state.booting.store(true, Ordering::Release);
        state.summary_emitted = false;
        reset_stall(&mut state);
        Some((
            path, game_dir, save_root, files_dir, input, audio_ring, renderer,
        ))
    };
    let Some((path, game_dir, save_root, files_dir, input, audio_ring, renderer)) =
        load_exec
    else {
        set_error(
            &mut lock_bridge(),
            "runFrames: LoadExec state lost".to_string(),
        );
        return 2;
    };
    let _booting = ClearBootingOnDrop(lock_bridge().booting.clone());
    // The new title's settings first: the scheduler reads SMP (and
    // the hook its knobs) when it is built, so applying them after
    // the boot would run this title on the previous title's choice.
    let content = boot_content(&files_dir, &game_dir);
    let global = std::fs::read_to_string(format!("{files_dir}/settings.json"))
        .ok()
        .and_then(|text| serde_json::from_str::<serde_json::Value>(&text).ok())
        .filter(|v| v.is_object())
        .unwrap_or_else(|| serde_json::Value::Object(serde_json::Map::new()));
    let patch = title_settings_patch(&files_dir, &content.title_id);
    let settings = effective(&global, patch.as_ref());
    apply_run_knobs(&settings);
    tracing::info!(
        target: "vitars::android",
        "sceAppMgrLoadExec settings smp {}",
        settings.smp
    );
    // Boot without the bridge lock, so input, pause, shutdown and
    // Diagnostics are not blocked on it.
    let mut next = match boot_retail_exec_content(
        &game_dir,
        Box::new(AndroidWorld::new(input)),
        QUANTUM_FUEL,
        Some(&path),
        Some(&content),
    ) {
        Ok(next) => next,
        Err(message) => {
            set_error(
                &mut lock_bridge(),
                format!("sceAppMgrLoadExec({path}): {message}"),
            );
            return 2;
        }
    };
    next.host().state.audio = Box::new(JniAudioSink::new(audio_ring));
    install_completion_hook(&mut next, renderer);
    // Fresh title and save store for the new executable.
    let sfo = std::fs::read(format!("{game_dir}/sce_sys/param.sfo"))
        .or_else(|_| std::fs::read(format!("{game_dir}/files/sce_sys/param.sfo")))
        .ok();
    let (title, _from_sfo) = SaveStore::title_for(&game_dir, sfo.as_deref());
    let mut save = SaveStore::new(std::path::Path::new(&save_root), &title);
    match save.restore(&mut next.host().state) {
        Ok(report) => {
            if let Some(report) = report {
                tracing::info!(target: "vitars::android", "save restored for {title}: {report}");
            }
        }
        Err(message) => {
            set_error(
                &mut lock_bridge(),
                format!("save restore for {title}: {message}"),
            );
            return 2;
        }
    }
    apply_signature_policy(&mut next);
    let scaling = match settings.scaling {
        vitars_frontend::settings::Scaling::Integer => gfx::Scaling::Integer,
        vitars_frontend::settings::Scaling::Stretch => gfx::Scaling::Stretch,
        vitars_frontend::settings::Scaling::Fit => gfx::Scaling::Fit,
    };
    let mut state = lock_bridge();
    if state.boot_epoch != epoch {
        set_error(
            &mut state,
            "sceAppMgrLoadExec: shutdown during reboot".to_string(),
        );
        return 2;
    }
    if state.sched.is_some() {
        set_error(
            &mut state,
            "sceAppMgrLoadExec: a title started while rebooting".to_string(),
        );
        return 2;
    }
    state.save = Some(save);
    state.stamp_worker = spawn_stamp_prover(&next);
    state.geometry_worker = spawn_geometry_worker(&next);
    state.sched = Some(Arc::new(Mutex::new(next)));
    state.scaling = scaling;
    tracing::info!(target: "vitars::android", "sceAppMgrLoadExec booted {path}");
    0
}

/// Present the newest guest frame to `surface` at `width` x `height`.
///
/// # Safety
///
/// Called by the JVM through JNI with valid arguments: `env` is the JNI
/// environment of the calling thread, and every object argument is a valid
/// reference of its declared type.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_org_vitars_android_NativeBridge_nativePresent(
    env: EnvUnowned,
    _class: JClass,
    surface: JObject,
    width: jint,
    height: jint,
) -> jboolean {
    guard("nativePresent", jboolean::from(false), move || {
        native_present(env, surface, width, height)
    })
}

/// One frame taken from the capture for a present.
struct TakenFrame {
    scenes: Vec<Scene>,
    presents: Vec<u32>,
    display: (u32, u32),
    cpu_frame: Option<vitars_core::capture::DisplayFrame>,
    flipped: bool,
}

/// Take one frame's scenes, presents and CPU frame. Pipelined, the
/// oldest flip only, so a frame is never merged with the next;
/// synchronous, through the last flip, catching a backlog up in
/// one present as before. Either way every present the capture
/// holds goes with the taken scenes: pipelined there is exactly
/// one untaken flip, so they are that frame's, and synchronous
/// they belong to the merged frames or earlier ones.
fn take_frame(
    sched: &Arc<Mutex<ThreadedScheduler<VitaEnv>>>,
    retained_cpu: Option<vitars_core::capture::DisplayFrame>,
    gfx_existed: bool,
    oldest_only: bool,
) -> TakenFrame {
    let sched = sched.lock().unwrap_or_else(|e| e.into_inner());
    // A queued flip job must land before its frame is
    // taken: wait for the geometry worker (and the stamp
    // prover) and apply, guest stopped, before any scene
    // leaves the capture. The overlap already happened -
    // the guest recorded beside the read - so this wait
    // is only for whatever the worker had not finished.
    if vitars_core::host_calls::geometry_worker_attached() {
        let handle = sched.host().async_resolve_handle();
        let wait_started = Instant::now();
        handle.wait_geometry_applied();
        handle.note_geometry_present_wait(wait_started.elapsed().as_micros() as u64);
        let (mut mem, base) = sched.resolver_memory();
        sched.host().apply_posted_resolve(&mut mem, base);
    }
    let mut host = sched.host();
    let display = host.state.display_size();
    // Present only a completed frame. The run slice returns on its
    // wall-clock budget mid-frame; taking every scene then split one
    // guest frame across several presents, redrawing its chain each
    // time. Scenes of the frame still being built stay captured
    // until its flip. A CPU display frame is its own present event
    // (a title that never queues a GXM flip still shows), and a new
    // or resized surface re-presents the retained picture once.
    let (scenes, flipped) = if oldest_only {
        // The caller peeked exactly one untaken flip with the guest
        // stopped, so the oldest take is that frame whole.
        (host.state.capture.take_scenes_through_flip(), true)
    } else {
        let completed = host.state.capture.take_completed_frame_scenes();
        let flipped = completed.is_some();
        (completed.unwrap_or_default(), flipped)
    };
    // Bound retained presents: a scene-less title must not grow this
    // without limit while waiting for scenes that may never come.
    if scenes.is_empty() {
        bound_presents(&mut host.state.capture.presents);
    }
    let presents = if scenes.is_empty() {
        Vec::new()
    } else {
        let presents = host.state.capture.presents.clone();
        host.state.capture.presents.clear();
        presents
    };
    let cpu_frame = host.state.capture.take_display_frame();
    // A rebuilt Gfx has no retained picture; refill it from the bridge
    // copy so a static CPU frame survives device/surface rebuilds.
    let cpu_frame = match cpu_frame {
        Some(frame) => Some(frame),
        None if scenes.is_empty() && !gfx_existed => retained_cpu,
        None => None,
    };
    TakenFrame {
        scenes,
        presents,
        display,
        cpu_frame,
        flipped,
    }
}

/// Bound the capture's presents list to its newest entries. The
/// take bounds it where scenes are empty, and the present peek
/// bounds it before deciding mid-frame: a title presenting
/// buffers without flipping would otherwise grow it without
/// limit behind mid-frame slices that never take a frame.
fn bound_presents(presents: &mut Vec<u32>) {
    if presents.len() > 4096 {
        let excess = presents.len() - 4096;
        presents.drain(..excess);
    }
}

fn panic_reason(payload: &Box<dyn std::any::Any + Send>) -> String {
    payload
        .downcast_ref::<&str>()
        .map(|s| (*s).to_string())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "unknown panic".to_string())
}

/// Store the pipe and its meta back, unless shutdown or a new boot
/// claimed the epoch meanwhile: then the caller drains and
/// releases it instead of parking a dead title's backend.
fn store_pipe(
    pipe: PresentPipe<Returned>,
    meta: Option<PipeMeta>,
    epoch: u64,
) -> Result<(), PresentPipe<Returned>> {
    let mut state = lock_bridge();
    if state.boot_epoch == epoch {
        state.pipe = pipe;
        state.pipe_meta = meta;
        Ok(())
    } else {
        Err(pipe)
    }
}

/// Drain and release a pipe whose title is gone, logging how its
/// last job ended. The empty pipe comes back, worker and all.
fn release_pipe(mut pipe: PresentPipe<Returned>) -> PresentPipe<Returned> {
    if let Some(joined) = pipe.join() {
        match joined.state {
            Ok(mut ret) => {
                log_job_outcome(ret.outcome.take());
                if let Some(gfx) = ret.gfx.as_mut() {
                    gfx.release();
                }
            }
            Err(why) => tracing::warn!(
                target: "vitars::android",
                "present job lost at release ({why})"
            ),
        }
    }
    if let Some(ret) = pipe.take_idle()
        && let Some(mut gfx) = ret.gfx
    {
        gfx.release();
    }
    pipe
}

/// Drain the pipe at a title change that keeps the backend
/// (LoadExec): join the job and land its held and owed writebacks
/// in the old guest before the new one boots. The bridge lock is
/// held; the job never takes it.
fn drain_pipe_finish(
    state: &mut BridgeState,
    sched: &Arc<Mutex<ThreadedScheduler<VitaEnv>>>,
) {
    let mut pipe = std::mem::take(&mut state.pipe);
    match drain_pipe(&mut pipe) {
        Drained::Ready {
            gfx: Some(mut gfx),
            fallback_why,
        } => {
            if let Some(why) = fallback_why {
                tracing::warn!(
                    target: "vitars::android",
                    "pipelined present failed before LoadExec ({why}); \
                     its picture skipped"
                );
            }
            let mut read_guest = |addr, len| {
                sched
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .read_guest(addr, len)
            };
            let mut write_guest = |addr, bytes: &[u8]| {
                sched
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .write_guest(addr, bytes)
            };
            if let Err(why) = gfx.finish_held_result(&mut read_guest, &mut write_guest) {
                tracing::warn!(
                    target: "vitars::android",
                    "held chain finish failed before LoadExec ({why})"
                );
            }
            pipe.put_idle(Returned {
                gfx: Some(gfx),
                outcome: None,
            });
        }
        Drained::Ready { gfx: None, .. } => {
            state.pipe_meta = None;
        }
        Drained::Lost(why) => {
            tracing::warn!(
                target: "vitars::android",
                "pipelined present panicked before LoadExec ({why}); \
                 dropping GPU state for rebuild"
            );
            state.pipe_meta = None;
            if let Ok(mut renderer) = state.renderer.lock() {
                *renderer = None;
            }
        }
    }
    state.pipe = pipe;
}

fn log_job_outcome(outcome: Option<JobOutcome>) {
    match outcome {
        Some(JobOutcome::Failed(why)) => tracing::warn!(
            target: "vitars::android",
            "pipelined present failed ({why}); its picture skipped"
        ),
        Some(JobOutcome::Panicked(why)) => tracing::warn!(
            target: "vitars::android",
            "pipelined present panicked ({why}); its picture skipped"
        ),
        _ => {}
    }
}

/// Drain the pipe for a synchronous present: join the job, note
/// the join, and hand the backend back with the fallback a failed
/// job asks for. A panicked job loses the backend.
enum Drained {
    Ready {
        gfx: Option<Gfx>,
        fallback_why: Option<String>,
    },
    Lost(String),
}

fn drain_pipe(pipe: &mut PresentPipe<Returned>) -> Drained {
    let Some(joined) = pipe.join() else {
        let gfx = pipe.take_idle().and_then(|ret| ret.gfx);
        return Drained::Ready {
            gfx,
            fallback_why: None,
        };
    };
    let mut ret = match joined.state {
        Ok(ret) => ret,
        Err(why) => return Drained::Lost(why),
    };
    if let Some(gfx) = ret.gfx.as_mut() {
        gfx.note_pipeline_join(joined.timing.overlapped, joined.timing.wait);
    }
    match ret.outcome.take() {
        Some(JobOutcome::Failed(why)) => {
            log_job_outcome(Some(JobOutcome::Failed(why.clone())));
            Drained::Ready {
                gfx: ret.gfx,
                fallback_why: Some(why),
            }
        }
        Some(JobOutcome::Panicked(why)) => Drained::Lost(why),
        _ => Drained::Ready {
            gfx: ret.gfx,
            fallback_why: None,
        },
    }
}

/// Bookkeep the bridge CPU picture for a taken frame, as the
/// synchronous present always did before presenting.
fn note_taken_picture(taken: &TakenFrame, epoch: u64) {
    let mut state = lock_bridge();
    if state.boot_epoch == epoch {
        if let Some(frame) = &taken.cpu_frame {
            state.last_cpu_frame = Some(frame.clone());
        } else if !taken.scenes.is_empty() {
            state.last_cpu_frame = None;
        }
    }
}

/// Present a taken frame synchronously and park the backend idle:
/// the tail every synchronous path shares, including the fallback
/// a failed pipelined job surfaces into. `fallback_why` presents
/// through wgpu instead of Vulkan and stays the recorded error
/// even when the fallback picture lands, so the skipped frame is
/// named.
#[allow(clippy::too_many_arguments)]
fn sync_present_tail(
    pipe: PresentPipe<Returned>,
    mut gfx: Gfx,
    taken: TakenFrame,
    fallback_why: Option<String>,
    sched: &Arc<Mutex<ThreadedScheduler<VitaEnv>>>,
    renderer: &Arc<Mutex<Option<vitars_native::GeneralRenderer>>>,
    scaling: gfx::Scaling,
    epoch: u64,
    width: u32,
    height: u32,
) -> jboolean {
    let fresh = !taken.scenes.is_empty();
    let TakenFrame {
        scenes,
        presents,
        display,
        cpu_frame,
        ..
    } = taken;
    // A panic inside the GPU stack (a descriptor-pool error wgpu-hal cannot
    // represent, say) must not unwind through here leaving a half-used device
    // and a renderer bound to it: contain it, drop both, and let the next
    // present rebuild from the surface.
    let presented = catch_unwind(AssertUnwindSafe(|| {
        let mut read_guest = |addr, len| {
            sched
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .read_guest(addr, len)
        };
        let mut write_guest = |addr, bytes: &[u8]| {
            sched
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .write_guest(addr, bytes)
        };
        match &fallback_why {
            Some(why) => gfx.fall_back_present(
                why.clone(),
                &scenes,
                &presents,
                display,
                fresh,
                cpu_frame,
                &mut read_guest,
                &mut write_guest,
            ),
            None => gfx.present(
                &scenes,
                &presents,
                display,
                fresh,
                cpu_frame,
                read_guest,
                write_guest,
            ),
        }
    }));
    let ok = match presented {
        Ok(ok) => ok,
        Err(payload) => {
            let reason = panic_reason(&payload);
            tracing::error!(
                target: "vitars::android",
                "present panicked ({reason}); dropping GPU state for rebuild"
            );
            drop(gfx);
            if store_pipe(pipe, None, epoch).is_ok() {
                *renderer.lock().unwrap_or_else(|e| e.into_inner()) = None;
                set_error(
                    &mut lock_bridge(),
                    format!("present panicked: {reason}"),
                );
            }
            return jboolean::from(false);
        }
    };
    let pending = gfx.take_pending_error();
    if !ok && gfx.is_lost() {
        // A lost device never recovers: retaining this Gfx would fail every
        // later present the same way. Drop it (and the renderer bound to its
        // device) so the next present builds a fresh one.
        drop(gfx);
        if store_pipe(pipe, None, epoch).is_ok() {
            *renderer.lock().unwrap_or_else(|e| e.into_inner()) = None;
            set_error(
                &mut lock_bridge(),
                pending.unwrap_or_else(|| "present: GPU device lost".to_string()),
            );
        }
        return jboolean::from(false);
    }
    let meta = PipeMeta::of(&gfx, width, height, epoch);
    let mut pipe = pipe;
    pipe.put_idle(Returned {
        gfx: Some(gfx),
        outcome: None,
    });
    if let Err(pipe) = store_pipe(pipe, Some(meta), epoch) {
        let _ = release_pipe(pipe);
        return jboolean::from(ok);
    }
    let mut state = lock_bridge();
    if ok {
        state.presented_scaling = Some(scaling);
    }
    if let Some(message) = pending {
        set_error(&mut state, message);
    } else if let Some(why) = fallback_why {
        set_error(
            &mut state,
            format!("pipelined present failed ({why}); its picture skipped"),
        );
    } else if ok {
        clear_error(&mut state);
    } else {
        set_error(&mut state, "present: frame not presented".to_string());
    }
    jboolean::from(ok)
}

/// Why a pipeline head aborted into the synchronous path.
enum HeadAbort {
    /// Present the taken frame through wgpu: the previous job
    /// failed - its held finish included - or the backend is
    /// broken.
    Fallback { taken: TakenFrame, why: String },
    /// Present the taken frame synchronously on Vulkan: it turned
    /// out retained (a flip whose scenes are still pending).
    Sync { taken: TakenFrame },
    /// The job panicked and took the backend with it.
    Panicked(String),
}

/// The head's serial preparation, guest stopped: note the join,
/// land the owed writebacks, take the frame and fingerprint its
/// writeback baselines. The held chain is not finished here -
/// the job finishes it at its start, overlapped with the guest
/// frame this head releases, so its fence drain leaves the
/// serial head. Timed by the caller as `head`: this work never
/// overlaps the guest, so the frame timing charges it
/// separately from the job it enqueues.
fn prepare_head(
    ret: &mut Returned,
    join: Option<JoinTiming>,
    sched: &Arc<Mutex<ThreadedScheduler<VitaEnv>>>,
) -> HeadStep<(TakenFrame, gfx::HeldWritebacks), HeadAbort> {
    if let (Some(gfx), Some(join)) = (ret.gfx.as_mut(), join) {
        gfx.note_pipeline_join(join.overlapped, join.wait);
    }
    let Some(gfx) = ret.gfx.as_mut() else {
        let why = match ret.outcome.take() {
            Some(JobOutcome::Panicked(why)) => why,
            _ => "present job lost its GPU state".to_string(),
        };
        return HeadStep::Abort(HeadAbort::Panicked(why));
    };
    let outcome = ret.outcome.take();
    let taken = take_frame(sched, None, true, true);
    let mut read_guest = |addr, len| {
        sched
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .read_guest(addr, len)
    };
    let mut write_guest = |addr, bytes: &[u8]| {
        sched
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .write_guest(addr, bytes)
    };
    // Owed writebacks land first, even when the job that
    // stashed them failed its picture; the held chain stays
    // held for the next job to finish at its start. Landing
    // refreshes the held chain's baselines where a landing
    // covers their rows, so its own writeback is not dropped at
    // the head after for our landing under it.
    let landed = gfx.land_owed_result(&mut read_guest, &mut write_guest);
    if let Some(JobOutcome::Failed(why)) = outcome {
        if let Err(land_why) = landed {
            tracing::warn!(
                target: "vitars::android",
                "owed writeback landing failed after a failed \
                 pipelined present ({land_why})"
            );
        }
        log_job_outcome(Some(JobOutcome::Failed(why.clone())));
        return HeadStep::Abort(HeadAbort::Fallback { taken, why });
    }
    if let Err(why) = landed {
        return HeadStep::Abort(HeadAbort::Fallback { taken, why });
    }
    if let Some(why) = gfx.pipe_broken() {
        return HeadStep::Abort(HeadAbort::Fallback { taken, why });
    }
    if taken.scenes.is_empty() {
        return HeadStep::Abort(HeadAbort::Sync { taken });
    }
    // Baselines fingerprint before the guest resumes, after
    // the owed writebacks landed. The held chain's pixels
    // have not landed yet - they land at the next head,
    // refreshing this plan's baselines where it covers them
    // there - so a same-address probe keeps landing frame
    // after frame instead of dropping its own predecessor.
    let plans = gfx.plan_held_writebacks(&taken.scenes, &mut read_guest);
    gfx.note_pipeline_enqueue();
    HeadStep::Enqueue((taken, plans))
}

/// One pipelined present head, guest stopped: join the previous
/// job, land its owed writebacks, fingerprint this frame's
/// writeback baselines, enqueue the job and return so the guest
/// resumes while it finishes the held chain, builds, records,
/// submits and presents.
#[allow(clippy::too_many_arguments)]
fn present_pipelined_head(
    mut pipe: PresentPipe<Returned>,
    meta: PipeMeta,
    sched: &Arc<Mutex<ThreadedScheduler<VitaEnv>>>,
    renderer: &Arc<Mutex<Option<vitars_native::GeneralRenderer>>>,
    scaling: gfx::Scaling,
    epoch: u64,
    width: u32,
    height: u32,
) -> jboolean {
    let prepare_sched = sched.clone();
    // A panic in preparation (the owed landing, the take) loses
    // the backend with the state; contain it here so the meta
    // clears and the next present rebuilds, as a job panic does.
    let result = catch_unwind(AssertUnwindSafe(|| {
        pipe.head(
            |ret: &mut Returned, join| {
                // The serial head, timed whole and noted on the
                // backend before it leaves: join-wait is separate,
                // noted inside from the join itself.
                let head_started = Instant::now();
                let step = prepare_head(ret, join, &prepare_sched);
                if let Some(gfx) = ret.gfx.as_mut() {
                    gfx.note_pipeline_head(head_started.elapsed());
                }
                step
        },
        |mut ret, (taken, plans)| {
            let mut gfx = ret.gfx.take().expect("head checked the backend");
            let TakenFrame {
                scenes,
                presents: _presents,
                display,
                ..
            } = taken;
            let presented = catch_unwind(AssertUnwindSafe(|| {
                gfx.present_pipelined(&scenes, display, plans)
            }));
            ret.outcome = Some(match presented {
                Ok(Ok(_)) => {
                    ret.gfx = Some(gfx);
                    JobOutcome::Presented
                }
                Ok(Err(why)) => {
                    ret.gfx = Some(gfx);
                    JobOutcome::Failed(why)
                }
                Err(payload) => JobOutcome::Panicked(panic_reason(&payload)),
            });
            ret
        },
        )
    }));
    let result = match result {
        Ok(result) => result,
        Err(payload) => {
            let why = panic_reason(&payload);
            tracing::error!(
                target: "vitars::android",
                "present head panicked ({why}); dropping GPU state for rebuild"
            );
            if store_pipe(pipe, None, epoch).is_ok() {
                *renderer.lock().unwrap_or_else(|e| e.into_inner()) = None;
                set_error(
                    &mut lock_bridge(),
                    format!("present panicked: {why}"),
                );
            }
            return jboolean::from(false);
        }
    };
    match result {
        HeadResult::Enqueued => {
            // Enqueued counts as presented for the shell's frame
            // counter and the scaling record; the picture lands
            // while the guest builds the next frame.
            {
                let mut state = lock_bridge();
                if state.boot_epoch == epoch {
                    state.last_cpu_frame = None;
                    state.presented_scaling = Some(scaling);
                    clear_error(&mut state);
                }
            }
            if let Err(pipe) = store_pipe(pipe, Some(meta), epoch) {
                let _ = release_pipe(pipe);
            }
            jboolean::from(true)
        }
        HeadResult::Aborted { state, abort } => match abort {
            HeadAbort::Panicked(why) => {
                tracing::error!(
                    target: "vitars::android",
                    "pipelined present panicked ({why}); dropping GPU state for rebuild"
                );
                drop(state);
                if store_pipe(pipe, None, epoch).is_ok() {
                    *renderer.lock().unwrap_or_else(|e| e.into_inner()) = None;
                    set_error(
                        &mut lock_bridge(),
                        format!("present panicked: {why}"),
                    );
                }
                jboolean::from(false)
            }
            HeadAbort::Fallback { taken, why } => {
                let mut gfx = state.gfx.expect("fallback keeps the backend");
                gfx.resize(width, height);
                gfx.set_scaling(scaling);
                note_taken_picture(&taken, epoch);
                sync_present_tail(
                    pipe,
                    gfx,
                    taken,
                    Some(why),
                    sched,
                    renderer,
                    scaling,
                    epoch,
                    width,
                    height,
                )
            }
            HeadAbort::Sync { taken } => {
                let mut gfx = state.gfx.expect("sync keeps the backend");
                gfx.resize(width, height);
                gfx.set_scaling(scaling);
                note_taken_picture(&taken, epoch);
                sync_present_tail(
                    pipe,
                    gfx,
                    taken,
                    None,
                    sched,
                    renderer,
                    scaling,
                    epoch,
                    width,
                    height,
                )
            }
        },
        HeadResult::NoWorker { mut state, join } => {
            // No worker could spawn and preparation never ran:
            // the exact synchronous present, taken now, with the
            // previous job's outcome deciding the fallback as a
            // drain would. Nothing was enqueued or stashed.
            if let (Some(gfx), Some(join)) = (state.gfx.as_mut(), join) {
                gfx.note_pipeline_join(join.overlapped, join.wait);
            }
            let fallback_why = match state.outcome.take() {
                Some(JobOutcome::Failed(why)) => {
                    log_job_outcome(Some(JobOutcome::Failed(why.clone())));
                    Some(why)
                }
                Some(JobOutcome::Panicked(why)) => {
                    tracing::error!(
                        target: "vitars::android",
                        "pipelined present panicked ({why}); dropping GPU state for rebuild"
                    );
                    drop(state);
                    if store_pipe(pipe, None, epoch).is_ok() {
                        *renderer.lock().unwrap_or_else(|e| e.into_inner()) = None;
                        set_error(&mut lock_bridge(), format!("present panicked: {why}"));
                    }
                    return jboolean::from(false);
                }
                _ => None,
            };
            let Some(mut gfx) = state.gfx else {
                tracing::error!(
                    target: "vitars::android",
                    "pipelined present lost its GPU state; rebuilding next present"
                );
                if store_pipe(pipe, None, epoch).is_ok() {
                    *renderer.lock().unwrap_or_else(|e| e.into_inner()) = None;
                    set_error(
                        &mut lock_bridge(),
                        "present panicked: present job lost its GPU state".to_string(),
                    );
                }
                return jboolean::from(false);
            };
            gfx.resize(width, height);
            gfx.set_scaling(scaling);
            let taken = take_frame(sched, None, true, false);
            note_taken_picture(&taken, epoch);
            sync_present_tail(
                pipe,
                gfx,
                taken,
                fallback_why,
                sched,
                renderer,
                scaling,
                epoch,
                width,
                height,
            )
        }
        HeadResult::Lost { why } => {
            tracing::error!(
                target: "vitars::android",
                "pipelined present lost its GPU state ({why}); rebuilding next present"
            );
            if store_pipe(pipe, None, epoch).is_ok() {
                *renderer.lock().unwrap_or_else(|e| e.into_inner()) = None;
                set_error(
                    &mut lock_bridge(),
                    format!("present panicked: {why}"),
                );
            }
            jboolean::from(false)
        }
    }
}

fn native_present(mut env: EnvUnowned, surface: JObject, width: jint, height: jint) -> jboolean {
    let (sched, renderer, scaling, epoch, meta, presented_scaling, cache_dir) = {
        let mut state = lock_bridge();
        match state.sched.clone() {
            Some(sched) => (
                sched,
                state.renderer.clone(),
                state.scaling,
                state.boot_epoch,
                state.pipe_meta.clone(),
                state.presented_scaling,
                std::path::PathBuf::from(state.cache_dir.clone()),
            ),
            None => {
                set_error(&mut state, "present: no title running".to_string());
                return jboolean::from(false);
            }
        }
    };
    // Surface before scenes.
    let env_raw = match env
        .with_env(|env| {
            let raw = env.get_raw();
            clear_pending(env);
            Ok::<_, jni::errors::Error>(raw)
        })
        .into_outcome()
    {
        Outcome::Ok(raw) => raw as *mut c_void,
        _ => std::ptr::null_mut(),
    };
    let surface_raw = surface.as_raw() as *mut c_void;
    let window = gfx::native_window_from_surface(env_raw, surface_raw);
    if window.is_null() {
        set_error(
            &mut lock_bridge(),
            "present: no native window for the surface".to_string(),
        );
        return jboolean::from(false);
    }
    let (width, height) = (width.max(1) as u32, height.max(1) as u32);
    // Peek the flip state with the guest stopped: the path decision
    // must not take scenes, and a mid-frame slice must not join a
    // job in flight.
    let (flips, oldest_scenes, cpu_ready) = {
        let sched = sched.lock().unwrap_or_else(|e| e.into_inner());
        let mut host = sched.host();
        bound_presents(&mut host.state.capture.presents);
        let capture = &host.state.capture;
        (
            capture.untaken_flips(),
            capture.oldest_flip_scenes().unwrap_or(0),
            capture.display_frame_ready(),
        )
    };
    let meta_matches = meta
        .as_ref()
        .is_some_and(|meta| meta.epoch == epoch && meta.window == window as usize);
    let resized = meta
        .as_ref()
        .is_some_and(|meta| meta.width != width || meta.height != height);
    let mode = present_mode(
        present_pipeline_enabled(),
        meta_matches,
        meta.as_ref().is_some_and(|meta| meta.vulkan),
        resized,
        presented_scaling != Some(scaling),
        flips,
        oldest_scenes,
        cpu_ready,
    );
    if mode == PresentMode::MidFrame {
        // Mid-frame slice: nothing new reached the panel, and the
        // retained picture is already on it. Report success so the
        // shell loops straight back into the guest instead of paying
        // a present (and a frame-timing charge) for half a frame.
        // A job in flight keeps presenting the last frame meanwhile.
        gfx::release_window(window);
        let mut state = lock_bridge();
        if state.boot_epoch == epoch {
            clear_error(&mut state);
        }
        return jboolean::from(true);
    }
    // GPU state out from under the bridge lock; GPU work runs without it.
    let (mut pipe, retained_cpu) = {
        let mut state = lock_bridge();
        (
            std::mem::take(&mut state.pipe),
            state.last_cpu_frame.clone(),
        )
    };
    if mode == PresentMode::Pipeline {
        // The backend owns its window reference; this call's is new.
        gfx::release_window(window);
        let meta = meta.expect("pipeline mode matched the meta");
        return present_pipelined_head(
            pipe, meta, &sched, &renderer, scaling, epoch, width, height,
        );
    }
    // Synchronous: drain any job first, so its picture, held chain
    // and owed writebacks settle before this present touches the
    // backend or the guest.
    let (taken_gfx, fallback_why) = match drain_pipe(&mut pipe) {
        Drained::Ready { gfx, fallback_why } => (gfx, fallback_why),
        Drained::Lost(why) => {
            gfx::release_window(window);
            tracing::error!(
                target: "vitars::android",
                "pipelined present panicked ({why}); dropping GPU state for rebuild"
            );
            if store_pipe(pipe, None, epoch).is_ok() {
                *renderer.lock().unwrap_or_else(|e| e.into_inner()) = None;
                set_error(
                    &mut lock_bridge(),
                    format!("present panicked: {why}"),
                );
            }
            return jboolean::from(false);
        }
    };
    let gfx_existed = taken_gfx.as_ref().is_some_and(|g| g.window() == window);
    let mut gfx = match taken_gfx {
        Some(gfx) if gfx.window() == window => {
            gfx::release_window(window);
            gfx
        }
        Some(mut old) => {
            // Same title, new window: finish any held chain
            // with guest access at hand so its writebacks
            // land instead of dropping at release.
            old.finish_held(
                &mut |addr, len| {
                    sched
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .read_guest(addr, len)
                },
                &mut |addr, bytes| {
                    sched
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .write_guest(addr, bytes)
                },
            );
            old.release();
            match Gfx::from_window(window, width, height, renderer.clone(), &cache_dir) {
                Ok(gfx) => gfx,
                Err(message) => {
                    let _ = store_pipe(pipe, None, epoch);
                    set_error(&mut lock_bridge(), format!("present: {message}"));
                    return jboolean::from(false);
                }
            }
        }
        None => match Gfx::from_window(window, width, height, renderer.clone(), &cache_dir) {
            Ok(gfx) => gfx,
            Err(message) => {
                let _ = store_pipe(pipe, None, epoch);
                set_error(&mut lock_bridge(), format!("present: {message}"));
                return jboolean::from(false);
            }
        },
    };
    let resized = gfx.resize(width, height);
    gfx.set_scaling(scaling);
    let scaling_changed = presented_scaling != Some(scaling);
    let taken = take_frame(&sched, retained_cpu, gfx_existed, false);
    if !taken.flipped
        && taken.cpu_frame.is_none()
        && gfx_existed
        && !resized
        && !scaling_changed
        && fallback_why.is_none()
    {
        // Mid-frame slice the peek could not prove (a rebuilt
        // backend, a scaling record from another title): park the
        // backend and report success, as before.
        let meta = PipeMeta::of(&gfx, width, height, epoch);
        pipe.put_idle(Returned {
            gfx: Some(gfx),
            outcome: None,
        });
        if let Err(pipe) = store_pipe(pipe, Some(meta), epoch) {
            let _ = release_pipe(pipe);
        } else {
            clear_error(&mut lock_bridge());
        }
        return jboolean::from(true);
    }
    note_taken_picture(&taken, epoch);
    sync_present_tail(
        pipe,
        gfx,
        taken,
        fallback_why,
        &sched,
        &renderer,
        scaling,
        epoch,
        width,
        height,
    )
}

/// Feed the pad frame Kotlin collected (sticks 0..255, 128 neutral).
///
/// # Safety
///
/// Called by the JVM through JNI with valid arguments: `env` is the JNI
/// environment of the calling thread, and every object argument is a valid
/// reference of its declared type.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_org_vitars_android_NativeBridge_nativeSetCtrl(
    _env: EnvUnowned,
    _class: JClass,
    buttons: jint,
    lx: jint,
    ly: jint,
    rx: jint,
    ry: jint,
) {
    guard("nativeSetCtrl", (), move || {
        native_set_ctrl(buttons, lx, ly, rx, ry)
    })
}

fn native_set_ctrl(buttons: jint, lx: jint, ly: jint, rx: jint, ry: jint) {
    let state = lock_bridge();
    state.input.set_ctrl(
        buttons as u32,
        lx.clamp(0, 255) as u8,
        ly.clamp(0, 255) as u8,
        rx.clamp(0, 255) as u8,
        ry.clamp(0, 255) as u8,
    );
}

/// Feed one touch frame: flat `[id, x, y, force]` quads in panel coordinates.
///
/// # Safety
///
/// Called by the JVM through JNI with valid arguments: `env` is the JNI
/// environment of the calling thread, and every object argument is a valid
/// reference of its declared type.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_org_vitars_android_NativeBridge_nativeSetTouch(
    env: EnvUnowned,
    _class: JClass,
    port: jint,
    points: JIntArray,
) {
    guard("nativeSetTouch", (), move || {
        native_set_touch(env, port, points)
    })
}

fn native_set_touch(mut env: EnvUnowned, port: jint, points: JIntArray) {
    let Some(raw) = read_int_array(&mut env, &points) else {
        set_error(
            &mut lock_bridge(),
            "setTouch: unreadable touch frame".to_string(),
        );
        return;
    };
    if raw.is_empty() {
        let state = lock_bridge();
        state.input.set_touch(
            port.max(0) as usize,
            vitars_core::TouchFrame::default(),
        );
        return;
    }
    let mut frame = vitars_core::TouchFrame::default();
    for quad in raw.chunks_exact(4).take(vitars_core::MAX_TOUCH_POINTS) {
        let i = frame.count as usize;
        frame.points[i] = vitars_core::TouchPoint {
            id: quad[0].clamp(0, 255) as u8,
            force: quad[3].clamp(0, 255) as u8,
            x: quad[1].clamp(0, 65535) as u16,
            y: quad[2].clamp(0, 65535) as u16,
        };
        frame.count += 1;
    }
    let state = lock_bridge();
    state.input.set_touch(port.max(0) as usize, frame);
}

/// Feed one motion sample: acceleration in g, angular velocity in rad/s,
/// orientation quaternion x/y/z/w, all in Vita device axes.
///
/// # Safety
/// Called by the JVM through JNI with valid arguments.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_org_vitars_android_NativeBridge_nativeSetMotion(
    _env: EnvUnowned,
    _class: JClass,
    ax: jni::sys::jfloat,
    ay: jni::sys::jfloat,
    az: jni::sys::jfloat,
    gx: jni::sys::jfloat,
    gy: jni::sys::jfloat,
    gz: jni::sys::jfloat,
    qx: jni::sys::jfloat,
    qy: jni::sys::jfloat,
    qz: jni::sys::jfloat,
    qw: jni::sys::jfloat,
) {
    guard("nativeSetMotion", (), move || {
        lock_bridge().input.set_motion(vitars_core::MotionFrame {
            acceleration: [ax, ay, az],
            angular_velocity: [gx, gy, gz],
            quaternion: [qx, qy, qz, qw],
        });
    })
}


/// Host capture/power/network state from Kotlin.
///
/// # Safety
/// Called by the JVM through JNI with valid arguments.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_org_vitars_android_NativeBridge_nativeSetCaptureAvailability(
    _env: EnvUnowned,
    _class: JClass,
    front: jboolean,
    back: jboolean,
    mic: jboolean,
) {
    guard("nativeSetCaptureAvailability", (), move || {
        lock_bridge()
            .input
            .set_availability(front, back, mic);
    })
}

/// Fill [cameraGen, device, width, height, active, micGen, micFreq, framerate].
///
/// # Safety
/// Called by the JVM through JNI with valid arguments.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_org_vitars_android_NativeBridge_nativePollCaptureRequest(
    mut env: EnvUnowned,
    _class: JClass,
    out: JLongArray,
) {
    guard("nativePollCaptureRequest", (), move || {
        let req = lock_bridge().input.capture_request();
        let _ = env.with_env(|env| {
            let r = out.set_region(env, 0, &req);
            clear_pending(env);
            r
        });
    })
}

/// Push one RGBA8 camera frame for a capture generation.
///
/// # Safety
/// Called by the JVM through JNI with valid arguments.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_org_vitars_android_NativeBridge_nativePushCameraFrame(
    mut env: EnvUnowned,
    _class: JClass,
    device: jint,
    generation: jlong,
    width: jint,
    height: jint,
    rgba: JByteArray,
) {
    guard("nativePushCameraFrame", (), move || {
        let bytes = match env
            .with_env(|env| -> Result<Option<Vec<u8>>, jni::errors::Error> {
                let len = rgba.len(env)?;
                let mut raw = vec![0i8; len];
                rgba.get_region(env, 0, &mut raw)?;
                Ok(Some(raw.iter().map(|b| *b as u8).collect()))
            })
            .into_outcome()
        {
            Outcome::Ok(Some(b)) => b,
            _ => return,
        };
        if !(0..=1).contains(&device) || width <= 0 || height <= 0 {
            return;
        }
        lock_bridge().input.push_camera_frame(
            device as usize,
            generation as u64,
            width as u32,
            height as u32,
            bytes,
        );
    })
}

/// Push microphone PCM16 samples for a capture generation.
///
/// # Safety
/// Called by the JVM through JNI with valid arguments.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_org_vitars_android_NativeBridge_nativePushMic(
    mut env: EnvUnowned,
    _class: JClass,
    generation: jlong,
    samples: JShortArray,
    count: jint,
) {
    guard("nativePushMic", (), move || {
        let data = match env
            .with_env(|env| -> Result<Option<Vec<i16>>, jni::errors::Error> {
                let len = (count.max(0) as usize).min(samples.len(env)?);
                let mut raw = vec![0i16; len];
                samples.get_region(env, 0, &mut raw)?;
                Ok(Some(raw))
            })
            .into_outcome()
        {
            Outcome::Ok(Some(d)) => d,
            _ => return,
        };
        lock_bridge().input.push_mic(generation as u64, &data);
    })
}

/// Report capture state: kind 0 camera / 1 mic, state 0 running,
/// 1 denied, 2 error, 3 stopped, for a capture generation.
///
/// # Safety
/// Called by the JVM through JNI with valid arguments.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_org_vitars_android_NativeBridge_nativeReportCaptureState(
    _env: EnvUnowned,
    _class: JClass,
    kind: jint,
    generation: jlong,
    state: jint,
) {
    guard("nativeReportCaptureState", (), move || {
        if (0..=1).contains(&kind) && (0..=3).contains(&state) {
            lock_bridge()
                .input
                .report_capture_state(kind as u8, generation as u64, state as u8);
        }
    })
}

/// Battery state: percent -1 unknown, temp tenths of a degree.
///
/// # Safety
/// Called by the JVM through JNI with valid arguments.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_org_vitars_android_NativeBridge_nativeSetPower(
    _env: EnvUnowned,
    _class: JClass,
    percent: jint,
    charging: jboolean,
    online: jboolean,
    present: jboolean,
    temp_tenths: jint,
    voltage_mv: jint,
) {
    guard("nativeSetPower", (), move || {
        lock_bridge().input.set_power(vitars_core::HostPower {
            percent: u8::try_from(percent).ok().filter(|p| *p <= 100),
            charging,
            online,
            present,
            temp_c: (temp_tenths != i32::MIN).then(|| temp_tenths as f32 / 10.0),
            voltage_mv: u32::try_from(voltage_mv).ok().filter(|v| *v > 0),
            remain_mah: None,
            full_mah: None,
        });
    })
}

/// Network link state.
///
/// # Safety
/// Called by the JVM through JNI with valid arguments.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_org_vitars_android_NativeBridge_nativeSetNetwork(
    _env: EnvUnowned,
    _class: JClass,
    connected: jboolean,
    wifi: jboolean,
    ip: jint,
) {
    guard("nativeSetNetwork", (), move || {
        lock_bridge().input.set_network(Some(vitars_core::HostNetwork {
            connected,
            wifi,
            ip: ip as u32,
        }));
    })
}

/// Next photo export as [token i64, nameLen, name..., bytes...].
///
/// # Safety
/// Called by the JVM through JNI with valid arguments.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_org_vitars_android_NativeBridge_nativePollPhotoExport<'local>(
    mut env: EnvUnowned<'local>,
    _class: JClass<'local>,
) -> JByteArray<'local> {
    guard("nativePollPhotoExport", JByteArray::null(), move || {
        let Some((token, name, bytes)) = lock_bridge().input.take_photo() else {
            return JByteArray::null();
        };
        let mut name_len = name.len().min(255);
        while name_len > 0 && !name.is_char_boundary(name_len) {
            name_len -= 1;
        }
        let mut payload = Vec::with_capacity(9 + name_len + bytes.len());
        payload.extend_from_slice(&token.to_le_bytes());
        payload.push(name_len as u8);
        payload.extend_from_slice(&name.as_bytes()[..name_len]);
        payload.extend_from_slice(&bytes);
        match env
            .with_env(|env| {
                let r = env.byte_array_from_slice(&payload);
                clear_pending(env);
                r
            })
            .into_outcome()
        {
            Outcome::Ok(array) => array,
            _ => {
                lock_bridge().input.requeue_photo((token, name, bytes));
                JByteArray::null()
            }
        }
    })
}

/// Next screenshot request as [token i64, notification u8, overlayX i32,
/// overlayY i32, titleLen u16, title, gameLen u16, game, commentLen u16,
/// comment, overlay bytes...], all little-endian.
///
/// # Safety
/// Called by the JVM through JNI with valid arguments.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_org_vitars_android_NativeBridge_nativePollScreenshotExport<'local>(
    mut env: EnvUnowned<'local>,
    _class: JClass<'local>,
) -> JByteArray<'local> {
    guard("nativePollScreenshotExport", JByteArray::null(), move || {
        let Some((token, config)) = lock_bridge().input.take_screenshot() else {
            return JByteArray::null();
        };
        let (overlay, overlay_x, overlay_y) = match &config.overlay {
            Some((bytes, x, y)) => (bytes.as_slice(), *x, *y),
            None => (&[][..], 0, 0),
        };
        let mut payload = Vec::with_capacity(64 + overlay.len());
        payload.extend_from_slice(&token.to_le_bytes());
        payload.push(u8::from(config.notification));
        payload.extend_from_slice(&overlay_x.to_le_bytes());
        payload.extend_from_slice(&overlay_y.to_le_bytes());
        for text in [&config.photo_title, &config.game_title, &config.comment] {
            let text = text.as_deref().unwrap_or("");
            let mut len = text.len().min(u16::MAX as usize);
            while len > 0 && !text.is_char_boundary(len) {
                len -= 1;
            }
            payload.extend_from_slice(&(len as u16).to_le_bytes());
            payload.extend_from_slice(&text.as_bytes()[..len]);
        }
        payload.extend_from_slice(overlay);
        match env
            .with_env(|env| {
                let r = env.byte_array_from_slice(&payload);
                clear_pending(env);
                r
            })
            .into_outcome()
        {
            Outcome::Ok(array) => array,
            _ => {
                lock_bridge().input.requeue_screenshot((token, config));
                JByteArray::null()
            }
        }
    })
}

/// Report a tracked photo/screenshot outcome: saved or failed.
///
/// # Safety
/// Called by the JVM through JNI with valid arguments.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_org_vitars_android_NativeBridge_nativeReportCaptureOutcome(
    _env: EnvUnowned,
    _class: JClass,
    token: jlong,
    success: jboolean,
) {
    guard("nativeReportCaptureOutcome", (), move || {
        lock_bridge()
            .input
            .report_capture_outcome(token as u64, success);
    })
}

/// # Safety
/// Called by the JVM through JNI with valid arguments.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_org_vitars_android_NativeBridge_nativeClaimCapture(
    _env: EnvUnowned,
    _class: JClass,
    token: jlong,
) -> jboolean {
    guard("nativeClaimCapture", jboolean::from(false), move || {
        jboolean::from(lock_bridge().input.claim_capture(token as u64))
    })
}

/// # Safety
/// Called by the JVM through JNI with valid arguments.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_org_vitars_android_NativeBridge_nativeReleaseCaptureClaim(
    _env: EnvUnowned,
    _class: JClass,
    token: jlong,
) {
    guard("nativeReleaseCaptureClaim", (), move || {
        lock_bridge().input.release_capture_claim(token as u64);
    })
}

/// The guest text entry's session generation, 0 while none is open: the
/// `sceIme` keyboard or the `sceImeDialog` dialog, whichever is waiting.
/// Refreshed
/// after every run chunk, so this never waits on the guest.
///
/// # Safety
///
/// Called by the JVM through JNI with valid arguments: `env` is the JNI
/// environment of the calling thread, and every object argument is a valid
/// reference of its declared type.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_org_vitars_android_NativeBridge_nativeImeGeneration(
    _env: EnvUnowned,
    _class: JClass,
) -> jint {
    guard("nativeImeGeneration", 0, native_ime_generation)
}

fn native_ime_generation() -> jint {
    let generation = lock_bridge().input.ime_generation();
    jint::try_from(generation).unwrap_or(jint::MAX)
}

/// Submit a whole text entry to the guest text session `generation`: for
/// the dialog it is the answer the guest reads back; for the keyboard the
/// guest's current text is cleared, then `text` and Enter are queued for
/// its next `sceImeUpdate`. Dropped when that session is no longer open.
///
/// # Safety
///
/// Called by the JVM through JNI with valid arguments: `env` is the JNI
/// environment of the calling thread, and every object argument is a valid
/// reference of its declared type.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_org_vitars_android_NativeBridge_nativeImeSubmit(
    env: EnvUnowned,
    _class: JClass,
    generation: jint,
    text: JString,
) {
    guard("nativeImeSubmit", (), move || {
        native_ime_submit(env, generation, text)
    })
}

fn native_ime_submit(mut env: EnvUnowned, generation: jint, text: JString) {
    let text = read_string(&mut env, &text);
    let input = lock_bridge().input.clone();
    if let Ok(generation) = u64::try_from(generation) {
        input.submit_text(generation, &text);
    }
}

/// Cancel guest text entry for session `generation`: the dialog reports
/// CLOSE; for the keyboard Escape is queued for its next `sceImeUpdate`,
/// which the guest sees as `PRESS_CLOSE`.
///
/// # Safety
///
/// Called by the JVM through JNI with valid arguments: `env` is the JNI
/// environment of the calling thread, and every object argument is a valid
/// reference of its declared type.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_org_vitars_android_NativeBridge_nativeImeCancel(
    _env: EnvUnowned,
    _class: JClass,
    generation: jint,
) {
    guard("nativeImeCancel", (), move || native_ime_cancel(generation))
}

fn native_ime_cancel(generation: jint) {
    let input = lock_bridge().input.clone();
    if let Ok(generation) = u64::try_from(generation) {
        input.cancel_text(generation);
    }
}

/// The open save-data slot list as JSON, empty while none is waiting.
///
/// # Safety
/// Called by the JVM through JNI with valid arguments.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_org_vitars_android_NativeBridge_nativeSaveDataDialogRequest<
    'local,
>(
    mut env: EnvUnowned<'local>,
    _class: JClass,
) -> JString<'local> {
    guard("nativeSaveDataDialogRequest", JString::null(), move || {
        let text = lock_bridge().input.savedata_request_json();
        new_string(&mut env, &text)
    })
}

/// Answer the save-data slot list for `generation`: a non-negative
/// `slot_id` selects it, -1 cancels.
///
/// # Safety
/// Called by the JVM through JNI with valid arguments.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_org_vitars_android_NativeBridge_nativeSaveDataDialogAnswer(
    _env: EnvUnowned,
    _class: JClass,
    generation: jint,
    slot_id: jint,
) {
    guard("nativeSaveDataDialogAnswer", (), move || {
        let input = lock_bridge().input.clone();
        if let Ok(generation) = u64::try_from(generation) {
            let answer = if slot_id >= 0 {
                vitars_core::world::SaveDataDialogAnswer::Selected(slot_id)
            } else {
                vitars_core::world::SaveDataDialogAnswer::Canceled
            };
            input.answer_savedata(generation, answer);
        }
    })
}

/// Set the pause gate and flush saves. The guest stops at the next run chunk
/// boundary; a chunk already running finishes first.
///
/// # Safety
///
/// Called by the JVM through JNI with valid arguments: `env` is the JNI
/// environment of the calling thread, and every object argument is a valid
/// reference of its declared type.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_org_vitars_android_NativeBridge_nativePause(
    _env: EnvUnowned,
    _class: JClass,
    epoch: jlong,
) {
    guard("nativePause", (), move || native_pause(epoch))
}

fn native_pause(epoch: jlong) {
    let mut state = lock_bridge();
    if epoch <= 0 || epoch as u64 != state.boot_epoch {
        return;
    }
    state.paused.store(true, Ordering::Release);
    reset_stall(&mut state);
    let BridgeState { sched, save, .. } = &mut *state;
    if let Some(sched) = sched.as_ref() {
        let mut sched = sched.lock().unwrap_or_else(|e| e.into_inner());
        sched.pause_guest();
        flush_save(save, &mut sched, true);
    }
}

/// Resume the guest after a pause.
///
/// # Safety
///
/// Called by the JVM through JNI with valid arguments: `env` is the JNI
/// environment of the calling thread, and every object argument is a valid
/// reference of its declared type.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_org_vitars_android_NativeBridge_nativeResume(
    _env: EnvUnowned,
    _class: JClass,
    epoch: jlong,
) {
    guard("nativeResume", (), move || native_resume(epoch))
}

fn native_resume(epoch: jlong) {
    let mut state = lock_bridge();
    if epoch <= 0 || epoch as u64 != state.boot_epoch {
        return;
    }
    state.paused.store(false, Ordering::Release);
    reset_stall(&mut state);
    if let Some(sched) = state.sched.as_ref() {
        sched
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .resume_guest();
    }
}

/// Set one overridable knob; false when the name is not overridable.
///
/// # Safety
///
/// Called by the JVM through JNI with valid arguments: `env` is the JNI
/// environment of the calling thread, and every object argument is a valid
/// reference of its declared type.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_org_vitars_android_NativeBridge_nativeSetKnob(
    env: EnvUnowned,
    _class: JClass,
    name: JString,
    value: JString,
) -> jboolean {
    guard("nativeSetKnob", jboolean::from(false), move || {
        native_set_knob(env, name, value)
    })
}

fn native_set_knob(mut env: EnvUnowned, name: JString, value: JString) -> jboolean {
    let name = read_string(&mut env, &name);
    let value = read_string(&mut env, &value);
    if apply_knob(&name, &value) {
        jboolean::from(true)
    } else {
        set_error(
            &mut lock_bridge(),
            format!("knob {name} is not overridable"),
        );
        jboolean::from(false)
    }
}

/// Pull up to `max_samples` interleaved PCM samples into `out`.
/// Returns the sample count written, 0 when the ring is empty.
///
/// # Safety
///
/// Called by the JVM through JNI with valid arguments: `env` is the JNI
/// environment of the calling thread, and every object argument is a valid
/// reference of its declared type.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_org_vitars_android_NativeBridge_nativePollAudio(
    env: EnvUnowned,
    _class: JClass,
    out: JShortArray,
    max_samples: jint,
) -> jint {
    guard("nativePollAudio", 0, move || {
        native_poll_audio(env, out, max_samples)
    })
}

fn native_poll_audio(mut env: EnvUnowned, out: JShortArray, max_samples: jint) -> jint {
    let samples = shared_audio_ring().take(max_samples.max(0) as usize);
    if samples.is_empty() {
        return 0;
    }
    let written = matches!(
        env.with_env(|env| {
            let result = out.set_region(env, 0, &samples);
            clear_pending(env);
            result
        })
        .into_outcome(),
        Outcome::Ok(())
    );
    if !written {
        set_error(
            &mut lock_bridge(),
            "pollAudio: failed to write samples to Java".to_string(),
        );
        return 0;
    }
    samples.len() as jint
}

/// Drop the scheduler and renderer, flush saves, release the surface.
///
/// # Safety
///
/// Called by the JVM through JNI with valid arguments: `env` is the JNI
/// environment of the calling thread, and every object argument is a valid
/// reference of its declared type.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_org_vitars_android_NativeBridge_nativeShutdown(
    _env: EnvUnowned,
    _class: JClass,
    epoch: jlong,
) {
    guard("nativeShutdown", (), move || native_shutdown(epoch))
}

fn native_shutdown(epoch: jlong) {
    let mut state = lock_bridge();
    // Only the claimed boot token may shut down; a delayed shutdown for an
    // earlier screen must not kill a newer title, booting or installed.
    if epoch <= 0 || epoch as u64 != state.boot_epoch {
        return;
    }
    // Set before the scheduler lock below: a run in progress sees it between
    // chunks and returns, so shutdown waits at most for the chunk in flight.
    // A fully non-stalling shutdown needs an upstream cooperative stop.
    state.stop_requested.store(true, Ordering::Release);
    state.paused.store(false, Ordering::Release);
    state.boot_epoch = 0;
    state.last_cpu_frame = None;
    state.input.clear();
    state.audio_ring.clear();
    clear_error(&mut state);
    // Before the scheduler lock: a guest chunk settling a stamp
    // job posts through the stop (queued jobs tex-failed, the
    // proving one normally), so the chunk can end and free the
    // lock this shutdown then takes.
    stop_stamp_worker(&mut state);
    if let Some(sched) = state.sched.take() {
        let mut sched = sched.lock().unwrap_or_else(|e| e.into_inner());
        // User quit mid-run: the run never reached a terminal report, so the
        // summary goes out here instead. Skipped when the run already ended
        // terminally and reported it.
        emit_fault_summary(&mut state, &sched);
        flush_save(&mut state.save, &mut sched, true);
    }
    // Drain the present job before releasing its backend. The
    // bridge lock stays held, as it did for the release, so a new
    // boot cannot build a second backend on the window meanwhile;
    // the job never takes this lock. The empty pipe stays, worker
    // and all, for the next title.
    state.pipe_meta = None;
    let pipe = std::mem::take(&mut state.pipe);
    state.pipe = release_pipe(pipe);
    if let Ok(mut renderer) = state.renderer.lock() {
        *renderer = None;
    }
    state.save = None;
}

/// Build stamp for Diagnostics.
///
/// # Safety
///
/// Called by the JVM through JNI with valid arguments: `env` is the JNI
/// environment of the calling thread, and every object argument is a valid
/// reference of its declared type.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_org_vitars_android_NativeBridge_nativeVersion<'local>(
    env: EnvUnowned<'local>,
    _class: JClass<'local>,
) -> JString<'local> {
    guard_string("nativeVersion", env, native_version)
}

fn native_version() -> String {
    let state = lock_bridge();
    if state.version.is_empty() {
        "vitars-android 0.1.0".to_string()
    } else {
        state.version.clone()
    }
}

/// Adapter, frame count and audio drops for Diagnostics.
///
/// # Safety
///
/// Called by the JVM through JNI with valid arguments: `env` is the JNI
/// environment of the calling thread, and every object argument is a valid
/// reference of its declared type.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_org_vitars_android_NativeBridge_nativeEngineInfo<'local>(
    env: EnvUnowned<'local>,
    _class: JClass<'local>,
) -> JString<'local> {
    guard_string("nativeEngineInfo", env, native_engine_info)
}

fn native_engine_info() -> String {
    let state = lock_bridge();
    let (frames, adapter, smp) = match state.sched.as_ref() {
        Some(sched) => {
            let sched = sched.lock().unwrap_or_else(|e| e.into_inner());
            (
                sched.frames(),
                state
                    .pipe_meta
                    .as_ref()
                    .map(|meta| meta.adapter.clone())
                    .unwrap_or_default(),
                sched.is_smp(),
            )
        }
        None => (0, String::new(), false),
    };
    format!(
        "adapter={adapter} frames={frames} smp={smp} audio_dropped={} audio_underruns={} device_rate={DEVICE_SAMPLE_RATE} channels={DEVICE_CHANNELS}",
        state.audio_ring.dropped(),
        state.audio_ring.underruns()
    )
}

/// Last recorded bridge error, empty when there is none.
///
/// # Safety
///
/// Called by the JVM through JNI with valid arguments: `env` is the JNI
/// environment of the calling thread, and every object argument is a valid
/// reference of its declared type.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_org_vitars_android_NativeBridge_nativeLastError<'local>(
    env: EnvUnowned<'local>,
    _class: JClass<'local>,
) -> JString<'local> {
    guard_string("nativeLastError", env, native_last_error)
}

fn native_last_error() -> String {
    last_error_store()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
}

/// Import a picked title into the library, writing a dump tree the boot
/// path mounts. Returns JSON `{"titleId","title","appVersion","bytes"}` on
/// success, empty string on failure (see `nativeLastError`). `work_bin` is
/// the licence path for a `.pkg`, empty otherwise.
///
/// # Safety
///
/// Called by the JVM through JNI with valid arguments: `env` is the JNI
/// environment of the calling thread, and every object argument is a valid
/// reference of its declared type.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_org_vitars_android_NativeBridge_nativeImport<'local>(
    env: EnvUnowned<'local>,
    _class: JClass<'local>,
    source_path: JString<'local>,
    work_bin: JString<'local>,
    library_root: JString<'local>,
) -> JString<'local> {
    let mut env = env;
    let source = read_string(&mut env, &source_path);
    let work = read_string(&mut env, &work_bin);
    let root = read_string(&mut env, &library_root);
    guard_string("nativeImport", env, move || {
        native_import(source, work, root)
    })
}

fn native_import(source: String, work: String, root: String) -> String {
    {
        let mut state = lock_bridge();
        clear_error(&mut state);
    }
    let result = import::run_import(
        std::path::Path::new(&source),
        if work.is_empty() {
            None
        } else {
            Some(std::path::Path::new(&work))
        },
        std::path::Path::new(&root),
    );
    match result {
        Ok(imported) => serde_json::json!({
            "titleId": imported.title_id,
            "title": imported.title,
            "appVersion": imported.app_version,
            "bytes": imported.bytes,
        })
        .to_string(),
        Err(message) => {
            let mut state = lock_bridge();
            set_error(&mut state, format!("import: {message}"));
            String::new()
        }
    }
}

/// Import add-on, update or rePatch content for a title.
///
/// # Safety
/// Called by the JVM through JNI with valid arguments.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_org_vitars_android_NativeBridge_nativeImportContent<'local>(
    env: EnvUnowned<'local>,
    _class: JClass<'local>,
    source_path: JString<'local>,
    work_bin: JString<'local>,
    files_root: JString<'local>,
    title_id: JString<'local>,
    kind: JString<'local>,
    source_name: JString<'local>,
) -> JString<'local> {
    let mut env = env;
    let source = read_string(&mut env, &source_path);
    let work = read_string(&mut env, &work_bin);
    let root = read_string(&mut env, &files_root);
    let title = read_string(&mut env, &title_id);
    let kind = read_string(&mut env, &kind);
    let name = read_string(&mut env, &source_name);
    guard_string("nativeImportContent", env, move || {
        let kind = match kind.as_str() {
            "addon" => import::ContentKind::Addon,
            "update" => import::ContentKind::Update,
            "repatch" => import::ContentKind::Repatch,
            _ => {
                set_error(&mut lock_bridge(), "import: unknown content kind".into());
                return String::new();
            }
        };
        clear_error(&mut lock_bridge());
        match import::run_content_import(
            std::path::Path::new(&source),
            if work.is_empty() {
                None
            } else {
                Some(std::path::Path::new(&work))
            },
            std::path::Path::new(&root),
            &title,
            kind,
            &name,
        ) {
            Ok(imported) => serde_json::json!({
                "titleId": imported.title_id,
                "title": imported.title,
                "appVersion": imported.app_version,
                "bytes": imported.bytes,
            })
            .to_string(),
            Err(message) => {
                set_error(&mut lock_bridge(), format!("import: {message}"));
                String::new()
            }
        }
    })
}

/// Ask the running import to stop at its next chunk.
///
/// # Safety
///
/// Called by the JVM through JNI with valid arguments.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_org_vitars_android_NativeBridge_nativeCancelImport(
    _env: EnvUnowned,
    _class: JClass,
) {
    guard("nativeCancelImport", (), import::cancel_import);
}

/// Import progress as JSON `{"stage","done","total","active"}`.
///
/// # Safety
///
/// Called by the JVM through JNI with valid arguments.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_org_vitars_android_NativeBridge_nativeImportProgress<
    'local,
>(
    env: EnvUnowned<'local>,
    _class: JClass<'local>,
) -> JString<'local> {
    guard_string("nativeImportProgress", env, || {
        let (stage, done, total, active) = import::import_progress();
        serde_json::json!({
            "stage": stage,
            "done": done,
            "total": total,
            "active": active,
        })
        .to_string()
    })
}

/// Clear a cancellation left by a previous import attempt.
///
/// # Safety
///
/// Called by the JVM through JNI with valid arguments.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_org_vitars_android_NativeBridge_nativeClearImportCancel(
    _env: EnvUnowned,
    _class: JClass,
) {
    guard("nativeClearImportCancel", (), import::clear_import_cancel);
}

#[cfg(test)]
mod stall_tests {
    use super::*;

    #[test]
    fn present_mode_pipelines_only_the_steady_state() {
        // (knob, meta, vulkan, resized, scaling, flips, scenes, cpu)
        let steady = (true, true, true, false, false, 1, 7, false);
        let mode = |args: (bool, bool, bool, bool, bool, usize, usize, bool)| {
            present_mode(
                args.0, args.1, args.2, args.3, args.4, args.5, args.6, args.7,
            )
        };
        assert_eq!(mode(steady), PresentMode::Pipeline);
        // Mid-frame: no flip, no CPU frame - never join the job.
        assert_eq!(
            mode((true, true, true, false, false, 0, 0, false)),
            PresentMode::MidFrame
        );
        // Knob off is the exact synchronous present.
        assert_eq!(
            mode((false, true, true, false, false, 1, 7, false)),
            PresentMode::Sync
        );
        // CPU, retained, backlog, resize, scaling, window/epoch and
        // wgpu all drain and present synchronously.
        assert_eq!(
            mode((true, true, true, false, false, 1, 7, true)),
            PresentMode::Sync
        );
        assert_eq!(
            mode((true, true, true, false, false, 1, 0, false)),
            PresentMode::Sync
        );
        assert_eq!(
            mode((true, true, true, false, false, 2, 7, false)),
            PresentMode::Sync
        );
        assert_eq!(
            mode((true, true, true, true, false, 1, 7, false)),
            PresentMode::Sync
        );
        assert_eq!(
            mode((true, true, true, false, true, 1, 7, false)),
            PresentMode::Sync
        );
        assert_eq!(
            mode((true, false, true, false, false, 1, 7, false)),
            PresentMode::Sync
        );
        assert_eq!(
            mode((true, true, false, false, false, 1, 7, false)),
            PresentMode::Sync
        );
    }

    #[test]
    fn pipeline_knob_reset_respects_the_env_opt_out() {
        // An env opt-out survives an unnamed title; unset resets
        // to the default on, clearing a previous title's off.
        assert_eq!(pipeline_knob_reset(Some("0".to_string())), "0");
        assert_eq!(pipeline_knob_reset(Some("1".to_string())), "1");
        assert_eq!(pipeline_knob_reset(None), "1");
    }

    #[test]
    fn presents_bound_keeps_the_newest() {
        let mut presents: Vec<u32> = (0..5000).collect();
        bound_presents(&mut presents);
        assert_eq!(presents.len(), 4096);
        assert_eq!(presents.first(), Some(&904));
        assert_eq!(presents.last(), Some(&4999));
        bound_presents(&mut presents);
        assert_eq!(presents.len(), 4096);
    }

    #[test]
    fn snapshot_waits_for_the_stall_and_stays_bounded() {
        assert!(!stall_due(Duration::from_secs(19), 0, None));
        assert!(stall_due(STALL_AFTER, 0, None));
        assert!(!stall_due(
            Duration::from_secs(120),
            1,
            Some(Duration::from_secs(59))
        ));
        assert!(stall_due(Duration::from_secs(120), 1, Some(STALL_REPEAT)));
        assert!(!stall_due(
            Duration::from_secs(600),
            STALL_MAX_REPORTS,
            Some(Duration::from_secs(600))
        ));
    }

    #[test]
    fn guest_worker_runs_off_caller_and_nests_inline() {
        let caller = std::thread::current().id();
        let (worker, nested) = run_on_guest_worker(move || {
            let worker = std::thread::current().id();
            // A nested call must not deadlock on the worker queue.
            let nested = run_on_guest_worker(|| std::thread::current().id());
            (worker, nested)
        });
        assert_ne!(worker, caller);
        assert_eq!(nested, worker);
        assert_eq!(run_on_guest_worker(|| 40 + 2), 42);
    }

    #[test]
    fn guest_worker_panic_resumes_on_caller() {
        let result =
            catch_unwind(|| run_on_guest_worker(|| -> i32 { panic!("guest worker test panic") }));
        assert!(result.is_err());
        // The worker survives a panicked job.
        assert_eq!(run_on_guest_worker(|| 7), 7);
    }

    #[test]
    fn title_patch_is_read_by_library_id_and_cannot_walk_out() {
        let dir = std::env::temp_dir().join(format!(
            "vitars-title-patch-{}",
            std::process::id()
        ));
        let titles = dir.join("titles");
        std::fs::create_dir_all(&titles).unwrap();
        std::fs::write(titles.join("PCSE00001.json"), "{\"smp\": false}").unwrap();
        std::fs::write(titles.join("BROKEN.json"), "not json").unwrap();
        std::fs::write(titles.join("LIST.json"), "[1]").unwrap();
        let files = dir.to_string_lossy().into_owned();
        let patch = title_settings_patch(&files, "PCSE00001").unwrap();
        assert_eq!(patch["smp"], false);
        // Missing, unreadable and non-object patches are no patch.
        assert!(title_settings_patch(&files, "PCSE99999").is_none());
        assert!(title_settings_patch(&files, "BROKEN").is_none());
        assert!(title_settings_patch(&files, "LIST").is_none());
        // An id outside the library shape never reaches the disk.
        assert!(title_settings_patch(&files, "../settings").is_none());
        assert!(title_settings_patch(&files, "").is_none());
        assert!(title_settings_patch(&files, &"A".repeat(65)).is_none());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn reset_waits_for_the_next_running_note() {
        let mut state = BridgeState::default();
        state.stall_since = Some(Instant::now());
        state.stall_reports = 2;
        state.stall_last_report = Some(Instant::now());

        reset_stall(&mut state);

        assert!(state.stall_since.is_none());
        assert_eq!(state.stall_reports, 0);
        assert!(state.stall_last_report.is_none());
    }
}
