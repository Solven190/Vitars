//! Android host: JNI entry points over the native engine.
//!
//! Kotlin drives the run from one render thread: `nativeBoot` once, then
//! `nativeRunFrames` + `nativePresent` per frame. Input arrives on any thread
//! through the atomic shared state. The guest never calls back into Java.

mod audio;
mod gfx;
mod import;
mod jni_bridge;

use std::ffi::c_void;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, Mutex, OnceLock};

use jni::objects::{JClass, JIntArray, JObject, JShortArray, JString};
use jni::sys::{jboolean, jint, jlong};
use jni::{EnvUnowned, Outcome};
// Android only: used solely by the Android-gated java_vm helper below.
#[cfg(target_os = "android")]
use jni::JavaVM;
use vitaslop_frontend::settings::effective;
use vitaslop_native::{
    RunReport, SaveStore, ThreadedScheduler, VitaEnv, boot_retail_exec, compile_cache::CompileCache,
};
use vitaslop_platform::knobs::{OVERRIDABLE, set_override};
use vitaslop_runtime::capture::Scene;

use audio::{AudioRing, DEVICE_CHANNELS, DEVICE_SAMPLE_RATE, JniAudioSink};
use gfx::Gfx;
use jni_bridge::{AndroidWorld, SharedInput};

/// Fuel units per scheduler quantum, matching the desktop retail value
/// (`vitaslop_runtime::host::QUANTUM_FUEL`).
const QUANTUM_FUEL: u64 = 5_000_000;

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
    scaling: gfx::Scaling,
    input: Arc<SharedInput>,
    audio_ring: Arc<AudioRing>,
    sched: Option<Arc<Mutex<ThreadedScheduler<VitaEnv>>>>,
    save: Option<SaveStore>,
    gfx: Option<Gfx>,
    renderer: Arc<Mutex<Option<vitaslop_native::GeneralRenderer>>>,
    last_error: String,
    /// Boot generation, bumped by shutdown so an in-flight boot or run
    /// can tell its scheduler was orphaned.
    boot_epoch: u64,
}

impl Default for BridgeState {
    fn default() -> Self {
        BridgeState {
            files_dir: String::new(),
            cache_dir: String::new(),
            version: String::new(),
            game_dir: String::new(),
            scaling: gfx::Scaling::Fit,
            input: Arc::new(SharedInput::default()),
            audio_ring: shared_audio_ring().clone(),
            sched: None,
            save: None,
            gfx: None,
            renderer: Arc::new(Mutex::new(None)),
            last_error: String::new(),
            boot_epoch: 0,
        }
    }
}

fn bridge() -> &'static Mutex<BridgeState> {
    static BRIDGE: OnceLock<Mutex<BridgeState>> = OnceLock::new();
    BRIDGE.get_or_init(|| Mutex::new(BridgeState::default()))
}

fn lock_bridge() -> std::sync::MutexGuard<'static, BridgeState> {
    bridge().lock().unwrap_or_else(|e| e.into_inner())
}

/// Apply a knob only when the engine allows it from outside the environment.
fn apply_knob(name: &str, value: &str) -> bool {
    if !OVERRIDABLE.contains(&name) {
        tracing::warn!(target: "vitaslop::android", "knob {name} is not overridable, skipped");
        return false;
    }
    set_override(name, value);
    true
}

/// Read a Kotlin string, empty on failure. `jni` 0.22 only hands out an `Env`
/// inside `with_env`, so the read runs in that callback.
fn read_string(env: &mut EnvUnowned, value: &JString) -> String {
    match env.with_env(|env| value.try_to_string(env)).into_outcome() {
        Outcome::Ok(text) => text,
        _ => String::new(),
    }
}

/// Build a Kotlin string; null on failure.
fn new_string<'local>(env: &mut EnvUnowned<'local>, value: &str) -> JString<'local> {
    match env.with_env(|env| env.new_string(value)).into_outcome() {
        Outcome::Ok(text) => text,
        _ => JString::null(),
    }
}

/// The JVM behind this thread's attachment, if the thread is attached.
// Android only: its only callers are the Android-gated registrations above.
#[cfg(target_os = "android")]
fn java_vm(env: &mut EnvUnowned) -> Option<JavaVM> {
    match env.with_env(|env| env.get_java_vm()).into_outcome() {
        Outcome::Ok(vm) => Some(vm),
        _ => None,
    }
}

/// Read a Java int array into a Rust vec; `None` when the array is unreadable.
fn read_int_array(env: &mut EnvUnowned, array: &JIntArray) -> Option<Vec<i32>> {
    match env
        .with_env(|env| -> Result<Option<Vec<i32>>, jni::errors::Error> {
            let len = array.len(env)?;
            let mut raw = vec![0i32; len];
            array.get_region(env, 0, &mut raw)?;
            Ok(Some(raw))
        })
        .into_outcome()
    {
        Outcome::Ok(data) => data,
        _ => None,
    }
}

fn set_error(state: &mut BridgeState, message: String) {
    tracing::error!(target: "vitaslop::android", "{message}");
    state.last_error = message;
}

/// Run a JNI body, turning a panic into `default` plus a recorded error
/// instead of unwinding across the JNI boundary.
fn guard<T>(name: &'static str, default: T, body: impl FnOnce() -> T) -> T {
    match catch_unwind(AssertUnwindSafe(body)) {
        Ok(value) => value,
        Err(_) => {
            set_error(&mut lock_bridge(), format!("{name}: panic"));
            default
        }
    }
}

/// Logcat writer for the tracing subscriber: one event line per
/// `__android_log_write` call. Mirrors the desktop capture writer:
/// line-buffered, flushed on drop because the fmt layer drops the
/// writer at the end of each event rather than flushing it.
#[cfg(target_os = "android")]
mod logcat {
    use std::io::Write;

    use tracing_subscriber::fmt::MakeWriter;

    // Android log priorities (android/log.h); libc exposes no constants
    // for them.
    const LOG_VERBOSE: libc::c_int = 2;
    const LOG_DEBUG: libc::c_int = 3;
    const LOG_INFO: libc::c_int = 4;
    const LOG_WARN: libc::c_int = 5;
    const LOG_ERROR: libc::c_int = 6;

    #[link(name = "log")]
    unsafe extern "C" {
        // NOT in libc 0.2.186: declared here like gfx.rs declares the
        // native-window functions.
        fn __android_log_write(
            prio: libc::c_int,
            tag: *const libc::c_char,
            text: *const libc::c_char,
        ) -> libc::c_int;
    }

    fn level_prio(level: &tracing::Level) -> libc::c_int {
        match *level {
            tracing::Level::ERROR => LOG_ERROR,
            tracing::Level::WARN => LOG_WARN,
            tracing::Level::INFO => LOG_INFO,
            tracing::Level::DEBUG => LOG_DEBUG,
            tracing::Level::TRACE => LOG_VERBOSE,
        }
    }

    struct LogcatWriter {
        buf: Vec<u8>,
        prio: libc::c_int,
    }

    impl Write for LogcatWriter {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.buf.extend_from_slice(bytes);
            Ok(bytes.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            if self.buf.is_empty() {
                return Ok(());
            }
            let text = String::from_utf8_lossy(&self.buf);
            let text = text.trim_end();
            if !text.is_empty() {
                let line = std::ffi::CString::new(text)
                    .unwrap_or_else(|_| std::ffi::CString::new("invalid log line").unwrap());
                unsafe {
                    __android_log_write(self.prio, c"vitaslop".as_ptr(), line.as_ptr());
                }
            }
            self.buf.clear();
            Ok(())
        }
    }

    impl Drop for LogcatWriter {
        fn drop(&mut self) {
            let _ = self.flush();
        }
    }

    struct MakeLogcatWriter;

    impl<'a> MakeWriter<'a> for MakeLogcatWriter {
        type Writer = LogcatWriter;

        fn make_writer(&'a self) -> LogcatWriter {
            LogcatWriter {
                buf: Vec::new(),
                prio: LOG_INFO,
            }
        }

        fn make_writer_for(&'a self, meta: &tracing::Metadata<'_>) -> LogcatWriter {
            LogcatWriter {
                buf: Vec::new(),
                prio: level_prio(meta.level()),
            }
        }
    }

    /// Install the fmt subscriber writing to logcat; inert after the first call.
    pub fn init() {
        let _ = tracing_subscriber::fmt()
            .with_max_level(tracing::Level::INFO)
            .with_writer(MakeLogcatWriter)
            .try_init();
    }
}

/// Flush saves past the rate floor; errors are logged, not fatal here.
fn flush_save(save: &mut Option<SaveStore>, sched: &mut ThreadedScheduler<VitaEnv>) {
    if let Some(save) = save.as_mut()
        && let Err(message) = save.flush(&mut sched.host().state, true)
    {
        tracing::warn!(target: "vitaslop::android", "save flush: {message}");
    }
}

// ---------------------------------------------------------------------------
// Lifecycle
// ---------------------------------------------------------------------------

/// Store dirs and version, arm the base knobs for the port.
///
/// # Safety
///
/// Called by the JVM through JNI with valid arguments: `env` is the JNI
/// environment of the calling thread, and every object argument is a valid
/// reference of its declared type.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_org_vitaslop_android_NativeBridge_nativeInit(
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
    #[cfg(target_os = "android")]
    logcat::init();
    let mut state = lock_bridge();
    state.files_dir = read_string(&mut env, &files_dir);
    state.cache_dir = read_string(&mut env, &cache_dir);
    state.version = read_string(&mut env, &version);
    // Register the JVM once so the MediaCodec H.264/AAC backends can attach
    // the guest threads. A failure here only means movies decode silently.
    // Android only: the platform forwarders are gated on target_os android.
    #[cfg(target_os = "android")]
    {
        if let Some(vm) = java_vm(&mut env) {
            vitaslop_platform::video::set_android_java_vm(vm);
        }
        if let Some(vm) = java_vm(&mut env) {
            vitaslop_platform::audio_dec::set_android_java_vm(vm);
        }
    }
    // Base knobs for every run; SMP stays off for v1.
    apply_knob("VITASLOP_FRAME_TOPUP", "0");
    apply_knob("VITASLOP_GXP_LIVE", "1");
    apply_knob("VITASLOP_SMP", "0");
    jboolean::from(true)
}

/// Boot a title from its extracted directory; install the audio sink, restore
/// saves and install the scene-completion hook. Returns false on failure.
///
/// # Safety
///
/// Called by the JVM through JNI with valid arguments: `env` is the JNI
/// environment of the calling thread, and every object argument is a valid
/// reference of its declared type.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_org_vitaslop_android_NativeBridge_nativeBoot(
    env: EnvUnowned,
    _class: JClass,
    game_dir: JString,
    settings_json: JString,
    save_root: JString,
) -> jboolean {
    guard("nativeBoot", jboolean::from(false), move || {
        native_boot(env, game_dir, settings_json, save_root)
    })
}

fn native_boot(
    mut env: EnvUnowned,
    game_dir: JString,
    settings_json: JString,
    save_root: JString,
) -> jboolean {
    let game_dir = read_string(&mut env, &game_dir);
    let settings_json = read_string(&mut env, &settings_json);
    let save_root = read_string(&mut env, &save_root);
    {
        let mut state = lock_bridge();
        state.last_error.clear();
        state.input.clear();
    }
    if game_dir.is_empty() || save_root.is_empty() {
        let mut state = lock_bridge();
        set_error(
            &mut state,
            "nativeBoot: empty game dir or save root".to_string(),
        );
        return jboolean::from(false);
    }
    let (input, audio_ring, renderer, version, epoch) = {
        let state = lock_bridge();
        if state.sched.is_some() {
            drop(state);
            let mut state = lock_bridge();
            set_error(
                &mut state,
                "nativeBoot: a title is already running".to_string(),
            );
            return jboolean::from(false);
        }
        (
            state.input.clone(),
            state.audio_ring.clone(),
            state.renderer.clone(),
            state.version.clone(),
            state.boot_epoch,
        )
    };
    // Settings: Kotlin already merged the global record with this title's
    // patch, so the JSON here IS the effective settings for this run.
    let settings = serde_json::from_str::<serde_json::Value>(&settings_json)
        .map(|global| effective(&global, None))
        .unwrap_or_default();
    for (name, value) in settings.run_knobs() {
        apply_knob(&name, &value);
    }
    // The port's own choice wins over the shared base set.
    apply_knob("VITASLOP_SMP", "0");
    let scaling = match settings.scaling {
        vitaslop_frontend::settings::Scaling::Integer => gfx::Scaling::Integer,
        vitaslop_frontend::settings::Scaling::Stretch => gfx::Scaling::Stretch,
        vitaslop_frontend::settings::Scaling::Fit => gfx::Scaling::Fit,
    };
    let world = AndroidWorld::new(input);
    // Compiled modules are cached under the game dir, keyed on the app
    // version: the app process binary never changes across updates, so the
    // default exe-based token would reuse a stale build's cache.
    let cache =
        CompileCache::new_with_token(std::path::Path::new(&game_dir), "eboot.bin", &version);
    let mut sched =
        match boot_retail_exec(&game_dir, Box::new(world), QUANTUM_FUEL, None, Some(&cache)) {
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
                tracing::info!(target: "vitaslop::android", "save restored for {title}: {report}");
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
        set_error(
            &mut state,
            "nativeBoot: shutdown during boot".to_string(),
        );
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
    state.sched = Some(Arc::new(Mutex::new(sched)));
    state.game_dir = game_dir;
    state.scaling = scaling;
    jboolean::from(true)
}

/// Install the `sceGxmEndScene` hook on the shared renderer slot.
fn install_completion_hook(
    sched: &mut ThreadedScheduler<VitaEnv>,
    renderer: Arc<Mutex<Option<vitaslop_native::GeneralRenderer>>>,
) {
    let hook = move |scenes: &[Scene]| -> Vec<(u32, u32, u32, Vec<u8>)> {
        let mut slot = renderer.lock().unwrap_or_else(|e| e.into_inner());
        match slot.as_mut() {
            Some(renderer) => renderer.complete_scenes(scenes),
            None => Vec::new(),
        }
    };
    sched.host().state.complete_scene_now = Some(Box::new(hook));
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
pub unsafe extern "system" fn Java_org_vitaslop_android_NativeBridge_nativeRunFrames(
    _env: EnvUnowned,
    _class: JClass,
    max_frames: jlong,
    max_rounds: jlong,
) -> jint {
    guard("nativeRunFrames", 2, move || {
        native_run_frames(max_frames, max_rounds)
    })
}

fn native_run_frames(max_frames: jlong, max_rounds: jlong) -> jint {
    let (sched, epoch) = {
        let mut state = lock_bridge();
        match state.sched.as_ref() {
            Some(sched) => (sched.clone(), state.boot_epoch),
            None => {
                set_error(&mut state, "runFrames: no title running".to_string());
                return 2;
            }
        }
    };
    // The guest runs without the bridge lock, so input, pause,
    // Diagnostics and shutdown are not blocked on it.
    let (report, exec) = {
        let mut sched = sched.lock().unwrap_or_else(|e| e.into_inner());
        let report = sched.run_frames(max_frames.max(0) as u64, max_rounds.max(0) as u64);
        let exec = sched.host().state.exec_request.take();
        (report, exec)
    };
    let (code, error) = {
        let mut state = lock_bridge();
        // A shutdown in between orphaned this scheduler: drop it without
        // touching the new state.
        if state.boot_epoch != epoch {
            return 2;
        }
        let Some(path) = exec else {
            return match report {
                RunReport::FramesReached(_) => 0,
                RunReport::Finished(code) => {
                    tracing::info!(target: "vitaslop::android", "guest finished (exit {code})");
                    1
                }
                RunReport::Error(message) => {
                    set_error(&mut state, format!("guest error: {message}"));
                    2
                }
                RunReport::Deadlock(threads) => {
                    set_error(&mut state, format!("guest deadlock: {threads:?}"));
                    3
                }
                RunReport::RoundLimit => {
                    set_error(&mut state, "guest round limit".to_string());
                    4
                }
            };
        };
        // The title exec'd into another executable: flush saves, drop the
        // old scheduler and boot the new title in place.
        if let Some(old) = state.sched.take() {
            let mut old = old.lock().unwrap_or_else(|e| e.into_inner());
            flush_save(&mut state.save, &mut old);
        }
        let game_dir = state.game_dir.clone();
        let version = state.version.clone();
        let input = state.input.clone();
        input.clear();
        let audio_ring = state.audio_ring.clone();
        let renderer = state.renderer.clone();
        let cache =
            CompileCache::new_with_token(std::path::Path::new(&game_dir), "eboot.bin", &version);
        match boot_retail_exec(
            &game_dir,
            Box::new(AndroidWorld::new(input)),
            QUANTUM_FUEL,
            Some(&path),
            Some(&cache),
        ) {
            Ok(mut next) => {
                next.host().state.audio = Box::new(JniAudioSink::new(audio_ring));
                install_completion_hook(&mut next, renderer);
                if let Some(save) = state.save.as_mut()
                    && let Err(message) = save.restore(&mut next.host().state)
                {
                    tracing::warn!(target: "vitaslop::android", "save restore after LoadExec: {message}");
                }
                state.sched = Some(Arc::new(Mutex::new(next)));
                tracing::info!(target: "vitaslop::android", "sceAppMgrLoadExec booted {path}");
                (0, None)
            }
            Err(message) => (2, Some(format!("sceAppMgrLoadExec({path}): {message}"))),
        }
    };
    if let Some(message) = error {
        set_error(&mut lock_bridge(), message);
    }
    code
}

/// Present the newest guest frame to `surface` at `width` x `height`.
///
/// # Safety
///
/// Called by the JVM through JNI with valid arguments: `env` is the JNI
/// environment of the calling thread, and every object argument is a valid
/// reference of its declared type.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_org_vitaslop_android_NativeBridge_nativePresent(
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

fn native_present(
    mut env: EnvUnowned,
    surface: JObject,
    width: jint,
    height: jint,
) -> jboolean {
    let mut state = lock_bridge();
    let Some(sched) = state.sched.clone() else {
        set_error(&mut state, "present: no title running".to_string());
        return jboolean::from(false);
    };
    // Take this frame's scenes under the host lock, then release it before
    // any GPU work: the guest waits on the renderer under that lock.
    let (scenes, presents, display) = {
        let sched = sched.lock().unwrap_or_else(|e| e.into_inner());
        let mut host = sched.host();
        let display = host.state.display_size();
        let scenes = host.state.capture.take_frame_scenes();
        let presents = host.state.capture.presents.clone();
        host.state.capture.presents.clear();
        (scenes, presents, display)
    };
    let fresh = !scenes.is_empty();
    // Surface (re)creation, keyed on the native window pointer. Every call
    // takes a fresh window reference; the spare is released below.
    let env_raw = match env
        .with_env(|env| Ok::<_, jni::errors::Error>(env.get_raw()))
        .into_outcome()
    {
        Outcome::Ok(raw) => raw as *mut c_void,
        _ => std::ptr::null_mut(),
    };
    let surface_raw = surface.as_raw() as *mut c_void;
    let window = gfx::native_window_from_surface(env_raw, surface_raw);
    if window.is_null() {
        set_error(
            &mut state,
            "present: no native window for the surface".to_string(),
        );
        return jboolean::from(false);
    }
    let recreate = match &state.gfx {
        Some(gfx) => gfx.window() != window,
        None => true,
    };
    if recreate {
        if let Some(mut old) = state.gfx.take() {
            old.release();
        }
        match Gfx::from_window(
            window,
            width.max(1) as u32,
            height.max(1) as u32,
            state.renderer.clone(),
        ) {
            Ok(gfx) => state.gfx = Some(gfx),
            Err(message) => {
                set_error(&mut state, format!("present: {message}"));
                return jboolean::from(false);
            }
        }
    } else {
        gfx::release_window(window);
        if let Some(gfx) = state.gfx.as_mut() {
            gfx.resize(width.max(1) as u32, height.max(1) as u32);
        }
    }
    let scaling = state.scaling;
    let Some(gfx) = state.gfx.as_mut() else {
        set_error(&mut state, "present: no surface".to_string());
        return jboolean::from(false);
    };
    gfx.set_scaling(scaling);
    let sched = sched.lock().unwrap_or_else(|e| e.into_inner());
    let ok = gfx.present(
        &scenes,
        &presents,
        display,
        fresh,
        |addr, len| sched.read_guest(addr, len),
        |addr, bytes| sched.write_guest(addr, bytes),
    );
    let pending = gfx.take_pending_error();
    drop(sched);
    if let Some(message) = pending {
        set_error(&mut state, message);
    }
    jboolean::from(ok)
}

/// Feed the pad frame Kotlin collected (sticks 0..255, 128 neutral).
///
/// # Safety
///
/// Called by the JVM through JNI with valid arguments: `env` is the JNI
/// environment of the calling thread, and every object argument is a valid
/// reference of its declared type.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_org_vitaslop_android_NativeBridge_nativeSetCtrl(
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
pub unsafe extern "system" fn Java_org_vitaslop_android_NativeBridge_nativeSetTouch(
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
        return;
    };
    if raw.is_empty() {
        let state = lock_bridge();
        state.input.set_touch(
            port.max(0) as usize,
            vitaslop_runtime::TouchFrame::default(),
        );
        return;
    }
    let mut frame = vitaslop_runtime::TouchFrame::default();
    for quad in raw.chunks_exact(4).take(vitaslop_runtime::MAX_TOUCH_POINTS) {
        let i = frame.count as usize;
        frame.points[i] = vitaslop_runtime::TouchPoint {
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

/// Pause the guest and flush saves past the rate floor.
///
/// # Safety
///
/// Called by the JVM through JNI with valid arguments: `env` is the JNI
/// environment of the calling thread, and every object argument is a valid
/// reference of its declared type.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_org_vitaslop_android_NativeBridge_nativePause(
    _env: EnvUnowned,
    _class: JClass,
) {
    guard("nativePause", (), native_pause)
}

fn native_pause() {
    let mut state = lock_bridge();
    let BridgeState { sched, save, .. } = &mut *state;
    if let Some(sched) = sched.as_ref() {
        let mut sched = sched.lock().unwrap_or_else(|e| e.into_inner());
        sched.pause_guest();
        flush_save(save, &mut sched);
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
pub unsafe extern "system" fn Java_org_vitaslop_android_NativeBridge_nativeResume(
    _env: EnvUnowned,
    _class: JClass,
) {
    guard("nativeResume", (), native_resume)
}

fn native_resume() {
    let state = lock_bridge();
    if let Some(sched) = state.sched.as_ref() {
        sched.lock().unwrap_or_else(|e| e.into_inner()).resume_guest();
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
pub unsafe extern "system" fn Java_org_vitaslop_android_NativeBridge_nativeSetKnob(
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
    jboolean::from(apply_knob(&name, &value))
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
pub unsafe extern "system" fn Java_org_vitaslop_android_NativeBridge_nativePollAudio(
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
        env.with_env(|env| out.set_region(env, 0, &samples))
            .into_outcome(),
        Outcome::Ok(())
    );
    if !written {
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
pub unsafe extern "system" fn Java_org_vitaslop_android_NativeBridge_nativeShutdown(
    _env: EnvUnowned,
    _class: JClass,
) {
    guard("nativeShutdown", (), native_shutdown)
}

fn native_shutdown() {
    let mut state = lock_bridge();
    state.boot_epoch += 1;
    state.input.clear();
    if let Some(sched) = state.sched.take() {
        let mut sched = sched.lock().unwrap_or_else(|e| e.into_inner());
        flush_save(&mut state.save, &mut sched);
    }
    if let Some(mut gfx) = state.gfx.take() {
        gfx.release();
    }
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
pub unsafe extern "system" fn Java_org_vitaslop_android_NativeBridge_nativeVersion<'local>(
    env: EnvUnowned<'local>,
    _class: JClass<'local>,
) -> JString<'local> {
    guard("nativeVersion", JString::null(), move || {
        native_version(env)
    })
}

fn native_version<'local>(mut env: EnvUnowned<'local>) -> JString<'local> {
    let state = lock_bridge();
    let version = if state.version.is_empty() {
        "vitaslop-android 0.1.0".to_string()
    } else {
        state.version.clone()
    };
    drop(state);
    new_string(&mut env, &version)
}

/// Adapter, frame count and audio drops for Diagnostics.
///
/// # Safety
///
/// Called by the JVM through JNI with valid arguments: `env` is the JNI
/// environment of the calling thread, and every object argument is a valid
/// reference of its declared type.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_org_vitaslop_android_NativeBridge_nativeEngineInfo<'local>(
    env: EnvUnowned<'local>,
    _class: JClass<'local>,
) -> JString<'local> {
    guard("nativeEngineInfo", JString::null(), move || {
        native_engine_info(env)
    })
}

fn native_engine_info<'local>(mut env: EnvUnowned<'local>) -> JString<'local> {
    let state = lock_bridge();
    let (frames, adapter) = match state.sched.as_ref() {
        Some(sched) => (
            sched.lock().unwrap_or_else(|e| e.into_inner()).frames(),
            state
                .gfx
                .as_ref()
                .map(|gfx| gfx.adapter_name().to_string())
                .unwrap_or_default(),
        ),
        None => (0, String::new()),
    };
    let info = format!(
        "adapter={adapter} frames={frames} smp=false audio_dropped={} device_rate={DEVICE_SAMPLE_RATE} channels={DEVICE_CHANNELS}",
        state.audio_ring.dropped()
    );
    drop(state);
    new_string(&mut env, &info)
}

/// Last recorded bridge error, empty when there is none.
///
/// # Safety
///
/// Called by the JVM through JNI with valid arguments: `env` is the JNI
/// environment of the calling thread, and every object argument is a valid
/// reference of its declared type.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_org_vitaslop_android_NativeBridge_nativeLastError<'local>(
    env: EnvUnowned<'local>,
    _class: JClass<'local>,
) -> JString<'local> {
    guard("nativeLastError", JString::null(), move || {
        native_last_error(env)
    })
}

fn native_last_error<'local>(mut env: EnvUnowned<'local>) -> JString<'local> {
    let state = lock_bridge();
    let message = state.last_error.clone();
    drop(state);
    new_string(&mut env, &message)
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
pub unsafe extern "system" fn Java_org_vitaslop_android_NativeBridge_nativeImport<'local>(
    env: EnvUnowned<'local>,
    _class: JClass<'local>,
    source_path: JString<'local>,
    work_bin: JString<'local>,
    library_root: JString<'local>,
) -> JString<'local> {
    guard("nativeImport", JString::null(), move || {
        native_import(env, source_path, work_bin, library_root)
    })
}

fn native_import<'local>(
    mut env: EnvUnowned<'local>,
    source_path: JString<'local>,
    work_bin: JString<'local>,
    library_root: JString<'local>,
) -> JString<'local> {
    let source = read_string(&mut env, &source_path);
    let work = read_string(&mut env, &work_bin);
    let root = read_string(&mut env, &library_root);
    {
        let mut state = lock_bridge();
        state.last_error.clear();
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
        Ok(imported) => {
            let json = serde_json::json!({
                "titleId": imported.title_id,
                "title": imported.title,
                "appVersion": imported.app_version,
                "bytes": imported.bytes,
            })
            .to_string();
            new_string(&mut env, &json)
        }
        Err(message) => {
            let mut state = lock_bridge();
            set_error(&mut state, format!("import: {message}"));
            new_string(&mut env, "")
        }
    }
}
