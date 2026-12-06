//! Android host: JNI entry points over the native engine.
//!
//! Kotlin drives the run from one render thread: `nativeBoot` once, then
//! `nativeRunFrames` + `nativePresent` per frame. Input arrives on any thread
//! through the atomic shared state. The guest never calls back into Java.

mod audio;
mod gfx;
mod jni_bridge;

use std::ffi::c_void;
use std::sync::{Arc, Mutex, OnceLock};

use jni::objects::{JClass, JIntArray, JObject, JShortArray, JString};
use jni::sys::{jboolean, jint, jlong};
use jni::JNIEnv;
use vitaslop_frontend::settings::effective;
use vitaslop_native::{boot_retail_exec, compile_cache::CompileCache, RunReport, SaveStore, ThreadedScheduler, VitaEnv};
use vitaslop_platform::knobs::{set_override, OVERRIDABLE};
use vitaslop_runtime::capture::Scene;

use audio::{AudioRing, JniAudioSink, DEVICE_CHANNELS, DEVICE_SAMPLE_RATE};
use gfx::Gfx;
use jni_bridge::{AndroidWorld, SharedInput};

/// Fuel units per scheduler quantum, matching the desktop retail value
/// (`vitaslop_runtime::host::QUANTUM_FUEL`).
const QUANTUM_FUEL: u64 = 5_000_000;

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
    sched: Option<ThreadedScheduler<VitaEnv>>,
    save: Option<SaveStore>,
    gfx: Option<Gfx>,
    renderer: Arc<Mutex<Option<vitaslop_native::GeneralRenderer>>>,
    last_error: String,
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
            audio_ring: Arc::new(AudioRing::default()),
            sched: None,
            save: None,
            gfx: None,
            renderer: Arc::new(Mutex::new(None)),
            last_error: String::new(),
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

/// Read a Kotlin string, empty on failure.
fn read_string(env: &mut JNIEnv, value: &JString) -> String {
    env.get_string(value).unwrap_or_default()
}

/// Build a Kotlin string; null on failure.
fn new_string<'local>(env: &mut JNIEnv<'local>, value: &str) -> JString<'local> {
    env.new_string(value)
        .unwrap_or_else(|_| JString::from(JObject::null()))
}

fn set_error(state: &mut BridgeState, message: String) {
    tracing::error!(target: "vitaslop::android", "{message}");
    state.last_error = message;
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
#[no_mangle]
pub unsafe extern "system" fn Java_org_vitaslop_android_NativeBridge_nativeInit(
    mut env: JNIEnv,
    _class: JClass,
    files_dir: JString,
    cache_dir: JString,
    version: JString,
) -> jboolean {
    let mut state = lock_bridge();
    state.files_dir = read_string(&mut env, &files_dir);
    state.cache_dir = read_string(&mut env, &cache_dir);
    state.version = read_string(&mut env, &version);
    // Register the JVM once so the MediaCodec H.264/AAC backends can attach
    // the guest threads. A failure here only means movies decode silently.
    if let Ok(vm) = env.get_java_vm() {
        vitaslop_platform::video::set_android_java_vm(vm);
    }
    if let Ok(vm) = env.get_java_vm() {
        vitaslop_platform::audio_dec::set_android_java_vm(vm);
    }
    // Base knobs for every run; SMP stays off for v1.
    apply_knob("VITASLOP_FRAME_TOPUP", "0");
    apply_knob("VITASLOP_GXP_LIVE", "1");
    apply_knob("VITASLOP_SMP", "0");
    jboolean::from(true)
}

/// Boot a title from its extracted directory; install the audio sink, restore
/// saves and install the scene-completion hook. Returns false on failure.
#[no_mangle]
pub unsafe extern "system" fn Java_org_vitaslop_android_NativeBridge_nativeBoot(
    mut env: JNIEnv,
    _class: JClass,
    game_dir: JString,
    settings_json: JString,
    save_root: JString,
) -> jboolean {
    let game_dir = read_string(&mut env, &game_dir);
    let settings_json = read_string(&mut env, &settings_json);
    let save_root = read_string(&mut env, &save_root);
    if game_dir.is_empty() || save_root.is_empty() {
        let mut state = lock_bridge();
        set_error(&mut state, "nativeBoot: empty game dir or save root".to_string());
        return jboolean::from(false);
    }
    let (input, audio_ring, renderer, version) = {
        let state = lock_bridge();
        if state.sched.is_some() {
            drop(state);
            let mut state = lock_bridge();
            set_error(&mut state, "nativeBoot: a title is already running".to_string());
            return jboolean::from(false);
        }
        (state.input.clone(), state.audio_ring.clone(), state.renderer.clone(), state.version.clone())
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
    let cache = CompileCache::new_with_token(std::path::Path::new(&game_dir), "eboot.bin", &version);
    let mut sched = match boot_retail_exec(&game_dir, Box::new(world), QUANTUM_FUEL, None, Some(&cache)) {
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
    let sfo = std::fs::read(format!("{game_dir}/sce_sys/param.sfo")).ok();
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
    if state.sched.is_some() {
        set_error(&mut state, "nativeBoot: a title started while booting".to_string());
        return jboolean::from(false);
    }
    state.save = Some(save);
    state.sched = Some(sched);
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
#[no_mangle]
pub unsafe extern "system" fn Java_org_vitaslop_android_NativeBridge_nativeRunFrames(
    _env: JNIEnv,
    _class: JClass,
    max_frames: jlong,
    max_rounds: jlong,
) -> jint {
    let (code, error) = {
        let mut state = lock_bridge();
        if state.sched.is_none() {
            return 2;
        }
        let (report, exec) = {
            let sched = state.sched.as_mut().unwrap();
            let report = sched.run_frames(max_frames.max(0) as u64, max_rounds.max(0) as u64);
            let exec = sched.host().state.exec_request.take();
            (report, exec)
        };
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
        if let Some(mut old) = state.sched.take() {
            flush_save(&mut state.save, &mut old);
        }
        let game_dir = state.game_dir.clone();
        let version = state.version.clone();
        let input = state.input.clone();
        let audio_ring = state.audio_ring.clone();
        let renderer = state.renderer.clone();
        let cache = CompileCache::new_with_token(std::path::Path::new(&game_dir), "eboot.bin", &version);
        match boot_retail_exec(&game_dir, Box::new(AndroidWorld::new(input)), QUANTUM_FUEL, Some(&path), Some(&cache)) {
            Ok(mut next) => {
                next.host().state.audio = Box::new(JniAudioSink::new(audio_ring));
                install_completion_hook(&mut next, renderer);
                if let Some(save) = state.save.as_mut() {
                    if let Err(message) = save.restore(&mut next.host().state) {
                        tracing::warn!(target: "vitaslop::android", "save restore after LoadExec: {message}");
                    }
                }
                state.sched = Some(next);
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
#[no_mangle]
pub unsafe extern "system" fn Java_org_vitaslop_android_NativeBridge_nativePresent(
    mut env: JNIEnv,
    _class: JClass,
    surface: JObject,
    width: jint,
    height: jint,
) -> jboolean {
    let mut state = lock_bridge();
    let Some(sched) = state.sched.as_mut() else {
        return jboolean::from(false);
    };
    // Take this frame's scenes under the host lock, then release it before
    // any GPU work: the guest waits on the renderer under that lock.
    let (scenes, presents, display) = {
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
    let env_raw = env.get_raw() as *mut c_void;
    let surface_raw = surface.as_raw() as *mut c_void;
    let window = gfx::native_window_from_surface(env_raw, surface_raw);
    if window.is_null() {
        set_error(&mut state, "present: no native window for the surface".to_string());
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
                gfx::release_window(window);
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
    let BridgeState { sched, gfx, .. } = &mut *state;
    let (Some(sched), Some(gfx)) = (sched.as_mut(), gfx.as_mut()) else {
        return jboolean::from(false);
    };
    gfx.set_scaling(scaling);
    let ok = gfx.present(
        &scenes,
        &presents,
        display,
        fresh,
        |addr, len| sched.read_guest(addr, len),
        |addr, bytes| sched.write_guest(addr, bytes),
    );
    jboolean::from(ok)
}

/// Feed the pad frame Kotlin collected (sticks 0..255, 128 neutral).
#[no_mangle]
pub unsafe extern "system" fn Java_org_vitaslop_android_NativeBridge_nativeSetCtrl(
    _env: JNIEnv,
    _class: JClass,
    buttons: jint,
    lx: jint,
    ly: jint,
    rx: jint,
    ry: jint,
) {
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
#[no_mangle]
pub unsafe extern "system" fn Java_org_vitaslop_android_NativeBridge_nativeSetTouch(
    mut env: JNIEnv,
    _class: JClass,
    port: jint,
    points: JIntArray,
) {
    let Ok(len) = env.get_array_length(&points) else {
        return;
    };
    if len <= 0 {
        let state = lock_bridge();
        state.input.set_touch(port.max(0) as usize, vitaslop_runtime::TouchFrame::default());
        return;
    }
    let mut raw = vec![0i32; len as usize];
    if env.get_int_array_region(&points, 0, &mut raw).is_err() {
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
#[no_mangle]
pub unsafe extern "system" fn Java_org_vitaslop_android_NativeBridge_nativePause(
    _env: JNIEnv,
    _class: JClass,
) {
    let mut state = lock_bridge();
    let BridgeState { sched, save, .. } = &mut *state;
    if let Some(sched) = sched.as_mut() {
        sched.pause_guest();
        flush_save(save, sched);
    }
}

/// Resume the guest after a pause.
#[no_mangle]
pub unsafe extern "system" fn Java_org_vitaslop_android_NativeBridge_nativeResume(
    _env: JNIEnv,
    _class: JClass,
) {
    let mut state = lock_bridge();
    if let Some(sched) = state.sched.as_mut() {
        sched.resume_guest();
    }
}

/// Set one overridable knob; false when the name is not overridable.
#[no_mangle]
pub unsafe extern "system" fn Java_org_vitaslop_android_NativeBridge_nativeSetKnob(
    mut env: JNIEnv,
    _class: JClass,
    name: JString,
    value: JString,
) -> jboolean {
    let name = read_string(&mut env, &name);
    let value = read_string(&mut env, &value);
    jboolean::from(apply_knob(&name, &value))
}

/// Pull up to `max_samples` interleaved PCM samples into `out`.
/// Returns the sample count written, 0 when the ring is empty.
#[no_mangle]
pub unsafe extern "system" fn Java_org_vitaslop_android_NativeBridge_nativePollAudio(
    mut env: JNIEnv,
    _class: JClass,
    out: JShortArray,
    max_samples: jint,
) -> jint {
    let samples = {
        let state = lock_bridge();
        state.audio_ring.take(max_samples.max(0) as usize)
    };
    if samples.is_empty() {
        return 0;
    }
    if env.set_short_array_region(&out, 0, &samples).is_err() {
        return 0;
    }
    samples.len() as jint
}

/// Drop the scheduler and renderer, flush saves, release the surface.
#[no_mangle]
pub unsafe extern "system" fn Java_org_vitaslop_android_NativeBridge_nativeShutdown(
    _env: JNIEnv,
    _class: JClass,
) {
    let mut state = lock_bridge();
    if let Some(mut sched) = state.sched.take() {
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
#[no_mangle]
pub unsafe extern "system" fn Java_org_vitaslop_android_NativeBridge_nativeVersion<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
) -> JString<'local> {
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
#[no_mangle]
pub unsafe extern "system" fn Java_org_vitaslop_android_NativeBridge_nativeEngineInfo<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
) -> JString<'local> {
    let mut state = lock_bridge();
    let (frames, adapter) = match state.sched.as_ref() {
        Some(sched) => (
            sched.frames(),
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
#[no_mangle]
pub unsafe extern "system" fn Java_org_vitaslop_android_NativeBridge_nativeLastError<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
) -> JString<'local> {
    let state = lock_bridge();
    let message = state.last_error.clone();
    drop(state);
    new_string(&mut env, &message)
}
