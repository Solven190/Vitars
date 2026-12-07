//! Android implementation of the engine's `World` seam, fed by Kotlin.

use std::io::Read;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use vitaslop_runtime::{CtrlFrame, TouchFrame, World};

/// Controller and touch state, written by the JNI setters and read by the
/// guest thread through `World::poll_ctrl` / `World::poll_touch`.
pub struct SharedInput {
    ctrl: Mutex<CtrlFrame>,
    touch: Mutex<[TouchFrame; 2]>,
}

impl Default for SharedInput {
    fn default() -> Self {
        SharedInput {
            ctrl: Mutex::new(CtrlFrame::default()),
            touch: Mutex::new([TouchFrame::default(); 2]),
        }
    }
}

impl SharedInput {
    /// Latest pad frame from Kotlin (sticks 0..255, 128 neutral).
    pub fn set_ctrl(&self, buttons: u32, lx: u8, ly: u8, rx: u8, ry: u8) {
        if let Ok(mut ctrl) = self.ctrl.lock() {
            *ctrl = CtrlFrame {
                buttons,
                lx,
                ly,
                rx,
                ry,
            };
        }
    }

    /// Latest touch frame for a panel (port 0 front, 1 back).
    pub fn set_touch(&self, port: usize, frame: TouchFrame) {
        if port >= 2 {
            return;
        }
        if let Ok(mut touch) = self.touch.lock() {
            touch[port] = frame;
        }
    }

    /// Zero pad and touch state, back to neutral sticks and no touches.
    pub fn clear(&self) {
        if let Ok(mut ctrl) = self.ctrl.lock() {
            *ctrl = CtrlFrame::default();
        }
        if let Ok(mut touch) = self.touch.lock() {
            *touch = [TouchFrame::default(); 2];
        }
    }
}

/// The `World` the guest observes on Android.
pub struct AndroidWorld {
    input: Arc<SharedInput>,
    start: Instant,
    urandom: Mutex<Option<std::fs::File>>,
    fallback_seed: AtomicU64,
}

impl AndroidWorld {
    /// New world fed by `input`; the monotonic clock starts here.
    pub fn new(input: Arc<SharedInput>) -> Self {
        let seed = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0x9e37_79b9_7f4a_7c15);
        AndroidWorld {
            input,
            start: Instant::now(),
            urandom: Mutex::new(std::fs::File::open("/dev/urandom").ok()),
            fallback_seed: AtomicU64::new(seed | 1),
        }
    }

    /// Fallback entropy when `/dev/urandom` cannot be opened.
    fn fallback_random(&self, buf: &mut [u8]) {
        let mut state = self.fallback_seed.load(Ordering::Relaxed);
        for chunk in buf.chunks_mut(8) {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            self.fallback_seed.store(state, Ordering::Relaxed);
            chunk.copy_from_slice(&state.to_le_bytes()[..chunk.len()]);
        }
    }
}

impl World for AndroidWorld {
    fn monotonic_us(&mut self) -> u64 {
        self.start.elapsed().as_micros() as u64
    }

    fn wall_us(&mut self) -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_micros() as u64)
            .unwrap_or(0)
    }

    fn poll_ctrl(&mut self, port: u32) -> CtrlFrame {
        if port != 0 {
            return CtrlFrame::default();
        }
        self.input
            .ctrl
            .lock()
            .map(|ctrl| *ctrl)
            .unwrap_or_default()
    }

    fn poll_touch(&mut self, port: u32) -> TouchFrame {
        if port > 1 {
            return TouchFrame::default();
        }
        self.input
            .touch
            .lock()
            .map(|touch| touch[port as usize])
            .unwrap_or_default()
    }

    fn fill_random(&mut self, buf: &mut [u8]) {
        if buf.is_empty() {
            return;
        }
        let mut guard = self.urandom.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(file) = guard.as_mut()
            && file.read_exact(buf).is_ok()
        {
            return;
        }
        drop(guard);
        self.fallback_random(buf);
    }
}
