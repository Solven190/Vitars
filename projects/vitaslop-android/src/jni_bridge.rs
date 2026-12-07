//! Android implementation of the engine's `World` seam, fed by Kotlin.

use std::io::Read;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use vitaslop_runtime::{CtrlFrame, TouchFrame, World};

/// Controller and touch state, written by the JNI setters and read by the
/// guest thread through `World::poll_ctrl` / `World::poll_touch`.
pub struct SharedInput {
    buttons: AtomicU32,
    lx: AtomicU8,
    ly: AtomicU8,
    rx: AtomicU8,
    ry: AtomicU8,
    touch: Mutex<[TouchFrame; 2]>,
}

impl Default for SharedInput {
    fn default() -> Self {
        SharedInput {
            buttons: AtomicU32::new(0),
            lx: AtomicU8::new(128),
            ly: AtomicU8::new(128),
            rx: AtomicU8::new(128),
            ry: AtomicU8::new(128),
            touch: Mutex::new([TouchFrame::default(); 2]),
        }
    }
}

impl SharedInput {
    /// Latest pad frame from Kotlin (sticks 0..255, 128 neutral).
    pub fn set_ctrl(&self, buttons: u32, lx: u8, ly: u8, rx: u8, ry: u8) {
        self.buttons.store(buttons, Ordering::Relaxed);
        self.lx.store(lx, Ordering::Relaxed);
        self.ly.store(ly, Ordering::Relaxed);
        self.rx.store(rx, Ordering::Relaxed);
        self.ry.store(ry, Ordering::Relaxed);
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
        self.buttons.store(0, Ordering::Relaxed);
        self.lx.store(128, Ordering::Relaxed);
        self.ly.store(128, Ordering::Relaxed);
        self.rx.store(128, Ordering::Relaxed);
        self.ry.store(128, Ordering::Relaxed);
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
        CtrlFrame {
            buttons: self.input.buttons.load(Ordering::Relaxed),
            lx: self.input.lx.load(Ordering::Relaxed),
            ly: self.input.ly.load(Ordering::Relaxed),
            rx: self.input.rx.load(Ordering::Relaxed),
            ry: self.input.ry.load(Ordering::Relaxed),
        }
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
