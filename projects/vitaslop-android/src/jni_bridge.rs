//! Android implementation of the engine's `World` seam, fed by Kotlin.

use std::io::Read;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use vitaslop_runtime::world::{ImeDialogAnswer, TextKey};
use vitaslop_runtime::world::{CameraFrame, CameraRequest, HostNetwork, HostPower};
use vitaslop_runtime::{CtrlFrame, MotionFrame, TouchFrame, World};

/// The guest keyboard's longest text (`SceImeParam.maxTextLength` is capped
/// at this by the runtime), so this many Backspaces clear any entry it holds.
const IME_MAX_TEXT: usize = 2048;

/// The most keys held for a keyboard nobody is reading; the oldest are
/// dropped past it. Sized for a whole submitted entry (the clearing
/// Backspaces, the text and Enter) with room for a second one queued
/// before the guest polls.
const TEXT_QUEUE_MAX: usize = 2 * (2 * IME_MAX_TEXT + 1);

/// The keys one submitted entry becomes: clear whatever text the guest
/// already holds (the dialog shows an empty field, so the submission is the
/// whole entry, not an append), then the text itself, then Enter. Control
/// characters are dropped, as on the desktop, and the text is capped at the
/// guest's longest entry.
fn submit_keys(text: &str) -> Vec<TextKey> {
    let mut keys = vec![TextKey::Backspace; IME_MAX_TEXT];
    keys.extend(
        text.chars()
            .filter(|c| !c.is_control())
            .take(IME_MAX_TEXT)
            .map(TextKey::Char),
    );
    keys.push(TextKey::Enter);
    keys
}

/// Which guest text entry is open: the `sceIme` keyboard, typed into key
/// by key, or the `sceImeDialog` dialog, answered whole.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ImeSessionKind {
    Keyboard,
    Dialog,
}

/// Controller, touch and text state, written by the JNI setters and read by
/// the guest thread through `World::poll_ctrl` / `World::poll_touch` /
/// `World::poll_text`. The guest keyboard's open state travels the other
/// way: the run loop records it here after each chunk, so Kotlin can poll
/// it without taking the scheduler lock.
pub struct SharedInput {
    ctrl: Mutex<CtrlFrame>,
    touch: Mutex<[TouchFrame; 2]>,
    motion: Mutex<(MotionFrame, Instant)>,
    ime: Mutex<ImeState>,
    capture: Mutex<CaptureState>,
}

#[derive(Default)]
struct CaptureState {
    available: [bool; 3],
    camera_request: Option<CameraRequest>,
    camera_gen: u64,
    camera_frames: [Option<CameraFrame>; 2],
    camera_seq: u64,
    mic_freq: Option<u32>,
    mic_gen: u64,
    mic_ring: std::collections::VecDeque<i16>,
    power: HostPower,
    network: Option<HostNetwork>,
    photos: std::collections::VecDeque<(String, Vec<u8>)>,
    screenshots: u64,
}

/// Guest text-entry state under one lock, so checking a session and
/// admitting its answer or keys cannot be split by a session change.
#[derive(Default)]
struct ImeState {
    /// 0 while no guest text entry is open, else its session generation.
    generation: u64,
    /// Which text entry the open session is, so a submission routes to the
    /// dialog's answer slot or the keyboard's key queue.
    kind: Option<ImeSessionKind>,
    /// The runtime's own count of the open entry, so a reopen within one
    /// run chunk still gets a fresh generation.
    runtime_session: u64,
    /// The person's answer to the open `sceImeDialog`, taken by the guest
    /// thread through `World::poll_ime_dialog`.
    dialog_answer: Option<ImeDialogAnswer>,
    /// Keys queued for the guest keyboard's next `sceImeUpdate`.
    text: Vec<TextKey>,
    /// Sessions opened so far; only ever grows, so a generation is never
    /// reused across titles or a `sceAppMgrLoadExec` reboot.
    sessions: u64,
}

impl ImeState {
    /// Queue keys for the guest keyboard's next `sceImeUpdate`, as one batch
    /// so a submission is never split across updates.
    fn push_text(&mut self, keys: &[TextKey]) {
        let overflow = (self.text.len() + keys.len())
            .saturating_sub(TEXT_QUEUE_MAX)
            .min(self.text.len());
        if overflow > 0 {
            self.text.drain(..overflow);
        }
        self.text
            .extend_from_slice(&keys[..keys.len().min(TEXT_QUEUE_MAX)]);
    }
}

impl Default for SharedInput {
    fn default() -> Self {
        SharedInput {
            ctrl: Mutex::new(CtrlFrame::default()),
            touch: Mutex::new([TouchFrame::default(); 2]),
            motion: Mutex::new((MotionFrame::default(), Instant::now())),
            ime: Mutex::new(ImeState::default()),
            capture: Mutex::new(CaptureState::default()),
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

    pub fn set_motion(&self, frame: MotionFrame) {
        let mut motion = self.motion.lock().unwrap_or_else(|e| e.into_inner());
        *motion = (frame.sanitized(), Instant::now());
    }

    fn lock_ime(&self) -> MutexGuard<'_, ImeState> {
        self.ime.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Submit a whole text entry to the guest keyboard session the dialog
    /// was shown for (see [`submit_keys`]). A submission for a session that
    /// has since closed or been replaced is dropped, so a stale entry can
    /// never land in the next field the guest asks about.
    pub fn submit_text(&self, generation: u64, text: &str) {
        if generation == 0 {
            return;
        }
        let mut ime = self.lock_ime();
        if generation != ime.generation {
            return;
        }
        match ime.kind {
            Some(ImeSessionKind::Dialog) => {
                let text: String = text
                    .chars()
                    .filter(|c| !c.is_control())
                    .take(IME_MAX_TEXT)
                    .collect();
                ime.dialog_answer = Some(ImeDialogAnswer::Submitted(text));
            }
            Some(ImeSessionKind::Keyboard) => ime.push_text(&submit_keys(text)),
            None => {}
        }
    }

    /// Cancel guest text entry for that session: the dialog reports CLOSE;
    /// the keyboard sees Escape as `PRESS_CLOSE`.
    pub fn cancel_text(&self, generation: u64) {
        if generation == 0 {
            return;
        }
        let mut ime = self.lock_ime();
        if generation != ime.generation {
            return;
        }
        match ime.kind {
            Some(ImeSessionKind::Dialog) => {
                ime.dialog_answer = Some(ImeDialogAnswer::Canceled);
            }
            Some(ImeSessionKind::Keyboard) => ime.push_text(&[TextKey::Escape]),
            None => {}
        }
    }

    /// Record which guest text entry is open after a run chunk. A fresh
    /// opening gets the next generation; staying open keeps it, so Kotlin
    /// can tell a reopened entry from the one it already dismissed. The
    /// keyboard giving way to the dialog (or the reverse) within one chunk
    /// is a fresh opening too, and an answer or keys queued for the entry
    /// that closed are dropped with it.
    pub fn set_ime_session(&self, kind: Option<ImeSessionKind>, runtime_session: u64) {
        let mut ime = self.lock_ime();
        let fresh = kind != ime.kind || (kind.is_some() && runtime_session != ime.runtime_session);
        ime.runtime_session = runtime_session;
        if fresh {
            ime.dialog_answer = None;
            ime.text.clear();
            ime.kind = kind;
        }
        match kind {
            Some(_) if fresh || ime.generation == 0 => {
                ime.sessions = ime.sessions.wrapping_add(1);
                ime.generation = ime.sessions;
            }
            Some(_) => {}
            None => ime.generation = 0,
        }
    }

    /// The guest keyboard's session generation, 0 while it is closed.
    pub fn ime_generation(&self) -> u64 {
        self.lock_ime().generation
    }

    fn lock_capture(&self) -> MutexGuard<'_, CaptureState> {
        self.capture.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn set_availability(&self, front: bool, back: bool, mic: bool) {
        self.lock_capture().available = [front, back, mic];
    }

    /// [cameraGen, device, width, height, active, micGen, micFreq]
    pub fn capture_request(&self) -> [i32; 7] {
        let c = self.lock_capture();
        let (dev, w, h, active) = match c.camera_request {
            Some(r) => (r.device as i32, r.width as i32, r.height as i32, i32::from(r.active)),
            None => (-1, 0, 0, 0),
        };
        [
            c.camera_gen as i32,
            dev,
            w,
            h,
            active,
            c.mic_gen as i32,
            c.mic_freq.unwrap_or(0) as i32,
        ]
    }

    pub fn push_camera_frame(&self, device: usize, generation: u64, width: u32, height: u32, rgba: Vec<u8>) {
        let mut c = self.lock_capture();
        if generation != c.camera_gen || device > 1 {
            return;
        }
        if rgba.len() != (width as usize).saturating_mul(height as usize).saturating_mul(4) {
            return;
        }
        c.camera_seq += 1;
        let seq = c.camera_seq;
        c.camera_frames[device] = Some(CameraFrame {
            width,
            height,
            rgba,
            timestamp_us: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_micros() as u64)
                .unwrap_or(0),
            sequence: seq,
        });
    }

    pub fn push_mic(&self, generation: u64, samples: &[i16]) {
        let mut c = self.lock_capture();
        if generation != c.mic_gen {
            return;
        }
        c.mic_ring.extend(samples.iter().copied());
        while c.mic_ring.len() > 96_000 {
            c.mic_ring.pop_front();
        }
    }

    pub fn set_power(&self, power: HostPower) {
        self.lock_capture().power = power;
    }

    pub fn set_network(&self, network: Option<HostNetwork>) {
        self.lock_capture().network = network;
    }

    pub fn take_photo(&self) -> Option<(String, Vec<u8>)> {
        self.lock_capture().photos.pop_front()
    }

    pub fn take_screenshots(&self) -> u64 {
        let mut c = self.lock_capture();
        let n = c.screenshots;
        c.screenshots = 0;
        n
    }

    /// Zero pad and touch state, back to neutral sticks and no touches, and
    /// drop any queued text and keyboard session (a new title starts with
    /// no keyboard open). The session count is kept, so generations are
    /// never reused.
    pub fn clear(&self) {
        if let Ok(mut ctrl) = self.ctrl.lock() {
            *ctrl = CtrlFrame::default();
        }
        if let Ok(mut touch) = self.touch.lock() {
            *touch = [TouchFrame::default(); 2];
        }
        {
            let mut motion = self.motion.lock().unwrap_or_else(|e| e.into_inner());
            *motion = (MotionFrame::default(), Instant::now());
        }
        {
            let mut c = self.lock_capture();
            c.camera_request = None;
            c.camera_gen += 1;
            c.camera_frames = [None, None];
            c.mic_freq = None;
            c.mic_gen += 1;
            c.mic_ring.clear();
            c.photos.clear();
            c.screenshots = 0;
        }
        let mut ime = self.lock_ime();
        ime.text.clear();
        ime.generation = 0;
        ime.kind = None;
        ime.dialog_answer = None;
        ime.runtime_session = 0;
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
        self.input.ctrl.lock().map(|ctrl| *ctrl).unwrap_or_default()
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

    fn poll_motion(&mut self) -> MotionFrame {
        let motion = self
            .input
            .motion
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if motion.1.elapsed() > std::time::Duration::from_millis(750) {
            MotionFrame {
                quaternion: motion.0.quaternion,
                ..MotionFrame::default()
            }
        } else {
            motion.0
        }
    }

    fn poll_power(&mut self) -> HostPower {
        self.input.lock_capture().power
    }

    fn poll_network(&mut self) -> Option<HostNetwork> {
        self.input.lock_capture().network
    }

    fn camera_available(&mut self, device: u32) -> bool {
        self.input
            .lock_capture()
            .available
            .get(device as usize)
            .copied()
            .unwrap_or(false)
    }

    fn set_camera_request(&mut self, request: Option<CameraRequest>) {
        let mut c = self.input.lock_capture();
        if c.camera_request != request {
            c.camera_request = request;
            c.camera_gen += 1;
            c.camera_frames = [None, None];
        }
    }

    fn poll_camera(&mut self, device: u32) -> Option<CameraFrame> {
        self.input
            .lock_capture()
            .camera_frames
            .get(device as usize)
            .cloned()
            .flatten()
    }

    fn set_mic_request(&mut self, freq: Option<u32>) {
        let mut c = self.input.lock_capture();
        if c.mic_freq != freq {
            c.mic_freq = freq;
            c.mic_gen += 1;
            c.mic_ring.clear();
        }
    }

    fn mic_active(&mut self) -> bool {
        let c = self.input.lock_capture();
        c.available[2] && c.mic_freq.is_some()
    }

    fn poll_mic(&mut self, max_samples: usize) -> Vec<i16> {
        let mut c = self.input.lock_capture();
        let n = max_samples.min(c.mic_ring.len());
        c.mic_ring.drain(..n).collect()
    }

    fn submit_photo(&mut self, name: &str, bytes: &[u8]) -> bool {
        let mut c = self.input.lock_capture();
        if c.photos.len() >= 8 {
            return false;
        }
        c.photos.push_back((name.to_string(), bytes.to_vec()));
        true
    }

    fn request_screenshot(&mut self) -> bool {
        self.input.lock_capture().screenshots += 1;
        true
    }

    fn poll_text(&mut self) -> Vec<TextKey> {
        std::mem::take(&mut self.input.lock_ime().text)
    }

    fn poll_ime_dialog(&mut self) -> Option<ImeDialogAnswer> {
        self.input.lock_ime().dialog_answer.take()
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_submission_clears_then_types_then_enters() {
        let keys = submit_keys("Ali");
        assert_eq!(keys.len(), IME_MAX_TEXT + 4);
        assert!(
            keys[..IME_MAX_TEXT]
                .iter()
                .all(|k| *k == TextKey::Backspace)
        );
        assert_eq!(
            &keys[IME_MAX_TEXT..],
            &[
                TextKey::Char('A'),
                TextKey::Char('l'),
                TextKey::Char('i'),
                TextKey::Enter
            ]
        );
    }

    #[test]
    fn a_submission_drops_controls_and_caps_the_text() {
        let keys = submit_keys(&format!("a\nb\0{}", "x".repeat(IME_MAX_TEXT + 10)));
        // The clearing Backspaces, "ab", the capped run of x, Enter.
        assert_eq!(keys.len(), IME_MAX_TEXT + IME_MAX_TEXT + 1);
        assert_eq!(keys[IME_MAX_TEXT], TextKey::Char('a'));
        assert_eq!(keys[IME_MAX_TEXT + 1], TextKey::Char('b'));
        assert_eq!(keys[keys.len() - 1], TextKey::Enter);
    }

    #[test]
    fn the_world_drains_queued_text_once() {
        let input = Arc::new(SharedInput::default());
        let mut world = AndroidWorld::new(input.clone());
        assert!(world.poll_text().is_empty());
        input.set_ime_session(Some(ImeSessionKind::Keyboard), 1);
        let generation = input.ime_generation();
        input.submit_text(generation, "hi");
        input.cancel_text(generation);
        let keys = world.poll_text();
        assert_eq!(keys.len(), IME_MAX_TEXT + 4);
        assert_eq!(keys[keys.len() - 2], TextKey::Enter);
        assert_eq!(keys[keys.len() - 1], TextKey::Escape);
        assert!(world.poll_text().is_empty());
        // A stale session's entry is dropped, not queued for the next one.
        input.set_ime_session(None, 0);
        input.submit_text(generation, "late");
        input.cancel_text(generation);
        assert!(world.poll_text().is_empty());
    }

    #[test]
    fn keyboard_sessions_get_fresh_generations() {
        let input = SharedInput::default();
        assert_eq!(input.ime_generation(), 0);
        input.set_ime_session(Some(ImeSessionKind::Keyboard), 1);
        let first = input.ime_generation();
        assert_ne!(first, 0);
        input.set_ime_session(Some(ImeSessionKind::Keyboard), 1);
        assert_eq!(input.ime_generation(), first);
        input.set_ime_session(None, 0);
        assert_eq!(input.ime_generation(), 0);
        input.set_ime_session(Some(ImeSessionKind::Keyboard), 1);
        assert_ne!(input.ime_generation(), first);
        // Clearing for a new title closes the session without reusing it.
        let second = input.ime_generation();
        input.clear();
        assert_eq!(input.ime_generation(), 0);
        input.set_ime_session(Some(ImeSessionKind::Keyboard), 1);
        assert_ne!(input.ime_generation(), second);
    }

    #[test]
    fn a_dialog_session_takes_the_whole_answer_not_keys() {
        let input = Arc::new(SharedInput::default());
        let mut world = AndroidWorld::new(input.clone());
        input.set_ime_session(Some(ImeSessionKind::Dialog), 1);
        let generation = input.ime_generation();
        assert_ne!(generation, 0);
        assert_eq!(
            world.poll_ime_dialog(),
            None,
            "still in front of the person"
        );
        input.submit_text(generation, "Ali");
        assert_eq!(
            world.poll_ime_dialog(),
            Some(ImeDialogAnswer::Submitted("Ali".to_string()))
        );
        assert!(world.poll_text().is_empty(), "no keys queued for a dialog");
        // Cancel routes the same way, and a stale generation is dropped.
        input.cancel_text(generation);
        assert_eq!(world.poll_ime_dialog(), Some(ImeDialogAnswer::Canceled));
        input.set_ime_session(None, 0);
        input.submit_text(generation, "late");
        assert_eq!(world.poll_ime_dialog(), None);
        // The keyboard giving way to the dialog is a fresh session.
        input.set_ime_session(Some(ImeSessionKind::Keyboard), 1);
        let keyboard = input.ime_generation();
        input.set_ime_session(Some(ImeSessionKind::Dialog), 1);
        assert_ne!(input.ime_generation(), keyboard);
    }

    #[test]
    fn a_stale_answer_or_keys_cannot_cross_a_session_change() {
        fn race<A, B>(first: A, second: B)
        where
            A: FnOnce() + Send + 'static,
            B: FnOnce() + Send + 'static,
        {
            let barrier = Arc::new(std::sync::Barrier::new(2));
            let first_barrier = barrier.clone();
            let first = std::thread::spawn(move || {
                first_barrier.wait();
                first();
            });
            let second = std::thread::spawn(move || {
                barrier.wait();
                second();
            });
            first.join().unwrap();
            second.join().unwrap();
        }

        for iteration in 0..128 {
            let cancel = iteration % 2 == 1;

            // Whichever side wins, the old dialog's answer is either
            // dropped as stale or cleared by the fresh session.
            let input = Arc::new(SharedInput::default());
            let mut world = AndroidWorld::new(input.clone());
            input.set_ime_session(Some(ImeSessionKind::Dialog), 1);
            let generation = input.ime_generation();
            let answer_input = input.clone();
            let reopen_input = input.clone();
            race(
                move || {
                    if cancel {
                        answer_input.cancel_text(generation);
                    } else {
                        answer_input.submit_text(generation, "stale");
                    }
                },
                move || reopen_input.set_ime_session(Some(ImeSessionKind::Dialog), 2),
            );
            assert_ne!(input.ime_generation(), generation);
            assert_eq!(world.poll_ime_dialog(), None);

            // The same holds for keyboard keys racing a clear, checked
            // after the next keyboard session opens.
            let input = Arc::new(SharedInput::default());
            let mut world = AndroidWorld::new(input.clone());
            input.set_ime_session(Some(ImeSessionKind::Keyboard), 1);
            let generation = input.ime_generation();
            let keys_input = input.clone();
            let clear_input = input.clone();
            race(
                move || {
                    if cancel {
                        keys_input.cancel_text(generation);
                    } else {
                        keys_input.submit_text(generation, "stale");
                    }
                },
                move || clear_input.clear(),
            );
            input.set_ime_session(Some(ImeSessionKind::Keyboard), 1);
            assert!(world.poll_text().is_empty());

            // Keyboard keys racing a reopen in the same chunk are dropped
            // with the old session, not typed into the new field.
            let input = Arc::new(SharedInput::default());
            let mut world = AndroidWorld::new(input.clone());
            input.set_ime_session(Some(ImeSessionKind::Keyboard), 1);
            let generation = input.ime_generation();
            let keys_input = input.clone();
            let reopen_input = input.clone();
            race(
                move || {
                    if cancel {
                        keys_input.cancel_text(generation);
                    } else {
                        keys_input.submit_text(generation, "stale");
                    }
                },
                move || reopen_input.set_ime_session(Some(ImeSessionKind::Keyboard), 2),
            );
            assert_ne!(input.ime_generation(), generation);
            assert!(world.poll_text().is_empty());
        }
    }
}
