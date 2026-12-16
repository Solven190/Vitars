//! Android implementation of the engine's `World` seam, fed by Kotlin.

use std::io::Read;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use vitaslop_runtime::world::{
    CameraFrame, CameraRequest, CaptureCancel, HostNetwork, HostPower, ImeDialogAnswer,
    SaveDataDialogAnswer, ScreenshotConfig, TextKey,
};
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
    savedata: Mutex<SaveDataState>,
    capture: Mutex<CaptureState>,
}

pub const CAPTURE_RUNNING: u8 = 0;
pub const CAPTURE_DENIED: u8 = 1;
pub const CAPTURE_ERROR: u8 = 2;
pub const CAPTURE_STOPPED: u8 = 3;
const CAPTURE_UNKNOWN: u8 = 4;
const CAPTURE_TOKEN_MAX: usize = 256;
const CAPTURE_OUTCOME_RETAIN: Duration = Duration::from_secs(10);

#[derive(Clone, Copy, PartialEq, Eq)]
enum CaptureTokenState {
    Pending,
    Claimed,
    Completed(bool),
    Cancelled,
}

struct CaptureToken {
    state: CaptureTokenState,
    awaited: bool,
    finished_at: Option<Instant>,
}

#[derive(Default)]
struct CaptureState {
    available: [bool; 3],
    camera_request: Option<CameraRequest>,
    camera_gen: u64,
    camera_frames: [Option<CameraFrame>; 2],
    camera_seq: u64,
    camera_state: u8,
    camera_running_since: Option<Instant>,
    camera_last_frame_at: Option<Instant>,
    mic_freq: Option<u32>,
    mic_gen: u64,
    mic_ring: std::collections::VecDeque<i16>,
    mic_ring_start: u64,
    mic_total: u64,
    mic_ports: Vec<(i32, u32)>,
    mic_cursors: std::collections::HashMap<i32, u64>,
    mic_state: u8,
    power: HostPower,
    network: Option<HostNetwork>,
    photos: std::collections::VecDeque<(u64, String, Vec<u8>)>,
    screenshots: std::collections::VecDeque<(u64, ScreenshotConfig)>,
    capture_next_token: u64,
    capture_tokens: std::collections::HashMap<u64, CaptureToken>,
    capture_token_order: std::collections::VecDeque<u64>,
}

impl CaptureState {
    fn next_capture_token(&mut self) -> u64 {
        loop {
            self.capture_next_token = self.capture_next_token.wrapping_add(1);
            if self.capture_next_token == 0 {
                self.capture_next_token = 1;
            }
            if !self.capture_tokens.contains_key(&self.capture_next_token) {
                return self.capture_next_token;
            }
        }
    }

    fn evict_capture_tokens(&mut self) {
        self.capture_token_order
            .retain(|token| self.capture_tokens.contains_key(token));
        while self.capture_tokens.len() >= CAPTURE_TOKEN_MAX {
            let position = self.capture_token_order.iter().position(|old| {
                self.capture_tokens.get(old).is_some_and(|token| {
                    !token.awaited
                        && matches!(
                            token.state,
                            CaptureTokenState::Completed(_) | CaptureTokenState::Cancelled
                        )
                        && token
                            .finished_at
                            .is_some_and(|at| at.elapsed() >= CAPTURE_OUTCOME_RETAIN)
                })
            });
            let Some(position) = position else {
                break;
            };
            if let Some(old) = self.capture_token_order.remove(position) {
                self.capture_tokens.remove(&old);
            }
        }
    }

    fn register_capture_token(&mut self) -> Option<u64> {
        self.evict_capture_tokens();
        if self.capture_tokens.len() >= CAPTURE_TOKEN_MAX {
            return None;
        }
        let token = self.next_capture_token();
        self.capture_tokens.insert(
            token,
            CaptureToken {
                state: CaptureTokenState::Pending,
                awaited: false,
                finished_at: None,
            },
        );
        self.capture_token_order.push_back(token);
        Some(token)
    }

    fn record_capture_outcome(&mut self, token: u64, success: bool) {
        if let Some(entry) = self.capture_tokens.get_mut(&token)
            && matches!(
                entry.state,
                CaptureTokenState::Pending | CaptureTokenState::Claimed
            )
        {
            entry.state = CaptureTokenState::Completed(success);
            entry.finished_at = Some(Instant::now());
        }
        self.evict_capture_tokens();
    }

    fn capture_outcome(&mut self, token: u64) -> Option<bool> {
        match self.capture_tokens.get_mut(&token) {
            Some(entry) => match entry.state {
                CaptureTokenState::Completed(success) => {
                    self.capture_tokens.remove(&token);
                    Some(success)
                }
                CaptureTokenState::Cancelled => {
                    self.capture_tokens.remove(&token);
                    Some(false)
                }
                CaptureTokenState::Pending | CaptureTokenState::Claimed => {
                    entry.awaited = true;
                    None
                }
            },
            None => None,
        }
    }

    fn claim_capture(&mut self, token: u64) -> bool {
        match self.capture_tokens.get_mut(&token) {
            Some(entry) => match entry.state {
                CaptureTokenState::Pending => {
                    entry.state = CaptureTokenState::Claimed;
                    true
                }
                CaptureTokenState::Claimed => true,
                CaptureTokenState::Completed(_) | CaptureTokenState::Cancelled => false,
            },
            None => false,
        }
    }

    fn release_capture_claim(&mut self, token: u64) {
        if let Some(entry) = self.capture_tokens.get_mut(&token)
            && entry.state == CaptureTokenState::Claimed
        {
            entry.state = CaptureTokenState::Pending;
        }
    }

    fn cancel_capture(&mut self, token: u64) -> CaptureCancel {
        match self.capture_tokens.get_mut(&token) {
            Some(entry) => match entry.state {
                CaptureTokenState::Completed(success) => {
                    self.capture_tokens.remove(&token);
                    CaptureCancel::Outcome(success)
                }
                CaptureTokenState::Cancelled => {
                    self.capture_tokens.remove(&token);
                    CaptureCancel::Outcome(false)
                }
                CaptureTokenState::Pending => {
                    entry.state = CaptureTokenState::Cancelled;
                    entry.finished_at = Some(Instant::now());
                    self.photos.retain(|(queued, _, _)| *queued != token);
                    self.screenshots.retain(|(queued, _)| *queued != token);
                    CaptureCancel::Outcome(false)
                }
                CaptureTokenState::Claimed => {
                    entry.awaited = true;
                    CaptureCancel::InProgress
                }
            },
            None => CaptureCancel::Outcome(false),
        }
    }

    fn abandon_capture(&mut self, token: u64) -> bool {
        match self.capture_tokens.get_mut(&token) {
            Some(entry) => match entry.state {
                CaptureTokenState::Completed(success) => {
                    self.capture_tokens.remove(&token);
                    success
                }
                CaptureTokenState::Cancelled => {
                    self.capture_tokens.remove(&token);
                    false
                }
                CaptureTokenState::Pending | CaptureTokenState::Claimed => {
                    entry.state = CaptureTokenState::Cancelled;
                    entry.awaited = false;
                    entry.finished_at = Some(Instant::now());
                    self.photos.retain(|(queued, _, _)| *queued != token);
                    self.screenshots.retain(|(queued, _)| *queued != token);
                    false
                }
            },
            None => false,
        }
    }

    fn reset_mic_timeline(&mut self) {
        self.mic_ring.clear();
        self.mic_ring_start = 0;
        self.mic_total = 0;
        self.mic_cursors.clear();
    }

    fn refresh_mic_freq(&mut self) {
        let freq = self.mic_ports.iter().map(|(_, freq)| *freq).max();
        if freq != self.mic_freq {
            self.mic_freq = freq;
            self.mic_gen = self.mic_gen.wrapping_add(1);
            self.mic_state = CAPTURE_UNKNOWN;
            self.reset_mic_timeline();
            for (port, _) in &self.mic_ports {
                self.mic_cursors.insert(*port, 0);
            }
        }
    }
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

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SaveDataSlotRequest {
    pub id: i32,
    pub exists: bool,
    pub title: String,
    pub subtitle: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SaveDataDialogKind {
    List,
    Confirm,
}

impl SaveDataDialogKind {
    fn as_str(self) -> &'static str {
        match self {
            Self::List => "list",
            Self::Confirm => "confirm",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SaveDataDialogRequest {
    pub kind: SaveDataDialogKind,
    pub disp_type: i32,
    pub title: String,
    pub slots: Vec<SaveDataSlotRequest>,
}

#[derive(Default)]
struct SaveDataState {
    generation: u64,
    runtime_session: u64,
    request: Option<SaveDataDialogRequest>,
    answer: Option<SaveDataDialogAnswer>,
    sessions: u64,
}

impl Default for SharedInput {
    fn default() -> Self {
        SharedInput {
            ctrl: Mutex::new(CtrlFrame::default()),
            touch: Mutex::new([TouchFrame::default(); 2]),
            motion: Mutex::new((MotionFrame::default(), Instant::now())),
            ime: Mutex::new(ImeState::default()),
            savedata: Mutex::new(SaveDataState::default()),
            capture: Mutex::new(CaptureState {
                camera_state: CAPTURE_UNKNOWN,
                mic_state: CAPTURE_UNKNOWN,
                ..CaptureState::default()
            }),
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

    fn lock_savedata(&self) -> MutexGuard<'_, SaveDataState> {
        self.savedata.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn set_savedata_session(
        &self,
        request: Option<SaveDataDialogRequest>,
        runtime_session: u64,
    ) {
        let mut savedata = self.lock_savedata();
        let fresh = request.is_some()
            && (savedata.request.is_none() || runtime_session != savedata.runtime_session);
        savedata.runtime_session = runtime_session;
        if fresh {
            savedata.answer = None;
            savedata.sessions = savedata.sessions.wrapping_add(1);
            savedata.generation = savedata.sessions;
        }
        savedata.request = request;
        if savedata.request.is_none() {
            savedata.generation = 0;
            savedata.answer = None;
        }
    }

    pub fn savedata_request_json(&self) -> String {
        let savedata = self.lock_savedata();
        let Some(request) = &savedata.request else {
            return String::new();
        };
        serde_json::json!({
            "generation": savedata.generation,
            "kind": request.kind.as_str(),
            "dispType": request.disp_type,
            "title": request.title,
            "slots": request.slots.iter().map(|slot| serde_json::json!({
                "id": slot.id,
                "exists": slot.exists,
                "title": slot.title,
                "subtitle": slot.subtitle,
            })).collect::<Vec<_>>(),
        })
        .to_string()
    }

    pub fn answer_savedata(&self, generation: u64, answer: SaveDataDialogAnswer) {
        if generation == 0 {
            return;
        }
        let mut savedata = self.lock_savedata();
        if generation != savedata.generation {
            return;
        }
        if let SaveDataDialogAnswer::Selected(slot_id) = answer
            && !savedata
                .request
                .as_ref()
                .is_some_and(|request| request.slots.iter().any(|slot| slot.id == slot_id))
        {
            return;
        }
        savedata.answer = Some(answer);
    }

    fn lock_capture(&self) -> MutexGuard<'_, CaptureState> {
        self.capture.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn set_availability(&self, front: bool, back: bool, mic: bool) {
        self.lock_capture().available = [front, back, mic];
    }

    /// [cameraGen, device, width, height, active, micGen, micFreq, framerate]
    pub fn capture_request(&self) -> [i64; 8] {
        let c = self.lock_capture();
        let (dev, w, h, active, framerate) = match c.camera_request {
            Some(r) => (
                i64::from(r.device),
                i64::from(r.width),
                i64::from(r.height),
                i64::from(r.active),
                i64::from(r.framerate),
            ),
            None => (-1, 0, 0, 0, 0),
        };
        [
            c.camera_gen as i64,
            dev,
            w,
            h,
            active,
            c.mic_gen as i64,
            i64::from(c.mic_freq.unwrap_or(0)),
            framerate,
        ]
    }

    pub fn report_capture_state(&self, kind: u8, generation: u64, state: u8) {
        let mut c = self.lock_capture();
        match kind {
            0 if generation == c.camera_gen => {
                if state == CAPTURE_RUNNING && c.camera_state != CAPTURE_RUNNING {
                    c.camera_running_since = Some(Instant::now());
                    c.camera_last_frame_at = None;
                }
                c.camera_state = state;
                if state != CAPTURE_RUNNING {
                    c.camera_frames = [None, None];
                    c.camera_running_since = None;
                    c.camera_last_frame_at = None;
                }
            }
            1 if generation == c.mic_gen => {
                c.mic_state = state;
                if state != CAPTURE_RUNNING {
                    c.mic_ring.clear();
                    c.mic_ring_start = c.mic_total;
                    let total = c.mic_total;
                    for cursor in c.mic_cursors.values_mut() {
                        *cursor = total;
                    }
                }
            }
            _ => {}
        }
    }

    pub fn push_camera_frame(
        &self,
        device: usize,
        generation: u64,
        width: u32,
        height: u32,
        rgba: Vec<u8>,
    ) {
        let mut c = self.lock_capture();
        if generation != c.camera_gen || device > 1 {
            return;
        }
        if !c
            .camera_request
            .is_some_and(|r| r.active && r.device as usize == device)
        {
            return;
        }
        if rgba.len()
            != (width as usize)
                .saturating_mul(height as usize)
                .saturating_mul(4)
        {
            return;
        }
        c.camera_last_frame_at = Some(Instant::now());
        c.camera_seq = c.camera_seq.wrapping_add(1);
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
        let Some(freq) = c.mic_freq else { return };
        c.mic_ring.extend(samples.iter().copied());
        c.mic_total = c.mic_total.wrapping_add(samples.len() as u64);
        let cap = (freq as usize).saturating_mul(4).max(96_000);
        while c.mic_ring.len() > cap {
            c.mic_ring.pop_front();
            c.mic_ring_start = c.mic_ring_start.wrapping_add(1);
        }
    }

    pub fn set_power(&self, power: HostPower) {
        self.lock_capture().power = power;
    }

    pub fn set_network(&self, network: Option<HostNetwork>) {
        self.lock_capture().network = network;
    }

    pub fn take_photo(&self) -> Option<(u64, String, Vec<u8>)> {
        self.lock_capture().photos.pop_front()
    }

    pub fn take_screenshot(&self) -> Option<(u64, ScreenshotConfig)> {
        self.lock_capture().screenshots.pop_front()
    }

    pub fn requeue_photo(&self, item: (u64, String, Vec<u8>)) {
        self.lock_capture().photos.push_front(item);
    }

    pub fn requeue_screenshot(&self, item: (u64, ScreenshotConfig)) {
        self.lock_capture().screenshots.push_front(item);
    }

    pub fn report_capture_outcome(&self, token: u64, success: bool) {
        self.lock_capture().record_capture_outcome(token, success);
    }

    pub fn claim_capture(&self, token: u64) -> bool {
        self.lock_capture().claim_capture(token)
    }

    pub fn release_capture_claim(&self, token: u64) {
        self.lock_capture().release_capture_claim(token);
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
            c.camera_gen = c.camera_gen.wrapping_add(1);
            c.camera_frames = [None, None];
            c.camera_state = CAPTURE_UNKNOWN;
            c.camera_running_since = None;
            c.camera_last_frame_at = None;
            c.mic_freq = None;
            c.mic_gen = c.mic_gen.wrapping_add(1);
            c.mic_state = CAPTURE_UNKNOWN;
            c.mic_ports.clear();
            c.reset_mic_timeline();
            // Queued photo exports are finished images, not session state:
            // keep them for the next drain instead of dropping them on quit.
            // Screenshot requests name the old picture, so they do not carry;
            // their tokens complete as failed rather than pending forever.
            let dropped: Vec<u64> = c.screenshots.drain(..).map(|(token, _)| token).collect();
            for token in dropped {
                c.record_capture_outcome(token, false);
            }
        }
        let mut ime = self.lock_ime();
        ime.text.clear();
        ime.generation = 0;
        ime.kind = None;
        ime.dialog_answer = None;
        ime.runtime_session = 0;
        let mut savedata = self.lock_savedata();
        savedata.generation = 0;
        savedata.runtime_session = 0;
        savedata.request = None;
        savedata.answer = None;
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
        let motion = self.input.motion.lock().unwrap_or_else(|e| e.into_inner());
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
            c.camera_gen = c.camera_gen.wrapping_add(1);
            c.camera_frames = [None, None];
            c.camera_state = CAPTURE_UNKNOWN;
            c.camera_running_since = None;
            c.camera_last_frame_at = None;
        }
    }

    fn poll_camera(&mut self, device: u32) -> Option<CameraFrame> {
        let mut c = self.input.lock_capture();
        if !c
            .camera_request
            .is_some_and(|r| r.active && r.device == device)
        {
            return None;
        }
        c.camera_frames.get_mut(device as usize)?.take()
    }

    fn camera_failed(&mut self, device: u32) -> bool {
        let c = self.input.lock_capture();
        c.camera_request.is_some_and(|r| r.device == device)
            && matches!(c.camera_state, CAPTURE_DENIED | CAPTURE_ERROR)
    }

    fn camera_active(&mut self, device: u32) -> bool {
        let c = self.input.lock_capture();
        let Some(request) = c.camera_request.filter(|r| r.active && r.device == device) else {
            return false;
        };
        match c.camera_state {
            CAPTURE_DENIED | CAPTURE_ERROR | CAPTURE_STOPPED => false,
            CAPTURE_RUNNING => {
                let stall_ms = (4_000 / u64::from(request.framerate.max(1))).max(1_500);
                c.camera_last_frame_at
                    .or(c.camera_running_since)
                    .is_some_and(|at| at.elapsed() <= Duration::from_millis(stall_ms))
            }
            _ => true,
        }
    }

    fn mic_port_opened(&mut self, port: i32, freq: u32) {
        let mut c = self.input.lock_capture();
        c.mic_ports.retain(|(p, _)| *p != port);
        c.mic_ports.push((port, freq));
        let total = c.mic_total;
        c.mic_cursors.entry(port).or_insert(total);
        c.refresh_mic_freq();
    }

    fn mic_port_closed(&mut self, port: i32, _freq: u32) {
        let mut c = self.input.lock_capture();
        c.mic_ports.retain(|(p, _)| *p != port);
        c.mic_cursors.remove(&port);
        c.refresh_mic_freq();
    }

    fn mic_active(&mut self) -> bool {
        let c = self.input.lock_capture();
        c.available[2]
            && !matches!(
                c.mic_state,
                CAPTURE_DENIED | CAPTURE_ERROR | CAPTURE_STOPPED
            )
    }

    fn poll_mic(&mut self, port: i32, max_samples: usize, freq: u32) -> Vec<i16> {
        let mut c = self.input.lock_capture();
        let Some(capture_freq) = c.mic_freq else {
            return Vec::new();
        };
        if freq == 0 || capture_freq == 0 || max_samples == 0 {
            return Vec::new();
        }
        let total = c.mic_total;
        let ring_start = c.mic_ring_start;
        let cursor = c.mic_cursors.entry(port).or_insert(total);
        if *cursor < ring_start {
            *cursor = ring_start;
        }
        let start = *cursor;
        let needed = (max_samples as u64)
            .saturating_mul(u64::from(capture_freq))
            .div_ceil(u64::from(freq));
        let take = needed.min(total.saturating_sub(start));
        if take == 0 {
            return Vec::new();
        }
        let out_len = ((take * u64::from(freq)) / u64::from(capture_freq)) as usize;
        let out_len = out_len.min(max_samples);
        let base = (start - c.mic_ring_start) as usize;
        let mut out = Vec::with_capacity(out_len);
        for i in 0..out_len {
            let pos = (i as u64 * u64::from(capture_freq)) / u64::from(freq);
            let idx = base + (pos.min(take - 1) as usize);
            out.push(c.mic_ring.get(idx).copied().unwrap_or(0));
        }
        if let Some(cursor) = c.mic_cursors.get_mut(&port) {
            *cursor = start + take;
        }
        out
    }

    fn submit_photo_tracked(&mut self, name: &str, bytes: &[u8]) -> Option<u64> {
        let mut c = self.input.lock_capture();
        if c.photos.len() >= 8 {
            return None;
        }
        let token = c.register_capture_token()?;
        c.photos
            .push_back((token, name.to_string(), bytes.to_vec()));
        Some(token)
    }

    fn request_screenshot_tracked(&mut self, config: &ScreenshotConfig) -> Option<u64> {
        let mut c = self.input.lock_capture();
        if c.screenshots.len() >= 16 {
            return None;
        }
        let token = c.register_capture_token()?;
        c.screenshots.push_back((token, config.clone()));
        Some(token)
    }

    fn capture_outcome(&mut self, token: u64) -> Option<bool> {
        self.input.lock_capture().capture_outcome(token)
    }

    fn cancel_capture(&mut self, token: u64) -> CaptureCancel {
        self.input.lock_capture().cancel_capture(token)
    }

    fn abandon_capture(&mut self, token: u64) -> bool {
        self.input.lock_capture().abandon_capture(token)
    }

    fn poll_text(&mut self) -> Vec<TextKey> {
        std::mem::take(&mut self.input.lock_ime().text)
    }

    fn poll_ime_dialog(&mut self) -> Option<ImeDialogAnswer> {
        self.input.lock_ime().dialog_answer.take()
    }

    fn poll_savedata_dialog(&mut self) -> Option<SaveDataDialogAnswer> {
        self.input.lock_savedata().answer.take()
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
    fn a_savedata_choice_waits_and_stale_answers_are_dropped() {
        let input = Arc::new(SharedInput::default());
        let mut world = AndroidWorld::new(input.clone());
        let request = SaveDataDialogRequest {
            kind: SaveDataDialogKind::List,
            disp_type: 1,
            title: String::new(),
            slots: vec![SaveDataSlotRequest {
                id: 3,
                exists: false,
                title: String::new(),
                subtitle: String::new(),
            }],
        };
        input.set_savedata_session(Some(request.clone()), 1);
        assert_eq!(world.poll_savedata_dialog(), None);
        let json = input.savedata_request_json();
        assert!(json.contains("\"generation\":1"));
        assert!(json.contains("\"kind\":\"list\""));
        assert!(json.contains("\"id\":3"));
        input.answer_savedata(1, SaveDataDialogAnswer::Selected(9));
        assert_eq!(world.poll_savedata_dialog(), None, "unoffered slot");
        input.answer_savedata(1, SaveDataDialogAnswer::Selected(3));
        assert_eq!(
            world.poll_savedata_dialog(),
            Some(SaveDataDialogAnswer::Selected(3))
        );
        input.set_savedata_session(None, 0);
        input.answer_savedata(1, SaveDataDialogAnswer::Canceled);
        assert_eq!(world.poll_savedata_dialog(), None);
        input.set_savedata_session(Some(request), 2);
        assert!(input.savedata_request_json().contains("\"generation\":2"));
    }

    #[test]
    fn a_savedata_confirm_publishes_its_kind_and_validates_answers() {
        let input = Arc::new(SharedInput::default());
        let mut world = AndroidWorld::new(input.clone());
        let request = SaveDataDialogRequest {
            kind: SaveDataDialogKind::Confirm,
            disp_type: 1,
            title: String::new(),
            slots: vec![SaveDataSlotRequest {
                id: 7,
                exists: true,
                title: "Chapter One".to_string(),
                subtitle: String::new(),
            }],
        };
        input.set_savedata_session(Some(request.clone()), 1);
        let json = input.savedata_request_json();
        assert!(json.contains("\"kind\":\"confirm\""));
        assert!(json.contains("\"id\":7"));
        input.answer_savedata(1, SaveDataDialogAnswer::Selected(3));
        assert_eq!(world.poll_savedata_dialog(), None, "unoffered slot");
        input.answer_savedata(2, SaveDataDialogAnswer::Selected(7));
        assert_eq!(world.poll_savedata_dialog(), None, "stale generation");
        input.answer_savedata(1, SaveDataDialogAnswer::Selected(7));
        assert_eq!(
            world.poll_savedata_dialog(),
            Some(SaveDataDialogAnswer::Selected(7))
        );
        input.set_savedata_session(None, 0);
        input.set_savedata_session(Some(request), 2);
        input.answer_savedata(2, SaveDataDialogAnswer::Canceled);
        assert_eq!(
            world.poll_savedata_dialog(),
            Some(SaveDataDialogAnswer::Canceled)
        );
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

    #[test]
    fn camera_frames_are_consumed_once_and_denial_fails_the_device() {
        let input = Arc::new(SharedInput::default());
        let mut world = AndroidWorld::new(input.clone());
        input.set_availability(true, true, true);
        world.set_camera_request(Some(CameraRequest {
            device: 0,
            width: 2,
            height: 1,
            active: true,
            framerate: 30,
        }));
        let request = input.capture_request();
        let generation = request[0] as u64;
        assert_eq!(request[7], 30);
        input.push_camera_frame(0, generation, 2, 1, vec![0; 8]);
        let frame = world.poll_camera(0).expect("first frame");
        assert_eq!(frame.sequence, 1);
        assert!(world.poll_camera(0).is_none(), "same frame twice");
        input.report_capture_state(0, generation.wrapping_add(1), CAPTURE_DENIED);
        assert!(!world.camera_failed(0), "stale generation report");
        input.push_camera_frame(0, generation, 2, 1, vec![0; 8]);
        input.report_capture_state(0, generation, CAPTURE_DENIED);
        assert!(world.camera_failed(0));
        assert!(world.poll_camera(0).is_none(), "queued frame after denial");
        world.set_camera_request(None);
        assert!(!world.camera_failed(0));
    }

    #[test]
    fn mic_ports_at_different_rates_read_the_same_timeline() {
        let input = Arc::new(SharedInput::default());
        let mut world = AndroidWorld::new(input.clone());
        input.set_availability(false, false, true);
        world.mic_port_opened(0x100, 8_000);
        world.mic_port_opened(0x101, 48_000);
        let request = input.capture_request();
        assert_eq!(request[6], 48_000);
        let generation = request[5] as u64;
        let samples: Vec<i16> = (0..48_000).map(|i| (i % 30_000) as i16).collect();
        input.push_mic(generation, &samples);
        assert_eq!(world.poll_mic(0x101, 480, 48_000).len(), 480);
        let low = world.poll_mic(0x100, 80, 8_000);
        assert_eq!(low.len(), 80);
        assert_eq!(low[1], 6);
        world.mic_port_closed(0x101, 48_000);
        let request = input.capture_request();
        assert_eq!(request[6], 8_000);
        assert_ne!(request[5] as u64, generation);
        input.push_mic(request[5] as u64, &[7; 800]);
        assert_eq!(world.poll_mic(0x100, 80, 8_000), vec![7; 80]);
        input.report_capture_state(1, request[5] as u64, CAPTURE_DENIED);
        assert!(!world.mic_active());
        world.mic_port_closed(0x100, 8_000);
        assert!(world.mic_active(), "denial clears with the last port");
    }

    #[test]
    fn clear_keeps_photo_exports_and_drops_screenshot_requests() {
        let input = Arc::new(SharedInput::default());
        let mut world = AndroidWorld::new(input.clone());
        let photo_token = world.submit_photo_tracked("a.jpg", &[1, 2, 3]).unwrap();
        let shot_token = world
            .request_screenshot_tracked(&ScreenshotConfig {
                photo_title: Some("Title".to_string()),
                notification: true,
                ..ScreenshotConfig::default()
            })
            .unwrap();
        assert_ne!(photo_token, shot_token);
        assert_eq!(world.capture_outcome(photo_token), None);
        input.clear();
        assert_eq!(world.capture_outcome(shot_token), Some(false));
        assert!(input.take_screenshot().is_none());
        let (token, name, bytes) = input.take_photo().unwrap();
        assert_eq!(
            (token, name.as_str(), bytes),
            (photo_token, "a.jpg", vec![1, 2, 3])
        );
        input.report_capture_outcome(photo_token, true);
        assert_eq!(world.capture_outcome(photo_token), Some(true));
        for _ in 0..16 {
            assert!(world.request_screenshot());
        }
        assert!(!world.request_screenshot());
    }

    #[test]
    fn camera_active_tracks_host_stopped_and_stalled() {
        let input = Arc::new(SharedInput::default());
        let mut world = AndroidWorld::new(input.clone());
        input.set_availability(true, true, true);
        world.set_camera_request(Some(CameraRequest {
            device: 0,
            width: 2,
            height: 1,
            active: true,
            framerate: 30,
        }));
        let generation = input.capture_request()[0] as u64;
        assert!(world.camera_active(0));
        input.report_capture_state(0, generation, CAPTURE_STOPPED);
        assert!(!world.camera_active(0));
        input.report_capture_state(0, generation, CAPTURE_RUNNING);
        assert!(world.camera_active(0));
        input.push_camera_frame(0, generation, 2, 1, vec![0; 8]);
        assert!(world.camera_active(0));
        input.lock_capture().camera_last_frame_at = Some(Instant::now() - Duration::from_secs(2));
        assert!(!world.camera_active(0));
        input.report_capture_state(0, generation, CAPTURE_DENIED);
        assert!(!world.camera_active(0));
    }

    #[test]
    fn capture_cancel_only_cancels_unclaimed_work() {
        let input = Arc::new(SharedInput::default());
        let mut world = AndroidWorld::new(input.clone());
        let pending = world.submit_photo_tracked("a.jpg", &[1]).unwrap();
        assert_eq!(world.capture_outcome(pending), None);
        assert_eq!(world.cancel_capture(pending), CaptureCancel::Outcome(false));
        assert!(input.take_photo().is_none());
        assert!(!input.claim_capture(pending));
        input.report_capture_outcome(pending, true);
        assert_eq!(world.capture_outcome(pending), Some(false));

        let claimed = world
            .request_screenshot_tracked(&ScreenshotConfig::default())
            .unwrap();
        assert!(input.claim_capture(claimed));
        assert_eq!(world.cancel_capture(claimed), CaptureCancel::InProgress);
        input.release_capture_claim(claimed);
        assert_eq!(world.cancel_capture(claimed), CaptureCancel::Outcome(false));
        assert!(input.take_screenshot().is_none());

        let completed = world.submit_photo_tracked("b.jpg", &[2]).unwrap();
        assert!(input.claim_capture(completed));
        input.report_capture_outcome(completed, true);
        input.report_capture_outcome(completed, false);
        assert_eq!(
            world.cancel_capture(completed),
            CaptureCancel::Outcome(true)
        );
    }

    #[test]
    fn abandoning_claimed_capture_ignores_the_late_ack() {
        let input = Arc::new(SharedInput::default());
        let mut world = AndroidWorld::new(input.clone());
        let claimed = world
            .request_screenshot_tracked(&ScreenshotConfig::default())
            .unwrap();
        assert!(input.claim_capture(claimed));
        assert_eq!(world.capture_outcome(claimed), None);
        assert_eq!(world.cancel_capture(claimed), CaptureCancel::InProgress);
        assert!(!world.abandon_capture(claimed));
        input.report_capture_outcome(claimed, true);
        assert_eq!(world.capture_outcome(claimed), Some(false));
        assert!(!input.claim_capture(claimed));
    }

    #[test]
    fn capture_outcome_eviction_keeps_awaited_and_young() {
        let mut state = CaptureState {
            camera_state: CAPTURE_UNKNOWN,
            mic_state: CAPTURE_UNKNOWN,
            ..CaptureState::default()
        };
        let awaited = state.register_capture_token().unwrap();
        state.capture_tokens.get_mut(&awaited).unwrap().awaited = true;
        state.record_capture_outcome(awaited, true);
        for _ in 1..CAPTURE_TOKEN_MAX {
            let token = state.register_capture_token().unwrap();
            state.record_capture_outcome(token, false);
            state.capture_tokens.get_mut(&token).unwrap().finished_at =
                Some(Instant::now() - Duration::from_secs(11));
        }
        assert!(state.register_capture_token().is_some());
        for entry in state.capture_tokens.values_mut() {
            if matches!(entry.state, CaptureTokenState::Completed(_)) {
                entry.finished_at = Some(Instant::now());
            }
        }
        assert!(state.register_capture_token().is_none());
        assert_eq!(state.capture_outcome(awaited), Some(true));
    }
}
