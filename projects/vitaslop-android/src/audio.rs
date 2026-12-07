//! PCM sink: guest ports resampled to the device rate and queued for Kotlin.
//!
//! Audio flows one way: the guest thread submits grains here, Kotlin pulls
//! them through `nativePollAudio` and writes them to its AudioTrack. No JNI
//! call is ever made from the guest thread.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use vitaslop_runtime::{AudioFormat, AudioSink};

/// The rate and channel count Kotlin's AudioTrack runs at; the sink resamples
/// every guest port to this.
pub const DEVICE_SAMPLE_RATE: u32 = 48_000;
pub const DEVICE_CHANNELS: u32 = 2;

/// Ring capacity in samples (2 s of stereo at the device rate). Past it the
/// oldest samples are dropped and counted, never blocking the guest.
const RING_CAP_SAMPLES: usize = 192_000;

/// Shared PCM queue between the guest thread and the JNI poll.
pub struct AudioRing {
    queue: Mutex<VecDeque<i16>>,
    dropped: AtomicU64,
    underruns: AtomicU64,
}

impl Default for AudioRing {
    fn default() -> Self {
        AudioRing {
            queue: Mutex::new(VecDeque::new()),
            dropped: AtomicU64::new(0),
            underruns: AtomicU64::new(0),
        }
    }
}

impl AudioRing {
    /// Append samples, dropping the oldest past capacity.
    pub fn push(&self, samples: &[i16]) {
        let Ok(mut queue) = self.queue.lock() else {
            return;
        };
        queue.extend(samples.iter().copied());
        if queue.len() > RING_CAP_SAMPLES {
            let excess = queue.len() - RING_CAP_SAMPLES;
            queue.drain(..excess);
            self.dropped.fetch_add(excess as u64, Ordering::Relaxed);
        }
    }

    /// Take up to `max` samples for playback.
    pub fn take(&self, max: usize) -> Vec<i16> {
        let Ok(mut queue) = self.queue.lock() else {
            return Vec::new();
        };
        if queue.is_empty() {
            self.underruns.fetch_add(1, Ordering::Relaxed);
            return Vec::new();
        }
        let take = max.min(queue.len());
        queue.drain(..take).collect()
    }

    /// Drop the queued samples and reset the counters.
    pub fn clear(&self) {
        if let Ok(mut queue) = self.queue.lock() {
            queue.clear();
        }
        self.dropped.store(0, Ordering::Relaxed);
        self.underruns.store(0, Ordering::Relaxed);
    }

    /// Samples dropped to overflow since the last clear.
    pub fn dropped(&self) -> u64 {
        self.dropped.load(Ordering::Relaxed)
    }

    /// Empty polls since the last clear.
    pub fn underruns(&self) -> u64 {
        self.underruns.load(Ordering::Relaxed)
    }
}

/// One open guest port, with its resampler position.
struct Port {
    id: i32,
    channels: usize,
    sample_rate: u32,
    pos: f64,
}

/// `AudioSink` over the shared ring, resampling to the device rate.
pub struct JniAudioSink {
    ring: Arc<AudioRing>,
    ports: Vec<Port>,
    next_port: i32,
    scratch: Vec<i16>,
}

impl JniAudioSink {
    /// New sink writing into `ring`.
    pub fn new(ring: Arc<AudioRing>) -> Self {
        JniAudioSink {
            ring,
            ports: Vec::new(),
            next_port: 0,
            scratch: Vec::new(),
        }
    }
}

impl AudioSink for JniAudioSink {
    fn open_port(&mut self, format: AudioFormat) -> i32 {
        if format.sample_rate == 0 || format.channels == 0 {
            return -1;
        }
        let id = self.next_port;
        self.next_port += 1;
        self.ports.push(Port {
            id,
            channels: format.channels as usize,
            sample_rate: format.sample_rate,
            pos: 0.0,
        });
        id
    }

    fn submit(&mut self, port: i32, pcm: &[i16]) {
        let Some(p) = self.ports.iter_mut().find(|p| p.id == port) else {
            return;
        };
        let src_ch = p.channels.max(1);
        let src_rate = p.sample_rate;
        if src_rate == 0 || pcm.len() < src_ch {
            return;
        }
        let ratio = src_rate as f64 / DEVICE_SAMPLE_RATE as f64;
        let src_frames = pcm.len() / src_ch;
        let out_frames = (((src_frames as f64) - p.pos) / ratio).ceil().max(0.0) as usize;
        let mut pos = p.pos;
        self.scratch.clear();
        self.scratch.reserve(out_frames * DEVICE_CHANNELS as usize);
        for _ in 0..out_frames {
            let i = pos as usize;
            let frac = (pos - i as f64) as f32;
            for c in 0..DEVICE_CHANNELS as usize {
                let sc = c % src_ch;
                let last = pcm
                    .get((src_frames - 1) * src_ch + sc)
                    .copied()
                    .unwrap_or(0);
                let a = pcm.get(i * src_ch + sc).copied().unwrap_or(last) as f32;
                let b = pcm.get((i + 1) * src_ch + sc).copied().map_or(a, f32::from);
                let out = (a + (b - a) * frac) / 32768.0;
                self.scratch
                    .push(out.clamp(-1.0, 1.0 - f32::EPSILON).mul_add(32767.0, 0.0) as i16);
            }
            pos += ratio;
        }
        self.ring.push(&self.scratch);
        if let Some(p) = self.ports.iter_mut().find(|p| p.id == port) {
            p.pos = pos - src_frames as f64;
        }
    }

    fn close_port(&mut self, port: i32) {
        self.ports.retain(|p| p.id != port);
    }
}
