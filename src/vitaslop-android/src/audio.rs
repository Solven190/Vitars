//! PCM sink: guest ports resampled to the device rate and mixed for Kotlin.
//!
//! Audio flows one way: the guest thread submits grains here, Kotlin pulls
//! them through `nativePollAudio` and writes them to its AudioTrack. No JNI
//! call is ever made from the guest thread.
//!
//! Ports play at the same time, so each port has an absolute frame cursor in
//! the shared ring. A grain is summed at that cursor instead of appended
//! after another port's grain. Samples stay in f32 until Kotlin takes them;
//! clipping once at that point preserves headroom for a later port to add or
//! cancel signal in the same frame.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use vitaslop_runtime::{AudioFormat, AudioSink};

/// The rate and channel count Kotlin's AudioTrack runs at; the sink resamples
/// every guest port to this.
pub const DEVICE_SAMPLE_RATE: u32 = 48_000;
pub const DEVICE_CHANNELS: u32 = 2;

/// Ring capacity in frames (2 s at the device rate). Past it, a grain is
/// truncated and counted rather than blocking the guest.
const RING_CAP_FRAMES: usize = DEVICE_SAMPLE_RATE as usize * 2;
const DEVICE_CHANNELS_USIZE: usize = DEVICE_CHANNELS as usize;

struct RingState {
    samples: Vec<f32>,
    read: u64,
    write: u64,
    started: bool,
    starved: bool,
}

impl RingState {
    fn capacity_frames(&self) -> u64 {
        (self.samples.len() / DEVICE_CHANNELS_USIZE) as u64
    }

    fn slot(&self, frame: u64) -> usize {
        (frame % self.capacity_frames()) as usize * DEVICE_CHANNELS_USIZE
    }
}

/// Shared mixed PCM ring between the guest thread and the JNI poll.
pub struct AudioRing {
    state: Mutex<RingState>,
    dropped: AtomicU64,
    underruns: AtomicU64,
}

impl Default for AudioRing {
    fn default() -> Self {
        Self::with_capacity(RING_CAP_FRAMES)
    }
}

impl AudioRing {
    fn with_capacity(capacity_frames: usize) -> Self {
        AudioRing {
            state: Mutex::new(RingState {
                samples: vec![0.0; capacity_frames * DEVICE_CHANNELS_USIZE],
                read: 0,
                write: 0,
                started: false,
                starved: false,
            }),
            dropped: AtomicU64::new(0),
            underruns: AtomicU64::new(0),
        }
    }

    fn lock_state(&self) -> MutexGuard<'_, RingState> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The frame a newly opened port joins at.
    fn frontier(&self) -> u64 {
        self.lock_state().write
    }

    fn capacity_frames(&self) -> usize {
        self.lock_state().capacity_frames() as usize
    }

    /// Sum one resampled grain at `cursor` and return the port's next cursor.
    /// `samples` may hold only the first ring-capacity frames of a longer
    /// grain; `frames` is the grain's full length for cursor and drop counts.
    fn publish(&self, cursor: u64, samples: &[f32], frames: u64) -> u64 {
        let sample_frames = (samples.len() / DEVICE_CHANNELS_USIZE) as u64;
        if frames == 0 {
            return cursor;
        }

        let mut state = self.lock_state();
        let capacity = state.capacity_frames();
        if capacity == 0 {
            self.dropped
                .fetch_add(frames * DEVICE_CHANNELS as u64, Ordering::Relaxed);
            return cursor.saturating_add(frames);
        }

        // A port behind the consumer rejoins at the read cursor. A port at
        // least one whole ring ahead can never land at its old cursor, so it
        // rejoins at the frontier instead of staying silent.
        let mut at = cursor.max(state.read);
        if at - state.read >= capacity {
            if state.write - state.read >= capacity {
                // Ring full: drop this grain rather than mixing over queued
                // audio; the port rejoins at the frontier for its next grain.
                self.dropped
                    .fetch_add(frames * DEVICE_CHANNELS as u64, Ordering::Relaxed);
                return state.write;
            }
            at = state.write;
        }

        let free = capacity - (at - state.read);
        let take = frames.min(free).min(sample_frames);
        if take < frames {
            self.dropped
                .fetch_add((frames - take) * DEVICE_CHANNELS as u64, Ordering::Relaxed);
        }
        if take == 0 {
            return at.saturating_add(frames);
        }

        // A cursor past the frontier leaves a silent gap, never stale ring
        // samples from an earlier wrap.
        if at > state.write {
            for frame in state.write..at {
                let slot = state.slot(frame);
                state.samples[slot] = 0.0;
                state.samples[slot + 1] = 0.0;
            }
        }

        let overlap = if state.write > at {
            take.min(state.write - at)
        } else {
            0
        };
        for frame in 0..take {
            let slot = state.slot(at + frame);
            let source = frame as usize * DEVICE_CHANNELS_USIZE;
            for channel in 0..DEVICE_CHANNELS_USIZE {
                let sample = samples[source + channel];
                state.samples[slot + channel] = if frame < overlap {
                    state.samples[slot + channel] + sample
                } else {
                    sample
                };
            }
        }

        let end = at + take;
        if end > state.write {
            state.write = end;
        }
        state.started = true;
        state.starved = false;
        at.saturating_add(frames)
    }

    /// Take up to `max` interleaved samples, always as whole stereo frames.
    pub fn take(&self, max: usize) -> Vec<i16> {
        let max_frames = (max / DEVICE_CHANNELS_USIZE) as u64;
        if max_frames == 0 {
            return Vec::new();
        }

        let mut state = self.lock_state();
        let available = state.write - state.read;
        if available == 0 {
            // Silence before the first grain is boot time, not an underrun.
            // Count one occurrence per starvation, not one per empty poll.
            if state.started && !state.starved {
                state.starved = true;
                self.underruns.fetch_add(1, Ordering::Relaxed);
            }
            return Vec::new();
        }

        let take = max_frames.min(available);
        let mut out = Vec::with_capacity(take as usize * DEVICE_CHANNELS_USIZE);
        for frame in 0..take {
            let slot = state.slot(state.read + frame);
            for channel in 0..DEVICE_CHANNELS_USIZE {
                let mixed = state.samples[slot + channel];
                state.samples[slot + channel] = 0.0;
                out.push(mixed_to_i16(mixed));
            }
        }
        state.read += take;
        out
    }

    /// Drop the queued samples and reset the counters.
    pub fn clear(&self) {
        let mut state = self.lock_state();
        state.samples.fill(0.0);
        state.read = 0;
        state.write = 0;
        state.started = false;
        state.starved = false;
        self.dropped.store(0, Ordering::Relaxed);
        self.underruns.store(0, Ordering::Relaxed);
    }

    /// Samples dropped to overflow since the last clear.
    pub fn dropped(&self) -> u64 {
        self.dropped.load(Ordering::Relaxed)
    }

    /// Starvation occurrences after audio started, since the last clear.
    pub fn underruns(&self) -> u64 {
        self.underruns.load(Ordering::Relaxed)
    }
}

fn mixed_to_i16(sample: f32) -> i16 {
    // The asymmetric upper bound makes an unmixed i16 round-trip exactly.
    (sample.clamp(-1.0, 32_767.0 / 32_768.0) * 32_768.0).round() as i16
}

/// One open guest port, with its resampler position and ring cursor.
struct Port {
    id: i32,
    channels: usize,
    sample_rate: u32,
    pos: f64,
    cursor: u64,
}

/// `AudioSink` over the shared ring, resampling to the device rate.
pub struct JniAudioSink {
    ring: Arc<AudioRing>,
    ports: Vec<Port>,
    next_port: i32,
    scratch: Vec<f32>,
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
        if format.sample_rate == 0 || !(1..=DEVICE_CHANNELS).contains(&format.channels) {
            return -1;
        }
        let id = self.next_port;
        self.next_port += 1;
        self.ports.push(Port {
            id,
            channels: format.channels as usize,
            sample_rate: format.sample_rate,
            pos: 0.0,
            // Audio already queued belongs to earlier ports; this port's
            // first grain starts at the next unqueued frame.
            cursor: self.ring.frontier(),
        });
        id
    }

    fn submit(&mut self, port: i32, pcm: &[i16]) {
        let Some(p) = self.ports.iter().find(|p| p.id == port) else {
            return;
        };
        let src_ch = p.channels;
        let src_rate = p.sample_rate;
        let pos0 = p.pos;
        let cursor = p.cursor;
        if src_rate == 0 || pcm.len() < src_ch {
            return;
        }

        let ratio = src_rate as f64 / DEVICE_SAMPLE_RATE as f64;
        let src_frames = pcm.len() / src_ch;
        let out_frames = (((src_frames as f64) - pos0) / ratio).ceil().max(0.0) as usize;
        // Only the first ring-capacity frames can land; generating the rest
        // of an over-long grain would allocate for samples already dropped.
        let generated_frames = out_frames.min(self.ring.capacity_frames());
        let Some(out_samples) = generated_frames.checked_mul(DEVICE_CHANNELS_USIZE) else {
            return;
        };

        let mut pos = pos0;
        self.scratch.clear();
        self.scratch.reserve(out_samples);
        for _ in 0..generated_frames {
            let i = pos as usize;
            let frac = (pos - i as f64) as f32;
            let left = interpolate(pcm, src_frames, src_ch, i, 0, frac);
            // Mono feeds both device channels; stereo keeps its order.
            let right = if src_ch == 1 {
                left
            } else {
                interpolate(pcm, src_frames, src_ch, i, 1, frac)
            };
            self.scratch.push(left);
            self.scratch.push(right);
            pos += ratio;
        }

        if generated_frames < out_frames {
            pos = pos0 + ratio * out_frames as f64;
        }
        let next_cursor = self.ring.publish(cursor, &self.scratch, out_frames as u64);
        if let Some(p) = self.ports.iter_mut().find(|p| p.id == port) {
            p.pos = pos - src_frames as f64;
            p.cursor = next_cursor;
        }
    }

    fn set_volume(&mut self, port: i32, vols: &[i32]) {
        // The runtime applies port volume before submitting PCM. Applying it
        // here as well would attenuate every port twice.
        let _ = (port, vols);
    }

    fn close_port(&mut self, port: i32) {
        self.ports.retain(|p| p.id != port);
    }
}

fn interpolate(
    pcm: &[i16],
    src_frames: usize,
    src_ch: usize,
    frame: usize,
    channel: usize,
    frac: f32,
) -> f32 {
    let last = pcm[(src_frames - 1) * src_ch + channel] as f32;
    let a = pcm
        .get(frame * src_ch + channel)
        .map_or(last, |s| *s as f32);
    let b = pcm
        .get((frame + 1) * src_ch + channel)
        .map_or(a, |s| *s as f32);
    (a + (b - a) * frac) / 32_768.0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sink(capacity_frames: usize) -> (Arc<AudioRing>, JniAudioSink) {
        let ring = Arc::new(AudioRing::with_capacity(capacity_frames));
        let sink = JniAudioSink::new(ring.clone());
        (ring, sink)
    }

    fn stereo(grain: u32) -> AudioFormat {
        AudioFormat {
            channels: 2,
            sample_rate: DEVICE_SAMPLE_RATE,
            grain,
        }
    }

    #[test]
    fn two_ports_mix_at_the_same_time() {
        let (ring, mut sink) = sink(64);
        let a = sink.open_port(stereo(4));
        let b = sink.open_port(stereo(4));

        sink.submit(a, &[8_192; 8]);
        sink.submit(b, &[4_096; 8]);

        assert_eq!(ring.take(64), vec![12_288; 8]);
    }

    #[test]
    fn clipping_happens_after_ports_cancel_or_add() {
        let (ring, mut sink) = sink(64);
        let a = sink.open_port(stereo(3));
        let b = sink.open_port(stereo(3));

        sink.submit(a, &[32_767, -32_768, 32_767, -32_768, 32_767, -32_768]);
        sink.submit(b, &[-32_767, 32_767, 32_767, -32_768, 1, -1]);

        assert_eq!(ring.take(64), vec![0, -1, 32_767, -32_768, 32_767, -32_768]);
    }

    #[test]
    fn mono_upmixes_and_stereo_keeps_channel_order() {
        let (ring, mut sink) = sink(64);
        let mono = sink.open_port(AudioFormat {
            channels: 1,
            sample_rate: DEVICE_SAMPLE_RATE,
            grain: 2,
        });
        let stereo_port = sink.open_port(stereo(2));

        sink.submit(mono, &[1_000, -2_000]);
        sink.submit(stereo_port, &[100, 200, 300, 400]);

        assert_eq!(ring.take(64), vec![1_100, 1_200, -1_700, -1_600]);
    }

    #[test]
    fn resampling_carries_the_fraction_across_grains() {
        let (ring, mut sink) = sink(64);
        let port = sink.open_port(AudioFormat {
            channels: 1,
            sample_rate: 16_000,
            grain: 4,
        });

        sink.submit(port, &[0, 3_000, 6_000, 9_000]);
        sink.submit(port, &[12_000, 15_000, 18_000, 21_000]);

        let out = ring.take(64);
        assert_eq!(out.len(), 48);
        assert_eq!(&out[..8], &[0, 0, 1_000, 1_000, 2_000, 2_000, 3_000, 3_000]);
        assert_eq!(
            &out[24..32],
            &[
                12_000, 12_000, 13_000, 13_000, 14_000, 14_000, 15_000, 15_000
            ]
        );
    }

    #[test]
    fn lagging_port_rejoins_at_the_read_cursor() {
        let (ring, mut sink) = sink(64);
        let a = sink.open_port(stereo(8));
        let b = sink.open_port(stereo(4));

        sink.submit(a, &[1_000; 16]);
        assert_eq!(ring.take(8), vec![1_000; 8]);
        sink.submit(b, &[2_000; 8]);

        assert_eq!(ring.take(64), vec![3_000; 8]);
    }

    #[test]
    fn new_port_joins_at_the_frontier() {
        let (ring, mut sink) = sink(64);
        let a = sink.open_port(stereo(2));
        sink.submit(a, &[1_000; 4]);

        let b = sink.open_port(stereo(2));
        sink.submit(b, &[2_000; 4]);

        assert_eq!(
            ring.take(64),
            vec![1_000, 1_000, 1_000, 1_000, 2_000, 2_000, 2_000, 2_000]
        );
    }

    #[test]
    fn overflow_truncates_then_the_port_rejoins() {
        let (ring, mut sink) = sink(4);
        let port = sink.open_port(stereo(6));

        sink.submit(
            port,
            &[
                1_000, 1_000, 2_000, 2_000, 3_000, 3_000, 4_000, 4_000, 5_000, 5_000, 6_000, 6_000,
            ],
        );
        assert_eq!(ring.dropped(), 4);
        assert_eq!(ring.take(4), vec![1_000, 1_000, 2_000, 2_000]);

        sink.submit(port, &[7_000, 7_000, 8_000, 8_000]);
        assert_eq!(
            ring.take(64),
            vec![3_000, 3_000, 4_000, 4_000, 7_000, 7_000, 8_000, 8_000]
        );
    }

    #[test]
    fn take_is_frame_aligned_and_underrun_starts_after_audio() {
        let (ring, mut sink) = sink(64);
        assert!(ring.take(64).is_empty());
        assert_eq!(ring.underruns(), 0);

        let port = sink.open_port(stereo(2));
        sink.submit(port, &[1_000, 2_000, 3_000, 4_000]);
        assert_eq!(ring.take(3), vec![1_000, 2_000]);
        assert_eq!(ring.take(64), vec![3_000, 4_000]);
        assert!(ring.take(64).is_empty());
        assert!(ring.take(64).is_empty());
        assert_eq!(ring.underruns(), 1);

        sink.submit(port, &[5_000, 6_000, 7_000, 8_000]);
        assert_eq!(ring.take(64), vec![5_000, 6_000, 7_000, 8_000]);
        assert!(ring.take(64).is_empty());
        assert_eq!(ring.underruns(), 2);
    }

    #[test]
    fn clear_drops_stale_audio_and_counters() {
        let (ring, mut sink) = sink(64);
        let port = sink.open_port(stereo(2));
        sink.submit(port, &[1_000; 4]);
        ring.clear();

        assert!(ring.take(64).is_empty());
        assert_eq!(ring.dropped(), 0);
        assert_eq!(ring.underruns(), 0);
    }

    #[test]
    fn unsupported_formats_do_not_open() {
        let (_ring, mut sink) = sink(64);
        assert_eq!(
            sink.open_port(AudioFormat {
                channels: 0,
                sample_rate: DEVICE_SAMPLE_RATE,
                grain: 1,
            }),
            -1
        );
        assert_eq!(
            sink.open_port(AudioFormat {
                channels: 3,
                sample_rate: DEVICE_SAMPLE_RATE,
                grain: 1,
            }),
            -1
        );
        assert_eq!(
            sink.open_port(AudioFormat {
                channels: 2,
                sample_rate: 0,
                grain: 1,
            }),
            -1
        );
    }
}
