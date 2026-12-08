//! Audio decoding, as the engine sees it.
//!
//! The counterpart of [`crate::video`], and it exists for the same reason: the engine
//! compiles to wasm and links no decoder, so it holds a factory supplied by whichever
//! front-end started it. What crosses this seam is PCM, never a decoder type.
//!
//! # Submit and poll, again
//!
//! In a browser the decoded audio arrives on a callback, so nothing here can promise the
//! PCM for an access unit on return. `sceAudiodecDecode` DOES have to return it, which is
//! why the caller runs ahead: it submits each access unit as the demuxer hands it to the
//! title, and by the time the title asks for that frame's PCM it is already here. See
//! `vitaslop_runtime::vita::audiodec`.

/// One decoded frame of audio: interleaved signed-16.
#[derive(Clone, Debug, Default)]
pub struct DecodedAudio {
    pub channels: u32,
    pub sample_rate: u32,
    /// Interleaved samples: `frames * channels` of them.
    pub samples: Vec<i16>,
}

/// What the stream is. The ENGINE describes it, because the guest's own decoder API tells
/// it (a channel count, a sample rate, whether the frames carry ADTS headers) rather than
/// handing over a config blob.
#[derive(Clone, Debug)]
pub struct AudioStream {
    /// `AudioSpecificConfig` bytes when the container had them; empty when the description
    /// is only the fields below, in which case the implementation synthesises one.
    pub asc: Vec<u8>,
    pub channels: u32,
    pub sample_rate: u32,
    /// The frames carry ADTS headers, which the decoder is fed without.
    pub is_adts: bool,
    /// HE-AAC: the declared rate is the core rate and the decoder answers at twice it.
    pub is_sbr: bool,
}

/// Strip ADTS headers from AAC access units carrying them, leaving the raw frames
/// a decoder configured for raw AAC expects. A unit without ADTS headers comes
/// back unchanged; a malformed header stops the strip at that frame.
pub fn strip_adts(es: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(es.len());
    let mut rest = es;
    while rest.len() >= 7 && rest[0] == 0xff && rest[1] & 0xf0 == 0xf0 {
        let frame_len = (((u16::from(rest[3]) & 0x03) << 11)
            | (u16::from(rest[4]) << 3)
            | (u16::from(rest[5]) >> 5)) as usize;
        let header = if rest[1] & 0x01 == 0 { 9 } else { 7 };
        if frame_len < header || frame_len > rest.len() {
            break;
        }
        out.extend_from_slice(&rest[header..frame_len]);
        rest = &rest[frame_len..];
    }
    out.extend_from_slice(rest);
    out
}

/// Why a decoder could not be created.
#[derive(Debug)]
pub enum AudioDecodeError {
    /// This machine has no AAC decoder. The caller carries on without sound rather than
    /// failing: a silent movie is still a movie.
    NoDecoder(String),
    /// The stream, or something in it, is not decodable here.
    Stream(String),
}

impl core::fmt::Display for AudioDecodeError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            AudioDecodeError::NoDecoder(m) => write!(f, "no audio decoder on this host: {m}"),
            AudioDecodeError::Stream(m) => write!(f, "audio stream cannot be decoded: {m}"),
        }
    }
}

/// Opens decoders. The engine holds one of these rather than a decoder.
pub trait AudioDecodeFactory: Send {
    /// Open a decoder for an AAC stream.
    fn open_aac(&mut self, stream: &AudioStream) -> Result<Box<dyn AudioDecode>, AudioDecodeError>;
}

/// The default: this host decodes no audio.
#[derive(Debug, Default, Clone, Copy)]
pub struct NoAudioDecode;

impl AudioDecodeFactory for NoAudioDecode {
    fn open_aac(&mut self, _stream: &AudioStream) -> Result<Box<dyn AudioDecode>, AudioDecodeError> {
        Err(AudioDecodeError::NoDecoder(
            "this host was started without an audio decoder".to_string(),
        ))
    }
}

/// One stream's decoder.
pub trait AudioDecode: Send {
    /// Submit one access unit, with the sample index it starts at.
    fn submit(&mut self, es: &[u8], pts: i64) -> Result<(), AudioDecodeError>;
    /// Take the next decoded frame, if one has arrived.
    fn poll(&mut self) -> Result<Option<DecodedAudio>, AudioDecodeError>;
    /// No more input is coming: decode whatever is still held back.
    fn finish(&mut self) -> Result<(), AudioDecodeError> {
        Ok(())
    }
    /// Discard everything held, for a loop or a seek.
    fn reset(&mut self) -> Result<(), AudioDecodeError>;
    /// Which decoder this is, for the one line a run says about its audio.
    fn describe(&self) -> String;
}

/// A factory backed by [`vitaslop_aac`], i.e. by whatever decoder the platform has.
#[cfg(feature = "aac")]
#[derive(Debug, Default, Clone, Copy)]
pub struct AacFactory;

/// Register the JVM for the Android MediaCodec AAC backend. Called once
/// from the Android host's `nativeInit`.
#[cfg(all(target_os = "android", feature = "aac"))]
pub fn set_android_java_vm(vm: vitaslop_aac::AndroidJavaVm) {
    vitaslop_aac::set_java_vm(vm);
}

#[cfg(feature = "aac")]
impl AudioDecodeFactory for AacFactory {
    fn open_aac(&mut self, stream: &AudioStream) -> Result<Box<dyn AudioDecode>, AudioDecodeError> {
        let asc = if stream.asc.is_empty() {
            synth_asc(stream.channels, stream.sample_rate, stream.is_sbr)
        } else {
            stream.asc.clone()
        };
        let config = vitaslop_aac::DecoderConfig {
            asc,
            channels: stream.channels,
            sample_rate: stream.sample_rate,
        };
        let is_adts = stream.is_adts;
        // The platform decoder is opened and driven on its own thread, like
        // video: on Android every call is JNI into MediaCodec, and a guest
        // host call runs on a wasmtime fiber stack, which is not a stack the
        // Android runtime knows about. Opening still waits for the result,
        // so a missing decoder is reported here and codec creation stays
        // serialised with whatever the caller opens next.
        #[cfg(not(target_arch = "wasm32"))]
        {
            ThreadedAac::spawn(move || {
                vitaslop_aac::Decoder::new(config)
                    .map(|inner| AacDecoder { inner, is_adts })
                    .map_err(|e| (e.is_missing_decoder(), e.to_string()))
            })
            .map(|decoder| Box::new(decoder) as Box<dyn AudioDecode>)
        }
        #[cfg(target_arch = "wasm32")]
        {
            let decoder = vitaslop_aac::Decoder::new(config).map_err(|e| {
                if e.is_missing_decoder() {
                    AudioDecodeError::NoDecoder(e.to_string())
                } else {
                    AudioDecodeError::Stream(e.to_string())
                }
            })?;
            Ok(Box::new(AacDecoder { inner: decoder, is_adts }))
        }
    }
}

/// Work for the AAC worker thread.
#[cfg(all(feature = "aac", not(target_arch = "wasm32")))]
enum AacJob {
    Submit { es: Vec<u8>, pts: i64 },
    Poll {
        reply: std::sync::mpsc::Sender<Result<Option<DecodedAudio>, String>>,
    },
    Finish {
        reply: std::sync::mpsc::Sender<Result<(), String>>,
    },
    Reset {
        reply: std::sync::mpsc::Sender<Result<(), String>>,
    },
}

/// An AAC decoder owned by a worker thread; see `AacFactory::open_aac`.
#[cfg(all(feature = "aac", not(target_arch = "wasm32")))]
struct ThreadedAac {
    work: Option<std::sync::mpsc::Sender<AacJob>>,
    detail: std::sync::Arc<std::sync::Mutex<String>>,
    worker: Option<std::thread::JoinHandle<()>>,
}

#[cfg(all(feature = "aac", not(target_arch = "wasm32")))]
impl ThreadedAac {
    fn spawn(
        build: impl FnOnce() -> Result<AacDecoder, (bool, String)> + Send + 'static,
    ) -> Result<ThreadedAac, AudioDecodeError> {
        let (work_tx, work_rx) = std::sync::mpsc::channel::<AacJob>();
        let (opened_tx, opened_rx) =
            std::sync::mpsc::channel::<Result<String, (bool, String)>>();
        let detail = std::sync::Arc::new(std::sync::Mutex::new(String::new()));
        let worker_detail = detail.clone();
        let worker = std::thread::Builder::new()
            .name("vitaslop-audio".to_string())
            .stack_size(8 << 20)
            .spawn(move || {
                let mut decoder = match build() {
                    Ok(decoder) => decoder,
                    Err(e) => {
                        let _ = opened_tx.send(Err(e));
                        return;
                    }
                };
                if let Ok(mut d) = worker_detail.lock() {
                    *d = decoder.describe();
                }
                if opened_tx.send(Ok(decoder.describe())).is_err() {
                    return;
                }
                // A submit failure is held and reported by the next poll,
                // which is where the caller already handles a silent stream.
                let mut failed: Option<String> = None;
                while let Ok(job) = work_rx.recv() {
                    match job {
                        AacJob::Submit { es, pts } => {
                            if let Err(e) = decoder.submit(&es, pts) {
                                failed.get_or_insert(e.to_string());
                            }
                        }
                        AacJob::Poll { reply } => {
                            let answer = match failed.take() {
                                Some(e) => Err(e),
                                None => decoder.poll().map_err(|e| e.to_string()),
                            };
                            let _ = reply.send(answer);
                        }
                        AacJob::Finish { reply } => {
                            let _ = reply.send(decoder.finish().map_err(|e| e.to_string()));
                        }
                        AacJob::Reset { reply } => {
                            failed = None;
                            let _ = reply.send(decoder.reset().map_err(|e| e.to_string()));
                        }
                    }
                    if let Ok(mut d) = worker_detail.lock() {
                        *d = decoder.describe();
                    }
                }
            })
            .map_err(|e| AudioDecodeError::Stream(format!("audio decoder thread: {e}")))?;
        match opened_rx.recv() {
            Ok(Ok(_)) => Ok(ThreadedAac {
                work: Some(work_tx),
                detail,
                worker: Some(worker),
            }),
            Ok(Err((true, message))) => {
                let _ = worker.join();
                Err(AudioDecodeError::NoDecoder(message))
            }
            Ok(Err((false, message))) => {
                let _ = worker.join();
                Err(AudioDecodeError::Stream(message))
            }
            Err(_) => {
                let _ = worker.join();
                Err(AudioDecodeError::Stream(
                    "the audio decoder thread stopped while opening".to_string(),
                ))
            }
        }
    }

    fn send(&self, job: AacJob) -> Result<(), AudioDecodeError> {
        match self.work.as_ref() {
            Some(tx) => tx.send(job).map_err(|_| {
                AudioDecodeError::Stream("the audio decoder thread has stopped".to_string())
            }),
            None => Err(AudioDecodeError::Stream(
                "the audio decoder is closed".to_string(),
            )),
        }
    }
}

#[cfg(all(feature = "aac", not(target_arch = "wasm32")))]
impl AudioDecode for ThreadedAac {
    fn submit(&mut self, es: &[u8], pts: i64) -> Result<(), AudioDecodeError> {
        self.send(AacJob::Submit { es: es.to_vec(), pts })
    }

    fn poll(&mut self) -> Result<Option<DecodedAudio>, AudioDecodeError> {
        let (reply, answer) = std::sync::mpsc::channel();
        self.send(AacJob::Poll { reply })?;
        answer
            .recv()
            .map_err(|_| {
                AudioDecodeError::Stream("the audio decoder thread has stopped".to_string())
            })?
            .map_err(AudioDecodeError::Stream)
    }

    fn finish(&mut self) -> Result<(), AudioDecodeError> {
        let (reply, answer) = std::sync::mpsc::channel();
        self.send(AacJob::Finish { reply })?;
        answer
            .recv()
            .map_err(|_| {
                AudioDecodeError::Stream("the audio decoder thread has stopped".to_string())
            })?
            .map_err(AudioDecodeError::Stream)
    }

    fn reset(&mut self) -> Result<(), AudioDecodeError> {
        let (reply, answer) = std::sync::mpsc::channel();
        self.send(AacJob::Reset { reply })?;
        answer
            .recv()
            .map_err(|_| {
                AudioDecodeError::Stream("the audio decoder thread has stopped".to_string())
            })?
            .map_err(AudioDecodeError::Stream)
    }

    fn describe(&self) -> String {
        self.detail.lock().map(|d| d.clone()).unwrap_or_default()
    }
}

#[cfg(all(feature = "aac", not(target_arch = "wasm32")))]
impl Drop for ThreadedAac {
    fn drop(&mut self) {
        // Dropping the sender ends the worker loop; joining makes the
        // platform decoder release happen before this returns.
        self.work = None;
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

/// >>> THE CONFIG THE GUEST'S API DOES NOT CARRY.
///
/// `SceAudiodecInfoAac` describes a stream as a channel count, a sample rate and two flags -
/// there is no `AudioSpecificConfig` in it - but every host decoder wants one, because that
/// is what says "AAC-LC, this rate, this channel layout". Those three fields are exactly
/// what an `AudioSpecificConfig` holds, so it is built rather than guessed: 5 bits of object
/// type (2, AAC-LC), 4 of sample-rate index, 4 of channel configuration.
///
/// With `is_sbr` the stream is HE-AAC: object type 5, the doubled rate as the sampling
/// rate and the declared rate as the extension sampling rate, then object type 2 as the
/// extension object type. A doubled rate with no index falls back to plain AAC-LC.
#[cfg(feature = "aac")]
fn synth_asc(channels: u32, sample_rate: u32, is_sbr: bool) -> Vec<u8> {
    const RATES: [u32; 13] = [
        96_000, 88_200, 64_000, 48_000, 44_100, 32_000, 24_000, 22_050, 16_000, 12_000,
        11_025, 8_000, 7_350,
    ];
    let index = RATES.iter().position(|&r| r == sample_rate).unwrap_or(3) as u32;
    let channels = channels.min(7);
    if !is_sbr {
        let bits = (2u32 << 11) | (index << 7) | (channels << 3);
        return (bits as u16).to_be_bytes().to_vec();
    }
    let Some(doubled) = sample_rate
        .checked_mul(2)
        .and_then(|r| RATES.iter().position(|&x| x == r))
    else {
        let bits = (2u32 << 11) | (index << 7) | (channels << 3);
        return (bits as u16).to_be_bytes().to_vec();
    };
    let bits = (5u32 << 17)
        | ((doubled as u32) << 13)
        | (channels << 9)
        | (index << 5)
        | 2u32;
    // 22 bits of config in a 3-byte field, padded low.
    let bits = bits << 2;
    bits.to_be_bytes()[1..].to_vec()
}

#[cfg(feature = "aac")]
struct AacDecoder {
    inner: vitaslop_aac::Decoder,
    is_adts: bool,
}

#[cfg(feature = "aac")]
impl AudioDecode for AacDecoder {
    fn submit(&mut self, es: &[u8], pts: i64) -> Result<(), AudioDecodeError> {
        let stripped;
        let es = if self.is_adts {
            stripped = strip_adts(es);
            &stripped
        } else {
            es
        };
        self.inner
            .submit(es, pts)
            .map_err(|e| AudioDecodeError::Stream(e.to_string()))
    }

    fn poll(&mut self) -> Result<Option<DecodedAudio>, AudioDecodeError> {
        match self.inner.poll().map_err(|e| AudioDecodeError::Stream(e.to_string()))? {
            Some(pcm) => Ok(Some(DecodedAudio {
                channels: pcm.channels,
                sample_rate: pcm.sample_rate,
                samples: pcm.samples,
            })),
            None => Ok(None),
        }
    }

    fn finish(&mut self) -> Result<(), AudioDecodeError> {
        self.inner
            .finish()
            .map_err(|e| AudioDecodeError::Stream(e.to_string()))
    }

    fn reset(&mut self) -> Result<(), AudioDecodeError> {
        self.inner.reset().map_err(|e| AudioDecodeError::Stream(e.to_string()))
    }

    fn describe(&self) -> String {
        self.inner.describe()
    }
}

#[cfg(test)]
mod tests {
    /// The synthesised config has to say what the stream is, or a decoder configured from
    /// it produces noise rather than an error.
    #[cfg(feature = "aac")]
    #[test]
    fn a_synthesised_config_says_aac_lc_at_the_right_rate() {
        let asc = super::synth_asc(2, 48_000, false);
        let parsed = vitaslop_aac::AudioSpecificConfig::parse(&asc).expect("it parses");
        assert_eq!(parsed.object_type, 2);
        assert_eq!(parsed.sample_rate, 48_000);
        assert_eq!(parsed.channels, 2);
        let mono = super::synth_asc(1, 44_100, false);
        let parsed = vitaslop_aac::AudioSpecificConfig::parse(&mono).expect("it parses");
        assert_eq!((parsed.sample_rate, parsed.channels), (44_100, 1));
    }

    /// HE-AAC names object type 5 at the doubled rate; a doubled rate with no
    /// index falls back to plain AAC-LC.
    #[cfg(feature = "aac")]
    #[test]
    fn a_synthesised_sbr_config_names_the_doubled_rate() {
        let asc = super::synth_asc(2, 24_000, true);
        let parsed = vitaslop_aac::AudioSpecificConfig::parse(&asc).expect("it parses");
        assert_eq!(parsed.object_type, 5);
        assert_eq!(parsed.sample_rate, 48_000);
        assert_eq!(parsed.channels, 2);
        let fallback = super::synth_asc(2, 96_000, true);
        let parsed = vitaslop_aac::AudioSpecificConfig::parse(&fallback).expect("it parses");
        assert_eq!(parsed.object_type, 2);
    }

    /// ADTS headers come off and the raw frames stay; input without them is
    /// unchanged.
    #[test]
    fn adts_headers_are_stripped_per_frame() {
        // 0xff 0xf1, 2 raw frames of 7+3 bytes each: frame length 10.
        let adts = [0xff, 0xf1, 0x50, 0x80, 0x01, 0x5f, 0xfc, 1, 2, 3];
        let mut es = Vec::new();
        es.extend_from_slice(&adts);
        es.extend_from_slice(&adts);
        let stripped = super::strip_adts(&es);
        assert_eq!(stripped, vec![1, 2, 3, 1, 2, 3]);
        assert_eq!(super::strip_adts(&[9, 8, 7]), vec![9, 8, 7]);
    }
}
