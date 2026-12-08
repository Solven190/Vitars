//! Android AAC backend, driven through MediaCodec.
//!
//! The decoder is the platform `android/media/MediaCodec` AAC decoder
//! ("audio/mp4a-latm"), reached through JNI with the `jni` 0.22 API.
//! Output is interleaved signed-16 PCM, which is what the guest's audio
//! path wants. The JVM is registered once from the Android host crate
//! (`nativeInit`), through [`set_java_vm`]; a backend created before that
//! reports "no decoder" rather than guessing at a JVM.

use std::sync::OnceLock;

use jni::objects::{Global, JByteBuffer, JObject, JString, JValue, Reference};
use jni::sys::{jint, jlong};
use jni::{Env, JavaVM, jni_sig, jni_str};

use crate::backend::Backend;
use crate::error::{Error, Result};
use crate::{DecoderConfig, Pcm};

static JAVA_VM: OnceLock<JavaVM> = OnceLock::new();

/// Register the JVM for every MediaCodec call on this process.
pub fn set_java_vm(vm: JavaVM) {
    let _ = JAVA_VM.set(vm);
}

/// Run `f` with the thread attached to the JVM. `jni` 0.22 only hands out an
/// `Env` inside the attach callback, so every MediaCodec call goes through
/// this helper rather than holding an env across calls.
fn with_env<T>(f: impl FnOnce(&mut Env) -> Result<T>) -> Result<T> {
    let vm = JAVA_VM.get().ok_or_else(|| {
        Error::NoDecoder("Android JavaVM was not registered (nativeInit did not run)".to_string())
    })?;
    vm.attach_current_thread(f)
        .map_err(|e| Error::platform("AttachCurrentThread", 0, e.to_string()))
}

fn jni_err(call: &'static str, env: &mut Env, err: jni::errors::Error) -> Error {
    env.exception_clear();
    Error::platform(call, 0, err.to_string())
}

const INFO_OUTPUT_FORMAT_CHANGED: jint = -2;
const INFO_TRY_AGAIN_LATER: jint = -1;
const BUFFER_FLAG_END_OF_STREAM: jint = 4;

/// One platform decoder: a `MediaCodec` plus its reusable `BufferInfo`.
struct Codec {
    codec: Global<JObject<'static>>,
    info: Global<JObject<'static>>,
    name: String,
}

impl Codec {
    /// Create the decoder for `mime`, e.g. "audio/mp4a-latm".
    fn create(mime: &str) -> Result<Self> {
        with_env(|env| {
            tracing::info!(
                target: "vitaslop::status",
                thread = std::thread::current().name().unwrap_or("?"),
                %mime,
                "MediaCodec: creating audio decoder",
            );
            let class = env
                .find_class(jni_str!("android/media/MediaCodec"))
                .map_err(|e| jni_err("find_class MediaCodec", env, e))?;
            let mime_obj: JObject = env
                .new_string(mime)
                .map_err(|e| jni_err("new_string mime", env, e))?
                .into();
            let codec_obj = env
                .call_static_method(
                    class,
                    jni_str!("createDecoderByType"),
                    jni_sig!("(Ljava/lang/String;)Landroid/media/MediaCodec;"),
                    &[JValue::Object(&mime_obj)],
                )
                .map_err(|e| jni_err("MediaCodec.createDecoderByType", env, e))?
                .l()
                .map_err(|e| jni_err("MediaCodec.createDecoderByType", env, e))?;
            let name_obj = env
                .call_method(
                    &codec_obj,
                    jni_str!("getName"),
                    jni_sig!("()Ljava/lang/String;"),
                    &[],
                )
                .map_err(|e| jni_err("MediaCodec.getName", env, e))?
                .l()
                .map_err(|e| jni_err("MediaCodec.getName", env, e))?;
            let name_string = unsafe { JString::from_raw(env, name_obj.into_raw()) };
            let name = name_string.try_to_string(env).unwrap_or_default();
            let info_class = env
                .find_class(jni_str!("android/media/MediaCodec$BufferInfo"))
                .map_err(|e| jni_err("find_class BufferInfo", env, e))?;
            let info_obj = env
                .new_object(info_class, jni_sig!("()V"), &[])
                .map_err(|e| jni_err("new BufferInfo", env, e))?;
            let codec = env
                .new_global_ref(codec_obj)
                .map_err(|e| jni_err("new_global_ref codec", env, e))?;
            let info = env
                .new_global_ref(info_obj)
                .map_err(|e| jni_err("new_global_ref BufferInfo", env, e))?;
            tracing::info!(
                target: "vitaslop::status",
                thread = std::thread::current().name().unwrap_or("?"),
                %name,
                "MediaCodec: audio decoder created",
            );
            Ok(Codec { codec, info, name })
        })
    }

    fn configure_audio(&self, asc: &[u8], sample_rate: u32, channels: u32) -> Result<()> {
        with_env(|env| {
            tracing::info!(
                target: "vitaslop::status",
                thread = std::thread::current().name().unwrap_or("?"),
                sample_rate,
                channels,
                "MediaCodec: configuring audio decoder",
            );
            let format_class = env
                .find_class(jni_str!("android/media/MediaFormat"))
                .map_err(|e| jni_err("find_class MediaFormat", env, e))?;
            let mime_obj: JObject = env
                .new_string("audio/mp4a-latm")
                .map_err(|e| jni_err("new_string mime", env, e))?
                .into();
            let format = env
                .call_static_method(
                    format_class,
                    jni_str!("createAudioFormat"),
                    jni_sig!("(Ljava/lang/String;II)Landroid/media/MediaFormat;"),
                    &[
                        JValue::Object(&mime_obj),
                        JValue::Int(sample_rate as jint),
                        JValue::Int(channels as jint),
                    ],
                )
                .map_err(|e| jni_err("MediaFormat.createAudioFormat", env, e))?
                .l()
                .map_err(|e| jni_err("MediaFormat.createAudioFormat", env, e))?;
            if !asc.is_empty() {
                let class = env
                    .find_class(jni_str!("java/nio/ByteBuffer"))
                    .map_err(|e| jni_err("find_class ByteBuffer", env, e))?;
                let signed: Vec<i8> = asc.iter().map(|b| *b as i8).collect();
                let array = env
                    .new_byte_array(asc.len())
                    .map_err(|e| jni_err("new_byte_array", env, e))?;
                array
                    .set_region(env, 0, &signed)
                    .map_err(|e| jni_err("set_byte_array_region", env, e))?;
                let array_obj: JObject = array.into();
                let buffer = env
                    .call_static_method(
                        class,
                        jni_str!("wrap"),
                        jni_sig!("([B)Ljava/nio/ByteBuffer;"),
                        &[JValue::Object(&array_obj)],
                    )
                    .map_err(|e| jni_err("ByteBuffer.wrap", env, e))?
                    .l()
                    .map_err(|e| jni_err("ByteBuffer.wrap", env, e))?;
                let key_obj: JObject = env
                    .new_string("csd-0")
                    .map_err(|e| jni_err("new_string key", env, e))?
                    .into();
                env.call_method(
                    &format,
                    jni_str!("setByteBuffer"),
                    jni_sig!("(Ljava/lang/String;Ljava/nio/ByteBuffer;)V"),
                    &[JValue::Object(&key_obj), JValue::Object(&buffer)],
                )
                .map_err(|e| jni_err("MediaFormat.setByteBuffer", env, e))?;
            }
            let null = JObject::null();
            env.call_method(
            self.codec.as_obj(),
            jni_str!("configure"),
            jni_sig!("(Landroid/media/MediaFormat;Landroid/view/Surface;Landroid/media/MediaCrypto;I)V"),
            &[JValue::Object(&format), JValue::Object(&null), JValue::Object(&null), JValue::Int(0)],
        )
        .map_err(|e| jni_err("MediaCodec.configure", env, e))?;
            env.call_method(self.codec.as_obj(), jni_str!("start"), jni_sig!("()V"), &[])
                .map_err(|e| jni_err("MediaCodec.start", env, e))?;
            tracing::info!(
                target: "vitaslop::status",
                thread = std::thread::current().name().unwrap_or("?"),
                %self.name,
                "MediaCodec: audio decoder started",
            );
            Ok(())
        })
    }

    fn flush(&self) -> Result<()> {
        with_env(|env| {
            env.call_method(self.codec.as_obj(), jni_str!("flush"), jni_sig!("()V"), &[])
                .map_err(|e| jni_err("MediaCodec.flush", env, e))?;
            Ok(())
        })
    }

    fn release(&self) {
        let _ = with_env(|env| {
            let _ = env.call_method(
                self.codec.as_obj(),
                jni_str!("release"),
                jni_sig!("()V"),
                &[],
            );
            env.exception_clear();
            Ok::<(), Error>(())
        });
    }

    /// Hand a dequeued output buffer back to the decoder, ignoring failures.
    fn release_output(&self, index: jint) {
        let _ = with_env(|env| {
            self.release_output_in(env, index);
            Ok::<(), Error>(())
        });
    }

    /// Hand a dequeued output buffer back to the decoder, on an attached env.
    fn release_output_in(&self, env: &mut Env, index: jint) {
        let _ = env.call_method(
            self.codec.as_obj(),
            jni_str!("releaseOutputBuffer"),
            jni_sig!("(IZ)V"),
            &[JValue::Int(index), JValue::Bool(false)],
        );
        env.exception_clear();
    }

    /// Hand a dequeued input buffer back to the decoder, on an attached env.
    fn return_input_in(&self, env: &mut Env, index: jint) {
        let _ = env.call_method(
            self.codec.as_obj(),
            jni_str!("queueInputBuffer"),
            jni_sig!("(IIIJI)V"),
            &[
                JValue::Int(index),
                JValue::Int(0),
                JValue::Int(0),
                JValue::Long(0),
                JValue::Int(0),
            ],
        );
        env.exception_clear();
    }

    fn dequeue_input(&self, timeout_us: jlong) -> Result<jint> {
        with_env(|env| {
            env.call_method(
                self.codec.as_obj(),
                jni_str!("dequeueInputBuffer"),
                jni_sig!("(J)I"),
                &[JValue::Long(timeout_us)],
            )
            .map_err(|e| jni_err("MediaCodec.dequeueInputBuffer", env, e))?
            .i()
            .map_err(|e| jni_err("MediaCodec.dequeueInputBuffer", env, e))
        })
    }

    fn queue_input(&self, index: jint, data: &[u8], pts_us: jlong, flags: jint) -> Result<()> {
        with_env(|env| {
            let buffer = env
                .call_method(
                    self.codec.as_obj(),
                    jni_str!("getInputBuffer"),
                    jni_sig!("(I)Ljava/nio/ByteBuffer;"),
                    &[JValue::Int(index)],
                )
                .map_err(|e| jni_err("MediaCodec.getInputBuffer", env, e))?
                .l()
                .map_err(|e| jni_err("MediaCodec.getInputBuffer", env, e))?;
            if buffer.is_null() {
                self.return_input_in(env, index);
                return Err(Error::platform(
                    "MediaCodec.getInputBuffer",
                    0,
                    "decoder returned a null input buffer",
                ));
            }
            let byte_buffer = unsafe { JByteBuffer::from_raw(env, buffer.into_raw()) };
            let address = match env.get_direct_buffer_address(&byte_buffer) {
                Ok(address) => address,
                Err(e) => {
                    let e = jni_err("ByteBuffer address", env, e);
                    self.return_input_in(env, index);
                    return Err(e);
                }
            };
            let capacity = match env.get_direct_buffer_capacity(&byte_buffer) {
                Ok(capacity) => capacity,
                Err(e) => {
                    let e = jni_err("ByteBuffer capacity", env, e);
                    self.return_input_in(env, index);
                    return Err(e);
                }
            };
            if data.len() > capacity {
                self.return_input_in(env, index);
                return Err(Error::Stream(
                    "AAC access unit larger than the decoder input buffer".to_string(),
                ));
            }
            unsafe {
                std::ptr::copy_nonoverlapping(data.as_ptr(), address, data.len());
            }
            env.call_method(
                self.codec.as_obj(),
                jni_str!("queueInputBuffer"),
                jni_sig!("(IIIJI)V"),
                &[
                    JValue::Int(index),
                    JValue::Int(0),
                    JValue::Int(data.len() as jint),
                    JValue::Long(pts_us),
                    JValue::Int(flags),
                ],
            )
            .map_err(|e| jni_err("MediaCodec.queueInputBuffer", env, e))?;
            Ok(())
        })
    }

    fn dequeue_output(&self, timeout_us: jlong) -> Result<jint> {
        with_env(|env| {
            env.call_method(
                self.codec.as_obj(),
                jni_str!("dequeueOutputBuffer"),
                jni_sig!("(Landroid/media/MediaCodec$BufferInfo;J)I"),
                &[JValue::Object(self.info.as_obj()), JValue::Long(timeout_us)],
            )
            .map_err(|e| jni_err("MediaCodec.dequeueOutputBuffer", env, e))?
            .i()
            .map_err(|e| jni_err("MediaCodec.dequeueOutputBuffer", env, e))
        })
    }

    /// Buffer info of the last dequeued output buffer.
    fn output_info(&self) -> Result<(jint, jint, jlong, jint)> {
        with_env(|env| {
            let info = self.info.as_obj();
            let offset = env
                .get_field(info, jni_str!("offset"), jni_sig!("I"))
                .map_err(|e| jni_err("BufferInfo.offset", env, e))?
                .i()
                .map_err(|e| jni_err("BufferInfo.offset", env, e))?;
            let size = env
                .get_field(info, jni_str!("size"), jni_sig!("I"))
                .map_err(|e| jni_err("BufferInfo.size", env, e))?
                .i()
                .map_err(|e| jni_err("BufferInfo.size", env, e))?;
            let pts = env
                .get_field(info, jni_str!("presentationTimeUs"), jni_sig!("J"))
                .map_err(|e| jni_err("BufferInfo.presentationTimeUs", env, e))?
                .j()
                .map_err(|e| jni_err("BufferInfo.presentationTimeUs", env, e))?;
            let flags = env
                .get_field(info, jni_str!("flags"), jni_sig!("I"))
                .map_err(|e| jni_err("BufferInfo.flags", env, e))?
                .i()
                .map_err(|e| jni_err("BufferInfo.flags", env, e))?;
            Ok((offset, size, pts, flags))
        })
    }

    /// Copy the dequeued output buffer into `out`, then release it. The buffer
    /// is released on every exit path, including error paths.
    fn read_output(
        &self,
        index: jint,
        offset: usize,
        size: usize,
        out: &mut Vec<u8>,
    ) -> Result<()> {
        with_env(|env| {
            let copied = self.read_output_in(env, index, offset, size, out);
            self.release_output_in(env, index);
            copied
        })
    }

    fn read_output_in(
        &self,
        env: &mut Env,
        index: jint,
        offset: usize,
        size: usize,
        out: &mut Vec<u8>,
    ) -> Result<()> {
        let buffer = env
            .call_method(
                self.codec.as_obj(),
                jni_str!("getOutputBuffer"),
                jni_sig!("(I)Ljava/nio/ByteBuffer;"),
                &[JValue::Int(index)],
            )
            .map_err(|e| jni_err("MediaCodec.getOutputBuffer", env, e))?
            .l()
            .map_err(|e| jni_err("MediaCodec.getOutputBuffer", env, e))?;
        if buffer.is_null() {
            return Err(Error::platform(
                "MediaCodec.getOutputBuffer",
                0,
                "decoder returned a null output buffer",
            ));
        }
        let byte_buffer = unsafe { JByteBuffer::from_raw(env, buffer.into_raw()) };
        let address = env
            .get_direct_buffer_address(&byte_buffer)
            .map_err(|e| jni_err("ByteBuffer address", env, e))?;
        let capacity = env
            .get_direct_buffer_capacity(&byte_buffer)
            .map_err(|e| jni_err("ByteBuffer capacity", env, e))?;
        if offset + size > capacity {
            return Err(Error::platform(
                "MediaCodec.getOutputBuffer",
                0,
                "output buffer smaller than BufferInfo",
            ));
        }
        out.clear();
        out.resize(size, 0);
        unsafe {
            std::ptr::copy_nonoverlapping(address.add(offset), out.as_mut_ptr(), size);
        }
        Ok(())
    }

    fn read_output_format(&self) -> Result<(u32, u32)> {
        with_env(|env| {
            let format = env
                .call_method(
                    self.codec.as_obj(),
                    jni_str!("getOutputFormat"),
                    jni_sig!("()Landroid/media/MediaFormat;"),
                    &[],
                )
                .map_err(|e| jni_err("MediaCodec.getOutputFormat", env, e))?
                .l()
                .map_err(|e| jni_err("MediaCodec.getOutputFormat", env, e))?;
            let get = |env: &mut Env, key: &str, default: jint| -> jint {
                let key_obj: JObject = match env.new_string(key) {
                    Ok(key_obj) => key_obj.into(),
                    Err(_) => {
                        env.exception_clear();
                        return default;
                    }
                };
                match env
                    .call_method(
                        &format,
                        jni_str!("getInteger"),
                        jni_sig!("(Ljava/lang/String;I)I"),
                        &[JValue::Object(&key_obj), JValue::Int(default)],
                    )
                    .and_then(|v| v.i())
                {
                    Ok(value) => value,
                    Err(_) => {
                        env.exception_clear();
                        default
                    }
                }
            };
            let sample_rate = get(env, "sample-rate", 0) as u32;
            let channels = get(env, "channel-count", 0) as u32;
            Ok((sample_rate, channels))
        })
    }
}

/// MediaCodec AAC decoder.
pub(crate) struct AndroidAacBackend {
    codec: Codec,
    channels: u32,
    sample_rate: u32,
    dropped: u64,
    eos_sent: bool,
    eos_seen: bool,
    read_scratch: Vec<u8>,
}

// SAFETY: the decoder is used from one caller at a time through an exclusive
// borrow, and the `Global`s behind it are `Send + Sync`.
unsafe impl Send for AndroidAacBackend {}

impl AndroidAacBackend {
    /// Open the MediaCodec decoder for `config`.
    pub(crate) fn new(config: &DecoderConfig) -> Result<Self> {
        let codec = Codec::create("audio/mp4a-latm")?;
        if let Err(e) = codec.configure_audio(&config.asc, config.sample_rate, config.channels) {
            codec.release();
            return Err(e);
        }
        Ok(AndroidAacBackend {
            codec,
            channels: config.channels,
            sample_rate: config.sample_rate,
            dropped: 0,
            eos_sent: false,
            eos_seen: false,
            read_scratch: Vec::new(),
        })
    }
}

impl Backend for AndroidAacBackend {
    fn submit(&mut self, es: &[u8], pts: i64) -> Result<()> {
        let mut index = self.codec.dequeue_input(10_000)?;
        let mut waited_us = 10_000;
        while index < 0 && waited_us < 15_000 {
            index = self.codec.dequeue_input(1_000)?;
            waited_us += 1_000;
        }
        if index < 0 {
            // Input queue full: dropping one AAC frame is recoverable;
            // blocking the guest scheduler here is not.
            self.dropped += 1;
            return Ok(());
        }
        self.codec.queue_input(index, es, pts, 0)
    }

    fn poll(&mut self) -> Result<Option<Pcm>> {
        if self.eos_seen {
            return Ok(None);
        }
        let index = self.codec.dequeue_output(0)?;
        if index == INFO_OUTPUT_FORMAT_CHANGED {
            if let Ok((sample_rate, channels)) = self.codec.read_output_format() {
                if sample_rate > 0 {
                    self.sample_rate = sample_rate;
                }
                if channels > 0 {
                    self.channels = channels;
                }
            }
            return Ok(None);
        }
        if index == INFO_TRY_AGAIN_LATER || index < 0 {
            return Ok(None);
        }
        let (offset, size, pts, flags) = match self.codec.output_info() {
            Ok(info) => info,
            Err(e) => {
                self.codec.release_output(index);
                return Err(e);
            }
        };
        if flags & BUFFER_FLAG_END_OF_STREAM != 0 {
            self.eos_seen = true;
        }
        if size == 0 {
            self.codec.release_output(index);
            return Ok(None);
        }
        self.codec.read_output(
            index,
            offset as usize,
            size as usize,
            &mut self.read_scratch,
        )?;
        if self.read_scratch.is_empty() {
            return Ok(None);
        }
        let mut samples = Vec::with_capacity(self.read_scratch.len() / 2);
        for chunk in self.read_scratch.chunks_exact(2) {
            samples.push(i16::from_le_bytes([chunk[0], chunk[1]]));
        }
        Ok(Some(Pcm {
            channels: self.channels,
            sample_rate: self.sample_rate,
            pts,
            samples,
        }))
    }

    fn reset(&mut self) -> Result<()> {
        self.codec.flush()?;
        self.eos_sent = false;
        self.eos_seen = false;
        Ok(())
    }

    fn finish(&mut self) -> Result<()> {
        if self.eos_sent {
            return Ok(());
        }
        let mut index = self.codec.dequeue_input(1_000)?;
        let mut waited_us = 1_000;
        while index < 0 && waited_us < 100_000 {
            index = self.codec.dequeue_input(1_000)?;
            waited_us += 1_000;
        }
        if index < 0 {
            return Err(Error::platform(
                "MediaCodec.dequeueInputBuffer",
                0,
                "no input buffer available to queue end of stream",
            ));
        }
        self.codec
            .queue_input(index, &[], 0, BUFFER_FLAG_END_OF_STREAM)?;
        self.eos_sent = true;
        Ok(())
    }

    fn take_dropped(&mut self) -> u64 {
        std::mem::take(&mut self.dropped)
    }

    fn describe(&self) -> String {
        let mut describe = format!(
            "MediaCodec {} ({} ch, {} Hz)",
            self.codec.name, self.channels, self.sample_rate
        );
        if self.dropped > 0 {
            describe.push_str(&format!(" dropped={}", self.dropped));
        }
        describe
    }
}

impl Drop for AndroidAacBackend {
    fn drop(&mut self) {
        self.codec.release();
    }
}
