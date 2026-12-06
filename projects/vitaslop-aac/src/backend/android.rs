//! Android AAC backend, driven through MediaCodec.
//!
//! The decoder is the platform `android/media/MediaCodec` AAC decoder
//! ("audio/mp4a-latm"), reached through JNI with the `jni` 0.22 API.
//! Output is interleaved signed-16 PCM, which is what the guest's audio
//! path wants. The JVM is registered once from the Android host crate
//! (`nativeInit`), through [`set_java_vm`]; a backend created before that
//! reports "no decoder" rather than guessing at a JVM.

use std::sync::OnceLock;

use jni::objects::{GlobalRef, JObject, JValue};
use jni::sys::{jint, jlong};
use jni::{JavaVM, JNIEnv};

use crate::backend::Backend;
use crate::error::{Error, Result};
use crate::{DecoderConfig, Pcm};

/// The JVM, registered once by the host.
pub type JavaVm = JavaVM;

static JAVA_VM: OnceLock<JavaVM> = OnceLock::new();

/// Register the JVM for every MediaCodec call on this process.
pub(crate) fn set_java_vm(vm: JavaVM) {
    let _ = JAVA_VM.set(vm);
}

fn attach() -> Result<JNIEnv<'static>> {
    let vm = JAVA_VM
        .get()
        .ok_or_else(|| Error::NoDecoder("Android JavaVM was not registered (nativeInit did not run)".to_string()))?;
    vm.attach_current_thread()
        .map_err(|e| Error::platform("AttachCurrentThread", 0, e.to_string()))
}

fn jni_err(call: &'static str, env: &mut JNIEnv, err: jni::errors::Error) -> Error {
    let _ = env.exception_clear();
    Error::platform(call, 0, err.to_string())
}

const INFO_OUTPUT_FORMAT_CHANGED: jint = -2;
const INFO_TRY_AGAIN_LATER: jint = -1;
const BUFFER_FLAG_END_OF_STREAM: jint = 4;

/// One platform decoder: a `MediaCodec` plus its reusable `BufferInfo`.
struct Codec {
    codec: GlobalRef,
    info: GlobalRef,
    name: String,
}

impl Codec {
    /// Create the decoder for `mime`, e.g. "audio/mp4a-latm".
    fn create(mime: &str) -> Result<Self> {
        let mut env = attach()?;
        let class = env
            .find_class("android/media/MediaCodec")
            .map_err(|e| jni_err("find_class MediaCodec", &mut env, e))?;
        let mime_obj: JObject = env
            .new_string(mime)
            .map_err(|e| jni_err("new_string mime", &mut env, e))?
            .into();
        let codec_obj = env
            .call_static_method(
                class,
                "createDecoderByType",
                "(Ljava/lang/String;)Landroid/media/MediaCodec;",
                &[JValue::Object(&mime_obj)],
            )
            .map_err(|e| jni_err("MediaCodec.createDecoderByType", &mut env, e))?
            .l()
            .map_err(|e| jni_err("MediaCodec.createDecoderByType", &mut env, e))?;
        let name = env
            .call_method(codec_obj, "getName", "()Ljava/lang/String;", &[])
            .and_then(|v| v.l())
            .and_then(|s| env.get_string(&s.into()))
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        let info_class = env
            .find_class("android/media/MediaCodec$BufferInfo")
            .map_err(|e| jni_err("find_class BufferInfo", &mut env, e))?;
        let info_obj = env
            .new_object(info_class, "()V", &[])
            .map_err(|e| jni_err("new BufferInfo", &mut env, e))?;
        let codec = env
            .new_global_ref(&codec_obj)
            .map_err(|e| jni_err("new_global_ref codec", &mut env, e))?;
        let info = env
            .new_global_ref(&info_obj)
            .map_err(|e| jni_err("new_global_ref BufferInfo", &mut env, e))?;
        Ok(Codec { codec, info, name })
    }

    fn configure_audio(&self, asc: &[u8], sample_rate: u32, channels: u32) -> Result<()> {
        let mut env = attach()?;
        let format_class = env
            .find_class("android/media/MediaFormat")
            .map_err(|e| jni_err("find_class MediaFormat", &mut env, e))?;
        let mime_obj: JObject = env
            .new_string("audio/mp4a-latm")
            .map_err(|e| jni_err("new_string mime", &mut env, e))?
            .into();
        let format = env
            .call_static_method(
                format_class,
                "createAudioFormat",
                "(Ljava/lang/String;II)Landroid/media/MediaFormat;",
                &[
                    JValue::Object(&mime_obj),
                    JValue::Int(sample_rate as jint),
                    JValue::Int(channels as jint),
                ],
            )
            .map_err(|e| jni_err("MediaFormat.createAudioFormat", &mut env, e))?
            .l()
            .map_err(|e| jni_err("MediaFormat.createAudioFormat", &mut env, e))?;
        if !asc.is_empty() {
            let class = env
                .find_class("java/nio/ByteBuffer")
                .map_err(|e| jni_err("find_class ByteBuffer", &mut env, e))?;
            let signed: Vec<i8> = asc.iter().map(|b| *b as i8).collect();
            let array = env
                .new_byte_array(asc.len() as jint)
                .map_err(|e| jni_err("new_byte_array", &mut env, e))?;
            env.set_byte_array_region(&array, 0, &signed)
                .map_err(|e| jni_err("set_byte_array_region", &mut env, e))?;
            let array_obj: JObject = array.into();
            let buffer = env
                .call_static_method(class, "wrap", "([B)Ljava/nio/ByteBuffer;", &[JValue::Object(&array_obj)])
                .map_err(|e| jni_err("ByteBuffer.wrap", &mut env, e))?
                .l()
                .map_err(|e| jni_err("ByteBuffer.wrap", &mut env, e))?;
            let key_obj: JObject = env
                .new_string("csd-0")
                .map_err(|e| jni_err("new_string key", &mut env, e))?
                .into();
            env.call_method(
                format,
                "setByteBuffer",
                "(Ljava/lang/String;Ljava/nio/ByteBuffer;)V",
                &[JValue::Object(&key_obj), JValue::Object(&buffer)],
            )
            .map_err(|e| jni_err("MediaFormat.setByteBuffer", &mut env, e))?;
        }
        let null = JObject::null();
        env.call_method(
            *self.codec.as_obj(),
            "configure",
            "(Landroid/media/MediaFormat;Landroid/view/Surface;Landroid/media/MediaCrypto;I)V",
            &[JValue::Object(&format), JValue::Object(&null), JValue::Object(&null), JValue::Int(0)],
        )
        .map_err(|e| jni_err("MediaCodec.configure", &mut env, e))?;
        env.call_method(*self.codec.as_obj(), "start", "()V", &[])
            .map_err(|e| jni_err("MediaCodec.start", &mut env, e))?;
        Ok(())
    }

    fn flush(&self) -> Result<()> {
        let mut env = attach()?;
        env.call_method(*self.codec.as_obj(), "flush", "()V", &[])
            .map_err(|e| jni_err("MediaCodec.flush", &mut env, e))?;
        Ok(())
    }

    fn release(&self) {
        if let Ok(mut env) = attach() {
            let _ = env.call_method(*self.codec.as_obj(), "release", "()V", &[]);
            let _ = env.exception_clear();
        }
    }

    fn dequeue_input(&self, timeout_us: jlong) -> Result<jint> {
        let mut env = attach()?;
        env.call_method(*self.codec.as_obj(), "dequeueInputBuffer", "(J)I", &[JValue::Long(timeout_us)])
            .map_err(|e| jni_err("MediaCodec.dequeueInputBuffer", &mut env, e))?
            .i()
            .map_err(|e| jni_err("MediaCodec.dequeueInputBuffer", &mut env, e))
    }

    fn queue_input(&self, index: jint, data: &[u8], pts_us: jlong, flags: jint) -> Result<()> {
        let mut env = attach()?;
        let buffer = env
            .call_method(*self.codec.as_obj(), "getInputBuffer", "(I)Ljava/nio/ByteBuffer;", &[JValue::Int(index)])
            .map_err(|e| jni_err("MediaCodec.getInputBuffer", &mut env, e))?
            .l()
            .map_err(|e| jni_err("MediaCodec.getInputBuffer", &mut env, e))?;
        let address = env
            .get_direct_buffer_address(&buffer)
            .map_err(|e| jni_err("ByteBuffer address", &mut env, e))?;
        let capacity = env
            .get_direct_buffer_capacity(&buffer)
            .map_err(|e| jni_err("ByteBuffer capacity", &mut env, e))? as usize;
        if data.len() > capacity {
            return Err(Error::Stream("AAC access unit larger than the decoder input buffer".to_string()));
        }
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), address, data.len());
        }
        env.call_method(
            *self.codec.as_obj(),
            "queueInputBuffer",
            "(IIIJI)V",
            &[
                JValue::Int(index),
                JValue::Int(0),
                JValue::Int(data.len() as jint),
                JValue::Long(pts_us),
                JValue::Int(flags),
            ],
        )
        .map_err(|e| jni_err("MediaCodec.queueInputBuffer", &mut env, e))?;
        Ok(())
    }

    fn dequeue_output(&self, timeout_us: jlong) -> Result<jint> {
        let mut env = attach()?;
        env.call_method(
            *self.codec.as_obj(),
            "dequeueOutputBuffer",
            "(Landroid/media/MediaCodec$BufferInfo;J)I",
            &[JValue::Object(self.info.as_obj()), JValue::Long(timeout_us)],
        )
        .map_err(|e| jni_err("MediaCodec.dequeueOutputBuffer", &mut env, e))?
        .i()
        .map_err(|e| jni_err("MediaCodec.dequeueOutputBuffer", &mut env, e))
    }

    /// Buffer info of the last dequeued output buffer.
    fn output_info(&self) -> Result<(jint, jint, jlong, jint)> {
        let mut env = attach()?;
        let info = *self.info.as_obj();
        let offset = env
            .get_field(info, "offset", "I")
            .map_err(|e| jni_err("BufferInfo.offset", &mut env, e))?
            .i()
            .map_err(|e| jni_err("BufferInfo.offset", &mut env, e))?;
        let size = env
            .get_field(info, "size", "I")
            .map_err(|e| jni_err("BufferInfo.size", &mut env, e))?
            .i()
            .map_err(|e| jni_err("BufferInfo.size", &mut env, e))?;
        let pts = env
            .get_field(info, "presentationTimeUs", "J")
            .map_err(|e| jni_err("BufferInfo.presentationTimeUs", &mut env, e))?
            .j()
            .map_err(|e| jni_err("BufferInfo.presentationTimeUs", &mut env, e))?;
        let flags = env
            .get_field(info, "flags", "I")
            .map_err(|e| jni_err("BufferInfo.flags", &mut env, e))?
            .i()
            .map_err(|e| jni_err("BufferInfo.flags", &mut env, e))?;
        Ok((offset, size, pts, flags))
    }

    /// Copy the dequeued output buffer out, then release it.
    fn read_output(&self, index: jint, offset: usize, size: usize) -> Result<Vec<u8>> {
        let mut env = attach()?;
        let buffer = env
            .call_method(*self.codec.as_obj(), "getOutputBuffer", "(I)Ljava/nio/ByteBuffer;", &[JValue::Int(index)])
            .map_err(|e| jni_err("MediaCodec.getOutputBuffer", &mut env, e))?
            .l()
            .map_err(|e| jni_err("MediaCodec.getOutputBuffer", &mut env, e))?;
        let address = env
            .get_direct_buffer_address(&buffer)
            .map_err(|e| jni_err("ByteBuffer address", &mut env, e))?;
        let capacity = env
            .get_direct_buffer_capacity(&buffer)
            .map_err(|e| jni_err("ByteBuffer capacity", &mut env, e))? as usize;
        if offset + size > capacity {
            return Err(Error::platform("MediaCodec.getOutputBuffer", 0, "output buffer smaller than BufferInfo"));
        }
        let mut out = vec![0u8; size];
        unsafe {
            std::ptr::copy_nonoverlapping(address.add(offset), out.as_mut_ptr(), size);
        }
        env.call_method(*self.codec.as_obj(), "releaseOutputBuffer", "(IZ)V", &[JValue::Int(index), JValue::Bool(false)])
            .map_err(|e| jni_err("MediaCodec.releaseOutputBuffer", &mut env, e))?;
        Ok(out)
    }

    fn read_output_format(&self) -> Result<(u32, u32)> {
        let mut env = attach()?;
        let format = env
            .call_method(*self.codec.as_obj(), "getOutputFormat", "()Landroid/media/MediaFormat;", &[])
            .map_err(|e| jni_err("MediaCodec.getOutputFormat", &mut env, e))?
            .l()
            .map_err(|e| jni_err("MediaCodec.getOutputFormat", &mut env, e))?;
        let get = |env: &mut JNIEnv, key: &str| -> Option<jint> {
            let key_obj: JObject = env.new_string(key).ok()?.into();
            env.call_method(format, "getInteger", "(Ljava/lang/String;)I", &[JValue::Object(&key_obj)])
                .ok()?
                .i()
                .ok()
        };
        let sample_rate = get(&mut env, "sample-rate").unwrap_or(0) as u32;
        let channels = get(&mut env, "channel-count").unwrap_or(0) as u32;
        Ok((sample_rate, channels))
    }
}

/// MediaCodec AAC decoder.
pub(crate) struct AndroidAacBackend {
    codec: Codec,
    channels: u32,
    sample_rate: u32,
}

// SAFETY: the decoder is used from one caller at a time through an exclusive
// borrow, and the `GlobalRef`s behind it are `Send + Sync`.
unsafe impl Send for AndroidAacBackend {}

impl AndroidAacBackend {
    /// Open the MediaCodec decoder for `config`.
    pub(crate) fn new(config: &DecoderConfig) -> Result<Self> {
        let codec = Codec::create("audio/mp4a-latm")?;
        codec.configure_audio(&config.asc, config.sample_rate, config.channels)?;
        Ok(AndroidAacBackend {
            codec,
            channels: config.channels,
            sample_rate: config.sample_rate,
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
            return Ok(());
        }
        self.codec.queue_input(index, es, pts, 0)
    }

    fn poll(&mut self) -> Result<Option<Pcm>> {
        let index = self.codec.dequeue_output(0)?;
        if index == INFO_TRY_AGAIN_LATER || index < 0 {
            if index == INFO_OUTPUT_FORMAT_CHANGED {
                if let Ok((sample_rate, channels)) = self.codec.read_output_format() {
                    if sample_rate > 0 {
                        self.sample_rate = sample_rate;
                    }
                    if channels > 0 {
                        self.channels = channels;
                    }
                }
            }
            return Ok(None);
        }
        let (offset, size, pts, flags) = self.codec.output_info()?;
        let data = self.codec.read_output(index, offset as usize, size as usize)?;
        if flags & BUFFER_FLAG_END_OF_STREAM != 0 {
            return Ok(None);
        }
        if size == 0 || data.is_empty() {
            return Ok(None);
        }
        let mut samples = Vec::with_capacity(data.len() / 2);
        for chunk in data.chunks_exact(2) {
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
        self.codec.flush()
    }

    fn describe(&self) -> String {
        format!("MediaCodec {} ({} ch, {} Hz)", self.codec.name, self.channels, self.sample_rate)
    }
}

impl Drop for AndroidAacBackend {
    fn drop(&mut self) {
        self.codec.release();
    }
}
