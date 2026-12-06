//! Android H.264 backend, driven through MediaCodec.
//!
//! The decoder is the platform `android/media/MediaCodec` H.264 decoder,
//! reached through JNI with the `jni` 0.22 API. No surface is attached:
//! output comes back as direct `ByteBuffer`s and is copied into the pooled
//! `Frame`s, so the caller keeps the same pixel layout as every other backend.
//!
//! The JVM is registered once from the Android host crate (`nativeInit`),
//! through [`set_java_vm`]; a backend created before that reports "no
//! decoder" rather than guessing at a JVM. Every call attaches the calling
//! thread, so the guest scheduler may move the decoder between threads.

use std::sync::OnceLock;

use jni::objects::{Global, JByteBuffer, JObject, JString, JValue};
use jni::sys::{jint, jlong};
use jni::{Env, JavaVM, jni_sig, jni_str};

use crate::backend::{Acceleration, Backend, BackendOptions, FramePool, OutputOrder, StreamConfig};
use crate::bitstream::AccessUnit;
use crate::error::{Error, Result};
use crate::frame::{Frame, PixelFormat};

/// The JVM, registered once by the host. Public so the platform seam can
/// forward it without taking a `jni` dependency of its own.
pub type JavaVm = JavaVM;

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
        Error::no_decoder("Android JavaVM was not registered (nativeInit did not run)")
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
const BUFFER_FLAG_KEY_FRAME: jint = 1;
const BUFFER_FLAG_END_OF_STREAM: jint = 4;
const COLOR_FORMAT_YUV420_PLANAR: jint = 19;
const COLOR_FORMAT_YUV420_SEMI_PLANAR: jint = 21;

/// One platform decoder: a `MediaCodec` plus its reusable `BufferInfo`.
struct Codec {
    codec: Global<JObject<'static>>,
    info: Global<JObject<'static>>,
    name: String,
}

impl Codec {
    /// Create the decoder for `mime`, e.g. "video/avc".
    fn create(mime: &str) -> Result<Self> {
        with_env(|env| {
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
            Ok(Codec { codec, info, name })
        })
    }

    fn configure_video(
        &self,
        width: u32,
        height: u32,
        csd0: &[u8],
        csd1: &[u8],
        max_bytes: usize,
    ) -> Result<()> {
        with_env(|env| {
            let format_class = env
                .find_class(jni_str!("android/media/MediaFormat"))
                .map_err(|e| jni_err("find_class MediaFormat", env, e))?;
            let mime_obj: JObject = env
                .new_string("video/avc")
                .map_err(|e| jni_err("new_string mime", env, e))?
                .into();
            let format = env
                .call_static_method(
                    format_class,
                    jni_str!("createVideoFormat"),
                    jni_sig!("(Ljava/lang/String;II)Landroid/media/MediaFormat;"),
                    &[
                        JValue::Object(&mime_obj),
                        JValue::Int(width as jint),
                        JValue::Int(height as jint),
                    ],
                )
                .map_err(|e| jni_err("MediaFormat.createVideoFormat", env, e))?
                .l()
                .map_err(|e| jni_err("MediaFormat.createVideoFormat", env, e))?;
            if !csd0.is_empty() {
                set_format_bytes(env, &format, "csd-0", csd0)?;
            }
            if !csd1.is_empty() {
                set_format_bytes(env, &format, "csd-1", csd1)?;
            }
            set_format_int(env, &format, "max-input-size", max_bytes as jint)?;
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
            Ok(())
        })
    }

    fn stop(&self) {
        let _ = with_env(|env| {
            let _ = env.call_method(self.codec.as_obj(), jni_str!("stop"), jni_sig!("()V"), &[]);
            env.exception_clear();
            Ok::<(), Error>(())
        });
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
            let byte_buffer = unsafe { JByteBuffer::from_raw(env, buffer.into_raw()) };
            let address = env
                .get_direct_buffer_address(&byte_buffer)
                .map_err(|e| jni_err("ByteBuffer address", env, e))?;
            let capacity = env
                .get_direct_buffer_capacity(&byte_buffer)
                .map_err(|e| jni_err("ByteBuffer capacity", env, e))?;
            if data.len() > capacity {
                return Err(Error::unsupported(
                    "H.264 access unit larger than the decoder input buffer",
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

    /// Copy the dequeued output buffer out, then release it.
    fn read_output(&self, index: jint, offset: usize, size: usize) -> Result<Vec<u8>> {
        with_env(|env| {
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
            let mut out = vec![0u8; size];
            unsafe {
                std::ptr::copy_nonoverlapping(address.add(offset), out.as_mut_ptr(), size);
            }
            env.call_method(
                self.codec.as_obj(),
                jni_str!("releaseOutputBuffer"),
                jni_sig!("(IZ)V"),
                &[JValue::Int(index), JValue::Bool(false)],
            )
            .map_err(|e| jni_err("MediaCodec.releaseOutputBuffer", env, e))?;
            Ok(out)
        })
    }

    fn read_output_format(&self) -> Result<(u32, u32, u32, u32, jint)> {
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
            let get = |env: &mut Env, key: &str| -> Option<jint> {
                let key_obj: JObject = env.new_string(key).ok()?.into();
                env.call_method(
                    &format,
                    jni_str!("getInteger"),
                    jni_sig!("(Ljava/lang/String;)I"),
                    &[JValue::Object(&key_obj)],
                )
                .ok()?
                .i()
                .ok()
            };
            let width = get(env, "width").unwrap_or(0) as u32;
            let height = get(env, "height").unwrap_or(0) as u32;
            let stride = get(env, "stride").unwrap_or(width as jint) as u32;
            let slice_height = get(env, "slice-height").unwrap_or(height as jint) as u32;
            let color_format = get(env, "color-format").unwrap_or(COLOR_FORMAT_YUV420_SEMI_PLANAR);
            Ok((width, height, stride, slice_height, color_format))
        })
    }
}

fn set_format_bytes(env: &mut Env, format: &JObject, key: &str, data: &[u8]) -> Result<()> {
    let class = env
        .find_class(jni_str!("java/nio/ByteBuffer"))
        .map_err(|e| jni_err("find_class ByteBuffer", env, e))?;
    let signed: Vec<i8> = data.iter().map(|b| *b as i8).collect();
    let array = env
        .new_byte_array(data.len())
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
        .new_string(key)
        .map_err(|e| jni_err("new_string key", env, e))?
        .into();
    env.call_method(
        format,
        jni_str!("setByteBuffer"),
        jni_sig!("(Ljava/lang/String;Ljava/nio/ByteBuffer;)V"),
        &[JValue::Object(&key_obj), JValue::Object(&buffer)],
    )
    .map_err(|e| jni_err("MediaFormat.setByteBuffer", env, e))?;
    Ok(())
}

fn set_format_int(env: &mut Env, format: &JObject, key: &str, value: jint) -> Result<()> {
    let key_obj: JObject = env
        .new_string(key)
        .map_err(|e| jni_err("new_string key", env, e))?
        .into();
    env.call_method(
        format,
        jni_str!("setInteger"),
        jni_sig!("(Ljava/lang/String;I)V"),
        &[JValue::Object(&key_obj), JValue::Int(value)],
    )
    .map_err(|e| jni_err("MediaFormat.setInteger", env, e))?;
    Ok(())
}

/// MediaCodec H.264 decoder.
pub struct AndroidBackend {
    codec: Codec,
    configured: bool,
    started: bool,
    width: u32,
    height: u32,
    stride: u32,
    slice_height: u32,
    color_format: jint,
    format_known: bool,
    max_bytes: usize,
    eos_sent: bool,
    eos_seen: bool,
    hardware_seen: bool,
}

// SAFETY: the decoder is used from one caller at a time through an exclusive
// borrow, and the `Global`s behind it are `Send + Sync`. The platform
// APIs it calls are thread-safe for that use, as the other backends state
// for their own handles.
unsafe impl Send for AndroidBackend {}

impl AndroidBackend {
    /// Open the MediaCodec decoder for `options`.
    pub(crate) fn new(options: BackendOptions) -> Result<Self> {
        let codec = Codec::create("video/avc")?;
        Ok(AndroidBackend {
            codec,
            configured: false,
            started: false,
            width: 0,
            height: 0,
            stride: 0,
            slice_height: 0,
            color_format: COLOR_FORMAT_YUV420_SEMI_PLANAR,
            format_known: false,
            max_bytes: options.max_hardware_picture_bytes,
            eos_sent: false,
            eos_seen: false,
            hardware_seen: false,
        })
    }

    fn refresh_format(&mut self) -> Result<()> {
        let (width, height, stride, slice_height, color_format) =
            self.codec.read_output_format()?;
        if width > 0 && height > 0 {
            self.width = width;
            self.height = height;
        }
        if stride > 0 {
            self.stride = stride;
        }
        if slice_height > 0 {
            self.slice_height = slice_height;
        }
        self.color_format = color_format;
        self.format_known = true;
        Ok(())
    }

    fn copy_frame(&self, pool: &mut FramePool, src: &[u8], pts: i64) -> Result<Frame> {
        let width = self.width;
        let height = self.height;
        let stride = self.stride.max(width);
        let slice_height = self.slice_height.max(height);
        let format = if self.color_format == COLOR_FORMAT_YUV420_PLANAR {
            PixelFormat::I420
        } else {
            PixelFormat::Nv12
        };
        let needed = match format {
            PixelFormat::Nv12 => stride as usize * slice_height as usize * 3 / 2,
            PixelFormat::I420 => stride as usize * slice_height as usize * 3 / 2,
            PixelFormat::Rgba => 0,
        };
        if src.len() < needed {
            return Err(Error::platform(
                "MediaCodec output",
                0,
                "output buffer shorter than the output format",
            ));
        }
        let mut frame = pool.frame(format, width, height);
        frame.pts = pts;
        let w = width as usize;
        let h = height as usize;
        let cw = w.div_ceil(2);
        let ch = h.div_ceil(2);
        match format {
            PixelFormat::Nv12 => {
                let y_src = src;
                let uv_src = &src[stride as usize * slice_height as usize..];
                for row in 0..h {
                    let dst = &mut frame.plane_mut(0)[row * w..(row + 1) * w];
                    dst.copy_from_slice(&y_src[row * stride as usize..row * stride as usize + w]);
                }
                for row in 0..ch {
                    let dst = &mut frame.plane_mut(1)[row * cw * 2..(row + 1) * cw * 2];
                    dst.copy_from_slice(
                        &uv_src[row * stride as usize..row * stride as usize + cw * 2],
                    );
                }
            }
            PixelFormat::I420 => {
                let chroma_stride = (stride as usize / 2).max(cw);
                let u_src = &src[stride as usize * slice_height as usize..];
                let v_src = &src[stride as usize * slice_height as usize
                    + chroma_stride * (slice_height as usize / 2)..];
                for row in 0..h {
                    let dst = &mut frame.plane_mut(0)[row * w..(row + 1) * w];
                    dst.copy_from_slice(&src[row * stride as usize..row * stride as usize + w]);
                }
                for row in 0..ch {
                    let dst = &mut frame.plane_mut(1)[row * cw..(row + 1) * cw];
                    dst.copy_from_slice(&u_src[row * chroma_stride..row * chroma_stride + cw]);
                    let dst = &mut frame.plane_mut(2)[row * cw..(row + 1) * cw];
                    dst.copy_from_slice(&v_src[row * chroma_stride..row * chroma_stride + cw]);
                }
            }
            PixelFormat::Rgba => {
                return Err(Error::unsupported(
                    "MediaCodec returned RGBA output, which this backend does not copy",
                ));
            }
        }
        Ok(frame)
    }
}

impl Backend for AndroidBackend {
    fn name(&self) -> &'static str {
        "MediaCodec"
    }

    fn output_order(&self) -> OutputOrder {
        OutputOrder::Presentation
    }

    fn configure(&mut self, config: StreamConfig<'_>) -> Result<()> {
        if self.started {
            self.codec.stop();
            self.started = false;
        }
        let csd0 = config.avcc.sps.first().map(|v| v.as_slice()).unwrap_or(&[]);
        let csd1 = config.avcc.pps.first().map(|v| v.as_slice()).unwrap_or(&[]);
        self.codec
            .configure_video(config.width, config.height, csd0, csd1, self.max_bytes)?;
        self.width = config.width;
        self.height = config.height;
        self.stride = config.width;
        self.slice_height = config.height;
        self.format_known = false;
        self.configured = true;
        self.started = true;
        self.eos_sent = false;
        self.eos_seen = false;
        Ok(())
    }

    fn send(&mut self, au: &AccessUnit, timestamp: i64) -> Result<()> {
        if !self.configured {
            return Err(Error::State("H.264 access unit sent before configure"));
        }
        if au.data.len() > self.max_bytes {
            return Err(Error::unsupported(
                "H.264 access unit larger than the hardware picture limit",
            ));
        }
        let mut index = self.codec.dequeue_input(10_000)?;
        let mut waited_us = 10_000;
        while index < 0 && waited_us < 15_000 {
            index = self.codec.dequeue_input(1_000)?;
            waited_us += 1_000;
        }
        if index < 0 {
            // Input queue full: the decoder is behind. Dropping one access
            // unit is recoverable at the next IDR; blocking the guest
            // scheduler here is not.
            return Ok(());
        }
        let flags = if au.idr { BUFFER_FLAG_KEY_FRAME } else { 0 };
        self.codec.queue_input(index, &au.data, timestamp, flags)
    }

    fn poll(&mut self, pool: &mut FramePool, out: &mut Vec<Frame>) -> Result<()> {
        loop {
            let index = self.codec.dequeue_output(0)?;
            if index == INFO_TRY_AGAIN_LATER {
                break;
            }
            if index == INFO_OUTPUT_FORMAT_CHANGED {
                let _ = self.refresh_format();
                continue;
            }
            if index < 0 {
                break;
            }
            let (offset, size, pts, flags) = self.codec.output_info()?;
            let data = self
                .codec
                .read_output(index, offset as usize, size as usize)?;
            if flags & BUFFER_FLAG_END_OF_STREAM != 0 {
                self.eos_seen = true;
                break;
            }
            if size == 0 || data.is_empty() {
                continue;
            }
            if !self.format_known {
                let _ = self.refresh_format();
            }
            if self.width == 0 || self.height == 0 {
                continue;
            }
            let frame = self.copy_frame(pool, &data, pts)?;
            self.hardware_seen = true;
            out.push(frame);
        }
        Ok(())
    }

    fn drain(&mut self, pool: &mut FramePool, out: &mut Vec<Frame>) -> Result<()> {
        if !self.eos_sent && self.configured {
            let index = self.codec.dequeue_input(1_000)?;
            if index >= 0 {
                self.codec
                    .queue_input(index, &[], 0, BUFFER_FLAG_END_OF_STREAM)?;
                self.eos_sent = true;
            }
        }
        for _ in 0..100 {
            self.poll(pool, out)?;
            if self.eos_seen {
                break;
            }
        }
        Ok(())
    }

    fn reset(&mut self) -> Result<()> {
        self.codec.flush()?;
        self.eos_sent = false;
        self.eos_seen = false;
        Ok(())
    }

    fn acceleration(&self) -> Acceleration {
        let name = self.codec.name.as_str();
        if name.starts_with("OMX.google") || name.starts_with("c2.android") {
            return Acceleration::Software(name.to_string());
        }
        if self.hardware_seen {
            Acceleration::Hardware
        } else {
            Acceleration::Unknown
        }
    }

    fn detail(&self) -> Option<String> {
        Some(format!(
            "{} {}x{} color-format={}",
            self.codec.name, self.width, self.height, self.color_format
        ))
    }
}

impl Drop for AndroidBackend {
    fn drop(&mut self) {
        self.codec.release();
    }
}
