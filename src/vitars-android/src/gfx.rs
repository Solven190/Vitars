//! Android surface: the `ANativeWindow` plus the shared GXM renderer.
//!
//! Backends own the window one at a time, never both at once. The
//! Vulkan renderer (`refounded_gfx`) is the default where direct
//! Vulkan presentation is on, holding a deferrable chain across the
//! guest's next frame; wgpu is the fallback on present failure and
//! the backend where Vulkan presentation is off. A fresh guest GXM
//! frame draws through the Vulkan renderer when every scene is
//! eligible whole and its final target presents in place, with the
//! small targets written back to guest memory; every other frame
//! keeps the whole-frame software picture through the same quad.
//! If Vulkan cannot open, or a present through it fails, the wgpu
//! backend is built on the same window and carries the frame, so
//! the default can never leave a title without a picture path.

use std::collections::HashSet;
use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex};

use pollster::block_on;
use vitars_core::capture::{DisplayFrame, Scene};
use vitars_gpu::present_scale::Scaler;
use vitars_gpu::renderer::guest::{GuestChainTarget, GuestDepthWriteback};
use vitars_gpu::{depth_format, device_limits, note_device_error, wanted_features};
use vitars_native::{GeneralRenderer, apply_rtt_writebacks};

// Background clear, matching the desktop shell and the retired browser path.
pub const CLEAR: [u8; 4] = [16, 16, 24, 255];

/// Presents in a row that may fail before the run stops, mirroring the
/// desktop surface helper.
const ACQUIRE_FAILURE_LIMIT: u32 = 240;

#[cfg(target_os = "android")]
#[link(name = "android")]
unsafe extern "C" {
    // Standard NDK surface functions.
    fn ANativeWindow_fromSurface(env: *mut c_void, surface: *mut c_void) -> *mut c_void;
    fn ANativeWindow_release(window: *mut c_void);
}

/// Native window reference for a Kotlin surface object.
pub(crate) fn native_window_from_surface(
    env_raw: *mut c_void,
    surface_raw: *mut c_void,
) -> *mut c_void {
    #[cfg(target_os = "android")]
    // SAFETY: env/surface are the live JNI pointers the caller passes in.
    unsafe {
        ANativeWindow_fromSurface(env_raw, surface_raw)
    }
    #[cfg(not(target_os = "android"))]
    {
        let _ = (env_raw, surface_raw);
        std::ptr::null_mut()
    }
}

/// Release a reference taken by [`native_window_from_surface`].
pub(crate) fn release_window(window: *mut c_void) {
    #[cfg(target_os = "android")]
    if !window.is_null() {
        // SAFETY: window came from ANativeWindow_fromSurface above.
        unsafe { ANativeWindow_release(window) };
    }
    #[cfg(not(target_os = "android"))]
    let _ = window;
}

/// How the 960x544 panel is fitted to the screen. Mirrors the frontend
/// `Settings.scaling` value the app passes at boot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Scaling {
    /// Largest size that fits. The present filter decides how the
    /// picture is resampled into it.
    #[default]
    Fit,
    /// Largest integer multiple that fits, with the present filter
    /// still deciding the resample.
    Integer,
    /// Fill the screen, ignoring the aspect ratio.
    Stretch,
}

/// GPU state bound to the Kotlin surface.
pub(crate) struct WgpuGfx {
    instance: wgpu::Instance,
    surface: Option<wgpu::Surface<'static>>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    scaler: Scaler,
    scaling: Scaling,
    depth: Option<((u32, u32), wgpu::TextureView)>,
    render_format: wgpu::TextureFormat,
    renderer: Arc<Mutex<Option<GeneralRenderer>>>,
    adapter_name: String,
    window: *mut c_void,
    acquire_failures: u32,
    lost: Arc<Mutex<Option<String>>>,
    /// Surface error filed once for the bridge to surface, drained by
    /// [`Gfx::take_pending_error`].
    pending_error: Option<String>,
    /// Whether a surface error was already filed for this surface.
    error_reported: bool,
    /// The last CPU-presented frame shown, kept so a rebuilt stage (a new
    /// surface, a size change) can be refilled with the picture the guest
    /// last presented instead of clearing until its next present. Cleared
    /// when a GXM frame supersedes it.
    last_cpu_frame: Option<DisplayFrame>,
    /// Whether a failed CPU-frame upload was already reported.
    cpu_upload_warned: bool,
}

// SAFETY: the native window pointer is only touched through `&mut self`
// methods, and every `Gfx` lives behind the bridge lock, so the pointer is
// never used from two threads at once.
unsafe impl Send for WgpuGfx {}

impl WgpuGfx {
    /// Build device, surface and scaler for an already-acquired native window.
    /// Takes ownership of the window reference; releases it on failure.
    /// A new surface means a new device, so any renderer bound to the old
    /// device is dropped here; the next present builds a fresh one.
    pub fn from_window(
        window: *mut c_void,
        width: u32,
        height: u32,
        renderer: Arc<Mutex<Option<GeneralRenderer>>>,
    ) -> Result<WgpuGfx, String> {
        {
            let mut slot = renderer.lock().unwrap_or_else(|e| e.into_inner());
            *slot = None;
        }
        let built = Self::build(window, width.max(1), height.max(1), renderer);
        if built.is_err() {
            release_window(window);
        }
        built
    }

    fn create_surface(
        instance: &wgpu::Instance,
        window: *mut c_void,
    ) -> Result<wgpu::Surface<'static>, String> {
        let window_handle =
            NonNull::new(window).ok_or_else(|| "native window pointer is null".to_string())?;
        unsafe {
            instance.create_surface_unsafe(wgpu::SurfaceTargetUnsafe::RawHandle {
                raw_display_handle: Some(raw_window_handle::RawDisplayHandle::Android(
                    raw_window_handle::AndroidDisplayHandle::new(),
                )),
                raw_window_handle: raw_window_handle::RawWindowHandle::AndroidNdk(
                    raw_window_handle::AndroidNdkWindowHandle::new(window_handle),
                ),
            })
        }
        .map_err(|e| format!("create_surface: {e}"))
    }

    fn build(
        window: *mut c_void,
        width: u32,
        height: u32,
        renderer: Arc<Mutex<Option<GeneralRenderer>>>,
    ) -> Result<WgpuGfx, String> {
        // Vulkan alone first: an all-backends instance creates
        // a surface on every backend it offers, and the GLES
        // backend connecting the window through EGL leaves it
        // in use for the Vulkan surface created next, which
        // wgpu-hal panics on instead of refusing. Only a
        // graceful Vulkan failure retries with every backend,
        // so a device with no Vulkan adapter still gets GLES.
        let mut first_error = None;
        for backends in wgpu_backend_attempts() {
            match Self::build_with_backends(window, width, height, renderer.clone(), backends) {
                Ok(gfx) => return Ok(gfx),
                Err(error) => match first_error {
                    None => first_error = Some(error),
                    Some(first) => {
                        return Err(format!("{error} (Vulkan-only attempt: {first})"));
                    }
                },
            }
        }
        unreachable!("backend attempts are never empty")
    }

    fn build_with_backends(
        window: *mut c_void,
        width: u32,
        height: u32,
        renderer: Arc<Mutex<Option<GeneralRenderer>>>,
        backends: wgpu::Backends,
    ) -> Result<WgpuGfx, String> {
        let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
        descriptor.backends = backends;
        let instance = wgpu::Instance::new(descriptor);
        let surface = Self::create_surface(&instance, window)?;
        let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: Some(&surface),
            apply_limit_buckets: false,
        }))
        .map_err(|_| "no GPU adapter for the surface".to_string())?;
        let adapter_name = adapter.get_info().name;
        let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("vitars-android"),
            required_features: wanted_features(&adapter),
            required_limits: device_limits(&adapter),
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::default(),
            trace: wgpu::Trace::Off,
        }))
        .map_err(|e| format!("request_device: {e}"))?;
        let lost = Arc::new(Mutex::new(None::<String>));
        let lost_hook = lost.clone();
        device.on_uncaptured_error(Arc::new(move |e| {
            let msg = e.to_string();
            tracing::error!(target: "vitars::gxm", "wgpu uncaptured error: {msg}");
            // Pair key the message names, when it names one.
            let mut pair: Option<u64> = None;
            let mut rest = msg.as_str();
            while let Some(at) = rest.find("gxp:") {
                rest = &rest[at + "gxp:".len()..];
                let hex = rest.len() - rest.trim_start_matches(|c: char| c.is_ascii_hexdigit()).len();
                if let Ok(key) = u64::from_str_radix(&rest[..hex], 16) {
                    pair = Some(key);
                    break;
                }
                rest = &rest[hex..];
            }
            // Attribute a named pair; other errors are reported, not assumed fatal.
            let newly = note_device_error("wgpu", &msg);
            if let Some(key) = pair {
                if newly > 0 {
                    tracing::error!(
                        target: "vitars::fault",
                        "fault [graphics] gxp pair {key:016x}: the device refused this pipeline ({msg}); draws using it are dropped"
                    );
                }
            } else {
                // An uncaptured validation or allocation error is not by
                // itself device loss; the device-lost callback below is the
                // authority for rebuilding the device.
                tracing::error!(
                    target: "vitars::fault",
                    "fault [graphics] wgpu device: uncaptured device error ({msg})"
                );
            }
        }));
        device.set_device_lost_callback(move |reason, message| {
            tracing::error!(
                target: "vitars::fault",
                "fault [graphics] wgpu device lost ({reason:?}): {message}"
            );
            if let Ok(mut lost) = lost_hook.lock() {
                *lost = Some(message);
            }
        });
        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .first()
            .copied()
            .ok_or_else(|| "surface offers no texture format".to_string())?;
        let alpha_mode = caps
            .alpha_modes
            .first()
            .copied()
            .ok_or_else(|| "surface offers no alpha mode".to_string())?;
        let render_format = format.remove_srgb_suffix();
        // A non-sRGB view of the surface, for the render format when it
        // differs: views in any other format must be declared here.
        let view_formats = if render_format == format {
            vec![]
        } else {
            vec![render_format]
        };
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            color_space: wgpu::SurfaceColorSpace::Auto,
            width,
            height,
            present_mode: if vitars_platform::knobs::flag_or("VITARS_VSYNC", true) {
                wgpu::PresentMode::Fifo
            } else if caps.present_modes.contains(&wgpu::PresentMode::Mailbox) {
                wgpu::PresentMode::Mailbox
            } else if caps.present_modes.contains(&wgpu::PresentMode::Immediate) {
                wgpu::PresentMode::Immediate
            } else {
                wgpu::PresentMode::Fifo
            },
            alpha_mode,
            view_formats,
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &config);
        let scaler = Scaler::new(&device, render_format);
        Ok(WgpuGfx {
            instance,
            surface: Some(surface),
            device,
            queue,
            config,
            scaler,
            scaling: Scaling::Fit,
            depth: None,
            render_format,
            renderer,
            adapter_name,
            window,
            acquire_failures: 0,
            lost,
            pending_error: None,
            error_reported: false,
            last_cpu_frame: None,
            cpu_upload_warned: false,
        })
    }

    /// Take the pending surface error for the bridge, if one was filed.
    pub fn take_pending_error(&mut self) -> Option<String> {
        self.pending_error.take()
    }

    /// Whether the device-loss callback has fired. A lost device never recovers,
    /// so the caller drops this `Gfx` and the next present builds a fresh one.
    pub fn is_lost(&self) -> bool {
        self.lost.lock().map(|lost| lost.is_some()).unwrap_or(false)
    }

    /// File a surface error for the bridge, once per surface.
    fn file_error(&mut self, message: String) {
        if !self.error_reported {
            self.error_reported = true;
            self.pending_error = Some(message);
        }
    }

    /// The scaling mode for the next present.
    pub fn set_scaling(&mut self, scaling: Scaling) {
        self.scaling = scaling;
    }

    /// The raw native window this surface was built from.
    pub fn window(&self) -> *mut c_void {
        self.window
    }

    /// Adapter name, for diagnostics.
    pub fn adapter_name(&self) -> &str {
        &self.adapter_name
    }

    /// Reconfigure for a new surface size. True when the size changed,
    /// so the caller re-presents the retained picture once.
    pub fn resize(&mut self, width: u32, height: u32) -> bool {
        let (width, height) = (width.max(1), height.max(1));
        if width == self.config.width && height == self.config.height {
            return false;
        }
        self.config.width = width;
        self.config.height = height;
        self.acquire_failures = 0;
        self.error_reported = false;
        self.pending_error = None;
        if let Some(surface) = &self.surface {
            surface.configure(&self.device, &self.config);
        }
        true
    }

    /// Drop the surface and release the native window reference.
    pub fn release(&mut self) {
        self.surface.take();
        release_window(std::mem::replace(&mut self.window, std::ptr::null_mut()));
    }

    fn acquire_frame(&mut self) -> Acquire {
        // Outdated needs one reconfigure and retry; Lost needs a recreated
        // surface. Two attempts bound recovery work inside one present.
        for attempt in 0..2 {
            if self.surface.is_none() {
                match Self::create_surface(&self.instance, self.window) {
                    Ok(surface) => {
                        surface.configure(&self.device, &self.config);
                        self.surface = Some(surface);
                    }
                    Err(message) => {
                        self.acquire_failures = self.acquire_failures.saturating_add(1);
                        if self.acquire_failures >= ACQUIRE_FAILURE_LIMIT {
                            self.file_error(format!("surface recreate failed: {message}"));
                            return Acquire::Fatal;
                        }
                        return Acquire::Skip;
                    }
                }
            }
            let Some(surface) = self.surface.as_ref() else {
                return Acquire::Fatal;
            };
            match surface.get_current_texture() {
                wgpu::CurrentSurfaceTexture::Success(texture) => {
                    self.acquire_failures = 0;
                    self.error_reported = false;
                    return Acquire::Frame { texture, reconfigure_after_present: false };
                }
                wgpu::CurrentSurfaceTexture::Suboptimal(texture) => {
                    self.acquire_failures = 0;
                    self.error_reported = false;
                    // Configure only after this texture is presented:
                    // configuring while it is alive panics in wgpu.
                    return Acquire::Frame { texture, reconfigure_after_present: true };
                }
                wgpu::CurrentSurfaceTexture::Occluded => return Acquire::Skip,
                wgpu::CurrentSurfaceTexture::Outdated if attempt == 0 => {
                    if let Some(surface) = &self.surface {
                        surface.configure(&self.device, &self.config);
                    }
                }
                wgpu::CurrentSurfaceTexture::Lost if attempt == 0 => {
                    self.surface.take();
                    match Self::create_surface(&self.instance, self.window) {
                        Ok(surface) => {
                            surface.configure(&self.device, &self.config);
                            self.surface = Some(surface);
                        }
                        Err(message) => {
                            self.file_error(format!("surface recreate failed: {message}"));
                            return Acquire::Fatal;
                        }
                    }
                }
                other => {
                    self.acquire_failures = self.acquire_failures.saturating_add(1);
                    if self.acquire_failures >= ACQUIRE_FAILURE_LIMIT {
                        tracing::error!(
                            target: "vitars::gxm",
                            "surface {other:?} {} presents in a row",
                            self.acquire_failures
                        );
                        self.file_error(format!(
                            "surface produced no texture for {} presents in a row",
                            self.acquire_failures
                        ));
                        return Acquire::Fatal;
                    }
                    return Acquire::Skip;
                }
            }
        }
        Acquire::Skip
    }

    /// Present one guest frame: encode `scenes` once into the stage at the
    /// guest's display size, scale it onto the surface, then write the small
    /// render targets back into guest memory. `fresh` is false when the guest
    /// produced no new scenes and the previous stage is re-scaled.
    /// `cpu_frame` is a frame presented from guest memory with no GXM scene
    /// behind it; it is the picture when `scenes` is empty, and dropped when
    /// scenes exist (they are the newer picture this take carries).
    /// Returns true when a frame reached the screen or was legitimately
    /// skipped; false only when the device is lost.
    pub fn present(
        &mut self,
        scenes: &[Scene],
        presents: &[u32],
        display: (u32, u32),
        fresh: bool,
        cpu_frame: Option<DisplayFrame>,
        mut read_guest: impl FnMut(u32, usize) -> Vec<u8>,
        mut write_guest: impl FnMut(u32, &[u8]),
    ) -> bool {
        if let Some(why) = self.lost.lock().ok().and_then(|lost| lost.clone()) {
            tracing::error!(target: "vitars::gxm", "GPU device lost ({why})");
            self.file_error(format!("GPU device lost ({why})"));
            return false;
        }
        // Retain a CPU picture before acquiring: an occluded or timed-out
        // surface must not discard the only copy of the presented frame.
        let cpu_arrived = cpu_frame.is_some();
        if let Some(cpu) = cpu_frame {
            self.last_cpu_frame = Some(cpu);
        }
        let (frame, reconfigure_after_present) = match self.acquire_frame() {
            Acquire::Frame { texture, reconfigure_after_present } => {
                (texture, reconfigure_after_present)
            }
            Acquire::Skip => return true,
            Acquire::Fatal => return false,
        };
        let view = frame.texture.create_view(&wgpu::TextureViewDescriptor {
            format: Some(self.render_format),
            ..Default::default()
        });
        let (fw, fh) = (frame.texture.width(), frame.texture.height());
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        // A CPU frame is the picture only with no scenes beside it. It is
        // uploaded when it arrives, and again when the stage it was uploaded
        // into is gone (a rebuilt surface), so the last presented picture
        // survives a rebuild; a fresh GXM frame supersedes it.
        let mut show_cpu = false;
        if cpu_arrived || (scenes.is_empty() && self.scaler.current().is_none() && self.last_cpu_frame.is_some()) {
            // Capture only hands over a CPU frame that is still the latest
            // picture, so it wins over scenes from before it.
            show_cpu = true;
        } else if fresh {
            self.last_cpu_frame = None;
        }
        if show_cpu {
            let cpu = self
                .last_cpu_frame
                .as_ref()
                .expect("show_cpu set with a frame");
            let (dw, dh) = (cpu.width.max(1), cpu.height.max(1));
            self.scaler.stage(&self.device, self.render_format, dw, dh);
            if self.scaler.upload_rgba(&self.queue, dw, dh, &cpu.rgba) {
                let rect = scale_rect(self.scaling, (dw, dh), (fw, fh));
                self.scaler
                    .encode_rect(&self.queue, &mut encoder, &view, rect);
            } else {
                if !self.cpu_upload_warned {
                    self.cpu_upload_warned = true;
                    tracing::warn!(
                        target: "vitars::display",
                        "display: CPU frame upload refused for stage format {:?}; clearing instead",
                        self.render_format
                    );
                }
                clear_view(&mut encoder, &view);
            }
            self.queue.submit([encoder.finish()]);
        } else if fresh {
            let (dw, dh) = (display.0.max(1), display.1.max(1));
            self.scaler.stage(&self.device, self.render_format, dw, dh);
            if self.depth.as_ref().map(|d| d.0) != Some((dw, dh)) {
                self.depth = Some(((dw, dh), make_depth(&self.device, dw, dh)));
            }
            let mut encoded = false;
            if let (Some(stage), Some((_, depth))) = (self.scaler.current(), self.depth.as_ref()) {
                // Held from encode through submit: the renderer recalls its
                // staging belt at the top of each chain, trusting the previous
                // encoder has been submitted by then.
                let mut slot = self.renderer.lock().unwrap_or_else(|e| e.into_inner());
                if slot.is_none() {
                    *slot = Some(GeneralRenderer::from_device(
                        self.device.clone(),
                        self.queue.clone(),
                        self.render_format,
                        self.adapter_name.clone(),
                        false,
                    ));
                }
                if let Some(renderer) = slot.as_mut() {
                    renderer.set_presented(presents);
                    renderer.encode_present(
                        &mut encoder,
                        &stage.view,
                        depth,
                        &stage.texture,
                        scenes,
                        presents,
                        (dw, dh),
                        CLEAR,
                    );
                    let rect = scale_rect(self.scaling, (dw, dh), (fw, fh));
                    self.scaler
                        .encode_rect(&self.queue, &mut encoder, &view, rect);
                    encoded = true;
                }
            }
            if !encoded {
                clear_view(&mut encoder, &view);
            }
            self.queue.submit([encoder.finish()]);
            let wb = self
                .renderer
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .as_ref()
                .map(|r| r.rtt_writebacks())
                .unwrap_or_default();
            apply_rtt_writebacks(&wb, scenes, &mut read_guest, &mut write_guest);
        } else if let Some(stage) = self.scaler.current() {
            let rect = scale_rect(
                self.scaling,
                (stage.texture.width(), stage.texture.height()),
                (fw, fh),
            );
            self.scaler
                .encode_rect(&self.queue, &mut encoder, &view, rect);
            self.queue.submit([encoder.finish()]);
        } else {
            clear_view(&mut encoder, &view);
            self.queue.submit([encoder.finish()]);
        }
        self.queue.present(frame);
        if reconfigure_after_present
            && let Some(surface) = &self.surface
        {
            surface.configure(&self.device, &self.config);
        }
        true
    }
}

impl Drop for WgpuGfx {
    fn drop(&mut self) {
        self.release();
    }
}

/// Backend sets the wgpu build tries, in order: Vulkan
/// alone, then GL alone on Android, never every backend
/// in one instance: an all-backends retry connects the
/// window through EGL first and the Vulkan surface
/// created next panics on the window being in use. See
/// `WgpuGfx::build` for why the order is load-bearing
/// on an Android window.
fn wgpu_backend_attempts() -> [wgpu::Backends; 2] {
    #[cfg(target_os = "android")]
    {
        [wgpu::Backends::VULKAN, wgpu::Backends::GL]
    }
    #[cfg(not(target_os = "android"))]
    {
        [wgpu::Backends::VULKAN, wgpu::Backends::all()]
    }
}


/// GPU state bound to the Kotlin surface, on whichever backend owns the
/// window. The bridge talks to this type only; the backend choice and
/// the fallback between them stay inside.
pub(crate) enum Gfx {
    Wgpu(Box<WgpuGfx>),
    /// The refounded renderer, the Android default; a
    /// deferrable chain
    /// holds across the guest frame, never pipelined
    /// onto the present worker, wgpu its fallback.
    #[cfg_attr(not(target_os = "android"), allow(dead_code))]
    Refounded(Box<crate::refounded_gfx::RefoundedGfx>),
}

impl Gfx {
    /// Build the backend for an already-acquired native window. Takes
    /// ownership of the window reference; releases it on failure.
    ///
    /// The direct Vulkan presentation is opened first and takes the
    /// window over: no wgpu surface is created on it, so the window
    /// never carries two swapchains. If Vulkan cannot open, the failure
    /// is logged and wgpu is built on the same window instead.
    /// `VITARS_VULKAN_PRESENT=0` (the Settings toggle, off) keeps the
    /// wgpu path; unset is on, matching the Settings default, so a
    /// surface created before the run knobs land still gets Vulkan.
    /// `cache_dir` is the app cache directory the driver pipeline
    /// cache persists in across launches; empty keeps it in memory.
    pub fn from_window(
        window: *mut c_void,
        width: u32,
        height: u32,
        renderer: Arc<Mutex<Option<GeneralRenderer>>>,
        cache_dir: &std::path::Path,
    ) -> Result<Gfx, String> {
        let (width, height) = (width.max(1), height.max(1));
        let knob_on = vitars_platform::knobs::flag_or("VITARS_VULKAN_PRESENT", true);
        if crate::refounded_gfx::refounded_selected(knob_on) {
            match crate::refounded_gfx::RefoundedGfx::open(
                window,
                width,
                height,
                renderer.clone(),
                cache_dir,
            ) {
                Ok(gfx) => return Ok(Gfx::Refounded(Box::new(gfx))),
                Err(why) => {
                    tracing::warn!(
                        target: "vitars::gxm",
                        "Vulkan renderer could not open ({why}); \
                         falling back to wgpu on the same window"
                    );
                }
            }
        }
        WgpuGfx::from_window(window, width, height, renderer)
            .map(|gfx| Gfx::Wgpu(Box::new(gfx)))
    }

    pub fn take_pending_error(&mut self) -> Option<String> {
        match self {
            Gfx::Wgpu(gfx) => gfx.take_pending_error(),
            Gfx::Refounded(gfx) => gfx.pending_error.take(),
        }
    }

    pub fn is_lost(&self) -> bool {
        match self {
            Gfx::Wgpu(gfx) => gfx.is_lost(),
            // A failed Vulkan present falls back to wgpu in place; the
            // backend itself is never reported lost to the bridge.
            // A lost surface releases whole; the bridge
            // rebuilds on the next surface instead of a
            // wgpu surface on the dead window in place.
            Gfx::Refounded(gfx) => gfx.surface_lost(),
        }
    }

    pub fn set_scaling(&mut self, scaling: Scaling) {
        match self {
            Gfx::Wgpu(gfx) => gfx.set_scaling(scaling),
            Gfx::Refounded(gfx) => gfx.scaling = scaling,
        }
    }

    pub fn window(&self) -> *mut c_void {
        match self {
            Gfx::Wgpu(gfx) => gfx.window(),
            Gfx::Refounded(gfx) => gfx.window(),
        }
    }

    pub fn adapter_name(&self) -> &str {
        match self {
            Gfx::Wgpu(gfx) => gfx.adapter_name(),
            Gfx::Refounded(gfx) => gfx.adapter_name(),
        }
    }

    pub fn resize(&mut self, width: u32, height: u32) -> bool {
        match self {
            Gfx::Wgpu(gfx) => gfx.resize(width, height),
            Gfx::Refounded(gfx) => gfx.resize(width, height),
        }
    }

    pub fn release(&mut self) {
        match self {
            Gfx::Wgpu(gfx) => gfx.release(),
            Gfx::Refounded(gfx) => gfx.release(),
        }
    }

    /// Finish a held Vulkan chain with guest access at
    /// hand, landing its writebacks, before the backend
    /// is released for a window change. The wgpu backend
    /// holds nothing across presents.
    pub fn finish_held(
        &mut self,
        read_guest: &mut impl FnMut(u32, usize) -> Vec<u8>,
        write_guest: &mut impl FnMut(u32, &[u8]),
    ) {
        if let Err(why) = self.finish_held_result(read_guest, write_guest) {
            tracing::warn!(
                target: "vitars::gxm",
                "held Vulkan chain finish failed before window change ({why})"
            );
        }
    }



    /// Finish the held chain and land every owed writeback with
    /// guest access at hand: the drain, LoadExec and window-change
    /// paths, where no job follows to finish it. The pipeline head
    /// no longer runs this - the job finishes the held chain at
    /// its start, overlapped with the guest, and the head lands
    /// only what that finish stashed owed. The present wait the
    /// finish owes the next submit is remembered for it.
    pub fn finish_held_result(
        &mut self,
        read_guest: &mut impl FnMut(u32, usize) -> Vec<u8>,
        write_guest: &mut impl FnMut(u32, &[u8]),
    ) -> Result<(), String> {
        if let Gfx::Refounded(gfx) = self {
            gfx.finish_before_fallback(read_guest, write_guest)?;
        }
        Ok(())
    }

    /// Present this frame through wgpu after the Vulkan path
    /// already failed - in a pipelined job, or at its head - with
    /// the same contract as [`Gfx::present`]'s fallback.
    #[allow(clippy::too_many_arguments)]
    pub fn fall_back_present(
        &mut self,
        why: String,
        scenes: &[Scene],
        presents: &[u32],
        display: (u32, u32),
        fresh: bool,
        cpu_frame: Option<DisplayFrame>,
        read_guest: &mut impl FnMut(u32, usize) -> Vec<u8>,
        write_guest: &mut impl FnMut(u32, &[u8]),
    ) -> bool {
        match self {
            Gfx::Refounded(_) => self.fall_back_refounded(
                why,
                scenes,
                presents,
                display,
                fresh,
                cpu_frame,
                read_guest,
                write_guest,
            ),
            Gfx::Wgpu(gfx) => gfx.present(
                scenes,
                presents,
                display,
                fresh,
                cpu_frame,
                read_guest,
                write_guest,
            ),
        }
    }




    /// Present one guest frame on whichever backend owns the window,
    /// with the same contract as the wgpu path. A Vulkan present that
    /// fails rebuilds the wgpu backend on the same window and presents
    /// this same frame through it, so the failure costs one rebuild,
    /// not the title's picture.
    #[allow(clippy::too_many_arguments)]
    pub fn present(
        &mut self,
        scenes: &[Scene],
        presents: &[u32],
        display: (u32, u32),
        fresh: bool,
        cpu_frame: Option<DisplayFrame>,
        mut read_guest: impl FnMut(u32, usize) -> Vec<u8>,
        mut write_guest: impl FnMut(u32, &[u8]),
    ) -> bool {
        match self {
            Gfx::Wgpu(gfx) => {
                crate::frame_timing::drain_guest();
                gfx.present(
                scenes,
                presents,
                display,
                fresh,
                cpu_frame,
                read_guest,
                write_guest,
                )
            }
            Gfx::Refounded(gfx) => match gfx.present(
                scenes,
                display,
                fresh,
                cpu_frame.as_ref(),
                &mut read_guest,
                &mut write_guest,
            ) {
                Ok(ok) => ok,
                Err(why) => self.fall_back_refounded(
                    why,
                    scenes,
                    presents,
                    display,
                    fresh,
                    cpu_frame,
                    &mut read_guest,
                    &mut write_guest,
                ),
            },
        }
    }

    /// Give the window back to wgpu after the refounded
    /// renderer failed presenting: its swapchain drops
    /// before any wgpu surface is created on the window,
    /// then this frame presents through wgpu. Only a
    /// wgpu build failure on top reports false, with the
    /// error filed for the bridge.
    #[allow(clippy::too_many_arguments)]
    fn fall_back_refounded(
        &mut self,
        why: String,
        scenes: &[Scene],
        presents: &[u32],
        display: (u32, u32),
        fresh: bool,
        cpu_frame: Option<DisplayFrame>,
        read_guest: &mut impl FnMut(u32, usize) -> Vec<u8>,
        write_guest: &mut impl FnMut(u32, &[u8]),
    ) -> bool {
        let Gfx::Refounded(gfx) = self else {
            unreachable!("fall_back_refounded is only called on the refounded backend");
        };
        if gfx.surface_lost() {
            // The window may still stand connected after
            // a surface loss, and wgpu panics creating a
            // surface on it: finish the held chain,
            // release whole, and let the bridge rebuild
            // on the next surface.
            tracing::warn!(
                target: "vitars::gxm",
                "refounded Vulkan surface lost ({why}); releasing the window for rebuild"
            );
            if let Err(why) = gfx.finish_before_fallback(read_guest, write_guest) {
                tracing::warn!(
                    target: "vitars::gxm",
                    "held refounded chain finish failed at surface loss ({why})"
                );
            }
            gfx.pending_error = Some(format!(
                "refounded Vulkan surface lost ({why}); window released for rebuild"
            ));
            gfx.release();
            return false;
        }
        tracing::warn!(
            target: "vitars::gxm",
            "refounded Vulkan present failed ({why}); falling back to wgpu on the same window"
        );
        // A held chain finishes before its recorder and
        // device go; its frame already presented, so the
        // wgpu present below is this frame only, never a
        // double present of the held one.
        if let Err(why) = gfx.finish_before_fallback(read_guest, write_guest) {
            tracing::warn!(
                target: "vitars::gxm",
                "held refounded chain finish failed before fallback ({why})"
            );
        }
        let renderer = gfx.renderer.clone();
        let (window, width, height, scaling) = gfx.hand_over_window();
        match WgpuGfx::from_window(window, width, height, renderer) {
            Ok(mut wgpu) => {
                // Scenes completed early were never rendered
                // by a wgpu target while the refounded
                // renderer owned the window, so the wgpu
                // present would filter them out; clear the
                // mark on a clone, as the proven fallback
                // does.
                let uncompleted: Vec<Scene>;
                let scenes = if scenes.iter().any(|scene| scene.completed_early) {
                    uncompleted = scenes
                        .iter()
                        .cloned()
                        .map(|mut scene| {
                            scene.completed_early = false;
                            scene
                        })
                        .collect();
                    &uncompleted
                } else {
                    scenes
                };
                wgpu.last_cpu_frame = gfx.last_picture.take();
                wgpu.set_scaling(scaling);
                let ok = wgpu.present(
                    scenes,
                    presents,
                    display,
                    fresh,
                    cpu_frame,
                    read_guest,
                    write_guest,
                );
                *self = Gfx::Wgpu(Box::new(wgpu));
                ok
            }
            Err(message) => {
                // from_window released the window reference
                // on failure; hand_over_window already
                // forgot it here, so release cannot release
                // it twice.
                gfx.pending_error = Some(format!(
                    "refounded Vulkan present failed ({why}) and wgpu fallback failed: {message}"
                ));
                false
            }
        }
    }

}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FramePath {
    /// A CPU frame arrived: it is the latest picture and wins over
    /// scenes in the same take.
    Cpu,
    /// No new picture: the retained one is presented again.
    Retained,
    /// A fresh frame with scenes: it may draw on Vulkan pipelines,
    /// whole or not at all, chain included. A completed-early scene
    /// counts here exactly as the software picture includes it - no
    /// wgpu target already holds its image on this path.
    EligibleScenes,
    /// A fresh frame with no scene: the whole-frame software
    /// picture, which is its clear.
    Software,
}

/// Whether a retained present may skip re-presenting:
/// only while no writeback is owed and any held chain
/// is young. Past the bound the present falls through
/// and finishes the held chain, so its fence, commit
/// and writebacks cannot strand behind a shell loop
/// that presents nothing new.
pub(crate) fn retained_skip_allowed(held_age: Option<std::time::Duration>, owed: bool) -> bool {
    !owed && held_age.is_none_or(|age| age <= std::time::Duration::from_millis(100))
}

pub(crate) fn frame_path(scenes: &[Scene], fresh: bool, cpu_arrived: bool) -> FramePath {
    if cpu_arrived {
        FramePath::Cpu
    } else if !fresh {
        FramePath::Retained
    } else if !scenes.is_empty() {
        FramePath::EligibleScenes
    } else {
        FramePath::Software
    }
}


/// The drawn scene's readback as the frame picture, at the target
/// extent the render scene named. `None` when the extent is missing
/// or degenerate or the bytes are not exactly that extent's RGBA8,
/// so a malformed readback can never present as a picture. Alpha is
/// forced opaque, as scanout presents it and as the software picture
/// does.
pub(crate) fn drawn_picture(extent: Option<(u32, u32)>, mut rgba: Vec<u8>) -> Option<DisplayFrame> {
    let (width, height) = extent?;
    if width == 0 || height == 0 {
        return None;
    }
    let texels = (width as usize).checked_mul(height as usize)?;
    if rgba.len() == texels.checked_mul(8)? {
        // Float attachment halves: clamp to the presented byte.
        let mut out = Vec::with_capacity(texels * 4);
        for px in rgba.chunks_exact(8) {
            for lane in 0..4 {
                let half = u16::from_le_bytes([px[lane * 2], px[lane * 2 + 1]]);
                let value = vitars_core::software_rasterizer::half_to_f32(half);
                out.push((value.clamp(0.0, 1.0) * 255.0).round() as u8);
            }
        }
        rgba = out;
    }
    if rgba.len() != texels.checked_mul(4)? {
        return None;
    }
    for px in rgba.chunks_exact_mut(4) {
        px[3] = 255;
    }
    Some(DisplayFrame {
        base: 0,
        width,
        height,
        rgba,
    })
}

/// The background clear as Vulkan floats, matching `CLEAR`.
pub(crate) fn clear_colour() -> [f32; 4] {
    [
        CLEAR[0] as f32 / 255.0,
        CLEAR[1] as f32 / 255.0,
        CLEAR[2] as f32 / 255.0,
        1.0,
    ]
}

/// The addresses some draw of the frame samples, where the
/// writeback knob's `skip=sampled` holds those targets back.
pub(crate) fn sampled_addrs(scenes: &[Scene]) -> HashSet<u32> {
    if vitars_core::rtt_writeback::writeback_skips_sampled() {
        scenes
            .iter()
            .flat_map(|scene| scene.draws.iter())
            .flat_map(|draw| draw.textures.iter().chain(draw.vertex_textures.iter()))
            .map(|texture| texture.data_addr)
            .collect()
    } else {
        HashSet::new()
    }
}

/// Crop one target's writeback region out of its readback
/// bytes, as `(guest address, width, height, bytes)`: the
/// shape check both selections share, so a malformed
/// readback is declined the same way held or synchronous.
pub(crate) fn crop_writeback(
    target_width: u32,
    target_height: u32,
    target_rgba: &[u8],
    (x, y, width, height, addr): (u32, u32, u32, u32, u32),
) -> Option<(u32, u32, u32, Vec<u8>)> {
    if target_height == 0 || !target_rgba.len().is_multiple_of(target_height as usize) {
        return None;
    }
    let row = target_rgba.len() / target_height as usize;
    let bpp = row / target_width.max(1) as usize;
    if !matches!(bpp, 4 | 8)
        || row != target_width as usize * bpp
        || x + width > target_width
        || y + height > target_height
    {
        return None;
    }
    let mut rgba = Vec::with_capacity(width as usize * height as usize * bpp);
    for line in y..y + height {
        let at = line as usize * row + x as usize * bpp;
        rgba.extend_from_slice(&target_rgba[at..at + width as usize * bpp]);
    }
    Some((addr, width, height, rgba))
}

/// The drawn targets to put back into guest memory, as
/// `(guest colour address, width, height, straight RGBA8)`: the same
/// selection the wgpu writeback makes - the texel cap, the region a
/// larger target's last draw painted, `skip=sampled`, and only the
/// target the frame's surface at that address names.
pub(crate) fn select_writebacks(
    targets: &[GuestChainTarget],
    scenes: &[Scene],
) -> Vec<(u32, u32, u32, Vec<u8>)> {
    use vitars_core::rtt_writeback::{
        rtt_writeback_texels, writeback_region, writes_back_target,
    };
    let cap = rtt_writeback_texels();
    if cap == 0 {
        return Vec::new();
    }
    let sampled = sampled_addrs(scenes);
    let mut out = Vec::new();
    for (index, target) in targets.iter().enumerate() {
        // A composed target appears once per pass into it; only
        // its latest image is the surface's final contents.
        if targets[index + 1..]
            .iter()
            .any(|later| later.data_addr == target.data_addr)
        {
            continue;
        }
        // A raw multisample target's readback is the
        // resolved picture, never bytes for its grid.
        if target.raw_msaa
            || target.data_addr == 0
            || sampled.contains(&target.data_addr)
            || !writes_back_target(scenes, target.data_addr, target.width, target.height)
        {
            continue;
        }
        let Some(region) =
            writeback_region(scenes, target.data_addr, target.width, target.height, cap)
        else {
            continue;
        };
        if let Some(writeback) = crop_writeback(target.width, target.height, &target.rgba, region) {
            out.push(writeback);
        }
    }
    out
}

/// One colour writeback a held chain owes guest memory,
/// planned at submission from the frame's scenes alone:
/// the target it names by address and extent, the region
/// `select_writebacks` would crop, and the surface
/// `apply_one` writes through. The scenes themselves are
/// not held - their geometry would copy whole every
/// frame - so everything the selection and the apply
/// need from them is settled here, while they are at hand.
pub(crate) struct HeldWriteback {
    addr: u32,
    width: u32,
    height: u32,
    region: (u32, u32, u32, u32, u32),
    surface: vitars_core::capture::ColorSurface,
    /// Fingerprint of the exact guest region at plan
    /// time. The guest runs before these pixels land -
    /// pipelined, two heads pass first; if it wrote into
    /// the region meanwhile the fingerprint breaks and
    /// the held write drops, so a recycled block or a
    /// fresher guest write is never overwritten by stale
    /// pixels. The one landing allowed to move it is our
    /// own owed writeback covering the whole region,
    /// refreshed at the head it lands.
    baseline: Option<(u64, usize)>,
}

/// A writeback harvested and ready to land: guest
/// address, extent, bytes, its surface, and the held
/// baseline the region must still match.
pub(crate) type OwedWriteback = (
    u32,
    u32,
    u32,
    Vec<u8>,
    vitars_core::capture::ColorSurface,
    Option<(u64, usize)>,
);

/// One depth writeback a chain may owe guest memory, planned
/// at the head from the frame's scenes alone: the planes it
/// would land, by address, extent, stride and sample width,
/// and the baseline fingerprint of each plane's exact guest
/// rows at plan time. The job pairs the writeback it actually
/// harvested with a plan by that identity; a writeback no plan
/// names, or whose plane the guest rewrote meanwhile, drops
/// instead of landing unguarded a frame late.
pub(crate) struct HeldDepthWriteback {
    depth_addr: u32,
    stencil_addr: u32,
    width: u32,
    height: u32,
    stride_samples: u32,
    depth_sample_bytes: u32,
    depth_baseline: Option<(u64, usize)>,
    stencil_baseline: Option<(u64, usize)>,
}

/// A depth writeback harvested and ready to land, with the
/// head's baseline for each plane: `(writeback, depth
/// baseline, stencil baseline)`. A plane with bytes and no
/// baseline - unreadable at the head, or never planned -
/// drops the whole writeback, so half a surface never lands
/// fresh beside a stale other half.
pub(crate) type OwedDepthWriteback = (
    GuestDepthWriteback,
    Option<(u64, usize)>,
    Option<(u64, usize)>,
);

/// Every writeback one frame may owe, planned together at the
/// head (or at a synchronous submission) while the guest is
/// stopped: colour and depth, each baseline-guarded.
#[derive(Default)]
pub(crate) struct HeldWritebacks {
    colour: Vec<HeldWriteback>,
    depth: Vec<HeldDepthWriteback>,
}

impl HeldWritebacks {
    /// Colour and depth plans together, fingerprinted
    /// at the head: the refounded backend's held chain
    /// owes both, its depth copies queued in their
    /// passes and harvesting at the finish.
    pub(crate) fn planned(
        colour: Vec<HeldWriteback>,
        depth: Vec<HeldDepthWriteback>,
    ) -> Self {
        Self { colour, depth }
    }
}

/// Plan the writebacks a held chain will owe, mirroring
/// `select_writebacks` scene-side: the texel cap, the
/// painted region, `skip=sampled`, and the surface the
/// frame names at each address. The target-side checks -
/// latest pass at the address, extent matching the
/// surface, readback shape - run at the finish in
/// `held_writebacks`, against the targets the chain
/// actually drew.
pub(crate) fn plan_writebacks(
    scenes: &[Scene],
    read_guest: &mut impl FnMut(u32, usize) -> Vec<u8>,
) -> Vec<HeldWriteback> {
    use vitars_core::rtt_writeback::{rtt_writeback_texels, surface_for, writeback_region};
    let cap = rtt_writeback_texels();
    if cap == 0 {
        return Vec::new();
    }
    let sampled = sampled_addrs(scenes);
    let mut planned: Vec<HeldWriteback> = Vec::new();
    for scene in scenes {
        let Some(colour) = scene.color.as_ref() else {
            continue;
        };
        let addr = colour.data_addr;
        if addr == 0
            || sampled.contains(&addr)
            || planned.iter().any(|held| held.addr == addr)
        {
            continue;
        }
        // The frame's surface at the address, as
        // `writes_back_target` judges it: the last scene
        // naming it, whose extent the drawn target must
        // match at the finish.
        let Some(surface) = surface_for(scenes, addr) else {
            continue;
        };
        let Some(region) = writeback_region(scenes, addr, surface.width, surface.height, cap)
        else {
            continue;
        };
        let (_, _, width, height, region_addr) = region;
        let (parent_width, parent_height) = (surface.width, surface.height);
        // The region as a surface of its own, exactly
        // as the synchronous apply reconstructs it.
        let surface = vitars_core::capture::ColorSurface {
            data_addr: region_addr,
            width,
            height,
            ..surface
        };
        let baseline =
            vitars_core::rtt_writeback::region_fingerprint(region_addr, &surface, read_guest);
        planned.push(HeldWriteback {
            addr,
            width: parent_width,
            height: parent_height,
            region,
            surface,
            baseline,
        });
    }
    planned
}


/// The same harvest over the refounded chain's
/// targets, named by the same fields: one selection
/// rule for both renderers' held chains, so a
/// writeback lands or drops identically whichever
/// backend drew the frame.
pub(crate) fn held_writebacks(
    targets: &[GuestChainTarget],
    plans: &HeldWritebacks,
) -> (Vec<OwedWriteback>, Vec<OwedDepthWriteback>) {
    let named: Vec<(u32, u32, u32, bool, &[u8])> = targets
        .iter()
        .map(|target| {
            (
                target.data_addr,
                target.width,
                target.height,
                target.raw_msaa,
                &target.rgba[..],
            )
        })
        .collect();
    let colour = held_writebacks_named(&named, &plans.colour);
    let depth: Vec<GuestDepthWriteback> = targets
        .iter()
        .flat_map(|target| target.depth_writeback.iter().cloned())
        .collect();
    let depth = if vitars_core::rtt_writeback::writeback_skips_write() {
        Vec::new()
    } else {
        held_depth_writebacks(depth.iter(), &plans.depth)
    };
    (colour, depth)
}

fn held_writebacks_named(
    targets: &[(u32, u32, u32, bool, &[u8])],
    plans: &[HeldWriteback],
) -> Vec<OwedWriteback> {
    let mut out = Vec::new();
    for (index, &(data_addr, width, height, raw_msaa, rgba)) in targets.iter().enumerate() {
        if raw_msaa
            || targets[index + 1..]
                .iter()
                .any(|later| later.0 == data_addr)
        {
            continue;
        }
        let Some(plan) = plans.iter().find(|plan| {
            plan.addr == data_addr && plan.width == width && plan.height == height
        }) else {
            continue;
        };
        if let Some((addr, width, height, rgba)) = crop_writeback(width, height, rgba, plan.region)
        {
            out.push((addr, width, height, rgba, plan.surface, plan.baseline));
        }
    }
    out
}

/// Plan the depth writebacks a chain may owe, mirroring the
/// renderer's own depth plan scene-side: a FORCE_STOREd,
/// linear, known-format depth surface at a stride covering
/// the extent, within the same texel cap. It is a
/// superset - draws and the ZLS knob can only refuse a
/// plan the head made, costing its fingerprint - so every
/// writeback the job harvests finds its baseline here,
/// and one that does not is dropped, never landed
/// unguarded. A multisampled scene plans both extents the
/// renderer may harvest: the stored sample grid a pass at
/// the guest count writes, and the raster extent one
/// sample writes, each priced and fingerprinted at its
/// own rows. A depth-only scene plans from its captured
/// target extent at one sample, as the renderer draws
/// the colour-less pass at its depth extent and plans
/// its writeback from that extent, so the plan pairs
/// with its harvest. Baselines fingerprint the exact rows
/// each plane would overwrite, padding excluded, with
/// the guest stopped.
pub(crate) fn plan_depth_writebacks(
    scenes: &[Scene],
    read_guest: &mut impl FnMut(u32, usize) -> Vec<u8>,
) -> Vec<HeldDepthWriteback> {
    use vitars_core::rtt_writeback::{plane_fingerprint, rtt_writeback_texels};
    let cap = rtt_writeback_texels();
    if cap == 0 || vitars_core::rtt_writeback::writeback_skips_write() {
        return Vec::new();
    }
    let mut planned: Vec<HeldDepthWriteback> = Vec::new();
    for scene in scenes {
        let Some(depth) = scene.depth.as_ref() else {
            continue;
        };
        // A depth-only pass names its extent through the
        // captured target extent alone, as above.
        let Some((width, height)) = scene
            .color
            .as_ref()
            .map(|colour| (colour.width, colour.height))
            .or(scene.target_extent)
        else {
            continue;
        };
        let zls = depth.zls_control;
        // FORCE_STORE, linear type and a depth address:
        // the renderer's conditions, read off the captured
        // surface. Cap and stride judge each extent below.
        if width == 0
            || height == 0
            || zls & 0x4 == 0
            || zls & 0x0001_1000 != 0
            || depth.depth_addr == 0
        {
            continue;
        }
        let stride_samples = (((zls >> 3) & 0xff) + 1) * 32;
        // The builder names no separate stencil plane where the
        // guest named the depth address itself.
        let stencil_addr = if depth.stencil_addr == depth.depth_addr {
            0
        } else {
            depth.stencil_addr
        };
        // (write depth, write separate stencil, depth sample
        // bytes) by `zlsControl` format, as the renderer spells
        // the guest planes: DF32/DF32M and D16 depth alone,
        // the _S8 pair beside a stencil plane, S8D24 packed
        // into the depth word, S8 stencil alone.
        let (write_depth, write_stencil, depth_sample_bytes) = match zls & 0x07EE_E000 {
            0x0004_4000 | 0x000C_C000 => (true, false, 4),
            0x0244_4000 => (true, false, 2),
            0x0006_6000 | 0x000E_E000 => (true, stencil_addr != 0, 4),
            0x0126_6000 => (true, false, 4),
            0x0002_2000 if stencil_addr != 0 => (false, true, 4),
            _ => continue,
        };
        let (scale_x, scale_y) = match scene.multisample {
            1 => (2, 1),
            2 => (2, 2),
            _ => (1, 1),
        };
        let mut extents = vec![(width, height)];
        let stored = (width.saturating_mul(scale_x), height.saturating_mul(scale_y));
        if stored != (width, height) {
            extents.push(stored);
        }
        for (width, height) in extents {
            if u64::from(width) * u64::from(height) > u64::from(cap)
                || stride_samples < width
                || planned.iter().any(|held| {
                    held.depth_addr == depth.depth_addr
                        && held.stencil_addr == stencil_addr
                        && held.width == width
                        && held.height == height
                        && held.stride_samples == stride_samples
                        && held.depth_sample_bytes == depth_sample_bytes
                })
            {
                continue;
            }
            let depth_baseline = write_depth
                .then(|| {
                    plane_fingerprint(
                        depth.depth_addr,
                        height as usize,
                        stride_samples as usize * depth_sample_bytes as usize,
                        width as usize * depth_sample_bytes as usize,
                        read_guest,
                    )
                })
                .flatten();
            let stencil_baseline = write_stencil
                .then(|| {
                    plane_fingerprint(
                        stencil_addr,
                        height as usize,
                        stride_samples as usize,
                        width as usize,
                        read_guest,
                    )
                })
                .flatten();
            planned.push(HeldDepthWriteback {
                depth_addr: depth.depth_addr,
                stencil_addr,
                width,
                height,
                stride_samples,
                depth_sample_bytes,
                depth_baseline,
                stencil_baseline,
            });
        }
    }
    planned
}

/// Harvest a finished chain's depth writebacks from its
/// targets, pairing each with the head plan that names it.
/// A writeback no unused plan names drops here, logged once
/// per address: the head is the only place a baseline could
/// have been taken with the guest stopped, so an unpaired
/// plane has no proof the guest left it alone.
fn held_depth_writebacks<'a>(
    writebacks: impl Iterator<Item = &'a GuestDepthWriteback>,
    plans: &[HeldDepthWriteback],
) -> Vec<OwedDepthWriteback> {
    let mut used = vec![false; plans.len()];
    let mut out = Vec::new();
    for writeback in writebacks {
        let paired = plans.iter().enumerate().find(|(index, plan)| {
            !used[*index]
                && plan.depth_addr == writeback.depth_addr
                && plan.stencil_addr == writeback.stencil_addr
                && plan.width == writeback.width
                && plan.height == writeback.height
                && plan.stride_samples == writeback.stride_samples
                && plan.depth_sample_bytes == writeback.depth_sample_bytes
        });
        match paired {
            Some((index, plan)) => {
                used[index] = true;
                out.push((
                    writeback.clone(),
                    plan.depth_baseline,
                    plan.stencil_baseline,
                ));
            }
            None => {
                if vitars_core::rtt_writeback::report_once(
                    0x7300_0000_0000_0000 ^ u64::from(writeback.depth_addr),
                ) {
                    tracing::warn!(
                        target: "vitars::gxm",
                        "dropping owed depth writeback at {:#x}: no head plan                          fingerprinted its planes, so it cannot land a frame late",
                        writeback.depth_addr
                    );
                }
            }
        }
    }
    out
}

/// Stash a finished chain's writebacks owed to the next head,
/// through the head's plans: the harvest the pipelined job
/// runs where no guest access is at hand. Returns how many
/// writebacks stashed, colour and depth together.
pub(crate) fn stash_owed_writebacks(
    targets: &[GuestChainTarget],
    plans: &HeldWritebacks,
    owed: &mut Vec<OwedWriteback>,
    owed_depth: &mut Vec<OwedDepthWriteback>,
) -> usize {
    let (colour, depth) = held_writebacks(targets, plans);
    let depth = if vitars_core::rtt_writeback::writeback_skips_write() {
        Vec::new()
    } else {
        depth
    };
    let count = colour.len() + depth.len();
    owed.extend(colour);
    owed_depth.extend(depth);
    count
}

/// The geometry one guarded colour landing actually wrote:
/// the region address, the rows and columns the shared
/// apply wrote at its effective stride, and the surface
/// format. A later baseline may absorb this landing only
/// where these rows cover every row it fingerprinted -
/// address alone proves nothing about a smaller extent, a
/// changed stride or an offset overlap, whose uncovered
/// bytes the owed guard never checked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LandedWriteback {
    addr: u32,
    width: u32,
    height: u32,
    stride_pixels: u32,
    format: u32,
}

impl LandedWriteback {
    /// Whether the landed rows cover every row a baseline
    /// fingerprinted for `surface` at `addr`: same address
    /// and format, and each fingerprinted row inside the
    /// union of the landed rows, in pixel units - the
    /// shared format makes the byte rows scale alike.
    fn covers(&self, addr: u32, surface: &vitars_core::capture::ColorSurface) -> bool {
        self.addr == addr
            && self.format == surface.format
            && rows_cover(
                u64::from(self.height),
                u64::from(self.stride_pixels),
                u64::from(self.width),
                u64::from(surface.height),
                u64::from(surface.stride_pixels.max(surface.width)),
                u64::from(surface.width),
            )
    }
}

/// The geometry one guarded depth plane landing actually
/// wrote, in bytes: the plane address and its rows at
/// their stride. The depth counterpart of
/// [`LandedWriteback`], for the same coverage rule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LandedPlane {
    addr: u32,
    height: u32,
    stride_bytes: usize,
    row_bytes: usize,
}

impl LandedPlane {
    fn covers(&self, addr: u32, height: u32, stride_bytes: usize, row_bytes: usize) -> bool {
        self.addr == addr
            && rows_cover(
                u64::from(self.height),
                self.stride_bytes as u64,
                self.row_bytes as u64,
                u64::from(height),
                stride_bytes as u64,
                row_bytes as u64,
            )
    }
}

/// Whether the landed rows - `landed_rows` rows of
/// `landed_row_len` at `landed_stride` pitch from a shared
/// origin - cover every held row of `held_row_len` at
/// `held_stride`. Both row sets start at the origin and
/// ascend, so one pass with a landed-row cursor decides
/// it; a gap anywhere is partial overlap and covers
/// nothing, however much else overlaps.
fn rows_cover(
    landed_rows: u64,
    landed_stride: u64,
    landed_row_len: u64,
    held_rows: u64,
    held_stride: u64,
    held_row_len: u64,
) -> bool {
    if landed_rows == 0 || landed_row_len == 0 || held_rows == 0 || held_row_len == 0 {
        return false;
    }
    let (landed_stride, landed_row_len) = (u128::from(landed_stride), u128::from(landed_row_len));
    let (held_stride, held_row_len) = (u128::from(held_stride), u128::from(held_row_len));
    let mut landed_row = 0u64;
    for held_row in 0..held_rows {
        let start = u128::from(held_row) * held_stride;
        let end = start + held_row_len;
        let mut covered_to = start;
        while covered_to < end {
            while landed_row < landed_rows
                && u128::from(landed_row) * landed_stride + landed_row_len <= covered_to
            {
                landed_row += 1;
            }
            if landed_row >= landed_rows {
                return false;
            }
            let landed_start = u128::from(landed_row) * landed_stride;
            if landed_start > covered_to {
                return false;
            }
            covered_to = landed_start + landed_row_len;
        }
    }
    true
}


/// Land owed writebacks, colour then depth, one at a time
/// in frame order: the finish every head, drain and
/// synchronous present runs with guest access at hand.
/// After each landing, the baselines still waiting - the
/// owed writebacks behind it and the held chain's plans in
/// `pending` - refresh where the landed rows cover their
/// fingerprinted rows. Those baselines predate the
/// landing: a non-deferrable chain stashed behind the held
/// chain in the same job planned before the held pixels
/// landed, exactly as the held plan did, and unrefreshed
/// either would read our own landing as a guest write and
/// drop. Returns the colour landings that landed under a
/// passing baseline guard; a dropped owed writeback is
/// never among them and refreshes nothing.
pub(crate) fn land_owed_writebacks(
    mut owed: Vec<OwedWriteback>,
    mut owed_depth: Vec<OwedDepthWriteback>,
    pending: &mut HeldWritebacks,
    read_guest: &mut impl FnMut(u32, usize) -> Vec<u8>,
    write_guest: &mut impl FnMut(u32, &[u8]),
) -> Vec<LandedWriteback> {
    let mut landed_all = Vec::new();
    for index in 0..owed.len() {
        let Some(landed) = apply_owed_writeback(&owed[index], read_guest, write_guest) else {
            continue;
        };
        for remaining in &mut owed[index + 1..] {
            let (addr, surface) = (remaining.0, remaining.4);
            refresh_colour_baseline(&mut remaining.5, addr, &surface, &landed, read_guest);
        }
        refresh_pending_baselines(&mut pending.colour, &landed, read_guest);
        landed_all.push(landed);
    }
    if !vitars_core::rtt_writeback::writeback_skips_write() {
        for index in 0..owed_depth.len() {
            for landed in apply_owed_depth_writeback(&owed_depth[index], read_guest, write_guest)
            {
                for remaining in &mut owed_depth[index + 1..] {
                    refresh_owed_depth_baselines(remaining, &landed, read_guest);
                }
                refresh_pending_depth_baselines(&mut pending.depth, &landed, read_guest);
            }
        }
    }
    landed_all
}

/// Re-fingerprint one colour baseline after a landing
/// whose rows cover its whole fingerprinted region,
/// mirroring `plan_writebacks`' fingerprint of the region
/// surface. The owed guard passing proves the guest left
/// the covered rows alone since the owed plan - before
/// this baseline was taken - so the only bytes that
/// changed under it are our own landing, and refreshing
/// absorbs exactly those. Partial coverage, a different
/// address or format, and a baseline that was never taken
/// all keep the baseline whole: nothing proved the rest
/// untouched, and the writeback drops rather than absorb
/// a guest write no guard saw.
fn refresh_colour_baseline(
    baseline: &mut Option<(u64, usize)>,
    addr: u32,
    surface: &vitars_core::capture::ColorSurface,
    landed: &LandedWriteback,
    read_guest: &mut impl FnMut(u32, usize) -> Vec<u8>,
) {
    if baseline.is_some()
        && landed.covers(addr, surface)
        && let Some(fresh) =
            vitars_core::rtt_writeback::region_fingerprint(addr, surface, read_guest)
    {
        *baseline = Some(fresh);
    }
}

/// Refresh the held chain's colour plans after one owed
/// landing, each under the coverage rule above.
fn refresh_pending_baselines(
    plans: &mut [HeldWriteback],
    landed: &LandedWriteback,
    read_guest: &mut impl FnMut(u32, usize) -> Vec<u8>,
) {
    for plan in plans {
        refresh_colour_baseline(
            &mut plan.baseline,
            plan.region.4,
            &plan.surface,
            landed,
            read_guest,
        );
    }
}

/// Re-fingerprint one depth plane baseline after a landing
/// whose rows cover its whole fingerprinted plane, under
/// the same rule as colour.
fn refresh_plane_baseline(
    baseline: &mut Option<(u64, usize)>,
    addr: u32,
    height: u32,
    stride_bytes: usize,
    row_bytes: usize,
    landed: &LandedPlane,
    read_guest: &mut impl FnMut(u32, usize) -> Vec<u8>,
) {
    if baseline.is_some()
        && landed.covers(addr, height, stride_bytes, row_bytes)
        && let Some(fresh) = vitars_core::rtt_writeback::plane_fingerprint(
            addr,
            height as usize,
            stride_bytes,
            row_bytes,
            read_guest,
        )
    {
        *baseline = Some(fresh);
    }
}

/// Refresh one waiting owed depth writeback's plane
/// baselines after a depth landing.
fn refresh_owed_depth_baselines(
    remaining: &mut OwedDepthWriteback,
    landed: &LandedPlane,
    read_guest: &mut impl FnMut(u32, usize) -> Vec<u8>,
) {
    let (depth_addr, stencil_addr, width, height, stride_samples, sample_bytes) = (
        remaining.0.depth_addr,
        remaining.0.stencil_addr,
        remaining.0.width,
        remaining.0.height,
        remaining.0.stride_samples as usize,
        remaining.0.depth_sample_bytes as usize,
    );
    refresh_plane_baseline(
        &mut remaining.1,
        depth_addr,
        height,
        stride_samples * sample_bytes,
        width as usize * sample_bytes,
        landed,
        read_guest,
    );
    refresh_plane_baseline(
        &mut remaining.2,
        stencil_addr,
        height,
        stride_samples,
        width as usize,
        landed,
        read_guest,
    );
}

/// Refresh the held chain's depth plans after one depth
/// landing, each plane under the coverage rule above.
fn refresh_pending_depth_baselines(
    plans: &mut [HeldDepthWriteback],
    landed: &LandedPlane,
    read_guest: &mut impl FnMut(u32, usize) -> Vec<u8>,
) {
    for plan in plans {
        let stride_samples = plan.stride_samples as usize;
        let sample_bytes = plan.depth_sample_bytes as usize;
        refresh_plane_baseline(
            &mut plan.depth_baseline,
            plan.depth_addr,
            plan.height,
            stride_samples * sample_bytes,
            plan.width as usize * sample_bytes,
            landed,
            read_guest,
        );
        refresh_plane_baseline(
            &mut plan.stencil_baseline,
            plan.stencil_addr,
            plan.height,
            stride_samples,
            plan.width as usize,
            landed,
            read_guest,
        );
    }
}

/// Land one harvested writeback in guest memory through
/// the shared apply, whose ownership guards drop a write
/// the guest has recycled the memory under meanwhile.
/// Returns the geometry landed under a baseline guard
/// that passed and a write the shared apply accepted: no
/// baseline, no proof the guest left the region alone, so
/// the landing is never reported for a baseline refresh.
/// The reported rows are the apply's own - extent capped
/// at the surface, at its effective stride - and only
/// where they lie inside the fingerprinted rows: past the
/// first row a stride the fingerprint did not use writes
/// bytes its guard never checked, so such a landing
/// refreshes nothing.
fn apply_owed_writeback(
    owed: &OwedWriteback,
    read_guest: &mut impl FnMut(u32, usize) -> Vec<u8>,
    write_guest: &mut impl FnMut(u32, &[u8]),
) -> Option<LandedWriteback> {
    let (addr, width, height, rgba, surface, baseline) = owed;
    // The guest ran since the hold: a region it wrote
    // into meanwhile is its own, and the held pixels
    // drop rather than overwrite fresher bytes. No
    // baseline (an unreadable region at hold time)
    // leaves the shared apply's guards to judge.
    if let Some(baseline) = baseline
        && !vitars_core::rtt_writeback::region_matches(*addr, surface, *baseline, read_guest)
    {
        if vitars_core::rtt_writeback::report_once(0x7200_0000_0000_0000 ^ *addr as u64) {
            tracing::warn!(
                target: "vitars::gxm",
                "dropping held colour writeback at {addr:#x}: guest wrote into the region while the chain was held"
            );
        }
        return None;
    }
    if !vitars_core::rtt_writeback::apply_one(
        *addr,
        *width,
        *height,
        rgba,
        surface,
        read_guest,
        write_guest,
    ) {
        return None;
    }
    let landed = LandedWriteback {
        addr: *addr,
        width: (*width).min(surface.width),
        height: (*height).min(surface.height),
        stride_pixels: surface.stride_pixels.max(*width),
        format: surface.format,
    };
    let fingerprinted_stride = surface.stride_pixels.max(surface.width);
    (baseline.is_some()
        && landed.width > 0
        && landed.height > 0
        && (landed.height == 1 || landed.stride_pixels == fingerprinted_stride))
        .then_some(landed)
}


/// The same landing over the refounded chain's targets:
/// one plane spelling and one stride rule for both
/// renderers, so a depth writeback lands identically
/// whichever backend drew the frame.
pub(crate) fn apply_depth_writebacks(
    targets: &[GuestChainTarget],
    write_guest: &mut impl FnMut(u32, &[u8]),
) {
    let writebacks: Vec<&GuestDepthWriteback> = targets
        .iter()
        .flat_map(|target| target.depth_writeback.iter())
        .collect();
    apply_depth_writeback_refs(&writebacks, write_guest);
}

/// Land one depth writeback stashed owed by a pipelined
/// job or a quiet finish, at the next head, through the
/// same whole-plane rule - but only where each plane
/// still matches the baseline the head fingerprinted
/// before the guest resumed. The guest ran a whole frame
/// since: a plane it CPU-wrote, recycled or handed to
/// another surface is its own, and the owed depth drops
/// whole rather than overwriting fresher bytes. A plane
/// with bytes and no baseline drops too: unproven is
/// unlanded. Returns the planes actually written, for
/// the sequential baseline refresh; a dropped or
/// malformed writeback reports none.
fn apply_owed_depth_writeback(
    owed: &OwedDepthWriteback,
    read_guest: &mut impl FnMut(u32, usize) -> Vec<u8>,
    write_guest: &mut impl FnMut(u32, &[u8]),
) -> Vec<LandedPlane> {
    let (writeback, depth_baseline, stencil_baseline) = owed;
    let planes = [
        (
            writeback.depth_addr,
            writeback.depth.is_empty(),
            writeback.depth_sample_bytes,
            *depth_baseline,
        ),
        (
            writeback.stencil_addr,
            writeback.stencil.is_empty(),
            1,
            *stencil_baseline,
        ),
    ];
    let untouched = planes.iter().all(|&(addr, empty, sample_bytes, baseline)| {
        empty
            || baseline.is_some_and(|baseline| {
                vitars_core::rtt_writeback::plane_matches(
                    addr,
                    writeback.height as usize,
                    writeback.stride_samples as usize * sample_bytes as usize,
                    writeback.width as usize * sample_bytes as usize,
                    baseline,
                    read_guest,
                )
            })
    });
    if !untouched {
        if vitars_core::rtt_writeback::report_once(
            0x7400_0000_0000_0000 ^ u64::from(writeback.depth_addr),
        ) {
            tracing::warn!(
                target: "vitars::gxm",
                "dropping owed depth writeback at {:#x}: guest wrote into                      the plane while the present was pipelined",
                writeback.depth_addr
            );
        }
        return Vec::new();
    }
    apply_depth_writeback_refs(&[writeback], write_guest)
}

/// Write each depth writeback's planes row by row at the
/// guest stride, returning the planes written whole: a
/// plane whose rows run past the guest address space is
/// written only as far as they reach and never reported,
/// so no baseline refresh absorbs a partial landing.
fn apply_depth_writeback_refs(
    writebacks: &[&GuestDepthWriteback],
    write_guest: &mut impl FnMut(u32, &[u8]),
) -> Vec<LandedPlane> {
    let mut landed = Vec::new();
    for writeback in writebacks {
        let (width, height) = (writeback.width as usize, writeback.height as usize);
        if width == 0 || height == 0 || writeback.stride_samples < writeback.width {
            continue;
        }
        if vitars_core::rtt_writeback::writeback_skipped(writeback.depth_addr)
            || vitars_core::rtt_writeback::writeback_skipped(writeback.stencil_addr)
        {
            continue;
        }
        let sample = writeback.depth_sample_bytes as usize;
        let depth_whole = writeback.depth.is_empty()
            || (writeback.depth_addr != 0
                && sample != 0
                && writeback.depth.len() == width * height * sample);
        let stencil_whole = writeback.stencil.is_empty()
            || (writeback.stencil_addr != 0 && writeback.stencil.len() == width * height);
        if !depth_whole || !stencil_whole {
            continue;
        }
        let plane_fits = |addr: u32, stride_bytes: usize, row_bytes: usize| {
            u64::from(addr) + (height as u64 - 1) * stride_bytes as u64 + row_bytes as u64
                <= u64::from(u32::MAX) + 1
        };
        if !writeback.depth.is_empty() {
            for row in 0..height {
                let Some(addr) = writeback
                    .depth_addr
                    .checked_add((row as u32) * writeback.stride_samples * sample as u32)
                else {
                    break;
                };
                write_guest(
                    addr,
                    &writeback.depth[row * width * sample..(row + 1) * width * sample],
                );
            }
            let stride_bytes = writeback.stride_samples as usize * sample;
            let row_bytes = width * sample;
            if plane_fits(writeback.depth_addr, stride_bytes, row_bytes) {
                landed.push(LandedPlane {
                    addr: writeback.depth_addr,
                    height: writeback.height,
                    stride_bytes,
                    row_bytes,
                });
            }
        }
        if !writeback.stencil.is_empty() {
            for row in 0..height {
                let Some(addr) = writeback
                    .stencil_addr
                    .checked_add((row as u32) * writeback.stride_samples)
                else {
                    break;
                };
                write_guest(addr, &writeback.stencil[row * width..(row + 1) * width]);
            }
            let stride_bytes = writeback.stride_samples as usize;
            if plane_fits(writeback.stencil_addr, stride_bytes, width) {
                landed.push(LandedPlane {
                    addr: writeback.stencil_addr,
                    height: writeback.height,
                    stride_bytes,
                    row_bytes: width,
                });
            }
        }
    }
    landed
}


/// Rasterise one fresh guest frame for direct Vulkan presentation:
/// the whole-frame software picture a refused chain and a malformed
/// readback fall back to.
/// Every scene is included, completed-early ones too: unlike the wgpu
/// present, no renderer target already holds their image on this path
/// (the completion hook has no renderer to run), and the software
/// chain builds fresh targets per frame, so including them feeds the
/// composite instead of doubling an accumulating target. A corrupt
/// display extent falls back to the panel rather than allocating from
/// guest geometry. Alpha is forced opaque, as scanout presents it.
pub(crate) fn render_gxm_frame(scenes: &[Scene], display: (u32, u32)) -> DisplayFrame {
    let (width, height) = scene_frame_extent(display);
    let mut fb = vitars_core::software_rasterizer::render_frame_chain(scenes, width, height, CLEAR, 1);
    for px in fb.rgba.chunks_exact_mut(4) {
        px[3] = 255;
    }
    DisplayFrame { base: 0, width: fb.width, height: fb.height, rgba: fb.rgba,
    }
}

fn scene_frame_extent(display: (u32, u32)) -> (u32, u32) {
    const MAX_PIXELS: u64 = 2048 * 2048;
    let (width, height) = display;
    if width == 0
        || height == 0
        || width > 4096
        || height > 4096
        || u64::from(width) * u64::from(height) > MAX_PIXELS
    {
        (960, 544)
    } else {
        (width, height)
    }
}


/// Clear `view` to the background colour.
fn clear_view(encoder: &mut wgpu::CommandEncoder, view: &wgpu::TextureView) {
    let color = wgpu::Color {
        r: 11.0 / 255.0,
        g: 11.0 / 255.0,
        b: 18.0 / 255.0,
        a: 1.0,
    };
    let _ = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("clear"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(color),
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
}

/// Depth buffer for the stage size.
fn make_depth(device: &wgpu::Device, width: u32, height: u32) -> wgpu::TextureView {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("depth"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: depth_format(),
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    tex.create_view(&Default::default())
}

/// Fit the guest picture inside the surface under `mode`, letterboxed.
/// Integer scaling falls back to fit when the picture is larger than the
/// surface (an integer multiple below 1x does not exist).
fn scale_rect(mode: Scaling, (dw, dh): (u32, u32), (fw, fh): (u32, u32)) -> (u32, u32, u32, u32) {
    match mode {
        Scaling::Stretch => (0, 0, fw, fh),
        Scaling::Integer => {
            let k = ((fw / dw.max(1)).min(fh / dh.max(1))).max(1);
            let w = dw.saturating_mul(k);
            let h = dh.saturating_mul(k);
            if w > fw || h > fh {
                fit_rect((dw, dh), (fw, fh))
            } else {
                ((fw.saturating_sub(w)) / 2, (fh.saturating_sub(h)) / 2, w, h)
            }
        }
        Scaling::Fit => fit_rect((dw, dh), (fw, fh)),
    }
}

/// Fit the guest picture inside the surface, letterboxed.
fn fit_rect((dw, dh): (u32, u32), (fw, fh): (u32, u32)) -> (u32, u32, u32, u32) {
    let scale = ((fw as f64) / (dw.max(1) as f64)).min((fh as f64) / (dh.max(1) as f64));
    let w = ((dw as f64) * scale) as u32;
    let h = ((dh as f64) * scale) as u32;
    ((fw.saturating_sub(w)) / 2, (fh.saturating_sub(h)) / 2, w, h)
}

enum Acquire {
    Frame {
        texture: wgpu::SurfaceTexture,
        reconfigure_after_present: bool,
    },
    Skip,
    Fatal,
}

#[cfg(test)]
mod tests {
    use super::*;








    #[test]
    fn wgpu_build_tries_vulkan_alone_before_every_backend() {
        // An all-backends instance lets GLES connect the
        // window through EGL first, and the Vulkan surface
        // created next panics on the window being in use:
        // on Android the retry stands GL alone.
        let attempts = wgpu_backend_attempts();
        assert_eq!(attempts[0], wgpu::Backends::VULKAN);
        #[cfg(target_os = "android")]
        assert_eq!(attempts[1], wgpu::Backends::GL);
        #[cfg(not(target_os = "android"))]
        assert_eq!(attempts[1], wgpu::Backends::all());
    }



    #[test]
    fn gxm_scene_frame_renders_at_display_extent_including_completed_scenes() {
        // A completed-early scene carrying a red fullscreen quad: if
        // completed scenes were filtered out, the frame would stay
        // CLEAR and this test would fail.
        use vitars_core::capture::{
            BlendState, Draw, FragmentMaterial, RenderState, VertexAttribute,
        };
        let corners = [(-1.0f32, -1.0f32), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)];
        let vertices: Vec<u8> = corners
            .iter()
            .flat_map(|(x, y)| {
                let mut b: Vec<u8> = Vec::new();
                for f in [x, y, &0.0] {
                    b.extend_from_slice(&f.to_le_bytes());
                }
                b.extend_from_slice(&[255, 0, 0, 255]);
                b
            })
            .collect();
        let draw = Draw {
            primitive: 0,
            index_format: 0,
            index_count: 6,
            vertices: vertices.into(),
            vertex_stride: 16,
            attributes: vec![
                VertexAttribute { stream_index: 0, offset: 0, format: 9, component_count: 3, reg_index: 0,
                },
                VertexAttribute { stream_index: 0, offset: 12, format: 4, component_count: 4, reg_index: 1,
                },
            ]
            .into(),
            indices: [0u16, 1, 2, 0, 2, 3]
                .iter()
                .flat_map(|i| i.to_le_bytes())
                .collect::<Vec<u8>>()
                .into(),
            uniforms: vec![],
            textures: vec![].into(),
            vertex_textures: vec![].into(),
            render_state: std::sync::Arc::new(RenderState::default()),
            blend: BlendState::default(),
            fragment_program_header: 0,
            exposure: 1.0,
            material: FragmentMaterial::default(),
            world: [
                1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
            ],
            vprog: vitars_core::capture::no_program(),
            fprog: vitars_core::capture::no_program(),
            fprog_patched_vprog: vitars_core::capture::no_program(),
            vert_sa: vec![].into(),
            frag_sa: vec![].into(),
            frag_sa_addr: 0,
            mem_windows: vec![],
            frag_mem_windows: vec![],
            frag_store_windows: vec![],
            shader_expanded: false,
        };
        let mut completed = Scene::default();
        completed.completed_early = true;
        completed.draws = vec![draw];
        let frame = render_gxm_frame(&[completed], (4, 2));
        assert_eq!((frame.width, frame.height), (4, 2));
        assert_eq!(frame.rgba.len(), 4 * 2 * 4);
        assert!(
            frame
                .rgba
                .chunks_exact(4)
                .any(|px| px[0] > 200 && px[1] < 60),
            "completed-early scene painted red, not CLEAR: {:?}",
            &frame.rgba[..16]
        );
        assert_eq!(scene_frame_extent((0, 544)), (960, 544));
        assert_eq!(scene_frame_extent((100_000, 100_000)), (960, 544));
        assert_eq!(scene_frame_extent((640, 368)), (640, 368));
        assert_eq!(scene_frame_extent((100_000, 1)), (960, 544));
    }


    #[test]
    fn only_a_fresh_scene_frame_may_draw_on_vulkan() {
        let scene = Scene::default();
        let two = [Scene::default(), Scene::default()];
        // A CPU frame that arrived wins, whatever scenes ride along.
        assert_eq!(
            frame_path(std::slice::from_ref(&scene), true, true), FramePath::Cpu
        );
        assert_eq!(frame_path(&two, true, true), FramePath::Cpu);
        assert_eq!(frame_path(&[], false, true), FramePath::Cpu);
        // No new picture retains, even with scenes in the take.
        assert_eq!(
            frame_path(std::slice::from_ref(&scene), false, false),
            FramePath::Retained
        );
        assert_eq!(frame_path(&[], false, false), FramePath::Retained);
        // Fresh scenes may draw on Vulkan, a completed-early one and
        // a multi-scene chain included, as the software picture
        // includes them.
        assert_eq!(frame_path(&[scene], true, false), FramePath::EligibleScenes);
        let mut completed = Scene::default();
        completed.completed_early = true;
        assert_eq!(
            frame_path(&[completed], true, false),
            FramePath::EligibleScenes
        );
        assert_eq!(frame_path(&two, true, false), FramePath::EligibleScenes);
        // An empty fresh frame stays software whole.
        assert_eq!(frame_path(&[], true, false), FramePath::Software);
    }

    #[test]
    fn writeback_selection_takes_small_targets_only() {
        use vitars_core::capture::ColorSurface;
        let surface = |addr: u32, width: u32, height: u32| {
            let mut scene = Scene::default();
            scene.color = Some(ColorSurface {
                format: 0,
                surface_type: 0,
                width,
                height,
                stride_pixels: width,
                data_addr: addr,
                scale_mode: 0,
                gamma: 0,
            });
            scene
        };
        // A small probe target goes back whole; the display-size
        // target is over the cap with no painted region named, so it
        // stays on the GPU.
        let scenes = [surface(0x1000, 2, 1), surface(0x2000, 960, 544)];
        let targets = [
            GuestChainTarget {
                data_addr: 0x1000,
                width: 2,
                height: 1,
                stride_px: 0,
                format: 0,
                gamma: false,
                raw_msaa: false,
                rgba: vec![1, 2, 3, 4, 5, 6, 7, 8],
                depth_writeback: Vec::new(),
                final_image: None,
            },
            GuestChainTarget {
                data_addr: 0x2000,
                width: 960,
                height: 544,
                stride_px: 0,
                format: 0,
                gamma: false,
                raw_msaa: false,
                rgba: vec![0; 960 * 544 * 4],
                depth_writeback: Vec::new(),
                final_image: None,
            },
        ];
        assert_eq!(
            select_writebacks(&targets, &scenes),
            vec![(0x1000, 2, 1, vec![1, 2, 3, 4, 5, 6, 7, 8])]
        );
        // A target composed into twice writes back only its latest
        // image, never the intermediate pass's.
        let composed = [
            GuestChainTarget {
                data_addr: 0x1000,
                width: 2,
                height: 1,
                stride_px: 0,
                format: 0,
                gamma: false,
                raw_msaa: false,
                rgba: vec![9, 9, 9, 9, 9, 9, 9, 9],
                depth_writeback: Vec::new(),
                final_image: None,
            },
            targets[0].clone(),
        ];
        assert_eq!(
            select_writebacks(&composed, &scenes),
            vec![(0x1000, 2, 1, vec![1, 2, 3, 4, 5, 6, 7, 8])]
        );
        // A target the frame's surface does not name at that extent
        // is not written, whatever was drawn.
        let wrong = [GuestChainTarget {
            data_addr: 0x1000,
            width: 1,
            height: 1,
            stride_px: 0,
            format: 0,
            gamma: false,
            raw_msaa: false,
            rgba: vec![9, 9, 9, 9],
            depth_writeback: Vec::new(),
            final_image: None,
        }];
        assert!(select_writebacks(&wrong, &scenes).is_empty());
    }

    #[test]
    fn held_writebacks_match_the_synchronous_selection() {
        use vitars_core::capture::ColorSurface;
        let surface = |addr: u32, width: u32, height: u32| {
            let mut scene = Scene::default();
            scene.color = Some(ColorSurface {
                format: 0,
                surface_type: 0,
                width,
                height,
                stride_pixels: width,
                data_addr: addr,
                scale_mode: 0,
                gamma: 0,
            });
            scene
        };
        let target = |addr: u32, width: u32, height: u32, rgba: Vec<u8>| GuestChainTarget {
            data_addr: addr,
            width,
            height,
            stride_px: 0,
            format: 0,
            gamma: false,
            raw_msaa: false,
            rgba,
            depth_writeback: Vec::new(),
            final_image: None,
        };
        // A small probe beside a display-size target: the
        // plan made at submission harvests exactly what
        // the synchronous selection chooses at the finish.
        let scenes = [surface(0x1000, 2, 1), surface(0x2000, 960, 544)];
        let targets = [
            target(0x1000, 2, 1, vec![1, 2, 3, 4, 5, 6, 7, 8]),
            target(0x2000, 960, 544, vec![0; 960 * 544 * 4]),
        ];
        let held: Vec<(u32, u32, u32, Vec<u8>)> =
            held_writebacks(&targets, &HeldWritebacks::planned(plan_writebacks(&scenes, &mut |_, len| vec![0; len]), Vec::new())).0
                .into_iter()
                .map(|(addr, width, height, rgba, _, _)| (addr, width, height, rgba))
                .collect();
        assert_eq!(held, select_writebacks(&targets, &scenes));
        assert_eq!(held, vec![(0x1000, 2, 1, vec![1, 2, 3, 4, 5, 6, 7, 8])]);
        // A composed target harvests only its latest pass,
        // and a target at an extent the surface does not
        // name harvests nothing, held as synchronous.
        let composed = [
            target(0x1000, 2, 1, vec![9; 8]),
            targets[0].clone(),
        ];
        let held: Vec<(u32, u32, u32, Vec<u8>)> =
            held_writebacks(&composed, &HeldWritebacks::planned(plan_writebacks(&scenes, &mut |_, len| vec![0; len]), Vec::new())).0
                .into_iter()
                .map(|(addr, width, height, rgba, _, _)| (addr, width, height, rgba))
                .collect();
        assert_eq!(held, select_writebacks(&composed, &scenes));
        let wrong = [target(0x1000, 1, 1, vec![9; 4])];
        assert!(held_writebacks(&wrong, &HeldWritebacks::planned(plan_writebacks(&scenes, &mut |_, len| vec![0; len]), Vec::new())).0.is_empty());
        // The harvested surface is the one the apply
        // writes through: the region's own address and
        // extent at the parent surface's stride.
        let owed = held_writebacks(&targets, &HeldWritebacks::planned(plan_writebacks(&scenes, &mut |_, len| vec![0; len]), Vec::new())).0;
        assert_eq!(owed[0].4.data_addr, 0x1000);
        assert_eq!((owed[0].4.width, owed[0].4.height), (2, 1));
        assert_eq!(owed[0].4.stride_pixels, 2);
    }

    #[test]
    fn retained_skip_is_bounded_by_held_age_and_owed_writebacks() {
        use std::time::Duration;
        assert!(retained_skip_allowed(None, false));
        assert!(retained_skip_allowed(Some(Duration::from_millis(100)), false));
        assert!(!retained_skip_allowed(Some(Duration::from_millis(101)), false));
        assert!(!retained_skip_allowed(None, true));
    }

    #[test]
    fn a_held_writeback_drops_when_the_guest_wrote_meanwhile() {
        use vitars_core::capture::ColorSurface;
        // A 4x4 probe whose guest region starts zeroed; the
        // plan fingerprints it at hold time.
        let mut scene = Scene::default();
        scene.color = Some(ColorSurface {
            format: 0,
            surface_type: 0,
            width: 4,
            height: 4,
            stride_pixels: 4,
            data_addr: 0x1000,
            scale_mode: 0,
            gamma: 0,
        });
        let scenes = [scene];
        let target = GuestChainTarget {
            data_addr: 0x1000,
            width: 4,
            height: 4,
            stride_px: 0,
            format: 0,
            gamma: false,
            raw_msaa: false,
            rgba: vec![7; 64],
            depth_writeback: Vec::new(),
            final_image: None,
        };
        let guest = std::cell::RefCell::new(vec![0u8; 64]);
        let read = |guest: &std::cell::RefCell<Vec<u8>>| {
            let guest = guest.borrow().clone();
            move |addr: u32, len: usize| {
                let at = (addr - 0x1000) as usize;
                guest[at..(at + len).min(guest.len())].to_vec()
            }
        };
        let plans = HeldWritebacks::planned(plan_writebacks(&scenes, &mut read(&guest)), Vec::new());
        let owed = held_writebacks(std::slice::from_ref(&target), &plans).0;
        // The guest writes below the first row while held:
        // the stale pixels drop and its bytes survive.
        guest.borrow_mut()[3 * 16] = 9;
        let mut writes: Vec<(u32, Vec<u8>)> = Vec::new();
        land_owed_writebacks(
            owed,
            Vec::new(),
            &mut HeldWritebacks::default(),
            &mut read(&guest),
            &mut |addr, bytes| writes.push((addr, bytes.to_vec())),
        );
        assert!(writes.is_empty(), "held pixels overwrote a fresher guest write");
        // Unchanged since the hold, the same writeback lands.
        guest.borrow_mut()[3 * 16] = 0;
        let plans = HeldWritebacks::planned(plan_writebacks(&scenes, &mut read(&guest)), Vec::new());
        let owed = held_writebacks(&[target], &plans).0;
        land_owed_writebacks(
            owed,
            Vec::new(),
            &mut HeldWritebacks::default(),
            &mut read(&guest),
            &mut |addr, bytes| writes.push((addr, bytes.to_vec())),
        );
        assert_eq!(writes.len(), 4, "one write a row");
        assert!(writes.iter().all(|(_, bytes)| bytes == &vec![7; 16]));
    }

#[test]
    fn a_same_address_probe_lands_every_frame_through_the_refresh() {
        use vitars_core::capture::ColorSurface;
        // The pipelined cadence in miniature, through the real
        // plan, stash, land and refresh: each head lands the
        // owed writeback from two submissions ago, plans this
        // frame, and each job finishes the held chain at its
        // start and stashes it owed. The probe is the same
        // 2x2 address every frame, so the held plan's baseline
        // predates the owed landing under it.
        fn run(addr: u32, refresh: bool) -> (Vec<Vec<u32>>, Vec<u8>) {
            let mut scene = Scene::default();
            scene.color = Some(ColorSurface {
                format: 0,
                surface_type: 0,
                width: 2,
                height: 2,
                stride_pixels: 2,
                data_addr: addr,
                scale_mode: 0,
                gamma: 0,
            });
            let scenes = [scene];
            let guest = std::rc::Rc::new(std::cell::RefCell::new(vec![0u8; 0x40000]));
            let mut read = {
                let guest = guest.clone();
                move |at: u32, len: usize| {
                    let guest = guest.borrow();
                    let at = at as usize;
                    guest[at..(at + len).min(guest.len())].to_vec()
                }
            };
            let mut write = {
                let guest = guest.clone();
                move |at: u32, bytes: &[u8]| {
                    guest.borrow_mut()[at as usize..at as usize + bytes.len()]
                        .copy_from_slice(bytes);
                }
            };
            let target = |value: u8| GuestChainTarget {
                data_addr: addr,
                width: 2,
                height: 2,
                stride_px: 0,
                format: 0,
                gamma: false,
                raw_msaa: false,
                rgba: vec![value; 16],
                depth_writeback: Vec::new(),
                final_image: None,
            };
            let mut owed: Vec<OwedWriteback> = Vec::new();
            let mut owed_depth: Vec<OwedDepthWriteback> = Vec::new();
            let mut pending: Option<(HeldWritebacks, u8)> = None;
            let mut landings = Vec::new();
            for value in [7u8, 11, 13, 17, 19] {
                // Head: land owed, refreshing the held plan
                // where the landing covers it, then plan. The
                // fail-before arm lands with no held plan to
                // refresh, as the head once did.
                let owed_now = std::mem::take(&mut owed);
                let owed_depth_now = std::mem::take(&mut owed_depth);
                let landed = match (refresh, pending.as_mut()) {
                    (true, Some((plans, _))) => land_owed_writebacks(
                        owed_now,
                        owed_depth_now,
                        plans,
                        &mut read,
                        &mut write,
                    ),
                    _ => land_owed_writebacks(
                        owed_now,
                        owed_depth_now,
                        &mut HeldWritebacks::default(),
                        &mut read,
                        &mut write,
                    ),
                };
                landings.push(landed.iter().map(|landed| landed.addr).collect());
                let plans = HeldWritebacks {
                    colour: plan_writebacks(&scenes, &mut read),
                    depth: Vec::new(),
                };
                // Job start: finish the held chain, stash owed,
                // then hold this frame's chain with its plans.
                if let Some((held_plans, held_value)) = pending.take() {
                    stash_owed_writebacks(
                        &[target(held_value)],
                        &held_plans,
                        &mut owed,
                        &mut owed_depth,
                    );
                }
                pending = Some((plans, value));
            }
            let at = addr as usize;
            (landings, guest.borrow()[at..at + 16].to_vec())
        }
        // With the refresh the probe lands at every head from
        // the third on, each time the frame from two
        // submissions ago, and guest memory ends holding it.
        let (landings, guest) = run(0x31000, true);
        assert_eq!(
            landings,
            vec![
                vec![],
                vec![],
                vec![0x31000],
                vec![0x31000],
                vec![0x31000]
            ]
        );
        assert_eq!(guest, vec![13; 16]);
        // Without it - the fail-before arm - the probe lands
        // only every other frame: a held baseline taken before
        // our own landing reads that landing as a guest write
        // and drops, and the next plan, taken after it, lands
        // again over the stale bytes.
        let (landings, guest) = run(0x31100, false);
        assert_eq!(
            landings,
            vec![
                vec![],
                vec![],
                vec![0x31100],
                vec![],
                vec![0x31100]
            ]
        );
        assert_eq!(guest, vec![13; 16]);
    }

    #[test]
    fn a_dropped_owed_writeback_refreshes_no_baseline() {
        use vitars_core::capture::ColorSurface;
        // The guest writes into the probe while the owed
        // writeback waits: it drops, reports no landing, and
        // the held plan's baseline stays exactly as planned -
        // refreshing it would absorb the guest's write and let
        // the held pixels overwrite it at the next head.
        let addr = 0x31200;
        let mut scene = Scene::default();
        scene.color = Some(ColorSurface {
            format: 0,
            surface_type: 0,
            width: 2,
            height: 2,
            stride_pixels: 2,
            data_addr: addr,
            scale_mode: 0,
            gamma: 0,
        });
        let scenes = [scene];
        let guest = std::rc::Rc::new(std::cell::RefCell::new(vec![0u8; 0x40000]));
        let mut read = {
            let guest = guest.clone();
            move |at: u32, len: usize| {
                let guest = guest.borrow();
                let at = at as usize;
                guest[at..(at + len).min(guest.len())].to_vec()
            }
        };
        let mut write = {
            let guest = guest.clone();
            move |at: u32, bytes: &[u8]| {
                guest.borrow_mut()[at as usize..at as usize + bytes.len()]
                    .copy_from_slice(bytes);
            }
        };
        let target = |value: u8| GuestChainTarget {
            data_addr: addr,
            width: 2,
            height: 2,
            stride_px: 0,
            format: 0,
            gamma: false,
            raw_msaa: false,
            rgba: vec![value; 16],
            depth_writeback: Vec::new(),
            final_image: None,
        };
        // Head one plans the first chain; head two plans the
        // held chain before the first chain's pixels land.
        let first = HeldWritebacks {
            colour: plan_writebacks(&scenes, &mut read),
            depth: Vec::new(),
        };
        let mut held = HeldWritebacks {
            colour: plan_writebacks(&scenes, &mut read),
            depth: Vec::new(),
        };
        let planned_baseline = held.colour[0].baseline;
        assert!(planned_baseline.is_some());
        // The job stashes the first chain owed; the guest
        // writes into the region before the next head.
        let (mut owed, mut owed_depth) = (Vec::new(), Vec::new());
        stash_owed_writebacks(&[target(7)], &first, &mut owed, &mut owed_depth);
        guest.borrow_mut()[addr as usize + 5] = 9;
        let landed = land_owed_writebacks(owed, owed_depth, &mut held, &mut read, &mut write);
        assert!(landed.is_empty(), "the guest's write dropped the owed pixels");
        assert_eq!(held.colour[0].baseline, planned_baseline);
        // And the held chain's own writeback drops at the head
        // after, leaving the guest's byte standing.
        let (mut owed, mut owed_depth) = (Vec::new(), Vec::new());
        stash_owed_writebacks(&[target(11)], &held, &mut owed, &mut owed_depth);
        let landed = land_owed_writebacks(
            owed,
            owed_depth,
            &mut HeldWritebacks::default(),
            &mut read,
            &mut write,
        );
        assert!(landed.is_empty());
        assert_eq!(guest.borrow()[addr as usize + 5], 9);
    }

    #[test]
    fn the_refresh_leaves_a_different_address_untouched() {
        use vitars_core::capture::ColorSurface;
        // Two probes planned together; only the landed one's
        // baseline moves. The other region changed after its
        // plan with no guard proving the guest left it alone,
        // so its baseline must keep judging that change.
        let scene_at = |addr: u32| {
            let mut scene = Scene::default();
            scene.color = Some(ColorSurface {
                format: 0,
                surface_type: 0,
                width: 2,
                height: 2,
                stride_pixels: 2,
                data_addr: addr,
                scale_mode: 0,
                gamma: 0,
            });
            scene
        };
        let scenes = [scene_at(0x31300), scene_at(0x31400)];
        let guest = std::rc::Rc::new(std::cell::RefCell::new(vec![0u8; 0x40000]));
        let mut read = {
            let guest = guest.clone();
            move |at: u32, len: usize| {
                let guest = guest.borrow();
                let at = at as usize;
                guest[at..(at + len).min(guest.len())].to_vec()
            }
        };
        let mut plans = plan_writebacks(&scenes, &mut read);
        assert_eq!(plans.len(), 2);
        let untouched_baseline = plans[1].baseline;
        // Our owed landing wrote the first probe; the second
        // region's bytes moved for a reason no guard saw.
        guest.borrow_mut()[0x31300..0x31310].fill(7);
        guest.borrow_mut()[0x31400] = 9;
        refresh_pending_baselines(
            &mut plans,
            &LandedWriteback {
                addr: 0x31300,
                width: 2,
                height: 2,
                stride_pixels: 2,
                format: 0,
            },
            &mut read,
        );
        assert_eq!(
            plans[0].baseline,
            vitars_core::rtt_writeback::region_fingerprint(
                0x31300,
                &plans[0].surface,
                &mut read
            )
        );
        assert_eq!(plans[1].baseline, untouched_baseline);
    }

    #[test]
    fn a_non_deferrable_chain_behind_a_held_one_lands_both() {
        use vitars_core::capture::ColorSurface;
        // A deferrable frame holds its chain; the next frame
        // is non-deferrable. Its head plans the same probe
        // before the held pixels land, so both baselines
        // fingerprint the zeroed region, and its job stashes
        // the held writeback owed, then its own behind it.
        // The next head must land both in order, refreshing
        // the second baseline after the first landing -
        // batch-landing them dropped the second as if the
        // guest had written under it.
        let addr = 0x31500;
        let mut scene = Scene::default();
        scene.color = Some(ColorSurface {
            format: 0,
            surface_type: 0,
            width: 2,
            height: 2,
            stride_pixels: 2,
            data_addr: addr,
            scale_mode: 0,
            gamma: 0,
        });
        let scenes = [scene];
        let guest = std::rc::Rc::new(std::cell::RefCell::new(vec![0u8; 0x40000]));
        let mut read = {
            let guest = guest.clone();
            move |at: u32, len: usize| {
                let guest = guest.borrow();
                let at = at as usize;
                guest[at..(at + len).min(guest.len())].to_vec()
            }
        };
        let mut write = {
            let guest = guest.clone();
            move |at: u32, bytes: &[u8]| {
                guest.borrow_mut()[at as usize..at as usize + bytes.len()]
                    .copy_from_slice(bytes);
            }
        };
        let target = |value: u8| GuestChainTarget {
            data_addr: addr,
            width: 2,
            height: 2,
            stride_px: 0,
            format: 0,
            gamma: false,
            raw_msaa: false,
            rgba: vec![value; 16],
            depth_writeback: Vec::new(),
            final_image: None,
        };
        let held = HeldWritebacks {
            colour: plan_writebacks(&scenes, &mut read),
            depth: Vec::new(),
        };
        let current = HeldWritebacks {
            colour: plan_writebacks(&scenes, &mut read),
            depth: Vec::new(),
        };
        let (mut owed, mut owed_depth) = (Vec::new(), Vec::new());
        stash_owed_writebacks(&[target(7)], &held, &mut owed, &mut owed_depth);
        stash_owed_writebacks(&[target(11)], &current, &mut owed, &mut owed_depth);
        assert_eq!(owed.len(), 2, "held then non-deferrable, owed together");
        let landed = land_owed_writebacks(
            owed,
            owed_depth,
            &mut HeldWritebacks::default(),
            &mut read,
            &mut write,
        );
        assert_eq!(
            landed.iter().map(|landed| landed.addr).collect::<Vec<_>>(),
            vec![addr, addr],
            "both generations land at the one head"
        );
        assert_eq!(
            guest.borrow()[addr as usize..addr as usize + 16].to_vec(),
            vec![11; 16],
            "guest memory ends holding the newer frame"
        );
    }

    #[test]
    fn a_synchronous_drain_lands_owed_then_held() {
        use vitars_core::capture::ColorSurface;
        // The drain path: owed writebacks land while a chain
        // is still held, then the held chain finishes and
        // lands in the same call. The held baseline predates
        // the owed landing, so the drain must refresh it
        // before harvesting - landing owed first and held
        // under its pre-landing baseline dropped the held
        // pixels as a guest write.
        let addr = 0x31600;
        let mut scene = Scene::default();
        scene.color = Some(ColorSurface {
            format: 0,
            surface_type: 0,
            width: 2,
            height: 2,
            stride_pixels: 2,
            data_addr: addr,
            scale_mode: 0,
            gamma: 0,
        });
        let scenes = [scene];
        let guest = std::rc::Rc::new(std::cell::RefCell::new(vec![0u8; 0x40000]));
        let mut read = {
            let guest = guest.clone();
            move |at: u32, len: usize| {
                let guest = guest.borrow();
                let at = at as usize;
                guest[at..(at + len).min(guest.len())].to_vec()
            }
        };
        let mut write = {
            let guest = guest.clone();
            move |at: u32, bytes: &[u8]| {
                guest.borrow_mut()[at as usize..at as usize + bytes.len()]
                    .copy_from_slice(bytes);
            }
        };
        let target = |value: u8| GuestChainTarget {
            data_addr: addr,
            width: 2,
            height: 2,
            stride_px: 0,
            format: 0,
            gamma: false,
            raw_msaa: false,
            rgba: vec![value; 16],
            depth_writeback: Vec::new(),
            final_image: None,
        };
        let first = HeldWritebacks {
            colour: plan_writebacks(&scenes, &mut read),
            depth: Vec::new(),
        };
        let mut held = HeldWritebacks {
            colour: plan_writebacks(&scenes, &mut read),
            depth: Vec::new(),
        };
        let (mut owed, mut owed_depth) = (Vec::new(), Vec::new());
        stash_owed_writebacks(&[target(7)], &first, &mut owed, &mut owed_depth);
        let finished_guest = guest.clone();
        land_owed_writebacks(owed, owed_depth, &mut held, &mut read, &mut write);
        assert_eq!(
            finished_guest.borrow()[addr as usize..addr as usize + 16].to_vec(),
            vec![7; 16],
            "the owed pixels land before the held chain finishes"
        );
        let (mut owed, mut owed_depth) = (Vec::new(), Vec::new());
        stash_owed_writebacks(&[target(11)], &held, &mut owed, &mut owed_depth);
        land_owed_writebacks(
            owed,
            owed_depth,
            &mut HeldWritebacks::default(),
            &mut read,
            &mut write,
        );
        assert_eq!(
            guest.borrow()[addr as usize..addr as usize + 16].to_vec(),
            vec![11; 16],
            "the held pixels land over the owed ones"
        );
    }

    #[test]
    fn a_partial_overlap_refreshes_no_baseline() {
        use vitars_core::capture::ColorSurface;
        // Geometry is `(addr, width, height, stride)`. The
        // owed writeback lands first, the held plan was
        // fingerprinted before it, and the held writeback
        // then tries to land: it may only do so where the
        // landed rows covered every fingerprinted row.
        // Anything partial keeps its baseline whole and
        // drops, rather than absorb bytes no guard checked.
        fn run(
            owed_geom: (u32, u32, u32, u32),
            held_geom: (u32, u32, u32, u32),
        ) -> (bool, bool, Vec<u8>) {
            let scene = |(addr, width, height, stride_pixels)| {
                let mut scene = Scene::default();
                scene.color = Some(ColorSurface {
                    format: 0,
                    surface_type: 0,
                    width,
                    height,
                    stride_pixels,
                    data_addr: addr,
                    scale_mode: 0,
                    gamma: 0,
                });
                scene
            };
            let target = |(addr, width, height, _stride), value: u8| GuestChainTarget {
                data_addr: addr,
                width,
                height,
                stride_px: 0,
                format: 0,
                gamma: false,
                raw_msaa: false,
                rgba: vec![value; (width * height * 4) as usize],
                depth_writeback: Vec::new(),
                final_image: None,
            };
            let guest = std::rc::Rc::new(std::cell::RefCell::new(vec![0u8; 0x40000]));
            let mut read = {
                let guest = guest.clone();
                move |at: u32, len: usize| {
                    let guest = guest.borrow();
                    let at = at as usize;
                    guest[at..(at + len).min(guest.len())].to_vec()
                }
            };
            let mut write = {
                let guest = guest.clone();
                move |at: u32, bytes: &[u8]| {
                    guest.borrow_mut()[at as usize..at as usize + bytes.len()]
                        .copy_from_slice(bytes);
                }
            };
            let owed_plans = HeldWritebacks {
                colour: plan_writebacks(&[scene(owed_geom)], &mut read),
                depth: Vec::new(),
            };
            let mut held = HeldWritebacks {
                colour: plan_writebacks(&[scene(held_geom)], &mut read),
                depth: Vec::new(),
            };
            let planned_baseline = held.colour[0].baseline;
            assert!(planned_baseline.is_some());
            let (mut owed, mut owed_depth) = (Vec::new(), Vec::new());
            stash_owed_writebacks(&[target(owed_geom, 7)], &owed_plans, &mut owed, &mut owed_depth);
            let landed = land_owed_writebacks(owed, owed_depth, &mut held, &mut read, &mut write);
            assert_eq!(landed.len(), 1, "the owed writeback itself lands");
            let baseline_moved = held.colour[0].baseline != planned_baseline;
            let (mut owed, mut owed_depth) = (Vec::new(), Vec::new());
            stash_owed_writebacks(&[target(held_geom, 11)], &held, &mut owed, &mut owed_depth);
            let landed = land_owed_writebacks(
                owed,
                owed_depth,
                &mut HeldWritebacks::default(),
                &mut read,
                &mut write,
            );
            let at = held_geom.0 as usize;
            (
                baseline_moved,
                !landed.is_empty(),
                guest.borrow()[at..at + 128].to_vec(),
            )
        }
        // A smaller extent at the same address covers only
        // the first rows of the held region.
        let (moved, landed, guest) = run((0x31700, 2, 2, 2), (0x31700, 4, 4, 4));
        assert!(!moved && !landed, "smaller extent absorbs nothing");
        assert_eq!(guest[..16], [7; 16]);
        assert!(guest[16..].iter().all(|byte| *byte == 0));
        // The same extent at a wider stride writes different
        // rows: the held rows between them are uncovered.
        let (moved, landed, guest) = run((0x31800, 4, 4, 8), (0x31800, 4, 4, 4));
        assert!(!moved && !landed, "a stride change absorbs nothing");
        assert_eq!(guest[..16], [7; 16]);
        assert!(guest[16..32].iter().all(|byte| *byte == 0));
        assert_eq!(guest[32..48], [7; 16]);
        // An offset overlap covers the held rows below the
        // first and leaves the first uncovered.
        let (moved, landed, guest) = run((0x31910, 4, 4, 4), (0x31900, 4, 4, 4));
        assert!(!moved && !landed, "an offset overlap absorbs nothing");
        assert!(guest[..16].iter().all(|byte| *byte == 0));
        assert!(guest[16..80].iter().all(|byte| *byte == 7));
        // The covering control: a taller extent at the held
        // width and stride covers every fingerprinted row,
        // refreshes, and the held writeback lands.
        let (moved, landed, guest) = run((0x31a00, 4, 4, 4), (0x31a00, 4, 2, 4));
        assert!(moved && landed, "full row coverage refreshes");
        assert_eq!(guest[..32], [11; 32]);
        assert_eq!(guest[32..64], [7; 32]);
        // Format must match too, even where the rows would
        // cover: the landed bytes are not the held surface's
        // pixels, and nothing proved its region untouched
        // in its own layout.
        let landed = LandedWriteback {
            addr: 0x31b00,
            width: 4,
            height: 4,
            stride_pixels: 4,
            format: 0,
        };
        let mut surface = ColorSurface {
            format: 0x6080_0000,
            surface_type: 0,
            width: 4,
            height: 4,
            stride_pixels: 4,
            data_addr: 0x31b00,
            scale_mode: 0,
            gamma: 0,
        };
        assert!(!landed.covers(0x31b00, &surface));
        surface.format = 0;
        assert!(landed.covers(0x31b00, &surface));
    }

    #[test]
    fn pipelined_stash_guards_depth_like_colour() {
        use vitars_core::capture::{ColorSurface, DepthSurface};
        use vitars_gpu::renderer::guest::GuestDepthWriteback;
        // One head, one job, one landing through the real stash
        // and land functions: the head plans and fingerprints
        // colour and depth with the guest stopped, `mutate` is
        // what the guest does while the job runs, and the next
        // head lands what still matches its baseline. Each case
        // takes a fresh colour address: the shared apply's
        // ownership latch is process-global per address.
        fn run_case(
            colour_addr: u32,
            mutate: fn(&mut [u8]),
            depth_addr: u32,
        ) -> (usize, Vec<(u32, Vec<u8>)>) {
            let mut scene = Scene::default();
            scene.color = Some(ColorSurface {
                format: 0,
                surface_type: 0,
                width: 2,
                height: 2,
                stride_pixels: 2,
                data_addr: colour_addr,
                scale_mode: 0,
                gamma: 0,
            });
            // DF32_S8, FORCE_STORE, stride 32 samples.
            scene.depth = Some(DepthSurface {
                zls_control: 0x0006_6004,
                depth_addr: 0x24000,
                stencil_addr: 0x25000,
                ..DepthSurface::default()
            });
            let scenes = [scene];
            let guest = std::rc::Rc::new(std::cell::RefCell::new(vec![0u8; 0x26000]));
            let mut read = {
                let guest = guest.clone();
                move |addr: u32, len: usize| {
                    let guest = guest.borrow();
                    let at = addr as usize;
                    guest[at..(at + len).min(guest.len())].to_vec()
                }
            };
            let plans = HeldWritebacks {
                colour: plan_writebacks(&scenes, &mut read),
                depth: plan_depth_writebacks(&scenes, &mut read),
            };
            assert_eq!(plans.depth.len(), 1, "head planned the depth planes");
            mutate(&mut guest.borrow_mut());
            let targets = [GuestChainTarget {
                data_addr: colour_addr,
                width: 2,
                height: 2,
                stride_px: 0,
                format: 0,
                gamma: false,
                raw_msaa: false,
                rgba: vec![7; 16],
                depth_writeback: vec![GuestDepthWriteback {
                    depth_addr,
                    stencil_addr: 0x25000,
                    width: 2,
                    height: 2,
                    stride_samples: 32,
                    depth_sample_bytes: 4,
                    depth: (0..16).collect(),
                    stencil: vec![9, 8, 7, 6],
                }],
                final_image: None,
            }];
            let (mut owed, mut owed_depth) = (Vec::new(), Vec::new());
            let stashed = stash_owed_writebacks(&targets, &plans, &mut owed, &mut owed_depth);
            let mut writes: Vec<(u32, Vec<u8>)> = Vec::new();
            land_owed_writebacks(
                owed,
                owed_depth,
                &mut HeldWritebacks::default(),
                &mut read,
                &mut |addr, bytes| writes.push((addr, bytes.to_vec())),
            );
            (stashed, writes)
        }
        let colour = |addr: u32| vec![(addr, vec![7; 8]), (addr + 8, vec![7; 8])];
        let depth = vec![
            (0x24000, (0..8).collect::<Vec<u8>>()),
            (0x24080, (8..16).collect::<Vec<u8>>()),
            (0x25000, vec![9, 8]),
            (0x25020, vec![7, 6]),
        ];
        // Untouched while the job ran: both land exact.
        let (stashed, writes) = run_case(0x21000, |_| {}, 0x24000);
        assert_eq!(stashed, 2);
        assert_eq!(writes, [colour(0x21000), depth.clone()].concat());
        // A guest write into the depth plane's second row drops
        // the whole depth writeback, stencil included; colour
        // still lands.
        let (_, writes) = run_case(0x21100, |guest| guest[0x24080] = 9, 0x24000);
        assert_eq!(writes, colour(0x21100));
        // A guest write into the stencil plane alone drops it too:
        // half a surface never lands fresh beside a stale half.
        let (_, writes) = run_case(0x21200, |guest| guest[0x25020] = 9, 0x24000);
        assert_eq!(writes, colour(0x21200));
        // A guest write into the colour region drops colour and
        // leaves depth to land.
        let (_, writes) = run_case(0x21300, |guest| guest[0x21300] = 9, 0x24000);
        assert_eq!(writes, depth);
        // Stride padding is not the plane's bytes: writing there
        // does not drop the writeback.
        let (_, writes) = run_case(0x21400, |guest| guest[0x24010] = 9, 0x24000);
        assert_eq!(writes, [colour(0x21400), depth].concat());
        // A depth writeback no head plan names never stashes:
        // there is no baseline to land it under.
        let (stashed, writes) = run_case(0x21500, |_| {}, 0x24400);
        assert_eq!(stashed, 1, "only the colour writeback stashed");
        assert_eq!(writes, colour(0x21500));
    }

    #[test]
    fn msaa_depth_writeback_pairs_at_the_stored_grid() {
        use vitars_core::capture::{ColorSurface, DepthSurface};
        use vitars_gpu::renderer::guest::GuestDepthWriteback;
        // A 4x scene plans the raster extent and the 2x2
        // stored grid; the grid writeback the renderer
        // harvests pairs with the grid baseline and lands
        // whole, and a guest write into a stored-only row
        // drops it.
        let run_case = |mutate: fn(&mut [u8])| {
            let mut scene = Scene::default();
            scene.color = Some(ColorSurface {
                format: 0,
                surface_type: 0,
                width: 2,
                height: 2,
                stride_pixels: 2,
                data_addr: 0x21000,
                scale_mode: 1,
                gamma: 0,
            });
            scene.multisample = 2;
            scene.depth = Some(DepthSurface {
                zls_control: 0x0006_6004,
                depth_addr: 0x24000,
                stencil_addr: 0x25000,
                ..DepthSurface::default()
            });
            let scenes = [scene];
            let guest = std::rc::Rc::new(std::cell::RefCell::new(vec![0u8; 0x26000]));
            let mut read = {
                let guest = guest.clone();
                move |addr: u32, len: usize| {
                    let guest = guest.borrow();
                    let at = addr as usize;
                    guest[at..(at + len).min(guest.len())].to_vec()
                }
            };
            let plans = plan_depth_writebacks(&scenes, &mut read);
            assert_eq!(
                plans
                    .iter()
                    .map(|plan| (plan.width, plan.height))
                    .collect::<Vec<_>>(),
                vec![(2, 2), (4, 4)],
                "raster and stored extents planned"
            );
            mutate(&mut guest.borrow_mut());
            let targets = [GuestChainTarget {
                data_addr: 0x21000,
                width: 2,
                height: 2,
                stride_px: 0,
                format: 0,
                gamma: false,
                raw_msaa: false,
                rgba: Vec::new(),
                depth_writeback: vec![GuestDepthWriteback {
                    depth_addr: 0x24000,
                    stencil_addr: 0x25000,
                    width: 4,
                    height: 4,
                    stride_samples: 32,
                    depth_sample_bytes: 4,
                    depth: (0..64).collect(),
                    stencil: (0..16).collect(),
                }],
                final_image: None,
            }];
            let owed = held_depth_writebacks(
                targets.iter().flat_map(|t| t.depth_writeback.iter()),
                &plans,
            );
            assert_eq!(owed.len(), 1, "grid writeback paired");
            let mut writes: Vec<(u32, Vec<u8>)> = Vec::new();
            land_owed_writebacks(
                Vec::new(),
                owed,
                &mut HeldWritebacks::default(),
                &mut read,
                &mut |addr, bytes| writes.push((addr, bytes.to_vec())),
            );
            writes
        };
        let writes = run_case(|_| {});
        assert_eq!(writes.len(), 8, "four depth rows, four stencil rows");
        assert_eq!(writes[0], (0x24000, (0..16).collect::<Vec<u8>>()));
        assert_eq!(writes[3], (0x24180, (48..64).collect::<Vec<u8>>()));
        assert_eq!(writes[7], (0x25060, (12..16).collect::<Vec<u8>>()));
        // The fourth stored row exists only at the grid
        // extent: a guest write there breaks the grid
        // baseline and the whole writeback drops.
        let writes = run_case(|guest| guest[0x24180] = 9);
        assert!(writes.is_empty(), "guest grid write dropped the writeback");
        // A depth-only scene plans from its render target
        // extent alone; the renderer's harvest for it
        // rides the presented target entry and pairs here.
        let mut scene = Scene::default();
        scene.target_extent = Some((2, 2));
        scene.multisample = 1;
        scene.depth = Some(DepthSurface {
            zls_control: 0x0006_6004,
            depth_addr: 0x24000,
            stencil_addr: 0x25000,
            ..DepthSurface::default()
        });
        let plans = plan_depth_writebacks(&[scene], &mut |_, len| vec![0; len]);
        assert_eq!(
            plans
                .iter()
                .map(|plan| (plan.width, plan.height))
                .collect::<Vec<_>>(),
            vec![(2, 2), (4, 2)],
            "depth-only 2x extents planned, superset-only"
        );
    }

    #[test]
    fn refounded_depth_harvest_lands_under_its_plan() {
        use vitars_core::capture::{ColorSurface, DepthSurface};
        use vitars_gpu::renderer::guest::{GuestChainTarget, GuestDepthWriteback};
        // The refounded held chain plans its depth planes
        // at the head and harvests them at the finish:
        // the harvest pairs with the fingerprinted plan
        // and lands whole where the guest left the plane
        // alone, and drops whole where it wrote there
        // across the held frame.
        let run_case = |mutate: fn(&mut [u8])| {
            let mut scene = Scene::default();
            scene.color = Some(ColorSurface {
                format: 0,
                surface_type: 0,
                width: 2,
                height: 2,
                stride_pixels: 2,
                data_addr: 0x21000,
                scale_mode: 1,
                gamma: 0,
            });
            scene.depth = Some(DepthSurface {
                zls_control: 0x0006_6004,
                depth_addr: 0x24000,
                stencil_addr: 0x25000,
                ..DepthSurface::default()
            });
            let scenes = [scene];
            let guest = std::rc::Rc::new(std::cell::RefCell::new(vec![0u8; 0x26000]));
            let mut read = {
                let guest = guest.clone();
                move |addr: u32, len: usize| {
                    let guest = guest.borrow();
                    let at = addr as usize;
                    guest[at..(at + len).min(guest.len())].to_vec()
                }
            };
            let plans = HeldWritebacks::planned(
                Vec::new(),
                plan_depth_writebacks(&scenes, &mut read),
            );
            mutate(&mut guest.borrow_mut());
            let targets = [GuestChainTarget {
                data_addr: 0x21000,
                width: 2,
                height: 2,
                stride_px: 2,
                format: 0,
                gamma: false,
                raw_msaa: false,
                rgba: Vec::new(),
                depth_writeback: vec![GuestDepthWriteback {
                    depth_addr: 0x24000,
                    stencil_addr: 0x25000,
                    width: 2,
                    height: 2,
                    stride_samples: 32,
                    depth_sample_bytes: 4,
                    depth: (0..16).collect(),
                    stencil: (0..4).collect(),
                }],
                final_image: None,
            }];
            let (colour, depth) = held_writebacks(&targets, &plans);
            assert!(colour.is_empty(), "no colour plan stood");
            assert_eq!(depth.len(), 1, "depth harvest paired");
            let mut writes: Vec<(u32, Vec<u8>)> = Vec::new();
            land_owed_writebacks(
                Vec::new(),
                depth,
                &mut HeldWritebacks::default(),
                &mut read,
                &mut |addr, bytes| writes.push((addr, bytes.to_vec())),
            );
            writes
        };
        let writes = run_case(|_| {});
        assert_eq!(
            writes,
            vec![
                (0x24000, (0..8).collect::<Vec<u8>>()),
                (0x24080, (8..16).collect::<Vec<u8>>()),
                (0x25000, vec![0, 1]),
                (0x25020, vec![2, 3]),
            ],
            "depth and stencil rows land at the guest stride"
        );
        let writes = run_case(|guest| guest[0x24000] = 9);
        assert!(writes.is_empty(), "guest plane write dropped the harvest");
    }

    #[test]
    fn depth_writeback_lands_at_guest_stride() {
        use vitars_gpu::renderer::guest::GuestDepthWriteback;
        let targets = [GuestChainTarget {
            data_addr: 0x1000,
            width: 2,
            height: 2,
            stride_px: 0,
            format: 0,
            gamma: false,
            raw_msaa: false,
            rgba: vec![0; 16],
            depth_writeback: vec![GuestDepthWriteback {
                depth_addr: 0x4000,
                stencil_addr: 0x5000,
                width: 2,
                height: 2,
                stride_samples: 32,
                depth_sample_bytes: 4,
                depth: (0..16).collect(),
                stencil: vec![9, 8, 7, 6],
            }],
            final_image: None,
        }];
        let mut writes: Vec<(u32, Vec<u8>)> = Vec::new();
        apply_depth_writebacks(&targets, &mut |addr, bytes| {
            writes.push((addr, bytes.to_vec()))
        });
        assert_eq!(
            writes,
            vec![
                (0x4000, (0..8).collect::<Vec<u8>>()),
                (0x4080, (8..16).collect::<Vec<u8>>()),
                (0x5000, vec![9, 8]),
                (0x5020, vec![7, 6]),
            ]
        );
    }


    #[test]
    fn drawn_picture_validates_the_target_extent_and_forces_opaque() {
        let frame = drawn_picture(Some((2, 1)), vec![10, 20, 30, 0, 40, 50, 60, 128])
            .expect("whole RGBA8 at the target extent");
        assert_eq!((frame.width, frame.height), (2, 1));
        assert_eq!(frame.rgba, vec![10, 20, 30, 255, 40, 50, 60, 255]);
        // Short, long, missing, degenerate and overflowing extents
        // are not pictures.
        assert!(drawn_picture(Some((2, 1)), vec![0; 7]).is_none());
        assert!(drawn_picture(Some((2, 1)), vec![0; 9]).is_none());
        assert!(drawn_picture(None, vec![0; 8]).is_none());
        assert!(drawn_picture(Some((0, 1)), Vec::new()).is_none());
        assert!(drawn_picture(Some((1, 0)), Vec::new()).is_none());
        assert!(drawn_picture(Some((u32::MAX, u32::MAX)), Vec::new()).is_none());
    }

    #[test]
    fn scale_rect_letterboxes_and_stretches() {
        assert_eq!(
            scale_rect(Scaling::Fit, (960, 544), (1920, 1088)), (0, 0, 1920, 1088)
        );
        assert_eq!(
            scale_rect(Scaling::Stretch, (960, 544), (1000, 1000)), (0, 0, 1000, 1000)
        );
        assert_eq!(
            scale_rect(Scaling::Integer, (960, 544), (1920, 1200)), (0, 56, 1920, 1088)
        );
    }
}
