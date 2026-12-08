//! Android wgpu surface: the `ANativeWindow` surface plus the shared GXM renderer.
//!
//! Mirrors the desktop window path: one surface, one device, the guest frame
//! rendered once into the scaler stage at the guest's display size, then
//! scaled onto the surface. The renderer itself lives in a shared slot so the
//! guest's `sceGxmEndScene` completion hook (installed at boot, before any
//! surface exists) can use it too.

use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex};

use pollster::block_on;
use vitaslop_native::{GeneralRenderer, apply_rtt_writebacks};
use vitaslop_gpu::{
    depth_format, device_limits, note_device_error, wanted_features,
};
use vitaslop_gpu::present_scale::Scaler;
use vitaslop_runtime::capture::Scene;

// Background clear, matching the desktop shell and the browser path.
pub const CLEAR: [u8; 4] = [16, 16, 24, 255];

/// Presents in a row that may fail before the run stops, mirroring the
/// desktop surface helper.
const ACQUIRE_FAILURE_LIMIT: u32 = 240;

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
    unsafe { ANativeWindow_fromSurface(env_raw, surface_raw) }
}

/// Release a reference taken by [`native_window_from_surface`].
pub(crate) fn release_window(window: *mut c_void) {
    if !window.is_null() {
        unsafe { ANativeWindow_release(window) };
    }
}

/// How the 960x544 panel is fitted to the screen. Mirrors the frontend
/// `Settings.scaling` value the app passes at boot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Scaling {
    /// Largest size that fits, smooth resample.
    #[default]
    Fit,
    /// Largest integer multiple that fits, nearest-neighbour.
    Integer,
    /// Fill the screen, ignoring the aspect ratio.
    Stretch,
}

/// GPU state bound to the Kotlin surface.
pub struct Gfx {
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
}

// SAFETY: the native window pointer is only touched through `&mut self`
// methods, and every `Gfx` lives behind the bridge lock, so the pointer is
// never used from two threads at once.
unsafe impl Send for Gfx {}

impl Gfx {
    /// Build device, surface and scaler for an already-acquired native window.
    /// Takes ownership of the window reference; releases it on failure.
    /// A new surface means a new device, so any renderer bound to the old
    /// device is dropped here; the next present builds a fresh one.
    pub fn from_window(
        window: *mut c_void,
        width: u32,
        height: u32,
        renderer: Arc<Mutex<Option<GeneralRenderer>>>,
    ) -> Result<Gfx, String> {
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

    fn build(
        window: *mut c_void,
        width: u32,
        height: u32,
        renderer: Arc<Mutex<Option<GeneralRenderer>>>,
    ) -> Result<Gfx, String> {
        let instance = wgpu::Instance::default();
        let window_handle =
            NonNull::new(window).ok_or_else(|| "native window pointer is null".to_string())?;
        let surface = unsafe {
            instance.create_surface_unsafe(wgpu::SurfaceTargetUnsafe::RawHandle {
                raw_display_handle: Some(raw_window_handle::RawDisplayHandle::Android(
                    raw_window_handle::AndroidDisplayHandle::new(),
                )),
                raw_window_handle: raw_window_handle::RawWindowHandle::AndroidNdk(
                    raw_window_handle::AndroidNdkWindowHandle::new(window_handle),
                ),
            })
        }
        .map_err(|e| format!("create_surface: {e}"))?;
        let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: Some(&surface),
            apply_limit_buckets: false,
        }))
        .map_err(|_| "no GPU adapter for the surface".to_string())?;
        let adapter_name = adapter.get_info().name;
        let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("vitaslop-android"),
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
            tracing::error!(target: "vitaslop::gxm", "wgpu uncaptured error: {msg}");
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
            // Attribute the error: a named pair is poisoned, the rest is device loss.
            let newly = note_device_error("wgpu", &msg);
            if let Some(key) = pair {
                if newly > 0 {
                    tracing::error!(
                        target: "vitaslop::fault",
                        "fault [graphics] gxp pair {key:016x}: the device refused this pipeline ({msg}); draws using it are dropped"
                    );
                }
            } else {
                tracing::error!(
                    target: "vitaslop::fault",
                    "fault [graphics] wgpu device: uncaptured device error ({msg})"
                );
                if let Ok(mut lost) = lost_hook.lock() {
                    *lost = Some(msg);
                }
            }
        }));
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
            present_mode: wgpu::PresentMode::Fifo,
            alpha_mode,
            view_formats,
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &config);
        let scaler = Scaler::new(&device, render_format);
        Ok(Gfx {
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

    /// Reconfigure for a new surface size.
    pub fn resize(&mut self, width: u32, height: u32) {
        let (width, height) = (width.max(1), height.max(1));
        if width == self.config.width && height == self.config.height {
            return;
        }
        self.config.width = width;
        self.config.height = height;
        if let Some(surface) = &self.surface {
            surface.configure(&self.device, &self.config);
        }
    }

    /// Drop the surface and release the native window reference.
    pub fn release(&mut self) {
        self.surface.take();
        release_window(std::mem::replace(&mut self.window, std::ptr::null_mut()));
    }

    /// Present one guest frame: encode `scenes` once into the stage at the
    /// guest's display size, scale it onto the surface, then write the small
    /// render targets back into guest memory. `fresh` is false when the guest
    /// produced no new scenes and the previous stage is re-scaled.
    /// Returns true when a frame reached the screen or was legitimately
    /// skipped; false only when the device is lost.
    pub fn present(
        &mut self,
        scenes: &[Scene],
        presents: &[u32],
        display: (u32, u32),
        fresh: bool,
        mut read_guest: impl FnMut(u32, usize) -> Vec<u8>,
        mut write_guest: impl FnMut(u32, &[u8]),
    ) -> bool {
        if let Some(why) = self.lost.lock().ok().and_then(|lost| lost.clone()) {
            tracing::error!(target: "vitaslop::gxm", "GPU device lost ({why})");
            self.file_error(format!("GPU device lost ({why})"));
            return false;
        }
        let Some(surface) = self.surface.as_ref() else {
            return false;
        };
        let Some(frame) = acquire(
            surface,
            &self.device,
            &self.config,
            &mut self.acquire_failures,
        ) else {
            if self.acquire_failures >= ACQUIRE_FAILURE_LIMIT {
                self.file_error(format!(
                    "surface produced no texture for {} presents in a row",
                    self.acquire_failures
                ));
            }
            // A persistent failure stops the run; a transient skip does not.
            return !self.error_reported;
        };
        let view = frame.texture.create_view(&wgpu::TextureViewDescriptor {
            format: Some(self.render_format),
            ..Default::default()
        });
        let (fw, fh) = (frame.texture.width(), frame.texture.height());
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        if fresh {
            let (dw, dh) = (display.0.max(1), display.1.max(1));
            self.scaler.stage(&self.device, self.render_format, dw, dh);
            if self.depth.as_ref().map(|d| d.0) != Some((dw, dh)) {
                self.depth = Some(((dw, dh), make_depth(&self.device, dw, dh)));
            }
            let mut encoded = false;
            if let (Some(stage), Some((_, depth))) =
                (self.scaler.current(), self.depth.as_ref())
            {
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
        true
    }
}

impl Drop for Gfx {
    fn drop(&mut self) {
        self.release();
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

/// Acquire the next surface texture, reconfiguring where that recovers it.
/// `None` is a frame legitimately skipped (occluded or timed out).
fn acquire(
    surface: &wgpu::Surface<'static>,
    device: &wgpu::Device,
    config: &wgpu::SurfaceConfiguration,
    failures: &mut u32,
) -> Option<wgpu::SurfaceTexture> {
    match surface.get_current_texture() {
        wgpu::CurrentSurfaceTexture::Success(t) => {
            *failures = 0;
            Some(t)
        }
        wgpu::CurrentSurfaceTexture::Suboptimal(t) => {
            *failures = 0;
            surface.configure(device, config);
            Some(t)
        }
        wgpu::CurrentSurfaceTexture::Occluded => None,
        wgpu::CurrentSurfaceTexture::Timeout => {
            *failures += 1;
            if *failures == ACQUIRE_FAILURE_LIMIT {
                tracing::error!(target: "vitaslop::gxm", "surface timed out {failures} presents in a row");
            }
            None
        }
        other @ (wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost) => {
            *failures += 1;
            if *failures == ACQUIRE_FAILURE_LIMIT {
                tracing::error!(target: "vitaslop::gxm", "surface {other:?} {failures} presents in a row");
            }
            surface.configure(device, config);
            None
        }
        wgpu::CurrentSurfaceTexture::Validation => {
            *failures += 1;
            if *failures == ACQUIRE_FAILURE_LIMIT {
                tracing::error!(target: "vitaslop::gxm", "surface refused a texture (validation) {failures} presents in a row");
            }
            None
        }
    }
}
