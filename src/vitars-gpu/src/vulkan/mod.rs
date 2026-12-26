//! Direct Vulkan backend, built beside the wgpu renderer.
//!
//! Stage 3 moves GXM rendering onto Vulkan directly, one proven slice at a
//! time, and removes wgpu only after the direct path carries the frame. This
//! module loads the system Vulkan loader, enumerates the physical devices,
//! picks the one the direct renderer will use and opens its logical device
//! with one graphics queue. It also creates the window surface
//! and its swapchain (see `swapchain`) for Android and for Win32, Xlib,
//! Xcb and Wayland desktop windows, which presents a cleared frame
//! or a textured GXM scene drawn into the acquired image against its
//! depth attachment, and `draw` carries that textured scene from a
//! vertex buffer.
//! The Android frame loop wires it in by default
//! (`VITARS_VULKAN_PRESENT=0` opts out):
//! the direct path takes the window over before any wgpu surface exists
//! and falls back to wgpu on the same window if it cannot open or a
//! present fails, so a host without Vulkan - and every run with the
//! setting off - renders exactly as before. A CPU frame and a fresh guest GXM
//! frame present as a textured quad. `gxm` draws eligible guest
//! scenes whole through recompiled-shader Vulkan pipelines into an
//! offscreen target, refused whole with a named reason otherwise;
//! the Android loop routes a fresh single-scene frame through it and
//! keeps every other frame on the whole-frame software picture.

use std::ffi::CStr;

use ash::vk;

mod draw;
mod gxm;
pub(crate) mod refusal;
pub(crate) mod translate;
#[cfg(test)]
pub(crate) mod oracle_fixtures;
mod swapchain;

pub use draw::SceneVertex;
pub use gxm::{
    ChainSubmission, GxmChainOutcome, GxmChainTarget, GxmDepthWriteback, GxmFinalImage, GxmSceneOutcome, GxmSceneRenderer, IneligibleReason, PendingChain,
};
pub use swapchain::{PresentOutcome, PresentTransform, Presentation, Swapchain};

/// Why the direct Vulkan path could not open a usable device.
#[derive(Debug)]
pub enum VulkanError {
    /// The system Vulkan loader is absent or unloadable on this host.
    LoaderUnavailable(String),
    /// A Vulkan call returned an error code.
    Vulkan(vk::Result),
    /// The loader answered, but no physical device has a graphics queue.
    NoGraphicsDevice,
    /// A required instance or device extension is not offered.
    MissingExtension(&'static str),
    /// No device can both draw and present to the surface from one queue.
    NoPresentDevice,
    /// The native window handed over for the surface was null.
    NullWindow,
    /// This window system has no direct Vulkan surface opener yet.
    UnsupportedWindow(&'static str),
    /// The surface reports a zero extent: not sized yet, retry later.
    SurfaceUnsized,
    /// The surface offers no geometric presentation transform to
    /// draw against, only the platform-determined inherit.
    UnsupportedTransform,
    /// A WGSL shader did not parse, validate or translate to SPIR-V.
    Shader(String),
    /// No memory type carries the properties a resource requires.
    NoMemoryType,
    /// A draw target extent was zero in some dimension.
    InvalidExtent,
    /// The draw's own inputs cannot form the draw asked for.
    InvalidDraw(&'static str),
}

impl std::fmt::Display for VulkanError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::LoaderUnavailable(why) => write!(f, "Vulkan loader unavailable: {why}"),
            Self::Vulkan(code) => write!(f, "Vulkan call failed: {code:?}"),
            Self::NoGraphicsDevice => write!(f, "no Vulkan device with a graphics queue"),
            Self::MissingExtension(name) => write!(f, "Vulkan extension {name} is not offered"),
            Self::NoPresentDevice => {
                write!(f, "no Vulkan device can draw and present from one queue")
            }
            Self::NullWindow => write!(f, "native window pointer is null"),
            Self::UnsupportedWindow(system) => {
                write!(f, "no direct Vulkan surface opener for {system} yet")
            }
            Self::SurfaceUnsized => write!(f, "Vulkan surface has no size yet"),
            Self::UnsupportedTransform => {
                write!(f, "Vulkan surface offers no geometric presentation transform")
            }
            Self::Shader(why) => write!(f, "shader translation failed: {why}"),
            Self::NoMemoryType => write!(f, "no Vulkan memory type fits the resource"),
            Self::InvalidExtent => write!(f, "draw target extent is zero"),
            Self::InvalidDraw(why) => write!(f, "invalid draw: {why}"),
        }
    }
}

impl std::error::Error for VulkanError {}

impl From<vk::Result> for VulkanError {
    fn from(code: vk::Result) -> Self {
        match code {
            // A loader with no usable driver behind it, at any step.
            vk::Result::ERROR_INCOMPATIBLE_DRIVER | vk::Result::ERROR_INITIALIZATION_FAILED => {
                Self::LoaderUnavailable(format!("{code:?}"))
            }
            other => Self::Vulkan(other),
        }
    }
}

/// One physical device as the selection rule sees it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceCandidate {
    pub name: String,
    pub kind: vk::PhysicalDeviceType,
    /// Highest Vulkan version the device itself reports, packed.
    pub api_version: u32,
    /// First queue family with graphics support, if any.
    pub graphics_family: Option<u32>,
}

/// The probe's verdict: which device the direct renderer would open.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProbeReport {
    /// Instance version the loader reports, packed.
    pub loader_version: u32,
    pub device: DeviceCandidate,
    pub device_count: usize,
}

fn kind_rank(kind: vk::PhysicalDeviceType) -> u32 {
    match kind {
        vk::PhysicalDeviceType::DISCRETE_GPU => 4,
        vk::PhysicalDeviceType::INTEGRATED_GPU => 3,
        vk::PhysicalDeviceType::VIRTUAL_GPU => 2,
        vk::PhysicalDeviceType::CPU => 1,
        _ => 0,
    }
}

/// Pick the device the direct renderer opens: a graphics queue is required,
/// then discrete beats integrated beats virtual beats CPU, and the higher
/// reported API version breaks a tie inside one kind. Enumeration order is
/// the last tiebreak, so the choice is stable on a given host.
pub fn choose_device(candidates: &[DeviceCandidate]) -> Option<usize> {
    choose_index(candidates.iter())
}

fn choose_index<'a>(candidates: impl Iterator<Item = &'a DeviceCandidate>) -> Option<usize> {
    candidates
        .enumerate()
        .filter(|(_, c)| c.graphics_family.is_some())
        .max_by_key(|(index, c)| (kind_rank(c.kind), c.api_version, std::cmp::Reverse(*index)))
        .map(|(index, _)| index)
}

/// The one selection both `probe` and `Device::open` make, so the report
/// can never name a different device than the one opened.
fn pick(candidates: &[Enumerated]) -> Option<usize> {
    choose_index(candidates.iter().map(|c| &c.candidate))
}

/// A loaded loader and the instance created from it. The entry must outlive
/// the instance: dropping it unloads the library the instance calls into.
struct Instance {
    // Held only so the loader stays loaded while the instance lives.
    _entry: ash::Entry,
    instance: ash::Instance,
    loader_version: u32,
}

impl Drop for Instance {
    fn drop(&mut self) {
        // SAFETY: every handle obtained from the instance is destroyed before
        // the owning Device drops this, and probe owns no handles at all.
        unsafe { self.instance.destroy_instance(None) };
    }
}

/// Whether `offered` (extension names as the loader reports them) contains
/// every extension in `wanted`, naming the first one missing.
fn require_extensions<'a>(
    offered: impl Iterator<Item = &'a CStr>,
    wanted: &[&'static CStr],
) -> Result<(), VulkanError> {
    let offered: Vec<&CStr> = offered.collect();
    for want in wanted {
        if !offered.contains(want) {
            return Err(VulkanError::MissingExtension(
                want.to_str().expect("extension names are ASCII"),
            ));
        }
    }
    Ok(())
}

/// Load Vulkan and create an instance asking for Vulkan 1.0, the widest
/// floor: later slices raise it when a feature they use needs more, with the
/// device report saying what the host actually offers. Extensions are
/// checked against what the loader offers before they are requested, so a
/// missing one is named instead of surfacing as a bare create failure.
fn open_instance(extensions: &[&'static CStr]) -> Result<Instance, VulkanError> {
    // SAFETY: loading resolves the loader's entry points; the entry is kept
    // in the returned struct so it outlives the instance.
    let entry = unsafe { ash::Entry::load() }
        .map_err(|e| VulkanError::LoaderUnavailable(e.to_string()))?;
    // SAFETY: the entry points were just resolved from the loaded library.
    let loader_version = unsafe { entry.try_enumerate_instance_version() }
        .map_err(VulkanError::from)?
        .unwrap_or(vk::API_VERSION_1_0);

    if !extensions.is_empty() {
        // SAFETY: the entry points were just resolved from the loaded library.
        let offered = unsafe { entry.enumerate_instance_extension_properties(None) }?;
        require_extensions(
            offered.iter().map(|p| p.extension_name_as_c_str().unwrap_or(c"")),
            extensions,
        )?;
    }
    let extension_names: Vec<*const std::ffi::c_char> =
        extensions.iter().map(|name| name.as_ptr()).collect();

    let app_name = c"Vitars";
    let app_info = vk::ApplicationInfo::default()
        .application_name(app_name)
        .application_version(vk::make_api_version(0, 0, 1, 0))
        .engine_name(app_name)
        // Declare the newest version this code uses that the
        // loader offers: features2 queries need 1.1, and
        // declaring past the loader fails instance creation.
        .api_version(loader_version.min(vk::API_VERSION_1_3));
    let create_info = vk::InstanceCreateInfo::default()
        .application_info(&app_info)
        .enabled_extension_names(&extension_names);
    // SAFETY: create_info and the name it borrows outlive the call.
    let instance = unsafe { entry.create_instance(&create_info, None) }?;
    Ok(Instance { _entry: entry, instance, loader_version })
}

/// One enumerated device with its queue families, for the present-support
/// check the surface path makes before opening anything.
struct Enumerated {
    physical: vk::PhysicalDevice,
    candidate: DeviceCandidate,
    families: Vec<vk::QueueFamilyProperties>,
}

fn enumerate(instance: &ash::Instance) -> Result<Vec<Enumerated>, VulkanError> {
    // SAFETY: instance is live for the whole enumeration.
    let devices = unsafe { instance.enumerate_physical_devices() }?;
    let mut candidates = Vec::with_capacity(devices.len());
    for device in devices {
        // SAFETY: device came from this instance's enumeration.
        let props = unsafe { instance.get_physical_device_properties(device) };
        // SAFETY: same live device handle as above.
        let families = unsafe { instance.get_physical_device_queue_family_properties(device) };
        let graphics_family = families
            .iter()
            .position(|f| f.queue_count > 0 && f.queue_flags.contains(vk::QueueFlags::GRAPHICS))
            .map(|i| i as u32);
        let name = props.device_name_as_c_str().map_or_else(
            |_| String::new(),
            |name| name.to_string_lossy().into_owned(),
        );
        candidates.push(Enumerated {
            physical: device,
            candidate: DeviceCandidate {
                name,
                kind: props.device_type,
                api_version: props.api_version,
                graphics_family,
            },
            families,
        });
    }
    Ok(candidates)
}

/// Load Vulkan, enumerate its devices and report the chosen one, opening
/// nothing.
pub fn probe() -> Result<ProbeReport, VulkanError> {
    let instance = open_instance(&[])?;
    let mut candidates = enumerate(&instance.instance)?;
    let chosen = pick(&candidates).ok_or(VulkanError::NoGraphicsDevice)?;
    Ok(ProbeReport {
        loader_version: instance.loader_version,
        device_count: candidates.len(),
        device: candidates.swap_remove(chosen).candidate,
    })
}

/// The direct renderer's Vulkan device: the chosen physical device opened
/// with one graphics queue. The headless open enables no extensions; the
/// presentation path enables the swapchain extension by name, so what the
/// device can do is always stated in one place.
pub struct Device {
    // The Drop impl destroys the logical device before these fields drop,
    // so the instance and its loader outlive it.
    device: ash::Device,
    instance: Instance,
    physical: vk::PhysicalDevice,
    queue: vk::Queue,
    /// Vulkan queues need external synchronization: every submit and
    /// present on the one queue takes this lock, so safe callers on
    /// several threads cannot race it.
    queue_lock: std::sync::Mutex<()>,
    candidate: DeviceCandidate,
    device_count: usize,
    /// Physical-device limits, read once at creation:
    /// planning asks per scene, and the answer cannot
    /// change for a device.
    limits: vk::PhysicalDeviceLimits,
    /// Physical-device format answers, cached: planning asks per
    /// texture binding, and the answers cannot change for a device.
    format_cache: std::sync::Mutex<
        std::collections::HashMap<(vk::Format, vk::ImageUsageFlags, vk::ImageCreateFlags), Option<vk::ImageFormatProperties>>,
    >,
    features_cache: std::sync::Mutex<
        std::collections::HashMap<vk::Format, vk::FormatFeatureFlags>,
    >,
    /// Buffer features by format, cached beside the
    /// optimal-tiling answers: vertex planning asks per
    /// attribute spelling, and the answer cannot change
    /// for a device.
    buffer_features_cache: std::sync::Mutex<
        std::collections::HashMap<vk::Format, vk::FormatFeatureFlags>,
    >,
    /// Lock-free front slots for `features_cache`, one
    /// packed (format, features) pair each: planning asks
    /// per texture binding, and a slot hit skips the mutex
    /// and hash. A collision only falls through to the
    /// cache behind it; the answer cannot change.
    features_slots: [std::sync::atomic::AtomicU64; FEATURE_SLOTS],
    /// Dual-source blending enabled on this device and allowed
    /// by the knob: a destination-reading draw then blends in
    /// the ROP instead of splitting the pass for a copy.
    dual_src_blend: bool,
    /// Native shader float16 enabled on this device and
    /// allowed by the knob: f16 stores narrow through the
    /// language's own conversion instead of the portable
    /// bit arithmetic inlined at every store.
    shader_float16: bool,
    /// Sample-rate shading enabled on this device: a
    /// fragment shader naming its sample index (the raw
    /// composition seed, a multisampled destination read)
    /// shades once per sample instead of once per pixel.
    sample_rate_shading: bool,
    /// Sampler anisotropy ceiling on this device, 1 where the
    /// feature is not offered. The Settings cap clamps to it.
    max_sampler_anisotropy: f32,
    /// Depth clamping enabled on this device: the rasteriser
    /// clamps window depth per fragment (the guest hardware's
    /// behaviour) instead of the shader clamping each vertex,
    /// which bends the depth plane. Absent, the shader clamp
    /// stays as the fallback.
    depth_clamp: bool,
}

/// Front slots for the format-features cache.
const FEATURE_SLOTS: usize = 16;
/// An unfilled slot; a real pair packing to this value
/// simply never hits and answers through the cache.
const FEATURE_SLOT_EMPTY: u64 = u64::MAX;

fn feature_slot(format: vk::Format) -> usize {
    let raw = format.as_raw() as u32;
    (raw.wrapping_mul(0x9e37_79b1) >> 28) as usize & (FEATURE_SLOTS - 1)
}

fn pack_features(format: vk::Format, features: vk::FormatFeatureFlags) -> u64 {
    ((format.as_raw() as u32 as u64) << 32) | u64::from(features.as_raw())
}

fn unpack_features(packed: u64, format: vk::Format) -> Option<vk::FormatFeatureFlags> {
    (packed != FEATURE_SLOT_EMPTY && packed >> 32 == format.as_raw() as u32 as u64)
        .then(|| vk::FormatFeatureFlags::from_raw(packed as u32))
}

impl Device {
    /// Open the device `probe` would choose, with its graphics queue.
    pub fn open() -> Result<Self, VulkanError> {
        let instance = open_instance(&[])?;
        let mut candidates = enumerate(&instance.instance)?;
        let chosen = pick(&candidates).ok_or(VulkanError::NoGraphicsDevice)?;
        let device_count = candidates.len();
        let chosen = candidates.swap_remove(chosen);
        Self::create(instance, chosen.physical, chosen.candidate, device_count, &[])
            .map_err(|(_, error)| error)
    }

    /// Create the logical device for an already-chosen physical device,
    /// enabling exactly `extensions` after checking the device offers them.
    /// On failure the instance comes back, so a caller holding a surface
    /// can destroy it before the instance goes.
    fn create(
        instance: Instance,
        physical: vk::PhysicalDevice,
        candidate: DeviceCandidate,
        device_count: usize,
        extensions: &[&'static CStr],
    ) -> Result<Self, (Box<Instance>, VulkanError)> {
        let graphics_family = candidate
            .graphics_family
            .expect("selection only picks a graphics family");
        // SAFETY: physical came from this instance's enumeration.
        let offered = match unsafe {
            instance.instance.enumerate_device_extension_properties(physical)
        } {
            Ok(offered) => offered,
            Err(error) => return Err((Box::new(instance), error.into())),
        };
        if let Err(error) = require_extensions(
            offered.iter().map(|p| p.extension_name_as_c_str().unwrap_or(c"")),
            extensions,
        ) {
            return Err((Box::new(instance), error));
        }
        let offers = |name: &CStr| {
            offered
                .iter()
                .any(|p| p.extension_name_as_c_str().is_ok_and(|n| n == name))
        };

        // Dual-source blending, where the device offers it:
        // the wgpu chain lowers a linear destination read to
        // it, and without it every such draw here split the
        // pass and copied the whole attachment. The knob is
        // the wgpu chain's own arm back to the split.
        // SAFETY: physical came from this instance's enumeration.
        let (features, limits) = unsafe {
            (
                instance.instance.get_physical_device_features(physical),
                instance
                    .instance
                    .get_physical_device_properties(physical)
                    .limits,
            )
        };
        let dual_src_blend = features.dual_src_blend == vk::TRUE
            && limits.max_fragment_dual_src_attachments >= 1
            && vitars_platform::knobs::var("VITARS_GXP_DUAL_SOURCE")
                .map(|v| v.trim() != "0")
                .unwrap_or(true);
        // Native shader float16, where the device offers
        // it: guest fragment programs are mostly f16, and
        // without the feature every f16 store narrows
        // through portable bit arithmetic inlined per
        // store, where the wgpu chain uses the language's
        // own conversion. The feature query needs
        // Vulkan 1.1; below 1.2 it also needs its
        // extension enabled. The knob is the wgpu chain's
        // own arm back to the portable narrowing.
        // The usable version is the lesser of what the
        // instance declared and what the device offers:
        // the 1.2 promotion only counts where both reach it.
        let effective_version = instance
            .loader_version
            .min(vk::API_VERSION_1_3)
            .min(candidate.api_version);
        let float16_offered = effective_version >= vk::API_VERSION_1_1
            && (effective_version >= vk::API_VERSION_1_2
                || offers(vk::KHR_SHADER_FLOAT16_INT8_NAME))
            && {
                let mut float16 =
                    vk::PhysicalDeviceShaderFloat16Int8Features::default();
                let mut features2 = vk::PhysicalDeviceFeatures2::default()
                    .push_next(&mut float16);
                // SAFETY: physical came from this instance's
                // enumeration, the instance declared 1.1 or
                // newer above, and features2 with its chain
                // outlives the call.
                unsafe {
                    instance
                        .instance
                        .get_physical_device_features2(physical, &mut features2)
                };
                float16.shader_float16 == vk::TRUE
            };
        let shader_float16 = float16_offered
            && vitars_platform::knobs::var("VITARS_GXP_NATIVE_F16")
                .map(|v| v.trim() != "0")
                .unwrap_or(true);
        let mut extension_names: Vec<*const std::ffi::c_char> =
            extensions.iter().map(|name| name.as_ptr()).collect();
        if shader_float16 && effective_version < vk::API_VERSION_1_2 {
            extension_names.push(vk::KHR_SHADER_FLOAT16_INT8_NAME.as_ptr());
        }
        let mut float16_features =
            vk::PhysicalDeviceShaderFloat16Int8Features::default()
                .shader_float16(shader_float16);
        let depth_clamp = features.depth_clamp == vk::TRUE;
        let sample_rate_shading = features.sample_rate_shading == vk::TRUE;
        let sampler_anisotropy = features.sampler_anisotropy == vk::TRUE;
        let max_sampler_anisotropy =
            gxm::anisotropy_ceiling(sampler_anisotropy, limits.max_sampler_anisotropy);
        let enabled = vk::PhysicalDeviceFeatures::default()
            .dual_src_blend(dual_src_blend)
            .depth_clamp(depth_clamp)
            .sample_rate_shading(sample_rate_shading)
            .sampler_anisotropy(sampler_anisotropy);
        let priorities = [1.0f32];
        let queue_info = vk::DeviceQueueCreateInfo::default()
            .queue_family_index(graphics_family)
            .queue_priorities(&priorities);
        let queue_infos = [queue_info];
        let mut create_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_infos)
            .enabled_extension_names(&extension_names)
            .enabled_features(&enabled);
        // Chain the feature struct only where it is valid:
        // core at effective 1.2, or behind the extension
        // enabled above. Elsewhere its mere presence in
        // the chain is invalid, feature off or not.
        if shader_float16 {
            create_info = create_info.push_next(&mut float16_features);
        }
        // SAFETY: physical came from this instance's enumeration, and
        // create_info with everything it borrows outlives the call. On
        // failure the instance returns to the caller, still alive.
        let device = match unsafe { instance.instance.create_device(physical, &create_info, None) }
        {
            Ok(device) => device,
            Err(error) => return Err((Box::new(instance), VulkanError::Vulkan(error))),
        };
        // SAFETY: the queue was just created with the device, index 0 of the
        // one family requested.
        let queue = unsafe { device.get_device_queue(graphics_family, 0) };
        if dual_src_blend {
            // The linker's plan gate, set before any draw is
            // classified: its per-blob memo would otherwise
            // remember the split verdict for the run. Only
            // ever raised here; a device without the feature
            // gates its own draws below, and the wgpu
            // renderer sets the gate from its device when it
            // is built.
            vitars_shader::module::set_dual_source_blend(true);
        }
        // The f16 narrowing arm, set before any program is
        // linked on this device: the link memo keys on the
        // arm, so a module linked for the other arm is
        // never served here. Set either way, so falling
        // back to a device without the feature cannot
        // inherit this one's arm.
        vitars_shader::wgsl::set_native_f16(shader_float16);
        tracing::info!(
            target: "vitars::gxm",
            "gxm vulkan: shader float16 {}",
            if shader_float16 {
                "ON (native f16 narrowing)"
            } else if float16_offered {
                "OFF (knob)"
            } else {
                "OFF (no feature)"
            }
        );
        Ok(Self {
            device,
            instance,
            physical,
            queue,
            queue_lock: std::sync::Mutex::new(()),
            candidate,
            device_count,
            limits,
            format_cache: std::sync::Mutex::new(std::collections::HashMap::new()),
            features_cache: std::sync::Mutex::new(std::collections::HashMap::new()),
            buffer_features_cache: std::sync::Mutex::new(std::collections::HashMap::new()),
            features_slots: std::array::from_fn(|_| {
                std::sync::atomic::AtomicU64::new(FEATURE_SLOT_EMPTY)
            }),
            dual_src_blend,
            shader_float16,
            sample_rate_shading,
            max_sampler_anisotropy,
            depth_clamp,
        })
    }

    pub fn candidate(&self) -> &DeviceCandidate {
        &self.candidate
    }

    pub fn device_count(&self) -> usize {
        self.device_count
    }

    /// Whether this device blends from a second source.
    pub(crate) fn dual_src_blend(&self) -> bool {
        self.dual_src_blend
    }

    /// Whether this device narrows f16 stores natively.
    pub(crate) fn shader_float16(&self) -> bool {
        self.shader_float16
    }

    /// Whether this device clamps window depth per fragment
    /// in the rasteriser.
    pub(crate) fn depth_clamp(&self) -> bool {
        self.depth_clamp
    }

    /// Whether this device shades per sample on request.
    pub(crate) fn sample_rate_shading(&self) -> bool {
        self.sample_rate_shading
    }

    /// The anisotropy a sampler may use: the Settings cap clamped
    /// to this device, 1 (the device behaviour) unless raised.
    pub(crate) fn sampler_anisotropy(&self) -> u32 {
        gxm::anisotropy_cap(
            vitars_platform::knobs::texture_anisotropy(),
            self.max_sampler_anisotropy,
        )
    }

    pub fn loader_version(&self) -> u32 {
        self.instance.loader_version
    }

    pub fn physical_device(&self) -> vk::PhysicalDevice {
        self.physical
    }

    /// The physical device's limits, for resource planning that must
    /// refuse before creating anything the device cannot take.
    pub(crate) fn limits(&self) -> vk::PhysicalDeviceLimits {
        self.limits
    }

    /// Optimal-tiling features of one format on this device.
    pub(crate) fn format_features(&self, format: vk::Format) -> vk::FormatFeatureFlags {
        use std::sync::atomic::Ordering::Relaxed;
        let slot = &self.features_slots[feature_slot(format)];
        if let Some(features) = unpack_features(slot.load(Relaxed), format) {
            return features;
        }
        let features = if let Some(features) = self
            .features_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&format)
        {
            *features
        } else {
            // SAFETY: the physical device came from this device's instance.
            let features = unsafe {
                self.instance
                    .instance
                    .get_physical_device_format_properties(self.physical, format)
            }
            .optimal_tiling_features;
            self.features_cache
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(format, features);
            features
        };
        slot.store(pack_features(format, features), Relaxed);
        features
    }

    /// Buffer features of one format on this device: what
    /// a vertex buffer may fetch it as, among the rest.
    pub(crate) fn buffer_format_features(&self, format: vk::Format) -> vk::FormatFeatureFlags {
        if let Some(features) = self
            .buffer_features_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&format)
        {
            return *features;
        }
        // SAFETY: the physical device came from this device's instance.
        let features = unsafe {
            self.instance
                .instance
                .get_physical_device_format_properties(self.physical, format)
        }
        .buffer_features;
        self.buffer_features_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(format, features);
        features
    }

    /// Sample counts one optimally tiled 2D image of `format` and
    /// `usage` may take on this device, or `None` when that
    /// combination is not supported at all. This is the format's
    /// own answer; the framebuffer limits cap it further.
    pub(crate) fn image_sample_counts(
        &self,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
    ) -> Option<vk::SampleCountFlags> {
        self.image_format_properties(format, usage, vk::ImageCreateFlags::empty())
            .map(|properties| properties.sample_counts)
    }

    /// What one optimally tiled 2D image of `format`, `usage`
    /// and creation `flags` may be on this device, or `None`
    /// when that combination is not supported at all.
    pub(crate) fn image_format_properties(
        &self,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
        flags: vk::ImageCreateFlags,
    ) -> Option<vk::ImageFormatProperties> {
        let key = (format, usage, flags);
        if let Some(properties) = self
            .format_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&key)
        {
            return *properties;
        }
        // SAFETY: the physical device came from this device's instance.
        let properties = unsafe {
            self.instance.instance.get_physical_device_image_format_properties(
                self.physical,
                format,
                vk::ImageType::TYPE_2D,
                vk::ImageTiling::OPTIMAL,
                usage,
                flags,
            )
        }
        ;
        let properties = match properties {
            Ok(properties) => Some(properties),
            // Only a definitive refusal is cached; a transient error
            // (out of memory) must not refuse the format forever.
            Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED) => {
                self.format_cache
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(key, None);
                None
            }
            Err(_) => return None,
        };
        self.format_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(key, properties);
        properties
    }

    /// The logical device later slices create resources on.
    pub fn handle(&self) -> &ash::Device {
        &self.device
    }

    /// Vendor, device and pipeline-cache UUID naming this
    /// physical device in a persisted pipeline cache header.
    pub(crate) fn pipeline_cache_identity(&self) -> (u32, u32, [u8; vk::UUID_SIZE]) {
        // SAFETY: the physical device came from this
        // device's instance and outlives the call.
        let props = unsafe {
            self.instance
                .instance
                .get_physical_device_properties(self.physical)
        };
        (props.vendor_id, props.device_id, props.pipeline_cache_uuid)
    }

    /// The one graphics queue, family `candidate().graphics_family`.
    /// Submitting or presenting on it requires holding `lock_queue`.
    pub fn graphics_queue(&self) -> vk::Queue {
        self.queue
    }

    /// Hold the queue's external synchronization for one submit/present.
    pub(crate) fn lock_queue(&self) -> std::sync::MutexGuard<'_, ()> {
        self.queue_lock.lock().expect("queue lock poisoned")
    }

    /// Block until the device has finished everything submitted to it.
    pub fn wait_idle(&self) -> Result<(), VulkanError> {
        // SAFETY: the device is live for the whole call.
        unsafe { self.device.device_wait_idle() }?;
        Ok(())
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        // Nothing is submitted yet, but the wait is the contract every later
        // slice relies on: no resource outlives the device that made it.
        let _ = self.wait_idle();
        // SAFETY: nothing has been created from the device yet, so idle is
        // enough. A slice that creates resources through `handle` must own
        // them inside this type, destroyed before this point, or this
        // comment stops being true. The instance drops after this.
        unsafe { self.device.destroy_device(None) };
    }
}

/// Whether `VITARS_REQUIRE_VULKAN` asks the gate to fail
/// rather than skip where no Vulkan device opens: set to
/// anything but an off spelling (`0`, `false`, `no`,
/// `off`), as the knob flags spell it.
#[cfg(test)]
fn require_vulkan() -> bool {
    std::env::var("VITARS_REQUIRE_VULKAN").is_ok_and(|value| {
        !matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "no" | "off"
        )
    })
}

/// A device open (or probe) that found no usable Vulkan:
/// the test skips - unless `VITARS_REQUIRE_VULKAN` is
/// set, where the skip is a panic, so a gate run never
/// reads green on a host that drew nothing. Every device
/// test refuses through here, so the rule has one
/// spelling; any other error is a failure, not a skip.
#[cfg(test)]
fn skip_without_device(error: VulkanError) {
    match error {
        VulkanError::LoaderUnavailable(why) => {
            assert!(
                !require_vulkan(),
                "VITARS_REQUIRE_VULKAN is set but no usable Vulkan on this host: {why}"
            );
            eprintln!("no usable Vulkan on this host - skipping: {why}");
        }
        VulkanError::NoGraphicsDevice => {
            assert!(
                !require_vulkan(),
                "VITARS_REQUIRE_VULKAN is set but Vulkan has no graphics device"
            );
            eprintln!("Vulkan present but no graphics device - skipping");
        }
        other => panic!("Vulkan device open failed: {other}"),
    }
}

/// The real loader, where the host has one, under
/// [`skip_without_device`]'s rule.
#[cfg(test)]
fn open_device_or_skip() -> Option<Device> {
    match Device::open() {
        Ok(device) => Some(device),
        Err(error) => {
            skip_without_device(error);
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn candidate(
        name: &str,
        kind: vk::PhysicalDeviceType,
        api: u32,
        graphics: Option<u32>,
    ) -> DeviceCandidate {
        DeviceCandidate { name: name.into(), kind, api_version: api, graphics_family: graphics }
    }

    #[test]
    fn feature_slots_round_trip_and_never_cross_formats() {
        for (format, features) in [
            (vk::Format::UNDEFINED, vk::FormatFeatureFlags::empty()),
            (
                vk::Format::R8G8B8A8_UNORM,
                vk::FormatFeatureFlags::SAMPLED_IMAGE
                    | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR,
            ),
            (vk::Format::D32_SFLOAT, vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT),
        ] {
            let packed = pack_features(format, features);
            assert_eq!(unpack_features(packed, format), Some(features));
            // Another format never reads this slot's answer.
            assert_eq!(unpack_features(packed, vk::Format::R16_SFLOAT), None);
            assert!(feature_slot(format) < FEATURE_SLOTS);
        }
        assert_eq!(unpack_features(FEATURE_SLOT_EMPTY, vk::Format::UNDEFINED), None);
    }

    #[test]
    fn a_device_without_a_graphics_queue_is_never_chosen() {
        let devices = [
            candidate("discrete, compute only", vk::PhysicalDeviceType::DISCRETE_GPU, vk::API_VERSION_1_3, None),
            candidate("integrated", vk::PhysicalDeviceType::INTEGRATED_GPU, vk::API_VERSION_1_1, Some(0)),
        ];
        assert_eq!(choose_device(&devices), Some(1));
        assert_eq!(choose_device(&devices[..1]), None);
        assert_eq!(choose_device(&[]), None);
    }

    #[test]
    fn kind_beats_api_version_and_api_version_breaks_a_kind_tie() {
        let devices = [
            candidate("integrated new", vk::PhysicalDeviceType::INTEGRATED_GPU, vk::API_VERSION_1_3, Some(0)),
            candidate("discrete old", vk::PhysicalDeviceType::DISCRETE_GPU, vk::API_VERSION_1_0, Some(2)),
            candidate("discrete new", vk::PhysicalDeviceType::DISCRETE_GPU, vk::API_VERSION_1_2, Some(1)),
            candidate("cpu", vk::PhysicalDeviceType::CPU, vk::API_VERSION_1_3, Some(0)),
        ];
        assert_eq!(choose_device(&devices), Some(2));
    }

    #[test]
    fn a_missing_extension_is_named() {
        let offered = [c"VK_KHR_surface", c"VK_EXT_debug_utils"];
        assert!(require_extensions(offered.into_iter(), &[vk::KHR_SURFACE_NAME]).is_ok());
        match require_extensions(offered.into_iter(), &[vk::KHR_SWAPCHAIN_NAME]) {
            Err(VulkanError::MissingExtension(name)) => assert_eq!(name, "VK_KHR_swapchain"),
            other => panic!("expected the missing extension named, got {other:?}"),
        }
    }

    #[test]
    fn enumeration_order_breaks_a_full_tie() {
        let devices = [
            candidate("first", vk::PhysicalDeviceType::INTEGRATED_GPU, vk::API_VERSION_1_1, Some(0)),
            candidate("second", vk::PhysicalDeviceType::INTEGRATED_GPU, vk::API_VERSION_1_1, Some(0)),
        ];
        assert_eq!(choose_device(&devices), Some(0));
    }

    /// The real loader, where the host has one: the chosen device must carry
    /// a graphics family and a name. Hosts without Vulkan skip, like the
    /// headless wgpu tests.
    #[test]
    fn the_host_loader_reports_a_graphics_device() {
        match probe() {
            Ok(report) => {
                assert!(report.device.graphics_family.is_some());
                assert!(!report.device.name.is_empty());
                assert!(report.device_count >= 1);
                eprintln!(
                    "direct Vulkan: {} device(s), chose {} (loader {:#x}, device api {:#x})",
                    report.device_count, report.device.name, report.loader_version,
                    report.device.api_version
                );
            }
            Err(error) => skip_without_device(error),
        }
    }

    /// The real loader, where the host has one: opening must yield the
    /// device the probe chose, with a live graphics queue, and dropping it
    /// must tear the logical device and instance down cleanly.
    #[test]
    fn the_host_device_opens_with_a_graphics_queue() {
        match Device::open() {
            Ok(device) => {
                let report = probe().expect("probe agrees a device exists");
                assert_eq!(device.candidate(), &report.device);
                assert_eq!(device.device_count(), report.device_count);
                assert!(device.device_count() >= 1);
                assert!(device.candidate().graphics_family.is_some());
                assert!(!device.candidate().name.is_empty());
                assert_ne!(device.graphics_queue(), vk::Queue::null());
                assert_ne!(device.physical_device(), vk::PhysicalDevice::null());
                device.wait_idle().expect("an idle device waits cleanly");
                eprintln!(
                    "direct Vulkan device: {} (family {:?})",
                    device.candidate().name,
                    device.candidate().graphics_family
                );
                drop(device);
            }
            Err(error) => skip_without_device(error),
        }
    }
}
