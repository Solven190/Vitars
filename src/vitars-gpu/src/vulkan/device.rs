//! Instance, physical-device selection and the logical
//! device: the only file that talks to instance and
//! device creation. Third file of the renderer
//! restructure (`docs/vulkan-restructure.md`, gate 3);
//! the old renderer calls everything here through the
//! re-exports in `super`, so the chosen device, the
//! enabled features and the probe report are exactly
//! what they were before the move. Capability decisions
//! are made here once, as the pure gate judgements
//! below, and read elsewhere as plain values. The
//! instance creation and enumeration live in the
//! sibling `device_instance` and the cached format
//! answers in `device_formats`, split out so this file
//! stays inside its line budget; `VulkanError` stays
//! in `super`, the public seam every caller names.

use std::ffi::CStr;

use ash::vk;

use super::VulkanError;
use super::device_formats::{FEATURE_SLOT_EMPTY, FEATURE_SLOTS};
use super::device_instance::{
    Enumerated, Instance, enumerate, open_instance, require_extensions,
};
use super::scene_plan_texture::{anisotropy_cap, anisotropy_ceiling};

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

pub(super) fn choose_index<'a>(candidates: impl Iterator<Item = &'a DeviceCandidate>) -> Option<usize> {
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

/// Whether a gate knob allows its feature: unset allows,
/// and only the exact trimmed spelling `0` refuses, as
/// the knob flags spell it.
fn gate_knob_allows(value: Option<&str>) -> bool {
    value.map(|v| v.trim() != "0").unwrap_or(true)
}

/// Dual-source blending on this device: the feature, at
/// least one dual-source attachment, and the knob.
fn dual_src_blend_gate(feature: bool, max_attachments: u32, knob: Option<&str>) -> bool {
    feature && max_attachments >= 1 && gate_knob_allows(knob)
}

/// The usable Vulkan version: the lesser of what the
/// instance declared (capped at the newest this code
/// uses) and what the device offers.
fn effective_api_version(loader_version: u32, device_version: u32) -> u32 {
    loader_version.min(vk::API_VERSION_1_3).min(device_version)
}

/// Whether the float16 feature may be queried at all:
/// the query needs Vulkan 1.1, and below 1.2 it also
/// needs its extension offered.
fn float16_query_allowed(effective_version: u32, extension_offered: bool) -> bool {
    effective_version >= vk::API_VERSION_1_1
        && (effective_version >= vk::API_VERSION_1_2 || extension_offered)
}

/// Native shader float16 on this device: offered by the
/// query above, and allowed by the knob.
fn float16_gate(offered: bool, knob: Option<&str>) -> bool {
    offered && gate_knob_allows(knob)
}

/// Whether enabling float16 must also enable its
/// extension: only below the 1.2 promotion.
fn float16_needs_extension(enabled: bool, effective_version: u32) -> bool {
    enabled && effective_version < vk::API_VERSION_1_2
}

/// Mirror clamp on this device, and whether enabling
/// it must also enable its extension: at the 1.2
/// promotion the feature bit answers, below it the
/// extension alone carries support. The exact guest
/// mode is valid only under one of those spellings.
fn mirror_clamp_gate(
    effective_version: u32,
    feature: bool,
    extension_offered: bool,
) -> (bool, bool) {
    if effective_version >= vk::API_VERSION_1_2 {
        (feature, false)
    } else {
        (extension_offered, extension_offered)
    }
}

/// The direct renderer's Vulkan device: the chosen physical device opened
/// with one graphics queue. The headless open enables no extensions; the
/// presentation path enables the swapchain extension by name, so what the
/// device can do is always stated in one place.
pub struct Device {
    // The Drop impl destroys the logical device before these fields drop,
    // so the instance and its loader outlive it.
    device: ash::Device,
    pub(super) instance: Instance,
    pub(super) physical: vk::PhysicalDevice,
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
    pub(super) format_cache: std::sync::Mutex<
        std::collections::HashMap<(vk::Format, vk::ImageUsageFlags, vk::ImageCreateFlags), Option<vk::ImageFormatProperties>>,
    >,
    pub(super) features_cache: std::sync::Mutex<
        std::collections::HashMap<vk::Format, vk::FormatFeatureFlags>,
    >,
    /// Buffer features by format, cached beside the
    /// optimal-tiling answers: vertex planning asks per
    /// attribute spelling, and the answer cannot change
    /// for a device.
    pub(super) buffer_features_cache: std::sync::Mutex<
        std::collections::HashMap<vk::Format, vk::FormatFeatureFlags>,
    >,
    /// Lock-free front slots for `features_cache`, one
    /// packed (format, features) pair each: planning asks
    /// per texture binding, and a slot hit skips the mutex
    /// and hash. A collision only falls through to the
    /// cache behind it; the answer cannot change.
    pub(super) features_slots: [std::sync::atomic::AtomicU64; FEATURE_SLOTS],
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
    /// Mirror clamp enabled on this device, through the
    /// 1.2 feature or its extension below the promotion:
    /// the guest mode spells exact only where this
    /// stands, and mirrored repeat where it does not.
    sampler_mirror_clamp_to_edge: bool,
    /// The full 32-bit indexed-draw range enabled on
    /// this device where it offers it; where this
    /// stands false planning judges every submitted
    /// 32-bit value against the device limit whole.
    full_draw_index_uint32: bool,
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
    pub(super) fn create(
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
        let dual_src_blend = dual_src_blend_gate(
            features.dual_src_blend == vk::TRUE,
            limits.max_fragment_dual_src_attachments,
            vitars_platform::knobs::var("VITARS_GXP_DUAL_SOURCE").ok().as_deref(),
        );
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
        let effective_version =
            effective_api_version(instance.loader_version, candidate.api_version);
        let float16_offered = float16_query_allowed(
            effective_version,
            offers(vk::KHR_SHADER_FLOAT16_INT8_NAME),
        ) && {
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
        let shader_float16 = float16_gate(
            float16_offered,
            vitars_platform::knobs::var("VITARS_GXP_NATIVE_F16").ok().as_deref(),
        );
        // Mirror clamp, where the device offers it: the
        // guest address mode spells the exact Vulkan
        // mode, which creation must grant through the
        // 1.2 feature or its extension below the
        // promotion. The extension alone carries support
        // below 1.2; at 1.2 the feature struct answers.
        let mirror_clamp_feature = effective_version >= vk::API_VERSION_1_2 && {
            let mut vulkan12 = vk::PhysicalDeviceVulkan12Features::default();
            let mut features2 =
                vk::PhysicalDeviceFeatures2::default().push_next(&mut vulkan12);
            // SAFETY: physical came from this
            // instance's enumeration, the instance
            // declared 1.2 or newer above, and
            // features2 with its chain outlives
            // the call.
            unsafe {
                instance
                    .instance
                    .get_physical_device_features2(physical, &mut features2)
            };
            vulkan12.sampler_mirror_clamp_to_edge == vk::TRUE
        };
        let (sampler_mirror_clamp_to_edge, mirror_clamp_extension) = mirror_clamp_gate(
            effective_version,
            mirror_clamp_feature,
            offers(vk::KHR_SAMPLER_MIRROR_CLAMP_TO_EDGE_NAME),
        );
        let full_draw_index_uint32 = features.full_draw_index_uint32 == vk::TRUE;
        let mut extension_names: Vec<*const std::ffi::c_char> =
            extensions.iter().map(|name| name.as_ptr()).collect();
        if float16_needs_extension(shader_float16, effective_version) {
            extension_names.push(vk::KHR_SHADER_FLOAT16_INT8_NAME.as_ptr());
        }
        if mirror_clamp_extension {
            extension_names.push(vk::KHR_SAMPLER_MIRROR_CLAMP_TO_EDGE_NAME.as_ptr());
        }
        let mut float16_features =
            vk::PhysicalDeviceShaderFloat16Int8Features::default()
                .shader_float16(shader_float16);
        let mut vulkan12_features = vk::PhysicalDeviceVulkan12Features::default()
            .sampler_mirror_clamp_to_edge(sampler_mirror_clamp_to_edge);
        let depth_clamp = features.depth_clamp == vk::TRUE;
        let sample_rate_shading = features.sample_rate_shading == vk::TRUE;
        let sampler_anisotropy = features.sampler_anisotropy == vk::TRUE;
        let max_sampler_anisotropy =
            anisotropy_ceiling(sampler_anisotropy, limits.max_sampler_anisotropy);
        let enabled = vk::PhysicalDeviceFeatures::default()
            .dual_src_blend(dual_src_blend)
            .depth_clamp(depth_clamp)
            .sample_rate_shading(sample_rate_shading)
            .sampler_anisotropy(sampler_anisotropy)
            .full_draw_index_uint32(full_draw_index_uint32);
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
        // The 1.2 feature struct chains only at the
        // promotion; below it the extension enabled
        // above carries mirror clamp whole.
        if sampler_mirror_clamp_to_edge && !mirror_clamp_extension {
            create_info = create_info.push_next(&mut vulkan12_features);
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
        tracing::info!(
            target: "vitars::gxm",
            "gxm vulkan: mirror_clamp={} full_draw_index_uint32={} \
             indexed_index_max={}",
            u8::from(sampler_mirror_clamp_to_edge),
            u8::from(full_draw_index_uint32),
            limits.max_draw_indexed_index_value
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
            sampler_mirror_clamp_to_edge,
            full_draw_index_uint32,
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

    /// Whether creation enabled mirror clamp on this
    /// device, so a sampler may spell it exact.
    pub(crate) fn sampler_mirror_clamp_to_edge(&self) -> bool {
        self.sampler_mirror_clamp_to_edge
    }

    /// Whether creation enabled the full 32-bit
    /// indexed-draw range on this device.
    pub(crate) fn full_draw_index_uint32(&self) -> bool {
        self.full_draw_index_uint32
    }

    /// Whether this device shades per sample on request.
    pub(crate) fn sample_rate_shading(&self) -> bool {
        self.sample_rate_shading
    }

    /// The anisotropy a sampler may use: the Settings cap clamped
    /// to this device, 1 (the device behaviour) unless raised.
    pub(crate) fn sampler_anisotropy(&self) -> u32 {
        anisotropy_cap(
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
    require_vulkan_value(std::env::var("VITARS_REQUIRE_VULKAN").ok().as_deref())
}

/// The `VITARS_REQUIRE_VULKAN` spelling judgement alone:
/// unset does not require, and neither does an off
/// spelling; anything else does.
#[cfg(test)]
fn require_vulkan_value(value: Option<&str>) -> bool {
    value.is_some_and(|value| {
        !matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "no" | "off"
        )
    })
}

/// What a device open that found no usable Vulkan does
/// to a test: skip it, fail it because the gate required
/// Vulkan, or fail it because the error is no skip at all.
#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SkipVerdict {
    Skip,
    PanicRequired,
    PanicFailure,
}

#[cfg(test)]
fn skip_verdict(require: bool, error: &VulkanError) -> SkipVerdict {
    match error {
        VulkanError::LoaderUnavailable(_) | VulkanError::NoGraphicsDevice => {
            if require {
                SkipVerdict::PanicRequired
            } else {
                SkipVerdict::Skip
            }
        }
        _ => SkipVerdict::PanicFailure,
    }
}

/// A device open (or probe) that found no usable Vulkan:
/// the test skips - unless `VITARS_REQUIRE_VULKAN` is
/// set, where the skip is a panic, so a gate run never
/// reads green on a host that drew nothing. Every device
/// test refuses through here, so the rule has one
/// spelling; any other error is a failure, not a skip.
#[cfg(test)]
pub(crate) fn skip_without_device(error: VulkanError) {
    match (skip_verdict(require_vulkan(), &error), error) {
        (SkipVerdict::Skip, VulkanError::LoaderUnavailable(why)) => {
            eprintln!("no usable Vulkan on this host - skipping: {why}");
        }
        (SkipVerdict::Skip, VulkanError::NoGraphicsDevice) => {
            eprintln!("Vulkan present but no graphics device - skipping");
        }
        (SkipVerdict::PanicRequired, VulkanError::LoaderUnavailable(why)) => {
            panic!(
                "VITARS_REQUIRE_VULKAN is set but no usable Vulkan on this host: {why}"
            );
        }
        (SkipVerdict::PanicRequired, _) => {
            panic!("VITARS_REQUIRE_VULKAN is set but Vulkan has no graphics device");
        }
        (_, other) => panic!("Vulkan device open failed: {other}"),
    }
}

/// The real loader, where the host has one, under
/// [`skip_without_device`]'s rule.
#[cfg(test)]
pub(crate) fn open_device_or_skip() -> Option<Device> {
    match Device::open() {
        Ok(device) => Some(device),
        Err(error) => {
            skip_without_device(error);
            None
        }
    }
}


#[cfg(test)]
#[path = "device_tests.rs"]
mod tests;
