//! Direct Vulkan backend, built beside the wgpu renderer.
//!
//! Stage 3 moves GXM rendering onto Vulkan directly, one proven slice at a
//! time, and removes wgpu only after the direct path carries the frame. This
//! module is the foundation slice: it loads the system Vulkan loader, creates
//! an instance with no surface, enumerates the physical devices and picks the
//! one the direct renderer will use. Nothing draws through it yet, so a host
//! without Vulkan keeps rendering exactly as before.

use ash::vk;

/// Why the direct Vulkan probe could not report a usable device.
#[derive(Debug)]
pub enum ProbeError {
    /// The system Vulkan loader is absent or unloadable on this host.
    LoaderUnavailable(String),
    /// A Vulkan call returned an error code.
    Vulkan(vk::Result),
    /// The loader answered, but no physical device has a graphics queue.
    NoGraphicsDevice,
}

impl std::fmt::Display for ProbeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::LoaderUnavailable(why) => write!(f, "Vulkan loader unavailable: {why}"),
            Self::Vulkan(code) => write!(f, "Vulkan call failed: {code:?}"),
            Self::NoGraphicsDevice => write!(f, "no Vulkan device with a graphics queue"),
        }
    }
}

impl std::error::Error for ProbeError {}

impl From<vk::Result> for ProbeError {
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
    candidates
        .iter()
        .enumerate()
        .filter(|(_, c)| c.graphics_family.is_some())
        .max_by_key(|(index, c)| (kind_rank(c.kind), c.api_version, std::cmp::Reverse(*index)))
        .map(|(index, _)| index)
}

/// Load Vulkan, enumerate its devices and report the chosen one.
///
/// The instance asks for Vulkan 1.0, the widest floor: this slice only
/// enumerates, and later slices raise the floor when a feature they use
/// needs it, with the device report saying what the host actually offers.
pub fn probe() -> Result<ProbeReport, ProbeError> {
    // SAFETY: loading resolves the loader's entry points. The entry must
    // outlive every object derived from it - dropping it unloads the library -
    // so it stays alive until the instance below is destroyed.
    let entry = unsafe { ash::Entry::load() }
        .map_err(|e| ProbeError::LoaderUnavailable(e.to_string()))?;
    // SAFETY: the entry points were just resolved from the loaded library.
    let loader_version = unsafe { entry.try_enumerate_instance_version() }
        .map_err(ProbeError::from)?
        .unwrap_or(vk::API_VERSION_1_0);

    let app_name = c"Vitars";
    let app_info = vk::ApplicationInfo::default()
        .application_name(app_name)
        .application_version(vk::make_api_version(0, 0, 1, 0))
        .engine_name(app_name)
        .api_version(vk::API_VERSION_1_0);
    let create_info = vk::InstanceCreateInfo::default().application_info(&app_info);
    // SAFETY: create_info and the name it borrows outlive the call.
    let instance = unsafe { entry.create_instance(&create_info, None) }?;

    let report = enumerate(&instance, loader_version);
    // SAFETY: every handle obtained from the instance is dead by now; the
    // report owns only copied names and numbers.
    unsafe { instance.destroy_instance(None) };
    report
}

fn enumerate(instance: &ash::Instance, loader_version: u32) -> Result<ProbeReport, ProbeError> {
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
        candidates.push(DeviceCandidate {
            name,
            kind: props.device_type,
            api_version: props.api_version,
            graphics_family,
        });
    }
    let chosen = choose_device(&candidates).ok_or(ProbeError::NoGraphicsDevice)?;
    Ok(ProbeReport {
        loader_version,
        device_count: candidates.len(),
        device: candidates.swap_remove(chosen),
    })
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
            Err(ProbeError::LoaderUnavailable(why)) => {
                eprintln!("no usable Vulkan on this host - skipping: {why}");
            }
            Err(ProbeError::NoGraphicsDevice) => {
                eprintln!("Vulkan present but no graphics device - skipping");
            }
            Err(other) => panic!("Vulkan probe failed: {other}"),
        }
    }
}
