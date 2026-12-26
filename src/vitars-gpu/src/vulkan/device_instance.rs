//! Loader, instance creation and physical-device
//! enumeration for `super::device`: the loaded entry
//! that must outlive the instance, the extension check
//! that names a missing extension instead of surfacing
//! a bare create failure, and the enumerated candidates
//! selection judges. Split from `device.rs` so that
//! file stays inside its line budget; the instance is
//! still created exactly as before the move, asking
//! for the same version and the same extensions.

use std::ffi::CStr;

use ash::vk;

use super::VulkanError;
use super::device::DeviceCandidate;

/// A loaded loader and the instance created from it. The entry must outlive
/// the instance: dropping it unloads the library the instance calls into.
pub(super) struct Instance {
    // Held only so the loader stays loaded while the instance lives.
    pub(super) _entry: ash::Entry,
    pub(super) instance: ash::Instance,
    pub(super) loader_version: u32,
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
pub(super) fn require_extensions<'a>(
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
pub(super) fn open_instance(extensions: &[&'static CStr]) -> Result<Instance, VulkanError> {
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
pub(super) struct Enumerated {
    pub(super) physical: vk::PhysicalDevice,
    pub(super) candidate: DeviceCandidate,
    pub(super) families: Vec<vk::QueueFamilyProperties>,
}

pub(super) fn enumerate(instance: &ash::Instance) -> Result<Vec<Enumerated>, VulkanError> {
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

