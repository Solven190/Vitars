//! Oracle tests for device selection, the feature
//! gates and the skip discipline: the candidate choice
//! and every gate spelling the phone logs already
//! carry, pinned exact so the restructure cannot drift
//! which device opens or which features enable.

use ash::vk;

use super::{
    Device, DeviceCandidate, SkipVerdict, choose_device, dual_src_blend_gate,
    effective_api_version, float16_gate, float16_needs_extension, float16_query_allowed,
    gate_knob_allows, mirror_clamp_gate, probe, require_extensions, require_vulkan_value,
    skip_verdict, skip_without_device,
};
use crate::vulkan::VulkanError;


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

#[test]
fn kind_ranking_covers_every_kind_in_order() {
    let kinds = [
        vk::PhysicalDeviceType::CPU,
        vk::PhysicalDeviceType::VIRTUAL_GPU,
        vk::PhysicalDeviceType::INTEGRATED_GPU,
        vk::PhysicalDeviceType::DISCRETE_GPU,
    ];
    for (index, kind) in kinds.iter().enumerate() {
        let devices: Vec<DeviceCandidate> = kinds[..=index]
            .iter()
            .map(|k| candidate("d", *k, vk::API_VERSION_1_0, Some(0)))
            .collect();
        assert_eq!(choose_device(&devices), Some(index), "{kind:?} outranks all below it");
    }
    // An unknown kind ranks below CPU.
    let devices = [
        candidate("other", vk::PhysicalDeviceType::OTHER, vk::API_VERSION_1_3, Some(0)),
        candidate("cpu", vk::PhysicalDeviceType::CPU, vk::API_VERSION_1_0, Some(0)),
    ];
    assert_eq!(choose_device(&devices), Some(1));
}

#[test]
fn gate_knobs_refuse_only_the_trimmed_zero() {
    assert!(gate_knob_allows(None));
    assert!(gate_knob_allows(Some("1")));
    assert!(gate_knob_allows(Some("true")));
    assert!(gate_knob_allows(Some("")));
    assert!(!gate_knob_allows(Some("0")));
    assert!(!gate_knob_allows(Some(" 0 ")));
}

#[test]
fn dual_source_needs_feature_attachment_and_knob() {
    assert!(dual_src_blend_gate(true, 1, None));
    assert!(dual_src_blend_gate(true, 4, Some("1")));
    assert!(!dual_src_blend_gate(false, 1, None));
    assert!(!dual_src_blend_gate(true, 0, None));
    assert!(!dual_src_blend_gate(true, 1, Some("0")));
}

#[test]
fn effective_version_is_the_lesser_capped_at_1_3() {
    assert_eq!(effective_api_version(vk::API_VERSION_1_3, vk::API_VERSION_1_1), vk::API_VERSION_1_1);
    assert_eq!(effective_api_version(vk::API_VERSION_1_1, vk::API_VERSION_1_3), vk::API_VERSION_1_1);
    assert_eq!(effective_api_version(vk::API_VERSION_1_0, vk::API_VERSION_1_0), vk::API_VERSION_1_0);
    let newer = vk::make_api_version(0, 1, 4, 0);
    assert_eq!(effective_api_version(newer, newer), vk::API_VERSION_1_3);
}

#[test]
fn float16_query_and_extension_follow_the_version() {
    assert!(!float16_query_allowed(vk::API_VERSION_1_0, true));
    assert!(!float16_query_allowed(vk::API_VERSION_1_1, false));
    assert!(float16_query_allowed(vk::API_VERSION_1_1, true));
    assert!(float16_query_allowed(vk::API_VERSION_1_2, false));
    assert!(float16_query_allowed(vk::API_VERSION_1_3, false));
    assert!(float16_gate(true, None));
    assert!(!float16_gate(true, Some("0")));
    assert!(!float16_gate(false, None));
    assert!(float16_needs_extension(true, vk::API_VERSION_1_1));
    assert!(!float16_needs_extension(true, vk::API_VERSION_1_2));
    assert!(!float16_needs_extension(false, vk::API_VERSION_1_1));
}

#[test]
fn mirror_clamp_needs_its_promotion_or_extension() {
    // At 1.2 the feature bit alone enables the exact
    // mode, with no extension beside it.
    assert_eq!(
        mirror_clamp_gate(vk::API_VERSION_1_2, true, false),
        (true, false)
    );
    assert_eq!(
        mirror_clamp_gate(vk::API_VERSION_1_3, false, true),
        (false, false)
    );
    // Below 1.2 the extension alone carries support,
    // and creation must enable it beside the mode.
    assert_eq!(
        mirror_clamp_gate(vk::API_VERSION_1_1, false, true),
        (true, true)
    );
    assert_eq!(
        mirror_clamp_gate(vk::API_VERSION_1_0, true, false),
        (false, false)
    );
}

#[test]
fn require_vulkan_spellings_are_pinned() {
    assert!(!require_vulkan_value(None));
    for off in ["0", "false", "no", "off", " OFF ", "False"] {
        assert!(!require_vulkan_value(Some(off)), "{off:?} does not require");
    }
    for on in ["1", "true", "yes", ""] {
        assert!(require_vulkan_value(Some(on)), "{on:?} requires");
    }
}

#[test]
fn skip_discipline_skips_only_no_device_errors() {
    let loader = VulkanError::LoaderUnavailable("gone".into());
    assert_eq!(skip_verdict(false, &loader), SkipVerdict::Skip);
    assert_eq!(skip_verdict(true, &loader), SkipVerdict::PanicRequired);
    assert_eq!(skip_verdict(false, &VulkanError::NoGraphicsDevice), SkipVerdict::Skip);
    assert_eq!(skip_verdict(true, &VulkanError::NoGraphicsDevice), SkipVerdict::PanicRequired);
    for other in [
        VulkanError::NoPresentDevice,
        VulkanError::MissingExtension("VK_KHR_swapchain"),
        VulkanError::Vulkan(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY),
    ] {
        assert_eq!(skip_verdict(false, &other), SkipVerdict::PanicFailure);
        assert_eq!(skip_verdict(true, &other), SkipVerdict::PanicFailure);
    }
}

#[test]
fn the_first_missing_extension_is_the_one_named() {
    let offered = [c"VK_KHR_surface"];
    match require_extensions(
        offered.into_iter(),
        &[vk::KHR_SURFACE_NAME, vk::KHR_SWAPCHAIN_NAME, vk::KHR_ANDROID_SURFACE_NAME],
    ) {
        Err(VulkanError::MissingExtension(name)) => assert_eq!(name, "VK_KHR_swapchain"),
        other => panic!("expected the first missing extension named, got {other:?}"),
    }
    assert!(require_extensions(offered.into_iter(), &[]).is_ok());
}
