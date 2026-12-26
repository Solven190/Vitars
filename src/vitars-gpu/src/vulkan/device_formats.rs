//! Cached physical-device format answers for the
//! logical device in `super::device`: optimal-tiling,
//! buffer and image-format properties, asked per scene
//! and per texture binding, whose answers cannot change
//! for a device. Split from `device.rs` so that file
//! stays inside its line budget; the caches and their
//! lock-free front slots are the same ones, with the
//! same fill and refusal discipline, as before the move.

use ash::vk;

use super::device::Device;

/// Front slots for the format-features cache.
pub(super) const FEATURE_SLOTS: usize = 16;
/// An unfilled slot; a real pair packing to this value
/// simply never hits and answers through the cache.
pub(super) const FEATURE_SLOT_EMPTY: u64 = u64::MAX;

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

}

#[cfg(test)]
mod tests {
    use super::{FEATURE_SLOTS, FEATURE_SLOT_EMPTY, feature_slot, pack_features, unpack_features};

    use ash::vk;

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
}
