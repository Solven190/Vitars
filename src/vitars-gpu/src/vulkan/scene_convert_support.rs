//! Whether a conversion spelling is ready to bind. Recorded split of `scene.rs` (the restructure's convert sub-plan slice, `docs/vulkan-restructure.md`, gate 3).

use super::Device;
use super::scene_plan_surface::ColourConvertSpec;
use super::scene_plan_surface::GuestDecodeSpec;
use super::scene_target_spelling::descriptor_is_wide;
use super::scene_texture_shape::mip_generation_supported;
use ash::vk;

/// Which GPU conversions this device can carry, judged
/// once for the renderer's life from its format answers:
/// a conversion the device cannot carry keeps the CPU
/// reconstruction, never a refusal the reconstruction
/// would not have made.
#[derive(Clone, Copy, Default)]
pub(crate) struct ConvertSupport {
    pub(crate) shader: bool,
    /// The half-texel image a float descriptor's
    /// conversion writes can attach and filter linearly;
    /// without it that spelling keeps the CPU
    /// reconstruction, which now preserves the lanes too.
    pub(crate) float_shader: bool,
    pub(crate) byte: bool,
    /// The one- and two-lane byte images (R8/RG8 in
    /// UNORM and SNORM) can sample, filter linearly
    /// and take transfers; judged apart from `byte`
    /// so a device missing one keeps the four-lane
    /// byte view whole.
    pub(crate) byte_lane: bool,
    /// The signed 16-bit lane images (R16/RG16/RGBA16
    /// SNORM) can sample, filter linearly and take
    /// transfers; judged apart from `byte_lane` and
    /// from the float lanes, so a device missing one
    /// family keeps the rest whole.
    pub(crate) byte_word_snorm: bool,
    /// The float 16-bit lane images (R16/RG16/RGBA16
    /// SFLOAT) likewise.
    pub(crate) byte_word_float: bool,
    /// The single-float word image (R32 SFLOAT) can
    /// sample, filter linearly and take transfers
    /// both ways - the cube replication copies layer
    /// 0 over the rest; linear filtering of 32-bit
    /// float is no device's debt, so it is judged
    /// apart from the word lanes, and a device
    /// missing it keeps the F32 reconstruction and
    /// the rest whole.
    pub(crate) byte_float32: bool,
    /// The guest decode pass can attach and sample
    /// its byte and half images, sample the gamma
    /// sRGB view, and bind the scratch as a fragment
    /// storage buffer; judged apart from `byte`, so
    /// a device missing it keeps the reconstruction
    /// for the spellings no image format spells.
    pub(crate) byte_decode: bool,
    /// The storage range one decode binding may name:
    /// a descriptor byte space past it keeps the CPU
    /// reconstruction whole.
    pub(crate) byte_decode_range: u64,
    /// A non-identity writer in a composite encodes
    /// its guest bytes into the scratch in a compute
    /// dispatch: the byte and half source images can
    /// sample, and a compute stage can bind the
    /// scratch as storage under the encode's push
    /// constants. Judged apart from `byte`, so a
    /// device missing it keeps the CPU overlay for
    /// composites alone and the identity byte view
    /// whole.
    pub(crate) byte_encode: bool,
    /// A NaN-capable float writer encodes from its raw
    /// half bits: the integer view of the half image
    /// can sample, and the half image can be created
    /// mutable-format under every usage its creation
    /// may carry, input attachment included. Judged
    /// apart from `byte_encode`, so a device missing
    /// it keeps the CPU overlay for those writers
    /// alone and every other encode whole.
    pub(crate) byte_encode_raw: bool,
    /// A NaN-capable float target seeds through the
    /// integer view of its half attachment: that view's
    /// format can attach, and the half image can be
    /// created mutable-format under every usage its
    /// creation may carry, input attachment included.
    /// Judged apart from `byte_encode_raw`, so a device
    /// missing it keeps the CPU seed for those targets
    /// alone and every other seed whole.
    pub(crate) raw_seed: bool,
    /// The converted image's format can generate its
    /// mip chain by blitting each level down from the
    /// one below, judged per format a chain conversion
    /// may write: the byte image, its gamma sRGB form
    /// and the half image. A descriptor declaring a
    /// chain over a format the device cannot blit
    /// keeps the CPU reconstruction, whose upload
    /// builds the chain on the CPU instead.
    pub(crate) mip_unorm: bool,
    pub(crate) mip_srgb: bool,
    pub(crate) mip_half: bool,
}

pub(crate) fn convert_support(device: &Device) -> ConvertSupport {
    let features = |format| device.format_features(format);
    let sampled_linear =
        vk::FormatFeatureFlags::SAMPLED_IMAGE | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR;
    let unorm = features(vk::Format::R8G8B8A8_UNORM);
    let srgb = features(vk::Format::R8G8B8A8_SRGB);
    ConvertSupport {
        float_shader: features(vk::Format::R16G16B16A16_SFLOAT)
            .contains(sampled_linear | vk::FormatFeatureFlags::COLOR_ATTACHMENT),
        shader: features(vk::Format::R16G16B16A16_SFLOAT)
            .contains(vk::FormatFeatureFlags::SAMPLED_IMAGE)
            && unorm.contains(sampled_linear | vk::FormatFeatureFlags::COLOR_ATTACHMENT)
            && srgb.contains(sampled_linear)
            && device
                .image_format_properties(
                    vk::Format::R8G8B8A8_UNORM,
                    vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::COLOR_ATTACHMENT,
                    vk::ImageCreateFlags::MUTABLE_FORMAT,
                )
                .is_some(),
        byte: unorm.contains(sampled_linear | vk::FormatFeatureFlags::TRANSFER_DST)
            && srgb.contains(sampled_linear | vk::FormatFeatureFlags::TRANSFER_DST)
            && features(vk::Format::R8G8B8A8_SNORM)
                .contains(sampled_linear | vk::FormatFeatureFlags::TRANSFER_DST)
            && [
                vk::Format::R32G32_UINT,
                vk::Format::R8G8B8A8_UNORM,
                vk::Format::R8G8B8A8_SRGB,
            ]
            .iter()
            .all(|format| features(*format).contains(vk::FormatFeatureFlags::TRANSFER_SRC)),
        byte_lane: [
            vk::Format::R8_UNORM,
            vk::Format::R8_SNORM,
            vk::Format::R8G8_UNORM,
            vk::Format::R8G8_SNORM,
        ]
        .iter()
        .all(|format| {
            features(*format).contains(sampled_linear | vk::FormatFeatureFlags::TRANSFER_DST)
        }),
        byte_word_snorm: [
            vk::Format::R16_SNORM,
            vk::Format::R16G16_SNORM,
            vk::Format::R16G16B16A16_SNORM,
        ]
        .iter()
        .all(|format| {
            features(*format).contains(sampled_linear | vk::FormatFeatureFlags::TRANSFER_DST)
        }),
        byte_word_float: [
            vk::Format::R16_SFLOAT,
            vk::Format::R16G16_SFLOAT,
            vk::Format::R16G16B16A16_SFLOAT,
        ]
        .iter()
        .all(|format| {
            features(*format).contains(sampled_linear | vk::FormatFeatureFlags::TRANSFER_DST)
        }),
        byte_float32: features(vk::Format::R32_SFLOAT).contains(
            sampled_linear
                | vk::FormatFeatureFlags::TRANSFER_DST
                | vk::FormatFeatureFlags::TRANSFER_SRC,
        ),
        byte_decode: unorm.contains(sampled_linear | vk::FormatFeatureFlags::COLOR_ATTACHMENT)
            && srgb.contains(sampled_linear)
            && features(vk::Format::R16G16B16A16_SFLOAT)
                .contains(sampled_linear | vk::FormatFeatureFlags::COLOR_ATTACHMENT)
            && device
                .image_format_properties(
                    vk::Format::R8G8B8A8_UNORM,
                    vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::COLOR_ATTACHMENT,
                    vk::ImageCreateFlags::MUTABLE_FORMAT,
                )
                .is_some()
            && device.limits().max_per_stage_descriptor_storage_buffers >= 1
            && device.limits().max_push_constants_size >= 16,
        byte_decode_range: u64::from(device.limits().max_storage_buffer_range),
        byte_encode: unorm.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE)
            && features(vk::Format::R16G16B16A16_SFLOAT)
                .contains(vk::FormatFeatureFlags::SAMPLED_IMAGE)
            && device.limits().max_per_stage_descriptor_storage_buffers >= 1
            && device.limits().max_push_constants_size >= 24,
        // The usage judged is the usage created: a
        // retained float image may also carry input
        // attachment for destination reads, so the
        // mutable-format spelling is asked with it -
        // a device that cannot carry the whole usage
        // keeps the CPU overlay whole, never a creation
        // the judgement did not cover.
        byte_encode_raw: features(vk::Format::R32G32_UINT)
            .contains(vk::FormatFeatureFlags::SAMPLED_IMAGE)
            && device
                .image_format_properties(
                    vk::Format::R16G16B16A16_SFLOAT,
                    vk::ImageUsageFlags::SAMPLED
                        | vk::ImageUsageFlags::COLOR_ATTACHMENT
                        | vk::ImageUsageFlags::INPUT_ATTACHMENT
                        | vk::ImageUsageFlags::TRANSFER_SRC
                        | vk::ImageUsageFlags::TRANSFER_DST,
                    vk::ImageCreateFlags::MUTABLE_FORMAT,
                )
                .is_some(),
        // The seed attachment is created under the
        // same whole usage - retained or pooled, input
        // attachment included - so the mutable-format
        // spelling is asked with it, and the integer
        // view the raw decode writes through must
        // attach: a device that cannot carry either
        // keeps the CPU seed whole.
        raw_seed: features(vk::Format::R16G16B16A16_UINT)
            .contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT)
            && device
                .image_format_properties(
                    vk::Format::R16G16B16A16_SFLOAT,
                    vk::ImageUsageFlags::SAMPLED
                        | vk::ImageUsageFlags::COLOR_ATTACHMENT
                        | vk::ImageUsageFlags::INPUT_ATTACHMENT
                        | vk::ImageUsageFlags::TRANSFER_SRC
                        | vk::ImageUsageFlags::TRANSFER_DST,
                    vk::ImageCreateFlags::MUTABLE_FORMAT,
                )
                .is_some(),
        // Generation blits beside the conversion's own
        // usage, so the whole spelling is judged here:
        // a device that cannot carry it keeps the CPU
        // reconstruction, never a planner refusal the
        // upload would not have made.
        mip_unorm: mip_generation_supported(unorm)
            && device
                .image_format_properties(
                    vk::Format::R8G8B8A8_UNORM,
                    vk::ImageUsageFlags::SAMPLED
                        | vk::ImageUsageFlags::COLOR_ATTACHMENT
                        | vk::ImageUsageFlags::TRANSFER_SRC
                        | vk::ImageUsageFlags::TRANSFER_DST,
                    vk::ImageCreateFlags::MUTABLE_FORMAT,
                )
                .is_some(),
        mip_srgb: mip_generation_supported(srgb)
            && device
                .image_format_properties(
                    vk::Format::R8G8B8A8_SRGB,
                    vk::ImageUsageFlags::SAMPLED
                        | vk::ImageUsageFlags::COLOR_ATTACHMENT
                        | vk::ImageUsageFlags::TRANSFER_SRC
                        | vk::ImageUsageFlags::TRANSFER_DST,
                    vk::ImageCreateFlags::empty(),
                )
                .is_some(),
        mip_half: mip_generation_supported(features(vk::Format::R16G16B16A16_SFLOAT))
            && device
                .image_format_properties(
                    vk::Format::R16G16B16A16_SFLOAT,
                    vk::ImageUsageFlags::SAMPLED
                        | vk::ImageUsageFlags::COLOR_ATTACHMENT
                        | vk::ImageUsageFlags::TRANSFER_SRC
                        | vk::ImageUsageFlags::TRANSFER_DST,
                    vk::ImageCreateFlags::empty(),
                )
                .is_some(),
    }
}

/// The image format a conversion for `spec` writes and
/// the sampler reads: half texels where the descriptor
/// is float, the byte image otherwise.
pub(crate) fn convert_format(spec: ColourConvertSpec) -> vk::Format {
    if descriptor_is_wide(spec.descriptor_base) || spec.float_output {
        vk::Format::R16G16B16A16_SFLOAT
    } else {
        vk::Format::R8G8B8A8_UNORM
    }
}

/// The image format a guest decode writes: half texels
/// where the descriptor's lanes are float, the byte
/// image otherwise - the reconstruction's own upload
/// spelling, gamma through its sRGB view - and the
/// integer spelling of the half texels where a
/// NaN-capable float seed writes their bits whole.
pub(crate) fn guest_decode_format(spec: GuestDecodeSpec) -> vk::Format {
    if spec.raw_texels {
        vk::Format::R16G16B16A16_UINT
    } else if spec.float_output() {
        vk::Format::R16G16B16A16_SFLOAT
    } else {
        vk::Format::R8G8B8A8_UNORM
    }
}
