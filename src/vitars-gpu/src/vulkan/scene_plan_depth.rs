//! Scene planning depth: the depth attachment format
//! a scene plans against and whether a retained depth
//! surface may carry sampled usage. Recorded split of
//! `scene.rs` (the restructure's plan_scene sequencing
//! slice, `docs/vulkan-restructure.md`, gate 3); the
//! old renderer calls everything here through its
//! imports, so format choice, stencil need and the
//! sampled-count judgement are exactly what they were
//! before the move. Planning a depth plane sample
//! against its retained surface stays in the old tree
//! with the conversion pipelines it builds.

use ash::vk;
use vitars_platform::gpu::{RenderScene, RttTarget};

use super::Device;
use super::scene_plan_shape::draw_rasterises_in;
use super::translate::{choose_gxm_depth_format, sample_flags, stencil_is_default};

/// Whether a retained depth surface may carry sampled
/// usage at `samples`: the format samples, and sampled
/// usage itself carries the count. A format sampling
/// only single-sample must not gain sampled usage on a
/// multisampled image, however it attaches.
pub(crate) fn depth_sampleable(device: &Device, format: vk::Format, samples: u32) -> bool {
    sampled_counts_carry(
        device
            .format_features(format)
            .contains(vk::FormatFeatureFlags::SAMPLED_IMAGE),
        device.image_sample_counts(
            format,
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
                | vk::ImageUsageFlags::TRANSFER_SRC
                | vk::ImageUsageFlags::TRANSFER_DST
                | vk::ImageUsageFlags::SAMPLED,
        ),
        samples,
    )
}

/// The count judgement behind [`depth_sampleable`].
pub(crate) fn sampled_counts_carry(
    sampled_feature: bool,
    counts: Option<vk::SampleCountFlags>,
    samples: u32,
) -> bool {
    sampled_feature
        && (samples == 1 || counts.is_some_and(|counts| counts.contains(sample_flags(samples))))
}

/// The scene's depth attachment format and whether
/// anything in it can touch a stencil plane: a named
/// stencil surface, a draw whose stencil state is not
/// the guest default (a draw without a program refuses
/// whole later, and keeps the stencil spelling it
/// refused under), a depth hand-off whose retained
/// surface a later load or sample may name either
/// plane of, or a surface retained for a later sample.
/// The hand-off's presence is `depth_intent`'s own
/// judgement, which the format choice feeds only
/// through the retained key. Where no stencil stands,
/// the attachment is float depth alone (see
/// `choose_gxm_depth_format`): the stencil plane of
/// the eight-byte texel was cleared, loaded and stored
/// for no reader, every pass. The format must attach
/// at the scene's sample count as well as at all: a
/// multisampled pass whose preferred format stops at
/// one sample takes the next format that carries the
/// count, and a device with none answers `None` so
/// the caller refuses the multisampling by name
/// rather than rasterising single-sample under a
/// multisampled target.
pub(crate) fn scene_depth_format(
    device: &Device,
    scene: &RenderScene,
    target: &RttTarget,
    retain_depth_sample: bool,
    samples: u32,
) -> Option<(vk::Format, bool)> {
    let stencil_needed = scene.stencil_addr != 0
        || retain_depth_sample
        || (crate::gpu_state::zls_on()
            && scene.depth_addr != 0
            && !scene.draws.is_empty()
            && scene.zls_control & 0x6 != 0)
        || scene
            .draws
            .iter()
            .filter(|draw| draw_rasterises_in(draw, target.width, target.height))
            .any(|draw| {
                draw.gxp
                    .as_ref()
                    .is_none_or(|gxp| !stencil_is_default(&gxp.stencil, gxp.two_sided))
            });
    let depth_candidates = [
        vk::Format::D32_SFLOAT_S8_UINT,
        vk::Format::D24_UNORM_S8_UINT,
        vk::Format::D32_SFLOAT,
        vk::Format::D16_UNORM,
    ];
    let depth_format = choose_gxm_depth_format(
        &depth_candidates.map(|format| {
            let features = if samples == 1
                || device
                    .image_sample_counts(format, vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)
                    .is_some_and(|counts| counts.contains(sample_flags(samples)))
            {
                device.format_features(format)
            } else {
                vk::FormatFeatureFlags::empty()
            };
            (format, features)
        }),
        stencil_needed,
    )?;
    Some((depth_format, stencil_needed))
}
