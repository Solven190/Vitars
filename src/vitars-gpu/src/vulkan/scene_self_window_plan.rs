//! The self-window head of texture planning: a window of
//! this pass's own target, judged before any other answer.
//!
//! Recorded split of `scene.rs` (the restructure's
//! record-sequencing and sampled-surface slice,
//! `docs/vulkan-restructure.md`, gate 3).

use super::device::Device;
use super::refusal::IneligibleReason;
use super::refusal::note_texture_refusal;
use super::scene_convert_bind::own_surface_sample_refused;
use super::scene_draw_loop::DrawnRects;
use super::scene_gates::PlanResult;
use super::scene_plan_scene::PlannedScene;
use super::scene_plan_shape::target_bytes;
use super::scene_plan_surface::SampleBind;
use super::scene_plan_surface::SelfWindowSource;
use super::scene_plan_texture::TextureDedup;
use super::scene_retained_targets::retained_key;
use super::scene_self_window::SelfDecision;
use super::scene_self_window::judge_self_window;
use super::scene_self_window::plan_self_window;
use super::scene_texture_host::TexturePlanHost;
use super::scene_texture_shape::texture_guest_bytes;
use ash::vk;
use vitars_platform::gpu::GxmDraw;
use vitars_platform::gpu::GxmTexture;
use vitars_platform::gpu::RttTarget;

/// The planned index a self window answers, or `None`
/// where planning falls through past it, with
/// `keep_earlier` set where an earlier answer stands.
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_texture_self_window(
    host: &mut impl TexturePlanHost,
    device: &Device,
    target: &RttTarget,
    texture: &GxmTexture,
    cube_sampler: bool,
    limits: &vk::PhysicalDeviceLimits,
    planned: &mut PlannedScene,
    dedup: &mut TextureDedup,
    direct: Option<&SampleBind>,
    drawn: &DrawnRects,
    reader: &GxmDraw,
    keep_earlier: &mut bool,
) -> PlanResult<Option<usize>> {
    // A window of this pass's own target: converting
    // the attachment wins where the pass wrote the
    // window or reads it under its own pixels, an
    // earlier answer stands where it did neither, and
    // the attachment as found answers where nothing
    // earlier does. A shape no exact window spells
    // falls through to the planning below.
    if own_surface_sample_refused(texture, target.data_addr, target_bytes(target)) {
        match judge_self_window(
            texture,
            target,
            planned.samples,
            planned.colour,
            cube_sampler,
            drawn,
            reader,
            direct.is_some(),
        ) {
            Some((spec, SelfDecision::Convert(source))) => {
                // The single-scene path supplies no
                // earlier answer: a retained surface
                // other than this target's own claiming
                // the unwritten window still refuses,
                // where the chain's substitution would
                // have answered or left it to convert.
                if direct.is_none()
                    && source == SelfWindowSource::Start
                    && texture.guest_bytes_unwritten
                    && host.retained_overlaps_except(
                        texture.data_addr,
                        texture_guest_bytes(texture),
                        &retained_key(target),
                    )
                {
                    note_texture_refusal(format!(
                        "self-window retained claim addr {:#x} {}x{}",
                        texture.data_addr, texture.width, texture.height
                    ));
                    return Err(IneligibleReason::Texture.into());
                }
                return plan_self_window(
                    host, device, texture, spec, source, limits, planned, dedup,
                )
                .map(Some);
            }
            Some((_, SelfDecision::KeepEarlier)) => *keep_earlier = true,
            None => {
                // Substitution judges without the cube
                // state: a cube sampler over a window
                // the own attachment wins has no exact
                // conversion, and the earlier marker it
                // left is not an answer. Refuse whole
                // rather than bind stale guest bytes.
                if cube_sampler
                    && matches!(
                        judge_self_window(
                            texture,
                            target,
                            planned.samples,
                            planned.colour,
                            false,
                            drawn,
                            reader,
                            direct.is_some(),
                        ),
                        Some((_, SelfDecision::Convert(_)))
                    )
                {
                    note_texture_refusal(format!(
                        "cube self-window addr {:#x} {}x{} target {:#x}",
                        texture.data_addr, texture.width, texture.height, target.data_addr
                    ));
                    return Err(IneligibleReason::Texture.into());
                }
                // Substitution already judged the own
                // attachment does not win and answered
                // on the CPU, destroying the window
                // geometry: its answer stands.
                *keep_earlier = matches!(direct, Some(&SampleBind::Earlier));
            }
        }
    }
    Ok(None)
}
