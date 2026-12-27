//! Planning one direct retained-surface binding. Recorded split of `scene.rs` (the restructure's sample sub-plan slice, `docs/vulkan-restructure.md`, gate 3).

use super::Device;
use super::refusal::IneligibleReason;
use super::refusal::note_texture_refusal;
use super::scene_convert_bind::own_surface_sample_refused;
use super::scene_convert_chain::linear_proof_holds;
use super::scene_draw_gate::linear_filter_supported;
use super::scene_gates::PlanResult;
use super::scene_plan_scene::PlannedScene;
use super::scene_plan_shape::target_bytes;
use super::scene_plan_surface::ColourRef;
use super::scene_plan_surface::alpha_not_stored;
use super::scene_plan_texture::DirectDedupKey;
use super::scene_plan_texture::PlannedTexture;
use super::scene_plan_texture::TextureDedup;
use super::scene_texture_host::TexturePlanHost;
use super::scene_texture_shape::texture_filter_linear;
use super::scene_texture_shape::texture_format_usable;
use super::translate::ColourKind;
use super::translate::address_mode;
use ash::vk;
use ash::vk::Handle as _;
use vitars_platform::gpu::GxmTexture;
use vitars_platform::gpu::RttTarget;

#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_direct_texture(
    _host: &mut impl TexturePlanHost,
    device: &Device,
    target: &RttTarget,
    texture: &GxmTexture,
    colour: &ColourRef,
    cube_sampler: bool,
    keep_earlier: bool,
    planned: &mut PlannedScene,
    dedup: &mut TextureDedup,
) -> PlanResult<usize> {
    // A retained colour image this binding names exactly
    // binds whole: no reconstruction, staging or upload.
    // The checks an upload of the same texels would face
    // - sampler spelling, format filtering, image extent,
    // sampling the scene's own target - still refuse
    // whole, so eligibility does not move.
    let colour = *colour;
    // A raw64 surface binds through the reinterpretation
    // view its descriptor spells; every other kind
    // through its own view.
    let (sample_view, sample_format) = if colour.kind == ColourKind::Raw64 {
        match texture.base_format {
            0x1b => (colour.sample_views[0], vk::Format::R16G16B16A16_SFLOAT),
            0x1e => (colour.sample_views[1], vk::Format::R32G32_SFLOAT),
            _ => (vk::ImageView::null(), colour.kind.format()),
        }
    } else if colour.kind == ColourKind::Srgb8 && !texture.gamma {
        (colour.present_view, vk::Format::R8G8B8A8_UNORM)
    } else if colour.kind == ColourKind::Unorm8 && texture.gamma {
        (colour.sample_views[0], vk::Format::R8G8B8A8_SRGB)
    } else if colour.kind == ColourKind::Float16 && alpha_not_stored(colour.guest_format) {
        // The guest format stores no alpha: the
        // alpha-one view spells the lane it reads.
        (colour.sample_views[0], vk::Format::R16G16B16A16_SFLOAT)
    } else {
        (colour.view, colour.kind.format())
    };
    let target_bytes = target_bytes(target);
    let linear =
        texture_filter_linear(texture, 1) && linear_filter_supported(device, sample_format);
    // The per-binding checks run before the dedup:
    // a repeat binding spells its own sampler state
    // and address, and either can refuse where the
    // first binding passed. The device proofs below
    // name only the image, view and format the dedup
    // keys on, so a hit has already passed them.
    let refused = || {
        note_texture_refusal(format!(
            "direct retained sample cube {cube_sampler} addr {:#x} {}x{} target {:#x} sample_format {sample_format:?} view_null {}",
            texture.data_addr,
            texture.width,
            texture.height,
            target.data_addr,
            sample_view == vk::ImageView::null()
        ));
        IneligibleReason::Texture
    };
    if cube_sampler
        || sample_view == vk::ImageView::null()
        || (!keep_earlier && own_surface_sample_refused(texture, target.data_addr, target_bytes))
        || address_mode(texture.addr_mode_u).is_none()
        || address_mode(texture.addr_mode_v).is_none()
    {
        return Err(refused().into());
    }
    let dedup_key = DirectDedupKey {
        format: sample_format.as_raw(),
        image: colour.image.as_raw(),
        view: sample_view.as_raw(),
    };
    if let Some(&index) = dedup.direct.get(&dedup_key) {
        if !linear_proof_holds(device, &mut planned.textures[index], sample_format, linear) {
            return Err(refused().into());
        }
        return Ok(index);
    }
    if !texture_format_usable(device.format_features(sample_format), linear)
        || !device
            .image_format_properties(
                sample_format,
                vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
                if colour.kind != ColourKind::Float16 {
                    vk::ImageCreateFlags::MUTABLE_FORMAT
                } else {
                    vk::ImageCreateFlags::empty()
                },
            )
            .is_some_and(|properties| {
                colour.width <= properties.max_extent.width
                    && colour.height <= properties.max_extent.height
            })
    {
        return Err(refused().into());
    }
    let index = planned.textures.len();
    planned.textures.push(PlannedTexture {
        width: colour.width,
        height: colour.height,
        levels: 1,
        layers: 1,
        cube: false,
        format: sample_format,
        source_len: 0,
        source_id: None,
        copies: Vec::new(),
        depth_sample: None,
        colour_sample: None,
        cache_key: None,
        cached: Some((colour.image, sample_view)),
        direct: true,
        linear_proven: linear,
        upload_bytes: 0,
        generate_mips: false,
    });
    dedup.direct.entry(dedup_key).or_insert(index);
    Ok(index)
}
