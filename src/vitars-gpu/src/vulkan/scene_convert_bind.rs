//! Binding a converted surface, and the own-surface sample refusal. Recorded split of `scene.rs` (the restructure's convert sub-plan slice, `docs/vulkan-restructure.md`, gate 3).

use super::scene_byte_view_plan::ByteViewPart;
use super::scene_byte_view_plan::byte_view_parts_judged;
use super::scene_byte_view_plan::byte_view_parts_mixed;
use super::scene_byte_view_plan::guest_decode_parts_judged;
use super::scene_byte_view_plan::guest_decode_parts_mixed;
use super::scene_byte_view_plan::guest_decode_spec;
use super::scene_convert_chain::convert_chain_levels;
use super::scene_convert_plan::convert_spec;
use super::scene_convert_support::ConvertSupport;
use super::scene_convert_support::convert_format;
use super::scene_convert_support::guest_decode_format;
use super::scene_mixed_overlay::MixedPlan;
use super::scene_overlay_cover::OverlayVerdict;
use super::scene_overlay_cover::surface_tight_intersects_descriptor;
use super::scene_plan_plane::PlanePatchGroup;
use super::scene_plan_plane::PlaneSource;
use super::scene_plan_plane::PlaneWriter;
use super::scene_plan_shape::TargetSurface;
use super::scene_plan_surface::ColourConvertSpec;
use super::scene_plan_surface::ColourRef;
use super::scene_plan_surface::ConvertBind;
use super::scene_plan_surface::GuestDecodeSpec;
use super::scene_plan_surface::GuestEncodeSpec;
use super::scene_plane_patch::plane_patch_groups;
use super::scene_seed_plan::byte_copies;
use super::scene_target_spelling::descriptor_bytes;
use super::scene_target_spelling::descriptor_is_wide;
use super::scene_texture_shape::texture_guest_bytes;
use super::surface_cache::ranges_overlap;
use super::translate::ColourKind;
use ash::vk;
use vitars_platform::gpu::GxmTexture;
use vitars_platform::gpu::TexelSeam;

/// Whether sampling this texture in its own scene refuses:
/// unwritten guest bytes name pixels only the GPU holds,
/// and the scene's colour target is written by its own
/// draws, so either would bind stale bytes. Overlap with
/// the scene's depth or stencil plane alone does not: a
/// written descriptor's decoded snapshot is the guest data
/// at bind time - a recycled G-buffer allocation now
/// serving as depth, or a plane guest writeback filled -
/// and the upload carries that snapshot while the depth
/// attachment is a separate image.
pub(crate) fn own_surface_sample_refused(
    texture: &GxmTexture,
    target_addr: u32,
    target_bytes: u64,
) -> bool {
    // Unwritten bytes alone do not refuse: a placeholder or
    // not-yet-streamed texture's decoded snapshot is guest
    // truth, and any surface that could claim the range was
    // substituted or checked before planning. Only sampling
    // the scene's own colour target binds stale bytes.
    ranges_overlap(
        texture.data_addr,
        texture_guest_bytes(texture),
        target_addr,
        target_bytes,
    )
}

/// The GPU conversion answering `texture` over `surfaces`
/// in pass order, where one spells it exactly: the one
/// surface whose tight rows the descriptor wholly names
/// through the conversion shader, or a byte view of
/// the surfaces under it through copies and guest
/// encodes. `gpus` aligns with `surfaces` and
/// `claiming` is the latest surface whose priced range
/// overlaps the descriptor; a part with no GPU image,
/// a device that cannot carry the conversion, a
/// declared mip chain the candidate's image cannot
/// generate as the upload generated it, or a pipeline
/// the cache cannot build - the probes here, where the
/// CPU overlay can still answer - leaves the overlay
/// to it. Each candidate is judged against the chain
/// on its own image format, so a spelling whose image
/// cannot carry the chain falls through to the next.
/// Coverage answers from `verdict`, the judgement's
/// carried overlay verdict, so the exact overlay
/// behind a conversion that fell through spells
/// nothing the byte or decode parts already spelled.
pub(crate) fn convert_bind(
    texture: &GxmTexture,
    surfaces: &[TargetSurface],
    gpus: &[Option<ColourRef>],
    claiming: Option<usize>,
    support: ConvertSupport,
    verdict: &mut OverlayVerdict,
    convert_ready: &mut dyn FnMut(ColourConvertSpec) -> bool,
    decode_ready: &mut dyn FnMut(GuestDecodeSpec) -> bool,
    encode_ready: &mut dyn FnMut(GuestEncodeSpec) -> bool,
) -> Option<ConvertBind> {
    if support.shader
        && (!descriptor_is_wide(texture.base_format) || support.float_shader)
        && let Some(claiming) = claiming
    {
        let attempt = |index: usize,
                       ready: &mut dyn FnMut(ColourConvertSpec) -> bool|
         -> Option<ConvertBind> {
            let gpu = gpus[index]?;
            // An sRGB surface converts from its UNORM view,
            // so the shader recovers the raw bytes the
            // readback held; without that view the overlay
            // answers.
            if !gpu.sampleable
                || (gpu.kind == ColourKind::Srgb8 && gpu.present_view == vk::ImageView::null())
            {
                return None;
            }
            let spec = convert_spec(texture, &surfaces[index])?;
            // A byte-mapped conversion replays one
            // surface's byte space and zeroes its padding:
            // another surface whose tight rows the
            // descriptor touches may have written bytes
            // in that drift, which only the composite
            // overlay spells.
            if spec.byte_map != [0; 4]
                && surfaces.iter().enumerate().any(|(other, surface)| {
                    other != index && surface_tight_intersects_descriptor(texture, surface)
                })
            {
                return None;
            }
            ready(spec).then_some(ConvertBind::Shader { spec, source: gpu })
        };
        // The claiming surface first: where it converts,
        // its tight rows cover the descriptor whole and no
        // later surface overlaps it, so it is the writer.
        if let Some(bind) = attempt(claiming, convert_ready)
            && chain_honoured(texture, &bind, support)
        {
            return Some(bind);
        }
        // Otherwise the writer is the latest surface whose
        // tight rows the descriptor actually touches - a
        // neighbouring surface may claim the priced range
        // through its padding alone. Only that surface may
        // convert: an earlier one would ignore the bytes
        // it overwrote, and a composite no one surface
        // covers keeps the overlay.
        if let Some(writer) = (0..=claiming)
            .rev()
            .find(|&index| surface_tight_intersects_descriptor(texture, &surfaces[index]))
            && writer != claiming
            && let Some(bind) = attempt(writer, convert_ready)
            && chain_honoured(texture, &bind, support)
        {
            return Some(bind);
        }
    }
    if support.byte
        && byte_view_supported(texture, support)
        && let Some(parts) = byte_view_parts_judged(texture, surfaces, verdict)
        && let Some(bind) = byte_bind(
            texture,
            gpus,
            parts,
            Vec::new(),
            None,
            support,
            encode_ready,
        )
        && chain_honoured(texture, &bind, support)
    {
        return Some(bind);
    }
    // No image format spells the descriptor whole, or
    // this device cannot sample the one that does: the
    // guest decode pass replays the reconstruction's
    // decode over the same copies, probed here where
    // the CPU overlay can still answer.
    if support.byte
        && support.byte_decode
        && let Some(spec) = guest_decode_spec(texture)
        && let Some(parts) = guest_decode_parts_judged(texture, surfaces, verdict)
        && decode_range_fits(texture, &parts, support)
        && decode_ready(spec)
        && let Some(bind) = byte_bind(
            texture,
            gpus,
            parts,
            Vec::new(),
            Some(spec),
            support,
            encode_ready,
        )
        && chain_honoured(texture, &bind, support)
    {
        return Some(bind);
    }
    None
}

/// Whether `bind`'s image generates `texture`'s
/// declared mip chain as the reconstructed upload
/// generated it, or the descriptor declares none the
/// conversion owes. The image format is the
/// conversion's own: a shader conversion's attachment
/// format, a decode's likewise, and a plain byte
/// view's sampled format, which is its image whole.
fn chain_honoured(texture: &GxmTexture, bind: &ConvertBind, support: ConvertSupport) -> bool {
    let image_format = match bind {
        ConvertBind::Shader { spec, .. } => convert_format(*spec),
        ConvertBind::Byte {
            decode: Some(spec), ..
        } => guest_decode_format(*spec),
        ConvertBind::Byte { format, .. } => *format,
    };
    convert_chain_levels(texture, image_format, support).is_some()
}

/// Whether the descriptor's byte space in scratch -
/// offset, pitched rows, tight last row, and the word
/// its last byte names - fits the storage range one
/// decode binding may name and the push constants'
/// offset arithmetic.
pub(crate) fn decode_range_fits(
    texture: &GxmTexture,
    parts: &(Vec<ByteViewPart>, u32, u64, u32),
    support: ConvertSupport,
) -> bool {
    let end = parts.2 as u128
        + u128::from(texture.height.saturating_sub(1)) * u128::from(texture.row_bytes)
        + u128::from(texture.width) * u128::from(parts.3)
        + 3;
    end <= u128::from(support.byte_decode_range.min(u64::from(u32::MAX)))
}

/// Whether the device carries the image format this
/// descriptor's byte view samples through, judged at
/// substitution where the CPU overlay can still answer:
/// the narrow lane formats apart from the four-lane
/// view, so a device missing one never refuses a chain
/// the overlay would have drawn.
fn byte_view_supported(texture: &GxmTexture, support: ConvertSupport) -> bool {
    match texture.base_format {
        0x00 | 0x01 | 0x07 | 0x08 => support.byte_lane,
        0x0a | 0x10 | 0x1d => support.byte_word_snorm,
        0x0b | 0x11 | 0x1b => support.byte_word_float,
        0x12 => support.byte_float32,
        _ => true,
    }
}

/// A byte-view bind from its judged parts: each part's
/// retained image, the sample format the descriptor's
/// seam spells, and the plane patch a mixed descriptor
/// carries over the copies. A part with no GPU image
/// leaves the overlay to answer.
fn byte_bind(
    texture: &GxmTexture,
    gpus: &[Option<ColourRef>],
    (parts, components, offset, texel_bytes): (Vec<ByteViewPart>, u32, u64, u32),
    patch: Vec<PlanePatchGroup>,
    decode: Option<GuestDecodeSpec>,
    support: ConvertSupport,
    encode_ready: &mut dyn FnMut(GuestEncodeSpec) -> bool,
) -> Option<ConvertBind> {
    let copies = byte_copies(&parts, gpus, support, encode_ready)?;
    // A decode writes the reconstruction's image: half
    // texels for a float spelling, the byte image
    // sampled through its sRGB view under gamma. The
    // plain byte view samples the guest lanes' own
    // image format through its routing.
    let format = if let Some(spec) = decode {
        if spec.float_output() {
            vk::Format::R16G16B16A16_SFLOAT
        } else if texture.gamma {
            vk::Format::R8G8B8A8_SRGB
        } else {
            vk::Format::R8G8B8A8_UNORM
        }
    } else {
        match texture.base_format {
            0x00 => vk::Format::R8_UNORM,
            0x01 => vk::Format::R8_SNORM,
            0x07 => vk::Format::R8G8_UNORM,
            0x08 => vk::Format::R8G8_SNORM,
            0x0d => vk::Format::R8G8B8A8_SNORM,
            0x0a => vk::Format::R16_SNORM,
            0x0b => vk::Format::R16_SFLOAT,
            0x10 => vk::Format::R16G16_SNORM,
            0x11 => vk::Format::R16G16_SFLOAT,
            0x1d => vk::Format::R16G16B16A16_SNORM,
            0x12 => vk::Format::R32_SFLOAT,
            _ => match texture.texel {
                TexelSeam::Rgba16Float => vk::Format::R16G16B16A16_SFLOAT,
                TexelSeam::Rg32Float => vk::Format::R32G32_SFLOAT,
                _ if texture.gamma => vk::Format::R8G8B8A8_SRGB,
                _ => vk::Format::R8G8B8A8_UNORM,
            },
        }
    };
    Some(ConvertBind::Byte {
        copies,
        row_bytes: texture.row_bytes,
        components,
        offset,
        texel_bytes,
        format,
        patch,
        decode,
    })
}

/// The GPU mixed reconstruction answering `texture`
/// under a judged `plan`: the byte view of the colour
/// surfaces, patched with the plan's plane guest bytes
/// from the retained depth images `plane_source` names.
/// `None` where no byte view spells the colour part, a
/// writer's image is not held, or the patch passes its
/// bound - the CPU mixed reconstruction answers then,
/// exactly as before.
pub(crate) fn mixed_byte_bind(
    texture: &GxmTexture,
    surfaces: &[TargetSurface],
    gpus: &[Option<ColourRef>],
    plan: &MixedPlan,
    support: ConvertSupport,
    verdict: &mut OverlayVerdict,
    plane_source: &mut dyn FnMut(&PlaneWriter, bool) -> Option<PlaneSource>,
    decode_ready: &mut dyn FnMut(GuestDecodeSpec) -> bool,
    encode_ready: &mut dyn FnMut(GuestEncodeSpec) -> bool,
) -> Option<ConvertBind> {
    if !support.byte {
        return None;
    }
    let desc_tight = texture.width as usize * descriptor_bytes(texture.base_format)?;
    if desc_tight == 0 {
        return None;
    }
    // The injections' guest intervals: a segment sits in
    // one descriptor row, at its tight offset there.
    let injected: Vec<(u128, u128)> = plan
        .injections
        .iter()
        .flat_map(|injection| &injection.segments)
        .map(|&(dst, _, len)| {
            let start = texture.data_addr as u128
                + (dst / desc_tight) as u128 * texture.row_bytes as u128
                + (dst % desc_tight) as u128;
            (start, start + len as u128)
        })
        .collect();
    if byte_view_supported(texture, support)
        && let Some(parts) = byte_view_parts_mixed(texture, surfaces, &injected, verdict)
        && let Some(patch) = plane_patch_groups(texture, plan, parts.2, plane_source)
        && let Some(bind) = byte_bind(texture, gpus, parts, patch, None, support, encode_ready)
        && chain_honoured(texture, &bind, support)
    {
        return Some(bind);
    }
    // The mixed spelling no image format spells whole
    // decodes over the patched scratch the same way.
    if support.byte_decode
        && let Some(spec) = guest_decode_spec(texture)
        && let Some(parts) = guest_decode_parts_mixed(texture, surfaces, &injected, verdict)
        && decode_range_fits(texture, &parts, support)
        && decode_ready(spec)
        && let Some(patch) = plane_patch_groups(texture, plan, parts.2, plane_source)
        && let Some(bind) = byte_bind(
            texture,
            gpus,
            parts,
            patch,
            Some(spec),
            support,
            encode_ready,
        )
        && chain_honoured(texture, &bind, support)
    {
        return Some(bind);
    }
    None
}
