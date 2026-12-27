//! Guest GXM state the old renderer judges with the translation
//! tables beside it. The pure tables themselves live in
//! `crate::vulkan::translate` (the restructure's first file) and
//! are re-exported here, so every old call site spells state
//! through the new module unchanged; what stays is the judgement
//! entangled with old-renderer types.

use super::*;

pub(super) use crate::vulkan::translate::{
    ColourKind, address_mode, alpha_single_write_mask, choose_gxm_depth_format, colour_write_mask,
    cull_flags, depth_aspect, depth_test_needed, guest_blend_state_spellable, has_stencil,
    packed_attr_bytes, packed_stride_of, primitive_has_faces, primitive_index_multiple,
    primitive_topology, sampler_filter, sampler_mipmap_mode, sample_flags, stencil_is_default,
    target_sample_count,
};

#[cfg(test)]
pub(super) use crate::vulkan::translate::{blend_component, compare_op, guest_blend_needed};

/// Whether a draw's fragment body can be elided whole:
/// its colour cannot land (a depth-only pass, a zero
/// write mask, or the fragment program disabled) and
/// the body has no other effect. The effects a linked
/// fragment can carry beside its colour are a kill
/// (`discard`), its own depth write (`frag_depth`) and
/// a store through a guest window (`gxp_store_word`
/// over `gxp_fst`); each spelling is the linker's own,
/// and a marker appearing anywhere in the module keeps
/// the body, so a false reading only ever costs the
/// elision. A destination read is pure: where the
/// colour lands nowhere it names nothing, which is
/// what lets a depth-only destination reader draw
/// instead of refusing the scene whole.
pub(super) fn fragment_elided(
    depth_only: bool,
    alpha_single: bool,
    mask: u8,
    fragment_enabled: bool,
    wgsl: &str,
) -> bool {
    let written = if alpha_single {
        alpha_single_write_mask(mask, fragment_enabled)
    } else {
        colour_write_mask(mask, fragment_enabled)
    };
    (depth_only || written.is_empty())
        && !wgsl.contains("discard")
        && !wgsl.contains("frag_depth")
        && !wgsl.contains("gxp_store_word")
        && !wgsl.contains("gxp_fst")
}

/// The cull mode a draw actually rasterises under, as
/// the software rasteriser spells it: only an MVP-space
/// draw has a meaningful facing, so only it culls. A
/// fullscreen or 2D draw's winding is
/// submission-defined, and the sticky guest mode a
/// geometry pass left set must not cull the quad a
/// post pass draws with it.
pub(super) fn effective_cull_mode(space: &DrawSpace, mode: u32) -> u32 {
    if matches!(space, DrawSpace::Mvp(_)) {
        mode
    } else {
        0
    }
}

/// Whole-surface depth-stencil copy regions: one per aspect,
/// because a copy region names a single aspect even when the
/// format carries both.
pub(super) fn depth_copy_regions(
    format: vk::Format,
    width: u32,
    height: u32,
) -> Vec<vk::ImageCopy> {
    let mut aspects = vec![vk::ImageAspectFlags::DEPTH];
    if has_stencil(format) {
        aspects.push(vk::ImageAspectFlags::STENCIL);
    }
    aspects
        .into_iter()
        .map(|aspect| {
            let layers = vk::ImageSubresourceLayers {
                aspect_mask: aspect,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            };
            vk::ImageCopy::default()
                .src_subresource(layers)
                .dst_subresource(layers)
                .extent(vk::Extent3D {
                    width,
                    height,
                    depth: 1,
                })
        })
        .collect()
}
