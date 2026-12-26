//! Guest GXM state the old renderer judges with the translation
//! tables beside it. The pure tables themselves live in
//! `crate::vulkan::translate` (the restructure's first file) and
//! are re-exported here, so every old call site spells state
//! through the new module unchanged; what stays is the judgement
//! entangled with old-renderer types.

use super::*;

pub(super) use crate::vulkan::translate::{
    FRONT_FACE, POLYGON_MODE, address_mode, alpha_single_write_mask, blend_component,
    choose_gxm_depth_format, colour_format, colour_write_mask, compare_op,
    cull_flags, depth_aspect, depth_test_needed, dest_blend_factor, guest_blend_equations_used,
    guest_blend_state_spellable, has_stencil, primitive_has_faces, primitive_index_multiple,
    primitive_topology, sampler_filter, sampler_mipmap_mode, sample_flags, stencil_face,
    stencil_is_default, target_sample_count,
};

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

/// Whether the pipeline's blend unit does any work:
/// a dual-source lowering blends `G + dst * F`, a
/// recovered dest blend blends unless both its terms
/// are replace, and a guest equation blends unless it
/// is NONE or, on a target whose destination is
/// finite, ADD or SUBTRACT one/zero spelling replace.
/// Raw64 words never blend. Where nothing blends the
/// pipeline disables the unit whole instead of
/// reading the destination tile back through it for
/// an identity equation, as most opaque draws ask.
#[allow(clippy::too_many_arguments)]
pub(super) fn guest_blend_needed(
    blend_state: [u8; 7],
    fragment_enabled: bool,
    colour: ColourKind,
    alpha_single: bool,
    dual_source: bool,
    dest_blend: Option<vitars_shader::module::DestBlend>,
) -> bool {
    if colour == ColourKind::Raw64 {
        return false;
    }
    let written = if alpha_single {
        alpha_single_write_mask(blend_state[0], fragment_enabled)
    } else {
        colour_write_mask(blend_state[0], fragment_enabled)
    };
    if written.is_empty() {
        return false;
    }
    if dual_source {
        return true;
    }
    if let Some(blend) = dest_blend {
        let replace = |term: vitars_shader::module::BlendTerm| {
            term.src == vitars_shader::module::BlendFactor::One
                && term.dst == vitars_shader::module::BlendFactor::Zero
        };
        return !(replace(blend.color) && replace(blend.alpha));
    }
    let (colour_used, alpha_used) = guest_blend_equations_used(
        blend_state[0],
        fragment_enabled,
        false,
        alpha_single,
        false,
        false,
    );
    let equation_needed = |used: bool, func: u8, src: u8, dst: u8, alpha: bool| {
        if !used || func == 0 {
            return false;
        }
        // A saturate factor's alpha component is one,
        // so the alpha equation's replace spelling
        // names it as source one.
        let src = if alpha && matches!(src, 10 | 11) { 1 } else { src };
        !(colour != ColourKind::Float16 && matches!(func, 1 | 2) && src == 1 && dst == 0)
    };
    equation_needed(
        colour_used,
        blend_state[1],
        blend_state[3],
        blend_state[4],
        false,
    ) || equation_needed(
        alpha_used,
        blend_state[2],
        blend_state[5],
        blend_state[6],
        true,
    )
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
