//! The descriptor spelling a target itself as a texture,
//! for seeding and sampling it under its own format.

use vitars_platform::gpu::{GxmTexture, RttTarget, TexelSeam, Texels};

use super::msaa_raw::stored_extent;
use super::seed_plan::note_descriptor_derived;

/// The descriptor spelling `target` itself as a texture:
/// its address and extent, its guest pitch, and the base
/// format and swizzle its colour format maps to. `None`
/// where that mapping is not established or the pitch
/// does not spell: a seed read through an inexact mapping
/// would load the wrong channels, so it refuses instead.
pub(super) fn target_descriptor(target: &RttTarget) -> Option<GxmTexture> {
    note_descriptor_derived();
    let guest_bpp = crate::gpu_state::gxm_color_bytes_per_pixel(target.format)?;
    // The guest pitch, as the surface geometry spells
    // it: a stride under the width still lays its rows
    // a tight row apart.
    let (stored_width, stored_height) = stored_extent(target);
    let row_bytes = target.stride_px.max(stored_width).checked_mul(guest_bpp)?;
    let (tex_format, exact) =
        vitars_platform::gpu::color_format_to_texture_format(target.format);
    if !exact {
        return None;
    }
    let base_format = (tex_format >> 24) & 0xff;
    Some(GxmTexture {
        key: 0,
        data_addr: target.data_addr,
        width: stored_width,
        height: stored_height,
        faces: 1,
        rgba: Texels::ready(Vec::new()),
        texel: match base_format {
            0x1b => TexelSeam::Rgba16Float,
            0x1e => TexelSeam::Rg32Float,
            _ => TexelSeam::Rgba8,
        },
        base_format,
        swizzle: ((tex_format >> 12) & 0x7) << 12,
        guest_bytes_unwritten: false,
        row_bytes,
        min_filter_linear: false,
        mag_filter_linear: false,
        addr_mode_u: 2,
        addr_mode_v: 2,
        lod_min: 0,
        gamma: target.gamma,
        levels: 1,
        mip_filter: 0,
        compressed: None,
        raw: None,
        planar_yuv: None,
        guest_mips: None,
    })
}
