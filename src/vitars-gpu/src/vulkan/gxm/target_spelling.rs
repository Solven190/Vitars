//! How a sampled target is spelled: the descriptor
//! and surface tables reconstruction judges by.
//!
//! The selector, the attachment kind, the guest bytes
//! a colour pixel and a descriptor texel take, which
//! encodings and descriptor seams are established, and
//! one earlier surface in the guest byte space. Kept
//! apart from the overlay reconstruction that reads
//! them, so the gates and the painting cannot drift
//! onto different spellings.

use vitars_platform::gpu::{GxmTexture, RttTarget, TexelSeam};

use super::draw_state::ColourKind;
use super::msaa_raw::stored_extent;

pub(super) fn selector(texture: &GxmTexture) -> u32 {
    (texture.swizzle >> 12) & 0x7
}

pub(super) fn kind_of(
    addr: u32,
    width: u32,
    height: u32,
    stride_px: u32,
    format: u32,
    gamma: bool,
) -> ColourKind {
    ColourKind::of(&RttTarget {
        data_addr: addr,
        width,
        height,
        format,
        gamma,
        msaa_downscale: false,
        multisample: 0,
        stride_px,
    })
}

/// The attachment kind a surface spells, read through
/// its target spelling so no consumer rebuilds the
/// surface by hand only to ask its kind.
pub(super) fn surface_kind(surface: &TargetSurface) -> ColourKind {
    ColourKind::of(&surface_target(surface))
}

/// A surface's guest row pitch in pixels: its stride,
/// or its width where the stride names less than a row.
pub(super) fn surface_pitch_px(surface: &TargetSurface) -> u32 {
    surface.stride_px.max(surface.width)
}

/// Guest bytes a pixel of a colour format, or `None` for a
/// base with no established layout. The same table
/// `gxm_color_bytes_per_pixel` prices surfaces by; a test
/// holds the two together.
pub(super) fn guest_bytes_per_pixel(format: u32) -> Option<usize> {
    Some(match format & 0xF180_0000 {
        0x8080_0000 | 0x9080_0000 => 1, // U8, S8
        0x3000_0000 | 0x4000_0000 | 0x5000_0000 | 0x6000_0000 | 0xF000_0000 | 0x2080_0000
        | 0x4080_0000 | 0xA080_0000 | 0xB080_0000 | 0xC080_0000 => 2,
        0x1000_0000 => 3, // U8U8U8
        0x0000_0000 | 0x0080_0000 | 0x1080_0000 | 0x3080_0000 | 0x5080_0000 | 0x6080_0000
        | 0xD080_0000 | 0xE080_0000 | 0x2100_0000 | 0x3100_0000 | 0x4100_0000 => 4,
        0x0100_0000 | 0x1100_0000 => 8, // F16F16F16F16, F32F32
        _ => return None,
    })
}

/// Whether the attachment `kind` holds can be encoded into
/// `format`'s guest bytes. The kind is decided by the
/// format, so the arms that refuse are spellings the
/// renderer never builds: a raw64 format off the raw
/// attachment, a packed float off an 8-bit one is served,
/// the reverse is not.
pub(super) fn encode_supported(kind: ColourKind, format: u32) -> bool {
    let base = format & 0xF180_0000;
    match kind {
        ColourKind::Raw64 => matches!(base, 0x0100_0000 | 0x1100_0000),
        ColourKind::Float16 => matches!(
            base,
            0xF000_0000 | 0x0080_0000 | 0x1080_0000 | 0x2100_0000 | 0x3100_0000 | 0x4100_0000
        ),
        ColourKind::Unorm8 | ColourKind::Srgb8 => {
            guest_bytes_per_pixel(format).is_some() && !matches!(base, 0x0100_0000 | 0x1100_0000)
        }
    }
}

/// Guest bytes a descriptor texel of `base_format`, or
/// `None` for a block, planar, paletted or unknown format:
/// those payloads are not a byte space a texel decodes
/// from at a row pitch.
pub(super) fn descriptor_bytes(base_format: u32) -> Option<usize> {
    Some(match base_format {
        0x00 | 0x01 => 1,
        0x02..=0x0b => 2,
        0x98 | 0x99 => 3,
        0x9a | 0x0c..=0x1a => 4,
        0x1b..=0x1f => 8,
        _ => return None,
    })
}

/// Whether the descriptor's seam is the one the core
/// builder decodes its base format onto, so the
/// reconstructed texels land in the layout the upload
/// expects. F32F32's decode copies its words and applies
/// no swizzle, so only selector zero is that spelling.
pub(super) fn descriptor_supported(texture: &GxmTexture) -> bool {
    descriptor_bytes(texture.base_format).is_some()
        && match texture.base_format {
            0x1b => texture.texel == TexelSeam::Rgba16Float,
            0x1e => texture.texel == TexelSeam::Rg32Float && selector(texture) == 0,
            // A wide descriptor bound as an ordinary
            // texture carries the half seam; the target
            // descriptor spelling the same surface carries
            // the byte seam and reconstructs to halves.
            base if descriptor_is_wide(base) => {
                matches!(texture.texel, TexelSeam::Rgba8 | TexelSeam::Rgba16Float)
            }
            _ => texture.texel == TexelSeam::Rgba8,
        }
}


/// Whether a descriptor base format widens to half
/// texels - float lanes past one and below a byte step,
/// signed lanes below zero - so a sample reconstructs
/// and converts unclamped, never through the byte seam
/// whose clamp a tone-map read as black. The shared
/// table in the platform seam, so the ordinary decode
/// and these gates cannot disagree.
pub(super) fn descriptor_is_wide(base_format: u32) -> bool {
    vitars_platform::gpu::wide_base_format(base_format)
}

/// One earlier colour surface in the guest byte space: its
/// address, extent, pitch and format, in pass order with
/// the surfaces around it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct TargetSurface {
    pub(super) addr: u32,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) stride_px: u32,
    pub(super) format: u32,
    pub(super) gamma: bool,
}

impl From<&RttTarget> for TargetSurface {
    fn from(target: &RttTarget) -> Self {
        // The surface identity is the stored extent: a
        // raw multisample target's guest surface is its
        // sample grid, not its raster extent.
        let (width, height) = stored_extent(target);
        Self {
            addr: target.data_addr,
            width,
            height,
            stride_px: target.stride_px,
            format: target.format,
            gamma: target.gamma,
        }
    }
}

/// The target spelling a surface stands as whole. Its
/// extent is already the stored extent, so the
/// multisample mode is the single-sample spelling: a
/// reader pricing or keying this target reads the
/// surface itself, never a sample grid scaled again.
pub(super) fn surface_target(surface: &TargetSurface) -> RttTarget {
    RttTarget {
        data_addr: surface.addr,
        width: surface.width,
        height: surface.height,
        format: surface.format,
        gamma: surface.gamma,
        msaa_downscale: false,
        multisample: 0,
        stride_px: surface.stride_px,
    }
}
