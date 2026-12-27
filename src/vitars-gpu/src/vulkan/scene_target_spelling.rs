//! How a target and a descriptor spell each other. Recorded split of `translate.rs` (the restructure's convert sub-plan slice, `docs/vulkan-restructure.md`, gate 3).

use super::scene_plan_shape::stored_extent;
use super::translate::ColourKind;
use vitars_platform::gpu::GxmTexture;
use vitars_platform::gpu::RttTarget;
use vitars_platform::gpu::TexelSeam;
use vitars_platform::gpu::Texels;

pub(crate) fn selector(texture: &GxmTexture) -> u32 {
    (texture.swizzle >> 12) & 0x7
}

/// Guest bytes a pixel of a colour format, or `None` for a
/// base with no established layout. The same table
/// `gxm_color_bytes_per_pixel` prices surfaces by; a test
/// holds the two together.
pub(crate) fn guest_bytes_per_pixel(format: u32) -> Option<usize> {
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
pub(crate) fn encode_supported(kind: ColourKind, format: u32) -> bool {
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
pub(crate) fn descriptor_bytes(base_format: u32) -> Option<usize> {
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
pub(crate) fn descriptor_supported(texture: &GxmTexture) -> bool {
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
pub(crate) fn descriptor_is_wide(base_format: u32) -> bool {
    vitars_platform::gpu::wide_base_format(base_format)
}

/// The descriptor spelling `target` itself as a texture:
/// its address and extent, its guest pitch, and the base
/// format and swizzle its colour format maps to. `None`
/// where that mapping is not established or the pitch
/// does not spell: a seed read through an inexact mapping
/// would load the wrong channels, so it refuses instead.
pub(crate) fn target_descriptor(target: &RttTarget) -> Option<GxmTexture> {
    let guest_bpp = crate::gpu_state::gxm_color_bytes_per_pixel(target.format)?;
    // The guest pitch, as the surface geometry spells
    // it: a stride under the width still lays its rows
    // a tight row apart.
    let (stored_width, stored_height) = stored_extent(target);
    let row_bytes = target.stride_px.max(stored_width).checked_mul(guest_bpp)?;
    let (tex_format, exact) = vitars_platform::gpu::color_format_to_texture_format(target.format);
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

/// How far past a target's base a sampled texture may start
/// and still take the zero grace, matching the wgpu chain's
/// alias slack: one row of the widest panel, far short of
/// the next surface a title allocates. Past it, tight-row
/// coverage alone answers.
pub(crate) const TARGET_SAMPLE_SLACK: u32 = 4096;

/// The largest descriptor image reconstruction will build,
/// the planning arena's own budget: past it the scene
/// refuses whole rather than allocating first.
pub(crate) const TARGET_SAMPLE_MAX_BYTES: u64 = 512 * 1024 * 1024;

/// A zeroed buffer of `bytes`, or `None` when the
/// allocation cannot be made: a descriptor at the byte
/// budget refuses whole rather than aborting the process.
pub(crate) fn zeroed(bytes: usize) -> Option<Vec<u8>> {
    let mut buffer = Vec::new();
    buffer.try_reserve_exact(bytes).ok()?;
    buffer.resize(bytes, 0);
    Some(buffer)
}

/// A buffer of `bytes` filled by `fill` in place, or
/// `None` when the allocation cannot be made: a writer
/// that overwrites every byte - the guest encode over
/// a whole surface - pays no zero-fill pass over bytes
/// it is about to replace, as the arena's filled
/// reservation spells it. The length extends only once
/// `fill` returns, so a panicking fill drops the
/// reservation whole.
///
/// # Safety
///
/// `fill` must write every byte of the slice it is
/// given and read none of it: the slice is spare
/// capacity whose bytes are uninitialised until `fill`
/// writes them, and the buffer's length then covers
/// them whole.
pub(crate) unsafe fn filled(bytes: usize, fill: impl FnOnce(&mut [u8])) -> Option<Vec<u8>> {
    let mut buffer = Vec::new();
    buffer.try_reserve_exact(bytes).ok()?;
    let spare = &mut buffer.spare_capacity_mut()[..bytes];
    // SAFETY: `fill` writes every byte and reads none,
    // by the contract above; `MaybeUninit<u8>` and `u8`
    // share a layout, so the spare capacity is the
    // slice it fills. The length extends after, over
    // written bytes.
    fill(unsafe { &mut *(spare as *mut [std::mem::MaybeUninit<u8>] as *mut [u8]) });
    // SAFETY: `fill` returned, so the `bytes` spare
    // bytes are initialised, and the reservation above
    // sized the capacity for them whole.
    unsafe { buffer.set_len(bytes) };
    Some(buffer)
}

/// The first `bytes` of a reused scratch filled by
/// `fill` in place, or `None` when growing it cannot
/// be allocated: the overlay span scratch a resize
/// zero-filled on its first span and again whenever a
/// narrow span had truncated it before a wide one,
/// under bytes the span encode replaces whole. The
/// scratch keeps its widest length, so a narrow span
/// leaves the tail for the next wide one and no span
/// pays a zero pass or a fresh allocation. The length
/// extends only once `fill` returns, so a panicking
/// fill leaves the old length standing.
///
/// # Safety
///
/// `fill` must write every byte of the slice it is
/// given and read none of it: past the old length the
/// slice is spare capacity whose bytes are
/// uninitialised until `fill` writes them, and the
/// scratch's length then covers them whole.
pub(crate) unsafe fn fill_scratch(
    scratch: &mut Vec<u8>,
    bytes: usize,
    fill: impl FnOnce(&mut [u8]),
) -> Option<()> {
    if bytes > scratch.len() {
        scratch.try_reserve_exact(bytes - scratch.len()).ok()?;
        // SAFETY: `fill` writes every byte and reads
        // none, by the contract above; the reservation
        // sized the capacity for `bytes` whole, and
        // `MaybeUninit<u8>` and `u8` share a layout, so
        // the allocation is the slice it fills. The
        // length extends after, over written bytes.
        fill(unsafe { std::slice::from_raw_parts_mut(scratch.as_mut_ptr(), bytes) });
        unsafe { scratch.set_len(bytes) };
    } else {
        fill(&mut scratch[..bytes]);
    }
    Some(())
}
