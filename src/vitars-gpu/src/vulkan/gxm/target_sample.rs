//! Sampling an earlier target under another descriptor, by
//! reconstructing the guest byte space between the two.
//!
//! The attachment readback is first encoded into the guest
//! format's own bytes at the guest pitch - the bytes the
//! hardware store would have left in memory - and each
//! descriptor texel is then decoded from those bytes under
//! its own base format and channel swizzle. Any spelling
//! whose bytes lie in that space is therefore exact: another
//! texel width, a byte offset into the surface, a swizzle,
//! a pitch of its own. What refuses is a spelling the byte
//! space cannot honour: a compressed, planar or paletted
//! payload, a cube, a non-identity raw plan, a start past
//! the alias slack, a span past the surface and one row, or
//! a format at either end with no established layout.
//!
//! The encode mirrors the core writeback's row encoders
//! where they exist and is the inverse of the core texture
//! decoder elsewhere, so a target sampled through the
//! texture form of its own colour format reads back the
//! colour that was rendered, quantised to that format.

use vitars_platform::gpu::{GxmTexture, RttTarget, TexelSeam};

use super::state::ColourKind;
use crate::gxm::{f32_to_half, half_to_f32};

/// How far past a target's base a sampled texture may start
/// and still be that target, matching the wgpu chain's alias
/// slack: one row of the widest panel, far short of the next
/// surface a title allocates.
pub(super) const TARGET_SAMPLE_SLACK: u32 = 4096;

/// The largest descriptor image reconstruction will build,
/// the planning arena's own budget: past it the scene
/// refuses whole rather than allocating first.
const TARGET_SAMPLE_MAX_BYTES: u64 = 512 * 1024 * 1024;

fn selector(texture: &GxmTexture) -> u32 {
    (texture.swizzle >> 12) & 0x7
}

fn kind_of(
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

/// Guest bytes a pixel of a colour format, or `None` for a
/// base with no established layout. The same table
/// `gxm_color_bytes_per_pixel` prices surfaces by; a test
/// holds the two together.
fn guest_bytes_per_pixel(format: u32) -> Option<usize> {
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
fn encode_supported(kind: ColourKind, format: u32) -> bool {
    let base = format & 0xF180_0000;
    match kind {
        ColourKind::Raw64 => matches!(base, 0x0100_0000 | 0x1100_0000),
        ColourKind::Float16 => matches!(
            base,
            0xF000_0000 | 0x0080_0000 | 0x1080_0000 | 0x2100_0000 | 0x4100_0000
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
fn descriptor_supported(texture: &GxmTexture) -> bool {
    descriptor_bytes(texture.base_format).is_some()
        && match texture.base_format {
            0x1b => texture.texel == TexelSeam::Rgba16Float,
            0x1e => texture.texel == TexelSeam::Rg32Float && selector(texture) == 0,
            _ => texture.texel == TexelSeam::Rgba8,
        }
}

/// Whether a texture naming an earlier target's bytes reads
/// that target exactly under its own descriptor, by the
/// byte-space reconstruction above. Levels and gamma are
/// the binding's sampler state and stay the binding's, as
/// they do for an ordinary texture here.
#[allow(clippy::too_many_arguments)]
pub(super) fn exact_target_sample(
    texture: &GxmTexture,
    addr: u32,
    width: u32,
    height: u32,
    stride_px: u32,
    format: u32,
    gamma: bool,
) -> bool {
    let kind = kind_of(addr, width, height, stride_px, format, gamma);
    let (Some(guest_bpp), Some(desc_bpp)) = (
        guest_bytes_per_pixel(format),
        descriptor_bytes(texture.base_format),
    ) else {
        return false;
    };
    let offset = texture.data_addr.wrapping_sub(addr);
    let tight_row = texture.width as u128 * desc_bpp as u128;
    let guest_pitch = stride_px.max(width) as u128 * guest_bpp as u128;
    let surface = guest_pitch * height as u128;
    // The descriptor's whole span, last row tight: past the
    // surface and one guest row it names another allocation,
    // not this target. One row of grace is the word view
    // whose final texel lies past the surface and reads
    // zero.
    let span = offset as u128
        + texture.height.saturating_sub(1) as u128 * texture.row_bytes as u128
        + tight_row;
    width > 0
        && height > 0
        && texture.width > 0
        && texture.height > 0
        && texture.data_addr >= addr
        && offset <= TARGET_SAMPLE_SLACK
        && texture.faces == 1
        && texture.guest_bytes_unwritten
        && texture.compressed.is_none()
        && texture.planar_yuv.is_none()
        && raw_payload_is_identity(texture)
        && encode_supported(kind, format)
        && descriptor_supported(texture)
        && texture.row_bytes as u128 >= tight_row
        && span <= surface + guest_pitch
        && texture.width as u128 * texture.height as u128 * texture.texel.bytes_per_texel() as u128
            <= TARGET_SAMPLE_MAX_BYTES as u128
}

/// The descriptor's image reconstructed from a target's
/// rendered readback. `None` when the spelling is not
/// exact or the readback is not the surface's tight image.
#[allow(clippy::too_many_arguments)]
pub(super) fn target_sample_bytes(
    texture: &GxmTexture,
    addr: u32,
    width: u32,
    height: u32,
    stride_px: u32,
    format: u32,
    gamma: bool,
    readback: &[u8],
) -> Option<Vec<u8>> {
    if !exact_target_sample(texture, addr, width, height, stride_px, format, gamma) {
        return None;
    }
    let kind = kind_of(addr, width, height, stride_px, format, gamma);
    let guest_bpp = guest_bytes_per_pixel(format)?;
    let desc_bpp = descriptor_bytes(texture.base_format)?;
    if readback.len() as u128 != width as u128 * height as u128 * kind.bytes_per_texel() as u128 {
        return None;
    }
    let guest_pitch = stride_px.max(width) as usize * guest_bpp;
    let guest_tight = width as usize * guest_bpp;
    // The guest surface's tight rows. Where the encode is
    // the identity byte layout the readback already is
    // those rows and no encode runs.
    let encoded;
    let guest: &[u8] = if encode_is_identity(kind, format) {
        readback
    } else {
        encoded = encode_guest_rows(kind, format, width, height, readback)?;
        &encoded
    };
    let offset = (texture.data_addr - addr) as usize;
    let seam_bpp = texture.texel.bytes_per_texel();
    let mut out = vec![0u8; texture.width as usize * texture.height as usize * seam_bpp];
    let desc_tight = texture.width as usize * desc_bpp;
    if decode_is_identity(texture) {
        // The common spelling - a byte view of a raw64
        // surface, the surface's own format at selector
        // zero - is the guest bytes themselves, walked in
        // the segments the surface's rows cut them into,
        // padding and past-the-end bytes zero.
        for y in 0..texture.height as usize {
            let start = offset + y * texture.row_bytes as usize;
            let row = &mut out[y * desc_tight..(y + 1) * desc_tight];
            copy_guest_range(guest, guest_tight, guest_pitch, height, start, row);
        }
        return Some(out);
    }
    let mut guest_row = vec![0u8; desc_tight];
    for y in 0..texture.height as usize {
        guest_row.fill(0);
        let start = offset + y * texture.row_bytes as usize;
        copy_guest_range(
            guest,
            guest_tight,
            guest_pitch,
            height,
            start,
            &mut guest_row,
        );
        for x in 0..texture.width as usize {
            let texel = &guest_row[x * desc_bpp..(x + 1) * desc_bpp];
            let at = (y * texture.width as usize + x) * seam_bpp;
            decode_texel(
                texture.base_format,
                selector(texture),
                texture.texel,
                texel,
                &mut out[at..at + seam_bpp],
            );
        }
    }
    Some(out)
}

/// Copy the guest bytes at `start..start + dst.len()` into
/// `dst`, leaving pitch padding and past-the-end bytes as
/// they are (zero in a fresh row). `guest` holds the
/// surface's tight rows; the pitch is the guest row stride
/// those rows sit at in memory.
fn copy_guest_range(
    guest: &[u8],
    guest_tight: usize,
    guest_pitch: usize,
    height: u32,
    start: usize,
    dst: &mut [u8],
) {
    let mut at = start;
    let mut done = 0;
    while done < dst.len() {
        let (row, col) = (at / guest_pitch, at % guest_pitch);
        let segment = (guest_pitch - col).min(dst.len() - done);
        if row < height as usize && col < guest_tight {
            let take = segment.min(guest_tight - col);
            dst[done..done + take]
                .copy_from_slice(&guest[row * guest_tight + col..row * guest_tight + col + take]);
        }
        at += segment;
        done += segment;
    }
}

/// Whether encoding the readback into guest bytes changes
/// nothing: the raw64 attachment holds the guest words
/// themselves, and the four-byte formats at selector zero
/// hold the readback's own channel order.
fn encode_is_identity(kind: ColourKind, format: u32) -> bool {
    match kind {
        ColourKind::Raw64 => true,
        ColourKind::Unorm8 | ColourKind::Srgb8 => {
            (format >> 20) & 3 == 0
                && matches!(
                    format & 0xF180_0000,
                    0x0000_0000 | 0xD080_0000 | 0xE080_0000
                )
        }
        ColourKind::Float16 => false,
    }
}

/// Whether decoding a descriptor texel changes nothing:
/// the byte-permutation formats, the half seam and the
/// word seam, each at selector zero.
fn decode_is_identity(texture: &GxmTexture) -> bool {
    selector(texture) == 0
        && matches!(
            (texture.texel, texture.base_format),
            (TexelSeam::Rgba8, 0x0c | 0x0d)
                | (TexelSeam::Rgba16Float, 0x1b)
                | (TexelSeam::Rg32Float, 0x1e)
        )
}

/// Whether a texture's raw expansion plan, when it carries
/// one, spells the identity linear layout. The core builder
/// attaches such a plan to every single-face texture in the
/// byte-permutation formats, 0x0c among them, carrying the
/// descriptor's own selector: its presence alone says
/// nothing, and a selector that disagrees with the
/// descriptor's, a Morton addressing or a block codec
/// inside it would read the surface's bytes as different
/// texels, so those refuse.
fn raw_payload_is_identity(texture: &GxmTexture) -> bool {
    let Some(raw) = &texture.raw else {
        return true;
    };
    raw.codec.is_none()
        && raw.swizzle == selector(texture)
        && raw.width == texture.width
        && raw.height == texture.height
        && raw.src_levels.len() == 1
        && raw.src_levels.iter().all(|level| {
            level.byte_offset == 0
                && level.width == texture.width
                && level.height == texture.height
                && !level.swizzled
                && level.blocks_x as u64 * 4 == texture.row_bytes as u64
                && level.blocks_y == texture.height
                && level.padded_x == level.width
                && level.padded_y == level.height
        })
}

/// One refused exact sample, every field of the descriptor
/// and the target it named, so the log alone says which
/// condition failed.
#[allow(clippy::too_many_arguments)]
pub(super) fn exact_target_refusal(
    prefix: &str,
    texture: &GxmTexture,
    addr: u32,
    width: u32,
    height: u32,
    stride_px: u32,
    format: u32,
    gamma: bool,
) -> String {
    let kind = kind_of(addr, width, height, stride_px, format, gamma);
    let guest_bpp = crate::gpu_state::gxm_color_bytes_per_pixel(format);
    let desc_bpp = descriptor_bytes(texture.base_format);
    let guest_pitch = guest_bpp.map(|bpp| stride_px.max(width) as u64 * bpp as u64);
    // A descriptor starting before the target has no span
    // into it; the wrapping subtraction spelled that as a
    // near-2^32 span in the log.
    let span = desc_bpp.and_then(|bpp| {
        texture.data_addr.checked_sub(addr).map(|offset| {
            offset as u128
                + texture.height.saturating_sub(1) as u128 * texture.row_bytes as u128
                + texture.width as u128 * bpp as u128
        })
    });
    let compressed = match &texture.compressed {
        None => "none".to_string(),
        Some(c) => format!(
            "{:?} {}x{} levels {} transcoded {}",
            c.format, c.width, c.height, c.levels, c.transcoded
        ),
    };
    let raw = match &texture.raw {
        None => "none".to_string(),
        Some(raw) => {
            let levels: Vec<String> = raw
                .src_levels
                .iter()
                .map(|level| {
                    format!(
                        "[off {} {}x{} blocks {}x{} padded {}x{} swizzled {}]",
                        level.byte_offset,
                        level.width,
                        level.height,
                        level.blocks_x,
                        level.blocks_y,
                        level.padded_x,
                        level.padded_y,
                        level.swizzled
                    )
                })
                .collect();
            format!(
                "{}x{} levels {} swizzle {} codec {:?} src {} src_levels {}",
                raw.width,
                raw.height,
                raw.levels,
                raw.swizzle,
                raw.codec,
                raw.src.len(),
                levels.join(" ")
            )
        }
    };
    let planar = match &texture.planar_yuv {
        None => "none".to_string(),
        Some(p) => format!(
            "{}x{} luma_stride {} chroma_stride {} chroma_offset {} swap_chroma {} profile {} data {}",
            p.width,
            p.height,
            p.luma_stride,
            p.chroma_stride,
            p.chroma_offset,
            p.swap_chroma,
            p.profile,
            p.data.len()
        ),
    };
    format!(
        "{prefix} tex {:#x} {}x{} faces {} levels {} mip_filter {} texel {:?} format {:#x} \
         swizzle {:#x} selector {} gamma {} unwritten {} row {} desc_bpp {:?} desc_tight_row {:?} \
         lod_min {} min_linear {} mag_linear {} addr_modes {}/{} key {:#x} rgba_resident {} \
         decode {} compressed {compressed} raw {raw} planar {planar} \
         target {:#x} {}x{} stride {} format {:#x} gamma {} kind {:?} guest_bpp {:?} \
         guest_pitch {:?} surface {:?} span {:?} encode {} tight_row {}",
        texture.data_addr,
        texture.width,
        texture.height,
        texture.faces,
        texture.levels,
        texture.mip_filter,
        texture.texel,
        texture.base_format,
        texture.swizzle,
        selector(texture),
        texture.gamma,
        texture.guest_bytes_unwritten,
        texture.row_bytes,
        desc_bpp,
        desc_bpp.map(|bpp| texture.width as u64 * bpp as u64),
        texture.lod_min,
        texture.min_filter_linear,
        texture.mag_filter_linear,
        texture.addr_mode_u,
        texture.addr_mode_v,
        texture.key,
        texture.rgba.resident_len(),
        descriptor_supported(texture),
        addr,
        width,
        height,
        stride_px,
        format,
        gamma,
        kind,
        guest_bpp,
        guest_pitch,
        guest_pitch.map(|pitch| pitch as u128 * height as u128),
        span,
        encode_supported(kind, format),
        width as u64 * kind.bytes_per_texel() as u64,
    )
}

// Colour encode: attachment texel to guest bytes.

/// The surface's tight guest rows encoded from its
/// readback, or `None` for a spelling `encode_supported`
/// refuses or a readback that is not the tight image.
fn encode_guest_rows(
    kind: ColourKind,
    format: u32,
    width: u32,
    height: u32,
    readback: &[u8],
) -> Option<Vec<u8>> {
    let guest_bpp = guest_bytes_per_pixel(format)?;
    if !encode_supported(kind, format)
        || readback.len() as u128 != width as u128 * height as u128 * kind.bytes_per_texel() as u128
    {
        return None;
    }
    let mut out = Vec::with_capacity(width as usize * height as usize * guest_bpp);
    for px in readback.chunks_exact(kind.bytes_per_texel()) {
        let before = out.len();
        encode_texel(kind, format, px, &mut out);
        if out.len() - before != guest_bpp {
            return None;
        }
    }
    Some(out)
}

/// One attachment texel as guest bytes. The colour swizzle
/// selector (bits 21:20) permutes the lanes where the
/// enumeration carries across to the texture form; the
/// one- and two-component families take their channels in
/// order from red, as the core writeback encodes them -
/// a single-channel alpha surface has already routed its
/// alpha into red at the pipeline.
fn encode_texel(kind: ColourKind, format: u32, px: &[u8], out: &mut Vec<u8>) {
    let base = format & 0xF180_0000;
    let sel = (format >> 20) & 3;
    match kind {
        ColourKind::Raw64 => out.extend_from_slice(&px[..8]),
        ColourKind::Float16 => encode_texel_float(base, sel, px, out),
        ColourKind::Unorm8 | ColourKind::Srgb8 => encode_texel_bytes(base, sel, px, out),
    }
}

/// A float surface's texel from its halves, mirroring the
/// core writeback's float row encoder.
fn encode_texel_float(base: u32, sel: u32, px: &[u8], out: &mut Vec<u8>) {
    let c = |i: usize| half_to_f32(u16::from_le_bytes([px[2 * i], px[2 * i + 1]]));
    match base {
        0xF000_0000 => out.extend_from_slice(&px[0..2]), // F16
        0x0080_0000 => out.extend_from_slice(&px[0..4]), // F16F16
        0x1080_0000 => out.extend_from_slice(&c(0).to_le_bytes()), // F32
        0x2100_0000 => {
            // F11F11F10: selector 1 puts red in the 10-bit
            // lane at the top, as the decoder reads it.
            let (r, g, b) = (c(0), c(1), c(2));
            let (l0, l1, l2) = if sel == 1 { (b, g, r) } else { (r, g, b) };
            let w = unsigned_float(l0, 6)
                | (unsigned_float(l1, 6) << 11)
                | (unsigned_float(l2, 5) << 22);
            out.extend_from_slice(&w.to_le_bytes());
        }
        0x4100_0000 => {
            // U2F10F10F10 under a 2-bit unorm alpha.
            let (r, g, b, a) = (c(0), c(1), c(2), c(3));
            let (hi, mid, lo) = if sel == 1 { (r, g, b) } else { (b, g, r) };
            let a2 = ((a.clamp(0.0, 1.0) * 3.0).round() as u32) & 3;
            let w = (a2 << 30)
                | (unsigned_float(hi, 5) << 20)
                | (unsigned_float(mid, 5) << 10)
                | unsigned_float(lo, 5);
            out.extend_from_slice(&w.to_le_bytes());
        }
        _ => {}
    }
}

/// An 8-bit surface's texel from its RGBA bytes: the
/// inverse of the equivalent texture format's decode at
/// the same selector, quantised as the core writeback
/// quantises where it has an encoder.
fn encode_texel_bytes(base: u32, sel: u32, px: &[u8], out: &mut Vec<u8>) {
    let (r, g, b, a) = (px[0], px[1], px[2], px[3]);
    let v = |c: u8| c as f32 / 255.0;
    match base {
        // Four byte lanes permuted by the selector.
        0x0000_0000 | 0xD080_0000 | 0xE080_0000 => {
            out.extend_from_slice(&inverse_swizzle4([r, g, b, a], sel));
        }
        0x1000_0000 => {
            // U8U8U8: BGR at selector 0, RGB at 1.
            if sel == 1 {
                out.extend_from_slice(&[b, g, r]);
            } else {
                out.extend_from_slice(&[r, g, b]);
            }
        }
        0x3000_0000 => {
            // U5U6U5.
            let (hi, lo) = if sel == 0 { (b, r) } else { (r, b) };
            let w = (quantise(hi, 31) << 11) | (quantise(g, 63) << 5) | quantise(lo, 31);
            out.extend_from_slice(&(w as u16).to_le_bytes());
        }
        0x4000_0000 => {
            // U1U5U5U5.
            let (hi, mid, lo) = if sel == 1 { (r, g, b) } else { (b, g, r) };
            let w = (quantise(a, 1) << 15)
                | (quantise(hi, 31) << 10)
                | (quantise(mid, 31) << 5)
                | quantise(lo, 31);
            out.extend_from_slice(&(w as u16).to_le_bytes());
        }
        0x5000_0000 => {
            // U4U4U4U4: nibble lanes in memory order.
            let lanes = inverse_swizzle4([r, g, b, a], sel);
            let w = quantise(lanes[0], 15)
                | (quantise(lanes[1], 15) << 4)
                | (quantise(lanes[2], 15) << 8)
                | (quantise(lanes[3], 15) << 12);
            out.extend_from_slice(&(w as u16).to_le_bytes());
        }
        0x6000_0000 => {
            // U8U3U3U2: lanes MSB to LSB 8/3/3/2.
            let lanes = inverse_swizzle4([r, g, b, a], sel);
            let w = (lanes[3] as u32) << 8
                | (quantise(lanes[2], 7) << 5)
                | (quantise(lanes[1], 7) << 2)
                | quantise(lanes[0], 3);
            out.extend_from_slice(&(w as u16).to_le_bytes());
        }
        0xF000_0000 => out.extend_from_slice(&f32_to_half(v(r)).to_le_bytes()),
        0x0080_0000 => {
            out.extend_from_slice(&f32_to_half(v(r)).to_le_bytes());
            out.extend_from_slice(&f32_to_half(v(g)).to_le_bytes());
        }
        0x1080_0000 => out.extend_from_slice(&v(r).to_le_bytes()),
        0x2080_0000 => out.extend_from_slice(&snorm(r, 32767).to_le_bytes()),
        0x3080_0000 => {
            out.extend_from_slice(&snorm(r, 32767).to_le_bytes());
            out.extend_from_slice(&snorm(g, 32767).to_le_bytes());
        }
        0x4080_0000 => out.extend_from_slice(&((r as u16) * 257).to_le_bytes()),
        0x5080_0000 => {
            out.extend_from_slice(&((r as u16) * 257).to_le_bytes());
            out.extend_from_slice(&((g as u16) * 257).to_le_bytes());
        }
        0x6080_0000 => {
            // U2U10U10U10.
            let (hi, mid, lo) = if sel == 1 { (r, g, b) } else { (b, g, r) };
            let w = (quantise(a, 3) << 30)
                | (quantise(hi, 1023) << 20)
                | (quantise(mid, 1023) << 10)
                | quantise(lo, 1023);
            out.extend_from_slice(&w.to_le_bytes());
        }
        // The single-channel family takes red, in memory
        // order. S8's byte is the raw lane the decoder
        // routes, as the core decoder reads it.
        0x8080_0000 | 0x9080_0000 => out.push(r),
        0xA080_0000 => {
            // S5S5U6: signed 5-bit lanes over a 6-bit lane.
            let (hi, lo) = if sel == 1 { (r, b) } else { (b, r) };
            let w = (signed5(hi) << 11) | (signed5(g) << 6) | quantise(lo, 63);
            out.extend_from_slice(&(w as u16).to_le_bytes());
        }
        0xB080_0000 => out.extend_from_slice(&[r, g]),
        0xC080_0000 => {
            out.push(snorm(r, 127) as u8);
            out.push(snorm(g, 127) as u8);
        }
        0x2100_0000 => {
            let (l0, l1, l2) = if sel == 1 { (b, g, r) } else { (r, g, b) };
            let w = unsigned_float(v(l0), 6)
                | (unsigned_float(v(l1), 6) << 11)
                | (unsigned_float(v(l2), 5) << 22);
            out.extend_from_slice(&w.to_le_bytes());
        }
        0x3100_0000 => out.extend_from_slice(&encode_se5([r, g, b], sel).to_le_bytes()),
        0x4100_0000 => {
            // U2F10F10F10 from bytes: the lane word whose
            // decode is nearest the byte, as the core
            // writeback tables it.
            let table = ten_bit_nearest();
            let (hi, mid, lo) = if sel == 1 { (r, g, b) } else { (b, g, r) };
            let w = (quantise(a, 3) << 30)
                | ((table[hi as usize] as u32) << 20)
                | ((table[mid as usize] as u32) << 10)
                | table[lo as usize] as u32;
            out.extend_from_slice(&w.to_le_bytes());
        }
        _ => {}
    }
}

/// `c` quantised to `max`, rounded as the core writeback
/// rounds its packed lanes.
fn quantise(c: u8, max: u32) -> u32 {
    (c as u32 * max + 127) / 255
}

/// `c` as a signed-normalised lane of maximum `max`: the
/// attachment holds only the positive half, which is the
/// half the decoder maps back onto the byte range.
fn snorm(c: u8, max: i32) -> i16 {
    ((c as i32 * max + 127) / 255) as i16
}

/// `c` as a signed 5-bit lane, the inverse of the
/// decoder's [-1, 1] to byte mapping.
fn signed5(c: u8) -> u32 {
    let s = ((c as f32 / 255.0 * 2.0 - 1.0) * 15.0).round() as i32;
    (s.clamp(-15, 15) as u32) & 0x1f
}

/// SE5M9M9M9: three 9-bit mantissas under a shared 5-bit
/// exponent, the finest exponent the largest channel
/// fits, so the decode lands nearest the rendered bytes.
fn encode_se5(rgb: [u8; 3], sel: u32) -> u32 {
    // Mantissa lanes in memory order, low to high.
    let lanes = if sel == 1 {
        [rgb[2], rgb[1], rgb[0]]
    } else {
        rgb
    };
    for exp in 0..=31u32 {
        let scale = f32::from_bits((151 - exp) << 23);
        let m = lanes.map(|c| (c as f32 / 255.0 * scale).round() as u32);
        if m.iter().all(|m| *m <= 0x1ff) {
            return (exp << 27) | (m[2] << 18) | (m[1] << 9) | m[0];
        }
    }
    0
}

/// `v` as an unsigned small float - 5 exponent bits (bias
/// 15) over `mant` mantissa bits, no sign - rounded to
/// nearest, as the core writeback packs the float lanes.
fn unsigned_float(v: f32, mant: u32) -> u32 {
    if v.is_nan() || v <= 0.0 {
        return 0;
    }
    let max_finite = (30 << mant) | ((1 << mant) - 1);
    let bits = v.to_bits();
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let frac = bits & 0x7f_ffff;
    let (full, shift) = if exp >= 1 {
        ((exp as u32) << 23 | frac, 23 - mant)
    } else {
        let s = (23 - mant) as i32 + 1 - exp;
        if s >= 32 {
            return 0;
        }
        (frac | 0x80_0000, s as u32)
    };
    let r = (full + (1 << (shift - 1))) >> shift;
    r.min(max_finite)
}

/// For each byte, the 10-bit float word whose decode is
/// nearest it; ties take the smaller word.
fn ten_bit_nearest() -> &'static [u16; 256] {
    static T: std::sync::OnceLock<[u16; 256]> = std::sync::OnceLock::new();
    T.get_or_init(|| {
        let mut best = [0u16; 256];
        let mut err = [i32::MAX; 256];
        for word in 0u16..1024 {
            let decoded = decode_ten_bit_float(word) as i32;
            for (c, (b, e)) in best.iter_mut().zip(err.iter_mut()).enumerate() {
                let d = (decoded - c as i32).abs();
                if d < *e {
                    *e = d;
                    *b = word;
                }
            }
        }
        best
    })
}

/// One 10-bit lane of U2F10F10F10 as the decoder reads it.
fn decode_ten_bit_float(bits: u16) -> u8 {
    let (exp, mant) = (bits >> 5, bits & 0x1f);
    // Powers of two by exponent field, exact as `powi`.
    let v = if exp == 0 {
        mant as f32 * f32::from_bits(108 << 23)
    } else {
        (1.0 + mant as f32 / 32.0) * f32::from_bits(((exp as u32) + 112) << 23)
    };
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

// Descriptor decode: guest bytes to seam texel, mirroring
// the core texture decoder's uncompressed arms.

fn decode_texel(base_format: u32, sel: u32, seam: TexelSeam, guest: &[u8], out: &mut [u8]) {
    match seam {
        TexelSeam::Rgba16Float => {
            let lane = |i: usize| {
                u16::from_le_bytes([
                    guest.get(i * 2).copied().unwrap_or(0),
                    guest.get(i * 2 + 1).copied().unwrap_or(0),
                ])
            };
            for (i, l) in swizzle4_u16(lane(0), lane(1), lane(2), lane(3), sel)
                .iter()
                .enumerate()
            {
                out[i * 2..i * 2 + 2].copy_from_slice(&l.to_le_bytes());
            }
        }
        TexelSeam::Rg32Float => out.copy_from_slice(&guest[..8]),
        TexelSeam::Rgba8 => out.copy_from_slice(&decode_rgba8(base_format, sel, guest)),
    }
}

fn decode_rgba8(base_format: u32, sel: u32, guest: &[u8]) -> [u8; 4] {
    let byte = |i: usize| guest.get(i).copied().unwrap_or(0);
    let word16 = |i: usize| u16::from_le_bytes([byte(i * 2), byte(i * 2 + 1)]);
    let word32 = |i: usize| {
        u32::from_le_bytes([
            byte(i * 4),
            byte(i * 4 + 1),
            byte(i * 4 + 2),
            byte(i * 4 + 3),
        ])
    };
    let clamp_byte = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
    match base_format {
        // U8U8U8 / S8S8S8: opaque, BGR at selector 0.
        0x98 | 0x99 => {
            let (b0, b1, b2) = (byte(0), byte(1), byte(2));
            if sel == 1 {
                [b2, b1, b0, 255]
            } else {
                [b0, b1, b2, 255]
            }
        }
        // Two 16-bit lanes: U16U16 / S16S16 / F16F16.
        0x0f..=0x11 => {
            let lane = |i: usize| {
                let raw = word16(i);
                let v = match base_format {
                    0x0f => raw as f32 / 65535.0,
                    0x10 => ((raw as i16) as f32 / 32767.0).max(0.0),
                    _ => half_to_f32(raw),
                };
                clamp_byte(v)
            };
            swizzle2(lane(0), lane(1), sel)
        }
        // Single 32-bit lane: F32 / F32M / U32 / S32.
        0x12 | 0x13 | 0x17 | 0x18 => {
            let raw = word32(0);
            let v = match base_format {
                0x12 => f32::from_bits(raw),
                0x13 => f32::from_bits(raw).abs(),
                0x17 => raw as f32 / u32::MAX as f32,
                _ => ((raw as i32) as f32 / i32::MAX as f32).max(0.0),
            };
            swizzle1(clamp_byte(v), sel)
        }
        // X8U24: stencil byte over 24-bit depth.
        0x15 => {
            let raw = word32(0);
            let d = ((raw & 0x00ff_ffff) as f32 / 16_777_215.0 * 255.0).round() as u8;
            let s = (raw >> 24) as u8;
            if sel == 1 {
                [d, s, 0, 255]
            } else {
                [s, d, 0, 255]
            }
        }
        // U2U10U10U10.
        0x0e => {
            let w = word32(0);
            let ten = |sh: u32| ((((w >> sh) & 0x3ff) as f32 / 1023.0) * 255.0).round() as u8;
            let a = (((w >> 30) & 0x3) as f32 / 3.0 * 255.0).round() as u8;
            if sel == 1 {
                [ten(20), ten(10), ten(0), a]
            } else {
                [ten(0), ten(10), ten(20), a]
            }
        }
        // U2F10F10F10.
        0x9a => {
            let w = word32(0);
            let ten = |sh: u32| decode_ten_bit_float(((w >> sh) & 0x3ff) as u16);
            let a = (((w >> 30) & 0x3) as f32 / 3.0 * 255.0).round() as u8;
            if sel == 1 {
                [ten(20), ten(10), ten(0), a]
            } else {
                [ten(0), ten(10), ten(20), a]
            }
        }
        // F11F11F10.
        0x1a => {
            let w = word32(0);
            let small = |bits: u32, mant_bits: u32| {
                let exp = bits >> mant_bits;
                let mant = bits & ((1 << mant_bits) - 1);
                let scale = (1u32 << mant_bits) as f32;
                if exp == 0 {
                    mant as f32 / scale * f32::from_bits(113 << 23)
                } else {
                    (1.0 + mant as f32 / scale) * f32::from_bits((exp + 112) << 23)
                }
            };
            let c0 = small(w & 0x7ff, 6);
            let c1 = small((w >> 11) & 0x7ff, 6);
            let c2 = small((w >> 22) & 0x3ff, 5);
            if sel == 1 {
                [clamp_byte(c2), clamp_byte(c1), clamp_byte(c0), 255]
            } else {
                [clamp_byte(c0), clamp_byte(c1), clamp_byte(c2), 255]
            }
        }
        // SE5M9M9M9.
        0x19 => {
            let w = word32(0);
            let scale = f32::from_bits(((w >> 27) + 103) << 23);
            let m = |sh: u32| (((w >> sh) & 0x1ff) as f32 * scale).clamp(0.0, 1.0);
            if sel == 1 {
                [clamp_byte(m(18)), clamp_byte(m(9)), clamp_byte(m(0)), 255]
            } else {
                [clamp_byte(m(0)), clamp_byte(m(9)), clamp_byte(m(18)), 255]
            }
        }
        // Four byte lanes: U8U8U8U8 and its siblings.
        0x0c..=0x1a => swizzle4(byte(0), byte(1), byte(2), byte(3), sel),
        // U8U3U3U2.
        0x03 => {
            let w = word16(0);
            let b3 = (w >> 8) as u8;
            let b2 = ((((w >> 5) & 0x7) as u32 * 255) / 7) as u8;
            let b1 = ((((w >> 2) & 0x7) as u32 * 255) / 7) as u8;
            let b0 = (((w & 0x3) as u32 * 255) / 3) as u8;
            swizzle4(b0, b1, b2, b3, sel)
        }
        // S5S5U6.
        0x06 => {
            let w = word16(0);
            let s5 = |v: u32| {
                let s = if v & 0x10 != 0 {
                    v as i32 - 32
                } else {
                    v as i32
                };
                (((s as f32 / 15.0).clamp(-1.0, 1.0) * 0.5 + 0.5) * 255.0).round() as u8
            };
            let hi = s5((w >> 11) as u32 & 0x1f);
            let mid = s5((w >> 6) as u32 & 0x1f);
            let lo = (((w & 0x3f) as u32 * 255) / 63) as u8;
            if sel == 1 {
                [hi, mid, lo, 255]
            } else {
                [lo, mid, hi, 255]
            }
        }
        // Two byte lanes: U8U8 / S8S8.
        0x07 | 0x08 => {
            let lane = |b: u8| {
                if base_format == 0x08 {
                    (((b as i8) as f32 / 127.0).max(0.0) * 255.0).round() as u8
                } else {
                    b
                }
            };
            swizzle2(lane(byte(0)), lane(byte(1)), sel)
        }
        // Single 16-bit lane: U16 / S16 / F16.
        0x09..=0x0b => {
            let raw = word16(0);
            let lane = match base_format {
                0x09 => unorm16_to_u8(raw),
                0x0a => snorm16_to_u8(raw),
                _ => clamp_byte(half_to_f32(raw)),
            };
            swizzle1(lane, sel)
        }
        // Two 32-bit lanes on the byte seam: U32U32, and
        // F32F32 spelled off its seam, which the seam check
        // refuses before here.
        0x1e | 0x1f => {
            let lane = |i: usize| {
                let raw = word32(i);
                let v = if base_format == 0x1e {
                    f32::from_bits(raw)
                } else {
                    raw as f32 / u32::MAX as f32
                };
                clamp_byte(v)
            };
            swizzle2(lane(0), lane(1), sel)
        }
        // U1U5U5U5.
        0x04 => {
            let w = word16(0);
            let a = if w & 0x8000 != 0 { 255 } else { 0 };
            let hi = (((w >> 10) & 0x1f) as u32 * 255 / 31) as u8;
            let mid = (((w >> 5) & 0x1f) as u32 * 255 / 31) as u8;
            let lo = ((w & 0x1f) as u32 * 255 / 31) as u8;
            if sel == 1 {
                [hi, mid, lo, a]
            } else {
                [lo, mid, hi, a]
            }
        }
        // U5U6U5.
        0x05 => {
            let w = word16(0);
            let hi = (((w >> 11) & 0x1f) as u32 * 255 / 31) as u8;
            let g = (((w >> 5) & 0x3f) as u32 * 255 / 63) as u8;
            let lo = ((w & 0x1f) as u32 * 255 / 31) as u8;
            if sel == 0 {
                [lo, g, hi, 255]
            } else {
                [hi, g, lo, 255]
            }
        }
        // U4U4U4U4.
        0x02 => {
            let w = word16(0);
            let n = |sh: u32| (((w >> sh) & 0xf) as u32 * 255 / 15) as u8;
            swizzle4(n(0), n(4), n(8), n(12), sel)
        }
        // Four 16-bit lanes on the byte seam: U16U16U16U16
        // and S16S16S16S16; F16F16F16F16 rides the half
        // seam and never reaches here.
        0x1b..=0x1d => {
            let lane = |i: usize| {
                let raw = word16(i);
                match base_format {
                    0x1b => clamp_byte(half_to_f32(raw)),
                    0x1c => unorm16_to_u8(raw),
                    _ => snorm16_to_u8(raw),
                }
            };
            swizzle4(lane(0), lane(1), lane(2), lane(3), sel)
        }
        // Single byte lane: U8 / S8, the raw byte routed.
        0x00 | 0x01 => swizzle1(byte(0), sel),
        _ => [255, 0, 255, 255],
    }
}

fn unorm16_to_u8(raw: u16) -> u8 {
    ((raw as u32 * 255 + 32767) / 65535) as u8
}

fn snorm16_to_u8(raw: u16) -> u8 {
    let v = raw as i16;
    if v <= 0 {
        return 0;
    }
    ((v as u32 * 255 + 16383) / 32767) as u8
}

/// Route one lane to RGBA per SWIZZLE1, naming its
/// components high to low as the core decoder reads them.
fn swizzle1(r: u8, sel: u32) -> [u8; 4] {
    match sel {
        0 => [r, 0, 0, 255],
        1 => [r, 0, 0, 0],
        2 => [r, 255, 255, 255],
        3 => [r, r, r, r],
        4 => [r, r, r, 0],
        5 => [r, r, r, 255],
        6 => [0, 0, 0, r],
        _ => [255, 255, 255, r],
    }
}

/// Route two lanes to RGBA per SWIZZLE2, high to low.
fn swizzle2(r: u8, g: u8, sel: u32) -> [u8; 4] {
    match sel {
        1 => [r, g, 0, 0],
        2 => [r, r, r, g],
        3 => [g, g, g, r],
        4 => [r, g, r, g],
        5 => [g, r, 0, 0],
        _ => [r, g, 0, 255],
    }
}

/// Permute memory-order lanes into RGBA per SWIZZLE4.
fn swizzle4(b0: u8, b1: u8, b2: u8, b3: u8, sel: u32) -> [u8; 4] {
    match sel {
        1 => [b2, b1, b0, b3],
        2 => [b3, b2, b1, b0],
        3 => [b1, b2, b3, b0],
        _ => [b0, b1, b2, b3],
    }
}

fn swizzle4_u16(l0: u16, l1: u16, l2: u16, l3: u16, sel: u32) -> [u16; 4] {
    match sel {
        1 => [l2, l1, l0, l3],
        2 => [l3, l2, l1, l0],
        3 => [l1, l2, l3, l0],
        _ => [l0, l1, l2, l3],
    }
}

/// Memory-order lanes whose SWIZZLE4 decode is `rgba`.
fn inverse_swizzle4(rgba: [u8; 4], sel: u32) -> [u8; 4] {
    let [r, g, b, a] = rgba;
    match sel {
        1 => [b, g, r, a],
        2 => [a, b, g, r],
        3 => [a, r, g, b],
        _ => [r, g, b, a],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every colour format, encoded from its attachment and
    /// decoded through the texture form of the same format
    /// at the same selector, reads back the rendered
    /// colour within the format's own quantisation. The
    /// table is the colour-to-texture mapping the core
    /// builder uses for a surface's background texture.
    #[test]
    fn colour_formats_round_trip_through_their_texture_form() {
        // (colour base, kind, texture base, selectors,
        // channels carried, tolerance)
        let table: &[(u32, ColourKind, u32, &[u32], [bool; 4], u8)] = &[
            (
                0x0000_0000,
                ColourKind::Unorm8,
                0x0c,
                &[0, 1, 2, 3],
                [true; 4],
                0,
            ),
            (
                0x1000_0000,
                ColourKind::Unorm8,
                0x98,
                &[0, 1],
                [true, true, true, false],
                0,
            ),
            (
                0x3000_0000,
                ColourKind::Unorm8,
                0x05,
                &[0, 1],
                [true, true, true, false],
                8,
            ),
            (0x4000_0000, ColourKind::Unorm8, 0x04, &[0, 1], [true; 4], 8),
            (
                0x5000_0000,
                ColourKind::Unorm8,
                0x02,
                &[0, 1, 2, 3],
                [true; 4],
                9,
            ),
            (
                0x6000_0000,
                ColourKind::Unorm8,
                0x03,
                &[0, 1, 2, 3],
                [true; 4],
                43,
            ),
            (
                0xF000_0000,
                ColourKind::Float16,
                0x0b,
                &[0],
                [true, false, false, false],
                0,
            ),
            (
                0x0080_0000,
                ColourKind::Float16,
                0x11,
                &[0],
                [true, true, false, false],
                0,
            ),
            (
                0x1080_0000,
                ColourKind::Float16,
                0x12,
                &[0],
                [true, false, false, false],
                0,
            ),
            (
                0x2080_0000,
                ColourKind::Unorm8,
                0x0a,
                &[0],
                [true, false, false, false],
                1,
            ),
            (
                0x3080_0000,
                ColourKind::Unorm8,
                0x10,
                &[0],
                [true, true, false, false],
                1,
            ),
            (
                0x4080_0000,
                ColourKind::Unorm8,
                0x09,
                &[0],
                [true, false, false, false],
                0,
            ),
            (
                0x5080_0000,
                ColourKind::Unorm8,
                0x0f,
                &[0],
                [true, true, false, false],
                0,
            ),
            (0x6080_0000, ColourKind::Unorm8, 0x0e, &[0, 1], [true; 4], 1),
            (
                0x8080_0000,
                ColourKind::Unorm8,
                0x00,
                &[0],
                [true, false, false, false],
                0,
            ),
            (
                0x9080_0000,
                ColourKind::Unorm8,
                0x01,
                &[0],
                [true, false, false, false],
                0,
            ),
            (
                0xA080_0000,
                ColourKind::Unorm8,
                0x06,
                &[0, 1],
                [true, true, true, false],
                9,
            ),
            (
                0xB080_0000,
                ColourKind::Unorm8,
                0x07,
                &[0],
                [true, true, false, false],
                0,
            ),
            (
                0xC080_0000,
                ColourKind::Unorm8,
                0x08,
                &[0],
                [true, true, false, false],
                2,
            ),
            (
                0xD080_0000,
                ColourKind::Unorm8,
                0x14,
                &[0, 1, 2, 3],
                [true; 4],
                0,
            ),
            (
                0xE080_0000,
                ColourKind::Unorm8,
                0x0d,
                &[0, 1, 2, 3],
                [true; 4],
                0,
            ),
            (
                0x2100_0000,
                ColourKind::Float16,
                0x1a,
                &[0, 1],
                [true, true, true, false],
                0,
            ),
            (
                0x3100_0000,
                ColourKind::Unorm8,
                0x19,
                &[0, 1],
                [true, true, true, false],
                2,
            ),
            (
                0x4100_0000,
                ColourKind::Float16,
                0x9a,
                &[0, 1],
                [true; 4],
                0,
            ),
            // The float formats on an 8-bit attachment, the
            // spelling with float targets turned off.
            (
                0xF000_0000,
                ColourKind::Unorm8,
                0x0b,
                &[0],
                [true, false, false, false],
                1,
            ),
            (
                0x0080_0000,
                ColourKind::Unorm8,
                0x11,
                &[0],
                [true, true, false, false],
                1,
            ),
            (
                0x1080_0000,
                ColourKind::Unorm8,
                0x12,
                &[0],
                [true, false, false, false],
                1,
            ),
            (
                0x2100_0000,
                ColourKind::Unorm8,
                0x1a,
                &[0, 1],
                [true, true, true, false],
                4,
            ),
            (0x4100_0000, ColourKind::Unorm8, 0x9a, &[0, 1], [true; 4], 4),
        ];
        for &(base, kind, tex_base, selectors, carried, tolerance) in table {
            // The guest width agrees with the surface pricing.
            assert_eq!(
                guest_bytes_per_pixel(base).map(|bpp| bpp as u32),
                crate::gpu_state::gxm_color_bytes_per_pixel(base),
                "colour format {base:#010x}"
            );
            assert!(encode_supported(kind, base), "colour format {base:#010x}");
            for &sel in selectors {
                let format = base | (sel << 20);
                // A float attachment holds halves; the pixel
                // is (1, 1/2, 1/4, 1) there and the nearest
                // bytes on an 8-bit attachment.
                let (px, want): (Vec<u8>, [u8; 4]) = match kind {
                    ColourKind::Float16 => (
                        [0x3c00u16, 0x3800, 0x3400, 0x3c00]
                            .iter()
                            .flat_map(|h| h.to_le_bytes())
                            .collect(),
                        [255, 128, 64, 255],
                    ),
                    _ => (vec![200, 100, 50, 255], [200, 100, 50, 255]),
                };
                let mut guest = Vec::new();
                encode_texel(kind, format, &px, &mut guest);
                assert_eq!(
                    guest.len(),
                    guest_bytes_per_pixel(base).expect("sized"),
                    "colour format {format:#010x}"
                );
                let decoded = decode_rgba8(tex_base, sel, &guest);
                for channel in 0..4 {
                    if carried[channel] {
                        assert!(
                            decoded[channel].abs_diff(want[channel]) <= tolerance,
                            "colour format {format:#010x} tex {tex_base:#x} channel \
                             {channel}: decoded {decoded:?}, want {want:?}"
                        );
                    }
                }
            }
        }
        // The raw64 pair: guest words in, the same words
        // out, permuted by the half seam's selector.
        let px: Vec<u8> = (0..8).collect();
        for base in [0x0100_0000, 0x1100_0000] {
            let mut guest = Vec::new();
            encode_texel(ColourKind::Raw64, base, &px, &mut guest);
            assert_eq!(guest, px);
        }
        let mut out = [0u8; 8];
        decode_texel(0x1b, 1, TexelSeam::Rgba16Float, &px, &mut out);
        assert_eq!(out, [4, 5, 2, 3, 0, 1, 6, 7]);
        decode_texel(0x1e, 0, TexelSeam::Rg32Float, &px, &mut out);
        assert_eq!(out, px[..]);
    }
}
