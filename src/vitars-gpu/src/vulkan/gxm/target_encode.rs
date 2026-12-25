//! Encoding a rendered surface back into guest bytes on
//! the CPU: the identity judgements a reconstruction
//! skips work by, the exact-refusal spelling, and the
//! per-texel guest encode the overlay paints from.

use super::target_sample_budget::filled;
use super::*;
use crate::gxm::half_to_f32;
use vitars_platform::gpu::{half_to_unorm2, half_to_unsigned_float, halves_to_se5};

/// Whether encoding the readback into guest bytes changes
/// nothing: the raw64 attachment holds the guest words
/// themselves, and the four-byte formats at selector zero
/// hold the readback's own channel order.
pub(super) fn encode_is_identity(kind: ColourKind, format: u32) -> bool {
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
pub(super) fn decode_is_identity(texture: &GxmTexture) -> bool {
    selector(texture) == 0
        && matches!(
            (texture.texel, texture.base_format),
            (TexelSeam::Rgba8, 0x0c)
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
pub(super) fn raw_payload_is_identity(texture: &GxmTexture) -> bool {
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
/// and the surface it named, so the log alone says which
/// condition failed.
pub(super) fn exact_target_refusal(
    prefix: &str,
    texture: &GxmTexture,
    surface: &TargetSurface,
) -> String {
    let kind = surface_kind(surface);
    let guest_bpp = crate::gpu_state::gxm_color_bytes_per_pixel(surface.format);
    let desc_bpp = descriptor_bytes(texture.base_format);
    let guest_pitch = guest_bpp.map(|bpp| surface_pitch_px(surface) as u64 * bpp as u64);
    // A descriptor starting before the target has no span
    // into it; the wrapping subtraction spelled that as a
    // near-2^32 span in the log.
    let span = desc_bpp.and_then(|bpp| {
        texture.data_addr.checked_sub(surface.addr).map(|offset| {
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
        surface.addr,
        surface.width,
        surface.height,
        surface.stride_px,
        surface.format,
        surface.gamma,
        kind,
        guest_bpp,
        guest_pitch,
        guest_pitch.map(|pitch| pitch as u128 * surface.height as u128),
        span,
        encode_supported(kind, surface.format),
        surface.width as u64 * kind.bytes_per_texel() as u64,
    )
}

// Colour encode: attachment texel to guest bytes.

/// The surface's tight guest rows encoded from its
/// readback, or `None` for a spelling `encode_supported`
/// refuses or a readback that is not the tight image.
pub(super) fn encode_guest_rows(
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
    // Every supported spelling writes its guest bytes
    // whole (the arms and `encode_supported` name the
    // same set), and the readback judgement above sizes
    // the texel chunks to the buffer whole - the guest
    // width never past the seam's, so the byte count
    // sits inside the readback's own - so the rows land
    // in a filled buffer with no zero pass under bytes
    // the encode replaces a texel chunk at a time.
    // SAFETY: the encode writes every guest chunk
    // whole and reads none of the buffer, as above.
    unsafe {
        filled(width as usize * height as usize * guest_bpp, |out| {
            encode_guest_texels(kind, format, guest_bpp, readback, out);
        })
    }
}

/// Readback texels encoded into guest bytes a texel
/// chunk at a time: `readback` whole texels of the
/// kind's seam, `out` the same count of guest texels.
/// Every supported spelling writes its guest bytes
/// whole (the arms and `encode_supported` name the
/// same set), so a span of texels encodes exactly as
/// the whole surface's rows spelled it. A float
/// surface's base and selector are judged once a row
/// set rather than a texel, as the seed decode beside
/// it spells its rows: the per-texel match and lane
/// closures priced every texel of a float surface's
/// substitute reconstruction, the measured chain's
/// eight 720x408 U2F10F10F10 passes included.
pub(super) fn encode_guest_texels(
    kind: ColourKind,
    format: u32,
    guest_bpp: usize,
    readback: &[u8],
    out: &mut [u8],
) {
    if kind == ColourKind::Float16 && encode_float_rows(format, guest_bpp, readback, out) {
        return;
    }
    for (px, dst) in readback
        .chunks_exact(kind.bytes_per_texel())
        .zip(out.chunks_exact_mut(guest_bpp))
    {
        encode_texel(kind, format, px, dst);
    }
}

/// A float surface's texels encoded to guest bytes in
/// `out`, the base and selector judged once a row set:
/// each permuted spelling's loop carries its lane order
/// whole, so no texel pays the selector branch or the
/// lane selects beside the lane encodes themselves.
/// False where the base is not a float spelling at its
/// own guest width, leaving `out` for the texel encode.
fn encode_float_rows(format: u32, guest_bpp: usize, readback: &[u8], out: &mut [u8]) -> bool {
    let base = format & 0xF180_0000;
    let sel = (format >> 20) & 3;
    // One texel's four halves off its word whole.
    let lanes = |px: &[u8]| {
        let word = u64::from_le_bytes(px.try_into().expect("float texel chunk"));
        (
            word as u16,
            (word >> 16) as u16,
            (word >> 32) as u16,
            (word >> 48) as u16,
        )
    };
    match (base, guest_bpp, sel) {
        (0xF000_0000, 2, _) => {
            for (px, dst) in readback.chunks_exact(8).zip(out.chunks_exact_mut(2)) {
                dst.copy_from_slice(&px[0..2]);
            }
        }
        (0x0080_0000, 4, _) => {
            for (px, dst) in readback.chunks_exact(8).zip(out.chunks_exact_mut(4)) {
                dst.copy_from_slice(&px[0..4]);
            }
        }
        (0x1080_0000, 4, _) => {
            for (px, dst) in readback.chunks_exact(8).zip(out.chunks_exact_mut(4)) {
                dst.copy_from_slice(&half_to_f32(lanes(px).0).to_le_bytes());
            }
        }
        (0x2100_0000, 4, 1) => {
            for (px, dst) in readback.chunks_exact(8).zip(out.chunks_exact_mut(4)) {
                let (r, g, b, _) = lanes(px);
                let w = half_to_unsigned_float(b, 6)
                    | (half_to_unsigned_float(g, 6) << 11)
                    | (half_to_unsigned_float(r, 5) << 22);
                dst.copy_from_slice(&w.to_le_bytes());
            }
        }
        (0x2100_0000, 4, _) => {
            for (px, dst) in readback.chunks_exact(8).zip(out.chunks_exact_mut(4)) {
                let (r, g, b, _) = lanes(px);
                let w = half_to_unsigned_float(r, 6)
                    | (half_to_unsigned_float(g, 6) << 11)
                    | (half_to_unsigned_float(b, 5) << 22);
                dst.copy_from_slice(&w.to_le_bytes());
            }
        }
        (0x3100_0000, 4, 1) => {
            for (px, dst) in readback.chunks_exact(8).zip(out.chunks_exact_mut(4)) {
                let (r, g, b, _) = lanes(px);
                dst.copy_from_slice(&halves_to_se5([b, g, r]).to_le_bytes());
            }
        }
        (0x3100_0000, 4, _) => {
            for (px, dst) in readback.chunks_exact(8).zip(out.chunks_exact_mut(4)) {
                let (r, g, b, _) = lanes(px);
                dst.copy_from_slice(&halves_to_se5([r, g, b]).to_le_bytes());
            }
        }
        (0x4100_0000, 4, 1) => {
            for (px, dst) in readback.chunks_exact(8).zip(out.chunks_exact_mut(4)) {
                let (r, g, b, a) = lanes(px);
                let w = (half_to_unorm2(a) << 30)
                    | (half_to_unsigned_float(r, 5) << 20)
                    | (half_to_unsigned_float(g, 5) << 10)
                    | half_to_unsigned_float(b, 5);
                dst.copy_from_slice(&w.to_le_bytes());
            }
        }
        (0x4100_0000, 4, _) => {
            for (px, dst) in readback.chunks_exact(8).zip(out.chunks_exact_mut(4)) {
                let (r, g, b, a) = lanes(px);
                let w = (half_to_unorm2(a) << 30)
                    | (half_to_unsigned_float(b, 5) << 20)
                    | (half_to_unsigned_float(g, 5) << 10)
                    | half_to_unsigned_float(r, 5);
                dst.copy_from_slice(&w.to_le_bytes());
            }
        }
        _ => return false,
    }
    true
}

/// One attachment texel as guest bytes. The colour swizzle
/// selector (bits 21:20) permutes the lanes where the
/// enumeration carries across to the texture form; the
/// one- and two-component families take their channels in
/// order from red, as the core writeback encodes them -
/// a single-channel alpha surface has already routed its
/// alpha into red at the pipeline.
/// One encoded texel's bytes into its guest chunk.
pub(super) fn put(out: &mut [u8], bytes: &[u8]) {
    out[..bytes.len()].copy_from_slice(bytes);
}

pub(super) fn encode_texel(kind: ColourKind, format: u32, px: &[u8], out: &mut [u8]) {
    let base = format & 0xF180_0000;
    let sel = (format >> 20) & 3;
    match kind {
        ColourKind::Raw64 => put(out, &px[..8]),
        ColourKind::Float16 => encode_texel_float(base, sel, px, out),
        ColourKind::Unorm8 | ColourKind::Srgb8 => encode_texel_bytes(base, sel, px, out),
    }
}

/// A float surface's texel from its halves, mirroring the
/// core writeback's float row encoder.
fn encode_texel_float(base: u32, sel: u32, px: &[u8], out: &mut [u8]) {
    let h = |i: usize| u16::from_le_bytes([px[2 * i], px[2 * i + 1]]);
    let c = |i: usize| half_to_f32(h(i));
    match base {
        0xF000_0000 => put(out, &px[0..2]), // F16
        0x0080_0000 => put(out, &px[0..4]), // F16F16
        0x1080_0000 => put(out, &c(0).to_le_bytes()), // F32
        0x2100_0000 => {
            // F11F11F10: selector 1 puts red in the 10-bit
            // lane at the top, as the decoder reads it.
            let (r, g, b) = (h(0), h(1), h(2));
            let (l0, l1, l2) = if sel == 1 { (b, g, r) } else { (r, g, b) };
            let w = half_to_unsigned_float(l0, 6)
                | (half_to_unsigned_float(l1, 6) << 11)
                | (half_to_unsigned_float(l2, 5) << 22);
            put(out, &w.to_le_bytes());
        }
        0x3100_0000 => {
            // SE5M9M9M9: the finest shared exponent the
            // largest lane fits, lanes past one kept.
            let (r, g, b) = (h(0), h(1), h(2));
            let lanes = if sel == 1 { [b, g, r] } else { [r, g, b] };
            put(out, &halves_to_se5(lanes).to_le_bytes());
        }
        0x4100_0000 => {
            // U2F10F10F10 under a 2-bit unorm alpha.
            let (r, g, b, a) = (h(0), h(1), h(2), h(3));
            let (hi, mid, lo) = if sel == 1 { (r, g, b) } else { (b, g, r) };
            let w = (half_to_unorm2(a) << 30)
                | (half_to_unsigned_float(hi, 5) << 20)
                | (half_to_unsigned_float(mid, 5) << 10)
                | half_to_unsigned_float(lo, 5);
            put(out, &w.to_le_bytes());
        }
        _ => {}
    }
}
