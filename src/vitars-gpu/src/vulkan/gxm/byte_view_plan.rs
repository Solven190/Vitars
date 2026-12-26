//! The byte-view spelling for a surface sampled under
//! another descriptor: the parts landing its guest byte
//! space in scratch, the lane routing its sample view
//! spells, and the guest-decode spelling over the same
//! parts.

use super::*;
use crate::gxm::float_guest_chain_present;

/// One surface's part in a byte-view conversion: its
/// index in the surfaces judged, its tight width, its
/// guest bytes a pixel, its guest pitch in pixels, the
/// rows of it the descriptor's byte space can touch,
/// and the guest encode spelling its rows land
/// through where no copy spells them.
pub(super) struct ByteViewPart {
    pub(super) index: usize,
    pub(super) width: u32,
    pub(super) guest_bpp: u32,
    pub(super) pitch_px: u32,
    pub(super) rows: u32,
    pub(super) shift: u64,
    pub(super) encode: Option<super::GuestEncodeSpec>,
}

/// The surfaces one descriptor's tight rows touch, by
/// their place among the surfaces judged, spelled at
/// the first stage of a judgement that reads them:
/// the byte parts, the decode parts behind them and
/// the exact overlay's materialisation scan are the
/// one predicate over the one descriptor and surface
/// list, so the list answers every stage and a stage
/// refusing before it - no routing, no decode
/// spelling, a shader conversion answering first -
/// spells nothing. One list names one descriptor and
/// one surface list in pass order; no stage answers
/// a different question from a list another spelled.
#[derive(Default)]
pub(super) struct TouchingList {
    spelled: Option<Vec<usize>>,
}

impl TouchingList {
    pub(super) fn get(
        &mut self,
        texture: &GxmTexture,
        surfaces: &[TargetSurface],
    ) -> &[usize] {
        if self.spelled.is_none() {
            note_touching_list_built();
            self.spelled = Some(
                surfaces
                    .iter()
                    .enumerate()
                    .filter(|(_, surface)| {
                        surface_tight_intersects_descriptor(texture, surface)
                    })
                    .map(|(index, _)| index)
                    .collect(),
            );
        }
        self.spelled.as_deref().expect("spelled above")
    }
}

/// How one surface's tight rows land in the scratch
/// byte space: copied whole where its encode is the
/// identity byte layout, encoded through its guest
/// encode spelling where it packs, permutes or narrows
/// its lanes. A NaN-capable float surface encodes
/// from its raw half bits, so a NaN's sign and
/// payload land as the CPU encode copies them; the
/// packed-float formats spell no NaN and encode from
/// their lanes' values, as the conversion shader
/// already spells them.
fn guest_encode_part(
    kind: ColourKind,
    format: u32,
) -> Option<Option<super::GuestEncodeSpec>> {
    if encode_is_identity(kind, format) {
        return Some(None);
    }
    let base = format & 0xF180_0000;
    Some(Some(super::GuestEncodeSpec {
        surface_base: base,
        colour_selector: normalised_colour_selector(base, (format >> 20) & 3),
        float_source: kind == ColourKind::Float16,
        raw_halves: kind == ColourKind::Float16
            && matches!(base, 0xF000_0000 | 0x0080_0000 | 0x1080_0000),
    }))
}

/// The copies that build `texture`'s byte view of
/// `surfaces` on the GPU, the lane routing its sample
/// view spells, and where in the scratch byte space
/// the descriptor's rows start and how wide its texels
/// are, or `None` where the CPU overlay keeps it. The
/// descriptor spells guest lanes an image format
/// holds whole - one, two or four byte lanes, the
/// signed and float 16-bit lanes, or the single-float
/// word, under their selector
/// routing, signed lanes as SNORM, or the half and
/// word seams - and the overlay covers it:
/// image-to-buffer-to-image copies and guest encodes
/// then land each surface's tight rows where
/// the overlay paints them, in pass order, each at its
/// own guest pitch and at its address relative to the
/// earliest byte either side names - a surface
/// reformatted over a wider-pitched one overwrites the
/// first part of the byte space contiguously, an offset
/// descriptor reads the same space shifted, and a
/// descriptor row narrower than the surface pitch reads
/// across the surface's row padding exactly as the
/// overlay's byte space spells it. The scratch holds the
/// whole space, so a copied row running past the
/// descriptor's last byte is harmless.
#[cfg(test)]
pub(super) fn byte_view_parts(
    texture: &GxmTexture,
    surfaces: &[TargetSurface],
) -> Option<(Vec<ByteViewPart>, u32, u64, u32)> {
    byte_view_parts_judged(texture, surfaces, &mut OverlayVerdict::default())
}

/// [`byte_view_parts`] answering coverage from the
/// judgement's carried verdict, spelled here where
/// no earlier stage spelled it.
#[cfg(test)]
pub(super) fn byte_view_parts_judged(
    texture: &GxmTexture,
    surfaces: &[TargetSurface],
    verdict: &mut OverlayVerdict,
) -> Option<(Vec<ByteViewPart>, u32, u64, u32)> {
    byte_view_parts_mixed(texture, surfaces, &[], verdict)
}

/// [`byte_view_parts`] where plane injections cover the
/// descriptor bytes the colour overlay does not: the
/// copies paint the colour byte space as always and the
/// patch writes the injected bytes over it, so coverage
/// is the overlay's plus the injections' guest
/// intervals, judged by the one overlay judgement.
#[cfg(test)]
pub(super) fn byte_view_parts_mixed(
    texture: &GxmTexture,
    surfaces: &[TargetSurface],
    injected: &[(u128, u128)],
    verdict: &mut OverlayVerdict,
) -> Option<(Vec<ByteViewPart>, u32, u64, u32)> {
    byte_view_parts_mixed_touching(
        texture,
        surfaces,
        injected,
        verdict,
        &mut TouchingList::default(),
    )
}

/// The mixed byte parts answering the touching
/// surfaces from the judgement's carried list,
/// spelled here where no earlier stage spelled it.
pub(super) fn byte_view_parts_mixed_touching(
    texture: &GxmTexture,
    surfaces: &[TargetSurface],
    injected: &[(u128, u128)],
    verdict: &mut OverlayVerdict,
    touching: &mut TouchingList,
) -> Option<(Vec<ByteViewPart>, u32, u64, u32)> {
    let (texel_bytes, components) = byte_view_routing(texture)?;
    byte_space_parts(
        texture,
        surfaces,
        injected,
        texel_bytes,
        components,
        true,
        verdict,
        Touching::Lazy(touching),
    )
}

/// The decode spelling for `texture`, where the guest
/// decode pass spells its decode whole: every
/// descriptor the overlay reconstruction spells,
/// save the two-float word whose exact lanes no
/// decode output holds - its byte view already
/// serves selector zero, the only selector the seam
/// check admits. Gamma rides the byte image's sRGB
/// view after the decode, alpha linear as the CPU
/// upload spells it, and a wide descriptor's gamma
/// clears as the reconstruction clears it.
pub(super) fn guest_decode_spec(texture: &GxmTexture) -> Option<super::GuestDecodeSpec> {
    (descriptor_supported(texture) && texture.base_format != 0x1e).then_some(
        super::GuestDecodeSpec {
            base_format: texture.base_format,
            selector: normalised_descriptor_selector(texture.base_format, selector(texture)),
            float_texels: false,
            byte_texels: false,
            raw_texels: false,
        },
    )
}

/// [`byte_view_parts`] for the guest decode pass: the
/// same copies and coverage, at the descriptor's own
/// texel width, with no lane routing - the decode
/// shader routes - and no alignment owed: it reads
/// guest bytes at any offset and row pitch the
/// overlay spells.
#[cfg(test)]
pub(super) fn guest_decode_parts(
    texture: &GxmTexture,
    surfaces: &[TargetSurface],
) -> Option<(Vec<ByteViewPart>, u32, u64, u32)> {
    guest_decode_parts_judged(texture, surfaces, &mut OverlayVerdict::default())
}

/// The guest decode parts answering coverage from
/// the judgement's carried verdict: where the byte
/// parts already spelled it, the decode parts spell
/// nothing again.
#[cfg(test)]
pub(super) fn guest_decode_parts_judged(
    texture: &GxmTexture,
    surfaces: &[TargetSurface],
    verdict: &mut OverlayVerdict,
) -> Option<(Vec<ByteViewPart>, u32, u64, u32)> {
    guest_decode_parts_mixed(texture, surfaces, &[], verdict)
}

/// The guest decode parts where plane injections
/// cover the descriptor bytes the colour overlay
/// does not, as [`byte_view_parts_mixed`] spells it.
#[cfg(test)]
pub(super) fn guest_decode_parts_mixed(
    texture: &GxmTexture,
    surfaces: &[TargetSurface],
    injected: &[(u128, u128)],
    verdict: &mut OverlayVerdict,
) -> Option<(Vec<ByteViewPart>, u32, u64, u32)> {
    guest_decode_parts_mixed_touching(
        texture,
        surfaces,
        injected,
        verdict,
        &mut TouchingList::default(),
    )
}

/// The mixed decode parts answering the
/// touching surfaces from the judgement's carried
/// list: where the byte parts already spelled it,
/// the decode parts spell nothing again.
pub(super) fn guest_decode_parts_mixed_touching(
    texture: &GxmTexture,
    surfaces: &[TargetSurface],
    injected: &[(u128, u128)],
    verdict: &mut OverlayVerdict,
    touching: &mut TouchingList,
) -> Option<(Vec<ByteViewPart>, u32, u64, u32)> {
    guest_decode_spec(texture)?;
    let texel_bytes = u32::try_from(descriptor_bytes(texture.base_format)?).ok()?;
    byte_space_parts(
        texture,
        surfaces,
        injected,
        texel_bytes,
        0,
        false,
        verdict,
        Touching::Lazy(touching),
    )
}

/// The guest decode parts answering from the seed
/// judgement's carried touching list beside its
/// verdict: the surfaces the descriptor's tight rows
/// touch, by their place among `surfaces`, spelled
/// by the GPU seed over the same descriptor and
/// surfaces, so the parts build no touching list of
/// their own.
pub(super) fn guest_decode_parts_judged_touching(
    texture: &GxmTexture,
    surfaces: &[TargetSurface],
    verdict: &mut OverlayVerdict,
    touching: &[usize],
) -> Option<(Vec<ByteViewPart>, u32, u64, u32)> {
    guest_decode_spec(texture)?;
    let texel_bytes = u32::try_from(descriptor_bytes(texture.base_format)?).ok()?;
    byte_space_parts(
        texture,
        surfaces,
        &[],
        texel_bytes,
        0,
        false,
        verdict,
        Touching::Held(touching),
    )
}

/// Where the parts' touching surfaces come from: a
/// list a stage before spelled whole, or the
/// judgement's carried list spelled here, past
/// coverage, where no earlier stage spelled it.
enum Touching<'a> {
    Held(&'a [usize]),
    Lazy(&'a mut TouchingList),
}

/// The parts landing the descriptor's guest byte
/// space in scratch, judged whole: the overlay covers
/// it, every surface it touches copies or encodes
/// exact, and each copy lands at whole attachment
/// texels - an encode writes guest bytes at any
/// offset, so it owes no alignment. `aligned` is the
/// plain byte view's upload alignment, which the
/// decode pass does not owe. The touching surfaces
/// answer from `touching`, held or carried lazy, so
/// the parts spell the list only where no stage
/// before them did.
fn byte_space_parts(
    texture: &GxmTexture,
    surfaces: &[TargetSurface],
    injected: &[(u128, u128)],
    texel_bytes: u32,
    components: u32,
    aligned: bool,
    verdict: &mut OverlayVerdict,
    touching: Touching<'_>,
) -> Option<(Vec<ByteViewPart>, u32, u64, u32)> {
    // A declared mip chain is the caller's judgement
    // against the image the parts land in
    // (`convert_chain_levels`); the parts spell level 0
    // either way.
    if (aligned && !texture.row_bytes.is_multiple_of(texel_bytes))
        || float_guest_chain_present(texture)
        || !verdict.covers(texture, surfaces, injected)
    {
        return None;
    }
    let touching: &[usize] = match touching {
        Touching::Held(touching) => touching,
        Touching::Lazy(touching) => touching.get(texture, surfaces),
    };
    if touching.is_empty() {
        return None;
    }
    // The scratch byte space starts at the earliest byte
    // the descriptor or a touching surface names, so
    // every copy and the upload land at a plain offset.
    let origin = touching
        .iter()
        .map(|&index| surfaces[index].addr)
        .min()
        .unwrap()
        .min(texture.data_addr);
    let offset = u64::from(texture.data_addr - origin);
    if aligned && !offset.is_multiple_of(u64::from(texel_bytes)) {
        return None;
    }
    // The descriptor's byte space the scratch buffer
    // holds: its offset, every tight row at its pitch,
    // the last row tight only.
    let scratch = offset as u128
        + (texture.height as u128 - 1) * texture.row_bytes as u128
        + texture.width as u128 * texel_bytes as u128;
    let mut parts = Vec::new();
    for &index in touching {
        let surface = &surfaces[index];
        let geometry = SurfaceGeometry::new(*surface)?;
        let encode = guest_encode_part(geometry.kind, surface.format)?;
        let shift = u64::from(surface.addr - origin);
        // A copy lands whole texels: its offset must spell
        // whole attachment texels, as the upload's must.
        if encode.is_none()
            && !shift.is_multiple_of(geometry.kind.bytes_per_texel() as u64)
        {
            return None;
        }
        // Rows starting inside the byte space, capped by
        // the surface's own height: a narrower-pitched
        // surface contributes more rows than the
        // descriptor has, a wider-pitched one fewer.
        let rows = if (shift as u128) < scratch {
            ((scratch - 1 - shift as u128) / geometry.pitch + 1).min(surface.height as u128)
        } else {
            0
        };
        if rows == 0 {
            continue;
        }
        parts.push(ByteViewPart {
            index,
            width: surface.width,
            guest_bpp: geometry.guest_bpp as u32,
            pitch_px: surface_pitch_px(surface),
            rows: u32::try_from(rows).ok()?,
            shift,
            encode,
        });
    }
    if parts.is_empty() {
        return None;
    }
    Some((parts, components, offset, texel_bytes))
}

/// A byte descriptor's texel width and lane routing, or
/// `None` where no image format spells its decode: the
/// routing packs three bits a channel in Vulkan
/// component-swizzle order (zero, one, R, G, B, A as
/// 1..=6), zero whole for the identity routing. Signed
/// lanes sample as SNORM - Vulkan's max(c/127, -1) is
/// the signed decode whole, -128 clamp included - on
/// the half seam the wide spelling carries. Gamma
/// refuses the narrow lanes: their sRGB formats are
/// not ones a device owes, where the four-lane sRGB
/// image decodes before the view routes and the
/// overlay routes bytes first, so a selector moving
/// alpha across that boundary keeps the reconstruction
/// and colour lanes permuting among themselves stay
/// exact. The unsigned 16-bit lanes keep the
/// reconstruction: their established byte seam
/// quantises to eight bits, where an R16 UNORM image
/// would sample the whole lane and spell a different
/// picture from every other path. Gamma refuses the
/// word lanes as it refuses the narrow ones. F32
/// samples through R32 float, whose decode is the
/// lane whole, under SWIZZLE1; the magnitude,
/// unsigned and signed 32-bit words have no such
/// format, and the packed-float words' image formats
/// spell an all-ones exponent as infinity or NaN
/// where the established decode spells it finite, so
/// those keep the reconstruction.
fn byte_view_routing(texture: &GxmTexture) -> Option<(u32, u32)> {
    let sel = selector(texture);
    let pack = |lanes: [u32; 4]| {
        if lanes == [3, 4, 5, 6] {
            0
        } else {
            1 + (lanes[0] | lanes[1] << 3 | lanes[2] << 6 | lanes[3] << 9)
        }
    };
    // SWIZZLE1 over the one lane, fills included.
    let swizzle1 = pack(match sel {
        0 => [3, 1, 1, 2],
        1 => [3, 1, 1, 1],
        2 => [3, 2, 2, 2],
        3 => [3, 3, 3, 3],
        4 => [3, 3, 3, 1],
        5 => [3, 3, 3, 2],
        6 => [1, 1, 1, 3],
        _ => [2, 2, 2, 3],
    });
    // SWIZZLE2 over the two lanes; past 5 is selector 0.
    let swizzle2 = pack(match sel {
        1 => [3, 4, 1, 1],
        2 => [3, 3, 3, 4],
        3 => [4, 4, 4, 3],
        4 => [3, 4, 3, 4],
        5 => [4, 3, 1, 1],
        _ => [3, 4, 1, 2],
    });
    // SWIZZLE4 over memory-order lanes; past 3 identity.
    let swizzle4 = pack(match sel {
        1 => [5, 4, 3, 6],
        2 => [6, 5, 4, 3],
        3 => [4, 5, 6, 3],
        _ => [3, 4, 5, 6],
    });
    Some(match (texture.base_format, texture.texel) {
        (0x00, TexelSeam::Rgba8) if !texture.gamma => (1, swizzle1),
        (0x01, TexelSeam::Rgba16Float) if !texture.gamma => (1, swizzle1),
        (0x07, TexelSeam::Rgba8) if !texture.gamma => (2, swizzle2),
        (0x08, TexelSeam::Rgba16Float) if !texture.gamma => (2, swizzle2),
        // U8U8U8U8: alpha crosses at selectors 2 and 3.
        (0x0c, TexelSeam::Rgba8) if !(texture.gamma && matches!(sel, 2 | 3)) => {
            (4, swizzle4)
        }
        (0x0d, TexelSeam::Rgba16Float) if !texture.gamma => (4, swizzle4),
        // S16 and F16: one 16-bit lane under SWIZZLE1.
        (0x0a | 0x0b, TexelSeam::Rgba16Float) if !texture.gamma => (2, swizzle1),
        // S16S16 and F16F16: two lanes under SWIZZLE2.
        (0x10 | 0x11, TexelSeam::Rgba16Float) if !texture.gamma => (4, swizzle2),
        // S16S16S16S16 and F16F16F16F16 under SWIZZLE4.
        (0x1b | 0x1d, TexelSeam::Rgba16Float) if !texture.gamma => (8, swizzle4),
        (0x1e, TexelSeam::Rg32Float) if sel == 0 && !texture.gamma => (8, 0),
        // F32: one float lane under SWIZZLE1.
        (0x12, TexelSeam::Rgba8 | TexelSeam::Rgba16Float) if !texture.gamma => (4, swizzle1),
        _ => return None,
    })
}
