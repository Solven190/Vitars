//! Native vertex fetch: the packed row a draw's geometry
//! lands in, spelled in the guest attribute's own format
//! where Vulkan fetches it exactly.
//!
//! Every linked attribute used to repack on the CPU to a
//! `vec4<f32>` lane - sixteen bytes a vertex an attribute,
//! converted component by component, uploaded whole and
//! fetched whole - whatever the guest stream held. A
//! position `f32x3`, a uv `f16x2`, a colour `u8n x4` and a
//! normal `s8n x4` paid 64 bytes a vertex for 24 bytes of
//! guest data. Vulkan's vertex stage converts the guest
//! formats in hardware with the same arithmetic the repack
//! spells out - `unorm` divides by the type's maximum,
//! `snorm` by its maximum positive value with the extra
//! negative code clamped to -1, `uscaled`/`sscaled` widen
//! the integer exactly (a 16-bit code is exact in `f32`),
//! `sfloat` expands the half - so for those attributes the
//! packed row holds the guest bytes whole and the shader,
//! which reads every attribute as `vec4<f32>`, does not
//! change at all. Vulkan also spells the widths WebGPU
//! cannot: one and three components of the narrow formats.
//!
//! An attribute keeps the repacked lane where the native
//! fetch would not be exact: nothing bound, a surplus fill
//! above the guest components that is not the fetch's own
//! `(0, 0, 0, 1)` and not baked into the module, an unknown
//! guest format, or a format this device cannot fetch from
//! a vertex buffer. The link is told the guest layout, as
//! on the wgpu chain, so two more spellings stand: a
//! surplus lane the module reads as a baked constant
//! (`guest_components`) owes the row nothing whatever its
//! fill, and a plain-integer attribute the module declares
//! integer-typed (`int_fetch`) fetches through the integer
//! format of its own width, the shader converting - or,
//! where this device cannot fetch that format, through a
//! repacked integer lane, never a float lane the integer
//! input cannot bind. The
//! packed spelling is a function of the guest list and the
//! device's format answers alone, so the pipeline key, the
//! geometry cache key and the draw state all carry it
//! whole and no cache can serve one spelling's bytes or
//! pipeline to a draw planned under the other.

use super::*;

/// One linked attribute as planning holds it: the guest
/// binding at its base lane, the surplus fill and which
/// lanes are observed, and what the link did with the
/// guest layout - `int_fetch` and `guest_components`
/// exactly as the linked module declares them.
pub(super) type GuestAttr = (
    Option<GxpAttr>,
    [f32; 4],
    [bool; 4],
    Option<bool>,
    Option<u32>,
);

/// One linked attribute as the packed vertex row spells
/// it: its byte offset in the row, the format the
/// pipeline fetches it with, and the guest bytes copied
/// whole - `None` where the row carries the repacked
/// `vec4<f32>` lane instead.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PackedAttr {
    pub(super) offset: u32,
    pub(super) format: vk::Format,
    pub(super) raw: Option<u32>,
}

/// The Vulkan format fetching a guest attribute of this
/// format and component count exactly as the repack's
/// component read would, or `None` for an unknown guest
/// format or a count outside 1..=4. The plain integer
/// formats fetch through the scaled spellings, whose
/// conversion to `f32` is the widening the repack does;
/// UNTYPED (10) is a 32-bit word handed over unconverted,
/// which is the float lane's own bits.
pub(super) fn native_vertex_format(gxm_format: u8, components: u8) -> Option<vk::Format> {
    use vk::Format as F;
    Some(match (gxm_format, components) {
        (0, 1) => F::R8_USCALED,
        (0, 2) => F::R8G8_USCALED,
        (0, 3) => F::R8G8B8_USCALED,
        (0, 4) => F::R8G8B8A8_USCALED,
        (1, 1) => F::R8_SSCALED,
        (1, 2) => F::R8G8_SSCALED,
        (1, 3) => F::R8G8B8_SSCALED,
        (1, 4) => F::R8G8B8A8_SSCALED,
        (2, 1) => F::R16_USCALED,
        (2, 2) => F::R16G16_USCALED,
        (2, 3) => F::R16G16B16_USCALED,
        (2, 4) => F::R16G16B16A16_USCALED,
        (3, 1) => F::R16_SSCALED,
        (3, 2) => F::R16G16_SSCALED,
        (3, 3) => F::R16G16B16_SSCALED,
        (3, 4) => F::R16G16B16A16_SSCALED,
        (4, 1) => F::R8_UNORM,
        (4, 2) => F::R8G8_UNORM,
        (4, 3) => F::R8G8B8_UNORM,
        (4, 4) => F::R8G8B8A8_UNORM,
        (5, 1) => F::R8_SNORM,
        (5, 2) => F::R8G8_SNORM,
        (5, 3) => F::R8G8B8_SNORM,
        (5, 4) => F::R8G8B8A8_SNORM,
        (6, 1) => F::R16_UNORM,
        (6, 2) => F::R16G16_UNORM,
        (6, 3) => F::R16G16B16_UNORM,
        (6, 4) => F::R16G16B16A16_UNORM,
        (7, 1) => F::R16_SNORM,
        (7, 2) => F::R16G16_SNORM,
        (7, 3) => F::R16G16B16_SNORM,
        (7, 4) => F::R16G16B16A16_SNORM,
        (8, 1) => F::R16_SFLOAT,
        (8, 2) => F::R16G16_SFLOAT,
        (8, 3) => F::R16G16B16_SFLOAT,
        (8, 4) => F::R16G16B16A16_SFLOAT,
        (9 | 10, 1) => F::R32_SFLOAT,
        (9 | 10, 2) => F::R32G32_SFLOAT,
        (9 | 10, 3) => F::R32G32B32_SFLOAT,
        (9 | 10, 4) => F::R32G32B32A32_SFLOAT,
        _ => return None,
    })
}

/// The Vulkan format fetching a plain-integer guest
/// attribute as an integer, for a module the link declared
/// integer-typed, or `None` outside GXM 0..3 and 1..=4
/// components. Separate from [`native_vertex_format`], as
/// on the wgpu chain: these deliver `u32`/`i32` and are
/// legal only against the matching shader input, while
/// the scaled spellings there deliver `f32`. Vulkan spells
/// every width, so no lane is fetched wider than bound.
pub(super) fn integer_vertex_format(gxm_format: u8, components: u8) -> Option<vk::Format> {
    use vk::Format as F;
    Some(match (gxm_format, components) {
        (0, 1) => F::R8_UINT,
        (0, 2) => F::R8G8_UINT,
        (0, 3) => F::R8G8B8_UINT,
        (0, 4) => F::R8G8B8A8_UINT,
        (1, 1) => F::R8_SINT,
        (1, 2) => F::R8G8_SINT,
        (1, 3) => F::R8G8B8_SINT,
        (1, 4) => F::R8G8B8A8_SINT,
        (2, 1) => F::R16_UINT,
        (2, 2) => F::R16G16_UINT,
        (2, 3) => F::R16G16B16_UINT,
        (2, 4) => F::R16G16B16A16_UINT,
        (3, 1) => F::R16_SINT,
        (3, 2) => F::R16G16_SINT,
        (3, 3) => F::R16G16B16_SINT,
        (3, 4) => F::R16G16B16A16_SINT,
        _ => return None,
    })
}

/// Bytes one packed attribute occupies: the guest bytes
/// whole where it fetches natively, the repacked lane
/// otherwise. A function of the format alone, so pipeline
/// creation derives the row stride from the key's layout
/// exactly as planning packed it.
pub(super) fn packed_attr_bytes(format: vk::Format) -> u32 {
    use vk::Format as F;
    match format {
        F::R8_USCALED | F::R8_SSCALED | F::R8_UNORM | F::R8_SNORM | F::R8_UINT | F::R8_SINT => 1,
        F::R8G8_USCALED
        | F::R8G8_SSCALED
        | F::R8G8_UNORM
        | F::R8G8_SNORM
        | F::R16_USCALED
        | F::R16_SSCALED
        | F::R16_UNORM
        | F::R16_SNORM
        | F::R16_SFLOAT
        | F::R8G8_UINT
        | F::R8G8_SINT
        | F::R16_UINT
        | F::R16_SINT => 2,
        F::R8G8B8_USCALED
        | F::R8G8B8_SSCALED
        | F::R8G8B8_UNORM
        | F::R8G8B8_SNORM
        | F::R8G8B8_UINT
        | F::R8G8B8_SINT => 3,
        F::R8G8B8A8_USCALED
        | F::R8G8B8A8_SSCALED
        | F::R8G8B8A8_UNORM
        | F::R8G8B8A8_SNORM
        | F::R16G16_USCALED
        | F::R16G16_SSCALED
        | F::R16G16_UNORM
        | F::R16G16_SNORM
        | F::R16G16_SFLOAT
        | F::R32_SFLOAT
        | F::R8G8B8A8_UINT
        | F::R8G8B8A8_SINT
        | F::R16G16_UINT
        | F::R16G16_SINT => 4,
        F::R16G16B16_USCALED
        | F::R16G16B16_SSCALED
        | F::R16G16B16_UNORM
        | F::R16G16B16_SNORM
        | F::R16G16B16_SFLOAT
        | F::R16G16B16_UINT
        | F::R16G16B16_SINT => 6,
        F::R16G16B16A16_USCALED
        | F::R16G16B16A16_SSCALED
        | F::R16G16B16A16_UNORM
        | F::R16G16B16A16_SNORM
        | F::R16G16B16A16_SFLOAT
        | F::R32G32_SFLOAT
        | F::R16G16B16A16_UINT
        | F::R16G16B16A16_SINT => 8,
        F::R32G32B32_SFLOAT => 12,
        // The repacked lane, and anything unlisted: a full
        // vec4<f32> is the only other spelling packed.
        _ => 16,
    }
}

/// The packed row stride for a layout: each attribute at
/// a four-aligned offset, the row four-aligned whole. No
/// attribute keeps the zero vec4 row it always had.
pub(super) fn packed_stride_of(attrs: impl Iterator<Item = (u32, vk::Format)>) -> u32 {
    let mut end = 0u32;
    let mut any = false;
    for (offset, format) in attrs {
        any = true;
        end = end.max(offset + packed_attr_bytes(format));
    }
    if any {
        end.next_multiple_of(4)
    } else {
        16
    }
}

/// Spell one draw's packed row: each linked attribute
/// native where the fetch is exact and this device
/// fetches the format from a vertex buffer, the repacked
/// lane otherwise, at four-aligned offsets in linked
/// order. Returns the layout and the row stride.
pub(super) fn pack_vertex_layout(
    guest_attrs: &[GuestAttr],
    fetchable: impl Fn(vk::Format) -> bool,
) -> (Vec<PackedAttr>, u32) {
    let mut packed = Vec::with_capacity(guest_attrs.len());
    let mut offset = 0u32;
    for (guest, fill, observed, int_fetch, guest_components) in guest_attrs {
        let native = guest.and_then(|guest| {
            let components = guest.components.min(4);
            if components == 0 {
                return None;
            }
            // An integer-typed attribute is already
            // decided, and it is not optional: the module
            // declares an integer input, so the row binds
            // the integer format of the guest's own width
            // or the integer repacked lane below. The
            // surplus lanes are baked constants, so no
            // fill question stands either.
            if int_fetch.is_some() {
                let format = integer_vertex_format(guest.gxm_format, components)?;
                return fetchable(format).then_some((format, packed_attr_bytes(format)));
            }
            // The fetch fills absent components with
            // (0, 0, 0, 1). A surplus lane something reads
            // at any other fill is the repack's to spell,
            // unless the module bakes that lane's constant
            // and never reads the fetch at all; a lane
            // nothing reads takes the fetch's fill
            // whatever the linker named, as on the wgpu
            // chain's passthrough gate.
            let baked = guest_components.is_some_and(|bound| bound >= components as u32);
            let fill_is_fetch = baked
                || (components as usize..4).all(|c| {
                    !observed[c]
                        || fill[c].to_bits() == [0.0f32, 0.0, 0.0, 1.0][c].to_bits()
                });
            if !fill_is_fetch {
                return None;
            }
            let format = native_vertex_format(guest.gxm_format, components)?;
            fetchable(format).then_some((format, packed_attr_bytes(format)))
        });
        let (format, raw) = match native {
            Some((format, bytes)) => (format, Some(bytes)),
            // The repacked lane spells the module's input
            // type: an integer input binds an integer lane
            // of whole words, converted in the shader,
            // where a float lane would be refused whole.
            None => (
                match int_fetch {
                    Some(true) => vk::Format::R32G32B32A32_SINT,
                    Some(false) => vk::Format::R32G32B32A32_UINT,
                    None => vk::Format::R32G32B32A32_SFLOAT,
                },
                None,
            ),
        };
        packed.push(PackedAttr {
            offset,
            format,
            raw,
        });
        offset += packed_attr_bytes(format).next_multiple_of(4);
    }
    let stride = packed_stride_of(packed.iter().map(|a| (a.offset, a.format)));
    (packed, stride)
}

/// Write the packed vertices into `dst`, every byte
/// whole: a native attribute copies its guest bytes, the
/// repacked lane converts component by component with the
/// fill above the guest count and whole where nothing is
/// bound, and the alignment gaps between attributes zero.
/// A guest read past the stream's end zero-fills whole
/// components, as the component read it replaces did: a
/// component the stream cuts in half reads zero, never
/// its surviving bytes.
pub(super) fn repack_vertices_into(
    dst: &mut [u8],
    vertices: &[u8],
    guest_stride: usize,
    guest_attrs: &[GuestAttr],
    packed: &[PackedAttr],
    packed_stride: u32,
) {
    let stride = packed_stride as usize;
    debug_assert_eq!(dst.len() % stride, 0);
    debug_assert_eq!(guest_attrs.len(), packed.len());
    dst.fill(0);
    for (vertex, out) in dst.chunks_exact_mut(stride).enumerate() {
        let base = vertex * guest_stride;
        for ((guest, fill, ..), attr) in guest_attrs.iter().zip(packed) {
            let at = attr.offset as usize;
            match (guest, attr.raw) {
                (Some(guest), Some(bytes)) => {
                    let bytes = bytes as usize;
                    let start = base + guest.offset as usize;
                    let component = bytes / guest.components.clamp(1, 4) as usize;
                    let whole = vertices
                        .len()
                        .saturating_sub(start)
                        .min(bytes)
                        / component
                        * component;
                    if whole > 0 {
                        out[at..at + whole]
                            .copy_from_slice(&vertices[start..start + whole]);
                    }
                }
                // The integer repacked lane: whole words
                // the shader converts with `f32()`, the
                // guest's integer widened exactly and the
                // surplus lanes at their fill, as the float
                // lane spells them. A component the stream
                // cuts reads zero whole, as the component
                // read does.
                _ if matches!(
                    attr.format,
                    vk::Format::R32G32B32A32_UINT | vk::Format::R32G32B32A32_SINT
                ) =>
                {
                    for component in 0..4 {
                        let value: i32 = match guest {
                            Some(guest) if component < guest.components.min(4) as usize => {
                                let at = base + guest.offset as usize;
                                match guest.gxm_format {
                                    0 => vertices.get(at + component).map_or(0, |b| *b as i32),
                                    1 => vertices
                                        .get(at + component)
                                        .map_or(0, |b| *b as i8 as i32),
                                    2 => vertices
                                        .get(at + component * 2..at + component * 2 + 2)
                                        .map_or(0, |s| {
                                            u16::from_le_bytes([s[0], s[1]]) as i32
                                        }),
                                    3 => vertices
                                        .get(at + component * 2..at + component * 2 + 2)
                                        .map_or(0, |s| {
                                            u16::from_le_bytes([s[0], s[1]]) as i16 as i32
                                        }),
                                    _ => 0,
                                }
                            }
                            // The fill is the linker's 0.0 or
                            // 1.0, exact as a word.
                            _ => fill[component] as i32,
                        };
                        let lane = at + component * 4;
                        out[lane..lane + 4].copy_from_slice(&value.to_le_bytes());
                    }
                }
                _ => {
                    for component in 0..4 {
                        let value = match guest {
                            Some(guest) if component < guest.components.min(4) as usize => {
                                read_attr_component(
                                    vertices,
                                    base + guest.offset as usize,
                                    guest.gxm_format,
                                    component,
                                )
                            }
                            _ => fill[component],
                        };
                        let lane = at + component * 4;
                        out[lane..lane + 4].copy_from_slice(&value.to_le_bytes());
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What the Vulkan vertex stage fetches for one
    /// component of a native format, written from the
    /// format definitions rather than from the repack's
    /// component read, so the two are independent readings
    /// that have to agree.
    fn vulkan_fetch(format: vk::Format, bytes: &[u8], c: usize) -> f32 {
        use vk::Format as F;
        let u16at = |o: usize| u16::from_le_bytes([bytes[o], bytes[o + 1]]);
        // Component width by format family.
        let width = match format {
            F::R8_USCALED
            | F::R8G8_USCALED
            | F::R8G8B8_USCALED
            | F::R8G8B8A8_USCALED
            | F::R8_SSCALED
            | F::R8G8_SSCALED
            | F::R8G8B8_SSCALED
            | F::R8G8B8A8_SSCALED
            | F::R8_UNORM
            | F::R8G8_UNORM
            | F::R8G8B8_UNORM
            | F::R8G8B8A8_UNORM
            | F::R8_SNORM
            | F::R8G8_SNORM
            | F::R8G8B8_SNORM
            | F::R8G8B8A8_SNORM => 1,
            F::R32_SFLOAT | F::R32G32_SFLOAT | F::R32G32B32_SFLOAT | F::R32G32B32A32_SFLOAT => 4,
            _ => 2,
        };
        let o = c * width;
        match format {
            // Scaled: the integer widened to float.
            F::R8_USCALED | F::R8G8_USCALED | F::R8G8B8_USCALED | F::R8G8B8A8_USCALED => {
                bytes[o] as f32
            }
            F::R8_SSCALED | F::R8G8_SSCALED | F::R8G8B8_SSCALED | F::R8G8B8A8_SSCALED => {
                bytes[o] as i8 as f32
            }
            F::R16_USCALED
            | F::R16G16_USCALED
            | F::R16G16B16_USCALED
            | F::R16G16B16A16_USCALED => u16at(o) as f32,
            F::R16_SSCALED
            | F::R16G16_SSCALED
            | F::R16G16B16_SSCALED
            | F::R16G16B16A16_SSCALED => u16at(o) as i16 as f32,
            // Unorm divides by the maximum; snorm by the
            // maximum positive, clamped at -1.
            F::R8_UNORM | F::R8G8_UNORM | F::R8G8B8_UNORM | F::R8G8B8A8_UNORM => {
                bytes[o] as f32 / 255.0
            }
            F::R8_SNORM | F::R8G8_SNORM | F::R8G8B8_SNORM | F::R8G8B8A8_SNORM => {
                (bytes[o] as i8 as f32 / 127.0).max(-1.0)
            }
            F::R16_UNORM | F::R16G16_UNORM | F::R16G16B16_UNORM | F::R16G16B16A16_UNORM => {
                u16at(o) as f32 / 65535.0
            }
            F::R16_SNORM | F::R16G16_SNORM | F::R16G16B16_SNORM | F::R16G16B16A16_SNORM => {
                (u16at(o) as i16 as f32 / 32767.0).max(-1.0)
            }
            F::R16_SFLOAT
            | F::R16G16_SFLOAT
            | F::R16G16B16_SFLOAT
            | F::R16G16B16A16_SFLOAT => crate::gxm::half_to_f32(u16at(o)),
            F::R32_SFLOAT | F::R32G32_SFLOAT | F::R32G32B32_SFLOAT | F::R32G32B32A32_SFLOAT => {
                f32::from_le_bytes(bytes[o..o + 4].try_into().expect("four bytes"))
            }
            other => panic!("{other:?} is mapped but this test does not model it"),
        }
    }

    /// Every mapped (guest format, components) fetches
    /// what the repack would have written, for every
    /// 8-bit code, every 16-bit code, and the awkward
    /// 32-bit words.
    #[test]
    fn native_fetch_matches_the_repack() {
        let patterns: Vec<Vec<u8>> = (0..=255u32)
            .map(|b| vec![b as u8, (b ^ 0xa5) as u8, (b + 1) as u8, (b ^ 0x80) as u8])
            .chain((0..=65535u32).map(|v| {
                let [lo, hi] = (v as u16).to_le_bytes();
                vec![lo, hi, hi ^ 0xa5, lo ^ 0x80, lo, hi, hi, lo]
            }))
            .chain([
                1.5f32.to_le_bytes().to_vec(),
                (-0.0f32).to_le_bytes().to_vec(),
                vec![0xff, 0xff, 0xff, 0xff],
                vec![0x00, 0x00, 0x80, 0x7f],
            ])
            .collect();
        for gxm_format in 0..=10u8 {
            for components in 1..=4u8 {
                let format = native_vertex_format(gxm_format, components)
                    .expect("every guest format maps at every width");
                let component_bytes = match gxm_format {
                    0 | 1 | 4 | 5 => 1,
                    2 | 3 | 6 | 7 | 8 => 2,
                    _ => 4,
                };
                assert_eq!(
                    packed_attr_bytes(format) as usize,
                    component_bytes * components as usize,
                    "guest format {gxm_format} x{components}"
                );
                for bytes in &patterns {
                    if bytes.len() < packed_attr_bytes(format) as usize {
                        continue;
                    }
                    for c in 0..components as usize {
                        let fetched = vulkan_fetch(format, bytes, c);
                        let repacked = read_attr_component(bytes, 0, gxm_format, c);
                        assert_eq!(
                            fetched.to_bits(),
                            repacked.to_bits(),
                            "guest format {gxm_format} x{components} component {c} bytes {bytes:02x?}"
                        );
                    }
                }
            }
        }
        assert_eq!(native_vertex_format(11, 4), None);
        assert_eq!(native_vertex_format(9, 0), None);
        assert_eq!(native_vertex_format(9, 5), None);
        // The integer spellings beside them: fetched as
        // an integer and converted in the shader, which
        // is the widening the repack spells, for every
        // code of every plain-integer format and width.
        for gxm_format in 0..=3u8 {
            for components in 1..=4u8 {
                let format = integer_vertex_format(gxm_format, components)
                    .expect("every plain-integer format maps at every width");
                let component_bytes = if gxm_format < 2 { 1 } else { 2 };
                assert_eq!(
                    packed_attr_bytes(format) as usize,
                    component_bytes * components as usize,
                    "guest format {gxm_format} x{components}"
                );
                for bytes in &patterns {
                    if bytes.len() < packed_attr_bytes(format) as usize {
                        continue;
                    }
                    for c in 0..components as usize {
                        let o = c * component_bytes;
                        let fetched = match gxm_format {
                            0 => bytes[o] as f32,
                            1 => bytes[o] as i8 as f32,
                            2 => u16::from_le_bytes([bytes[o], bytes[o + 1]]) as f32,
                            _ => u16::from_le_bytes([bytes[o], bytes[o + 1]]) as i16 as f32,
                        };
                        let repacked = read_attr_component(bytes, 0, gxm_format, c);
                        assert_eq!(
                            fetched.to_bits(),
                            repacked.to_bits(),
                            "integer guest format {gxm_format} x{components} component {c} bytes {bytes:02x?}"
                        );
                    }
                }
            }
        }
        assert_eq!(integer_vertex_format(4, 4), None);
        assert_eq!(integer_vertex_format(0, 0), None);
        assert_eq!(integer_vertex_format(0, 5), None);
    }

    fn guest(gxm_format: u8, components: u8, offset: u16) -> Option<GxpAttr> {
        Some(GxpAttr {
            reg_index: 0,
            offset,
            gxm_format,
            components,
        })
    }

    /// The packed spelling: native where exact, the
    /// repacked lane where the fill, the binding or the
    /// device says otherwise, offsets four-aligned.
    #[test]
    fn packed_layout_spells_native_where_exact() {
        // Position f32x3, uv f16x2, colour u8n x4,
        // normal s8n x3: 12 + 4 + 4 + 4 (3 padded to the
        // alignment) = 24 against the repack's 64.
        let attrs = [
            (guest(9, 3, 0), [0.0, 0.0, 1.0, 1.0], [true, true, true, false], None, None),
            (guest(8, 2, 12), [0.0, 0.0, 1.0, 1.0], [true, true, false, false], None, None),
            (guest(4, 4, 16), [0.0; 4], [true; 4], None, None),
            (guest(5, 3, 20), [0.0, 0.0, 0.0, 1.0], [true; 4], None, None),
        ];
        let (packed, stride) = pack_vertex_layout(&attrs, |_| true);
        assert_eq!(stride, 24);
        assert_eq!(
            packed.iter().map(|a| (a.offset, a.raw)).collect::<Vec<_>>(),
            [(0, Some(12)), (12, Some(4)), (16, Some(4)), (20, Some(3))]
        );
        // A surplus fill the fetch cannot spell, an
        // unbound attribute and a format the device cannot
        // fetch each keep the repacked lane.
        let attrs = [
            (guest(9, 2, 0), [0.0, 0.0, 0.5, 1.0], [true; 4], None, None),
            (None, [0.25, 0.5, 0.75, 1.0], [true; 4], None, None),
            (guest(0, 4, 8), [0.0; 4], [true; 4], None, None),
        ];
        let (packed, stride) =
            pack_vertex_layout(&attrs, |f| f != vk::Format::R8G8B8A8_USCALED);
        assert_eq!(stride, 48);
        assert!(packed.iter().all(|a| a.raw.is_none()));
        // The same surplus fill with the lane baked into
        // the module, and a plain-integer attribute the
        // module declares integer-typed: both fetch
        // natively at the guest's own width, the integer
        // through its integer format, not the scaled one.
        let attrs = [
            (guest(9, 2, 0), [0.0, 0.0, 0.5, 1.0], [true; 4], None, Some(2)),
            (
                guest(0, 3, 8),
                [0.0, 0.0, 0.0, 1.0],
                [true; 4],
                Some(false),
                Some(3),
            ),
            (
                guest(3, 2, 12),
                [0.0, 0.0, 1.0, 1.0],
                [true; 4],
                Some(true),
                Some(2),
            ),
        ];
        let (packed, stride) = pack_vertex_layout(&attrs, |_| true);
        assert_eq!(stride, 16);
        assert_eq!(
            packed
                .iter()
                .map(|a| (a.offset, a.format, a.raw))
                .collect::<Vec<_>>(),
            [
                (0, vk::Format::R32G32_SFLOAT, Some(8)),
                (8, vk::Format::R8G8B8_UINT, Some(3)),
                (12, vk::Format::R16G16_SINT, Some(4)),
            ]
        );
        // An integer format this device cannot fetch
        // keeps an integer repacked lane of whole words,
        // never the float lane its input cannot bind.
        let (packed, stride) = pack_vertex_layout(&attrs[1..], |_| false);
        assert_eq!(stride, 32);
        assert_eq!(
            packed.iter().map(|a| a.format).collect::<Vec<_>>(),
            [
                vk::Format::R32G32B32A32_UINT,
                vk::Format::R32G32B32A32_SINT
            ]
        );
        assert!(packed.iter().all(|a| a.raw.is_none()));
        // No attribute: the zero vec4 row.
        let (packed, stride) = pack_vertex_layout(&[], |_| true);
        assert!(packed.is_empty());
        assert_eq!(stride, 16);
    }

    /// The packed bytes: guest bytes whole at their
    /// offsets, gaps zero, a stream cut mid-component
    /// zero-filling that component whole.
    #[test]
    fn packed_bytes_copy_guest_bytes_whole() {
        // Two vertices, guest stride 8: colour u8n x4 at
        // 0, uv f16x2 at 4. The second vertex's uv is cut
        // by the stream's end after one byte.
        let vertices: Vec<u8> = vec![
            10, 20, 30, 40, 0x00, 0x3c, 0x00, 0x40, // vertex 0
            50, 60, 70, 80, 0x00, // vertex 1, cut
        ];
        let attrs = [
            (guest(4, 4, 0), [0.0; 4], [true; 4], None, None),
            (guest(8, 2, 4), [0.0, 0.0, 1.0, 1.0], [true, true, false, false], None, None),
        ];
        let (packed, stride) = pack_vertex_layout(&attrs, |_| true);
        assert_eq!(stride, 8);
        let mut dst = vec![0xffu8; 2 * stride as usize];
        repack_vertices_into(&mut dst, &vertices, 8, &attrs, &packed, stride);
        assert_eq!(
            dst,
            [
                10, 20, 30, 40, 0x00, 0x3c, 0x00, 0x40, //
                50, 60, 70, 80, 0, 0, 0, 0,
            ]
        );
        // The integer repacked lane: guest integers
        // widened to whole words, surplus lanes at their
        // fill, a stream cut mid-component zero whole.
        // One vertex, guest stride 6: s16 x2 at 0, u8 x2
        // at 4, the second u8 cut by the stream's end.
        let vertices: Vec<u8> = vec![0x00, 0x80, 0xff, 0x7f, 200];
        let attrs = [
            (
                guest(3, 2, 0),
                [0.0, 0.0, 1.0, 1.0],
                [true; 4],
                Some(true),
                Some(2),
            ),
            (
                guest(0, 2, 4),
                [0.0, 0.0, 0.0, 1.0],
                [true; 4],
                Some(false),
                Some(2),
            ),
        ];
        let (packed, stride) = pack_vertex_layout(&attrs, |_| false);
        assert_eq!(stride, 32);
        let mut dst = vec![0xffu8; stride as usize];
        repack_vertices_into(&mut dst, &vertices, 6, &attrs, &packed, stride);
        let words: Vec<i32> = dst
            .chunks_exact(4)
            .map(|word| i32::from_le_bytes(word.try_into().expect("four bytes")))
            .collect();
        assert_eq!(words, [-32768, 32767, 1, 1, 200, 0, 0, 1]);
    }
    /// Old spelling against new, priced on the host:
    /// 100k vertices of position f32x3, uv f16x2, colour
    /// u8n x4, normal s8n x3 in a 24-byte guest row. The
    /// repacked lane spelling is the same pack with no
    /// format fetchable, which is the row every draw
    /// packed before. Run with `--ignored --nocapture`.
    #[test]
    #[ignore = "host bench, run explicitly"]
    fn bench_native_against_repacked() {
        let attrs = [
            (guest(9, 3, 0), [0.0, 0.0, 1.0, 1.0], [true, true, true, false], None, None),
            (guest(8, 2, 12), [0.0, 0.0, 1.0, 1.0], [true, true, false, false], None, None),
            (guest(4, 4, 16), [0.0; 4], [true; 4], None, None),
            (guest(5, 3, 20), [0.0, 0.0, 0.0, 1.0], [true; 4], None, None),
        ];
        let vertices: Vec<u8> = (0..100_000u32)
            .flat_map(|v| {
                let mut row = [0u8; 24];
                row[0..4].copy_from_slice(&(v as f32 * 0.001).to_le_bytes());
                row[4..8].copy_from_slice(&1.5f32.to_le_bytes());
                row[8..12].copy_from_slice(&(-2.5f32).to_le_bytes());
                row[12..16].copy_from_slice(&[0x00, 0x3c, 0x00, 0x40]);
                row[16..20].copy_from_slice(&[10, 20, 30, 255]);
                row[20..23].copy_from_slice(&[127, 0x80, 64]);
                row
            })
            .collect();
        for (name, fetchable) in [("repacked", false), ("native", true)] {
            let (packed, stride) = pack_vertex_layout(&attrs, |_| fetchable);
            let mut dst = vec![0u8; 100_000 * stride as usize];
            let started = std::time::Instant::now();
            let rounds = 20;
            for _ in 0..rounds {
                repack_vertices_into(&mut dst, &vertices, 24, &attrs, &packed, stride);
                std::hint::black_box(&dst);
            }
            let each = started.elapsed() / rounds;
            println!(
                "{name}: stride {stride} B/vertex, {} B packed, {each:?} a pack",
                dst.len()
            );
        }
        // The shape the guest layout in the link unlocks:
        // position f32x3, a colour the guest binds f32x2
        // under an identity surplus fill, and a plain
        // U8 x2 index attribute, in a 22-byte guest row.
        // The old spelling is the same attributes with
        // the link told nothing - the colour's fill keeps
        // its repacked lane and the integer attribute
        // fetches scaled - against the baked and integer
        // spellings the link now declares.
        let narrow = |told: bool| {
            [
                (
                    guest(9, 3, 0),
                    [0.0, 0.0, 0.0, 1.0],
                    [true; 4],
                    None,
                    told.then_some(3),
                ),
                (
                    guest(9, 2, 12),
                    [0.0, 0.0, 1.0, 1.0],
                    [true; 4],
                    None,
                    told.then_some(2),
                ),
                (
                    guest(0, 2, 20),
                    [0.0, 0.0, 0.0, 1.0],
                    [true; 4],
                    told.then_some(false),
                    told.then_some(2),
                ),
            ]
        };
        let vertices: Vec<u8> = (0..100_000u32)
            .flat_map(|v| {
                let mut row = [0u8; 24];
                row[0..4].copy_from_slice(&(v as f32 * 0.001).to_le_bytes());
                row[4..8].copy_from_slice(&1.5f32.to_le_bytes());
                row[8..12].copy_from_slice(&(-2.5f32).to_le_bytes());
                row[12..16].copy_from_slice(&0.5f32.to_le_bytes());
                row[16..20].copy_from_slice(&0.25f32.to_le_bytes());
                row[20] = (v % 251) as u8;
                row[21] = 7;
                row
            })
            .collect();
        for (name, told) in [("layout withheld", false), ("layout in link", true)] {
            let attrs = narrow(told);
            let (packed, stride) = pack_vertex_layout(&attrs, |_| true);
            let mut dst = vec![0u8; 100_000 * stride as usize];
            let started = std::time::Instant::now();
            let rounds = 20;
            for _ in 0..rounds {
                repack_vertices_into(&mut dst, &vertices, 24, &attrs, &packed, stride);
                std::hint::black_box(&dst);
            }
            let each = started.elapsed() / rounds;
            println!(
                "{name}: stride {stride} B/vertex, {} B packed, {each:?} a pack",
                dst.len()
            );
        }
    }

}
