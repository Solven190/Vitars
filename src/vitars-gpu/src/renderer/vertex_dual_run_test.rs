//! Dual-run vertex shapes, written from zero for the
//! refounded renderer: the same linked attributes through
//! the proven pack and through `vertex`, comparing the
//! layout spelling, the packed bytes and the clamped index
//! bytes exactly, the ring placement against the proven
//! arena sequence, and pixels on lavapipe where a shape
//! records. A difference here is a graphics difference,
//! never averaged away.

use ash::vk;
use vitars_platform::gpu::GxpAttr;

use super::*;
use crate::vulkan::draw::{index_bind, vertex_bind};
use crate::vulkan::scene_draw_shape::{
    clamp_indices_into, integer_vertex_format, native_vertex_format,
};
use crate::vulkan::scene_draw_vertex_pack::{pack_vertex_layout, repack_vertices_into};
use crate::vulkan::scene_plan_spares::{GuestAttr, arena_reserve_filled};
use crate::vulkan::shader::wgsl_to_spirv;

/// The Vulkan format one refounded fetch spelling names,
/// written from the format definitions so the comparison
/// against the proven spelling is two readings agreeing.
fn vk_format(format: FetchFormat) -> vk::Format {
    use FetchKind as K;
    use vk::Format as F;
    match (format.kind, format.component_bytes, format.components) {
        (K::ScaledUnsigned, 1, 1) => F::R8_USCALED,
        (K::ScaledUnsigned, 1, 2) => F::R8G8_USCALED,
        (K::ScaledUnsigned, 1, 3) => F::R8G8B8_USCALED,
        (K::ScaledUnsigned, 1, 4) => F::R8G8B8A8_USCALED,
        (K::ScaledSigned, 1, 1) => F::R8_SSCALED,
        (K::ScaledSigned, 1, 2) => F::R8G8_SSCALED,
        (K::ScaledSigned, 1, 3) => F::R8G8B8_SSCALED,
        (K::ScaledSigned, 1, 4) => F::R8G8B8A8_SSCALED,
        (K::ScaledUnsigned, 2, 1) => F::R16_USCALED,
        (K::ScaledUnsigned, 2, 2) => F::R16G16_USCALED,
        (K::ScaledUnsigned, 2, 3) => F::R16G16B16_USCALED,
        (K::ScaledUnsigned, 2, 4) => F::R16G16B16A16_USCALED,
        (K::ScaledSigned, 2, 1) => F::R16_SSCALED,
        (K::ScaledSigned, 2, 2) => F::R16G16_SSCALED,
        (K::ScaledSigned, 2, 3) => F::R16G16B16_SSCALED,
        (K::ScaledSigned, 2, 4) => F::R16G16B16A16_SSCALED,
        (K::Unorm, 1, 1) => F::R8_UNORM,
        (K::Unorm, 1, 2) => F::R8G8_UNORM,
        (K::Unorm, 1, 3) => F::R8G8B8_UNORM,
        (K::Unorm, 1, 4) => F::R8G8B8A8_UNORM,
        (K::Snorm, 1, 1) => F::R8_SNORM,
        (K::Snorm, 1, 2) => F::R8G8_SNORM,
        (K::Snorm, 1, 3) => F::R8G8B8_SNORM,
        (K::Snorm, 1, 4) => F::R8G8B8A8_SNORM,
        (K::Unorm, 2, 1) => F::R16_UNORM,
        (K::Unorm, 2, 2) => F::R16G16_UNORM,
        (K::Unorm, 2, 3) => F::R16G16B16_UNORM,
        (K::Unorm, 2, 4) => F::R16G16B16A16_UNORM,
        (K::Snorm, 2, 1) => F::R16_SNORM,
        (K::Snorm, 2, 2) => F::R16G16_SNORM,
        (K::Snorm, 2, 3) => F::R16G16B16_SNORM,
        (K::Snorm, 2, 4) => F::R16G16B16A16_SNORM,
        (K::Float16, 2, 1) => F::R16_SFLOAT,
        (K::Float16, 2, 2) => F::R16G16_SFLOAT,
        (K::Float16, 2, 3) => F::R16G16B16_SFLOAT,
        (K::Float16, 2, 4) => F::R16G16B16A16_SFLOAT,
        (K::Float32, 4, 1) => F::R32_SFLOAT,
        (K::Float32, 4, 2) => F::R32G32_SFLOAT,
        (K::Float32, 4, 3) => F::R32G32B32_SFLOAT,
        (K::Float32, 4, 4) => F::R32G32B32A32_SFLOAT,
        (K::Uint, 1, 1) => F::R8_UINT,
        (K::Uint, 1, 2) => F::R8G8_UINT,
        (K::Uint, 1, 3) => F::R8G8B8_UINT,
        (K::Uint, 1, 4) => F::R8G8B8A8_UINT,
        (K::Sint, 1, 1) => F::R8_SINT,
        (K::Sint, 1, 2) => F::R8G8_SINT,
        (K::Sint, 1, 3) => F::R8G8B8_SINT,
        (K::Sint, 1, 4) => F::R8G8B8A8_SINT,
        (K::Uint, 2, 1) => F::R16_UINT,
        (K::Uint, 2, 2) => F::R16G16_UINT,
        (K::Uint, 2, 3) => F::R16G16B16_UINT,
        (K::Uint, 2, 4) => F::R16G16B16A16_UINT,
        (K::Sint, 2, 1) => F::R16_SINT,
        (K::Sint, 2, 2) => F::R16G16_SINT,
        (K::Sint, 2, 3) => F::R16G16B16_SINT,
        (K::Sint, 2, 4) => F::R16G16B16A16_SINT,
        (K::RepackedFloat, 4, 4) => F::R32G32B32A32_SFLOAT,
        (K::RepackedUint, 4, 4) => F::R32G32B32A32_UINT,
        (K::RepackedSint, 4, 4) => F::R32G32B32A32_SINT,
        other => panic!("unspelled fetch format {other:?}"),
    }
}

fn limits() -> VertexLimits {
    VertexLimits {
        max_attributes: 16,
        max_binding_stride: 2048,
        max_attribute_offset: 2047,
        max_draw_indexed_index_value: (1 << 24) - 1,
    }
}

fn linked(
    location: u32,
    base_lane: u32,
    fill: [f32; 4],
    observed: [bool; 4],
    int_fetch: Option<bool>,
    guest_components: Option<u32>,
) -> LinkedAttribute {
    LinkedAttribute {
        location,
        base_lane,
        fill,
        observed,
        int_fetch,
        guest_components,
    }
}

fn guest(reg_index: u16, offset: u16, gxm_format: u8, components: u8) -> GxpAttr {
    GxpAttr {
        reg_index,
        offset,
        gxm_format,
        components,
    }
}

/// The proven pack's input for the same shape, composed as
/// its state plan composes it: the guest binding at each
/// linked attribute's base lane, beside its fill.
fn proven_attrs(linked: &[LinkedAttribute], guest: &[GxpAttr]) -> Vec<GuestAttr> {
    linked
        .iter()
        .map(|attr| GuestAttr {
            guest: guest
                .iter()
                .find(|g| u32::from(g.reg_index) == attr.base_lane)
                .copied(),
            fill: attr.fill,
            observed: attr.observed,
            int_fetch: attr.int_fetch,
            guest_components: attr.guest_components,
        })
        .collect()
}

/// One shape through both packs: layout spelling and packed
/// bytes exact, under one fetchability answer.
fn assert_same_pack(
    name: &str,
    linked: &[LinkedAttribute],
    guest: &[GxpAttr],
    vertices: &[u8],
    guest_stride: usize,
    fetchable: impl Fn(vk::Format) -> bool + Copy,
) -> VertexLayout {
    let layout = judge_layout(linked.iter().copied(), guest, limits(), |format| {
        fetchable(vk_format(format))
    })
    .unwrap_or_else(|refusal| panic!("{name} refused: {refusal:?}"));
    let proven = proven_attrs(linked, guest);
    let (packed, stride) = pack_vertex_layout(&proven, fetchable);
    assert_eq!(layout.stride, stride, "{name} stride");
    assert_eq!(layout.attributes.len(), packed.len(), "{name} count");
    for (mine, theirs) in layout.attributes.iter().zip(&packed) {
        assert_eq!(mine.offset, theirs.offset, "{name} offset");
        assert_eq!(vk_format(mine.format), theirs.format, "{name} format");
        assert_eq!(mine.raw_bytes(), theirs.raw, "{name} raw bytes");
    }
    let rows = vertices.len() / guest_stride;
    let mut mine = vec![0xffu8; rows * layout.stride as usize];
    pack_into(&mut mine, vertices, guest_stride, &layout);
    let mut theirs = vec![0xffu8; rows * stride as usize];
    repack_vertices_into(
        &mut theirs,
        vertices,
        guest_stride,
        &proven,
        &packed,
        stride,
    );
    assert_eq!(mine, theirs, "{name} packed bytes differ");
    layout
}

#[test]
fn every_format_spelling_matches_the_proven_table() {
    for format in 0..=11u8 {
        for components in 0..=5u8 {
            assert_eq!(
                native_format(format, components).map(vk_format),
                native_vertex_format(format, components),
                "native format {format} x{components}"
            );
            assert_eq!(
                integer_format(format, components).map(vk_format),
                integer_vertex_format(format, components),
                "integer format {format} x{components}"
            );
        }
    }
}

#[test]
fn pack_shapes_match_the_proven_pack_exactly() {
    // Position f32x3, uv f16x2, colour u8n x4, normal
    // s8n x3 in a 24-byte guest row, the stream cut inside
    // the last vertex.
    let shape = [
        linked(
            0,
            0,
            [0.0, 0.0, 1.0, 1.0],
            [true, true, true, false],
            None,
            None,
        ),
        linked(
            1,
            3,
            [0.0, 0.0, 1.0, 1.0],
            [true, true, false, false],
            None,
            None,
        ),
        linked(2, 5, [0.0; 4], [true; 4], None, None),
        linked(3, 9, [0.0, 0.0, 0.0, 1.0], [true; 4], None, None),
    ];
    let bindings = [
        guest(0, 0, 9, 3),
        guest(3, 12, 8, 2),
        guest(5, 16, 4, 4),
        guest(9, 20, 5, 3),
    ];
    let mut vertices: Vec<u8> = (0..3u8)
        .flat_map(|v| {
            let mut row = [0u8; 24];
            row[0..4].copy_from_slice(&(f32::from(v) * 0.25).to_le_bytes());
            row[4..8].copy_from_slice(&1.5f32.to_le_bytes());
            row[8..12].copy_from_slice(&(-2.5f32).to_le_bytes());
            row[12..16].copy_from_slice(&[0x00, 0x3c, 0x00, 0x40]);
            row[16..20].copy_from_slice(&[10, 20, 30, 255]);
            row[20..23].copy_from_slice(&[127, 0x80, 64]);
            row
        })
        .collect();
    vertices.truncate(24 * 2 + 21);
    let layout = assert_same_pack("native mix", &shape, &bindings, &vertices, 24, |_| true);
    assert_eq!(layout.stride, 24);
    // Nothing fetchable: every lane repacked.
    let layout = assert_same_pack("repacked mix", &shape, &bindings, &vertices, 24, |_| false);
    assert_eq!(layout.stride, 64);

    // A surplus fill the fetch cannot spell, an unbound
    // attribute, a zero component count and a format the
    // device cannot fetch each keep the repacked lane; the
    // same fill baked, and an unobserved surplus lane, fetch
    // natively.
    let shape = [
        linked(0, 0, [0.0, 0.0, 0.5, 1.0], [true; 4], None, None),
        linked(1, 2, [0.25, 0.5, 0.75, 1.0], [true; 4], None, None),
        linked(2, 6, [0.0; 4], [true; 4], None, None),
        linked(3, 10, [0.0, 0.0, 0.0, 1.0], [true; 4], None, None),
        linked(4, 14, [0.0, 0.0, 0.5, 1.0], [true; 4], None, Some(2)),
        linked(
            5,
            16,
            [0.0, 0.0, 0.5, 1.0],
            [true, true, false, false],
            None,
            None,
        ),
    ];
    let bindings = [
        guest(0, 0, 9, 2),
        guest(6, 8, 9, 0),
        guest(10, 8, 0, 4),
        guest(14, 12, 9, 2),
        guest(16, 20, 9, 2),
    ];
    let vertices = vec![0x5au8; 28 * 2];
    assert_same_pack(
        "fill and binding shapes",
        &shape,
        &bindings,
        &vertices,
        28,
        |f| f != vk::Format::R8G8B8A8_USCALED,
    );

    // Integer-typed attributes at both widths and signs,
    // native where fetchable and whole-word lanes where not,
    // the stream cut inside the last component.
    let shape = [
        linked(0, 0, [0.0, 0.0, 1.0, 1.0], [true; 4], Some(true), Some(2)),
        linked(1, 2, [0.0, 0.0, 0.0, 1.0], [true; 4], Some(false), Some(2)),
        linked(2, 4, [0.0; 4], [true; 4], Some(false), Some(3)),
    ];
    let bindings = [guest(0, 0, 3, 2), guest(2, 4, 0, 2), guest(4, 6, 2, 3)];
    let vertices: Vec<u8> = vec![0x00, 0x80, 0xff, 0x7f, 200, 7, 0x34, 0x12, 0xff, 0xff, 0x01];
    assert_same_pack("integer native", &shape, &bindings, &vertices, 12, |_| true);
    assert_same_pack("integer repacked", &shape, &bindings, &vertices, 12, |_| {
        false
    });

    // Every guest format at every width, one attribute,
    // awkward codes in the stream.
    for format in 0..=10u8 {
        for components in 1..=4u8 {
            let shape = [linked(0, 0, [0.0, 0.0, 0.0, 1.0], [true; 4], None, None)];
            let bindings = [guest(0, 0, format, components)];
            let vertices: Vec<u8> = (0..64u8).map(|b| b.wrapping_mul(37) ^ 0xa5).collect();
            assert_same_pack(
                &format!("format {format} x{components}"),
                &shape,
                &bindings,
                &vertices,
                16,
                |_| true,
            );
        }
    }
    // No attribute: the zero vec4 row.
    assert_same_pack("no attributes", &[], &[], &[0u8; 16], 16, |_| true);
}

#[test]
fn index_shapes_match_the_proven_clamp_exactly() {
    let shapes: &[(&str, u32, bool, usize, &[u32])] = &[
        ("triangle u16", 0, false, 4, &[0, 1, 2, 2, 1, 3]),
        ("clamped u16", 0, false, 4, &[0, 1, 99]),
        ("partial tail", 0, false, 4, &[0, 1, 2, 3, 99]),
        ("lines u32", 0x0400_0000, true, 3, &[0, 5, 2, 1]),
        ("points u32", 0x0800_0000, true, 2, &[0, 7, 1]),
        ("empty stream", 0, false, 0, &[0, 1, 2]),
    ];
    for (name, primitive, index_u32, vertex_count, values) in shapes {
        let indices: Vec<u8> = values
            .iter()
            .flat_map(|v| {
                if *index_u32 {
                    v.to_le_bytes().to_vec()
                } else {
                    (*v as u16).to_le_bytes().to_vec()
                }
            })
            .collect();
        let plan = judge_indices(
            *primitive,
            values.len() as u32,
            &indices,
            *index_u32,
            *vertex_count,
            limits(),
        )
        .unwrap_or_else(|refusal| panic!("{name} refused: {refusal:?}"));
        let mut mine = vec![0xffu8; indices.len()];
        let clamped = clamp_into(&mut mine, &indices, plan.width, *vertex_count);
        let mut theirs = vec![0xffu8; indices.len()];
        let proven = clamp_indices_into(&mut theirs, &indices, *index_u32, *vertex_count);
        assert_eq!(mine, theirs, "{name} clamped bytes differ");
        assert_eq!(clamped, proven, "{name} clamped answer");
        assert_eq!(plan.clamped, proven, "{name} judged clamp");
        assert_eq!(plan.upload_bytes, indices.len(), "{name} upload bytes");
    }
}

#[test]
fn ring_placement_matches_the_proven_arena_sequence() {
    // A sequence of draws placed as the proven plan places
    // them: packed vertices at the row alignment, the zero
    // vertex exact after, indices four-aligned.
    let draws = [
        (48usize, 24u32, 12usize),
        (24, 24, 6),
        (100, 20, 18),
        (16, 16, 4),
    ];
    let mut ring = GeometryRing::default();
    let mut arena: Vec<u8> = Vec::new();
    for (packed, stride, indices) in draws {
        let placement = ring
            .place(packed, stride, indices, IndexWidth::U16)
            .expect("placement");
        // SAFETY: the fill writes every reserved byte.
        let vertex_offset =
            unsafe { arena_reserve_filled(&mut arena, packed, stride as usize, |dst| dst.fill(1)) }
                .expect("proven vertex reserve");
        let zero_offset = arena.len() as u64;
        arena.resize(arena.len() + stride as usize, 0);
        // SAFETY: as above.
        let index_offset =
            unsafe { arena_reserve_filled(&mut arena, indices, 4, |dst| dst.fill(2)) }
                .expect("proven index reserve");
        assert_eq!(placement.vertex_offset, vertex_offset, "vertex offset");
        assert_eq!(placement.zero_vertex_offset, zero_offset, "zero vertex");
        assert_eq!(placement.index_offset, index_offset, "index offset");
        assert_eq!(placement.end, arena.len() as u64, "end");
        assert_eq!(
            (placement.vertex_bind_offset, placement.vertex_offset_rows),
            vertex_bind(vertex_offset, stride),
            "vertex bind spelling"
        );
        assert_eq!(
            (placement.index_bind_offset, placement.first_index),
            index_bind(index_offset, vk::IndexType::UINT16),
            "index bind spelling"
        );
        assert_eq!(
            placement.vertex_bind_offset
                + u64::try_from(placement.vertex_offset_rows).expect("rows") * u64::from(stride),
            placement.vertex_offset,
            "whole-row spelling"
        );
        assert_eq!(
            placement.index_bind_offset + u64::from(placement.first_index) * 2,
            placement.index_offset,
            "first-index spelling"
        );
    }
    // Past the cap both spellings refuse, the ring whole.
    let mut ring = GeometryRing::new(128);
    assert!(ring.place(48, 24, 12, IndexWidth::U16).is_ok());
    assert_eq!(
        ring.place(48, 24, 12, IndexWidth::U16)
            .expect_err("past the cap")
            .reason,
        IneligibleReason::ResourceLimit
    );
    assert_eq!(ring.head(), 84);
}

/// One pixel shape: the guest stream and bindings, the
/// linked attributes, the indices, and the module source
/// reading them.
struct PixelShape {
    name: &'static str,
    linked: Vec<LinkedAttribute>,
    bindings: Vec<GxpAttr>,
    vertices: Vec<u8>,
    guest_stride: usize,
    indices: Vec<u8>,
    index_count: u32,
    index_u32: bool,
    source: &'static str,
}

const FLOAT_SOURCE: &str = "struct VsOut { @builtin(position) position: vec4<f32>, \
     @location(0) colour: vec4<f32> }\n\
     @vertex fn vs_main(@location(0) position: vec4<f32>, \
     @location(1) colour: vec4<f32>) -> VsOut {\n\
     \x20 var out: VsOut;\n\
     \x20 out.position = position;\n\
     \x20 out.colour = colour;\n\
     \x20 return out;\n}\n\
     @fragment fn fs_main(@location(0) colour: vec4<f32>) \
     -> @location(0) vec4<f32> { return colour; }";

const INT_SOURCE: &str = "struct VsOut { @builtin(position) position: vec4<f32>, \
     @location(0) colour: vec4<f32> }\n\
     @vertex fn vs_main(@location(0) position: vec4<f32>, \
     @location(1) colour: vec4<u32>) -> VsOut {\n\
     \x20 var out: VsOut;\n\
     \x20 out.position = position;\n\
     \x20 out.colour = vec4<f32>(colour) / 255.0;\n\
     \x20 return out;\n}\n\
     @fragment fn fs_main(@location(0) colour: vec4<f32>) \
     -> @location(0) vec4<f32> { return colour; }";

fn quad_vertices(colour_format: u8) -> (Vec<u8>, Vec<GxpAttr>) {
    // Four corners, position f32x3 at 0, colour x4 at 12,
    // in a 16-byte guest row either colour format spells.
    let corners = [
        ([-0.75f32, -0.75, 0.5], [255u8, 0, 0, 255]),
        ([0.75, -0.75, 0.5], [0, 255, 0, 255]),
        ([-0.75, 0.75, 0.5], [0, 0, 255, 255]),
        ([0.75, 0.75, 0.5], [255, 255, 0, 255]),
    ];
    let vertices: Vec<u8> = corners
        .iter()
        .flat_map(|(position, colour)| {
            let mut row = [0u8; 16];
            for (lane, value) in position.iter().enumerate() {
                row[lane * 4..lane * 4 + 4].copy_from_slice(&value.to_le_bytes());
            }
            row[12..16].copy_from_slice(colour);
            row
        })
        .collect();
    (
        vertices,
        vec![guest(0, 0, 9, 3), guest(3, 12, colour_format, 4)],
    )
}

#[test]
fn geometry_pixel_shapes_match_the_proven_picture_on_a_device() {
    let (vertices, bindings) = quad_vertices(4);
    let float_linked = vec![
        linked(0, 0, [0.0, 0.0, 0.0, 1.0], [true; 4], None, None),
        linked(1, 3, [0.0; 4], [true; 4], None, None),
    ];
    let quad_indices: Vec<u8> = [0u16, 1, 2, 2, 1, 3]
        .iter()
        .flat_map(|i| i.to_le_bytes())
        .collect();
    let (int_vertices, int_bindings) = quad_vertices(0);
    let int_linked = vec![
        linked(0, 0, [0.0, 0.0, 0.0, 1.0], [true; 4], None, None),
        linked(1, 3, [0.0; 4], [true; 4], Some(false), Some(4)),
    ];
    // One triangle whose third index clamps to the zero
    // vertex at the origin.
    let clamped_indices: Vec<u8> = [0u16, 1, 99].iter().flat_map(|i| i.to_le_bytes()).collect();
    let shapes = [
        PixelShape {
            name: "native quad",
            linked: float_linked.clone(),
            bindings: bindings.clone(),
            vertices: vertices.clone(),
            guest_stride: 16,
            indices: quad_indices.clone(),
            index_count: 6,
            index_u32: false,
            source: FLOAT_SOURCE,
        },
        PixelShape {
            name: "clamped triangle",
            linked: float_linked,
            bindings,
            vertices,
            guest_stride: 16,
            indices: clamped_indices,
            index_count: 3,
            index_u32: false,
            source: FLOAT_SOURCE,
        },
        PixelShape {
            name: "integer quad",
            linked: int_linked,
            bindings: int_bindings,
            vertices: int_vertices,
            guest_stride: 16,
            indices: quad_indices,
            index_count: 6,
            index_u32: false,
            source: INT_SOURCE,
        },
    ];
    let mut pictures = Vec::new();
    for shape in &shapes {
        for fetchable in [true, false] {
            let layout = assert_same_pack(
                shape.name,
                &shape.linked,
                &shape.bindings,
                &shape.vertices,
                shape.guest_stride,
                |_| fetchable,
            );
            let geometry = judge_geometry(
                &layout,
                shape.guest_stride as u32,
                shape.vertices.len(),
                limits(),
            )
            .expect("geometry");
            let plan = judge_indices(
                0,
                shape.index_count,
                &shape.indices,
                shape.index_u32,
                geometry.vertex_count,
                limits(),
            )
            .expect("indices");
            // The ring placement the recording binds: one
            // buffer, vertices at their row, indices after.
            let mut ring = GeometryRing::default();
            let placement = ring
                .place(
                    geometry.packed_bytes,
                    layout.stride,
                    plan.upload_bytes,
                    plan.width,
                )
                .expect("placement");
            let mut upload = vec![0u8; placement.end as usize];
            pack_into(
                &mut upload
                    [placement.vertex_offset as usize..placement.zero_vertex_offset as usize],
                &shape.vertices,
                shape.guest_stride,
                &layout,
            );
            clamp_into(
                &mut upload[placement.index_offset as usize..placement.end as usize],
                &shape.indices,
                plan.width,
                geometry.vertex_count,
            );
            let words = wgsl_to_spirv(shape.source).expect("module words");
            let Some(picture) = render(&words, &layout, &placement, &upload, &plan) else {
                return; // no device and none required: words above still ran
            };
            // The clamped shape's repacked spelling draws
            // nothing, pinned below: its zero vertex is the
            // zero row, w included, where the native fetch
            // fills w with one. That is the proven
            // spelling's picture, kept exact.
            if !(shape.name == "clamped triangle" && !fetchable) {
                assert!(
                    picture.chunks(4).any(|px| px != [0, 0, 0, 255]),
                    "{} fetchable={fetchable} drew nothing",
                    shape.name
                );
            }
            pictures.push((shape.name, fetchable, picture));
        }
    }
    // Native and repacked spellings of one shape land on
    // the same picture exact: the fetch conversion is the
    // repack's, or this fails.
    for shape in &shapes {
        let native = &pictures
            .iter()
            .find(|(name, fetchable, _)| *name == shape.name && *fetchable)
            .expect("native picture")
            .2;
        let repacked = &pictures
            .iter()
            .find(|(name, fetchable, _)| *name == shape.name && !*fetchable)
            .expect("repacked picture")
            .2;
        if shape.name == "clamped triangle" {
            assert!(
                repacked.chunks(4).all(|px| px == [0, 0, 0, 255]),
                "clamped repacked zero vertex drew"
            );
        } else {
            assert_eq!(native, repacked, "{} native against repacked", shape.name);
        }
    }
}

/// Record one shape's placement on a real device and read
/// the 16x16 picture back exact. `None` only where no
/// Vulkan device exists and none is required.
fn render(
    words: &[u32],
    layout: &VertexLayout,
    placement: &GeometryPlacement,
    upload: &[u8],
    plan: &IndexPlan,
) -> Option<Vec<u8>> {
    let (width, height) = (16u32, 16u32);
    let required = std::env::var("VITARS_REQUIRE_VULKAN").is_ok_and(|value| {
        !matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "no" | "off"
        )
    });
    let entry = match unsafe { ash::Entry::load() } {
        Ok(entry) => entry,
        Err(why) => {
            assert!(!required, "Vulkan required but loader failed: {why}");
            return None;
        }
    };
    let instance = unsafe {
        entry.create_instance(
            &vk::InstanceCreateInfo::default()
                .application_info(&vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_0)),
            None,
        )
    }
    .expect("instance");
    let found = unsafe { instance.enumerate_physical_devices() }
        .expect("devices")
        .into_iter()
        .find_map(|physical| {
            let families =
                unsafe { instance.get_physical_device_queue_family_properties(physical) };
            families
                .iter()
                .position(|f| f.queue_flags.contains(vk::QueueFlags::GRAPHICS))
                .map(|family| (physical, family as u32))
        });
    let (physical, family) = match found {
        Some(found) => found,
        None => {
            assert!(!required, "Vulkan required but no graphics device");
            unsafe { instance.destroy_instance(None) };
            return None;
        }
    };
    // The fetchability the layout was judged under, read
    // back off this device: a format it cannot fetch from
    // a vertex buffer must not be the native spelling.
    for attr in &layout.attributes {
        if attr.raw_bytes().is_some() {
            let features = unsafe {
                instance.get_physical_device_format_properties(physical, vk_format(attr.format))
            };
            assert!(
                features
                    .buffer_features
                    .contains(vk::FormatFeatureFlags::VERTEX_BUFFER),
                "device cannot fetch {:?} from a vertex buffer",
                vk_format(attr.format)
            );
        }
    }
    let priorities = [1.0f32];
    let device = unsafe {
        instance.create_device(
            physical,
            &vk::DeviceCreateInfo::default().queue_create_infos(&[
                vk::DeviceQueueCreateInfo::default()
                    .queue_family_index(family)
                    .queue_priorities(&priorities),
            ]),
            None,
        )
    }
    .expect("device");
    let queue = unsafe { device.get_device_queue(family, 0) };
    let memory = unsafe { instance.get_physical_device_memory_properties(physical) };
    let memory_type = |bits: u32, wanted: vk::MemoryPropertyFlags| {
        (0..memory.memory_type_count)
            .find(|i| {
                bits & (1 << i) != 0
                    && memory.memory_types[*i as usize]
                        .property_flags
                        .contains(wanted)
            })
            .expect("memory type")
    };
    let allocate = |requirements: vk::MemoryRequirements, wanted: vk::MemoryPropertyFlags| {
        unsafe {
            device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(requirements.size)
                    .memory_type_index(memory_type(requirements.memory_type_bits, wanted)),
                None,
            )
        }
        .expect("memory")
    };
    let host_buffer = |size: u64, usage: vk::BufferUsageFlags| {
        let buffer = unsafe {
            device.create_buffer(
                &vk::BufferCreateInfo::default().size(size).usage(usage),
                None,
            )
        }
        .expect("buffer");
        let memory = allocate(
            unsafe { device.get_buffer_memory_requirements(buffer) },
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        );
        unsafe { device.bind_buffer_memory(buffer, memory, 0) }.expect("bind buffer");
        (buffer, memory)
    };

    let image = unsafe {
        device.create_image(
            &vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(vk::Format::R8G8B8A8_UNORM)
                .extent(vk::Extent3D {
                    width,
                    height,
                    depth: 1,
                })
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC)
                .initial_layout(vk::ImageLayout::UNDEFINED),
            None,
        )
    }
    .expect("image");
    let image_memory = allocate(
        unsafe { device.get_image_memory_requirements(image) },
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    );
    unsafe { device.bind_image_memory(image, image_memory, 0) }.expect("bind image");
    let colour_range = vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: 0,
        layer_count: 1,
    };
    let view = unsafe {
        device.create_image_view(
            &vk::ImageViewCreateInfo::default()
                .image(image)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(vk::Format::R8G8B8A8_UNORM)
                .subresource_range(colour_range),
            None,
        )
    }
    .expect("view");
    let render_pass = unsafe {
        device.create_render_pass(
            &vk::RenderPassCreateInfo::default()
                .attachments(&[vk::AttachmentDescription::default()
                    .format(vk::Format::R8G8B8A8_UNORM)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .initial_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .final_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)])
                .subpasses(&[vk::SubpassDescription::default()
                    .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
                    .color_attachments(&[vk::AttachmentReference {
                        attachment: 0,
                        layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    }])]),
            None,
        )
    }
    .expect("render pass");
    let framebuffer = unsafe {
        device.create_framebuffer(
            &vk::FramebufferCreateInfo::default()
                .render_pass(render_pass)
                .attachments(&[view])
                .width(width)
                .height(height)
                .layers(1),
            None,
        )
    }
    .expect("framebuffer");

    let (geometry, geometry_memory) = host_buffer(
        upload.len() as u64,
        vk::BufferUsageFlags::VERTEX_BUFFER | vk::BufferUsageFlags::INDEX_BUFFER,
    );
    let mapped = unsafe {
        device.map_memory(
            geometry_memory,
            0,
            upload.len() as u64,
            vk::MemoryMapFlags::empty(),
        )
    }
    .expect("map geometry") as *mut u8;
    unsafe { std::ptr::copy_nonoverlapping(upload.as_ptr(), mapped, upload.len()) };
    unsafe { device.unmap_memory(geometry_memory) };

    let module = unsafe {
        device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(words), None)
    }
    .expect("shader module");
    let pipeline_layout =
        unsafe { device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default(), None) }
            .expect("pipeline layout");
    let bindings = [vk::VertexInputBindingDescription::default()
        .binding(0)
        .stride(layout.stride)
        .input_rate(vk::VertexInputRate::VERTEX)];
    let attributes: Vec<_> = layout
        .attributes
        .iter()
        .map(|attr| {
            vk::VertexInputAttributeDescription::default()
                .location(attr.location)
                .binding(0)
                .format(vk_format(attr.format))
                .offset(attr.offset)
        })
        .collect();
    let (vs_name, fs_name) = (c"vs_main", c"fs_main");
    let pipeline = unsafe {
        device.create_graphics_pipelines(
            vk::PipelineCache::null(),
            &[vk::GraphicsPipelineCreateInfo::default()
                .stages(&[
                    vk::PipelineShaderStageCreateInfo::default()
                        .stage(vk::ShaderStageFlags::VERTEX)
                        .module(module)
                        .name(vs_name),
                    vk::PipelineShaderStageCreateInfo::default()
                        .stage(vk::ShaderStageFlags::FRAGMENT)
                        .module(module)
                        .name(fs_name),
                ])
                .vertex_input_state(
                    &vk::PipelineVertexInputStateCreateInfo::default()
                        .vertex_binding_descriptions(&bindings)
                        .vertex_attribute_descriptions(&attributes),
                )
                .input_assembly_state(
                    &vk::PipelineInputAssemblyStateCreateInfo::default()
                        .topology(vk::PrimitiveTopology::TRIANGLE_LIST),
                )
                .viewport_state(
                    &vk::PipelineViewportStateCreateInfo::default()
                        .viewport_count(1)
                        .scissor_count(1),
                )
                .dynamic_state(
                    &vk::PipelineDynamicStateCreateInfo::default()
                        .dynamic_states(&[vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR]),
                )
                .rasterization_state(
                    &vk::PipelineRasterizationStateCreateInfo::default()
                        .polygon_mode(vk::PolygonMode::FILL)
                        .cull_mode(vk::CullModeFlags::NONE)
                        .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
                        .line_width(1.0),
                )
                .multisample_state(
                    &vk::PipelineMultisampleStateCreateInfo::default()
                        .rasterization_samples(vk::SampleCountFlags::TYPE_1),
                )
                .color_blend_state(
                    &vk::PipelineColorBlendStateCreateInfo::default()
                        .attachments(&[vk::PipelineColorBlendAttachmentState::default()
                            .color_write_mask(vk::ColorComponentFlags::RGBA)]),
                )
                .layout(pipeline_layout)
                .render_pass(render_pass)],
            None,
        )
    }
    .expect("pipeline")[0];

    let (readback, readback_memory) = host_buffer(
        u64::from(width * height * 4),
        vk::BufferUsageFlags::TRANSFER_DST,
    );
    let command_pool = unsafe {
        device.create_command_pool(
            &vk::CommandPoolCreateInfo::default().queue_family_index(family),
            None,
        )
    }
    .expect("command pool");
    let command = unsafe {
        device.allocate_command_buffers(
            &vk::CommandBufferAllocateInfo::default()
                .command_pool(command_pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1),
        )
    }
    .expect("command buffer")[0];
    let barrier = |old: vk::ImageLayout, new: vk::ImageLayout| {
        vk::ImageMemoryBarrier::default()
            .old_layout(old)
            .new_layout(new)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(image)
            .subresource_range(colour_range)
    };
    unsafe {
        device
            .begin_command_buffer(command, &vk::CommandBufferBeginInfo::default())
            .expect("begin");
        device.cmd_pipeline_barrier(
            command,
            vk::PipelineStageFlags::TOP_OF_PIPE,
            vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[barrier(
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            )],
        );
        device.cmd_begin_render_pass(
            command,
            &vk::RenderPassBeginInfo::default()
                .render_pass(render_pass)
                .framebuffer(framebuffer)
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent: vk::Extent2D { width, height },
                })
                .clear_values(&[vk::ClearValue {
                    color: vk::ClearColorValue {
                        float32: [0.0, 0.0, 0.0, 1.0],
                    },
                }]),
            vk::SubpassContents::INLINE,
        );
        device.cmd_bind_pipeline(command, vk::PipelineBindPoint::GRAPHICS, pipeline);
        device.cmd_bind_vertex_buffers(command, 0, &[geometry], &[placement.vertex_bind_offset]);
        device.cmd_bind_index_buffer(
            command,
            geometry,
            placement.index_bind_offset,
            match plan.width {
                IndexWidth::U16 => vk::IndexType::UINT16,
                IndexWidth::U32 => vk::IndexType::UINT32,
            },
        );
        device.cmd_set_viewport(
            command,
            0,
            &[vk::Viewport {
                x: 0.0,
                y: 0.0,
                width: width as f32,
                height: height as f32,
                min_depth: 0.0,
                max_depth: 1.0,
            }],
        );
        device.cmd_set_scissor(
            command,
            0,
            &[vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D { width, height },
            }],
        );
        device.cmd_draw_indexed(
            command,
            plan.whole_count,
            1,
            placement.first_index,
            placement.vertex_offset_rows,
            0,
        );
        device.cmd_end_render_pass(command);
        device.cmd_pipeline_barrier(
            command,
            vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
            vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[barrier(
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            )],
        );
        device.cmd_copy_image_to_buffer(
            command,
            image,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            readback,
            &[vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_extent(vk::Extent3D {
                    width,
                    height,
                    depth: 1,
                })],
        );
        device.end_command_buffer(command).expect("end");
        let fence = device
            .create_fence(&vk::FenceCreateInfo::default(), None)
            .expect("fence");
        device
            .queue_submit(
                queue,
                &[vk::SubmitInfo::default().command_buffers(&[command])],
                fence,
            )
            .expect("submit");
        device
            .wait_for_fences(&[fence], true, u64::MAX)
            .expect("wait");
        device.destroy_fence(fence, None);
    }
    let mapped = unsafe {
        device.map_memory(
            readback_memory,
            0,
            u64::from(width * height * 4),
            vk::MemoryMapFlags::empty(),
        )
    }
    .expect("map readback") as *const u8;
    let pixels =
        unsafe { std::slice::from_raw_parts(mapped, (width * height * 4) as usize) }.to_vec();
    unsafe {
        device.unmap_memory(readback_memory);
        device.destroy_command_pool(command_pool, None);
        device.destroy_buffer(readback, None);
        device.free_memory(readback_memory, None);
        device.destroy_pipeline(pipeline, None);
        device.destroy_pipeline_layout(pipeline_layout, None);
        device.destroy_shader_module(module, None);
        device.destroy_buffer(geometry, None);
        device.free_memory(geometry_memory, None);
        device.destroy_framebuffer(framebuffer, None);
        device.destroy_render_pass(render_pass, None);
        device.destroy_image_view(view, None);
        device.destroy_image(image, None);
        device.free_memory(image_memory, None);
        device.destroy_device(None);
        instance.destroy_instance(None);
    }
    Some(pixels)
}

/// Old spelling against new, priced on the host: 100k
/// vertices of position f32x3, uv f16x2, colour u8n x4,
/// normal s8n x3 through both packs, the index clamp over
/// 300k indices, and the ring placement judgement. Run
/// with `--ignored --nocapture`.
#[test]
#[ignore = "host bench, run explicitly"]
fn bench_vertex_against_the_proven_pack() {
    let shape = [
        linked(
            0,
            0,
            [0.0, 0.0, 1.0, 1.0],
            [true, true, true, false],
            None,
            None,
        ),
        linked(
            1,
            3,
            [0.0, 0.0, 1.0, 1.0],
            [true, true, false, false],
            None,
            None,
        ),
        linked(2, 5, [0.0; 4], [true; 4], None, None),
        linked(3, 9, [0.0, 0.0, 0.0, 1.0], [true; 4], None, None),
    ];
    let bindings = [
        guest(0, 0, 9, 3),
        guest(3, 12, 8, 2),
        guest(5, 16, 4, 4),
        guest(9, 20, 5, 3),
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
    let rounds = 20;
    for (name, fetchable) in [("repacked", false), ("native", true)] {
        let layout =
            judge_layout(shape.iter().copied(), &bindings, limits(), |_| fetchable)
                .expect("layout");
        let mut dst = vec![0u8; 100_000 * layout.stride as usize];
        let started = std::time::Instant::now();
        for _ in 0..rounds {
            pack_into(&mut dst, &vertices, 24, &layout);
            std::hint::black_box(&dst);
        }
        println!(
            "refounded {name}: stride {} B/vertex, {} B packed, {:?} a pack",
            layout.stride,
            dst.len(),
            started.elapsed() / rounds
        );
        let proven = proven_attrs(&shape, &bindings);
        let (packed, stride) = pack_vertex_layout(&proven, |_| fetchable);
        let mut dst = vec![0u8; 100_000 * stride as usize];
        let started = std::time::Instant::now();
        for _ in 0..rounds {
            repack_vertices_into(&mut dst, &vertices, 24, &proven, &packed, stride);
            std::hint::black_box(&dst);
        }
        println!(
            "proven    {name}: stride {stride} B/vertex, {} B packed, {:?} a pack",
            dst.len(),
            started.elapsed() / rounds
        );
    }
    let indices: Vec<u8> = (0..300_000u32)
        .flat_map(|i| ((i * 37) % 100_003).to_le_bytes())
        .collect();
    for (name, clamp) in [("refounded", true), ("proven", false)] {
        let mut dst = vec![0u8; indices.len()];
        let started = std::time::Instant::now();
        for _ in 0..rounds {
            if clamp {
                std::hint::black_box(clamp_into(&mut dst, &indices, IndexWidth::U32, 100_000));
            } else {
                std::hint::black_box(clamp_indices_into(&mut dst, &indices, true, 100_000));
            }
            std::hint::black_box(&dst);
        }
        println!(
            "{name} clamp: {} B indices, {:?} a clamp",
            indices.len(),
            started.elapsed() / rounds
        );
    }
    let started = std::time::Instant::now();
    let mut ring = GeometryRing::default();
    for _ in 0..100_000 {
        ring.rewind();
        std::hint::black_box(
            ring.place(48_000, 24, 12_000, IndexWidth::U32)
                .expect("placement"),
        );
    }
    println!(
        "ring placement: {:?} a judgement",
        started.elapsed() / 100_000
    );
}
