//! Vertex attributes and index buffers, written from zero
//! for the refounded renderer (`docs/vulkan-restructure.md`,
//! restart 2026-12-27).
//!
//! One place spells how a linked draw's geometry reaches the
//! vertex stage, so no recording site re-derives a rule a
//! black screen once taught:
//!
//! - a guest attribute fetches natively, in its own format,
//!   exactly where the hardware conversion is the component
//!   read the repack spells: plain integers through the
//!   scaled spellings (the widening), normalised formats
//!   through unorm/snorm (the division, snorm clamped at
//!   -1), f16 through the half format and f32/untyped as
//!   the float lane's own bits. An attribute the link
//!   declared integer-typed fetches through the integer
//!   spelling of its own width instead, because its module
//!   input is an integer the shader converts; the two
//!   spellings never substitute for each other;
//! - native fetch fills absent lanes with (0, 0, 0, 1). A
//!   surplus lane something reads at any other fill keeps
//!   the repacked vec4 lane, unless the module bakes that
//!   lane's constant and never reads the fetch, or nothing
//!   reads the lane at all. An unbound attribute, a format
//!   this device cannot fetch from a vertex buffer and a
//!   zero component count likewise keep the repacked lane,
//!   spelled in the module input's own type: an integer
//!   input binds whole integer words, never a float lane;
//! - the packed row lays attributes at four-aligned offsets
//!   in linked order, the stride the aligned end, and a
//!   draw with no attribute still spells the zero vec4 row
//!   a clamped index can fetch. Packing copies a native
//!   attribute's guest bytes whole and converts a repacked
//!   lane component by component, fill above the guest
//!   count and whole where nothing is bound; a guest read
//!   past the stream's end zero-fills whole components, a
//!   component the stream cuts in half reading zero, never
//!   its surviving bytes;
//! - indices draw whole primitives only: a trailing partial
//!   primitive assembles nothing and is ignored, its bytes
//!   still uploaded as captured. An index past the captured
//!   stream clamps to the appended zero vertex, the fetch
//!   robust access would have read; a 16-bit spelling that
//!   cannot name that vertex refuses by name where any
//!   index actually clamps. A submitted 32-bit value, the
//!   clamped zero vertex included, past the device's
//!   indexed-index limit refuses by name whole. Index
//!   bytes that do not match the stated count refuse, as
//!   does an unknown primitive;
//! - geometry lands in the frame slot's upload ring whole:
//!   vertices at a whole-row offset, so recording binds the
//!   ring base and spells the placement as a vertex offset
//!   instead of rebinding per draw, the zero vertex exact
//!   after them, indices four-aligned after that. One
//!   placement judges all three before the head moves, so a
//!   refused placement leaves the ring as it stood, and
//!   past the ring's cap the scene refuses by name instead
//!   of growing the upload without bound.
//!
//! Refusals name their family and carry the detail word the
//! log spells: the location, guest format, count or stride
//! that refused. What this file does not do yet, named:
//! guest draws do not record through it (the resident
//! geometry cache and its identity are the recording
//! slice's, beside pipeline creation), and no Vulkan
//! handles live here; the caller spells [`FetchFormat`] into
//! its format word and records the binds the placement
//! names, as `draw` already judges them.

use vitars_platform::gpu::{GxpAttr, half_to_f32};

use super::facts::primitive_multiple;
use crate::vulkan::refusal::IneligibleReason;

/// The upload ring's geometry cap: past it a scene refuses
/// whole by name instead of growing the host allocation
/// without bound.
pub const GEOMETRY_CAP: u64 = 512 * 1024 * 1024;

/// How the vertex stage converts one attribute's bytes.
/// Plain values: the recording judgement spells the Vulkan
/// format from this, and the dual-run comparison maps it
/// back against the proven spelling.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FetchKind {
    /// Plain unsigned integer widened to float.
    ScaledUnsigned,
    /// Plain signed integer widened to float.
    ScaledSigned,
    /// Unsigned normalised: divided by the maximum.
    Unorm,
    /// Signed normalised: divided by the maximum positive,
    /// clamped at -1.
    Snorm,
    /// IEEE half expanded to float.
    Float16,
    /// Float, and the untyped word handed over as its bits.
    Float32,
    /// Plain unsigned integer delivered as an integer.
    Uint,
    /// Plain signed integer delivered as an integer.
    Sint,
    /// The repacked vec4 float lane.
    RepackedFloat,
    /// The repacked vec4 unsigned-word lane.
    RepackedUint,
    /// The repacked vec4 signed-word lane.
    RepackedSint,
}

/// One attribute's fetch spelling: its conversion, how many
/// components the format carries and each component's width.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FetchFormat {
    pub kind: FetchKind,
    pub components: u8,
    pub component_bytes: u8,
}

impl FetchFormat {
    /// Bytes one vertex of this format occupies in the row.
    pub fn bytes(self) -> u32 {
        u32::from(self.components) * u32::from(self.component_bytes)
    }

    /// Whether the row carries converted lanes the pack
    /// writes, rather than guest bytes copied whole.
    pub fn is_repacked(self) -> bool {
        matches!(
            self.kind,
            FetchKind::RepackedFloat | FetchKind::RepackedUint | FetchKind::RepackedSint
        )
    }
}

/// Byte width of one component of a guest format, or `None`
/// outside the eleven established formats. An unknown
/// format refuses at the layout judgement; nothing here
/// guesses its width.
pub fn component_bytes(gxm_format: u8) -> Option<u8> {
    Some(match gxm_format {
        0 | 1 | 4 | 5 => 1,
        2 | 3 | 6 | 7 | 8 => 2,
        9 | 10 => 4,
        _ => return None,
    })
}

/// The native float fetch of a guest attribute, or `None`
/// for an unknown guest format or a count outside 1..=4.
pub fn native_format(gxm_format: u8, components: u8) -> Option<FetchFormat> {
    if !(1..=4).contains(&components) {
        return None;
    }
    let kind = match gxm_format {
        0 => FetchKind::ScaledUnsigned,
        1 => FetchKind::ScaledSigned,
        2 => FetchKind::ScaledUnsigned,
        3 => FetchKind::ScaledSigned,
        4 => FetchKind::Unorm,
        5 => FetchKind::Snorm,
        6 => FetchKind::Unorm,
        7 => FetchKind::Snorm,
        8 => FetchKind::Float16,
        9 | 10 => FetchKind::Float32,
        _ => return None,
    };
    Some(FetchFormat {
        kind,
        components,
        component_bytes: component_bytes(gxm_format)?,
    })
}

/// The integer fetch of a plain-integer guest attribute,
/// for a module the link declared integer-typed, or `None`
/// outside the plain-integer formats and 1..=4 components.
/// Legal only against the matching shader input, where the
/// scaled spelling there delivers float.
pub fn integer_format(gxm_format: u8, components: u8) -> Option<FetchFormat> {
    if !(1..=4).contains(&components) {
        return None;
    }
    let kind = match gxm_format {
        0 | 2 => FetchKind::Uint,
        1 | 3 => FetchKind::Sint,
        _ => return None,
    };
    Some(FetchFormat {
        kind,
        components,
        component_bytes: component_bytes(gxm_format)?,
    })
}

/// The fill one surplus lane is fed: the linker's value,
/// unless the `VITARS_GXP_ATTR_FILL` knob overrides it
/// whole (`api` the fetch's own (0, 0, 0, 1), `zero`, or
/// `one`), read once as the proven path reads it.
pub fn surplus_fill(component: usize, linked: f32) -> f32 {
    use std::sync::OnceLock;
    static MODE: OnceLock<Option<f32>> = OnceLock::new();
    let mode = *MODE.get_or_init(|| {
        match vitars_platform::knobs::var("VITARS_GXP_ATTR_FILL")
            .ok()
            .as_deref()
        {
            Some("api") => Some(f32::NAN),
            Some("zero") => Some(0.0),
            Some("one") => Some(1.0),
            _ => None,
        }
    });
    match mode {
        Some(value) if value.is_nan() => {
            if component == 3 {
                1.0
            } else {
                0.0
            }
        }
        Some(value) => value,
        None => linked,
    }
}

/// One linked attribute as the module declares it: its
/// location, the guest lane it reads, the fill each surplus
/// lane is fed and whether anything reads that lane, the
/// integer spelling where the link declared one, and the
/// guest component count where the link was told it and
/// bakes the lanes above it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LinkedAttribute {
    pub location: u32,
    pub base_lane: u32,
    pub fill: [f32; 4],
    pub observed: [bool; 4],
    pub int_fetch: Option<bool>,
    pub guest_components: Option<u32>,
}

/// The device limits the layout judgement reads, as plain
/// values from the limit query.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VertexLimits {
    pub max_attributes: u32,
    pub max_binding_stride: u32,
    pub max_attribute_offset: u32,
    pub max_draw_indexed_index_value: u32,
}

/// A named refusal: its family, and the detail word the log
/// record spells beside it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Refusal {
    pub reason: IneligibleReason,
    pub detail: u64,
}

pub(super) fn refuse(reason: IneligibleReason, detail: u64) -> Refusal {
    Refusal { reason, detail }
}

/// One attribute as the packed row spells it: where it
/// lands, how it fetches, the guest binding it copies or
/// converts from (`None` where the guest bound nothing and
/// the fill stands whole), and that fill.
#[derive(Clone, Copy, Debug)]
pub struct PackedAttribute {
    pub location: u32,
    pub offset: u32,
    pub format: FetchFormat,
    pub guest: Option<GxpAttr>,
    pub fill: [f32; 4],
}

impl PackedAttribute {
    /// Guest bytes copied whole into the row, or `None`
    /// where the row carries the repacked lane instead.
    pub fn raw_bytes(&self) -> Option<u32> {
        (!self.format.is_repacked()).then(|| self.format.bytes())
    }
}

impl PartialEq for PackedAttribute {
    fn eq(&self, other: &Self) -> bool {
        self.location == other.location
            && self.offset == other.offset
            && self.format == other.format
            && self.fill == other.fill
            && match (self.guest, other.guest) {
                (Some(held), Some(asked)) => {
                    held.reg_index == asked.reg_index
                        && held.offset == asked.offset
                        && held.gxm_format == asked.gxm_format
                        && held.components == asked.components
                }
                (None, None) => true,
                _ => false,
            }
    }
}

/// One draw's packed vertex row: its attributes in linked
/// order and the row stride.
#[derive(Clone, Debug)]
pub struct VertexLayout {
    pub attributes: Vec<PackedAttribute>,
    pub stride: u32,
}

/// Judge one draw's vertex layout whole, once, walking
/// the linked attributes as the caller spells them: no
/// linked list stands copied beside the packed rows the
/// judgement stands. `fetchable` answers whether this
/// device fetches a format from a vertex buffer; a format
/// it cannot fetch keeps the repacked lane rather than
/// refusing the scene. A location past the device's
/// attributes and an unknown guest format refuse by name,
/// in linked order, and the attribute count refuses past
/// its limit. The row's stride and offsets judge with the
/// geometry, after the guest stride, as the proven plan
/// orders them.
pub fn judge_layout(
    linked: impl ExactSizeIterator<Item = LinkedAttribute>,
    guest: &[GxpAttr],
    limits: VertexLimits,
    mut fetchable: impl FnMut(FetchFormat) -> bool,
) -> Result<VertexLayout, Refusal> {
    let count = linked.len();
    let mut attributes = Vec::with_capacity(count);
    let mut offset = 0u32;
    for attr in linked {
        if attr.location >= limits.max_attributes {
            return Err(refuse(
                IneligibleReason::Attribute,
                u64::from(attr.location),
            ));
        }
        // Two attributes may read one guest lane; the first
        // binding at the lane is the one both fetch.
        let bound = guest
            .iter()
            .find(|g| u32::from(g.reg_index) == attr.base_lane)
            .copied();
        if let Some(bound) = bound
            && component_bytes(bound.gxm_format).is_none()
        {
            return Err(refuse(
                IneligibleReason::Attribute,
                u64::from(bound.gxm_format),
            ));
        }
        let format = spell(&attr, bound, &mut fetchable);
        attributes.push(PackedAttribute {
            location: attr.location,
            offset,
            format,
            guest: bound,
            fill: attr.fill,
        });
        offset += format.bytes().next_multiple_of(4);
    }
    if count as u64 > u64::from(limits.max_attributes) {
        return Err(refuse(IneligibleReason::ResourceLimit, count as u64));
    }
    let stride = if attributes.is_empty() {
        // The zero vec4 row a clamped index fetches where
        // the module declares no attribute at all.
        16
    } else {
        offset
    };
    Ok(VertexLayout { attributes, stride })
}

/// Spell one attribute's fetch: native where the conversion
/// is exact, the fill question stands and the device
/// fetches it; the repacked lane in the module input's own
/// type otherwise.
fn spell(
    attr: &LinkedAttribute,
    bound: Option<GxpAttr>,
    fetchable: &mut impl FnMut(FetchFormat) -> bool,
) -> FetchFormat {
    let repacked = FetchFormat {
        kind: match attr.int_fetch {
            Some(true) => FetchKind::RepackedSint,
            Some(false) => FetchKind::RepackedUint,
            None => FetchKind::RepackedFloat,
        },
        components: 4,
        component_bytes: 4,
    };
    let Some(bound) = bound else {
        return repacked;
    };
    let components = bound.components.min(4);
    if components == 0 {
        return repacked;
    }
    // An integer-typed attribute is already decided, and
    // it is not optional: the module declares an integer
    // input, so the row binds the integer format of the
    // guest's own width or the integer repacked lane. The
    // surplus lanes are baked constants, so no fill
    // question stands either.
    if attr.int_fetch.is_some() {
        return match integer_format(bound.gxm_format, components) {
            Some(format) if fetchable(format) => format,
            _ => repacked,
        };
    }
    // The fetch fills absent lanes with (0, 0, 0, 1). A
    // surplus lane something reads at any other fill is the
    // repack's to spell, unless the module bakes that
    // lane's constant and never reads the fetch at all; a
    // lane nothing reads takes the fetch's fill whatever
    // the linker named.
    let baked = attr
        .guest_components
        .is_some_and(|told| told >= u32::from(components));
    let fill_is_fetch = baked
        || (components as usize..4).all(|c| {
            !attr.observed[c] || attr.fill[c].to_bits() == [0.0f32, 0.0, 0.0, 1.0][c].to_bits()
        });
    if !fill_is_fetch {
        return repacked;
    }
    match native_format(bound.gxm_format, components) {
        Some(format) if fetchable(format) => format,
        _ => repacked,
    }
}

/// One draw's geometry as the stream states it: how many
/// whole guest vertices the capture carried and the packed
/// bytes they land in, the zero vertex's row beside them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geometry {
    pub vertex_count: usize,
    pub packed_bytes: usize,
}

/// Judge the guest stream against the layout: a zero guest
/// stride refuses by name first, then the row's stride and
/// offsets past their device limits, and packed bytes past
/// what one buffer binding names. A trailing partial guest
/// vertex assembles nothing and is not counted, as the
/// capture spells it.
pub fn judge_geometry(
    layout: &VertexLayout,
    guest_stride: u32,
    guest_bytes: usize,
    limits: VertexLimits,
) -> Result<Geometry, Refusal> {
    if guest_stride == 0 {
        return Err(refuse(IneligibleReason::Attribute, 0));
    }
    if layout.stride > limits.max_binding_stride {
        return Err(refuse(
            IneligibleReason::ResourceLimit,
            u64::from(layout.stride),
        ));
    }
    if let Some(attr) = layout
        .attributes
        .iter()
        .find(|attr| attr.offset > limits.max_attribute_offset)
    {
        return Err(refuse(
            IneligibleReason::ResourceLimit,
            u64::from(attr.offset),
        ));
    }
    let vertex_count = guest_bytes / guest_stride as usize;
    let packed_bytes = vertex_count
        .checked_mul(layout.stride as usize)
        .filter(|bytes| *bytes <= u32::MAX as usize)
        .ok_or_else(|| refuse(IneligibleReason::ResourceLimit, vertex_count as u64))?;
    Ok(Geometry {
        vertex_count,
        packed_bytes,
    })
}

/// Write the packed vertices into `dst`, every byte whole:
/// a native attribute copies its guest bytes, the repacked
/// lane converts component by component with the fill above
/// the guest count and whole where nothing is bound, and
/// the alignment gaps between attributes zero. `dst` holds
/// whole rows of the layout's stride; a guest read past the
/// stream's end zero-fills whole components.
pub fn pack_into(dst: &mut [u8], vertices: &[u8], guest_stride: usize, layout: &VertexLayout) {
    let stride = layout.stride as usize;
    debug_assert!(stride > 0 && dst.len().is_multiple_of(stride));
    dst.fill(0);
    for (vertex, out) in dst.chunks_exact_mut(stride).enumerate() {
        let base = vertex * guest_stride;
        for attr in &layout.attributes {
            let at = attr.offset as usize;
            match (attr.guest, attr.raw_bytes()) {
                (Some(guest), Some(bytes)) => {
                    let bytes = bytes as usize;
                    let start = base + guest.offset as usize;
                    let component = bytes / guest.components.clamp(1, 4) as usize;
                    let whole =
                        vertices.len().saturating_sub(start).min(bytes) / component * component;
                    if whole > 0 {
                        out[at..at + whole].copy_from_slice(&vertices[start..start + whole]);
                    }
                }
                _ if attr.format.kind == FetchKind::RepackedUint
                    || attr.format.kind == FetchKind::RepackedSint =>
                {
                    // Whole words the shader converts: the
                    // guest's integer widened exact, the
                    // surplus lanes at their fill (the
                    // linker's 0.0 or 1.0, exact as a word).
                    for component in 0..4 {
                        let value = match attr.guest {
                            Some(guest) if component < guest.components.min(4) as usize => {
                                read_integer(
                                    vertices,
                                    base + guest.offset as usize,
                                    guest.gxm_format,
                                    component,
                                )
                            }
                            _ => attr.fill[component] as i32,
                        };
                        let lane = at + component * 4;
                        out[lane..lane + 4].copy_from_slice(&value.to_le_bytes());
                    }
                }
                _ => {
                    for component in 0..4 {
                        let value = match attr.guest {
                            Some(guest) if component < guest.components.min(4) as usize => {
                                read_component(
                                    vertices,
                                    base + guest.offset as usize,
                                    guest.gxm_format,
                                    component,
                                )
                            }
                            _ => attr.fill[component],
                        };
                        let lane = at + component * 4;
                        out[lane..lane + 4].copy_from_slice(&value.to_le_bytes());
                    }
                }
            }
        }
    }
}

/// Read one guest component as the fixed-function fetch
/// converts it. A component the stream cuts, or a format
/// outside the established eleven, reads zero whole.
pub fn read_component(vertices: &[u8], base: usize, gxm_format: u8, component: usize) -> f32 {
    let Some(width) = component_bytes(gxm_format) else {
        return 0.0;
    };
    let at = base + component * width as usize;
    let word16 = |at: usize| {
        vertices
            .get(at..at + 2)
            .map(|s| u16::from_le_bytes([s[0], s[1]]))
    };
    match gxm_format {
        0 => vertices.get(at).map_or(0.0, |b| f32::from(*b)),
        1 => vertices.get(at).map_or(0.0, |b| f32::from(*b as i8)),
        2 => word16(at).map_or(0.0, f32::from),
        3 => word16(at).map_or(0.0, |v| f32::from(v as i16)),
        4 => vertices.get(at).map_or(0.0, |b| f32::from(*b) / 255.0),
        5 => vertices
            .get(at)
            .map_or(0.0, |b| (f32::from(*b as i8) / 127.0).max(-1.0)),
        6 => word16(at).map_or(0.0, |v| f32::from(v) / 65535.0),
        7 => word16(at).map_or(0.0, |v| (f32::from(v as i16) / 32767.0).max(-1.0)),
        8 => word16(at).map_or(0.0, half_to_f32),
        // Float, and untyped: the word handed over
        // unconverted, which is the float lane's own bits.
        9 | 10 => vertices
            .get(at..at + 4)
            .map_or(0.0, |s| f32::from_le_bytes([s[0], s[1], s[2], s[3]])),
        _ => 0.0,
    }
}

/// Read one plain-integer guest component widened exact,
/// for the integer repacked lane. Anything else reads zero.
fn read_integer(vertices: &[u8], base: usize, gxm_format: u8, component: usize) -> i32 {
    match gxm_format {
        0 => vertices.get(base + component).map_or(0, |b| i32::from(*b)),
        1 => vertices
            .get(base + component)
            .map_or(0, |b| i32::from(*b as i8)),
        2 => vertices
            .get(base + component * 2..base + component * 2 + 2)
            .map_or(0, |s| i32::from(u16::from_le_bytes([s[0], s[1]]))),
        3 => vertices
            .get(base + component * 2..base + component * 2 + 2)
            .map_or(0, |s| i32::from(u16::from_le_bytes([s[0], s[1]]) as i16)),
        _ => 0,
    }
}

/// The index spelling a draw carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IndexWidth {
    U16,
    U32,
}

impl IndexWidth {
    pub fn of(index_u32: bool) -> Self {
        if index_u32 {
            IndexWidth::U32
        } else {
            IndexWidth::U16
        }
    }

    pub fn bytes(self) -> usize {
        match self {
            IndexWidth::U16 => 2,
            IndexWidth::U32 => 4,
        }
    }
}

/// One draw's indices as judged: the whole primitives that
/// draw, the captured bytes that upload whole beside them,
/// and whether any index clamps to the zero vertex.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IndexPlan {
    pub whole_count: u32,
    pub upload_bytes: usize,
    pub width: IndexWidth,
    pub clamped: bool,
}

/// Judge one draw's indices whole. A whole count of zero
/// draws nothing and is the caller's skip, judged before
/// any gate could refuse the draw; the byte count and the
/// clamp are still spelled here so the skip and the draw
/// read one judgement.
pub fn judge_indices(
    primitive: u32,
    index_count: u32,
    indices: &[u8],
    index_u32: bool,
    vertex_count: usize,
    limits: VertexLimits,
) -> Result<IndexPlan, Refusal> {
    let Some(multiple) = primitive_multiple(primitive) else {
        return Err(refuse(IneligibleReason::Primitive, u64::from(primitive)));
    };
    let width = IndexWidth::of(index_u32);
    if indices.len() != index_count as usize * width.bytes() {
        return Err(refuse(IneligibleReason::Index, u64::from(index_count)));
    }
    let clamped = indices
        .chunks_exact(width.bytes())
        .any(|chunk| read_index(chunk, width) as usize >= vertex_count);
    if clamped && width == IndexWidth::U16 && vertex_count > u16::MAX as usize {
        // The zero vertex the clamped index fetches stands
        // past what a 16-bit spelling can name.
        return Err(refuse(IneligibleReason::Index, u64::from(index_count)));
    }
    let whole_count = index_count - index_count % multiple;
    // A submitted value never passes the zero vertex, so
    // a stream inside the limit needs no second walk. Past
    // it, the whole primitives alone submit: a trailing
    // partial index draws nothing and refuses nothing.
    if width == IndexWidth::U32 && vertex_count > limits.max_draw_indexed_index_value as usize {
        let submitted = submitted_index_max(indices, whole_count, vertex_count);
        if submitted > u64::from(limits.max_draw_indexed_index_value) {
            return Err(refuse(IneligibleReason::Index, submitted));
        }
    }
    Ok(IndexPlan {
        whole_count,
        upload_bytes: indices.len(),
        width,
        clamped,
    })
}

/// The widest 32-bit index value the whole primitives
/// submit, an index past the captured stream standing at
/// the appended zero vertex it clamps to.
pub(super) fn submitted_index_max(indices: &[u8], whole_count: u32, vertex_count: usize) -> u64 {
    indices
        .chunks_exact(IndexWidth::U32.bytes())
        .take(whole_count as usize)
        .map(|chunk| u64::from(read_index(chunk, IndexWidth::U32)).min(vertex_count as u64))
        .max()
        .unwrap_or(0)
}

fn read_index(chunk: &[u8], width: IndexWidth) -> u32 {
    match width {
        IndexWidth::U32 => u32::from_le_bytes(chunk.try_into().expect("four bytes")),
        IndexWidth::U16 => u32::from(u16::from_le_bytes(chunk.try_into().expect("two bytes"))),
    }
}

/// Copy guest indices into `dst`, clamping every index past
/// the captured stream to the appended zero vertex, and
/// answer whether any index clamped. Every byte of `dst`
/// is written whole from the guest bytes, a trailing
/// partial index included, so the ring reservation it lands
/// in needs no zero-fill under it.
pub fn clamp_into(dst: &mut [u8], indices: &[u8], width: IndexWidth, vertex_count: usize) -> bool {
    assert_eq!(dst.len(), indices.len());
    let bytes = width.bytes();
    let mut clamped = false;
    for (chunk, guest) in dst.chunks_exact_mut(bytes).zip(indices.chunks_exact(bytes)) {
        if read_index(guest, width) as usize >= vertex_count {
            clamped = true;
            match width {
                IndexWidth::U32 => chunk.copy_from_slice(&(vertex_count as u32).to_le_bytes()),
                IndexWidth::U16 => chunk.copy_from_slice(&(vertex_count as u16).to_le_bytes()),
            }
        } else {
            chunk.copy_from_slice(guest);
        }
    }
    let tail = dst.len() % bytes;
    if tail > 0 {
        let at = dst.len() - tail;
        dst[at..].copy_from_slice(&indices[at..]);
    }
    clamped
}

/// Where one draw's geometry lands in the upload ring: the
/// packed vertices at a whole-row offset, the zero vertex
/// exact after them, the indices four-aligned after that,
/// and the padding the placement spent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GeometryPlacement {
    pub vertex_offset: u64,
    /// How the vertices bind: the offset remainder under
    /// one row (the ring base at a row boundary), and the
    /// whole rows before it as the draw's vertex offset, so
    /// placements at one stride share a bound offset
    /// instead of rebinding per draw. A row count past
    /// `i32` binds the placement whole, offset zero.
    pub vertex_bind_offset: u64,
    pub vertex_offset_rows: i32,
    pub zero_vertex_offset: u64,
    pub index_offset: u64,
    /// How the indices bind: the ring base, and the
    /// placement in elements as the draw's first index, so
    /// placements share one index bind per element width.
    /// A placement past `u32` elements binds whole.
    pub index_bind_offset: u64,
    pub first_index: u32,
    pub end: u64,
    pub pad: u64,
}

/// The frame slot's geometry upload ring, as bookkeeping:
/// a head, a cap, and the placements and refusals it has
/// judged. It rewinds whole, only after its slot's fence;
/// the caller owns the bytes and writes each placement in
/// place.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GeometryRing {
    head: u64,
    capacity: u64,
    placements: u64,
    refused: u64,
    pad: u64,
}

impl Default for GeometryRing {
    fn default() -> Self {
        Self::new(GEOMETRY_CAP)
    }
}

impl GeometryRing {
    pub fn new(capacity: u64) -> Self {
        Self {
            head: 0,
            capacity,
            placements: 0,
            refused: 0,
            pad: 0,
        }
    }

    pub fn head(&self) -> u64 {
        self.head
    }

    pub fn placements(&self) -> u64 {
        self.placements
    }

    pub fn refused(&self) -> u64 {
        self.refused
    }

    pub fn pad(&self) -> u64 {
        self.pad
    }

    /// Place one draw's geometry whole: vertices aligned to
    /// the row stride, the zero vertex's row exact after
    /// them, indices four-aligned. All three are judged
    /// before the head moves, so a placement past the cap
    /// refuses by name and leaves the ring as it stood.
    pub fn place(
        &mut self,
        packed_bytes: usize,
        stride: u32,
        index_bytes: usize,
        width: IndexWidth,
    ) -> Result<GeometryPlacement, Refusal> {
        let stride = u64::from(stride.max(1));
        let placed = (|| {
            let vertex_offset = self.head.checked_next_multiple_of(stride)?;
            let zero_vertex_offset = vertex_offset.checked_add(packed_bytes as u64)?;
            let after_zero = zero_vertex_offset.checked_add(stride)?;
            let index_offset = after_zero.checked_next_multiple_of(4)?;
            let end = index_offset.checked_add(index_bytes as u64)?;
            if end > self.capacity {
                return None;
            }
            let (vertex_bind_offset, vertex_offset_rows) =
                match i32::try_from(vertex_offset / stride) {
                    Ok(rows) => (vertex_offset % stride, rows),
                    Err(_) => (vertex_offset, 0),
                };
            let (index_bind_offset, first_index) =
                match u32::try_from(index_offset / width.bytes() as u64) {
                    Ok(first) => (0, first),
                    Err(_) => (index_offset, 0),
                };
            Some(GeometryPlacement {
                vertex_offset,
                vertex_bind_offset,
                vertex_offset_rows,
                zero_vertex_offset,
                index_offset,
                index_bind_offset,
                first_index,
                end,
                pad: (vertex_offset - self.head) + (index_offset - after_zero),
            })
        })();
        match placed {
            Some(placement) => {
                self.head = placement.end;
                self.placements += 1;
                self.pad += placement.pad;
                Ok(placement)
            }
            None => {
                self.refused += 1;
                Err(refuse(IneligibleReason::ResourceLimit, packed_bytes as u64))
            }
        }
    }

    /// Rewind the ring whole. The caller calls this only
    /// after the owning slot's fence completed; rewinding
    /// earlier would recycle geometry the GPU may still
    /// fetch.
    pub fn rewind(&mut self) {
        self.head = 0;
    }
}

#[cfg(test)]
#[path = "vertex_dual_run_test.rs"]
mod dual_run_tests;

#[cfg(test)]
mod tests {
    use super::*;

    fn linked(location: u32, base_lane: u32) -> LinkedAttribute {
        LinkedAttribute {
            location,
            base_lane,
            fill: [0.0, 0.0, 0.0, 1.0],
            observed: [true; 4],
            int_fetch: None,
            guest_components: None,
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

    fn limits() -> VertexLimits {
        VertexLimits {
            max_attributes: 16,
            max_binding_stride: 2048,
            max_attribute_offset: 2047,
            max_draw_indexed_index_value: (1 << 24) - 1,
        }
    }

    #[test]
    fn every_guest_format_spells_its_native_fetch() {
        for format in 0..=10u8 {
            for components in 1..=4u8 {
                let native = native_format(format, components).expect("native spelling");
                assert_eq!(
                    native.bytes(),
                    u32::from(component_bytes(format).expect("width")) * u32::from(components),
                    "format {format} x{components}"
                );
            }
        }
        assert_eq!(native_format(11, 4), None);
        assert_eq!(native_format(9, 0), None);
        assert_eq!(native_format(9, 5), None);
        for format in 0..=3u8 {
            assert!(integer_format(format, 3).is_some());
        }
        assert_eq!(integer_format(4, 4), None);
        assert_eq!(integer_format(0, 0), None);
    }

    #[test]
    fn refusals_name_their_family_and_detail() {
        let at_limit = judge_layout([linked(16, 0)].into_iter(), &[], limits(), |_| true);
        assert_eq!(
            at_limit.expect_err("location past the device"),
            refuse(IneligibleReason::Attribute, 16)
        );
        let unknown = judge_layout(
            [linked(0, 0)].into_iter(),
            &[guest(0, 0, 11, 4)],
            limits(),
            |_| true,
        );
        assert_eq!(
            unknown.expect_err("unknown guest format"),
            refuse(IneligibleReason::Attribute, 11)
        );
        let many: Vec<_> = (0..17).map(|i| linked(i % 16, i)).collect();
        assert_eq!(
            judge_layout(many.iter().copied(), &[], limits(), |_| true)
                .expect_err("count past the device")
                .reason,
            IneligibleReason::ResourceLimit
        );
        let layout = judge_layout([].into_iter(), &[], limits(), |_| true).expect("zero row");
        assert_eq!(layout.stride, 16);
        assert_eq!(
            judge_geometry(&layout, 0, 64, limits()).expect_err("zero guest stride"),
            refuse(IneligibleReason::Attribute, 0)
        );
        assert_eq!(
            judge_geometry(&layout, 16, 65, limits()).expect("whole vertices"),
            Geometry {
                vertex_count: 4,
                packed_bytes: 64
            }
        );
    }

    #[test]
    fn indices_draw_whole_primitives_and_clamp_past_the_stream() {
        // Triangle list, five indices: one whole triangle,
        // the partial pair ignored, its bytes uploaded.
        let indices: Vec<u8> = [0u16, 1, 2, 3, 99]
            .iter()
            .flat_map(|i| i.to_le_bytes())
            .collect();
        let plan = judge_indices(0, 5, &indices, false, 4, limits()).expect("whole triangle");
        assert_eq!(plan.whole_count, 3);
        assert_eq!(plan.upload_bytes, 10);
        assert!(plan.clamped, "the partial tail's index still clamps");
        let mut dst = vec![0xffu8; indices.len()];
        assert!(clamp_into(&mut dst, &indices, IndexWidth::U16, 4));
        assert_eq!(&dst[8..], &4u16.to_le_bytes());
        // Bytes that do not match the count, and an unknown
        // primitive, refuse by name.
        assert_eq!(
            judge_indices(0, 6, &indices, false, 4, limits())
                .expect_err("short index bytes")
                .reason,
            IneligibleReason::Index
        );
        assert_eq!(
            judge_indices(0x2000_0000, 3, &indices[..6], false, 4, limits())
                .expect_err("unknown primitive")
                .reason,
            IneligibleReason::Primitive
        );
        // The widest 16-bit index against a stream past
        // its reach is in range, and a clamp at the widest
        // nameable vertex names the zero vertex exact: the
        // unnameable spelling the judgement guards cannot
        // arise from 16-bit indices, and the guard stands
        // for the day a wider capture spells one.
        let far: Vec<u8> = [0u16, 1, u16::MAX]
            .iter()
            .flat_map(|i| i.to_le_bytes())
            .collect();
        assert!(judge_indices(0, 3, &far, false, 70_000, limits()).is_ok());
        let plan = judge_indices(0, 3, &far, false, u16::MAX as usize, limits())
            .expect("clamp names the zero vertex");
        assert!(plan.clamped);
    }

    #[test]
    fn indexed_values_stand_inside_the_device_limit() {
        let narrow = VertexLimits {
            max_draw_indexed_index_value: 7,
            ..limits()
        };
        let wide: Vec<u8> = [0u32, 1, 8]
            .iter()
            .flat_map(|i| i.to_le_bytes())
            .collect();
        assert_eq!(
            judge_indices(0, 3, &wide, true, 9, narrow)
                .expect_err("index past the device limit"),
            refuse(IneligibleReason::Index, 8)
        );
        let clamped: Vec<u8> = [0u32, 1, 99]
            .iter()
            .flat_map(|i| i.to_le_bytes())
            .collect();
        assert_eq!(
            judge_indices(0, 3, &clamped, true, 9, narrow)
                .expect_err("zero vertex past the device limit"),
            refuse(IneligibleReason::Index, 9)
        );
        // A stream wider than the limit still draws where
        // every submitted value stands inside it, and a
        // trailing partial index submits nothing.
        let inside: Vec<u8> = [0u32, 1, 7, 99]
            .iter()
            .flat_map(|i| i.to_le_bytes())
            .collect();
        assert!(judge_indices(0, 4, &inside, true, 9, narrow).is_ok());
        // The limit spells 32-bit indices alone.
        let short: Vec<u8> = [0u16, 1, 8]
            .iter()
            .flat_map(|i| i.to_le_bytes())
            .collect();
        assert!(judge_indices(0, 3, &short, false, 9, narrow).is_ok());
    }

    #[test]
    fn the_ring_places_geometry_whole_or_not_at_all() {
        let mut ring = GeometryRing::new(256);
        let first = ring
            .place(48, 24, 12, IndexWidth::U16)
            .expect("first placement");
        assert_eq!(
            first,
            GeometryPlacement {
                vertex_offset: 0,
                vertex_bind_offset: 0,
                vertex_offset_rows: 0,
                zero_vertex_offset: 48,
                index_offset: 72,
                index_bind_offset: 0,
                first_index: 36,
                end: 84,
                pad: 0,
            }
        );
        // The next vertices align to their row: 84 pads to
        // 96 at stride 24, spelled as row 4.
        let second = ring
            .place(24, 24, 6, IndexWidth::U16)
            .expect("second placement");
        assert_eq!(second.vertex_offset, 96);
        assert_eq!(second.vertex_bind_offset, 0);
        assert_eq!(second.vertex_offset_rows, 4);
        assert_eq!(second.first_index, 72);
        assert_eq!(second.zero_vertex_offset, 120);
        assert_eq!(second.index_offset, 144);
        assert_eq!(second.end, 150);
        assert_eq!(ring.pad(), 12);
        // Past the cap the placement refuses whole and the
        // head stands where it was.
        let refused = ring
            .place(240, 24, 12, IndexWidth::U16)
            .expect_err("past the cap");
        assert_eq!(refused.reason, IneligibleReason::ResourceLimit);
        assert_eq!(ring.head(), 150);
        assert_eq!(ring.refused(), 1);
        ring.rewind();
        assert_eq!(ring.head(), 0);
        assert_eq!(
            ring.place(48, 24, 12, IndexWidth::U16)
                .expect("after rewind"),
            first
        );
    }
}
