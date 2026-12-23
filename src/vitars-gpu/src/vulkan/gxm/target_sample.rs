//! Sampling earlier targets under another descriptor, by
//! reconstructing the guest byte space they left behind.
//!
//! Each attachment readback is first encoded into its guest
//! format's own bytes at its guest pitch - the bytes the
//! hardware store would have left in memory - and the
//! surfaces are overlaid in pass order: a later surface
//! overwrites the tight-row bytes it wrote, and earlier
//! bytes remain everywhere else, in its pitch padding and
//! past its end alike. Each descriptor texel is then
//! decoded from the overlaid bytes under its own base
//! format and channel swizzle. Any spelling whose tight
//! rows the overlay covers is therefore exact: another
//! texel width, a byte offset into a surface, a swizzle, a
//! pitch of its own, the old view of an address a later
//! pass reformatted over only part of. A descriptor
//! starting at a surface's base or within the alias slack
//! past it keeps the spelling a single surface has always
//! had: bytes no surface wrote read zero where a surface's
//! pitch padding or the one guest row past its end puts
//! them. A descriptor starting further into a surface -
//! a sub-rectangle deep inside a large target - is exact
//! only where every tight row is a live surface's tight
//! row, with no zero grace: coverage itself is then the
//! witness that it names those surfaces and not a
//! recycled allocation beside them. A descriptor crossing
//! from the colour overlay into an earlier depth or
//! stencil plane reconstructs from the mixed byte space
//! instead: every writer in pass order, the latest write
//! of each byte answering it, plane guest bytes injected
//! where the plane wrote last within a small cap. What
//! refuses is a spelling the byte space cannot honour: a
//! compressed, planar or paletted payload, a cube, a
//! non-identity raw plan, a tight row the applicable
//! coverage does not cover, or a format at either end
//! with no established layout.
//!
//! The encode mirrors the core writeback's row encoders
//! where they exist and is the inverse of the core texture
//! decoder elsewhere, so a target sampled through the
//! texture form of its own colour format reads back the
//! colour that was rendered, quantised to that format.

use vitars_platform::gpu::{GxmTexture, RttTarget, TexelSeam, Texels};

use super::msaa_raw::stored_extent;
use super::state::ColourKind;
use crate::gxm::{
    f32_to_half, float_guest_chain_present, guest_chain_selected, guest_levels_rule,
    guest_mip_bytes, half_to_f32, mip_chain_cap, mips_for_texture,
};

/// How far past a target's base a sampled texture may start
/// and still take the zero grace, matching the wgpu chain's
/// alias slack: one row of the widest panel, far short of
/// the next surface a title allocates. Past it, tight-row
/// coverage alone answers.
pub(super) const TARGET_SAMPLE_SLACK: u32 = 4096;

/// The largest descriptor image reconstruction will build,
/// the planning arena's own budget: past it the scene
/// refuses whole rather than allocating first.
const TARGET_SAMPLE_MAX_BYTES: u64 = 512 * 1024 * 1024;

pub(super) fn selector(texture: &GxmTexture) -> u32 {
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

/// The attachment kind a surface's format and gamma
/// spell, for a log naming the surface whole.
pub(super) fn surface_kind(surface: &TargetSurface) -> ColourKind {
    kind_of(
        surface.addr,
        surface.width,
        surface.height,
        surface.stride_px,
        surface.format,
        surface.gamma,
    )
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
fn descriptor_supported(texture: &GxmTexture) -> bool {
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

/// One earlier colour surface in the guest byte space: its
/// address, extent, pitch and format, in pass order with
/// the surfaces around it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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

/// The most row intervals one reconstruction will walk,
/// descriptor and surfaces together: past it the scene
/// refuses whole rather than enumerating first, as past
/// the byte budget above.
const TARGET_SAMPLE_MAX_INTERVALS: usize = 1 << 20;

/// How a plane writer's guest bytes are laid out, by
/// the `zlsControl` type field: `LINEAR` (0) rows at
/// the stride, or `TILED` (0x11000). The tiled layout
/// past its first tile is not established in this tree
/// - the stencil mirror and the transfer path both
/// refuse it by that name, and no colour or texture
/// tiled decode here spells it - so a tiled writer is
/// injectable only over the one segment every tiled
/// spelling shares with linear: the first tile stands
/// at the plane base and its first row begins
/// left-to-right as row 0 does, samples (0,0), (1,0),
/// ... up to the tile width. Tiled is its own type
/// beside the Morton swizzled layout, not that layout.
/// Every guest byte past that segment keeps the
/// refusal a non-injectable plane has always had,
/// however small the crossing; a later colour write
/// over it still wins, as over any plane byte.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum PlaneLayout {
    Linear,
    Tiled,
}

/// Samples in a tiled plane's first tile row: the
/// segment above, and the whole of what a tiled
/// writer injects.
const TILED_ORIGIN_SAMPLES: u32 = 32;

/// One earlier pass's depth and stencil planes in the
/// guest byte space, where their guest form is known
/// exactly: the plane addresses, the stored extent, the
/// row stride in samples and the `zlsControl` format
/// field. A descriptor the colour overlay covers except
/// where it crosses into such a plane - the measured
/// chain's last texel is the first two D16 samples of
/// the plane allocated where the colour surface ends -
/// reconstructs from both: colour bytes where colour
/// wrote last, plane guest bytes where the plane did.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct PlaneWriter {
    pub(super) depth_addr: u32,
    pub(super) stencil_addr: u32,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) stride_samples: u32,
    pub(super) guest_format: u32,
    pub(super) layout: PlaneLayout,
}

impl PlaneWriter {
    /// Guest bytes a depth sample holds, zero where the
    /// surface is stencil alone.
    pub(super) fn depth_sample_bytes(&self) -> usize {
        match self.guest_format {
            // S8: no depth plane.
            0x0002_2000 => 0,
            // D16.
            0x0244_4000 => 2,
            // DF32/DF32M and their _S8 pair, packed S8D24.
            _ => 4,
        }
    }

    /// Whether a separate stencil plane stands beside
    /// the depth plane (packed S8D24 holds its stencil
    /// in the depth word, DF32/D16 write none).
    pub(super) fn has_stencil_plane(&self) -> bool {
        matches!(self.guest_format, 0x0002_2000 | 0x0006_6000 | 0x000E_E000)
    }

    /// Whether the depth aspect holds guest bytes the
    /// reconstruction injects.
    pub(super) fn writes_depth(&self) -> bool {
        self.depth_sample_bytes() > 0
    }

    /// Whether the stencil aspect holds guest bytes,
    /// packed into the depth word or in its own plane.
    pub(super) fn writes_stencil(&self) -> bool {
        self.has_stencil_plane() || self.guest_format == 0x0126_6000
    }

    /// Guest bytes at the named plane's base a tiled
    /// writer injects: its first tile row, at the
    /// plane's sample width, where guest offset, tight
    /// offset and row 0 all spell the same bytes. A
    /// linear writer injects its whole tight rows and
    /// answers `None` here.
    pub(super) fn tiled_origin_bytes(&self, stencil: bool) -> Option<usize> {
        if self.layout != PlaneLayout::Tiled {
            return None;
        }
        let sample = if stencil {
            usize::from(self.has_stencil_plane())
        } else {
            self.depth_sample_bytes()
        };
        Some(self.width.min(TILED_ORIGIN_SAMPLES) as usize * sample)
    }

    /// The planes' guest spans, depth then stencil, at
    /// the row stride: what a descriptor crossing either
    /// intersects, padding included. A tiled plane
    /// claims the same span; only its origin segment
    /// above is injectable, the rest stands blocked.
    pub(super) fn ranges(&self) -> [(u32, u64); 2] {
        let rows = |sample: usize| {
            (self.stride_samples as u64)
                .saturating_mul(sample as u64)
                .saturating_mul(self.height as u64)
        };
        [
            (self.depth_addr, rows(self.depth_sample_bytes())),
            (
                if self.has_stencil_plane() {
                    self.stencil_addr
                } else {
                    0
                },
                if self.has_stencil_plane() {
                    rows(1)
                } else {
                    0
                },
            ),
        ]
    }
}

/// One byte range of a plane's tight guest rows an
/// injection reads: `offset`/`len` in the named plane's
/// tight layout (depth samples at their guest width,
/// stencil a byte a sample), never the whole plane
/// unless the injection itself spans it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct PlaneRange {
    pub(super) stencil: bool,
    pub(super) offset: usize,
    pub(super) len: usize,
}

/// One plane crossing asked of the retained surface:
/// the writer and exactly the tight byte ranges the
/// judged injections read, so the provider copies only
/// the texels covering them instead of reading the
/// whole retained plane back for a boundary sliver.
pub(super) struct PlaneRequest<'a> {
    pub(super) writer: &'a PlaneWriter,
    pub(super) ranges: &'a [PlaneRange],
}

/// One crossed piece of a plane's guest bytes: tight
/// bytes starting at `offset` in the named plane, depth
/// in its guest sample form (D16 u16 quantised, DF32
/// f32, S8D24 packed over stencil), stencil a byte a
/// sample where a separate plane stands. A piece may
/// cover more than the range that asked for it - the
/// whole texels that range touched - and no more.
pub(super) struct PlaneSegment {
    pub(super) stencil: bool,
    pub(super) offset: usize,
    pub(super) bytes: Vec<u8>,
}

/// One plane writer's crossed guest bytes, sparse: the
/// pieces the injections asked for, and how many aspect
/// bytes the copy that produced them moved, so a log or
/// test can price the crossing against the whole plane
/// it replaces.
pub(super) struct PlaneBytes {
    pub(super) segments: Vec<PlaneSegment>,
    pub(super) copied_bytes: u64,
}

impl PlaneBytes {
    /// The tight byte ranges of `wanted` no crossed
    /// piece covers yet, coalesced: what a second
    /// descriptor injecting the same writer still has
    /// to cross, and nothing it already holds.
    pub(super) fn missing_ranges(&self, wanted: &[PlaneRange]) -> Vec<PlaneRange> {
        let mut missing = Vec::new();
        for range in coalesce_plane_ranges(wanted) {
            let mut pieces = vec![(range.offset, range.offset + range.len)];
            for segment in self
                .segments
                .iter()
                .filter(|segment| segment.stencil == range.stencil)
            {
                let (start, end) = (segment.offset, segment.offset + segment.bytes.len());
                let mut kept = Vec::new();
                for (at, until) in pieces {
                    if end <= at || start >= until {
                        kept.push((at, until));
                        continue;
                    }
                    if start > at {
                        kept.push((at, start));
                    }
                    if end < until {
                        kept.push((end, until));
                    }
                }
                pieces = kept;
            }
            missing.extend(pieces.into_iter().map(|(at, until)| PlaneRange {
                stencil: range.stencil,
                offset: at,
                len: until - at,
            }));
        }
        missing
    }
}

/// `ranges` sorted and merged where they overlap or
/// touch in one plane, empties dropped: the fewest
/// ranges spelling the same bytes.
pub(super) fn coalesce_plane_ranges(ranges: &[PlaneRange]) -> Vec<PlaneRange> {
    let mut sorted: Vec<PlaneRange> = ranges
        .iter()
        .copied()
        .filter(|range| range.len > 0)
        .collect();
    sorted.sort_unstable_by_key(|range| (range.stencil, range.offset));
    let mut merged: Vec<PlaneRange> = Vec::with_capacity(sorted.len());
    for range in sorted {
        match merged.last_mut() {
            Some(last)
                if last.stencil == range.stencil && range.offset <= last.offset + last.len =>
            {
                last.len = (last.offset + last.len).max(range.offset + range.len) - last.offset;
            }
            _ => merged.push(range),
        }
    }
    merged
}

/// One rectangle of plane texels a copy must move to
/// answer a range, in the named guest plane.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct PlaneRect {
    pub(super) stencil: bool,
    pub(super) x: u32,
    pub(super) y: u32,
    pub(super) width: u32,
    pub(super) height: u32,
}

/// The texel rectangles covering `ranges` of `writer`'s
/// planes, and nothing else: each range's texels row by
/// row, overlapping spans in a row merged, equal spans
/// in consecutive rows folded into one rectangle. A
/// four-byte intersection mid-plane is the two texels
/// it names, not the rows around them and not the
/// plane. `None` where a range names a plane the
/// writer does not write or runs past its tight rows,
/// so a malformed request refuses instead of copying
/// outside the retained image, and where a tiled
/// writer's range leaves its origin segment: past it
/// the guest offset of a texel is not established, so
/// no rectangle here could name it exactly. Within
/// the segment the tight offset is the guest offset
/// and row 0's texels answer it.
pub(super) fn plane_copy_rects(
    writer: &PlaneWriter,
    ranges: &[PlaneRange],
) -> Option<Vec<PlaneRect>> {
    if writer.width == 0 || writer.height == 0 {
        return ranges.is_empty().then(Vec::new);
    }
    // (stencil, row, first texel, last texel) per row a
    // range touches.
    let mut spans: Vec<(bool, u32, u32, u32)> = Vec::new();
    for range in coalesce_plane_ranges(ranges) {
        let sample = if range.stencil {
            usize::from(writer.has_stencil_plane())
        } else {
            writer.depth_sample_bytes()
        };
        if sample == 0 {
            return None;
        }
        if let Some(origin) = writer.tiled_origin_bytes(range.stencil)
            && range.offset.checked_add(range.len)? > origin
        {
            return None;
        }
        let tight = (writer.width as usize)
            .checked_mul(writer.height as usize)?
            .checked_mul(sample)?;
        if range.offset.checked_add(range.len)? > tight {
            return None;
        }
        let first = range.offset / sample;
        let last = (range.offset + range.len - 1) / sample;
        let width = writer.width as usize;
        for row in first / width..=last / width {
            let lo = first.max(row * width) - row * width;
            let hi = last.min(row * width + width - 1) - row * width;
            spans.push((range.stencil, row as u32, lo as u32, hi as u32));
        }
    }
    spans.sort_unstable();
    let mut rects: Vec<PlaneRect> = Vec::new();
    for (stencil, y, lo, hi) in spans {
        // Merge into the open rectangle where this span
        // continues it: same plane and texel span on the
        // next row down, or an overlapping span in the
        // row it already covers.
        if let Some(rect) = rects.last_mut()
            && rect.stencil == stencil
            && rect.x <= hi + 1
            && lo <= rect.x + rect.width
            && (y == rect.y + rect.height - 1
                || (y == rect.y + rect.height && rect.x == lo && rect.x + rect.width - 1 == hi))
        {
            if y == rect.y + rect.height {
                rect.height += 1;
            } else {
                let end = (rect.x + rect.width).max(hi + 1);
                rect.x = rect.x.min(lo);
                rect.width = end - rect.x;
            }
            continue;
        }
        rects.push(PlaneRect {
            stencil,
            x: lo,
            y,
            width: hi - lo + 1,
            height: 1,
        });
    }
    Some(rects)
}

/// One writer of the guest byte space, in pass order: a
/// standing colour surface by its index among the
/// overlay's surfaces, or a drawn pass's planes. A plane
/// writer is injectable only where it carries its
/// [`PlaneWriter`] - known guest form, retained in the
/// chain - and otherwise stands by its spans alone: a
/// byte it wrote last refuses, however exactly colour
/// covers the rest, as the overlay alone always has.
pub(super) enum ByteWriter {
    Colour(usize),
    Plane {
        ranges: [(u32, u64); 2],
        writer: Option<PlaneWriter>,
    },
}

/// The most plane bytes one descriptor's reconstruction
/// injects. The measured intersection is a four-byte
/// allocation-boundary sliver; 64 KiB covers a tail
/// crossing many rows while bounding the per-binding
/// sweep and copy, and a descriptor reading more of a
/// plane than that is a plane sample in disguise, which
/// the exact depth spelling serves or the chain refuses.
const MIXED_PLANE_MAX_BYTES: usize = 64 * 1024;

/// The most injection segments one reconstruction walks,
/// on the same bound.
const MIXED_PLANE_MAX_SEGMENTS: usize = 16 * 1024;

/// A surface's guest geometry, when its format has an
/// established layout the attachment encodes into.
struct SurfaceGeometry {
    surface: TargetSurface,
    kind: ColourKind,
    guest_bpp: usize,
    pitch: u128,
    tight: u128,
}

impl SurfaceGeometry {
    fn new(surface: TargetSurface) -> Option<Self> {
        let kind = kind_of(
            surface.addr,
            surface.width,
            surface.height,
            surface.stride_px,
            surface.format,
            surface.gamma,
        );
        let guest_bpp = guest_bytes_per_pixel(surface.format)?;
        if surface.width == 0 || surface.height == 0 || !encode_supported(kind, surface.format) {
            return None;
        }
        Some(Self {
            surface,
            kind,
            guest_bpp,
            pitch: surface.stride_px.max(surface.width) as u128 * guest_bpp as u128,
            tight: surface.width as u128 * guest_bpp as u128,
        })
    }

    fn span(&self) -> u128 {
        self.pitch * self.surface.height as u128
    }
}

/// The descriptor's tight rows and the surfaces' geometry,
/// when the descriptor is a spelling reconstruction can
/// honour at all. Coverage is judged separately. Written
/// guest bytes do not refuse: the surfaces are ones an
/// earlier pass in this chain rendered, so the chain
/// proves which surface the address names and the guest
/// bytes are a previous frame's writeback, stale by
/// construction. A sample only a retained surface answers
/// still needs the unwritten witness, and its caller
/// enforces it, so a recycled allocation the guest wrote
/// is never claimed for that surface.
struct OverlayShape {
    desc_bpp: usize,
    rows: Vec<(u128, u128, u32)>,
    geometries: Vec<Option<SurfaceGeometry>>,
    /// Starts at a surface's base or within the alias
    /// slack past it, so the zero grace applies. Past the
    /// slack only tight-row coverage answers.
    anchored: bool,
}

fn overlay_shape(texture: &GxmTexture, surfaces: &[TargetSurface]) -> Option<OverlayShape> {
    let desc_bpp = descriptor_bytes(texture.base_format)?;
    let tight_row = texture.width as u128 * desc_bpp as u128;
    if texture.width == 0
        || texture.height == 0
        || texture.faces != 1
        || texture.compressed.is_some()
        || texture.planar_yuv.is_some()
        || !raw_payload_is_identity(texture)
        || !descriptor_supported(texture)
        || (texture.row_bytes as u128) < tight_row
        || texture.width as u128 * texture.height as u128 * texture.texel.bytes_per_texel() as u128
            > TARGET_SAMPLE_MAX_BYTES as u128
        || texture.height as usize > TARGET_SAMPLE_MAX_INTERVALS
    {
        return None;
    }
    let geometries: Vec<Option<SurfaceGeometry>> =
        surfaces.iter().map(|surface| SurfaceGeometry::new(*surface)).collect();
    // The descriptor starts at a surface's base or within
    // the alias slack past it, the witness that it names
    // that allocation and not a recycled one beside it.
    // Further in, tight-row coverage is the witness, and
    // the coverage judgement applies no zero grace.
    let anchored = geometries.iter().flatten().any(|geometry| {
        texture.data_addr >= geometry.surface.addr
            && texture.data_addr - geometry.surface.addr <= TARGET_SAMPLE_SLACK
    });
    let rows = (0..texture.height)
        .map(|y| {
            let start = texture.data_addr as u128 + y as u128 * texture.row_bytes as u128;
            (start, start + tight_row, y)
        })
        .collect();
    Some(OverlayShape {
        desc_bpp,
        rows,
        geometries,
        anchored,
    })
}

/// The row intervals of one pitched surface intersecting
/// `[lo, hi)`, as `(start, end, row)`, or `None` past the
/// interval budget. Only rows the span can touch are
/// enumerated, however tall the surface declares itself.
fn row_intervals(
    base: u128,
    pitch: u128,
    width: u128,
    height: u32,
    lo: u128,
    hi: u128,
    budget: &mut usize,
) -> Option<Vec<(u128, u128, u32)>> {
    if width == 0 || pitch == 0 || height == 0 || hi <= base {
        return Some(Vec::new());
    }
    let first = lo.saturating_sub(base + width - 1) / pitch;
    let end = (((hi - 1 - base) / pitch) + 1).min(height as u128);
    if end <= first {
        return Some(Vec::new());
    }
    let count = usize::try_from(end - first).ok()?;
    *budget = budget.checked_sub(count)?;
    let mut intervals = Vec::with_capacity(count);
    for y in first..end {
        let start = base + y * pitch;
        if start < hi && start + width > lo {
            intervals.push((start, start + width, y as u32));
        }
    }
    Some(intervals)
}

/// Whether two sorted row-interval lists share a byte.
fn intervals_intersect(a: &[(u128, u128, u32)], b: &[(u128, u128, u32)]) -> bool {
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        if a[i].0 < b[j].1 && b[j].0 < a[i].1 {
            return true;
        }
        if a[i].1 <= b[j].1 {
            i += 1;
        } else {
            j += 1;
        }
    }
    false
}

/// One surface's tight-row intervals over the descriptor's
/// span. A surface with no established layout is priced at
/// four bytes a pixel, as the chain prices its range, so
/// its rows still claim the bytes it may have written.
fn tight_intervals(
    surface: &TargetSurface,
    geometry: Option<&SurfaceGeometry>,
    lo: u128,
    hi: u128,
    budget: &mut usize,
) -> Option<Vec<(u128, u128, u32)>> {
    let (pitch, tight) = match geometry {
        Some(geometry) => (geometry.pitch, geometry.tight),
        None => {
            let bpp = guest_bytes_per_pixel(surface.format).unwrap_or(4) as u128;
            (
                surface.stride_px.max(surface.width) as u128 * bpp,
                surface.width as u128 * bpp,
            )
        }
    };
    row_intervals(surface.addr as u128, pitch, tight, surface.height, lo, hi, budget)
}

/// Whether the overlay of `surfaces`, in pass order, covers
/// every tight row of `texture`: each byte is a surface's
/// tight-row byte, or - only for a slack-anchored
/// descriptor - zero in a surface's pitch padding or the
/// one guest row past its end. A surface whose layout
/// reconstruction cannot encode refuses the spelling when
/// its rows touch the descriptor's, whatever covers the
/// rest: those bytes are its, in a form nothing here reads.
fn overlay_covers(
    shape: &OverlayShape,
    surfaces: &[TargetSurface],
    extra: &[(u128, u128)],
) -> bool {
    let lo = shape.rows.first().map_or(0, |row| row.0);
    let hi = shape.rows.last().map_or(0, |row| row.1);
    let mut budget = TARGET_SAMPLE_MAX_INTERVALS - shape.rows.len();
    let mut covered: Vec<(u128, u128)> = Vec::new();
    for (surface, geometry) in surfaces.iter().zip(&shape.geometries) {
        let Some(tight) = tight_intervals(surface, geometry.as_ref(), lo, hi, &mut budget) else {
            return false;
        };
        if geometry.is_none() {
            if intervals_intersect(&tight, &shape.rows) {
                return false;
            }
            continue;
        }
        let geometry = geometry.as_ref().expect("checked");
        covered.extend(tight.iter().map(|&(start, end, _)| (start, end)));
        if !shape.anchored {
            continue;
        }
        // The zero grace: pitch padding, and one guest row
        // past the surface's end.
        if geometry.pitch > geometry.tight {
            let Some(padding) = row_intervals(
                surface.addr as u128 + geometry.tight,
                geometry.pitch,
                geometry.pitch - geometry.tight,
                surface.height,
                lo,
                hi,
                &mut budget,
            ) else {
                return false;
            };
            covered.extend(padding.iter().map(|&(start, end, _)| (start, end)));
        }
        let past_end = surface.addr as u128 + geometry.span();
        if past_end < hi && past_end + geometry.pitch > lo {
            covered.push((past_end, past_end + geometry.pitch));
        }
    }
    // Bytes a plane writer wrote last and the mixed
    // reconstruction injects cover as tight rows do.
    covered.extend_from_slice(extra);
    covered.sort_unstable();
    let mut merged: Vec<(u128, u128)> = Vec::with_capacity(covered.len());
    for interval in covered {
        match merged.last_mut() {
            Some(last) if interval.0 <= last.1 => last.1 = last.1.max(interval.1),
            _ => merged.push(interval),
        }
    }
    let mut at = 0;
    shape.rows.iter().all(|&(start, end, _)| {
        while at < merged.len() && merged[at].1 <= start {
            at += 1;
        }
        at < merged.len() && merged[at].0 <= start && merged[at].1 >= end
    })
}

/// The descriptor's tight-row shape - tight width and
/// pitch - when its format is a byte space at all; a
/// format reconstruction cannot honour is priced at its
/// seam width, so a claim on its bytes is never
/// understated. Rows are spelled a row at a time by
/// [`descriptor_row`]: collecting them allocated a
/// vector sized by the descriptor's height a judgement,
/// and the judgements below walk them in order anyway.
fn descriptor_row_shape(texture: &GxmTexture) -> Option<(u128, u128)> {
    if texture.width == 0
        || texture.height == 0
        || texture.height as usize > TARGET_SAMPLE_MAX_INTERVALS
    {
        return None;
    }
    let tight = texture.width as u128
        * descriptor_bytes(texture.base_format).unwrap_or_else(|| texture.texel.bytes_per_texel())
            as u128;
    // The rows sit at the descriptor's own pitch, even a
    // pitch under the tight row: those are the bytes it
    // reads, overlapping or not.
    Some((tight, texture.row_bytes as u128))
}

/// Row `y` of the descriptor's tight rows, as
/// `(start, end, y)`.
fn descriptor_row(texture: &GxmTexture, tight: u128, pitch: u128, y: u32) -> (u128, u128, u32) {
    let start = texture.data_addr as u128 + y as u128 * pitch;
    (start, start + tight, y)
}

/// Whether the descriptor's tight rows share a byte with
/// `[addr, addr + bytes)`. A descriptor too tall to walk
/// answers yes: a claim is never waved through on size.
pub(super) fn descriptor_tight_intersects_range(
    texture: &GxmTexture,
    addr: u32,
    bytes: u64,
) -> bool {
    if addr == 0 || bytes == 0 {
        return false;
    }
    let Some((tight, pitch)) = descriptor_row_shape(texture) else {
        return texture.width > 0 && texture.height > 0;
    };
    let (lo, hi) = (addr as u128, addr as u128 + bytes as u128);
    (0..texture.height).any(|y| {
        let (start, end, _) = descriptor_row(texture, tight, pitch, y);
        start < hi && lo < end
    })
}

/// Whether a surface's tight rows share a byte with the
/// descriptor's tight rows. Both row lists are spelled
/// in order and merged a row at a time, as
/// [`intervals_intersect`] merges the collected lists:
/// neither side allocates a vector sized by its height.
pub(super) fn surface_tight_intersects_descriptor(
    texture: &GxmTexture,
    surface: &TargetSurface,
) -> bool {
    let Some((tight, pitch)) = descriptor_row_shape(texture) else {
        return texture.width > 0 && texture.height > 0;
    };
    let lo = descriptor_row(texture, tight, pitch, 0).0;
    let hi = descriptor_row(texture, tight, pitch, texture.height - 1).1;
    let geometry = SurfaceGeometry::new(*surface);
    // The surface's tight rows over the descriptor's
    // span, priced as `tight_intervals` prices them: a
    // surface with no established layout at four bytes a
    // pixel, and the same interval budget, past which
    // the answer is yes rather than a walk.
    let (surface_pitch, surface_tight) = match &geometry {
        Some(geometry) => (geometry.pitch, geometry.tight),
        None => {
            let bpp = guest_bytes_per_pixel(surface.format).unwrap_or(4) as u128;
            (
                surface.stride_px.max(surface.width) as u128 * bpp,
                surface.width as u128 * bpp,
            )
        }
    };
    let base = surface.addr as u128;
    if surface_tight == 0 || surface_pitch == 0 || surface.height == 0 || hi <= base {
        return false;
    }
    let first = lo.saturating_sub(base + surface_tight - 1) / surface_pitch;
    let end = (((hi - 1 - base) / surface_pitch) + 1).min(surface.height as u128);
    if end <= first {
        return false;
    }
    if end - first > TARGET_SAMPLE_MAX_INTERVALS as u128 {
        return true;
    }
    // The next surface row the span can touch, as
    // `row_intervals` filters them.
    let mut surface_y = first;
    let mut surface_row = loop {
        if surface_y >= end {
            return false;
        }
        let start = base + surface_y * surface_pitch;
        if start < hi && start + surface_tight > lo {
            break (start, start + surface_tight);
        }
        surface_y += 1;
    };
    let mut y = 0;
    loop {
        let (start, end_row, _) = descriptor_row(texture, tight, pitch, y);
        if surface_row.0 < end_row && start < surface_row.1 {
            return true;
        }
        if surface_row.1 <= end_row {
            surface_y += 1;
            surface_row = loop {
                if surface_y >= end {
                    return false;
                }
                let start = base + surface_y * surface_pitch;
                if start < hi && start + surface_tight > lo {
                    break (start, start + surface_tight);
                }
                surface_y += 1;
            };
        } else {
            y += 1;
            if y >= texture.height {
                return false;
            }
        }
    }
}

/// The one overlay judgement every consumer shares: the
/// descriptor's shape where the overlay of `surfaces`
/// covers it exactly - slack-anchored with the zero
/// grace, or far with tight rows alone - and `None`
/// where it does not. The exact predicate, the byte
/// reconstruction and the byte-view copies all answer
/// through here, so no path can claim a spelling another
/// refuses.
fn overlay_judged(texture: &GxmTexture, surfaces: &[TargetSurface]) -> Option<OverlayShape> {
    let shape = overlay_shape(texture, surfaces)?;
    overlay_covers(&shape, surfaces, &[]).then_some(shape)
}

/// Whether a texture naming earlier targets' bytes reads
/// them exactly under its own descriptor, by the overlay
/// above. Levels and gamma are the binding's sampler state
/// and stay the binding's, as they do for an ordinary
/// texture here.
pub(super) fn exact_overlay_sample(texture: &GxmTexture, surfaces: &[TargetSurface]) -> bool {
    overlay_judged(texture, surfaces).is_some()
}

/// One plane's bytes landing in the descriptor's guest
/// rows: `(row offset, plane tight offset, length)`
/// segments, in the order the reverse walk found them.
pub(super) struct PlaneInjection {
    pub(super) writer: PlaneWriter,
    pub(super) stencil: bool,
    pub(super) segments: Vec<(usize, usize, usize)>,
}

/// A descriptor's mixed reconstruction, judged whole:
/// the plane bytes to inject over the colour overlay.
/// Empty where the overlay alone is exact and every
/// plane byte a later colour write overwrote.
pub(super) struct MixedPlan {
    pub(super) injections: Vec<PlaneInjection>,
}

/// One writer's bytes clipped to the descriptor's tight
/// rows: guest interval, offset in the descriptor's
/// guest rows, offset in the writer's tight rows.
struct WriterSegment {
    start: u128,
    end: u128,
    dst: usize,
    src: usize,
}

/// Clip sorted writer row intervals `(start, end, row)`
/// of tight width `tight` to the descriptor's rows.
fn clip_to_rows(
    intervals: &[(u128, u128, u32)],
    tight: u128,
    rows: &[(u128, u128, u32)],
    desc_tight: usize,
) -> Option<Vec<WriterSegment>> {
    let mut segments = Vec::new();
    let (mut i, mut j) = (0, 0);
    while i < intervals.len() && j < rows.len() {
        let (start, end) = (
            intervals[i].0.max(rows[j].0),
            intervals[i].1.min(rows[j].1),
        );
        if start < end {
            segments.push(WriterSegment {
                start,
                end,
                dst: rows[j].2 as usize * desc_tight + usize::try_from(start - rows[j].0).ok()?,
                src: intervals[i].2 as usize * usize::try_from(tight).ok()?
                    + usize::try_from(start - intervals[i].0).ok()?,
            });
        }
        if intervals[i].1 <= rows[j].1 {
            i += 1;
        } else {
            j += 1;
        }
    }
    Some(segments)
}

/// Judge `texture` against the mixed byte space
/// `writers` left in pass order over the overlay's
/// `surfaces`: exact where every tight byte is covered
/// by a colour tight row, the anchored zero grace, or a
/// plane byte the plan injects, and the latest writer
/// of every byte is one the reconstruction can spell -
/// colour, or an injectable plane within the byte cap.
/// A byte a non-injectable plane wrote last, a byte
/// nothing covers, a descriptor no colour byte touches
/// (a plane reinterpretation, not a mixed tail), and an
/// intersection past the cap all refuse. A linear
/// plane's stride padding is no writer's byte: the
/// store lands tight rows there, so a descriptor byte
/// in the padding keeps the earlier writer or grace it
/// already had. A tiled plane injects its origin
/// segment alone and blocks the rest of its span,
/// padding included: which texel a byte past the
/// segment holds is not established.
pub(super) fn mixed_overlay_plan(
    texture: &GxmTexture,
    surfaces: &[TargetSurface],
    writers: &[ByteWriter],
) -> Option<MixedPlan> {
    let shape = overlay_shape(texture, surfaces)?;
    let desc_tight = texture.width as usize * shape.desc_bpp;
    let lo = shape.rows.first().map_or(0, |row| row.0);
    let hi = shape.rows.last().map_or(0, |row| row.1);
    let mut budget = TARGET_SAMPLE_MAX_INTERVALS - shape.rows.len();
    enum Kind {
        Colour,
        Inject(PlaneWriter, bool),
        Blocked,
    }
    let mut ordered: Vec<(Kind, Vec<WriterSegment>)> = Vec::new();
    let mut colour_touches = false;
    for writer in writers {
        match writer {
            ByteWriter::Colour(index) => {
                let surface = surfaces.get(*index)?;
                let geometry = shape.geometries.get(*index)?;
                let tight = tight_intervals(surface, geometry.as_ref(), lo, hi, &mut budget)?;
                if geometry.is_none() {
                    // As the overlay judgement: a surface
                    // whose layout nothing encodes refuses
                    // where its rows touch the descriptor.
                    if intervals_intersect(&tight, &shape.rows) {
                        return None;
                    }
                    continue;
                }
                let geometry = geometry.as_ref().expect("checked");
                let segments = clip_to_rows(&tight, geometry.tight, &shape.rows, desc_tight)?;
                colour_touches |= !segments.is_empty();
                ordered.push((Kind::Colour, segments));
            }
            ByteWriter::Plane {
                writer: Some(plane),
                ..
            } => {
                for (stencil, addr, sample) in [
                    (false, plane.depth_addr, plane.depth_sample_bytes()),
                    (
                        true,
                        plane.stencil_addr,
                        usize::from(plane.has_stencil_plane()),
                    ),
                ] {
                    if addr == 0 || sample == 0 {
                        continue;
                    }
                    if let Some(origin) = plane.tiled_origin_bytes(stencil) {
                        // A tiled writer injects its origin
                        // segment alone, guest offset and
                        // tight offset the same bytes; the
                        // rest of its span stands blocked
                        // as a non-injectable plane's does,
                        // padding included, so a byte past
                        // the segment it wrote last refuses
                        // and only a later colour write
                        // over it answers instead.
                        let base = addr as u128;
                        let span = plane.ranges()[usize::from(stencil)].1 as u128;
                        let inject = [(base, base + origin as u128, 0)];
                        let segments =
                            clip_to_rows(&inject, origin as u128, &shape.rows, desc_tight)?;
                        if !segments.is_empty() {
                            ordered.push((Kind::Inject(*plane, stencil), segments));
                        }
                        if span > origin as u128 {
                            let blocked = [(base + origin as u128, base + span, 0)];
                            let segments =
                                clip_to_rows(&blocked, 0, &shape.rows, desc_tight)?;
                            if !segments.is_empty() {
                                ordered.push((Kind::Blocked, segments));
                            }
                        }
                        continue;
                    }
                    let tight = plane.width as u128 * sample as u128;
                    let intervals = row_intervals(
                        addr as u128,
                        plane.stride_samples as u128 * sample as u128,
                        tight,
                        plane.height,
                        lo,
                        hi,
                        &mut budget,
                    )?;
                    let segments = clip_to_rows(&intervals, tight, &shape.rows, desc_tight)?;
                    if !segments.is_empty() {
                        ordered.push((Kind::Inject(*plane, stencil), segments));
                    }
                }
            }
            ByteWriter::Plane {
                ranges,
                writer: None,
            } => {
                // No guest form or no retained surface:
                // the whole span stands as the writer, as
                // the plane claim prices it, padding and
                // all.
                let mut spans: Vec<(u128, u128, u32)> = ranges
                    .iter()
                    .filter(|&&(addr, bytes)| addr != 0 && bytes > 0)
                    .map(|&(addr, bytes)| (addr as u128, addr as u128 + bytes as u128, 0))
                    .collect();
                spans.sort_unstable();
                let segments = clip_to_rows(&spans, 0, &shape.rows, desc_tight)?;
                if !segments.is_empty() {
                    ordered.push((Kind::Blocked, segments));
                }
            }
        }
    }
    if !colour_touches {
        return None;
    }
    // Latest writer wins, walked in reverse: a writer's
    // segments minus the bytes a later writer already
    // claimed are the bytes it wrote last.
    let mut claimed: Vec<(u128, u128)> = Vec::new();
    let mut injections: Vec<PlaneInjection> = Vec::new();
    let mut injected: Vec<(u128, u128)> = Vec::new();
    let mut total = 0usize;
    let mut segment_count = 0usize;
    for (kind, segments) in ordered.iter().rev() {
        for segment in segments {
            // The pieces of this segment no later writer
            // claimed.
            let mut pieces: Vec<(u128, u128)> = Vec::new();
            let mut at = segment.start;
            for &(start, end) in &claimed {
                if end <= at {
                    continue;
                }
                if start >= segment.end {
                    break;
                }
                if start > at {
                    pieces.push((at, start.min(segment.end)));
                }
                at = at.max(end);
                if at >= segment.end {
                    break;
                }
            }
            if at < segment.end {
                pieces.push((at, segment.end));
            }
            match kind {
                Kind::Colour => {}
                Kind::Blocked => {
                    if !pieces.is_empty() {
                        return None;
                    }
                }
                Kind::Inject(plane, stencil) => {
                    for (start, end) in pieces {
                        let len = usize::try_from(end - start).ok()?;
                        total = total.checked_add(len)?;
                        segment_count += 1;
                        if total > MIXED_PLANE_MAX_BYTES
                            || segment_count > MIXED_PLANE_MAX_SEGMENTS
                        {
                            return None;
                        }
                        let offset = usize::try_from(start - segment.start).ok()?;
                        injected.push((start, end));
                        let entry = match injections
                            .iter_mut()
                            .find(|held| held.writer == *plane && held.stencil == *stencil)
                        {
                            Some(entry) => entry,
                            None => {
                                injections.push(PlaneInjection {
                                    writer: *plane,
                                    stencil: *stencil,
                                    segments: Vec::new(),
                                });
                                injections.last_mut().expect("pushed")
                            }
                        };
                        entry
                            .segments
                            .push((segment.dst + offset, segment.src + offset, len));
                    }
                }
            }
        }
        // This writer's bytes stand claimed for every
        // earlier writer, merged into the sorted set.
        for segment in segments {
            claimed.push((segment.start, segment.end));
        }
        claimed.sort_unstable();
        let mut merged: Vec<(u128, u128)> = Vec::with_capacity(claimed.len());
        for interval in claimed.drain(..) {
            match merged.last_mut() {
                Some(last) if interval.0 <= last.1 => last.1 = last.1.max(interval.1),
                _ => merged.push(interval),
            }
        }
        claimed = merged;
    }
    overlay_covers(&shape, surfaces, &injected).then_some(MixedPlan { injections })
}

/// Whether `texture` names `surface` so exactly that the
/// retained GPU image binds as the texture whole: same
/// base, extent and pitch, one face and no generated mip
/// chain, and a spelling whose lanes are the
/// attachment's own. That is the surface sampled in its
/// own texture form under the selector it was written
/// with - encode and decode cancel lane for lane - for
/// the four-lane byte and raw64 identities and for the
/// packed-float surfaces the RGBA16F attachment holds:
/// U2F10F10F10, F11F11F10 and SE5M9M9M9, the last two
/// through the alpha-one view their missing lane owes.
/// It is also the byte reinterpretation the identity
/// encode/decode pair spells. Anything else - a crossed
/// spelling, a selector the surface was not written
/// under, gamma on a float surface, a signed or
/// fewer-lane form whose routing no view here spells -
/// keeps the exact conversion or reconstruction
/// fallback, named in the surface diagnostic, rather
/// than binding a texel the guest would not read.
pub(super) fn direct_sample(texture: &GxmTexture, surface: &TargetSurface) -> bool {
    let kind = kind_of(
        surface.addr,
        surface.width,
        surface.height,
        surface.stride_px,
        surface.format,
        surface.gamma,
    );
    let (own_format, own_exact) =
        vitars_platform::gpu::color_format_to_texture_format(surface.format);
    let own_spelling = own_exact
        && own_format >> 24 == texture.base_format
        && (own_format >> 12) & 0x7 == selector(texture);
    let lanes_are_the_attachments = match kind {
        ColourKind::Unorm8 | ColourKind::Srgb8 => {
            (own_spelling && surface.format & 0xF180_0000 == 0)
                || (decode_is_identity(texture) && encode_is_identity(kind, surface.format))
        }
        ColourKind::Float16 => {
            own_spelling
                && !texture.gamma
                && !surface.gamma
                && matches!(
                    (surface.format & 0xff80_0000, texture.base_format),
                    (0x4100_0000, 0x9a) | (0x2100_0000, 0x1a) | (0x3100_0000, 0x19)
                )
        }
        // A raw64 surface sampled in its own word spelling
        // binds through a reinterpretation view of the same
        // texels: four halves for F16F16F16F16, two floats
        // for F32F32.
        ColourKind::Raw64 => {
            own_spelling
                && texture.gamma == surface.gamma
                && matches!(
                    (
                        surface.format & 0xff80_0000,
                        texture.base_format,
                        texture.texel
                    ),
                    (0x0100_0000, 0x1b, TexelSeam::Rgba16Float)
                        | (0x1100_0000, 0x1e, TexelSeam::Rg32Float)
                )
        }
    };
    lanes_are_the_attachments
        && texture.data_addr == surface.addr
        && texture.width == surface.width
        && texture.height == surface.height
        && texture.faces == 1
        && texture.compressed.is_none()
        && texture.planar_yuv.is_none()
        && raw_payload_is_identity(texture)
        && descriptor_supported(texture)
        // A byte surface sampled across gamma binds the
        // opposite view of the same texels, so gamma alone
        // never forces a materialisation.
        && (matches!(kind, ColourKind::Unorm8 | ColourKind::Srgb8)
            || texture.gamma == surface.gamma)
        && !mips_for_texture(texture)
        && !float_guest_chain_present(texture)
        && guest_bytes_per_pixel(surface.format).is_some_and(|bpp| {
            texture.row_bytes as u64
                == surface.stride_px.max(surface.width) as u64 * bpp as u64
        })
}

/// The colour selector as the conversion shader spells
/// it: a value the surface's encode reads identically to
/// another normalises onto it, so the pipeline cache keys
/// the generated shader and not the spelling.
fn normalised_colour_selector(base: u32, sel: u32) -> u32 {
    match base {
        // The four-lane permutations: every value routes
        // the lanes differently.
        0x0000_0000 | 0x5000_0000 | 0x6000_0000 | 0xD080_0000 | 0xE080_0000 => sel,
        // Selector 1 alone swaps the outer lanes.
        0x1000_0000 | 0x4000_0000 | 0x6080_0000 | 0xA080_0000 | 0x2100_0000 | 0x3100_0000
        | 0x4100_0000 => u32::from(sel == 1),
        // U5U6U5: selector 0 alone swaps them.
        0x3000_0000 => u32::from(sel != 0),
        // One and two lanes in order: no selector at all.
        _ => 0,
    }
}

/// The descriptor selector as the conversion shader
/// spells it, normalised the same way.
fn normalised_descriptor_selector(base_format: u32, sel: u32) -> u32 {
    match base_format {
        // SWIZZLE1: every value routes differently.
        0x00 | 0x01 | 0x09..=0x0b | 0x12 | 0x13 | 0x17 | 0x18 => sel,
        // SWIZZLE2: 0, 6 and 7 are the one routing.
        0x07 | 0x08 | 0x0f..=0x11 => {
            if sel <= 5 {
                sel
            } else {
                0
            }
        }
        // SWIZZLE4: past 3 is the identity routing.
        0x02 | 0x03 | 0x0c | 0x0d | 0x14 | 0x16 => {
            if sel <= 3 {
                sel
            } else {
                0
            }
        }
        // U5U6U5: selector 0 alone swaps the outer lanes.
        0x05 => u32::from(sel != 0),
        // Selector 1 alone swaps or reorders.
        _ => u32::from(sel == 1),
    }
}

/// The conversion spelling for `surface` sampled under
/// `texture`, or `None` where the CPU overlay keeps it:
/// another pitch or texel width, a descriptor this one
/// surface's tight rows do not wholly cover, or a raw64
/// surface whose words no
/// float texture load spells. The descriptor names a
/// translated sub-rectangle of the surface's own texels
/// at its own pitch - the whole surface at offset zero,
/// or a window deep inside a large target - so the
/// conversion shader replays the overlay per texel
/// exactly, loading the source texel the translation
/// names: encode the attachment lane as the surface
/// format packs it, decode those guest bytes as the
/// descriptor format reads them. A texel width that
/// differs would shift every later texel's bytes across
/// surface texels, which no per-texel shader spells, so
/// that spelling keeps the reconstruction whole, as does
/// a composite two surfaces wrote between them.
pub(super) fn convert_spec(
    texture: &GxmTexture,
    surface: &TargetSurface,
) -> Option<super::retained_colour::ColourConvertSpec> {
    convert_spec_inner(texture, surface, false)
}

/// [`convert_spec`] for a window of the reader's own
/// target: a rectangle judgement, so the byte-mapped
/// drift arm below never spells it.
pub(super) fn convert_spec_window(
    texture: &GxmTexture,
    surface: &TargetSurface,
) -> Option<super::retained_colour::ColourConvertSpec> {
    convert_spec_inner(texture, surface, true)
}

fn convert_spec_inner(
    texture: &GxmTexture,
    surface: &TargetSurface,
    window: bool,
) -> Option<super::retained_colour::ColourConvertSpec> {
    let kind = kind_of(
        surface.addr,
        surface.width,
        surface.height,
        surface.stride_px,
        surface.format,
        surface.gamma,
    );
    let base = surface.format & 0xF180_0000;
    if kind == ColourKind::Raw64
        || !encode_supported(kind, surface.format)
        || !(texture.texel == TexelSeam::Rgba8
            || (descriptor_is_wide(texture.base_format)
                && texture.texel == TexelSeam::Rgba16Float))
        || texture.width == 0
        || texture.height == 0
        || texture.faces != 1
        || texture.compressed.is_some()
        || texture.planar_yuv.is_some()
        || !raw_payload_is_identity(texture)
        || !descriptor_supported(texture)
        // A half or float surface's NaN payload does not
        // survive the texture load and repack the encode
        // spells, where the CPU encode copies the raw
        // bits: only a descriptor decoding the same float
        // lane, whose byte a NaN lands on either way,
        // converts. Packed float lanes quantise through
        // packed_word and carry no payload to lose.
        || (kind == ColourKind::Float16
            && matches!(base, 0xF000_0000 | 0x0080_0000 | 0x1080_0000)
            && !matches!(texture.base_format, 0x0b | 0x11 | 0x12 | 0x13))
        // A declared mip chain converts where
        // `convert_chain_levels` honours it, judged by
        // the caller against the image it writes; a
        // self window keeps the refusal it always had,
        // its attachment window generating no chain.
        || (window && mips_for_texture(texture))
        || float_guest_chain_present(texture)
    {
        return None;
    }
    let bpp = guest_bytes_per_pixel(surface.format)? as u128;
    if descriptor_bytes(texture.base_format) != Some(bpp as usize) {
        return None;
    }
    // The single-source translation, in wide arithmetic:
    // the descriptor starts a whole number of guest texels
    // into the surface, its rows run at the guest pitch,
    // and every row lands inside the surface's tight row
    // it names, so this surface alone tight-covers the
    // descriptor whole.
    let pitch = surface.stride_px.max(surface.width) as u128 * bpp;
    let offset = texture.data_addr.checked_sub(surface.addr)? as u128;
    if pitch == 0 || !offset.is_multiple_of(bpp) {
        return None;
    }
    let translated = texture.row_bytes as u128 == pitch
        && offset % pitch + texture.width as u128 * bpp <= surface.width as u128 * bpp
        && offset / pitch + texture.height as u128 <= surface.height as u128;
    // A descriptor pitched differently from the surface
    // it names - the logged 360x204 tight-row view over a
    // 384-stride surface - reads the surface's byte
    // space row by row, drifting through pitch padding
    // the overlay spells as zero guest bytes. The shader
    // replays that byte space exactly where the
    // descriptor is anchored at the surface (the
    // overlay's zero grace) and its last texel stays
    // inside the surface span plus one pitch row. A
    // self-window is a rectangle judgement, so the
    // window spelling never takes this arm.
    let stride_px = surface.stride_px.max(surface.width) as u128;
    let row_texels = texture.row_bytes as u128 / bpp;
    let last_texel =
        offset / bpp + (texture.height as u128 - 1) * row_texels + texture.width as u128;
    let byte_mapped = !window
        && (texture.row_bytes as u128).is_multiple_of(bpp)
        && row_texels >= texture.width as u128
        && offset <= TARGET_SAMPLE_SLACK as u128
        && surface.width > 0
        && surface.height > 0
        && last_texel <= stride_px * (surface.height as u128 + 1);
    if !translated && !byte_mapped {
        return None;
    }
    let (src_offset, byte_map) = if translated {
        (
            (
                u32::try_from(offset % pitch / bpp).ok()?,
                u32::try_from(offset / pitch).ok()?,
            ),
            [0; 4],
        )
    } else {
        (
            (u32::try_from(offset / bpp).ok()?, 0),
            [
                u32::try_from(row_texels).ok()?,
                u32::try_from(stride_px).ok()?,
                surface.width,
                surface.height,
            ],
        )
    };
    Some(super::retained_colour::ColourConvertSpec {
        surface_base: base,
        colour_selector: normalised_colour_selector(base, (surface.format >> 20) & 3),
        descriptor_base: texture.base_format,
        descriptor_selector: normalised_descriptor_selector(texture.base_format, selector(texture)),
        float_source: kind == ColourKind::Float16,
        src_offset,
        byte_map,
        float_output: false,
    })
}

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

/// How one surface's tight rows land in the scratch
/// byte space: copied whole where its encode is the
/// identity byte layout, encoded through its guest
/// encode spelling where it packs, permutes or narrows
/// its lanes, or `None` where neither spells it exact
/// - a NaN-capable float surface, whose guest bytes
/// are its halves' raw bits and a load and repack
/// could canonicalise the NaN's sign and payload the
/// CPU encode copies whole. The packed-float formats
/// spell no NaN and encode from their lanes' values,
/// as the conversion shader already spells them.
fn guest_encode_part(
    kind: ColourKind,
    format: u32,
) -> Option<Option<super::GuestEncodeSpec>> {
    if encode_is_identity(kind, format) {
        return Some(None);
    }
    let base = format & 0xF180_0000;
    if kind == ColourKind::Float16
        && matches!(base, 0xF000_0000 | 0x0080_0000 | 0x1080_0000)
    {
        return None;
    }
    Some(Some(super::GuestEncodeSpec {
        surface_base: base,
        colour_selector: normalised_colour_selector(base, (format >> 20) & 3),
        float_source: kind == ColourKind::Float16,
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
pub(super) fn byte_view_parts(
    texture: &GxmTexture,
    surfaces: &[TargetSurface],
) -> Option<(Vec<ByteViewPart>, u32, u64, u32)> {
    byte_view_parts_mixed(texture, surfaces, &[])
}

/// [`byte_view_parts`] where plane injections cover the
/// descriptor bytes the colour overlay does not: the
/// copies paint the colour byte space as always and the
/// patch writes the injected bytes over it, so coverage
/// is the overlay's plus the injections' guest
/// intervals, judged by the one overlay judgement.
pub(super) fn byte_view_parts_mixed(
    texture: &GxmTexture,
    surfaces: &[TargetSurface],
    injected: &[(u128, u128)],
) -> Option<(Vec<ByteViewPart>, u32, u64, u32)> {
    let (texel_bytes, components) = byte_view_routing(texture)?;
    byte_space_parts(texture, surfaces, injected, texel_bytes, components, true)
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
        },
    )
}

/// [`byte_view_parts`] for the guest decode pass: the
/// same copies and coverage, at the descriptor's own
/// texel width, with no lane routing - the decode
/// shader routes - and no alignment owed: it reads
/// guest bytes at any offset and row pitch the
/// overlay spells.
pub(super) fn guest_decode_parts(
    texture: &GxmTexture,
    surfaces: &[TargetSurface],
) -> Option<(Vec<ByteViewPart>, u32, u64, u32)> {
    guest_decode_parts_mixed(texture, surfaces, &[])
}

/// [`guest_decode_parts`] where plane injections
/// cover the descriptor bytes the colour overlay
/// does not, as [`byte_view_parts_mixed`] spells it.
pub(super) fn guest_decode_parts_mixed(
    texture: &GxmTexture,
    surfaces: &[TargetSurface],
    injected: &[(u128, u128)],
) -> Option<(Vec<ByteViewPart>, u32, u64, u32)> {
    guest_decode_spec(texture)?;
    let texel_bytes = u32::try_from(descriptor_bytes(texture.base_format)?).ok()?;
    byte_space_parts(texture, surfaces, injected, texel_bytes, 0, false)
}

/// The parts landing the descriptor's guest byte
/// space in scratch, judged whole: the overlay covers
/// it, every surface it touches copies or encodes
/// exact, and each copy lands at whole attachment
/// texels - an encode writes guest bytes at any
/// offset, so it owes no alignment. `aligned` is the
/// plain byte view's upload alignment, which the
/// decode pass does not owe.
fn byte_space_parts(
    texture: &GxmTexture,
    surfaces: &[TargetSurface],
    injected: &[(u128, u128)],
    texel_bytes: u32,
    components: u32,
    aligned: bool,
) -> Option<(Vec<ByteViewPart>, u32, u64, u32)> {
    // A declared mip chain is the caller's judgement
    // against the image the parts land in
    // (`convert_chain_levels`); the parts spell level 0
    // either way.
    if (aligned && !texture.row_bytes.is_multiple_of(texel_bytes))
        || float_guest_chain_present(texture)
        || !overlay_shape(texture, surfaces)
            .is_some_and(|shape| overlay_covers(&shape, surfaces, injected))
    {
        return None;
    }
    let touching: Vec<usize> = surfaces
        .iter()
        .enumerate()
        .filter(|(_, surface)| surface_tight_intersects_descriptor(texture, surface))
        .map(|(index, _)| index)
        .collect();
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
    for index in touching {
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
            pitch_px: surface.stride_px.max(surface.width),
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

/// A zeroed buffer of `bytes`, or `None` when the
/// allocation cannot be made: a descriptor at the byte
/// budget refuses whole rather than aborting the process.
fn zeroed(bytes: usize) -> Option<Vec<u8>> {
    let mut buffer = Vec::new();
    buffer.try_reserve_exact(bytes).ok()?;
    buffer.resize(bytes, 0);
    Some(buffer)
}

/// The descriptor's tight guest rows reconstructed from
/// the overlay of the surfaces' readbacks, in pass order,
/// with the descriptor's guest bytes a texel. `None` when
/// the spelling is not exact or a readback a tight row
/// touches is not its surface's tight image. The shared
/// judgement decides exactness, as everywhere.
fn overlay_guest_rows(
    texture: &GxmTexture,
    surfaces: &[(TargetSurface, &[u8])],
) -> Option<(Vec<u8>, usize)> {
    let geometries: Vec<TargetSurface> = surfaces.iter().map(|(surface, _)| *surface).collect();
    let shape = overlay_judged(texture, &geometries)?;
    paint_guest_rows(texture, surfaces, &shape)
}

/// The descriptor's guest rows painted from the
/// surfaces' readbacks in pass order under a judged
/// shape: tight rows land where they sit in guest
/// memory, and bytes no surface wrote stay zero, as the
/// grace spells them.
fn paint_guest_rows(
    texture: &GxmTexture,
    surfaces: &[(TargetSurface, &[u8])],
    shape: &OverlayShape,
) -> Option<(Vec<u8>, usize)> {
    let desc_tight = texture.width as usize * shape.desc_bpp;
    let lo = shape.rows.first().map_or(0, |row| row.0);
    let hi = shape.rows.last().map_or(0, |row| row.1);
    let mut budget = TARGET_SAMPLE_MAX_INTERVALS - shape.rows.len();
    // One surface whose tight rows are the descriptor's
    // rows byte for byte: its encoded rows are the guest
    // rows whole, with no zeroed buffer or paint copy
    // between them. The interval equality is the proof;
    // any grace byte or drift keeps the paint below.
    if let [(surface, readback)] = surfaces
        && let [Some(geometry)] = &shape.geometries[..]
        && desc_tight == surface.width as usize * geometry.guest_bpp
        && surface.height == texture.height
        && readback.len() as u128
            == surface.width as u128
                * surface.height as u128
                * geometry.kind.bytes_per_texel() as u128
        && tight_intervals(surface, Some(geometry), lo, hi, &mut budget)
            .is_some_and(|tight| tight == shape.rows)
    {
        let guest_rows = if encode_is_identity(geometry.kind, surface.format) {
            readback.to_vec()
        } else {
            encode_guest_rows(
                geometry.kind,
                surface.format,
                surface.width,
                surface.height,
                readback,
            )?
        };
        return Some((guest_rows, shape.desc_bpp));
    }
    let mut guest_rows = zeroed(desc_tight.checked_mul(texture.height as usize)?)?;
    // Paint in pass order: each surface's tight rows land
    // where they sit in guest memory, overwriting what an
    // earlier surface left there and nothing else.
    for ((surface, readback), geometry) in surfaces.iter().zip(&shape.geometries) {
        let tight = tight_intervals(surface, geometry.as_ref(), lo, hi, &mut budget)?;
        if !intervals_intersect(&tight, &shape.rows) {
            continue;
        }
        let geometry = geometry.as_ref()?;
        if readback.len() as u128
            != surface.width as u128
                * surface.height as u128
                * geometry.kind.bytes_per_texel() as u128
        {
            return None;
        }
        // Where the encode is the identity byte layout the
        // readback already is the guest tight rows.
        let encoded;
        let guest: &[u8] = if encode_is_identity(geometry.kind, surface.format) {
            readback
        } else {
            encoded = encode_guest_rows(
                geometry.kind,
                surface.format,
                surface.width,
                surface.height,
                readback,
            )?;
            &encoded
        };
        let guest_tight = surface.width as usize * geometry.guest_bpp;
        let (mut i, mut j) = (0, 0);
        while i < tight.len() && j < shape.rows.len() {
            let (start, end) = (tight[i].0.max(shape.rows[j].0), tight[i].1.min(shape.rows[j].1));
            if start < end {
                let len = usize::try_from(end - start).ok()?;
                let src = tight[i].2 as usize * guest_tight
                    + usize::try_from(start - tight[i].0).ok()?;
                let dst = shape.rows[j].2 as usize * desc_tight
                    + usize::try_from(start - shape.rows[j].0).ok()?;
                guest_rows[dst..dst + len].copy_from_slice(&guest[src..src + len]);
            }
            if tight[i].1 <= shape.rows[j].1 {
                i += 1;
            } else {
                j += 1;
            }
        }
    }
    Some((guest_rows, shape.desc_bpp))
}

/// The mip levels a conversion writing `image_format`
/// generates for `texture`, or `None` where the CPU
/// reconstruction keeps it whole. A descriptor declaring
/// no chain converts at one level, as always. A declared
/// chain converts only where generating it on the
/// converted image spells the chain the reconstructed
/// upload generated: the image format is the upload's
/// own - half for a wide descriptor, sRGB under gamma,
/// UNORM otherwise, so a gamma conversion writing UNORM
/// under an sRGB view keeps the CPU path, its blit
/// averaging encoded bytes where the upload's averaged
/// in linear light - the device blits that format
/// linearly, and no guest-authored chain stands below
/// level 0 for the upload to sample instead. The level
/// count stops at the guest's declared levels, as the
/// upload shape's does.
pub(super) fn convert_chain_levels(
    texture: &GxmTexture,
    image_format: ash::vk::Format,
    support: super::retained_colour::ConvertSupport,
) -> Option<u32> {
    if !mips_for_texture(texture) {
        return Some(1);
    }
    let levels = (32 - texture.width.max(texture.height).max(1).leading_zeros())
        .min(mip_chain_cap(texture));
    if levels <= 1 {
        return Some(1);
    }
    let wide = descriptor_is_wide(texture.base_format);
    let upload_format = if wide {
        ash::vk::Format::R16G16B16A16_SFLOAT
    } else if texture.gamma {
        ash::vk::Format::R8G8B8A8_SRGB
    } else {
        ash::vk::Format::R8G8B8A8_UNORM
    };
    if image_format != upload_format {
        return None;
    }
    let blits = match image_format {
        ash::vk::Format::R8G8B8A8_UNORM => support.mip_unorm,
        ash::vk::Format::R8G8B8A8_SRGB => support.mip_srgb,
        ash::vk::Format::R16G16B16A16_SFLOAT => support.mip_half,
        _ => false,
    };
    if !blits {
        return None;
    }
    // The reconstruction's seam: a wide descriptor's
    // texels land as halves, eight bytes a texel, and
    // the guest chain is priced in that seam, one face
    // as every overlay spelling carries.
    let bytes_per_texel = if wide { 8 } else { 4 };
    if guest_chain_selected(
        guest_levels_rule(),
        levels,
        texture
            .guest_mips
            .as_ref()
            .map(|mips| (mips.levels, mips.bytes)),
        guest_mip_bytes(texture.width, texture.height, levels, bytes_per_texel, 1),
    ) {
        return None;
    }
    Some(levels)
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

/// The descriptor's image reconstructed from the overlay of
/// the surfaces' readbacks, in pass order: the guest rows
/// decoded under the descriptor's own format and swizzle.
/// A float descriptor on the byte seam decodes to half
/// texels instead (eight bytes a texel, the
/// `Rgba16Float` seam the caller substitutes), so HDR
/// and small lanes survive; gamma is a byte spelling and
/// does not darken them.
pub(super) fn overlay_sample_bytes(
    texture: &GxmTexture,
    surfaces: &[(TargetSurface, &[u8])],
) -> Option<Vec<u8>> {
    let (guest_rows, desc_bpp) = overlay_guest_rows(texture, surfaces)?;
    decode_guest_rows(texture, guest_rows, desc_bpp)
}

/// The descriptor's image reconstructed from the mixed
/// byte space under a judged `plan`: the colour overlay
/// painted as always, the plan's plane guest bytes
/// injected where the plane wrote last, then the
/// descriptor's own decode. `planes` carries each
/// injection writer's crossed guest pieces; a byte no
/// piece covers refuses whole rather than injecting
/// zeroes where the plane wrote.
pub(super) fn mixed_overlay_sample_bytes(
    texture: &GxmTexture,
    surfaces: &[(TargetSurface, &[u8])],
    plan: &MixedPlan,
    planes: &[(PlaneWriter, PlaneBytes)],
) -> Option<Vec<u8>> {
    let geometries: Vec<TargetSurface> = surfaces.iter().map(|(surface, _)| *surface).collect();
    let shape = overlay_shape(texture, &geometries)?;
    let (mut guest_rows, desc_bpp) = paint_guest_rows(texture, surfaces, &shape)?;
    for injection in &plan.injections {
        let plane = &injection.writer;
        let bytes = planes
            .iter()
            .find(|(held, _)| held == plane)
            .map(|(_, bytes)| bytes)?;
        // The crossed pieces sorted once, so each segment
        // finds its piece by binary search instead of
        // rescanning every piece a row: pieces of one
        // writer spell the same guest bytes where they
        // overlap, so the latest starting at or before
        // the offset answers as the first covering did.
        let mut pieces: Vec<&PlaneSegment> = bytes
            .segments
            .iter()
            .filter(|piece| piece.stencil == injection.stencil)
            .collect();
        pieces.sort_by_key(|piece| piece.offset);
        for &(dst, src, len) in &injection.segments {
            // Walk the crossed pieces covering this
            // segment; they may split it where two
            // crossings met, and a gap refuses whole.
            let mut done = 0usize;
            while done < len {
                let at = src.checked_add(done)?;
                let found = pieces.partition_point(|piece| piece.offset <= at);
                let piece = pieces[..found]
                    .iter()
                    .rev()
                    .find(|piece| at < piece.offset + piece.bytes.len())
                    .copied()?;
                let take = (piece.offset + piece.bytes.len() - at).min(len - done);
                guest_rows
                    .get_mut(dst + done..dst.checked_add(done + take)?)?
                    .copy_from_slice(
                        piece
                            .bytes
                            .get(at - piece.offset..at - piece.offset + take)?,
                    );
                done += take;
            }
        }
    }
    decode_guest_rows(texture, guest_rows, desc_bpp)
}

/// Guest rows decoded under the descriptor's own format
/// and swizzle, to the seam the caller substitutes.
fn decode_guest_rows(
    texture: &GxmTexture,
    guest_rows: Vec<u8>,
    desc_bpp: usize,
) -> Option<Vec<u8>> {
    if decode_is_identity(texture) {
        return Some(guest_rows);
    }
    let sel = selector(texture);
    // A wide descriptor spells half texels on either
    // seam: the byte seam substitutes them, the half
    // seam already holds them.
    if descriptor_is_wide(texture.base_format)
        && matches!(texture.texel, TexelSeam::Rgba8 | TexelSeam::Rgba16Float)
    {
        let mut out = zeroed(texture.width as usize * texture.height as usize * 8)?;
        if !decode_snorm8_rows(texture.base_format, sel, &guest_rows, desc_bpp, &mut out) {
            for (texel, dst) in guest_rows
                .chunks_exact(desc_bpp)
                .zip(out.chunks_exact_mut(8))
            {
                let lanes = decode_wide_descriptor_texel(texture.base_format, sel, texel);
                for (lane, dst) in lanes.iter().zip(dst.chunks_exact_mut(2)) {
                    dst.copy_from_slice(&lane.to_le_bytes());
                }
            }
        }
        return Some(out);
    }
    let seam_bpp = texture.texel.bytes_per_texel();
    let mut out = zeroed(
        texture.width as usize * texture.height as usize * seam_bpp,
    )?;
    for (texel, dst) in guest_rows
        .chunks_exact(desc_bpp)
        .zip(out.chunks_exact_mut(seam_bpp))
    {
        decode_texel(texture.base_format, sel, texture.texel, texel, dst);
    }
    Some(out)
}

/// The descriptor spelling `target` itself as a texture:
/// its address and extent, its guest pitch, and the base
/// format and swizzle its colour format maps to. `None`
/// where that mapping is not established or the pitch
/// does not spell: a seed read through an inexact mapping
/// would load the wrong channels, so it refuses instead.
pub(super) fn target_descriptor(target: &RttTarget) -> Option<GxmTexture> {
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

/// `target`'s starting attachment bytes reconstructed
/// from the overlay of the standing surfaces' readbacks:
/// what the tiler's load of the surface contents holds,
/// in the attachment layout a CPU seed uploads. Byte and
/// raw64 targets take the overlay decode whole - a raw64
/// seed is the guest words themselves, unpermuted, as
/// its encode spells them. A float target decodes its
/// guest texels to halves instead of through the byte
/// seam, so HDR lanes survive the seed and an unstored
/// alpha lane carries one, as a CPU readback does; the
/// GPU alpha fix only fires on a GPU seed.
pub(super) fn overlay_seed_bytes(
    target: &RttTarget,
    surfaces: &[(TargetSurface, &[u8])],
) -> Option<Vec<u8>> {
    let mut descriptor = target_descriptor(target)?;
    let kind = ColourKind::of(target);
    if kind == ColourKind::Raw64 {
        descriptor.swizzle = 0;
    }
    let (stored_width, stored_height) = stored_extent(target);
    if kind != ColourKind::Float16 {
        // A wide descriptor over a byte attachment seeds
        // the attachment's bytes, not the half texels a
        // sample of it reads: decode the guest rows to
        // the byte seam the attachment holds.
        if descriptor_is_wide(descriptor.base_format) {
            let (guest_rows, desc_bpp) = overlay_guest_rows(&descriptor, surfaces)?;
            let texels = (stored_width as usize).checked_mul(stored_height as usize)?;
            let mut out = zeroed(texels.checked_mul(4)?)?;
            for (guest, at) in guest_rows
                .chunks_exact(desc_bpp)
                .zip(out.chunks_exact_mut(4))
            {
                at.copy_from_slice(&decode_rgba8(
                    descriptor.base_format,
                    selector(&descriptor),
                    guest,
                ));
            }
            return (out.len() as u64 == kind.readback_size(stored_width, stored_height))
                .then_some(out);
        }
        let bytes = overlay_sample_bytes(&descriptor, surfaces)?;
        return (bytes.len() as u64 == kind.readback_size(stored_width, stored_height))
            .then_some(bytes);
    }
    let (guest_rows, desc_bpp) = overlay_guest_rows(&descriptor, surfaces)?;
    let texels = (stored_width as usize).checked_mul(stored_height as usize)?;
    let mut out = zeroed(texels.checked_mul(kind.bytes_per_texel())?)?;
    for (guest, at) in guest_rows
        .chunks_exact(desc_bpp)
        .zip(out.chunks_exact_mut(kind.bytes_per_texel()))
    {
        let lanes = decode_float_texel(descriptor.base_format, selector(&descriptor), guest)?;
        for (lane, dst) in lanes.iter().zip(at.chunks_exact_mut(2)) {
            dst.copy_from_slice(&lane.to_le_bytes());
        }
    }
    super::retained_colour::fix_alpha_not_stored(target.format, &mut out);
    Some(out)
}

/// One guest texel of a float colour format as the half
/// lanes its attachment holds: packed-float lanes unpack
/// to their values, lanes the format does not store read
/// as the texture decode routes them - zero, and alpha
/// one. `None` for a base no float target spells.
fn decode_float_texel(base_format: u32, sel: u32, guest: &[u8]) -> Option<[u16; 4]> {
    let byte = |i: usize| guest.get(i).copied().unwrap_or(0);
    let word16 = |i: usize| u16::from_le_bytes([byte(i * 2), byte(i * 2 + 1)]);
    let word32 = u32::from_le_bytes([byte(0), byte(1), byte(2), byte(3)]);
    let one = f32_to_half(1.0);
    Some(match base_format {
        // F16 and F16F16 carry their halves' bits whole.
        0x0b => [word16(0), 0, 0, one],
        0x11 => [word16(0), word16(1), 0, one],
        // F32 rounds to the attachment's half.
        0x12 => [f32_to_half(f32::from_bits(word32)), 0, 0, one],
        // SE5M9M9M9 under its shared exponent, opaque.
        0x19 => {
            let scale = f32::from_bits(((word32 >> 27) + 103) << 23);
            let m = |sh: u32| f32_to_half(((word32 >> sh) & 0x1ff) as f32 * scale);
            if sel == 1 {
                [m(18), m(9), m(0), one]
            } else {
                [m(0), m(9), m(18), one]
            }
        }
        // F11F11F10: selector 1 puts red in the 10-bit
        // lane at the top, as the decoder reads it.
        0x1a => {
            let c0 = f32_to_half(small_float(word32 & 0x7ff, 6));
            let c1 = f32_to_half(small_float((word32 >> 11) & 0x7ff, 6));
            let c2 = f32_to_half(small_float((word32 >> 22) & 0x3ff, 5));
            if sel == 1 {
                [c2, c1, c0, one]
            } else {
                [c0, c1, c2, one]
            }
        }
        // U2F10F10F10 under a 2-bit unorm alpha.
        0x9a => {
            let ten = |sh: u32| f32_to_half(ten_bit_float(((word32 >> sh) & 0x3ff) as u16));
            let a = f32_to_half(((word32 >> 30) & 0x3) as f32 / 3.0);
            if sel == 1 {
                [ten(20), ten(10), ten(0), a]
            } else {
                [ten(0), ten(10), ten(20), a]
            }
        }
        _ => return None,
    })
}

/// Every S8 byte as the half lane a sample reads: the
/// shared decoder's signed-normalised value,
/// `((b as i8) as f32 / 127.0).max(-1.0)`, rounded to
/// half by the same encoder, so a table lane is the
/// float lane bit for bit - -128 clamping to -1 whole.
fn snorm8_half_table() -> &'static [u16; 256] {
    static TABLE: std::sync::OnceLock<[u16; 256]> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        let mut table = [0u16; 256];
        for (byte, lane) in table.iter_mut().enumerate() {
            *lane =
                vitars_platform::gpu::f32_to_half(((byte as u8 as i8) as f32 / 127.0).max(-1.0));
        }
        table
    })
}

/// One guest texel of an S8 descriptor format - S8,
/// S8S8, S8S8S8S8, S8S8S8 - as half lanes from
/// `table`, routed by the selector exactly as the
/// shared decoder routes them, fills included. `None`
/// for a base whose lanes are not S8 bytes.
fn decode_snorm8_texel(
    table: &[u16; 256],
    base_format: u32,
    sel: u32,
    guest: &[u8],
) -> Option<[u16; 4]> {
    let lane = |i: usize| table[guest.get(i).copied().unwrap_or(0) as usize];
    let (zero, one) = (table[0], table[0x7f]);
    Some(match base_format {
        // S8 under SWIZZLE1.
        0x01 => {
            let r = lane(0);
            match sel {
                0 => [r, zero, zero, one],
                1 => [r, zero, zero, zero],
                2 => [r, one, one, one],
                3 => [r, r, r, r],
                4 => [r, r, r, zero],
                5 => [r, r, r, one],
                6 => [zero, zero, zero, r],
                _ => [one, one, one, r],
            }
        }
        // S8S8 under SWIZZLE2.
        0x08 => {
            let (r, g) = (lane(0), lane(1));
            match sel {
                1 => [r, g, zero, zero],
                2 => [r, r, r, g],
                3 => [g, g, g, r],
                4 => [r, g, r, g],
                5 => [g, r, zero, zero],
                _ => [r, g, zero, one],
            }
        }
        // S8S8S8S8 under SWIZZLE4.
        0x0d => swizzle4_u16(lane(0), lane(1), lane(2), lane(3), sel),
        // S8S8S8: opaque, selector 1 swaps the outer lanes.
        0x99 => {
            if sel == 1 {
                [lane(2), lane(1), lane(0), one]
            } else {
                [lane(0), lane(1), lane(2), one]
            }
        }
        _ => return None,
    })
}

/// Guest rows of an S8 descriptor decoded to half
/// texels in `out`, the table fetched once a row set
/// rather than a texel. False where the base is not
/// S8, leaving `out` for the float decode.
fn decode_snorm8_rows(
    base_format: u32,
    sel: u32,
    guest_rows: &[u8],
    desc_bpp: usize,
    out: &mut [u8],
) -> bool {
    if !matches!(base_format, 0x01 | 0x08 | 0x0d | 0x99) {
        return false;
    }
    let table = snorm8_half_table();
    for (texel, dst) in guest_rows
        .chunks_exact(desc_bpp)
        .zip(out.chunks_exact_mut(8))
    {
        let lanes =
            decode_snorm8_texel(table, base_format, sel, texel).expect("S8 base checked above");
        for (lane, dst) in lanes.iter().zip(dst.chunks_exact_mut(2)) {
            dst.copy_from_slice(&lane.to_le_bytes());
        }
    }
    true
}

/// One guest texel of a wide descriptor format as the
/// half lanes a sample reads, through the shared
/// unclamped decoder: the same routing and fills the
/// ordinary texture decode uses, signed lanes keeping
/// their sign. A lane past the half range rounds to
/// infinity, as the float attachment spelling does.
/// The S8 bases take the table above instead: every
/// lane they spell is one of its 256 halves.
fn decode_wide_descriptor_texel(base_format: u32, sel: u32, guest: &[u8]) -> [u16; 4] {
    if let Some(lanes) = decode_snorm8_texel(snorm8_half_table(), base_format, sel, guest) {
        return lanes;
    }
    vitars_platform::gpu::decode_wide_texel(base_format, sel, guest)
        .unwrap_or([0.0; 4])
        .map(vitars_platform::gpu::f32_to_half)
}

/// The descriptor's image reconstructed from one target's
/// rendered readback: the overlay of one surface.
#[cfg(test)]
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
    overlay_sample_bytes(
        texture,
        &[(
            TargetSurface {
                addr,
                width,
                height,
                stride_px,
                format,
                gamma,
            },
            readback,
        )],
    )
}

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
fn decode_is_identity(texture: &GxmTexture) -> bool {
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
    // Every supported spelling writes its guest bytes
    // whole (the arms and `encode_supported` name the
    // same set), so the rows land in a pre-sized buffer
    // a texel chunk at a time.
    let mut out = zeroed(width as usize * height as usize * guest_bpp)?;
    for (px, dst) in readback
        .chunks_exact(kind.bytes_per_texel())
        .zip(out.chunks_exact_mut(guest_bpp))
    {
        encode_texel(kind, format, px, dst);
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
/// One encoded texel's bytes into its guest chunk.
fn put(out: &mut [u8], bytes: &[u8]) {
    out[..bytes.len()].copy_from_slice(bytes);
}

fn encode_texel(kind: ColourKind, format: u32, px: &[u8], out: &mut [u8]) {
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
    let c = |i: usize| half_to_f32(u16::from_le_bytes([px[2 * i], px[2 * i + 1]]));
    match base {
        0xF000_0000 => put(out, &px[0..2]), // F16
        0x0080_0000 => put(out, &px[0..4]), // F16F16
        0x1080_0000 => put(out, &c(0).to_le_bytes()), // F32
        0x2100_0000 => {
            // F11F11F10: selector 1 puts red in the 10-bit
            // lane at the top, as the decoder reads it.
            let (r, g, b) = (c(0), c(1), c(2));
            let (l0, l1, l2) = if sel == 1 { (b, g, r) } else { (r, g, b) };
            let w = unsigned_float(l0, 6)
                | (unsigned_float(l1, 6) << 11)
                | (unsigned_float(l2, 5) << 22);
            put(out, &w.to_le_bytes());
        }
        0x3100_0000 => {
            // SE5M9M9M9: the finest shared exponent the
            // largest lane fits, lanes past one kept.
            let (r, g, b) = (c(0), c(1), c(2));
            let lanes = if sel == 1 { [b, g, r] } else { [r, g, b] };
            put(out, &encode_se5_float(lanes).to_le_bytes());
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
            put(out, &w.to_le_bytes());
        }
        _ => {}
    }
}

/// An 8-bit surface's texel from its RGBA bytes: the
/// inverse of the equivalent texture format's decode at
/// the same selector, quantised as the core writeback
/// quantises where it has an encoder.
fn encode_texel_bytes(base: u32, sel: u32, px: &[u8], out: &mut [u8]) {
    let (r, g, b, a) = (px[0], px[1], px[2], px[3]);
    let v = |c: u8| c as f32 / 255.0;
    match base {
        // Four byte lanes permuted by the selector.
        0x0000_0000 | 0xD080_0000 | 0xE080_0000 => {
            put(out, &inverse_swizzle4([r, g, b, a], sel));
        }
        0x1000_0000 => {
            // U8U8U8: BGR at selector 0, RGB at 1.
            if sel == 1 {
                put(out, &[b, g, r]);
            } else {
                put(out, &[r, g, b]);
            }
        }
        0x3000_0000 => {
            // U5U6U5.
            let (hi, lo) = if sel == 0 { (b, r) } else { (r, b) };
            let w = (quantise(hi, 31) << 11) | (quantise(g, 63) << 5) | quantise(lo, 31);
            put(out, &(w as u16).to_le_bytes());
        }
        0x4000_0000 => {
            // U1U5U5U5.
            let (hi, mid, lo) = if sel == 1 { (r, g, b) } else { (b, g, r) };
            let w = (quantise(a, 1) << 15)
                | (quantise(hi, 31) << 10)
                | (quantise(mid, 31) << 5)
                | quantise(lo, 31);
            put(out, &(w as u16).to_le_bytes());
        }
        0x5000_0000 => {
            // U4U4U4U4: nibble lanes in memory order.
            let lanes = inverse_swizzle4([r, g, b, a], sel);
            let w = quantise(lanes[0], 15)
                | (quantise(lanes[1], 15) << 4)
                | (quantise(lanes[2], 15) << 8)
                | (quantise(lanes[3], 15) << 12);
            put(out, &(w as u16).to_le_bytes());
        }
        0x6000_0000 => {
            // U8U3U3U2: lanes MSB to LSB 8/3/3/2.
            let lanes = inverse_swizzle4([r, g, b, a], sel);
            let w = (lanes[3] as u32) << 8
                | (quantise(lanes[2], 7) << 5)
                | (quantise(lanes[1], 7) << 2)
                | quantise(lanes[0], 3);
            put(out, &(w as u16).to_le_bytes());
        }
        0xF000_0000 => put(out, &f32_to_half(v(r)).to_le_bytes()),
        0x0080_0000 => {
            put(out, &f32_to_half(v(r)).to_le_bytes());
            put(&mut out[2..], &f32_to_half(v(g)).to_le_bytes());
        }
        0x1080_0000 => put(out, &v(r).to_le_bytes()),
        0x2080_0000 => put(out, &snorm(r, 32767).to_le_bytes()),
        0x3080_0000 => {
            put(out, &snorm(r, 32767).to_le_bytes());
            put(&mut out[2..], &snorm(g, 32767).to_le_bytes());
        }
        0x4080_0000 => put(out, &((r as u16) * 257).to_le_bytes()),
        0x5080_0000 => {
            put(out, &((r as u16) * 257).to_le_bytes());
            put(&mut out[2..], &((g as u16) * 257).to_le_bytes());
        }
        0x6080_0000 => {
            // U2U10U10U10.
            let (hi, mid, lo) = if sel == 1 { (r, g, b) } else { (b, g, r) };
            let w = (quantise(a, 3) << 30)
                | (quantise(hi, 1023) << 20)
                | (quantise(mid, 1023) << 10)
                | quantise(lo, 1023);
            put(out, &w.to_le_bytes());
        }
        // The single-channel family takes red, in memory
        // order. S8's byte is the raw lane the decoder
        // routes, as the core decoder reads it.
        0x8080_0000 | 0x9080_0000 => out[0] = r,
        0xA080_0000 => {
            // S5S5U6: signed 5-bit lanes over a 6-bit lane.
            let (hi, lo) = if sel == 1 { (r, b) } else { (b, r) };
            let w = (signed5(hi) << 11) | (signed5(g) << 6) | quantise(lo, 63);
            put(out, &(w as u16).to_le_bytes());
        }
        0xB080_0000 => put(out, &[r, g]),
        0xC080_0000 => {
            out[0] = snorm(r, 127) as u8;
            out[1] = snorm(g, 127) as u8;
        }
        0x2100_0000 => {
            let (l0, l1, l2) = if sel == 1 { (b, g, r) } else { (r, g, b) };
            let w = unsigned_float(v(l0), 6)
                | (unsigned_float(v(l1), 6) << 11)
                | (unsigned_float(v(l2), 5) << 22);
            put(out, &w.to_le_bytes());
        }
        0x3100_0000 => put(out, &encode_se5([r, g, b], sel).to_le_bytes()),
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
            put(out, &w.to_le_bytes());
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
/// SE5M9M9M9 from float lanes in memory order: the
/// finest exponent the largest lane fits, negatives
/// clamped to zero as the format has no sign.
fn encode_se5_float(lanes: [f32; 3]) -> u32 {
    for exp in 0..=31u32 {
        let scale = f32::from_bits((151 - exp) << 23);
        let m = lanes.map(|v| (v.max(0.0) * scale).round() as u32);
        if m.iter().all(|m| *m <= 0x1ff) {
            return (exp << 27) | (m[2] << 18) | (m[1] << 9) | m[0];
        }
    }
    (31 << 27) | (0x1ff << 18) | (0x1ff << 9) | 0x1ff
}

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
pub(super) fn ten_bit_nearest() -> &'static [u16; 256] {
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
fn ten_bit_float(bits: u16) -> f32 {
    let (exp, mant) = (bits >> 5, bits & 0x1f);
    // Powers of two by exponent field, exact as `powi`.
    if exp == 0 {
        mant as f32 * f32::from_bits(108 << 23)
    } else {
        (1.0 + mant as f32 / 32.0) * f32::from_bits(((exp as u32) + 112) << 23)
    }
}

fn decode_ten_bit_float(bits: u16) -> u8 {
    (ten_bit_float(bits).clamp(0.0, 1.0) * 255.0).round() as u8
}

/// One unsigned small-float lane - 5 exponent bits (bias
/// 15) over `mant_bits` mantissa bits, no sign - as the
/// decoder reads it.
fn small_float(bits: u32, mant_bits: u32) -> f32 {
    let exp = bits >> mant_bits;
    let mant = bits & ((1 << mant_bits) - 1);
    let scale = (1u32 << mant_bits) as f32;
    if exp == 0 {
        mant as f32 / scale * f32::from_bits(113 << 23)
    } else {
        (1.0 + mant as f32 / scale) * f32::from_bits((exp + 112) << 23)
    }
}

// Descriptor decode: guest bytes to seam texel, mirroring
// the core texture decoder's uncompressed arms.

fn decode_texel(base_format: u32, sel: u32, seam: TexelSeam, guest: &[u8], out: &mut [u8]) {
    match seam {
        TexelSeam::Rgba16Float if descriptor_is_wide(base_format) => {
            let lanes = decode_wide_descriptor_texel(base_format, sel, guest);
            for (i, l) in lanes.iter().enumerate() {
                out[i * 2..i * 2 + 2].copy_from_slice(&l.to_le_bytes());
            }
        }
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
            let c0 = small_float(w & 0x7ff, 6);
            let c1 = small_float((w >> 11) & 0x7ff, 6);
            let c2 = small_float((w >> 22) & 0x3ff, 5);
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
                let mut guest = vec![0u8; guest_bytes_per_pixel(base).expect("sized")];
                encode_texel(kind, format, &px, &mut guest);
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
            let mut guest = vec![0u8; 8];
            encode_texel(ColourKind::Raw64, base, &px, &mut guest);
            assert_eq!(guest, px);
        }
        let mut out = [0u8; 8];
        decode_texel(0x1b, 1, TexelSeam::Rgba16Float, &px, &mut out);
        assert_eq!(out, [4, 5, 2, 3, 0, 1, 6, 7]);
        decode_texel(0x1e, 0, TexelSeam::Rg32Float, &px, &mut out);
        assert_eq!(out, px[..]);
    }

    /// The S8 table is the float decode bit for bit:
    /// every byte in every lane of every S8 base, at
    /// every selector, against the shared decoder
    /// rounded to half - the path the table replaces.
    #[test]
    fn snorm8_table_matches_float_decode_for_every_byte() {
        let table = snorm8_half_table();
        for byte in 0..=255u8 {
            assert_eq!(
                table[byte as usize],
                vitars_platform::gpu::f32_to_half(((byte as i8) as f32 / 127.0).max(-1.0)),
                "byte {byte:#04x}"
            );
        }
        for base_format in [0x01, 0x08, 0x0d, 0x99] {
            for sel in 0..=7 {
                for byte in 0..=255u8 {
                    // Each lane sweeps all 256 bytes as
                    // `byte` does, at its own phase.
                    let guest = [byte, 255 - byte, byte ^ 0xa5, byte ^ 0x3c];
                    let guest = &guest[..descriptor_bytes(base_format).expect("sized")];
                    let want = vitars_platform::gpu::decode_wide_texel(base_format, sel, guest)
                        .expect("wide base")
                        .map(vitars_platform::gpu::f32_to_half);
                    assert_eq!(
                        decode_wide_descriptor_texel(base_format, sel, guest),
                        want,
                        "base {base_format:#04x} sel {sel} guest {guest:02x?}"
                    );
                }
                // A guest shorter than the texel reads
                // zeroes past its end, as the float
                // decode does.
                for len in 0..descriptor_bytes(base_format).expect("sized") {
                    let guest = [0x80u8, 0x7f, 0xc0, 0x01];
                    let want =
                        vitars_platform::gpu::decode_wide_texel(base_format, sel, &guest[..len])
                            .expect("wide base")
                            .map(vitars_platform::gpu::f32_to_half);
                    assert_eq!(
                        decode_wide_descriptor_texel(base_format, sel, &guest[..len]),
                        want,
                        "base {base_format:#04x} sel {sel} len {len}"
                    );
                }
            }
        }
    }

    /// Synthetic bench: the logged 1440x408 S8S8S8S8
    /// shape decoded to half texels, the float decode
    /// a texel against the table rows, median a round.
    /// Ignored: run explicitly, in the profile named.
    #[test]
    #[ignore = "bench: run explicitly with --ignored"]
    fn bench_snorm8_rows_1440x408() {
        let (width, height) = (1440usize, 408usize);
        let guest: Vec<u8> = (0..width * height * 4)
            .map(|i| (i.wrapping_mul(37).wrapping_add(11) >> 3) as u8)
            .collect();
        let rounds = 30;
        let mut old_out = vec![0u8; width * height * 8];
        let mut new_out = vec![0u8; width * height * 8];
        let mut times = [Vec::new(), Vec::new()];
        for round in 0..rounds + 3 {
            let started = std::time::Instant::now();
            for (texel, dst) in guest.chunks_exact(4).zip(old_out.chunks_exact_mut(8)) {
                let lanes = vitars_platform::gpu::decode_wide_texel(0x0d, 0, texel)
                    .unwrap_or([0.0; 4])
                    .map(vitars_platform::gpu::f32_to_half);
                for (lane, dst) in lanes.iter().zip(dst.chunks_exact_mut(2)) {
                    dst.copy_from_slice(&lane.to_le_bytes());
                }
            }
            std::hint::black_box(&old_out);
            if round >= 3 {
                times[0].push(started.elapsed());
            }
            let started = std::time::Instant::now();
            assert!(decode_snorm8_rows(0x0d, 0, &guest, 4, &mut new_out));
            std::hint::black_box(&new_out);
            if round >= 3 {
                times[1].push(started.elapsed());
            }
        }
        assert_eq!(new_out, old_out);
        for (name, times) in ["float", "table"].into_iter().zip(times.iter_mut()) {
            times.sort();
            eprintln!(
                "bench snorm8 {name} decode 1440x408: median {:.3}ms",
                times[rounds / 2].as_secs_f64() * 1000.0
            );
        }
    }
}
