//! Guest-memory window blocks for direct Vulkan draws: the same
//! header-plus-bytes layout the wgpu chain binds at group 0/1
//! binding 1, packed here so planning can refuse a shape whole
//! instead of feeding a shader fabricated bytes.

use std::sync::Arc;

use super::{ColourRef, TargetSurface, encode_is_identity, surface_kind, surface_pitch_px};

use vitars_shader::module::{
    MemWindow, mem_window_bind_bytes, mem_window_per_draw, mem_window_placements,
    mem_window_storage,
};

/// One stage's window block, ready to bind: its bytes and
/// whether the linked module declared them storage.
#[cfg(test)]
pub(super) struct WindowBlock {
    pub(super) bytes: Vec<u8>,
    pub(super) storage: bool,
}

/// A window block's shape, judged before any bytes move: the
/// caller reserves exactly `len` bytes (in the scene arena)
/// and packs into them, so no intermediate block is allocated
/// and copied a second time.
pub(super) struct WindowPlan {
    pub(super) len: usize,
    pub(super) storage: bool,
    /// Each window's packed data in the block: its byte
    /// offset and how many captured bytes packing lands
    /// there, as [`pack_windows_into`] spells them. A GPU
    /// fill writes through these, never its own layout.
    pub(super) data: Vec<(u64, u64)>,
    per_draw: Option<PerDrawPlan>,
}

struct PerDrawPlan {
    spans: Vec<(u64, u64, u32)>,
    span_of: Vec<usize>,
}

/// Judge one stage's windows exactly as the wgpu chain does:
/// `None` when the capture and the link disagree on the window
/// count, or the block past `max_bytes` cannot bind.
pub(super) fn plan_windows(
    spec: &[MemWindow],
    windows: &[(u32, Arc<[u8]>)],
    extents: Option<&[u32]>,
    max_bytes: u64,
    align8: &[bool],
) -> Option<WindowPlan> {
    if spec.is_empty() || spec.len() != windows.len() {
        return None;
    }
    let storage = mem_window_storage(spec);
    if mem_window_per_draw(spec) {
        let extents = extents?;
        if extents.len() != windows.len() {
            return None;
        }
        // Windows overlapping in guest memory share one copy of
        // their union, as `push_mem_windows_per_draw` lays them
        // out on the wgpu chain.
        let addrs: Vec<u32> = windows.iter().map(|(addr, _)| *addr).collect();
        let (placed, span_of) = vitars_platform::gpu::per_draw_window_spans(&addrs, extents);
        let mut spans: Vec<(u64, u64, u32)> = Vec::with_capacity(placed.len());
        let mut word = windows.len() as u64 * 4;
        for (at, &(start, end)) in placed.iter().enumerate() {
            // A span holding an eight-byte-texel GPU fill
            // places that window's data on an eight-byte
            // boundary: the window sits a whole number of
            // words into the span, so one padding word
            // aligns every such window in it where the
            // running word offset - header, earlier spans
            // and their padding included - would land it
            // four bytes past one. The header names the
            // shifted placement, so no other window reads
            // apart.
            let misaligned8 = windows.iter().enumerate().any(|(i, window)| {
                span_of[i] == at
                    && align8.get(i).copied().unwrap_or(false)
                    && (word + (u64::from(window.0) - start) / 4) % 2 == 1
            });
            if misaligned8 {
                word += 1;
            }
            spans.push((start, end, u32::try_from(word).ok()?));
            word += (end - start).div_ceil(4).div_ceil(4) * 4;
        }
        let bytes = word.checked_mul(4)?;
        if bytes > max_bytes {
            return None;
        }
        let data = windows
            .iter()
            .enumerate()
            .map(|(i, (base, captured))| {
                let span = spans[span_of[i]];
                let first = span.2 + ((u64::from(*base) - span.0) / 4) as u32;
                (
                    u64::from(first) * 4,
                    (captured.len() as u64).min(u64::from(extents[i])),
                )
            })
            .collect();
        Some(WindowPlan {
            len: bytes as usize,
            storage,
            data,
            per_draw: Some(PerDrawPlan { spans, span_of }),
        })
    } else {
        let bind_bytes = mem_window_bind_bytes(spec);
        if bind_bytes > max_bytes {
            return None;
        }
        let data = windows
            .iter()
            .zip(mem_window_placements(spec))
            .map(|((_, captured), place)| {
                (
                    u64::from(place.first_word) * 4,
                    (captured.len() as u64).min(u64::from(place.words) * 4),
                )
            })
            .collect();
        Some(WindowPlan {
            len: bind_bytes as usize,
            storage,
            data,
            per_draw: None,
        })
    }
}

/// Pack into a zeroed `dest` of `plan.len` bytes: a header vec4
/// per window (lane x the guest base, plus the per-draw extent
/// and placement for a per-draw set), then the captured bytes
/// at the placements the shader was emitted against.
pub(super) fn pack_windows_into(
    plan: &WindowPlan,
    spec: &[MemWindow],
    windows: &[(u32, Arc<[u8]>)],
    extents: Option<&[u32]>,
    dest: &mut [u8],
) {
    debug_assert_eq!(dest.len(), plan.len);
    match &plan.per_draw {
        Some(per_draw) => {
            let extents = extents.expect("per-draw plan judged with extents");
            for (i, (base, data)) in windows.iter().enumerate() {
                let span = per_draw.spans[per_draw.span_of[i]];
                let first = span.2 + ((u64::from(*base) - span.0) / 4) as u32;
                let words = extents[i].div_ceil(4);
                let header = i * 16;
                dest[header..header + 4].copy_from_slice(&base.to_le_bytes());
                dest[header + 4..header + 8].copy_from_slice(&words.to_le_bytes());
                dest[header + 8..header + 12].copy_from_slice(&first.to_le_bytes());
                let want = words as usize * 4;
                let take = data.len().min(want);
                let at = first as usize * 4;
                dest[at..at + take].copy_from_slice(&data[..take]);
            }
        }
        None => {
            for (i, (base, _)) in windows.iter().enumerate() {
                dest[i * 16..i * 16 + 4].copy_from_slice(&base.to_le_bytes());
            }
            for ((_, data), place) in windows.iter().zip(mem_window_placements(spec)) {
                let start = place.first_word as usize * 4;
                let take = data.len().min(dest.len().saturating_sub(start));
                dest[start..start + take].copy_from_slice(&data[..take]);
            }
        }
    }
}

/// Pack one stage's windows into a fresh block. Planning
/// reserves arena space and packs in place instead; this form
/// is the byte-exact reference the tests pin.
#[cfg(test)]
pub(super) fn pack_windows(
    spec: &[MemWindow],
    windows: &[(u32, Arc<[u8]>)],
    extents: Option<&[u32]>,
    max_bytes: u64,
) -> Option<WindowBlock> {
    let plan = plan_windows(spec, windows, extents, max_bytes, &[])?;
    let mut bytes = vec![0u8; plan.len];
    pack_windows_into(&plan, spec, windows, extents, &mut bytes);
    Some(WindowBlock {
        bytes,
        storage: plan.storage,
    })
}

/// One packed window block already placed in a scene
/// arena: everything the packed bytes are a function of
/// besides the arena itself. The captured allocations
/// are held, so their identities cannot recycle while
/// the scene plans; content is never compared.
pub(super) struct WindowPlacement {
    pub(super) spec: Vec<MemWindow>,
    pub(super) captured: Vec<(u32, Arc<[u8]>)>,
    pub(super) extents: Option<Vec<u32>>,
    pub(super) align: usize,
    pub(super) offset: u64,
}

impl WindowPlacement {
    /// Whether a draw's window set packs to this block:
    /// same spec, same captured allocations at the same
    /// guest addresses, same per-draw extents and the
    /// same placement alignment.
    pub(super) fn matches(
        &self,
        spec: &[MemWindow],
        captured: &[(u32, Arc<[u8]>)],
        extents: Option<&[u32]>,
        align: usize,
    ) -> bool {
        self.align == align
            && self.spec == spec
            && self.extents.as_deref() == extents
            && self.captured.len() == captured.len()
            && self
                .captured
                .iter()
                .zip(captured)
                .all(|(held, new)| held.0 == new.0 && Arc::ptr_eq(&held.1, &new.1))
    }
}

/// A hash of exactly what window dedup compares, so a
/// hit allocates nothing and a collision only compares.
/// Fx-hashed, as the map it buckets is: the fields are
/// plain integers spelled once a window binding, and
/// the exact compare still decides a collision.
pub(super) fn window_block_hash(
    spec: &[MemWindow],
    captured: &[(u32, Arc<[u8]>)],
    extents: Option<&[u32]>,
    align: usize,
) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = vitars_platform::fasthash::FxHasher::default();
    align.hash(&mut hasher);
    spec.len().hash(&mut hasher);
    for window in spec {
        (
            window.buffer_index,
            window.bytes,
            window.base_sa,
            window.base_offset,
            window.per_draw,
        )
            .hash(&mut hasher);
    }
    captured.len().hash(&mut hasher);
    for (addr, bytes) in captured {
        (addr, bytes.as_ptr() as usize, bytes.len()).hash(&mut hasher);
    }
    extents.hash(&mut hasher);
    hasher.finish()
}

/// Whether a window's captured range touches `[addr, addr+bytes)`.
pub(super) fn window_overlaps(window: &(u32, Arc<[u8]>), addr: u32, bytes: u64) -> bool {
    super::ranges_overlap(window.0, window.1.len() as u64, addr, bytes)
}

/// Fill the part of one window an earlier raw64 target rendered,
/// from that target's readback: guest byte for guest byte, row
/// pitch padding and bytes past the last row keeping the
/// captured bytes, as the wgpu fill copies texel rows. The
/// capture may have skipped reading the covered bytes at all,
/// so binding them unfilled would read zeroes the guest never
/// wrote. Each row's meeting with the window is one span
/// copied whole, a short readback filling only its prefix of
/// that span, where the per-byte spelling divided and took
/// the remainder a byte to find the same rows. Returns
/// whether the window touched the surface.
pub(super) fn fill_window_from_raw(
    window: &mut (u32, Arc<[u8]>),
    base: u32,
    width: u32,
    height: u32,
    stride_px: u32,
    readback: &[u8],
) -> bool {
    let pitch = u64::from(stride_px.max(width)) * 8;
    let surface = pitch.saturating_mul(u64::from(height));
    if !window_overlaps(window, base, surface) {
        return false;
    }
    let mut bytes = window.1.to_vec();
    let tight = u64::from(width) * 8;
    if tight > 0 && !readback.is_empty() {
        let (lo, hi) = (
            u64::from(window.0),
            u64::from(window.0) + window.1.len() as u64,
        );
        let base = u64::from(base);
        // The rows the window can meet: bounded by the
        // window itself, so a tall surface under a short
        // window enumerates only the rows it touches. The
        // overlap above leaves `base < hi`, so the last
        // row's subtraction cannot underflow.
        let first = lo.saturating_sub(base) / pitch;
        let last = ((hi - 1 - base) / pitch + 1).min(u64::from(height));
        for row in first..last {
            let row_start = base + row * pitch;
            let (start, end) = (lo.max(row_start), hi.min(row_start + tight));
            if start >= end {
                continue;
            }
            let src = row * tight + (start - row_start);
            if src >= readback.len() as u64 {
                continue;
            }
            let take = (end - start).min(readback.len() as u64 - src) as usize;
            let dst = (start - lo) as usize;
            bytes[dst..dst + take]
                .copy_from_slice(&readback[src as usize..src as usize + take]);
        }
    }
    window.1 = bytes.into();
    true
}

/// One image-to-arena copy of a GPU window fill: whole
/// texels of a standing surface's tight rows landing at
/// `dst` bytes into the window, rows `row_pitch_px`
/// texels apart in the window as the guest pitch spells
/// them. `texel_bytes` is the guest and attachment texel
/// width alike - the identity layout is the whole point.
#[derive(Clone, Copy)]
pub(super) struct WindowFillCopy {
    pub(super) source: ColourRef,
    pub(super) x: u32,
    pub(super) y: u32,
    pub(super) width: u32,
    pub(super) rows: u32,
    pub(super) dst: u64,
    pub(super) row_pitch_px: u32,
    pub(super) texel_bytes: u32,
}

/// A captured window an earlier surface fills on the GPU,
/// keyed by the captured allocation itself: planning
/// translates the copies into each packed block naming
/// that allocation, so a deduped block fills once and a
/// second spelling of the same window fills its own.
pub(super) struct WindowFill {
    pub(super) captured: Arc<[u8]>,
    pub(super) addr: u32,
    pub(super) copies: Vec<WindowFillCopy>,
}

pub(super) type WindowFills = Vec<WindowFill>;

/// The copies filling the part of `window` one standing
/// surface rendered, or `None` where no image copy spells
/// those guest bytes whole: a surface whose guest encode
/// is not the identity byte layout (packed, permuted,
/// float or single-channel spellings), an image at
/// another extent than the surface, or a window splitting
/// a texel of the surface or sitting off its texel grid.
/// Tight rows alone copy, in row order; pitch padding
/// and bytes past the last row keep the captured bytes,
/// as the CPU raw fill keeps them. An empty list is a
/// window meeting only the surface's padding.
pub(super) fn window_fill_copies(
    window: &(u32, Arc<[u8]>),
    surface: &TargetSurface,
    source: ColourRef,
) -> Option<Vec<WindowFillCopy>> {
    let kind = surface_kind(surface);
    if source.kind != kind
        || source.width != surface.width
        || source.height != surface.height
        || !encode_is_identity(kind, surface.format)
    {
        return None;
    }
    let bpp = u64::from(crate::gpu_state::gxm_color_bytes_per_pixel(surface.format)?);
    if bpp != kind.bytes_per_texel() as u64 || u64::from(window.0) % bpp != 0 {
        return None;
    }
    let pitch_px = surface_pitch_px(surface);
    let pitch = u64::from(pitch_px) * bpp;
    let tight = u64::from(surface.width) * bpp;
    let (lo, hi) = (
        u64::from(window.0),
        u64::from(window.0) + window.1.len() as u64,
    );
    let base = u64::from(surface.addr);
    if pitch == 0 || hi <= base || lo >= base + pitch * u64::from(surface.height) {
        return Some(Vec::new());
    }
    // Rows whose tight span can meet the window, bounded
    // as the overlay judgement bounds its intervals: past
    // the bound the old refusal or CPU fill answers whole
    // rather than enumerating rows here.
    let first = lo.saturating_sub(base).saturating_sub(tight) / pitch;
    let last = ((hi - base) / pitch).min(u64::from(surface.height).saturating_sub(1));
    if last.saturating_sub(first) > (1 << 20) {
        return None;
    }
    let mut copies: Vec<WindowFillCopy> = Vec::new();
    for row in first..=last {
        let row_start = base + row * pitch;
        let (start, end) = (lo.max(row_start), hi.min(row_start + tight));
        if start >= end {
            continue;
        }
        if (start - row_start) % bpp != 0 || (end - start) % bpp != 0 {
            return None;
        }
        let copy = WindowFillCopy {
            source,
            x: ((start - row_start) / bpp) as u32,
            y: row as u32,
            width: ((end - start) / bpp) as u32,
            rows: 1,
            dst: start - lo,
            row_pitch_px: pitch_px,
            texel_bytes: bpp as u32,
        };
        // Whole rows at one pitch merge into one copy:
        // the destination row length is the guest pitch,
        // so consecutive identical rows are one region.
        match copies.last_mut() {
            Some(held)
                if held.x == copy.x
                    && held.width == copy.width
                    && held.y + held.rows == copy.y
                    && held.dst + u64::from(held.rows) * pitch == copy.dst =>
            {
                held.rows += 1;
            }
            _ => copies.push(copy),
        }
    }
    Some(copies)
}
