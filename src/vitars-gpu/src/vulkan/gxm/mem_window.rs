//! Guest-memory window blocks for direct Vulkan draws: the same
//! header-plus-bytes layout the wgpu chain binds at group 0/1
//! binding 1, packed here so planning can refuse a shape whole
//! instead of feeding a shader fabricated bytes.

use std::sync::Arc;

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
        for &(start, end) in &placed {
            spans.push((start, end, u32::try_from(word).ok()?));
            word += (end - start).div_ceil(4).div_ceil(4) * 4;
        }
        let bytes = word.checked_mul(4)?;
        if bytes > max_bytes {
            return None;
        }
        Some(WindowPlan {
            len: bytes as usize,
            storage,
            per_draw: Some(PerDrawPlan { spans, span_of }),
        })
    } else {
        let bind_bytes = mem_window_bind_bytes(spec);
        if bind_bytes > max_bytes {
            return None;
        }
        Some(WindowPlan {
            len: bind_bytes as usize,
            storage,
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
    let plan = plan_windows(spec, windows, extents, max_bytes)?;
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
pub(super) fn window_block_hash(
    spec: &[MemWindow],
    captured: &[(u32, Arc<[u8]>)],
    extents: Option<&[u32]>,
    align: usize,
) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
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
/// wrote. Returns whether the window touched the surface.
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
    let start = u64::from(window.0);
    for (i, byte) in bytes.iter_mut().enumerate() {
        let guest = start + i as u64;
        if guest < u64::from(base) {
            continue;
        }
        let offset = guest - u64::from(base);
        let (row, col) = (offset / pitch.max(1), offset % pitch.max(1));
        if row >= u64::from(height) || col >= u64::from(width) * 8 {
            continue;
        }
        let at = (row * u64::from(width) * 8 + col) as usize;
        if let Some(value) = readback.get(at) {
            *byte = *value;
        }
    }
    window.1 = bytes.into();
    true
}
