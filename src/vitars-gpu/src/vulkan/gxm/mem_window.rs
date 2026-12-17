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
pub(super) struct WindowBlock {
    pub(super) bytes: Vec<u8>,
    pub(super) storage: bool,
}

/// Pack one stage's windows exactly as the wgpu chain does: a
/// header vec4 per window (lane x the guest base, plus the
/// per-draw extent and placement for a per-draw set), then the
/// captured bytes at the placements the shader was emitted
/// against. `extents` is the per-draw reach when the set is
/// per-draw. `None` when the capture and the link disagree on
/// the window count, or the block past `max_bytes` cannot bind.
pub(super) fn pack_windows(
    spec: &[MemWindow],
    windows: &[(u32, Arc<[u8]>)],
    extents: Option<&[u32]>,
    max_bytes: u64,
) -> Option<WindowBlock> {
    if spec.is_empty() || spec.len() != windows.len() {
        return None;
    }
    let storage = mem_window_storage(spec);
    let bytes = if mem_window_per_draw(spec) {
        pack_per_draw(windows, extents?, max_bytes)?
    } else {
        let bind_bytes = mem_window_bind_bytes(spec);
        if bind_bytes > max_bytes {
            return None;
        }
        let mut block = vec![0u8; bind_bytes as usize];
        for (i, (base, _)) in windows.iter().enumerate() {
            block[i * 16..i * 16 + 4].copy_from_slice(&base.to_le_bytes());
        }
        for ((_, data), place) in windows.iter().zip(mem_window_placements(spec)) {
            let start = place.first_word as usize * 4;
            let take = data.len().min(block.len().saturating_sub(start));
            block[start..start + take].copy_from_slice(&data[..take]);
        }
        block
    };
    Some(WindowBlock { bytes, storage })
}

/// The per-draw form: windows overlapping in guest memory share
/// one copy of their union, headers naming each window's words
/// bound and first word, as `push_mem_windows_per_draw` lays
/// them out on the wgpu chain.
fn pack_per_draw(windows: &[(u32, Arc<[u8]>)], extents: &[u32], max_bytes: u64) -> Option<Vec<u8>> {
    if extents.len() != windows.len() {
        return None;
    }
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
    let mut block = vec![0u8; bytes as usize];
    for (i, (base, data)) in windows.iter().enumerate() {
        let span = spans[span_of[i]];
        let first = span.2 + ((u64::from(*base) - span.0) / 4) as u32;
        let words = extents[i].div_ceil(4);
        let header = i * 16;
        block[header..header + 4].copy_from_slice(&base.to_le_bytes());
        block[header + 4..header + 8].copy_from_slice(&words.to_le_bytes());
        block[header + 8..header + 12].copy_from_slice(&first.to_le_bytes());
        let want = words as usize * 4;
        let take = data.len().min(want);
        let at = first as usize * 4;
        block[at..at + take].copy_from_slice(&data[..take]);
    }
    Some(block)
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
