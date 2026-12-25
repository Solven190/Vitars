//! What one substitution scan memoises a scene: the
//! verdict a binding set already earned, the CPU
//! reconstruction and GPU conversion a descriptor
//! spelling already spelled, and the plane bytes
//! already crossed. The standing and retained
//! surfaces do not change during the scan, so a
//! verdict held here answers every later binding of
//! the same identity or spelling whole.

use super::*;

// The same verdict with the bind it pushes, held a
// binding set a scene: the standing and retained
// surfaces do not change during the scan (only CPU
// bytes fill in, which the first judgement already
// materialised), so identity (Arc, stage, slot)
// names the verdict exactly, failures included -
// the convert and overlay memos below hold successes
// alone, so a spelling neither answers was re-judged
// a draw. The self-window verdict varies by draw and
// stands outside this memo, judged before it a
// binding; a refusal returns whole and is never held.
// One reconstruction per descriptor spelling a scene:
// a lighting pass binding the same G-buffer surface in
// many draws shares the one Texels handle, so neither
// the per-texel reconstruction nor the texture cache's
// byte compare repeats per binding. The standing and
// retained surfaces do not change during this scan, so
// the descriptor fields alone key the result; the tag
// separates a live overlay from a retained one.
// Plane guest bytes crossed for this scene's mixed
// reconstructions, by writer: only the ranges each
// plan injects cross, and a later binding injecting
// the same writer crosses only what the cache does
// not already hold.
// Conversions memoise the same way: one spelling a
// scene converts once however many draws bind it, and
// planning dedupes the converted image by its sources.
/// The verdict a binding set earned, with the bind it
/// pushes and whether it claimed an earlier surface.
#[derive(Clone)]
pub(super) enum MemoAction {
    Direct(SampleBind, bool),
    Cpu(Texels, bool),
    Leave(bool),
}

/// A descriptor spelling's memo key, live or retained.
pub(super) type OverlayKey = [u64; 12];

#[derive(Default)]
pub(super) struct SubstituteMemo {
    pub(super) action: vitars_platform::fasthash::FxHashMap<(usize, bool, usize), MemoAction>,
    /// Binding sets the action memo names by identity,
    /// held so their addresses cannot recycle under it.
    pub(super) pins: Vec<Arc<[GxpTex]>>,
    pub(super) overlay: vitars_platform::fasthash::FxHashMap<OverlayKey, Texels>,
    pub(super) convert: vitars_platform::fasthash::FxHashMap<OverlayKey, SampleBind>,
    pub(super) plane_cache: Vec<(PlaneWriter, PlaneBytes)>,
}

impl SubstituteMemo {
    /// A reconstruction this scene already spelled,
    /// live first, with whether it claimed a live
    /// surface.
    pub(super) fn overlay(&self, tex: &GxmTexture) -> Option<(Texels, bool)> {
        self.overlay
            .get(&overlay_key(false, tex))
            .map(|bytes| (bytes.clone(), true))
            .or_else(|| {
                self.overlay
                    .get(&overlay_key(true, tex))
                    .map(|bytes| (bytes.clone(), false))
            })
    }

    /// A conversion this scene already spelled, live
    /// first, with whether it claimed a live surface.
    pub(super) fn convert(&self, tex: &GxmTexture) -> Option<(SampleBind, bool)> {
        self.convert
            .get(&overlay_key(false, tex))
            .map(|bind| (bind.clone(), true))
            .or_else(|| {
                self.convert
                    .get(&overlay_key(true, tex))
                    .map(|bind| (bind.clone(), false))
            })
    }

    pub(super) fn insert_overlay(&mut self, retained: bool, tex: &GxmTexture, bytes: Texels) {
        self.overlay.insert(overlay_key(retained, tex), bytes);
    }

    pub(super) fn insert_convert(&mut self, retained: bool, tex: &GxmTexture, bind: SampleBind) {
        self.convert.insert(overlay_key(retained, tex), bind);
    }
}

/// The descriptor fields a reconstruction or conversion
/// verdict turns on, tagged live against retained.
pub(super) fn overlay_key(retained: bool, tex: &GxmTexture) -> OverlayKey {
    [
        retained as u64,
        tex.data_addr as u64,
        tex.width as u64,
        tex.height as u64,
        tex.row_bytes as u64,
        tex.base_format as u64,
        tex.swizzle as u64,
        tex.faces as u64,
        tex.levels as u64,
        tex.gamma as u64
            | (tex.guest_bytes_unwritten as u64) << 1
            | (tex.compressed.is_some() as u64) << 2
            | (tex.planar_yuv.is_some() as u64) << 3
            | (tex.raw.is_some() as u64) << 4
            | (raw_payload_is_identity(tex) as u64) << 5
            | (tex.mip_filter as u64) << 6,
        tex.texel as u64,
        // The guest chain below level 0, by shape:
        // a spelling carrying one keeps the CPU
        // reconstruction where the same spelling
        // without it converts and generates, so the
        // memo must not serve either verdict for both.
        tex.guest_mips
            .as_ref()
            .map_or(0, |mips| ((mips.levels as u64) << 32) | mips.bytes as u64),
    ]
}
