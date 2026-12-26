//! What one substitution scan memoises a scene: the
//! verdict a binding set already earned, the verdict
//! a descriptor spelling already earned under another
//! set, the CPU reconstruction and GPU conversion a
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
// alone, so the spelling memo beside it holds the
// whole verdict, a leave included, for the distinct
// sets spelling one descriptor. The self-window
// verdict varies by draw and stands outside this
// memo, judged fresh a binding; a refusal returns
// whole and is never held. Its spelling does not
// vary - the scene's target, samples and kind are
// the scan's own - so the action memo holds that
// spelling beside the verdict, and a hit re-judges
// the verdict from it instead of probing the chain's
// spelling cache a second time a binding.
// One reconstruction per descriptor spelling a scene:
// a lighting pass binding the same G-buffer surface in
// many draws shares the one Texels handle, so neither
// the per-texel reconstruction nor the texture cache's
// byte compare repeats per binding. The standing and
// retained surfaces do not change during this scan, so
// the descriptor fields alone key the result; the tag
// separates a live overlay from a retained one. The
// overlay and convert maps below serve a spelling past
// the identity alone: an identity spelling's verdict
// stands in the spelling list, which answers every
// repeat before either map is probed, and the key's
// identity bit keeps a non-identity probe from naming
// an identity entry, so probing or inserting one
// spells a key no judgement can ever answer from.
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
/// Packed a pair of 32-bit fields a word: the key is
/// hashed a distinct binding set, so its width is
/// scan cost, and every field keeps its own bits.
pub(super) type OverlayKey = [u64; 7];

#[derive(Default)]
pub(super) struct SubstituteMemo {
    /// The verdict a binding set earned, with the
    /// self-window spelling it was judged against this
    /// scene's target - see the note above.
    pub(super) action: vitars_platform::fasthash::FxHashMap<
        (usize, bool, usize),
        (MemoAction, Option<ColourConvertSpec>),
    >,
    /// The verdict a descriptor spelling earned, for a
    /// distinct binding set spelling it again -
    /// alternating materials over one surface are
    /// distinct sets, so the identity memo above never
    /// sees their repeated claim, mixed-plane, direct
    /// and conversion scans. The verdict turns on the
    /// descriptor fields [`overlay_key`] names and the
    /// scan's standing surfaces, writers and retained
    /// store, none of which change during the scan
    /// (only CPU bytes fill in, which the first
    /// judgement already materialised); the stage and
    /// unit name no part of it, and the self-window
    /// verdict varies by draw and stands outside,
    /// judged fresh a binding before either memo
    /// answers. A raw
    /// payload past the identity spelling prices its
    /// guest range by level swizzles the key does not
    /// name, so those spellings keep their own
    /// judgement, as they keep their own range.
    /// Held as a list, not a map: a scene's distinct
    /// spellings are few, the first key word names the
    /// address, and hashing the whole key a distinct
    /// set cost more than the judgement it saved on
    /// the measured chain shape.
    pub(super) spelling: Vec<(OverlayKey, MemoAction)>,
    /// Binding sets the action memo names by identity,
    /// held so their addresses cannot recycle under it.
    pub(super) pins: Vec<Arc<[GxpTex]>>,
    pub(super) overlay: vitars_platform::fasthash::FxHashMap<OverlayKey, Texels>,
    pub(super) convert: vitars_platform::fasthash::FxHashMap<OverlayKey, SampleBind>,
    pub(super) plane_cache: Vec<(PlaneWriter, PlaneBytes)>,
}

// Full judgements a scan ran, for the key tests: a
// binding no memo answered, judged against the
// standing surfaces whole.
#[cfg(test)]
thread_local! {
    static JUDGED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

pub(super) fn note_judged() {
    #[cfg(test)]
    JUDGED.with(|judged| judged.set(judged.get() + 1));
}

#[cfg(test)]
pub(super) fn judged_count() -> usize {
    JUDGED.with(|judged| judged.get())
}

#[cfg(test)]
pub(super) fn reset_judged() {
    JUDGED.with(|judged| judged.set(0));
}

// Overlay and convert map touches a scan ran, for the
// key tests: one a key spelled for a probe or insert.
#[cfg(test)]
thread_local! {
    static MAP_TOUCHES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

pub(super) fn note_map_touch() {
    #[cfg(test)]
    MAP_TOUCHES.with(|touches| touches.set(touches.get() + 1));
}

#[cfg(test)]
pub(super) fn map_touch_count() -> usize {
    MAP_TOUCHES.with(|touches| touches.get())
}

#[cfg(test)]
pub(super) fn reset_map_touches() {
    MAP_TOUCHES.with(|touches| touches.set(0));
}

impl SubstituteMemo {
    /// The spelling key a verdict may be held under,
    /// where one may: a raw payload past the identity
    /// spelling keeps its own judgement - see
    /// [`Self::spelling`]. Spelled once a binding and
    /// carried to the insert, so a judged binding
    /// spells its key once, not twice.
    pub(super) fn spelling_key(tex: &GxmTexture) -> Option<OverlayKey> {
        raw_payload_is_identity(tex).then(|| overlay_key(false, tex))
    }

    /// The verdict this spelling already earned under
    /// another binding set - see [`Self::spelling`].
    pub(super) fn spelling_verdict(&self, key: Option<OverlayKey>) -> Option<MemoAction> {
        let key = key?;
        self.spelling
            .iter()
            .find(|(held, _)| *held == key)
            .map(|(_, action)| action.clone())
    }

    pub(super) fn insert_spelling(&mut self, key: Option<OverlayKey>, action: MemoAction) {
        if let Some(key) = key
            && !self.spelling.iter().any(|(held, _)| *held == key)
        {
            self.spelling.push((key, action));
        }
    }

    /// A reconstruction this scene already spelled,
    /// live first, with whether it claimed a live
    /// surface. An identity spelling answers from the
    /// spelling list, never here - see the note above.
    pub(super) fn overlay(&self, tex: &GxmTexture) -> Option<(Texels, bool)> {
        if raw_payload_is_identity(tex) {
            return None;
        }
        note_map_touch();
        self.overlay
            .get(&overlay_key(false, tex))
            .map(|bytes| (bytes.clone(), true))
            .or_else(|| {
                note_map_touch();
                self.overlay
                    .get(&overlay_key(true, tex))
                    .map(|bytes| (bytes.clone(), false))
            })
    }

    /// A conversion this scene already spelled, live
    /// first, with whether it claimed a live surface.
    /// An identity spelling answers from the spelling
    /// list, never here - see the note above.
    pub(super) fn convert(&self, tex: &GxmTexture) -> Option<(SampleBind, bool)> {
        if raw_payload_is_identity(tex) {
            return None;
        }
        note_map_touch();
        self.convert
            .get(&overlay_key(false, tex))
            .map(|bind| (bind.clone(), true))
            .or_else(|| {
                note_map_touch();
                self.convert
                    .get(&overlay_key(true, tex))
                    .map(|bind| (bind.clone(), false))
            })
    }

    pub(super) fn insert_overlay(&mut self, retained: bool, tex: &GxmTexture, bytes: Texels) {
        if raw_payload_is_identity(tex) {
            return;
        }
        note_map_touch();
        self.overlay.insert(overlay_key(retained, tex), bytes);
    }

    pub(super) fn insert_convert(&mut self, retained: bool, tex: &GxmTexture, bind: SampleBind) {
        if raw_payload_is_identity(tex) {
            return;
        }
        note_map_touch();
        self.convert.insert(overlay_key(retained, tex), bind);
    }
}

/// The descriptor fields a reconstruction or conversion
/// verdict turns on, tagged live against retained.
pub(super) fn overlay_key(retained: bool, tex: &GxmTexture) -> OverlayKey {
    let pair = |lo: u32, hi: u32| lo as u64 | (hi as u64) << 32;
    [
        pair(retained as u32, tex.data_addr),
        pair(tex.width, tex.height),
        pair(tex.row_bytes, tex.base_format),
        pair(tex.swizzle, tex.faces),
        pair(tex.levels, tex.mip_filter),
        tex.gamma as u64
            | (tex.guest_bytes_unwritten as u64) << 1
            | (tex.compressed.is_some() as u64) << 2
            | (tex.planar_yuv.is_some() as u64) << 3
            | (tex.raw.is_some() as u64) << 4
            | (raw_payload_is_identity(tex) as u64) << 5
            | (tex.texel as u64) << 8
            // The guest chain below level 0, by shape:
            // a spelling carrying one keeps the CPU
            // reconstruction where the same spelling
            // without it converts and generates, so the
            // memo must not serve either verdict for
            // both.
            | tex
                .guest_mips
                .as_ref()
                .map_or(0, |mips| (mips.levels as u64) << 16),
        tex.guest_mips.as_ref().map_or(0, |mips| mips.bytes as u64),
    ]
}
