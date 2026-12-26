//! Once-per-shape diagnostics for the direct path:
//! eligible-path notes, deduped and capped so a shape a
//! chain keeps paying for is named whole the first time
//! and never floods the log. The refusal notes live in
//! `crate::vulkan::refusal` and are re-exported here, so
//! every old call site spells them unchanged.

use super::*;

pub(super) use crate::vulkan::refusal::{
    note_refusal, note_refusal_keyed, note_texture_refusal, note_texture_refusal_keyed,
};

/// Name one diagnostic detail in the log, once per
/// distinct detail, capped as the refusal set is: a
/// shape a chain keeps paying for - a materialisation, a
/// conversion the device cannot carry - is named whole
/// the first time and never floods the log after.
pub(super) fn note_once(detail: String) {
    note_once_keyed(detail.clone(), || detail);
}

/// As [`note_once`], deduped on `key` alone, the detail
/// formatting only where the key is new.
pub(super) fn note_once_keyed(key: String, detail: impl FnOnce() -> String) {
    use std::sync::Mutex;
    static LOGGED: Mutex<Option<HashSet<String>>> = Mutex::new(None);
    let mut logged = LOGGED
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let logged = logged.get_or_insert_with(HashSet::new);
    if logged.len() < 512 && logged.insert(key) {
        tracing::info!(target: "vitars::gxm", "gxm vulkan: {}", detail());
    }
}

/// Name one diagnostic on an eligible path, once per
/// process per `bit`: the steady path pays one atomic
/// read, formatting and locking nothing, where a
/// shape-keyed set would format its key and take its
/// lock every pass of every frame. Bits are assigned
/// by the callers that share this word.
pub(super) fn note_once_bit(bit: u32, detail: impl FnOnce() -> String) {
    use std::sync::atomic::{AtomicU64, Ordering};
    static LOGGED: AtomicU64 = AtomicU64::new(0);
    let mask = 1u64 << (bit % 64);
    if LOGGED.fetch_or(mask, Ordering::Relaxed) & mask == 0 {
        tracing::info!(target: "vitars::gxm", "gxm vulkan: {}", detail());
    }
}

