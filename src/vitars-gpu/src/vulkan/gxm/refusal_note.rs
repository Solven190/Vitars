//! Once-per-shape diagnostics for the direct path:
//! refusal details and eligible-path notes, deduped
//! and capped so a shape a chain keeps paying for is
//! named whole the first time and never floods the log.

use super::*;

/// Name one refusal's exact detail in the log, once per distinct
/// detail: the caller's whole-frame line says only the reason,
/// which cannot distinguish a volume binding from a stale
/// overlap, and the next phone log has to be decisive. Through
/// `tracing`, like every renderer diagnostic: the Android stderr
/// capture drops lines under log-lock contention, which is how a
/// texture refusal reached a phone log with no detail at all.
/// The set is capped so varying addresses cannot grow it without
/// bound; past the cap the reason line still names the family.
pub(super) fn note_refusal(reason: IneligibleReason, detail: String) {
    note_refusal_keyed(reason, detail.clone(), || detail);
}

/// As [`note_refusal`], deduped on `key` alone: a caller
/// whose detail carries scene indices or addresses keys
/// on the shape without them, so one refused chain
/// cannot spend the whole cap on spellings of one
/// refusal and silence every later family. The detail
/// formats only where the key is new.
pub(super) fn note_refusal_keyed(
    reason: IneligibleReason,
    key: String,
    detail: impl FnOnce() -> String,
) {
    use std::sync::Mutex;
    static LOGGED: Mutex<Option<HashSet<String>>> = Mutex::new(None);
    let key = format!("{}: {key}", reason.as_str());
    let mut logged = LOGGED
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let logged = logged.get_or_insert_with(HashSet::new);
    if logged.len() < 512 && logged.insert(key) {
        tracing::warn!(
            target: "vitars::gxm",
            "gxm vulkan: refusal: {}: {}",
            reason.as_str(),
            detail()
        );
    }
}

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

pub(super) fn note_texture_refusal(detail: String) {
    note_refusal(IneligibleReason::Texture, detail);
}

/// As [`note_texture_refusal`], deduped on the shape key.
pub(super) fn note_texture_refusal_keyed(key: String, detail: impl FnOnce() -> String) {
    note_refusal_keyed(IneligibleReason::Texture, key, detail);
}
