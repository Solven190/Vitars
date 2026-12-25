//! The linear filtering proof a deduped planned texture
//! carries, run once and recorded for the next repeat.

use super::*;

/// Whether a deduped planned texture may serve a binding
/// filtering as `linear` asks: a nearest binding, or one
/// whose linear proof already ran, needs no device query;
/// a linear binding against an unproven entry runs that
/// one check and records it for the next repeat.
pub(super) fn linear_proof_holds(
    device: &Device,
    planned: &mut PlannedTexture,
    format: vk::Format,
    linear: bool,
) -> bool {
    if !linear || planned.linear_proven {
        return true;
    }
    if !linear_filter_supported(device, format) {
        return false;
    }
    planned.linear_proven = true;
    true
}
