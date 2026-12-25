//! The verified dedup hit in texture planning: a
//! repeated binding whose identity or resident bytes
//! prove it the planned image already, answered without
//! forcing a lazy decode or re-running the device
//! proofs the first spelling passed.

use super::super::*;
use super::super::linear_proof::linear_proof_holds;

impl GxmSceneRenderer {
    /// The planned index a verified dedup hit answers,
    /// its refusal where the hit cannot serve this
    /// binding, or `None` where no verified hit stands
    /// and planning continues to the device proofs.
    #[allow(clippy::too_many_arguments)]
    pub(in super::super) fn plan_texture_dedup_hit(
        &mut self,
        device: &Device,
        texture: &GxmTexture,
        shape: &TextureShape,
        identity: (u64, u32, u32, i32, u32, u32),
        cache_key: TextureCacheKey,
        linear: bool,
        planned: &mut PlannedScene,
        dedup: &TextureDedup,
    ) -> Option<PlanResult<usize>> {
        // A verified dedup hit has already passed the device
        // proofs below: the identity names the width, height,
        // format, layers and levels they judge. The
        // per-binding checks above still ran, and the decoded
        // length still answers for this spelling's faces.
        if let Some(&index) = dedup.identity.get(&identity) {
            // Identity first, without reading the texels:
            // a lazy decode the planned image or the
            // retained cache already answers by identity
            // is never forced to prove the hit, and its
            // length is the held image's, which already
            // passed the shape. Only where no identity
            // answers are the bytes read, for the exact
            // compare a hash collision owes: the key is a
            // hash of identity inputs, not a proof of
            // equal pixels.
            let existing = &planned.textures[index];
            let mut held_len = (existing.source_len != 0).then_some(existing.source_len);
            let identity_hit = existing
                .source_id
                .as_ref()
                .is_some_and(|id| id.same_decode(&texture.rgba))
                || existing.cached.is_some_and(|(_, view)| {
                    match self.state.textures.lookup(cache_key, &texture.rgba) {
                        Some((cached, len)) if cached.view == view => {
                            held_len = Some(len);
                            true
                        }
                        _ => false,
                    }
                });
            // The held decode's own resident bytes answer
            // the content compare: they are the immutable
            // level 0 the planned image uploads, so no
            // second copy is kept beside the handle. A
            // held decode not yet resident answers nothing
            // here rather than forcing its decode.
            let verified = identity_hit
                || planned.textures[index]
                    .source_id
                    .as_ref()
                    .and_then(Texels::resident_bytes)
                    .is_some_and(|held| held == texture.rgba.as_slice());
            if verified {
                if !linear_proof_holds(
                    device,
                    &mut planned.textures[index],
                    shape.format,
                    linear,
                ) {
                    note_texture_refusal(format!(
                        "format {:?} not usable linear {linear}",
                        shape.format
                    ));
                    return Some(Err(IneligibleReason::Texture.into()));
                }
                // The held length judges the shape: an
                // identity hit never reads its own bytes
                // to learn it, and a content hit compared
                // equal to the held source.
                if held_len.is_some_and(|len| len != shape.expected_bytes) {
                    note_texture_refusal(format!(
                        "decoded {} bytes, shape expects {} ({}x{} faces {})",
                        held_len.unwrap_or(0),
                        shape.expected_bytes,
                        texture.width,
                        texture.height,
                        texture.faces
                    ));
                    return Some(Err(IneligibleReason::Texture.into()));
                }
                self.state.texture_hits += 1;
                return Some(Ok(index));
            }
        }
        None
    }
}
