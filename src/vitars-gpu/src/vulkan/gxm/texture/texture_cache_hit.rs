//! The retained-cache hit in texture planning: a
//! binding whose exact bytes a retained image already
//! holds, sampled as it stands with no staging, no mip
//! chain and no upload.

use super::super::*;

impl GxmSceneRenderer {
    /// The planned index a retained-cache hit answers,
    /// its refusal where the held length cannot serve
    /// this spelling, or `None` where nothing retained
    /// answers and planning continues to the miss path.
    #[allow(clippy::too_many_arguments)]
    pub(in super::super) fn plan_texture_cache_hit(
        &mut self,
        texture: &GxmTexture,
        shape: &TextureShape,
        identity: (u64, u32, u32, i32, u32, u32),
        cache_key: TextureCacheKey,
        linear: bool,
        planned: &mut PlannedScene,
        dedup: &mut TextureDedup,
    ) -> Option<PlanResult<usize>> {
        // A retained image with these exact bytes samples as
        // it stands: no staging, no mip chain, no upload.
        // Nothing between planning and execution evicts, and
        // eviction itself waits for a scene fence, so the
        // image outlives the submission that names it.
        if let Some((cached, held_len)) =
            self.state.textures.lookup(cache_key, &texture.rgba)
        {
            // The held length judges this spelling's
            // shape; reading the decode to learn it is
            // exactly the forced work the hit avoids.
            if held_len != shape.expected_bytes {
                note_texture_refusal(format!(
                    "decoded {held_len} bytes, shape expects {} ({}x{} faces {})",
                    shape.expected_bytes, texture.width, texture.height, texture.faces
                ));
                return Some(Err(IneligibleReason::Texture.into()));
            }
            let cached = (cached.image, cached.view);
            let index = planned.textures.len();
            planned.textures.push(PlannedTexture {
                width: texture.width,
                height: texture.height,
                levels: shape.levels,
                layers: shape.layers,
                cube: shape.cube,
                format: shape.format,
                source_len: held_len,
                source_id: Some(texture.rgba.clone()),
                copies: Vec::new(),
                depth_sample: None,
                colour_sample: None,
                cache_key: Some(cache_key),
                cached: Some(cached),
                direct: false,
                linear_proven: linear,
                upload_bytes: 0,
                generate_mips: false,
            });
            dedup.identity.entry(identity).or_insert(index);
            self.state.texture_hits += 1;
            return Some(Ok(index));
        }
        None
    }
}
