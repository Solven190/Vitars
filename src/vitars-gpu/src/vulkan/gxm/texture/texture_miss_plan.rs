//! The miss in texture planning: a binding nothing
//! planned or retained answers, charged, staged and
//! pushed as the planned upload it names.

use super::super::*;

impl GxmSceneRenderer {
    /// The planned index a miss answers: the miss
    /// charged and named once, its staging built, and
    /// the planned texture pushed under its identity.
    #[allow(clippy::too_many_arguments)]
    pub(in super::super) fn plan_texture_miss(
        &mut self,
        texture: &GxmTexture,
        shape: &TextureShape,
        identity: (u64, u32, u32, i32, u32, u32),
        cache_key: TextureCacheKey,
        linear: bool,
        guest_chain: bool,
        generate_mips: bool,
        planned: &mut PlannedScene,
        dedup: &mut TextureDedup,
    ) -> PlanResult<usize> {
        self.state.texture_misses += 1;
        self.state.textures.note_miss(cache_key, &texture.rgba);
        // Name each distinct miss once, under the shared
        // diagnostic cap: address and shape decide churn
        // against genuinely dynamic content, and a title
        // streaming endless distinct textures must not
        // grow the logged set or the log without bound.
        note_once_keyed(
            format!(
                "texture miss {:#x} {}x{} fmt {:#x}",
                texture.data_addr, texture.width, texture.height, texture.base_format
            ),
            || {
                format!(
                    "texture miss addr {:#x} {}x{} fmt {:#x} levels {} bytes {}",
                    texture.data_addr,
                    texture.width,
                    texture.height,
                    texture.base_format,
                    shape.levels,
                    shape.expected_bytes
                )
            },
        );
        let staging_start = planned.staging_len;
        // Reserve the filled staging a miss will produce
        // up front: a generated chain or a half
        // conversion. A plain copy stages direct from
        // its decode and reserves nothing. A mip chain
        // is under twice level 0. Growth at least
        // doubles the capacity: an exact reserve a miss
        // reallocates and copies the whole staging arena
        // again for nearly every miss in a scene.
        // Staging texels: four bytes under the half
        // respelling, the decoded width otherwise. That
        // is also the image's texel width in every
        // spelling, so the chain accounting below prices
        // a half-respelled chain at four bytes a texel,
        // not the decoded eight.
        let staging_bpt = if shape.half_convert {
            4
        } else {
            shape.bytes_per_texel
        };
        // Staging carries each face the image actually
        // samples once: every cube face, the one flat face
        // a cube sampler replicates over its six layers, or
        // face 0 of a cube on a 2D sampler. Every layer's
        // copy reads its face's one staging, replicated
        // layers included, in every staging branch.
        let built_faces = if shape.cube { shape.faces } else { 1 };
        let (copies, chain_bytes) = stage_texture_miss(
            planned,
            texture,
            shape,
            guest_chain,
            generate_mips,
            staging_bpt,
            built_faces,
        )?;
        let index = planned.textures.len();
        planned.textures.push(PlannedTexture {
            width: texture.width,
            height: texture.height,
            levels: shape.levels,
            layers: shape.layers,
            cube: shape.cube,
            format: shape.format,
            source_len: texture.rgba.len(),
            source_id: Some(texture.rgba.clone()),
            copies,
            depth_sample: None,
            colour_sample: None,
            cache_key: Some(cache_key),
            cached: None,
            direct: false,
            linear_proven: linear,
            // The cache accounts the image whole - chain
            // over every layer, one level included - however
            // little staging carried it: a replicated face
            // staged once still lands in six layers.
            upload_bytes: (chain_bytes * shape.layers as usize) as u64,
            generate_mips,
        });
        self.state.texture_upload_bytes +=
            (planned.staging_len - staging_start) as u64;
        dedup.identity.entry(identity).or_insert(index);
        Ok(index)
    }
}
