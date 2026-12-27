//! The dedup hit, retained-cache hit and miss a texture binding answers through. Recorded split of `scene.rs` (the restructure's texture sub-plan slice, `docs/vulkan-restructure.md`, gate 3).

use super::Device;
use super::refusal::IneligibleReason;
use super::refusal::note_texture_refusal;
use super::scene_convert_chain::linear_proof_holds;
use super::scene_gates::PlanResult;
use super::scene_plan_scene::PlannedScene;
use super::scene_plan_texture::PlannedTexture;
use super::scene_plan_texture::TextureDedup;
use super::scene_shape_detail::note_once_keyed;
use super::scene_texture_host::TexturePlanHost;
use super::scene_texture_shape::TextureShape;
use super::scene_texture_stage::stage_texture_miss;
use super::texture_cache::TextureCacheKey;
use vitars_platform::gpu::GxmTexture;
use vitars_platform::gpu::Texels;

/// The planned index a verified dedup hit answers,
/// its refusal where the hit cannot serve this
/// binding, or `None` where no verified hit stands
/// and planning continues to the device proofs.
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_texture_dedup_hit(
    host: &mut impl TexturePlanHost,
    device: &Device,
    texture: &GxmTexture,
    shape: &TextureShape,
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
    if let Some(&index) = dedup.identity.get(&cache_key) {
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
                match host.textures().lookup(cache_key, &texture.rgba) {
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
            if !linear_proof_holds(device, &mut planned.textures[index], shape.format, linear) {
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
            host.note_texture_hit();
            return Some(Ok(index));
        }
    }
    None
}

/// The planned index a retained-cache hit answers,
/// its refusal where the held length cannot serve
/// this spelling, or `None` where nothing retained
/// answers and planning continues to the miss path.
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_texture_cache_hit(
    host: &mut impl TexturePlanHost,
    texture: &GxmTexture,
    shape: &TextureShape,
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
    if let Some((cached, held_len)) = host.textures().lookup(cache_key, &texture.rgba) {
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
        dedup.identity.entry(cache_key).or_insert(index);
        host.note_texture_hit();
        return Some(Ok(index));
    }
    None
}

/// The planned index a miss answers: the miss
/// charged and named once, its staging built, and
/// the planned texture pushed under its identity.
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_texture_miss(
    host: &mut impl TexturePlanHost,
    texture: &GxmTexture,
    shape: &TextureShape,
    cache_key: TextureCacheKey,
    linear: bool,
    guest_chain: bool,
    generate_mips: bool,
    planned: &mut PlannedScene,
    dedup: &mut TextureDedup,
) -> PlanResult<usize> {
    host.note_texture_miss();
    host.textures().note_miss(cache_key, &texture.rgba);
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
    host.note_texture_upload((planned.staging_len - staging_start) as u64);
    dedup.identity.entry(cache_key).or_insert(index);
    Ok(index)
}
