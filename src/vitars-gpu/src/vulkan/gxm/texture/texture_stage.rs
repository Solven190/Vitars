//! Staging one texture miss: the copies its upload
//! reads, and the chain bytes the retained cache
//! accounts.
//!
//! A guest-authored chain stages whole level for
//! level, a chain the GPU does not generate builds on
//! the CPU into staging, and level 0 alone stages per
//! built face; a replicated flat face stages once and
//! every layer's copy reads that staging. Kept apart
//! from the planning that judges the shape and proves
//! the hit paths first.

use super::super::*;

/// Stage `texture`'s miss under its judged `shape`,
/// returning the copies and one face's chain bytes.
#[allow(clippy::too_many_arguments)]
pub(in super::super) fn stage_texture_miss(
    planned: &mut PlannedScene,
    texture: &GxmTexture,
    shape: &TextureShape,
    guest_chain: bool,
    generate_mips: bool,
    staging_bpt: usize,
    built_faces: u32,
) -> PlanResult<(Vec<PlannedCopy>, usize)> {
    let cpu_chain = !(guest_chain && shape.levels > 1)
        && shape.levels > 1
        && !generate_mips;
    let want = if cpu_chain || (shape.half_convert && guest_chain && shape.levels > 1) {
        shape.expected_bytes * 2
    } else if shape.half_convert {
        shape.expected_bytes / shape.bytes_per_texel * staging_bpt * built_faces as usize
            / shape.faces.max(1) as usize
    } else {
        0
    };
    if planned.staging.capacity() - planned.staging.len() < want {
        planned
            .staging
            .reserve(want.max(planned.staging.capacity()));
    }
    let mut copies = Vec::with_capacity((shape.levels * shape.layers) as usize);
    // One face's chain bytes; the cache accounts the
    // chain whole over every layer however it is
    // produced, while staging below may carry level 0
    // alone where the GPU generates the rest.
    let chain_bytes: usize = (0..shape.levels)
        .map(|level| {
            (texture.width >> level).max(1) as usize
                * (texture.height >> level).max(1) as usize
                * staging_bpt
        })
        .sum();
    if guest_chain && shape.levels > 1 {
        // The guest's chain stages whole, level for
        // level per face the image samples; a
        // replicated flat face reads the one staged
        // chain from every layer. The decode is read
        // here, on the miss, and nowhere on a hit.
        let mips = texture.guest_mips.as_ref().expect("judged above");
        if mips.texels.len() != mips.bytes {
            note_texture_refusal(format!(
                "guest mip bytes {} of {} declared",
                mips.texels.len(),
                mips.bytes
            ));
            return Err(IneligibleReason::Texture.into());
        }
        let face_bytes = shape.expected_bytes / shape.faces as usize;
        let guest_face_bytes = mips.bytes / shape.faces as usize;
        let mut offsets = Vec::with_capacity((built_faces * shape.levels) as usize);
        for face in 0..built_faces as usize {
            // Level 0 from the decode, the rest from
            // the guest chain, each piece converted
            // where the half respelling asks.
            let mut cursor = 0usize;
            for level in 0..shape.levels {
                let w = (texture.width >> level).max(1) as usize;
                let h = (texture.height >> level).max(1) as usize;
                let piece = w * h * shape.bytes_per_texel;
                let (source, range) = if level == 0 {
                    let at = face * face_bytes;
                    (texture.rgba.clone(), at..at + piece)
                } else {
                    let at = face * guest_face_bytes + cursor;
                    cursor += piece;
                    (mips.texels.clone(), at..at + piece)
                };
                let offset = if shape.half_convert {
                    let staged = piece / shape.bytes_per_texel * staging_bpt;
                    let src = &source[range];
                    // SAFETY: the conversion writes every
                    // staged byte and reads none of it.
                    unsafe {
                        planned.staging_filled(staged, staging_bpt, |dst| {
                            rg32_to_half_into(dst, src)
                        })?
                    }
                } else {
                    planned.staging_direct(source, range, staging_bpt)?
                };
                offsets.push(offset);
            }
        }
        for layer in 0..shape.layers {
            let face = (layer % shape.faces) as usize;
            for level in 0..shape.levels {
                copies.push(PlannedCopy {
                    offset: offsets[face * shape.levels as usize + level as usize],
                    width: (texture.width >> level).max(1),
                    height: (texture.height >> level).max(1),
                    level,
                    layer,
                });
            }
        }
    } else if shape.levels > 1 && !generate_mips {
        // The chains build straight into staging at
        // the alignment each level's copy would have
        // taken as separate pieces: every level is
        // a whole number of texels, so the levels sit
        // back to back at the same offsets, and the
        // planning budget refuses at the same size.
        // Layer-major, as the wgpu upload lays them out:
        // every level of one face, then the next face.
        let base = planned
            .staging_len
            .next_multiple_of(shape.bytes_per_texel.max(1));
        if base + chain_bytes * built_faces as usize > 512 * 1024 * 1024 {
            return Err(refuse_err(IneligibleReason::ResourceLimit).into());
        }
        let face_bytes = shape.expected_bytes / shape.faces as usize;
        let mut chain_levels = 0;
        let built = planned.staging_built(shape.bytes_per_texel, |staging| {
            chain_levels = build_mip_chain_into(
                staging,
                texture.width,
                texture.height,
                built_faces,
                &texture.rgba[..face_bytes * built_faces as usize],
                texture.gamma,
                shape.levels,
            );
        });
        debug_assert_eq!(built as usize, base);
        debug_assert_eq!(chain_levels, shape.levels);
        debug_assert_eq!(
            planned.staging_len,
            base + chain_bytes * built_faces as usize
        );
        for layer in 0..shape.layers {
            // A replicated flat face reads the one built
            // chain from every layer; a cube face reads
            // its own.
            let mut cursor = base + (layer % shape.faces) as usize * chain_bytes;
            for level in 0..shape.levels {
                let w = (texture.width >> level).max(1);
                let h = (texture.height >> level).max(1);
                copies.push(PlannedCopy {
                    offset: cursor as u64,
                    width: w,
                    height: h,
                    level,
                    layer,
                });
                cursor += w as usize * h as usize * shape.bytes_per_texel;
            }
        }
    } else {
        // Level 0 alone, staged per built face: a
        // replicated flat face stages once and every
        // layer's copy reads that staging, as the chain
        // branches above already stage it.
        let face_bytes = shape.expected_bytes / shape.faces as usize;
        let staging_face_bytes = face_bytes / shape.bytes_per_texel * staging_bpt;
        let mut offsets = Vec::with_capacity(built_faces as usize);
        for face in 0..built_faces as usize {
            let range = face * face_bytes..face * face_bytes + face_bytes;
            let offset = if shape.half_convert {
                let src = &texture.rgba[range];
                // Convert straight into the staging
                // reservation: no half-sized temporary
                // beside the decoded source, and no
                // zero-fill under bytes the conversion
                // overwrites whole.
                // SAFETY: the conversion writes every
                // staged byte and reads none of it.
                unsafe {
                    planned.staging_filled(staging_face_bytes, staging_bpt, |dst| {
                        rg32_to_half_into(dst, src)
                    })?
                }
            } else {
                planned.staging_direct(
                    texture.rgba.clone(),
                    range,
                    shape.bytes_per_texel,
                )?
            };
            offsets.push(offset);
        }
        for layer in 0..shape.layers {
            copies.push(PlannedCopy {
                offset: offsets[(layer % shape.faces) as usize],
                width: texture.width,
                height: texture.height,
                level: 0,
                layer,
            });
        }
    }
    Ok((copies, chain_bytes))
}
