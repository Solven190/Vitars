//! Sampling across the colour overlay into an earlier
//! depth or stencil plane: the mixed byte space, every
//! writer in pass order, the latest write of each byte
//! answering the descriptor.
//!
//! Recorded split of `scene.rs` (the restructure's
//! record-sequencing and sampled-surface slice,
//! `docs/vulkan-restructure.md`, gate 3).

use super::scene_mixed_overlay::MixedPlan;
use super::scene_overlay_cover::OverlayVerdict;
use super::scene_overlay_cover::overlay_shape;
use super::scene_overlay_seed::paint_guest_rows;
use super::scene_plan_plane::PlaneWriter;
use super::scene_plan_shape::TargetSurface;
use super::scene_plane_geometry::PlaneBytes;
use super::scene_plane_geometry::PlaneSegment;
use super::scene_texel_spelling::decode_guest_rows;
use vitars_platform::gpu::GxmTexture;

/// The descriptor's image reconstructed from the mixed
/// byte space under a judged `plan`: the colour overlay
/// painted as always, the plan's plane guest bytes
/// injected where the plane wrote last, then the
/// descriptor's own decode. `planes` carries each
/// injection writer's crossed guest pieces; a byte no
/// piece covers refuses whole rather than injecting
/// zeroes where the plane wrote.
#[cfg(test)]
pub(crate) fn mixed_overlay_sample_bytes(
    texture: &GxmTexture,
    surfaces: &[(TargetSurface, &[u8])],
    plan: &MixedPlan,
    planes: &[(PlaneWriter, PlaneBytes)],
) -> Option<Vec<u8>> {
    mixed_overlay_sample_bytes_judged(texture, surfaces, plan, planes, &OverlayVerdict::default())
}

/// [`mixed_overlay_sample_bytes`] painting under the
/// judgement's carried verdict: the shape the mixed
/// plan's covers judgement spelled, where it seeded
/// the verdict, and the one spelling where none did.
/// The surfaces stand in the order the verdict judged.
pub(crate) fn mixed_overlay_sample_bytes_judged(
    texture: &GxmTexture,
    surfaces: &[(TargetSurface, &[u8])],
    plan: &MixedPlan,
    planes: &[(PlaneWriter, PlaneBytes)],
    verdict: &OverlayVerdict,
) -> Option<Vec<u8>> {
    let geometries: Vec<TargetSurface> = surfaces.iter().map(|(surface, _)| *surface).collect();
    let spelled;
    let shape = match verdict.spelled_shape() {
        Some(shape) => shape,
        None => {
            spelled = overlay_shape(texture, &geometries)?;
            &spelled
        }
    };
    let (mut guest_rows, desc_bpp) = paint_guest_rows(texture, surfaces, shape)?;
    for injection in &plan.injections {
        let plane = &injection.writer;
        let bytes = planes
            .iter()
            .find(|(held, _)| held == plane)
            .map(|(_, bytes)| bytes)?;
        // The crossed pieces sorted once, so each segment
        // finds its piece by binary search instead of
        // rescanning every piece a row: pieces of one
        // writer spell the same guest bytes where they
        // overlap, so the latest starting at or before
        // the offset answers as the first covering did.
        let mut pieces: Vec<&PlaneSegment> = bytes
            .segments
            .iter()
            .filter(|piece| piece.stencil == injection.stencil)
            .collect();
        pieces.sort_by_key(|piece| piece.offset);
        for &(dst, src, len) in &injection.segments {
            // Walk the crossed pieces covering this
            // segment; they may split it where two
            // crossings met, and a gap refuses whole.
            let mut done = 0usize;
            while done < len {
                let at = src.checked_add(done)?;
                let found = pieces.partition_point(|piece| piece.offset <= at);
                let piece = pieces[..found]
                    .iter()
                    .rev()
                    .find(|piece| at < piece.offset + piece.bytes.len())
                    .copied()?;
                let take = (piece.offset + piece.bytes.len() - at).min(len - done);
                guest_rows
                    .get_mut(dst + done..dst.checked_add(done + take)?)?
                    .copy_from_slice(
                        piece
                            .bytes
                            .get(at - piece.offset..at - piece.offset + take)?,
                    );
                done += take;
            }
        }
    }
    decode_guest_rows(texture, guest_rows, desc_bpp)
}
