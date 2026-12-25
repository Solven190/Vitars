//! The index clamp: guest indices past the captured
//! stream name the appended zero vertex, as a robust
//! fetch would have read, kept apart from the scene
//! planning that lays the clamped stream out.

/// Copy guest indices into `dst`, clamping every index
/// past the captured stream to the appended zero vertex
/// a robust fetch would have read, and whether any
/// index clamped.
pub(super) fn clamp_indices_into(
    dst: &mut [u8],
    indices: &[u8],
    index_u32: bool,
    vertex_count: usize,
) -> bool {
    assert_eq!(dst.len(), indices.len());
    let index_bytes = if index_u32 { 4 } else { 2 };
    let mut clamped = false;
    // Written from the guest bytes alone, every byte of
    // `dst` whole: the arena reservation it lands in is
    // filled in place, with no zero-fill under it and no
    // read of what it held.
    for (chunk, guest) in dst
        .chunks_exact_mut(index_bytes)
        .zip(indices.chunks_exact(index_bytes))
    {
        let index = if index_u32 {
            u32::from_le_bytes(guest.try_into().expect("four bytes"))
        } else {
            u16::from_le_bytes(guest.try_into().expect("two bytes")) as u32
        };
        if index as usize >= vertex_count {
            clamped = true;
            if index_u32 {
                chunk.copy_from_slice(&(vertex_count as u32).to_le_bytes());
            } else {
                chunk.copy_from_slice(&(vertex_count as u16).to_le_bytes());
            }
        } else {
            chunk.copy_from_slice(guest);
        }
    }
    let tail = dst.len() % index_bytes;
    if tail > 0 {
        let at = dst.len() - tail;
        dst[at..].copy_from_slice(&indices[at..]);
    }
    clamped
}
