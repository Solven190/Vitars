//! Counting the distinct conversions a scene executes,
//! for the chain timing line.

use super::*;

/// Distinct conversions, shader conversions, byte
/// conversions and guest encode parts among `direct`,
/// as planning dedupes them.
pub(super) fn count_conversions(direct: &DirectBinds) -> (u64, u64, u64, u64) {
    let mut counted = (0u64, 0u64, 0u64, 0u64);
    // Distinct conversions this scene executes,
    // as planning dedupes them: one spelling
    // bound by many draws converts once. Keys
    // borrow the binds; counting allocates no
    // string a bind.
    let mut shader_seen: Vec<(ColourConvertSpec, vk::Image)> =
        Vec::with_capacity(direct.len());
    let mut byte_seen: Vec<(
        u32,
        u32,
        u64,
        u32,
        vk::Format,
        Option<GuestDecodeSpec>,
        &[ByteCopy],
        &[PlanePatchGroup],
    )> = Vec::with_capacity(direct.len());
    for (_, _, _, bind) in direct {
        let fresh = match bind {
            SampleBind::Convert(ConvertBind::Shader { spec, source }) => {
                let key = (*spec, source.image);
                if shader_seen.contains(&key) {
                    false
                } else {
                    shader_seen.push(key);
                    true
                }
            }
            SampleBind::Convert(ConvertBind::Byte {
                copies,
                row_bytes,
                components,
                offset,
                texel_bytes,
                format,
                patch,
                decode,
            }) => {
                let same = |held: &(
                    u32,
                    u32,
                    u64,
                    u32,
                    vk::Format,
                    Option<GuestDecodeSpec>,
                    &[ByteCopy],
                    &[PlanePatchGroup],
                )| {
                    held.0 == *row_bytes
                        && held.1 == *components
                        && held.2 == *offset
                        && held.3 == *texel_bytes
                        && held.4 == *format
                        && held.5 == *decode
                        && held.6.len() == copies.len()
                        && held.6.iter().zip(copies).all(|(held, copy)| {
                            held.source.image == copy.source.image
                                && held.rows == copy.rows
                                && held.shift == copy.shift
                                && held.encode == copy.encode
                        })
                        && held.7.len() == patch.len()
                        && held.7.iter().zip(patch).all(|(held, group)| {
                            held.writer == group.writer
                                && held.stencil == group.stencil
                                && held.source.image == group.source.image
                                && held.bytes == group.bytes
                        })
                };
                if byte_seen.iter().any(same) {
                    false
                } else {
                    byte_seen.push((
                        *row_bytes,
                        *components,
                        *offset,
                        *texel_bytes,
                        *format,
                        *decode,
                        copies,
                        patch,
                    ));
                    true
                }
            }
            SampleBind::Direct(_) | SampleBind::Earlier => false,
        };
        if fresh {
            counted.0 += 1;
            match bind {
                SampleBind::Convert(ConvertBind::Shader { .. }) => {
                    counted.1 += 1;
                }
                SampleBind::Convert(ConvertBind::Byte { copies, .. }) => {
                    counted.2 += 1;
                    counted.3 += copies
                        .iter()
                        .filter(|copy| copy.encode.is_some())
                        .count() as u64;
                }
                SampleBind::Direct(_) | SampleBind::Earlier => {}
            }
        }
    }
    counted
}
