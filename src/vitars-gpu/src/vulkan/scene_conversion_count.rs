//! Counting the distinct conversions a scene executes,
//! for the chain timing line.
//! Recorded split of `scene.rs` (the restructure's
//! ownership and chain slice, `docs/vulkan-restructure.md`,
//! gate 3).

use super::scene_plan_plane::PlanePatchGroup;
use super::scene_plan_surface::ByteCopy;
use super::scene_plan_surface::ColourConvertSpec;
use super::scene_plan_surface::ConvertBind;
use super::scene_plan_surface::DirectBinds;
use super::scene_plan_surface::GuestDecodeSpec;
use super::scene_plan_surface::SampleBind;
use ash::vk;

/// Distinct conversions among a scene's binds, split
/// by spelling, with the guest encode parts the byte
/// conversions carry.
#[derive(Default)]
pub(crate) struct ConversionCounts {
    pub(crate) conversions: u64,
    pub(crate) shader: u64,
    pub(crate) byte: u64,
    pub(crate) encode_parts: u64,
}

/// One shader conversion's dedup identity: its spec
/// and the source image it converts.
#[derive(Clone, Copy, PartialEq, Eq)]
struct ShaderConvertKey {
    spec: ColourConvertSpec,
    image: vk::Image,
}

/// One byte conversion's dedup identity: its row
/// shape, format and decode, and the copies and
/// plane patches it spells, borrowed from the bind.
struct ByteConvertKey<'a> {
    row_bytes: u32,
    components: u32,
    offset: u64,
    texel_bytes: u32,
    format: vk::Format,
    decode: Option<GuestDecodeSpec>,
    copies: &'a [ByteCopy],
    patch: &'a [PlanePatchGroup],
}

/// Distinct conversions, shader conversions, byte
/// conversions and guest encode parts among `direct`,
/// as planning dedupes them.
pub(crate) fn count_conversions(direct: &DirectBinds) -> ConversionCounts {
    let mut counted = ConversionCounts::default();
    // Distinct conversions this scene executes,
    // as planning dedupes them: one spelling
    // bound by many draws converts once. Keys
    // borrow the binds; counting allocates no
    // string a bind.
    let mut shader_seen: Vec<ShaderConvertKey> = Vec::with_capacity(direct.len());
    let mut byte_seen: Vec<ByteConvertKey<'_>> = Vec::with_capacity(direct.len());
    for held in direct {
        let fresh = match &held.bind {
            SampleBind::Convert(ConvertBind::Shader { spec, source }) => {
                let key = ShaderConvertKey {
                    spec: *spec,
                    image: source.image,
                };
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
                let same = |held: &ByteConvertKey<'_>| {
                    held.row_bytes == *row_bytes
                        && held.components == *components
                        && held.offset == *offset
                        && held.texel_bytes == *texel_bytes
                        && held.format == *format
                        && held.decode == *decode
                        && held.copies.len() == copies.len()
                        && held.copies.iter().zip(copies).all(|(held, copy)| {
                            held.source.image == copy.source.image
                                && held.rows == copy.rows
                                && held.shift == copy.shift
                                && held.encode == copy.encode
                        })
                        && held.patch.len() == patch.len()
                        && held.patch.iter().zip(patch).all(|(held, group)| {
                            held.writer == group.writer
                                && held.stencil == group.stencil
                                && held.source.image == group.source.image
                                && held.bytes == group.bytes
                        })
                };
                if byte_seen.iter().any(same) {
                    false
                } else {
                    byte_seen.push(ByteConvertKey {
                        row_bytes: *row_bytes,
                        components: *components,
                        offset: *offset,
                        texel_bytes: *texel_bytes,
                        format: *format,
                        decode: *decode,
                        copies,
                        patch,
                    });
                    true
                }
            }
            SampleBind::Direct(_) | SampleBind::Earlier => false,
        };
        if fresh {
            counted.conversions += 1;
            match &held.bind {
                SampleBind::Convert(ConvertBind::Shader { .. }) => {
                    counted.shader += 1;
                }
                SampleBind::Convert(ConvertBind::Byte { copies, .. }) => {
                    counted.byte += 1;
                    counted.encode_parts +=
                        copies.iter().filter(|copy| copy.encode.is_some()).count() as u64;
                }
                SampleBind::Direct(_) | SampleBind::Earlier => {}
            }
        }
    }
    counted
}
