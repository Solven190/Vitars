//! The Vulkan formats fetching a guest attribute in its
//! own spelling: the native and integer format tables,
//! and the packed row's byte pricing over them.

use super::*;

/// The Vulkan format fetching a guest attribute of this
/// format and component count exactly as the repack's
/// component read would, or `None` for an unknown guest
/// format or a count outside 1..=4. The plain integer
/// formats fetch through the scaled spellings, whose
/// conversion to `f32` is the widening the repack does;
/// UNTYPED (10) is a 32-bit word handed over unconverted,
/// which is the float lane's own bits.
pub(super) fn native_vertex_format(gxm_format: u8, components: u8) -> Option<vk::Format> {
    use vk::Format as F;
    Some(match (gxm_format, components) {
        (0, 1) => F::R8_USCALED,
        (0, 2) => F::R8G8_USCALED,
        (0, 3) => F::R8G8B8_USCALED,
        (0, 4) => F::R8G8B8A8_USCALED,
        (1, 1) => F::R8_SSCALED,
        (1, 2) => F::R8G8_SSCALED,
        (1, 3) => F::R8G8B8_SSCALED,
        (1, 4) => F::R8G8B8A8_SSCALED,
        (2, 1) => F::R16_USCALED,
        (2, 2) => F::R16G16_USCALED,
        (2, 3) => F::R16G16B16_USCALED,
        (2, 4) => F::R16G16B16A16_USCALED,
        (3, 1) => F::R16_SSCALED,
        (3, 2) => F::R16G16_SSCALED,
        (3, 3) => F::R16G16B16_SSCALED,
        (3, 4) => F::R16G16B16A16_SSCALED,
        (4, 1) => F::R8_UNORM,
        (4, 2) => F::R8G8_UNORM,
        (4, 3) => F::R8G8B8_UNORM,
        (4, 4) => F::R8G8B8A8_UNORM,
        (5, 1) => F::R8_SNORM,
        (5, 2) => F::R8G8_SNORM,
        (5, 3) => F::R8G8B8_SNORM,
        (5, 4) => F::R8G8B8A8_SNORM,
        (6, 1) => F::R16_UNORM,
        (6, 2) => F::R16G16_UNORM,
        (6, 3) => F::R16G16B16_UNORM,
        (6, 4) => F::R16G16B16A16_UNORM,
        (7, 1) => F::R16_SNORM,
        (7, 2) => F::R16G16_SNORM,
        (7, 3) => F::R16G16B16_SNORM,
        (7, 4) => F::R16G16B16A16_SNORM,
        (8, 1) => F::R16_SFLOAT,
        (8, 2) => F::R16G16_SFLOAT,
        (8, 3) => F::R16G16B16_SFLOAT,
        (8, 4) => F::R16G16B16A16_SFLOAT,
        (9 | 10, 1) => F::R32_SFLOAT,
        (9 | 10, 2) => F::R32G32_SFLOAT,
        (9 | 10, 3) => F::R32G32B32_SFLOAT,
        (9 | 10, 4) => F::R32G32B32A32_SFLOAT,
        _ => return None,
    })
}

/// The Vulkan format fetching a plain-integer guest
/// attribute as an integer, for a module the link declared
/// integer-typed, or `None` outside GXM 0..3 and 1..=4
/// components. Separate from [`native_vertex_format`], as
/// on the wgpu chain: these deliver `u32`/`i32` and are
/// legal only against the matching shader input, while
/// the scaled spellings there deliver `f32`. Vulkan spells
/// every width, so no lane is fetched wider than bound.
pub(super) fn integer_vertex_format(gxm_format: u8, components: u8) -> Option<vk::Format> {
    use vk::Format as F;
    Some(match (gxm_format, components) {
        (0, 1) => F::R8_UINT,
        (0, 2) => F::R8G8_UINT,
        (0, 3) => F::R8G8B8_UINT,
        (0, 4) => F::R8G8B8A8_UINT,
        (1, 1) => F::R8_SINT,
        (1, 2) => F::R8G8_SINT,
        (1, 3) => F::R8G8B8_SINT,
        (1, 4) => F::R8G8B8A8_SINT,
        (2, 1) => F::R16_UINT,
        (2, 2) => F::R16G16_UINT,
        (2, 3) => F::R16G16B16_UINT,
        (2, 4) => F::R16G16B16A16_UINT,
        (3, 1) => F::R16_SINT,
        (3, 2) => F::R16G16_SINT,
        (3, 3) => F::R16G16B16_SINT,
        (3, 4) => F::R16G16B16A16_SINT,
        _ => return None,
    })
}
