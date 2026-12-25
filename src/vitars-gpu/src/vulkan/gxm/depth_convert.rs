//! The depth conversion shader: a retained surface's
//! depth and stencil aspects written as the guest texel
//! a plane binding declares.

use super::*;

/// The channel routing a conversion writes, as a WGSL
/// expression over `d` (the depth lane) and `s` (the stencil
/// lane, normalised). The single-lane table is SWIZZLE1 as
/// the CPU decode spells it; X8U24 routes its two lanes SD
/// or DS over a depth quantised to the 24 bits the guest
/// texel holds, and U16 its one lane over the 16 bits.
pub(super) fn depth_convert_routing(spec: DepthSampleSpec) -> String {
    let swizzle1 = |lane: &str| match spec.selector {
        0 => format!("vec4<f32>({lane}, 0.0, 0.0, 1.0)"),
        1 => format!("vec4<f32>({lane}, 0.0, 0.0, 0.0)"),
        2 => format!("vec4<f32>({lane}, 1.0, 1.0, 1.0)"),
        3 => format!("vec4<f32>({lane}, {lane}, {lane}, {lane})"),
        4 => format!("vec4<f32>({lane}, {lane}, {lane}, 0.0)"),
        5 => format!("vec4<f32>({lane}, {lane}, {lane}, 1.0)"),
        6 => format!("vec4<f32>(0.0, 0.0, 0.0, {lane})"),
        _ => format!("vec4<f32>(1.0, 1.0, 1.0, {lane})"),
    };
    match (spec.plane, spec.base_format) {
        (DepthPlane::Stencil, _) => swizzle1("s"),
        // F32M's sign bit is a flag over the magnitude; a stored
        // depth is never negative, so the lane is the value.
        (DepthPlane::Depth, 0x12 | 0x13) => swizzle1("d"),
        (DepthPlane::Depth, 0x09) => swizzle1("d16"),
        (DepthPlane::Depth, _) if spec.selector == 1 => "vec4<f32>(d24, s, 0.0, 1.0)".to_string(),
        (DepthPlane::Depth, _) => "vec4<f32>(s, d24, 0.0, 1.0)".to_string(),
    }
}

/// The conversion shader for one spec: a fullscreen triangle
/// loading each texel of the retained surface's depth and
/// stencil aspects and writing the guest texel the binding
/// declares. The stored depth is already the guest's window
/// depth - the clip fixup writes the viewport mapping, not a
/// range remap - so no re-encoding stands between the
/// attachment and the sample.
pub(super) fn depth_convert_wgsl(spec: DepthSampleSpec, samples: u32, expand: bool) -> String {
    // A multisampled source loads per sample: the stored
    // grid's own sample where the descriptor names it,
    // sample zero at the raster extent otherwise.
    let (scale_x, scale_y) = sample_scale_for_count(samples);
    let mut wgsl = String::new();
    if spec.needs_depth() {
        wgsl.push_str(if samples > 1 {
            "@group(0) @binding(0) var depth_tex: texture_depth_multisampled_2d;
"
        } else {
            "@group(0) @binding(0) var depth_tex: texture_depth_2d;
"
        });
    }
    if spec.needs_stencil() {
        wgsl.push_str(if samples > 1 {
            "@group(0) @binding(1) var stencil_tex: texture_multisampled_2d<u32>;
"
        } else {
            "@group(0) @binding(1) var stencil_tex: texture_2d<u32>;
"
        });
    }
    wgsl.push_str(
        "@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
             let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
             return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
         }
         @fragment fn fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
",
    );
    if expand && samples > 1 {
        wgsl.push_str(&format!(
            "    let grid = vec2<u32>(pos.xy);
             let at = vec2<i32>(grid / vec2<u32>({scale_x}u, {scale_y}u));
             let sample = (grid.y % {scale_y}u) * {scale_x}u + (grid.x % {scale_x}u);
"
        ));
    } else {
        wgsl.push_str(
            "    let at = vec2<i32>(pos.xy);
             let sample = 0u;
",
        );
    }
    if spec.needs_depth() {
        wgsl.push_str(
            "    let d = textureLoad(depth_tex, at, sample);
",
        );
        if spec.base_format == 0x15 {
            wgsl.push_str(
                "    let d24 = round(clamp(d, 0.0, 1.0) * 16777215.0) / 16777215.0;
",
            );
        }
        if spec.base_format == 0x09 {
            wgsl.push_str(
                "    let d16 = round(clamp(d, 0.0, 1.0) * 65535.0) / 65535.0;
",
            );
        }
    }
    if spec.needs_stencil() {
        wgsl.push_str(
            "    let s = f32(textureLoad(stencil_tex, at, sample).r) / 255.0;
",
        );
    }
    wgsl.push_str(&format!(
        "    return {};
}}
",
        depth_convert_routing(spec)
    ));
    wgsl
}
