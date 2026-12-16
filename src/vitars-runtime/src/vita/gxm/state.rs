use super::*;
use super::super::gxmctx;
use crate::capture::ColorSurface;
use crate::host_calls::{GuestCtx, VitaState};
use crate::hostcall;


/// void sceGxmSetCullMode(SceGxmContext *context, SceGxmCullMode mode)
#[hostcall]
pub(in crate::vita) fn set_cull_mode(
    ctx: &mut GuestCtx,
    _st: &mut VitaState,
    context: u32,
    mode: u32,
) -> i32 {
    gxmctx::set(ctx, context, gxmctx::off::CULL_MODE, mode);
    0
}

/// void sceGxmSetTwoSidedEnable(SceGxmContext *context, SceGxmTwoSidedMode enable)
#[hostcall]
pub(in crate::vita) fn set_two_sided_enable(
    ctx: &mut GuestCtx,
    _st: &mut VitaState,
    context: u32,
    enable: u32,
) -> i32 {
    gxmctx::set(ctx, context, gxmctx::off::TWO_SIDED, enable);
    0
}

/// void sceGxmSetFrontDepthFunc(SceGxmContext *context, SceGxmDepthFunc depthFunc)
#[hostcall]
pub(in crate::vita) fn set_front_depth_func(
    ctx: &mut GuestCtx,
    _st: &mut VitaState,
    context: u32,
    func: u32,
) -> i32 {
    gxmctx::set(ctx, context, gxmctx::off::FRONT_DEPTH_FUNC, func);
    0
}

/// void sceGxmSetBackDepthBias(SceGxmContext *context, int factor, int units)
///
/// The two-sided counterpart of [`set_front_depth_bias`], recorded like the rest of the
/// back-face state. The renderer draws every face with the FRONT depth state today (see
/// `software_rasterizer.rs`'s `depth_bias`), two-sided or not.
#[hostcall]
pub(in crate::vita) fn set_back_depth_bias(ctx: &mut GuestCtx, _st: &mut VitaState, context: u32, factor: i32, units: i32) -> i32 {
    gxmctx::set(ctx, context, gxmctx::off::BACK_DEPTH_BIAS_FACTOR, factor as u32);
    gxmctx::set(ctx, context, gxmctx::off::BACK_DEPTH_BIAS_UNITS, units as u32);
    0
}

/// Once per run: a title turned on W-buffering or the W clamp, which this renderer records but
/// does not apply - a depth or near-plane defect on that title starts here.
pub(in crate::vita) fn report_w_state_unapplied(what: &'static str, key: u64) {
    if crate::rtt_writeback::report_once(0x5700_0000_0000_0000 ^ key) {
        tracing::warn!(
            target: "vitars::gxm",
            "gxm: the title ENABLED {what}; it is recorded in the context but the renderer does \
             not apply it (no published source gives the hardware's exact rule), so depth or \
             near-plane geometry may differ from the console"
        );
    }
}

/// void sceGxmSetWClampEnable(SceGxmContext *context, SceGxmWClampMode enable)
///
/// `SCE_GXM_WCLAMP_MODE_ENABLED` (0x8000) turns on the rasteriser's W clamp; its value comes
/// from [`set_w_clamp_value`]. Recorded, not applied - see [`report_w_state_unapplied`].
#[hostcall]
pub(in crate::vita) fn set_w_clamp_enable(ctx: &mut GuestCtx, _st: &mut VitaState, context: u32, enable: u32) -> i32 {
    gxmctx::set(ctx, context, gxmctx::off::W_CLAMP_ENABLE, enable);
    if enable != 0 {
        report_w_state_unapplied("the W clamp (sceGxmSetWClampEnable)", 1);
    }
    0
}

/// void sceGxmSetWClampValue(SceGxmContext *context, float clampValue)
#[hostcall]
pub(in crate::vita) fn set_w_clamp_value(ctx: &mut GuestCtx, _st: &mut VitaState, context: u32, value: f32) -> i32 {
    gxmctx::set(ctx, context, gxmctx::off::W_CLAMP_VALUE, value.to_bits());
    0
}

/// void sceGxmSetWBufferEnable(SceGxmContext *context, SceGxmWBufferMode enable)
///
/// `SCE_GXM_WBUFFER_ENABLED` (0x4000) makes the depth test and depth buffer use W instead of Z.
/// Recorded, not applied - see [`report_w_state_unapplied`].
#[hostcall]
pub(in crate::vita) fn set_w_buffer_enable(ctx: &mut GuestCtx, _st: &mut VitaState, context: u32, enable: u32) -> i32 {
    gxmctx::set(ctx, context, gxmctx::off::W_BUFFER_ENABLE, enable);
    if enable != 0 {
        report_w_state_unapplied("W-buffering (sceGxmSetWBufferEnable)", 2);
    }
    0
}

/// void sceGxmSetFrontDepthBias(SceGxmContext *context, int factor, int units)
///
/// The polygon offset applied to front faces: the depth of every fragment is nudged by
/// `factor` times the primitive's depth slope plus `units` times the depth buffer's own
/// resolution unit. A title sets it to lift a decal - a skid mark, a shadow blob - off the
/// surface it lies on, so that the two do not z-fight.
///
/// Recorded as SIGNED words: a negative bias (pull toward the viewer) is the common case
/// and reading it unsigned would turn a small negative offset into an enormous positive
/// one.
#[hostcall]
pub(in crate::vita) fn set_front_depth_bias(
    ctx: &mut GuestCtx,
    _st: &mut VitaState,
    context: u32,
    factor: i32,
    units: i32,
) -> i32 {
    gxmctx::set(
        ctx,
        context,
        gxmctx::off::FRONT_DEPTH_BIAS_FACTOR,
        factor as u32,
    );
    gxmctx::set(
        ctx,
        context,
        gxmctx::off::FRONT_DEPTH_BIAS_UNITS,
        units as u32,
    );
    0
}

/// void sceGxmSetBackDepthFunc(SceGxmContext *context, SceGxmDepthFunc depthFunc)
#[hostcall]
pub(in crate::vita) fn set_back_depth_func(
    ctx: &mut GuestCtx,
    _st: &mut VitaState,
    context: u32,
    func: u32,
) -> i32 {
    gxmctx::set(ctx, context, gxmctx::off::BACK_DEPTH_FUNC, func);
    0
}

/// void sceGxmSetFrontDepthWriteEnable(SceGxmContext *context, SceGxmDepthWriteMode enable)
#[hostcall]
pub(in crate::vita) fn set_front_depth_write_enable(
    ctx: &mut GuestCtx,
    _st: &mut VitaState,
    context: u32,
    enable: u32,
) -> i32 {
    gxmctx::set(ctx, context, gxmctx::off::FRONT_DEPTH_WRITE, enable);
    0
}

/// void sceGxmSetFrontFragmentProgramEnable(SceGxmContext *context, SceGxmFragmentProgramMode enable)
#[hostcall]
pub(in crate::vita) fn set_front_fragment_program_enable(
    ctx: &mut GuestCtx,
    _st: &mut VitaState,
    context: u32,
    enable: u32,
) -> i32 {
    gxmctx::set(
        ctx,
        context,
        gxmctx::off::FRONT_FRAGMENT_PROGRAM_ENABLE,
        enable,
    );
    0
}

/// void sceGxmSetBackFragmentProgramEnable(SceGxmContext *context, SceGxmFragmentProgramMode enable)
#[hostcall]
pub(in crate::vita) fn set_back_fragment_program_enable(
    ctx: &mut GuestCtx,
    _st: &mut VitaState,
    context: u32,
    enable: u32,
) -> i32 {
    gxmctx::set(
        ctx,
        context,
        gxmctx::off::BACK_FRAGMENT_PROGRAM_ENABLE,
        enable,
    );
    0
}

/// void sceGxmSetFrontPointLineWidth(SceGxmContext *context, unsigned int width)
#[hostcall]
pub(in crate::vita) fn set_front_point_line_width(
    ctx: &mut GuestCtx,
    _st: &mut VitaState,
    context: u32,
    width: u32,
) -> i32 {
    gxmctx::set(ctx, context, gxmctx::off::FRONT_POINT_LINE_WIDTH, width);
    0
}

/// void sceGxmSetFrontPolygonMode(SceGxmContext *context, SceGxmPolygonMode mode)
#[hostcall]
pub(in crate::vita) fn set_front_polygon_mode(
    ctx: &mut GuestCtx,
    _st: &mut VitaState,
    context: u32,
    mode: u32,
) -> i32 {
    gxmctx::set(ctx, context, gxmctx::off::FRONT_POLYGON_MODE, mode);
    0
}

/// void sceGxmSetFrontStencilRef(SceGxmContext *context, unsigned int sref)
#[hostcall]
pub(in crate::vita) fn set_front_stencil_ref(
    ctx: &mut GuestCtx,
    _st: &mut VitaState,
    context: u32,
    sref: u32,
) -> i32 {
    gxmctx::set(ctx, context, gxmctx::off::FRONT_STENCIL_REF, sref);
    0
}

/// void sceGxmSetBackStencilRef(SceGxmContext *context, unsigned int sref)
///
/// The two-sided counterpart of [`set_front_stencil_ref`], recorded unconditionally for the
/// reason the back stencil FUNC block is: a title sets it once and enables two-sided later,
/// and state dropped when it was set is not there when it starts mattering.
#[hostcall]
pub(in crate::vita) fn set_back_stencil_ref(
    ctx: &mut GuestCtx,
    _st: &mut VitaState,
    context: u32,
    sref: u32,
) -> i32 {
    gxmctx::set(ctx, context, gxmctx::off::BACK_STENCIL_REF, sref);
    0
}

/// void sceGxmSetFrontStencilFunc(SceGxmContext *context, SceGxmStencilFunc func,
///     SceGxmStencilOp stencilFail, SceGxmStencilOp depthFail, SceGxmStencilOp
///     depthPass, unsigned char compareMask, unsigned char writeMask)
#[hostcall]
pub(in crate::vita) fn set_front_stencil_func(
    ctx: &mut GuestCtx,
    _st: &mut VitaState,
    context: u32,
    func: u32,
    stencil_fail: u32,
    depth_fail: u32,
    depth_pass: u32,
    compare_mask: u32,
    write_mask: u32,
) -> i32 {
    use gxmctx::off;
    // The two mask words are stored AS PASSED, not `& 0xff` as they used to be: the byte
    // narrowing lives at the READ-BACK (`gxmctx::render_state`) instead. AAPCS already
    // zero-extends an `unsigned char` argument at the call site, so the narrowing is
    // belt-and-braces either way - but it has to live on ONE side.
    gxmctx::set(ctx, context, off::FRONT_STENCIL_FUNC, func);
    gxmctx::set(ctx, context, off::FRONT_STENCIL_OP_FAIL, stencil_fail);
    gxmctx::set(ctx, context, off::FRONT_STENCIL_OP_DEPTH_FAIL, depth_fail);
    gxmctx::set(ctx, context, off::FRONT_STENCIL_OP_DEPTH_PASS, depth_pass);
    gxmctx::set(ctx, context, off::FRONT_STENCIL_COMPARE_MASK, compare_mask);
    gxmctx::set(ctx, context, off::FRONT_STENCIL_WRITE_MASK, write_mask);
    0
}

/// void sceGxmSetBackStencilFunc(SceGxmContext *context, SceGxmStencilFunc func,
///     SceGxmStencilOp stencilFail, SceGxmStencilOp depthFail, SceGxmStencilOp
///     depthPass, unsigned char compareMask, unsigned char writeMask)
///
/// The two-sided counterpart of [`set_front_stencil_func`], stored in the back-face half
/// of the context block. Recorded whether or not two-sided rendering is currently enabled:
/// a title commonly sets both faces once at start-up and turns `sceGxmSetTwoSidedEnable`
/// on later, so state dropped at the moment it was set is missing when it starts to matter.
#[hostcall]
pub(in crate::vita) fn set_back_stencil_func(
    ctx: &mut GuestCtx,
    _st: &mut VitaState,
    context: u32,
    func: u32,
    stencil_fail: u32,
    depth_fail: u32,
    depth_pass: u32,
    compare_mask: u32,
    write_mask: u32,
) -> i32 {
    use gxmctx::off;
    // Stored AS PASSED, masks included - the byte narrowing lives at the read-back so this
    // handler and the inline run form write identical words. See `set_front_stencil_func`.
    gxmctx::set(ctx, context, off::BACK_STENCIL_FUNC, func);
    gxmctx::set(ctx, context, off::BACK_STENCIL_OP_FAIL, stencil_fail);
    gxmctx::set(ctx, context, off::BACK_STENCIL_OP_DEPTH_FAIL, depth_fail);
    gxmctx::set(ctx, context, off::BACK_STENCIL_OP_DEPTH_PASS, depth_pass);
    gxmctx::set(ctx, context, off::BACK_STENCIL_COMPARE_MASK, compare_mask);
    gxmctx::set(ctx, context, off::BACK_STENCIL_WRITE_MASK, write_mask);
    0
}

/// void sceGxmSetViewport(SceGxmContext *context, float xOffset, float xScale,
///     float yOffset, float yScale, float zOffset, float zScale)
#[hostcall]
pub(in crate::vita) fn set_viewport(
    ctx: &mut GuestCtx,
    _st: &mut VitaState,
    context: u32,
    x_offset: f32,
    x_scale: f32,
    y_offset: f32,
    y_scale: f32,
    z_offset: f32,
    z_scale: f32,
) -> i32 {
    for (i, v) in [x_offset, x_scale, y_offset, y_scale, z_offset, z_scale]
        .iter()
        .enumerate()
    {
        gxmctx::set(
            ctx,
            context,
            gxmctx::off::VIEWPORT + i as u32 * 4,
            v.to_bits(),
        );
    }
    0
}

/// void sceGxmSetViewportEnable(SceGxmContext *context, SceGxmViewportMode enable)
#[hostcall]
pub(in crate::vita) fn set_viewport_enable(
    ctx: &mut GuestCtx,
    _st: &mut VitaState,
    context: u32,
    enable: u32,
) -> i32 {
    gxmctx::set(ctx, context, gxmctx::off::VIEWPORT_ENABLE, enable);
    0
}

/// void sceGxmSetRegionClip(SceGxmContext *context, SceGxmRegionClipMode mode,
///     unsigned int xMin, unsigned int yMin, unsigned int xMax, unsigned int yMax)
#[hostcall]
pub(in crate::vita) fn set_region_clip(
    ctx: &mut GuestCtx,
    _st: &mut VitaState,
    context: u32,
    mode: u32,
    x_min: u32,
    y_min: u32,
    x_max: u32,
    y_max: u32,
) -> i32 {
    gxmctx::set(ctx, context, gxmctx::off::REGION_CLIP_MODE, mode);
    for (i, v) in [x_min, y_min, x_max, y_max].iter().enumerate() {
        gxmctx::set(ctx, context, gxmctx::off::REGION_CLIP + i as u32 * 4, *v);
    }
    0
}

// --- Getters ----------------------------------------------------------------

/// SceGxmColorFormat sceGxmColorSurfaceGetFormat(const SceGxmColorSurface *surface)
/// Returns the exact format the guest set on this surface (recorded at
/// `sceGxmColorSurfaceInit`), or 0 if the surface was never initialized here.
#[hostcall]
pub(in crate::vita) fn color_surface_get_format(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    surface: u32,
) -> u32 {
    resolve_color_surface(ctx, st, surface)
        .map(|s| s.format)
        .unwrap_or(0)
}

/// The live surface at `addr`: from the guest struct's own contents if it holds one
/// (so a COPY of an initialised surface still answers), else from the address table.
pub(in crate::vita) fn resolve_color_surface(ctx: &mut GuestCtx, st: &VitaState, addr: u32) -> Option<ColorSurface> {
    let mut s = read_color_surface(ctx, addr).or_else(|| st.color_surface(addr))?;
    // The gamma mode is sticky host-side state, because the 32-byte guest struct has nowhere
    // to hold it. Merge it back in here so every consumer - the getter, and the scene's render
    // target - sees a complete surface. The surface POINTER is the first key and the surface's
    // own DATA address is the fallback; see `host_calls::ColorSurfaces` for why a title that sets
    // the mode through one pointer can describe the same surface through another.
    s.gamma = st.color_surface_gamma_mode(addr, s.data_addr);
    Some(s)
}

/// SceGxmColorSurfaceType sceGxmColorSurfaceGetType(const SceGxmColorSurface *surface)
/// Returns the surface layout type (LINEAR/TILED/SWIZZLED) the guest set at
/// `sceGxmColorSurfaceInit`, or 0 (LINEAR, the enum default) if never initialized here.
#[hostcall]
pub(in crate::vita) fn color_surface_get_type(ctx: &mut GuestCtx, st: &mut VitaState, surface: u32) -> u32 {
    resolve_color_surface(ctx, st, surface)
        .map(|s| s.surface_type)
        .unwrap_or(0)
}

/// SceBool sceGxmColorSurfaceIsEnabled(const SceGxmColorSurface *surface)
///
/// Whether the surface writes colour: one initialised with data behind it,
/// not the disabled surface `sceGxmColorSurfaceInitDisabled` stamps, whose
/// data address is the disabled marker, and not an address holding no
/// surface at all, which answers false like the other getters' default.
#[hostcall]
pub(in crate::vita) fn color_surface_is_enabled(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    surface: u32,
) -> u32 {
    resolve_color_surface(ctx, st, surface).is_some_and(|s| s.data_addr != 0) as u32
}

/// void sceGxmColorSurfaceSetClip(SceGxmColorSurface *surface, unsigned int xMin,
///     unsigned int yMin, unsigned int xMax, unsigned int yMax)
/// The color-surface clip rectangle constrains where a scene writes. It is RECORDED for
/// `GetClip`; the renderer still draws the whole surface (not yet consumed).
pub(in crate::vita) fn color_surface_set_clip(ctx: &mut GuestCtx, st: &mut VitaState) {
    let surface = ctx.arg(0);
    let rect = (ctx.arg(1), ctx.arg(2), ctx.arg(3), ctx.arg(4));
    st.set_color_surface_clip(surface, rect);
    ctx.ret(0);
}

/// void sceGxmColorSurfaceGetClip(const SceGxmColorSurface *surface, unsigned int *xMin,
///     unsigned int *yMin, unsigned int *xMax, unsigned int *yMax)
/// What `SetClip` last set on this surface, else the whole surface (the Init default).
pub(in crate::vita) fn color_surface_get_clip(ctx: &mut GuestCtx, st: &mut VitaState) {
    let surface = ctx.arg(0);
    let outs = [ctx.arg(1), ctx.arg(2), ctx.arg(3), ctx.arg(4)];
    let rect = st.color_surface_clip(surface).or_else(|| {
        resolve_color_surface(ctx, st, surface)
            .map(|s| (0, 0, s.width.saturating_sub(1), s.height.saturating_sub(1)))
    });
    if let Some((a, b, c, d)) = rect {
        for (p, v) in outs.into_iter().zip([a, b, c, d]) {
            if p != 0 {
                ctx.write_u32(p, v);
            }
        }
    }
    ctx.ret(0);
}

/// int sceGxmColorSurfaceSetFormat(SceGxmColorSurface *surface, SceGxmColorFormat format)
/// Written into the guest struct and the address table, like `SetData`.
#[hostcall]
pub(in crate::vita) fn color_surface_set_format(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    surface: u32,
    format: u32,
) -> i32 {
    match resolve_color_surface(ctx, st, surface) {
        Some(mut s) => {
            s.format = format;
            write_color_surface(ctx, surface, &s);
            st.set_color_surface(surface, s);
            0
        }
        None => SCE_GXM_ERROR_INVALID_POINTER,
    }
}

/// SceGxmColorSurfaceGammaMode sceGxmColorSurfaceGetGammaMode(const SceGxmColorSurface *surface)
#[hostcall]
pub(in crate::vita) fn color_surface_get_gamma_mode(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    surface: u32,
) -> u32 {
    resolve_color_surface(ctx, st, surface)
        .map(|s| s.gamma)
        .unwrap_or(0)
}

/// int sceGxmColorSurfaceSetDitherMode(SceGxmColorSurface *surface, SceGxmColorSurfaceDitherMode mode)
/// Recorded for the getter. Dithering changes the low bit of an 8-bit write at most; the
/// renderer writes undithered.
#[hostcall]
pub(in crate::vita) fn color_surface_set_dither_mode(
    _ctx: &mut GuestCtx,
    st: &mut VitaState,
    surface: u32,
    mode: u32,
) -> i32 {
    st.set_color_surface_dither(surface, mode);
    0
}

/// SceGxmColorSurfaceDitherMode sceGxmColorSurfaceGetDitherMode(const SceGxmColorSurface *surface)
#[hostcall]
pub(in crate::vita) fn color_surface_get_dither_mode(
    _ctx: &mut GuestCtx,
    st: &mut VitaState,
    surface: u32,
) -> u32 {
    st.color_surface_dither(surface)
}

/// SceGxmTextureType sceGxmTextureGetType(const SceGxmTexture *texture)
/// The 3-bit type selector lives in control word 1 bits 29..31; return it back in
/// the enum's high-bit position (e.g. LINEAR = 0x6000_0000).
#[hostcall]
pub(in crate::vita) fn texture_get_type(ctx: &mut GuestCtx, _st: &mut VitaState, texture: Ptr) -> u32 {
    let w1 = ctx.read_u32(texture.addr().wrapping_add(4));
    ((w1 >> 29) & 0x7) << 29
}

/// The `semantic` u16 packed into a `SceGxmProgramParameter` at record offset +6
/// (following the +4 category/type/component/container word verified against the
/// real shaders in the image). It carries the `SceGxmParameterSemantic` in the LOW
/// byte and the semantic INDEX in the high byte - see [`param_get_semantic`] for the
/// measurement that pins that, and why the split matters.
pub(in crate::vita) fn param_semantic_word(ctx: &GuestCtx, param: u32) -> u32 {
    (ctx.read_u32(param.wrapping_add(4)) >> 16) & 0xffff
}

/// Byte mask of the `SceGxmParameterSemantic` within [`param_semantic_word`].
pub(in crate::vita) const GXM_SEMANTIC_MASK: u32 = 0xff;
/// Bit position of the semantic INDEX within [`param_semantic_word`].
pub(in crate::vita) const GXM_SEMANTIC_INDEX_SHIFT: u32 = 8;

/// SceGxmParameterSemantic sceGxmProgramParameterGetSemantic(const SceGxmProgramParameter *param)
///
/// # The split, and how it was pinned
/// A title that builds its `SceGxmVertexAttribute` array by matching shader semantics -
/// rather than by hard-coding offsets - gets ZERO attributes when this returns the wrong
/// field, and an empty attribute array is silent: `sceGxmShaderPatcherCreateVertexProgram`
/// accepts it, every draw then arrives with real geometry and no way to fetch it, and the
/// frame renders as a bare clear colour that looks exactly like a title drawing nothing.
///
/// So the split is measured, not assumed. Over the captured shader corpus of two retail
/// titles, the attribute parameters' raw words are: `position` 0x000b, `normal` 0x0009,
/// `VertexColour1` 0x0006, `Uv1` 0x000e, `Uv2` 0x010e, `rightVector` 0x020e, `upVector`
/// 0x030e, `tangent` 0x060e, `lightColour` 0x0106. The low byte matches
/// `SceGxmParameterSemantic` exactly (POSITION 11, NORMAL 9, COLOR 6, TEXCOORD 14 -
/// vitasdk `gxm.h`), and the high byte counts 0,1,2,3,6 across names that differ only by
/// their index. A 4/12 split would instead read those indices as 16/32/48/96, which no
/// enumerated semantic index takes.
#[hostcall]
pub(in crate::vita) fn param_get_semantic(ctx: &mut GuestCtx, _st: &mut VitaState, param: Ptr) -> u32 {
    param_semantic_word(ctx, param.addr()) & GXM_SEMANTIC_MASK
}

/// unsigned int sceGxmProgramParameterGetSemanticIndex(const SceGxmProgramParameter *param)
#[hostcall]
pub(in crate::vita) fn param_get_semantic_index(ctx: &mut GuestCtx, _st: &mut VitaState, param: Ptr) -> u32 {
    param_semantic_word(ctx, param.addr()) >> GXM_SEMANTIC_INDEX_SHIFT
}

// --- Sampler state ----------------------------------------------------------

/// The fields of `SceGxmTexture` CONTROL WORD 0, as `(byte offset, bit shift, mask)`.
///
/// Layout from vitasdk `gxm.h struct SceGxmTexture` (permissive, an approved reference). The
/// bitfields are declared LSB-first, so the shifts below are the running sum of the widths
/// above each one:
///
/// ```text
///  bit  0      unk0            bits 14-16  unk1
///  bits 1-2    stride_ext      bits 17-20  mip_count   (stride, if LINEAR_STRIDED)
///  bits 3-5    vaddr_mode      bits 21-26  lod_bias    (stride, if LINEAR_STRIDED)
///  bits 6-8    uaddr_mode      bits 27-28  gamma_mode
///  bit  9      mip_filter      bits 29-30  unk2        (stride_low, if LINEAR_STRIDED)
///  bits 10-11  min_filter      bit  31     format0
///  bits 12-13  mag_filter
/// ```
///
/// # Why these live in the guest's words and not in a host-side shadow
/// They used to live in a shadow map keyed by the texture struct's ADDRESS, on the stated
/// reasoning that a setter should not risk corrupting a struct the guest re-reads. That was
/// wrong in two ways that reinforce each other:
///
/// 1. **A `SceGxmTexture` is 16 bytes the guest owns and COPIES.** This codebase already knows
///    that - `sceGxmSetFragmentTexture` takes the words by value, and one title binds by-value
///    copies. Address-keyed state does not survive a copy, so a copied texture silently got
///    GXM defaults for its wrap modes and bias instead of the originals. A wrong wrap mode is
///    the "colours right, shapes wrong" failure, i.e. visible and hard to attribute.
/// 2. **A getter whose answer lives in host state cannot be a pure field read.** These are
///    pure field reads, and `sceGxmTextureGetLodBias` is the single hottest host call one
///    title makes - 71,298 in a profile window, 66,405 of them from one call site. Reading
///    the guest's own word makes it a load, a shift and a mask over the struct itself.
///
/// # What init writes, and how sure that is
/// Init clears the struct and then writes CLAMP for both address modes, POINT filters, no mip
/// filter, no gamma, LOD bias raw 31 (none), `normalize_mode` 1 and `mip_count` as the count
/// MINUS ONE (see [`mip_count_field`]) - a reading of the driver's behaviour, not a hardware
/// dump of the words. A console run has recorded the init's accept/reject boundaries (sizes,
/// alignments, mip counts, strides; see [`texture_init`]) but not the words themselves.
/// Neither choice is observable through our own setters and getters, which agree with each
/// other either way; it is observable to a title that builds or reads the words itself, and
/// that is the case the hardware's encoding must win.
///
/// - `byte_stride` for a `LINEAR_STRIDED` texture is packed into the mip filter, min filter,
///   mip count, LOD bias and stride-extension fields, which such a texture does not otherwise
///   have - see [`pack_linear_stride`].
/// Control word 3, from vitasdk `gxm.h struct SceGxmTexture` (an approved permissive
/// reference), declared LSB-first:
///
/// ```text
///  bits 0-25   palette_addr      bits 28-30  swizzle_format
///  bits 26-27  lod_min1          bit  31     normalize_mode
/// ```
///
/// # This was off by one, and it was invisible in exactly one direction
/// Both the writer and the reader used bit 29, so a texture WE initialised round-tripped
/// perfectly - `Set` then `Get` agreed, and every test passed. The error only shows on the
/// other path: a texture the GUEST built its own control words for, which is where
/// `report_texture_resolved_from_control_words` fires. There, reading bits 29:31 of a word
/// whose swizzle really sits at 28:30 returns `(swizzle >> 1) | (normalize_mode << 2)` - so
/// ABGR and ARGB both read as ABGR, RGBA and BGRA both read as ARGB, and a set
/// `normalize_mode` adds 4 to whatever came out.
///
/// A wrong SWIZZLE does not drop a texture or make it obviously garbage: it renders the real
/// image with its channels permuted, which is the failure this codebase already warns about at
/// `report_texture_resolved_from_control_words`. It is also the reason to fix the WRITER and
/// not only the reader - the guest may read back the words we wrote, and it should find the
/// field where the hardware puts it.
pub(crate) mod texword3 {
    /// Low bit of the 3-bit `swizzle_format` field.
    pub const SWIZZLE_SHIFT: u32 = 28;
    pub const SWIZZLE_MASK: u32 = 0x7;
    /// `normalize_mode`: set, the texture is sampled with 0..1 coordinates (every init sets it).
    pub const NORMALIZE: u32 = 1 << 31;
}

pub(in crate::vita) mod texword0 {
    /// `(shift, mask)` of each field of control word 0.
    /// The top two bits of a `LINEAR_STRIDED` texture's stride (see [`super::pack_linear_stride`]).
    pub const STRIDE_EXT: (u32, u32) = (1, 0x3);
    pub const VADDR_MODE: (u32, u32) = (3, 0x7);
    pub const UADDR_MODE: (u32, u32) = (6, 0x7);
    pub const MIP_FILTER: (u32, u32) = (9, 0x1);
    pub const MIN_FILTER: (u32, u32) = (10, 0x3);
    pub const MAG_FILTER: (u32, u32) = (12, 0x3);
    pub const MIP_COUNT: (u32, u32) = (17, 0xf);
    pub const LOD_BIAS: (u32, u32) = (21, 0x3f);
    pub const GAMMA_MODE: (u32, u32) = (27, 0x3);
}

/// The raw `lod_bias` that means NO bias (the field is excess-31) - what texture init writes.
pub(in crate::vita) const LOD_BIAS_NONE: u32 = 31;

/// `SCE_GXM_TEXTURE_ADDR_CLAMP`, the address mode every init writes for U and V.
pub(in crate::vita) const SCE_GXM_TEXTURE_ADDR_CLAMP: u32 = 2;

/// The largest `mipCount` a texture init or `sceGxmTextureSetMipmapCount` accepts. Recorded on
/// a real console: 13 succeeds, 14 and 16 fail INVALID_VALUE.
pub(in crate::vita) const MAX_MIP_COUNT: u32 = 13;

/// The largest byte stride `sceGxmTextureInitLinearStrided` accepts: 15 bits of
/// `stride / 4 - 1`. A stride of exactly this many bytes is recorded round-tripping through
/// init and `sceGxmTextureGetStride` on a real console, which is what places the top two bits
/// in `stride_ext` rather than nowhere.
pub(crate) const MAX_PACKED_STRIDE: u32 = 1 << 17;

/// A `LINEAR_STRIDED` texture's byte stride as word-0 bits. There is no stride field: the
/// stride in words minus one, `E`, is spread over four SAMPLER fields that such a texture does
/// not have - E bit 0 in the mip filter, bits 1-2 in the min filter, bits 3-6 in the mip count
/// and bits 7-12 in the LOD bias - and its top two bits, 13-14, in `stride_ext` (vitasdk
/// `gxm.h` names bits 1-2 "Stride extension for a LINEAR_STRIDED texture"). So the stride
/// travels inside the 16 bytes, and a by-value copy of the struct samples at the same pitch as
/// the original.
pub(crate) fn pack_linear_stride(byte_stride: u32) -> u32 {
    let e = (byte_stride >> 2).wrapping_sub(1) & 0x7fff;
    ((e & 1) << texword0::MIP_FILTER.0)
        | (((e >> 1) & 3) << texword0::MIN_FILTER.0)
        | (((e >> 3) & 0xf) << texword0::MIP_COUNT.0)
        | (((e >> 7) & 0x3f) << texword0::LOD_BIAS.0)
        | (((e >> 13) & 3) << texword0::STRIDE_EXT.0)
}

/// Every word-0 bit [`pack_linear_stride`] may set.
pub(in crate::vita) const STRIDE_BITS: u32 = (texword0::MIP_FILTER.1 << texword0::MIP_FILTER.0)
    | (texword0::MIN_FILTER.1 << texword0::MIN_FILTER.0)
    | (texword0::MIP_COUNT.1 << texword0::MIP_COUNT.0)
    | (texword0::LOD_BIAS.1 << texword0::LOD_BIAS.0)
    | (texword0::STRIDE_EXT.1 << texword0::STRIDE_EXT.0);

/// The init-time check on a strided texture's byte stride, shared with
/// `sceGxmTextureSetStride`: a multiple of 4 in `4..=MAX_PACKED_STRIDE`. Recorded on a real
/// console: 2 and 6 fail INVALID_ALIGNMENT, 0 and 131076 fail INVALID_VALUE.
pub(in crate::vita) fn check_byte_stride(byte_stride: u32) -> Result<(), i32> {
    if !byte_stride.is_multiple_of(4) {
        Err(SCE_GXM_ERROR_INVALID_ALIGNMENT)
    } else if !(4..=MAX_PACKED_STRIDE).contains(&byte_stride) {
        Err(SCE_GXM_ERROR_INVALID_VALUE)
    } else {
        Ok(())
    }
}

/// The inverse of [`pack_linear_stride`]: the byte stride a strided texture's word 0 carries.
/// Meaningless for any other type, whose same bits are real sampler state.
pub(crate) fn linear_stride_from_word0(w0: u32) -> u32 {
    let field = |(shift, mask): (u32, u32)| (w0 >> shift) & mask;
    let e = field(texword0::MIP_FILTER)
        | (field(texword0::MIN_FILTER) << 1)
        | (field(texword0::MIP_COUNT) << 3)
        | (field(texword0::LOD_BIAS) << 7)
        | (field(texword0::STRIDE_EXT) << 13);
    (e + 1) * 4
}

/// The mip-count field's encoding: the hardware stores `count - 1`, clamped to the four bits,
/// computed unsigned - so a count of 0 is stored as 15.
pub(in crate::vita) fn mip_count_field(count: u32) -> u32 {
    count.wrapping_sub(1).min(texword0::MIP_COUNT.1)
}

/// The mip count a stored field means: `field + 1`, in four bits - so the 15 a count of 0
/// stores reads back as 0 again. Shared with the renderer, which reads it out of the words.
pub(crate) fn mip_count_of_field(field: u32) -> u32 {
    (field + 1) & texword0::MIP_COUNT.1
}

/// Width and height out of control word 1. SWIZZLED and CUBE textures keep each as a 4-bit
/// log2 (vitasdk `gxm.h` `swizzled_cube`: height at bits 0-3, width at bits 16-19), which is
/// why they only take powers of two; every other type keeps a 12-bit `size - 1` (`generic2`).
pub(crate) fn texture_dims(w1: u32) -> (u32, u32) {
    if pot_type((w1 >> 29) & 0x7) {
        (1 << ((w1 >> 16) & 0xf), 1 << (w1 & 0xf))
    } else {
        (((w1 >> 12) & 0xfff) + 1, (w1 & 0xfff) + 1)
    }
}

/// The size fields of control word 1 for a texture of this type - the inverse of
/// [`texture_dims`]. A power-of-two type's sizes are stored as their log2.
pub(in crate::vita) fn texture_dims_field(type_field: u32, width: u32, height: u32) -> u32 {
    if pot_type(type_field) {
        (height.max(1).ilog2() & 0xf) | ((width.max(1).ilog2() & 0xf) << 16)
    } else {
        (height.saturating_sub(1) & 0xfff) | ((width.saturating_sub(1) & 0xfff) << 12)
    }
}

/// The types whose control word 1 stores log2 sizes, and whose init rejects anything else.
pub(in crate::vita) fn pot_type(type_field: u32) -> bool {
    type_field == TYPE_SWIZZLED || type_field == TYPE_CUBE
}

/// Read one field of a texture's control word 0.
pub(in crate::vita) fn tex_field(ctx: &GuestCtx, texture: u32, (shift, mask): (u32, u32)) -> u32 {
    (ctx.read_u32(texture) >> shift) & mask
}

/// Write one field of a texture's control word 0, leaving every other bit alone.
///
/// The value is MASKED, not asserted: the hardware field is this wide, so a caller passing a
/// wider value gets what the hardware would store. Faithfulness here is "the bits the hardware
/// keeps", not "reject what the guest asked for".
pub(in crate::vita) fn set_tex_field(ctx: &mut GuestCtx, texture: u32, (shift, mask): (u32, u32), value: u32) {
    let w0 = ctx.read_u32(texture);
    ctx.write_u32(texture, (w0 & !(mask << shift)) | ((value & mask) << shift));
}

/// int sceGxmTextureSetUAddrMode[Safe](SceGxmTexture *texture, SceGxmTextureAddrMode mode)
pub(in crate::vita) fn texture_set_u_addr_mode(ctx: &mut GuestCtx) {
    let texture = ctx.arg(0);
    let mode = ctx.arg(1);
    set_tex_field(ctx, texture, texword0::UADDR_MODE, mode);
    ctx.ret(0);
}

/// int sceGxmTextureSetVAddrMode[Safe](SceGxmTexture *texture, SceGxmTextureAddrMode mode)
pub(in crate::vita) fn texture_set_v_addr_mode(ctx: &mut GuestCtx) {
    let texture = ctx.arg(0);
    let mode = ctx.arg(1);
    set_tex_field(ctx, texture, texword0::VADDR_MODE, mode);
    ctx.ret(0);
}

/// int sceGxmTextureSetLodBias(SceGxmTexture *texture, unsigned int bias)
///
/// The raw 6-bit field (31 = no bias). Refused rather than truncated: a NULL texture is
/// INVALID_POINTER, a bias above 63 INVALID_VALUE, and a `LINEAR_STRIDED` texture
/// UNSUPPORTED - those word-0 bits are its byte stride (working-area spec gxm-lod-bias,
/// gxm-lod-min section 3).
pub(in crate::vita) fn texture_set_lod_bias(ctx: &mut GuestCtx) {
    let texture = ctx.arg(0);
    let bias = ctx.arg(1);
    let (_, mask) = texword0::LOD_BIAS;
    if texture == 0 {
        ctx.ret(SCE_GXM_ERROR_INVALID_POINTER as u32);
    } else if is_strided(ctx, texture) {
        ctx.ret(SCE_GXM_ERROR_UNSUPPORTED as u32);
    } else if bias > mask {
        ctx.ret(SCE_GXM_ERROR_INVALID_VALUE as u32);
    } else {
        set_tex_field(ctx, texture, texword0::LOD_BIAS, bias);
        ctx.ret(0);
    }
}

/// Whether `texture` is `LINEAR_STRIDED` (word 1's type field), whose word-0 sampler bits
/// carry its byte stride instead.
pub(in crate::vita) fn is_strided(ctx: &GuestCtx, texture: u32) -> bool {
    (ctx.read_u32(texture + 4) >> 29) & 0x7 == TYPE_LINEAR_STRIDED
}

/// int sceGxmTextureSetMipmapCount(SceGxmTexture *texture, unsigned int mipCount)
///
/// The setter half of the field [`texture_get_mipmap_count`] reads. A title calls it after
/// `sceGxmTextureInitLinear` when it uploads a chain whose length differs from the one the
/// init declared, and the count is what says how many levels the sampler may walk.
///
/// Held to init's own rules: a strided texture has no mip count (those bits are its stride)
/// and is refused UNSUPPORTED, a count above 13 is INVALID_VALUE, and the field stores
/// `count - 1` (see [`mip_count_field`]).
pub(in crate::vita) fn texture_set_mipmap_count(ctx: &mut GuestCtx) {
    let texture = ctx.arg(0);
    let count = ctx.arg(1);
    if (ctx.read_u32(texture + 4) >> 29) & 0x7 == TYPE_LINEAR_STRIDED {
        ctx.ret(SCE_GXM_ERROR_UNSUPPORTED as u32);
        return;
    }
    if count > MAX_MIP_COUNT {
        ctx.ret(SCE_GXM_ERROR_INVALID_VALUE as u32);
        return;
    }
    set_tex_field(ctx, texture, texword0::MIP_COUNT, mip_count_field(count));
    ctx.ret(0);
}

/// The minimum mip LEVEL the sampler may use, which is FOUR BITS SPLIT ACROSS TWO CONTROL
/// WORDS - the one sampler field that is not a run of bits in word 0.
///
/// `psp2/gxm.h`'s `SceGxmTexture` names them: `lod_min0` is control word 2 bits 1:0 (the
/// header calls it "Level of Details higher bits") and `lod_min1` is control word 3 bits
/// 27:26 ("lower bits"). So the value is `(word2 & 3) << 2 | (word3 >> 26) & 3`, and the
/// halves must be written together or the level is silently quartered.
///
/// Word 2's low two bits are free for this because the other 30 hold the texture DATA
/// address, which is 4-byte aligned; the same trick puts word 3's palette address in its
/// top 26. Writing either half therefore has to preserve the rest of its word.
/// Byte offsets of those two control words within a `SceGxmTexture`, and the shift of
/// each half within its word.
pub(in crate::vita) const TEX_WORD2: u32 = 8;
pub(in crate::vita) const TEX_WORD3: u32 = 12;
pub(in crate::vita) const TEX_W2_LOD_MIN_HI_SHIFT: u32 = 0;
pub(in crate::vita) const TEX_W3_LOD_MIN_LO_SHIFT: u32 = 26;

/// int sceGxmTextureSetLodMin(SceGxmTexture *texture, unsigned int lodMin)
///
/// A `LINEAR_STRIDED` texture has no LOD min and is refused UNSUPPORTED (gxm-lod-min spec,
/// section 3).
pub(in crate::vita) fn texture_set_lod_min(ctx: &mut GuestCtx) {
    let texture = ctx.arg(0);
    if is_strided(ctx, texture) {
        ctx.ret(SCE_GXM_ERROR_UNSUPPORTED as u32);
        return;
    }
    // Masked, not asserted, for the reason `set_tex_field` gives: the field is this wide,
    // so a wider value gets what the hardware would keep.
    let lod_min = ctx.arg(1) & 0xf;
    let w2 = ctx.read_u32(texture + TEX_WORD2);
    let w3 = ctx.read_u32(texture + TEX_WORD3);
    ctx.write_u32(
        texture + TEX_WORD2,
        (w2 & !(0x3 << TEX_W2_LOD_MIN_HI_SHIFT)) | ((lod_min >> 2) << TEX_W2_LOD_MIN_HI_SHIFT),
    );
    ctx.write_u32(
        texture + TEX_WORD3,
        (w3 & !(0x3 << TEX_W3_LOD_MIN_LO_SHIFT)) | ((lod_min & 0x3) << TEX_W3_LOD_MIN_LO_SHIFT),
    );
    ctx.ret(0);
}

/// unsigned int sceGxmTextureGetLodMin(const SceGxmTexture *texture)
///
/// Registered alongside the setter rather than left to hard-fail: they are one field, and a
/// getter that disagreed with the setter would be worse than either alone.
///
/// 0 for a `LINEAR_STRIDED` texture, which has no LOD min.
pub(in crate::vita) fn texture_get_lod_min(ctx: &mut GuestCtx) {
    let texture = ctx.arg(0);
    if is_strided(ctx, texture) {
        ctx.ret(0);
        return;
    }
    let hi = (ctx.read_u32(texture + TEX_WORD2) >> TEX_W2_LOD_MIN_HI_SHIFT) & 0x3;
    let lo = (ctx.read_u32(texture + TEX_WORD3) >> TEX_W3_LOD_MIN_LO_SHIFT) & 0x3;
    ctx.ret((hi << 2) | lo);
}

/// int sceGxmTextureSetMinFilter(SceGxmTexture *texture, SceGxmTextureFilter minFilter)
pub(in crate::vita) fn texture_set_min_filter(ctx: &mut GuestCtx) {
    let texture = ctx.arg(0);
    let filter = ctx.arg(1);
    set_tex_field(ctx, texture, texword0::MIN_FILTER, filter);
    ctx.ret(0);
}

/// int sceGxmTextureSetMagFilter(SceGxmTexture *texture, SceGxmTextureFilter magFilter)
pub(in crate::vita) fn texture_set_mag_filter(ctx: &mut GuestCtx) {
    let texture = ctx.arg(0);
    let filter = ctx.arg(1);
    set_tex_field(ctx, texture, texword0::MAG_FILTER, filter);
    ctx.ret(0);
}

/// int sceGxmTextureSetMipFilter(SceGxmTexture *texture, SceGxmTextureMipFilter mipFilter)
///
/// `SceGxmTextureMipFilter` is ALREADY SHIFTED into the control word
/// (`SCE_GXM_TEXTURE_MIP_FILTER_ENABLED = 0x00000200`, i.e. bit 9), unlike
/// `SceGxmTextureFilter`, whose values are a plain 0..3. Shifting a pre-shifted enum again
/// would mask 0x200 down to zero and store "disabled" for every call that asked for enabled -
/// silently, and visible only as absent mip filtering. The two neighbouring setters genuinely
/// do need the shift, which is what makes this worth spelling out.
pub(in crate::vita) fn texture_set_mip_filter(ctx: &mut GuestCtx) {
    let texture = ctx.arg(0);
    let filter = ctx.arg(1);
    let (shift, mask) = texword0::MIP_FILTER;
    set_tex_field(ctx, texture, texword0::MIP_FILTER, (filter >> shift) & mask);
    ctx.ret(0);
}

/// SceGxmTextureMipFilter sceGxmTextureGetMipFilter(const SceGxmTexture *texture)
///
/// The inverse of [`texture_set_mip_filter`]: the enum is the register bits in place, so the
/// field is shifted back up. A fighting title links it (NID from the vitasdk db, called at runtime).
///
/// DISABLED (0) for a `LINEAR_STRIDED` texture, whose bit there is stride.
pub(in crate::vita) fn texture_get_mip_filter(ctx: &mut GuestCtx) {
    let texture = ctx.arg(0);
    let (shift, _) = texword0::MIP_FILTER;
    let v = if is_strided(ctx, texture) {
        0
    } else {
        tex_field(ctx, texture, texword0::MIP_FILTER) << shift
    };
    ctx.ret(v);
}

/// int sceGxmTextureSetGammaMode(SceGxmTexture *texture, SceGxmTextureGammaMode gammaMode)
///
/// The enum's values are already SHIFTED into place in the control word
/// (`SCE_GXM_TEXTURE_GAMMA_BGR = 0x08000000`, i.e. bit 27), so the argument is masked to the
/// field's two bits rather than shifted again.
pub(in crate::vita) fn texture_set_gamma_mode(ctx: &mut GuestCtx, st: &mut VitaState) {
    let texture = ctx.arg(0);
    let gamma = ctx.arg(1);
    let (shift, mask) = texword0::GAMMA_MODE;
    set_tex_field(ctx, texture, texword0::GAMMA_MODE, (gamma >> shift) & mask);
    // The mode itself lives in the word now; this only reports the first one of a run, because a
    // gamma texture is sampled through an sRGB format.
    st.note_texture_gamma(texture, gamma);
    ctx.ret(0);
}

/// void sceGxmSetVertexUniformBuffer / sceGxmSetFragmentUniformBuffer
///     (SceGxmContext *context, unsigned int bufferIndex, const void *bufferData)
///
/// Binds a NON-default uniform buffer for the given stage.
///
/// BOTH stages' bindings are sticky context state, exactly like a stream pointer, and a draw
/// whose program declares a non-default uniform buffer reads the address back to snapshot the
/// buffer's bytes. There are two ways a program then reads them, and the blob says which:
/// through MEMORY LOADS chasing the bound pointer (`VitaState::capture_mem_window`), or out of
/// the SA register file the driver copies the buffer into (`Program::sa_uniform_buffers`).
///
/// The fragment side used to be dropped with a warning, on the reading that a fragment program
/// reading a bound buffer must be doing it with a memory load and would refuse to link
/// (`LinkError::FragmentMemLoad`). That reading was incomplete: the SA-resident shape needs no
/// load at all, and one retail title's fragment programs keep their whole fog/material block
/// there. Recording the address costs one guest word and is what lets such a draw be fed.
pub(in crate::vita) fn set_uniform_buffer(ctx: &mut GuestCtx, stage: &'static str) {
    let context = ctx.arg(0);
    let index = ctx.arg(1);
    let data = ctx.arg(2);
    if stage == "vertex" {
        gxmctx::set_vertex_uniform_buffer(ctx, context, index, data);
    } else {
        gxmctx::set_fragment_uniform_buffer(ctx, context, index, data);
    }
    ctx.ret(0);
}

// --- Texture getters (read back the sticky sampler/format state) -------------

/// unsigned int sceGxmTextureGetMipmapCountUnsafe(const SceGxmTexture *texture)
///
/// The field is `count - 1` (see [`mip_count_of_field`]). The checked spelling answers 0 for a
/// strided texture, whose field holds stride bits; the Unsafe one does not look at the type.
pub(in crate::vita) fn texture_get_mipmap_count(ctx: &mut GuestCtx, checked: bool) {
    let texture = ctx.arg(0);
    let strided = (ctx.read_u32(texture + 4) >> 29) & 0x7 == TYPE_LINEAR_STRIDED;
    let v = if checked && strided {
        0
    } else {
        mip_count_of_field(tex_field(ctx, texture, texword0::MIP_COUNT))
    };
    ctx.ret(v);
}

/// unsigned int sceGxmTextureGetLodBias(const SceGxmTexture *texture)
///
/// 0 for a `LINEAR_STRIDED` texture: those bits are its stride, and the driver hides them.
pub(in crate::vita) fn texture_get_lod_bias(ctx: &mut GuestCtx) {
    let texture = ctx.arg(0);
    let v = if is_strided(ctx, texture) {
        0
    } else {
        tex_field(ctx, texture, texword0::LOD_BIAS)
    };
    ctx.ret(v);
}

/// SceGxmTextureAddrMode sceGxmTextureGetUAddrModeSafe(const SceGxmTexture *texture)
pub(in crate::vita) fn texture_get_u_addr_mode(ctx: &mut GuestCtx) {
    let texture = ctx.arg(0);
    let v = tex_field(ctx, texture, texword0::UADDR_MODE);
    ctx.ret(v);
}

/// SceGxmTextureAddrMode sceGxmTextureGetVAddrModeSafe(const SceGxmTexture *texture)
pub(in crate::vita) fn texture_get_v_addr_mode(ctx: &mut GuestCtx) {
    let texture = ctx.arg(0);
    let v = tex_field(ctx, texture, texword0::VADDR_MODE);
    ctx.ret(v);
}

/// SceGxmTextureFilter sceGxmTextureGetMinFilter(const SceGxmTexture *texture)
///
/// For a `LINEAR_STRIDED` texture the min-filter bits are stride and the MAG filter serves
/// for both, so that is what the driver reports.
pub(in crate::vita) fn texture_get_min_filter(ctx: &mut GuestCtx) {
    let texture = ctx.arg(0);
    let field = if is_strided(ctx, texture) {
        texword0::MAG_FILTER
    } else {
        texword0::MIN_FILTER
    };
    let v = tex_field(ctx, texture, field);
    ctx.ret(v);
}

/// SceGxmTextureFilter sceGxmTextureGetMagFilter(const SceGxmTexture *texture)
pub(in crate::vita) fn texture_get_mag_filter(ctx: &mut GuestCtx) {
    let texture = ctx.arg(0);
    let v = tex_field(ctx, texture, texword0::MAG_FILTER);
    ctx.ret(v);
}

/// SceGxmTextureGammaMode sceGxmTextureGetGammaMode(const SceGxmTexture *texture)
///
/// `SceGxmTextureGammaMode`'s values are already in control-word position
/// (`GAMMA_R = 0x08000000`), so the answer is word 0 masked to the field, UNSHIFTED - the same
/// shape `sceGxmTextureGetMipFilter` would take. See [`texture_set_mip_filter`] for why the
/// neighbouring filter getters are different.
pub(in crate::vita) fn texture_get_gamma_mode(ctx: &mut GuestCtx) {
    let texture = ctx.arg(0);
    let (shift, mask) = texword0::GAMMA_MODE;
    let v = ctx.read_u32(texture) & (mask << shift);
    ctx.ret(v);
}

/// unsigned int sceGxmTextureGetStride(const SceGxmTexture *texture)
///
/// The byte stride of a `LINEAR_STRIDED` texture, and 0 for every other type - not a pitch
/// derived from the width. Only a strided texture HAS a stride in its words.
pub(in crate::vita) fn texture_get_stride(ctx: &mut GuestCtx, st: &mut VitaState) {
    let texture = ctx.arg(0);
    let stride = st.linear_strided_stride(ctx, texture);
    ctx.ret(stride);
}

// --- Color surface getters/setters beyond format ----------------------------

/// void *sceGxmColorSurfaceGetData(const SceGxmColorSurface *surface)
#[hostcall]
pub(in crate::vita) fn color_surface_get_data(ctx: &mut GuestCtx, st: &mut VitaState, surface: u32) -> u32 {
    let data = resolve_color_surface(ctx, st, surface)
        .map(|s| s.data_addr)
        .unwrap_or(0);
    // A getter that answers zero for a surface the title is about to build a texture from makes
    // the title skip the build and bind an uninitialised `SceGxmTexture` - which then samples
    // as a 1x1 zero texel and blacks out whatever pass reads it, a long way from here. Say it
    // once per surface, because "the guest bound a null texture" and "we told the guest its
    // render target has no pixels" are the same event seen from two ends.
    if data == 0 {
        use std::collections::HashSet;
        use std::sync::Mutex;
        static SEEN: Mutex<Option<HashSet<u32>>> = Mutex::new(None);
        let mut g = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        if g.get_or_insert_with(HashSet::new).insert(surface) {
            let thread = st.current_thread().max(0) as u32;
            let frame = st.cur_frame();
            st.faults.record(
                crate::fault::FaultKind::Graphics,
                thread,
                Some(frame),
                format!("{surface:#x}"),
                format!(
                    "gxm surface: sceGxmColorSurfaceGetData({surface:#x}) answered NULL - no colour surface is recorded at that address, called from lr={:#010x}",
                    ctx.regs[14]
                ),
            );
        }
    }
    data
}

/// unsigned int sceGxmColorSurfaceGetStrideInPixels(const SceGxmColorSurface *surface)
#[hostcall]
pub(in crate::vita) fn color_surface_get_stride_in_pixels(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    surface: u32,
) -> u32 {
    resolve_color_surface(ctx, st, surface)
        .map(|s| s.stride_pixels)
        .unwrap_or(0)
}

/// int sceGxmColorSurfaceSetGammaMode(SceGxmColorSurface *surface, SceGxmColorSurfaceGammaMode gammaMode)
#[hostcall]
pub(in crate::vita) fn color_surface_set_gamma_mode(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    surface: u32,
    gamma: u32,
) -> i32 {
    // The buffer this surface writes, recorded beside the pointer so the mode survives the
    // guest describing the same surface through a different struct - see
    // `host_calls::ColorSurfaces`. Read from the struct's own contents first, exactly as
    // `resolve_color_surface` does, so a surface the guest initialised but this table has
    // never seen still contributes its data address.
    //
    // Read ONCE. This setter is called THREE HUNDRED TIMES A FRAME by a baseball title, and
    // every `read_color_surface` is a run of scalar reads across the guest boundary - the
    // browser's most expensive kind of work per unit of usefulness
    // [[vitaslop-count-calls-not-bytes-across-the-guest-boundary]]. Reading it twice for the
    // same call was doubling that for nothing.
    let described = read_color_surface(ctx, surface);
    let data_addr = described
        .as_ref()
        .map(|s| s.data_addr)
        .or_else(|| st.color_surface(surface).map(|s| s.data_addr))
        .unwrap_or(0);
    st.set_color_surface_gamma(surface, data_addr, gamma);
    // Write it into the guest-visible surface struct too, so a scene that resolves its target
    // through `read_color_surface` carries the mode with it. Keeping the mode only in a side
    // table keyed by the SURFACE address loses it the moment the scene is described by its
    // colour surface's CONTENTS - which is how the renderer sees it.
    if let Some(s) = described {
        // Name the DATA address, not the surface struct: the renderer, the chain dump and every
        // diagnostic downstream identify a pass by where its pixels land.
        tracing::debug!(
            target: "vitars::gxm",
            surface = format_args!("{surface:#x}"),
            data = format_args!("{:#x}", s.data_addr),
            gamma = format_args!("{gamma:#x}"),
            size = format_args!("{}x{}", s.width, s.height),
            "colorSurfaceSetGammaMode"
        );
        // >>> SAY WHICH WAY THE MODE WENT.
        // This line used to read "GAMMA-CORRECT writes on the surface ..." for every call,
        // including the ones passing mode 0 - which is the guest turning gamma OFF. So the
        // most common reading of this diagnostic (`mode 0x0` beside the word GAMMA-CORRECT)
        // asserted the opposite of what had happened, on the exact question - does this
        // surface hold encoded bytes - that decides how everything sampling it must decode.
        // Once per (surface data, mode) for the run - see `set_color_surface_gamma`.
        // Keyed on the surface's SIZE and the mode, not its address (a fresh surface every
        // frame is the same fact every frame); the address printed is the first sighting's.
        if crate::rtt_writeback::report_once(
            0x6c00_0000_0000_0000
                ^ ((s.width as u64) << 40)
                ^ ((s.height as u64) << 16)
                ^ gamma as u64,
        ) {
            tracing::info!(
                target: "vitars::status",
                "gxm surface: {} on the surface at data {:#x} ({}x{}), mode {gamma:#x}",
                if gamma != 0 { "GAMMA-CORRECT writes ENABLED" } else { "gamma-correct writes DISABLED (linear)" },
                s.data_addr,
                s.width,
                s.height
            );
        }
        st.set_color_surface(surface, s);
    }
    0
}

// --- Render-target sizing + GPU notification region -------------------------

/// int sceGxmGetRenderTargetMemSize(const SceGxmRenderTargetParams *params,
///     unsigned int *driverMemSize)
/// We emulate no GPU render-target control structures, but a title reads this size to
/// allocate the `driverMemBlock` it hands to `sceGxmCreateRenderTarget`. Return a
/// page-aligned size proportionate to the render-target dimensions (`width` u16 at
/// +4, `height` u16 at +6), so the guest's allocation is plausible and never zero.
/// The block is opaque to us. This is a deliberate proxy, not the driver's exact
/// formula (which is proprietary); the returned block is never interpreted here.
pub(in crate::vita) fn get_render_target_mem_size(ctx: &mut GuestCtx, _st: &mut VitaState) {
    let params = ctx.arg(0);
    let out = ctx.arg(1);
    let wh = ctx.read_u32(params + 4);
    let width = wh & 0xffff;
    let height = (wh >> 16) & 0xffff;
    // ~one control word per 8x8 tile plus a fixed header, page-aligned.
    let tiles = (width.div_ceil(8)) * (height.div_ceil(8));
    let size = (0x1000 + tiles * 16 + 0xfff) & !0xfff;
    ctx.write_u32(out, size);
    ctx.ret(0);
}

/// volatile unsigned int *sceGxmGetNotificationRegion(void)
pub(in crate::vita) fn get_notification_region(ctx: &mut GuestCtx, st: &mut VitaState) {
    let region = st.notification_region();
    ctx.ret(region);
}

// --- Program reflection: default uniform buffer size + pass type ------------

/// unsigned int sceGxmProgramGetDefaultUniformBufferSize(const SceGxmProgram *program)
///
/// The size is the container's `default_uniform_buffer_count` (header +0x64) - a count of
/// 32-bit SA registers - times four. This is NOT bookkeeping we can ignore: a title uses the
/// answer as the LENGTH of the block it memcpys into the buffer
/// `sceGxmReserveVertexDefaultUniformBuffer` handed it, so under-reporting truncates the
/// title's own uniform upload and the shader then reads zeros for everything past the cut.
///
/// This previously read +0x2C, which is the varyings-block offset, not a size: it is a fixed
/// 108 on every program of a title regardless of that program's real uniform block (verified
/// across the whole captured corpus, vertex and fragment). A title given 108 writes exactly 27
/// floats into a buffer whose shader declares up to 74 registers, so its shared camera, light
/// and exposure uniforms never arrive - which is precisely what was observed.
pub(in crate::vita) fn program_get_default_uniform_buffer_size(ctx: &mut GuestCtx, _st: &mut VitaState) {
    let program = ctx.arg(0);
    let size = crate::host_calls::default_uniform_buffer_bytes(ctx, program);
    ctx.ret(size);
}

/// SceGxmPassType sceGxmFragmentProgramGetPassType(const SceGxmFragmentProgram *fp)
///
/// `SCE_GXM_PASS_TYPE_MASK_UPDATE` for a mask-update program; `SCE_GXM_PASS_TYPE_OPAQUE`
/// (0) for every other fragment program, including a handle this patcher never created.
/// The translucent/discard/depth-replace pass types are a property of a guest program's
/// own code (a discard, a depth write), which nothing here reflects - a title branching
/// on those still reads opaque, as it did before the mask-update program existed.
#[hostcall]
pub(in crate::vita) fn fragment_program_get_pass_type(st: &mut VitaState, fragment_program: u32) -> u32 {
    if st.fragment_program_is_mask_update(fragment_program) {
        SCE_GXM_PASS_TYPE_MASK_UPDATE
    } else {
        0
    }
}

/// `SCE_GXM_PASS_TYPE_MASK_UPDATE` (`psp2/gxm.h`).
pub(in crate::vita) const SCE_GXM_PASS_TYPE_MASK_UPDATE: u32 = 0x0600_0000;

// --- Precomputed draw family ------------------------------------------------

/// unsigned int sceGxmGetPrecomputedDrawSize(const SceGxmVertexProgram *vertexProgram)
/// The guest allocates a memblock of this size for a `SceGxmPrecomputedDraw`. The
/// public struct is `SCE_GXM_PRECOMPUTED_DRAW_WORD_COUNT` (11) u32 words = 44 bytes.
#[hostcall]
pub(in crate::vita) fn get_precomputed_draw_size(_vertex_program: u32) -> u32 {
    11 * 4
}

/// int sceGxmPrecomputedDrawInit(SceGxmPrecomputedDraw *precomputedDraw,
///     const SceGxmVertexProgram *vertexProgram, void *memBlock)
#[hostcall]
pub(in crate::vita) fn precomputed_draw_init(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    precomputed: u32,
    vertex_program: u32,
    _mem_block: u32,
) -> i32 {
    st.precomputed_draw_init(ctx, precomputed, vertex_program);
    0
}

/// int sceGxmPrecomputedDrawSetVertexStream(SceGxmPrecomputedDraw *precomputedDraw,
///     unsigned int streamIndex, const void *streamData)
#[hostcall]
pub(in crate::vita) fn precomputed_draw_set_vertex_stream(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    precomputed: u32,
    stream_index: u32,
    stream_data: u32,
) -> i32 {
    st.precomputed_draw_set_stream(ctx, precomputed, stream_index, stream_data);
    0
}

/// void sceGxmPrecomputedDrawSetParams(SceGxmPrecomputedDraw *precomputedDraw,
///     SceGxmPrimitiveType primType, SceGxmIndexFormat indexType, const void
///     *indexData, unsigned int indexCount)
#[hostcall]
pub(in crate::vita) fn precomputed_draw_set_params(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    precomputed: u32,
    prim_type: u32,
    index_type: u32,
    index_data: u32,
    index_count: u32,
) -> i32 {
    st.precomputed_draw_set_params(
        ctx,
        precomputed,
        prim_type,
        index_type,
        index_data,
        index_count,
        0,
    );
    0
}

/// void sceGxmPrecomputedDrawSetParamsInstanced(SceGxmPrecomputedDraw *precomputedDraw,
///     SceGxmPrimitiveType primType, SceGxmIndexFormat indexType, const void *indexData,
///     unsigned int indexCount, unsigned int indexWrap)
///
/// The instanced form of [`precomputed_draw_set_params`], carrying the same extra
/// argument `sceGxmDrawInstanced` takes. The wrap is stored in the bundle (word 10) and
/// applied when the bundle is drawn, exactly as [`draw_instanced`] applies it.
#[hostcall]
pub(in crate::vita) fn precomputed_draw_set_params_instanced(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    precomputed: u32,
    prim_type: u32,
    index_type: u32,
    index_data: u32,
    index_count: u32,
    index_wrap: u32,
) -> i32 {
    tracing::debug!(
        target: "vitars::gxm",
        index_count, index_wrap,
        instances = index_count.checked_div(index_wrap).unwrap_or(1),
        "precomputedDrawSetParamsInstanced"
    );
    st.precomputed_draw_set_params(
        ctx,
        precomputed,
        prim_type,
        index_type,
        index_data,
        index_count,
        index_wrap,
    );
    0
}

/// int sceGxmDrawPrecomputed(SceGxmContext *context, const SceGxmPrecomputedDraw
///     *precomputedDraw): replay the bundled draw into the current scene.
pub(in crate::vita) fn draw_precomputed(ctx: &mut GuestCtx, st: &mut VitaState) {
    let precomputed = ctx.arg(1);
    if let Some(r) = defer_draw(
        ctx,
        st,
        crate::host_calls::DeferredDraw::Precomputed { precomputed },
    ) {
        ctx.ret(r as u32);
        return;
    }
    st.draw_precomputed(ctx, precomputed);
    ctx.ret(0);
}

// --- Precomputed vertex/fragment state family -------------------------------
//
// A precomputed state bundles one shader stage's default uniform buffer + textures
// into a guest struct the game builds once and binds per draw (one title draws
// almost entirely through this path - `sceGxmSetUniformDataF` is never called). The
// state lives IN the guest struct plus a guest-heap arrays block (`vita::gxmstate`),
// so a state the title `memcpy`s keeps working. `Init`/`SetDefaultUniformBuffer`/`SetTexture`
// write the bundle; `sceGxmSetPrecomputed{Vertex,Fragment}State` applies it to the
// context block so `record_draw` snapshots the same uniforms and textures the direct
// path would.

/// unsigned int sceGxmGetPrecomputedVertexStateSize(const SceGxmVertexProgram *program)
/// The size the guest allocates for the state's memBlock. The public struct is
/// SCE_GXM_PRECOMPUTED_VERTEX_STATE_WORD_COUNT (7) u32 words = 0x1C bytes; the state
/// lives in the STRUCT plus an arrays block this engine allocates from the guest heap
/// (`vita::gxmstate`), so the guest's memBlock is bookkeeping we do not consume - its
/// real-driver size is not ours to define, which is why the arrays do not live there.
#[hostcall]
pub(in crate::vita) fn get_precomputed_vertex_state_size(_program: u32) -> u32 {
    7 * 4
}

/// unsigned int sceGxmGetPrecomputedFragmentStateSize(const SceGxmFragmentProgram *program)
/// As above; the fragment state is SCE_GXM_PRECOMPUTED_FRAGMENT_STATE_WORD_COUNT (9)
/// u32 words = 0x24 bytes.
#[hostcall]
pub(in crate::vita) fn get_precomputed_fragment_state_size(_program: u32) -> u32 {
    9 * 4
}

/// int sceGxmPrecomputedVertexStateInit(SceGxmPrecomputedVertexState *state,
///     const SceGxmVertexProgram *vertexProgram, void *memBlock)
#[hostcall]
pub(in crate::vita) fn precomputed_vertex_state_init(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    state: u32,
    vertex_program: u32,
    _mem_block: u32,
) -> i32 {
    st.precomputed_vertex_state_init(ctx, state, vertex_program);
    0
}

/// int sceGxmPrecomputedFragmentStateInit(SceGxmPrecomputedFragmentState *state,
///     const SceGxmFragmentProgram *fragmentProgram, void *memBlock)
#[hostcall]
pub(in crate::vita) fn precomputed_fragment_state_init(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    state: u32,
    fragment_program: u32,
    _mem_block: u32,
) -> i32 {
    st.precomputed_fragment_state_init(ctx, state, fragment_program);
    0
}

/// void sceGxmPrecomputedVertexStateSetDefaultUniformBuffer(state, void *defaultBuffer)
#[hostcall]
pub(in crate::vita) fn precomputed_vertex_state_set_default_uniform_buffer(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    state: u32,
    buffer: u32,
) -> i32 {
    st.precomputed_vertex_state_set_uniform_buffer(ctx, state, buffer);
    0
}

/// void sceGxmPrecomputedFragmentStateSetDefaultUniformBuffer(state, void *defaultBuffer)
#[hostcall]
pub(in crate::vita) fn precomputed_fragment_state_set_default_uniform_buffer(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    state: u32,
    buffer: u32,
) -> i32 {
    st.precomputed_fragment_state_set_uniform_buffer(ctx, state, buffer);
    0
}

/// void *sceGxmPrecomputedVertexStateGetDefaultUniformBuffer(const ...State *state)
#[hostcall]
pub(in crate::vita) fn precomputed_vertex_state_get_default_uniform_buffer(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    state: u32,
) -> u32 {
    st.precomputed_vertex_state_uniform_buffer(ctx, state)
}

/// void *sceGxmPrecomputedFragmentStateGetDefaultUniformBuffer(const ...State *state)
#[hostcall]
pub(in crate::vita) fn precomputed_fragment_state_get_default_uniform_buffer(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    state: u32,
) -> u32 {
    st.precomputed_fragment_state_uniform_buffer(ctx, state)
}

/// int sceGxmPrecomputedVertexStateSetTexture(state, unsigned int textureIndex,
///     const SceGxmTexture *texture)
#[hostcall]
pub(in crate::vita) fn precomputed_vertex_state_set_texture(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    state: u32,
    index: u32,
    texture: u32,
) -> i32 {
    st.precomputed_vertex_state_set_texture(ctx, state, index, texture);
    0
}

/// int sceGxmPrecomputedFragmentStateSetTexture(state, unsigned int textureIndex,
///     const SceGxmTexture *texture)
#[hostcall]
pub(in crate::vita) fn precomputed_fragment_state_set_texture(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    state: u32,
    index: u32,
    texture: u32,
) -> i32 {
    st.precomputed_fragment_state_set_texture(ctx, state, index, texture);
    0
}

/// void sceGxmSetPrecomputedVertexState(SceGxmContext *context,
///     const SceGxmPrecomputedVertexState *precomputedState)
#[hostcall]
pub(in crate::vita) fn set_precomputed_vertex_state(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    _context: u32,
    state: u32,
) -> i32 {
    st.bind_precomputed_vertex_state(ctx, state);
    0
}

/// void sceGxmSetPrecomputedFragmentState(SceGxmContext *context,
///     const SceGxmPrecomputedFragmentState *precomputedState)
#[hostcall]
pub(in crate::vita) fn set_precomputed_fragment_state(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    _context: u32,
    state: u32,
) -> i32 {
    st.bind_precomputed_fragment_state(ctx, state);
    0
}

// --- Depth/stencil surface ---------------------------------------------------
//
// Unlike a colour surface (whose emit words are opaque hardware state, so we keep our
// own tagged mirror), `SceGxmDepthStencilSurface`'s layout IS published in vitasdk
// `gxm.h`: `{ +0x00 zlsControl, +0x04 depthData, +0x08 stencilData, +0x0c
// backgroundDepth (float), +0x10 backgroundControl }`, 0x14 bytes. So these calls write
// the real fields, and a copy of the struct carries its own state with no side table.
//
// Only `zlsControl`'s bit layout is unpublished, and the two force-mode enums give us
// exactly the bits we need: GXM's enums are the raw register bits throughout (a depth
// func is 0x00C00000, a texture type is 0x60000000), and FORCE_LOAD_ENABLED is 0x2 with
// FORCE_STORE_ENABLED 0x4 - adjacent single bits, in the word that controls the Z Load
// Store unit. They are therefore written and read back in place.

pub(in crate::vita) const DS_ZLS_CONTROL: u32 = 0x00;
pub(in crate::vita) const DS_DEPTH_DATA: u32 = 0x04;
pub(in crate::vita) const DS_STENCIL_DATA: u32 = 0x08;
pub(in crate::vita) const DS_BACKGROUND_DEPTH: u32 = 0x0c;
pub(in crate::vita) const DS_BACKGROUND_CONTROL: u32 = 0x10;
/// `SceGxmDepthStencilForceLoadMode` / `ForceStoreMode` occupy these bits of `zlsControl`.
pub(in crate::vita) const DS_FORCE_LOAD_MASK: u32 = 0x0000_0002;
pub(in crate::vita) const DS_FORCE_STORE_MASK: u32 = 0x0000_0004;
/// Bits 0 and 20 of `zlsControl`, set on every enabled surface.
pub(in crate::vita) const DS_ENABLED_BITS: u32 = 0x0010_0001;
/// `strideInSamples / 32 - 1`, eight bits at bit 3.
pub(in crate::vita) const DS_STRIDE_SHIFT: u32 = 3;
pub(in crate::vita) const DS_STRIDE_MASK: u32 = 0xff;
/// `SceGxmDepthStencilSurfaceType` and `SceGxmDepthStencilFormat`, each in its own bits.
pub(in crate::vita) const DS_TYPE_MASK: u32 = 0x0001_1000;
pub(in crate::vita) const DS_FORMAT_MASK: u32 = 0x07EE_E000;
/// `backgroundControl`: stencil in bits 0-7, the background MASK bit 8, and bit 9 always set.
pub(in crate::vita) const DS_BACKGROUND_MASK_BIT: u32 = 1 << 8;
pub(in crate::vita) const DS_BACKGROUND_DEFAULT: u32 = (1 << 9) | DS_BACKGROUND_MASK_BIT;

