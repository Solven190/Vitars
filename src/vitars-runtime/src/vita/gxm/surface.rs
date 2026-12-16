use super::*;
use super::super::gxmctx;
use crate::host_calls::{GuestCtx, VitaState};
use crate::hostcall;


/// int sceGxmDepthStencilSurfaceInit(SceGxmDepthStencilSurface *surface,
///     SceGxmDepthStencilFormat depthStencilFormat, SceGxmDepthStencilSurfaceType
///     surfaceType, unsigned int strideInSamples, void *depthData, void *stencilData)
///
/// Fills the published fields, with the GXM defaults for the background values (a depth
/// clear of 1.0 - the far plane - no background stencil, and the background mask set).
/// `zlsControl` packs (as the driver lays it down): bit 0 and bit 20 set on an enabled
/// surface, the force bits 1-2 clear, `strideInSamples / 32 - 1` in bits 3-10, and the type
/// (mask `0x00011000`) and format (mask `0x07EEE000`) enums in their own bit positions -
/// which is what lets [`depth_stencil_surface_get_format`] answer with the mask alone.
/// A stride that is zero or not a multiple of 32 is INVALID_VALUE.
pub(in crate::vita) fn depth_stencil_surface_init(ctx: &mut GuestCtx, _st: &mut VitaState) {
    let surface = ctx.arg(0);
    let format = ctx.arg(1);
    let surface_type = ctx.arg(2);
    let stride_in_samples = ctx.arg(3);
    let depth_data = ctx.arg(4);
    let stencil_data = ctx.arg(5);
    if surface == 0 {
        ctx.ret(SCE_GXM_ERROR_INVALID_POINTER as u32);
        return;
    }
    if stride_in_samples == 0 || !stride_in_samples.is_multiple_of(32) {
        ctx.ret(SCE_GXM_ERROR_INVALID_VALUE as u32);
        return;
    }
    let zls = DS_ENABLED_BITS
        | ((((stride_in_samples >> 5) - 1) & DS_STRIDE_MASK) << DS_STRIDE_SHIFT)
        | (surface_type & DS_TYPE_MASK)
        | (format & DS_FORMAT_MASK);
    ctx.write_u32(surface + DS_ZLS_CONTROL, zls);
    ctx.write_u32(surface + DS_DEPTH_DATA, depth_data);
    ctx.write_u32(surface + DS_STENCIL_DATA, stencil_data);
    ctx.write_u32(surface + DS_BACKGROUND_DEPTH, 1.0f32.to_bits());
    ctx.write_u32(surface + DS_BACKGROUND_CONTROL, DS_BACKGROUND_DEFAULT);
    ctx.ret(0);
}

/// void sceGxmDepthStencilSurfaceInitDisabled(SceGxmDepthStencilSurface *surface)
///
/// A surface with no depth and no stencil memory: both data pointers zero, which is what
/// every reader of a depth surface already takes as "no depth attachment" (a scene begun
/// with it renders without one, as with a NULL surface pointer). The background values
/// get the same defaults `Init` writes, so a later setter/getter pair behaves identically.
pub(in crate::vita) fn depth_stencil_surface_init_disabled(ctx: &mut GuestCtx, _st: &mut VitaState) {
    let surface = ctx.arg(0);
    if surface != 0 {
        ctx.write_u32(surface + DS_ZLS_CONTROL, 0);
        ctx.write_u32(surface + DS_DEPTH_DATA, 0);
        ctx.write_u32(surface + DS_STENCIL_DATA, 0);
        ctx.write_u32(surface + DS_BACKGROUND_DEPTH, 1.0f32.to_bits());
        ctx.write_u32(surface + DS_BACKGROUND_CONTROL, DS_BACKGROUND_DEFAULT);
    }
    ctx.ret(0);
}

/// float sceGxmDepthStencilSurfaceGetBackgroundDepth(const SceGxmDepthStencilSurface *surface)
#[hostcall]
pub(in crate::vita) fn depth_stencil_surface_get_background_depth(ctx: &mut GuestCtx, surface: u32) -> f32 {
    if surface == 0 {
        0.0
    } else {
        f32::from_bits(ctx.read_u32(surface + DS_BACKGROUND_DEPTH))
    }
}

/// The `zlsControl` or `backgroundControl` word of a surface, or 0 for NULL - the getters of a
/// NULL surface answer 0 rather than fault.
pub(in crate::vita) fn ds_word(ctx: &GuestCtx, surface: u32, offset: u32) -> u32 {
    if surface == 0 {
        0
    } else {
        ctx.read_u32(surface + offset)
    }
}

/// SceBool sceGxmDepthStencilSurfaceGetBackgroundMask(const SceGxmDepthStencilSurface *surface)
#[hostcall]
pub(in crate::vita) fn depth_stencil_surface_get_background_mask(ctx: &mut GuestCtx, surface: u32) -> u32 {
    (ds_word(ctx, surface, DS_BACKGROUND_CONTROL) & DS_BACKGROUND_MASK_BIT) >> 8
}

/// void sceGxmDepthStencilSurfaceSetBackgroundMask(SceGxmDepthStencilSurface *surface, SceBool mask)
#[hostcall]
pub(in crate::vita) fn depth_stencil_surface_set_background_mask(
    ctx: &mut GuestCtx,
    surface: u32,
    mask: u32,
) -> i32 {
    if surface != 0 {
        let w = ctx.read_u32(surface + DS_BACKGROUND_CONTROL) & !DS_BACKGROUND_MASK_BIT;
        ctx.write_u32(
            surface + DS_BACKGROUND_CONTROL,
            w | if mask != 0 { DS_BACKGROUND_MASK_BIT } else { 0 },
        );
    }
    0
}

/// unsigned char sceGxmDepthStencilSurfaceGetBackgroundStencil(const SceGxmDepthStencilSurface *surface)
#[hostcall]
pub(in crate::vita) fn depth_stencil_surface_get_background_stencil(
    ctx: &mut GuestCtx,
    surface: u32,
) -> u32 {
    ds_word(ctx, surface, DS_BACKGROUND_CONTROL) & 0xff
}

/// SceGxmDepthStencilForceLoadMode sceGxmDepthStencilSurfaceGetForceLoadMode(surface): the
/// enum is the bit in place.
#[hostcall]
pub(in crate::vita) fn depth_stencil_surface_get_force_load_mode(ctx: &mut GuestCtx, surface: u32) -> u32 {
    ds_word(ctx, surface, DS_ZLS_CONTROL) & DS_FORCE_LOAD_MASK
}

/// SceGxmDepthStencilForceStoreMode sceGxmDepthStencilSurfaceGetForceStoreMode(surface)
#[hostcall]
pub(in crate::vita) fn depth_stencil_surface_get_force_store_mode(ctx: &mut GuestCtx, surface: u32) -> u32 {
    ds_word(ctx, surface, DS_ZLS_CONTROL) & DS_FORCE_STORE_MASK
}

/// SceGxmDepthStencilFormat sceGxmDepthStencilSurfaceGetFormat(surface): the format enum,
/// which `zlsControl` keeps in its own bit positions.
#[hostcall]
pub(in crate::vita) fn depth_stencil_surface_get_format(ctx: &mut GuestCtx, surface: u32) -> u32 {
    ds_word(ctx, surface, DS_ZLS_CONTROL) & DS_FORMAT_MASK
}

/// unsigned int sceGxmDepthStencilSurfaceGetStrideInSamples(surface)
#[hostcall]
pub(in crate::vita) fn depth_stencil_surface_get_stride_in_samples(ctx: &mut GuestCtx, surface: u32) -> u32 {
    // Expression-bodied: `#[hostcall]` inlines this, so an early `return` would leave the wrapper.
    if surface == 0 {
        0
    } else {
        (((ds_word(ctx, surface, DS_ZLS_CONTROL) >> DS_STRIDE_SHIFT) & DS_STRIDE_MASK) + 1) * 32
    }
}

/// SceBool sceGxmDepthStencilSurfaceIsEnabled(surface): any format bits at all.
#[hostcall]
pub(in crate::vita) fn depth_stencil_surface_is_enabled(ctx: &mut GuestCtx, surface: u32) -> u32 {
    u32::from(ds_word(ctx, surface, DS_ZLS_CONTROL) & DS_FORMAT_MASK != 0)
}

/// void sceGxmDepthStencilSurfaceSetBackgroundDepth(SceGxmDepthStencilSurface *surface,
///     float backgroundDepth)
#[hostcall]
pub(in crate::vita) fn depth_stencil_surface_set_background_depth(
    ctx: &mut GuestCtx,
    _st: &mut VitaState,
    surface: u32,
    background_depth: f32,
) -> i32 {
    // Once per distinct value: the depth a scene CLEARS to is a float ARGUMENT (s0), and a
    // wrong one is silent - cleared to 0.0 under a LESS test, every draw of the pass fails and
    // the world renders as its sky alone. `r1` beside it says whether the caller passed the
    // value in a core register instead.
    if crate::rtt_writeback::report_once(0x6c00_0000_0000_0000 ^ background_depth.to_bits() as u64) {
        tracing::info!(
            target: "vitars::status",
            "gxm depth: sceGxmDepthStencilSurfaceSetBackgroundDepth({surface:#x}, {background_depth}) - s0 {:#010x}, r1 {:#010x}",
            ctx.vfp[0],
            ctx.regs[1]
        );
    }
    ctx.write_u32(surface + DS_BACKGROUND_DEPTH, background_depth.to_bits());
    0
}

/// void sceGxmDepthStencilSurfaceSetBackgroundStencil(SceGxmDepthStencilSurface
///     *surface, unsigned char backgroundStencil)
///
/// The value lands in the low byte of `backgroundControl`. That byte position is an
/// inference (the struct field is published, its bit layout is not), but a stencil value
/// is eight bits wide and this word exists to carry it; the matching getter reads the
/// same byte, so a title that sets and reads back sees exactly what it wrote.
#[hostcall]
pub(in crate::vita) fn depth_stencil_surface_set_background_stencil(
    ctx: &mut GuestCtx,
    _st: &mut VitaState,
    surface: u32,
    background_stencil: u32,
) -> i32 {
    let w = ctx.read_u32(surface + DS_BACKGROUND_CONTROL);
    ctx.write_u32(
        surface + DS_BACKGROUND_CONTROL,
        (w & !0xff) | (background_stencil & 0xff),
    );
    0
}

/// void sceGxmDepthStencilSurfaceSetForceLoadMode(SceGxmDepthStencilSurface *surface,
///     SceGxmDepthStencilForceLoadMode forceLoad)
#[hostcall]
pub(in crate::vita) fn depth_stencil_surface_set_force_load_mode(
    ctx: &mut GuestCtx,
    _st: &mut VitaState,
    surface: u32,
    force_load: u32,
) -> i32 {
    let w = ctx.read_u32(surface + DS_ZLS_CONTROL);
    ctx.write_u32(
        surface + DS_ZLS_CONTROL,
        (w & !DS_FORCE_LOAD_MASK) | (force_load & DS_FORCE_LOAD_MASK),
    );
    0
}

/// void sceGxmDepthStencilSurfaceSetForceStoreMode(SceGxmDepthStencilSurface *surface,
///     SceGxmDepthStencilForceStoreMode forceStore)
#[hostcall]
pub(in crate::vita) fn depth_stencil_surface_set_force_store_mode(
    ctx: &mut GuestCtx,
    _st: &mut VitaState,
    surface: u32,
    force_store: u32,
) -> i32 {
    let w = ctx.read_u32(surface + DS_ZLS_CONTROL);
    ctx.write_u32(
        surface + DS_ZLS_CONTROL,
        (w & !DS_FORCE_STORE_MASK) | (force_store & DS_FORCE_STORE_MASK),
    );
    0
}

// --- Back-face render state --------------------------------------------------

/// void sceGxmSetBackDepthWriteEnable(SceGxmContext *context, SceGxmDepthWriteMode enable)
#[hostcall]
pub(in crate::vita) fn set_back_depth_write_enable(
    ctx: &mut GuestCtx,
    _st: &mut VitaState,
    context: u32,
    enable: u32,
) -> i32 {
    gxmctx::set(ctx, context, gxmctx::off::BACK_DEPTH_WRITE, enable);
    0
}

/// void sceGxmSetBackPolygonMode(SceGxmContext *context, SceGxmPolygonMode mode)
#[hostcall]
pub(in crate::vita) fn set_back_polygon_mode(
    ctx: &mut GuestCtx,
    _st: &mut VitaState,
    context: u32,
    mode: u32,
) -> i32 {
    gxmctx::set(ctx, context, gxmctx::off::BACK_POLYGON_MODE, mode);
    0
}

// --- Occlusion queries -------------------------------------------------------

/// int sceGxmSetVisibilityBuffer(SceGxmContext *context, void *bufferBase,
///     unsigned int stridePerCore)
#[hostcall]
pub(in crate::vita) fn set_visibility_buffer(
    st: &mut VitaState,
    _context: u32,
    base: u32,
    stride_per_core: u32,
) -> i32 {
    st.set_visibility_buffer(base, stride_per_core);
    0
}

/// void sceGxmSetFrontVisibilityTestEnable(SceGxmContext *context,
///     SceGxmVisibilityTestMode enable)
#[hostcall]
pub(in crate::vita) fn set_front_visibility_test_enable(
    ctx: &mut GuestCtx,
    _st: &mut VitaState,
    context: u32,
    enable: u32,
) -> i32 {
    gxmctx::set(
        ctx,
        context,
        gxmctx::off::FRONT_VISIBILITY_TEST_ENABLE,
        enable,
    );
    0
}

/// void sceGxmSetFrontVisibilityTestIndex(SceGxmContext *context, unsigned int index)
#[hostcall]
pub(in crate::vita) fn set_front_visibility_test_index(
    ctx: &mut GuestCtx,
    _st: &mut VitaState,
    context: u32,
    index: u32,
) -> i32 {
    gxmctx::set(
        ctx,
        context,
        gxmctx::off::FRONT_VISIBILITY_TEST_INDEX,
        index,
    );
    0
}

/// void sceGxmSetFrontVisibilityTestOp(SceGxmContext *context, SceGxmVisibilityTestOp op)
#[hostcall]
pub(in crate::vita) fn set_front_visibility_test_op(
    ctx: &mut GuestCtx,
    _st: &mut VitaState,
    context: u32,
    op: u32,
) -> i32 {
    gxmctx::set(ctx, context, gxmctx::off::FRONT_VISIBILITY_TEST_OP, op);
    0
}

/// void sceGxmSetBackVisibilityTest{Enable,Index,Op}(SceGxmContext *context, unsigned int v)
///
/// The back-face twins of the three front setters. Kept on the host per context rather than in
/// the context block, whose layout is fixed and shared with the inline forms. `field`: 0 enable,
/// 1 index, 2 op. First called by a 2011 adventure title at boot.
pub(in crate::vita) fn set_back_visibility_test(ctx: &mut GuestCtx, st: &mut VitaState, field: usize) {
    let (context, value) = (ctx.arg(0), ctx.arg(1));
    st.set_back_visibility_test(context, field, value);
    ctx.ret(0);
}

// --- Unmapping ---------------------------------------------------------------

/// int sceGxmUnmapMemory(void *base) / sceGxmUnmapVertexUsseMemory(void *base) /
/// sceGxmUnmapFragmentUsseMemory(void *base)
///
/// The guest's pages already ARE the memory the capture reads, so mapping is a no-op -
/// but unmapping is not, because the guest may now reuse those pages for anything, and a
/// texture snapshot cached against them would be sampled as if it were still a texture.
#[hostcall]
pub(in crate::vita) fn unmap_memory(st: &mut VitaState, base: u32) -> i32 {
    st.gxm_unmap(base)
}

/// int sceGxmSetYuvProfile(SceGxmContext *context, unsigned int index, SceGxmYuvProfile profile)
///
/// Which conversion the context's YUV slot `index` (0 = `CSC0`, 1 = `CSC1`) applies: BT.601 or
/// BT.709, studio or full range. Read by every YUV texture whose swizzle names that slot.
#[hostcall]
pub(in crate::vita) fn set_yuv_profile(
    _ctx: &mut GuestCtx,
    st: &mut VitaState,
    _context: u32,
    index: u32,
    profile: u32,
) -> i32 {
    if index > 1 || profile > 3 {
        SCE_GXM_ERROR_INVALID_VALUE
    } else {
        st.yuv_profiles[index as usize] = profile;
        tracing::debug!(target: "vitars::gxm", index, profile, "sceGxmSetYuvProfile");
        0
    }
}

// --- Colour surface: scale mode + data rebind --------------------------------

/// SceGxmColorSurfaceScaleMode sceGxmColorSurfaceGetScaleMode(const SceGxmColorSurface *surface)
#[hostcall]
pub(in crate::vita) fn color_surface_get_scale_mode(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    surface: u32,
) -> u32 {
    resolve_color_surface(ctx, st, surface)
        .map(|s| s.scale_mode)
        .unwrap_or(0)
}

/// void sceGxmColorSurfaceSetScaleMode(SceGxmColorSurface *surface, SceGxmColorSurfaceScaleMode mode)
/// Written into the guest struct and the address table, like `SetFormat`: the scene's render
/// target reads the mode off the surface it is begun with (MSAA_DOWNSCALE resolves on store).
#[hostcall]
pub(in crate::vita) fn color_surface_set_scale_mode(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    surface: u32,
    mode: u32,
) -> i32 {
    match resolve_color_surface(ctx, st, surface) {
        Some(mut s) => {
            s.scale_mode = mode;
            report_color_surface_scale_mode(s.data_addr, mode);
            write_color_surface(ctx, surface, &s);
            st.set_color_surface(surface, s);
            0
        }
        None => SCE_GXM_ERROR_INVALID_POINTER,
    }
}

/// int sceGxmColorSurfaceSetData(SceGxmColorSurface *surface, void *data)
///
/// Rebinds where the surface renders to. Written into BOTH the guest struct (so a copy
/// of the surface resolves to the new address) and the address table, because a scene
/// begun after this must be captured against the new buffer - a title double-buffers by
/// calling exactly this between frames, and missing it renders every frame into one.
#[hostcall]
pub(in crate::vita) fn color_surface_set_data(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    surface: u32,
    data: u32,
) -> i32 {
    match resolve_color_surface(ctx, st, surface) {
        Some(mut s) => {
            s.data_addr = data;
            write_color_surface(ctx, surface, &s);
            st.set_color_surface(surface, s);
            0
        }
        None => {
            tracing::warn!(
                target: "vitars::gxm",
                surface = format_args!("{surface:#x}"),
                data = format_args!("{data:#x}"),
                "colorSurfaceSetData on a surface never initialised here - the new render \
                 target is NOT recorded"
            );
            // SCE_GXM_ERROR_INVALID_VALUE.
            0x8021_0000u32 as i32
        }
    }
}

// --- Program reflection: type + find-by-semantic ------------------------------

/// SceGxmProgramType sceGxmProgramGetType(const SceGxmProgram *program)
///
/// Bit 0 of the byte at header +0x14 selects the stage (set = fragment). This is the
/// same field, at the same offset, that the clean-room GXP container parser keys its
/// own vertex/fragment decision off, so the two cannot disagree.
#[hostcall]
pub(in crate::vita) fn program_get_type(ctx: &mut GuestCtx, _st: &mut VitaState, program: u32) -> u32 {
    // SCE_GXM_VERTEX_PROGRAM = 0, SCE_GXM_FRAGMENT_PROGRAM = 1.
    ctx.read_u32(program.wrapping_add(0x14)) & 1
}

/// SceGxmFragmentProgramInputs sceGxmProgramGetFragmentProgramInputs(const SceGxmProgram *program)
///
/// The interpolants a fragment program reads, as flags: POSITION 0x1, FOG 0x2, COLOR0 0x4,
/// COLOR1 0x8, TEXCOORDn `0x10 << n`, SPRITECOORD 0x4000; 0 for a vertex program. Read out of the
/// program's own varying descriptors - the block at header +0x2C (self-relative), whose u16 at
/// +0x0C counts the 16-byte descriptors that the self-relative offset at +0x10 points to. Each
/// descriptor's `attribute_info` names up to two inputs: its semantic nibble (bits 12..15 - the
/// same field `vitars_shader`'s container parser decodes a varying's usage from, 0..9
/// texcoords, 0xA COLOR0, 0xB COLOR1, 0xC FOG, 0xD POSITION, 0xF none, with bit 30 making it a
/// sprite coordinate) and a texcoord nibble (bits 0..3, 0xF none, bit 10 making it a sprite
/// coordinate). The mapping is read from a reimplementation; the semantic nibble agrees with
/// this project's own measured decode.
#[hostcall]
pub(in crate::vita) fn program_get_fragment_program_inputs(
    ctx: &mut GuestCtx,
    _st: &mut VitaState,
    program: u32,
) -> u32 {
    fragment_program_inputs(ctx, program)
}

/// The SPRITECOORD flag in the [`program_get_fragment_program_inputs`] answer.
pub(in crate::vita) const FRAGMENT_INPUT_SPRITECOORD: u32 = 0x4000;

/// The fragment-inputs reflection itself, shared with
/// [`program_is_sprite_coord_used`].
pub(in crate::vita) fn fragment_program_inputs(ctx: &mut GuestCtx, program: u32) -> u32 {
    const SPRITECOORD: u32 = FRAGMENT_INPUT_SPRITECOORD;
    let texcoord = |n: u32| 0x10u32 << n;
    if program == 0 || ctx.read_u32(program.wrapping_add(0x14)) & 1 == 0 {
        0
    } else {
        let varyings = program
            .wrapping_add(0x2c)
            .wrapping_add(ctx.read_u32(program.wrapping_add(0x2c)));
        let count = ctx.read_u32(varyings.wrapping_add(0x0c)) & 0xffff;
        let rel = ctx.read_u32(varyings.wrapping_add(0x10));
        let table = varyings.wrapping_add(0x10).wrapping_add(rel);
        let mut flags = 0;
        for i in 0..if rel == 0 { 0 } else { count } {
            let info = ctx.read_u32(table.wrapping_add(i * 16));
            let a = info & 0xf;
            if a != 0xf {
                flags |= if info & 0x400 != 0 {
                    SPRITECOORD
                } else if a <= 9 {
                    texcoord(a)
                } else {
                    0
                };
            }
            let b = (info >> 12) & 0xf;
            if b != 0xf {
                flags |= if info & 0x4000_0000 != 0 {
                    SPRITECOORD
                } else {
                    match b {
                        0..=9 => texcoord(b),
                        0xa => 0x4,
                        0xb => 0x8,
                        0xc => 0x2,
                        0xd => 0x1,
                        _ => 0,
                    }
                };
            }
        }
        flags
    }
}

/// unsigned int sceGxmProgramGetSize(const SceGxmProgram *program)
///
/// The container header's own `size` field (+0x08), which is the length in bytes of the
/// program blob - what a title reads before copying a program it has just been handed.
/// Not derived from anything we know about the program: the header states it, and a
/// value computed some other way could disagree with the bytes the guest owns.
#[hostcall]
pub(in crate::vita) fn program_get_size(ctx: &mut GuestCtx, _st: &mut VitaState, program: u32) -> u32 {
    ctx.read_u32(program.wrapping_add(0x08))
}

/// const SceGxmProgramParameter *sceGxmProgramFindParameterBySemantic(
///     const SceGxmProgram *program, SceGxmParameterSemantic semantic, unsigned int index)
///
/// (and its `_`-prefixed export, the same function.) The counterpart of
/// `sceGxmProgramFindParameterByName` for a title that builds its vertex-attribute array
/// from semantics rather than names. Walks the same parameter table and returns the first
/// entry whose packed semantic word matches - the semantic in the LOW byte, its index in the
/// high one (see [`param_get_semantic`]). Null when nothing matches, which is what the API
/// returns and what a caller tests for - and for `SCE_GXM_PARAMETER_SEMANTIC_NONE`, which
/// names no parameter (every non-attribute carries a zero semantic word).
#[hostcall]
pub(in crate::vita) fn find_parameter_by_semantic(
    ctx: &mut GuestCtx,
    _st: &mut VitaState,
    program: u32,
    semantic: u32,
    index: u32,
) -> u32 {
    let count = if semantic == 0 {
        0
    } else {
        ctx.read_u32(program.wrapping_add(0x24))
    };
    let base = program
        .wrapping_add(0x28)
        .wrapping_add(ctx.read_u32(program.wrapping_add(0x28)));
    let want = (semantic & GXM_SEMANTIC_MASK) | ((index & 0xff) << GXM_SEMANTIC_INDEX_SHIFT);
    (0..count)
        .map(|i| base.wrapping_add(i.wrapping_mul(16)))
        .find(|&p| param_semantic_word(ctx, p) == want)
        .unwrap_or(0)
}

/// int sceGxmRenderTargetGetDriverMemBlock(const SceGxmRenderTarget *renderTarget,
///     SceUID *driverMemBlock)
///
/// Hands back the UID the guest supplied in `SceGxmRenderTargetParams::driverMemBlock`
/// (+0x10 of that struct), so a title that frees the block it allocated frees the right
/// one. A target created with `SCE_UID_INVALID_UID` (sceGxm allocates its own) reads
/// back exactly that, which is the signal not to free anything.
#[hostcall]
pub(in crate::vita) fn render_target_get_driver_mem_block(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    render_target: u32,
    out: Ptr,
) -> i32 {
    if out.is_null() {
        // SCE_GXM_ERROR_INVALID_POINTER.
        0x8021_0004u32 as i32
    } else {
        ctx.write_u32(out.addr(), st.render_target_mem_block(render_target));
        0
    }
}

// --- Vertex-stage textures, cube-arbitrary init, palettes ---------------------

/// int _sceGxmSetVertexTexture(SceGxmContext *context, unsigned int textureIndex,
///     const SceGxmTexture *texture)
///
/// Binds a texture to a VERTEX-stage sampler (vertex texture fetch: displacement maps,
/// per-instance data tables, a vector canvas whose control points ARE texels).
///
/// The binding is recorded and travels with the draw in its own list, decoded by the same
/// `snapshot_bound_textures` the fragment stage uses so the two stages can never decode one
/// texture differently. It is a separate list because the two stages number their sampler
/// units INDEPENDENTLY - binding the fragment stage's texture here does not shade a surface
/// wrongly, it draws a different mesh.
pub(in crate::vita) fn set_vertex_texture(ctx: &mut GuestCtx, st: &mut VitaState) {
    let unit = ctx.arg(1);
    let texture = ctx.arg(2);
    st.bind_vertex_texture(ctx, unit, texture);
    ctx.ret(0);
}

/// int sceGxmTextureSetPalette(SceGxmTexture *texture, const void *paletteData)
///
/// Points a paletted (P8/P4) texture at its colour table.
///
/// # The pointer is written into CONTROL WORD 3, where the hardware keeps it
/// vitasdk's `SceGxmTexture` declares control word 3's low field as `palette_addr : 26` and
/// its `sceGxmTextureGetPalette` shifts that field left by six - the palette is 64-byte
/// aligned, so the six bits are not lost. Keeping the pointer ONLY in a host-side map keyed by
/// the `SceGxmTexture *` was the shape that could not follow a struct COPY, and copying the
/// struct is how the title that needed this binds every one of its paletted textures: the
/// capture then saw a paletted format with no table and dropped the binding.
///
/// The host map is kept beside it, because it is what a `Get` can answer for a texture whose
/// words were never ours to write.
#[hostcall]
pub(in crate::vita) fn texture_set_palette(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    texture: u32,
    palette: u32,
) -> i32 {
    report_unaligned_palette(texture, palette);
    if texture != 0 {
        let w3 = ctx.read_u32(texture.wrapping_add(12));
        let field = (palette >> 6) & 0x03ff_ffff;
        ctx.write_u32(texture.wrapping_add(12), (w3 & !0x03ff_ffffu32) | field);
    }
    st.set_texture_palette(texture, palette);
    0
}

/// `void *sceGxmTextureGetPalette(const SceGxmTexture *texture)`
///
/// The inverse of [`texture_set_palette`], and it reads the same two places that one
/// writes, in the same order of trust: the host-side map first, because it holds the
/// pointer EXACTLY as the guest gave it, and control word 3 otherwise, because a texture
/// whose words the guest wrote itself (or COPIED from another struct) was never in the map.
/// The word's field is `palette_addr : 26` for a 64-byte-aligned table, so recovering the
/// address is a shift back up by six - which is why an unaligned pointer is reported when
/// it is SET rather than silently rounded here.
#[hostcall]
pub(in crate::vita) fn texture_get_palette(ctx: &mut GuestCtx, st: &mut VitaState, texture: u32) -> u32 {
    let recorded = st.texture_palette(texture);
    if recorded != 0 {
        recorded
    } else if texture != 0 {
        (ctx.read_u32(texture.wrapping_add(12)) & 0x03ff_ffff) << 6
    } else {
        0
    }
}

/// Say - once - that a palette pointer is not 64-byte aligned, so control word 3's 26-bit
/// field cannot carry it exactly. GXM requires the alignment; a title that broke it would have
/// its low bits silently dropped, which is worth a line rather than a wrong table.
pub(in crate::vita) fn report_unaligned_palette(texture: u32, palette: u32) {
    static REPORTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if palette.is_multiple_of(64) || REPORTED.swap(true, std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    tracing::warn!(
        target: "vitars::gxm",
        texture = format_args!("{texture:#x}"),
        palette = format_args!("{palette:#x}"),
        "sceGxmTextureSetPalette was given a palette that is NOT 64-byte aligned - control word 3's 26-bit field cannot represent its low six bits, so a copy of this texture will read a palette up to 63 bytes below the one that was set"
    );
}

// --- Precomputed: whole-array setters and non-default uniform buffers ---------

/// int sceGxmPrecomputedDrawSetAllVertexStreams(SceGxmPrecomputedDraw *precomputedDraw,
///     const void *const *streamDataArray)
pub(in crate::vita) fn precomputed_draw_set_all_vertex_streams(ctx: &mut GuestCtx, st: &mut VitaState) {
    let precomputed = ctx.arg(0);
    let array = ctx.arg(1);
    st.precomputed_draw_set_all_streams(ctx, precomputed, array);
    ctx.ret(0);
}

/// int sceGxmPrecomputedFragmentStateSetAllTextures(SceGxmPrecomputedFragmentState
///     *precomputedState, const SceGxmTexture *textureArray)
#[hostcall]
pub(in crate::vita) fn precomputed_fragment_state_set_all_textures(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    state: u32,
    array: u32,
) -> i32 {
    st.precomputed_fragment_state_set_all_textures(ctx, state, array);
    0
}

/// int sceGxmPrecomputedVertexStateSetAllTextures(SceGxmPrecomputedVertexState
///     *precomputedState, const SceGxmTexture *textures)
#[hostcall]
pub(in crate::vita) fn precomputed_vertex_state_set_all_textures(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    state: u32,
    array: u32,
) -> i32 {
    st.precomputed_vertex_state_set_all_textures(ctx, state, array);
    0
}

/// int sceGxmPrecomputed{Vertex,Fragment}StateSetUniformBuffer(state,
///     unsigned int bufferIndex, const void *bufferData)
/// int sceGxmPrecomputed{Vertex,Fragment}StateSetAllUniformBuffers(state,
///     const void *const *bufferDataArray)
///
/// These bind NON-default uniform buffers into a precomputed state - the same thing
/// `sceGxmSetVertexUniformBuffer` does on the direct path, and with the same limit: a
/// draw carries only the DEFAULT uniform buffer, so a shader reading buffer index N
/// reads nothing. Recording the pointer would not change that, so what matters is that
/// the gap is stated rather than the call quietly succeeding.
pub(in crate::vita) fn precomputed_state_set_uniform_buffer(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    stage: &'static str,
    all: bool,
) {
    // Both stages' bindings are recorded and applied at bind time, because a recompiled
    // program reads them either through MEMORY LOADS chasing the pointer
    // (`VitaState::capture_mem_window`) or straight out of the SA register file the driver
    // copies the buffer into (`Program::sa_uniform_buffers`). The ALL form reads one pointer
    // per possible index; a slot the guest's (shorter) array did not cover is only ever
    // consumed if the program declares that buffer index, in which case the array covered it.
    let state = ctx.arg(0);
    if all {
        // ONE read of the array and ONE write of the table - see
        // `VitaState::precomputed_state_set_all_nondefault_uniform_buffers` for why the
        // per-index loop this replaces was the largest block of boundary crossings in a
        // football-title frame.
        st.precomputed_state_set_all_nondefault_uniform_buffers(ctx, state, stage, ctx.arg(1));
    } else {
        let (index, data) = (ctx.arg(1), ctx.arg(2));
        st.precomputed_state_set_nondefault_uniform_buffer(ctx, state, stage, index, data);
    }
    ctx.ret(0);
}

#[cfg(test)]
pub(crate) mod program_reflection_tests {
    use crate::host_calls::VitaState;
    use crate::nid::gxm as g;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// Guest address the synthetic `SceGxmProgramParameter` sits at. Word-aligned and
    /// away from 0 so a bug that reads the wrong base shows up as a mismatch.
    pub(crate) const PARAM: u32 = 0x40;

    /// `sceGxmProgramGetFragmentProgramInputs` over a synthetic fragment program with three
    /// varying descriptors: one naming TEXCOORD1 by its semantic nibble and TEXCOORD0 by its
    /// texcoord nibble, one naming COLOR0, and one sprite coordinate. A vertex program has none.
    #[test]
    fn fragment_program_inputs_are_read_from_the_varying_descriptors() {
        const PROG: u32 = 0x100;
        let mut bytes = vec![0u8; 4096];
        let put = |b: &mut Vec<u8>, at: u32, v: u32| {
            b[at as usize..at as usize + 4].copy_from_slice(&v.to_le_bytes())
        };
        put(&mut bytes, PROG + 0x14, 1);
        put(&mut bytes, PROG + 0x2c, 0x200 - (PROG + 0x2c));
        put(&mut bytes, 0x200 + 0x0c, 3);
        put(&mut bytes, 0x200 + 0x10, 0x300 - 0x210);
        for (i, info) in [0x2cc0_1100u32, 0x0000_af0f, 0x4000_0f0f]
            .into_iter()
            .enumerate()
        {
            put(&mut bytes, 0x300 + 16 * i as u32, info);
        }
        let run = |bytes: &mut Vec<u8>| {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = PROG;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut st = VitaState::new(0, 4096, Box::new(DeterministicWorld::default()));
            let mut mem = SliceMemory(bytes);
            let mut ctx = crate::host_calls::GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            super::super::super::dispatch(
                crate::nid::lib::SCE_GXM,
                g::PROGRAM_GET_FRAGMENT_PROGRAM_INPUTS,
                &mut ctx,
                &mut st,
            );
            regs[0]
        };
        assert_eq!(run(&mut bytes), 0x4000 | 0x4 | 0x20 | 0x10);
        put(&mut bytes, PROG + 0x14, 0);
        assert_eq!(run(&mut bytes), 0, "a vertex program reads no interpolants");
    }

    /// `sceGxmProgramIsSpriteCoordUsed`, dispatched by its raw NID: the sprite
    /// coordinate bit of the same varying descriptors the fragment-inputs
    /// reflection reads, in either descriptor form. A fragment program with
    /// only ordinary interpolants, a vertex program and a null program all
    /// answer false.
    #[test]
    fn sprite_coord_used_is_read_from_the_varying_descriptors() {
        const IS_SPRITE_COORD_USED: u32 = 0xE63C_53D8;
        const PROG: u32 = 0x100;
        let mut bytes = vec![0u8; 4096];
        let put = |b: &mut Vec<u8>, at: u32, v: u32| {
            b[at as usize..at as usize + 4].copy_from_slice(&v.to_le_bytes())
        };
        put(&mut bytes, PROG + 0x14, 1);
        put(&mut bytes, PROG + 0x2c, 0x200 - (PROG + 0x2c));
        put(&mut bytes, 0x200 + 0x0c, 2);
        put(&mut bytes, 0x200 + 0x10, 0x300 - 0x210);
        let run = |bytes: &mut Vec<u8>, prog: u32| {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = prog;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut st = VitaState::new(0, 4096, Box::new(DeterministicWorld::default()));
            let mut mem = SliceMemory(bytes);
            let mut ctx = crate::host_calls::GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            super::super::super::dispatch(
                crate::nid::lib::SCE_GXM,
                IS_SPRITE_COORD_USED,
                &mut ctx,
                &mut st,
            );
            regs[0]
        };
        // TEXCOORD1/TEXCOORD0 and COLOR0: no sprite coordinate.
        put(&mut bytes, 0x300, 0x2cc0_1100);
        put(&mut bytes, 0x310, 0x0000_af0f);
        assert_eq!(run(&mut bytes, PROG), 0, "ordinary interpolants only");
        // The semantic-nibble sprite form.
        put(&mut bytes, 0x310, 0x4000_0f0f);
        assert_eq!(run(&mut bytes, PROG), 1, "semantic sprite coordinate");
        // The texcoord-nibble sprite form.
        put(&mut bytes, 0x310, 0x0000_f400);
        assert_eq!(run(&mut bytes, PROG), 1, "texcoord sprite coordinate");
        put(&mut bytes, PROG + 0x14, 0);
        assert_eq!(run(&mut bytes, PROG), 0, "a vertex program has none");
        assert_eq!(run(&mut bytes, 0), 0, "a null program has none");
    }

    /// As [`handler_result`], over a caller-supplied record.
    pub(crate) fn handler_result_over(func_nid: u32, record: [u32; 4]) -> u32 {
        let mut regs = [0u32; REG_COUNT];
        regs[0] = PARAM;
        let mut vfp = [0u32; VFP_ARG_COUNT];
        let mut bytes = vec![0u8; 4096];
        for (i, w) in record.iter().enumerate() {
            let off = PARAM as usize + i * 4;
            bytes[off..off + 4].copy_from_slice(&w.to_le_bytes());
        }
        let mut st = VitaState::new(0, 4096, Box::new(DeterministicWorld::default()));
        let mut mem = SliceMemory(&mut bytes);
        let mut ctx = crate::host_calls::GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
        super::super::super::dispatch(crate::nid::lib::SCE_GXM, func_nid, &mut ctx, &mut st);
        regs[0]
    }

    /// The reserve HANDLER must bump the ring by the aligned size and record the buffer,
    /// size and header where the draw reads them (`the_uniform_reserve_layout_is_closed`
    /// pins that record shape).
    #[test]
    fn the_reserve_handler_bumps_the_ring() {
        use crate::vita::{gxmctx, gxmprog};
        const CONTEXT: u32 = 0x400;
        const VHANDLE: u32 = 0x800;
        const FHANDLE: u32 = 0x840;
        const OUT: u32 = 0x880;
        const RING: u32 = 0x1000;
        const RING_BYTES: u32 = 0x800;
        // Deliberately not a multiple of the alignment, so a handler that forgot to align
        // hands the second reserve out at an unaligned address.
        const VSIZE: u32 = 0x24;
        const VHEADER: u32 = 0x8100_0000;
        const FHEADER: u32 = 0x8200_0000;

        let mut regs = [0u32; REG_COUNT];
        let mut vfp = [0u32; VFP_ARG_COUNT];
        let mut bytes = vec![0u8; 0x4000];
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut mem = SliceMemory(&mut bytes);
        let mut ctx = crate::host_calls::GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
        gxmctx::init(&mut ctx, CONTEXT);
        // The ring is placed by hand rather than allocated, so this test is about the BUMP
        // and not about the arena.
        gxmctx::set_uniform_ring(&mut ctx, CONTEXT, RING, RING_BYTES);
        gxmprog::init(&mut ctx, VHANDLE, VSIZE, VHEADER);
        gxmprog::init(&mut ctx, FHANDLE, 0, FHEADER);
        gxmctx::set(&mut ctx, CONTEXT, gxmctx::off::VERTEX_PROGRAM, VHANDLE);
        gxmctx::set(&mut ctx, CONTEXT, gxmctx::off::FRAGMENT_PROGRAM, FHANDLE);
        st.adopt_gxm_context(CONTEXT);

        // What the EMITTED form would produce, computed from the layout it was given
        // rather than from the handler's code.
        let align = |a: u32| (a + gxmctx::UNIFORM_ALIGN - 1) & !(gxmctx::UNIFORM_ALIGN - 1);
        let valloc = VSIZE.max(gxmctx::UNIFORM_MIN_ALLOC);
        let falloc = gxmctx::UNIFORM_MIN_ALLOC;
        let expect = [
            (
                g::RESERVE_VERTEX_DEFAULT_UNIFORM_BUFFER,
                gxmctx::off::VERTEX_UNIFORM,
                align(RING),
                VSIZE,
                VHEADER,
                valloc,
            ),
            (
                g::RESERVE_FRAGMENT_DEFAULT_UNIFORM_BUFFER,
                gxmctx::off::FRAGMENT_UNIFORM,
                align(RING) + valloc,
                0,
                FHEADER,
                falloc,
            ),
            // A second vertex reserve, to prove the cursor really moved rather than being
            // rewritten to the same place.
            (
                g::RESERVE_VERTEX_DEFAULT_UNIFORM_BUFFER,
                gxmctx::off::VERTEX_UNIFORM,
                align(RING) + valloc + falloc,
                VSIZE,
                VHEADER,
                valloc,
            ),
        ];
        for (nid, record, buf, size, header, alloc) in expect {
            regs[0] = CONTEXT;
            regs[1] = OUT;
            let mut ctx = crate::host_calls::GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            super::super::super::dispatch(crate::nid::lib::SCE_GXM, nid, &mut ctx, &mut st);
            let name = crate::nid::name(nid);
            assert_eq!(regs[0], 0, "{name} succeeds");
            let ctx = crate::host_calls::GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            assert_eq!(
                ctx.read_u32(OUT),
                buf,
                "{name} hands back the aligned block"
            );
            assert_eq!(
                gxmctx::uniform_binding(&ctx, CONTEXT, record),
                gxmctx::UniformBinding { buf, size, header },
                "{name} records what it handed out"
            );
            assert_eq!(
                gxmctx::uniform_ring(&ctx, CONTEXT).2,
                buf + alloc,
                "{name} leaves the cursor past the block it handed out"
            );
        }
    }

    /// A precomputed draw draws with its OWN program and streams and leaves the context's
    /// sticky vertex state exactly as it was - by never writing the context at all.
    ///
    /// The rule is old (an immediate draw after a precomputed one must still see what the
    /// setters bound); what this pins is that it now holds with no write-and-restore, so a
    /// change that brought the writes back would fail on the block bytes, not only on the
    /// two words a restore would have put back.
    #[test]
    fn a_precomputed_draw_leaves_the_context_block_untouched() {
        use crate::vita::{gxmctx, gxmprog};
        const CONTEXT: u32 = 0x400;
        const VHANDLE: u32 = 0x800;
        const PD_VHANDLE: u32 = 0x840;
        const PDRAW: u32 = 0x900;
        const STREAM: u32 = 0x2000;
        const PD_STREAM: u32 = 0x3000;

        let mut regs = [0u32; REG_COUNT];
        let mut vfp = [0u32; VFP_ARG_COUNT];
        let mut bytes = vec![0u8; 0x4000];
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut mem = SliceMemory(&mut bytes);
        let mut ctx = crate::host_calls::GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
        gxmctx::init(&mut ctx, CONTEXT);
        gxmprog::init(&mut ctx, VHANDLE, 0, 0x8100_0000);
        gxmprog::init(&mut ctx, PD_VHANDLE, 0, 0x8200_0000);
        gxmctx::set(&mut ctx, CONTEXT, gxmctx::off::VERTEX_PROGRAM, VHANDLE);
        gxmctx::set_stream(&mut ctx, CONTEXT, 0, STREAM);
        st.adopt_gxm_context(CONTEXT);
        st.precomputed_draw_init(&mut ctx, PDRAW, PD_VHANDLE);
        st.precomputed_draw_set_stream(&mut ctx, PDRAW, 0, PD_STREAM);
        st.precomputed_draw_set_params(&mut ctx, PDRAW, 0, 0, 0, 3, 0);

        let mut before = [0u8; gxmctx::BYTES as usize];
        ctx.read_into(CONTEXT, &mut before);
        st.draw_precomputed(&mut ctx, PDRAW);
        let mut after = [0u8; gxmctx::BYTES as usize];
        ctx.read_into(CONTEXT, &mut after);
        assert_eq!(
            after, before,
            "the context block is byte-for-byte what the setters left"
        );
        assert_eq!(
            gxmctx::get(&ctx, CONTEXT, gxmctx::off::VERTEX_PROGRAM),
            VHANDLE
        );
        assert_eq!(gxmctx::stream(&ctx, CONTEXT, 0), STREAM);
    }

}






