use super::*;
use crate::capture::{ColorSurface, VertexAttribute};
use crate::host_calls::{GuestCtx, MAX_VERTEX_STREAMS, VitaState};
use crate::hostcall;


/// Write `surface`'s fields into the guest struct so a copy of it stays resolvable, INCLUDING
/// the `backgroundTex` a real `sceGxmColorSurfaceInit` leaves at the end of it.
///
/// # Why `backgroundTex` is load-bearing and not an optional extra
/// It is how a title reads its own render target back - both its SIZE and its pixels. Leaving
/// it zeroed is not a missing convenience; it is a wrong ANSWER, because
/// `sceGxmTextureGetWidth` on sixteen zero bytes returns 1 (the control words store size-1).
/// MEASURED on one retail racer: it sizes every screen-sized render target from
/// `sceGxmTextureGetWidth(&surface->backgroundTex)`, so it created its world, glow and bloom
/// targets **1x1**, and derived every colour surface and valid region from that. The frame only
/// looked right because the renderer fell back to guessing each pass's extent from its
/// viewport. The same gap left twelve texture handles all-zero at bind time - the ones the
/// title builds from a colour surface - which is what made its whole bloom chain black.
///
/// An earlier reading of the same evidence from the other side is recorded above: writing a
/// ninth word here "corrupted whatever the guest had placed after the struct" and cost a
/// sampler binding. That was this texture, being overwritten with our field rather than filled.
pub(in crate::vita) fn write_color_surface(ctx: &mut GuestCtx, addr: u32, s: &ColorSurface) {
    ctx.write_u32(addr, COLOR_SURFACE_MAGIC);
    ctx.write_u32(addr + CS_FORMAT, s.format);
    ctx.write_u32(addr + CS_TYPE, s.surface_type);
    ctx.write_u32(addr + CS_WIDTH, s.width);
    ctx.write_u32(addr + CS_HEIGHT, s.height);
    ctx.write_u32(addr + CS_STRIDE, s.stride_pixels);
    ctx.write_u32(addr + CS_DATA, s.data_addr);
    ctx.write_u32(addr + CS_SCALE, s.scale_mode);
    write_background_tex(ctx, addr + CS_BACKGROUND_TEX, s);
}

/// Fill the 16-byte `SceGxmTexture` that describes `s` itself, at `addr`.
///
/// The layout is [`texture_init`]'s, so a title that binds this texture and one that binds a
/// texture it built by hand over the same memory go down exactly the same path. A surface whose
/// pitch is not the one a LINEAR texture of its width has (the width rounded up to 8 texels) is
/// LINEAR_STRIDED, with the surface's own pitch in bytes packed into the words; otherwise plain
/// LINEAR.
pub(in crate::vita) fn write_background_tex(ctx: &mut GuestCtx, addr: u32, s: &ColorSurface) {
    report_background_tex_had_data(ctx, addr);
    let tex_format = color_format_to_texture_format(s.format);
    let base_format = (tex_format >> 24) & 0xff;
    let swizzle = (tex_format >> 12) & 0x7;
    let texel_bytes = match crate::software_rasterizer::block_layout(base_format) {
        Some((1, 1, bytes)) => bytes,
        _ => 4,
    };
    let byte_stride = s.stride_pixels * texel_bytes;
    let type_field = if s.stride_pixels != 0
        && s.stride_pixels != s.width.next_multiple_of(8)
        && byte_stride <= MAX_PACKED_STRIDE
    {
        TYPE_LINEAR_STRIDED
    } else {
        TYPE_LINEAR
    };
    write_texture_control_words(
        ctx,
        addr,
        type_field,
        base_format,
        swizzle,
        s.width,
        s.height,
        s.data_addr,
        // A colour surface's background texture is a single image - a render target has no mip
        // chain - so one level, or the pitch for the strided case, whose word 0 carries that.
        if type_field == TYPE_LINEAR_STRIDED {
            Level0::Stride(byte_stride)
        } else {
            Level0::Mips(1)
        },
    );
}

/// Report - once - that a colour surface's `backgroundTex` slot held data before we filled it.
///
/// It should not: `sceGxmColorSurfaceInit` owns those sixteen bytes, so anything already there
/// is either a title re-initialising a live surface (harmless, the contents are ours) or this
/// implementation writing over something the title put there, which is the failure the surface
/// size comment above records a previous session mis-diagnosing. Saying so makes the difference
/// between the two visible in any run rather than after a pixel diff.
pub(in crate::vita) fn report_background_tex_had_data(ctx: &mut GuestCtx, addr: u32) {
    let words = [
        ctx.read_u32(addr),
        ctx.read_u32(addr + 4),
        ctx.read_u32(addr + 8),
        ctx.read_u32(addr + 12),
    ];
    if words.iter().all(|w| *w == 0) {
        return;
    }
    use std::sync::atomic::{AtomicBool, Ordering};
    static SEEN: AtomicBool = AtomicBool::new(false);
    if SEEN.swap(true, Ordering::Relaxed) {
        return;
    }
    tracing::error!(
        target: "vitars::fault",
        "fault [graphics] {addr:#x}: gxm surface: the backgroundTex slot at {addr:#x} already held {:#010x} {:#010x} {:#010x} {:#010x} before sceGxmColorSurfaceInit filled it",
        words[0], words[1], words[2], words[3]
    );
}

/// Write the four `SceGxmTexture` control words for a texture of this geometry.
///
/// Shared by `sceGxmTextureInit*` and by the `backgroundTex` a colour surface carries, so the
/// two can never drift. Note bit 31 of word 0: a base format above 0x7f does not fit the 5-bit
/// field in word 1 and its top bit lives there - without it a texture read back from its control
/// words alone (which is what happens once a title COPIES the struct) silently becomes a
/// different format, and every compressed format plus `U2F10F10F10` is above 0x7f.
#[allow(clippy::too_many_arguments)]
/// What a texture's sixth init argument was: a mip count, or a `LINEAR_STRIDED` byte stride.
#[derive(Clone, Copy)]
pub(in crate::vita) enum Level0 {
    Mips(u32),
    Stride(u32),
}

pub(in crate::vita) fn write_texture_control_words(
    ctx: &mut GuestCtx,
    addr: u32,
    type_field: u32,
    base_format: u32,
    swizzle: u32,
    width: u32,
    height: u32,
    data: u32,
    // `mipCount` as the guest passed it to `sceGxmTextureInit*`, or the byte stride of a
    // `LINEAR_STRIDED` texture, whose word 0 carries that instead (see [`pack_linear_stride`]).
    level0: Level0,
) {
    // Word 0: both address modes CLAMP, POINT filters, no mip filter, gamma off - the driver's
    // defaults (see `texword0`). The LOD bias field is excess-31 (`(raw - 31) / 8` levels), so
    // "no bias" is raw 31; left zero, every texture a title never calls
    // `sceGxmTextureSetLodBias` on would sample 3.875 mip levels too sharp. A `LINEAR_STRIDED`
    // texture has no bias or mip count - those bits are its stride.
    let clamp = (SCE_GXM_TEXTURE_ADDR_CLAMP << texword0::UADDR_MODE.0)
        | (SCE_GXM_TEXTURE_ADDR_CLAMP << texword0::VADDR_MODE.0);
    let level = match level0 {
        Level0::Mips(n) => {
            (mip_count_field(n) << texword0::MIP_COUNT.0) | (LOD_BIAS_NONE << texword0::LOD_BIAS.0)
        }
        Level0::Stride(byte_stride) => pack_linear_stride(byte_stride),
    };
    let w0 = (((base_format >> 7) & 1) << 31) | clamp | level;
    let w1 = texture_dims_field(type_field, width, height)
        | ((base_format & 0x1f) << 24)
        | (type_field << 29);
    ctx.write_u32(addr, w0);
    ctx.write_u32(addr + 4, w1);
    ctx.write_u32(addr + 8, data & 0xffff_fffc);
    ctx.write_u32(
        addr + 12,
        ((swizzle & 0x7) << texword3::SWIZZLE_SHIFT) | texword3::NORMALIZE,
    );
}

/// Map a `SceGxmColorFormat` to the `SceGxmTextureFormat` naming the same pixels.
///
/// The two enums are separate numberings of the same set, so this is a table, not arithmetic:
/// a colour format's BASE occupies bits 31:28 plus bits 24 and 23 (mask `0xF1800000`) and its
/// SWIZZLE bits 21:20, while a texture format's base is bits 31:24 and its swizzle bits 14:12.
/// Within the four- and three-component families the swizzle enumerations agree name for name,
/// so those shift straight across; the one- and two-component families do not, and a nonzero
/// swizzle there is REPORTED rather than translated into a channel order it might not be.
/// Both tables are from vitasdk `gxm.h`.
pub(in crate::vita) fn color_format_to_texture_format(color_format: u32) -> u32 {
    let base = color_format & 0xF180_0000;
    let swizzle = color_format & 0x0030_0000;
    // (colour base, texture base, does the swizzle enumeration carry across?)
    const TABLE: [(u32, u32, bool); 25] = [
        (0x0000_0000, 0x0C00_0000, true),  // U8U8U8U8
        (0x1000_0000, 0x9800_0000, true),  // U8U8U8
        (0x3000_0000, 0x0500_0000, true),  // U5U6U5
        (0x4000_0000, 0x0400_0000, true),  // U1U5U5U5
        (0x5000_0000, 0x0200_0000, true),  // U4U4U4U4
        (0x6000_0000, 0x0300_0000, true),  // U8U3U3U2
        (0xF000_0000, 0x0B00_0000, false), // F16
        (0x0080_0000, 0x1100_0000, false), // F16F16
        (0x1080_0000, 0x1200_0000, false), // F32
        (0x2080_0000, 0x0A00_0000, false), // S16
        (0x3080_0000, 0x1000_0000, false), // S16S16
        (0x4080_0000, 0x0900_0000, false), // U16
        (0x5080_0000, 0x0F00_0000, false), // U16U16
        (0x6080_0000, 0x0E00_0000, true),  // U2U10U10U10
        (0x8080_0000, 0x0000_0000, false), // U8
        (0x9080_0000, 0x0100_0000, false), // S8
        (0xA080_0000, 0x0600_0000, true),  // S5S5U6
        (0xB080_0000, 0x0700_0000, false), // U8U8
        (0xC080_0000, 0x0800_0000, false), // S8S8
        (0xD080_0000, 0x1400_0000, true),  // U8S8S8U8 -> X8S8S8U8
        (0xE080_0000, 0x0D00_0000, true),  // S8S8S8S8
        (0x0100_0000, 0x1B00_0000, true),  // F16F16F16F16
        (0x1100_0000, 0x1E00_0000, false), // F32F32
        (0x2100_0000, 0x1A00_0000, true),  // F11F11F10
        (0x3100_0000, 0x1900_0000, true),  // SE5M9M9M9
    ];
    // U2F10F10F10 is last so the table above stays one screen; kept separate only to keep the
    // array length honest with its declared size.
    if base == 0x4100_0000 {
        return 0x9A00_0000 | (swizzle >> 8);
    }
    let Some(&(_, tex_base, swizzle_carries)) = TABLE.iter().find(|(c, _, _)| *c == base) else {
        report_unmapped_color_format(color_format);
        // The geometry still has to be right: a title sizes its render targets from this
        // texture's width and height, and getting those wrong is a far larger error than a
        // wrong channel order. U8U8U8U8 is the only format every consumer here can size.
        return 0x0C00_0000;
    };
    if !swizzle_carries && swizzle != 0 {
        report_unmapped_color_format(color_format);
        return tex_base;
    }
    tex_base | (swizzle >> 8)
}

/// Report - once per format - a colour format whose texture equivalent is not established.
pub(in crate::vita) fn report_unmapped_color_format(color_format: u32) {
    use std::collections::HashSet;
    use std::sync::Mutex;
    static SEEN: Mutex<Option<HashSet<u32>>> = Mutex::new(None);
    let mut g = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !g.get_or_insert_with(HashSet::new).insert(color_format) {
        return;
    }
    tracing::error!(
        target: "vitars::fault",
        "fault [graphics] colour format {color_format:#010x}: gxm surface: colour format {color_format:#010x} has no established SceGxmTextureFormat equivalent, so the backgroundTex this surface carries names the right PIXELS at the right size but may name the wrong channel order. A title sampling its own render target through it will get its colours permuted."
    );
}

/// Read back a surface written by [`write_color_surface`], or `None` if this address
/// does not hold one.
pub(in crate::vita) fn read_color_surface(ctx: &mut GuestCtx, addr: u32) -> Option<ColorSurface> {
    if addr == 0 {
        return None;
    }
    // ONE 32-byte read, not eight words: every word is a boundary crossing in the browser, and
    // this runs for BeginScene, EndScene and SetGammaMode - the sampled host-call table read
    // w8-w13 per call on those three, ~220 calls a frame on a baseball title.
    let b = ctx.read_bytes(addr, 32);
    if b.len() < 32 {
        return None;
    }
    let w = |off: u32| {
        u32::from_le_bytes(
            b[off as usize..off as usize + 4]
                .try_into()
                .expect("4 bytes"),
        )
    };
    if w(0) != COLOR_SURFACE_MAGIC {
        return None;
    }
    Some(ColorSurface {
        format: w(CS_FORMAT),
        surface_type: w(CS_TYPE),
        width: w(CS_WIDTH),
        height: w(CS_HEIGHT),
        stride_pixels: w(CS_STRIDE),
        data_addr: w(CS_DATA),
        scale_mode: w(CS_SCALE),
        gamma: 0,
    })
}

/// int sceGxmColorSurfaceInit(surface, format, type, scale, outputRegisterSize,
///     width, height, strideInPixels, data)  -- 9 args (5 on the stack).
pub(in crate::vita) fn color_surface_init(ctx: &mut GuestCtx, st: &mut VitaState) {
    let surface = ctx.arg(0);
    let format = ctx.arg(1);
    let surface_type = ctx.arg(2);
    let scale_mode = ctx.arg(3);
    let width = ctx.arg(5);
    let height = ctx.arg(6);
    let stride_pixels = ctx.arg(7);
    let data_addr = ctx.arg(8);
    if data_addr != 0 {
        st.flip_candidates.insert(data_addr);
    }
    tracing::debug!(
        target: "vitars::gxm",
        surface = format_args!("{surface:#x}"),
        data = format_args!("{data_addr:#x}"),
        width, height, stride_pixels,
        format = format_args!("{format:#x}"),
        // The four stack arguments and the caller, because a surface that arrives
        // with a zero extent is either a title doing something unusual or this
        // handler reading the wrong stack slots, and only the raw words plus the
        // call site tell those apart.
        out_reg_size = ctx.arg(4),
        caller = format_args!("{:#010x}", ctx.regs[14]),
        "colorSurfaceInit"
    );
    let s = ColorSurface {
        format,
        surface_type,
        width,
        height,
        stride_pixels,
        data_addr,
        scale_mode,
        gamma: 0,
    };
    report_color_surface_scale_mode(data_addr, scale_mode);
    write_color_surface(ctx, surface, &s);
    st.set_color_surface(surface, s);
    ctx.ret(0);
}

/// `SCE_GXM_ERROR_INVALID_POINTER` (`psp2/gxm.h`).
pub(in crate::vita) const SCE_GXM_ERROR_INVALID_POINTER: i32 = 0x805B_0004u32 as i32;
/// `SCE_GXM_ERROR_OUT_OF_MEMORY` (`psp2/gxm.h`).
pub(in crate::vita) const SCE_GXM_ERROR_OUT_OF_MEMORY: i32 = 0x805B_0002u32 as i32;

/// int sceGxmColorSurfaceInitDisabled(SceGxmColorSurface *surface)
///
/// Initialise a colour surface as DISABLED: a render target that writes no colour at all.
/// A title uses this for a depth-only pass - a shadow map or a z-prepass - where the depth
/// surface is the whole output and a colour attachment would only cost bandwidth.
///
/// # Why this writes a full surface rather than just zeroing
/// The struct still has to be a RECOGNISABLE colour surface: it is passed to
/// `sceGxmBeginScene` like any other, and the reader must be able to tell "this is a
/// surface that is disabled" from "this is uninitialised memory", which is exactly the
/// distinction [`COLOR_SURFACE_MAGIC`] exists to make. So the magic is stamped and every
/// field is zeroed - `data_addr == 0` being the thing that marks it disabled, and the same
/// thing `sceGxmColorSurfaceIsEnabled` would report on.
#[hostcall]
pub(in crate::vita) fn color_surface_init_disabled(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    surface: Ptr,
) -> i32 {
    do_color_surface_init_disabled(ctx, st, surface.addr())
}

/// See [`color_surface_init_disabled`]. A `#[hostcall]` body cannot early-return.
pub(in crate::vita) fn do_color_surface_init_disabled(ctx: &mut GuestCtx, st: &mut VitaState, addr: u32) -> i32 {
    if addr == 0 {
        return SCE_GXM_ERROR_INVALID_POINTER;
    }
    let s = ColorSurface {
        format: 0,
        surface_type: 0,
        width: 0,
        height: 0,
        stride_pixels: 0,
        // The disabled marker. Nothing may be rendered into a surface with no memory
        // behind it, and a later `IsEnabled` reads this same word.
        data_addr: 0,
        scale_mode: 0,
        gamma: 0,
    };
    tracing::debug!(
        target: "vitars::gxm",
        surface = format_args!("{addr:#x}"),
        caller = format_args!("{:#010x}", ctx.regs[14]),
        "colorSurfaceInitDisabled"
    );
    write_color_surface(ctx, addr, &s);
    st.set_color_surface(addr, s);
    0
}

/// Report - once per mode - a colour surface created with a SCALE MODE the renderer does not
/// serve.
///
/// `SCE_GXM_COLOR_SURFACE_SCALE_MSAA_DOWNSCALE` (1) is SERVED: the surface stores the resolved
/// image, the render target's `multisampleMode` says how many samples the pass rasterised, and
/// the renderer gives such a target a real multisampled attachment resolved into the stored
/// size (`vitars_renderer::gxm_sample_count`; `RttSurface::msaa_downscale`). Whether it
/// did, target by target, is the renderer's own `MULTISAMPLE granted` / `REFUSED` report - so
/// this used to warn "IGNORE the mode" on every title that asks for it, which was no longer
/// true and sent a reader after a gap that is closed. Any OTHER mode is unknown and warns.
pub(in crate::vita) fn report_color_surface_scale_mode(data_addr: u32, scale_mode: u32) {
    if scale_mode == 0 {
        return;
    }
    // >>> ONE FINDING PER MODE, NOT ONE PER SURFACE. Keyed on the address, a title that
    // >>> allocates a surface per frame-in-flight reported the identical approximation five
    // >>> times over. The number of surfaces is not what a reader needs: the fix is the same
    // >>> one piece of work whether it affects one surface or fifty. The first address is
    // >>> named so the finding still points somewhere concrete, and the running count says
    // >>> whether the shape is an exception or the norm.
    use std::collections::HashMap;
    use std::sync::Mutex;
    static SEEN: Mutex<Option<HashMap<u32, (u32, u64)>>> = Mutex::new(None);
    let mut g = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    let map = g.get_or_insert_with(HashMap::new);
    let entry = map.entry(scale_mode).or_insert((data_addr, 0));
    entry.1 += 1;
    let (first, count) = *entry;
    // After the first, the line is re-emitted only on a power of ten - and a `count=` suffix
    // is exactly what the panel folds onto the finding it already holds
    // (`vitars_platform::diag::dedupe_key`), so those repeats update one line rather than
    // filling the ring.
    if count > 1 && !matches!(count, 10 | 100 | 1_000 | 10_000 | 100_000 | 1_000_000) {
        return;
    }
    if scale_mode == 1 {
        return;
    }
    tracing::warn!(
        target: "vitars::gxm",
        "gxm surface: colour surface(s) created with an unrecognised scale mode {scale_mode} - \
         rendered at the stored resolution. first={first:#x} count={count}"
    );
}

/// int sceGxmShaderPatcherCreateVertexProgram(patcher, programId, attributes,
///     attributeCount, streams, streamCount, vertexProgram)  -- 7 args.
pub(in crate::vita) fn create_vertex_program(ctx: &mut GuestCtx, st: &mut VitaState) {
    let program_id = ctx.arg(1);
    let attributes_addr = ctx.arg(2);
    let attribute_count = ctx.arg(3);
    let streams_addr = ctx.arg(4);
    let stream_count = ctx.arg(5);
    let out = ctx.arg(6);

    let mut attributes = Vec::new();
    for i in 0..attribute_count {
        let a = attributes_addr + i * 8;
        let raw = ctx.read_bytes(a, 8);
        if raw.len() < 8 {
            break;
        }
        attributes.push(VertexAttribute {
            stream_index: u16::from_le_bytes([raw[0], raw[1]]),
            offset: u16::from_le_bytes([raw[2], raw[3]]),
            format: raw[4],
            component_count: raw[5],
            reg_index: u16::from_le_bytes([raw[6], raw[7]]),
        });
    }
    // SceGxmVertexStream is `{ uint16_t stride; uint16_t indexSource; }` - one per stream.
    // `indexSource` 2 and 3 are the INSTANCE variants (16- and 32-bit), which step the
    // stream by instance rather than by vertex.
    let streams: Vec<(u32, bool)> = (0..stream_count.min(MAX_VERTEX_STREAMS as u32))
        .map(|i| {
            let w = ctx.read_u32(streams_addr + i * 4);
            (w & 0xFFFF, ((w >> 16) & 0xFFFF) >= 2)
        })
        .collect();
    let stride = streams.first().map(|s| s.0).unwrap_or(0);

    tracing::debug!(
        target: "vitars::gxm",
        attribute_count, stream_count, stride, attrs = attributes.len(),
        attrs_addr = format_args!("{attributes_addr:#x}"),
        streams_addr = format_args!("{streams_addr:#x}"),
        program = format_args!("{:#x}", st.shader_program(program_id)),
        // EVERY stream's stride, not just stream 0's. One title creates FIVE vertex programs
        // over the same `SceGxmProgram*` with seven attributes and two streams each, and what
        // separates them is the SECOND stream - so a line that prints only the first cannot
        // tell them apart, and a draw fetching through the wrong one of the five reads its
        // geometry at another factory's stride.
        strides = format_args!("{:?}", streams.iter().map(|s| s.0).collect::<Vec<_>>()),
        // The RAW words of the stream array, so the element SIZE is a reading and not an
        // assumption: `SceGxmVertexStream` is `{u16 stride; u16 indexSource;}` = 4 bytes, and
        // a wrong element size reads stream N's stride out of stream N-1's padding.
        stream_words = format_args!(
            "{:08x?}",
            (0..8).map(|k| ctx.read_u32(streams_addr + k * 4)).collect::<Vec<_>>()
        ),
        offsets = format_args!("{:?}", attributes.iter().map(|a| (a.stream_index, a.offset, a.format, a.component_count, a.reg_index)).collect::<Vec<_>>()),
        "createVertexProgram"
    );
    // A vertex program with NO attributes over a stream that has a real stride cannot
    // fetch anything: every draw through it arrives with geometry the renderer has no
    // layout for, and the frame comes out empty. That is almost always a HOST bug (the
    // title built its attribute array by reflecting the shader, and some reflection call
    // told it there was nothing to bind), so it is reported unconditionally rather than
    // accepted quietly - the empty frame it produces is otherwise indistinguishable from
    // a title that simply drew nothing.
    if attributes.is_empty() && stride > 0 {
        tracing::warn!(
            target: "vitars::gxm",
            stride,
            attribute_count,
            program = format_args!("{program_id:#x}"),
            "vertex program created with ZERO attributes over a stride-{stride} stream - \
             every draw through it will have no fetchable geometry"
        );
    }

    // Resolve the shader-patcher id back to its `SceGxmProgram*` so a precomputed
    // vertex state built from this vertex program can size its default uniform buffer.
    let program_header = st.shader_program(program_id);
    // >>> AN IDENTICAL CREATE RETURNS THE LIVE PROGRAM, WITH ONE MORE REFERENCE - as the
    // >>> console's patcher does. This handed out a fresh program every time, so every program
    // >>> reported a reference count of ONE, and a title that asks
    // >>> `GetVertexProgramRefCount` to learn whether a create found an existing program -
    // >>> a football title makes 46 creates and 46 ref-count queries a frame - was told "new"
    // >>> on every call. Keyed by the program and the RAW attribute and stream arrays, so two
    // >>> creates share only when every byte the program was built from agrees.
    // >>> `VITARS_GXM_SHARE_PROGRAMS=0` is the arm back.
    let share = crate::knobs::var("VITARS_GXM_SHARE_PROGRAMS")
        .map(|v| v.trim() != "0")
        .unwrap_or(true);
    let key = share.then(|| {
        let mut raw = ctx.read_bytes(attributes_addr, (attribute_count as usize).min(64) * 8);
        raw.extend(ctx.read_bytes(
            streams_addr,
            (stream_count as usize).min(MAX_VERTEX_STREAMS) * 4,
        ));
        raw.extend(stream_count.to_le_bytes());
        (program_header, raw)
    });
    if let Some(handle) = key.as_ref().and_then(|k| st.share_program(k)) {
        tracing::debug!(target: "vitars::gxm", handle = format_args!("{handle:#x}"), "createVertexProgram SHARED an existing program");
        ctx.write_u32(out, handle);
        ctx.ret(0);
        return;
    }
    let handle = st.new_program_handle(ctx, program_header);
    tracing::debug!(target: "vitars::gxm", handle = format_args!("{handle:#x}"), "createVertexProgram made a new program");
    if let Some(k) = key {
        st.remember_shared_program(k, handle);
    }
    st.set_vertex_program(handle, attributes, streams, program_header);
    // Remember the program itself, not just the binding. A title that creates its FRAGMENT
    // programs with a NULL `vertexProgram` names no pair anywhere, and the only material left
    // to build one from is the two lists of programs it created - see
    // `VitaState::note_vertex_program_created`.
    st.note_vertex_program_created(ctx, program_header);
    // One reference, for `sceGxmShaderPatcherGetVertexProgramRefCount`.
    st.note_program_created(handle);
    ctx.write_u32(out, handle);
    ctx.ret(0);
}

/// Report each DISTINCT `SceGxmBlendInfo` a title creates a fragment program with.
///
/// The blend equation is baked in here and never mentioned again, so this is the only place
/// it can be observed - and it decides whether a shader that outputs alpha 0 is invisible or
/// perfectly fine. A handful of distinct values covers a whole title, so printing each once is
/// cheap and says exactly what the renderer has to reproduce.
///
/// Keyed by the `SceGxmProgram*` as well as the decoded state, and it PRINTS that address: it is
/// the same address the shader dumps are named by (`frag_<header>.gxp`), so this line is what
/// ties "which blend equation" to "which blob" without another run. Deduping on the blend state
/// alone said a title used four equations and left no way to ask which program had which.
pub(in crate::vita) fn report_blend_info(program_header: u32, blend_info: u32, blend: crate::capture::BlendState) {
    use std::collections::HashSet;
    use std::sync::Mutex;
    static SEEN: Mutex<Option<HashSet<(u32, crate::capture::BlendState)>>> = Mutex::new(None);
    let mut g = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !g
        .get_or_insert_with(HashSet::new)
        .insert((program_header, blend))
    {
        return;
    }
    // DEBUG: one line per (program, blend state) is ~170 lines on one title's boot, which is
    // a per-program detail rather than run status. `VITARS_LOG=vitars::gxm=debug` lists
    // them; the NULL-blendInfo-but-blends case below stays a warning in its own right.
    tracing::debug!(
        target: "vitars::gxm",
        "gxm blend: fragment program {program_header:#x} created with {} - mask={:#x} colorFunc={} alphaFunc={} \
         colorSrc={} colorDst={} alphaSrc={} alphaDst={} (blends={})",
        if blend_info == 0 { "a NULL blendInfo" } else { "a blendInfo" },
        blend.color_mask,
        blend.color_func,
        blend.alpha_func,
        blend.color_src,
        blend.color_dst,
        blend.alpha_src,
        blend.alpha_dst,
        blend.blends(),
    );
}

/// The blend a fragment program performs ITSELF, as a [`crate::capture::BlendState`], for a
/// program GXM was given no `SceGxmBlendInfo` for.
///
/// The GXM enums this builds are the ones the same title passes explicitly for its other
/// shaders, so the two routes produce the same value for the same equation and everything
/// downstream - the pipeline cache key included - stays one representation.
///
/// It REPORTS, always. A frame whose blending came from the shader bytes rather than from the
/// API argument must not be indistinguishable from one where the guest asked for it: that is the
/// difference between reading a blob correctly and having guessed well.
pub(in crate::vita) fn program_rop_blend(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    program_header: u32,
) -> Option<crate::capture::BlendState> {
    use vitars_shader::RopDstFactor;
    let rop = st.program_rop_blend(ctx, program_header)?;
    // `SceGxmBlendFactor`: 1 = ONE, 4 = SRC_ALPHA, 5 = ONE_MINUS_SRC_ALPHA.
    // `SceGxmBlendFunc`: 0 = NONE, 1 = ADD, 3 = REVERSE_SUBTRACT.
    let blend = match rop.factors {
        // The full plain-SOP2 reading: the word's own four factors and its two functions.
        Some((color_src, color_dst, alpha_src, alpha_dst)) => crate::capture::BlendState {
            color_mask: 0xf,
            color_func: rop.funcs.0,
            alpha_func: rop.funcs.1,
            color_src,
            color_dst,
            alpha_src,
            alpha_dst,
        },
        None => crate::capture::BlendState {
            color_mask: 0xf,
            color_func: 1,
            alpha_func: 1,
            color_src: 4,
            color_dst: match rop.dst {
                RopDstFactor::One => 1,
                RopDstFactor::OneMinusSrcAlpha => 5,
            },
            alpha_src: 1,
            alpha_dst: 0,
        },
    };
    report_rop_blend(st, program_header, rop, blend);
    Some(blend)
}

/// Report - once per program - that a blend came from the SHADER rather than from GXM.
pub(in crate::vita) fn report_rop_blend(
    st: &mut VitaState,
    program_header: u32,
    rop: vitars_shader::RopBlend,
    blend: crate::capture::BlendState,
) {
    use std::collections::HashSet;
    use std::sync::Mutex;
    static SEEN: Mutex<Option<HashSet<u32>>> = Mutex::new(None);
    let mut g = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !g.get_or_insert_with(HashSet::new).insert(program_header) {
        return;
    }
    let thread = st.current_thread().max(0) as u32;
    let frame = st.cur_frame();
    st.faults.record(
        crate::fault::FaultKind::Graphics,
        thread,
        Some(frame),
        format!("fragment program {program_header:#x}"),
        format!(
            "gxm blend: fragment program {program_header:#x} was given a NULL blendInfo but its own epilogue SOP2 blends ({rop:?}) - using colorSrc={} colorDst={} from the SHADER",
            blend.color_src, blend.color_dst,
        ),
    );
}

/// int sceGxmShaderPatcherCreateFragmentProgram(patcher, programId, outputFormat,
///     multisampleMode, blendInfo, vertexProgram, fragmentProgram)  -- 7 args.
/// Hand back a fresh handle (as the generic `out_handle` did) and additionally record
/// the handle -> `SceGxmProgram*` mapping, so a precomputed fragment state built from
/// this fragment program can size its default uniform buffer.
pub(in crate::vita) fn create_fragment_program(ctx: &mut GuestCtx, st: &mut VitaState) {
    let program_id = ctx.arg(1);
    let blend_info = ctx.arg(4);
    // `const SceGxmProgram *vertexProgram` - the program this fragment program will be PAIRED
    // with, which GXM needs here to patch the varying linkage. It names the pair long before any
    // draw does, and that is the whole reason this call can prepare a shader at all.
    let vertex_program = ctx.arg(5);
    let out = ctx.arg(6);
    // >>> AN IDENTICAL CREATE RETURNS THE LIVE PROGRAM - the vertex path's rule, see
    // `create_vertex_program`. MEASURED on a football title before either was shared: it
    // releases a program only when the ref count says a create found an existing one, so a
    // patcher that never shares grew 260,000 live programs by frame 4,450.
    let share = crate::knobs::var("VITARS_GXM_SHARE_PROGRAMS")
        .map(|v| v.trim() != "0")
        .unwrap_or(true);
    let key = share.then(|| {
        let mut raw = vec![b'F'];
        for a in [ctx.arg(2), ctx.arg(3), vertex_program] {
            raw.extend(a.to_le_bytes());
        }
        raw.extend(if blend_info != 0 {
            ctx.read_bytes(blend_info, 4)
        } else {
            vec![0xff; 4]
        });
        (st.shader_program(program_id), raw)
    });
    if let Some(handle) = key.as_ref().and_then(|k| st.share_program(k)) {
        ctx.write_u32(out, handle);
        ctx.ret(0);
        return;
    }
    let (program_header, handle) = {
        let _s = crate::perf::scope(crate::perf::Phase::PatchCreateFragHandle);
        let program_header = st.shader_program(program_id);
        (program_header, st.new_program_handle(ctx, program_header))
    };
    if let Some(k) = key {
        st.remember_shared_program(k, handle);
    }
    // The BLEND EQUATION arrives here - GXM has no runtime blend setter, so a program created
    // with an additive info always does. Dropping this argument is what forced every renderer
    // downstream to guess the mode from the geometry, and a guess is wrong for whole classes of
    // draw.
    //
    // >>> A NULL `blendInfo` DOES NOT MEAN "never blends". It means the DRIVER patches nothing
    // >>> in - and a fragment program whose offline compiler already compiled the blend into its
    // >>> epilogue needs nothing patched. Such a program ends in a group-0x80 SOP2 whose second
    // >>> source is the OUTPUT register, which at the end of a fragment program is the
    // >>> destination colour the ROP feeds back. Reading NULL as REPLACE drew one title's entire
    // >>> UI - every glyph, every alpha-cut sprite - as opaque rectangles. See
    // >>> `vitars_shader::rop_blend` for the field evidence and for the frame that pins
    // >>> the operator. No blob in any corpus here carries both a real `blendInfo` and an
    // >>> epilogue SOP2, so this is consulted ONLY when GXM supplied nothing and the two can
    // >>> never compound.
    let blend = {
        let _s = crate::perf::scope(crate::perf::Phase::PatchCreateFragBlend);
        match ctx.read_bytes(blend_info, 4) {
            b if blend_info != 0 && b.len() == 4 => {
                crate::capture::BlendState::from_bytes([b[0], b[1], b[2], b[3]])
            }
            _ => program_rop_blend(ctx, st, program_header).unwrap_or_default(),
        }
    };
    report_blend_info(program_header, blend_info, blend);
    st.set_fragment_program(handle, program_header, blend, vertex_program);
    // >>> PREPARE THE SHADER HERE, WHERE THE HARDWARE DOES.
    //
    // A `.gxp` holds USSE machine code the SDK compiled offline, so the device's shader patcher
    // has only to patch and link at this call - and titles make it while a loading screen is
    // up. Our recompiler instead has to produce WGSL and have the driver compile it, and doing
    // that lazily at the first DRAW puts the whole cost inside a gameplay frame: MEASURED on
    // a retail race, 931 ms of WGSL compile and 449 ms of pipeline creation, 160
    // pipelines built ACROSS the race, with single frames spending 50-100 ms building 2-6 of
    // them. That is not just slow, it is a different SHAPE from the hardware.
    {
        let _s = crate::perf::scope(crate::perf::Phase::PatchCreateFragPrecompile);
        st.queue_shader_precompile(ctx, vertex_program, program_header);
    }
    // One reference, for `sceGxmShaderPatcherGetFragmentProgramRefCount`.
    st.note_program_created(handle);
    ctx.write_u32(out, handle);
    ctx.ret(0);
}

/// The `SceGxmProgram` container behind a mask-update fragment program, built here
/// because the guest supplies no program for the patcher to patch: the hardware's own
/// program reads no interpolant, no uniform and no texture, and writes no colour - the
/// draw's whole effect is on the depth/stencil surface. Four `LIMM`s zero the colour
/// registers so the pair links as an ordinary fragment program (an EMPTY container does
/// not parse, and a program that writes nothing is read as a passthrough of its primary
/// attributes); the zero colour mask recorded beside it is what keeps that colour off
/// the surface.
pub(in crate::vita) fn mask_update_program_bytes() -> Vec<u8> {
    use vitars_shader::gxpwrite::{self, ProgramSpec};
    use vitars_shader::ir::Bank;
    use vitars_shader::usse::asm::{self, Dest};
    let code = (0..4)
        .map(|lane| {
            asm::limm(Dest::new(Bank::Output, lane), 0).expect("a LIMM into o0..o3 assembles")
        })
        .collect();
    gxpwrite::write(&ProgramSpec::fragment(code).with_registers(4, 0, 4))
}

/// int sceGxmShaderPatcherCreateMaskUpdateFragmentProgram(patcher, fragmentProgram)
///
/// The patcher's own fragment program for updating the depth/stencil surface's MASK bit:
/// a title binds it and draws (typically a quad over the region to keep, with the stencil
/// function saying whether the mask is set or cleared there), and later draws only land
/// where the mask is set - it is how a scissor/clip region is expressed on this GPU,
/// which has no scissor state of its own.
///
/// What is modelled here: a real, reference-counted fragment program (shared between
/// identical creates, as the patcher shares), whose draws rasterise through the renderer
/// under the guest's depth and stencil state and write NO colour - the zero colour mask
/// in its recorded blend, which the pipeline turns into an empty write mask with the
/// colour output masked off at link. What is NOT modelled is the mask plane itself: the
/// renderer's depth/stencil attachment has no per-pixel mask bit, so a mask-update draw
/// does not gate the draws after it. That is reported at creation rather than left to
/// look like a clipping bug in the title.
pub(in crate::vita) fn create_mask_update_fragment_program(ctx: &mut GuestCtx, st: &mut VitaState) {
    let out = ctx.arg(1);
    if out == 0 {
        ctx.ret(SCE_GXM_ERROR_INVALID_POINTER as u32);
        return;
    }
    // An identical create returns the live program with one more reference, as the
    // vertex/fragment creates do. The key's header is 0 - there is no guest program -
    // and its bytes name this creation, so no guest program's key can collide with it
    // unless that program also had no header and these exact creation bytes.
    let share = crate::knobs::var("VITARS_GXM_SHARE_PROGRAMS")
        .map(|v| v.trim() != "0")
        .unwrap_or(true);
    let key = share.then(|| (0, b"mask-update-fragment-program".to_vec()));
    if let Some(handle) = key.as_ref().and_then(|k| st.share_program(k)) {
        ctx.write_u32(out, handle);
        ctx.ret(0);
        return;
    }
    let bytes = mask_update_program_bytes();
    let header = st.galloc(bytes.len() as u32, 16);
    if header == 0 {
        ctx.ret(SCE_GXM_ERROR_OUT_OF_MEMORY as u32);
        return;
    }
    ctx.write_bytes(header, &bytes);
    let handle = st.new_program_handle(ctx, header);
    if let Some(k) = key {
        st.remember_shared_program(k, handle);
    }
    st.set_mask_update_fragment_program(handle, header);
    st.note_program_created(handle);
    tracing::warn!(
        target: "vitars::gxm",
        handle = format_args!("{handle:#x}"),
        "gxm mask update: a mask-update fragment program was created - its draws rasterise \
         with depth/stencil and no colour, but the renderer's depth/stencil surface has no \
         per-pixel mask bit, so later draws are NOT gated by the mask this program sets"
    );
    ctx.write_u32(out, handle);
    ctx.ret(0);
}

/// const SceGxmProgram *sceGxmVertexProgramGetProgram(const SceGxmVertexProgram *vertexProgram)
/// const SceGxmProgram *sceGxmFragmentProgramGetProgram(const SceGxmFragmentProgram *fragmentProgram)
///
/// The program a patched handle was created from, which the patcher records at create. A
/// handle it never returned answers NULL - there is no program behind it - and says so,
/// because a title that asks about a pointer we never handed out has lost track of its own
/// programs and the NULL will surface somewhere far from here.
pub(in crate::vita) fn vertex_program_get_program(ctx: &mut GuestCtx, st: &mut VitaState) {
    let handle = ctx.arg(0);
    let program = st.vertex_program_header(handle);
    report_unknown_program_handle("sceGxmVertexProgramGetProgram", handle, program);
    ctx.ret(program);
}

pub(in crate::vita) fn fragment_program_get_program(ctx: &mut GuestCtx, st: &mut VitaState) {
    let handle = ctx.arg(0);
    let program = st.fragment_program_header(handle);
    report_unknown_program_handle("sceGxmFragmentProgramGetProgram", handle, program);
    ctx.ret(program);
}

pub(in crate::vita) fn report_unknown_program_handle(call: &str, handle: u32, program: u32) {
    if program == 0 {
        tracing::warn!(
            target: "vitars::warning",
            handle = format_args!("{handle:#010x}").to_string(),
            "{call}: a handle this patcher never created - answering NULL"
        );
    }
}

/// `SCE_GXM_ERROR_INVALID_VALUE` (`psp2/gxm.h`): an argument that is not a thing this
/// context knows about.
pub(in crate::vita) const SCE_GXM_ERROR_INVALID_VALUE: i32 = 0x805B_0003u32 as i32;
/// `SCE_GXM_ERROR_INVALID_ALIGNMENT` (`psp2/gxm.h`).
pub(in crate::vita) const SCE_GXM_ERROR_INVALID_ALIGNMENT: i32 = 0x805B_0005u32 as i32;
/// `SCE_GXM_ERROR_UNSUPPORTED` (`psp2/gxm.h`).
pub(in crate::vita) const SCE_GXM_ERROR_UNSUPPORTED: i32 = 0x805B_0009u32 as i32;
/// `SCE_GXM_ERROR_INVALID_TEXTURE_DATA_POINTER` (`psp2/gxm.h`).
pub(in crate::vita) const SCE_GXM_ERROR_INVALID_TEXTURE_DATA_POINTER: i32 = 0x805B_0019u32 as i32;

/// int sceGxmShaderPatcherGetVertexProgramRefCount(patcher, vertexProgram, uint *count)
/// int sceGxmShaderPatcherGetFragmentProgramRefCount(patcher, fragmentProgram, uint *count)
///
/// The count is real: it is maintained by create and release (see
/// `VitaState::note_program_created`), and a create with parameters identical to a live
/// program's returns that program with one more reference (`VitaState::share_program`), as
/// the console's patcher does.
///
/// A program the patcher does not know is `SCE_GXM_ERROR_INVALID_VALUE` rather than a
/// count of zero. A title asking about a pointer we never returned has lost track of its
/// own programs, and answering "zero references" would tell it the program is already
/// gone, which is a different and more dangerous statement than "that is not a program".
pub(in crate::vita) fn shader_patcher_get_program_ref_count(ctx: &mut GuestCtx, st: &mut VitaState) {
    let program = ctx.arg(1);
    let out = ctx.arg(2);
    match st.program_ref_count(program) {
        Some(n) => {
            if out != 0 {
                ctx.write_u32(out, n);
            }
            ctx.ret(0);
        }
        None => {
            tracing::warn!(
                target: "vitars::warning",
                program = format_args!("{program:#010x}").to_string(),
                "shader patcher: ref count asked for a program this patcher never created"
            );
            ctx.ret(SCE_GXM_ERROR_INVALID_VALUE as u32);
        }
    }
}

/// int sceGxmShaderPatcherAddRefVertexProgram(patcher, vertexProgram)
/// int sceGxmShaderPatcherAddRefFragmentProgram(patcher, fragmentProgram)
///
/// One more reference to a live patched program: the count the getter
/// reports rises by one, so a later release leaves the program live
/// until its last reference goes, as a shared create already does.
/// A program the patcher does not know is
/// `SCE_GXM_ERROR_INVALID_VALUE`, the same answer the getter gives
/// for it, and changes nothing.
pub(in crate::vita) fn shader_patcher_add_ref_program(ctx: &mut GuestCtx, st: &mut VitaState) {
    let program = ctx.arg(1);
    if st.note_program_add_ref(program) {
        ctx.ret(0);
    } else {
        tracing::warn!(
            target: "vitars::warning",
            program = format_args!("{program:#010x}").to_string(),
            "shader patcher: add-ref asked for a program this patcher never created"
        );
        ctx.ret(SCE_GXM_ERROR_INVALID_VALUE as u32);
    }
}

