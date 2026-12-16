//! SceGxm: the graphics API. These handlers hand back opaque handles for GXM
//! objects, remember the surfaces and vertex-program layouts the guest sets up,
//! and record the per-frame draw stream (BeginScene to EndScene) with the vertex,
//! index, and uniform data snapshotted from guest memory. No GPU is emulated and
//! no pixel is drawn here; that is the renderer's job over this capture.

use super::gxmctx;
use crate::host_calls::{GuestCtx, VitaState};

/// SceGxmInitializeParams: `flags` at 0, `displayQueueMaxPendingCount` at 4,
/// `displayQueueCallback` at 8, its data size at 12.
pub(in crate::vita) const INIT_MAX_PENDING_OFFSET: u32 = 4;
pub(in crate::vita) const INIT_CB_OFFSET: u32 = 8;
pub(in crate::vita) const INIT_CB_DATA_SIZE_OFFSET: u32 = 12;

/// A call that succeeds with return code 0 and no out-params.
pub(in crate::vita) fn ok(ctx: &mut GuestCtx) {
    ctx.ret(0);
}

/// `sceGxmShaderPatcherGet{Buffer,VertexUsse,FragmentUsse}MemAllocated(patcher, unsigned
/// int *out)`: this patcher takes nothing from the guest's pools, so the answer is zero.
pub(in crate::vita) fn shader_patcher_get_mem_allocated(ctx: &mut GuestCtx) {
    let out = ctx.arg(1);
    if out != 0 {
        ctx.write_u32(out, 0);
    }
    ctx.ret(0);
}

/// int sceGxmMapMemory(void *base, SceSize size, SceGxmMemoryAttribFlags attr)
///
/// The guest's pages already ARE the memory the capture reads, so nothing is mapped -
/// but the RANGE is remembered, because `sceGxmUnmapMemory` is given only a base and
/// has to be able to invalidate what was cached from it.
pub(in crate::vita) fn map_memory(ctx: &mut GuestCtx, st: &mut VitaState) {
    let base = ctx.arg(0);
    let size = ctx.arg(1);
    st.gxm_map(base, size);
    ctx.ret(0);
}

/// Map*UsseMemory(base, size, unsigned int *usseOffset): return offset 0.
pub(in crate::vita) fn map_usse(ctx: &mut GuestCtx, st: &mut VitaState) {
    let base = ctx.arg(0);
    let size = ctx.arg(1);
    let out = ctx.arg(2);
    st.gxm_map(base, size);
    ctx.write_u32(out, 0);
    ctx.ret(0);
}

/// int sceGxmCreateRenderTarget(const SceGxmRenderTargetParams *params,
///     SceGxmRenderTarget **renderTarget)
///
/// Hands back an opaque handle like any other create call, and remembers two things
/// from the params block: the `driverMemBlock` UID at +0x10, so
/// `sceGxmRenderTargetGetDriverMemBlock` returns the block the guest actually
/// supplied rather than a guess, and the `width`/`height` at +0x04/+0x06, which are
/// the EXTENT every scene begun on this target rasterizes into (see
/// [`VitaState::render_target_extent`]).
///
/// `SceGxmRenderTargetParams` (vitasdk `gxm.h`, asserted 0x14 bytes): `uint32 flags`,
/// `uint16 width`, `uint16 height`, `uint16 scenesPerFrame`, `uint16 multisampleMode`,
/// `uint32 multisampleLocations`, `SceUID driverMemBlock`.
pub(in crate::vita) fn create_render_target(ctx: &mut GuestCtx, st: &mut VitaState) {
    let params = ctx.arg(0);
    let out = ctx.arg(1);
    let handle = st.new_handle();
    let dims = ctx.read_u32(params + 0x04);
    let (width, height) = (dims & 0xFFFF, dims >> 16);
    tracing::debug!(
        target: "vitars::gxm",
        target_handle = format_args!("{handle:#x}"),
        width, height,
        params = format_args!("{params:#x}"),
        raw = format_args!(
            "{:#010x} {:#010x} {:#010x} {:#010x} {:#010x}",
            ctx.read_u32(params),
            ctx.read_u32(params + 4),
            ctx.read_u32(params + 8),
            ctx.read_u32(params + 12),
            ctx.read_u32(params + 16),
        ),
        caller = format_args!("{:#010x}", ctx.regs[14]),
        "createRenderTarget"
    );
    st.set_render_target_extent(handle, width, height);
    st.set_render_target_mem_block(handle, ctx.read_u32(params + 0x10));
    report_multisample_mode(
        handle,
        width,
        height,
        (ctx.read_u32(params + 0x08) >> 16) & 0xFFFF,
        params,
    );
    // A render target whose extent decodes DEGENERATE is either a title creating a real 1x1
    // probe or this reader looking at the wrong bytes, and those need opposite responses. The
    // 20-byte params block is the only thing that tells them apart, so print it unconditionally
    // rather than behind a log level: on one retail title the world pass comes through a target
    // that decodes 1x1 while every draw in it sets a 960x544 viewport, and a 1x1 target with a
    // 1x1 valid region would clip that pass away entirely on hardware.
    {
        tracing::debug!(
            target: "vitars::gxm",
            "gxm render target {handle:#x} extent {width}x{height}{} - raw \
             SceGxmRenderTargetParams at {params:#x}: {:#010x} {:#010x} {:#010x} {:#010x} \
             {:#010x} (flags, width|height<<16, scenesPerFrame|multisample<<16, \
             multisampleLocations, driverMemBlock), caller lr={:#010x}",
            if width <= 1 || height <= 1 { " DEGENERATE" } else { "" },
            ctx.read_u32(params),
            ctx.read_u32(params + 4),
            ctx.read_u32(params + 8),
            ctx.read_u32(params + 12),
            ctx.read_u32(params + 16),
            ctx.regs[14],
        );
        // Every render target here is created through ONE thin wrapper, so the immediate `lr`
        // is the same for the good sizes and the degenerate ones and says nothing. The chain
        // above it is what differs: the caller that computed 1x1 is the bug, and it is several
        // frames up. A stack SCAN, not a frame-pointer walk - ARM leaf frames often keep none -
        // so these are candidates ordered by depth, not proof.
        let sp = ctx.regs[13];
        let chain: Vec<String> = (0..192u32)
            .map(|i| ctx.read_u32(sp.wrapping_add(i * 4)))
            .filter(|v| (0x8100_0000..0x8200_0000).contains(v))
            .map(|v| format!("{v:#010x}"))
            .collect();
        tracing::debug!(
            target: "vitars::gxm",
            "gxm render target {handle:#x}: caller candidates [{}]",
            chain.join(" ")
        );
    }
    ctx.write_u32(out, handle);
    ctx.ret(0);
}

/// Report - once per (target, mode) - the MULTISAMPLE mode a render target was created with.
///
/// `SceGxmMultisampleMode` is `NONE`/`2X`/`4X`, and 4X means the hardware keeps 2x2 samples per
/// pixel - which is why a 960x544 colour surface on this hardware carries a **1920x1088** depth
/// surface, a pairing that otherwise reads as a decode error.
///
/// This line reports the REQUEST only. It used to end "we rasterize it at ONE sample", which
/// stopped being true when the renderer began honouring the mode; the answer now belongs to
/// the renderer, which reports a grant per target and WARNS on a refusal. A diagnostic that
/// states someone else's behaviour goes stale the moment that behaviour changes, and this one
/// did.
/// The multisample mode a render target was created with, by handle. Recorded here rather than
/// in `VitaState` because it is read at `beginScene` to tell the renderer how many samples the
/// pass wants - and it has to be a RECORD and not a re-read of the params struct, which is a
/// caller stack frame that is gone by then.
pub(in crate::vita) static MULTISAMPLE_BY_TARGET: std::sync::Mutex<Option<std::collections::HashMap<u32, u32>>> =
    std::sync::Mutex::new(None);

pub(in crate::vita) fn multisample_mode_of(handle: u32) -> u32 {
    let g = MULTISAMPLE_BY_TARGET
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    g.as_ref()
        .and_then(|m| m.get(&handle).copied())
        .unwrap_or(0)
}

pub(in crate::vita) fn report_multisample_mode(handle: u32, width: u32, height: u32, mode: u32, params: u32) {
    {
        let mut g = MULTISAMPLE_BY_TARGET
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        g.get_or_insert_with(std::collections::HashMap::new)
            .insert(handle, mode);
    }
    if mode == 0 {
        return;
    }
    use std::sync::{Mutex, OnceLock};
    static SEEN: OnceLock<Mutex<std::collections::HashSet<(u32, u32)>>> = OnceLock::new();
    let seen = SEEN.get_or_init(|| Mutex::new(std::collections::HashSet::new()));
    let mut seen = seen.lock().unwrap_or_else(|e| e.into_inner());
    if seen.insert((handle, mode)) {
        let (name, dw, dh) = match mode {
            1 => ("2X", width * 2, height),
            2 => ("4X", width * 2, height * 2),
            _ => ("an unrecognised mode", width, height),
        };
        tracing::info!(
            target: "vitars::status",
            "gxm render target {handle:#x} ({width}x{height}) was created MULTISAMPLED ({name}) by sceGxmCreateRenderTarget (params {params:#x}), \
             so on hardware its depth surface is {dw}x{dh} samples. This is the REQUEST; whether \
             a pass through this target got it is the renderer's own MULTISAMPLE granted/REFUSED \
             line, and a refusal is a warning"
        );
    }
}

/// int sceGxmCreateContext(const SceGxmContextParams *params, SceGxmContext **context)
///
/// The context IS the guest's `params->hostMem`. On hardware GXM builds its context inside
/// that buffer - the guest allocates it, passes it, and the returned `SceGxmContext *` points
/// into it - and every `sceGxmSet*` writes one field of the structure there. Putting the
/// sticky state where the hardware puts it is what lets those setters be INLINED into guest
/// code instead of crossing the host boundary 1,240 times a frame; see [`super::gxmctx`].
///
/// # Why this refuses rather than falls back
/// `hostMem` is not optional and `SCE_GXM_MINIMUM_CONTEXT_HOST_MEM_SIZE` is 2 KB, so a title
/// that passes null or a short buffer is one GXM itself would reject. Handing back an opaque
/// handle anyway would leave every later setter writing to an address that is not a context
/// and every draw reading a state nobody wrote - a wrong picture with no error, thousands of
/// frames from the cause.
pub(in crate::vita) fn create_context(ctx: &mut GuestCtx, st: &mut VitaState) -> crate::SvcOutcome {
    let params = ctx.arg(0);
    let out = ctx.arg(1);
    let host_mem = ctx.read_u32(params + CTX_PARAMS_HOST_MEM);
    let host_mem_size = ctx.read_u32(params + CTX_PARAMS_HOST_MEM_SIZE);
    if host_mem == 0 || host_mem_size < gxmctx::BYTES {
        return crate::SvcOutcome::Fatal(format!(
            "sceGxmCreateContext with hostMem={host_mem:#x} size={host_mem_size} - the context \
             state lives in hostMem (as it does on hardware) and needs {} bytes of the {} GXM \
             itself requires",
            gxmctx::BYTES,
            gxmctx::MINIMUM_HOST_MEM
        ));
    }
    gxmctx::init(ctx, host_mem);
    st.adopt_gxm_context(host_mem);
    // The default-uniform ring is attached HERE rather than lazily at the first reserve,
    // because the emitted inline reserve reads a ring that is already there and hands the
    // call back to the host when it is not. Doing it once at create means the very first
    // reserve of a run is the only one that could ever have needed the host, and even that
    // one does not.
    st.attach_uniform_ring(ctx, host_mem);
    ctx.write_u32(out, host_mem);
    ctx.ret(0);
    crate::SvcOutcome::Continue
}

// --- Deferred contexts and command lists (see `VitaState::replay_command_list`) ------------

/// `SCE_GXM_ERROR_NOT_WITHIN_SCENE`.
pub(in crate::vita) const SCE_GXM_ERROR_NOT_WITHIN_SCENE: i32 = 0x805B_0006u32 as i32;
/// `SCE_GXM_ERROR_WITHIN_COMMAND_LIST` / `NOT_WITHIN_COMMAND_LIST`.
pub(in crate::vita) const SCE_GXM_ERROR_WITHIN_COMMAND_LIST: i32 = 0x805B_002Cu32 as i32;
pub(in crate::vita) const SCE_GXM_ERROR_NOT_WITHIN_COMMAND_LIST: i32 = 0x805B_002Du32 as i32;
/// Word 0 of a `SceGxmCommandList` (0x20 bytes, the caller's own) this engine filled: word 1
/// is the list's id. The 32 bytes are opaque to the title and copied by value, so the id is
/// position-independent - a copy executes the same list.
pub(in crate::vita) const COMMAND_LIST_MAGIC: u32 = 0x4C44_4D43; // "CMDL"

/// int sceGxmCreateDeferredContext(const SceGxmDeferredContextParams *params,
///     SceGxmContext **deferredContext)
///
/// `params` (0x30 bytes): hostMem and its size, the three memory callbacks and their user
/// data, and an optional initial VDM, vertex and fragment buffer. The context lives in
/// hostMem, laid out as an immediate context's block is, with its own default-uniform ring.
pub(in crate::vita) fn create_deferred_context(ctx: &mut GuestCtx, st: &mut VitaState) {
    let (params, out) = (ctx.arg(0), ctx.arg(1));
    if params == 0 || out == 0 {
        ctx.ret(SCE_GXM_ERROR_INVALID_POINTER as u32);
        return;
    }
    let host_mem = ctx.read_u32(params + CTX_PARAMS_HOST_MEM);
    if host_mem == 0 || ctx.read_u32(params + CTX_PARAMS_HOST_MEM_SIZE) < gxmctx::BYTES {
        ctx.ret(SCE_GXM_ERROR_INVALID_VALUE as u32);
        return;
    }
    gxmctx::init(ctx, host_mem);
    st.attach_uniform_ring(ctx, host_mem);
    let buffers =
        [0x18, 0x20, 0x28].map(|o| (ctx.read_u32(params + o), ctx.read_u32(params + o + 4)));
    st.deferred_contexts.insert(
        host_mem,
        crate::host_calls::DeferredContext {
            recording: None,
            buffers,
        },
    );
    ctx.write_u32(out, host_mem);
    ctx.ret(0);
}

/// The checks every deferred-only call makes: NULL is INVALID_POINTER, an immediate context
/// is INVALID_VALUE.
pub(in crate::vita) fn deferred_check(st: &VitaState, context: u32) -> Result<(), i32> {
    if context == 0 {
        Err(SCE_GXM_ERROR_INVALID_POINTER)
    } else if !st.is_deferred_context(context) {
        Err(SCE_GXM_ERROR_INVALID_VALUE)
    } else {
        Ok(())
    }
}

/// int sceGxmDestroyDeferredContext(SceGxmContext *deferredContext): refused while a list is
/// being recorded. Lists already ended stay executable - they are the caller's data.
pub(in crate::vita) fn destroy_deferred_context(ctx: &mut GuestCtx, st: &mut VitaState) {
    let context = ctx.arg(0);
    let r = match deferred_check(st, context) {
        Err(e) => e,
        Ok(()) if st.deferred_contexts[&context].recording.is_some() => {
            SCE_GXM_ERROR_WITHIN_COMMAND_LIST
        }
        Ok(()) => {
            st.deferred_contexts.remove(&context);
            0
        }
    };
    ctx.ret(r as u32);
}

/// int sceGxmBeginCommandList(SceGxmContext *deferredContext): start recording.
pub(in crate::vita) fn begin_command_list(ctx: &mut GuestCtx, st: &mut VitaState) {
    let context = ctx.arg(0);
    let r = match deferred_check(st, context) {
        Err(e) => e,
        Ok(()) => match st.deferred_contexts.get_mut(&context) {
            Some(d) if d.recording.is_some() => SCE_GXM_ERROR_WITHIN_COMMAND_LIST,
            Some(d) => {
                d.recording = Some(Vec::new());
                0
            }
            None => SCE_GXM_ERROR_INVALID_VALUE,
        },
    };
    ctx.ret(r as u32);
}

/// int sceGxmEndCommandList(SceGxmContext *deferredContext, SceGxmCommandList *commandList):
/// stop recording and fill the caller's 32-byte list with this engine's handle to it.
pub(in crate::vita) fn end_command_list(ctx: &mut GuestCtx, st: &mut VitaState) {
    let (context, list) = (ctx.arg(0), ctx.arg(1));
    let r = match deferred_check(st, context) {
        Err(e) => e,
        Ok(()) if list == 0 => SCE_GXM_ERROR_INVALID_POINTER,
        Ok(()) => match st
            .deferred_contexts
            .get_mut(&context)
            .and_then(|d| d.recording.take())
        {
            None => SCE_GXM_ERROR_NOT_WITHIN_COMMAND_LIST,
            Some(draws) => {
                let id = st.command_lists.len() as u32;
                st.command_lists.push(draws);
                let mut words = [0u8; 32];
                words[0..4].copy_from_slice(&COMMAND_LIST_MAGIC.to_le_bytes());
                words[4..8].copy_from_slice(&id.to_le_bytes());
                ctx.write_bytes(list, &words);
                0
            }
        },
    };
    ctx.ret(r as u32);
}

/// int sceGxmExecuteCommandList(SceGxmContext *immediateContext, SceGxmCommandList *commandList):
/// splice the list's draws into the open scene, at this point in it. Only an immediate
/// context inside a scene may execute one; a list may be executed any number of times.
pub(in crate::vita) fn execute_command_list(ctx: &mut GuestCtx, st: &mut VitaState) {
    let (context, list) = (ctx.arg(0), ctx.arg(1));
    let r = if context == 0 || list == 0 {
        SCE_GXM_ERROR_INVALID_POINTER
    } else if st.is_deferred_context(context) {
        SCE_GXM_ERROR_INVALID_VALUE
    } else if !st.scene_open() {
        SCE_GXM_ERROR_NOT_WITHIN_SCENE
    } else if ctx.read_u32(list) != COMMAND_LIST_MAGIC
        || !st.replay_command_list(ctx, ctx.read_u32(list + 4))
    {
        SCE_GXM_ERROR_INVALID_VALUE
    } else {
        0
    };
    ctx.ret(r as u32);
}

/// int sceGxmSetDeferredContext{Vdm,Vertex,Fragment}Buffer(SceGxmContext *deferredContext,
///     void *mem, SceSize size): the memory the next list draws on. Only between lists; a
/// vertex or fragment buffer under 1 KiB, or memory given with no size, is INVALID_VALUE.
/// `which` is 0 VDM, 1 vertex, 2 fragment.
pub(in crate::vita) fn set_deferred_buffer(ctx: &mut GuestCtx, st: &mut VitaState, which: usize) {
    let (context, mem, size) = (ctx.arg(0), ctx.arg(1), ctx.arg(2));
    let r = match deferred_check(st, context) {
        Err(e) => e,
        Ok(()) if st.deferred_contexts[&context].recording.is_some() => {
            SCE_GXM_ERROR_WITHIN_COMMAND_LIST
        }
        Ok(()) if which != 0 && ((size != 0 && size < 1024) || (mem != 0 && size == 0)) => {
            SCE_GXM_ERROR_INVALID_VALUE
        }
        Ok(()) => {
            if let Some(d) = st.deferred_contexts.get_mut(&context) {
                d.buffers[which] = (mem, size);
            }
            0
        }
    };
    ctx.ret(r as u32);
}

/// int sceGxmGetDeferredContext{Vdm,Vertex,Fragment}Buffer(const SceGxmContext *deferredContext,
///     void **mem): the buffer last given.
pub(in crate::vita) fn get_deferred_buffer(ctx: &mut GuestCtx, st: &mut VitaState, which: usize) {
    let (context, out) = (ctx.arg(0), ctx.arg(1));
    let r = match deferred_check(st, context) {
        Err(e) => e,
        Ok(()) if out == 0 => SCE_GXM_ERROR_INVALID_POINTER,
        Ok(()) if st.deferred_contexts[&context].recording.is_some() => {
            SCE_GXM_ERROR_WITHIN_COMMAND_LIST
        }
        Ok(()) => {
            ctx.write_u32(out, st.deferred_contexts[&context].buffers[which].0);
            0
        }
    };
    ctx.ret(r as u32);
}

/// A draw made on a deferred context is RECORDED rather than drawn: `Some(answer)` when
/// `context` is deferred (0, or NOT_WITHIN_COMMAND_LIST outside a list), `None` for an
/// immediate context, which draws as usual.
pub(in crate::vita) fn defer_draw(ctx: &GuestCtx, st: &mut VitaState, draw: crate::host_calls::DeferredDraw) -> Option<i32> {
    let context = ctx.arg(0);
    st.is_deferred_context(context).then(|| {
        if st.record_deferred_draw(ctx, context, draw) {
            0
        } else {
            SCE_GXM_ERROR_NOT_WITHIN_COMMAND_LIST
        }
    })
}

/// `SceGxmContextParams` field offsets (vitasdk `gxm.h`): `void *hostMem` then
/// `SceSize hostMemSize`.
pub(in crate::vita) const CTX_PARAMS_HOST_MEM: u32 = 0x00;
pub(in crate::vita) const CTX_PARAMS_HOST_MEM_SIZE: u32 = 0x04;

/// A create-call that writes a fresh opaque handle to its out-pointer at
/// positional argument `out_arg`, returning 0.
pub(in crate::vita) fn out_handle(ctx: &mut GuestCtx, st: &mut VitaState, out_arg: usize) {
    let out = ctx.arg(out_arg);
    let handle = st.new_handle();
    ctx.write_u32(out, handle);
    ctx.ret(0);
}

/// int sceGxmShaderPatcherRegisterProgram(patcher, const SceGxmProgram
///     *programHeader, SceGxmShaderPatcherId *programId)
/// Records the program header so a later GetProgramFromId can return it, and hands
/// back the opaque id.
pub(in crate::vita) fn register_program(ctx: &mut GuestCtx, st: &mut VitaState) {
    let program_header = ctx.arg(1);
    let out = ctx.arg(2);
    let id = st.register_shader_program(program_header);
    ctx.write_u32(out, id);
    ctx.ret(0);
}

/// const SceGxmProgram *sceGxmShaderPatcherGetProgramFromId(SceGxmShaderPatcherId
///     programId)
/// Returns the program header the guest registered under `programId`.
pub(in crate::vita) fn get_program_from_id(ctx: &mut GuestCtx, st: &mut VitaState) {
    let id = ctx.arg(0);
    let program = st.shader_program(id);
    ctx.ret(program);
}

/// int sceGxmShaderPatcherSetUserData(SceGxmShaderPatcher *shaderPatcher, void *userData)
///
/// One opaque word GXM keeps beside the patcher. It exists for the host-callback
/// allocator a title can give `sceGxmShaderPatcherCreate`: those callbacks are handed the
/// patcher and nothing else, so this is where they find their own context. Stored against
/// the patcher HANDLE, which is the identity the guest was given.
pub(in crate::vita) fn shader_patcher_set_user_data(ctx: &mut GuestCtx, st: &mut VitaState) {
    let patcher = ctx.arg(0);
    let user_data = ctx.arg(1);
    st.set_shader_patcher_user_data(patcher, user_data);
    ctx.ret(0);
}

/// void *sceGxmShaderPatcherGetUserData(SceGxmShaderPatcher *shaderPatcher)
///
/// NULL for a patcher that was never given one, which is what GXM returns for a patcher
/// created with a null `userData` - not an error, and not a value to invent.
pub(in crate::vita) fn shader_patcher_get_user_data(ctx: &mut GuestCtx, st: &mut VitaState) {
    let patcher = ctx.arg(0);
    let data = st.shader_patcher_user_data(patcher);
    ctx.ret(data);
}

/// SceBool sceGxmProgramIsFragColorUsed(const SceGxmProgram *program)
///
/// Whether the fragment program reads the FRAME BUFFER as an input. Answered from the
/// program's own instructions (`vitars_shader::fragment_uses_frag_color`) - the same
/// bytes the hardware library would reflect over - rather than from anything this engine
/// decided about the program afterwards. See that function for why it is deliberately not
/// the renderer's `fragment_reads_dest_color`.
///
/// A title asks this to decide whether a fragment program may be used with a colour
/// surface whose format it must first check, so a wrong answer here is a wrong pipeline,
/// not a cosmetic one.
pub(in crate::vita) fn program_is_frag_color_used(ctx: &mut GuestCtx, st: &mut VitaState) {
    let program = ctx.arg(0);
    let blob = st.program_blob(ctx, program);
    let used = vitars_shader::fragment_uses_frag_color(&blob);
    ctx.ret(used as u32);
}

/// SceBool sceGxmProgramIsDiscardUsed(const SceGxmProgram *program)
///
/// Whether the fragment program can discard a fragment, answered from the program's own
/// instructions (`vitars_shader::fragment_uses_discard`) - the bytes the hardware
/// library reflects over, as `sceGxmProgramIsFragColorUsed` is.
pub(in crate::vita) fn program_is_discard_used(ctx: &mut GuestCtx, st: &mut VitaState) {
    let program = ctx.arg(0);
    let blob = st.program_blob(ctx, program);
    ctx.ret(vitars_shader::fragment_uses_discard(&blob) as u32);
}

/// SceBool sceGxmProgramIsDepthReplaceUsed(const SceGxmProgram *program)
///
/// Whether the fragment program writes its own depth, answered from its instructions
/// (`vitars_shader::fragment_replaces_depth`).
pub(in crate::vita) fn program_is_depth_replace_used(ctx: &mut GuestCtx, st: &mut VitaState) {
    let program = ctx.arg(0);
    let blob = st.program_blob(ctx, program);
    ctx.ret(vitars_shader::fragment_replaces_depth(&blob) as u32);
}

/// SceBool sceGxmProgramIsSpriteCoordUsed(const SceGxmProgram *program)
///
/// Whether the fragment program reads the sprite coordinate, answered from the
/// program's own varying descriptors: the SPRITECOORD bit of the same
/// reflection `sceGxmProgramGetFragmentProgramInputs` reports, so the two
/// cannot disagree about a program. A vertex or null program answers false,
/// as the inputs reflection answers 0 for both.
pub(in crate::vita) fn program_is_sprite_coord_used(ctx: &mut GuestCtx, _st: &mut VitaState) {
    let program = ctx.arg(0);
    let inputs = fragment_program_inputs(ctx, program);
    ctx.ret(u32::from(inputs & FRAGMENT_INPUT_SPRITECOORD != 0));
}

/// Byte offset, in a GXP program header, of the program TYPE byte (bit 0: fragment), and the
/// bit of it that says the fragment colour is emitted through the OUTPUT bank in the surface's
/// native format rather than through a primary-attribute register.
pub(in crate::vita) const GXP_TYPE_OFF: usize = 0x14;
pub(in crate::vita) const GXP_TYPE_NATIVE_COLOR: u8 = 0x40;

/// SceBool sceGxmProgramIsNativeColorUsed(const SceGxmProgram *program)
///
/// Answered from the program's own header, as the hardware library reads it: bit 6 of the
/// type byte at +0x14. ESTABLISHED, not assumed: over 1,362 retail fragment programs taken
/// from the titles in this tree, every program whose instructions write the OUTPUT bank has
/// that bit set, and no program with it clear ever writes that bank - the native/non-native
/// split `vitars_shader` infers from the instruction stream. The one program with the
/// bit set that does not write the bank writes no colour register at all, the case the
/// inference cannot classify and the header can. A blob that is not a GXP answers false.
pub(in crate::vita) fn program_is_native_color_used(ctx: &mut GuestCtx, st: &mut VitaState) {
    let program = ctx.arg(0);
    let blob = st.program_blob(ctx, program);
    let native = blob.starts_with(b"GXP\0")
        && blob
            .get(GXP_TYPE_OFF)
            .is_some_and(|t| t & GXP_TYPE_NATIVE_COLOR != 0);
    ctx.ret(native as u32);
}

/// int sceGxmInitialize(const SceGxmInitializeParams *params)
pub(in crate::vita) fn initialize(ctx: &mut GuestCtx, st: &mut VitaState) {
    let params = ctx.arg(0);
    st.display_queue_cb = ctx.read_u32(params + INIT_CB_OFFSET);
    st.display_queue_cb_data_size = ctx.read_u32(params + INIT_CB_DATA_SIZE_OFFSET);
    // How many frames the title may have in flight. Ignoring it forced every title to a
    // depth of one, which costs a self-pacing title a whole display period per frame -
    // see `VitaState::pace_flip`.
    st.set_display_queue_depth(ctx.read_u32(params + INIT_MAX_PENDING_OFFSET));
    ctx.ret(0);
}

// --- SceGxmProgram reflection over the real gxp parameter table -------------
//
// The compiled shader (`SceGxmProgram`) carries a table of `SceGxmProgramParameter`
// records that a title reflects over to build its own uniform/attribute bookkeeping.
// Layout (stable across the public permissive gxp tooling, verified against the real
// shaders in the game image): the program header holds `parameter_count` at +0x24 and
// `parameters_offset` at +0x28 (relative to the +0x28 field itself); each parameter is
// a 16-byte record - `name_offset` (i32, relative to the record) at +0x00, a packed
// u16 at +0x04 (`category`:4, `type`:4, `component_count`:4, `container_index`:4),
// `array_size` (u32) at +0x08, and `resource_index` (u32) at +0x0C.
pub(in crate::vita) const GXP_PARAM_COUNT_OFF: u32 = 0x24;
pub(in crate::vita) const GXP_PARAMS_OFF_OFF: u32 = 0x28;
pub(in crate::vita) const GXM_PARAM_SIZE: u32 = 16;

/// Byte offset of the header's `default_uniform_buffer_count`, which counts 32-bit SA
/// registers (so the byte size is four times it).
pub(crate) const GXP_DEFAULT_UNIFORM_BUFFER_COUNT_OFF: u32 = 0x64;

/// Largest `default_uniform_buffer_count` taken at face value. Beyond this the header did
/// not resolve to a real program, and the size is clamped rather than used to size an
/// allocation.
///
pub(crate) const DEFAULT_UNIFORM_BUFFER_MAX_WORDS: u32 = 4096;

/// Base guest address of the parameter array for `program`.
pub(in crate::vita) fn params_base(ctx: &GuestCtx, program: u32) -> u32 {
    program
        .wrapping_add(GXP_PARAMS_OFF_OFF)
        .wrapping_add(ctx.read_u32(program.wrapping_add(GXP_PARAMS_OFF_OFF)))
}

/// The packed u16 attribute word (`category`/`type`/`component_count`/`container_index`).
pub(in crate::vita) fn param_word(ctx: &GuestCtx, param: u32) -> u32 {
    ctx.read_u32(param.wrapping_add(4)) & 0xffff
}

/// Byte offset of the packed attribute word within a `SceGxmProgramParameter`.
pub(in crate::vita) const GXM_PARAM_WORD_OFF: u32 = 4;

/// unsigned int sceGxmProgramGetParameterCount(const SceGxmProgram *program)
pub(in crate::vita) fn program_get_parameter_count(ctx: &mut GuestCtx) {
    let program = ctx.arg(0);
    let count = ctx.read_u32(program.wrapping_add(GXP_PARAM_COUNT_OFF));
    ctx.ret(count);
}

/// const SceGxmProgramParameter *sceGxmProgramGetParameter(program, unsigned int index)
pub(in crate::vita) fn program_get_parameter(ctx: &mut GuestCtx) {
    let program = ctx.arg(0);
    let index = ctx.arg(1);
    ctx.ret(params_base(ctx, program).wrapping_add(index.wrapping_mul(GXM_PARAM_SIZE)));
}

/// SceGxmParameterCategory sceGxmProgramParameterGetCategory(param)
pub(in crate::vita) fn param_get_category(ctx: &mut GuestCtx) {
    let param = ctx.arg(0);
    ctx.ret(param_word(ctx, param) & 0xf);
}

/// SceGxmParameterType sceGxmProgramParameterGetType(param)
pub(in crate::vita) fn param_get_type(ctx: &mut GuestCtx) {
    let param = ctx.arg(0);
    ctx.ret((param_word(ctx, param) >> 4) & 0xf);
}

/// SceBool sceGxmProgramParameterIsSamplerCube(param): bit 28 of the packed word - the bit the
/// shader container parser established marks a cube sampler (`vitars_shader` container's
/// `SAMPLER_CUBE_BIT`).
pub(in crate::vita) fn param_is_sampler_cube(ctx: &mut GuestCtx) {
    let param = ctx.arg(0);
    ctx.ret((ctx.read_u32(param.wrapping_add(GXM_PARAM_WORD_OFF)) >> 28) & 1);
}

/// int sceGxmPushUserMarker / sceGxmSetUserMarker(SceGxmContext *context, const char *tag),
/// int sceGxmPopUserMarker(SceGxmContext *context): annotations for a GPU capture tool. They
/// change nothing that is drawn, so they succeed and are otherwise ignored.
pub(in crate::vita) fn user_marker(ctx: &mut GuestCtx) {
    ctx.ret(0);
}

/// unsigned int sceGxmProgramParameterGetComponentCount(param)
pub(in crate::vita) fn param_get_component_count(ctx: &mut GuestCtx) {
    let param = ctx.arg(0);
    ctx.ret((param_word(ctx, param) >> 8) & 0xf);
}

/// unsigned int sceGxmProgramParameterGetContainerIndex(param)
pub(in crate::vita) fn param_get_container_index(ctx: &mut GuestCtx) {
    let param = ctx.arg(0);
    ctx.ret((param_word(ctx, param) >> 12) & 0xf);
}

/// SceBool sceGxmProgramParameterIsRegFormat(const SceGxmProgram *program, param)
///
/// Whether a vertex ATTRIBUTE parameter is fed to the program as raw untyped register words
/// (the shader unpacks the bits itself) rather than as a typed, normalised value. The
/// answer lives in the program's vertex-varyings block, not in the parameter: bit
/// `resource_index` (the attribute's PA register) of the untyped-register mask at block
/// +8. The block is found through the header's self-relative `varyings_offset` at +0x2c,
/// the same way the recompiler's container parse finds it. Only the low 32 bits of the
/// mask are trustworthy (the block overlays its count word on the upper half), and no
/// program has more attribute registers than that. Every non-attribute parameter is 0.
/// A sports title's engine asks this of each attribute while building its vertex layouts.
pub(in crate::vita) fn param_is_reg_format(ctx: &mut GuestCtx) {
    let program = ctx.arg(0);
    let param = ctx.arg(1);
    let is_attribute = param_word(ctx, param) & 0xf == 0;
    let reg = if is_attribute && program != 0 {
        let field = program.wrapping_add(0x2c);
        let block = field.wrapping_add(ctx.read_u32(field));
        let mask = ctx.read_u32(block.wrapping_add(8));
        let index = ctx.read_u32(param.wrapping_add(12));
        if index < 32 { (mask >> index) & 1 } else { 0 }
    } else {
        0
    };
    ctx.ret(reg);
}

/// unsigned int sceGxmProgramParameterGetIndex(const SceGxmProgram *program, param)
///
/// The parameter's position in the program's parameter array: the array starts at the
/// header's self-relative `parameters_offset` (+0x28, added to that field's own address)
/// and each entry is 16 bytes, so the index is the byte distance over 16. A parameter that
/// does not lie in the array (or a null program) answers 0, which is what the hardware's
/// arithmetic would also give for the first entry.
pub(in crate::vita) fn param_get_index(ctx: &mut GuestCtx) {
    let program = ctx.arg(0);
    let param = ctx.arg(1);
    let index = if program != 0 {
        let field = program.wrapping_add(0x28);
        let first = field.wrapping_add(ctx.read_u32(field));
        param.wrapping_sub(first) / 16
    } else {
        0
    };
    ctx.ret(index);
}

/// unsigned int sceGxmProgramParameterGetArraySize(param)
pub(in crate::vita) fn param_get_array_size(ctx: &mut GuestCtx) {
    let param = ctx.arg(0);
    ctx.ret(ctx.read_u32(param.wrapping_add(8)));
}

/// unsigned int sceGxmProgramParameterGetResourceIndex(param)
pub(in crate::vita) fn param_get_resource_index(ctx: &mut GuestCtx) {
    let param = ctx.arg(0);
    ctx.ret(ctx.read_u32(param.wrapping_add(0xC)));
}

/// const char *sceGxmProgramParameterGetName(param): the name string lives at
/// `param + name_offset` (a signed byte offset relative to the record).
pub(in crate::vita) fn param_get_name(ctx: &mut GuestCtx) {
    let param = ctx.arg(0);
    let name_off = ctx.read_u32(param) as i32;
    ctx.ret(param.wrapping_add(name_off as u32));
}

/// const SceGxmProgramParameter *sceGxmProgramFindParameterByName(program, name):
/// walk the real parameter table and return the first record whose name matches, or
/// null. Returning a real record (not an opaque token) lets a title reflect on the
/// match with the accessors above - the resource index, container, type, etc.
///
/// # This was memoized, and the memoization was REVERTED. Do not re-add it.
/// The obvious optimisation - build a name -> record map per program and hash into it -
/// was implemented, tested and MEASURED on 2026-08-08e, and it is worth nothing: over a
/// 2000-frame boot-inclusive window of a real title, 24,760 calls went from 0.58 to 0.57
/// us each, a saving of 0.2 ms in 19 s.
///
/// The reason is that the walk was never the cost. The line below it - reading the
/// REQUESTED name out of guest memory - happens on every call whatever the lookup does,
/// and it dominates. Caching removed the cheap half. In exchange it added a per-program
/// cache keyed by a guest ADDRESS, which a title may reuse for a different shader: two
/// programs agreeing in parameter count and parameters offset, and sharing a name, would
/// return the WRONG record - a uniform written to the wrong place, surfacing as a shading
/// bug nowhere near here. That is a real hazard bought for 0.01 us a call.
pub(in crate::vita) fn find_parameter(ctx: &mut GuestCtx, _st: &mut VitaState) {
    let program = ctx.arg(0);
    let want = ctx.read_cstr(ctx.arg(1), 256);
    let count = ctx.read_u32(program.wrapping_add(GXP_PARAM_COUNT_OFF));
    let base = params_base(ctx, program);
    for i in 0..count {
        let p = base.wrapping_add(i.wrapping_mul(GXM_PARAM_SIZE));
        let name_off = ctx.read_u32(p) as i32;
        if ctx.read_cstr(p.wrapping_add(name_off as u32), 256) == want {
            ctx.ret(p);
            return;
        }
    }
    ctx.ret(0);
}

/// Marks a `SceGxmColorSurface` this implementation initialised, in the first of the
/// eight opaque words hardware GXM fills with PBE state (`pbeSidebandWord` +
/// `pbeEmitWords[6]` + `outputRegisterSize` = 32 bytes, ahead of `backgroundTex`).
///
/// The surface's identity has to live IN the guest struct, not only in a host table
/// keyed by the struct's address, because a title is entitled to COPY the struct - and
/// a retail racer does: it initialises its nine render targets into a static array and then
/// assigns each into a per-pass command object, so every `sceGxmBeginScene` in a race
/// frame names an address `sceGxmColorSurfaceInit` was never called with. Address-keyed
/// lookup then reports "no surface" for exactly the render-to-texture passes that draw
/// the world, and only the final composite (the HUD) survives to be rendered.
pub(in crate::vita) const COLOR_SURFACE_MAGIC: u32 = 0x5343_5356;

/// Byte offsets of our fields within the surface's opaque word block.
pub(in crate::vita) const CS_FORMAT: u32 = 4;
pub(in crate::vita) const CS_TYPE: u32 = 8;
pub(in crate::vita) const CS_WIDTH: u32 = 12;
pub(in crate::vita) const CS_HEIGHT: u32 = 16;
pub(in crate::vita) const CS_STRIDE: u32 = 20;
pub(in crate::vita) const CS_DATA: u32 = 24;
pub(in crate::vita) const CS_SCALE: u32 = 28;

/// Byte offset of the `SceGxmTexture backgroundTex` a `SceGxmColorSurface` ends with.
///
/// `SceGxmColorSurface` is **0x30 bytes**, not 0x20: `pbeSidebandWord` + `pbeEmitWords[6]` +
/// `outputRegisterSize` fill the first 32, and a whole 16-byte `SceGxmTexture` follows
/// (vitasdk `gxm.h`, `VITASDK_BUILD_ASSERT_EQ(0x30, SceGxmColorSurface)`).
pub(in crate::vita) const CS_BACKGROUND_TEX: u32 = 32;


mod program;
mod scene;
mod state;
mod surface;
mod transfer;

pub(in crate::vita) use program::*;
pub(crate) use scene::*;
pub(crate) use state::*;
pub(in crate::vita) use surface::*;
pub(crate) use transfer::*;
pub use transfer::report_completed_early;

#[cfg(test)]
mod tests;
