//! Fast imports: the host calls whose whole handler is a few word stores
//! into the GXM context block (or one register write), described as data so
//! an engine can answer them without taking the host lock.
//!
//! # The contract
//! Every entry in [`FAST_IMPORTS`] was read against its handler body: the
//! handler stores exactly the words [`plan`] produces, returns exactly
//! [`FastPlan::ret`], and touches no host state. The test at the bottom
//! dispatches the real handler for every NID in the table and compares
//! guest memory and both register files byte for byte, so a handler that
//! grows a side effect fails there instead of drifting silently.
//!
//! What a fast import does NOT reproduce is the dispatch wrapper's
//! diagnostics (call table, NID digest, host-write watch, import-class
//! timing), its capture trace and observer notifications, and its
//! net/capture waiter pumping: a waiter is pumped at the
//! next host-path call instead of this one. Guest-visible state - memory,
//! registers, outcome - is identical; the frame line's fast-import counter
//! is where the skipped crossings are accounted.
//!
//! # Phase B: the adopted-context families
//! `sceGxmSetFragmentTexture` / `SetVertexTexture`, the
//! default-uniform reserves and the default-uniform setters do not
//! write through the context pointer in r0: their handlers write the
//! context the host adopted at `sceGxmCreateContext` - unless r0
//! names a DEFERRED context, which dispatch swaps in as the adopted
//! context for the call, so the call writes that block instead.
//! Their fast forms therefore need the adopted context AND r0
//! naming it exactly: any other r0 (a deferred context above all)
//! falls back whole. The engine caches the adopted context from
//! the host after every host-path dispatch and drops the cache at
//! every resume boundary - the only points
//! where adoption can change under the cooperative scheduler, the
//! same argument `FastImport::ThreadId` rests on. Uncached or zero,
//! they fall back whole, so the handlers' no-context reports still
//! fire. Within that gate each is guest memory alone: a texture bind
//! copies the four control words into the sampler slot, a reserve
//! bumps the ring cursor already in the block and records the
//! binding, a default-uniform setter records the guest's buffer.
//! The doubtful shapes fall back: an out-of-range unit (its dropped-
//! bind warning), a reserve whose bound program carries no stamped
//! handle (the handler reflects it), a ring with no base or one the
//! reserve would wrap (the handler allocates and warns), and a
//! vertex reserve while the uniform-poison diagnostic is armed.
//! Diagnostic loss beyond phase A's: the texture-bind counters and
//! the reserve trace line are host bookkeeping the fast forms skip.
//!
//! # Lightweight mutexes
//! `sceKernelLockLwMutex` / `TryLock` / `Unlock` in their count-1
//! uncontended form are guest memory alone by design: identity,
//! owner, depth and the parked-waiter count are the four words of
//! the work area (`crate::vita::lwwork`), whose `fast_lock` /
//! `fast_unlock` guards this plan mirrors. Only a FREE take and an
//! owner release with nobody parked are claimed; recursion (the
//! handler's non-recursive refusal needs the creation attr, which
//! is host state), contention, a copy, an unstamped or deleted
//! work area and any other count fall back whole. The `_CB` lock
//! variant is absent: it also processes pending callbacks. The
//! owner written is the scheduler's current thread, handed to
//! [`plan`] by the engine - not the fiber-logical thread id.
//!
//! # Kernel mutexes
//! `sceKernelLockMutex` / `TryLock` / `Unlock` in their count-1
//! uncontended form are the same four words, in the kernel mutex
//! table inside the host-mirror block (`crate::vita::kmutex`):
//! the entry the uid indexes names the uid, its owner, its depth
//! and its parked-waiter count. The table's address is host
//! state, cached by the engine as the SA bank is - placed before
//! the guest runs and never moved - and answered only under the
//! preemptive scheduler, the one model where ownership is
//! tracked at all. Only a FREE take and an owner release with
//! nobody parked are claimed; recursion (the handler's
//! non-recursive refusal needs the creation attr, which is host
//! state), contention, a colliding or deleted mutex (no entry
//! names it), an opened alias (its entry names the creating
//! uid, not the alias) and any other count fall back whole.
//! The `_CB` lock spellings are absent: they also process
//! pending callbacks. One title's opening movie runs two 8 kHz
//! poll loops over one kernel mutex - some 198 lock/unlock
//! pairs a frame, each pair two host crossings before this.
//! # Lightweight-cond signals
//! `sceKernelSignalLwCond` / `SignalLwCondAll` / `SignalLwCondTo`
//! with nobody parked are a bare `ret(0)`: a cond has no memory, so
//! a signal no waiter hears changes nothing. The parked count is
//! published in the work area (`crate::vita::lwcond`), stale-high at
//! worst, so the fast form claims exactly the canonical stamped
//! area reading zero waiters. A waiter, a byte copy, an unknown or
//! deleted area all fall back whole - the first for its wake, the
//! rest for the host's resolution and error. This is the crossing
//! a producer poll loop (`lock; signalCond; unlock`, some 198
//! iterations a frame in one title's opening movie) still paid
//! after its mutex forms went fast.
//!
//! # Clock reads
//! The process/system clock spellings (`GetProcessTime{,Wide,Low}`
//! and their `Core` twins, `GetSystemTimeWide`, `LibcClock`) are one
//! pure function of the virtual clock, differing only in where the
//! value lands: through the r0 pointer, in the r0/r1 return pair, or
//! truncated to r0. The clock cannot move while guest code runs - it
//! advances in the scheduler (quantum charge, flip, idle jump) and
//! inside host dispatches, never between them - so the engine caches
//! it after every host-path dispatch and drops the cache at every
//! resume boundary, the points where it can observably change. A
//! cached read is therefore the exact answer the handler would have
//! given, not an approximation of it. Uncached, they fall back whole.
//! The cache is only ever filled under the preemptive scheduler:
//! `LibcClock` reads the world's frame-stamped clock in the
//! run-to-completion host, where the spellings disagree, and one
//! cache serves them all (`VitaState::fast_clock_us`).
//! `sceDisplayGetVcount` and the RTC tick spellings are the same
//! pure function of that cached clock (vblank units; the wall
//! epoch plus the clock), so they ride the same cache and gate.
//! `sceRtcGetTickResolution` is the constant both hosts answer,
//! so it needs no cache.
//!
//! # TLS slot addresses
//! `sceKernelGetTLSAddr(key)` answers `base + 4 * key` over the
//! logical thread's one slot array, allocated on its first query
//! and stable until that thread is forgotten. The base is host
//! state, so it is cached from a host-path answer - only a valid
//! key's nonzero answer fills it, so the first query still
//! allocates on the host, an invalid key still gets its loud-once
//! report there, and an allocation failure (a null answer) is
//! never cached and retries. Retained and dropped exactly as the
//! thread id is: both answers are keyed by the logical thread, so
//! the fiber mapping behind them can only observably change at a
//! resume boundary or a non-Continue outcome. Uncached, or a key
//! past `TLS_KEY_MAX`, it falls back whole.
//!
//! # Bulk copies
//! `sceGxmSetUniformDataF` and the precomputed-state binds move
//! guest-sized runs, so their plans carry bounded copy descriptors
//! ([`FastCopy`]) instead of word writes. The dispatcher executes
//! the descriptors in order, then the word writes, stamping each
//! destination range before its bytes land and falling back whole
//! when a destination touches a code page. Each descriptor
//! snapshots its source before writing, so a source overlapping
//! its destination copies the bytes as they stood - the handlers'
//! own snapshot rule. The doubtful shapes fall back whole: a
//! precomputed bind naming any context but the adopted one (a
//! deferred context above all, which dispatch swaps in), an
//! uninitialised state, an F16 uniform (its packed halves are a
//! read-modify-write, not a copy), the uniform watch armed, a
//! component count over [`MAX_UNIFORM_COMPONENTS`], and any
//! source or destination range not wholly inside guest memory.
//! The uniform form also records into the fallback SA bank, whose
//! address the engine caches from the host: the bank is placed
//! before the guest runs and never moves, so a nonzero cached
//! address stays exact across resumes; uncached or zero, the
//! handler allocates it. Diagnostic loss beyond phase A's: the
//! fragment bind's texture-write counters are host bookkeeping
//! the fast form skips, as the texture binds' are.
//!
//! # Texture fields
//! The `sceGxmTexture` getters and setters whose whole handler is
//! a field read or read-modify-write of the guest-owned 16-byte
//! control words: data, dimensions, type, stride, mip count, LOD
//! bias/min, address modes, filters, gamma and normalize reads,
//! and validate. One title's single hottest host call was
//! `sceGxmTextureGetLodBias` (71,298 in a profile window), a pure
//! field read that crossed to the host whole. Error answers are
//! planned exactly (null, strided-unsupported, range checks in
//! handler order), as are the handlers' out-of-range reads-zero
//! and dropped writes. Absent: the format and palette forms
//! (host-recorded state), `SetGammaMode` (its first-call report),
//! and disabling normalize (its once-per-run report falls back).
//!
//! # AEABI compiler helpers
//! The SceRtabi helpers (`__aeabi_idiv` and kin, both the
//! SceLibKernel and SceSysmem spellings) are pure register
//! arithmetic: the core has no hardware divide, so the
//! compiler emits a call for every integer division, and the
//! 64-bit multiply/shift/compare and float-to-long forms ride
//! the same import table. Their handlers touch no guest
//! memory and no host state, so the plan is the arithmetic
//! itself, div0 extremes and wrapping minimum included; the
//! long divmod remainder lands in r2/r3
//! ([`FastPlan::ret_r2_r3`]), the one form writing past r1.
//! The div0 hooks write nothing at all: the value the
//! division yields is already in r0/r1, and the plan returns
//! it unchanged. What the fast forms skip is only the
//! dispatch wrapper's diagnostics, as every fast form does -
//! but here that wrapper (host lock, timing, census, trace)
//! was the whole cost of a division the guest makes in its
//! inner loops.
//!
//! # Return-zero annotations
//! The user markers and the validation toggle change nothing and
//! write nothing; their handlers are a bare `ret(0)`, so the fast
//! form is that return alone.
//!
//! # CAS-guarded sync forms and the atomic family
//! The mutex forms above and `sceKernelAtomic<Op><8|16|32>`
//! are read-modify-writes, so their plans carry a CAS
//! descriptor ([`FastCas`]) that [`apply`] executes FIRST,
//! stamped before the swap: exactly one parallel plan wins
//! it, and a loser lands nothing and falls back whole to the
//! host handler, registers untouched. The plan reads the
//! identity, waiter, count and owner words with SeqCst
//! atomic loads, and refuses a word the host backing cannot
//! swap atomically (unaligned), so the fast forms stay legal
//! when guest threads run in parallel. A release to zero
//! also clears the owner word with a second, best-effort
//! CAS (`cas_after`): if a new holder has already claimed
//! the mutex and written its own id, that swap fails and
//! leaves the new owner standing, where a plain store would
//! clobber it; if nobody has, the sentinel lands and the
//! take window never reads as the old owner's recursion.
//! A mutex release to zero is the Dekker pair: the owner
//! CAS and the count store, then a SeqCst waiter recheck
//! (`recheck`) - a waiter that published before the recheck
//! claims the count back by CAS (a barging holder's depth
//! is never stored over; a lost claim leaves it standing
//! and the waiter queues behind it) and falls back to the
//! host handoff, and a waiter that publishes after it
//! attempts the take on the park side instead of parking.
//! The lightweight contended bit remains the host queue's
//! mark in the count word; a restore claiming the count
//! back leaves the bit to the host handoff to restate. The
//! atomic family plans one step of the handler's own
//! `atomic_step` over a SeqCst load; a null, misaligned
//! or out-of-range store falls
//! back whole, so the handler's exact `Fatal` still fires,
//! and a no-store outcome (failed compare, `AddUnless`
//! meeting its comparand) linearizes at that load.
//!
//! # Deliberately absent
//! - `sceGxmSetVisibilityBuffer` and the back-visibility-test setters:
//!   their state lives on the host, not in the context block.
//! - Anything that can block, wake, flip or call back into the guest.
//!
//! The W-clamp/W-buffer ENABLE setters are present only in their
//! zero form: a nonzero enable reports once that the renderer records
//! but does not apply it, and that report must not be skipped. The
//! clamp VALUE setter has no such report at any value - it is one store
//! of the float's bit pattern - so it is ungated.

use super::gxm::{
    MAX_MIP_COUNT, SCE_GXM_ERROR_INVALID_ALIGNMENT, SCE_GXM_ERROR_INVALID_POINTER,
    SCE_GXM_ERROR_INVALID_TEXTURE_DATA_POINTER, SCE_GXM_ERROR_INVALID_VALUE,
    SCE_GXM_ERROR_UNSUPPORTED, STRIDE_BITS, TYPE_LINEAR_STRIDED, check_byte_stride,
    linear_stride_from_word0, mip_count_field, mip_count_of_field, pack_linear_stride, pot_type,
    texture_dims, texture_dims_field, texword0, texword3,
};
use super::gxmctx::{self, off};
use super::gxmprog;
use super::gxmstate;
use crate::host_calls::{cas_u32_bytes, load_u32_bytes, store_u32_bytes};
use crate::nid::{
    atomic as at, display as dn, gxm as g, libkernel as lk, lwsync as lw, processmgr as pm,
    services as sv, sync as sy,
};
use crate::vita::libkernel::{AtomicOp, atomic_step};
use crate::vita::{kmutex, lwcond, lwwork};
use crate::{REG_COUNT, SP, VFP_ARG_COUNT};

/// One fast import's shape. `offset` is a byte offset into the context
/// block the guest named in r0 (see [`super::gxmctx::off`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FastImport {
    /// `r1` stored at `context + offset`, return 0.
    Scalar { offset: u32 },
    /// As [`FastImport::Scalar`], but only when `r1 == 0`; a nonzero
    /// value falls back to the host handler (its once-per-run report).
    ScalarZeroOnly { offset: u32 },
    /// The s0 bit pattern stored at `context + offset`, return 0. The
    /// bits move verbatim - a signalling NaN stays one.
    ScalarVfp { offset: u32 },
    /// `count` consecutive words at `context + offset`, return 0. Core
    /// form takes arguments r1.. (spilling to the guest stack past r3,
    /// exactly as `GuestCtx::arg` reads them); VFP form takes s0.. .
    Run { offset: u32, count: u8, vfp: bool },
    /// `r2` stored at `context + offset + r1 * 4`, return 0, only when
    /// `r1 < max`; an out-of-range index falls back so the handler's
    /// dropped-bind warning still fires.
    Indexed { offset: u32, max: u32 },
    /// `sceKernelGetThreadId`: return the thread id the host handler
    /// last reported on this thread. The value is host state (the fiber
    /// runner mapping), so it cannot be derived in the engine; it is
    /// cached from a host-path answer, retained across host dispatches
    /// that continue the thread, and dropped at every resume boundary
    /// and after every non-Continue outcome - a call that moves the
    /// mapping blocks the caller, so those are the only points where
    /// it can observably change (the argument is
    /// `mirror::SLOT_THREAD_ID`'s). Uncached, it falls back.
    ThreadId,
    /// `sceKernelGetTLSAddr`: the cached slot-array base plus
    /// `4 * key` (r0), for a key within `TLS_KEY_MAX`. See the
    /// module docs for what fills and drops the cache.
    TlsAddr,
    /// A handler that is a bare `ret(0)`: no writes, no state.
    ReturnZero,
    /// `sceGxmSetFragmentTexture` / `SetVertexTexture`: copy the
    /// texture's four control words (zeros for a null texture) into
    /// sampler `r1`'s slot of the adopted context, return 0. An
    /// out-of-range unit falls back for its dropped-bind warning.
    Texture { vertex: bool },
    /// `sceGxmReserve{Vertex,Fragment}DefaultUniformBuffer`: bump
    /// the adopted context's uniform ring by the bound program's
    /// stamped size, record the binding, store the buffer at `r1`,
    /// return 0. See the module docs for the fallback shapes.
    ReserveUniform { vertex: bool },
    /// `sceGxmSet{Vertex,Fragment}DefaultUniformBuffer`: record
    /// `r1` as the stage's default uniform buffer in the adopted
    /// context, sized by the drawing program, return 0.
    SetDefaultUniform { vertex: bool },
    /// Count-1 lightweight-mutex take of a free work area, or owner
    /// release with nobody parked. See the module docs.
    LwMutex { lock: bool },
    /// Count-1 kernel-mutex take of a free table entry, or owner
    /// release with nobody parked. See the module docs.
    KernelMutex { lock: bool },
    /// A lightweight-cond signal with nobody parked: the canonical
    /// stamped work area whose published waiter count reads zero,
    /// return 0. See the module docs.
    LwCondSignal,
    /// `sceKernelGetProcessTime` and its `Core` twin: the cached
    /// clock's two words stored through r0, return 0. Uncached, it
    /// falls back (see the module docs).
    ClockStore,
    /// The wide clock spellings: the cached clock in r0 (low) and
    /// r1 (high, [`FastPlan::ret_hi`]).
    ClockWide,
    /// The low clock spellings and `sceKernelLibcClock`: the cached
    /// clock truncated to r0; r1 is the caller's and stays.
    ClockLow,
    /// `sceDisplayGetVcount`: the cached clock in vblank units.
    Vcount,
    /// The RTC tick stores: the wall tick through r0 (nothing for
    /// a null pointer), return 0.
    RtcTickStore,
    /// `sceRtcGetAccumulativeTime`: the wall tick in r0/r1.
    RtcTickWide,
    /// `sceRtcGetTickResolution`: the constant both hosts answer.
    RtcTickResolution,
    /// `sceGxmSetUniformDataF`: copy the source components into
    /// the named buffer at the parameter's register offset, and
    /// record the same run into the fallback SA bank. See the
    /// module docs for the fallback shapes.
    UniformDataF,
    /// `sceGxmSetPrecomputed{Vertex,Fragment}State`: apply the
    /// state's carried texture slots, uniform-buffer table and
    /// default-uniform record to the adopted context. See the
    /// module docs for the fallback shapes.
    PrecomputedState { vertex: bool },
    /// One `sceGxmTexture` field getter or setter over the
    /// control words at r0. See the module docs.
    TextureField { field: TextureField },
    /// One `sceKernelAtomic<op><bits>` read-modify-write over
    /// the store at r0. See the module docs.
    Atomic { op: AtomicOp, bits: u8 },
    /// One AEABI compiler helper: pure register arithmetic.
    /// See the module docs.
    Aeabi { op: AeabiOp },
}

/// Which AEABI helper a [`FastImport::Aeabi`] is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AeabiOp {
    /// `__sce_aeabi_idiv0` / `__sce_aeabi_ldiv0`: return
    /// r0/r1 unchanged.
    Div0,
    /// `__aeabi_idiv` / `__aeabi_uidiv`, and the `divmod`
    /// forms whose remainder lands in r1.
    Idiv { signed: bool, divmod: bool },
    /// `__aeabi_ldivmod` / `__aeabi_uldivmod`: quotient in
    /// r0/r1, remainder in r2/r3.
    Ldivmod { signed: bool },
    /// `__aeabi_lmul`: the wrapping 64-bit product.
    Lmul,
    /// `__aeabi_llsl` / `__aeabi_llsr` / `__aeabi_lasr`:
    /// shift r0/r1 by the count in r2.
    Lshift { left: bool, arithmetic: bool },
    /// `__aeabi_lcmp` / `__aeabi_ulcmp`: -1, 0 or 1 in r0.
    Lcmp { signed: bool },
    /// `__aeabi_f2lz` / `f2ulz` / `d2lz` / `d2ulz`: the
    /// float's bits (r0, or r0/r1 for double) truncated to
    /// a 64-bit integer in r0/r1.
    FloatToLong { double: bool, signed: bool },
}

/// Which texture field form a [`FastImport::TextureField`] is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextureField {
    GetData,
    SetData,
    GetWidth,
    GetHeight,
    SetWidth,
    SetHeight,
    GetType,
    GetStride,
    SetStride,
    GetMipmapCount,
    GetMipmapCountUnsafe,
    SetMipmapCount,
    GetLodBias,
    SetLodBias,
    GetUAddrMode,
    SetUAddrMode,
    GetVAddrMode,
    SetVAddrMode,
    GetMipFilter,
    SetMipFilter,
    GetMinFilter,
    SetMinFilter,
    GetMagFilter,
    SetMagFilter,
    GetGammaMode,
    GetNormalizeMode,
    SetNormalizeMode,
    GetLodMin,
    SetLodMin,
    Validate,
}

/// Every fast import, by function NID. Function NIDs are globally
/// unique and the host dispatch matches on the function NID alone, so
/// this table keys the same way.
pub const FAST_IMPORTS: &[(u32, FastImport)] = &[
    // Scalar context setters: (context, value) -> one word, return 0.
    (
        g::SET_CULL_MODE,
        FastImport::Scalar {
            offset: off::CULL_MODE,
        },
    ),
    (
        g::SET_TWO_SIDED_ENABLE,
        FastImport::Scalar {
            offset: off::TWO_SIDED,
        },
    ),
    (
        g::SET_FRONT_DEPTH_FUNC,
        FastImport::Scalar {
            offset: off::FRONT_DEPTH_FUNC,
        },
    ),
    (
        g::SET_BACK_DEPTH_FUNC,
        FastImport::Scalar {
            offset: off::BACK_DEPTH_FUNC,
        },
    ),
    (
        g::SET_FRONT_DEPTH_WRITE_ENABLE,
        FastImport::Scalar {
            offset: off::FRONT_DEPTH_WRITE,
        },
    ),
    (
        g::SET_BACK_DEPTH_WRITE_ENABLE,
        FastImport::Scalar {
            offset: off::BACK_DEPTH_WRITE,
        },
    ),
    (
        g::SET_FRONT_FRAGMENT_PROGRAM_ENABLE,
        FastImport::Scalar {
            offset: off::FRONT_FRAGMENT_PROGRAM_ENABLE,
        },
    ),
    (
        g::SET_BACK_FRAGMENT_PROGRAM_ENABLE,
        FastImport::Scalar {
            offset: off::BACK_FRAGMENT_PROGRAM_ENABLE,
        },
    ),
    (
        g::SET_FRONT_POINT_LINE_WIDTH,
        FastImport::Scalar {
            offset: off::FRONT_POINT_LINE_WIDTH,
        },
    ),
    (
        g::SET_FRONT_POLYGON_MODE,
        FastImport::Scalar {
            offset: off::FRONT_POLYGON_MODE,
        },
    ),
    (
        g::SET_BACK_POLYGON_MODE,
        FastImport::Scalar {
            offset: off::BACK_POLYGON_MODE,
        },
    ),
    (
        g::SET_FRONT_STENCIL_REF,
        FastImport::Scalar {
            offset: off::FRONT_STENCIL_REF,
        },
    ),
    (
        g::SET_BACK_STENCIL_REF,
        FastImport::Scalar {
            offset: off::BACK_STENCIL_REF,
        },
    ),
    (
        g::SET_VIEWPORT_ENABLE,
        FastImport::Scalar {
            offset: off::VIEWPORT_ENABLE,
        },
    ),
    (
        g::SET_FRONT_VISIBILITY_TEST_ENABLE,
        FastImport::Scalar {
            offset: off::FRONT_VISIBILITY_TEST_ENABLE,
        },
    ),
    (
        g::SET_FRONT_VISIBILITY_TEST_INDEX,
        FastImport::Scalar {
            offset: off::FRONT_VISIBILITY_TEST_INDEX,
        },
    ),
    (
        g::SET_FRONT_VISIBILITY_TEST_OP,
        FastImport::Scalar {
            offset: off::FRONT_VISIBILITY_TEST_OP,
        },
    ),
    (
        g::SET_VERTEX_PROGRAM,
        FastImport::Scalar {
            offset: off::VERTEX_PROGRAM,
        },
    ),
    (
        g::SET_FRAGMENT_PROGRAM,
        FastImport::Scalar {
            offset: off::FRAGMENT_PROGRAM,
        },
    ),
    // The W enables, zero form only (see the module docs).
    (
        g::SET_W_CLAMP_ENABLE,
        FastImport::ScalarZeroOnly {
            offset: off::W_CLAMP_ENABLE,
        },
    ),
    (
        g::SET_W_BUFFER_ENABLE,
        FastImport::ScalarZeroOnly {
            offset: off::W_BUFFER_ENABLE,
        },
    ),
    (
        g::SET_W_CLAMP_VALUE,
        FastImport::ScalarVfp {
            offset: off::W_CLAMP_VALUE,
        },
    ),
    // Multi-word context setters: consecutive argument words.
    (
        g::SET_FRONT_DEPTH_BIAS,
        FastImport::Run {
            offset: off::FRONT_DEPTH_BIAS_FACTOR,
            count: 2,
            vfp: false,
        },
    ),
    (
        g::SET_BACK_DEPTH_BIAS,
        FastImport::Run {
            offset: off::BACK_DEPTH_BIAS_FACTOR,
            count: 2,
            vfp: false,
        },
    ),
    (
        g::SET_FRONT_STENCIL_FUNC,
        FastImport::Run {
            offset: off::FRONT_STENCIL_FUNC,
            count: 6,
            vfp: false,
        },
    ),
    (
        g::SET_BACK_STENCIL_FUNC,
        FastImport::Run {
            offset: off::BACK_STENCIL_FUNC,
            count: 6,
            vfp: false,
        },
    ),
    (
        g::SET_VIEWPORT,
        FastImport::Run {
            offset: off::VIEWPORT,
            count: 6,
            vfp: true,
        },
    ),
    (
        g::SET_REGION_CLIP,
        FastImport::Run {
            offset: off::REGION_CLIP_MODE,
            count: 5,
            vfp: false,
        },
    ),
    // Indexed context setters: (context, index, data), index-checked.
    (
        g::SET_VERTEX_STREAM,
        FastImport::Indexed {
            offset: off::STREAMS,
            max: gxmctx::MAX_VERTEX_STREAMS as u32,
        },
    ),
    (
        g::SET_VERTEX_UNIFORM_BUFFER,
        FastImport::Indexed {
            offset: off::VERTEX_UNIFORM_BUFFERS,
            max: gxmctx::MAX_UNIFORM_BUFFERS as u32,
        },
    ),
    (
        g::SET_FRAGMENT_UNIFORM_BUFFER,
        FastImport::Indexed {
            offset: off::FRAGMENT_UNIFORM_BUFFERS,
            max: gxmctx::MAX_UNIFORM_BUFFERS as u32,
        },
    ),
    (lk::GET_THREAD_ID, FastImport::ThreadId),
    (lk::GET_TLS_ADDR, FastImport::TlsAddr),
    // Return-zero annotations (see the module docs).
    (g::PUSH_USER_MARKER, FastImport::ReturnZero),
    (g::POP_USER_MARKER, FastImport::ReturnZero),
    (g::SET_USER_MARKER, FastImport::ReturnZero),
    (g::SET_VALIDATION_ENABLE, FastImport::ReturnZero),
    // Phase B: the adopted-context families (see the module docs).
    (
        g::SET_FRAGMENT_TEXTURE,
        FastImport::Texture { vertex: false },
    ),
    (g::SET_VERTEX_TEXTURE, FastImport::Texture { vertex: true }),
    (
        g::SET_VERTEX_TEXTURE_PUBLIC,
        FastImport::Texture { vertex: true },
    ),
    (
        g::RESERVE_VERTEX_DEFAULT_UNIFORM_BUFFER,
        FastImport::ReserveUniform { vertex: true },
    ),
    (
        g::RESERVE_FRAGMENT_DEFAULT_UNIFORM_BUFFER,
        FastImport::ReserveUniform { vertex: false },
    ),
    (
        g::SET_VERTEX_DEFAULT_UNIFORM_BUFFER,
        FastImport::SetDefaultUniform { vertex: true },
    ),
    (
        g::SET_FRAGMENT_DEFAULT_UNIFORM_BUFFER,
        FastImport::SetDefaultUniform { vertex: false },
    ),
    // Bulk copies (see the module docs).
    (g::SET_UNIFORM_DATA_F, FastImport::UniformDataF),
    (
        g::SET_PRECOMPUTED_VERTEX_STATE,
        FastImport::PrecomputedState { vertex: true },
    ),
    (
        g::SET_PRECOMPUTED_FRAGMENT_STATE,
        FastImport::PrecomputedState { vertex: false },
    ),
    // Lightweight mutexes, every spelling the dispatch routes to
    // the same handler except the callback-processing `_CB` lock.
    (lw::LOCK_LW_MUTEX, FastImport::LwMutex { lock: true }),
    (
        lw::LOCK_LW_MUTEX_UNDERSCORE,
        FastImport::LwMutex { lock: true },
    ),
    (lw::LOCK_LW_MUTEX_0, FastImport::LwMutex { lock: true }),
    (lw::TRY_LOCK_LW_MUTEX, FastImport::LwMutex { lock: true }),
    (
        lw::TRY_LOCK_LW_MUTEX_16XX,
        FastImport::LwMutex { lock: true },
    ),
    (lw::UNLOCK_LW_MUTEX, FastImport::LwMutex { lock: false }),
    (lw::UNLOCK_LW_MUTEX2, FastImport::LwMutex { lock: false }),
    (lw::UNLOCK_LW_MUTEX_0, FastImport::LwMutex { lock: false }),
    // Kernel mutexes, every spelling the dispatch routes to the
    // same handler except the callback-processing `_CB` locks.
    (sy::LOCK_MUTEX, FastImport::KernelMutex { lock: true }),
    (
        sy::LOCK_MUTEX_UNDERSCORE,
        FastImport::KernelMutex { lock: true },
    ),
    (sy::TRY_LOCK_MUTEX, FastImport::KernelMutex { lock: true }),
    (sy::UNLOCK_MUTEX, FastImport::KernelMutex { lock: false }),
    // Lightweight-cond signals, every spelling the dispatch routes
    // to the same handlers (see the module docs).
    (lw::SIGNAL_LW_COND, FastImport::LwCondSignal),
    (lw::SIGNAL_LW_COND_UNDERSCORE, FastImport::LwCondSignal),
    (lw::SIGNAL_LW_COND_ALL, FastImport::LwCondSignal),
    (lw::SIGNAL_LW_COND_ALL_UNDERSCORE, FastImport::LwCondSignal),
    (lw::SIGNAL_LW_COND_TO, FastImport::LwCondSignal),
    // Clock reads, every spelling the dispatch routes to the same
    // three handlers (see the module docs).
    (lk::GET_PROCESS_TIME, FastImport::ClockStore),
    (pm::GET_PROCESS_TIME_CORE, FastImport::ClockStore),
    (lk::GET_PROCESS_TIME_WIDE, FastImport::ClockWide),
    (pm::GET_PROCESS_TIME_WIDE_CORE, FastImport::ClockWide),
    (sy::GET_SYSTEM_TIME_WIDE, FastImport::ClockWide),
    (lk::GET_PROCESS_TIME_LOW, FastImport::ClockLow),
    (pm::GET_PROCESS_TIME_LOW_CORE, FastImport::ClockLow),
    (pm::LIBC_CLOCK, FastImport::ClockLow),
    // Vcount and the RTC tick family: the same cached clock.
    (dn::GET_VCOUNT, FastImport::Vcount),
    (sv::RTC_GET_CURRENT_TICK, FastImport::RtcTickStore),
    (
        sv::RTC_GET_CURRENT_TICK_UNDERSCORE,
        FastImport::RtcTickStore,
    ),
    (sv::RTC_GET_CURRENT_NETWORK_TICK, FastImport::RtcTickStore),
    (
        sv::RTC_GET_CURRENT_NETWORK_TICK_UNDERSCORE,
        FastImport::RtcTickStore,
    ),
    (sv::RTC_GET_ACCUMULATIVE_TIME, FastImport::RtcTickWide),
    (sv::RTC_GET_TICK_RESOLUTION, FastImport::RtcTickResolution),
    // The atomic family, every width (see the module docs).
    (at::ADD_AND_GET_8, FastImport::Atomic { op: AtomicOp::AddAndGet, bits: 8 }),
    (at::ADD_AND_GET_16, FastImport::Atomic { op: AtomicOp::AddAndGet, bits: 16 }),
    (at::ADD_AND_GET_32, FastImport::Atomic { op: AtomicOp::AddAndGet, bits: 32 }),
    (at::ADD_UNLESS_8, FastImport::Atomic { op: AtomicOp::AddUnless, bits: 8 }),
    (at::ADD_UNLESS_16, FastImport::Atomic { op: AtomicOp::AddUnless, bits: 16 }),
    (at::ADD_UNLESS_32, FastImport::Atomic { op: AtomicOp::AddUnless, bits: 32 }),
    (at::AND_AND_GET_8, FastImport::Atomic { op: AtomicOp::AndAndGet, bits: 8 }),
    (at::AND_AND_GET_16, FastImport::Atomic { op: AtomicOp::AndAndGet, bits: 16 }),
    (at::AND_AND_GET_32, FastImport::Atomic { op: AtomicOp::AndAndGet, bits: 32 }),
    (at::CLEAR_AND_GET_8, FastImport::Atomic { op: AtomicOp::ClearAndGet, bits: 8 }),
    (at::CLEAR_AND_GET_16, FastImport::Atomic { op: AtomicOp::ClearAndGet, bits: 16 }),
    (at::CLEAR_AND_GET_32, FastImport::Atomic { op: AtomicOp::ClearAndGet, bits: 32 }),
    (at::CLEAR_MASK_8, FastImport::Atomic { op: AtomicOp::ClearMask, bits: 8 }),
    (at::CLEAR_MASK_16, FastImport::Atomic { op: AtomicOp::ClearMask, bits: 16 }),
    (at::CLEAR_MASK_32, FastImport::Atomic { op: AtomicOp::ClearMask, bits: 32 }),
    (at::COMPARE_AND_SET_8, FastImport::Atomic { op: AtomicOp::CompareAndSet, bits: 8 }),
    (at::COMPARE_AND_SET_16, FastImport::Atomic { op: AtomicOp::CompareAndSet, bits: 16 }),
    (at::COMPARE_AND_SET_32, FastImport::Atomic { op: AtomicOp::CompareAndSet, bits: 32 }),
    (at::GET_AND_ADD_8, FastImport::Atomic { op: AtomicOp::GetAndAdd, bits: 8 }),
    (at::GET_AND_ADD_16, FastImport::Atomic { op: AtomicOp::GetAndAdd, bits: 16 }),
    (at::GET_AND_ADD_32, FastImport::Atomic { op: AtomicOp::GetAndAdd, bits: 32 }),
    (at::GET_AND_AND_8, FastImport::Atomic { op: AtomicOp::GetAndAnd, bits: 8 }),
    (at::GET_AND_AND_16, FastImport::Atomic { op: AtomicOp::GetAndAnd, bits: 16 }),
    (at::GET_AND_AND_32, FastImport::Atomic { op: AtomicOp::GetAndAnd, bits: 32 }),
    (at::GET_AND_CLEAR_8, FastImport::Atomic { op: AtomicOp::GetAndClear, bits: 8 }),
    (at::GET_AND_CLEAR_16, FastImport::Atomic { op: AtomicOp::GetAndClear, bits: 16 }),
    (at::GET_AND_CLEAR_32, FastImport::Atomic { op: AtomicOp::GetAndClear, bits: 32 }),
    (at::GET_AND_OR_8, FastImport::Atomic { op: AtomicOp::GetAndOr, bits: 8 }),
    (at::GET_AND_OR_16, FastImport::Atomic { op: AtomicOp::GetAndOr, bits: 16 }),
    (at::GET_AND_OR_32, FastImport::Atomic { op: AtomicOp::GetAndOr, bits: 32 }),
    (at::GET_AND_SET_8, FastImport::Atomic { op: AtomicOp::GetAndSet, bits: 8 }),
    (at::GET_AND_SET_16, FastImport::Atomic { op: AtomicOp::GetAndSet, bits: 16 }),
    (at::GET_AND_SET_32, FastImport::Atomic { op: AtomicOp::GetAndSet, bits: 32 }),
    (at::GET_AND_SUB_8, FastImport::Atomic { op: AtomicOp::GetAndSub, bits: 8 }),
    (at::GET_AND_SUB_16, FastImport::Atomic { op: AtomicOp::GetAndSub, bits: 16 }),
    (at::GET_AND_SUB_32, FastImport::Atomic { op: AtomicOp::GetAndSub, bits: 32 }),
    (at::GET_AND_XOR_8, FastImport::Atomic { op: AtomicOp::GetAndXor, bits: 8 }),
    (at::GET_AND_XOR_16, FastImport::Atomic { op: AtomicOp::GetAndXor, bits: 16 }),
    (at::GET_AND_XOR_32, FastImport::Atomic { op: AtomicOp::GetAndXor, bits: 32 }),
    (at::OR_AND_GET_8, FastImport::Atomic { op: AtomicOp::OrAndGet, bits: 8 }),
    (at::OR_AND_GET_16, FastImport::Atomic { op: AtomicOp::OrAndGet, bits: 16 }),
    (at::OR_AND_GET_32, FastImport::Atomic { op: AtomicOp::OrAndGet, bits: 32 }),
    (at::SET_8, FastImport::Atomic { op: AtomicOp::Set, bits: 8 }),
    (at::SET_16, FastImport::Atomic { op: AtomicOp::Set, bits: 16 }),
    (at::SET_32, FastImport::Atomic { op: AtomicOp::Set, bits: 32 }),
    (at::SUB_AND_GET_8, FastImport::Atomic { op: AtomicOp::SubAndGet, bits: 8 }),
    (at::SUB_AND_GET_16, FastImport::Atomic { op: AtomicOp::SubAndGet, bits: 16 }),
    (at::SUB_AND_GET_32, FastImport::Atomic { op: AtomicOp::SubAndGet, bits: 32 }),
    (at::XOR_AND_GET_8, FastImport::Atomic { op: AtomicOp::XorAndGet, bits: 8 }),
    (at::XOR_AND_GET_16, FastImport::Atomic { op: AtomicOp::XorAndGet, bits: 16 }),
    (at::XOR_AND_GET_32, FastImport::Atomic { op: AtomicOp::XorAndGet, bits: 32 }),
    // Texture fields (see the module docs).
    (g::TEXTURE_GET_DATA, FastImport::TextureField { field: TextureField::GetData }),
    (g::TEXTURE_SET_DATA, FastImport::TextureField { field: TextureField::SetData }),
    (g::TEXTURE_GET_WIDTH, FastImport::TextureField { field: TextureField::GetWidth }),
    (g::TEXTURE_GET_HEIGHT, FastImport::TextureField { field: TextureField::GetHeight }),
    (g::TEXTURE_SET_WIDTH, FastImport::TextureField { field: TextureField::SetWidth }),
    (g::TEXTURE_SET_WIDTH_INTERNAL, FastImport::TextureField { field: TextureField::SetWidth }),
    (g::TEXTURE_SET_HEIGHT, FastImport::TextureField { field: TextureField::SetHeight }),
    (g::TEXTURE_SET_HEIGHT_INTERNAL, FastImport::TextureField { field: TextureField::SetHeight }),
    (g::TEXTURE_GET_TYPE, FastImport::TextureField { field: TextureField::GetType }),
    (g::TEXTURE_GET_STRIDE, FastImport::TextureField { field: TextureField::GetStride }),
    (g::TEXTURE_SET_STRIDE, FastImport::TextureField { field: TextureField::SetStride }),
    (g::TEXTURE_GET_MIPMAP_COUNT, FastImport::TextureField { field: TextureField::GetMipmapCount }),
    (g::TEXTURE_GET_MIPMAP_COUNT_UNSAFE, FastImport::TextureField { field: TextureField::GetMipmapCountUnsafe }),
    (g::TEXTURE_SET_MIPMAP_COUNT, FastImport::TextureField { field: TextureField::SetMipmapCount }),
    (g::TEXTURE_GET_LOD_BIAS, FastImport::TextureField { field: TextureField::GetLodBias }),
    (g::TEXTURE_SET_LOD_BIAS, FastImport::TextureField { field: TextureField::SetLodBias }),
    (g::TEXTURE_GET_U_ADDR_MODE, FastImport::TextureField { field: TextureField::GetUAddrMode }),
    (g::TEXTURE_GET_U_ADDR_MODE_SAFE, FastImport::TextureField { field: TextureField::GetUAddrMode }),
    (g::TEXTURE_SET_U_ADDR_MODE, FastImport::TextureField { field: TextureField::SetUAddrMode }),
    (g::TEXTURE_SET_U_ADDR_MODE_SAFE, FastImport::TextureField { field: TextureField::SetUAddrMode }),
    (g::TEXTURE_GET_V_ADDR_MODE, FastImport::TextureField { field: TextureField::GetVAddrMode }),
    (g::TEXTURE_GET_V_ADDR_MODE_SAFE, FastImport::TextureField { field: TextureField::GetVAddrMode }),
    (g::TEXTURE_SET_V_ADDR_MODE, FastImport::TextureField { field: TextureField::SetVAddrMode }),
    (g::TEXTURE_SET_V_ADDR_MODE_SAFE, FastImport::TextureField { field: TextureField::SetVAddrMode }),
    (g::TEXTURE_GET_MIP_FILTER, FastImport::TextureField { field: TextureField::GetMipFilter }),
    (g::TEXTURE_SET_MIP_FILTER, FastImport::TextureField { field: TextureField::SetMipFilter }),
    (g::TEXTURE_GET_MIN_FILTER, FastImport::TextureField { field: TextureField::GetMinFilter }),
    (g::TEXTURE_SET_MIN_FILTER, FastImport::TextureField { field: TextureField::SetMinFilter }),
    (g::TEXTURE_GET_MAG_FILTER, FastImport::TextureField { field: TextureField::GetMagFilter }),
    (g::TEXTURE_SET_MAG_FILTER, FastImport::TextureField { field: TextureField::SetMagFilter }),
    (g::TEXTURE_GET_GAMMA_MODE, FastImport::TextureField { field: TextureField::GetGammaMode }),
    (g::TEXTURE_GET_NORMALIZE_MODE, FastImport::TextureField { field: TextureField::GetNormalizeMode }),
    (g::TEXTURE_SET_NORMALIZE_MODE, FastImport::TextureField { field: TextureField::SetNormalizeMode }),
    (g::TEXTURE_GET_LOD_MIN, FastImport::TextureField { field: TextureField::GetLodMin }),
    (g::TEXTURE_SET_LOD_MIN, FastImport::TextureField { field: TextureField::SetLodMin }),
    (g::TEXTURE_VALIDATE, FastImport::TextureField { field: TextureField::Validate }),
    // The AEABI compiler helpers, every spelling the dispatch
    // routes to the same handlers (see the module docs).
    (lk::AEABI_IDIV0, FastImport::Aeabi { op: AeabiOp::Div0 }),
    (lk::AEABI_LDIV0, FastImport::Aeabi { op: AeabiOp::Div0 }),
    (lk::AEABI_IDIV, FastImport::Aeabi { op: AeabiOp::Idiv { signed: true, divmod: false } }),
    (lk::AEABI_IDIV_SYSMEM, FastImport::Aeabi { op: AeabiOp::Idiv { signed: true, divmod: false } }),
    (lk::AEABI_IDIVMOD, FastImport::Aeabi { op: AeabiOp::Idiv { signed: true, divmod: true } }),
    (lk::AEABI_IDIVMOD_SYSMEM, FastImport::Aeabi { op: AeabiOp::Idiv { signed: true, divmod: true } }),
    (lk::AEABI_UIDIV, FastImport::Aeabi { op: AeabiOp::Idiv { signed: false, divmod: false } }),
    (lk::AEABI_UIDIV_SYSMEM, FastImport::Aeabi { op: AeabiOp::Idiv { signed: false, divmod: false } }),
    (lk::AEABI_UIDIVMOD, FastImport::Aeabi { op: AeabiOp::Idiv { signed: false, divmod: true } }),
    (lk::AEABI_UIDIVMOD_SYSMEM, FastImport::Aeabi { op: AeabiOp::Idiv { signed: false, divmod: true } }),
    (lk::AEABI_LDIVMOD, FastImport::Aeabi { op: AeabiOp::Ldivmod { signed: true } }),
    (lk::AEABI_LDIVMOD_SYSMEM, FastImport::Aeabi { op: AeabiOp::Ldivmod { signed: true } }),
    (lk::AEABI_ULDIVMOD, FastImport::Aeabi { op: AeabiOp::Ldivmod { signed: false } }),
    (lk::AEABI_ULDIVMOD_SYSMEM, FastImport::Aeabi { op: AeabiOp::Ldivmod { signed: false } }),
    (lk::AEABI_LMUL, FastImport::Aeabi { op: AeabiOp::Lmul }),
    (lk::AEABI_LMUL_SYSMEM, FastImport::Aeabi { op: AeabiOp::Lmul }),
    (lk::AEABI_LLSL, FastImport::Aeabi { op: AeabiOp::Lshift { left: true, arithmetic: false } }),
    (lk::AEABI_LLSL_SYSMEM, FastImport::Aeabi { op: AeabiOp::Lshift { left: true, arithmetic: false } }),
    (lk::AEABI_LLSR, FastImport::Aeabi { op: AeabiOp::Lshift { left: false, arithmetic: false } }),
    (lk::AEABI_LLSR_SYSMEM, FastImport::Aeabi { op: AeabiOp::Lshift { left: false, arithmetic: false } }),
    (lk::AEABI_LASR, FastImport::Aeabi { op: AeabiOp::Lshift { left: false, arithmetic: true } }),
    (lk::AEABI_LASR_SYSMEM, FastImport::Aeabi { op: AeabiOp::Lshift { left: false, arithmetic: true } }),
    (lk::AEABI_LCMP, FastImport::Aeabi { op: AeabiOp::Lcmp { signed: true } }),
    (lk::AEABI_LCMP_SYSMEM, FastImport::Aeabi { op: AeabiOp::Lcmp { signed: true } }),
    (lk::AEABI_ULCMP, FastImport::Aeabi { op: AeabiOp::Lcmp { signed: false } }),
    (lk::AEABI_ULCMP_SYSMEM, FastImport::Aeabi { op: AeabiOp::Lcmp { signed: false } }),
    (lk::AEABI_F2LZ, FastImport::Aeabi { op: AeabiOp::FloatToLong { double: false, signed: true } }),
    (lk::AEABI_F2ULZ, FastImport::Aeabi { op: AeabiOp::FloatToLong { double: false, signed: false } }),
    (lk::AEABI_D2LZ, FastImport::Aeabi { op: AeabiOp::FloatToLong { double: true, signed: true } }),
    (lk::AEABI_D2ULZ, FastImport::Aeabi { op: AeabiOp::FloatToLong { double: true, signed: false } }),
];

/// The fast form of `func_nid`, if it has one.
pub fn fast_import(func_nid: u32) -> Option<FastImport> {
    FAST_IMPORTS
        .iter()
        .find(|&&(nid, _)| nid == func_nid)
        .map(|&(_, spec)| spec)
}

/// The most components one fast `sceGxmSetUniformDataF` copies.
/// A matrix is 16 and a bone palette a few hundred; past this the
/// host handler's own copy is the bounded one and the call falls
/// back whole rather than carrying an unbounded descriptor.
pub const MAX_UNIFORM_COMPONENTS: u32 = 1024;

/// One bounded bulk copy in a [`FastPlan`]: `len` bytes from `src`
/// to `dst`, in the shape `kind` names. Every range a plan carries
/// was checked wholly inside guest memory at plan time; the
/// dispatcher still refuses the whole plan when a destination
/// touches a code page, before any byte lands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FastCopy {
    pub src: u32,
    pub dst: u32,
    pub len: u32,
    pub kind: FastCopyKind,
}

/// How a [`FastCopy`]'s source lands. Each shape snapshots its
/// source before writing, so overlap copies the old bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FastCopyKind {
    /// The source bytes verbatim.
    Bytes,
    /// Zeros; `src` is ignored. The fragment bind's table over a
    /// state with no arrays block.
    Zero,
    /// Each nonzero source word; a zero word leaves its
    /// destination standing. The vertex bind's uniform-buffer
    /// table, whose zeros are this engine's fill, not an unbind.
    NonzeroWords,
    /// Each texture slot (one [`gxmctx::TEXTURE_STRIDE`] run)
    /// whose first word is nonzero; an empty slot leaves its
    /// destination standing, for the same unwritten-zero reason.
    CarriedSlots,
    /// The destination word raised to at least the carried
    /// value, read at execution time: the SA bank's high-water
    /// mark, which the handler reads after its copies land.
    RaiseWord(u32),
}

impl FastCopy {
    const EMPTY: Self = Self {
        src: 0,
        dst: 0,
        len: 0,
        kind: FastCopyKind::Bytes,
    };
}

/// One compare-and-swap guarding a plan: store `new` at
/// `addr` only while it still reads `expect`. Executed
/// first in [`apply`], stamped before the swap; a loss
/// lands nothing and the call falls back whole.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FastCas {
    pub addr: u32,
    pub expect: u32,
    pub new: u32,
}

/// A mutex release's waiter recheck: after the
/// owner CAS and count store, SeqCst-load `waiters`; a
/// nonzero count claims `count` back to `held` by CAS and
/// reverses the owner CAS, and the plan falls back whole
/// to the host handoff. See the module docs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FastRecheck {
    pub waiters: u32,
    pub count: u32,
    pub held: u32,
}

/// What a fast import does, before anything is written: the
/// CAS guard first, the bulk copies in handler order, then
/// the guest word stores, the r0 return value and, for the
/// wide clock spellings alone, the r1 high word. Planning
/// first is what lets the engine fall back whole - before
/// any store lands - when a store would touch a code page.
/// Copies run before the word writes because the forms
/// mixing both (the precomputed binds) snapshot their
/// record words at plan time and write them after their
/// copies, as their handlers write them last.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FastPlan {
    pub writes: [(u32, u32); 6],
    pub write_count: usize,
    pub copies: [FastCopy; 4],
    pub copy_count: usize,
    pub ret: u32,
    /// The r1 write, `Some` only where the handler writes r1 (the
    /// wide clock spellings); `None` leaves the caller's r1 alone.
    pub ret_hi: Option<u32>,
    /// The r2/r3 writes, `Some` only for the AEABI long divmod
    /// remainder; `None` leaves the caller's r2/r3 alone.
    pub ret_r2_r3: Option<(u32, u32)>,
    /// The guard swap, executed before copies and writes.
    pub cas: Option<FastCas>,
    /// A best-effort swap after the writes (owner sentinel
    /// clear); its failure is a new holder, not a fallback.
    pub cas_after: Option<FastCas>,
    /// The waiter recheck, last. See [`FastRecheck`].
    pub recheck: Option<FastRecheck>,
}

impl FastPlan {
    /// Whether executing the plan lands any byte: a word write,
    /// or a copy with a nonzero length. A plan landing nothing
    /// stamps no pages and registers no landing.
    pub fn lands_bytes(&self) -> bool {
        self.cas.is_some()
            || self.cas_after.is_some()
            || self.write_count > 0
            || self.copies[..self.copy_count]
                .iter()
                .any(|copy| copy.len > 0)
    }
}

/// Execute `plan` over `mem` (rebased by `base`): the CAS
/// guard first, then the copies in descriptor order, then
/// the word writes under the handler's store-bounds rule,
/// the best-effort `cas_after`, and the waiter recheck
/// last. Returns the executed r0 value, or `None` when the
/// guard swap lost (or the recheck restored the hold):
/// nothing of the plan stands then, and the caller falls
/// back to the host handler whole with registers untouched.
/// `stamp` is called with each destination range's offset
/// and length before its bytes land - stamp before bytes,
/// and before the CAS, as a host write does, so a proving
/// worker cannot scan clean over bytes that have already
/// changed. For the skipping shapes the whole destination
/// range is stamped: conservative, since a skipped slot's
/// page is marked changed when it was not, and the only
/// cost is a rescan. A CAS plan's word writes are SeqCst
/// stores: they publish owner/count beside the swap.
pub fn apply(
    plan: &FastPlan,
    mem: &mut [u8],
    base: u32,
    stamp: &mut impl FnMut(usize, usize),
) -> Option<u32> {
    apply_inner(plan, mem, base, stamp, &mut |_| {})
}

/// [`apply`] with a seam at the one point a parallel worker
/// can land between this plan's stores and its restore: the
/// hook runs after the waiter recheck reads nonzero, before
/// the hold is claimed back. Production passes a no-op; the
/// tests land a barging holder there deterministically.
fn apply_inner(
    plan: &FastPlan,
    mem: &mut [u8],
    base: u32,
    stamp: &mut impl FnMut(usize, usize),
    before_restore: &mut impl FnMut(&mut [u8]),
) -> Option<u32> {
    if let Some(cas) = plan.cas {
        let off = store_offset(cas.addr, base, mem.len())?;
        stamp(off, 4);
        if cas_u32_bytes(&mut mem[off..off + 4], cas.expect, cas.new) != cas.expect {
            return None;
        }
    }
    for copy in &plan.copies[..plan.copy_count] {
        apply_copy(copy, mem, base, stamp);
    }
    for &(addr, value) in &plan.writes[..plan.write_count] {
        if let Some(off) = store_offset(addr, base, mem.len()) {
            stamp(off, 4);
            if plan.cas.is_some() {
                store_u32_bytes(&mut mem[off..off + 4], value);
            } else {
            mem[off..off + 4].copy_from_slice(&value.to_le_bytes());
        }
    }
    }
    if let Some(cas) = plan.cas_after
        && let Some(off) = store_offset(cas.addr, base, mem.len())
    {
        stamp(off, 4);
        // Failure is a new holder's owner standing: leave it.
        cas_u32_bytes(&mut mem[off..off + 4], cas.expect, cas.new);
    }
    if let Some(recheck) = plan.recheck {
        let off = store_offset(recheck.waiters, base, mem.len())?;
        if load_u32_bytes(&mem[off..off + 4]) != 0 {
            before_restore(mem);
            // A waiter published under the release: claim the
            // count back by CAS and let the host hand the hold
            // over. A plain store here clobbered a barging
            // holder's depth whole: the claim losing means that
            // holder stands, the waiter queues behind it, and
            // this release stands - touch nothing.
            let cas = plan.cas.expect("recheck rides a CAS plan");
            let (Some(count_off), Some(owner_off)) = (
                store_offset(recheck.count, base, mem.len()),
                store_offset(cas.addr, base, mem.len()),
            ) else {
                return Some(plan.ret);
            };
            stamp(count_off, 4);
            if cas_u32_bytes(&mut mem[count_off..count_off + 4], 0, recheck.held) != 0 {
                return Some(plan.ret);
            }
            stamp(owner_off, 4);
            let owner =
                cas_u32_bytes(&mut mem[owner_off..owner_off + 4], cas.new, cas.expect);
            if owner == cas.new {
                return None;
            }
            // The owner word is somebody else's (a cancel or
            // re-create window over the free count): undo the
            // count claim by CAS, and only while that owner
            // still stands - if it moved, a handoff or take
            // owns the count now and the claim is its depth.
            // A lost undo likewise leaves the count to whoever
            // changed it. The release stands either way.
            if load_u32_bytes(&mem[owner_off..owner_off + 4]) == owner {
                stamp(count_off, 4);
                if cas_u32_bytes(&mut mem[count_off..count_off + 4], recheck.held, 0)
                    == recheck.held
                    && load_u32_bytes(&mem[owner_off..owner_off + 4]) != owner
                {
                    // The owner moved under the undo (a handoff
                    // landed its depth as the claim): claim the
                    // depth back for the new holder.
                    stamp(count_off, 4);
                    cas_u32_bytes(&mut mem[count_off..count_off + 4], 0, recheck.held);
                }
            }
        }
    }
    Some(plan.ret)
}

/// One descriptor, snapshot before write. A range outside `mem`
/// drops the copy whole: plan time already refused those shapes,
/// so this is the standalone caller's bounds rule, not a second
/// gate the dispatcher relies on.
fn apply_copy(copy: &FastCopy, mem: &mut [u8], base: u32, stamp: &mut impl FnMut(usize, usize)) {
    let len = copy.len as usize;
    if len == 0 {
        return;
    }
    let Some(dst) = range_offset(copy.dst, base, len, mem.len()) else {
        return;
    };
    match copy.kind {
        FastCopyKind::Bytes => {
            let Some(src) = range_offset(copy.src, base, len, mem.len()) else {
                return;
            };
            stamp(dst, len);
            // `copy_within` is the snapshot: an overlapping source
            // copies as it stood, as the handlers' snapshot does.
            mem.copy_within(src..src + len, dst);
        }
        FastCopyKind::Zero => {
            stamp(dst, len);
            mem[dst..dst + len].fill(0);
        }
        FastCopyKind::NonzeroWords | FastCopyKind::CarriedSlots => {
            let Some(src) = range_offset(copy.src, base, len, mem.len()) else {
                return;
            };
            // The whole source array, as it stands at this
            // descriptor's turn: an earlier descriptor may have
            // written over part of it, and the handler snapshots
            // at the same point. Bounded by the plan shapes: a
            // texture array is the largest at 384 bytes.
            let mut snapshot = [0u8; gxmctx::TEXTURE_ARRAY_BYTES as usize];
            let Some(snapshot) = snapshot.get_mut(..len) else {
                return;
            };
            snapshot.copy_from_slice(&mem[src..src + len]);
            stamp(dst, len);
            let stride = match copy.kind {
                FastCopyKind::NonzeroWords => 4,
                _ => gxmctx::TEXTURE_STRIDE as usize,
            };
            for (i, slot) in snapshot.chunks_exact(stride).enumerate() {
                if slot[..4] == [0; 4] {
                    continue;
                }
                let at = dst + i * stride;
                mem[at..at + stride].copy_from_slice(slot);
            }
        }
        FastCopyKind::RaiseWord(value) => {
            if len != 4 {
                return;
            }
            stamp(dst, 4);
            let old = u32::from_le_bytes(mem[dst..dst + 4].try_into().expect("4 bytes"));
            if old < value {
                mem[dst..dst + 4].copy_from_slice(&value.to_le_bytes());
            }
        }
    }
}

/// Where a `len`-byte range at `addr` lands in a `mem_len` memory
/// rebased by `base`, or `None` when it is not wholly inside.
fn range_offset(addr: u32, base: u32, len: usize, mem_len: usize) -> Option<usize> {
    let off = addr.checked_sub(base)? as usize;
    (off.checked_add(len)? <= mem_len).then_some(off)
}

/// Whether the `len`-byte range at `addr` (in u64, so a wrapped
/// guest address cannot alias back inside) is wholly inside the
/// memory rebased by `base`.
fn range_inside(addr: u64, len: u64, base: u32, mem_len: usize) -> bool {
    addr >= u64::from(base) && addr + len <= u64::from(base) + mem_len as u64
}

/// Whether two byte ranges share a byte. An empty range shares
/// nothing.
fn ranges_overlap(a: u64, a_len: u64, b: u64, b_len: u64) -> bool {
    a_len > 0 && b_len > 0 && a < b + b_len && b < a + a_len
}

/// Plan `spec` against the register files and guest memory (the stack
/// arguments of a core run are read from `mem`, rebased by `base`, with
/// the handler's out-of-range-reads-zero rule). `None` is the fallback:
/// a gated value, an out-of-range index, an uncached thread id, or a
/// phase-B form without the adopted context cached. All reads happen
/// before any planned store lands, as the handlers read before they
/// write, so a source overlapping its destination slot snapshots the
/// old words either way.
pub fn plan(
    spec: FastImport,
    regs: &[u32; REG_COUNT],
    vfp: &[u32; VFP_ARG_COUNT],
    mem: &[u8],
    base: u32,
    thread_id: Option<u32>,
    tls_base: Option<u32>,
    gxm_context: Option<u32>,
    clock_us: Option<u64>,
    sa_bank: Option<u32>,
    mutex_table: Option<u32>,
    thid: i32,
) -> Option<FastPlan> {
    plan_gated(
        spec,
        regs,
        vfp,
        mem,
        base,
        thread_id,
        tls_base,
        gxm_context,
        clock_us,
        sa_bank,
        mutex_table,
        uniform_watch_armed(),
        thid,
    )
}

/// Whether the uniform watch is armed, read once: the handler's
/// watch table has the same once-per-run lifetime, so a knob set
/// before the run arms both and one set mid-run arms neither.
/// The watch reports from inside the handler, so an armed watch
/// keeps the uniform call on the host path whole.
fn uniform_watch_armed() -> bool {
    use std::sync::OnceLock;
    static ARMED: OnceLock<bool> = OnceLock::new();
    *ARMED.get_or_init(|| {
        crate::knobs::var("VITARS_UNIFORM_WATCH")
            .map(|value| value.split(',').any(|token| !token.trim().is_empty()))
            .unwrap_or(false)
    })
}

/// [`plan`] with the uniform-watch gate spelled out, so the gate
/// test does not depend on the process environment or on which
/// test ran first.
#[allow(clippy::too_many_arguments)]
fn plan_gated(
    spec: FastImport,
    regs: &[u32; REG_COUNT],
    vfp: &[u32; VFP_ARG_COUNT],
    mem: &[u8],
    base: u32,
    thread_id: Option<u32>,
    tls_base: Option<u32>,
    gxm_context: Option<u32>,
    clock_us: Option<u64>,
    sa_bank: Option<u32>,
    mutex_table: Option<u32>,
    uniform_watch: bool,
    thid: i32,
) -> Option<FastPlan> {
    let context = regs[0];
    let mut out = FastPlan {
        writes: [(0, 0); 6],
        write_count: 0,
        copies: [FastCopy::EMPTY; 4],
        copy_count: 0,
        ret: 0,
        ret_hi: None,
        ret_r2_r3: None,
        cas: None,
        cas_after: None,
        recheck: None,
    };
    let mut push = |addr: u32, value: u32| {
        out.writes[out.write_count] = (addr, value);
        out.write_count += 1;
    };
    let mut push_copy = |src: u32, dst: u32, len: u32, kind: FastCopyKind| {
        out.copies[out.copy_count] = FastCopy {
            src,
            dst,
            len,
            kind,
        };
        out.copy_count += 1;
    };
    match spec {
        FastImport::Scalar { offset } => push(context.wrapping_add(offset), regs[1]),
        FastImport::ScalarZeroOnly { offset } => {
            if regs[1] != 0 {
                return None;
            }
            push(context.wrapping_add(offset), regs[1]);
        }
        FastImport::ScalarVfp { offset } => push(context.wrapping_add(offset), vfp[0]),
        FastImport::Run {
            offset,
            count,
            vfp: from_vfp,
        } => {
            for i in 0..u32::from(count) {
                let value = if from_vfp {
                    vfp[i as usize]
                } else {
                    core_arg(regs, mem, base, (i + 1) as usize)
                };
                push(context.wrapping_add(offset + i * 4), value);
            }
        }
        FastImport::Indexed { offset, max } => {
            if regs[1] >= max {
                return None;
            }
            push(context.wrapping_add(offset + regs[1] * 4), regs[2]);
        }
        FastImport::ThreadId => out.ret = thread_id?,
        FastImport::TlsAddr => {
            if context > crate::host_calls::TLS_KEY_MAX {
                return None;
            }
            out.ret = tls_base?.wrapping_add(context * 4);
        }
        FastImport::ReturnZero => {}
        FastImport::Aeabi { op } => {
            // The handlers' arithmetic verbatim (see
            // `crate::vita::libkernel`'s AEABI forms); the
            // equivalence test dispatches both at the edges.
            let pair = |lo: usize| u64::from(regs[lo]) | (u64::from(regs[lo + 1]) << 32);
            let ret_pair = |out: &mut FastPlan, value: u64| {
                out.ret = value as u32;
                out.ret_hi = Some((value >> 32) as u32);
            };
            match op {
                AeabiOp::Div0 => {
                    out.ret = regs[0];
                    out.ret_hi = Some(regs[1]);
                }
                AeabiOp::Idiv { signed, divmod } => {
                    let (a, b) = (regs[0], regs[1]);
                    let (quot, rem) = if signed {
                        let (a, b) = (a as i32, b as i32);
                        if b == 0 {
                            let quot = match a.cmp(&0) {
                                std::cmp::Ordering::Greater => i32::MAX,
                                std::cmp::Ordering::Less => i32::MIN,
                                std::cmp::Ordering::Equal => 0,
                            };
                            (quot as u32, a as u32)
                        } else {
                            (a.wrapping_div(b) as u32, a.wrapping_rem(b) as u32)
                        }
                    } else {
                        match a.checked_div(b) {
                            Some(quot) => (quot, a % b),
                            None => (if a == 0 { 0 } else { u32::MAX }, a),
                        }
                    };
                    out.ret = quot;
                    if divmod {
                        out.ret_hi = Some(rem);
                    }
                }
                AeabiOp::Ldivmod { signed } => {
                    let (a, b) = (pair(0), pair(2));
                    let (quot, rem) = if signed {
                        let (a, b) = (a as i64, b as i64);
                        if b == 0 {
                            let quot = match a.cmp(&0) {
                                std::cmp::Ordering::Greater => i64::MAX,
                                std::cmp::Ordering::Less => i64::MIN,
                                std::cmp::Ordering::Equal => 0,
                            };
                            (quot as u64, a as u64)
                        } else {
                            (a.wrapping_div(b) as u64, a.wrapping_rem(b) as u64)
                        }
                    } else {
                        match a.checked_div(b) {
                            Some(quot) => (quot, a % b),
                            None => (if a == 0 { 0 } else { u64::MAX }, a),
                        }
                    };
                    ret_pair(&mut out, quot);
                    out.ret_r2_r3 = Some((rem as u32, (rem >> 32) as u32));
                }
                AeabiOp::Lmul => {
                    let product = pair(0).wrapping_mul(pair(2));
                    ret_pair(&mut out, product);
                }
                AeabiOp::Lshift { left, arithmetic } => {
                    let value = pair(0);
                    let count = regs[2];
                    let shifted = if count >= 64 {
                        if arithmetic && (value as i64) < 0 {
                            u64::MAX
                        } else {
                            0
                        }
                    } else if left {
                        value << count
                    } else if arithmetic {
                        ((value as i64) >> count) as u64
                    } else {
                        value >> count
                    };
                    ret_pair(&mut out, shifted);
                }
                AeabiOp::Lcmp { signed } => {
                    let (a, b) = (pair(0), pair(2));
                    let ordering = if signed {
                        (a as i64).cmp(&(b as i64))
                    } else {
                        a.cmp(&b)
                    };
                    out.ret = match ordering {
                        std::cmp::Ordering::Less => u32::MAX,
                        std::cmp::Ordering::Equal => 0,
                        std::cmp::Ordering::Greater => 1,
                    };
                }
                AeabiOp::FloatToLong { double, signed } => {
                    let value = if double {
                        let v = f64::from_bits(pair(0));
                        if signed { v as i64 as u64 } else { v as u64 }
                    } else {
                        let v = f32::from_bits(regs[0]);
                        if signed { v as i64 as u64 } else { v as u64 }
                    };
                    ret_pair(&mut out, value);
                }
            }
        }
        FastImport::Texture { vertex } => {
            let adopted = adopted_context(gxm_context, context)?;
            let unit = regs[1];
            if unit as usize >= gxmctx::MAX_TEXTURE_UNITS {
                return None;
            }
            let texture = regs[2];
            let words = if texture == 0 {
                [0; 4]
            } else {
                [0, 4, 8, 12].map(|at| word_at(mem, base, texture.wrapping_add(at)))
            };
            let array = if vertex {
                off::VERTEX_TEXTURES
            } else {
                off::TEXTURES
            };
            let slot = adopted.wrapping_add(array + unit * gxmctx::TEXTURE_STRIDE);
            push(slot, texture);
            for (k, word) in words.into_iter().enumerate() {
                push(slot.wrapping_add(4 + k as u32 * 4), word);
            }
            push(slot.wrapping_add(4 + gxmctx::TEXTURE_CONTROL_WORDS * 4), 0);
        }
        FastImport::ReserveUniform { vertex } => {
            let adopted = adopted_context(gxm_context, context)?;
            // The poison diagnostic fills the buffer with a pattern
            // the plan does not spell; armed, the handler runs.
            if vertex && crate::knobs::var_os("VITARS_GXM_UNIFORM_POISON").is_some() {
                return None;
            }
            let program_off = if vertex {
                off::VERTEX_PROGRAM
            } else {
                off::FRAGMENT_PROGRAM
            };
            let handle = word_at(mem, base, adopted.wrapping_add(program_off));
            // Only a stamped handle sizes the buffer from guest
            // memory; anything else the handler reflects, so it
            // keeps the call.
            if handle == 0
                || word_at(mem, base, handle.wrapping_add(gxmprog::off::MAGIC)) != gxmprog::MAGIC
            {
                return None;
            }
            let size = word_at(mem, base, handle.wrapping_add(gxmprog::off::UNIFORM_SIZE));
            let header = word_at(mem, base, handle.wrapping_add(gxmprog::off::HEADER));
            let alloc = size.max(gxmctx::UNIFORM_MIN_ALLOC);
            let ring_base = word_at(mem, base, adopted.wrapping_add(off::UNIFORM_RING_BASE));
            let ring_end = word_at(mem, base, adopted.wrapping_add(off::UNIFORM_RING_END));
            let cursor = word_at(mem, base, adopted.wrapping_add(off::UNIFORM_RING_CURSOR));
            if ring_base == 0 {
                return None;
            }
            let align = gxmctx::UNIFORM_ALIGN;
            let at = (cursor.max(ring_base).wrapping_add(align - 1)) & !(align - 1);
            // A wrap aliases live buffers and warns once on the
            // host; that shape keeps the handler.
            if at < ring_base || at > ring_end || alloc > ring_end - at {
                return None;
            }
            push(
                adopted.wrapping_add(off::UNIFORM_RING_CURSOR),
                at.wrapping_add(alloc),
            );
            let record = adopted.wrapping_add(if vertex {
                off::VERTEX_UNIFORM
            } else {
                off::FRAGMENT_UNIFORM
            });
            push(record, at);
            push(record.wrapping_add(4), size);
            push(record.wrapping_add(8), header);
            push(regs[1], at);
        }
        FastImport::SetDefaultUniform { vertex } => {
            let adopted = adopted_context(gxm_context, context)?;
            let record = adopted.wrapping_add(if vertex {
                off::VERTEX_UNIFORM
            } else {
                off::FRAGMENT_UNIFORM
            });
            push(record, regs[1]);
            push(record.wrapping_add(4), 0);
            // USER_UNIFORM_BUFFER: sized by the drawing program.
            push(record.wrapping_add(8), u32::MAX);
        }
        FastImport::LwMutex { lock } => {
            // `lwwork::fast_lock` / `fast_unlock`'s guard, narrowed
            // to the shapes needing no host state (module docs),
            // over SeqCst loads and CAS-guarded.
            let work = regs[0];
            if regs[1] != 1 || work == 0 {
                return None;
            }
            let id = seqcst_word(mem, base, work.wrapping_add(lwwork::off::ID))?;
            let waiters = seqcst_word(mem, base, work.wrapping_add(lwwork::off::WAITERS))?;
            let held = seqcst_word(mem, base, work.wrapping_add(lwwork::off::COUNT))?;
            let owner = seqcst_word(mem, base, work.wrapping_add(lwwork::off::OWNER))?;
            if id != work || waiters != 0 || held & lwwork::CONTENDED != 0 {
                return None;
            }
            let count_addr = work.wrapping_add(lwwork::off::COUNT);
            if lock {
                if held != 0 {
                    return None;
                }
                // Count CAS before owner, `lwwork::take_free`'s order.
                out.cas = Some(FastCas {
                    addr: count_addr,
                    expect: 0,
                    new: 1,
                });
                push(work.wrapping_add(lwwork::off::OWNER), thid as u32);
            } else {
                if held == 0 || owner != thid as u32 {
                    return None;
                }
                if held == 1 {
                    // Owner CAS to the sentinel, count store,
                    // waiter recheck: the Dekker pair, as the
                    // kernel release. The contended bit alone
                    // left the park side retrying its mark for
                    // as long as holders kept flipping the
                    // count; the recheck lets it publish once,
                    // attempt the take, and park.
                    out.cas = Some(FastCas {
                        addr: work.wrapping_add(lwwork::off::OWNER),
                        expect: thid as u32,
                        new: lwwork::NO_OWNER,
                    });
                    push(count_addr, 0);
                    out.recheck = Some(FastRecheck {
                        waiters: work.wrapping_add(lwwork::off::WAITERS),
                        count: count_addr,
                        held: 1,
                    });
                } else {
                    out.cas = Some(FastCas {
                        addr: count_addr,
                        expect: held,
                        new: held - 1,
                    });
                }
            }
        }
        FastImport::KernelMutex { lock } => {
            // `kmutex::fast_lock` / `fast_unlock`'s guard, narrowed
            // to the shapes needing no host state (module docs):
            // a free take, or an owner release, nobody parked,
            // over SeqCst loads and CAS-guarded.
            let table = mutex_table.filter(|&table| table != 0)?;
            let uid = regs[0];
            if regs[1] != 1 {
                return None;
            }
            let entry = kmutex::entry_addr(table, uid as i32);
            let id = seqcst_word(mem, base, entry.wrapping_add(kmutex::off::ID))?;
            let waiters = seqcst_word(mem, base, entry.wrapping_add(kmutex::off::WAITERS))?;
            let held = seqcst_word(mem, base, entry.wrapping_add(kmutex::off::COUNT))?;
            let owner = seqcst_word(mem, base, entry.wrapping_add(kmutex::off::OWNER))?;
            if id != uid || waiters != 0 {
                return None;
            }
            let count_addr = entry.wrapping_add(kmutex::off::COUNT);
            if lock {
                if held != 0 {
                    return None;
                }
                // Count CAS before owner, the take order.
                out.cas = Some(FastCas {
                    addr: count_addr,
                    expect: 0,
                    new: 1,
                });
                push(entry.wrapping_add(kmutex::off::OWNER), thid as u32);
            } else {
                if held == 0 || held > i32::MAX as u32 || owner != thid as u32 {
                    return None;
                }
                if held == 1 {
                    // Owner CAS to the sentinel, count store,
                    // waiter recheck: the Dekker pair (module
                    // docs). A plain count CAS would orphan a
                    // waiter publishing under the release.
                    out.cas = Some(FastCas {
                        addr: entry.wrapping_add(kmutex::off::OWNER),
                        expect: thid as u32,
                        new: kmutex::NO_OWNER,
                    });
                    push(count_addr, 0);
                    out.recheck = Some(FastRecheck {
                        waiters: entry.wrapping_add(kmutex::off::WAITERS),
                        count: count_addr,
                        held: 1,
                    });
                } else {
                    out.cas = Some(FastCas {
                        addr: count_addr,
                        expect: held,
                        new: held - 1,
                    });
                }
            }
        }
        FastImport::LwCondSignal => {
            // Only the canonical stamped area with nobody parked:
            // a copy resolves on the host, an unknown or deleted
            // area errors there, and a waiter is woken there. The
            // SeqCst loads pair with the park side's SeqCst
            // publication before the bound mutex is released, so
            // a signaler holding that mutex cannot read zero
            // over a waiter already en route to park.
            let work = regs[0];
            if work == 0 || !range_inside(work as u64, 8, base, mem.len()) {
                return None;
            }
            let id = seqcst_word(mem, base, work.wrapping_add(lwcond::off::ID))?;
            let waiters = seqcst_word(mem, base, work.wrapping_add(lwcond::off::WAITERS))?;
            if id != work || waiters != 0 {
                return None;
            }
        }
        FastImport::Atomic { op, bits } => {
            // One step of the handler's own `atomic_step` over a
            // SeqCst load, CAS-guarded where it stores. Null,
            // misaligned and out-of-range stores fall back
            // whole: the first two for the handler's exact
            // `Fatal`, the last for its dropped-store edge.
            let addr = regs[0];
            let size = u32::from(bits) / 8;
            if addr == 0 || !addr.is_multiple_of(size) {
                return None;
            }
            let word_addr = addr & !3;
            let cur = seqcst_word(mem, base, word_addr)?;
            let (new_word, ret) = atomic_step(op, u32::from(bits), addr, cur, regs[1], regs[2]);
            // `Set`/`ClearMask` write no return: r0 stands.
            out.ret = ret.unwrap_or(addr);
            if let Some(new) = new_word {
                out.cas = Some(FastCas {
                    addr: word_addr,
                    expect: cur,
                    new,
                });
            }
        }
        FastImport::ClockStore => {
            let t = clock_us?;
            push(context, t as u32);
            push(context.wrapping_add(4), (t >> 32) as u32);
        }
        FastImport::ClockWide => {
            let t = clock_us?;
            out.ret = t as u32;
            out.ret_hi = Some((t >> 32) as u32);
        }
        FastImport::ClockLow => out.ret = clock_us? as u32,
        FastImport::Vcount => {
            out.ret = (clock_us? / crate::vita::display::VBLANK_US) as u32;
        }
        FastImport::RtcTickStore => {
            let tick = rtc_tick(clock_us?);
            if context != 0 {
                push(context, tick as u32);
                push(context.wrapping_add(4), (tick >> 32) as u32);
            }
        }
        FastImport::RtcTickWide => {
            let tick = rtc_tick(clock_us?);
            out.ret = tick as u32;
            out.ret_hi = Some((tick >> 32) as u32);
        }
        FastImport::RtcTickResolution => out.ret = 1_000_000,
        FastImport::UniformDataF => {
            // The watch reports from inside the handler; armed,
            // the handler runs whole.
            if uniform_watch {
                return None;
            }
            let buffer = regs[0];
            let parameter = regs[1];
            let component_offset = regs[2];
            let count = regs[3];
            if count > MAX_UNIFORM_COMPONENTS {
                return None;
            }
            let source = core_arg(regs, mem, base, 4);
            // The parameter record: its register offset at +12,
            // its type nibble in the packed word at +4. An F16
            // uniform packs two components per register and the
            // handler read-modify-writes the halves, so it keeps
            // the call; a record not wholly in guest memory is a
            // shape the handler reads as zeros, and it keeps the
            // call too rather than planning around the edge.
            let param_base = if parameter == 0 {
                0
            } else {
                if !range_inside(u64::from(parameter), 16, base, mem.len()) {
                    return None;
                }
                if (word_at(mem, base, parameter + 4) >> 4) & 0xf == 1 {
                    return None;
                }
                (word_at(mem, base, parameter + 12) as i32).max(0) as u32
            };
            let at = u64::from(param_base) + u64::from(component_offset);
            let bytes = u64::from(count) * 4;
            let dest = u64::from(buffer) + at * 4;
            if count > 0
                && (!range_inside(u64::from(source), bytes, base, mem.len())
                    || !range_inside(dest, bytes, base, mem.len()))
            {
                return None;
            }
            // The SA-bank record, dropped by the handler past its
            // register ceiling: past it there is no bank write to
            // plan and no bank address needed. Within it, the
            // bank must be cached and placed; uncached, the
            // handler allocates it.
            let end = at + u64::from(count);
            if end <= u64::from(crate::host_calls::MAX_DEFAULT_UNIFORM_REGS) {
                let bank = sa_bank.filter(|&bank| bank != 0)?;
                if !range_inside(u64::from(bank), 4, base, mem.len()) {
                    return None;
                }
                let bank_data =
                    u64::from(bank) + u64::from(crate::host_calls::SA_BANK_DATA) + at * 4;
                if count > 0 && !range_inside(bank_data, bytes, base, mem.len()) {
                    return None;
                }
                // The bank copy runs before the buffer copy, so
                // the source it reads is still the guest's; that
                // order is unobservable unless the bank run
                // overlaps the source or the buffer run, and those
                // two shapes keep the handler, whose snapshot
                // settles them. Source overlapping the BUFFER run
                // is the snapshot descriptor's own case and plans.
                if ranges_overlap(u64::from(source), bytes, bank_data, bytes)
                    || ranges_overlap(dest, bytes, bank_data, bytes)
                {
                    return None;
                }
                if count > 0 {
                    push_copy(source, bank_data as u32, bytes as u32, FastCopyKind::Bytes);
                    push_copy(source, dest as u32, bytes as u32, FastCopyKind::Bytes);
                }
                push_copy(0, bank, 4, FastCopyKind::RaiseWord(end as u32));
            } else if count > 0 {
                push_copy(source, dest as u32, bytes as u32, FastCopyKind::Bytes);
            }
        }
        FastImport::PrecomputedState { vertex } => {
            // The adopted context or nothing: a deferred context
            // named in r0 is swapped in by dispatch and written
            // instead, and no adopted context is the handlers'
            // report. Either shape keeps the handler whole.
            let adopted = adopted_context(gxm_context, context)?;
            let state = regs[1];
            if state == 0
                || !range_inside(
                    u64::from(state),
                    u64::from(gxmstate::off::BYTES),
                    base,
                    mem.len(),
                )
            {
                return None;
            }
            // An uninitialised state - no stage magic - keeps the
            // handler: the vertex bind clears the record there
            // and the fragment bind returns untouched, and neither
            // is a copy this plan spells.
            let magic = if vertex {
                gxmstate::MAGIC_VERTEX
            } else {
                gxmstate::MAGIC_FRAGMENT
            };
            if word_at(mem, base, state + gxmstate::off::MAGIC) != magic {
                return None;
            }
            let block = word_at(mem, base, state + gxmstate::off::BLOCK);
            let block_bytes = if vertex {
                gxmstate::VERTEX_BLOCK_BYTES
            } else {
                gxmstate::FRAGMENT_BLOCK_BYTES
            };
            if block != 0
                && !range_inside(u64::from(block), u64::from(block_bytes), base, mem.len())
            {
                return None;
            }
            let table_off = if vertex {
                off::VERTEX_UNIFORM_BUFFERS
            } else {
                off::FRAGMENT_UNIFORM_BUFFERS
            };
            let textures_off = if vertex {
                off::VERTEX_TEXTURES
            } else {
                off::TEXTURES
            };
            let record_off = if vertex {
                off::VERTEX_UNIFORM
            } else {
                off::FRAGMENT_UNIFORM
            };
            let table_bytes = gxmctx::MAX_UNIFORM_BUFFERS as u32 * 4;
            // Every destination range wholly inside guest memory,
            // or the handler's dropped-store edge keeps the call.
            for (offset, len) in [
                (table_off, table_bytes),
                (textures_off, gxmctx::TEXTURE_ARRAY_BYTES),
                (record_off, gxmctx::uniform_record::BYTES),
            ] {
                if !range_inside(
                    u64::from(adopted) + u64::from(offset),
                    u64::from(len),
                    base,
                    mem.len(),
                ) {
                    return None;
                }
            }
            if vertex {
                if block != 0 {
                    push_copy(
                        block,
                        adopted + table_off,
                        table_bytes,
                        FastCopyKind::NonzeroWords,
                    );
                    push_copy(
                        block + gxmstate::VERTEX_BLOCK_TEXTURES,
                        adopted + textures_off,
                        gxmctx::TEXTURE_ARRAY_BYTES,
                        FastCopyKind::CarriedSlots,
                    );
                }
                // The record words are read here and written
                // after the copies, the handler's own order: it
                // reads buf/size/header before its copies land.
                let record = adopted + record_off;
                push(record, word_at(mem, base, state + gxmstate::off::BUF));
                push(record + 4, word_at(mem, base, state + gxmstate::off::SIZE));
                push(
                    record + 8,
                    word_at(mem, base, state + gxmstate::off::HEADER),
                );
            } else {
                if !range_inside(
                    u64::from(adopted) + u64::from(off::FRAGMENT_PROGRAM),
                    4,
                    base,
                    mem.len(),
                ) {
                    return None;
                }
                if block != 0 {
                    push_copy(
                        block,
                        adopted + textures_off,
                        gxmctx::TEXTURE_ARRAY_BYTES,
                        FastCopyKind::CarriedSlots,
                    );
                    push_copy(
                        block + gxmstate::FRAGMENT_BLOCK_UNIFORM_BUFFERS,
                        adopted + table_off,
                        table_bytes,
                        FastCopyKind::Bytes,
                    );
                } else {
                    // No block: no slot copies, and the table
                    // lands as the zeros the handler writes.
                    push_copy(0, adopted + table_off, table_bytes, FastCopyKind::Zero);
                }
                // The program handle and the record words are
                // written after the copies, as the handler writes
                // them, but read here: the handler reads them
                // after its copies land, so a copy destination
                // overlapping the state struct would change what
                // it reads. That shape keeps the handler whole.
                for (offset, len) in [
                    (textures_off, gxmctx::TEXTURE_ARRAY_BYTES),
                    (table_off, table_bytes),
                    (off::FRAGMENT_PROGRAM, 4),
                    (record_off, gxmctx::uniform_record::BYTES),
                ] {
                    if ranges_overlap(
                        u64::from(state),
                        u64::from(gxmstate::off::BYTES),
                        u64::from(adopted) + u64::from(offset),
                        u64::from(len),
                    ) {
                        return None;
                    }
                }
                push(
                    adopted + off::FRAGMENT_PROGRAM,
                    word_at(mem, base, state + gxmstate::off::HANDLE),
                );
                let record = adopted + record_off;
                push(record, word_at(mem, base, state + gxmstate::off::BUF));
                push(record + 4, word_at(mem, base, state + gxmstate::off::SIZE));
                push(
                    record + 8,
                    word_at(mem, base, state + gxmstate::off::HEADER),
                );
            }
        }
        FastImport::TextureField { field } => {
            // The handlers' field logic over the control words,
            // reusing their layout helpers; reads are
            // out-of-range-zero and writes drop out of range,
            // as `GuestCtx` does.
            let texture = regs[0];
            let arg = regs[1];
            let word = |i: u32| word_at(mem, base, texture.wrapping_add(i * 4));
            // Only the words this form reads, as its handler does.
            let need: u8 = match field {
                TextureField::GetData
                | TextureField::SetData
                | TextureField::Validate => 0b0100,
                TextureField::GetWidth
                | TextureField::GetHeight
                | TextureField::GetType => 0b0010,
                TextureField::GetUAddrMode
                | TextureField::SetUAddrMode
                | TextureField::GetVAddrMode
                | TextureField::SetVAddrMode
                | TextureField::GetMagFilter
                | TextureField::SetMagFilter
                | TextureField::GetGammaMode => 0b0001,
                TextureField::GetNormalizeMode | TextureField::SetNormalizeMode => 0b1000,
                TextureField::GetLodMin | TextureField::SetLodMin => 0b1110,
                _ => 0b0011,
            };
            let w0 = if need & 0b0001 != 0 { word(0) } else { 0 };
            let w1 = if need & 0b0010 != 0 { word(1) } else { 0 };
            let w2 = if need & 0b0100 != 0 { word(2) } else { 0 };
            let w3 = if need & 0b1000 != 0 { word(3) } else { 0 };
            let type_field = (w1 >> 29) & 0x7;
            let strided = type_field == TYPE_LINEAR_STRIDED;
            let field_of = |(shift, mask): (u32, u32)| (w0 >> shift) & mask;
            let mut set_field = |(shift, mask): (u32, u32), value: u32| {
                push(texture, (w0 & !(mask << shift)) | ((value & mask) << shift));
            };
            match field {
                TextureField::GetData => out.ret = w2 & 0xffff_fffc,
                TextureField::SetData => {
                    push(texture.wrapping_add(8), (arg & 0xffff_fffc) | (w2 & 0x3));
                }
                TextureField::GetWidth => out.ret = texture_dims(w1).0,
                TextureField::GetHeight => out.ret = texture_dims(w1).1,
                TextureField::SetWidth | TextureField::SetHeight => {
                    let width = field == TextureField::SetWidth;
                    if texture == 0 {
                        out.ret = SCE_GXM_ERROR_INVALID_POINTER as u32;
                    } else if !(1..=4096).contains(&arg) {
                        out.ret = SCE_GXM_ERROR_INVALID_VALUE as u32;
                    } else if pot_type(type_field) && !arg.is_power_of_two() {
                        out.ret = SCE_GXM_ERROR_INVALID_ALIGNMENT as u32;
                    } else {
                        let (w, h) = texture_dims(w1);
                        let (w, h) = if width { (arg, h) } else { (w, arg) };
                        let keep = if pot_type(type_field) {
                            !0x000f_000f
                        } else {
                            !0x00ff_ffff
                        };
                        push(
                            texture.wrapping_add(4),
                            (w1 & keep) | texture_dims_field(type_field, w, h),
                        );
                    }
                }
                TextureField::GetType => out.ret = type_field << 29,
                TextureField::GetStride => {
                    out.ret = if strided {
                        linear_stride_from_word0(w0)
                    } else {
                        0
                    };
                }
                TextureField::SetStride => {
                    if texture == 0 {
                        out.ret = SCE_GXM_ERROR_INVALID_POINTER as u32;
                    } else if !strided {
                        out.ret = SCE_GXM_ERROR_UNSUPPORTED as u32;
                    } else if let Err(e) = check_byte_stride(arg) {
                        out.ret = e as u32;
                    } else {
                        push(texture, (w0 & !STRIDE_BITS) | pack_linear_stride(arg));
                    }
                }
                TextureField::GetMipmapCount => {
                    out.ret = if strided {
                        0
                    } else {
                        mip_count_of_field(field_of(texword0::MIP_COUNT))
                    };
                }
                TextureField::GetMipmapCountUnsafe => {
                    out.ret = mip_count_of_field(field_of(texword0::MIP_COUNT));
                }
                TextureField::SetMipmapCount => {
                    if strided {
                        out.ret = SCE_GXM_ERROR_UNSUPPORTED as u32;
                    } else if arg > MAX_MIP_COUNT {
                        out.ret = SCE_GXM_ERROR_INVALID_VALUE as u32;
                    } else {
                        set_field(texword0::MIP_COUNT, mip_count_field(arg));
                    }
                }
                TextureField::GetLodBias => {
                    out.ret = if strided {
                        0
                    } else {
                        field_of(texword0::LOD_BIAS)
                    };
                }
                TextureField::SetLodBias => {
                    if texture == 0 {
                        out.ret = SCE_GXM_ERROR_INVALID_POINTER as u32;
                    } else if strided {
                        out.ret = SCE_GXM_ERROR_UNSUPPORTED as u32;
                    } else if arg > texword0::LOD_BIAS.1 {
                        out.ret = SCE_GXM_ERROR_INVALID_VALUE as u32;
                    } else {
                        set_field(texword0::LOD_BIAS, arg);
                    }
                }
                TextureField::GetUAddrMode => out.ret = field_of(texword0::UADDR_MODE),
                TextureField::SetUAddrMode => set_field(texword0::UADDR_MODE, arg),
                TextureField::GetVAddrMode => out.ret = field_of(texword0::VADDR_MODE),
                TextureField::SetVAddrMode => set_field(texword0::VADDR_MODE, arg),
                TextureField::GetMipFilter => {
                    out.ret = if strided {
                        0
                    } else {
                        field_of(texword0::MIP_FILTER) << texword0::MIP_FILTER.0
                    };
                }
                TextureField::SetMipFilter => {
                    set_field(texword0::MIP_FILTER, arg >> texword0::MIP_FILTER.0);
                }
                TextureField::GetMinFilter => {
                    out.ret = field_of(if strided {
                        texword0::MAG_FILTER
                    } else {
                        texword0::MIN_FILTER
                    });
                }
                TextureField::SetMinFilter => set_field(texword0::MIN_FILTER, arg),
                TextureField::GetMagFilter => out.ret = field_of(texword0::MAG_FILTER),
                TextureField::SetMagFilter => set_field(texword0::MAG_FILTER, arg),
                TextureField::GetGammaMode => {
                    out.ret = w0 & (texword0::GAMMA_MODE.1 << texword0::GAMMA_MODE.0);
                }
                TextureField::GetNormalizeMode => out.ret = w3 & texword3::NORMALIZE,
                TextureField::SetNormalizeMode => {
                    // Disabling reports once on the host.
                    if arg & texword3::NORMALIZE == 0 {
                        return None;
                    }
                    push(
                        texture.wrapping_add(12),
                        (w3 & !texword3::NORMALIZE) | texword3::NORMALIZE,
                    );
                }
                TextureField::GetLodMin => {
                    out.ret = if strided {
                        0
                    } else {
                        ((w2 & 0x3) << 2) | ((w3 >> 26) & 0x3)
                    };
                }
                TextureField::SetLodMin => {
                    if strided {
                        out.ret = SCE_GXM_ERROR_UNSUPPORTED as u32;
                    } else {
                        let lod_min = arg & 0xf;
                        push(texture.wrapping_add(8), (w2 & !0x3) | (lod_min >> 2));
                        push(
                            texture.wrapping_add(12),
                            (w3 & !(0x3 << 26)) | ((lod_min & 0x3) << 26),
                        );
                    }
                }
                TextureField::Validate => {
                    out.ret = if texture == 0 {
                        SCE_GXM_ERROR_INVALID_POINTER as u32
                    } else if w2 & 0xffff_fffc == 0 {
                        SCE_GXM_ERROR_INVALID_TEXTURE_DATA_POINTER as u32
                    } else {
                        0
                    };
                }
            }
        }
    }
    Some(out)
}

/// The RTC tick for a cached clock: the handler's expression,
/// over the same constants (`VitaState::guest_wall_tick`).
fn rtc_tick(clock_us: u64) -> u64 {
    crate::vita::services::rtc::RTC_UNIX_EPOCH_TICKS
        .wrapping_add(crate::host_calls::GUEST_WALL_EPOCH_US.wrapping_add(clock_us))
}

/// The adopted context a phase-B form may write, or the fallback:
/// uncached, cached as none adopted, or r0 naming any other
/// context keeps the handler - its no-context report in the first
/// shapes, and dispatch's deferred-context swap in the last,
/// where the handler writes the named deferred block, not this
/// one. A conforming title names the adopted context, so the
/// hot path is the equality.
fn adopted_context(gxm_context: Option<u32>, named: u32) -> Option<u32> {
    gxm_context.filter(|&context| context != 0 && context == named)
}

/// Positional core argument `n`, as `GuestCtx::arg` reads it: r0..r3,
/// then the guest stack, with an out-of-range stack word reading zero.
fn core_arg(regs: &[u32; REG_COUNT], mem: &[u8], base: u32, n: usize) -> u32 {
    if n < 4 {
        return regs[n];
    }
    let addr = regs[SP].wrapping_add(((n - 4) * 4) as u32);
    word_at(mem, base, addr)
}

/// The guest word at `addr` by SeqCst atomic load, or `None`
/// when it is not wholly inside `mem` or the host backing
/// cannot load/swap it atomically (unaligned): the sync and
/// atomic plans fall back whole on either shape.
fn seqcst_word(mem: &[u8], base: u32, addr: u32) -> Option<u32> {
    let off = store_offset(addr, base, mem.len())?;
    if !(mem.as_ptr() as usize + off).is_multiple_of(4) {
        return None;
    }
    Some(load_u32_bytes(&mem[off..off + 4]))
}

/// The guest word at `addr`, or 0 when it is not wholly inside `mem` -
/// `GuestCtx::read_u32`'s rule.
fn word_at(mem: &[u8], base: u32, addr: u32) -> u32 {
    let Some(off) = addr.checked_sub(base).map(|o| o as usize) else {
        return 0;
    };
    match mem.get(off..off + 4) {
        Some(bytes) => u32::from_le_bytes(bytes.try_into().expect("4 bytes")),
        None => 0,
    }
}

/// Where a planned store lands in `mem`, or `None` when the handler
/// would drop it: `GuestCtx::write_u32`'s bounds rule, shared so the
/// engine's write and the handler's cannot disagree about the edge.
pub fn store_offset(addr: u32, base: u32, mem_len: usize) -> Option<usize> {
    let off = addr.checked_sub(base)? as usize;
    (off + 4 <= mem_len).then_some(off)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VitaState};

    const BASE: u32 = 0x1000_0000;
    const MEM_LEN: usize = 0x1_0000;
    const CTX: u32 = BASE + 0x100;
    const STACK: u32 = BASE + 0x8000;
    /// Phase-B fixtures: a stamped program handle bound in both
    /// stages, a texture struct, the uniform ring, and the reserve
    /// out-pointer.
    const HANDLE: u32 = BASE + 0x400;
    const HEADER: u32 = BASE + 0x500;
    const TEXTURE: u32 = BASE + 0x600;
    const OUT: u32 = BASE + 0x700;
    const RING: u32 = BASE + 0x2000;
    /// The clock both paths read: a nonzero high word and a low
    /// word no seeded register carries, so a dropped or swapped
    /// half cannot pass unnoticed.
    const CLOCK_US: u64 = 0x0000_0002_89ab_cdef;
    /// Lightweight-mutex fixtures: one free, one held by the
    /// seeded current thread (0x1234) one level deep.
    const LW_FREE: u32 = BASE + 0x1000;
    const LW_HELD: u32 = BASE + 0x1020;
    /// Kernel-mutex fixtures: the table, and the uids a fresh
    /// state's first two creates hand out - one free, one held
    /// by the seeded current thread (0x1234) one level deep.
    const MUTEX_TABLE: u32 = BASE + 0x5000;
    const KM_FREE: u32 = 0x100;
    const KM_HELD: u32 = 0x101;
    const COND: u32 = BASE + 0x1100;
    /// Atomic fixture: a word whose byte and half fields are
    /// sign-negative, so sign extension is part of what the
    /// equivalence proves.
    const ATOMIC: u32 = BASE + 0x1200;
    /// Bulk-copy fixtures: the SA bank the host places at
    /// `SA_BANK` (see `host_path`), a parameter record at
    /// register 4, 64 source components, the uniform buffer they
    /// land in, and one initialised state per stage, each
    /// carrying two texture slots and two table entries over a
    /// zeroed arrays block.
    const SA_BANK: u32 = BASE + 0x3000;
    const PARAM: u32 = BASE + 0x0a00;
    const SOURCE: u32 = BASE + 0x0c00;
    const UNIFORM_BUF: u32 = BASE + 0x0e00;
    const VSTATE: u32 = BASE + 0x4000;
    const VBLOCK: u32 = BASE + 0x4100;
    const FSTATE: u32 = BASE + 0x4400;
    const FBLOCK: u32 = BASE + 0x4500;

    /// Distinctive register/VFP/stack contents: every argument slot a
    /// different value, the VFP file carrying bit patterns a float
    /// round-trip would mangle.
    fn seeded() -> ([u32; REG_COUNT], [u32; VFP_ARG_COUNT], Vec<u8>) {
        let mut regs = [0u32; REG_COUNT];
        regs[0] = CTX;
        regs[1] = 3; // a valid stream/uniform index, and a scalar value
        regs[2] = 0x2222_2222;
        regs[3] = 0x3333_3333;
        regs[SP] = STACK;
        regs[14] = BASE + 0x40;
        let mut vfp = [0u32; VFP_ARG_COUNT];
        vfp[..6].copy_from_slice(&[
            0x3f80_0000,
            0xbf00_0000,
            0x7fa0_0001, // signalling NaN pattern
            0x0000_0001, // denormal
            0x4479_c000,
            0x8000_0000, // -0.0
        ]);
        let mut mem: Vec<u8> = (0..MEM_LEN).map(|i| (i % 251) as u8).collect();
        for (i, w) in [0x4444_4444u32, 0x5555_5555, 0x6666_6666]
            .iter()
            .enumerate()
        {
            let at = (STACK - BASE) as usize + i * 4;
            mem[at..at + 4].copy_from_slice(&w.to_le_bytes());
        }
        let mut put = |addr: u32, value: u32| {
            let at = (addr - BASE) as usize;
            mem[at..at + 4].copy_from_slice(&value.to_le_bytes());
        };
        // The stamped handle: 64 uniform bytes for HEADER.
        put(HANDLE + gxmprog::off::MAGIC, gxmprog::MAGIC);
        put(HANDLE + gxmprog::off::UNIFORM_SIZE, 64);
        put(
            HANDLE + gxmprog::off::UNIFORM_ALLOC,
            gxmctx::UNIFORM_MIN_ALLOC,
        );
        put(HANDLE + gxmprog::off::HEADER, HEADER);
        put(CTX + off::VERTEX_PROGRAM, HANDLE);
        put(CTX + off::FRAGMENT_PROGRAM, HANDLE);
        // The ring, cursor deliberately unaligned so the bump's
        // alignment is part of what the equivalence proves.
        put(CTX + off::UNIFORM_RING_BASE, RING);
        put(CTX + off::UNIFORM_RING_END, RING + 0x2000);
        put(CTX + off::UNIFORM_RING_CURSOR, RING + 8);
        for (i, w) in [0xaaaa_0001u32, 0xbbbb_0002, 0xcccc_0003, 0xdddd_0004]
            .iter()
            .enumerate()
        {
            put(TEXTURE + i as u32 * 4, *w);
        }
        // The work areas as `lwwork::init` / `init_held` lay them
        // out, so the host registration in `host_path` rewrites
        // the same words and only the call itself differs.
        for (work, owner, count) in [(LW_FREE, lwwork::NO_OWNER, 0), (LW_HELD, 0x1234, 1)] {
            put(work + lwwork::off::ID, work);
            put(work + lwwork::off::OWNER, owner);
            put(work + lwwork::off::COUNT, count);
            put(work + lwwork::off::WAITERS, 0);
        }
        // The kernel-mutex entries as a create leaves them, so
        // the host creates in `host_path` rewrite the same words
        // and only the call itself differs.
        for (uid, owner, count) in [(KM_FREE, 0, 0), (KM_HELD, 0x1234, 1)] {
            let entry = kmutex::entry_addr(MUTEX_TABLE, uid as i32);
            put(entry + kmutex::off::ID, uid);
            put(entry + kmutex::off::OWNER, owner);
            put(entry + kmutex::off::COUNT, count);
            put(entry + kmutex::off::WAITERS, 0);
        }
        // The cond work area as `create_lw_cond` lays it out:
        // its own address stamped, nobody parked.
        put(COND, COND);
        put(COND + 4, 0);
        put(COND + 8, 0);
        put(COND + 12, 0);
        put(ATOMIC, 0xa5c3_807f);
        // The SA bank's high-water mark starts at zero, so the
        // uniform record raises it where both paths can see it.
        put(SA_BANK, 0);
        // The parameter record: F32 type nibble, register 4.
        put(PARAM, 0);
        put(PARAM + 4, 0);
        put(PARAM + 8, 16);
        put(PARAM + 12, 4);
        for i in 0..64u32 {
            put(SOURCE + i * 4, 0x5100_0000 + i);
        }
        // The precomputed states. The blocks start zeroed - the
        // unwritten fill the skipping copies must leave standing
        // in the context - then carry two slots each.
        for block in [VBLOCK, FBLOCK] {
            for i in 0..gxmstate::FRAGMENT_BLOCK_BYTES / 4 {
                put(block + i * 4, 0);
            }
        }
        // Vertex table slots 2 and 5; fragment table slots 0
        // and 3; the structs themselves.
        put(VBLOCK + 2 * 4, 0xab00_0002);
        put(VBLOCK + 5 * 4, 0xab00_0005);
        put(
            FBLOCK + gxmstate::FRAGMENT_BLOCK_UNIFORM_BUFFERS,
            0xcd00_0000,
        );
        put(
            FBLOCK + gxmstate::FRAGMENT_BLOCK_UNIFORM_BUFFERS + 3 * 4,
            0xcd00_0003,
        );
        for (state, magic, block, handle) in [
            (VSTATE, gxmstate::MAGIC_VERTEX, VBLOCK, HANDLE),
            (FSTATE, gxmstate::MAGIC_FRAGMENT, FBLOCK, 0x7777_0001),
        ] {
            put(state + gxmstate::off::MAGIC, magic);
            put(state + gxmstate::off::BLOCK, block);
            put(state + gxmstate::off::HANDLE, handle);
            put(state + gxmstate::off::HEADER, HEADER);
            put(state + gxmstate::off::BUF, BASE + 0x900);
            put(state + gxmstate::off::SIZE, 64);
        }
        // The carried texture slots: vertex units 1 and 4,
        // fragment units 2 and 7.
        let mut put_slot = |array: u32, unit: u32, addr: u32, seed: u32| {
            let slot = array + unit * gxmctx::TEXTURE_STRIDE;
            put(slot, addr);
            for k in 0..4u32 {
                put(slot + 4 + k * 4, seed + k);
            }
            put(slot + 20, 1);
        };
        put_slot(
            VBLOCK + gxmstate::VERTEX_BLOCK_TEXTURES,
            1,
            TEXTURE,
            0x1111_0000,
        );
        put_slot(
            VBLOCK + gxmstate::VERTEX_BLOCK_TEXTURES,
            4,
            TEXTURE + 0x40,
            0x4444_0000,
        );
        put_slot(FBLOCK, 2, TEXTURE, 0x2222_0000);
        put_slot(FBLOCK, 7, TEXTURE + 0x40, 0x7777_0000);
        (regs, vfp, mem)
    }

    /// The argument shape each phase-B form claims, over the
    /// seeded fixtures.
    fn seed_phase_b(regs: &mut [u32; REG_COUNT], mem: &mut [u8], spec: FastImport) {
        match spec {
            FastImport::Texture { .. } => {
                regs[1] = 3;
                regs[2] = TEXTURE;
            }
            FastImport::ReserveUniform { .. } => regs[1] = OUT,
            FastImport::SetDefaultUniform { .. } => regs[1] = BASE + 0x900,
            FastImport::TlsAddr => regs[0] = 3,
            FastImport::LwMutex { lock } => {
                regs[0] = if lock { LW_FREE } else { LW_HELD };
                regs[1] = 1;
            }
            FastImport::KernelMutex { lock } => {
                regs[0] = if lock { KM_FREE } else { KM_HELD };
                regs[1] = 1;
                regs[2] = 0;
            }
            FastImport::LwCondSignal => regs[0] = COND,
            FastImport::Atomic { .. } => {
                regs[0] = ATOMIC;
                regs[1] = 0x0f0f_0f0f;
                regs[2] = 0x1234_5678;
            }
            FastImport::UniformDataF => {
                // Buffer, parameter, component offset 2 (so the
                // run starts at register 6), 16 components, and
                // the source pointer in the stack argument slot.
                regs[0] = UNIFORM_BUF;
                regs[1] = PARAM;
                regs[2] = 2;
                regs[3] = 16;
                let at = (STACK - BASE) as usize;
                mem[at..at + 4].copy_from_slice(&SOURCE.to_le_bytes());
            }
            FastImport::PrecomputedState { vertex } => {
                regs[0] = CTX;
                regs[1] = if vertex { VSTATE } else { FSTATE };
            }
            FastImport::TextureField { field } => {
                regs[0] = TEXTURE;
                regs[1] = match field {
                    TextureField::SetData => BASE + 0x900,
                    TextureField::SetWidth | TextureField::SetHeight => 256,
                    TextureField::SetStride => 1024,
                    TextureField::SetNormalizeMode => 0x8000_0000,
                    TextureField::SetMipFilter => 0x200,
                    _ => 3,
                };
            }
            _ => {}
        }
    }

    /// The real handler over the seeded state.
    fn host_path(
        func_nid: u32,
        regs: &mut [u32; REG_COUNT],
        vfp: &mut [u32; VFP_ARG_COUNT],
        mem: &mut [u8],
    ) {
        // A region larger than the fixture memory: the heap
        // ceiling sits a main-stack reserve below its top, and
        // the SA bank allocation below must land, not exhaust.
        let mut st = VitaState::new(BASE, 0x80_0000, Box::new(DeterministicWorld::default()));
        // The thread the handler reports on: what the engine's cache
        // holds after a host-path answer on this thread.
        st.set_preemptive(true);
        st.set_current(0x1234);
        st.advance_time_to(CLOCK_US);
        // The adopted context the engine's cache holds: the
        // one r0 names, the only shape phase B claims.
        st.adopt_gxm_context(regs[0]);
        // The SA bank where the engine's cache would hold it:
        // placed before the guest runs, at the fixture address.
        st.set_alloc_base(SA_BANK);
        let mut slice = SliceMemory(mem);
        let mut ctx = crate::host_calls::GuestCtx::new(regs, vfp, &mut slice, BASE);
        // The mutex fixtures are known to the host, as a create
        // would have left them; an unknown stamp is a fallback.
        if matches!(fast_import(func_nid), Some(FastImport::LwMutex { .. })) {
            st.lwmutex_register(&mut ctx, LW_FREE);
            st.lwmutex_register_init(&mut ctx, LW_HELD, 1);
        }
        if matches!(fast_import(func_nid), Some(FastImport::KernelMutex { .. })) {
            st.set_mutex_table(MUTEX_TABLE);
            // The fixture uids are a fresh state's first two
            // creates; the held one starts one level deep in
            // the seeded current thread, as seeded.
            assert_eq!(st.create_mutex(&mut ctx, "free", 0, 0), KM_FREE as i32);
            assert_eq!(st.create_mutex(&mut ctx, "held", 0, 1), KM_HELD as i32);
        }
        // The cond fixture is known to the host, bound to the free
        // mutex, as a create would have left it.
        if matches!(fast_import(func_nid), Some(FastImport::LwCondSignal)) {
            st.lwmutex_register(&mut ctx, LW_FREE);
            st.lwcond_bind_mutex(COND, LW_FREE);
        }
        crate::vita::dispatch(crate::nid::lib::SCE_GXM, func_nid, &mut ctx, &mut st);
    }

    /// The fast plan applied with the handler's store-bounds rule.
    fn fast_path(
        spec: FastImport,
        regs: &mut [u32; REG_COUNT],
        vfp: &mut [u32; VFP_ARG_COUNT],
        mem: &mut [u8],
    ) {
        let plan = plan(
            spec,
            regs,
            vfp,
            mem,
            BASE,
            Some(0x1234),
            Some(BASE + 0x10_0000),
            Some(regs[0]),
            Some(CLOCK_US),
            Some(SA_BANK),
            Some(MUTEX_TABLE),
            0x1234,
        )
        .expect("seeded arguments take the fast path");
        regs[0] = apply(&plan, mem, BASE, &mut |_, _| {}).expect("seeded plan executes");
        if let Some(hi) = plan.ret_hi {
            regs[1] = hi;
        }
        if let Some((r2, r3)) = plan.ret_r2_r3 {
            regs[2] = r2;
            regs[3] = r3;
        }
        let _ = vfp;
    }

    /// The TLS plan over the base a host answer implied, for
    /// the first, a middle and the last key: the handler's own
    /// answers on one retained state, so the array the first
    /// query allocated is the one every later key indexes.
    #[test]
    fn tls_addr_plan_matches_handler_answers() {
        let (mut regs, vfp, mut mem) = seeded();
        // Room past the arena base, so the first query's
        // array allocation succeeds as it does on a title.
        let mut st = VitaState::new(BASE, 0x80_0000, Box::new(DeterministicWorld::default()));
        st.set_preemptive(true);
        st.set_current(0x1234);
        let mut host_answer = |key: u32, regs: &mut [u32; REG_COUNT], mem: &mut [u8]| {
            regs[0] = key;
            let mut vfp = vfp;
            let mut slice = SliceMemory(mem);
            let mut ctx = crate::host_calls::GuestCtx::new(regs, &mut vfp, &mut slice, BASE);
            crate::vita::dispatch(
                crate::nid::lib::SCE_GXM,
                lk::GET_TLS_ADDR,
                &mut ctx,
                &mut st,
            );
            regs[0]
        };
        let first = host_answer(3, &mut regs, &mut mem);
        assert_ne!(first, 0, "the first query allocates the array");
        let base = first - 3 * 4;
        let spec = fast_import(lk::GET_TLS_ADDR).expect("TLS form is fast");
        for key in [0, 3, crate::host_calls::TLS_KEY_MAX] {
            let want = host_answer(key, &mut regs, &mut mem);
            regs[0] = key;
            let planned = plan(
                spec,
                &regs,
                &vfp,
                &mem,
                BASE,
                None,
                Some(base),
                None,
                None,
                Some(SA_BANK),
                Some(MUTEX_TABLE),
                0x1234,
            )
            .expect("cached base plans");
            assert_eq!(planned.ret, want, "key {key}");
            assert_eq!(planned.write_count, 0, "key {key}");
            assert_eq!(planned.ret_hi, None, "key {key}");
        }
    }

    /// Byte-for-byte memory equality, reported as the first
    /// differing offset and the count, not two whole memories.
    fn assert_mem_eq(a: &[u8], b: &[u8], what: &str) {
        if a == b {
            return;
        }
        let first = a.iter().zip(b).position(|(x, y)| x != y).unwrap_or(0);
        let count = a.iter().zip(b).filter(|(x, y)| x != y).count();
        panic!(
            "{what}: {count} bytes differ, first at guest {:#x}: handler {:#04x} fast {:#04x}",
            BASE + first as u32,
            a[first],
            b[first]
        );
    }

    /// Every table entry, both paths, identical memory and registers.
    /// The gated W enables are seeded with r1 = 3, which is their
    /// fallback form, so they are re-seeded with the zero form the
    /// table actually claims.
    #[test]
    fn every_fast_import_matches_its_handler() {
        for &(nid, spec) in FAST_IMPORTS {
            // The TLS array allocates in the arena past this
            // fixture's memory; its equivalence is
            // `tls_addr_plan_matches_handler_answers`'s.
            if matches!(spec, FastImport::TlsAddr) {
                continue;
            }
            let (mut regs_a, mut vfp_a, mut mem_a) = seeded();
            let (mut regs_b, mut vfp_b, mut mem_b) = seeded();
            if matches!(spec, FastImport::ScalarZeroOnly { .. }) {
                regs_a[1] = 0;
                regs_b[1] = 0;
            }
            seed_phase_b(&mut regs_a, &mut mem_a, spec);
            seed_phase_b(&mut regs_b, &mut mem_b, spec);
            host_path(nid, &mut regs_a, &mut vfp_a, &mut mem_a);
            fast_path(spec, &mut regs_b, &mut vfp_b, &mut mem_b);
            assert_mem_eq(
                &mem_a,
                &mem_b,
                &format!("memory differs for NID {nid:#010x}"),
            );
            assert_eq!(regs_a, regs_b, "registers differ for NID {nid:#010x}");
            assert_eq!(vfp_a, vfp_b, "VFP registers differ for NID {nid:#010x}");
        }
    }

    /// The AEABI compiler helpers at their edges: div0, the
    /// wrapping minimum, shift counts past the width, NaN and
    /// saturating float conversions. Each is pure register
    /// arithmetic, so each must plan, and the plan must land
    /// exactly the handler's registers (r2/r3 included, where
    /// the long divmod remainder lives).
    #[test]
    fn aeabi_helpers_plan_and_match_their_handlers() {
        const NIDS: &[u32] = &[
            lk::AEABI_IDIV0,
            lk::AEABI_LDIV0,
            lk::AEABI_IDIV,
            lk::AEABI_IDIVMOD,
            lk::AEABI_UIDIV,
            lk::AEABI_UIDIVMOD,
            lk::AEABI_LDIVMOD,
            lk::AEABI_ULDIVMOD,
            lk::AEABI_IDIV_SYSMEM,
            lk::AEABI_IDIVMOD_SYSMEM,
            lk::AEABI_UIDIV_SYSMEM,
            lk::AEABI_UIDIVMOD_SYSMEM,
            lk::AEABI_LDIVMOD_SYSMEM,
            lk::AEABI_ULDIVMOD_SYSMEM,
            lk::AEABI_LMUL,
            lk::AEABI_LLSL,
            lk::AEABI_LLSR,
            lk::AEABI_LASR,
            lk::AEABI_LCMP,
            lk::AEABI_ULCMP,
            lk::AEABI_LMUL_SYSMEM,
            lk::AEABI_LLSL_SYSMEM,
            lk::AEABI_LLSR_SYSMEM,
            lk::AEABI_LASR_SYSMEM,
            lk::AEABI_LCMP_SYSMEM,
            lk::AEABI_ULCMP_SYSMEM,
            lk::AEABI_F2LZ,
            lk::AEABI_F2ULZ,
            lk::AEABI_D2LZ,
            lk::AEABI_D2ULZ,
        ];
        // (r0, r1, r2, r3): div0 both signs and zero, INT_MIN/-1,
        // a shift count past 64, NaN and huge float bit patterns.
        const EDGES: &[(u32, u32, u32, u32)] = &[
            (0, 0, 0, 0),
            (7, 0, 0, 0),
            (0xffff_fff9, 0, 0, 0),
            (0x8000_0000, 0xffff_ffff, 0xffff_ffff, 0xffff_ffff),
            (0x8000_0000, 0x8000_0000, 0, 0),
            (0x7fc0_0000, 0x7ff8_0000, 65, 0),
            (0xffff_ffff, 0x7fef_ffff, 63, 0),
            (123_456_789, 987, 0x1111_1111, 0x2222_2222),
        ];
        for &nid in NIDS {
            let spec = fast_import(nid)
                .unwrap_or_else(|| panic!("AEABI NID {nid:#010x} has no fast form"));
            for &(r0, r1, r2, r3) in EDGES {
                let (mut regs_a, mut vfp_a, mut mem_a) = seeded();
                let (mut regs_b, mut vfp_b, mut mem_b) = seeded();
                for regs in [&mut regs_a, &mut regs_b] {
                    regs[0] = r0;
                    regs[1] = r1;
                    regs[2] = r2;
                    regs[3] = r3;
                }
                host_path(nid, &mut regs_a, &mut vfp_a, &mut mem_a);
                fast_path(spec, &mut regs_b, &mut vfp_b, &mut mem_b);
                assert_mem_eq(&mem_a, &mem_b, &format!("AEABI {nid:#010x} memory"));
                assert_eq!(
                    regs_a, regs_b,
                    "AEABI {nid:#010x} registers for ({r0:#x}, {r1:#x}, {r2:#x}, {r3:#x})"
                );
                assert_eq!(vfp_a, vfp_b, "AEABI {nid:#010x} VFP registers");
            }
        }
    }

    /// Price one AEABI crossing: the host dispatch it used to
    /// take against the fast plan that replaces it.
    /// `cargo test --release -p vitars-core --lib aeabi_crossing_bench -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn aeabi_crossing_bench() {
        const ITERS: u32 = 200_000;
        for nid in [lk::AEABI_IDIV, lk::AEABI_LDIVMOD, lk::AEABI_LMUL] {
            let (mut regs, mut vfp, mut mem) = seeded();
            regs[0] = 123_456_789;
            regs[1] = 987;
            regs[2] = 0x1111_1111;
            regs[3] = 0x2222_2222;
            // The crossing as the engine pays it: the host lock
            // plus the dispatch wrapper (timing, census, trace)
            // around the handler. The engine's publish and
            // invalidation after it are not priced, so the old
            // arm understates the crossing it replaces.
            let env = std::sync::Mutex::new(crate::VitaEnv::with_default_world(
                vec![(crate::nid::lib::SCE_GXM, nid)],
                BASE,
                0x80_0000,
            ));
            let started = std::time::Instant::now();
            let mut acc = 0u32;
            for i in 0..ITERS {
                let mut r = regs;
                r[0] = r[0].wrapping_add(i);
                let mut host = env.lock().unwrap_or_else(|e| e.into_inner());
                let mut slice = SliceMemory(&mut mem);
                crate::ImportDispatch::dispatch(&mut *host, 0, &mut r, &mut vfp, &mut slice, BASE);
                drop(host);
                acc ^= r[0] ^ r[2];
            }
            let host = started.elapsed();
            let spec = fast_import(nid).expect("AEABI form is fast");
            let started = std::time::Instant::now();
            for i in 0..ITERS {
                let mut r = regs;
                r[0] = r[0].wrapping_add(i);
                fast_path(spec, &mut r, &mut vfp, &mut mem);
                acc ^= r[0] ^ r[2];
            }
            let fast = started.elapsed();
            println!(
                "aeabi {nid:#010x}: host dispatch {host:?} ({:.0} ns/call), \
                 fast plan {fast:?} ({:.0} ns/call), acc {acc:#x}",
                host.as_nanos() as f64 / f64::from(ITERS),
                fast.as_nanos() as f64 / f64::from(ITERS),
            );
        }
    }

    /// The fallback gates: a nonzero W enable, an out-of-range index
    /// and an uncached thread id or clock all plan to nothing, so the host
    /// handler (and its warnings) runs instead.
    #[test]
    fn gated_forms_fall_back() {
        let (mut regs, vfp, mut mem) = seeded();
        for nid in [g::SET_W_CLAMP_ENABLE, g::SET_W_BUFFER_ENABLE] {
            assert_eq!(
                plan(
                    fast_import(nid).unwrap(),
                    &regs,
                    &vfp,
                    &mem,
                    BASE,
                    None,
                    None,
                    Some(CTX),
                    None,
                    Some(SA_BANK),
                    Some(MUTEX_TABLE),
                    0x1234
                ),
                None
            );
        }
        regs[1] = gxmctx::MAX_VERTEX_STREAMS as u32;
        assert_eq!(
            plan(
                fast_import(g::SET_VERTEX_STREAM).unwrap(),
                &regs,
                &vfp,
                &mem,
                BASE,
                None,
                None,
                Some(CTX),
                None,
                Some(SA_BANK),
                Some(MUTEX_TABLE),
                0x1234
            ),
            None
        );
        regs[1] = gxmctx::MAX_UNIFORM_BUFFERS as u32;
        for nid in [g::SET_VERTEX_UNIFORM_BUFFER, g::SET_FRAGMENT_UNIFORM_BUFFER] {
            assert_eq!(
                plan(
                    fast_import(nid).unwrap(),
                    &regs,
                    &vfp,
                    &mem,
                    BASE,
                    None,
                    None,
                    Some(CTX),
                    None,
                    Some(SA_BANK),
                    Some(MUTEX_TABLE),
                    0x1234
                ),
                None
            );
        }
        assert_eq!(
            plan(
                fast_import(lk::GET_THREAD_ID).unwrap(),
                &regs,
                &vfp,
                &mem,
                BASE,
                None,
                None,
                Some(CTX),
                None,
                Some(SA_BANK),
                Some(MUTEX_TABLE),
                0x1234
            ),
            None
        );
        // TLS slots: uncached, and a key past the array, keep
        // the handler - the first query allocates there, the
        // bad key gets its loud-once report there.
        regs[0] = 3;
        assert_eq!(
            plan(
                fast_import(lk::GET_TLS_ADDR).unwrap(),
                &regs,
                &vfp,
                &mem,
                BASE,
                None,
                None,
                Some(CTX),
                None,
                Some(SA_BANK),
                Some(MUTEX_TABLE),
                0x1234
            ),
            None
        );
        regs[0] = crate::host_calls::TLS_KEY_MAX + 1;
        assert_eq!(
            plan(
                fast_import(lk::GET_TLS_ADDR).unwrap(),
                &regs,
                &vfp,
                &mem,
                BASE,
                None,
                Some(BASE + 0x10_0000),
                Some(CTX),
                None,
                Some(SA_BANK),
                Some(MUTEX_TABLE),
                0x1234
            ),
            None
        );
        regs[0] = CTX;
        // Phase B without the adopted context cached, or with
        // none adopted, keeps the handler and its report.
        for nid in [
            g::SET_FRAGMENT_TEXTURE,
            g::SET_VERTEX_TEXTURE,
            g::RESERVE_VERTEX_DEFAULT_UNIFORM_BUFFER,
            g::RESERVE_FRAGMENT_DEFAULT_UNIFORM_BUFFER,
            g::SET_VERTEX_DEFAULT_UNIFORM_BUFFER,
            g::SET_FRAGMENT_DEFAULT_UNIFORM_BUFFER,
        ] {
            let spec = fast_import(nid).unwrap();
            seed_phase_b(&mut regs, &mut mem, spec);
            for cached in [None, Some(0)] {
                assert_eq!(
                    plan(
                        spec,
                        &regs,
                        &vfp,
                        &mem,
                        BASE,
                        None,
                        None,
                        cached,
                        None,
                        Some(SA_BANK),
                        Some(MUTEX_TABLE),
                        0x1234
                    ),
                    None,
                    "NID {nid:#010x} cached {cached:?}"
                );
            }
        }
        // Phase B naming a context other than the adopted one
        // keeps the handler: dispatch points the adopted
        // context at a named DEFERRED context for the call, so
        // a fast form writing the adopted block would bind
        // into the wrong context and leave the deferred
        // block stale for its recorded draws.
        regs[0] = CTX + 0x1000;
        for nid in [
            g::SET_FRAGMENT_TEXTURE,
            g::SET_VERTEX_TEXTURE,
            g::RESERVE_VERTEX_DEFAULT_UNIFORM_BUFFER,
            g::RESERVE_FRAGMENT_DEFAULT_UNIFORM_BUFFER,
            g::SET_VERTEX_DEFAULT_UNIFORM_BUFFER,
            g::SET_FRAGMENT_DEFAULT_UNIFORM_BUFFER,
        ] {
            let spec = fast_import(nid).unwrap();
            seed_phase_b(&mut regs, &mut mem, spec);
            assert_eq!(
                plan(
                    spec,
                    &regs,
                    &vfp,
                    &mem,
                    BASE,
                    None,
                    None,
                    Some(CTX),
                    None,
                    Some(SA_BANK),
                    Some(MUTEX_TABLE),
                    0x1234
                ),
                None,
                "NID {nid:#010x} naming a non-adopted context"
            );
        }
        regs[0] = CTX;
        // An out-of-range texture unit keeps its warning.
        regs[1] = gxmctx::MAX_TEXTURE_UNITS as u32;
        regs[2] = TEXTURE;
        for nid in [g::SET_FRAGMENT_TEXTURE, g::SET_VERTEX_TEXTURE] {
            assert_eq!(
                plan(
                    fast_import(nid).unwrap(),
                    &regs,
                    &vfp,
                    &mem,
                    BASE,
                    None,
                    None,
                    Some(CTX),
                    None,
                    Some(SA_BANK),
                    Some(MUTEX_TABLE),
                    0x1234
                ),
                None
            );
        }
        // A reserve over an unstamped handle, a ring with no
        // base, and a ring the bump would wrap all keep the
        // handler: reflection, allocation and the wrap warning
        // are host work.
        let reserve = fast_import(g::RESERVE_VERTEX_DEFAULT_UNIFORM_BUFFER).unwrap();
        seed_phase_b(&mut regs, &mut mem, reserve);
        let mut unstamped = mem.clone();
        let at = (HANDLE - BASE) as usize;
        unstamped[at..at + 4].copy_from_slice(&0u32.to_le_bytes());
        assert_eq!(
            plan(
                reserve,
                &regs,
                &vfp,
                &unstamped,
                BASE,
                None,
                None,
                Some(CTX),
                None,
                Some(SA_BANK),
                Some(MUTEX_TABLE),
                0x1234
            ),
            None
        );
        let mut no_ring = mem.clone();
        let at = (CTX + off::UNIFORM_RING_BASE - BASE) as usize;
        no_ring[at..at + 4].copy_from_slice(&0u32.to_le_bytes());
        assert_eq!(
            plan(
                reserve,
                &regs,
                &vfp,
                &no_ring,
                BASE,
                None,
                None,
                Some(CTX),
                None,
                Some(SA_BANK),
                Some(MUTEX_TABLE),
                0x1234
            ),
            None
        );
        let mut wrapping = mem.clone();
        let at = (CTX + off::UNIFORM_RING_CURSOR - BASE) as usize;
        wrapping[at..at + 4].copy_from_slice(&(RING + 0x1f80).to_le_bytes());
        assert_eq!(
            plan(
                reserve,
                &regs,
                &vfp,
                &wrapping,
                BASE,
                None,
                None,
                Some(CTX),
                None,
                Some(SA_BANK),
                Some(MUTEX_TABLE),
                0x1234
            ),
            None
        );
        // Lightweight mutexes: only the free take and the owner
        // release with nobody parked are claimed. Held (recursion
        // included), contended, waited-on, copied, unstamped,
        // another count and a non-owner release keep the handler.
        let lock = fast_import(lw::LOCK_LW_MUTEX).unwrap();
        let unlock = fast_import(lw::UNLOCK_LW_MUTEX).unwrap();
        for (spec, work, count) in [
            (lock, LW_HELD, 1),
            (lock, LW_FREE, 2),
            (lock, LW_FREE + 0x40, 1),
            (unlock, LW_FREE, 1),
            (unlock, LW_HELD, 2),
        ] {
            regs[0] = work;
            regs[1] = count;
            assert_eq!(
                plan(
                    spec,
                    &regs,
                    &vfp,
                    &mem,
                    BASE,
                    None,
                    None,
                    None,
                    None,
                    Some(SA_BANK),
                    Some(MUTEX_TABLE),
                    0x1234
                ),
                None,
                "work {work:#x} count {count}"
            );
        }
        // A copy carries the original's stamp; a waited-on or
        // contended work area names parked threads only the host
        // can wake; a non-owner cannot release.
        let mut copied = mem.clone();
        let at = (LW_FREE - BASE) as usize;
        copied.copy_within(at..at + 16, at + 0x40);
        regs[0] = LW_FREE + 0x40;
        regs[1] = 1;
        assert_eq!(
            plan(
                lock,
                &regs,
                &vfp,
                &copied,
                BASE,
                None,
                None,
                None,
                None,
                Some(SA_BANK),
                Some(MUTEX_TABLE),
                0x1234
            ),
            None
        );
        for (spec, work, word, value) in [
            (lock, LW_FREE, lwwork::off::WAITERS, 1),
            (unlock, LW_HELD, lwwork::off::WAITERS, 1),
            (unlock, LW_HELD, lwwork::off::COUNT, 1 | lwwork::CONTENDED),
            (unlock, LW_HELD, lwwork::off::OWNER, 0x9999),
        ] {
            let mut parked = mem.clone();
            let at = (work + word - BASE) as usize;
            parked[at..at + 4].copy_from_slice(&value.to_le_bytes());
            regs[0] = work;
            regs[1] = 1;
            assert_eq!(
                plan(
                    spec,
                    &regs,
                    &vfp,
                    &parked,
                    BASE,
                    None,
                    None,
                    None,
                    None,
                    Some(SA_BANK),
                    Some(MUTEX_TABLE),
                    0x1234
                ),
                None,
                "work {work:#x} word {word:#x}"
            );
        }
    }

    /// The clock spellings plan to exactly their handlers' shapes:
    /// the wide forms alone write r1 (the high word), the low forms
    /// truncate, the store forms write both words through r0 and
    /// return 0 - and every one falls back uncached. The cache the
    /// engine fills from is preemptive-only, because `LibcClock`
    /// reads a different clock in the run-to-completion host.
    #[test]
    fn clock_forms_plan_exactly_and_fall_back_uncached() {
        let (regs, vfp, mem) = seeded();
        let lo = CLOCK_US as u32;
        let hi = (CLOCK_US >> 32) as u32;
        assert_ne!(hi, 0, "the fixture must exercise the high word");
        for (nid, writes, ret, ret_hi) in [
            (lk::GET_PROCESS_TIME, [(CTX, lo), (CTX + 4, hi)], 0, None),
            (
                pm::GET_PROCESS_TIME_CORE,
                [(CTX, lo), (CTX + 4, hi)],
                0,
                None,
            ),
            (lk::GET_PROCESS_TIME_WIDE, [(0, 0), (0, 0)], lo, Some(hi)),
            (
                pm::GET_PROCESS_TIME_WIDE_CORE,
                [(0, 0), (0, 0)],
                lo,
                Some(hi),
            ),
            (sy::GET_SYSTEM_TIME_WIDE, [(0, 0), (0, 0)], lo, Some(hi)),
            (lk::GET_PROCESS_TIME_LOW, [(0, 0), (0, 0)], lo, None),
            (pm::GET_PROCESS_TIME_LOW_CORE, [(0, 0), (0, 0)], lo, None),
            (pm::LIBC_CLOCK, [(0, 0), (0, 0)], lo, None),
        ] {
            let spec = fast_import(nid).expect("clock spelling is fast");
            let planned = plan(
                spec,
                &regs,
                &vfp,
                &mem,
                BASE,
                None,
                None,
                None,
                Some(CLOCK_US),
                Some(SA_BANK),
                Some(MUTEX_TABLE),
                0x1234,
            )
            .expect("cached clock plans");
            let want_writes = if writes[0].0 == 0 { 0 } else { 2 };
            assert_eq!(planned.write_count, want_writes, "NID {nid:#010x}");
            assert_eq!(
                &planned.writes[..planned.write_count],
                &writes[..want_writes],
                "NID {nid:#010x}"
            );
            assert_eq!(planned.ret, ret, "NID {nid:#010x}");
            assert_eq!(planned.ret_hi, ret_hi, "NID {nid:#010x}");
            assert_eq!(
                plan(
                    spec,
                    &regs,
                    &vfp,
                    &mem,
                    BASE,
                    None,
                    None,
                    None,
                    None,
                    Some(SA_BANK),
                    Some(MUTEX_TABLE),
                    0x1234
                ),
                None,
                "uncached clock falls back, NID {nid:#010x}"
            );
        }
        // The fill source: nothing to cache without the preemptive
        // scheduler, the virtual clock itself with it.
        let mut st = VitaState::new(
            BASE,
            MEM_LEN as u32,
            Box::new(DeterministicWorld::default()),
        );
        st.advance_time_to(CLOCK_US);
        assert_eq!(st.fast_clock_us(), None);
        st.set_preemptive(true);
        assert_eq!(st.fast_clock_us(), Some(CLOCK_US));
    }

    /// Vcount and the RTC tick family are pure functions of the
    /// same cached clock; resolution is the constant both hosts
    /// answer. A null RTC out-pointer stores nothing.
    #[test]
    fn vcount_and_rtc_forms_plan_exactly() {
        use crate::nid::{display as dn, services as sv};
        let (mut regs, vfp, mem) = seeded();
        let tick = crate::vita::services::rtc::RTC_UNIX_EPOCH_TICKS
            .wrapping_add(crate::host_calls::GUEST_WALL_EPOCH_US.wrapping_add(CLOCK_US));
        let lo = tick as u32;
        let hi = (tick >> 32) as u32;
        for (nid, writes, ret, ret_hi, cached) in [
            (
                dn::GET_VCOUNT,
                [(0, 0), (0, 0)],
                (CLOCK_US / crate::vita::display::VBLANK_US) as u32,
                None,
                true,
            ),
            (
                sv::RTC_GET_CURRENT_TICK,
                [(CTX, lo), (CTX + 4, hi)],
                0,
                None,
                true,
            ),
            (
                sv::RTC_GET_CURRENT_TICK_UNDERSCORE,
                [(CTX, lo), (CTX + 4, hi)],
                0,
                None,
                true,
            ),
            (
                sv::RTC_GET_CURRENT_NETWORK_TICK,
                [(CTX, lo), (CTX + 4, hi)],
                0,
                None,
                true,
            ),
            (
                sv::RTC_GET_CURRENT_NETWORK_TICK_UNDERSCORE,
                [(CTX, lo), (CTX + 4, hi)],
                0,
                None,
                true,
            ),
            (
                sv::RTC_GET_ACCUMULATIVE_TIME,
                [(0, 0), (0, 0)],
                lo,
                Some(hi),
                true,
            ),
            (
                sv::RTC_GET_TICK_RESOLUTION,
                [(0, 0), (0, 0)],
                1_000_000,
                None,
                false,
            ),
        ] {
            let spec = fast_import(nid).expect("clock-family spelling is fast");
            let planned = plan(
                spec,
                &regs,
                &vfp,
                &mem,
                BASE,
                None,
                None,
                None,
                Some(CLOCK_US),
                Some(SA_BANK),
                Some(MUTEX_TABLE),
                0x1234,
            )
            .expect("cached clock plans");
            let want_writes = if writes[0].0 == 0 { 0 } else { 2 };
            assert_eq!(planned.write_count, want_writes, "NID {nid:#010x}");
            assert_eq!(
                &planned.writes[..planned.write_count],
                &writes[..want_writes],
                "NID {nid:#010x}"
            );
            assert_eq!(planned.ret, ret, "NID {nid:#010x}");
            assert_eq!(planned.ret_hi, ret_hi, "NID {nid:#010x}");
            assert_eq!(
                plan(
                    spec,
                    &regs,
                    &vfp,
                    &mem,
                    BASE,
                    None,
                    None,
                    None,
                    None,
                    Some(SA_BANK),
                    Some(MUTEX_TABLE),
                    0x1234
                )
                .is_some(),
                !cached,
                "uncached gate, NID {nid:#010x}"
            );
        }
        regs[0] = 0;
        for nid in [
            sv::RTC_GET_CURRENT_TICK,
            sv::RTC_GET_CURRENT_TICK_UNDERSCORE,
            sv::RTC_GET_CURRENT_NETWORK_TICK,
            sv::RTC_GET_CURRENT_NETWORK_TICK_UNDERSCORE,
        ] {
            let planned = plan(
                fast_import(nid).expect("RTC store is fast"),
                &regs,
                &vfp,
                &mem,
                BASE,
                None,
                None,
                None,
                Some(CLOCK_US),
                Some(SA_BANK),
                Some(MUTEX_TABLE),
                0x1234,
            )
            .expect("null RTC pointer still plans");
            assert_eq!(planned.write_count, 0, "NID {nid:#010x}");
            assert_eq!(planned.ret, 0, "NID {nid:#010x}");
            assert_eq!(planned.ret_hi, None, "NID {nid:#010x}");
        }
    }

    /// A context at the very edge of guest memory: the handler drops
    /// the stores that fall outside and lands the rest, and the plan
    /// applied under the same bounds rule agrees word for word. A
    /// context below the base drops everything.
    #[test]
    fn edge_of_memory_contexts_match() {
        for context in [BASE + MEM_LEN as u32 - 8, BASE - 0x100, u32::MAX - 3] {
            for &(nid, spec) in FAST_IMPORTS {
                // A reserve at the edge reads its bound program
                // and ring outside memory and falls back whole,
                // and a precomputed bind at the edge names a
                // context whose destination ranges fall outside;
                // those gates are `gated_forms_fall_back`'s and
                // `bulk_copy_gates_fall_back`'s.
                if matches!(
                    spec,
                    FastImport::ThreadId
                        | FastImport::TlsAddr
                        | FastImport::ReserveUniform { .. }
                        | FastImport::LwMutex { .. }
                        | FastImport::KernelMutex { .. }
                        | FastImport::PrecomputedState { .. }
                ) {
                    continue;
                }
                let (mut regs_a, mut vfp_a, mut mem_a) = seeded();
                let (mut regs_b, mut vfp_b, mut mem_b) = seeded();
                regs_a[0] = context;
                regs_b[0] = context;
                if matches!(spec, FastImport::ScalarZeroOnly { .. }) {
                    regs_a[1] = 0;
                    regs_b[1] = 0;
                }
                seed_phase_b(&mut regs_a, &mut mem_a, spec);
                seed_phase_b(&mut regs_b, &mut mem_b, spec);
                host_path(nid, &mut regs_a, &mut vfp_a, &mut mem_a);
                fast_path(spec, &mut regs_b, &mut vfp_b, &mut mem_b);
                assert_mem_eq(
                    &mem_a,
                    &mem_b,
                    &format!("memory differs for NID {nid:#010x} ctx {context:#x}"),
                );
                assert_eq!(
                    regs_a, regs_b,
                    "registers differ for NID {nid:#010x} ctx {context:#x}"
                );
            }
        }
    }

    /// The bulk-copy fallback gates, each whole: the plan is
    /// `None`, so the handler (and its reports) runs instead.
    #[test]
    fn bulk_copy_gates_fall_back() {
        let (regs0, vfp, mem0) = seeded();
        let plan_bulk = |spec: FastImport,
                         regs: &[u32; REG_COUNT],
                         mem: &[u8],
                         gxm: Option<u32>,
                         sa: Option<u32>,
                         watch: bool| {
            plan_gated(
                spec,
                regs,
                &vfp,
                mem,
                BASE,
                None,
                None,
                gxm,
                None,
                sa,
                Some(MUTEX_TABLE),
                watch,
                0x1234,
            )
        };
        let put = |mem: &mut [u8], addr: u32, value: u32| {
            let at = (addr - BASE) as usize;
            mem[at..at + 4].copy_from_slice(&value.to_le_bytes());
        };
        // The seeded shapes plan; each gate below breaks one.
        let uniform = fast_import(g::SET_UNIFORM_DATA_F).unwrap();
        let mut regs = regs0;
        let mut mem = mem0.clone();
        seed_phase_b(&mut regs, &mut mem, uniform);
        assert!(plan_bulk(uniform, &regs, &mem, Some(CTX), Some(SA_BANK), false).is_some());
        // The uniform watch armed.
        assert_eq!(
            plan_bulk(uniform, &regs, &mem, Some(CTX), Some(SA_BANK), true),
            None
        );
        // No SA bank cached, or cached as unplaced.
        for sa in [None, Some(0), Some(BASE + MEM_LEN as u32 - 2)] {
            assert_eq!(
                plan_bulk(uniform, &regs, &mem, Some(CTX), sa, false),
                None,
                "sa {sa:?}"
            );
        }
        // A count over the bound.
        let mut over = regs;
        over[3] = MAX_UNIFORM_COMPONENTS + 1;
        assert_eq!(
            plan_bulk(uniform, &over, &mem, Some(CTX), Some(SA_BANK), false),
            None
        );
        // An F16 parameter: type nibble 1 in the packed word.
        let mut half = mem.clone();
        put(&mut half, PARAM + 4, 1 << 4);
        assert_eq!(
            plan_bulk(uniform, &regs, &half, Some(CTX), Some(SA_BANK), false),
            None
        );
        // Ranges not wholly inside guest memory: the parameter
        // record, the source run, the destination run.
        let mut bad_param = regs;
        bad_param[1] = BASE + MEM_LEN as u32 - 8;
        assert_eq!(
            plan_bulk(uniform, &bad_param, &mem, Some(CTX), Some(SA_BANK), false),
            None
        );
        let mut bad_source = mem.clone();
        put(&mut bad_source, STACK, BASE + MEM_LEN as u32 - 8);
        assert_eq!(
            plan_bulk(uniform, &regs, &bad_source, Some(CTX), Some(SA_BANK), false),
            None
        );
        let mut bad_dest = regs;
        bad_dest[0] = BASE + MEM_LEN as u32 - 8;
        assert_eq!(
            plan_bulk(uniform, &bad_dest, &mem, Some(CTX), Some(SA_BANK), false),
            None
        );
        // The SA run overlapping the source or the destination
        // run: the bank copy runs first, so those keep the
        // handler's snapshot. The run starts at register 6.
        let mut sa_source = mem.clone();
        put(&mut sa_source, STACK, SA_BANK + 4 + 6 * 4);
        assert_eq!(
            plan_bulk(uniform, &regs, &sa_source, Some(CTX), Some(SA_BANK), false),
            None
        );
        let mut sa_dest = regs;
        sa_dest[0] = SA_BANK + 4;
        assert_eq!(
            plan_bulk(uniform, &sa_dest, &mem, Some(CTX), Some(SA_BANK), false),
            None
        );

        for (nid, state) in [
            (g::SET_PRECOMPUTED_VERTEX_STATE, VSTATE),
            (g::SET_PRECOMPUTED_FRAGMENT_STATE, FSTATE),
        ] {
            let spec = fast_import(nid).unwrap();
            let mut regs = regs0;
            let mut mem = mem0.clone();
            seed_phase_b(&mut regs, &mut mem, spec);
            assert!(plan_bulk(spec, &regs, &mem, Some(CTX), Some(SA_BANK), false).is_some());
            // Deferred / non-adopted / no adopted context.
            for gxm in [None, Some(0), Some(CTX + 0x1000)] {
                assert_eq!(
                    plan_bulk(spec, &regs, &mem, gxm, Some(SA_BANK), false),
                    None,
                    "NID {nid:#010x} gxm {gxm:?}"
                );
            }
            let mut deferred = regs;
            deferred[0] = CTX + 0x1000;
            assert_eq!(
                plan_bulk(spec, &deferred, &mem, Some(CTX), Some(SA_BANK), false),
                None,
                "NID {nid:#010x} naming a deferred context"
            );
            // An uninitialised state, the wrong stage's magic, a
            // null state and a state outside guest memory.
            let mut uninit = mem.clone();
            put(&mut uninit, state + gxmstate::off::MAGIC, 0);
            assert_eq!(
                plan_bulk(spec, &regs, &uninit, Some(CTX), Some(SA_BANK), false),
                None
            );
            let mut wrong = mem.clone();
            put(
                &mut wrong,
                state + gxmstate::off::MAGIC,
                if state == VSTATE {
                    gxmstate::MAGIC_FRAGMENT
                } else {
                    gxmstate::MAGIC_VERTEX
                },
            );
            assert_eq!(
                plan_bulk(spec, &regs, &wrong, Some(CTX), Some(SA_BANK), false),
                None
            );
            for bad_state in [0, BASE + MEM_LEN as u32 - 8] {
                let mut bad = regs;
                bad[1] = bad_state;
                assert_eq!(
                    plan_bulk(spec, &bad, &mem, Some(CTX), Some(SA_BANK), false),
                    None,
                    "NID {nid:#010x} state {bad_state:#x}"
                );
            }
            // An arrays block not wholly inside guest memory.
            let mut bad_block = mem.clone();
            put(
                &mut bad_block,
                state + gxmstate::off::BLOCK,
                BASE + MEM_LEN as u32 - 8,
            );
            assert_eq!(
                plan_bulk(spec, &regs, &bad_block, Some(CTX), Some(SA_BANK), false),
                None
            );
            // A context whose destination ranges fall outside.
            let mut edge = regs;
            edge[0] = BASE + MEM_LEN as u32 - 0x100;
            assert_eq!(
                plan_bulk(spec, &edge, &mem, Some(edge[0]), Some(SA_BANK), false),
                None,
                "NID {nid:#010x} at the edge"
            );
        }
        // A fragment state struct inside a destination range:
        // the handler reads its record after its copies land.
        let spec = fast_import(g::SET_PRECOMPUTED_FRAGMENT_STATE).unwrap();
        let mut regs = regs0;
        let mut mem = mem0.clone();
        seed_phase_b(&mut regs, &mut mem, spec);
        let inside = CTX + off::TEXTURES;
        put(
            &mut mem,
            inside + gxmstate::off::MAGIC,
            gxmstate::MAGIC_FRAGMENT,
        );
        put(&mut mem, inside + gxmstate::off::BLOCK, FBLOCK);
        regs[1] = inside;
        assert_eq!(
            plan_bulk(spec, &regs, &mem, Some(CTX), Some(SA_BANK), false),
            None
        );
    }

    /// Overlap snapshots before writing, byte for byte against
    /// the handler: a uniform source shifted over its
    /// destination, and each precomputed block aliased over the
    /// context array it lands on.
    #[test]
    fn bulk_copy_overlap_matches_handler() {
        let put = |mem: &mut [u8], addr: u32, value: u32| {
            let at = (addr - BASE) as usize;
            mem[at..at + 4].copy_from_slice(&value.to_le_bytes());
        };
        // Uniform: the destination run starts 8 bytes into the
        // source run (register 6, so the buffer is 24 bytes
        // below the run).
        {
            let (mut regs_a, mut vfp_a, mut mem_a) = seeded();
            let (mut regs_b, mut vfp_b, mut mem_b) = seeded();
            let spec = fast_import(g::SET_UNIFORM_DATA_F).unwrap();
            seed_phase_b(&mut regs_a, &mut mem_a, spec);
            seed_phase_b(&mut regs_b, &mut mem_b, spec);
            regs_a[0] = SOURCE + 8 - 24;
            regs_b[0] = SOURCE + 8 - 24;
            host_path(g::SET_UNIFORM_DATA_F, &mut regs_a, &mut vfp_a, &mut mem_a);
            fast_path(spec, &mut regs_b, &mut vfp_b, &mut mem_b);
            assert_mem_eq(&mem_a, &mem_b, "uniform overlap");
            assert_eq!(regs_a, regs_b);
        }
        // Fragment: the block one slot below the context array,
        // so source slot 1 is destination slot 0.
        {
            let (mut regs_a, mut vfp_a, mut mem_a) = seeded();
            let (mut regs_b, mut vfp_b, mut mem_b) = seeded();
            let spec = fast_import(g::SET_PRECOMPUTED_FRAGMENT_STATE).unwrap();
            seed_phase_b(&mut regs_a, &mut mem_a, spec);
            seed_phase_b(&mut regs_b, &mut mem_b, spec);
            let alias = CTX + off::TEXTURES - gxmctx::TEXTURE_STRIDE;
            for mem in [&mut mem_a, &mut mem_b] {
                put(mem, FSTATE + gxmstate::off::BLOCK, alias);
                for (slot, addr) in [(0u32, 0xaaaa_0000u32), (1, 0xbbbb_0000), (2, 0xcccc_0000)] {
                    for k in 0..6u32 {
                        put(mem, alias + slot * gxmctx::TEXTURE_STRIDE + k * 4, addr + k);
                    }
                }
            }
            host_path(
                g::SET_PRECOMPUTED_FRAGMENT_STATE,
                &mut regs_a,
                &mut vfp_a,
                &mut mem_a,
            );
            fast_path(spec, &mut regs_b, &mut vfp_b, &mut mem_b);
            assert_mem_eq(&mem_a, &mem_b, "fragment alias");
            assert_eq!(regs_a, regs_b);
        }
        // Vertex: the block one word below the context table,
        // so the table source, the texture source and both
        // destinations all overlap.
        {
            let (mut regs_a, mut vfp_a, mut mem_a) = seeded();
            let (mut regs_b, mut vfp_b, mut mem_b) = seeded();
            let spec = fast_import(g::SET_PRECOMPUTED_VERTEX_STATE).unwrap();
            seed_phase_b(&mut regs_a, &mut mem_a, spec);
            seed_phase_b(&mut regs_b, &mut mem_b, spec);
            let alias = CTX + off::VERTEX_UNIFORM_BUFFERS - 4;
            for mem in [&mut mem_a, &mut mem_b] {
                put(mem, VSTATE + gxmstate::off::BLOCK, alias);
                for i in 0..14u32 {
                    put(mem, alias + i * 4, 0x9a00_0000 + i);
                }
                let array = alias + gxmstate::VERTEX_BLOCK_TEXTURES;
                for (slot, addr) in [(0u32, 0xdddd_0000u32), (1, 0xeeee_0000)] {
                    for k in 0..6u32 {
                        put(mem, array + slot * gxmctx::TEXTURE_STRIDE + k * 4, addr + k);
                    }
                }
            }
            host_path(
                g::SET_PRECOMPUTED_VERTEX_STATE,
                &mut regs_a,
                &mut vfp_a,
                &mut mem_a,
            );
            fast_path(spec, &mut regs_b, &mut vfp_b, &mut mem_b);
            assert_mem_eq(&mem_a, &mem_b, "vertex alias");
            assert_eq!(regs_a, regs_b);
        }
    }

    /// Old against new, 1M calls each: the real dispatch
    /// wrapper and handler against plan-plus-apply. The
    /// engine's SVC exit, host lock and stamp are in neither
    /// arm, so this prices the wrapper-plus-handler work the
    /// fast form removes, not the whole crossing. Run in
    /// release:
    /// `cargo test --release -p vitars-core --lib bulk_copy_bench -- --ignored --nocapture`
    #[test]
    #[ignore = "bench"]
    fn bulk_copy_bench() {
        const ITERS: u32 = 1_000_000;
        for (name, nid, count) in [
            ("uniform16", g::SET_UNIFORM_DATA_F, 16),
            ("uniform64", g::SET_UNIFORM_DATA_F, 64),
            (
                "precomputed-vertex-2slots",
                g::SET_PRECOMPUTED_VERTEX_STATE,
                0,
            ),
            (
                "precomputed-fragment-2slots",
                g::SET_PRECOMPUTED_FRAGMENT_STATE,
                0,
            ),
            ("texture-get-lod-bias", g::TEXTURE_GET_LOD_BIAS, 0),
            ("texture-set-u-addr-mode", g::TEXTURE_SET_U_ADDR_MODE, 0),
            ("texture-set-lod-min", g::TEXTURE_SET_LOD_MIN, 0),
            ("lwcond-signal-no-waiters", lw::SIGNAL_LW_COND, 0),
        ] {
            let spec = fast_import(nid).unwrap();
            let (mut regs, mut vfp, mut mem) = seeded();
            seed_phase_b(&mut regs, &mut mem, spec);
            if count > 0 {
                regs[3] = count;
            }
            // Old: the dispatch wrapper and handler, on one
            // retained environment.
            let mut env = crate::VitaEnv::new(
                vec![(crate::nid::lib::SCE_GXM, nid)],
                BASE,
                0x80_0000,
                Box::new(DeterministicWorld::default()),
            );
            env.state.set_preemptive(true);
            env.state.set_current(0x1234);
            env.state.adopt_gxm_context(CTX);
            env.state.set_alloc_base(SA_BANK);
            if nid == lw::SIGNAL_LW_COND {
                // The cond fixture known to the host, as a create
                // leaves it; nobody parked on it.
                env.state.lwcond_bind_mutex(COND, LW_FREE);
            }
            let mut old_call = |regs: &mut [u32; REG_COUNT], mem: &mut [u8]| {
                use crate::ImportDispatch as _;
                let mut slice = SliceMemory(mem);
                env.dispatch(0, regs, &mut vfp, &mut slice, BASE);
            };
            for _ in 0..10_000 {
                let mut r = regs;
                old_call(&mut r, &mut mem);
            }
            let start = std::time::Instant::now();
            for _ in 0..ITERS {
                let mut r = regs;
                old_call(&mut r, &mut mem);
                std::hint::black_box(r[0]);
            }
            let old_ns = start.elapsed().as_nanos() / u128::from(ITERS);
            // New: plan plus apply, the dispatcher's work minus
            // its stamp.
            let new_call = |regs: &[u32; REG_COUNT], mem: &mut [u8]| {
                let plan = plan(
                    spec,
                    regs,
                    &vfp,
                    mem,
                    BASE,
                    None,
                    None,
                    Some(CTX),
                    None,
                    Some(SA_BANK),
                    Some(MUTEX_TABLE),
                    0x1234,
                )
                .expect("bench shape plans");
                apply(&plan, mem, BASE, &mut |_, _| {}).expect("bench plan executes")
            };
            for _ in 0..10_000 {
                std::hint::black_box(new_call(&regs, &mut mem));
            }
            let start = std::time::Instant::now();
            for _ in 0..ITERS {
                std::hint::black_box(new_call(&regs, &mut mem));
            }
            let new_ns = start.elapsed().as_nanos() / u128::from(ITERS);
            std::hint::black_box(&mem);
            eprintln!("{name}: old {old_ns} ns/call, new {new_ns} ns/call");
        }
    }

    /// The bulk-copy forms are in the table at all: without an
    /// entry each call crosses to the host handler whole.
    #[test]
    fn bulk_copy_forms_are_fast() {
        for nid in [
            g::SET_UNIFORM_DATA_F,
            g::SET_PRECOMPUTED_VERTEX_STATE,
            g::SET_PRECOMPUTED_FRAGMENT_STATE,
        ] {
            assert!(fast_import(nid).is_some(), "NID {nid:#010x} is fast");
        }
    }

    /// Kernel-mutex forms: in the table at all, except the
    /// callback-processing spellings, which keep the host.
    #[test]
    fn kernel_mutex_forms_are_fast() {
        for nid in [
            sy::LOCK_MUTEX,
            sy::LOCK_MUTEX_UNDERSCORE,
            sy::TRY_LOCK_MUTEX,
            sy::UNLOCK_MUTEX,
        ] {
            assert!(fast_import(nid).is_some(), "NID {nid:#010x} is fast");
        }
        for nid in [sy::LOCK_MUTEX_CB, sy::LOCK_MUTEX_CB_UNDERSCORE] {
            assert!(fast_import(nid).is_none(), "NID {nid:#010x} keeps the host");
        }
    }

    /// The kernel-mutex fallback gates, each whole, and the
    /// deleted-creator shape: a creating uid deleted under its
    /// opened alias must not take through the entry that still
    /// named it, while the alias keeps working on the host.
    #[test]
    fn kernel_mutex_gates_fall_back_and_deleted_creator_is_refused() {
        let (mut regs, vfp, mut mem) = seeded();
        let planned = |regs: &[u32; REG_COUNT], mem: &[u8], table: Option<u32>, lock: bool| {
            plan(
                FastImport::KernelMutex { lock },
                regs,
                &vfp,
                mem,
                BASE,
                None,
                None,
                None,
                None,
                None,
                table,
                0x1234,
            )
        };
        let put = |mem: &mut [u8], addr: u32, value: u32| {
            let at = (addr - BASE) as usize;
            mem[at..at + 4].copy_from_slice(&value.to_le_bytes());
        };
        // The seeded shapes plan.
        regs[0] = KM_FREE;
        regs[1] = 1;
        assert!(planned(&regs, &mem, Some(MUTEX_TABLE), true).is_some());
        regs[0] = KM_HELD;
        assert!(planned(&regs, &mem, Some(MUTEX_TABLE), false).is_some());
        // No table cached, or cached as unplaced.
        for table in [None, Some(0)] {
            assert_eq!(planned(&regs, &mem, table, false), None, "table {table:?}");
        }
        // Any count but one.
        for count in [0, 2, u32::MAX] {
            regs[1] = count;
            assert_eq!(
                planned(&regs, &mem, Some(MUTEX_TABLE), false),
                None,
                "count {count}"
            );
        }
        regs[1] = 1;
        // Recursion: the owner re-locking keeps the handler,
        // whose non-recursive refusal needs the creation attr.
        assert_eq!(planned(&regs, &mem, Some(MUTEX_TABLE), true), None);
        // An unknown uid, and an opened alias's shape: no entry
        // names either.
        regs[0] = KM_FREE + 0x40;
        assert_eq!(planned(&regs, &mem, Some(MUTEX_TABLE), true), None);
        // Somebody parked: the host owns the wake.
        regs[0] = KM_HELD;
        let entry = kmutex::entry_addr(MUTEX_TABLE, KM_HELD as i32);
        put(&mut mem, entry + kmutex::off::WAITERS, 1);
        assert_eq!(planned(&regs, &mem, Some(MUTEX_TABLE), false), None);
        put(&mut mem, entry + kmutex::off::WAITERS, 0);
        // Another thread's mutex: neither take nor release.
        put(&mut mem, entry + kmutex::off::OWNER, 0x9999);
        assert_eq!(planned(&regs, &mem, Some(MUTEX_TABLE), true), None);
        assert_eq!(planned(&regs, &mem, Some(MUTEX_TABLE), false), None);
        // A free mutex cannot be released.
        regs[0] = KM_FREE;
        assert_eq!(planned(&regs, &mem, Some(MUTEX_TABLE), false), None);

        // The deleted creator: openable mutex, opened alias,
        // creator deleted while the alias holds it. The entry
        // is evacuated, the dead uid plans to nothing, and the
        // alias still releases and re-takes on the host with
        // its depth intact.
        let (mut regs, mut vfp, mut mem) = seeded();
        let mut st = VitaState::new(BASE, 0x80_0000, Box::new(DeterministicWorld::default()));
        st.set_preemptive(true);
        st.set_current(0x1234);
        st.set_mutex_table(MUTEX_TABLE);
        let (uid, alias) = {
            let mut slice = SliceMemory(&mut mem);
            let mut ctx = crate::host_calls::GuestCtx::new(&mut regs, &mut vfp, &mut slice, BASE);
            let uid = st.create_mutex(&mut ctx, "shared", 0x80, 0);
            let alias = st.open_mutex("shared").expect("openable mutex");
            assert!(st.mutex_lock(&mut ctx, alias), "alias takes it");
            assert!(st.delete_mutex(&mut ctx, uid), "creator deleted");
            (uid, alias)
        };
        regs[0] = uid as u32;
        regs[1] = 1;
        assert_eq!(
            planned(&regs, &mem, Some(MUTEX_TABLE), true),
            None,
            "the dead creating uid does not take"
        );
        assert_eq!(
            planned(&regs, &mem, Some(MUTEX_TABLE), false),
            None,
            "the dead creating uid does not release"
        );
        let mut slice = SliceMemory(&mut mem);
        let mut ctx = crate::host_calls::GuestCtx::new(&mut regs, &mut vfp, &mut slice, BASE);
        assert_eq!(
            st.mutex_info(&ctx, alias).map(|info| (info.3, info.4)),
            Some((1, 0x1234)),
            "depth and owner survive the evacuation"
        );
        assert!(st.mutex_unlock(&mut ctx, alias).is_ok(), "alias releases");
        assert!(st.mutex_lock(&mut ctx, alias), "alias re-takes");
        assert!(!st.mutex_exists(uid), "the dead uid names nothing");
    }

    /// Old against new for a kernel-mutex lock/unlock pair, 1M
    /// pairs each: the dispatch wrapper and handlers against
    /// plan-plus-apply twice. As `bulk_copy_bench`, the engine's
    /// SVC exit, host lock and stamp are in neither arm. Run in
    /// release:
    /// `cargo test --release -p vitars-core --lib kernel_mutex_bench -- --ignored --nocapture`
    #[test]
    #[ignore = "bench"]
    fn kernel_mutex_bench() {
        const ITERS: u32 = 1_000_000;
        let (mut regs, mut vfp, mut mem) = seeded();
        regs[0] = KM_FREE;
        regs[1] = 1;
        regs[2] = 0;
        let mut env = crate::VitaEnv::new(
            vec![
                (crate::nid::lib::SCE_THREADMGR, sy::LOCK_MUTEX),
                (crate::nid::lib::SCE_THREADMGR, sy::UNLOCK_MUTEX),
            ],
            BASE,
            0x80_0000,
            Box::new(DeterministicWorld::default()),
        );
        env.state.set_preemptive(true);
        env.state.set_current(0x1234);
        env.state.set_mutex_table(MUTEX_TABLE);
        {
            let mut slice = SliceMemory(&mut mem);
            let mut ctx = crate::host_calls::GuestCtx::new(&mut regs, &mut vfp, &mut slice, BASE);
            assert_eq!(
                env.state.create_mutex(&mut ctx, "bench", 0, 0),
                KM_FREE as i32
            );
        }
        let mut old_pair = |regs: &mut [u32; REG_COUNT], mem: &mut [u8]| {
            use crate::ImportDispatch as _;
            for index in [0, 1] {
                regs[0] = KM_FREE;
                regs[1] = 1;
                regs[2] = 0;
                let mut slice = SliceMemory(mem);
                env.dispatch(index, regs, &mut vfp, &mut slice, BASE);
                std::hint::black_box(regs[0]);
            }
        };
        for _ in 0..10_000 {
            let mut r = regs;
            old_pair(&mut r, &mut mem);
        }
        let start = std::time::Instant::now();
        for _ in 0..ITERS {
            let mut r = regs;
            old_pair(&mut r, &mut mem);
        }
        let old_ns = start.elapsed().as_nanos() / u128::from(ITERS);
        let new_pair = |regs: &[u32; REG_COUNT], mem: &mut [u8]| {
            for lock in [true, false] {
                let plan = plan(
                    FastImport::KernelMutex { lock },
                    regs,
                    &vfp,
                    mem,
                    BASE,
                    None,
                    None,
                    None,
                    None,
                    None,
                    Some(MUTEX_TABLE),
                    0x1234,
                )
                .expect("bench shape plans");
                std::hint::black_box(
                    apply(&plan, mem, BASE, &mut |_, _| {}).expect("bench plan executes"),
                );
            }
        };
        for _ in 0..10_000 {
            new_pair(&regs, &mut mem);
        }
        let start = std::time::Instant::now();
        for _ in 0..ITERS {
            new_pair(&regs, &mut mem);
        }
        let new_ns = start.elapsed().as_nanos() / u128::from(ITERS);
        std::hint::black_box(&mem);
        eprintln!("kernel-mutex-pair: old {old_ns} ns/pair, new {new_ns} ns/pair");
    }

    /// Texture field forms: in the table, and byte-identical to
    /// their handlers over a linear, a power-of-two and a strided
    /// texture, error arguments, a null and an out-of-range
    /// texture pointer.
    #[test]
    fn texture_field_forms_are_fast_and_match_handlers() {
        // Linear 256x128, lod bias 40, mip field 5, lod-min 9.
        let linear: [u32; 4] = [
            (2 << 3)
                | (1 << 6)
                | (1 << 9)
                | (2 << 10)
                | (3 << 12)
                | (5 << 17)
                | (40 << 21)
                | (1 << 27),
            (3 << 29) | (255 << 12) | 127,
            0x1234_5678 | 2,
            (1 << 26) | (1 << 31),
        ];
        // Swizzled 256x128 (log2 sizes), no data.
        let swizzled: [u32; 4] = [linear[0], (8 << 16) | 7, 0, 1 << 31];
        // Strided, stride 1024 packed over the sampler fields.
        let strided: [u32; 4] = [
            (1 << 9) | (3 << 10) | (2 << 12) | (15 << 17) | (1 << 21),
            (6 << 29) | (255 << 12) | 127,
            0x1234_5678 | 3,
            3 << 26,
        ];
        // Independent getter answers over the linear words.
        for (nid, want) in [
            (g::TEXTURE_GET_DATA, 0x1234_5678),
            (g::TEXTURE_GET_WIDTH, 256),
            (g::TEXTURE_GET_HEIGHT, 128),
            (g::TEXTURE_GET_TYPE, 0x6000_0000),
            (g::TEXTURE_GET_STRIDE, 0),
            (g::TEXTURE_GET_MIPMAP_COUNT, 6),
            (g::TEXTURE_GET_MIPMAP_COUNT_UNSAFE, 6),
            (g::TEXTURE_GET_LOD_BIAS, 40),
            (g::TEXTURE_GET_U_ADDR_MODE, 1),
            (g::TEXTURE_GET_U_ADDR_MODE_SAFE, 1),
            (g::TEXTURE_GET_V_ADDR_MODE, 2),
            (g::TEXTURE_GET_V_ADDR_MODE_SAFE, 2),
            (g::TEXTURE_GET_MIP_FILTER, 0x200),
            (g::TEXTURE_GET_MIN_FILTER, 2),
            (g::TEXTURE_GET_MAG_FILTER, 3),
            (g::TEXTURE_GET_GAMMA_MODE, 0x0800_0000),
            (g::TEXTURE_GET_NORMALIZE_MODE, 0x8000_0000),
            (g::TEXTURE_GET_LOD_MIN, 9),
            (g::TEXTURE_VALIDATE, 0),
        ] {
            let spec = fast_import(nid).expect("texture field form is fast");
            let (mut regs, _vfp, mut mem) = seeded();
            regs[0] = TEXTURE;
            for (i, w) in linear.iter().enumerate() {
                let at = (TEXTURE - BASE) as usize + i * 4;
                mem[at..at + 4].copy_from_slice(&w.to_le_bytes());
            }
            let planned = plan(
                spec,
                &regs,
                &[0; VFP_ARG_COUNT],
                &mem,
                BASE,
                None,
                None,
                None,
                None,
                None,
                Some(MUTEX_TABLE),
                0x1234,
            )
            .expect("getter plans");
            assert_eq!(planned.ret, want, "NID {nid:#010x}");
            assert_eq!(planned.write_count, 0, "NID {nid:#010x}");
        }
        // Every spelling, both paths, over each shape and the
        // error arguments its handler refuses.
        let calls: &[(u32, u32)] = &[
            (g::TEXTURE_GET_DATA, 0),
            (g::TEXTURE_SET_DATA, 0x2345_678b),
            (g::TEXTURE_GET_WIDTH, 0),
            (g::TEXTURE_GET_HEIGHT, 0),
            (g::TEXTURE_SET_WIDTH, 100),
            (g::TEXTURE_SET_WIDTH_INTERNAL, 512),
            (g::TEXTURE_SET_HEIGHT, 0),
            (g::TEXTURE_SET_HEIGHT_INTERNAL, 4097),
            (g::TEXTURE_GET_TYPE, 0),
            (g::TEXTURE_GET_STRIDE, 0),
            (g::TEXTURE_SET_STRIDE, 2048),
            (g::TEXTURE_SET_STRIDE, 6),
            (g::TEXTURE_SET_STRIDE, 131_076),
            (g::TEXTURE_GET_MIPMAP_COUNT, 0),
            (g::TEXTURE_GET_MIPMAP_COUNT_UNSAFE, 0),
            (g::TEXTURE_SET_MIPMAP_COUNT, 13),
            (g::TEXTURE_SET_MIPMAP_COUNT, 14),
            (g::TEXTURE_GET_LOD_BIAS, 0),
            (g::TEXTURE_SET_LOD_BIAS, 63),
            (g::TEXTURE_SET_LOD_BIAS, 64),
            (g::TEXTURE_GET_U_ADDR_MODE, 0),
            (g::TEXTURE_GET_U_ADDR_MODE_SAFE, 0),
            (g::TEXTURE_SET_U_ADDR_MODE, 7),
            (g::TEXTURE_SET_U_ADDR_MODE_SAFE, 0),
            (g::TEXTURE_GET_V_ADDR_MODE, 0),
            (g::TEXTURE_GET_V_ADDR_MODE_SAFE, 0),
            (g::TEXTURE_SET_V_ADDR_MODE, 5),
            (g::TEXTURE_SET_V_ADDR_MODE_SAFE, 1),
            (g::TEXTURE_GET_MIP_FILTER, 0),
            (g::TEXTURE_SET_MIP_FILTER, 0x200),
            (g::TEXTURE_GET_MIN_FILTER, 0),
            (g::TEXTURE_SET_MIN_FILTER, 1),
            (g::TEXTURE_GET_MAG_FILTER, 0),
            (g::TEXTURE_SET_MAG_FILTER, 2),
            (g::TEXTURE_GET_GAMMA_MODE, 0),
            (g::TEXTURE_GET_NORMALIZE_MODE, 0),
            (g::TEXTURE_SET_NORMALIZE_MODE, 0x8000_0000),
            (g::TEXTURE_GET_LOD_MIN, 0),
            (g::TEXTURE_SET_LOD_MIN, 0x1d),
            (g::TEXTURE_VALIDATE, 0),
        ];
        for words in [linear, swizzled, strided] {
            for &(nid, arg) in calls {
                let spec = fast_import(nid).expect("texture field form is fast");
                let (mut regs_a, mut vfp_a, mut mem_a) = seeded();
                let (mut regs_b, mut vfp_b, mut mem_b) = seeded();
                for (regs, mem) in [(&mut regs_a, &mut mem_a), (&mut regs_b, &mut mem_b)] {
                    regs[0] = TEXTURE;
                    regs[1] = arg;
                    for (i, w) in words.iter().enumerate() {
                        let at = (TEXTURE - BASE) as usize + i * 4;
                        mem[at..at + 4].copy_from_slice(&w.to_le_bytes());
                    }
                }
                host_path(nid, &mut regs_a, &mut vfp_a, &mut mem_a);
                fast_path(spec, &mut regs_b, &mut vfp_b, &mut mem_b);
                assert_mem_eq(
                    &mem_a,
                    &mem_b,
                    &format!("memory differs for NID {nid:#010x} arg {arg:#x}"),
                );
                assert_eq!(regs_a, regs_b, "registers differ for NID {nid:#010x}");
                assert_eq!(vfp_a, vfp_b, "VFP registers differ for NID {nid:#010x}");
            }
        }
        // Null and out-of-range texture pointers keep the
        // handlers' answers: errors where they check, zero reads
        // and dropped writes where they do not.
        for texture in [0, BASE + MEM_LEN as u32] {
            for &(nid, arg) in calls {
                let spec = fast_import(nid).expect("texture field form is fast");
                let (mut regs_a, mut vfp_a, mut mem_a) = seeded();
                let (mut regs_b, mut vfp_b, mut mem_b) = seeded();
                for regs in [&mut regs_a, &mut regs_b] {
                    regs[0] = texture;
                    regs[1] = arg;
                }
                host_path(nid, &mut regs_a, &mut vfp_a, &mut mem_a);
                fast_path(spec, &mut regs_b, &mut vfp_b, &mut mem_b);
                assert_mem_eq(
                    &mem_a,
                    &mem_b,
                    &format!("memory differs for NID {nid:#010x} texture {texture:#x}"),
                );
                assert_eq!(regs_a, regs_b, "registers differ for NID {nid:#010x}");
            }
        }
        // Disabling normalize keeps the handler: its once-per-run
        // report must not be skipped.
        let (mut regs, vfp, mem) = seeded();
        regs[0] = TEXTURE;
        regs[1] = 0;
        assert_eq!(
            plan(
                fast_import(g::TEXTURE_SET_NORMALIZE_MODE).expect("normalize form is fast"),
                &regs,
                &vfp,
                &mem,
                BASE,
                None,
                None,
                None,
                None,
                None,
                Some(MUTEX_TABLE),
                0x1234
            ),
            None
        );
    }

    /// Parallel plans over one work area: every thread plans
    /// the free take, a barrier releases them together, and
    /// exactly one CAS wins - the plain word stores this
    /// replaces let every planner "take" the mutex. The
    /// losers land nothing and fall back whole. The same
    /// shape over `AddAndGet32`: lost CASes replan (the host
    /// fallback's loop, in miniature) and no increment is
    /// lost, where a plain read-modify-write dropped them.
    #[test]
    fn parallel_cas_plans_have_exactly_one_winner_and_no_lost_increments() {
        const THREADS: i32 = 8;
        let (_regs, vfp, mut mem) = seeded();
        // The atomic word starts at zero for the increment run.
        let at = (ATOMIC - BASE) as usize;
        mem[at..at + 4].copy_from_slice(&0u32.to_le_bytes());
        struct Shared(*mut u8, usize);
        // SAFETY: threads reach the bytes only through plan's
        // SeqCst loads and apply's CAS/SeqCst stores on the
        // mutex and atomic words; the buffer outlives the scope.
        unsafe impl Send for Shared {}
        unsafe impl Sync for Shared {}
        let shared = Shared(mem.as_mut_ptr(), mem.len());
        let barrier = std::sync::Barrier::new(THREADS as usize);
        let winners = std::sync::atomic::AtomicI32::new(0);
        let winner = std::sync::atomic::AtomicI32::new(0);
        std::thread::scope(|scope| {
            for i in 0..THREADS {
                let shared = &shared;
                let barrier = &barrier;
                let winners = &winners;
                let winner = &winner;
                scope.spawn(move || {
                    let thid = 0x2000 + i;
                    // SAFETY: see `Shared`.
                    let mem = unsafe { std::slice::from_raw_parts_mut(shared.0, shared.1) };
                    let mut regs = [0u32; REG_COUNT];
                    regs[0] = LW_FREE;
                    regs[1] = 1;
                    let planned = plan(
                        FastImport::LwMutex { lock: true },
                        &regs,
                        &vfp,
                        mem,
                        BASE,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        thid,
                    )
                    .expect("free mutex plans for every thread");
                    barrier.wait();
                    if apply(&planned, mem, BASE, &mut |_, _| {}).is_some() {
                        winners.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                        winner.store(thid, std::sync::atomic::Ordering::SeqCst);
                    }
                });
            }
        });
        assert_eq!(
            winners.load(std::sync::atomic::Ordering::SeqCst),
            1,
            "one winner"
        );
        let word = |addr: u32| {
            let at = (addr - BASE) as usize;
            u32::from_le_bytes(mem[at..at + 4].try_into().unwrap())
        };
        assert_eq!(word(LW_FREE + lwwork::off::COUNT), 1);
        assert_eq!(
            word(LW_FREE + lwwork::off::OWNER),
            winner.load(std::sync::atomic::Ordering::SeqCst) as u32
        );

        const EACH: u32 = 2_000;
        let barrier = std::sync::Barrier::new(THREADS as usize);
        std::thread::scope(|scope| {
            for _ in 0..THREADS {
                let shared = &shared;
                let barrier = &barrier;
                scope.spawn(move || {
                    // SAFETY: see `Shared`.
                    let mem = unsafe { std::slice::from_raw_parts_mut(shared.0, shared.1) };
                    let mut regs = [0u32; REG_COUNT];
                    regs[0] = ATOMIC;
                    regs[1] = 1;
                    barrier.wait();
                    for _ in 0..EACH {
                        loop {
                            let planned = plan(
                                FastImport::Atomic {
                                    op: AtomicOp::AddAndGet,
                                    bits: 32,
                                },
                                &regs,
                                &vfp,
                                mem,
                                BASE,
                                None,
                                None,
                                None,
                                None,
                                None,
                                None,
                                0x2000,
                            )
                            .expect("atomic plans");
                            if apply(&planned, mem, BASE, &mut |_, _| {}).is_some() {
                                break;
                            }
                        }
                    }
                });
            }
        });
        assert_eq!(word(ATOMIC), THREADS as u32 * EACH, "no lost increments");
    }

    /// A lost guard CAS lands nothing, and the kernel-mutex
    /// release's waiter recheck restores the hold for the
    /// host handoff (the Dekker pair): a waiter publishing
    /// under the release is never orphaned on a freed mutex.
    #[test]
    fn lost_cas_and_waiter_recheck_land_nothing() {
        let (mut regs, vfp, mut mem) = seeded();
        let put = |mem: &mut [u8], addr: u32, value: u32| {
            let at = (addr - BASE) as usize;
            mem[at..at + 4].copy_from_slice(&value.to_le_bytes());
        };
        // Lightweight take planned, then another holder lands.
        regs[0] = LW_FREE;
        regs[1] = 1;
        let planned = plan(
            FastImport::LwMutex { lock: true },
            &regs,
            &vfp,
            &mem,
            BASE,
            None,
            None,
            None,
            None,
            None,
            None,
            0x1234,
        )
        .expect("free plans");
        put(&mut mem, LW_FREE + lwwork::off::COUNT, 1);
        put(&mut mem, LW_FREE + lwwork::off::OWNER, 0x9999);
        let before = mem.clone();
        assert_eq!(apply(&planned, &mut mem, BASE, &mut |_, _| {}), None);
        assert_eq!(mem, before, "the loser wrote no owner");

        // Kernel release planned, then a waiter publishes.
        regs[0] = KM_HELD;
        regs[1] = 1;
        let planned = plan(
            FastImport::KernelMutex { lock: false },
            &regs,
            &vfp,
            &mem,
            BASE,
            None,
            None,
            None,
            None,
            None,
            Some(MUTEX_TABLE),
            0x1234,
        )
        .expect("held plans");
        let entry = kmutex::entry_addr(MUTEX_TABLE, KM_HELD as i32);
        put(&mut mem, entry + kmutex::off::WAITERS, 1);
        assert_eq!(apply(&planned, &mut mem, BASE, &mut |_, _| {}), None);
        let word = |mem: &[u8], addr: u32| {
            let at = (addr - BASE) as usize;
            u32::from_le_bytes(mem[at..at + 4].try_into().unwrap())
        };
        assert_eq!(word(&mem, entry + kmutex::off::COUNT), 1, "hold restored");
        assert_eq!(
            word(&mem, entry + kmutex::off::OWNER),
            0x1234,
            "owner restored"
        );
        // Nobody parked: the same release executes to the sentinel.
        put(&mut mem, entry + kmutex::off::WAITERS, 0);
        assert_eq!(apply(&planned, &mut mem, BASE, &mut |_, _| {}), Some(0));
        assert_eq!(word(&mem, entry + kmutex::off::COUNT), 0);
        assert_eq!(word(&mem, entry + kmutex::off::OWNER), kmutex::NO_OWNER);
    }

    /// The recheck restore against a barging holder landing
    /// between the release stores and the restore (the seam):
    /// a barger at depth must keep its depth and owner whole -
    /// the restore claims the count back by CAS and touches
    /// nothing when that claim loses - while a barger that
    /// took and released again leaves the sentinel, so the
    /// restore stands and the host hands the waiter over. An
    /// owner word that is neither sentinel nor releaser after
    /// the count claim undoes the claim by CAS, never a store.
    #[test]
    fn recheck_restore_never_clobbers_a_barging_holder() {
        let (mut regs, vfp, mem) = seeded();
        regs[0] = KM_HELD;
        regs[1] = 1;
        let planned = plan(
            FastImport::KernelMutex { lock: false },
            &regs,
            &vfp,
            &mem,
            BASE,
            None,
            None,
            None,
            None,
            None,
            Some(MUTEX_TABLE),
            0x1234,
        )
        .expect("held plans");
        let entry = kmutex::entry_addr(MUTEX_TABLE, KM_HELD as i32);
        let put = |mem: &mut [u8], addr: u32, value: u32| {
            let at = (addr - BASE) as usize;
            mem[at..at + 4].copy_from_slice(&value.to_le_bytes());
        };
        let word = |mem: &[u8], addr: u32| {
            let at = (addr - BASE) as usize;
            u32::from_le_bytes(mem[at..at + 4].try_into().unwrap())
        };
        // (barger count, barger owner, executed, count after, owner after)
        for (count, owner, executed, want_count, want_owner) in [
            // Barging holder at depth 3: release stands, its
            // depth and owner untouched, waiter behind it.
            (3, 0x9999, Some(0), 3, 0x9999),
            // Barger took and released: sentinel and free, the
            // restore claims both back for the host handoff.
            (0, kmutex::NO_OWNER, None, 1, 0x1234),
            // Owner word moved under a free count (a cancel
            // window): the count claim is undone, owner left.
            (0, 0x9999, Some(0), 0, 0x9999),
        ] {
            let mut mem = mem.clone();
            put(&mut mem, entry + kmutex::off::WAITERS, 1);
            let got = apply_inner(&planned, &mut mem, BASE, &mut |_, _| {}, &mut |mem| {
                put(mem, entry + kmutex::off::COUNT, count);
                put(mem, entry + kmutex::off::OWNER, owner);
            });
            assert_eq!(got, executed, "barger count {count} owner {owner:#x}");
            assert_eq!(word(&mem, entry + kmutex::off::COUNT), want_count);
            assert_eq!(word(&mem, entry + kmutex::off::OWNER), want_owner);
            assert_eq!(word(&mem, entry + kmutex::off::WAITERS), 1);
        }
    }

    /// The atomic family byte-identical to its handler over
    /// every width, narrow offsets, sign-negative fields,
    /// compare match/mismatch and `AddUnless` both ways;
    /// null, misaligned and out-of-range stores plan to
    /// nothing, so the handler's exact `Fatal` still fires.
    #[test]
    fn atomic_family_matches_handler_and_bad_stores_fall_back() {
        for &(nid, spec) in FAST_IMPORTS {
            let FastImport::Atomic { bits, .. } = spec else {
                continue;
            };
            let offsets: &[u32] = match bits {
                8 => &[0, 1, 2, 3],
                16 => &[0, 2],
                _ => &[0],
            };
            for &off in offsets {
                for (word, value, third) in [
                    (0xa5c3_807fu32, 0x0f0f_0f0fu32, 0x1234_5678u32),
                    (0x0000_007f, 0x7f, 0x55),
                    (0xffff_ff80, 0x80, 0x01),
                    (0x1234_5678, 0x78, 0x9a),
                    (0, 0, 0),
                ] {
                    let (mut regs_a, mut vfp_a, mut mem_a) = seeded();
                    let (mut regs_b, mut vfp_b, mut mem_b) = seeded();
                    for (regs, mem) in [(&mut regs_a, &mut mem_a), (&mut regs_b, &mut mem_b)] {
                        regs[0] = ATOMIC + off;
                        regs[1] = value;
                        regs[2] = third;
                        let at = (ATOMIC - BASE) as usize;
                        mem[at..at + 4].copy_from_slice(&word.to_le_bytes());
                    }
                    host_path(nid, &mut regs_a, &mut vfp_a, &mut mem_a);
                    fast_path(spec, &mut regs_b, &mut vfp_b, &mut mem_b);
                    assert_mem_eq(
                        &mem_a,
                        &mem_b,
                        &format!("memory differs for NID {nid:#010x} off {off} word {word:#x}"),
                    );
                    assert_eq!(regs_a, regs_b, "registers differ for NID {nid:#010x}");
                }
            }
            // Bad stores fall back whole.
            let (mut regs, vfp, mem) = seeded();
            for addr in [0, BASE + MEM_LEN as u32, BASE - 4] {
                regs[0] = addr;
                assert_eq!(
                    plan(
                        spec, &regs, &vfp, &mem, BASE, None, None, None, None, None, None, 0x1234
                    ),
                    None,
                    "NID {nid:#010x} addr {addr:#x} falls back"
                );
            }
            if bits > 8 {
                regs[0] = ATOMIC + 1;
                assert_eq!(
                    plan(
                        spec, &regs, &vfp, &mem, BASE, None, None, None, None, None, None, 0x1234
                    ),
                    None,
                    "NID {nid:#010x} misaligned falls back"
                );
            }
        }
    }

    /// Old against new for a lightweight-mutex pair and an
    /// atomic increment, 1M each: dispatch wrapper and
    /// handler against plan-plus-apply. As `bulk_copy_bench`.
    /// Run in release:
    /// `cargo test --release -p vitars-core --lib cas_bench -- --ignored --nocapture`
    #[test]
    #[ignore = "bench"]
    fn cas_bench() {
        const ITERS: u32 = 1_000_000;
        let (mut regs, mut vfp, mut mem) = seeded();
        // Lightweight-mutex pair.
        let mut env = crate::VitaEnv::new(
            vec![
                (crate::nid::lib::SCE_THREADMGR, lw::LOCK_LW_MUTEX),
                (crate::nid::lib::SCE_THREADMGR, lw::UNLOCK_LW_MUTEX),
            ],
            BASE,
            0x80_0000,
            Box::new(DeterministicWorld::default()),
        );
        env.state.set_preemptive(true);
        env.state.set_current(0x1234);
        {
            let mut slice = SliceMemory(&mut mem);
            let mut ctx = crate::host_calls::GuestCtx::new(&mut regs, &mut vfp, &mut slice, BASE);
            env.state.lwmutex_register(&mut ctx, LW_FREE);
        }
        let mut old_pair = |regs: &mut [u32; REG_COUNT], mem: &mut [u8]| {
            use crate::ImportDispatch as _;
            for index in [0, 1] {
                regs[0] = LW_FREE;
                regs[1] = 1;
                regs[2] = 0;
                let mut slice = SliceMemory(mem);
                env.dispatch(index, regs, &mut vfp, &mut slice, BASE);
                std::hint::black_box(regs[0]);
            }
        };
        for _ in 0..10_000 {
            let mut r = regs;
            old_pair(&mut r, &mut mem);
        }
        let start = std::time::Instant::now();
        for _ in 0..ITERS {
            let mut r = regs;
            old_pair(&mut r, &mut mem);
        }
        let old_ns = start.elapsed().as_nanos() / u128::from(ITERS);
        regs[0] = LW_FREE;
        regs[1] = 1;
        let new_pair = |regs: &[u32; REG_COUNT], mem: &mut [u8]| {
            for lock in [true, false] {
                let planned = plan(
                    FastImport::LwMutex { lock },
                    regs,
                    &vfp,
                    mem,
                    BASE,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    0x1234,
                )
                .expect("bench shape plans");
                std::hint::black_box(
                    apply(&planned, mem, BASE, &mut |_, _| {}).expect("bench executes"),
                );
            }
        };
        for _ in 0..10_000 {
            new_pair(&regs, &mut mem);
        }
        let start = std::time::Instant::now();
        for _ in 0..ITERS {
            new_pair(&regs, &mut mem);
        }
        let new_ns = start.elapsed().as_nanos() / u128::from(ITERS);
        eprintln!("lwmutex-pair: old {old_ns} ns/pair, new {new_ns} ns/pair");

        // Atomic AddAndGet32.
        let mut env = crate::VitaEnv::new(
            vec![(crate::nid::lib::SCE_THREADMGR, at::ADD_AND_GET_32)],
            BASE,
            0x80_0000,
            Box::new(DeterministicWorld::default()),
        );
        env.state.set_preemptive(true);
        env.state.set_current(0x1234);
        let mut old_call = |regs: &mut [u32; REG_COUNT], mem: &mut [u8]| {
            use crate::ImportDispatch as _;
            regs[0] = ATOMIC;
            regs[1] = 1;
            regs[2] = 0;
            let mut slice = SliceMemory(mem);
            env.dispatch(0, regs, &mut vfp, &mut slice, BASE);
            std::hint::black_box(regs[0]);
        };
        for _ in 0..10_000 {
            let mut r = regs;
            old_call(&mut r, &mut mem);
        }
        let start = std::time::Instant::now();
        for _ in 0..ITERS {
            let mut r = regs;
            old_call(&mut r, &mut mem);
        }
        let old_ns = start.elapsed().as_nanos() / u128::from(ITERS);
        regs[0] = ATOMIC;
        regs[1] = 1;
        regs[2] = 0;
        let new_call = |regs: &[u32; REG_COUNT], mem: &mut [u8]| {
            let planned = plan(
                FastImport::Atomic {
                    op: AtomicOp::AddAndGet,
                    bits: 32,
                },
                regs,
                &vfp,
                mem,
                BASE,
                None,
                None,
                None,
                None,
                None,
                None,
                0x1234,
            )
            .expect("bench shape plans");
            apply(&planned, mem, BASE, &mut |_, _| {}).expect("bench executes")
        };
        for _ in 0..10_000 {
            std::hint::black_box(new_call(&regs, &mut mem));
        }
        let start = std::time::Instant::now();
        for _ in 0..ITERS {
            std::hint::black_box(new_call(&regs, &mut mem));
        }
        let new_ns = start.elapsed().as_nanos() / u128::from(ITERS);
        std::hint::black_box(&mem);
        eprintln!("atomic-add-and-get32: old {old_ns} ns/call, new {new_ns} ns/call");
    }

    /// A lightweight-cond signal with nobody parked is a bare
    /// return; with a waiter, on a copy, or on an unknown work
    /// area it belongs to the host whole.
    #[test]
    fn lwcond_signal_plans_only_with_no_waiters() {
        for nid in [
            lw::SIGNAL_LW_COND,
            lw::SIGNAL_LW_COND_UNDERSCORE,
            lw::SIGNAL_LW_COND_ALL,
            lw::SIGNAL_LW_COND_ALL_UNDERSCORE,
            lw::SIGNAL_LW_COND_TO,
        ] {
            let spec = fast_import(nid).expect("lwcond signal form is fast");
            let (mut regs, vfp, mut mem) = seeded();
            regs[0] = COND;
            let planned = plan(
                spec, &regs, &vfp, &mem, BASE, None, None, None, None, None, None, 0x1234,
            )
                .expect("no waiters plans");
            assert_eq!(planned.ret, 0);
            assert_eq!(planned.write_count, 0);
            // A parked waiter: the host wakes it.
            let at = (COND + 4 - BASE) as usize;
            mem[at..at + 4].copy_from_slice(&1u32.to_le_bytes());
            assert_eq!(
                plan(spec, &regs, &vfp, &mem, BASE, None, None, None, None, None, None, 0x1234),
                None,
                "a waiter falls back"
            );
            // A copy carries the stamp but is not the canonical
            // work area; an unknown area has no stamp at all.
            mem[at..at + 4].copy_from_slice(&0u32.to_le_bytes());
            regs[0] = COND + 0x40;
            let at = (regs[0] - BASE) as usize;
            mem[at..at + 4].copy_from_slice(&COND.to_le_bytes());
            assert_eq!(
                plan(spec, &regs, &vfp, &mem, BASE, None, None, None, None, None, None, 0x1234),
                None,
                "a copy falls back"
            );
            regs[0] = COND + 0x80;
            let at = (regs[0] - BASE) as usize;
            mem[at..at + 8].copy_from_slice(&[0u8; 8]);
            assert_eq!(
                plan(spec, &regs, &vfp, &mem, BASE, None, None, None, None, None, None, 0x1234),
                None,
                "an unknown cond falls back for its error"
            );
        }
    }
}
