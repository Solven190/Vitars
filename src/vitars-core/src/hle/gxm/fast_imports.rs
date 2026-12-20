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
//! # Deliberately absent
//! - `sceGxmSetFragmentTexture` / `SetVertexTexture`: the binding is a
//!   by-value copy of the texture's control words plus host bookkeeping,
//!   not a store of the argument.
//! - `sceGxmSetUniformDataF`: a guest-sized copy plus the SA-bank record.
//! - `sceGxmSetVisibilityBuffer` and the back-visibility-test setters:
//!   their state lives on the host, not in the context block.
//! - The default-uniform-buffer setters and reserves: host state and
//!   ring allocation.
//! - Anything that can block, wake, flip or call back into the guest.
//!
//! The W-clamp/W-buffer ENABLE setters are present only in their
//! zero form: a nonzero enable reports once that the renderer records
//! but does not apply it, and that report must not be skipped. The
//! clamp VALUE setter has no such report at any value - it is one store
//! of the float's bit pattern - so it is ungated.

use super::gxmctx::{self, off};
use crate::nid::{gxm as g, libkernel as lk};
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
    /// cached from a host-path answer and the cache is dropped at every
    /// resume boundary and after every host-path dispatch, which are
    /// the only points where the mapping can observably change (the
    /// argument is `mirror::SLOT_THREAD_ID`'s). Uncached, it falls back.
    ThreadId,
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
];

/// The fast form of `func_nid`, if it has one.
pub fn fast_import(func_nid: u32) -> Option<FastImport> {
    FAST_IMPORTS
        .iter()
        .find(|&&(nid, _)| nid == func_nid)
        .map(|&(_, spec)| spec)
}

/// What a fast import does, before anything is written: the guest word
/// stores in handler order and the r0 return value. Planning first is
/// what lets the engine fall back whole - before any store lands - when
/// a store would touch a code page.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FastPlan {
    pub writes: [(u32, u32); 6],
    pub write_count: usize,
    pub ret: u32,
}

/// Plan `spec` against the register files and guest memory (the stack
/// arguments of a core run are read from `mem`, rebased by `base`, with
/// the handler's out-of-range-reads-zero rule). `None` is the fallback:
/// a gated value, an out-of-range index, or an uncached thread id.
pub fn plan(
    spec: FastImport,
    regs: &[u32; REG_COUNT],
    vfp: &[u32; VFP_ARG_COUNT],
    mem: &[u8],
    base: u32,
    thread_id: Option<u32>,
) -> Option<FastPlan> {
    let context = regs[0];
    let mut out = FastPlan {
        writes: [(0, 0); 6],
        write_count: 0,
        ret: 0,
    };
    let mut push = |addr: u32, value: u32| {
        out.writes[out.write_count] = (addr, value);
        out.write_count += 1;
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
    }
    Some(out)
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
        (regs, vfp, mem)
    }

    /// The real handler over the seeded state.
    fn host_path(
        func_nid: u32,
        regs: &mut [u32; REG_COUNT],
        vfp: &mut [u32; VFP_ARG_COUNT],
        mem: &mut [u8],
    ) {
        let mut st = VitaState::new(
            BASE,
            MEM_LEN as u32,
            Box::new(DeterministicWorld::default()),
        );
        // The thread the handler reports on: what the engine's cache
        // holds after a host-path answer on this thread.
        st.set_preemptive(true);
        st.set_current(0x1234);
        let mut slice = SliceMemory(mem);
        let mut ctx = crate::host_calls::GuestCtx::new(regs, vfp, &mut slice, BASE);
        crate::vita::dispatch(crate::nid::lib::SCE_GXM, func_nid, &mut ctx, &mut st);
    }

    /// The fast plan applied with the handler's store-bounds rule.
    fn fast_path(
        spec: FastImport,
        regs: &mut [u32; REG_COUNT],
        vfp: &mut [u32; VFP_ARG_COUNT],
        mem: &mut [u8],
    ) {
        let plan = plan(spec, regs, vfp, mem, BASE, Some(0x1234))
            .expect("seeded arguments take the fast path");
        for &(addr, value) in &plan.writes[..plan.write_count] {
            if let Some(off) = store_offset(addr, BASE, mem.len()) {
                mem[off..off + 4].copy_from_slice(&value.to_le_bytes());
            }
        }
        regs[0] = plan.ret;
        let _ = vfp;
    }

    /// Every table entry, both paths, identical memory and registers.
    /// The gated W enables are seeded with r1 = 3, which is their
    /// fallback form, so they are re-seeded with the zero form the
    /// table actually claims.
    #[test]
    fn every_fast_import_matches_its_handler() {
        for &(nid, spec) in FAST_IMPORTS {
            let (mut regs_a, mut vfp_a, mut mem_a) = seeded();
            let (mut regs_b, mut vfp_b, mut mem_b) = seeded();
            if matches!(spec, FastImport::ScalarZeroOnly { .. }) {
                regs_a[1] = 0;
                regs_b[1] = 0;
            }
            host_path(nid, &mut regs_a, &mut vfp_a, &mut mem_a);
            fast_path(spec, &mut regs_b, &mut vfp_b, &mut mem_b);
            assert_eq!(mem_a, mem_b, "memory differs for NID {nid:#010x}");
            assert_eq!(regs_a, regs_b, "registers differ for NID {nid:#010x}");
            assert_eq!(vfp_a, vfp_b, "VFP registers differ for NID {nid:#010x}");
        }
    }

    /// The fallback gates: a nonzero W enable, an out-of-range index
    /// and an uncached thread id all plan to nothing, so the host
    /// handler (and its warnings) runs instead.
    #[test]
    fn gated_forms_fall_back() {
        let (mut regs, vfp, mem) = seeded();
        for nid in [g::SET_W_CLAMP_ENABLE, g::SET_W_BUFFER_ENABLE] {
            assert_eq!(
                plan(fast_import(nid).unwrap(), &regs, &vfp, &mem, BASE, None),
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
                None
            ),
            None
        );
        regs[1] = gxmctx::MAX_UNIFORM_BUFFERS as u32;
        for nid in [g::SET_VERTEX_UNIFORM_BUFFER, g::SET_FRAGMENT_UNIFORM_BUFFER] {
            assert_eq!(
                plan(fast_import(nid).unwrap(), &regs, &vfp, &mem, BASE, None),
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
                None
            ),
            None
        );
    }

    /// A context at the very edge of guest memory: the handler drops
    /// the stores that fall outside and lands the rest, and the plan
    /// applied under the same bounds rule agrees word for word. A
    /// context below the base drops everything.
    #[test]
    fn edge_of_memory_contexts_match() {
        for context in [BASE + MEM_LEN as u32 - 8, BASE - 0x100, u32::MAX - 3] {
            for &(nid, spec) in FAST_IMPORTS {
                if matches!(spec, FastImport::ThreadId) {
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
                host_path(nid, &mut regs_a, &mut vfp_a, &mut mem_a);
                fast_path(spec, &mut regs_b, &mut vfp_b, &mut mem_b);
                assert_eq!(
                    mem_a, mem_b,
                    "memory differs for NID {nid:#010x} ctx {context:#x}"
                );
                assert_eq!(
                    regs_a, regs_b,
                    "registers differ for NID {nid:#010x} ctx {context:#x}"
                );
            }
        }
    }
}
