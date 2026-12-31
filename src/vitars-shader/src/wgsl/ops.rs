use super::*;
use crate::container::ProgramKind;
use crate::ir::{
    Bank, BitwiseKind, CompareMethod, Instr, Op, Operand, Predicate, Shader, SopFactor, SopOp,
    indexed_sub_bank,
    TestAlu, TestCmp, TestReduce, TexLod,
};

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_instr(
    body: &mut String,
    instr: &Instr,
    index: usize,
    byte_offset: usize,
    kind: ProgramKind,
    shader: &Shader,
    prelude: &mut String,
    cond_start: Option<usize>,
    // The conditional regions this instruction sits inside, outermost first - see
    // [`uniform_gap`], which a derivative uses to reach uniform control flow where it stands.
    enclosing: &[Enclosing],
) -> Result<(), EmitError> {
    // Reject an op the emitter has not wired before touching operands, so the error names
    // the op (what to implement next) rather than a missing-operand symptom.
    if !instr.op.is_emittable() {
        return Err(EmitError::UnsupportedOp {
            index,
            byte_offset,
            op: op_name(instr.op),
            group: instr.group,
            raw: instr.raw,
        });
    }
    // A no-op (phase declaration / NOP) has no destination and produces no statement.
    if matches!(instr.op, Op::Nop) {
        return Ok(());
    }
    // A branch is consumed by [`emit_range`]'s structuring, never emitted per-instruction.
    // Reaching here means that pass has a hole, and translating the branch as nothing would
    // silently run a skipped range - so say so instead.
    if matches!(instr.op, Op::Branch { .. }) {
        return Err(EmitError::Blocked {
            index,
            byte_offset,
            reason: "0xF8 BR reached the per-instruction emitter (branch structuring missed it)",
            raw: instr.raw,
        });
    }
    // A GLOBAL (SPECIAL hardware register) operand is decoded structurally but has no value
    // until its index's meaning is established. Report it by INDEX, ahead of the generic
    // unmapped-operand path, so the failure says which register to go and establish. The one
    // established register ([`global_u32_expr`]) is exempt, and only inside the operations that
    // read it as RAW BITS - the bitwise test and the integer one, which share the emitter's
    // raw-u32 operand path. Any other op reading even that register is outside what the corpus
    // establishes, so it still hard-fails by index.
    //
    // The integer arm is what a third title's lit materials use: `vtst <- GLOBAL[16], SA[zero]`
    // with EQ and then NE, the two-sided select on the facing bit (see the `(1, 10)` arm in the
    // VTST decoder). It reads the same 0-or-1 the bitwise form does, through the same
    // expression; refusing it here would leave those fifteen shaders on the fixed-function
    // fallback, which is what painted this title's whole world flat.
    //
    // VTSTMSK's unsigned-16-bit form is admitted for the SAME reason and reads the same
    // register through the same raw-u32 path. It is the mask-writing sibling of the `vtst`
    // above - `GLOBAL[16]` against an SA register, EQ - and it is the instruction that panicked
    // a user's run several holes into a round.
    let global_ok = matches!(
        instr.op,
        Op::Test { alu: TestAlu::BitAnd | TestAlu::BitShl | TestAlu::IntSub, .. }
            | Op::TestMask { alu: TestAlu::IntSub16U, .. }
    );
    // The TILE registers are read by the three raw-lane operations `tile::tile_sums_only`
    // follows, and only there - the proof is what admits them, and it admits no other reader.
    let tile_op = matches!(instr.op, Op::IntMadStep { .. } | Op::Bitwise { .. } | Op::PackIntCopy { .. });
    let admitted = |o: &Operand, is_src: bool| {
        let tile = crate::tile::is_tile_register(o.index);
        let established = global_u32_expr(o, kind).is_some();
        (global_ok && !tile && established) || (is_src && tile && tile_op && established)
    };
    if let Some(g) = instr
        .srcs
        .iter()
        .map(|o| (o, true))
        .chain(instr.dest.iter().map(|o| (o, false)))
        .find(|(o, is_src)| matches!(o.bank, Bank::Global) && !admitted(o, *is_src))
        .map(|(o, _)| o)
    {
        let why = if crate::tile::is_tile_register(g.index) { tile_refusal() } else { None };
        return Err(EmitError::UnmodeledGlobal { index, byte_offset, global: g.index, raw: instr.raw, why });
    }
    let unmapped = || EmitError::UnmappedOperand { index, raw: instr.raw };
    let mask = instr.write_mask;

    // Emit the instruction's statements into a local buffer first, so a predicated
    // instruction can wrap them in an `if` on its predicate register (the writes execute
    // only when the predicate a VTST set holds). Unpredicated instructions append directly.
    //
    // The buffer goes through a [`Dest`], which is what enforces the hardware's read-all-then-
    // write-all ordering when this instruction's destination aliases one of its sources.
    let mut stmts = String::new();
    let staged = dest_aliases_source(instr);
    let mut sink = Dest { body: &mut stmts, deferred: Vec::new(), stage: staged };
    let s = &mut sink;
    // The two ops with no mandatory register destination: a predicate-only test writes just
    // `p[n]`, and a discard writes nothing at all.
    if let Op::Test { alu, cmp, reduce, pdst, write_back } = instr.op {
        emit_test(s, instr, instr.dest.as_ref(), alu, cmp, reduce, pdst, write_back, kind)
            .ok_or_else(unmapped)?;
        s.flush();
        return finish_predicated(body, instr, &block(&stmts, staged), index);
    }
    if let Op::TestMask { alu, cmp, byte_mask } = instr.op {
        let dest = instr.dest.as_ref().ok_or_else(unmapped)?;
        emit_test_mask(s, instr, dest, alu, cmp, byte_mask, kind).ok_or_else(unmapped)?;
        s.flush();
        return finish_predicated(body, instr, &block(&stmts, staged), index);
    }
    if matches!(instr.op, Op::Kill) {
        return finish_predicated(body, instr, "  discard;\n", index);
    }
    // DEPTHF: replace the fragment's depth with a scalar the shader computed. The value is in
    // the GUEST's depth encoding (it is built out of `POSITION.z`, which `gxp_window_position`
    // delivers in exactly that space), so it goes through the inverse of the pipeline's own
    // clip-depth remap on the way to `@builtin(frag_depth)` - otherwise a written depth and an
    // interpolated one would be two different quantities in one depth buffer.
    //
    // Only a FRAGMENT program has a depth to write; a vertex program carrying this word is
    // not something the ISA describes, so it hard-fails rather than emitting a store to a
    // variable that stage does not have.
    if matches!(instr.op, Op::DepthF) {
        if !matches!(kind, ProgramKind::Fragment) {
            return Err(EmitError::UnmappedOperand { index, raw: instr.raw });
        }
        let src = instr.srcs.first().ok_or_else(unmapped)?;
        let e = src_channel(src, 0, Prec::of(instr)).ok_or_else(unmapped)?;
        let stmt = format!("  gxp_frag_depth = gxp_depth_to_window({e}, gxp_interp_depth);\n");
        return finish_predicated(body, instr, &stmt, index);
    }
    // LOCAL STORE: one 32-bit word into the per-invocation local array. No register is
    // written, so it is handled before the destination is required.
    if let Op::LocalStore { offset_bytes } = instr.op {
        let data = instr.srcs.first().ok_or_else(unmapped)?;
        let data_bank = bank_prefix(data.bank).ok_or_else(unmapped)?;
        let addr = local_address(instr.srcs.iter().skip(1), offset_bytes).ok_or_else(unmapped)?;
        let stmt = format!(
            "  {{
    let gxp_l{index}: u32 = ({addr}) >> 2u;
    if (gxp_l{index} < {LOCAL_MEM_WORDS}u) {{ {LOCAL_MEM_NAME}[gxp_l{index}] = {data_bank}[{}]; }}
  }}
",
            data.index as u32
        );
        return finish_predicated(body, instr, &stmt, index);
    }
    // MEMORY STORE: one 32-bit word to guest memory through the draw's STORE windows (see
    // `module::resolve_store_windows` and `STORE_HELPER`). The address is formed exactly as a
    // load's (`emit_mem_load`) - the pointer, the immediate, each register offset narrowed by
    // the same `MEM_OFFSET16_ARM` rule, because the operand fields are the format's one encoding.
    // Only a FRAGMENT program has the store binding; a vertex store is not modelled.
    if let Op::MemStore { offset_bytes } = instr.op {
        if !matches!(kind, ProgramKind::Fragment) {
            return Err(EmitError::Blocked {
                index,
                byte_offset,
                reason: "a guest-memory store in a VERTEX program is not modelled (only the fragment stage binds a store window)",
                raw: instr.raw,
            });
        }
        if !crate::link::arm_on(crate::link::MEM_STORE_ARM) {
            return Err(EmitError::Blocked {
                index,
                byte_offset,
                reason: "guest-memory stores are refused by VITARS_GXP_MEM_STORE=0",
                raw: instr.raw,
            });
        }
        let data = instr.srcs.first().ok_or_else(unmapped)?;
        let ptr = instr.srcs.get(1).ok_or_else(unmapped)?;
        let lane = |o: &Operand| bank_prefix(o.bank).map(|b| format!("{b}[{}]", o.index as u32));
        let narrow = crate::link::arm_on(crate::link::MEM_OFFSET16_ARM);
        let mut addr = format!("{} + {offset_bytes}u", lane(ptr).ok_or_else(unmapped)?);
        for o in instr.srcs.iter().skip(2) {
            let v = lane(o).ok_or_else(unmapped)?;
            if narrow {
                let _ = write!(addr, " + ({v} & 0xffffu)");
            } else {
                let _ = write!(addr, " + {v}");
            }
        }
        let stmt = format!("  {STORE_HELPER}({addr}, {});\n", lane(data).ok_or_else(unmapped)?);
        return finish_predicated(body, instr, &stmt, index);
    }
    let dest = instr.dest.as_ref().ok_or_else(unmapped)?;
    // A DERIVATIVE MAY NOT SIT INSIDE A PREDICATE'S `if`, AND ON HARDWARE IT DOES NOT.
    //
    // `dpdx`/`dpdy` difference a value across the rasteriser's 2x2 QUAD, so they need every
    // lane of the quad to have executed them - which is why WGSL requires them in UNIFORM
    // control flow, and why Tint REJECTS one inside an `if` on a per-pixel predicate:
    // `error: 'dpdy' must only be called from uniform control flow`. naga accepts it, so the
    // desktop ran this program for months and the browser could not compile it at all - the
    // pipeline was invalid, its command buffer with it, and the run eventually trapped
    // [[vitars-tint-rejects-what-naga-accepts]].
    //
    // The USSE does not predicate the DIFFERENCING either: a predicated `dsx`/`dsy` computes
    // the quad derivative regardless and only the WRITE-BACK is conditional. So hoisting the
    // call above the `if` and predicating only the store is both what the hardware does and
    // what WGSL requires - it is a correctness fix that happens to also be a portability one.
    //
    // TWO PLACES to put the hoisted call, because there are two shapes of conditional here:
    //
    //  * the instruction's OWN predicate, whose `if` this function emits a line later. Lifting
    //    the call just above that `if` is enough, and keeps it reading the register values it
    //    would have read.
    //  * an enclosing BRANCH the structuring turned into an `if`/`loop`. Nothing inside that
    //    block is in uniform control flow, so the call has to leave the block entirely - and
    //    the only place guaranteed to be uniform is the top of the function. That is exact ONLY
    //    if nothing before this instruction has written the registers it reads, so that is
    //    CHECKED, and a program that fails the check is refused by name rather than hoisted to
    //    a different value.
    let hoisted = if matches!(instr.op, Op::Dsx | Op::Dsy)
        && (cond_start.is_some() || !matches!(instr.pred, Predicate::Always))
    {
        let func = if matches!(instr.op, Op::Dsx) { "dpdx" } else { "dpdy" };
        let s1 = instr.srcs.first().ok_or_else(unmapped)?;
        // WHERE THE CALL GOES, and there are two places because there are two facts.
        //
        // Nothing has rewritten the source since the region began: the call is HOISTED above
        // the region, where control flow is uniform and the register still holds the same
        // value. That is the common case and the cheap one.
        //
        // The region ITSELF computes the value being differenced: no point above the region
        // holds it, so the region is CLOSED here, the builtin called in the gap, and the region
        // re-entered - see [`uniform_gap`] for why that is what the hardware does rather than a
        // way around the WGSL rule. This case used to be refused outright, and a refused pair's
        // mesh is absent from the frame: it is three of a football title's world programs.
        // Inside a loop the call is never hoisted above it: a write later in the body
        // reaches the next iteration, so the value above the loop is only the first
        // iteration's. `uniform_gap` leaves it in place there.
        let in_loop = enclosing.iter().any(|e| e.is_loop);
        let gap = match cond_start {
            Some(from) if in_loop || writes_between(shader, from, index, s1) => {
                Some(uniform_gap(shader, enclosing, from, index, index)?)
            }
            _ => None,
        };
        let p = Prec::of(instr);
        let mut names: [Option<String>; 4] = [None, None, None, None];
        // The gap's close/re-enter brackets the WHOLE set of channel calls, so a four-channel
        // derivative cuts one gap and not four.
        let mut gap_calls = String::new();
        for (c, name) in names.iter_mut().enumerate() {
            if !mask[c] {
                continue;
            }
            let e = src_channel(s1, c, p).ok_or_else(unmapped)?;
            let n = format!("gxp_deriv{index}_{c}");
            let out = match (&gap, cond_start) {
                (Some(_), _) => &mut gap_calls,
                (None, Some(_)) => &mut *prelude,
                (None, None) => &mut *body,
            };
            let _ = writeln!(out, "  let {n} = {func}({e});");
            *name = Some(n);
        }
        if let Some((close, reopen)) = gap {
            body.push_str(&close);
            body.push_str(&gap_calls);
            body.push_str(&reopen);
        }
        Some(names)
    } else {
        None
    };
    // AN IMPLICIT-LOD SAMPLE IS A DERIVATIVE TOO, AND GETS THE SAME TREATMENT.
    //
    // `textureSample` and `textureSampleBias` take the level of detail from the quad's
    // derivatives of the coordinate, so WGSL holds them to uniform control flow exactly as it
    // holds `dpdx`. MEASURED on a beach title: a sample inside `if (!p[0])` on a predicate
    // tested from a VARYING - genuinely per-pixel - which naga compiled and Tint refused
    // ("'textureSample' must only be called from uniform control flow"), so the browser lost
    // the pipeline. As with `dsx`, the hardware computes the quad's LOD regardless and
    // predicates only the write-back, so the sample is taken where control flow is uniform -
    // above the instruction's own `if`, above the enclosing region, or in a uniform gap when
    // the region itself computes the coordinate - and only the store stays conditional.
    let hoisted_tex: Option<String> = match instr.op {
        Op::Tex { unit, coords, coord_half, lod: lod @ (TexLod::Implicit | TexLod::Bias) }
            if kind == ProgramKind::Fragment
                && (cond_start.is_some() || !matches!(instr.pred, Predicate::Always)) =>
        {
            let call = tex_call(instr, unit, coords, coord_half, lod, kind).ok_or_else(unmapped)?;
            let n = format!("gxp_texh{index}");
            let line = format!("  let {n} = {call};\n");
            let written = |from: usize| instr.srcs.iter().any(|s| writes_between(shader, from, index, s));
            // As with a derivative, a sample inside a loop stays in the loop: the
            // coordinate a later body write produces is the next iteration's.
            let in_loop = enclosing.iter().any(|e| e.is_loop);
            match cond_start {
                Some(from) if in_loop || written(from) => {
                    let (close, reopen) = uniform_gap(shader, enclosing, from, index, index)?;
                    body.push_str(&close);
                    body.push_str(&line);
                    body.push_str(&reopen);
                }
                Some(_) => prelude.push_str(&line),
                None => body.push_str(&line),
            }
            Some(n)
        }
        _ => None,
    };
    let r = match instr.op {
        Op::Mul => emit_binop(s, instr, dest, mask, "*", index).ok_or_else(unmapped),
        Op::Add => emit_binop(s, instr, dest, mask, "+", index).ok_or_else(unmapped),
        Op::Min => emit_func2(s, instr, dest, mask, "min", index).ok_or_else(unmapped),
        Op::Max => emit_func2(s, instr, dest, mask, "max", index).ok_or_else(unmapped),
        Op::Frc => emit_frc(s, instr, dest, mask).ok_or_else(unmapped),
        Op::SubFlr => emit_subflr(s, instr, dest, mask).ok_or_else(unmapped),
        // The call itself may already be hoisted above this instruction's predicate `if` -
        // see `hoisted` above. When it is, the store reads the temporary rather than
        // calling the builtin again (calling it twice would put one back inside the `if`).
        Op::Dsx | Op::Dsy => {
            let func = if matches!(instr.op, Op::Dsx) { "dpdx" } else { "dpdy" };
            match &hoisted {
                Some(names) => emit_stored(s, instr, dest, mask, names).ok_or_else(unmapped),
                None => emit_func1(s, instr, dest, mask, func, index).ok_or_else(unmapped),
            }
        }
        Op::Mad => emit_mad(s, instr, dest, mask).ok_or_else(unmapped),
        Op::Dot { components } => emit_dot(s, instr, dest, mask, components).ok_or_else(unmapped),
        // Unary transcendentals (group 0x30) - the source broadcasts its single selected
        // component, so each written channel gets the same scalar function applied. rcp/rsq/
        // log/exp map to WGSL's native reciprocal / inverse-sqrt / log2 / exp2 (the SGX USSE
        // transcendentals are base-2). VMOV (0x38) is a swizzled per-channel copy.
        // Through `gxp_rcp`/`gxp_rsq` - see [`IEEE_HELPERS`]: the hardware's `rcp(rsq(0)) = 0`
        // length idiom rests on an infinity WGSL does not promise to keep.
        Op::Rcp => emit_unary(s, instr, dest, mask, &|a| {
            if crate::link::arm_on(crate::link::IEEE_RCP_ARM) { format!("gxp_rcp({a})") } else { format!("(1.0 / {a})") }
        })
        .ok_or_else(unmapped),
        Op::Rsq => emit_unary(s, instr, dest, mask, &|a| {
            if crate::link::arm_on(crate::link::IEEE_RCP_ARM) { format!("gxp_rsq({a})") } else { format!("inverseSqrt({a})") }
        })
        .ok_or_else(unmapped),
        // The `pow(x, y) = exp2(y * log2(x))` idiom crosses `log2(0) = -inf` and `exp2(-inf) = 0`
        // - the same undecided edges as `rcp`/`rsq`, under the same arm (see [`IEEE_HELPERS`]).
        Op::Log => emit_unary(s, instr, dest, mask, &|a| {
            if crate::link::arm_on(crate::link::IEEE_RCP_ARM) { format!("gxp_log2({a})") } else { format!("log2({a})") }
        })
        .ok_or_else(unmapped),
        Op::Exp => emit_unary(s, instr, dest, mask, &|a| {
            if crate::link::arm_on(crate::link::IEEE_RCP_ARM) { format!("gxp_exp2({a})") } else { format!("exp2({a})") }
        })
        .ok_or_else(unmapped),
        // A move and a float<->float pack are both swizzled copies in the f32 register model,
        // and so is the NORMALIZED U8 convert: the byte<->float scaling is not written here,
        // it is what `Prec::Fx8`'s own read and store already do (`unpack4x8unorm` one way,
        // a rounded `clamp(v,0,1)*255` byte insert the other). `Prec::of`/`src_of` put that
        // precision on whichever side the conversion runs into, so the copy is the whole
        // instruction.
        Op::Mov | Op::Pack { .. } | Op::PackUnorm8 { .. } | Op::CopyFx8 => {
            emit_unary(s, instr, dest, mask, &|a| a.to_string()).ok_or_else(unmapped)
        }
        Op::Cmov { test } => emit_cmov(s, instr, dest, mask, test).ok_or_else(unmapped),
        Op::TexGather { unit, coords, coord_half } => {
            emit_tex_gather(s, instr, dest, unit, coords, coord_half, index, kind)
                .ok_or_else(unmapped)
        }
        Op::Tex { unit, coords, coord_half, lod } => {
            emit_tex(s, instr, dest, unit, coords, coord_half, lod, index, kind, hoisted_tex.as_deref())
                .ok_or_else(unmapped)
        }
        Op::Bitwise { kind, imm, lane_bits, src2_rot, src2_invert } => {
            emit_bitwise(s, instr, dest, kind, imm, lane_bits, src2_rot, src2_invert).ok_or_else(unmapped)
        }
        Op::PackToInt { bits, signed, norm, .. } => {
            emit_pack_to_int(s, instr, dest, mask, bits, signed, norm).ok_or_else(unmapped)
        }
        Op::PackFromInt { bits, signed, norm } => {
            emit_pack_from_int(s, instr, dest, mask, bits, signed, norm).ok_or_else(unmapped)
        }
        Op::PackFromC10 => emit_pack_from_c10(s, instr, dest, mask).ok_or_else(unmapped),
        Op::PackIntCopy { bits, dest_bits, signed } => {
            emit_pack_int_copy(s, instr, dest, mask, bits, dest_bits, signed).ok_or_else(unmapped)
        }
        // The BYTE-WISE conditional move: one register, four independently selected bytes,
        // every operand a raw lane. There is no float view anywhere in it, which is why the
        // "cannot be represented in a float register file" refusal did not apply.
        Op::CmovU8 { test } => emit_cmov_u8(s, instr, dest, mask, test).ok_or_else(unmapped),
        // A LIMM's value is a RAW pattern - the corpus uses one as an integer sentinel and
        // another as a float - so it is stored with no view applied, like an integer pack's.
        Op::Limm { value } => s
            .store_raw(dest, 0, &format!("{value:#010x}u"))
            .ok_or_else(unmapped),
        Op::IntMad { signed, bits, src0_high, src1_high } => {
            emit_int_mad(s, instr, dest, signed, bits, src0_high, src1_high).ok_or_else(unmapped)
        }
        Op::IntMad16 { negate_src2 } => {
            emit_int_mad16(s, instr, dest, negate_src2).ok_or_else(unmapped)
        }
        Op::IntMadStep { signed, high_half } => {
            emit_int_mad_step(s, instr, dest, signed, high_half).ok_or_else(unmapped)
        }
        Op::IntMad8 { sat } => emit_int_mad8(s, instr, dest, sat).ok_or_else(unmapped),
        // MEMORY LOAD: `elements` consecutive 32-bit guest words from byte address
        // `src0 + offset_bytes` into consecutive destination registers. WGSL has no raw
        // pointers, so the read goes through the draw's bound MEMORY WINDOW: a uniform
        // array of the addressed guest bytes whose vec4 0 lane x holds the window's own
        // guest base address (see `module::MemWindow`). Only a VERTEX stage declares that
        // binding - no fragment program in the census loads memory - so a fragment body
        // carrying one hard-fails here instead of referencing an undeclared name.
        Op::MemLoad { elements, offset_bytes } => {
            emit_mem_load(s, instr, dest, elements, offset_bytes, index, kind).ok_or_else(unmapped)
        }
        // LOCAL LOAD: one 32-bit word out of the per-invocation local array. An address past
        // the array reads zero rather than trapping; the array's size is a model choice, see
        // `LOCAL_MEM_WORDS`.
        Op::LocalLoad { offset_bytes } => (|| {
            let dest_bank = bank_prefix(dest.bank)?;
            let addr = local_address(instr.srcs.iter(), offset_bytes)?;
            writeln!(s, "  {{").ok()?;
            writeln!(s, "    let gxp_l{index}: u32 = ({addr}) >> 2u;").ok()?;
            writeln!(
                s,
                "    {dest_bank}[{}] = select(0u, {LOCAL_MEM_NAME}[min(gxp_l{index}, {}u)], gxp_l{index} < {LOCAL_MEM_WORDS}u);",
                dest.index as u32,
                LOCAL_MEM_WORDS - 1
            )
            .ok()?;
            writeln!(s, "  }}").ok()?;
            Some(())
        })()
        .ok_or_else(unmapped),
        Op::LoadIndex { addend, to_index, stride } => {
            emit_load_index(s, instr, dest, addend, to_index, stride).ok_or_else(unmapped)
        }
        Op::Sop2 { color, alpha, f1, f1_complement, f2, f2_complement, alpha_coeffs } => emit_sop2(
            s,
            instr,
            dest,
            mask,
            color,
            alpha,
            [(f1, f1_complement), (f2, f2_complement)],
            alpha_coeffs,
        )
        .ok_or_else(unmapped),
        other => Err(EmitError::UnsupportedOp {
            index,
            byte_offset,
            op: op_name(other),
            group: instr.group,
            raw: instr.raw,
        }),
    };
    r?;
    s.flush();
    finish_predicated(body, instr, &block(&stmts, staged), index)
}

/// Wrap `stmts` in a WGSL block when the instruction staged its stores, so the `let`
/// temporaries [`Dest`] introduces are scoped to that one instruction and can never collide
/// with another's - including across the secondary and primary streams, which are emitted
/// separately and concatenated into one function.
pub(super) fn block(stmts: &str, staged: bool) -> String {
    let (stmts, hoisted) = cse_unpacks(&fold_halves(stmts));
    if !staged && !hoisted {
        return stmts;
    }
    format!("  {{\n{stmts}  }}\n")
}

/// AN INSTRUCTION THAT WRITES BOTH HALVES OF A 16-BIT REGISTER WRITES IT ONCE.
///
/// A half-register store has to be a read-modify-write, because the other half is a different
/// value the shader reads back separately. Emitted per channel, the commonest instruction in a
/// 16-bit fragment program - one writing `.xy` or `.xyzw` - spends two `pack2x16float` calls,
/// two masks and two ORs per register where ONE pack says the same thing: the pair overwrites
/// the whole register, so there is nothing to preserve and nothing to read back.
///
/// The fold is exact: [`HALF_PK_FN`] of a pair is by definition the low half [`HALF_LO_FN`]
/// writes beside the high half [`HALF_HI_FN`] writes - the two narrowings are independent and
/// the helpers are defined in terms of the same one.
///
/// IT FOLDS ONLY TWO ADJACENT LINES, AND THAT IS WHAT MAKES IT SAFE.
///
/// Pairing the two halves anywhere in the instruction - which is the tempting version, since
/// the stores are right there in [`Dest`] - moves a store past whatever sits between them, and
/// what sits between them can be a READ of the same register: [`dest_aliases_source`] only
/// looks four registers either side of the destination, and a repeated instruction reaches
/// further than that. MEASURED: pairing structurally changed a baseball title's frame on 31% of its pixels.
/// Adjacent lines cannot have anything between them, so there is nothing to move past.
///
/// It is worth this care because a 16-bit program pays the pack/unpack emulation on EVERY
/// fragment: that title's world-family blend is 54 packs and 118 unpacks per evaluation over three
/// million samples a frame, which a desktop GPU shrugs off and a phone's does not
/// [[phone-gpu-has-four-times-the-headroom]].
pub(super) fn fold_halves(stmts: &str) -> String {
    // `  X[n] = gxp_hlo(X[n], LO);` followed by the HIGH half of the same register.
    let lo_open = format!(" = {HALF_LO_FN}(");
    let hi_open = format!(" = {HALF_HI_FN}(");
    let mut out = String::with_capacity(stmts.len());
    let mut lines = stmts.lines().peekable();
    while let Some(line) = lines.next() {
        let folded = (|| {
            // `  X[n] = gxp_hlo(X[n], ` - the same register on both sides, spelled the same way.
            let (dest, rest) = line.strip_prefix("  ")?.split_once(lo_open.as_str())?;
            let lo_body = rest.strip_prefix(dest)?.strip_prefix(", ")?.strip_suffix(");")?;
            let next = lines.peek()?;
            let (next_dest, next_rest) = next.strip_prefix("  ")?.split_once(hi_open.as_str())?;
            if next_dest != dest {
                return None;
            }
            let hi_body = next_rest.strip_prefix(dest)?.strip_prefix(", ")?.strip_suffix(");")?;
            Some(format!("  {dest} = {HALF_PK_FN}({lo_body}, {hi_body});"))
        })();
        match folded {
            Some(one) => {
                out.push_str(&one);
                out.push('\n');
                lines.next(); // the high half is folded into the line just written
            }
            None => {
                out.push_str(line);
                out.push('\n');
            }
        }
    }
    out
}

/// Hoist a repeated `unpack2x16float(bank[n])` in ONE instruction into a single `let`.
///
/// A 16-bit source operand reads one HALF of a register, so a four-channel instruction over
/// two registers spells `unpack2x16float(pa[2])` four times for two distinct registers, and a
/// three-source instruction spells each of its sources' registers four times over. A baseball title's
/// world-family blend emits 118 unpacks per evaluation where 40-odd registers are read; the
/// rest is the same call again. A desktop compiler folds them and the run never notices; the
/// phone's does not, and this shader is three million fragments a frame
/// [[phone-gpu-has-four-times-the-headroom]].
///
/// The rule is conservative and that is what makes it exact: a register is hoisted only when
/// NOTHING in this instruction assigns it. `Dest` holds every store to the end of the
/// instruction, but a handful of emitters (the integer groups) write a whole register inline,
/// so "no assignment anywhere in the instruction" is the one test that covers both without
/// having to know which emitter ran.
pub(super) fn cse_unpacks(stmts: &str) -> (String, bool) {
    const CALL: &str = "unpack2x16float(";
    // Distinct `bank[n]` arguments and how often each is unpacked.
    let mut seen: Vec<(String, usize)> = Vec::new();
    let mut rest = stmts;
    while let Some(at) = rest.find(CALL) {
        rest = &rest[at + CALL.len()..];
        let Some(close) = rest.find(')') else { break };
        let arg = &rest[..close];
        // Only a plain register read. A constant (`0x00003c00u`) is folded by any compiler and
        // an indexed or computed argument is not a stable name to key on.
        if !is_register_read(arg) {
            continue;
        }
        match seen.iter_mut().find(|(a, _)| a == arg) {
            Some((_, n)) => *n += 1,
            None => seen.push((arg.to_string(), 1)),
        }
    }
    let mut out = stmts.to_string();
    let mut lets = String::new();
    for (arg, n) in seen {
        if n < 2 || out.contains(&format!("{arg} =")) {
            continue;
        }
        let name = format!("u_{}", arg.replace(['[', ']'], ""));
        let _ = writeln!(lets, "  let {name} = unpack2x16float({arg});");
        out = out.replace(&format!("{CALL}{arg})"), &name);
    }
    if lets.is_empty() {
        return (out, false);
    }
    (format!("{lets}{out}"), true)
}

/// Whether `arg` is exactly a `bank[n]` register read - the only argument [`cse_unpacks`]
/// keys on.
pub(super) fn is_register_read(arg: &str) -> bool {
    let Some((bank, idx)) = arg.split_once('[') else { return false };
    let Some(idx) = idx.strip_suffix(']') else { return false };
    matches!(bank, "r" | "o" | "pa" | "sa" | "i")
        && !idx.is_empty()
        && idx.bytes().all(|b| b.is_ascii_digit())
}

/// `dest.c = (src1.c OP src2.c)` for each written channel.
pub(super) fn emit_binop(body: &mut Dest, instr: &Instr, dest: &Operand, mask: [bool; 4], op: &str, _i: usize) -> Option<()> {
    let (s1, s2) = (instr.srcs.first()?, instr.srcs.get(1)?);
    let p = Prec::of(instr);
    for c in 0..4 {
        if !mask[c] {
            continue;
        }
        let e = format!("({} {op} {})", src_channel(s1, c, p)?, src_channel(s2, c, p)?);
        body.store(dest, c, &e, p)?;
    }
    Some(())
}

/// `dest.c = FN(src1.c, src2.c)` for each written channel (min/max).
pub(super) fn emit_func2(body: &mut Dest, instr: &Instr, dest: &Operand, mask: [bool; 4], func: &str, _i: usize) -> Option<()> {
    let (s1, s2) = (instr.srcs.first()?, instr.srcs.get(1)?);
    let p = Prec::of(instr);
    for c in 0..4 {
        if !mask[c] {
            continue;
        }
        let e = format!("{func}({}, {})", src_channel(s1, c, p)?, src_channel(s2, c, p)?);
        body.store(dest, c, &e, p)?;
    }
    Some(())
}

/// `dest.c = src1.c - floor(src2.c)`: what FRC computes. It is a TWO-source operation, and the
/// fractional part is only the case where both sources name the same value (emitted as `fract`
/// then). MEASURED on a shooter's RGBM encode: `frc dst, c0(=0), -m` is `ceil(m)`, the multiplier
/// it stores in alpha; read as `fract(0)` the multiplier was 0, its reciprocal infinite, and the
/// whole encoded downsample of the frame came out black.
///
/// "The same value" is decided PER WRITTEN CHANNEL: the common encoding names one register
/// twice with swizzles that differ only in lanes the mask does not write (`frc d.x, r.xyzw,
/// r.xxxx`), which is the fractional part, and stays `fract`.
pub(super) fn emit_frc(body: &mut Dest, instr: &Instr, dest: &Operand, mask: [bool; 4]) -> Option<()> {
    let s1 = instr.srcs.first()?;
    let Some(s2) = instr.srcs.get(1).filter(|s2| *s2 != s1 && frc_two_source()) else {
        return emit_func1(body, instr, dest, mask, "fract", 0);
    };
    let p = Prec::of(instr);
    for c in 0..4 {
        if !mask[c] {
            continue;
        }
        let (a, b) = (src_channel(s1, c, p)?, src_channel(s2, c, p)?);
        let e = if a == b { format!("fract({a})") } else { format!("({a} - floor({b}))") };
        body.store(dest, c, &e, p)?;
    }
    Some(())
}

/// `dest.c = src1.c - floor(src2.c)`: SUBFLR, whose floor is always on the second source.
/// Unlike FRC it has no one-source reading, so the FRC knob must not reach it.
pub(super) fn emit_subflr(body: &mut Dest, instr: &Instr, dest: &Operand, mask: [bool; 4]) -> Option<()> {
    let (s1, s2) = (instr.srcs.first()?, instr.srcs.get(1)?);
    let p = Prec::of(instr);
    for c in 0..4 {
        if !mask[c] {
            continue;
        }
        let (a, b) = (src_channel(s1, c, p)?, src_channel(s2, c, p)?);
        let e = if a == b { format!("fract({a})") } else { format!("({a} - floor({b}))") };
        body.store(dest, c, &e, p)?;
    }
    Some(())
}

/// Whether FRC reads its SECOND source as the value to floor (`src1 - floor(src2)`), the
/// reading the hardware's own RGBM encodes need; otherwise it is `fract(src1)`.
///
/// The only programs it changes (MEASURED: a census over every loadable capsule program) are a
/// shooter's two RGBM encodes, which compute `m = max(r, g, b)`, `x = -m`, then `frc x' = 0, x`
/// - i.e. `0 - floor(-m) = ceil(m)`, the RGBM multiplier. The one-source reading made that
/// `fract(-m)`, so the title's whole post chain (its glow and adaptation atlas) was built from
/// garbage and stayed dark. Every other FRC in the corpus names one value twice.
///
/// It was OFF for a while because that title's live picture washed out with it on. Re-measured
/// live (native, the title's stairwell playbook): the two-source reading ALONE brightens the same
/// views by 0-2 levels of 255 and adds a glow around the lights; the bleached rifle and milky
/// wash came with `VITARS_RTT_SUBRECT_HELD_INTERIOR`, still off. Capsule A/B on the current
/// tree: 24 of that title's 29 frames change, four other titles' 57 frames are byte-identical.
/// `VITARS_GXP_FRC_TWO_SOURCE=0` is the arm back to `fract(src1)`.
pub fn frc_two_source() -> bool {
    if let Some(v) = FRC_TWO_SOURCE_OVERRIDE.with(|o| o.get()) {
        return v;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VITARS_GXP_FRC_TWO_SOURCE").map(|v| v.trim() != "0").unwrap_or(true))
}

thread_local! {
    /// A per-thread answer for [`frc_two_source`], so a test can pin either reading without
    /// racing the tests that run beside it.
    static FRC_TWO_SOURCE_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Pin [`frc_two_source`] for the calling thread (tests).
pub fn set_frc_two_source_for_thread(v: Option<bool>) {
    FRC_TWO_SOURCE_OVERRIDE.with(|o| o.set(v));
}

/// `dest.c = FN(src1.c)` for each written channel (fract/dpdx/dpdy).
pub(super) fn emit_func1(body: &mut Dest, instr: &Instr, dest: &Operand, mask: [bool; 4], func: &str, _i: usize) -> Option<()> {
    let s1 = instr.srcs.first()?;
    let p = Prec::of(instr);
    for c in 0..4 {
        if !mask[c] {
            continue;
        }
        let e = format!("{func}({})", src_channel(s1, c, p)?);
        body.store(dest, c, &e, p)?;
    }
    Some(())
}

/// Does any instruction in `[from, index)` write a register `src` reads?
///
/// The question a hoist has to answer. The temporary is computed immediately ABOVE the
/// outermost enclosing block, so the hoist is exact exactly when nothing between that point
/// and the instruction changes the register it reads. Deliberately coarse - any write to the
/// same bank and register number counts, whatever the channel, and an INDEXED write counts
/// wherever it might land. A coarse "no" is safe; a coarse "yes" only costs a refusal that
/// names itself.
pub(super) fn writes_between(shader: &Shader, from: usize, index: usize, src: &Operand) -> bool {
    let hi = index.min(shader.instrs.len());
    shader.instrs[from.min(hi)..hi].iter().any(|i| {
        i.dest.as_ref().is_some_and(|d| {
            if matches!(d.bank, Bank::Indexed | Bank::Index) {
                return true;
            }
            // An indexed source reads a runtime-chosen element
            // of its sub-bank: any plain write to that bank
            // may land on the element read.
            if matches!(src.bank, Bank::Indexed) {
                return d.bank == indexed_sub_bank(src.index);
            }
            // A source operand spans its register pair: the
            // second half, a wide destination starting a
            // register early, and the coordinate registers
            // after the base all feed the value read, so an
            // exact-index check hoists above writes that
            // compute it. Coarse here only costs a gap.
            d.bank == src.bank
                && (src.index.saturating_sub(1)..=src.index.saturating_add(3))
                    .contains(&d.index)
        })
    })
}

/// `dest.c = <precomputed name for c>` for each written channel: the store half of an
/// instruction whose VALUE was computed before this statement. Used by the derivative ops,
/// whose builtin must be called outside any predicate `if` - see `hoisted` in `emit_instr`.
pub(super) fn emit_stored(
    body: &mut Dest,
    instr: &Instr,
    dest: &Operand,
    mask: [bool; 4],
    names: &[Option<String>; 4],
) -> Option<()> {
    let p = Prec::of(instr);
    for c in 0..4 {
        if !mask[c] {
            continue;
        }
        body.store(dest, c, names[c].as_ref()?, p)?;
    }
    Some(())
}

/// `dest.c = WRAP(src1.c)` for each written channel, where `wrap` builds the WGSL rvalue
/// from the source channel expression. Covers the transcendentals (rcp/rsq/log2/exp2) and a
/// plain move (`wrap` = identity), which do not fit the fixed `FN(x)` shape of `emit_func1`.
pub(super) fn emit_unary(
    body: &mut Dest,
    instr: &Instr,
    dest: &Operand,
    mask: [bool; 4],
    wrap: &dyn Fn(&str) -> String,
) -> Option<()> {
    let s1 = instr.srcs.first()?;
    // A format convert reads its source at one width and writes its destination at another.
    let (sp, p) = (Prec::src_of(instr), Prec::of(instr));
    for c in 0..4 {
        if !mask[c] {
            continue;
        }
        let e = wrap(&src_channel(s1, c, sp)?);
        body.store(dest, c, &e, p)?;
    }
    Some(())
}

/// `dest.c = (int)src1.c`, a TRUNCATING float->integer convert (VPCK with `scale` clear).
///
/// The result is stored as the integer's two's-complement bit pattern in the destination lane,
/// which is the representation the integer groups read: the shader that needs this computes an
/// array index in float, converts it here, doubles it with a 16-bit-lane shift, and hands it to
/// the index register. Writing a float there instead would make the shift operate on an
/// exponent.
pub(super) fn emit_pack_to_int(
    body: &mut Dest,
    instr: &Instr,
    dest: &Operand,
    mask: [bool; 4],
    bits: u8,
    signed: bool,
    norm: bool,
) -> Option<()> {
    let s1 = instr.srcs.first()?;
    let sp = Prec::src_of(instr);
    let lane_mask: u32 = if bits >= 32 { u32::MAX } else { (1u32 << bits) - 1 };
    // The NORMALIZED form's scale: the integer's largest magnitude - see `Op::PackToInt::norm`.
    let norm_scale = if signed { (1u64 << (bits - 1)) - 1 } else { (1u64 << bits) - 1 };
    for c in 0..4 {
        if !mask[c] {
            continue;
        }
        let f = src_channel(s1, c, sp)?;
        // `trunc` before the cast, not `i32()` alone: WGSL's float->int conversion truncates
        // toward zero already, but saying so keeps the rounding explicit next to the mask, and
        // the clamp keeps a NaN or a huge float from being an undefined conversion.
        let conv = match (norm, signed) {
            (true, true) => format!("bitcast<u32>(i32(floor(clamp({f}, -1.0, 1.0) * {norm_scale}.0 + 0.5)))"),
            (true, false) => format!("u32(floor(clamp({f}, 0.0, 1.0) * {norm_scale}.0 + 0.5))"),
            (false, true) => format!("bitcast<u32>(i32(clamp(trunc({f}), -2147483000.0, 2147483000.0)))"),
            (false, false) => format!("u32(clamp(trunc({f}), 0.0, 4294967000.0))"),
        };
        let e = if lane_mask == u32::MAX { conv } else { format!("({conv} & {lane_mask:#x}u)") };
        // A 16-BIT RESULT IS HALF A REGISTER, NOT A WHOLE ONE. Two lanes share one
        // register, exactly as an F16 pair does, and the group-0x15 IMAD32s that read these
        // values back address them by (register, half) through their own `src0_high` bit. A
        // whole-register store put a skinned mesh's four blend indices in four registers where
        // its four bone fetches look in two, so half the fetches read a register nothing had
        // written and the other half were taken twice.
        // AND AN 8-BIT RESULT IS A QUARTER OF ONE, for the same reason and by the same
        // rule: the four channels of an 8-bit VPCK are the four BYTES of the operand's own
        // register, which is how `emit_pack_from_int` reads one back. A whole-register store
        // here would put channel 1 in register `index + 1`, where its reader looks in byte 1
        // of `index`.
        // THE PLACEMENT RULE IS `Instr::dest_raw_packed_bits`, NOT A SECOND `match` HERE.
        // The reference interpreter's generic store path reads the same function, because it
        // had no rule at all and placed a 16-bit result one whole register per channel - the
        // defect this comment describes, on the oracle's side, found by the GPU differential
        // months after the emitter got it right.
        match instr.dest_raw_packed_bits() {
            Some(16) => body.store_raw_half(dest, c, &e)?,
            Some(8) => body.store_raw_byte(dest, c, &e)?,
            _ => body.store_raw(dest, c, &e)?,
        }
    }
    Some(())
}

/// The RAW bit pattern of one packed element of `reg`: `width` bits starting at bit `lo`,
/// sign-extended to 32 when `signed`.
///
/// A shift by zero and a mask that covers the whole remainder are both omitted, so the 16-bit
/// forms read exactly as they were spelled out when this was two hand-written branches.
pub(super) fn raw_elem_expr(reg: &str, lo: u32, width: u32, signed: bool) -> String {
    if signed {
        let up = 32 - width - lo;
        let down = 32 - width;
        if up == 0 {
            format!("(bitcast<i32>({reg}) >> {down}u)")
        } else {
            format!("((bitcast<i32>({reg}) << {up}u) >> {down}u)")
        }
    } else {
        let m = (1u64 << width) - 1;
        match (lo, lo + width) {
            (0, _) => format!("({reg} & {m:#x}u)"),
            (_, 32) => format!("({reg} >> {lo}u)"),
            _ => format!("(({reg} >> {lo}u) & {m:#x}u)"),
        }
    }
}

/// The mirror of [`emit_pack_to_int`]: widen a 16-bit integer half to the destination float.
///
/// The SOURCE half is addressed exactly as `Dest::store_raw_half` writes one - half `sel & 1` of
/// register `index + (sel >> 1)`, where `sel` is the operand's own component selector - so a
/// value this recompiler stored through that path reads back as itself. The sign extension is
/// the same shift pair `emit_int_mad` uses on its packed operand, for the same reason: those two
/// already agree on how a 16-bit half is widened, and a third rule here would be a third answer.
pub(super) fn emit_pack_from_int(
    body: &mut Dest,
    instr: &Instr,
    dest: &Operand,
    mask: [bool; 4],
    bits: u8,
    signed: bool,
    norm: bool,
) -> Option<()> {
    debug_assert!(bits == 16 || bits == 8, "only the 16- and 8-bit widths decode to this op");
    let s1 = instr.srcs.first()?;
    let dp = Prec::of(instr);
    // The normalized form's divisor: the integer's full positive range (see `Op::PackFromInt`).
    let range = if signed { (1u32 << (bits - 1)) - 1 } else { (1u32 << bits) - 1 };
    for c in 0..4 {
        if !mask[c] {
            continue;
        }
        let sel = s1.swizzle[c] as u32;
        let elems_per_reg = 32 / bits as u32;
        let reg = format!("{}[{}]", bank_prefix(s1.bank)?, s1.index as u32 + sel / elems_per_reg);
        let lo = (sel % elems_per_reg) * bits as u32;
        let half = raw_elem_expr(&reg, lo, bits as u32, signed);
        let e = format!("f32({half})");
        let e = match (norm, signed) {
            (true, true) => format!("max({e} / {range}.0, -1.0)"),
            (true, false) => format!("({e} / {range}.0)"),
            (false, _) => e,
        };
        let e = if s1.neg { format!("(-{e})") } else { e };
        let e = if s1.abs { format!("abs({e})") } else { e };
        body.store(dest, c, &e, dp)?;
    }
    Some(())
}

/// Widen a C10 component to the destination float: field `sel` of the operand's ONE register,
/// bits `[10 * sel, 10 * sel + 10)`, sign-extended and divided by 256 - see [`Op::PackFromC10`]
/// for the measured layout and scale. The sign extension is `raw_elem_expr`'s shift pair, the
/// same one the integer widen uses.
pub(super) fn emit_pack_from_c10(body: &mut Dest, instr: &Instr, dest: &Operand, mask: [bool; 4]) -> Option<()> {
    let s1 = instr.srcs.first()?;
    let dp = Prec::of(instr);
    let reg = format!("{}[{}]", bank_prefix(s1.bank)?, s1.index);
    for c in 0..4 {
        if !mask[c] {
            continue;
        }
        let sel = s1.swizzle[c] as u32;
        // The decoder refuses a selector of 3; a constant selector names no field at all.
        if sel > 2 {
            return None;
        }
        let e = format!("(f32({}) / 256.0)", raw_elem_expr(&reg, sel * 10, 10, true));
        let e = if s1.neg { format!("(-{e})") } else { e };
        let e = if s1.abs { format!("abs({e})") } else { e };
        body.store(dest, c, &e, dp)?;
    }
    Some(())
}

/// A 16-bit integer VPCK whose destination is 16-bit too: a swizzled copy of HALVES.
///
/// Neither end converts, so this is the source reader of [`emit_pack_from_int`] and the
/// destination writer of [`emit_pack_to_int`]'s 16-bit branch with no arithmetic between them.
/// The bits are moved unsigned because at equal widths the pattern does not depend on the
/// labels: a sign is applied by whoever WIDENS a half later, and applying one here would
/// sign-extend into the partner half's bits and destroy a value the shader reads back.
pub(super) fn emit_pack_int_copy(
    body: &mut Dest,
    instr: &Instr,
    dest: &Operand,
    mask: [bool; 4],
    bits: u8,
    dest_bits: u8,
    signed: bool,
) -> Option<()> {
    debug_assert!(bits == 16 || bits == 8, "only the 8- and 16-bit int widths decode to this op");
    debug_assert!(dest_bits == 16 || dest_bits == 8, "only the 8- and 16-bit int widths decode to this op");
    let s1 = instr.srcs.first()?;
    let elems_per_reg = 32 / bits as u32;
    // Only a WIDENING cast of a signed source moves a sign; equal widths and narrowing keep
    // bits, and the destination store masks the element to its own width.
    let extend = signed && dest_bits > bits;
    for c in 0..4 {
        if !mask[c] {
            continue;
        }
        let sel = s1.swizzle[c] as u32;
        // A TILE register's low bytes (`TILEXY`), admitted only under the sum proof; an element
        // past the register's own four would be the NEXT global, which nothing establishes.
        let reg = if matches!(s1.bank, Bank::Global) {
            if sel >= elems_per_reg {
                return None;
            }
            tile_u32_expr(s1)?
        } else {
            format!("{}[{}]", bank_prefix(s1.bank)?, s1.index as u32 + sel / elems_per_reg)
        };
        let lo = (sel % elems_per_reg) * bits as u32;
        let elem = raw_elem_expr(&reg, lo, bits as u32, extend);
        let elem = if extend { format!("bitcast<u32>({elem})") } else { elem };
        if dest_bits == 16 {
            body.store_raw_half(dest, c, &elem)?;
        } else {
            body.store_raw_byte(dest, c, &elem)?;
        }
    }
    Some(())
}

/// `idx[n] = src + addend` - load an index register for later register-INDIRECT addressing.
///
/// The source lane holds an integer bit pattern (it was produced by [`emit_pack_to_int`] and a
/// 16-bit shift), so it is read raw rather than through a float view.
pub(super) fn emit_load_index(
    body: &mut Dest,
    instr: &Instr,
    dest: &Operand,
    addend: i32,
    to_index: bool,
    stride: u8,
) -> Option<()> {
    let s1 = instr.srcs.first()?;
    let bank = bank_prefix(s1.bank)?;
    // The form whose sum goes to an ORDINARY REGISTER - see `Op::LoadIndex`. It addresses
    // nothing indirectly, so the index register's PAIR SCALE below does not apply: the
    // consuming IMAD32 multiplies this by the palette's own row stride.
    if !to_index {
        let dbank = bank_prefix(dest.bank)?;
        let mul = crate::link::index_load_multiplier().unwrap_or(stride as i32);
        let scaled = if mul == 1 {
            format!("i32({bank}[{}] & 0xffffu)", s1.index as u32)
        } else {
            format!("i32({bank}[{}] & 0xffffu) * {mul}i", s1.index as u32)
        };
        writeln!(body, "  {dbank}[{}] = bitcast<u32>({scaled} + {addend}i);", dest.index as u32)
            .ok();
        return Some(());
    }
    let reg = dest.index.min(1) as u32;
    // THE INDEX REGISTER COUNTS PAIRS OF REGISTERS, NOT REGISTERS.
    //
    // `idx = (src + addend) * 2`. Read as single registers, one title's particle-streak
    // program indexes its corner table at `src*2 + 21 + 14` = SA 35..45 - which is the TAIL of
    // the default uniform container, then the DATA container's uniform-buffer POINTERS. A
    // pointer used as a texcoord weight is a texture coordinate in the millions, and the draw
    // came out as a full-screen neon moire (`1a8667f6685d5f47`, capsule 177 of
    // `caps869b`) [[vitars-a-region-clip-outlives-its-scene]].
    //
    // The scale is not fitted, it is the only one that closes. That program's literal block
    // holds EIGHT one-hot `vec4`s at SA 56..88 - the corner selection table for a quad. Under
    // `*2` the two indexed dots read SA `56 + 4c` and `72 + 4c` for corner `c`, which is
    // (umin,vmin) (umin,vmax) (umax,vmax) (umax,vmin): a quad's winding, using the table
    // exactly once end to end with no overrun. A search over every corner step and every base
    // in the bank returns that solution and NO other.
    writeln!(
        body,
        "  idx[{reg}] = (i32({bank}[{}] & 0xffffu) + {addend}i) * {}i;",
        s1.index as u32,
        crate::module::index_register_scale()
    )
    .ok();
    Some(())
}

/// `elements` consecutive guest words from byte address `src0 + offset_bytes` into
/// consecutive destination registers, through the draw's bound MEMORY WINDOW.
///
/// The windows are bound as one `gxp_mem: array<vec4<u32>, N>` and resolved by ADDRESS
/// through the `gxp_mem_word` helper the module wrapper emits - see
/// [`crate::module::mem_window_helper`], which is where the layout and the address dispatch
/// are documented. The pointer register and the loaded values are raw 32-bit lanes (the
/// pointer was computed by the integer pipeline; the data's type is whatever the guest
/// stored), so everything here reads and writes the register file WITHOUT a float view.
///
/// A byte address that is not 4-aligned truncates to its containing word; the host refuses a
/// window (dropping the draw, reported) if its BASE is misaligned, and every in-shader offset
/// is a multiple of the 4-byte element size.
/// The name of the guest-memory-window binding a given STAGE reads through. One WGSL module
/// carries both when a pair loads memory in both stages, and they are different buffers -
/// bound from different GXM uniform-buffer tables - so they cannot share a name.
pub fn mem_binding_name(kind: ProgramKind) -> &'static str {
    match kind {
        ProgramKind::Vertex => "gxp_mem",
        _ => "gxp_fmem",
    }
}

/// A comment line [`uniform_gap`] leaves where a derivative is emitted inside a loop, which
/// [`with_derivative_directive`] turns into the module's `derivative_uniformity` directive.
pub const DERIVATIVE_IN_LOOP_MARKER: &str = "// gxp: derivative inside a loop";

/// Add `diagnostic(off, derivative_uniformity);` to a module that carries
/// [`DERIVATIVE_IN_LOOP_MARKER`] - at the top, where directives go.
pub fn with_derivative_directive(module: String) -> String {
    if module.contains(DERIVATIVE_IN_LOOP_MARKER) && !module.contains("derivative_uniformity") {
        format!("diagnostic(off, derivative_uniformity);
{module}")
    } else {
        module
    }
}

/// Move every global directive line (`diagnostic`, `enable`, `requires`) to the top of `module`, where WGSL requires it -
/// a pass that prepends declarations after [`with_derivative_directive`] would otherwise leave
/// it below them, and the device refuses the whole module.
pub fn hoist_diagnostics(module: &str) -> String {
    if !module.contains("diagnostic(") {
        return module.to_string();
    }
    // Every global directive, not only the diagnostic: a pass that locates "the end of the
    // directives" by a prefix test can mistake where it is once a diagnostic leads, and insert
    // declarations above an `enable` too.
    let is_directive = |l: &&str| {
        let t = l.trim_start();
        t.starts_with("diagnostic(") || t.starts_with("enable ") || t.starts_with("requires ")
    };
    let (dirs, rest): (Vec<&str>, Vec<&str>) = module.lines().partition(is_directive);
    let mut out = String::with_capacity(module.len() + 1);
    for l in dirs.iter().chain(rest.iter()) {
        out.push_str(l);
        out.push('\n');
    }
    out
}

/// The per-invocation LOCAL memory array a program's `ldl32`/`stl32` address - see
/// [`Op::LocalLoad`]. Declared per stage (linked modules) or at module scope (the standalone
/// wrappers), always zero-initialised, which is what WGSL gives a `var`.
pub const LOCAL_MEM_NAME: &str = "gxp_local";

/// Words in [`LOCAL_MEM_NAME`]. The hardware's per-thread area is sized by a program-header
/// field this parser does not read yet; the one program in any corpus that uses local memory
/// touches 9 words. An access past the array reads zero / is dropped, never traps.
pub const LOCAL_MEM_WORDS: u32 = 256;

/// A local access's byte address: `offset_bytes` plus the LOW 16 BITS of each register offset
/// (the upper half of such an offset is not a byte offset - in the one program that uses local
/// memory it is the same constant, the local area's size, on every offset).
pub(super) fn local_address<'a>(regs: impl Iterator<Item = &'a Operand>, offset_bytes: u32) -> Option<String> {
    let mut e = format!("{offset_bytes}u");
    for o in regs {
        let bank = bank_prefix(o.bank)?;
        write!(e, " + ({bank}[{}] & 0xffffu)", o.index as u32).ok()?;
    }
    Some(e)
}

pub(super) fn emit_mem_load(
    body: &mut Dest,
    instr: &Instr,
    dest: &Operand,
    elements: u8,
    offset_bytes: u32,
    index: usize,
    kind: ProgramKind,
) -> Option<()> {
    let src0 = instr.srcs.first()?;
    let ptr_bank = bank_prefix(src0.bank)?;
    let dest_bank = bank_prefix(dest.bank)?;
    // The GUEST address of the first element, in its OWN BLOCK.
    //
    // The name carries the instruction index, which is unique within a stream and NOT
    // across streams: the secondary and primary programs are emitted separately, each
    // numbered from zero, and concatenated into one function (see `block`). A program that
    // loads from BOTH - which is what a title doing skinning on top of a pointer-chased
    // uniform buffer does - then declares `gxp_a8` twice in one body, the module fails to
    // parse with "redefinition of gxp_a8", Vulkan refuses the pipeline, and every draw using
    // it is dropped. So the defect surfaces as missing geometry and says nothing about
    // names. The `let` is read only by the stores right below it, so a block scopes it
    // with nothing else to change.
    // Any REGISTER-supplied byte offsets the instruction carries, added to the pointer. The
    // decoder puts them in `srcs` after the pointer; they hold an integer BYTE displacement
    // the guest's own integer pipeline computed (`index * stride + base`), so they are read
    // raw, exactly as the pointer is, with no float view.
    // A REGISTER OFFSET IS 16 BITS WIDE. This is the whole of one title's particle
    // corruption, and the population it is decided against is ONE program shape.
    //
    // THE FINDING. A SubUV particle program computes `pa[8] = int16(SubUVIndices.x) * 16 +
    // sa[88]` and loads `mem[sa[38] + pa[8]]`, where `sa[88]` is a CONTAINER LITERAL holding
    // `0x00010000`. Its window is `SubUVExtents`, declared 32 float4s = 512 bytes, indexed
    // 0..32 - so every displacement the buffer can want is `0..496` and the literal's
    // `0x10000` is one bit ABOVE that range. Read full-width, a run reported **192 of 208
    // guest-memory reads landing in NO bound window and reading ZERO**, every one missing by
    // exactly `0x10000`, and the particle quads it feeds painted the saturated masses and the
    // screen-length streaks that stood as this title's open picture defect for sessions.
    //
    // THE GUEST'S OWN MEMORY SETTLES IT, and it was asked rather than reasoned about.
    // `VITARS_GXP_MEM_PEEK=10000` prints the words at a window's base and at base+0x10000:
    // at the BASE they are `SubUVExtents` exactly (0.2930, 0.6680, 0.3047, 0.8789 - UV extents
    // in 0..1); at +0x10000 every word is ZERO, on every particle program in the title. The
    // data is where this renderer puts the window, so the addend cannot be a byte displacement.
    //
    // AND THE OPERAND IS NOT SHARED WITH ANYTHING ELSE. `mem_load_register_offsets_and_
    // what_computes_them` (tests/corpus.rs) enumerates every 0xE8 load carrying a register
    // offset across every captured corpus: **there is exactly ONE**, this one. The golf title's
    // programs - the ones that do 32-bit address arithmetic in an IMAD32 - put the whole
    // ADDRESS in `src0` (`mem[pa[7]]`, base and all), not in an offset, so their arithmetic
    // never passes through here and cannot be narrowed by this. A 2026-09-07 note recorded the
    // narrowing as REFUTED because "some other program's offset legitimately exceeds 65535";
    // no such program exists in any corpus, and that reading is retired.
    //
    // Kept as an arm (`VITARS_GXP_MEM_OFFSET16=0` restores the full-width read) because the
    // rule rests on one program shape plus the guest's memory rather than on a published field
    // width, and an A/B that needs a rebuild is one nobody takes.
    let narrow = crate::link::arm_on(crate::link::MEM_OFFSET16_ARM);
    let mut reg_offsets = String::new();
    for o in instr.srcs.iter().skip(1) {
        let bank = bank_prefix(o.bank)?;
        let idx = o.index as u32;
        if narrow {
            write!(reg_offsets, " + ({bank}[{idx}] & 0xffffu)").ok()?;
        } else {
            write!(reg_offsets, " + {bank}[{idx}]").ok()?;
        }
    }
    writeln!(body, "  {{").ok()?;
    writeln!(
        body,
        "    let gxp_a{index}: u32 = {ptr_bank}[{}] + {offset_bytes}u{reg_offsets};",
        src0.index as u32
    )
    .ok()?;
    for k in 0..elements as u32 {
        writeln!(
            body,
            "    {dest_bank}[{}] = {}_word(gxp_a{index} + {}u);",
            dest.index as u32 + k,
            mem_binding_name(kind),
            k * 4
        )
        .ok()?;
    }
    writeln!(body, "  }}").ok()?;
    Some(())
}

/// `dest.c = src1.c * src2.c + src3.c` (multiply-add).
pub(super) fn emit_mad(body: &mut Dest, instr: &Instr, dest: &Operand, mask: [bool; 4]) -> Option<()> {
    let (s1, s2, s3) = (instr.srcs.first()?, instr.srcs.get(1)?, instr.srcs.get(2)?);
    let p = Prec::of(instr);
    for c in 0..4 {
        if !mask[c] {
            continue;
        }
        let e = format!(
            "{} * {} + {}",
            src_channel(s1, c, p)?,
            src_channel(s2, c, p)?,
            src_channel(s3, c, p)?
        );
        body.store(dest, c, &e, p)?;
    }
    Some(())
}

/// Conditional move (VMOVC): `dest.c = select(src2.c, src1.c, test(src0.c, 0))` per written
/// channel. `srcs` is `[src1 (true), src2 (false), src0 (test)]`; the WGSL `select(f, t,
/// cond)` returns `t` when `cond` is true, matching "src1 when the compare holds".
pub(super) fn emit_cmov(body: &mut Dest, instr: &Instr, dest: &Operand, mask: [bool; 4], test: CompareMethod) -> Option<()> {
    let (s1, s2, s0) = (instr.srcs.first()?, instr.srcs.get(1)?, instr.srcs.get(2)?);
    let p = Prec::of(instr);
    for c in 0..4 {
        if !mask[c] {
            continue;
        }
        let cond = compare_zero_expr(&src_channel(s0, c, p)?, test);
        let e = format!("select({}, {}, {cond})", src_channel(s2, c, p)?, src_channel(s1, c, p)?);
        body.store(dest, c, &e, p)?;
    }
    Some(())
}

/// The WGSL boolean expression testing scalar `a` against zero per the VMOVC compare method.
pub(super) fn compare_zero_expr(a: &str, test: CompareMethod) -> String {
    let op = match test {
        CompareMethod::EqZero => "==",
        CompareMethod::NeZero => "!=",
        CompareMethod::LtZero => "<",
        CompareMethod::LteZero => "<=",
    };
    format!("({a} {op} 0.0)")
}



/// Append an instruction's emitted statements to `body`, gated on its predicate register.
/// `Raw` should not reach emit - the decoder either resolves a predicate to
/// Always/IfP/IfNotP or blocks the instruction - so a leftover raw predicate is a hard
/// failure rather than a dropped condition.
pub(super) fn finish_predicated(
    body: &mut String,
    instr: &Instr,
    stmts: &str,
    index: usize,
) -> Result<(), EmitError> {
    match instr.pred {
        Predicate::Always => body.push_str(stmts),
        Predicate::IfP(n) => {
            writeln!(body, "  if (p[{n}]) {{").ok();
            body.push_str(stmts);
            writeln!(body, "  }}").ok();
        }
        Predicate::IfNotP(n) => {
            writeln!(body, "  if (!p[{n}]) {{").ok();
            body.push_str(stmts);
            writeln!(body, "  }}").ok();
        }
        Predicate::Raw(_) => {
            return Err(EmitError::Blocked {
                index,
                byte_offset: index * 8,
                reason: "unresolved predicate encoding reached emit",
                raw: instr.raw,
            })
        }
    }
    Ok(())
}

/// Emit a test -> predicate (VTST, group 0x48): evaluate the ALU per channel, compare each
/// result against zero, reduce the four booleans, and assign the single bit to `p[pdst]`.
///
/// The bitwise family works on the raw 32-bit lane, so its result is compared as an INTEGER
/// against zero; the float families compare as floats at the instruction's precision. With
/// `write_back` the raw ALU result is also stored to the destination, exactly as the encoding
/// says - so the instruction can double as an ALU op rather than silently losing that write.
pub(super) fn emit_test(
    body: &mut Dest,
    instr: &Instr,
    dest: Option<&Operand>,
    alu: TestAlu,
    cmp: TestCmp,
    reduce: TestReduce,
    pdst: u8,
    write_back: bool,
    kind: ProgramKind,
) -> Option<()> {
    let (s1, s2) = (instr.srcs.first()?, instr.srcs.get(1)?);
    let p = Prec::of(instr);
    let op = match cmp {
        TestCmp::Eq => "==",
        TestCmp::Ne => "!=",
        TestCmp::Lt => "<",
        TestCmp::Le => "<=",
        TestCmp::Gt => ">",
        TestCmp::Ge => ">=",
    };
    // Which channels the reduction actually needs: a SELECT reads one, ANDALL/ORALL read all
    // four. Evaluating only those keeps the emitted body proportional to the work the
    // hardware's reduction observes.
    let channels: Vec<usize> = match reduce {
        TestReduce::Channel(c) => vec![(c as usize).min(3)],
        _ => (0..4).collect(),
    };
    // The BITWISE family tests the raw 32-bit lane, so its operands are read as u32 (not
    // through the float channel reader) and the comparison against zero is integer. Its banks
    // differ too - an inline immediate and a hardware register only ever appear here - so it
    // is resolved BEFORE the float path touches the operands.
    let raw = |o: &Operand| -> Option<String> {
        if matches!(o.bank, Bank::Constant) {
            let bank = if o.swizzle[0] == 1 { &CNST6_F32_BANK1 } else { &CNST6_F32_BANK0 };
            return Some(format!("{:#010x}u", bank[(o.index & 0x3f) as usize]));
        }
        // An inline integer literal the group assembled (the flag-bit mask).
        if matches!(o.bank, Bank::Immediate) {
            return Some(format!("{}u", o.index as u32));
        }
        // A hardware register: only the established ones materialise, and `emit_instr` has
        // already hard-failed on any other, so `None` here is a belt-and-braces refusal
        // rather than the reporting path.
        if matches!(o.bank, Bank::Global) {
            return global_u32_expr(o, kind);
        }
        Some(format!("{}[{}]", bank_prefix(o.bank)?, o.index as u32))
    };
    // VDP's one sum, the value EVERY channel of the result holds - see `TestAlu::Dot`. Formed
    // exactly as `emit_dot` forms the ALU group's own dot, so the two agree term for term.
    let dot = |p: Prec| -> Option<String> {
        let terms: Option<Vec<String>> =
            (0..4).map(|c| Some(format!("{} * {}", src_channel(s1, c, p)?, src_channel(s2, c, p)?))).collect();
        Some(format!("({})", terms?.join(" + ")))
    };
    let mut bools = Vec::with_capacity(channels.len());
    for &c in &channels {
        if matches!(alu, TestAlu::Dot) {
            bools.push(format!("({} {op} 0.0)", dot(p)?));
            continue;
        }
        if matches!(alu, TestAlu::BitAnd) {
            // The AND must be parenthesised: WGSL binds the equality operators TIGHTER than
            // `&`, so `a & b != 0u` parses as `a & (b != 0u)` and fails to validate (u32 vs
            // bool). Do not "simplify" these parentheses away.
            bools.push(format!("(({} & {}) {op} 0u)", raw(s1)?, raw(s2)?));
            continue;
        }
        // SHIFT LEFT, the same raw unsigned 32-bit lane. The decoder has already refused any
        // amount that is not an inline immediate below 32, so this shift is always in WGSL's
        // defined range - there is no clamp here because there is nothing to clamp. The
        // comparison is against `0u` for the same reason the AND above is: the family's
        // operands are UNSIGNED, so `0x80000000` is a large positive number. Comparing it as
        // a signed integer instead flips exactly the case the corpus encodes.
        if matches!(alu, TestAlu::BitShl) {
            bools.push(format!("(({} << {}) {op} 0u)", raw(s1)?, raw(s2)?));
            continue;
        }
        // The INTEGER family reads its operands as the raw 32-bit lane, signed, exactly as the
        // 8-bit family reads its as four unorm bytes - see `TestAlu::IntSub`. Parenthesised for
        // the same precedence reason the bitwise arm is.
        if matches!(alu, TestAlu::IntSub) {
            bools.push(format!(
                "((bitcast<i32>({}) - bitcast<i32>({})) {op} 0)",
                raw(s1)?,
                raw(s2)?
            ));
            continue;
        }
        // The 8-bit family reads its operands as four unorm BYTES of one register, not as a
        // float lane. Taking the instruction's own precision here instead would read the flag
        // register 0x00000001 as an f32 denormal, compare it equal to zero, and turn the alpha
        // test it gates into a no-op that draws every cut-out texel.
        let p = if matches!(alu, TestAlu::Fx8Sub) { Prec::Fx8 } else { p };
        let (a, b) = (src_channel(s1, c, p)?, src_channel(s2, c, p)?);
        let value = match alu {
            TestAlu::Add => format!("({a} + {b})"),
            TestAlu::Sub | TestAlu::Fx8Sub => format!("({a} - {b})"),
            TestAlu::Mul => format!("({a} * {b})"),
            // Resolved above - the raw-lane paths and the dot never reach here.
            TestAlu::BitAnd | TestAlu::BitShl | TestAlu::IntSub | TestAlu::Dot => {
                unreachable!("raw-lane and dot tests resolved before the per-channel path")
            }
            // VTSTMSK's decoder is the only producer of this family; VTST cannot reach it.
            TestAlu::IntSub16U => return None,
        };
        bools.push(format!("({value} {op} 0.0)"));
    }
    let expr = match reduce {
        TestReduce::Channel(_) => bools.remove(0),
        TestReduce::AndAll => bools.join(" && "),
        TestReduce::OrAll => bools.join(" || "),
    };
    writeln!(body, "  p[{pdst}] = {expr};").ok();

    // `test_wben`: the ALU result also lands in the destination register, on every channel the
    // write mask selects.
    if write_back {
        let dest = dest?;
        for c in 0..4 {
            if !instr.write_mask[c] {
                continue;
            }
            let wp = if matches!(alu, TestAlu::Fx8Sub) { Prec::Fx8 } else { p };
            let (a, b) = (src_channel(s1, c, wp)?, src_channel(s2, c, wp)?);
            let value = match alu {
                TestAlu::Add => format!("({a} + {b})"),
                TestAlu::Sub | TestAlu::Fx8Sub => format!("({a} - {b})"),
                TestAlu::Mul => format!("({a} * {b})"),
                TestAlu::Dot => dot(wp)?,
                // A raw-lane write-back is not modelled in the float store path; the corpus
                // has no such instruction, so refusing is exact rather than restrictive.
                TestAlu::BitAnd | TestAlu::BitShl | TestAlu::IntSub | TestAlu::IntSub16U => {
                    return None
                }
            };
            body.store(dest, c, &value, wp)?;
        }
    }
    Some(())
}


/// GATHER4 with bilinear coefficients ([`Op::TexGather`], group 0xE0 `sb_mode == 3`).
///
/// The instruction produces SIX registers from one 2x2 texel footprint:
///
/// ```text
///   dest + 0 .. 3   the four gathered texels, in the platform's own gather order
///   dest + 4 .. 5   four F16 bilinear coefficients, packed two per register
/// ```
///
/// # Where the coefficient base comes from
/// The reference states only that the coefficients follow "at `dest.num + component_size`".
/// The corpus fixes the number: the golf title's shadow filter gathers a ONE-component depth
/// map into `r0` and the instruction two later dots the coefficients out of `r4` - so the four
/// gathered texels occupy four registers and the coefficients start after them. That is the
/// only sampler width this is decoded for (see `decode_shader`), so the two candidate readings
/// of "component_size" cannot disagree here.
///
/// # Which coefficient weights which texel
/// `textureGather` returns the footprint in the platform's order - the texels at `(x0,y1)`,
/// `(x1,y1)`, `(x1,y0)`, `(x0,y0)` relative to the same 2x2 a bilinear filter would take - and
/// `fract(uv * dims - 0.5)` is that filter's own pair of fractions, so the four bilinear
/// weights are determined once the pairing is.
///
/// The pairing is the one thing the instruction does not state, and the corpus's only consumer
/// is what settles it: the shadow filter reduces the gathered comparisons with
/// `dot(mask.wzyx, coeff.xyzw)`, i.e. it pairs coefficient `k` with gathered texel `3 - k`. A
/// compiler that emitted that swizzle knew the hardware's coefficient order is the REVERSE of
/// its gather order, so the coefficients are written in reverse footprint order below. Both
/// halves are emitted here from the same footprint, so the pairing is self-consistent whatever
/// absolute order the platform's gather uses - what the swizzle fixes is which weight goes with
/// which texel, and getting that wrong would mis-weight the filter within a single texel rather
/// than change what it samples.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_tex_gather(
    body: &mut Dest,
    instr: &Instr,
    dest: &Operand,
    unit: u8,
    coords: u8,
    coord_half: bool,
    index: usize,
    kind: ProgramKind,
) -> Option<()> {
    // The decoder refuses every other dimensionality; this keeps the emitter honest if that
    // ever changes without a footprint rule to go with it.
    if coords != 2 {
        return None;
    }
    let (tex, samp) = sampler_names(kind, unit);
    let coord = instr.srcs.first()?;
    let cp = if coord_half { Prec::F16 } else { Prec::F32 };
    let (cx, cy) = (src_channel(coord, 0, cp)?, src_channel(coord, 1, cp)?);
    let uv = format!("_guv{index}");
    let g = format!("_g{index}");
    let f = format!("_gf{index}");
    writeln!(body, "  let {uv} = vec2<f32>({cx}, {cy});").ok();
    writeln!(body, "  let {g} = textureGather(0u, {tex}, {samp}, {uv});").ok();
    writeln!(
        body,
        "  let {f} = fract({uv} * vec2<f32>(textureDimensions({tex}, 0u)) - vec2<f32>(0.5));"
    )
    .ok();
    const COMP: [&str; 4] = ["x", "y", "z", "w"];
    for c in 0..4 {
        body.store(dest, c, &format!("{g}.{}", COMP[c]), Prec::F32)?;
    }
    // The coefficients live four registers past the gathered texels, and they are F16 - two to
    // a register - which is how four of them fit in the two the consumer reads as one vec4.
    let coeff = Operand::plain(dest.bank, dest.index.checked_add(4)?, dest.bank_sel);
    let weights = [
        format!("((1.0 - {f}.x) * (1.0 - {f}.y))"),
        format!("({f}.x * (1.0 - {f}.y))"),
        format!("({f}.x * {f}.y)"),
        format!("((1.0 - {f}.x) * {f}.y)"),
    ];
    for (c, w) in weights.iter().enumerate() {
        // Slots 4..8: this is the SECOND group of stores from one instruction, and the first
        // four already hold `g0..g3` - see `Dest::store_in_slot`.
        body.store_in_slot(&coeff, c, c + 4, w, Prec::F16)?;
    }
    Some(())
}

/// VTSTMSK ([`Op::TestMask`]): the same per-channel `alu(src1, src2)` compared against zero as
/// [`emit_test`], written out as one NUMERIC value per channel instead of reduced to a
/// predicate bit.
///
/// Two forms reach here and the decoder refuses every other, because they are the only two
/// whose written value is agreed by both readings of the mask field (see `decode_grp_test_mask`):
///
/// * the FLOAT families with the numeric form - four channels of `1.0` / `0.0`;
/// * the UNSIGNED 16-BIT integer family with the precision-mask form - ONE channel of
///   `0xFFFF` / `0x0000`, written as a raw lane.
///
/// The integer form goes nowhere near the float channel reader. Its operands are whole raw
/// lanes, and putting one through a float view would read a small integer as a denormal - the
/// same near-miss [`TestAlu::Fx8Sub`] and [`TestAlu::IntSub`] exist to avoid.
pub(super) fn emit_test_mask(
    body: &mut Dest,
    instr: &Instr,
    dest: &Operand,
    alu: TestAlu,
    cmp: TestCmp,
    byte_mask: bool,
    kind: ProgramKind,
) -> Option<()> {
    let (s1, s2) = (instr.srcs.first()?, instr.srcs.get(1)?);
    let p = Prec::of(instr);
    let op = match cmp {
        TestCmp::Eq => "==",
        TestCmp::Ne => "!=",
        TestCmp::Lt => "<",
        TestCmp::Le => "<=",
        TestCmp::Gt => ">",
        TestCmp::Ge => ">=",
    };
    // THE UNSIGNED 16-BIT INTEGER FORM: ONE CHANNEL, A RAW LANE, `0xFFFF` OR `0x0000`.
    //
    // The comparison is done on the low 16 bits of each raw lane, which is what makes the
    // width load-bearing: two lanes differing only above bit 15 are EQUAL to the device and
    // would not be to a 32-bit compare. The subtract is expressed as the equality it is - the
    // relation is `== 0` and `a - b == 0` iff `a == b` - so unsigned wraparound cannot enter.
    if matches!(alu, TestAlu::IntSub16U) {
        // Only the `== 0` / `!= 0` relations are established for this form: an ordered
        // relation would additionally need the SIGNEDNESS of the compare pinned, and the one
        // reading that describes signed integer masks is uncorroborated.
        let eq = match cmp {
            TestCmp::Eq => "==",
            TestCmp::Ne => "!=",
            _ => return None,
        };
        let raw = raw_lane_expr(s1, kind)?;
        let raw2 = raw_lane_expr(s2, kind)?;
        // Channel x only - the decoder's write mask says so and the reference derives the
        // count from the ALU family. `store_raw` because the lane holds an integer bit
        // pattern: going through the float store would bitcast it and change the bits.
        body.store_raw(
            dest,
            0,
            &format!("select(0u, 0xffffu, ((({raw}) & 0xffffu) {eq} (({raw2}) & 0xffffu)))"),
        )?;
        return Some(());
    }
    let mut bytes: Vec<String> = Vec::new();
    for c in 0..4 {
        let (a, b) = (src_channel(s1, c, p)?, src_channel(s2, c, p)?);
        let value = match alu {
            TestAlu::Add => format!("({a} + {b})"),
            TestAlu::Sub => format!("({a} - {b})"),
            TestAlu::Mul => format!("({a} * {b})"),
            // The decoder does not produce these for this group; refusing keeps the emitter
            // from inventing a raw-lane mask if that ever changes.
            TestAlu::Fx8Sub
            | TestAlu::BitAnd
            | TestAlu::BitShl
            | TestAlu::IntSub
            | TestAlu::IntSub16U
            | TestAlu::Dot => return None,
        };
        if byte_mask {
            bytes.push(format!("select(0u, {:#x}u, ({value} {op} 0.0))", 0xffu32 << (8 * c)));
        } else {
            body.store(dest, c, &format!("select(0.0, 1.0, ({value} {op} 0.0))"), p)?;
        }
    }
    // The 8-BIT-MASK form: channel c's answer is byte c of ONE register, `0xFF` or `0x00` - see
    // `decode_grp_test_mask`. A raw store, because the register holds a bit pattern that the
    // byte-wise conditional move after it reads byte by byte.
    if byte_mask {
        body.store_raw(dest, 0, &format!("({})", bytes.join(" | ")))?;
    }
    Some(())
}

/// One operand read as its RAW 32-bit lane, for the integer/bitwise test families.
///
/// Shared by [`emit_test`] and [`emit_test_mask`] so the two cannot drift: the banks that only
/// ever appear on a raw-lane operand - an assembled inline immediate, a constant-bank entry,
/// and the hardware GLOBAL registers - each need their own spelling, and a family that read
/// one of them through the float path would read a small integer as a denormal.
pub(super) fn raw_lane_expr(o: &Operand, kind: ProgramKind) -> Option<String> {
    if matches!(o.bank, Bank::Constant) {
        let bank = if o.swizzle[0] == 1 { &CNST6_F32_BANK1 } else { &CNST6_F32_BANK0 };
        return Some(format!("{:#010x}u", bank[(o.index & 0x3f) as usize]));
    }
    if matches!(o.bank, Bank::Immediate) {
        return Some(format!("{}u", o.index as u32));
    }
    if matches!(o.bank, Bank::Global) {
        return global_u32_expr(o, kind);
    }
    Some(format!("{}[{}]", bank_prefix(o.bank)?, o.index as u32))
}

/// Dot product: a scalar `src1 . src2` over `components` channels, broadcast to every
/// written destination channel.
pub(super) fn emit_dot(body: &mut Dest, instr: &Instr, dest: &Operand, mask: [bool; 4], components: u8) -> Option<()> {
    let (s1, s2) = (instr.srcs.first()?, instr.srcs.get(1)?);
    let p = Prec::of(instr);
    let n = (components as usize).clamp(1, 4);
    let mut terms = Vec::new();
    for c in 0..n {
        terms.push(format!("{} * {}", src_channel(s1, c, p)?, src_channel(s2, c, p)?));
    }
    let expr = format!("({})", terms.join(" + "));
    for c in 0..4 {
        if !mask[c] {
            continue;
        }
        body.store(dest, c, &expr, p)?;
    }
    Some(())
}

/// Texture sample: `dest.xyzw = textureSample(t{unit}, s{unit}, coord)`. The coordinate is
/// `srcs[0]`, read as `coords` components (1D pads Y to 0); the bound texture+sampler are
/// the module-scope `t{unit}`/`s{unit}` bindings the pipeline builder wires. The sampled
/// RGBA is written to the destination's four channels.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_tex(
    body: &mut Dest,
    instr: &Instr,
    dest: &Operand,
    unit: u8,
    coords: u8,
    coord_half: bool,
    lod: TexLod,
    index: usize,
    kind: ProgramKind,
    hoisted: Option<&str>,
) -> Option<()> {
    const COMP: [&str; 4] = ["x", "y", "z", "w"];
    let dp = Prec::of(instr);
    // Sampled already, above the conditional that holds this instruction - see the hoist in
    // `emit_instr`. Only the write-back is left here.
    if let Some(tmp) = hoisted {
        for c in 0..4 {
            body.store(dest, c, &format!("{tmp}.{}", COMP[c]), dp)?;
        }
        return Some(());
    }
    let tmp = format!("_tex{index}");
    let call = tex_call(instr, unit, coords, coord_half, lod, kind)?;
    writeln!(body, "  let {tmp} = {call};").ok();
    for c in 0..4 {
        body.store(dest, c, &format!("{tmp}.{}", COMP[c]), dp)?;
    }
    Some(())
}

/// The WGSL expression for fragment sampler unit `unit`'s TEXTURE LOD bias, in mip levels: the
/// per-draw lane the renderer fills from the bound texture's control word (`lod_bias`, raw 0..63,
/// `(raw - 31) / 8` levels). Texture state, not program state - one program draws the same layer
/// sharp and blurred by binding it with different biases, which is how a depth-of-field title
/// blurs its background: left out, every tap of its blur reads the sharp base level and the
/// out-of-focus layers become rows of hard-edged copies.
pub(crate) fn texture_bias(unit: u8) -> String {
    format!("gxp_depth.tex_bias[{}][{}]", unit / 4, unit % 4)
}

/// Drop the texture's own LOD-bias term from every sample of a unit in `zero_bias_units`
/// (bit `u` = unit `u`), whose bound bias the caller established is exactly zero: an
/// implicit sample spells plain `textureSample`, and a guest-biased sample keeps only the
/// guest's term. The body is emitted from the program alone, before any binding is known,
/// so the term stands in the text as [`texture_bias`]'s lane and this is where the draw's
/// knowledge lands. Only the two spellings [`tex_call`] makes are rewritten - the lane
/// whole as the bias argument, or ` + lane` closing it; the guest's own term is a register
/// read and cannot spell the lane, so no other text can match. A call that matches neither
/// stands exactly as emitted.
pub(crate) fn elide_zero_texture_bias(body: &str, zero_bias_units: u64) -> String {
    const CALL: &str = "textureSampleBias(t";
    if zero_bias_units == 0 || !body.contains(CALL) {
        return body.to_string();
    }
    let mut out = String::with_capacity(body.len());
    let mut rest = body;
    while let Some(at) = rest.find(CALL) {
        let call = &rest[at..];
        // The unit is the digits between the `t` and the comma that ends the first argument.
        let unit_end = CALL.len()
            + call[CALL.len()..]
                .find(|c: char| !c.is_ascii_digit())
                .unwrap_or(call.len() - CALL.len());
        let unit: Option<u8> = call[CALL.len()..unit_end].parse().ok();
        // The call's closing parenthesis, by balance: the coordinate constructor and a
        // projective divide nest inside it.
        let mut depth = 0usize;
        let mut close = None;
        for (i, c) in call.char_indices() {
            match c {
                '(' => depth += 1,
                ')' => {
                    depth -= 1;
                    if depth == 0 {
                        close = Some(i);
                        break;
                    }
                }
                _ => {}
            }
        }
        let rewritten = match (unit, close) {
            (Some(unit), Some(close))
                if unit < 64 && zero_bias_units & (1u64 << unit) != 0 =>
            {
                let lane = texture_bias(unit);
                let inner = &call[..close];
                if let Some(head) = inner.strip_suffix(&format!(", {lane}")) {
                    Some(format!("textureSample{}", &head["textureSampleBias".len()..]))
                } else {
                    inner
                        .strip_suffix(&format!(" + {lane}"))
                        .map(str::to_string)
                }
                .map(|text| (text, close))
            }
            _ => None,
        };
        match rewritten {
            Some((text, close)) => {
                out.push_str(&rest[..at]);
                out.push_str(&text);
                rest = &call[close..];
            }
            None => {
                out.push_str(&rest[..at + CALL.len()]);
                rest = &call[CALL.len()..];
            }
        }
    }
    out.push_str(rest);
    out
}

/// The sample call [`emit_tex`] makes, as WGSL text - `FUNC(tex, samp, vecK<f32>(...)EXTRA)`.
pub(super) fn tex_call(instr: &Instr, unit: u8, coords: u8, coord_half: bool, lod: TexLod, kind: ProgramKind) -> Option<String> {
    let (tex, samp) = sampler_names(kind, unit);
    let coord = instr.srcs.first()?;
    // The coordinate and the result carry INDEPENDENT precisions (`src0_type` vs
    // `fconv_type`): a shader routinely computes an F16 UV and asks for an F16 result, but
    // either can be F32, and reading the coordinate at the wrong width samples garbage.
    let cp = if coord_half { Prec::F16 } else { Prec::F32 };
    let cx = src_channel(coord, 0, cp)?;
    // 3-component samples (3D/cube) pass a vec3 direction/coordinate; 1D/2D pass a vec2
    // (1D pads Y to 0). The bound-texture type (2d/3d/cube) is chosen at pipeline-build.
    // The mip level, when the encoding supplies one. It is a scalar read at F32 (see the
    // decoder's note) and selects the WGSL sample variant.
    // A FRAGMENT sample whose LOD the hardware computes also takes the TEXTURE's own LOD bias
    // (see [`texture_bias`]); a vertex sample has no implicit LOD to bias.
    let tex_bias = matches!(kind, ProgramKind::Fragment).then(|| texture_bias(unit));
    // A vertex fetch has no quad derivatives for an implicit
    // LOD to come from, and WGSL's `textureSample`/
    // `textureSampleBias` are fragment-only: the hardware
    // reads the base level, biased by a bias operand when the
    // encoding supplies one, which is `textureSampleLevel`.
    let vertex = matches!(kind, ProgramKind::Vertex);
    let (func, extra) = match (lod, &tex_bias) {
        (TexLod::Implicit, None) if vertex => ("textureSampleLevel", ", 0.0".to_string()),
        (TexLod::Implicit, None) => ("textureSample", String::new()),
        (TexLod::Implicit, Some(b)) => ("textureSampleBias", format!(", {b}")),
        (TexLod::Bias, None) if vertex => (
            "textureSampleLevel",
            format!(", {}", src_channel(instr.srcs.get(1)?, 0, Prec::F32)?),
        ),
        (TexLod::Bias, b) => (
            "textureSampleBias",
            match b {
                Some(b) => format!(", {} + {b}", src_channel(instr.srcs.get(1)?, 0, Prec::F32)?),
                None => format!(", {}", src_channel(instr.srcs.get(1)?, 0, Prec::F32)?),
            },
        ),
        (TexLod::Level, _) => ("textureSampleLevel", format!(", {}", src_channel(instr.srcs.get(1)?, 0, Prec::F32)?)),
        // The gradient form supplies BOTH derivatives from src2, packed one after the other:
        // for a 2D sample components 0,1 are ddx and 2,3 are ddy (spec E0.4). They are
        // vectors of the same arity as the coordinate, so a 3D sample would take 3 and 3 -
        // the decoder blocks that case rather than guess where the second vector starts.
        (TexLod::Gradient, _) => {
            let g = instr.srcs.get(1)?;
            let (ddx0, ddx1) = (src_channel(g, 0, Prec::F32)?, src_channel(g, 1, Prec::F32)?);
            let (ddy0, ddy1) = (src_channel(g, 2, Prec::F32)?, src_channel(g, 3, Prec::F32)?);
            (
                "textureSampleGrad",
                format!(", vec2<f32>({ddx0}, {ddx1}), vec2<f32>({ddy0}, {ddy1})"),
            )
        }
    };
    Some(if coords >= 3 {
        let cy = src_channel(coord, 1, cp)?;
        let cz = src_channel(coord, 2, cp)?;
        format!("{func}({tex}, {samp}, vec3<f32>({cx}, {cy}, {cz}){extra})")
    } else {
        let cy = if coords >= 2 { src_channel(coord, 1, cp)? } else { "0.0".to_string() };
        format!("{func}({tex}, {samp}, vec2<f32>({cx}, {cy}){extra})")
    })
}

/// The 8-bit sum-of-products combiner ([`Op::Sop2`]), one statement per written channel:
///
/// ```text
///   dest.c = op_c( coeff1.c * src1.c , coeff2.c * src2.c )
/// ```
///
/// where `op_c` is the COLOUR operation for channels 0..2 and the ALPHA operation for channel
/// 3, and each coefficient comes from its selector (optionally one's-complemented). Everything
/// is read and written through [`Prec::Fx8`], so the arithmetic happens on `byte / 255` values
/// and lands back in the right byte of the destination register.
///
/// # The selector is a coefficient, and that is the whole instruction
/// `Zero` with the complement bit set is the coefficient 1, which makes the term a plain copy
/// of its source register. Reading the selector as "the operand is zero" instead makes this
/// instruction a constant and leaves the register it names doing nothing, which is how the
/// family read as unusable for several sessions. See [`SopFactor`].
///
/// `alpha_coeffs` is the plain group-0x80 form's SECOND coefficient pair, which channel 3 takes
/// in place of `coeffs` (see [`Op::Sop2`]); SOP2M has none.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_sop2(
    body: &mut Dest,
    instr: &Instr,
    dest: &Operand,
    mask: [bool; 4],
    color: SopOp,
    alpha: SopOp,
    coeffs: [(SopFactor, bool); 2],
    alpha_coeffs: Option<[(SopFactor, bool); 2]>,
) -> Option<()> {
    let (s1, s2) = (instr.srcs.first()?, instr.srcs.get(1)?);
    // The coefficient for channel `c`. An ALPHA selector broadcasts channel 3, which is what
    // makes "modulate by the source's alpha" one instruction.
    let coeff = |f: SopFactor, complement: bool, c: usize| -> Option<String> {
        let base = match f {
            SopFactor::Zero => "0.0".to_string(),
            SopFactor::Src1Color => src_channel(s1, c, Prec::Fx8)?,
            SopFactor::Src1Alpha => src_channel(s1, 3, Prec::Fx8)?,
            SopFactor::Src2Color => src_channel(s2, c, Prec::Fx8)?,
            SopFactor::Src2Alpha => src_channel(s2, 3, Prec::Fx8)?,
        };
        Some(if complement { format!("(1.0 - {base})") } else { base })
    };
    for c in 0..4 {
        if !mask[c] {
            continue;
        }
        let [(f1, f1_complement), (f2, f2_complement)] = match alpha_coeffs {
            Some(pair) if c == 3 => pair,
            _ => coeffs,
        };
        let t1 = format!("({} * {})", coeff(f1, f1_complement, c)?, src_channel(s1, c, Prec::Fx8)?);
        let t2 = format!("({} * {})", coeff(f2, f2_complement, c)?, src_channel(s2, c, Prec::Fx8)?);
        let op = if c == 3 { alpha } else { color };
        let expr = match op {
            SopOp::Add => format!("({t1} + {t2})"),
            SopOp::Sub => format!("({t1} - {t2})"),
            SopOp::Min => format!("min({t1}, {t2})"),
            SopOp::Max => format!("max({t1}, {t2})"),
        };
        body.store(dest, c, &expr, Prec::Fx8)?;
    }
    Some(())
}

/// Integer bitwise / shift on channel 0 only, operating on the 32-bit lane bit pattern:
/// `dest.x = bitcast<f32>(bitcast<u32>(src1.x) OP b)`, where `b` is the inline immediate or
/// `bitcast<u32>(src2.x)`. Shift amounts are masked to 31; ASR uses a signed shift.
/// Emit a group-0x15 IMAD32: `dest = src0 * src1 + src2`, scalar, over the 32-bit lane read as
/// an integer.
///
/// The register file is `array<u32>`, so this is the natural view and no bitcast is needed for
/// the UNSIGNED form. The signed form goes through `i32` for the multiply and the add - the two
/// differ on overflow, and WGSL defines both as wrapping, so the signedness has to be honoured
/// rather than let a `u32` multiply stand in.
///
/// Only channel 0 is written: the group carries no write mask, and the instruction is scalar.
pub(super) fn emit_int_mad(
    body: &mut Dest,
    instr: &Instr,
    dest: &Operand,
    signed: bool,
    bits: u8,
    src0_high: bool,
    src1_high: bool,
) -> Option<()> {
    // The decoder only produces 32 today and blocks the narrower widths by name; this keeps the
    // emitter honest if that ever changes without the emitter being taught the masking.
    if bits != 32 {
        return None;
    }
    // Each source is read as a raw lane. An IMMEDIATE source is materialised inline - it has no
    // register-file storage - which is the one case `bank_prefix` cannot spell.
    let raw = |o: &Operand| -> Option<String> {
        if matches!(o.bank, Bank::Immediate) {
            return Some(format!("{}u", o.index as u32));
        }
        // A hardware-constant source contributes its 32-bit table entry VERBATIM, the same way
        // the VBW emitter reads one: these groups are bit-pattern ops, so the entry is used as
        // stored rather than through a float view, and the channel-0 swizzle selector picks the
        // bank exactly as it does everywhere else.
        if matches!(o.bank, Bank::Constant) {
            let bank = if o.swizzle[0] == 1 { &CNST6_F32_BANK1 } else { &CNST6_F32_BANK0 };
            return Some(format!("{:#010x}u", bank[(o.index & 0x3f) as usize]));
        }
        if matches!(o.bank, Bank::Indexed) {
            return indexed_element(o, 0);
        }
        Some(format!("{}[{}]", bank_prefix(o.bank)?, o.index as u32))
    };
    // src0 IS ONE HALF OF A PACKED PAIR - see `Op::IntMad`. `src0_high` picks which, and
    // the half is widened to 32 bits before the multiply. The widening follows the
    // instruction's own `signed` flag; every value any corpus program puts through here is a
    // small non-negative array index, so the two widenings agree on all of them and this
    // corpus cannot separate them - the flag is the only statement available and it is used
    // rather than assumed away.
    let a0 = raw(instr.srcs.first()?)?;
    let a = match (signed, src0_high) {
        // A shift into the sign bit and an ARITHMETIC shift back is the sign extension; the
        // masks are the zero extension.
        (true, true) => format!("bitcast<u32>(bitcast<i32>({a0}) >> 16u)"),
        (true, false) => format!("bitcast<u32>((bitcast<i32>({a0}) << 16u) >> 16u)"),
        (false, true) => format!("({a0} >> 16u)"),
        (false, false) => format!("({a0} & 0xffffu)"),
    };
    // `src1_high` selects a 16-bit half of src1 the same way, and for the same reason: the
    // packed pair the multiplier reads a half of is wherever the compiler put it.
    //
    // A CLEAR BIT IS THE LOW HALF, NOT THE WHOLE REGISTER. This is a 16x16 multiply, and
    // the two readings differ only where src1's high half is non-zero - which is exactly a
    // PACKED PAIR, the case the select bit exists for. MEASURED (a baseball title, the pitcher's shadow
    // skinning, pairs 82529743a5ff9842 / 6faa30c99e818ce2, 2026-09-25): two bone indices packed
    // in one register, `pa[4] = 64 * (pa[3] >> 16) + base` for the high one and
    // `64 * pa[3] + base` for the low one - which added `64 * idx_hi << 16` to every low-bone
    // address (misses at base+0x05000000 = bone 20, base+0x07400000 = bone 29), read ZERO
    // matrices for 38-49% of the mesh's loads, and drew the shadow as two wedges fanning out
    // from the mound. `VITARS_GXP_IMAD_SRC1_WHOLE=1` is the old whole-register read.
    let b0 = raw(instr.srcs.get(1)?)?;
    let whole = crate::link::arm(crate::link::IMAD_SRC1_WHOLE_ARM).is_some_and(|v| v.trim() == "1");
    let b = match (signed, src1_high) {
        (_, false) if whole => b0,
        (true, false) => format!("bitcast<u32>((bitcast<i32>({b0}) << 16u) >> 16u)"),
        (false, false) => format!("({b0} & 0xffffu)"),
        (true, true) => format!("bitcast<u32>(bitcast<i32>({b0}) >> 16u)"),
        (false, true) => format!("({b0} >> 16u)"),
    };
    let c = raw(instr.srcs.get(2)?)?;
    let expr = if signed {
        format!("bitcast<u32>(bitcast<i32>({a}) * bitcast<i32>({b}) + bitcast<i32>({c}))")
    } else {
        format!("({a} * {b} + {c})")
    };
    writeln!(body, "  {}[{}] = {};", bank_prefix(dest.bank)?, dest.index as u32, expr).ok();
    Some(())
}

/// Emit a group-0x14 general I16MAD: `dest = s16(src0) * s16(src1) +/- s16(src2)` - see
/// [`Op::IntMad16`]. Each operand is a raw lane or an inline immediate, its low half
/// sign-extended; the 32-bit sum wraps.
pub(super) fn emit_int_mad16(body: &mut Dest, instr: &Instr, dest: &Operand, negate_src2: bool) -> Option<()> {
    let s16 = |o: &Operand| -> Option<String> {
        if matches!(o.bank, Bank::Immediate) {
            return Some(format!("{}i", o.index as i32));
        }
        let lane = format!("{}[{}]", bank_prefix(o.bank)?, o.index as u32);
        Some(format!("((bitcast<i32>({lane}) << 16u) >> 16u)"))
    };
    let a = s16(instr.srcs.first()?)?;
    let b = s16(instr.srcs.get(1)?)?;
    let c = s16(instr.srcs.get(2)?)?;
    let op = if negate_src2 { '-' } else { '+' };
    writeln!(
        body,
        "  {}[{}] = bitcast<u32>({a} * {b} {op} {c});",
        bank_prefix(dest.bank)?,
        dest.index as u32
    )
    .ok();
    Some(())
}

/// Emit a group-0x13 IMA8: per byte, `dest.b = src1.b * src2.b + src0.b`, wrapped to 8 bits or
/// clamped to 255 (`sat`). The register file is `array<u32>`, so each byte is a shift and mask
/// of the raw lane, and the four results are reassembled into one lane. See [`Op::IntMad8`].
pub(super) fn emit_int_mad8(body: &mut Dest, instr: &Instr, dest: &Operand, sat: bool) -> Option<()> {
    let raw = |o: &Operand| -> Option<String> { Some(format!("{}[{}]", bank_prefix(o.bank)?, o.index as u32)) };
    let (a, b, c) = (raw(instr.srcs.first()?)?, raw(instr.srcs.get(1)?)?, raw(instr.srcs.get(2)?)?);
    let byte = |v: &str, k: u32| format!("(({v} >> {}u) & 0xffu)", 8 * k);
    let lanes: Vec<String> = (0..4u32)
        .map(|k| {
            let t = format!("({} * {} + {})", byte(&b, k), byte(&c, k), byte(&a, k));
            let t = if sat { format!("min({t}, 255u)") } else { format!("({t} & 0xffu)") };
            format!("({t} << {}u)", 8 * k)
        })
        .collect();
    writeln!(body, "  {}[{}] = {};", bank_prefix(dest.bank)?, dest.index as u32, lanes.join(" | ")).ok();
    Some(())
}

/// One STEP of the group-0x1a 32-bit integer multiply-add: `dest = half(src0) * src1 + src2`.
///
/// All three operands and the result are 32-bit lanes read as unsigned bit patterns, and WGSL's
/// `u32` arithmetic wraps, which is what makes the two steps sum to the whole product: the low
/// step keeps the bits below 2^32 and the high step's `<< 16` drops exactly the ones the 32-bit
/// result never had. Writing this as a widening 64-bit multiply would keep bits the hardware
/// discards.
pub(super) fn emit_int_mad_step(
    body: &mut Dest,
    instr: &Instr,
    dest: &Operand,
    signed: bool,
    high_half: bool,
) -> Option<()> {
    // `signed` IS DECODED AND DELIBERATELY UNUSED HERE.
    //
    // The expression below is exactly `src0 * src1 + src2` modulo 2^32 - the `<< 16u` discards
    // what the high product carries above bit 15 - and two's-complement multiplication agrees on
    // the low 32 bits for signed and unsigned operands alike, so ONE emission is correct for
    // both. `usse::validate_imad_step_pairs` is what makes the PAIR's value the only observable;
    // see `decode_grp_imad32_step` for that and for the corpus closure behind it.
    let _ = signed;
    let raw = |o: &Operand| -> Option<String> {
        if matches!(o.bank, Bank::Immediate) {
            return Some(format!("{}u", o.index as u32));
        }
        // A hardware-constant source contributes its 32-bit table entry VERBATIM, the same way
        // the VBW emitter reads one: these groups are bit-pattern ops, so the entry is used as
        // stored rather than through a float view, and the channel-0 swizzle selector picks the
        // bank exactly as it does everywhere else.
        if matches!(o.bank, Bank::Constant) {
            let bank = if o.swizzle[0] == 1 { &CNST6_F32_BANK1 } else { &CNST6_F32_BANK0 };
            return Some(format!("{:#010x}u", bank[(o.index & 0x3f) as usize]));
        }
        if matches!(o.bank, Bank::Indexed) {
            return indexed_element(o, 0);
        }
        // A TILE register, admitted only under the sum proof - see `tile::tile_sums_only`.
        if matches!(o.bank, Bank::Global) {
            return tile_u32_expr(o);
        }
        Some(format!("{}[{}]", bank_prefix(o.bank)?, o.index as u32))
    };
    let a = raw(instr.srcs.first()?)?;
    let b = raw(instr.srcs.get(1)?)?;
    let c = raw(instr.srcs.get(2)?)?;
    // THE 16-BIT MULTIPLIER INPUT IS `src1`. `src0` is read whole. See
    // `decode_grp_imad32_step` for the evidence; `VITARS_GXP_IMA32_STEP_SRC0=1` is the old
    // reading, emitted exactly as it was.
    let expr = match (crate::link::ima32_step_halves_src1(), high_half) {
        (true, true) => format!("(({a} * ({b} >> 16u)) << 16u) + {c}"),
        (true, false) => format!("({a} * ({b} & 0xffffu)) + {c}"),
        (false, true) => format!("((({a} >> 16u) * {b}) << 16u) + {c}"),
        (false, false) => format!("(({a} & 0xffffu) * {b}) + {c}"),
    };
    writeln!(body, "  {}[{}] = {};", bank_prefix(dest.bank)?, dest.index as u32, expr).ok();
    Some(())
}

pub(super) fn emit_bitwise(
    body: &mut Dest,
    instr: &Instr,
    dest: &Operand,
    kind: BitwiseKind,
    imm: Option<u32>,
    lane_bits: u8,
    src2_rot: u8,
    src2_invert: bool,
) -> Option<()> {
    use BitwiseKind::*;
    // A 16-bit lane operates on the low half and WRAPS there. The mask is part of the result,
    // not a tidy-up: a left shift that overflows 16 bits keeps different bits than one that
    // overflows 32, and this instruction's whole job in the shader that needs it is to double
    // a small integer index.
    let mask: u32 = if lane_bits >= 32 { u32::MAX } else { (1u32 << lane_bits) - 1 };
    let shift_mask = lane_bits as u32 - 1;
    // VBW is an integer op on the 32-bit lane bit pattern, so both operands are read as raw
    // registers rather than through a float precision view.
    let raw = |o: &Operand| -> Option<String> {
        // A hardware-constant source (the extended SPECIAL bank resolving to FPCONSTANT)
        // contributes its 32-bit table entry verbatim: VBW is a bit-pattern op, so the entry
        // is used as stored rather than through a float view. Channel 0 is the only channel a
        // scalar VBW reads, and its swizzle selector picks the bank exactly as elsewhere.
        if matches!(o.bank, Bank::Constant) {
            let bank = if o.swizzle[0] == 1 { &CNST6_F32_BANK1 } else { &CNST6_F32_BANK0 };
            return Some(format!("{:#010x}u", bank[(o.index & 0x3f) as usize]));
        }
        // A register-INDIRECT source: the element is only known at run time, so it spells out
        // the address rather than a constant index. See [`indexed_element`].
        if matches!(o.bank, crate::ir::Bank::Indexed) {
            return indexed_element(o, 0);
        }
        // A TILE register (`TILEXY & 0xff`), admitted only under the sum proof.
        if matches!(o.bank, Bank::Global) {
            return tile_u32_expr(o);
        }
        Some(format!("{}[{}]", bank_prefix(o.bank)?, o.index as u32))
    };
    let masked = |e: String| -> String {
        if mask == u32::MAX { e } else { format!("({e} & {mask:#x}u)") }
    };
    let a = masked(raw(instr.srcs.first()?)?);
    let b = masked(match imm {
        Some(v) => format!("{v}u"),
        None => {
            // The ISA's source-2 modifier, rotate within the lane then invert, mirroring
            // `ir::bitwise_src2_modified`. A zero rotate shifts by zero both ways.
            let b = masked(raw(instr.srcs.get(1)?)?);
            let rot = src2_rot & (shift_mask as u8);
            let b = if rot == 0 {
                b
            } else {
                format!("(({b} << {rot}u) | ({b} >> ({}u & {shift_mask}u)))", lane_bits - rot)
            };
            if src2_invert { format!("(~{b})") } else { b }
        }
    });
    let expr = match kind {
        And => format!("({a} & {b})"),
        Or => format!("({a} | {b})"),
        Xor => format!("({a} ^ {b})"),
        Shl => format!("({a} << ({b} & {shift_mask}u))"),
        // Rotate within the lane: the right shift wraps the amount so a zero rotate
        // shifts by zero both ways instead of by the whole lane width.
        Rol => format!(
            "(({a} << ({b} & {shift_mask}u)) | ({a} >> (({lane_bits}u - ({b} & {shift_mask}u)) & {shift_mask}u)))"
        ),
        Shr => format!("({a} >> ({b} & {shift_mask}u))"),
        // Arithmetic shift is over the LANE's sign bit, so a narrow lane is sign-extended to
        // 32 first and re-masked by the write below.
        Asr if lane_bits >= 32 => format!("bitcast<u32>(bitcast<i32>({a}) >> ({b} & 31u))"),
        Asr => {
            let up = 32 - lane_bits as u32;
            format!("bitcast<u32>((bitcast<i32>({a} << {up}u) >> {up}u) >> ({b} & {shift_mask}u))")
        }
    };
    writeln!(body, "  {}[{}] = {};", bank_prefix(dest.bank)?, dest.index as u32, masked(expr)).ok();
    Some(())
}

/// The WGSL expression for one element of a register-INDIRECT ([`Bank::Indexed`]) operand,
/// `iteration` steps past its base.
///
/// The operand's own 7-bit number carries the bank and an additive offset; the index register
/// supplies the rest and is only known at run time. `iteration` is the repeat step - a repeated
/// instruction walks consecutive elements, which is how one instruction reads a whole
/// two-component array entry.
///
/// The index is clamped to the bank's size. A dynamic index is the one operand form that can
/// address outside the register file at all, and WGSL's behaviour for an out-of-bounds dynamic
/// index is not something to leave to chance in a shader that samples a texture with the result.
pub(super) fn indexed_element(o: &Operand, iteration: u32) -> Option<String> {
    let bank = bank_prefix(indexed_sub_bank(o.index))?;
    let offset = crate::ir::indexed_offset(o.index) + iteration;
    // `bank_sel` records which index register the extension row named: INDEXED1 -> i0,
    // INDEXED2 -> i1 - and, above those two bits, whether the field counts register PAIRS
    // (`crate::ir::indexed_index_scale`).
    let reg = crate::ir::indexed_register(o);
    let index = match crate::ir::indexed_index_scale(o) {
        1 => format!("idx[{reg}]"),
        scale => format!("idx[{reg}] * {scale}i"),
    };
    Some(format!(
        "{bank}[min(u32(max({index} + {offset}i, 0i)), {}u)]",
        BANK_REGS - 1
    ))
}

/// A texture/sampler binding the emitted body references: the sampler `unit` (the SMP
/// operand's sampler ordinal, which the container resolves to a GXM texture unit) and the
/// number of coordinate components sampled. The pipeline builder binds the draw's bound
/// texture+sampler to the module-scope `t{unit}`/`s{unit}` names (matching [`emit_tex`]).
///
/// `cube` distinguishes the two three-coordinate cases, which need different WGSL texture
/// types and different bound view dimensions: a CUBE map's three coordinates are a direction,
/// a 3D texture's are a volume position. It comes from the container's own sampler flag, not
/// from the coordinate count - see [`crate::container::Program::sampler_is_cube`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TexBinding {
    pub unit: u8,
    pub coords: u8,
    pub cube: bool,
    /// The bound texture is a 64-bit RAW format whose texel the sampler hands over as its two
    /// 32-bit words UNCONVERTED, so the binding is a `texture_2d<u32>` read with `textureLoad`
    /// and the shader's registers receive the words as stored. See
    /// [`crate::link::LinkOptions::raw_units`].
    pub raw: bool,
}

impl TexBinding {
    /// The WGSL texture type this binding must be declared as.
    pub fn wgsl_type(&self) -> &'static str {
        match (self.raw, self.coords >= 3, self.cube) {
            (true, ..) => "texture_2d<u32>",
            (false, true, true) => "texture_cube<f32>",
            (false, true, false) => "texture_3d<f32>",
            _ => "texture_2d<f32>",
        }
    }
}

/// The module-scope WGSL names for one stage's texture + sampler at `unit`.
///
/// The two stages have INDEPENDENT sampler unit numbering, so a linked module can hold a
/// vertex `unit 0` and a fragment `unit 0` that are different textures. They must therefore be
/// different identifiers, or the vertex fetch silently reads the fragment's texture - and a
/// vertex fetch builds GEOMETRY, so that is not a shading error, it is the wrong mesh.
pub fn sampler_names(kind: ProgramKind, unit: u8) -> (String, String) {
    match kind {
        ProgramKind::Vertex => (format!("vt{unit}"), format!("vs{unit}")),
        _ => (format!("t{unit}"), format!("s{unit}")),
    }
}

/// The distinct sampler bindings a shader references, ascending by unit. Deduplicated; if a
/// unit is sampled with more than one coordinate count the larger is reported (the binding
/// must satisfy every sample of that unit).
///
/// `is_cube` answers, for a GXM texture unit, whether the container declares that sampler a
/// CUBE map. It is a callback because the parameter table lives in the container while this
/// walk only sees the decoded instruction stream.
pub fn tex_units(shader: &Shader, is_cube: impl Fn(u8) -> bool) -> Vec<TexBinding> {
    let mut out: Vec<TexBinding> = Vec::new();
    for i in &shader.instrs {
        let sampled = match i.op {
            Op::Tex { unit, coords, .. } | Op::TexGather { unit, coords, .. } => {
                Some((unit, coords))
            }
            _ => None,
        };
        if let Some((unit, coords)) = sampled {
            match out.iter_mut().find(|b| b.unit == unit) {
                Some(b) => b.coords = b.coords.max(coords),
                None => out.push(TexBinding { unit, coords, cube: is_cube(unit), raw: false }),
            }
        }
    }
    out.sort_unstable_by_key(|b| b.unit);
    out
}

/// A stable mnemonic for an op, for error messages naming what to wire next.
pub(super) fn op_name(op: Op) -> &'static str {
    op.mnemonic()
}

