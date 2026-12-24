use super::*;

#[cfg(test)]
mod probe_tests {
    use super::*;

    /// Parsing is pinned because every form of this knob is typed by hand at a shell prompt in
    /// the middle of a bisection, and a spec that silently fails to parse renders the ORDINARY
    /// picture - which reads as "the probe says this term is fine" rather than as a typo.
    fn parse(spec: &str) -> Option<ProbeSpec> {
        // Straight into the parser, NEVER through the process environment. The earlier form
        // set `VITARS_GXP_PROBE`, called `probe_spec()` and removed it, under a mutex - and
        // the mutex could not cover the rest of the crate: `build_module` reads the same
        // variable, so any test building a module in parallel with this one intermittently
        // saw a probe active and emitted probe WGSL. See `parse_probe_spec`.
        parse_probe_spec(spec)
    }

    #[test]
    fn probe_spec_parses_every_documented_form() {
        assert_eq!(
            parse("pa20"),
            Some(ProbeSpec {
                bank: "pa".into(),
                index: 20,
                at: None,
                f32_lanes: false,
                bits: None
            })
        );
        assert_eq!(parse("pa2@54").unwrap().at, Some(54));
        assert_eq!(parse("pa8@37:f32").unwrap(), ProbeSpec {
            bank: "pa".into(),
            index: 8,
            at: Some(37),
            f32_lanes: true,
            bits: None
        });
        assert_eq!(parse("sa14@0:bits=7fc0dead").unwrap().bits, Some(0x7fc0_dead));
        assert_eq!(parse("sa14:bits=0x7fc0dead").unwrap().bits, Some(0x7fc0_dead));
        // A bank name is not restricted to `pa`: the internal, secondary-attribute and output
        // files are all worth reading, and they are all plain arrays in the emitted WGSL.
        assert_eq!(parse("i0@41:f32").unwrap().bank, "i");
        assert_eq!(parse("r6").unwrap().bank, "r");
    }

    #[test]
    fn probe_spec_refuses_what_it_cannot_read() {
        assert_eq!(parse(""), None);
        assert_eq!(parse("pa"), None, "no register index");
        assert_eq!(parse("12"), None, "no bank name");
        assert_eq!(parse("pa2@nope"), None, "instruction index is not a number");
        assert_eq!(parse("pa2:bits=zz"), None, "not a hex word");
    }

    /// The snapshot form must read the SNAPSHOT locals, not the bank array - reading the array
    /// at the end of the shader is exactly the value an `@<instr>` probe exists to avoid.
    #[test]
    fn probe_read_expr_uses_the_snapshot_only_for_an_at_probe() {
        let end = ProbeSpec { bank: "pa".into(), index: 20, at: None, f32_lanes: false, bits: None };
        assert!(probe_read_expr(&end, false).contains("pa[20]"));
        let at = ProbeSpec { bank: "pa".into(), index: 2, at: Some(54), f32_lanes: false, bits: None };
        let e = probe_read_expr(&at, true);
        assert!(e.contains("_probe0") && !e.contains("pa["), "{e}");
    }

    /// A bit probe is a boolean picture, so it must never bitcast: the whole point is that the
    /// poison word is a quiet NaN, which every numeric read collapses to something that looks
    /// like the zero it has to be told apart from.
    #[test]
    fn a_bit_probe_compares_raw_words_rather_than_bitcasting() {
        let spec = ProbeSpec {
            bank: "sa".into(),
            index: 14,
            at: Some(0),
            f32_lanes: false,
            bits: Some(0x7fc0_dead),
        };
        let e = probe_read_expr(&spec, true);
        assert!(e.contains("_probe0 == 2143346349u"), "{e}");
        assert!(!e.contains("bitcast") && !e.contains("unpack2x16float"), "{e}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::container::ProgramKind;
    use crate::ir::{Instr, Op, Operand, Predicate};

    fn instr(op: Op, dest: Option<Operand>, srcs: Vec<Operand>, mask: [bool; 4]) -> Instr {
        Instr { op, pred: Predicate::Always, dest, write_mask: mask, srcs, half_precision: false, raw: 0, group: 0, blocked: None }
    }

    fn shader(instrs: Vec<Instr>) -> Shader {
        Shader { kind: ProgramKind::Fragment, instrs }
    }

    /// A fragment program that SOURCES the output bank is reading the ROP's destination colour
    /// and blending itself, so the module has to declare a destination texture and seed `o[]`
    /// from it - in the COLOUR'S OWN layout, or an F16 destination comes back as denormals.
    /// See [`BindingPlan::reads_dest_color`].
    #[test]
    fn a_program_that_reads_its_output_bank_is_given_the_destination_colour() {
        // `o0 = pa4 * sa8 + o0` - an additive blend written in ALU, the commonest shape.
        let mut mad = instr(
            Op::Mad,
            Some(Operand::plain(Bank::PrimaryAttr, 0, 2)),
            vec![
                Operand::plain(Bank::PrimaryAttr, 4, 2),
                Operand::plain(Bank::SecondaryAttr, 8, 3),
                Operand::plain(Bank::Output, 0, 1),
            ],
            [true; 4],
        );
        mad.half_precision = true;
        let mov = instr(
            Op::Mov,
            Some(Operand::plain(Bank::Output, 0, 1)),
            vec![Operand::plain(Bank::PrimaryAttr, 0, 2)],
            [true, true, false, false],
        );
        let sh = shader(vec![mad, mov]);
        let plan = plan_bindings(&sh, 12, |_| false);
        assert!(plan.reads_dest_color, "an Output-bank SOURCE is a destination read");
        assert_eq!(plan.color_precision, ColorPrecision::F16);
        let m = build_module("", &plan, false);
        assert!(m.wgsl.contains("@group(3) @binding(1) var gxp_dst: texture_2d<f32>;"), "{}", m.wgsl);
        assert!(m.wgsl.contains("textureLoad(gxp_dst, vec2<i32>(in.frag_coord.xy), 0)"), "{}", m.wgsl);
        // F16: two halves per register, the inverse of what `color_return_expr` reads back.
        assert!(m.wgsl.contains("o[0] = gxp_hpk(gxp_dstc.x, gxp_dstc.y);"), "{}", m.wgsl);
        assert!(m.wgsl.contains("o[1] = gxp_hpk(gxp_dstc.z, gxp_dstc.w);"), "{}", m.wgsl);
    }

    /// The register the colour epilogue copies, in the shape every shipped program uses:
    /// `Mov o0 = C` with the two F16-packed halves.
    fn color_epilogue(reg: u8) -> Instr {
        instr(
            Op::Mov,
            Some(Operand::plain(Bank::Output, 0, 1)),
            vec![Operand { swizzle: [0, 1, 0, 1], ..Operand::plain(Bank::PrimaryAttr, reg, 2) }],
            [true, true, false, false],
        )
    }

    fn half(mut i: Instr) -> Instr {
        i.half_precision = true;
        i
    }

    /// An output register used as SCRATCH - written, read back, then the whole colour written -
    /// never sees the destination, so it costs no copy; every way the seed could still reach
    /// something keeps the copy. See [`reads_output_bank_seed`].
    #[test]
    fn an_output_register_used_as_scratch_does_not_read_the_destination() {
        let o = |swizzle| Operand { swizzle, ..Operand::plain(Bank::Output, 0, 1) };
        let pa = || Operand::plain(Bank::PrimaryAttr, 0, 2);
        let pa4 = || Operand::plain(Bank::PrimaryAttr, 4, 2);
        // `o0.x = dot(pa, pa); pa4.x = rsq(o0.x); o0..o1 = pa` - the normalise shape a G-buffer
        // program was measured to compile to.
        let scratch = |dot: Instr, last_mask| {
            shader(vec![
                dot,
                half(instr(Op::Rsq, Some(pa4()), vec![o([0, 0, 0, 0])], [true, false, false, false])),
                half(instr(Op::Mov, Some(o([0, 1, 2, 3])), vec![pa()], last_mask)),
            ])
        };
        let dot = || half(instr(Op::Dot { components: 3 }, Some(o([0, 1, 2, 3])), vec![pa(), pa()], [true, false, false, false]));
        let sh = scratch(dot(), [true; 4]);
        assert!(reads_output_bank(&sh), "it does source the output bank");
        assert!(!reads_output_bank_seed(&sh), "but only what it wrote itself");

        // The colour's second register is never written: the seed survives into the colour.
        assert!(reads_output_bank_seed(&scratch(dot(), [true, true, false, false])));
        // A PREDICATED write may not happen, so the read after it may see the seed.
        let mut pred = dot();
        pred.pred = Predicate::IfP(0);
        assert!(reads_output_bank_seed(&scratch(pred, [true; 4])));
        // Past a BRANCH, straight-line order is not execution order.
        let mut branched = scratch(dot(), [true; 4]);
        branched.instrs.insert(0, instr(Op::Branch { rel: 2 }, None, vec![], [false; 4]));
        assert!(reads_output_bank_seed(&branched));
        // A read BEFORE any write is the destination, as a blend reads it.
        let blend = shader(vec![
            half(instr(Op::Mad, Some(pa4()), vec![pa(), pa(), o([0, 1, 2, 3])], [true; 4])),
            half(instr(Op::Mov, Some(o([0, 1, 2, 3])), vec![pa4()], [true; 4])),
        ]);
        assert!(reads_output_bank_seed(&blend));
    }

    /// A source-over lerp written longhand IS a blend, and recovering it as pipeline state is
    /// what turns 42 render-pass splits a frame into one. The rewritten program must not read
    /// the output bank at all afterwards - see [`lower_dest_blend`].
    #[test]
    fn an_alu_lerp_over_the_destination_lowers_to_a_source_over_blend() {
        // t0 = -o0 + pa0 ; pa0 = t0 * pa0.wwww + o0 ; o0 = pa0
        let sub = half(instr(
            Op::Add,
            Some(Operand::plain(Bank::Temp, 0, 0)),
            vec![
                Operand { neg: true, ..Operand::plain(Bank::Output, 0, 1) },
                Operand::plain(Bank::PrimaryAttr, 0, 2),
            ],
            [true; 4],
        ));
        let lerp = half(instr(
            Op::Mad,
            Some(Operand::plain(Bank::PrimaryAttr, 0, 2)),
            vec![
                Operand::plain(Bank::Temp, 0, 0),
                Operand { swizzle: [3, 3, 3, 3], ..Operand::plain(Bank::PrimaryAttr, 0, 2) },
                Operand::plain(Bank::Output, 0, 1),
            ],
            [true; 4],
        ));
        let mut sh = shader(vec![sub, lerp, color_epilogue(0)]);
        let b = lower_dest_blend(&mut sh).expect("the lerp shape lowers");
        assert_eq!(b.color, BlendTerm { src: BlendFactor::SrcAlpha, dst: BlendFactor::OneMinusSrcAlpha });
        assert_eq!(b.alpha, BlendTerm { src: BlendFactor::SrcAlpha, dst: BlendFactor::OneMinusSrcAlpha });
        // Both blend instructions are gone and the epilogue still copies the same register.
        assert_eq!(sh.instrs.len(), 1);
        assert!(!reads_output_bank(&sh));
        assert!(!plan_bindings(&sh, 0, |_| false).reads_dest_color);
    }

    /// THE LINEARITY PROOF MUST BE ABLE TO SAY NO, or it proves nothing.
    ///
    /// [`dest_is_linear`] is what would authorise rewriting a program into a DUAL-SOURCE blend
    /// (`out = dst*F + G`). Every destination-reading program in every corpus here happens to be
    /// linear, so the corpus can only ever exercise the YES answer - and an analysis that has
    /// never returned NO in a test is indistinguishable from `fn dest_is_linear() { true }`.
    /// These build the nonlinear shapes by hand.
    #[test]
    fn the_linearity_proof_refuses_a_destination_used_nonlinearly() {
        let dst = || Operand::plain(Bank::Output, 0, 1);
        let uni = || Operand::plain(Bank::SecondaryAttr, 0, 3);
        let tmp = || Operand::plain(Bank::PrimaryAttr, 0, 2);

        // `dst * dst` is QUADRATIC. This is the case a tail-matching pattern cannot see and the
        // one that would paint a silently different picture if it were accepted.
        let sq = shader(vec![
            half(instr(Op::Mul, Some(tmp()), vec![dst(), dst()], [true; 4])),
            color_epilogue(0),
        ]);
        assert!(!dest_is_linear(&sq), "dst*dst is not linear in dst");

        // `min(dst, K)` is piecewise: linear on each side of a threshold the destination itself
        // moves across, which is not the same thing as linear.
        let clamp = shader(vec![
            half(instr(Op::Min, Some(tmp()), vec![dst(), uni()], [true; 4])),
            color_epilogue(0),
        ]);
        assert!(!dest_is_linear(&clamp), "min() over the destination is piecewise");

        // A reciprocal of the destination is not linear by any reading.
        let rcp = shader(vec![
            half(instr(Op::Rcp, Some(tmp()), vec![dst()], [true; 4])),
            color_epilogue(0),
        ]);
        assert!(!dest_is_linear(&rcp), "1/dst is not linear");

        // AND IT MUST FOLLOW THE TAINT, not just look at direct reads of `o`. Here the
        // destination reaches a square one instruction LATER, through a temp - which is exactly
        // how the real programs carry it, and what a tail pattern would miss.
        let laundered = shader(vec![
            half(instr(Op::Mov, Some(tmp()), vec![dst()], [true; 4])),
            half(instr(Op::Mul, Some(tmp()), vec![tmp(), tmp()], [true; 4])),
            color_epilogue(0),
        ]);
        assert!(!dest_is_linear(&laundered), "the taint has to survive a Mov");
        // `|dst|` through a Mov: the operand MODIFIER is the nonlinearity, not the op.
        let absd = shader(vec![
            half(instr(Op::Mov, Some(tmp()), vec![Operand { abs: true, ..dst() }], [true; 4])),
            color_epilogue(0),
        ]);
        assert!(!dest_is_linear(&absd), "abs(dst) is not linear in dst");


        // The YES answer, so the test is not passing by refusing everything: `dst * K + G`.
        let mad = shader(vec![
            half(instr(Op::Mad, Some(tmp()), vec![dst(), uni(), uni()], [true; 4])),
            color_epilogue(0),
        ]);
        assert!(dest_is_linear(&mad), "dst*K + G is the shape being looked for");

        // A program that never touches the destination makes no claim either way, and must not
        // report `true` - it has nothing to lower and would be a false positive in the census.
        let clean = shader(vec![
            half(instr(Op::Mul, Some(tmp()), vec![uni(), uni()], [true; 4])),
            color_epilogue(0),
        ]);
        assert!(!dest_is_linear(&clean), "no destination read is not a linear destination read");
    }

    /// The split point is the FIRST instruction that reads the destination, directly or through
    /// a register derived from it - and a register overwritten by clean data stops counting, so
    /// scratch reuse after the blend does not drag the rest of the program into the suffix.
    #[test]
    fn the_split_point_is_the_first_instruction_that_reaches_the_destination() {
        let dst = || Operand::plain(Bank::Output, 0, 1);
        let k = || Operand::plain(Bank::SecondaryAttr, 0, 3);
        let tmp = || Operand::plain(Bank::PrimaryAttr, 0, 2);
        let tmp2 = || Operand::plain(Bank::PrimaryAttr, 4, 2);
        // Two dest-free instructions, then one that reads `o`.
        let prog = shader(vec![
            half(instr(Op::Mul, Some(tmp()), vec![k(), k()], [true; 4])),
            half(instr(Op::Mul, Some(tmp2()), vec![k(), k()], [true; 4])),
            half(instr(Op::Mad, Some(tmp()), vec![tmp2(), k(), dst()], [true; 4])),
            color_epilogue(0),
        ]);
        assert_eq!(first_dest_reader(&prog), Some(2));
        // A program that never reads the destination has no split at all.
        let clean = shader(vec![
            half(instr(Op::Mul, Some(tmp()), vec![k(), k()], [true; 4])),
            color_epilogue(0),
        ]);
        assert_eq!(first_dest_reader(&clean), None);
        // Taint PROPAGATES: instruction 1 reads a register instruction 0 filled from `o`, so the
        // split is instruction 0 and not instruction 1.
        let chained = shader(vec![
            half(instr(Op::Mov, Some(tmp()), vec![dst()], [true; 4])),
            half(instr(Op::Mul, Some(tmp2()), vec![tmp(), k()], [true; 4])),
            color_epilogue(0),
        ]);
        assert_eq!(first_dest_reader(&chained), Some(0));
        // ... and taint is KILLED by a full unconditional overwrite with clean data, so the
        // reader of the reused register is not a dest reader.
        let reused = shader(vec![
            half(instr(Op::Mov, Some(tmp()), vec![dst()], [true; 4])),
            half(instr(Op::Mov, Some(tmp()), vec![k()], [true; 4])),
            half(instr(Op::Mul, Some(tmp2()), vec![tmp(), k()], [true; 4])),
            color_epilogue(0),
        ]);
        assert_eq!(first_dest_reader(&reused), Some(0));
    }

    /// The dual-source lowering's second question, beyond linearity: a destination CHANNEL
    /// feeding another output channel (`out.r = dst.a * k + ...`) is a term the ROP's
    /// per-channel blend cannot carry, so it is either GATED on a per-draw coefficient (a
    /// uniform register, a window load) that is zero for the draws that take the lowering, or
    /// the program is refused. MEASURED: a baseball title's generic blend has exactly this
    /// term on its destination alpha and drew its HUD wrong when it was folded.
    #[test]
    fn the_cross_channel_gates_name_the_coefficient_or_refuse() {
        let _guard = crate::arm_test_guard();
        set_dual_source_blend(true);
        let dst_w = || Operand { swizzle: [3, 3, 3, 3], ..Operand::plain(Bank::Output, 0, 1) };
        let dst = || Operand::plain(Bank::Output, 0, 1);
        let k = || Operand::plain(Bank::SecondaryAttr, 0, 3);
        let tmp = || Operand::plain(Bank::PrimaryAttr, 0, 2);
        // out = dst.a * k + dst, F16: channels 0..2 carry dst.a through k's halves.
        let prog = shader(vec![
            half(instr(Op::Mad, Some(tmp()), vec![dst_w(), k(), dst()], [true; 4])),
            color_epilogue(0),
        ]);
        // k in the uniform buffer (4 registers carried): gated on its first three halves.
        let gates = dual_source_plan_or_why(&prog, 4, &[]).expect("gated on the uniform");
        assert_eq!(
            gates,
            vec![
                DualCoef::Uniform { byte: 0, len: 2 },
                DualCoef::Uniform { byte: 2, len: 2 },
                DualCoef::Uniform { byte: 4, len: 2 }
            ]
        );
        // k a nonzero LITERAL: the term is there in every draw - refused.
        assert!(dual_source_plan_or_why(&prog, 0, &[(0, 0x3c00_3c00)]).is_err());
        // k a ZERO literal: the term is dead in every draw - exact with no gate.
        assert_eq!(dual_source_plan_or_why(&prog, 0, &[(0, 0), (1, 0)]), Ok(vec![]));
        // No provenance at all: refused, naming the channels.
        let why = dual_source_plan_or_why(&prog, 0, &[]).unwrap_err();
        assert!(why.contains("channel 0 depends on destination channel 3"), "{why}");
        // The diagonal alone (`out = dst * k + tmp`) never needs a gate.
        let diag = shader(vec![
            half(instr(Op::Mul, Some(tmp()), vec![dst(), k()], [true; 4])),
            color_epilogue(0),
        ]);
        assert_eq!(dual_source_plan_or_why(&diag, 0, &[]), Ok(vec![]));
    }

    /// `dst * K` is `Zero / Src` with the shader emitting `K` - no blend constant needed, which
    /// is why this shape is exact rather than approximated.
    #[test]
    fn an_alu_modulate_of_the_destination_lowers_to_zero_over_src() {
        let mul = half(instr(
            Op::Mul,
            Some(Operand::plain(Bank::PrimaryAttr, 0, 2)),
            vec![Operand::plain(Bank::Output, 0, 1), Operand::plain(Bank::SecondaryAttr, 0, 3)],
            [true; 4],
        ));
        let mut sh = shader(vec![mul, color_epilogue(0)]);
        let b = lower_dest_blend(&mut sh).expect("the modulate shape lowers");
        assert_eq!(b.color, BlendTerm { src: BlendFactor::Zero, dst: BlendFactor::Src });
        // The multiply became a plain copy of the uniform: that IS the source term.
        assert!(matches!(sh.instrs[0].op, Op::Mov));
        assert_eq!(sh.instrs[0].srcs[0].bank, Bank::SecondaryAttr);
        assert!(!reads_output_bank(&sh));
    }

    /// The ADDITIVE shape lowers under [`FORM_DEFAULT`] now that capsules have measured it
    /// (see the constant's own doc for the numbers), and stays off when the knob excludes it -
    /// which is what keeps `VITARS_GXP_DEST_BLEND=lerp,modulate` a usable bisect arm.
    #[test]
    fn the_additive_shape_lowers_by_default_and_is_off_when_excluded() {
        let add = half(instr(
            Op::Mad,
            Some(Operand::plain(Bank::PrimaryAttr, 0, 2)),
            vec![
                Operand::plain(Bank::PrimaryAttr, 4, 2),
                Operand::plain(Bank::SecondaryAttr, 2, 3),
                Operand::plain(Bank::Output, 0, 1),
            ],
            [true; 4],
        ));
        let pack = half(instr(
            Op::Pack { src_half: true },
            Some(Operand::plain(Bank::PrimaryAttr, 0, 2)),
            vec![Operand { swizzle: [0, 0, 0, 3], ..Operand::plain(Bank::Output, 0, 1) }],
            [false, false, false, true],
        ));
        let build = || shader(vec![add.clone(), pack.clone(), color_epilogue(0)]);

        // ON by default, and the destination copy it was paying for goes with it.
        let mut sh = build();
        let b = lower_dest_blend(&mut sh).expect("in the default set");
        assert_eq!(b.color, BlendTerm { src: BlendFactor::One, dst: BlendFactor::One });
        assert_eq!(b.alpha, BlendTerm { src: BlendFactor::Zero, dst: BlendFactor::One });
        assert!(!reads_output_bank(&sh), "so it no longer needs the destination copy");

        // The mask is process-wide, so this test restores it below. No other test in this
        // module builds the additive shape, so the window cannot change another one's answer.
        // Excluding the shape by name is the bisect arm, and it must still put the ALU form
        // back - that is what makes `VITARS_GXP_DEST_BLEND=lerp,modulate` worth having.
        set_dest_blend_lowering(FORM_LERP | FORM_MODULATE);
        let mut sh = build();
        assert_eq!(lower_dest_blend(&mut sh), None, "excluded by the knob");
        assert!(reads_output_bank(&sh), "so it pays for the destination copy again");
        set_dest_blend_lowering(FORM_DEFAULT);
    }

    /// What is NOT a blend must be refused, or the picture is a guess. A colour grade that takes
    /// a DOT PRODUCT of the destination is the case that made this whole mechanism necessary:
    /// no hardware blend can express it, so it keeps its ALU form and its render-pass split.
    #[test]
    fn an_equation_no_blend_can_express_is_refused() {
        let dot = half(instr(
            Op::Dot { components: 4 },
            Some(Operand::plain(Bank::PrimaryAttr, 0, 2)),
            vec![Operand::plain(Bank::SecondaryAttr, 8, 3), Operand::plain(Bank::Output, 0, 1)],
            [true; 4],
        ));
        let mut sh = shader(vec![dot, color_epilogue(0)]);
        assert_eq!(lower_dest_blend(&mut sh), None);
        assert!(reads_output_bank(&sh), "so the renderer still owes it the destination colour");
    }

    /// ...but an 8-bit SOP2 whose second operand is the output register is the ROP blend by
    /// construction, and [`crate::rop_blend`] already answers that one as PIPELINE state.
    /// Counting it here would ask for an attachment copy for nothing and, on a word `rop_blend`
    /// recognised, would apply the destination twice.
    #[test]
    fn a_sop2_reading_the_output_bank_is_not_a_destination_read() {
        let sop = instr(
            Op::Sop2 {
                color: crate::ir::SopOp::Add,
                alpha: crate::ir::SopOp::Add,
                f1: crate::ir::SopFactor::Src1Color,
                f1_complement: false,
                f2: crate::ir::SopFactor::Zero,
                f2_complement: false,
                alpha_coeffs: None,
            },
            Some(Operand::plain(Bank::Output, 0, 1)),
            vec![Operand::plain(Bank::PrimaryAttr, 0, 2), Operand::plain(Bank::Output, 0, 1)],
            [false, false, false, true],
        );
        let plan = plan_bindings(&shader(vec![sop]), 0, |_| false);
        assert!(!plan.reads_dest_color);
        assert!(!build_module("", &plan, false).wgsl.contains("gxp_dst"));
    }

    #[test]
    fn plan_counts_pa_sa_extents_and_samplers() {
        // o0 = pa[4..8] (varying) * sa[8..12] (uniform); then a tex sample from unit 3.
        let sh = shader(vec![
            instr(
                Op::Mul,
                Some(Operand::plain(Bank::Output, 0, 1)),
                vec![Operand::plain(Bank::PrimaryAttr, 4, 2), Operand::plain(Bank::SecondaryAttr, 8, 3)],
                [true; 4],
            ),
            instr(
                Op::Tex { unit: 3, coords: 2, coord_half: false, lod: crate::ir::TexLod::Implicit },
                Some(Operand::plain(Bank::Temp, 0, 0)),
                vec![Operand::plain(Bank::PrimaryAttr, 10, 2)],
                [true; 4],
            ),
        ]);
        let plan = plan_bindings(&sh, 12, |_| false);
        // PA read up to pa[10]+pa[11] (coords x,y of reg 10) -> 12 registers.
        assert_eq!(plan.pa_lane_count, 12);
        // The SA binding is exactly the declared default uniform buffer.
        assert_eq!(plan.sa_lane_count, 12);
        assert_eq!(plan.samplers, vec![TexBinding { unit: 3, coords: 2, cube: false, raw: false }]);
        assert_eq!(plan.color, ColorOutput::NativeO0);
        assert_eq!(plan.varying_count(), 3); // ceil(12/4)
        assert_eq!(plan.sa_vec4_count(), 3);
    }

    #[test]
    fn sa_binding_is_the_declared_uniform_buffer_not_the_read_extent() {
        // The SA bank also holds texture control words and literals above the uniform buffer,
        // so the binding size comes from the container - never from how far the code reads.
        let sh = shader(vec![instr(
            Op::Mov,
            Some(Operand::plain(Bank::Output, 0, 1)),
            vec![Operand::plain(Bank::SecondaryAttr, 40, 3)],
            [true; 4],
        )]);
        assert_eq!(plan_bindings(&sh, 8, |_| false).sa_lane_count, 8);
    }

    #[test]
    fn non_native_color_detected_from_pa0_write() {
        // A shader that writes PRIMATTR reg 0 and never writes OUTPUT is non-native colour.
        let sh = shader(vec![instr(Op::Mov, Some(Operand::plain(Bank::PrimaryAttr, 0, 2)), vec![Operand::plain(Bank::Temp, 4, 0)], [true; 4])]);
        assert_eq!(plan_bindings(&sh, 0, |_| false).color, ColorOutput::NonNativePa(0));
    }

    #[test]
    fn a_non_native_colour_above_the_interpolants_is_read_where_the_program_wrote_it() {
        // One title's bright-pass (`frag_8669f600`): its one varying descriptor is
        // PREFETCH-ONLY and takes `pa[0..2)`, so the program's own writes - and its colour -
        // are at `pa[2]`. The old rule looked for `pa0`, found nothing, fell through to the
        // OUTPUT bank, and returned four registers the program never wrote: the pass emitted
        // (0,0,0,0) into the surface the glare chain blurs, and the whole bloom composite added
        // nothing. A colour register that is never written is not an approximation, it is a
        // black surface with no error anywhere - which is the failure this crate exists to
        // refuse.
        let mut mad = instr(
            Op::Mul,
            Some(Operand::plain(Bank::PrimaryAttr, 2, 1)),
            vec![Operand::plain(Bank::PrimaryAttr, 0, 2), Operand::plain(Bank::SecondaryAttr, 0, 3)],
            [true; 4],
        );
        mad.half_precision = true;
        let plan = plan_bindings(&shader(vec![mad]), 4, |_| false);
        assert_eq!(plan.color, ColorOutput::NonNativePa(2));
        assert_eq!(plan.color_precision, ColorPrecision::F16);
        let wgsl = build_module("", &plan, false).wgsl;
        assert!(
            wgsl.contains("return vec4<f32>(unpack2x16float(pa[2]), unpack2x16float(pa[3]));"),
            "{wgsl}"
        );
    }

    #[test]
    fn f16_colour_is_read_back_as_packed_halves_not_four_f32_registers() {
        // The overwhelming majority of this generation's fragment code is F16, and an F16
        // instruction leaves x,y in the halves of colour register 0 and z,w in register 1 -
        // NOT one component per register. Reading four consecutive registers as F32 bit
        // patterns there returns denormal garbage (a black frame), so the layout must follow
        // the precision of the instruction that produced the colour.
        let mut half = instr(
            Op::Mul,
            Some(Operand::plain(Bank::PrimaryAttr, 0, 1)),
            vec![Operand::plain(Bank::PrimaryAttr, 4, 2), Operand::plain(Bank::SecondaryAttr, 0, 3)],
            [true; 4],
        );
        half.half_precision = true;
        let plan = plan_bindings(&shader(vec![half]), 4, |_| false);
        assert_eq!(plan.color, ColorOutput::NonNativePa(0));
        assert_eq!(plan.color_precision, ColorPrecision::F16);
        let wgsl = build_module("", &plan, false).wgsl;
        assert!(
            wgsl.contains("return vec4<f32>(unpack2x16float(pa[0]), unpack2x16float(pa[1]));"),
            "{wgsl}"
        );

        // An F32 shader keeps the one-component-per-register reading.
        let f32_sh = shader(vec![instr(
            Op::Mul,
            Some(Operand::plain(Bank::Output, 0, 1)),
            vec![Operand::plain(Bank::PrimaryAttr, 4, 2), Operand::plain(Bank::SecondaryAttr, 0, 3)],
            [true; 4],
        )]);
        assert_eq!(plan_bindings(&f32_sh, 4, |_| false).color_precision, ColorPrecision::F32);
    }

    #[test]
    fn colour_precision_follows_the_last_write_to_the_colour_register() {
        // A shader may use the colour register as scratch at one precision and produce the
        // final colour at another; only the last write decides the layout of what is emitted.
        let f32_scratch = instr(
            Op::Mov,
            Some(Operand::plain(Bank::PrimaryAttr, 0, 1)),
            vec![Operand::plain(Bank::Temp, 4, 2)],
            [true; 4],
        );
        let mut half_final = f32_scratch.clone();
        half_final.half_precision = true;
        let plan = plan_bindings(&shader(vec![f32_scratch.clone(), half_final.clone()]), 0, |_| false);
        assert_eq!(plan.color_precision, ColorPrecision::F16);
        let reversed = plan_bindings(&shader(vec![half_final, f32_scratch]), 0, |_| false);
        assert_eq!(reversed.color_precision, ColorPrecision::F32);
    }

    #[test]
    fn an_identity_bitwise_copy_keeps_the_packed_byte_colour() {
        // The role-playing title's hedge: four 8-bit packs build pa0, then `o0 = pa0 | 0` hands it to the
        // colour register. Read as F32 the bytes left as one float's bits: black, red fringes.
        let pack = instr(
            Op::PackUnorm8 { to_unorm8: true, float_half: false },
            Some(Operand::plain(Bank::PrimaryAttr, 0, 1)),
            vec![Operand::plain(Bank::Temp, 4, 2)],
            [true; 4],
        );
        let or_zero = |imm: u32| {
            instr(
                Op::Bitwise { kind: crate::ir::BitwiseKind::Or, imm: Some(imm), lane_bits: 32, src2_rot: 0, src2_invert: false },
                Some(Operand::plain(Bank::Output, 0, 1)),
                vec![Operand::plain(Bank::PrimaryAttr, 0, 1)],
                [true, false, false, false],
            )
        };
        let plan = plan_bindings(&shader(vec![pack.clone(), or_zero(0)]), 0, |_| false);
        assert_eq!(plan.color_precision, ColorPrecision::Fx8);
        // An OR that CHANGES the word is arithmetic, not a copy, and is not followed back.
        let plan = plan_bindings(&shader(vec![pack, or_zero(0x8000_0000)]), 0, |_| false);
        assert_eq!(plan.color_precision, ColorPrecision::F32);
    }

    #[test]
    fn module_wires_pa_sa_and_returns_output() {
        let sh = shader(vec![instr(
            Op::Mul,
            Some(Operand::plain(Bank::Output, 0, 1)),
            vec![Operand::plain(Bank::PrimaryAttr, 0, 2), Operand::plain(Bank::SecondaryAttr, 0, 3)],
            [true; 4],
        )]);
        let plan = plan_bindings(&sh, 4, |_| false);
        let body = crate::wgsl::emit_fragment(&sh).unwrap();
        let module = build_module(&body, &plan, false);
        assert!(module.wgsl.contains("var<uniform> sa_buf: SaBuf;"), "{}", module.wgsl);
        assert!(module.wgsl.contains("@location(0) v0: vec4<f32>"), "{}", module.wgsl);
        assert!(module.wgsl.contains("pa[0] = bitcast<u32>(in.v0.x);"), "{}", module.wgsl);
        assert!(module.wgsl.contains("sa[k] = sa_buf.data[k / 4u][k % 4u];"), "{}", module.wgsl);
        assert!(
            module.wgsl.contains("return vec4<f32>(bitcast<f32>(o[0]), bitcast<f32>(o[1])"),
            "{}",
            module.wgsl
        );
    }

    use crate::container::{ParamType, Parameter, Program};

    /// A minimal `Program` carrying only the fields the vertex planner reads (parameters +
    /// register counts), for testing the vertex binding plan without a real blob.
    fn vertex_program(secondary_reg_count: u16, attrs: Vec<Parameter>) -> Program {
        Program {
            output_order: crate::container::VaryingOrder::Known,
            varyings_error: None,
            default_uniform_regs: 0,
            sa_base_from_container: true,
            containers: Vec::new(),
            uniform_buffer_bindings: Vec::new(),
            secondary_code: Vec::new(),
            literals: Vec::new(),
            texture_control: Vec::new(),
            kind: ProgramKind::Vertex,
            major: 1,
            minor: 4,
            size: 0,
            primary_reg_count: 0,
            secondary_reg_count,
            temp_reg_count: 0,
            parameters: attrs,
            code: Vec::new(),
            interpolants: Vec::new(),
            output_varyings: Vec::new(),
            hash: 0,
        }
    }

    fn attribute(name: &str, resource_index: i32, component_count: u8) -> Parameter {
        Parameter {
            name: name.to_string(),
            category: ParamCategory::Attribute,
            ptype: ParamType::F32,
            component_count,
            container_index: 0,
            sampler_cube: false,
            array_size: 1,
            resource_index,
            semantic: 0,
            semantic_index: 0,
        }
    }

    #[test]
    fn vertex_plan_maps_attributes_and_outputs() {
        // pos@lane0, normal@lane4, uv@lane8 (declared out of order to check sorting); the shader
        // writes clip position (o0..3) and one varying group (o6..9).
        let sh = shader(vec![
            instr(Op::Mad, Some(Operand::plain(Bank::Output, 0, 1)),
                vec![Operand::plain(Bank::PrimaryAttr, 0, 2), Operand::plain(Bank::SecondaryAttr, 0, 3), Operand::plain(Bank::Constant, 2, 0)], [true; 4]),
            instr(Op::Mov, Some(Operand::plain(Bank::Output, 6, 1)),
                vec![Operand::plain(Bank::PrimaryAttr, 8, 2)], [true; 4]),
        ]);
        let mut prog = vertex_program(
            4,
            vec![attribute("uv", 8, 2), attribute("position", 0, 4), attribute("normal", 4, 4)],
        );
        prog.default_uniform_regs = 4;
        let plan = plan_vertex_bindings(&prog, &sh);
        // Attributes sorted by base lane, locations assigned in that order.
        assert_eq!(plan.attributes[0].name, "position");
        assert_eq!(plan.attributes[0].base_lane, 0);
        assert_eq!(plan.attributes[0].location, 0);
        assert_eq!(plan.attributes[2].name, "uv");
        assert_eq!(plan.attributes[2].base_lane, 8);
        assert_eq!(plan.attributes[2].components, 2);
        // SA binding = the declared uniform buffer (4); output extent 10 -> ceil((10-4)/4) = 2.
        assert_eq!(plan.sa_lane_count, 4);
        assert_eq!(plan.varying_vec4s, 2);
    }

    #[test]
    fn vertex_module_wires_inputs_position_and_varyings() {
        let sh = shader(vec![
            instr(Op::Mad, Some(Operand::plain(Bank::Output, 0, 1)),
                vec![Operand::plain(Bank::PrimaryAttr, 0, 2), Operand::plain(Bank::SecondaryAttr, 0, 3), Operand::plain(Bank::Constant, 2, 0)], [true; 4]),
            instr(Op::Mov, Some(Operand::plain(Bank::Output, 6, 1)),
                vec![Operand::plain(Bank::PrimaryAttr, 8, 2)], [true; 4]),
        ]);
        let mut prog = vertex_program(4, vec![attribute("position", 0, 4), attribute("uv", 8, 2)]);
        prog.default_uniform_regs = 4;
        let plan = plan_vertex_bindings(&prog, &sh);
        let body = crate::wgsl::emit_body(&sh).unwrap();
        let module = build_vertex_module(&body, &plan);
        let w = &module.wgsl;
        assert!(w.contains("@builtin(position) position: vec4<f32>,"), "{w}");
        assert!(w.contains("@location(0) a0: vec4<f32>,"), "{w}");
        assert!(w.contains("pa[0] = bitcast<u32>(in.a0.x);"), "{w}"); // position attribute
        assert!(w.contains("pa[8] = bitcast<u32>(in.a1.x);"), "{w}"); // uv attribute at reg 8
        assert!(!w.contains("pa[10] ="), "uv is 2-component, must not load a 3rd register:\n{w}");
        assert!(
            w.contains("out.position = vec4<f32>(bitcast<f32>(o[0]), bitcast<f32>(o[1])"),
            "{w}"
        );
        assert!(w.contains("out.v0 = vec4<f32>(bitcast<f32>(o[4]), bitcast<f32>(o[5])"), "{w}");
        assert!(w.contains("var<uniform> sa_buf: SaBuf;"), "{w}");
    }

    #[test]
    fn vertex_position_only_has_no_varyings() {
        // A vertex program that writes only clip position (o0..3) needs zero varying locations.
        let sh = shader(vec![instr(Op::Mov, Some(Operand::plain(Bank::Output, 0, 1)),
            vec![Operand::plain(Bank::PrimaryAttr, 0, 2)], [true; 4])]);
        let prog = vertex_program(0, vec![attribute("position", 0, 4)]);
        let plan = plan_vertex_bindings(&prog, &sh);
        assert_eq!(plan.varying_vec4s, 0);
        let body = crate::wgsl::emit_body(&sh).unwrap();
        let module = build_vertex_module(&body, &plan);
        assert!(!module.wgsl.contains("@location(0) v0"), "no varyings:\n{}", module.wgsl);
        assert!(!module.wgsl.contains("var<uniform>"), "no SA binding when none read:\n{}", module.wgsl);
    }
}

#[cfg(test)]
mod quad_tests {
    use super::*;

    /// Four consecutive word loads from one `let` address become ONE quad read, lane by lane in
    /// the order the calls had; anything else - a register address, a gap in the offsets, three
    /// loads - is left exactly as emitted.
    #[test]
    fn four_word_loads_from_one_let_address_become_one_quad() {
        let body = "  {\n    let gxp_a8: u32 = pa[3] + 0u;\n    r[32] = gxp_mem_word(gxp_a8 + 16u);\n    r[33] = gxp_mem_word(gxp_a8 + 20u);\n    r[34] = gxp_mem_word(gxp_a8 + 24u);\n    r[35] = gxp_mem_word(gxp_a8 + 28u);\n  }\n";
        let out = quad_mem_reads(body, "gxp_mem");
        assert!(out.contains("let gxp_mq0 = gxp_mem_quad(gxp_a8 + 16u);"), "{out}");
        for (reg, lane) in [(32, "x"), (33, "y"), (34, "z"), (35, "w")] {
            assert!(out.contains(&format!("r[{reg}] = gxp_mq0.{lane};")), "{out}");
        }
        assert!(!out.contains("gxp_mem_word("), "{out}");
        assert!(out.ends_with("  }\n"));
    }

    #[test]
    fn loads_the_quad_cannot_prove_equal_are_left_alone() {
        // A REGISTER address: an assignment among the four could change it.
        let reg = "    r[1] = gxp_mem_word(r[0] + 0u);\n    r[2] = gxp_mem_word(r[0] + 4u);\n    r[3] = gxp_mem_word(r[0] + 8u);\n    r[4] = gxp_mem_word(r[0] + 12u);\n";
        assert_eq!(quad_mem_reads(reg, "gxp_mem"), reg);
        // A gap in the offsets.
        let gap = "    r[1] = gxp_mem_word(gxp_a1 + 0u);\n    r[2] = gxp_mem_word(gxp_a1 + 4u);\n    r[3] = gxp_mem_word(gxp_a1 + 12u);\n    r[4] = gxp_mem_word(gxp_a1 + 16u);\n";
        assert_eq!(quad_mem_reads(gap, "gxp_mem"), gap);
        // The OTHER stage's binding is not this one's.
        let other = "    r[1] = gxp_fmem_word(gxp_a1 + 0u);\n    r[2] = gxp_fmem_word(gxp_a1 + 4u);\n    r[3] = gxp_fmem_word(gxp_a1 + 8u);\n    r[4] = gxp_fmem_word(gxp_a1 + 12u);\n";
        assert_eq!(quad_mem_reads(other, "gxp_mem"), other);
    }

    /// The binding-size check counts in `u64`: four saturated open-array windows are 16 GiB,
    /// which `mem_window_vec4_count * 16` wraps to 64 bytes in `u32`.
    #[test]
    fn a_saturated_window_does_not_wrap_the_binding_size() {
        let huge = |i: u32| MemWindow { buffer_index: i, bytes: u32::MAX, base_sa: 11 + i, base_offset: 0, per_draw: false };
        let w: Vec<MemWindow> = (0..4).map(huge).collect();
        assert_eq!(mem_window_vec4_count(&w).wrapping_mul(16), 0x40, "the wrap this guards");
        assert_eq!(mem_window_bind_bytes(&w), 0x4_0000_0040);
        assert!(mem_window_bind_bytes(&w) > MEM_WINDOW_BINDING_MAX);
        let small = [
            MemWindow { buffer_index: 0, bytes: 80, base_sa: 3, base_offset: 0, per_draw: false },
            MemWindow { buffer_index: 1, bytes: 12288, base_sa: 4, base_offset: 0, per_draw: false },
        ];
        assert_eq!(mem_window_bind_bytes(&small), u64::from(mem_window_vec4_count(&small)) * 16);
    }

    /// The quad helper is emitted beside the word helper for every window, with the word reads
    /// as its fallback, so a module that calls it always has it.
    #[test]
    fn the_quad_helper_rides_with_the_word_helper() {
        let w = [
            MemWindow { buffer_index: 0, bytes: 80, base_sa: 3, base_offset: 0, per_draw: false },
            MemWindow { buffer_index: 1, bytes: 12288, base_sa: 4, base_offset: 0, per_draw: false },
        ];
        let h = mem_window_helper_named(&w, "gxp_mem");
        assert!(h.contains("fn gxp_mem_quad(addr: u32) -> vec4<u32>"), "{h}");
        assert!(h.contains("if (w + 3u < 20u)") && h.contains("if (w + 3u < 3072u)"), "{h}");
        assert!(h.contains("return vec4<u32>(gxp_mem_word(addr), gxp_mem_word(addr + 4u)"), "{h}");
    }
}

#[cfg(test)]
mod window_tests {
    use super::*;
    use crate::gxpwrite::{self, ContainerSpec, ParamSpec, ProgramSpec, VertexOutputs};
    use crate::ir::Bank;
    use crate::usse::asm::{self, Dest, IntSrc};

    /// A vertex program whose DATA container puts buffer 0's pointer at `sa[20]` and whose
    /// literal container starts at `sa[16]`, declaring `buffer` and carrying `literals`.
    fn blob(code: Vec<u64>, buffer: ParamSpec, literals: Vec<(u32, u32)>) -> Vec<u8> {
        gxpwrite::write(
            &ProgramSpec::vertex(code)
                .with_parameters(vec![ParamSpec::attribute("IN.position", 0, 4), buffer])
                .with_default_uniform_regs(16)
                .with_containers(vec![
                    ContainerSpec { index: 14, base_sa: 0, size_regs: 16 },
                    ContainerSpec { index: 16, base_sa: 16, size_regs: 4 },
                    ContainerSpec { index: 19, base_sa: 20, size_regs: 4 },
                ])
                .with_literals(literals)
                .with_ub_bindings(vec![(0, 0)])
                .with_registers(8, 24, 16)
                .with_outputs(VertexOutputs { color0: false, texcoords: vec![(0, 4)] }),
        )
    }

    fn open_array(bytes: u32) -> ParamSpec {
        ParamSpec { semantic: 1, ..ParamSpec::uniform_buffer("g_Table", 0, bytes) }
    }

    fn windows(bytes: &[u8]) -> Result<Vec<MemWindow>, &'static str> {
        let p = Program::parse(bytes).unwrap();
        resolve_mem_windows(&p, &crate::usse::decode_shader(&p))
    }

    /// `imad(index, sa[k], base)` with `sa[k]` a container LITERAL is the same indexed table
    /// as an immediate stride: the window is the declared table (it already covers 256
    /// elements of the literal's stride), not the declared size times 256.
    #[test]
    fn a_literal_stride_indexes_like_an_immediate_one() {
        let t = Bank::Temp;
        let code = vec![
            asm::imad(true, false, false, Dest::new(t, 8), (Bank::PrimaryAttr, 0), IntSrc::Reg(Bank::SecondaryAttr, 16), IntSrc::Reg(Bank::SecondaryAttr, 20))
                .unwrap(),
            asm::ldmem(Dest::new(t, 0), 16, (t, 8), IntSrc::Imm(0), IntSrc::Imm(0)).unwrap(),
        ];
        let w = windows(&blob(code, open_array(32768), vec![(0, 64)])).unwrap();
        assert_eq!(w, vec![MemWindow { buffer_index: 0, bytes: 32768, base_sa: 20, base_offset: 0, per_draw: false }]);
        assert!(!mem_window_storage(&w));
    }

    /// `t = imad(index, stride, k)` then `mem[base + t]`: the index rides in the load's
    /// REGISTER offset, which is 16 bits wide - so `k`'s high half drops out and the reach is
    /// `255 * stride + (k & 0xffff)` plus the load. Here that lands exactly on the declared
    /// 8192 bytes; under the old rule it was 8192 * 256 and the program was refused.
    #[test]
    fn an_index_in_the_register_offset_reaches_its_imad_and_no_further() {
        let t = Bank::Temp;
        let code = vec![
            asm::imad(true, false, false, Dest::new(t, 8), (Bank::PrimaryAttr, 0), IntSrc::Imm(32), IntSrc::Reg(Bank::SecondaryAttr, 16))
                .unwrap(),
            asm::ldmem(Dest::new(t, 0), 4, (Bank::SecondaryAttr, 20), IntSrc::Reg(t, 8), IntSrc::Imm(0)).unwrap(),
        ];
        let w = windows(&blob(code, open_array(8192), vec![(0, 0x0001_0010)])).unwrap();
        assert_eq!(w, vec![MemWindow { buffer_index: 0, bytes: 8192, base_sa: 20, base_offset: 0, per_draw: false }]);
    }

    /// A buffer far past the uniform binding, read only through `16 * (i & 0xffff) + ptr` (the
    /// step's 16-bit input is `src1`, the constant a literal in `src0`): the window is cut to the
    /// 1 MiB that arithmetic can reach, binds as read-only STORAGE, and the module that declares
    /// it validates. A program that fits keeps its uniform declaration byte for byte.
    #[test]
    fn an_oversized_window_is_cut_to_its_reach_and_bound_as_storage() {
        let _guard = crate::arm_test_guard();
        let t = Bank::Temp;
        let code = vec![
            asm::imad_step(false, false, Dest::new(t, 8), (Bank::SecondaryAttr, 16), IntSrc::Reg(Bank::PrimaryAttr, 0), IntSrc::Reg(Bank::SecondaryAttr, 20))
                .unwrap(),
            asm::ldmem(Dest::new(t, 0), 4, (t, 8), IntSrc::Imm(0), IntSrc::Imm(0)).unwrap(),
        ];
        let bytes = blob(code, ParamSpec::uniform_buffer("g_Grid", 0, 4 << 20), vec![(0, 16)]);
        let w = windows(&bytes).unwrap();
        assert_eq!(w, vec![MemWindow { buffer_index: 0, bytes: 0xffff * 16 + 16, base_sa: 20, base_offset: 0, per_draw: false }]);
        assert!(mem_window_storage(&w));
        assert!(mem_window_decl(0, 1, "gxp_mem", &w).contains("var<storage, read> gxp_mem: array<vec4<u32>, 65537>;"));
        let (_, module) = crate::recompile_vertex_module(&bytes).expect("recompiles");
        assert!(module.wgsl.contains("var<storage, read> gxp_mem"), "{}", module.wgsl);
        let parsed = naga::front::wgsl::parse_str(&module.wgsl).unwrap_or_else(|e| panic!("{e}\n{}", module.wgsl));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&parsed)
            .unwrap_or_else(|e| panic!("{e:?}\n{}", module.wgsl));

        let small = [MemWindow { buffer_index: 0, bytes: 80, base_sa: 3, base_offset: 0, per_draw: false }];
        assert_eq!(mem_window_decl(0, 1, "gxp_mem", &small), "@group(0) @binding(1) var<uniform> gxp_mem: array<vec4<u32>, 6>;\n");
    }

    /// The cut is refused - the declared size stands - when anything else reads the pointer,
    /// or the computed address feeds anything but a load. Here the address is also ADDED to,
    /// so no bound is established and the 4 MiB window binds whole.
    #[test]
    fn an_address_that_escapes_into_arithmetic_is_not_bounded() {
        let _guard = crate::arm_test_guard();
        let t = Bank::Temp;
        let code = vec![
            asm::imad_step(false, false, Dest::new(t, 8), (Bank::PrimaryAttr, 0), IntSrc::Imm(16), IntSrc::Reg(Bank::SecondaryAttr, 20))
                .unwrap(),
            asm::imad_step(false, false, Dest::new(t, 9), (t, 8), IntSrc::Imm(1), IntSrc::Imm(4)).unwrap(),
            asm::ldmem(Dest::new(t, 0), 4, (t, 9), IntSrc::Imm(0), IntSrc::Imm(0)).unwrap(),
        ];
        let w = windows(&blob(code, ParamSpec::uniform_buffer("g_Grid", 0, 4 << 20), vec![])).unwrap();
        assert_eq!(w[0].bytes, 4 << 20);
        assert!(mem_window_storage(&w));
    }
}
