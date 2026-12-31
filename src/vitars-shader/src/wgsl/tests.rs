use super::*;
use crate::ir::{SopFactor, SopOp, TestAlu, TestCmp, TestReduce, TexLod};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::container::ProgramKind;
    use crate::ir::{Bank, Instr, Predicate};

    /// A conformance case binds a stand-in with no texture state, so the rewrite drops the
    /// texture's own LOD bias and keeps the INSTRUCTION's mode: an implicit sample the emitter
    /// biased only by the texture stays tag 0 (not Bias), and a program bias keeps its own term.
    /// Left in, the case module reads `gxp_depth`, which its wrapper does not declare.
    #[test]
    fn a_case_drops_the_texture_bias_and_keeps_the_lod_mode() {
        let b = texture_bias(1);
        let body = format!(
            "  let _tex0 = textureSampleBias(t1, s1, vec2<f32>(r0.x, r0.y), {b});\n  \
             let _tex1 = textureSampleBias(t1, s1, vec2<f32>(r0.x, r0.y), r2.x + {b});\n  \
             let _tex2 = textureSampleLevel(t1, s1, vec2<f32>(r0.x, r0.y), r2.y);\n"
        );
        let (out, units) = substitute_constant_samples(&body, ProgramKind::Fragment);
        assert_eq!(units, vec![1]);
        assert!(!out.contains("gxp_depth"), "the draw-state bias survived:\n{out}");
        let lines: Vec<&str> = out.lines().collect();
        assert!(lines[0].contains("= gxp_case_tex(1u, ") && !lines[0].contains("texl"), "{}", lines[0]);
        assert!(lines[1].ends_with("), 1u, vec4<f32>(r2.x, 0.0, 0.0, 0.0));"), "{}", lines[1]);
        assert!(lines[2].ends_with("), 2u, vec4<f32>(r2.y, 0.0, 0.0, 0.0));"), "{}", lines[2]);
    }

    /// THE EMITTER'S CONSTANT AND THE REFERENCE'S CONSTANT ARE ONE FACT, AND THEY DRIFTED.
    ///
    /// [`src_channel`] builds a WGSL literal for a constant operand channel;
    /// [`cnst6_channel_value`] returns the number the interpreter uses for the same channel.
    /// They were written separately and disagreed for every selector but bank 0 - `pos * 1.0`
    /// against `pos * 0.0` on a real vertex program, which is a collapsed mesh.
    ///
    /// This evaluates the emitted LITERAL and requires it to equal the value function, over
    /// every index and selector in both precisions. It is deliberately a parse of the emitted
    /// text rather than a shared call, because the emitted text is what the GPU runs: a change
    /// that alters the string without altering the value function fails here.
    #[test]
    fn the_emitted_constant_and_the_reference_constant_are_the_same_number() {
        /// Evaluate the exact literal forms the constant arm of `src_channel` produces.
        fn eval(lit: &str) -> f32 {
            if let Some(hex) = lit.strip_prefix("bitcast<f32>(").and_then(|s| s.strip_suffix("u)")) {
                return f32::from_bits(u32::from_str_radix(hex.trim_start_matches("0x"), 16).unwrap());
            }
            if let Some(hex) = lit
                .strip_prefix("unpack2x16float(")
                .and_then(|s| s.strip_suffix("u)[0]"))
            {
                let bits = u32::from_str_radix(hex.trim_start_matches("0x"), 16).unwrap();
                return f16_bits_to_f32(bits as u16);
            }
            lit.parse().unwrap_or_else(|_| panic!("unrecognised constant literal `{lit}`"))
        }

        for index in 0u8..64 {
            for sel in 0u8..8 {
                for (prec, half) in [(Prec::F32, false), (Prec::F16, true)] {
                    let mut op = Operand::plain(Bank::Constant, index, 0);
                    op.swizzle = [sel; 4];
                    let emitted = src_channel(&op, 0, prec).expect("the float views always emit");
                    let reference =
                        cnst6_channel_value(index, sel, half, false).expect("the float views always have a value");
                    let e = eval(&emitted);
                    assert_eq!(
                        e.to_bits(),
                        reference.to_bits(),
                        "constant index {index} selector {sel} half={half}: emitter `{emitted}` = {e}, reference {reference}"
                    );
                }
                // The 8-bit view has no established constant TABLE and both sides must refuse a
                // table read rather than substitute a float bank's entry - but the four inline
                // constants (selectors 4..7) are a property of the selector alone and both
                // sides do supply those. The agreement has to hold in either direction.
                let mut op = Operand::plain(Bank::Constant, index, 0);
                op.swizzle = [sel; 4];
                let emitted = src_channel(&op, 0, Prec::Fx8);
                let reference = cnst6_channel_value(index, sel, false, true);
                assert_eq!(
                    emitted.is_some(),
                    reference.is_some(),
                    "8-bit constant index {index} selector {sel}: emitter {emitted:?}, reference {reference:?}"
                );
                if let (Some(e), Some(r)) = (emitted, reference) {
                    assert_eq!(eval(&e).to_bits(), r.to_bits(), "8-bit selector {sel}");
                }
            }
        }
    }

    fn instr(op: Op, dest: Option<Operand>, srcs: Vec<Operand>) -> Instr {
        Instr {
            op,
            pred: Predicate::Always,
            dest,
            write_mask: [true; 4],
            srcs,
            half_precision: false,
            raw: 0,
            group: 0,
            blocked: None,
        }
    }

    fn shader(instrs: Vec<Instr>) -> Shader {
        Shader { kind: ProgramKind::Fragment, instrs }
    }

    /// An F32 register read as the emitter writes it (the register file is raw `u32`).
    fn rd(bank: &str, reg: u32) -> String {
        format!("bitcast<f32>({bank}[{reg}])")
    }

    /// An F32 register store statement as the emitter writes it.
    fn st(bank: &str, reg: u32, expr: &str) -> String {
        format!("{bank}[{reg}] = bitcast<u32>({expr});")
    }

    /// The four BYTES of one register, addressed by the component selector - the 8-bit VPCK
    /// widths, at both ends.
    ///
    /// The evidence is a football title's fragment secondary: ONE `U8 -> F16` VPCK repeated
    /// four times under an SMLSI in SWIZZLE mode, whose byte `0xe1` walks selectors 1,0,2,3
    /// over a FIXED source register while the destination steps -2 registers a time. The
    /// primary stream then dots the four results against one sampled RGBA, and the four
    /// parameters the source register holds are the title's `EBR`/`EBG`/`EBB`/`EBA`, declared
    /// `Uniform U8 comps 1` - so selector 1 must be the GREEN byte of that ONE register. Under
    /// the 16-bit rule (`index + (sel >> 1)`) selector 1 would be the high HALF of the same
    /// register and selector 2 a different register entirely, and the dot would be of four
    /// values that are not those four parameters.
    #[test]
    fn an_eight_bit_pack_selector_counts_bytes_inside_one_register() {
        let src = |sel: u8| {
            let mut o = Operand::plain(Bank::SecondaryAttr, 36, 2);
            o.swizzle = [sel; 4];
            o
        };
        let dest = Operand::plain(Bank::SecondaryAttr, 60, 2);
        for (sel, lo) in [(0u8, 0u32), (1, 8), (2, 16), (3, 24)] {
            let mut i = instr(Op::PackFromInt { bits: 8, signed: false, norm: false }, Some(dest), vec![src(sel)]);
            i.write_mask = [true, false, false, false];
            let wgsl = emit_fragment(&shader(vec![i])).unwrap();
            // ONE register - the operand's own - and the byte at the selector's position.
            assert!(wgsl.contains("sa[36]"), "selector {sel} must read the operand's register:
{wgsl}");
            assert!(!wgsl.contains("sa[37]"), "selector {sel} must not reach a second register:
{wgsl}");
            let want =
                if lo == 0 { "(sa[36] & 0xffu)".to_string() } else { format!("(sa[36] >> {lo}u)") };
            assert!(
                wgsl.contains(&want) || wgsl.contains(&format!("((sa[36] >> {lo}u) & 0xffu)")),
                "selector {sel} must read byte {} of sa[36]:
{wgsl}",
                lo / 8
            );
        }
        // And the same-width copy writes a byte where it read one, leaving the other three
        // alone - the byte broadcast the same title emits (`sa[2]` bytes 1 and 2 from `sa[0]`
        // byte 0). A whole-register store would clear the partners.
        let mut copy =
            instr(Op::PackIntCopy { bits: 8, dest_bits: 8, signed: false }, Some(Operand::plain(Bank::SecondaryAttr, 2, 2)), vec![src(0)]);
        copy.write_mask = [false, true, false, false];
        let wgsl = emit_fragment(&shader(vec![copy])).unwrap();
        assert!(
            wgsl.contains("sa[2] = (sa[2] & 0xffff00ffu) | (((sa[36] & 0xffu) & 0xffu) << 8u);"),
            "a byte copy is a read-modify-write of ONE byte:
{wgsl}"
        );
    }

    /// A GATHER whose destination ALIASES its coordinate operand is emitted through the
    /// staging path, and that path names its temporary after the CHANNEL - which gave the four
    /// texel stores and the four coefficient stores the same four names in one block. WGSL
    /// rejects the redefinition, Vulkan then refuses the pipeline, and the renderer DROPS every
    /// draw that pair ever makes: a whole shadow-filtered material family vanishes from the
    /// frame over a name collision. Two of a retail title's pairs did exactly that.
    ///
    /// Pinned by asserting no `let` name is declared twice, rather than by naming `g4`: what
    /// has to hold is uniqueness, not a particular spelling.
    #[test]
    fn a_gather_that_aliases_its_coordinate_declares_each_temporary_once() {
        // Destination within OPERAND_REGISTER_SPAN of the source, which is what turns staging
        // on - the condition the shipping failure needed and the plain test above does not meet.
        let d = Operand::plain(Bank::PrimaryAttr, 6, 2);
        let coord = Operand::plain(Bank::PrimaryAttr, 4, 2);
        let wgsl = emit_fragment(&shader(vec![instr(
            Op::TexGather { unit: 3, coords: 2, coord_half: false },
            Some(d),
            vec![coord],
        )]))
        .unwrap();
        assert!(wgsl.contains("let g0 ="), "the staging path must be the one under test:
{wgsl}");
        let mut seen = std::collections::BTreeSet::new();
        for line in wgsl.lines() {
            let t = line.trim();
            let Some(rest) = t.strip_prefix("let ") else { continue };
            let name = rest.split(|c: char| !c.is_ascii_alphanumeric() && c != '_').next().unwrap();
            assert!(seen.insert(name.to_string()), "`{name}` is declared twice:
{wgsl}");
        }
        // And all eight stores still happen: four texels and four coefficients.
        assert_eq!(wgsl.matches("let g").count(), 8, "got:
{wgsl}");
    }

    /// GATHER4 writes SIX registers from one footprint: four gathered texels at `dest + 0..3`
    /// and four F16 bilinear coefficients at `dest + 4..5`. The COEFFICIENT ORDER is the
    /// reverse of the gather order, which is what the only consumer in the corpus asks for -
    /// it reduces the two with `dot(gathered.wzyx, coeff.xyzw)` - so `coeff[k]` must be the
    /// weight of `gathered[3 - k]`. Getting that backwards mis-weights the filter inside a
    /// texel with nothing to say so, which is why it is pinned here.
    #[test]
    fn gather4_writes_its_texels_then_its_reversed_coefficients() {
        let d = Operand::plain(Bank::Temp, 0, 0);
        let coord = Operand::plain(Bank::PrimaryAttr, 8, 2);
        let wgsl = emit_fragment(&shader(vec![instr(
            Op::TexGather { unit: 3, coords: 2, coord_half: false },
            Some(d),
            vec![coord],
        )]))
        .unwrap();
        assert!(wgsl.contains("textureGather(0u, t3, s3,"), "got:\n{wgsl}");
        // The fractional position of the same 2x2 a bilinear filter would take.
        assert!(wgsl.contains("fract("), "the coefficients need the bilinear fractions:\n{wgsl}");
        assert!(wgsl.contains("textureDimensions(t3, 0u)"), "got:\n{wgsl}");
        for (c, lane) in ["x", "y", "z", "w"].iter().enumerate() {
            assert!(
                wgsl.contains(&format!("r[{c}] = bitcast<u32>(_g0.{lane});")),
                "gathered texel {c} must land at r[{c}]:\n{wgsl}"
            );
        }
        // coeff[0] weights gathered[3] = the (x0,y0) texel, coeff[3] weights gathered[0].
        assert!(wgsl.contains("(1.0 - _gf0.x) * (1.0 - _gf0.y)"), "got:\n{wgsl}");
        assert!(wgsl.contains("(1.0 - _gf0.x) * _gf0.y"), "got:\n{wgsl}");
        // Four F16 coefficients occupy TWO registers past the four gathered texels, each
        // register's two halves folded into one write (see `Dest::flush`).
        assert!(wgsl.contains("r[4] = gxp_hpk("), "coefficients start at dest + 4:\n{wgsl}");
        assert!(wgsl.contains("r[5] = gxp_hpk("), "coefficients span two registers:\n{wgsl}");
        assert!(!wgsl.contains("r[6]"), "a gather writes six registers, not more:\n{wgsl}");
    }

    /// VTSTMSK writes ONE VALUE PER CHANNEL rather than reducing to a predicate bit, and the
    /// numeric mask is `1.0` where the test holds.
    #[test]
    fn vtstmsk_writes_a_numeric_mask_on_every_channel() {
        let d = Operand::plain(Bank::Internal, 0, 0);
        let a = Operand::plain(Bank::Temp, 0, 0);
        let b = Operand::plain(Bank::Internal, 0, 0);
        // The real program broadcasts a reference value into i0 first, and the fragment
        // internal-read guard requires it: an unwritten internal lane is unmodelled input.
        let wgsl = emit_fragment(&shader(vec![
            instr(Op::Mov, Some(d), vec![Operand::plain(Bank::PrimaryAttr, 4, 2)]),
            instr(Op::TestMask { alu: TestAlu::Sub, cmp: TestCmp::Gt, byte_mask: false }, Some(d), vec![a, b]),
        ]))
        .unwrap();
        assert!(!wgsl.contains("p[0] ="), "a mask writes no predicate:\n{wgsl}");
        for c in 0..4u32 {
            assert!(
                wgsl.contains(&format!("i[{c}] = bitcast<u32>(g{c});")),
                "channel {c} must be written:\n{wgsl}"
            );
        }
        assert!(wgsl.contains("select(0.0, 1.0,"), "the mask is numeric:\n{wgsl}");
        // The internal registers are four F32 lanes whatever the precision, so a four-channel
        // mask lands on i[0..3] rather than on two packed registers.
        assert!(wgsl.contains("i[3] ="), "the fourth channel needs a fourth lane:\n{wgsl}");
    }
    /// THE WORD THAT PANICKED A USER'S RUN, EMITTED.
    ///
    /// `0x7802019271f6a839`: the unsigned 16-bit VTSTMSK. The decoder now translates it (see
    /// `decode_grp_test_mask`); this pins what comes out, because unblocking the decoder buys
    /// nothing if the emitter refuses - the pair would hard-fail exactly as before, one layer
    /// down.
    ///
    /// It is a FACING TEST: `GLOBAL[16]` is the back-face register, which this project and the
    /// vendor's own header independently name, so the shader is asking "is this face front or
    /// back" and depositing a 16-bit all-ones mask for the answer.
    /// The OTHER half of the same idiom, and the instruction that panicked the run after the
    /// VTSTMSK above was unblocked: `0x48090881a00cc79f`, a BITWISE SHIFT-LEFT test.
    ///
    /// The program writes a `0x0000FFFF`-or-zero facing mask with the VTSTMSK, then shifts THAT
    /// register left by 31 and asks whether the result is positive - which keeps bit 0 of the
    /// mask and nothing else. Two things this pins that a reader could otherwise "simplify"
    /// away, both of which silently invert the test:
    ///
    /// * the comparison is UNSIGNED (`> 0u`). `0xFFFF << 31` is `0x80000000`, which is a large
    ///   positive number to this family and a NEGATIVE one to a signed compare.
    /// * there is no clamp on the shift amount, because the decoder refuses any amount that is
    ///   not an inline immediate below 32.
    #[test]
    fn vtst_bitwise_shift_left_tests_bit_zero_of_the_facing_mask() {
        let pa15 = Operand::plain(Bank::PrimaryAttr, 15, 2);
        let amount = Operand::plain(Bank::Immediate, 31, 2);
        let wgsl = emit_fragment(&shader(vec![instr(
            Op::Test {
                alu: TestAlu::BitShl,
                cmp: TestCmp::Gt,
                reduce: TestReduce::Channel(0),
                pdst: 0,
                write_back: false,
            },
            None,
            vec![pa15, amount],
        )]))
        .unwrap();
        assert!(wgsl.contains("p[0] = ((pa[15] << 31u) > 0u);"), "raw unsigned shift test:
{wgsl}");
        // Not through the float path: a bitcast here would read 0x0000FFFF as a denormal.
        assert!(!wgsl.contains("bitcast<f32>(pa[15])"), "no float view:
{wgsl}");
        // And it must not have become a signed compare on the way out.
        assert!(!wgsl.contains("bitcast<i32>"), "unsigned, not signed:
{wgsl}");
    }

    #[test]
    fn vtstmsk_u16_writes_a_raw_sixteen_bit_mask_on_one_channel() {
        let d = Operand::plain(Bank::PrimaryAttr, 15, 2);
        let g = Operand::plain(Bank::Global, 16, 1);
        let sa = Operand::plain(Bank::SecondaryAttr, 57, 3);
        let wgsl = emit_fragment(&shader(vec![instr(
            Op::TestMask { alu: TestAlu::IntSub16U, cmp: TestCmp::Eq, byte_mask: false },
            Some(d),
            vec![g, sa],
        )]))
        .unwrap();
        // The comparison is on the LOW 16 BITS of each raw lane. Two lanes differing only
        // above bit 15 are equal to the device, and a 32-bit compare would call them different.
        assert!(wgsl.contains("& 0xffffu"), "masked to 16 bits:
{wgsl}");
        // 0xFFFF for true, 0 for false - the pair both readings of the mask field agree on.
        assert!(wgsl.contains("select(0u, 0xffffu,"), "an all-ones 16-bit mask:
{wgsl}");
        // Written as a RAW lane. Going through the float store would bitcast the pattern and
        // change the bits a later raw-lane read sees.
        assert!(wgsl.contains("pa[15] ="), "channel x of pa[15]:
{wgsl}");
        assert!(!wgsl.contains("bitcast<u32>(g0)"), "not through the float store path:
{wgsl}");
        // ONE channel: the count comes from the ALU family, so pa[16..18] are untouched.
        for r in ["pa[16]", "pa[17]", "pa[18]"] {
            assert!(!wgsl.contains(r), "{r} must not be written:
{wgsl}");
        }
        // And it really is the facing register on the other side of the compare.
        assert!(wgsl.contains("front_facing") || wgsl.contains("FrontFacing"), "reads facing:
{wgsl}");
    }

    #[test]
    fn emits_scalarised_mul_over_channels() {
        // o[base..] = r[..] * sa[..], full mask -> 4 statements, one per channel.
        let d = Operand::plain(Bank::Output, 0, 1);
        let a = Operand::plain(Bank::Temp, 4, 0);
        let b = Operand::plain(Bank::SecondaryAttr, 8, 3);
        let wgsl = emit_fragment(&shader(vec![instr(Op::Mul, Some(d), vec![a, b])])).unwrap();
        assert!(wgsl.contains(&st("o", 0, &format!("({} * {})", rd("r", 4), rd("sa", 8)))), "got:\n{wgsl}");
        assert!(wgsl.contains(&st("o", 3, &format!("({} * {})", rd("r", 7), rd("sa", 11)))), "got:\n{wgsl}");
    }

    /// The 8-bit combiner emits its whole term structure, reads its sources as BYTES, and
    /// writes one byte back without disturbing the other three.
    ///
    /// The byte view is the part worth a test of its own: the flag this instruction writes in
    /// the real corpus is the bit pattern 0x00000001, which read as an f32 is a denormal that
    /// compares equal to zero. An F32 read here would emit WGSL that validates, runs, and
    /// silently disables the alpha test the flag gates.
    #[test]
    fn emits_the_eight_bit_combiner_as_bytes() {
        let d = Operand::plain(Bank::Temp, 0, 0);
        let a = Operand::plain(Bank::SecondaryAttr, 9, 3);
        let b = Operand::plain(Bank::Temp, 4, 0);
        let mut ins = instr(
            Op::Sop2 {
                color: SopOp::Add,
                alpha: SopOp::Add,
                f1: SopFactor::Zero,
                f1_complement: true,
                f2: SopFactor::Zero,
                f2_complement: false,
                alpha_coeffs: None,
            },
            Some(d),
            vec![a, b],
        );
        ins.write_mask = [true, false, false, false];
        let wgsl = emit_fragment(&shader(vec![ins])).unwrap();
        assert!(
            wgsl.contains("(1.0 - 0.0) * unpack4x8unorm(sa[9])[0]"),
            "the complemented zero coefficient multiplies src1, making the term a copy:\n{wgsl}"
        );
        assert!(
            wgsl.contains("0.0 * unpack4x8unorm(r[4])[0]"),
            "the second term is scaled to nothing but is still READ:\n{wgsl}"
        );
        assert!(
            wgsl.contains("r[0] = (r[0] & 0xffffff00u) |"),
            "channel 0 is byte 0, and the other three bytes survive the write:\n{wgsl}"
        );
        assert!(!wgsl.contains("r[1] ="), "one register, not four:\n{wgsl}");
    }

    /// The 8-bit TEST reads its operands as bytes too, and from the register the combiner
    /// wrote. Same reason as above: an F32 read of the flag register compares a denormal
    /// against zero and reports equal.
    #[test]
    fn emits_the_eight_bit_test_as_bytes() {
        let a = Operand::plain(Bank::Temp, 0, 0);
        let b = Operand::plain(Bank::SecondaryAttr, 7, 3);
        let ins = instr(
            Op::Test {
                alu: TestAlu::Fx8Sub,
                cmp: TestCmp::Eq,
                reduce: TestReduce::Channel(0),
                pdst: 1,
                write_back: false,
            },
            None,
            vec![a, b],
        );
        let wgsl = emit_fragment(&shader(vec![ins])).unwrap();
        assert!(
            wgsl.contains("p[1] = ((unpack4x8unorm(r[0])[0] - unpack4x8unorm(sa[7])[0]) == 0.0)"),
            "got:\n{wgsl}"
        );
    }

    #[test]
    fn honours_partial_write_mask() {
        // Registers far enough apart that the destination cannot alias a source - this is a
        // test about the write MASK, and an aliasing destination would also (correctly) stage
        // the stores through temporaries, which is a different property with its own test.
        let d = Operand::plain(Bank::Temp, 2, 0);
        let a = Operand::plain(Bank::Temp, 8, 0);
        let b = Operand::plain(Bank::Temp, 12, 0);
        let mut ins = instr(Op::Add, Some(d), vec![a, b]);
        ins.write_mask = [true, false, true, false];
        let wgsl = emit_fragment(&shader(vec![ins])).unwrap();
        assert!(wgsl.contains(&st("r", 2, &format!("({} + {})", rd("r", 8), rd("r", 12)))), "got:\n{wgsl}");
        assert!(wgsl.contains(&st("r", 4, &format!("({} + {})", rd("r", 10), rd("r", 14)))), "got:\n{wgsl}"); // channel 2
        assert!(!wgsl.contains("r[3] ="), "channel 1 masked out:\n{wgsl}");
        assert!(!wgsl.contains("r[5] ="), "channel 3 masked out:\n{wgsl}");
    }

    #[test]
    fn swizzle_lanes_and_constants_and_mods() {
        let d = Operand::plain(Bank::Output, 0, 1);
        let mut a = Operand::plain(Bank::Temp, 10, 0);
        a.swizzle = [1, 1, 5, 3]; // y, y, const 1.0, w
        a.neg = true;
        let b = Operand::plain(Bank::Temp, 20, 0);
        let mut ins = instr(Op::Add, Some(d), vec![a, b]);
        ins.write_mask = [true, false, true, false];
        let wgsl = emit_fragment(&shader(vec![ins])).unwrap();
        assert!(wgsl.contains(&st("o", 0, &format!("((-{}) + {})", rd("r", 11), rd("r", 20)))), "got:\n{wgsl}"); // ch0: -r[10+1]
        assert!(wgsl.contains(&st("o", 2, &format!("((-1.0) + {})", rd("r", 22)))), "got:\n{wgsl}"); // ch2: const 1.0
    }

    /// A predicated implicit-LOD sample is taken ABOVE its predicate's `if` and only the store
    /// stays conditional - Tint refuses a `textureSample` in non-uniform control flow, and the
    /// hardware computes the quad's LOD regardless (see the hoist in `emit_instr`).
    #[test]
    fn a_predicated_implicit_sample_is_hoisted_above_its_if() {
        let d = Some(Operand::plain(Bank::Temp, 0, 0));
        let uv = Operand::plain(Bank::Temp, 8, 0);
        let mut ins = instr(Op::Tex { unit: 1, coords: 2, coord_half: false, lod: TexLod::Implicit }, d, vec![uv]);
        ins.pred = Predicate::IfNotP(0);
        let wgsl = emit_fragment(&shader(vec![ins])).unwrap();
        let sample = wgsl.find("let gxp_texh0 = textureSampleBias(t1, s1,").unwrap_or_else(|| panic!("not hoisted:\n{wgsl}"));
        let cond = wgsl.find("if (!p[0]) {").unwrap_or_else(|| panic!("no predicate:\n{wgsl}"));
        assert!(sample < cond, "the sample must precede the predicate's if:\n{wgsl}");
        assert!(wgsl[cond..].contains("gxp_texh0.x"), "the store reads the hoisted sample:\n{wgsl}");
        assert!(!wgsl[cond..].contains("textureSample"), "no sample left inside the if:\n{wgsl}");
        // An unpredicated sample is emitted where it stands, as before.
        let plain = emit_fragment(&shader(vec![instr(
            Op::Tex { unit: 1, coords: 2, coord_half: false, lod: TexLod::Implicit },
            Some(Operand::plain(Bank::Temp, 0, 0)),
            vec![uv],
        )]))
        .unwrap();
        assert!(plain.contains("let _tex0 = textureSampleBias(t1, s1,") && !plain.contains("gxp_texh"), "got:\n{plain}");
    }

    #[test]
    fn emits_min_max_frc_dpdx_and_dot() {
        // The two-source FRC reading is what is asserted below - see `frc_two_source`.
        set_frc_two_source_for_thread(Some(true));
        // Non-aliasing registers, for the same reason as `honours_partial_write_mask`.
        let d = || Some(Operand::plain(Bank::Temp, 0, 0));
        let a = Operand::plain(Bank::Temp, 8, 0);
        let b = Operand::plain(Bank::Temp, 12, 0);
        let mn = emit_fragment(&shader(vec![instr(Op::Min, d(), vec![a, b])])).unwrap();
        assert!(mn.contains(&st("r", 0, &format!("min({}, {})", rd("r", 8), rd("r", 12)))), "got:\n{mn}");
        let fr = emit_fragment(&shader(vec![instr(Op::Frc, d(), vec![a])])).unwrap();
        assert!(fr.contains(&st("r", 0, &format!("fract({})", rd("r", 8)))), "got:\n{fr}");
        // FRC is `src1 - floor(src2)`: one value named twice is the fractional part...
        let fr = emit_fragment(&shader(vec![instr(Op::Frc, d(), vec![a, a])])).unwrap();
        assert!(fr.contains(&st("r", 0, &format!("fract({})", rd("r", 8)))), "got:\n{fr}");
        // ...and two different ones floor the SECOND (an RGBM encode's `0 - floor(-m)`).
        let fr = emit_fragment(&shader(vec![instr(Op::Frc, d(), vec![a, b])])).unwrap();
        assert!(fr.contains(&st("r", 0, &format!("({} - floor({}))", rd("r", 8), rd("r", 12)))), "got:\n{fr}");
        // ...but one register named with swizzles that differ only in UNWRITTEN lanes
        // (`frc d.x, r.xyzw, r.xxxx`, the common encoding) is still one value: `fract`.
        let mut ax = a;
        ax.swizzle = [0, 0, 0, 0];
        let mut one = instr(Op::Frc, d(), vec![a, ax]);
        one.write_mask = [true, false, false, false];
        let fr = emit_fragment(&shader(vec![one])).unwrap();
        assert!(fr.contains(&st("r", 0, &format!("fract({})", rd("r", 8)))) && !fr.contains("floor("), "got:\n{fr}");
        // SUBFLR always floors its second source, even with the FRC knob off.
        set_frc_two_source_for_thread(Some(false));
        let sf = emit_fragment(&shader(vec![instr(Op::SubFlr, d(), vec![a, b])])).unwrap();
        assert!(sf.contains(&st("r", 0, &format!("({} - floor({}))", rd("r", 8), rd("r", 12)))), "got:\n{sf}");
        set_frc_two_source_for_thread(Some(true));
        let dx = emit_fragment(&shader(vec![instr(Op::Dsx, d(), vec![a])])).unwrap();
        assert!(dx.contains(&st("r", 0, &format!("dpdx({})", rd("r", 8)))), "got:\n{dx}");
        let dt = emit_fragment(&shader(vec![instr(Op::Dot { components: 4 }, d(), vec![a, b])])).unwrap();
        assert!(dt.contains(&st("r", 0, &format!("({})", (0..4).map(|c| format!("{} * {}", rd("r", 8 + c), rd("r", 12 + c))).collect::<Vec<_>>().join(" + ")))), "got:\n{dt}");
    }

    /// An instruction whose destination shares registers with a source must read every source
    /// BEFORE it writes any channel, because that is what the hardware does.
    ///
    /// The shape here is the one that was miscompiling a title's display composite: the last
    /// step of a Reinhard tonemap, `dest.xyz = src.zzz * src.xxx`, with `dest` and both sources
    /// the same register pair. Emitted as three independent statements, channel x overwrote the
    /// `1/(1+L)` term before channels y and z read it, so green and blue picked up an extra
    /// factor of the luminance while red stayed correct - a frame too dark and too red, with a
    /// perfectly correct-looking shader.
    #[test]
    fn an_instruction_whose_dest_aliases_a_source_reads_before_it_writes() {
        let d = Operand::plain(Bank::Temp, 2, 0);
        let mut zzz = Operand::plain(Bank::Temp, 2, 0);
        zzz.swizzle = [2, 2, 2, 2];
        let mut xxx = Operand::plain(Bank::Temp, 2, 0);
        xxx.swizzle = [0, 0, 0, 0];
        let mut ins = instr(Op::Mul, Some(d), vec![zzz, xxx]);
        ins.write_mask = [true, true, true, false];
        let wgsl = emit_fragment(&shader(vec![ins])).unwrap();
        // Every read is a `let` ahead of every store, so no store can be observed by a later
        // channel of the same instruction.
        let first_store = wgsl.find("r[2] = ").expect("a store");
        for c in 0..3 {
            let read = wgsl.find(&format!("let g{c} = ")).unwrap_or_else(|| panic!("channel {c} staged:\n{wgsl}"));
            assert!(read < first_store, "channel {c} is read after a store:\n{wgsl}");
        }
        // And the temporaries are block-scoped, so two such instructions cannot collide.
        assert!(wgsl.contains("  {\n"), "staged stores are wrapped in a block:\n{wgsl}");
    }

    /// The complement: an ordinary instruction that cannot alias keeps the direct, readable
    /// one-statement-per-channel form. Staging everything would be correct too, and would make
    /// every emitted module harder to read for no gain.
    #[test]
    fn an_instruction_that_cannot_alias_stores_directly() {
        let d = Operand::plain(Bank::Temp, 0, 0);
        let a = Operand::plain(Bank::Temp, 8, 0);
        let b = Operand::plain(Bank::Temp, 12, 0);
        let wgsl = emit_fragment(&shader(vec![instr(Op::Mul, Some(d), vec![a, b])])).unwrap();
        assert!(!wgsl.contains("let g0 ="), "no staging needed:\n{wgsl}");
    }

    #[test]
    fn unsupported_op_hard_fails_naming_it() {
        let bad = instr(Op::Todo("tex"), None, vec![]);
        let err = emit_fragment(&shader(vec![bad])).unwrap_err();
        match &err {
            EmitError::UnsupportedOp { op, .. } => assert_eq!(*op, "tex"),
            other => panic!("expected UnsupportedOp, got {other:?}"),
        }
        assert!(err.to_string().contains("tex"));
    }

    /// The one established GLOBAL register, on the REAL captured word. The whole instruction
    /// decodes to `p0 = ((GLOBAL[16] & 1) != 0)` and emits as the per-fragment facing bit, so
    /// the predicated move after it selects the flipped normal exactly on the faces the guest
    /// shades two-sided. The polarity here is the one that renders the car liveries; see
    /// [`global_u32_expr`] for why it is measured rather than reasoned.
    #[test]
    fn global16_bit0_is_the_facing_bit() {
        // frag_82d27fb0 #2 (and byte-identically in frag_82ed89c0); the `skipinv` variant
        // 0x488b... in frag_82d1bd50 differs only in bit 55 and must translate the same.
        for raw in [0x480b_0281_600c_2801u64, 0x488b_0281_600c_2801u64] {
            let ins = crate::usse::decode(raw);
            assert!(ins.blocked.is_none(), "{raw:#018x} must decode: {:?}", ins.blocked);
            assert!(
                matches!(ins.op, Op::Test { alu: TestAlu::BitAnd, cmp: TestCmp::Ne, reduce: crate::ir::TestReduce::Channel(0), pdst: 0, write_back: false }),
                "{raw:#018x} decoded as {:?}",
                ins.op
            );
            assert_eq!((ins.srcs[0].bank, ins.srcs[0].index), (Bank::Global, 16));
            assert_eq!((ins.srcs[1].bank, ins.srcs[1].index), (Bank::Immediate, 1));

            let wgsl = emit_fragment(&shader(vec![ins])).unwrap();
            assert!(
                wgsl.contains("p[0] = ((select(0u, 1u, gxp_front_facing) & 1u) != 0u);"),
                "got:\n{wgsl}"
            );
        }
    }

    /// The facing reading is scoped to the one register it was derived from, in the one stage
    /// that has a facing bit, read by the one operation that reads it as raw bits. Everything
    /// else hard-fails naming the GLOBAL index rather than inheriting a value.
    #[test]
    fn any_other_global_read_hard_fails_naming_its_index() {
        let test_of = |global: u8| {
            instr(
                Op::Test { alu: TestAlu::BitAnd, cmp: TestCmp::Ne, reduce: crate::ir::TestReduce::Channel(0), pdst: 0, write_back: false },
                None,
                vec![Operand::plain(Bank::Global, global, 1), Operand::plain(Bank::Immediate, 1, 2)],
            )
        };
        // A different GLOBAL index, same instruction shape.
        match emit_fragment(&shader(vec![test_of(17)])).unwrap_err() {
            EmitError::UnmodeledGlobal { global, .. } => assert_eq!(global, 17),
            other => panic!("expected UnmodeledGlobal, got {other:?}"),
        }
        // The refusal carries the register's NAME from the special-bank definitions, so the
        // next reader knows what to establish - and still refuses.
        let err = emit_fragment(&shader(vec![test_of(24)])).unwrap_err();
        assert!(matches!(err, EmitError::UnmodeledGlobal { global: 24, .. }), "{err:?}");
        assert!(err.to_string().contains("register 24 (TILEY)"), "{err}");
        assert_eq!(global_register_name(35), None);
        // GLOBAL[16] in a VERTEX program: there is no per-fragment facing bit there.
        let vsh = Shader { kind: ProgramKind::Vertex, instrs: vec![test_of(16)] };
        match emit_body(&vsh).unwrap_err() {
            EmitError::UnmodeledGlobal { global, .. } => assert_eq!(global, 16),
            other => panic!("expected UnmodeledGlobal, got {other:?}"),
        }
        // GLOBAL[16] read by an ordinary float op rather than a bitwise test.
        let mov = instr(Op::Mov, Some(Operand::plain(Bank::Temp, 0, 0)), vec![Operand::plain(Bank::Global, 16, 1)]);
        match emit_fragment(&shader(vec![mov])).unwrap_err() {
            EmitError::UnmodeledGlobal { global, .. } => assert_eq!(global, 16),
            other => panic!("expected UnmodeledGlobal, got {other:?}"),
        }
    }

    #[test]
    fn blocked_instruction_hard_fails_naming_reason() {
        let mut ins = instr(Op::Mul, Some(Operand::plain(Bank::Temp, 0, 0)),
            vec![Operand::plain(Bank::Temp, 2, 0), Operand::plain(Bank::Temp, 4, 0)]);
        ins.blocked = Some("predicated instruction not yet wired");
        ins.raw = 0xdead_beef;
        let err = emit_fragment(&shader(vec![ins])).unwrap_err();
        assert!(matches!(err, EmitError::Blocked { .. }));
        assert!(err.to_string().contains("predicated"));
    }

    #[test]
    fn dot_reading_undefined_internal_hard_fails() {
        // A dot whose op2 is internal register i0, with nothing writing i0 first, must
        // hard-fail rather than translate an unmodeled iterator pre-load - WHEN THE RESULT
        // REACHES THE OUTPUT. The destination is the output bank for exactly that reason: the
        // guard is about an unmodeled input the frame can see (see `live_instructions`).
        let d = Operand::plain(Bank::Output, 0, 1);
        let a = Operand::plain(Bank::PrimaryAttr, 4, 2);
        let i = Operand::plain(Bank::Internal, 0, 0); // i0, xxxx
        let err = emit_fragment(&shader(vec![instr(Op::Dot { components: 4 }, Some(d), vec![a, i])]))
            .unwrap_err();
        match err {
            EmitError::UndefinedInternal { lane, .. } => assert_eq!(lane, 0),
            other => panic!("expected UndefinedInternal, got {other:?}"),
        }
    }

    /// The other half of the guard: the same read, into a temporary nothing goes on to consume,
    /// TRANSLATES. This is the shape that was dropping fifteen of a football title's fragment blobs - an
    /// F32 write of lane 0 followed by a narrower consumer whose second channel is thrown away -
    /// and refusing it removed the pair's whole mesh from the frame over a value no one reads.
    #[test]
    fn a_dead_undefined_internal_read_translates_instead_of_refusing() {
        let d = Operand::plain(Bank::Temp, 0, 0);
        let a = Operand::plain(Bank::PrimaryAttr, 4, 2);
        let i = Operand::plain(Bank::Internal, 0, 0);
        let wgsl = emit_fragment(&shader(vec![instr(Op::Dot { components: 4 }, Some(d), vec![a, i])]))
            .expect("a dead over-read of an internal lane must emit, not refuse");
        assert!(wgsl.contains(&rd("i", 0)), "got:
{wgsl}");
    }

    /// The deferred-lighting rotation one title's program carries: `i1.xyz = row0 * n.x`, then
    /// two FOUR-channel accumulating MADs into internal registers, of which only `xyz` reach the
    /// output. Each MAD's `w` channel reads `i1.w`, which nothing wrote - and that channel feeds
    /// only the next MAD's `w`, which feeds nothing. Liveness per CHANNEL lets it through; the
    /// same program with the final move taking `w` as well is refused, naming that lane.
    #[test]
    fn a_dead_channel_of_a_live_internal_mad_does_not_refuse() {
        let i1 = Operand::plain(Bank::Internal, 4, 0);
        let i0 = Operand::plain(Bank::Internal, 0, 0);
        let pa = |n| Operand::plain(Bank::PrimaryAttr, n, 2);
        let program = |final_mask: [bool; 4]| {
            let mut first = instr(Op::Mul, Some(i1), vec![pa(8), pa(2)]);
            first.write_mask = [true, true, true, false];
            let second = instr(Op::Mad, Some(i1), vec![pa(3), pa(12), i1]);
            let third = instr(Op::Mad, Some(i0), vec![pa(4), pa(16), i1]);
            let mut out = instr(Op::Mov, Some(Operand::plain(Bank::Output, 0, 1)), vec![i0]);
            out.write_mask = final_mask;
            shader(vec![first, second, third, out])
        };
        let wgsl = emit_fragment(&program([true, true, true, false]))
            .expect("the w channel of the accumulating MADs reaches nothing - it must not refuse");
        assert!(wgsl.contains("i[7]"), "the dead channel is still EMITTED (it reads the zero scratch):\n{wgsl}");
        match emit_fragment(&program([true; 4])).unwrap_err() {
            EmitError::UndefinedInternal { lane, index, .. } => assert_eq!((lane, index), (7, 1)),
            other => panic!("expected UndefinedInternal, got {other:?}"),
        }
    }

    /// The same per-channel answer outside the internal bank, on a shooter's world-fragment
    /// shape: an F16 MAD into PA whose `w` reads `i[11]`, which nothing wrote (the internal write
    /// above it is `xyz` only). Read back `xyz`, the `w` half is never consumed - F16 channels are
    /// HALVES, so `pa6.xyz` is `pa6.lo, pa6.hi, pa7.lo` and the unwritten value sits in `pa7.hi`.
    /// The second half of the test is the OUTPUT form: a MAD into `o0.xyzw` whose `w` is then
    /// replaced outright by a later write. Each is refused again once its `w` is really read.
    #[test]
    fn a_dead_channel_outside_the_internal_bank_does_not_refuse() {
        let pa = |n| Operand::plain(Bank::PrimaryAttr, n, 2);
        let i8 = Operand::plain(Bank::Internal, 8, 0);
        let o0 = Operand::plain(Bank::Output, 0, 1);
        let mut feed = instr(Op::Mul, Some(i8), vec![pa(14), pa(12)]);
        feed.write_mask = [true, true, true, false];
        let mut mad = instr(Op::Mad, Some(pa(6)), vec![pa(4), pa(2), i8]);
        mad.half_precision = true;
        let via_pa = |out_mask: [bool; 4]| {
            let mut out = instr(Op::Mov, Some(o0), vec![pa(6)]);
            out.half_precision = true;
            out.write_mask = out_mask;
            shader(vec![feed.clone(), mad.clone(), out])
        };
        emit_fragment(&via_pa([true, true, true, false])).expect("pa7.hi is never read - must not refuse");
        match emit_fragment(&via_pa([true; 4])).unwrap_err() {
            EmitError::UndefinedInternal { lane, index, .. } => assert_eq!((lane, index), (11, 1)),
            other => panic!("expected UndefinedInternal, got {other:?}"),
        }
        let mut into_out = mad.clone();
        into_out.dest = Some(o0);
        let mut alpha = instr(Op::Mov, Some(o0), vec![pa(16)]);
        alpha.half_precision = true;
        alpha.write_mask = [false, false, false, true];
        emit_fragment(&shader(vec![feed.clone(), into_out.clone(), alpha]))
            .expect("o0.w is replaced before the program ends - must not refuse");
        match emit_fragment(&shader(vec![feed, into_out])).unwrap_err() {
            EmitError::UndefinedInternal { lane, index, .. } => assert_eq!((lane, index), (11, 1)),
            other => panic!("expected UndefinedInternal, got {other:?}"),
        }
    }

    /// The other direction of the same walk: a DOT reads every one of its components into the
    /// one channel it writes, so the instructions feeding components 1..3 are live too. The
    /// walk used to want only the lanes the WRITE MASK names - component 0 - which left a move
    /// feeding component 1 dead and its undefined internal read unrefused.
    #[test]
    fn a_dot_wants_every_component_it_reduces() {
        let mut feed = instr(Op::Mov, Some(Operand::plain(Bank::Temp, 5, 0)), vec![Operand::plain(Bank::Internal, 0, 0)]);
        feed.write_mask = [true, false, false, false];
        let mut dot = instr(
            Op::Dot { components: 4 },
            Some(Operand::plain(Bank::Output, 0, 1)),
            vec![Operand::plain(Bank::Temp, 4, 0), Operand::plain(Bank::PrimaryAttr, 0, 2)],
        );
        dot.write_mask = [true, false, false, false];
        match emit_fragment(&shader(vec![feed, dot])).unwrap_err() {
            EmitError::UndefinedInternal { lane, index, .. } => assert_eq!((lane, index), (0, 0)),
            other => panic!("expected UndefinedInternal, got {other:?}"),
        }
    }

    #[test]
    fn vertex_reading_undefined_internal_emits_as_zero_scratch() {
        // The SAME shape that hard-fails for a fragment program (reading an unwritten internal
        // lane) is allowed for a VERTEX program: vertex internal registers are zero-initialised
        // scratch (no iterator/PDS preload), so the read is a defined 0.0, not unmodeled input.
        let d = Operand::plain(Bank::Output, 8, 1);
        let mut src = Operand::plain(Bank::Internal, 0, 0);
        src.swizzle = [2, 3, 2, 3]; // reads i[2], i[3] - neither written in-stream
        let mut ins = instr(Op::Mov, Some(d), vec![src]);
        ins.write_mask = [true, true, false, false];
        let vsh = Shader { kind: ProgramKind::Vertex, instrs: vec![ins] };
        let wgsl = emit_fragment(&vsh).expect("vertex unwritten-internal read must emit");
        assert!(wgsl.contains(&st("o", 8, &rd("i", 2))), "got:\n{wgsl}");
        assert!(wgsl.contains(&st("o", 9, &rd("i", 3))), "got:\n{wgsl}");
    }

    #[test]
    fn dot_reading_in_stream_defined_internal_emits() {
        // Write i0 (internal dest) then dot from it: the read is defined, so it emits.
        let mut wr = instr(
            Op::Add,
            Some(Operand::plain(Bank::Internal, 0, 0)),
            vec![Operand::plain(Bank::PrimaryAttr, 2, 2), Operand::plain(Bank::PrimaryAttr, 4, 2)],
        );
        wr.write_mask = [true, true, true, true];
        let dt = instr(
            Op::Dot { components: 4 },
            Some(Operand::plain(Bank::Temp, 0, 0)),
            vec![Operand::plain(Bank::Temp, 8, 0), Operand::plain(Bank::Internal, 0, 0)],
        );
        let wgsl = emit_fragment(&shader(vec![wr, dt])).unwrap();
        assert!(wgsl.contains("i[0] ="), "internal write emitted:\n{wgsl}");
        assert!(wgsl.contains(&format!("{} * {}", rd("r", 8), rd("i", 0))), "dot reads i[0]:\n{wgsl}");
    }

    #[test]
    fn predicated_instruction_wraps_in_if() {
        // An instruction predicated on p1 wraps its writes in `if (p[1]) { ... }`; a negated
        // predicate uses `if (!p[n])`.
        let d = Operand::plain(Bank::Output, 0, 1);
        let a = Operand::plain(Bank::Temp, 2, 0);
        let b = Operand::plain(Bank::Temp, 4, 0);
        let mut ins = instr(Op::Add, Some(d), vec![a, b]);
        ins.pred = Predicate::IfP(1);
        ins.write_mask = [true, false, false, false];
        let wgsl = emit_fragment(&shader(vec![ins])).unwrap();
        assert!(wgsl.contains("if (p[1]) {"), "got:\n{wgsl}");
        assert!(wgsl.contains(&st("o", 0, &format!("({} + {})", rd("r", 2), rd("r", 4)))), "got:\n{wgsl}");

        let mut neg = instr(Op::Add, Some(Operand::plain(Bank::Output, 0, 1)),
            vec![Operand::plain(Bank::Temp, 2, 0), Operand::plain(Bank::Temp, 4, 0)]);
        neg.pred = Predicate::IfNotP(0);
        let w2 = emit_fragment(&shader(vec![neg])).unwrap();
        assert!(w2.contains("if (!p[0]) {"), "got:\n{w2}");
    }

    #[test]
    fn emits_conditional_move_as_select() {
        use crate::ir::CompareMethod;
        // o[0] = select(r[6], r[2], (r[4] < 0.0)) for the first channel; src order is
        // [src1(true), src2(false), src0(test)].
        let d = Operand::plain(Bank::Output, 0, 1);
        let s1 = Operand::plain(Bank::Temp, 2, 0);
        let s2 = Operand::plain(Bank::Temp, 6, 0);
        let s0 = Operand::plain(Bank::Temp, 4, 0);
        let mut ins = instr(Op::Cmov { test: CompareMethod::LtZero }, Some(d), vec![s1, s2, s0]);
        ins.write_mask = [true, false, false, false];
        let wgsl = emit_fragment(&shader(vec![ins])).unwrap();
        assert!(wgsl.contains(&st("o", 0, &format!("select({}, {}, ({} < 0.0))", rd("r", 6), rd("r", 2), rd("r", 4)))), "got:\n{wgsl}");
    }

    #[test]
    fn constant_operand_selects_bank_per_channel() {
        // A constant operand's swizzle still selects which hardware constant BANK each
        // channel reads (spec A.7): in F32 mode a Y selector reads bank 1 and every other
        // selector reads bank 0. CNST6 index 2 is 1.0 in bank 0 but 0.0 in bank 1.
        let d = Operand::plain(Bank::Output, 0, 1);
        let a = Operand::plain(Bank::Temp, 4, 0);
        let mut k = Operand::plain(Bank::Constant, 2, 0);
        k.neg = true;
        let wgsl = emit_fragment(&shader(vec![instr(Op::Mul, Some(d), vec![a, k])])).unwrap();
        assert!(
            wgsl.contains(&st("o", 0, &format!("({} * (-bitcast<f32>(0x3f800000u)))", rd("r", 4)))),
            "channel 0 (X selector) reads bank 0:
{wgsl}"
        );
        assert!(
            wgsl.contains(&st("o", 1, &format!("({} * (-bitcast<f32>(0x00000000u)))", rd("r", 5)))),
            "channel 1 (Y selector) reads bank 1:
{wgsl}"
        );
    }

    #[test]
    fn f16_instruction_addresses_half_lanes_of_a_register_pair() {
        // The register file is 32-bit registers either way; an F16 operand's four channels
        // are the two halves of registers base and base+1, so channel 2 is the LOW half of
        // base+1 - not register base+2 as the F32 view would have it.
        let d = Operand::plain(Bank::Temp, 0, 0);
        let a = Operand::plain(Bank::SecondaryAttr, 6, 3);
        let b = Operand::plain(Bank::PrimaryAttr, 4, 2);
        let mut ins = instr(Op::Mul, Some(d), vec![a, b]);
        ins.half_precision = true;
        ins.write_mask = [true, true, true, false];
        let wgsl = emit_fragment(&shader(vec![ins])).unwrap();
        // sa[6] and pa[4] are each read by two channels, so `cse_unpacks` hoists them; sa[7]
        // and pa[5] are read once and stay spelled out.
        assert!(wgsl.contains("let u_sa6 = unpack2x16float(sa[6]);"), "got:
{wgsl}");
        assert!(wgsl.contains("let u_pa4 = unpack2x16float(pa[4]);"), "got:
{wgsl}");
        assert!(wgsl.contains("(u_sa6[0] * u_pa4[0])"), "got:
{wgsl}");
        assert!(wgsl.contains("(u_sa6[1] * u_pa4[1])"), "got:
{wgsl}");
        assert!(wgsl.contains("unpack2x16float(sa[7])[0] * unpack2x16float(pa[5])[0]"), "got:
{wgsl}");
        // Channels 0 and 1 are the two halves of r[0], so the pair FOLDS into one write with
        // no read-modify-write left (see `Dest::flush`) - low half first.
        assert!(
            wgsl.contains("r[0] = gxp_hpk((u_sa6[0] * u_pa4[0]), (u_sa6[1] * u_pa4[1]));"),
            "got:
{wgsl}"
        );
        // Channel 2 moves on to the LOW half of r[1]; channel 3 is masked out, so that half has
        // no partner and keeps the read-modify-write that preserves the high half.
        assert!(wgsl.contains("r[1] = gxp_hlo(r[1], "), "got:
{wgsl}");
        assert!(!wgsl.contains("gxp_hhi(r[1], "), "channel 3 masked:
{wgsl}");
        // No F32-width access anywhere in an all-F16 instruction.
        assert!(!wgsl.contains("bitcast<f32>(sa["), "got:
{wgsl}");
    }

    #[test]
    fn f16_constant_reads_the_swizzle_selected_half_bank() {
        // In F16 mode the four constant banks are chosen by the channel's swizzle selector.
        // CNST6 index 15 is 0.0 in bank 0 but 1.0h (0x3c00) in bank 1.
        let d = Operand::plain(Bank::Temp, 0, 0);
        let a = Operand::plain(Bank::Temp, 2, 0);
        let k = Operand::plain(Bank::Constant, 15, 0);
        let mut ins = instr(Op::Mul, Some(d), vec![a, k]);
        ins.half_precision = true;
        ins.write_mask = [true, true, false, false];
        let wgsl = emit_fragment(&shader(vec![ins])).unwrap();
        assert!(wgsl.contains("unpack2x16float(0x00000000u)[0]"), "channel 0 = bank 0:
{wgsl}");
        assert!(wgsl.contains("unpack2x16float(0x00003c00u)[0]"), "channel 1 = bank 1:
{wgsl}");
    }

    #[test]
    fn empty_declines() {
        assert_eq!(emit_fragment(&shader(vec![])).unwrap_err(), EmitError::Empty);
    }

    /// A branch that is TAKEN when its predicate holds skips the words after it, so the range
    /// it skips runs when the predicate does NOT hold - the emitted `if` must carry the NEGATED
    /// condition. Getting this backwards runs exactly the wrong arm, which is why it is pinned.
    fn mov(dest: u8) -> Instr {
        instr(Op::Mov, Some(Operand::plain(Bank::Temp, dest, 0)), vec![Operand::plain(Bank::Temp, 100, 0)])
    }

    fn branch(rel: i32, pred: Predicate) -> Instr {
        let mut b = instr(Op::Branch { rel }, None, vec![]);
        b.pred = pred;
        b.write_mask = [false; 4];
        b
    }

    #[test]
    fn forward_branch_becomes_an_if_on_the_negated_condition() {
        // 0: br if p0 -> 3      (skips instructions 1..2)
        // 1: mov r0
        // 2: mov r2
        // 3: mov r4
        // Destination bases are 4 apart so each `mov`'s four written lanes are disjoint and a
        // lane names exactly one instruction.
        let wgsl = emit_fragment(&shader(vec![branch(3, Predicate::IfP(0)), mov(0), mov(4), mov(8)]))
            .unwrap();
        assert!(wgsl.contains("if (!p[0]) {"), "got:\n{wgsl}");
        let inside = wgsl.split("if (!p[0]) {").nth(1).unwrap();
        let (guarded, after) = inside.split_once("}").unwrap();
        assert!(guarded.contains("r[0] ="), "the skipped range is the guarded body:\n{wgsl}");
        assert!(guarded.contains("r[4] ="), "the skipped range is the guarded body:\n{wgsl}");
        assert!(!guarded.contains("r[8] ="), "the branch target is NOT guarded:\n{wgsl}");
        assert!(after.contains("r[8] ="), "the branch target is emitted after:\n{wgsl}");
    }

    /// A branch predicated on p0 being CLEAR guards its range on p0 being SET.
    #[test]
    fn negated_predicate_branch_inverts_the_same_way() {
        let wgsl =
            emit_fragment(&shader(vec![branch(2, Predicate::IfNotP(1)), mov(0), mov(2)])).unwrap();
        assert!(wgsl.contains("if (p[1]) {"), "got:\n{wgsl}");
    }

    /// An UNCONDITIONAL forward branch always skips its range, so that range is unreachable and
    /// emitting nothing for it is exact - not a dropped instruction.
    #[test]
    fn unconditional_forward_branch_drops_the_unreachable_range() {
        let wgsl =
            emit_fragment(&shader(vec![branch(2, Predicate::Always), mov(0), mov(2)])).unwrap();
        assert!(!wgsl.contains("r[0] ="), "skipped range must not be emitted:\n{wgsl}");
        assert!(wgsl.contains("r[2] ="), "the target must be emitted:\n{wgsl}");
    }

    /// A BACKWARD branch is a loop, and its CONDITION is the condition to go round AGAIN - so
    /// the WGSL body breaks on the negation. Getting that polarity backwards runs the loop
    /// exactly once or never, which is the plausible-looking wrong picture rather than a
    /// failure, so it is pinned.
    #[test]
    fn backward_branch_becomes_a_loop_breaking_on_the_negated_condition() {
        // 0: mov r0
        // 1: mov r2
        // 2: br if p0 -> 0      (go round again while p0)
        let wgsl =
            emit_fragment(&shader(vec![mov(0), mov(2), branch(-2, Predicate::IfP(0))])).unwrap();
        assert!(wgsl.contains("loop {"), "got:\n{wgsl}");
        let inside = wgsl.split("loop {").nth(1).unwrap();
        assert!(inside.contains("r[0] ="), "the body is inside the loop:\n{wgsl}");
        assert!(inside.contains("r[2] ="), "the body is inside the loop:\n{wgsl}");
        assert!(inside.contains("if (!p[0]) { break; }"), "got:\n{wgsl}");
    }

    /// The shape a compiler actually emits: a guarded exit at the top of the body and an
    /// UNCONDITIONAL back edge at the bottom. The exit branch becomes a `break` on the
    /// condition under which it is TAKEN - the opposite polarity from a forward skip, because
    /// what it guards is leaving the loop rather than a range that runs when it is not taken.
    #[test]
    fn a_loop_exit_branch_becomes_a_break_on_the_taken_condition() {
        // 0: br if p0 -> 4      (leave)
        // 1: mov r0
        // 2: mov r2
        // 3: br       -> 0      (go round again)
        // 4: mov r4
        let wgsl = emit_fragment(&shader(vec![
            branch(4, Predicate::IfP(0)),
            mov(0),
            mov(2),
            branch(-3, Predicate::Always),
            mov(4),
        ]))
        .unwrap();
        let (before, inside) = wgsl.split_once("loop {").unwrap_or_else(|| panic!("got:\n{wgsl}"));
        assert!(!before.contains("r[0] ="), "the body belongs to the loop:\n{wgsl}");
        assert!(inside.contains("if (p[0]) { break; }"), "got:\n{wgsl}");
        assert!(inside.contains("r[0] ="), "got:\n{wgsl}");
        // An unconditional back edge repeats by falling off the end of the WGSL body, so there
        // is no trailing break to write.
        assert!(!inside.contains("if (!p[0]) { break; }"), "got:\n{wgsl}");
        let after = inside.rsplit_once("}").unwrap().1;
        assert!(after.contains("r[4] ="), "the instruction after the loop follows it:\n{wgsl}");
    }

    /// A second branch back to the loop head is a CONTINUE, not a second loop: it
    /// restarts the body on its taken condition.
    #[test]
    fn a_branch_back_to_the_loop_head_becomes_a_continue() {
        // 0: mov r0
        // 1: br if p0 -> 0      (continue)
        // 2: mov r2
        // 3: br if p1 -> 0      (back edge)
        let wgsl = emit_fragment(&shader(vec![
            mov(0),
            branch(-1, Predicate::IfP(0)),
            mov(2),
            branch(-3, Predicate::IfP(1)),
        ]))
        .unwrap();
        let inside = wgsl.split("loop {").nth(1).unwrap();
        assert!(inside.contains("if (p[0]) { continue; }"), "got:\n{wgsl}");
        assert!(inside.contains("r[2] ="), "got:\n{wgsl}");
        assert!(inside.contains("if (!p[1]) { break; }"), "got:\n{wgsl}");
    }

    /// A properly contained inner loop nests inside the outer `loop`, and a break
    /// inside it binds to the inner loop.
    #[test]
    fn a_nested_loop_emits_inside_the_outer_loop() {
        // 0: mov r0             <- outer head
        // 1: mov r2             <- inner head
        // 2: br if p0 -> 5      (inner break)
        // 3: mov r4
        // 4: br       -> 1      (inner back edge)
        // 5: mov r6
        // 6: br if p1 -> 0      (outer back edge)
        // 7: mov r8
        let wgsl = emit_fragment(&shader(vec![
            mov(0),
            mov(2),
            branch(3, Predicate::IfP(0)),
            mov(4),
            branch(-3, Predicate::Always),
            mov(6),
            branch(-6, Predicate::IfP(1)),
            mov(8),
        ]))
        .unwrap();
        assert_eq!(wgsl.matches("loop {").count(), 2, "got:\n{wgsl}");
        let inner = wgsl.rsplit("loop {").next().unwrap();
        assert!(inner.contains("if (p[0]) { break; }"), "got:\n{wgsl}");
        assert!(inner.contains("r[4] ="), "got:\n{wgsl}");
        // Outer tail code follows the inner loop but stays in the outer one.
        let after_inner = inner.split("r[6] =").next().unwrap();
        assert!(after_inner.contains('}'), "got:\n{wgsl}");
        assert!(wgsl.contains("r[8] ="), "got:\n{wgsl}");
    }

    #[test]
    fn a_branch_from_an_inner_loop_to_the_outer_head_continues_the_outer_loop() {
        // 0: mov r0             <- outer head
        // 1: mov r2             <- inner head
        // 2: br if p0 -> 0      (cross-loop continue)
        // 3: br       -> 1      (inner back edge)
        // 4: mov r4             <- outer tail
        // 5: br if p1 -> 0      (outer back edge)
        let wgsl = emit_fragment(&shader(vec![
            mov(0),
            mov(2),
            branch(-2, Predicate::IfP(0)),
            branch(-2, Predicate::Always),
            mov(4),
            branch(-5, Predicate::IfP(1)),
        ]))
        .unwrap();
        assert!(wgsl.contains("var lc1_0: bool = false;"), "got:\n{wgsl}");
        assert!(
            wgsl.contains("if (p[0]) { lc1_0 = true; break; }"),
            "got:\n{wgsl}"
        );
        let after_inner = wgsl.split("if (lc1_0) { continue; }").nth(1).unwrap();
        assert!(after_inner.contains("r[4] ="), "got:\n{wgsl}");
    }

    #[test]
    fn a_branch_from_an_inner_loop_to_the_outer_exit_breaks_the_outer_loop() {
        // 0: mov r0             <- outer head
        // 1: mov r2             <- inner head
        // 2: br if p0 -> 6      (cross-loop break)
        // 3: br       -> 1      (inner back edge)
        // 4: mov r4             <- outer tail
        // 5: br if p1 -> 0      (outer back edge)
        // 6: mov r6
        let wgsl = emit_fragment(&shader(vec![
            mov(0),
            mov(2),
            branch(4, Predicate::IfP(0)),
            branch(-2, Predicate::Always),
            mov(4),
            branch(-5, Predicate::IfP(1)),
            mov(6),
        ]))
        .unwrap();
        assert!(wgsl.contains("var lb1_0: bool = false;"), "got:\n{wgsl}");
        assert!(
            wgsl.contains("if (p[0]) { lb1_0 = true; break; }"),
            "got:\n{wgsl}"
        );
        assert!(wgsl.contains("if (lb1_0) { break; }"), "got:\n{wgsl}");
    }

    #[test]
    fn a_branch_across_two_levels_to_the_outer_exit_breaks_the_outer_loop() {
        // 0: mov r0             <- outer head
        // 1: mov r2             <- middle head
        // 2: mov r4             <- inner head
        // 3: br if p0 -> 9      (cross-loop break, two levels)
        // 4: br       -> 2      (inner back edge)
        // 5: mov r6             <- middle tail
        // 6: br       -> 1      (middle back edge)
        // 7: mov r8             <- outer tail
        // 8: br if p1 -> 0      (outer back edge)
        // 9: mov r6
        let wgsl = emit_fragment(&shader(vec![
            mov(0),
            mov(2),
            mov(4),
            branch(6, Predicate::IfP(0)),
            branch(-2, Predicate::Always),
            mov(6),
            branch(-5, Predicate::Always),
            mov(8),
            branch(-8, Predicate::IfP(1)),
            mov(6),
        ]))
        .unwrap();
        assert!(wgsl.contains("var lb2_0: bool = false;"), "got:\n{wgsl}");
        assert!(
            wgsl.contains("if (p[0]) { lb2_0 = true; break; }"),
            "got:\n{wgsl}"
        );
        // The flag propagates through the middle loop before its tail runs.
        let propagated = wgsl
            .split("if (lb2_0) { lb1_0 = true; break; }")
            .nth(1)
            .unwrap();
        assert!(propagated.contains("r[6] ="), "got:\n{wgsl}");
        assert!(wgsl.contains("if (lb1_0) { break; }"), "got:\n{wgsl}");
    }

    #[test]
    fn a_branch_across_two_levels_to_the_outer_head_continues_the_outer_loop() {
        // 0: mov r0             <- outer head
        // 1: mov r2             <- middle head
        // 2: mov r4             <- inner head
        // 3: br if p0 -> 0      (cross-loop continue, two levels)
        // 4: br       -> 2      (inner back edge)
        // 5: mov r6             <- middle tail
        // 6: br       -> 1      (middle back edge)
        // 7: mov r8             <- outer tail
        // 8: br if p1 -> 0      (outer back edge)
        let wgsl = emit_fragment(&shader(vec![
            mov(0),
            mov(2),
            mov(4),
            branch(-3, Predicate::IfP(0)),
            branch(-2, Predicate::Always),
            mov(6),
            branch(-5, Predicate::Always),
            mov(8),
            branch(-8, Predicate::IfP(1)),
        ]))
        .unwrap();
        assert!(wgsl.contains("var lc2_0: bool = false;"), "got:\n{wgsl}");
        assert!(
            wgsl.contains("if (p[0]) { lc2_0 = true; break; }"),
            "got:\n{wgsl}"
        );
        let propagated = wgsl
            .split("if (lc2_0) { lc1_0 = true; break; }")
            .nth(1)
            .unwrap();
        assert!(propagated.contains("r[6] ="), "got:\n{wgsl}");
        assert!(wgsl.contains("if (lc1_0) { continue; }"), "got:\n{wgsl}");
    }

    #[test]
    fn a_branch_past_the_outer_exit_hard_fails() {
        // 0: mov r0             <- outer head
        // 1: mov r2             <- middle head
        // 2: mov r4             <- inner head
        // 3: br if p0 -> 8      (past the outer exit at 7)
        // 4: br       -> 2      (inner back edge)
        // 5: br       -> 1      (middle back edge)
        // 6: br if p1 -> 0      (outer back edge)
        // 7: mov r6
        // 8: mov r8
        let err = emit_fragment(&shader(vec![
            mov(0),
            mov(2),
            mov(4),
            branch(5, Predicate::IfP(0)),
            branch(-2, Predicate::Always),
            branch(-4, Predicate::Always),
            branch(-6, Predicate::IfP(1)),
            mov(6),
            mov(8),
        ]))
        .unwrap_err();
        assert!(matches!(err, EmitError::Blocked { .. }), "got {err:?}");
    }

    /// A jump into the MIDDLE of a loop body is a second entry, and a `loop` has one - so the
    /// region is not a loop and must not be emitted as one.
    #[test]
    fn a_branch_into_a_loop_body_hard_fails() {
        // 0: mov r0             <- loop head
        // 1: mov r2
        // 2: br       -> 0      (the back edge)
        // 3: br if p0 -> 1      (a second entry, into the middle)
        let err = emit_fragment(&shader(vec![
            mov(0),
            mov(2),
            branch(-2, Predicate::Always),
            branch(-2, Predicate::IfP(0)),
        ]))
        .unwrap_err();
        match err {
            EmitError::Blocked { reason, .. } => {
                assert!(reason.contains("into the middle of a loop body"), "{reason}");
            }
            other => panic!("expected Blocked, got {other:?}"),
        }
    }

    /// A branch out of a loop body to somewhere that is NOT the instruction after the back edge
    /// is not a `break`, and there is no other statement that means it.
    #[test]
    fn a_loop_body_branch_past_the_exit_hard_fails() {
        // 0: br if p0 -> 4      (past the loop's own exit at 3)
        // 1: mov r0
        // 2: br       -> 0
        // 3: mov r2
        // 4: mov r4
        let err = emit_fragment(&shader(vec![
            branch(4, Predicate::IfP(0)),
            mov(0),
            branch(-2, Predicate::Always),
            mov(2),
            mov(4),
        ]))
        .unwrap_err();
        match err {
            EmitError::Blocked { reason, .. } => {
                assert!(
                    reason.contains("neither inside the loop nor its exit"),
                    "{reason}"
                );
            }
            other => panic!("expected Blocked, got {other:?}"),
        }
    }

    /// A DERIVATIVE WHOSE SOURCE THE BRANCH ITSELF WROTE GETS A UNIFORM GAP, not a refusal.
    ///
    /// The hoist above the block is exact only while nothing in the block has rewritten the
    /// register being differenced. When the block computes that value, the block is CLOSED at
    /// the derivative, the builtin called where control flow is uniform, and the block
    /// re-entered on the same condition - which is what the hardware does (the USSE predicates
    /// the write-back, never the differencing). Three of a football title's world fragment
    /// programs are this shape and every one of them was dropped.
    #[test]
    fn a_derivative_over_a_register_the_branch_wrote_gets_a_uniform_gap() {
        // 0: br if p0 -> 3     (guards 1..2)
        // 1: mov r0            <- writes the register the derivative reads
        // 2: dsx r4 <- r0
        let dsx = instr(
            Op::Dsx,
            Some(Operand::plain(Bank::Temp, 4, 0)),
            vec![Operand::plain(Bank::Temp, 0, 0)],
        );
        let wgsl = emit_fragment(&shader(vec![branch(3, Predicate::IfP(0)), mov(0), dsx])).unwrap();
        // The guarded block opens, closes BEFORE the call, and opens again on the same test.
        assert_eq!(wgsl.matches("if (!p[0]) {").count(), 2, "the block is re-entered:
{wgsl}");
        let (head, tail) = wgsl.split_once("dpdx").unwrap();
        // The write the derivative reads is INSIDE the first block, above the gap.
        assert!(head.contains("r[0] ="), "the branch's own write comes first:
{wgsl}");
        // ...and the gap is OUTSIDE it: the block's closing brace stands between the write and
        // the call, which is the whole point - `dpdx` must not be inside the `if`.
        assert!(
            head.lines().rev().skip(1).find(|l| !l.trim().is_empty()).is_some_and(|l| l.trim() == "}"),
            "the call is in a uniform gap - the block closes just above it:
{wgsl}"
        );
        // The STORE is back inside the re-entered block, so only the lanes the branch admitted
        // write it - exactly the hardware's predicated write-back.
        let store = tail.split_once("r[4] =").expect("the derivative is stored").0;
        assert!(store.contains("if (!p[0]) {"), "the store is re-guarded:
{wgsl}");
    }

    #[test]
    fn a_derivative_over_a_register_pair_the_branch_wrote_gets_a_uniform_gap() {
        // The source spans r1 and its pair r2; the branch
        // writes only r2, which an exact-index check misses
        // and hoists the call above the write.
        let dsx = instr(
            Op::Dsx,
            Some(Operand::plain(Bank::Temp, 4, 0)),
            vec![Operand::plain(Bank::Temp, 1, 0)],
        );
        let wgsl = emit_fragment(&shader(vec![branch(3, Predicate::IfP(0)), mov(2), dsx])).unwrap();
        assert_eq!(wgsl.matches("if (!p[0]) {").count(), 2, "{wgsl}");
        let (head, _) = wgsl.split_once("dpdx").unwrap();
        assert!(head.contains("r[2] ="), "{wgsl}");
    }

    /// A LOOP cannot be closed and re-entered - the rest of its iterations would run outside it -
    /// so a derivative over a register the loop body writes stays WHERE IT STANDS, which is what
    /// the hardware does, and the module switches off WGSL's `derivative_uniformity` rule.
    #[test]
    fn a_derivative_over_a_register_a_loop_body_wrote_stays_in_place() {
        // 0: mov r0            <- loop head, and the write
        // 1: dsx r4 <- r0
        // 2: br if p0 -> 0     (the back edge)
        let dsx = instr(
            Op::Dsx,
            Some(Operand::plain(Bank::Temp, 4, 0)),
            vec![Operand::plain(Bank::Temp, 0, 0)],
        );
        let wgsl = emit_fragment(&shader(vec![mov(0), dsx, branch(-2, Predicate::IfP(0))]))
            .expect("a loop derivative is emitted in place");
        assert!(wgsl.contains(DERIVATIVE_IN_LOOP_MARKER), "{wgsl}");
        assert!(with_derivative_directive(wgsl.clone()).starts_with("diagnostic(off, derivative_uniformity);"), "{wgsl}");
    }

    /// The write may also come AFTER the derivative: it is the next iteration's source,
    /// so hoisting the call above the loop would difference the first value every time.
    #[test]
    fn a_derivative_a_loop_body_rewrites_afterwards_stays_in_place() {
        // 0: dsx r4 <- r0      <- loop head
        // 1: mov r0            <- the next iteration's source
        // 2: br if p0 -> 0     (the back edge)
        let dsx = instr(
            Op::Dsx,
            Some(Operand::plain(Bank::Temp, 4, 0)),
            vec![Operand::plain(Bank::Temp, 0, 0)],
        );
        let wgsl = emit_fragment(&shader(vec![dsx, mov(0), branch(-2, Predicate::IfP(0))]))
            .expect("a loop derivative is emitted in place");
        let (before, inside) = wgsl.split_once("loop {").unwrap_or_else(|| panic!("got:\n{wgsl}"));
        assert!(!before.contains("dpdx"), "the call is not hoisted above the loop:\n{wgsl}");
        assert!(inside.contains(DERIVATIVE_IN_LOOP_MARKER), "{wgsl}");
        assert!(inside.contains("dpdx"), "{wgsl}");
    }

    /// An implicit-LOD sample is the same shape: a coordinate the body advances after
    /// the sample is the next tap's, so the sample stays inside the loop.
    #[test]
    fn an_implicit_sample_a_loop_body_advances_afterwards_stays_in_place() {
        // 0: tex r0 <- r8      <- loop head
        // 1: mov r8            <- the next iteration's coordinate
        // 2: br if p0 -> 0     (the back edge)
        let tex = instr(
            Op::Tex { unit: 1, coords: 2, coord_half: false, lod: TexLod::Implicit },
            Some(Operand::plain(Bank::Temp, 0, 0)),
            vec![Operand::plain(Bank::Temp, 8, 0)],
        );
        let wgsl = emit_fragment(&shader(vec![tex, mov(8), branch(-2, Predicate::IfP(0))]))
            .expect("a loop sample is emitted in place");
        let (before, inside) = wgsl.split_once("loop {").unwrap_or_else(|| panic!("got:\n{wgsl}"));
        assert!(!before.contains("textureSample"), "the sample is not hoisted above the loop:\n{wgsl}");
        assert!(inside.contains(DERIVATIVE_IN_LOOP_MARKER), "{wgsl}");
        assert!(inside.contains("textureSample"), "{wgsl}");
    }

    /// A branch that rewrites ITS OWN predicate before the derivative cannot be re-entered by
    /// re-testing the register - that would admit a different set of lanes - so it is re-entered
    /// on the condition SAVED as control entered the `if`.
    #[test]
    fn a_derivative_in_a_branch_that_rewrites_its_predicate_reenters_on_the_saved_condition() {
        // 0: br if p0 -> 4     (guards 1..3)
        // 1: mov r0
        // 2: vtst              (writes a predicate)
        // 3: dsx r4 <- r0
        let mut test = instr(
            Op::Test {
                alu: crate::ir::TestAlu::Sub,
                cmp: crate::ir::TestCmp::Ne,
                reduce: crate::ir::TestReduce::Channel(0),
                pdst: 0,
                write_back: false,
            },
            None,
            vec![Operand::plain(Bank::Temp, 8, 0), Operand::plain(Bank::Temp, 9, 0)],
        );
        test.write_mask = [false; 4];
        let dsx = instr(
            Op::Dsx,
            Some(Operand::plain(Bank::Temp, 4, 0)),
            vec![Operand::plain(Bank::Temp, 0, 0)],
        );
        let wgsl = emit_fragment(&shader(vec![branch(4, Predicate::IfP(0)), mov(0), test, dsx]))
            .expect("a rewritten predicate re-enters on its saved condition");
        assert!(wgsl.contains("var gc0: bool;"), "the saved condition is declared:
{wgsl}");
        let (head, tail) = wgsl.split_once("dpdx").unwrap();
        // Saved as control enters, BEFORE the block can rewrite p0...
        let saved = head.find("gc0 = !p[0];").expect("saved at entry");
        assert!(saved < head.find("if (!p[0]) {").unwrap(), "saved above the if:
{wgsl}");
        assert!(head.find("p[0] =").unwrap() > saved, "the rewrite comes after the save:
{wgsl}");
        // ...and the block is re-entered on the saved value, not on the rewritten register.
        assert!(tail.contains("if (gc0) {"), "re-entered on the saved condition:
{wgsl}");
        assert!(!tail.contains("if (!p[0]) {"), "not on the rewritten register:
{wgsl}");
    }

    /// ...but a predicate the enclosing `if` does NOT test leaves the re-entry condition reading
    /// what it read at entry, so the derivative gets its gap.
    #[test]
    fn a_derivative_in_a_branch_that_writes_another_predicate_gets_a_uniform_gap() {
        // 0: br if p0 -> 4     (guards 1..3)
        // 1: mov r0
        // 2: vtst              (writes p1, which nothing here branches on)
        // 3: dsx r4 <- r0
        let mut test = instr(
            Op::Test {
                alu: crate::ir::TestAlu::Sub,
                cmp: crate::ir::TestCmp::Ne,
                reduce: crate::ir::TestReduce::Channel(0),
                pdst: 1,
                write_back: false,
            },
            None,
            vec![Operand::plain(Bank::Temp, 8, 0), Operand::plain(Bank::Temp, 9, 0)],
        );
        test.write_mask = [false; 4];
        let dsx = instr(
            Op::Dsx,
            Some(Operand::plain(Bank::Temp, 4, 0)),
            vec![Operand::plain(Bank::Temp, 0, 0)],
        );
        let wgsl = emit_fragment(&shader(vec![branch(4, Predicate::IfP(0)), mov(0), test, dsx]))
            .expect("a write to an untested predicate does not block the gap");
        assert_eq!(wgsl.matches("if (!p[0]) {").count(), 2, "the block is re-entered:\n{wgsl}");
        assert!(wgsl.contains("p[1] ="), "the predicate write is kept:\n{wgsl}");
    }

    /// A branch whose target leaves the block an enclosing branch opened is irreducible - no
    /// nest of `if`s expresses it - so it blocks rather than being silently clamped.
    #[test]
    fn branch_out_of_an_enclosing_block_hard_fails() {
        // 0: br if p0 -> 3 (opens the block [1,3))
        // 1: br if p1 -> 4 (would leave it)
        let err = emit_fragment(&shader(vec![
            branch(3, Predicate::IfP(0)),
            branch(3, Predicate::IfP(1)),
            mov(0),
            mov(2),
        ]))
        .unwrap_err();
        match err {
            EmitError::Blocked { reason, index, .. } => {
                assert_eq!(index, 1);
                assert!(reason.contains("out of its enclosing block"), "{reason}");
            }
            other => panic!("expected Blocked, got {other:?}"),
        }
    }

    /// A conditional skip whose range ENDS in an unconditional jump past the target is an
    /// if/else: the trailing jump is the then-arm's hop over the else-arm, not part of the
    /// guarded body. Without recovering it the inner branch reads as a jump out of its
    /// enclosing block and the whole pair falls back - this is the exact shape of both of a
    /// retail title's menu fragment programs (`br #6 -> 10`, `br #9 -> 13 of 13`).
    #[test]
    fn conditional_skip_ending_in_an_unconditional_jump_is_an_if_else() {
        // 0: br if p0 -> 4 ; 1: mov r0 ; 2: mov r4 ; 3: br -> 6 ; 4: mov r8 ; 5: mov r12
        let wgsl = emit_fragment(&shader(vec![
            branch(4, Predicate::IfP(0)),
            mov(0),
            mov(4),
            branch(3, Predicate::Always),
            mov(8),
            mov(12),
        ]))
        .unwrap();
        assert!(wgsl.contains("} else {"), "an else arm must be emitted:\n{wgsl}");
        let (then_arm, rest) = wgsl.split_once("} else {").unwrap();
        assert!(then_arm.contains("r[0] =") && then_arm.contains("r[4] ="), "then arm:\n{wgsl}");
        assert!(!then_arm.contains("r[8] ="), "else arm must not be in the then arm:\n{wgsl}");
        assert!(rest.contains("r[8] =") && rest.contains("r[12] ="), "else arm:\n{wgsl}");
    }

    /// Nested skips nest as blocks, and the inner one's range stays inside the outer one's.
    #[test]
    fn nested_forward_branches_nest() {
        // 0: br if p0 -> 4 ; 1: br if p1 -> 3 ; 2: mov r0 ; 3: mov r2 ; 4: mov r4
        let wgsl = emit_fragment(&shader(vec![
            branch(4, Predicate::IfP(0)),
            branch(2, Predicate::IfP(1)),
            mov(0),
            mov(2),
            mov(4),
        ]))
        .unwrap();
        let outer = wgsl.split("if (!p[0]) {").nth(1).unwrap();
        let inner = outer.split("if (!p[1]) {").nth(1).unwrap();
        assert!(inner.starts_with(|_c: char| true) && inner.contains("r[0] ="), "got:\n{wgsl}");
    }
    // The f16 STORE ROUNDING helpers - see `HALF_LO_FN`.

    /// The body must name the helpers and NEVER the builtin, because the builtin's rounding
    /// mode is the device's choice and the body is hashed and cached across devices.
    #[test]
    fn a_half_store_calls_the_helper_and_never_the_pack_builtin() {
        let body = half_stmt("r", 3, false, "x", false) + &half_stmt("r", 3, true, "y", false);
        assert_eq!(
            body,
            "  r[3] = gxp_hlo(r[3], x);\n  r[3] = gxp_hhi(r[3], y);\n",
            "got:\n{body}"
        );
        assert!(!body.contains("pack2x16float"), "the body must not name the builtin:\n{body}");
    }

    /// ...and the two adjacent halves of one register fold into the pair form, which is ONE
    /// native instruction where the two are two narrowings and a shift.
    #[test]
    fn two_adjacent_halves_of_one_register_fold_into_the_pair_helper() {
        let stmts = half_stmt("r", 3, false, "x", false) + &half_stmt("r", 3, true, "y", false);
        assert_eq!(fold_halves(&stmts), "  r[3] = gxp_hpk(x, y);\n", "got:\n{}", fold_halves(&stmts));
        // A DIFFERENT register between them is not a pair, and folding across it would move a
        // store past a statement - the thing `fold_halves` exists not to do.
        let split = half_stmt("r", 3, false, "x", false)
            + &half_stmt("r", 4, false, "z", false)
            + &half_stmt("r", 3, true, "y", false);
        assert_eq!(fold_halves(&split), split, "only adjacent lines fold:\n{split}");
    }

    /// A RAW half store moves a 16-bit BIT PATTERN, not a float, so it must not go near a
    /// rounding helper: rounding a bone index is how a skinned mesh loses its weights.
    #[test]
    fn a_raw_half_store_does_not_round() {
        let raw = half_stmt("r", 3, false, "b", true);
        assert!(!raw.contains("gxp_h"), "a raw store converts nothing:\n{raw}");
        assert!(raw.contains("& 0xffff0000u"), "it read-modify-writes the word:\n{raw}");
    }

    /// The three arms differ ONLY in the definition of the narrowing, so the module a title
    /// gets is the same text with one function swapped - which is what makes a picture A/B
    /// between them attributable.
    #[test]
    fn the_three_rounding_arms_swap_one_function_and_nothing_else() {
        let body = "  r[0] = gxp_hpk(x, y);\n";
        let module = format!("@group(0) @binding(0) var<uniform> u: vec4<u32>;\n{body}");

        set_native_f16(false);
        crate::link::set_arm(crate::link::F16_ROUND_ARM, "0");
        let pack = add_half_helpers(module.clone());
        crate::link::set_arm(crate::link::F16_ROUND_ARM, "1");
        let portable = add_half_helpers(module.clone());
        set_native_f16(true);
        let native = add_half_helpers(module.clone());
        set_native_f16(false);

        for m in [&pack, &portable, &native] {
            assert!(m.contains("fn gxp_hpk("), "every arm defines the called helper:\n{m}");
            assert!(!m.contains("fn gxp_hlo("), "uncalled helpers stay out:\n{m}");
            assert!(m.ends_with(body), "the BODY is untouched by the arm:\n{m}");
        }
        // Only the control arm hands the builtin a value that still NEEDS rounding, which is
        // the thing whose mode the device chooses. The portable arm never calls it at all; the
        // native arm calls it on a value already narrowed to f16, where every mode agrees.
        assert!(pack.contains("pack2x16float(vec2<f32>(lo, hi))"), "{pack}");
        assert!(!portable.contains("pack2x16float(vec2"), "{portable}");
        assert!(native.contains("pack2x16float(vec2<f32>(gxp_f16r(lo), gxp_f16r(hi)))"), "{native}");
        assert!(native.contains("fn gxp_f16r(v: f32) -> f32 { return f32(f16(gxp_f16c(v))); }"), "{native}");
        // `enable f16;` is legal only on a device created with the feature, so exactly one arm
        // carries it - and it carries it FIRST, before any declaration.
        assert!(native.starts_with("enable f16;\n"), "{native}");
        assert!(!portable.contains("enable f16;"), "{portable}");
        assert!(!pack.contains("enable f16;"), "{pack}");
    }

    /// A module that makes no half store at all gets no helpers - most vertex programs.
    #[test]
    fn a_module_with_no_half_store_carries_no_helpers() {
        let m = "@fragment\nfn fs_main() {\n  r[0] = bitcast<u32>(1.0);\n}\n".to_string();
        assert_eq!(add_half_helpers(m.clone()), m);
    }

    /// Wrapping an already-helped module twice must not define the functions twice, which is a
    /// WGSL redefinition error and fails the whole module.
    #[test]
    fn adding_the_helpers_twice_defines_them_once() {
        let once = add_half_helpers("  r[0] = gxp_hpk(x, y);\n".to_string());
        assert_eq!(add_half_helpers(once.clone()), once);
        assert_eq!(once.matches("fn gxp_hpk(").count(), 1, "{once}");
    }

    /// A module splices only the helpers it calls, callees
    /// with them: a pair store carries no single-half or
    /// quantise helper, one IEEE helper summons no other,
    /// and the depth helpers a body never calls leave the
    /// module while the uniform they read stays declared.
    #[test]
    fn a_module_splices_only_the_helpers_it_calls() {
        let module = format!(
            "{}\n@fragment\nfn fs_main() {{\n  r[0] = gxp_hpk(x, y);\n  r[1] = bitcast<u32>(gxp_rcp(x));\n}}\n",
            crate::link::GXP_DEPTH_DECL
        );
        let helped = add_half_helpers(module);
        assert!(helped.contains("fn gxp_hpk("), "{helped}");
        assert!(!helped.contains("fn gxp_hlo("), "{helped}");
        assert!(!helped.contains("fn gxp_hhi("), "{helped}");
        assert!(!helped.contains("fn gxp_hq("), "{helped}");
        assert!(helped.contains("fn gxp_rcp("), "{helped}");
        assert!(!helped.contains("fn gxp_rsq("), "{helped}");
        assert!(!helped.contains("fn gxp_log2("), "{helped}");
        assert!(!helped.contains("fn gxp_exp2("), "{helped}");
        assert!(!helped.contains("fn gxp_guest_depth("), "{helped}");
        assert!(!helped.contains("fn gxp_window_position("), "{helped}");
        assert!(!helped.contains("fn gxp_depth_to_window("), "{helped}");
        assert!(helped.contains("var<uniform> gxp_depth: GxpDepth;"), "{helped}");
        // A called depth helper keeps its own callee.
        let module = format!(
            "{}\n@fragment\nfn fs_main() {{\n  let p = gxp_window_position(pos);\n}}\n",
            crate::link::GXP_DEPTH_DECL
        );
        let helped = add_half_helpers(module);
        assert!(helped.contains("fn gxp_window_position("), "{helped}");
        assert!(helped.contains("fn gxp_guest_depth("), "{helped}");
        assert!(!helped.contains("fn gxp_depth_to_window("), "{helped}");
    }

    /// THE PORTABLE NARROWING IS THE ONE FUNCTION WHOSE WRONGNESS WOULD BE INVISIBLE, SO
    /// ITS ALGORITHM IS CHECKED EXHAUSTIVELY HERE AGAINST THE REFERENCE'S OWN.
    ///
    /// This is a Rust TRANSCRIPTION of the WGSL, which is the half of the claim a Rust test can
    /// make: it pins the algorithm - every normal, every subnormal, both overflow ties, both
    /// underflow ties - over all 2^32 f32 patterns reachable through the f16 grid. That the
    /// EMITTED TEXT says the same thing is the other half, and `probe-f16round.mjs` measures it
    /// on a real device [[vitars-probe-the-shader-dont-simulate-it]].
    #[test]
    fn the_portable_narrowing_rounds_to_nearest_even_everywhere_it_can_be_asked() {
        fn wgsl_arm(v: f32) -> u32 {
            let f = v.to_bits();
            let sign = (f >> 16) & 0x8000;
            let mag = f & 0x7fff_ffff;
            if mag > 0x7f80_0000 {
                return sign | 0x7e00;
            }
            if mag == 0x7f80_0000 {
                return sign | 0x7c00;
            }
            if mag >= 0x477f_f000 {
                return sign | 0x7bff;
            }
            if mag < 0x3300_0000 {
                return sign;
            }
            let e = mag >> 23;
            if e >= 113 {
                let bits = ((e - 112) << 10) | ((mag >> 13) & 0x3ff);
                let rem = mag & 0x1fff;
                if rem > 0x1000 || (rem == 0x1000 && bits & 1 == 1) {
                    return sign | (bits + 1);
                }
                return sign | bits;
            }
            let shift = 126 - e;
            let m = (mag & 0x7f_ffff) | 0x80_0000;
            let bits = m >> shift;
            let half = 1u32 << (shift - 1);
            let rem = m & ((1u32 << shift) - 1);
            if rem > half || (rem == half && bits & 1 == 1) {
                return sign | (bits + 1);
            }
            sign | bits
        }

        // Every f16 pattern, and around each of them the quarter, the exact TIE and the
        // three-quarter point on BOTH sides - the places the two candidate modes disagree.
        // A random sweep would mostly land where every mode agrees and would say nothing.
        let decode = |h: u32| -> f32 {
            let (s, e, m) = (h >> 15, (h >> 10) & 0x1f, h & 0x3ff);
            let v = if e == 0 {
                (m as f32) * 2f32.powi(-24)
            } else if e == 0x1f {
                f32::INFINITY
            } else {
                (1.0 + m as f32 / 1024.0) * 2f32.powi(e as i32 - 15)
            };
            if s == 1 { -v } else { v }
        };
        let mut checked = 0usize;
        for h in 0..0x7c00u32 {
            let (v, w) = (decode(h), decode(h + 1));
            for frac in [0.0f64, 0.25, 0.5, 0.75] {
                for sign in [1.0f64, -1.0] {
                    let x = (sign * (v as f64 + (w - v) as f64 * frac)) as f32;
                    let want = crate::fold::f32_to_f16_bits_saturating(x) as u32;
                    assert_eq!(
                        wgsl_arm(x),
                        want,
                        "x={x:e} (0x{:08x}): the portable arm says 0x{:04x}, the reference 0x{want:04x}",
                        x.to_bits(),
                        wgsl_arm(x)
                    );
                    checked += 1;
                }
            }
        }
        // Zero, the two infinities, a NaN, and the overflow boundary in both directions.
        for x in [0.0f32, -0.0, 65504.0, -65504.0, 65520.0, -65520.0, 65519.996, 131008.0,
                  f32::MIN_POSITIVE, -f32::MIN_POSITIVE, 5.96e-8, -5.96e-8, 2.98e-8] {
            assert_eq!(
                wgsl_arm(x),
                crate::fold::f32_to_f16_bits_saturating(x) as u32,
                "x={x:e} (0x{:08x})",
                x.to_bits()
            );
            checked += 1;
        }
        for x in [f32::INFINITY, f32::NEG_INFINITY] {
            assert_eq!(wgsl_arm(x) & 0x7fff, 0x7c00, "an infinity stays one: {x}");
        }
        assert_eq!(wgsl_arm(f32::NAN) & 0x7c00, 0x7c00, "a NaN stays a NaN");
        assert!(wgsl_arm(f32::NAN) & 0x3ff != 0, "...with a payload, so it is not an infinity");
        assert!(checked > 100_000, "the sweep must be a sweep: {checked}");
    }

    /// And the EMITTED TEXT is the thing that ships, so it is pinned line for line against the
    /// transcription above. A test of an algorithm that the module does not contain is a test
    /// of nothing [[vitars-probe-the-shader-dont-simulate-it]].
    #[test]
    fn the_emitted_portable_helper_is_the_algorithm_that_was_checked() {
        // The BRANCH-FREE form (2026-09-25a) - checked exhaustively over all 2^32 inputs
        // against the branch form it replaced and against IEEE round-to-nearest-even. This pins
        // the spelling that check covered; the list used to pin the old `if` form.
        for line in [
            "r = select(r, 0x7e00u, mag > 0x7f800000u);",
            "r = select(r, 0x7c00u, mag == 0x7f800000u);",
            "r = select(r, 0x7bffu, mag >= 0x477ff000u);",
            "r = select(r, 0u, mag < 0x33000000u);",
            "let nb = ((max(e, 112u) - 112u) << 10u) | ((mag >> 13u) & 0x3ffu);",
            "let normal = nb + select(0u, 1u, nrem > 0x1000u || (nrem == 0x1000u && (nb & 1u) == 1u));",
            "let sh = select(14u, 126u - e, e < 113u && e >= 102u);",
            "let half = 1u << (sh - 1u);",
            "let sub = sb + select(0u, 1u, srem > half || (srem == half && (sb & 1u) == 1u));",
        ] {
            assert!(HALF_HELPERS_PORTABLE.contains(line), "missing from the emitted helper: {line}");
        }
    }
    /// THE VARYING STAND-IN'S TWO HALVES MUST BE THE SAME FUNCTION, and one of them is WGSL
    /// text this test cannot run - so what it pins is the SPELLING, line for line.
    ///
    /// The Rust half (`case_texture_value_at`) is what the reference fetches; the WGSL half is
    /// what the module computes. If they drift, every program that samples anything diverges
    /// and it reads as a translation defect in the shader rather than in the rig.
    #[test]
    fn the_varying_texture_stand_in_is_one_function_spelled_twice() {
        crate::link::set_arm(crate::link::CASE_TEX_ARM, "vary");
        let body = "  let _tex0 = textureSample(t3, s3, vec2<f32>(bitcast<f32>(pa[0]), bitcast<f32>(pa[1])));
";
        let (module, units) = wrap_compute_module_for(body, ProgramKind::Fragment, &[]);
        assert_eq!(units, vec![3], "the unit is taken from the binding name: {module}");
        // The COORDINATE reaches the stand-in, which is the whole point of the arm.
        assert!(
            module.contains("gxp_case_tex(3u, vec3<f32>(vec2<f32>(bitcast<f32>(pa[0]), bitcast<f32>(pa[1])), 0.0))"),
            "the coordinate must be passed through verbatim:
{module}"
        );
        // ...and the taming is spelled exactly as the Rust twin computes it.
        assert!(
            module.contains("let t = min(max(c, vec3<f32>(-4.0)), vec3<f32>(4.0)) * 0.25;"),
            "got:
{module}"
        );
        let v = case_texture_value(3);
        assert!(
            module.contains(&format!("{:?} + t.x", v[0])) && module.contains(&format!("{:?})", v[3])),
            "the per-unit constants are the same ones the reference adds to:
{module}"
        );
        // A 3-COORD sample keeps its third component rather than being padded.
        let cube = "  let _tex1 = textureSample(t1, s1, vec3<f32>(a, b, c));
";
        let (m3, _) = wrap_compute_module_for(cube, ProgramKind::Fragment, &[]);
        assert!(m3.contains("gxp_case_tex(1u, vec3<f32>(a, b, c))"), "got:
{m3}");
        // A sample carrying a BIAS after the coordinate must not swallow it into the argument -
        // it travels as the LOD operand, tagged with the builtin it came from.
        let biased = "  let _tex2 = textureSampleBias(t2, s2, vec2<f32>(a, b), 0.5);
";
        let (mb, _) = wrap_compute_module_for(biased, ProgramKind::Fragment, &[]);
        assert!(
            mb.contains("gxp_case_texl(2u, vec3<f32>(vec2<f32>(a, b), 0.0), 1u, vec4<f32>(0.5, 0.0, 0.0, 0.0));"),
            "got:
{mb}"
        );
        // A GRADIENT's two derivative vectors fill the four LOD channels in order.
        let grad = "  let _tex2 = textureSampleGrad(t2, s2, vec2<f32>(a, b), vec2<f32>(d0, d1), vec2<f32>(d2, d3));
";
        let (mg, _) = wrap_compute_module_for(grad, ProgramKind::Fragment, &[]);
        assert!(
            mg.contains("gxp_case_texl(2u, vec3<f32>(vec2<f32>(a, b), 0.0), 3u, vec4<f32>(vec2<f32>(d0, d1), vec2<f32>(d2, d3)));"),
            "got:
{mg}"
        );
        // ...and the LOD form's terms are the Rust twin's, in its order.
        for line in [
            "let l = min(max(lod, vec4<f32>(-4.0)), vec4<f32>(4.0)) * 0.25;",
            "let km = b.w + 0.0625 * f32(mode);",
            "return vec4<f32>(b.x + l.w, b.y + l.z, b.z + l.y, km + l.x);",
        ] {
            assert!(mg.contains(line), "missing `{line}`:\n{mg}");
        }

        // And with the arm OFF the coordinate is discarded again, which is what every
        // measurement before this arm existed used.
        crate::link::set_arm(crate::link::CASE_TEX_ARM, "const");
        let (off, _) = wrap_compute_module_for(body, ProgramKind::Fragment, &[]);
        assert!(off.contains("gxp_case_tex(3u);"), "got:
{off}");
        assert!(!off.contains("min(max(c,"), "got:
{off}");
    }

    /// The Rust half's taming, checked at the places it can go wrong: inside the range, at both
    /// clamp bounds, past them, and on a value no comparison answers usefully.
    #[test]
    fn the_varying_stand_in_tames_its_coordinate_exactly() {
        use crate::interp::TexLodArg;
        let at = |c: [f32; 3]| case_texture_value_at(2, c, TexLodArg::IMPLICIT);
        let k = case_texture_value(2);
        // Inside the range: a quarter of the coordinate, exactly.
        let v = at([1.0, -2.0, 0.5]);
        assert_eq!(v[0], k[0] + 0.25);
        assert_eq!(v[1], k[1] - 0.5);
        assert_eq!(v[2], k[2] + 0.125);
        // Channel 3 is the pure constant, so a garbage coordinate leaves one readable channel.
        assert_eq!(v[3], k[3]);
        // At and past the bounds.
        assert_eq!(at([4.0, -4.0, 0.0])[0], k[0] + 1.0);
        assert_eq!(at([1.0e38, -1.0e38, 0.0])[0], k[0] + 1.0);
        assert_eq!(at([1.0e38, -1.0e38, 0.0])[1], k[1] - 1.0);
        // A NaN lands on a bound rather than propagating - `f32::max` returns the non-NaN
        // operand, which is the same answer WGSL's `max` gives.
        assert!(at([f32::NAN, 0.0, 0.0])[0].is_finite());

        // THE LOD FORMS: a bias and a level of the same value must DIFFER (that is the whole
        // point), and each gradient channel must land in its own output channel.
        let lod = |mode, args| case_texture_value_at(2, [0.0; 3], TexLodArg { mode, args });
        let bias = lod(TexLod::Bias, [1.0, 0.0, 0.0, 0.0]);
        let level = lod(TexLod::Level, [1.0, 0.0, 0.0, 0.0]);
        assert_eq!(bias[3], k[3] + 0.0625 + 0.25);
        assert_eq!(level[3], k[3] + 0.125 + 0.25);
        assert_eq!(bias[..3], level[..3]);
        let g = lod(TexLod::Gradient, [0.5, 1.0, 2.0, -4.0]);
        assert_eq!(g, [k[0] - 1.0, k[1] + 0.5, k[2] + 0.25, k[3] + 0.1875 + 0.125]);
    }

    /// THE CUBE INVERSE, AGAINST THE FORWARD RULE WRITTEN OUT SEPARATELY.
    ///
    /// The render rig does not hand a cube sampler an arbitrary direction and then try to model
    /// which face the hardware picked. It goes the other way: it decides the face and the texel,
    /// and builds the direction that names them - so the reference reads that texel directly and
    /// the hardware's major-axis selection never enters the comparison.
    ///
    /// That is only sound if the inverse is right, and a table of eighteen signed terms is
    /// exactly the shape that is wrong in one entry and agrees with itself everywhere. So this
    /// applies the FORWARD rule - the one the graphics specifications state, transcribed here
    /// and nowhere else in this crate - to the direction the table builds, and requires it to
    /// come back to the same face and the same texel.
    ///
    /// It also pins the two properties the exactness rests on: the major axis wins by a real
    /// margin (no tie to break), and the recovered coordinate is EXACT rather than merely close - every
    /// value in the chain is a small multiple of `1 / CASE_TEX_SIZE`, which f32 holds exactly.
    #[test]
    fn the_cube_direction_selects_the_face_and_texel_it_names() {
        // The forward mapping, from the specification: which face a direction names, and the
        // face coordinates it yields. Deliberately a second, independent statement.
        fn forward(d: [f32; 3]) -> (usize, f32, f32, f32) {
            let (x, y, z) = (d[0], d[1], d[2]);
            let (ax, ay, az) = (x.abs(), y.abs(), z.abs());
            if ax >= ay && ax >= az {
                if x > 0.0 { (0, -z, -y, ax) } else { (1, z, -y, ax) }
            } else if ay >= az {
                if y > 0.0 { (2, x, z, ay) } else { (3, x, -z, ay) }
            } else if z > 0.0 {
                (4, x, -y, az)
            } else {
                (5, -x, -y, az)
            }
        }

        let n = CASE_TEX_SIZE as f32;
        for face in 0..6usize {
            for &i in &[0u32, 1, 7, 31, CASE_TEX_SIZE - 1] {
                for &j in &[0u32, 2, 30, CASE_TEX_SIZE - 1] {
                    let u = (i as f32 + 0.5) / n;
                    let v = (j as f32 + 0.5) / n;
                    let (sc, tc) = (2.0 * u - 1.0, 2.0 * v - 1.0);
                    let d = case_cube_direction(face, sc, tc);

                    // The major axis wins outright: the other two components are at most
                    // `1 - 1/size` in magnitude, so nothing here depends on how a tie is broken.
                    let mag = [d[0].abs(), d[1].abs(), d[2].abs()];
                    let major = mag.iter().cloned().fold(0.0f32, f32::max);
                    assert_eq!(major, 1.0, "face {face} texel ({i},{j}): direction {d:?}");
                    let others: f32 = mag.iter().cloned().filter(|m| *m != 1.0).fold(0.0, f32::max);
                    assert!(
                        others <= 1.0 - 1.0 / n,
                        "face {face} texel ({i},{j}): a minor axis reached {others}, so the face \
                         selection is a tie-break rather than a decision"
                    );

                    let (got_face, gsc, gtc, ma) = forward(d);
                    assert_eq!(got_face, face, "texel ({i},{j}) landed on the wrong face: {d:?}");
                    // EXACT, not within a tolerance: every value is a multiple of 1/size.
                    let (gu, gv) = (0.5 * (gsc / ma + 1.0), 0.5 * (gtc / ma + 1.0));
                    assert_eq!(gu, u, "face {face} texel ({i},{j}): u did not come back exactly");
                    assert_eq!(gv, v, "face {face} texel ({i},{j}): v did not come back exactly");
                    assert_eq!((gu * n).floor() as u32, i, "face {face}: wrong texel column");
                    assert_eq!((gv * n).floor() as u32, j, "face {face}: wrong texel row");
                }
            }
        }
    }

    /// The generated WGSL switch is the table's own text, and it is a `vec3` per face with a
    /// `default` arm - which is what makes the helper exhaustive for a `u32` selector.
    #[test]
    fn the_cube_switch_is_generated_from_the_one_table() {
        let src = case_uv_fns();
        for f in 0..5 {
            assert!(src.contains(&format!("case {f}u: {{ return vec3<f32>(")), "missing face {f}:\n{src}");
        }
        assert!(src.contains("default: { return vec3<f32>("), "no default arm:\n{src}");
        assert!(!src.contains("CASE_CUBE_SWITCH") && !src.contains("CASE_TEX_SIZEf"), "unsubstituted:\n{src}");
        // Face +X is `( 1.0, -tc, -sc)`. Spelled out once here so a table edited by accident
        // has to be edited here too.
        assert!(src.contains("case 0u: { return vec3<f32>(1.0, -tc, -sc); }"), "+X face changed:\n{src}");
    }

    /// THE GATHER QUANTISER'S WHOLE REASON IS THE MARGIN, and the margin is invisible in the
    /// values it returns unless something checks it.
    ///
    /// `floor(uv * size - 0.5)` is what picks a gather's 2x2 footprint, and a coordinate that
    /// lands ON that boundary is one the hardware's subtexel rounding may take either side of -
    /// which would move all four texels and be reported as a translation defect. So the
    /// quantiser puts the sample a quarter of a texel clear of it, at every input.
    ///
    /// It must ALSO leave the fraction free to move, or the bilinear coefficients the
    /// instruction computes would be the same four constants in every case and would check
    /// nothing. Both properties at once is what the `+ 0.75 + frac * 0.5` form buys, and this
    /// is what says so.
    #[test]
    fn the_gather_quantiser_stays_clear_of_the_footprint_boundary() {
        let mut seen_low = false;
        let mut seen_high = false;
        // Inputs across the whole tamed range and past both ends, plus the shapes that break a
        // naive quantiser: a NaN, an infinity, a denormal, an exact bound.
        let mut inputs: Vec<f32> = vec![f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1e-45, -4.0, 4.0, 0.0];
        for k in 0..400 {
            inputs.push(-4.5 + 9.0 * (k as f32) / 400.0);
        }
        for c in inputs {
            let (_, frac) = case_render_gather(0, [c, c]);
            for f in frac {
                assert!(
                    (0.25..=0.75).contains(&f),
                    "input {c}: the gather fraction is {f}, which is not a quarter texel clear \
                     of the boundary the footprint's floor turns on"
                );
                if f < 0.35 {
                    seen_low = true;
                }
                if f > 0.65 {
                    seen_high = true;
                }
            }
        }
        assert!(
            seen_low && seen_high,
            "the fraction never moved across its range, so the bilinear coefficients this feeds \
             are constants and check nothing"
        );
    }

    /// The footprint is the 2x2 at the texel the quantiser named, CLAMPED at the edges - which
    /// is the addressing mode the rig binds, and the one place a corner texel is read twice.
    #[test]
    fn the_gather_footprint_is_the_two_by_two_the_quantiser_named() {
        // A coordinate in the middle: four DISTINCT texels, in the platform's order.
        let c = 0.0f32;
        let (i, _) = case_tex_index_frac(c);
        let (texels, _) = case_render_gather(3, [c, c]);
        let at = |x: u32, y: u32| case_texel_value(3, 0, x, y)[0];
        assert_eq!(texels, [at(i, i + 1), at(i + 1, i + 1), at(i + 1, i), at(i, i)]);
        assert_eq!(
            texels.iter().filter(|v| **v == texels[0]).count(),
            1,
            "the four texels of a gather must differ, or the instruction checks nothing"
        );
        // At the top edge the clamp makes two pairs equal rather than reading off the texture.
        let (edge, _) = case_render_gather(3, [100.0, 100.0]);
        let last = CASE_TEX_SIZE - 1;
        assert_eq!(edge[1], at(last, last), "the clamped corner");
        assert_eq!(edge, [at(last, last); 4], "every texel of the footprint clamps to the corner");
    }

    /// A render module is real WGSL - including the cube binding, whose type must match the
    /// three-component coordinate the quantiser produces, and the `discard` rewrite, which sits
    /// inside whatever block the predicate put it in.
    #[test]
    fn a_render_case_module_is_valid_wgsl() {
        let body = "  let _tex0 = textureSample(t1, s1, vec2<f32>(bitcast<f32>(pa[0]), bitcast<f32>(pa[1])));\n\
                    \x20 r[0] = bitcast<u32>(_tex0.x);\n\
                    \x20 let _tex1 = textureSampleBias(t2, s2, vec3<f32>(bitcast<f32>(pa[2]), bitcast<f32>(pa[3]), bitcast<f32>(pa[4])), 0.5);\n\
                    \x20 r[1] = bitcast<u32>(_tex1.y);\n\
                    \x20 let _guv2 = vec2<f32>(bitcast<f32>(pa[5]), bitcast<f32>(pa[6]));\n\
                    \x20 let _g2 = textureGather(0u, t1, s1, _guv2);\n\
                    \x20 let _gf2 = fract(_guv2 * vec2<f32>(textureDimensions(t1, 0u)) - vec2<f32>(0.5));\n\
                    \x20 r[2] = bitcast<u32>(_g2.x + _gf2.x);\n\
                    \x20 r[3] = bitcast<u32>(dpdx(bitcast<f32>(pa[7])));\n\
                    \x20 if (p[0]) {\n\
                    \x20 discard;\n\
                    \x20 }\n\
                    \x20 gxp_frag_depth = gxp_depth_to_window(bitcast<f32>(pa[8]), gxp_interp_depth);\n";
        let units = [
            TexBinding { unit: 1, coords: 2, cube: false, raw: false },
            TexBinding { unit: 2, coords: 3, cube: true, raw: false },
        ];
        let (module, rewrites) =
            wrap_render_case_module_for(body, ProgramKind::Fragment, &[], &units).expect("render module");
        assert_eq!(rewrites, RenderRewrites { samples: 2, gathers: 1, kills: 1 });
        // The two uniformity-bearing forms became explicit level-0 samples; the cube one took
        // the cube quantiser and the flat one the flat quantiser.
        assert!(module.contains("textureSampleLevel(t1, s1, gxp_case_uv2("), "flat sample:\n{module}");
        assert!(module.contains("textureSampleLevel(t2, s2, gxp_case_uv3c("), "cube sample:\n{module}");
        assert!(!module.contains("textureSampleBias"), "a biased sample survived:\n{module}");
        assert!(module.contains("var t2: texture_cube<f32>;"), "cube binding:\n{module}");
        assert!(module.contains("let _guv2 = gxp_case_uv2g("), "gather coordinate:\n{module}");
        assert!(!module.contains("discard;"), "the discard was not rewritten:\n{module}");
        assert!(module.contains("gxp_killed = 1u;"), "the kill is not recorded:\n{module}");
        let m = naga::front::wgsl::parse_str(&module)
            .unwrap_or_else(|e| panic!("render module failed to parse:\n{module}\n\n{e:?}"));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&m)
            .unwrap_or_else(|e| panic!("render module failed validation:\n{module}\n\n{e:?}"));
    }

    /// AN UNREWRITTEN SAMPLE MUST BE COUNTABLE, because it is not a compile error.
    ///
    /// A `textureSample` the parse missed stays a real sample on an UNQUANTISED coordinate: the
    /// module compiles, runs, and picks whichever texel the device's subtexel rounding lands on.
    /// The only thing between that and a fabricated divergence is the caller comparing these
    /// counts against the instruction stream, so the counts have to be honest about a miss.
    #[test]
    fn a_sample_the_rewrite_cannot_parse_is_not_counted() {
        let units = [TexBinding { unit: 1, coords: 2, cube: false, raw: false }];
        // A shape `emit_tex` never writes: the coordinate is not a `vecK<f32>` constructor.
        let odd = "  let _tex0 = textureSample(t1, s1, someOtherCoord);\n";
        let (module, rewrites) =
            wrap_render_case_module_for(odd, ProgramKind::Fragment, &[], &units).expect("module");
        assert_eq!(rewrites.samples, 0, "an unparsed sample was counted as rewritten:\n{module}");
        assert!(module.contains("textureSample(t1, s1, someOtherCoord)"), "left alone:\n{module}");
    }
}

#[cfg(test)]
mod f16_fcmp_tests {
    /// A NATIVE build keeps the bit-pattern saturation test - the oracle must not move - and the
    /// swap back from the shipped float form must hit BOTH clamp lines, or one helper would
    /// silently stay in the other form.
    #[test]
    fn a_native_build_emits_the_bit_test_clamp() {
        for text in [super::HALF_HELPERS_NATIVE, include_str!("../f16rounding/q2vec.wgsl")] {
            assert!(text.contains("clamp(v, "), "the shipped source carries the clamp form");
            let out = super::f16_clamp_form(text);
            assert!(!out.contains("abs(v)"), "native must swap every float clamp back:\n{out}");
            assert!(out.contains("0x477fe000u"), "{out}");
        }
    }
}
