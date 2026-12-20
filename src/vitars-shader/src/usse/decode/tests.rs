use super::*;
use crate::ir::{CompareMethod, TexLod};

#[cfg(test)]
mod tests {
    use super::*;

    /// Inverse of [`field`]: pack named values into a 32-bit word MSB-first per `table`.
    /// Used to build synthetic instruction words with known fields, so the decoder can be
    /// checked against the grammar layout exactly.
    fn encode(table: &[Field], vals: &[(&str, u32)]) -> u32 {
        // Verify the table tiles a full 32 bits (a grammar invariant).
        let sum: u8 = table.iter().map(|&(_, w)| w).sum();
        assert_eq!(sum, 32, "table widths must sum to 32");
        let mut word = 0u32;
        let mut pos = 32u8;
        for &(fname, width) in table {
            pos -= width;
            if let Some(&(_, v)) = vals.iter().find(|&&(n, _)| n == fname) {
                let mask = if width == 32 { u32::MAX } else { (1u32 << width) - 1 };
                word |= (v & mask) << pos;
            }
        }
        word
    }

    fn word(hi: u32, lo: u32) -> u64 {
        ((hi as u64) << 32) | lo as u64
    }

    #[test]
    fn field_extraction_is_inverse_of_encode() {
        // Round-trip a set of fields through the 0x08 layout.
        let hi = encode(
            G08_HIGH,
            &[("opcode1", 0x01), ("predicate", 0b101), ("swz_en", 1), ("neg_op1", 1)],
        );
        assert_eq!(field(hi, G08_HIGH, "opcode1"), 0x01);
        assert_eq!(field(hi, G08_HIGH, "predicate"), 0b101);
        assert_eq!(field(hi, G08_HIGH, "swz_en"), 1);
        assert_eq!(field(hi, G08_HIGH, "neg_op1"), 1);
        assert_eq!(field(hi, G08_HIGH, "abs_op1"), 0);

        let lo = encode(G08_LOW, &[("op0", 0x2a), ("op1", 0x11), ("op2", 0x07), ("opcode2", 0b011)]);
        assert_eq!(field(lo, G08_LOW, "op0"), 0x2a);
        assert_eq!(field(lo, G08_LOW, "op1"), 0x11);
        assert_eq!(field(lo, G08_LOW, "op2"), 0x07);
        assert_eq!(field(lo, G08_LOW, "opcode2"), 0b011);
    }

    #[test]
    fn opcode1_is_top_five_bits() {
        // opcode1 occupies instruction bits 63:59.
        assert_eq!(opcode1(word(0x0100_0000, 0)), 0x00);
        assert_eq!(opcode1(word(0b0001_1000 << 24, 0)), 0x03); // 0x18 group
        assert_eq!(opcode1(word(0b0011_1000 << 24, 0)), 0x07); // 0x38 group
        assert_eq!(opcode1(word(0xffff_ffff, 0xffff_ffff)), 0x1f);
    }

    #[test]
    fn all_group_tables_tile_32_bits() {
        for (name, high, low) in GROUP_TABLES {
            let sh: u8 = high.iter().map(|&(_, w)| w).sum();
            let sl: u8 = low.iter().map(|&(_, w)| w).sum();
            assert_eq!(sh, 32, "{name} high table must tile 32 bits");
            assert_eq!(sl, 32, "{name} low table must tile 32 bits");
        }
    }

    #[test]
    fn decodes_alu_op_operands_banks_and_index() {
        // 0x10-group (f16) instruction: opcode2=1 (add), op0/op1/op2 registers, banks via
        // opt fields. Register index = field*2 (henkaku fact); banks via RS2/RSI2.
        let hi = encode(
            G08_HIGH,
            &[("opcode1", 0x02), ("predicate", 0), ("opt0", 0b10) /* pa */],
        );
        let lo = encode(
            G08_LOW,
            &[("opcode2", 1), ("op0", 0x0c), ("op1", 0x05), ("op2", 0x21),
              ("opt1", 0b00) /* r */, ("opt2", 0b11) /* sa */],
        );
        let ins = decode(word(hi, lo));
        assert_eq!(ins.group, 0x02);
        assert_eq!(ins.op, Op::Add);
        assert!(ins.half_precision, "0x10 group is f16");
        assert_eq!(ins.pred, Predicate::Always);
        // dest: bank pa (RSI2 0b10), index 0x0c*2 = 0x18.
        let d = ins.dest.unwrap();
        assert_eq!(d.bank, Bank::PrimaryAttr);
        assert_eq!(d.index, 0x18);
        // src1: bank r (temp), index 0x05*2 = 0x0a. src2: bank sa, index 0x21*2 = 0x42.
        assert_eq!(ins.srcs.len(), 2);
        assert_eq!((ins.srcs[0].bank, ins.srcs[0].index), (Bank::Temp, 0x0a));
        assert_eq!((ins.srcs[1].bank, ins.srcs[1].index), (Bank::SecondaryAttr, 0x42));
        assert!(ins.is_supported());
    }

    #[test]
    fn alu_opcode2_maps_all_eight_ops() {
        let want = [Op::Mul, Op::Add, Op::Frc, Op::Dsx, Op::Dsy, Op::Min, Op::Max, Op::Dot { components: 4 }];
        for (opc2, exp) in want.iter().enumerate() {
            let hi = encode(G08_HIGH, &[("opcode1", 0x01)]);
            let lo = encode(G08_LOW, &[("opcode2", opc2 as u32)]);
            assert_eq!(decode(word(hi, lo)).op, *exp, "opcode2={opc2}");
        }
    }

    #[test]
    fn alu_swizzle_and_mask_decode() {
        // op1 per-channel RSWZ3 = y,z,w,x ; op2 RSWZ2 = xyzw ; dest mask = all (11 1 1).
        let hi = encode(
            G08_HIGH,
            &[("opcode1", 0x01), ("swz_mask3", 1), ("swz_mask2", 1), ("swz_mask1", 1), ("swz_en", 1),
              ("op1_swz_c2x", 0b01) /* c2 hi bits -> with c20 below */,
              ("op1_swz_c3x", 0b01), ("op1_swz_c30", 1),
              ("swz_alt_op2", 0b01), ("op2_swz", 0b00) /* -> xyzw */,
              ("abs_op1", 1)],
        );
        let lo = encode(
            G08_LOW,
            &[("opcode2", 0), ("op1_swz_c0", 1) /* y */, ("op1_swz_c1", 2) /* z */,
              ("op1_swz_c20", 1) /* c2 = 01<<1|1 = 3 -> w */],
        );
        let ins = decode(word(hi, lo));
        // c3 = c3x(01)<<1 | c30(1) = 0b011 = 3 -> w. So op1 swizzle = [y,z,w,w]? c0=1,c1=2,c2=3,c3=3.
        assert_eq!(ins.srcs[0].swizzle, [1, 2, 3, 3]);
        assert!(ins.srcs[0].abs);
        assert_eq!(ins.srcs[1].swizzle, [0, 1, 2, 3]); // op2 xyzw
        assert_eq!(ins.write_mask, [true, true, true, true]);
    }

    #[test]
    fn decodes_real_vmovc_conditional_move() {
        // The real VMOVC word that blocked frag_82ee8c30 at instr #12: F32 conditional move,
        // compare method LT_ZERO (test_bit_2=1, test_bit_1=0), unpredicated, no extended bank.
        let ins = decode(0x38404506a1001006);
        assert_eq!(ins.group, 0x07);
        assert_eq!(ins.op, Op::Cmov { test: crate::ir::CompareMethod::LtZero });
        assert!(!ins.half_precision, "move_data_type 5 = F32");
        assert_eq!(ins.pred, Predicate::Always);
        assert_eq!(ins.blocked, None, "a plain float VMOVC must not be blocked");
        assert!(ins.is_supported());
        // VMOVC carries three sources: src1 (true), src2 (false), src0 (test).
        assert_eq!(ins.srcs.len(), 3);
    }

    #[test]
    fn vmovc_extended_bank_src0_names_output_or_secondary_attr() {
        // A retail title's heavy-phase word: F16 VMOVC, mask 0001, LTE-zero test,
        // src1 the CNST6 constant row, src2 selector 3, and src0 carrying BOTH its
        // one-bit selector (bit 34 = 1) and its extension bit (bit 50). The A.2 src0
        // row every other group reads widens that selector to OUTPUT (ext, sel 0) or
        // SECATTR (ext, sel 1) - it is not the indexed/special row the two-bit
        // selectors take, so this is `pa[2].x = sa[2].x <= 0 ? cnst[0].x : sa[6].x`
        // in double-register numbers, not an unmodelled addressing mode.
        let ins = decode(0x38c6_4486_7104_1003);
        assert_eq!(ins.blocked, None, "extended-bank src0 must decode: {:?}", ins.blocked);
        assert_eq!(ins.op, Op::Cmov { test: CompareMethod::LteZero });
        assert!(ins.half_precision, "move_data_type 4 = F16");
        assert_eq!(ins.write_mask, [true, true, false, false], "mask 0001 at F16 writes the half pair");
        let dest = ins.dest.expect("a destination");
        assert_eq!((dest.bank, dest.index), (Bank::PrimaryAttr, 2));
        assert_eq!((ins.srcs[0].bank, ins.srcs[0].index), (Bank::Constant, 0), "src1 CNST6");
        assert_eq!((ins.srcs[1].bank, ins.srcs[1].index), (Bank::SecondaryAttr, 6), "src2 sel 3");
        assert_eq!(
            (ins.srcs[2].bank, ins.srcs[2].index),
            (Bank::SecondaryAttr, 2),
            "src0 ext+sel1 = SECATTR, field 1 doubled"
        );
        // The other extended row: ext with selector 0 names OUTPUT.
        let out = decode(0x38c6_4486_7104_1003 & !(1 << 34));
        assert_eq!(out.blocked, None, "{:?}", out.blocked);
        assert_eq!((out.srcs[2].bank, out.srcs[2].index), (Bank::Output, 2));
        // A destination extension bit still blocks, by its own name.
        let dest_ext = decode(0x38c6_4486_7104_1003 | (1 << 51));
        assert!(dest_ext.blocked.is_some_and(|why| why.contains("destination")), "{:?}", dest_ext.blocked);
    }

    /// LIMM's destination and 32-bit immediate, on the football title's own words - and the
    /// cross-check that makes the immediate assembly a closure rather than a fit.
    ///
    /// That title compiles ONE skinned shader two ways. The first loads three constants with
    /// LIMMs; the second has no LIMM at all and reads the same three out of its LITERAL TABLE,
    /// which the container spells out. The three values have to agree, and they do.
    #[test]
    fn limm_assembles_the_three_constants_its_other_compilation_keeps_as_literals() {
        // `pa[7] = 0x7FFFFFFF` - the sentinel a byte-wise conditional move selects one
        // instruction later. `vert_90c28c60`'s literal table holds it at `sa[83]`.
        let a = decode(0xfca1_f1f2_00ff_ffff);
        assert_eq!(a.blocked, None, "{:?}", a.blocked);
        assert_eq!(a.op, Op::Limm { value: 0x7fff_ffff });
        let d = a.dest.expect("a destination");
        assert_eq!((d.bank, d.index), (Bank::PrimaryAttr, 7), "number[27:21], UNDOUBLED");
        assert_eq!(a.write_mask, [true, false, false, false], "one whole 32-bit lane");

        // `o[0] = -2^31` - broadcast to o[1..3] and then used as the floor of a `>=` running
        // maximum. The other compilation's literal table holds `0xcf000000` at `sa[78]` and
        // feeds it to a `Max`, which is the same role. This is the word that pins BIT 54 as
        // the immediate's top bit: without it the value is `+2^31`, the floor of a MINIMUM.
        let b = decode(0xfce1_3181_0000_0000);
        assert_eq!(b.blocked, None, "{:?}", b.blocked);
        assert_eq!(b.op, Op::Limm { value: 0xcf00_0000 });
        let d = b.dest.expect("a destination");
        assert_eq!((d.bank, d.index), (Bank::Output, 0));

        // `pa[5] = 65536` - added as a byte offset by the IMAD32 one instruction later, whose
        // `src2` names `pa[5]`. Five is ODD, so no doubled field can name it. The literal
        // tables hold `0x00010000` too (`sa[82]`, `sa[100]`).
        let c = decode(0xfca0_0002_00a1_0000);
        assert_eq!(c.blocked, None, "{:?}", c.blocked);
        assert_eq!(c.op, Op::Limm { value: 0x0001_0000 });
        let d = c.dest.expect("a destination");
        assert_eq!((d.bank, d.index), (Bank::PrimaryAttr, 5));
        // The same constant into three other registers, in three other programs.
        for (w, n) in
            [(0xfca0_0002_0261_0000u64, 19u8), (0xfca0_0002_00e1_0000, 7), (0xfca0_0002_0061_0000, 3)]
        {
            let i = decode(w);
            assert_eq!(i.op, Op::Limm { value: 0x0001_0000 }, "{w:#018x}");
            assert_eq!(i.dest.expect("dest").index, n, "{w:#018x}");
        }
    }

    /// SMBO sets a `src1` base offset because a SIX-bit operand field cannot name a register
    /// above 63 - and the two words that establish it both land on a `0x7fffffff` literal.
    #[test]
    fn smbo_programs_a_src1_base_and_refuses_every_slot_it_cannot_place() {
        // base 20: `src1` field 63 -> `sa[83]`, which `vert_90c28c60`'s literal table holds.
        assert_eq!(smbo_src1_base(0xfb10_0000_0001_4000), Some(20));
        assert_eq!(decode(0xfb10_0000_0001_4000).blocked, None);
        // base 38: field 63 -> `sa[101]`, which `vert_90c2e8f0`'s table holds.
        assert_eq!(smbo_src1_base(0xfb10_0000_0002_6000), Some(38));
        // Both spellings of the all-zero reset the same programs emit after a use.
        for reset in [0xfb10_0000_0000_0000u64, 0xfb14_0000_0000_0000] {
            assert_eq!(smbo_src1_base(reset), Some(0), "{reset:#018x}");
            assert_eq!(decode(reset).blocked, None, "{reset:#018x}");
        }
        // Any other slot, and bit 50 over a non-zero base, stay refused.
        for bad in [
            0xfb10_0000_0000_0001u64,
            0xfb10_0000_1000_0000,
            0xfb10_0100_0000_0000,
            0xfb14_0000_0001_4000,
        ] {
            assert!(decode(bad).blocked.is_some(), "{bad:#018x} must block");
        }
        // A word that is not an SMBO has no base.
        assert_eq!(smbo_src1_base(0xfca1_f1f2_00ff_ffff), None);
    }

    /// VMOVCU8 is a BYTE-WISE conditional move over RAW lanes: one register, four bytes, every
    /// operand undoubled. On the football title's own word, which is the evidence.
    #[test]
    fn vmovcu8_is_a_byte_wise_select_over_undoubled_raw_lanes() {
        // `r[8] = (pa[12].byte[c] != 0) ? pa[7].byte[c] : pa[16].byte[c]`, all four bytes -
        // the last of the four the program emits in a row, and the one whose destination the
        // IMAD32 four instructions later reads as `r[8]`.
        let ins = decode(0x388082a4af20c1d0);
        assert_eq!(ins.blocked, None, "the byte form needs no float view: {:?}", ins.blocked);
        assert_eq!(ins.op, Op::CmovU8 { test: CompareMethod::NeZero });
        let dest = ins.dest.expect("a destination");
        assert_eq!((dest.bank, dest.index), (Bank::Temp, 8), "UNDOUBLED destination field 8");
        assert_eq!(ins.write_mask, [true; 4], "four BYTES of that one register");
        // srcs are [src1 (true), src2 (false), src0 (test)], every number undoubled.
        assert_eq!((ins.srcs[0].bank, ins.srcs[0].index), (Bank::PrimaryAttr, 7), "the LIMM's register");
        assert_eq!((ins.srcs[1].bank, ins.srcs[1].index), (Bank::PrimaryAttr, 16));
        assert_eq!((ins.srcs[2].bank, ins.srcs[2].index), (Bank::PrimaryAttr, 12));
        assert!(!ins.half_precision, "nothing here is read through a float view");
        assert!(ins.is_supported());
        // A predicated unconditional VMOV still blocks (predicate model not yet wired).
        let pred = decode(0x39000000_00000000);
        assert!(pred.blocked.is_some());
    }

    #[test]
    fn vmov_src1_extended_constant_decodes_and_index_blocks() {
        // An unconditional VMOV whose src1 is in extended-bank mode (alt_opt1 = bit 49) with
        // opt1 = 01 selects a CNST6 constant (SGX543 operand-N table): op1 (bits 11:6) is the
        // constant selector. Build a synthetic word: opcode1 0x38, data_type F32 (5 @ 42:40),
        // dest = output reg (opt0 = 01 @ 33:32, op0 = 9 @ 23:18 -> o[18]), write channel 0.
        let base: u64 = (0x07 << 59)   // opcode1 0x38 (top 5 bits)
            | (5 << 40)                // data_type F32
            | (1 << 32)                // opt0 = 01 -> output bank (dest)
            | (9 << 18)                // op0 dest field 9 -> reg_index 18
            | (1 << 24)                // write_mask channel 0
            | (2 << 6)                 // op1 field = 2 (CNST6 selector 2 = 1.0)
            | (1 << 49); // alt_opt1: src1 extended-bank
        // opt1 = 01 (bit 30 set) -> CNST6 constant, resolvable.
        let cst = decode(base | (1 << 30));
        assert_eq!(cst.op, Op::Mov);
        assert_eq!(cst.blocked, None, "src1 ext-constant must decode, not block");
        assert_eq!(cst.srcs.len(), 1);
        assert_eq!(cst.srcs[0].bank, Bank::Constant);
        assert_eq!(cst.srcs[0].index, 2);
        assert_eq!((cst.dest.unwrap().bank, cst.dest.unwrap().index), (Bank::Output, 18));
        // opt1 = 00 is INDEXED1 - a register-INDIRECT read through `idx[0]`, the R6 number
        // doubled exactly as a register number is, and NO swizzle (an indexed operand's
        // components are consecutive). It used to be refused here as "not modeled", which was
        // a statement about this decoder: the row is `ext_source_r6`'s, the pack group already
        // reads it, and a football title emits one directly after the `LoadIndex` that sets
        // the register.
        let idx = decode(base); // bits 31:30 = 00
        assert_eq!(idx.blocked, None, "src1 indexed1 resolves through ext_source_r6");
        assert_eq!(idx.srcs[0].bank, Bank::Indexed);
        assert_eq!(idx.srcs[0].index, 4, "R6 field 2 doubled");
        assert_eq!(idx.srcs[0].swizzle, [0, 1, 2, 3], "an indexed source carries no swizzle");
        // IMMEDIATE (opt1 = 10) is a scalar literal whose number IS the value, undoubled.
        let imm = decode(base | (2 << 30));
        assert_eq!(imm.blocked, None, "src1 immediate is a literal, not a register file");
        assert_eq!((imm.srcs[0].bank, imm.srcs[0].index), (Bank::Immediate, 2));
    }

    /// The group-0x1a IMAD32-STEP layout, checked against the two shapes the corpus carries -
    /// a golf title's world vertex programs, where every one of its eighteen words is one of
    /// these four.
    ///
    /// SHAPE 1 is the ADDRESS computation: `pa[0] += sa[107]`, done as the two halves of a
    /// 16x32 multiplier with the immediate 1. Its `src0` reaches the SECATTR bank through this
    /// group's own extension bit, which is where the driver put the bound buffer's pointer.
    ///
    /// SHAPE 2 is the LOOP-COUNTER increment: `pa[17] += 1`, whose two steps must use a scratch
    /// register because the destination is also `src0`.
    #[test]
    fn group_1a_imad32_step_closes_on_the_corpus_words() {
        // Shape 1, step 0 and step 1: identical but for the step selector.
        for (word, high) in [(0xd092_8006_a01a_c080u64, true), (0xd082_8006_a01a_c080, false)] {
            let instr = decode(word);
            assert_eq!(instr.group, 0x1a);
            assert_eq!(instr.op, Op::IntMadStep { signed: false, high_half: high });
            assert_eq!(instr.pred, Predicate::Always);
            assert_eq!(instr.blocked, None, "the layout must close with nothing blocked");
            let dest = instr.dest.expect("a decoded destination");
            assert_eq!((dest.bank, dest.index), (Bank::PrimaryAttr, 0));
            // src0 is the driver-placed POINTER, in SECATTR - reachable only through bit 47.
            assert_eq!((instr.srcs[0].bank, instr.srcs[0].index), (Bank::SecondaryAttr, 107));
            assert_eq!((instr.srcs[1].bank, instr.srcs[1].index), (Bank::Immediate, 1));
            assert_eq!((instr.srcs[2].bank, instr.srcs[2].index), (Bank::PrimaryAttr, 0));
            assert_eq!(instr.write_mask, [true, false, false, false]);
            assert_eq!(repeat_extra_iterations(word), Some(0));
        }
        // Shape 2: the counter increment. Step 0 writes a scratch and adds the literal 1;
        // step 1 writes the counter and adds the scratch.
        let lo = decode(0xd083_0006_a004_4081);
        assert_eq!(lo.op, Op::IntMadStep { signed: false, high_half: false });
        assert_eq!(lo.blocked, None);
        assert_eq!(lo.dest.map(|d| (d.bank, d.index)), Some((Bank::PrimaryAttr, 0)));
        assert_eq!((lo.srcs[0].bank, lo.srcs[0].index), (Bank::PrimaryAttr, 17));
        assert_eq!((lo.srcs[1].bank, lo.srcs[1].index), (Bank::Immediate, 1));
        assert_eq!((lo.srcs[2].bank, lo.srcs[2].index), (Bank::Immediate, 1));
        let hi = decode(0xd092_0006_a224_4080);
        assert_eq!(hi.op, Op::IntMadStep { signed: false, high_half: true });
        assert_eq!(hi.blocked, None);
        assert_eq!(hi.dest.map(|d| (d.bank, d.index)), Some((Bank::PrimaryAttr, 17)));
        assert_eq!((hi.srcs[0].bank, hi.srcs[0].index), (Bank::PrimaryAttr, 17));
        assert_eq!((hi.srcs[1].bank, hi.srcs[1].index), (Bank::Immediate, 1));
        assert_eq!((hi.srcs[2].bank, hi.srcs[2].index), (Bank::PrimaryAttr, 0));
    }

    /// Every group-0x1a form whose FIELD the corpus establishes but whose MEANING it does not
    /// must hard-fail rather than decode through a table fitted to the unsigned, unrepeated,
    /// unnegated one.
    #[test]
    fn group_1a_blocks_what_it_cannot_establish() {
        let base: u64 = 0xd082_8006_a01a_c080;
        for (name, word) in [
            ("reserved bits 43:42", base | 1 << 42),
            ("reserved bits 38:35", base | 1 << 35),
            ("sn value 2 (bit 53)", base | 1 << 53),
            ("a repeat count", base | 1 << 44),
            ("a negated src1", base | 1 << 40),
            ("a negated src2", base | 1 << 39),
            ("an extended destination bank", base | 1 << 51),
        ] {
            assert!(
                decode(word).blocked.is_some(),
                "{name} must block rather than decode through this layout"
            );
        }
    }

    /// The SIGNED form decodes, and the reason it may is that the PAIR's value does not depend
    /// on the sign rule this group's layout leaves open.
    ///
    /// It used to hard-fail on "no word in the corpus is signed", which stopped being true: a
    /// football title sets bit 41 on 20 of its 126 group-0x1a occurrences, and they were its
    /// largest single blocked cause at 194 fallback draws. Two facts retire the refusal, and
    /// both are pinned here because each alone would be thinner than it looks.
    #[test]
    fn group_1a_emits_the_signed_form_because_the_pair_is_sign_independent() {
        // A real signed pair, verbatim: `vert_90b2d9c0` #6 and #7. Same src0, same src1, and the
        // high step's src2 is the low step's destination - the shape `validate_imad_step_pairs`
        // requires, which is what confines the reading to the pair's net value.
        let lo = decode(0xd083_0206_a000_c180u64);
        let hi = decode(0xd092_0206_a000_c180u64);
        assert_eq!(lo.op, Op::IntMadStep { signed: true, high_half: false });
        assert_eq!(hi.op, Op::IntMadStep { signed: true, high_half: true });
        assert_eq!(lo.blocked, None, "the signed form must decode: {:?}", lo.blocked);
        assert_eq!(hi.blocked, None, "the signed form must decode: {:?}", hi.blocked);
        // BOTH STEPS CARRY THE FLAG. Over the corpus all 57 well-formed pairs agree on bit 41,
        // so it describes the pair, not one half - which is what the old refusal was asking.
        assert_eq!(lo.srcs[0].index, hi.srcs[0].index);
        assert_eq!(lo.srcs[1].index, hi.srcs[1].index);
        assert_eq!(hi.srcs[2].index, lo.dest.expect("a destination").index);
        // The arithmetic that makes one emission right for both readings: the pair computes
        // `x*y + z` modulo 2^32, and two's-complement multiplication agrees on the low 32 bits
        // for signed and unsigned operands. Stated over the emitted form itself.
        for (x, y, z) in [(0xffff_8000u32, 7u32, 3u32), (0x0001_2345, 0xdead_beef, 0), (0x8000_0000, 3, 9)] {
            let paired = ((x >> 16).wrapping_mul(y) << 16)
                .wrapping_add((x & 0xffff).wrapping_mul(y))
                .wrapping_add(z);
            assert_eq!(paired, x.wrapping_mul(y).wrapping_add(z), "x={x:#x} y={y:#x}");
            let as_signed = (x as i32).wrapping_mul(y as i32).wrapping_add(z as i32) as u32;
            assert_eq!(paired, as_signed, "signed and unsigned must agree mod 2^32");
        }
    }

    /// The group-0x78 VTSTMSK layout, checked against the ONE word the whole corpus carries -
    /// the per-texel depth comparison of a golf title's shadow filter, which appears in three
    /// of its world fragment programs and nowhere else.
    ///
    /// The reading is `i0[c] = (r[c] - i0[c]) > 0 ? 1 : 0` for all four channels: the four
    /// gathered shadow-map depths against the reference depth a `mov` broadcast into `i0`,
    /// written back as a numeric mask the next instruction dots against the sample's bilinear
    /// coefficients.
    #[test]
    fn group_78_vtstmsk_closes_on_the_word_that_established_it() {
        let instr = decode(0x78c0_8aa0_0f93_807c);
        assert_eq!(instr.group, 0x0f);
        assert_eq!(instr.op, Op::TestMask { alu: TestAlu::Sub, cmp: TestCmp::Gt, byte_mask: false });
        assert_eq!(instr.pred, Predicate::Always);
        assert_eq!(instr.blocked, None, "the layout must close with nothing blocked");
        // Destination and src2 are the SAME internal register: the reference depth goes in and
        // the mask comes back out.
        let dest = instr.dest.expect("a decoded destination");
        assert_eq!((dest.bank, dest.index), (Bank::Internal, 0));
        assert_eq!((instr.srcs[0].bank, instr.srcs[0].index), (Bank::Temp, 0));
        assert_eq!((instr.srcs[1].bank, instr.srcs[1].index), (Bank::Internal, 0));
        // A mask is per-channel, so all four are written.
        assert_eq!(instr.write_mask, [true; 4]);
        assert_eq!(repeat_extra_iterations(0x78c0_8aa0_0f93_807c), Some(0));
    }

    /// The VTSTMSK forms the corpus does not establish stay blocked - the precision-mask form
    /// on a float family, the reserved form, and a write-back-disabled word that would write
    /// nothing - while the 8-BIT form on a FLOAT family no longer does.
    ///
    /// That pair was refused because the two readings of what a mask writes disagreed on both
    /// the value and the channel count. RESTATED 2026-09-23c: it is the BYTE MASK - four
    /// channels as the bytes of one register, destination doubled - which a football title's
    /// skinning programs feed straight into a byte-wise conditional move (the earlier "read back
    /// as a float multiplier" consumer was a later DOT's result). See `byte_mask` in
    /// `decode_grp_test_mask`.
    #[test]
    fn group_78_vtstmsk_blocks_what_it_cannot_establish() {
        let base: u64 = 0x78c0_8aa0_0f93_807c;
        for (name, word) in [
            ("the precision mask type", (base & !(0b11 << 36)) | (1 << 36)),
            ("the reserved mask type", (base & !(0b11 << 36)) | (3 << 36)),
            ("test_wben clear", base & !(1 << 20)),
        ] {
            assert!(decode(word).blocked.is_some(), "{name} must block");
        }
        // The 8-bit form on a float family is the BYTE mask: one register, the channels as bytes.
        let eight_bit = decode(base & !(0b11 << 36));
        assert_eq!(eight_bit.blocked, None, "8-bit mask type on a float family");
        assert_eq!(eight_bit.op, Op::TestMask { alu: TestAlu::Sub, cmp: TestCmp::Gt, byte_mask: true });
        assert_eq!(eight_bit.write_mask, [true, false, false, false], "one register, channel x");
        assert_eq!(decode(base).write_mask, [true; 4], "the numeric form keeps four float lanes");
        // ...and it does NOT unblock an integer family, where 0xFF and 0xFFFF differ.
        let u16_word: u64 = 0x7802_0192_71f6_a839;
        assert!(
            decode((u16_word & !(0b11 << 36)) | (0 << 36)).blocked.is_some(),
            "an 8-bit mask on the unsigned-16 family stays refused"
        );
    }

    /// `test_flag_2` (bit 50) is `src1_neg` - the ALU sees `-src1` - and the FLOAT families
    /// apply it rather than refusing it.
    ///
    /// The fact is the vendor bit-definition header's "negate source 1" flag for this group,
    /// defined as bit 18 of the word's HIGH 32-bit half, i.e. bit 50. The bit is CLEAR on every
    /// word any captured corpus contains except one title's four, so this arm changes no
    /// program that already recompiles - which the whole-corpus link census confirms.
    #[test]
    fn group_78_vtstmsk_test_flag_2_is_src1_negate_on_the_float_families() {
        let base: u64 = 0x78c0_8aa0_0f93_807c;
        let plain = decode(base);
        assert!(!plain.srcs[0].neg, "the calibration word does not negate");

        let negated = decode(base | 1 << 50);
        assert_eq!(negated.blocked, None, "a float VTSTMSK with src1_neg is no longer refused");
        assert_eq!(negated.op, plain.op, "the flag changes no operation");
        assert!(negated.srcs[0].neg, "src1 is negated");
        assert!(!negated.srcs[1].neg, "src2 is untouched");
        // Everything else about the two decodes is identical, so the flag cannot have moved
        // an operand or a mask.
        assert_eq!(
            (negated.dest, negated.write_mask, negated.pred, negated.srcs[1]),
            (plain.dest, plain.write_mask, plain.pred, plain.srcs[1]),
        );

        // AND IT STAYS REFUSED ON THE NON-FLOAT FAMILY, whose emit path reads whole raw
        // lanes and has no negate to apply - taking the flag there would DROP it silently.
        let u16_word: u64 = 0x7802_0192_71f6_a839;
        assert_eq!(decode(u16_word).blocked, None, "the unsigned-16 calibration word decodes");
        assert!(
            decode(u16_word | 1 << 50)
                .blocked
                .is_some_and(|w| w.contains("src1 negate")),
            "src1_neg on the raw-lane path must block"
        );
    }

    /// The group-0xE0 GATHER form, on the word a golf title's shadow filter uses: a 2D
    /// implicit-LOD gather into `r0`, whose four F16 bilinear coefficients follow at `r4`.
    #[test]
    fn group_e0_gather4_decodes_the_corpus_word() {
        let instr = decode(0xe001_c464_e001_0580);
        assert_eq!(instr.group, 0x1c);
        // The sampler ORDINAL is what the raw word carries; `decode_shader` resolves it to a
        // GXM texture unit against the container's own table.
        assert_eq!(instr.op, Op::TexGather { unit: 11, coords: 2, coord_half: false });
        assert_eq!(instr.blocked, None, "the gather form must decode");
        assert_eq!(instr.dest.map(|d| (d.bank, d.index)), Some((Bank::Temp, 0)));
        assert!(!instr.half_precision, "this title's gather asks for the F32 result");
    }

    /// The gather sub-forms with no corpus instance, and the gather features whose layout is
    /// not established, stay blocked by name.
    #[test]
    fn group_e0_blocks_the_gather_forms_it_cannot_establish() {
        let base: u64 = 0xe001_c464_e001_0580;
        // sb_mode 1 (a bare gather4) and 2 (the texture-info query).
        let sb = |v: u64| (base & !(0b11 << 37)) | (v << 37);
        assert!(decode(sb(1)).blocked.is_some(), "sb_mode 1 must block");
        assert!(decode(sb(2)).blocked.is_some(), "sb_mode 2 must block");
        // A gather with an explicit LOD, and one with a non-2D coordinate.
        assert!(decode(base | (2 << 40)).blocked.is_some(), "an explicit-LOD gather must block");
        assert!(
            decode((base & !(0b11 << 42)) | (2 << 42)).blocked.is_some(),
            "a 3D gather must block"
        );
        // An F16 result: where the coefficients land beside a half-width gather is not known.
        assert!(
            decode((base & !(0b11 << 46)) | (2 << 46)).blocked.is_some(),
            "an F16-result gather must block"
        );
    }
    /// The group-0x13 IMA8 own-byte form on the one real word: `pa23 = pa23 * pa66 + pa49` per
    /// byte, unpredicated, one iteration, nothing blocked - and a word that sets a term selector
    /// or a complement still blocks rather than being read as the own-byte form.
    #[test]
    fn group_13_ima8_decodes_its_own_byte_form_and_blocks_the_rest() {
        let instr = decode(0x9880_0006_a2ec_4bc2);
        assert_eq!(instr.op, Op::IntMad8 { sat: false });
        assert_eq!(instr.pred, Predicate::Always);
        assert_eq!(instr.blocked, None);
        let dest = instr.dest.expect("a decoded destination");
        assert_eq!((dest.bank, dest.index), (Bank::PrimaryAttr, 23));
        let srcs: Vec<_> = instr.srcs.iter().map(|o| (o.bank, o.index)).collect();
        assert_eq!(srcs, vec![(Bank::PrimaryAttr, 49), (Bank::PrimaryAttr, 23), (Bank::PrimaryAttr, 66)]);
        assert_eq!(repeat_extra_iterations(0x9880_0006_a2ec_4bc2), Some(0));
        // The colour addend selector (53:52), a complement (56) and the negate (35), each alone.
        for bit in [52u32, 56, 35] {
            assert!(decode(0x9880_0006_a2ec_4bc2 | (1u64 << bit)).blocked.is_some(), "bit {bit}");
        }
    }

    /// The group-0x15 IMAD32 layout, checked against the one real word that established it -
    /// instruction #3 of a shipped vertex program, at code byte 0x18.
    ///
    /// The reading is `pa[2] = pa[2] * 48 + sa[24]`, signed, unpredicated, one iteration. What
    /// makes it a decode rather than a plausible story is that it CLOSES: all four reserved-zero
    /// groups read zero, every register number is inside its 7-bit field, the width selector
    /// holds its one defined value, and the arithmetic is the shape a vertex program's
    /// matrix-palette address computation has - an index scaled by a 48-byte stride (three vec4
    /// rows) offset by a uniform base. Nothing in the word is left over.
    #[test]
    fn group_15_imad32_closes_on_the_word_that_established_it() {
        let instr = decode(0xa882_0886_b040_9818);
        assert_eq!(instr.group, 0x15);
        assert_eq!(instr.op, Op::IntMad { signed: true, bits: 32, src0_high: false, src1_high: false });
        assert_eq!(instr.pred, Predicate::Always);
        assert_eq!(instr.blocked, None, "the layout must close with nothing blocked");
        let dest = instr.dest.expect("a decoded destination");
        assert_eq!((dest.bank, dest.index), (Bank::PrimaryAttr, 2));
        assert_eq!((instr.srcs[0].bank, instr.srcs[0].index), (Bank::PrimaryAttr, 2));
        // src1 is an IMMEDIATE literal, not a register: its bank-extension bit is set and its
        // bank selector names the immediate row, so the 7-bit number IS the value.
        assert_eq!((instr.srcs[1].bank, instr.srcs[1].index), (Bank::Immediate, 48));
        assert_eq!((instr.srcs[2].bank, instr.srcs[2].index), (Bank::SecondaryAttr, 24));
        // Scalar: the group carries no write mask, so exactly one channel is written.
        assert_eq!(instr.write_mask, [true, false, false, false]);
        // And the repeat encoding agrees: three bits at 46:44, reading zero here.
        assert_eq!(repeat_extra_iterations(0xa882_0886_b040_9818), Some(0));
    }

    /// IMAD32's src0 field 124 is internal register i0, not `Temp[124]`. The word is a shipped
    /// skinned vertex program's third bone-address computation (`i0 * 48 + sa[20]`), directly
    /// after a 16-bit PACK that writes the third blend index into i0 - the reading under which
    /// def-use closes. Read raw it named a temp nothing writes, and the third bone was bone 0.
    #[test]
    fn group_15_imad32_src0_reserved_range_is_an_internal_register() {
        let instr = decode(0xa882_0882_b11f_1814);
        assert_eq!(instr.group, 0x15);
        assert_eq!(instr.blocked, None);
        assert_eq!((instr.srcs[0].bank, instr.srcs[0].index), (Bank::Internal, 0));
        assert_eq!((instr.srcs[1].bank, instr.srcs[1].index), (Bank::Immediate, 48));
        assert_eq!((instr.srcs[2].bank, instr.srcs[2].index), (Bank::SecondaryAttr, 20));
        let dest = instr.dest.expect("a decoded destination");
        assert_eq!((dest.bank, dest.index), (Bank::PrimaryAttr, 8));
        // The rest of the row is untouched: 123 is still a temp, the PA row has no reserved
        // range, and i1..i3 land on their own scalar bases.
        assert_eq!(r7_src0_temp_or_pa(0, 123), (Bank::Temp, 123));
        assert_eq!(r7_src0_temp_or_pa(1, 124), (Bank::PrimaryAttr, 124));
        assert_eq!(r7_src0_temp_or_pa(0, 127), (Bank::Internal, 12));
    }

    /// A group-0x15 word that sets a bit the layout requires to be zero is a DIFFERENT encoding,
    /// and must hard-fail rather than be decoded through a table that was never fitted to it.
    /// Same for the forms whose fields are established but whose meaning is not - saturation,
    /// a narrower width, and a non-zero repeat.
    #[test]
    fn group_15_imad32_blocks_what_it_cannot_establish() {
        let base: u64 = 0xa882_0886_b040_9818;
        for (name, word) in [
            ("reserved bit 47", base | 1 << 47),
            ("reserved bits 41:40", base | 1 << 40),
            ("reserved bits 37:35", base | 1 << 35),
            ("saturation", base | 1 << 42),
            // A repeat whose `src1` is a REGISTER: the grammar is established only for the
            // inline-immediate form, where no register field sits under src1 to step.
            ("a repeat count over a register src1", (base | 1 << 44) & !(1 << 49)),
        ] {
            assert!(
                decode(word).blocked.is_some(),
                "{name} must block rather than decode through this layout"
            );
        }
        // The width selector: 2 is the established 32-bit value, so clearing it to a 16-bit
        // form must block.
        let narrow = (base & !(0b11 << 38)) | (1 << 38);
        assert!(decode(narrow).blocked.is_some(), "a 16-bit width must block");
        // ...and the INLINE-IMMEDIATE repeat does decode: that is the football title's own
        // three-iteration bone-pointer computation, whose four operand steps its own memory
        // loads establish. `unroll_repeats` is where a state that could separate the slot
        // candidates refuses it.
        let imm_repeat = base | 1 << 44;
        assert_eq!(decode(imm_repeat).blocked, None, "{:?}", decode(imm_repeat).blocked);
    }

    #[test]
    fn decodes_mad_operands_banks_mask() {
        // f16 mad (data_format=1 -> 4 channels): op0 dest r, op1 pa, op2 sa, op3 r.
        let hi = encode(
            G00_HIGH,
            &[("opcode1", 0), ("data_format", 1), ("swz_mask16", 1), ("swz_en", 1),
              ("opt1", 1) /* op1 = pa */, ("opt0", 0) /* dest = r */, ("abs_op2", 1)],
        );
        let lo = encode(
            G00_LOW,
            &[("op0", 2), ("op1", 3), ("op2", 4), ("op3", 5),
              ("opt2", 0b11) /* sa */, ("opt3", 0b00) /* r */],
        );
        let ins = decode(word(hi, lo));
        assert_eq!(ins.op, Op::Mad);
        assert!(ins.half_precision);
        assert_eq!(ins.write_mask, [true, true, true, true]);
        assert_eq!((ins.dest.unwrap().bank, ins.dest.unwrap().index), (Bank::Temp, 4));
        assert_eq!(ins.srcs.len(), 3);
        assert_eq!((ins.srcs[0].bank, ins.srcs[0].index), (Bank::PrimaryAttr, 6)); // op1 pa
        assert_eq!((ins.srcs[1].bank, ins.srcs[1].index), (Bank::SecondaryAttr, 8)); // op2 sa
        assert!(ins.srcs[1].abs);
        assert_eq!((ins.srcs[2].bank, ins.srcs[2].index), (Bank::Temp, 10)); // op3 r
        assert!(ins.is_supported());
    }

    #[test]
    fn mad_f32_writes_two_channels() {
        // f32 mad (data_format=0): full write is 2 channels (swz_mask32=1, swz_en=1).
        let hi = encode(G00_HIGH, &[("opcode1", 0), ("data_format", 0), ("swz_mask32", 1), ("swz_en", 1)]);
        let lo = encode(G00_LOW, &[("op0", 1), ("op1", 1), ("op2", 1), ("op3", 1)]);
        let ins = decode(word(hi, lo));
        assert!(!ins.half_precision);
        assert_eq!(ins.write_mask, [true, true, false, false]);
    }

    #[test]
    fn decodes_18_dot_operands_internal_src_and_swizzle() {
        // 0x18 dot.f32, c3_en=1 (4 channels): op0 dest r (opt0=00) reg 5 -> r10;
        // op1 src pa (opt1=10) reg 3 -> pa6 with explicit RSWZ3 x,y,z,w; op2 internal
        // register i1 (op2i=1) with 4ch swizzle table[0] = xxxx; full write mask.
        let hi = encode(
            G18_DOT_HIGH,
            // `unk7` is the top bit of the repeat field at 47:44 and its "runs once" value is
            // 1 - see `dot_repeat_extra`. Every real DOT in the corpus sets it.
            &[("opcode1", 0x03), ("opcode2", 0), ("c3_en", 1), ("predicate", 0), ("unk7", 1),
              ("swz_mask3", 1), ("swz_mask2", 1), ("swz_mask1", 1), ("swz_en", 1),
              ("opt0", 0b00) /* dest r */],
        );
        let lo = encode(
            G18_DOT_LOW,
            &[("op0", 5), ("opt1", 0b10) /* pa */, ("op1", 3), ("op2i", 1),
              ("op1_swz_c0", 0), ("op1_swz_c1", 1), ("op1_swz_c2", 2), ("op1_swz_c3", 3),
              ("swz_alt_op2", 0), ("op2_swz", 0)],
        );
        let ins = decode(word(hi, lo));
        assert_eq!(ins.group, 0x03);
        assert_eq!(ins.op, Op::Dot { components: 4 });
        assert!(ins.blocked.is_none(), "plain dot must not be blocked: {:?}", ins.blocked);
        let d = ins.dest.unwrap();
        assert_eq!((d.bank, d.index), (Bank::Temp, 10));
        assert_eq!((ins.srcs[0].bank, ins.srcs[0].index), (Bank::PrimaryAttr, 6));
        assert_eq!(ins.srcs[0].swizzle, [0, 1, 2, 3]);
        // op2 = internal i1 -> base lane 4; xxxx swizzle.
        assert_eq!((ins.srcs[1].bank, ins.srcs[1].index), (Bank::Internal, 4));
        assert_eq!(ins.srcs[1].swizzle, [0, 0, 0, 0]);
        assert_eq!(ins.write_mask, [true, true, true, true]);
    }

    /// A DOT whose repeat field says four iterations is a 4x4 matrix transform: the four
    /// executions write four consecutive destination LANES from four consecutive source
    /// VECTORS, with the internal-register operand standing still. This is the real word out
    /// of a retail title's world vertex program - `WorldViewProjection * position` into clip
    /// position - and the whole title renders black if it is emitted once. See
    /// [`dot_repeat_extra`].
    #[test]
    fn a_repeating_dot_walks_lanes_and_vectors() {
        let word = 0x18903081c011a200u64;
        let ins = decode(word);
        assert_eq!(ins.op, Op::Dot { components: 4 });
        assert!(ins.blocked.is_none(), "{:?}", ins.blocked);
        assert_eq!(repeat_extra_iterations(word), Some(3));
        // Single-channel destination mask: the per-iteration step is a channel, so the form
        // is only modelled when exactly one channel is named.
        assert_eq!(ins.write_mask, [true, false, false, false]);
        let d = ins.dest.unwrap();
        assert_eq!((d.bank, d.index), (Bank::Output, 0));
        assert_eq!((ins.srcs[0].bank, ins.srcs[0].index), (Bank::SecondaryAttr, 0));
        assert_eq!((ins.srcs[1].bank, ins.srcs[1].index), (Bank::Internal, 0));
        // dest one lane, op1 one four-component vector, the internal operand still. The first
        // two advances are the DP's OWN - `moe` false - so an SMLSI that programs something
        // other than the default cannot scale either of them; see [`repeat_operands`].
        let ops = repeat_operands(word).expect("dot repeat operands");
        assert_eq!(ops.len(), 3);
        assert_eq!((ops[0].moe, ops[0].stride), (false, 1));
        assert_eq!((ops[1].moe, ops[1].stride), (false, 4));
        assert_eq!((ops[2].slot, ops[2].stride), (3, 0));
    }

    /// A VPCK's destination lane reads the selector SLOT `pack_lane_slots` names: in order for
    /// most conversions, positional for float<->float and for a normalized U8 side. Pinned on
    /// real shipped words whose intent the code around them makes plain.
    #[test]
    fn a_pack_lane_reads_the_selector_slot_its_formats_name() {
        let lanes = |w: u64| {
            let i = decode(w);
            let s = i.srcs[0].swizzle;
            (0..4).filter(|&c| i.write_mask[c]).map(|c| s[c]).collect::<Vec<u8>>()
        };
        // F16 -> S8, normalized: a G-buffer normal's x,y then its z and a gloss term - IN ORDER.
        assert_eq!(lanes(0x40810a4ea0250100), vec![0, 1]);
        assert_eq!(lanes(0x40810a72a0270102), vec![2, 3], "z,w <- src.z,w, not src.x twice");
        // F16 -> U8, normalized: a vertex colour's ALPHA into the alpha lane - POSITIONAL.
        assert_eq!(lanes(0x40810a22a01c0000), vec![3], "w <- src.w, not src.x");
        // F32 -> S16, plain: a lone .y after an .x of another value - IN ORDER.
        assert_eq!(lanes(0x40c10d0aa0a00101), vec![1], "y <- src.y");
        // F32 -> U16, plain, x only.
        assert_eq!(lanes(0x40c10cc6a0a00300), vec![0]);
        // Float -> float stays positional: `[...w] <- .[0,0,0,3]`.
        assert_eq!(pack_lane_slots(5, 6, false, [false, false, false, true]), [None, None, None, Some(3)]);
        // A U8 side, unscaled, all four lanes: the one CYCLING case.
        assert_eq!(pack_lane_slots(6, 0, false, [true; 4]), [Some(0), Some(1), Some(0), Some(1)]);
    }

    /// Bit 47 rides ALONGSIDE the count, and the one value no corpus contains still blocks.
    #[test]
    fn a_dot_repeat_field_reads_the_count_from_bits_46_44() {
        // The real three-iteration transform, with bit 47 set on top: still three.
        let word = 0x18903081c011a200u64;
        assert_eq!(repeat_extra_iterations(word), Some(3));
        assert_eq!(repeat_extra_iterations(word | (1 << 47)), Some(3));
        assert!(decode(word | (1 << 47)).blocked.is_none());
        // `0x8` is bit 47 with a zero count - by far the commonest word in every corpus.
        assert_eq!(repeat_extra_iterations(0x188188820011a23cu64), Some(0));
        // `0x9` is bit 47 with a count of one. Two real instructions of one title carry it,
        // and their destinations close only under this reading - see `dot_repeat_extra`.
        assert_eq!(repeat_extra_iterations(0x188198820151a212u64), Some(1));
        assert!(decode(0x188198820151a212u64).blocked.is_none());
        // A ZERO field is the one value the rule would cover that no corpus contains.
        let zero_field = 0x18903081c011a200u64 & !(0xfu64 << 44);
        assert_eq!(repeat_extra_iterations(zero_field), None);
        assert!(decode(zero_field).blocked.is_some());
    }

    #[test]
    fn dot_18_three_channel_and_reserved_internal_src() {
        // c3_en=0 -> 3 channels, op2 swizzle from the 3ch table[4] = xyz.
        let hi = encode(G18_DOT_HIGH, &[("opcode1", 0x03), ("opcode2", 0), ("c3_en", 0), ("unk7", 1)]);
        let lo = encode(
            G18_DOT_LOW,
            &[("op0", 1), ("opt1", 0b00) /* r */, ("op1", 60) /* reserved -> i0 */,
              ("op2i", 2), ("swz_alt_op2", 1), ("op2_swz", 0) /* idx 4 -> xyz */],
        );
        let ins = decode(word(hi, lo));
        assert_eq!(ins.op, Op::Dot { components: 3 });
        // op1 field 60 in the r bank is the reserved i0 encoding.
        assert_eq!((ins.srcs[0].bank, ins.srcs[0].index), (Bank::Internal, 0));
        // op2 = i2 -> base 8; 3ch table swz_alt=1,op2_swz=0 -> index 4 = xyz.
        assert_eq!((ins.srcs[1].bank, ins.srcs[1].index), (Bank::Internal, 8));
        assert_eq!(&ins.srcs[1].swizzle[..3], &[0, 1, 2]);
    }

    #[test]
    fn decodes_18_mad_operands_two_internal_srcs() {
        // 0x18 mad.f32 (opcode2=1): op0 dest r reg 4 -> r8; op1 pa reg 3 -> pa6 (xxxx);
        // op2 = internal i1; op3 = internal i2; full write mask.
        let hi = encode(
            G18_MAD_HIGH,
            &[("opcode1", 0x03), ("opcode2", 1), ("opt0", 0b00) /* dest r */,
              ("swz_mask3", 1), ("swz_mask2", 1), ("swz_mask1", 1), ("swz_en", 1),
              ("neg_op1", 1)],
        );
        let lo = encode(
            G18_MAD_LOW,
            &[("op0", 4), ("opt1", 0b10) /* pa */, ("op1", 3), ("op2i", 1), ("op3i", 2)],
        );
        let ins = decode(word(hi, lo));
        assert_eq!(ins.op, Op::Mad);
        assert!(ins.blocked.is_none(), "plain 0x18 mad must not be blocked: {:?}", ins.blocked);
        assert!(ins.is_supported());
        assert_eq!((ins.dest.unwrap().bank, ins.dest.unwrap().index), (Bank::Temp, 8));
        assert_eq!((ins.srcs[0].bank, ins.srcs[0].index), (Bank::PrimaryAttr, 6));
        assert!(ins.srcs[0].neg);
        assert_eq!((ins.srcs[1].bank, ins.srcs[1].index), (Bank::Internal, 4)); // i1
        assert_eq!((ins.srcs[2].bank, ins.srcs[2].index), (Bank::Internal, 8)); // i2
        assert_eq!(ins.write_mask, [true, true, true, true]);
    }

    #[test]
    fn mad_18_blocks_on_strange_dest_and_swizzles_through_the_vec4_table() {
        // op0_strange set -> blocked (undocumented dest adjustment).
        let hi = encode(G18_MAD_HIGH, &[("opcode1", 0x03), ("opcode2", 1), ("op0_strange0", 1)]);
        assert!(decode(word(hi, 0)).blocked.is_some());
        // The MAD indexes the VEC4 half of the vec34 scheme, not the vec3 half. Index 4 is
        // the one that matters most - it is the plain `xyzw` an object-to-clip transform uses,
        // and reading it through the vec3 table gives `xyzx`, which drops the y and z rows'
        // contribution to clip w and collapses the mesh.
        let hi4 = encode(G18_MAD_HIGH, &[("opcode1", 0x03), ("opcode2", 1)]);
        let lo4 = encode(G18_MAD_LOW, &[("swz_alt_op1", 0b001), ("op1_swz", 0)]);
        let ins = decode(word(hi4, lo4));
        assert_eq!(ins.op, Op::Mad);
        assert_eq!(ins.srcs[0].swizzle, [0, 1, 2, 3], "index 4 is xyzw in the vec4 table");
        // Index 24, the vec3 table's undocumented `h` entry, is an ordinary lane pattern here,
        // so a mad that lands on it decodes rather than blocking.
        // Index 23 stays the constant `111` of the extended half - the translation column of
        // every object-to-clip transform multiplies by it.
        let lo23 = encode(G18_MAD_LOW, &[("swz_alt_op1", 0b101), ("op1_swz", 0b11)]);
        assert_eq!(decode(word(hi4, lo23)).srcs[0].swizzle, [5, 5, 5, 0]);
        // Index 24 is `hhhx`, and `h` is the HALF constant (selector 7) - see
        // `SWZ_HALF_READING`. It used to block, which refused every program that reached it.
        let lo24 = encode(G18_MAD_LOW, &[("swz_alt_op1", 0b110), ("op1_swz", 0)]);
        let h = decode(word(hi4, lo24));
        assert!(h.blocked.is_none(), "the `h` swizzle is 0.5, not a gap: {:?}", h.blocked);
        assert_eq!(h.srcs[0].swizzle, [7, 7, 7, 0], "hhhx is (0.5, 0.5, 0.5, x)");
    }

    #[test]
    fn alu_op2_constant_mode_decodes_and_is_emittable() {
        // 0x08 mul with alt_opt2=1, opt2=01 -> op2 is a CNST6 constant (index from op2
        // field). op2 field = 2 -> CNST6[2] = 1.0. Must not block; must be emittable.
        let hi = encode(G08_HIGH, &[("opcode1", 0x01), ("alt_opt2", 1)]);
        let lo = encode(G08_LOW, &[("opcode2", 0), ("op2", 2), ("opt2", 0b01) /* const mode */]);
        let ins = decode(word(hi, lo));
        assert_eq!(ins.op, Op::Mul);
        assert_eq!(ins.srcs[1].bank, Bank::Constant);
        assert_eq!(ins.srcs[1].index, 2);
        assert!(ins.blocked.is_none(), "constant mode should not block: {:?}", ins.blocked);
        assert!(ins.is_supported());
    }

    /// `alt_opt2 = 1` with `opt2 = 00` is INDEXED1 - a register-indirect read through `idx[0]`,
    /// the R6 number doubled and no swizzle, exactly as every other group reads that row. It
    /// used to be refused as "index/immediate mode" not resolvable; a football title emits one
    /// two instructions after the `LoadIndex` that sets the register, with a group-0x38 move
    /// reading the SAME operand directly after it - see [`exotic_source`].
    #[test]
    fn alu_op2_index_mode_resolves_through_the_index_register() {
        let hi = encode(G08_HIGH, &[("opcode1", 0x01), ("alt_opt2", 1)]);
        let lo = encode(G08_LOW, &[("opcode2", 0), ("op2", 55), ("opt2", 0b00)]);
        let ins = decode(word(hi, lo));
        assert_eq!(ins.blocked, None, "indexed1 resolves: {:?}", ins.blocked);
        assert_eq!(ins.srcs[1].bank, Bank::Indexed);
        assert_eq!(ins.srcs[1].index, 110, "the R6 field doubled");
        assert_eq!(ins.srcs[1].swizzle, [0, 1, 2, 3], "an indexed source carries no swizzle");
    }

    /// Build a 64-bit word by OR-ing `(value, msb, lsb)` fields at absolute bit positions -
    /// the encoding the 0x30+ decoders read (mirrors [`bits`]).
    fn word_bits(fields: &[(u64, u32, u32)]) -> u64 {
        let mut w = 0u64;
        for &(v, msb, lsb) in fields {
            let width = msb - lsb + 1;
            let mask = if width == 64 { u64::MAX } else { (1u64 << width) - 1 };
            w |= (v & mask) << lsb;
        }
        w
    }

    #[test]
    fn decodes_30_transcendental_and_emits() {
        // 0x30 rsq (op2=1): dest pa (sel=10) field 3 -> pa6; src pa (sel=10) field 5 -> pa10.
        // Group 0x30's fields are double-register (unlike 0x40's and 0x50's, which sit at the
        // same bit positions but are direct). src_comp=x, abs modifier; full write mask.
        let w = word_bits(&[
            (0x06, 63, 59), // opcode1
            (1, 42, 41),    // op2 = rsq
            (0b10, 33, 32), // dest bank = pa
            (3, 27, 21),    // dest_n
            (0b10, 31, 30), // src1 bank = pa
            (5, 13, 7),     // src1_n
            (0b10, 38, 37), // src1_mod = absolute
            (0, 36, 35),    // src_comp = x
            (0b1111, 3, 0), // write mask = xyzw
        ]);
        let ins = decode(w);
        assert_eq!(ins.op, Op::Rsq);
        assert_eq!(ins.group, 0x06);
        assert_eq!((ins.dest.unwrap().bank, ins.dest.unwrap().index), (Bank::PrimaryAttr, 6));
        assert_eq!((ins.srcs[0].bank, ins.srcs[0].index), (Bank::PrimaryAttr, 10));
        assert_eq!(ins.srcs[0].swizzle, [0, 0, 0, 0]); // component x broadcast
        assert!(ins.srcs[0].abs);
        assert_eq!(ins.write_mask, [true, true, true, true]);
        assert!(ins.blocked.is_none() && ins.is_supported(), "plain 0x30 must emit: {:?}", ins.blocked);
    }

    /// Group 0x30 reads the full 3-bit ExtPredicate: 1..4 select p0..p3, 5/6 are the negated
    /// p0/p1, and only 7 (PN, whose meaning depends on repeat state) is unresolvable and
    /// blocks. The two tables differ at 4..6, so a group reading the wrong one silently
    /// INVERTS a condition - which is why the resolution is per group and pinned here.
    #[test]
    fn decode_30_resolves_ext_predicate_and_blocks_only_pn() {
        let at = |v: u64| decode(word_bits(&[(0x06, 63, 59), (v, 58, 56)]));
        assert_eq!(at(0).pred, Predicate::Always);
        assert_eq!(at(1).pred, Predicate::IfP(0));
        assert_eq!(at(4).pred, Predicate::IfP(3));
        assert_eq!(at(5).pred, Predicate::IfNotP(0));
        assert_eq!(at(6).pred, Predicate::IfNotP(1));
        for v in 0..=6 {
            assert!(at(v).blocked.is_none(), "ExtPredicate {v} must not block");
        }
        assert!(at(7).blocked.is_some_and(|b| b.contains("PN")));
        // C10 source type (src_type=2) -> blocked (unchanged).
        let c10 = word_bits(&[(0x06, 63, 59), (2, 40, 39)]);
        assert!(decode(c10).blocked.is_some());
    }

    /// The vector-ALU groups read ExtVecPredicate, where 4/5/6 are NEGATED p0/p1/p2 and there
    /// is no p3 - the exact opposite reading of 4 from [`ext_predicate`].
    #[test]
    fn vector_alu_groups_read_the_vector_predicate_table() {
        let at = |v: u64| decode(word_bits(&[(0x03, 63, 59), (v, 58, 56)]));
        assert_eq!(at(3).pred, Predicate::IfP(2));
        assert_eq!(at(4).pred, Predicate::IfNotP(0), "vector table: 4 is NEGP0, not P3");
        assert_eq!(at(6).pred, Predicate::IfNotP(2));
        assert!(at(7).blocked.is_some_and(|b| b.contains("PN")));
    }

    #[test]
    fn decodes_38_mov_and_emits() {
        // 0x38 VMOV (move_type=0, F32 data type=5): dest output (sel=1) reg 4 -> o8; src1 sa
        // (sel=11) reg 6 -> sa12, src0_swiz=4 (XYZW); full write mask. Fully emittable.
        let w = word_bits(&[
            (0x07, 63, 59), // opcode1
            (0, 47, 46),    // move_type = VMOV (unconditional)
            (5, 42, 40),    // data type = F32
            (1, 33, 32),    // dest bank = output
            (4, 23, 18),    // dest_n
            (0b11, 31, 30), // src1 bank = sa
            (6, 11, 6),     // src1_n
            (4, 38, 35),    // src0_swiz index 4 = XYZW
            (0b1111, 27, 24), // write mask
        ]);
        let ins = decode(w);
        assert_eq!(ins.op, Op::Mov);
        assert_eq!((ins.dest.unwrap().bank, ins.dest.unwrap().index), (Bank::Output, 8));
        assert_eq!((ins.srcs[0].bank, ins.srcs[0].index), (Bank::SecondaryAttr, 12));
        assert_eq!(ins.srcs[0].swizzle, [0, 1, 2, 3]);
        assert_eq!(ins.write_mask, [true, true, true, true]);
        assert!(ins.blocked.is_none() && ins.is_supported(), "plain 0x38 mov must emit: {:?}", ins.blocked);
    }

    #[test]
    fn decode_38_conditional_move_and_integer() {
        // Float conditional move (move_type=1, F32) now emits a Cmov (not blocked).
        let cmov = word_bits(&[(0x07, 63, 59), (1, 47, 46), (5, 42, 40)]);
        let ci = decode(cmov);
        assert!(matches!(ci.op, Op::Cmov { .. }), "float VMOVC classifies as Cmov");
        assert!(ci.blocked.is_none() && ci.is_supported(), "plain float VMOVC must emit");
        // VMOVCU8 (move_type=2) is the byte-wise select - see the test below for the word
        // that establishes it.
        let cu8 = word_bits(&[(0x07, 63, 59), (2, 47, 46), (5, 42, 40)]);
        assert!(matches!(decode(cu8).op, Op::CmovU8 { .. }));
        // Integer data type (INT32=2) -> blocked (scalar-lane file holds floats).
        let int_mov = word_bits(&[(0x07, 63, 59), (0, 47, 46), (2, 42, 40)]);
        assert!(decode(int_mov).blocked.is_some());
    }

    #[test]
    fn flow_prologue_phas_decodes_to_nop() {
        // The universal shader prologue word is a PHAS (phase declaration): a no-op for
        // codegen, so it must not block whole-shader emit.
        let ins = decode(0xfa44070000000000);
        assert_eq!(ins.group, 0x1f);
        assert_eq!(ins.op, Op::Nop);
        assert!(ins.blocked.is_none(), "PHAS prologue must be a no-op, not blocked");
        assert!(ins.is_supported());
    }

    #[test]
    fn flow_state_and_branch_ops_block_named() {
        // SMLSI (op2=010, opcat=01) sets repeat state -> must block (not silently no-op).
        let smlsi = word_bits(&[(0x1f, 63, 59), (0b010, 58, 56), (0b01, 53, 52)]);
        let ins = decode(smlsi);
        assert!(ins.blocked.is_some() && ins.blocked.unwrap().contains("SMLSI"));
        // A branch-with-link (save_link, bit 41) is a CALL: its matching return is not
        // modelled, so it blocks naming itself rather than translating as a plain skip.
        let call = word_bits(&[
            (0x1f, 63, 59),
            (0b001, 58, 56),
            (0, 54, 54),
            (0b00, 53, 52),
            (1, 41, 41),
            (4, 19, 0),
        ]);
        let ins = decode(call);
        assert!(ins.blocked.is_some_and(|r| r.contains("save_link")), "{:?}", ins.blocked);
    }

    #[test]
    fn zero_offset_unconditional_branch_is_nop() {
        // The exact word every captured vertex program emits at instruction #1: an
        // unconditional (pred=0), zero-displacement branch, right after PHAS. It cannot move
        // the PC across any instruction, so it decodes to a structural no-op (unblocked).
        let ins = decode(0xf800094000000000);
        assert_eq!(ins.op, Op::Nop);
        assert!(ins.blocked.is_none(), "zero-offset unconditional branch must not block");

        // A branch with a NONZERO displacement is genuine control flow: it decodes to a
        // BRANCH carrying its instruction-word delta, and the emitter's structuring pass
        // decides whether that delta is expressible.
        let taken = word_bits(&[(0x1f, 63, 59), (0, 58, 56), (0, 54, 54), (0b00, 53, 52), (5, 19, 0)]);
        let ti = decode(taken);
        assert_eq!(ti.op, Op::Branch { rel: 5 });
        assert_eq!(ti.pred, Predicate::Always);
        assert!(ti.blocked.is_none(), "a plain forward branch must not block: {:?}", ti.blocked);
        // A CONDITIONAL zero-offset branch stays blocked: its target is the branch itself.
        let cond = word_bits(&[(0x1f, 63, 59), (0b001, 58, 56), (0, 54, 54), (0b00, 53, 52)]);
        assert!(decode(cond).blocked.is_some(), "conditional zero-offset branch must block");
    }

    /// The offset is signed ONLY when `br_type` (bit 38) is set AND the field's own sign bit
    /// (bit 19) is set (spec F8.2). Both halves matter: without br_type a large offset is a
    /// legitimate long forward jump, and reading it as negative would turn a forward skip into
    /// a backward loop.
    #[test]
    fn branch_offset_is_signed_only_with_br_type_and_sign_bit() {
        let neg = word_bits(&[
            (0x1f, 63, 59), (0b101, 58, 56), (0, 54, 54), (0b00, 53, 52), (1, 38, 38),
            ((1 << 20) - 6, 19, 0),
        ]);
        let ins = decode(neg);
        assert_eq!(ins.op, Op::Branch { rel: -6 });
        assert_eq!(ins.pred, Predicate::IfNotP(0));
        // Same bit pattern in the offset, br_type CLEAR: a raw non-negative long jump.
        let far = word_bits(&[
            (0x1f, 63, 59), (0b101, 58, 56), (0, 54, 54), (0b00, 53, 52),
            ((1 << 20) - 6, 19, 0),
        ]);
        assert_eq!(decode(far).op, Op::Branch { rel: (1 << 20) - 6 });
    }

    /// The two branch words a retail title's menu shaders actually encode, decoded end to end:
    /// a fragment `if p0` skipping 3 words and a vertex `if !p0` skipping 7. Both carry
    /// br_type, a zero `br_op` and no link, so both are plain forward conditional skips.
    #[test]
    fn corpus_branch_words_decode_as_forward_conditional_skips() {
        let frag = decode(0xf900004000000003);
        assert_eq!(frag.op, Op::Branch { rel: 3 });
        assert_eq!(frag.pred, Predicate::IfP(0));
        assert!(frag.blocked.is_none());
        let vert = decode(0xfd00004000000007);
        assert_eq!(vert.op, Op::Branch { rel: 7 });
        assert_eq!(vert.pred, Predicate::IfNotP(0));
        assert!(vert.blocked.is_none());
        // The universal prologue word carries br_op = 2, not 0, and no displacement: still a
        // structural no-op, and specifically NOT reclassified as a branch by this work.
        assert_eq!(decode(0xf800094000000000).op, Op::Nop);
    }

    #[test]
    fn tex_decodes_sampler_coord_and_dest() {
        // 0xE0 tex: 2D (dim field 1), implicit LOD, normal sample. coord src0 = pa
        // (sel=1,ext=0) reg 4 -> pa8; sampler src1 = 5; dest_use_pa=0 -> temp `dest_n` 3 -> r3.
        //
        // The DESTINATION is direct at either precision - it is not double-register scaled the
        // way an ALU operand is (see `decode_grp_tex`, and the corpus closure test that settles
        // it). This assertion said r6 while that was decoded as `2*dest_n`.
        let w = word_bits(&[
            (0x1c, 63, 59), // opcode1 (tex)
            (1, 43, 42),    // dim = 2D
            (0, 41, 40),    // implicit LOD
            (0, 38, 37),    // normal sample
            (0, 50, 50),    // src0 ext = 0
            (1, 34, 34),    // src0 bank sel = 1 -> pa
            (4, 20, 14),    // src0_n (coord)
            (5, 13, 7),     // src1_n (sampler unit)
            (0, 39, 39),    // dest_use_pa = 0 -> temp
            (3, 27, 21),    // dest_n
        ]);
        let ins = decode(w);
        assert_eq!(ins.group, 0x1c);
        assert_eq!(ins.op, Op::Tex { unit: 5, coords: 2, coord_half: false, lod: TexLod::Implicit });
        assert_eq!((ins.srcs[0].bank, ins.srcs[0].index), (Bank::PrimaryAttr, 8));
        assert_eq!((ins.dest.unwrap().bank, ins.dest.unwrap().index), (Bank::Temp, 3));
        assert!(ins.blocked.is_none() && ins.is_supported(), "plain 2D tex must emit: {:?}", ins.blocked);
    }

    /// A 32-bit mad that writes lane 2 reads lane 2 through the F16 four-lane pattern. The real
    /// word is an action title's foliage wind (`frc(p + 0.5) * 2 - 1` over xyz): op1 entry 4 (`xy` in
    /// the two-lane table) must read `z`, and op3 entry 1 (`yy`, the -1) must read `y`. Padded
    /// with `x`, lane 2 computed `2 * frc.x + 3` and flung the leaves off every plant.
    #[test]
    fn an_f32_mad_reads_lane_two_through_the_four_lane_pattern() {
        let ins = decode(0x00a22b807f03c119);
        assert_eq!(ins.op, Op::Mad);
        assert!(!ins.half_precision);
        assert_eq!(ins.write_mask, [true, true, true, false]);
        assert_eq!(&ins.srcs[0].swizzle[..3], &[0, 1, 2], "op1 entry 4 is xyzw");
        assert_eq!((ins.srcs[2].bank, ins.srcs[2].index), (Bank::SecondaryAttr, 50));
        assert_eq!(&ins.srcs[2].swizzle[..3], &[1, 1, 1], "op3 entry 1 is yyyy");
    }

    #[test]
    fn pack_float_to_float_is_swizzled_copy() {
        // VPCK F16<-F32 (dest_fmt=5, src_fmt=6): dest is R7 (direct) temp reg 3 -> r3; src1 is
        // R6 (double-register, bit 7 holds the F32 comp0 selector) pa field 2 -> pa4;
        // component selectors -> swizzle; full mask. Emits as a value-preserving copy.
        let w = word_bits(&[
            (0x08, 63, 59), // opcode1 (pack)
            (6, 43, 41),    // src_fmt = F32
            (5, 40, 38),    // dest_fmt = F16
            (0, 33, 32),    // dest bank = temp
            (3, 27, 21),    // dest_n
            (0b10, 31, 30), // src1 bank = pa
            (2, 13, 8),     // src1_n
            (0b1111, 37, 34), // dest mask
            // comp selectors: c0=0(x), c1=1(y), c2=2(z), c3=3(w)
            (1, 17, 16),    // comp_sel_1 = y
            (2, 15, 14),    // comp_sel_2 = z
            (3, 20, 19),    // comp_sel_3 = w
        ]);
        let ins = decode(w);
        assert_eq!(ins.op, Op::Pack { src_half: false });
        assert_eq!((ins.dest.unwrap().bank, ins.dest.unwrap().index), (Bank::Temp, 3));
        assert_eq!((ins.srcs[0].bank, ins.srcs[0].index), (Bank::PrimaryAttr, 4));
        assert_eq!(ins.srcs[0].swizzle, [0, 1, 2, 3]);
        assert!(ins.blocked.is_none() && ins.is_supported(), "float<->float pack must emit: {:?}", ins.blocked);
        // The two formats are INDEPENDENT fields: this one reads F32 and writes F16, so the
        // source must be read as whole registers and the destination written as packed halves.
        assert!(!ins.source_half_precision(), "src_fmt=F32 reads whole registers");
        assert!(ins.half_precision, "dest_fmt=F16 writes packed halves");
    }

    #[test]
    fn pack_with_a_32bit_source_reads_components_2_and_3_from_src2() {
        // Two REAL words from a baseball title's crowd-atlas vertex program (`vert_842ef018`),
        // both `Pack` with an F32 source, dest o[24]/o[26], two-channel masks.
        //
        // `0x40800d8da302090c`: `o[24].xy <- pa[18].[0,2]` with `src2_n` naming `pa[12]`. A
        // six-bit source field in double-register mode is a PAIR, so component 2 of the
        // source vector is `src2.x` = pa[12], NOT pa[20] - which is past the program's
        // 20-register attribute bank and was the "reads PA [20] which no attribute declares"
        // census row for this program and three siblings. The IR carries the second source
        // as a second operand with the same swizzle; `unroll_repeats` splits it per channel.
        let ins = decode(0x40800d8da302090c);
        assert_eq!(ins.op, Op::Pack { src_half: false });
        assert_eq!((ins.dest.unwrap().bank, ins.dest.unwrap().index), (Bank::Output, 24));
        assert_eq!(ins.srcs.len(), 2, "components 2..3 come from src2: {:?}", ins.srcs);
        assert_eq!((ins.srcs[0].bank, ins.srcs[0].index), (Bank::PrimaryAttr, 18));
        assert_eq!((ins.srcs[1].bank, ins.srcs[1].index), (Bank::PrimaryAttr, 12));
        assert_eq!(ins.srcs[0].swizzle, ins.srcs[1].swizzle);
        assert_eq!(&ins.srcs[0].swizzle[..2], &[0, 2]);

        // `0x40c00d8da342060f`: `o[26].xy <- pa[12].[1,2]` with `src2 = src1 + 1` (the next
        // pair, pa[14]) - the plain contiguous vec4 the compiler emits for every ordinary
        // pack. It stays ONE source: `(src1.x, src1.y, src2.x, src2.y)` is then exactly
        // `pa[12..16]`, and a second operand would only cost the pipeline a split.
        let ins = decode(0x40c00d8da342060f);
        assert_eq!(ins.op, Op::Pack { src_half: false });
        assert_eq!((ins.dest.unwrap().bank, ins.dest.unwrap().index), (Bank::Output, 26));
        assert_eq!(ins.srcs.len(), 1, "a contiguous pair is one source: {:?}", ins.srcs);
        assert_eq!((ins.srcs[0].bank, ins.srcs[0].index), (Bank::PrimaryAttr, 12));
        assert_eq!(&ins.srcs[0].swizzle[..2], &[1, 2]);
    }

    #[test]
    fn pack_f32_from_f16_reads_its_source_as_halves_not_whole_registers() {
        // The mirror case (VPCK F32<-F16, dest_fmt=6 src_fmt=5) is the one the terrain vertex
        // program uses to widen its computed fog term into an F32 output lane. Reading that
        // source at F32 would take a register holding two F16 halves and interpret the pair as
        // one 32-bit float - a denormal, not the value - so the source width must come from
        // `src_fmt` alone. Note src_fmt is NOT F32 here, so comp0's high selector bit is taken
        // from bit 1 rather than bit 7 (spec B.2 operand layout).
        let w = word_bits(&[
            (0x08, 63, 59),   // opcode1 (pack)
            (5, 43, 41),      // src_fmt = F16
            (6, 40, 38),      // dest_fmt = F32
            (0, 33, 32),      // dest bank = temp
            (3, 27, 21),      // dest_n -> r3
            (0b10, 31, 30),   // src1 bank = pa
            (0, 13, 8),       // src1_n
            (0b0001, 37, 34), // dest mask = x only
        ]);
        let ins = decode(w);
        assert_eq!(ins.op, Op::Pack { src_half: true });
        assert!(ins.source_half_precision(), "src_fmt=F16 reads packed halves");
        assert!(!ins.half_precision, "dest_fmt=F32 writes whole registers");
        let body = crate::wgsl::emit_body(&crate::ir::Shader {
            kind: crate::container::ProgramKind::Vertex,
            instrs: vec![ins],
        })
        .expect("float<->float pack emits");
        assert!(body.contains("unpack2x16float(pa[0])[0]"), "{body}");
        assert!(body.contains("r[3] = bitcast<u32>("), "{body}");
    }

    /// A float->integer VPCK is a TRUNCATING cast when `scale` is clear and a NORMALIZE when it
    /// is set, and the two differ by a factor of the format's range - so they decode to
    /// DIFFERENT operations. The unscaled form is what a shader computing an array INDEX in
    /// float emits before indexing with it; the scaled U8 form is a fragment epilogue writing
    /// an 8-bit surface, and it is emittable because `Prec::Fx8` already carries the packed
    /// representation. The scaled forms of the OTHER widths are the truncating cast's own store
    /// (a byte or a half of the register) with the value scaled first - `PackToInt { norm }`.
    #[test]
    fn pack_float_to_int_converts_unscaled_and_normalizes() {
        // VPCK U8<-F32 (src_fmt=6, dest_fmt=0), scale (bit 18) clear: a truncating cast.
        let w = word_bits(&[(0x08, 63, 59), (6, 43, 41), (0, 40, 38)]);
        let ins = decode(w);
        assert_eq!(ins.op, Op::PackToInt { bits: 8, signed: false, src_half: false, norm: false });
        assert!(ins.blocked.is_none(), "unscaled float->int converts: {:?}", ins.blocked);
        // The same word with `scale` set is the NORMALIZED conversion - a different number by a
        // factor of 255, and a different operation.
        let scaled = word_bits(&[(0x08, 63, 59), (6, 43, 41), (0, 40, 38), (1, 18, 18)]);
        let ins = decode(scaled);
        assert_eq!(ins.op, Op::PackUnorm8 { to_unorm8: true, float_half: false });
        assert!(ins.blocked.is_none(), "normalized U8 converts: {:?}", ins.blocked);
        // ...and the other direction, U8 -> float, is the same conversion run backwards.
        let back = word_bits(&[(0x08, 63, 59), (0, 43, 41), (5, 40, 38), (1, 18, 18)]);
        assert_eq!(decode(back).op, Op::PackUnorm8 { to_unorm8: false, float_half: true });
        // A normalized S16 is the S16 cast's half-register store with the value scaled first.
        let s16_norm = word_bits(&[(0x08, 63, 59), (6, 43, 41), (4, 40, 38), (1, 18, 18)]);
        let ins = decode(s16_norm);
        assert_eq!(ins.op, Op::PackToInt { bits: 16, signed: true, src_half: false, norm: true });
        assert!(ins.blocked.is_none(), "normalized S16 converts: {:?}", ins.blocked);
        // The retail word itself: F16 -> S8 normalized, two channels (a packed normal).
        let s8 = decode(0x4081_0a4e_a025_0100);
        assert_eq!(s8.op, Op::PackToInt { bits: 8, signed: true, src_half: true, norm: true });
        assert!(s8.blocked.is_none(), "F16 -> snorm8 converts: {:?}", s8.blocked);
        // ...and its inverse, the retail vertex word unpacking an S8 normal to F32.
        let unpack = decode(0x40c1_0385_a004_0200);
        assert_eq!(unpack.op, Op::PackFromInt { bits: 8, signed: true, norm: true });
        assert!(unpack.blocked.is_none(), "snorm8 -> F32 converts: {:?}", unpack.blocked);
        // S16 and U16 normalized to float are the same rule at their widths.
        let s16_unpack = word_bits(&[(0x08, 63, 59), (4, 43, 41), (6, 40, 38), (1, 18, 18)]);
        assert_eq!(decode(s16_unpack).op, Op::PackFromInt { bits: 16, signed: true, norm: true });
        // S16<-F32 is the width the one shader that needs this uses, and it is SIGNED.
        let s16 = word_bits(&[(0x08, 63, 59), (6, 43, 41), (4, 40, 38)]);
        assert_eq!(decode(s16).op, Op::PackToInt { bits: 16, signed: true, src_half: false, norm: false });
        // C10 (7) on the destination is a packed representation this model does not carry.
        let c10 = word_bits(&[(0x08, 63, 59), (6, 43, 41), (7, 40, 38)]);
        assert!(decode(c10).blocked.is_some(), "C10 destination must stay blocked");
    }

    /// A C10 SOURCE widened to F32 with `scale` set, on the retail words of a shooter's world
    /// vertex programs: all three components come off ONE register (see `Op::PackFromC10`).
    #[test]
    fn c10_to_float_reads_three_fields_of_one_register() {
        // `pack i0.xyz <- pa4.[0,1,2]` - the normal, declared `Attribute/C10` at pa4.
        let n = decode(0x40c1_0f9c_af85_8200);
        assert_eq!(n.op, Op::PackFromC10);
        assert!(n.blocked.is_none(), "C10 -> F32 converts: {:?}", n.blocked);
        let s = &n.srcs[0];
        assert_eq!((s.bank, s.index), (Bank::PrimaryAttr, 4));
        assert_eq!(n.write_mask, [true, true, true, false]);
        assert_eq!(&s.swizzle[..3], &[0, 1, 2]);
        // `o6.x <- pa6.[2]` - comp0's high selector bit is bit 1 for this format.
        let z = decode(0x40c1_0f85_a0c4_0302);
        assert!(z.blocked.is_none(), "{:?}", z.blocked);
        assert_eq!((z.srcs[0].index, z.srcs[0].swizzle[0]), (6, 2));
        // `scale` clear is not established, and neither is component 3.
        let raw = word_bits(&[(0x08, 63, 59), (7, 43, 41), (6, 40, 38), (0xf, 37, 34)]);
        assert!(decode(raw).blocked.is_some(), "C10 with scale clear stays blocked");
        let w = word_bits(&[(0x08, 63, 59), (7, 43, 41), (6, 40, 38), (0xf, 37, 34), (1, 18, 18), (3, 20, 19)]);
        assert!(decode(w).blocked.is_some(), "a C10 fourth component stays blocked");
    }

    /// Group 0x80 SOP2 in the fragment-epilogue form, on the two words a title's five
    /// fragment programs actually carry, and the refusal that keeps every other form out.
    ///
    /// The words are captured, not constructed: both end a program whose previous
    /// instruction is `pack.unorm8 pa[0] <- pa[0]`, and this decode has to name `pa[0]` as the
    /// source and the OUTPUT bank as the destination for that chain to close. See
    /// [`decode_grp_sop2`].
    #[test]
    fn sop2_decodes_the_fragment_epilogue_and_refuses_every_other_form() {
        // The third word is a SECOND title's, and it is here because that program's own chain
        // settles it: two instructions, `Nop` then this, a PDS-prefetched sample in `pa[0]`,
        // and NOTHING that writes `o[0]` - so the term SOP2M's reading puts over `src2 = o[0]`
        // stands over a register the program cannot have written. It differs from the first
        // word at 42:41 alone, which is why that field is the one this decode widened.
        for word in [0x8090_80d9_9000_0000u64, 0x8090_80c1_9000_0000, 0x8090_82dd_9000_0000] {
            let ins = decode(word);
            assert_eq!(ins.op, Op::CopyFx8, "{word:#x}");
            assert!(ins.blocked.is_none(), "{word:#x}: {:?}", ins.blocked);
            assert_eq!(ins.write_mask, [true; 4], "no write mask field: all four bytes");
            let src = ins.srcs.first().expect("one source");
            assert_eq!((src.bank, src.index), (Bank::PrimaryAttr, 0), "src is what the pack wrote");
            let dest = ins.dest.as_ref().expect("a destination");
            assert_eq!((dest.bank, dest.index), (Bank::Output, 0), "dest is the colour register");
        }
        // The SWAPPED shape: `src1` names the output register and `src2` the packed colour, so
        // the source has to come from the other slot. Its twin `frag_81a7f590` carries the word
        // above, byte-identical program otherwise - see [`decode_grp_sop2`].
        let swapped = decode(0x8190_0021_6004_0000u64);
        assert_eq!(swapped.op, Op::CopyFx8);
        assert!(swapped.blocked.is_none(), "{:?}", swapped.blocked);
        let src = swapped.srcs.first().expect("one source");
        assert_eq!(
            (src.bank, src.index),
            (Bank::PrimaryAttr, 0),
            "the source is the slot that is not the output register"
        );
        let dest = swapped.dest.as_ref().expect("a destination");
        assert_eq!((dest.bank, dest.index), (Bank::Output, 0));
        // ...and a field the spec does not establish still blocks: the same word with
        // `asrc1_mod` (bit 15) set must not emit a copy.
        assert!(decode(0x8190_0021_6004_0000u64 | (1 << 15)).blocked.is_some());

        // The plain-SOP2 field table (`docs-re/usse-spec-sop2.md`) admits the epilogue with ANY
        // established factor pair: a fighting title's ONE-alpha and ONE,ONE words copy the shader
        // colour too (the equation goes to the pipeline blend - see `crate::rop_blend`).
        for word in [0x8080_88c1_9000_0000u64, 0x8080_88d9_9000_0000, 0x8180_8805_9000_0000] {
            let ins = decode(word);
            assert_eq!(ins.op, Op::CopyFx8, "{word:#x}");
            assert!(ins.blocked.is_none(), "{word:#x}: {:?}", ins.blocked);
            assert_eq!(crate::usse::decode::repeat_extra_iterations(word), Some(0), "{word:#x}");
        }
        // The SWAPPED orientation through the same table: a fighting title's selected-menu-item
        // label ends in `0x81800c2160050000` (`dst - src*src.a`). The shader copies SRC2, the
        // packed colour; the reverse subtract is the pipeline's.
        let sub = decode(0x8180_0c21_6005_0000u64);
        assert_eq!(sub.op, Op::CopyFx8);
        assert!(sub.blocked.is_none(), "{:?}", sub.blocked);
        let src = sub.srcs.first().expect("one source");
        assert_eq!((src.bank, src.index), (Bank::PrimaryAttr, 0), "the source is SRC2, the colour");
        // ...but a MIN/MAX op (19:18 = 2) there is not established and blocks.
        assert!(decode(0x8180_0c21_6005_0000u64 | (1 << 19)).blocked.is_some());

        // What the spec does NOT establish still refuses: a SUBTRACT colour op (bit 18) and a
        // colour selector of 5 (40:38) - a copy would drop the equation they describe.
        let op_sub = 0x8090_80d9_9000_0000u64 | (1 << 18);
        assert!(decode(op_sub).blocked.is_some(), "an unestablished 0x80 op must block");
        let sel5 = (0x8090_80d9_9000_0000u64 & !(7 << 38)) | (5 << 38);
        assert!(decode(sel5).blocked.is_some(), "an unestablished 0x80 selector must block");
        // ...and so must one whose repeat-count position is not the pinned `1000`.
        let repeated = 0x8090_80d9_9000_0000u64 | (1 << 44);
        assert!(
            crate::usse::decode::repeat_extra_iterations(repeated).is_none(),
            "an unpinned repeat field must block rather than assume no repeat"
        );
    }

    /// The group-0x80 COMBINE: neither source the output bank, so the word is the shader's own
    /// equation and every field of the table is read. `0x81800005b0000000` is one title's bloom
    /// epilogue - `o[0] = (pa[0].rgb, sa[0].a)`, the alpha from the byte its secondary program
    /// set to 0xff (see `decode_grp_sop2`).
    #[test]
    fn a_group_80_word_over_two_ordinary_registers_is_a_combine() {
        let ins = decode(0x8180_0005_b000_0000u64);
        assert!(ins.blocked.is_none(), "{:?}", ins.blocked);
        assert_eq!(
            ins.op,
            Op::Sop2 {
                color: SopOp::Add,
                alpha: SopOp::Add,
                f1: SopFactor::Zero,
                f1_complement: true,
                f2: SopFactor::Zero,
                f2_complement: false,
                alpha_coeffs: Some([(SopFactor::Zero, false), (SopFactor::Zero, true)]),
            },
            "colour: 1 * src1 + 0 * src2; alpha: 0 * src1.a + 1 * src2.a"
        );
        let d = ins.dest.expect("a destination");
        assert_eq!((d.bank, d.index), (Bank::Output, 0));
        assert_eq!(ins.write_mask, [true; 4]);
        let s: Vec<_> = ins.srcs.iter().map(|s| (s.bank, s.index)).collect();
        assert_eq!(s, [(Bank::PrimaryAttr, 0), (Bank::SecondaryAttr, 0)], "src2's bank field 3 is the SA bank");
        assert_eq!(crate::usse::decode::repeat_extra_iterations(0x8180_0005_b000_0000u64), Some(0));
        // ...and it is NOT a blend: `rop_blend` reads only words with an output-bank source.
        // What the table does not establish still blocks in this shape: a MIN colour op, a
        // colour selector of 5, an alpha selector of 3, a repeat, a src1 modifier.
        for bad in [1u64 << 19, 5 << 38, 3 << 41, 1 << 44, 1 << 20] {
            assert!(decode(0x8180_0005_b000_0000u64 | bad).blocked.is_some(), "{bad:#x}");
        }
    }

    /// One title's cascaded-shadow fragment program: `i0 = pa0 + 2` through an index-load word
    /// that differs from the template in bit 55 alone (and the variable 54/addend), then a pack
    /// and three group-0x18 MADs reading the cascade matrix through `i0` from SIX-bit fields -
    /// marked as counting register pairs, so the rows land at `2 * i0 + 14, 2, 6, 10`.
    #[test]
    fn a_shadow_cascade_lookup_decodes_with_six_bit_pair_readers() {
        let load = decode(0xa04b_0946_a020_0082u64);
        assert!(load.blocked.is_none(), "{:?}", load.blocked);
        assert_eq!(load.op, Op::LoadIndex { addend: 2, to_index: true, stride: 1 });
        assert_eq!((load.srcs[0].bank, load.srcs[0].index), (Bank::PrimaryAttr, 0));
        for (word, number) in
            [(0x1833_8f80_0f41_1131u64, 98u8), (0x1833_8f80_0f05_1133, 102), (0x1833_8f80_1f01_0135, 106)]
        {
            let mad = decode(word);
            assert!(mad.blocked.is_none(), "{word:#x}: {:?}", mad.blocked);
            let s = mad.srcs[0];
            assert_eq!((s.bank, s.index), (Bank::Indexed, number), "{word:#x}");
            assert_eq!(crate::ir::indexed_index_scale(&s), 2, "{word:#x}: a six-bit field counts pairs");
            assert_eq!(crate::ir::indexed_register(&s), 0);
        }
        let pack = decode(0x4043_0dbc_0fb9_b770u64);
        assert_eq!((pack.srcs[0].bank, pack.srcs[0].index), (Bank::Indexed, 110));
        assert_eq!(crate::ir::indexed_index_scale(&pack.srcs[0]), 2, "the pack's six-bit row counts pairs too");
    }

    #[test]
    fn bitwise_and_with_immediate_folds_and_emits() {
        // VBW AND (op1=010, op2=0), 32-bit lane, dest temp reg 2, src1 temp reg 3 - both R7
        // (7-bit) fields, so both are direct register numbers. src2 immediate 0x00FF (via
        // IMMEDIATE bank ext), no rotate/invert. Emittable.
        use crate::ir::BitwiseKind;
        let w = word_bits(&[
            (0x0a, 63, 59), // opcode1 (AND/OR group, op1=010)
            (0, 35, 35),    // op2 = 0 -> AND
            (0, 34, 34),    // 32-bit lane
            (0, 33, 32),    // dest bank = temp
            (2, 27, 21),    // dest_n
            (0, 31, 30),    // src1 bank = temp
            (3, 13, 7),     // src1_n
            (1, 48, 48),    // src2 ext = 1
            (2, 29, 28),    // src2 bank sel = 2 -> IMMEDIATE
            (0x7f, 6, 0),   // src2_n = low 7 bits of imm
            (1, 20, 14),    // src2_sel = next 7 bits -> imm = 0x7f | (1<<7) = 0xFF
        ]);
        let ins = decode(w);
        assert_eq!(ins.op, Op::Bitwise { kind: BitwiseKind::And, imm: Some(0xFF), lane_bits: 32, src2_rot: 0, src2_invert: false });
        assert_eq!((ins.dest.unwrap().bank, ins.dest.unwrap().index), (Bank::Temp, 2));
        assert_eq!((ins.srcs[0].bank, ins.srcs[0].index), (Bank::Temp, 3));
        assert_eq!(ins.write_mask, [true, false, false, false]);
        assert!(ins.blocked.is_none() && ins.is_supported(), "imm AND must emit: {:?}", ins.blocked);
    }

    /// Pins the R7-is-direct rule to the REAL instruction words that established it. These are
    /// literal words lifted from captured vertex programs (content-free: only the encoding is
    /// asserted, no game data is embedded beyond the 64-bit words themselves).
    ///
    /// `FOG_PACK` is byte-identical across every captured vertex program that declares a fog
    /// varying: an F16->F32 VPCK into the varyings block's reserved fog lane. Its dest field is
    /// 4. Direct, that is output lane 4 - the reserved slot the container's own output-lane
    /// total accounts for (4 position + 2 reserved + the vo2 texcoord widths), written by
    /// nothing else. Doubled, it would be lane 8, which a texcoord move already writes.
    ///
    /// The two `BITWISE` words come from one vertex whose `primary_reg_count` is 20. Their R7
    /// source fields are 18 and 19 - direct, the z/w components of that program's declared
    /// `VertexColour1@pa16x4`; doubled, pa36/pa38, which the program does not allocate. Their
    /// R7 dest fields 8 and 9 fill the only gap in that program's written output lanes.
    /// EVERY R6 operand path resolves the reserved 60..63 field range to an INTERNAL register,
    /// not to temporaries r120..r127.
    ///
    /// A 6-bit register field addresses in double-register units, so its top four values would
    /// name r120/r122/r124/r126 - registers no captured program allocates (their temp counts are
    /// far lower), which the emitter would read as zero. The ISA reserves those four encodings
    /// for the internal registers instead, and the decoder already applied that rule on the
    /// paths that go through `r6_source_bank_index`; the plain (non-`alt_opt`) source paths, the
    /// R6 destination paths and the `mad` op1 path did not, so the same field decoded two
    /// different ways depending on which operand slot it sat in.
    ///
    /// Pinned by three consecutive real instructions from one vertex program. The `mad` writes
    /// its result to a reserved-field destination, and the next two instructions read that same
    /// field as their op1 - a def-use chain that only closes when both ends name the internal
    /// register. Under the old decode the destination was r120 and the reads were r120 too, so
    /// the chain looked fine in isolation while every internal-register value computed by the
    /// program's real `pack`/`mad` sequence (which the correct path already decoded as `i0`) was
    /// silently dropped on the floor.
    /// The real VTST + KILL pair that forms this title's ALPHA TEST, decoded end to end. The
    /// two instructions sit two apart in four captured fragment programs:
    ///
    /// ```text
    /// #2  tex   T6 <- albedo
    /// #4  vtst  p1 = (T6.w - sa6.w) >= 0
    /// #5  kill  (predicated)
    /// ```
    ///
    /// This pins every field the test group needs at once - the F16 FLOAT family with
    /// `alu_op` VSUB, the POSITIVE+ZERO/OR sub-test pair collapsing to `>=`, `chan_cc`
    /// SELECT3 picking the ALPHA channel, `pdst_n` naming p1, and the double-register scaling
    /// of both sources - because any one of them being wrong makes the pair stop reading as
    /// an alpha test.
    #[test]
    fn real_vtst_and_kill_decode_as_an_alpha_test() {
        const VTST: u64 = 0x4888493530038183;
        const KILL: u64 = 0xf9300406f000070e;

        let t = decode(VTST);
        assert!(t.blocked.is_none(), "{:?}", t.blocked);
        assert_eq!(
            t.op,
            Op::Test {
                alu: TestAlu::Sub,
                cmp: TestCmp::Ge,
                reduce: TestReduce::Channel(3),
                pdst: 1,
                write_back: false,
            }
        );
        assert!(t.half_precision, "prec=0 in the FLOAT family is F16");
        assert_eq!((t.srcs[0].bank, t.srcs[0].index), (Bank::Temp, 6), "src1 field 3, doubled");
        assert_eq!((t.srcs[1].bank, t.srcs[1].index), (Bank::SecondaryAttr, 6), "src2 field 3, doubled");
        assert_eq!(
            t.srcs[1].swizzle,
            [0; 4],
            "src2_vscomp broadcasts the scalar threshold from channel 0, while the reduction reads src1's channel 3"
        );
        assert!(t.dest.is_none(), "test_wben is clear, so the register destination is inert");

        let k = decode(KILL);
        assert_eq!(k.op, Op::Kill);
        assert!(k.blocked.is_none());
        assert_eq!(
            k.pred,
            Predicate::IfNotP(1),
            "kill runs when the alpha test FAILS - the analyzer ordering of bits[42:41]"
        );
    }

    /// The five-instruction ALPHA-TEST MACRO that group 0x90 (SOP2M) and the INT8 test family
    /// exist for, decoded end to end from one real fragment program:
    ///
    /// ```text
    /// #3  vtst  p0 = (t0.x - sa8) <= 0        sa8 is the reference, 0.01
    /// #4  sop2  t0.x = 1 * sa9                sa9 is the literal 1 - the "discard" flag
    /// #5  or    t0.x = sa7 | 0     IF NOT p0  sa7 is the literal 0 - the "keep" flag
    /// #6  vtst  p1 = (t0.x - sa7) == 0        in the 8-BIT family
    /// #7  kill                     IF NOT p1
    /// ```
    ///
    /// This one chain pins every field at once, which is why it is worth more than any of the
    /// assertions below taken separately:
    ///
    /// * The SOP2M destination must be the register the OR writes and the VTST reads. Those
    ///   two are decoded by unrelated code paths (the bitwise group and the test group), so a
    ///   wrong bank or number field here cannot accidentally agree with them.
    /// * The write mask must name the channel `chan_cc` reduces on. It is the one field whose
    ///   raw encoding is ROTATED, and reading it unrotated names a different channel.
    /// * The coefficient must come out as ONE, not zero. The selector picks a FACTOR that
    ///   multiplies the named source, so `Zero` plus the complement bit is a copy of sa9 -
    ///   whereas reading the selector as the OPERAND makes this instruction a constant, leaves
    ///   sa9 unread, and makes the macro discard every pixel of every draw.
    /// * The 8-bit test must read its operands as BYTES. sa9 is the bit pattern 0x00000001,
    ///   which as an f32 is a denormal that compares equal to zero - so an F32 read of the same
    ///   registers turns the whole macro into a no-op that draws every cut-out texel opaque.
    #[test]
    fn the_real_alpha_test_macro_decodes_end_to_end() {
        // #4 and #6 of one program; #5 and #7 are decoded by groups already covered.
        const SOP2M: u64 = 0x91811000e0000480;
        const VTST8: u64 = 0x48880185300a0007;

        let s = decode(SOP2M);
        assert!(s.blocked.is_none(), "{:?}", s.blocked);
        assert_eq!(
            s.op,
            Op::Sop2 {
                color: SopOp::Add,
                alpha: SopOp::Add,
                f1: SopFactor::Zero,
                f1_complement: true,
                f2: SopFactor::Zero,
                f2_complement: false,
                alpha_coeffs: None,
            },
            "coefficient 1 - 0 = 1 on the first term, 0 on the second: a copy of src1"
        );
        assert_eq!(s.pred, Predicate::Always, "the flag is set unconditionally");
        let d = s.dest.expect("SOP2M writes a register");
        assert_eq!((d.bank, d.index), (Bank::Temp, 0), "the register the OR and the VTST use");
        assert_eq!(
            s.write_mask,
            [true, false, false, false],
            "raw mask 0b0010 rotates to 0b0001 - channel 0, which is what chan_cc reduces on"
        );
        assert_eq!(
            (s.srcs[0].bank, s.srcs[0].index),
            (Bank::SecondaryAttr, 9),
            "src1 is the literal 1, and it is READ - the selector is a coefficient, not the operand"
        );
        assert_eq!(
            (s.srcs[1].bank, s.srcs[1].index),
            (Bank::Immediate, 0),
            "src2 is an inline immediate, multiplied by a zero coefficient"
        );

        let t = decode(VTST8);
        assert!(t.blocked.is_none(), "{:?}", t.blocked);
        assert_eq!(
            t.op,
            Op::Test {
                alu: TestAlu::Fx8Sub,
                cmp: TestCmp::Eq,
                reduce: TestReduce::Channel(0),
                pdst: 1,
                write_back: false,
            }
        );
        assert!(!t.half_precision, "the 8-bit family ignores the float precision bit");
        assert_eq!(
            (t.srcs[0].bank, t.srcs[0].index),
            (Bank::Temp, 0),
            "src1 is the flag register the SOP2M above wrote"
        );
        assert_eq!(
            (t.srcs[1].bank, t.srcs[1].index),
            (Bank::SecondaryAttr, 7),
            "src2 is the literal 0, NOT double-register scaled: an 8-bit operand is a direct register number, and scaling it would read sa14 instead"
        );
    }

    /// The SECOND program's pair, which is the same macro on a different register. It is here
    /// because agreement across two destinations is what makes the destination-field decode a
    /// measurement rather than a coincidence: both words differ from the pair above in exactly
    /// the destination bank and number, and both still name the register their own VTST reads.
    #[test]
    fn the_alpha_test_macro_agrees_on_a_second_destination() {
        let s = decode(0x91811002e0200480);
        assert!(s.blocked.is_none(), "{:?}", s.blocked);
        let d = s.dest.expect("SOP2M writes a register");
        assert_eq!((d.bank, d.index), (Bank::PrimaryAttr, 1));
        assert_eq!((s.srcs[0].bank, s.srcs[0].index), (Bank::SecondaryAttr, 9));

        let t = decode(0x48880185b00a0087);
        assert!(t.blocked.is_none(), "{:?}", t.blocked);
        assert_eq!(
            (t.srcs[0].bank, t.srcs[0].index),
            (Bank::PrimaryAttr, 1),
            "the test reads exactly what the combiner wrote"
        );
    }

    /// A selector value the reference material does not establish must BLOCK. A combiner
    /// coefficient scales a whole term, so a guessed one is a wrong picture with no other
    /// symptom - the failure mode this family was left unwired for in the first place.
    #[test]
    fn an_unestablished_sop2m_selector_blocks() {
        // The same word with sel1 = 1 (bits 40:38), which no source consulted defines.
        let word = 0x91811000e0000480 | (1u64 << 38);
        let s = decode(word);
        assert!(s.blocked.is_some(), "selector 1 is not established and must not be guessed");
    }

    /// The one real DEPTHF in the corpus, and the two instructions around it that say what it
    /// writes:
    ///
    /// ```text
    /// #1  add    r0.x = sa0 (kDepthBias) + pa6 (the POSITION interpolant's z)
    /// #2  depthf r0
    /// ```
    ///
    /// It is also the instruction that PROVED a fragment's `Position` interpolant is the
    /// window coordinate rather than the interpolated clip position: a depth write only
    /// type-checks against a value already in depth-buffer space, and clip `z` is not.
    #[test]
    fn real_depthf_writes_the_temp_the_previous_add_filled() {
        const ADD: u64 = 0x08a40084e0041003;
        const DEPTHF: u64 = 0xfb300000f0000183;

        let a = decode(ADD);
        assert!(a.blocked.is_none(), "{:?}", a.blocked);
        let d = a.dest.expect("the add has a register destination");
        assert_eq!((d.bank, d.index), (Bank::Temp, 0));

        let f = decode(DEPTHF);
        assert_eq!(f.op, Op::DepthF);
        assert!(f.blocked.is_none(), "{:?}", f.blocked);
        assert!(f.dest.is_none(), "a depth write has no REGISTER destination");
        assert_eq!(
            (f.srcs[0].bank, f.srcs[0].index),
            (Bank::Temp, 0),
            "src0 (bank bit 36 + ext bit 51, number bits 20:14) names the temp the add wrote"
        );
    }

    /// A test whose ALU result feeds the destination too (`test_wben`), and the ANDALL/ORALL
    /// reductions, are decoded rather than silently dropped. Built synthetically because the
    /// corpus only encodes the predicate-only SELECT form.
    #[test]
    fn vtst_write_back_and_all_channel_reductions_decode() {
        // FLOAT/VADD, zero_test=NOTZERO, chan_cc=ANDALL, pdst=2, test_wben=1, dest pa4.
        let w = word_bits(&[
            (0x09, 63, 59),
            (2, 41, 40),  // zero_test = NOTZERO
            (4, 38, 36),  // chan_cc = ANDALL
            (2, 35, 34),  // pdst_n = p2
            (2, 33, 32),  // dest bank = pa
            (4, 27, 21),  // dest_n
            (1, 20, 20),  // test_wben
            (0, 19, 18),  // alu_sel = FLOAT
            (2, 17, 14),  // alu_op = VADD
        ]);
        let ins = decode(w);
        assert!(ins.blocked.is_none(), "{:?}", ins.blocked);
        assert_eq!(
            ins.op,
            Op::Test {
                alu: TestAlu::Add,
                cmp: TestCmp::Ne,
                reduce: TestReduce::AndAll,
                pdst: 2,
                write_back: true,
            }
        );
        assert_eq!(ins.dest.map(|d| (d.bank, d.index)), Some((Bank::PrimaryAttr, 4)));
        assert_eq!(ins.write_mask, [true; 4]);
    }

    /// The 0x40 PACK group reads its extended source row too, and what it was blocking is the
    /// operand a retail title's fragment SECONDARY programs are built out of.
    ///
    /// `0x40830b5e60014f01` is `pack.f16 sa[0] <- <src1>`, with `src1_sel = 1` and
    /// `src1_ext` SET, so the row is SPECIAL; the raw field is 15 and its `0x40` bit is clear,
    /// so the operand is FPCONSTANT[15] - undoubled, because SPECIAL and IMMEDIATE never are.
    ///
    /// Read through the ORDINARY row it came out `OUTPUT[15]`, doubled to 30 and then forced to
    /// SECATTR by the secondary-program remap: `sa[30]`, against a container that declares TEN
    /// uniform registers. The linker refused the pair for reading past its uniform buffer, and
    /// the pair is that title's WORLD material. The corpus says the same thing from the other
    /// side: three of its programs read exactly this operand, with uniform buffers of 10, 6 and
    /// 10 registers - a fixed register number under three different layouts is a CONSTANT.
    #[test]
    fn pack_extended_src1_is_the_hardware_constant_bank_not_a_doubled_register() {
        const PACK_CONST: u64 = 0x40830b5e60014f01;
        let ins = decode(PACK_CONST);
        assert!(ins.blocked.is_none(), "extended-bank src1 must decode: {:?}", ins.blocked);
        assert_eq!(ins.op, Op::Pack { src_half: true });
        assert_eq!(
            (ins.srcs[0].bank, ins.srcs[0].index),
            (Bank::Constant, 15),
            "src1_ext + selector 1 + field 15 is FPCONSTANT[15], undoubled"
        );
        // The ordinary row is unchanged: clear the extension bit and the same field is the
        // doubled register the group has always read.
        let plain = decode(PACK_CONST & !(1 << 49));
        assert_eq!((plain.srcs[0].bank, plain.srcs[0].index), (Bank::Output, 30));
    }

    /// The SPECIAL row of a pack whose six-bit field is 32 or more reads the seven-bit number
    /// `field * 2 + bit 7` - the only reading under which it can name a GLOBAL register at all.
    ///
    /// `0x40c3000660203581` is an edge-mask secondary's `pack.u8 sa[1] <- special.y`: field 53,
    /// bit 7 set, so 107 = `0x40 | 43`, byte 1 of `TILEXY`. The instruction after it masks
    /// `GLOBAL[43]` to its low byte (see `pack_ext_special_field` for the closure). With bit 7
    /// clear the same field is 106 = `GLOBAL[42]`; and field 15 stays FPCONSTANT[15] (above).
    #[test]
    fn pack_extended_special_field_past_31_reaches_the_global_registers() {
        const PACK_TILEXY: u64 = 0x40c3000660203581;
        let ins = decode(PACK_TILEXY);
        assert!(ins.blocked.is_none(), "{:?}", ins.blocked);
        assert_eq!((ins.srcs[0].bank, ins.srcs[0].index), (Bank::Global, 43));
        assert_eq!(ins.srcs[0].swizzle[0], 1, "byte 1 of the register");
        let no_bit7 = decode(PACK_TILEXY & !(1 << 7));
        assert_eq!((no_bit7.srcs[0].bank, no_bit7.srcs[0].index), (Bank::Global, 42));
    }

    /// Group 0x50's `src1_ext` bit selects the shared operand decode's EXTENSION row, not a
    /// different register in the ordinary banks. On the real word below (the only 0x50 with
    /// the bit set in the corpus) the selector is 1 = SPECIAL and the raw register field is 4,
    /// whose `0x40` bit is CLEAR - so the operand is FPCONSTANT[4], the hardware constant
    /// table entry for 2.0f, and the instruction is `pa8 = const4 | 0` (an OR with an
    /// assembled immediate of 0), i.e. a 32-bit move of that constant.
    ///
    /// The two things this pins are that the extension row is consulted at all (before the
    /// fix the field was read as an ordinary bank and the instruction blocked), and that
    /// SPECIAL is NOT double-register scaled - a doubled 4 would select table entry 8, a
    /// different constant.
    #[test]
    fn group_50_extended_src1_resolves_the_hardware_constant_bank() {
        const MOV_CONST: u64 = 0x5083000a61000200;
        let ins = decode(MOV_CONST);
        assert!(ins.blocked.is_none(), "extended-bank src1 must now decode: {:?}", ins.blocked);
        assert!(matches!(ins.op, Op::Bitwise { kind: crate::ir::BitwiseKind::Or, imm: Some(0), lane_bits: 32, src2_rot: 0, src2_invert: false }));
        assert_eq!(
            (ins.srcs[0].bank, ins.srcs[0].index),
            (Bank::Constant, 4),
            "src1_ext + selector 1 + field 4 is FPCONSTANT[4], undoubled"
        );
        assert_eq!(ins.dest.as_ref().map(|d| (d.bank, d.index)), Some((Bank::PrimaryAttr, 8)));
    }

    /// The SMLSI decode, pinned on real corpus words - including the SIGN of the increment.
    ///
    /// The captured vertex program that carries SMLSI genuinely REPEATS: its `mov` (group 0x38)
    /// encodes `repeat_count = 3` in bits 45:44, so that one instruction executes four times
    /// with the stepping SMLSI configures. Reading the disassembly as though every instruction
    /// ran once - which is how the surrounding code looks - gets this wrong.
    #[test]
    fn smlsi_decodes_its_per_slot_stepping_including_negative_increments() {
        // vert_82c14da0's prologue: SMLSI, then a VMOV with repeat_count 3.
        const SMLSI: u64 = 0xfa10000201014e01;
        const MOV_REPEAT_3: u64 = 0x3880352183080080;
        assert_eq!(bits(MOV_REPEAT_3, 45, 44), 3, "the VMOV really does encode a repeat");
        assert_eq!(
            decode_smlsi(SMLSI),
            [
                SmlsiSlot::Increment(1),  // dest (31:24)
                SmlsiSlot::Increment(1),  // src0 (23:16) - a slot an unconditional VMOV does not have
                SmlsiSlot::Swizzle(0x4e), // src1 (15:8), bit 33: offsets (2,3,0,1) - pa8/pa10/pa4/pa6
                SmlsiSlot::Increment(1),  // src2 (7:0)
            ]
        );

        // A racing title's track programs, where the 0xff bytes are BACKWARD steps rather than
        // 248-register forward leaps. 0xfa140000ff01ff01 sets dest and src1 to -1;
        // 0xfa1000000601f801 sets dest to +6 and src1 to -8.
        assert_eq!(
            decode_smlsi(0xfa140000ff01ff01),
            [SmlsiSlot::Increment(-1), SmlsiSlot::Increment(1), SmlsiSlot::Increment(-1), SmlsiSlot::Increment(1)]
        );
        assert_eq!(
            decode_smlsi(0xfa1000000601f801),
            [SmlsiSlot::Increment(6), SmlsiSlot::Increment(1), SmlsiSlot::Increment(-8), SmlsiSlot::Increment(1)]
        );

        // The mode bits at [35:32] put a slot in offset mode, and they are per-slot, dest-first
        // from the top: this word is offset mode on DEST (bit 35) and increments elsewhere.
        assert_eq!(
            decode_smlsi(0xfa10000838010201),
            [SmlsiSlot::Swizzle(0x38), SmlsiSlot::Increment(1), SmlsiSlot::Increment(2), SmlsiSlot::Increment(1)]
        );

        for w in [0xfa10000201010e01u64, 0xfa14000001010101, 0xfa1400000101f601] {
            assert!(is_smlsi(w));
        }
    }

    /// Which SMLSI byte governs each operand, and what one unit of it moves.
    ///
    /// The strides are not a tuning parameter: they restate the operand field WIDTHS this
    /// decoder already uses. Getting one wrong steps a repeated instruction onto the wrong
    /// register, which produces a shader that compiles and paints the wrong thing.
    #[test]
    fn repeat_operand_slots_and_strides_follow_the_operand_field_widths() {
        // 0x38 VMOV, unconditional (move_type 0): dest and src1 only, both six-bit fields.
        const MOV_REPEAT_3: u64 = 0x3880352183080080;
        assert_eq!(bits(MOV_REPEAT_3, 47, 46), 0, "unconditional form");
        assert_eq!(
            repeat_operands(MOV_REPEAT_3),
            Some(vec![
                RepeatOperand { slot: 0, stride: 2, moe: true },
                RepeatOperand { slot: 2, stride: 2, moe: true },
            ])
        );
        // The conditional form gains src2 and src0, in the order `decode_grp_38` pushes them.
        let cond = MOV_REPEAT_3 | (1 << 46);
        assert_eq!(
            repeat_operands(cond),
            Some(vec![
                RepeatOperand { slot: 0, stride: 2, moe: true },
                RepeatOperand { slot: 2, stride: 2, moe: true },
                RepeatOperand { slot: 3, stride: 2, moe: true },
                RepeatOperand { slot: 1, stride: 2, moe: true },
            ])
        );

        // 0x40 VPCK: a SEVEN-bit destination and a SIX-bit source - the reference's own
        // "(dest,src1,src2) = (1,2,2) for a float source", recovered from the field widths.
        //
        // Its source's SMLSI SLOT is 1 and its DESTINATION's is 2 - neither the 0/2 pair the
        // sibling VMOV above uses. Measured on the corpus; the reasoning is at the match arm.
        // The two groups differing here is the whole point of the assertion - a slot is a
        // property of a group's field table, not a global.
        let vpck = 0x40u64 << 56;
        assert_eq!(opcode1(vpck), 0x08);
        // Destination format 0 (an 8-bit integer): NOT one of the 16-bit forms, so it keeps
        // the multiplier of 2. No corpus contains a repeating 8-bit pack, so what four bytes
        // in one register would do to the step is unestablished and deliberately unchanged.
        //
        // The THIRD entry is the second source a 32-bit-source pack carries (`src2_n`, the
        // upper two components of the source pair - see `decode_grp_pack`). It is an IR source
        // only when the pack reads components 2..3 from a non-contiguous pair, and a shorter
        // `srcs` simply consumes fewer entries.
        assert_eq!(
            repeat_operands(vpck),
            Some(vec![
                // The destination on the DEST byte (31:24, slot 0 - see `pack_dest_slot` for the
                // face program and the corpus census that moved it off 23:16), the source on
                // src1's.
                RepeatOperand { slot: 0, stride: 2, moe: true },
                RepeatOperand { slot: 2, stride: 2, moe: true },
                RepeatOperand { slot: 3, stride: 2, moe: true },
            ])
        );
        // An F16 destination (format 5) packs two values per register, so its multiplier is 1.
        let vpck_f16 = vpck | (5u64 << 38);
        assert_eq!(
            repeat_operands(vpck_f16).map(|v| (v[0].slot, v[0].stride)),
            Some((0, 1))
        );
        // ...and so is an F32 destination's (format 6), under the DEST byte: one register per
        // unit, which is what closes both the particle program's DOT4 operand and the
        // post-process secondary's three unpacks (see `pack_dest_stride`).
        let vpck_f32 = vpck | (6u64 << 38);
        assert_eq!(
            repeat_operands(vpck_f32).map(|v| (v[0].slot, v[0].stride)),
            Some((0, 1))
        );
        // 0x14 load-index: dest on the dest slot, source on src0's, both direct (stride 1); its
        // repeat count is bits 46:44 (bit 45 set = two EXTRA iterations).
        let idx = 0xa0832946a242c180u64;
        assert_eq!(
            repeat_operands(idx),
            Some(vec![RepeatOperand { slot: 0, stride: 1, moe: true }, RepeatOperand { slot: 1, stride: 1, moe: true }])
        );
        assert_eq!(repeat_extra_iterations(idx), Some(2));
        assert_eq!(repeat_extra_iterations(0xa0830946a2834180u64), Some(0));
        // A skinned mesh's S16 index pack. It steps ONE register per iteration, because a
        // 16-bit destination packs two values into a register - the two lanes of one iteration
        // are the two HALVES of one register, not two registers.
        //
        // This word used to assert 2. What settled it is the four group-0x15 IMAD32s that read
        // what it writes: they name `(base, low)`, `(base, HIGH)`, `(base+1, low)`,
        // `(base+1, HIGH)` through their own `src0_high` bit. Under a step of 2 the pack wrote
        // `base..base+4` and those four fetches collapsed onto two registers, each read twice,
        // so a four-bone vertex blended two bones against themselves and the mesh folded up.
        // Every repeating 16-bit pack in every corpus is a skinned mesh of this exact shape.
        assert_eq!(repeat_operands(0x40811d0ea1010600u64).map(|v| v[0].stride), Some(1));
        // A dot4's F32 source pack. Its four lanes ARE four registers, and this word used to
        // assert a step of 2 on that ground - read when the destination sat on the SRC0 byte
        // (1). It sits on the DEST byte now, and the SMLSI in force there is `[2,1,1,1]`: two
        // registers an iteration is the DEST byte at ONE register a unit. At 2 a unit it lands
        // on `pa[12]` and the dot reads two lanes nothing wrote (see `pack_dest_stride`).
        assert_eq!(repeat_operands(0x40c31d8e0103366cu64).map(|v| v[0].stride), Some(1));
        assert_eq!(repeat_operands(0x40c01d5ea281860eu64).map(|v| v[0].stride), Some(1));

        // 0x50 VBW: every operand is a seven-bit field - the reference's "all 1".
        let vbw = 0x50u64 << 56;
        assert_eq!(opcode1(vbw), 0x0a);
        assert!(repeat_operands(vbw).unwrap().iter().all(|o| o.stride == 1));

        // 0x18 DP: BOTH the destination's channel walk and the vector source's slot walk are
        // the instruction's OWN, so both carry `moe: false` and step one lane / one four-
        // register slot whatever the SMLSI programmed - see the match arm. Only the internal
        // operand consults the MOE, and it has a stride of zero, so it cannot move either.
        let dp = (0x18u64 << 56) | (1 << 52) | (2 << 44);
        assert_eq!(opcode1(dp), 0x03);
        assert_eq!(bits(dp, 53, 53), 0, "the DOT form, not the MAD form");
        assert_eq!(
            repeat_operands(dp),
            Some(vec![
                RepeatOperand { slot: 0, stride: 1, moe: false },
                RepeatOperand { slot: 0, stride: 4, moe: false },
                RepeatOperand { slot: 3, stride: 0, moe: true },
            ])
        );
        // With bits 47 AND 48 SET the vector source is MOE-governed instead: the SMLSI's src1
        // slot, two registers a unit (the baseball crowd `[1,1,4,4]` reads rows 0 and 2; the fighting title's
        // `[1,1,-10,-10]` steps back twenty).
        assert_eq!(
            repeat_operands(dp | (1 << 47) | (1 << 48)),
            Some(vec![
                RepeatOperand { slot: 0, stride: 1, moe: false },
                RepeatOperand { slot: 2, stride: 2, moe: true },
                RepeatOperand { slot: 3, stride: 0, moe: true },
            ])
        );
        // Bit 47 set, bit 48 CLEAR: the vector source holds and the INTERNAL source steps one
        // register (four lanes) per iteration - a matrix's rows in i0..i3 against one vector.
        assert_eq!(bits(dp, 48, 48), 0);
        assert_eq!(
            repeat_operands(dp | (1 << 47)),
            Some(vec![
                RepeatOperand { slot: 0, stride: 1, moe: false },
                RepeatOperand { slot: 0, stride: 0, moe: false },
                RepeatOperand { slot: 0, stride: 4, moe: false },
            ])
        );

        // Bit 47 clear, bit 48 set: BOTH internal sources walk one internal register - the
        // two-vector normalise (`dot(i0,i0)`, `dot(i1,i1)`) in a baseball and a fighting title.
        // With op2 held the second iteration read `dot(i1, i0)` and its `rsq` made a NaN varying.
        for word in [0x1881_1882_0151_a23cu64, 0x1881_1882_0011_a23c] {
            assert_eq!(
                repeat_operands(word),
                Some(vec![
                    RepeatOperand { slot: 0, stride: 1, moe: false },
                    RepeatOperand { slot: 0, stride: 4, moe: false },
                    RepeatOperand { slot: 0, stride: 4, moe: false },
                ]),
                "{word:#018x}"
            );
        }
        // Bit 48 clear keeps the matrix-row reading: op1 walks, the transformed vector holds.
        assert_eq!(
            repeat_operands(0x1890_2882_803d_a20a).map(|v| (v[1].stride, v[1].moe, v[2].stride)),
            Some((4, false, 0))
        );

        // A group with no established operand grammar must answer "unknown", never a default.
        assert_eq!(repeat_operands(0xa000_0000_0000_0000), None);
    }

    /// The SPECIAL row's GLOBAL half DECODES (which register it names is as structural as
    /// which constant its FPCONSTANT half names); what a GLOBAL register CONTAINS is settled
    /// per index by the emitter, so decode leaves `blocked` clear here and the emitter
    /// hard-fails on any index it has not established. The INDEXED modes name a sub-bank and an
    /// offset out of the same 7-bit field, which only a group whose number field really is
    /// seven bits wide may split - so this group resolves them and a six-bit group does not.
    #[test]
    fn group_50_extended_src1_names_the_global_register_and_resolves_indexed_banks() {
        // Same word with the src1 field's 0x40 bit set (field 4 -> 68): SPECIAL -> GLOBAL.
        const MOV_GLOBAL: u64 = 0x5083000a61002200;
        let g = decode(MOV_GLOBAL);
        assert_eq!(bits(MOV_GLOBAL, 13, 7) & 0x40, 0x40, "test word must select the GLOBAL half");
        assert!(g.blocked.is_none(), "GLOBAL is a structural decode: {:?}", g.blocked);
        assert_eq!(
            (g.srcs[0].bank, g.srcs[0].index),
            (Bank::Global, 4),
            "the 0x40 discriminator is cleared from the index, leaving GLOBAL[4]"
        );
        // Selector 0 (bits 31:30 cleared) with the extension bit still set is INDEXED1.
        const MOV_INDEXED: u64 = 0x5083000a21000200;
        let ix = decode(MOV_INDEXED);
        assert!(ix.blocked.is_none(), "INDEXED1 resolves in a 7-bit group: {:?}", ix.blocked);
        assert_eq!(ix.srcs[0].bank, Bank::Indexed);
        assert_eq!(ix.srcs[0].bank_sel, 0, "selector 0 is INDEXED1, which uses index register 0");

        // The real instruction from a retail vertex program: number 110 = 0b1101110 splits into
        // sub-bank 3 (SECATTR) and offset 14, which is what makes `sa[i0 + 14]` the element.
        const REAL_INDEXED_READ: u64 = 0x5083100a20003700;
        let r = decode(REAL_INDEXED_READ);
        assert!(r.blocked.is_none(), "{:?}", r.blocked);
        assert_eq!(r.srcs[0].bank, Bank::Indexed);
        assert_eq!(r.srcs[0].index, 110);
        assert_eq!(crate::ir::indexed_sub_bank(r.srcs[0].index), Bank::SecondaryAttr);
        assert_eq!(crate::ir::indexed_offset(r.srcs[0].index), 14);
        // It repeats once, so it walks TWO consecutive elements - which is how one instruction
        // reads a whole two-component array entry.
        assert_eq!(repeat_extra_iterations(REAL_INDEXED_READ), Some(1));
    }

    /// Group 0x14 (I16MAD) has no published layout, so only the index-load encoding the corpus
    /// establishes decodes and every other word of the group hard-fails. That asymmetry is the
    /// point: the corpus can say what this instruction is, and cannot say what a different one
    /// would be. What VARIES is the source register [17:14], the addend [6:0], bit 54, and the
    /// fields a fourth title's skinning added - see [`I16MAD_LOAD_INDEX_VARIABLE`] for the
    /// closure that admits them; every other bit must still match.
    #[test]
    fn i16mad_decodes_only_the_index_load_the_corpus_establishes() {
        // Every real word, from four titles: the three the original closure fixed (addend 8),
        // and the four a particle-heavy title adds, whose addends are the field's evidence.
        for (word, reg, addend) in [
            (0xa08b_0946_a022_0088u64, 8u8, 8i32),
            (0xa08b_0946_a021_8088, 6, 8),
            (0xa08b_0946_a022_c088, 11, 8),
            // Two programs of one title, the SAME idiom and the same addend, differing only in
            // bit 54 and the source register. That pair is why bit 54 is allowed to vary.
            (0xa0cb_0946_a023_c0a4, 15, 36),
            (0xa08b_0946_a023_80a4, 14, 36),
            (0xa0cb_0946_a021_8095, 6, 21),
            (0xa0cb_0946_a021_809e, 6, 30),
        ] {
            let ins = decode(word);
            assert!(ins.blocked.is_none(), "{word:#018x}: {:?}", ins.blocked);
            assert_eq!(ins.op, Op::LoadIndex { addend, to_index: true, stride: 1 }, "{word:#018x}");
            assert_eq!(ins.dest.unwrap().bank, Bank::Index);
            assert_eq!((ins.srcs[0].bank, ins.srcs[0].index), (Bank::PrimaryAttr, reg));
            assert_eq!(repeat_extra_iterations(word), Some(0));
        }
        // A group-0x14 word that differs OUTSIDE those three fields is a different instruction
        // whose fields are not decodable from this corpus - including its repeat encoding,
        // which is why it must not be zero. Bit 7 of the low byte sits just above the addend
        // and is set in every real word.
        let other = 0xa08b_0946_a022_0008u64;
        assert!(decode(other).blocked.is_some(), "an unestablished 0x14 encoding must block");
        assert_eq!(repeat_extra_iterations(other), None);
    }

    /// The football title's skinning words decode to an ORDINARY-REGISTER destination, and the
    /// fields the corpus shows cannot feed the index are the source and destination registers.
    ///
    /// Under the old three-field mask 3 of that title's 118 distinct group-0x14 words decoded
    /// and 115 hard-failed, which failed their whole programs. The evidence that widened it is
    /// in [`I16MAD_LOAD_INDEX_VARIABLE`]; the evidence that this form does not write an index
    /// register at all is in [`decode_grp_i16mad`]. What is pinned here is that it is STRICTLY
    /// ADDITIVE for the OTHER form - every word the old mask accepted decodes to exactly what
    /// it did before, so no program that worked can move.
    #[test]
    fn i16mad_admits_the_skinning_words_without_changing_any_word_it_already_decoded() {
        // One program's six loads, in order: two bones x three matrix rows. The ADDEND is the
        // row, so the pairs that share one must decode to the same row whatever else differs.
        // The SOURCE is `r[3]`/`r[4]`, the two registers this program packed its blend indices
        // into; the DESTINATION is the register the IMAD32 directly below reads as its `src0`.
        let six = [
            (0xa083_0942_a000_c180u64, 3u8, 0u8, 0i32),
            (0xa083_0942_a001_0180, 4, 0, 0),
            (0xa083_0942_a020_c181, 3, 1, 1),
            (0xa083_0942_a041_0181, 4, 2, 1),
            (0xa083_0942_a060_c182, 3, 3, 2),
            (0xa083_0942_a081_0182, 4, 4, 2),
        ];
        for (word, src, dst, addend) in six {
            let ins = decode(word);
            assert!(ins.blocked.is_none(), "{word:#018x}: {:?}", ins.blocked);
            assert_eq!(ins.op, Op::LoadIndex { addend, to_index: false, stride: 1 }, "{word:#018x}");
            assert_eq!((ins.srcs[0].bank, ins.srcs[0].index), (Bank::Temp, src), "{word:#018x}");
            let d = ins.dest.unwrap();
            assert_eq!((d.bank, d.index), (Bank::PrimaryAttr, dst), "{word:#018x}");
        }
        // [25:21] differs (1 against 2) between two loads of the SAME row for different bones -
        // it is the destination register, so the two must differ in the DEST and agree on the
        // row.
        assert_ne!(six[2].0 >> 21 & 0x1f, six[3].0 >> 21 & 0x1f);
        assert_eq!(decode(six[2].0).op, decode(six[3].0).op);
        // STRICTLY ADDITIVE: a word the old mask accepted is untouched, index register and all.
        assert_eq!(
            decode(0xa08b_0946_a022_0088).op,
            Op::LoadIndex { addend: 8, to_index: true, stride: 1 }
        );
        assert_eq!(decode(0xa08b_0946_a022_0088).dest.unwrap().bank, Bank::Index);
        // And a word outside the widened mask still blocks - bit 7 above the addend is set in
        // every real word and clear here.
        assert!(decode(0xa083_0940_a001_0100u64).blocked.is_some());
    }

    /// The general I16MAD form - register operands and the src2 subtract - decodes from the
    /// impostor program's two words, and the operand fields read the SAME numbers off the words
    /// the index-load decode already pinned (`src1` = 1 on the particle loads, 3 on the
    /// skinning loads), so the two decodes are one layout.
    #[test]
    fn i16mad_general_form_decodes_the_impostor_cell_arithmetic() {
        let neg = decode(0xa0a2_0842_8000_c003);
        assert!(neg.blocked.is_none(), "{:?}", neg.blocked);
        assert_eq!(neg.op, Op::IntMad16 { negate_src2: true });
        let d = neg.dest.unwrap();
        assert_eq!((d.bank, d.index), (Bank::PrimaryAttr, 0));
        let s: Vec<_> = neg.srcs.iter().map(|o| (o.bank, o.index)).collect();
        assert_eq!(s, [(Bank::Temp, 3), (Bank::Immediate, 0), (Bank::Temp, 3)]);

        let mad = decode(0xa082_0846_a000_2004);
        assert!(mad.blocked.is_none(), "{:?}", mad.blocked);
        assert_eq!(mad.op, Op::IntMad16 { negate_src2: false });
        let s: Vec<_> = mad.srcs.iter().map(|o| (o.bank, o.index)).collect();
        assert_eq!(s, [(Bank::PrimaryAttr, 0), (Bank::Immediate, 64), (Bank::PrimaryAttr, 4)]);

        // The established forms are untouched: they are not the general word, so they keep
        // their own decode.
        assert!(matches!(decode(0xa08b_0946_a022_0088).op, Op::LoadIndex { to_index: true, .. }));
        assert!(matches!(decode(0xa083_0942_a000_c180).op, Op::LoadIndex { to_index: false, .. }));
        // And their src1 field is the multiplier the index-load decode applies or infers.
        assert_eq!(bits(0xa08b_0946_a022_0088, 13, 7), 1);
        assert_eq!(bits(0xa083_0942_a000_c180, 13, 7), 3);
        // A general word with a group-0x15 half-select set is outside what is established.
        assert!(decode(0xa0a2_0842_8000_c003 | 1 << 56).blocked.is_some());
    }

    /// A normal-map unpack into an internal register sets `swz_mask32`, not `swz_mask16`, and
    /// still writes all four channels - the next instruction reads lane z. Two-register and
    /// one-register f16 mads into primary attributes keep their masks.
    #[test]
    fn an_f16_mad_into_an_internal_register_writes_lane_z_on_swz_mask32() {
        let unpack = decode(0x0400_5984_bf30_076c);
        assert_eq!(unpack.dest.map(|d| d.bank), Some(Bank::Internal));
        assert!(unpack.half_precision);
        assert_eq!(unpack.write_mask, [true; 4]);
        assert_eq!(decode(0x04a0_9286_a040_1002).write_mask, [true; 4]);
        assert_eq!(decode(0x0480_08a6_b180_51a3).write_mask, [true, true, false, false]);
    }

    /// A U8 -> float unpack with bit 7 set reads the NEXT register: bit 7 is the source number's
    /// low bit where it is not a component selector. Bone weights in pa5, beside indices in pa4.
    #[test]
    fn a_u8_unpack_with_bit_7_set_reads_the_odd_register() {
        for (word, lanes) in [(0x4081_018c_a005_0280u64, [0u8, 1]), (0x4081_018c_a647_0282, [2, 3])] {
            let ins = decode(word);
            assert_eq!(ins.op, Op::PackUnorm8 { to_unorm8: false, float_half: false });
            assert_eq!((ins.srcs[0].bank, ins.srcs[0].index), (Bank::PrimaryAttr, 5), "{word:#018x}");
            assert_eq!(ins.srcs[0].swizzle[..2], lanes, "{word:#018x}");
        }
        // Bit 7 clear: the even register, as before.
        let idx = decode(0x4081_00c6_a060_0200);
        assert_eq!((idx.srcs[0].bank, idx.srcs[0].index), (Bank::PrimaryAttr, 4));
    }

    /// A 32-bit mad whose only mask bit is `unk0` writes lane 3 alone - the alpha of a composite
    /// the next instruction packs as `xyzw`. The bit adds lane 3 and nothing else.
    #[test]
    fn a_32_bit_mad_with_unk0_writes_lane_w() {
        let ins = decode(0x0080_2404_ff00_0000);
        assert!(!ins.half_precision);
        assert_eq!(ins.dest.map(|d| (d.bank, d.index)), Some((Bank::Internal, 0)));
        assert_eq!(ins.write_mask, [false, false, false, true]);
        // The same word with `unk0` clear is the empty mask the bit used to leave.
        assert_eq!(decode(0x0080_2404_ff00_0000 & !(1u64 << (32 + 10))).write_mask, [false; 4]);
    }

    #[test]
    fn reserved_r6_fields_name_internal_registers_in_every_operand_slot() {
        // dst = i0, sources i1 (reserved field 61) and the constant bank.
        const MUL_TO_I0: u64 = 0x08c11f889f240041;
        // mad: op1 is the reserved field 60 -> i0, read right after the mul above wrote it.
        const MAD_FROM_I0: u64 = 0x00800882f003c65f;
        const MAD_FROM_I0_AGAIN: u64 = 0x00800882e007c6c0;

        let mul = decode(MUL_TO_I0);
        assert_eq!(mul.dest.as_ref().map(|d| (d.bank, d.index)), Some((Bank::Internal, 0)));
        for word in [MAD_FROM_I0, MAD_FROM_I0_AGAIN] {
            let ins = decode(word);
            assert_eq!(
                (ins.srcs[0].bank, ins.srcs[0].index),
                (Bank::Internal, 0),
                "{word:#018x}: mad op1 must resolve the reserved field to an internal register"
            );
            assert!(ins.blocked.is_none(), "{word:#018x} should decode cleanly");
        }
    }

    #[test]
    fn r7_operand_fields_are_direct_register_numbers() {
        const FOG_PACK: u64 = 0x40810b85a0800000;
        const BITWISE_O9: u64 = 0x50c10009a1200980;
        const BITWISE_O8: u64 = 0x50c10009a1000900;

        let fog = decode(FOG_PACK);
        // This real instruction is a VPCK F32<-F16 (src_fmt=5, dest_fmt=6): it WIDENS the F16
        // fog term the preceding half-precision instructions computed into an F32 output lane.
        assert_eq!(fog.op, Op::Pack { src_half: true });
        assert!(!fog.half_precision, "the destination lane is F32");
        let d = fog.dest.unwrap();
        assert_eq!((d.bank, d.index), (Bank::Output, 4), "fog packs into the reserved lane 4");

        for (word, out_lane, pa_reg) in [(BITWISE_O9, 9u8, 19u8), (BITWISE_O8, 8, 18)] {
            let ins = decode(word);
            let d = ins.dest.unwrap();
            assert_eq!((d.bank, d.index), (Bank::Output, out_lane));
            assert_eq!((ins.srcs[0].bank, ins.srcs[0].index), (Bank::PrimaryAttr, pa_reg));
        }
    }

    /// The counterpart to the test above, and the reason it must not be generalised: group 0x30
    /// puts its operands at the SAME bit positions as 0x40/0x50 but addresses them in
    /// double-register units.
    ///
    /// These three words are consecutive instructions from a real fragment program, and together
    /// they are a vector normalize: `dot` writes the squared length, `rsq` takes its reciprocal
    /// square root in place, and `mul` scales the vector by the result. The `mul` reads register
    /// 4, and the `dot` writes register 4, so the `rsq` between them must also address register
    /// 4 - and its own fields are 2. Under a direct reading the rsq would touch register 2, and
    /// the normalize would silently compute from an unrelated register.
    #[test]
    fn group_30_operand_fields_are_double_register() {
        const DOT_TO_PA4: u64 = 0x1040f086a0847000;
        const RSQ_IN_PLACE: u64 = 0x3020028280400101;
        const MUL_BY_PA4: u64 = 0x10240384a0040002;

        let dot = decode(DOT_TO_PA4);
        assert_eq!((dot.dest.unwrap().bank, dot.dest.unwrap().index), (Bank::PrimaryAttr, 4));
        let mul = decode(MUL_BY_PA4);
        assert!(mul.srcs.iter().any(|s| s.bank == Bank::PrimaryAttr && s.index == 4));

        let rsq = decode(RSQ_IN_PLACE);
        assert_eq!(rsq.op, Op::Rsq);
        assert_eq!((rsq.dest.unwrap().bank, rsq.dest.unwrap().index), (Bank::PrimaryAttr, 4));
        assert_eq!((rsq.srcs[0].bank, rsq.srcs[0].index), (Bank::PrimaryAttr, 4));
    }

    #[test]
    fn bitwise_shr_with_register_source_emits() {
        // VBW SHR (op1=101, op2=0), src2 a plain register (no rotate/invert). Emittable.
        use crate::ir::BitwiseKind;
        let w = word_bits(&[
            (0x0d, 63, 59), // opcode1 (SHR/ASR group, op1=101)
            (0, 35, 35),    // op2 = 0 -> SHR
            (1, 27, 21),    // dest_n
            (2, 13, 7),     // src1_n
            (3, 6, 0),      // src2_n (register)
        ]);
        let ins = decode(w);
        assert_eq!(ins.op, Op::Bitwise { kind: BitwiseKind::Shr, imm: None, lane_bits: 32, src2_rot: 0, src2_invert: false });
        assert_eq!(ins.srcs.len(), 2);
        assert!(ins.blocked.is_none() && ins.is_supported());
    }

    #[test]
    fn bitwise_register_source2_rotate_invert_emits() {
        // VBW AND, src2 a register with src2_rot=4 (bits 42:38) and src2_invert (bit 43):
        // the ISA applies both to the register value, so the form must emit, not block.
        let w = word_bits(&[
            (0x0a, 63, 59),
            (1, 27, 21),
            (2, 13, 7),
            (3, 6, 0),
            (4, 42, 38),
            (1, 43, 43),
        ]);
        let ins = decode(w);
        assert_eq!(
            ins.op,
            Op::Bitwise { kind: crate::ir::BitwiseKind::And, imm: None, lane_bits: 32, src2_rot: 4, src2_invert: true }
        );
        assert!(ins.blocked.is_none() && ins.is_supported(), "rot/invert register src2 must emit: {:?}", ins.blocked);

        // The modifier is source 2's alone: with both sources immediate only the second
        // constant is inverted (`0x7f & !0x0f`), never both.
        let both = word_bits(&[
            (0x0a, 63, 59),
            (1, 27, 21),
            (1, 49, 49),
            (2, 31, 30),
            (0x7f, 13, 7),
            (1, 48, 48),
            (2, 29, 28),
            (0x0f, 6, 0),
            (1, 43, 43),
        ]);
        let ins = decode(both);
        assert_eq!(
            ins.op,
            Op::Bitwise { kind: crate::ir::BitwiseKind::Or, imm: Some(0x70), lane_bits: 32, src2_rot: 0, src2_invert: false }
        );
        assert!(ins.blocked.is_none(), "{:?}", ins.blocked);

        // An immediate first source with a modified register source 2 blocks by name: the
        // modifier must not fold into the constant instead.
        let mixed = word_bits(&[
            (0x0a, 63, 59),
            (1, 27, 21),
            (1, 49, 49),
            (2, 31, 30),
            (8, 13, 7),
            (3, 6, 0),
            (1, 43, 43),
        ]);
        assert!(decode(mixed).blocked.is_some());
    }

    #[test]
    fn flow_spec_catchall_is_nop() {
        // The real end-of-fragment SPEC word (special=0, category=0b10) is a documented
        // no-op: it must not block whole-shader emit.
        let ins = decode(0xf920000000000000);
        assert_eq!(ins.group, 0x1f);
        assert_eq!(ins.op, Op::Nop);
        assert!(ins.blocked.is_none() && ins.is_supported(), "SPEC no-op must emit");
    }

    #[test]
    fn tex_3d_cube_gives_three_coords_and_emits() {
        // dim field 2 => 3D/cube, 3 coordinate components; emittable (bound-texture type is a
        // bind-time fact).
        let d3 = word_bits(&[(0x1c, 63, 59), (2, 43, 42), (7, 13, 7)]);
        let ins = decode(d3);
        assert_eq!(ins.op, Op::Tex { unit: 7, coords: 3, coord_half: false, lod: TexLod::Implicit });
        assert!(ins.blocked.is_none() && ins.is_supported());
    }

    /// `lod_mode` selects the sample variant (spec E0.4). Bias and explicit-LOD each read one
    /// scalar from src2 and map exactly onto a WGSL sample function; the GRADIENT form reads
    /// both derivative vectors from src2 and decodes for a 2D coordinate, where the split is
    /// spec E0.4's "first 2 components ddx, next 2 ddy" and no register has to be guessed at.
    /// A gradient with a 1D or 3D coordinate, and the gather/info sub-behaviours, stay blocked.
    #[test]
    fn tex_lod_modes_decode_except_gradient() {
        // sb_mode != 0 (gather/info) -> blocked.
        let gather = word_bits(&[(0x1c, 63, 59), (1, 38, 37)]);
        assert!(decode(gather).blocked.is_some());

        // The real explicit-LOD sample from the livery fragment: lod_mode 2, and src2 field 4
        // doubled to primary-attribute register 8 - the register the `mov .f32` immediately
        // before it writes, which is what pins the operand and its 32-bit width.
        let level = decode(0xe0808a00e09f0584);
        assert!(level.blocked.is_none(), "{:?}", level.blocked);
        assert!(matches!(level.op, Op::Tex { lod: TexLod::Level, .. }));
        assert_eq!(
            (level.srcs[1].bank, level.srcs[1].index),
            (Bank::PrimaryAttr, 8),
            "the LOD operand is src2, double-register scaled like every other SMP operand"
        );

        let bias = decode(word_bits(&[(0x1c, 63, 59), (1, 41, 40)]));
        assert!(matches!(bias.op, Op::Tex { lod: TexLod::Bias, .. }));
        assert_eq!(bias.srcs.len(), 2, "bias reads its scalar from src2");

        // The real 2D gradient sample this title draws its terrain with (dim 1 = 2D,
        // lod_mode 3). It decodes, and it reads its derivatives from src2 like every other
        // extra operand.
        let grad = decode(0xe080878ce0408101);
        assert!(grad.blocked.is_none(), "{:?}", grad.blocked);
        assert!(matches!(grad.op, Op::Tex { coords: 2, lod: TexLod::Gradient, .. }));
        assert_eq!(grad.srcs.len(), 2, "gradient reads both derivative vectors from src2");

        // A gradient with a 3D coordinate still blocks: its second derivative vector starts in
        // a register this decoder has no evidence for, and guessing samples the wrong mip.
        let grad3d = word_bits(&[(0x1c, 63, 59), (3, 41, 40), (2, 43, 42)]);
        assert!(decode(grad3d).blocked.is_some_and(|b| b.contains("gradient")));
    }

    #[test]
    fn stub_groups_classified_and_lossless() {
        // Every documented group classifies its operation (a fact) and preserves the raw
        // word, even where operand decode is not yet wired. A load (0xE8) whose
        // mode/addr_mode is outside the established zero variant decodes but BLOCKS by name.
        let load = decode(word(0xE800_0000 | 0x1234, 0xabcd_ef01));
        assert_eq!(load.group, 0x1d);
        assert!(matches!(load.op, Op::MemLoad { .. }));
        assert_eq!(load.raw, word(0xE800_0000 | 0x1234, 0xabcd_ef01));
        assert!(!load.is_supported(), "a non-zero mode selector is not established");
        assert!(load.blocked.is_some_and(|b| b.contains("mode value not established")));
        assert!(load.is_classified(), "load operation is known");

        // A store (0xF0) in the ABSOLUTE address mode decodes to a guest-memory store; this
        // all-zero word reads an IMMEDIATE-less TEMP offset and decodes cleanly. The TILED mode
        // is established nowhere and blocks by name.
        let store = decode(word(0xF000_0000, 0));
        assert_eq!(store.group, 0x1e);
        assert!(matches!(store.op, Op::MemStore { offset_bytes: 0 }), "{:?}", store.op);
        let tiled = decode(word(0xF000_0000, 0) | (2 << 42));
        assert!(matches!(tiled.op, Op::LocalStore { .. }));
        assert!(tiled.blocked.is_some_and(|b| b.contains("TILED")), "{:?}", tiled.blocked);

        // The TEST group (0x48 = opcode1 0x09 = VTST) decodes to a real test operation. This
        // all-zero word has both sub-tests disabled, which names no relation against zero, so
        // it classifies but blocks rather than picking one.
        let vtst = decode(word(0x4800_0000, 0));
        assert_eq!(vtst.group, 0x09);
        assert!(matches!(vtst.op, Op::Test { .. }), "0x09 is the VTST test op");
        assert!(vtst.is_classified());
        assert!(vtst.blocked.is_some_and(|b| b.contains("0x48 VTST")));

        // A documented-illegal group (0xB0 = opcode1 0x16).
        let bad = decode(word(0xB000_0000, 0));
        assert_eq!(bad.op, Op::Illegal);
        assert!(!bad.is_classified());
    }

    /// The four memory loads of the shipped skinning vertex program that established this
    /// group's decodable variant (the census: every 0x1d/0x1e instruction in every captured
    /// blob is `mode = 0, addr_mode = 0`, 32-bit, PA-bank pointer, immediate offsets).
    /// Field-by-field expectations from the closed bit table, checked against the idiom the
    /// surrounding code spells out: a 12-word (4x3 matrix) fetch through the pointer in
    /// pa[3], and three 4-word row fetches through pa[2] at element offsets 0 / 4 / 8.
    /// The memory load's `src0` and register offsets read the `r` row's reserved 124..127 as
    /// the internal registers, like every other seven-bit field: the pointer an IMAD32 leaves
    /// in i0 is chased from i0, not from a temp nothing writes. The rest of each row is
    /// untouched - 123 is a temp, and the PA/SA/OUTPUT rows have no reserved range.
    #[test]
    fn memory_load_reserved_r_fields_name_internal_registers() {
        let t = crate::ir::Bank::Temp;
        let word = |src0: (Bank, u8), off: crate::usse::asm::IntSrc| {
            crate::usse::asm::ldmem(
                crate::usse::asm::Dest::new(t, 0),
                4,
                src0,
                off,
                crate::usse::asm::IntSrc::Imm(0),
            )
            .unwrap()
        };
        use crate::usse::asm::IntSrc::{Imm, Reg};
        // src0 = i1 (field 125), an immediate offset.
        let w = word((Bank::Internal, 4), Imm(0));
        assert_eq!(bits(w, 20, 14), 125);
        let i = decode(w);
        assert_eq!(i.blocked, None);
        assert_eq!((i.srcs[0].bank, i.srcs[0].index), (Bank::Internal, 4));
        // A register OFFSET in i3 (field 127) beside a PA pointer.
        let i = decode(word((Bank::PrimaryAttr, 124), Reg(Bank::Internal, 12)));
        assert_eq!(i.blocked, None);
        assert_eq!((i.srcs[0].bank, i.srcs[0].index), (Bank::PrimaryAttr, 124));
        assert_eq!((i.srcs[1].bank, i.srcs[1].index), (Bank::Internal, 12));
        // Field 123 on the `r` row is still a temp.
        let i = decode(word((t, 123), Reg(t, 123)));
        assert_eq!((i.srcs[0].bank, i.srcs[0].index), (t, 123));
        assert_eq!((i.srcs[1].bank, i.srcs[1].index), (t, 123));
    }

    #[test]
    fn memory_load_established_variant_decodes() {
        let cases: [(u64, u8, u32, Bank, u8, u8); 4] = [
            // raw, elements, offset_bytes, dest bank, dest reg, src0 pa reg
            (0xe883b004a000c000, 12, 0, Bank::Temp, 0, 3),
            (0xe8833084a0808000, 4, 0, Bank::PrimaryAttr, 4, 2),
            (0xe8833084a0808200, 4, 16, Bank::PrimaryAttr, 4, 2),
            (0xe8833004a0808400, 4, 32, Bank::Temp, 4, 2),
        ];
        for (raw, elements, offset_bytes, dbank, dreg, s0reg) in cases {
            let i = decode(raw);
            assert_eq!(i.group, 0x1d, "{raw:#018x}");
            assert_eq!(i.blocked, None, "{raw:#018x}");
            assert_eq!(i.op, Op::MemLoad { elements, offset_bytes }, "{raw:#018x}");
            let d = i.dest.expect("load has a register destination");
            assert_eq!((d.bank, d.index), (dbank, dreg), "{raw:#018x}");
            assert_eq!(i.srcs.len(), 1);
            assert_eq!((i.srcs[0].bank, i.srcs[0].index), (Bank::PrimaryAttr, s0reg), "{raw:#018x}");
            assert_eq!(i.pred, Predicate::Always);
            // The group has no repeat field - the element count IS the transfer.
            assert_eq!(repeat_extra_iterations(raw), Some(0));
        }

        // Departures from the census block BY NAME rather than decode loosely: flip
        // addr_mode, the data type, and the src0 bank on the first real word.
        let base = 0xe883b004a000c000u64;
        // addr_mode 1 is the LOCAL space (`decode_local_access`); 2 is established nowhere.
        let addr = base | (1 << 43);
        assert!(decode(addr).blocked.is_some_and(|b| b.contains("addr_mode")));
        let half = base | (1 << 36);
        assert!(decode(half).blocked.is_some_and(|b| b.contains("data_type")));
        // An SA pointer is the second census shape (the driver's own buffer address, in the
        // register the +0x78 binding table names) and DECODES.
        let sa_ptr = base | (1 << 50); // ext=1, sel=1 -> SECATTR pointer
        let sa_i = decode(sa_ptr);
        assert_eq!(sa_i.blocked, None, "{sa_ptr:#018x}");
        assert_eq!(sa_i.srcs[0].bank, Bank::SecondaryAttr);
        // A TEMP pointer is the third census shape: the skinning idiom puts the computed
        // address of a bone matrix in whichever bank the compiler chose, and one retail
        // program uses a PA register for one load of a group and TEMPs for its siblings.
        let temp_ptr = base & !(1 << 34); // ext=0, sel=0 -> TEMP pointer
        let temp_i = decode(temp_ptr);
        assert_eq!(temp_i.blocked, None, "{temp_ptr:#018x}");
        assert_eq!(temp_i.srcs[0].bank, Bank::Temp);
        // OUTPUT is the FOURTH shape, and the same skinning idiom: one title's skinned vertex
        // programs compute the bone-matrix address into an output register and load through
        // it. Refusing it dropped every skinned mesh in that title.
        let out_ptr = (base | (1 << 50)) & !(1 << 34); // ext=1, sel=0 -> OUTPUT pointer
        let out_i = decode(out_ptr);
        assert_eq!(out_i.blocked, None, "{out_ptr:#018x}");
        assert_eq!(out_i.srcs[0].bank, Bank::Output);
        // A REGISTER-supplied offset decodes and lands in `srcs` after the pointer. It is a
        // BYTE displacement the guest's integer pipeline computed, which is what an indexed
        // read of a bound uniform buffer compiles to.
        let reg_off = base & !(1 << 49); // src1 ext cleared -> ordinary bank row, sel 2 = PA
        let reg_i = decode(reg_off);
        assert_eq!(reg_i.blocked, None, "{reg_off:#018x}");
        assert_eq!(reg_i.srcs.len(), 2, "pointer plus one register offset");
        assert_eq!((reg_i.srcs[1].bank, reg_i.srcs[1].index), (Bank::PrimaryAttr, 0));
        // The real words from the title that needs it: `mem[SA[38] + PA8]`, four elements.
        for (raw, off_reg) in [(0xe885_3004_a089_8400u64, 8u8), (0xe885_3004_a009_8480, 9)] {
            let i = decode(raw);
            assert_eq!(i.blocked, None, "{raw:#018x}");
            assert_eq!(i.op, Op::MemLoad { elements: 4, offset_bytes: 0 });
            assert_eq!((i.srcs[0].bank, i.srcs[0].index), (Bank::SecondaryAttr, 38));
            assert_eq!(i.srcs.len(), 2, "{raw:#018x}");
            assert_eq!((i.srcs[1].bank, i.srcs[1].index), (Bank::PrimaryAttr, off_reg));
        }
        // An EXTENDED offset row that is not IMMEDIATE still blocks: the indexed and special
        // rows address through state this decoder does not carry for this group.
        let ext_other = (base & !(3 << 30)) | (1 << 30); // ext=1, sel=1 -> SPECIAL
        assert!(decode(ext_other).blocked.is_some_and(|b| b.contains("other than IMMEDIATE")));
    }

    /// The four stores of the one program in any corpus that writes guest memory (a shooter's
    /// edge-mask fragment program): `st [pa0 + #1], pa2` and three `st [pa0 + #1], pa1`, each
    /// with `moe_expand` set. The immediate is DEBIASED by one element, exactly as a load's is,
    /// so the word lands at `pa0` itself.
    #[test]
    fn the_edge_mask_stores_decode_absolute_and_debiased() {
        for (raw, data) in [(0xf0a2_0004_a000_0082u64, 2u8), (0xf0a2_0004_a000_0081, 1)] {
            let i = decode(raw);
            assert_eq!(i.group, 0x1e, "{raw:#018x}");
            assert_eq!(i.blocked, None, "{raw:#018x}");
            assert_eq!(i.op, Op::MemStore { offset_bytes: 0 }, "{raw:#018x}");
            assert!(i.dest.is_none());
            assert_eq!(i.srcs.len(), 2, "data then pointer, no register offset");
            assert_eq!((i.srcs[0].bank, i.srcs[0].index), (Bank::PrimaryAttr, data));
            assert_eq!((i.srcs[1].bank, i.srcs[1].index), (Bank::PrimaryAttr, 0));
            assert_eq!(i.pred, Predicate::Always);
        }
        // Without `moe_expand` the immediate counts whole elements.
        let raw = 0xf0a2_0004_a000_0082u64 & !(1 << 53);
        assert_eq!(decode(raw).op, Op::MemStore { offset_bytes: 4 });
        // Departures block by name: a burst, an increment mode, a narrow element.
        assert!(decode(raw | (1 << 44)).blocked.is_some_and(|b| b.contains("multi-element")));
        assert!(decode(raw | (1 << 40)).blocked.is_some_and(|b| b.contains("increment")));
        assert!(decode(raw | (1 << 36)).blocked.is_some_and(|b| b.contains("data_type")));
        assert!(decode(raw | (1 << 48)).blocked.is_some_and(|b| b.contains("data operand")));
    }
}
