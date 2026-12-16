use super::*;
use crate::ir::{
    Bank, Instr, Op, Operand, Predicate, TexLod,
};

/// Decode a group-0x50 VBW (integer bitwise / shift). The encoding is a fact from the
/// SGX543 ISA reference (group VBW): the operation is
/// `op1` (bits 61:59) + `op2` (bit 35) - AND/OR (010), XOR (011), SHL/ROL (100), SHR/ASR
/// (101); it is a scalar op on channel 0 only. Source 2 may be a register or an inline
/// immediate `src2_n | (src2_sel<<7) | (src2_exth<<14)`, and in both cases a `src2_rot`
/// rotate-left (bits 42:38) and `src2_invert` (bit 43) apply.
///
/// Emitted for: any AND/OR/XOR/SHL/SHR/ASR whose source 2 is a plain register (no rotate /
/// invert) OR an immediate (rotate/invert folded in at decode). ROL (rotate) and the
/// register-source-with-rotate/invert cases are decoded but hard-fail BLOCKED (named) until
/// wired. `op1`/`op2` come straight from the ISA; the operation on the 32-bit lane bit
/// pattern is exact.
pub(super) fn decode_grp_bitwise(word: u64, op1: u8) -> Instr {
    use crate::ir::BitwiseKind::*;
    let op2 = bits(word, 35, 35);
    let mut kind = match (op1 & 0b111, op2) {
        (0b010, 0) => And,
        (0b010, _) => Or,
        (0b011, _) => Xor,
        (0b100, 0) => Shl,
        (0b101, 0) => Shr,
        (0b101, _) => Asr,
        // (0b100, 1) => ROL - rotate; not wired (handled below by leaving kind and blocking).
        _ => And,
    };
    let is_rol = (op1 & 0b111) == 0b100 && op2 == 1;

    let predicate_raw = bits(word, 58, 56);
    let mut blocked: Option<&'static str> = None;
    if matches!(ext_predicate(predicate_raw), Predicate::Raw(_)) {
        blocked = blocked.or(Some("PN (per-instance) predicate depends on repeat state - not modeled"));
    }
    if is_rol {
        blocked = blocked.or(Some("0x50 ROL (rotate-left) not yet wired"));
    }

    // A 16-bit-lane VBW operates on the low half of the lane and masks its result to 16 bits.
    // The lane width reaches the emitter on the op itself rather than being applied here,
    // because it changes the RESULT (an overflowing shift wraps at 16 bits, not 32) and the
    // emitter is the only place that knows the destination.
    let width16 = bits(word, 34, 34) != 0;
    let lane_mask: u32 = if width16 { 0xFFFF } else { 0xFFFF_FFFF };
    let rot = bits(word, 42, 38) & if width16 { 0xF } else { 0x1F };
    let invert = bits(word, 43, 43) != 0;

    // Destination: 2-bit bank + R7 number (with reserved top-of-temp internal range).
    let dest_sel = bits(word, 33, 32) as u8;
    let dest_n = bits(word, 27, 21);
    let dest = match r7_dest_bank_index(dest_sel, dest_n) {
        Some((b, i)) => Some(Operand::plain(b, i, dest_sel)),
        None => {
            blocked = blocked.or(Some("dest operand in index mode"));
            None
        }
    };

    // >>> EITHER SOURCE CAN BE THE IMMEDIATE, and the low bits come from that source's OWN
    // register field.
    //
    // The 16-bit immediate is assembled from three fields: the naming operand's 7-bit register
    // number, a 7-bit field at 20:14, and two bits at 37:36. So `src2 = #imm` takes its low
    // seven from `src2_n` (6:0) and `src1 = #imm` takes them from `src1_n` (13:7) - which is
    // what makes it possible for the OTHER operand to still be a register, as it is in the case
    // that found this: `and dest, #8, sa[80]` in three vertex programs of a retail title, where
    // 8 is a one-bit mask and SA register 80 is exactly where that program's container table
    // puts its `g_BranchBits` uniform buffer. Two independent readings landing on one
    // instruction. The 20:14 and 37:36 halves are shared and read the same way either way.
    let assemble_imm = |low: u32| -> u32 {
        let raw_imm = low | (bits(word, 20, 14) << 7) | (bits(word, 37, 36) << 14);
        let mut v = raw_imm & lane_mask;
        if rot != 0 {
            v = ((v << rot) | (v >> ((if width16 { 16 } else { 32 }) - rot))) & lane_mask;
        }
        if invert {
            v = !v & lane_mask;
        }
        v
    };
    let src1_sel = bits(word, 31, 30) as u8;
    let src1_ext = bits(word, 49, 49) != 0;
    let src1_imm = (src1_ext && src1_sel & 3 == 2).then(|| assemble_imm(bits(word, 13, 7)));
    let s1 = if src1_ext && src1_imm.is_none() {
        match ext_source(src1_sel, bits(word, 13, 7), true) {
            Ok(o) => o,
            Err(why) => {
                blocked = blocked.or(Some(why));
                Operand::plain(Bank::Temp, 0, src1_sel)
            }
        }
    } else {
        let (b1, i1) = r7_source_bank_index(src1_sel, bits(word, 13, 7));
        Operand::plain(b1, i1, src1_sel)
    };

    // Source 2: an immediate (ext + IMMEDIATE bank) folds rotate/invert at decode; otherwise
    // a plain register (rotate/invert on a register operand are not wired -> block).
    let src2_sel = bits(word, 29, 28);
    let src2_ext = bits(word, 48, 48) != 0;
    let src2_imm = src2_ext && src2_sel == 2;
    // >>> BOTH SOURCES IMMEDIATE IS THE USSE'S LOAD-IMMEDIATE, NOT AN AMBIGUITY.
    //
    // The two immediates share the high field pair (20:14 and 37:36) and take their low seven
    // bits from their OWN register field, so they are two different constants - which is
    // exactly what the operation then combines. `or dst, #imm, #0` is how this ISA spells
    // "put a constant in an integer register": there is no integer move, and 15 of the 16
    // occurrences in one title's corpus are literally `or dst, #0, #0`, a register clear whose
    // value is 0 under any reading of the fields at all.
    //
    // The sixteenth pins the reading. It is `or o[5], #0x40, #0` in a SKINNING vertex program,
    // and the byte offset it builds indexes `UVP_SkinningMatrix` - declared in that program's
    // own parameter table as 236 vec4s, i.e. 3776 bytes. The competing reading (one immediate
    // assembled from BOTH seven-bit fields) gives 0x2000 = 8192, which is outside the buffer
    // the program declares. 0x40 is inside it. The parameter table decides it, not a picture.
    //
    // Only for the COMMUTATIVE members: a shift whose shifted value is an immediate is a
    // different question and is refused just below, as it already was.
    let both_imm = src1_imm.is_some() && src2_imm;
    if both_imm && !matches!(kind, And | Or | Xor) {
        blocked = blocked.or(Some("0x50 with BOTH sources immediate on a shift - operand order not established"));
    }
    // The emitter puts `srcs[0]` on the LEFT and the immediate on the right, so a `src1`
    // immediate can only be expressed by swapping - which is exact for the commutative members
    // and wrong for a shift. A shift whose SHIFTED value is the immediate is not observed and
    // is blocked rather than silently reversed.
    if src1_imm.is_some() && !matches!(kind, And | Or | Xor) {
        blocked = blocked.or(Some("0x50 non-commutative member (shift/rotate) with an IMMEDIATE first source - operand order not established"));
    }
    let mut srcs = Vec::new();
    let imm = if both_imm {
        // Both constants: the left one rides in on a hardware-constant operand whose table
        // entry is exactly zero (`CNST6` index 0), so the emitter's own raw-u32 path
        // materialises `0u` there and the folded value is the whole instruction. Folding into
        // ONE constant instead would need an integer load-immediate the IR does not have, and
        // inventing one to express `x OP 0` is a bigger change than using the zero the
        // constant table already provides.
        srcs.push(Operand::plain(Bank::Constant, 0, 0));
        let (a, b) = (src1_imm.unwrap_or(0), assemble_imm(bits(word, 6, 0)));
        let folded = match kind {
            And => a & b,
            Or => a | b,
            Xor => a ^ b,
            _ => a,
        };
        // The OPERATION becomes OR, because the left operand is now the constant table's
        // zero: `0 | folded` is `folded`, while `0 & folded` would be zero for every AND.
        kind = Or;
        Some(folded)
    } else if let Some(v) = src1_imm {
        // The register operand becomes the left-hand side; the immediate is the right.
        if src2_ext {
            blocked = blocked.or(Some("0x50 src2 extended bank (special/indexed) not modeled"));
        }
        let (b2, i2) = r7_source_bank_index(src2_sel as u8, bits(word, 6, 0));
        srcs.push(Operand::plain(b2, i2, src2_sel as u8));
        Some(v)
    } else if src2_imm {
        srcs.push(s1);
        Some(assemble_imm(bits(word, 6, 0)))
    } else {
        srcs.push(s1);
        if src2_ext {
            blocked = blocked.or(Some("0x50 src2 extended bank (special/indexed) not modeled"));
        }
        if rot != 0 || invert {
            blocked = blocked.or(Some("0x50 register source-2 with rotate/invert not yet wired"));
        }
        let (b2, i2) = r7_source_bank_index(src2_sel as u8, bits(word, 6, 0));
        srcs.push(Operand::plain(b2, i2, src2_sel as u8));
        None
    };

    Instr {
        op: Op::Bitwise { kind, imm, lane_bits: if width16 { 16 } else { 32 } },
        pred: ext_predicate(predicate_raw),
        dest,
        write_mask: [true, false, false, false],
        srcs,
        half_precision: false,
        raw: word,
        group: op1,
        blocked,
    }
}

/// The group-0x14 (I16MAD) index-load encoding, with every field the corpus can read masked
/// out: the register-number field [17:14], the ADDEND [6:0], and bit 54.
///
/// Every remaining bit is CONSTANT across every occurrence of the group in four titles, so the
/// corpus can say nothing about what those bits mean. Matching them all is therefore not
/// paranoia, it is the exact limit of the evidence: a group-0x14 word that differs anywhere
/// else is a different instruction and must hard-fail rather than be decoded by a rule that was
/// only ever fitted to this one.
pub(super) const I16MAD_LOAD_INDEX_WORD: u64 = 0xa08b_0946_a020_0080;

/// The fields of [`I16MAD_LOAD_INDEX_WORD`] that may vary: the source register [17:14], the
/// addend [6:0], bit 54, and - added once a fourth title's corpus was large enough to say so -
/// bits 51 and 8, [45], [34:33], [25:21] and [19:18].
///
/// >>> THE ADDED FIELDS ARE MEASURED NOT TO FEED THE INDEX, BY A CLOSURE OVER 131 GROUPS.
///
/// A football title's skinning is the case that supplies them: 51 vertex programs, 118 distinct
/// group-0x14 words, each a `LoadIndex ; IntMad ; MemLoad` triple that reads one row of a
/// `g_aMatrixPalette` bone matrix (`F32[4] x 152`, three registers a bone) off `IN.blendIndices`.
/// The ADDEND is therefore the matrix ROW, and two loads of the same addend in one program MUST
/// land on the same row whichever bone they are for.
///
/// Group the corpus's occurrences by (program, addend) and 131 groups have two or more members.
/// **Bits [25:21], [19:18], [34:33] and 45 all VARY INSIDE such a group**, so none of them can
/// contribute to the index value - if any did, the two bones' row-1 loads could not both be
/// row 1. (Read off one program directly: `#46` and `#49` are both addend 1, for source
/// registers 3 and 4, and differ in [25:21] alone - 1 against 2.)
///
/// Bits 51 and 8 are ONE FIELD, not two: over 118 distinct words they are perfectly
/// ANTI-CORRELATED, `(b8,b51) = (1,0)` on 112 and `(0,1)` on 6, with no other combination. The
/// six are the `0xa08b`/`0xa0cb` forms - the SAME MODE [`I16MAD_LOAD_INDEX_WORD`] itself is in -
/// and they carry the large addends that index an SA table (49, 44, 45, 11, 24, 30) while the
/// 112 carry the 0/1/2 of a matrix row. So the flag distinguishes what CONSUMES the index (an
/// indexed SA read against a `MemLoad`), which is decoded from the consuming instruction and
/// not from this one, and the index value is `src + addend` under both.
///
/// The arithmetic closes the way [`i16mad_addend`]'s did: three consecutive registers per bone
/// against addends that are exactly 0, 1 and 2. A hidden multiplier in any of these fields would
/// have produced rows 0, 3, 6 instead.
pub(super) const I16MAD_LOAD_INDEX_VARIABLE: u64 = (0xf << 14)
    | 0x7f
    | (1 << 55)
    | (1 << 54)
    | (1 << 51)
    | (1 << 45)
    | (0b11 << 33)
    | (0x1f << 21)
    | (0b11 << 18)
    | (1 << 8);

/// Whether `word` is the index-load encoding, comparing only the bits outside
/// [`I16MAD_LOAD_INDEX_VARIABLE`].
///
/// >>> BOTH SIDES ARE MASKED, AND THAT IS NOT COSMETIC.
///
/// This was written as `word & !VARIABLE == I16MAD_LOAD_INDEX_WORD`, which is only correct while
/// the template holds ZERO in every variable position. It did when the mask was three fields;
/// the template has [25:21] = 1 and bit 51 set, so the moment those became variable that form
/// rejected the template itself. Masking both sides says what is meant at any mask.
pub(super) fn i16mad_is_load_index(word: u64) -> bool {
    word & !I16MAD_LOAD_INDEX_VARIABLE == I16MAD_LOAD_INDEX_WORD & !I16MAD_LOAD_INDEX_VARIABLE
}

/// The index-load TEMPLATE and the mask of its variable fields, for the assembler.
///
/// Group 0x14's encoding is not in any ISA reference this project works from - the corpus is
/// the whole authority, and it establishes ONE encoding with a handful of fields that vary.
/// An assembler for it therefore cannot build a word from field definitions; it can only start
/// from the established word and change what the corpus proved may change. Handing out the
/// template and the mask says exactly that, and keeps the one statement of both in the decoder.
pub(crate) fn i16mad_load_index_template() -> (u64, u64) {
    (I16MAD_LOAD_INDEX_WORD, I16MAD_LOAD_INDEX_VARIABLE)
}

/// >>> THE FRAGMENT-PIPELINE MEMBERS OF GROUP 0xF8, AS TEMPLATES AN ASSEMBLER CAN VARY.
///
/// The two members with a real fragment effect - KILL and DEPTHF - are the one part of the
/// render rig that NO corpus program exercises end to end. 29 corpus blobs carry a `kill` and
/// all 29 are alpha tests; not one writes a fragment depth, so `DepthF`'s reference arm and the
/// rig's depth capture are checked by a Rust test and by nothing on the GPU at all. An AUTHORED
/// case closes that, and an authored case needs an encoder.
///
/// Each is given as the REAL CORPUS WORD plus a mask of the bits an assembler may change, for
/// the same reason [`i16mad_load_index_template`] is: every bit outside the mask is CONSTANT
/// wherever the member occurs, so the corpus can say nothing about what those bits mean, and
/// starting from the word that shipped is the exact limit of the evidence. A word that differed
/// elsewhere would be a different instruction.
///
/// KILL's variable field is its OWN 2-bit predicate at [42:41] - the group's ordinary
/// ExtPredicate slot is not what a KILL reads; see `decode_grp_flow`, and the alpha-test
/// closure that settles which ordering it uses.
pub(super) const KILL_WORD: u64 = 0xf930_0406_f000_070e;
pub(super) const KILL_VARIABLE: u64 = 0b11 << 41;

/// DEPTHF's variable fields are its single source operand: the bank selector at [36], its
/// extension bit at [51], and the register number at [20:14] - read DIRECT, not
/// double-register scaled, because this group carries no data-type field to select a scaling.
pub(super) const DEPTHF_WORD: u64 = 0xfb30_0000_f000_0183;
pub(super) const DEPTHF_VARIABLE: u64 = (1 << 36) | (1 << 51) | (0x7f << 14);

/// The KILL encoding: the shipped word, and the bits an assembler may vary.
pub(crate) fn kill_template() -> (u64, u64) {
    (KILL_WORD, KILL_VARIABLE)
}

/// The DEPTHF encoding: the shipped word, and the bits an assembler may vary.
pub(crate) fn depthf_template() -> (u64, u64) {
    (DEPTHF_WORD, DEPTHF_VARIABLE)
}

/// The addend the index-load encoding adds to its source on the way into the index register:
/// bits [6:0].
///
/// >>> THE POSITION OF THIS FIELD IS MEASURED, AND IT WAS A CONSTANT BEFORE IT WAS A FIELD.
///
/// It began as a hardcoded `8`, fixed by ARITHMETIC CLOSURE against one title's parameter
/// table because no bit of the instruction varied in that corpus: the six source registers hold
/// `2*k`, the indexed read that follows is `SA[i0 + 14 + r]` over two repeat iterations, and
/// the parameter table puts `sampleOffsets` (F32[2] x 36) at resource index 22 - corroborated
/// by `worldViewProj` at 0, `texCoord2offset` at 16 and `posOffset` at 18, each confirmed
/// against the instruction that reads it. `2*k + 8 + 14` is `SA[22 + 2k]` and `SA[23 + 2k]`,
/// exactly `sampleOffsets[k].xy`, and no other addend lands on the array at all.
///
/// A fourth title then supplied group-0x14 words whose ONLY difference outside the register
/// field is this low byte, and its value closes the same way in the programs that carry it:
///
///  * A particle-sprite vertex program loads the index from `2 * CornerIndex` (a
///    `PackToInt16` of the attribute followed by a 16-bit shift left) and immediately reads
///    `SA[i0 + 14]` and `SA[i0 + 15]` into two output lanes - a per-corner float2. Its low byte
///    is `0x24` = 36, which places the four entries at `SA[50..57]`, the last eight registers of
///    its DATA container (base 32, size 26, so 32..57) - a four-entry float2 table ending
///    exactly on the container's last register. The old constant 8 would have placed it at
///    `SA[22..29]`, inside `CameraRight`/`CameraUp`/`ScreenAlignment`, which are float4 uniforms
///    the same program reads by name elsewhere.
///  * The word the original closure fixed reads 8 in these bits, which is the value that
///    closure produced. A field position that reproduces an independently derived constant and
///    also lands a second title's table on its container boundary is measured, not fitted.
pub(super) fn i16mad_addend(word: u64) -> i32 {
    bits(word, 6, 0) as i32
}

/// Decode a group-0x14 (I16MAD) instruction.
///
/// The ISA reference this project works from does not carry this group's encoding - it is
/// listed among its own open questions - so the only authority is the corpus. What these
/// instructions DO is settled by what surrounds them: each loads a computed array index, and
/// each is immediately followed by a register-indirect read that uses index register 0. The
/// source register is [17:14] and the addend is [6:0] (see [`i16mad_addend`]).
///
/// >>> BIT 54 IS ALLOWED TO VARY AND ITS MEANING IS NOT KNOWN.
///
/// Two vertex programs of the same title carry this instruction in an IDENTICAL setting: the
/// same `PackToInt16` plus 16-bit shift feeding it, the same addend, the same pair of
/// register-indirect reads of `SA[i0 + 14]` and `SA[i0 + 15]` into the same two output lanes,
/// and the same container layout underneath. They differ in bit 54 and in the source register
/// number, and in nothing else. So bit 54 does not change what this instruction computes here,
/// and that is measured - from a pair that holds everything else fixed - rather than assumed.
/// What it would mean on some other encoding is not something this corpus can say, so every
/// other bit still has to match and a word that differs anywhere else hard-fails.
pub(super) fn decode_grp_i16mad(word: u64) -> Instr {
    if !i16mad_is_load_index(word) && i16mad_is_general(word) {
        return decode_i16mad_general(word);
    }
    let mut blocked = None;
    if !i16mad_is_load_index(word) {
        blocked = Some(
            "0x14 I16MAD: only the index-register load the corpus establishes is modeled - this is a different encoding, and its fields are not decodable from the corpus",
        );
    }
    // >>> THE `(b8, b51)` FLAG SAYS WHERE THE SUM GOES, AND ONE OF THE TWO ANSWERS IS NOT AN
    // >>> INDEX REGISTER AT ALL.
    //
    // The flag was already known to be one field (perfectly anti-correlated over 118 words) and
    // was read as naming only what CONSUMES the index. It names the DESTINATION:
    //
    //   * `(b8,b51) = (0,1)` - the form [`I16MAD_LOAD_INDEX_WORD`] itself is in, the particle
    //     title's, whose consumer is an INDEXED SA READ. It writes the index register, and
    //     nothing here changes for it.
    //   * `(b8,b51) = (1,0)` - a football title's skinning, 400 words, whose consumer is the
    //     `IntMad ; MemLoad` pair directly below. It writes an ORDINARY REGISTER.
    //
    // THREE INDEPENDENT CLOSURES SAY SO, and the defect they explain is that the index register
    // was written and NOTHING READ IT: 42 of that title's 54 programs with an index load had
    // ZERO indexed reads (`load_index_whose_index_register_nothing_reads`), so every one of its
    // skinned meshes computed its bone address from whatever register the consumer's `src0`
    // field happened to name. That is the shattered players.
    //
    //   1. DESTINATION. `[25:21]` equals the consuming IMAD32's `src0` register on **398 of
    //      399** pairs, and bit 33 maps to its bank on all of them under the same one-bit table
    //      (0 -> TEMP, 1 -> PRIMATTR) that group 0x15 uses for `src0` itself
    //      (`the_index_load_destination_against_its_consumer`). `[25:21]` was already known to
    //      vary inside one (program, addend) group, which is why it could not feed the index -
    //      it is the register being written.
    //   2. SOURCE. The number is SIX bits, `[19:14]`, with bit 34 for its bank on the same
    //      table - not a four-bit number under a `[19:18]` bank. Over all 400 words the six-bit
    //      reading names a register an earlier instruction WROTE every time; the old reading
    //      fails 17 (`index_load_source_readings_against_what_the_program_wrote`).
    //   3. ONE PROGRAM END TO END. `vert_90aa68a0` packs four blend indices as int16 pairs into
    //      `r[17]`/`r[18]` and extracts the two high halves into `r[15]`/`r[16]`, so its four
    //      bone indices sit in the low halves of r15, r16, r17, r18 - and its four index loads
    //      name 15, 18, 16, 17 under the six-bit reading. Under the old one they name Temp 15
    //      and OUTPUT 0, 1, 2, three registers nothing has written at that point in the stream.
    //
    // The index-register form's `* 2` PAIR SCALE does not come with it: that scale is a
    // property of addressing the register file indirectly, and this form addresses nothing -
    // its sum is an integer the IMAD32 below multiplies by the palette's row stride.
    let to_index = bits(word, 51, 51) != 0 || !crate::link::arm_on(crate::link::IDX_REGDEST_ARM);
    // The one-bit bank table group 0x15 uses for its own `src0`, which is the operand this
    // instruction's destination becomes.
    let bank1 = |sel: u32| if sel == 0 { Bank::Temp } else { Bank::PrimaryAttr };
    let (dest, srcs) = if to_index {
        // >>> THE SOURCE IS THE SAME SIX-BIT FIELD, UNDER THE SAME BANK BIT, IN BOTH FORMS.
        //
        // Closure 2 above established `[19:14]` with bit 34 for its bank over the 400 words of
        // the ORDINARY-REGISTER form, and this branch kept the older four-bit `[17:14]` with the
        // bank HARDCODED to PrimaryAttr. One instruction encoding cannot address its source two
        // ways, and the corpus says which: on every one of the seven index-register words the
        // decode tests pin, bits [19:18] are 0 and bit 34 is 1, so the six-bit reading returns
        // exactly the register the old one did - the change is STRICTLY ADDITIVE there.
        //
        // What it is not inert on is a football title's STADIUM CROWD (`vert_90b70dc0` and its
        // family), whose word differs from those seven in bit 34 ALONE (`0xa08b_0942_...`
        // against `0xa08b_0946_...`). Under the old reading it indexed the table with
        // `PrimaryAttr[0]` - the raw bits of a F16 POSITION - which lands past the end of every
        // bank and clamps to a register nothing wrote, so the scale it reads back is ZERO and
        // every fan collapses to a degenerate quad: 23 draws and 59,202 indices that rasterise
        // NOTHING, measured by `VITARS_GXM_DRAW_COVERAGE`, and empty grey seating on screen.
        // Under this reading the source is `Temp[0]`, which the instruction immediately above
        // writes with the section index - and which, under the old reading, NOTHING READ. That
        // dead computed index is the same tell that named the destination field.
        let src_n = bits(word, 19, 14) as u8;
        let sbank = bank1(bits(word, 34, 34));
        (
            // Index register 0: the read that consumes it is INDEXED1, whose index register is i0.
            Operand::plain(Bank::Index, 0, 0),
            vec![Operand::plain(sbank, src_n, bits(word, 34, 34) as u8 * 2)],
        )
    } else {
        let (dsel, ssel) = (bits(word, 33, 33), bits(word, 34, 34));
        (
            Operand::plain(bank1(dsel), bits(word, 25, 21) as u8, dsel as u8),
            vec![Operand::plain(bank1(ssel), bits(word, 19, 14) as u8, ssel as u8)],
        )
    };
    Instr {
        op: Op::LoadIndex { addend: i16mad_addend(word), to_index, stride: 1 },
        pred: Predicate::Always,
        dest: Some(dest),
        write_mask: [true, false, false, false],
        srcs,
        half_precision: false,
        raw: word,
        group: 0x14,
        blocked,
    }
}

/// The GENERAL group-0x14 encoding: every bit outside the operand fields of
/// [`decode_i16mad_general`] and the src2 negate (53), and the index-register flag (51) clear.
pub(super) const I16MAD_GENERAL_WORD: u64 = 0xa080_0840_0000_0000;
pub(super) const I16MAD_GENERAL_VARIABLE: u64 = (0x1f << 21) // dest number
    | (1 << 33) // dest bank
    | (0x3f << 14) // src0 number
    | (1 << 34) // src0 bank
    | (0x7f << 7) | (0b11 << 30) | (1 << 49) // src1 number, bank, extension
    | 0x7f | (0b11 << 28) | (1 << 48) // src2 number, bank, extension
    | (1 << 53); // src2 negate

pub(super) fn i16mad_is_general(word: u64) -> bool {
    word & !I16MAD_GENERAL_VARIABLE == I16MAD_GENERAL_WORD
}

/// Decode the GENERAL form of group 0x14: `dest = src0 * src1 +/- src2` on 16-bit operands.
///
/// >>> THE INDEX LOAD WAS ALWAYS THIS INSTRUCTION WITH TWO IMMEDIATES, AND THE FIELD THAT SAYS
/// >>> SO IS THE ONE `resolve_index_load_stride` HAD TO INFER.
///
/// Read through group 0x15's operand layout (`src1` = ext 49, bank [31:30], number [13:7];
/// `src2` = ext 48, bank [29:28], number [6:0]; ext + bank 2 = an inline immediate), every word
/// the corpus already carried is `src0 * IMM + IMM`:
///
///  * the particle index loads read `src1` = 1 (bit 7, "set in every real word") and `src2` =
///    the addend - `src * 1 + addend`, exactly the established decode;
///  * the football skinning loads read `src1` = **3** (bits 8 and 7 - the "(b8,b51)" flag was
///    bit 8 of this number) and `src2` = the matrix row - `bone * 3 + row`, the three-row stride
///    `resolve_index_load_stride` reads off the program's maximum addend. The field and the
///    inference agree on every word.
///
/// A football title's stadium tree IMPOSTORS then supply the first words with REGISTER
/// operands, and the program closes only under this reading. Its `IN.tex0.x` is a U8 packing
/// `corner * 64 + cell` (0..255 measured over 460 vertices; `quad` and `tex_offsets` are
/// four-entry corner tables, `billboard_uvs` a 64-entry cell table), `T3 = tex0.x >> 6` is the
/// corner, and the cell is fetched at `16 * pa0` after:
///
/// ```text
///   #17  0xa0a2_0842_8000_c003   pa0 = T3 * 0 - T3          (= -corner)
///   #18  0xa082_0846_a000_2004   pa0 = pa0 * 64 + pa4       (pa4 = int16(tex0.x))
/// ```
///
/// which is `tex0.x - 64 * corner` = the cell. The two words differ in their operands and in
/// BIT 53 alone, and #17 is the one whose result must be negative: read as an add it is
/// `+corner` and every corner but 0 fetches cell + 128 (past the 64-entry table). Bit 53 is
/// group 0x15's `src1_high`, but a half-select of an immediate 0 is still 0 and leaves #17 a
/// plain copy - so in this group it is the subtract.
///
/// Operands are 16-bit and sign-extended (it is a 16-bit MAD); nothing in the corpus puts a
/// value with a meaningful high half through it. The half selects of group 0x15 (56, 52) and
/// every other bit are constant here and must match, or the word blocks.
pub(super) fn decode_i16mad_general(word: u64) -> Instr {
    let mut blocked = None;
    let bank1 = |sel: u32| if sel == 0 { Bank::Temp } else { Bank::PrimaryAttr };
    let dsel = bits(word, 33, 33);
    let dest = Operand::plain(bank1(dsel), bits(word, 25, 21) as u8, dsel as u8);
    let ssel = bits(word, 34, 34);
    let src0 = Operand::plain(bank1(ssel), bits(word, 19, 14) as u8, ssel as u8);
    let mut source = |ext: bool, sel: u8, field: u32| -> Operand {
        if !ext {
            let (bank, index) = r7_source_bank_index(sel, field);
            return Operand::plain(bank, index, sel);
        }
        if sel & 3 == 2 {
            return Operand::plain(Bank::Immediate, (field & 0x7f) as u8, sel);
        }
        blocked = blocked.or(Some("0x14 I16MAD: an extended-bank source other than an immediate"));
        Operand::plain(Bank::Temp, 0, sel)
    };
    let src1 = source(bits(word, 49, 49) != 0, bits(word, 31, 30) as u8, bits(word, 13, 7));
    let src2 = source(bits(word, 48, 48) != 0, bits(word, 29, 28) as u8, bits(word, 6, 0));
    Instr {
        op: Op::IntMad16 { negate_src2: bits(word, 53, 53) != 0 },
        pred: Predicate::Always,
        dest: Some(dest),
        write_mask: [true, false, false, false],
        srcs: vec![src0, src1, src2],
        half_precision: false,
        raw: word,
        group: 0x14,
        blocked,
    }
}

/// Decode a group-0x15 IMAD32, the 32-BIT INTEGER MULTIPLY-ADD: `dest = src0 * src1 + src2`.
///
/// # The layout, and what makes it a decode rather than a reading
/// Every one of the 64 bits is accounted for, and the four reserved-zero groups (bit 47, bits
/// 41:40, bits 37:35) are checked rather than ignored - a word that sets one is a different
/// encoding and is BLOCKED, not decoded through this table.
///
/// ```text
///   63:59 opcode1 = 0x15   58:57 pred (short)     56 src0_high   54 nosched
///   53 src1_high  52 src2_high  51 dest_ext  50 end  49 src1_ext  48 src2_ext
///   47 =0  46:44 repeat  43 signed  42 saturate  41:40 =0  39:38 src2_type
///   37:35 =0  34 src0_bank  33:32 dest_bank  31:30 src1_bank  29:28 src2_bank
///   27:21 dest_n  20:14 src0_n  13:7 src1_n  6:0 src2_n        (all numbers DIRECT)
/// ```
///
/// **No operand here is double-register scaled and there is no write mask or swizzle** - the
/// instruction is scalar on the selected word. Scaling a number that is already direct reads
/// the wrong register entirely, which is the failure mode
/// [`r7_double_source_bank_index`] documents from the other direction.
///
/// # Why the bank tables are corroborated rather than assumed
/// The destination bank field goes through [`bank_rsi2`] and the src1/src2 fields through
/// [`bank_rs2`] - the tables this decoder already carried for unrelated groups, established
/// from a different source. They agree, field for field, with the layout this group was
/// extracted under. `src0` is the exception: it is a ONE-bit selector with its own table
/// (0 = TEMP, 1 = PRIMATTR) and no extension bit at all.
///
/// # What is decoded and what is blocked
/// Blocked, each naming itself, because the evidence establishes the field but not its
/// meaning: SATURATION (the clamping rule is not established, and a wrong clamp is a silently
/// wrong number), a `src2_type` other than 32-bit (the 16-bit forms exist but which of the
/// three remaining values means what does not), a REPEAT count above zero (which operands a
/// repeat increments is not established for this group), and a destination bank EXTENSION.
///
/// # The IMMEDIATE source
/// `src1` with its extension bit set and bank selector 2 is an inline literal, and the literal
/// is the 7-bit `src1_n` zero-extended - the same assembly rule the TEST group uses for its own
/// immediate. It is resolved here rather than in [`ext_source`] because how a literal is put
/// together is group-specific, which is exactly why that helper refuses it.
pub(super) fn decode_grp_imad32(word: u64) -> Instr {
    let mut blocked = None;
    let mut block = |reason: &'static str| {
        if blocked.is_none() {
            blocked = Some(reason);
        }
    };

    // The reserved bits are part of the evidence: the layout closes only because they are zero
    // on every word it was checked against, so a word that sets one is outside it.
    if bits(word, 47, 47) != 0 || bits(word, 41, 40) != 0 || bits(word, 37, 35) != 0 {
        block("0x15 IMAD32: a bit this group's layout requires to be zero is set, so this is a \
               different encoding and its fields are not established");
    }
    if bits(word, 42, 42) != 0 {
        block("0x15 IMAD32: the saturating form - the clamping rule is not established");
    }
    // >>> A REPEAT COUNT IS NO LONGER REFUSED HERE. It blocked with "which operands a repeat
    // increments is not established for this group"; a football title's own repeating IMAD32
    // establishes all four steps from what the program does with the results, and
    // `repeat_operands` carries that evidence. What it cannot establish is the SLOT NUMBERING,
    // so `unroll_repeats` refuses any state that could tell the candidates apart, and the
    // grammar only covers the inline-immediate `src1` form.
    if bits(word, 46, 44) != 0 && !imad32_src1_is_inline_immediate(word) {
        block(
            "0x15 IMAD32 repeat whose src1 is a REGISTER: the repeat grammar is established only              for the inline-immediate form, where there is no register field under src1 to step",
        );
    }
    let signed = bits(word, 43, 43) != 0;
    if bits(word, 39, 38) != 2 {
        block("0x15 IMAD32: a 16-bit source width - the group encodes one, but which of the \
               three non-32-bit selector values means what is not established");
    }

    // Destination: 2-bit bank + a 1-bit extension. Only the unextended row is established here.
    let dest_ext = bits(word, 51, 51) != 0;
    let dest = if dest_ext {
        block("0x15 IMAD32: an extended destination bank");
        None
    } else {
        match r7_dest_bank_index(bits(word, 33, 32) as u8, bits(word, 27, 21)) {
            Some((bank, index)) => Some(Operand::plain(bank, index, bits(word, 33, 32) as u8)),
            None => {
                block("0x15 IMAD32: an index-mode destination");
                None
            }
        }
    };

    // >>> `src0_high` (bit 56) SELECTS A 16-BIT HALF OF src0, and src0 is always half of a
    // packed pair. See `Op::IntMad`: across five titles' corpora every IMAD32's src0 register
    // is one a 16-bit PACK wrote, and this bit is what picks one of the two values back out.
    // The skinned meshes are the closure - four blend indices go into two registers as four
    // halves, and four IMAD32s read them back as (lo, hi, lo, hi) to fetch four bone matrices.
    // Ignoring it made all four read whole registers, so the four fetches became two, each
    // taken twice: the mesh blended the wrong bones and collapsed.
    let src0_high = bits(word, 56, 56) != 0;
    // >>> `src1_high` (bit 53) IS THE SAME SELECTOR ON THE SIBLING OPERAND, and this title's
    // skinned vertex programs are what establish it. It was zero on every word of five
    // corpora, so it blocked by name; a sixth title sets it, and refusing dropped every
    // skinned mesh in that title.
    //
    // The program says what it is. `pa[5]` is set to 64 by an immediate OR just above (a 4x4
    // bone matrix is 64 bytes), `pa[3]` is written by a 16-bit PACK of the `Index` vertex
    // attribute, and `sa[9]` holds the matrix buffer's base - so the instruction is
    // `addr = STRIDE * bone_index + base`, and the operand that must be read a HALF at a time
    // is the packed INDEX PAIR, which is `src1` here and not `src0`. Which operand the ISA
    // calls src0 is an encoding detail; the packed pair is wherever the compiler put it, and
    // the half-select rides on the operand that holds it.
    //
    // A CLEAR bit still reads the whole 32-bit register, which is what every previously
    // recompiling program did, so nothing that worked before changes. The two readings agree
    // on every value any corpus program puts through here anyway - a bone index is small and
    // its packed sibling is in the other half.
    let src1_high = bits(word, 53, 53) != 0;
    if bits(word, 52, 52) != 0 {
        block("0x15 IMAD32: src2_high (bit 52) is set - no corpus word establishes what a half-selected src2 means here");
    }

    // src0: a ONE-bit bank selector with its own table and no extension bit - and the `r`
    // row's reserved internal-register range, see `r7_src0_temp_or_pa`.
    let src0_sel = bits(word, 34, 34) as u8;
    let (src0_bank, src0_index) = r7_src0_temp_or_pa(src0_sel, bits(word, 20, 14));
    let src0 = Operand::plain(src0_bank, src0_index, src0_sel);

    // src1 / src2: a 2-bit bank selector plus an extension bit each.
    let mut source = |ext: bool, sel: u8, field: u32| -> Operand {
        if !ext {
            let (bank, index) = r7_source_bank_index(sel, field);
            return Operand::plain(bank, index, sel);
        }
        if sel & 3 == 2 {
            // IMMEDIATE: the 7-bit number IS the literal, zero-extended.
            return Operand::plain(Bank::Immediate, (field & 0x7f) as u8, sel);
        }
        match ext_source(sel, field, true) {
            Ok(o) => o,
            Err(reason) => {
                block(reason);
                Operand::plain(Bank::Temp, 0, sel)
            }
        }
    };
    let src1 = source(bits(word, 49, 49) != 0, bits(word, 31, 30) as u8, bits(word, 13, 7));
    let src2 = source(bits(word, 48, 48) != 0, bits(word, 29, 28) as u8, bits(word, 6, 0));

    if dest.is_none() {
        // A blocked destination still has to produce a well-formed instruction for the
        // listing; the block above is what stops it being emitted.
        return Instr {
            op: Op::IntMad { signed, bits: 32, src0_high, src1_high },
            pred: short_predicate(bits(word, 58, 57)),
            dest: None,
            write_mask: [true, false, false, false],
            srcs: vec![src0, src1, src2],
            half_precision: false,
            raw: word,
            group: 0x15,
            blocked,
        };
    }

    Instr {
        op: Op::IntMad { signed, bits: 32, src0_high, src1_high },
        pred: short_predicate(bits(word, 58, 57)),
        dest,
        // Scalar: this group carries no write mask, so it writes the one word it names.
        write_mask: [true, false, false, false],
        srcs: vec![src0, src1, src2],
        half_precision: false,
        raw: word,
        group: 0x15,
        blocked,
    }
}

/// The bank a group-0x1a `src0` names: a ONE-bit selector at 34 widened by this group's own
/// extension bit at 47.
///
/// | ext | sel 0 | sel 1 |
/// |---|---|---|
/// | 0 | TEMP | PRIMATTR |
/// | 1 | OUTPUT | SECATTR |
///
/// Group 0x15 has the unextended row and no extension bit at all (its bit 47 is a reserved
/// zero); 0x1a is the only member of the integer multiply-add family that carries one, which is
/// what lets its `src0` reach the SECATTR bank where a uniform POINTER lives.
pub(super) fn imad_step_src0_bank(ext: bool, sel: u32) -> Bank {
    match (ext, sel & 1) {
        (false, 0) => Bank::Temp,
        (false, _) => Bank::PrimaryAttr,
        (true, 0) => Bank::Output,
        (true, _) => Bank::SecondaryAttr,
    }
}

/// Decode a group-0x1a instruction: ONE STEP of a 32-bit integer multiply-add.
///
/// # The layout
/// ```text
///   63:59 opcode1 = 0x1a   58:56 pred (extended, 3 bits)   55 don't care   54 nosched
///   53:52 sn (step selector)  51 dest_ext  50 end  49 src1_ext  48 src2_ext  47 src0_ext
///   46:44 repeat  43:42 =0  41 signed  40 neg_src1  39 neg_src2  38:35 =0
///   34 src0_bank  33:32 dest_bank  31:30 src1_bank  29:28 src2_bank
///   27:21 dest_n  20:14 src0_n  13:7 src1_n  6:0 src2_n        (all numbers DIRECT)
/// ```
/// Two independent references agree on it: the opcode-map wiki's own encoding table for this
/// group (which gives the 5-bit opcode, the 3-bit predicate at 58:56, "bit 53 set produces an
/// invalid instruction", the step selector at 52 with its two values `s0`/`s1`, and the
/// signedness at 41), and the distilled integer-multiply-add field spec, which additionally
/// names the bank/number fields and the extension bits. Every bit of every word in the corpus
/// is accounted for by it, with all four reserved-zero groups reading zero.
///
/// # What `sn` selects, and why this reading rather than its rivals
/// Group 0x1a always appears as an ADJACENT PAIR - `sn = 0` then `sn = 1` - and never alone:
/// nine pairs, eighteen words, three vertex programs. In every pair the two words carry the
/// SAME `src0` and `src1`, and the second's `src2` is the first's DESTINATION. Read as the two
/// halves of a 16x32 multiplier building a 32x32 product,
///
/// ```text
///   sn = 0:  dest = src0 * (src1 & 0xffff) + src2
///   sn = 1:  dest = (src0 * (src1 >> 16)) << 16 + src2
/// ```
///
/// the pair sums to exactly `src0 * src1 + src2`, and every instruction in it does real work.
///
/// # >>> WHICH SOURCE IS THE 16-BIT ONE: `src1`
/// SGX543 builds a 32-bit multiply-add as two `32x16+32` steps (the vendor feature is named for
/// exactly that), and a PAIR has the same value whichever source feeds the 16-bit input - so
/// only a LONE step says which. This read `src0` halved until the evidence below; the old
/// reading is `VITARS_GXP_IMA32_STEP_SRC0=1`.
///
/// * THE IMMEDIATE. Only `src1`/`src2` have an inline-literal row in this group (the vendor
///   compiler's own source-bank table for the instruction allows the extended banks on src0 and
///   the immediate-capable ones on src1/src2), and every lone step in every corpus and capsule
///   on disk is `variable * #imm` with the literal in `src1` (`index * 32`, `off * 4`,
///   `x * 16`, a vertex program's `t * 16`). A compiler that spends ONE step on
///   `variable * constant` must have put the constant - the operand it KNOWS fits 16 bits - in
///   the 16-bit slot.
/// * THE UNDEFINED HIGH HALVES. In both fragment programs that carry lone steps, the operand the
///   `src1` reading truncates is one whose HIGH half the program never defines: a 16-bit
///   `pack`/`pack.int.copy` writes only the low half of the register and leaves the high half
///   holding the float the register held before (a window y coordinate; a uniform stride's
///   float bits). The operand it reads WHOLE is one the program made a clean 32-bit value on
///   purpose - `int16(stride) * 2 >> 1` zero-extends it, an `& 0xff` mask, a step's own
///   result. Under the `src0` reading the same products are garbage in their high bits and only
///   look plausible after the NEXT step drops all but 16 bits of them.
/// * THE PICTURE. A depth-reconstruct pass loads 4x4 blocks of a 960x544 target at
///   `(960*y + x) * 32` through `index * #32` lone steps; past row 68 the index exceeds 16 bits.
///   Read with `src0` halved its output is the frame's top half twice; with `src1` halved it is
///   one undistorted quarter-resolution image of the whole frame.
///
/// Two rival readings were considered and one of them is REFUTED outright:
///
/// * "`sn` selects the low / HIGH 32 bits of a 64-bit product" is refuted by the corpus. One
///   pair's two words share a destination that the very next instruction uses as a memory
///   ADDRESS, so the second write cannot be the (zero) high word; another pair's `sn = 1`
///   writes the loop counter its own `sn = 0` read, so a high word there would zero the counter
///   and the loop would never terminate.
/// * "`sn = 1` simply delivers `src2` to the destination" survives arithmetically - it gives the
///   same final value on every word here - but it cannot explain the encoding the compiler
///   chose. Where the pair's destination is ALSO its `src0` (the loop-counter increment), the
///   first step writes a scratch register and only the second writes the counter; where the
///   destination and `src0` are different registers, both steps write the destination directly.
///   That is precisely the constraint the two-halves reading imposes - step 1 still needs the
///   unmodified `src0`, so step 0 may not clobber it - and it is no constraint at all under the
///   "deliver src2" reading, which would also make one of the two words in every pair a no-op
///   the compiler had no reason to emit.
///
/// The residual ambiguity is confined to the value the FIRST step leaves behind, and the
/// pairing check in [`crate::usse`] is what keeps it confined: a group-0x1a instruction that is
/// not part of a well-formed pair is BLOCKED, so the only shape this decoder ever emits is the
/// one on which every surviving reading agrees.
///
/// # What is blocked
/// Named individually, because each is a field this corpus establishes the position of and not
/// the meaning of: a SIGNED step (which half carries the sign is not established, and the
/// corpus is entirely unsigned), a negated source, an index-mode destination, `sn` values 2 and
/// 3 (the wiki calls a set bit 53 an invalid instruction), and any word that sets one of the
/// reserved-zero groups.
pub(super) fn decode_grp_imad32_step(word: u64) -> Instr {
    let mut blocked = None;
    let mut block = |reason: &'static str| {
        if blocked.is_none() {
            blocked = Some(reason);
        }
    };

    if bits(word, 43, 42) != 0 || bits(word, 38, 35) != 0 {
        block(
            "0x1a IMAD32-STEP: a bit this group's layout requires to be zero is set, so this is \
             a different encoding and its fields are not established",
        );
    }
    if bits(word, 53, 53) != 0 {
        block("0x1a IMAD32-STEP: bit 53 is set - the reference calls that an invalid instruction");
    }
    if bits(word, 46, 44) != 0 {
        block(
            "0x1a IMAD32-STEP: a repeat count above zero - which operands a repeat increments is \
             not established for this group",
        );
    }
    // >>> THE SIGNED FORM IS EMITTED, AND THE SIGN RULE DOES NOT HAVE TO BE ESTABLISHED.
    //
    // This blocked with "which of the two steps carries the sign of src0 is not established, and
    // no word in the corpus is signed". The second half of that premise died when a football
    // title's corpus arrived: 20 of its 126 group-0x1a occurrences set bit 41. The first half
    // turns out not to matter, for two independent reasons.
    //
    // ARITHMETIC. A pair emits, in u32 wrapping arithmetic,
    // `((x >> 16) * y) << 16 + (x & 0xffff) * y + src2`, and the `<< 16` discards everything the
    // high product carries above bit 15, so that sum is exactly `x * y + src2` modulo 2^32.
    // Two's-complement multiplication agrees on the LOW 32 BITS whether its operands are read as
    // signed or unsigned, so the value the PAIR produces is the same under either reading - and
    // the pair's net value is the only thing `validate_imad_step_pairs` lets this group emit.
    //
    // CORPUS. In every one of the 10 signed pairs, across 6 programs, the guest MASKS `src0`
    // WITH `& 0xffff` one to four instructions earlier (`vert_90b2d9c0` #3 against the pair at
    // #6/#7, `vert_8e97f0e0` #2 against #3/#4, and so on). A value the program has just reduced
    // to 16 unsigned bits has a ZERO high half, so the high step contributes nothing and the low
    // step is the whole product - on every word that exists the sign question is not merely
    // confined, it is vacuous.
    //
    // All 57 well-formed pairs AGREE on bit 41 across both steps, so the flag is a property of
    // the PAIR rather than of one half of it - which is what "which of the two steps carries
    // the sign" was really asking, and the answer is "both, always".
    let signed = bits(word, 41, 41) != 0;
    if bits(word, 40, 40) != 0 || bits(word, 39, 39) != 0 {
        block(
            "0x1a IMAD32-STEP: a negated source operand - the field is established but its \
             interaction with the half-selected step is not",
        );
    }
    let high_half = bits(word, 52, 52) != 0;

    // Destination: a 2-bit bank plus its extension. Only the unextended row is established
    // here, exactly as in the sibling group.
    let dest = if bits(word, 51, 51) != 0 {
        block("0x1a IMAD32-STEP: an extended destination bank");
        None
    } else {
        match r7_dest_bank_index(bits(word, 33, 32) as u8, bits(word, 27, 21)) {
            Some((bank, index)) => Some(Operand::plain(bank, index, bits(word, 33, 32) as u8)),
            None => {
                block("0x1a IMAD32-STEP: an index-mode destination");
                None
            }
        }
    };

    // src0: a one-bit bank selector WITH an extension bit, which group 0x15 does not have.
    let src0_sel = bits(word, 34, 34);
    let src0_bank = imad_step_src0_bank(bits(word, 47, 47) != 0, src0_sel);
    let src0_n = bits(word, 20, 14);
    let src0 = if matches!(src0_bank, Bank::Temp) && (124..=127).contains(&src0_n) {
        Operand::plain(Bank::Internal, internal_base(src0_n - 124), src0_sel as u8)
    } else {
        Operand::plain(src0_bank, r7_reg_index(src0_n), src0_sel as u8)
    };

    // src1 / src2: a 2-bit bank selector plus an extension bit each, the same rows the sibling
    // group reads, including the inline-literal one.
    let mut source = |ext: bool, sel: u8, field: u32| -> Operand {
        if !ext {
            let (bank, index) = r7_source_bank_index(sel, field);
            return Operand::plain(bank, index, sel);
        }
        if sel & 3 == 2 {
            return Operand::plain(Bank::Immediate, (field & 0x7f) as u8, sel);
        }
        match ext_source(sel, field, true) {
            Ok(o) => o,
            Err(reason) => {
                block(reason);
                Operand::plain(Bank::Temp, 0, sel)
            }
        }
    };
    let src1 = source(bits(word, 49, 49) != 0, bits(word, 31, 30) as u8, bits(word, 13, 7));
    let src2 = source(bits(word, 48, 48) != 0, bits(word, 29, 28) as u8, bits(word, 6, 0));

    Instr {
        op: Op::IntMadStep { signed, high_half },
        pred: ext_predicate(bits(word, 58, 56)),
        dest,
        // Scalar: this group carries no write mask, so it writes the one word it names.
        write_mask: [true, false, false, false],
        srcs: vec![src0, src1, src2],
        half_precision: false,
        raw: word,
        group: 0x1a,
        blocked,
    }
}

/// Decode a group-0x40 VPCK (pack / unpack / format-convert). The encoding is a fact from
/// the SGX543 ISA reference (group VPCK): `src_fmt`
/// (bits 43:41) and `dest_fmt` (40:38) pick source/dest formats (0=U8 1=S8 2=O8 3=U16
/// 4=S16 5=F16 6=F32 7=C10); four 2-bit component selectors form the source swizzle; the
/// direct 4-bit `dest_mask` (37:34) selects written channels.
///
/// Only the value-preserving FLOAT<->FLOAT subset (F16/F32 on both sides) is emitted: it is a
/// swizzled copy `dest = src1` (no cycling for float->float, per the ISA note) that preserves
/// the NUMBER while changing its STORAGE WIDTH. The two formats are independent fields, so the
/// source is read at `src_fmt`'s precision and the destination written at `dest_fmt`'s -
/// carried as `Op::Pack { src_half }` next to the instruction's `half_precision`. Collapsing
/// them into one precision makes an F16->F32 unpack read its source as a 32-bit float, which
/// yields a denormal rather than the value. The integer<->float NORMALIZED conversions (the `scale`
/// bit path) and the C10/O8 packed formats change the stored value and depend on a packed
/// representation this model does not carry, so they are decoded but hard-fail BLOCKED
/// (named) rather than guessed. src1 is double-register (float source), so the scalarised
/// contiguous lanes naturally span the adjacent register a two-source gather would use.
/// WHICH BIT OF A PACK WORD CARRIES COMP0'S HIGH SELECTOR BIT, for a source format.
///
/// Stated ONCE because both the decoder and [`crate::usse::asm::pack`] need it and a second
/// transcription is how they came to disagree: the assembler wrote the bit at 1 for every
/// non-F32 format while the decoder had moved format 3 to bit 7, so the assembler could not
/// express `comp0` of 2 or 3 for a 16-bit source AT ALL - its own round-trip check refused
/// every such word, which reads as "the encoding cannot say this" and is not what was wrong.
/// Nothing caught it because no authored case had ever asked for that selector.
///
/// See the note in [`decode_grp_pack`] for how the assignment was measured over ten corpora.
pub(crate) fn pack_comp0_high_bit(src_fmt: u32) -> u32 {
    let from_bit7 =
        src_fmt == 6 || (src_fmt == 3 && crate::link::arm_on(crate::link::PACK_COMP0_ARM));
    if from_bit7 { 7 } else { 1 }
}

/// The register field a pack's EXTENDED-bank `src1` hands [`ext_source_r6`]: bits 13:8, or - for
/// the SPECIAL row of a source format whose component selector does not spend bit 7, with a
/// field of 32 or more - the seven-bit number `(13:8 << 1) | bit 7`, the same doubled-plus-low-bit
/// numbering the ordinary row of those formats already reads (see the bit-7 note in
/// [`decode_grp_pack`]).
///
/// >>> THE SIX-BIT FIELD CANNOT HOLD THE GLOBAL FLAG, SO A SPECIAL ROW READ AS SIX BITS CAN
/// >>> NEVER NAME A HARDWARE REGISTER. Bit `0x40` is what splits SPECIAL into FPCONSTANT and
/// GLOBAL, and a number below 64 never has it. MEASURED on a shooter's edge-mask fragment
/// program, whose secondary runs `pack.u8 sa[1] <- special(field 53, bit 7 set).y`, masks it to
/// a byte, multiplies by 16 - and its next instruction masks `GLOBAL[43]` (`TILEXY`) to its LOW
/// byte, which the primary also multiplies by 16 and adds to `QUADRANTX`. Read as six bits the
/// pack is FPCONSTANT[53], a ZERO, so the program spends three instructions building a constant
/// zero; read as seven it is 107 = `0x40 | 43`: byte 1 of the same `TILEXY`, the Y half of the
/// pair whose X half the next instruction takes.
///
/// Fields below 32 keep the six-bit reading. There the two readings differ only in WHICH
/// constant they name (field 15 is FPCONSTANT[15] one way and [30]/[31] the other), the retail
/// programs that read field 15 were settled on the six-bit one, and this program says nothing
/// about them - so they are not moved by it. Over the three corpora at hand (760 blobs) no other
/// blob's WGSL changes.
pub(super) fn pack_ext_special_field(word: u64, src1_sel: u8, src_fmt: u32) -> u32 {
    let six = bits(word, 13, 8);
    if src1_sel & 3 == 1 && pack_comp0_high_bit(src_fmt) != 7 && six >= 32 {
        (six << 1) | bits(word, 7, 7)
    } else {
        six
    }
}

/// For each destination lane of a 0x40 VPCK, the component-select SLOT it reads (`None` for a
/// lane the mask leaves alone). Facts from docs-re/usse-spec-vpck-selectors.md:
///
/// * POSITIONAL - enabled lane i reads slot i - when both formats are float (F16/F32, any mix),
///   or when `scale` is set and either format is U8 (code 0; S8 and O8 do not count).
/// * One CYCLING case: either format U8 with all four lanes enabled (which occurs only with
///   `scale` clear) - lane i reads slot `i mod 2`.
/// * IN ORDER otherwise - the k-th enabled lane reads slot k, and slots past the enabled count
///   are ignored.
pub(crate) fn pack_lane_slots(src_fmt: u32, dest_fmt: u32, scale: bool, mask: [bool; 4]) -> [Option<usize>; 4] {
    let is_float = |f: u32| f == 5 || f == 6;
    let u8_side = src_fmt == 0 || dest_fmt == 0;
    let mut out = [None; 4];
    let mut k = 0;
    for c in 0..4 {
        if !mask[c] {
            continue;
        }
        out[c] = Some(if (is_float(src_fmt) && is_float(dest_fmt)) || (scale && u8_side) {
            c
        } else if u8_side && mask == [true; 4] {
            c % 2
        } else {
            k
        });
        k += 1;
    }
    out
}

pub(super) fn decode_grp_pack(word: u64) -> Instr {
    let src_fmt = bits(word, 43, 41);
    let dest_fmt = bits(word, 40, 38);
    let predicate_raw = bits(word, 58, 56);
    let mut blocked: Option<&'static str> = None;
    if matches!(ext_predicate(predicate_raw), Predicate::Raw(_)) {
        blocked = blocked.or(Some("PN (per-instance) predicate depends on repeat state - not modeled"));
    }
    // Float formats are F16 (5) and F32 (6). Only float<->float is a value-preserving copy.
    let is_float = |f: u32| f == 5 || f == 6;
    // The integer destination formats, as (width, signed): U8, S8, U16, S16. O8 (2) and C10 (7)
    // are packed representations this model does not carry and stay blocked.
    let int_dest = match dest_fmt {
        0 => Some((8u8, false)),
        1 => Some((8u8, true)),
        3 => Some((16u8, false)),
        4 => Some((16u8, true)),
        _ => None,
    };
    // `scale` (bit 18) selects the NORMALIZED conversion - integer 0..max mapped to float 0..1
    // and back. Clear, it is a plain truncating numeric cast, which is what a shader computing
    // an ARRAY INDEX in float and then indexing with it uses.
    let scale = bits(word, 18, 18) != 0;
    let float_to_int = is_float(src_fmt) && int_dest.is_some() && !scale;
    // The mirror direction: an INTEGER source widened to a float destination, `scale` clear.
    // Same reading as `float_to_int` - a plain numeric cast, not a normalize.
    //
    // >>> THE 8-BIT WIDTHS ARE IN, and what let them in was not a new rule but the model
    // finding it already had the packing. This was restricted to 16 bits because "an 8-bit
    // integer source would be a quarter of a register and no part of this model carries
    // that" - which was wrong: `Instr::source_packed_bytes` has described an operand as four
    // channels in ONE register since the `fx8` combiner ops needed it, and every span
    // computation asks it. A football title's fragment secondaries read four selectors off
    // ONE register and the primary stream dots the four results together, which is what
    // establishes that a byte selector counts BYTES within the register rather than
    // registers - see [`Op::PackFromInt`].
    let int_src = match src_fmt {
        0 => Some((8u8, false)),
        1 => Some((8u8, true)),
        3 => Some((16u8, false)),
        4 => Some((16u8, true)),
        _ => None,
    };
    let int_to_float = int_src.is_some() && is_float(dest_fmt) && !scale;
    // An INTEGER OF THE SAME WIDTH on BOTH sides with `scale` clear converts nothing: it is a
    // swizzled copy of elements, and the elements are the packing this model already carries at
    // both ends (`Dest::store_raw_half` / `Dest::store_raw_byte` write one, `Op::PackFromInt`
    // reads one). Signedness is not consulted because at equal widths the bit pattern does not
    // depend on it. The 16-bit form is the single largest blocked pack word in one title's
    // fragment corpus - NINE of its eleven distinct blocked words are `U16->U16 scale=0`, and
    // nothing about them was ever unmodeled. The byte form is the same statement one width
    // down, and the football title emits two of them (a byte broadcast, `sa[2]` bytes 1 and 2
    // both from `sa[0]` byte 0).
    //
    // A MIXED width - U8 into U16, say - is NOT this: it is a widening convert, and which end
    // of the destination element it lands in is not established. It stays blocked below.
    let int_dest_width = match dest_fmt {
        0 | 1 => Some(8u8),
        3 | 4 => Some(16u8),
        _ => None,
    };
    // A MIXED integer width with `scale` clear is the same plain cast at a different element
    // width - see `Op::PackIntCopy`'s `dest_bits` for the reading and the measurement.
    let int_copy = match (int_src, int_dest_width) {
        (Some((sw, signed)), Some(dw)) if !scale => Some((sw, dw, signed)),
        _ => None,
    };
    // The NORMALIZED U8 conversions, both directions. U8 is format 0, and it is the one
    // normalized width this model can represent exactly: a register read and written as four
    // `byte/255` channels is `Prec::Fx8`, which already exists for the SOP2M combiner. So
    // these are emitted rather than blocked - see `Op::PackUnorm8`. The other normalized
    // widths (S8/U16/S16) have no such representation and stay blocked below.
    let unorm8_from_float = scale && is_float(src_fmt) && dest_fmt == 0;
    let unorm8_to_float = scale && src_fmt == 0 && is_float(dest_fmt);
    // The OTHER normalized float->integer widths (S8, U16, S16): the value is scaled into the
    // integer's range and stored as its bit pattern, exactly where the truncating cast stores
    // one - see `Op::PackToInt::norm`. U8 is the fx8 path above.
    let norm_from_float = scale && is_float(src_fmt) && int_dest.is_some() && dest_fmt != 0;
    // ...and their inverse, an S8/U16/S16 source NORMALIZED to a float - see
    // `Op::PackFromInt::norm`. U8 is the fx8 path above.
    let norm_to_float = scale && int_src.is_some() && is_float(dest_fmt) && src_fmt != 0;
    // A C10 source (format 7) widened to a float with `scale` set - three signed 8.8-fraction
    // fields in ONE register; see `Op::PackFromC10` for the measurement. `scale` clear and the
    // float->C10 direction occur in no corpus and stay blocked.
    let c10_to_float = scale && src_fmt == 7 && is_float(dest_fmt);
    if (!is_float(src_fmt) || !is_float(dest_fmt))
        && !float_to_int
        && !int_to_float
        && !norm_to_float
        && !c10_to_float
        && !unorm8_from_float
        && !unorm8_to_float
        && !norm_from_float
        && int_copy.is_none()
    {
        blocked = blocked.or(Some("0x40 pack non-float<->float conversion (int-normalize / C10 / O8) not modeled"));
    }
    // A DESTINATION in an extended bank stays blocked: the extension row for a destination is
    // SECATTR/SPECIAL/INDEX/INDEXED2, none of which this group's emit models.
    if bits(word, 51, 51) != 0 {
        blocked = blocked.or(Some("0x40 pack extended-bank DESTINATION (secattr/special/indexed) not modeled"));
    }

    // Destination: 2-bit bank + R7 number (with reserved top-of-temp internal range).
    let dest_sel = bits(word, 33, 32) as u8;
    let dest_n = bits(word, 27, 21);
    let dest = match r7_dest_bank_index(dest_sel, dest_n) {
        Some((b, i)) => Some(Operand::plain(b, i, dest_sel)),
        None => {
            blocked = blocked.or(Some("dest operand in index mode"));
            None
        }
    };

    // Source 1 (float source => double-register, direct number). The component selectors
    // form the source swizzle (no cycling for float->float). comp0's high bit is comp0_sel_
    // bit1 (bit 7) for an F32 source, else the low bit of src2_n (bit 1).
    let src1_sel = bits(word, 31, 30) as u8;
    // SIX-bit field: bit 7 is the F32 source's comp0 selector high bit, so this operand is R6
    // (double-register), unlike the R7 destination above. Cross-checked on a real fragment
    // whose F32->F16 fog pack reads field 4 -> register 8, exactly the pa_base the container's
    // Fog interpolant descriptor accumulates to.
    //
    // >>> ...UNLESS ITS BANK-EXTENSION BIT IS SET, in which case the row is
    // INDEXED1/SPECIAL/IMMEDIATE/INDEXED2 and the number is NOT doubled (spec A.3). This used
    // to block the whole instruction, and what it was blocking is a real and common operand: a
    // retail title's fragment SECONDARY programs read `SPECIAL` field 15 with bit 0x40 clear,
    // i.e. FPCONSTANT[15]. Read through the ordinary row that came out as `sa[30]` - a register
    // three times past the 10 its container declares - and the linker refused the pair for
    // reading past its uniform buffer. MEASURED: three programs of that title's corpus read
    // exactly that operand, with uniform buffers of 10, 6 and 10 registers, which is the
    // signature of a CONSTANT rather than an offset into anything.
    let src1_ext = bits(word, 49, 49) != 0;
    let (b1, i1) = if src1_ext {
        // The extended row's own number, undoubled for SPECIAL and IMMEDIATE - `ext_source`
        // splits SPECIAL into FPCONSTANT/GLOBAL on bit 0x40 exactly as every other group's
        // operands do. The two INDEXED rows ARE doubled, because a six-bit field cannot hold a
        // seven-bit indexed number and an R6 operand's number is doubled anyway - see
        // [`ext_source_r6`]. (The six-bit field also doubles the INDEX - its whole address is
        // in register pairs, where a seven-bit VBW field's is in registers; see
        // `crate::ir::indexed_index_scale`. No program in any corpus reads one load through
        // both widths, so "one address" across the two was never measured.)
        match ext_source_r6(src1_sel, pack_ext_special_field(word, src1_sel, src_fmt)) {
            Ok(o) => (o.bank, o.index),
            Err(why) => {
                blocked = blocked.or(Some(why));
                (Bank::Temp, 0)
            }
        }
    } else {
        r6_source_bank_index(src1_sel, bits(word, 13, 8))
    };
    // >>> COMP0'S HIGH SELECTOR BIT IS BIT 7 FOR THE 16-BIT SOURCE FORMAT TOO, NOT JUST F32.
    //
    // It was bit 7 for `src_fmt == 6` and bit 1 for everything else, which left a 16-bit
    // source's selector unable to reach components 2 and 3 at all - and a 16-bit operand's
    // components 2 and 3 are the NEXT REGISTER's two halves, so the whole upper half of every
    // such operand was unaddressable. A football title spends it:
    //
    //   `0x408106c421e00901`  ->  r[15].lo = r[18].hi    field 9, bit 7 clear, comp0 = 1
    //   `0x408106c422000881`  ->  r[16].lo = r[1?].hi    field 8, bit 7 SET
    //
    // Two words of one program, identical but for bits 8 and 7 and the destination. The program
    // packs four blend indices as int16 pairs into `r[17]`/`r[18]` and extracts the two HIGH
    // halves so all four sit in a low half, so the second must read `r[17]` - which only
    // comp0 = 3 reaches (field 8 -> register 16, component 3 -> register 17, high half). Under
    // the old reading comp0 was 1 and it read `r[16]`, a register nothing in the program has
    // written.
    //
    // WHICH BIT BELONGS TO WHICH FORMAT IS MEASURED, not assumed, over ten corpora
    // (`pack_comp0_high_bit_candidates_by_source_format`): for `src_fmt` 3 bit 1 is NEVER set
    // and bit 7 is (62 words), for `src_fmt` 5 bit 7 is NEVER set and bit 1 is (381), and
    // `src_fmt` 6 already used bit 7. So format 3 is the F32 format's sibling here, format 5
    // keeps bit 1, and no other format's words move: every one outside 3 and 6 has bit 7 clear.
    //
    // A SECOND READING FITS THE SAME WORDS - bit 7 as the register number's LOW bit, making the
    // field seven bits - and on this corpus the two are INDISTINGUISHABLE: every word that sets
    // bit 7 writes only channel x, where "component 0 steps one register" and "the register
    // steps one" are the same operand. This one is chosen because it does not touch the
    // register number, so a word with bit 7 clear cannot move under it at all.
    let comp0_bit = pack_comp0_high_bit(src_fmt);
    let comp0_hi = bits(word, comp0_bit, comp0_bit);
    let c0 = ((comp0_hi << 1) | bits(word, 0, 0)) as u8;
    let c1 = bits(word, 17, 16) as u8;
    let c2 = bits(word, 15, 14) as u8;
    let c3 = bits(word, 20, 19) as u8;
    // >>> AND WHERE BIT 7 IS NOT A COMPONENT BIT, IT IS THE REGISTER NUMBER'S LOW BIT.
    //
    // The "second reading" above, now DISTINGUISHED: a skinned vertex program unpacks its U8
    // bone weights with `0x4081018ca0050280` / `0x4081018ca6470282` - field 2, bit 7 SET, two
    // lanes each, bytes [0,1] then [2,3]. Read as field 2 alone that is pa4: the BONE INDICES,
    // whose lane 0 the instruction before has just overwritten with the normal's z. Read with
    // bit 7 as the low bit it is pa5, the register the container binds `bone_weights` to.
    // MEASURED: with pa4 every skinned vertex was blended by a float's bytes and the character
    // drew as a silhouette trailing a spike to the origin. Formats that spend bit 7 on the
    // selector (see `pack_comp0_high_bit`) are untouched, and in every other format no corpus
    // word before this one set it.
    let i1 = if comp0_bit != 7 && !src1_ext && b1 != Bank::Indexed && bits(word, 7, 7) != 0 {
        i1 + 1
    } else {
        i1
    };
    let mut s1 = Operand::plain(b1, i1, src1_sel);
    s1.swizzle = [c0, c1, c2, c3];
    // >>> AN INDEXED SOURCE CARRIES NO SWIZZLE - ITS COMPONENTS ARE CONSECUTIVE.
    //
    // The extended row spends the operand's low bits on the indexed BANK and NUMBER (a seven-bit
    // number in a six-bit field, which is why an indexed offset is always even), and what is
    // left in the component-selector positions is not a selector. Two things say so:
    //
    //  * THE POPULATION IS CONSTANT. `indexed_source_swizzles` over every captured corpus finds
    //    exactly three indexed operand shapes, and EVERY two-lane VPCK among them - 28 of them
    //    in one title's corpus, 12 in another capture of the same title, none anywhere else -
    //    decodes to the same `[0, 3]`. A real selector field varies; the non-indexed two-lane
    //    packs beside them carry `[0,1]`, `[2,3]`, `[1,0]`, `[0,0]`, `[0,2]`, `[2,1]`.
    //  * THE REPEAT WOULD NOT TILE. These packs come in a REPEAT whose source advances by TWO
    //    registers per iteration and which writes two lanes per iteration. Reading components
    //    0 and 3 makes consecutive iterations read `+12,+15` then `+14,+17` - overlapping, and
    //    running off the end of the eight-entry corner table the last iteration must land in.
    //    Consecutive reads tile it exactly: `+12,+13` then `+14,+15`.
    //
    // See `wgsl::emit_load_index` and `the_indexed_corner_table_closes_only_when_the_index_    // counts_register_pairs` for the table this completes.
    if s1.bank == Bank::Indexed {
        s1.swizzle = [0, 1, 2, 3];
        // The operand is rebuilt from `(bank, index)` above, so the six-bit row's pair flag
        // (`ext_source_r6`) has to be restated: this field is double-register scaled too.
        s1.bank_sel |= crate::ir::INDEXED_PAIRS;
    }
    // >>> WHICH SELECTOR SLOT A DESTINATION LANE READS - see `pack_lane_slots`, and the spec
    // docs-re/usse-spec-vpck-selectors.md. Stored here as a CHANNEL-aligned swizzle (lane i's
    // own selector in slot i), the form every reader of `swizzle[c]` already takes - the
    // emitter, the reference interpreter and the register-span analysis - so the rule lives in
    // one place.
    //
    // MEASURED: a foliage G-buffer program packs its normal with `pack.int o.xy <- pa2.[0,1]`
    // then `pack.int o.zw <- pa2.[2,3,0,0]` (F16 -> S8, normalized). Read by channel, z and w
    // took slots 2 and 3 (both 0) and wrote normal.x twice - sixteen of one scene's G-buffer
    // programs lit their surfaces with a normal whose z was its x. The rule is NOT "only
    // float-to-float is positional": a colour pass-through packs its alpha with
    // `pack.unorm8 o.w <- c.[0,0,0,3]` (F16 -> U8, normalized) and means c.w - the U8 +
    // scale case is positional too.
    if s1.bank != Bank::Indexed {
        let mask = write_mask4(bits(word, 37, 34));
        let sel = s1.swizzle;
        for (c, slot) in pack_lane_slots(src_fmt, dest_fmt, bits(word, 18, 18) != 0, mask).into_iter().enumerate() {
            if let Some(slot) = slot {
                s1.swizzle[c] = sel[slot];
            }
        }
    }

    // >>> A 32-BIT SOURCE IS A REGISTER PAIR, SO COMPONENTS 2 AND 3 COME FROM `src2`.
    //
    // The pack has TWO source fields: `src1_n` (13:8) and `src2_n` (6:1), with banks at 31:30
    // and 29:28. A six-bit register field in double-register mode names a PAIR of 32-bit
    // registers - two components - so a four-component F32 source vector is
    // `(src1.x, src1.y, src2.x, src2.y)`, and the component selectors index THAT vector. The
    // compiler sets `src2 = src1 + 1` (the next pair) for a plain vec4 - every `Pack i0.xyz <-
    // pa0.xyz`, `Pack i4 <- sa12.xyzw` in every corpus does - which is why reading src1 as a
    // contiguous vec4 was right for those and silently wrong for every other one.
    //
    // MEASURED on a baseball title's world vertex programs: `Pack o[16].xy <- pa[6].[0,2]`
    // with `src2_n = 0` and `Pack o[18].xy <- pa[0].[1,2]` with `src2_n = 1`. Read from src1
    // alone they write `(n.z, uv.x)` and `(pos.y, pos.z)` - a normal's last lane paired with a
    // texture coordinate, then two thirds of a position. Read with src2 they write
    // `(n.z, pos.x)` and `(pos.y, pos.z)`: the normal's third lane, then the whole model-space
    // POSITION as the three-lane varying the container declares next to it. The same rule
    // closes every other pack in the corpus because their `src2` IS `src1 + 1`.
    //
    // Represented as a second source operand carrying the same swizzle; `unroll_repeats`
    // splits such a pack into one instruction per source (they are per-channel copies, so the
    // split is exact), and the rest of the pipeline never sees a two-source pack.
    // A C10 register holds THREE components. A selector of 3 would name a C10 vec4's fourth,
    // whose home (the next register? the top two bits?) nothing establishes; and an indexed
    // source's selectors are not selectors at all (above). Both refuse rather than guess.
    if c10_to_float {
        let mask = write_mask4(bits(word, 37, 34));
        if s1.bank == Bank::Indexed {
            blocked = blocked.or(Some("0x40 pack C10 source through an indexed operand not modeled"));
        } else if (0..4).any(|c| mask[c] && s1.swizzle[c] > 2) {
            blocked = blocked.or(Some("0x40 pack C10 source component 3 (a C10 vec4's fourth) not modeled"));
        }
    }
    let src2_pair_rule = src_fmt == 6 && !src1_ext && s1.bank != Bank::Indexed;
    let mut srcs = vec![s1];
    if src2_pair_rule && bits(word, 48, 48) == 0 {
        let src2_sel = bits(word, 29, 28) as u8;
        let (b2, i2) = r6_source_bank_index(src2_sel, bits(word, 6, 1));
        let mask = write_mask4(bits(word, 37, 34));
        let reads_upper = (0..4).any(|c| mask[c] && (2..=3).contains(&s1.swizzle[c]));
        let contiguous = b2 == s1.bank && u32::from(i2) == u32::from(s1.index) + 2;
        if reads_upper && !contiguous {
            let mut s2 = Operand::plain(b2, i2, src2_sel);
            s2.swizzle = s1.swizzle;
            srcs.push(s2);
        }
    }

    Instr {
        op: if unorm8_from_float {
            Op::PackUnorm8 { to_unorm8: true, float_half: src_fmt == 5 }
        } else if unorm8_to_float {
            Op::PackUnorm8 { to_unorm8: false, float_half: dest_fmt == 5 }
        } else if c10_to_float {
            Op::PackFromC10
        } else {
            match (int_dest, int_src) {
                (Some((bits_, signed)), _) if float_to_int || norm_from_float => {
                    Op::PackToInt { bits: bits_, signed, src_half: src_fmt == 5, norm: norm_from_float }
                }
                (_, Some((bits_, signed))) if int_to_float || norm_to_float => {
                    Op::PackFromInt { bits: bits_, signed, norm: norm_to_float }
                }
                _ => match int_copy {
                    Some((bits_, dest_bits, signed)) => Op::PackIntCopy { bits: bits_, dest_bits, signed },
                    None => Op::Pack { src_half: src_fmt == 5 },
                },
            }
        },
        pred: ext_predicate(predicate_raw),
        dest,
        write_mask: write_mask4(bits(word, 37, 34)),
        srcs,
        // An integer destination is not the F16 pipeline whatever its width, so the
        // half-precision flag (which selects the DESTINATION's float view) is only meaningful
        // for a float destination.
        half_precision: dest_fmt == 5,
        raw: word,
        group: 0x08,
        blocked,
    }
}

/// Decode a group-0xE0 texture sample (SMP). The encoding is a fact from the SGX543 ISA
/// reference (group 0xE0): the coordinate is
/// `src0` (number bits 20:14, 1-bit bank 34 + ext 50), the sampler unit is `src1` (number
/// bits 13:7), the destination is `dest_n` (27:21) in the primary-attr bank when
/// `dest_use_pa` (bit 39) else temp, `dim` (43:42, base-0) gives the coordinate component
/// count, and `lod_mode` (41:40) / `sb_mode` (38:37) select the sample variant. The sampled
/// RGBA is written to the destination's four channels.
///
/// This wires the common case a fragment shader uses: a normal (`sb_mode==0`), implicit-LOD
/// (`lod_mode==0`), 1D/2D sample. Blocked (hard-fail, named): predication, the gather/info
/// sub-behaviours, explicit-LOD/bias/gradient, 3D/cube coordinates (need a matching sampler
/// type at bind time), and a C10 coordinate. The sampler unit is the raw `src1` number,
/// cross-checked against the reflected sampler parameter table at pipeline-build time.
pub(super) fn decode_grp_tex(word: u64) -> Instr {
    let mut blocked: Option<&'static str> = None;
    let predicate_raw = bits(word, 58, 56);
    if matches!(ext_predicate(predicate_raw), Predicate::Raw(_)) {
        blocked = blocked.or(Some("PN (per-instance) predicate depends on repeat state - not modeled"));
    }
    // `sb_mode` (E0.6) picks the sample SUB-BEHAVIOUR. 0 is the ordinary sample and 3 is the
    // gather-with-coefficients form below; 1 (a bare gather4) and 2 (the u-frac/v-frac/lod
    // query) occur nowhere in the corpus, so their destination layouts have nothing to close
    // against and they stay blocked, each naming itself.
    let sb_mode = bits(word, 38, 37);
    match sb_mode {
        0 | 3 => {}
        1 => blocked = blocked.or(Some("0xE0 tex sb_mode 1 (gather4 without coefficients)")),
        _ => blocked = blocked.or(Some("0xE0 tex sb_mode 2 (texture info / query)")),
    }
    // `lod_mode` (E0.4) selects where the mip level comes from. Bias and explicit-LOD each
    // read one scalar from src2 and map onto a WGSL sample variant exactly; the GRADIENT form
    // reads two derivative VECTORS from src2, packed one after the other.
    //
    // The component split is spec E0.4, which is in that document's CONFIRMED list along with
    // the rest of the `lod_mode` table: "for 2D the first 2 components are ddx and the next 2
    // are ddy; for 3D the first 3 components are ddx and a SECOND REGISTER's 3 components are
    // ddy". Only the 2D case is wired: it reads four components of one register and needs no
    // decision about where the second register is. The 3D case does, and that is exactly the
    // thing there is no evidence for, so it stays blocked.
    let lod_mode = bits(word, 41, 40);
    let lod = match lod_mode {
        0 => TexLod::Implicit,
        1 => TexLod::Bias,
        2 => TexLod::Level,
        _ => TexLod::Gradient,
    };
    // dim is base-0: 0 => 1D (padded to 2D), 1 => 2D, 2 => 3D/cube (3 coords), 3 => reserved.
    let dim_field = bits(word, 43, 42);
    let coords = match dim_field {
        0 => 1u8,
        1 => 2,
        2 => 3,
        _ => {
            blocked = blocked.or(Some("0xE0 tex reserved dim field 3 (unexpected)"));
            2
        }
    };
    // A GRADIENT sample is wired for 2D only - see the `lod_mode` note above. With three
    // coordinates the two derivative vectors are three components each and the second one
    // begins in a register this decoder would have to GUESS at; a wrong guess samples the
    // wrong mip of the right texture, which looks like a texture-filtering bug and not like a
    // decode bug.
    if matches!(lod, TexLod::Gradient) && coords != 2 {
        blocked = blocked.or(Some(
            "0xE0 tex gradient with a non-2D coordinate: the second derivative vector's \
             register is not established - wire this case and re-run",
        ));
    }
    // Coordinate data type (`src0_type`, E0.2): 0 = F32, 1 = F16, 2 = C10. The coordinate is
    // usually computed by the F16 ALU pipeline, so reading it as F32 would sample garbage.
    let coord_half = match bits(word, 36, 35) {
        1 => true,
        0 => false,
        _ => {
            blocked = blocked.or(Some("0xE0 tex C10 coordinate type not modeled"));
            false
        }
    };

    // Coordinate operand src0: 1-bit bank selector + extension. ext=0 -> temp/pa; ext=1 ->
    // output/sa. Temp numbers in the reserved top range alias the internal registers.
    let src0_ext = bits(word, 50, 50) != 0;
    let src0_sel = bits(word, 34, 34);
    let coord_bank = match (src0_ext, src0_sel) {
        (false, 0) => Bank::Temp,
        (false, _) => Bank::PrimaryAttr,
        (true, 0) => Bank::Output,
        (true, _) => Bank::SecondaryAttr,
    };
    let src0_n = bits(word, 20, 14);
    let (cbank, cidx) = if matches!(coord_bank, Bank::Temp) && (124..=127).contains(&src0_n) {
        (Bank::Internal, internal_base(src0_n - 124))
    } else {
        (coord_bank, reg_index(src0_n))
    };
    let coord = Operand::plain(cbank, cidx, src0_sel as u8);

    // Sampler unit = src1 register number, DOUBLED: the bound texture's control words live at
    // SA register `2 * src1_n`, which the container's texture-control table resolves to a GXM
    // texture unit (see `Program::sampler_unit_at`).
    //
    // This used to rest on "the shared double-register rule" - an ANALOGY, and the same analogy
    // that was wrong for this instruction's DESTINATION (see `dest_reg` below). It is now
    // measured instead. Over three titles' corpora, `2 * src1_n` lands on a declared texture
    // 166 times out of 167, while `src1_n`, `src1_n + dubuf` and `2 * src1_n + dubuf` land on
    // one 4, 37 and 8 times. The doubling is also exercised on FOUR DISTINCT table slots inside
    // a single program (`frag_82f324c0` samples units 11, 15, 0 and 1 at SA 14/18/22/26), which
    // is what retires the old worry that it was only ever right by coincidence on a first slot.
    // Test: `how_a_smp_sampler_field_addresses_the_texture_control_table`.
    //
    // The one program that disagrees is `frag_866a1840`, whose table places its only texture at
    // an ODD SA register - see `Program::texture_control_base_is_addressable`. A double-register
    // field cannot name an odd register at all, so that is a property of that blob and not a
    // rule this one is missing; it stays BLOCKED rather than resolved by an invented offset.
    let unit = bits(word, 13, 7) as u8;
    // Result data type (`fconv_type`, E0.5): 0/3 = F32, 2 = F16, 1 = "the bound texture's
    // component type" - not knowable from the instruction alone, so it hard-blocks rather
    // than guessing a width that would mis-address the destination register pair.
    let result_f16 = match bits(word, 47, 46) {
        2 => true,
        0 | 3 => false,
        _ => {
            blocked = blocked.or(Some("0xE0 tex result format 1 (texture-derived type) not resolvable"));
            true
        }
    };
    let dest_pa = bits(word, 39, 39) != 0;
    let dest_bank = if dest_pa { Bank::PrimaryAttr } else { Bank::Temp };
    let dest_n = bits(word, 27, 21);
    // The SMP destination is NOT double-scaled the way an ALU operand is, at EITHER precision:
    // `dest_n` is the register the result starts at, and it occupies as many registers as its
    // width needs - two for an F16 pair, four for F32.
    //
    // The F16 half was established by def-use chains in real fragment blobs (every
    // albedo/ambient/fog sample resolves only under this rule). The F32 half was decoded as
    // DOUBLED by analogy with the ALU operand rule, and that was wrong; the corpus settles it
    // (`full_precision_sample_destination_closure`). A title's vector-canvas VERTEX program
    // samples with `dest_n = 4`: it writes temps {0..3, 8..11} under the doubled reading, then
    // READS {0..3, 4, 5, 7} - so the sample lands where nothing reads it and three reads name
    // registers the program never writes. Direct, every read closes against a write. The
    // shipped compiler does not emit programs that read undefined temporaries.
    //
    // Nothing else in three titles' corpora discriminates: every other full-precision sample
    // uses `dest_n = 0`, where the two readings are the same register.
    let dest_reg = dest_n;
    let (dbank, didx) = if matches!(dest_bank, Bank::Temp) && (124..=127).contains(&dest_n) {
        (Bank::Internal, internal_base(dest_n - 124))
    } else {
        (dest_bank, dest_reg as u8)
    };

    // src2 carries the bias / explicit level - or, for a gradient sample, BOTH derivative
    // vectors - when `lod_mode` asks for one. Like every other SMP operand it is
    // double-register scaled (spec E0.2). It is read as F32: in the corpus the instruction
    // immediately before each explicit-LOD sample is a `mov .f32` writing exactly this
    // register, so the level is produced and consumed at 32-bit width.
    let mut tex_srcs = vec![coord];
    if !matches!(lod, TexLod::Implicit) {
        let src2_sel = bits(word, 29, 28) as u8;
        let (b2, i2) = source_bank_index(src2_sel, bits(word, 6, 0), 124, reg_index);
        tex_srcs.push(Operand::plain(b2, i2, src2_sel));
    }

    // The GATHER form is a different operation with a different destination extent, so it is a
    // different op. Everything the corpus does not establish about it is refused here rather
    // than folded into the ordinary sample: a gather is 2D only (the footprint is a 2x2 of
    // texels, and what a 1D or 3D one gathers is not stated), its result is the full-precision
    // one every occurrence asks for, and it reads no LOD operand.
    if sb_mode == 3 {
        if coords != 2 {
            blocked = blocked.or(Some(
                "0xE0 tex gather4 with a non-2D coordinate: the gathered footprint is not \
                 established for that dimensionality",
            ));
        }
        if !matches!(lod, TexLod::Implicit) {
            blocked = blocked.or(Some("0xE0 tex gather4 with an explicit LOD / bias / gradient"));
        }
        if result_f16 {
            blocked = blocked.or(Some(
                "0xE0 tex gather4 with an F16 result: where the four F16 coefficients land \
                 relative to a half-width gather is not established",
            ));
        }
        if matches!(dbank, Bank::Internal) {
            blocked = blocked.or(Some(
                "0xE0 tex gather4 into an internal register: the six-register result does not \
                 fit one",
            ));
        }
        return Instr {
            op: Op::TexGather { unit, coords, coord_half },
            pred: ext_predicate(predicate_raw),
            dest: Some(Operand::plain(dbank, didx, 0)),
            write_mask: [true; 4],
            srcs: tex_srcs,
            half_precision: result_f16,
            raw: word,
            group: 0x1c,
            blocked,
        };
    }

    Instr {
        op: Op::Tex { unit, coords, coord_half, lod },
        pred: ext_predicate(predicate_raw),
        dest: Some(Operand::plain(dbank, didx, 0)),
        write_mask: [true; 4],
        srcs: tex_srcs,
        half_precision: result_f16,
        raw: word,
        group: 0x1c,
        blocked,
    }
}

/// Decode a group-0xF8 complex-flow instruction. Member selection is a fact from the
/// SGX543 ISA reference (group 0xF8): the
/// operation category `opcat` (bits 53:52), `opcat_extra` (bit 54), and the secondary
/// `op2` (bits 58:56) pick among PHAS / NOP / BR / SMLSI / SMBO / KILL / LIMM / DEPTHF.
///
/// Only the two members that are *provably* free of any effect on the register file the
/// emitter models are wired as no-ops: PHAS (the mandatory phase-declaration header every
/// program begins with - it sets phase metadata, no data) and NOP. Everything else is
/// hard-fail BLOCKED naming the member, rather than silently ignored: SMLSI/SMBO set
/// per-operand repeat / base-offset state that would change how LATER instructions address
/// registers, so treating them as no-ops could mis-address and paint a wrong pixel; BR is
/// control flow; KILL/DEPTHF/LIMM have real data effects (discard / depth write / immediate
/// load) not yet plumbed. Each is wired as it becomes needed by a real shader.
/// How many EXTRA times `word` re-executes after its first execution (0 = runs once), or
/// `None` when this group's repeat encoding is not established and the answer therefore cannot
/// be stated. A caller that cannot handle `None` must block the instruction rather than assume
/// zero: assuming zero is what silently drops the later iterations of a repeating instruction.
///
/// This is the single place the per-group repeat encoding is written down.
///
/// It once answered the 0x00/0x18 vector-MAD groups more strictly, demanding every `unk*` bit
/// of the operand grammar be zero on the reasoning that a repeat count might hide among them.
/// The corpus refutes that: those groups' `unk` bits are set all over the captured programs
/// (bit 55 - the position the ISA gives `sync` in every group that documents it - is set on
/// essentially every MAD), while the whole corpus's vertex programs write EXACTLY their
/// declared output interface under the reading that a MAD executes once. Had those bits been a
/// repeat count, a matrix-transform MAD would re-execute five or nine times and stomp lanes far
/// outside the declared interface, which is precisely what
/// `vertex_written_lanes_close_against_declared_total` would report. The strictness was
/// therefore not buying safety - it was only refusing SMLSIs whose repeats are elsewhere.
/// Extra iterations of a group-0x18 DOT, from its bits 47:44 - or `None` when the field holds
/// a value this corpus has never shown and the answer therefore cannot be stated.
///
/// # The field the reference names `unk7 / abs_op2 / swz_en_strange1 / swz_en_strange0`
/// Bits 47:44 are where every USSE group with a documented `repeat_count` puts it. This
/// group's own field table names them otherwise, and the reference says of the two low bits
/// only that they "force override swizzle masking with single channel" - a description of an
/// EFFECT with no encoding behind it.
///
/// # The census, and the title that corrected it
/// Over five titles the field took exactly four values - `0x8` (365 occurrences), `0x1` (3),
/// `0x2` (6), `0x3` (5) - never `0x0`, and never bit 47 set *together with* a low bit. That
/// anti-correlation was read as saying bit 47 belongs to the same field: `0x8` the "runs once"
/// encoding, `1..3` extra iterations. Reading the four bits as a plain count instead would make
/// 365 instructions repeat eight times, which the destination-closure oracle reports
/// immediately, so the `0x8` half of that reading is not in doubt.
///
/// A SIXTH title emits `0x9`, twice, in one vertex program - so bit 47 is orthogonal after all,
/// and the count is bits 46:44 with `0x8` simply being "bit 47 set, count 0". The two
/// occurrences close arithmetically, which is what settles it rather than the histogram:
///
/// ```text
///   #92  field 0x9  dest i8, src t40      -> under "1 extra": i8 channels 0 and 1
///   #93  field 0x8  dest i8 mask .z, t16  -> i8 channel 2
///   #99                                      reads i8 as a THREE-component vector
/// ```
///
/// Read as running once, `#92` writes channel 0 and leaves channel 1 to whatever was in the
/// internal register, and `#99` multiplies it. Read as one extra iteration - the destination
/// walking one channel, the source stepping a whole slot under the SMLSI in force - the three
/// instructions fill exactly the three channels the reader consumes, which is the same closure
/// the `0x1..0x3` counts already stand on.
///
/// `0x0` stays BLOCKED. Under this rule it would mean "runs once", but it has never appeared in
/// any corpus while `0x1..0x3` and both bit-47 forms have, and a value the evidence does not
/// contain is not a value this decoder can claim to know.
///
/// # What a repeated DP does, and why it is not the generic operand step
/// A DP writes a SCALAR. Repeating it walks the destination one CHANNEL per iteration (which
/// is precisely the "single channel" the reference saw) while the vector source advances by a
/// whole vector, so `n = 3` over a 4-channel DP is a 4x4 matrix transform written into the four
/// lanes of clip position - the idiom a vertex program's very first arithmetic is. One retail
/// title's world vertex programs contain exactly one DOT each, with `n = 3`, sourced from a
/// `WorldViewProjection` uniform declared `F32[4]` x 4 at register 0, writing the four position
/// lanes nothing else in the program writes. Read as running once, those programs emit a single
/// scalar for a whole clip position and the title renders a BLACK FRAME.
/// # AND BIT 46 IS SPELLED TWICE, WHICH THE CORPUS SETTLES BY NEVER SETTING IT
/// The field table names bit 46 `abs_op2` - an absolute modifier on the internal-register
/// operand - and the reading above makes it the count's MIDDLE bit. Both cannot be true of one
/// word, and a word with it set would decode here as a repeat of four to seven AND as an
/// operand modifier, which is two different instructions wearing one encoding.
///
/// MEASURED over the whole corpus: of 1,884 DOTs the field takes six values - `0x8` (1,645),
/// `0x2` (130), `0x1` (52), `0x3` (49), `0x9` (7) and `0xa` (1) - and **bit 46 is clear in every
/// one of them**. So no shipped program distinguishes the two readings, and nothing here has
/// ever had to.
///
/// It is BLOCKED rather than resolved, for the same reason `0x0` is: a value no corpus contains
/// is not a value this decoder can claim to know, and guessing which of two names owns a bit is
/// exactly the guess that reaches the emitter and the interpreter identically and therefore
/// never shows up as a divergence. `usse::asm::dot` refuses to write one from the other side.
pub(super) fn dot_repeat_extra(word: u64) -> Option<u32> {
    match bits(word, 47, 44) {
        0x0 => None,
        // Bit 46 is `abs_op2` under the other reading of the same bit - see above.
        n if n & 0x4 != 0 => None,
        // Bit 47 is not part of the count; bits 46:44 are.
        n => Some(n & 0x7),
    }
}

pub fn repeat_extra_iterations(word: u64) -> Option<u32> {
    match opcode1(word) {
        // Established repeat_count fields.
        0x06 | 0x08 | 0x0a..=0x0d => Some(bits(word, 47, 44)), // 0x30, 0x40, 0x50 family
        0x07 | 0x09 | 0x0f => Some(bits(word, 45, 44)),        // 0x38 VMOV, 0x48 VTST
        // No repeat_count field exists in these layouts.
        0x01 | 0x02 => Some(0), // 0x08/0x10 V32NMAD/V16NMAD - 47:44 is src2_swiz
        0x1c => Some(0),        // 0xE0 SMP
        0x1f => Some(0),        // 0xF8 complex flow
        // 0xE8/0xF0 memory access: the 64-bit layout tiles exactly with no repeat_count
        // field anywhere in it - `mask_count` at 47:44 is the ELEMENT count, which is the
        // instruction's own multi-register transfer, not a repeat. See the distilled
        // memory-access spec notes (the widths sum to 64 with no hole).
        0x1d | 0x1e => Some(0),
        // 0x00 vector MAD: no repeat_count field. The remaining `unk` bits in that group are
        // scattered singles, not a contiguous field at any position a repeat count occupies
        // elsewhere, and its whole corpus closes against the declared output interface under
        // the reading that a MAD executes once.
        0x00 => Some(0),
        // 0x18: the MAD form has no repeat field either, for the same reason and with the same
        // corroboration. The DOT form's bits 47:44 ARE one - see [`dot_repeat_extra`] for the
        // census, and note that reading the MAD form's identically-positioned bits the same way
        // would repeat several hundred instructions that demonstrably run once.
        0x03 if bits(word, 53, 53) == 1 => Some(0),
        0x03 => dot_repeat_extra(word),
        // 0x20, the internal-register vec3 group: its documented layout has no repeat field
        // (47:44 is neg_opN + opcode2), and the def-use chains close under single execution.
        // MEASURED on a fighting title's fog program: `dot i1.x <- i0, i0`, `rsq i1.x`, then
        // this group's `rcp i2.x <- i1.x`, read back as `i2.x` by the next add - while the dot
        // after it still reads `i0` as the view vector. One scalar in, one scalar out; a repeat
        // would have stepped the destination through i3 and beyond. The 7-bit run at 27:21 the
        // page calls `op0 (unused)` carries register-shaped values (124 here = i0) and is NOT a
        // destination: had this word written i0, that later dot would read the reciprocal.
        // 0x28 is 0x20's four-lane sibling on the same field map: no repeat field either.
        0x04 | 0x05 => Some(0),
        // 0x80 SOP2, in the fragment-epilogue form `decode_grp_sop2` establishes and only
        // there: that form pins bits 46:43 to zero, and bit 47 is the second complement flag
        // its sibling 0x90 establishes at the same position. So the four bits where a repeat
        // count lives elsewhere are `1000` with three of them accounted for as zero and the
        // fourth as a field the sibling group corroborates - there is no count to read. The
        // corpus agrees from the other side: this instruction is the LAST one in all five
        // programs that carry it, and a repeat would step its destination past the colour
        // register the hardware emits, into registers nothing reads. Any other group-0x80
        // word is a form this says nothing about, and unknown means blocked.
        //
        // The SWAPPED shape reads `00000` here instead, because bit 47 - that same complement
        // flag - is clear in it. The rest of the argument is unchanged and the corpus makes it
        // the same way: the one program carrying it ends on this instruction, and it is the
        // byte-for-byte twin of a program that ends on the `10000` word. Anything outside the
        // two shapes `decode_grp_sop2` pins still blocks there, so admitting `00000` here does
        // not admit a word on its own.
        //
        // >>> NOW READ FROM THE SPEC (`docs-re/usse-spec-sop2.md`): plain SOP2's repeat count is
        // 46:44 ALONE - 47 is the second colour complement and 43 the first ALPHA complement - so
        // `amod1` set (a ONE alpha factor, the fighting title's epilogues) is not a repeat. Only a
        // zero count is admitted: no program here repeats one, and the stepping is unestablished.
        0x10 if bits(word, 46, 44) == 0 => Some(0),
        // 0x90 SOP2M: no repeat_count field either, and the field table accounts for every bit
        // - the four bits at 47:44, where every group that HAS a repeat count puts it, are the
        // second complement bit plus the top three bits of the write mask. Both are read by
        // `decode_grp_sop2m` and both are corroborated by the corpus: the mask names exactly
        // the channel the following test reads, and the complement is what turns the zero
        // coefficient into the copy the macro needs. A repeat count cannot also live there.
        0x12 => Some(0),
        // 0x98 IMA8: its repeat count is 46:44, the position the 0x15/0x80 siblings use. Only a
        // zero count is admitted - `decode_grp_ima8` blocks any other, since how a repeat steps
        // this group's operands is not established.
        0x13 if bits(word, 46, 44) == 0 => Some(0),
        // 0x14 I16MAD: the reference does not carry this group's layout, so there is no
        // documented repeat field to read. What IS known is that every occurrence in the corpus
        // is one fixed word outside its register-number field, so for that word the answer is
        // "no repeat" - it either repeats every time or never, and its neighbours show it
        // executing once. Any OTHER group-0x14 word is a different instruction whose repeat
        // encoding is unknown, and unknown means blocked, not zero: a dropped iteration is
        // exactly the invisible failure this pass exists to prevent.
        // >>> ...AND BIT 45 IS ITS REPEAT COUNT - bits 46:44, the IMAD32 sibling's position.
        //
        // Bit 45 was already known to VARY inside a (program, addend) group without touching
        // the index VALUE, and was read as "no repeat" on the strength of that. Not changing the
        // first iteration's value is exactly what a repeat does. A football title's face/skin
        // program (`vert_903341b0`) settles it: its two load-index words with bit 45 set are the
        // only producers the program has for `pa[19]` and `pa[21]`, which the IMAD32s below read
        // as bone-row offsets - under "no repeat" those two reads find the raw float bits of a
        // vertex colour and a blend index, and HALF the skinning loads (6,832 of 13,728 in one
        // draw) land outside the palette. Under repeat 2 in the SMLSI in force (offset mode
        // (0,1,3) on dest and src0) the three iterations write `pa[18]`, `pa[19]`, `pa[21]` from
        // `pa[11]`, `pa[12]`, `pa[14]` - the four bones' row-0 offsets, every one read.
        // `VITARS_GXP_IDX_REPEAT=0` is the arm back.
        0x14 if i16mad_is_load_index(word) => {
            Some(if load_index_repeats() { bits(word, 46, 44) } else { 0 })
        }
        // The GENERAL form pins 46:44 to zero (they are outside its variable mask), so the
        // count the load-index form reads there is zero on every word it admits.
        0x14 if i16mad_is_general(word) => Some(0),
        // 0x15 IMAD32: a THREE-bit repeat count at 46:44, and bit 47 is a reserved zero rather
        // than the top of it. Reading it as the usual four bits at 47:44 would be harmless on
        // every word whose bit 47 is clear and would double the count on any word where it is
        // not - and `decode_grp_imad32` blocks such a word anyway, because a set bit 47 means
        // the whole layout is a different one.
        //
        // >>> A NON-ZERO COUNT IS AN UNROLL COUNT NOW, for the INLINE-IMMEDIATE form. What a
        // repeat iterates over in this group used to be unestablished; a football title's own
        // repeating IMAD32 establishes all four operand steps from what the program does with
        // the three results - see [`repeat_operands`]. The register-`src1` form keeps the old
        // stance, because there the immediate argument that pins `src1` does not apply.
        0x15 if bits(word, 46, 44) == 0 || imad32_src1_is_inline_immediate(word) => {
            Some(bits(word, 46, 44))
        }
        // 0x1a IMAD32-STEP: the same three-bit repeat count at 46:44, with bit 47 taken by
        // this group's own src0 bank EXTENSION rather than by a reserved zero or the top of the
        // count. Same stance as 0x15: the position is established, what an iteration steps is
        // not, so a non-zero count blocks instead of unrolling.
        0x1a if bits(word, 46, 44) == 0 => Some(0),
        _ => None,
    }
}

/// True when `word` is a group-0xF8 SMLSI (the discriminant [`decode_grp_flow`] matches on).
pub fn is_smlsi(word: u64) -> bool {
    opcode1(word) == 0x1f && bits(word, 58, 56) == 0b010 && bits(word, 53, 52) == 0b01
}

/// What one SMLSI leaves for a single hardware operand slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SmlsiSlot {
    /// The operand's encoded register FIELD advances by `n` per repeat iteration, so its
    /// register index advances by `n * stride` where the stride is the field's own scaling
    /// ([`RepeatOperand::stride`]). SIGNED: the corpus's SMLSI bytes include 0xff, 0xfe, 0xfd,
    /// 0xfc and 0xf8, which as unsigned increments would step an operand 248 registers past
    /// every bank in the machine, and as two's-complement are the small backward steps
    /// -1, -2, -3, -4 and -8 that a program walking a matrix or an attribute block in reverse
    /// asks for. `Increment(1)` is the default - the state in force before any SMLSI.
    Increment(i8),
    /// The operand does not advance by a fixed count; the byte is FOUR 2-bit REGISTER OFFSETS,
    /// entry `k` (bits `2k+1:2k`) taken on iteration `k`, so iteration `k` addresses
    /// `base + entry[k] * stride`. It is a per-iteration register table, not a component
    /// selector - see [`decode_smlsi`] for the program that settles it.
    Swizzle(u8),
}

/// Decode an SMLSI word into the per-operand repeat state it sets, indexed by hardware operand
/// slot: `[dest, src0, src1, src2]` - the operand order every group's own field table uses.
///
/// The layout is four 8-bit values in bits[31:0] (slot `k` at bits `8k+7 : 8k`) and four mode
/// bits at bits[35:32] (slot `k` at bit `32+k`), which is the spec's "four inc-mode bits, four
/// 8-bit increments in the low 32 bits" read as the 36-bit field [35:0] it must be - the
/// sentence describes 36 bits and the increments alone are 32 of them.
///
/// MEASURED against the corpus, on both ends of the idiom that uses it. Across three unrelated
/// titles, vertex programs open with `SMLSI; VMOV(repeat N)` copying vertex attributes straight
/// to the output bank, and in every one of them the DEFAULT stepping (increment 1, which for
/// those six-bit operand fields is two registers) is what closes:
///
///  * on the destination side, one program's three iterations of `Output[8] <- PA[4]` land its
///    last write exactly on the `TexCoord(0)` varying the container declares at output lane 12,
///    and the program's writes then fill lanes 0..13 of a declared 14-lane interface with no
///    gap. A stride of one register would never reach lane 12 (the varying would go
///    uninterpolated); a stride of four would run two lanes past the declared interface.
///  * on the source side, another program's four iterations of `Output[4] <- PA[4]` consume
///    exactly `PA[4..11]` - its `in_texCoord` and `in_colour` attributes, the whole declared
///    12-register attribute set with nothing left over. Under a non-advancing source every
///    iteration would re-read `in_texCoord.xy` and `in_colour` would be dead, yet the container
///    declares it as a fed vertex attribute and no other instruction in that program reads it.
///
/// A slot an instruction does not have is a DON'T CARE, and the corpus is full of them: the
/// bytes for src0 and src2 vary freely (0x01, 0x0e, 0x21, 0x2c, 0x38, 0x4e, 0xf6, 0xf8, 0xff)
/// across words whose repeat is an unconditional VMOV, which reads src1 alone. That is why
/// [`repeat_operands`] names the slots an instruction actually occupies rather than the state
/// being required to be default everywhere.
///
/// Bit 50 also varies (set on the words that restore the default, clear on the ones that open
/// the attribute copy). It sits where group 0x38 documents `end`, and it is not part of either
/// field above; the register-addressing model does not read it.
pub fn decode_smlsi(word: u64) -> [SmlsiSlot; 4] {
    // >>> THE BYTES RUN DEST-FIRST FROM THE TOP: dest at 31:24, src0 at 23:16, src1 at 15:8,
    // >>> src2 at 7:0, and the mode bits the same way down from bit 35. The old reading took
    // >>> them bottom-up, which put every operand on another operand's byte.
    //
    // Settled by a clean-room read of the ISA (three independent decoders agree on these
    // positions) and by the corpus word that could not close under the old order: a baseball
    // title's stands program opens `SMLSI 0xfa10000a34010e01; VMOV.xy o4 <- pa12 (x3)`. Read
    // bottom-up that walks o4/o6/o8 <- pa12/pa14/pa16 and hands the fragment's 4-lane Color0 the
    // UV1 attribute while TexCoord(1) (lanes 10..11) is never written. Read top-down, dest and
    // src1 are both in OFFSET mode - (0,1,3) and (2,3,0) - so the three iterations write
    // `o4.xy <- pa16.xy`, `o6.xy <- pa18.xy`, `o10.xy <- pa12.xy`: Color in lanes 4..7 and
    // UV1.xy in 10..11, exactly the layout the paired fragment program declares. The pinned
    // four-iteration copy on another title's program still consumes exactly its two attributes
    // under this order (its src1 is in offset mode too: (2,3,0,1) walks pa8/pa10/pa4/pa6).
    std::array::from_fn(|k| {
        let value = ((word >> (8 * (3 - k))) & 0xff) as u8;
        if (word >> (35 - k)) & 1 == 0 {
            SmlsiSlot::Increment(value as i8)
        } else {
            SmlsiSlot::Swizzle(value)
        }
    })
}

/// The state a repeat consults before any SMLSI has run: every operand advances by one field
/// step per iteration. This is what [`unroll_repeats`](crate::usse::unroll_repeats) applied
/// unconditionally before SMLSI was modelled, and it is what the measurements above pin.
pub(crate) const DEFAULT_REPEAT_STATE: [SmlsiSlot; 4] = [SmlsiSlot::Increment(1); 4];

/// One operand of a repeating instruction, as the repeat machinery sees it: which hardware
/// operand slot it occupies (so the right SMLSI byte governs it) and how far its REGISTER INDEX
/// advances for an increment of one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RepeatOperand {
    /// Slot, indexed exactly as [`decode_smlsi`] indexes its result: 0 dest, 1 src0, 2 src1,
    /// 3 src2. Ignored when `moe` is false.
    pub slot: usize,
    /// Whether this operand's advance is governed by the MOE state at all. False means the
    /// advance is INTRINSIC to the instruction - it steps by `stride` every iteration whatever
    /// the SMLSI last programmed. See the DP destination in [`repeat_operands`].
    pub moe: bool,
    /// Registers advanced per unit of increment. This is NOT a free parameter: an operand's
    /// register field is either SIX bits, which the hardware scales by two ([`reg_index`]), or
    /// SEVEN bits, which it uses directly ([`r7_reg_index`]). A repeat steps the encoded FIELD,
    /// so a six-bit field's register index moves two at a time and a seven-bit field's moves one.
    pub stride: u32,
}

/// Where each operand of `word` sits for repeat purposes: the destination, then each source in
/// the order [`decode`] puts them in `Instr::srcs`. `None` when this group's operand grammar is
/// not established, which must BLOCK the instruction rather than default to anything.
///
/// This is only ever consulted for an instruction that actually repeats, so it needs to cover
/// exactly the groups a repeat is encodable in and observed for. It reproduces, from the field
/// widths the decoder already uses, the two per-group "repeat multiplier" statements the ISA
/// reference makes explicitly - group 0x40's `(dest,src1,src2) = (1,2,2)` for a float source and
/// group 0x50's `all 1` - which is the cross-check that the six-vs-seven-bit reading is the rule
/// behind those numbers rather than a coincidence.
///
/// The SLOT numbering - that an SMLSI's four bytes are `[dest, src0, src1, src2]`, so an
/// instruction with no src0 (an unconditional VMOV, a VPCK, a VBW) skips the second byte - is
/// the reference's own order for the sibling SMBO ("four 12-bit base offsets (dest/src0/src1/
/// src2)"), and it is MEASURED against the alternative. Renumbering the slots so the bytes read
/// `[dest, src1, src2, src0]` instead - which is tempting, because it repairs three vertex
/// programs that otherwise read a PA register no attribute declares - loses far more than it
/// fixes across three titles' corpora: 312 -> 310 standalone recompiles on one, 64 -> 59 on
/// another, and 79 -> 78 on a corpus that is otherwise CLEAN under this order. A reading that
/// breaks a corpus with nothing left to explain is the wrong reading.
/// The 0x40 VPCK destination's repeat multiplier: ONE register per unit of the field, or one
/// whole internal register for an internal destination - see the body for the two closures that
/// retired the old format-dependent rule.
///
/// (It was read from the destination FORMAT (bits 40:38): a format packing TWO values into a
/// register made a unit one register, a 32-bit one two. The paragraph below is the history of
/// the 16-bit half of that rule; the 32-bit half went the same way.)
///
/// >>> THE 16-BIT INTEGER FORMS USED TO BE ON THE 32-BIT SIDE OF THIS, and it cost a title
/// >>> every skinned mesh it draws. The reading was taken from a closure that assumed a 16-bit
/// pack writes ONE value per register, so a two-lane pack repeated twice had to reach four
/// registers and the multiplier had to be 2. The assumption is what was wrong: those four
/// values are four HALVES of two registers, and the group-0x15 IMAD32s that read them back say
/// so directly - they name `(base, lo)`, `(base, hi)`, `(base+1, lo)`, `(base+1, hi)` through
/// their own `src0_high` bit. Under the old pair of readings the pack wrote `base..base+4` and
/// the four fetches read `base` and `base+1` twice each, so a four-bone vertex blended two
/// bones against themselves. Every repeating 16-bit pack in every corpus is a skinned mesh of
/// exactly this shape, and their consumers split 42 low / 42 high - a balance only the packed
/// reading explains.
pub(super) fn pack_dest_stride(word: u64) -> u32 {
    // >>> AN INTERNAL DESTINATION STEPS BY A WHOLE INTERNAL REGISTER, and that is the encoding
    // >>> rather than a closure: the reserved range 124..127 names i0, i1, i2, i3 - ONE FIELD
    // >>> VALUE PER INTERNAL REGISTER - and an internal register is four 32-bit lanes, which is
    // >>> how `internal_base` lays them out. So one unit of the field is FOUR scalar lanes here,
    // >>> where for an ordinary temp/pa/output register it is one or two.
    //
    // This is the case the notes below say the corpus could not separate ("one program packs
    // four channels into an INTERNAL register, where a unit of the field is a whole INTERNAL
    // REGISTER"). A baseball title's ground material settles it, and the witness is a whole
    // idiom rather than a fit: its vertex program repeats one VPCK twice from i1, filling the
    // NORMAL and then the TANGENT, and the two instructions that follow are a DOT3 of the two
    // triples and a `T - (N.T)N` MAD - textbook Gram-Schmidt. Under a stride of 2 the second
    // iteration lands on scalar base 6, which is not any internal register's base and which the
    // field cannot even encode; the normal's third component is overwritten by the tangent's
    // first, the dot is of two overlapping triples, and the re-orthogonalised tangent comes out
    // as the ZERO VECTOR over part of the mesh. The fragment then normalises that zero -
    // `Rsq(0)` is +inf and `inf * 0` is a NaN - and the surface is stored BLACK. Under a stride
    // of 4 the iterations are i1 and i2, the dot is `N . T`, and the black is gone.
    //
    // `VITARS_GXP_PACK_INTERNAL=0` is the ARM BACK to the old stride, so both readings are
    // reachable from ONE build [[vitaslop-browser-ab-needs-a-negative-control]].
    if std::env::var("VITARS_GXP_PACK_INTERNAL").as_deref() != Ok("0")
        && matches!(
            r7_dest_bank_index(bits(word, 33, 32) as u8, bits(word, 27, 21)),
            Some((Bank::Internal, _))
        )
    {
        return 4;
    }
    // >>> EVERY OTHER DESTINATION STEPS ONE REGISTER PER UNIT - the field's own unit, whatever
    // >>> the destination FORMAT. The 32-bit forms used to step two, and it was wrong.
    //
    // The "two for a 32-bit destination" rule was read off a DOT4 closure measured while the
    // destination was taken from the SRC0 byte of the SMLSI (23:16). The face/skin program then
    // moved the destination to the DEST byte (31:24, `pack_dest_slot`), and the multiplier was
    // never re-read against it. Re-read, the same witness says ONE: a particle program (three
    // blobs of one title) opens with `SMLSI [2,1,1,1]` and packs two F32 pairs `x2` into the
    // operand a following DOT4 reads at `pa[8..11]` (and again at `pa[0..3]`). Dest byte 2 at one
    // register a unit writes `pa[8..9]` then `pa[10..11]` - the dot's four lanes exactly; at two
    // it writes `pa[12..13]` and the dot reads two lanes nothing wrote.
    //
    // A second, independent witness closes the same way and REFUTES the two outright: another
    // title's post-process vertex SECONDARY packs three F16 pairs into `sa[10]`, `sa[8]`,
    // `sa[6]`, then unpacks them `x3` to F32 under `SMLSI [-2,1,-1,1]` (source walk 10, 8, 6 -
    // exactly those three). At one register a unit the destinations are `sa[4]`, `sa[2]`,
    // `sa[0]` - the three registers its primary's three texcoord MADs read, one each; at two
    // they are 4, 0, -4, and the third iteration addresses a register that does not exist.
    //
    // So the unit is the FIELD's, as the reference's own `(dest, src1, src2) = (1, 2, 2)` says
    // and as the F16 and 16-bit forms were already measured to step: one register for a
    // seven-bit direct destination, one whole internal register (above) for the reserved
    // range. `VITARS_GXP_PACK_DEST_X2=1` is the arm back to the old F32 multiplier.
    //
    // The 8-bit and C10 destinations (0, 1, 2, 7) keep the old 2, deliberately: no corpus
    // carries a repeating pack into one, so neither reading has a witness, and the field-unit
    // rule every measured format obeys is a strong prior, not a measurement.
    match bits(word, 40, 38) {
        6 if std::env::var("VITARS_GXP_PACK_DEST_X2").as_deref() == Ok("1") => 2,
        3..=6 => 1,
        _ => 2,
    }
}

/// The SMLSI slot a repeating 0x40 VPCK's DESTINATION steps under: slot 0, the DEST byte
/// (31:24), as for every other group's destination. `VITARS_GXP_PACK_DEST_SLOT=1` is the
/// arm back to the old src0-byte reading.
///
/// >>> MEASURED, and it reverses a closure that predates the stride-4 INTERNAL destination.
/// A football title's face/skin program repeats one 16-bit `PackToInt` of its four blend
/// indices under `SMLSI [9,1,1,1]`: slot 0 lands the second pair in `pa[12]` - free by then,
/// and exactly where the `PackIntCopy` below reads index 3 - while slot 1 lands it in `pa[4]`,
/// the TANGENT the program dots against the bone rows forty instructions later. Over the whole
/// corpus (`census_repeating_pack_destinations_live_or_dead`), slot 0 turns ten later
/// iterations from written-and-never-read into read (internal i1 -> i2 fills whose second write
/// used to land back on i1) and slot 1 wins one, a symmetric three-iteration case.
pub(super) fn pack_dest_slot() -> usize {
    use std::sync::OnceLock;
    static SLOT: OnceLock<usize> = OnceLock::new();
    *SLOT.get_or_init(|| {
        std::env::var("VITARS_GXP_PACK_DEST_SLOT")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&s| s < 4)
            .unwrap_or(0)
    })
}

/// Whether a load-index word's bits 46:44 repeat it (`VITARS_GXP_IDX_REPEAT=0` is the arm
/// back). See the 0x14 arm of [`repeat_extra_iterations`].
pub(super) fn load_index_repeats() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VITARS_GXP_IDX_REPEAT").as_deref() != Ok("0"))
}

pub(crate) fn repeat_operands(word: u64) -> Option<Vec<RepeatOperand>> {
    let op = |slot, stride| RepeatOperand { slot, stride, moe: true };
    // An operand whose per-iteration advance is the instruction's own, not the MOE's.
    let fixed = |stride| RepeatOperand { slot: 0, stride, moe: false };
    match opcode1(word) {
        // 0x38 VMOV (`decode_grp_38`). Every operand is a SIX-bit field: dest `dest_n` (23:18),
        // src1 `src1_n` (11:6), src2 `src2_n` (5:0), src0 `src0_n` (17:12) - so all stride 2.
        // `move_type` (47:46) 0 is the unconditional form `dest = src1`, which has no src0 and
        // no src2 operand at all; any other form is the conditional select, whose sources are
        // pushed in the order (src1, src2, src0).
        0x07 if bits(word, 47, 46) == 0 => Some(vec![op(0, 2), op(2, 2)]),
        0x07 => Some(vec![op(0, 2), op(2, 2), op(3, 2), op(1, 2)]),
        // 0x40 VPCK (`decode_grp_pack`). The destination is a SEVEN-bit field `dest_n` (27:21)
        // and the single source is a SIX-bit field (13:8) - strides (1, 2), the reference's own
        // repeat multipliers.
        //
        // The SOURCE's SMLSI slot is 1, MEASURED, and it is NOT the slot the sibling VMOV uses.
        // Two independent populations of repeating VPCKs in one title's corpus say so:
        //
        //   dest 46 src 62, smlsi [slot0,slot1,slot2,slot3] = [ 3,  3,  1, -4]   (6 blobs)
        //   dest 46 src  0, smlsi [slot0,slot1,slot2,slot3] = [ 2,  2, -4, -4]   (2 blobs)
        //
        // It closes arithmetically: this VPCK writes packed F16 halves from F32 sources, so one
        // iteration's dest advance in HALVES must equal its source advance in FLOATS. Slot 1
        // gives (3 regs = 6 halves, 3*2 = 6 floats) and (2 regs = 4 halves, 2*2 = 4 floats);
        // slot 2 gives 6 halves from 2 floats, and 4 halves from a source stepping to register
        // -16, which is not a register at all. (Slot 0 carries the same value as slot 1 in every
        // repeating VPCK in every corpus, so the closure cannot separate those two and does not
        // need to.)
        //
        // >>> THE DESTINATION'S SLOT IS 2, AND IT USED TO BE 0. That reading came from the same
        // two populations, where it was not a measurement but the only thing left: with slot 0
        // and slot 1 equal, "the two live operands are dest and src0" fits, and so does anything
        // else. A fourth title's corpus separates them, three ways, and every one of the three
        // rules slot 0 out:
        //
        //  * IT ADDRESSES OUTSIDE THE REGISTER FILE. `dest_n 0` under `[-10,-10,6,6]` steps to
        //    register -10, and `dest_n 125` under `[3,3,1,-1]` steps to 128. Two shipped
        //    instructions in two programs. Slot 2 leaves the file on neither, and on no other
        //    repeating VPCK in any corpus.
        //  * ITS SECOND DESTINATION IS DEAD. Take the register each candidate's second iteration
        //    writes and ask whether anything READS it before overwriting it: on the two
        //    instructions where the candidates differ and the answer is knowable, slot 2's is
        //    live and slot 0's is written and never read (`dest_n 20` under `[8,8,-18,-18]`
        //    steps to `pa[28]`, which nothing reads; slot 2 steps to `pa[2]`, which the next
        //    instruction but one multiplies).
        //  * IT SKIPS AND REVERSES. Several of these VPCKs write the INTERNAL registers
        //    (`dest_n` 124..127). Under slot 2 every one of them walks CONSECUTIVE internals -
        //    i0 then i1, i1 then i2 - which is what a pack filling them does. Under slot 3 one
        //    of them skips i1 and another runs backwards from i1 to i0, which is why the
        //    destination is slot 2 and not slot 3, the only other candidate the first two tests
        //    leave standing.
        //
        // >>> AND THE DESTINATION'S MULTIPLIER IS 2 UNLESS THE DESTINATION IS F16 - SUPERSEDED:
        // >>> it is 1 for every non-internal form again, under the DEST byte. Both closures below
        // >>> were measured under the src0 byte; see `pack_dest_stride` for the re-reading.
        //
        // It was 1 for every form, which is right for the F16 destination the two populations
        // above carry and wrong for every other one - because the multiplier is a property of
        // the destination's DATA TYPE, exactly as the source's double-register scaling is. An
        // F16 destination packs TWO values into a register, so one unit of the field is one
        // register; a 32-bit one holds a single value, so a unit is two.
        //
        // Two independent closures in a fourth title's corpus require the 2, and both are
        // whole-program arguments rather than a fit:
        //
        //  * A SKINNED MESH's blend indices. One `PackToInt` (dest format S16) with a
        //    two-channel mask, repeated twice, over the four indices at `pa[12..15]`. Under a
        //    multiplier of 1 it writes `pa[8],pa[9]` and then `pa[9],pa[10]` - the second
        //    iteration OVERWRITES the first's second index with the third, and the two
        //    `bone * 48 + base` lookups that follow read the wrong matrices out of the bone
        //    array. Under 2 it writes `pa[8],pa[9]` then `pa[10],pa[11]`, which is the four
        //    indices in the four registers, and the two lookups read `pa[8]` and `pa[9]`.
        //  * A DOT4's vector source. Two `Pack`s (dest format F32, two-channel masks) fill the
        //    operand a following four-component DP reads at `pa[8]`, which spans `pa[8..11]`.
        //    Under 1 they write `pa[8],pa[9]` and `pa[9],pa[10]`, leaving `pa[11]` - a lane of
        //    the dot - never written. Under 2 they write `pa[8..9]` and `pa[10..11]`, exactly
        //    the four the dot reads.
        //
        // No repeating VPCK in any corpus leaves the register file under this rule. What it
        // does NOT establish is the FOUR-channel F32 form: one program packs four channels into
        // an internal register, where a unit of the field is a whole internal register rather
        // than a 32-bit one, and no closure in this corpus separates the readings for it.
        // A two-source pack (32-bit source, upper components from `src2_n`) carries its second
        // source in slot 3, stepping as any six-bit source field does.
        // Under the top-down byte order the MEASURED destination byte (23:16, the three-way
        // closure above) is the src0 slot, the source is src1 (15:8, which the ISA also names
        // as VPCK's source), and the second source is src2 (7:0).
        0x08 => Some(vec![op(pack_dest_slot(), pack_dest_stride(word)), op(2, 2), op(3, 2)]),
        // 0x50 VBW family (`decode_grp_bitwise`): dest `dest_n` (27:21), src1 (13:7) and src2
        // (6:0) are all SEVEN-bit fields - "repeat multipliers all 1". An immediate src2 is
        // folded into the op at decode and is not an IR source, so the list is dest, src1, and
        // src2 only when it is a register; a shorter `srcs` simply consumes fewer entries.
        //
        // >>> THE REGISTER SOURCE'S SLOT IS 1, AND IT USED TO BE 2. What settles it is the
        // CLOSURE of the loads that feed these repeats, in two independent programs of one
        // title, and it is the same argument that fixed the VPCK destination:
        //
        //   a 4-element MemLoad at B, then a VBW repeat reading B+2, B+3, B+4
        //
        // - one register PAST the load, in every instance. Under slot 2 (+1 in the SMLSI in
        // force) that last read is a register nothing has written; under a -1 walk the three
        // reads are B+2, B+1, B, every one inside the load. The same pair of programs carries
        // a SECOND load-and-repeat where the walk is two iterations, and -1 closes that too.
        //
        // Slot 1 and slot 3 both carry -1 in that SMLSI, so one instance cannot separate them.
        // A THIRD instance does: the skinned-character program's second repeat runs under
        // `0xfa100000e001ff01`, where slot 3 is -32 and would read sa[4] - a DATA-container
        // register, not data - while slot 1 is -1 and lands inside its load. Slot 1 is the only
        // value that closes all three.
        //
        // The title's world program then programs slot 1 in SWIZZLE mode for a later repeat,
        // which is itself corroboration that slot 1 is the one a VBW consults - and is why
        // `unroll_repeats` models the component walk rather than refusing it.
        //
        // >>> UNDER THE TOP-DOWN BYTE ORDER (see `decode_smlsi`) the byte those closures
        // >>> measured - 15:8 - IS the src1 byte, so the source sits on its ROLE's slot, 2.
        // The three-way closure above is about a BYTE, and it still holds: `0xfa100000ff01ff01`
        // carries -1 at 15:8 and `0xfa100000e001ff01` carries -1 there too (with -32 at 31:24
        // and +1 at 7:0). Read as slot 1 under the new order (byte 23:16, +1) the same repeats
        // walked one register PAST their loads again and 18 pairs of a baseball title's corpus
        // refused to link; on slot 2 all 40 link.
        0x0a..=0x0d => Some(vec![op(0, 1), op(2, 1), op(3, 1)]),
        // 0x14 load-index (`decode_grp_i16mad`): the destination is the SEVEN-bit [27:21]
        // field... read as [25:21] with its bank bit, and the source the six-bit [19:14] -
        // both DIRECT (no double-register scaling), so both stride 1. Destination on the dest
        // slot and source on src0's, the ISA order; the closure is `repeat_extra_iterations`'s
        // note for this group.
        0x14 if i16mad_is_load_index(word) => Some(vec![op(0, 1), op(1, 1)]),
        // 0x18 DOT (`decode_grp_18_dot`), and it is the one group whose repeat is not a plain
        // register walk - see [`dot_repeat_extra`]:
        //
        // * the DESTINATION advances one LANE per iteration, because a DP writes a scalar into
        //   one channel and the next iteration writes the next channel. In this IR a masked
        //   destination writes lane `index + channel`, so a single-channel mask plus a stride
        //   of ONE lane expresses that exactly (`decode_grp_18_dot` refuses any other mask).
        //
        //   >>> AND THAT ADVANCE IS INTRINSIC, NOT MOE-GOVERNED. It used to be routed through
        //   the SMLSI destination byte, which is invisible while the state is its default
        //   `Increment(1)` - every repeating DP in four corpora runs under exactly that - and
        //   wrong the moment a program programs the state. A golf lit-material vertex program
        //   opens `SMLSI [7, 7, 1, 1]` and then transforms its position with a three-iteration
        //   DP: the source byte 1 walks the matrix rows correctly (stride 4 -> sa[0], sa[4],
        //   sa[8]) while the destination byte 7 sent the three results to `o[0]`, `o[7]` and
        //   `o[14]` - two varying lanes - leaving clip `y` and `z` unwritten, which is what
        //   `[o0 -1 -2 o3]` was. Under the intrinsic advance they land in `o[0..3]` beside the
        //   `w` the next instruction copies, and the program's clip position closes. The
        //   channel walk is the DP's own; the MOE has nothing to step it with.
        // * op1, the R6 vector source, advances by a whole four-register SLOT - see the block
        //   below for why that is the slot width and not `c3_en`, and why the advance is the
        //   DP's own rather than the MOE's - which is what makes successive iterations read
        //   successive rows of a matrix laid out at consecutive registers.
        // * op2 is an INTERNAL register (RI2, a 2-bit selector, not a register field). It is
        //   the vector being transformed and it does not move; a 2-bit selector has nowhere to
        //   step to in any case.
        0x03 if bits(word, 53, 53) == 0 => {
            // >>> THE VECTOR SOURCE STEPS A WHOLE FOUR-REGISTER SLOT, NOT `c3_en` CHANNELS.
            // This used to advance by the number of channels the DP SUMS (3 or 4 from bit 52),
            // which is right for a 4-component DP and wrong for a 3-component one - and a
            // 3-component DP over a matrix is exactly how a program transforms a NORMAL.
            // A golf title's world material opens with a three-iteration 3-component DP whose
            // source is `PrimaryAttr[28]`; its rows are the `modelWorldX/Y/Z` attributes, which
            // the container declares at lanes 28, 32 and 36 - FOUR apart, because each is a
            // declared float4. Stepping by three read `pa[28]`, `pa[31]`, `pa[34]`: row 0
            // correct, row 1 straddling `modelWorldX.w`, row 2 straddling `modelWorldY.zw`.
            // The world normal came out wrong, `dot(normal, g.Light.position)` came out
            // non-positive over the whole course, `max(N.L, 0)` killed the diffuse term and the
            // terrain rendered BLACK. Stride 4 fits both widths at once: the 4-component DPs
            // that walk a 4x4 matrix at consecutive registers are unchanged, because their
            // rows are four apart too. `c3_en` says how many channels are SUMMED; it does not
            // say how far the next iteration's operand slot begins.
            //
            // >>> AND THAT FOUR-REGISTER SLOT IS INTRINSIC, NOT MULTIPLIED BY THE MOE - the same
            // >>> correction the DESTINATION above already carries, for the same reason.
            // Routing it through the SMLSI source byte is invisible while the state is
            // `Increment(1)`, which is what every repeating DP that motivated the stride-4
            // reading runs under, and wrong the moment a program programs anything else. A baseball title's
            // CROWD-ATLAS bake (`vert_843ba650`, pair 713e7c1416ebf530) opens
            // `SMLSI [2, 2, 2, 2]` and then builds its clip position with a three-iteration
            // 4-component DP whose source is `PrimaryAttr[20]`. Its rows are the
            // `InstanceMatrix3x4[0..2]` attributes, which the container declares at 20, 24 and
            // 28 - four apart, each a declared float4. Multiplied by the MOE's 2 the three
            // iterations read `pa[20]`, `pa[28]` and `pa[36]`: row 0 correct, row 1 reading
            // `InstanceMatrix3x4[2]` where row 1 belongs, and row 2 reading a register PAST the
            // program's own declared PA count (36), so clip `z` came out of nothing. Every
            // crowd instance then took its Y from the third matrix row, whose translation is
            // CONSTANT across the mesh, and the 256x256 sprite sheet baked eleven tapering
            // WEDGES instead of a crowd - which is what the stands behind the batter are made
            // of [[vitaslop-a-repeating-vpck-into-an-internal-register-steps-four]].
            //
            // The intrinsic reading is the only one that fits all three witnesses at once: this
            // program (SMLSI 2, rows 4 apart), its sibling `vert_843b9ce8` (SMLSI 1, rows 4
            // apart, which the MOE reading also gets right) and the golf title's world material
            // (rows 4 apart). A MOE-governed source would have to read a different stride out
            // of each, and there is no stride that does.
            let _ = bits(word, 52, 52);
            // >>> EXCEPT WHEN BIT 47 IS SET: THEN THE SOURCE IS MOE-GOVERNED, TWO REGISTERS A UNIT.
            //
            // The intrinsic four is right for every repeating DP whose bit 47 is CLEAR - golf's
            // `modelWorldX/Y/Z` transforms under the default state, and the crowd-atlas bake above
            // under `SMLSI [2,2,2,2]`, which a MOE reading would have sent to pa[20]/pa[28]/pa[36].
            // It is wrong for the two whose bit 47 is SET. The baseball title's crowd-PEOPLE program
            // (`vert_843b87e4`) and its sibling (`vert_843b9ce8`) run a TWO-iteration 4-channel DP
            // over `InstanceMatrix3x4` under `SMLSI [1,1,4,4]`, and compute row 1 with a SEPARATE
            // dot - so the repeat must read rows 0 and 2, eight registers apart. Stepping four
            // made world z a copy of world y, the projection then drove clip x and y from the same
            // value, and every crowd member rasterised as a diagonal line of dots: MEASURED on the
            // GPU with the world xy a proper 2D blob and the clip output a 14-pixel line, and by
            // hand from the capsule's own bytes (a person at NDC x[-0.38,-0.22] y[-0.98,-0.52]).
            //
            // The op1 register field counts PAIRS of 32-bit registers, so one MOE unit is two
            // registers - the same scaling every six-bit field here carries - and byte 4 gives
            // the eight. Which of the src1/src2 bytes governs it is NOT settled: every bit-47
            // repeating DP in the corpus has them equal. `VITARS_GXP_DP_MOE_BIT47=0` restores the
            // intrinsic four for every DP.
            //
            // >>> AND BIT 48 SAYS WHICH SOURCE WALKS. Set (the crowd pair, a fighting title's two bone dots):
            // op1 steps as above. CLEAR: op1 HOLDS and the INTERNAL op2 steps one register per
            // iteration, whatever the SMLSI says - three programs, three SMLSIs ([1,1,-2,-2],
            // [1,1,2,2], swizzle mode), one answer, and each proven by a load that is otherwise
            // dead. The baseball title's `vert_84377374` loads `i1 = sa40`, `i2 = sa36` and never reads `i2`
            // again: the repeat is `(dot(pa8, sa40), dot(pa8, sa36))`, a planar UV projection.
            // A football title's `frag_9091b740` loads `i1 = sa72`, `i2 = sa76`, repeats twice, then carries
            // on BY HAND with `i2 = sa80` and `sa84` - four matrix rows against one `Temp8`.
            // Its `vert_90c06100` loads `i0,i1,i2 = t0,t4,t8` and writes `i0.xyz`: a 3x3
            // transform of `pa8`. Stepping op1 instead read the raw Normal/UV1 attributes as
            // matrix rows (baseball) and overwrote the operand it was reading (football vert).
            if bits(word, 47, 47) == 1 && crate::link::arm_on(crate::link::DP_MOE_BIT47_ARM) {
                if bits(word, 48, 48) == 0 {
                    return Some(vec![fixed(1), fixed(0), fixed(4)]);
                }
                return Some(vec![fixed(1), op(2, 2), op(3, 0)]);
            }
            // >>> BIT 47 CLEAR WITH BIT 48 SET: BOTH SOURCES WALK, one internal register each.
            //
            // The corpus holds exactly three such words (a census over 1,147 blobs: every other
            // bit-47-clear repeating DP has bit 48 clear), and all three are the same idiom -
            // `188118820151a23c` in two of a baseball title's vertex programs, `188118820011a23c`
            // in a fighting title's character program - a two-iteration 3-channel DP whose BOTH
            // operands are internal registers, followed by an `rsq` of each result and a scale of
            // the matching vector by it. That is NORMALISING TWO VECTORS, `i0` and `i1`: the second
            // result scales `i1`, so it must be `|i1|^2`. Holding op2 read `dot(i1, i0)` instead -
            // for a normal and tangent a value near zero or negative - the `rsq` went to inf/NaN
            // and the NaN rode a varying into the fragment stage. MEASURED on the fighting title:
            // `rsq` of -4623 at #112, the light vector NaN over most of each fighter's body, and
            // the toon ramp read at a NaN coordinate - every fighter drew BLACK. On the baseball
            // title the same NaN feeds a varying the phone's GPU and the desktop's treat
            // differently. `VITARS_GXP_DP_B48_BOTH=0` is the arm back.
            if bits(word, 48, 48) == 1 && crate::link::arm_on(crate::link::DP_B48_BOTH_ARM) {
                return Some(vec![fixed(1), fixed(4), fixed(4)]);
            }
            Some(vec![fixed(1), fixed(4), op(3, 0)])
        }
        // 0x30 VCOMP (`decode_grp_30`), the scalar transcendentals. Like the DOT above, its
        // repeat is not a register walk: the op reads ONE source component, applies rcp/rsq/
        // log/exp and writes ONE destination channel, so successive iterations step a CHANNEL
        // at each end while both register numbers stay put.
        //
        // In this IR both of those ARE a stride of one: a masked destination writes lane
        // `index + channel`, and a source with a broadcast swizzle reads `index + component`,
        // so advancing either operand's index by one is exactly advancing its channel by one.
        //
        // MEASURED, and by the strongest witness there is - THE COMPILER'S OWN UNROLLED FORM OF
        // THE SAME OPERATION, in the very blob that carries the repeat. That fragment program
        // writes the identical idiom out longhand four times over:
        //
        //   Exp pa[2].x <- t[12].x   Exp pa[2].y <- t[12].y   Exp pa[2].z <- t[12].z
        //   Exp pa[2].x <- pa[4].x   Exp pa[2].y <- pa[4].y   Exp pa[2].z <- pa[4].z
        //
        // - consecutive lanes at both ends, registers fixed - and the two-iteration repeat at
        // instruction 76 is the same `Exp pa[2].x <- pa[2].x`. Reproducing those sequences is
        // the whole test, and it rules out both MOE readings on the SMLSI actually in force
        // (`[dest 1, src0 4, src1 2, src2 2]`, over seven-bit DOUBLE-scaled fields): a
        // MOE-governed destination steps two registers and writes `pa[2]` then `pa[4]`, SKIPPING
        // the lane the longhand form writes, and a MOE-governed source jumps eight.
        //
        // The single-channel mask is REQUIRED, not assumed: a lane stride only expresses a
        // channel walk when the mask names one channel, so any other mask stays blocked rather
        // than unrolling into a wrong set of lanes.
        0x06 if bits(word, 3, 0).count_ones() == 1 => Some(vec![fixed(1), fixed(1)]),
        // 0x15 IMAD32 (`decode_grp_imad32`). Every operand is a SEVEN-bit field - dest 27:21,
        // src0 20:14, src1 13:7, src2 6:0 - so every stride is 1.
        //
        // >>> WHAT IS MEASURED HERE IS THE STEPS, NOT THE SLOT NUMBERS, AND THE CALLER REFUSES
        // >>> EVERY STATE THAT COULD TELL THEM APART.
        //
        // A football title repeats one of these three times and then reads the three results
        // as POINTERS, which is what pins each operand's advance:
        //
        //   #54  (x3)  pa[?] = pa[?] * <imm 16> + sa[77]
        //   #63  r[4]  = mem[pa[2]]   #64  r[0] = mem[pa[1]]   #65  pa[12] = mem[pa[0]]
        //
        //  * THE DESTINATION STEPS. `pa[0]`, `pa[1]` and `pa[2]` are all read as pointers three
        //    instructions later and NOTHING else in the program writes `pa[1]` or `pa[2]`, so a
        //    destination that stood still would leave two loads addressing registers nothing
        //    ever wrote.
        //  * `src2` DOES NOT. It is `sa[77]`, which is the bound buffer's base address - the
        //    same register the program's six OTHER memory loads all read. Stepping it would
        //    give three different buffers for one array.
        //  * `src1` DOES NOT, and cannot: it is an inline IMMEDIATE, the bone-matrix stride 16,
        //    which every other IMAD32 in the program also carries. There is no register field
        //    under it to step, and stepping the literal would make the stride 16, 17, 18.
        //  * `src0` STEPS, by elimination and by use: the three products are three different
        //    bone rows, and `pa[19]`/`pa[20]` are read by nothing else.
        //
        // The state in force is `[0, 1, 1, 1]`: exactly one slot holds zero. So src2 is on slot
        // 0 and the other two are on slots that all carry the SAME increment - which is why
        // the numbering below cannot be read off this word, and why `unroll_repeats` blocks
        // this group whenever slots 1..3 disagree, where the choice would change the answer.
        //
        // >>> UNDER THE TOP-DOWN BYTE ORDER the zero byte of that `[0, 1, 1, 1]` state is 7:0 -
        // >>> the src2 byte - so the non-stepping base address sits on src2's own slot, and
        // >>> the two stepping operands on theirs. The steps measured above are unchanged;
        // >>> what the order settles is which byte each operand reads, so the state no longer
        // >>> has to be uniform across the other three slots.
        0x15 if imad32_src1_is_inline_immediate(word) => {
            Some(vec![op(0, 1), op(1, 1), fixed(0), op(3, 1)])
        }
        _ => None,
    }
}

/// Whether a group-0x15 IMAD32's `src1` is an inline literal rather than a register.
///
/// A repeat steps an operand's REGISTER FIELD; an immediate has no register under it, and
/// stepping the literal would change the multiplier. [`repeat_operands`] only describes this
/// group's repeat for the immediate form, so anything else stays blocked.
pub(crate) fn imad32_src1_is_inline_immediate(word: u64) -> bool {
    bits(word, 49, 49) != 0 && bits(word, 31, 30) & 3 == 2
}

/// The LIMM member's destination and 32-bit immediate - see [`Op::Limm`] for the evidence.
///
/// Returns `Op::Limm` with the assembled value; the destination is filled in by the caller,
/// which owns the `Instr`. An index-mode destination has no register to write, so it keeps the
/// blocked path rather than inventing one.
/// The SMBO `src1` base offset, or `None` when the word is not an SMBO.
///
/// The state walk in [`crate::usse::smbo_states`] is what applies it; this is only the field.
pub(crate) fn smbo_src1_base(word: u64) -> Option<u16> {
    (opcode1(word) == 0x1f && bits(word, 58, 56) == 0b011 && bits(word, 53, 52) == 0b01)
        .then(|| bits(word, 23, 12) as u16)
}

pub(super) fn limm_value(word: u64) -> u32 {
    let low = bits(word, 20, 0);
    let mid = bits(word, 40, 36);
    let high = bits(word, 48, 44);
    let top = bits(word, 54, 54);
    (top << 31) | (high << 26) | (mid << 21) | low
}

pub(super) fn limm_op(word: u64) -> Op {
    Op::Limm { value: limm_value(word) }
}

pub(super) fn decode_grp_flow(word: u64) -> Instr {
    let op2 = bits(word, 58, 56);
    let opcat = bits(word, 53, 52);
    let opcat_extra = bits(word, 54, 54);

    // Identify the member (order matches the ISA reference: specific members before the
    // broad catch-all). Returns the classified op and, for a no-op member, `None` blocked.
    let (op, blocked): (Op, Option<&'static str>) = if (op2 == 0b010 && bits(word, 54, 52) == 0b100)
        || (opcat_extra == 0 && opcat == 0 && bits(word, 42, 40) == 0b101)
    {
        // PHAS (a phase declaration header) and NOP. Different instructions, same absence of a
        // data effect, so they classify identically.
        (Op::Nop, None)
    } else if op2 == 0b010 && opcat == 0b01 {
        (Op::Todo("flow smlsi (repeat-state) not modeled"), Some("0xF8 SMLSI repeat/swizzle state not modeled - would mis-address later instructions"))
    } else if op2 == 0b011 && opcat == 0b01 {
        // SMBO: four 12-bit BASE OFFSETS added to later instructions' register numbers. Only
        // the `src1` slot at [23:12] is established - see [`crate::usse::smbo_states`] for the
        // two-program closure that pins it and for what the state does - so a word that
        // programs any other slot is refused rather than applied on a guessed field order.
        let others = bits(word, 11, 0) | bits(word, 35, 24) | bits(word, 47, 36);
        let src1 = bits(word, 23, 12);
        let why = if others != 0 {
            Some(
                "0xF8 SMBO programs a base-offset slot other than src1, and which 12-bit field is which is not established",
            )
        } else if src1 != 0 && bits(word, 50, 50) != 0 {
            // Bit 50 varies between the two all-zero RESET words the same program emits
            // interchangeably, so it cannot change what an all-zero word does. What it does to
            // a NON-zero one is unknown, and no word in any corpus sets both.
            Some("0xF8 SMBO with bit 50 set AND a non-zero base offset is outside the corpus")
        } else {
            None
        };
        (Op::Nop, why)
    } else if op2 == 0b001 && opcat == 0b11 {
        (Op::Kill, None)
    } else if op2 == 0b100 && opcat == 0b10 {
        // LIMM: `dest = <32-bit immediate>`. See [`Op::Limm`] for the layout and the evidence.
        //
        // >>> THE REFUSAL THIS REPLACES OUTLIVED THE CORPUS THAT WROTE IT. It said the corpus
        // "contains exactly TWO LIMM words, both from one program", and that the second REFUTES
        // both candidate destination readings - one overwriting "a live blend index". A
        // football title's corpus carries 29 LIMMs over six distinct words, and the "live blend
        // index" was an artefact: the instruction that read it is a VMOVCU8, which this decoder
        // was reading through the FLOAT operand numbering. It is a non-float move, so its
        // operands are not doubled, and under the undoubled reading it is not a blend index at
        // all - it is `select(CONSTANT, packed_pair)`, and the constant is this LIMM's.
        (limm_op(word), None)
    } else if op2 == 0b011 && opcat == 0b11 {
        // DEPTHF (spec F8.7): write `src0` - a scalar - into the fragment depth output.
        //
        // `two_sided` (bit 39) and `feedback` (bits 38:37) select variants whose extra
        // behaviour the reference does not resolve, and neither is a detail that can be
        // ignored: a depth WRITE is what the depth test then compares against, so a variant
        // silently treated as the plain form would sort the whole surface wrongly. Both are
        // zero on the only DEPTHF this corpus contains, so anything else blocks.
        let mut d = None;
        if bits(word, 39, 39) != 0 {
            d = Some("0xF8 DEPTHF two-sided variant not modeled");
        } else if bits(word, 38, 37) != 0 {
            d = Some("0xF8 DEPTHF feedback mode not modeled");
        }
        (Op::DepthF, d)
    } else if opcat_extra == 0 && opcat == 0 {
        // BR (branch) family. `br_op` (bits[40:39]) selects the member within it: 0 is a plain
        // branch, and the reference's return shape carries 2. The word EVERY captured vertex
        // program emits at instruction #1 (0xf800094000000000, immediately after the PHAS
        // prologue) carries br_op = 2 with a ZERO displacement and no predicate, so under either
        // reading it cannot move the program counter across any instruction - it neither skips
        // forward over code nor loops backward over it - and a linear decode is semantically
        // unaffected. That is validated across 13 vertex blobs: they compute o0..o3 clip
        // position + varyings after it, and the title renders. It stays a structural no-op.
        //
        // br_op == 0 with a displacement is genuine control flow, which
        // [`crate::wgsl::emit_body`] reconstructs as structured WGSL. `save_link` (bit 41) marks
        // a branch-with-link (a call), whose matching return is not modelled, so it blocks.
        let br_off = bits(word, 19, 0);
        let br_op = bits(word, 40, 39);
        let save_link = bits(word, 41, 41) == 1;
        if br_off == 0 && op2 == 0 {
            (Op::Nop, None)
        } else if br_op != 0 {
            (Op::Todo("flow branch (non-branch br_op)"), Some("0xF8 BR with a displacement and a non-branch br_op is not modelled"))
        } else if save_link {
            (Op::Todo("flow branch-with-link"), Some("0xF8 BR save_link (branch-with-link / call) not modelled"))
        } else {
            // The offset is a 20-bit count of 64-bit instruction words relative to the branch's
            // own program offset. It is two's-complement signed only when `br_type` (bit 38) is
            // set AND the field's own sign bit (bit 19) is set; otherwise it is the raw
            // non-negative value (spec F8.2).
            let br_type = bits(word, 38, 38) == 1;
            let signed = br_type && (br_off & (1 << 19)) != 0;
            let rel = if signed { (br_off as i32) - (1 << 20) } else { br_off as i32 };
            if rel == 0 {
                // A PREDICATED zero-displacement branch: under the offset convention above its
                // target is the branch itself, i.e. an infinite loop whenever the predicate
                // holds, which no shader compiler emits. That makes the word evidence that the
                // convention is wrong for it rather than a case to translate, so it blocks.
                // (The UNCONDITIONAL zero-displacement word is handled above: it is the
                // universal prologue, and is a no-op under either convention.)
                (Op::Todo("flow branch (zero displacement)"), Some("0xF8 BR with a zero displacement and a predicate is not a structurable skip"))
            } else {
                (Op::Branch { rel }, None)
            }
        }
    } else {
        // SPEC catch-all (its discriminant fixes only the top 5 bits; op2/opcat are
        // don't-cares). It is a documented NO-OP: it writes no register/predicate/output and
        // does not touch the o0/pa0 colour path. In real fragment shaders it appears once,
        // at the end (e.g. the word 0xf920000000000000), so it is safe to emit nothing.
        (Op::Nop, None)
    };

    // KILL carries its OWN 2-bit predicate at bits[42:41] rather than the group's usual
    // ExtPredicate slot, and the reference describes two conflicting orderings for it:
    // the analyzer's (0 NONE, 1 NEGP0, 2 NEGP1, 3 P0) and a plain ShortPredicate
    // (0 NONE, 1 P0, 2 P1, 3 NEGP0). The corpus settles it. Every KILL in it is preceded,
    // two instructions earlier, by a VTST that writes p1 with `albedo.a - threshold >= 0`
    // ("the texel passes the alpha test") and carries this field as 2. A discard must run when
    // that test FAILS, so 2 is NEGP1 - the analyzer ordering. Under the ShortPredicate reading
    // it would be P1, i.e. discard exactly the texels that passed, which erases the surface
    // and keeps the transparent parts: the inverse of an alpha test.
    let pred = if matches!(op, Op::Kill) {
        match bits(word, 42, 41) {
            0 => Predicate::Always,
            1 => Predicate::IfNotP(0),
            2 => Predicate::IfNotP(1),
            _ => Predicate::IfP(0),
        }
    } else if matches!(op, Op::Branch { .. }) {
        // A branch reads the group's normal ExtPredicate slot (bits[58:56]) as its CONDITION,
        // and unlike an ALU op it cannot be treated as unpredicated: the predicate IS the
        // control flow, so an unresolved encoding (PN) must reach the emitter as `Raw` and
        // block there rather than silently becoming "always taken".
        ext_predicate(op2)
    } else {
        Predicate::Always
    };

    // DEPTHF is the one member of this group with a data operand: `src0` (bank bit 36 + ext
    // bit 51, number bits 20:14) holds the depth. The number is read DIRECT, not
    // double-register scaled: scaling belongs to the float data types (spec A.3), and this
    // group carries no data-type field at all to select one. The corpus cannot separate the
    // two readings on its own - its single DEPTHF names register 0, where they agree - so the
    // argument has to come from the encoding, and it does.
    let srcs = if matches!(op, Op::DepthF) {
        let sel = bits(word, 36, 36);
        let ext = bits(word, 51, 51);
        // Spec A.2, src0 bank: ext=0 -> 0 TEMP / 1 PRIMATTR; ext=1 -> 0 OUTPUT / 1 SECATTR.
        let bank = match (ext, sel) {
            (0, 0) => Bank::Temp,
            (0, _) => Bank::PrimaryAttr,
            (_, 0) => Bank::Output,
            (_, _) => Bank::SecondaryAttr,
        };
        let n = bits(word, 20, 14);
        let (b, i) = if matches!(bank, Bank::Temp) && (124..=127).contains(&n) {
            (Bank::Internal, internal_base(n - 124))
        } else {
            (bank, r7_reg_index(n))
        };
        vec![Operand::plain(b, i, sel as u8)]
    } else {
        Vec::new()
    };

    // LIMM is the one member with a DESTINATION. Its number is the ordinary seven-bit
    // undoubled field at [27:21] and its bank the ordinary selector at [33:32] - see
    // [`Op::Limm`]. An index-mode destination has no register to name, so it blocks.
    let (dest, write_mask, blocked) = if matches!(op, Op::Limm { .. }) {
        match r7_dest_bank_index(bits(word, 33, 32) as u8, bits(word, 27, 21)) {
            Some((b, i)) => (
                Some(Operand::plain(b, i, bits(word, 33, 32) as u8)),
                // One whole 32-bit lane: the immediate is a bit pattern, not four channels.
                [true, false, false, false],
                blocked,
            ),
            None => (None, [false; 4], blocked.or(Some("0xF8 LIMM destination in index mode"))),
        }
    } else {
        (None, [false; 4], blocked)
    };

    Instr {
        op,
        pred,
        dest,
        write_mask,
        srcs,
        half_precision: false,
        raw: word,
        group: 0x1f,
        blocked,
    }
}

/// Decode a group-0xE8 MEMORY LOAD (opcode1 0x1d) - the load half of the 0x1d/0x1e
/// memory-access format (see the distilled memory-access spec notes for the closed bit
/// table; the store half, opcode1 0x1e, stays a classified stub).
///
/// | field | bits | | field | bits |
/// |---|---|---|---|---|
/// | group const `111` | 63:61 | | `mask_count` (elements - 1) | 47:44 |
/// | direction (`01` load) | 60:59 | | `addr_mode` / `mode` | 43:42 / 41:40 |
/// | `pred` | 58:56 | | `dest_bank` (1-bit: TEMP/PA) | 39 |
/// | `skipinv` / `nosched` | 55 / 54 | | `range_enable` | 38 |
/// | `moe_expand` / `sync_start` | 53 / 52 | | `data_type` / `inc_dec` | 37:36 / 35 |
/// | `cache_ext` | 51 | | `src0_bank` (1-bit) | 34 |
/// | src0/1/2 bank ext | 50 / 49 / 48 | | `cache_bypass12` / `drc_sel` | 33 / 32 |
/// | `src1_bank` / `src2_bank` | 31:30 / 29:28 | | dest / src0 / src1 / src2 n | 27:21 / 20:14 / 13:7 / 6:0 |
///
/// The effective byte address is `src0 + src1 + src2`, where an IMMEDIATE offset counts
/// ELEMENTS (scaled by the element size here), while a register-supplied offset would
/// already be in bytes. No operand is double-register scaled.
///
/// # What is modelled, and the census that scopes it
/// ONLY the variant every shipped instruction of this family uses (the corpus census over
/// every captured blob): `mode = 0, addr_mode = 0`, 32-bit elements, unconditional, source
/// pointer in the PA bank, both offsets IMMEDIATE. `mode`/`addr_mode` are the format's
/// address-space selector in some arrangement that remains unestablished - but a field that
/// is ZERO in every shipped instance does not need its other values established to decode
/// the zero case. Every departure from the census blocks BY NAME below; none is guessed.
/// Decode a LOCAL-memory access: the 0x1d (load) / 0x1e (store) format with `addr_mode = 1`.
///
/// Local memory is a per-invocation scratch area, not guest memory - see [`Op::LocalLoad`]. The
/// facts this rests on (the clean-room memory-access spec, local section):
///
/// * a STORE's address is `src0 + src1` and its DATA is src2 (bank 29:28 + ext 48, number
///   6:0) - `dest_n` is unused on a store; a LOAD's address is `src0 + src1 + src2` into `dest`;
/// * `src0` is the thread-buffer slot the driver fills and its value is NOT added: the area is
///   private to the invocation;
/// * a register offset's LOW 16 BITS are the byte offset. The one program in any corpus that
///   uses local memory stores nine words at offsets `0x00240000 .. 0x00240020`: the low halves
///   are nine distinct words `0..0x20`, and the constant upper half `0x24` = 36 bytes is the area
///   size, not a displacement;
/// * `addr_mode = 1` on every local access and 0 on every absolute one. Reading 1 as "local" is
///   consistent with every captured word and stated by no source; 2 and 3 stay blocked.
///
/// Modelled: 32-bit, ONE element, unconditional, `mode = 0`, no auto-increment, `moe_expand`
/// set (every local word in the corpus), src0 in the SA bank, immediate offsets counting
/// elements. Every departure blocks by name.
pub(super) fn decode_local_access(word: u64) -> Instr {
    let mut blocked: Option<&'static str> = None;
    let set = |b: &mut Option<&'static str>, why: &'static str| *b = b.or(Some(why));
    let store = bits(word, 60, 59) == 2;
    if bits(word, 43, 42) != 1 {
        set(&mut blocked, "0xF0 memory store in the TILED or reserved address mode (addr_mode 2/3) not established");
    }
    if bits(word, 58, 56) != 0 {
        set(&mut blocked, "local memory access predicate table not established");
    }
    if bits(word, 53, 53) == 0 {
        set(&mut blocked, "local memory access without moe_expand not established");
    }
    if bits(word, 52, 52) != 0 {
        set(&mut blocked, "local memory access sync_start not established");
    }
    if bits(word, 47, 44) != 0 {
        set(&mut blocked, "multi-element local memory access not established");
    }
    if bits(word, 41, 40) != 0 {
        set(&mut blocked, "local memory access mode value not established (only 0 is)");
    }
    if bits(word, 38, 38) != 0 {
        set(&mut blocked, "local memory access range_enable not established");
    }
    if bits(word, 37, 36) != 0 {
        set(&mut blocked, "non-32-bit local memory access not established");
    }
    if bits(word, 35, 35) != 0 {
        set(&mut blocked, "local memory access auto-increment not established");
    }
    // src0: the thread-buffer slot, an SA register (bank bit 34 = 1 with extension 50 = 1).
    if bits(word, 50, 50) != 1 || bits(word, 34, 34) != 1 {
        set(&mut blocked, "local memory access whose base is not an SA register not established");
    }
    // The offsets (src1, and src2 on a load) and, on a store, the data (src2).
    let mut imm_elements = 0u32;
    let mut offset_regs: Vec<Operand> = Vec::new();
    let mut data: Option<Operand> = None;
    let fields: &[(u32, u32, u32, u32, u32, bool)] = &[
        (31, 30, 49, 13, 7, false),
        (29, 28, 48, 6, 0, store),
    ];
    for &(bank_hi, bank_lo, ext_bit, n_hi, n_lo, is_data) in fields {
        let (sel, ext) = (bits(word, bank_hi, bank_lo), bits(word, ext_bit, ext_bit));
        let n = bits(word, n_hi, n_lo);
        match (ext, sel, is_data) {
            (1, 2, false) => imm_elements += n,
            (1, _, _) => set(&mut blocked, "local memory operand in an extended bank not established"),
            (_, sel, is_data) => {
                let op = Operand::plain(bank_rs2(sel as u8), r7_reg_index(n), sel as u8);
                if is_data {
                    data = Some(op);
                } else {
                    offset_regs.push(op);
                }
            }
        }
    }
    let offset_bytes = imm_elements * 4;
    if imm_elements != 0 {
        set(&mut blocked, "local memory access with a non-zero IMMEDIATE offset not established");
    }
    let (op, dest, srcs) = if store {
        let Some(d) = data else {
            return Instr { blocked: Some("local store data operand is not a register"), ..stub(word, 0x1e) };
        };
        let mut srcs = vec![d];
        srcs.append(&mut offset_regs);
        (Op::LocalStore { offset_bytes }, None, srcs)
    } else {
        let dest_n = bits(word, 27, 21);
        let dest_bank = if bits(word, 39, 39) == 0 { Bank::Temp } else { Bank::PrimaryAttr };
        if dest_bank == Bank::Temp && dest_n >= 124 {
            set(&mut blocked, "local load destination in the reserved TEMP range");
        }
        let dest = Operand::plain(dest_bank, r7_reg_index(dest_n), bits(word, 39, 39) as u8);
        (Op::LocalLoad { offset_bytes }, Some(dest), offset_regs)
    };
    Instr {
        op,
        pred: Predicate::Always,
        dest,
        write_mask: if store { [false; 4] } else { [true, false, false, false] },
        srcs,
        half_precision: false,
        raw: word,
        group: if store { 0x1e } else { 0x1d },
        blocked,
    }
}

/// Decode a group-0xF0 MEMORY STORE in the ABSOLUTE address mode (opcode1 0x1e,
/// `addr_mode = 0`): one 32-bit word of GUEST MEMORY written at byte address
/// `src0 + src1`, the data taken from src2. See [`Op::MemStore`].
///
/// # What it rests on
/// * The vendor encoding tables (clean-room facts): the LD/ST format's address-mode field reads
///   `0` ABSOLUTE, `1` LOCAL, `2` TILED; its increment-mode field (41:40 here) `0` none, `1`
///   pre, `2` post; data type `0` = 32-bit. A store's operands are the BASE (src0), the OFFSET
///   (src1) and the DATA (src2) - the disassembler decodes the store's data argument from the
///   src2 field, the same field a load's range would occupy.
/// * The operand fields are the load's own (see [`decode_grp_mem_load`]): the same src0 bank
///   row, the same src1 row, an immediate offset counted in ELEMENTS - and the same
///   `moe_expand` BIAS on that immediate, because the field is encoded once for the whole
///   format. MEASURED on the one program in any corpus that stores (a shooter's edge-mask
///   fragment program): four words `st [pa0 + #1]` with `moe_expand` set, and the buffers they
///   address are the four row phases of one 960-byte-pitch surface only under the debiased
///   reading (`pa0 + 0`); raw, every store would land four bytes into the next pixel block.
///
/// Modelled: one 32-bit element, unconditional, no increment, no range, data in an ordinary
/// register bank. Every departure blocks by name.
pub(super) fn decode_grp_mem_store(word: u64) -> Instr {
    let mut blocked: Option<&'static str> = None;
    let set = |b: &mut Option<&'static str>, why: &'static str| *b = b.or(Some(why));
    if bits(word, 58, 56) != 0 {
        set(&mut blocked, "0xF0 memory-store predicate table not established");
    }
    if bits(word, 52, 52) != 0 {
        set(&mut blocked, "0xF0 memory-store sync_start semantics not established");
    }
    if bits(word, 47, 44) != 0 {
        set(&mut blocked, "0xF0 multi-element memory store not established");
    }
    if bits(word, 41, 40) != 0 {
        set(&mut blocked, "0xF0 memory-store pre/post increment mode not established");
    }
    if bits(word, 39, 39) != 0 {
        set(&mut blocked, "0xF0 memory store with the destination-bank bit set (no destination on a store) not in the census");
    }
    if bits(word, 38, 38) != 0 {
        set(&mut blocked, "0xF0 memory-store range_enable not established");
    }
    if bits(word, 37, 36) != 0 {
        set(&mut blocked, "0xF0 memory-store non-32-bit data_type not established");
    }
    if bits(word, 35, 35) != 0 {
        set(&mut blocked, "0xF0 memory-store auto-increment (inc_dec) not established");
    }
    // src0, the byte pointer: the load's bank row exactly.
    let src0 = {
        let (ext, sel) = (bits(word, 50, 50), bits(word, 34, 34));
        let bank = match (ext, sel) {
            (0, 0) => Bank::Temp,
            (0, _) => Bank::PrimaryAttr,
            (_, 0) => Bank::Output,
            (_, _) => Bank::SecondaryAttr,
        };
        let n = bits(word, 20, 14);
        if bank == Bank::Temp && (124..=127).contains(&n) {
            Operand::plain(Bank::Internal, internal_base(n - 124), sel as u8)
        } else {
            Operand::plain(bank, r7_reg_index(n), sel as u8)
        }
    };
    // src1, the offset: an IMMEDIATE count of elements, or a register already in bytes.
    let mut imm_elements = 0u32;
    let mut offset_regs: Vec<Operand> = Vec::new();
    {
        let (sel, ext) = (bits(word, 31, 30), bits(word, 49, 49));
        let n = bits(word, 13, 7);
        match (ext, sel) {
            (1, 2) => imm_elements += n,
            (1, _) => set(&mut blocked, "0xF0 memory-store offset in an extended bank other than IMMEDIATE not established"),
            (_, sel) => {
                let (bank, index) = r7_source_bank_index(sel as u8, n);
                offset_regs.push(Operand::plain(bank, index, sel as u8));
            }
        }
    }
    // src2, the DATA: an ordinary register.
    let data = {
        let (sel, ext) = (bits(word, 29, 28), bits(word, 48, 48));
        if ext != 0 {
            set(&mut blocked, "0xF0 memory-store data operand in an extended bank not established");
        }
        let (bank, index) = r7_source_bank_index(sel as u8, bits(word, 6, 0));
        Operand::plain(bank, index, sel as u8)
    };
    let moe_expand = bits(word, 53, 53) != 0;
    if moe_expand && imm_elements == 0 && offset_regs.is_empty() {
        set(&mut blocked, "0xF0 memory-store moe_expand with a ZERO immediate offset - the one-register bias cannot be undone");
    }
    let offset_bytes = if moe_expand { imm_elements.saturating_sub(1) * 4 } else { imm_elements * 4 };
    let mut srcs = vec![data, src0];
    srcs.append(&mut offset_regs);
    Instr {
        op: Op::MemStore { offset_bytes },
        pred: Predicate::Always,
        dest: None,
        write_mask: [false; 4],
        srcs,
        half_precision: false,
        raw: word,
        group: 0x1e,
        blocked,
    }
}

/// An empty instruction of `group`, for a decoder's early refusal.
pub(super) fn stub(word: u64, group: u8) -> Instr {
    Instr {
        op: Op::Todo("local memory"),
        pred: Predicate::Always,
        dest: None,
        write_mask: [false; 4],
        srcs: Vec::new(),
        half_precision: false,
        raw: word,
        group,
        blocked: None,
    }
}

pub(super) fn decode_grp_mem_load(word: u64) -> Instr {
    let mut blocked: Option<&'static str> = None;
    // First reason wins, matching the convention every other group decoder uses.
    let set = |b: &mut Option<&'static str>, why: &'static str| *b = b.or(Some(why));

    // The predicate field's table for this group is not established; every shipped
    // instance is 0, and 0 is `Always` in every established table, so only 0 passes.
    if bits(word, 58, 56) != 0 {
        set(&mut blocked, "0xE8 memory-load predicate table not established");
    }
    // `moe_expand` (bit 53) puts the instruction's operands under the MULTIPLE-OPERAND
    // EXPANSION state - the per-iteration register/address stepping an SMLSI programs, which
    // this decoder already models as [`SmlsiSlot`] with a default of `Increment(1)`.
    //
    // >>> WHY THE SET CASE IS ALLOWED FOR A SINGLE ELEMENT, and only for it. The census over
    // every captured corpus (`usse_memory_group_field_census`, 322 memory-access instructions
    // across six titles) splits perfectly complementarily:
    //
    //   moe_expand = 1 -> elements = 1, always (4 instances, one golf lit-material vertex
    //                     program in four variants), and NO SMLSI has executed earlier in any
    //                     of those programs, so the state in force is the default.
    //   moe_expand = 0 -> elements 2, 3, 4, 8 or 12 - never 1 (318 instances).
    //
    // Expansion is a stepping rule between ITERATIONS. With one element there is no second
    // iteration to step to, and the first is at step zero under every reading of the field, so
    // on this domain the bit cannot change which address is read or which register is written.
    // What the bit means when a burst is expanded stays unestablished and stays blocked - and
    // the second half of the guard, that the MOE state is still its default, is enforced in
    // `unroll_repeats`, which is where the state is actually walked.
    if bits(word, 53, 53) != 0 && bits(word, 47, 44) != 0 {
        set(&mut blocked, "0xE8 memory-load moe_expand over a MULTI-ELEMENT burst not established");
    }
    if bits(word, 52, 52) != 0 {
        set(&mut blocked, "0xE8 memory-load sync_start semantics not established");
    }
    if bits(word, 43, 42) != 0 {
        set(&mut blocked, "0xE8 memory-load addr_mode value not established (only 0 is)");
    }
    if bits(word, 41, 40) != 0 {
        set(&mut blocked, "0xE8 memory-load mode value not established (only 0 is)");
    }
    if bits(word, 38, 38) != 0 {
        set(&mut blocked, "0xE8 memory-load range_enable semantics not established");
    }
    if bits(word, 37, 36) != 0 {
        set(&mut blocked, "0xE8 memory-load non-32-bit data_type not established");
    }
    if bits(word, 35, 35) != 0 {
        set(&mut blocked, "0xE8 memory-load auto-increment (inc_dec) not established");
    }
    // `skipinv`/`nosched` are pipeline hints with no data-path effect, `cache_ext`/
    // `cache_bypass12` steer the cache, and `drc_sel` names which dependent-read counter
    // tracks the (asynchronous) access - none of them changes WHAT is loaded, and this
    // model completes every load synchronously, which is exact or stronger. All ignored.

    let elements = (bits(word, 47, 44) + 1) as u8;

    // src0, the byte pointer: 1-bit bank at 34, extension at 50 (spec A.2 row). Two banks are
    // in the census, and they are the two ways a program gets hold of a buffer address:
    //
    // * PRIMATTR - per-vertex data, or per-vertex-derived, as in the skinning idiom that
    //   computes the pointer into a PA register first.
    // * SECONDARY-ATTR - the buffer's bound address as the DRIVER left it, in the SA register
    //   the container's +0x78 binding table names. That is the shape
    //   [`crate::module::resolve_mem_window`] was written around (it REQUIRES an instruction to
    //   read exactly that register, and `link` initialises it from the bound window's own
    //   header), so blocking it here refused the one form the rest of the pipeline is built to
    //   serve. Three vertex programs of a retail title load through it.
    //
    // * TEMP - the SAME skinning idiom as the PA case, landing in a different bank. A
    //   retail title's skinned vertex program computes `bone_index * 48 + sa[34]` four
    //   times over (48 bytes being a 4x3 bone matrix) and the compiler puts one of those
    //   addresses in a PA register and the other three in TEMPs - so the census accepted
    //   one load of a group and refused its three siblings, on a distinction the program
    //   does not make. The address arithmetic is the guest's own either way, and the
    //   emitter addresses a temp (`r[n]`) exactly as it addresses a PA register.
    //
    // * OUTPUT - the same skinning idiom again, in the one remaining bank. It was refused
    //   here on the reasoning that "an output register is where a program puts results, not
    //   addresses", and that reasoning was wrong: an output register is a REGISTER, and this
    //   title's skinned vertex programs use the bank as scratch for exactly the pointers the
    //   three accepted banks hold in its other programs. 19 blobs of one corpus - every
    //   skinned mesh in the title - were refused whole for it, and the distinction is one the
    //   programs do not make. The bank encoding is the ordinary two-bit one already read for
    //   the other three rows, so admitting this row is not a new reading of anything; the
    //   emitter addresses `o[n]` exactly as it addresses `r[n]` and `pa[n]`.
    let src0 = {
        let (ext, sel) = (bits(word, 50, 50), bits(word, 34, 34));
        let bank = match (ext, sel) {
            (0, 0) => Bank::Temp,
            (0, _) => Bank::PrimaryAttr,
            (_, 0) => Bank::Output,
            (_, _) => Bank::SecondaryAttr,
        };
        if !matches!(
            bank,
            Bank::PrimaryAttr | Bank::SecondaryAttr | Bank::Temp | Bank::Output
        ) {
            set(&mut blocked, "0xE8 memory-load src0 outside the PA/SA/TEMP/OUTPUT banks not in the census");
        }
        // The `r` row's top four field values are the internal registers i0..i3, as in every
        // other seven-bit field - the same correction `r7_src0_temp_or_pa` made for the
        // integer multiply-adds whose results these loads consume. Read raw, field 124 was
        // `Temp[124]`, a register nothing writes, and the load chased a zero pointer.
        let n = bits(word, 20, 14);
        if bank == Bank::Temp && (124..=127).contains(&n) {
            Operand::plain(Bank::Internal, internal_base(n - 124), sel as u8)
        } else {
            Operand::plain(bank, r7_reg_index(n), sel as u8)
        }
    };

    // src1/src2, the offsets: 2-bit bank + extension, the shared row. An IMMEDIATE offset
    // (extension row selector 2) carries a 7-bit count of ELEMENTS, scaled by the element size
    // (32-bit here). A REGISTER-supplied offset is already in BYTES - the two are different
    // units and the spec's own address sum says so.
    //
    // >>> THE REGISTER FORM IS WHAT AN INDEXED UNIFORM-BUFFER READ COMPILES TO, and it closes
    // exactly. Three vertex programs of a shipped title read a float4 array out of a bound
    // uniform buffer like this:
    //
    //   PA21 = int16(SubUVIndices.x)          (PackToInt16 of the attribute)
    //   PA8  = PA21 * 16 + SA[88]             (IMAD32: 16 bytes per float4, SA[88] the
    //                                          array's byte offset inside the buffer)
    //   T4..T7 = mem[SA[38] + PA8]            (this instruction: SA[38] is the buffer's bound
    //                                          address, in the DATA container the +0x78 table
    //                                          names)
    //
    // The stride, the element size and the destination burst all agree with the container's
    // own `SubUVExtents` (F32[4] x 32) declaration, and the immediate offset in these words is
    // zero - the whole displacement is in the register, which is why it cannot be folded.
    //
    // Only the banks a program can actually compute an address into are accepted, for the same
    // reason `src0` accepts only those: PRIMATTR and TEMP are where the integer pipeline leaves
    // a computed offset, and SECATTR is where the driver leaves a bound one.
    //
    // >>> AND **OUTPUT** IS A FOURTH, BY THE SAME EVIDENCE THAT ADMITTED IT FOR `src0`. It was
    // refused here with "OUTPUT is where a program puts results, not addresses" - the identical
    // sentence the `src0` row above carries as a REFUTED reading, left standing on this row
    // only because the two were widened at different times. A football title's skinned vertex
    // programs settle it the same way: the pointer arithmetic and the load sit next to each
    // other, and the compiler puts the sum in an output register.
    //
    //   o[12] = IMAD32(r[0], 16, sa[92])        (16 bytes a matrix row, sa[92] the array's
    //                                            byte offset inside the bound buffer)
    //   r[4..8] = mem[sa[89] + o[12]]           (this instruction)
    //
    // That pair repeats verbatim down the program with o[12], o[13], ... o[23], and the SAME
    // program also loads through PA and TEMP offsets - so the distinction is one the program
    // does not make. 96 distinct words in the title's corpus carry this row, EVERY ONE of them
    // selector 1, and the emitter addresses `o[n]` exactly as it addresses `r[n]` and `pa[n]`.
    let mut imm_elements = 0u32;
    let mut offset_regs: Vec<Operand> = Vec::new();
    for (bank_hi, bank_lo, ext_bit, n_hi, n_lo) in [(31u32, 30u32, 49u32, 13u32, 7u32), (29, 28, 48, 6, 0)] {
        let (sel, ext) = (bits(word, bank_hi, bank_lo), bits(word, ext_bit, ext_bit));
        let n = bits(word, n_hi, n_lo);
        match (ext, sel) {
            (1, 2) => imm_elements += n,
            (1, _) => set(
                &mut blocked,
                "0xE8 memory-load offset in an extended bank other than IMMEDIATE not in the census",
            ),
            (_, sel) => {
                let bank = bank_rs2(sel as u8);
                if !matches!(
                    bank,
                    Bank::PrimaryAttr | Bank::SecondaryAttr | Bank::Temp | Bank::Output
                ) {
                    set(
                        &mut blocked,
                        "0xE8 memory-load register offset outside the PA/SA/TEMP/OUTPUT banks not in the census",
                    );
                }
                // And the same internal-register row on the offsets.
                let (bank, index) = r7_source_bank_index(sel as u8, n);
                offset_regs.push(Operand::plain(bank, index, sel as u8));
            }
        }
    }
    // >>> A `moe_expand` LOAD'S IMMEDIATE OFFSET IS BIASED BY ONE REGISTER, and reading it raw
    // >>> is what made a shipped baseball title's whole 3D world render BLACK.
    //
    // The bit was allowed through for a single element on the argument that expansion has no
    // second iteration to step to, so it cannot change which address is read. The first half of
    // that is still true; the conclusion was not, because the FIELD ITSELF is encoded
    // differently under the bit.
    //
    // THE CENSUS THAT SETTLES IT (`usse_memory_group_field_census`, over BOTH streams - the old
    // census walked the primary only, and every memory load of this title's world materials is
    // in the SECONDARY): 100 `moe_expand` loads in that title, three distinct immediate offsets
    // - 7, 9 and 27 - and EVERY ONE IS ODD. Not one is even. Meanwhile every one of the 1,530
    // ordinary loads in the same corpora lands on an even register. An offset field that is
    // never even over a hundred instructions is not an offset field in that low bit.
    //
    // Debiased by one they are 6, 8 and 26, and all three land exactly on a declared parameter
    // or ARRAY-ELEMENT start of the program's own table (`UFP_TuneMatrix` F16[4]x4 at reg 6, so
    // its elements begin at 6, 8, 10, 12; `UFP_ExposureControls` at reg 26). Read raw they point
    // one register PAST each - into the middle of a float4, which is where no compiler aims a
    // whole-vector load. The raw reading delivered the SECOND half of a float4 whose low
    // component was zero, so the world's final `colour * exposure` multiplied by exactly 0.
    //
    // PROVABLY INERT ON EVERY OTHER TITLE: the same census reports ZERO `moe_expand` loads in
    // the fighting, golf, role-playing and skating corpora - the bit is set nowhere else, so this row cannot
    // move a shader that does not use it.
    //
    // A field of 0 would be ambiguous under a bias of one and does not occur; it refuses by name
    // rather than underflowing into a 512 MB displacement.
    let moe_expand = bits(word, 53, 53) != 0;
    if moe_expand && imm_elements == 0 && offset_regs.is_empty() {
        set(&mut blocked, "0xE8 memory-load moe_expand with a ZERO immediate offset - the one-register bias cannot be undone");
    }
    let offset_bytes = if moe_expand { imm_elements.saturating_sub(1) * 4 } else { imm_elements * 4 };

    // Destination: a 1-bit bank (TEMP / PRIMATTR), 7-bit direct number, `elements`
    // CONSECUTIVE registers from it. The reserved internal-register encodings (TEMP
    // 124..127) select internal registers, which no shipped load targets.
    let dest_n = bits(word, 27, 21);
    let dest_bank = if bits(word, 39, 39) == 0 { Bank::Temp } else { Bank::PrimaryAttr };
    if dest_bank == Bank::Temp && dest_n + elements as u32 > 124 {
        set(&mut blocked, "0xE8 memory-load destination reaches the reserved TEMP range");
    }
    let dest = Operand::plain(dest_bank, r7_reg_index(dest_n), bits(word, 39, 39) as u8);

    // `srcs[0]` is the pointer; any REGISTER-supplied byte offsets follow it, in src1-then-src2
    // order. The emitter adds them to the address; there are at most two.
    let mut srcs = vec![src0];
    srcs.append(&mut offset_regs);

    Instr {
        op: Op::MemLoad { elements, offset_bytes },
        pred: Predicate::Always,
        dest: Some(dest),
        // NOT meaningful for this op: the written span is `elements` consecutive registers
        // (up to 16), which four channel bits cannot carry. Consumers read `elements`.
        write_mask: [true; 4],
        srcs,
        half_precision: false,
        raw: word,
        group: 0x1d,
        blocked,
    }
}

/// Classify an instruction whose operand decode is not yet wired: set its operation from
/// the ISA opcode map (a fact) but leave operands empty so the emitter hard-fails naming
/// the op. `hi`/`lo` are used only where a sub-opcode is needed to name the op.
/// Why one stub group is blocked, where saying more than "not yet wired" would send the next
/// reader somewhere useful.
pub(super) fn stub_reason(op1: u8) -> &'static str {
    match op1 {
        // The last group in the whole captured corpus that stops a shader recompiling, and it
        // is worth knowing WHY it is not simply the next grind item.
        //
        // 0x80 is SOP2, the 8-bit sum-of-products combiner WITHOUT a write mask; its sibling
        // 0x90 (SOP2M, "+ wmask") is fully decoded here. The two cannot share a table: SOP2M
        // spends bits 46:43 on the mask and SOP2 does not, so SOP2's freed bits carry
        // something else and one word cannot say what. And the corpus carries exactly ONE
        // group-0x80 word, in ONE program - a two-instruction fragment (a PHAS and this),
        // whose neighbours therefore constrain nothing. Reading it through SOP2M's table
        // yields a defensible-looking `dest = sub(a * src1, (1-a) * src2)` with no way to
        // check any of it, and a guessed combiner COEFFICIENT scales a whole term.
        //
        // What would settle it: a second program carrying the group (so the varying bits name
        // the fields), or an operand-level reference for the SOP family - the distilled core
        // spec lists SOP2/SOP2M/SOP3 as explicitly out of its scope.
        0x10 => "0x80 SOP2 (sum-of-products, no write mask): its operand layout differs from \
                 the decoded 0x90 SOP2M exactly where that group puts its write mask, and the \
                 corpus carries ONE word of it in ONE program - see `stub_reason`",
        _ => "operand decode not yet wired for this group",
    }
}

pub(super) fn classified_stub(word: u64, op1: u8, _hi: u32, lo: u32) -> Instr {
    let op = match op1 {
        0x00 => Op::Mad,                       // 0x00 mad (handled in decode)
        0x01 | 0x02 => alu_op(field(lo, G08_LOW, "opcode2")),
        // 0x03 (0x18 dot/mad) is handled directly in decode() with full operand decode.
        0x04 => Op::Todo("grp20 mad/dot/add/mul/subfl/exp/mov/log/rsq/rcp"),
        0x05 => Op::Todo("grp28 mad/dot/mul/add/mov/rsq/rsp"),
        // 0x06 (0x30 rcp/rsq/log/exp) and 0x07 (0x38 mov/cmov) are handled in decode() with
        // structural operand decode; their channel mask/swizzle tables remain unestablished.
        0x08 => Op::Todo("pack"),              // 0x40
        0x0a => Op::Todo("and.u32"),           // 0x50
        0x0b => Op::Todo("xor.u32"),
        0x0c => Op::Todo("shl.u32"),
        0x0d => Op::Todo("shr.u32"),
        0x0e => Op::Todo("rlp.u32"),
        0x10 => Op::Todo("add.fx8"),
        0x11 => Op::Todo("add/sub.fx8"),
        0x12 => Op::Todo("add/sub/min/max.fx8"),
        0x14 | 0x15 => Op::Todo("mad (integer group)"),
        // The NORMALISED fixed-point 8-bit multiply-add - not group 0x13's integer one, though
        // both disassemble as "mad.u8".
        0x19 => Op::Todo("mad.u8 (fixed point)"),
        0x1c => Op::Todo("tex"),               // 0xE0
        // 0x1d (0xE8 loads) is handled in decode() with full operand decode for the
        // established variant; only the STORE half of the memory-access format remains a stub.
        0x1e => Op::Todo("sta32/stl32/stt32"), // 0xF0
        0x1f => Op::Todo("flow (0xF8 complex)"),
        // 0x09/0x0f are the TEST group (VTST / VTSTMSK): a compare that writes a predicate
        // (VTST) or a per-channel mask (VTSTMSK). Fully decoded from clean facts, but the
        // real captured VTST tests a GLOBAL special hardware register (`p0 = (GLOBAL[16] &
        // imm) != 0`), which the WGSL register-file model does not model - so it stays a
        // named Todo (hard-fail) until GLOBAL register semantics are established, rather than
        // guessing a value. See the distilled VTST/VTSTMSK spec notes.
        0x09 => Op::Todo("vtst (test->predicate; reads GLOBAL special reg, not modeled)"),
        // 0x16, 0x17, 0x18, 0x1b: documented illegal groups.
        0x16 | 0x17 | 0x18 | 0x1b => Op::Illegal,
        _ => Op::Unsupported { group: op1 },
    };
    Instr {
        op,
        pred: Predicate::Always,
        dest: None,
        write_mask: [true; 4],
        srcs: Vec::new(),
        half_precision: false,
        raw: word,
        group: op1,
        // Operands are not decoded for stub groups, so even an emittable op (e.g. 0x18
        // dot) must be blocked until its operand layout is wired - the emitter then hard-
        // fails naming this, rather than emitting with missing operands. A group whose
        // specific wall is worth naming says so instead of using the generic line.
        blocked: Some(stub_reason(op1)),
    }
}

