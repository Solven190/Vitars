use crate::ir::{
    Bank, Op, Operand, Predicate,
};

/// Bank from the 2-bit RS2 selector (henkaku, FACT): 0=r(temp) 1=o(output) 2=pa 3=sa.
pub(super) fn bank_rs2(sel: u8) -> Bank {
    match sel & 3 {
        0 => Bank::Temp,
        1 => Bank::Output,
        2 => Bank::PrimaryAttr,
        _ => Bank::SecondaryAttr,
    }
}

/// Bank from the 2-bit RSI2 selector used by destination op0 (henkaku, FACT): 0=r 1=o
/// 2=pa 3=index-mode. Returns `None` for index mode (an exotic addressing mode this
/// decoder does not yet resolve - the caller blocks emit).
pub(super) fn bank_rsi2(sel: u8) -> Option<Bank> {
    match sel & 3 {
        0 => Some(Bank::Temp),
        1 => Some(Bank::Output),
        2 => Some(Bank::PrimaryAttr),
        _ => None,
    }
}

/// Register index from a SIX-bit (R6) register field value: `index = value * 2` (henkaku,
/// FACT). A 6-bit field can only name 64 values, so it addresses the 128-register bank in
/// double-register units - which is why an F32 vec4 at field `f` occupies registers
/// `2f..2f+3`. Do NOT use this for a SEVEN-bit (R7) field: see [`r7_reg_index`].
#[inline]
pub(super) fn reg_index(field_val: u32) -> u8 {
    (field_val as u8).wrapping_mul(2)
}

/// Register index from a SEVEN-bit (R7) register field value: the field IS the register
/// number, with no double-register scaling.
///
/// ESTABLISHED (not assumed) from three independent facts, each of which the doubling rule
/// contradicts:
/// 1. A 7-bit field spans 0..127 - exactly the 128-register bank. Doubling it would address
///    0..254, off the end of the file. The reserved internal-register encodings sit at
///    124..127 (the top FOUR of 128), and this decoder already tests the raw R7 field against
///    that range - a test that only means anything for a direct register number.
/// 2. Corpus check on a real vertex blob whose `primary_reg_count` is 20: its two group-0x50
///    bitwise moves carry R7 source fields 18 and 19. Direct, they read the last two
///    components of the declared `VertexColour1@pa16x4` attribute; doubled, they read pa36 and
///    pa38 - registers the program does not allocate.
/// 3. Same two instructions' R7 destination fields are 8 and 9. Direct, they fill output lanes
///    8 and 9, closing the only hole in that program's written output lanes and making the
///    total match the varyings block's own output-lane count exactly; doubled, they land on
///    lanes 16 and 18, which other instructions already write, and leave lane 9 unwritten.
#[inline]
pub(super) fn r7_reg_index(field_val: u32) -> u8 {
    field_val as u8
}

/// An internal register i0..i3 is 128-bit = 4 consecutive 32-bit lanes; the emitter's
/// `i[]` array is laid out as `i[n*4 + lane]`. This maps an internal-register number
/// (0..3) to its scalar base index.
#[inline]
pub(super) fn internal_base(n: u32) -> u8 {
    ((n & 3) * 4) as u8
}

/// Decode a SOURCE operand's bank + scalar base index from an RS2 selector and a register
/// field, detecting the reserved internal-register encodings. Per henkaku "Register
/// Encoding - r", the top 4 index values of the `r` bank are reserved to select internal
/// registers i0..i3 rather than temporaries: `reserved_lo` is 60 for a 6-bit field (R6)
/// and 124 for a 7-bit field (R7). Other banks (o/pa/sa) have no reserved range.
pub(super) fn source_bank_index(
    bank_sel: u8,
    field_val: u32,
    reserved_lo: u32,
    index: fn(u32) -> u8,
) -> (Bank, u8) {
    let bank = bank_rs2(bank_sel);
    if matches!(bank, Bank::Temp) && field_val >= reserved_lo && field_val <= reserved_lo + 3 {
        (Bank::Internal, internal_base(field_val - reserved_lo))
    } else {
        (bank, index(field_val))
    }
}

/// R6 (6-bit) source operand: double-register field, reserved internal range 60..63.
pub(super) fn r6_source_bank_index(bank_sel: u8, field_val: u32) -> (Bank, u8) {
    source_bank_index(bank_sel, field_val, 60, reg_index)
}

/// The ONE-bit-selector src0 of the integer multiply-add groups (0x15 IMAD32, 0x98 IMA8) and
/// the memory load (0xE8): 0 = the `r` bank, 1 = primary attributes, with a direct seven-bit
/// register number.
///
/// The `r` row reserves 124..127 for the internal registers here exactly as it does in every
/// other seven-bit field (henkaku "Register Encoding - r"); the selector being one bit wide
/// changes which banks the field can name, not what the field's top four values mean. Group
/// 0x1a already read its src0 this way. Reading the field raw made `Temp[124]` - a register
/// nothing writes - out of internal register i0.
///
/// MEASURED on a retail skinned vertex program, where def-use closes only under this reading:
/// a 16-bit PACK writes the THIRD blend index into i0, and the IMAD32 directly after it reads
/// field 124 to compute `index * 48 + base` for the third bone matrix. Read raw, every vertex
/// fetched bone 0 for its third influence, and every vertex with a non-zero third weight was
/// pulled toward the origin of bone 0 - a first-person hand drawn as a fan of black shards.
pub(super) fn r7_src0_temp_or_pa(src0_sel: u8, field_val: u32) -> (Bank, u8) {
    if src0_sel == 0 && (124..=127).contains(&field_val) {
        (Bank::Internal, internal_base(field_val - 124))
    } else if src0_sel == 0 {
        (Bank::Temp, r7_reg_index(field_val))
    } else {
        (Bank::PrimaryAttr, r7_reg_index(field_val))
    }
}

/// R7 (7-bit) source operand: DIRECT register number ([`r7_reg_index`]), reserved internal
/// range 124..127.
pub(super) fn r7_source_bank_index(bank_sel: u8, field_val: u32) -> (Bank, u8) {
    source_bank_index(bank_sel, field_val, 124, r7_reg_index)
}

/// A SEVEN-bit source field whose register number is DOUBLE-REGISTER scaled (group 0x30's
/// `src1_n` at bits 13:7, `reg_bits = 8`).
///
/// The two properties are independent and were conflated here: the reserved internal-register
/// encodings are the top four values a FIELD can hold, so a seven-bit field reserves 124..127
/// whatever its number is then scaled by, while the doubling belongs to the register numbering.
/// Reading this group through the six-bit reserved range instead let field 124 - internal
/// register i0 - decode as `Temp[248]`, which the secondary program's bank rule then forces to
/// `SecondaryAttr[248]`, a register nothing writes.
///
/// MEASURED on a racing title's track vertex program, where def-use closes only under this
/// reading: the instruction before packs `SA[36..39]` into internal register 0, this one reads
/// component w of field 124 and writes `SA[38]` channel 1, and the instruction after is the
/// identical idiom on a plainly-addressed register (`SA[35] = 1 / SA[35]`). Under the old
/// reading the pair became `SA[39] = 1 / SA[251]` - a reciprocal of zero, whose infinity
/// multiplied the clip position and took the whole track surface out of the frame.
pub(super) fn r7_double_source_bank_index(bank_sel: u8, field_val: u32) -> (Bank, u8) {
    source_bank_index(bank_sel, field_val, 124, reg_index)
}

/// The DESTINATION counterpart of [`r7_double_source_bank_index`]: a seven-bit field (bits
/// 27:21) reserving 124..127 for the internal registers, with a double-register number.
pub(super) fn r7_double_dest_bank_index(bank_sel: u8, field_val: u32) -> Option<(Bank, u8)> {
    match bank_rsi2(bank_sel)? {
        Bank::Temp if (124..=127).contains(&field_val) => {
            Some((Bank::Internal, internal_base(field_val - 124)))
        }
        b => Some((b, reg_index(field_val))),
    }
}

/// An R6 source operand in its plain (non-`alt_opt`) addressing mode, with no swizzle or
/// modifiers applied yet. Goes through [`r6_source_bank_index`] so a field in the reserved
/// 60..63 range names the INTERNAL register it selects rather than temporaries r120..r127 -
/// registers no program allocates, which a shader would then read as zero.
pub(super) fn r6_plain_source(bank_sel: u8, field_val: u32) -> Operand {
    let (bank, index) = r6_source_bank_index(bank_sel, field_val);
    Operand::plain(bank, index, bank_sel)
}

/// Resolve a source operand whose `alt_opt<N>` bit is set (an exotic addressing mode). Per
/// the henkaku "Operand N" table, `(alt_opt=1, opt)` selects: 00 index1 (RIO6), 01 constant
/// (CNST6), 10 immediate (IMM6), 11 index2 (RIO6).
///
/// CONSTANT yields an inline constant operand from the CNST6 table. IMMEDIATE yields an inline
/// LITERAL: spec A.7 states it plainly - "the operand's `num` field IS the literal value
/// (zero-extended); when loaded, it yields a scalar constant equal to `num`". The larger
/// immediates the same paragraph describes are assembled from EXTRA per-instruction fields and
/// belong to the instructions that have them (VBW's `src2_n | src2_sel<<7 | src2_exth<<14`,
/// LIMM's three fields); the groups reaching here carry no such fields, so the 6-bit number is
/// the whole value. The swizzle is still live and is the ordinary one - selectors 0..3 read the
/// scalar, 4..7 are the constants 0.0/1.0/2.0/0.5 - so a `(5, 5, 0, 0)` swizzle over the
/// immediate 0 is the vector `(1, 1, 0, 0)`, which is what a title's blocked instruction wanted.
///
/// The two INDEXED modes need RIO6 register-indirect addressing this decoder does not model, so
/// they still return `None` and the caller blocks emit. `op_field` is the operand's
/// register/value field.
pub(super) fn exotic_source(opt_sel: u8, op_field: u32, swizzle: [u8; 4], abs: bool, neg: bool) -> Option<Operand> {
    if opt_sel & 3 == 0b10 {
        // Immediate mode: the 6-bit field IS the literal.
        let mut o = Operand::plain(Bank::Immediate, (op_field & 0x3f) as u8, opt_sel);
        o.swizzle = swizzle;
        o.abs = abs;
        o.neg = neg;
        return Some(o);
    }
    if opt_sel & 3 == 0b01 {
        // Constant mode: the 6-bit field is the CNST6 selector. The operand's swizzle is
        // still live - per spec A.7 it chooses which hardware constant BANK each channel
        // reads (F32: bank 1 for a Y selector, else bank 0; F16: one of four banks by
        // selector) - so it must be carried through, not dropped.
        let mut o = Operand::plain(Bank::Constant, (op_field & 0x3f) as u8, opt_sel);
        o.swizzle = swizzle;
        o.abs = abs;
        o.neg = neg;
        return Some(o);
    }
    // >>> THE TWO INDEXED ROWS (selectors 0 and 3) ARE THE ROWS [`ext_source_r6`] ALREADY
    // >>> RESOLVES, and refusing them here was a statement about this function rather than
    // >>> about the encoding.
    //
    // The field is the same SIX-bit R6 field the register rows use, so the indexed number is
    // the doubled one - see [`ext_source_r6`] for why that is the same reading twice rather
    // than a choice. A football title's vertex programs put one two instructions after the
    // `LoadIndex` that sets the register, and the instruction directly AFTER it is a
    // group-0x38 move reading the SAME indexed operand, `Indexed[110]`, through the row this
    // group was refusing:
    //
    //   #6  idx[0] = (pa[4] + 11) * 2
    //   #7  pa[4]  = <indexed, field 55> * cnst[1]     (this row)
    //   #8  pa[4]  = <indexed, field 55>               (group 0x38, already decoded)
    //
    // An INDEXED operand carries no swizzle - its components are consecutive - which is the
    // same rule the pack and move groups apply to the same row.
    match ext_source_r6(opt_sel, op_field) {
        Ok(mut o) if o.bank == Bank::Indexed => {
            o.abs = abs;
            o.neg = neg;
            Some(o)
        }
        _ => None,
    }
}

/// Resolve a SOURCE operand whose bank-EXTENSION bit is set, for the groups that carry a
/// separate `src*_ext` bit next to the 2-bit bank selector (the shared operand decode, spec
/// Core A.2 / TEST T.5b). The extension row is: 0 = INDEXED1, 1 = SPECIAL, 2 = IMMEDIATE,
/// 3 = INDEXED2.
///
/// SPECIAL then splits on bit `0x40` of the RAW register field: set selects the GLOBAL
/// (special hardware register) bank, clear selects FPCONSTANT - a hardware constant-table
/// lookup, the same CNST6 table [`exotic_source`] reads. Neither SPECIAL nor IMMEDIATE is ever
/// double-register scaled.
///
/// The FPCONSTANT and GLOBAL cases yield an operand - both are structural decodes, and which
/// register a GLOBAL operand names is as much a fact as which constant an FPCONSTANT one does.
/// What a GLOBAL register CONTAINS is a separate question, and it is settled (or hard-failed,
/// per index) by the emitter, not here. The remaining rows return `Err(reason)`: the two
/// indexed modes need RIO6 addressing, and IMMEDIATE is assembled from group-specific fields so
/// the groups that allow it resolve it themselves before reaching here. The caller blocks emit
/// naming the reason rather than substituting a guess.
pub(super) fn ext_source(bank_sel: u8, field_val: u32, seven_bit_number: bool) -> Result<Operand, &'static str> {
    match bank_sel & 3 {
        1 if field_val & 0x40 == 0 => {
            Ok(Operand::plain(Bank::Constant, (field_val & 0x3f) as u8, bank_sel))
        }
        1 => Ok(Operand::plain(Bank::Global, (field_val & 0x3f) as u8, bank_sel)),
        2 => Err("extended bank IMMEDIATE not modeled for this group"),
        // INDEXED1 (selector 0) / INDEXED2 (selector 3): register-INDIRECT addressing. The
        // whole 7-bit number is carried through - `indexed_sub_bank` and `indexed_offset` split
        // it - and `bank_sel` records WHICH index register, so both halves reach the emitter.
        //
        // Only a group whose number field really is 7 bits may produce this; a 6-bit field
        // would put the sub-bank selector in the wrong place and silently address another bank.
        // That is why the split is not applied here but at use, against the group's own field.
        _ if !seven_bit_number => {
            Err("extended bank INDEXED needs a 7-bit number and this group encodes 6")
        }
        _ => Ok(Operand {
            bank: Bank::Indexed,
            index: (field_val & 0x7f) as u8,
            bank_sel,
            swizzle: [0, 1, 2, 3],
            abs: false,
            neg: false,
        }),
    }
}

/// [`ext_source`] for a group whose operand number is a SIX-bit R6 field.
///
/// The two INDEXED rows need a seven-bit number - two bits of sub-bank and five of offset - and
/// a six-bit field cannot hold one directly. It does not have to: an R6 number is
/// DOUBLE-REGISTER SCALED, so the register this group names is `2 * field`, and the indexed
/// number it names is that same doubled value. The two readings that are even conceivable here
/// are the same reading: doubling the whole field puts the sub-bank at `field[5:4]` and leaves
/// `2 * field[3:0]` as the offset, which is bit-for-bit what splitting the field first and
/// doubling the offset gives. The consequence is only that such an operand addresses EVEN
/// offsets, exactly as an R6 register operand addresses even registers.
///
/// It is corroborated from outside the group. One title's vertex programs load an index
/// register and then read the array through it TWICE, once from a group whose number field is a
/// full seven bits (`0x50` VBW, which resolves `sa[i0 + 14]`) and once from this group with
/// field 55 - and `2 * 55 = 110` is that same `sa[i0 + 14]`. Two groups, two field widths, one
/// address, in the same idiom.
///
/// SPECIAL and IMMEDIATE are NOT doubled - the reference is explicit that an extension-row
/// constant is never double-register scaled - so those rows pass the field through untouched,
/// which is what [`ext_source`] already does for them.
///
/// >>> AND THE INDEX REGISTER IS DOUBLED WITH IT. The whole indirect address of a six-bit
/// operand is in register-PAIR units, so the operand is marked [`crate::ir::INDEXED_PAIRS`] and
/// reads `bank[2 * idx + offset]` - see [`crate::ir::indexed_index_scale`] for the closures.
/// The paragraph above is about the OFFSET, which the two widths do share (14 either way); it
/// assumed the index adds alike, and no program in the corpora at hand reads one load through
/// both widths to say so - while five six-bit readers close only with the index doubled.
pub(super) fn ext_source_r6(bank_sel: u8, field_val: u32) -> Result<Operand, &'static str> {
    match bank_sel & 3 {
        0 | 3 => ext_source(bank_sel, (field_val & 0x3f) * 2, true).map(|mut o| {
            o.bank_sel |= crate::ir::INDEXED_PAIRS;
            o
        }),
        _ => ext_source(bank_sel, field_val, false),
    }
}

/// Resolve the 3-bit **ExtPredicate** field (bits 58:56) that gates whether an instruction
/// executes. Table (spec Part D): 0 NONE, 1 P0, 2 P1, 3 P2, 4 P3, 5 NEGP0, 6 NEGP1, 7 PN.
///
/// Value 7 (PN, the per-instance / negated-last form) depends on repeat state this decoder
/// does not model, so it stays [`Predicate::Raw`] and the caller blocks emit.
///
/// Used by the groups whose predicate field is the full ExtPredicate: 0x30, 0x38, 0x40, 0x48,
/// 0x50, 0xE0. The vector-ALU groups use a DIFFERENT table - see [`ext_vec_predicate`].
pub(super) fn ext_predicate(raw: u32) -> Predicate {
    match raw {
        0 => Predicate::Always,
        1..=4 => Predicate::IfP((raw - 1) as u8),
        5 => Predicate::IfNotP(0),
        6 => Predicate::IfNotP(1),
        _ => Predicate::Raw(raw as u8),
    }
}

/// Resolve the 3-bit **ExtVecPredicate** field used by the vector-ALU groups (0x00 VMAD,
/// 0x08/0x10 V32NMAD/V16NMAD, 0x18 VDP). Table (spec Part D): 0 NONE, 1 P0, 2 P1, 3 P2,
/// 4 NEGP0, 5 NEGP1, 6 NEGP2, 7 PN.
///
/// It differs from [`ext_predicate`] exactly at 4..6 - there is no P3, and 4/5/6 are the
/// NEGATED P0/P1/P2. Reading one table for the other silently inverts a condition, so the
/// group decides which to call. PN (7) stays raw and blocks.
pub(super) fn ext_vec_predicate(raw: u32) -> Predicate {
    match raw {
        0 => Predicate::Always,
        1..=3 => Predicate::IfP((raw - 1) as u8),
        4..=6 => Predicate::IfNotP((raw - 4) as u8),
        _ => Predicate::Raw(raw as u8),
    }
}

/// Resolve the 2-bit **ShortPredicate** field, the narrow form group 0x00 (VMAD) carries:
/// 0 NONE, 1 P0, 2 P1, 3 NEGP0. Every encoding is resolvable, so this never blocks.
pub(super) fn short_predicate(raw: u32) -> Predicate {
    match raw & 3 {
        0 => Predicate::Always,
        1 => Predicate::IfP(0),
        2 => Predicate::IfP(1),
        _ => Predicate::IfNotP(0),
    }
}

/// Decode an R6 DESTINATION operand (op0) bank + scalar base index via RSI2, detecting
/// the reserved internal-register range for the `r` bank. Returns `None` for RSI2
/// index-mode (an exotic addressing mode the caller must block).
pub(super) fn r6_dest_bank_index(bank_sel: u8, field_val: u32) -> Option<(Bank, u8)> {
    match bank_rsi2(bank_sel)? {
        Bank::Temp if (60..=63).contains(&field_val) => {
            Some((Bank::Internal, internal_base(field_val - 60)))
        }
        b => Some((b, reg_index(field_val))),
    }
}

/// Decode an R7 DESTINATION operand (the `bits(27,21)` field shared by groups 0x30/0x40/0x50)
/// bank + register index via RSI2. The field is a DIRECT register number ([`r7_reg_index`])
/// and its top four values name the internal registers. Returns `None` for RSI2 index-mode
/// (an exotic addressing mode the caller must block).
pub(super) fn r7_dest_bank_index(bank_sel: u8, field_val: u32) -> Option<(Bank, u8)> {
    match bank_rsi2(bank_sel)? {
        Bank::Temp if (124..=127).contains(&field_val) => {
            Some((Bank::Internal, internal_base(field_val - 124)))
        }
        b => Some((b, r7_reg_index(field_val))),
    }
}

/// opcode2 (3 bits) -> the operation, for groups 0x08 (f32) / 0x10 (f16). Order per the
/// henkaku map: 0 mul, 1 add, 2 frc, 3 dsx, 4 dsy, 5 min, 6 max, 7 dot.
pub(super) fn alu_op(opcode2: u32) -> Op {
    match opcode2 & 7 {
        0 => Op::Mul,
        1 => Op::Add,
        2 => Op::Frc,
        3 => Op::Dsx,
        4 => Op::Dsy,
        5 => Op::Min,
        6 => Op::Max,
        _ => Op::Dot { components: 4 },
    }
}

/// The destination write mask for the 0x08/0x10 groups, from the henkaku masking truth
/// table indexed by (swz_mask3, swz_mask2, swz_mask1, swz_en). `x` (masked) reads as
/// not-written.
pub(super) fn mask_table_08(m3: u32, m2: u32, m1: u32, en: u32) -> [bool; 4] {
    // 16 rows, MSB-first index = m3 m2 m1 en. Values are (ch0,ch1,ch2,ch3) written flags.
    const T: [[bool; 4]; 16] = [
        [false, false, false, false], // 0000
        [true, false, false, false],  // 0001
        [false, true, false, false],  // 0010 (x100)
        [true, true, false, false],   // 0011
        [false, false, true, false],  // 0100 (xx10)
        [true, false, true, false],   // 0101 (1x10)
        [false, true, true, false],   // 0110 (x110)
        [true, true, true, false],    // 0111
        [false, false, false, true],  // 1000 (xxx1)
        [true, false, false, true],   // 1001 (1xx1)
        [false, true, false, true],   // 1010 (x1x1)
        [true, true, false, true],    // 1011 (11x1)
        [false, false, true, true],   // 1100 (xx11)
        [true, false, true, true],    // 1101 (1x11)
        [false, true, true, true],    // 1110 (x111)
        [true, true, true, true],     // 1111
    ];
    let idx = ((m3 & 1) << 3) | ((m2 & 1) << 2) | ((m1 & 1) << 1) | (en & 1);
    T[idx as usize]
}

/// The operand-2 RSWZ2 swizzle for the 0x08/0x10 groups, from the henkaku table indexed
/// by (swz_alt_op2 << 2 | op2_swz). Each entry is four component selectors in the
/// [`Operand::swizzle`] encoding (0..3 = x,y,z,w; 5 = constant 1.0).
pub(super) fn rswz2_op2(swz_alt_op2: u32, op2_swz: u32) -> [u8; 4] {
    // x=0 y=1 z=2 w=3 ; '1' constant -> 5 (matches RSWZ3 constant-1 selector).
    const T: [[u8; 4]; 16] = [
        [0, 0, 0, 0], // xxxx
        [1, 1, 1, 1], // yyyy
        [2, 2, 2, 2], // zzzz
        [3, 3, 3, 3], // wwww
        [0, 1, 2, 3], // xyzw
        [1, 2, 3, 3], // yzww
        [0, 1, 2, 2], // xyzz
        [0, 0, 1, 2], // xxyz
        [0, 1, 0, 1], // xyxy
        [0, 1, 3, 2], // xywz
        [2, 0, 1, 3], // zxyw
        [2, 3, 2, 3], // zwzw
        [1, 2, 0, 2], // yzxz
        [0, 0, 1, 1], // xxyy
        [0, 2, 3, 3], // xzww
        [0, 1, 2, 5], // xyz1
    ];
    let idx = ((swz_alt_op2 & 3) << 2) | (op2_swz & 3);
    T[idx as usize]
}

