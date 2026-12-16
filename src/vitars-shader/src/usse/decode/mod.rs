//! USSE (SGX543) instruction decoder.
//!
//! The bitfield tables below are transcribed verbatim from psvgxp `grammar.json` (an
//! independent RE of the encoding). They are MSB-first: the first `(name, width)` entry
//! of each word occupies the high bits. Each 32-bit word's widths sum to 32. This is the
//! *structural* decode and it is entirely fact-driven - `field(word, TABLE, "op0")`
//! returns exactly the bits the hardware uses.
//!
//! The *operation* layer is fact-driven from the public SGX543 USSE instruction encoding:
//! each group's sub-opcode, operand banks, swizzle/mask tables, and semantics are known
//! facts about the hardware. An operation that is not yet wired for emit stays classified
//! but is a HARD FAILURE at emit time, not a silent fallback - the error names the exact
//! opcode to implement next (an opcode grind, like the NID grind). Anything whose exact
//! operand layout is not established is flagged `blocked` so it hard-fails rather than
//! risk an inexact translation. No guess is ever emitted, so a wrong translation can never
//! paint a pixel.

use crate::ir::{
    Bank, Instr, Op, Operand, Predicate, SopFactor, SopOp, TestAlu, TestCmp, TestReduce,
};

/// A field descriptor: name and bit width, MSB-first within its 32-bit word.
pub(super) type Field = (&'static str, u8);

/// The eight top-level opcode groups, keyed by `opcode1` (high-word bits 63:59). Only
/// the groups psvgxp documented (and which appear in real blobs) have tables; the rest
/// decode to `Unsupported` with their group recorded.
pub struct GroupTable {
    pub name: &'static str,
    pub high: &'static [Field],
    pub low: &'static [Field],
}

// ---- Group 0x00 (high word 0x00000000..0x08000000) ----
pub(super) const G00_HIGH: &[Field] = &[
    ("opcode1", 5), ("data_format", 1), ("predicate", 2), ("unk4", 1), ("unk3", 1),
    ("swz_alt_op1", 1), ("unk2", 1), ("alt_opt0", 1), ("abs_op1", 1), ("alt_opt2", 1),
    ("alt_opt3", 1), ("swz_alt_op3", 1), ("op3_swz", 2), ("swz_alt_op2", 1), ("unk1", 1),
    ("unk0", 1), ("swz_mask16", 1), ("swz_mask32", 1), ("swz_en", 1), ("abs_op2", 1),
    ("neg_op2", 1), ("abs_op3", 1), ("neg_op3", 1), ("opt1", 1), ("opt0", 2),
];
pub(super) const G00_LOW: &[Field] = &[
    ("opt2", 2), ("opt3", 2), ("op0", 6), ("op2_swz", 2), ("op1_swz", 2),
    ("op1", 6), ("op2", 6), ("op3", 6),
];

// ---- Group 0x08 (== 0x10 layout) ----
pub(super) const G08_HIGH: &[Field] = &[
    ("opcode1", 5), ("predicate", 3), ("unk2", 1), ("op1_swz_c3x", 2), ("unk1", 1),
    ("alt_opt0", 1), ("op1_swz_c30", 1), ("alt_opt1", 1), ("alt_opt2", 1),
    ("swz_alt_op2", 2), ("op2_swz", 2), ("unk0", 1), ("swz_mask3", 1), ("swz_mask2", 1),
    ("swz_mask1", 1), ("swz_en", 1), ("abs_op1", 1), ("neg_op1", 1), ("abs_op2", 1),
    ("op1_swz_c2x", 2), ("opt0", 2),
];
pub(super) const G08_LOW: &[Field] = &[
    ("opt1", 2), ("opt2", 2), ("op0", 6), ("op1_swz_c20", 1), ("op1_swz_c1", 3),
    ("op1_swz_c0", 3), ("opcode2", 3), ("op1", 6), ("op2", 6),
];

// ---- Group 0x18 DOT ----
pub(super) const G18_DOT_HIGH: &[Field] = &[
    ("opcode1", 5), ("predicate", 3), ("unk12", 1), ("unk11", 1), ("opcode2", 1),
    ("c3_en", 1), ("alt_opt0", 1), ("unk9", 1), ("alt_opt1", 1), ("unk8", 1), ("unk7", 1),
    ("abs_op2", 1), ("swz_en_strange1", 1), ("swz_en_strange0", 1), ("unk6", 1),
    ("swz_mask3", 1), ("swz_mask2", 1), ("swz_mask1", 1), ("swz_en", 1), ("neg_op1", 1),
    ("abs_op1", 1), ("unk5", 1), ("unk4", 1), ("unk3", 1), ("opt0", 2),
];
pub(super) const G18_DOT_LOW: &[Field] = &[
    ("opt1", 2), ("op2i", 2), ("op0", 6), ("swz_alt_op2", 2), ("op2_swz", 2),
    ("op1_swz_c3", 3), ("op1_swz_c2", 3), ("op1_swz_c1", 3), ("op1_swz_c0", 3), ("op1", 6),
];

// ---- Group 0x18 MAD ----
pub(super) const G18_MAD_HIGH: &[Field] = &[
    ("opcode1", 5), ("predicate", 3), ("unk6", 1), ("swz_alt_op3_2", 1), ("opcode2", 1),
    ("unk5", 1), ("alt_opt0", 1), ("unk4", 1), ("alt_opt1", 1), ("unk3", 1), ("unk2", 1),
    ("abs_op2", 1), ("op0_strange1", 1), ("op0_strange0", 1), ("unk1", 1), ("swz_mask3", 1),
    ("swz_mask2", 1), ("swz_mask1", 1), ("swz_en", 1), ("neg_op1", 1), ("abs_op1", 1),
    ("neg_op3", 1), ("abs_op3", 1), ("swz_alt_op2_2", 1), ("opt0", 2),
];
pub(super) const G18_MAD_LOW: &[Field] = &[
    ("opt1", 2), ("op2i", 2), ("op0", 6), ("swz_alt_op2_x", 2), ("op2_swz", 2),
    ("swz_alt_op3_x", 2), ("op3_swz", 2), ("op3i", 2), ("unk0", 1), ("swz_alt_op1", 3),
    ("op1_swz", 2), ("op1", 6),
];

// ---- Group 0x30 (LD / SMP / special) ----
pub(super) const G30_HIGH: &[Field] = &[
    ("opcode1", 5), ("predicate", 3), ("unk9", 1), ("data_format", 2), ("unk8", 1),
    ("alt_opt0", 1), ("unk7", 1), ("alt_opt1", 1), ("unk6", 1), ("unk5", 5), ("opcode2", 2),
    ("modifier1", 1), ("modifier0", 1), ("abs_op1", 1), ("neg_op1", 1), ("mask2_op1", 1),
    ("mask1_op1", 1), ("unk4", 1), ("opt0", 2),
];
pub(super) const G30_LOW: &[Field] = &[
    ("opt1", 2), ("unk3", 2), ("op0", 7), ("unk2", 5), ("unk1", 2), ("op1", 7),
    ("unk0", 5), ("mask1_op0", 1), ("swz_en", 1),
];

// ---- Group 0x38 (branch / flow / emit) ----
pub(super) const G38_HIGH: &[Field] = &[
    ("opcode1", 5), ("predicate", 3), ("unk3", 1), ("cond0", 1), ("unk2", 2), ("alt_opt0", 1),
    ("unk1", 1), ("alt_opt2", 1), ("alt_opt3", 1), ("opcode2", 2), ("unk0", 3),
    ("data_format", 3), ("cond1", 1), ("op23_swz", 3), ("opt0", 4),
];
pub(super) const G38_LOW: &[Field] = &[
    ("opt2", 2), ("opt3", 2), ("swz_mask3", 1), ("swz_mask2", 1), ("swz_mask1", 1),
    ("swz_en", 1), ("op0", 6), ("op1", 6), ("op2", 6), ("op3", 6),
];

/// The transcribed bitfield tables for the documented groups, as (name, high, low).
/// Groups 0x08/0x10 (`grp08_alu`) are fully wired into [`decode`]; the rest are kept as
/// validated ISA facts to wire operand decode for next (0x00 mad, 0x18 dot, 0x30
/// transcendentals, 0x38 mov). Referenced here so they stay live + tested.
pub const GROUP_TABLES: &[(&str, &[Field], &[Field])] = &[
    ("grp00_mad", G00_HIGH, G00_LOW),
    ("grp08_alu", G08_HIGH, G08_LOW),
    ("grp18_dot", G18_DOT_HIGH, G18_DOT_LOW),
    ("grp18_mad", G18_MAD_HIGH, G18_MAD_LOW),
    ("grp30", G30_HIGH, G30_LOW),
    ("grp38", G38_HIGH, G38_LOW),
];

/// Extract a named field from a 32-bit word given its MSB-first table. Returns 0 if the
/// field is absent (callers treat absence as "not encoded in this group").
pub fn field(word: u32, table: &[Field], name: &str) -> u32 {
    let mut pos = 32u8; // bit just past the MSB of the next field
    for &(fname, width) in table {
        pos -= width;
        if fname == name {
            let mask = if width == 32 { u32::MAX } else { (1u32 << width) - 1 };
            return (word >> pos) & mask;
        }
    }
    0
}

/// The high and low 32-bit halves of a 64-bit instruction word.
#[inline]
pub(super) fn halves(word: u64) -> (u32, u32) {
    ((word >> 32) as u32, word as u32)
}

/// `opcode1` (top-level group) of an instruction word - a fact for every instruction.
#[inline]
pub fn opcode1(word: u64) -> u8 {
    ((word >> 59) & 0x1f) as u8
}

/// Extract the inclusive bit range `[msb..=lsb]` of a 64-bit instruction word as an
/// unsigned value. Bit 63 is the MSB. Used to decode the groups whose fields are given as
/// absolute bit positions in the ISA reference (0x30/0x38/0x40/0x50/0xE0/0xF8) rather than
/// as the MSB-first per-half tables the earlier groups use - direct extraction is less
/// error-prone than reconstructing contiguous field tables with filler for these.
#[inline]
pub fn bits(word: u64, msb: u32, lsb: u32) -> u32 {
    debug_assert!(msb >= lsb && msb < 64);
    let width = msb - lsb + 1;
    let mask = if width == 64 { u64::MAX } else { (1u64 << width) - 1 };
    ((word >> lsb) & mask) as u32
}

/// The "vec4 standard" table-indexed swizzle (a 4-bit index selects a whole 4-channel
/// pattern), in the [`Operand::swizzle`] selector encoding (0..3 = x,y,z,w; 5 = const 1.0).
/// Used by VMOV (0x38) double-register source operands. Entry 15 sets channel 3 to the
/// constant 1.0. These are ISA facts (the SGX543 register swizzle table).
pub(super) const VEC4_STD_SWIZZLE: [[u8; 4]; 16] = [
    [0, 0, 0, 0], // XXXX
    [1, 1, 1, 1], // YYYY
    [2, 2, 2, 2], // ZZZZ
    [3, 3, 3, 3], // WWWW
    [0, 1, 2, 3], // XYZW
    [1, 2, 3, 3], // YZWW
    [0, 1, 2, 2], // XYZZ
    [0, 0, 1, 2], // XXYZ
    [0, 1, 0, 1], // XYXY
    [0, 1, 3, 2], // XYWZ
    [2, 0, 1, 3], // ZXYW
    [2, 3, 2, 3], // ZWZW
    [1, 2, 0, 2], // YZXZ
    [0, 0, 1, 1], // XXYY
    [0, 2, 3, 3], // XZWW
    [0, 1, 2, 5], // XYZ1  (channel 3 = constant 1.0)
];

/// A source modifier field (2 bits): 0 none, 1 negate, 2 absolute, 3 negate+absolute. A
/// fact shared across groups. Returns `(abs, neg)`.
#[inline]
pub(super) fn src_mod2(field_val: u32) -> (bool, bool) {
    match field_val & 3 {
        0 => (false, false),
        1 => (false, true),
        2 => (true, false),
        _ => (true, true),
    }
}

/// A direct 4-bit destination write mask (bit i => channel i written).
#[inline]
pub(super) fn write_mask4(field_val: u32) -> [bool; 4] {
    [field_val & 1 != 0, field_val & 2 != 0, field_val & 4 != 0, field_val & 8 != 0]
}

// The spec's A.6 destination write-mask transform (F16 mask bits expanding to channel pairs,
// F32 masks truncating to the low two channels) is NOT applied to the 0x08/0x10 vector-ALU
// masks, and that is now PROVEN rather than merely unevidenced. Group 0x02 (V16NMAD - the F16
// half of that pair) uses the FULL four-bit mask range in the corpus, bits 1 and 3 included,
// thousands of times in each of three unrelated titles. An encoding that emits `0b0010` for an
// F16 destination cannot be one where only bits 0 and 2 are meaningful.
// (The earlier note here recorded only that wiring it in changed no dataflow corroboration -
// temp 195/265, output 5/8, internal 660/663 either way. True, and much weaker than the above.)
// It was once suspected of causing the vertex-to-fragment varying mismatch; that turned out to
// be a linker-model bug (the stages are matched by USAGE, see `link::plan_varyings`) and the
// masks were never implicated. Do NOT wire it in to make one shader's numbers match.
//
// The same note used to add "and group-0x38 moves already decode within the two-channel form the
// transform would produce". That part was WRONG and is now [`write_mask_f16`]: a group-0x38 F16
// move with raw mask `0b0001` writes ONE half-lane under the raw reading and the channel PAIR
// under A.6, and the corpus settles it in favour of the pair - see that function.

/// The A.6 destination write-mask transform, for the case the corpus supports: an **F16**
/// destination in a **GPR** bank, where each meaningful raw bit covers a channel PAIR.
///
/// The spec states the transform in four cases; this implements the two that decide anything
/// here. FPINTERNAL keeps the raw mask (the internal registers are not half-packed), an F16
/// destination in an exotic bank keeps the raw mask, and the F32 case is NOT implemented -
/// the spec's `mask & 0b0011` there would turn every four-component F32 write (a clip position,
/// for one) into a two-component one, which the whole corpus refutes immediately.
///
/// MEASURED, and this is what turned a "deliberately not applied" note into code. Under the raw
/// reading a title's composite vertex program copies its screen-space UV OFFSET with
/// `mov.f16 sa[8].x, sa[0].zw` - one half-lane - and its primary program then reads `sa[8].xy`,
/// so the V offset is a register nothing wrote. The pair expansion makes the move write exactly
/// the two halves the read consumes, and the def-use closes. Corpus-wide, the same change takes
/// the number of vertex programs that fail to write exactly their declared output lanes from
/// 18/191 to fewer, while leaving two other titles' corpora clean.
#[inline]
pub(super) fn write_mask_f16(raw: u32, dest: Option<&Operand>, is_f16: bool) -> [bool; 4] {
    let gpr = matches!(
        dest.map(|d| d.bank),
        Some(Bank::PrimaryAttr | Bank::SecondaryAttr | Bank::Output | Bank::Temp)
    );
    if !is_f16 || !gpr {
        return write_mask4(raw);
    }
    let mut out = 0u32;
    if raw & 0b0001 != 0 {
        out |= 0b0011;
    }
    if raw & 0b0100 != 0 {
        out |= 0b1100;
    }
    write_mask4(out)
}

/// Decode one 64-bit USSE instruction into the IR: classify the operation (a fact from
/// the henkaku SGX543 opcode map) and, for the groups whose operand encoding is exactly
/// wired, decode operands / banks / swizzles / write-mask. When the operation is known
/// but this specific instruction carries a feature not yet wired EXACTLY (an exotic
/// operand mode, a predicate, an unimplemented group's operands), `blocked` is set so the
/// emitter hard-fails naming it rather than emit an inexact translation.
pub fn decode(word: u64) -> Instr {
    let op1 = opcode1(word);
    let (hi, lo) = halves(word);
    match op1 {
        0x00 => decode_grp_mad(word, hi, lo),
        0x01 | 0x02 => decode_grp_alu(word, hi, lo, op1),
        0x03 => decode_grp_18(word, hi, lo),
        0x04 => decode_grp_20(word, false),
        0x05 => decode_grp_20(word, true),
        0x06 => decode_grp_30(word, hi, lo),
        0x07 => decode_grp_38(word, hi, lo),
        0x08 => decode_grp_pack(word),
        0x09 => decode_grp_test(word),
        0x0f => decode_grp_test_mask(word),
        0x0a..=0x0d => decode_grp_bitwise(word, op1),
        0x10 => decode_grp_sop2(word),
        0x12 => decode_grp_sop2m(word),
        0x13 => decode_grp_ima8(word),
        0x14 => decode_grp_i16mad(word),
        0x15 => decode_grp_imad32(word),
        0x1a => decode_grp_imad32_step(word),
        0x1c => decode_grp_tex(word),
        0x1d if bits(word, 43, 42) == 1 => decode_local_access(word),
        0x1d => decode_grp_mem_load(word),
        0x1e if bits(word, 43, 42) == 0 => decode_grp_mem_store(word),
        0x1e => decode_local_access(word),
        0x1f => decode_grp_flow(word),
        _ => classified_stub(word, op1, hi, lo),
    }
}


/// Decode a group-0x80 SOP2 (opcode1 0x10), the write-mask-less sibling of
/// [`decode_grp_sop2m`] - **as the FRAGMENT-EPILOGUE form only**, which is the one this
/// corpus establishes and the only one it can.
///
/// # What is established, and by what
/// The OPERAND grammar is SOP2M's, and the def-use chain confirms it rather than assuming it.
/// Five fragment programs from one title end in the identical two-instruction epilogue:
///
/// ```text
///   pack.unorm8  pa[0] <- pa[0]     (the F16 colour converted to four bytes)
///   <this>                          (raw 0x809080d990000000, or ...c19... in one program)
/// ```
///
/// Decoded through SOP2M's operand fields this instruction reads `src1 = pa[0]` - exactly the
/// register the pack before it wrote - and writes `dest = o[0]`, the OUTPUT bank, which is
/// where a native fragment colour goes. Two independent fields landing on the two registers
/// the neighbouring instructions name is the same closure that settled SOP2M.
///
/// # What is NOT established, and why this still emits something
/// The COEFFICIENT and colour/alpha-op fields are not. SOP2M spends bits 46:43 on its write
/// mask and this group does not, so its freed bits carry something unknown and the fields
/// around them cannot be assumed to sit where SOP2M puts them - `stub_reason` said exactly
/// this. Read through SOP2M's table these words come out as
/// `dest = a*src1 - (1-a)*src2`, and **`src2` names `o[0]`, a register not one of the five
/// programs ever writes**. A compiler does not emit a term over its own uninitialised output
/// register five times, so whatever the fields mean, the second term's coefficient is zero
/// here and the instruction is a COPY of the packed colour into the output bank. That is what
/// is emitted ([`Op::CopyFx8`]).
///
/// So the guard below pins every field that is not established and lets the operand fields -
/// the ones the chain confirms - vary freely. A group-0x80 word that differs anywhere else is
/// a form this evidence says nothing about and it BLOCKS, naming itself. Emitting a copy for
/// one of those would be the confident wrong picture this whole family's refusal exists to
/// avoid.
///
/// # A second title carries the same idiom, one bit apart - AND ITS OWN CHAIN NOW SETTLES IT
/// Another title's single group-0x80 word is `0x809082dd90000000`. Field by field it is the
/// word above with ONE difference, 42:41 (0 -> 1), the position SOP2M reads as its alpha op;
/// the operands are identical - `dest = o[0]`, `src1 = pa[0]`, `src2 = o[0]`. Two unrelated
/// titles emitting one epilogue that differs in one field is what a shared compiler back end
/// looks like, and this guard names each pinned field separately so exactly one of them can be
/// widened when the evidence arrives.
///
/// It has. That program is TWO instructions - `Nop`, then this - with a PDS-prefetched sample
/// in `pa[0]` and a `g_TexSampler` on unit 0, so it is the same epilogue with the pack absent
/// because the prefetch already delivers bytes. **Its `o[0]` is written by nothing at all**,
/// which is the same closure that settled the first title's word and is stronger here: with
/// only a `Nop` before it there is no instruction that COULD have written it. So whatever
/// 42:41 selects, its term stands over an uninitialised output register, and the instruction
/// is a copy.
///
/// What that argument does NOT establish, and it is worth naming because it is where a wrong
/// picture would come from: if 42:41 turned out to select an alpha op that reads no source at
/// all (a "write 1.0" would be the obvious one), a copy carries the texel's alpha where the
/// hardware writes an opaque one. The oracle for that is the title's own frame, where its
/// alpha-blended sprites either composite or do not.
///
/// # A SWAPPED shape, settled by two byte-identical programs
/// `0x8190002160040000` is the same epilogue with the two source slots the other way round:
/// `src1` names `o[0]` and `src2` names `pa[0]`, where the words above have it `src1 = pa[0]`,
/// `src2 = o[0]`. Its `mod1`/`mod2`/`sel1`/`sel2` all differ, so nothing about the coefficient
/// fields carries over and it is pinned separately.
///
/// **What settles it is a PAIR of programs, not a chain.** One title registers this shader
/// twice: `frag_81a7f590` and `frag_81a7f798`, 216 bytes each, and they differ in exactly two
/// places - the container's header HASH, and this one instruction word. Same parameter table,
/// same varyings block, same `Nop`, same `pack.unorm8 pa[0] <- pa[0]`. Both are created with a
/// **NULL `blendInfo`** (measured: `gxm blend: fragment program 0x81a7f590 ... blends=false`
/// and the same line for `0x81a7f798`), so the difference is not the ROP's either. Two
/// encodings of one program, and the first of them is already read as a copy of the packed
/// colour into the colour register.
///
/// So the source is taken from the slot that does NOT name the output bank - which is the same
/// closure as above, stated over the operand slots instead of over one of them. Every other
/// field of this shape is pinned to the single observed encoding, `20:14 = 16` included,
/// because what it selects is not established either.
///
/// The risk, named: if the differing coefficient fields make this variant scale or premultiply
/// what it copies, a copy is wrong by exactly that factor. It would show as the title's 2D UI
/// being uniformly too bright or too dark against the same shader's other variant, which is on
/// screen beside it.
/// The refusal a group-0x80 epilogue with a PA destination carries until the program-level
/// check (`usse::validate_sop2_pa_epilogues`) sees its result moved to `o[0]` and nothing else.
pub(crate) const SOP2_PA_DEST_PENDING: &str =
    "0x80 SOP2 blend into a PA or temporary register whose value does not reach o[0] through \
     one final identity copy - the blend is established only as that epilogue";

pub(super) fn decode_grp_sop2(word: u64) -> Instr {
    let mut blocked: Option<&'static str> = None;
    // Every field the epilogue evidence does NOT establish, pinned to the value it has in the
    // two observed encodings. `sel2` (37:35) is the one that differs between them.
    let established = bits(word, 58, 57) == 0        // no predicate
        && bits(word, 56, 56) == 0                   // mod1
        && bits(word, 53, 52) == 1                   // "cop" under SOP2M's reading
        && bits(word, 51, 51) == 0                   // no destination bank extension
        && bits(word, 49, 49) == 0                   // no src1 bank extension
        && bits(word, 48, 48) == 0                   // no src2 bank extension
        && bits(word, 47, 47) == 1                   // mod2
        && bits(word, 46, 43) == 0                   // the bits SOP2M spends on its write mask
        && matches!(bits(word, 42, 41), 0 | 1)       // "aop" - the two observed values
        && bits(word, 40, 38) == 3                   // "sel1"
        && matches!(bits(word, 37, 35), 0 | 3)  // "sel2" - the two observed values
        && bits(word, 20, 14) == 0  // src1 modifier and both OPS (ADD) - the spec's fields, all zero in every observed word
        // src2 the OUTPUT bank, as in every observed word: the copy reading rests on that term
        // standing over the fed-back destination. The same pinned fields over an ORDINARY src2
        // are an equation the shader computes itself (`combine` below), not a copy.
        && bits(word, 29, 28) == 1;
    // >>> THE SAME EPILOGUE WITH ITS TWO SOURCE SLOTS THE OTHER WAY ROUND. See the SWAPPED
    // section of this function's docs: one title carries `frag_81a7f590` and `frag_81a7f798`,
    // 216 bytes each, byte-identical but for the header hash and THIS WORD - so the two
    // programs compute the same thing and the first of them is already read as a copy. Every
    // field of this shape is pinned to the one observed encoding, and the SOURCE is taken from
    // the other operand slot.
    let swapped = bits(word, 58, 57) == 0            // no predicate
        && bits(word, 56, 56) == 1                   // mod1 - set here, clear in the shape above
        && bits(word, 53, 52) == 1                   // "cop", as above
        && bits(word, 51, 51) == 0                   // no destination bank extension
        && bits(word, 49, 49) == 0                   // no src1 bank extension
        && bits(word, 48, 48) == 0                   // no src2 bank extension
        && bits(word, 47, 47) == 0                   // mod2 - clear here, set in the shape above
        && bits(word, 46, 43) == 0                   // the bits SOP2M spends on its write mask
        && bits(word, 42, 41) == 0                   // "aop"
        && bits(word, 40, 38) == 0                   // "sel1"
        && bits(word, 37, 35) == 4                   // "sel2"
        && bits(word, 29, 28) == 2                   // src2 bank select - the PA bank
        // The src2 upper field, whatever it selects. 16 is the pair-established encoding;
        // 20 (bit 16 set as well) is `0x8190002160050000`, the epilogue of one title's lit,
        // fogged world material (`velvet_fragment_cdb40b4ac29bee79` in its corpus), which
        // computes its own alpha into `pa[0].w` two instructions earlier and packs the whole
        // register to unorm8 before this word - so the copy reading is the one that keeps
        // what the program computed. Which selector bit 16 is has NOT been established: if it
        // scales or drops the alpha, those materials come out uniformly wrong in alpha, and the
        // frame it first appears in is the title's first 3D scene. Refusing it stops that
        // title at its first scene instead.
        && matches!(bits(word, 20, 14), 16 | 20);
    // >>> THE FULL PLAIN-SOP2 READING of the epilogue, as `crate::rop_blend` reads it: SRC2 the
    // output register (the blend destination fed back), every factor selector and complement
    // the spec establishes, both ops ADD. The copy of SRC1 is what a fragment shader can emit;
    // the equation becomes the PIPELINE blend. Any selector the spec does not establish, or any
    // op or modifier bit, keeps the refusal.
    let general = bits(word, 58, 57) == 0
        && bits(word, 51, 51) == 0
        && bits(word, 49, 49) == 0
        && bits(word, 48, 48) == 0
        && bits(word, 46, 44) == 0
        && bits(word, 20, 14) == 0
        && ((bits(word, 33, 32) == 1 && bits(word, 27, 21) == 0)   // dest o[0]
            || matches!(bits(word, 33, 32), 0 | 2))                // ...or a temp / PA register (below)
        && bits(word, 29, 28) == 1 && bits(word, 6, 0) == 0        // src2 o[0]
        && bits(word, 40, 38) <= 4 && bits(word, 37, 35) <= 4      // colour selectors 0-4
        && bits(word, 53, 52) <= 2 && bits(word, 42, 41) <= 2;     // alpha selectors 0-2
    // A PA destination is the same epilogue with its result parked in a primary-attribute
    // register and MOVED to `o[0]` by the program's last instruction. Only that program shape
    // makes it the blend, which one word cannot see - so it blocks here with a reason that
    // `super::validate_sop2_pa_epilogues` clears when the whole stream has that shape.
    // A TEMPORARY destination is the same statement: one title's world materials end
    // `sop2 r[0] <- pa[0], o[0]` then `or o[0] <- r[0], #0`.
    // The ESTABLISHED copy shape into a temp was always read as a plain copy, whatever follows
    // it (an authored conformance case uses exactly that); only the general reading waits.
    if general && (bits(word, 33, 32) == 2 || (bits(word, 33, 32) == 0 && !established)) {
        blocked = blocked.or(Some(SOP2_PA_DEST_PENDING));
    }
    // >>> THE SWAPPED ORIENTATION READ THROUGH THE SPEC'S FIELD TABLE: SRC1 the output register
    // fed back (the blend DESTINATION), SRC2 the shader colour (the SOURCE), every established
    // selector and complement, and the colour/alpha ops ADD or SUBTRACT (`T1 - T2` = dst - src,
    // a REVERSE subtract). The copy of SRC2 is what the shader emits; the equation becomes the
    // pipeline blend (`crate::rop_blend`). The two pinned `swapped` words above keep their
    // measured readings - this arm only admits words they do not.
    // MEASURED: a fighting title's main menu draws its SELECTED item's label through
    // `0x81800c2160050000` (`dst - src*src.a` on colour and alpha) over a white highlight bar -
    // white glyphs subtracted out of white leave black text, the one reading in which that label
    // is legible at all. Refused, the label was simply absent.
    let swapped_spec = !swapped && !established
        && bits(word, 58, 57) == 0
        && bits(word, 51, 51) == 0
        && bits(word, 49, 49) == 0
        && bits(word, 48, 48) == 0
        && bits(word, 46, 44) == 0                                   // no repeat
        && bits(word, 20, 20) == 0 && bits(word, 15, 14) == 0       // no src1/alpha/dest modifier
        && bits(word, 19, 18) <= 1 && bits(word, 17, 16) <= 1       // ADD or SUBTRACT
        && bits(word, 33, 32) == 1 && bits(word, 27, 21) == 0       // dest o[0]
        && bits(word, 31, 30) == 1 && bits(word, 13, 7) == 0        // src1 o[0]
        && bits(word, 29, 28) == 2                                  // src2 the PA bank
        && bits(word, 40, 38) <= 4 && bits(word, 37, 35) <= 4       // colour selectors 0-4
        && bits(word, 53, 52) <= 2 && bits(word, 42, 41) <= 2;      // alpha selectors 0-2
    // >>> THE SAME FIELD TABLE WITH NEITHER SOURCE THE OUTPUT REGISTER: an ordinary 8-bit
    // COMBINE, not a blend, and emitted as one ([`Op::Sop2`] with its alpha pair).
    //
    // Every arm above is a BLEND because one of its slots names `o[0]`, the destination the ROP
    // feeds back - which is why they emit a copy and hand the equation to the pipeline. A word
    // whose two sources are both ordinary registers has no pipeline half: the shader computes
    // the whole equation, so the whole field table has to be read, colour pair AND alpha pair.
    //
    // MEASURED, by a closure no other reading survives. One title's bloom-composite program
    // ends `sop2 o[0] <- pa[0], sa[0]` (`0x81800005b0000000`): `mod1` set over `sel1 = ZERO`
    // (colour coefficient 1 on src1), `sel2 = ZERO` (0 on src2), `asel1 = ZERO` (0 on src1's
    // alpha) and `amod2` (bit 34) set over `asel2 = ZERO` (1 on src2's alpha) - so
    // `rgb = pa[0].rgb, a = sa[0].a`. The program's own instructions say why: `pa[0]` holds the
    // clamped colour packed to bytes under a THREE-channel mask, so its byte 3 is the leftover
    // top of an F16 lane, and its SECONDARY program writes exactly ONE byte of `sa[0]` - byte 3,
    // the alpha, with the literal `0xff` - which nothing else in either program reads. The
    // combine is what consumes it: an opaque alpha. Read as a copy of `pa[0]` (the first arm's
    // argument), the output alpha would be that leftover F16 byte.
    //
    // The admitted space is the established part of the table only, as in `swapped_spec`: no
    // predicate, bank extension, repeat or modifier, ADD or SUBTRACT (`T1 - T2`) ops, colour
    // selectors 0-4 and alpha selectors 0-2.
    let combine = !established && !general && !swapped && !swapped_spec
        && bits(word, 58, 57) == 0
        && bits(word, 51, 51) == 0
        && bits(word, 49, 49) == 0
        && bits(word, 48, 48) == 0
        && bits(word, 46, 44) == 0                                   // no repeat
        && bits(word, 20, 20) == 0 && bits(word, 15, 14) == 0       // no src1/alpha/dest modifier
        && bits(word, 19, 18) <= 1 && bits(word, 17, 16) <= 1       // ADD or SUBTRACT
        && bits(word, 31, 30) != 1 && bits(word, 29, 28) != 1       // neither source is o[]
        && bits(word, 40, 38) <= 4 && bits(word, 37, 35) <= 4       // colour selectors 0-4
        && bits(word, 53, 52) <= 2 && bits(word, 42, 41) <= 2;      // alpha selectors 0-2
    if !established && !swapped && !general && !swapped_spec && !combine {
        blocked = blocked.or(Some(
            "0x80 SOP2 in a form outside the fragment epilogue this corpus establishes - its \
             coefficient and op fields are not read, only pinned (see `decode_grp_sop2`)",
        ));
    }

    // The operand grammar, which the chain above confirms. The SOURCE is whichever slot does
    // NOT name the output bank: that is the whole content of the def-use closure this group is
    // read through, and it is what makes the swapped shape the same instruction rather than a
    // second reading of it.
    let (s1_bank, s1_index) = r7_source_bank_index(bits(word, 31, 30) as u8, bits(word, 13, 7));
    let src1 = if swapped || swapped_spec {
        let sel = bits(word, 29, 28) as u8;
        let (bank, index) = r7_source_bank_index(sel, bits(word, 6, 0));
        Operand::plain(bank, index, sel)
    } else {
        Operand::plain(s1_bank, s1_index, bits(word, 31, 30) as u8)
    };
    let dest_sel = bits(word, 33, 32) as u8;
    let dest = match r7_dest_bank_index(dest_sel, bits(word, 27, 21)) {
        Some((b, i)) => Some(Operand::plain(b, i, dest_sel)),
        None => {
            blocked = blocked.or(Some("0x80 SOP2 destination in index mode"));
            None
        }
    };

    if combine {
        // The plain-SOP2 field table, every field read (the same table `crate::rop_blend` reads
        // for the blend shapes): colour `sel1`/`mod1` (40:38 / 56) and `sel2`/`mod2` (37:35 /
        // 47), alpha `asel1`/`amod1` (53:52 / 43) and `asel2`/`amod2` (42:41 / 34), ops at
        // 19:18 (colour) and 17:16 (alpha). The colour table is ZERO, src1 colour, src2 colour,
        // src1 alpha, src2 alpha; the alpha table is ZERO, src1 alpha, src2 alpha.
        let colour_factor = |sel: u32| match sel {
            0 => SopFactor::Zero,
            1 => SopFactor::Src1Color,
            2 => SopFactor::Src2Color,
            3 => SopFactor::Src1Alpha,
            _ => SopFactor::Src2Alpha,
        };
        let alpha_factor = |sel: u32| match sel {
            0 => SopFactor::Zero,
            1 => SopFactor::Src1Alpha,
            _ => SopFactor::Src2Alpha,
        };
        let op = |v: u32| if v == 0 { SopOp::Add } else { SopOp::Sub };
        let (s2_bank, s2_index) = r7_source_bank_index(bits(word, 29, 28) as u8, bits(word, 6, 0));
        return Instr {
            op: Op::Sop2 {
                color: op(bits(word, 19, 18)),
                alpha: op(bits(word, 17, 16)),
                f1: colour_factor(bits(word, 40, 38)),
                f1_complement: bits(word, 56, 56) != 0,
                f2: colour_factor(bits(word, 37, 35)),
                f2_complement: bits(word, 47, 47) != 0,
                alpha_coeffs: Some([
                    (alpha_factor(bits(word, 53, 52)), bits(word, 43, 43) != 0),
                    (alpha_factor(bits(word, 42, 41)), bits(word, 34, 34) != 0),
                ]),
            },
            pred: short_predicate(bits(word, 58, 57)),
            dest,
            // No write mask field: the instruction writes the whole register, all four bytes.
            write_mask: [true, true, true, true],
            srcs: vec![src1, Operand::plain(s2_bank, s2_index, bits(word, 29, 28) as u8)],
            // A four-byte register, as SOP2M's - the emitter reads the data type off the op.
            half_precision: false,
            raw: word,
            group: 0x80,
            blocked,
        };
    }

    Instr {
        op: Op::CopyFx8,
        // The predicate field is pinned to 0 by the guard above, which is the unpredicated
        // encoding SOP2M reads the same way.
        pred: short_predicate(bits(word, 58, 57)),
        dest,
        // No write mask field: the instruction writes the whole register, all four bytes.
        write_mask: [true, true, true, true],
        srcs: vec![src1],
        // Neither side is a float view - both are the packed-byte register. `half_precision`
        // describes a float precision and means nothing here; the emitter reads
        // `Op::CopyFx8` instead.
        half_precision: false,
        raw: word,
        group: 0x80,
        blocked,
    }
}

/// Decode a group-0x98 IMA8, the 8-BIT INTEGER MULTIPLY-ADD (opcode1 0x13): per byte,
/// `dest = src1 * src2 + src0`, wrapped to 8 bits or saturated at 255. See [`Op::IntMad8`].
///
/// | field | bits | | field | bits |
/// |---|---|---|---|---|
/// | `pred` (2-bit short form) | 58:57 | | `repeat` | 46:44 |
/// | colour complement of src1 / src2 / addend | 56 / 47 / 42 | | `sat` | 43 |
/// | colour addend select | 53:52 | | alpha addend select | 41 |
/// | alpha complement of src2 / src1 / addend | 40 / 39 / 38 | | src1 / src2 alpha select | 37 / 36 |
/// | addend negate | 35 | | `src0bank` (1 bit) | 34 |
/// | `destbankext` / `src1bankext` / `src2bankext` | 51 / 49 / 48 | | banks | 33:32 / 31:30 / 29:28 |
/// | `destnum` / `src0num` / `src1num` / `src2num` | 27:21 / 20:14 / 13:7 / 6:0 | | | |
///
/// # Only the own-byte form, and why that one is certain
/// With every selector, complement and negate bit clear, each byte's terms are that byte of
/// src0, src1 and src2 - the reading every description of the group agrees on. The numeric
/// codes of the non-zero selectors come from a single description, so they are refused by name
/// rather than wired. The corpus closes the own-byte form: its one word, in a vertex prologue,
/// is `x = x * 0x01010101 + 0x00000001` over a register the preceding SOP left as 0 or 255 per
/// byte, followed by a U8 unpack of byte 0 - a boolean NOT (255 -> 0, 0 -> 1) under this
/// reading, which also pins the WRAP (a saturating add would leave 255 at 255).
pub(super) fn decode_grp_ima8(word: u64) -> Instr {
    let mut blocked: Option<&'static str> = None;
    let mut block = |reason: &'static str| {
        if blocked.is_none() {
            blocked = Some(reason);
        }
    };
    if bits(word, 56, 56) != 0 || bits(word, 47, 47) != 0 || bits(word, 42, 42) != 0 || bits(word, 40, 38) != 0 {
        block("0x98 IMA8: a term COMPLEMENT bit - which bit complements which term is not established");
    }
    if bits(word, 53, 52) != 0 || bits(word, 41, 41) != 0 || bits(word, 37, 36) != 0 {
        block("0x98 IMA8: a non-zero term SELECTOR (alpha replication / addend source) - its numeric codes are not established");
    }
    if bits(word, 35, 35) != 0 {
        block("0x98 IMA8: the addend NEGATE - not established");
    }
    if bits(word, 46, 44) != 0 {
        block("0x98 IMA8: a repeat - the repeat grammar is not established for this group");
    }
    let dest = if bits(word, 51, 51) != 0 {
        block("0x98 IMA8: an extended destination bank");
        None
    } else {
        match r7_dest_bank_index(bits(word, 33, 32) as u8, bits(word, 27, 21)) {
            Some((bank, index)) => Some(Operand::plain(bank, index, bits(word, 33, 32) as u8)),
            None => {
                block("0x98 IMA8: an index-mode destination");
                None
            }
        }
    };
    let src0_sel = bits(word, 34, 34) as u8;
    let (src0_bank, src0_index) = r7_src0_temp_or_pa(src0_sel, bits(word, 20, 14));
    let src0 = Operand::plain(src0_bank, src0_index, src0_sel);
    let mut source = |ext: bool, sel: u8, field: u32| -> Operand {
        if !ext {
            let (bank, index) = r7_source_bank_index(sel, field);
            return Operand::plain(bank, index, sel);
        }
        block("0x98 IMA8: an extended source bank (immediate / constant / indexed) - not established for this group");
        Operand::plain(Bank::Temp, 0, sel)
    };
    let src1 = source(bits(word, 49, 49) != 0, bits(word, 31, 30) as u8, bits(word, 13, 7));
    let src2 = source(bits(word, 48, 48) != 0, bits(word, 29, 28) as u8, bits(word, 6, 0));
    Instr {
        op: Op::IntMad8 { sat: bits(word, 43, 43) != 0 },
        pred: short_predicate(bits(word, 58, 57)),
        dest,
        // One 32-bit lane, all four of its bytes - the group has no write mask.
        write_mask: [true, false, false, false],
        srcs: vec![src0, src1, src2],
        half_precision: false,
        raw: word,
        group: 0x98,
        blocked,
    }
}

/// Decode a group-0x90 SOP2M, the 8-BIT FIXED-POINT SUM-OF-PRODUCTS combiner (opcode1 0x12).
///
/// | field | bits | | field | bits |
/// |---|---|---|---|---|
/// | `pred` (2-bit short form) | 58:57 | | `wmask` | 46:43 |
/// | `mod1` | 56 | | `aop` (alpha op) | 42:41 |
/// | `cop` (colour op) | 53:52 | | `sel1` / `sel2` | 40:38 / 37:35 |
/// | `destbankext` | 51 | | `destbank` | 33:32 |
/// | `src1bankext` / `src2bankext` | 49 / 48 | | `src1bank` / `src2bank` | 31:30 / 29:28 |
/// | `mod2` | 47 | | `destnum` | 27:21 |
/// | | | | `src1num` / `src2num` | 13:7 / 6:0 |
///
/// # The write mask is ROTATED, and it is the one field that is easy to get silently wrong
/// The raw field carries ALPHA in bit 0 and RGB in bits 3:1. Rotating alpha up to bit 3 gives
/// the ordinary `[x, y, z, w]` order every other group uses. Reading it unrotated writes the
/// wrong channel with no other symptom.
///
/// # What is NOT modelled, and blocks rather than guessing
/// Selector values 1, 4 and 5 (the reference material establishes 0, 2, 3, 6 and 7 only), a
/// destination bank extension (no corpus program sets it), and the `sel`/`mod` combination is
/// otherwise taken exactly as documented. [[vitaslop-fx8-family-is-a-wall]] recorded this
/// whole family as unreadable from four sources; what changed is the OPERAND grammar and the
/// fact that the selector picks a COEFFICIENT rather than an operand - see [`SopFactor`].
///
/// # The corpus check that says the layout is right
/// Five captured fragment programs carry this instruction, always in the alpha-test macro,
/// and in every one the destination this decode produces is EXACTLY the register the next two
/// instructions (an OR that zeroes it under the inverse predicate, and a VTST that compares it
/// against zero) write and read. Two different destinations across the five programs, both
/// matching. A wrong bank or number field would have to be wrong in the same direction as an
/// independently-decoded neighbour to produce that.
pub(super) fn decode_grp_sop2m(word: u64) -> Instr {
    let mut blocked: Option<&'static str> = None;
    let pred = short_predicate(bits(word, 58, 57));

    let sop_op = |v: u32| match v {
        0 => SopOp::Add,
        1 => SopOp::Sub,
        2 => SopOp::Min,
        _ => SopOp::Max,
    };
    let color = sop_op(bits(word, 53, 52));
    let alpha = sop_op(bits(word, 42, 41));

    let mut factor = |v: u32| match v {
        0 => SopFactor::Zero,
        2 => SopFactor::Src1Color,
        3 => SopFactor::Src1Alpha,
        6 => SopFactor::Src2Color,
        7 => SopFactor::Src2Alpha,
        _ => {
            // 1, 4 and 5 are absent from every source consulted. A combiner coefficient that
            // is guessed wrong scales a whole term, so this blocks.
            blocked = blocked.or(Some("0x90 SOP2M source selector 1/4/5 not established"));
            SopFactor::Zero
        }
    };
    let f1 = factor(bits(word, 40, 38));
    let f2 = factor(bits(word, 37, 35));

    // Sources. An 8-bit type is never double-register scaled, so the operand's number is a
    // direct register index, exactly as the bitwise family's is.
    let mut source = |bank_sel: u8, field_val: u32, ext: bool| -> Operand {
        if ext {
            // The IMMEDIATE row is assembled per group and this layout carries no extended
            // immediate fields, so the operand's own number IS the literal - the same rule the
            // TEST group states.
            if bank_sel & 3 == 2 {
                return Operand::plain(Bank::Immediate, (field_val & 0x7f) as u8, bank_sel);
            }
            match ext_source(bank_sel, field_val, true) {
                Ok(o) => return o,
                Err(why) => {
                    blocked = blocked.or(Some(why));
                    return Operand::plain(Bank::Temp, 0, bank_sel);
                }
            }
        }
        let (bank, index) = r7_source_bank_index(bank_sel, field_val);
        Operand::plain(bank, index, bank_sel)
    };
    let s1 = source(bits(word, 31, 30) as u8, bits(word, 13, 7), bits(word, 49, 49) != 0);
    let s2 = source(bits(word, 29, 28) as u8, bits(word, 6, 0), bits(word, 48, 48) != 0);

    // Destination. The extension bit selects a different bank row that no corpus program uses,
    // so it is reported rather than resolved from an unchecked table.
    if bits(word, 51, 51) != 0 {
        blocked = blocked.or(Some("0x90 SOP2M destination bank extension not established"));
    }
    let dest_sel = bits(word, 33, 32) as u8;
    let dest = match r7_dest_bank_index(dest_sel, bits(word, 27, 21)) {
        Some((b, i)) => Some(Operand::plain(b, i, dest_sel)),
        None => {
            blocked = blocked.or(Some("0x90 SOP2M destination in index mode"));
            None
        }
    };

    // ALPHA IN BIT 0, RGB IN BITS 3:1 - rotate alpha to the top so the mask is [x,y,z,w].
    let raw_mask = bits(word, 46, 43);
    let rotated = ((raw_mask & 0b1110) >> 1) | ((raw_mask & 1) << 3);
    let write_mask = [
        rotated & 1 != 0,
        rotated & 2 != 0,
        rotated & 4 != 0,
        rotated & 8 != 0,
    ];

    Instr {
        op: Op::Sop2 {
            color,
            alpha,
            f1,
            f1_complement: bits(word, 56, 56) != 0,
            f2,
            f2_complement: bits(word, 47, 47) != 0,
            // SOP2M has ONE selector pair; channel 3 takes it like the colour channels.
            alpha_coeffs: None,
        },
        pred,
        dest,
        write_mask,
        srcs: vec![s1, s2],
        // The register file this instruction sees is four 8-bit channels, which is neither of
        // the two float widths `half_precision` selects between. The emitter reads the data
        // type off the OP, so this stays false rather than claiming an F16 read.
        half_precision: false,
        raw: word,
        group: 0x12,
        blocked,
    }
}

/// Decode a group-0x48 VTST (test -> predicate). The field layout is a fact from the SGX543
/// ISA reference's TEST group, cross-checked between a field-level decoder layout and the
/// hardware bit-definition macros (see the distilled TEST-group spec, section T.1):
///
/// | field | bits | | field | bits |
/// |---|---|---|---|---|
/// | `pred` | 58:56 | | `chan_cc` | 38:36 |
/// | `src1_neg` | 50 | | `pdst_n` | 35:34 |
/// | `src1_ext` / `src2_ext` | 49 / 48 | | `dest_bank` | 33:32 |
/// | `prec` | 47 | | `src1_bank` / `src2_bank` | 31:30 / 29:28 |
/// | `sign_test` | 43:42 | | `dest_n` | 27:21 |
/// | `zero_test` | 41:40 | | `test_wben` | 20 |
/// | `test_crcomb_and` | 39 | | `alu_sel` / `alu_op` | 19:18 / 17:14 |
/// | | | | `src1_n` / `src2_n` | 13:7 / 6:0 |
///
/// The instruction computes `r = alu(src1', src2)` per channel (with `src1'` negated when
/// `src1_neg`), forms a per-channel boolean by testing `r` against ZERO, reduces the four
/// booleans per `chan_cc`, and writes the single bit to predicate `p[pdst_n]`. With
/// `test_wben` it also writes `r` to the destination register.
///
/// The three test fields collapse to one comparison here: `sign_test` (0 none, 1 negative,
/// 2 positive) and `zero_test` (0 none, 1 zero, 2 notzero) combined by `test_crcomb_and`
/// (1 = AND, 0 = OR) enumerate exactly the six relations of [`TestCmp`]. Combinations that do
/// not (both sub-tests disabled, a reserved value, or a contradictory pair) are BLOCKED rather
/// than approximated.
///
/// Operands use the shared decode with the extension row ([`ext_source`]); float ALU types are
/// double-register scaled and the bitwise family is not, exactly as elsewhere.
pub(super) fn decode_grp_test(word: u64) -> Instr {
    let mut blocked: Option<&'static str> = None;
    let predicate_raw = bits(word, 58, 56);
    let pred = ext_predicate(predicate_raw);
    if matches!(pred, Predicate::Raw(_)) {
        blocked = blocked.or(Some("PN (per-instance) predicate depends on repeat state - not modeled"));
    }

    // The ALU whose result is tested: family from `alu_sel`, width from `prec`, operation
    // from `alu_op`. Only FLOAT (both widths) and the BITWISE AND are modelled - the integer
    // families' op numbering is not established, so they block instead of guessing.
    let alu_sel = bits(word, 19, 18);
    let alu_op = bits(word, 17, 14);
    let prec = bits(word, 47, 47);
    let (alu, half_precision, float_ty) = match (alu_sel, alu_op) {
        (0, 2) => (TestAlu::Add, prec == 0, true),
        (0, 13) => (TestAlu::Mul, prec == 0, true),
        (0, 14) => (TestAlu::Sub, prec == 0, true),
        // VDP, a four-channel DOT. The vendor's SGX543 TEST-group definitions number the float
        // family's ops 2 VADD, 3 VFRC, 4 RCP, 5 RSQ, 6 LOG, 7 EXP, 8 VDP, 9 VMIN, 10 VMAX,
        // 11 VDSX, 12 VDSY, 13 VMUL, 14 VSUB - the same table the three arms beside this one
        // already rest on (2, 13, 14) - and its compiler states that the dot is replicated to
        // every channel. MEASURED on a shooter's fragment program: `p1 = dot4(pa[0..1] as f16,
        // (1,1,1,1)) >= 0` - a sign test on a channel sum - and blocked, every draw of the
        // pair was dropped.
        (0, 8) => (TestAlu::Dot, prec == 0, true),
        (3, 0) => (TestAlu::BitAnd, false, false),
        // The BITWISE family's SHIFT LEFT. Three routes agree and none of them is a guess:
        //
        // * `usse-spec-test-ops.md` gives the family's ordering as 0=AND, 1=OR, 2=XOR, 3=SHL,
        //   and marks 4..7 INFERRED.
        // * `usse-spec-test-mask-forms.md` reaches the same table from a different source and
        //   CORRECTS only 4..7 (ROL=5, a gap at 6, ASR=7). The two disagree about nothing at
        //   or below 3, so the value in hand does not depend on which of them is right.
        // * The IDIOM refutes the only competing reading that could be constructed - that the
        //   TEST group reuses the separate VBW group's `op1` numbering, where 3 is XOR. The
        //   two corpus instances (`frag_7089f16e34be693f` #31 and #34) are the two SIDES of a
        //   facing select: a VTSTMSK writes `0x0000FFFF`-or-zero from `GLOBAL[16]` (EQ for one,
        //   NE for the other), the very next instruction tests THAT register against the inline
        //   immediate 31, and a `mov IfP(0)` follows. Under XOR both tests are `(mask ^ 31) > 0`
        //   - unconditionally TRUE for either mask value - so both movs would always fire, the
        //   second would always win, and the two complementary VTSTMSKs above them would be
        //   dead code the compiler emitted for nothing. Under SHL each test is `(mask << 31)`,
        //   which keeps bit 0 of the mask and makes exactly one side fire. That is the same
        //   two-sided facing select the `(1, 10)` arm below documents for other titles.
        //
        // The shift amount is required to be an inline immediate below 32 (checked once the
        // operands are decoded, further down). WGSL leaves a shift of 32 or more indeterminate
        // and no source we hold states what the device does there, so that case is REFUSED
        // rather than masked into something plausible.
        //
        // WHAT WOULD REFUTE THIS, named here rather than left for a later reader to notice: an
        // instance whose src1 is not a value this program's own VTSTMSK just wrote, or whose
        // shift amount is not 31 - either one puts the op back in a domain where SHL and XOR
        // give different answers and the idiom no longer decides between them.
        (3, 3) => (TestAlu::BitShl, false, false),
        // The 8-BIT family (alu_sel 2). Its operands are read as four 8-bit unsigned-
        // normalised channels whatever `prec` says - the precision bit selects between the two
        // FLOAT widths and has no meaning once the family is an integer one. This is the arm
        // the corpus's alpha-test macro takes, always as the subtract that turns a comparison
        // into a test against zero.
        (2, 8) => (TestAlu::Fx8Sub, false, false),
        // The INT16 family (`alu_sel` 1) at its two HIGH op numbers. The reference states that
        // the integer families "reuse the family's integer add/sub/mul/etc. op numbering (e.g.
        // a signed 32-bit subtract at the high alu_op values)", and 14 is VSUB in the FLOAT
        // family's own table - so the two high values are the family's subtract pair. Which of
        // the two is which (signed/unsigned, or the two widths `prec` also selects between) is
        // NOT established and is deliberately not claimed: both are emitted as an integer
        // subtract, which is the same expression either way.
        //
        // Every occurrence in the corpus is the same idiom - a bitwise AND of a uniform's
        // branch bits, then this test for NOT-ZERO against the program's own literal-zero
        // register - where the subtract's sign and operand order cannot change the answer at
        // all. A future case where they could is one this comment is here to make visible.
        (1, 14 | 15) => (TestAlu::IntSub, false, false),
        // The INT16 family at op 10, which is where a THIRD title's whole lit-material family
        // sits - `frag_81f43190` and fourteen siblings, the shaders that draw its terrain,
        // characters and props. Every one of them is the same two-instruction idiom and nothing
        // else:
        //
        //   vtst  <- GLOBAL[16], SA[k]   cmp EQ   -> p0     ; then a `mov IfNotP(0)`
        //   vtst  <- GLOBAL[16], SA[k]   cmp NE   -> p0     ; then a `mov IfNotP(0)`
        //
        // - a two-sided select on the FACING bit. Two facts close it inside that domain without
        // establishing the integer family's op numbering, which no source we hold states:
        //
        // * `GLOBAL[16]` is the front-facing bit and the emitter materialises it as `select(0u,
        //   1u, front_facing)`, so src1 is 0 or 1 and NEVER negative.
        // * `SA[k]` is the program's own literal ZERO (`frag_81f43190`: `literal SA[39] =
        //   0x00000000`). The operand prints as `SA[78]` under a float decode only because that
        //   decode doubles the register number; this family is not double-register.
        //
        // On {0,1} against zero, `a - b`, `a + b` and `max(a, b)` all test the same predicate,
        // and 10 is VMAX in the FLOAT family's own numbering that the reference says the integer
        // families reuse - so every reading that numbering allows gives the same answer here.
        // What would REFUTE it: an instance of `(1, 10)` whose src2 is not the literal zero, or
        // whose src1 is not the facing bit. That is a case this arm must not silently absorb, so
        // it is named here rather than left to a future reader to notice.
        //
        // Leaving it blocked is not the safe option it looks like. The pair then falls back to
        // the fixed-function approximation, which paints this title's world FLAT - a black
        // course at address and a flat green one at the ball - with no error anywhere.
        (1, 10) => (TestAlu::IntSub, false, false),
        // The same family at op 7, and the same closure: what is tested is an INTEGER SWITCH.
        // A newer title's material uber-shader (`BlendTexture1BlendModeOf{Color,Alpha}`, both
        // declared `Uniform S32`) tests the mode register against the program's own literal
        // registers - 10, 2, 3, 1, 4, 5, 6, 7, 8, 9 and 0, one case each - for EQUAL, plus one
        // `mode >= 10` range guard ahead of them, every one followed by the branch to that
        // case's blend. Small integers against small integer literals: `a - b` tests exactly
        // the predicate each of those relations asks for, and so would any compare the op could
        // be. What would REFUTE it is an operand that is not an integer the compare could
        // overflow on, which a mode switch never has. Blocked, every draw of the shader was
        // dropped - the title's Now Loading screen among them.
        (1, 7) => (TestAlu::IntSub, false, false),
        _ => {
            blocked = blocked.or(Some("0x48 VTST ALU family/op not modeled"));
            (TestAlu::Sub, prec == 0, true)
        }
    };

    // sign_test x zero_test x combiner -> one relation against zero.
    let cmp = match (bits(word, 43, 42), bits(word, 41, 40), bits(word, 39, 39)) {
        (0, 1, _) => TestCmp::Eq,
        (0, 2, _) => TestCmp::Ne,
        (1, 0, _) => TestCmp::Lt,
        (2, 0, _) => TestCmp::Gt,
        (1, 1, 0) => TestCmp::Le,
        (2, 1, 0) => TestCmp::Ge,
        (1, 2, 1) => TestCmp::Lt, // negative AND non-zero is just negative
        (2, 2, 1) => TestCmp::Gt,
        _ => {
            blocked = blocked.or(Some("0x48 VTST sign/zero sub-test combination not modeled"));
            TestCmp::Ne
        }
    };

    let reduce = match bits(word, 38, 36) {
        c @ 0..=3 => TestReduce::Channel(c as u8),
        4 => TestReduce::AndAll,
        5 => TestReduce::OrAll,
        _ => {
            // 6/7 are the per-channel / paired forms, whose vector meaning is not confirmed.
            blocked = blocked.or(Some("0x48 VTST chan_cc per-channel/paired reduction not modeled"));
            TestReduce::Channel(0)
        }
    };
    let pdst = bits(word, 35, 34) as u8;
    let write_back = bits(word, 20, 20) != 0;

    // Sources. A float ALU type is double-register scaled; the bitwise family is not, and the
    // SPECIAL/IMMEDIATE extension banks are never scaled either.
    let mut source = |bank_sel: u8, field_val: u32, ext: bool| -> Operand {
        if ext {
            // The IMMEDIATE row is assembled per group, so the shared [`ext_source`] leaves it
            // to the caller. The TEST layout carries no extended-immediate assembly fields, so
            // the operand's own 7-bit number IS the literal (spec T.5b step 6) - the form the
            // corpus's flag-bit tests use.
            if bank_sel & 3 == 2 {
                return Operand::plain(Bank::Immediate, (field_val & 0x7f) as u8, bank_sel);
            }
            match ext_source(bank_sel, field_val, false) {
                Ok(o) => return o,
                Err(why) => {
                    blocked = blocked.or(Some(why));
                    return Operand::plain(Bank::Temp, 0, bank_sel);
                }
            }
        }
        let (bank, index) = if float_ty {
            source_bank_index(bank_sel, field_val, 124, |v| (v as u8).wrapping_mul(2))
        } else {
            r7_source_bank_index(bank_sel, field_val)
        };
        Operand::plain(bank, index, bank_sel)
    };
    let mut s1 = source(bits(word, 31, 30) as u8, bits(word, 13, 7), bits(word, 49, 49) != 0);
    s1.neg = bits(word, 50, 50) != 0;
    let mut s2 = source(bits(word, 29, 28) as u8, bits(word, 6, 0), bits(word, 48, 48) != 0);
    // `src2_vscomp` (bit 46) consumes src2 as a BROADCAST SCALAR rather than as a vector.
    // The broadcast channel is 0, corroborated by the parameter table on the real alpha test:
    // its src2 is `Alphathreshold`, a ONE-component F16 uniform, so the only channel that
    // holds it is 0 - while the reduction picks channel 3 (alpha) on the src1 side. Reading
    // src2 per channel instead lands on the next register entirely, which makes the threshold
    // whatever happens to follow the uniform and the cutout stop matching the texture.
    if bits(word, 46, 46) != 0 {
        s2.swizzle = [0; 4];
    }

    // A SHIFT's amount has to be known to be in range. WGSL leaves a shift of 32 or more
    // indeterminate, and what the device does there is not established by either spec source,
    // so anything but an inline immediate below 32 is refused instead of masked.
    if matches!(alu, TestAlu::BitShl)
        && !matches!(s2.bank, Bank::Immediate if (s2.index as u32) < 32)
    {
        blocked = blocked.or(Some(
            "0x48 VTST shift-left whose amount is not an inline immediate below 32 - a shift of \
             32 or more is indeterminate in WGSL and the device's behaviour is not established",
        ));
    }

    // The general-register destination is only written when `test_wben` is set; otherwise the
    // dest fields are inert and the instruction is predicate-only.
    let dest = if write_back {
        let dest_sel = bits(word, 33, 32) as u8;
        match r7_dest_bank_index(dest_sel, bits(word, 27, 21)) {
            Some((b, i)) => Some(Operand::plain(b, i, dest_sel)),
            None => {
                blocked = blocked.or(Some("0x48 VTST write-back destination in index mode"));
                None
            }
        }
    } else {
        None
    };

    Instr {
        op: Op::Test { alu, cmp, reduce, pdst, write_back },
        pred,
        dest,
        write_mask: [write_back, write_back, write_back, write_back],
        srcs: vec![s1, s2],
        half_precision,
        raw: word,
        group: 0x09,
        blocked,
    }
}

/// Decode a group-0x78 VTSTMSK (test -> per-channel MASK). The layout is the TEST group's,
/// with two slots swapped, and it is a fact from the same distilled TEST-group spec that
/// established [`decode_grp_test`] (section T.2):
///
/// | field | bits | | field | bits |
/// |---|---|---|---|---|
/// | `pred` | 58:56 | | `tst_mask_type` | 37:36 |
/// | `test_flag_2` | 50 | | `dest_bank` | 33:32 |
/// | `src1_ext` / `src2_ext` | 49 / 48 | | `src1_bank` / `src2_bank` | 31:30 / 29:28 |
/// | `prec` | 47 | | `dest_n` | 27:21 |
/// | `src2_vscomp` | 46 | | `test_wben` | 20 |
/// | `rpt_count` | 45:44 | | `alu_sel` / `alu_op` | 19:18 / 17:14 |
/// | `sign_test` / `zero_test` | 43:42 / 41:40 | | `src1_n` / `src2_n` | 13:7 / 6:0 |
/// | `test_crcomb_and` | 39 | | | |
///
/// It computes the same `alu(src1, src2)` per channel and the same test against zero as its
/// VTST sibling, and differs only in where the four booleans go: VTST reduces them to one
/// predicate bit, this writes one value per channel into a general register. There is no
/// `chan_cc` and no `pdst_n`.
///
/// # What the corpus establishes, and what is therefore refused
/// The captured corpora hold only a handful of distinct group-0x78 words: a golf title's shadow
/// filter (the `0x78c08aa0...` family, NUMERIC mask, float subtract - the calibration point),
/// one crash blob's unsigned-16 pair, and a fighting title's four `0x78c48902...` words (8-BIT
/// mask type, float add, with `src1_neg` set - see `every_blocked_instruction_in_every_blob`).
/// So the encoding this EMITS is a couple of points in the space, and every field value away
/// from them is BLOCKED rather than extrapolated:
///
/// * `tst_mask_type` other than NUMERIC. The numeric form writes `1.0` / `0.0` per channel,
///   which is what the consumer needs (the very next instruction dots the mask against the
///   sample's four bilinear coefficients, i.e. averages the four comparisons). The 8-bit and
///   precision-width mask forms write a BIT PATTERN whose width rule is not established, and a
///   wrong one there is a shadow that is either always on or always off. That includes the
///   8-BIT form with a FLOAT family, which the fighting title emits four times: the two
///   readings disagree about BOTH the value (`1.0` if the data type decides, `0xFF` if the
///   form's name does) AND the channel count (four if the family decides, one if the form
///   does), and nothing in either corpus or reference separates them.
/// * `test_flag_2` (bit 50) set ON A NON-FLOAT FAMILY. The bit itself is no longer open - it is
///   `src1_neg`, and the float path applies it (see the operand decode below) - but the
///   raw-lane emit path the non-float families use cannot express a negation, and dropping one
///   silently is worse than refusing.
/// * `test_wben` clear. With no predicate destination and the write-back disabled the
///   instruction would write nothing at all, which is not a thing a compiler emits - so a clear
///   bit means the field means something this does not model.
///
/// Note what `test_wben` does NOT decide here: the register write itself. Both readings of the
/// bit that survive - "enable the destination write" and VTST's "ALSO write the raw ALU result"
/// - agree that the destination is written when it is set, and the corpus's consumer requires
/// the MASK to be what lands there.
pub(super) fn decode_grp_test_mask(word: u64) -> Instr {
    let mut blocked: Option<&'static str> = None;
    let predicate_raw = bits(word, 58, 56);
    let pred = ext_predicate(predicate_raw);
    if matches!(pred, Predicate::Raw(_)) {
        blocked = blocked.or(Some("PN (per-instance) predicate depends on repeat state - not modeled"));
    }
    // The mask FORM. Checked against the ALU family below, because what this field selects is
    // the FORMAT OF THE WRITTEN VALUE and the format's width comes from the family - see the
    // `mask_type` gate after the ALU table.
    let mask_type = bits(word, 37, 36);
    if bits(word, 20, 20) == 0 {
        blocked = blocked.or(Some(
            "0x78 VTSTMSK with test_wben clear: the instruction would write neither a predicate \
             nor a register",
        ));
    }

    // The ALU whose result is tested, and the relation it is tested by: the same two tables
    // VTST reads, from the same fields.
    let alu_sel = bits(word, 19, 18);
    let alu_op = bits(word, 17, 14);
    let prec = bits(word, 47, 47);
    let (alu, half_precision, float_ty) = match (alu_sel, alu_op) {
        (0, 2) => (TestAlu::Add, prec == 0, true),
        (0, 13) => (TestAlu::Mul, prec == 0, true),
        (0, 14) => (TestAlu::Sub, prec == 0, true),
        // >>> THE 16/32-BIT INTEGER FAMILY'S UNSIGNED 16-BIT SUBTRACT.
        //
        // This is the one non-float VTSTMSK that has ever been seen: the word
        // `0x7802019271f6a839`, which panicked a user's run several holes into a round. Every
        // part of it is now sourced rather than guessed - see the `mask_type` gate below for
        // the written value, and note the two things that make it translatable at all:
        //
        //   * `float_ty = false`, so the operands are NOT doubled. That was the one open
        //     contradiction between the two clean-room passes, and the CORPUS settled it: 12
        //     decisive cases over 4 programs and two unrelated titles where a non-float TEST
        //     operand stays inside its program's declared register file only if it is not
        //     doubled, and none the other way (`test_group_operand_numbering_evidence`).
        //   * The operation only has to be right about ADD vs SUB vs MUL, because the relation
        //     is `== 0` and `a - b == 0` iff `a == b` at any width and either signedness. Op 10
        //     being the unsigned 16-bit subtract is corroborated by the vendor's own hardware
        //     header, which pins indices 14/15 of this family as the 32-bit subtracts and so
        //     anchors the table numerically.
        //
        // `half_precision` is false: this family's operands are raw lanes, not F16 halves, and
        // the emitter must not put them through a float view [[TestAlu::IntSub16U]].
        //
        // >>> THIS IS THE MASK-WRITING SIBLING OF THE VTST `(1, 10)` ARM ABOVE, and the two
        // should be read together. That arm decodes the SAME operation with the same operand
        // shape - `GLOBAL[16]` against an SA register, EQ then NE - for a third title's lit
        // materials, and it reached `float_ty = false` independently, by observing that the
        // register number only looks like `SA[78]` under a float decode BECAUSE that decode
        // doubles. The corpus census now says the same thing from a third direction. Three
        // independent routes to "this family is not double-register" is what makes the operand
        // numbering settled rather than merely chosen.
        //
        // >>> WHAT WOULD REFUTE THIS ARM, named here rather than left for a reader to notice,
        // exactly as the VTST arm names its own: an instance whose src2 is a value wider than
        // 16 bits AND not the program's literal zero. The VTST arm rests on src2 being that
        // zero, where subtract, add and max all test the same predicate; this arm does NOT
        // need that, because the vendor's own header anchors the family's table numerically
        // (indices 14/15 are its 32-bit subtracts, added later on the vector core), which makes
        // index 10 the unsigned 16-bit subtract at table level. But if such an instance ever
        // appears and renders wrong, the op numbering is where to look first - and note that
        // the VTST arm models the same op at 32 bits, which is harmless in ITS {0,1}-against-
        // zero domain and would not be if that domain widened.
        (1, 10) => (TestAlu::IntSub16U, false, false),
        _ => {
            blocked = blocked.or(Some("0x78 VTSTMSK ALU family/op not modeled"));
            (TestAlu::Sub, prec == 0, true)
        }
    };
    // >>> WHAT THE MASK FORM WRITES, AND WHY ONLY THESE TWO COMBINATIONS ARE ALLOWED.
    //
    // The field is a FORMAT SELECTOR for the written value - a family of "all-ones of some
    // width" forms plus a numeric one - which is the vendor's own naming and refutes the
    // earlier reading that it merely chose a channel count. The two available readings agree
    // on the numbers for some combinations and DIVERGE for others, so only the combinations
    // where they coincide can be translated; a divergence is a shadow or a facing term that is
    // silently always-on or always-off.
    //
    //   * NUMERIC (2) with a FLOAT family: 1.0 / 0.0. The corpus's three words, and what the
    //     consumer there requires (the next instruction dots the mask against four bilinear
    //     coefficients, i.e. averages the comparisons).
    //   * PRECISION-MASK (1) with the UNSIGNED 16-BIT family: 0xFFFF / 0x0000. "A mask at the
    //     ALU precision" (vendor naming) and "all-ones at the type width" (the emulator rule)
    //     are DIFFERENT RULES that land on the SAME PAIR OF NUMBERS here. That is what makes
    //     this translatable without knowing which rule is the true one - the answer does not
    //     depend on the choice.
    //
    //   * 8-BIT MASK (0) with a FLOAT family: 1.0 / 0.0 again, and the FLOAT family's four
    //     channels. This is the pair the two readings were said to disagree on - "1.0 if the
    //     data type decides, 0xFF if the form's name does", four channels or one - and a
    //     football title's skinned vertex programs settle BOTH halves from their own consumers,
    //     which is evidence the fighting title's four words could not supply because nothing
    //     there reads the result in a way that separates them.
    //
    //     The instruction is `mask pa[6] <- (-sa[74] + i0) >= 0`, four channels written, and
    //     the program reads pa[6] back THREE times, all as FLOAT MULTIPLIERS and across TWO
    //     channels: `i0.xyz = sa[48].xyz * pa[6].x`, `o[6].xy = pa[6].y * sa[56].xy + i0.xy`,
    //     `o[8].x = pa[6].y * sa[58].x + i0.z`.
    //       - THE VALUE is numeric. A bit pattern `0xFF` read through a float view is `3.6e-43`,
    //         a denormal indistinguishable from zero, so under that reading all three terms
    //         vanish for every vertex, always - the program would be computing nothing.
    //       - THE CHANNEL COUNT is four, or at least not one: channel Y is read twice, and the
    //         one-channel reading writes only X, leaving Y whatever it held.
    //     So the FAMILY decides both, and the mask-type field selects a WIDTH that only means
    //     something where the written value is a bit pattern - which is the integer families.
    //
    // Still refused, because there the two rules give different numbers: the 8-bit-mask form
    // (0) with a 16- or 32-bit INTEGER type (0xFF against 0xFFFF/0xFFFFFFFF), the numeric form
    // (2) with an INTEGER family (all-ones against 1), and every signed integer type (one
    // reading writes maximum-positive and nothing corroborates it). Value 3 is named
    // "reserved", and the precision-mask form (1) with a FLOAT family has no consumer in any
    // corpus to read it off.
    let mask_ok = matches!(
        (mask_type, alu),
        (0 | 2, TestAlu::Add | TestAlu::Sub | TestAlu::Mul) | (1, TestAlu::IntSub16U)
    );
    if !mask_ok {
        blocked = blocked.or(Some(
            "0x78 VTSTMSK: this (mask type, ALU family) pair is one where the two readings of \
             what a mask writes DISAGREE - only numeric-with-float and precision-with-u16 are \
             established",
        ));
    }
    let cmp = match (bits(word, 43, 42), bits(word, 41, 40), bits(word, 39, 39)) {
        (0, 1, _) => TestCmp::Eq,
        (0, 2, _) => TestCmp::Ne,
        (1, 0, _) => TestCmp::Lt,
        (2, 0, _) => TestCmp::Gt,
        (1, 1, 0) => TestCmp::Le,
        (2, 1, 0) => TestCmp::Ge,
        (1, 2, 1) => TestCmp::Lt,
        (2, 2, 1) => TestCmp::Gt,
        _ => {
            blocked = blocked.or(Some("0x78 VTSTMSK sign/zero sub-test combination not modeled"));
            TestCmp::Ne
        }
    };

    let mut source = |bank_sel: u8, field_val: u32, ext: bool| -> Operand {
        if ext {
            if bank_sel & 3 == 2 {
                return Operand::plain(Bank::Immediate, (field_val & 0x7f) as u8, bank_sel);
            }
            match ext_source(bank_sel, field_val, false) {
                Ok(o) => return o,
                Err(why) => {
                    blocked = blocked.or(Some(why));
                    return Operand::plain(Bank::Temp, 0, bank_sel);
                }
            }
        }
        let (bank, index) = if float_ty {
            source_bank_index(bank_sel, field_val, 124, |v| (v as u8).wrapping_mul(2))
        } else {
            r7_source_bank_index(bank_sel, field_val)
        };
        Operand::plain(bank, index, bank_sel)
    };
    let mut s1 = source(bits(word, 31, 30) as u8, bits(word, 13, 7), bits(word, 49, 49) != 0);
    let mut s2 = source(bits(word, 29, 28) as u8, bits(word, 6, 0), bits(word, 48, 48) != 0);
    if bits(word, 46, 46) != 0 {
        s2.swizzle = [0; 4];
    }
    // >>> `test_flag_2` (BIT 50) IS `src1_neg`: the ALU sees `-src1`.
    //
    // This bit was refused wholesale ("what it feeds is not established") on the strength of
    // one clean-room pass that read it as a second, unspecified mask-generation flag. That
    // reading is superseded, and by the stronger of the two sources: a VENDOR hardware
    // bit-definition header for this shader core defines a "negate source 1" flag for the TEST
    // group as a mask on the word's HIGH 32-bit half whose set bit is bit 18 of that half -
    // i.e. bit 50 of the 64-bit word. That is the fact taken; the code below is derived from
    // it. It agrees with the independently-read emulator description, and with the structural
    // observation that the bit occupies precisely the VTST `src1_neg` slot while no other
    // field in the VTSTMSK layout moves relative to VTST.
    //
    // >>> AND IT IS RESTRICTED TO THE FLOAT FAMILIES, because that is the only place this
    // emitter can express a negation. A float VTSTMSK reaches the device through
    // `src_channel`, which applies `Operand::neg`; the UNSIGNED-16 form goes through
    // `raw_lane_expr`, which reads a whole lane as an integer bit pattern and has no negate.
    // Setting the flag on that path would DROP the negation silently - the exact failure this
    // decoder refuses - so a non-float VTSTMSK with the bit set stays blocked.
    if bits(word, 50, 50) != 0 {
        if float_ty {
            s1.neg = true;
        } else {
            blocked = blocked.or(Some(
                "0x78 VTSTMSK src1 negate (test_flag_2) on a non-float family: the raw-lane path this emitter uses for it cannot express a negation",
            ));
        }
    }

    // >>> THE 8-BIT-MASK FORM (type 0) OF THE FLOAT FAMILY: A DOUBLED DESTINATION, AND ITS FOUR
    // >>> ANSWERS PACKED AS BYTES OF ONE REGISTER.
    //
    // Every type-0 word in the corpus (48 in a football title's 17 skinning programs, 4 in a
    // fighting title's) is the float-to-int SATURATION guard `(-2^31 + index) >= 0` feeding a
    // byte-wise conditional move `[0x7fffffff, packed index, mask]`. Read with a DIRECT
    // destination every one of those masks was dead - written, then overwritten or never read.
    // Read DOUBLE-REGISTER scaled like the family's sources, each lands exactly on the LAST
    // operand of the VMOVCU8 after it (4-bone: pa[6] -> pa[12] four times; 2-bone: pa[7] ->
    // pa[14], pa[6] -> pa[12]; fighting: pa[4] -> pa[8], pa[7] -> pa[14]), each after the
    // previous value there was consumed. It writes ONE register: four float lanes at a doubled
    // pa[14] would destroy `blendIndices.xy` in pa[16..17] one block before bone 1 reads them.
    // The byte packing is the form's own name, and what a BYTE-wise consumer can read.
    //
    // The NUMERIC form (type 2) is untouched: all of its instances (shadow filters in three
    // titles) write an INTERNAL register and a DOT reads four float lanes straight back.
    // `VITARS_GXP_TSTMSK_DEST=raw` is the arm back to reading type 0 as type 2.
    let dest_sel = bits(word, 33, 32) as u8;
    let dest_field = bits(word, 27, 21);
    let byte_mask = float_ty
        && mask_type == 0
        && std::env::var("VITARS_GXP_TSTMSK_DEST").as_deref() != Ok("raw");
    let doubled = byte_mask;
    let dest_bi = match r7_dest_bank_index(dest_sel, dest_field) {
        Some((Bank::Internal, i)) => Some((Bank::Internal, i)),
        Some((b, _)) if doubled => {
            if dest_field >= 64 {
                blocked = blocked.or(Some(
                    "0x78 VTSTMSK float destination field >= 64: doubled, it is off the register file",
                ));
            }
            Some((b, reg_index(dest_field)))
        }
        other => other,
    };
    let dest = match dest_bi {
        Some((b, i)) => Some(Operand::plain(b, i, dest_sel)),
        None => {
            blocked = blocked.or(Some("0x78 VTSTMSK destination in index mode"));
            None
        }
    };

    Instr {
        op: Op::TestMask { alu, cmp, byte_mask },
        pred,
        dest,
        // >>> THE CHANNEL COUNT IS DERIVED FROM THE ALU FAMILY, NOT FROM THE MASK TYPE.
        //
        // The group carries no write-mask field, so the count comes from elsewhere, and the
        // reference is explicit about where: four channels for the FLOAT family (or a dot
        // product), ONE - channel x only - for every non-float family. That is also the only
        // reading that makes sense of each: the float form's consumer dots the mask against
        // four bilinear coefficients and needs four distinguishable comparisons, while the
        // integer form's operands are whole raw lanes with no per-channel content to compare,
        // so four channels would be four copies of one answer written over four registers the
        // instruction was never meant to touch.
        //
        // >>> EXCEPT THE 8-BIT-MASK FORM, whose four answers are the four BYTES of one register
        // (see `byte_mask` above) - one register written, lane x.
        write_mask: if float_ty && !byte_mask { [true; 4] } else { [true, false, false, false] },
        srcs: vec![s1, s2],
        half_precision,
        raw: word,
        group: 0x0f,
        blocked,
    }
}


mod alu;
mod groups;
mod operands;

pub use alu::*;
pub use groups::*;
use operands::*;

#[cfg(test)]
#[path = "tests.rs"]
mod unit_tests;
