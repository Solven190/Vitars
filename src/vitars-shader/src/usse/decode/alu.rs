use super::*;
use crate::ir::{
    Bank, CompareMethod, Instr, Op, Operand, Predicate,
};

/// Decode a groups-0x08/0x10 ALU instruction (mul/add/frc/dsx/dsy/min/max/dot) exactly.
pub(super) fn decode_grp_alu(word: u64, hi: u32, lo: u32, op1: u8) -> Instr {
    let high = G08_HIGH;
    let low = G08_LOW;
    let op = alu_op(field(lo, low, "opcode2"));
    let half_precision = op1 == 0x02;
    let predicate_raw = field(hi, high, "predicate");
    let mut blocked: Option<&'static str> = None;

    // Predication conditionally writes; defer predicated emit (block, keep classified).
    if matches!(ext_vec_predicate(predicate_raw), Predicate::Raw(_)) {
        blocked = blocked.or(Some("PN (per-instance) predicate depends on repeat state - not modeled"));
    }

    // Destination (op0): RSI2 bank + reg index*2. alt_opt0 selects an exotic mode.
    let op0_sel = field(hi, high, "opt0") as u8;
    let alt_opt0 = field(hi, high, "alt_opt0");
    let dest_bank = bank_rsi2(op0_sel);
    if alt_opt0 != 0 || dest_bank.is_none() {
        blocked = blocked.or(Some("dest operand in index/exotic mode"));
    }
    let (dest_bank, dest_index) = r6_dest_bank_index(op0_sel, field(lo, low, "op0"))
        .unwrap_or((Bank::Temp, reg_index(field(lo, low, "op0"))));
    let dest = Some(Operand::plain(dest_bank, dest_index, op0_sel));

    // Source 1 (op1): RS2 bank, reg*2, precise per-channel RSWZ3 swizzle, abs/neg mods; or
    // an inline constant when alt_opt1 selects constant mode.
    let op1_sel = field(lo, low, "opt1") as u8;
    let (abs1, neg1) = (field(hi, high, "abs_op1") != 0, field(hi, high, "neg_op1") != 0);
    let op1_swizzle = {
        let c0 = field(lo, low, "op1_swz_c0") as u8;
        let c1 = field(lo, low, "op1_swz_c1") as u8;
        let c2 = (((field(hi, high, "op1_swz_c2x")) << 1) | field(lo, low, "op1_swz_c20")) as u8;
        let c3 = (((field(hi, high, "op1_swz_c3x")) << 1) | field(hi, high, "op1_swz_c30")) as u8;
        [c0, c1, c2, c3]
    };
    let s1 = if field(hi, high, "alt_opt1") != 0 {
        match exotic_source(op1_sel, field(lo, low, "op1"), op1_swizzle, abs1, neg1) {
            Some(o) => o,
            None => {
                blocked = blocked.or(Some("op1 in index/immediate mode"));
                r6_plain_source(op1_sel, field(lo, low, "op1"))
            }
        }
    } else {
        let mut s1 = r6_plain_source(op1_sel, field(lo, low, "op1"));
        s1.swizzle = op1_swizzle;
        s1.abs = abs1;
        s1.neg = neg1;
        s1
    };

    // Source 2 (op2): RS2 bank, reg*2, RSWZ2 table swizzle, abs mod; or an inline constant
    // when alt_opt2 selects constant mode.
    let op2_sel = field(lo, low, "opt2") as u8;
    let abs2 = field(hi, high, "abs_op2") != 0;
    let s2 = if field(hi, high, "alt_opt2") != 0 {
        match exotic_source(
            op2_sel,
            field(lo, low, "op2"),
            rswz2_op2(field(hi, high, "swz_alt_op2"), field(hi, high, "op2_swz")),
            abs2,
            false,
        ) {
            Some(o) => o,
            None => {
                blocked = blocked.or(Some("op2 in index/immediate mode"));
                r6_plain_source(op2_sel, field(lo, low, "op2"))
            }
        }
    } else {
        let mut s2 = r6_plain_source(op2_sel, field(lo, low, "op2"));
        s2.swizzle = rswz2_op2(field(hi, high, "swz_alt_op2"), field(hi, high, "op2_swz"));
        s2.abs = abs2;
        s2
    };

    // Destination write mask - read from the encoding for EVERY operation in this group,
    // the in-group `dot` included. A scalar dot broadcast to all four destination channels
    // (what an earlier "dot has no masking" special case assumed) silently destroys whatever
    // the untouched channels held, and this title relies on those channels: its fragments keep
    // a per-vertex scale in channel 3 of the same register a dot writes, then read it back
    // several instructions later. The mask decodes to channel 0 alone on every in-group dot in
    // the corpus, which the def-use chain independently confirms - each one is immediately
    // followed by an `rsq`/`min` reading channel 0 and nothing ever reads the other three.
    let write_mask = mask_table_08(
        field(hi, high, "swz_mask3"),
        field(hi, high, "swz_mask2"),
        field(hi, high, "swz_mask1"),
        field(hi, high, "swz_en"),
    );

    Instr {
        op,
        pred: ext_vec_predicate(predicate_raw),
        dest,
        write_mask,
        srcs: vec![s1, s2],
        half_precision,
        raw: word,
        group: op1,
        blocked,
    }
}

/// Parse a short swizzle string ("xy", "xyzw", "yzxw") into the [`Operand::swizzle`]
/// lane-selector encoding, padding unused channels with 0. Only lane chars occur in the
/// mad RSWZ2 tables (no constants).
pub(super) fn swz_str(s: &str) -> [u8; 4] {
    let mut out = [0u8; 4];
    for (i, ch) in s.chars().take(4).enumerate() {
        out[i] = match ch {
            'x' => 0,
            'y' => 1,
            'z' => 2,
            _ => 3, // 'w'
        };
    }
    out
}

/// The RSWZ2 swizzle for a mad-group source operand, from the henkaku per-operand tables
/// indexed by (swz_alt << 2 | op_swz). `which` is 1/2/3 for op1/op2/op3 (each has its own
/// table).
///
/// ONE TABLE FOR BOTH WIDTHS. The henkaku f32 tables are TWO lanes wide, and every one of
/// their 24 entries is exactly the first two lanes of the f16 entry at the same index. But a
/// 32-bit mad can write a THIRD lane (`mask_table_mad`), and the two-lane tables say nothing
/// about what it reads - padding it with `x` made lane 2 read lane 0's selector. The f16
/// pattern's third lane is what the programs compute:
/// * An action title's foliage wind (vprog 6a583bbed9fe6ea1 #22, `0x00a22b807f03c119`) is
///   `frc(p + 0.5) * 2 - 1` over xyz - op1 entry 4 must read `z` and op3 entry 1 (`yy`, the
///   -1 in SA51) must read `y`. Padded, z became `2 * frc.x + 3` and the leaves flew off the
///   plant as giant flat shards.
/// * A fighting title's decal skinning (vert_86119530 #64/#65) computes `I4.xy = pa13 * sa0.xy + sa12.xy`
///   and then the lane-2-only tail `I4.z = pa12.[yy] * sa2 + sa14` - `pa13` again under the
///   f16 pattern, the unrelated `pa12` under the padding.
/// `f32_mads_that_write_lane_2` (tests/corpus.rs) lists every instruction this reaches.
pub(super) fn rswz2_mad(which: u8, _half: bool, swz_alt: u32, op_swz: u32) -> [u8; 4] {
    let idx = (((swz_alt & 1) << 2) | (op_swz & 3)) as usize;
    let table: [[&str; 8]; 3] = [
        ["xxxx", "yyyy", "zzzz", "wwww", "xyzw", "yzxw", "xyww", "zwxy"], // op1
        ["xxxx", "yyyy", "zzzz", "wwww", "xyzw", "xyyz", "yyww", "wyzw"], // op2
        ["xxxx", "yyyy", "zzzz", "wwww", "xyzw", "xzww", "xxyz", "xyzz"], // op3
    ];
    let row = (which as usize).saturating_sub(1).min(2);
    swz_str(table[row][idx])
}

/// [`rswz2_mad`] for the ASSEMBLER, which searches this table for the field values producing a
/// requested swizzle rather than keeping a second copy of it. Exposing the decoder's own
/// function is what makes a drift between the two directions impossible.
pub(crate) fn rswz2_mad_for(which: u8, half: bool, swz_alt: u32, op_swz: u32) -> [u8; 4] {
    rswz2_mad(which, half, swz_alt, op_swz)
}

/// [`rswz2_op2`] for the assembler; see [`rswz2_mad_for`].
pub(crate) fn rswz2_op2_for(swz_alt: u32, op_swz: u32) -> [u8; 4] {
    rswz2_op2(swz_alt, op_swz)
}

/// [`rswz2_dot_op2`] for the assembler; see [`rswz2_mad_for`].
///
/// The DOT's operand-2 table is the only one in the decoder that depends on a field OUTSIDE
/// the swizzle - `c3_en` selects between a three-channel and a four-channel table - so an
/// assembler searching it has to search the right one, and asking this rather than restating
/// it is what makes that impossible to get wrong in only one direction.
pub(crate) fn rswz2_dot_op2_for(c3_en: bool, swz_alt_op2: u32, op2_swz: u32) -> [u8; 4] {
    rswz2_dot_op2(c3_en, swz_alt_op2, op2_swz)
}

/// [`mask_table_08`] for the assembler; see [`rswz2_mad_for`].
pub(crate) fn mask_table_08_for(m3: u32, m2: u32, m1: u32, en: u32) -> [bool; 4] {
    mask_table_08(m3, m2, m1, en)
}

/// [`mask_table_mad`] for the assembler; see [`rswz2_mad_for`]. The three bits are ONE per-lane
/// bitmask, which is why a 32-bit mad cannot write channel 3 at all and the assembler refuses
/// to be asked for it.
pub(crate) fn mask_table_mad_for(half: bool, m16: u32, m32: u32, en: u32) -> [bool; 4] {
    mask_table_mad(half, m16, m32, en)
}

/// The mad-group destination write mask: a BITMASK over the destination's REGISTER LANES.
///
/// The henkaku tables for this group are given as two truth tables - one for 32-bit mode over
/// `(swz_mask32, swz_en)` and two channels, one for 16-bit mode over `(swz_mask16, swz_en)` and
/// four - and reading them as tables leaves the THIRD control bit unused in each mode. They are
/// not two tables. Every row of both is what a plain per-lane bitmask produces:
/// `swz_en` selects lane 0, and the mode's own mask bit selects lane 1. In 16-bit mode a LANE is
/// a register holding two f16 channels, which is why its rows come in pairs (`x,x,1,1`).
///
/// So in 32-bit mode the bit the 32-bit table never mentions - `swz_mask16` - selects lane 2.
/// Every documented row is reproduced EXACTLY by this function; the only behaviour that changes
/// is the combination the tables do not cover.
///
/// AND THAT COMBINATION IS REAL AND ITS OLD READING WAS IMPOSSIBLE. `instructions_whose_
/// write_mask_is_empty` censuses every corpus on disk: the ONLY instruction anywhere that
/// decodes to an empty destination mask is exactly `df=0 m16=1 m32=0 en=0` - 45 in a baseball title, 5 in
/// a racer, 1 in a fighting title, 0 in seven other titles - and a shipped compiler does not emit an
/// instruction that writes nothing. Under the bitmask it writes lane 2, which is the third
/// component of a vec3, and that is what those instructions are: the tail of a skinning
/// accumulate whose first two lanes are the MAD before it.
///
/// MEASURED: with lane 2 lost, one title's characters render as a FAN OF STREAKS - the z of
/// every blended position reads the previous bone's stale accumulator. Offline skinning from the
/// same capsule gives a compact standing figure, so the guest's data was never the problem.
/// `VITARS_GXP_MAD_MASK16=0` is the arm back to the two-table reading.
pub(super) fn mask_table_mad(half: bool, swz_mask16: u32, swz_mask32: u32, swz_en: u32) -> [bool; 4] {
    let lane0 = swz_en & 1 != 0;
    if half {
        // A lane is a REGISTER, and a register holds two f16 channels.
        //
        // EITHER MASK BIT ENABLES THE SECOND REGISTER. Measured over a 108-program corpus:
        // f16 mads into a primary-attribute register that write four channels set `swz_mask16`
        // (20 of 20), while the eight into an INTERNAL register that set `swz_mask32` alone are
        // all normal-map unpacks (`n = tex.wyzw * 2 - 1`) whose very next instructions read
        // lane z. Reading `swz_mask16` alone left that lane holding whatever the register had
        // before (a squared diffuse colour), which bent the normal through the surface and
        // painted dark streaks over every player's kit and skin.
        let lane1 = (swz_mask16 | swz_mask32) & 1 != 0;
        [lane0, lane0, lane1, lane1]
    } else {
        let lane1 = swz_mask32 & 1 != 0;
        let lane2 = swz_mask16 & 1 != 0 && mad_mask16_lane2();
        [lane0, lane1, lane2, false]
    }
}

/// [`mask_table_mad`] with the group's FOURTH mask bit: `unk0`, the bit beside `swz_mask16`,
/// selects lane 3 of a 32-bit mad - the four bits are one per-lane mask, high lane first.
///
/// MEASURED: in a 1,063-mad corpus over eleven titles `unk0` is set on exactly ONE instruction,
/// and it is the one whose other three bits are all clear - a depth-of-field composite's
/// `i0.w = depth * mul + add`, packed by the next instruction as `i0.xyzw`. Read without the bit
/// it wrote nothing and that pass was refused for reading an unwritten lane.
pub(super) fn mask_table_mad_lane3(half: bool, unk0: u32, swz_mask16: u32, swz_mask32: u32, swz_en: u32) -> [bool; 4] {
    let mut m = mask_table_mad(half, swz_mask16, swz_mask32, swz_en);
    if !half && unk0 & 1 != 0 {
        m[3] = true;
    }
    m
}

/// Does `swz_mask16` select destination lane 2 in a 32-bit mad
/// (`VITARS_GXP_MAD_MASK16=0` turns it off)?
///
/// An A/B ARM rather than a mode, so both readings are reachable from ONE build - the arms must
/// differ in one thing or the comparison is between two binaries
/// ([[vitars-browser-ab-needs-a-negative-control]]).
pub(super) fn mad_mask16_lane2() -> bool {
    std::env::var("VITARS_GXP_MAD_MASK16").as_deref() != Ok("0")
}

/// Decode a group-0x00 `mad` (multiply-add) instruction: `op0 = op1 * op2 + op3`.
pub(super) fn decode_grp_mad(word: u64, hi: u32, lo: u32) -> Instr {
    let high = G00_HIGH;
    let low = G00_LOW;
    let half_precision = field(hi, high, "data_format") != 0;
    let predicate_raw = field(hi, high, "predicate"); // 2-bit ShortPredicate in this group
    let mut blocked: Option<&'static str> = None;
    // Every 2-bit ShortPredicate encoding resolves, so this group never blocks on predication.

    // Destination op0: RSI2 bank + reg*2; alt_opt0 selects an exotic mode.
    let op0_sel = field(hi, high, "opt0") as u8;
    let dest_bank = bank_rsi2(op0_sel);
    if field(hi, high, "alt_opt0") != 0 || dest_bank.is_none() {
        blocked = blocked.or(Some("dest operand in index/exotic mode"));
    }
    let (dest_bank, dest_index) = r6_dest_bank_index(op0_sel, field(lo, low, "op0"))
        .unwrap_or((Bank::Temp, reg_index(field(lo, low, "op0"))));
    let dest = Some(Operand::plain(dest_bank, dest_index, op0_sel));

    // op1: 1-bit bank (opt1: 0=r, 1=pa), RSWZ2 swizzle, abs (no negate for op1 in mad).
    let op1_pa = field(hi, high, "opt1") != 0;
    let mut s1 = r6_plain_source(if op1_pa { 2 } else { 0 }, field(lo, low, "op1"));
    s1.swizzle = rswz2_mad(1, half_precision, field(hi, high, "swz_alt_op1"), field(lo, low, "op1_swz"));
    s1.abs = field(hi, high, "abs_op1") != 0;

    // op2 / op3: RS2 bank + reg*2, RSWZ2 swizzle, abs+neg; or an inline constant when
    // alt_opt selects constant mode (index/immediate modes block).
    let op2_sel = field(lo, low, "opt2") as u8;
    let (abs2, neg2) = (field(hi, high, "abs_op2") != 0, field(hi, high, "neg_op2") != 0);
    let s2 = if field(hi, high, "alt_opt2") != 0 {
        match exotic_source(
            op2_sel,
            field(lo, low, "op2"),
            rswz2_mad(2, half_precision, field(hi, high, "swz_alt_op2"), field(lo, low, "op2_swz")),
            abs2,
            neg2,
        ) {
            Some(o) => o,
            None => {
                blocked = blocked.or(Some("op2 in index/immediate mode"));
                r6_plain_source(op2_sel, field(lo, low, "op2"))
            }
        }
    } else {
        let mut s2 = r6_plain_source(op2_sel, field(lo, low, "op2"));
        s2.swizzle = rswz2_mad(2, half_precision, field(hi, high, "swz_alt_op2"), field(lo, low, "op2_swz"));
        s2.abs = abs2;
        s2.neg = neg2;
        s2
    };

    let op3_sel = field(lo, low, "opt3") as u8;
    let (abs3, neg3) = (field(hi, high, "abs_op3") != 0, field(hi, high, "neg_op3") != 0);
    let s3 = if field(hi, high, "alt_opt3") != 0 {
        match exotic_source(
            op3_sel,
            field(lo, low, "op3"),
            rswz2_mad(3, half_precision, field(hi, high, "swz_alt_op3"), field(hi, high, "op3_swz")),
            abs3,
            neg3,
        ) {
            Some(o) => o,
            None => {
                blocked = blocked.or(Some("op3 in index/immediate mode"));
                r6_plain_source(op3_sel, field(lo, low, "op3"))
            }
        }
    } else {
        let mut s3 = r6_plain_source(op3_sel, field(lo, low, "op3"));
        s3.swizzle = rswz2_mad(3, half_precision, field(hi, high, "swz_alt_op3"), field(hi, high, "op3_swz"));
        s3.abs = abs3;
        s3.neg = neg3;
        s3
    };

    let write_mask = mask_table_mad_lane3(
        half_precision,
        field(hi, high, "unk0"),
        field(hi, high, "swz_mask16"),
        field(hi, high, "swz_mask32"),
        field(hi, high, "swz_en"),
    );

    Instr {
        op: Op::Mad,
        pred: short_predicate(predicate_raw),
        dest,
        write_mask,
        srcs: vec![s1, s2, s3],
        half_precision,
        raw: word,
        group: 0x00,
        blocked,
    }
}

/// Parse a swizzle string that may contain constant selectors ('0','1') as well as lane
/// chars into the [`Operand::swizzle`] encoding: x/y/z/w -> 0/1/2/3, '0' -> 4, '1' -> 5.
/// Unused channels pad with 0 (never read past the operand's component count).
pub(super) fn swz_str_const(s: &str) -> [u8; 4] {
    let mut out = [0u8; 4];
    for (i, ch) in s.chars().take(4).enumerate() {
        out[i] = match ch {
            'x' => 0,
            'y' => 1,
            'z' => 2,
            'w' => 3,
            '0' => 4,
            '1' => 5,
            _ => 0,
        };
    }
    out
}

/// The operand-2 swizzle for the 0x18 dot.f32 group, from the henkaku "Swizzles - operand
/// 2" tables indexed by (swz_alt_op2 << 2 | op2_swz). dot.f32 has a 3-channel and a
/// 4-channel table selected by `c3_en` (channel-3 enable). Constant '1' -> selector 5.
pub(super) fn rswz2_dot_op2(c3_en: bool, swz_alt_op2: u32, op2_swz: u32) -> [u8; 4] {
    // 3-channel table (c3_en = 0).
    const T3: [&str; 16] = [
        "xxx", "yyy", "zzz", "www", "xyz", "yzw", "xxy", "xyx",
        "yyx", "yyz", "zxy", "xzy", "yzx", "zyx", "zzy", "xy1",
    ];
    // 4-channel table (c3_en = 1).
    const T4: [&str; 16] = [
        "xxxx", "yyyy", "zzzz", "wwww", "xyzw", "yzww", "xyzz", "xxyz",
        "xyxy", "xywz", "zxyw", "zwzw", "yzxz", "xxyy", "xzww", "xyz1",
    ];
    let idx = (((swz_alt_op2 & 3) << 2) | (op2_swz & 3)) as usize;
    swz_str_const(if c3_en { T4[idx] } else { T3[idx] })
}

/// A group-0x20 three-channel swizzle table entry, as a selector triple (`h` = 0.5).
pub(super) fn grp20_swz3(s: &str) -> [u8; 4] {
    let mut out = [0u8; 4];
    for (i, ch) in s.chars().take(3).enumerate() {
        out[i] = match ch {
            'x' => 0,
            'y' => 1,
            'z' => 2,
            'w' => 3,
            '0' => 4,
            '1' => 5,
            '2' => 6,
            _ => 7, // 'h' = 0.5
        };
    }
    // The destination is `.xyz` only; channel w is never written, so its selector is unread.
    out[3] = out[2];
    out
}

/// A FOUR-lane swizzle string (group 0x28) as selectors, the constants encoded as in
/// [`grp20_swz3`].
pub(super) fn grp20_swz4(s: &str) -> [u8; 4] {
    let mut out = [0u8; 4];
    for (i, ch) in s.chars().take(4).enumerate() {
        out[i] = match ch {
            'x' => 0,
            'y' => 1,
            'z' => 2,
            'w' => 3,
            '0' => 4,
            '1' => 5,
            '2' => 6,
            _ => 7, // 'h' = 0.5
        };
    }
    out
}

/// Group 0x28's (four-lane) swizzle tables, from the clean-room four-lane swizzle spec: the
/// 16-entry STANDARD table (`opN` and `op1i`, and `op2i` with its extended bit clear) followed
/// by the 16-entry EXTENDED one (`op2i` with bit 52 set; `opN` when the primary op has fewer
/// than two sources and bit 15 is set). CALIBRATED on a shipped word, `0x2ce430d6d0d11388`,
/// whose `op2i` index 5 with bit 52 set decodes as extended entry 5, `wzwz`. Conformance: `conf_a_four_lane_word_reads_its_extended_swizzle_table` (the old decoder refused that word).
pub(super) const GRP28_SWZ32: [&str; 32] = [
    "xxxx", "yyyy", "zzzz", "wwww", "xyzw", "yzww", "xyzz", "xxyz", "xyxy", "xywz", "zxyw", "zwzw",
    "0000", "hhhh", "1111", "2222", "yzxw", "zwxy", "xzwy", "yyww", "wyzw", "wzwz", "xyzx", "zzww",
    "xwzx", "yyyx", "yyyz", "zwzw", "yzxz", "xxyy", "xzww", "xyz1",
];

// Group 0x20's vector swizzle for `opN` and `op1i` (henkaku, FACT), indexed by
// `swz_alt << 2 | swz`. The constant rows are splats.

/// Group 0x20's vector swizzle for `op2i` (henkaku, FACT), indexed by
/// `swz_alt_op2i_2 << 4 | swz_alt_op2i_x << 2 | op2i_swz`.
pub(super) const GRP20_SWZ32: [&str; 32] = [
    "xxx", "yyy", "zzz", "www", "xyz", "yzw", "xxy", "xyx", "yyx", "yyz", "zxy", "xzy", "000", "hhh",
    "111", "222", "xyy", "yxy", "xxz", "yxx", "xy0", "x10", "xzy", "yzx", "zyx", "zzy", "xy1", "hhh",
    "hhh", "hhh", "hhh", "hhh",
];

/// The SCALAR forms' (exp/log/rsq/rcp) component select for `opN` and `op1i` (henkaku, FACT):
/// the one lane the function reads, indexed like the first 16 entries of [`GRP20_SWZ32`].
pub(super) const GRP20_SCALAR16: [u8; 16] = [0, 1, 2, 3, 0, 1, 0, 0, 1, 1, 2, 0, 0, 3, 1, 2];

/// The scalar forms' component select for `op2i`, indexed like [`GRP20_SWZ32`].
pub(super) const GRP20_SCALAR32: [u8; 32] = [
    0, 1, 2, 3, 0, 1, 0, 0, 1, 1, 2, 0, 0, 3, 1, 2, 0, 1, 0, 1, 0, 0, 0, 1, 2, 2, 0, 3, 3, 3, 3, 3,
];

/// One of the fourteen operations a group-0x20/0x28 word can carry in either of its two issue
/// slots (see [`decode_grp_20_pair`]), indexed `extension_bit * 8 + 3-bit opcode`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum G20Op {
    VMad,
    VDot,
    /// A vector dotted with itself (sum of squares).
    SelfDot,
    VMul,
    VAdd,
    VMov,
    Rsq,
    Rcp,
    SMad,
    SAdd,
    SMul,
    /// `a - floor(b)`.
    SubFlr,
    Exp,
    Log,
}

impl G20Op {
    pub(super) fn from_index(i: u32) -> Option<Self> {
        use G20Op::*;
        [VMad, VDot, SelfDot, VMul, VAdd, VMov, Rsq, Rcp, SMad, SAdd, SMul, SubFlr, Exp, Log]
            .get(i as usize)
            .copied()
    }
    pub(super) fn sources(self) -> usize {
        use G20Op::*;
        match self {
            VMad | SMad => 3,
            VDot | VMul | VAdd | SAdd | SMul | SubFlr => 2,
            SelfDot | VMov | Rsq | Rcp | Exp | Log => 1,
        }
    }
    /// Reads its sources as vectors (and so reads the register operand DOUBLED).
    pub(super) fn vector_load(self) -> bool {
        use G20Op::*;
        matches!(self, VMad | VDot | SelfDot | VMul | VAdd | VMov)
    }
    /// Stores a vector (and so writes a register destination DOUBLED, two lanes / four halves).
    pub(super) fn vector_store(self) -> bool {
        use G20Op::*;
        matches!(self, VMad | VMul | VAdd | VMov)
    }
}

/// Decode a group-0x20 (three-lane) or group-0x28 (four-lane) word into the one or two IR
/// instructions it issues, in an order that gives each the operand values from BEFORE the word
/// (see "Ordering" below).
///
/// # THE WORD IS DUAL-ISSUE (clean-room facts, `docs-re/usse-spec-grp20-exp-forms.md`)
/// Every word carries a PRIMARY operation (`op_sel2` (54, three-lane only) * 8 + `opcode2`
/// (46:44)) and a SECONDARY one (`gr_sel` (43) * 8 + `opcode3` (20:18)), from one table of
/// fourteen: vector mad, dot, self-dot, mul, add, mov, then scalar rsq, rcp, mad, add, mul,
/// subflr, exp, log. `op_sel1` (42) decides which of the two writes the REGISTER destination
/// (bank 33:32, number 27:21 - `1` = the primary); the other writes internal register
/// `i<29:28>` under the mask 9:7 (plus 54 = w in the four-lane group). The henkaku page's
/// forms name only the primary and document only its operands, which is why its "EXP"/"RR"
/// cells looked undocumented and why the fields it calls unused held register numbers.
///
/// A register number is DOUBLED only for an operation that stores (destination) or loads
/// (the register source) a VECTOR; a scalar operation's register is the field itself. The
/// register destination writes a fixed lane count: a vector store two f32 lanes / four f16
/// halves, a scalar store one f32 lane / two f16 halves (one register). A temp-bank code
/// 124..127 names `i0..i3` instead, written three (four) lanes wide.
///
/// MEASURED, each against the program's own arithmetic in a fighting title's corpus (no other
/// captured title uses these groups at all):
/// * `vert_846501d0`: `log i0.x <- x`, then this word's primary `mul i0.x <- sa73.y * i0.x`,
///   then `exp`: a pow whose exponent the UNDOUBLED `sa73.y` names - the high half of the
///   register the secondary program loads from uniform offset 312, `gSpecularColor.w`, the
///   specular power. Read doubled it is `sa146`, past the last register the program loads.
/// * `frag_846ee450`: the secondary `mov pa16 <- pa2.xyz` fills the vector a later mul reads
///   whole, where the primary alone left its y/z lanes unwritten.
/// * the cell once read as "an rsq that is really a self-dot" is a primary rsq into a register
///   plus a SECONDARY self-dot into `i<29:28>` - the dot the following rsq/normalize reads.
/// * group 0x28's register moves/mads: the destination is next read as a whole f16 vector.
///
/// # Operands
/// `U` = the register operand (bank 31:30, number 6:0, swizzle 51:48, negate 47; when the
/// primary has fewer than two sources, 15 selects the extended swizzle table and 14 is abs);
/// `I0` = `i<11:10>` swizzle 41:38; `I1` = `i<13:12>` swizzle 52,37:34, negate 58; `I2` =
/// `i<15:14>` with the identity swizzle when the primary has two or more sources, else a fixed
/// `i2`. `nsel` (17:16) places them, per the primary's and the secondary's source counts.
///
/// # Ordering
/// Both operations read the register values from before the word. They are emitted one after
/// the other, so the one whose destination the other reads goes SECOND; a word whose two
/// operations each read the other's destination has no such order and blocks.
pub(super) fn decode_grp_20_pair(word: u64, four_lane: bool) -> Vec<Instr> {
    let mut blocked: Option<&'static str> = None;
    let group = if four_lane { 0x28 } else { 0x20 };
    let half = bits(word, 53, 53) != 0;
    let blocked_instr = |why: &'static str| Instr {
        op: Op::Todo("grp20 dual-issue word"),
        pred: Predicate::Always,
        dest: None,
        write_mask: [false; 4],
        srcs: Vec::new(),
        half_precision: half,
        raw: word,
        group,
        blocked: Some(why),
    };
    let p_index = if four_lane { 0 } else { bits(word, 54, 54) * 8 } + bits(word, 46, 44);
    let s_index = bits(word, 43, 43) * 8 + bits(word, 20, 18);
    let (Some(prim), Some(sec)) = (G20Op::from_index(p_index), G20Op::from_index(s_index)) else {
        return vec![blocked_instr("group 0x20 word naming an invalid operation slot (14/15)")];
    };
    if s_index == 0 {
        return vec![blocked_instr("group 0x20 word with the invalid secondary operation 0")];
    }
    if bits(word, 57, 56) != 0 {
        blocked = Some("group 0x20 predicate: this group's table is not established");
    }
    let prim_writes_reg = bits(word, 42, 42) == 1;
    let (pn, sn) = (prim.sources(), sec.sources());
    let nsel = bits(word, 17, 16);

    // The register destination, for whichever operation owns it.
    let reg_owner = if prim_writes_reg { prim } else { sec };
    let dst_field = bits(word, 27, 21);
    let dst_bank = bits(word, 33, 32) as u8;
    let (reg_dest, reg_dest_internal) = match bank_rsi2(dst_bank) {
        None => {
            blocked = blocked.or(Some("group 0x20 register destination in indexed mode"));
            (Operand::plain(Bank::Temp, 0, 0), false)
        }
        Some(Bank::Temp) if (124..=127).contains(&dst_field) => {
            (Operand::plain(Bank::Internal, internal_base(dst_field - 124), dst_bank), true)
        }
        Some(b) => {
            let index = if reg_owner.vector_store() { reg_index(dst_field) } else { dst_field as u8 };
            (Operand::plain(b, index, dst_bank), false)
        }
    };
    let reg_mask = if reg_dest_internal {
        [true, true, true, four_lane]
    } else {
        match (reg_owner.vector_store(), half) {
            (true, false) => [true, true, false, false],
            (true, true) => [true; 4],
            (false, false) => [true, false, false, false],
            (false, true) => [true, true, false, false],
        }
    };
    let mut int_mask = match bits(word, 9, 7) {
        0b000 => [false, false, false, false],
        0b001 => [true, false, false, false],
        0b010 => [false, true, false, false],
        0b011 => [true, true, false, false],
        0b100 => [false, false, true, false],
        0b101 => [true, false, true, false],
        0b110 => [false, true, true, false],
        _ => [true, true, true, false],
    };
    if four_lane {
        int_mask[3] = bits(word, 54, 54) != 0;
    }
    let int_dest = Operand::plain(Bank::Internal, internal_base(bits(word, 29, 28)), 0);

    // Operand builders. A source's lanes depend on the operation that reads it: a scalar
    // operation reads one lane (the scalar tables), a vector operation the three- (four-) lane
    // table - cut to the lanes its REGISTER destination has when it stores a vector there.
    #[derive(Clone, Copy, PartialEq)]
    enum Slot {
        U,
        I0,
        I1,
        I2,
    }
    let u_ext = pn < 2 && bits(word, 15, 15) != 0;
    let u_abs = pn < 2 && bits(word, 14, 14) != 0;
    let k_u = ((bits(word, 51, 50) << 2) | bits(word, 49, 48)) as usize;
    let k_1 = ((bits(word, 41, 40) << 2) | bits(word, 39, 38)) as usize;
    let k_2 = ((bits(word, 52, 52) << 4) | (bits(word, 37, 36) << 2) | bits(word, 35, 34)) as usize;
    if u_ext && k_u > 10 {
        blocked = blocked.or(Some("group 0x20 extended register swizzle beyond the established entries"));
    }
    // `k` indexes the 32-entry table of the width in force (the three-lane one's first 16 are
    // the `opN`/`op1i` table, and so are the four-lane one's).
    let lanes = |k: usize, op: G20Op, writes_reg: bool| -> [u8; 4] {
        let mut sw = if four_lane { grp20_swz4(GRP28_SWZ32[k]) } else { grp20_swz3(GRP20_SWZ32[k]) };
        if writes_reg && !reg_dest_internal && op.vector_store() {
            if half {
                // The three-lane table's fourth half repeats x; the four-lane table has its own w.
                if !four_lane {
                    sw[3] = 0;
                }
            } else {
                sw[2] = sw[1];
                sw[3] = sw[1];
            }
        }
        sw
    };
    let splat = |c: u8| [c, c, c, c];
    let operand = |slot: Slot, op: G20Op, writes_reg: bool| -> Operand {
        let scalar = !op.vector_load();
        match slot {
            Slot::U => {
                let field = bits(word, 6, 0);
                let bank_sel = bits(word, 31, 30) as u8;
                let (b, i) = if op.vector_load() {
                    r7_double_source_bank_index(bank_sel, field)
                } else {
                    source_bank_index(bank_sel, field, 124, |f| f as u8)
                };
                let mut o = Operand::plain(b, i, bank_sel);
                let k = (if u_ext { 16 + k_u } else { k_u }).min(31);
                o.swizzle = if scalar { splat(GRP20_SCALAR32[k]) } else { lanes(k, op, writes_reg) };
                o.neg = bits(word, 47, 47) != 0;
                o.abs = u_abs;
                o
            }
            Slot::I0 => {
                let mut o = Operand::plain(Bank::Internal, internal_base(bits(word, 11, 10)), 0);
                o.swizzle = if scalar { splat(GRP20_SCALAR16[k_1]) } else { lanes(k_1, op, writes_reg) };
                o
            }
            Slot::I1 => {
                let mut o = Operand::plain(Bank::Internal, internal_base(bits(word, 13, 12)), 0);
                o.swizzle = if scalar { splat(GRP20_SCALAR32[k_2]) } else { lanes(k_2, op, writes_reg) };
                o.neg = bits(word, 58, 58) != 0;
                o
            }
            Slot::I2 => {
                let n = if pn >= 2 { bits(word, 15, 14) } else { 2 };
                let mut o = Operand::plain(Bank::Internal, internal_base(n), 0);
                // No swizzle field: identity, entry 4 of either width's table.
                o.swizzle = if scalar { splat(0) } else { lanes(4, op, writes_reg) };
                o
            }
        }
    };
    use Slot::*;
    let prim_slots: Option<Vec<Slot>> = match (pn, nsel) {
        (1, 0) => Some(vec![U]),
        (1, 1) => Some(vec![I0]),
        (1, 2) => Some(vec![I1]),
        (1, _) => Some(vec![I2]),
        (2, 0) => Some(vec![U, I1]),
        (2, 1) => Some(vec![I0, U]),
        (2, 2) => Some(vec![I0, I1]),
        (3, 0) => Some(vec![U, I1, I2]),
        (3, 1) => Some(vec![I0, U, I2]),
        (3, 2) => Some(vec![I0, I1, U]),
        (3, _) => Some(vec![I0, I1, I2]),
        _ => None,
    };
    let sec_slots: Option<Vec<Slot>> = match (pn, sn, nsel) {
        (1, 1, 0) => Some(vec![I0]),
        (1, 1, _) => Some(vec![U]),
        (1, 2, 0) => Some(vec![I0, I1]),
        (1, 2, 1) => Some(vec![U, I1]),
        (1, 2, 2) => Some(vec![I0, U]),
        (1, 2, _) => Some(vec![I1, U]),
        (1, 3, 0) => Some(vec![I0, I1, I2]),
        (1, 3, 1) => Some(vec![U, I1, I2]),
        (1, 3, 2) => Some(vec![I0, U, I2]),
        (1, 3, _) => Some(vec![I0, U, I1]),
        (2, 1, 0) => Some(vec![I0]),
        (2, 1, 1) => Some(vec![I1]),
        (2, 1, 2) => Some(vec![U]),
        (2, 2, 0) => Some(vec![I0, I2]),
        (2, 2, 1) => Some(vec![I1, I2]),
        (2, 2, 2) => Some(vec![I2, U]),
        (3, 1, 0) => Some(vec![I0]),
        (3, 1, 1) => Some(vec![I1]),
        (3, 1, 2) => Some(vec![I2]),
        (3, 1, _) => Some(vec![U]),
        _ => None,
    };
    let (Some(prim_slots), Some(sec_slots)) = (prim_slots, sec_slots) else {
        return vec![blocked_instr("group 0x20 source arrangement invalid for this pair of operations")];
    };
    if four_lane {
        // The four-lane VECTOR tables are established (`GRP28_SWZ32`); what a SCALAR operation
        // reads from an entry beyond the splats and identity is not - the spec gives no
        // four-lane scalar table - so a scalar read of one still blocks.
        let scalar_reads = |slots: &[Slot], op: G20Op| -> Vec<Slot> {
            if op.vector_load() { Vec::new() } else { slots.to_vec() }
        };
        let all: Vec<Slot> =
            scalar_reads(&prim_slots, prim).into_iter().chain(scalar_reads(&sec_slots, sec)).collect();
        if (all.contains(&U) && (k_u > 4 || u_ext)) || (all.contains(&I0) && k_1 > 4) || (all.contains(&I1) && k_2 > 4) {
            blocked = blocked.or(Some(
                "group 0x28 SCALAR read of a swizzle entry beyond the splats and identity, which is not established for four lanes",
            ));
        }
    }
    let components = if four_lane { 4 } else { 3 };
    let build = |op: G20Op, slots: &[Slot], writes_reg: bool| -> Instr {
        let mut srcs: Vec<Operand> = slots.iter().map(|&s| operand(s, op, writes_reg)).collect();
        let ir_op = match op {
            G20Op::VMad | G20Op::SMad => Op::Mad,
            G20Op::VDot => Op::Dot { components },
            G20Op::SelfDot => {
                srcs.push(srcs[0]);
                Op::Dot { components }
            }
            G20Op::VMul | G20Op::SMul => Op::Mul,
            G20Op::VAdd | G20Op::SAdd => Op::Add,
            G20Op::VMov => Op::Mov,
            G20Op::Rsq => Op::Rsq,
            G20Op::Rcp => Op::Rcp,
            G20Op::Exp => Op::Exp,
            G20Op::Log => Op::Log,
            G20Op::SubFlr => Op::SubFlr,
        };
        Instr {
            op: ir_op,
            pred: Predicate::Always,
            dest: Some(if writes_reg { reg_dest } else { int_dest }),
            write_mask: if writes_reg { reg_mask } else { int_mask },
            srcs,
            half_precision: half,
            raw: word,
            group,
            blocked,
        }
    };
    let a = build(prim, &prim_slots, prim_writes_reg);
    let b = build(sec, &sec_slots, !prim_writes_reg);
    // An operation that writes NOTHING (an all-clear internal mask) has no effect to place.
    let writes = |i: &Instr| i.write_mask.iter().any(|&m| m);
    match (writes(&a), writes(&b)) {
        (true, false) | (false, false) => return vec![a],
        (false, true) => return vec![b],
        _ => {}
    }
    match (g20_reads_dest_of(&b, &a), g20_reads_dest_of(&a, &b)) {
        // b reads a's destination: b must run first.
        (true, false) => vec![b, a],
        (false, _) => vec![a, b],
        // Each reads the other's destination (MEASURED once: `i1 <- pa6 * i0.x` beside
        // `pa6 <- i1.x * i1.x`). `a` computes into a SCRATCH temp that no program allocates
        // (the corpus's largest temp file is 120 registers), `b` runs on the old values, and
        // a move lands `a`'s result - so both read what was there before the word.
        (true, true) => {
            let final_dest = a.dest;
            let scratch = Operand::plain(Bank::Temp, G20_SCRATCH_TEMP, 0);
            let mut mov_src = scratch;
            mov_src.swizzle = [0, 1, 2, 3];
            let land = Instr {
                op: Op::Mov,
                pred: Predicate::Always,
                dest: final_dest,
                write_mask: a.write_mask,
                srcs: vec![mov_src],
                half_precision: a.half_precision,
                raw: word,
                group,
                blocked: a.blocked,
            };
            vec![Instr { dest: Some(scratch), ..a }, b, land]
        }
    }
}

/// The temp register a mutually dependent dual-issue word parks its first result in (see
/// [`decode_grp_20_pair`]): past every temp any captured program allocates.
pub(super) const G20_SCRATCH_TEMP: u8 = 248;

/// Whether any source of `reader` overlaps the registers `writer` stores to. Conservative:
/// a register operand is taken to span two 32-bit registers at f16 and four at f32 (the most
/// a group-0x20 operand reads), an internal register its whole four.
pub(super) fn g20_reads_dest_of(reader: &Instr, writer: &Instr) -> bool {
    let Some(d) = writer.dest else { return false };
    let span = |o: &Operand, half: bool| -> u32 {
        if o.bank == Bank::Internal || !half {
            4
        } else {
            2
        }
    };
    let (d0, d1) = (u32::from(d.index), u32::from(d.index) + span(&d, writer.half_precision));
    reader.srcs.iter().any(|s| {
        s.bank == d.bank && {
            let (s0, s1) = (u32::from(s.index), u32::from(s.index) + span(s, reader.half_precision));
            s0 < d1 && d0 < s1
        }
    })
}

pub(super) fn decode_grp_20(word: u64, four_lane: bool) -> Instr {
    decode_grp_20_pair(word, four_lane).remove(0)
}

/// The instructions a dual-issue group-0x20/0x28 word emits AFTER the one [`decode`] returns
/// (see [`decode_grp_20_pair`]) - empty for any other word.
pub fn decode_dual_rest(word: u64) -> Vec<Instr> {
    let mut v = match opcode1(word) {
        0x04 => decode_grp_20_pair(word, false),
        0x05 => decode_grp_20_pair(word, true),
        0x06 => decode_grp_30_parts(word, 0, 0),
        _ => return Vec::new(),
    };
    v.remove(0);
    v
}

/// Decode a group-0x18 instruction. Its 1-bit `opcode2` (a fact) splits the group into
/// dot.f32 (0) and mad.f32 (1); both read the same bit position (high-word bit 21).
pub(super) fn decode_grp_18(word: u64, hi: u32, lo: u32) -> Instr {
    if field(hi, G18_DOT_HIGH, "opcode2") == 0 {
        decode_grp_18_dot(word, hi, lo)
    } else {
        decode_grp_18_mad(word, hi, lo)
    }
}

/// Decode a group-0x18 dot.f32: `op0 = dot(op1, op2)` over 3 or 4 channels (`c3_en`).
/// op1 is an R6/RS2 register with an explicit per-channel RSWZ3 swizzle; op2 is always an
/// internal register (RI2) with a table-driven RSWZ2 swizzle. The result is a scalar
/// written to the masked channels of op0 (standard masking table). Every field is a
/// henkaku fact; exotic operand modes and the single-channel-override strange bits are
/// blocked so the emitter hard-fails rather than mis-translate.
pub(super) fn decode_grp_18_dot(word: u64, hi: u32, lo: u32) -> Instr {
    let high = G18_DOT_HIGH;
    let low = G18_DOT_LOW;
    let mut blocked: Option<&'static str> = None;

    let predicate_raw = field(hi, high, "predicate");
    if matches!(ext_vec_predicate(predicate_raw), Predicate::Raw(_)) {
        blocked = blocked.or(Some("PN (per-instance) predicate depends on repeat state - not modeled"));
    }
    // The `swz_en_strange` pair is this group's REPEAT COUNT - see
    // [`repeat_extra_iterations`], which is where the census behind that reading lives. It is
    // consumed there, not here; what stays here is the one shape the unroller cannot express:
    // a repeated DP steps its destination by one CHANNEL per iteration, so the mask it starts
    // from has to name exactly one channel. Every observed occurrence does (the reference
    // calls the bits a "single channel" override for that reason), and anything else is a
    // shape this model has not seen and must not guess at.
    let dot_repeat = dot_repeat_extra(word);
    
    let c3_en = field(hi, high, "c3_en") != 0;
    let components: u8 = if c3_en { 4 } else { 3 };

    // Destination op0: RSI2 bank + R6 index (with internal reserved range). alt_opt0 = exotic.
    let op0_sel = field(hi, high, "opt0") as u8;
    if field(hi, high, "alt_opt0") != 0 {
        blocked = blocked.or(Some("dest operand in index/exotic mode"));
    }
    let (dbank, didx) = match r6_dest_bank_index(op0_sel, field(lo, low, "op0")) {
        Some(v) => v,
        None => {
            blocked = blocked.or(Some("dest operand in index/exotic mode"));
            (Bank::Temp, 0)
        }
    };
    let dest = Some(Operand::plain(dbank, didx, op0_sel));

    // Source 1 (op1): R6/RS2 register, explicit per-channel RSWZ3 swizzle (c0..c3), abs+neg.
    // With `alt_opt1` set it is an EXTENSION-row operand instead, resolved exactly as the
    // sibling MAD form resolves its own - see [`ext_source_r6`] for why a six-bit field can
    // still name a register-INDIRECT operand, which is the row a program uses to read a uniform
    // array through the index register the integer pipeline just loaded.
    let op1_sel = field(lo, low, "opt1") as u8;
    let c0 = field(lo, low, "op1_swz_c0") as u8;
    let c1 = field(lo, low, "op1_swz_c1") as u8;
    let c2 = field(lo, low, "op1_swz_c2") as u8;
    let c3 = field(lo, low, "op1_swz_c3") as u8;
    let mut s1 = if field(hi, high, "alt_opt1") != 0 {
        match ext_source_r6(op1_sel, field(lo, low, "op1")) {
            Ok(o) => o,
            Err(why) => {
                blocked = blocked.or(Some(why));
                Operand::plain(Bank::Temp, 0, op1_sel)
            }
        }
    } else {
        let (b1, i1) = r6_source_bank_index(op1_sel, field(lo, low, "op1"));
        Operand::plain(b1, i1, op1_sel)
    };
    s1.swizzle = [c0, c1, c2, c3];
    s1.abs = field(hi, high, "abs_op1") != 0;
    s1.neg = field(hi, high, "neg_op1") != 0;

    // Source 2 (op2): always an internal register i0..i3 (RI2), table-driven RSWZ2 swizzle,
    // abs modifier (no negate field for op2 in dot).
    let op2i = field(lo, low, "op2i");
    let mut s2 = Operand::plain(Bank::Internal, internal_base(op2i), op2i as u8);
    s2.swizzle = rswz2_dot_op2(c3_en, field(lo, low, "swz_alt_op2"), field(lo, low, "op2_swz"));
    s2.abs = field(hi, high, "abs_op2") != 0;

    let write_mask = mask_table_08(
        field(hi, high, "swz_mask3"),
        field(hi, high, "swz_mask2"),
        field(hi, high, "swz_mask1"),
        field(hi, high, "swz_en"),
    );
    match dot_repeat {
        None => {
            blocked = blocked.or(Some(
                "dot repeat field 47:44 outside the census (only 8 = once, and 1..3 = that many extra iterations, are observed)",
            ))
        }
        Some(n) if n > 0 && write_mask.iter().filter(|w| **w).count() != 1 => {
            blocked = blocked.or(Some(
                "a repeating dot whose destination mask names other than ONE channel - the per-iteration channel step is only established for the single-channel form",
            ))
        }
        Some(_) => {}
    }

    Instr {
        op: Op::Dot { components },
        pred: ext_vec_predicate(predicate_raw),
        dest,
        write_mask,
        srcs: vec![s1, s2],
        half_precision: false,
        raw: word,
        group: 0x03,
        blocked,
    }
}

/// The VEC3 form of the table-indexed ("vec34") swizzle scheme, promoted to four channels by
/// appending X in slot 3 - standard patterns at index 0..15, extended at 16..31. Selector
/// encoding matches [`Operand::swizzle`]: 0..3 = x,y,z,w lanes; 4 = 0.0; 5 = 1.0; 6 = 2.0;
/// 7 = 0.5; 8 = the undocumented `h` value (a sentinel the decoder blocks on rather than
/// guess).
///
/// No decode path reads it today - the 0x18 MAD takes [`MAD18_SWZ_VEC4`] and the 0x18 DOT's
/// operands have their own tables - but it is what the vec4 table has to be read AGAINST:
/// the two halves differ only in channel 3, which is the whole of the bug that came of
/// picking the wrong one, and a reader checking that fix needs both in front of them.
#[allow(dead_code)]
pub(super) const MAD18_SWZ_VEC3: [[u8; 4]; 32] = [
    [0, 0, 0, 0], // xxxx
    [1, 1, 1, 0], // yyyx
    [2, 2, 2, 0], // zzzx
    [3, 3, 3, 0], // wwwx
    [0, 1, 2, 0], // xyzx
    [1, 2, 3, 0], // yzwx
    [0, 0, 1, 0], // xxyx
    [0, 1, 0, 0], // xyxx
    [1, 1, 0, 0], // yyxx
    [1, 1, 2, 0], // yyzx
    [2, 0, 1, 0], // zxyx
    [0, 2, 1, 0], // xzyx
    [1, 2, 0, 0], // yzxx
    [2, 1, 0, 0], // zyxx
    [2, 2, 1, 0], // zzyx
    [0, 1, 5, 0], // xy1x
    [0, 1, 1, 0], // xyyx
    [1, 0, 1, 0], // yxyx
    [0, 0, 2, 0], // xxzx
    [1, 0, 0, 0], // yxxx
    [0, 1, 4, 0], // xy0x
    [0, 5, 4, 0], // x10x
    [4, 4, 4, 0], // 000x
    [5, 5, 5, 0], // 111x
    [7, 7, 7, 0], // hhhx - `h` is the HALF constant (selector 7); see `SWZ_HALF_READING`
    [6, 6, 6, 0], // 222x
    [0, 4, 4, 0], // x00x
    [7, 7, 7, 7], // {0.5, 0.5, 0.5, 0.5}
    [7, 7, 7, 7],
    [7, 7, 7, 7],
    [7, 7, 7, 7],
    [7, 7, 7, 7],
];

/// `h` IN THE EXTENDED SWIZZLE TABLES IS THE HALF CONSTANT, 0.5 (selector 7).
///
/// The extended half of [`MAD18_SWZ_VEC3`] / [`MAD18_SWZ_VEC4`] carries the constant patterns
/// `000x`, `111x`, `hhhx`, `222x` at consecutive indices, and the rows past them are the
/// all-constant `{0.5, 0.5, 0.5, 0.5}` this file already read as selector 7. The hardware's
/// swizzle-constant set is `{0.0 = 4, 1.0 = 5, 2.0 = 6, 0.5 = 7}` - four values, and this
/// codebase already materialises all four in four places in [`crate::wgsl`]. Three of them
/// appear in the extended list by their VALUE; the fourth appears by its NAME. `h` is half,
/// and the row is `(0.5, 0.5, 0.5, x)`.
///
/// It reads as one in the programs that use it, too. The blocked words are `mad` instructions
/// whose FIRST and THIRD operands both select this row while the second is a broadcast
/// `.xxxx` of an internal register - i.e. `0.5 * v + 0.5`, the bias-and-scale that maps a
/// clip coordinate into a texture one. Under any reading where `h` is a register channel
/// rather than a constant, the operand's register number would matter and it does not: the
/// swizzle names no lane of it at all.
///
/// AND THE CHANGE IS STRICTLY ADDITIVE, which is why it can ship on this reasoning.
/// The row previously produced a sentinel that made the instruction BLOCK, so every
/// program reaching it was refused outright. No program that recompiled before
/// recompiles differently now - there is nothing for this to regress, only draws that
/// were dropped and are not.
#[allow(dead_code)]
pub(super) const SWZ_HALF_READING: () = ();

/// The VEC4 form of the same table-indexed ("vec34") swizzle scheme: standard patterns at
/// index 0..15, the extended set at 16..31.
///
/// **VMAD (0x18 with the present bit set) indexes THIS table, and VDP the vec3 one above.**
/// The ISA reference says so outright - the swizzle type is "vec3 when op2=0 else vec4", and
/// `op2` is the very bit that tells a dot from a mad. The two differ only in channel 3: every
/// vec3 pattern is promoted to vec4 by appending X, so reading a mad through the vec3 table
/// silently rewrites its w. That is not cosmetic on a world mesh: `XYZW`-times-a-matrix-row
/// becomes `XYZX`, so the object-to-clip transform accumulates NOTHING into clip w from the y
/// and z rows, every vertex of the mesh collapses toward one point, and the draw covers no
/// pixels at all.
pub(super) const MAD18_SWZ_VEC4: [[u8; 4]; 32] = [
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
    [0, 1, 2, 5], // xyz1 (channel 3 = constant 1.0)
    // The EXTENDED half is the vec3 one, and that is a MEASUREMENT, not a transcription: the
    // same object-to-clip idiom that forces the standard half to be vec4 ends with
    // `o.xy = SA[12..13] * <index 23> + i[4..5]`, the translation column, which is only a
    // translation if index 23 multiplies by ONE. Index 23 is `111` in the vec3 extended table
    // and `zzww` in the vec4 one, and `SA[12] * position.z` is not a transform. The vec4
    // extended list carries no constant patterns at all, so a shader could not express
    // "times one" through it.
    [0, 1, 1, 0], // xyyx
    [1, 0, 1, 0], // yxyx
    [0, 0, 2, 0], // xxzx
    [1, 0, 0, 0], // yxxx
    [0, 1, 4, 0], // xy0x
    [0, 5, 4, 0], // x10x
    [4, 4, 4, 0], // 000x
    [5, 5, 5, 0], // 111x
    [7, 7, 7, 0], // hhhx - `h` is the HALF constant (selector 7); see `SWZ_HALF_READING`
    [6, 6, 6, 0], // 222x
    [0, 4, 4, 0], // x00x
    [7, 7, 7, 7], // {0.5, 0.5, 0.5, 0.5}
    [7, 7, 7, 7],
    [7, 7, 7, 7],
    [7, 7, 7, 7],
    [7, 7, 7, 7],
];

/// Decode a group-0x18 mad.f32: `op0 = op1 * op2 + op3`. op1 is an R6/RS2 register; op2 and
/// op3 are internal registers (RI2, i0..i3), each with a swizzle from the shared 0x18 mad
/// table. Modifiers abs/neg per operand; standard masking table. All fields are henkaku
/// facts. The `op0_strange` dest adjustment and the `h` swizzle selector are undocumented
/// exactly, so an instruction using either is blocked (hard-fail) rather than guessed.
pub(super) fn decode_grp_18_mad(word: u64, hi: u32, lo: u32) -> Instr {
    let high = G18_MAD_HIGH;
    let low = G18_MAD_LOW;
    let mut blocked: Option<&'static str> = None;

    let predicate_raw = field(hi, high, "predicate");
    if matches!(ext_vec_predicate(predicate_raw), Predicate::Raw(_)) {
        blocked = blocked.or(Some("PN (per-instance) predicate depends on repeat state - not modeled"));
    }
    // op0_strange0/1 adjust the destination register index in a way henkaku documents only
    // vaguely ("sums with op0, adds 2"); block rather than mis-address the destination.
    if field(hi, high, "op0_strange0") != 0 || field(hi, high, "op0_strange1") != 0 {
        blocked = blocked.or(Some("0x18 mad op0_strange dest adjustment undocumented"));
    }

    // Destination op0: RSI2 bank + R6 index (with internal reserved range).
    let op0_sel = field(hi, high, "opt0") as u8;
    if field(hi, high, "alt_opt0") != 0 {
        blocked = blocked.or(Some("dest operand in index/exotic mode"));
    }
    let (dbank, didx) = match r6_dest_bank_index(op0_sel, field(lo, low, "op0")) {
        Some(v) => v,
        None => {
            blocked = blocked.or(Some("dest operand in index/exotic mode"));
            (Bank::Temp, 0)
        }
    };
    let dest = Some(Operand::plain(dbank, didx, op0_sel));

    // op1: R6/RS2 register, swizzle from the shared table (idx = swz_alt_op1<<2 | op1_swz).
    //
    // With `alt_opt1` set the operand is on the bank-EXTENSION row - the SAME row the shared
    // operand decode resolves through [`ext_source`], so this is the established reading and
    // not a new guess: SPECIAL yields a hardware constant (FPCONSTANT) or a GLOBAL register,
    // and the two INDEXED rows plus IMMEDIATE stay unmodeled and block by name.
    //
    // It must NOT go through [`r6_source_bank_index`]: an extension-row operand is never
    // double-register scaled, so that path would report constant 1 as register 2 - a wrong
    // operand that decodes cleanly and reads like an ordinary register.
    //
    // AND THE TWO INDEXED ROWS RESOLVE THROUGH [`ext_source_r6`], AS THE SIBLING DOT'S DO.
    // The field is the same six-bit R6 number in both forms, so the indexed number is the
    // doubled one (see `ext_source_r6`); SPECIAL and IMMEDIATE pass through untouched exactly as
    // before. MEASURED on one title's cascaded-shadow fragment program: `i0 = (8c + 2) * 2`
    // (cascade `c`), then a pack reads `sa[i0 + 14]` and three MADs of this form read fields
    // 1, 3 and 5 - `sa[i0 + 2]`, `sa[i0 + 6]`, `sa[i0 + 10]`. With the matrix array at `sa[6]`
    // (16 registers a cascade) those are rows 0, 1, 2 and 3 of cascade `c`'s matrix, the pack
    // taking the translation row as the accumulator - one 4x4 transform, every row read once.
    let op1_sel = field(lo, low, "opt1") as u8;
    let op1_field = field(lo, low, "op1");
    let mut s1 = if field(hi, high, "alt_opt1") != 0 {
        match ext_source_r6(op1_sel, op1_field) {
            Ok(o) => o,
            Err(why) => {
                blocked = blocked.or(Some(why));
                Operand::plain(Bank::Temp, 0, op1_sel)
            }
        }
    } else {
        let (b1, i1) = r6_source_bank_index(op1_sel, op1_field);
        Operand::plain(b1, i1, op1_sel)
    };
    s1.swizzle =
        MAD18_SWZ_VEC4[(((field(lo, low, "swz_alt_op1") & 7) << 2) | (field(lo, low, "op1_swz") & 3)) as usize];
    s1.abs = field(hi, high, "abs_op1") != 0;
    s1.neg = field(hi, high, "neg_op1") != 0;

    // op2: internal register i0..i3 (op2i), swizzle idx = swz_alt_op2_2<<4 | swz_alt_op2_x<<2 | op2_swz.
    let op2i = field(lo, low, "op2i");
    let mut s2 = Operand::plain(Bank::Internal, internal_base(op2i), op2i as u8);
    s2.swizzle = MAD18_SWZ_VEC4[(((field(hi, high, "swz_alt_op2_2") & 1) << 4)
        | ((field(lo, low, "swz_alt_op2_x") & 3) << 2)
        | (field(lo, low, "op2_swz") & 3)) as usize];
    s2.abs = field(hi, high, "abs_op2") != 0;

    // op3: internal register i0..i3 (op3i), swizzle idx = swz_alt_op3_2<<4 | swz_alt_op3_x<<2 | op3_swz.
    let op3i = field(lo, low, "op3i");
    let mut s3 = Operand::plain(Bank::Internal, internal_base(op3i), op3i as u8);
    s3.swizzle = MAD18_SWZ_VEC4[(((field(hi, high, "swz_alt_op3_2") & 1) << 4)
        | ((field(lo, low, "swz_alt_op3_x") & 3) << 2)
        | (field(lo, low, "op3_swz") & 3)) as usize];
    s3.abs = field(hi, high, "abs_op3") != 0;
    s3.neg = field(hi, high, "neg_op3") != 0;

    // (`h` resolves to the half constant - see `SWZ_HALF_READING`.)

    let write_mask = mask_table_08(
        field(hi, high, "swz_mask3"),
        field(hi, high, "swz_mask2"),
        field(hi, high, "swz_mask1"),
        field(hi, high, "swz_en"),
    );

    Instr {
        op: Op::Mad,
        pred: ext_vec_predicate(predicate_raw),
        dest,
        write_mask,
        srcs: vec![s1, s2, s3],
        half_precision: false,
        raw: word,
        group: 0x03,
        blocked,
    }
}

/// Decode a group-0x30 unary transcendental (rcp/rsq/log/exp): `op0 = f(op1.comp)`
/// broadcast to the masked destination channels. The complete operand encoding is a fact
/// from the SGX543 ISA reference (group VCOMP):
/// `op2` (bits 42:41) selects rcp/rsq/log/exp; the single source component is picked by
/// `src_comp` (36:35); banks/numbers/modifiers/write-mask are exact. The op is scalar - it
/// reads one source channel, applies the function, and writes the result to every channel
/// the 4-bit write mask (bits 3:0) selects.
///
/// Blocked (hard-fail, never guessed): a predicated instruction, a C10-typed operand (the
/// 10-bit packed pipeline is not modeled), an extended-bank operand (immediate/special/
/// indexed), or an index-mode destination. F16/F32 both emit in the shared scalar-lane
/// register model (the same convention the 0x08/0x10 groups already use).
pub(super) fn decode_grp_30(word: u64, hi: u32, lo: u32) -> Instr {
    decode_grp_30_parts(word, hi, lo).remove(0)
}

/// Group 0x30 (the scalar `rcp`/`rsq`/`log`/`exp`) as the IR instructions it becomes.
///
/// # A SOURCE AND A DESTINATION OF DIFFERENT WIDTHS
/// The word carries a data type for its destination (54:53) AND one for its source (40:39),
/// and they need not agree: a shader clamps a value at half precision and takes its log at full
/// precision in one instruction. The IR op reads its source at the destination's width, so a
/// mixed word is split, through [`G20_SCRATCH_TEMP`]:
///
/// * F16 source, F32 destination: `scratch.x = f32(src.c)` (a precision-converting pack), then
///   the op on `scratch.x` at F32;
/// * F32 source, F16 destination: the op at F32 into `scratch`, then a pack of it to F16 into
///   the destination.
///
/// MEASURED on a fighting title: its character vertex programs clamp `dot(N,H)` with
/// a half-precision `max` into `pa0.x` and `log` it at full precision. Reading that half as an
/// F32 took the packed pair's bits as a float (a tiny negative), the log was NaN, the NaN rode a
/// varying into the fragment's colour arithmetic, and every character was drawn black.
pub(super) fn decode_grp_30_parts(word: u64, _hi: u32, _lo: u32) -> Vec<Instr> {
    let op = match bits(word, 42, 41) {
        0 => Op::Rcp,
        1 => Op::Rsq,
        2 => Op::Log,
        _ => Op::Exp,
    };
    let predicate_raw = bits(word, 58, 56);
    let mut blocked: Option<&'static str> = None;
    if matches!(ext_predicate(predicate_raw), Predicate::Raw(_)) {
        blocked = blocked.or(Some("PN (per-instance) predicate depends on repeat state - not modeled"));
    }
    // Data formats: 0=F32 1=F16 2=C10 3=reserved. Block C10/reserved (unmodeled packing).
    let dest_type = bits(word, 54, 53);
    let src_type = bits(word, 40, 39);
    if dest_type >= 2 || src_type >= 2 {
        blocked = blocked.or(Some("0x30 C10/reserved operand type not modeled"));
    }
    // An extended DESTINATION row is SECATTR/SPECIAL/INDEX/INDEXED2, none of which this
    // group's emit models, so it stays blocked. The extended SOURCE row does not: it is the
    // same extension row every other group reads, at the same bit (49), and `ext_source`
    // already splits SPECIAL into FPCONSTANT/GLOBAL and carries the two INDEXED rows. This
    // group's number field IS a full seven bits (13:7), so it can carry an indexed number
    // directly and needs no R6 doubling argument - see `ext_source_r6` for the group that does.
    if bits(word, 51, 51) != 0 {
        blocked = blocked.or(Some("0x30 extended-bank DESTINATION (secattr/special/indexed) not modeled"));
    }

    // Destination op0: 2-bit bank (0=temp 1=output 2=pa 3=indexed) + R7 number, with the
    // reserved top-of-temp internal range.
    // Group 0x30's operand fields sit at the same bit positions as 0x40's and 0x50's but are
    // DOUBLE-REGISTER, not direct. Established by def-use on a real fragment: a normalize reads
    // `dot -> PA[4]` back through `rsq`, and the rsq's fields are 2 - so field 2 addresses
    // register 4. Do not "unify" this with the neighbouring groups; the ISA encodes each group's
    // operands its own way, and the only safe rule is to decide per group on evidence.
    let op0_sel = bits(word, 33, 32) as u8;
    let dest_n = bits(word, 27, 21);
    let dest = match r7_double_dest_bank_index(op0_sel, dest_n) {
        Some((b, i)) => Some(Operand::plain(b, i, op0_sel)),
        None => {
            blocked = blocked.or(Some("dest operand in index mode"));
            None
        }
    };

    // Source op1: 2-bit bank + a SEVEN-bit field (13:7) whose number is double-register scaled,
    // reserving 124..127 for the internal registers; 2-bit modifier; broadcast of the single
    // selected source component to every channel.
    let op1_sel = bits(word, 31, 30) as u8;
    let src1_ext = bits(word, 49, 49) != 0;
    let (b1, i1) = if src1_ext {
        match ext_source(op1_sel, bits(word, 13, 7), true) {
            // ONLY THE SPECIAL ROW, because only it has a settled reading HERE.
            //
            // This group is SCALAR: it selects one source component with `src_comp` and
            // broadcasts it. An INDEXED row spends the operand's low bits on the indexed bank
            // and number, so what `src_comp` then means is exactly the question the sibling
            // group answers with "an indexed source carries no swizzle - its components are
            // consecutive" - and a broadcast has no consecutive components to carry. Blocked
            // and NAMED rather than given a guessed component.
            Ok(o) if o.bank == Bank::Indexed => {
                blocked = blocked
                    .or(Some("0x30 extended-bank INDEXED source: the broadcast component is not established"));
                (Bank::Temp, 0)
            }
            Ok(o) => (o.bank, o.index),
            Err(why) => {
                blocked = blocked.or(Some(why));
                (Bank::Temp, 0)
            }
        }
    } else {
        r7_double_source_bank_index(op1_sel, bits(word, 13, 7))
    };
    let (abs1, neg1) = src_mod2(bits(word, 38, 37));
    let comp = bits(word, 36, 35) as u8; // 0=x 1=y 2=z 3=w
    let mut s1 = Operand::plain(b1, i1, op1_sel);
    s1.swizzle = [comp, comp, comp, comp];
    s1.abs = abs1;
    s1.neg = neg1;

    let base = Instr {
        op,
        pred: ext_predicate(predicate_raw),
        dest,
        write_mask: write_mask4(bits(word, 3, 0)),
        srcs: vec![s1],
        half_precision: dest_type == 1,
        raw: word,
        group: 0x06,
        blocked,
    };
    if src_type == dest_type || blocked.is_some() {
        return vec![base];
    }
    // A mixed word that also REPEATS would need both parts stepped together; not established.
    if repeat_extra_iterations(word).is_some_and(|n| n > 0) {
        return vec![Instr { blocked: Some("0x30 mixed source/destination width under a repeat not modeled"), ..base }];
    }
    let scratch = Operand::plain(Bank::Temp, G20_SCRATCH_TEMP, 0);
    let mut scratch_x = scratch;
    scratch_x.swizzle = [0, 0, 0, 0];
    if src_type == 1 {
        // F16 source -> F32: convert the one selected half first. The source modifiers stay
        // on the op, which reads the converted value.
        let mut plain = s1;
        plain.abs = false;
        plain.neg = false;
        let convert = Instr {
            op: Op::Pack { src_half: true },
            pred: base.pred,
            dest: Some(scratch),
            write_mask: [true, false, false, false],
            srcs: vec![plain],
            half_precision: false,
            raw: word,
            group: 0x06,
            blocked: None,
        };
        let mut src = scratch_x;
        src.abs = s1.abs;
        src.neg = s1.neg;
        vec![convert, Instr { srcs: vec![src], half_precision: false, ..base }]
    } else {
        // F32 source -> F16 destination: compute at F32 into the scratch, then narrow it.
        let compute = Instr {
            dest: Some(scratch),
            write_mask: [true, false, false, false],
            half_precision: false,
            ..base.clone()
        };
        let narrow = Instr {
            op: Op::Pack { src_half: false },
            pred: base.pred,
            dest: base.dest,
            write_mask: base.write_mask,
            srcs: vec![scratch_x],
            half_precision: true,
            raw: word,
            group: 0x06,
            blocked: None,
        };
        vec![compute, narrow]
    }
}

/// Decode a group-0x38 VMOV (move / conditional-move). The complete operand encoding is a
/// fact from the SGX543 ISA reference (group VMOV):
/// `move_type` (bits 47:46) selects unconditional VMOV (0) vs conditional VMOVC (1) /
/// VMOVCU8 (2); the source-1 swizzle (in double-register mode) is the vec4-standard table
/// indexed by `src0_swiz` (38:35); the destination write mask is the direct 4-bit field
/// (27:24). An unconditional VMOV is `dest = src1` (a swizzled per-channel copy). A VMOVC is
/// `dest.c = compare(src0.c, 0) ? src1.c : src2.c`, the compare method (spec B.1b) being
/// `(test_bit_2 << 1) | test_bit_1` (bits 54 and 39): 0 EQ, 1 NE, 2 LT, 3 LTE against zero.
///
/// Blocked (hard-fail, never guessed): a predicated instruction, VMOVCU8 (`move_type==2`, its
/// test reads the source as UINT8 which the scalar-float register model cannot represent) and
/// the reserved `move_type==3`, a non-float data type (INT8/16/32, UINT8/16 - the scalar-lane
/// register model holds floats) or C10, an extended-bank destination, or an index-mode
/// destination. The read operands' extension rows all decode: src1/src2 through the shared
/// extension row, src0 through the A.2 one-bit-selector widening.
pub(super) fn decode_grp_38(word: u64, _hi: u32, _lo: u32) -> Instr {
    let move_type = bits(word, 47, 46);
    let conditional = move_type == 1; // VMOVC (float conditional select); the only wired form
    let predicate_raw = bits(word, 58, 56);
    let mut blocked: Option<&'static str> = None;
    if matches!(ext_predicate(predicate_raw), Predicate::Raw(_)) {
        blocked = blocked.or(Some("PN (per-instance) predicate depends on repeat state - not modeled"));
    }
    // VMOVCU8 (move_type 2) IS A BYTE-WISE CONDITIONAL MOVE, AND THAT IS WHAT THE 4-BIT
    // WRITE MASK MEANS ON IT.
    //
    // It was refused because "its test reads the source as UINT8 which the scalar-float
    // register model cannot represent". The model does not have to: on this form NOTHING is
    // read through a float view. The four mask bits are the four BYTES of ONE register, the
    // test is that byte against zero, and the data moved is that byte's bits.
    //
    // THE CHANNEL COUNT IS MEASURED, not chosen. A football title's skinned vertex programs
    // emit four of these in a row - destination fields 11, 10, 9, 8, mask 0b1111 each - and
    // four instructions later read `r[8]`, `r[9]`, `r[10]` and `r[11]`, one per bone, as the
    // index halves of `o[20..23] = LOW16(r[n]) * 16 + pa[7]`. If a mask bit named a REGISTER,
    // the first of the four would write `r[11..14]` and the second `r[10..13]`, so three of
    // the four instructions would be clobbering each other and only one bone would survive.
    // One register, four bytes, is the only reading under which all four are live.
    //
    // AND ITS OPERANDS ARE NOT DOUBLED, by the same census that settled the other non-float
    // TEST-group operands ("a non-float operand stays inside its program's declared register
    // file only if it is not doubled"). Three independent closures in those programs, each one
    // instruction apart: the destination fields 8..11 against the `r[8..11]` the IMAD32s read;
    // `src2` field 13 against the `pa[13]` the two `PackToInt16`s just above wrote; and `src1`
    // field 7 against the `pa[7]` the LIMM immediately above loaded. Every one of the three is
    // an exact match undoubled and lands on a register nothing wrote doubled.
    let byte_cond = move_type == 2;
    if move_type == 3 {
        blocked = blocked.or(Some("0x38 reserved move_type 3"));
    }
    // Data type (bits 42:40): 0=INT8 1=INT16 2=INT32 3=C10 4=F16 5=F32 6=UINT8 7=UINT16.
    // Only the float types F16/F32 map onto the scalar-lane register model; block the rest.
    let data_type = bits(word, 42, 40);
    let is_float = data_type == 4 || data_type == 5;
    // The byte form reads and writes RAW lanes, so its data type selects nothing this has to
    // represent - see the `byte_cond` note above. Every other non-float form still blocks.
    if !is_float && !byte_cond {
        blocked = blocked.or(Some("0x38 non-float (integer/C10) move not modeled in scalar-lane register file"));
    }
    // The DESTINATION extension bit (51) selects index/immediate/indexed addressing this
    // decoder does not model - block it (a constant destination is meaningless). The SRC1
    // (bit 49) and SRC2 (bit 48) extension bits are handled at their own operand decodes
    // below, where the resolvable modes are decoded rather than blocked wholesale. SRC0's
    // bit 50 is NOT that row: src0 carries a ONE-bit selector, and its extension widens it
    // by the A.2 src0 table every other group reads (see the src0 decode below). In the
    // unconditional form bit 50 = `end` and bit 48 is unused, so they are ignored.
    if bits(word, 51, 51) != 0 {
        blocked = blocked.or(Some("0x38 extended-bank destination (immediate/special/indexed) not modeled"));
    }

    // Destination op0: 2-bit bank + R6 number (with reserved top-of-temp internal range).
    let op0_sel = bits(word, 33, 32) as u8;
    let dest_lookup = if byte_cond {
        bank_rsi2(op0_sel).map(|b| (b, bits(word, 23, 18) as u8))
    } else {
        r6_dest_bank_index(op0_sel, bits(word, 23, 18))
    };
    let dest = match dest_lookup {
        Some((b, idx)) => Some(Operand::plain(b, idx, op0_sel)),
        None => {
            blocked = blocked.or(Some("dest operand in index mode"));
            None
        }
    };

    // Source 1: normally a 2-bit bank (RS2) + R6 number, with the double-register (float) mode
    // swizzle from the vec4-standard table (src0_swiz). When alt_opt1 (bit 49, the src1
    // extended-bank helper) is set, `opt1` (src1_sel) instead selects an addressing mode per
    // the SGX543 operand-N table (henkaku wiki, FACT): 00 = index1 (RIO6), 01 = CNST6 constant,
    // 10 = immediate (IMM6), 11 = index2 (RIO6). Only the constant mode is resolvable from clean
    // facts (the CNST6 table, exactly as the group 0x00 constant operand is handled); the RIO6/
    // IMM6 addressing modes are not modeled and stay blocked.
    //
    // AND THE OTHER THREE ROWS ARE THE SAME THREE ROWS EVERY OTHER GROUP READS. This used
    // to decode the constant row by hand and refuse the rest, which was a statement about this
    // DECODER rather than about the encoding: [`ext_source_r6`] already resolves the extension
    // row of a SIX-BIT R6 field - the field this group has - and the pack group reads its own
    // src1 through it. Wiring it here is not a new reading of anything.
    //
    //   * INDEXED1 / INDEXED2 (selectors 0 and 3) are register-INDIRECT reads through `idx[n]`,
    //     the number doubled exactly as an R6 register number is. A football title's vertex
    //     programs put one DIRECTLY AFTER the `LoadIndex` that sets the register: `#13
    //     idx[0] = (pa[0] + 24) * 2`, `#14 mov o[6].y <- <index1, field 54>`. The two cannot be
    //     read apart, and field 54 doubled is 108, which splits into SECATTR + offset 12 - a
    //     register inside the program's own declared uniform block, which the linker checks.
    //   * IMMEDIATE (selector 2) is a scalar literal whose NUMBER IS THE VALUE, typed per the
    //     operand's data type (spec A.7, and `src_channel` already emits it that way for the
    //     groups that carry one). Not doubled - an extension-row constant never is.
    //
    // The indexed rows carry NO swizzle: their components are consecutive, which is the same
    // rule the pack group applies to the same row [[vitars-an-indexed-source-carries-no-swizzle]].
    let src1_sel = bits(word, 31, 30) as u8;
    let src1_ext = bits(word, 49, 49) != 0;
    let s1 = if src1_ext {
        let field = bits(word, 11, 6);
        let mut o = if src1_sel & 3 == 2 {
            Operand::plain(Bank::Immediate, (field & 0x3f) as u8, src1_sel)
        } else {
            match ext_source_r6(src1_sel, field) {
                Ok(o) => o,
                Err(why) => {
                    blocked = blocked.or(Some(why));
                    Operand::plain(Bank::Temp, 0, src1_sel)
                }
            }
        };
        if is_float && o.bank != Bank::Indexed {
            o.swizzle = VEC4_STD_SWIZZLE[bits(word, 38, 35) as usize];
        }
        o
    } else if byte_cond {
        Operand::plain(bank_rs2(src1_sel), bits(word, 11, 6) as u8, src1_sel)
    } else {
        let (b1, i1) = r6_source_bank_index(src1_sel, bits(word, 11, 6));
        let mut o = Operand::plain(b1, i1, src1_sel);
        if is_float {
            o.swizzle = VEC4_STD_SWIZZLE[bits(word, 38, 35) as usize];
        }
        o
    };

    let (op, srcs) = if conditional || byte_cond {
        // VMOVC: dest.c = compare(src0.c, 0) ? src1.c : src2.c.
        let test = match (bits(word, 54, 54) << 1) | bits(word, 39, 39) {
            0 => CompareMethod::EqZero,
            1 => CompareMethod::NeZero,
            2 => CompareMethod::LtZero,
            _ => CompareMethod::LteZero,
        };
        // src0 (test value): 1-bit bank (bit 34) widened by its extension bit (50), the
        // A.2 src0 table the texture, depth, memory and integer-step groups all read:
        // ext=0 => TEMP / PRIMATTR, ext=1 => OUTPUT / SECATTR. It is a bank widening, not
        // the indexed/special row a two-bit selector takes - a conditional move testing a
        // uniform (`sa[n] <= 0 ? constant : sa[m]`) is exactly the ext=1, sel=1 spelling.
        // The reserved top-of-temp internal range applies to the TEMP row alone.
        let src0_sel = bits(word, 34, 34);
        let src0_n = bits(word, 17, 12);
        let src0_bank = match (bits(word, 50, 50), src0_sel) {
            (0, 0) => Bank::Temp,
            (0, _) => Bank::PrimaryAttr,
            (_, 0) => Bank::Output,
            (_, _) => Bank::SecondaryAttr,
        };
        let (b0, i0) = if byte_cond {
            (src0_bank, src0_n as u8)
        } else if matches!(src0_bank, Bank::Temp) && (60..=63).contains(&src0_n) {
            (Bank::Internal, internal_base(src0_n - 60))
        } else {
            (src0_bank, reg_index(src0_n))
        };
        let mut s0 = Operand::plain(b0, i0, src0_sel as u8);
        // src0 uses src1's swizzle when src0_comp_sel (bit 53) is set, else identity.
        if bits(word, 53, 53) != 0 {
            s0.swizzle = s1.swizzle;
        }
        // src2 (false value): 2-bit bank (29:28) + R6 number (5:0), swizzle copied from src1.
        // With the extension bit (48) set the selector names the extension row instead; here
        // that is the hardware constant bank (a conditional move whose "else" arm is a
        // constant). Note the field is only SIX bits, so its `0x40` GLOBAL discriminator can
        // never be set and SPECIAL always resolves to FPCONSTANT in this group.
        let src2_sel = bits(word, 29, 28) as u8;
        let mut s2 = if bits(word, 48, 48) != 0 {
            match ext_source(src2_sel, bits(word, 5, 0), false) {
                Ok(o) => o,
                Err(why) => {
                    blocked = blocked.or(Some(why));
                    Operand::plain(Bank::Temp, 0, src2_sel)
                }
            }
        } else if byte_cond {
            Operand::plain(bank_rs2(src2_sel), bits(word, 5, 0) as u8, src2_sel)
        } else {
            let (b2, i2) = r6_source_bank_index(src2_sel, bits(word, 5, 0));
            Operand::plain(b2, i2, src2_sel)
        };
        if !byte_cond {
            s2.swizzle = s1.swizzle;
        }
        let op = if byte_cond { Op::CmovU8 { test } } else { Op::Cmov { test } };
        (op, vec![s1, s2, s0])
    } else {
        (Op::Mov, vec![s1])
    };

    Instr {
        op,
        pred: ext_predicate(predicate_raw),
        dest,
        write_mask: if byte_cond {
            write_mask4(bits(word, 27, 24))
        } else {
            write_mask_f16(bits(word, 27, 24), dest.as_ref(), data_type == 4)
        },
        srcs,
        half_precision: data_type == 4,
        raw: word,
        group: 0x07,
        blocked,
    }
}

