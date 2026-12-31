//! IR -> WGSL emitter.
//!
//! USSE registers are 32-bit scalars; a vector operand at register base B reads the
//! consecutive registers B, B+1, B+2, B+3 selected per output channel by the swizzle
//! (register index itself is `field * 2`, so B is even - see the decoder). To translate
//! faithfully the emitter therefore SCALARISES: it emits one WGSL statement per written
//! destination channel, reading `bank[base + lane]` for each source channel. This avoids
//! assuming a `vec4` aliasing that would silently mis-map the register file.
//!
//! The register banks map to WGSL arrays the pipeline builder binds:
//!   r[] temporaries (local), pa[] primary attributes (interpolated varyings), sa[]
//!   secondary attributes (default uniform buffer), o[] outputs (fragment result).
//!
//! The emitter is strict: it HARD-FAILS with [`EmitError`] the moment it meets an op it
//! has not wired or an instruction the decoder flagged `blocked`, naming exactly what to
//! implement next (opcode grind). It never emits an approximation or silently degrades.

use core::fmt::Write as _;

use crate::container::ProgramKind;
use crate::ir::{
    Bank, CompareMethod, Instr, Op, Operand, Predicate, Shader,
};

/// Why WGSL emission hard-failed. Each variant pinpoints what to implement next.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EmitError {
    /// An instruction whose operation is not yet wired for emit. Names the instruction
    /// index, byte offset, opcode group, raw word, and the operation mnemonic.
    UnsupportedOp { index: usize, byte_offset: usize, op: &'static str, group: u8, raw: u64 },
    /// The decoder classified the operation but flagged this specific instruction as
    /// carrying a feature not yet translated exactly (exotic operand mode, predicate, a
    /// group whose operands are not decoded). Names the reason.
    Blocked { index: usize, byte_offset: usize, reason: &'static str, raw: u64 },
    /// The shader decoded to zero instructions.
    Empty,
    /// A wired op referenced an operand the emitter cannot express (an unmapped bank, or a
    /// missing source). Names the instruction.
    UnmappedOperand { index: usize, raw: u64 },
    /// A source read an internal register (i0..i3) lane that no earlier instruction in the
    /// USSE stream wrote. Internal registers are not bound by the pipeline builder, so
    /// their pre-shader (iterator/PDS) contents are unmodeled - emitting a read of one
    /// would translate garbage. Hard-fail rather than guess. Names the instruction + lane.
    UndefinedInternal { index: usize, byte_offset: usize, lane: u8, raw: u64 },
    /// A source read a SPECIAL/GLOBAL hardware register whose contents have not been
    /// established. Names the GLOBAL index so the next one to appear says what to go and
    /// establish, rather than reading as a generic unmapped-bank failure.
    /// `why` is the tile-register sum proof's refusal (`tile::tile_sums_only`) when the register
    /// is one of the three it can admit.
    UnmodeledGlobal { index: usize, byte_offset: usize, global: u8, raw: u64, why: Option<&'static str> },
}

impl core::fmt::Display for EmitError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            EmitError::UnsupportedOp { index, byte_offset, op, group, raw } => write!(
                f,
                "unsupported USSE op '{op}': instruction #{index} at code byte {byte_offset:#x}, \
                 opcode1 group {group:#04x}, raw {raw:#018x} - wire this op's emit \
                 from the SGX543 USSE ISA facts and re-run",
            ),
            EmitError::Blocked { index, byte_offset, reason, raw } => write!(
                f,
                "blocked USSE instruction #{index} at code byte {byte_offset:#x} (raw {raw:#018x}): \
                 {reason} - wire this case and re-run",
            ),
            EmitError::Empty => write!(f, "empty USSE code stream"),
            EmitError::UnmappedOperand { index, raw } => write!(
                f,
                "instruction #{index} (raw {raw:#018x}) references an unmapped register bank/operand",
            ),
            EmitError::UndefinedInternal { index, byte_offset, lane, raw } => write!(
                f,
                "USSE instruction #{index} at code byte {byte_offset:#x} (raw {raw:#018x}) reads \
                 internal register lane i[{lane}] that no earlier instruction wrote - the \
                 iterator/PDS pre-load of internal registers is not modeled; wire that before \
                 emitting this shader",
            ),
            EmitError::UnmodeledGlobal { index, byte_offset, global, raw, why } => write!(
                f,
                "USSE instruction #{index} at code byte {byte_offset:#x} (raw {raw:#018x}) reads \
                 SPECIAL/GLOBAL hardware register {global}{} - its contents are not established; \
                 establish what GLOBAL[{global}] holds and wire it, do not substitute a value{}",
                global_register_name(*global).map(|n| format!(" ({n})")).unwrap_or_default(),
                why.map(|w| format!(" (only the tile registers' pixel-coordinate SUMS are established, and the proof that this program reads nothing else refused: {w})"))
                    .unwrap_or_default(),
            ),
        }
    }
}

/// The NAME the SGX543 special-register bank gives a GLOBAL register, from the vendor driver's
/// own bank definitions - a NAME only. It says what to go and establish; it is not a value,
/// and a register whose per-task contents the definitions do not describe stays refused.
///
/// 24 is `TILEY`: a shooter's edge-mask fragment program forms a pixel's byte address from it
/// (with 23, `QUADRANTX`) and then STORES to guest memory. What the program itself settles is
/// the SUM: its secondary takes the two bytes of 43 (`TILEXY`), and the primary forms
/// `16 * TILEXY.x + QUADRANTX` and `16 * TILEXY.y + TILEY` - the only per-pixel layout that is
/// dense and collision-free is the fragment's own pixel coordinate. How the hardware splits
/// that sum between the registers is not established, so the three are emitted only for a
/// program [`crate::tile::tile_sums_only`] PROVES depends on them through the sums alone - see
/// that module for the argument - and stay refused for every other.
pub fn global_register_name(global: u8) -> Option<&'static str> {
    Some(match global {
        0..=15 => "a general global register",
        16 => "BFCONTROL",
        17 => "PIPENUMBER",
        18 => "OUTPUTBASE",
        19 => "SEQUENCENUMBER",
        20 => "INSTANCEVALIDMASK",
        21 => "TASKID",
        22 => "SLOTNUMBER",
        23 => "QUADRANTX",
        24 => "TILEY",
        25 => "INSTNRINSLOT",
        26 => "MOEITERATIONNR",
        27..=33 => "a TASKQUEUEDATA register",
        34 => "TASKTYPE",
        36..=39 => "an EDGEMASK register",
        40 => "INSTNRINTASK",
        41 => "SECCATTRSIZE",
        42 => "BATCHNUMBER",
        43 => "TILEXY",
        45 => "CORENUMBER",
        _ => return None,
    })
}

/// Number of internal-register scalar lanes the pipeline exposes: i0..i3, four lanes each.
pub(super) const INTERNAL_LANES: usize = 16;

/// The WGSL name the fragment module binds `@builtin(front_facing)` to. The emitter
/// references it whenever it translates the established `GLOBAL[16]` facing test, so a module
/// builder that emits such a body MUST declare this (see [`FRONT_FACING_DECL`]).
pub const FRONT_FACING_VAR: &str = "gxp_front_facing";

/// The declaration a fragment module emits to bind [`FRONT_FACING_VAR`] from its entry point.
pub const FRONT_FACING_DECL: &str = "  let gxp_front_facing: bool = in.front_facing;\n";

/// The GLOBAL (SPECIAL hardware register) index whose meaning is established: the per-fragment
/// facing flag, read as `GLOBAL[16] & 1`.
///
/// Public because the REFERENCE has to answer for the same register, and the index is the whole
/// of what "this global is the one we know" means - a second copy of the number in `interp` is a
/// second place for it to be wrong.
pub const GLOBAL_FACING: u8 = 16;

/// The WGSL `u32` expression for a read of an established GLOBAL hardware register, or `None`
/// when this register's contents are not established (the caller then hard-fails naming it).
///
/// **`GLOBAL[16]` bit 0 is the per-fragment FACING flag.** No clean source names the GLOBAL
/// registers, so this is an inference from the corpus; here is the whole argument, and the
/// scope is deliberately narrow enough that it cannot quietly apply to anything it was not
/// derived from:
///
/// * The decode is a fact, confirmed field by field against the TEST-group layout: the
///   instruction is `p0 = ((GLOBAL[16] & 1) != 0)`.
/// * There are exactly THREE GLOBAL reads in the whole captured corpus. All three are
///   `GLOBAL[16]`, all three are this same test, and all three are in FRAGMENT programs
///   (`global_special_register_reads` in the oracle prints them).
/// * In all three, `p0` selects between two SA registers that the program's own SECONDARY
///   program sets, by byte-identical instruction pairs, to exactly `+1.0` and `-1.0`
///   (`mov SA[a] <- FPCONSTANT 1.0`, then `mul SA[b] <- -SA[a] * 1.0`). `p0` set picks `-1.0`.
/// * That selected value is packed to F16 and run through two complementary conditional moves
///   (`LteZero` / `LtZero`) and a subtract, which is exactly `sign(x)` - so the shader has
///   computed `+1` or `-1` from the predicate and nothing else.
/// * It multiplies an interpolated 3-vector which is then normalized and used as a cube-map
///   sampling direction and as the operand of dot products with the directional light
///   direction. That vector is the shading NORMAL.
///
/// Flipping the sign of a shading normal per fragment, keyed on one bit of a register no
/// program writes, is two-sided lighting; the only per-fragment hardware boolean that idiom
/// keys on is facing.
///
/// **The POLARITY is measured, not reasoned**, and it is the one part of this that is tied to
/// the pipeline rather than to the shader. `select(0u, 1u, front_facing)` is what renders the
/// car-body liveries correctly; the opposite sense paints those bodies pure black (the flipped
/// normal drives `saturate(N.L)` to zero on every visible surface), which is how it was
/// decided. Note WGSL's `front_facing` is defined against the pipeline's `front_face` winding,
/// which here is Vulkan's default (CCW is front) with no culling, because the guest's own
/// winding/cull state is not yet wired into this path. **If that is ever wired, re-measure this
/// polarity at the same time** - the two are one setting, not two.
///
/// So: bit 0 set selects the flipped normal, and under the current winding configuration that
/// is `front_facing`. Whether the hardware's own name for that bit is "front" or "back" is not
/// settled here, and nothing depends on which word is used.
pub(super) fn global_u32_expr(op: &Operand, kind: ProgramKind) -> Option<String> {
    // Fragment-only: `front_facing` exists per fragment and nowhere else. A vertex program
    // reading GLOBAL[16] would be a different register file and must hard-fail, not inherit
    // this reading.
    if kind != ProgramKind::Fragment {
        return None;
    }
    // The TILE registers, for a program whose emission runs inside a [`tile_sums_scope`] - i.e.
    // one `tile::tile_sums_only` proved reads them through the pixel-coordinate sums alone.
    if crate::tile::is_tile_register(op.index) {
        if !tile_sums_on() {
            return None;
        }
        return Some(
            match op.index {
                crate::tile::TILEXY => TILEXY_VAR,
                crate::tile::QUADRANTX => QUADRANTX_VAR,
                _ => TILEY_VAR,
            }
            .to_string(),
        );
    }
    if op.index != GLOBAL_FACING {
        return None;
    }
    Some(format!("select(0u, 1u, {FRONT_FACING_VAR})"))
}

/// The WGSL function a guest-memory store calls: `fn gxp_store_word(addr: u32, v: u32)`, which
/// [`crate::module::store_window_helper`] defines over the draw's store windows.
pub const STORE_HELPER: &str = "gxp_store_word";

/// The WGSL names the tile registers are read through - see [`TILE_REGISTERS_DECL`].
pub const TILEXY_VAR: &str = "gxp_tile_xy";
pub const QUADRANTX_VAR: &str = "gxp_tile_qx";
pub const TILEY_VAR: &str = "gxp_tile_y";

/// The fragment-entry declarations of the tile registers, from the fragment's PIXEL position
/// (`in.frag_coord`, the pixel centre, so the truncation is the pixel index): `TILEXY` holds
/// `x >> 4` in byte 0 and `y >> 4` in byte 1, `QUADRANTX` = `x & 15`, `TILEY` = `y & 15`.
///
/// ONE split whose sums `16 * TILEXY.byte0 + QUADRANTX` and `16 * TILEXY.byte1 + TILEY` are the
/// pixel coordinates - which is all that is established, and all a program admitted by
/// `tile::tile_sums_only` can observe. `tile::tile_register_value` is the same split for the
/// Rust side. A module builder emits this when the body names [`TILEXY_VAR`] or its siblings.
pub const TILE_REGISTERS_DECL: &str = "  let gxp_tile_px = vec2<u32>(in.frag_coord.xy);
  let gxp_tile_xy: u32 = ((gxp_tile_px.x >> 4u) & 0xffu) | (((gxp_tile_px.y >> 4u) & 0xffu) << 8u);
  let gxp_tile_qx: u32 = gxp_tile_px.x & 15u;
  let gxp_tile_y: u32 = gxp_tile_px.y & 15u;
";

/// Whether an emitted body reads a tile register, so its module must carry
/// [`TILE_REGISTERS_DECL`].
pub fn body_reads_tile_registers(body: &str) -> bool {
    body.contains(TILEXY_VAR) || body.contains(QUADRANTX_VAR) || body.contains(TILEY_VAR)
}

thread_local! {
    static TILE_SUMS: std::cell::Cell<Result<bool, &'static str>> = const { std::cell::Cell::new(Ok(false)) };
}

/// While the returned guard lives, the emitter on this thread materialises the tile registers
/// (see [`global_u32_expr`]) when `verdict` is `Ok(true)`, and names the refusal when it is an
/// `Err`. `verdict` must be what `tile::tile_sums_only` answered for the program being emitted -
/// `tile::fragment_tile_scope` is the one caller. Dropping the guard restores the previous state.
pub fn tile_sums_scope(verdict: Result<bool, &'static str>) -> TileSumsScope {
    TileSumsScope(TILE_SUMS.with(|t| t.replace(verdict)))
}

/// See [`tile_sums_scope`].
pub struct TileSumsScope(Result<bool, &'static str>);

impl Drop for TileSumsScope {
    fn drop(&mut self) {
        TILE_SUMS.with(|t| t.set(self.0));
    }
}

pub(super) fn tile_sums_on() -> bool {
    TILE_SUMS.with(|t| t.get()) == Ok(true)
}

pub(super) fn tile_refusal() -> Option<&'static str> {
    TILE_SUMS.with(|t| t.get()).err()
}

/// A raw-lane read of a tile register by one of the integer emitters, or `None` (the operand is
/// not a tile register, or no [`tile_sums_scope`] admits it). `emit_instr` has already refused
/// every other GLOBAL read these emitters could see.
pub(super) fn tile_u32_expr(o: &Operand) -> Option<String> {
    global_u32_expr(o, ProgramKind::Fragment).filter(|_| crate::tile::is_tile_register(o.index))
}

/// The WGSL array prefix for a register bank, or `None` for a bank the emitter cannot
/// express as an indexed array (which is a hard failure at the call site). `Constant` is
/// not an array bank - it is materialised inline by [`src_channel`], so it returns `None`
/// here and callers must handle it before reaching this.
pub(super) fn bank_prefix(bank: Bank) -> Option<&'static str> {
    Some(match bank {
        Bank::Temp => "r",
        Bank::Output => "o",
        Bank::PrimaryAttr => "pa",
        Bank::SecondaryAttr => "sa",
        Bank::Internal => "i",
        // Constant / Immediate are materialised inline; Global is pipeline state with no
        // register-file storage; Indexed and Index are ADDRESSING, not a bank - an Indexed
        // operand resolves through `indexed_sub_bank` to a real bank at use, and the index
        // register file has its own name. None of them has a plain `bank[n]` spelling.
        Bank::Constant | Bank::Immediate | Bank::Global | Bank::Indexed | Bank::Index
        | Bank::Raw(_) => return None,
    })
}

/// The CNST6 f32-mode (bank 0) constant table, as exact 32-bit IEEE-754 bit patterns
/// (henkaku SGX543 "Constants"). A constant operand's 6-bit selector indexes this. The
/// emitter materialises `bitcast<f32>(bitsu)` so the value is EXACT - including the packed
/// f16-pair and NaN entries - never a decimal approximation.
pub(super) const CNST6_F32_BANK0: [u32; 64] = [
    0x0000_0000, 0x0000_0000, 0x3F80_0000, 0x3F80_0000, 0x4000_0000, 0x4100_0000, 0x4200_0000, 0x4300_0000,
    0x4400_0000, 0x4500_0000, 0x4600_0000, 0x4700_0000, 0x3F00_0000, 0x3E00_0000, 0x3D00_0000, 0x3C00_0000,
    0x3B00_0000, 0x3A00_0000, 0x3900_0000, 0x3800_0000, 0x402D_F854, 0x3FB5_04F3, 0x4049_0FDB, 0x3F49_0FDB,
    0x40C9_0FDB, 0x41C9_0FDB, 0x3780_0000, 0x3780_0080, 0x35D0_0D01, 0x3988_8889, 0x3CAA_AAAB, 0x3F00_0000,
    0x0000_0000, 0x0000_0000, 0x3C00_3C00, 0x4400_4000, 0x5400_5000, 0x6400_6000, 0x7400_7000, 0x3400_3800,
    0x2400_2800, 0x1400_1800, 0x0400_0800, 0x35E2_416F, 0x39A8_3DA8, 0x3E48_4248, 0x4A48_4648, 0x0000_0000,
    0x0000_0000, 0x3000_2555, 0x0000_0000, 0x0000_0000, 0x0000_0000, 0x0000_0000, 0x0000_0000, 0x0000_0000,
    0xFFFF_FFFF, 0xFFFF_FFFF, 0xFFFF_FFFF, 0xFFFF_FFFF, 0x7FFF_7FFF, 0x7FFF_7FFF, 0x7FFF_7FFF, 0x7FFF_7FFF,
];

/// The CNST6 f32-mode bank 1, read when a channel's swizzle selects Y (spec A.7/A.9).
pub(super) const CNST6_F32_BANK1: [u32; 64] = [
    0x0000_0000, 0x3F80_0000, 0x0000_0000, 0x3F80_0000, 0x4080_0000, 0x4180_0000, 0x4280_0000, 0x4380_0000,
    0x4480_0000, 0x4580_0000, 0x4680_0000, 0x4780_0000, 0x3E80_0000, 0x3D80_0000, 0x3C80_0000, 0x3B80_0000,
    0x3A80_0000, 0x3980_0000, 0x3880_0000, 0x3780_0000, 0x3EBC_5AB2, 0x3F35_04F3, 0x3FC9_0FDB, 0x3EC9_0FDB,
    0x4149_0FDB, 0x0000_0000, 0x3800_0000, 0x3800_0100, 0x37B6_0B61, 0x3B2A_AAAB, 0x3E00_0000, 0x3F80_0000,
    0x3C00_0000, 0x0000_0000, 0x3C00_3C00, 0x4C00_4800, 0x5C00_5800, 0x6C00_6800, 0x0000_7800, 0x2C00_3000,
    0x1C00_2000, 0x0C00_1000, 0x0000_0000, 0x0000_0000, 0x0000_0000, 0x3648_3A48, 0x0000_4E48, 0x0000_0000,
    0x1955_0C44, 0x3C00_3800, 0x0000_0000, 0x0000_0000, 0x0000_0000, 0x0000_0000, 0x0000_0000, 0x0000_0000,
    0x0000_0000, 0x0000_0000, 0x0000_0000, 0x0000_0000, 0x0000_0000, 0x0000_0000, 0x0000_0000, 0x0000_0000,
];

/// The four CNST6 F16-mode constant banks (spec A.9), as exact IEEE-754 half bit patterns in
/// the low 16 bits of each entry. For an F16 operand the channel's swizzle selector chooses
/// the bank (X=0, Y=1, Z=2, W=3) and the 6-bit CNST6 selector indexes it. Stored as bit
/// patterns so the NaN entries stay exact.
pub(super) const CNST6_F16: [[u32; 64]; 4] = [
    // bank 0
    [
        0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
        0x0000, 0x0000, 0x0000, 0x0000, 0x3800, 0x0000, 0x0000, 0x0000,
        0x3C00, 0x0000, 0x0000, 0x0000, 0xF854, 0x04F3, 0x0FDB, 0x0FDB,
        0x0FDB, 0x0FDB, 0x0000, 0x0080, 0x0D01, 0x8889, 0xAAAB, 0x0000,
        0x0000, 0x0000, 0x3C00, 0x4000, 0x5000, 0x6000, 0x7000, 0x3800,
        0x2800, 0x1800, 0x0800, 0x416F, 0x3DA8, 0x4248, 0x4648, 0x0000,
        0x0000, 0x2555, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
        0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF, 0x7FFF, 0x7FFF, 0x7FFF, 0x7FFF,
    ],
    // bank 1
    [
        0x0000, 0x0000, 0x3F80, 0x3F80, 0x4000, 0x4100, 0x4200, 0x4300,
        0x4400, 0x4500, 0x4600, 0x4700, 0x3F00, 0x3E00, 0x3D00, 0x3C00,
        0x3B00, 0x3A00, 0x3900, 0x3800, 0x402D, 0x3FB5, 0x4049, 0x3F49,
        0x40C9, 0x41C9, 0x3780, 0x3780, 0x35D0, 0x3988, 0x3CAA, 0x3F00,
        0x0000, 0x0000, 0x3C00, 0x4400, 0x5400, 0x6400, 0x7400, 0x3400,
        0x2400, 0x1400, 0x0400, 0x35E2, 0x39A8, 0x3E48, 0x4A48, 0x0000,
        0x0000, 0x3000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
        0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF, 0x7FFF, 0x7FFF, 0x7FFF, 0x7FFF,
    ],
    // bank 2
    [
        0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
        0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
        0x0000, 0x0000, 0x0000, 0x0000, 0x5AB2, 0x04F3, 0x0FDB, 0x0FDB,
        0x0FDB, 0x0000, 0x0000, 0x0100, 0x0B61, 0xAAAB, 0x0000, 0x0000,
        0x0000, 0x0000, 0x3C00, 0x4800, 0x5800, 0x6800, 0x7800, 0x3000,
        0x2000, 0x1000, 0x0000, 0x0000, 0x0000, 0x3A48, 0x4E48, 0x0000,
        0x0C44, 0x3800, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
        0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    ],
    // bank 3
    [
        0x0000, 0x3F80, 0x0000, 0x3F80, 0x4080, 0x4180, 0x4280, 0x4380,
        0x4480, 0x4580, 0x4680, 0x4780, 0x3E80, 0x3D80, 0x3C80, 0x3B80,
        0x3A80, 0x3980, 0x3880, 0x3780, 0x3EBC, 0x3F35, 0x3FC9, 0x3EC9,
        0x4149, 0x0000, 0x3800, 0x3800, 0x37B6, 0x3B2A, 0x3E00, 0x3F80,
        0x3C00, 0x0000, 0x3C00, 0x4C00, 0x5C00, 0x6C00, 0x0000, 0x2C00,
        0x1C00, 0x0C00, 0x0000, 0x0000, 0x0000, 0x3648, 0x0000, 0x0000,
        0x1955, 0x3C00, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
        0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    ],
];

/// The exact `f32` value of CNST6 selector `sel` (bank 0, f32 mode) - the reference
/// interpreter's counterpart to the emitter's `bitcast<f32>` materialisation.
pub fn cnst6_value(sel: u8) -> f32 {
    f32::from_bits(CNST6_F32_BANK0[(sel & 0x3f) as usize])
}

/// The value the constant arm of [`src_channel`] materialises for ONE channel: the operand's
/// `index` selects the table entry, the channel's SWIZZLE SELECTOR selects which table (and
/// carries the four inline constants), and `half` picks the F16 view.
///
/// THIS EXISTS BECAUSE THE TWO HALVES DISAGREED, AND ONLY ONE OF THEM WAS RIGHT.
///
/// The emitter read the selector. The reference interpreter called [`cnst6_value`] with the
/// operand's index alone - so for every constant operand whose channel selects anything but
/// bank 0 it returned a DIFFERENT NUMBER than the shader the GPU runs. The corpus-wide
/// execution differential (`tests/execcases.rs`) found it on a four-instruction vertex program
/// where the emitter reads `1.0` and the reference read `0.0`, turning `pos * 1.0` into
/// `pos * 0.0` - a clip position of zero, i.e. a collapsed mesh.
///
/// That is not only a test-oracle fault: `interp` decides the per-pass DEPTH FIT and the clip-`w`
/// sign that sets the negative-projection correction, so a constant it read wrong is a
/// projection decided wrong on the shipped path.
///
/// `None` for the 8-bit view, which has no established constant table - refusing is exact, and
/// it mirrors the emitter, which refuses the same case rather than pick a float table.
pub fn cnst6_channel_value(index: u8, sel: u8, half: bool, fx8: bool) -> Option<f32> {
    Some(match (half, sel) {
        // The four INLINE constants are a property of the selector alone and are available in
        // every precision, the 8-bit view included - which is why the refusal below comes after
        // them, exactly as it does in `src_channel`.
        (_, 4) => 0.0,
        (_, 5) => 1.0,
        (_, 6) => 2.0,
        (_, 7) => 0.5,
        _ if fx8 => return None,
        (true, _) => cnst6_f16_value(sel, index),
        (false, 1) => f32::from_bits(CNST6_F32_BANK1[(index & 0x3f) as usize]),
        (false, _) => cnst6_value(index),
    })
}

/// The exact value of an F16-mode CNST6 constant: bank `sel` (the channel's swizzle
/// selector, 0..3), entry `index`. The reference interpreter's counterpart to the F16 arm of
/// [`src_channel`].
pub fn cnst6_f16_value(sel: u8, index: u8) -> f32 {
    f16_bits_to_f32(CNST6_F16[(sel & 3) as usize][(index & 0x3f) as usize] as u16)
}

/// Decode an IEEE-754 binary16 bit pattern to `f32` (exact - every half is representable).
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let frac = (bits & 0x3ff) as u32;
    let out = match exp {
        // Zero / subnormal: scale the fraction by 2^-24 in f32 terms.
        0 if frac == 0 => sign,
        // `sign` is already in the bit pattern handed to `from_bits`, so the value carries it.
        // (There was a trailing `* if sign != 0 { 1.0 } else { 1.0 }` here, which multiplied by
        // one whichever way it went.)
        0 => return f32::from_bits(sign | 0x3380_0000).mul_add(frac as f32, 0.0),
        // Inf / NaN keep their payload in the top fraction bits.
        0x1f => sign | 0x7f80_0000 | (frac << 13),
        _ => sign | ((exp + 112) << 23) | (frac << 13),
    };
    f32::from_bits(out)
}

/// The element width an instruction addresses its operands with. The USSE unified store is
/// an array of 32-bit registers either way; the precision decides how a channel maps onto it
/// (a fact, see the distilled SA-bank layout notes, section 4):
///
/// * `F32` - channel `c` is the whole 32-bit register `base + c`.
/// * `F16` - channel `c` is half `c & 1` of register `base + (c >> 1)`, so four channels
///   occupy the register PAIR `base, base+1`.
///
/// Fragment programs are 70-90% F16 on real titles, so treating everything as F32 (the
/// obvious-looking model) reads every uniform and varying from the wrong place.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Prec {
    F32,
    F16,
    /// Four 8-bit UNSIGNED-NORMALISED channels in ONE register: channel `c` is byte `c`,
    /// valued `byte / 255`. This is the register view the 8-bit families (the SOP2M combiner
    /// and the INT8 test ALU) see, and it is not a narrower float - reading such a register
    /// through [`Prec::F32`] reinterprets the byte pattern as an f32, which turns the corpus's
    /// alpha-test flag of 0x00000001 into a denormal indistinguishable from zero.
    Fx8,
}

impl Prec {
    /// The precision an instruction WRITES its destination at (`half_precision`).
    pub fn of(instr: &Instr) -> Prec {
        // The normalized U8 convert writes PACKED BYTES when that is the direction it runs
        // in - four channels in one register, not one float per lane. `half_precision`
        // cannot say so: it describes a float destination, and here there is not one.
        if let Op::PackUnorm8 { to_unorm8: true, .. } | Op::CopyFx8 = instr.op {
            return Prec::Fx8;
        }
        // The 8-bit COMBINER writes packed unorm bytes for the same reason, and `emit_sop2`
        // has always passed `Prec::Fx8` by hand - so this is the two agreeing rather than a
        // change of behaviour. It is load-bearing for anything that asks an instruction what
        // it writes WITHOUT going through that emitter: the reference interpreter's generic
        // store path, and the constant fold's unknown-lane marking, both of which were
        // addressing a sop2 destination as whole float lanes - claiming three registers it
        // never writes while leaving stale known values in the bytes it does.
        //
        // MEASURED EMISSION-NEUTRAL, because the fold can move generated code: the corpus WGSL
        // hash over all 1,151 blobs is BYTE-IDENTICAL with this arm and with
        // `from_half(half_precision)` in its place. Nothing in the emitter asks `Prec::of`
        // about these two ops (its own call sites are per-op, and the two generic ones are for
        // `DepthF` and the derivatives), and the fold has no folded value to lose where it
        // never modelled the op. Re-run that hash if either of those changes.
        if let Op::Sop2 { .. } = instr.op {
            return Prec::Fx8;
        }
        // A VTST on the 8-BIT ALU reads and writes bytes, which `emit_test` already says with
        // its own local override (`wp`). Same rule as `Op::Sop2` above: the general answer must
        // match the emitter's hand-written one, or anything that asks the instruction directly
        // addresses its destination as whole float lanes. VTSTMSK is deliberately NOT here -
        // the decoder does not produce the 8-bit ALU for that group and `emit_test_mask`
        // refuses it, so naming it would claim a form that does not exist.
        if let Op::Test { alu: crate::ir::TestAlu::Fx8Sub, .. } = instr.op {
            return Prec::Fx8;
        }
        Prec::from_half(instr.half_precision)
    }

    /// The precision an instruction READS its sources at. For every operation this is the
    /// same as the destination's - except a format convert ([`Op::Pack`], VPCK), whose whole
    /// purpose is that the two differ: an F16->F32 unpack read at F32 would take a register
    /// holding two halves and interpret it as one 32-bit float, i.e. a denormal instead of the
    /// value. (A texture sample also carries independent coordinate/result precisions, but it
    /// gets them from its own decoded fields - see [`emit_tex`].)
    pub fn src_of(instr: &Instr) -> Prec {
        // ...and it READS packed bytes in the other direction, for the same reason. The 8-bit
        // combiner reads them at BOTH ends: its sources and its destination are the same
        // four-bytes-in-one-register view.
        if let Op::PackUnorm8 { to_unorm8: false, .. } | Op::CopyFx8 | Op::Sop2 { .. } = instr.op {
            return Prec::Fx8;
        }
        Prec::from_half(instr.source_half_precision())
    }

    pub(super) fn from_half(half: bool) -> Prec {
        if half {
            Prec::F16
        } else {
            Prec::F32
        }
    }
}

/// The precision an operand in `bank` is really addressed at.
///
/// Every ordinary bank stores what the instruction's precision says: an F16 instruction reads
/// and writes a register as two packed halves, an F32 one as a single float. The INTERNAL
/// registers do not - they are the pipeline's UNPACKED accumulators, four 32-bit lanes each,
/// whatever precision the instruction that touches them runs at.
///
/// MEASURED, on the shadow filter of a golf title's three world fragment programs, where the
/// def-use closes only under this reading. One `mov.f32` broadcasts the reference depth into
/// all four lanes of `i0`; a VTSTMSK (an F32 test) compares the four gathered depths against
/// those lanes and writes its four-channel mask back into `i0`; and the very next instruction
/// is an **F16** `dot4` that reads `i0` with the swizzle `[3,2,1,0]` against the sample's four
/// bilinear coefficients. Under the packed reading that dot reads `i0`'s four selectors as
/// `i[1].hi, i[1].lo, i[0].hi, i[0].lo` - two registers holding F32 bit patterns, read as four
/// halves - and the instruction before and the instruction after both address the same register
/// as four floats. Four distinct mask values cannot live in two packed registers that an F32
/// test wrote.
///
/// This is also what the emitter's own undefined-internal-lane guard has always assumed: it
/// marks and checks lane `index + selector`, the four-lane layout, with no precision term in
/// it. The two were simply inconsistent, and the guard is the half that was right.
pub fn bank_prec(bank: Bank, prec: Prec) -> Prec {
    if matches!(bank, Bank::Internal) {
        Prec::F32
    } else {
        prec
    }
}

/// The WGSL rvalue reading channel-selector `sel` (0..3) of the register file at `base`.
pub(super) fn read_lane(prefix: &str, base: u32, sel: u32, prec: Prec) -> String {
    match prec {
        Prec::F32 => format!("bitcast<f32>({prefix}[{}])", base + sel),
        Prec::F16 => format!("unpack2x16float({prefix}[{}])[{}]", base + (sel >> 1), sel & 1),
        // All four channels live in ONE register, so the selector picks a BYTE and never a
        // neighbouring register the way the two float widths do.
        Prec::Fx8 => format!("unpack4x8unorm({prefix}[{base}])[{sel}]"),
    }
}

/// The WGSL expression for source operand channel `c`: a register-file read for a lane
/// selector, or a float literal for a swizzle constant, with abs/neg modifiers applied.
pub(super) fn src_channel(op: &Operand, c: usize, prec: Prec) -> Option<String> {
    // A constant operand materialises the exact hardware constant-table value for this
    // channel. Which table is a fact of the operand's data type and the channel's swizzle
    // selector (spec A.7): F32 reads bank 1 when the channel selects Y and bank 0 otherwise;
    // F16 reads one of four banks chosen by the selector directly.
    if matches!(op.bank, Bank::Constant) {
        let sel = op.swizzle[c];
        let mut e = match (prec, sel) {
            (_, 4) => "0.0".to_string(),
            (_, 5) => "1.0".to_string(),
            (_, 6) => "2.0".to_string(),
            (_, 7) => "0.5".to_string(),
            (Prec::F32, 1) => format!("bitcast<f32>({:#010x}u)", CNST6_F32_BANK1[(op.index & 0x3f) as usize]),
            (Prec::F32, _) => format!("bitcast<f32>({:#010x}u)", CNST6_F32_BANK0[(op.index & 0x3f) as usize]),
            (Prec::F16, _) => {
                let bits = CNST6_F16[(sel & 3) as usize][(op.index & 0x3f) as usize];
                format!("unpack2x16float({bits:#010x}u)[0]")
            }
            // The hardware constant table has an F32 and an F16 view and no established 8-bit
            // one. Refusing is exact: no corpus program reads the constant bank from an 8-bit
            // instruction, and picking either float table would silently substitute a value.
            (Prec::Fx8, _) => return None,
        };
        if op.abs {
            e = format!("abs({e})");
        }
        if op.neg {
            e = format!("(-{e})");
        }
        return Some(e);
    }
    // An inline IMMEDIATE is a scalar literal, not a register file: spec A.7 says the operand's
    // number IS the value, "typed per the operand's DataType", so it is the NUMBER `num` and not
    // a bit pattern to reinterpret. Every channel whose selector names a lane reads that same
    // scalar - there are no other lanes to read - and selectors 4..7 are the ordinary swizzle
    // constants, which is how one operand supplies a mixed vector like `(1, 1, num, num)`.
    if matches!(op.bank, Bank::Immediate) {
        let mut e = match op.swizzle[c] {
            4 => "0.0".to_string(),
            5 => "1.0".to_string(),
            6 => "2.0".to_string(),
            7 => "0.5".to_string(),
            _ => format!("{:?}", op.index as f32),
        };
        if op.abs {
            e = format!("abs({e})");
        }
        if op.neg {
            e = format!("(-{e})");
        }
        return Some(e);
    }
    // A register-INDIRECT operand: its base is only known at run time, so a lane selector
    // spells out `bank[idx + offset + sel]` rather than a constant index. That is the same
    // arithmetic `read_lane` does for a plain F32 operand - one register per lane - with the
    // index register in front of it, which is what makes a vector read through `i0` (a matrix
    // row a program looked up) come out as the four consecutive registers it is.
    //
    // F32 only: the corpus has no F16 or 8-bit instruction reading this row, and the two narrow
    // views pack several lanes into ONE register, so their lane-to-register map is a different
    // question this has no evidence for. It returns None and the caller hard-fails.
    if matches!(op.bank, Bank::Indexed) {
        let sel = op.swizzle[c];
        let mut e = match (bank_prec(op.bank, prec), sel) {
            (Prec::F32, 0..=3) => format!("bitcast<f32>({})", indexed_element(op, sel as u32)?),
            (_, 4) => "0.0".to_string(),
            (_, 5) => "1.0".to_string(),
            (_, 6) => "2.0".to_string(),
            (_, 7) => "0.5".to_string(),
            _ => return None,
        };
        if op.abs {
            e = format!("abs({e})");
        }
        if op.neg {
            e = format!("(-{e})");
        }
        return Some(e);
    }
    let prefix = bank_prefix(op.bank)?;
    let sel = op.swizzle[c];
    let prec = bank_prec(op.bank, prec);
    let mut e = match sel {
        0..=3 => read_lane(prefix, op.index as u32, sel as u32, prec),
        4 => "0.0".to_string(),
        5 => "1.0".to_string(),
        6 => "2.0".to_string(),
        7 => "0.5".to_string(),
        _ => return None,
    };
    if op.abs {
        e = format!("abs({e})");
    }
    if op.neg {
        e = format!("(-{e})");
    }
    Some(e)
}

/// The statement storing `expr` (an f32 rvalue) into destination channel `c`. An F32 channel
/// overwrites a whole register; an F16 channel is a read-modify-write of one half, so the
/// paired channel keeps its value - exactly how the hardware packs two halves per register.
pub(super) fn store_stmt(op: &Operand, c: usize, expr: &str, prec: Prec) -> Option<String> {
    let prefix = bank_prefix(op.bank)?;
    let prec = bank_prec(op.bank, prec);
    Some(match prec {
        Prec::F32 => {
            format!("  {prefix}[{}] = bitcast<u32>({expr});\n", op.index as u32 + c as u32)
        }
        Prec::F16 => half_stmt(prefix, op.index as u32 + (c as u32 >> 1), c & 1 == 1, expr, false),
        // One BYTE of one register, read-modify-write so the other three channels keep their
        // bytes. Rounded, not truncated: the value is a `byte/255` unorm coming back the way
        // it went out, and truncating loses the last representable step on every round trip.
        Prec::Fx8 => {
            let reg = op.index as u32;
            let shift = 8 * c as u32;
            let keep = !(0xffu32 << shift);
            format!(
                "  {prefix}[{reg}] = ({prefix}[{reg}] & {keep:#010x}u) | \
                 (u32(clamp({expr}, 0.0, 1.0) * 255.0 + 0.5) << {shift}u);\n"
            )
        }
    })
}

/// The statement sink one instruction emits into.
///
/// A USSE instruction reads ALL of its sources before it writes ANY of its destination
/// channels. The emitter scalarises a vector instruction into one statement per channel, and
/// those statements run in order - so when the destination register range overlaps a source
/// register range, a channel written early is visible to a channel emitted later, and the
/// instruction computes something the hardware never would.
///
/// MEASURED, on a title's display composite: `mul pa[2].xyz <- pa[2].zzz, pa[2].xxx` is the
/// last step of a Reinhard tonemap, `L * (1/(1+L))`. Emitted straight, channel x overwrote
/// `pa[2].x` (the `1/(1+L)` term) before channels y and z read it, so green and blue came out
/// multiplied by an extra factor of `L` while red was correct. On screen that is a frame that
/// is too dark and too RED, with nothing anywhere to say a shader was miscompiled - and red
/// being exactly right is what makes it read as a colour-space problem rather than a bug.
///
/// So when `stage` is set, every store is held back: the value goes into a `let` first, and
/// the stores are flushed only once the whole instruction has been read. `stage` is off for
/// the common non-aliasing instruction, where deferring would only make the emitted WGSL
/// harder to read for no change in meaning.
pub(super) struct Dest<'a> {
    body: &'a mut String,
    /// Held-back store statements, in channel order. Always empty when `stage` is false.
    deferred: Vec<String>,
    stage: bool,
}

impl std::fmt::Write for Dest<'_> {
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        self.body.write_str(s)
    }
}

impl Dest<'_> {
    /// Emit (or stage) the store of `expr` into destination channel `c`.
    pub(super) fn store(&mut self, op: &Operand, c: usize, expr: &str, prec: Prec) -> Option<()> {
        self.store_in_slot(op, c, c, expr, prec)
    }

    /// [`Self::store`] with the staging temporary named by `slot` rather than by the channel.
    ///
    /// Every ordinary instruction writes ONE destination operand, so naming the temporary after
    /// the channel gives four distinct names and the enclosing block keeps them off every other
    /// instruction's. A GATHER breaks that: it writes the four texels AND, four registers
    /// higher, the four bilinear coefficients - eight stores from one instruction. Both groups
    /// asked for `g0..g3` in one block, which is a WGSL `redefinition of g0` and therefore a
    /// pipeline the device REFUSES, dropping every draw that uses it. It only bit when the
    /// gather's destination happened to alias its coordinate operand (staging is off otherwise),
    /// which is why one title's shadow filter compiled and another title's did not.
    pub(super) fn store_in_slot(
        &mut self,
        op: &Operand,
        c: usize,
        slot: usize,
        expr: &str,
        prec: Prec,
    ) -> Option<()> {
        if !self.stage {
            self.body.push_str(&store_stmt(op, c, expr, prec)?);
            return Some(());
        }
        let tmp = format!("g{slot}");
        let stmt = store_stmt(op, c, &tmp, prec)?;
        let _ = writeln!(self.body, "  let {tmp} = {expr};");
        self.deferred.push(stmt);
        Some(())
    }

    /// Store a lane whose expression is already the RAW 32-bit pattern, not a float.
    ///
    /// An integer result has no float view to go through: `store` bitcasts an f32 (or packs an
    /// f16 half), and putting an integer through either would reinterpret its bits. The only
    /// producer is [`emit_pack_to_int`], whose whole purpose is to leave an integer in the lane
    /// for the integer groups to read.
    pub(super) fn store_raw(&mut self, op: &Operand, c: usize, expr: &str) -> Option<()> {
        let prefix = bank_prefix(op.bank)?;
        let stmt = format!("  {prefix}[{}] = {expr};\n", op.index as u32 + c as u32);
        if !self.stage {
            self.body.push_str(&stmt);
            return Some(());
        }
        let tmp = format!("g{c}");
        let _ = writeln!(self.body, "  let {tmp} = {expr};");
        self.deferred.push(format!("  {prefix}[{}] = {tmp};\n", op.index as u32 + c as u32));
        Some(())
    }

    /// [`Self::store_raw`] for a lane that is HALF a register: lane `c` is half `c & 1` of
    /// register `index + (c >> 1)`, the same packing [`Prec::F16`] uses, but read-modify-writing
    /// a raw 16-bit pattern rather than packing a float. The paired half keeps its value, which
    /// is the whole point - the two halves are two different values the shader will read back
    /// separately.
    pub(super) fn store_raw_half(&mut self, op: &Operand, c: usize, expr: &str) -> Option<()> {
        let prefix = bank_prefix(op.bank)?;
        // The placement is `ir::packed_dest_slot`, not a fifth copy of `c >> 1` and `c & 1`.
        let (reg_off, shift) = crate::ir::packed_dest_slot(16, c as u32);
        let reg = op.index as u32 + reg_off;
        let stmt = |v: &str| half_stmt(prefix, reg, shift == 16, v, true);
        if !self.stage {
            self.body.push_str(&stmt(expr));
            return Some(());
        }
        let tmp = format!("g{c}");
        let _ = writeln!(self.body, "  let {tmp} = {expr};");
        self.deferred.push(stmt(&tmp));
        Some(())
    }

    /// [`Self::store_raw_half`] one element down: lane `c` is BYTE `c` of register `index`.
    ///
    /// Four bytes fit in one register where four halves need two, so there is no register
    /// stride here - the whole four-channel span is `index` alone. That is the same rule
    /// [`emit_pack_from_int`]'s 8-bit source reads by, and the reason both of them answer
    /// [`crate::ir::Instr::source_packed_bytes`] rather than the two-way precision question.
    pub(super) fn store_raw_byte(&mut self, op: &Operand, c: usize, expr: &str) -> Option<()> {
        let prefix = bank_prefix(op.bank)?;
        // As in `store_raw_half`: the placement is stated once, in `ir::packed_dest_slot`.
        let (reg_off, sh) = crate::ir::packed_dest_slot(8, c as u32);
        let reg = op.index as u32 + reg_off;
        let keep = !(0xffu32 << sh);
        let stmt = |v: &str| {
            format!("  {prefix}[{reg}] = ({prefix}[{reg}] & {keep:#010x}u) | (({v} & 0xffu) << {sh}u);
")
        };
        if !self.stage {
            self.body.push_str(&stmt(expr));
            return Some(());
        }
        let tmp = format!("g{c}");
        let _ = writeln!(self.body, "  let {tmp} = {expr};");
        self.deferred.push(stmt(&tmp));
        Some(())
    }

    /// Apply every held-back store. Called once the instruction has read everything it reads.
    pub(super) fn flush(&mut self) {
        for stmt in std::mem::take(&mut self.deferred) {
            self.body.push_str(&stmt);
        }
    }
}

/// [`Op::CmovU8`]: `dest.byte[c] = test(A) ? B.byte[c] : C.byte[c]` over the sources in their
/// LISTED order `[A, B, C]`, with the test on A's TOP byte.
///
/// # THE TEST IS THE FIRST-LISTED SOURCE, AND THE OLD READING GAVE EVERY SECOND BONE INDEX 0
///
/// The listed order is `[src1, src2, src0]` by the decoder's field names, and this used to test
/// the THIRD one (`src0`) on byte 0 and take the FIRST when it held. Every one of the corpus's 52
/// byte-wise conditional moves is in a football title's skinning prologue, and every one lists a
/// CONSTANT or a MASK first: the literal `0x7fffffff` (a `LIMM`, or an SA literal) or a
/// `VTSTMSK` result (`index >= -2^31`, i.e. 1.0 for every real index), then two 16-bit
/// bone-index PAIRS. Under the old reading the second pair's move tested the FIRST pair - whose
/// low byte is the bone number, never zero - and so wrote the mask (1.0 = `0x3f800000`) as the
/// index pair: every vertex's second bone became bone 0, and every blended vertex was pulled
/// toward the skeleton's root. That was the jagged red spikes at every player's hands (the
/// gloves blend 191/64 and 211/44 across bones 12, 16 and 17). Read this way, every one of the
/// 52 tests a constant or a runtime mask and moves an index pair, which is the only data flow in
/// which each operand is what it looks like - the saturating float-to-int guard the index
/// conversion needs.
///
/// The TOP byte, because the mask is a FLOAT (1.0 / 0.0, see `decode_grp_test_mask`) whose low
/// bytes are zero either way; the top byte is non-zero exactly when the value is, for both the
/// mask and the `0x7fffffff` literal, and its sign bit keeps `LtZero` meaning what it says.
///
/// Every read is a raw byte of the operand's own register - the same addressing
/// [`Dest::store_raw_byte`] writes by - so nothing here goes through a float or half view.
pub(super) fn emit_cmov_u8(
    body: &mut Dest,
    instr: &Instr,
    dest: &Operand,
    mask: [bool; 4],
    test: CompareMethod,
) -> Option<()> {
    let (t, f, k) = crate::module::cmov_u8_roles();
    let (s1, s2, s0) = (instr.srcs.get(t)?, instr.srcs.get(f)?, instr.srcs.get(k)?);
    // ONE TEST, ON ONE BYTE - not four, and the corpus cannot tell the two apart.
    //
    // "U8" names how the TEST reads its operand: as an unsigned byte. Whether the instruction
    // then tests each of the four bytes SEPARATELY or tests one and moves the masked bytes on
    // its answer is not visible in any captured word, because every one of them carries the
    // full mask `0b1111` - and with a full mask the two readings differ only where src0's four
    // bytes DISAGREE. They agree everywhere else, which is why this takes the reading that
    // cannot produce a value neither source holds: a per-byte test over a source whose bytes
    // differ SPLICES the two sources together, and the value this instruction feeds is a bone
    // index that is then multiplied and used as a memory offset, where a spliced index
    // addresses neither matrix.
    //
    // `VITARS_GXP_CMOVU8=byte` is the ARM BACK to the per-byte test (under the OLD operand
    // roles, as is `=old` for the single byte-0 test - see the doc comment), so both readings are
    // reachable from ONE build [[vitars-browser-ab-needs-a-negative-control]].
    let per_byte = crate::module::cmov_u8_tests_each_byte();
    let elem = |o: &Operand, lo: u32, signed: bool| -> Option<String> {
        Some(raw_elem_expr(&format!("{}[{}]", bank_prefix(o.bank)?, o.index as u32), lo, 8, signed))
    };
    for c in 0..4 {
        if !mask[c] {
            continue;
        }
        let lo = c as u32 * 8;
        let test_lo = if per_byte { lo } else { crate::module::cmov_u8_test_byte() * 8 };
        // The test is on the UNSIGNED byte, which is what the form is named for. `LtZero` and
        // `LteZero` therefore need the SIGNED view of that byte, so the comparison means what
        // it says rather than always failing.
        let cond = match test {
            CompareMethod::EqZero => format!("({} == 0u)", elem(s0, test_lo, false)?),
            CompareMethod::NeZero => format!("({} != 0u)", elem(s0, test_lo, false)?),
            CompareMethod::LtZero => format!("({} < 0i)", elem(s0, test_lo, true)?),
            CompareMethod::LteZero => format!("({} <= 0i)", elem(s0, test_lo, true)?),
        };
        let e = format!(
            "select({}, {}, {cond})",
            elem(s2, lo, false)?,
            elem(s1, lo, false)?,
            cond = cond
        );
        body.store_raw_byte(dest, c, &e)?;
    }
    Some(())
}

/// EVERY f32 -> f16 NARROWING THIS CRATE EMITS GOES THROUGH ONE FUNCTION, AND THE MODULE
/// PREAMBLE - NOT THE BODY - DECIDES HOW IT ROUNDS.
///
/// # The defect this exists to fix
/// Every half-precision store used to be spelled `pack2x16float(...)` inline. That builtin
/// lowers to SPIR-V `PackHalf2x16`, **whose rounding mode the language does not specify**, and
/// the device this project is developed on TRUNCATES: `probe-f16round.mjs`, 48 chosen inputs
/// sitting at known places between two representable halves, matched round-toward-zero 48/48
/// and round-to-nearest-even 28/48. The CPU reference rounds to nearest even (checked
/// exhaustively against a third-party oracle over 674,872 values), so every f16 store the
/// recompiler emitted disagreed with it by up to one ULP **in a direction that biases**, and a
/// chain of them drifts. Fragment programs on real titles are 70-90% F16, so this was
/// essentially all fragment arithmetic.
///
/// MEASURED, by making the reference truncate to match: corpus divergences **126 -> 21**, exact
/// **607 -> 834**, 105 cleared and 0 new. That measurement is what says the mode is the cause;
/// the reference was reverted, because adopting an implementation-defined mode as the spec is
/// not a fix.
///
/// It is also a PORTABILITY defect and not only an accuracy one: two devices may lower the same
/// builtin two different ways, so the same title renders differently on each and a desktop
/// number cannot predict the phone's.
///
/// # Why the body calls a function instead of spelling the conversion
/// The emitted body is HASHED AND CACHED - the hash is the identity of a recompiled program -
/// so it must not depend on the device. The body therefore calls [`HALF_LO_FN`]/[`HALF_HI_FN`]/
/// [`HALF_PK_FN`] and the MODULE PREAMBLE, assembled after the adapter is known, supplies the
/// definitions. Both definitions round to nearest even; which one is chosen is a speed
/// question, never a numeric one, and [`half_helper_text`]'s two arms must agree bit for bit.
pub const HALF_LO_FN: &str = "gxp_hlo";

/// The high-half store helper. See [`HALF_LO_FN`].
pub const HALF_HI_FN: &str = "gxp_hhi";

/// The WHOLE-register store helper: both halves at once, the shape [`fold_halves`] produces.
/// See [`HALF_LO_FN`].
pub const HALF_PK_FN: &str = "gxp_hpk";

/// The f32 -> f16 narrowing itself, as a 16-bit pattern in the low half of a `u32`. Every other
/// helper is written in terms of this one, so the rounding mode is stated in ONE place.
///
/// The four arms' WGSL lives in `src/f16rounding/*.wgsl` rather than in Rust string literals,
/// because `probe-f16round.mjs` runs the SHIPPED text on a real device - and a probe that
/// carried its own copy would be measuring a transcription, which is the one thing a probe
/// must not do. Rust `include_str!`s the same bytes the probe reads.
pub const HALF_BITS_FN: &str = "gxp_f16b";

/// The f16 ROUND TRIP - narrow and widen again, leaving an `f32` holding a value the 16-bit
/// register can hold. What [`crate::link`]'s unpacked half-register home rounds through.
pub const HALF_QUANT_FN: &str = "gxp_hq";

/// Whether the device this build talks to offers `shader-f16`, so the preamble may use the
/// language's own narrowing instead of the portable bit arithmetic. Set by the renderer from
/// the adapter ([`set_native_f16`]); OFF until it says so, because `enable f16;` does not
/// compile on a device that was not created with the feature - and OFF is the arm that is
/// correct everywhere.
pub(super) static NATIVE_F16: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

/// Set by the renderer once it knows the device. See [`NATIVE_F16`].
pub fn set_native_f16(on: bool) {
    if NATIVE_F16.swap(on, core::sync::atomic::Ordering::Relaxed) != on {
        crate::bump_emission_epoch();
    }
}

/// Whether the preamble will use the native narrowing. See [`NATIVE_F16`].
pub fn native_f16() -> bool {
    NATIVE_F16.load(core::sync::atomic::Ordering::Relaxed)
}

/// The portable round-to-nearest-even narrowing: no extension, correct on every device.
///
/// Written as the cases the format actually has rather than as bit tricks, because this is the
/// one function whose wrongness would be invisible - it would round *nearly* right and the
/// residue would read as a different defect.
///
/// AND IT IS WRITTEN WITH `select`, NOT `if`. Every case is still computed as the format has
/// it - the normal and the subnormal rounding, then the specials laid over them in the same
/// priority the branches had - but with no control flow, because the helper is inlined at every
/// half store and the browser's shader compiler pays per branch (see `native.wgsl`'s clamp,
/// measured). Checked EXHAUSTIVELY against the branch form over all 2^32 inputs before it
/// replaced it: 0 mismatches.
///
/// * `0x477ff000` is the exact TIE that rounds up out of the f16 range (its 10-bit significand
///   is odd, so ties-to-even carries out of the exponent), which is why the overflow test is
///   `>=`. A finite value that overflows **SATURATES to 65504** rather than becoming an
///   infinity: that is what the guest's hardware does, what the CPU reference models
///   ([`crate::fold::f32_to_f16_bits_saturating`]) and what the corpus differential measured on
///   the device - 200 diverging lanes where the reference held an infinity or a NaN and the GPU
///   repeatedly held 65504. An infinity that arrives as one stays one.
/// * `0x33000000` is 2^-25, the tie between zero and the smallest subnormal half; its
///   significand is even, so it rounds to ZERO and the underflow test is `<`.
/// * A carry out of the rounded significand is left to propagate into the exponent field on its
///   own - which is what turns the largest subnormal into the smallest normal, with no case of
///   its own. It can never carry past 65504, because the saturation test already returned.
pub(super) const HALF_HELPERS_PORTABLE: &str = include_str!("../f16rounding/portable.wgsl");

/// The same helpers over the language's own `f16`, for a device that has the feature.
///
/// The pair form is ONE conversion instruction here rather than two narrowings and a shift,
/// which is why [`fold_halves`] is worth as much as it is: a four-channel 16-bit store is one
/// of these.
///
/// `f16(v)` is the VALUE conversion, a different operation from `pack2x16float` in the language
/// and measured round-to-nearest-even 48/48 by `probe-f16round.mjs` on the same inputs the pack
/// builtin truncated. That is a MEASUREMENT of one device, not a guarantee from the spec, which
/// is why the probe is a CI job and why [`HALF_HELPERS_PORTABLE`] is the default.
///
/// What the language does NOT leave open is that a conversion of an out-of-range value gives an
/// INDETERMINATE result - so the saturation the hardware performs cannot be left to it, and
/// `gxp_f16c` clamps first. `0x477fe000` is 65504, the largest finite half; a value between it
/// and the tie rounds to 65504 anyway, so clamping there changes nothing a round would not.
/// It is a `select`, not an `if`: the helper is inlined at every half store (960 in one skinned
/// vertex program), and a branch per store measured ~20% of that module's pipeline build in
/// Chrome (0.89 s against 1.05-1.18 s) for the same result.
/// The test is two FLOAT comparisons on `abs(v)` - above 65504, at most the largest finite f32 -
/// and both are false for a NaN, so a NaN falls through untouched instead of being clamped into
/// a number, and an infinity (above every finite value) does too. It used to be the same test on
/// the BIT PATTERN (`m > 0x477fe000 && m < 0x7f800000`), which is identical for every input -
/// positive floats order as their bits - but the device's compiler does not see it that way.
/// MEASURED on the phone (PowerVR, salted `pipeline-compile`, the three biggest golf modules):
/// 584/555/502 ms with the bit test, 509/439/421 with the float one (-13..-21%), and
/// `f16-helper-equiv` 0 mismatches over all 2^32 inputs on that device, NaN-lost 0. The upper
/// bound is the largest FINITE f32 rather than infinity because WGSL rejects an infinite
/// constant (`bitcast<f32>(0x7f800000u)` in a constant expression invalidates the module).
///
/// AND THE BITS COME OUT THROUGH `pack2x16float`, WHICH IS THE TRUNCATING BUILTIN THIS
/// WHOLE CHANGE EXISTS TO STOP USING. That is not a contradiction, it is the point: its
/// argument has ALREADY been rounded to a value f16 holds exactly, and every rounding mode
/// agrees on a value that needs no rounding. So the mode stops mattering and the pack becomes a
/// pure bit move.
///
/// The obvious spelling - `bitcast<u32>(vec2<f16>(f16(lo), f16(hi)))` - is what the probe uses
/// and Tint accepts it, but **naga rejects it**: it reads the bitcast as componentwise and
/// types the result `vec2<u16>`, so the mask that follows is a vector-scalar `&` and the module
/// fails validation. The desktop is naga and the browser is Tint, so a form only one of them
/// takes is a module that builds here and refuses there. `every_f16_rounding_arm_parses_and_validates`
/// is what caught it, and is why all three arms are validated on every machine rather than only
/// the one this adapter happens to choose.
pub(super) const HALF_HELPERS_NATIVE: &str = include_str!("../f16rounding/native.wgsl");

/// The two helpers written in terms of [`HALF_BITS_FN`], the same in both arms.
pub(super) const HALF_HELPERS_COMMON: &str = include_str!("../f16rounding/common.wgsl");

/// The NEGATIVE CONTROL arm: `pack2x16float` under the same helper names, which is bit for bit
/// what every build before this one emitted. See [`crate::link::F16_ROUND_ARM`].
pub(super) const HALF_HELPERS_PACK: &str = include_str!("../f16rounding/pack.wgsl");

/// The helper definitions a module needs, in the arm this run is on.
///
/// The text holds every helper; a module splices only
/// the ones it calls, callees with them.
/// The f16 saturation test in the form this build uses - see [`crate::link::F16_FCMP_ARM`]. The
/// `src/f16rounding` texts carry the CLAMP form (what the phone proved): one finite
/// test, and `clamp(v, -65504, 65504)`, which a finite value inside the range
/// clamps to itself. With the arm off the two clamp lines go back to the BIT-pattern test.
///
/// WHY `clamp` AND NOT `sign(v) * 65504` BEHIND TWO COMPARES. The phone's compiler pays for
/// the saturation at every one of the ~250 f16 narrowings a skinned vertex program makes.
/// MEASURED (PowerVR, salted `pipeline-compile`, the three largest golf-title modules, two runs
/// each): the two-compare float form 333-355 ms, this form 277-297 ms (-17..-19%); the bit-test
/// form it replaced was 13-21% dearer again. The saturation value by sign bit alone (`(bits &
/// 0x80000000) | 0x477fe000`) was -12..-20%, so the `sign()` was most of it and the second compare
/// the rest.
pub fn f16_clamp_form(text: &str) -> std::borrow::Cow<'_, str> {
    if crate::link::f16_fcmp_on() {
        return std::borrow::Cow::Borrowed(text);
    }
    std::borrow::Cow::Owned(
        text.replace(
            "  return select(v, clamp(v, -65504.0, 65504.0), abs(v) <= 3.40282346638528859812e+38f);",
            "  let m = bitcast<u32>(v) & 0x7fffffffu;
  return select(v, sign(v) * 65504.0, m > 0x477fe000u && m < 0x7f800000u);",
        )
        .replace(
            "  let c = select(v, clamp(v, vec2<f32>(-65504.0), vec2<f32>(65504.0)), abs(v) <= vec2<f32>(3.40282346638528859812e+38f));",
            "  let m = bitcast<vec2<u32>>(v) & vec2<u32>(0x7fffffffu);
  let c = select(v, sign(v) * 65504.0, (m > vec2<u32>(0x477fe000u)) & (m < vec2<u32>(0x7f800000u)));",
        ),
    )
}

pub(super) fn half_helper_text() -> (String, bool) {
    let (narrow, enable) = match (crate::link::arm(crate::link::F16_ROUND_ARM), native_f16()) {
        (Some("0"), _) => (HALF_HELPERS_PACK, false),
        // `native` / `portable` FORCE an arm, which is what lets the case harnesses check both
        // on one device: the two must agree bit for bit, and only a run of each can say so.
        (Some("native"), _) => (HALF_HELPERS_NATIVE, true),
        (Some("portable"), _) => (HALF_HELPERS_PORTABLE, false),
        (_, true) => (HALF_HELPERS_NATIVE, true),
        (_, false) => (HALF_HELPERS_PORTABLE, false),
    };
    (format!("{}{HALF_HELPERS_COMMON}", f16_clamp_form(narrow)), enable)
}

/// Whether the module's store helpers are the NATIVE arm (`enable f16;` and the language's own
/// narrowing) - the same decision [`half_helper_text`] makes.
pub fn native_f16_arm() -> bool {
    match crate::link::arm(crate::link::F16_ROUND_ARM) {
        Some("0" | "portable") => false,
        Some("native") => true,
        _ => native_f16(),
    }
}

/// Whether this run rounds f16 stores to nearest even - false only under the negative-control
/// arm. Reported by the renderer, because "which rounding mode did this picture use" is not
/// answerable from a screenshot [[vitars-a-device-dump-must-name-its-own-build]].
pub fn f16_round_to_nearest() -> bool {
    crate::link::arm(crate::link::F16_ROUND_ARM) != Some("0")
}

/// `rcp` AND `rsq` WITH THEIR ZEROES AND INFINITIES DECIDED IN INTEGERS.
///
/// The USSE's transcendentals are IEEE at the edges: `rsq(+-0)` is `+-inf` and `rcp(+-inf)` is
/// `+-0`, and a compiled program leans on it - `length = rcp(rsq(x))` is how a vertex program
/// takes a square root, and a zero-length vector goes through `rsq(0) = inf`, `rcp(inf) = 0`.
/// WGSL does not promise either: `inverseSqrt(0)` is an indeterminate value, and an
/// implementation "may assume that overflow, infinities and NaNs are not present". A desktop
/// driver returns the IEEE answer; a phone's need not, and a NaN there rides a varying into the
/// fragment stage. MEASURED on a baseball title's at-bat: two vertex programs drawing into a
/// 960x544 offscreen target take `rsq` of an exact zero at #109 and `rcp` of it at #110.
///
/// `log2(+-0) = -inf`, `log2(+inf) = +inf`, `exp2(-inf) = 0` and `exp2(+inf) = +inf` are the same
/// class, crossed by `pow(x, y) = exp2(y * log2(x))` at `x = 0`: MEASURED in a fighting title's
/// vertex programs (`log` of an all-zero temp at #80 and #106).
///
/// So both edges are tested on the BITS (an integer compare no compiler may fold away as a
/// "cannot happen") and the answer is built from bits too; every other input takes the native
/// op. `VITARS_GXP_IEEE_RCP=0` is the arm back to the bare builtins.
///
/// EVERY INFINITY IS BUILT FROM THE INPUT'S BITS, NEVER A LITERAL. `bitcast<f32>(0x7f800000u)`
/// is a CONST-EXPRESSION, and Tint rejects it ("value inf cannot be represented as 'f32'") while
/// naga accepts it - one such helper failed all 596 corpus modules in Chrome. So `+inf` in is
/// returned as `x` itself, and `-inf` is `0xff800000u | b` where `b` is known to be `+-0`.
pub(super) const IEEE_HELPERS: &str = "fn gxp_rsq(x: f32) -> f32 {
  let b = bitcast<u32>(x);
  return select(inverseSqrt(x), bitcast<f32>(0x7f800000u | (b & 0x80000000u)), (b & 0x7fffffffu) == 0u);
}
fn gxp_rcp(x: f32) -> f32 {
  let b = bitcast<u32>(x);
  let m = b & 0x7fffffffu;
  let r = select(1.0 / x, bitcast<f32>(b & 0x80000000u), m == 0x7f800000u);
  return select(r, bitcast<f32>(0x7f800000u | (b & 0x80000000u)), m == 0u);
}
fn gxp_log2(x: f32) -> f32 {
  let b = bitcast<u32>(x);
  let r = select(log2(x), x, b == 0x7f800000u);
  return select(r, bitcast<f32>(0xff800000u | b), (b & 0x7fffffffu) == 0u);
}
fn gxp_exp2(x: f32) -> f32 {
  let b = bitcast<u32>(x);
  let r = select(exp2(x), x, b == 0x7f800000u);
  return select(r, 0.0, b == 0xff800000u);
}
";

/// The `fn` blocks a helper text spells, as
/// `(name, start, end)` over the text.
fn helper_blocks(text: &str) -> Vec<(&str, usize, usize)> {
    let mut blocks = Vec::new();
    let mut at = 0;
    while let Some(found) = text[at..].find("fn ") {
        let start = at + found;
        if start > 0 && !text[..start].ends_with('\n') {
            at = start + 3;
            continue;
        }
        let name_start = start + 3;
        let Some(paren) = text[name_start..].find('(') else {
            break;
        };
        let name = &text[name_start..name_start + paren];
        let Some(brace) = text[name_start..].find('{') else {
            break;
        };
        let mut depth = 0usize;
        let mut end = text.len();
        for (offset, ch) in text[name_start + brace..].char_indices() {
            match ch {
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        end = name_start + brace + offset + 1;
                        break;
                    }
                }
                _ => {}
            }
        }
        blocks.push((name, start, end));
        at = end;
    }
    blocks
}

/// Whether `text` calls `name` whole: the name before
/// its parenthesis, no identifier character before it,
/// and not its own definition.
fn calls_helper(text: &str, name: &str) -> bool {
    text.match_indices(name).any(|(at, _)| {
        text[at + name.len()..].starts_with('(')
            && !text[..at].ends_with("fn ")
            && (at == 0
                || !text[..at]
                    .chars()
                    .next_back()
                    .is_some_and(|c| c.is_ascii_alphanumeric() || c == '_'))
    })
}

/// The helper blocks `body` calls, their own callees
/// with them, in the helper text's order. Naga keeps
/// an uncalled function in the module, so the driver
/// compiled every helper a spelling carried: the
/// whole IEEE, half and depth blocks rode modules
/// calling one of them.
fn splice_helpers(body: &str, helpers: &str) -> String {
    let blocks = helper_blocks(helpers);
    let mut kept = vec![false; blocks.len()];
    let mut work = body.to_string();
    loop {
        let mut grew = false;
        for (at, (name, start, end)) in blocks.iter().enumerate() {
            if !kept[at] && calls_helper(&work, name) {
                kept[at] = true;
                work.push_str(&helpers[*start..*end]);
                grew = true;
            }
        }
        if !grew {
            break;
        }
    }
    blocks
        .iter()
        .zip(&kept)
        .filter(|(_, kept)| **kept)
        .map(|((_, start, end), _)| &helpers[*start..*end])
        .collect::<Vec<_>>()
        .join("\n")
}

/// `module` with the named helper definitions it
/// never calls removed, callees of a called helper
/// kept. The definitions already stand in the module
/// - the depth helpers ride its declaration - so
/// this is [`splice_helpers`] from the other side.
fn strip_uncalled_helpers(module: String, names: &[&str]) -> String {
    let blocks: Vec<(String, usize, usize)> = helper_blocks(&module)
        .into_iter()
        .filter(|(name, _, _)| names.contains(name))
        .map(|(name, start, end)| (name.to_string(), start, end))
        .collect();
    if blocks.is_empty() {
        return module;
    }
    let mut outside = module.clone();
    for (_, start, end) in blocks.iter().rev() {
        outside.replace_range(*start..*end, "");
    }
    let mut kept = vec![false; blocks.len()];
    loop {
        let mut grew = false;
        for (at, (name, start, end)) in blocks.iter().enumerate() {
            if !kept[at] && calls_helper(&outside, name) {
                kept[at] = true;
                outside.push_str(&module[*start..*end]);
                grew = true;
            }
        }
        if !grew {
            break;
        }
    }
    let mut out = module;
    for ((_, start, end), kept) in blocks.iter().zip(&kept).rev() {
        if !kept {
            out.replace_range(*start..*end, "");
        }
    }
    out
}

/// Give a module the [`IEEE_HELPERS`] its body calls, after its directives. Idempotent.
pub(super) fn add_ieee_helpers(module: String) -> String {
    const NAMES: [&str; 4] = ["gxp_rsq", "gxp_rcp", "gxp_log2", "gxp_exp2"];
    if NAMES.iter().any(|name| module.contains(&format!("fn {name}("))) {
        return strip_uncalled_helpers(module, &NAMES);
    }
    let helpers = splice_helpers(&module, IEEE_HELPERS);
    if helpers.is_empty() {
        return module;
    }
    let mut out = module;
    out.insert_str(crate::link::directives_end(&out), &format!("{helpers}\n"));
    out
}

/// Whether `module` calls any of the f16 helpers, and therefore needs their definitions.
pub(super) fn calls_half_helpers(module: &str) -> bool {
    [HALF_LO_FN, HALF_HI_FN, HALF_PK_FN, HALF_QUANT_FN, HALF_BITS_FN]
        .iter()
        .any(|f| module.contains(&format!("{f}(")))
}

/// Give an assembled module the f16 helper definitions its body calls, and - in the native arm -
/// the `enable f16;` that lets them compile.
///
/// # Why the definitions go after the directives and the `enable` goes at byte zero
/// A WGSL module's `enable`/`requires`/`diagnostic` directives must all precede every
/// declaration. A dual-source fragment pair already carries `enable dual_source_blending;`, so
/// inserting a FUNCTION at byte zero would put that directive after a declaration, the device
/// would refuse the pipeline, and the frame would go black - which is exactly what happened
/// when the rounding helper was first added [[vitars-a-diagnostic-at-debug-is-a-diagnostic-that-does-not-exist]].
/// So the `enable` goes first and the functions go after whatever directives are there.
///
/// Idempotent: a module that already carries the definitions is returned unchanged, so a
/// builder that wraps another builder's output cannot emit them twice.
pub fn add_half_helpers(module: String) -> String {
    // The depth helpers ride the declaration every
    // module carries; the ones this body never calls
    // leave it, the uniform they read staying.
    let module = strip_uncalled_helpers(
        module,
        &["gxp_guest_depth", "gxp_window_position", "gxp_depth_to_window"],
    );
    let module = add_ieee_helpers(module);
    const NAMES: [&str; 7] = [
        HALF_LO_FN,
        HALF_HI_FN,
        HALF_PK_FN,
        HALF_QUANT_FN,
        HALF_BITS_FN,
        "gxp_f16r",
        "gxp_f16c",
    ];
    if NAMES.iter().any(|name| module.contains(&format!("fn {name}("))) {
        return strip_uncalled_helpers(module, &NAMES);
    }
    if !calls_half_helpers(&module) {
        return module;
    }
    let mut out = module;
    let (text, _) = half_helper_text();
    let helpers = splice_helpers(&out, &text);
    let needs_enable = helpers.contains("f16(");
    out.insert_str(crate::link::directives_end(&out), &format!("{helpers}\n"));
    if needs_enable {
        out.insert_str(0, "enable f16;\n");
    }
    out
}

/// The read-modify-write of ONE half of a 16-bit-packed register - the form a half with no
/// partner beside it needs. See [`fold_halves`] for the pair.
pub(super) fn half_stmt(prefix: &str, reg: u32, high: bool, expr: &str, raw: bool) -> String {
    match (high, raw) {
        (false, false) => {
            format!("  {prefix}[{reg}] = {HALF_LO_FN}({prefix}[{reg}], {expr});\n")
        }
        (true, false) => {
            format!("  {prefix}[{reg}] = {HALF_HI_FN}({prefix}[{reg}], {expr});\n")
        }
        (false, true) => format!(
            "  {prefix}[{reg}] = ({prefix}[{reg}] & 0xffff0000u) | ({expr} & 0x0000ffffu);\n"
        ),
        (true, true) => format!(
            "  {prefix}[{reg}] = ({prefix}[{reg}] & 0x0000ffffu) | (({expr} & 0x0000ffffu) << 16u);\n"
        ),
    }
}

/// Whether this instruction's destination shares a register with any of its sources, so the
/// emitted statements must read before they write (see [`Dest`]).
///
/// Deliberately conservative: it compares BANK and register index within the four-register
/// span an operand can address, without modelling which channels each end actually touches.
/// A false positive costs two extra lines of generated WGSL; a false negative is a silent
/// miscompile, and this is exactly the kind of analysis where being clever is how one gets in.
pub(super) fn dest_aliases_source(instr: &Instr) -> bool {
    let Some(dest) = instr.dest.as_ref() else { return false };
    instr.srcs.iter().any(|s| {
        s.bank == dest.bank
            && (s.index as i32 - dest.index as i32).abs() < OPERAND_REGISTER_SPAN
    })
}

/// How many consecutive registers one operand can name: a four-channel F32 vector.
pub(super) const OPERAND_REGISTER_SPAN: i32 = 4;

/// Emit the `VITARS_GXP_PROBE=<bank><idx>@<instr>` snapshot, if this is that instruction.
///
/// Copying the register into locals - rather than having the return expression read the bank
/// array at the end - is the whole point: every interesting intermediate in a lit material is
/// written again further down, so the end value answers a different question than the one asked.
pub(super) fn emit_probe_snapshot(body: &mut String, index: usize, depth: usize) {
    let Some(spec) = crate::module::probe_spec() else { return };
    if spec.at != Some(index) {
        return;
    }
    let pad = "  ".repeat(depth);
    let (bank, i) = (spec.bank.as_str(), spec.index);
    let _ = writeln!(
        body,
        "{pad}_probe0 = {bank}[{i}]; _probe1 = {bank}[{}]; _probe2 = {bank}[{}];          _probe3 = {bank}[{}];",
        i + 1,
        i + 2,
        i + 3
    );
}

/// Emit a WGSL body from a fully-supported IR - the historical fragment entry point. The
/// USSE arithmetic core is identical for vertex and fragment programs, so this simply
/// delegates to [`emit_body`]; only the surrounding module I/O wrapper differs by kind.
pub fn emit_fragment(shader: &Shader) -> Result<String, EmitError> {
    emit_body(shader)
}

/// Emit the scalarised register-file statement body for a shader of EITHER kind. On success
/// returns the statements of a `fn ..._main(...)` the module builder wraps (register banks
/// bound as arrays). Vertex and fragment programs share this exactly - the difference is
/// only which banks are inputs (fragment: pa varyings; vertex: pa attributes) and how the
/// outputs are surfaced (fragment: o0/pa0 colour; vertex: o position + varyings), which the
/// module wrapper handles, not the body.
pub fn emit_body(shader: &Shader) -> Result<String, EmitError> {
    Ok(strip_split_markers(&emit_body_marked(shader)?))
}

/// A WGSL comment naming a TOP-LEVEL instruction boundary in an emitted body, so a module
/// builder can cut the body there. See the emission in [`emit_range`].
/// The prefix must not be a prefix of `link::BANKS_MARKER` (`  //@@GXP_REGISTER_BANKS`):
/// [`strip_split_markers`] drops every line that starts with it, and when the two shared
/// `  //@@` it dropped the bank DECLARATIONS too - a module whose every stage then referred to
/// register arrays that did not exist, which the device refuses, which drops every draw.
pub const SPLIT_MARKER: &str = "  //@@GXP_SPLIT ";

/// The marker line for instruction `index`, as [`emit_body_marked`] writes it - INCLUDING the
/// trailing newline, so a caller searching for it cuts between whole lines.
pub fn split_marker(index: usize) -> String {
    format!("{SPLIT_MARKER}{index}\n")
}

/// Remove every [`SPLIT_MARKER`] line.
///
/// Pre-sized, because this runs on EVERY recompile and the result is within a marker line or two
/// of the input: collecting into a `String` from an iterator of `&str` gets no useful size hint,
/// so it grew from zero and copied the whole text about a dozen times on the way. `emit_body` is
/// 94% of this crate's per-program CPU cost (p50 110 us, max 1.4 ms over a 1,151-blob corpus,
/// `where_the_shader_pipeline_spends_its_cpu_time_per_program`), and it builds the text once and
/// then rebuilds it here - so the copying in this four-line function is a real share of it.
pub fn strip_split_markers(body: &str) -> String {
    let mut out = String::with_capacity(body.len());
    for line in body.lines() {
        if line.starts_with(SPLIT_MARKER) {
            continue;
        }
        out.push_str(line);
        out.push('\n');
    }
    out
}

/// [`emit_body`] with the top-level instruction boundaries still marked.
pub fn emit_body_marked(shader: &Shader) -> Result<String, EmitError> {
    if shader.instrs.is_empty() {
        return Err(EmitError::Empty);
    }
    // Pre-sized from the instruction count rather than grown from zero. Over a 1,151-blob
    // corpus the emitted bodies average about 9 KB, which is roughly a hundred bytes an
    // instruction; a `String` growing from nothing to that copies the whole text a dozen times.
    // The figure is a HINT and nothing depends on it - a program that emits more simply grows
    // once or twice, exactly as before.
    let mut body = String::with_capacity(shader.instrs.len() * 128);
    // THE DERIVATIVE PRELUDE, and why the function needs one.
    //
    // `dpdx`/`dpdy` may only be called from UNIFORM control flow, and a program is entitled to
    // put one inside a branch. The call therefore has to leave the branch, and there is nowhere
    // to put it but the top of the function - so it is emitted here and the branch body reads
    // the temporary. See the hoist in `emit_instr` for the guard that makes that exact.
    let mut prelude = String::new();
    // Track which internal-register lanes (i0..i3 x 4) an earlier instruction has written, so a
    // read of an unwritten internal lane in a FRAGMENT program hard-fails instead of translating
    // garbage: fragment internal registers can be pre-loaded by the texture-coordinate iterators
    // / PDS, which this model does not carry, so an unwritten read is genuinely unmodeled input.
    // A VERTEX program has no such preload - its internal registers are pure zero-initialised
    // scratch - so an unwritten read there is a defined 0.0 (a benign over-read of a padding lane
    // the fragment stage ignores, e.g. moving a computed vec3's absent w into an unused output
    // lane); the guard would wrongly reject those, so it applies to fragment programs only.
    //
    // AND ONLY WHERE THE VALUE IS LIVE. The guard as first written refused on the read
    // ALONE, and that is what dropped fifteen of a football title's twenty-one unrecompilable fragment
    // blobs - a dropped pair means its mesh is ABSENT from the frame. MEASURED over every
    // captured corpus (`undefined_internal_reads_that_are_actually_live`): 57 fragment reads of
    // an unwritten internal lane, and **not one of them is live** - every single one is a
    // channel the program computes and then throws away. The idiom is ordinary: an F32 op
    // writes lane 0 of an internal register, and the F16 conditional move that consumes it
    // carries a two-channel write mask, so the guard counts a read of lane 1 whose destination
    // channel nothing downstream reads (e.g. `frag_9227e300` #11-#15, where the surviving
    // multiply takes `.x` from both operands).
    //
    // So the refusal stands exactly where it earns its keep - an unmodeled pre-load that
    // REACHES THE OUTPUT is still a hard failure, naming the lane - and a dead over-read
    // translates as the zero the vertex path has always given it. This is the same lesson the
    // SA bank already taught: refusing an unwritten scratch register dropped 39 of 40 pairs,
    // and zero was faithful.
    //
    // AND LIVENESS IS PER CHANNEL where the dependence is: a vector MAD into an internal
    // register whose `xyz` are consumed and whose `w` is not reads its `w` sources for nothing
    // (see `live_instructions`).
    let live = live_instructions(shader);
    let guard_internal_reads: &[[bool; 4]] =
        if shader.kind == ProgramKind::Fragment { &live } else { &[] };
    let mut internal_written = [false; INTERNAL_LANES];
    emit_range(
        &mut body,
        shader,
        0,
        shader.instrs.len(),
        shader.instrs.len(),
        guard_internal_reads,
        &mut internal_written,
        &[],
        1,
        &mut prelude,
        None,
        &[],
    )?;
    Ok(format!("{prelude}{body}"))
}

/// Emit instructions `[start, end)`, turning USSE branches into structured WGSL.
///
/// A USSE branch is taken when its predicate holds, so the words it jumps OVER are exactly the
/// ones that execute when the predicate does not - which is a WGSL `if` on the negated
/// condition around the range `[branch+1, target)`. Ranges nest, so this recurses, and `end`
/// bounds how far a nested branch may jump: a target past the enclosing range is a jump out of
/// a block, which no `if` can express.
///
/// `exit` is the instruction index control reaches when THIS range simply runs off its end -
/// which for a then-arm is the if/else MERGE point, not `end`. It is what makes an early exit
/// expressible. A compiler emits
///
///   i:   br c        -> M      (skip the rest of this arm)
///   ...                        the rest of the arm
///   end:                       (the arm's last word, the jump over the else-arm)
///   ...                        the else-arm
///   M:                         the merge
///
/// and a branch to `M` from inside the arm is a jump out of the enclosing block by index, yet
/// it means exactly "stop executing this arm" - because running off the arm's end arrives at
/// `M` anyway. So a target equal to `exit` is rewritten to `end` and structures as an ordinary
/// skip. Anything else past `end` is a genuine jump out and still hard-fails: this rewrite is
/// an identity on the control flow, not a guess about where a branch meant to go.
///
/// Everything that is NOT a properly nested forward skip hard-fails naming itself. A BACKWARD
/// branch is a loop, and a loop cannot be reconstructed by skipping ranges - emitting its body
/// straight-line would run it exactly once, which is a plausible-looking wrong picture rather
/// than a failure. That is the class of silent error this recompiler refuses to make.
///
/// `internal_written` is carried through a conditional block as a UNION rather than being
/// discarded at its end. The guard it feeds asks "does this program ever write the lane it is
/// reading", because an internal lane no instruction writes is a PDS/iterator preload this model
/// does not carry; it is not a path-sensitive definite-assignment analysis. A write under a
/// branch answers that question, so intersecting at the join would reject shaders that are fine.
///
/// `depth` is only the indentation of the generated WGSL.
/// One enclosing conditional region of the body being emitted, innermost LAST.
///
/// Threaded so a DERIVATIVE can be given a uniform gap where it stands - see
/// [`uniform_gap`]. `cond_start` alone says a derivative is inside a block; this says what the
/// block IS, which is what closing and re-entering it needs.
#[derive(Clone, Debug)]
pub(super) struct Enclosing {
    /// The WGSL condition the region's `if` tests, exactly as it was written. Always a read of
    /// a predicate register (`p[n]` / `!p[n]`), so re-testing it is free of side effects - the
    /// gap still checks that nothing has WRITTEN that register since.
    cond: String,
    /// This region is the ELSE arm of that `if`, so re-entering it tests the negation.
    else_arm: bool,
    /// The indentation of the region's own `if` line.
    pad: String,
    /// A `loop`, which cannot be closed and re-entered at all: leaving it would run its
    /// remaining iterations outside the loop. See [`uniform_gap`].
    is_loop: bool,
    /// The instruction index of the region's branch, which names its saved condition `gc<id>`.
    id: usize,
    /// Set by [`uniform_gap`] when it re-entered this region on the SAVED condition: the emitter
    /// then declares `gc<id>` and assigns it just above the region's `if`. Shared by the then-
    /// and else-arm of one `if`; `None` for a loop.
    save: Option<std::rc::Rc<std::cell::Cell<bool>>>,
}

/// Close every enclosing region so control flow is UNIFORM, and re-enter them all - the text
/// either side of a derivative that cannot be hoisted out of its block.
///
/// # Why a gap rather than a hoist
/// `dpdx`/`dpdy` difference a value across the rasteriser's 2x2 quad, so WGSL requires them in
/// uniform control flow. The hoist above handles the common case by computing the derivative
/// ABOVE the block - which is exact only while nothing in the block has rewritten the register
/// it reads. A football title's three world fragment programs compute the value they then
/// difference INSIDE the branch, and for those the hoist reads a different number; they were
/// refused, and a refused pair's mesh is absent from the frame.
///
/// Closing the block, calling the builtin, and re-entering is not a workaround for the
/// restriction - it is what the hardware does. The USSE does not predicate the DIFFERENCING at
/// all: a predicated `dsx` computes the quad derivative from the register file as it stands and
/// only the WRITE-BACK is conditional. In the emitted WGSL the register banks are function-scope
/// `var`s, so in the gap every lane of the quad holds exactly what the hardware's register file
/// would - the branch's value for the lanes that took it, the older value for the lanes that did
/// not - and differencing them there is the same operation. A hoist, by contrast, would compute
/// it as if every lane had taken the branch.
///
/// An enclosing LOOP is not closed (the derivative stays in place - see below). A region whose
/// tested PREDICATE REGISTER was rewritten inside it before this point is re-entered on its
/// SAVED condition: an `if` reads its condition once, at entry, so the value saved there admits
/// exactly the lanes it admitted - where re-reading the register would admit a different set.
pub(super) fn uniform_gap(
    shader: &Shader,
    enclosing: &[Enclosing],
    from: usize,
    index: usize,
    at: usize,
) -> Result<(String, String), EmitError> {
    let blocked = |reason| {
        Err(EmitError::Blocked { index: at, byte_offset: at * 8, reason, raw: shader.instrs[at].raw })
    };
    if enclosing.is_empty() {
        return blocked("a derivative reported as inside a block with no enclosing region to                         cut a uniform gap into");
    }
    // INSIDE A LOOP THE DERIVATIVE STAYS WHERE IT STANDS. A loop cannot be closed and
    // re-entered, and it does not need to be: the hardware differences the quad's register file
    // as it stands at this instruction, iteration by iteration, and an in-place `dpdx` over the
    // function-scope register `var`s is that same operation. What WGSL objects to is only that it
    // cannot PROVE the quad is converged here, so the module turns that one rule's diagnostic off
    // (`diagnostic(off, derivative_uniformity)`, added by `with_derivative_directive` when this
    // marker is present). A loop whose trip count differs across the quad would difference stale
    // lanes on the hardware too. MEASURED need: a fighting title's image-based-lighting filter
    // samples with gradients inside its tap loop, and refusing it left every character unlit.
    if enclosing.iter().any(|e| e.is_loop) {
        return Ok((format!("  {DERIVATIVE_IN_LOOP_MARKER}
"), String::new()));
    }
    // A REWRITTEN PREDICATE IS RE-ENTERED ON THE VALUE IT HAD AT ENTRY.
    //
    // Re-testing a predicate register the region has rewritten would admit a different set of
    // lanes to the rest of the block, so such a region re-enters on its condition SAVED just
    // above its `if` (`gc<id>`, see `Enclosing::save`). A region whose predicate was not written
    // re-tests the register as before, which keeps its WGSL byte-identical. `TestMask` writes a
    // general register, not a predicate, so it never counts. MEASURED need: a beach title's
    // on-screen button prompt is drawn by a fragment program whose derivative follows a VTST of
    // the very predicate its block branches on; refused, the pair was dropped and the prompt
    // never appeared. A condition this cannot read as one predicate register counts as
    // rewritten whenever ANY predicate is written - saving it is exact either way.
    let hi = index.min(shader.instrs.len());
    let written: Vec<u8> = shader.instrs[from.min(hi)..hi]
        .iter()
        .filter_map(|i| match i.op {
            Op::Test { pdst, .. } => Some(pdst),
            _ => None,
        })
        .collect();
    let mut close = String::new();
    let mut reopen = String::new();
    for e in enclosing.iter().rev() {
        let _ = writeln!(close, "{}}}", e.pad);
    }
    for e in enclosing {
        let rewritten = match predicate_read(&e.cond) {
            Some(p) => written.contains(&p),
            None => !written.is_empty(),
        };
        let cond = if rewritten {
            let Some(save) = &e.save else {
                return blocked("a derivative inside a region whose condition is rewritten and cannot be                         saved - the block cannot be re-entered on the same condition");
            };
            save.set(true);
            format!("gc{}", e.id)
        } else {
            e.cond.clone()
        };
        let c = if e.else_arm { format!("!({cond})") } else { cond };
        let _ = writeln!(reopen, "{}if ({c}) {{", e.pad);
    }
    Ok((close, reopen))
}

/// The predicate register an enclosing region's condition reads - `p[n]` or `!p[n]`, the only
/// two forms a branch condition is written in - or `None` for anything else.
pub(super) fn predicate_read(cond: &str) -> Option<u8> {
    cond.strip_prefix('!').unwrap_or(cond).strip_prefix("p[")?.strip_suffix(']')?.parse().ok()
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_range(
    body: &mut String,
    shader: &Shader,
    start: usize,
    end: usize,
    exit: usize,
    guard_internal_reads: &[[bool; 4]],
    internal_written: &mut [bool; INTERNAL_LANES],
    loops: &[(usize, usize)],
    depth: usize,
    prelude: &mut String,
    // `cond_start`: the instruction at which the OUTERMOST enclosing conditional region begins,
    // or `None` at the top level. A derivative hoisted out of a block is placed immediately
    // above that region, so this is where the "was the source written in between" check starts.
    cond_start: Option<usize>,
    // The conditional regions this range is INSIDE, outermost first - what a derivative that
    // cannot be hoisted needs in order to close them and re-enter. See [`uniform_gap`].
    enclosing: &[Enclosing],
) -> Result<(), EmitError> {
    let mut index = start;
    while index < end {
        // A TOP-LEVEL instruction boundary, named by index. It is a comment, so it costs the
        // emitted shader nothing, and [`strip_split_markers`] removes it for every caller but
        // the one that wants it - the dual-source module builder, which cuts the body in two
        // here (see [`split_marker`]). Only depth 1 is marked because only a top-level boundary
        // is a place a body can be CUT: a position inside an `if` or a loop would put the brace
        // on one side of the cut and its match on the other.
        if depth == 1 {
            let _ = writeln!(body, "{SPLIT_MARKER}{index}");
        }
        // A loop is recognised by its BACK EDGE, and the instruction the back edge lands on is
        // this one - so the check belongs here, before the instruction is emitted as ordinary
        // straight-line code.
        // `loops` holds the enclosing loops, innermost last. A back edge to an enclosing
        // head is that loop's own edge, not a new loop starting here.
        match back_edge_to(shader, index).filter(|&tail| loops.iter().all(|&(_, t)| t != tail)) {
            Some(tail) if tail >= end => {
                return Err(EmitError::Blocked {
                    index: tail,
                    byte_offset: tail * 8,
                    reason: "0xF8 BR: a loop body extends past its enclosing block",
                    raw: shader.instrs[tail].raw,
                });
            }
            Some(tail) => {
                emit_loop(
                    body,
                    shader,
                    index,
                    tail,
                    guard_internal_reads,
                    internal_written,
                    loops,
                    depth,
                    prelude,
                    cond_start,
                    enclosing,
                )?;
                index = tail + 1;
                continue;
            }
            None => {}
        }
        let instr = &shader.instrs[index];
        let byte_offset = index * 8;
        if let Some(reason) = instr.blocked {
            return Err(EmitError::Blocked { index, byte_offset, reason, raw: instr.raw });
        }
        let Op::Branch { rel } = instr.op else {
            // `guard_internal_reads` is empty for a vertex program (no guard at all) and
            // otherwise the per-instruction, per-channel liveness mask: an undefined read whose
            // result reaches nothing is translated, not refused. See `emit_body_marked`.
            if let Some(&live) = guard_internal_reads.get(index)
                && live.iter().any(|&l| l)
            {
                check_internal_reads(instr, index, byte_offset, internal_written, live)?;
            }
            emit_instr(body, instr, index, byte_offset, shader.kind, shader, prelude, cond_start, enclosing)?;
            emit_probe_snapshot(body, index, depth);
            record_internal_writes(instr, internal_written);
            index += 1;
            continue;
        };
        let blocked = |reason| Err(EmitError::Blocked { index, byte_offset, reason, raw: instr.raw });
        let target = index as i64 + rel as i64;
        // Loop exits and continues. A branch to an ancestor loop's head or exit
        // sets a flag and breaks the inner loop; `emit_loop` acts on it outside.
        let loop_stmt = match loops.last().copied() {
            Some((head, _)) if target == head as i64 => Some("continue;".to_string()),
            Some((_, tail)) if target == tail as i64 + 1 && target > end as i64 => {
                Some("break;".to_string())
            }
            Some((head, _)) => loops[..loops.len() - 1].iter().find_map(|&(dest, dest_tail)| {
                if target == dest as i64 {
                    Some(format!("lc{head}_{dest} = true; break;"))
                } else if target == dest_tail as i64 + 1 && target > end as i64 {
                    Some(format!("lb{head}_{dest} = true; break;"))
                } else {
                    None
                }
            }),
            None => None,
        };
        if let Some(stmt) = loop_stmt {
            let taken = match instr.pred {
                Predicate::Always => None,
                Predicate::IfP(n) => Some(format!("p[{n}]")),
                Predicate::IfNotP(n) => Some(format!("!p[{n}]")),
                Predicate::Raw(_) => {
                    return blocked("0xF8 BR carries an unresolved predicate encoding")
                }
            };
            let pad = "  ".repeat(depth);
            match taken {
                Some(c) => {
                    let _ = writeln!(body, "{pad}if ({c}) {{ {stmt} }}");
                    index += 1;
                }
                None => {
                    let _ = writeln!(body, "{pad}{stmt}");
                    index = end;
                }
            }
            continue;
        }
        if target <= index as i64 {
            return blocked("0xF8 BR jumps backward - a USSE loop is not reconstructed");
        }
        // A branch to this range's own exit point stops the range, which `end` already is.
        // See the `exit` note above: this is a re-indexing of the same control flow, not a
        // reinterpretation of it.
        let early_exit = target > end as i64 && target == exit as i64;
        if target > end as i64 && !early_exit {
            return blocked("0xF8 BR jumps out of its enclosing block - not structurable");
        }
        let target = if early_exit { end } else { target as usize };
        // The skipped range is what runs when the branch is NOT taken. An UNCONDITIONAL branch
        // therefore always skips it: the range is unreachable and emitting nothing for it is
        // exact. (This is the shape a compiler emits for the `else` arm's jump over the `then`
        // arm's tail, so it is not an oddity.)
        let cond = match instr.pred {
            Predicate::Always => None,
            Predicate::IfP(n) => Some(format!("!p[{n}]")),
            Predicate::IfNotP(n) => Some(format!("p[{n}]")),
            Predicate::Raw(_) => {
                return blocked("0xF8 BR carries an unresolved predicate encoding")
            }
        };
        let conditional = cond.is_some();
        let pad = "  ".repeat(depth);
        // IF/ELSE. When the last word of the skipped range is itself an UNCONDITIONAL forward
        // branch past `target`, that word is not part of the guarded body - it is the `then`
        // arm's jump over the `else` arm, which is exactly how a compiler lays an if/else out:
        //
        //   i:   br cond -> T        (skip the then-arm)
        //   i+1..T-2:                the then-arm
        //   T-1: br       -> E       (jump over the else-arm)
        //   T..E-1:                  the else-arm
        //   E:                       the merge point
        //
        // Recovering it matters beyond tidiness: without it the inner branch reads as a jump out
        // of its enclosing block and the whole pair falls back to fixed-function. Both of a
        // retail title's menu fragment programs are this shape.
        // An early exit has no else-arm to recover: its `target - 1` is just the last word of
        // the arm being cut short, not a compiler's jump over an alternative.
        //
        // THE MERGE CAN LIE OUTSIDE THIS RANGE, and refusing that is what blocked a whole
        // title's world. An if / else-if CHAIN compiles to arms that each end in a jump to the
        // chain's ONE merge point, so the inner arms' jumps target a word past their own
        // enclosing range's end:
        //
        //   28: br !p -> 64     30: br p -> 58     32: br p -> 51     34: br p -> 44
        //   36: br !p -> 64   37..42: arm A   43: br -> 64
        //   44..49: arm B     50: br -> 64
        //   51..56: arm C     57: br -> 64      58..63: arm D      64: the merge
        //
        // `e` is that merge and it is this range's own `exit`, which is the same statement as
        // "control leaves this range and arrives there" - so the arm is structurable after all.
        // What the range can CONTAIN still stops at `end`, so the else-arm's text is clamped to
        // it while its exit stays the true merge: ending the range IS the jump. Without this the
        // chain read as an arm jumping out of its block, the pair fell back to fixed-function,
        // and the title's terrain, characters and props were painted flat.
        let else_arm = (!early_exit && target > index + 1)
            .then(|| &shader.instrs[target - 1])
            .and_then(|last| match (last.op, last.pred) {
                (Op::Branch { rel: r }, Predicate::Always) => {
                    let e = (target - 1) as i64 + r as i64;
                    (e > target as i64
                        && (e <= end as i64 || e == exit as i64)
                        && last.blocked.is_none())
                    .then_some(e as usize)
                }
                _ => None,
            });
        // Where the else-arm's TEXT stops (never past this range), as against where control
        // goes when it runs off that text (`else_arm`, the merge).
        let else_end = else_arm.map(|e| e.min(end));
        match cond {
            // An unconditional branch always skips its range: that range is unreachable and
            // emitting nothing for it is exact, not a dropped instruction.
            None => {}
            Some(c) => {
                let then_end = if else_arm.is_some() { target - 1 } else { target };
                // Where the then-arm arrives when it runs off its end: the merge if this is an
                // if/else, otherwise the branch target - and, when the target was clamped as an
                // early exit, this whole range's own exit.
                let then_exit =
                    else_arm.unwrap_or(if early_exit { exit } else { target });
                // THE ARMS ARE BUFFERED so anything they HOIST can be written ABOVE the
                // `if`. A derivative may only be called from uniform control flow, and the
                // first uniform point outside this block is the line before it - see the
                // hoist in `emit_instr`. A block nested inside another one hoists all the way
                // out to the outermost, which is where `cond_start` points.
                let mut arms = String::new();
                let mut block_prelude = String::new();
                let inner_start = cond_start.or(Some(index + 1));
                let save = std::rc::Rc::new(std::cell::Cell::new(false));
                {
                    let inner: &mut String =
                        if cond_start.is_some() { &mut *prelude } else { &mut block_prelude };
                    let _ = writeln!(arms, "{pad}if ({c}) {{");
                    // This range's own regions plus the arm being emitted, so an instruction
                    // inside it knows every block it would have to leave.
                    let mut inner_then: Vec<Enclosing> = enclosing.to_vec();
                    inner_then.push(Enclosing {
                        cond: c.clone(),
                        else_arm: false,
                        pad: pad.clone(),
                        is_loop: false,
                        id: index,
                        save: Some(save.clone()),
                    });
                    let mut inner_else: Vec<Enclosing> = enclosing.to_vec();
                    inner_else.push(Enclosing {
                        cond: c.clone(),
                        else_arm: true,
                        pad: pad.clone(),
                        is_loop: false,
                        id: index,
                        save: Some(save.clone()),
                    });
                    emit_range(
                        &mut arms,
                        shader,
                        index + 1,
                        then_end,
                        then_exit,
                        guard_internal_reads,
                        internal_written,
                        loops,
                        depth + 1,
                        inner,
                        inner_start,
                        &inner_then,
                    )?;
                    match else_arm {
                        None => {
                            let _ = writeln!(arms, "{pad}}}");
                        }
                        Some(e) => {
                            let _ = writeln!(arms, "{pad}}} else {{");
                            emit_range(
                                &mut arms,
                                shader,
                                target,
                                else_end.unwrap_or(e),
                                e,
                                guard_internal_reads,
                                internal_written,
                                loops,
                                depth + 1,
                                inner,
                                inner_start,
                                &inner_else,
                            )?;
                            let _ = writeln!(arms, "{pad}}}");
                        }
                    }
                }
                // A gap re-entered this region on its SAVED condition (see [`uniform_gap`]):
                // declare it where the gap stands - the outermost block's prelude, which is the
                // scope every gap closes to - and set it as control enters the `if`.
                if save.get() {
                    let decl = format!("{pad}var gc{index}: bool;\n");
                    if cond_start.is_some() {
                        prelude.push_str(&decl);
                    } else {
                        block_prelude.push_str(&decl);
                    }
                    arms = format!("{pad}gc{index} = {c};\n{arms}");
                }
                body.push_str(&block_prelude);
                body.push_str(&arms);
            }
        }
        // An unconditional branch consumes only its own skip; a conditional one that recovered
        // an else-arm has emitted through to the merge point.
        index = match (conditional, else_end) {
            (true, Some(e)) => e,
            _ => target,
        };
    }
    Ok(())
}

/// The back edge of a loop whose HEAD is `head`: the index of a branch that jumps back to
/// exactly `head`.
///
/// The search covers the WHOLE instruction stream rather than the range being emitted, because
/// a back edge that lands outside that range still makes `head` a loop head - one whose body
/// leaves the enclosing block, which is irreducible. Finding it here is what lets the caller
/// say so; searching only the range would meet the same branch later as a bare backward jump
/// and report the wrong cause.
///
/// When more than one branch targets `head` the LAST is taken as the back edge, so a `continue`
/// earlier in the body falls inside the loop region rather than cutting it short. [`emit_loop`]
/// then checks that what it found really is a single-entry, single-exit region, and hard-fails
/// if it is not - this only proposes the region.
pub(super) fn back_edge_to(shader: &Shader, head: usize) -> Option<usize> {
    (head..shader.instrs.len()).rev().find(|&t| {
        matches!(shader.instrs[t].op, Op::Branch { rel } if t as i64 + rel as i64 == head as i64)
    })
}

/// Emit `[head, tail]` - a USSE loop whose back edge is the branch at `tail` - as a WGSL `loop`.
///
/// # What the hardware does and what this writes
/// The compiler lays a loop out as a body ending in a branch back to its first word, with the
/// exit as a forward branch out of the body:
///
/// ```text
///   head:   the test that computes the loop condition
///   head+1: br !cond -> tail+1        (leave)
///   ...     the body
///   tail:   br       -> head          (go round again)
///   tail+1: the instruction after the loop
/// ```
///
/// which is exactly a WGSL `loop { ... }` whose exit branches become `break`. Nothing is
/// reordered and no condition is re-derived: the body is emitted by the same [`emit_range`]
/// that emits straight-line code, with this loop added to `loops` so a branch to the
/// instruction after it becomes the `break` it already is.
///
/// A CONDITIONAL back edge (`br cond -> head`) means "go round again if cond", so falling out
/// of the WGSL body must break when it does not hold - the negated form, written after the
/// body.
///
/// # What is checked, and why each check is not optional
/// A `loop` is only equivalent to the original control flow if the region is single-entry and
/// its only way out is the exit. All three are verified over the WHOLE instruction stream
/// rather than the enclosing range, because a branch from outside the range can reach into it
/// just as easily as one inside:
///
///  * every backward branch in the region is the back edge, a `continue` to this head, or
///    the back edge of a properly contained nested loop. Any other one is a second loop
///    sharing this body, which a single `loop` cannot express.
///  * every branch in the region targets `[head, tail + 1]` or an ancestor loop's head or
///    exit. A jump anywhere else leaves the loop for somewhere `break` does not mean.
///  * no branch from OUTSIDE the region targets STRICTLY INSIDE it. A jump into the middle of
///    a loop body is a second entry, and a `loop` has one.
///
/// Every failure hard-fails naming itself rather than emitting the body straight-line - running
/// a loop once is the plausible-looking wrong picture this recompiler exists to refuse.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_loop(
    body: &mut String,
    shader: &Shader,
    head: usize,
    tail: usize,
    guard_internal_reads: &[[bool; 4]],
    internal_written: &mut [bool; INTERNAL_LANES],
    loops: &[(usize, usize)],
    depth: usize,
    prelude: &mut String,
    cond_start: Option<usize>,
    enclosing: &[Enclosing],
) -> Result<(), EmitError> {
    let parent = loops.last().copied();
    let back = &shader.instrs[tail];
    let blocked = |reason| {
        Err(EmitError::Blocked { index: tail, byte_offset: tail * 8, reason, raw: back.raw })
    };
    if let Some(reason) = back.blocked {
        return Err(EmitError::Blocked { index: tail, byte_offset: tail * 8, reason, raw: back.raw });
    }
    for (at, instr) in shader.instrs.iter().enumerate() {
        let Op::Branch { rel } = instr.op else { continue };
        let target = at as i64 + rel as i64;
        if (head..=tail).contains(&at) {
            if target <= at as i64 && at != tail {
                // A branch back to this head is a continue; a branch back to a head
                // strictly inside whose own back edge is contained here is a nested
                // loop. Anything else is a second loop sharing this body.
                let nested = target > head as i64
                    && back_edge_to(shader, target as usize)
                        .is_some_and(|t| at <= t && t <= tail);
                let ancestor_continue = loops.iter().any(|&(h, _)| target == h as i64);
                if target != head as i64 && !nested && !ancestor_continue {
                    return Err(EmitError::Blocked {
                        index: at,
                        byte_offset: at * 8,
                        reason: "0xF8 BR: a second backward branch inside a loop body",
                        raw: instr.raw,
                    });
                }
            }
            let ancestor_target = loops
                .iter()
                .any(|&(h, t)| target == h as i64 || target == t as i64 + 1);
            if (target < head as i64 || target > tail as i64 + 1) && !ancestor_target {
                return blocked("0xF8 BR: a loop body branches somewhere that is neither inside \
                                the loop nor its exit");
            }
        } else if target > head as i64 && target <= tail as i64 {
            return blocked("0xF8 BR: a branch from outside jumps into the middle of a loop body");
        }
    }
    // The condition under which the back edge is TAKEN - i.e. the loop goes round again - so
    // the WGSL body breaks on its negation.
    let repeat = match back.pred {
        Predicate::Always => None,
        Predicate::IfP(n) => Some(format!("!p[{n}]")),
        Predicate::IfNotP(n) => Some(format!("p[{n}]")),
        Predicate::Raw(_) => return blocked("0xF8 BR carries an unresolved predicate encoding"),
    };
    let pad = "  ".repeat(depth);
    // Cross-loop flags, one per ancestor this body branches to. The flag names
    // its destination so `emit_loop` can propagate it level by level.
    let targets: Vec<i64> = shader.instrs[head..=tail]
        .iter()
        .enumerate()
        .filter_map(|(i, instr)| match instr.op {
            Op::Branch { rel } => Some((head + i) as i64 + rel as i64),
            _ => None,
        })
        .collect();
    let cross: Vec<(usize, bool, bool)> = loops
        .iter()
        .filter_map(|&(dest, dest_tail)| {
            let brk = targets.contains(&(dest_tail as i64 + 1));
            let cont = targets.contains(&(dest as i64));
            (brk || cont).then_some((dest, brk, cont))
        })
        .collect();
    // Buffered for the reason the branch arms are: a derivative hoisted out of the body has to
    // land ABOVE the loop, where control flow is still uniform.
    let mut arms = String::new();
    for &(dest, brk, cont) in &cross {
        if brk {
            let _ = writeln!(arms, "{pad}var lb{head}_{dest}: bool = false;");
        }
        if cont {
            let _ = writeln!(arms, "{pad}var lc{head}_{dest}: bool = false;");
        }
    }
    let mut block_prelude = String::new();
    let inner_start = cond_start.or(Some(head));
    // A LOOP is an enclosing region a derivative cannot cut a uniform gap into: closing it
    // would run the rest of its iterations outside it. Recorded as one so the refusal names
    // the loop rather than emitting something the hardware does not do.
    let inner_encl: Vec<Enclosing> = enclosing
        .iter()
        .cloned()
        .chain([Enclosing { cond: String::new(), else_arm: false, pad: pad.clone(), is_loop: true, id: head, save: None }])
        .collect();
    {
        let inner: &mut String =
            if cond_start.is_some() { &mut *prelude } else { &mut block_prelude };
        let _ = writeln!(arms, "{pad}loop {{");
        emit_range(
            &mut arms,
            shader,
            head,
            tail,
            tail,
            guard_internal_reads,
            internal_written,
            &loops
                .iter()
                .copied()
                .chain([(head, tail)])
                .collect::<Vec<_>>(),
            depth + 1,
            inner,
            inner_start,
            &inner_encl,
        )?;
    }
    body.push_str(&block_prelude);
    body.push_str(&arms);
    if let Some(c) = repeat {
        let _ = writeln!(body, "{pad}  if ({c}) {{ break; }}");
    }
    let _ = writeln!(body, "{pad}}}");
    for &(dest, brk, cont) in &cross {
        // The destination is the parent: act on it here. Otherwise hand the
        // flag to the parent loop and break out to it.
        let (on_break, on_continue) = match parent {
            Some((parent_head, _)) if dest == parent_head => {
                ("break;".to_string(), "continue;".to_string())
            }
            Some((parent_head, _)) => (
                format!("lb{parent_head}_{dest} = true; break;"),
                format!("lc{parent_head}_{dest} = true; break;"),
            ),
            None => unreachable!("a cross flag names an ancestor, so a parent exists"),
        };
        if brk {
            let _ = writeln!(body, "{pad}if (lb{head}_{dest}) {{ {on_break} }}");
        }
        if cont {
            let _ = writeln!(body, "{pad}if (lc{head}_{dest}) {{ {on_continue} }}");
        }
    }
    Ok(())
}

/// The source channels an instruction actually reads: a dot sums channels `0..components`
/// regardless of the destination mask; every other wired op reads source channel `c` only
/// where it writes destination channel `c`.
pub(super) fn read_channels(instr: &Instr) -> [bool; 4] {
    match instr.op {
        Op::Dot { components } => {
            let n = (components as usize).clamp(1, 4);
            [0 < n, 1 < n, 2 < n, 3 < n]
        }
        // A texture sample reads only its coordinate components (not the full write mask,
        // which covers the 4-channel RESULT), so the internal-read guard checks only those.
        Op::Tex { coords, .. } | Op::TexGather { coords, .. } => {
            let n = (coords as usize).clamp(1, 4);
            [0 < n, 1 < n, 2 < n, 3 < n]
        }
        // A memory load's only source is a scalar ADDRESS - one lane, whatever its
        // destination spans. Its write mask is explicitly not meaningful (the written span is
        // `elements` consecutive registers), so taking the mask as the read count claims the
        // three registers ABOVE the pointer are read too. That is how a pointer sitting near
        // the top of the SA bank made a program look like it read past its uniform buffer.
        Op::MemLoad { .. } | Op::LocalLoad { .. } | Op::LocalStore { .. } | Op::MemStore { .. } => {
            [true, false, false, false]
        }
        _ => instr.write_mask,
    }
}

/// Which instructions of `shader` produce a value that REACHES ITS OUTPUT, by a backward walk
/// over the register file. Used by the undefined-internal-lane guard, which must fire on an
/// unmodeled input that is really consumed and stay silent on one the program throws away.
///
/// The walk is deliberately conservative in three places:
///
/// * A shader carrying a BACKWARD branch - a loop - is reported entirely live. The walk is a
///   single backward pass, which is exact only while every control-flow edge goes FORWARD (the
///   linear order is then a topological order of the CFG, so every reader is visited before
///   what it reads). A back edge breaks that: a read ABOVE a write can be reached AFTER it.
/// * A CONDITIONAL instruction's write does not KILL the lane it writes. A write that may not
///   execute does not redefine anything on the path where it is skipped, so an earlier write to
///   the same lane can still be the value a later read sees - and calling that earlier write
///   dead would silence a refusal that is owed. (This is the same "on EVERY path" distinction
///   `link::conditionally_executed` was written for.)
/// * An instruction with no destination is live by definition - a sideways effect this model
///   does not name must not be optimised away on the strength of not being named. A write to
///   the OUTPUT bank is live unless an unconditional write further down replaces that lane
///   first: the end of the program reads every output, and nothing else is special about it.
///
/// # Why "any branch at all is live" was not good enough
/// That was the original rule, and it was fine while every program it had to judge was
/// branch-free. It is not fine now: three of a football title's world fragment programs carry a
/// derivative inside a branch AND an undefined internal-lane read, and the blanket rule made the
/// second one live by fiat - so the pair stayed dropped for a reason nothing had measured. A
/// forward-branching program gets the ordinary answer; only a loop keeps the blanket one.
///
/// This decides only whether to REFUSE. It never removes an instruction: every instruction is
/// still emitted, so a wrong answer here cannot change what the shader computes.
///
/// # Per CHANNEL, where the channel is the unit of the dependence
/// The answer is a mask per instruction - which of its channels produce a value something
/// consumes - because "this instruction is live" is not "every channel it reads matters". A
/// [`channelwise`] operation (channel `c` of the result depends on channel `c` of each source
/// and nothing else) gets its own per-channel answer, and only its live channels' reads are
/// wanted from the instructions above. Every other instruction is whole: all channels live or
/// none, and its reads are every channel [`read_channels`] names.
///
/// This was once confined to INTERNAL destinations, because the walk keyed a lane as
/// `index + channel` - a register for an F32 view and HALF of one for an F16 view - and only the
/// internal bank (one 32-bit lane per channel at any precision) made that exact. The keys are
/// now register HALVES placed by the emitter's own rules ([`dest_live_keys`], [`src_live_keys`]),
/// which is exact in every bank, so the per-channel answer applies in every bank. MEASURED need:
/// a shooter's world fragments write a four-channel F16 MAD into PA whose `w` reads an unwritten
/// internal lane and feeds only a `w` the final multiply replaces with the constant 1 - 37 of
/// its fragment programs were refused for that lane.
///
/// MEASURED: one title's deferred-lighting program rotates a normal into world space as three
/// F16 MADs into internal registers - `i1.xyz = row0 * n.x`, then `i1 = n.y * row1 + i1` and
/// `i0 = n.z * row2 + i1` with FOUR-channel masks - and packs only `i0.xyz` onward. The `w`
/// channel of the two accumulating MADs reads `i1.w`, which nothing ever wrote; at instruction
/// granularity the MAD is live (its `xyz` are) and the guard refused the whole program over a
/// lane whose only consumer is a channel nothing reads.
pub(super) fn live_instructions(shader: &Shader) -> Vec<[bool; 4]> {
    let n = shader.instrs.len();
    let backward_branch = shader.instrs.iter().enumerate().any(|(i, instr)| {
        matches!(instr.op, Op::Branch { rel } if i as i64 + rel as i64 <= i as i64)
    });
    if backward_branch {
        return vec![[true; 4]; n];
    }
    let conditional = crate::link::conditionally_executed(shader);
    let mut wanted: std::collections::BTreeSet<LiveKey> = Default::default();
    // OUTPUT halves an unconditional write BELOW has replaced with nothing reading them in
    // between. The end of the program reads every output, so an output write is live unless its
    // lane is in here: `o0 = a; ...; o0.w = b` makes the first write's `w` dead exactly as a
    // temp's would be. MEASURED: a shooter's world fragments accumulate `o0.xyzw` from an F16
    // MAD whose `w` reads an internal lane nothing wrote, and then overwrite `o0.w` with the
    // alpha - refused as an undefined read while the frame could never see it.
    let mut dead_out: std::collections::BTreeSet<LiveKey> = Default::default();
    let mut live = vec![[false; 4]; n];
    for i in (0..n).rev() {
        let instr = &shader.instrs[i];
        if matches!(instr.op, Op::Nop) {
            continue;
        }
        // Which of this instruction's channels a later read wants.
        let mut channels = [false; 4];
        match instr.dest.as_ref() {
            // No destination named: this model cannot say what it produces, so it stays.
            None => channels = [true; 4],
            Some(d) => {
                let is_out = matches!(d.bank, Bank::Output);
                for c in 0..4 {
                    if instr.write_mask[c]
                        && dest_live_keys(instr, d, c)
                            .iter()
                            .any(|k| wanted.contains(k) || (is_out && !dead_out.contains(k)))
                    {
                        channels[c] = true;
                    }
                }
                // Redefined here, so reads BELOW this point no longer keep the lane live
                // above it - but ONLY if this write happens on every path. A conditional write
                // leaves the older value in place wherever it is skipped.
                if channels.iter().any(|&l| l) && !conditional.get(i).copied().unwrap_or(true) {
                    for c in 0..4 {
                        if instr.write_mask[c] {
                            for k in dest_live_keys(instr, d, c) {
                                wanted.remove(&k);
                                if is_out {
                                    dead_out.insert(k);
                                }
                            }
                        }
                    }
                }
            }
        }
        if !channels.iter().any(|&l| l) {
            continue;
        }
        let per_channel = channelwise(instr.op);
        // The channels whose reads this instruction makes: its live ones when the dependence is
        // per channel, otherwise every channel it reads at all - a DOT reads all of its
        // components into the one channel it writes, so the write mask does not say which. The
        // live set is narrowed to the channels it reads, so an instruction with no destination
        // (all four live) claims no read it does not make.
        let all_reads = read_channels(instr);
        let reads = if per_channel { std::array::from_fn(|c| channels[c] && all_reads[c]) } else { all_reads };
        live[i] = if per_channel { reads } else { [true; 4] };
        for src in &instr.srcs {
            for c in 0..4 {
                if reads[c] {
                    wanted.extend(src_live_keys(instr, src, c));
                }
            }
        }
    }
    live
}

/// One HALF of one register in one bank - the unit [`live_instructions`] tracks.
///
/// A half and not a register because an F16 operand's channel is half a register
/// (`read_lane`'s `Prec::F16` arm): keying by `index + channel`, as this walk once did, made
/// an F16 channel `c` and an F32 channel `c` the same key while naming different storage, which
/// is why per-channel liveness was confined to the internal bank (whose lanes are whole
/// registers at any precision). Halves make the key the storage itself at every precision.
pub(super) type LiveKey = (u8, u32, u8);

pub(super) fn live_bank(b: Bank) -> u8 {
    match b {
        Bank::Temp => 0,
        Bank::PrimaryAttr => 1,
        Bank::SecondaryAttr => 2,
        Bank::Internal => 3,
        Bank::Output => 4,
        _ => 5,
    }
}

/// The halves destination channel `c` of `instr` writes. The placement is the emitter's own:
/// an internal register is a whole lane per channel (`bank_prec`); a raw packed integer result
/// follows [`Instr::dest_raw_packed_bits`]; otherwise [`Prec::of`] - an F16 channel is half `c & 1`
/// of register `index + c / 2`, a packed-byte channel is byte `c` of `index` (so half `c / 2`),
/// and an F32 channel is all of register `index + c`.
pub(super) fn dest_live_keys(instr: &Instr, d: &Operand, c: usize) -> Vec<LiveKey> {
    let (b, idx, c32) = (live_bank(d.bank), u32::from(d.index), c as u32);
    let whole = |r: u32| vec![(b, r, 0), (b, r, 1)];
    if matches!(d.bank, Bank::Internal) {
        return whole(idx + c32);
    }
    match instr.dest_raw_packed_bits() {
        Some(16) => return vec![(b, idx + c32 / 2, (c32 & 1) as u8)],
        Some(8) => return vec![(b, idx, (c32 / 2) as u8)],
        _ => {}
    }
    match Prec::of(instr) {
        Prec::F16 => vec![(b, idx + c32 / 2, (c32 & 1) as u8)],
        Prec::Fx8 => vec![(b, idx, (c32 / 2) as u8)],
        Prec::F32 => whole(idx + c32),
    }
}

/// The halves source channel `c` of `src` reads - [`Instr::source_register`], the linker's read
/// model, except in the internal bank, whose lanes are whole registers at any precision.
pub(super) fn src_live_keys(instr: &Instr, src: &Operand, c: usize) -> Vec<LiveKey> {
    let b = live_bank(src.bank);
    if matches!(src.bank, Bank::Internal) {
        let sel = src.swizzle[c];
        return if sel > 3 { Vec::new() } else { vec![(b, u32::from(src.index) + u32::from(sel), 0), (b, u32::from(src.index) + u32::from(sel), 1)] };
    }
    match instr.source_register(src, c) {
        Some((reg, halves)) => halves.map(|h| (b, reg, h as u8)).collect(),
        None => Vec::new(), // a swizzle constant reads no register lane
    }
}

/// Whether channel `c` of `op`'s result depends on channel `c` of each source and on nothing
/// else - the vector ALU and the swizzled moves, whose emitters (`emit_mad`, `emit_binop`,
/// `emit_func2`, `emit_unary`, `emit_cmov`) each build channel `c` from `src_channel(_, c, _)`
/// alone. A reduction (DOT), a scalar transcendental, a pack, a sample or anything reading
/// memory is not on this list, and stays whole in [`live_instructions`].
pub(super) fn channelwise(op: Op) -> bool {
    matches!(op, Op::Mad | Op::Mul | Op::Add | Op::Min | Op::Max | Op::Mov | Op::Cmov { .. })
}

/// Hard-fail if any source reads an internal-register lane not yet written in-stream, in a
/// channel whose result is `live` (see [`live_instructions`]: all four for anything that is not
/// a per-channel operation into an internal register).
pub(super) fn check_internal_reads(
    instr: &Instr,
    index: usize,
    byte_offset: usize,
    written: &[bool; INTERNAL_LANES],
    live: [bool; 4],
) -> Result<(), EmitError> {
    let read = read_channels(instr);
    for src in &instr.srcs {
        if !matches!(src.bank, Bank::Internal) {
            continue;
        }
        for c in 0..4 {
            if !read[c] || !live[c] {
                continue;
            }
            let sel = src.swizzle[c];
            if sel > 3 {
                continue; // a swizzle constant reads no register lane
            }
            let lane = src.index as usize + sel as usize;
            if lane >= INTERNAL_LANES || !written[lane] {
                return Err(EmitError::UndefinedInternal {
                    index,
                    byte_offset,
                    lane: lane.min(u8::MAX as usize) as u8,
                    raw: instr.raw,
                });
            }
        }
    }
    Ok(())
}

/// Mark the internal-register lanes this instruction writes (an internal destination whose
/// masked channels become defined for later reads).
pub(super) fn record_internal_writes(instr: &Instr, written: &mut [bool; INTERNAL_LANES]) {
    let Some(dest) = instr.dest.as_ref() else { return };
    if !matches!(dest.bank, Bank::Internal) {
        return;
    }
    for c in 0..4 {
        if instr.write_mask[c] {
            let lane = dest.index as usize + c;
            if lane < INTERNAL_LANES {
                written[lane] = true;
            }
        }
    }
}

/// The number of 32-bit registers each bank exposes in a wrapped module. The decoder scales
/// register indices by 2 (R7 reaches 254) and a swizzle can add up to 3 more, so the arrays
/// must hold at least 258 registers; 512 leaves headroom.
pub const BANK_REGS: usize = 512;

/// Wrap an emitted [`emit_fragment`] body into a complete, self-contained WGSL fragment
/// module: the register banks declared as private scalar arrays (the USSE register-file
/// model), the body as the function's statements, and the output register lanes returned as
/// the fragment colour. This is a STANDALONE, compilable module - used to validate that what
/// the emitter produces is real WGSL (see the naga test), and the skeleton the renderer's
/// pipeline builder will later bind pa/sa/samplers into. `pa`/`sa` are inputs the real
/// builder binds; here they are zeroed private storage so the module compiles in isolation.
pub fn wrap_module(body: &str, tex_units: &[TexBinding], kind: ProgramKind) -> String {
    let mut m = String::new();
    // The pipeline depth state, unconditionally: a body containing a DEPTHF reads it, and this
    // wrapper exists to validate ANY emittable body in isolation, so leaving it out would make
    // exactly the ops this file is meant to pin unvalidatable. It costs nothing here - the
    // wrapper is never a shipped pipeline.
    m.push_str(crate::link::GXP_DEPTH_DECL);
    // Each sampled unit needs a bound texture + sampler (referenced as `t{u}`/`s{u}` by
    // `emit_tex`). Group 0 / running bindings; the real pipeline builder assigns the same
    // names to the draw's bound textures (and its actual type - cube/3d for 3-coord samples).
    // Declared before the private register banks. Here a 3-coord sample validates as 3D.
    for (i, b) in tex_units.iter().enumerate() {
        let (tb, sb) = (i as u32 * 2, i as u32 * 2 + 1);
        let ty = if b.coords >= 3 { "texture_3d<f32>" } else { "texture_2d<f32>" };
        let (tex, samp) = sampler_names(kind, b.unit);
        let _ = writeln!(m, "@group(0) @binding({tb}) var {tex}: {ty};");
        let _ = writeln!(m, "@group(0) @binding({sb}) var {samp}: sampler;");
    }
    for bank in ["r", "pa", "sa", "o", "i"] {
        let _ = writeln!(m, "var<private> {bank}: array<u32, {BANK_REGS}>;");
    }
    // Predicate registers p0..p3, written by the test (VTST) ops and read by predicated
    // instructions. Four booleans, zero-initialised (a predicate is false until a test sets it).
    let _ = writeln!(m, "var<private> p: array<bool, 4>;");
    // The INDEX register file, for register-INDIRECT operands. Two registers, because the
    // extension row names exactly two indexed banks (INDEXED1 -> i0, INDEXED2 -> i1).
    let _ = writeln!(m, "var<private> idx: array<i32, 2>;");
    let _ = writeln!(m, "var<private> {LOCAL_MEM_NAME}: array<u32, {LOCAL_MEM_WORDS}>;");
    // `front_facing` is declared unconditionally - see the note in `link::build_linked_module`.
    let _ = writeln!(
        m,
        "\nstruct FsIn {{ @builtin(front_facing) front_facing: bool, @builtin(position) frag_coord: vec4<f32> }};"
    );
    let _ = writeln!(
        m,
        "\nstruct FsOut {{\n  @location(0) color: vec4<f32>,\n  @builtin(frag_depth) depth: f32,\n}};"
    );
    let _ = writeln!(m, "\n@fragment\nfn fs_main(in: FsIn) -> FsOut {{");
    m.push_str(FRONT_FACING_DECL);
    let _ = writeln!(m, "  let gxp_interp_depth = in.frag_coord.z;");
    let _ = writeln!(m, "  var gxp_frag_depth: f32 = gxp_interp_depth;");
    m.push_str(body);
    let _ = writeln!(
        m,
        "  return FsOut(vec4<f32>(bitcast<f32>(o[0]), bitcast<f32>(o[1]), bitcast<f32>(o[2]), bitcast<f32>(o[3])), gxp_frag_depth);\n}}"
    );
    with_derivative_directive(add_half_helpers(m))
}


mod case_tex;
mod ops;

pub use case_tex::*;
pub use ops::*;

#[cfg(test)]
#[path = "tests.rs"]
mod unit_tests;
