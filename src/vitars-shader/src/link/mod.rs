//! Cross-stage LINKAGE: pair a recompiled vertex program with a recompiled fragment
//! program into a single, bindable WGSL module whose vertex outputs feed the fragment
//! inputs through matched `@location` varyings.
//!
//! A `SceGxmProgram` vertex shader and the fragment shader it draws with do not carry each
//! other's binding layout, and the two stages do NOT share a register layout. The vertex
//! writes ONE interpolated float per OUTPUT lane; the fragment receives each varying in its
//! PRIMARY-ATTRIBUTE (PA) bank at the precision its own descriptor declares, so an F16 varying
//! arrives as two packed halves in ONE PA register and costs TWO vertex lanes. Matching the
//! stages register-to-register is therefore wrong by a factor of two on every F16 varying.
//!
//! Both sides state their own layout, and linking means matching them BY USAGE:
//!
//! * the VERTEX varyings block lists each TEXCOORD's component width, placed in ascending
//!   index from output lane 6 - and the container's own total output-lane count checks that
//!   placement ([`Program::output_varyings`]);
//! * the FRAGMENT varyings block lists each interpolant's usage, PA register base, register
//!   span and precision ([`Program::interpolants`]).
//!
//! For a usage present on both sides the two statements must agree exactly: a varying of `n`
//! components occupies `n` PA registers at F32 or `ceil(n/2)` at F16. That equality is checked
//! per usage and is what pins the interface - a disagreement means one side was decoded wrong,
//! so the pair hard-fails to the fixed-function fallback rather than route every later varying
//! to the wrong component. This is the same no-guess / no-silent-degrade contract the emitter
//! and NID dispatcher hold: a wrong translation can never paint a pixel.
//!
//! A fragment interpolant whose registers the code never reads before writing is not routed at
//! all (it cannot affect the picture); one that IS read but has no matching vertex output is a
//! hard failure. PA registers above the declared interpolants are the fragment's own scratch
//! (the bank is reused for computed / dependent texture coordinates) and are not varyings.
//!
//! ## Binding namespace
//!
//! The vertex and fragment stages share one WGSL `@group`/`@binding` namespace inside a
//! pipeline, so their resources cannot collide. The linked module places:
//!
//! * the vertex default-uniform buffer (SA bank) at `@group(0) @binding(0)`,
//! * the fragment default-uniform buffer (SA bank) at `@group(1) @binding(0)`,
//! * the fragment's sampled textures + samplers at `@group(2)` (`t{u}` = binding `2*i`,
//!   `s{u}` = `2*i+1`, ascending by sampler unit).
//!
//! The vertex-output to fragment-input linkage is carried by the separate `@location`
//! interpolant namespace: shared varying lane `k` lives in `@location(k / 4)` component
//! `k % 4`, written by the vertex stage and read by the fragment stage.

use core::fmt::Write as _;

use crate::container::{
    OutputVarying, ParseError, Program, ProgramKind, VaryingOrder, VaryingUsage,
};
use crate::ir::{Bank, Instr, Op, Predicate, Shader};
use crate::module::{plan_bindings, plan_vertex_bindings, BindingPlan, ColorOutput, VertexBindingPlan};
use crate::ColorPrecision;
use crate::wgsl::{
    add_half_helpers, emit_body, emit_body_marked, split_marker, strip_split_markers, EmitError,
    TexBinding, BANK_REGS, HALF_HI_FN, HALF_LO_FN, HALF_PK_FN, HALF_QUANT_FN,
};
use crate::{recompile_fragment, recompile_vertex, RecompileError};

/// A vertex program linked to a fragment program: one WGSL module carrying both entry points
/// with a matched varying interface, plus the binding plans the renderer needs to feed each
/// stage. Produced only when the pair links faithfully (see [`link_programs`]).
#[derive(Debug, Clone)]
pub struct LinkedProgram {
    /// The complete WGSL module source: `@vertex fn vs_main(...)` + `@fragment fn fs_main(...)`
    /// sharing the varying `@location` interface. Vulkan builds a render pipeline from this one
    /// module referencing both entry points.
    pub wgsl: String,
    /// What the renderer must bind for the vertex stage (attributes + `@group(0)` uniform).
    pub vertex_bindings: VertexBindingPlan,
    /// What the renderer must bind for the fragment stage (`@group(1)` uniform + `@group(2)`
    /// samplers). Its `pa_lane_count` is fed by the varyings, not a direct binding.
    pub fragment_bindings: BindingPlan,
    /// Number of `@location` vec4 varyings the vertex stage declares (it may write more than
    /// the fragment reads; the surplus is interpolated and ignored, which Vulkan permits).
    pub vertex_varyings: u32,
    /// Number of `@location` vec4 varyings the fragment stage reads (`<= vertex_varyings`).
    pub fragment_varyings: u32,
    /// Content hash of the vertex blob (pipeline-cache key half).
    pub vertex_hash: u64,
    /// Content hash of the fragment blob (pipeline-cache key half).
    pub fragment_hash: u64,
    /// Whether the fragment stage reads the DESTINATION colour (it blends for itself). The
    /// renderer owes such a draw a copy of the colour attachment as it stands immediately
    /// before it, bound at `@group(3) @binding(1)`. See [`crate::module::BindingPlan::
    /// reads_dest_color`].
    pub reads_dest_color: bool,
    /// Whether the fragment stage's destination read was lowered to a DUAL-SOURCE blend. The
    /// module's `fs_main` then returns two `@blend_src` colours and the renderer MUST build the
    /// pipeline with `src0 * 1 + dst * src1`. Exclusive with `reads_dest_color` - a program
    /// lowered this way needs no attachment copy. See `module::dual_source_eligible`.
    pub dual_source: bool,
    /// The blend the fragment program performed itself and that
    /// [`crate::module::lower_dest_blend`] recovered as pipeline state. When this is `Some` the
    /// emitted shader writes only the SOURCE term and the renderer MUST apply this equation, or
    /// the draw composites wrongly. It and `reads_dest_color` are mutually exclusive by
    /// construction: the lowering runs first, and what it rewrites no longer reads the output.
    pub dest_blend: Option<crate::module::DestBlend>,
}

/// Why a vertex+fragment pair could not be linked into a faithful WGSL module. Every variant
/// sends the renderer to its fixed-function fallback rather than bind a wrong interface.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LinkError {
    /// The vertex blob failed to parse.
    VertexParse(ParseError),
    /// The fragment blob failed to parse.
    FragmentParse(ParseError),
    /// The "vertex" program was not a vertex shader (or the "fragment" not a fragment).
    WrongKind,
    /// The vertex program could not be recompiled to WGSL (names the underlying gap).
    VertexRecompile(RecompileError),
    /// The fragment program could not be recompiled to WGSL (names the underlying gap).
    FragmentRecompile(RecompileError),
    /// The vertex program does not write all four lanes of clip POSITION into `o0..o3`, which is
    /// what the rasteriser consumes. `written` is the o-bank lane mask over `o0..o3` as the
    /// instruction walk saw it. Fall back.
    ///
    /// This and [`LinkError::VertexVaryingsUndecoded`] used to be one variant whose message ORed
    /// them together, so a real failure named two possible causes and settled neither. They are
    /// different defects - one is a gap in the OUTPUT-bank write model, the other in the varying
    /// BLOCK decode - and they are not fixed in the same place.
    VertexClipPositionNotWritten { written: [bool; 4] },
    /// The vertex program's varyings block did not decode, so where its outputs land is unknown
    /// and no fragment input can be fed from it faithfully. `why` is the decode's own reason.
    /// Fall back.
    VertexVaryingsUndecoded { why: &'static str },
    /// The vertex program's varying ORDER is not stated by its own container, and searching
    /// every permutation against this fragment did not leave exactly one that both stages'
    /// declarations admit. `surviving` is how many did - 0 means the linker's model is
    /// wrong somewhere else, more than 1 means the blobs genuinely do not pin the order and
    /// picking one would be a confident wrong picture. Fall back.
    VaryingOrderAmbiguous { varyings: usize, surviving: usize },
    /// The fragment reads an interpolant with usage `usage` that the vertex program does not
    /// produce, so it would sample an uninterpolated value. A wrong pairing, or a usage
    /// (colour, fog, position) whose vertex-side placement is not established. Fall back.
    UnfedVarying { usage: VaryingUsage },
    /// The two stages disagree about one varying's size: the vertex produces
    /// `vertex_components` interpolated components for `usage`, which must occupy exactly
    /// `vertex_components` PA registers at F32 or `ceil(vertex_components / 2)` at F16, but the
    /// fragment descriptor spans `fragment_registers`. One side is decoded wrong; routing on
    /// either would shift every later varying. Fall back.
    VaryingSizeMismatch { usage: VaryingUsage, fragment_registers: u32, vertex_components: u32, half: bool },
    /// The fragment code reads PA register `register` before writing it, but the register lies
    /// beyond the `primary_regs` the container allocates - so it is neither a declared varying
    /// nor allocated scratch. The operand decode or the interpolant span is wrong. Fall back.
    PaReadBeyondAllocation { register: u32, primary_regs: u32 },
    /// The fragment code reads PA register `register` before writing it, and no declared
    /// interpolant covers it - so nothing in the pipeline supplies its value. Emitting anyway
    /// would silently read a zero-initialised register, which is how a shader that links
    /// "successfully" can paint black. The interpolant layout decode is incomplete for this
    /// program. Fall back.
    PaReadUnfed { register: u32, varyings_error: Option<&'static str> },
    /// The linked varying count exceeds what Vulkan guarantees (16 inter-stage vec4s). Fall back.
    TooManyVaryings { needed: u32, limit: u32 },
    /// A stage reads an SA register that is neither in its default uniform buffer nor a
    /// container literal - it lives in the texture-control-word region, whose contents are GPU
    /// texture state this recompiler does not reproduce as shader-visible data. Fall back.
    ///
    /// `provenance` names every place the register COULD have come from and says which of them
    /// were checked, because "sa[49] is out of range" alone does not distinguish the three
    /// defects that produce it: a uniform block whose extent was read short, a secondary write
    /// the dest model did not attribute to it, and a literal only an indexed read reaches. Each
    /// wants a different fix and the number alone points at none of them.
    SecondaryAttrOutOfRange { register: u32, uniform_regs: u32, provenance: String },
    /// A varying descriptor declares a prefetched sample from a texture unit the program's own
    /// parameter table does not declare as a sampler, so its dimensionality is unknown and
    /// binding it would guess at GPU state the shader never asked for. Fall back.
    PrefetchUnitNotDeclared { unit: u8 },
    /// A prefetched sample needs `needed` coordinate components but the vertex produces only
    /// `available` for the texcoord that feeds it, so the missing coordinates would sample at an
    /// arbitrary position. Fall back.
    PrefetchCoordTooNarrow { unit: u8, needed: u32, available: u32 },
    /// The VERTEX program's 0xE8 memory loads cannot be tied to a bindable guest-memory
    /// window ([`crate::module::resolve_mem_window`] names the specific gap). Emitting anyway
    /// would hand the loads fabricated bytes. Fall back.
    MemWindowUnresolved { why: &'static str },
    /// The FRAGMENT program's 0xE8 memory loads cannot be tied to a bindable guest-memory
    /// window. Separate from the vertex variant because the two stages bind from DIFFERENT
    /// GXM uniform-buffer tables, so a message naming the wrong one sends a reader to the
    /// wrong `sceGxmSet*UniformBuffer` call site.
    FragmentMemWindowUnresolved { why: &'static str },
    /// A unit the caller named RAW ([`LinkOptions::raw_units`]) is sampled by the program's
    /// own SMP instruction. The body was emitted before the link knew the unit is raw, so it
    /// would `textureSample` a `texture_2d<u32>`; refuse rather than mis-type the binding.
    RawUnitSampledInProgram { unit: u8 },
    /// A RAW unit's prefetch is not a two-coordinate 2D sample. A raw texel is a `textureLoad`
    /// at integer coordinates, which is established only for the 2D case.
    RawUnitNotTwoDimensional { unit: u8 },
    /// [`LinkOptions::raw64_output`] was asked of a program that cannot honour it.
    Raw64OutputUnsupported { why: &'static str },
}

impl core::fmt::Display for LinkError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            LinkError::VertexParse(e) => write!(f, "vertex GXP parse error: {e:?}"),
            LinkError::FragmentParse(e) => write!(f, "fragment GXP parse error: {e:?}"),
            LinkError::WrongKind => write!(f, "program kind mismatch (expected a vertex + a fragment)"),
            LinkError::VertexRecompile(e) => write!(f, "vertex recompile failed: {e}"),
            LinkError::FragmentRecompile(e) => write!(f, "fragment recompile failed: {e}"),
            LinkError::VertexClipPositionNotWritten { written } => write!(
                f,
                "the vertex program does not write clip POSITION into o0..o3 - of those four lanes \
                 it writes [{}]",
                (0..4)
                    .map(|i| if written[i] { format!("o{i}") } else { format!("-{i}") })
                    .collect::<Vec<_>>()
                    .join(" ")
            ),
            LinkError::VertexVaryingsUndecoded { why } => write!(
                f,
                "the vertex program's varyings block did not decode ({why}), so where its outputs \
                 land is unknown"
            ),
            LinkError::VaryingOrderAmbiguous { varyings, surviving } => write!(
                f,
                "the vertex program's varyings block does not state the ORDER of its {varyings} \
                 outputs, and {surviving} of the {} possible orders link consistently against \
                 this fragment - so the two programs' own declarations do not pin it down",
                (1..=*varyings).product::<usize>()
            ),
            LinkError::UnfedVarying { usage } => write!(
                f,
                "fragment reads a {usage:?} varying that the vertex program does not produce"
            ),
            LinkError::VaryingSizeMismatch { usage, fragment_registers, vertex_components, half } => write!(
                f,
                "{usage:?}: vertex produces {vertex_components} components but the fragment spans \
                 {fragment_registers} PA registers at {} precision",
                if *half { "F16" } else { "F32" }
            ),
            LinkError::PaReadBeyondAllocation { register, primary_regs } => write!(
                f,
                "fragment reads PA register {register} before writing it, beyond its {primary_regs} allocated PA registers"
            ),
            LinkError::PaReadUnfed { register, varyings_error } => write!(
                f,
                "fragment reads PA register {register} before writing it but no declared interpolant \
                 covers it, so no vertex output feeds it{}",
                match varyings_error {
                    // The interpolant list is empty because the block would not DECODE, which
                    // is the actual defect - without this the message blames the pairing.
                    Some(why) => format!(" (its varyings block did not decode: {why})"),
                    None => String::new(),
                }
            ),
            LinkError::TooManyVaryings { needed, limit } => write!(
                f,
                "linked interface needs {needed} varying locations but the pipeline supports only {limit}"
            ),
            LinkError::SecondaryAttrOutOfRange { register, uniform_regs, provenance } => write!(
                f,
                "shader reads SA register {register} outside its {uniform_regs}-register default \
                 uniform buffer and outside the container literals (texture-control region); \n                 {provenance}"
            ),
            LinkError::PrefetchUnitNotDeclared { unit } => write!(
                f,
                "a varying declares a prefetched sample from texture unit {unit}, which the \
                 program does not declare as a sampler"
            ),
            LinkError::PrefetchCoordTooNarrow { unit, needed, available } => write!(
                f,
                "the prefetched sample from texture unit {unit} needs {needed} coordinate \
                 components but its texcoord supplies only {available}"
            ),
            LinkError::MemWindowUnresolved { why } => write!(
                f,
                "the vertex program's memory loads have no bindable guest-memory window: {why}"
            ),
            LinkError::FragmentMemWindowUnresolved { why } => write!(
                f,
                "the fragment program's memory loads have no bindable guest-memory window: {why}"
            ),
            LinkError::RawUnitSampledInProgram { unit } => write!(
                f,
                "texture unit {unit} holds a 64-bit RAW texture but the fragment program samples \
                 it with its own SMP instruction, and a raw in-program sample is not emitted yet"
            ),
            LinkError::RawUnitNotTwoDimensional { unit } => write!(
                f,
                "texture unit {unit} holds a 64-bit RAW texture but its prefetch is not a \
                 two-coordinate 2D sample, and a raw load is established only for 2D"
            ),
            LinkError::Raw64OutputUnsupported { why } => write!(
                f,
                "this pass renders into a 64-bit colour surface (raw Rg32Uint attachment) and \
                 the fragment program cannot: {why}"
            ),
        }
    }
}

/// The ORDINARY width of a prefetched sample's result, in PA registers: two, holding its four
/// components as packed F16 halves. The per-descriptor width is
/// [`crate::container::Interpolant::prefetch_regs`], which is 1, 2 or 4 - this is only the
/// common case the test helpers build. See [`crate::container::SamplePrefetch`].
// Kept for the record: it names the COMMON prefetch width, which is the thing a reader
// needs when `Interpolant::prefetch_regs` returns 1 or 4 instead.
#[allow(dead_code)]
pub(super) const PREFETCH_REGS: u32 = 2;

impl std::error::Error for LinkError {}

/// The maximum number of `@location` inter-stage varyings a linked pipeline may use. Vulkan
/// guarantees at least 16; a pair needing more is rejected (fall back) rather than fail
/// pipeline creation.
pub const MAX_VARYINGS: u32 = 16;

/// Link a vertex + fragment `SceGxmProgram` pair into a single bindable WGSL module with a
/// matched varying interface, or return why it could not be linked faithfully (which sends
/// the caller to its fixed-function fallback). Both programs are recompiled with the same
/// strict, no-guess contract as [`recompile_vertex`] / [`recompile_fragment`]; the linkage
/// itself additionally validates the vertex output layout and every sampled varying lane.
/// How a pair is to be linked beyond what its two programs say.
// NOT `Copy`: `guest_attrs` is a list whose length is the guest's, held shared so cloning
// the options - the memo's store, a judgement beside its link - clones a handle, never the
// list whole a draw.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LinkOptions {
    /// Emit the fragment stage as a DUAL-SOURCE blend (see `module::dual_source_plan`). The
    /// caller has established that the draws this module will serve satisfy the plan's gates;
    /// a program the plan refuses links the ordinary way whatever this says.
    pub dual_source: bool,
    /// GXM fragment texture units (bit `u` = unit `u`) whose bound texture is a 64-bit RAW
    /// format the hardware hands to the shader UNCONVERTED: the texel's two 32-bit words land
    /// in two consecutive registers exactly as stored. A prefetch of such a unit is emitted as
    /// a `textureLoad` off a `texture_2d<u32>` binding and stored as raw words.
    ///
    /// MEASURED on a baseball title's crowd: an impostor atlas is RENDERED into an
    /// F16F16F16F16 surface by a program that packs RGBA8 bytes into its colour registers, then
    /// SAMPLED as a U32U32 texture by the crowd program, which reads the two words back as
    /// packed bytes (`unpack4x8unorm`) - an alpha test on byte 3 of word 0, a colour from word
    /// 1. Sampling that as a float texture handed the byte reads the bit pattern of a float
    /// instead, every fragment failed the alpha test, and the stands were empty.
    pub raw_units: u64,
    /// The pass renders into a 64-bit colour surface bound as an `Rg32Uint` attachment: the
    /// entry point returns the colour register PAIR as raw words. A program that blends for
    /// itself reads the destination from a copy of those words (`module::dest_raw_init`); one
    /// that writes its own depth, or reads the destination of a multisampled pass, is refused
    /// (the link fails, naming why). Never lowered to a dual-source blend: an integer
    /// attachment cannot blend.
    pub raw64_output: bool,
    /// The pass is MULTISAMPLED, so a program that blends for itself reads the destination per
    /// SAMPLE: the copy is a multisampled texture and the fragment loads its own sample of it
    /// (`@builtin(sample_index)`, which makes that draw shade per sample - its inputs are still
    /// interpolated at the pixel centre, so only the destination differs between samples, as it
    /// does in a multisampled framebuffer). Changes nothing for a program that does not read the
    /// destination.
    pub dest_multisampled: bool,
    /// What the GUEST bound to each vertex attribute, as `(base lane, GXM attribute format,
    /// component count)` - the `SceGxmVertexAttribute` fields, keyed by the PA base lane the
    /// program's own parameter table names (`resource_index`), so no ordering has to be agreed
    /// between the two sides.
    ///
    /// Empty means "not told", which is what every caller outside the live renderer passes, and
    /// then nothing below changes: every attribute keeps the `vec4<f32>` declaration and the
    /// renderer converts on the CPU exactly as it always did. The renderer supplies it so the
    /// link can decide [`crate::module::VertexAttribute::int_fetch`] - and it MUST be folded
    /// into the module cache key by any caller that varies it, because two guest layouts over
    /// one program pair are two different modules.
    pub guest_attrs: std::sync::Arc<[(u32, u8, u8)]>,
    /// THE CALLER ASSERTS THAT THIS DRAW'S COLOUR OUTPUT CANNOT REACH A PIXEL: its guest
    /// colour MASK is zero, or the pass it is issued into has no colour attachment.
    ///
    /// What it unlocks is the PASSTHROUGH treatment below (`is_passthrough`), which exists for
    /// a program that writes no colour register because its result is *whatever the PDS left in
    /// the primary-attribute registers*. That treatment marks the whole primary allocation read
    /// and then demands every register of it be fed, which is right when the register file IS
    /// the colour - and wrong for a DISCARD-ONLY program, whose entire effect is a predicated
    /// `Kill` plus the depth write and which genuinely reads nothing.
    ///
    /// MEASURED: a football title's `frag_90c054e0` is `Nop`, a `Test` on two constants, a
    /// predicated `Kill`, `Nop`, `Nop` - no varyings block (its count of 0 is TRUE, it
    /// interpolates nothing) and no write to any colour register at all. It was refused as
    /// "reads PA register 0 before writing it", and nothing in the SHADER can tell it from a
    /// passthrough: both write no colour and read no PA. Only the DRAW says which, and only
    /// because a colour that is masked off is exact whatever it holds.
    ///
    /// This is the same shape as the renderer's colour-no-op elision - "this draw's colour
    /// cannot matter", decided per draw from state the shader does not carry - and like every
    /// other per-draw option here it MUST be folded into the module cache key by any caller
    /// that varies it.
    ///
    /// Default `false`, which is every caller outside the live renderer: the passthrough
    /// treatment stands exactly as it did.
    pub colour_output_masked_off: bool,
    /// The pass renders into a single-channel surface that stores the fragment's ALPHA
    /// (`U8_A`/`S8_A`), held by the renderer as an RGBA8 target whose RED channel is the one
    /// channel. The fragment's colour is returned with its alpha SPLATTED into every channel -
    /// both dual-source terms too - and a destination read sees the stored value (the host's
    /// red) as its alpha. Default `false`: nothing changes.
    pub alpha_to_red: bool,
    /// GXM fragment texture units (bit `u` = unit `u`) whose bound texture's LOD bias is
    /// exactly zero, the guest default. An implicit sample of such a unit spells plain
    /// `textureSample` and a guest-biased one keeps only its own term, where the standing
    /// spelling loads the per-draw bias lane and hands it to `textureSampleBias` a sample -
    /// a uniform load and a bias operand on every textured fragment for a value that is
    /// zero. Default `0` (no unit known zero): nothing changes. Like every per-draw
    /// option here it MUST be folded into the module cache key by any caller that varies it.
    pub zero_bias_units: u64,
    /// The vertex program the fragment was PATCHED against at
    /// `sceGxmShaderPatcherCreateFragmentProgram`, when that is a different program from the
    /// one being linked. `None` (the default, and every caller outside the live renderer)
    /// links by usage against the bound vertex exactly as before.
    ///
    /// The patcher builds a fragment's varying iteration from THAT program's output layout,
    /// and the hardware then reads the bound vertex's output buffer at those lane POSITIONS -
    /// the buffer is the vertex's `o` registers, and nothing re-matches usages at draw time. So
    /// the interface is planned against the patched-against program and the bound program's
    /// stage simply writes its own lanes: each varying is read from the lane the patched-against
    /// layout names, whatever the bound program keeps there. A lane the bound program never
    /// writes holds a stale value on hardware and zero here; it is reported.
    pub patched_against: Option<std::sync::Arc<[u8]>>,
}

/// The canonical guest-attribute spec a link is given: `(base lane, GXM format, component count
/// clamped to 1..=4)`, SORTED by lane so it is a function of the layout and not of the order the
/// guest declared it in. The renderer's draw path and the patcher-time [`prelink`] both build it
/// here, which is what makes their [`LinkOptions`] - and so their memo keys - agree.
pub fn guest_attr_spec(
    attrs: impl IntoIterator<Item = (u32, u8, u8)>,
) -> std::sync::Arc<[(u32, u8, u8)]> {
    let attrs = attrs.into_iter();
    if attrs.size_hint() == (0, Some(0)) {
        return std::sync::Arc::default();
    }
    let mut v: std::sync::Arc<[(u32, u8, u8)]> =
        attrs.map(|(r, f, c)| (r, f, c.clamp(1, 4))).collect();
    if let Some(slice) = std::sync::Arc::get_mut(&mut v) {
        slice.sort_unstable();
    }
    v
}

/// A shader pair the title NAMED at `sceGxmShaderPatcherCreateFragmentProgram`, with the
/// guest vertex layout its vertex program was created with ([`guest_attr_spec`], empty when the
/// layout is not handed to the link) - everything the renderer needs to translate it ahead of
/// the draw under the options that draw will compute.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PatcherPair {
    pub vprog: std::sync::Arc<[u8]>,
    pub fprog: std::sync::Arc<[u8]>,
    pub attrs: std::sync::Arc<[(u32, u8, u8)]>,
}

/// The last key field is the emission epoch the module was
/// linked under ([`crate::emission_epoch`]): the emission
/// arms are globals the renderer sets from its device and
/// knobs, and a module spelled under arms that no longer
/// stand must never be served as the current spelling.
pub(super) type MemoEntry = (std::sync::Arc<[u8]>, std::sync::Arc<[u8]>, LinkOptions, u64, Result<std::sync::Arc<LinkedProgram>, LinkError>);

/// Translations by `(vertex blob, fragment blob, options, emission epoch)` - see
/// [`link_programs_memo`].
pub(super) static LINK_MEMO: std::sync::Mutex<Option<std::collections::HashMap<(u64, u64), Vec<MemoEntry>>>> =
    std::sync::Mutex::new(None);
/// Entries across all buckets, for the bound.
pub(super) static LINK_MEMO_LEN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// Microseconds [`prelink`] spent translating, and how many pairs - the panel's "ahead" figure.
pub(super) static PRELINK_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(super) static PRELINK_N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Draw-time lookups the memo answered (a translation the frame did NOT pay).
pub(super) static MEMO_HITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Draw-time lookups the identity front memo answered without hashing either blob.
pub(super) static IDENTITY_HITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Upper bound on memoised translations (~27 KB of WGSL each): a run that names more pairs than
/// this starts over rather than growing without limit.
pub(super) const LINK_MEMO_CAP: usize = 4096;

pub(super) fn blob_hash(b: &[u8]) -> u64 {
    // Word at a time: this runs per draw over both blobs, and
    // the bucket still verifies content exactly, so the hash
    // only has to spread, never to prove.
    let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ b.len() as u64;
    let mut chunks = b.chunks_exact(8);
    for chunk in &mut chunks {
        h ^= u64::from_le_bytes(chunk.try_into().expect("eight bytes"));
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
        h ^= h >> 29;
    }
    for x in chunks.remainder() {
        h ^= u64::from(*x);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Options equality without the patched-against blob: the
/// scalar fields and guest attributes reject a bucket entry
/// before any blob compare runs.
pub(super) fn opts_scalars_eq(a: &LinkOptions, b: &LinkOptions) -> bool {
    a.dual_source == b.dual_source
        && a.raw_units == b.raw_units
        && a.raw64_output == b.raw64_output
        && a.dest_multisampled == b.dest_multisampled
        && a.colour_output_masked_off == b.colour_output_masked_off
        && a.alpha_to_red == b.alpha_to_red
        && a.zero_bias_units == b.zero_bias_units
        && (std::sync::Arc::ptr_eq(&a.guest_attrs, &b.guest_attrs)
            || a.guest_attrs == b.guest_attrs)
}

pub(super) fn memo_find(v: &[u8], f: &[u8], opts: &LinkOptions) -> Option<Result<std::sync::Arc<LinkedProgram>, LinkError>> {
    let key = (blob_hash(v), blob_hash(f));
    let g = LINK_MEMO.lock().unwrap_or_else(|e| e.into_inner());
    g.as_ref()?.get(&key)?.iter().find(|e| {
        e.3 == crate::emission_epoch()
            && opts_scalars_eq(&e.2, opts)
            && &*e.0 == v
            && &*e.1 == f
            && e.2.patched_against == opts.patched_against
    }).map(|e| e.4.clone())
}

pub(super) fn memo_store(v: &[u8], f: &[u8], opts: LinkOptions, epoch: u64, r: Result<std::sync::Arc<LinkedProgram>, LinkError>) {
    let key = (blob_hash(v), blob_hash(f));
    let mut g = LINK_MEMO.lock().unwrap_or_else(|e| e.into_inner());
    let map = g.get_or_insert_with(Default::default);
    if LINK_MEMO_LEN.load(std::sync::atomic::Ordering::Relaxed) >= LINK_MEMO_CAP {
        map.clear();
        LINK_MEMO_LEN.store(0, std::sync::atomic::Ordering::Relaxed);
    }
    let bucket = map.entry(key).or_default();
    if bucket.iter().any(|e| {
        e.3 == epoch
            && opts_scalars_eq(&e.2, &opts)
            && &*e.0 == v
            && &*e.1 == f
            && e.2.patched_against == opts.patched_against
    }) {
        return;
    }
    bucket.push((v.into(), f.into(), opts, epoch, r));
    LINK_MEMO_LEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

fn link_no_memo() -> bool {
    static NO_MEMO: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *NO_MEMO.get_or_init(|| std::env::var_os("VITARS_LINK_NO_MEMO").is_some())
}

/// One identity-front entry. Holding clones of the caller's
/// vertex, fragment and patched-against `Arc`s pins those
/// allocations, so their pointers cannot be reused by a
/// different blob while the entry stands.
pub(super) struct IdentityEntry {
    v: std::sync::Arc<[u8]>,
    f: std::sync::Arc<[u8]>,
    opts: LinkOptions,
    epoch: u64,
    result: Result<std::sync::Arc<LinkedProgram>, LinkError>,
}

/// Translations by caller allocation identity - see
/// [`link_programs_memo_arc`].
pub(super) static IDENTITY_MEMO: std::sync::Mutex<
    Option<std::collections::HashMap<(usize, usize), Vec<IdentityEntry>>>,
> = std::sync::Mutex::new(None);
pub(super) static IDENTITY_MEMO_LEN: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

fn identity_key(v: &std::sync::Arc<[u8]>, f: &std::sync::Arc<[u8]>) -> (usize, usize) {
    (
        std::sync::Arc::as_ptr(v) as *const u8 as usize,
        std::sync::Arc::as_ptr(f) as *const u8 as usize,
    )
}

fn patched_same(
    a: &Option<std::sync::Arc<[u8]>>,
    b: &Option<std::sync::Arc<[u8]>>,
) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(x), Some(y)) => std::sync::Arc::ptr_eq(x, y),
        _ => false,
    }
}

fn identity_entry_matches(
    e: &IdentityEntry,
    v: &std::sync::Arc<[u8]>,
    f: &std::sync::Arc<[u8]>,
    opts: &LinkOptions,
    epoch: u64,
) -> bool {
    e.epoch == epoch
        && std::sync::Arc::ptr_eq(&e.v, v)
        && std::sync::Arc::ptr_eq(&e.f, f)
        && opts_scalars_eq(&e.opts, opts)
        && patched_same(&e.opts.patched_against, &opts.patched_against)
}

fn identity_find(
    v: &std::sync::Arc<[u8]>,
    f: &std::sync::Arc<[u8]>,
    opts: &LinkOptions,
) -> Option<Result<std::sync::Arc<LinkedProgram>, LinkError>> {
    let epoch = crate::emission_epoch();
    let g = IDENTITY_MEMO.lock().unwrap_or_else(|e| e.into_inner());
    g.as_ref()?
        .get(&identity_key(v, f))?
        .iter()
        .find(|e| identity_entry_matches(e, v, f, opts, epoch))
        .map(|e| e.result.clone())
}

fn identity_store(
    v: std::sync::Arc<[u8]>,
    f: std::sync::Arc<[u8]>,
    opts: LinkOptions,
    epoch: u64,
    result: Result<std::sync::Arc<LinkedProgram>, LinkError>,
) {
    let key = identity_key(&v, &f);
    let mut g = IDENTITY_MEMO.lock().unwrap_or_else(|e| e.into_inner());
    let map = g.get_or_insert_with(Default::default);
    if IDENTITY_MEMO_LEN.load(std::sync::atomic::Ordering::Relaxed) >= LINK_MEMO_CAP {
        map.clear();
        IDENTITY_MEMO_LEN.store(0, std::sync::atomic::Ordering::Relaxed);
    }
    let bucket = map.entry(key).or_default();
    if bucket
        .iter()
        .any(|e| identity_entry_matches(e, &v, &f, &opts, epoch))
    {
        return;
    }
    bucket.push(IdentityEntry { v, f, opts, epoch, result });
    IDENTITY_MEMO_LEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// A TRANSLATION IS A FUNCTION OF ITS INPUTS, SO IT IS DONE ONCE AND AHEAD WHEN IT CAN BE.
///
/// [`link_programs_with`], memoised on EXACTLY its inputs - both blobs by content, the whole
/// [`LinkOptions`] and the emission epoch the arms stand at - so a hit is by construction the
/// module a fresh link would produce.
///
/// MEASURED: a golf title's session spent 731-780 ms of in-frame time in OUR translation (USSE ->
/// IR -> WGSL), against 20-45 ms in the browser's compile and pipeline creation - every new pair
/// a hitch in the frame that first drew it (the "new fighter appears" stall, the load stutter).
/// On the console the equivalent work happens when the title calls
/// `sceGxmShaderPatcherCreateFragmentProgram`, during its own load; [`prelink`] does ours there.
pub fn link_programs_memo(vbytes: &[u8], fbytes: &[u8], opts: LinkOptions) -> Result<std::sync::Arc<LinkedProgram>, LinkError> {
    if link_no_memo() {
        return link_programs_with(vbytes, fbytes, opts).map(std::sync::Arc::new);
    }
    if let Some(r) = memo_find(vbytes, fbytes, &opts) {
        MEMO_HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        return r;
    }
    // The epoch emission will read under, captured before
    // linking: if a setter flips an arm mid-link, the module
    // may mix spellings and must not be memoised under either.
    let epoch = crate::emission_epoch();
    let r = link_programs_with(vbytes, fbytes, opts.clone()).map(std::sync::Arc::new);
    if crate::emission_epoch() == epoch {
        memo_store(vbytes, fbytes, opts, epoch, r.clone());
    }
    r
}

/// [`link_programs_memo`] for a caller holding the blobs as
/// `Arc`s, as the capture hands one allocation per program
/// to every draw bound to it. An identity hit - the same
/// vertex, fragment and patched-against allocations under
/// the same scalar options, guest attributes and emission epoch -
/// answers without hashing or comparing either blob, which
/// the content memo paid per draw. An identity miss falls
/// through to the content memo unchanged, then records the
/// identity entry, errors included.
pub fn link_programs_memo_arc(
    v: &std::sync::Arc<[u8]>,
    f: &std::sync::Arc<[u8]>,
    opts: LinkOptions,
) -> Result<std::sync::Arc<LinkedProgram>, LinkError> {
    if link_no_memo() {
        return link_programs_with(v, f, opts).map(std::sync::Arc::new);
    }
    if let Some(r) = identity_find(v, f, &opts) {
        IDENTITY_HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        MEMO_HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        return r;
    }
    // Captured before the content lookup, as in
    // `link_programs_memo`: an arm flip under it must not
    // record the result under either spelling.
    let epoch = crate::emission_epoch();
    let r = link_programs_memo(v, f, opts.clone());
    if crate::emission_epoch() == epoch {
        identity_store(v.clone(), f.clone(), opts, epoch, r.clone());
    }
    r
}

/// Translate a pair AHEAD of any draw - called where the title names it (the shader patcher),
/// with the options its draws will compute. A wrong guess costs only the work: the draw's own
/// lookup misses and translates as before. Timed for the panel's "ahead" figure with the
/// CALLER's millisecond clock (this crate has none of its own).
pub fn prelink(vbytes: &[u8], fbytes: &[u8], opts: LinkOptions, now_ms: fn() -> f64) {
    if memo_find(vbytes, fbytes, &opts).is_some() {
        return;
    }
    let t0 = now_ms();
    let epoch = crate::emission_epoch();
    let r = link_programs_with(vbytes, fbytes, opts.clone()).map(std::sync::Arc::new);
    PRELINK_US.fetch_add(((now_ms() - t0).max(0.0) * 1000.0) as u64, std::sync::atomic::Ordering::Relaxed);
    PRELINK_N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if crate::emission_epoch() == epoch {
        memo_store(vbytes, fbytes, opts, epoch, r);
    }
}

/// Why a draw-time lookup for these inputs would MISS: `None` on a hit, else either "never
/// translated" or what differs from each translation already held for the same two blobs - the
/// [`LinkOptions`] fields a [`prelink`] guessed wrong, or the emission epoch an arm flip moved.
/// For the slow-link line.
pub fn memo_miss_reason(v: &[u8], f: &[u8], opts: &LinkOptions) -> Option<String> {
    let key = (blob_hash(v), blob_hash(f));
    let g = LINK_MEMO.lock().unwrap_or_else(|e| e.into_inner());
    let epoch = crate::emission_epoch();
    let held: Vec<(&LinkOptions, u64)> = g
        .as_ref()
        .and_then(|m| m.get(&key))
        .map(|b| b.iter().filter(|e| &*e.0 == v && &*e.1 == f).map(|e| (&e.2, e.3)).collect())
        .unwrap_or_default();
    if held.iter().any(|(o, e)| *o == opts && *e == epoch) {
        return None;
    }
    if held.is_empty() {
        return Some("never translated".into());
    }
    let diffs: Vec<String> = held
        .iter()
        .map(|(o, e)| {
            let mut d = Vec::new();
            if *e != epoch { d.push(format!("emission epoch {e}->{epoch}")); }
            if o.dual_source != opts.dual_source { d.push(format!("dual_source {}->{}", o.dual_source, opts.dual_source)); }
            if o.raw_units != opts.raw_units { d.push(format!("raw_units {:#x}->{:#x}", o.raw_units, opts.raw_units)); }
            if o.raw64_output != opts.raw64_output { d.push(format!("raw64_output {}->{}", o.raw64_output, opts.raw64_output)); }
            if o.dest_multisampled != opts.dest_multisampled {
                d.push(format!("dest_multisampled {}->{}", o.dest_multisampled, opts.dest_multisampled));
            }
            if o.guest_attrs != opts.guest_attrs { d.push(format!("guest_attrs {:?}->{:?}", o.guest_attrs, opts.guest_attrs)); }
            if o.colour_output_masked_off != opts.colour_output_masked_off {
                d.push(format!("colour_output_masked_off {}->{}", o.colour_output_masked_off, opts.colour_output_masked_off));
            }
            if o.alpha_to_red != opts.alpha_to_red { d.push(format!("alpha_to_red {}->{}", o.alpha_to_red, opts.alpha_to_red)); }
            if o.patched_against != opts.patched_against {
                d.push(format!("patched_against {}->{}", o.patched_against.is_some(), opts.patched_against.is_some()));
            }
            d.join(", ")
        })
        .collect();
    Some(format!("held {} other option set(s): [{}]", held.len(), diffs.join("] [")))
}

/// `(ms translated ahead by [`prelink`], pairs, draw-time memo hits)` - cumulative.
pub fn prelink_stats() -> (f64, u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (PRELINK_US.load(Relaxed) as f64 / 1000.0, PRELINK_N.load(Relaxed), MEMO_HITS.load(Relaxed))
}

pub(super) type RcMemo<T> = std::sync::Mutex<Option<std::collections::HashMap<u64, Vec<(std::sync::Arc<[u8]>, u64, std::sync::Arc<T>)>>>>;
/// Recompiled programs by blob content and emission epoch - see [`recompile_memo`].
pub(super) static VERTEX_RC_MEMO: RcMemo<crate::RecompiledVertex> = std::sync::Mutex::new(None);
pub(super) static FRAGMENT_RC_MEMO: RcMemo<crate::RecompiledFragment> = std::sync::Mutex::new(None);

/// A program's recompile, done once per distinct blob and emission epoch. A title pairs one
/// program with many (a golf title creates 1,087 fragment programs against a few hundred vertex
/// programs), and every link of every pair used to redo BOTH from scratch - 22% of a link's time
/// on a 596-pair corpus. A recompile is not a function of the blob alone - the fragment one
/// lowers the destination blend and both emit a body under the standing arms - so the epoch is
/// part of the key; failures are not kept (they are rare and report on each attempt, as before).
pub(super) fn recompile_memo<T>(
    memo: &RcMemo<T>,
    bytes: &[u8],
    f: fn(&[u8]) -> Result<T, crate::RecompileError>,
) -> Result<std::sync::Arc<T>, crate::RecompileError> {
    if std::env::var_os("VITARS_LINK_NO_RC_MEMO").is_some() {
        return Ok(std::sync::Arc::new(f(bytes)?));
    }
    let key = blob_hash(bytes);
    let epoch = crate::emission_epoch();
    {
        let g = memo.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(hit) = g.as_ref().and_then(|m| m.get(&key)).and_then(|b| b.iter().find(|e| e.1 == epoch && &*e.0 == bytes)) {
            return Ok(hit.2.clone());
        }
    }
    let rc = std::sync::Arc::new(f(bytes)?);
    if crate::emission_epoch() == epoch {
        let mut g = memo.lock().unwrap_or_else(|e| e.into_inner());
        let m = g.get_or_insert_with(Default::default);
        if m.len() >= LINK_MEMO_CAP {
            m.clear();
        }
        m.entry(key).or_default().push((bytes.into(), epoch, rc.clone()));
    }
    Ok(rc)
}

/// Emitted stage bodies by `(stage, blob content, emission epoch)` - see [`body_memo`].
pub(super) static BODY_MEMO: std::sync::Mutex<Option<std::collections::HashMap<(u8, u64), Vec<(std::sync::Arc<[u8]>, u64, std::sync::Arc<str>)>>>> =
    std::sync::Mutex::new(None);

/// A stage body's WGSL text, emitted once per distinct program blob and emission epoch: the
/// text is a function of the program and the standing arms, and a title links each program into
/// many pairs (22% of a link was this emission, repeated for every pair). Failures are not kept.
pub(super) fn body_memo(stage: u8, bytes: &[u8], emit: impl FnOnce() -> Result<String, LinkError>) -> Result<std::sync::Arc<str>, LinkError> {
    if std::env::var_os("VITARS_LINK_NO_BODY_MEMO").is_some() {
        return Ok(emit()?.into());
    }
    let key = (stage, blob_hash(bytes));
    let epoch = crate::emission_epoch();
    {
        let g = BODY_MEMO.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(hit) = g.as_ref().and_then(|m| m.get(&key)).and_then(|b| b.iter().find(|e| e.1 == epoch && &*e.0 == bytes)) {
            return Ok(hit.2.clone());
        }
    }
    let body: std::sync::Arc<str> = emit()?.into();
    if crate::emission_epoch() == epoch {
        let mut g = BODY_MEMO.lock().unwrap_or_else(|e| e.into_inner());
        let m = g.get_or_insert_with(Default::default);
        if m.len() >= LINK_MEMO_CAP {
            m.clear();
        }
        m.entry(key).or_default().push((bytes.into(), epoch, body.clone()));
    }
    Ok(body)
}

/// `VITARS_LINK_PROFILE=1`: cumulative microseconds per link phase -
/// `[recompile both, interface+plans, emit bodies, assemble module, post-passes]`.
pub static LINK_PROFILE_US: [std::sync::atomic::AtomicU64; 10] = [const { std::sync::atomic::AtomicU64::new(0) }; 10];
/// ...and the ALLOCATIONS each phase made, when a caller installed [`LINK_ALLOC_COUNTER`] (a
/// test binary's counting allocator): in a threaded build every allocation takes the
/// one global allocator lock, so a phase's allocation count is a cost of its own there.
pub static LINK_PROFILE_ALLOCS: [std::sync::atomic::AtomicU64; 10] = [const { std::sync::atomic::AtomicU64::new(0) }; 10];
pub static LINK_ALLOC_COUNTER: std::sync::OnceLock<fn() -> u64> = std::sync::OnceLock::new();

pub(super) fn link_profile_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VITARS_LINK_PROFILE").is_some())
}

pub(super) struct LinkPhase {
    t: Option<std::time::Instant>,
    allocs: u64,
}

impl LinkPhase {
    pub(super) fn start() -> LinkPhase {
        LinkPhase {
            t: link_profile_on().then(std::time::Instant::now),
            allocs: LINK_ALLOC_COUNTER.get().map_or(0, |f| f()),
        }
    }
    pub(super) fn lap(&mut self, i: usize) {
        if let Some(t) = self.t {
            LINK_PROFILE_US[i].fetch_add(t.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
            if let Some(f) = LINK_ALLOC_COUNTER.get() {
                let now = f();
                LINK_PROFILE_ALLOCS[i].fetch_add(now - self.allocs, std::sync::atomic::Ordering::Relaxed);
                self.allocs = f();
            }
            self.t = Some(std::time::Instant::now());
        }
    }
}


mod emit;
mod interface;

pub use emit::*;
pub use interface::*;
pub(crate) use emit::{arm, arm_on, directives_end, f16_fcmp_on, index_load_multiplier, secondary_attr_init, GXP_DEPTH_DECL};
pub(crate) use interface::{conditionally_executed, raw64_pair_base, read_channels};

#[cfg(test)]
#[path = "tests.rs"]
mod unit_tests;
