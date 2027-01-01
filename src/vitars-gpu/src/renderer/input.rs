//! Destination input attachment, written from zero for
//! the refounded renderer (`docs/vulkan-restructure.md`,
//! restart 2026-12-27).
//!
//! A fragment that reads the destination colour is
//! reading the colour attachment the same pass is
//! writing. Serving that read by splitting the pass and
//! copying the whole attachment costs a store, a copy
//! and a load per reader; serving it in place costs a
//! feedback loop the device must be able to spell. One
//! place judges the whole spelling, so no recording
//! site re-derives a piece of it:
//!
//! - the gate: one, two or four samples (a
//!   multisampled reader shades per sample and reads
//!   its own sample, over a resolved picture and over
//!   a raw stored grid alike - only the store after
//!   the pass differs), a colour kind that blends (raw
//!   words keep their copy), a device that binds input
//!   attachments in a stage and in a set, the colour
//!   format carrying input-attachment usage beside
//!   exactly the uses the attachment image of this
//!   shape is created with, the opt-out knob, and a
//!   reader actually standing in the scene. Asking the
//!   format for uses the image never carries - sampled
//!   and transfer beside a transient multisample
//!   attachment - denies the in-place read on a device
//!   that spells the attachment itself whole, and
//!   every reader then pays the split. The seams run
//!   in that order and only where the facts before
//!   them still allow, so no device query or draw scan
//!   runs where the chain already denied;
//! - the pass spelling: the colour attachment named as
//!   its own input attachment, both references in the
//!   general layout (the one layout a feedback loop may
//!   spell without an extension), the descriptor naming
//!   the same view in that layout, and a subpass
//!   self-dependency that lets a by-region barrier order
//!   earlier colour writes before the fragment read
//!   that consumes them in tile memory. The barrier
//!   itself stands before each reader draw, never
//!   before a draw that reads nothing;
//! - the SPIR-V rewrite: the linked module declares the
//!   destination as a sampled texture at the binding
//!   `shader` names, because WGSL has no subpass input.
//!   The rewrite redeclares that one variable over a
//!   cloned `SubpassData` image type, adds the
//!   input-attachment index and non-writable
//!   decorations and the capability, and turns each
//!   fetch of it into a read at the fragment's own
//!   coordinate, keeping a sample operand where the
//!   pass is multisampled and dropping the level a
//!   subpass read does not have. Every other
//!   declaration, type and instruction stands exactly
//!   as translated: the shared sampled types stay for
//!   the module's textures. A module that does not
//!   spell the destination exactly as the linker
//!   declares it refuses whole by name, because binding
//!   a guessed shader reads the wrong surface silently.
//!
//! No Vulkan handles live here: layouts, stages and
//! accesses are plain values the recording judgement
//! spells into create infos, and the caller creates
//! the module from the rewritten words. Guest draws
//! record through it behind the knob; the proven
//! renderer stays the Android default until the swap
//! gates pass.

use std::collections::{HashMap, HashSet};

use super::shader::DESTINATION;

/// The knob that restores the split-and-copy serving
/// whole, for a device whose feedback loop misbehaves.
/// Named here so the log and the judgement spell the
/// same word.
pub const OPT_OUT_KNOB: &str = "VITARS_GXM_NO_INPUT_DEST";

/// Whether destination reads take the input-attachment
/// path at all, given the opt-out knob's answer.
pub fn enabled(opted_out: bool) -> bool {
    !opted_out
}

/// The facts the gate reads, each decided by its own
/// slice before planning, so every pipeline in the
/// scene is built against the pass variant the scene
/// will draw in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InputGate {
    /// A depth-only pass has no colour attachment to
    /// name as an input.
    pub depth_only: bool,
    /// The pass's sample count. One, two or four
    /// samples read in place, per sample whole.
    pub samples: u32,
    /// Raw colour words do not blend, so the read
    /// keeps its copy.
    pub raw_colour: bool,
    /// The device's per-stage input-attachment limit.
    pub per_stage_input_attachments: u32,
    /// The device's per-set input-attachment limit.
    pub set_input_attachments: u32,
}

impl InputGate {
    /// Judge the gate whole. `enabled` is the opt-out
    /// knob, `format_ok` the device format query and
    /// `reader` whether any rasterising draw reads the
    /// destination past the dual-source lowering; each
    /// runs only where the facts before it still allow,
    /// in the order above, so no query or scan runs
    /// where the chain short-circuited before it.
    pub fn allows(
        self,
        enabled: impl FnOnce() -> bool,
        format_ok: impl FnOnce() -> bool,
        reader: impl FnOnce() -> bool,
    ) -> bool {
        !self.depth_only
            && enabled()
            && matches!(self.samples, 1 | 2 | 4)
            && !self.raw_colour
            && format_ok()
            && self.per_stage_input_attachments >= 1
            && self.set_input_attachments >= 1
            && reader()
    }
}

/// One use a colour image is created with, as a plain
/// value. The format query asks for every use at once:
/// a format that cannot carry them together keeps the
/// split path whole, however well it carries each one
/// alone.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ColourUsage(pub u32);

impl ColourUsage {
    pub const COLOUR_ATTACHMENT: Self = Self(1 << 0);
    pub const INPUT_ATTACHMENT: Self = Self(1 << 1);
    pub const TRANSFER_SRC: Self = Self(1 << 2);
    pub const TRANSFER_DST: Self = Self(1 << 3);
    pub const SAMPLED: Self = Self(1 << 4);
    pub const TRANSIENT_ATTACHMENT: Self = Self(1 << 5);

    /// The exact uses the colour attachment image of
    /// one shape is created with, input attachment
    /// included: the set the format query must answer
    /// for at the pass's sample count before the gate
    /// may allow, no wider. A single-sample pass draws
    /// into its retained picture, which later readers
    /// sample and seed copies transfer both ways. A
    /// raw grid's pending attachment stands sampled
    /// for its expansion and transfer-source beside
    /// it. A resolved multisample attachment lives
    /// and dies inside its pass as a transient image:
    /// nothing samples or transfers it, and asking the
    /// format for those uses at a multisample count
    /// denies a spelling the device carries whole.
    pub fn required_for_input(samples: u32, raw_grid: bool) -> Self {
        if samples <= 1 {
            Self(
                Self::COLOUR_ATTACHMENT.0
                    | Self::INPUT_ATTACHMENT.0
                    | Self::TRANSFER_SRC.0
                    | Self::TRANSFER_DST.0
                    | Self::SAMPLED.0,
            )
        } else if raw_grid {
            Self(
                Self::COLOUR_ATTACHMENT.0
                    | Self::INPUT_ATTACHMENT.0
                    | Self::TRANSFER_SRC.0
                    | Self::SAMPLED.0,
            )
        } else {
            Self(
                Self::COLOUR_ATTACHMENT.0
                    | Self::INPUT_ATTACHMENT.0
                    | Self::TRANSIENT_ATTACHMENT.0,
            )
        }
    }

    pub fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }
}

impl std::ops::BitOr for ColourUsage {
    type Output = Self;
    fn bitor(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

/// The layout an attachment reference or a descriptor
/// names, as a plain value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    ColourAttachmentOptimal,
    ShaderReadOnlyOptimal,
    /// The one layout a feedback loop may spell
    /// without an extension: colour write and input
    /// read name it together.
    General,
}

/// Pipeline stages a dependency or barrier orders, as
/// plain bits.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stages(pub u32);

impl Stages {
    pub const FRAGMENT_SHADER: Self = Self(1 << 0);
    pub const COLOUR_ATTACHMENT_OUTPUT: Self = Self(1 << 1);
}

impl std::ops::BitOr for Stages {
    type Output = Self;
    fn bitor(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

/// Accesses a dependency or barrier orders, as plain
/// bits.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Accesses(pub u32);

impl Accesses {
    pub const COLOUR_ATTACHMENT_READ: Self = Self(1 << 0);
    pub const COLOUR_ATTACHMENT_WRITE: Self = Self(1 << 1);
    pub const INPUT_ATTACHMENT_READ: Self = Self(1 << 2);
}

impl std::ops::BitOr for Accesses {
    type Output = Self;
    fn bitor(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

/// One attachment a subpass names, and the layout it
/// names it in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttachmentRef {
    pub attachment: u32,
    pub layout: Layout,
}

/// The subpass self-dependency an input-attachment
/// pass carries: the subpass depends on itself, so a
/// by-region barrier inside it may order colour writes
/// before the fragment read of the same pixels.
/// Without it the barrier is not a legal spelling and
/// the read races the writes it consumes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SelfDependency {
    pub src_subpass: u32,
    pub dst_subpass: u32,
    pub src_stages: Stages,
    pub dst_stages: Stages,
    pub src_accesses: Accesses,
    pub dst_accesses: Accesses,
    /// The dependency is by region: it orders a
    /// fragment's read against writes to its own
    /// pixels, which is exactly the tile-local
    /// feedback the guest read is.
    pub by_region: bool,
}

/// How one pass spells the destination read: the
/// colour reference's layout, the input reference
/// where the read stands in place, the
/// self-dependency that makes the reader barrier
/// legal, and the layout the destination descriptor
/// names. Judged whole from the gate's answer, so the
/// four can never disagree: a general-layout colour
/// reference without the input reference, or an input
/// descriptor in a sampled layout, is a feedback loop
/// spelled half.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PassSpelling {
    pub colour: AttachmentRef,
    pub input: Option<AttachmentRef>,
    pub self_dependency: Option<SelfDependency>,
    pub dest_descriptor_layout: Layout,
}

impl PassSpelling {
    pub fn judge(dest_input: bool) -> Self {
        if !dest_input {
            return Self {
                colour: AttachmentRef {
                    attachment: 0,
                    layout: Layout::ColourAttachmentOptimal,
                },
                input: None,
                self_dependency: None,
                dest_descriptor_layout: Layout::ShaderReadOnlyOptimal,
            };
        }
        let reference = AttachmentRef {
            attachment: 0,
            layout: Layout::General,
        };
        Self {
            colour: reference,
            input: Some(reference),
            self_dependency: Some(SelfDependency {
                src_subpass: 0,
                dst_subpass: 0,
                src_stages: Stages::COLOUR_ATTACHMENT_OUTPUT,
                dst_stages: Stages::FRAGMENT_SHADER | Stages::COLOUR_ATTACHMENT_OUTPUT,
                src_accesses: Accesses::COLOUR_ATTACHMENT_WRITE,
                dst_accesses: Accesses::INPUT_ATTACHMENT_READ
                    | Accesses::COLOUR_ATTACHMENT_READ
                    | Accesses::COLOUR_ATTACHMENT_WRITE,
                by_region: true,
            }),
            dest_descriptor_layout: Layout::General,
        }
    }
}

/// The barrier recorded before one reader draw: the
/// colour earlier draws wrote, in tile memory, ordered
/// before this fragment read, with no pass split and
/// no surface copy. It stands only where the draw
/// reads the destination and the pass serves the read
/// in place; anywhere else it would order nothing at
/// a stall's price.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReaderBarrier {
    pub src_stages: Stages,
    pub dst_stages: Stages,
    pub src_accesses: Accesses,
    pub dst_accesses: Accesses,
    pub by_region: bool,
}

pub fn reader_barrier(needs_dest: bool, dest_input: bool) -> Option<ReaderBarrier> {
    (needs_dest && dest_input).then_some(ReaderBarrier {
        src_stages: Stages::COLOUR_ATTACHMENT_OUTPUT,
        dst_stages: Stages::FRAGMENT_SHADER,
        src_accesses: Accesses::COLOUR_ATTACHMENT_WRITE,
        dst_accesses: Accesses::INPUT_ATTACHMENT_READ,
        by_region: true,
    })
}

// The SPIR-V rewrite. Opcode, capability and decoration
// numbers are the SPIR-V specification's own, named so
// the judgement reads as the shape it checks.
const OP_CAPABILITY: u32 = 17;
const OP_TYPE_INT: u32 = 21;
const OP_TYPE_VECTOR: u32 = 23;
const OP_TYPE_IMAGE: u32 = 25;
const OP_TYPE_SAMPLED_IMAGE: u32 = 27;
const OP_TYPE_POINTER: u32 = 32;
const OP_CONSTANT: u32 = 43;
const OP_CONSTANT_COMPOSITE: u32 = 44;
const OP_FUNCTION: u32 = 54;
const OP_VARIABLE: u32 = 59;
const OP_LOAD: u32 = 61;
const OP_DECORATE: u32 = 71;
const OP_COPY_OBJECT: u32 = 83;
const OP_IMAGE_FETCH: u32 = 95;
const OP_IMAGE_READ: u32 = 98;
const OP_IMAGE: u32 = 100;

const CAPABILITY_INPUT_ATTACHMENT: u32 = 40;
const DECORATION_NON_WRITABLE: u32 = 24;
const DECORATION_BINDING: u32 = 33;
const DECORATION_DESCRIPTOR_SET: u32 = 34;
const DECORATION_INPUT_ATTACHMENT_INDEX: u32 = 43;

/// The dimension a sampled destination declares, and
/// the dimension the rewrite redeclares it under.
const DIM_2D: u32 = 1;
const DIM_SUBPASS_DATA: u32 = 6;
/// The storage class a descriptor variable stands in.
const UNIFORM_CONSTANT: u32 = 0;
/// The sampled operand an input attachment spells: a
/// subpass read is neither sampled with a sampler nor
/// a storage image.
const SAMPLED_INPUT: u32 = 2;
/// Image operand bits a destination fetch may carry:
/// a level, which the read drops, and a sample, which
/// it keeps.
const OPERAND_LOD: u32 = 0x2;
const OPERAND_SAMPLE: u32 = 0x40;
const OPERAND_KNOWN: u32 = OPERAND_LOD | OPERAND_SAMPLE;

/// Why the rewrite refused one module. Named so the
/// log spells the condition; a refused module binds
/// nothing and caches nothing, so the refusal repeats
/// by name instead of a guessed shader drawing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RewriteRefusal {
    /// Not a well-formed module: bad magic, a truncated
    /// instruction, or a length that runs past the end.
    Malformed,
    /// No variable stands at the destination binding.
    DestinationMissing,
    /// More than one variable claims the destination
    /// binding: which one the fragment reads cannot be
    /// judged, so neither is rewritten.
    DestinationAmbiguous,
    /// The destination variable is not the plain
    /// uniform-constant declaration the linker spells:
    /// another storage class, or an initializer the
    /// redeclared variable would drop.
    VariableShape,
    /// The type behind the variable is not a 2D image
    /// the clone can respell.
    ImageTypeShape,
    /// A load of the destination does not yield the
    /// declared type, or nothing loads it at all.
    LoadShape,
    /// An extraction or fetch over the destination is
    /// not the read the linker spells, or nothing
    /// fetches it: a declared destination no fragment
    /// reads is not the shape judged here.
    FetchShape,
    /// No function stands for the cloned types and the
    /// redeclared variable to precede.
    NoFunction,
}

impl RewriteRefusal {
    /// The detail word the log spells beside the
    /// refusal family.
    pub fn detail(self) -> &'static str {
        match self {
            Self::Malformed => "destination module is not well-formed SPIR-V",
            Self::DestinationMissing => "no destination variable at the judged binding",
            Self::DestinationAmbiguous => "two variables claim the destination binding",
            Self::VariableShape => "destination variable is not the declared shape",
            Self::ImageTypeShape => "destination type is not a 2D image",
            Self::LoadShape => "destination load is not the declared shape",
            Self::FetchShape => "destination fetch is not the declared read",
            Self::NoFunction => "destination module declares no function",
        }
    }
}

/// One instruction's word range in a module.
#[derive(Clone, Copy)]
struct Instr {
    start: usize,
    len: usize,
    opcode: u32,
}

impl Instr {
    fn operand(self, words: &[u32], index: usize) -> Option<u32> {
        (index < self.len).then(|| words[self.start + index])
    }
}

/// Parse a module's instructions whole, or refuse it
/// malformed: a length of zero or one running past
/// the end would make every later judgement read the
/// wrong words.
fn instructions(words: &[u32]) -> Result<Vec<Instr>, RewriteRefusal> {
    if words.len() < 5 || words[0] != 0x0723_0203 {
        return Err(RewriteRefusal::Malformed);
    }
    let mut out = Vec::new();
    let mut at = 5;
    while at < words.len() {
        let len = (words[at] >> 16) as usize;
        if len == 0 || at + len > words.len() {
            return Err(RewriteRefusal::Malformed);
        }
        out.push(Instr {
            start: at,
            len,
            opcode: words[at] & 0xffff,
        });
        at += len;
    }
    Ok(out)
}

/// The destination declaration one module spells, as
/// judged: the variable, the types behind it, and the
/// loads, extractions and fetches that read it. Every
/// field is proved before a word is emitted, so the
/// emission cannot half-rewrite a module it then
/// refuses.
struct Destination {
    var: u32,
    /// The texel component type the clone keeps.
    component: u32,
    loads: HashSet<u32>,
    images: HashSet<u32>,
}

/// Judge the destination declaration and its reads
/// whole. The variable is found by its decorations,
/// never by name: names are debug spelling a stripped
/// module does not carry, and the binding is the
/// contract the descriptor set was built against.
fn judge_destination(words: &[u32], instrs: &[Instr]) -> Result<Destination, RewriteRefusal> {
    // Decorations by variable. A repeated decoration
    // stands as its last spelling, as the module
    // declares it; two variables at the one binding is
    // the ambiguity refused below.
    let mut set_of: HashMap<u32, u32> = HashMap::new();
    let mut binding_of: HashMap<u32, u32> = HashMap::new();
    for instr in instrs {
        if instr.opcode == OP_DECORATE && instr.len >= 4 {
            let var = instr.operand(words, 1).ok_or(RewriteRefusal::Malformed)?;
            let value = instr.operand(words, 3).ok_or(RewriteRefusal::Malformed)?;
            match instr.operand(words, 2) {
                Some(DECORATION_DESCRIPTOR_SET) => {
                    set_of.insert(var, value);
                }
                Some(DECORATION_BINDING) => {
                    binding_of.insert(var, value);
                }
                _ => {}
            }
        }
    }
    let mut claimants = set_of.iter().filter(|(id, set)| {
        **set == DESTINATION.set && binding_of.get(id) == Some(&DESTINATION.binding)
    });
    let var = *claimants
        .next()
        .ok_or(RewriteRefusal::DestinationMissing)?
        .0;
    if claimants.next().is_some() {
        return Err(RewriteRefusal::DestinationAmbiguous);
    }

    let find = |opcode: u32, result_at: usize, result: u32| {
        instrs
            .iter()
            .find(|instr| instr.opcode == opcode && instr.operand(words, result_at) == Some(result))
    };
    let var_instr = find(OP_VARIABLE, 2, var).ok_or(RewriteRefusal::VariableShape)?;
    let pointer_type = var_instr
        .operand(words, 1)
        .ok_or(RewriteRefusal::VariableShape)?;
    if var_instr.operand(words, 3) != Some(UNIFORM_CONSTANT) || var_instr.len != 4 {
        return Err(RewriteRefusal::VariableShape);
    }
    let pointer_instr =
        find(OP_TYPE_POINTER, 1, pointer_type).ok_or(RewriteRefusal::ImageTypeShape)?;
    if pointer_instr.operand(words, 2) != Some(UNIFORM_CONSTANT) {
        return Err(RewriteRefusal::ImageTypeShape);
    }
    let pointed_type = pointer_instr
        .operand(words, 3)
        .ok_or(RewriteRefusal::ImageTypeShape)?;
    // A texture loaded without a sampler stands as a
    // bare image type; the sampled-image wrapper is the
    // other spelling the same declaration can take, and
    // the clone respells the image behind either.
    let image_type = match find(OP_TYPE_SAMPLED_IMAGE, 1, pointed_type) {
        Some(wrapper) => wrapper
            .operand(words, 2)
            .ok_or(RewriteRefusal::ImageTypeShape)?,
        None => pointed_type,
    };
    let type_instr = find(OP_TYPE_IMAGE, 1, image_type).ok_or(RewriteRefusal::ImageTypeShape)?;
    if type_instr.operand(words, 3) != Some(DIM_2D) {
        return Err(RewriteRefusal::ImageTypeShape);
    }
    let component = type_instr
        .operand(words, 2)
        .ok_or(RewriteRefusal::ImageTypeShape)?;

    // Every load of the variable must yield the
    // declared type, and something must load it: the
    // redeclared variable yields the cloned type, so a
    // load spelled against another type would read a
    // value of the wrong shape.
    let mut loads = HashSet::new();
    for instr in instrs {
        if instr.opcode == OP_LOAD && instr.operand(words, 3) == Some(var) {
            if instr.operand(words, 1) != Some(pointed_type) {
                return Err(RewriteRefusal::LoadShape);
            }
            loads.insert(instr.operand(words, 2).ok_or(RewriteRefusal::LoadShape)?);
        }
    }
    if loads.is_empty() {
        return Err(RewriteRefusal::LoadShape);
    }
    // Every extraction over those loads must yield the
    // image type; it becomes a copy of the load, which
    // already yields the cloned image.
    let mut images = HashSet::new();
    for instr in instrs {
        if instr.opcode == OP_IMAGE
            && instr
                .operand(words, 3)
                .is_some_and(|load| loads.contains(&load))
        {
            if instr.operand(words, 1) != Some(image_type) {
                return Err(RewriteRefusal::FetchShape);
            }
            images.insert(instr.operand(words, 2).ok_or(RewriteRefusal::FetchShape)?);
        }
    }
    // Every fetch over a load or an extraction must be
    // the destination read: only a level operand (which
    // the read drops) or a sample operand (which it
    // keeps) may ride it, each with its one word, and
    // something must fetch. An operand the read cannot
    // spell (a bias, an offset) would change the texel
    // read, so it refuses whole.
    let mut fetches = 0;
    for instr in instrs {
        if instr.opcode != OP_IMAGE_FETCH {
            continue;
        }
        let image = instr.operand(words, 3).ok_or(RewriteRefusal::FetchShape)?;
        if !images.contains(&image) && !loads.contains(&image) {
            continue;
        }
        fetches += 1;
        if instr.len > 5 {
            let operands = instr.operand(words, 5).ok_or(RewriteRefusal::FetchShape)?;
            if operands & !OPERAND_KNOWN != 0 {
                return Err(RewriteRefusal::FetchShape);
            }
            let mut at = 6;
            for bit in [0x1, 0x2, 0x4, 0x8, 0x10, 0x20, 0x40, 0x80] {
                if operands & bit != 0 {
                    at += 1;
                }
            }
            if at != instr.len {
                return Err(RewriteRefusal::FetchShape);
            }
        }
    }
    if fetches == 0 {
        return Err(RewriteRefusal::FetchShape);
    }
    // Nothing else may consume the variable, a load or
    // an extraction: a sampled use beside the fetch, a
    // copy, a call argument or a query would keep
    // naming the sampled type the redeclared variable
    // no longer yields, and the module would reach the
    // driver invalid instead of refusing here. The
    // opcodes that can consume an image are named; a
    // literal operand that merely equals an id is not
    // a use, so declarations and constants stand apart.
    for instr in instrs {
        let uses = |id: u32| (1..instr.len).any(|at| instr.operand(words, at) == Some(id));
        let consumed = match instr.opcode {
            // Sampled-image construction, every sample,
            // gather, query, read and write spelling,
            // texel pointer, copy, select, phi and call:
            // each names its image operand by id.
            57 | 60 | 83 | 86..=94 | 96 | 97 | 98 | 99 | 101..=107 | 169 | 245 => loads
                .iter()
                .chain(images.iter())
                .chain([&var])
                .any(|id| uses(*id)),
            _ => false,
        };
        if consumed {
            return Err(RewriteRefusal::FetchShape);
        }
    }
    Ok(Destination {
        var,
        component,
        loads,
        images,
    })
}

/// The fresh declarations the rewrite adds, with the
/// ids they take. A subpass read's coordinate is
/// relative to the fragment, so the read names a
/// constant (0, 0), reusing the module's integer type,
/// zero and coordinate where it already spells them:
/// a duplicate declaration is legal but a second
/// spelling of one constant is a word difference no
/// judgement needs.
struct Clones {
    image_type: u32,
    pointer_type: u32,
    zero_coord: u32,
    /// The declarations to emit, in order, each `None`
    /// where the module already spells it.
    int_type: Option<(u32, [u32; 4])>,
    zero: Option<[u32; 4]>,
    vec_type: Option<[u32; 4]>,
    coord: Option<[u32; 5]>,
    next_id: u32,
}

fn judge_clones(words: &[u32], instrs: &[Instr]) -> Clones {
    let find = |opcode: u32, operands: &[u32]| -> Option<u32> {
        instrs.iter().find_map(|instr| {
            (instr.opcode == opcode
                && instr.len == operands.len() + 2
                && operands
                    .iter()
                    .enumerate()
                    .all(|(i, want)| instr.operand(words, i + 2) == Some(*want)))
            .then(|| instr.operand(words, 1))
            .flatten()
        })
    };
    let mut next_id = words[3];
    let mut fresh = || {
        let id = next_id;
        next_id += 1;
        id
    };
    let image_type = fresh();
    let pointer_type = fresh();
    let found_int = find(OP_TYPE_INT, &[32, 1]);
    let int_type_id = found_int.unwrap_or_else(&mut fresh);
    let found_zero = instrs.iter().find_map(|instr| {
        (instr.opcode == OP_CONSTANT
            && instr.operand(words, 1) == Some(int_type_id)
            && instr.len == 4
            && instr.operand(words, 3) == Some(0))
        .then(|| instr.operand(words, 2))
        .flatten()
    });
    let zero_id = found_zero.unwrap_or_else(&mut fresh);
    let found_vec = find(OP_TYPE_VECTOR, &[int_type_id, 2]);
    let vec_type_id = found_vec.unwrap_or_else(&mut fresh);
    let found_coord = instrs.iter().find_map(|instr| {
        (instr.opcode == OP_CONSTANT_COMPOSITE
            && instr.operand(words, 1) == Some(vec_type_id)
            && instr.len == 5
            && instr.operand(words, 3) == Some(zero_id)
            && instr.operand(words, 4) == Some(zero_id))
        .then(|| instr.operand(words, 2))
        .flatten()
    });
    let zero_coord = found_coord.unwrap_or_else(&mut fresh);
    Clones {
        image_type,
        pointer_type,
        zero_coord,
        int_type: found_int
            .is_none()
            .then_some((int_type_id, [(4 << 16) | OP_TYPE_INT, int_type_id, 32, 1])),
        zero: found_zero
            .is_none()
            .then_some([(4 << 16) | OP_CONSTANT, int_type_id, zero_id, 0]),
        vec_type: found_vec.is_none().then_some([
            (4 << 16) | OP_TYPE_VECTOR,
            vec_type_id,
            int_type_id,
            2,
        ]),
        coord: found_coord.is_none().then_some([
            (5 << 16) | OP_CONSTANT_COMPOSITE,
            vec_type_id,
            zero_coord,
            zero_id,
            zero_id,
        ]),
        next_id,
    }
}

/// Rewrite the destination texture of one translated
/// module into an input attachment, or refuse it whole
/// by name. `multisampled` matches the pass's sample
/// count, as the cloned type declares it: the gate
/// serves single-sample passes in place, and the
/// multisampled spelling stands for a pass whose read
/// keeps its sample operand.
pub fn rewrite_destination(words: &[u32], multisampled: bool) -> Result<Vec<u32>, RewriteRefusal> {
    let instrs = instructions(words)?;
    let dest = judge_destination(words, &instrs)?;
    let clones = judge_clones(words, &instrs);
    let first_function = instrs
        .iter()
        .find(|instr| instr.opcode == OP_FUNCTION)
        .map(|instr| instr.start)
        .ok_or(RewriteRefusal::NoFunction)?;
    let has_capability = instrs.iter().any(|instr| {
        instr.opcode == OP_CAPABILITY
            && instr.operand(words, 1) == Some(CAPABILITY_INPUT_ATTACHMENT)
    });
    let last_capability = instrs
        .iter()
        .rev()
        .find(|instr| instr.opcode == OP_CAPABILITY)
        .map(|instr| instr.start);

    let mut out: Vec<u32> = Vec::with_capacity(words.len() + 32);
    out.extend_from_slice(&words[..5]);
    out[3] = clones.next_id;
    // The cloned types and the redeclared variable go
    // just before the first function, at the end of the
    // type and global section: the translation
    // interleaves its globals, so inserting at the
    // first variable can put the clones ahead of
    // declarations they must follow. The original
    // variable stands down; its decorations stay,
    // naming the same id.
    let mut types_inserted = false;
    if !has_capability && last_capability.is_none() {
        // No capability section stands to extend: the
        // input-attachment capability opens the module,
        // where the capability section belongs, rather
        // than the rewrite emitting a module that reads
        // a subpass input it never declared.
        out.extend_from_slice(&[(2 << 16) | OP_CAPABILITY, CAPABILITY_INPUT_ATTACHMENT]);
    }
    for instr in &instrs {
        if instr.opcode == OP_VARIABLE && instr.operand(words, 2) == Some(dest.var) {
            continue;
        }
        if !types_inserted && instr.start >= first_function {
            if let Some((_, decl)) = clones.int_type {
                out.extend_from_slice(&decl);
            }
            if let Some(decl) = clones.zero {
                out.extend_from_slice(&decl);
            }
            if let Some(decl) = clones.vec_type {
                out.extend_from_slice(&decl);
            }
            if let Some(decl) = clones.coord {
                out.extend_from_slice(&decl);
            }
            // The cloned image type: the texel component
            // kept, subpass data, no depth, not arrayed,
            // multisampled as the pass is, the input
            // sampled operand, unknown format.
            out.extend_from_slice(&[
                (9 << 16) | OP_TYPE_IMAGE,
                clones.image_type,
                dest.component,
                DIM_SUBPASS_DATA,
                0,
                0,
                multisampled as u32,
                SAMPLED_INPUT,
                0,
            ]);
            out.extend_from_slice(&[
                (4 << 16) | OP_TYPE_POINTER,
                clones.pointer_type,
                UNIFORM_CONSTANT,
                clones.image_type,
            ]);
            out.extend_from_slice(&[
                (4 << 16) | OP_VARIABLE,
                clones.pointer_type,
                dest.var,
                UNIFORM_CONSTANT,
            ]);
            types_inserted = true;
        }
        let start = out.len();
        out.extend_from_slice(&words[instr.start..instr.start + instr.len]);
        match instr.opcode {
            OP_CAPABILITY if !has_capability && last_capability == Some(instr.start) => {
                out.extend_from_slice(&[(2 << 16) | OP_CAPABILITY, CAPABILITY_INPUT_ATTACHMENT]);
            }
            OP_LOAD
                if instr
                    .operand(words, 2)
                    .is_some_and(|load| dest.loads.contains(&load)) =>
            {
                out[start + 1] = clones.image_type;
            }
            OP_IMAGE
                if instr
                    .operand(words, 2)
                    .is_some_and(|image| dest.images.contains(&image)) =>
            {
                // The load already yields the image; the
                // extraction becomes a copy of it.
                out[start] = (instr.len as u32) << 16 | OP_COPY_OBJECT;
                out[start + 1] = clones.image_type;
            }
            OP_IMAGE_FETCH => {
                let image = instr.operand(words, 3).ok_or(RewriteRefusal::FetchShape)?;
                if dest.images.contains(&image) || dest.loads.contains(&image) {
                    // A read over the fragment's own
                    // coordinate, keeping only a sample
                    // operand: the level a fetch names has
                    // no spelling in a subpass read.
                    let mut read = vec![
                        0,
                        instr.operand(words, 1).ok_or(RewriteRefusal::FetchShape)?,
                        instr.operand(words, 2).ok_or(RewriteRefusal::FetchShape)?,
                        image,
                        clones.zero_coord,
                    ];
                    if instr.len > 5 {
                        let operands = instr.operand(words, 5).ok_or(RewriteRefusal::FetchShape)?;
                        if operands & OPERAND_SAMPLE != 0 {
                            let mut at = 6;
                            for bit in [0x1, OPERAND_LOD, 0x4, 0x8, 0x10, 0x20] {
                                if operands & bit != 0 {
                                    at += 1;
                                }
                            }
                            read.push(OPERAND_SAMPLE);
                            read.push(instr.operand(words, at).ok_or(RewriteRefusal::FetchShape)?);
                        }
                    }
                    read[0] = (read.len() as u32) << 16 | OP_IMAGE_READ;
                    out.truncate(start);
                    out.extend_from_slice(&read);
                }
            }
            OP_DECORATE
                if instr.operand(words, 1) == Some(dest.var)
                    && instr.operand(words, 2) == Some(DECORATION_BINDING) =>
            {
                // The input index stands beside the
                // binding, and the variable is
                // non-writable: a fragment reads the
                // attachment, it never stores through
                // the declaration.
                out.extend_from_slice(&[
                    (4 << 16) | OP_DECORATE,
                    dest.var,
                    DECORATION_INPUT_ATTACHMENT_INDEX,
                    0,
                ]);
                out.extend_from_slice(&[
                    (3 << 16) | OP_DECORATE,
                    dest.var,
                    DECORATION_NON_WRITABLE,
                ]);
            }
            _ => {}
        }
    }
    if !types_inserted {
        return Err(RewriteRefusal::NoFunction);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::renderer::shader::translate;

    fn gate() -> InputGate {
        InputGate {
            depth_only: false,
            samples: 1,
            raw_colour: false,
            per_stage_input_attachments: 1,
            set_input_attachments: 1,
        }
    }

    #[test]
    fn the_gate_allows_only_the_servable_shape_in_order() {
        assert!(enabled(false));
        assert!(!enabled(true));
        assert!(gate().allows(|| true, || true, || true));
        // Each seam denies whole, and a denial never
        // reaches the next seam.
        assert!(!gate().allows(
            || false,
            || panic!("format query reached"),
            || panic!("reader scan reached")
        ));
        assert!(!gate().allows(|| true, || false, || panic!("reader scan reached")));
        assert!(!gate().allows(|| true, || true, || false));
        // A depth-only pass never reads the knob.
        assert!(
            !InputGate {
                depth_only: true,
                ..gate()
            }
            .allows(
                || panic!("knob read reached"),
                || panic!("format query reached"),
                || panic!("reader scan reached")
            )
        );
        for deny in [
            InputGate {
                samples: 3,
                ..gate()
            },
            InputGate {
                raw_colour: true,
                ..gate()
            },
        ] {
            assert!(!deny.allows(
                || true,
                || panic!("format query reached"),
                || { panic!("reader scan reached") }
            ));
        }
        for deny in [
            InputGate {
                per_stage_input_attachments: 0,
                ..gate()
            },
            InputGate {
                set_input_attachments: 0,
                ..gate()
            },
        ] {
            assert!(!deny.allows(|| true, || true, || panic!("reader scan reached")));
        }
        // The format ask is the attachment image's own
        // creation uses per shape, never wider: the
        // retained picture single-sample, the pending
        // attachment over a raw grid, and the transient
        // attachment resolving in-pass, which nothing
        // samples or transfers.
        let retained = ColourUsage::required_for_input(1, false);
        assert!(retained.contains(ColourUsage::INPUT_ATTACHMENT));
        assert!(retained.contains(ColourUsage::SAMPLED));
        assert!(retained.contains(ColourUsage::TRANSFER_DST));
        assert!(!retained.contains(ColourUsage::TRANSIENT_ATTACHMENT));
        let raw = ColourUsage::required_for_input(4, true);
        assert!(raw.contains(ColourUsage::INPUT_ATTACHMENT));
        assert!(raw.contains(ColourUsage::SAMPLED));
        assert!(raw.contains(ColourUsage::TRANSFER_SRC));
        assert!(!raw.contains(ColourUsage::TRANSFER_DST));
        assert!(!raw.contains(ColourUsage::TRANSIENT_ATTACHMENT));
        let resolved = ColourUsage::required_for_input(4, false);
        assert!(resolved.contains(ColourUsage::INPUT_ATTACHMENT));
        assert!(resolved.contains(ColourUsage::TRANSIENT_ATTACHMENT));
        assert!(!resolved.contains(ColourUsage::SAMPLED));
        assert!(!resolved.contains(ColourUsage::TRANSFER_SRC));
        assert!(!resolved.contains(ColourUsage::TRANSFER_DST));
    }

    #[test]
    fn the_pass_spelling_judges_whole() {
        let plain = PassSpelling::judge(false);
        assert_eq!(plain.colour.layout, Layout::ColourAttachmentOptimal);
        assert!(plain.input.is_none());
        assert!(plain.self_dependency.is_none());
        assert_eq!(plain.dest_descriptor_layout, Layout::ShaderReadOnlyOptimal);
        assert!(reader_barrier(true, false).is_none());
        assert!(reader_barrier(false, true).is_none());

        let input = PassSpelling::judge(true);
        assert_eq!(input.colour, input.input.expect("input reference"));
        assert_eq!(input.colour.layout, Layout::General);
        assert_eq!(input.dest_descriptor_layout, Layout::General);
        let dependency = input.self_dependency.expect("self-dependency");
        assert_eq!((dependency.src_subpass, dependency.dst_subpass), (0, 0));
        assert!(dependency.by_region);
        assert_eq!(
            dependency.dst_accesses,
            Accesses::INPUT_ATTACHMENT_READ
                | Accesses::COLOUR_ATTACHMENT_READ
                | Accesses::COLOUR_ATTACHMENT_WRITE
        );
        let barrier = reader_barrier(true, true).expect("reader barrier");
        assert!(barrier.by_region);
        assert_eq!(barrier.dst_accesses, Accesses::INPUT_ATTACHMENT_READ);
    }

    const READER: &str = "@group(2) @binding(0) var tex: texture_2d<f32>;\n\
         @group(2) @binding(1) var samp: sampler;\n\
         @group(3) @binding(1) var gxp_dst: texture_2d<f32>;\n\
         @vertex fn vs_main() -> @builtin(position) vec4<f32> \
             { return vec4<f32>(0.0); }\n\
         @fragment fn fs_main(@builtin(position) pos: vec4<f32>) \
             -> @location(0) vec4<f32> {\n\
         \x20 let dst = textureLoad(gxp_dst, vec2<i32>(pos.xy), 0);\n\
         \x20 let sampled = textureSample(tex, samp, pos.xy / 960.0);\n\
         \x20 return dst + sampled;\n}";

    fn opcodes(words: &[u32]) -> Vec<u32> {
        instructions(words)
            .expect("well-formed")
            .iter()
            .map(|instr| instr.opcode)
            .collect()
    }

    #[test]
    fn the_destination_becomes_a_subpass_input() {
        let words = translate(READER, None).expect("reader words");
        for multisampled in [false, true] {
            let rewritten = rewrite_destination(&words, multisampled).expect("rewrite");
            let ops = opcodes(&rewritten);
            assert!(ops.contains(&OP_IMAGE_READ), "no read: {ops:?}");
            assert!(!ops.contains(&OP_IMAGE_FETCH), "fetch survives: {ops:?}");
            let instrs = instructions(&rewritten).expect("well-formed");
            let dims: Vec<u32> = instrs
                .iter()
                .filter(|instr| instr.opcode == OP_TYPE_IMAGE)
                .map(|instr| rewritten[instr.start + 3])
                .collect();
            assert_eq!(
                dims.iter().filter(|dim| **dim == DIM_SUBPASS_DATA).count(),
                1
            );
            assert!(dims.contains(&DIM_2D), "sampled type lost: {dims:?}");
            // The cloned type declares the pass's
            // sample spelling.
            let clone = instrs
                .iter()
                .find(|instr| {
                    instr.opcode == OP_TYPE_IMAGE && rewritten[instr.start + 3] == DIM_SUBPASS_DATA
                })
                .expect("clone");
            assert_eq!(rewritten[clone.start + 6], multisampled as u32);
            assert!(instrs.iter().any(|instr| {
                instr.opcode == OP_DECORATE
                    && rewritten[instr.start + 2] == DECORATION_INPUT_ATTACHMENT_INDEX
            }));
            assert!(instrs.iter().any(|instr| {
                instr.opcode == OP_CAPABILITY
                    && rewritten[instr.start + 1] == CAPABILITY_INPUT_ATTACHMENT
            }));
            assert!(rewritten[3] > words[3]);
        }
    }

    #[test]
    fn an_unrecognised_module_refuses_by_name() {
        let plain = translate(
            "@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }",
            None,
        )
        .expect("plain words");
        assert_eq!(
            rewrite_destination(&plain, false),
            Err(RewriteRefusal::DestinationMissing)
        );
        assert_eq!(
            rewrite_destination(&[0; 8], false),
            Err(RewriteRefusal::Malformed)
        );
        assert_eq!(
            rewrite_destination(&[], false),
            Err(RewriteRefusal::Malformed)
        );
        // A declared destination nothing fetches is not
        // the read judged here.
        let declared = translate(
            "@group(3) @binding(1) var gxp_dst: texture_2d<f32>;\n\
             @fragment fn fs_main() -> @location(0) vec4<f32> \
                 { return vec4<f32>(1.0); }",
            None,
        )
        .expect("declared words");
        assert!(rewrite_destination(&declared, false).is_err());
    }

    #[test]
    fn a_sampled_use_beside_the_fetch_refuses() {
        // Sampling the destination beside fetching it
        // would keep naming the sampled type after the
        // variable is redeclared, so the whole module
        // refuses instead of reaching the driver invalid.
        let mixed = translate(
            "@group(2) @binding(1) var samp: sampler;\n\
             @group(3) @binding(1) var gxp_dst: texture_2d<f32>;\n\
             @fragment fn fs_main(@builtin(position) pos: vec4<f32>) \
                 -> @location(0) vec4<f32> {\n\
             \x20 return textureLoad(gxp_dst, vec2<i32>(pos.xy), 0)\n\
             \x20   + textureSample(gxp_dst, samp, pos.xy / 960.0);\n}",
            None,
        )
        .expect("mixed words");
        assert_eq!(
            rewrite_destination(&mixed, false),
            Err(RewriteRefusal::FetchShape)
        );
        // Rewriting an already rewritten module refuses:
        // its destination already stands as subpass data.
        let words = translate(READER, None).expect("reader words");
        let rewritten = rewrite_destination(&words, false).expect("rewrite");
        assert!(rewrite_destination(&rewritten, false).is_err());
    }

    /// Speed shape, run explicitly. Synthetic: rewriting
    /// one reader module on this host only. It prices
    /// the rewrite, not either renderer or a phone
    /// frame, and no gain is claimed from it.
    #[test]
    #[ignore = "bench: run with --ignored"]
    fn bench_rewrite_synthetic() {
        let words = translate(READER, None).expect("reader words");
        let rounds = 20_000;
        let start = std::time::Instant::now();
        for _ in 0..rounds {
            std::hint::black_box(rewrite_destination(&words, false).expect("rewrite"));
        }
        eprintln!(
            "destination rewrite (synthetic): x{rounds} {:?}",
            start.elapsed()
        );
    }
}

