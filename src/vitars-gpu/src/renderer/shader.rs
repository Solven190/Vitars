//! Shader recording foundation, written from zero for the
//! refounded renderer (`docs/vulkan-restructure.md`, restart
//! 2026-12-27).
//!
//! One place spells how a linked guest module becomes the
//! SPIR-V words a pipeline binds, so no recording site
//! re-derives a rule a black screen once taught:
//!
//! - the SPIR-V rules are named constants with their reason
//!   beside each: no coordinate adjustment, no forced loop
//!   bounding, SPIR-V 1.3 exactly where f16 is enabled and
//!   the 1.0 floor otherwise, and the four-set binding
//!   layout the linker declares, spelled as values the
//!   descriptor judgement and the dual-run comparison both
//!   read;
//! - the clip fixup is judged here whole, on top of the
//!   factors `transform` already judged: the clip-w sign
//!   correction (a per-draw uniform word, never baked into
//!   the module, because the verdict is measured per pass),
//!   the guest depth mapping applied projectively, the
//!   vertical sense and window-pixel mapping read from the
//!   same uniform block, and the depth clamp spelled in
//!   the rasteriser per fragment where the device offers
//!   it, in the vertex stage per vertex only where it does
//!   not. A module with no clip assignment in the
//!   linker's spelling refuses by name rather than
//!   recording with the correction missing; a repeated
//!   assignment wraps its first and leaves the rest as
//!   written, as the proven fixup spells it;
//! - translated words are cached by program identity: the
//!   vertex and fragment program hashes, the module
//!   spelling (depth-clamp arm, fragment elision,
//!   destination-input shape) and a hash of the linked
//!   source as the bucket, with the source text itself
//!   compared on a hit, so a hash collision or the same
//!   blobs linked under different options can never bind
//!   another program's words. A draw naming its linked
//!   program allocation instead proves the same source by
//!   that allocation's identity, held weakly, and pays no
//!   gate scan, hash or text compare a draw; the device
//!   answers stand in that key, so words cached under one
//!   device never bind under another. Pipeline-state
//!   variants of one program share the entry; a refused
//!   translation caches nothing, so the refusal repeats
//!   by name.
//!
//! What this file does not do yet, named: guest draws do
//! not record through it (attributes, textures, state,
//! MSAA and retained surfaces are their own slices).
//! The clip-w verdict measurement that feeds
//! [`ClipWMode`] its measured answer stands in
//! `clip`. No Vulkan handles live here; the
//! caller creates the module from the words, as the
//! pipeline cache will own that lifetime at the swap.

use std::collections::HashMap;
use std::sync::{Arc, Weak};

use super::device::EnabledFeatures;
use super::transform::ClipTransform;
use crate::vulkan::refusal::IneligibleReason;

/// No coordinate adjustment. The linked module is authored
/// in Vulkan clip space and the clip fixup owns the
/// vertical sense; Naga's WebGPU adjustment negates clip y
/// again, which double-flips every guest scene against the
/// positive-height viewport `transform` judges.
pub const ADJUST_COORDINATE_SPACE: bool = false;

/// No forced loop bounding. The counter Naga otherwise
/// wraps around every loop taxes each iteration of every
/// guest loop and changes no terminating program's result:
/// a guest loop that never terminates hangs the console's
/// GPU too, and no watchdog lets a draw reach the bound.
pub const FORCE_LOOP_BOUNDING: bool = false;

/// The SPIR-V version a module without f16 carries: the
/// floor every device this renderer opens accepts.
pub const SPIRV_FLOOR: (u8, u8) = (1, 0);

/// The SPIR-V version an f16 module carries: float16 types
/// need 1.3, which a device offering shader float16
/// (Vulkan 1.1 or newer) accepts.
pub const SPIRV_F16: (u8, u8) = (1, 3);

/// The WGSL directive that selects the f16 arm. Read as a
/// substring, exactly as the proven path reads it, so the
/// version judgement cannot drift from the words it names.
pub const F16_ENABLE: &str = "enable f16";

/// Whether one module's source enables f16.
pub fn enables_f16(wgsl: &str) -> bool {
    wgsl.contains(F16_ENABLE)
}

/// The SPIR-V version one module's words carry.
pub fn spirv_version(wgsl: &str) -> (u8, u8) {
    if enables_f16(wgsl) {
        SPIRV_F16
    } else {
        SPIRV_FLOOR
    }
}

/// One descriptor binding the linked module declares: a set
/// and a binding inside it. The layout is fixed; a change
/// here is a cache-version change, because cached words
/// declare these numbers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Binding {
    pub set: u32,
    pub binding: u32,
}

const fn at(set: u32, binding: u32) -> Binding {
    Binding { set, binding }
}

/// Descriptor sets one guest pipeline binds. Empty sets
/// still get a layout, so set numbers never shift.
pub const SET_COUNT: u32 = 4;

/// Vertex SA uniform block.
pub const VERTEX_SA: Binding = at(0, 0);
/// Vertex guest-memory window, beside its SA block.
pub const VERTEX_MEM_WINDOW: Binding = at(0, 1);
/// Fragment SA uniform block.
pub const FRAGMENT_SA: Binding = at(1, 0);
/// Fragment guest-memory window, beside its SA block.
pub const FRAGMENT_MEM_WINDOW: Binding = at(1, 1);
/// Sampled images and samplers, fragment pairs first and
/// vertex pairs after them: the stages number their units
/// independently, so the pairs cannot share a binding.
pub const SAMPLER_SET: u32 = 2;
/// The clip/depth uniform block both stages read: range,
/// fit, viewport sense and texture bias lanes.
pub const CLIP_BLOCK: Binding = at(3, 0);
/// The destination colour a fragment reads for itself,
/// sampled or as an input attachment as judged.
pub const DESTINATION: Binding = at(3, 1);
/// The writable mirror a storing fragment declares. The
/// proven renderer refuses store windows whole, so this
/// binding is named for the declaration, never bound.
pub const STORE_MIRROR: Binding = at(3, 2);
/// The store-window headers beside the mirror, refused
/// with it.
pub const STORE_HEADER: Binding = at(3, 3);

/// The texture and sampler bindings of the `index`-th
/// fragment sampler pair, in ascending unit order.
pub fn fragment_sampler_pair(index: u32) -> (Binding, Binding) {
    (at(SAMPLER_SET, index * 2), at(SAMPLER_SET, index * 2 + 1))
}

/// The texture and sampler bindings of the `index`-th
/// vertex sampler pair, after every fragment pair.
pub fn vertex_sampler_pair(fragment_pairs: u32, index: u32) -> (Binding, Binding) {
    fragment_sampler_pair(fragment_pairs + index)
}

/// Which stages read one binding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    Vertex,
    Fragment,
    Both,
}

/// What one binding holds, as plain values: the recording
/// judgement spells the Vulkan descriptor type from this,
/// and dynamic buffer spellings are a layout decision,
/// never a shader one (the module declares the same
/// blocks either way).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DescriptorKind {
    Uniform,
    UniformDynamic,
    Storage,
    StorageDynamic,
    SampledImage,
    Sampler,
    InputAttachment,
}

/// One set-layout binding: its number, kind and readers.
/// A layout's shape is its bindings whole, in order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SetBinding {
    pub binding: u32,
    pub kind: DescriptorKind,
    pub stage: Stage,
}

/// The shape one guest pipeline's bindings are judged
/// from: SA lanes per stage, memory windows as
/// `Some(storage)` where a program loads guest memory,
/// sampler pair counts, the destination spelling, and the
/// device's dynamic-descriptor counts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BindingShape {
    pub vertex_sa_lanes: u32,
    pub fragment_sa_lanes: u32,
    pub mem_windows: [Option<bool>; 2],
    pub fragment_samplers: usize,
    pub vertex_samplers: usize,
    pub needs_dest: bool,
    pub dest_input: bool,
    pub max_uniform_dynamic: u32,
    pub max_storage_dynamic: u32,
}

/// The four set layouts one shape spells, and whether
/// sets 0, 1 and 3 bind their buffers dynamically so
/// draws through one pipeline can share them per scene.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GuestBindings {
    pub sets: [Vec<SetBinding>; 4],
    pub dynamic: bool,
}

/// Judge the binding layout whole, once. Dynamic buffers
/// where the device carries the counts a set needs (two
/// uniform, one storage); the destination is an input
/// attachment only where the scene serves the read in
/// place, a sampled image otherwise.
pub fn guest_bindings(shape: &BindingShape) -> GuestBindings {
    let dynamic = shape.max_uniform_dynamic >= 2 && shape.max_storage_dynamic >= 1;
    let uniform = if dynamic {
        DescriptorKind::UniformDynamic
    } else {
        DescriptorKind::Uniform
    };
    let stage_set = |lanes: u32, window: Option<bool>, stage: Stage| {
        let mut bindings = Vec::with_capacity(2);
        if lanes > 0 {
            bindings.push(SetBinding {
                binding: 0,
                kind: uniform,
                stage,
            });
        }
        if let Some(storage) = window {
            bindings.push(SetBinding {
                binding: 1,
                kind: match (storage, dynamic) {
                    (true, true) => DescriptorKind::StorageDynamic,
                    (true, false) => DescriptorKind::Storage,
                    (false, _) => uniform,
                },
                stage,
            });
        }
        bindings
    };
    let mut samplers = Vec::with_capacity((shape.fragment_samplers + shape.vertex_samplers) * 2);
    for index in 0..shape.fragment_samplers as u32 {
        let (texture, sampler) = fragment_sampler_pair(index);
        samplers.push(SetBinding {
            binding: texture.binding,
            kind: DescriptorKind::SampledImage,
            stage: Stage::Fragment,
        });
        samplers.push(SetBinding {
            binding: sampler.binding,
            kind: DescriptorKind::Sampler,
            stage: Stage::Fragment,
        });
    }
    for index in 0..shape.vertex_samplers as u32 {
        let (texture, sampler) = vertex_sampler_pair(shape.fragment_samplers as u32, index);
        samplers.push(SetBinding {
            binding: texture.binding,
            kind: DescriptorKind::SampledImage,
            stage: Stage::Vertex,
        });
        samplers.push(SetBinding {
            binding: sampler.binding,
            kind: DescriptorKind::Sampler,
            stage: Stage::Vertex,
        });
    }
    let mut clip_set = vec![SetBinding {
        binding: CLIP_BLOCK.binding,
        kind: uniform,
        stage: Stage::Both,
    }];
    if shape.needs_dest {
        clip_set.push(SetBinding {
            binding: DESTINATION.binding,
            kind: if shape.dest_input {
                DescriptorKind::InputAttachment
            } else {
                DescriptorKind::SampledImage
            },
            stage: Stage::Fragment,
        });
    }
    GuestBindings {
        sets: [
            stage_set(shape.vertex_sa_lanes, shape.mem_windows[0], Stage::Vertex),
            stage_set(
                shape.fragment_sa_lanes,
                shape.mem_windows[1],
                Stage::Fragment,
            ),
            samplers,
            clip_set,
        ],
        dynamic,
    }
}

/// Whether one draw's sampler counts stand inside the
/// device's descriptor limits whole: per-stage samplers,
/// per-stage sampled images, set samplers and set sampled
/// images, in that order. A destination copy stands one
/// more sampled image in the fragment stage beside the
/// sampler pairs, in its own set: it counts against the
/// stage limit whole and against no set count. Pure, so
/// refusal is testable without a device.
pub fn sampler_counts_stand(
    fragment_samplers: u32,
    vertex_samplers: u32,
    dest_sampled: bool,
    limits: (u32, u32, u32, u32),
) -> bool {
    let (stage_samplers, stage_images, set_samplers, set_images) = limits;
    fragment_samplers <= stage_samplers
        && vertex_samplers <= stage_samplers
        && fragment_samplers + u32::from(dest_sampled) <= stage_images
        && vertex_samplers <= stage_images
        && fragment_samplers + vertex_samplers <= set_samplers
        && fragment_samplers + vertex_samplers <= set_images
}

/// How the clip-w sign correction is chosen. A guest
/// projection may put clip `w` negative in front of the
/// camera, naming every visible point on the half of the
/// homogeneous line Vulkan clips away; the correction is
/// measured per pass, never per vertex, because a
/// per-vertex sign flip would pull behind-eye geometry
/// into view.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ClipWMode {
    /// Never correct.
    Off,
    /// Measure per pass and flip `w` alone where the
    /// projection is negative: the measured spelling,
    /// because the guest's x, y and z are right and only
    /// the sign of `w` is wrong.
    #[default]
    Auto,
    /// Negate the whole clip vector where `Auto` would
    /// correct: the same homogeneous point, so it lifts
    /// the clip and changes nothing else.
    Negate,
    /// Correct every pass without measuring, for a pass
    /// whose vertex programs cannot be interpreted.
    Force,
}

impl ClipWMode {
    /// Judge a `VITARS_GXP_NEGW` value. Only the exact
    /// spellings select a mode; anything else measures.
    pub fn from_knob(value: Option<&str>) -> Self {
        match value {
            Some("0") | Some("off") => Self::Off,
            Some("negate") => Self::Negate,
            Some("force") => Self::Force,
            _ => Self::Auto,
        }
    }

    /// Whether a pass takes the correction under this
    /// mode, given the measured verdict where one exists.
    pub fn takes_correction(self, measured: bool) -> bool {
        match self {
            Self::Off => false,
            Self::Force => true,
            Self::Auto | Self::Negate => measured,
        }
    }

    /// The uniform word one draw's clip block carries:
    /// 1 uncorrected under every mode, -1 where a
    /// corrected draw negates the whole vector, 2 where
    /// it flips `w` alone. The two corrections are
    /// different renders, not two spellings of one.
    pub fn sign_word(self, corrected: bool) -> f32 {
        match (corrected, self) {
            (false, _) => 1.0,
            (true, Self::Negate) => -1.0,
            (true, _) => 2.0,
        }
    }
}

/// The clip-w correction one sign word names, applied on
/// the CPU exactly as the vertex stage applies it, so
/// bounds and recording judgement read the same position
/// the shader writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClipW {
    None,
    NegateWhole,
    FlipW,
}

impl ClipW {
    pub fn from_sign_word(word: f32) -> Self {
        if word < 0.0 {
            Self::NegateWhole
        } else if word > 1.5 {
            Self::FlipW
        } else {
            Self::None
        }
    }

    pub fn apply(self, [x, y, z, w]: [f32; 4]) -> [f32; 4] {
        match self {
            Self::None => [x, y, z, w],
            Self::NegateWhole => [-x, -y, -z, -w],
            Self::FlipW => [x, y, z, -w],
        }
    }
}

/// Patch the measured clip-w verdict into one draw's
/// judged clip factors. The sign rides the clip bind
/// entry, so a changed verdict rebinds exactly there and
/// an unchanged one records nothing.
pub fn patch_clip_w(clip: ClipTransform, mode: ClipWMode, corrected: bool) -> ClipTransform {
    clip.with_w_sign(mode.sign_word(corrected))
}

/// Where window depth is clamped to the clip volume. The
/// guest hardware clamps per fragment; it does not clip
/// on depth.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DepthClamp {
    /// The rasteriser clamps each fragment: the guest
    /// behaviour, and the pipeline enables it.
    Rasteriser,
    /// No rasteriser clamp on this device, so the vertex
    /// stage clamps each vertex projectively. It bends
    /// the depth plane of a triangle straddling the
    /// camera, which is why it is the fallback arm only,
    /// never spelled beside the rasteriser's.
    ShaderVertex,
}

impl DepthClamp {
    pub fn judge(device_depth_clamp: bool) -> Self {
        if device_depth_clamp {
            Self::Rasteriser
        } else {
            Self::ShaderVertex
        }
    }

    /// The pipeline's depth-clamp enable, which the
    /// pipeline key bakes: it must agree with the module
    /// spelling, or depth clamps twice or not at all.
    pub fn pipeline_enable(self) -> bool {
        self == Self::Rasteriser
    }

    /// Whether the clip fixup spells the per-vertex clamp.
    pub fn in_shader(self) -> bool {
        self == Self::ShaderVertex
    }
}

/// How a module spells the destination read. The
/// input-attachment rewrite is the only sample-count
/// spelling in the words, so it is part of the module
/// identity even before its slice lands.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum DestInput {
    #[default]
    None,
    Single,
    Multisample,
}

impl DestInput {
    pub fn judge(needs_dest: bool, dest_input: bool, samples: u32) -> Self {
        if needs_dest && dest_input {
            if samples > 1 {
                Self::Multisample
            } else {
                Self::Single
            }
        } else {
            Self::None
        }
    }
}

/// The device answers shader judgement reads, as plain
/// values decided once in `device`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ShaderDevice {
    pub shader_float16: bool,
    pub depth_clamp: bool,
    pub spirv_1_3: bool,
}

impl From<EnabledFeatures> for ShaderDevice {
    fn from(features: EnabledFeatures) -> Self {
        Self {
            shader_float16: features.shader_float16,
            depth_clamp: features.depth_clamp,
            spirv_1_3: features.spirv_1_3,
        }
    }
}

/// How one program's words are spelled: every choice that
/// changes the words and nothing that does not, so
/// pipeline-state variants share one cache entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Spelling {
    pub depth_clamp: DepthClamp,
    /// The fragment body is elided: the words carry the
    /// vertex entry alone and the draw binds the trivial
    /// fragment, so no varying is interpolated for it.
    pub fragment_elided: bool,
    pub dest: DestInput,
}

impl Spelling {
    pub fn judge(device: ShaderDevice, fragment_elided: bool, dest: DestInput) -> Self {
        Self {
            depth_clamp: DepthClamp::judge(device.depth_clamp),
            fragment_elided,
            dest,
        }
    }
}

/// Why translating one module refused. Named so the log
/// spells the condition; a refused module caches nothing
/// and records nothing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ShaderRefusal {
    /// No clip assignment to wrap: recording without the
    /// correction would clip the guest's far half away.
    ClipAssignmentMissing,
    /// The module enables f16 on a device without the
    /// feature: refuse by name rather than fail creation.
    F16WithoutFeature,
    /// The module enables f16 where SPIR-V 1.3 is not
    /// allowed on this device.
    F16WithoutSpirv13,
    /// The destination declaration is not the shape
    /// the input-attachment rewrite judges, so the
    /// module refuses whole rather than binding a
    /// guessed shader.
    DestInputUnrecognised {
        dest: DestInput,
        refusal: super::input::RewriteRefusal,
    },
    /// Naga refused the module, with its reason.
    Translate(String),
}

impl ShaderRefusal {
    /// The refusal family this judgement counts under, in
    /// the contract the dual-run gate compares.
    pub fn family(&self) -> IneligibleReason {
        match self {
            Self::ClipAssignmentMissing => IneligibleReason::ClipFixup,
            _ => IneligibleReason::LinkFailed,
        }
    }

    /// The detail word the log spells beside the family.
    pub fn detail(&self) -> String {
        match self {
            Self::ClipAssignmentMissing => {
                "no out.position assignment to wrap with the clip fixup".to_string()
            }
            Self::F16WithoutFeature => "linked module enables f16".to_string(),
            Self::F16WithoutSpirv13 => "linked module enables f16 without SPIR-V 1.3".to_string(),
            Self::DestInputUnrecognised { dest, refusal } => {
                format!(
                    "destination input rewrite refused ({dest:?}): {}",
                    refusal.detail()
                )
            }
            Self::Translate(why) => why.clone(),
        }
    }
}

/// The clip assignment as the linker spells it in a
/// linked module's vertex entry, two spaces and all:
/// the proven fixup searches this exact spelling and
/// wraps the first it finds.
const CLIP_ASSIGNMENT: &str = "\n  out.position = ";

/// Wrap the vertex stage's clip assignment in the clip
/// correction, judged from the spelling alone: clip-w
/// sign from the uniform word, guest depth mapping
/// projectively (never a divide, so a vertex behind the
/// eye keeps its triangle's depth plane), the per-vertex
/// depth clamp only on the fallback arm, y negated once
/// against the positive-height viewport and scaled by
/// the guest sense, and window pixels mapped projectively
/// where the viewport stands disabled. The factors ride
/// the clip block `transform` judged; nothing here
/// re-derives a sense.
pub fn inject_clip_fixup(wgsl: &str, spelling: Spelling) -> Result<String, ShaderRefusal> {
    let at = wgsl
        .find(CLIP_ASSIGNMENT)
        .ok_or(ShaderRefusal::ClipAssignmentMissing)?;
    let rhs = at + CLIP_ASSIGNMENT.len();
    let end = rhs
        + wgsl[rhs..]
            .find(';')
            .ok_or(ShaderRefusal::ClipAssignmentMissing)?;
    let clamp = if spelling.depth_clamp.in_shader() {
        "  if (c.w > 0.0) { r.z = clamp(r.z, 0.0, c.w); }\n"
    } else {
        ""
    };
    let helper = format!(
        "fn gxp_clipfix(cin: vec4<f32>) -> vec4<f32> {{\n\
         \x20 var c = cin;\n\
         \x20 if (gxp_depth.range.z < 0.0) {{ c = -cin; }}\n\
         \x20 else if (gxp_depth.range.z > 1.5) \
         {{ c = vec4<f32>(cin.x, cin.y, cin.z, -cin.w); }}\n\
         \x20 var r = c;\n\
         \x20 r.z = c.z * gxp_depth.fit.z + c.w * gxp_depth.fit.w;\n\
         {clamp}\
         \x20 r.y = -c.y * gxp_depth.vp.x;\n\
         \x20 if (gxp_depth.vp.y > 0.5) \
         {{ r.x = c.x * gxp_depth.vp.z - c.w; \
         r.y = -(c.w - c.y * gxp_depth.vp.w); }}\n\
         \x20 return r;\n}}\n"
    );
    let mut patched = String::with_capacity(wgsl.len() + helper.len() + 16);
    patched.push_str(&wgsl[..rhs]);
    patched.push_str("gxp_clipfix(");
    patched.push_str(wgsl[rhs..end].trim());
    patched.push(')');
    patched.push_str(&wgsl[end..]);
    // Enable directives must precede every declaration,
    // the helper included, so they stand above it.
    let mut split = 0;
    while patched[split..].starts_with("enable ") {
        split += patched[split..]
            .find('\n')
            .map_or(patched.len() - split, |at| at + 1);
    }
    let mut out = String::with_capacity(patched.len() + helper.len());
    out.push_str(&patched[..split]);
    out.push_str(&helper);
    out.push_str(&patched[split..]);
    Ok(out)
}

/// One named entry point translating alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Entry<'a> {
    Vertex(&'a str),
    Fragment(&'a str),
}

/// Translate WGSL to SPIR-V words under the named rules.
/// The module is validated before translation, so a
/// shader the recompiler would not have shipped refuses
/// here with its reason, never at the driver. One named
/// entry translates alone where one is named, so an
/// elided fragment never reaches the words.
pub fn translate(wgsl: &str, entry: Option<Entry<'_>>) -> Result<Vec<u32>, ShaderRefusal> {
    let module = naga::front::wgsl::parse_str(wgsl)
        .map_err(|why| ShaderRefusal::Translate(why.to_string()))?;
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .map_err(|why| ShaderRefusal::Translate(why.to_string()))?;
    let mut options = naga::back::spv::Options {
        lang_version: spirv_version(wgsl),
        force_loop_bounding: FORCE_LOOP_BOUNDING,
        ..Default::default()
    };
    if !ADJUST_COORDINATE_SPACE {
        options
            .flags
            .remove(naga::back::spv::WriterFlags::ADJUST_COORDINATE_SPACE);
    }
    let pipeline = entry.map(|entry| {
        let (name, shader_stage) = match entry {
            Entry::Vertex(name) => (name, naga::ShaderStage::Vertex),
            Entry::Fragment(name) => (name, naga::ShaderStage::Fragment),
        };
        naga::back::spv::PipelineOptions {
            shader_stage,
            entry_point: name.to_string(),
        }
    });
    naga::back::spv::write_vec(&module, &info, &options, pipeline.as_ref())
        .map_err(|why| ShaderRefusal::Translate(why.to_string()))
}

/// The trivial fragment an elided draw binds: no inputs,
/// no outputs, no body, so depth and stencil are the
/// draw's whole effect.
pub const TRIVIAL_FRAGMENT_WGSL: &str = "@fragment fn fs_main() {}";

/// The gates a guest module must pass before its words
/// may bind, judged before translation and before a
/// cache lookup alike.
fn judge_gates(wgsl: &str, device: ShaderDevice) -> Result<(), ShaderRefusal> {
    if enables_f16(wgsl) {
        if !device.shader_float16 {
            return Err(ShaderRefusal::F16WithoutFeature);
        }
        if !device.spirv_1_3 {
            return Err(ShaderRefusal::F16WithoutSpirv13);
        }
    }
    Ok(())
}

/// Translate one linked guest module whole: f16 gate,
/// fragment elision cut at the fragment interface the
/// linker spells after the vertex entry, clip fixup,
/// diagnostics hoisted over the helper, then the named
/// rules. Where the destination read stands in place,
/// `input` rewrites the sampled declaration into the
/// subpass input the pass names; a module it does not
/// recognise refuses whole, because binding the
/// sampled spelling where an input attachment was
/// judged would read the wrong surface silently.
pub fn translate_guest(
    wgsl: &str,
    spelling: Spelling,
    device: ShaderDevice,
) -> Result<Vec<u32>, ShaderRefusal> {
    judge_gates(wgsl, device)?;
    let source = if spelling.fragment_elided {
        match wgsl.find("\nstruct FsIn {") {
            Some(at) => &wgsl[..at],
            None => wgsl,
        }
    } else {
        wgsl
    };
    let patched = inject_clip_fixup(source, spelling)?;
    let hoisted = vitars_shader::wgsl::hoist_diagnostics(&patched);
    let words = translate(
        &hoisted,
        spelling.fragment_elided.then_some(Entry::Vertex("vs_main")),
    )?;
    match spelling.dest {
        DestInput::None => Ok(words),
        dest @ (DestInput::Single | DestInput::Multisample) => {
            super::input::rewrite_destination(&words, dest == DestInput::Multisample)
                .map_err(|refusal| ShaderRefusal::DestInputUnrecognised { dest, refusal })
        }
    }
}

/// One program pair's identity: the content hashes of
/// the vertex and fragment blobs, as the linker reports
/// them. A bucket, never proof: the cache compares the
/// linked source on a hit.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ProgramIdentity {
    pub vertex_hash: u64,
    pub fragment_hash: u64,
}

/// Shared translations held before the coldest quarter
/// evicts at an insert. Eviction is safe mid-chain: a
/// pipeline already created from a module stands without
/// it, and the pipeline being built names the entry this
/// insert returns, never an evicted one.
pub const MODULE_CACHE_CAP: usize = 256;

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct CacheKey {
    program: ProgramIdentity,
    source_hash: u64,
    spelling: Spelling,
}

struct CacheEntry {
    key: CacheKey,
    source: Arc<str>,
    words: Arc<[u32]>,
    last_used: u64,
    /// The linked allocation whose source this entry
    /// translated, where a draw named it: identity
    /// proof beside the text proof, held weakly so a
    /// reused address can never claim the entry.
    linked: Option<Weak<vitars_shader::LinkedProgram>>,
    /// The device answers the entry translated under:
    /// part of the identity key, so an identity hit
    /// never skips a gate another device would judge.
    device: ShaderDevice,
}

/// One linked allocation under one spelling and device:
/// the identity bucket. The address alone is never
/// proof; the entry's weak handle must still upgrade
/// to the allocation the draw names.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct IdentityKey {
    linked: usize,
    spelling: Spelling,
    device: ShaderDevice,
}

/// The last linked allocation the words answered for,
/// standing in front of the identity index: a scene of
/// one program repeated asks the same allocation, under
/// the same spelling and device, draw after draw, and
/// the front entry answers it by pointer alone where
/// the index hashed the identity key and upgraded a
/// weak handle a draw. The strong handle pins the
/// allocation, so its address can never be reused by
/// another program while the entry stands, and the
/// program hashes, spelling and device stand in the
/// key whole: anything else falls through to the
/// identity index and the text path unchanged. One
/// entry only, replaced whole by the next proven
/// allocation; a zero cap stands none.
struct FrontWords {
    linked: Arc<vitars_shader::LinkedProgram>,
    program: ProgramIdentity,
    spelling: Spelling,
    device: ShaderDevice,
    place: usize,
    words: Arc<[u32]>,
}

/// The module-words cache: one translation per program
/// spelling, shared by every pipeline-state variant.
/// Counters name hits, misses, refusals and evictions so
/// a log can say whether translation cost stands where
/// the plan priced it.
pub struct ModuleCache {
    entries: Vec<CacheEntry>,
    index: HashMap<CacheKey, Vec<usize>>,
    by_identity: HashMap<IdentityKey, usize>,
    front: Option<FrontWords>,
    cap: usize,
    tick: u64,
    hits: u64,
    identity_hits: u64,
    front_hits: u64,
    misses: u64,
    refusals: u64,
    evictions: u64,
}

impl std::fmt::Debug for ModuleCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ModuleCache")
            .field("entries", &self.entries.len())
            .field("cap", &self.cap)
            .field("hits", &self.hits)
            .field("misses", &self.misses)
            .finish()
    }
}

impl Default for ModuleCache {
    fn default() -> Self {
        Self::with_cap(MODULE_CACHE_CAP)
    }
}

impl ModuleCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// A cache with a stated cap, for tests and for a
    /// device whose memory judgement sizes it otherwise.
    /// Zero holds nothing and translates every time.
    pub fn with_cap(cap: usize) -> Self {
        Self {
            entries: Vec::new(),
            index: HashMap::new(),
            by_identity: HashMap::new(),
            front: None,
            cap,
            tick: 0,
            hits: 0,
            identity_hits: 0,
            front_hits: 0,
            misses: 0,
            refusals: 0,
            evictions: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn hits(&self) -> u64 {
        self.hits
    }

    /// Hits the linked allocation's identity proved
    /// whole, with no source scan, hash or compare.
    pub fn identity_hits(&self) -> u64 {
        self.identity_hits
    }

    /// Identity hits the front entry answered by
    /// pointer alone, with no identity-index hash or
    /// weak upgrade standing the draw.
    pub fn front_hits(&self) -> u64 {
        self.front_hits
    }

    pub fn misses(&self) -> u64 {
        self.misses
    }

    pub fn refusals(&self) -> u64 {
        self.refusals
    }

    pub fn evictions(&self) -> u64 {
        self.evictions
    }

    /// The words for one program spelling, translating
    /// on a miss. A hit proves the source text exact
    /// beside the hashes, so the same blobs linked under
    /// different options, or a hash collision, miss and
    /// translate their own words instead of binding
    /// another program's.
    pub fn words(
        &mut self,
        program: ProgramIdentity,
        source: &str,
        spelling: Spelling,
        device: ShaderDevice,
    ) -> Result<Arc<[u32]>, ShaderRefusal> {
        self.words_inner(program, source, spelling, device, None)
    }

    /// The words for one linked program spelling. Where
    /// an entry already translated this allocation's
    /// source under this spelling and device, its weak
    /// handle upgrading to the allocation named is the
    /// whole proof: no gate scan, source hash or text
    /// compare stands a draw. Anything else - a first
    /// draw, another spelling or device, an evicted or
    /// dead identity - takes the text path whole and
    /// stands the identity on the entry it proves. The
    /// front entry answers first where the draw names
    /// the allocation it already proved, under the same
    /// program, spelling and device whole.
    pub fn words_linked(
        &mut self,
        program: ProgramIdentity,
        linked: &Arc<vitars_shader::LinkedProgram>,
        spelling: Spelling,
        device: ShaderDevice,
    ) -> Result<Arc<[u32]>, ShaderRefusal> {
        if let Some(front) = &self.front
            && Arc::ptr_eq(&front.linked, linked)
            && front.program == program
            && front.spelling == spelling
            && front.device == device
        {
            self.tick += 1;
            let tick = self.tick;
            if let Some(entry) = self.entries.get_mut(front.place)
                && Arc::ptr_eq(&entry.words, &front.words)
            {
                entry.last_used = tick;
            }
            self.hits += 1;
            self.identity_hits += 1;
            self.front_hits += 1;
            return Ok(front.words.clone());
        }
        let key = IdentityKey {
            linked: Arc::as_ptr(linked) as usize,
            spelling,
            device,
        };
        if let Some(&place) = self.by_identity.get(&key) {
            let entry = &self.entries[place];
            let proven = entry.key.program == program
                && entry
                    .linked
                    .as_ref()
                    .and_then(Weak::upgrade)
                    .is_some_and(|held| Arc::ptr_eq(&held, linked));
            if proven {
                self.tick += 1;
                self.entries[place].last_used = self.tick;
                self.hits += 1;
                self.identity_hits += 1;
                let words = self.entries[place].words.clone();
                self.stand_front(place, program, linked, spelling, device, &words);
                return Ok(words);
            }
        }
        self.words_inner(program, &linked.wgsl, spelling, device, Some(linked))
    }

    fn words_inner(
        &mut self,
        program: ProgramIdentity,
        source: &str,
        spelling: Spelling,
        device: ShaderDevice,
        linked: Option<&Arc<vitars_shader::LinkedProgram>>,
    ) -> Result<Arc<[u32]>, ShaderRefusal> {
        // The gates judge before the lookup: words cached
        // under one device must not bind on a device whose
        // f16 answer differs.
        if let Err(refusal) = judge_gates(source, device) {
            self.refusals += 1;
            return Err(refusal);
        }
        let key = CacheKey {
            program,
            source_hash: source_hash(source),
            spelling,
        };
        if let Some(places) = self.index.get(&key).cloned() {
            for place in places {
                if &*self.entries[place].source == source {
                    self.tick += 1;
                    self.entries[place].last_used = self.tick;
                    self.hits += 1;
                    let words = self.entries[place].words.clone();
                    if let Some(linked) = linked {
                        self.stand_identity(place, linked, spelling, device);
                        self.stand_front(place, program, linked, spelling, device, &words);
                    }
                    return Ok(words);
                }
            }
        }
        self.misses += 1;
        let words: Arc<[u32]> = match translate_guest(source, spelling, device) {
            Ok(words) => words.into(),
            Err(refusal) => {
                self.refusals += 1;
                return Err(refusal);
            }
        };
        if self.cap == 0 {
            return Ok(words);
        }
        self.evict_coldest();
        self.tick += 1;
        self.index.entry(key).or_default().push(self.entries.len());
        self.entries.push(CacheEntry {
            key,
            source: source.into(),
            words: words.clone(),
            last_used: self.tick,
            linked: None,
            device,
        });
        if let Some(linked) = linked {
            let place = self.entries.len() - 1;
            self.stand_identity(place, linked, spelling, device);
            self.stand_front(place, program, linked, spelling, device, &words);
        }
        Ok(words)
    }

    /// Stand the front entry on one proven allocation,
    /// replacing the last whole. A zero cap holds
    /// nothing, front included.
    fn stand_front(
        &mut self,
        place: usize,
        program: ProgramIdentity,
        linked: &Arc<vitars_shader::LinkedProgram>,
        spelling: Spelling,
        device: ShaderDevice,
        words: &Arc<[u32]>,
    ) {
        if self.cap == 0 {
            return;
        }
        self.front = Some(FrontWords {
            linked: linked.clone(),
            program,
            spelling,
            device,
            place,
            words: words.clone(),
        });
    }

    /// Stand one entry under its linked allocation's
    /// identity, beside its text key. One allocation
    /// names one entry a spelling and device; a later
    /// allocation at a reused address finds the weak
    /// handle dead and proves by text instead.
    fn stand_identity(
        &mut self,
        place: usize,
        linked: &Arc<vitars_shader::LinkedProgram>,
        spelling: Spelling,
        device: ShaderDevice,
    ) {
        self.entries[place].linked = Some(Arc::downgrade(linked));
        self.entries[place].device = device;
        self.by_identity.insert(
            IdentityKey {
                linked: Arc::as_ptr(linked) as usize,
                spelling,
                device,
            },
            place,
        );
    }

    /// Evict the coldest quarter where the cache stands
    /// at its cap, renumbering the index over what
    /// remains.
    fn evict_coldest(&mut self) {
        if self.entries.len() < self.cap {
            return;
        }
        // The coldest quarter, at least one: a cap under
        // four still evicts instead of growing past it.
        let evict = (self.entries.len() - self.cap + (self.cap / 4).max(1))
            .min(self.entries.len());
        self.entries.sort_by_key(|entry| entry.last_used);
        self.entries.drain(..evict);
        self.evictions += evict as u64;
        self.index.clear();
        self.by_identity.clear();
        for (place, entry) in self.entries.iter().enumerate() {
            self.index.entry(entry.key).or_default().push(place);
            if let Some(linked) = entry.linked.as_ref().and_then(Weak::upgrade) {
                self.by_identity.insert(
                    IdentityKey {
                        linked: Arc::as_ptr(&linked) as usize,
                        spelling: entry.key.spelling,
                        device: entry.device,
                    },
                    place,
                );
            }
        }
    }
}

/// FNV-1a over the linked source: deterministic across
/// runs, a bucket only, with the text compared on a hit.
fn source_hash(source: &str) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in source.bytes() {
        hash ^= byte as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

#[cfg(test)]
mod tests {
    use super::*;

    fn device() -> ShaderDevice {
        ShaderDevice {
            shader_float16: true,
            depth_clamp: true,
            spirv_1_3: true,
        }
    }

    fn spelling() -> Spelling {
        Spelling::judge(device(), false, DestInput::None)
    }

    const GUEST: &str = "struct GxpDepth { range: vec4<f32>, fit: vec4<f32>, \
         vp: vec4<f32>, tex_bias: array<vec4<f32>, 4> };\n\
         @group(3) @binding(0) var<uniform> gxp_depth: GxpDepth;\n\
         struct VsOut { @builtin(position) position: vec4<f32>, \
                        @location(0) colour: vec4<f32> }\n\
         @vertex fn vs_main(@location(0) position: vec4<f32>) -> VsOut {\n\
         \x20 var out: VsOut;\n\
         \x20 out.position = position;\n\
         \x20 out.colour = vec4<f32>(1.0);\n\
         \x20 return out;\n}\n\
         @fragment fn fs_main(@location(0) colour: vec4<f32>) \
             -> @location(0) vec4<f32> { return colour; }";

    fn opcodes(words: &[u32]) -> Vec<u32> {
        let mut ops = Vec::new();
        let mut at = 5;
        while at < words.len() {
            ops.push(words[at] & 0xffff);
            at += ((words[at] >> 16).max(1)) as usize;
        }
        ops
    }

    #[test]
    fn the_spirv_rules_stay_named_and_spelled_once() {
        assert!(!ADJUST_COORDINATE_SPACE);
        assert!(!FORCE_LOOP_BOUNDING);
        assert_eq!(spirv_version("@fragment fn fs_main() {}"), SPIRV_FLOOR);
        assert_eq!(
            spirv_version("enable f16;\n@fragment fn fs_main() {}"),
            SPIRV_F16
        );
        assert_eq!(SET_COUNT, 4);
        assert_eq!(VERTEX_SA, Binding { set: 0, binding: 0 });
        assert_eq!(FRAGMENT_SA, Binding { set: 1, binding: 0 });
        assert_eq!(CLIP_BLOCK, Binding { set: 3, binding: 0 });
        assert_eq!(DESTINATION, Binding { set: 3, binding: 1 });
        assert_eq!(
            fragment_sampler_pair(2),
            (
                Binding { set: 2, binding: 4 },
                Binding { set: 2, binding: 5 }
            )
        );
        // Vertex pairs stand after every fragment pair.
        assert_eq!(
            vertex_sampler_pair(3, 0),
            (
                Binding { set: 2, binding: 6 },
                Binding { set: 2, binding: 7 }
            )
        );
    }

    #[test]
    fn the_binding_layout_judges_dynamic_and_destination() {
        let shape = BindingShape {
            vertex_sa_lanes: 16,
            fragment_sa_lanes: 0,
            mem_windows: [Some(true), Some(false)],
            fragment_samplers: 2,
            vertex_samplers: 1,
            needs_dest: true,
            dest_input: true,
            max_uniform_dynamic: 2,
            max_storage_dynamic: 1,
        };
        let judged = guest_bindings(&shape);
        assert!(judged.dynamic);
        assert_eq!(judged.sets[0].len(), 2);
        assert_eq!(judged.sets[0][1].kind, DescriptorKind::StorageDynamic);
        // No fragment SA lanes: the window alone stands.
        assert_eq!(judged.sets[1].len(), 1);
        assert_eq!(judged.sets[1][0].binding, 1);
        assert_eq!(judged.sets[2].len(), 6);
        assert_eq!(judged.sets[2][4].stage, Stage::Vertex);
        assert_eq!(judged.sets[3][1].kind, DescriptorKind::InputAttachment);
        // Short dynamic counts fall back whole, and a
        // sampled destination spells sampled.
        let plain = guest_bindings(&BindingShape {
            dest_input: false,
            max_uniform_dynamic: 1,
            ..shape
        });
        assert!(!plain.dynamic);
        assert_eq!(plain.sets[0][0].kind, DescriptorKind::Uniform);
        assert_eq!(plain.sets[0][1].kind, DescriptorKind::Storage);
        assert_eq!(plain.sets[3][1].kind, DescriptorKind::SampledImage);
    }

    #[test]
    fn sampler_counts_stand_with_the_destination_copy() {
        // The floors a device spells: sixteen pairs meet
        // the stage limit whole, and the destination copy
        // beside them stands one past it; fifteen pairs
        // carry the copy inside it.
        let floor = (16, 16, 32, 32);
        assert!(sampler_counts_stand(16, 0, false, floor));
        assert!(!sampler_counts_stand(16, 0, true, floor));
        assert!(sampler_counts_stand(15, 0, true, floor));
        // The copy stands in its own set: it spends no
        // set count, and the pairs past a set limit stand
        // nothing with or without it.
        assert!(sampler_counts_stand(15, 17, true, (32, 32, 32, 32)));
        assert!(!sampler_counts_stand(16, 17, false, floor));
        // A vertex count past the stage limit stands
        // nothing however the fragment counts judge.
        assert!(!sampler_counts_stand(0, 17, false, floor));
    }

    #[test]
    fn clip_w_modes_name_each_sign_word() {
        for mode in [
            ClipWMode::Off,
            ClipWMode::Auto,
            ClipWMode::Negate,
            ClipWMode::Force,
        ] {
            assert_eq!(mode.sign_word(false), 1.0, "{mode:?}");
        }
        assert_eq!(ClipWMode::Negate.sign_word(true), -1.0);
        assert_eq!(ClipWMode::Auto.sign_word(true), 2.0);
        assert_eq!(ClipWMode::Force.sign_word(true), 2.0);
        assert!(!ClipWMode::Off.takes_correction(true));
        assert!(ClipWMode::Force.takes_correction(false));
        assert!(ClipWMode::Auto.takes_correction(true));
        assert!(!ClipWMode::Negate.takes_correction(false));
        assert_eq!(ClipWMode::from_knob(Some("off")), ClipWMode::Off);
        assert_eq!(ClipWMode::from_knob(Some("0")), ClipWMode::Off);
        assert_eq!(ClipWMode::from_knob(Some("negate")), ClipWMode::Negate);
        assert_eq!(ClipWMode::from_knob(Some("force")), ClipWMode::Force);
        assert_eq!(ClipWMode::from_knob(None), ClipWMode::Auto);
        assert_eq!(ClipWMode::from_knob(Some("typo")), ClipWMode::Auto);
        // The corrections are different renders.
        assert_eq!(
            ClipW::from_sign_word(-1.0).apply([1.0, 2.0, 3.0, -4.0]),
            [-1.0, -2.0, -3.0, 4.0]
        );
        assert_eq!(
            ClipW::from_sign_word(2.0).apply([1.0, 2.0, 3.0, -4.0]),
            [1.0, 2.0, 3.0, 4.0]
        );
        assert_eq!(
            ClipW::from_sign_word(1.0).apply([1.0, 2.0, 3.0, -4.0]),
            [1.0, 2.0, 3.0, -4.0]
        );
    }

    #[test]
    fn patching_the_sign_rebinds_the_clip_factors() {
        let clip = ClipTransform {
            y_sense: 1.0,
            window: None,
            depth_scale: 1.0,
            depth_offset: 0.0,
            depth_assumed: false,
            w_sign: 1.0,
        };
        let flipped = patch_clip_w(clip, ClipWMode::Auto, true);
        assert_eq!(flipped.w_sign, 2.0);
        assert!(!clip.same(flipped), "changed sign must rebind");
        assert!(flipped.same(patch_clip_w(clip, ClipWMode::Force, true)));
        // CPU apply spells the shader order: sign first,
        // then the y negation and projective depth.
        assert_eq!(flipped.apply([0.5, 0.25, -0.5, -1.0]), [0.5, -0.25, -0.5, 1.0]);
        let negated = patch_clip_w(clip, ClipWMode::Negate, true);
        assert_eq!(negated.apply([0.5, 0.25, -0.5, -1.0]), [-0.5, 0.25, 0.5, 1.0]);
    }

    #[test]
    fn depth_clamp_spells_in_exactly_one_place() {
        let rasteriser = DepthClamp::judge(true);
        assert!(rasteriser.pipeline_enable());
        assert!(!rasteriser.in_shader());
        let shader = DepthClamp::judge(false);
        assert!(!shader.pipeline_enable());
        assert!(shader.in_shader());
        // The judged spelling carries the same arm the
        // pipeline key bakes.
        assert_eq!(spelling().depth_clamp, rasteriser);
        assert_eq!(
            Spelling::judge(
                ShaderDevice {
                    depth_clamp: false,
                    ..device()
                },
                false,
                DestInput::None,
            )
            .depth_clamp,
            shader
        );
        assert_eq!(DestInput::judge(true, true, 1), DestInput::Single);
        assert_eq!(DestInput::judge(true, true, 4), DestInput::Multisample);
        assert_eq!(DestInput::judge(true, false, 4), DestInput::None);
        assert_eq!(DestInput::judge(false, true, 4), DestInput::None);
    }

    #[test]
    fn the_clip_fixup_wraps_once_and_refuses_by_name() {
        let patched = inject_clip_fixup(GUEST, spelling()).expect("guest module");
        assert!(patched.contains("out.position = gxp_clipfix(position);"));
        assert!(patched.contains("gxp_depth.range.z"));
        assert!(!patched.contains("clamp(r.z"), "rasteriser arm: {patched}");
        let fallback = inject_clip_fixup(
            GUEST,
            Spelling {
                depth_clamp: DepthClamp::ShaderVertex,
                ..spelling()
            },
        )
        .expect("fallback arm");
        assert!(fallback.contains("clamp(r.z, 0.0, c.w)"));
        // Enable directives stand above the helper.
        let enabled = format!("enable f16;\n{GUEST}");
        let patched = inject_clip_fixup(&enabled, spelling()).expect("enabled");
        assert!(patched.starts_with("enable f16;\nfn gxp_clipfix"));
        let missing =
            inject_clip_fixup("@fragment fn fs_main() {}", spelling()).expect_err("no assignment");
        assert_eq!(missing.family(), IneligibleReason::ClipFixup);
        // A comment naming the assignment is not one.
        let commented = format!("{GUEST}\n// out.position = position;");
        assert!(inject_clip_fixup(&commented, spelling()).is_ok());
        let repeated = GUEST.replace(
            "out.position = position;",
            "out.position = position;\n  out.position = position;",
        );
        // A repeated assignment wraps its first and
        // leaves the second as written, the proven arm.
        let patched = inject_clip_fixup(&repeated, spelling()).expect("repeated wraps first");
        assert_eq!(patched.matches("gxp_clipfix(position)").count(), 1);
        assert!(patched.contains("\n  out.position = position;"));
    }

    #[test]
    fn translated_words_carry_the_named_rules() {
        // No coordinate adjustment: this pair negates
        // nothing of its own, so an OpFNegate (127) in its
        // words is the adjustment double-flipping it.
        let words = translate(
            "struct VsOut { @builtin(position) position: vec4<f32>, \
                            @location(0) colour: vec4<f32> }\n\
             @vertex fn vs_main(@location(0) position: vec4<f32>, \
                                @location(1) colour: vec4<f32>) -> VsOut { \
                 return VsOut(position, colour); }\n\
             @fragment fn fs_main(@location(0) colour: vec4<f32>) \
                 -> @location(0) vec4<f32> { return colour; }",
            None,
        )
        .expect("plain pair");
        assert_eq!(words[1], 0x0001_0000, "SPIR-V 1.0 floor");
        assert!(!opcodes(&words).contains(&127), "coordinate adjustment");
        // No loop counter: OpAll (155) and OpIEqual (170)
        // would be the bound; OpLoopMerge (246) stays.
        let words = translate(
            "@group(0) @binding(0) var<uniform> n: u32;\n\
             @vertex fn vs_main() -> @builtin(position) vec4<f32> \
                 { return vec4<f32>(0.0); }\n\
             @fragment fn fs_main(@location(0) v: f32) \
                 -> @location(0) vec4<f32> { \
                 var acc = v; var k = 0u; \
                 loop { if (k >= n) { break; } acc = acc * 1.0001 + v; k += 1u; } \
                 return vec4<f32>(acc); }",
            None,
        )
        .expect("loop pair");
        let ops = opcodes(&words);
        assert!(ops.contains(&246), "loop gone: {ops:?}");
        assert!(
            !ops.contains(&155) && !ops.contains(&170),
            "counter: {ops:?}"
        );
        // f16 carries SPIR-V 1.3 and the Float16
        // capability (OpCapability 17, capability 9).
        let words = translate(
            "enable f16;\n\
             @vertex fn vs_main() -> @builtin(position) vec4<f32> \
                 { return vec4<f32>(0.0); }\n\
             @fragment fn fs_main(@location(0) v: f32) \
                 -> @location(0) vec4<f32> { \
                 return vec4<f32>(f32(f16(v))); }",
            None,
        )
        .expect("f16 pair");
        assert_eq!(words[1], 0x0001_0300, "SPIR-V 1.3 with f16");
        assert!(
            words
                .windows(2)
                .any(|w| w[0] >> 16 == 2 && w[0] & 0xffff == 17 && w[1] == 9),
            "no Float16 capability"
        );
        // Broken WGSL refuses with its reason.
        match translate(
            "@fragment fn fs_main() -> @location(0) vec4<f32> { nope }",
            None,
        ) {
            Err(ShaderRefusal::Translate(why)) => assert!(!why.is_empty()),
            other => panic!("expected translate refusal, got {other:?}"),
        }
    }

    #[test]
    fn guest_translation_gates_f16_dest_and_elision() {
        let words = translate_guest(GUEST, spelling(), device()).expect("guest words");
        assert_eq!(words[1], 0x0001_0000);
        let elided = translate_guest(
            GUEST,
            Spelling {
                fragment_elided: true,
                ..spelling()
            },
            device(),
        )
        .expect("elided words");
        assert!(elided.len() < words.len(), "fragment still in the words");
        let f16_guest = format!("enable f16;\n{GUEST}");
        match translate_guest(
            &f16_guest,
            spelling(),
            ShaderDevice {
                shader_float16: false,
                ..device()
            },
        ) {
            Err(ShaderRefusal::F16WithoutFeature) => {}
            other => panic!("expected f16 refusal, got {other:?}"),
        }
        match translate_guest(
            &f16_guest,
            spelling(),
            ShaderDevice {
                spirv_1_3: false,
                ..device()
            },
        ) {
            Err(ShaderRefusal::F16WithoutSpirv13) => {}
            other => panic!("expected spirv refusal, got {other:?}"),
        }
        match translate_guest(
            GUEST,
            Spelling {
                dest: DestInput::Single,
                ..spelling()
            },
            device(),
        ) {
            Err(ShaderRefusal::DestInputUnrecognised { .. }) => {}
            other => panic!("expected dest refusal, got {other:?}"),
        }
        assert!(translate(TRIVIAL_FRAGMENT_WGSL, None).is_ok());
    }

    #[test]
    fn the_cache_keys_by_program_hash_and_proves_source() {
        let mut cache = ModuleCache::new();
        let program = ProgramIdentity {
            vertex_hash: 11,
            fragment_hash: 22,
        };
        let first = cache
            .words(program, GUEST, spelling(), device())
            .expect("first words");
        let again = cache
            .words(program, GUEST, spelling(), device())
            .expect("cached words");
        assert!(Arc::ptr_eq(&first, &again), "variant shares the entry");
        assert_eq!((cache.hits(), cache.misses(), cache.len()), (1, 1, 1));
        // A different spelling is a different entry.
        cache
            .words(
                program,
                GUEST,
                Spelling {
                    depth_clamp: DepthClamp::ShaderVertex,
                    ..spelling()
                },
                device(),
            )
            .expect("fallback words");
        assert_eq!(cache.len(), 2);
        // Same hashes, different linked source: the proof
        // misses and translates its own words.
        let other_source = GUEST.replace("vec4<f32>(1.0)", "vec4<f32>(0.5)");
        let other = cache
            .words(program, &other_source, spelling(), device())
            .expect("other words");
        assert!(!Arc::ptr_eq(&first, &other));
        assert_eq!(cache.len(), 3);
        // A refusal caches nothing and repeats by name.
        for _ in 0..2 {
            assert!(
                cache
                    .words(program, "@fragment fn fs_main() {}", spelling(), device())
                    .is_err()
            );
        }
        assert_eq!(cache.len(), 3);
        assert_eq!(cache.refusals(), 2);
        // Words cached under an f16 device do not bind
        // where the feature stands absent.
        let f16_source = format!("enable f16;\n{GUEST}");
        cache
            .words(program, &f16_source, spelling(), device())
            .expect("f16 words");
        assert!(matches!(
            cache.words(
                program,
                &f16_source,
                spelling(),
                ShaderDevice { shader_float16: false, ..device() },
            ),
            Err(ShaderRefusal::F16WithoutFeature)
        ));
        // A zero cap holds nothing and translates each time.
        let mut uncached = ModuleCache::with_cap(0);
        for _ in 0..2 {
            uncached.words(program, GUEST, spelling(), device()).expect("words");
        }
        assert_eq!((uncached.len(), uncached.hits(), uncached.misses()), (0, 0, 2));
    }

    #[test]
    fn the_cache_proves_a_linked_allocation_by_identity_whole() {
        let vprog: Arc<[u8]> = crate::vulkan::oracle_fixtures::vertex_program().into();
        let fprog: Arc<[u8]> = crate::vulkan::oracle_fixtures::colour_fragment().into();
        let linked = vitars_shader::link_programs_memo_arc(
            &vprog,
            &fprog,
            vitars_shader::LinkOptions::default(),
        )
        .expect("fixture links");
        let program = ProgramIdentity {
            vertex_hash: linked.vertex_hash,
            fragment_hash: linked.fragment_hash,
        };
        let mut cache = ModuleCache::new();
        let first = cache
            .words_linked(program, &linked, spelling(), device())
            .expect("first words");
        assert_eq!((cache.misses(), cache.identity_hits()), (1, 0));
        // The steady draw names the same allocation: the
        // identity proves whole and the source stands
        // unread, where the text path hashed and compared
        // it whole a draw.
        let again = cache
            .words_linked(program, &linked, spelling(), device())
            .expect("identity words");
        assert!(Arc::ptr_eq(&first, &again));
        assert_eq!((cache.hits(), cache.identity_hits()), (1, 1));
        // Another spelling is another entry, standing its
        // own identity beside the first.
        cache
            .words_linked(
                program,
                &linked,
                Spelling {
                    depth_clamp: DepthClamp::ShaderVertex,
                    ..spelling()
                },
                device(),
            )
            .expect("fallback words");
        assert_eq!(cache.len(), 2);
        let hits = cache.identity_hits();
        cache
            .words_linked(
                program,
                &linked,
                Spelling {
                    depth_clamp: DepthClamp::ShaderVertex,
                    ..spelling()
                },
                device(),
            )
            .expect("fallback identity words");
        assert_eq!(cache.identity_hits(), hits + 1);
        // Another device never rides the identity: the
        // gate judges the text path whole, so an f16
        // module cached under an f16 device refuses where
        // the feature stands absent.
        let mut f16 = (*linked).clone();
        f16.wgsl = format!("enable f16;\n{}", linked.wgsl);
        let f16 = Arc::new(f16);
        cache
            .words_linked(program, &f16, spelling(), device())
            .expect("f16 words");
        let hits = cache.identity_hits();
        assert!(matches!(
            cache.words_linked(
                program,
                &f16,
                spelling(),
                ShaderDevice {
                    shader_float16: false,
                    ..device()
                },
            ),
            Err(ShaderRefusal::F16WithoutFeature)
        ));
        assert_eq!(cache.identity_hits(), hits, "no identity under another device");
        // A dead identity claims nothing: the allocation
        // dropped, a fresh one linked from the same blobs
        // proves by text and stands its own identity,
        // whatever address it reuses.
        let mut cache = ModuleCache::new();
        {
            let held = Arc::new((*linked).clone());
            cache
                .words_linked(program, &held, spelling(), device())
                .expect("held words");
        }
        let fresh = Arc::new((*linked).clone());
        let hits = cache.identity_hits();
        let words = cache
            .words_linked(program, &fresh, spelling(), device())
            .expect("fresh words");
        assert_eq!(&*first, &*words, "text proof shares the entry words");
        assert_eq!(cache.identity_hits(), hits, "dead identity never hits");
        cache
            .words_linked(program, &fresh, spelling(), device())
            .expect("fresh identity words");
        assert_eq!(cache.identity_hits(), hits + 1);
        // Eviction renumbers the identity index whole: a
        // surviving allocation still hits by identity and
        // an evicted one retranslates by text.
        let mut small = ModuleCache::with_cap(2);
        let mut held = Vec::new();
        for n in 0..3u64 {
            let mut variant = (*linked).clone();
            variant.wgsl = linked.wgsl.replace("vec4<f32>(1.0)", &format!("vec4<f32>({n}.0)"));
            if variant.wgsl == linked.wgsl {
                variant.wgsl = format!("// variant {n}\n{}", linked.wgsl);
            }
            let variant = Arc::new(variant);
            small
                .words_linked(
                    ProgramIdentity {
                        vertex_hash: n,
                        fragment_hash: 0,
                    },
                    &variant,
                    spelling(),
                    device(),
                )
                .expect("variant words");
            held.push(variant);
        }
        assert!(small.len() <= 2);
        let hits = small.identity_hits();
        small
            .words_linked(
                ProgramIdentity {
                    vertex_hash: 2,
                    fragment_hash: 0,
                },
                &held[2],
                spelling(),
                device(),
            )
            .expect("survivor identity words");
        assert_eq!(small.identity_hits(), hits + 1, "survivor keeps its identity");
    }

    #[test]
    fn the_front_entry_answers_one_allocation_by_pointer_whole() {
        let vprog: Arc<[u8]> = crate::vulkan::oracle_fixtures::vertex_program().into();
        let fprog: Arc<[u8]> = crate::vulkan::oracle_fixtures::colour_fragment().into();
        let linked = vitars_shader::link_programs_memo_arc(
            &vprog,
            &fprog,
            vitars_shader::LinkOptions::default(),
        )
        .expect("fixture links");
        let program = ProgramIdentity {
            vertex_hash: linked.vertex_hash,
            fragment_hash: linked.fragment_hash,
        };
        let mut cache = ModuleCache::new();
        let first = cache
            .words_linked(program, &linked, spelling(), device())
            .expect("first words");
        assert_eq!(cache.front_hits(), 0, "the first draw proves, not fronts");
        // The steady draw names the same allocation under
        // the same program, spelling and device: the
        // front entry answers by pointer alone, the
        // identity index standing unread.
        for _ in 0..3 {
            let again = cache
                .words_linked(program, &linked, spelling(), device())
                .expect("front words");
            assert!(Arc::ptr_eq(&first, &again));
        }
        assert_eq!(cache.front_hits(), 3);
        assert_eq!(cache.identity_hits(), 3, "front hits are identity hits");
        // Another spelling never rides the front: it
        // proves its own entry and stands the front
        // there, so the first spelling fronts no more
        // until it proves again.
        cache
            .words_linked(
                program,
                &linked,
                Spelling {
                    depth_clamp: DepthClamp::ShaderVertex,
                    ..spelling()
                },
                device(),
            )
            .expect("fallback words");
        assert_eq!(cache.front_hits(), 3, "another spelling never fronts");
        cache
            .words_linked(program, &linked, spelling(), device())
            .expect("first spelling again");
        assert_eq!(cache.front_hits(), 3, "the front stood elsewhere");
        cache
            .words_linked(program, &linked, spelling(), device())
            .expect("front again");
        assert_eq!(cache.front_hits(), 4);
        // Another program identity over the same
        // allocation never fronts either: the hashes
        // stand in the key whole.
        let other = ProgramIdentity {
            vertex_hash: program.vertex_hash ^ 1,
            fragment_hash: program.fragment_hash,
        };
        cache
            .words_linked(other, &linked, spelling(), device())
            .expect("other program words");
        assert_eq!(cache.front_hits(), 4, "another program never fronts");
        // A zero cap holds nothing, front included:
        // every draw translates and none fronts.
        let mut uncached = ModuleCache::with_cap(0);
        for _ in 0..2 {
            uncached
                .words_linked(program, &linked, spelling(), device())
                .expect("uncached words");
        }
        assert_eq!(
            (uncached.len(), uncached.front_hits(), uncached.misses()),
            (0, 0, 2)
        );
    }

    #[test]
    fn the_cache_evicts_the_coldest_quarter_at_its_cap() {
        let mut cache = ModuleCache::with_cap(8);
        let source = |n: u32| GUEST.replace("vec4<f32>(1.0)", &format!("vec4<f32>({n}.0)"));
        for n in 0..8 {
            cache
                .words(
                    ProgramIdentity { vertex_hash: n as u64, fragment_hash: 0 },
                    &source(n),
                    spelling(),
                    device(),
                )
                .expect("fill");
        }
        // Touch the oldest so it is no longer coldest.
        cache
            .words(
                ProgramIdentity {
                    vertex_hash: 0,
                    fragment_hash: 0,
                },
                &source(0),
                spelling(),
                device(),
            )
            .expect("touch");
        cache
            .words(
                ProgramIdentity {
                    vertex_hash: 8,
                    fragment_hash: 0,
                },
                &source(8),
                spelling(),
                device(),
            )
            .expect("past cap");
        assert_eq!(cache.evictions(), 2);
        assert_eq!(cache.len(), 7);
        let hits = cache.hits();
        cache
            .words(
                ProgramIdentity {
                    vertex_hash: 0,
                    fragment_hash: 0,
                },
                &source(0),
                spelling(),
                device(),
            )
            .expect("touched survives");
        assert_eq!(cache.hits(), hits + 1);
        // A cap under four still evicts at least one.
        let mut small = ModuleCache::with_cap(2);
        for n in 0..4 {
            small
                .words(
                    ProgramIdentity { vertex_hash: n as u64, fragment_hash: 0 },
                    &source(n),
                    spelling(),
                    device(),
                )
                .expect("small cap");
            assert!(small.len() <= 2, "cap 2 holds {}", small.len());
        }
        // Program 1 was coldest and is gone: it misses.
        let misses = cache.misses();
        cache
            .words(
                ProgramIdentity {
                    vertex_hash: 1,
                    fragment_hash: 0,
                },
                &source(1),
                spelling(),
                device(),
            )
            .expect("evicted retranslates");
        assert_eq!(cache.misses(), misses + 1);
    }

    /// Speed shape, run explicitly. Synthetic: a cache hit
    /// by program identity against retranslating the same
    /// guest module, on this host only. It prices the
    /// identity shape, not either renderer or a phone
    /// frame, and no gain is claimed from it.
    #[test]
    #[ignore = "bench: run with --ignored"]
    fn bench_module_cache_hit_against_retranslate_synthetic() {
        let mut cache = ModuleCache::new();
        let program = ProgramIdentity {
            vertex_hash: 11,
            fragment_hash: 22,
        };
        cache
            .words(program, GUEST, spelling(), device())
            .expect("seed");
        let rounds = 2_000;
        let start = std::time::Instant::now();
        for _ in 0..rounds {
            std::hint::black_box(
                cache
                    .words(program, GUEST, spelling(), device())
                    .expect("hit"),
            );
        }
        let hit = start.elapsed();
        let start = std::time::Instant::now();
        for _ in 0..rounds {
            std::hint::black_box(
                translate_guest(GUEST, spelling(), device()).expect("retranslate"),
            );
        }
        let retranslate = start.elapsed();
        // The identity shape beside the text shape: the
        // same allocation named a draw, no source scan,
        // hash or compare.
        let vprog: Arc<[u8]> = crate::vulkan::oracle_fixtures::vertex_program().into();
        let fprog: Arc<[u8]> = crate::vulkan::oracle_fixtures::colour_fragment().into();
        let linked = vitars_shader::link_programs_memo_arc(
            &vprog,
            &fprog,
            vitars_shader::LinkOptions::default(),
        )
        .expect("fixture links");
        let linked_program = ProgramIdentity {
            vertex_hash: linked.vertex_hash,
            fragment_hash: linked.fragment_hash,
        };
        cache
            .words_linked(linked_program, &linked, spelling(), device())
            .expect("seed identity");
        let start = std::time::Instant::now();
        for _ in 0..rounds {
            std::hint::black_box(
                cache
                    .words_linked(linked_program, &linked, spelling(), device())
                    .expect("identity hit"),
            );
        }
        let identity = start.elapsed();
        eprintln!(
            "module cache (synthetic): text hit x{rounds} {hit:?}, \
             identity hit x{rounds} {identity:?} (source {} bytes), \
             retranslate x{rounds} {retranslate:?}",
            linked.wgsl.len()
        );
        assert_eq!(cache.hits(), rounds * 2);
        assert_eq!(cache.identity_hits(), rounds);
    }
}

#[cfg(test)]
#[path = "shader_dual_run_test.rs"]
mod dual_run_test;
