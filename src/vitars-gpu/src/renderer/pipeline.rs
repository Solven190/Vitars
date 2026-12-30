//! Pipeline creation, written from zero for the
//! refounded renderer (`docs/vulkan-restructure.md`,
//! restart 2026-12-27).
//!
//! One place spells how a draw becomes a Vulkan
//! graphics pipeline, so no recording site re-derives a
//! rule a black screen once taught:
//!
//! - identity is the canonical baked state whole: both
//!   programs and the patched program by content, the
//!   attribute interface and packed row, sampler counts
//!   (unit numbers never reach a layout), memory
//!   windows, SA lanes, and the fixed-function state
//!   spelled as creation reads it through
//!   `state::canonicalise`. Two spellings creation
//!   cannot tell apart are one identity and compile
//!   once; the bucket hash only spares the scan, and a
//!   hit still proves equality whole, program content
//!   included. Viewport, scissor and stencil reference
//!   are dynamic state, named in the spelling and
//!   excluded from identity by construction;
//! - the creation spelling is judged from that identity
//!   alone: stages and entries (the trivial fragment
//!   where the body is elided), the vertex row and its
//!   stride, topology, rasteriser, multisample with
//!   per-sample shading only where a multisampled
//!   destination read the dual-source lowering did not
//!   take, depth and stencil, blend (dual-source over
//!   recovered over guest, single-channel respelled,
//!   no attachment on a depth-only pass), the binding
//!   layout and module spelling the pipeline stands on,
//!   and the dynamic list. Its refusals are creation's
//!   own, in creation's order: unknown cull on faces,
//!   then an unspellable blend equation the pipeline
//!   evaluates, both `BlendState`. Gates that refuse
//!   earlier (stencil plane, primitive family, device
//!   features) stay with their own slices and are not
//!   re-judged here;
//! - the cache holds pipelines by identity under a soft
//!   cap evicted only where no chain is in flight and
//!   the device is the cache's own, down to three
//!   quarters so eviction amortises, and a hard cap a
//!   single chain refuses past by name instead of
//!   growing without bound. Eviction returns the
//!   handles for the caller to destroy after its idle
//!   and names that survivors renumbered, so held
//!   indices clear whole. Set and pipeline layouts
//!   share by shape beside it, uncapped, destroyed
//!   after the pipelines naming them;
//! - the driver pipeline cache persists by judgement:
//!   a file loads only where its header names this
//!   exact device under the size cap, creation with
//!   initial data retries empty and then keeps the
//!   null cache, a null cache keeps no store, and
//!   saves earn their write by pipelines compiled or
//!   time waited, the final save only where work is
//!   dirty. Every failure costs compile time only.
//!
//! No Vulkan handles live here: the caller spells
//! [`CreationSpelling`] into its create infos, creates
//! through its driver cache, and hands the handle to
//! [`PipelineCache::insert`]. Guest draws do not record
//! through it yet; the render pass handle, shader
//! modules and descriptor sets are the caller's, named
//! by the identity fields that divide them.

use std::sync::Arc;
use std::time::Duration;

use vitars_platform::fasthash::FxHashMap;

use super::shader::{
    BindingShape, DepthClamp, DestInput, GuestBindings, SetBinding, Spelling, guest_bindings,
};
use super::state::{
    BlendAttachment, BlendEquation, BlendFactor, BlendOp, CanonicalScene, CanonicalState,
    ColourKind, CullMode, DepthFormat, GuestState, SceneState, StencilFace, blend_component,
    blend_needed, canonicalise, compare_op, depth_test_needed, equations_used, judge_cull,
    primitive_has_faces, stencil_face, stencil_is_default, target_write_mask,
};
use super::vertex::{FetchFormat, Refusal, refuse};
use crate::vulkan::refusal::IneligibleReason;

/// Pipelines held before a chain begin evicts the
/// coldest quarter. Eviction destroys objects in-flight
/// submissions name, so it runs only where no chain is
/// in flight; a chain crossing the soft cap grows the
/// cache until the next chain begins.
pub const PIPELINE_CACHE_CAP: usize = 512;
/// Pipelines a single chain may grow the cache to
/// before creation refuses by name: the bound on that
/// growth where thousands of new pipelines arrive in
/// one chain.
pub const PIPELINE_CACHE_HARD_CAP: usize = 4096;

/// How many of a cache's coldest entries a chain begin
/// evicts: none under the soft cap, else down to three
/// quarters of it.
pub fn eviction_count(len: usize, cap: usize) -> usize {
    if len >= cap { len - (cap - cap / 4) } else { 0 }
}

/// One attribute as the packed row spells it: shader
/// location, byte offset and fetch format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttributeSpelling {
    pub location: u32,
    pub offset: u32,
    pub format: FetchFormat,
}

/// One draw as pipeline creation is asked for it: the
/// programs, the packed row, the binding shape facts
/// and the guest fixed-function state against its
/// scene. Sampler units stand as the guest named them;
/// canonicalisation keeps their counts alone.
#[derive(Clone, Debug)]
pub struct PipelineRequest {
    pub vertex_program: Arc<[u8]>,
    pub fragment_program: Arc<[u8]>,
    pub patched_program: Arc<[u8]>,
    /// Colour writes masked off whole, the spelling the
    /// shader link also reads.
    pub colour_masked_off: bool,
    /// How the guest layout changed the linked module,
    /// folded by the link: layouts whose modules differ
    /// never share, layouts spelled alike still do.
    pub attribute_interface: u64,
    pub attributes: Vec<AttributeSpelling>,
    pub sampler_units: Vec<u8>,
    pub vertex_sampler_units: Vec<u8>,
    /// Each stage's memory-window binding: `None` for
    /// no window, else whether it binds as storage.
    pub mem_windows: [Option<bool>; 2],
    pub vertex_sa_lanes: u32,
    pub fragment_sa_lanes: u32,
    pub guest: GuestState,
    pub scene: SceneState,
    /// The fragment declares the destination texture, so
    /// the layout carries it.
    pub needs_dest: bool,
    /// The scene serves destination reads through the
    /// colour attachment itself as an input attachment.
    pub dest_input: bool,
    pub samples: u32,
    pub fragment_elided: bool,
    /// Fragment texture units bound at exactly zero LOD
    /// bias: their samples spell without the bias lane,
    /// so they are another module.
    pub zero_bias_units: u64,
}

/// One pipeline's identity: the request canonicalised
/// whole. Equality is exact, program content included;
/// the bucket hash is a lookup spelling, never proof.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PipelineIdentity {
    pub vertex_program: Arc<[u8]>,
    pub fragment_program: Arc<[u8]>,
    pub patched_program: Arc<[u8]>,
    pub colour_masked_off: bool,
    pub attribute_interface: u64,
    pub attributes: Vec<AttributeSpelling>,
    pub sampler_count: usize,
    pub vertex_sampler_count: usize,
    pub mem_windows: [Option<bool>; 2],
    pub vertex_sa_lanes: u32,
    pub fragment_sa_lanes: u32,
    /// The fixed-function state as creation reads it.
    pub canonical: CanonicalState,
    pub needs_dest: bool,
    pub dest_input: bool,
    pub samples: u32,
    /// The device clamps depth in the rasteriser, so
    /// the pipeline enables it and the shader carries
    /// no per-vertex clamp.
    pub depth_clamp: bool,
    pub depth_only: bool,
    pub depthless: bool,
    pub fragment_elided: bool,
    pub zero_bias_units: u64,
}

impl PipelineRequest {
    /// Spell this request as creation reads it, so
    /// states creation cannot tell apart share the one
    /// pipeline instead of each paying a driver compile.
    /// Beyond `state::canonicalise`: sampler unit
    /// numbers drop to counts, and the zero-bias mask
    /// keeps only units the fragment samples where its
    /// body stands.
    pub fn canonicalise(&self) -> PipelineIdentity {
        let canonical = canonicalise(
            &self.guest,
            &self.scene,
            CanonicalScene {
                depth_only: self.scene.depth_only,
                depthless: self.scene.depthless,
                samples: self.samples,
                needs_dest: self.needs_dest,
            },
        );
        let zero_bias_units = if self.fragment_elided {
            0
        } else {
            let sampled = self.sampler_units.iter().fold(0u64, |mask, unit| {
                if *unit < 64 {
                    mask | (1u64 << unit)
                } else {
                    mask
                }
            });
            self.zero_bias_units & sampled
        };
        PipelineIdentity {
            vertex_program: self.vertex_program.clone(),
            fragment_program: self.fragment_program.clone(),
            patched_program: self.patched_program.clone(),
            colour_masked_off: self.colour_masked_off,
            attribute_interface: self.attribute_interface,
            attributes: self.attributes.clone(),
            sampler_count: self.sampler_units.len(),
            vertex_sampler_count: self.vertex_sampler_units.len(),
            mem_windows: self.mem_windows,
            vertex_sa_lanes: self.vertex_sa_lanes,
            fragment_sa_lanes: self.fragment_sa_lanes,
            canonical,
            needs_dest: self.needs_dest,
            dest_input: self.dest_input,
            samples: self.samples,
            depth_clamp: self.scene.device_depth_clamp,
            depth_only: self.scene.depth_only,
            depthless: self.scene.depthless,
            fragment_elided: self.fragment_elided,
            zero_bias_units,
        }
    }
}

impl PipelineIdentity {
    /// The bucket this identity indexes under: every
    /// field equality compares except the program
    /// blobs, whose lengths stand in for them. Equal
    /// identities share a bucket; the bucket's
    /// candidates still prove equality whole.
    pub fn index_hash(&self) -> u64 {
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        let mut mix = |value: u64| {
            hash ^= value;
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
            hash ^= hash >> 29;
        };
        mix(self.vertex_program.len() as u64
            ^ (self.fragment_program.len() as u64).rotate_left(21)
            ^ (self.patched_program.len() as u64).rotate_left(42));
        mix(self.attribute_interface ^ u64::from(self.colour_masked_off));
        mix(self.attributes.len() as u64
            ^ (self.sampler_count as u64) << 16
            ^ (self.vertex_sampler_count as u64) << 32);
        for attr in &self.attributes {
            mix(u64::from(attr.location) | u64::from(attr.offset) << 32);
            mix(u64::from(attr.format.kind as u8)
                | u64::from(attr.format.components) << 8
                | u64::from(attr.format.component_bytes) << 16);
        }
        let windows = self
            .mem_windows
            .iter()
            .enumerate()
            .fold(0u64, |word, (place, window)| {
                word | match window {
                    None => 0,
                    Some(false) => 1,
                    Some(true) => 2,
                } << (2 * place)
            });
        mix(u64::from(self.vertex_sa_lanes)
            | u64::from(self.fragment_sa_lanes) << 32 ^ windows << 24);
        let guest = &self.canonical.guest;
        mix(guest
            .blend_state
            .iter()
            .enumerate()
            .fold(0u64, |word, (place, byte)| {
                word | u64::from(*byte) << (8 * place)
            }));
        mix(guest.depth_bias.0 as u32 as u64 | (guest.depth_bias.1 as u32 as u64) << 32);
        mix(u64::from(guest.depth_func) | u64::from(guest.primitive) << 32);
        mix(u64::from(guest.cull_mode) | u64::from(self.samples) << 32);
        for pair in guest.stencil.chunks(2) {
            mix(u64::from(pair[0]) | u64::from(pair[1]) << 32);
        }
        let factor = |factor: super::state::DestFactor| factor as u64;
        let dest_blend = match self.canonical.dest_blend {
            None => 0,
            Some(blend) => {
                1 | factor(blend.colour.src) << 1
                    | factor(blend.colour.dst) << 4
                    | factor(blend.alpha.src) << 7
                    | factor(blend.alpha.dst) << 10
            }
        };
        mix(u64::from(self.canonical.depth_format.word())
            | (self.canonical.colour as u64) << 32
            | u64::from(self.canonical.alpha_single) << 34
            | u64::from(self.canonical.alpha_fix) << 56
            | u64::from(self.needs_dest) << 35
            | u64::from(self.dest_input) << 36
            | u64::from(self.canonical.dual_source) << 37
            | u64::from(self.depth_clamp) << 38
            | u64::from(self.depth_only) << 39
            | u64::from(self.depthless) << 40
            | u64::from(self.fragment_elided) << 41
            | u64::from(guest.fragment_enabled) << 42
            | u64::from(guest.depth_write) << 43
            | u64::from(guest.two_sided) << 44
            | dest_blend << 45);
        mix(self.zero_bias_units);
        hash
    }

    /// The binding layout this pipeline stands on, and
    /// whether its buffer sets bind dynamically.
    pub fn bindings(&self, max_uniform_dynamic: u32, max_storage_dynamic: u32) -> GuestBindings {
        guest_bindings(&BindingShape {
            vertex_sa_lanes: self.vertex_sa_lanes,
            fragment_sa_lanes: self.fragment_sa_lanes,
            mem_windows: self.mem_windows,
            fragment_samplers: self.sampler_count,
            vertex_samplers: self.vertex_sampler_count,
            needs_dest: self.needs_dest,
            dest_input: self.dest_input,
            max_uniform_dynamic,
            max_storage_dynamic,
        })
    }

    /// How the shared module words are spelled for this
    /// pipeline: pipeline-state variants share one
    /// module-cache entry under it.
    pub fn module_spelling(&self) -> Spelling {
        Spelling {
            depth_clamp: DepthClamp::judge(self.depth_clamp),
            fragment_elided: self.fragment_elided,
            dest: DestInput::judge(self.needs_dest, self.dest_input, self.samples),
        }
    }
}

/// Which stage one pipeline stage spells.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StageKind {
    Vertex,
    Fragment,
}

/// One pipeline stage: its entry, and whether the
/// fragment binds the shared trivial module instead of
/// the guest words.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StageSpelling {
    pub stage: StageKind,
    pub entry: &'static str,
    pub trivial: bool,
}

/// The primitive topology creation spells. A primitive
/// the gate refused earlier never reaches here; the
/// canonical spelling of anything unlisted is the
/// triangle list, as creation has always spelled a
/// key built past the gate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Topology {
    TriangleList = 3,
    LineList = 1,
    PointList = 0,
}

impl Topology {
    pub fn word(self) -> u32 {
        self as u32
    }

    /// Indices in one whole primitive of this topology.
    pub fn index_multiple(self) -> usize {
        match self {
            Topology::TriangleList => 3,
            Topology::LineList => 2,
            Topology::PointList => 1,
        }
    }
}

pub fn topology(primitive: u32) -> Topology {
    match primitive {
        0x0400_0000 | 0x1400_0000 => Topology::LineList,
        0x0800_0000 => Topology::PointList,
        _ => Topology::TriangleList,
    }
}

/// State bound per draw instead of baked, excluded
/// from identity: viewport, scissor and stencil
/// reference, exactly those three.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DynamicState {
    Viewport = 0,
    Scissor = 1,
    StencilReference = 8,
}

impl DynamicState {
    pub fn word(self) -> u32 {
        self as u32
    }
}

pub const DYNAMIC_STATES: [DynamicState; 3] = [
    DynamicState::Viewport,
    DynamicState::Scissor,
    DynamicState::StencilReference,
];

/// The rasteriser as creation spells it: fill,
/// counter-clockwise front (the clip fixup's Y flip
/// already reverses winding), bias factors as slope
/// and constant with no clamp, line width one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RasteriserSpelling {
    pub depth_clamp: bool,
    pub polygon_fill: bool,
    pub cull: CullMode,
    pub front_counter_clockwise: bool,
    pub depth_bias_enable: bool,
    pub depth_bias_constant: f32,
    pub depth_bias_slope: f32,
    pub depth_bias_clamp: f32,
    pub line_width: f32,
}

/// The multisample state: the guest's exact count, no
/// alpha-to-coverage or alpha-to-one, per-sample
/// shading only where the fragment names its sample.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MultisampleSpelling {
    pub samples: u32,
    pub sample_shading: bool,
    pub min_sample_shading: f32,
    pub alpha_to_coverage: bool,
    pub alpha_to_one: bool,
}

/// The depth and stencil state, references spelled as
/// creation bakes them and bound again dynamically at
/// record time; identity dropped them, so they stand
/// at the canonical zero here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DepthStencilSpelling {
    pub depth_test: bool,
    pub depth_write: bool,
    pub depth_compare: super::state::CompareOp,
    pub stencil_test: bool,
    pub front: StencilFace,
    pub back: StencilFace,
    pub depth_bounds: bool,
}

/// One pipeline creation judged whole from its
/// identity: everything the create info spells beside
/// the handles the caller owns (modules, layouts,
/// render pass, subpass zero).
#[derive(Clone, Debug, PartialEq)]
pub struct CreationSpelling {
    pub stages: [StageSpelling; 2],
    /// The packed row's stride: past the last attribute,
    /// rounded to a word, the zero vec4 row where the
    /// module declares no attribute at all.
    pub vertex_stride: u32,
    pub attributes: Vec<AttributeSpelling>,
    pub topology: Topology,
    pub viewport_count: u32,
    pub scissor_count: u32,
    pub rasteriser: RasteriserSpelling,
    pub multisample: MultisampleSpelling,
    pub depth_stencil: DepthStencilSpelling,
    /// `None` on a depth-only pass, whose fragment
    /// colour output the pass discards.
    pub blend: Option<BlendAttachment>,
    pub logic_op_enable: bool,
    pub blend_constants: [f32; 4],
    pub dynamic_states: [DynamicState; 3],
    pub subpass: u32,
    /// The binding layout and dynamic judgement the
    /// pipeline layout is shared under.
    pub bindings: GuestBindings,
    pub module: Spelling,
}

/// Judge one pipeline creation from its canonical
/// identity, in creation's order: cull, then the blend
/// equations the pipeline evaluates. Everything else
/// spells without refusing, exactly as creation does
/// for a key the earlier gates let through.
pub fn spell(
    identity: &PipelineIdentity,
    max_uniform_dynamic: u32,
    max_storage_dynamic: u32,
) -> Result<CreationSpelling, Refusal> {
    let guest = &identity.canonical.guest;
    let has_faces = primitive_has_faces(guest.primitive);
    let cull = if has_faces {
        judge_cull(guest.cull_mode, true)?
    } else {
        CullMode::None
    };

    let colour = identity.canonical.colour;
    let alpha_single = identity.canonical.alpha_single;
    let alpha_fix = identity.canonical.alpha_fix;
    let dual_source = identity.canonical.dual_source;
    let dest_blend = identity.canonical.dest_blend;
    let (colour_used, alpha_used) = equations_used(
        guest.blend_state[0],
        guest.fragment_enabled,
        colour.is_raw64(),
        alpha_single,
        alpha_fix,
        dual_source,
        dest_blend.is_some(),
    );
    let equation = |used: bool, func: u8, src: u8, dst: u8, alpha: bool| {
        if !used {
            return Ok(BlendEquation::REPLACE);
        }
        blend_component(func, src, dst, alpha).ok_or_else(|| {
            // The first unspellable code, colour before
            // alpha, as the log detail spells it.
            let code = match func {
                1..=3 => [src, dst]
                    .into_iter()
                    .find(|code| super::state::blend_factor(*code, alpha).is_none())
                    .unwrap_or(func),
                other => other,
            };
            refuse(IneligibleReason::BlendState, u64::from(code))
        })
    };
    let colour_eq = equation(
        colour_used,
        guest.blend_state[1],
        guest.blend_state[3],
        guest.blend_state[4],
        false,
    )?;
    let alpha_eq = equation(
        alpha_used,
        guest.blend_state[2],
        guest.blend_state[5],
        guest.blend_state[6],
        true,
    )?;
    // A dual-source lowering wins over both: the shader
    // emits G and F and the blend unit makes G + dst*F.
    // A recovered blend wins over the guest equations:
    // the shader emits only the source term.
    let (colour_eq, alpha_eq) = if dual_source {
        (
            BlendEquation {
                src: BlendFactor::One,
                dst: BlendFactor::Src1Colour,
                op: BlendOp::Add,
            },
            BlendEquation {
                src: BlendFactor::One,
                dst: BlendFactor::Src1Alpha,
                op: BlendOp::Add,
            },
        )
    } else if let Some(dest) = dest_blend {
        let term = |term: super::state::DestTerm| BlendEquation {
            src: term.src.factor(),
            dst: term.dst.factor(),
            op: BlendOp::Add,
        };
        (term(dest.colour), term(dest.alpha))
    } else {
        (colour_eq, alpha_eq)
    };
    // A single-channel alpha target stores the alpha
    // channel alone, destination alpha read as that
    // channel; both equations take the respelling.
    let (colour_eq, alpha_eq) = if alpha_single {
        let red = |equation: BlendEquation| {
            let respell = |factor: BlendFactor| match factor {
                BlendFactor::DstAlpha => BlendFactor::DstColour,
                BlendFactor::OneMinusDstAlpha => BlendFactor::OneMinusDstColour,
                other => other,
            };
            BlendEquation {
                src: respell(equation.src),
                dst: respell(equation.dst),
                op: equation.op,
            }
        };
        (red(alpha_eq), red(alpha_eq))
    } else {
        (colour_eq, alpha_eq)
    };
    let write_mask = target_write_mask(
        guest.blend_state[0],
        guest.fragment_enabled,
        alpha_single,
        alpha_fix,
    );
    let blend = (!identity.depth_only).then(|| BlendAttachment {
        enable: blend_needed(
            guest.blend_state,
            guest.fragment_enabled,
            colour,
            alpha_single,
            alpha_fix,
            dual_source,
            dest_blend,
        ),
        colour: colour_eq,
        alpha: alpha_eq,
        write_mask,
    });

    let stride = if identity.attributes.is_empty() {
        16
    } else {
        identity
            .attributes
            .iter()
            .map(|attr| attr.offset + attr.format.bytes())
            .max()
            .unwrap_or(0)
            .next_multiple_of(4)
    };
    let sample_shading =
        identity.samples > 1 && identity.needs_dest && !dual_source && !identity.fragment_elided;
    let front = stencil_face(&guest.stencil, 0);
    let back = if guest.two_sided {
        stencil_face(&guest.stencil, 7)
    } else {
        front
    };

    Ok(CreationSpelling {
        stages: [
            StageSpelling {
                stage: StageKind::Vertex,
                entry: "vs_main",
                trivial: false,
            },
            StageSpelling {
                stage: StageKind::Fragment,
                entry: "fs_main",
                trivial: identity.fragment_elided,
            },
        ],
        vertex_stride: stride,
        attributes: identity.attributes.clone(),
        topology: topology(guest.primitive),
        viewport_count: 1,
        scissor_count: 1,
        rasteriser: RasteriserSpelling {
            depth_clamp: identity.depth_clamp,
            polygon_fill: true,
            cull,
            front_counter_clockwise: true,
            depth_bias_enable: has_faces
                && guest.depth_bias != (0, 0)
                && depth_test_needed(guest.depth_func, guest.depth_write),
            depth_bias_constant: guest.depth_bias.1 as f32,
            depth_bias_slope: guest.depth_bias.0 as f32,
            depth_bias_clamp: 0.0,
            line_width: 1.0,
        },
        multisample: MultisampleSpelling {
            samples: match identity.samples {
                2 => 2,
                4 => 4,
                _ => 1,
            },
            sample_shading,
            min_sample_shading: if sample_shading { 1.0 } else { 0.0 },
            alpha_to_coverage: false,
            alpha_to_one: false,
        },
        depth_stencil: DepthStencilSpelling {
            depth_test: depth_test_needed(guest.depth_func, guest.depth_write),
            depth_write: guest.depth_write,
            depth_compare: compare_op(guest.depth_func >> 22),
            stencil_test: !stencil_is_default(&guest.stencil, guest.two_sided),
            front,
            back,
            depth_bounds: false,
        },
        blend,
        logic_op_enable: false,
        blend_constants: [0.0; 4],
        dynamic_states: DYNAMIC_STATES,
        subpass: 0,
        bindings: identity.bindings(max_uniform_dynamic, max_storage_dynamic),
        module: identity.module_spelling(),
    })
}

/// Guest pipeline lookups split by outcome and by
/// where a miss spent its time, cumulative and
/// differenced per chain for the timing line: a chain
/// whose pipe time stands up names whether it is
/// lookup churn, translation or the driver.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PipeStats {
    pub hits: u64,
    pub misses: u64,
    pub spirv_hits: u64,
    pub spirv_new: u64,
    pub created: u64,
    pub evicted: u64,
    pub hard_refusals: u64,
    pub translation: Duration,
    pub driver_create: Duration,
}

impl PipeStats {
    /// This count since an earlier snapshot, saturating
    /// so a reset never wraps the timing line.
    pub fn since(&self, earlier: &PipeStats) -> PipeStats {
        PipeStats {
            hits: self.hits.saturating_sub(earlier.hits),
            misses: self.misses.saturating_sub(earlier.misses),
            spirv_hits: self.spirv_hits.saturating_sub(earlier.spirv_hits),
            spirv_new: self.spirv_new.saturating_sub(earlier.spirv_new),
            created: self.created.saturating_sub(earlier.created),
            evicted: self.evicted.saturating_sub(earlier.evicted),
            hard_refusals: self.hard_refusals.saturating_sub(earlier.hard_refusals),
            translation: self.translation.saturating_sub(earlier.translation),
            driver_create: self.driver_create.saturating_sub(earlier.driver_create),
        }
    }
}

/// What a cache probe answered: a held pipeline's
/// place, a miss to create under the canonical
/// identity, or the hard cap refusing by name before
/// any module, layout or creation work.
#[derive(Debug)]
pub enum Probe {
    Hit(usize),
    Miss(PipelineIdentity),
    HardCap(PipelineIdentity),
}

#[derive(Debug)]
struct Entry<T> {
    identity: PipelineIdentity,
    last_used: u64,
    dynamic: bool,
    handle: T,
}

/// What an eviction did: the handles the caller
/// destroys after its idle, and whether survivors
/// renumbered so held indices clear whole.
#[derive(Debug)]
pub struct Eviction<T> {
    pub handles: Vec<T>,
    pub renumbered: bool,
}

/// Pipelines by canonical identity, one owner: nothing
/// else creates a guest pipeline. Handles are the
/// caller's Vulkan objects; this cache judges hits,
/// caps and eviction order and never destroys.
#[derive(Debug)]
pub struct PipelineCache<T> {
    entries: Vec<Entry<T>>,
    index: FxHashMap<u64, Vec<usize>>,
    tick: u64,
    stats: PipeStats,
}

impl<T> Default for PipelineCache<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> PipelineCache<T> {
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
            index: FxHashMap::with_capacity_and_hasher(128, Default::default()),
            tick: 0,
            stats: PipeStats::default(),
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn stats(&self) -> PipeStats {
        self.stats
    }

    pub fn record_spirv(&mut self, hit: bool, translation: Duration) {
        if hit {
            self.stats.spirv_hits += 1;
        } else {
            self.stats.spirv_new += 1;
        }
        self.stats.translation += translation;
    }

    pub fn record_driver_create(&mut self, elapsed: Duration) {
        self.stats.driver_create += elapsed;
    }

    /// The held pipeline an identity hits, by bucket
    /// then exact equality whole, without touching the
    /// tick or the stats.
    pub fn find(&self, identity: &PipelineIdentity) -> Option<usize> {
        self.index.get(&identity.index_hash()).and_then(|bucket| {
            bucket
                .iter()
                .copied()
                .find(|&place| self.entries[place].identity == *identity)
        })
    }

    /// Probe one request: canonicalise, hit the held
    /// pipeline and refresh its tick, or miss under the
    /// canonical identity. Past the soft cap the cache
    /// grows until the next chain begin evicts; only
    /// the hard cap refuses, and it refuses here,
    /// before any creation work.
    pub fn probe(&mut self, request: &PipelineRequest) -> Probe {
        let identity = request.canonicalise();
        if let Some(place) = self.find(&identity) {
            self.tick += 1;
            self.entries[place].last_used = self.tick;
            self.stats.hits += 1;
            return Probe::Hit(place);
        }
        self.stats.misses += 1;
        if self.entries.len() >= PIPELINE_CACHE_HARD_CAP {
            self.stats.hard_refusals += 1;
            return Probe::HardCap(identity);
        }
        Probe::Miss(identity)
    }

    /// The hard-cap refusal a probe answered, named for
    /// the log with the size that refused.
    pub fn hard_cap_refusal(&self) -> Refusal {
        refuse(IneligibleReason::ResourceLimit, self.entries.len() as u64)
    }

    /// Hold a created pipeline under its identity. The
    /// caller created it through the spelling the
    /// identity judged; a refused creation inserts
    /// nothing, so the refusal repeats by name.
    pub fn insert(&mut self, identity: PipelineIdentity, dynamic: bool, handle: T) -> usize {
        self.tick += 1;
        self.stats.created += 1;
        let place = self.entries.len();
        self.index
            .entry(identity.index_hash())
            .or_default()
            .push(place);
        self.entries.push(Entry {
            identity,
            last_used: self.tick,
            dynamic,
            handle,
        });
        place
    }

    pub fn handle(&self, place: usize) -> &T {
        &self.entries[place].handle
    }

    /// Whether draws through this pipeline can share
    /// their buffer sets per scene.
    pub fn dynamic(&self, place: usize) -> bool {
        self.entries[place].dynamic
    }

    pub fn identity(&self, place: usize) -> &PipelineIdentity {
        &self.entries[place].identity
    }

    /// Evict at a chain or scene begin: nothing where a
    /// chain is in flight or the device is not the
    /// cache's own, else the coldest entries down to
    /// three quarters of the soft cap. The caller idled
    /// the device first and destroys the returned
    /// handles; survivors renumber, so held draw-state
    /// indices clear whole where `renumbered` stands.
    pub fn evict_at_begin(&mut self, chain_in_flight: bool, own_device: bool) -> Eviction<T> {
        if chain_in_flight || !own_device {
            return Eviction {
                handles: Vec::new(),
                renumbered: false,
            };
        }
        let evict = eviction_count(self.entries.len(), PIPELINE_CACHE_CAP);
        self.evict_coldest(evict)
    }

    /// Evict the coldest `evict` entries, rebuilding
    /// the index over the survivors' new places.
    pub fn evict_coldest(&mut self, evict: usize) -> Eviction<T> {
        let evict = evict.min(self.entries.len());
        if evict == 0 {
            return Eviction {
                handles: Vec::new(),
                renumbered: false,
            };
        }
        let mut order: Vec<usize> = (0..self.entries.len()).collect();
        order.sort_by_key(|&place| self.entries[place].last_used);
        let evicted: std::collections::HashSet<usize> = order[..evict].iter().copied().collect();
        let mut survivors = Vec::with_capacity(self.entries.len() - evict);
        let mut handles = Vec::with_capacity(evict);
        for (place, entry) in self.entries.drain(..).enumerate() {
            if evicted.contains(&place) {
                handles.push(entry.handle);
            } else {
                survivors.push(entry);
            }
        }
        self.entries = survivors;
        self.index.clear();
        for (place, entry) in self.entries.iter().enumerate() {
            self.index
                .entry(entry.identity.index_hash())
                .or_default()
                .push(place);
        }
        self.stats.evicted += evict as u64;
        Eviction {
            handles,
            renumbered: true,
        }
    }

    /// Every held handle, for destruction after the
    /// owner idled the device, pipelines before the
    /// layouts and modules they name.
    pub fn drain_handles(&mut self) -> Vec<T> {
        self.index.clear();
        self.entries.drain(..).map(|entry| entry.handle).collect()
    }
}

/// Set and pipeline layouts shared by shape, uncapped:
/// a state variant of one shape names the same
/// handles, so descriptor sets bound through one stay
/// bound across a pipeline change to another variant.
/// Pipeline eviction destroys no layout a held set
/// names; layouts destroy after every pipeline.
#[derive(Debug)]
pub struct LayoutCache<S, P> {
    sets: Vec<(Vec<SetBinding>, S)>,
    pipelines: Vec<([S; 4], P)>,
}

impl<S: Copy + PartialEq, P> Default for LayoutCache<S, P> {
    fn default() -> Self {
        Self::new()
    }
}

impl<S: Copy + PartialEq, P> LayoutCache<S, P> {
    pub fn new() -> Self {
        Self {
            sets: Vec::new(),
            pipelines: Vec::new(),
        }
    }

    pub fn set_count(&self) -> usize {
        self.sets.len()
    }

    pub fn pipeline_count(&self) -> usize {
        self.pipelines.len()
    }

    /// The shared set layout for one binding shape,
    /// where one is held.
    pub fn set_layout(&self, bindings: &[SetBinding]) -> Option<S> {
        self.sets
            .iter()
            .find(|(shape, _)| shape.as_slice() == bindings)
            .map(|(_, layout)| *layout)
    }

    pub fn insert_set_layout(&mut self, bindings: Vec<SetBinding>, layout: S) -> S {
        self.sets.push((bindings, layout));
        layout
    }

    /// The shared pipeline layout for four set layouts,
    /// where one is held.
    pub fn pipeline_layout(&self, layouts: [S; 4]) -> Option<&P> {
        self.pipelines
            .iter()
            .find(|(shape, _)| *shape == layouts)
            .map(|(_, layout)| layout)
    }

    pub fn insert_pipeline_layout(&mut self, layouts: [S; 4], layout: P) {
        self.pipelines.push((layouts, layout));
    }

    /// Every layout handle in destruction order:
    /// pipeline layouts first, then the set layouts
    /// they name.
    pub fn drain_handles(&mut self) -> (Vec<P>, Vec<S>) {
        (
            self.pipelines.drain(..).map(|(_, layout)| layout).collect(),
            self.sets.drain(..).map(|(_, layout)| layout).collect(),
        )
    }
}

/// File name inside the cache directory.
pub const DRIVER_CACHE_FILE: &str = "vitars-pipeline-cache.bin";
/// Largest driver cache file loaded or written. A
/// title's compiled pipelines are megabytes; past this
/// the file is not ours to trust or keep growing.
pub const DRIVER_CACHE_CAP_BYTES: u64 = 64 * 1024 * 1024;
/// New pipelines that earn a mid-run save on their
/// own: a loading screen compiling a burst persists
/// it without waiting for the timer or a clean drop.
pub const DRIVER_SAVE_AFTER_PIPELINES: u64 = 32;
/// Longest a smaller dirty count waits for its save.
pub const DRIVER_SAVE_AFTER: Duration = Duration::from_secs(10);
/// `VkPipelineCacheHeaderVersionOne` size in bytes.
pub const DRIVER_HEADER_BYTES: usize = 32;
/// The header version creation spells and load demands.
pub const DRIVER_HEADER_VERSION: u32 = 1;

/// The device a cache file must name: vendor, device
/// and pipeline-cache UUID from the physical device
/// properties.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DriverCacheIdentity {
    pub vendor_id: u32,
    pub device_id: u32,
    pub uuid: [u8; 16],
}

/// Why no persistence store stands: no cache directory
/// was given, or the knob turned it off.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NoStore {
    NoDirectory,
    KnobOff,
}

/// Whether persistence stands at all, judged before
/// any file is read.
pub fn judge_store(has_directory: bool, knob_enabled: bool) -> Result<(), NoStore> {
    if !has_directory {
        return Err(NoStore::NoDirectory);
    }
    if !knob_enabled {
        return Err(NoStore::KnobOff);
    }
    Ok(())
}

/// Why a cache file's header does not name this
/// device, with the values that decided it for the
/// log. Anything here is another device's, another
/// driver's or a torn write's bytes, and none of it
/// reaches the driver.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeaderRefusal {
    Short { bytes: usize },
    HeaderSize { size: u32 },
    HeaderVersion { version: u32 },
    Vendor { file: u32, device: u32 },
    Device { file: u32, device: u32 },
    Uuid,
}

impl HeaderRefusal {
    pub fn detail(&self) -> String {
        match *self {
            HeaderRefusal::Short { bytes } => {
                format!("short file: {bytes} bytes, the header alone needs {DRIVER_HEADER_BYTES}")
            }
            HeaderRefusal::HeaderSize { size } => {
                format!("header size {size}, expected {DRIVER_HEADER_BYTES}")
            }
            HeaderRefusal::HeaderVersion { version } => {
                format!("header version {version}, expected {DRIVER_HEADER_VERSION}")
            }
            HeaderRefusal::Vendor { file, device } => {
                format!("vendor {file:#x}, this device is {device:#x}")
            }
            HeaderRefusal::Device { file, device } => {
                format!("device {file:#x}, this device is {device:#x}")
            }
            HeaderRefusal::Uuid => "pipeline cache UUID does not name this device".to_string(),
        }
    }
}

/// The header check: a version-one cache header naming
/// this device exactly.
pub fn validate_header(data: &[u8], identity: DriverCacheIdentity) -> Result<(), HeaderRefusal> {
    if data.len() < DRIVER_HEADER_BYTES {
        return Err(HeaderRefusal::Short { bytes: data.len() });
    }
    let word = |at: usize| u32::from_le_bytes(data[at..at + 4].try_into().unwrap());
    let (header_size, header_version, file_vendor, file_device) =
        (word(0), word(4), word(8), word(12));
    if header_size as usize != DRIVER_HEADER_BYTES {
        return Err(HeaderRefusal::HeaderSize { size: header_size });
    }
    if header_version != DRIVER_HEADER_VERSION {
        return Err(HeaderRefusal::HeaderVersion {
            version: header_version,
        });
    }
    if file_vendor != identity.vendor_id {
        return Err(HeaderRefusal::Vendor {
            file: file_vendor,
            device: identity.vendor_id,
        });
    }
    if file_device != identity.device_id {
        return Err(HeaderRefusal::Device {
            file: file_device,
            device: identity.device_id,
        });
    }
    if data[16..DRIVER_HEADER_BYTES] != identity.uuid {
        return Err(HeaderRefusal::Uuid);
    }
    Ok(())
}

/// Why a persisted file starts cold. Every reason
/// costs compile time only; the renderer runs on an
/// empty or null cache exactly as without persistence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColdStart {
    Missing,
    Unreadable,
    OverCap { bytes: u64 },
    Header(HeaderRefusal),
}

/// Judge a read cache file whole: its size against
/// the cap first, then its header against this
/// device. `Ok` is the byte count handed to the
/// driver as initial data.
pub fn judge_loaded_file(
    size: u64,
    data: &[u8],
    identity: DriverCacheIdentity,
) -> Result<usize, ColdStart> {
    if size > DRIVER_CACHE_CAP_BYTES {
        return Err(ColdStart::OverCap { bytes: size });
    }
    validate_header(data, identity).map_err(ColdStart::Header)?;
    Ok(data.len())
}

/// What driver-cache creation settled on: the loaded
/// bytes, an empty cache, or the null cache pipelines
/// were created with before persistence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DriverCacheCreated {
    Loaded { bytes: usize },
    Empty,
    Null,
}

/// Judge creation from its attempts: initial data
/// first where a file loaded, a failed loaded creation
/// retries empty, a failed empty creation keeps null.
/// A null cache keeps no store, whose saves would name
/// it; a retry that lands empty loads zero bytes.
pub fn judge_creation(
    loaded_bytes: usize,
    first_ok: bool,
    retry_ok: Option<bool>,
) -> DriverCacheCreated {
    if first_ok {
        return if loaded_bytes > 0 {
            DriverCacheCreated::Loaded {
                bytes: loaded_bytes,
            }
        } else {
            DriverCacheCreated::Empty
        };
    }
    if loaded_bytes == 0 {
        return DriverCacheCreated::Null;
    }
    match retry_ok {
        Some(true) => DriverCacheCreated::Empty,
        _ => DriverCacheCreated::Null,
    }
}

impl DriverCacheCreated {
    pub fn store_kept(self) -> bool {
        self != DriverCacheCreated::Null
    }

    pub fn loaded_bytes(self) -> usize {
        match self {
            DriverCacheCreated::Loaded { bytes } => bytes,
            _ => 0,
        }
    }
}

/// Persistence state for one renderer's driver cache:
/// what loaded, and how much compiled work the last
/// save already covered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DriverStore {
    pub identity: DriverCacheIdentity,
    pub loaded_bytes: usize,
    pub saved_pipelines: u64,
}

/// What extracting the driver's cache bytes answered,
/// and what it does to the save accounting: a read
/// failure stays dirty for the next due save, bytes
/// over the cap or failing their own header check
/// mark the work covered so the refusal does not
/// repeat every chain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExtractVerdict {
    Save { bytes: usize },
    ReadFailed,
    OverCap { bytes: usize },
    Header(HeaderRefusal),
}

impl DriverStore {
    pub fn new(identity: DriverCacheIdentity, loaded_bytes: usize) -> Self {
        Self {
            identity,
            loaded_bytes,
            saved_pipelines: 0,
        }
    }

    /// Whether a mid-run save is due at a chain or
    /// scene begin: dirty work that compiled enough on
    /// its own, or waited long enough.
    pub fn save_due(&self, pipelines_created: u64, since_last_save: Duration) -> bool {
        let dirty = pipelines_created.saturating_sub(self.saved_pipelines);
        dirty > 0 && (dirty >= DRIVER_SAVE_AFTER_PIPELINES || since_last_save >= DRIVER_SAVE_AFTER)
    }

    /// Whether the final save at drop writes: nothing
    /// compiled since the last save is nothing to write.
    pub fn final_save_due(&self, pipelines_created: u64) -> bool {
        pipelines_created != self.saved_pipelines
    }

    /// Judge the driver's current cache bytes before
    /// they are trusted to disk, settling the accounting
    /// each verdict carries. The caller restarts its
    /// save timer on every attempt, whatever answers,
    /// so a failing save does not retry every chain.
    pub fn judge_extract(&mut self, data: Option<&[u8]>, pipelines_created: u64) -> ExtractVerdict {
        let Some(data) = data else {
            return ExtractVerdict::ReadFailed;
        };
        if data.len() as u64 > DRIVER_CACHE_CAP_BYTES {
            self.saved_pipelines = pipelines_created;
            return ExtractVerdict::OverCap { bytes: data.len() };
        }
        if let Err(why) = validate_header(data, self.identity) {
            self.saved_pipelines = pipelines_created;
            return ExtractVerdict::Header(why);
        }
        ExtractVerdict::Save { bytes: data.len() }
    }

    /// A save landed (or its writer started): the work
    /// it covered earns no next save. A writer that
    /// could not start records nothing, so the final
    /// save still writes the work.
    pub fn record_saved(&mut self, pipelines_created: u64) {
        self.saved_pipelines = pipelines_created;
    }
}

/// The temporary sibling one atomic save writes,
/// fsyncs and renames over the cache file, so a kill
/// anywhere leaves either cache whole. The process id
/// keeps two renderers' saves from sharing a temporary.
pub fn driver_tmp_file(process_id: u32) -> String {
    format!("vitars-pipeline-cache.tmp-{process_id}")
}

/// The colour and depth formats one identity's render
/// pass carries, named beside the spelling so the
/// caller caches passes by the same identity fields.
pub fn pass_formats(identity: &PipelineIdentity) -> (ColourKind, DepthFormat) {
    (identity.canonical.colour, identity.canonical.depth_format)
}

#[cfg(test)]
#[path = "pipeline_dual_run_test.rs"]
mod dual_run_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::renderer::state::DestFactor;
    use crate::renderer::vertex::{FetchFormat, FetchKind};

    pub(super) fn request() -> PipelineRequest {
        PipelineRequest {
            vertex_program: Arc::from(&[1u8, 2, 3][..]),
            fragment_program: Arc::from(&[4u8, 5][..]),
            patched_program: Arc::from(&[][..]),
            colour_masked_off: false,
            attribute_interface: 0,
            attributes: vec![AttributeSpelling {
                location: 0,
                offset: 0,
                format: FetchFormat {
                    kind: FetchKind::RepackedFloat,
                    components: 4,
                    component_bytes: 4,
                },
            }],
            sampler_units: vec![3],
            vertex_sampler_units: Vec::new(),
            mem_windows: [None, Some(true)],
            vertex_sa_lanes: 2,
            fragment_sa_lanes: 3,
            guest: GuestState {
                blend_state: [0x0f, 1, 1, 1, 0, 1, 0],
                fragment_enabled: true,
                depth_write: true,
                depth_func: 0,
                depth_bias: (0, 0),
                cull_mode: 0,
                primitive: 0,
                stencil: [0; 14],
                two_sided: false,
            },
            scene: SceneState {
                colour: ColourKind::Unorm8,
                alpha_single: false,
                alpha_fix: false,
                depth_format: DepthFormat::D32,
                depth_only: false,
                depthless: false,
                dual_source: false,
                dest_blend: None,
                device_depth_clamp: false,
            },
            needs_dest: false,
            dest_input: false,
            samples: 1,
            fragment_elided: false,
            zero_bias_units: 0,
        }
    }

    #[test]
    fn canonical_spellings_share_one_identity() {
        // Sampler unit numbers and the stencil reference
        // drop; counts and the dynamic list stand.
        let mut a = request();
        a.sampler_units = vec![3, 7];
        a.guest.stencil = [7 << 25, 1, 2, 3, 0xff, 0x0f, 0x42, 0, 0, 0, 0, 0, 0, 0];
        let mut b = request();
        b.sampler_units = vec![0, 1];
        b.guest.stencil = [7 << 25, 1, 2, 3, 0xff, 0x0f, 0x99, 5, 5, 5, 5, 5, 5, 5];
        let (a, b) = (a.canonicalise(), b.canonicalise());
        assert_eq!(a, b);
        assert_eq!(a.index_hash(), b.index_hash());
        assert_eq!(a.canonical.guest.stencil[6], 0);
        assert_eq!(
            DYNAMIC_STATES.map(|state| state.word()),
            [0, 1, 8],
            "viewport, scissor, stencil reference"
        );
        // Depth state against a depthless pass, colour
        // kind in a depth-only pass, cull and bias on a
        // primitive with no faces: one identity each.
        let mut a = request();
        a.scene.depthless = true;
        a.guest.depth_bias = (3, 4);
        a.guest.stencil = [1; 14];
        let mut b = request();
        b.scene.depthless = true;
        assert_eq!(a.canonicalise(), b.canonicalise());
        let mut a = request();
        a.scene.depth_only = true;
        a.scene.colour = ColourKind::Float16;
        a.scene.alpha_single = true;
        let mut b = request();
        b.scene.depth_only = true;
        assert_eq!(a.canonicalise(), b.canonicalise());
        let mut a = request();
        a.guest.primitive = 0x0800_0000;
        a.guest.cull_mode = 2;
        a.guest.depth_bias = (1, 1);
        let mut b = request();
        b.guest.primitive = 0x0800_0000;
        assert_eq!(a.canonicalise(), b.canonicalise());
        // Zero bias keeps sampled units only, and none
        // where the fragment body is elided.
        let mut a = request();
        a.sampler_units = vec![3];
        a.zero_bias_units = (1 << 3) | (1 << 5);
        assert_eq!(a.canonicalise().zero_bias_units, 1 << 3);
        a.fragment_elided = true;
        assert_eq!(a.canonicalise().zero_bias_units, 0);
    }

    #[test]
    fn baked_fields_split_the_identity() {
        let base = request().canonicalise();
        let variants: [fn(&mut PipelineRequest); 8] = [
            |r| r.samples = 4,
            |r| r.scene.device_depth_clamp = true,
            |r| r.needs_dest = true,
            |r| r.vertex_sa_lanes = 4,
            |r| r.fragment_elided = true,
            |r| r.attributes[0].offset = 16,
            |r| r.guest.cull_mode = 1,
            |r| r.scene.dual_source = true,
        ];
        for mutate in variants {
            let mut variant = request();
            mutate(&mut variant);
            let variant = variant.canonicalise();
            assert_ne!(base, variant);
            assert_ne!(base.index_hash(), variant.index_hash());
        }
        // Same-length program content shares the bucket
        // but never the equality.
        let mut other = request();
        other.vertex_program = Arc::from(&[9u8, 8, 7][..]);
        let other = other.canonicalise();
        assert_ne!(base, other);
        assert_eq!(base.index_hash(), other.index_hash());
        let _ = DestFactor::One;
    }

    #[test]
    fn the_spelling_names_creation_whole() {
        let identity = request().canonicalise();
        let spelling = spell(&identity, 8, 4).expect("spelling");
        assert_eq!(spelling.stages[0].entry, "vs_main");
        assert_eq!(spelling.stages[1].entry, "fs_main");
        assert!(!spelling.stages[1].trivial);
        assert_eq!(spelling.vertex_stride, 16);
        assert_eq!(spelling.topology, Topology::TriangleList);
        assert_eq!((spelling.viewport_count, spelling.scissor_count), (1, 1));
        assert_eq!(spelling.rasteriser.cull, CullMode::None);
        assert!(spelling.rasteriser.front_counter_clockwise);
        assert_eq!(spelling.multisample.samples, 1);
        assert!(!spelling.multisample.sample_shading);
        assert!(spelling.depth_stencil.depth_test);
        assert!(spelling.depth_stencil.depth_write);
        let blend = spelling.blend.expect("blend attachment");
        assert!(!blend.enable, "replace blends nothing");
        assert_eq!(blend.write_mask, 0xf);
        assert_eq!(spelling.subpass, 0);
        assert!(spelling.bindings.dynamic);
        // Elided fragment binds the trivial module, and
        // a depth-only pass spells no blend attachment.
        let mut elided = request();
        elided.fragment_elided = true;
        let spelling = spell(&elided.canonicalise(), 8, 4).expect("elided");
        assert!(spelling.stages[1].trivial);
        let mut depth_only = request();
        depth_only.scene.depth_only = true;
        let spelling = spell(&depth_only.canonicalise(), 8, 4).expect("depth only");
        assert_eq!(spelling.blend, None);
        // Multisampled destination read shades per
        // sample unless dual-source or elided.
        let mut msaa = request();
        msaa.samples = 4;
        msaa.needs_dest = true;
        let spelling = spell(&msaa.canonicalise(), 8, 4).expect("msaa dest");
        assert!(spelling.multisample.sample_shading);
        assert_eq!(spelling.multisample.min_sample_shading, 1.0);
        msaa.scene.dual_source = true;
        let spelling = spell(&msaa.canonicalise(), 8, 4).expect("dual dest");
        assert!(!spelling.multisample.sample_shading);
        // Creation's own refusals, cull before blend.
        let mut bad = request();
        bad.guest.cull_mode = 9;
        bad.guest.blend_state = [0x0f, 9, 1, 1, 0, 1, 0];
        let refusal = spell(&bad.canonicalise(), 8, 4).expect_err("cull first");
        assert_eq!(refusal.reason, IneligibleReason::BlendState);
        assert_eq!(refusal.detail, 9);
        let mut bad = request();
        bad.guest.blend_state = [0x0f, 1, 1, 11, 0, 1, 0];
        let refusal = spell(&bad.canonicalise(), 8, 4).expect_err("blend code");
        assert_eq!(refusal.detail, 11);
        // An unspellable equation no channel evaluates
        // refuses nothing.
        let mut unused = request();
        unused.guest.blend_state = [0x01, 9, 1, 11, 0, 1, 0];
        assert!(spell(&unused.canonicalise(), 8, 4).is_ok());
    }

    #[test]
    fn the_cache_hits_evicts_and_refuses_by_cap() {
        let mut cache: PipelineCache<u32> = PipelineCache::new();
        let identity = match cache.probe(&request()) {
            Probe::Miss(identity) => identity,
            other => panic!("first probe misses: {other:?}"),
        };
        assert_eq!(cache.insert(identity, true, 7), 0);
        assert!(matches!(cache.probe(&request()), Probe::Hit(0)));
        assert_eq!(*cache.handle(0), 7);
        assert!(cache.dynamic(0));
        assert_eq!((cache.stats().hits, cache.stats().misses), (1, 1));
        // A same-bucket stranger misses whole.
        let mut stranger = request();
        stranger.vertex_program = Arc::from(&[9u8, 8, 7][..]);
        assert!(matches!(cache.probe(&stranger), Probe::Miss(_)));
        // Eviction judgement: none under the cap, none
        // in flight or on another device, the coldest
        // quarter at the cap.
        assert_eq!(
            eviction_count(PIPELINE_CACHE_CAP - 1, PIPELINE_CACHE_CAP),
            0
        );
        assert_eq!(
            eviction_count(PIPELINE_CACHE_CAP, PIPELINE_CACHE_CAP),
            PIPELINE_CACHE_CAP / 4
        );
        assert_eq!(
            eviction_count(PIPELINE_CACHE_CAP + 100, PIPELINE_CACHE_CAP),
            PIPELINE_CACHE_CAP / 4 + 100
        );
        let mut cache: PipelineCache<u32> = PipelineCache::new();
        for place in 0..PIPELINE_CACHE_CAP {
            let mut variant = request();
            variant.attribute_interface = place as u64;
            let identity = variant.canonicalise();
            cache.insert(identity, false, place as u32);
        }
        // Refresh the coldest so it survives.
        let mut warm = request();
        warm.attribute_interface = 0;
        assert!(matches!(cache.probe(&warm), Probe::Hit(0)));
        assert!(cache.evict_at_begin(true, true).handles.is_empty());
        assert!(cache.evict_at_begin(false, false).handles.is_empty());
        let eviction = cache.evict_at_begin(false, true);
        assert_eq!(eviction.handles.len(), PIPELINE_CACHE_CAP / 4);
        assert!(eviction.renumbered);
        assert!(!eviction.handles.contains(&0), "refreshed survives");
        assert!(eviction.handles.contains(&1), "coldest evicts");
        assert_eq!(cache.len(), PIPELINE_CACHE_CAP * 3 / 4);
        assert!(matches!(cache.probe(&warm), Probe::Hit(_)));
        // The hard cap refuses before creation, counted.
        let mut cache: PipelineCache<u32> = PipelineCache::new();
        for place in 0..PIPELINE_CACHE_HARD_CAP {
            let mut variant = request();
            variant.attribute_interface = place as u64;
            cache.insert(variant.canonicalise(), false, place as u32);
        }
        let mut fresh = request();
        fresh.attribute_interface = u64::MAX;
        assert!(matches!(cache.probe(&fresh), Probe::HardCap(_)));
        assert_eq!(cache.stats().hard_refusals, 1);
        assert_eq!(
            cache.hard_cap_refusal().reason,
            IneligibleReason::ResourceLimit
        );
        // A held pipeline still hits at the hard cap.
        let mut held = request();
        held.attribute_interface = 0;
        assert!(matches!(cache.probe(&held), Probe::Hit(0)));
    }

    #[test]
    fn layouts_share_by_shape() {
        let identity = request().canonicalise();
        let bindings = identity.bindings(8, 4);
        let mut layouts: LayoutCache<u32, u32> = LayoutCache::new();
        assert_eq!(layouts.set_layout(&bindings.sets[0]), None);
        layouts.insert_set_layout(bindings.sets[0].clone(), 10);
        assert_eq!(layouts.set_layout(&bindings.sets[0]), Some(10));
        assert_eq!(layouts.set_layout(&bindings.sets[1]), None);
        layouts.insert_pipeline_layout([10, 11, 12, 13], 20);
        assert_eq!(layouts.pipeline_layout([10, 11, 12, 13]), Some(&20));
        assert_eq!(layouts.pipeline_layout([10, 11, 12, 14]), None);
        let (pipelines, sets) = layouts.drain_handles();
        assert_eq!(pipelines, [20]);
        assert_eq!(sets, [10]);
    }

    fn driver_identity() -> DriverCacheIdentity {
        DriverCacheIdentity {
            vendor_id: 0x13b5,
            device_id: 0x7093,
            uuid: [3; 16],
        }
    }

    fn driver_header(identity: DriverCacheIdentity) -> Vec<u8> {
        let mut data = Vec::new();
        for word in [
            DRIVER_HEADER_BYTES as u32,
            DRIVER_HEADER_VERSION,
            identity.vendor_id,
            identity.device_id,
        ] {
            data.extend_from_slice(&word.to_le_bytes());
        }
        data.extend_from_slice(&identity.uuid);
        data.extend_from_slice(&[7; 64]);
        data
    }

    #[test]
    fn driver_persistence_judges_whole() {
        assert_eq!(judge_store(false, true), Err(NoStore::NoDirectory));
        assert_eq!(judge_store(true, false), Err(NoStore::KnobOff));
        assert_eq!(judge_store(true, true), Ok(()));
        let identity = driver_identity();
        let good = driver_header(identity);
        assert_eq!(
            judge_loaded_file(good.len() as u64, &good, identity),
            Ok(good.len())
        );
        assert_eq!(
            judge_loaded_file(DRIVER_CACHE_CAP_BYTES + 1, &good, identity),
            Err(ColdStart::OverCap {
                bytes: DRIVER_CACHE_CAP_BYTES + 1
            })
        );
        for (at, name) in [
            (0, "header size"),
            (4, "header version"),
            (8, "vendor"),
            (12, "device"),
            (16, "UUID"),
        ] {
            let mut bad = good.clone();
            bad[at] ^= 0xff;
            let why = validate_header(&bad, identity).expect_err("bad header");
            assert!(why.detail().contains(name), "{}", why.detail());
        }
        assert!(
            validate_header(&good[..10], identity)
                .expect_err("short")
                .detail()
                .contains("short file")
        );
        // Creation retries empty, then null; null keeps
        // no store and loads nothing.
        assert_eq!(
            judge_creation(96, true, None),
            DriverCacheCreated::Loaded { bytes: 96 }
        );
        assert_eq!(
            judge_creation(96, false, Some(true)),
            DriverCacheCreated::Empty
        );
        assert_eq!(
            judge_creation(96, false, Some(false)),
            DriverCacheCreated::Null
        );
        assert_eq!(judge_creation(0, true, None), DriverCacheCreated::Empty);
        assert_eq!(judge_creation(0, false, None), DriverCacheCreated::Null);
        assert!(!DriverCacheCreated::Null.store_kept());
        assert_eq!(DriverCacheCreated::Empty.loaded_bytes(), 0);
        // Saves earn their write by count or by wait,
        // the final save by dirty work alone.
        let mut store = DriverStore::new(identity, 96);
        assert!(!store.save_due(0, Duration::from_secs(60)));
        assert!(!store.save_due(31, Duration::from_secs(9)));
        assert!(store.save_due(32, Duration::ZERO));
        assert!(store.save_due(1, Duration::from_secs(10)));
        assert!(store.final_save_due(1));
        assert_eq!(store.judge_extract(None, 32), ExtractVerdict::ReadFailed);
        assert!(store.final_save_due(32), "read failure stays dirty");
        assert_eq!(
            store.judge_extract(Some(&good), 32),
            ExtractVerdict::Save { bytes: good.len() }
        );
        store.record_saved(32);
        assert!(!store.final_save_due(32));
        assert!(!store.save_due(32, Duration::from_secs(60)));
        let mut foreign = good.clone();
        foreign[8] ^= 0xff;
        assert!(matches!(
            store.judge_extract(Some(&foreign), 64),
            ExtractVerdict::Header(_)
        ));
        assert!(!store.final_save_due(64), "header refusal marks covered");
        assert_eq!(driver_tmp_file(42), "vitars-pipeline-cache.tmp-42");
        assert_eq!(DRIVER_CACHE_FILE, "vitars-pipeline-cache.bin");
    }

    /// Speed shape, run explicitly. Synthetic: probe
    /// hits and canonicalisation over one identity on
    /// this host; it prices the judgement, not a
    /// renderer, and no gain is claimed from it.
    #[test]
    #[ignore = "bench: run with --ignored"]
    fn bench_probe_and_canonicalise_synthetic() {
        let mut cache: PipelineCache<u32> = PipelineCache::new();
        let identity = request().canonicalise();
        cache.insert(identity, true, 0);
        let shape = request();
        let started = std::time::Instant::now();
        let mut hits = 0u64;
        for _ in 0..100_000 {
            if matches!(cache.probe(&shape), Probe::Hit(0)) {
                hits += 1;
            }
        }
        eprintln!(
            "pipeline probe hit x100k: {:?} ({hits} hits)",
            started.elapsed()
        );
        let started = std::time::Instant::now();
        let mut hash = 0u64;
        for _ in 0..100_000 {
            hash ^= shape.canonicalise().index_hash();
        }
        eprintln!(
            "pipeline canonicalise+hash x100k: {:?} ({hash:#x})",
            started.elapsed()
        );
    }
}
