//! Fact extraction from a guest scene descriptor, written
//! from zero for the refounded renderer
//! (`docs/vulkan-restructure.md`, restart 2026-12-27).
//!
//! [`extract`] reads one [`RenderScene`] descriptor and
//! derives the [`SceneFacts`] the eligibility judgement
//! reads, each refusing fact carrying the detail word its
//! log record spells: the offending mode, extent, count or
//! address, as the family defines. Facts accumulate whole:
//! extraction never stops at the first refusal, because a
//! scene refusing under three families carries all three
//! facts with their details. The verdict beside them is
//! the earliest refusing site in the proven renderer's
//! own order - scene gates in sequence, then each draw in
//! guest order through its gates, link, state, geometry,
//! textures and viewport - so a multi-draw scene names
//! its first refusing draw and a family firing at two
//! sites (blend at cull judgement and at the equation,
//! store windows captured and linked, resource limits at
//! the extent and at sampler counts) names the site it
//! actually fired at, where one family list cannot.
//!
//! The link stands inside extraction now: each effective
//! draw links through the shared shader crate under the
//! options the proven planner spells for its scene (the
//! guest attributes, the zero-bias units, the patched
//! program, the destination spelling the stated device
//! serves), memoised, so link, clip fixup, declared
//! sampler units, linked attribute locations, the
//! destination read and the replacement blend are decided
//! from the descriptor whole, not left open. A repeated
//! clip assignment is no refusal: the proven fixup wraps
//! the first assignment and the second stands as written,
//! and extraction and the shader judgement spell that
//! same arm. A declared sampler unit nothing binds is no
//! refusal either: it fetches the 1x1 zero texel.
//!
//! What a descriptor alone cannot decide is named, never
//! guessed, in [`ExtractedFacts::undecided`] with the
//! earliest site it could fire at: retained surfaces and
//! chain composition, a depth hand-off's retained store
//! where the caller does not state it, format features,
//! cache occupancy and memory budgets where the caller
//! does not state its device and resource state, a bound
//! texture's retained claim where the caller does not
//! state its retained colour ranges, a memory window's
//! overlap and packing, and device limits past the
//! Vulkan floors where the caller does not state the
//! device. Settings, device answers and caller state the
//! descriptor does not carry arrive in
//! [`ExtractionContext`], stated by the caller at the
//! extraction entry as the proven planner reads them,
//! never read from globals here. Where the caller states
//! them whole - the dual-run entry states the proven
//! device, its format answers, a fresh renderer's cache
//! occupancy and the single-scene start - the resource,
//! format-feature, destination and depth-format families
//! decide from the descriptor and those facts together.
//!
//! A draw assembling no whole primitive, or clipped away
//! whole, contributes nothing whatever its state: it
//! rasterises, samples and stores nothing, so no fact and
//! no undecided family is taken from it. Scene gates still
//! judge the scene around it, as the proven renderer does.

use vitars_platform::gpu::{
    DrawSpace, GxmDraw, GxpAttr, GxpRecompile, MAX_SURFACE_EXTENT, RegionClip, RenderScene,
    TexelSeam, float_color_format, raw64_color_format,
};
use vitars_platform::knobs::MsaaMode;

use super::eligibility::SceneFacts;
use super::guest::{PlanListPricing, overlay_crops, overlay_segments};
use super::guest_window::{FillSurface, judge_window_fill, window_meets};
use super::msaa::{Setting, StoredGrid, TargetGrid, sample_count};
use super::recorder::{GuestSeedBytes, GuestTextureCrop, byte_segments_cover, crops_cover};
use super::retained::{
    ANCHOR_SLACK, ColourKey, DepthKey, DepthSource, HeldDepth, MAX_INTERVALS, RowCoverScratch,
    SampleDescriptor, Seam, SeedNeed, descriptor_bytes, direct_exact, guest_bytes_per_pixel,
    overlay_covers_scratch, overlay_shape, resolve_depth, seed_need, self_window_may_convert,
    self_window_rect, surface_tight_intersects_descriptor,
};
use super::shader::sampler_counts_stand;
use super::state::{
    DepthFormat, DepthIntentFacts, colour_write_mask, depth_intent, depth_sample_store_stands,
    judge_blend_spellable, target_write_mask,
};
use super::texture::{
    Descriptor, RetainedSpelling, UploadFormat, convert_is_wide, depth_spelling, guest_span,
    retained_spelling, upload_format,
};
use crate::renderer::refusal::IneligibleReason;

/// What one format's optimal tiling carries on the
/// stated device, as plain values from the format query:
/// the features the proven planner's colour, depth,
/// destination and texture gates read, named one by one
/// so no Vulkan flag word crosses into the judgement.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FormatFacts {
    pub sampled: bool,
    pub colour_attachment: bool,
    pub colour_blend: bool,
    pub depth_stencil_attachment: bool,
    pub transfer_src: bool,
    pub transfer_dst: bool,
    pub filter_linear: bool,
    pub blit_src: bool,
    pub blit_dst: bool,
}

impl FormatFacts {
    /// Whether the format carries an uploaded sampled
    /// image, filtering linearly where the served ask
    /// still stands (a format that cannot filter
    /// downgrades the sampler, never the scene).
    fn usable(self, linear: bool) -> bool {
        self.sampled && self.transfer_dst && (!linear || self.filter_linear)
    }

    /// Whether a mip chain generates on the GPU in this
    /// format: blit both ways, filter linearly, and
    /// transfer both ways beside the blit, as the
    /// image carrying the chain stands created.
    fn generates_mips(self) -> bool {
        self.blit_src
            && self.blit_dst
            && self.filter_linear
            && self.transfer_src
            && self.transfer_dst
    }
}

/// One colour kind's device answers, in the kind order
/// [`ExtractionDevice::colour_formats`] spells: byte,
/// gamma byte, half float, raw64. Sample counts are
/// masks, bit `n` for `n` samples, per usage; `None` is
/// the image query refusing the usage whole, or the
/// caller not stating the answer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ColourFormatFacts {
    pub features: Option<FormatFacts>,
    pub attachment_counts: Option<u32>,
    pub sampled_counts: Option<u32>,
    /// Counts the destination in-place spelling
    /// creates at over a retained or resolved picture,
    /// as a mask: the retained image's exact uses at
    /// one sample, the transient attachment's at two
    /// and four, input attachment beside each whole.
    pub dest_input_counts: Option<u32>,
    /// Counts the in-place spelling creates at over a
    /// raw stored grid, as a mask: the pending
    /// attachment's exact uses, input beside them.
    pub dest_input_raw_counts: Option<u32>,
    /// Whether the retained colour image creates
    /// whole at one sample with every use it always
    /// carries: colour attachment, sampled and
    /// transfer both ways together, mutable where
    /// its creation spells it.
    pub retained_offered: Option<bool>,
}

/// One depth candidate's device answers, in the
/// candidate order [`ExtractionDevice::depth_formats`]
/// spells: D32S8, D24S8, D32, D16.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DepthFormatFacts {
    pub features: Option<FormatFacts>,
    pub attachment_counts: Option<u32>,
    /// Counts the format transfers both ways at, the
    /// hand-off copy's ask.
    pub transfer_counts: Option<u32>,
}

/// What one upload format's image answer carries for one
/// usage spelling: the extent, levels and layers an
/// image of it may take.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UploadImageLimits {
    pub max_width: u32,
    pub max_height: u32,
    pub max_levels: u32,
    pub max_layers: u32,
}

/// One upload format's device answers, in the
/// [`UploadFormat`] declaration order. The image limits
/// stand per spelling the texture gate asks: sampled
/// and transfer-destination, cube-compatible or not,
/// each again with transfer-source beside them where
/// a generated chain reads the image back, and the
/// conversion destination attaching where it samples
/// and transferring both ways beside a chain.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UploadFormatFacts {
    pub features: Option<FormatFacts>,
    pub image_limits: Option<UploadImageLimits>,
    pub cube_image_limits: Option<UploadImageLimits>,
    pub generating_image_limits: Option<UploadImageLimits>,
    pub generating_cube_image_limits: Option<UploadImageLimits>,
    pub convert_image_limits: Option<UploadImageLimits>,
}

/// The cache occupancy the caller's renderer stands at
/// when the scene plans, against the hard caps creation
/// refuses past: pipelines, samplers and depth
/// conversions. A scene whose new entries cannot reach
/// a cap decides the cache bound whole; near a cap a
/// hit or miss is the cache's own answer and the bound
/// stands undecided, never a guessed refusal.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ResourceState {
    pub pipeline_cache: usize,
    pub sampler_cache: usize,
    pub depth_converts: usize,
}

/// The device answers extraction reads, as plain values
/// the caller states from its limit and feature queries,
/// matching the answers the proven planner reads at its
/// gates. A limit past the Vulkan floor refuses only
/// where the stated device carries it; unstated,
/// extraction judges against the floors every Vulkan
/// device meets and leaves a shape past a floor
/// undecided rather than refusing it on a guess.
/// Feature answers are `None` where the caller does not
/// state them, and the family they gate stands
/// undecided beside the facts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExtractionDevice {
    /// The narrowest of image, framebuffer and viewport
    /// width the device carries.
    pub max_target_width: u32,
    pub max_target_height: u32,
    pub max_image_dimension_2d: u32,
    pub max_image_dimension_cube: u32,
    pub max_image_array_layers: u32,
    pub max_bound_descriptor_sets: u32,
    pub max_vertex_input_attributes: u32,
    pub max_vertex_input_binding_stride: u32,
    pub max_vertex_input_attribute_offset: u32,
    pub max_draw_indexed_index_value: u32,
    pub max_per_stage_samplers: u32,
    pub max_per_stage_sampled_images: u32,
    pub max_set_samplers: u32,
    pub max_set_sampled_images: u32,
    pub max_per_stage_uniform_buffers: u32,
    pub max_set_uniform_buffers: u32,
    pub max_uniform_buffer_range: u32,
    pub max_storage_buffer_range: u32,
    pub max_per_stage_storage_buffers: u32,
    pub max_set_storage_buffers: u32,
    pub max_per_stage_input_attachments: u32,
    pub max_set_input_attachments: u32,
    /// The viewport rectangle the device spells whole:
    /// its dimensions and bounds range, far edge
    /// included, as `transform` judges it.
    pub viewport_limits: super::transform::ViewportLimits,
    /// Framebuffer sample counts as a mask, bit `n` for
    /// `n` samples, per attachment kind.
    pub framebuffer_colour_counts: u32,
    pub framebuffer_depth_counts: u32,
    pub framebuffer_stencil_counts: u32,
    pub shader_float16: Option<bool>,
    pub dual_source_blend: Option<bool>,
    pub sample_rate_shading: Option<bool>,
    /// Colour format answers by kind: byte, gamma byte,
    /// half float, raw64.
    pub colour_formats: [ColourFormatFacts; 4],
    /// Depth candidate answers: D32S8, D24S8, D32, D16.
    pub depth_formats: [DepthFormatFacts; 4],
    /// Upload format answers in [`UploadFormat`] order.
    pub upload_formats: [UploadFormatFacts; 5],
}

impl ExtractionDevice {
    /// The Vulkan floors: every device meets these, so a
    /// shape inside them is decided and a shape past one
    /// is undecided until the caller states its device.
    /// Format features have no floor extraction may
    /// assume for the kinds it names, so they stand
    /// unstated here.
    pub const FLOORS: Self = Self {
        max_target_width: 4096,
        max_target_height: 4096,
        max_image_dimension_2d: 4096,
        max_image_dimension_cube: 4096,
        max_image_array_layers: 256,
        max_bound_descriptor_sets: 4,
        max_vertex_input_attributes: 16,
        max_vertex_input_binding_stride: 2048,
        max_vertex_input_attribute_offset: 2047,
        max_draw_indexed_index_value: (1 << 24) - 1,
        max_per_stage_samplers: 16,
        max_per_stage_sampled_images: 16,
        max_set_samplers: 32,
        max_set_sampled_images: 32,
        max_per_stage_uniform_buffers: 12,
        max_set_uniform_buffers: 12,
        max_uniform_buffer_range: 16384,
        max_storage_buffer_range: 1 << 27,
        max_per_stage_storage_buffers: 4,
        max_set_storage_buffers: 4,
        max_per_stage_input_attachments: 4,
        max_set_input_attachments: 4,
        viewport_limits: super::transform::ViewportLimits::FLOOR,
        framebuffer_colour_counts: 1 << 1,
        framebuffer_depth_counts: 1 << 1,
        framebuffer_stencil_counts: 1 << 1,
        shader_float16: None,
        dual_source_blend: None,
        sample_rate_shading: None,
        colour_formats: [ColourFormatFacts {
            features: None,
            attachment_counts: None,
            sampled_counts: None,
            dest_input_counts: None,
            dest_input_raw_counts: None,
            retained_offered: None,
        }; 4],
        depth_formats: [DepthFormatFacts {
            features: None,
            attachment_counts: None,
            transfer_counts: None,
        }; 4],
        upload_formats: [UploadFormatFacts {
            features: None,
            image_limits: None,
            cube_image_limits: None,
            generating_image_limits: None,
            generating_cube_image_limits: None,
            convert_image_limits: None,
        }; 5],
    };
}

/// The colour kind index one guest format and gamma ask
/// spell, in [`ExtractionDevice::colour_formats`] order,
/// with the Vulkan format name the proven detail words
/// spell.
fn colour_kind(format: u32, gamma: bool) -> (usize, &'static str) {
    if raw64_color_format(format) {
        (3, "R32G32_UINT")
    } else if float_color_format(format) {
        (2, "R16G16B16A16_SFLOAT")
    } else if gamma {
        (1, "R8G8B8A8_SRGB")
    } else {
        (0, "R8G8B8A8_UNORM")
    }
}

/// The depth candidate names in
/// [`ExtractionDevice::depth_formats`] order, as the
/// proven detail words spell them.
const DEPTH_FORMAT_NAMES: [&str; 4] = [
    "D32_SFLOAT_S8_UINT",
    "D24_UNORM_S8_UINT",
    "D32_SFLOAT",
    "D16_UNORM",
];

/// The upload format index and Vulkan name, in
/// [`ExtractionDevice::upload_formats`] order.
fn upload_index(format: UploadFormat) -> (usize, &'static str) {
    match format {
        UploadFormat::Rgba8Unorm => (0, "R8G8B8A8_UNORM"),
        UploadFormat::Rgba8Srgb => (1, "R8G8B8A8_SRGB"),
        UploadFormat::Rgba16Float => (2, "R16G16B16A16_SFLOAT"),
        UploadFormat::Rg32Float => (3, "R32G32_SFLOAT"),
        UploadFormat::Rg16Float => (4, "R16G16_SFLOAT"),
    }
}

/// One colour surface an earlier pass or chain left in
/// the guest byte space, at its stored extent, as the
/// caller states it at the extraction entry: the seed,
/// window-fill and retained-claim judgements read these
/// whole. `standing` is false where a later store
/// superseded the surface: its bytes still claim a
/// descriptor no standing surface answers, and a window
/// over it fills from nothing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EarlierColourSurface {
    pub addr: u32,
    pub width: u32,
    pub height: u32,
    pub stride_px: u32,
    pub format: u32,
    pub gamma: bool,
    pub standing: bool,
    /// An earlier pass in this chain wrote it, so it
    /// answers a descriptor whatever guest memory
    /// holds; a surface only an earlier chain stored
    /// answers where the guest bytes stand unwritten.
    pub chain_written: bool,
    /// A chain wrote it, so its bytes claim an
    /// unwritten descriptor no substitution serves; a
    /// surface a single scene wrote claims nothing, as
    /// the proven store holds chain surfaces alone.
    pub claims: bool,
}

/// One earlier pass's depth and stencil planes, as the
/// caller states them at the extraction entry: the
/// guest ranges a window or descriptor claim prices,
/// and the writer behind them - depth, stencil and
/// colour addresses, raster extent and stored-grid
/// scale - so a chain-window refusal spells the full
/// plane-writer detail the proven chain logs past its
/// class and claim counts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EarlierDepthPlane {
    pub ranges: [(u32, u64); 2],
    pub depth_addr: u32,
    pub stencil_addr: u32,
    pub colour_addr: u32,
    pub width: u32,
    pub height: u32,
    pub scale_x: u32,
    pub scale_y: u32,
}

impl EarlierColourSurface {
    fn key(self) -> ColourKey {
        ColourKey {
            addr: self.addr,
            width: self.width,
            height: self.height,
            stride_px: self.stride_px,
            format: self.format,
            gamma: self.gamma,
        }
    }

    fn bytes(self) -> u64 {
        self.key().bytes()
    }
}

/// One depth surface the caller's retained store holds,
/// as plain values: the hand-off resolution reads the
/// key whole, pending (staged earlier in this chain)
/// before committed, exactly as the retained judgement
/// resolves it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RetainedDepthSurface {
    pub addr: u32,
    pub width: u32,
    pub height: u32,
    pub format_word: u32,
    pub samples: u32,
    pub stencil_addr: u32,
    pub pending: bool,
}

/// The retained store standing before a chain, as the
/// caller states it whole at the extraction entry:
/// colour surfaces standing, plane writers, and the
/// retained depth store a load resolves against. A
/// shadow judge beside the proven renderer declares
/// the proven store it snapshots before submission,
/// so a window or bound texture meeting only a
/// pre-chain surface, and a depth load only that
/// store answers, decide instead of standing
/// undecided behind the chain's earlier passes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PreChainStore {
    pub earlier_colour: Vec<EarlierColourSurface>,
    pub earlier_depth_planes: Vec<EarlierDepthPlane>,
    pub retained_depth: Vec<RetainedDepthSurface>,
}

/// What one pass contributes to its chain, as the chain
/// judgement spells it: it draws, records its start
/// alone where a later pass reads its surface, skips
/// exact where nothing reads what it would have
/// written, or refuses the chain whole under the chain
/// shape family with the class named.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PassDisposition {
    Draw,
    Clear,
    Skip,
    Refuse(&'static str),
}

impl PassDisposition {
    /// Whether the pass records into the chain.
    pub fn records(self) -> bool {
        matches!(self, Self::Draw | Self::Clear)
    }
}

/// A depth hand-off as the caller's retained store and
/// device resolved it: which arms stand, whether the
/// load's retained surface mismatches this pass, and
/// whether the chosen depth format transfers whole and
/// per-sample where the caller knows. Unstated, a named
/// hand-off stands undecided beside the facts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DepthHandoffFacts {
    pub store: bool,
    pub load_served: bool,
    pub sample_store: bool,
    pub load_mismatch: bool,
    pub load_addr: u32,
    pub load_width: u32,
    pub load_height: u32,
    pub samples: u32,
    pub transfer_ok: Option<bool>,
    pub msaa_transfer_ok: Option<bool>,
}

/// Settings and caller state the descriptor does not carry,
/// stated explicitly so extraction is a pure function of
/// its inputs and a test spells the exact run it judges.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExtractionContext<'a> {
    /// The anti-aliasing setting deciding the sample count
    /// a guest multisample mode rasterises at.
    pub msaa_mode: MsaaMode,
    /// A diagnostic knob stands that would change the
    /// fallback picture, so a drawing scene stays there.
    pub diagnostic_knob: bool,
    /// This scene judges alone, as the single-scene entry
    /// judges it, so chain composition refuses nothing.
    /// Inside a chain the shape judgement runs first and
    /// extraction leaves it undecided.
    pub single_scene: bool,
    /// Whether the depth format chosen for this scene
    /// carries a stencil plane, where the caller knows the
    /// device's choice. `None` leaves a non-default stencil
    /// state undecided; a default one needs no attachment
    /// either way.
    pub depth_has_stencil: Option<bool>,
    /// The device's limits and features, where the caller
    /// holds one. `None` judges against the Vulkan floors.
    pub device: Option<ExtractionDevice>,
    /// The depth hand-off resolved against the caller's
    /// retained store, where it holds one.
    pub depth_handoff: Option<DepthHandoffFacts>,
    /// The retained colour ranges standing in the
    /// caller's store, where it holds one and no
    /// substitution serves the scene: an unwritten
    /// bound texture meeting one refuses whole, priced
    /// at its guest span whole. Unstated, the claim
    /// stands undecided beside the facts.
    pub retained_colour: Option<&'a [(u32, u64)]>,
    /// Whether the pass starts loading a retained colour
    /// picture, as the chain composition resolved it:
    /// the seeding copy asks the colour format to take
    /// a transfer, sampled at a multisample count.
    /// Unstated, that requirement stands undecided where
    /// the format cannot meet it.
    pub colour_loads: Option<bool>,
    /// Whether a self window converts out of the colour
    /// attachment in this scene, as the chain judgement
    /// resolved it: the attachment format must sample.
    pub self_window_possible: Option<bool>,
    /// Whether a later pass samples this pass's depth
    /// surface, so it is retained for the sample: a
    /// stencil need in the depth format choice, and a
    /// hand-off arm beside the guest's own.
    pub retain_depth_sample: Option<bool>,
    /// Whether depth hand-off stands enabled at all, the
    /// knob the proven planner reads beside the guest's
    /// hand-off bits.
    pub zls_on: Option<bool>,
    /// Whether destination reads may take the input
    /// attachment in place, the opt-out knob's answer;
    /// denied, the copy spelling's format features
    /// decide the destination family whole.
    pub dest_input_enabled: Option<bool>,
    /// The cache occupancy the scene plans against,
    /// where the caller holds the renderer whose caches
    /// they are. Unstated, the cache bound stands
    /// undecided beside the priced memory bound.
    pub resources: Option<ResourceState>,
    /// Whether the pass retains its colour surface for a
    /// later pass: a raw multisample surface then
    /// expands per sample through its format.
    pub retain_colour: Option<bool>,
    /// Whether the guest's own mip levels upload as
    /// written where the snapshot held them, and whether
    /// generated chains stand at all: the level count a
    /// bound texture's image must carry.
    pub guest_mip_levels: Option<bool>,
    pub generated_mips: Option<bool>,
    /// Every earlier colour surface standing or
    /// superseded in the guest byte space, in record
    /// order, where the caller holds the store: a memory
    /// window meeting one fills, refuses or draws stale
    /// as the proven chain judges it, and an unwritten
    /// bound texture meeting one claims it whole.
    /// Unstated, both stand undecided where they could
    /// meet a surface.
    pub earlier_colour: Option<&'a [EarlierColourSurface]>,
    /// The colour surfaces earlier passes in this chain
    /// wrote, in record order: the overlay a composing
    /// pass seeds from. A required seed no spelling
    /// serves exact refuses under the chain shape.
    /// Unstated inside a chain, the seed stands
    /// undecided beside the composition.
    pub chain_colour: Option<&'a [EarlierColourSurface]>,
    /// The guest ranges earlier depth and stencil planes
    /// occupy, priced as their storing scenes priced
    /// them: a memory window meeting one refuses whole,
    /// no colour copy spelling those bytes.
    pub earlier_depth_ranges: Option<&'a [(u32, u64)]>,
    /// The earlier plane writers whole, where the
    /// caller holds them: a chain-window refusal
    /// spells each claiming plane's writer in its
    /// detail word, as the proven chain logs it.
    /// Unstated, the ranges alone spell the claim and
    /// the writer stands named unstated.
    pub earlier_depth_planes: Option<&'a [EarlierDepthPlane]>,
    /// Whether self-window sampling stands on, the
    /// knob the proven planner reads beside the exact
    /// window spelling: denied, a descriptor naming
    /// its own target refuses whole however exact the
    /// window; unstated, that arm stands undecided.
    pub self_window_on: Option<bool>,
    /// The retained depth store whole, where the caller
    /// holds it: the hand-off arms and load mismatch
    /// derive from it beside the guest bits, instead of
    /// the caller resolving them first.
    pub retained_depth: Option<&'a [RetainedDepthSurface]>,
    /// This pass's chain disposition, where the caller
    /// judged the whole chain: a refusing disposition
    /// is the chain-shape fact, a drawing, clearing or
    /// skipping one decides the family absent for this
    /// pass. Unstated inside a chain, chain shape
    /// stands undecided.
    pub disposition: Option<PassDisposition>,
    /// Whether the earlier-surface and retained-store
    /// lists above state the caller's whole store, so
    /// meeting nothing in them decides absence. A known
    /// subset (the earlier passes of a chain whose
    /// retained start stands unstated) still proves the
    /// facts it names, and absence stands undecided.
    pub store_complete: bool,
}

impl ExtractionContext<'_> {
    fn device(&self) -> ExtractionDevice {
        self.device.unwrap_or(ExtractionDevice::FLOORS)
    }

    /// Whether a limit is the stated device's own, so
    /// passing it refuses, or only the floor's, so
    /// passing it stands undecided.
    fn stated(&self) -> bool {
        self.device.is_some()
    }
}

/// The families extraction could not decide from the
/// descriptor and context, as a set over the refusal
/// contract, each with the earliest site rank it could
/// fire at in this scene. A family with a positive fact
/// is decided and never stands here; a family absent from
/// both the facts and this set is decided not to refuse.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UndecidedFacts {
    bits: u32,
    ranks: [Option<u32>; IneligibleReason::ALL.len()],
}

impl UndecidedFacts {
    fn mark(&mut self, rank: u32, reason: IneligibleReason) {
        self.bits |= 1 << reason.index();
        let slot = &mut self.ranks[reason.index()];
        *slot = Some(slot.map_or(rank, |held| held.min(rank)));
    }

    fn clear(&mut self, reason: IneligibleReason) {
        self.bits &= !(1 << reason.index());
        self.ranks[reason.index()] = None;
    }

    pub fn contains(&self, reason: IneligibleReason) -> bool {
        self.bits & (1 << reason.index()) != 0
    }

    pub fn is_empty(&self) -> bool {
        self.bits == 0
    }

    pub fn count(&self) -> usize {
        self.bits.count_ones() as usize
    }

    /// The earliest site this family could fire at in
    /// the scene, where it stands undecided.
    pub fn rank_of(&self, reason: IneligibleReason) -> Option<u32> {
        self.ranks[reason.index()]
    }

    /// Every family either set leaves undecided: a chain
    /// is settled only where every scene settles it.
    pub fn union(self, other: Self) -> Self {
        let mut out = self;
        for reason in IneligibleReason::ALL {
            if let Some(rank) = other.rank_of(reason) {
                out.mark(rank, reason);
            }
        }
        out
    }

    /// This set with one family decided: a positive fact
    /// for it anywhere in the chain settles it whole.
    pub fn without(mut self, reason: IneligibleReason) -> Self {
        self.clear(reason);
        self
    }

    /// The undecided families, in refusal-contract order.
    pub fn families(&self) -> impl Iterator<Item = IneligibleReason> + '_ {
        IneligibleReason::ALL
            .into_iter()
            .filter(|reason| self.contains(*reason))
    }
}

/// The earliest refusing site extraction proved: its
/// family, the detail word's value, the word itself as
/// the log spells it, and the site rank that ordered it
/// ahead of every later fact.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExtractedRefusal {
    pub reason: IneligibleReason,
    pub detail: u64,
    pub word: String,
    pub rank: u32,
}

/// One scene's extracted facts, the families extraction
/// left undecided, and the earliest refusing site judged
/// whole: the facts alone never prove eligibility while
/// a family stands undecided ahead of the verdict.
#[derive(Clone, Debug, Default)]
pub struct ExtractedFacts {
    pub facts: SceneFacts,
    pub undecided: UndecidedFacts,
    pub verdict: Option<ExtractedRefusal>,
    /// The detail word of the first site proving each
    /// family, in the order extraction proved them.
    pub detail_words: Vec<(IneligibleReason, String)>,
    /// Linked-program judgements extraction stood whole
    /// and the asks a standing judgement answered: the
    /// resource pricing and the draw facts share one
    /// judgement a draw, never link it twice.
    pub link_judgements: u64,
    pub link_shared: u64,
    /// Destination answers extraction stood whole and
    /// the asks a standing answer answered: the resource
    /// pricing, the draw facts and the link share one
    /// answer a draw, never ask the memo twice.
    pub dest_answers: u64,
    pub dest_shared: u64,
    /// Guest-attribute spelling allocations extraction
    /// stands, the payload bytes they hold whole, and
    /// the asks a standing spelling answered: the list
    /// is a pure function of the draw's shared attribute
    /// list, so spellings grow with distinct attribute
    /// lists, never with draws or the sites asking.
    pub guest_attr_allocs: u64,
    pub guest_attr_bytes: u64,
    pub guest_attr_shared: u64,
    /// The linked-program judgement each scene draw
    /// stands under, by scene draw index, where
    /// extraction asked it: planning asks the same
    /// judgement whole where its own link spelling
    /// matches, instead of linking through the memo
    /// and scanning the linked words again. A draw
    /// extraction never asked about stands `None`.
    pub linked: Vec<Option<LinkedJudgement>>,
    /// The destination answer each scene draw stands
    /// under, by scene draw index, where extraction
    /// asked it: planning's reader scan, clip feed and
    /// draw plan answer from it whole where its
    /// emission epoch still stands, instead of asking a
    /// second memo of their own. A draw extraction
    /// never asked about stands `None`.
    pub dest: Vec<Option<DestAnswer>>,
    /// Overlay list allocations extraction stands, the
    /// allocated capacity bytes they hold whole, and
    /// the asks a standing overlay answered: the
    /// extraction judgement's crops and byte groups
    /// are the lists planning spells beside them, so
    /// one standing overlay serves both sites instead
    /// of each rebuilding it whole.
    pub overlay_allocs: u64,
    pub overlay_bytes: u64,
    pub overlay_shared: u64,
    /// Overlay lists a standing shell answered whole
    /// in extraction's fill, no allocation beside it.
    pub overlay_reused: u64,
    /// Row and cover temporary allocations extraction
    /// stands, the allocated capacity bytes they hold
    /// whole, and the takes the standing covered shell
    /// answered: the row sets generate where walked,
    /// so only that shell and a cover fallback past
    /// its standing spelling allocate beside them.
    pub row_cover_allocs: u64,
    pub row_cover_bytes: u64,
    pub row_cover_reused: u64,
    /// Extraction list allocations extraction stands,
    /// the allocated capacity bytes they hold whole,
    /// and the takes a standing shell answered: the
    /// linked judgement and destination answer lists
    /// below stand in shells planning returns where
    /// it spent them, sharing the scene lists' pools
    /// beside them, instead of gathering a heap list
    /// a pass afresh.
    pub extraction_list_allocs: u64,
    pub extraction_list_bytes: u64,
    pub extraction_list_reused: u64,
    /// The overlay judgements extraction stood whole,
    /// by descriptor and meeting identity: planning
    /// takes the standing crops or byte groups whole
    /// where its own descriptor and meeting match,
    /// instead of rebuilding the lists extraction
    /// already spelled beside them.
    pub(crate) overlays: Vec<OverlayJudgement>,
    /// The empty shells extraction was lent and did
    /// not spend, returned to the caller's pools
    /// whole beside the judgements.
    pub(crate) extraction_shells: ExtractionShells,
}

/// One bound texture's overlay judged whole in
/// extraction: the descriptor spelling and meeting
/// surfaces the lists stand over, and the crops or
/// byte groups spelled for them, a refused spelling
/// standing `None` whole as planning judges it. The
/// lists are a pure function of this identity, so a
/// later binding or planning ask naming it answers
/// from the standing lists instead of walking the
/// rows and surfaces again, as the reference shape
/// holds its surface state in its cache instead of
/// gathering it afresh.
#[derive(Clone, Debug)]
pub(crate) struct OverlayJudgement {
    addr: u32,
    width: u32,
    height: u32,
    row_bytes: u32,
    raw_width: u32,
    desc_bpp: usize,
    meeting: Vec<ColourKey>,
    pub(crate) crops: Option<Vec<GuestTextureCrop>>,
    pub(crate) byte_groups: Option<Vec<GuestSeedBytes>>,
    /// The bindings extraction asked this judgement
    /// whole: planning shares the standing lists
    /// into a pooled shell beside each binding but
    /// the last it expects and takes them whole at
    /// that one, so a repeated planning binding
    /// walks no rows past the first take and a lone
    /// binding still takes the lists with no copy
    /// beside it. Planning asking past the count
    /// spells its own whole, as a descriptor
    /// extraction never judged spells.
    pub(crate) asks: u32,
}

impl OverlayJudgement {
    /// Whether this standing overlay spells the
    /// descriptor and meeting set an asker names
    /// whole, arm for arm.
    pub(crate) fn matches(
        &self,
        addr: u32,
        width: u32,
        height: u32,
        row_bytes: u32,
        raw_width: u32,
        desc_bpp: usize,
        meeting: &[ColourKey],
    ) -> bool {
        self.addr == addr
            && self.width == width
            && self.height == height
            && self.row_bytes == row_bytes
            && self.raw_width == raw_width
            && self.desc_bpp == desc_bpp
            && self.meeting == meeting
    }
}

/// Empty list shells lent to extraction whole: the
/// overlay crop, byte-group and segment shells and
/// the covered-interval shell beside them, and the
/// linked judgement and destination answer shells
/// planning returned where it spent them, held for
/// a later extraction of the same shape instead of
/// every extraction growing its lists from empty
/// and dropping them with the judgement. A refused
/// spelling returns its grown shell here for the
/// next attempt, its capacity standing whole.
#[derive(Clone, Debug, Default)]
pub(crate) struct ExtractionShells {
    pub(crate) crops: Vec<Vec<GuestTextureCrop>>,
    pub(crate) groups: Vec<Vec<GuestSeedBytes>>,
    pub(crate) segments: Vec<Vec<(usize, usize, usize)>>,
    pub(crate) row_cover: RowCoverScratch,
    pub(crate) linked: Vec<Vec<Option<LinkedJudgement>>>,
    pub(crate) dest: Vec<Vec<Option<DestAnswer>>>,
}

impl ExtractionShells {
    /// The widest standing crop shell whole, as the
    /// plan pools beside it spell: a refused crop
    /// attempt's grown shell answers its next
    /// attempt instead of standing under the small
    /// shells a window returned beside it.
    fn take_crop(&mut self) -> Vec<GuestTextureCrop> {
        let Some(at) = self
            .crops
            .iter()
            .enumerate()
            .max_by_key(|(_, shell)| shell.capacity())
            .map(|(at, _)| at)
        else {
            return Vec::new();
        };
        self.crops.swap_remove(at)
    }

    /// The widest standing byte-group shell whole,
    /// as [`Self::take_crop`] spells.
    fn take_group(&mut self) -> Vec<GuestSeedBytes> {
        let Some(at) = self
            .groups
            .iter()
            .enumerate()
            .max_by_key(|(_, shell)| shell.capacity())
            .map(|(at, _)| at)
        else {
            return Vec::new();
        };
        self.groups.swap_remove(at)
    }
}

/// One draw's destination answer judged whole: whether
/// its fragment reads the destination colour and
/// whether the dual-source lowering fires on this
/// draw's own gate data, under the emission epoch the
/// blob's answers decoded under. Both answers decode
/// the whole fragment program behind the shared memo,
/// and every asker - the resource pricing, the draw
/// facts, the link, planning's reader scan, clip feed
/// and draw plan - reads this one standing answer
/// instead of asking a memo of its own per site.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DestAnswer {
    epoch: u64,
    pub(crate) reads_dest: bool,
    pub(crate) dual_asked: bool,
}

impl DestAnswer {
    /// The reads-destination answer where the emission
    /// arms it decoded under still stand: an arm flip
    /// since extraction judges its own answer beside
    /// it rather than planning under a spelling the
    /// link no longer spells, so pixels and refusals
    /// stand exact either way.
    pub(crate) fn standing_reads_dest(&self) -> Option<bool> {
        (self.epoch == vitars_shader::emission_epoch()).then_some(self.reads_dest)
    }

    /// The dual-source answer under the same standing
    /// epoch judgement as [`Self::standing_reads_dest`].
    pub(crate) fn standing_dual_asked(&self) -> Option<bool> {
        (self.epoch == vitars_shader::emission_epoch()).then_some(self.dual_asked)
    }
}

/// The facts beside the judgement cache: two
/// extractions of one descriptor stand equal on their
/// facts, verdict and words whole, whatever linked
/// programs the cache beside them holds.
impl PartialEq for ExtractedFacts {
    fn eq(&self, other: &Self) -> bool {
        self.facts == other.facts
            && self.undecided == other.undecided
            && self.verdict == other.verdict
            && self.detail_words == other.detail_words
    }
}

impl Eq for ExtractedFacts {}

/// One draw's linked program judged whole: the link
/// options it stands under, the emission epoch those
/// arms spelled, the linked program or the link's
/// refusal, and the linked words' scans every asker
/// reads - the f16 enable, the fragment-elision
/// blockers and the clip assignment's spelling - taken
/// once where the judgement stands, never per asker.
#[derive(Clone, Debug)]
pub struct LinkedJudgement {
    options: vitars_shader::LinkOptions,
    epoch: u64,
    result: Result<std::sync::Arc<vitars_shader::LinkedProgram>, vitars_shader::LinkError>,
    f16: bool,
    elision_blocked: bool,
    clip_wrapped: bool,
    clip_assignments: usize,
}

impl LinkedJudgement {
    fn of(
        options: vitars_shader::LinkOptions,
        epoch: u64,
        result: Result<std::sync::Arc<vitars_shader::LinkedProgram>, vitars_shader::LinkError>,
    ) -> Self {
        let (f16, elision_blocked, clip_wrapped, clip_assignments) = match &result {
            Ok(linked) => linked_scans(linked),
            Err(_) => (false, false, false, 0),
        };
        Self {
            options,
            epoch,
            result,
            f16,
            elision_blocked,
            clip_wrapped,
            clip_assignments,
        }
    }

    /// Whether this judgement answers a link spelled
    /// `options` whole: the same emission arms standing
    /// and every option equal, the patched-against
    /// program by allocation identity beside them - a
    /// spelling that differs in any arm (a depth-only
    /// pass masking its colour whole, an alpha target
    /// writing no stored channel) judges its own link
    /// rather than answering from another spelling's
    /// program, so pixels and refusals stand exact.
    pub(crate) fn matches(&self, options: &vitars_shader::LinkOptions) -> bool {
        let held = &self.options;
        self.epoch == vitars_shader::emission_epoch()
            && held.dual_source == options.dual_source
            && held.raw_units == options.raw_units
            && held.raw64_output == options.raw64_output
            && held.dest_multisampled == options.dest_multisampled
            && (std::sync::Arc::ptr_eq(&held.guest_attrs, &options.guest_attrs)
                || held.guest_attrs == options.guest_attrs)
            && held.colour_output_masked_off == options.colour_output_masked_off
            && held.alpha_to_red == options.alpha_to_red
            && held.zero_bias_units == options.zero_bias_units
            && match (&held.patched_against, &options.patched_against) {
                (None, None) => true,
                (Some(held), Some(asked)) => std::sync::Arc::ptr_eq(held, asked),
                _ => false,
            }
    }

    /// The guest-attribute spelling this judgement
    /// stands under, where it spells `gxp`'s attributes
    /// whole in declared order: planning answers from
    /// the standing spelling instead of collecting the
    /// list again to compare it, and a judgement stood
    /// over another layout answers nothing here, so the
    /// plan spells its own draw's list beside it and
    /// pixels and refusals stand exact either way.
    pub(crate) fn guest_attrs_for(
        &self,
        gxp: &GxpRecompile,
    ) -> Option<std::sync::Arc<[(u32, u8, u8)]>> {
        let held = &self.options.guest_attrs;
        (held.len() == gxp.attributes.len()
            && held.iter().zip(gxp.attributes.iter()).all(
                |(&(lane, format, components), attr)| {
                    lane == u32::from(attr.reg_index)
                        && format == attr.gxm_format
                        && components == attr.components
                },
            ))
        .then(|| held.clone())
    }

    pub(crate) fn linked(&self) -> Option<&std::sync::Arc<vitars_shader::LinkedProgram>> {
        self.result.as_ref().ok()
    }

    pub(crate) fn error(&self) -> Option<&vitars_shader::LinkError> {
        self.result.as_ref().err()
    }

    /// Whether the fragment stage elides whole: no
    /// colour attachment or no written channel, and no
    /// discard, depth write or store in the linked
    /// words beside it.
    pub(crate) fn fragment_elided(&self, depth_only: bool, written: u32) -> bool {
        (depth_only || written == 0) && !self.elision_blocked
    }
}

/// One linked program's word scans, taken once: the
/// f16 enable, the fragment-elision blockers and the
/// clip assignment's spelling are pure functions of
/// the linked words, and the link memo hands every
/// draw over one program the same allocation whole,
/// so extraction judging a draw a frame rescanned
/// the whole shader text up to six times a draw
/// where one scan a program answers every draw. The
/// memo holds the program weakly, so a pointer
/// answer stands only while that allocation lives,
/// and clears whole at its cap rather than growing
/// with every program a run meets, as the
/// destination and window memos beside it do.
struct LinkedScans {
    linked: std::sync::Weak<vitars_shader::LinkedProgram>,
    scans: (bool, bool, bool, usize),
}

const LINKED_SCANS_CAP: usize = 256;

static LINKED_SCANS: std::sync::Mutex<Option<std::collections::HashMap<usize, LinkedScans>>> =
    std::sync::Mutex::new(None);

fn linked_scans(linked: &std::sync::Arc<vitars_shader::LinkedProgram>) -> (bool, bool, bool, usize) {
    let key = std::sync::Arc::as_ptr(linked) as usize;
    {
        let held = LINKED_SCANS.lock().unwrap_or_else(|why| why.into_inner());
        if let Some(entry) = held.as_ref().and_then(|held| held.get(&key)).filter(|entry| {
            entry
                .linked
                .upgrade()
                .is_some_and(|held| std::sync::Arc::ptr_eq(&held, linked))
        }) {
            return entry.scans;
        }
    }
    let clip_wrapped = linked.wgsl.contains("\n  out.position = ");
    let scans = (
        linked.wgsl.contains("enable f16"),
        linked.wgsl.contains("discard")
            || linked.wgsl.contains("frag_depth")
            || linked.wgsl.contains("gxp_store_word")
            || linked.wgsl.contains("gxp_fst"),
        clip_wrapped,
        if clip_wrapped {
            0
        } else {
            linked.wgsl.matches("out.position =").count()
        },
    );
    let mut held = LINKED_SCANS.lock().unwrap_or_else(|why| why.into_inner());
    let held = held.get_or_insert_with(Default::default);
    if held.len() >= LINKED_SCANS_CAP {
        held.clear();
    }
    held.insert(
        key,
        LinkedScans {
            linked: std::sync::Arc::downgrade(linked),
            scans,
        },
    );
    scans
}

/// One draw linked through the memo and judged whole
/// under `options`, the scans beside it taken once.
pub(crate) fn linked_judgement(
    vprog: &std::sync::Arc<[u8]>,
    fprog: &std::sync::Arc<[u8]>,
    options: vitars_shader::LinkOptions,
) -> LinkedJudgement {
    let epoch = vitars_shader::emission_epoch();
    let result = vitars_shader::link_programs_memo_arc(vprog, fprog, options.clone());
    LinkedJudgement::of(options, epoch, result)
}

impl ExtractedFacts {
    /// The refusing family at the earliest proved site.
    pub fn reason(&self) -> Option<IneligibleReason> {
        self.verdict.as_ref().map(|refusal| refusal.reason)
    }

    /// The detail word the first site proving `reason`
    /// spells, where extraction proved it.
    pub fn detail_word(&self, reason: IneligibleReason) -> Option<&str> {
        self.detail_words
            .iter()
            .find(|(family, _)| *family == reason)
            .map(|(_, word)| word.as_str())
    }

    fn fact(&mut self, rank: u32, reason: IneligibleReason, detail: u64, word: String) {
        if self.facts.fact(reason).is_none() {
            self.facts.set(reason, detail);
            self.detail_words.push((reason, word.clone()));
        }
        let earlier = self.verdict.as_ref().is_none_or(|held| rank < held.rank);
        if earlier {
            self.verdict = Some(ExtractedRefusal {
                reason,
                detail,
                word,
                rank,
            });
        }
    }

    fn undecided_at(&mut self, rank: u32, reason: IneligibleReason) {
        self.undecided.mark(rank, reason);
    }

    /// A limit past its bound: the fact where the caller
    /// stated its device, undecided where only the floor
    /// stands and a real device may carry the shape.
    fn past_limit(
        &mut self,
        context: &ExtractionContext,
        rank: u32,
        reason: IneligibleReason,
        detail: u64,
        word: String,
    ) {
        if context.stated() {
            self.fact(rank, reason, detail, word);
        } else {
            self.undecided_at(rank, reason);
        }
    }
}

/// Scene-gate site ranks, in the proven sequence's order;
/// draw sites stand at `DRAW_BASE + draw * 100 + offset`.
mod site {
    pub const CHAIN_SHAPE: u32 = 0;
    pub const NO_TARGET: u32 = 10;
    pub const RESOURCE_CAP: u32 = 11;
    pub const DIAGNOSTIC: u32 = 12;
    pub const TARGET_MSAA_UNKNOWN: u32 = 13;
    pub const RESOURCE_DEVICE_EXTENT: u32 = 14;
    pub const TARGET_MSAA_RAW: u32 = 15;
    pub const RESOURCE_STORED_SETS: u32 = 16;
    pub const DEPTH_FORMAT: u32 = 17;
    pub const TARGET_MSAA_FRAMEBUFFER: u32 = 18;
    pub const TARGET_MSAA_RAW_EXPAND: u32 = 19;
    pub const TARGET_MSAA_RAW_SEED: u32 = 20;
    pub const RESOURCE_COLOUR: u32 = 21;
    pub const DEPTH_MISMATCH: u32 = 22;
    pub const DEPTH_MSAA_TRANSFER: u32 = 23;
    pub const DEPTH_LOAD: u32 = 24;
    pub const RESOURCE_BOUND: u32 = 25;
    pub const DRAW_BASE: u32 = 1000;
}

/// The depth format the stated device chooses for this
/// scene, as the proven choice spells it: stencil
/// formats first where anything can touch a stencil
/// plane, float depth alone first where nothing can,
/// each candidate attaching at the scene's count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DepthChoice {
    /// Candidate index in [`DEPTH_FORMAT_NAMES`] order.
    Chosen(usize),
    /// No candidate attaches, on a stated device.
    NoneOffered,
    /// The stated facts do not settle the choice: a
    /// candidate's answer is unstated, or a stencil need
    /// the caller did not state could move it.
    Undecided,
}

fn choose_depth_format(
    scene: &RenderScene,
    context: &ExtractionContext,
    device: &ExtractionDevice,
    extent: Option<(u32, u32)>,
    samples: u32,
) -> DepthChoice {
    let draw_needs_stencil = scene
        .draws
        .iter()
        .filter(|draw| draw_rasterises(draw, extent))
        .any(|draw| {
            draw.gxp
                .as_ref()
                .is_none_or(|gxp| !stencil_is_default(&gxp.stencil, gxp.two_sided))
        });
    let certain = scene.stencil_addr != 0
        || context.retain_depth_sample == Some(true)
        || (context.zls_on == Some(true)
            && scene.depth_addr != 0
            && !scene.draws.is_empty()
            && scene.zls_control & 0x6 != 0)
        || draw_needs_stencil;
    let possible = context.retain_depth_sample.is_none()
        || (context.zls_on.is_none()
            && scene.depth_addr != 0
            && !scene.draws.is_empty()
            && scene.zls_control & 0x6 != 0);
    let needs: &[bool] = if certain {
        &[true]
    } else if possible {
        &[false, true]
    } else {
        &[false]
    };
    let mut choice: Option<DepthChoice> = None;
    for &needed in needs {
        let order: [usize; 4] = if needed { [0, 1, 2, 3] } else { [2, 0, 1, 3] };
        let mut this = DepthChoice::NoneOffered;
        for index in order {
            let facts = device.depth_formats[index];
            let offered = match facts.features {
                Some(features) if features.depth_stencil_attachment => {
                    if samples <= 1 {
                        Some(true)
                    } else {
                        facts
                            .attachment_counts
                            .map(|counts| counts & (1 << samples) != 0)
                    }
                }
                Some(_) => Some(false),
                None => None,
            };
            match offered {
                Some(true) => {
                    this = DepthChoice::Chosen(index);
                    break;
                }
                Some(false) => {}
                None => {
                    this = DepthChoice::Undecided;
                    break;
                }
            }
        }
        match choice {
            None => choice = Some(this),
            Some(held) if held == this => {}
            Some(_) => return DepthChoice::Undecided,
        }
    }
    choice.unwrap_or(DepthChoice::Undecided)
}


/// The scene's own colour surface at its stored extent,
/// priced as the proven chain prices its guest range:
/// the raw sample grid where the target stores samples,
/// the raster picture otherwise.
fn own_colour_key(scene: &RenderScene) -> Option<ColourKey> {
    let target = scene.target.as_ref()?;
    let raw = !target.msaa_downscale
        && matches!(target.multisample, 1 | 2)
        && !raw64_color_format(target.format);
    let (scale_x, scale_y) = if raw {
        match target.multisample {
            1 => (2, 1),
            _ => (2, 2),
        }
    } else {
        (1, 1)
    };
    Some(ColourKey {
        addr: target.data_addr,
        width: target.width.saturating_mul(scale_x),
        height: target.height.saturating_mul(scale_y),
        stride_px: target.stride_px,
        format: target.format,
        gamma: target.gamma,
    })
}

/// The guest ranges the scene's own depth and stencil
/// planes occupy, priced as the proven planner prices
/// them: stride from the depth control word, sample
/// rows where multisampled, the sample size the format
/// field spells. An extentless plane claims one widest
/// sample at each address it names.
fn own_plane_ranges(
    scene: &RenderScene,
    extent: Option<(u32, u32)>,
    samples: u32,
) -> [(u32, u64); 2] {
    let Some((width, height)) = extent else {
        return [(scene.depth_addr, 4), (scene.stencil_addr, 1)];
    };
    let (scale_x, scale_y): (u32, u32) = match samples {
        2 => (2, 1),
        4 => (2, 2),
        _ => (1, 1),
    };
    let stride = ((((scene.zls_control >> 3) & 0xff) + 1) * 32)
        .max(width.saturating_mul(scale_x));
    let rows = |sample: u64| {
        u64::from(stride)
            .saturating_mul(sample)
            .saturating_mul(u64::from(height) * u64::from(scale_y))
    };
    let (depth_sample, stencil) = match scene.zls_control & 0x07EE_E000 {
        0x0002_2000 => (0, true),
        0x0126_6000 => (4, false),
        0x0244_4000 => (2, false),
        0x0004_4000 | 0x000C_C000 => (4, false),
        _ => (4, true),
    };
    [
        (scene.depth_addr, rows(depth_sample)),
        (
            if stencil { scene.stencil_addr } else { 0 },
            if stencil { rows(1) } else { 0 },
        ),
    ]
}

/// Whether a colour surface's guest bytes stand in the
/// identity layout an image copy spells whole: raw64
/// words, and the four-byte formats at selector zero.
fn encode_identity(surface: &EarlierColourSurface) -> bool {
    if raw64_color_format(surface.format) {
        return true;
    }
    if float_color_format(surface.format) {
        return false;
    }
    (surface.format >> 20) & 3 == 0
        && matches!(
            surface.format & 0xF180_0000,
            0x0000_0000 | 0xD080_0000 | 0xE080_0000
        )
}

/// What a composing pass's overlay seed answers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SeedVerdict {
    NotNeeded,
    Served,
    Refused,
    Undecided,
}

/// The overlay seed judgement whole, as the guest chain
/// spells it over the surfaces earlier passes in the
/// chain wrote: a required seed whose target spelling
/// no decode serves exact, or whose overlay covers
/// short, refuses under the chain shape rather than
/// blending over the clear.
fn seed_verdict(
    scene: &RenderScene,
    context: &ExtractionContext,
    draws_anything: bool,
    out: &mut ExtractedFacts,
) -> SeedVerdict {
    if context.single_scene || !draws_anything {
        return SeedVerdict::NotNeeded;
    }
    let Some(key) = own_colour_key(scene) else {
        return SeedVerdict::NotNeeded;
    };
    let Some(chain) = context.chain_colour else {
        return SeedVerdict::Undecided;
    };
    let earlier: Vec<ColourKey> = chain.iter().map(|surface| surface.key()).collect();
    if seed_need(key, &earlier) != SeedNeed::Required {
        return SeedVerdict::NotNeeded;
    }
    let guest_bpp = guest_bytes_per_pixel(key.format);
    let (tex_format, exact) =
        vitars_platform::gpu::color_format_to_texture_format(key.format);
    let base_format = (tex_format >> 24) & 0xff;
    let selector = (tex_format >> 12) & 0x7;
    let decode_ok = match (key.format, guest_bpp) {
        (0, Some(_)) => true,
        (_, Some(_)) if raw64_color_format(key.format) => true,
        (_, Some(bpp)) => {
            exact
                && descriptor_bytes(base_format) == Some(bpp)
                && retained_spelling(base_format, selector << 12).is_some()
        }
        _ => false,
    };
    if !decode_ok {
        return SeedVerdict::Refused;
    }
    let guest_bpp = guest_bpp.unwrap_or(4);
    let descriptor = SampleDescriptor {
        addr: key.addr,
        width: key.width,
        height: key.height,
        faces: 1,
        compressed: false,
        planar_yuv: false,
        raw_identity: true,
        supported: true,
        row_bytes: key.pitch_px().saturating_mul(guest_bpp as u32),
        base_format: if key.format == 0 { 0x0c } else { base_format },
        selector: if key.format == 0 { 0 } else { selector },
        seam_bytes: guest_bpp,
        seam: Seam::Byte,
        gamma: false,
        mips: false,
        float_chain: false,
        // Seed base: allocation padding answers zero.
        guest_unwritten: true,
        colour_anchored: false,
    };
    let mut pricing = PlanListPricing::default();
    let covered = overlay_shape(&descriptor, &earlier).is_some_and(|shape| {
        overlay_covers_scratch(
            &shape,
            &earlier,
            &[],
            &mut out.extraction_shells.row_cover,
            &mut pricing,
        )
    });
    out.row_cover_allocs += pricing.allocs;
    out.row_cover_bytes += pricing.bytes;
    out.row_cover_reused += pricing.reused;
    if covered {
        SeedVerdict::Served
    } else {
        SeedVerdict::Refused
    }
}

/// Whether one scene rasterises anything into its
/// extent, as the chain disposition reads it.
pub(crate) fn scene_rasterises(scene: &RenderScene) -> bool {
    let extent = scene
        .target
        .as_ref()
        .map(|target| (target.width, target.height))
        .or_else(|| depth_only_extent(scene));
    scene.draws.iter().any(|draw| draw_rasterises(draw, extent))
}

/// Whether this scene's depth FORCE_STORE would act:
/// the store a skipped pass must not lose. A load alone
/// writes nothing and does not block a skip.
fn depth_store_acts(scene: &RenderScene, zls_on: bool) -> bool {
    !scene.draws.is_empty()
        && scene.depth_addr != 0
        && scene.zls_control & 0x4 != 0
        && zls_on
}

/// One target's guest byte range at its stored extent,
/// as the chain prices it.
fn target_range_bytes(target: &vitars_platform::gpu::RttTarget) -> u64 {
    let samples = match target.multisample {
        1 => 2,
        2 => 4,
        _ => 1,
    };
    let stored = if target.msaa_downscale { 1 } else { samples };
    u64::from(target.stride_px.max(target.width))
        .saturating_mul(u64::from(target.height))
        .saturating_mul(guest_bytes_per_pixel(target.format).unwrap_or(4) as u64)
        .saturating_mul(stored)
}

fn ranges_meet(addr: u32, bytes: u64, other: u32, other_bytes: u64) -> bool {
    bytes > 0
        && other_bytes > 0
        && u64::from(addr) < u64::from(other).saturating_add(other_bytes)
        && u64::from(other) < u64::from(addr).saturating_add(bytes)
}

/// Which passes a later pass reads the colour surface
/// of, by composing onto a target overlapping it or by
/// a rasterising draw's texture binding or memory
/// window overlapping its guest range. Only a pass
/// whose draws all skip needs the verdict.
pub(crate) fn colour_read_flags(scenes: &[RenderScene]) -> Vec<bool> {
    scenes
        .iter()
        .enumerate()
        .map(|(index, scene)| {
            let Some(target) = scene.target.as_ref().filter(|target| target.data_addr != 0)
            else {
                return false;
            };
            if scene.draws.is_empty() || scene_rasterises(scene) {
                return false;
            }
            let bytes = target_range_bytes(target);
            scenes[index + 1..].iter().any(|later| {
                let composes = later.target.as_ref().is_some_and(|later_target| {
                    later_target.data_addr != 0
                        && ranges_meet(
                            later_target.data_addr,
                            target_range_bytes(later_target),
                            target.data_addr,
                            bytes,
                        )
                }) && later.draws.iter().any(draw_effective);
                composes
                    || later
                        .draws
                        .iter()
                        .filter(|draw| {
                            draw_rasterises(
                                draw,
                                later
                                    .target
                                    .as_ref()
                                    .map(|target| (target.width, target.height))
                                    .or_else(|| depth_only_extent(later)),
                            )
                        })
                        .any(|draw| {
                            let Some(gxp) = draw.gxp.as_ref() else {
                                return false;
                            };
                            gxp.textures
                                .iter()
                                .chain(gxp.vertex_textures.iter())
                                .any(|bound| {
                                    let tex = &bound.tex;
                                    ranges_meet(
                                        tex.data_addr,
                                        u64::from(
                                            tex.row_bytes.max(tex.width.saturating_mul(4)),
                                        )
                                        .saturating_mul(u64::from(tex.height)),
                                        target.data_addr,
                                        bytes,
                                    )
                                })
                                || gxp
                                    .mem_windows
                                    .iter()
                                    .chain(gxp.frag_mem_windows.iter())
                                    .any(|window| window_meets(window, target.data_addr, bytes))
                        })
            })
        })
        .collect()
}

/// What one pass contributes to a chain, as the proven
/// chain judges it, where the caller states whether a
/// later pass samples its depth plane and whether
/// depth hand-off stands enabled. `None` where an
/// unstated answer decides the disposition: the pass
/// stands undecided, never guessed. The guest chain
/// states both answers whole and records by this same
/// judgement.
pub(crate) fn chain_pass_disposition(
    scene: &RenderScene,
    retain_depth: Option<bool>,
    colour_read: bool,
    zls_on: Option<bool>,
) -> Option<PassDisposition> {
    // The store acts only where the knob stands on; an
    // unstated knob beside a named store leaves every
    // arm it gates undecided.
    let store = if scene.depth_addr != 0 && scene.zls_control & 0x4 != 0 && !scene.draws.is_empty()
    {
        zls_on.map(|on| depth_store_acts(scene, on))
    } else {
        Some(false)
    };
    if scene.draws.is_empty() {
        if scene.target.is_none() && (scene.depth_addr != 0 || scene.stencil_addr != 0) {
            return match retain_depth {
                Some(true) => Some(if depth_only_extent(scene).is_some() {
                    PassDisposition::Draw
                } else {
                    PassDisposition::Refuse(
                        "empty depth-only pass a later pass samples its plane exact",
                    )
                }),
                Some(false) => Some(PassDisposition::Skip),
                None => None,
            };
        }
        return Some(PassDisposition::Skip);
    }
    if !scene_rasterises(scene) {
        if depth_only_extent(scene).is_some() {
            return match (store, retain_depth) {
                (Some(true), _) | (_, Some(true)) => Some(PassDisposition::Draw),
                (Some(false), Some(false)) => Some(PassDisposition::Skip),
                _ => None,
            };
        }
        return match (store, retain_depth) {
            (Some(true), _) => Some(PassDisposition::Refuse(
                "pass whose draws all skip carries a depth store",
            )),
            (_, Some(true)) => Some(PassDisposition::Refuse(
                "pass whose draws all skip a later pass samples its plane exact",
            )),
            (Some(false), Some(false)) => Some(
                if colour_read
                    && scene
                        .target
                        .as_ref()
                        .is_some_and(|target| target.data_addr != 0)
                {
                    PassDisposition::Clear
                } else {
                    PassDisposition::Skip
                },
            ),
            _ => None,
        };
    }
    match scene.target.as_ref() {
        Some(target) if target.data_addr != 0 => Some(PassDisposition::Draw),
        _ => {
            let extent = scene
                .target
                .as_ref()
                .map(|target| (target.width, target.height))
                .or_else(|| depth_only_extent(scene));
            let store_window = scene.draws.iter().any(|draw| {
                draw_rasterises(draw, extent)
                    && draw.gxp.as_ref().is_some_and(|gxp| {
                        !gxp.frag_store_windows.is_empty()
                            || !vitars_shader::store_windows_for_fragment_blob(&gxp.fprog)
                                .is_empty()
                    })
            });
            if store_window {
                Some(PassDisposition::Refuse(
                    "unnamed drawn pass writes through a store window",
                ))
            } else if depth_only_extent(scene).is_some() {
                match (store, retain_depth) {
                    (Some(true), _) | (_, Some(true)) => Some(PassDisposition::Draw),
                    (Some(false), Some(false)) => Some(PassDisposition::Skip),
                    _ => None,
                }
            } else {
                match (store, retain_depth) {
                    (Some(true), _) => Some(PassDisposition::Refuse(
                        "unnamed drawn pass carries a depth store",
                    )),
                    (_, Some(true)) => Some(PassDisposition::Refuse(
                        "unnamed drawn pass a later pass samples its plane exact",
                    )),
                    (Some(false), Some(false)) => Some(PassDisposition::Skip),
                    _ => None,
                }
            }
        }
    }
}

/// Whether a trailing pass names another colour surface
/// whole than the presented pass.
pub(crate) fn trailing_names_other(
    scene: &RenderScene,
    presented: Option<&vitars_platform::gpu::RttTarget>,
) -> bool {
    let Some(target) = scene.target.as_ref().filter(|target| target.data_addr != 0) else {
        return false;
    };
    !presented.is_some_and(|presented| {
        target.data_addr == presented.data_addr
            && target.width == presented.width
            && target.height == presented.height
            && target.stride_px == presented.stride_px
            && target.format == presented.format
            && target.gamma == presented.gamma
            && target.multisample == presented.multisample
            && target.msaa_downscale == presented.msaa_downscale
    })
}

/// Extract every fact the descriptor proves, with the
/// families it cannot decide named beside them.
pub fn extract(scene: &RenderScene, context: &ExtractionContext) -> ExtractedFacts {
    extract_with_shells(scene, context, ExtractionShells::default())
}

/// Extract as [`extract`] spells, lent the caller's
/// standing shells whole: extraction fills its
/// overlay, linked judgement and destination answer
/// lists into them and returns what it did not spend
/// beside the judgements, so the lists planning
/// then takes stand in shells a finished plan
/// returned instead of growing afresh a scene.
pub(crate) fn extract_with_shells(
    scene: &RenderScene,
    context: &ExtractionContext,
    shells: ExtractionShells,
) -> ExtractedFacts {
    let mut out = ExtractedFacts {
        extraction_shells: shells,
        ..ExtractedFacts::default()
    };
    let depth_only = depth_only_extent(scene);
    let extent = match scene.target.as_ref() {
        Some(target) => Some((target.width, target.height)),
        None => depth_only,
    };
    let draws_anything = scene.draws.iter().any(|draw| draw_rasterises(draw, extent));
    let device = context.device();
    // The colour kind the pass rasterises into; a
    // depth-only pass plans against the byte kind's
    // spelling for its arithmetic alone.
    let (kind, kind_name) = match scene.target.as_ref() {
        Some(target) => colour_kind(target.format, target.gamma),
        None => (0, "R8G8B8A8_UNORM"),
    };
    let colour_facts = device.colour_formats[kind];

    // The composition the entry states whole: the pass
    // disposition, and the overlay seed over the chain
    // surfaces earlier passes wrote. A refusing
    // disposition or a required seed no spelling serves
    // is the chain-shape fact at its site; an unstated
    // disposition or seed stands undecided beside it.
    let seed = seed_verdict(scene, context, draws_anything, &mut out);
    if !context.single_scene {
        match context.disposition {
            Some(PassDisposition::Refuse(class)) => out.fact(
                site::CHAIN_SHAPE,
                IneligibleReason::ChainShape,
                0,
                class.to_string(),
            ),
            Some(_) => {}
            None => out.undecided_at(site::CHAIN_SHAPE, IneligibleReason::ChainShape),
        }
        match seed {
            SeedVerdict::Refused => {
                let target = scene.target.as_ref().expect("seed names a target");
                out.fact(
                    site::CHAIN_SHAPE,
                    IneligibleReason::ChainShape,
                    u64::from(target.data_addr),
                    format!(
                        "required overlay seed unavailable target {:#x} {}x{} stride {} \
                         format {:#x} gamma {}",
                        target.data_addr,
                        target.width,
                        target.height,
                        target.stride_px,
                        target.format,
                        target.gamma
                    ),
                );
            }
            SeedVerdict::Undecided => {
                out.undecided_at(site::CHAIN_SHAPE, IneligibleReason::ChainShape)
            }
            SeedVerdict::NotNeeded | SeedVerdict::Served => {}
        }
    }
    // The colour start derived where the caller left it
    // open and stated the store: a served seed or the
    // exact retained picture standing latest over the
    // target loads; a complete store holding neither
    // clears. The diagnostic knob already refuses a
    // clear-every-frame run whole, so no other start
    // stands behind it.
    let mut derived = *context;
    if derived.colour_loads.is_none() && !context.diagnostic_knob {
        let exact_load = match (own_colour_key(scene), context.earlier_colour) {
            (Some(key), Some(earlier)) => earlier
                .iter()
                .rposition(|surface| {
                    ranges_meet(key.addr, key.bytes(), surface.addr, surface.bytes())
                })
                .is_some_and(|at| earlier[at].standing && earlier[at].key() == key),
            _ => false,
        };
        derived.colour_loads = if seed == SeedVerdict::Served || exact_load {
            Some(true)
        } else if context.store_complete && context.earlier_colour.is_some() {
            Some(false)
        } else {
            None
        };
    }
    let context = &derived;
    if scene.target.is_none() && depth_only.is_none() {
        out.fact(
            site::NO_TARGET,
            IneligibleReason::NoTarget,
            0,
            format!(
                "no colour target depth_addr {:#x} depth_extent {:?}",
                scene.depth_addr, scene.depth_extent
            ),
        );
    }
    if let Some(target) = scene.target.as_ref()
        && (target.width == 0
            || target.height == 0
            || target.width > MAX_SURFACE_EXTENT
            || target.height > MAX_SURFACE_EXTENT)
    {
        out.fact(
            site::RESOURCE_CAP,
            IneligibleReason::ResourceLimit,
            u64::from(target.width.max(target.height)),
            format!(
                "target extent {}x{} past surface cap {MAX_SURFACE_EXTENT}",
                target.width, target.height
            ),
        );
    }
    if scene.draws.len() > (u32::MAX / 4) as usize {
        out.fact(
            site::RESOURCE_CAP,
            IneligibleReason::ResourceLimit,
            scene.draws.len() as u64,
            format!("draw count {} past the planner bound", scene.draws.len()),
        );
    }
    if context.diagnostic_knob && draws_anything {
        out.fact(
            site::DIAGNOSTIC,
            IneligibleReason::DiagnosticKnob,
            1,
            "diagnostic knob set".to_string(),
        );
    }
    let samples = extract_target_msaa(
        scene,
        context,
        depth_only.is_some(),
        draws_anything,
        &mut out,
    );
    if let Some((width, height)) = extent
        && (width > device.max_target_width || height > device.max_target_height)
    {
        out.past_limit(
            context,
            site::RESOURCE_DEVICE_EXTENT,
            IneligibleReason::ResourceLimit,
            u64::from(width.max(height)),
            format!(
                "target extent {width}x{height} past device limit {}x{}",
                device.max_target_width, device.max_target_height
            ),
        );
    }
    if device.max_bound_descriptor_sets < 4 {
        out.past_limit(
            context,
            site::RESOURCE_STORED_SETS,
            IneligibleReason::ResourceLimit,
            u64::from(device.max_bound_descriptor_sets),
            format!(
                "descriptor sets {} below the four a draw binds",
                device.max_bound_descriptor_sets
            ),
        );
    }
    // The depth format choice, before the framebuffer
    // gate reads its stencil plane: no candidate
    // attaching refuses as target MSAA at a multisample
    // count and as the resource limit at one sample, as
    // the proven sequence names it.
    let depth_choice = choose_depth_format(scene, context, &device, extent, samples);
    if depth_choice == DepthChoice::NoneOffered && context.stated() {
        let reason = if samples > 1 {
            IneligibleReason::TargetMsaa
        } else {
            IneligibleReason::ResourceLimit
        };
        out.fact(
            site::DEPTH_FORMAT,
            reason,
            u64::from(samples),
            format!("no depth format attaches at {samples} samples"),
        );
    }
    let depth_has_stencil = match depth_choice {
        DepthChoice::Chosen(index) => Some(index < 2),
        _ => context.depth_has_stencil,
    };
    if samples > 1 {
        extract_framebuffer_gate(
            context,
            &device,
            colour_facts,
            depth_choice,
            samples,
            &mut out,
        );
        extract_raw_gates(
            scene,
            context,
            &device,
            kind_name,
            colour_facts,
            samples,
            &mut out,
        );
    }
    if depth_only.is_none() && scene.target.is_some() {
        extract_colour_features(context, kind, kind_name, colour_facts, samples, &mut out);
    }
    extract_depth_handoff(scene, context, &device, depth_choice, samples, &mut out);
    // The linked judgement each draw stands under,
    // asked first where the resource pricing prices a
    // window draw and answered whole at the draw's own
    // sites beside it: the refusal sites and their
    // ranks stand as they stood, one link a draw.
    // The lists stand in lent shells whole, priced
    // as they stand: a standing capacity answers
    // with no allocation beside it, a short shell
    // reserves the scene's draw count exact once,
    // and every slot stands `None` whole before a
    // site asks it, as the fresh lists spelled.
    let mut pricing = PlanListPricing::default();
    let mut linked = out.extraction_shells.linked.pop().unwrap_or_default();
    debug_assert!(linked.is_empty());
    let stood = linked.capacity();
    pricing.reserve(&mut linked, scene.draws.len());
    pricing.stood(&linked, stood);
    linked.resize_with(scene.draws.len(), || None);
    let mut dest = out.extraction_shells.dest.pop().unwrap_or_default();
    debug_assert!(dest.is_empty());
    let stood = dest.capacity();
    pricing.reserve(&mut dest, scene.draws.len());
    pricing.stood(&dest, stood);
    dest.resize(scene.draws.len(), None);
    out.extraction_list_allocs += pricing.allocs;
    out.extraction_list_bytes += pricing.bytes;
    out.extraction_list_reused += pricing.reused;
    let mut link_shapes = LinkShapeCache::default();
    let mut gate_cache = DualGateCache::default();
    extract_resource_bound(
        scene,
        context,
        extent,
        draws_anything,
        samples,
        &mut linked,
        &mut dest,
        &mut link_shapes,
        &mut gate_cache,
        &mut out,
    );

    // One distinct draw shape judges once a scene: the
    // scene, context and device stand fixed across its
    // draws, so a draw naming the same programs,
    // descriptors and state words by shape replays the
    // first draw's facts at its own site ranks instead
    // of re-judging the link, windows and bound
    // textures whole, however fresh its bank and
    // texture-set allocations stand. The dedup counts
    // the format gate reads stand counted once beside
    // it, where every bound texture scanned every
    // draw's bindings.
    let dedup = dedup_counts(scene);
    let mut judged: Vec<(u64, DrawKey, usize, Vec<DrawEvent>)> = Vec::new();
    for (index, draw) in scene.draws.iter().enumerate() {
        if draw_rasterises(draw, extent) {
            let base = site::DRAW_BASE + index as u32 * 100;
            let epoch = vitars_shader::emission_epoch();
            let dual = draw
                .gxp
                .as_ref()
                .is_some_and(|gxp| gate_cache.dual_asked(gxp, epoch));
            let hash = draw_identity(draw, epoch, dual, device.max_draw_indexed_index_value);
            match judged.iter().find(|(held_hash, held, _, _)| {
                *held_hash == hash
                    && key_matches(held, draw, epoch, dual, device.max_draw_indexed_index_value)
            }) {
                Some((_, _, first, events)) => {
                    EXTRACT_DRAW_HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    // The distinct draw's linked judgement
                    // stands for this draw whole beside
                    // its facts, where the resource
                    // pricing has not already stood one
                    // for this draw itself.
                    if linked[index].is_none() {
                        linked[index] = linked[*first].clone();
                    }
                    if dest[index].is_none() {
                        dest[index] = dest[*first];
                    }
                    for event in events {
                        event.apply(&mut out, base);
                    }
                }
                None => {
                    EXTRACT_DRAW_MISSES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let mut events = Vec::new();
                    extract_draw(
                        scene,
                        context,
                        depth_only.is_some(),
                        depth_has_stencil,
                        samples,
                        base,
                        index,
                        draw,
                        &mut linked,
                        &mut dest,
                        &mut link_shapes,
                        &mut gate_cache,
                        &mut out,
                        &mut events,
                        &dedup,
                    );
                    judged.push((
                        hash,
                        draw_key(draw, epoch, dual, device.max_draw_indexed_index_value),
                        index,
                        events,
                    ));
                }
            }
        }
    }
    out.linked = linked;
    out.dest = dest;
    // A positive fact decides its family, whatever else
    // extraction could not settle about it.
    for reason in IneligibleReason::ALL {
        if out.facts.fact(reason).is_some() {
            out.undecided.clear(reason);
        }
    }
    out
}

/// The multisample framebuffer gate: the colour
/// format's own attachment counts and the framebuffer
/// limits, the stencil limit only where the chosen
/// depth format carries a stencil plane.
fn extract_framebuffer_gate(
    context: &ExtractionContext,
    device: &ExtractionDevice,
    colour_facts: ColourFormatFacts,
    depth_choice: DepthChoice,
    samples: u32,
    out: &mut ExtractedFacts,
) {
    let mask = 1u32 << samples;
    let word = format!("framebuffer counts cannot carry {samples} samples");
    match colour_facts.attachment_counts {
        Some(counts) if counts & mask == 0 => {
            out.fact(
                site::TARGET_MSAA_FRAMEBUFFER,
                IneligibleReason::TargetMsaa,
                u64::from(samples),
                word.clone(),
            );
        }
        Some(_) => {}
        // A stated device whose image query refused the
        // attachment usage refuses whole; unstated, the
        // format's counts stand undecided.
        None if context.stated() => {
            out.fact(
                site::TARGET_MSAA_FRAMEBUFFER,
                IneligibleReason::TargetMsaa,
                u64::from(samples),
                word.clone(),
            );
        }
        None => out.undecided_at(site::TARGET_MSAA_FRAMEBUFFER, IneligibleReason::TargetMsaa),
    }
    if device.framebuffer_colour_counts & mask == 0 || device.framebuffer_depth_counts & mask == 0 {
        out.past_limit(
            context,
            site::TARGET_MSAA_FRAMEBUFFER,
            IneligibleReason::TargetMsaa,
            u64::from(samples),
            word.clone(),
        );
    }
    if device.framebuffer_stencil_counts & mask == 0 {
        match depth_choice {
            DepthChoice::Chosen(index) if index < 2 => out.past_limit(
                context,
                site::TARGET_MSAA_FRAMEBUFFER,
                IneligibleReason::TargetMsaa,
                u64::from(samples),
                word,
            ),
            DepthChoice::Chosen(_) | DepthChoice::NoneOffered => {}
            DepthChoice::Undecided => {
                out.undecided_at(site::TARGET_MSAA_FRAMEBUFFER, IneligibleReason::TargetMsaa)
            }
        }
    }
}

/// The raw multisample gates behind the framebuffer
/// gate: a retained raw surface expands per sample
/// through the colour format's sampled spelling, and a
/// raw composition seed shades per sample.
fn extract_raw_gates(
    scene: &RenderScene,
    context: &ExtractionContext,
    device: &ExtractionDevice,
    kind_name: &str,
    colour_facts: ColourFormatFacts,
    samples: u32,
    out: &mut ExtractedFacts,
) {
    let raw = scene
        .target
        .as_ref()
        .is_some_and(|target| !target.msaa_downscale);
    if !raw {
        return;
    }
    let _ = device;
    let expand_word =
        format!("raw msaa samples {samples} colour format {kind_name} cannot sample per-sample");
    let sampled_ok = match (colour_facts.features, colour_facts.sampled_counts) {
        (Some(features), Some(counts)) => Some(features.sampled && counts & (1 << samples) != 0),
        (Some(features), None) if context.stated() => Some(features.sampled && false),
        _ => None,
    };
    match (context.retain_colour, sampled_ok) {
        (Some(true), Some(false)) => out.fact(
            site::TARGET_MSAA_RAW_EXPAND,
            IneligibleReason::TargetMsaa,
            u64::from(samples),
            expand_word,
        ),
        (Some(true), None) | (None, Some(false)) | (None, None) => {
            out.undecided_at(site::TARGET_MSAA_RAW_EXPAND, IneligibleReason::TargetMsaa)
        }
        _ => {}
    }
    let seed_word =
        format!("raw msaa samples {samples} composition seed needs sample-rate shading");
    match (context.colour_loads, device.sample_rate_shading) {
        (Some(true), Some(false)) => out.fact(
            site::TARGET_MSAA_RAW_SEED,
            IneligibleReason::TargetMsaa,
            u64::from(samples),
            seed_word,
        ),
        (Some(true), None) | (None, Some(false)) => {
            out.undecided_at(site::TARGET_MSAA_RAW_SEED, IneligibleReason::TargetMsaa)
        }
        _ => {}
    }
}

/// The colour attachment's required features, judged
/// up front as the proven gate spells them: attach and
/// read back always, blend unless the colour is raw64
/// words, take the seeding copy where the pass loads -
/// sampled as the seed texture at a multisample count -
/// and sample where a self window converts out of it.
/// A retained picture stands sampled and transferring
/// both ways beside its attachment whole, whatever
/// this pass alone asks of it, and creates at that
/// usage together or not at all. An ask the caller
/// did not state refuses nothing: it stands undecided
/// where the format cannot meet it.
fn extract_colour_features(
    context: &ExtractionContext,
    kind: usize,
    kind_name: &str,
    colour_facts: ColourFormatFacts,
    samples: u32,
    out: &mut ExtractedFacts,
) {
    let Some(features) = colour_facts.features else {
        out.undecided_at(site::RESOURCE_COLOUR, IneligibleReason::ResourceLimit);
        return;
    };
    let base =
        features.colour_attachment && features.transfer_src && (kind == 3 || features.colour_blend);
    if !base {
        out.fact(
            site::RESOURCE_COLOUR,
            IneligibleReason::ResourceLimit,
            kind as u64,
            format!("colour format {kind_name} cannot attach, blend and read back"),
        );
        return;
    }
    let load_ok = features.transfer_dst && (samples <= 1 || features.sampled);
    match context.colour_loads {
        Some(true) if !load_ok => out.fact(
            site::RESOURCE_COLOUR,
            IneligibleReason::ResourceLimit,
            kind as u64,
            format!("colour format {kind_name} cannot take the seeding copy"),
        ),
        None if !load_ok => {
            out.undecided_at(site::RESOURCE_COLOUR, IneligibleReason::ResourceLimit)
        }
        _ => {}
    }
    match context.self_window_possible {
        Some(true) if !features.sampled => out.fact(
            site::RESOURCE_COLOUR,
            IneligibleReason::ResourceLimit,
            kind as u64,
            format!("colour format {kind_name} cannot sample for a self window"),
        ),
        None if !features.sampled => {
            out.undecided_at(site::RESOURCE_COLOUR, IneligibleReason::ResourceLimit)
        }
        _ => {}
    }
    let retained_ok = features.sampled
        && features.transfer_dst
        && colour_facts.retained_offered != Some(false)
        && (colour_facts.retained_offered == Some(true) || !context.stated());
    match context.retain_colour {
        Some(true) if !retained_ok => out.fact(
            site::RESOURCE_COLOUR,
            IneligibleReason::ResourceLimit,
            kind as u64,
            format!(
                "colour format {kind_name} cannot stand retained sampled \
                 and transferring both ways"
            ),
        ),
        None if !retained_ok => {
            out.undecided_at(site::RESOURCE_COLOUR, IneligibleReason::ResourceLimit)
        }
        _ => {}
    }
}

/// The resource-memory bound: the arena and staging
/// budgets and the cache hard caps, priced from the
/// descriptor at generous upper bounds whole - SA
/// banks, indices, packed vertices, window blocks at
/// their declared or reach lengths, and bound textures'
/// decoded chains beside the target - so the bound
/// decides absent where the upper bounds fit the
/// budgets and the stated cache occupancy cannot reach
/// a hard cap with this scene's entries.
fn extract_resource_bound(
    scene: &RenderScene,
    context: &ExtractionContext,
    extent: Option<(u32, u32)>,
    draws_anything: bool,
    samples: u32,
    linked: &mut [Option<LinkedJudgement>],
    dest: &mut [Option<DestAnswer>],
    link_shapes: &mut LinkShapeCache,
    gate_cache: &mut DualGateCache,
    out: &mut ExtractedFacts,
) {
    if scene.target.is_none() && !draws_anything {
        return;
    }
    let undecided = |out: &mut ExtractedFacts| {
        out.undecided_at(site::RESOURCE_BOUND, IneligibleReason::ResourceLimit);
    };
    // Upper bounds, never estimates: the arena prices
    // every draw's SA banks, indices, packed vertices
    // and window blocks at the lengths planning reserves
    // (a fixed block at its declared bind bytes, a
    // per-draw block at its reach spans with the fill
    // alignment padding whole), and staging prices the
    // target beside every distinct bound texture's
    // decoded chain at eight bytes a texel twice over -
    // the upload and the conversion scratch beside it.
    // A scene whose upper bounds fit the budgets and
    // whose stated cache occupancy cannot reach a hard
    // cap with this scene's entries decides the bound
    // absent; past an upper bound a dedup or cache hit
    // could still serve it, so it stands undecided.
    let mut arena: u64 = 0;
    let mut staging_textures: u64 = 0;
    let mut draws = 0usize;
    let mut bound_textures = 0usize;
    let mut priced_textures: Vec<(u64, u32, u32, u32)> = Vec::new();
    for (index, draw) in scene
        .draws
        .iter()
        .enumerate()
        .filter(|(_, draw)| draw_rasterises(draw, extent))
    {
        draws += 1;
        let Some(gxp) = draw.gxp.as_ref() else {
            undecided(out);
            return;
        };
        let vertex_count = if gxp.vertex_stride == 0 {
            0
        } else {
            gxp.vertices.len() as u64 / u64::from(gxp.vertex_stride)
        };
        let packed_stride = (gxp.attributes.len().max(1) as u64) * 16 + 16;
        arena = arena
            .saturating_add(gxp.vert_sa.len() as u64)
            .saturating_add(gxp.frag_sa.len() as u64)
            .saturating_add(gxp.indices.len() as u64)
            .saturating_add(vertex_count.saturating_mul(packed_stride))
            .saturating_add(packed_stride)
            .saturating_add(
                gxp.frag_store_windows
                    .iter()
                    .map(|(_, bytes)| bytes.len() as u64)
                    .sum::<u64>(),
            )
            // Alignment padding and the per-draw blocks
            // beside the priced pieces, generously.
            .saturating_add(4096);
        if !gxp.mem_windows.is_empty() || !gxp.frag_mem_windows.is_empty() {
            let answer = dest_answer_at(dest, gate_cache, out, index, gxp);
            let judgement = judgement_at(
                linked,
                link_shapes,
                out,
                index,
                scene,
                context,
                scene.target.is_none(),
                samples,
                gxp,
                answer,
            );
            let Some(linked) = judgement.linked() else {
                undecided(out);
                return;
            };
            for (spec, captured) in [
                (&linked.vertex_bindings.mem_windows, &gxp.mem_windows),
                (&linked.fragment_bindings.mem_windows, &gxp.frag_mem_windows),
            ] {
                if spec.is_empty() {
                    continue;
                }
                if spec.len() != captured.len() {
                    // The count refusal stands at its own
                    // site; the block never reserves.
                    continue;
                }
                arena = arena.saturating_add(window_block_upper(
                    spec,
                    captured,
                    gxp,
                    extent.unwrap_or((0, 0)),
                ));
            }
        }
        for bound in gxp.textures.iter().chain(gxp.vertex_textures.iter()) {
            bound_textures += 1;
            let tex = &bound.tex;
            let identity = (tex.key, tex.width, tex.height, tex.faces);
            if priced_textures.contains(&identity) {
                continue;
            }
            priced_textures.push(identity);
            let texels = u64::from(tex.width)
                .saturating_mul(u64::from(tex.height))
                .saturating_mul(u64::from(tex.faces.max(1)));
            // Eight bytes a texel, the whole mip chain
            // under twice level zero, upload and scratch.
            staging_textures = staging_textures.saturating_add(
                texels.saturating_mul(8).saturating_mul(2).saturating_mul(2),
            );
        }
    }
    let (width, height) = extent.unwrap_or((0, 0));
    let staging = u64::from(width)
        .saturating_mul(u64::from(height))
        .saturating_mul(16)
        .saturating_add(staging_textures);
    const BUDGET: u64 = 512 * 1024 * 1024;
    if arena > BUDGET || staging > BUDGET {
        undecided(out);
        return;
    }
    match context.resources {
        Some(state)
            if state.pipeline_cache + draws * 2 + 4 < 4096
                && state.sampler_cache + bound_textures + 4 < 2048
                && state.depth_converts + 2 < 128 => {}
        _ => undecided(out),
    }
}

/// One window block's priced length upper bound: a fixed
/// block at its declared bind bytes whole, a per-draw
/// block at its reach spans with one alignment word a
/// span beside them, as packing spells it.
fn window_block_upper(
    spec: &[vitars_shader::module::MemWindow],
    captured: &[(u32, std::sync::Arc<[u8]>)],
    gxp: &GxpRecompile,
    extent: (u32, u32),
) -> u64 {
    if !vitars_shader::module::mem_window_per_draw(spec) {
        return vitars_shader::module::mem_window_bind_bytes(spec);
    }
    let addrs: Vec<u32> = captured.iter().map(|(addr, _)| *addr).collect();
    let extents =
        vitars_shader::reach::per_draw_extents(&gxp.fprog, spec, &gxp.frag_sa, &addrs, extent);
    let (spans, _) = vitars_platform::gpu::per_draw_window_spans(&addrs, &extents);
    let mut word = captured.len() as u64 * 4;
    for &(start, end) in &spans {
        word += 1 + (end - start).div_ceil(4).div_ceil(4) * 4;
    }
    word.saturating_mul(4)
}

/// The depth hand-off: decided whole where the caller
/// resolved it against its retained store, its transfer
/// arms derived from the chosen depth format's stated
/// answers where the caller left them open, undecided
/// where the descriptor names one and no resolution
/// stands. A load mismatch and a multisampled transfer
/// refuse as target MSAA ahead of the transfer arm's
/// depth load, in the proven order.
/// The depth hand-off derived from the retained store
/// the caller stated whole, where it did not resolve
/// the arms first: the intent the guest bits spell at
/// the chosen format, resolved pending before committed
/// by the retained judgement, a load a retained surface
/// at another spelling alone answers mismatching whole.
/// `None` where an unstated knob, sample retention or
/// format choice decides an arm: the hand-off stands
/// undecided, never guessed.
fn derive_depth_handoff(
    scene: &RenderScene,
    context: &ExtractionContext,
    device: &ExtractionDevice,
    depth_choice: DepthChoice,
    samples: u32,
) -> Option<DepthHandoffFacts> {
    let retained = context.retained_depth?;
    let extent = scene
        .target
        .as_ref()
        .map(|target| (target.width, target.height))
        .or_else(|| depth_only_extent(scene))?;
    let depth_only = scene.target.is_none();
    let draws_anything = scene_rasterises(scene);
    let depth_acts = depth_only
        || (!scene.draws.is_empty() && (draws_anything || context.single_scene));
    let hand_off_named = scene.depth_addr != 0 && depth_acts && scene.zls_control & 0x6 != 0;
    let zls_on = match context.zls_on {
        Some(on) => on,
        None if hand_off_named => return None,
        None => false,
    };
    let format = match depth_choice {
        DepthChoice::Chosen(index) => [
            DepthFormat::D32S8,
            DepthFormat::D24S8,
            DepthFormat::D32,
            DepthFormat::D16,
        ][index],
        _ if hand_off_named => return None,
        _ => DepthFormat::D32,
    };
    // A load an exact retained surface answers keeps
    // that surface's format where the device still
    // offers it at this count, as the guest choice
    // spells it; the resolution then names it served,
    // never mismatched against the fresh choice.
    let load_addr = if scene.depth_load_addr != 0 {
        scene.depth_load_addr
    } else {
        scene.depth_addr
    };
    let format = if zls_on && hand_off_named && scene.zls_control & 0x2 != 0 {
        retained
            .iter()
            .filter(|held| {
                held.addr == load_addr
                    && held.width == extent.0
                    && held.height == extent.1
                    && held.samples == samples
            })
            .find_map(|held| {
                let candidate = DepthFormat::from_word(held.format_word)?;
                let index = match candidate {
                    DepthFormat::D32S8 => 0,
                    DepthFormat::D24S8 => 1,
                    DepthFormat::D32 => 2,
                    DepthFormat::D16 => 3,
                };
                // A format without a stencil plane is
                // adopted only where nothing needs one.
                let stencil_need = scene.stencil_addr != 0
                    || scene.draws.iter().any(|draw| {
                        draw.gxp.as_ref().is_none_or(|gxp| {
                            !stencil_is_default(&gxp.stencil, gxp.two_sided)
                        })
                    });
                if stencil_need && matches!(candidate, DepthFormat::D32 | DepthFormat::D16) {
                    return None;
                }
                let facts = device.depth_formats[index];
                let offered = facts.features.is_some_and(|features| {
                    features.depth_stencil_attachment
                        && (samples <= 1
                            || facts
                                .attachment_counts
                                .is_some_and(|counts| counts & (1 << samples) != 0))
                });
                offered.then_some(candidate)
            })
            .unwrap_or(format)
    } else {
        format
    };
    let intent = depth_intent(&DepthIntentFacts {
        zls_on,
        depth_addr: scene.depth_addr,
        depth_load_addr: scene.depth_load_addr,
        zls_control: scene.zls_control,
        has_draws: depth_acts,
        width: extent.0,
        height: extent.1,
        format,
        samples,
    });
    let sample_store = match context.retain_depth_sample {
        Some(retain) => {
            depth_sample_store_stands(retain, intent.store.is_some(), scene.depth_addr != 0)
                && (depth_only || !scene.draws.is_empty())
        }
        None if scene.depth_addr != 0 && (depth_only || !scene.draws.is_empty()) => return None,
        None => false,
    };
    let key = |key: Option<super::state::DepthSurfaceKey>| {
        key.map(|key| DepthKey {
            addr: key.addr,
            width: key.width,
            height: key.height,
            format_word: key.format.word() as i32,
            samples: key.samples,
        })
    };
    let store_key = key(intent.store).or_else(|| {
        sample_store.then_some(DepthKey {
            addr: scene.depth_addr,
            width: extent.0,
            height: extent.1,
            format_word: format.word() as i32,
            samples,
        })
    });
    let held = |pending: bool| -> Vec<HeldDepth> {
        retained
            .iter()
            .filter(|held| held.pending == pending)
            .map(|held| HeldDepth {
                key: DepthKey {
                    addr: held.addr,
                    width: held.width,
                    height: held.height,
                    format_word: held.format_word as i32,
                    samples: held.samples,
                },
                stencil_addr: held.stencil_addr,
            })
            .collect()
    };
    let resolution = resolve_depth(key(intent.load), store_key, &held(true), &held(false));
    Some(DepthHandoffFacts {
        store: intent.store.is_some(),
        load_served: matches!(
            resolution.source,
            DepthSource::Pending(_) | DepthSource::Committed(_)
        ),
        sample_store,
        load_mismatch: resolution.source == DepthSource::Mismatch,
        load_addr,
        load_width: extent.0,
        load_height: extent.1,
        samples,
        // The transfer answers of the format the load
        // adopted, where the stated device answers them.
        transfer_ok: {
            let index = match format {
                DepthFormat::D32S8 => 0,
                DepthFormat::D24S8 => 1,
                DepthFormat::D32 => 2,
                DepthFormat::D16 => 3,
            };
            device.depth_formats[index]
                .features
                .map(|features| features.transfer_src && features.transfer_dst)
        },
        msaa_transfer_ok: {
            let index = match format {
                DepthFormat::D32S8 => 0,
                DepthFormat::D24S8 => 1,
                DepthFormat::D32 => 2,
                DepthFormat::D16 => 3,
            };
            let facts = device.depth_formats[index];
            match (
                facts
                    .features
                    .map(|features| features.transfer_src && features.transfer_dst),
                facts.transfer_counts,
            ) {
                (Some(true), Some(counts)) => Some(counts & (1 << samples) != 0),
                (Some(false), _) => Some(false),
                _ => None,
            }
        },
    })
}

fn extract_depth_handoff(
    scene: &RenderScene,
    context: &ExtractionContext,
    device: &ExtractionDevice,
    depth_choice: DepthChoice,
    samples: u32,
    out: &mut ExtractedFacts,
) {
    let named = scene.depth_addr != 0
        || scene.stencil_addr != 0
        || scene.depth_load_addr != 0
        || scene.zls_control & 0x6 != 0;
    let derived = context
        .depth_handoff
        .or_else(|| derive_depth_handoff(scene, context, device, depth_choice, samples));
    let Some(handoff) = derived else {
        if named {
            out.undecided_at(site::DEPTH_LOAD, IneligibleReason::DepthLoad);
            if scene.depth_load_addr != 0 || scene.zls_control & 0x2 != 0 {
                out.undecided_at(site::DEPTH_MSAA_TRANSFER, IneligibleReason::TargetMsaa);
            }
        }
        return;
    };
    if handoff.load_mismatch {
        out.fact(
            site::DEPTH_MISMATCH,
            IneligibleReason::TargetMsaa,
            u64::from(handoff.load_addr),
            format!(
                "depth load {:#x} {}x{} samples {} retained at another count or format",
                handoff.load_addr, handoff.load_width, handoff.load_height, samples
            ),
        );
    }
    // The transfer answers the chosen format carries,
    // where the caller did not state its own: transfer
    // both ways, and at the scene's count where the
    // hand-off is multisampled.
    let (derived_transfer, derived_msaa, depth_name) = match depth_choice {
        DepthChoice::Chosen(index) => {
            let facts = device.depth_formats[index];
            let transfer = facts
                .features
                .map(|features| features.transfer_src && features.transfer_dst);
            let msaa = match (transfer, facts.transfer_counts) {
                (Some(true), Some(counts)) => Some(counts & (1 << samples) != 0),
                (Some(false), _) => Some(false),
                (Some(true), None) if context.stated() => Some(false),
                _ => None,
            };
            (transfer, msaa, DEPTH_FORMAT_NAMES[index])
        }
        _ => (None, None, "depth format"),
    };
    let arms = handoff.store || handoff.load_served || handoff.sample_store;
    if arms && samples > 1 {
        match handoff.msaa_transfer_ok.or(derived_msaa) {
            Some(false) => out.fact(
                site::DEPTH_MSAA_TRANSFER,
                IneligibleReason::TargetMsaa,
                u64::from(samples),
                format!(
                    "msaa depth hand-off samples {samples} format {depth_name} \
                     cannot transfer per-sample"
                ),
            ),
            Some(true) => {}
            None => out.undecided_at(site::DEPTH_MSAA_TRANSFER, IneligibleReason::TargetMsaa),
        }
    }
    if arms {
        match handoff.transfer_ok.or(derived_transfer) {
            Some(false) => out.fact(
                site::DEPTH_LOAD,
                IneligibleReason::DepthLoad,
                u64::from(scene.depth_addr),
                format!(
                    "depth hand-off store {} load {} sample {} format cannot transfer",
                    handoff.store, handoff.load_served, handoff.sample_store
                ),
            ),
            Some(true) => {}
            None => out.undecided_at(site::DEPTH_LOAD, IneligibleReason::DepthLoad),
        }
    }
}

/// The target multisample judgement: an unknown guest mode
/// and a raw stored grid past the surface cap refuse from
/// the descriptor. Answers the sample count the scene
/// rasterises at, one where nothing draws, the pass is
/// depth-only or the surface is raw64.
fn extract_target_msaa(
    scene: &RenderScene,
    context: &ExtractionContext,
    depth_only: bool,
    draws_anything: bool,
    out: &mut ExtractedFacts,
) -> u32 {
    let Some(target) = scene.target.as_ref() else {
        return 1;
    };
    if !draws_anything || depth_only || raw64_color_format(target.format) {
        return 1;
    }
    let setting = match context.msaa_mode {
        MsaaMode::Native => Setting::Native,
        MsaaMode::Off => Setting::Off,
        MsaaMode::Force2 => Setting::Force2,
        MsaaMode::Force4 => Setting::Force4,
    };
    let Some(samples) = sample_count(target.multisample, target.msaa_downscale, setting) else {
        out.fact(
            site::TARGET_MSAA_UNKNOWN,
            IneligibleReason::TargetMsaa,
            u64::from(target.multisample),
            format!("multisample mode {} has no exact count", target.multisample),
        );
        return 1;
    };
    if samples > 1 && !target.msaa_downscale {
        let stored = StoredGrid::assemble(
            TargetGrid {
                width: target.width,
                height: target.height,
                guest_mode: target.multisample,
                downscale: target.msaa_downscale,
                raw64: false,
                setting,
            },
            draws_anything,
        );
        if let Err(refusal) = stored.judge_cap(MAX_SURFACE_EXTENT) {
            out.fact(
                site::TARGET_MSAA_RAW,
                IneligibleReason::TargetMsaa,
                refusal.detail,
                format!(
                    "raw msaa stored extent {}x{} past surface cap",
                    stored.width, stored.height
                ),
            );
        }
    }
    samples
}

/// One fragment blob's destination answers, decoded
/// once: whether it reads the destination colour and
/// the dual-source gates its lowering names. Both are
/// functions of the blob and the emission epoch alone,
/// where the gates' zero test reads the draw's own
/// data beside them. The dual plan recompiles the
/// fragment whole, so extraction and planning share
/// this one memo by blob identity and stand one
/// destination answer a draw from it, instead of each
/// decoding the same blob behind a memo of its own.
/// The memo holds the blob weakly, so a pointer answer
/// stands only while that allocation lives, and clears
/// whole at its cap rather than growing with every
/// program a run meets. The gates stand shared, so an
/// ask clones a handle, never the gate list whole.
struct DestAnswers {
    blob: std::sync::Weak<[u8]>,
    epoch: u64,
    reads_dest: bool,
    dual_gates: Option<std::sync::Arc<[(u32, u32, u8)]>>,
}

const DEST_ANSWERS_CAP: usize = 256;

static DEST_ANSWERS: std::sync::Mutex<Option<std::collections::HashMap<usize, DestAnswers>>> =
    std::sync::Mutex::new(None);
static DEST_ANSWERS_HITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DEST_ANSWERS_MISSES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Destination-answer memo standing for the summary
/// line: hits and misses whole.
pub(crate) fn dest_answers_counts() -> (u64, u64) {
    (
        DEST_ANSWERS_HITS.load(std::sync::atomic::Ordering::Relaxed),
        DEST_ANSWERS_MISSES.load(std::sync::atomic::Ordering::Relaxed),
    )
}

fn dest_answers(
    fprog: &std::sync::Arc<[u8]>,
) -> (bool, Option<std::sync::Arc<[(u32, u32, u8)]>>) {
    let epoch = vitars_shader::emission_epoch();
    let key = std::sync::Arc::as_ptr(fprog) as *const u8 as usize;
    {
        let held = DEST_ANSWERS.lock().unwrap_or_else(|why| why.into_inner());
        if let Some(entry) = held.as_ref().and_then(|held| held.get(&key)).filter(|entry| {
            entry.epoch == epoch
                && entry
                    .blob
                    .upgrade()
                    .is_some_and(|blob| std::sync::Arc::ptr_eq(&blob, fprog))
        }) {
            DEST_ANSWERS_HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return (entry.reads_dest, entry.dual_gates.clone());
        }
    }
    DEST_ANSWERS_MISSES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let answers = (
        vitars_shader::fragment_reads_dest_color(fprog),
        vitars_shader::fragment_dual_source_plan(fprog)
            .ok()
            .map(std::sync::Arc::from),
    );
    // An arm flip under the decode mixes spellings: the
    // answers stand for this draw alone, unmemoised.
    if vitars_shader::emission_epoch() == epoch {
        let mut held = DEST_ANSWERS.lock().unwrap_or_else(|why| why.into_inner());
        let held = held.get_or_insert_with(Default::default);
        if held.len() >= DEST_ANSWERS_CAP {
            held.clear();
        }
        held.insert(
            key,
            DestAnswers {
                blob: std::sync::Arc::downgrade(fprog),
                epoch,
                reads_dest: answers.0,
                dual_gates: answers.1.clone(),
            },
        );
    }
    answers
}

/// Whether every gate a dual-source plan names stands
/// zero in this draw's own data (its SA bank, or the
/// memory window the gate indexes): a gate whose bytes
/// the capture does not carry is not zero, so the
/// lowering does not fire on a guess.
fn gates_zero(gxp: &GxpRecompile, gates: Option<&[(u32, u32, u8)]>) -> bool {
    let Some(gates) = gates else {
        return false;
    };
    gates.iter().all(|&(source, byte, len)| {
        let range = byte as usize..(byte + u32::from(len)) as usize;
        let bytes = if source == vitars_shader::DUAL_GATE_UNIFORM {
            gxp.frag_sa.get(range)
        } else {
            gxp.frag_mem_windows
                .get(source as usize)
                .and_then(|(_, window)| window.get(range))
        };
        bytes.is_some_and(|bytes| bytes.iter().all(|value| *value == 0))
    })
}

/// Whether this draw's fragment reads the destination
/// colour, from the shared memo whole: planning's
/// fallback where no standing answer answers it.
pub(crate) fn reads_dest(fprog: &std::sync::Arc<[u8]>) -> bool {
    dest_answers(fprog).0
}

/// Whether this draw's fragment takes the dual-source
/// lowering, from the shared memo whole: planning's
/// fallback where no standing answer answers it.
pub(crate) fn dual_asked(gxp: &GxpRecompile) -> bool {
    let (_, gates) = dest_answers(&gxp.fprog);
    gates_zero(gxp, gates.as_deref())
}

/// One scene's destination answers by fragment blob:
/// extraction asks the dual answer and the standing
/// destination answer a draw, and the shared memo
/// behind them stands under a lock and a hash probe
/// a draw however many draws name the same program.
/// The answers stand fetched once a distinct blob a
/// scene here instead, and each draw still judges
/// its own bank's gate bytes whole beside them,
/// fresh banks included. A scene naming more
/// distinct blobs than the cache holds asks the
/// shared memo for the rest, as it stood. An
/// emission arm flipping under a fetch stands the
/// answers nowhere, as the memo spells.
#[derive(Default)]
struct DualGateCache {
    held: Vec<(
        std::sync::Arc<[u8]>,
        u64,
        bool,
        Option<std::sync::Arc<[(u32, u32, u8)]>>,
    )>,
}

const DUAL_GATE_CACHE_CAP: usize = 16;

impl DualGateCache {
    /// The destination answers one blob names whole:
    /// whether it reads the destination and the gates
    /// its dual-source plan stands under, fetched from
    /// the shared memo once a distinct blob a scene.
    fn answers(
        &mut self,
        fprog: &std::sync::Arc<[u8]>,
        epoch: u64,
    ) -> (bool, Option<std::sync::Arc<[(u32, u32, u8)]>>) {
        if let Some((_, _, reads_dest, gates)) = self
            .held
            .iter()
            .find(|(blob, held_epoch, _, _)| {
                *held_epoch == epoch && std::sync::Arc::ptr_eq(blob, fprog)
            })
        {
            return (*reads_dest, gates.clone());
        }
        let answers = dest_answers(fprog);
        if self.held.len() < DUAL_GATE_CACHE_CAP
            && vitars_shader::emission_epoch() == epoch
        {
            self.held
                .push((fprog.clone(), epoch, answers.0, answers.1.clone()));
        }
        answers
    }

    fn dual_asked(&mut self, gxp: &GxpRecompile, epoch: u64) -> bool {
        let (_, gates) = self.answers(&gxp.fprog, epoch);
        gates_zero(gxp, gates.as_deref())
    }

    /// One draw's destination answer from the standing
    /// blob answers beside its own gate bytes whole.
    fn answer(&mut self, gxp: &GxpRecompile) -> DestAnswer {
        let epoch = vitars_shader::emission_epoch();
        let (reads_dest, gates) = self.answers(&gxp.fprog, epoch);
        DestAnswer {
            epoch,
            reads_dest,
            dual_asked: gates_zero(gxp, gates.as_deref()),
        }
    }
}

/// One fragment blob's window-position answer, decoded
/// once: whether it reads the window position's x or y
/// or takes an explicit derivative, as the
/// internal-resolution gate asks it. The answer is a
/// function of the blob and the emission epoch alone -
/// it recompiles the fragment whole, so an arm flip can
/// move whether that recompile stands - and the gate
/// asks it per draw, so one memo by blob identity
/// answers every draw over the blob instead of decoding
/// it a draw. The memo holds the blob weakly, so a
/// pointer answer stands only while that allocation
/// lives, and clears whole at its cap rather than
/// growing with every program a run meets.
struct WindowAnswer {
    blob: std::sync::Weak<[u8]>,
    epoch: u64,
    reads: bool,
}

const WINDOW_ANSWERS_CAP: usize = 256;

static WINDOW_ANSWERS: std::sync::Mutex<Option<std::collections::HashMap<usize, WindowAnswer>>> =
    std::sync::Mutex::new(None);

/// Whether this draw's fragment reads the window
/// position or takes an explicit derivative, and
/// whether the memo answered it whole beside a decode:
/// the scale gate asks in its own order, after the
/// destination read and before the self-window scan, so
/// a draw the earlier arm already settles never asks
/// and a true answer still stops the gate at that draw.
pub(crate) fn reads_window_position(fprog: &std::sync::Arc<[u8]>) -> (bool, bool) {
    let epoch = vitars_shader::emission_epoch();
    let key = std::sync::Arc::as_ptr(fprog) as *const u8 as usize;
    {
        let held = WINDOW_ANSWERS
            .lock()
            .unwrap_or_else(|why| why.into_inner());
        if let Some(entry) = held.as_ref().and_then(|held| held.get(&key)).filter(|entry| {
            entry.epoch == epoch
                && entry
                    .blob
                    .upgrade()
                    .is_some_and(|blob| std::sync::Arc::ptr_eq(&blob, fprog))
        }) {
            return (entry.reads, true);
        }
    }
    let reads = vitars_shader::fragment_reads_window_position_or_derivative(fprog);
    // An arm flip under the decode mixes spellings: the
    // answer stands for this draw alone, unmemoised.
    if vitars_shader::emission_epoch() == epoch {
        let mut held = WINDOW_ANSWERS
            .lock()
            .unwrap_or_else(|why| why.into_inner());
        let held = held.get_or_insert_with(Default::default);
        if held.len() >= WINDOW_ANSWERS_CAP {
            held.clear();
        }
        held.insert(
            key,
            WindowAnswer {
                blob: std::sync::Arc::downgrade(fprog),
                epoch,
                reads,
            },
        );
    }
    (reads, false)
}

/// One shared attribute list's guest-attribute
/// spelling for the link, spelled once: the list is a
/// pure function of the guest attributes the vertex
/// program was created with, shared by every draw over
/// that program, so extraction spelling it a draw and
/// planning collecting it again beside the judgement
/// priced a constant list at every site. One memo by
/// attribute-list identity now answers every draw over
/// the list, in the declared order the renderer has
/// always spelled it. The memo holds the list weakly,
/// so a pointer answer stands only while that
/// allocation lives, and clears whole at its cap
/// rather than growing with every program a run meets,
/// as the destination and window memos beside it do.
struct GuestAttrSpelling {
    attributes: std::sync::Weak<[GxpAttr]>,
    spelled: std::sync::Arc<[(u32, u8, u8)]>,
}

const GUEST_ATTR_SPELLINGS_CAP: usize = 256;

static GUEST_ATTR_SPELLINGS: std::sync::Mutex<
    Option<std::collections::HashMap<usize, GuestAttrSpelling>>,
> = std::sync::Mutex::new(None);

/// The guest-attribute spelling `gxp` links under, and
/// whether a standing spelling answered it whole
/// beside a fresh spelling: a draw declaring no
/// attribute spells the empty list and allocates
/// nothing, as it stood.
pub(crate) fn guest_attr_spelling(
    gxp: &GxpRecompile,
) -> (std::sync::Arc<[(u32, u8, u8)]>, bool) {
    if gxp.attributes.is_empty() {
        return (std::sync::Arc::default(), false);
    }
    let key = std::sync::Arc::as_ptr(&gxp.attributes) as *const GxpAttr as usize;
    {
        let held = GUEST_ATTR_SPELLINGS
            .lock()
            .unwrap_or_else(|why| why.into_inner());
        if let Some(entry) = held.as_ref().and_then(|held| held.get(&key)).filter(|entry| {
            entry
                .attributes
                .upgrade()
                .is_some_and(|attributes| std::sync::Arc::ptr_eq(&attributes, &gxp.attributes))
        }) {
            return (entry.spelled.clone(), true);
        }
    }
    let spelled: std::sync::Arc<[(u32, u8, u8)]> = gxp
        .attributes
        .iter()
        .map(|attr| (u32::from(attr.reg_index), attr.gxm_format, attr.components))
        .collect();
    let mut held = GUEST_ATTR_SPELLINGS
        .lock()
        .unwrap_or_else(|why| why.into_inner());
    let held = held.get_or_insert_with(Default::default);
    if held.len() >= GUEST_ATTR_SPELLINGS_CAP {
        held.clear();
    }
    held.insert(
        key,
        GuestAttrSpelling {
            attributes: std::sync::Arc::downgrade(&gxp.attributes),
            spelled: spelled.clone(),
        },
    );
    (spelled, false)
}

/// The destination answer one draw stands under, stood
/// whole where it first asks and answered whole beside
/// it: the resource pricing asks a window draw first,
/// the draw's own sites ask beside it, and the count
/// names each shape so a log splits answers from asks.
/// The ask stands at the site that first needs it, so
/// the refusal sites and their ranks stand as they
/// stood.
fn dest_answer_at(
    dest: &mut [Option<DestAnswer>],
    gate_cache: &mut DualGateCache,
    out: &mut ExtractedFacts,
    index: usize,
    gxp: &GxpRecompile,
) -> DestAnswer {
    if let Some(answer) = dest[index] {
        out.dest_shared += 1;
        return answer;
    }
    out.dest_answers += 1;
    let answer = gate_cache.answer(gxp);
    dest[index] = Some(answer);
    answer
}

/// The units bound at exactly zero LOD bias alone, as
/// the proven draw-state key spells them for the link.
pub(crate) fn zero_bias_units(gxp: &GxpRecompile) -> u64 {
    let mut zero = 0u64;
    let mut biased = 0u64;
    for bound in gxp.textures.iter() {
        if bound.unit < 64 {
            if bound.lod_bias == 0.0 {
                zero |= 1u64 << bound.unit;
            } else {
                biased |= 1u64 << bound.unit;
            }
        }
    }
    zero & !biased
}

/// The store-window detail word, spelled as the proven
/// gate spells it: the validation class first, then the
/// captured and linked counts, the union span and the
/// windows themselves.
fn store_window_word(
    captured: &[(u32, std::sync::Arc<[u8]>)],
    linked: &[vitars_shader::module::MemWindow],
) -> String {
    let class = if captured.len() != linked.len() {
        "count-mismatch"
    } else if captured.iter().any(|(addr, _)| *addr == 0) {
        "addr-zero"
    } else if captured
        .iter()
        .any(|(addr, bytes)| addr % 4 != 0 || bytes.len() % 4 != 0)
    {
        "unaligned"
    } else if captured
        .iter()
        .zip(linked)
        .any(|((_, bytes), spec)| bytes.len() != spec.bytes as usize)
    {
        "length-mismatch"
    } else {
        "valid-no-mirror"
    };
    let (union, span) = if captured.is_empty() {
        ("none".to_string(), 0)
    } else {
        let lo = captured
            .iter()
            .map(|(addr, _)| u64::from(*addr))
            .min()
            .unwrap_or(0);
        let hi = captured
            .iter()
            .map(|(addr, bytes)| u64::from(*addr) + bytes.len() as u64)
            .max()
            .unwrap_or(0);
        (format!("{lo:#x}..{hi:#x}"), hi - lo)
    };
    let windows: Vec<String> = captured
        .iter()
        .take(8)
        .map(|(addr, bytes)| {
            format!(
                "{addr:#x}+{} a4 {} l4 {}",
                bytes.len(),
                addr % 4,
                bytes.len() % 4
            )
        })
        .collect();
    let linked_bytes: Vec<String> = linked
        .iter()
        .take(8)
        .map(|spec| spec.bytes.to_string())
        .collect();
    format!(
        "store windows class {class} captured {} linked {} union {union} span {span} \
         windows [{}] linked_bytes [{}]",
        captured.len(),
        linked.len(),
        windows.join(" "),
        linked_bytes.join(" ")
    )
}


/// The link inputs one scene's draws can differ in:
/// the program, patched and attribute allocations,
/// the blend mask word and fragment enable the
/// colour-mask spelling reads, the zero-bias units,
/// the destination answer's two arms, the depth-only
/// spelling and the emission epoch. The scene, target
/// kind, device and sample count stand fixed across
/// the scene whole, and which texture a unit binds
/// never reaches the link, so draws differing only
/// in their bound textures name one shape whole.
#[derive(PartialEq)]
struct LinkShapeKey {
    epoch: u64,
    vprog: (usize, usize),
    fprog: (usize, usize),
    patched: (usize, usize),
    attributes: (usize, usize),
    blend_mask: u8,
    fragment_enabled: bool,
    zero_bias_units: u64,
    dual_asked: bool,
    reads_dest: bool,
    depth_only: bool,
}

impl LinkShapeKey {
    fn of(gxp: &GxpRecompile, answer: DestAnswer, depth_only: bool) -> Self {
        Self {
            epoch: vitars_shader::emission_epoch(),
            vprog: arc_key(&gxp.vprog),
            fprog: arc_key(&gxp.fprog),
            patched: arc_key(&gxp.fprog_patched_vprog),
            attributes: arc_key(&gxp.attributes),
            blend_mask: gxp.blend_state[0],
            fragment_enabled: gxp.fragment_program_enabled,
            zero_bias_units: zero_bias_units(gxp),
            dual_asked: answer.dual_asked,
            reads_dest: answer.reads_dest,
            depth_only,
        }
    }
}

/// One scene's linked judgements by link shape: a
/// shape judged once answers every later draw naming
/// it whole beside that draw's own facts, where each
/// distinct bound texture re-judged the same link
/// through the global memos a draw.
#[derive(Default)]
struct LinkShapeCache {
    shapes: Vec<(LinkShapeKey, LinkedJudgement)>,
}

/// The judgement one draw stands under, stood whole
/// where it first asks and answered whole beside it:
/// the resource pricing asks a window draw first, the
/// draw's own sites ask beside it, a draw naming a
/// link shape the scene already judged shares that
/// judgement whole, and the count names each shape
/// so a log splits judgements from asks.
#[allow(clippy::too_many_arguments)]
fn judgement_at<'a>(
    linked: &'a mut [Option<LinkedJudgement>],
    link_shapes: &mut LinkShapeCache,
    out: &mut ExtractedFacts,
    index: usize,
    scene: &RenderScene,
    context: &ExtractionContext,
    depth_only: bool,
    samples: u32,
    gxp: &GxpRecompile,
    answer: DestAnswer,
) -> &'a LinkedJudgement {
    if linked[index].is_none() {
        if samples > 1 {
            // The link's multisampled-destination arm
            // reads the standing answer whole, where it
            // asked the memo beside the dual ask before.
            out.dest_shared += 1;
        }
        let key = LinkShapeKey::of(gxp, answer, depth_only);
        match link_shapes
            .shapes
            .iter()
            .find(|(held, _)| *held == key)
            .map(|(_, judgement)| judgement.clone())
        {
            Some(judgement) => {
                out.link_shared += 1;
                linked[index] = Some(judgement);
            }
            None => {
                out.link_judgements += 1;
                let judgement =
                    link_draw(scene, context, depth_only, samples, gxp, answer, out);
                link_shapes.shapes.push((key, judgement.clone()));
                linked[index] = Some(judgement);
            }
        }
    } else {
        out.link_shared += 1;
    }
    linked[index].as_ref().expect("judgement stands")
}

/// One draw linked under the options the proven planner
/// spells for its scene, memoised and judged whole:
/// extraction's link site and the resource pricing read
/// the same judgement, and planning asks it beside them
/// where its own spelling matches whole.
fn link_draw(
    scene: &RenderScene,
    context: &ExtractionContext,
    depth_only: bool,
    samples: u32,
    gxp: &GxpRecompile,
    answer: DestAnswer,
    out: &mut ExtractedFacts,
) -> LinkedJudgement {
    let device = context.device();
    let target = scene.target.as_ref();
    let raw64 = target.is_some_and(|target| raw64_color_format(target.format));
    let alpha_single = target.is_some_and(|target| alpha_single_candidate(target.format));
    let alpha_fix = target.is_some_and(|target| alpha_fix_candidate(target.format));
    let (guest_attrs, shared) = guest_attr_spelling(gxp);
    if shared {
        out.guest_attr_shared += 1;
    } else if !guest_attrs.is_empty() {
        out.guest_attr_allocs += 1;
        out.guest_attr_bytes +=
            (guest_attrs.len() * std::mem::size_of::<(u32, u8, u8)>()) as u64;
    }
    // A target storing no alpha lane masks a draw
    // writing that lane alone off whole, as planning
    // spells it; every other spelling stands as the
    // proven planner links it.
    let colour_masked_off = if gxp.fragment_program_enabled {
        let written = colour_write_mask(gxp.blend_state[0], true);
        written == 0 || (alpha_fix && written & 0x7 == 0)
    } else {
        true
    };
    linked_judgement(
        &gxp.vprog,
        &gxp.fprog,
        vitars_shader::LinkOptions {
            dual_source: device.dual_source_blend == Some(true) && !raw64 && answer.dual_asked,
            raw_units: 0,
            raw64_output: raw64 && !depth_only,
            dest_multisampled: samples > 1 && answer.reads_dest,
            guest_attrs,
            colour_output_masked_off: colour_masked_off,
            alpha_to_red: alpha_single && !depth_only,
            zero_bias_units: zero_bias_units(gxp),
            patched_against: (!gxp.fprog_patched_vprog.is_empty())
                .then(|| gxp.fprog_patched_vprog.clone()),
        },
    )
}

/// One draw fact or undecided family at its offset
/// from the draw's site base, recorded so an identical
/// later draw in the scene replays it at its own base
/// whole: the same families, details, words and ranks
/// the judgement itself would have spelled.
#[derive(Clone)]
enum DrawEvent {
    Fact {
        offset: u32,
        reason: IneligibleReason,
        detail: u64,
        word: String,
    },
    Undecided {
        offset: u32,
        reason: IneligibleReason,
    },
    // The bound-texture judgement stands undecided only
    // where no texture fact stands yet at its site.
    UndecidedIfNoTexture {
        offset: u32,
    },
}

impl DrawEvent {
    fn apply(&self, out: &mut ExtractedFacts, base: u32) {
        match self {
            DrawEvent::Fact {
                offset,
                reason,
                detail,
                word,
            } => out.fact(base + offset, *reason, *detail, word.clone()),
            DrawEvent::Undecided { offset, reason } => {
                out.undecided_at(base + offset, *reason)
            }
            DrawEvent::UndecidedIfNoTexture { offset } => {
                if out.facts.texture.is_none() {
                    out.undecided_at(base + offset, IneligibleReason::Texture);
                }
            }
        }
    }
}

fn draw_fact(
    out: &mut ExtractedFacts,
    events: &mut Vec<DrawEvent>,
    base: u32,
    rank: u32,
    reason: IneligibleReason,
    detail: u64,
    word: String,
) {
    events.push(DrawEvent::Fact {
        offset: rank - base,
        reason,
        detail,
        word: word.clone(),
    });
    out.fact(rank, reason, detail, word);
}

fn draw_undecided(
    out: &mut ExtractedFacts,
    events: &mut Vec<DrawEvent>,
    base: u32,
    rank: u32,
    reason: IneligibleReason,
) {
    events.push(DrawEvent::Undecided {
        offset: rank - base,
        reason,
    });
    out.undecided_at(rank, reason);
}

fn draw_past_limit(
    out: &mut ExtractedFacts,
    events: &mut Vec<DrawEvent>,
    base: u32,
    context: &ExtractionContext,
    rank: u32,
    reason: IneligibleReason,
    detail: u64,
    word: String,
) {
    if context.stated() {
        draw_fact(out, events, base, rank, reason, detail, word);
    } else {
        draw_undecided(out, events, base, rank, reason);
    }
}

/// Draw extraction standing for the summary line: one
/// judgement a distinct shape a scene, and the replays
/// beside it.
static EXTRACT_DRAW_HITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static EXTRACT_DRAW_MISSES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub(crate) fn extract_draw_counts() -> (u64, u64) {
    (
        EXTRACT_DRAW_HITS.load(std::sync::atomic::Ordering::Relaxed),
        EXTRACT_DRAW_MISSES.load(std::sync::atomic::Ordering::Relaxed),
    )
}

/// The identity one draw's extraction reads whole.
/// Programs and attributes stand shared by capture
/// design, so their allocations name them for the
/// scene's whole extraction. The SA bank and the
/// texture set stand fresh a draw on a real title,
/// so they name themselves by what extraction reads
/// of them: the dual-source gate answer the bank
/// spells, and each bound texture's descriptor words
/// whole. A draw naming memory windows keeps its
/// bank and window allocations in the identity,
/// where per-draw reach reads the bank's words
/// whole; windows stand on almost no program. The
/// index count names itself where the index bytes
/// mismatch it, and the index allocation and vertex
/// count name themselves only where a 32-bit stream stands
/// wider than the indexed-index limit, the one shape
/// whose submitted values extraction walks. Anything
/// else a draw carries (its uniforms past the dual
/// gates, its clip) extraction never reads.
#[derive(PartialEq)]
struct DrawKey {
    epoch: u64,
    no_gxp_index_count: u32,
    mvp: bool,
    gxp: Option<GxpKey>,
}

#[derive(PartialEq)]
struct GxpKey {
    vprog: (usize, usize),
    fprog: (usize, usize),
    patched: (usize, usize),
    dual_asked: bool,
    frag_sa: Option<(usize, usize)>,
    mem_windows: Vec<(u32, usize, usize)>,
    frag_mem_windows: Vec<(u32, usize, usize)>,
    frag_store_windows: Vec<(u32, usize, usize)>,
    attributes: (usize, usize),
    textures: Vec<BoundKey>,
    vertex_textures: Vec<BoundKey>,
    index_mismatch: Option<(usize, u32)>,
    indexed_limit: Option<((usize, usize), u32, usize)>,
    index_u32: bool,
    vertex_stride: u32,
    primitive: u32,
    cull_mode: u32,
    fragment_program_enabled: bool,
    blend_state: [u8; 7],
    viewport: [u32; 6],
    viewport_enable: u32,
    stencil: [u32; 14],
    two_sided: bool,
}

/// One bound texture as extraction reads it: the unit
/// and zero-bias answer beside the descriptor words
/// the shape, retained and format gates spell. The
/// texels themselves extraction never reads.
#[derive(Clone, Copy, PartialEq)]
struct BoundKey {
    unit: u8,
    lod_bias_zero: bool,
    key: u64,
    data_addr: u32,
    width: u32,
    height: u32,
    faces: u32,
    row_bytes: u32,
    base_format: u32,
    swizzle: u32,
    levels: u32,
    mip_filter: u32,
    addr_mode_u: u32,
    addr_mode_v: u32,
    lod_min: u32,
    texel: u8,
    gamma: bool,
    guest_bytes_unwritten: bool,
    min_filter_linear: bool,
    mag_filter_linear: bool,
    compressed: bool,
    planar_yuv: bool,
    raw_linear: Option<bool>,
    guest_mips: Option<(u32, usize)>,
}

fn bound_key(bound: &vitars_platform::gpu::GxpTex) -> BoundKey {
    let tex = &bound.tex;
    BoundKey {
        unit: bound.unit,
        lod_bias_zero: bound.lod_bias == 0.0,
        key: tex.key,
        data_addr: tex.data_addr,
        width: tex.width,
        height: tex.height,
        faces: tex.faces,
        row_bytes: tex.row_bytes,
        base_format: tex.base_format,
        swizzle: tex.swizzle,
        levels: tex.levels,
        mip_filter: tex.mip_filter,
        addr_mode_u: tex.addr_mode_u,
        addr_mode_v: tex.addr_mode_v,
        lod_min: tex.lod_min,
        texel: tex.texel as u8,
        gamma: tex.gamma,
        guest_bytes_unwritten: tex.guest_bytes_unwritten,
        min_filter_linear: tex.min_filter_linear,
        mag_filter_linear: tex.mag_filter_linear,
        compressed: tex.compressed.is_some(),
        planar_yuv: tex.planar_yuv.is_some(),
        raw_linear: tex
            .raw
            .as_ref()
            .map(|raw| raw.src_levels.iter().all(|level| !level.swizzled)),
        guest_mips: tex.guest_mips.as_ref().map(|mips| (mips.levels, mips.bytes)),
    }
}

/// Whether a standing bound key names this binding
/// whole, compared field for field where it stands:
/// gathering a fresh key beside it priced every
/// field twice a replay, the raw chain's linearity
/// scan included, where the standing key already
/// spells the answer the scan would gather. The
/// scan stands last, so a binding differing in any
/// plainer word never pays it.
#[inline(always)]
fn bound_matches(held: &BoundKey, bound: &vitars_platform::gpu::GxpTex) -> bool {
    let tex = &bound.tex;
    held.unit == bound.unit
        && held.lod_bias_zero == (bound.lod_bias == 0.0)
        && held.key == tex.key
        && held.data_addr == tex.data_addr
        && held.width == tex.width
        && held.height == tex.height
        && held.faces == tex.faces
        && held.row_bytes == tex.row_bytes
        && held.base_format == tex.base_format
        && held.swizzle == tex.swizzle
        && held.levels == tex.levels
        && held.mip_filter == tex.mip_filter
        && held.addr_mode_u == tex.addr_mode_u
        && held.addr_mode_v == tex.addr_mode_v
        && held.lod_min == tex.lod_min
        && held.texel == tex.texel as u8
        && held.gamma == tex.gamma
        && held.guest_bytes_unwritten == tex.guest_bytes_unwritten
        && held.min_filter_linear == tex.min_filter_linear
        && held.mag_filter_linear == tex.mag_filter_linear
        && held.compressed == tex.compressed.is_some()
        && held.planar_yuv == tex.planar_yuv.is_some()
        && held.guest_mips
            == tex
                .guest_mips
                .as_ref()
                .map(|mips| (mips.levels, mips.bytes))
        && held.raw_linear
            == tex
                .raw
                .as_ref()
                .map(|raw| raw.src_levels.iter().all(|level| !level.swizzled))
}

fn arc_key<T>(held: &std::sync::Arc<[T]>) -> (usize, usize) {
    (std::sync::Arc::as_ptr(held) as *const T as usize, held.len())
}

fn window_keys(windows: &[(u32, std::sync::Arc<[u8]>)]) -> Vec<(u32, usize, usize)> {
    windows
        .iter()
        .map(|(addr, bytes)| (*addr, arc_key(bytes).0, bytes.len()))
        .collect()
}

fn index_mismatch(gxp: &GxpRecompile) -> Option<(usize, u32)> {
    let index_bytes = if gxp.index_u32 { 4 } else { 2 };
    (gxp.indices.len() != gxp.index_count as usize * index_bytes)
        .then_some((gxp.indices.len(), gxp.index_count))
}

fn indexed_limit_key(
    gxp: &GxpRecompile,
    max_draw_indexed_index_value: u32,
) -> Option<((usize, usize), u32, usize)> {
    if !gxp.index_u32
        || gxp.vertex_stride == 0
        || primitive_multiple(gxp.primitive).is_none()
        || index_mismatch(gxp).is_some()
    {
        return None;
    }
    // The wide test multiplies first: a stream inside
    // the limit never pays the division for its count.
    let wide_at = (u64::from(max_draw_indexed_index_value) + 1) * u64::from(gxp.vertex_stride);
    (gxp.vertices.len() as u64 >= wide_at).then(|| {
        (
            arc_key(&gxp.indices),
            gxp.index_count,
            gxp.vertices.len() / gxp.vertex_stride as usize,
        )
    })
}

fn draw_key(
    draw: &GxmDraw,
    epoch: u64,
    dual_asked: bool,
    max_draw_indexed_index_value: u32,
) -> DrawKey {
    DrawKey {
        epoch,
        no_gxp_index_count: if draw.gxp.is_none() {
            draw.index_count
        } else {
            0
        },
        mvp: matches!(draw.space, DrawSpace::Mvp(_)),
        gxp: draw.gxp.as_ref().map(|gxp| GxpKey {
            vprog: arc_key(&gxp.vprog),
            fprog: arc_key(&gxp.fprog),
            patched: arc_key(&gxp.fprog_patched_vprog),
            dual_asked,
            frag_sa: (!gxp.mem_windows.is_empty()
                || !gxp.frag_mem_windows.is_empty()
                || !gxp.frag_store_windows.is_empty())
            .then(|| arc_key(&gxp.frag_sa)),
            mem_windows: window_keys(&gxp.mem_windows),
            frag_mem_windows: window_keys(&gxp.frag_mem_windows),
            frag_store_windows: window_keys(&gxp.frag_store_windows),
            attributes: arc_key(&gxp.attributes),
            textures: gxp.textures.iter().map(bound_key).collect(),
            vertex_textures: gxp.vertex_textures.iter().map(bound_key).collect(),
            index_mismatch: index_mismatch(gxp),
            indexed_limit: indexed_limit_key(gxp, max_draw_indexed_index_value),
            index_u32: gxp.index_u32,
            vertex_stride: gxp.vertex_stride,
            primitive: gxp.primitive,
            cull_mode: gxp.cull_mode,
            fragment_program_enabled: gxp.fragment_program_enabled,
            blend_state: gxp.blend_state,
            viewport: gxp.viewport.map(f32::to_bits),
            viewport_enable: gxp.viewport_enable,
            stencil: gxp.stencil,
            two_sided: gxp.two_sided,
        }),
    }
}

/// Whether a standing key names this draw whole,
/// compared field for field with no list gathered
/// beside it: a replaying draw allocates nothing
/// for its identity.
fn key_matches(
    key: &DrawKey,
    draw: &GxmDraw,
    epoch: u64,
    dual_asked: bool,
    max_draw_indexed_index_value: u32,
) -> bool {
    if key.epoch != epoch
        || key.mvp != matches!(draw.space, DrawSpace::Mvp(_))
        || key.no_gxp_index_count
            != if draw.gxp.is_none() {
                draw.index_count
            } else {
                0
            }
    {
        return false;
    }
    match (&key.gxp, draw.gxp.as_ref()) {
        (None, None) => true,
        (Some(held), Some(gxp)) => {
            held.vprog == arc_key(&gxp.vprog)
                && held.fprog == arc_key(&gxp.fprog)
                && held.patched == arc_key(&gxp.fprog_patched_vprog)
                && held.dual_asked == dual_asked
                && held.frag_sa
                    == (!gxp.mem_windows.is_empty()
                        || !gxp.frag_mem_windows.is_empty()
                        || !gxp.frag_store_windows.is_empty())
                    .then(|| arc_key(&gxp.frag_sa))
                && held.mem_windows.len() == gxp.mem_windows.len()
                && held
                    .mem_windows
                    .iter()
                    .zip(&gxp.mem_windows)
                    .all(|(held, (addr, bytes))| *held == (*addr, arc_key(bytes).0, bytes.len()))
                && held.frag_mem_windows.len() == gxp.frag_mem_windows.len()
                && held
                    .frag_mem_windows
                    .iter()
                    .zip(&gxp.frag_mem_windows)
                    .all(|(held, (addr, bytes))| *held == (*addr, arc_key(bytes).0, bytes.len()))
                && held.frag_store_windows.len() == gxp.frag_store_windows.len()
                && held
                    .frag_store_windows
                    .iter()
                    .zip(&gxp.frag_store_windows)
                    .all(|(held, (addr, bytes))| *held == (*addr, arc_key(bytes).0, bytes.len()))
                && held.attributes == arc_key(&gxp.attributes)
                && held.textures.len() == gxp.textures.len()
                && held
                    .textures
                    .iter()
                    .zip(gxp.textures.iter())
                    .all(|(held, bound)| bound_matches(held, bound))
                && held.vertex_textures.len() == gxp.vertex_textures.len()
                && held
                    .vertex_textures
                    .iter()
                    .zip(gxp.vertex_textures.iter())
                    .all(|(held, bound)| bound_matches(held, bound))
                && held.index_mismatch == index_mismatch(gxp)
                && held.indexed_limit == indexed_limit_key(gxp, max_draw_indexed_index_value)
                && held.index_u32 == gxp.index_u32
                && held.vertex_stride == gxp.vertex_stride
                && held.primitive == gxp.primitive
                && held.cull_mode == gxp.cull_mode
                && held.fragment_program_enabled == gxp.fragment_program_enabled
                && held.blend_state == gxp.blend_state
                && held.viewport == gxp.viewport.map(f32::to_bits)
                && held.viewport_enable == gxp.viewport_enable
                && held.stencil == gxp.stencil
                && held.two_sided == gxp.two_sided
        }
        _ => false,
    }
}

/// One word group gathered whole: each word
/// turned by its place beside the rest, so two
/// groups differing in one word differ in the
/// gather, and the fold beside it mixes once.
#[inline(always)]
fn gather_identity(words: &[u64]) -> u64 {
    let mut gathered = 0u64;
    for (at, word) in words.iter().enumerate() {
        gathered ^= word.rotate_left((at as u32 * 7) % 64);
    }
    gathered
}

/// One draw's identity mix under the epoch and
/// dual-gate answer the caller judged beside it:
/// the mix buckets the judged shapes so a scene of
/// distinct draws scans hashes, never keys whole,
/// and the answer stands in the key beside it.
/// Equal identities mix equal; the bucket's shapes
/// still prove equality whole at the lookup, so the
/// mix gathers each word group rotated into one
/// standing word avalanched once, where folding
/// every descriptor and state word whole priced
/// some fifty multiplies a draw for a bucket alone. A word the mix leaves out (a raw chain's
/// linearity, a guest mip count) can only stand two
/// shapes in one bucket, where the key beside it
/// still separates them whole.
fn draw_identity(
    draw: &GxmDraw,
    epoch: u64,
    dual_asked: bool,
    max_draw_indexed_index_value: u32,
) -> u64 {
    // One rotated xor a word group into the standing
    // gather, avalanched once at the end: a multiply
    // a group priced the bucket alone a draw, where
    // the key beside it still proves equality whole
    // and a collision only stands two shapes in one
    // bucket for that proof to separate.
    let mut hash = epoch ^ 0x9e37_79b9_7f4a_7c15;
    let mut gather = |word: u64, turn: u32| {
        hash ^= word.rotate_left(turn);
    };
    gather(
        u64::from(matches!(draw.space, DrawSpace::Mvp(_)))
            | u64::from(dual_asked) << 1,
        3,
    );
    let Some(gxp) = draw.gxp.as_ref() else {
        gather(u64::from(draw.index_count), 19);
        return hash.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    };
    let mut programs = 0u64;
    for held in [
        arc_key(&gxp.vprog),
        arc_key(&gxp.fprog),
        arc_key(&gxp.fprog_patched_vprog),
        arc_key(&gxp.attributes),
    ] {
        programs = programs.rotate_left(17) ^ (held.0 as u64) ^ (held.1 as u64).rotate_left(29);
    }
    if !gxp.mem_windows.is_empty()
        || !gxp.frag_mem_windows.is_empty()
        || !gxp.frag_store_windows.is_empty()
    {
        let held = arc_key(&gxp.frag_sa);
        programs ^= (held.0 as u64).rotate_left(41) ^ (held.1 as u64).rotate_left(53);
    }
    gather(programs, 7);
    let mut windows = 0u64;
    for list in [
        &gxp.mem_windows,
        &gxp.frag_mem_windows,
        &gxp.frag_store_windows,
    ] {
        windows = windows.rotate_left(11) ^ list.len() as u64;
        for (addr, bytes) in list {
            windows = windows.rotate_left(13)
                ^ u64::from(*addr)
                ^ (arc_key(bytes).0 as u64).rotate_left(23)
                ^ (bytes.len() as u64).rotate_left(37);
        }
    }
    gather(windows, 13);
    for (at, bound_list) in [&gxp.textures, &gxp.vertex_textures].into_iter().enumerate() {
        gather(bound_list.len() as u64, 17 + at as u32 * 6);
        for bound in bound_list.iter() {
            let tex = &bound.tex;
            gather(
                gather_identity(&[
                    tex.key,
                    u64::from(tex.data_addr),
                    u64::from(tex.width) | u64::from(tex.height) << 32,
                    u64::from(tex.faces) | u64::from(tex.row_bytes) << 32,
                    u64::from(tex.base_format) | u64::from(tex.swizzle) << 32,
                    u64::from(tex.levels) | u64::from(tex.mip_filter) << 32,
                    u64::from(tex.addr_mode_u) | u64::from(tex.addr_mode_v) << 32,
                    u64::from(tex.lod_min)
                        | u64::from(bound.unit) << 32
                        | u64::from(bound.lod_bias == 0.0) << 40
                        | u64::from(tex.texel as u8) << 48
                        | u64::from(tex.gamma) << 56
                        | u64::from(tex.guest_bytes_unwritten) << 57
                        | u64::from(tex.min_filter_linear) << 58
                        | u64::from(tex.mag_filter_linear) << 59
                        | u64::from(tex.compressed.is_some()) << 60
                        | u64::from(tex.planar_yuv.is_some()) << 61,
                ]),
                23 + at as u32 * 6,
            );
        }
    }
    gather(
        match index_mismatch(gxp) {
            Some((len, count)) => (len as u64) ^ u64::from(count).rotate_left(31),
            None => 0,
        },
        31,
    );
    gather(
        match indexed_limit_key(gxp, max_draw_indexed_index_value) {
            Some(((indices, len), count, vertex_count)) => {
                (indices as u64)
                    ^ (len as u64).rotate_left(17)
                    ^ u64::from(count).rotate_left(31)
                    ^ (vertex_count as u64).rotate_left(47)
            }
            None => 0,
        },
        37,
    );
    let mut blend = [0u8; 8];
    blend[..7].copy_from_slice(&gxp.blend_state);
    gather(
        gather_identity(&[
            u64::from(gxp.index_u32)
                | u64::from(gxp.vertex_stride) << 8
                | u64::from(gxp.primitive) << 40
                | u64::from(gxp.fragment_program_enabled) << 56
                | u64::from(gxp.two_sided) << 57,
            u64::from(gxp.cull_mode) | u64::from(gxp.viewport_enable) << 32,
            u64::from_le_bytes(blend),
        ]),
        41,
    );
    gather(
        gather_identity(&gxp.viewport.map(|word| u64::from(word.to_bits()))),
        47,
    );
    gather(gather_identity(&gxp.stencil.map(u64::from)), 53);
    hash ^= hash >> 29;
    hash.wrapping_mul(0xbf58_476d_1ce4_e5b9)
}

/// How many bindings in the scene name each texture
/// shape the format gate dedups against, counted once
/// where every bound texture scanned every draw.
type DedupCounts = vitars_platform::fasthash::FxHashMap<(u64, u32, u32, u32, u8, bool), u32>;

fn dedup_counts(scene: &RenderScene) -> DedupCounts {
    let mut counts = DedupCounts::default();
    for bound in scene
        .draws
        .iter()
        .filter_map(|draw| draw.gxp.as_ref())
        .flat_map(|gxp| gxp.textures.iter().chain(gxp.vertex_textures.iter()))
    {
        let tex = &bound.tex;
        *counts
            .entry((
                tex.key,
                tex.width,
                tex.height,
                tex.faces,
                tex.texel as u8,
                tex.gamma,
            ))
            .or_default() += 1;
    }
    counts
}

fn dedup_possible(dedup: &DedupCounts, tex: &vitars_platform::gpu::GxmTexture) -> bool {
    dedup
        .get(&(
            tex.key,
            tex.width,
            tex.height,
            tex.faces,
            tex.texel as u8,
            tex.gamma,
        ))
        .is_some_and(|count| *count > 1)
}

/// One effective draw's facts at its site ranks. Every
/// family the draw proves is recorded; the verdict keeps
/// the earliest site whole.
#[allow(clippy::too_many_arguments)]
fn extract_draw(
    scene: &RenderScene,
    context: &ExtractionContext,
    depth_only: bool,
    depth_has_stencil: Option<bool>,
    samples: u32,
    base: u32,
    index: usize,
    draw: &GxmDraw,
    linked: &mut [Option<LinkedJudgement>],
    dest: &mut [Option<DestAnswer>],
    link_shapes: &mut LinkShapeCache,
    gate_cache: &mut DualGateCache,
    out: &mut ExtractedFacts,
    events: &mut Vec<DrawEvent>,
    dedup: &DedupCounts,
) {
    let Some(gxp) = draw.gxp.as_ref() else {
        draw_fact(out, events, base,
            base,
            IneligibleReason::DrawWithoutGxp,
            u64::from(draw.index_count),
            format!("draw without gxp index_count {}", draw.index_count),
        );
        return;
    };
    let device = context.device();
    if primitive_multiple(gxp.primitive).is_none() {
        draw_fact(out, events, base,
            base + 1,
            IneligibleReason::Primitive,
            u64::from(gxp.primitive),
            format!("primitive {:#x}", gxp.primitive),
        );
    }
    if !gxp.frag_store_windows.is_empty() {
        let linked = vitars_shader::store_windows_for_fragment_blob(&gxp.fprog);
        draw_fact(out, events, base,
            base + 2,
            IneligibleReason::StoreWindow,
            u64::from(gxp.frag_store_windows[0].0),
            store_window_word(&gxp.frag_store_windows, &linked),
        );
    }
    if primitive_has_faces(gxp.primitive)
        && matches!(draw.space, DrawSpace::Mvp(_))
        && gxp.cull_mode > 2
    {
        draw_fact(out, events, base,
            base + 3,
            IneligibleReason::BlendState,
            u64::from(gxp.cull_mode),
            format!("cull mode {}", gxp.cull_mode),
        );
    }
    extract_stencil(depth_has_stencil, base, gxp, out, events);

    let target = scene.target.as_ref();
    let raw64 = target.is_some_and(|target| raw64_color_format(target.format));
    let answer = dest_answer_at(dest, gate_cache, out, index, gxp);
    let dual_unknown = answer.dual_asked && device.dual_source_blend.is_none() && !raw64;
    let judgement = judgement_at(
        linked,
        link_shapes,
        out,
        index,
        scene,
        context,
        depth_only,
        samples,
        gxp,
        answer,
    );
    match judgement.error() {
        Some(error) => {
            draw_fact(out, events, base,
                base + 5,
                IneligibleReason::LinkFailed,
                0,
                format!("link failed: {error}"),
            );
            // The families the link would have named stand
            // behind its refusal, undecided at their sites.
            for (offset, reason) in [
                (6, IneligibleReason::BlendState),
                (7, IneligibleReason::DestinationBlend),
                (9, IneligibleReason::MemoryWindow),
                (10, IneligibleReason::Attribute),
                (12, IneligibleReason::Texture),
                (13, IneligibleReason::VertexSampler),
                (15, IneligibleReason::ClipFixup),
            ] {
                draw_undecided(out, events, base, base + offset, reason);
            }
            if gxp
                .textures
                .iter()
                .chain(gxp.vertex_textures.iter())
                .any(|bound| bound.tex.addr_mode_u > 7 || bound.tex.addr_mode_v > 7)
            {
                draw_undecided(out, events, base, base + 23, IneligibleReason::SamplerState);
            }
        }
        None => extract_linked(
            scene,
            context,
            depth_only,
            samples,
            base,
            draw,
            gxp,
            judgement,
            judgement.linked().expect("linked stands"),
            dual_unknown,
            out,
            events,
            dedup,
        ),
    }
    if gxp.vertex_stride == 0 {
        draw_fact(out, events, base,
            base + 17,
            IneligibleReason::Attribute,
            0,
            "vertex stride 0".to_string(),
        );
    }
    let index_bytes = if gxp.index_u32 { 4 } else { 2 };
    if gxp.indices.len() != gxp.index_count as usize * index_bytes {
        draw_fact(out, events, base,
            base + 19,
            IneligibleReason::Index,
            u64::from(gxp.index_count),
            format!(
                "index bytes {} for index_count {} u32 {}",
                gxp.indices.len(),
                gxp.index_count,
                gxp.index_u32
            ),
        );
    } else if gxp.index_u32
        && gxp.vertex_stride != 0
        && let Some(multiple) = primitive_multiple(gxp.primitive)
    {
        // The submitted value never passes the zero
        // vertex, so only a stream wider than the limit
        // walks its whole primitives here.
        let vertex_count = gxp.vertices.len() / gxp.vertex_stride as usize;
        if vertex_count > device.max_draw_indexed_index_value as usize {
            let whole_count = gxp.index_count - gxp.index_count % multiple;
            let submitted =
                super::vertex::submitted_index_max(&gxp.indices, whole_count, vertex_count);
            if submitted > u64::from(device.max_draw_indexed_index_value) {
                draw_past_limit(out, events, base,
                    context,
                    base + 19,
                    IneligibleReason::Index,
                    submitted,
                    format!(
                        "index value {submitted} past device limit {} vertex_count {vertex_count} index_count {}",
                        device.max_draw_indexed_index_value, gxp.index_count
                    ),
                );
            }
        }
    }
    // The clamped-index arm decides whole: a 16-bit index
    // past the captured stream clamps to the zero vertex,
    // which a 16-bit spelling names wherever the stream
    // holds at most 65535 vertices, and past that count
    // every 16-bit index already stands inside the stream.
    if let Some(detail) = super::transform::viewport_refusal_detail(
        gxp.viewport_enable,
        &gxp.viewport,
        device.viewport_limits,
    ) {
        draw_fact(out, events, base,
            base + 24,
            IneligibleReason::Viewport,
            detail,
            format!("viewport {:?} enable {}", gxp.viewport, gxp.viewport_enable),
        );
    }
}

/// The linked draw's facts: blend, destination, store and
/// memory windows, attributes, sampler units and counts,
/// the clip assignment, SA ranges and bound textures, at
/// their proven sites.
#[allow(clippy::too_many_arguments)]
fn extract_linked(
    scene: &RenderScene,
    context: &ExtractionContext,
    depth_only: bool,
    samples: u32,
    base: u32,
    draw: &GxmDraw,
    gxp: &GxpRecompile,
    judgement: &LinkedJudgement,
    linked: &vitars_shader::LinkedProgram,
    dual_unknown: bool,
    out: &mut ExtractedFacts,
    events: &mut Vec<DrawEvent>,
    dedup: &DedupCounts,
) {
    let device = context.device();
    let target = scene.target.as_ref();
    let raw64 = target.is_some_and(|target| raw64_color_format(target.format));
    let alpha_single = target.is_some_and(|target| alpha_single_candidate(target.format));
    let alpha_fix = target.is_some_and(|target| alpha_fix_candidate(target.format));
    if judgement.f16 {
        match device.shader_float16 {
            Some(false) => draw_fact(out, events, base,
                base + 5,
                IneligibleReason::LinkFailed,
                0,
                "linked module enables f16".to_string(),
            ),
            Some(true) => {}
            None => draw_undecided(out, events, base, base + 5, IneligibleReason::LinkFailed),
        }
    }
    // Blend equation, after the link named any replacement.
    // A dual-source arm the stated device has not answered
    // could replace the equation whole, so an unspellable
    // code beside it stands undecided, never a fact.
    match judge_blend_spellable(
        gxp.blend_state,
        gxp.fragment_program_enabled,
        raw64,
        alpha_single,
        alpha_fix,
        linked.dual_source,
        linked.dest_blend.is_some(),
    ) {
        Ok(()) => {}
        Err(refusal) if dual_unknown => {
            let _ = refusal;
            draw_undecided(out, events, base, base + 6, IneligibleReason::BlendState);
        }
        Err(refusal) => draw_fact(out, events, base,
            base + 6,
            IneligibleReason::BlendState,
            refusal.detail,
            format!("blend state {:?}", gxp.blend_state),
        ),
    }
    let written = target_write_mask(
        gxp.blend_state[0],
        gxp.fragment_program_enabled,
        alpha_single,
        alpha_fix,
    );
    let fragment_elided = judgement.fragment_elided(depth_only, written);
    // The destination spelling the sampler counts judge
    // beside: a copy stands one sampled image in the
    // fragment stage, the in-place spelling an input
    // attachment instead. Certain where every spelling
    // left standing copies, possible where one might.
    let mut dest_sampled_certain = false;
    let mut dest_sampled_possible = false;
    if depth_only && linked.reads_dest_color && !fragment_elided {
        dest_sampled_certain = true;
        dest_sampled_possible = true;
        if dual_unknown {
            draw_undecided(out, events, base, base + 7, IneligibleReason::DestinationBlend);
        } else {
            draw_fact(out, events, base,
                base + 7,
                IneligibleReason::DestinationBlend,
                u64::from(scene.depth_addr),
                "depth-only draw reads the destination colour".to_string(),
            );
        }
    } else if linked.reads_dest_color && !fragment_elided && !linked.dual_source {
        // The in-place spelling where the gate allows
        // it whole - one, two or four samples over a
        // resolved picture or a raw grid alike, a
        // blending kind, the knob on, the format
        // carrying input attachment beside exactly the
        // uses that shape's attachment image is created
        // with at this count, and the descriptor limits
        // binding one - else the copy, which asks the
        // colour format to sample and transfer both
        // ways. A raw grid is a multisample guest mode
        // without the downscale; a forced count over a
        // single-sample target resolves in-pass
        // whatever the downscale bit spells.
        let (kind, kind_name) = target.map_or((0, "R8G8B8A8_UNORM"), |target| {
            colour_kind(target.format, target.gamma)
        });
        let colour_facts = device.colour_formats[kind];
        let limits_carry = device.max_per_stage_input_attachments >= 1
            && device.max_set_input_attachments >= 1;
        let raw_grid = samples > 1
            && target.is_some_and(|target| target.multisample != 0 && !target.msaa_downscale);
        let dest_counts = if raw_grid {
            colour_facts.dest_input_raw_counts
        } else {
            colour_facts.dest_input_counts
        };
        let in_place_certain = matches!(samples, 1 | 2 | 4)
            && colour_facts
                .attachment_counts
                .is_some_and(|counts| counts & (1 << samples) != 0)
            && !raw64
            && context.dest_input_enabled == Some(true)
            && dest_counts.is_some_and(|counts| counts & (1 << samples) != 0)
            && limits_carry;
        let in_place_possible = matches!(samples, 1 | 2 | 4)
            && colour_facts
                .attachment_counts
                .is_none_or(|counts| counts & (1 << samples) != 0)
            && !raw64
            && context.dest_input_enabled != Some(false)
            && dest_counts.is_none_or(|counts| counts & (1 << samples) != 0)
            && limits_carry;
        dest_sampled_certain = !in_place_possible && !dual_unknown;
        dest_sampled_possible = !in_place_certain || dual_unknown;
        if samples > 1 && device.sample_rate_shading == Some(false) {
            draw_fact(out, events, base,
                base + 7,
                IneligibleReason::DestinationBlend,
                u64::from(samples),
                "multisampled destination read needs sample-rate shading".to_string(),
            );
        } else if samples > 1 && device.sample_rate_shading.is_none() {
            draw_undecided(out, events, base, base + 7, IneligibleReason::DestinationBlend);
        } else {
            let copy_ok = colour_facts
                .features
                .map(|features| features.sampled && features.transfer_dst && features.transfer_src);
            match copy_ok {
                Some(true) => {}
                Some(false) if in_place_certain => {}
                Some(false) if in_place_possible => {
                    draw_undecided(out, events, base, base + 7, IneligibleReason::DestinationBlend)
                }
                Some(false) => draw_fact(out, events, base,
                    base + 7,
                    IneligibleReason::DestinationBlend,
                    kind as u64,
                    format!(
                        "colour format {kind_name} cannot be sampled and copied \
                         for a destination read"
                    ),
                ),
                None if in_place_certain => {}
                None => draw_undecided(out, events, base, base + 7, IneligibleReason::DestinationBlend),
            }
        }
    } else if linked.reads_dest_color && !fragment_elided {
        // A dual-source reader's destination binding
        // spells as the scene's spelling stands, which
        // extraction does not state: sampled where no
        // reader takes the in-place spelling whole.
        dest_sampled_possible = true;
    }
    if gxp.frag_store_windows.is_empty() && !linked.fragment_bindings.store_windows.is_empty() {
        draw_fact(out, events, base,
            base + 8,
            IneligibleReason::StoreWindow,
            linked.fragment_bindings.store_windows.len() as u64,
            store_window_word(
                &gxp.frag_store_windows,
                &linked.fragment_bindings.store_windows,
            ),
        );
    }
    for (stage, spec, captured) in [
        (
            0usize,
            &linked.vertex_bindings.mem_windows,
            &gxp.mem_windows,
        ),
        (
            1,
            &linked.fragment_bindings.mem_windows,
            &gxp.frag_mem_windows,
        ),
    ] {
        extract_windows(scene, context, samples, base, stage, spec, captured, gxp, out, events);
    }
    for attr in &linked.vertex_bindings.attributes {
        if attr.location >= device.max_vertex_input_attributes {
            draw_past_limit(out, events, base,
                context,
                base + 10,
                IneligibleReason::Attribute,
                u64::from(attr.location),
                format!(
                    "attribute location {} past device limit {}",
                    attr.location, device.max_vertex_input_attributes
                ),
            );
        }
        if let Some(guest) = gxp
            .attributes
            .iter()
            .find(|guest| u32::from(guest.reg_index) == attr.base_lane)
            && guest.gxm_format > 10
        {
            draw_fact(out, events, base,
                base + 10,
                IneligibleReason::Attribute,
                u64::from(guest.gxm_format),
                format!(
                    "attribute format {} at lane {}",
                    guest.gxm_format, attr.base_lane
                ),
            );
        }
    }
    if linked.vertex_bindings.attributes.len() as u32 > device.max_vertex_input_attributes {
        draw_past_limit(out, events, base,
            context,
            base + 11,
            IneligibleReason::ResourceLimit,
            linked.vertex_bindings.attributes.len() as u64,
            format!(
                "attributes {} past device limit {}",
                linked.vertex_bindings.attributes.len(),
                device.max_vertex_input_attributes
            ),
        );
    }
    // The packed vertex row: native where the device
    // fetches the guest format, repacked to four lanes
    // where it cannot, so the row stands inside the
    // attribute count's sixteen bytes a lane plus the
    // zero vertex's tail. Inside the stated stride and
    // offset limits that bound decides the family;
    // past them the packing itself could still fit and
    // the bound stands undecided.
    let packed_bound = (linked.vertex_bindings.attributes.len().max(1) as u32) * 16 + 16;
    if packed_bound > device.max_vertex_input_binding_stride
        || packed_bound > device.max_vertex_input_attribute_offset
    {
        draw_undecided(out, events, base, base + 11, IneligibleReason::ResourceLimit);
    }
    for binding in &linked.fragment_bindings.samplers {
        if binding.raw || (binding.coords >= 3 && !binding.cube) {
            draw_fact(out, events, base,
                base + 12,
                IneligibleReason::Texture,
                u64::from(binding.unit),
                format!(
                    "binding unit {} raw {} coords {} cube {}",
                    binding.unit, binding.raw, binding.coords, binding.cube
                ),
            );
        }
    }
    for binding in &linked.vertex_bindings.samplers {
        if binding.raw || (binding.coords >= 3 && !binding.cube) {
            draw_fact(out, events, base,
                base + 13,
                IneligibleReason::VertexSampler,
                u64::from(binding.unit),
                format!(
                    "binding unit {} raw {} coords {} cube {}",
                    binding.unit, binding.raw, binding.coords, binding.cube
                ),
            );
        }
    }
    let fragment_samplers = linked.fragment_bindings.samplers.len() as u32;
    let vertex_samplers = linked.vertex_bindings.samplers.len() as u32;
    let sampler_limits = (
        device.max_per_stage_samplers,
        device.max_per_stage_sampled_images,
        device.max_set_samplers,
        device.max_set_sampled_images,
    );
    let uniform_short =
        device.max_per_stage_uniform_buffers < 2 || device.max_set_uniform_buffers < 1;
    if uniform_short
        || !sampler_counts_stand(
            fragment_samplers,
            vertex_samplers,
            dest_sampled_certain,
            sampler_limits,
        )
    {
        draw_past_limit(out, events, base,
            context,
            base + 14,
            IneligibleReason::ResourceLimit,
            u64::from(fragment_samplers + vertex_samplers),
            format!(
                "samplers fragment {fragment_samplers} vertex {vertex_samplers} \
                 per-stage {} set {} dest-sampled {} stage-sampled {}",
                device.max_per_stage_samplers,
                device.max_set_samplers,
                u32::from(dest_sampled_certain),
                device.max_per_stage_sampled_images
            ),
        );
    } else if dest_sampled_possible
        && !sampler_counts_stand(fragment_samplers, vertex_samplers, true, sampler_limits)
    {
        // The copy spelling alone stands past the stage
        // limit and extraction does not state which
        // spelling the scene takes: undecided whole,
        // never a guessed refusal.
        draw_undecided(out, events, base, base + 14, IneligibleReason::ResourceLimit);
    }
    // The clip assignment the linker spells: the proven
    // fixup wraps the first and leaves a repeated one as
    // written, so only a missing assignment refuses.
    if !judgement.clip_wrapped {
        let count = judgement.clip_assignments;
        draw_fact(out, events, base,
            base + 15,
            IneligibleReason::ClipFixup,
            count as u64,
            format!("clip assignments {count}, none in the linker spelling to wrap"),
        );
    }
    for lanes in [
        linked.vertex_bindings.sa_lane_count,
        linked.fragment_bindings.sa_lane_count,
    ] {
        let range = u64::from(lanes.div_ceil(4)) * 16;
        if range > u64::from(device.max_uniform_buffer_range) {
            draw_past_limit(out, events, base,
                context,
                base + 21,
                IneligibleReason::ResourceLimit,
                range,
                format!(
                    "uniform range {range} past device limit {}",
                    device.max_uniform_buffer_range
                ),
            );
        }
    }
    // Bound textures the declared units fetch: an unbound
    // unit binds the zero texel and decides whole; a bound
    // one's shape, dimension limits, format features and
    // image answer decide where the caller states its
    // device, its retained claim where it states its
    // store, and an address mode past the guest's eight
    // refuses after the shape.
    for (vertex, declared, bound_list) in [
        (false, &linked.fragment_bindings.samplers, &gxp.textures),
        (true, &linked.vertex_bindings.samplers, &gxp.vertex_textures),
    ] {
        for binding in declared {
            let Some(bound) = bound_list.iter().find(|bound| bound.unit == binding.unit) else {
                continue;
            };
            extract_bound_texture(
                scene,
                context,
                &device,
                base,
                binding.cube && binding.coords >= 3,
                vertex,
                samples,
                &bound.tex,
                out,
                events,
                dedup_possible(dedup, &bound.tex),
            );
        }
    }
    let _ = draw;
}


/// One stage's memory windows judged whole at their
/// proven sites: the capture count against the link, a
/// window over the scene's own colour or depth surface,
/// a window over an earlier surface filling, drawing
/// stale or refusing as the proven chain judges it, the
/// storage descriptor limits, and the packed block
/// against the binding range its kind allows. Where the
/// caller did not state the earlier store whole, a
/// window meeting nothing stated stands undecided
/// beside the facts it proved.
#[allow(clippy::too_many_arguments)]
fn extract_windows(
    scene: &RenderScene,
    context: &ExtractionContext,
    samples: u32,
    base: u32,
    stage: usize,
    spec: &[vitars_shader::module::MemWindow],
    captured: &[(u32, std::sync::Arc<[u8]>)],
    gxp: &GxpRecompile,
    out: &mut ExtractedFacts,
    events: &mut Vec<DrawEvent>,
) {
    if spec.is_empty() {
        return;
    }
    if spec.len() != captured.len() {
        draw_fact(out, events, base,
            base + 9,
            IneligibleReason::MemoryWindow,
            captured.len() as u64,
            format!(
                "stage {stage} link declares {} window(s), capture carried {}",
                spec.len(),
                captured.len()
            ),
        );
        return;
    }
    let device = context.device();
    let extent = scene
        .target
        .as_ref()
        .map(|target| (target.width, target.height))
        .or_else(|| depth_only_extent(scene));
    let own_colour = own_colour_key(scene);
    let own_planes = own_plane_ranges(scene, extent, samples);
    let set_aligned = captured.iter().all(|window| window.0 % 4 == 0);
    let mut undecided = false;
    for window in captured {
        // A window over this scene's own colour or depth
        // surface reads pixels the GPU holds, not the
        // captured guest bytes; no fill can supply a pass
        // still in flight, so it refuses whole.
        let own = own_colour.is_some_and(|key| window_meets(window, key.addr, key.bytes()))
            || own_planes
                .iter()
                .any(|&(addr, bytes)| window_meets(window, addr, bytes));
        if own {
            draw_fact(out, events, base,
                base + 20,
                IneligibleReason::MemoryWindow,
                u64::from(window.0),
                format!(
                    "stage {stage} window {:#x}+{} overlaps own target {:#x} depth {:#x} \
                     stencil {:#x}",
                    window.0,
                    window.1.len(),
                    own_colour.map_or(0, |key| key.addr),
                    scene.depth_addr,
                    scene.stencil_addr
                ),
            );
            continue;
        }
        // Earlier surfaces: a depth plane refuses whole, a
        // colour surface fills where every surface the
        // window meets stands in the identity layout and
        // a copy spells its tight rows whole, a standing
        // raw64 surface fills from its readback, and any
        // other meeting refuses rather than binding stale
        // bytes. A superseded raw64 surface alone draws
        // the captured bytes, as the proven chain does.
        // The plane writers state the same ranges
        // whole where they stand; counting both would
        // double every claim.
        let depth_claims = match context.earlier_depth_planes {
            Some(planes) if !planes.is_empty() => planes
                .iter()
                .flat_map(|plane| plane.ranges)
                .filter(|&(addr, bytes)| window_meets(window, addr, bytes))
                .count(),
            _ => context
                .earlier_depth_ranges
                .map(|ranges| {
                    ranges
                        .iter()
                        .filter(|&&(addr, bytes)| window_meets(window, addr, bytes))
                        .count()
                })
                .unwrap_or(0),
        };
        let touching: Vec<&EarlierColourSurface> = context
            .earlier_colour
            .map(|earlier| {
                earlier
                    .iter()
                    .filter(|surface| window_meets(window, surface.addr, surface.bytes()))
                    .collect()
            })
            .unwrap_or_default();
        let colour_claims = touching
            .iter()
            .filter(|surface| !raw64_color_format(surface.format))
            .count();
        let gpu_fill = if depth_claims == 0 && !touching.is_empty() && set_aligned {
            let fillable: Option<Vec<FillSurface>> = touching
                .iter()
                .map(|surface| {
                    (surface.standing && encode_identity(surface)).then_some(FillSurface {
                        addr: surface.addr,
                        width: surface.width,
                        height: surface.height,
                        stride_px: surface.stride_px,
                        guest_bpp: if raw64_color_format(surface.format) {
                            8
                        } else {
                            4
                        },
                    })
                })
                .collect();
            fillable.and_then(|surfaces| {
                judge_window_fill(window.0, window.1.len() as u64, &surfaces).ok()
            })
        } else {
            None
        };
        if gpu_fill.is_some() {
            // The fill lands at the window's packed
            // placement; a destination no copy aligns
            // refuses whole, as planning judges it.
            let eight_byte = touching
                .iter()
                .any(|surface| raw64_color_format(surface.format));
            if !fill_destination_aligns(spec, captured, window, eight_byte) {
                draw_fact(out, events, base,
                    base + 20,
                    IneligibleReason::MemoryWindow,
                    u64::from(window.0),
                    format!(
                        "stage {stage} window {:#x}+{} fill destination does not align",
                        window.0,
                        window.1.len()
                    ),
                );
            }
            continue;
        }
        if depth_claims > 0 || colour_claims > 0 {
            let class = if depth_claims > 0 { "depth" } else { "colour" };
            // The full plane-writer detail past the
            // class and claim counts, as the proven
            // chain logs it: each claiming plane range
            // whole with its delta and writer, each
            // claiming colour surface with its standing
            // and delta, four apiece. A range stated
            // without its writer names that instead of
            // inventing one.
            let mut planes: Vec<String> = Vec::new();
            if let Some(stated) = context.earlier_depth_planes.filter(|planes| !planes.is_empty()) {
                for plane in stated {
                    for &(addr, bytes) in &plane.ranges {
                        if window_meets(window, addr, bytes) && planes.len() < 4 {
                            planes.push(format!(
                                "[range {addr:#x}+{bytes} delta {} depth {:#x} \
                                 stencil {:#x} colour {:#x} {}x{} scale {}x{}]",
                                i64::from(window.0) - i64::from(addr),
                                plane.depth_addr,
                                plane.stencil_addr,
                                plane.colour_addr,
                                plane.width,
                                plane.height,
                                plane.scale_x,
                                plane.scale_y
                            ));
                        }
                    }
                }
            } else if let Some(ranges) = context.earlier_depth_ranges {
                for &(addr, bytes) in ranges {
                    if window_meets(window, addr, bytes) && planes.len() < 4 {
                        planes.push(format!(
                            "[range {addr:#x}+{bytes} delta {} writer unstated]",
                            i64::from(window.0) - i64::from(addr)
                        ));
                    }
                }
            }
            let colour: Vec<String> = touching
                .iter()
                .filter(|surface| !raw64_color_format(surface.format))
                .take(4)
                .map(|surface| {
                    format!(
                        "[[{:#x} {}x{} stride {} format {:#x} gamma {}] \
                         standing {} delta {}]",
                        surface.addr,
                        surface.width,
                        surface.height,
                        surface.stride_px,
                        surface.format,
                        surface.gamma,
                        surface.standing,
                        i64::from(window.0) - i64::from(surface.addr)
                    )
                })
                .collect();
            draw_fact(out, events, base,
                base + 20,
                IneligibleReason::MemoryWindow,
                u64::from(window.0),
                format!(
                    "chain window {:#x}+{} overlaps earlier {class} surface \
                     depth-claims {depth_claims} [{}] colour-claims {colour_claims} [{}]",
                    window.0,
                    window.1.len(),
                    planes.join(" "),
                    colour.join(" ")
                ),
            );
            continue;
        }
        if !context.store_complete
            || context.earlier_colour.is_none()
            || (context.earlier_depth_ranges.is_none()
                && context.earlier_depth_planes.is_none())
        {
            undecided = true;
        }
    }
    // The packed block against its binding range: a
    // fixed block at its declared bind bytes, a per-draw
    // block at its reach spans, the fill alignment word
    // a span could add standing between the two lengths
    // where only it crosses the range.
    let storage = vitars_shader::module::mem_window_storage(spec);
    if storage
        && (device.max_per_stage_storage_buffers < 1 || device.max_set_storage_buffers < 1)
    {
        draw_past_limit(out, events, base,
            context,
            base + 20,
            IneligibleReason::ResourceLimit,
            u64::from(device.max_per_stage_storage_buffers),
            format!(
                "stage {stage} storage window, device storage descriptors \
                 per-stage {} set {}",
                device.max_per_stage_storage_buffers, device.max_set_storage_buffers
            ),
        );
    }
    let max_bytes = u64::from(if storage {
        device.max_storage_buffer_range
    } else {
        device.max_uniform_buffer_range
    });
    let (len_min, len_max) = window_block_lengths(spec, captured, gxp, extent.unwrap_or((0, 0)));
    let word = format!(
        "stage {stage} {} window(s) declared {:?} bytes storage {storage} \
         past {max_bytes}-byte binding range",
        spec.len(),
        spec.iter().map(|window| window.bytes).collect::<Vec<_>>()
    );
    if len_min > max_bytes {
        draw_past_limit(out, events, base,
            context,
            base + 20,
            IneligibleReason::MemoryWindow,
            len_min,
            word,
        );
    } else if len_max > max_bytes {
        undecided = true;
    }
    if undecided {
        draw_undecided(out, events, base, base + 20, IneligibleReason::MemoryWindow);
    }
}

/// One window block's packed lengths: without and with
/// the alignment word an eight-byte fill could add a
/// span, as packing spells them. A fixed block stands
/// at one length either way.
fn window_block_lengths(
    spec: &[vitars_shader::module::MemWindow],
    captured: &[(u32, std::sync::Arc<[u8]>)],
    gxp: &GxpRecompile,
    extent: (u32, u32),
) -> (u64, u64) {
    if !vitars_shader::module::mem_window_per_draw(spec) {
        let len = vitars_shader::module::mem_window_bind_bytes(spec);
        return (len, len);
    }
    let addrs: Vec<u32> = captured.iter().map(|(addr, _)| *addr).collect();
    let extents =
        vitars_shader::reach::per_draw_extents(&gxp.fprog, spec, &gxp.frag_sa, &addrs, extent);
    let (spans, _) = vitars_platform::gpu::per_draw_window_spans(&addrs, &extents);
    let mut word = captured.len() as u64 * 4;
    for &(start, end) in &spans {
        word += (end - start).div_ceil(4).div_ceil(4) * 4;
    }
    (word * 4, (word + spans.len() as u64) * 4)
}

/// Whether a fill into one window lands aligned at its
/// packed placement at the texel width the fill copies:
/// a fixed block's placement stands as declared, and a
/// per-draw span takes the alignment word packing adds
/// for an eight-byte fill.
fn fill_destination_aligns(
    spec: &[vitars_shader::module::MemWindow],
    captured: &[(u32, std::sync::Arc<[u8]>)],
    window: &(u32, std::sync::Arc<[u8]>),
    eight_byte_fill: bool,
) -> bool {
    if !eight_byte_fill || vitars_shader::module::mem_window_per_draw(spec) {
        // A four-byte fill lands on the word grid every
        // placement spells, and a per-draw span takes
        // one padding word aligning an eight-byte fill
        // wherever it starts.
        return true;
    }
    let Some(at) = captured
        .iter()
        .position(|held| held.0 == window.0 && std::sync::Arc::ptr_eq(&held.1, &window.1))
    else {
        return true;
    };
    let place = vitars_shader::module::mem_window_placements(spec)[at];
    (u64::from(place.first_word) * 4).is_multiple_of(8)
}


/// One guest chain's facts at their sites: each pass
/// extracted against the surfaces the earlier passes
/// wrote - colour standing for the seed and the window
/// fill, depth plane ranges, the depth store a load
/// resolves against - with its disposition judged from
/// the chain whole and the store before the chain as
/// the caller states it in the context: stated whole
/// (`store_complete`), a fact only a pre-chain surface
/// proves decides and an absence decides beside it;
/// unstated, an absence only that store could prove
/// stands undecided. The first refusing pass in guest
/// order answers, past the chain-shape facts the
/// composition itself spells: a refusing disposition, no
/// drawn pass, and a trailing pass naming another
/// surface or none.
pub fn extract_chain(scenes: &[RenderScene], context: &ExtractionContext) -> ExtractedFacts {
    let reads = colour_read_flags(scenes);
    let dispositions: Vec<Option<PassDisposition>> = scenes
        .iter()
        .enumerate()
        .map(|(at, scene)| {
            chain_pass_disposition(scene, context.retain_depth_sample, reads[at], context.zls_on)
        })
        .collect();
    let mut earlier_colour: Vec<EarlierColourSurface> =
        context.earlier_colour.map_or_else(Vec::new, <[_]>::to_vec);
    let mut chain_colour: Vec<EarlierColourSurface> = Vec::new();
    let mut earlier_depth_ranges: Vec<(u32, u64)> =
        context.earlier_depth_ranges.map_or_else(Vec::new, <[_]>::to_vec);
    let mut earlier_depth_planes: Vec<EarlierDepthPlane> = context
        .earlier_depth_planes
        .map_or_else(Vec::new, <[_]>::to_vec);
    if earlier_depth_ranges.is_empty() {
        earlier_depth_ranges = earlier_depth_planes
            .iter()
            .flat_map(|plane| plane.ranges)
            .filter(|&(addr, bytes)| addr != 0 && bytes > 0)
            .collect();
    }
    let mut retained_depth: Vec<RetainedDepthSurface> =
        context.retained_depth.map_or_else(Vec::new, <[_]>::to_vec);
    let mut chain = ExtractedFacts::default();
    let mut refusing: Option<ExtractedFacts> = None;
    for (at, scene) in scenes.iter().enumerate() {
        let pass_context = ExtractionContext {
            earlier_colour: Some(&earlier_colour),
            chain_colour: Some(&chain_colour),
            earlier_depth_ranges: Some(&earlier_depth_ranges),
            earlier_depth_planes: Some(&earlier_depth_planes),
            retained_depth: Some(&retained_depth),
            disposition: dispositions[at],
            store_complete: context.store_complete,
            ..*context
        };
        let extracted = extract(scene, &pass_context);
        chain.undecided = chain.undecided.union(extracted.undecided);
        if refusing.is_none() && extracted.reason().is_some() {
            refusing = Some(extracted);
        }
        // The surfaces this pass leaves standing for the
        // later passes, where it records at all: a drawn
        // or clear pass writes its colour surface and
        // names its depth planes, a skipped pass writes
        // nothing, and a refusing pass ends the chain
        // either way.
        let records = dispositions[at].is_none_or(|disposition| disposition.records());
        if records {
            if let Some(key) = own_colour_key(scene) {
                let surface = EarlierColourSurface {
                    addr: key.addr,
                    width: key.width,
                    height: key.height,
                    stride_px: key.stride_px,
                    format: key.format,
                    gamma: key.gamma,
                    standing: true,
                    chain_written: true,
                    claims: true,
                };
                earlier_colour.push(surface);
                chain_colour.push(surface);
            }
            let extent = scene
                .target
                .as_ref()
                .map(|target| (target.width, target.height))
                .or_else(|| depth_only_extent(scene));
            let samples = match scene.target.as_ref() {
                Some(target) if !target.msaa_downscale => match target.multisample {
                    1 => 2,
                    2 => 4,
                    _ => 1,
                },
                _ => 1,
            };
            let plane_ranges = own_plane_ranges(scene, extent, samples);
            earlier_depth_ranges.extend(plane_ranges);
            if plane_ranges
                .iter()
                .any(|&(addr, bytes)| addr != 0 && bytes > 0)
            {
                let (scale_x, scale_y) = match samples {
                    2 => (2, 1),
                    4 => (2, 2),
                    _ => (1, 1),
                };
                earlier_depth_planes.push(EarlierDepthPlane {
                    ranges: plane_ranges,
                    depth_addr: scene.depth_addr,
                    stencil_addr: scene.stencil_addr,
                    colour_addr: scene
                        .target
                        .as_ref()
                        .map_or(0, |target| target.data_addr),
                    width: extent.map_or(0, |(width, _)| width),
                    height: extent.map_or(0, |(_, height)| height),
                    scale_x,
                    scale_y,
                });
            }
            if scene.depth_addr != 0
                && let Some((width, height)) = extent
            {
                let format_word = match choose_depth_format(
                    scene,
                    context,
                    &context.device(),
                    extent,
                    samples,
                ) {
                    DepthChoice::Chosen(index) => [130, 129, 126, 124][index],
                    _ => 0,
                };
                retained_depth.push(RetainedDepthSurface {
                    addr: scene.depth_addr,
                    width,
                    height,
                    format_word,
                    samples,
                    stencil_addr: scene.stencil_addr,
                    pending: true,
                });
            }
        }
    }
    // The composition's own shape facts, at the chain
    // site past every pass: no drawn pass where every
    // disposition stands decided, and the trailing pass
    // naming another surface or none where the last
    // drawn pass stands decided.
    let mut composition = ExtractedFacts::default();
    if dispositions
        .iter()
        .all(|disposition| disposition.is_some())
        && !dispositions.contains(&Some(PassDisposition::Draw))
    {
        composition.fact(
            site::CHAIN_SHAPE + 1,
            IneligibleReason::ChainShape,
            scenes.len() as u64,
            "chain holds no drawn pass".to_string(),
        );
    }
    let final_drawn = dispositions.iter().zip(scenes).rposition(|(pass, scene)| {
        pass.is_some_and(|pass| pass.records())
            && scene
                .target
                .as_ref()
                .is_some_and(|target| target.data_addr != 0)
    });
    if let Some(final_at) = final_drawn {
        let presented = scenes[final_at].target.as_ref();
        for (offset, scene) in scenes[final_at + 1..].iter().enumerate() {
            let unnamed = scene
                .target
                .as_ref()
                .is_none_or(|target| target.data_addr == 0);
            if unnamed
                && scene.draws.iter().any(draw_effective)
                && !(depth_only_extent(scene).is_some()
                    && dispositions[final_at + 1 + offset]
                        .is_some_and(|pass| pass.records()))
            {
                composition.fact(
                    site::CHAIN_SHAPE + 1,
                    IneligibleReason::ChainShape,
                    (final_at + 1 + offset) as u64,
                    "trailing unnamed pass draws into no named surface".to_string(),
                );
                break;
            }
            if trailing_names_other(scene, presented) {
                composition.fact(
                    site::CHAIN_SHAPE + 1,
                    IneligibleReason::ChainShape,
                    (final_at + 1 + offset) as u64,
                    "trailing pass names another surface than the presented pass".to_string(),
                );
                break;
            }
        }
    }
    chain.undecided = chain.undecided.union(composition.undecided);
    if refusing.is_none() && composition.reason().is_some() {
        refusing = Some(composition);
    }
    if let Some(first) = refusing {
        chain.facts = first.facts;
        chain.verdict = first.verdict;
        chain.detail_words = first.detail_words;
        // A family the chain proves is decided, whatever
        // another pass left open about it.
        for reason in IneligibleReason::ALL {
            if chain.facts.fact(reason).is_some() {
                chain.undecided = chain.undecided.without(reason);
            }
        }
    }
    chain
}

/// How one bound texture stands against its own
/// target and the retained store, judged whole from
/// the descriptor and the stated entry.
enum BoundJudgement {
    /// Draws, or no claim stands: the family decides
    /// absent for this descriptor.
    Decided,
    /// An input the judgement reads stands unstated.
    Undecided,
    /// Refuses whole under Texture, word exact.
    Refuses(String),
}

/// The own-target and reconstruction judgement past
/// the exact standing answer, mirroring the guest
/// chain's order: a cube naming claimed bytes or its
/// own target, the exact self window where the knob
/// stands stated, an unspellable own target refusing
/// over any earlier answer, then the overlay crops,
/// byte segments and zero grace reconstructing a
/// standing meeting whole or refusing it inexact.
/// A depth-plane exact sample and a mixed plane
/// crossing stand undecided here: their families
/// (depth load, stencil) are the plane judgement's
/// to name, not this one's to guess.
#[allow(clippy::too_many_arguments)]
/// The zero grace over one bound descriptor whole:
/// anchored within the alias slack past a standing
/// surface's base, its pitch padding and the one
/// guest row past its end cover as zero beside its
/// tight rows. Judged only where a verdict reads it:
/// an exact surface, a covered overlay and every
/// refusal spelled before it decide without walking
/// the descriptor's rows or gathering the covered
/// list, as planning's grace already stands gated
/// behind its crops and segments covering short.
fn bound_grace(
    earlier: &[EarlierColourSurface],
    tex: &vitars_platform::gpu::GxmTexture,
    tight_span: u64,
    sample_descriptor: &SampleDescriptor,
    out: &mut ExtractedFacts,
) -> bool {
    let answers = |surface: &EarlierColourSurface| {
        surface.standing && (tex.guest_bytes_unwritten || surface.chain_written)
    };
    let anchored = earlier.iter().any(|surface| {
        answers(surface)
            && surface.addr <= tex.data_addr
            && tex.data_addr - surface.addr <= ANCHOR_SLACK
    });
    anchored && {
        let hi = u64::from(tex.data_addr)
            .saturating_add(tight_span)
            .saturating_sub(1);
        let standing: Vec<ColourKey> = earlier
            .iter()
            .filter(|surface| {
                answers(surface)
                    && surface.addr != 0
                    && surface.bytes() > 0
                    && 1 < u64::from(surface.addr).saturating_add(surface.bytes())
                    && u64::from(surface.addr) < 1u64.saturating_add(hi)
            })
            .map(|surface| surface.key())
            .collect();
        let mut pricing = PlanListPricing::default();
        let covered = overlay_shape(sample_descriptor, &standing).is_some_and(|shape| {
            overlay_covers_scratch(
                &shape,
                &standing,
                &[],
                &mut out.extraction_shells.row_cover,
                &mut pricing,
            )
        });
        out.row_cover_allocs += pricing.allocs;
        out.row_cover_bytes += pricing.bytes;
        out.row_cover_reused += pricing.reused;
        covered
    }
}

fn judge_bound_texture(
    scene: &RenderScene,
    context: &ExtractionContext,
    out: &mut ExtractedFacts,
    cube_sampler: bool,
    vertex: bool,
    samples: u32,
    tex: &vitars_platform::gpu::GxmTexture,
    priced_span: u64,
) -> BoundJudgement {
    let in_chain = !context.single_scene;
    let meet = |addr: u32, bytes: u64, other: u32, other_bytes: u64| {
        addr != 0
            && bytes > 0
            && other != 0
            && other_bytes > 0
            && u64::from(addr) < u64::from(other).saturating_add(other_bytes)
            && u64::from(other) < u64::from(addr).saturating_add(bytes)
    };
    let own = own_colour_key(scene);
    let own_overlap = own.is_some_and(|key| meet(tex.data_addr, priced_span, key.addr, key.bytes()));
    let spelling = retained_spelling(tex.base_format, tex.swizzle);
    let desc_bpp = descriptor_bytes(tex.base_format).unwrap_or(4);
    let tight_row = u64::from(tex.width).saturating_mul(desc_bpp as u64);
    let raw_width = match spelling {
        Some(RetainedSpelling::Convert { .. }) => {
            u32::try_from(tight_row.div_ceil(4)).unwrap_or(u32::MAX).max(1)
        }
        _ => tex.width,
    };
    let wide_convert = matches!(
        spelling,
        Some(RetainedSpelling::Convert { base_format, .. })
            if convert_is_wide(base_format)
    );
    let own_guest_bpp = own.map_or(4, |key| guest_bytes_per_pixel(key.format).unwrap_or(4));
    let self_shape_base = scene.target.is_some()
        && desc_bpp == own_guest_bpp
        && (tex.texel == TexelSeam::Rgba8
            || (wide_convert && tex.texel == TexelSeam::Rgba16Float))
        && spelling.is_some()
        && tex.compressed.is_none()
        && tex.raw_identity_layout()
        && tex.planar_yuv.is_none();
    let rect_shape = own.and_then(|own| {
        if !self_shape_base {
            return None;
        }
        if own.format == 0 {
            return self_window_rect(tex.data_addr, tex.width, tex.height, tex.row_bytes, &own);
        }
        let pitch = u64::from(own.pitch_px()) * own_guest_bpp as u64;
        let seam_pitch = u64::from(own.pitch_px()) * desc_bpp.min(4) as u64;
        if tex.width == 0 || tex.height == 0 || u64::from(tex.row_bytes) != seam_pitch {
            return None;
        }
        let offset = u64::from(tex.data_addr.checked_sub(own.addr)?);
        if !offset.is_multiple_of(own_guest_bpp as u64) {
            return None;
        }
        let x = (offset % pitch) / own_guest_bpp as u64;
        let y = offset / pitch;
        (x + u64::from(tex.width) <= u64::from(own.width)
            && y + u64::from(tex.height) <= u64::from(own.height))
            .then_some((x as u32, y as u32))
    });
    let may_convert = own.is_some_and(|own| {
        self_window_may_convert(true, samples, cube_sampler, own.kind())
    });
    let self_shape = self_shape_base && context.self_window_on == Some(true) && may_convert;
    let self_rect = if self_shape && (tex.levels == 1 || tex.texel != TexelSeam::Rgba8) {
        rect_shape
    } else {
        None
    };
    let self_mip = self_shape
        && tex.levels > 1
        && tex.texel == TexelSeam::Rgba8
        && rect_shape.is_some();
    let float_plane =
        tex.texel == TexelSeam::Rgba16Float && matches!(tex.base_format, 0x12 | 0x13);
    let plane_spelling = depth_spelling(tex.base_format, tex.swizzle);
    let store_stated = context.store_complete && context.earlier_colour.is_some();
    let plane_stated =
        context.earlier_depth_planes.is_some() || context.earlier_depth_ranges.is_some();
    let tight_span = if tex.height == 0 {
        0
    } else {
        u64::from(tex.height - 1)
            .saturating_mul(u64::from(tex.row_bytes))
            .saturating_add(
                u64::from(raw_width)
                    * if matches!(spelling, Some(RetainedSpelling::Convert { .. })) {
                        4
                    } else {
                        tex.texel.bytes_per_texel() as u64
                    },
            )
    };
    let earlier: &[EarlierColourSurface] = context.earlier_colour.unwrap_or(&[]);
    let answers = |surface: &EarlierColourSurface| {
        surface.standing && (tex.guest_bytes_unwritten || surface.chain_written)
    };
    let meeting: Vec<ColourKey> = if in_chain && store_stated {
        earlier
            .iter()
            .filter(|surface| answers(surface) && meet(tex.data_addr, tight_span, surface.addr, surface.bytes()))
            .map(|surface| surface.key())
            .collect()
    } else {
        Vec::new()
    };
    let priced_touch = store_stated
        && earlier
            .iter()
            .any(|surface| answers(surface) && meet(tex.data_addr, priced_span, surface.addr, surface.bytes()));
    let sample_descriptor = SampleDescriptor {
        addr: tex.data_addr,
        width: tex.width,
        height: tex.height,
        faces: tex.faces,
        compressed: tex.compressed.is_some(),
        planar_yuv: tex.planar_yuv.is_some(),
        raw_identity: tex.raw_identity_layout(),
        supported: spelling.is_some(),
        row_bytes: tex.row_bytes,
        base_format: tex.base_format,
        selector: tex.swizzle,
        seam_bytes: tex.texel.bytes_per_texel(),
        seam: match tex.texel {
            TexelSeam::Rgba8 => Seam::Byte,
            TexelSeam::Rgba16Float => Seam::Half,
            TexelSeam::Rg32Float => Seam::FloatPair,
        },
        gamma: tex.gamma,
        mips: tex.levels != 1,
        float_chain: false,
        guest_unwritten: tex.guest_bytes_unwritten,
        colour_anchored: false,
    };
    let tight_touch = tex.height as usize <= MAX_INTERVALS
        && meeting
            .iter()
            .any(|key| surface_tight_intersects_descriptor(&sample_descriptor, key));
    let at_colour_base = meeting.iter().any(|key| key.addr == tex.data_addr);
    let superseded_claim = in_chain
        && store_stated
        && earlier
            .iter()
            .any(|surface| !surface.standing && meet(tex.data_addr, priced_span, surface.addr, surface.bytes()));
    let plane_meets = |bytes: u64| {
        context.earlier_depth_planes.is_some_and(|planes| {
            planes.iter().any(|plane| {
                plane
                    .ranges
                    .iter()
                    .any(|&(addr, range)| meet(tex.data_addr, bytes, addr, range))
            })
        }) || context.earlier_depth_ranges.is_some_and(|ranges| {
            ranges
                .iter()
                .any(|&(addr, range)| meet(tex.data_addr, bytes, addr, range))
        })
    };
    let chain_plane_claim = in_chain && plane_meets(priced_span);

    if cube_sampler || tex.faces == 6 {
        if own_overlap {
            return BoundJudgement::Refuses(
                "cube texture samples a retained plane, surface or its own target".to_string(),
            );
        }
        if !store_stated || (in_chain && !plane_stated) {
            return BoundJudgement::Undecided;
        }
        if in_chain && (chain_plane_claim || priced_touch || superseded_claim) {
            return BoundJudgement::Refuses(
                "cube texture samples a retained plane, surface or its own target".to_string(),
            );
        }
        if !in_chain
            && tex.guest_bytes_unwritten
            && earlier
                .iter()
                .any(|surface| {
                        surface.standing
                            && surface.claims
                            && meet(tex.data_addr, priced_span, surface.addr, surface.bytes())
                    })
        {
            return BoundJudgement::Refuses(
                "cube texture samples a retained plane, surface or its own target".to_string(),
            );
        }
        return BoundJudgement::Decided;
    }

    // A retained depth or stencil plane named exact is
    // the plane judgement's: it may convert whole or
    // refuse under depth load or stencil state.
    let depth_exact_possible = in_chain
        && !tex.gamma
        && tex.compressed.is_none()
        && tex.raw.is_none()
        && tex.planar_yuv.is_none()
        && plane_spelling.is_some()
        && (context
            .retained_depth
            .is_some_and(|held| held.iter().any(|surface| surface.addr == tex.data_addr))
            || context.earlier_depth_planes.is_some_and(|planes| {
                planes.iter().any(|plane| {
                    plane.depth_addr == tex.data_addr || plane.stencil_addr == tex.data_addr
                })
            }));
    if depth_exact_possible && !own_overlap {
        return BoundJudgement::Undecided;
    }

    if own_overlap && self_rect.is_none() && !(self_mip && !meeting.is_empty()) {
        if rect_shape.is_some()
            && self_shape_base
            && may_convert
            && context.self_window_on.is_none()
            && (tex.levels == 1 || tex.texel != TexelSeam::Rgba8)
        {
            return BoundJudgement::Undecided;
        }
        if self_mip && !store_stated {
            return BoundJudgement::Undecided;
        }
        if plane_spelling.is_some() && !at_colour_base && tight_touch {
            return BoundJudgement::Refuses(
                "texture samples a retained depth plane away from a colour base".to_string(),
            );
        }
        if self_mip {
            return BoundJudgement::Refuses(
                "mip-chained texture samples a window of its own target".to_string(),
            );
        }
        if own.is_some_and(|own| own.format != 0) {
            return BoundJudgement::Refuses(
                "texture samples its own non-plain target in no window spelling".to_string(),
            );
        }
        return BoundJudgement::Refuses("texture samples the scene's own target".to_string());
    }
    if own_overlap && self_rect.is_some() {
        // The exact window converts live, under the
        // reader, or as the pass found it, and an
        // earlier answer stands where it did neither:
        // every arm draws. A vertex-stage window over
        // an earlier surface stands undecided here.
        return if vertex && !meeting.is_empty() {
            BoundJudgement::Undecided
        } else {
            BoundJudgement::Decided
        };
    }
    if !in_chain {
        return BoundJudgement::Decided;
    }
    if !store_stated {
        return BoundJudgement::Undecided;
    }
    if float_plane && !at_colour_base {
        if chain_plane_claim || tight_touch {
            return BoundJudgement::Refuses(
                "texture samples a retained depth plane away from a colour base".to_string(),
            );
        }
        return BoundJudgement::Decided;
    }
    if plane_spelling.is_some() && !at_colour_base && tight_touch {
        return BoundJudgement::Refuses(
            "texture samples a retained depth plane away from a colour base".to_string(),
        );
    }
    let mut grace: Option<bool> = None;
    if meeting.is_empty() {
        if *grace.get_or_insert_with(|| {
            bound_grace(earlier, tex, tight_span, &sample_descriptor, out)
        }) {
            return BoundJudgement::Decided;
        }
        // A superseded surface claims nothing here:
        // the guest bytes seed the descriptor where
        // no standing surface or plane injection
        // answers it, as planning serves it.
        let _ = superseded_claim;
        return BoundJudgement::Decided;
    }
    let seam_supported = match tex.base_format {
        0x1b => tex.texel == TexelSeam::Rgba16Float,
        0x1e => tex.texel == TexelSeam::Rg32Float && (tex.swizzle >> 12) & 0x7 == 0,
        base if vitars_platform::gpu::wide_base_format(base) => {
            matches!(tex.texel, TexelSeam::Rgba8 | TexelSeam::Rgba16Float)
        }
        _ => tex.texel == TexelSeam::Rgba8,
    };
    if spelling.is_some() && !seam_supported {
        return BoundJudgement::Refuses(
            "texture seam does not spell its base format over a retained surface".to_string(),
        );
    }
    if spelling.is_none() {
        return BoundJudgement::Undecided;
    }
    let routed = matches!(spelling, Some(RetainedSpelling::Routed(_)));
    // The exact direct pairing the planner binds
    // whole, mirrored: own spellings and view
    // reinterpretations alike decide at one level,
    // and a routed mip chain over it refuses where
    // no guest chain stands, as planning refuses it.
    let exact_shape = meeting.len() == 1
        && meeting.iter().any(|key| {
            direct_exact(
                *key,
                tex.data_addr,
                tex.width,
                tex.height,
                tex.row_bytes,
                tex.gamma,
                spelling,
            )
        });
    if routed && exact_shape && tex.levels > 1 {
        // The exact surface copies out under the
        // guest's own levels or a generated chain;
        // whether the device generates in the serving
        // format is planning's judgement whole.
        return BoundJudgement::Undecided;
    }
    if !plane_stated || plane_meets(tight_span) {
        // A mixed plane crossing may inject whole or
        // refuse under a plane family; unstated plane
        // writers leave that open beside the colour
        // reconstruction.
        return BoundJudgement::Undecided;
    }
    let exact = exact_shape && tex.levels == 1;
    let tight_row_bytes = match spelling {
        Some(RetainedSpelling::Convert { .. }) => tex.width.saturating_mul(desc_bpp as u32),
        _ => tex.width.saturating_mul(4),
    };
    let desc_bpp = match spelling {
        Some(RetainedSpelling::Convert { .. }) => desc_bpp,
        _ => 4,
    };
    let nonplain = meeting.iter().any(|key| key.format != 0);
    // The verdict over one spelled overlay whole:
    // covered, or grace completing a spelled overlay,
    // decides; anything else refuses inexact named
    // by the meeting surfaces' spelling, exactly as
    // the fresh lists judged it beside them.
    let verdict = |covered: bool, spelled: bool, grace: bool| {
        if covered || (grace && spelled) {
            BoundJudgement::Decided
        } else if nonplain {
            BoundJudgement::Refuses(
                "texture meets a retained non-plain surface inexactly".to_string(),
            )
        } else {
            BoundJudgement::Refuses("texture meets a retained surface inexactly".to_string())
        }
    };
    if exact {
        return verdict(true, true, false);
    }
    // A standing overlay over this descriptor and
    // meeting set answers whole: a repeated binding
    // walks no rows and grows no list beside the
    // first binding's judgement.
    if let Some(standing) = out.overlays.iter_mut().find(|standing| {
        standing.matches(
            tex.data_addr,
            tex.width,
            tex.height,
            tex.row_bytes,
            raw_width,
            desc_bpp,
            &meeting,
        )
    }) {
        let mut pricing = PlanListPricing::default();
        let covered = standing
            .crops
            .as_ref()
            .is_some_and(|crops| crops_cover(raw_width, tex.height, crops, &mut pricing))
            || standing.byte_groups.as_ref().is_some_and(|groups| {
                byte_segments_cover(
                    tight_row_bytes,
                    raw_width * 4,
                    tex.height,
                    groups,
                    &mut pricing,
                )
            });
        out.row_cover_allocs += pricing.allocs;
        out.row_cover_bytes += pricing.bytes;
        out.row_cover_reused += pricing.reused;
        let spelled = standing.crops.is_some() || standing.byte_groups.is_some();
        standing.asks = standing.asks.saturating_add(1);
        out.overlay_shared += 1;
        let grace = !covered
            && spelled
            && *grace.get_or_insert_with(|| {
                bound_grace(earlier, tex, tight_span, &sample_descriptor, out)
            });
        return verdict(covered, spelled, grace);
    }
    // The overlay lists spell into the lent shells
    // whole and stand in the judgement for planning
    // beside them; a refused spelling returns its
    // grown shell for the next attempt instead of
    // dropping it with the judgement, as the plan
    // pools beside them spell.
    let mut pricing = PlanListPricing::default();
    let mut crop_shell = out.extraction_shells.take_crop();
    let crops = if overlay_crops(
        &meeting,
        tex.data_addr,
        raw_width,
        tex.height,
        tex.row_bytes,
        &mut crop_shell,
        &mut pricing,
    ) {
        Some(crop_shell)
    } else {
        out.extraction_shells.crops.push(crop_shell);
        None
    };
    let byte_groups = if crops.is_none() {
        let mut group_shell = out.extraction_shells.take_group();
        let mut segment_shells = std::mem::take(&mut out.extraction_shells.segments);
        let spell = overlay_segments(
            &meeting,
            tex.data_addr,
            tex.width,
            tex.height,
            tex.row_bytes,
            desc_bpp,
            raw_width * 4,
            &mut group_shell,
            &mut segment_shells,
            &mut pricing,
        );
        out.extraction_shells.segments = segment_shells;
        if spell {
            Some(group_shell)
        } else {
            out.extraction_shells.groups.push(group_shell);
            None
        }
    } else {
        None
    };
    out.overlay_allocs += pricing.allocs;
    out.overlay_bytes += pricing.bytes;
    out.overlay_reused += pricing.reused;
    let mut row_cover_pricing = PlanListPricing::default();
    let covered = crops
        .as_ref()
        .is_some_and(|crops| crops_cover(raw_width, tex.height, crops, &mut row_cover_pricing))
        || byte_groups.as_ref().is_some_and(|groups| {
            byte_segments_cover(
                tight_row_bytes,
                raw_width * 4,
                tex.height,
                groups,
                &mut row_cover_pricing,
            )
        });
    out.row_cover_allocs += row_cover_pricing.allocs;
    out.row_cover_bytes += row_cover_pricing.bytes;
    out.row_cover_reused += row_cover_pricing.reused;
    let spelled = crops.is_some() || byte_groups.is_some();
    out.overlays.push(OverlayJudgement {
        addr: tex.data_addr,
        width: tex.width,
        height: tex.height,
        row_bytes: tex.row_bytes,
        raw_width,
        desc_bpp,
        meeting,
        crops,
        byte_groups,
        asks: 1,
    });
    let grace = !covered
        && spelled
        && *grace.get_or_insert_with(|| {
            bound_grace(earlier, tex, tight_span, &sample_descriptor, out)
        });
    verdict(covered, spelled, grace)
}

fn gate_refusal(
    out: &mut ExtractedFacts,
    events: &mut Vec<DrawEvent>,
    base: u32,
    dedup_possible: bool,
    data_addr: u32,
    word: String,
) {
    if dedup_possible {
        draw_undecided(out, events, base, base + 22, IneligibleReason::Texture);
    } else {
        draw_fact(
            out,
            events,
            base,
            base + 22,
            IneligibleReason::Texture,
            u64::from(data_addr),
            word,
        );
    }
}

/// One bound texture's facts at its proven sites: the
/// shape gate, the retained claim, the address modes,
/// then the format gate the dedup hit stands in front
/// of - a hit never reaches it, so a format refusal is
/// a fact only where the shape itself already refuses,
/// and undecided beside a shape a cache could serve.
/// Where the stated device serves the format whole the
/// family decides absent either way.
fn extract_bound_texture(
    scene: &RenderScene,
    context: &ExtractionContext,
    device: &ExtractionDevice,
    base: u32,
    cube_sampler: bool,
    vertex: bool,
    samples: u32,
    tex: &vitars_platform::gpu::GxmTexture,
    out: &mut ExtractedFacts,
    events: &mut Vec<DrawEvent>,
    dedup_possible: bool,
) {
    // The refusal word spelled only where a fact
    // stands: a bound texture that judges whole pays
    // no formatting or allocation for a word nothing
    // reads, however many draws bind it.
    let shape_word = || {
        format!(
            "shape {}x{} faces {} cube_sampler {cube_sampler} format {:#x} texel {:?}",
            tex.width, tex.height, tex.faces, tex.base_format, tex.texel
        )
    };
    let cube = cube_sampler;
    if !matches!(tex.faces, 1 | 6) || tex.width == 0 || tex.height == 0 {
        draw_fact(out, events, base,
            base + 22,
            IneligibleReason::Texture,
            u64::from(tex.faces),
            shape_word(),
        );
        return;
    }
    if cube && tex.width != tex.height {
        draw_fact(out, events, base,
            base + 22,
            IneligibleReason::Texture,
            u64::from(tex.width),
            shape_word(),
        );
        return;
    }
    // Dimension limits: a fact on the stated device,
    // undecided past the floor where none stands.
    let past_dimension = if cube {
        tex.width > device.max_image_dimension_cube || device.max_image_array_layers < 6
    } else {
        tex.width > device.max_image_dimension_2d || tex.height > device.max_image_dimension_2d
    };
    if past_dimension {
        draw_past_limit(out, events, base,
            context,
            base + 22,
            IneligibleReason::Texture,
            u64::from(tex.width.max(tex.height)),
            shape_word(),
        );
    }
    // The retained claim, where the caller states its
    // store: an unwritten descriptor meeting a retained
    // colour range at its priced guest span refuses
    // whole, after the shape and before the address
    // modes, as the proven shape gate refuses it. A
    // written descriptor is a recycled allocation's own
    // bytes and claims nothing; an unwritten one beside
    // an unstated store, and a descriptor naming the
    // scene's own target where a self window or
    // conversion could serve it, stand undecided.
    let descriptor = Descriptor {
        width: tex.width,
        height: tex.height,
        faces: tex.faces,
        seam: tex.texel,
        gamma: tex.gamma,
        base_format: tex.base_format,
        min_filter_linear: tex.min_filter_linear,
        mag_filter_linear: tex.mag_filter_linear,
        addr_mode_u: tex.addr_mode_u,
        addr_mode_v: tex.addr_mode_v,
        lod_min: tex.lod_min,
        levels: tex.levels,
        mip_filter: tex.mip_filter,
        row_bytes: tex.row_bytes,
        raw_linear: tex
            .raw
            .as_ref()
            .map(|raw| raw.src_levels.iter().all(|level| !level.swizzled)),
        guest_bytes_unwritten: tex.guest_bytes_unwritten,
        guest_mips: tex
            .guest_mips
            .as_ref()
            .map(|mips| (mips.levels, mips.bytes)),
    };
    let span = guest_span(&descriptor);
    let overlaps = |addr: u32, bytes: u64| {
        u64::from(tex.data_addr) < u64::from(addr).saturating_add(bytes)
            && u64::from(addr) < u64::from(tex.data_addr).saturating_add(span)
    };
    if tex.guest_bytes_unwritten {
        // The claim reads the stated ranges, or the
        // earlier surfaces whole where those stand
        // stated instead: standing and superseded alike
        // claim a descriptor no standing surface answers.
        // A standing surface at the descriptor's own
        // address and extent answers it exact; any other
        // standing surface it meets stands in the
        // reconstruction judgement, undecided here; a
        // claim only superseded ranges answer refuses
        // whole.
        let answered = context.earlier_colour.is_some_and(|earlier| {
            earlier.iter().any(|surface| {
                surface.standing
                    && surface.addr == tex.data_addr
                    && surface.width == tex.width
                    && surface.height == tex.height
            })
        });
        let reconstructs = context.earlier_colour.is_some_and(|earlier| {
            earlier.iter().any(|surface| {
                surface.standing && overlaps(surface.addr, surface.bytes())
            })
        });
        let claimed = !answered
            && !reconstructs
            && (context
                .retained_colour
                .is_some_and(|ranges| ranges.iter().any(|&(addr, bytes)| overlaps(addr, bytes)))
                || context.earlier_colour.is_some_and(|earlier| {
                    earlier.iter().any(|surface| {
                        surface.claims && overlaps(surface.addr, surface.bytes())
                    })
                }));
        // In a chain the claim stands dropped: no
        // standing surface answers the descriptor and
        // the plane bytes a store wrote over it inject
        // through the mixed plan, so the uniform guest
        // bytes seed whatever neither answers instead
        // of refusing every such chain whole. A single
        // scene serves no substitution, so its claim
        // still refuses whole named.
        if claimed && context.single_scene {
            draw_fact(out, events, base,
                base + 22,
                IneligibleReason::Texture,
                u64::from(tex.data_addr),
                format!(
                    "unwritten retained claim addr {:#x} {}x{}",
                    tex.data_addr, tex.width, tex.height
                ),
            );
        } else if context.retained_colour.is_none()
            && !(context.store_complete && context.earlier_colour.is_some())
        {
            draw_undecided(out, events, base, base + 22, IneligibleReason::Texture);
        }
    }
    // The own-target and reconstruction judgements
    // whole, past the exact standing answer above: a
    // descriptor naming its own target at no window
    // spelling refuses however whole an earlier answer
    // stands, an exact window decides where the knob
    // is stated, and a standing surface meeting the
    // descriptor reconstructs, graces or refuses
    // inexact as the guest chain judges it. Where an
    // input the judgement reads stands unstated - the
    // pre-chain store, the plane writers, the knob -
    // the family stands undecided, never guessed.
    match judge_bound_texture(scene, context, out, cube_sampler, vertex, samples, tex, span) {
        BoundJudgement::Refuses(word) => {
            draw_fact(out, events, base,
                base + 22,
                IneligibleReason::Texture,
                u64::from(tex.data_addr),
                word,
            );
        }
        BoundJudgement::Undecided => {
            events.push(DrawEvent::UndecidedIfNoTexture { offset: 22 });
            if out.facts.texture.is_none() {
                out.undecided_at(base + 22, IneligibleReason::Texture);
            }
        }
        BoundJudgement::Decided => {}
    }
    if tex.addr_mode_u > 7 || tex.addr_mode_v > 7 {
        draw_fact(out, events, base,
            base + 23,
            IneligibleReason::SamplerState,
            u64::from(tex.addr_mode_u.max(tex.addr_mode_v)),
            format!(
                "addr modes {} {} format {:#x}",
                tex.addr_mode_u, tex.addr_mode_v, tex.base_format
            ),
        );
    }
    // The format gate. The level count the image must
    // carry: the declared chain where a chain stands,
    // one level where none does, and the full chain
    // where an unstated knob could restore it.
    let full_levels = 32 - tex.width.max(tex.height).max(1).leading_zeros();
    let declared_levels = if tex.levels > 1 {
        full_levels.min(tex.levels)
    } else {
        1
    };
    let (min_levels, max_levels) = match (context.guest_mip_levels, context.generated_mips) {
        (Some(true), Some(true)) => (declared_levels, declared_levels),
        (Some(_), Some(false)) => (1, 1),
        _ => (1, full_levels.max(declared_levels)),
    };
    let linear_ask = tex.min_filter_linear
        || tex.mag_filter_linear
        || (tex.mip_filter != 0 && declared_levels > 1);
    // The upload spelling, the RG32F respelling judged
    // against the stated features where they stand.
    let base_format = upload_format(tex.texel, tex.gamma);
    let spellings: &[UploadFormat] = if base_format == UploadFormat::Rg32Float && linear_ask {
        let rg32 = device.upload_formats[upload_index(UploadFormat::Rg32Float).0].features;
        let rg16 = device.upload_formats[upload_index(UploadFormat::Rg16Float).0].features;
        match (rg32, rg16) {
            (Some(features), _) if features.filter_linear => &[UploadFormat::Rg32Float],
            (Some(_), Some(features)) if features.usable(true) => &[UploadFormat::Rg16Float],
            (Some(_), Some(_)) => &[UploadFormat::Rg32Float],
            _ => &[UploadFormat::Rg32Float, UploadFormat::Rg16Float],
        }
    } else {
        &[base_format]
    };
    let layers = if cube { 6 } else { 1 };
    // A dedup hit stands in front of the format gate: a
    // descriptor an earlier draw in this scene already
    // bound could answer from it, so the gate's refusal
    // is a fact only at the first binding.
    for &format in spellings {
        let (index, name) = upload_index(format);
        let facts = device.upload_formats[index];
        // Usable: sampled and transfer-destination; a
        // linear ask the format cannot filter downgrades
        // the sampler, never the scene. A flat binding
        // could still stand as a conversion destination
        // attaching where it samples, or a patch
        // transferring back out, spellings extraction
        // cannot see: a format short either feature
        // stands undecided there, never decided whole
        // on the upload spelling alone. A cube uploads
        // whole and asks neither.
        match facts.features {
            Some(features) if features.sampled && features.transfer_dst => {
                if !cube && (!features.colour_attachment || !features.transfer_src) {
                    draw_undecided(out, events, base, base + 22, IneligibleReason::Texture);
                }
            }
            Some(features) => {
                let linear = linear_ask && features.filter_linear;
                gate_refusal(out, events, base, dedup_possible, tex.data_addr, format!("format {name} not usable linear {linear}"));
            }
            None => {
                draw_undecided(out, events, base, base + 22, IneligibleReason::Texture);
            }
        }
        // The image answer for the spellings a flat
        // binding could ask whole: plain, transferring
        // back out where a patch or generated chain
        // reads it, and the conversion destination
        // attaching beside both transfers. A cube
        // uploads whole: plain, and generating where a
        // chain could generate.
        let generates = facts
            .features
            .is_some_and(|features| features.generates_mips());
        let guest_chain = context.guest_mip_levels == Some(true)
            && tex
                .guest_mips
                .as_ref()
                .is_some_and(|mips| mips.levels == declared_levels);
        let variants: &[Option<UploadImageLimits>] = if cube {
            if generates && !guest_chain && max_levels > 1 {
                &[facts.cube_image_limits, facts.generating_cube_image_limits]
            } else {
                &[facts.cube_image_limits]
            }
        } else {
            &[
                facts.image_limits,
                facts.generating_image_limits,
                facts.convert_image_limits,
            ]
        };
        let fits = |limits: UploadImageLimits, levels: u32| {
            tex.width <= limits.max_width
                && tex.height <= limits.max_height
                && levels <= limits.max_levels
                && layers <= limits.max_layers
        };
        let all_fit = variants
            .iter()
            .all(|limits| limits.is_some_and(|limits| fits(limits, max_levels)));
        if !all_fit {
            // A fact only where no spelling the stated
            // facts allow fits at the fewest levels the
            // chain could carry; a fit at those levels
            // beside a miss at the most stands undecided.
            let none_fit = variants
                .iter()
                .all(|limits| limits.is_none_or(|limits| !fits(limits, min_levels)));
            let word = format!(
                "format {name} cannot carry {}x{} layers {layers} levels {declared_levels}",
                tex.width, tex.height
            );
            if none_fit && context.stated() {
                gate_refusal(out, events, base, dedup_possible, tex.data_addr, word);
            } else {
                draw_undecided(out, events, base, base + 22, IneligibleReason::Texture);
            }
        }
    }
}

/// Whether a colour format stores a single alpha channel
/// in its red lane: the one-component unsigned and signed
/// formats with the alpha swizzle bit set.
fn alpha_single_candidate(format: u32) -> bool {
    matches!(format & 0xf180_0000, 0x8080_0000 | 0x9080_0000) && format & 0x0010_0000 != 0
}

/// Whether a colour format stores no alpha lane: the
/// packed F11 and SE5 float families, whose alpha
/// stands one whole.
fn alpha_fix_candidate(format: u32) -> bool {
    matches!(format & 0xff80_0000, 0x2100_0000 | 0x3100_0000)
}

/// A non-default stencil state needs a stencil attachment:
/// decided only where the caller states the chosen depth
/// format carries one or not.
fn extract_stencil(
    depth_has_stencil: Option<bool>,
    base: u32,
    gxp: &GxpRecompile,
    out: &mut ExtractedFacts,
    events: &mut Vec<DrawEvent>,
) {
    if stencil_is_default(&gxp.stencil, gxp.two_sided) {
        return;
    }
    match depth_has_stencil {
        Some(true) => {}
        Some(false) => draw_fact(out, events, base,
            base + 4,
            IneligibleReason::StencilState,
            u64::from(gxp.stencil[0]),
            format!("stencil state {:#x} needs a stencil plane", gxp.stencil[0]),
        ),
        None => draw_undecided(out, events, base, base + 4, IneligibleReason::StencilState),
    }
}

/// Whether raw stencil words are the guest default, always
/// and keep on every face the draw consults, so they need
/// no stencil attachment to reproduce.
fn stencil_is_default(words: &[u32; 14], two_sided: bool) -> bool {
    let face = |offset: usize| {
        (words[offset] >> 25) & 0x7 == 7
            && words[offset + 1..offset + 4].iter().all(|op| op & 0x7 == 0)
    };
    face(0) && (!two_sided || face(7))
}

/// The extent a depth-only pass rasterises at, where the
/// descriptor spells one: no colour target, a named depth
/// surface and a stated extent inside the surface cap.
fn depth_only_extent(scene: &RenderScene) -> Option<(u32, u32)> {
    if scene.target.is_some() || scene.depth_addr == 0 {
        return None;
    }
    let (width, height) = scene.depth_extent?;
    (width != 0 && height != 0 && width <= MAX_SURFACE_EXTENT && height <= MAX_SURFACE_EXTENT)
        .then_some((width, height))
}

/// Whether a draw assembles anything into the scene's
/// extent: at least one whole primitive and a region clip
/// with area there. An unknown primitive or a draw without
/// a shader pair stays effective where it names indices,
/// assembly there is not extraction's to guess, and
/// planning refuses it by name. Without a stated extent
/// only a clip-all draw rasterises nothing.
pub(super) fn draw_effective(draw: &GxmDraw) -> bool {
    let count = draw
        .gxp
        .as_ref()
        .map_or(draw.index_count, |gxp| gxp.index_count);
    count != 0
        && !draw.gxp.as_ref().is_some_and(|gxp| {
            primitive_multiple(gxp.primitive).is_some_and(|multiple| count - count % multiple == 0)
        })
}

pub(super) fn draw_rasterises(draw: &GxmDraw, extent: Option<(u32, u32)>) -> bool {
    if !draw_effective(draw) {
        return false;
    }
    match extent {
        Some((width, height)) => clip_has_area(&draw.region_clip, width, height),
        None => draw.region_clip.mode & 0xc000_0000 != RegionClip::ALL,
    }
}

/// Whether a region clip leaves area in a target: no clip
/// and a rectangle written for another target (its far
/// edge outside this one, inside the surface cap) leave
/// the whole target; clip-all and a rectangle clamped
/// empty leave nothing. A wrapped bound past the cap
/// clamps, as the hardware truncates it.
fn clip_has_area(clip: &RegionClip, width: u32, height: u32) -> bool {
    match clip.mode & 0xc000_0000 {
        RegionClip::NONE => true,
        RegionClip::ALL => false,
        _ if (clip.rect[2] >= width || clip.rect[3] >= height)
            && clip.rect[2] < MAX_SURFACE_EXTENT
            && clip.rect[3] < MAX_SURFACE_EXTENT =>
        {
            true
        }
        _ => clip.rect[0] < width && clip.rect[1] < height,
    }
}

/// Indices in one whole primitive of this family, or
/// `None` where the encoding is unknown. Strips, fans and
/// triangle edges arrive expanded into the index list, so
/// they spell their plain family's multiple.
pub(super) fn primitive_multiple(primitive: u32) -> Option<u32> {
    Some(match primitive {
        0x0400_0000 | 0x1400_0000 => 2,
        0x0800_0000 => 1,
        0x0000_0000 | 0x0c00_0000 | 0x1000_0000 => 3,
        _ => return None,
    })
}

/// Whether this primitive family rasterises faces, so
/// culling applies to it. Lines and points have no faces;
/// an unknown encoding answers as a face family, the gate
/// refusing it before a pipeline builds from it.
fn primitive_has_faces(primitive: u32) -> bool {
    !matches!(primitive, 0x0400_0000 | 0x0800_0000 | 0x1400_0000)
}

#[cfg(test)]
#[path = "facts_test.rs"]
mod tests;

#[cfg(test)]
#[path = "facts_verdict_test.rs"]
mod verdict_tests;
