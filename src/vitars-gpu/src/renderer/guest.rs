//! Guest recording wiring over the recorder, written from
//! zero for the refounded renderer (`docs/vulkan-restructure.md`,
//! restart 2026-12-27): one eligible guest scene shape
//! records end to end,
//! judged whole by the governed plans before anything
//! records as the Android default where direct Vulkan
//! presentation is on, Vulkan stays fallback, the software
//! path serves refused chains, and Dynarmic is untouched.
//!
//! The shape, stated exactly. A scene with a tight colour
//! target of any kind - plain, gamma, packed,
//! alpha-single, float or raw64, multisampled where the
//! stored picture is the resolve or the raw sample grid
//! at the count the anti-aliasing setting judges, raw64
//! always single-sample - or a depth-only pass at its
//! stated depth extent with no colour attachment, and up
//! to
//! [`MAX_GUEST_DRAWS`] draws, each a guest-shader draw
//! whose state the attachments spell whole, the
//! fixed-function classification beside the pair
//! spelling nothing and every known primitive standing
//! expanded or by topology: judged depth test, write and bias and
//! stencil on either face over a depth-stencil attachment
//! where any draw needs one or a retained hand-off stands
//! (no attachment where neither does), judged blend and
//! cull, attributes fetching in the guest's own formats
//! and component counts (the repacked lane where the
//! device cannot fetch a format whole, surplus lanes at
//! the linker's fill), guest-memory windows
//! in either stage bound beside the SA banks (fixed, or
//! per-draw storage sized from the draw's reach; a window
//! over the scene's own surfaces refuses by name, a window
//! over an earlier retained colour surface fills from
//! that surface's image in record order, one over an
//! earlier depth plane or splitting a texel refuses by
//! name, and store windows refuse whole by name as on the
//! proven path), a
//! destination read served in place as the
//! colour attachment's own input attachment where the
//! `input` gate allows and by the copy split where it
//! denies (multisampled, the opt-out knob, a format or
//! limit short of the in-place spelling; the dual-source
//! and recovered-blend lowerings blend in the unit and
//! read nothing), and plain and cube samplers in either
//! stage at any unit the device's descriptor limits
//! carry, each bound to a texture uploading whole as
//! its descriptor spells it - six captured cube faces,
//! one flat face replicated over a cube sampler, face
//! 0 of a cube on a plain sampler, gamma byte texels
//! through the sRGB spelling, a declared mip chain
//! guest-authored or generated and stopping at the
//! guest's count, the float seams in their exact
//! formats with the RG32F half respelling where a
//! linear ask needs it - the pairs standing fragment
//! first in ascending unit order and vertex after them
//! whole, each fragment unit's LOD bias in its own
//! clip-block lane, a texture naming an earlier
//! retained colour surface exact sampling that
//! surface's image in place, through the sRGB view
//! where gamma stands and under the guest's own mip
//! levels where it authored them, a declared chain
//! nobody authored over a routed retained serving
//! refusing whole under Texture as the proven chain
//! refuses it, one
//! naming a
//! window over retained surfaces copying the overlay
//! of their meeting row segments out of them in record
//! order, at the surfaces' row pitch or a differing
//! pitch whose rows stand whole inside them, a
//! slack-anchored descriptor's bytes in a surface's
//! pitch padding or the one guest row past its end
//! standing transparent zero under those copies, a
//! descriptor in another base format at the surface's
//! own texel width routing its four byte lanes whole
//! or decoding its packed lanes per texel over that
//! reconstruction, gamma reading a packed decode
//! through the sRGB spelling and a declared chain
//! generating below either decode, the guest's own
//! levels below a packed decode where it authored
//! them, a wide spelling decoding whole into the
//! float image, a plane spelling - X8U24, U16, U8
//! or the float lane - at a standing colour base
//! decoding the reconstructed bytes at its own width
//! over the overlay, the grace row and the plane
//! bytes a mixed crossing injects, a descriptor
//! naming a retained depth or stencil plane exact -
//! stored, or retained for the sample alone where a
//! later pass samples it - converting that plane
//! whole at any pitch past its tight row, a window of the
//! scene's own target at its row pitch sampling the
//! attachment as the pass found it under its own
//! pixels or where nothing earlier answers, what the
//! earlier draws wrote beside the reader refilled in
//! the segment split, gamma and wide spellings over
//! the window spelling as over retained colour, a
//! mip-chained window refusing whole under Texture
//! where no earlier answer stands, and an earlier
//! retained or mixed answer standing where the pass
//! neither wrote the window nor reads under it, a descriptor meeting a
//! plane an earlier pass in its chain wrote inexactly
//! - a window inside it, a differing pitch, several
//! planes meeting, the grace row past its end, a
//! depthless pass naming it - or a plane spelling
//! away from the colour base its tight rows touch
//! refusing whole under Texture, a plane only an
//! earlier chain stored claiming nothing inexact so
//! the captured bytes upload at whatever pitch the
//! descriptor spells, a retained colour surface
//! claiming only this chain's write or the unwritten
//! witness, and one meeting a retained surface
//! inexactly at another texel width or the scene's
//! own target at no window spelling refusing whole
//! named. The
//! colour picture is retained at its stored extent and
//! a later scene composes onto it; a raw grid seeds and
//! expands per sample; depth FORCE_LOAD and FORCE_STORE
//! hand the retained surface over, split load and store
//! addresses included. An empty scene returns its clear
//! and disturbs no retained surface. Every draw is
//! planned by
//! the module that owns its judgement: `eligibility` over
//! `facts` first, then `shader` (link, binding shape,
//! clip fixup, module cache), `vertex` (layout, geometry,
//! indices, ring placement), `texture` (descriptor and
//! sampler, staging placement), `state` (depth, stencil,
//! blend, cull), `transform` (viewport, scissor, clip
//! factors) with `clip` measuring the sign and depth fit,
//! and `uniforms` placing the SA and clip blocks. A scene
//! outside the shape refuses whole by name and records
//! nothing; the refusal names the first condition that
//! failed, in planning order.
//!
//! Execution takes a `frame_ring` slot before recording,
//! submits it when the recorder's fence completes, and
//! rewinds the rings only after that completion, so the
//! slot lifecycle the finished renderer pipelines on is
//! the one exercised here. A whole chain records pass
//! by pass into their own command pairs under one slot,
//! each committing its retained surfaces at record, and
//! submits once behind one fence, strict as the proven
//! chain: a pass
//! with no draws skips exact whatever surface it
//! names, a trailing pass naming another surface
//! whole than the presented pass and a drawn pass
//! naming no address refuse as `ChainShape`, an
//! overlapping composition seeds the overlay of the
//! surfaces earlier passes in its chain wrote at
//! whatever guest pitch its target spells - in guest
//! bytes through the scratch where crops cannot spell
//! it whole, a texel-unaligned composition
//! byte-shifted, a narrower-stride writer at its
//! stored-width pitch and an overlay past the crop
//! cap as byte segments - a
//! required seed covering short refusing the same
//! family whole, an
//! intermediate image clears transparent black and the
//! final drawn pass to the chain clear, and a refused
//! chain hands nothing back, aborts its recorded
//! passes unsubmitted and invalidates every surface it
//! named. A deferrable chain's one submission stands
//! without waiting and holds across the guest's
//! next frame (`chain_finish`): its predicted final
//! image presents queued behind it, the finish drains
//! the fence and harvests the named readbacks at the
//! next head, and one unfinished chain at a time
//! refuses every other recording, invalidation and CPU
//! present by name. Depth readback and writeback
//! planes queue in the pass that painted them and
//! harvest at that finish, so owing one never refuses
//! the hold. Internal resolution asks only of the final
//! drawn pass: where the shape proves whole - single
//! sample, byte colour, no destination or self-window
//! read, no window-position or derivative read, no
//! depth hand-off, a composition seed the format blits
//! both ways - it rasterises at twice the guest extent
//! into a transient attachment, the exact seed upscaled
//! in nearest blocks, and box-resolves into the retained
//! guest picture, whose bytes cross whole and present
//! from bytes with no final image and no hold; any other
//! shape stays native rather than refusing, an overlay
//! seed spelled in crops or guest bytes included. With
//! `VITARS_SURFACE_STATS=1` every thirtieth submitted
//! chain forces every drawn colour pass to read back,
//! stands the scale down that chain, logs each target's
//! bounded statistics and the non-final scenes' draw
//! state at the finish, and clears the forced bytes
//! whole before handback, so the targets, the final
//! image and the hold read exactly as an unsampled
//! chain left them. A raw final resolves at present, retired
//! and transient images pool by exact shape past the
//! finish fence. Guest speed on a workload and the
//! phone remain the proof owed.

use vitars_platform::gpu::{
    DrawSpace, GxmDraw, MAX_SURFACE_EXTENT, RegionClip, RenderScene, SCE_GXM_VIEWPORT_DISABLED,
    TexelSeam,
};
use vitars_platform::knobs::MsaaMode;

use super::chain_finish::{
    ChainSceneMeta, DeferRefusal, GuestPendingChain, SURFACE_STATS_EVERY, SurfaceDiag,
    judge_deferral, log_surface_stats,
};
use super::clip::{ClipFeed, FeedDraw};
use super::facts::{
    DestAnswer, ExtractionContext, LinkedJudgement, OverlayJudgement, PassDisposition,
    chain_pass_disposition, colour_read_flags, draw_effective, draw_rasterises,
    extract_with_shells, guest_attr_spelling, linked_judgement, trailing_names_other,
};
use super::frame_ring::{FRAMES_IN_FLIGHT, FrameRing};
pub use super::guest_depth::GuestDepthWriteback;
use super::guest_depth::judge_chain_depth;
use super::guest_window::{judge_windows_into, window_meets};
use super::input::{InputGate, OPT_OUT_KNOB, enabled as input_enabled};
use super::msaa::{
    DepthWriteback, SceneSampleFacts, Setting, TargetGrid, guest_spelling, judge_framebuffer,
    seed_refuses,
};
use super::pipeline::topology;
use super::recorder::{
    GuestDepthPlan, GuestDepthSample, GuestDirectConvert, GuestDrawPlan, GuestPlaneInjection,
    GuestScenePlan, GuestSeedBytes, GuestSeedDecode, GuestTextureCrop, SaBank,
    GuestTexturePlan, GuestWindowFill, MAX_GUEST_DRAWS, MAX_SEED_SEGMENTS, MAX_TEXTURE_CROPS,
    PlanRefusal, Recorder, RecorderError, ServingProof, byte_segments_cover, crops_cover,
};
pub(super) use super::retained::PlanListPricing;
use super::retained::{
    ANCHOR_SLACK, ColourKey, DepthKey, DepthSource, MAX_INTERVALS, MixedScratch, PlaneWriter,
    RowIntervals, SampleDescriptor, Seam, SeedNeed, SelfDecision, SelfWindowSource,
    SurfaceGeometry, TargetFacts, classify_self_window, descriptor_bytes, direct_convert_window,
    direct_exact, direct_exact_fail_mask, descriptor_tight_intersects_range, guest_bytes_per_pixel, intervals_intersect,
    mixed_overlay_plan_scratch, overlay_covers_scratch, overlay_shape, plane_intersects,
    rect_covers_window, resolve_depth, seed_need, self_window_may_convert, self_window_rect,
    self_window_wins, surface_tight_intersects_descriptor, tight_intervals,
};
use super::shader::{
    DestInput, ModuleCache, ProgramIdentity, ShaderDevice, Spelling, sampler_counts_stand,
};
use super::state::{
    ColourKind, DepthFormat, DepthIntentFacts, DestBlend, DestFactor, DestTerm, DestVerdict,
    DrawStencil, GuestState, JudgedState, SceneState, StencilNeed, choose_depth_format, depth_clear,
    depth_intent, depth_sample_store_stands, draw_needs_depth, dual_source_asked,
    judge_destination, judge_state, primitive_has_faces, stencil_needed, target_write_mask,
};
use super::surface_cache::DEFAULT_CAP_BYTES;
use super::texture::{
    Claims, Descriptor, MipKnobs, RetainedSpelling, StagingRing, UploadFormat, anisotropy_cap,
    convert_is_wide, depth_spelling, filter_linear, guest_span,
    judge_descriptor, judge_format, judge_mips, judge_sampler, owned_image_use, plan_upload,
    retained_spelling, stage_into,
};
use super::transform::{
    GuestGeometry, Orientation, SceneTransform, TransformRefusal, judge as judge_transform,
};
use super::uniforms::{SaStage, UniformRing, judge_sa, sa_range};
use super::vertex::{
    FetchFormat, GeometryRing, IndexWidth, LinkedAttribute, PackedAttribute, clamp_into,
    judge_geometry, judge_indices, judge_layout, pack_into, surplus_fill,
};
use crate::renderer::refusal::{
    IneligibleReason, RefusalCounts, diagnostic_knob_set, record_refusal, refusal_counts,
};

/// Why a guest scene did not record. `Refused` is the
/// eligibility contract's family, the same name the
/// proven renderer refuses under; `Unsupported` is this
/// slice's shape boundary, named so the log spells the
/// exact condition still owed; `Recorder` is the device
/// path failing under a judged plan.
#[derive(Debug)]
pub enum GuestError {
    Refused {
        reason: IneligibleReason,
        detail: String,
    },
    Unsupported(&'static str),
    Recorder(RecorderError),
}

impl GuestError {
    /// Whether the presentation surface stands lost,
    /// so the window must release rather than hand
    /// over to another backend in place.
    pub fn is_surface_lost(&self) -> bool {
        matches!(self, GuestError::Recorder(RecorderError::SurfaceLost))
    }

    /// Whether the final image a present named no
    /// longer stands retained. That is a lost picture,
    /// never a lost device: the caller drops the
    /// identity and draws or presents the next frame
    /// on the same backend, whose retained surfaces
    /// stand whole, instead of releasing it for a
    /// rebuild that discards them all.
    pub fn is_final_image_gone(&self) -> bool {
        matches!(
            self,
            GuestError::Recorder(RecorderError::PresentRefused(
                super::present::PresentRefusal::FinalImageGone
            ))
        )
    }
}

impl From<RecorderError> for GuestError {
    fn from(why: RecorderError) -> Self {
        GuestError::Recorder(why)
    }
}

/// A drawn chain's final picture still on the GPU, by
/// the retained identity it stands under and the
/// generation its commit recorded. Presenting it
/// samples that image in place; a later scene writing
/// or sampling the surface, or retention retiring it,
/// moves the generation or removes the surface, and
/// presenting this identity then refuses by name
/// instead of sampling another picture. The caller
/// waits the present fence before the next chain may
/// overwrite it, which `execute_chain` itself does.
/// A raw multisample final stands stored as its sample
/// grid: `stored_width` and `stored_height` name that
/// grid, `width` and `height` the resolved picture a
/// presenter reads, and presenting resolves the grid
/// into that picture on the GPU first. A plain final
/// stores its picture whole, so the extents agree.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GuestFinalImage {
    pub data_addr: u32,
    pub width: u32,
    pub height: u32,
    pub stored_width: u32,
    pub stored_height: u32,
    pub stride_px: u32,
    pub format: u32,
    pub gamma: bool,
    pub generation: u64,
}

impl GuestFinalImage {
    fn key(self) -> ColourKey {
        ColourKey {
            addr: self.data_addr,
            width: self.stored_width,
            height: self.stored_height,
            stride_px: self.stride_px,
            format: self.format,
            gamma: self.gamma,
        }
    }
}

/// One drawn chain pass's target, as the chain hands it
/// back: the guest colour address and extent it wrote,
/// with tight-row bytes only where the CPU needs them -
/// the latest pass at an address small enough for a
/// writeback, and a raw final pass's resolved picture
/// where it cannot present in place - and empty where
/// the picture stayed in its retained GPU image. A raw
/// multisample target never writes back; where its
/// bytes stand they are the resolved picture at the
/// guest extent, as the proven chain hands back, never
/// the stored sample grid. A byte-kind raw final
/// presents in place instead, its grid resolving on
/// the GPU at present whatever guest stride it names;
/// a float raw final keeps its resolved bytes, whose
/// lanes no present quad spells exact. A plain final
/// pass hands back its final GPU image instead of
/// bytes, as the
/// proven chain does, and no readback stands behind
/// it, unless a small writeback names the final
/// target, where its bytes stand and no final image
/// does; a raw target never writes back, so a small
/// raw final still presents in place. Its depth
/// writeback planes ride the pass that stored them,
/// harvested at the chain finish where the copy queued
/// in that pass's submission; empty where the pass
/// owed none, a later pass superseded it, or the
/// device held it back whole.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GuestChainTarget {
    pub data_addr: u32,
    pub width: u32,
    pub height: u32,
    pub stride_px: u32,
    pub format: u32,
    pub gamma: bool,
    pub raw_msaa: bool,
    pub rgba: Vec<u8>,
    pub depth_writeback: Vec<GuestDepthWriteback>,
    /// The final pass's retained GPU image, set only on
    /// the chain's last target where it presents in
    /// place, a raw final's grid resolving at present;
    /// `None` on every earlier pass.
    pub final_image: Option<GuestFinalImage>,
}

/// The guest ranges one scene's memory windows judge
/// against: its own colour surface and depth planes, and
/// the raster extent a per-draw window's reach reads.
#[derive(Clone, Copy)]
struct WindowRanges {
    own: ColourKey,
    colour: (u32, u64),
    depth: [(u32, u64); 2],
    extent: (u32, u32),
    /// The scene's sample count, clear and colour
    /// start, as a self-window reader judges them: the
    /// attachment as the pass found it is the loaded
    /// picture where `load_colour` stands and the clear
    /// whole where it does not.
    samples: u32,
    clear: [f32; 4],
    load_colour: bool,
    depth_only: bool,
    colour_kind: ColourKind,
    alpha_single: bool,
    alpha_fix: bool,
    /// The planning knobs the scene read once whole:
    /// the mip arms and the anisotropy cap every bound
    /// texture judges against, constant across the
    /// scene's draws however many bind.
    mip_knobs: MipKnobs,
    anisotropy: u32,
}

/// What one draw's self-window bindings judge against:
/// the writable rectangles the draws before it left,
/// and its own writable rectangle, in guest pixels.
struct SelfRead<'a> {
    written: &'a [(f32, f32, f32, f32)],
    reader: (f32, f32, f32, f32),
}

/// Every fact one bound texture's plan judges from
/// beside the scene's own ranges, the retained store
/// and the device, which stand fixed across a scene's
/// draws: the descriptor and sampler words whole, the
/// guest address and unwritten witness, and the texel
/// identity the resident cache proves by. The unit and
/// LOD bias stand outside it - the plan binds at the
/// unit its caller names and the bias rides the clip
/// block - so one texture bound twice replays whole.
#[derive(Clone, Copy, PartialEq, Eq)]
struct TexturePlanKey {
    cube_sampler: bool,
    identity: u64,
    decode_id: u64,
    mips_decode_id: u64,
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
    texel: TexelSeam,
    gamma: bool,
    guest_bytes_unwritten: bool,
    min_filter_linear: bool,
    mag_filter_linear: bool,
    compressed: bool,
    planar_yuv: bool,
    raw_linear: Option<bool>,
    guest_mips: Option<(u32, usize)>,
}

impl TexturePlanKey {
    fn of(bound: &vitars_platform::gpu::GxpTex, cube_sampler: bool) -> Self {
        let tex = &bound.tex;
        Self {
            cube_sampler,
            identity: tex.key,
            decode_id: tex.rgba.decode_id(),
            mips_decode_id: tex
                .guest_mips
                .as_ref()
                .map_or(0, |mips| mips.texels.decode_id()),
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
            texel: tex.texel,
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

    /// A cheap whole-key mix, so a scene binding many
    /// distinct textures scans hashes, not keys.
    fn mix(&self) -> u64 {
        let mut hash = self.identity ^ self.decode_id.rotate_left(17);
        let mut fold = |word: u64| {
            hash ^= word.wrapping_add(0x9e37_79b9_7f4a_7c15);
            hash = hash.rotate_left(13).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        };
        fold(self.mips_decode_id);
        // The descriptor words gather in pairs, one
        // fold a pair: the mix is a bucket alone, the
        // key proving equality whole at the lookup.
        for pair in [
            (self.data_addr, self.width),
            (self.height, self.faces),
            (self.row_bytes, self.base_format),
            (self.swizzle, self.levels),
            (self.mip_filter, self.addr_mode_u),
            (self.addr_mode_v, self.lod_min),
        ] {
            fold(u64::from(pair.0) | u64::from(pair.1) << 32);
        }
        let flags = u64::from(self.cube_sampler)
            | u64::from(self.gamma) << 1
            | u64::from(self.guest_bytes_unwritten) << 2
            | u64::from(self.min_filter_linear) << 3
            | u64::from(self.mag_filter_linear) << 4
            | u64::from(self.compressed) << 5
            | u64::from(self.planar_yuv) << 6
            | u64::from(self.texel as u8) << 8
            | match self.raw_linear {
                None => 0,
                Some(false) => 1 << 16,
                Some(true) => 2 << 16,
            };
        fold(flags);
        if let Some((levels, bytes)) = self.guest_mips {
            fold(u64::from(levels) ^ (bytes as u64).rotate_left(29));
        }
        hash
    }
}

/// Which answer one window of the scene's own
/// target stood in when its plan judged: under the
/// reader's own pixels the scene start answers
/// whatever the draws before wrote, beside it a
/// written window answers live, and an unwritten
/// window answers from an earlier surface or the
/// scene start, whichever the store spelled whole.
/// The store and ranges stand fixed across the
/// scene's draws, so a later binding in the same
/// state replays the judged plan whole and one in
/// another state judges fresh.
#[derive(Clone, Copy, PartialEq, Eq)]
enum SelfWindowAnswer {
    UnderReader,
    Live,
    Unwritten,
}

/// One own-window plan's standing state beside its
/// memo: the window rectangle and extent the
/// written and reader rectangles judge against,
/// the answer it judged in, and how many written
/// rectangles stood then, so an unwritten window
/// re-proves itself over the rectangles drawn
/// since alone instead of scanning every writer a
/// binding. A live window needs no scan, the
/// written list only growing within the scene, and
/// a window under its reader needs none either.
#[derive(Clone, Copy)]
struct SelfWindowState {
    rect: (u32, u32),
    width: u32,
    height: u32,
    answer: SelfWindowAnswer,
    written_len: usize,
}

/// One judged texture plan standing for replay this
/// scene, under its whole key beside the texel
/// handles the key alone cannot prove: where a
/// decode carries no identity, only the same decode
/// allocation names the same texels, as the resident
/// cache proves its own hits. A resident plan whose
/// first binding this scene staged its texels stands
/// stripped beside `pending`: planning runs whole
/// before that first draw records its upload into the
/// resident cache, so no entry proves a hit yet, and
/// every later binding replays the stripped plan as
/// the planned hit the first upload will answer at
/// record, in draw order, instead of staging the
/// texels again a draw.
struct TexturePlanMemo {
    mix: u64,
    key: TexturePlanKey,
    /// The decode handles stand weak: a resident memo
    /// stands across chains, and pinning every decode
    /// it ever named would hold the CPU copies beside
    /// the GPU images past their own budget. Where a
    /// decode carries an identity the key proves it
    /// whole; where it carries none, the weak handle
    /// upgrading to the binding's own allocation is
    /// the proof, as the resident cache spells it.
    source: vitars_platform::gpu::TexelsWeak,
    mips_source: Option<vitars_platform::gpu::TexelsWeak>,
    /// The planning knobs the plan judged against:
    /// a resident memo standing into a later chain
    /// replays only under the same mip arms and
    /// anisotropy cap it spelled its sampler and
    /// levels under, a changed knob judging fresh.
    mip_knobs: MipKnobs,
    anisotropy: u32,
    /// The own-window state this plan judged in,
    /// where its descriptor names a window of the
    /// scene's target: the replay stands only while
    /// that state stands, and no such memo stands
    /// into the next scene, whose target, clear and
    /// store judge the window afresh whole.
    self_window: Option<SelfWindowState>,
    plan: GuestTexturePlan,
    pending: bool,
    /// Where the resident entry this plan last
    /// proved against stands in the cache, where a
    /// proof stood: the replay names it whole and
    /// the entry there still proves by key and
    /// decode before it answers, a moved or evicted
    /// entry falling back to the scan beside it.
    resident_at: Option<usize>,
    /// The scene and chain this plan judged in, the
    /// retained store over its range folded whole
    /// then, and the scene ranges it judged against:
    /// a serving or retained memo standing into a
    /// later scene of its chain replays only where
    /// the store folds the same mix under the same
    /// ranges, a pass writing over its range or a
    /// target moving beside it judging fresh whole.
    /// A resident memo re-proves by its cache entry
    /// instead and a single scene's memo stands in
    /// no later scene, so both carry no mix here.
    scene: u64,
    chain: u64,
    store_mix: u64,
    ranges: Option<PlanRanges>,
    /// The next memo in this mix's bucket chain.
    next: Option<usize>,
}

/// The scene ranges one texture plan judges
/// against beside the retained store, spelled as
/// the judgement reads them: the own target whole,
/// whether the descriptor's priced span names it,
/// whether a mip-chained window of it refuses, and
/// whether either plane address names the
/// descriptor. The target's extent, samples and
/// colour spelling stand in those answers alone,
/// so a later scene writing elsewhere replays
/// where its target names neither the descriptor
/// nor a surface the plan reads; the clear, load
/// and alpha words only a window plan reads, and
/// no window memo stands into a later scene.
#[derive(Clone, Copy, PartialEq, Eq)]
struct PlanRanges {
    own: ColourKey,
    own_overlap: bool,
    mip_refusal: bool,
    depth_eq: [bool; 2],
    samples: u32,
    depth_only: bool,
    colour_kind: ColourKind,
}

impl PlanRanges {
    fn of(
        ranges: WindowRanges,
        key: &TexturePlanKey,
        tex: &vitars_platform::gpu::GxmTexture,
        cube_sampler: bool,
    ) -> Self {
        let priced = guest_span(&texture_descriptor(key));
        Self {
            own: ranges.own,
            own_overlap: u64::from(key.data_addr)
                < u64::from(ranges.colour.0).saturating_add(ranges.colour.1)
                && u64::from(ranges.colour.0)
                    < u64::from(key.data_addr).saturating_add(priced),
            mip_refusal: GuestRecorder::own_window_rect(tex, cube_sampler, ranges).1,
            depth_eq: [
                ranges.depth[0].0 == key.data_addr,
                ranges.depth[1].0 == key.data_addr,
            ],
            samples: ranges.samples,
            depth_only: ranges.depth_only,
            colour_kind: ranges.colour_kind,
        }
    }

    /// Whether a later scene's ranges judge this
    /// plan as the ranges it judged in did: the same
    /// ranges whole, or another target naming
    /// neither the descriptor nor any surface the
    /// plan reads, under the same window and plane
    /// answers, where the own target stood aside
    /// from every judgement the plan took.
    fn stands(self, current: Self, plan: &GuestTexturePlan) -> bool {
        self == current
            || (!self.own_overlap
                && !current.own_overlap
                && self.mip_refusal == current.mip_refusal
                && self.depth_eq == current.depth_eq
                && self.samples == current.samples
                && self.depth_only == current.depth_only
                && self.colour_kind == current.colour_kind
                && (plan.depth.is_some()
                    || (plan.retained_keys().next().is_some()
                        && !plan
                            .retained_keys()
                            .any(|key| key == self.own || key == current.own))))
    }
}

fn texture_descriptor(key: &TexturePlanKey) -> Descriptor {
    Descriptor {
        width: key.width,
        height: key.height,
        faces: key.faces,
        seam: key.texel,
        gamma: key.gamma,
        base_format: key.base_format,
        min_filter_linear: key.min_filter_linear,
        mag_filter_linear: key.mag_filter_linear,
        addr_mode_u: key.addr_mode_u,
        addr_mode_v: key.addr_mode_v,
        lod_min: key.lod_min,
        levels: key.levels,
        mip_filter: key.mip_filter,
        row_bytes: key.row_bytes,
        raw_linear: key.raw_linear,
        guest_bytes_unwritten: key.guest_bytes_unwritten,
        guest_mips: key.guest_mips,
    }
}

/// The guest range one descriptor's plan judges
/// over whole: the priced span the claims read,
/// widened to the tight rows at the widest texel
/// spelling where they reach past it, so the store
/// mix beside the memo folds every surface a
/// claim, meeting or writer could name.
fn texture_plan_span(key: &TexturePlanKey) -> u64 {
    let tight = u64::from(key.row_bytes)
        .max(u64::from(key.width).saturating_mul(8))
        .saturating_mul(u64::from(key.height.max(1)))
        .saturating_mul(u64::from(key.faces.max(1)));
    guest_span(&texture_descriptor(key)).max(tight)
}

/// Entries and held bytes each front cache stands
/// whole. A real title names some ninety distinct
/// geometries a chain, alternating draw to draw;
/// eight entries missed most draws and re-packed
/// them every frame. The geometry front holds a
/// title's whole working set under a byte budget
/// instead, and the link front, whose entries name
/// shared programs alone, holds its alternating set
/// by count. Uniform banks stand in no front: a
/// title hands each draw fresh bank allocations
/// whose contents move, so the plan carries each
/// bank by reference and recording pads at its
/// write, where a front keyed by allocation missed
/// nearly every draw and paid an allocation and a
/// copy a bank beside the insert.
const GEOMETRY_FRONT_CAP: usize = 1024;
const GEOMETRY_FRONT_BYTES: usize = 32 * 1024 * 1024;
const LINK_FRONT_CAP: usize = 256;
const SHAPE_FRONT_CAP: usize = 256;

/// A whole-key mix for a front cache bucket, spelled
/// as the texture plan key mixes its own: equal keys
/// share a bucket, and the bucket's entries still
/// prove equality whole at the lookup.
fn front_hash(words: impl IntoIterator<Item = u64>) -> u64 {
    let mut hash = 0u64;
    for word in words {
        hash ^= word.wrapping_add(0x9e37_79b9_7f4a_7c15);
        hash = hash.rotate_left(13).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    }
    hash
}

/// One front cache whole: entries stand in slots
/// under a hash bucket each, oldest first in the
/// order queue, the held bytes counted as they
/// stand. A lookup walks its bucket alone and an
/// insert evicts from the queue's head, where the
/// standing Vec spelled both as a scan of every
/// entry a draw and a head removal shifting every
/// entry behind it: a title handing each draw fresh
/// SA allocations missed the uniform front nearly
/// every draw, so planning paid a thousand-entry
/// scan, a second scan summing the held bytes and
/// a quarter-megabyte shift a draw, most of its
/// whole time. The judgement stands exactly as the
/// Vec spelled it: an entry naming the same key
/// replaces its predecessor, the newest stands
/// last, the oldest leaves past the entry cap or
/// the held-byte budget, one entry past the budget
/// alone still stands, and a hit moves nothing.
struct FrontCache<T> {
    slots: Vec<Option<FrontSlot<T>>>,
    order: std::collections::VecDeque<usize>,
    index: vitars_platform::fasthash::FxHashMap<u64, usize>,
    free: Vec<usize>,
    held_bytes: usize,
}

struct FrontSlot<T> {
    hash: u64,
    bytes: usize,
    next: Option<usize>,
    entry: T,
}

impl<T> Default for FrontCache<T> {
    fn default() -> Self {
        Self {
            slots: Vec::new(),
            order: std::collections::VecDeque::new(),
            index: vitars_platform::fasthash::FxHashMap::default(),
            free: Vec::new(),
            held_bytes: 0,
        }
    }
}

impl<T> FrontCache<T> {
    /// The entry in `hash`'s bucket proving equality
    /// whole, where one stands.
    fn find(&self, hash: u64, eq: impl Fn(&T) -> bool) -> Option<&T> {
        let mut at = self.index.get(&hash).copied();
        while let Some(slot) = at {
            let held = self.slots[slot].as_ref().expect("indexed slot stands");
            if eq(&held.entry) {
                return Some(&held.entry);
            }
            at = held.next;
        }
        None
    }

    /// Stand one entry whole under `hash`: a same-key
    /// predecessor leaves first, the entry stands
    /// newest, and the oldest leaves while the cap
    /// or the byte budget stands past, the newest
    /// alone always standing.
    fn insert(
        &mut self,
        hash: u64,
        cap: usize,
        budget: usize,
        bytes: usize,
        entry: T,
        same: impl Fn(&T, &T) -> bool,
    ) {
        let mut at = self.index.get(&hash).copied();
        while let Some(slot) = at {
            let held = self.slots[slot].as_ref().expect("indexed slot stands");
            if same(&held.entry, &entry) {
                self.remove(slot);
                break;
            }
            at = held.next;
        }
        let next = self.index.get(&hash).copied();
        let slot = match self.free.pop() {
            Some(slot) => slot,
            None => {
                self.slots.push(None);
                self.slots.len() - 1
            }
        };
        self.slots[slot] = Some(FrontSlot {
            hash,
            bytes,
            next,
            entry,
        });
        self.index.insert(hash, slot);
        self.order.push_back(slot);
        self.held_bytes += bytes;
        while self.order.len() > 1 && (self.order.len() > cap || self.held_bytes > budget) {
            let oldest = self.order.pop_front().expect("order stands");
            self.unlink(oldest);
        }
    }

    /// One slot out whole, wherever it stands in the
    /// order: its bytes leave the held count, its
    /// bucket chain splices past it, and the slot
    /// stands free for the next entry.
    fn remove(&mut self, slot: usize) {
        if let Some(at) = self.order.iter().position(|held| *held == slot) {
            self.order.remove(at);
        }
        self.unlink(slot);
    }

    fn unlink(&mut self, slot: usize) {
        let held = self.slots[slot].take().expect("slot stands");
        self.held_bytes -= held.bytes;
        match self.index.get(&held.hash).copied() {
            Some(head) if head == slot => match held.next {
                Some(next) => {
                    self.index.insert(held.hash, next);
                }
                None => {
                    self.index.remove(&held.hash);
                }
            },
            Some(head) => {
                let mut at = head;
                loop {
                    let predecessor = self.slots[at].as_mut().expect("chained slot stands");
                    if predecessor.next == Some(slot) {
                        predecessor.next = held.next;
                        break;
                    }
                    at = predecessor.next.expect("chain reaches the slot");
                }
            }
            None => debug_assert!(false, "indexed slot names its bucket"),
        }
        self.free.push(slot);
    }
}

#[cfg(test)]
mod front_cache_tests {
    use super::FrontCache;

    fn stand(cache: &mut FrontCache<u32>, hash: u64, cap: usize, budget: usize, entry: u32) {
        cache.insert(hash, cap, budget, entry as usize, entry, |held, entry| {
            held == entry
        });
    }

    /// The bucket answers its own entries whole, a
    /// colliding hash never answers its neighbour,
    /// and a hit moves no order.
    #[test]
    fn bucket_answers_only_its_own() {
        let mut cache = FrontCache::default();
        stand(&mut cache, 7, 8, usize::MAX, 10);
        stand(&mut cache, 7, 8, usize::MAX, 20);
        stand(&mut cache, 9, 8, usize::MAX, 30);
        assert_eq!(cache.find(7, |held| *held == 10), Some(&10));
        assert_eq!(cache.find(7, |held| *held == 20), Some(&20));
        assert_eq!(cache.find(7, |held| *held == 30), None);
        assert_eq!(cache.find(9, |held| *held == 30), Some(&30));
        assert_eq!(cache.order.len(), 3);
    }

    /// Past the cap the oldest leaves first, however
    /// often it hit, and its bucket goes with it.
    #[test]
    fn cap_evicts_oldest_first() {
        let mut cache = FrontCache::default();
        for entry in 0..4 {
            stand(&mut cache, u64::from(entry), 3, usize::MAX, entry);
        }
        assert_eq!(cache.find(0, |held| *held == 0), None);
        for entry in 1..4 {
            assert_eq!(
                cache.find(u64::from(entry), |held| *held == entry),
                Some(&entry)
            );
        }
        assert_eq!(cache.index.len(), 3);
    }

    /// Past the byte budget the oldest leaves until
    /// the held bytes stand inside it, and one entry
    /// past the budget alone still stands.
    #[test]
    fn budget_evicts_until_inside() {
        let mut cache = FrontCache::default();
        stand(&mut cache, 1, 8, 25, 10);
        stand(&mut cache, 2, 8, 25, 20);
        assert_eq!(cache.find(1, |held| *held == 10), None);
        assert_eq!(cache.held_bytes, 20);
        stand(&mut cache, 3, 8, 25, 30);
        assert_eq!(cache.find(2, |held| *held == 20), None);
        assert_eq!(cache.find(3, |held| *held == 30), Some(&30));
        assert_eq!(cache.held_bytes, 30);
    }

    /// A same-key entry replaces its predecessor and
    /// stands newest, so the next eviction takes the
    /// entry that stood beside it, not the replaced
    /// key.
    #[test]
    fn same_key_replaces_and_stands_newest() {
        let mut cache = FrontCache::default();
        stand(&mut cache, 1, 2, usize::MAX, 10);
        stand(&mut cache, 2, 2, usize::MAX, 20);
        stand(&mut cache, 1, 2, usize::MAX, 10);
        assert_eq!(cache.order.len(), 2);
        assert_eq!(cache.held_bytes, 30);
        stand(&mut cache, 3, 2, usize::MAX, 30);
        assert_eq!(cache.find(2, |held| *held == 20), None);
        assert_eq!(cache.find(1, |held| *held == 10), Some(&10));
    }
}

/// A geometry judged and packed whole, standing
/// at the front of the vertex judgement: a draw naming
/// the same linked program, guest attributes, vertex
/// rows and index bytes by shared allocation, under
/// the same stride, primitive, index count and width,
/// replays the packed rows and clamped indices whole
/// instead of re-judging its layout, re-packing its
/// rows and re-copying its indices. The source
/// allocations stand held strong, so no address can be
/// reused by another geometry while the entry stands,
/// and the device answers the layout judged against -
/// its fetchable formats and vertex limits - are the
/// recorder's own for its whole life. Anything else
/// judges fresh whole and stands at the front in its
/// turn; the geometry ring still places every draw,
/// replayed or not, so its refusal stands per draw.
struct GeometryFront {
    linked: std::sync::Arc<vitars_shader::LinkedProgram>,
    attributes: std::sync::Arc<[vitars_platform::gpu::GxpAttr]>,
    vertices: std::sync::Arc<[u8]>,
    indices: std::sync::Arc<[u8]>,
    vertex_stride: u32,
    primitive: u32,
    index_count: u32,
    index_u32: bool,
    plan_attributes: Vec<PackedAttribute>,
    stride: u32,
    packed_bytes: usize,
    upload_bytes: usize,
    geometry: std::sync::Arc<[u8]>,
    vertex_bytes: usize,
    whole_count: u32,
    width: IndexWidth,
}

/// A linked program, standing at the front of
/// the link judgement: a draw naming the same vertex,
/// fragment and patched-against programs, guest
/// attributes, bound textures, fragment SA bank and
/// fragment memory windows by shared allocation,
/// under the same device, pass and state words whole
/// and the same emission epoch, replays the linked
/// program instead of preparing its options and
/// calling the memoised link again. The source
/// allocations stand held strong, so no address can
/// be reused by another draw while the entry stands;
/// the options the allocations do not name - the
/// dual-source ask the fragment bytes and banks
/// judge, the zero-bias units the bound textures
/// name, the guest attributes the attribute list
/// spells - are functions of those allocations
/// whole, and the epoch names the emission arms the
/// link spelled under. Anything else prepares and
/// links fresh whole and stands at the front in its
/// turn; a link that fails stands nowhere, so its
/// refusal judges per draw as before.
struct LinkFront {
    vprog: std::sync::Arc<[u8]>,
    fprog: std::sync::Arc<[u8]>,
    patched: std::sync::Arc<[u8]>,
    attributes: std::sync::Arc<[vitars_platform::gpu::GxpAttr]>,
    asked: bool,
    zero_bias_units: u64,
    dest_multisampled: bool,
    written_mask: u32,
    device_dual: bool,
    raw64: bool,
    depth_only: bool,
    alpha_single: bool,
    blend_mask: u8,
    fragment_enabled: bool,
    samples: u32,
    epoch: u64,
    fragment_elided: bool,
    linked: std::sync::Arc<vitars_shader::LinkedProgram>,
}

/// One draw shape's judged answers whole: the module
/// words, the fixed-function state and the clip pair
/// key, standing at the front of their three
/// judgements. A title hands every draw fresh bank
/// and texture-set allocations under one shape, so
/// planning re-judged the same words spelling, state
/// equations and pair identity a draw - each a hash
/// probe, an equation walk or a front compare of its
/// own. The entry names every input the three judge
/// from whole: the linked allocation and the program
/// blobs by shared allocation, held strong so no
/// address recycles under it, the guest and scene
/// state words, the module spelling and device, and
/// the dual-source ask the pair key folds. Anything
/// differing in one word judges fresh whole and
/// stands at the front in its turn; a refusal stands
/// nowhere, so it judges per draw as before. The
/// module cache's own recency stands untouched on a
/// hit - the words stand held here whole, and a
/// shape leaving the front re-asks the cache beside
/// it - where the pixels spell the same either way.
struct ShapeFront {
    linked: std::sync::Arc<vitars_shader::LinkedProgram>,
    vprog: std::sync::Arc<[u8]>,
    fprog: std::sync::Arc<[u8]>,
    patched: std::sync::Arc<[u8]>,
    guest: GuestState,
    scene: SceneState,
    spelling: Spelling,
    device: ShaderDevice,
    dual_pair: bool,
    words: std::sync::Arc<[u32]>,
    state: JudgedState,
    pair_key: u64,
}

impl ShapeFront {
    fn matches(
        &self,
        linked: &std::sync::Arc<vitars_shader::LinkedProgram>,
        gxp: &vitars_platform::gpu::GxpRecompile,
        guest: &GuestState,
        scene: &SceneState,
        spelling: Spelling,
        device: ShaderDevice,
        dual_pair: bool,
    ) -> bool {
        std::sync::Arc::ptr_eq(&self.linked, linked)
            && std::sync::Arc::ptr_eq(&self.vprog, &gxp.vprog)
            && std::sync::Arc::ptr_eq(&self.fprog, &gxp.fprog)
            && std::sync::Arc::ptr_eq(&self.patched, &gxp.fprog_patched_vprog)
            && self.guest == *guest
            && self.scene == *scene
            && self.spelling == spelling
            && self.device == device
            && self.dual_pair == dual_pair
    }

    fn same_key(&self, other: &Self) -> bool {
        std::sync::Arc::ptr_eq(&self.linked, &other.linked)
            && std::sync::Arc::ptr_eq(&self.vprog, &other.vprog)
            && std::sync::Arc::ptr_eq(&self.fprog, &other.fprog)
            && std::sync::Arc::ptr_eq(&self.patched, &other.patched)
            && self.guest == other.guest
            && self.scene == other.scene
            && self.spelling == other.spelling
            && self.device == other.device
            && self.dual_pair == other.dual_pair
    }
}

/// The last chain refused whole in planning or
/// recording, standing for an early refusal of the
/// same chain shape: a gameplay scene the plan judge
/// refuses refused again every frame after planning
/// and staging every draw, then the software picture
/// drew anyway, so the whole plan was waste. The
/// signature is exact words, never a hash: scene and
/// target fields, every draw's scalar state, texture
/// identities, and the shared allocations planning
/// reads by pointer and length. Those allocations
/// stand held strong beside the signature, so no
/// address in it can be recycled by different bytes
/// while the memo stands, as the fronts above hold
/// theirs. One entry only, the last refused shape.
/// Every sixteenth matching chain plans whole again,
/// so a shape retained state or a setting later makes
/// eligible recovers within sixteen frames instead of
/// standing refused for the run; the other fifteen
/// refuse before any draw plans or stages, under the
/// same named detail the full refusal carried.
struct RefusalMemo {
    signature: Vec<u64>,
    _held_bytes: Vec<std::sync::Arc<[u8]>>,
    _held_attrs: Vec<std::sync::Arc<[vitars_platform::gpu::GxpAttr]>>,
    _held_textures: Vec<std::sync::Arc<[vitars_platform::gpu::GxpTex]>>,
    refusal: MemoRefusal,
    repeats: u64,
}

/// One memoised refusal whole, in the family the full
/// refusal carried: a plan refusal, an unsupported
/// shape and a recorder guest-shape refusal all refuse
/// the same exact chain again before any pass plans,
/// where only the last stood memoised and a plan
/// refusal re-staged every draw a frame to refuse at
/// the same site. Device and present failures stand
/// outside: they name the device, not the shape.
enum MemoRefusal {
    Refused {
        reason: IneligibleReason,
        detail: String,
    },
    Unsupported(&'static str),
    GuestShape(String),
}

impl MemoRefusal {
    fn of(why: &GuestError) -> Option<MemoRefusal> {
        match why {
            GuestError::Refused { reason, detail } => Some(MemoRefusal::Refused {
                reason: *reason,
                detail: detail.clone(),
            }),
            GuestError::Unsupported(what) => Some(MemoRefusal::Unsupported(what)),
            GuestError::Recorder(RecorderError::Refused(PlanRefusal::GuestShape(detail))) => {
                Some(MemoRefusal::GuestShape(detail.clone()))
            }
            GuestError::Recorder(_) => None,
        }
    }

    fn error(&self) -> GuestError {
        match self {
            MemoRefusal::Refused { reason, detail } => GuestError::Refused {
                reason: *reason,
                detail: format!("{detail};memo=1"),
            },
            MemoRefusal::Unsupported(what) => GuestError::Unsupported(what),
            MemoRefusal::GuestShape(detail) => GuestError::Recorder(RecorderError::Refused(
                PlanRefusal::GuestShape(format!("{detail};memo=1")),
            )),
        }
    }
}

/// Matching chains between full retries of a memoised
/// refusal; see [`RefusalMemo`].
const REFUSAL_MEMO_RETRY: u64 = 16;

/// The exact signature words one chain plans under,
/// and - where `hold` stands - the shared allocations
/// those words name by pointer, held so the pointers
/// keep naming the same bytes. Fixed-function vertex
/// and index bytes stand by length alone beside the
/// guest allocations: a chain whose draws carry no
/// guest payload plans from those bytes, so it earns
/// no memo and `None` answers, rather than a signature
/// a recycled buffer could counterfeit.
fn chain_signature(
    scenes: &[RenderScene],
    clear: [f32; 4],
    writeback_texels: u32,
    settings: (u64, u64),
    hold: bool,
) -> Option<(
    Vec<u64>,
    Vec<std::sync::Arc<[u8]>>,
    Vec<std::sync::Arc<[vitars_platform::gpu::GxpAttr]>>,
    Vec<std::sync::Arc<[vitars_platform::gpu::GxpTex]>>,
)> {
    let mut words: Vec<u64> = Vec::new();
    let mut held_bytes = Vec::new();
    let mut held_attrs = Vec::new();
    let mut held_textures = Vec::new();
    let push = |words: &mut Vec<u64>, word: u64| words.push(word);
    push(&mut words, u64::from(writeback_texels));
    push(&mut words, settings.0);
    push(&mut words, settings.1);
    for lane in clear {
        push(&mut words, u64::from(lane.to_bits()));
    }
    push(&mut words, scenes.len() as u64);
    for scene in scenes {
        match &scene.target {
            None => push(&mut words, 0),
            Some(target) => {
                push(&mut words, 1);
                for word in [
                    target.data_addr,
                    target.width,
                    target.height,
                    target.format,
                    u32::from(target.gamma),
                    u32::from(target.msaa_downscale),
                    target.multisample,
                    target.stride_px,
                ] {
                    push(&mut words, u64::from(word));
                }
            }
        }
        for word in [
            u64::from(scene.depth_min.to_bits()),
            u64::from(scene.depth_scale.to_bits()),
            u64::from(scene.depth_addr),
            u64::from(scene.stencil_addr),
            u64::from(scene.depth_load_addr),
            u64::from(scene.stencil_clear),
            u64::from(scene.depth_clear.to_bits()),
            scene.depth_extent.map_or(0, |(w, _)| u64::from(w) + 1),
            scene.depth_extent.map_or(0, |(_, h)| u64::from(h)),
            u64::from(scene.depth_extent_ambiguous),
            u64::from(scene.zls_control),
            scene.draws.len() as u64,
        ] {
            push(&mut words, word);
        }
        for draw in &scene.draws {
            let Some(gxp) = &draw.gxp else {
                return None;
            };
            match &draw.space {
                DrawSpace::Mvp(mvp) => {
                    push(&mut words, 1);
                    for lane in mvp {
                        push(&mut words, u64::from(lane.to_bits()));
                    }
                }
                DrawSpace::Ndc => push(&mut words, 2),
                DrawSpace::Pixel => push(&mut words, 3),
            }
            for word in [
                draw.vertices.len() as u64,
                draw.indices.len() as u64,
                u64::from(draw.index_count),
                u64::from(draw.opaque),
                u64::from(draw.exposure.to_bits()),
                u64::from(draw.shader_only),
                u64::from(draw.region_clip.mode),
                u64::from(draw.viewport_enable),
                u64::from(draw.two_sided),
            ] {
                push(&mut words, word);
            }
            for word in draw.region_clip.rect {
                push(&mut words, u64::from(word));
            }
            for lane in draw.viewport {
                push(&mut words, u64::from(lane.to_bits()));
            }
            for word in draw.stencil {
                push(&mut words, u64::from(word));
            }
            for lane in draw
                .material
                .tint
                .iter()
                .chain(&draw.material.light_dir)
                .chain(&draw.material.light_col)
                .chain(&draw.material.ambient)
            {
                push(&mut words, u64::from(lane.to_bits()));
            }
            match &draw.texture {
                None => push(&mut words, 0),
                Some(tex) => {
                    push(&mut words, 1);
                    for word in [
                        tex.key,
                        tex.rgba.decode_id(),
                        tex.guest_mips
                            .as_ref()
                            .map_or(0, |mips| mips.texels.decode_id()),
                        u64::from(tex.data_addr),
                        u64::from(tex.width),
                        u64::from(tex.height),
                        u64::from(tex.faces),
                        u64::from(tex.row_bytes),
                        u64::from(tex.base_format),
                        u64::from(tex.swizzle),
                        u64::from(tex.levels),
                        u64::from(tex.mip_filter),
                        u64::from(tex.lod_min),
                        u64::from(tex.gamma),
                        u64::from(tex.guest_bytes_unwritten),
                        u64::from(tex.compressed.is_some()),
                        u64::from(tex.planar_yuv.is_some()),
                        u64::from(tex.raw.is_some()),
                    ] {
                        push(&mut words, word);
                    }
                }
            }
            for alloc in [
                &gxp.vprog,
                &gxp.fprog,
                &gxp.fprog_patched_vprog,
                &gxp.vert_sa,
                &gxp.frag_sa,
                &gxp.vertices,
                &gxp.indices,
            ] {
                push(&mut words, alloc.as_ptr() as u64);
                push(&mut words, alloc.len() as u64);
                if hold {
                    held_bytes.push(alloc.clone());
                }
            }
            for windows in [&gxp.mem_windows, &gxp.frag_mem_windows, &gxp.frag_store_windows] {
                push(&mut words, windows.len() as u64);
                for (addr, bytes) in windows {
                    push(&mut words, u64::from(*addr));
                    push(&mut words, bytes.as_ptr() as u64);
                    push(&mut words, bytes.len() as u64);
                    if hold {
                        held_bytes.push(bytes.clone());
                    }
                }
            }
            push(&mut words, gxp.attributes.as_ptr() as u64);
            push(&mut words, gxp.attributes.len() as u64);
            push(&mut words, gxp.textures.as_ptr() as u64);
            push(&mut words, gxp.textures.len() as u64);
            push(&mut words, gxp.vertex_textures.as_ptr() as u64);
            push(&mut words, gxp.vertex_textures.len() as u64);
            if hold {
                held_attrs.push(gxp.attributes.clone());
                held_textures.push(gxp.textures.clone());
                held_textures.push(gxp.vertex_textures.clone());
            }
            for word in [
                u64::from(gxp.frag_sa_addr),
                u64::from(gxp.vertex_stride),
                u64::from(gxp.index_count),
                u64::from(gxp.index_u32),
                u64::from(gxp.primitive),
                u64::from(gxp.depth_write),
                u64::from(gxp.depth_func),
                gxp.depth_bias.0 as i64 as u64,
                gxp.depth_bias.1 as i64 as u64,
                u64::from(gxp.cull_mode),
                u64::from(gxp.fragment_program_enabled),
                u64::from(gxp.fprog_header),
                u64::from(gxp.blend),
                u64::from(gxp.viewport_enable),
                u64::from(gxp.two_sided),
            ] {
                push(&mut words, word);
            }
            for word in gxp.blend_state {
                push(&mut words, u64::from(word));
            }
            for lane in gxp.viewport {
                push(&mut words, u64::from(lane.to_bits()));
            }
            for word in gxp.stencil {
                push(&mut words, u64::from(word));
            }
        }
    }
    Some((words, held_bytes, held_attrs, held_textures))
}

fn unsupported(what: &'static str) -> GuestError {
    GuestError::Unsupported(what)
}

/// A retained-plane refusal under its family, as the
/// proven chain names it: an inexact plane meeting is
/// a texture refusal, a plane that cannot sample
/// per-sample is DepthLoad, and a stencil byte no
/// surface carries is StencilState.
fn plane_refusal(reason: IneligibleReason, detail: &'static str) -> GuestError {
    GuestError::Refused {
        reason,
        detail: detail.to_string(),
    }
}

fn record_shape(shapes: &mut Vec<(String, u64)>, shape: String) {
    if let Some(at) = shapes.iter().position(|(held, _)| *held == shape) {
        shapes[at].1 += 1;
    } else if shapes.len() < 16 {
        shapes.push((shape, 1));
    } else if let Some(at) = shapes.iter().position(|(held, _)| held == "other") {
        shapes[at].1 += 1;
    } else {
        shapes.push(("other".to_string(), 1));
    }
}

/// The recovered destination blend the linker named, in
/// the `state` judgement's spelling.
fn dest_blend_of(linked: Option<vitars_shader::module::DestBlend>) -> Option<DestBlend> {
    let factor = |factor: vitars_shader::module::BlendFactor| match factor {
        vitars_shader::module::BlendFactor::Zero => DestFactor::Zero,
        vitars_shader::module::BlendFactor::One => DestFactor::One,
        vitars_shader::module::BlendFactor::Src => DestFactor::Src,
        vitars_shader::module::BlendFactor::SrcAlpha => DestFactor::SrcAlpha,
        vitars_shader::module::BlendFactor::OneMinusSrcAlpha => DestFactor::OneMinusSrcAlpha,
    };
    linked.map(|blend| DestBlend {
        colour: DestTerm {
            src: factor(blend.color.src),
            dst: factor(blend.color.dst),
        },
        alpha: DestTerm {
            src: factor(blend.alpha.src),
            dst: factor(blend.alpha.dst),
        },
    })
}

/// Whether destination reads may stand in place at all:
/// the opt-out knob, read once as the proven path reads
/// it, restoring the split-and-copy serving whole on a
/// device whose feedback loop misbehaves.
fn dest_input_enabled() -> bool {
    use std::sync::OnceLock;
    static OFF: OnceLock<bool> = OnceLock::new();
    input_enabled(*OFF.get_or_init(|| vitars_platform::knobs::flag(OPT_OUT_KNOB)))
}

/// The extent one scene rasterises at: its colour
/// target's, else a depth-only pass's stated depth
/// extent where a depth surface names it inside the
/// surface cap. `None` where neither states one.
fn scene_extent(scene: &RenderScene) -> Option<(u32, u32)> {
    match scene.target.as_ref() {
        Some(target) => Some((target.width, target.height)),
        None => depth_only_extent(scene),
    }
}

/// A depth-only pass's stated extent: no colour target,
/// a depth surface named, and an extent inside the
/// surface cap, as extraction spells it.
fn depth_only_extent(scene: &RenderScene) -> Option<(u32, u32)> {
    if scene.target.is_some() || scene.depth_addr == 0 {
        return None;
    }
    let (width, height) = scene.depth_extent?;
    (width != 0
        && height != 0
        && width <= vitars_platform::gpu::MAX_SURFACE_EXTENT
        && height <= vitars_platform::gpu::MAX_SURFACE_EXTENT)
        .then_some((width, height))
}

fn ranges_meet(addr: u32, bytes: u64, other: u32, other_bytes: u64) -> bool {
    bytes > 0
        && other_bytes > 0
        && u64::from(addr) < u64::from(other).saturating_add(other_bytes)
        && u64::from(other) < u64::from(addr).saturating_add(bytes)
}

/// What one pass contributes to a chain, as the proven
/// chain judges it. A pass with no draws produces no
/// pass at all, whatever surface or depth bits it
/// names, unless a later pass samples its depth plane
/// exact and it names no colour target: that depth-only
/// clear draws at its stated extent. A pass whose draws
/// all skip likewise paints and samples nothing: it
/// records its start where a later pass reads its
/// colour surface, draws its depth clear, load or store
/// where it is depth-only and a store or later sample
/// stands, skips exact where nothing reads it, and
/// refuses whole where a colour pass's depth store or
/// later depth sample would have read the attachment it
/// cleared or loaded. A pass drawing into no named
/// surface paints a surface nothing can sample, compose
/// onto or write back, so skipping it is exact while it
/// stores no depth, writes no guest memory through a
/// store window, and no later pass samples its depth; a
/// depth-only pass whose store or sample stands draws.
/// Every other shape draws.
type ChainPass = PassDisposition;

/// One pass's disposition with the retain flag and the
/// depth knob stated whole, as fact extraction judges
/// it at its entry: one spelling for the chain submit
/// and the extraction verdict alike.
fn chain_pass(scene: &RenderScene, retain_depth: bool, colour_read: bool) -> ChainPass {
    chain_pass_disposition(
        scene,
        Some(retain_depth),
        colour_read,
        Some(crate::renderer::knobs::zls_on()),
    )
    .expect("a stated retain flag and depth knob decide every disposition")
}

/// descriptor crossing it refuses whole named.
fn plane_writer_of(scene: &RenderScene, samples: u32) -> Option<PlaneWriter> {
    let tiled = match scene.zls_control & 0x0001_1000 {
        0 => false,
        0x0001_1000 => true,
        _ => return None,
    };
    if scene.depth_addr == 0 {
        return None;
    }
    let guest_format = scene.zls_control & 0x07EE_E000;
    match guest_format {
        // DF32, DF32M, D16, packed S8D24: no separate
        // stencil plane to name.
        0x0004_4000 | 0x000C_C000 | 0x0244_4000 | 0x0126_6000 => {}
        // DF32_S8, DF32M_S8: the depth plane stands
        // exact whether a stencil plane is named or
        // not; unnamed, its bytes are nowhere to
        // inject from and no range claims them.
        0x0006_6000 | 0x000E_E000 => {}
        // S8 alone: the stencil plane is the whole
        // surface, named or nowhere to inject from.
        0x0002_2000 if scene.stencil_addr != 0 => {}
        _ => return None,
    }
    let (width, height) = scene_extent(scene)?;
    // A multisampled writer's plane stands as its
    // stored sample grid, the layout the window ranges
    // price and a depth store writes: grid samples a
    // row over grid rows, each sample the retained
    // image's own at its raster texel. The writer
    // spells that grid whole, so a crossing injects
    // sample for sample as a single-sample writer
    // injects texel for texel.
    let (scale_x, scale_y) = match samples {
        1 => (1, 1),
        2 => (2, 1),
        4 => (2, 2),
        _ => return None,
    };
    let width = width.saturating_mul(scale_x);
    let height = height.saturating_mul(scale_y);
    if width == 0 || height == 0 {
        return None;
    }
    Some(PlaneWriter {
        depth_addr: scene.depth_addr,
        stencil_addr: scene.stencil_addr,
        width,
        height,
        stride_samples: ((((scene.zls_control >> 3) & 0xff) + 1) * 32).max(width),
        guest_format,
        tiled,
    })
}

/// Which chain passes a later pass samples the depth
/// or stencil plane of exact, or crosses into it from
/// an earlier colour surface, so the writer retains
/// its surface for the chain even where the guest
/// never stores it. Judged whole before any pass
/// records, in one reverse pass over the later
/// bindings: exact plane descriptors at the writer's
/// raster extent or a stored grid over it, and mixed
/// descriptors whose tight rows cross the writer's
/// planes while an earlier target stands under the
/// descriptor's range, the colour part the mixed
/// reconstruction paints from.
fn retain_depth_flags(scenes: &[RenderScene], setting: Setting) -> Vec<bool> {
    let mut later: std::collections::HashSet<(u32, u32, u32, bool)> =
        std::collections::HashSet::new();
    // Later descriptors a mixed reconstruction could
    // spell, whole: their tight rows decide the crossing.
    let mut later_mixed: Vec<SampleDescriptor> = Vec::new();
    let mut flags = vec![false; scenes.len()];
    for (index, scene) in scenes.iter().enumerate().rev() {
        // The writer's raster extent: its colour
        // target's, else a depth-only pass's stated
        // extent, whose empty clear a later sample still
        // reads. A pass with draws all skipping writes
        // its plane only through the clear or load it
        // records, so the verdict stands for it too.
        let writer = match scene.target.as_ref() {
            Some(target) if !scene.draws.is_empty() => Some((
                target.data_addr,
                target.width,
                target.height,
                target.multisample,
                target.msaa_downscale,
            )),
            _ => depth_only_extent(scene).map(|(width, height)| (0, width, height, 0, false)),
        };
        // A pass no draw touches a plane in, naming no
        // hand-off and no stencil plane beside a
        // DF32_S8 spelling, names no complete surface
        // at all: retaining it would force the
        // attachment and its clear onto a plane nobody
        // wrote, the claim a depthless pass stands
        // without. A depth-only clear, a hand-off, a
        // depth test or write, a stencil state past
        // the default and a complete surface named
        // whole each touch or claim the plane.
        let extent = scene_extent(scene);
        let touches_plane = scene.target.is_none()
            || scene.zls_control & 0x6 != 0
            || scene
                .draws
                .iter()
                .filter(|draw| draw_rasterises(draw, extent))
                .any(|draw| {
                    draw_needs_depth(
                        draw.gxp
                            .as_ref()
                            .map(|gxp| (gxp.depth_func, gxp.depth_write)),
                    )
                })
            || stencil_needed(
                &StencilNeed::default(),
                scene.draws.iter().map(|draw| DrawStencil {
                    rasterises: draw_rasterises(draw, extent),
                    stencil: draw.gxp.as_ref().map(|gxp| (gxp.stencil, gxp.two_sided)),
                }),
            );
        let stale_plane_name = !touches_plane
            && matches!(scene.zls_control & 0x07EE_E000, 0x0006_6000 | 0x000E_E000)
            && scene.stencil_addr == 0;
        if scene.depth_addr != 0
            && !stale_plane_name
            && let Some((colour_addr, width, height, guest_mode, downscale)) = writer
        {
            let extents = [
                (width, height),
                (width.saturating_mul(2), height),
                (width.saturating_mul(2), height.saturating_mul(2)),
            ];
            let plane = |addr: u32, stencil_plane: bool| {
                addr != 0
                    && addr != colour_addr
                    && extents.iter().any(|&(width, height)| {
                        later.contains(&(addr, width, height, stencil_plane))
                    })
            };
            flags[index] = plane(scene.depth_addr, false) || plane(scene.stencil_addr, true);
            let samples = SceneSampleFacts {
                draws_anything: !scene.draws.is_empty(),
                depth_only: scene.target.is_none(),
                raw64: scene
                    .target
                    .as_ref()
                    .is_some_and(|target| vitars_platform::gpu::raw64_color_format(target.format)),
                guest_mode,
                downscale,
            }
            .judge(|| false, || setting)
            .unwrap_or(0);
            if !flags[index]
                && let Some(writer) = plane_writer_of(scene, samples)
            {
                // Any later mixed descriptor crossing
                // the writer's tight bytes retains it,
                // wherever its colour anchor stands: the
                // anchor may stand from an earlier chain,
                // and the mixed judgement alone decides
                // whether colour touches. Retaining a
                // writer no crossing spells costs one
                // sample-only surface for the chain.
                flags[index] = later_mixed.iter().any(|descriptor| {
                    writer.ranges().iter().any(|&(addr, bytes)| {
                        descriptor_tight_intersects_range(descriptor, addr, bytes)
                    })
                });
            }
        }
        // Only a rasterising draw samples anything: a
        // skipping draw's bindings retain no writer.
        for bound in scene
            .draws
            .iter()
            .filter(|draw| draw_rasterises(draw, extent))
            .filter_map(|draw| draw.gxp.as_ref())
            .flat_map(|gxp| gxp.textures.iter().chain(gxp.vertex_textures.iter()))
        {
            let tex = &bound.tex;
            if tex.faces == 1
                && !tex.gamma
                && tex.compressed.is_none()
                && tex.raw.is_none()
                && tex.planar_yuv.is_none()
                && let Some(spelling) = depth_spelling(tex.base_format, tex.swizzle)
                && spelling
                    .tight_row_bytes(tex.width)
                    .is_some_and(|tight| tex.row_bytes >= tight)
            {
                later.insert((tex.data_addr, tex.width, tex.height, spelling.stencil_plane));
            }
            // A gamma or mip-chained reader crosses in
            // the same byte space: gamma routes the
            // decoded image and the declared levels
            // route below the base level, never which
            // writer's bytes stand in it, so either
            // retains a mixed writer as a plain reader
            // does.
            if tex.faces == 1
                && tex.compressed.is_none()
                && tex.raw_identity_layout()
                && tex.planar_yuv.is_none()
                && retained_spelling(tex.base_format, tex.swizzle).is_some()
                && !later_mixed.iter().any(|held| {
                    held.addr == tex.data_addr
                        && held.width == tex.width
                        && held.height == tex.height
                        && held.row_bytes == tex.row_bytes
                        && held.base_format == tex.base_format
                })
            {
                later_mixed.push(SampleDescriptor {
                    addr: tex.data_addr,
                    width: tex.width,
                    height: tex.height,
                    faces: tex.faces,
                    compressed: false,
                    planar_yuv: false,
                    raw_identity: true,
                    supported: true,
                    row_bytes: tex.row_bytes,
                    base_format: tex.base_format,
                    selector: tex.swizzle,
                    seam_bytes: 4,
                    seam: Seam::Byte,
                    gamma: tex.gamma,
                    mips: tex.levels != 1,
                    float_chain: false,
                    guest_unwritten: tex.guest_bytes_unwritten,
                    colour_anchored: false,
                });
            }
        }
    }
    flags
}

/// Whether the last draw into one target painted a
/// region small enough for a writeback, though the
/// target whole stands over the cap: the region clip
/// rectangle where it bounds the paint, else the
/// viewport span. Such a target's bytes are named
/// for the writeback crop, and a final one keeps its
/// readback instead of presenting in place, exactly
/// as the proven chain names it.
fn painted_region_small(scenes: &[RenderScene], data_addr: u32, cap_texels: u32) -> bool {
    let Some(draw) = scenes
        .iter()
        .rev()
        .find(|scene| {
            scene
                .target
                .as_ref()
                .is_some_and(|target| target.data_addr == data_addr)
        })
        .and_then(|scene| scene.draws.last())
    else {
        return false;
    };
    let small = |width: u64, height: u64| width.saturating_mul(height) <= u64::from(cap_texels);
    if matches!(
        draw.region_clip.mode,
        RegionClip::OUTSIDE | RegionClip::INSIDE
    ) {
        let [x0, y0, x1, y1] = draw.region_clip.rect;
        if small(
            u64::from(x1.saturating_sub(x0)).saturating_add(1),
            u64::from(y1.saturating_sub(y0)).saturating_add(1),
        ) {
            return true;
        }
    }
    if draw.viewport_enable == SCE_GXM_VIEWPORT_DISABLED {
        return false;
    }
    let [xo, xs, yo, ys, ..] = draw.viewport;
    if ![xo, xs, yo, ys].iter().all(|value| value.is_finite()) {
        return false;
    }
    let span = |offset: f32, scale: f32| {
        let lo = (offset - scale.abs()).max(0.0);
        let hi = (offset + scale.abs()).max(0.0).ceil();
        (hi - lo).max(0.0) as u64
    };
    small(span(xo, xs), span(yo, ys))
}

/// The overlay crops over `keys` in record order for
/// one descriptor spelling - a sampled window, or the
/// seed a composing pass starts from: where every
/// surface whose tight rows touch the descriptor's
/// spells the meeting row segments in the guest byte
/// space, at whatever pitch the descriptor walks it,
/// in four-byte words at word-aligned segments: the
/// descriptor's tight row rounded up to whole words
/// is the width judged here, so a narrower spelling
/// reconstructs its byte rows in word space. A
/// surface meeting only pitch padding
/// claims no texel and stands aside; one touching
/// tight rows any other way, or past the crop cap,
/// makes the overlay unspellable whole, never
/// half-copied. The crops spell into the caller's
/// empty shell whole and stand there where the
/// overlay spells; where it does not, the shell
/// stands empty again for its return, its grown
/// capacity standing for the next attempt, as the
/// reference shape holds its surface state across
/// scenes instead of gathering it afresh.
pub(super) fn overlay_crops(
    keys: &[ColourKey],
    addr: u32,
    width: u32,
    height: u32,
    row_bytes: u32,
    crops: &mut Vec<GuestTextureCrop>,
    pricing: &mut PlanListPricing,
) -> bool {
    debug_assert!(crops.is_empty());
    let stood = crops.capacity();
    // The descriptor rows are an arithmetic
    // progression generated where walked, never a
    // list a judgement beside the crops themselves.
    let rows = RowIntervals::full(
        u128::from(addr),
        u128::from(row_bytes),
        u128::from(width) * 4,
        height,
    );
    let (lo, hi) = (rows.lo(), rows.hi());
    let mut judged = true;
    for key in keys {
        let mut budget = MAX_INTERVALS;
        let Some(tight) = tight_intervals(key, None, lo, hi, &mut budget) else {
            judged = false;
            break;
        };
        if !intervals_intersect(tight, rows) {
            continue;
        }
        // A narrower-stride surface prices its pitch
        // at its stored width, as the chain prices its
        // range whole, so it seeds and samples at that
        // pitch like any tight writer.
        let spellable = key.format == 0
            && key.width > 0
            && key.height > 0
            && addr.is_multiple_of(4)
            && key.addr.is_multiple_of(4)
            && row_bytes >= width * 4;
        if !spellable {
            judged = false;
            break;
        }
        // Each descriptor row is a byte interval
        // in the guest space; where it meets this
        // surface's tight rows, the meeting
        // segment is one crop. A differing pitch
        // walks diagonally through the surface
        // and a row crossing its edge splits at
        // the edge, exactly as the guest bytes
        // lie. Consecutive rows meeting at the
        // same offset merge into one taller crop,
        // so the same-pitch window stays one copy.
        let stride = i128::from(key.pitch_px()) * 4;
        let tight = i128::from(key.width) * 4;
        let mut unspellable = false;
        let before = crops.len();
        for (row_start, row_end, y) in rows {
            let rel_start = row_start as i128 - i128::from(key.addr);
            let rel_end = row_end as i128 - i128::from(key.addr);
            let first = ((rel_start - tight).div_euclid(stride) + 1).max(0);
            let last = (rel_end - 1)
                .div_euclid(stride)
                .min(i128::from(key.height) - 1);
            for sy in first..=last {
                let seg_start = rel_start.max(sy * stride);
                let seg_end = rel_end.min(sy * stride + tight);
                if seg_end <= seg_start {
                    continue;
                }
                if (seg_start - sy * stride) % 4 != 0
                    || (seg_start - rel_start) % 4 != 0
                    || (seg_end - seg_start) % 4 != 0
                {
                    // A segment splitting a word: no
                    // crop spells it whole.
                    unspellable = true;
                    break;
                }
                let crop = GuestTextureCrop {
                    key: *key,
                    src_x: ((seg_start - sy * stride) / 4) as u32,
                    src_y: sy as u32,
                    dst_x: ((seg_start - rel_start) / 4) as u32,
                    dst_y: y,
                    width: ((seg_end - seg_start) / 4) as u32,
                    height: 1,
                };
                match crops.last_mut() {
                    Some(last)
                        if last.key == crop.key
                            && last.src_x == crop.src_x
                            && last.dst_x == crop.dst_x
                            && last.width == crop.width
                            && last.src_y + last.height == crop.src_y
                            && last.dst_y + last.height == crop.dst_y =>
                    {
                        last.height += 1;
                    }
                    _ => pricing.push(crops, crop),
                }
                if crops.len() > MAX_TEXTURE_CROPS {
                    break;
                }
            }
            if crops.len() > MAX_TEXTURE_CROPS || unspellable {
                break;
            }
        }
        if unspellable {
            judged = false;
            break;
        }
        if crops.len() == before || crops.len() > MAX_TEXTURE_CROPS {
            // Tight rows touch but no segment
            // spells them, or the overlay stands
            // past its crop cap: unspellable whole.
            judged = false;
            break;
        }
    }
    pricing.stood(crops, stood);
    if !judged {
        crops.clear();
    }
    judged
}

/// The overlay in guest bytes over `keys` in record
/// order, where texel crops cannot spell it whole:
/// every surface whose tight rows touch the
/// descriptor's paints the meeting byte segments
/// into the picture's tight rows, at whatever
/// alignment the descriptor and the surfaces stand -
/// a texel-unaligned composition or descriptor
/// stands byte-shifted exactly as guest memory
/// lies, a narrow row or a segment splitting a word
/// paints its bytes whole, and an overlay past the
/// crop cap stands as segments instead of
/// rectangles. A narrower-stride surface prices its
/// pitch at its stored width, as the crops spell it.
/// A surface meeting only pitch padding claims no
/// byte and stands aside; one touching tight rows in
/// a form nothing here reads, or past the segment
/// cap, makes the overlay unspellable whole, never
/// half-painted. The groups and their segments
/// spell into the caller's shells whole, as the
/// crops beside them spell.
pub(super) fn overlay_segments(
    keys: &[ColourKey],
    addr: u32,
    width: u32,
    height: u32,
    row_bytes: u32,
    desc_bpp: usize,
    word_row: u32,
    groups: &mut Vec<GuestSeedBytes>,
    segment_shells: &mut Vec<Vec<(usize, usize, usize)>>,
    pricing: &mut PlanListPricing,
) -> bool {
    debug_assert!(groups.is_empty());
    let stood = groups.capacity();
    // The groups spell into the caller's empty shell
    // whole, each group's segments into a shell the
    // lent pool stands; where the overlay does not
    // spell, every segment shell returns to the pool
    // and the group shell stands empty again for its
    // return, as the crops beside them spell.
    let fail = |groups: &mut Vec<GuestSeedBytes>,
                segment_shells: &mut Vec<Vec<(usize, usize, usize)>>| {
        for group in groups.drain(..) {
            segment_shells.push(group.segments);
        }
        false
    };
    if width == 0 || height == 0 || row_bytes == 0 || desc_bpp == 0 || word_row == 0 {
        return fail(groups, segment_shells);
    }
    let tight_row = u128::from(width) * desc_bpp as u128;
    let rows = RowIntervals::full(u128::from(addr), u128::from(row_bytes), tight_row, height);
    let (lo, hi) = (rows.lo(), rows.hi());
    let mut segments_total = 0usize;
    for key in keys {
        let mut budget = MAX_INTERVALS;
        let Some(tight) = tight_intervals(key, None, lo, hi, &mut budget) else {
            pricing.stood(groups, stood);
            return fail(groups, segment_shells);
        };
        if !intervals_intersect(tight, rows) {
            continue;
        }
        let Some(geometry) = SurfaceGeometry::new(*key) else {
            pricing.stood(groups, stood);
            return fail(groups, segment_shells);
        };
        // A descriptor texel wider than the surface's
        // own stands whole here: the segments paint
        // guest bytes, not texels, so the wider texel
        // reconstructs from the narrower surface's
        // bytes exactly as the proven CPU
        // materialisation reconstructs it.
        // Each descriptor row meets the tight rows it
        // overlaps in guest order; a narrow row stands
        // closer than its word row, so consecutive rows
        // overlap each other and a tight row can meet
        // several of them whole.
        // The widest standing segment shell answers
        // first, as the plan pools beside it spell.
        let widest = segment_shells
            .iter()
            .enumerate()
            .max_by_key(|(_, shell)| shell.capacity())
            .map(|(at, _)| at);
        let mut segments = widest
            .map(|at| segment_shells.swap_remove(at))
            .unwrap_or_default();
        debug_assert!(segments.is_empty());
        let segments_stood = segments.capacity();
        let mut unspellable = false;
        // The tight rows walk by a standing cursor: it
        // advances past the rows this descriptor row
        // left behind, and a clone of it scans the rows
        // this row meets, which a narrow pitch may meet
        // again whole beside the next row.
        let mut tight_cursor = tight;
        let mut tight_peek = tight_cursor.next();
        for (row_start, row_end, y) in rows {
            while tight_peek.is_some_and(|(_, tight_end, _)| tight_end <= row_start) {
                tight_peek = tight_cursor.next();
            }
            let mut scan_cursor = tight_cursor;
            let mut scan_peek = tight_peek;
            while let Some((tight_start, tight_end, sy)) = scan_peek {
                if tight_start >= row_end {
                    break;
                }
                let seg_start = row_start.max(tight_start);
                let seg_end = row_end.min(tight_end);
                if seg_end <= seg_start {
                    continue;
                }
                let dst =
                    usize::try_from(u128::from(y) * u128::from(word_row) + (seg_start - row_start));
                let src = usize::try_from(
                    u128::from(sy) * geometry.tight
                        + (seg_start - (u128::from(key.addr) + u128::from(sy) * geometry.pitch)),
                );
                let len = usize::try_from(seg_end - seg_start);
                let (Ok(dst), Ok(src), Ok(len)) = (dst, src, len) else {
                    unspellable = true;
                    break;
                };
                match segments.last_mut() {
                    Some(last) if last.0 + last.2 == dst && last.1 + last.2 == src => {
                        last.2 += len;
                    }
                    _ => pricing.push(&mut segments, (dst, src, len)),
                }
                if segments.len() > MAX_SEED_SEGMENTS {
                    unspellable = true;
                    break;
                }
                scan_peek = scan_cursor.next();
            }
            if unspellable {
                break;
            }
        }
        pricing.stood(&segments, segments_stood);
        if unspellable || segments.is_empty() {
            segment_shells.push(segments);
            pricing.stood(groups, stood);
            return fail(groups, segment_shells);
        }
        segments_total += segments.len();
        if segments_total > MAX_SEED_SEGMENTS {
            segment_shells.push(segments);
            pricing.stood(groups, stood);
            return fail(groups, segment_shells);
        }
        pricing.push(
            groups,
            GuestSeedBytes {
                key: *key,
                segments,
            },
        );
    }
    pricing.stood(groups, stood);
    true
}

/// One clear colour as the target format's own guest
/// texel bytes, quantised as the attachment store
/// quantises it: the self window's clear start stands
/// in these bytes whole. Formats no window converts
/// answer the plain word.
fn encode_clear_texel(format: u32, clear: [f32; 4]) -> [u8; 8] {
    let lane = |value: f32, max: f32| (value.clamp(0.0, 1.0) * max).round() as u32;
    let mut out = [0u8; 8];
    match format {
        // Packed 5-6-5 in the low word.
        0x3000_0000 => {
            let word =
                lane(clear[0], 31.0) | (lane(clear[1], 63.0) << 5) | (lane(clear[2], 31.0) << 11);
            out[..2].copy_from_slice(&(word as u16).to_le_bytes());
        }
        // Alpha alone, then the single lanes.
        0x8090_0000 => out[0] = lane(clear[3], 255.0) as u8,
        0x8080_0000 => out[0] = lane(clear[0], 255.0) as u8,
        0xF000_0000 => {
            let half = vitars_platform::gpu::f32_to_half(clear[0]);
            out[..2].copy_from_slice(&half.to_le_bytes());
        }
        // F11F11F10 small float lanes in one word.
        0x2100_0000 => {
            let small = |value: f32, mant_bits: u32| -> u32 {
                if value.is_nan() || value <= 0.0 {
                    return 0;
                }
                let bits = value.to_bits();
                let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
                let mant = bits & 0x7f_ffff;
                if exp <= 0 {
                    let shift = (1 - exp) as u32 + (23 - mant_bits);
                    if shift >= 25 {
                        return 0;
                    }
                    let full = mant | 0x80_0000;
                    return (full + (1 << (shift - 1))) >> shift;
                }
                if exp >= 31 {
                    return (31 << mant_bits) | ((1 << mant_bits) - 1);
                }
                let shift = 23 - mant_bits;
                let rounded = mant + (1 << (shift - 1));
                if rounded >> 23 != 0 {
                    return ((exp as u32 + 1) << mant_bits).min(31 << mant_bits);
                }
                ((exp as u32) << mant_bits) | (rounded >> shift)
            };
            let word = small(clear[0], 6) | (small(clear[1], 6) << 11) | (small(clear[2], 5) << 22);
            out[..4].copy_from_slice(&word.to_le_bytes());
        }
        _ => {
            for (index, value) in clear.iter().enumerate() {
                out[index] = lane(*value, 255.0) as u8;
            }
        }
    }
    out
}

/// The surface diagnostic's draw lines for one sampled
/// chain's non-final scenes: the target each names and
/// each draw's blend, depth, cull and binding counts,
/// capped per scene with the remainder counted. The
/// final scene is the composite already audited
/// innocent; the upstream scenes are where a zero
/// surface is made, so their state logs beside the
/// statistics that name it.
/// One planned scene's substitution verdict in the
/// proven spelling: each planned draw's declared units
/// with the serving that answered them - direct where
/// a retained surface binds exact, convert-byte where
/// a reconstruction decodes its spelling, cpu-or-self
/// where crops or the live self window paint it,
/// leave where guest bytes upload or a depth plane
/// converts, dummy where nothing stood bound. The
/// first six draws and eight units a stage stand, as
/// the proven line bounds itself.
fn substitution_verdict_line(scene_index: usize, plan: &GuestScenePlan) -> String {
    fn action(plan: &GuestTexturePlan) -> &'static str {
        if plan.dummy {
            "dummy"
        } else if plan.source.is_some() {
            "direct"
        } else if plan.depth.is_some() {
            "leave"
        } else if matches!(
            plan.retained,
            Some(super::texture::RetainedSpelling::Convert { .. })
        ) {
            "convert-byte"
        } else if plan.self_live
            || !plan.crops.is_empty()
            || !plan.overlay_bytes.is_empty()
            || !plan.injections.is_empty()
            || plan.zero_base
        {
            "cpu-or-self"
        } else {
            "leave"
        }
    }
    let mut parts = Vec::new();
    for (draw_index, draw) in plan.draws.iter().take(6).enumerate() {
        for texture in draw.fragment_textures.iter().take(8) {
            parts.push(format!(
                "d{draw_index}f u{}:{}",
                texture.unit,
                action(texture)
            ));
        }
        for texture in draw.vertex_textures.iter().take(8) {
            parts.push(format!(
                "d{draw_index}v u{}:{}",
                texture.unit,
                action(texture)
            ));
        }
    }
    format!("scene {scene_index} substitution [{}]", parts.join(" "))
}

fn surface_draw_lines(scenes: &[RenderScene]) -> Vec<String> {
    let mut lines = Vec::new();
    let non_final = scenes.len().saturating_sub(1).min(16);
    for (scene_index, scene) in scenes[..non_final].iter().enumerate() {
        lines.push(format!(
            "scene {scene_index} header: target {} depth {:#x} stencil {:#x} depth-load {:#x} zls {:#x} draws {}",
            scene.target.as_ref().map_or_else(
                || "none".to_string(),
                |target| format!(
                    "{:#x} {}x{} fmt {:#x} gamma {}",
                    target.data_addr, target.width, target.height, target.format, target.gamma
                )
            ),
            scene.depth_addr,
            scene.stencil_addr,
            scene.depth_load_addr,
            scene.zls_control,
            scene.draws.len()
        ));
        for (draw_index, draw) in scene.draws.iter().take(6).enumerate() {
            let Some(gxp) = draw.gxp.as_ref() else {
                lines.push(format!(
                    "scene {scene_index} draw {draw_index}: no guest shader (fixed-function) indices {}",
                    draw.index_count
                ));
                continue;
            };
            lines.push(format!(
                "scene {scene_index} draw {draw_index}: frag-enabled {} blend {:?} depth func {} write {} cull {} space {} indices {} prim {} viewport {:?} frag-bind {} vert-bind {}",
                gxp.fragment_program_enabled,
                gxp.blend_state,
                gxp.depth_func,
                gxp.depth_write,
                gxp.cull_mode,
                match draw.space {
                    DrawSpace::Mvp(_) => "mvp",
                    DrawSpace::Ndc => "ndc",
                    DrawSpace::Pixel => "pixel",
                },
                gxp.index_count,
                gxp.primitive,
                draw.viewport,
                gxp.textures.len(),
                gxp.vertex_textures.len(),
            ));
        }
        if scene.draws.len() > 6 {
            lines.push(format!(
                "scene {scene_index}: {} more draws not logged",
                scene.draws.len() - 6
            ));
        }
    }
    lines
}


/// One retained serving already staged by the scene now
/// planning: its plan shape whole beside the stage it
/// staged under, texels dropped under the proof the
/// plan carries, so a later binding of the same
/// serving in the same scene plans empty beside that
/// stage and records as the hit the first binding's
/// serving answers - the first binding records first and
/// builds or proves that serving - instead of staging
/// the same zero base, guest levels or clear texels
/// again per draw. Cleared at every scene's plan, where
/// the standing serving itself answers at record.
struct StagedServing {
    mix: u64,
    plan: GuestTexturePlan,
}

/// The families `plan_ms` splits into whole, in
/// summary order: a scene's setup, extraction and
/// judgement beside each draw's link, memory windows,
/// shape, geometry, textures and uniforms, and the
/// draw work no named family holds. The families are
/// flat and cover planning whole, so their times sum
/// back to `plan_ms` and a phone log names the
/// dominant family instead of one total alone.
#[derive(Clone, Copy)]
enum PlanFamily {
    Setup,
    Extract,
    Judge,
    Link,
    Window,
    Shape,
    Geometry,
    Texture,
    Uniform,
    DrawOther,
}

impl PlanFamily {
    const ALL: [Self; 10] = [
        Self::Setup,
        Self::Extract,
        Self::Judge,
        Self::Link,
        Self::Window,
        Self::Shape,
        Self::Geometry,
        Self::Texture,
        Self::Uniform,
        Self::DrawOther,
    ];

    fn at(self) -> usize {
        self as usize
    }
}

/// One scene plan's family times and entry counts,
/// carried beside the plan whole: entering a family
/// counts it, resuming one stands the segment without
/// a second count, and the plan's exit flushes the
/// standing segment whole, a refusal's included, so
/// no early return drops its family's time.
struct PlanTiming {
    totals: [std::time::Duration; PlanFamily::ALL.len()],
    calls: [u64; PlanFamily::ALL.len()],
    current: Option<PlanFamily>,
    mark: std::time::Instant,
}

impl PlanTiming {
    fn new() -> Self {
        Self {
            totals: [std::time::Duration::ZERO; PlanFamily::ALL.len()],
            calls: [0; PlanFamily::ALL.len()],
            current: None,
            mark: std::time::Instant::now(),
        }
    }

    fn enter(&mut self, family: PlanFamily) {
        self.resume(family);
        self.calls[family.at()] += 1;
    }

    fn resume(&mut self, family: PlanFamily) {
        // One clock read a switch whole: the standing
        // segment closes at the same instant the next
        // one opens, so the split stands beside the
        // total without a second read a draw family.
        let now = std::time::Instant::now();
        if let Some(standing) = self.current.replace(family) {
            self.totals[standing.at()] += now.duration_since(self.mark);
        }
        self.mark = now;
    }

    fn flush(&mut self) {
        if let Some(family) = self.current.take() {
            self.totals[family.at()] += self.mark.elapsed();
        }
    }
}

/// The standing family totals a recorder's summary
/// names beside `plan_ms` whole.
#[derive(Default)]
struct PlanTotals {
    totals: [std::time::Duration; PlanFamily::ALL.len()],
    calls: [u64; PlanFamily::ALL.len()],
}

impl PlanTotals {
    fn absorb(&mut self, timing: PlanTiming) {
        for family in PlanFamily::ALL {
            self.totals[family.at()] += timing.totals[family.at()];
            self.calls[family.at()] += timing.calls[family.at()];
        }
    }

    fn ms(&self, family: PlanFamily) -> f64 {
        self.totals[family.at()].as_secs_f64() * 1000.0
    }

    fn calls(&self, family: PlanFamily) -> u64 {
        self.calls[family.at()]
    }
}

/// The guest recorder: the device-owning recorder beside
/// the frame slots and the governed plan state one scene
/// plans against. Constructed where the default or
/// the exact knob value selects it.
pub struct GuestRecorder {
    recorder: Recorder,
    frames: FrameRing,
    modules: ModuleCache,
    geometry: GeometryRing,
    staging: StagingRing,
    uniforms: UniformRing,
    clip: ClipFeed,
    /// Extraction draw judgements standing when this
    /// recorder opened, so its summary counts its own.
    extract_at_open: (u64, u64),
    /// Retained servings the scene now planning already
    /// staged whole, by plan shape and texel source: a
    /// later binding of one plans empty beside its stage
    /// and records as its hit, so serving staged bytes
    /// grow with the scene's distinct servings, never
    /// its draws.
    staged_servings: Vec<StagedServing>,
    /// The next serving stage whole, never reused: a
    /// pooled serving adopts the stage a full binding
    /// proves it under, so an empty binding answers only
    /// from the serving its own scene staged or proved.
    serving_stage_next: u64,
    /// Serving texels staged in planning, counted where
    /// they stage whole beside the plain staged count.
    serving_staged: u64,
    /// Bindings the serving staged dedup answered whole.
    serving_staged_dedup: u64,
    /// Planning knob values read whole: the mip arms
    /// and the anisotropy cap stand constant across a
    /// scene, so the count grows with scenes planned,
    /// never with the draws or textures binding them.
    knob_reads: u64,
    /// Geometry allocations planning stands per draw and
    /// the bytes they hold whole: one allocation a draw
    /// is the shape, its packed rows, zero vertex and
    /// clamped indices in one block recording uploads
    /// in place, never a clamped copy and a widened
    /// index list beside the packed rows.
    geometry_allocs: u64,
    geometry_bytes: u64,
    /// Linked-program judgements stood whole across
    /// extraction and planning, and the asks a standing
    /// judgement answered whole: one judgement a draw
    /// serves the resource pricing, the draw facts and
    /// the plan, so judgements grow with draws planned,
    /// never with the sites asking about them.
    link_judgements: u64,
    link_shared: u64,
    /// Destination answers stood whole across extraction
    /// and planning, and the asks a standing answer
    /// answered whole: one answer a draw serves the
    /// resource pricing, the draw facts, the link and
    /// planning's reader scan, clip feed and draw plan,
    /// so answers grow with draws planned, never with
    /// the sites asking about them.
    dest_answers: u64,
    dest_shared: u64,
    /// Window-position answers the scale gate decoded
    /// whole and the asks the memo answered beside them:
    /// whether a fragment reads its window position or
    /// takes an explicit derivative recompiles it whole,
    /// so decodes grow with distinct fragment blobs the
    /// gate meets, never with the draws over them.
    window_answers: u64,
    window_shared: u64,
    /// Linked-attribute allocations planning stands per
    /// draw and the bytes they hold whole: one allocation
    /// a draw is the shape, the layout judgement's packed
    /// rows standing into the draw plan as they stand,
    /// never a linked list and a plan list copied beside
    /// them.
    linked_attribute_allocs: u64,
    linked_attribute_bytes: u64,
    /// Guest-attribute spelling allocations across
    /// extraction and planning, the payload bytes they
    /// hold whole, and the asks a standing spelling
    /// answered: one spelling a distinct shared
    /// attribute list is the shape, extraction and
    /// planning answering from it whole instead of
    /// spelling the list a draw at each site.
    guest_attr_allocs: u64,
    guest_attr_bytes: u64,
    guest_attr_shared: u64,
    /// Overlay list allocations across extraction and
    /// planning, the allocated capacity bytes they
    /// hold whole, and the asks a standing overlay
    /// answered: extraction's crops and byte groups
    /// stand for planning beside them, never rebuilt
    /// at the second site whole.
    overlay_allocs: u64,
    overlay_bytes: u64,
    overlay_shared: u64,
    overlay_reused: u64,
    /// Extraction list allocations, the allocated
    /// capacity bytes they hold whole, and the takes
    /// a standing shell answered: extraction's linked
    /// judgement and destination answer lists stand
    /// in shells planning returns where it spent
    /// them, sharing the scene lists' pools beside
    /// them, never gathered afresh a pass.
    extraction_list_allocs: u64,
    extraction_list_bytes: u64,
    extraction_list_reused: u64,
    /// Mixed judgement inner list allocations, bytes
    /// and standing-shell reuses beside them.
    mixed_list_allocs: u64,
    mixed_list_bytes: u64,
    mixed_list_reused: u64,
    /// The mixed judgement's inner list shells
    /// standing across scenes whole, lent to each
    /// judgement and returned empty beside it, the
    /// plan's injection shells included once planning
    /// copied their segments out whole.
    mixed_scratch: MixedScratch,
    /// The overlay judgements extraction stood for
    /// the scene now planning, by descriptor and
    /// meeting identity: planning shares a standing
    /// judgement's crops or byte groups into pooled
    /// shells where its descriptor matches, the
    /// last expected binding taking them whole, and
    /// what no binding took returns its shells to
    /// the plan pools when the next scene plans
    /// beside it.
    bound_overlays: Vec<OverlayJudgement>,
    /// Whether the device fetches each attribute format
    /// asked about, memoised: the answer is the device's
    /// whole, and planning asks it per attribute.
    fetchable: Vec<(FetchFormat, bool)>,
    /// Texture plans judged under a whole key, in
    /// mix buckets: a later draw binding the same
    /// texture under the same descriptor replays the
    /// plan whole instead of re-judging claims,
    /// descriptor, mips and the device answers its
    /// neighbour just judged, however many distinct
    /// textures the scene binds beside it. Only a
    /// plan staging no texels and naming no window
    /// of the scene's own target stands here, so a
    /// replay places nothing, reads no written
    /// rectangle and clones no texel bytes. At every
    /// scene the memos a pending upload or an
    /// own window answered leave whole; a resident
    /// memo stands across scenes and chains alike,
    /// its resident proof re-judged at every replay
    /// and its knob words compared whole, where
    /// clearing it a chain re-judged every resident
    /// texture's descriptor on the chain's first
    /// draw, and a serving or retained memo stands
    /// across its chain's scenes, its store mix and
    /// ranges re-proved at every replay, where
    /// clearing it a scene re-judged every retained
    /// texture a scene beside the serving pool
    /// already answering its draws whole.
    texture_plans: Vec<TexturePlanMemo>,
    texture_plan_index: vitars_platform::fasthash::FxHashMap<u64, usize>,
    /// Scenes planned whole, counted at each scene's
    /// open: a texture memo naming an earlier scene
    /// re-proves its store and ranges before it
    /// replays, where one naming this scene stands
    /// in the store and ranges it judged in alone.
    plan_scene_count: u64,
    tex_plan_hits: u64,
    tex_plan_misses: u64,
    /// Packed geometries, replayed whole where a draw
    /// names their allocations again.
    geometry_front: FrontCache<GeometryFront>,
    geometry_front_hits: u64,
    geometry_front_misses: u64,
    /// SA banks carried by reference into the plan,
    /// padded only where recording writes them.
    uniform_banks_carried: u64,
    /// Linked programs, replayed whole where a draw
    /// names their allocations again.
    link_front: FrontCache<LinkFront>,
    link_front_hits: u64,
    link_front_misses: u64,
    /// Draw shapes' words, state and pair key,
    /// replayed whole where a draw names the shape
    /// again.
    shape_front: FrontCache<ShapeFront>,
    shape_front_hits: u64,
    shape_front_misses: u64,
    /// Test seam: deny the in-place spelling whole, as
    /// the opt-out knob does, so the copy split records
    /// at one sample beside the multisampled shapes.
    #[cfg(test)]
    force_dest_copy: bool,
    scenes_recorded: u64,
    draws_recorded: u64,
    scenes_refused: u64,
    chains_recorded: u64,
    chains_refused: u64,
    /// Refused chains by eligibility family, and the
    /// two named buckets no family covers: a shape
    /// outside this slice and a recorder refusal. The
    /// summary names them whole, so a phone log says
    /// which family keeps the software picture standing
    /// instead of one total alone.
    refusals_by_reason: RefusalCounts,
    refusals_unsupported: u64,
    refusals_unsupported_by: Vec<(&'static str, u64)>,
    refusals_recorder: u64,
    /// Recorder refusals by named site, and the last
    /// refusal's whole site-and-values detail: the
    /// summary names the exact condition a phone log
    /// must identify, not one recorder total.
    refusals_recorder_by: Vec<(String, u64)>,
    refusals_last_detail: String,
    /// The last refused chain shape, for its early
    /// refusal; see [`RefusalMemo`].
    refusal_memo: Option<RefusalMemo>,
    refusal_memo_hits: u64,
    /// Final images that no longer stood retained at
    /// their handback or finish, dropped whole beside
    /// the retained state they left standing.
    final_image_gone: u64,
    /// Chains submitted whole, the surface diagnostic's
    /// sampling count: every thirtieth under its knob
    /// forces its passes to read back.
    chains_submitted: u64,
    /// Declared sampler units no texture stood bound
    /// at, served the transparent-black dummy whole:
    /// counted beside the proven chain's own counter,
    /// so a phone log says whether a black picture
    /// sampled nothing at all.
    dummy_binds: u64,
    /// One submitted chain stands held across a guest
    /// frame, unfinished: nothing else records,
    /// invalidates or presents a CPU picture until its
    /// finish drains it.
    pending_chain: bool,
    chains_deferred: u64,
    chains_finished_deferred: u64,
    chains_deferred_readback: u64,
    defer_refused: [u64; 2],
    depth_writebacks: u64,
    depth_writeback_held: u64,
    finish_wait_total: std::time::Duration,
    /// CPU time planning and recording submitted
    /// chains whole, beside the fence wait: the split
    /// a phone log needs between recording cost and
    /// GPU execution cost.
    chain_record_total: std::time::Duration,
    /// That whole split by site: the previous present's
    /// fence wait at the chain head, planning each
    /// pass, and the one submission, beside the
    /// recorder's own build and record totals, so a
    /// phone log names which site a slow chain paid.
    wait_present_total: std::time::Duration,
    plan_total: std::time::Duration,
    /// That plan total split by family whole, with
    /// each family's entry count beside its time.
    plan_families: PlanTotals,
    submit_total: std::time::Duration,
    /// Direct answers that stood as candidates and
    /// fell back whole: a tight-covering surface the
    /// direct conversion window refused, and a float
    /// depth lane that converted instead of binding
    /// its plane direct.
    direct_convert_fail: u64,
    depth_direct_miss: u64,
    convert_shapes: Vec<(String, u64)>,
    depth_shapes: Vec<(String, u64)>,
    /// Planned direct conversions whose descriptor
    /// texel and a source texel both stand a whole
    /// number of guest words, so the gather loads each
    /// word its last writer holds whole in one texel
    /// instead of gathering its bytes one by one.
    convert_word_plans: u64,
}

impl GuestRecorder {
    /// Headless opening for tests inside the crate;
    /// production reaches this through
    /// [`GuestRecorder::open_android`].
    #[cfg(test)]
    pub(crate) fn open() -> Result<Self, GuestError> {
        Ok(Self::over(Recorder::open()?))
    }

    #[cfg(test)]
    pub(crate) fn open_with_cache_dir(
        cache_dir: &std::path::Path,
    ) -> Result<Self, GuestError> {
        Ok(Self::over(Recorder::open_with_cache_dir(cache_dir)?))
    }

    #[cfg(test)]
    pub(crate) fn driver_cache_loaded_bytes(&self) -> usize {
        self.recorder.driver_cache_loaded_bytes()
    }

    /// Deny the in-place destination spelling whole in
    /// tests, as the opt-out knob does on a device.
    #[cfg(test)]
    pub(crate) fn force_dest_copy(&mut self) {
        self.force_dest_copy = true;
    }

    #[cfg_attr(not(any(test, target_os = "android")), allow(dead_code))]
    fn over(recorder: Recorder) -> Self {
        Self {
            recorder,
            frames: FrameRing::new(FRAMES_IN_FLIGHT),
            modules: ModuleCache::new(),
            geometry: GeometryRing::default(),
            staging: StagingRing::default(),
            uniforms: UniformRing::default(),
            clip: ClipFeed::default(),
            extract_at_open: super::facts::extract_draw_counts(),
            staged_servings: Vec::new(),
            serving_stage_next: 1,
            serving_staged: 0,
            serving_staged_dedup: 0,
            knob_reads: 0,
            geometry_allocs: 0,
            geometry_bytes: 0,
            link_judgements: 0,
            link_shared: 0,
            dest_answers: 0,
            dest_shared: 0,
            window_answers: 0,
            window_shared: 0,
            linked_attribute_allocs: 0,
            linked_attribute_bytes: 0,
            guest_attr_allocs: 0,
            guest_attr_bytes: 0,
            guest_attr_shared: 0,
            overlay_allocs: 0,
            overlay_bytes: 0,
            overlay_shared: 0,
            overlay_reused: 0,
            extraction_list_allocs: 0,
            extraction_list_bytes: 0,
            extraction_list_reused: 0,
            mixed_list_allocs: 0,
            mixed_list_bytes: 0,
            mixed_list_reused: 0,
            mixed_scratch: MixedScratch::default(),
            bound_overlays: Vec::new(),
            fetchable: Vec::new(),
            texture_plans: Vec::new(),
            texture_plan_index: vitars_platform::fasthash::FxHashMap::default(),
            plan_scene_count: 0,
            tex_plan_hits: 0,
            tex_plan_misses: 0,
            geometry_front: FrontCache::default(),
            geometry_front_hits: 0,
            geometry_front_misses: 0,
            uniform_banks_carried: 0,
            link_front: FrontCache::default(),
            link_front_hits: 0,
            link_front_misses: 0,
            shape_front: FrontCache::default(),
            shape_front_hits: 0,
            shape_front_misses: 0,
            #[cfg(test)]
            force_dest_copy: false,
            scenes_recorded: 0,
            draws_recorded: 0,
            scenes_refused: 0,
            chains_recorded: 0,
            chains_refused: 0,
            refusals_by_reason: [0; IneligibleReason::ALL.len()],
            refusals_unsupported: 0,
            refusals_unsupported_by: Vec::new(),
            refusals_recorder: 0,
            refusals_recorder_by: Vec::new(),
            refusals_last_detail: String::new(),
            refusal_memo: None,
            refusal_memo_hits: 0,
            final_image_gone: 0,
            chains_submitted: 0,
            dummy_binds: 0,
            pending_chain: false,
            chains_deferred: 0,
            chains_finished_deferred: 0,
            chains_deferred_readback: 0,
            defer_refused: [0; 2],
            depth_writebacks: 0,
            depth_writeback_held: 0,
            finish_wait_total: std::time::Duration::ZERO,
            chain_record_total: std::time::Duration::ZERO,
            wait_present_total: std::time::Duration::ZERO,
            plan_total: std::time::Duration::ZERO,
            plan_families: PlanTotals::default(),
            submit_total: std::time::Duration::ZERO,
            direct_convert_fail: 0,
            depth_direct_miss: 0,
            convert_shapes: Vec::new(),
            depth_shapes: Vec::new(),
            convert_word_plans: 0,
        }
    }

    pub fn scenes_recorded(&self) -> u64 {
        self.scenes_recorded
    }

    /// Whether creation enabled mirror clamp, as the
    /// sampler judge read it for every bound texture.
    #[cfg(test)]
    pub(crate) fn sampler_mirror_clamp_to_edge(&self) -> bool {
        self.recorder.sampler_mirror_clamp_to_edge()
    }

    pub fn draws_recorded(&self) -> u64 {
        self.draws_recorded
    }

    pub fn scenes_refused(&self) -> u64 {
        self.scenes_refused
    }

    pub fn chains_recorded(&self) -> u64 {
        self.chains_recorded
    }

    pub fn chains_refused(&self) -> u64 {
        self.chains_refused
    }

    /// Count one refused chain whole under its family,
    /// or under the named bucket its error carries.
    fn note_chain_refused(&mut self, why: &GuestError) {
        self.chains_refused += 1;
        match why {
            GuestError::Refused { reason, detail } => {
                record_refusal(&mut self.refusals_by_reason, *reason);
                self.refusals_last_detail = format!(
                    "{};{}",
                    reason.as_str().replace(' ', "_"),
                    detail
                        .chars()
                        .map(|ch| {
                            if ch.is_whitespace() || matches!(ch, '[' | ']' | '=') {
                                '_'
                            } else {
                                ch
                            }
                        })
                        .take(160)
                        .collect::<String>()
                );
            }
            GuestError::Unsupported(what) => {
                self.refusals_unsupported += 1;
                match self
                    .refusals_unsupported_by
                    .iter_mut()
                    .find(|(name, _)| name == what)
                {
                    Some((_, count)) => *count += 1,
                    None => self.refusals_unsupported_by.push((what, 1)),
                }
                self.refusals_last_detail =
                    format!("unsupported;{}", what.replace(' ', "_"));
            }
            GuestError::Recorder(why) => {
                self.refusals_recorder += 1;
                let detail = match why {
                    RecorderError::Refused(PlanRefusal::GuestShape(detail)) => detail.clone(),
                    RecorderError::Refused(refusal) => format!("plan.{refusal:?}"),
                    RecorderError::NoDevice => "recorder.no_device".to_string(),
                    RecorderError::Scene(refusal) => format!("recorder.scene;{refusal:?}"),
                    RecorderError::Vulkan(result) => format!("recorder.vulkan;{result:?}"),
                    RecorderError::SurfaceLost => "recorder.surface_lost".to_string(),
                    RecorderError::Shader(why) => format!("recorder.shader;{why}"),
                    RecorderError::PresentRefused(refusal) => {
                        format!("recorder.present_refused;{refusal:?}")
                    }
                    RecorderError::Present(why) => format!("recorder.present;{why}"),
                    RecorderError::ChainPending => "recorder.chain_pending".to_string(),
                };
                let site = detail
                    .split(';')
                    .next()
                    .unwrap_or("recorder")
                    .to_string();
                let site = if self.refusals_recorder_by.len() >= 32
                    && !self
                        .refusals_recorder_by
                        .iter()
                        .any(|(name, _)| *name == site)
                {
                    "other".to_string()
                } else {
                    site
                };
                match self
                    .refusals_recorder_by
                    .iter_mut()
                    .find(|(name, _)| *name == site)
                {
                    Some((_, count)) => *count += 1,
                    None => self.refusals_recorder_by.push((site, 1)),
                }
                self.refusals_last_detail = detail;
            }
        }
    }

    /// Stand one refused chain's exact shape in the
    /// memo whole, signature and held allocations
    /// together, so the same shape next frame refuses
    /// before any pass plans or stages. A refusal the
    /// memo does not spell - a device or present
    /// failure - leaves the standing memo whole.
    fn memoise_refusal(
        &mut self,
        scenes: &[RenderScene],
        clear: [f32; 4],
        writeback_texels: u32,
        settings: (u64, u64),
        why: &GuestError,
    ) {
        let Some(refusal) = MemoRefusal::of(why) else {
            return;
        };
        if let Some((signature, held_bytes, held_attrs, held_textures)) =
            chain_signature(scenes, clear, writeback_texels, settings, true)
        {
            self.refusal_memo = Some(RefusalMemo {
                signature,
                _held_bytes: held_bytes,
                _held_attrs: held_attrs,
                _held_textures: held_textures,
                refusal,
                repeats: 0,
            });
        }
    }

    /// Whether one submitted chain stands held across
    /// a guest frame, its finish still owed.
    pub fn chain_pending(&self) -> bool {
        self.pending_chain
    }

    /// Guest queue submissions behind the fence: one a
    /// chain, however many passes it carried.
    pub fn guest_submissions(&self) -> u64 {
        self.recorder.guest_submissions()
    }

    pub fn chains_deferred(&self) -> u64 {
        self.chains_deferred
    }

    pub fn chains_finished_deferred(&self) -> u64 {
        self.chains_finished_deferred
    }

    pub fn frames_held(&self) -> usize {
        self.frames.held()
    }

    pub fn module_cache(&self) -> &ModuleCache {
        &self.modules
    }

    pub fn guest_pipelines_cached(&self) -> usize {
        self.recorder.guest_pipelines_cached()
    }

    /// The structured line a caller logs beside the proven
    /// renderer's own: what recorded, what refused whole,
    /// and the plan caches' standing.
    pub fn summary(&self) -> String {
        let (colour_held, depth_held, surface_bytes) = self.recorder.guest_surfaces_held();
        let (quad_presents, quad_uploads, quad_pipelines) = self.recorder.present_counts();
        let (presented, suboptimal, out_of_date) = self.recorder.present_outcomes();
        let (pool_held, pool_created, pool_reused, pool_transient) =
            self.recorder.guest_pool_summary();
        let (tex_img_pool, tex_img_created, tex_img_reused) =
            self.recorder.guest_texture_image_summary();
        let (aux_fb_pool, aux_fb_created, aux_fb_reused) =
            self.recorder.guest_aux_framebuffer_summary();
        let (
            host_held,
            host_created,
            host_reused,
            host_pool_bytes,
            host_maps,
            host_writes,
            host_reads,
        ) = self.recorder.guest_host_pool_summary();
        let (
            tex_hits,
            tex_misses,
            tex_uploads,
            tex_cached,
            tex_bytes,
            tex_evicted,
            tex_invalidated,
            samplers,
            tex_servings,
            tex_serving_dedup,
            tex_staged,
            tex_scanned,
        ) = self.recorder.guest_texture_summary();
        let (
            pipelines,
            pipe_hits,
            pipe_misses,
            pipe_evicted,
            layouts,
            pipeline_attr_allocs,
            pipeline_attr_bytes,
            pipeline_attr_shared,
            sample_shaded_draws,
            resolve_draws,
            pipe_scanned,
        ) = self.recorder.guest_pipeline_summary();
        let (dual_hits, dual_misses) = super::facts::dest_answers_counts();
        let (
            desc_pools_held,
            desc_pools_created,
            desc_pools_reused,
            desc_set_allocs,
            desc_set_updates,
            desc_set_bundles_held,
            desc_sets_retained,
            desc_sets_reused,
            desc_sets_allocated,
            desc_write_allocs,
            desc_write_bytes,
            desc_write_reused,
            desc_writes_desired,
            desc_writes,
            desc_writes_skipped,
        ) = self.recorder.guest_descriptor_summary();
        let (object_allocs, object_bytes, object_reused) = self.recorder.guest_object_summary();
        let (pass_list_allocs, pass_list_bytes, pass_list_reused) =
            self.recorder.guest_pass_list_summary();
        let (patch_entry_allocs, patch_entry_bytes, patch_entry_reused) =
            self.recorder.guest_patch_entry_summary();
        let (inner_list_allocs, inner_list_bytes, inner_list_reused) =
            self.recorder.guest_inner_list_summary();
        let (plan_list_allocs, plan_list_bytes, plan_list_reused) =
            self.recorder.guest_plan_list_summary();
        let (sampler_list_allocs, sampler_list_bytes, sampler_list_reused) =
            self.recorder.guest_sampler_list_summary();
        let (serving_plan_allocs, serving_plan_bytes, serving_plan_reused) =
            self.recorder.guest_serving_plan_summary();
        let (row_cover_allocs, row_cover_bytes, row_cover_reused) =
            self.recorder.guest_row_cover_summary();
        let (texel_allocs, texel_bytes, texel_reused) = self.recorder.guest_texel_summary();
        let (scene_list_allocs, scene_list_bytes, scene_list_reused) =
            self.recorder.guest_scene_list_summary();
        let (window_list_allocs, window_list_bytes, window_list_reused) =
            self.recorder.guest_window_list_summary();
        format!(
            "refounded guest: shader_f16={} scenes={} draws={} refused={} chains={} chains_refused={} \
             refused_by=[{}] refused_unsupported={} unsupported_by=[{}] refused_recorder={} refused_recorder_by=[{}] refused_detail=[{}] refused_memo_hits={} final_gone={} \
             pending={} deferred={} finished_deferred={} deferred_readback={} \
             defer_refused={}/{} depth_writeback={} depth_held={} submissions={} \
             graveyard={} pool={} pool_created={} pool_reused={} pool_transient={} tex_img_pool={} tex_img_created={} tex_img_reused={} aux_fb_pool={} aux_fb_created={} aux_fb_reused={} \
             host_pool={} host_created={} host_reused={} host_pool_bytes={} host_maps={} host_writes={} host_reads={} body_arenas={} body_arena_bytes={} body_resident={} body_resident_hits={} body_resident_bytes={} dummy_binds={} finish_wait_ms={:.1} \
             record_ms={:.1} wait_present_ms={:.1} plan_ms={:.1} plan_setup_ms={:.1} plan_setup_calls={} plan_extract_ms={:.1} plan_extract_calls={} plan_judge_ms={:.1} plan_judge_calls={} plan_link_ms={:.1} plan_link_calls={} plan_window_ms={:.1} plan_window_calls={} plan_shape_ms={:.1} plan_shape_calls={} plan_geom_ms={:.1} plan_geom_calls={} plan_tex_ms={:.1} plan_tex_calls={} plan_uniform_ms={:.1} plan_uniform_calls={} plan_draw_other_ms={:.1} plan_draw_other_calls={} build_ms={:.1} record_pass_ms={:.1} submit_ms={:.1} gpu_ms={:.1} barriers={} bind_skips={} \
             aux_seed={} aux_expand={} aux_resolve={} aux_convert={} \
             aux_depth_convert={} aux_patch={} aux_patch_plane={} aux_patch_colour={} aux_depth_readback={} aux_split={} \
             aux_convert_direct={} convert_rg16={} direct_convert_fail={} depth_direct_miss={} aux_seed_decode={} aux_seed_crop={} aux_seed_direct={} aux_resolve_scaled={} \
             aux_resolve_readback={} aux_resolve_present={} \
             expand_deferred={} expand_materialised={} expand_partial={} expand_adopted={} \
             tex_hits={} tex_misses={} tex_uploads={} tex_cached={} tex_bytes={} \
             tex_evicted={} tex_invalidated={} samplers={} tex_servings={} tex_serving_dedup={} \
             tex_serving_pool={} tex_serving_hits={} tex_serving_evicted={} tex_serving_scanned={} \
             tex_staged={} tex_scanned={} tex_serving_staged={} tex_serving_staged_dedup={} knob_reads={} \
             texel_allocs={} texel_bytes={} texel_reused={} \
             geometry_allocs={} geometry_bytes={} \
             link_judgements={} link_shared={} dest_answers={} dest_shared={} \
             window_answers={} window_shared={} \
             linked_attribute_allocs={} linked_attribute_bytes={} \
             scene_list_allocs={} scene_list_bytes={} scene_list_reused={} \
             extraction_list_allocs={} extraction_list_bytes={} \
             extraction_list_reused={} \
             window_list_allocs={} window_list_bytes={} window_list_reused={} \
             guest_attr_allocs={} guest_attr_bytes={} guest_attr_shared={} \
             overlay_allocs={} overlay_bytes={} overlay_shared={} overlay_reused={} \
             mixed_list_allocs={} mixed_list_bytes={} mixed_list_reused={} \
             row_cover_allocs={} row_cover_bytes={} row_cover_reused={} \
             pipeline_attr_allocs={} pipeline_attr_bytes={} pipeline_attr_shared={} \
             modules={} module_hits={} module_identity_hits={} module_front_hits={} pipelines={} pipe_hits={} pipe_misses={} pipe_scanned={} \
             pipe_evicted={} layouts={} desc_pools_held={} desc_pools_created={} \
             desc_pools_reused={} desc_set_allocs={} desc_set_updates={} \
             desc_set_bundles_held={} desc_sets_retained={} desc_sets_reused={} \
             desc_sets_allocated={} desc_write_allocs={} \
             desc_write_bytes={} desc_write_reused={} desc_writes_desired={} \
             desc_writes={} desc_writes_skipped={} object_allocs={} \
             object_bytes={} object_reused={} pass_list_allocs={} pass_list_bytes={} pass_list_reused={} patch_entry_allocs={} patch_entry_bytes={} patch_entry_reused={} inner_list_allocs={} inner_list_bytes={} inner_list_reused={} plan_list_allocs={} plan_list_bytes={} plan_list_reused={} sampler_list_allocs={} sampler_list_bytes={} sampler_list_reused={} serving_plan_allocs={} serving_plan_bytes={} serving_plan_reused={} dual_hits={} dual_misses={} extract_draw_hits={} extract_draw_misses={} tex_plan_hits={} tex_plan_misses={} geometry_front_hits={} geometry_front_misses={} uniform_banks_carried={} link_front_hits={} link_front_misses={} shape_front_hits={} shape_front_misses={} frames_held={} \
             retained_colour={} retained_depth={} retained_bytes={} \
             present_quad={} present_uploads={} present_final={} present_pipelines={} \
             presented={} suboptimal={} out_of_date={} convert_shapes=[{}] depth_shapes=[{}] convert_word_plans={} sample_shaded_draws={} resolve_draws={} attachment_passes={} aux_pipelines={} format_use_checked={} viewport_checked={} whole_viewport_checked={} framebuffer_checked={} framebuffer_max_w={} framebuffer_max_h={} framebuffer_max_layers={} indexed_index_checked={} indexed_index_max={} full_draw_index_uint32={} dest_sampled_checked={} device_format_queries={} stage_sampled_max={} patch_dispatch_checked={} compute_group_max_x={} compute_group_max_y={} patch_storage_checked={} storage_range={} uniform_align={} uniform_range={} mem_host_type={} mem_device_type={} gpu_timestamp_bits={} alloc_live={} alloc_peak={} alloc_max={} alloc_trimmed={} alloc_refused={} alloc_size_max={} alloc_size_refused={} alloc_heap_peak_permille={} alloc_heap_refused={}",
            u8::from(self.recorder.decision().features.shader_float16),
            self.scenes_recorded,
            self.draws_recorded,
            self.scenes_refused,
            self.chains_recorded,
            self.chains_refused,
            refusal_counts(&self.refusals_by_reason),
            self.refusals_unsupported,
            self.refusals_unsupported_by
                .iter()
                .map(|(name, count)| format!("{name}:{count}"))
                .collect::<Vec<_>>()
                .join(","),
            self.refusals_recorder,
            self.refusals_recorder_by
                .iter()
                .map(|(name, count)| format!("{name}:{count}"))
                .collect::<Vec<_>>()
                .join(","),
            self.refusals_last_detail,
            self.refusal_memo_hits,
            self.final_image_gone,
            u8::from(self.pending_chain),
            self.chains_deferred,
            self.chains_finished_deferred,
            self.chains_deferred_readback,
            self.defer_refused[0],
            self.defer_refused[1],
            self.depth_writebacks,
            self.depth_writeback_held,
            self.recorder.guest_submissions(),
            self.recorder.guest_graveyard_held(),
            pool_held,
            pool_created,
            pool_reused,
            pool_transient,
            tex_img_pool,
            tex_img_created,
            tex_img_reused,
            aux_fb_pool,
            aux_fb_created,
            aux_fb_reused,
            host_held,
            host_created,
            host_reused,
            host_pool_bytes,
            host_maps,
            host_writes,
            host_reads,
            self.recorder.guest_body_arena_summary().0,
            self.recorder.guest_body_arena_summary().1,
            self.recorder.guest_body_arena_summary().2,
            self.recorder.guest_body_arena_summary().3,
            self.recorder.guest_body_arena_summary().4,
            self.dummy_binds,
            self.finish_wait_total.as_secs_f64() * 1000.0,
            self.chain_record_total.as_secs_f64() * 1000.0,
            self.wait_present_total.as_secs_f64() * 1000.0,
            self.plan_total.as_secs_f64() * 1000.0,
            self.plan_families.ms(PlanFamily::Setup),
            self.plan_families.calls(PlanFamily::Setup),
            self.plan_families.ms(PlanFamily::Extract),
            self.plan_families.calls(PlanFamily::Extract),
            self.plan_families.ms(PlanFamily::Judge),
            self.plan_families.calls(PlanFamily::Judge),
            self.plan_families.ms(PlanFamily::Link),
            self.plan_families.calls(PlanFamily::Link),
            self.plan_families.ms(PlanFamily::Window),
            self.plan_families.calls(PlanFamily::Window),
            self.plan_families.ms(PlanFamily::Shape),
            self.plan_families.calls(PlanFamily::Shape),
            self.plan_families.ms(PlanFamily::Geometry),
            self.plan_families.calls(PlanFamily::Geometry),
            self.plan_families.ms(PlanFamily::Texture),
            self.plan_families.calls(PlanFamily::Texture),
            self.plan_families.ms(PlanFamily::Uniform),
            self.plan_families.calls(PlanFamily::Uniform),
            self.plan_families.ms(PlanFamily::DrawOther),
            self.plan_families.calls(PlanFamily::DrawOther),
            self.recorder.guest_build_record_ms().0,
            self.recorder.guest_build_record_ms().1,
            self.submit_total.as_secs_f64() * 1000.0,
            self.recorder.guest_gpu_ms_total(),
            self.recorder.guest_barriers(),
            self.recorder.guest_bind_skips(),
            self.recorder.guest_aux_counts()[0],
            self.recorder.guest_aux_counts()[1],
            self.recorder.guest_aux_counts()[2],
            self.recorder.guest_aux_counts()[3],
            self.recorder.guest_aux_counts()[4],
            self.recorder.guest_aux_counts()[5],
            self.recorder.guest_aux_counts()[15],
            self.recorder.guest_aux_counts()[16],
            self.recorder.guest_aux_counts()[6],
            self.recorder.guest_aux_counts()[7],
            self.recorder.guest_aux_counts()[8],
            self.recorder.guest_aux_counts()[17],
            self.direct_convert_fail,
            self.depth_direct_miss,
            self.recorder.guest_aux_counts()[9],
            self.recorder.guest_aux_counts()[13],
            self.recorder.guest_aux_counts()[14],
            self.recorder.guest_aux_counts()[10],
            self.recorder.guest_aux_counts()[11],
            self.recorder.guest_aux_counts()[12],
            self.recorder.guest_expand_summary().0,
            self.recorder.guest_expand_summary().1,
            self.recorder.guest_expand_summary().2,
            self.recorder.guest_expand_summary().3,
            tex_hits,
            tex_misses,
            tex_uploads,
            tex_cached,
            tex_bytes,
            tex_evicted,
            tex_invalidated,
            samplers,
            tex_servings,
            tex_serving_dedup,
            self.recorder.guest_serving_summary().0,
            self.recorder.guest_serving_summary().1,
            self.recorder.guest_serving_summary().2,
            self.recorder.guest_serving_summary().3,
            tex_staged,
            tex_scanned,
            self.serving_staged,
            self.serving_staged_dedup,
            self.knob_reads,
            texel_allocs,
            texel_bytes,
            texel_reused,
            self.geometry_allocs,
            self.geometry_bytes,
            self.link_judgements,
            self.link_shared,
            self.dest_answers,
            self.dest_shared,
            self.window_answers,
            self.window_shared,
            self.linked_attribute_allocs,
            self.linked_attribute_bytes,
            scene_list_allocs,
            scene_list_bytes,
            scene_list_reused,
            self.extraction_list_allocs,
            self.extraction_list_bytes,
            self.extraction_list_reused,
            window_list_allocs,
            window_list_bytes,
            window_list_reused,
            self.guest_attr_allocs,
            self.guest_attr_bytes,
            self.guest_attr_shared,
            self.overlay_allocs,
            self.overlay_bytes,
            self.overlay_shared,
            self.overlay_reused,
            self.mixed_list_allocs,
            self.mixed_list_bytes,
            self.mixed_list_reused,
            row_cover_allocs,
            row_cover_bytes,
            row_cover_reused,
            pipeline_attr_allocs,
            pipeline_attr_bytes,
            pipeline_attr_shared,
            self.modules.len(),
            self.modules.hits(),
            self.modules.identity_hits(),
            self.modules.front_hits(),
            pipelines,
            pipe_hits,
            pipe_misses,
            pipe_scanned,
            pipe_evicted,
            layouts,
            desc_pools_held,
            desc_pools_created,
            desc_pools_reused,
            desc_set_allocs,
            desc_set_updates,
            desc_set_bundles_held,
            desc_sets_retained,
            desc_sets_reused,
            desc_sets_allocated,
            desc_write_allocs,
            desc_write_bytes,
            desc_write_reused,
            desc_writes_desired,
            desc_writes,
            desc_writes_skipped,
            object_allocs,
            object_bytes,
            object_reused,
            pass_list_allocs,
            pass_list_bytes,
            pass_list_reused,
            patch_entry_allocs,
            patch_entry_bytes,
            patch_entry_reused,
            inner_list_allocs,
            inner_list_bytes,
            inner_list_reused,
            plan_list_allocs,
            plan_list_bytes,
            plan_list_reused,
            sampler_list_allocs,
            sampler_list_bytes,
            sampler_list_reused,
            serving_plan_allocs,
            serving_plan_bytes,
            serving_plan_reused,
            dual_hits,
            dual_misses,
            super::facts::extract_draw_counts().0 - self.extract_at_open.0,
            super::facts::extract_draw_counts().1 - self.extract_at_open.1,
            self.tex_plan_hits,
            self.tex_plan_misses,
            self.geometry_front_hits,
            self.geometry_front_misses,
            self.uniform_banks_carried,
            self.link_front_hits,
            self.link_front_misses,
            self.shape_front_hits,
            self.shape_front_misses,
            self.frames.held(),
            colour_held,
            depth_held,
            surface_bytes,
            quad_presents,
            quad_uploads,
            self.recorder.present_final_count(),
            quad_pipelines,
            presented,
            suboptimal,
            out_of_date,
            self.convert_shapes
                .iter()
                .map(|(shape, count)| format!("{shape}:{count}"))
                .collect::<Vec<_>>()
                .join(","),
            self.depth_shapes
                .iter()
                .map(|(shape, count)| format!("{shape}:{count}"))
                .collect::<Vec<_>>()
                .join(","),
            self.convert_word_plans,
            sample_shaded_draws,
            resolve_draws,
            self.recorder.guest_attachment_passes(),
            self.recorder.aux_pipeline_count(),
            self.recorder.guest_format_use_checked(),
            self.recorder.guest_viewport_checked(),
            self.recorder.whole_viewport_checked(),
            self.recorder.framebuffer_checked(),
            self.recorder.framebuffer_max()[0],
            self.recorder.framebuffer_max()[1],
            self.recorder.framebuffer_max()[2],
            self.recorder.indexed_index_checked(),
            self.recorder.vertex_limits().max_draw_indexed_index_value,
            u8::from(self.recorder.full_draw_index_uint32()),
            self.recorder.dest_sampled_checked(),
            self.recorder.device_format_queries(),
            self.recorder.sampler_limits().1,
            self.recorder.patch_dispatch_checked(),
            self.recorder.compute_group_max()[0],
            self.recorder.compute_group_max()[1],
            self.recorder.patch_storage_checked(),
            self.recorder.storage_range(),
            self.recorder.uniform_limits().uniform_align(),
            self.recorder.uniform_limits().max_uniform_range,
            self.recorder.memory_type_summary().0,
            self.recorder.memory_type_summary().1,
            self.recorder.guest_timestamp_valid_bits(),
            self.recorder.allocation_summary().0,
            self.recorder.allocation_summary().1,
            self.recorder.allocation_summary().2,
            self.recorder.allocation_summary().3,
            self.recorder.allocation_summary().4,
            self.recorder.allocation_summary().5,
            self.recorder.allocation_summary().6,
            self.recorder.allocation_summary().7,
            self.recorder.allocation_summary().8,
        )
    }

    /// Open presenting on an Android native window:
    /// the same device and queue the guest scenes record
    /// on, so a final image presents in place without
    /// crossing devices. The Android frame loop calls
    /// this for the default backend.
    #[cfg(target_os = "android")]
    pub fn open_android(
        window: *mut std::ffi::c_void,
        width: u32,
        height: u32,
        cache_dir: &std::path::Path,
    ) -> Result<Self, GuestError> {
        Ok(Self::over(Recorder::open_android(
            window, width, height, cache_dir,
        )?))
    }

    /// The opened device stated whole for extraction:
    /// limits, format features and image answers as the
    /// planner reads them.
    #[cfg(test)]
    pub(crate) fn extraction_device(&self) -> super::facts::ExtractionDevice {
        self.recorder.extraction_device()
    }

    /// Present one CPU picture through the quad under
    /// the scaling setting, or refuse whole by name
    /// before anything is acquired.
    pub fn present_picture(
        &mut self,
        clear: [f32; 4],
        source: (u32, u32),
        picture_rgba: &[u8],
        picture: Option<u64>,
        scaling: super::present::Scaling,
    ) -> Result<super::present::PresentOutcome, GuestError> {
        self.refuse_while_pending()?;
        Ok(self
            .recorder
            .present_picture(clear, source, picture_rgba, picture, scaling)?)
    }

    /// Present one guest final image in place through
    /// the quad under the scaling setting: the retained
    /// GPU image sampled where the chain left it, with
    /// no CPU roundtrip and no upload, or refuse whole
    /// by name where it no longer stands at its
    /// generation, before anything is acquired.
    pub fn present_final(
        &mut self,
        clear: [f32; 4],
        image: GuestFinalImage,
        scaling: super::present::Scaling,
    ) -> Result<super::present::PresentOutcome, GuestError> {
        Ok(self.recorder.present_final(
            clear,
            image.key(),
            (image.width, image.height),
            image.generation,
            scaling,
        )?)
    }

    /// Present one guest final image in place into an
    /// offscreen target and read it back exact: the
    /// dual-run spelling of the swapchain final-image
    /// cycle, for tests on a host with no surface.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn present_final_offscreen(
        &mut self,
        clear: [f32; 4],
        image: GuestFinalImage,
        display_extent: (u32, u32),
        orientation: super::transform::Orientation,
        scaling: super::present::Scaling,
        filter: vitars_platform::knobs::PresentFilter,
    ) -> Result<Vec<u8>, GuestError> {
        Ok(self.recorder.present_final_offscreen(
            clear,
            image.key(),
            (image.width, image.height),
            image.generation,
            display_extent,
            orientation,
            scaling,
            filter,
        )?)
    }

    /// Present one CPU picture into an offscreen target
    /// and read it back exact, for dual-run tests.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn present_picture_offscreen(
        &mut self,
        clear: [f32; 4],
        source: (u32, u32),
        picture_rgba: &[u8],
        picture: Option<u64>,
        display_extent: (u32, u32),
        orientation: super::transform::Orientation,
        scaling: super::present::Scaling,
        filter: vitars_platform::knobs::PresentFilter,
    ) -> Result<Vec<u8>, GuestError> {
        self.refuse_while_pending()?;
        Ok(self.recorder.present_offscreen(
            clear,
            source,
            picture_rgba,
            picture,
            display_extent,
            orientation,
            scaling,
            filter,
        )?)
    }

    /// Present one cleared frame.
    pub fn present_clear(
        &mut self,
        clear: [f32; 4],
    ) -> Result<super::present::PresentOutcome, GuestError> {
        self.refuse_while_pending()?;
        Ok(self.recorder.present_clear(clear)?)
    }

    /// Recreate the swapchain for a new surface size.
    pub fn resize_present(&mut self, width: u32, height: u32) -> Result<bool, GuestError> {
        self.refuse_while_pending()?;
        Ok(self.recorder.resize_present(width, height)?)
    }

    /// One unfinished chain at a time: while a chain
    /// stands held across a guest frame, a second
    /// submission, a scene, an invalidation, a CPU
    /// picture or a resize would overwrite, retire or
    /// rewrite what the held submission and its
    /// present still name, so each refuses by name
    /// until the finish drains the chain. Presenting
    /// the held chain's predicted final image is the
    /// one present allowed beside it.
    fn refuse_while_pending(&self) -> Result<(), GuestError> {
        if self.pending_chain {
            return Err(unsupported("guest chain already pending its finish"));
        }
        Ok(())
    }

    /// Wait the last present's fence before evicting
    /// or overwriting what it sampled.
    pub fn wait_presented(&self) -> Result<(), GuestError> {
        Ok(self.recorder.wait_presented()?)
    }

    /// The display extent and orientation presented
    /// under, where a swapchain stands.
    pub fn present_display(&self) -> Option<((u32, u32), super::transform::Orientation)> {
        self.recorder.present_display()
    }

    /// Judge one guest scene whole, record it through the
    /// recorder under a frame slot, and read the picture
    /// back exact. A refused scene records nothing and
    /// holds no slot.
    pub fn execute_scene(
        &mut self,
        scene: &RenderScene,
        clear: [f32; 4],
    ) -> Result<Vec<u8>, GuestError> {
        self.refuse_while_pending()?;
        self.execute_scene_in(scene, clear, false, true)
    }

    /// Invalidate every retained surface these scenes
    /// name, because another writer draws the frame
    /// instead: the fallback a caller takes where a
    /// chain shape stands outside this slice before it
    /// records, as a raw final grid does. The previous
    /// present's fence waits first, so no image it
    /// sampled dies under it.
    pub fn invalidate_scenes(&mut self, scenes: &[RenderScene]) -> Result<(), GuestError> {
        self.refuse_while_pending()?;
        self.wait_presented()?;
        for scene in scenes {
            self.invalidate_scene(scene);
        }
        Ok(())
    }

    /// One whole guest chain in submission order, strict
    /// as the proven chain: every drawn pass eligible
    /// whole or nothing is handed back and every surface
    /// the chain named invalidates, because another
    /// writer draws the frame instead. Each pass's
    /// disposition stands as `chain_pass` judges it: a
    /// pass with no draws skips, a pass whose draws all
    /// skip records its start where a later pass reads
    /// its surface and skips exact where nothing does, a
    /// pass drawing into no named surface skips where
    /// it stores nothing a later pass reads, and a
    /// trailing pass naming another surface whole than
    /// the presented pass, a trailing unnamed drawn
    /// pass, and a chain with no drawn pass refuse
    /// whole as `ChainShape`. A target's
    /// first pass loads the retained picture standing at
    /// it, clearing a new intermediate image transparent
    /// black and a new image at the presented address
    /// to `clear` wherever it stands; a later
    /// pass into the same target composes onto the image
    /// already there, depth hands off between passes as
    /// its bits name, and a pass sampling an earlier
    /// target exact binds its retained image. One entry
    /// returns a drawn pass, bytes and final image named
    /// as [`GuestChainTarget`] spells: a presentable
    /// final pass reads nothing back and hands back
    /// its final GPU image to present in place. Every pass records
    /// into its own command pair and commits its
    /// retained surfaces at record with retirements in
    /// the graveyard, so the next pass plans against the
    /// store the pass before it left standing, and the
    /// whole chain submits once behind one fence under
    /// one frame slot, the rings rewinding only at its
    /// finish. Where the deferral gate allows, that
    /// submission stands without waiting, so the caller
    /// presents the predicted final image queued behind
    /// it and finishes the chain at the next head,
    /// across the guest frame between. Depth planes a
    /// pass owes queue their copies in that pass and
    /// harvest at the finish, so owing one never refuses
    /// the hold. A chain the gate refuses - final not
    /// presentable, or the commit could evict past the
    /// retained cap - finishes synchronously at
    /// submission, and its pending value names the
    /// family. A pass refusing or failing anywhere
    /// aborts the recorded chain unsubmitted and
    /// invalidates every surface it named. One
    /// unfinished chain at a time, and nothing here is
    /// reachable without the knob.
    pub fn submit_chain(
        &mut self,
        scenes: &[RenderScene],
        clear: [f32; 4],
        writeback_texels: u32,
    ) -> Result<GuestPendingChain, GuestError> {
        self.submit_chain_presenting(scenes, clear, writeback_texels, None)
    }

    /// [`Self::submit_chain`] presenting the buffer
    /// the guest flipped (`presented`), where a pass
    /// wrote it: that pass is the presented pass even
    /// where intermediate passes for the next frame
    /// record after it, and those trailing passes
    /// record whole without presenting or refusing
    /// the chain. Where no pass wrote the flipped
    /// buffer, the last recording colour pass presents
    /// as before.
    pub fn submit_chain_presenting(
        &mut self,
        scenes: &[RenderScene],
        clear: [f32; 4],
        writeback_texels: u32,
        presented: Option<u32>,
    ) -> Result<GuestPendingChain, GuestError> {
        self.refuse_while_pending()?;
        let submitted = std::time::Instant::now();
        // The previous present may still sample the
        // final image this chain overwrites, samples or
        // invalidates: its fence waits before any of
        // that, as the proven loop waits before submit.
        let wait_at = std::time::Instant::now();
        let waited = self.wait_presented();
        self.wait_present_total += wait_at.elapsed();
        waited?;
        // The refused-shape memo whole before any pass
        // plans: the same exact chain shape planning or
        // recording refused refuses here, under its
        // named detail, instead of planning and staging
        // every draw to refuse at the same site again.
        // Every sixteenth match plans whole as the retry
        // a changed retained state earns.
        let memo_settings = || {
            (
                match vitars_platform::knobs::msaa_mode() {
                    MsaaMode::Native => 0,
                    MsaaMode::Off => 1,
                    MsaaMode::Force2 => 2,
                    MsaaMode::Force4 => 3,
                },
                u64::from(vitars_platform::knobs::internal_resolution()),
            )
        };
        let mut memo_matched = false;
        let mut memo_early: Option<GuestError> = None;
        if self.refusal_memo.is_some()
            && let Some((signature, _, _, _)) =
                chain_signature(scenes, clear, writeback_texels, memo_settings(), false)
            && let Some(memo) = &mut self.refusal_memo
            && memo.signature == signature
        {
            memo_matched = true;
            memo.repeats += 1;
            if !memo.repeats.is_multiple_of(REFUSAL_MEMO_RETRY) {
                memo_early = Some(memo.refusal.error());
            }
        }
        if let Some(why) = memo_early {
            self.refusal_memo_hits += 1;
            for scene in scenes {
                self.invalidate_scene(scene);
            }
            self.scenes_refused += 1;
            self.note_chain_refused(&why);
            return Err(why);
        }
        // Every pass's disposition whole before any
        // records, as the proven chain judges it: the
        // depth-sample and colour-read verdicts scan the
        // later bindings, so they stand first.
        let retain_depth = retain_depth_flags(scenes, self.msaa_setting());
        let colour_read = colour_read_flags(scenes);
        let passes: Vec<ChainPass> = scenes
            .iter()
            .zip(&retain_depth)
            .zip(&colour_read)
            .map(|((scene, retain), read)| chain_pass(scene, *retain, *read))
            .collect();
        let drawn: Vec<bool> = passes.iter().map(|pass| pass.records()).collect();
        // The presented pass is the last recording pass
        // into the buffer the guest flipped, where it
        // named one; otherwise the last recording pass
        // naming a colour surface. A clear pass records
        // only where a later pass reads it, so it never
        // presents alone past that reader.
        let flipped_drawn = presented.and_then(|addr| {
            passes.iter().zip(scenes).rposition(|(pass, scene)| {
                pass.records()
                    && scene
                        .target
                        .as_ref()
                        .is_some_and(|target| target.data_addr == addr && addr != 0)
            })
        });
        let final_drawn = flipped_drawn.or_else(|| {
            passes.iter().zip(scenes).rposition(|(pass, scene)| {
                pass.records()
                    && scene
                        .target
                        .as_ref()
                        .is_some_and(|target| target.data_addr != 0)
            })
        });
        let shape_refusal = |detail: &str| GuestError::Refused {
            reason: IneligibleReason::ChainShape,
            detail: detail.to_string(),
        };
        let mut refusal: Option<GuestError> = passes.iter().find_map(|pass| match pass {
            ChainPass::Refuse(detail) => Some(shape_refusal(detail)),
            _ => None,
        });
        if refusal.is_none() && final_drawn.is_none() {
            refusal = Some(shape_refusal("chain has no drawn pass"));
        }
        let presented = final_drawn.and_then(|at| scenes[at].target.as_ref());
        if refusal.is_none() && flipped_drawn.is_none() {
            let final_at = final_drawn.expect("drawn pass judged");
            for (offset, scene) in scenes[final_at + 1..].iter().enumerate() {
                let unnamed = scene
                    .target
                    .as_ref()
                    .is_none_or(|target| target.data_addr == 0);
                if unnamed
                    && scene.draws.iter().any(draw_effective)
                    && !(depth_only_extent(scene).is_some()
                        && passes[final_at + 1 + offset].records())
                {
                    refusal = Some(shape_refusal(
                        "trailing unnamed pass draws into no named surface",
                    ));
                    break;
                }
                if trailing_names_other(scene, presented) {
                    refusal = Some(shape_refusal(
                        "trailing pass names another surface than the presented pass",
                    ));
                    break;
                }
            }
        }
        if let Some(why) = refusal {
            self.memoise_refusal(scenes, clear, writeback_texels, memo_settings(), &why);
            for scene in scenes {
                self.invalidate_scene(scene);
            }
            self.note_chain_refused(&why);
            return Err(why);
        }
        let final_drawn = final_drawn.expect("drawn pass judged");
        // The presented pass's entry among the colour
        // entries the chain hands back, in guest order.
        let presented_target = scenes[..=final_drawn]
            .iter()
            .zip(&drawn)
            .filter(|(scene, drawn)| {
                **drawn
                    && scene
                        .target
                        .as_ref()
                        .is_some_and(|target| target.data_addr != 0)
            })
            .count()
            - 1;
        // Depth writebacks judged whole before any pass
        // records, superseded plans dropped: each
        // standing plan's copy queues in its own pass,
        // so the planes harvest at the finish - the
        // deferred finish included - and owing one
        // never refuses the hold.
        let depth_plans = judge_chain_depth(
            scenes,
            &drawn,
            writeback_texels,
            crate::renderer::knobs::zls_on(),
            self.msaa_setting(),
        );
        let record_bytes: u64 = scenes
            .iter()
            .zip(&drawn)
            .filter(|(_, drawn)| **drawn)
            .filter_map(|(scene, _)| scene.target.as_ref())
            .map(|target| {
                let kind = ColourKey {
                    addr: target.data_addr,
                    width: target.width,
                    height: target.height,
                    stride_px: target.stride_px,
                    format: target.format,
                    gamma: target.gamma,
                }
                .kind();
                u64::from(target.width)
                    .saturating_mul(u64::from(target.height))
                    .saturating_mul(kind.bytes())
            })
            .fold(0u64, u64::saturating_add);
        // With `VITARS_SURFACE_STATS=1`, every thirtieth
        // submitted chain carries the surface diagnostic:
        // every drawn colour pass reads back so the finish
        // can name the first zero surface, the scale stands
        // down that chain, and the original readback
        // selection travels with it so the forced bytes
        // clear before handback and nothing downstream can
        // tell. Off by default: forcing every pass to read
        // back one chain in thirty is a diagnostic tax
        // ordinary play must not pay.
        self.chains_submitted += 1;
        let surface_stats = vitars_platform::knobs::flag("VITARS_SURFACE_STATS")
            && self.chains_submitted.is_multiple_of(SURFACE_STATS_EVERY);
        let mut surface_diag = surface_stats.then(|| SurfaceDiag {
            chain: self.chains_submitted,
            named: Vec::new(),
            draw_lines: surface_draw_lines(scenes),
            verdict_lines: Vec::new(),
            dummy_start: self.dummy_binds,
            dummy_end: self.dummy_binds,
            grid_bytes: Vec::new(),
        });
        // One frame slot and one submission carry the
        // whole chain: the slot submits with it and
        // completes at its finish, and the rings rewind
        // only there, so no placement a recorded pass
        // names is reused under a sibling pass.
        let Some(slot) = self.frames.acquire() else {
            for scene in scenes {
                self.invalidate_scene(scene);
            }
            let why = unsupported("every frame slot is held");
            self.note_chain_refused(&why);
            return Err(why);
        };
        let mut recording = match self.recorder.begin_guest_chain() {
            Ok(recording) => recording,
            Err(why) => {
                self.frames.abandon(slot);
                for scene in scenes {
                    self.invalidate_scene(scene);
                }
                let why = GuestError::from(why);
                self.note_chain_refused(&why);
                return Err(why);
            }
        };
        let mut targets: Vec<GuestChainTarget> = Vec::new();
        let mut depth_named: Vec<bool> = Vec::new();
        let mut diag_named: Vec<bool> = Vec::new();
        let mut target_at: Vec<usize> = Vec::new();
        let mut next_entry = 0usize;
        for (scene, drawn) in scenes.iter().zip(&drawn) {
            if !drawn {
                continue;
            }
            if scene
                .target
                .as_ref()
                .is_some_and(|target| target.data_addr != 0)
            {
                target_at.push(next_entry);
                next_entry += 1;
            } else {
                target_at.push(presented_target);
            }
        }
        let mut readback_owed = false;
        let mut draws_total = 0u64;
        let mut defer_refusal: Option<DeferRefusal> = None;
        for (at, scene) in scenes.iter().enumerate() {
            if !drawn[at] {
                continue;
            }
            // A pass into the presented surface clears a
            // new image to the chain clear wherever it
            // stands in the chain, as the proven chain
            // clears it; an intermediate surface clears
            // transparent black. The exact load and the
            // seed stand over either where they answer.
            let presented_addr = scenes[final_drawn]
                .target
                .as_ref()
                .map_or(0, |target| target.data_addr);
            let at_presented = scene
                .target
                .as_ref()
                .is_some_and(|target| target.data_addr == presented_addr);
            let scene_clear = if at_presented {
                clear
            } else {
                [0.0, 0.0, 0.0, 0.0]
            };
            // Bytes are named before the pass records, so
            // an unnamed picture and a final image that
            // presents in place pay no readback at all.
            let target = scene.target.as_ref();
            let raw_msaa = target.is_some_and(|target| {
                target.multisample != 0
                    && !target.msaa_downscale
                    && !vitars_platform::gpu::raw64_color_format(target.format)
            });
            let latest = target.is_some_and(|target| {
                !scenes[at + 1..].iter().any(|later| {
                    later
                        .target
                        .as_ref()
                        .is_some_and(|later| later.data_addr == target.data_addr)
                })
            });
            let texels = target.map_or(0, |target| {
                u64::from(target.width).saturating_mul(u64::from(target.height))
            });
            // A presentable final presents its retained
            // picture in place whatever guest pitch its
            // key spells, the picture standing tight; a
            // byte-kind raw final presents its stored
            // grid resolved on the GPU at any guest
            // stride, the grid standing at its stored
            // extent beside the stride the guest named.
            // A float raw final keeps its resolved
            // bytes. Any other final keeps its bytes.
            let grid = target.map(|target| {
                TargetGrid {
                    width: target.width,
                    height: target.height,
                    guest_mode: target.multisample,
                    downscale: target.msaa_downscale,
                    raw64: vitars_platform::gpu::raw64_color_format(target.format),
                    setting: self.msaa_setting(),
                }
                .stored_extent()
            });
            let raw_grid = target.is_some_and(|target| {
                TargetGrid {
                    width: target.width,
                    height: target.height,
                    guest_mode: target.multisample,
                    downscale: target.msaa_downscale,
                    raw64: vitars_platform::gpu::raw64_color_format(target.format),
                    setting: self.msaa_setting(),
                }
                .raw()
            });
            let presentable = at == final_drawn
                && target.is_some_and(|target| {
                    let kind = ColourKey {
                        addr: target.data_addr,
                        width: target.width,
                        height: target.height,
                        stride_px: target.stride_px,
                        format: target.format,
                        gamma: target.gamma,
                    }
                    .kind();
                    target.data_addr != 0
                        && kind != ColourKind::Raw64
                        && self.recorder.colour_sampled_at(kind, 1)
                        && grid.is_some()
                        && (!raw_grid || matches!(kind, ColourKind::Unorm8 | ColourKind::Srgb8))
                });
            // A small final a writeback could name - the
            // target whole, or the region its last draw
            // painted - keeps its readback bytes and
            // hands back no final image, as the proven
            // chain does; a larger presentable final
            // drops the readback and presents in place.
            // A raw target never writes back, so a small
            // raw final presents in place all the same.
            let small_writeback = writeback_texels != 0
                && (texels <= u64::from(writeback_texels)
                    || target.is_some_and(|target| {
                        painted_region_small(scenes, target.data_addr, writeback_texels)
                    }));
            let presentable = presentable && (raw_grid || !small_writeback);
            // Internal resolution asks only of the final
            // drawn pass, the one presented, and stands
            // down on a surface-stats chain; planning keeps
            // it native where the shape is not provable,
            // and only a pass that actually scales drops
            // its final image and names its resolved bytes
            // whole. Bytes are named before the pass
            // records, so an unnamed picture and a final
            // image that presents in place pay no readback.
            let requested_scale = if at == final_drawn && !surface_stats {
                vitars_platform::knobs::internal_resolution()
            } else {
                1
            };
            let depth_writeback = depth_plans.plans[at];
            let planned = self.plan_scene(
                scene,
                scene_clear,
                true,
                passes[at] == ChainPass::Clear,
                at_presented,
                at >= final_drawn,
                depth_writeback,
                retain_depth[at],
                requested_scale,
                Some(passes[at]),
            );
            let (presentable, named) = match &planned {
                Ok(plan) => {
                    let presentable = presentable && plan.scale == 1;
                    let named = target.is_some()
                        && !presentable
                        && (at == final_drawn || (latest && !raw_msaa && small_writeback));
                    (presentable, named)
                }
                Err(_) => (presentable, false),
            };
            // The hold is judged whole before the final
            // pass records, against the retained store
            // the intermediate passes left standing. A
            // scaled final crosses by bytes, so it refuses
            // the hold whole; a sampled chain's forced
            // readback queues in its passes and refuses
            // nothing.
            if at == final_drawn {
                defer_refusal = judge_deferral(
                    presentable,
                    presentable,
                    self.recorder.guest_surfaces_held().2,
                    record_bytes,
                    DEFAULT_CAP_BYTES,
                );
            }
            if target.is_some() {
                diag_named.push(named);
            }
            let named = if surface_stats {
                target.is_some()
            } else {
                named
            };
            let planned = planned.and_then(|mut plan| {
                for _ in &plan.draws {
                    self.frames.note_allocation(slot);
                }
                draws_total += plan.draws.len() as u64;
                if let Some(diag) = &mut surface_diag {
                    if at < 16 {
                        diag.verdict_lines
                            .push(substitution_verdict_line(at, &plan));
                    }
                    // A raw intermediate's stored grid
                    // stands beside its resolved picture
                    // whole on the sampled chain.
                    plan.diag_grid = plan.raw && at != final_drawn;
                }
                self.recorder
                    .record_guest_chain_pass(&mut recording, plan, named)
                    .map_err(GuestError::from)
            });
            if let Err(why) = planned {
                // The refusal stands in the memo whole,
                // so the same shape next frame refuses
                // before planning and staging every draw
                // to refuse at the same site again.
                self.memoise_refusal(scenes, clear, writeback_texels, memo_settings(), &why);
                // The chain is strict: recorded passes
                // abort unsubmitted and leave nothing
                // standing, because the fallback writer
                // redraws the whole frame over their
                // surfaces.
                self.recorder.abort_guest_chain(recording);
                self.frames.abandon(slot);
                self.geometry.rewind();
                self.staging.rewind();
                self.uniforms.rewind();
                for scene in scenes {
                    self.invalidate_scene(scene);
                }
                self.scenes_refused += 1;
                self.note_chain_refused(&why);
                return Err(why);
            }
            let Some(target) = target else {
                // A depth-only pass returns no entry of
                // its own; its writeback rides the
                // presented entry at the finish.
                readback_owed |= depth_writeback.is_some();
                depth_named.push(depth_writeback.is_some());
                continue;
            };
            let final_image = if presentable {
                let (stored_width, stored_height) =
                    grid.expect("a presentable final names its stored extent");
                let image = GuestFinalImage {
                    data_addr: target.data_addr,
                    width: target.width,
                    height: target.height,
                    stored_width,
                    stored_height,
                    stride_px: target.stride_px,
                    format: target.format,
                    gamma: target.gamma,
                    generation: 0,
                };
                match self.recorder.guest_final_generation(image.key()) {
                    Some(generation) => Some(GuestFinalImage {
                        generation,
                        ..image
                    }),
                    None => {
                        // The predicted image does not
                        // stand retained. The chain still
                        // submits whole and hands back no
                        // final image, so the caller draws
                        // this frame another way beside
                        // the retained surfaces the chain
                        // left standing, instead of the
                        // abort invalidating them all and
                        // the next chain refusing on the
                        // claim their loss left behind.
                        self.final_image_gone += 1;
                        None
                    }
                }
            } else {
                None
            };
            readback_owed |= named || depth_writeback.is_some();
            depth_named.push(depth_writeback.is_some());
            targets.push(GuestChainTarget {
                data_addr: target.data_addr,
                width: target.width,
                height: target.height,
                stride_px: target.stride_px,
                format: target.format,
                gamma: target.gamma,
                raw_msaa,
                rgba: Vec::new(),
                depth_writeback: Vec::new(),
                final_image,
            });
        }
        self.depth_writeback_held += depth_plans.held_back;
        // The one submission: every recorded pair in
        // guest order behind the one fence.
        let submit_at = std::time::Instant::now();
        let flight = match self.recorder.submit_guest_chain(recording) {
            Ok(flight) => flight,
            Err(why) => {
                self.frames.abandon(slot);
                self.geometry.rewind();
                self.staging.rewind();
                self.uniforms.rewind();
                for scene in scenes {
                    self.invalidate_scene(scene);
                }
                let why = GuestError::from(why);
                self.submit_total += submit_at.elapsed();
                self.note_chain_refused(&why);
                return Err(why);
            }
        };
        self.submit_total += submit_at.elapsed();
        if memo_matched {
            // The retry planned and recorded whole: the
            // shape stands eligible and the memo dies.
            self.refusal_memo = None;
        }
        self.chain_record_total += submitted.elapsed();
        let fence = self.frames.submit(slot).expect("recording slot submits");
        let metas: Vec<ChainSceneMeta> = scenes.iter().map(Self::scene_meta).collect();
        match defer_refusal {
            None => {
                self.pending_chain = true;
                self.chains_deferred += 1;
                if readback_owed {
                    self.chains_deferred_readback += 1;
                }
                let predicted = targets.get(presented_target).and_then(|target| target.final_image);
                Ok(GuestPendingChain {
                    targets,
                    flight: Some(flight),
                    refusal: None,
                    predicted,
                    presented_target,
                    metas,
                    slot: Some(slot),
                    fence_generation: Some(fence),
                    draws: draws_total,
                    readback_owed,
                    depth_named,
                    target_at,
                    submitted,
                    record_elapsed: submitted.elapsed(),
                    surface_diag: surface_diag.map(|mut diag| {
                        diag.named = diag_named;
                        diag
                    }),
                })
            }
            Some(refusal) => {
                self.defer_refused[refusal.index()] += 1;
                // The gate refused the hold, so the chain
                // finishes synchronously at submission and
                // its pending value carries the harvested
                // targets whole.
                let mut pending = GuestPendingChain {
                    targets,
                    flight: Some(flight),
                    refusal: Some(refusal),
                    predicted: None,
                    presented_target,
                    metas,
                    slot: Some(slot),
                    fence_generation: Some(fence),
                    draws: draws_total,
                    readback_owed,
                    depth_named,
                    target_at,
                    submitted,
                    record_elapsed: submitted.elapsed(),
                    surface_diag: surface_diag.map(|mut diag| {
                        diag.named = diag_named;
                        diag
                    }),
                };
                let targets = self.finish_chain_inner(&mut pending)?;
                Ok(GuestPendingChain {
                    targets,
                    flight: None,
                    refusal: Some(refusal),
                    predicted: None,
                    presented_target,
                    metas: pending.metas,
                    slot: None,
                    fence_generation: None,
                    draws: draws_total,
                    readback_owed,
                    depth_named: pending.depth_named,
                    target_at: pending.target_at,
                    submitted,
                    record_elapsed: pending.record_elapsed,
                    surface_diag: None,
                })
            }
        }
    }

    /// Finish one submitted chain: drain its one fence,
    /// harvest the readback bytes its submission queued
    /// pass by pass, flush the graveyard and hand its
    /// targets back whole. `deferred` states whether
    /// the caller held the chain across a guest frame,
    /// for the summary counts. A chain the gate refused
    /// already finished at submission, so its finish
    /// hands the targets back at once. A drain failure
    /// invalidates the chain's surfaces whole, as a
    /// synchronous failure always has: another writer
    /// draws that frame instead, and no target is
    /// handed back.
    pub fn finish_chain(
        &mut self,
        mut pending: GuestPendingChain,
        deferred: bool,
    ) -> Result<Vec<GuestChainTarget>, GuestError> {
        if pending.flight.is_none() {
            self.chains_recorded += 1;
            return Ok(pending.targets);
        }
        let targets = self.finish_chain_inner(&mut pending)?;
        self.chains_recorded += 1;
        if deferred {
            self.chains_finished_deferred += 1;
        }
        Ok(targets)
    }

    /// Drain one standing flight and harvest its
    /// targets, without the chain counts the caller's
    /// finish owns.
    fn finish_chain_inner(
        &mut self,
        pending: &mut GuestPendingChain,
    ) -> Result<Vec<GuestChainTarget>, GuestError> {
        let flight = pending.flight.take().expect("standing flight finishes");
        let outcome = self.recorder.finish_guest(flight);
        // Surfaces kept only for a sample in this chain
        // end with it, its fence drained.
        self.recorder.discard_sampled_depth();
        self.pending_chain = false;
        if let (Some(slot), Some(fence)) = (pending.slot, pending.fence_generation) {
            assert!(self.frames.complete(fence), "fence completes its slot");
            assert!(self.frames.may_rewind(slot), "completed slot rewinds");
        }
        self.geometry.rewind();
        self.staging.rewind();
        self.uniforms.rewind();
        match outcome {
            Ok((harvested, wait)) => {
                self.finish_wait_total += wait;
                self.scenes_recorded += pending.depth_named.len() as u64;
                self.draws_recorded += pending.draws;
                let mut grid_bytes: Vec<Vec<u8>> = vec![Vec::new(); pending.targets.len()];
                for ((named, at), (pixels, depth, grid)) in pending
                    .depth_named
                    .iter()
                    .zip(&pending.target_at)
                    .zip(harvested)
                {
                    if !grid.is_empty() {
                        grid_bytes[*at] = grid;
                    }
                    if *named {
                        if depth.is_some() {
                            self.depth_writebacks += 1;
                        } else {
                            self.depth_writeback_held += 1;
                        }
                    }
                    let target = &mut pending.targets[*at];
                    target.depth_writeback.extend(depth);
                    // A pass that named no readback stands
                    // empty beside its retained image;
                    // where bytes were named, they harvest
                    // here exact.
                    if target.rgba.is_empty() && !pixels.is_empty() {
                        target.rgba = pixels;
                    }
                }
                // The sampled diagnostic logs its forced
                // bytes and clears them whole, so the
                // targets hand back exactly as an unsampled
                // chain left them, final image included.
                if let Some(diag) = &mut pending.surface_diag {
                    diag.dummy_end = self.dummy_binds;
                    diag.grid_bytes = grid_bytes;
                    log_surface_stats(&mut pending.targets, diag);
                }
                if let Some(image) = pending
                    .targets
                    .get(pending.presented_target)
                    .and_then(|target| target.final_image)
                    && self.recorder.guest_final_generation(image.key()) != Some(image.generation)
                {
                    // The surface moved under the hold:
                    // its identity drops whole rather
                    // than naming another picture, and
                    // the targets and every other
                    // retained surface stand beside it
                    // instead of invalidating whole.
                    self.final_image_gone += 1;
                    if let Some(presented) = pending.targets.get_mut(pending.presented_target) {
                        presented.final_image = None;
                    }
                }
                Ok(std::mem::take(&mut pending.targets))
            }
            Err(why) => {
                // The present queued behind this chain
                // may still sample its final image: its
                // fence waits before the surfaces retire.
                let _ = self.wait_presented();
                for meta in &pending.metas {
                    self.invalidate_meta(*meta);
                }
                let why = GuestError::from(why);
                self.note_chain_refused(&why);
                Err(why)
            }
        }
    }

    /// One whole guest chain submitted and finished
    /// synchronously: the submission and its finish in
    /// one step, exactly the discipline a caller that
    /// cannot hold the chain across a guest frame
    /// takes. A deferrable chain's fence still drains
    /// here before anything else records.
    pub fn execute_chain(
        &mut self,
        scenes: &[RenderScene],
        clear: [f32; 4],
        writeback_texels: u32,
    ) -> Result<Vec<GuestChainTarget>, GuestError> {
        let pending = self.submit_chain(scenes, clear, writeback_texels)?;
        self.finish_chain(pending, false)
    }

    fn execute_scene_in(
        &mut self,
        scene: &RenderScene,
        clear: [f32; 4],
        in_chain: bool,
        readback: bool,
    ) -> Result<Vec<u8>, GuestError> {
        self.submit_scene_in(scene, clear, in_chain, readback)
    }

    /// Plan one scene whole and submit it under a
    /// frame slot, synchronously: the fence drains
    /// here, the slot completes and the rings rewind.
    /// A chain records its passes beside each other
    /// and submits once instead (`submit_chain`).
    fn submit_scene_in(
        &mut self,
        scene: &RenderScene,
        clear: [f32; 4],
        in_chain: bool,
        readback: bool,
    ) -> Result<Vec<u8>, GuestError> {
        // A refused plan invalidates its ranges and a
        // recorded pass overwrites or samples retained
        // images: the previous present's fence waits
        // before either, so nothing it sampled dies or
        // changes under it.
        self.wait_presented()?;
        // The resident epoch opens before planning
        // probes it, so a planned hit stands protected
        // while this scene records, as a chain's does.
        self.recorder.open_guest_texture_epoch();
        let plan = match self.plan_scene(
            scene, clear, in_chain, false, false, true, None, false, 1, None,
        ) {
            Ok(plan) => plan,
            Err(why) => {
                // Placements a refused plan made rewind with
                // it: no slot was taken and nothing recorded.
                // A refused non-empty scene is drawn by
                // another writer, so nothing retained over
                // its ranges stands; an empty scene refuses
                // nothing and disturbs nothing.
                if !scene.draws.is_empty() {
                    self.invalidate_scene(scene);
                }
                self.geometry.rewind();
                self.staging.rewind();
                self.uniforms.rewind();
                self.scenes_refused += 1;
                return Err(why);
            }
        };
        let Some(slot) = self.frames.acquire() else {
            if !scene.draws.is_empty() {
                self.invalidate_scene(scene);
            }
            self.geometry.rewind();
            self.staging.rewind();
            self.uniforms.rewind();
            self.scenes_refused += 1;
            return Err(unsupported("every frame slot is held"));
        };
        for _ in &plan.draws {
            self.frames.note_allocation(slot);
        }
        let draws = plan.draws.len() as u64;
        let outcome = self
            .recorder
            .submit_guest(plan, readback, false)
            .and_then(|flight| {
                self.recorder
                    .finish_guest(flight)
                    .map(|(mut harvested, _wait)| harvested.remove(0))
            });
        match outcome {
            Ok((pixels, _depth, _grid)) => {
                // The recorder waited its fence, so the slot
                // submits and completes in one step and the
                // rings rewind only now.
                let fence = self.frames.submit(slot).expect("recording slot submits");
                assert!(self.frames.complete(fence), "fence completes its slot");
                assert!(self.frames.may_rewind(slot), "completed slot rewinds");
                self.geometry.rewind();
                self.staging.rewind();
                self.uniforms.rewind();
                self.scenes_recorded += 1;
                self.draws_recorded += draws;
                Ok(pixels)
            }
            Err(why) => {
                self.frames.abandon(slot);
                self.geometry.rewind();
                self.staging.rewind();
                self.uniforms.rewind();
                self.scenes_refused += 1;
                Err(why.into())
            }
        }
    }

    fn invalidate_scene(&mut self, scene: &RenderScene) {
        let meta = Self::scene_meta(scene);
        self.invalidate_meta(meta);
    }

    /// The slim ranges one scene names, carried by a
    /// pending chain to its finish so a failed drain
    /// invalidates exactly what a refused chain would.
    fn scene_meta(scene: &RenderScene) -> ChainSceneMeta {
        let colour = scene.target.as_ref().map(|target| {
            let samples = match target.multisample {
                1 => 2,
                2 => 4,
                _ => 1,
            };
            let stored = if target.msaa_downscale { 1 } else { samples };
            (
                target.data_addr,
                u64::from(target.stride_px.max(target.width))
                    .saturating_mul(u64::from(target.height))
                    .saturating_mul(guest_bytes_per_pixel(target.format).unwrap_or(4) as u64)
                    .saturating_mul(stored),
            )
        });
        let extent = scene
            .target
            .as_ref()
            .map(|target| (target.width, target.height))
            .or(scene.depth_extent)
            .unwrap_or((0, 0));
        let plane = u64::from(extent.0)
            .saturating_mul(u64::from(extent.1))
            .saturating_mul(16);
        let depth = [
            (scene.depth_addr, plane),
            (scene.depth_load_addr, plane),
            (scene.stencil_addr, plane),
        ];
        ChainSceneMeta { colour, depth }
    }

    fn invalidate_meta(&mut self, meta: ChainSceneMeta) {
        self.recorder
            .invalidate_guest_ranges(meta.colour, &meta.depth);
    }

    /// Whether this draw's fragment reads the destination
    /// colour: extraction's standing answer whole where
    /// its emission epoch still stands, else the shared
    /// memo extraction itself asks, never a second memo
    /// planning decodes the same blob behind.
    fn dest_reads(
        &mut self,
        answer: Option<DestAnswer>,
        gxp: &vitars_platform::gpu::GxpRecompile,
    ) -> bool {
        if let Some(reads) = answer.and_then(|answer| answer.standing_reads_dest()) {
            self.dest_shared += 1;
            return reads;
        }
        super::facts::reads_dest(&gxp.fprog)
    }

    /// Whether this draw takes the dual-source lowering
    /// for its destination read, answered as
    /// [`Self::dest_reads`] answers: the standing answer
    /// extraction judged on this draw's own gate data,
    /// else the shared memo beside it.
    fn dest_dual(
        &mut self,
        answer: Option<DestAnswer>,
        gxp: &vitars_platform::gpu::GxpRecompile,
    ) -> bool {
        if let Some(asked) = answer.and_then(|answer| answer.standing_dual_asked()) {
            self.dest_shared += 1;
            return asked;
        }
        super::facts::dual_asked(gxp)
    }

    /// Whether this draw's fragment reads the window
    /// position or takes an explicit derivative, from
    /// the shared memo whole: the scale gate asks it per
    /// draw in its own order, and the count names each
    /// decode beside every ask the memo answered.
    fn window_reads(&mut self, gxp: &vitars_platform::gpu::GxpRecompile) -> bool {
        let (reads, shared) = super::facts::reads_window_position(&gxp.fprog);
        if shared {
            self.window_shared += 1;
        } else {
            self.window_answers += 1;
        }
        reads
    }

    fn msaa_setting(&self) -> Setting {
        match vitars_platform::knobs::msaa_mode() {
            MsaaMode::Native => Setting::Native,
            MsaaMode::Off => Setting::Off,
            MsaaMode::Force2 => Setting::Force2,
            MsaaMode::Force4 => Setting::Force4,
        }
    }

    /// Plan one scene whole: eligibility first, then each
    /// rasterising draw through its governed plans; a
    /// draw assembling no primitive or clipped to no
    /// area plans nothing, as it paints and samples
    /// nothing. A chain clear pass - its draws all skip
    /// and a later pass reads its surface - plans no
    /// draws and retains its start whole: the seed, the
    /// exact load or the clear its address spells. Pure
    /// beside the module and clip caches and the ring
    /// placements, which rewind with the slot either way.
    /// Timed into `plan_ms` and its family split beside
    /// it: the standing family flushes at the exit
    /// whole, a refusal's included, so the split sums
    /// back to the total it names.
    #[allow(clippy::too_many_arguments)]
    fn plan_scene(
        &mut self,
        scene: &RenderScene,
        clear: [f32; 4],
        in_chain: bool,
        clear_pass: bool,
        presented: bool,
        final_pass: bool,
        depth_writeback: Option<DepthWriteback>,
        retain_depth_sample: bool,
        requested_scale: u32,
        disposition: Option<PassDisposition>,
    ) -> Result<GuestScenePlan, GuestError> {
        let started = std::time::Instant::now();
        let mut timing = PlanTiming::new();
        timing.enter(PlanFamily::Setup);
        let planned = self.plan_scene_timed(
            scene,
            clear,
            in_chain,
            clear_pass,
            presented,
            final_pass,
            depth_writeback,
            retain_depth_sample,
            requested_scale,
            disposition,
            &mut timing,
        );
        timing.flush();
        self.plan_total += started.elapsed();
        self.plan_families.absorb(timing);
        planned
    }

    fn plan_scene_timed(
        &mut self,
        scene: &RenderScene,
        clear: [f32; 4],
        in_chain: bool,
        clear_pass: bool,
        presented: bool,
        final_pass: bool,
        depth_writeback: Option<DepthWriteback>,
        retain_depth_sample: bool,
        requested_scale: u32,
        disposition: Option<PassDisposition>,
        timing: &mut PlanTiming,
    ) -> Result<GuestScenePlan, GuestError> {
        self.plan_scene_count += 1;
        // Resident upload plans stand across scenes
        // and chains: their identity is re-proved on
        // replay. Serving and retained plans stand
        // across this chain's scenes beside them,
        // their store mix and ranges re-proved on
        // replay, so a texture sampled in scene after
        // scene judges once where no pass between
        // wrote over its range; a pending upload and
        // an own window judge fresh a scene whole.
        let chain = self.recorder.guest_chain_id();
        self.texture_plans.retain_mut(|memo| {
            memo.pending = false;
            memo.self_window.is_none()
                && !memo.plan.self_live
                && if memo.plan.resident.is_some() {
                    memo.plan.source.is_none()
                        && memo.plan.crops.is_empty()
                        && memo.plan.overlay_bytes.is_empty()
                        && memo.plan.retained.is_none()
                        && memo.plan.depth.is_none()
                        && memo.plan.injections.is_empty()
                } else {
                    in_chain && memo.chain == chain && memo.store_mix != 0
                }
        });
        // The retain compacted the memos whole, so
        // their bucket chains stand rebuilt beside
        // the positions they now hold.
        self.texture_plan_index.clear();
        for at in 0..self.texture_plans.len() {
            let mix = self.texture_plans[at].mix;
            self.texture_plans[at].next = self.texture_plan_index.insert(mix, at);
        }
        // The serving staged dedup stands for this scene's plan
        // alone: an earlier scene recorded before this
        // one plans, so its uploads answer from the
        // resident cache whole, pending entries included,
        // and its servings stand pooled at record, the
        // first binding here staging whole beside them.
        // The staged skeletons' lists return to the
        // serving plan pools whole, so this scene's
        // staged clones stand in their shells instead
        // of allocating beside the last scene's.
        for staged in self.staged_servings.drain(..) {
            let mut plan = staged.plan;
            self.recorder.reclaim_serving_plan(&mut plan);
        }
        // Overlay judgements no binding of the last
        // scene took return their shells to the plan
        // pools whole, so extraction below fills from
        // the standing capacities instead of growing
        // its lists afresh beside them.
        for judgement in std::mem::take(&mut self.bound_overlays) {
            if let Some(crops) = judgement.crops {
                self.recorder.return_plan_crop_shell(crops);
            }
            if let Some(groups) = judgement.byte_groups {
                self.recorder.return_plan_group_shell(groups);
            }
        }
        let extent = scene_extent(scene);
        let rasterising: Vec<&GxmDraw> = scene
            .draws
            .iter()
            .filter(|draw| draw_rasterises(draw, extent))
            .collect();
        let draws_anything = !rasterising.is_empty() || clear_pass;
        let msaa_mode = vitars_platform::knobs::msaa_mode();
        // The planning knobs read once for the scene
        // whole, as the proven planner caches its mip
        // arms: extraction states them, every draw's
        // textures judge against the same answers, and
        // no binding re-reads the knob table or the
        // environment behind its own lock and hash. A
        // changed setting answers from the next scene,
        // as the anisotropy row already stands.
        self.knob_reads += 3;
        let mip_knobs = MipKnobs {
            guest_levels: vitars_platform::knobs::var("VITARS_GXP_MIPS_GUEST_LEVELS")
                .ok()
                .as_deref()
                != Some("0"),
            generated: vitars_platform::knobs::var("VITARS_GXP_MIPS")
                .ok()
                .as_deref()
                != Some("0"),
        };
        let anisotropy = anisotropy_cap(
            vitars_platform::knobs::texture_anisotropy(),
            self.recorder.anisotropy_ceiling(),
        );
        // The entry stated whole: the retained store and
        // cache occupancy standing here, the knobs this
        // plan reads, and the pass disposition the chain
        // judged, so extraction decides the window,
        // chain, depth hand-off and resource facts at
        // their sites instead of leaving them open beside
        // the judgements below. The colour load and the
        // depth hand-off derive from the stated store;
        // the self window scan prices the target at its
        // widest guest range, as extraction bounds it.
        // The lowering knobs push into the shader crate
        // before extraction links, as the proven path
        // pushes them before its link: the judgement
        // extraction stands is the judgement planning
        // asks beside it, under the same emission arms
        // whole, never a first scene spelled under arms
        // the push then moves.
        let _ = crate::renderer::knobs::gxp_dest_blend_lowering();
        let _ = crate::renderer::knobs::gxp_dest_enabled();
        let store = self.recorder.extraction_store();
        let resources = self.recorder.extraction_resources();
        let self_window_possible = scene.target.as_ref().is_some_and(|target| {
            let bytes = u64::from(target.stride_px.max(target.width))
                .saturating_mul(u64::from(target.height))
                .saturating_mul(8);
            scene.draws.iter().any(|draw| {
                draw.gxp.as_ref().is_some_and(|gxp| {
                    gxp.textures
                        .iter()
                        .chain(gxp.vertex_textures.iter())
                        .any(|bound| {
                            ranges_meet(
                                bound.tex.data_addr,
                                u64::from(bound.tex.width)
                                    .saturating_mul(u64::from(bound.tex.height))
                                    .saturating_mul(8),
                                target.data_addr,
                                bytes,
                            )
                        })
                })
            })
        });
        timing.enter(PlanFamily::Extract);
        let mut extracted = extract_with_shells(
            scene,
            &ExtractionContext {
                msaa_mode,
                diagnostic_knob: diagnostic_knob_set(),
                single_scene: !in_chain,
                depth_has_stencil: None,
                device: Some(self.recorder.extraction_device()),
                depth_handoff: None,
                retained_colour: None,
                colour_loads: None,
                self_window_possible: Some(self_window_possible),
                retain_depth_sample: Some(retain_depth_sample),
                zls_on: Some(crate::renderer::knobs::zls_on()),
                dest_input_enabled: Some(dest_input_enabled()),
                resources: Some(resources),
                retain_colour: Some(draws_anything && scene.target.is_some()),
                guest_mip_levels: Some(mip_knobs.guest_levels),
                generated_mips: Some(mip_knobs.generated),
                earlier_colour: Some(&store.earlier_colour),
                chain_colour: Some(&store.chain_colour),
                earlier_depth_ranges: Some(&store.earlier_depth_ranges),
                earlier_depth_planes: Some(&store.earlier_depth_planes),
                self_window_on: Some(crate::renderer::knobs::self_window_sampling()),
                retained_depth: Some(&store.retained_depth),
                disposition,
                store_complete: true,
            },
            self.recorder.take_extraction_shells(),
        );
        self.bound_overlays = std::mem::take(&mut extracted.overlays);
        self.recorder
            .return_extraction_shells(std::mem::take(&mut extracted.extraction_shells));
        self.link_judgements += extracted.link_judgements;
        self.link_shared += extracted.link_shared;
        self.dest_answers += extracted.dest_answers;
        self.dest_shared += extracted.dest_shared;
        self.guest_attr_allocs += extracted.guest_attr_allocs;
        self.guest_attr_bytes += extracted.guest_attr_bytes;
        self.guest_attr_shared += extracted.guest_attr_shared;
        self.overlay_allocs += extracted.overlay_allocs;
        self.overlay_bytes += extracted.overlay_bytes;
        self.overlay_shared += extracted.overlay_shared;
        self.overlay_reused += extracted.overlay_reused;
        self.extraction_list_allocs += extracted.extraction_list_allocs;
        self.extraction_list_bytes += extracted.extraction_list_bytes;
        self.extraction_list_reused += extracted.extraction_list_reused;
        self.recorder.note_row_cover_pricing(
            extracted.row_cover_allocs,
            extracted.row_cover_bytes,
            extracted.row_cover_reused,
        );
        if let Some(refusal) = &extracted.verdict {
            // The extraction lists return whole beside
            // the refusal, nothing submitted naming
            // them, so the next scene fills the standing
            // shells instead of allocating beside them.
            let refusal = GuestError::Refused {
                reason: refusal.reason,
                detail: refusal.word.clone(),
            };
            self.recorder
                .return_judgement_list_shell(std::mem::take(&mut extracted.linked));
            self.recorder
                .return_answer_list_shell(std::mem::take(&mut extracted.dest));
            return Err(refusal);
        }
        timing.enter(PlanFamily::Judge);
        // The judgement each rasterising draw stands
        // under, in rasterising order beside the draws
        // themselves: planning asks it whole where its
        // own link spelling matches, and judges its own
        // link where a spelling differs.
        // The scene lists stand in pooled shells
        // whole, as the reference shape holds its
        // per-draw state across passes: planning
        // gathered each list afresh a pass and dropped
        // it spent, however many passes spelled the
        // same draws.
        let mut judgements = self.recorder.take_judgement_list_shell(rasterising.len());
        let mut extracted_linked = std::mem::take(&mut extracted.linked);
        judgements.extend(
            extracted_linked
                .iter_mut()
                .enumerate()
                .filter(|(index, _)| draw_rasterises(&scene.draws[*index], extent))
                .map(|(_, judgement)| judgement.take()),
        );
        self.recorder.return_judgement_list_shell(extracted_linked);
        debug_assert_eq!(judgements.len(), rasterising.len());
        // The destination answer each rasterising draw
        // stands under, in rasterising order beside the
        // judgements: planning's reader scan, clip feed
        // and draw plan answer from it whole where its
        // emission epoch still stands.
        let mut answers = self.recorder.take_answer_list_shell(rasterising.len());
        let extracted_dest = std::mem::take(&mut extracted.dest);
        answers.extend(
            extracted_dest
                .iter()
                .enumerate()
                .filter(|(index, _)| draw_rasterises(&scene.draws[*index], extent))
                .map(|(_, answer)| *answer),
        );
        self.recorder.return_answer_list_shell(extracted_dest);
        debug_assert_eq!(answers.len(), rasterising.len());
        let target = scene.target.as_ref();
        let depth_only = target.is_none();
        let Some((width, height)) = extent else {
            return Err(unsupported("scene has no colour target"));
        };
        if target.is_some()
            && scene
                .depth_extent
                .is_some_and(|extent| extent != (width, height))
        {
            return Err(unsupported("depth extent differs from the colour target"));
        }
        let (target_addr, target_format, target_gamma, guest_mode, downscale, stride_px) =
            match target {
                Some(target) => (
                    target.data_addr,
                    target.format,
                    target.gamma,
                    target.multisample,
                    target.msaa_downscale,
                    target.stride_px,
                ),
                None => (0, 0, false, 0, false, width),
            };
        let colour_kind = ColourKey {
            addr: target_addr,
            width,
            height,
            stride_px,
            format: target_format,
            gamma: target_gamma,
        }
        .kind();
        let raw64 = colour_kind == ColourKind::Raw64;
        // The sample count whole, in the proven order:
        // extraction already judged the diagnostic knob,
        // so the count judgement reads the setting alone.
        let setting = self.msaa_setting();
        let samples = SceneSampleFacts {
            draws_anything: draws_anything || depth_only,
            depth_only,
            raw64,
            guest_mode,
            downscale,
        }
        .judge(|| false, || setting)
        .map_err(|refusal| GuestError::Refused {
            reason: refusal.reason,
            detail: format!("sample detail {}", refusal.detail),
        })?;
        guest_spelling(samples, false, false, false, || false).map_err(|refusal| {
            GuestError::Refused {
                reason: refusal.reason,
                detail: format!("multisample detail {}", refusal.detail),
            }
        })?;
        // The stored grid shape whole, judged before the
        // destination gate beside the retained identity
        // below: whether this target stores raw samples
        // decides which attachment image the pass draws
        // into, and so which exact uses its format query
        // names. A forced count over a single-sample
        // guest target resolves in-pass whatever the
        // downscale bit spells; only a multisample guest
        // mode without the downscale stands raw.
        let grid = TargetGrid {
            width,
            height,
            guest_mode,
            downscale,
            raw64,
            setting,
        };
        // Destination readers the dual-source lowering
        // does not take read the colour attachment in
        // place where the gate allows it, judged whole
        // before any draw plans so every pipeline builds
        // against the pass variant the scene draws in.
        // The raw grid reads in place beside the resolved
        // picture: the attachment is the same multisample
        // image either way, and only raw colour words,
        // which do not blend, keep the copy split whole.
        let (per_stage, per_set) = self.recorder.input_attachment_limits();
        let device_dual = self.recorder.decision().features.dual_source_blend;
        let gate = InputGate {
            depth_only,
            samples,
            raw_colour: raw64,
            per_stage_input_attachments: per_stage,
            set_input_attachments: per_set,
        };
        // The reader scan stands last in the gate's seam
        // order: it runs only where every fact before it
        // still allows, exactly as `allows` judges it.
        let mut dest_input = gate.allows(
            dest_input_enabled,
            || {
                self.recorder
                    .dest_input_format_offered(colour_kind, samples, grid.raw())
            },
            || true,
        );
        #[cfg(test)]
        if self.force_dest_copy {
            dest_input = false;
        }
        if dest_input {
            dest_input = false;
            for (draw, answer) in rasterising.iter().zip(&answers) {
                if let Some(gxp) = draw.gxp.as_ref()
                    && self.dest_reads(*answer, gxp)
                    && !(device_dual && self.dest_dual(*answer, gxp))
                {
                    dest_input = true;
                    break;
                }
            }
        }
        // The retained colour identity at its stored
        // extent: the raw sample grid where the target
        // stores samples, the raster picture otherwise.
        // The picture stands tight at the stored width
        // whatever guest pitch the key spells; the pitch
        // - the stride, or the stored width where the
        // stride names less than a row - prices the guest
        // byte space alone: the seed descriptor's rows,
        // invalidation, the window overlay, as the proven
        // chain prices it. A raw grid's pitch may stand
        // past its stored width whole, as the proven
        // chain prices it.
        // A pass whose draws all write no colour (masked
        // off or fragment-disabled) owns no colour: it
        // must not clear, commit or invalidate the
        // retained picture it never painted, as an empty
        // scene disturbs nothing. Depth still commits.
        let probe_key = ColourKey {
            addr: target_addr,
            width,
            height,
            stride_px,
            format: target_format,
            gamma: target_gamma,
        };
        let paints_colour = clear_pass
            || rasterising.iter().any(|draw| {
                draw.gxp.as_ref().is_some_and(|gxp| {
                    target_write_mask(
                        gxp.blend_state[0],
                        gxp.fragment_program_enabled,
                        probe_key.alpha_single(),
                        probe_key.alpha_fix(),
                    ) != 0
                })
            });
        let retain_colour = draws_anything && paints_colour && !depth_only;
        let raw = grid.raw() && retain_colour;
        let mut colour_key = ColourKey::of_target(&TargetFacts {
            addr: target_addr,
            width,
            height,
            stride_px,
            format: target_format,
            gamma: target_gamma,
            raw,
            guest_mode,
        });
        if retain_colour && target_addr == 0 {
            return Err(unsupported("colour target names no guest address"));
        }
        if !retain_colour {
            // An empty scene returns its clear at the
            // raster extent whatever the stored pitch.
            colour_key.stride_px = colour_key.width;
        }
        // The clear-every-frame knob gates intermediate
        // surfaces only: the presented surface loads
        // across frames regardless, as the proven chain
        // loads it.
        let mut load_colour = retain_colour
            && self.recorder.guest_colour_loads(
                colour_key,
                !presented && crate::renderer::knobs::rtt_clear_every_frame(),
            );
        // A chain pass composing over a surface an
        // earlier pass in its chain wrote into its tight
        // rows, past the exact image, starts from the
        // overlay seed: the earlier surfaces' crops copy
        // into the retained picture in record order, over
        // the zero base where the overlay's grace answers
        // the rest, and the pass loads that picture whole
        // - blended, destination-reading or replacing
        // alike, as the proven chain seeds it. Where
        // crops cannot spell the overlay whole - a
        // texel-unaligned composition, a segment
        // splitting a word, more rectangles than the
        // crop cap - the same overlay paints in guest
        // bytes through the scratch, byte-shifted as
        // guest memory lies. A required seed no spelling
        // serves exact - the overlay covering short -
        // refuses whole under ChainShape rather than
        // blending over the clear and painting bytes
        // neither renderer spells. A surface an
        // earlier chain left standing is no seed writer:
        // the pass loads its exact identity or clears, as
        // the proven chain answers a retained overlap.
        let mut seed_crops: Vec<GuestTextureCrop> = Vec::new();
        let mut seed_bytes: Vec<GuestSeedBytes> = Vec::new();
        let mut seed_zero = false;
        let mut seed_decode: Option<GuestSeedDecode> = None;
        if in_chain && retain_colour {
            let earlier = self.recorder.guest_chain_colour_keys();
            if seed_need(colour_key, &earlier) == SeedNeed::Required {
                // The target spelled as its own descriptor:
                // the shared colour-format table names the
                // base and selector its guest bytes decode
                // through, exact or no seed at all - a seed
                // read through an inexact mapping would
                // load the wrong channels, as the proven
                // chain refuses it under ChainShape.
                let guest_bpp = guest_bytes_per_pixel(colour_key.format);
                let (tex_format, exact) =
                    vitars_platform::gpu::color_format_to_texture_format(colour_key.format);
                let base_format = (tex_format >> 24) & 0xff;
                let selector = (tex_format >> 12) & 0x7;
                let decode = match (colour_key.format, guest_bpp) {
                    (0, Some(_)) => None,
                    (_, Some(_)) if colour_kind.is_raw64() => Some(GuestSeedDecode::Raw64),
                    (_, Some(bpp))
                        if exact
                            && descriptor_bytes(base_format) == Some(bpp)
                            && retained_spelling(base_format, selector << 12).is_some() =>
                    {
                        Some(GuestSeedDecode::Convert {
                            base_format,
                            selector,
                        })
                    }
                    _ => {
                        return Err(GuestError::Refused {
                            reason: IneligibleReason::ChainShape,
                            detail: format!(
                                "required overlay seed unavailable target {:#x} {}x{} stride {}",
                                target_addr, width, height, stride_px
                            ),
                        });
                    }
                };
                let guest_bpp = guest_bpp.unwrap_or(4);
                let descriptor = SampleDescriptor {
                    addr: target_addr,
                    width: colour_key.width,
                    height: colour_key.height,
                    faces: 1,
                    compressed: false,
                    planar_yuv: false,
                    raw_identity: true,
                    supported: true,
                    row_bytes: colour_key.pitch_px().saturating_mul(guest_bpp as u32),
                    base_format: if colour_key.format == 0 {
                        0x0c
                    } else {
                        base_format
                    },
                    selector: if colour_key.format == 0 { 0 } else { selector },
                    seam_bytes: guest_bpp,
                    seam: Seam::Byte,
                    gamma: false,
                    mips: false,
                    float_chain: false,
                    // Seed base: allocation padding answers zero.
                    guest_unwritten: true,
                    colour_anchored: false,
                };
                let mut row_cover_pricing = PlanListPricing::default();
                let mut row_cover_scratch = self.recorder.take_row_cover_scratch();
                let covered = overlay_shape(&descriptor, &earlier).is_some_and(|shape| {
                    overlay_covers_scratch(
                        &shape,
                        &earlier,
                        &[],
                        &mut row_cover_scratch,
                        &mut row_cover_pricing,
                    )
                });
                self.recorder.return_row_cover_scratch(row_cover_scratch);
                // Plain pictures take crops where they spell
                // the overlay whole; a non-plain picture
                // always stands in guest bytes, decoded
                // into the attachment whole, the exact
                // surface under its neighbours included -
                // its own bytes encode and decode as the
                // proven CPU seed quantises them.
                // The seed lists stand in pooled shells
                // whole, the exact surface's own crop or
                // group retained out in place instead of
                // collecting a second list beside the
                // first; a shell the overlay refused
                // returns empty for the next seed.
                let mut pricing = PlanListPricing::default();
                let mut crop_shell = Vec::new();
                let crops_spell = decode.is_none() && covered && {
                    crop_shell = self.recorder.take_plan_crop_shell();
                    overlay_crops(
                        &earlier,
                        target_addr,
                        colour_key.width,
                        colour_key.height,
                        descriptor.row_bytes,
                        &mut crop_shell,
                        &mut pricing,
                    )
                };
                if crops_spell {
                    seed_zero = !crops_cover(
                        colour_key.width,
                        colour_key.height,
                        &crop_shell,
                        &mut row_cover_pricing,
                    );
                    crop_shell.retain(|crop| crop.key != colour_key);
                    seed_crops = crop_shell;
                } else {
                    self.recorder.return_plan_crop_shell(crop_shell);
                    let word_row = (colour_key.width * guest_bpp as u32).div_ceil(4) * 4;
                    let mut group_shell = Vec::new();
                    let mut segment_shells = Vec::new();
                    let groups_spell = covered && {
                        group_shell = self.recorder.take_plan_group_shell();
                        segment_shells = self.recorder.take_plan_segment_shells();
                        overlay_segments(
                            &earlier,
                            target_addr,
                            colour_key.width,
                            colour_key.height,
                            descriptor.row_bytes,
                            guest_bpp,
                            word_row,
                            &mut group_shell,
                            &mut segment_shells,
                            &mut pricing,
                        )
                    };
                    self.recorder.return_plan_segment_shells(segment_shells);
                    if !groups_spell {
                        self.recorder.return_plan_group_shell(group_shell);
                        self.recorder.note_plan_list_pricing(
                            pricing.allocs,
                            pricing.bytes,
                            pricing.reused,
                        );
                        self.recorder.note_row_cover_pricing(
                            row_cover_pricing.allocs,
                            row_cover_pricing.bytes,
                            row_cover_pricing.reused,
                        );
                        return Err(GuestError::Refused {
                            reason: IneligibleReason::ChainShape,
                            detail: format!(
                                "required overlay seed unavailable target {:#x} {}x{} stride {}",
                                target_addr, width, height, stride_px
                            ),
                        });
                    }
                    seed_zero = !byte_segments_cover(
                        colour_key.width * guest_bpp as u32,
                        word_row,
                        colour_key.height,
                        &group_shell,
                        &mut row_cover_pricing,
                    );
                    if decode.is_none() {
                        // The exact surface's own group
                        // stands aside in place, its
                        // segment shell returning whole
                        // beside the groups that stand.
                        let mut at = 0;
                        while at < group_shell.len() {
                            if group_shell[at].key == colour_key {
                                let group = group_shell.remove(at);
                                self.recorder.return_plan_segment_shell(group.segments);
                            } else {
                                at += 1;
                            }
                        }
                    }
                    seed_bytes = group_shell;
                    seed_decode = decode;
                }
                self.recorder
                    .note_plan_list_pricing(pricing.allocs, pricing.bytes, pricing.reused);
                self.recorder.note_row_cover_pricing(
                    row_cover_pricing.allocs,
                    row_cover_pricing.bytes,
                    row_cover_pricing.reused,
                );
                load_colour = true;
            }
        }
        if seed_refuses(raw, load_colour, || self.recorder.sample_rate_shading()) {
            return Err(GuestError::Refused {
                reason: IneligibleReason::TargetMsaa,
                detail: "raw grid load seed needs sample-rate shading".to_string(),
            });
        }
        if raw && !self.recorder.colour_sampled_at(colour_kind, samples) {
            return Err(GuestError::Refused {
                reason: IneligibleReason::TargetMsaa,
                detail: format!("colour format does not sample at {samples} samples"),
            });
        }

        // The depth attachment stands where a draw can
        // touch it or a retained hand-off names it: a
        // depth test or write, stencil state past the
        // guest default, a named stencil plane, or the
        // FORCE_LOAD / FORCE_STORE bits with a depth
        // surface named. Where none stands the pass is
        // depthless exactly as before.
        let zls_on = crate::renderer::knobs::zls_on();
        // A single scene's skipping draws still hand
        // its depth off as named; in a chain only a
        // recording pass does, and a clear pass loads
        // alone, its store refused at disposition.
        let depth_acts = depth_only || (!scene.draws.is_empty() && (draws_anything || !in_chain));
        let hand_off =
            zls_on && scene.depth_addr != 0 && depth_acts && scene.zls_control & 0x6 != 0;
        let stencil = stencil_needed(
            &StencilNeed {
                stencil_named: scene.stencil_addr != 0,
                retain_depth_sample,
                zls_on,
                depth_named: scene.depth_addr != 0,
                has_draws: depth_acts,
                zls_control: scene.zls_control,
            },
            scene.draws.iter().map(|draw| DrawStencil {
                rasterises: !in_chain || draw_rasterises(draw, extent),
                stencil: draw.gxp.as_ref().map(|gxp| (gxp.stencil, gxp.two_sided)),
            }),
        );
        let depth_needed = scene
            .draws
            .iter()
            .filter(|draw| !in_chain || draw_rasterises(draw, extent))
            .any(|draw| {
                draw_needs_depth(
                    draw.gxp
                        .as_ref()
                        .map(|gxp| (gxp.depth_func, gxp.depth_write)),
                )
            });
        let depthless = !depth_only && !depth_needed && !stencil && !hand_off;
        // The format chooses whole even where the pass
        // stands depthless, as the proven planner orders
        // it: the framebuffer gate reads its stencil plane
        // either way, and no offered format refuses by
        // name rather than rasterising at another count. A
        // load an exact retained surface answers keeps
        // that surface's format, where it spells the
        // stencil need and the device still offers it.
        let load_addr = if scene.depth_load_addr != 0 {
            scene.depth_load_addr
        } else {
            scene.depth_addr
        };
        let retained_format = (hand_off && scene.zls_control & 0x2 != 0)
            .then(|| {
                self.recorder
                    .guest_depth_candidates(load_addr, width, height)
                    .into_iter()
                    .filter(|key| key.samples == samples)
                    .find_map(|key| {
                        DepthFormat::from_word(key.format_word as u32).filter(|format| {
                            (!stencil || format.has_stencil())
                                && self.recorder.depth_format_offered(*format, samples)
                        })
                    })
            })
            .flatten();
        let depth_format = match retained_format {
            Some(format) => format,
            None => choose_depth_format(stencil, |format| {
                self.recorder.depth_format_offered(format, samples)
            })
            .ok_or_else(|| GuestError::Refused {
                reason: if samples > 1 {
                    IneligibleReason::TargetMsaa
                } else {
                    IneligibleReason::ResourceLimit
                },
                detail: format!("no depth format attaches at {samples} samples"),
            })?,
        };
        let (fb_colour, fb_depth, fb_stencil) = self.recorder.framebuffer_sample_counts();
        judge_framebuffer(
            samples,
            depth_format.has_stencil(),
            || self.recorder.colour_sample_counts(colour_kind),
            fb_colour,
            fb_depth,
            fb_stencil,
        )
        .map_err(|refusal| GuestError::Refused {
            reason: refusal.reason,
            detail: format!("framebuffer detail {}", refusal.detail),
        })?;
        // The hand-off resolved against what stands
        // retained: an exact surface loads, nothing
        // retained starts cleared, and another spelling
        // alone refuses by name rather than inventing the
        // surface. A copy arm needs transfer both ways.
        let intent = depth_intent(&DepthIntentFacts {
            zls_on,
            depth_addr: scene.depth_addr,
            depth_load_addr: scene.depth_load_addr,
            zls_control: scene.zls_control,
            has_draws: depth_acts,
            width,
            height,
            format: depth_format,
            samples,
        });
        let depth_key = |key: Option<super::state::DepthSurfaceKey>| {
            key.map(|key| DepthKey {
                addr: key.addr,
                width: key.width,
                height: key.height,
                format_word: key.format.word() as i32,
                samples: key.samples,
            })
        };
        let committed: Vec<super::retained::HeldDepth> = match intent.load {
            Some(load) => self
                .recorder
                .guest_depth_candidates(load.addr, width, height)
                .into_iter()
                .map(|key| super::retained::HeldDepth {
                    key,
                    stencil_addr: 0,
                })
                .collect(),
            None => Vec::new(),
        };
        // A surface retained only for a later sample
        // stands beside the guest store where the chain
        // judgement names it and no FORCE_STORE already
        // retains the plane whole.
        let sample_store = depth_sample_store_stands(
            retain_depth_sample,
            intent.store.is_some(),
            scene.depth_addr != 0,
        ) && (depth_only || !scene.draws.is_empty());
        let store_key = depth_key(intent.store).or_else(|| {
            sample_store.then_some(DepthKey {
                addr: scene.depth_addr,
                width,
                height,
                format_word: depth_format.word() as i32,
                samples,
            })
        });
        let resolution = resolve_depth(depth_key(intent.load), store_key, &[], &committed);
        if resolution.source == DepthSource::Mismatch {
            return Err(GuestError::Refused {
                reason: IneligibleReason::TargetMsaa,
                detail: format!(
                    "retained depth at {:#x} stands at another format or count",
                    load_addr
                ),
            });
        }
        let load_served = matches!(resolution.source, DepthSource::Committed(_));
        let copy_arm = (load_served && (!resolution.adopt || sample_store))
            || (resolution.store.is_some() && resolution.load.is_some() && !resolution.adopt);
        if copy_arm && !self.recorder.depth_transfer_offered(depth_format, samples) {
            return Err(GuestError::Refused {
                reason: IneligibleReason::DepthLoad,
                detail: format!("depth format does not transfer at {samples} samples"),
            });
        }
        if rasterising.len() > MAX_GUEST_DRAWS {
            return Err(unsupported("scene has more draws than one recording holds"));
        }
        if !clear.iter().all(|value| value.is_finite()) {
            return Err(unsupported("clear is not finite"));
        }

        // Internal resolution: the final pass at twice
        // the guest extent, only where every extent it
        // touches is either scaled with it or provably
        // extent-free, as the proven gate spells it.
        // Single sample (the scale replaces the guest's
        // multisampling question, it does not compound
        // it), byte colour (the box resolve spells exact),
        // no destination or self-window reads (texel-space
        // reads of the attachment), no window-position or
        // explicit-derivative reads (pixel coordinates
        // would double, per-pixel differences halve), and
        // no depth hand-off (a retained depth surface
        // names the guest extent). A composition seed
        // upscales in exact nearest blocks where the
        // format blits both ways; a line or point draw
        // stays native, its one-pixel width no extent-free
        // shape at twice the size; an overlay seed spelled
        // in crops or guest bytes into the retained
        // picture stays native, as the proven decode seed
        // does. Any other shape keeps the pass native
        // rather than refusing the chain: the setting
        // sharpens the frames it can prove and leaves the
        // rest exactly as the device drew them.
        let scale = if requested_scale > 1
            && !depth_only
            && !rasterising.is_empty()
            && samples == 1
            && !raw
            && matches!(colour_kind, ColourKind::Unorm8 | ColourKind::Srgb8)
            && !hand_off
            && !sample_store
            && depth_writeback.is_none()
            && seed_crops.is_empty()
            && seed_bytes.is_empty()
            && seed_decode.is_none()
            && width.saturating_mul(2) <= MAX_SURFACE_EXTENT
            && height.saturating_mul(2) <= MAX_SURFACE_EXTENT
            && width.saturating_mul(2) <= self.recorder.extraction_device().max_target_width
            && height.saturating_mul(2) <= self.recorder.extraction_device().max_target_height
            && self.recorder.colour_sampled_at(colour_kind, 1)
            && (!load_colour || self.recorder.colour_blits(colour_kind))
            && rasterising.iter().all(|draw| {
                draw.gxp
                    .as_ref()
                    .is_some_and(|gxp| primitive_has_faces(gxp.primitive))
            })
            && !rasterising.iter().zip(&answers).any(|(draw, answer)| {
                draw.gxp.as_ref().is_some_and(|gxp| {
                    self.dest_reads(*answer, gxp)
                        || self.window_reads(gxp)
                        || gxp
                            .textures
                            .iter()
                            .chain(gxp.vertex_textures.iter())
                            .any(|bound| {
                                bound.tex.data_addr >= target_addr
                                    && u64::from(bound.tex.data_addr)
                                        < u64::from(target_addr) + colour_key.bytes()
                            })
                })
            }) {
            2
        } else {
            1
        };
        // The clip verdict over the whole pass, measured
        // before any draw plans, as the feed judges it.
        let mut duals = self.recorder.take_dual_list_shell(rasterising.len());
        duals.extend(rasterising.iter().zip(&answers).map(|(draw, answer)| {
            draw.gxp
                .as_ref()
                .is_some_and(|gxp| device_dual && self.dest_dual(*answer, gxp))
        }));
        let feed: Vec<FeedDraw<'_>> = rasterising
            .iter()
            .zip(&duals)
            .map(|(draw, dual_source)| FeedDraw {
                gxp: draw.gxp.as_ref(),
                dual_source: *dual_source,
            })
            .collect();
        let decision = self.clip.decide(Some((target_addr, width, height)), &feed);
        self.recorder.return_dual_list_shell(duals);

        let context = SceneTransform {
            orientation: Orientation::Identity,
            guest_extent: (width, height),
            scale,
            viewport_limits: self.recorder.extraction_device().viewport_limits,
        };
        // The guest ranges a memory window may not read
        // captured bytes over: this scene's own colour
        // surface at its stored extent, and its depth and
        // stencil planes priced as the guest format lays
        // them out (stride from the depth control word,
        // sample rows where multisampled, the sample size
        // the format field spells).
        let (scale_x, scale_y): (u32, u32) = match samples {
            2 => (2, 1),
            4 => (2, 2),
            _ => (1, 1),
        };
        let plane_stride =
            ((((scene.zls_control >> 3) & 0xff) + 1) * 32).max(width.saturating_mul(scale_x));
        let plane_rows = |sample: u64| {
            u64::from(plane_stride)
                .saturating_mul(sample)
                .saturating_mul(u64::from(height) * u64::from(scale_y))
        };
        let (depth_sample, stencil_plane) = match scene.zls_control & 0x07EE_E000 {
            0x0002_2000 => (0, true),
            0x0126_6000 => (4, false),
            0x0244_4000 => (2, false),
            0x0004_4000 | 0x000C_C000 => (4, false),
            _ => (4, true),
        };
        // A depthless pass writes no plane byte,
        // however stale a depth address it names: it
        // claims no plane range against a later
        // descriptor, and invalidates nothing over
        // the address it never wrote.
        let ranges = WindowRanges {
            own: colour_key,
            colour: (target_addr, if depth_only { 0 } else { colour_key.bytes() }),
            depth: if depthless {
                [(0, 0), (0, 0)]
            } else {
                [
                    (scene.depth_addr, plane_rows(depth_sample)),
                    (
                        if stencil_plane { scene.stencil_addr } else { 0 },
                        if stencil_plane { plane_rows(1) } else { 0 },
                    ),
                ]
            },
            extent: (width, height),
            samples,
            clear,
            load_colour,
            depth_only,
            colour_kind,
            alpha_single: colour_key.alpha_single(),
            alpha_fix: colour_key.alpha_fix(),
            mip_knobs,
            anisotropy,
        };
        let mut draws = Vec::with_capacity(rasterising.len());
        // The rectangles the draws planned so far wrote,
        // for each reader's self-window judgement in
        // turn: a draw a region clip scissors away whole
        // marks nothing, as the proven loop marks it.
        let mut written = self.recorder.take_written_list_shell(rasterising.len());
        for ((draw, judgement), answer) in rasterising
            .into_iter()
            .zip(judgements.iter_mut().map(Option::take))
            .zip(answers.iter().copied())
        {
            let planned = self.plan_draw(
                draw,
                context,
                decision,
                depthless,
                depth_format,
                samples,
                dest_input,
                ranges,
                in_chain,
                &written,
                judgement,
                answer,
                timing,
            )?;
            timing.resume(PlanFamily::Judge);
            if !draw
                .region_clip
                .rect_in(width, height)
                .is_some_and(|(_, _, width, height)| width == 0 || height == 0)
            {
                let scale = context.scale.max(1) as f32;
                written.push((
                    planned.viewport[0] / scale,
                    planned.viewport[1] / scale,
                    planned.viewport[2] / scale,
                    planned.viewport[3] / scale,
                ));
            }
            draws.push(planned);
        }
        self.recorder.return_judgement_list_shell(judgements);
        self.recorder.return_answer_list_shell(answers);
        self.recorder.return_written_list_shell(written);
        // The gate judged a reader standing; where the
        // link lowered every reader to a blend in the
        // unit, no draw reads in place and the pass
        // stands ordinary rather than naming an input
        // nothing binds.
        let dest_input = dest_input && draws.iter().any(|draw| draw.needs_dest);
        Ok(GuestScenePlan {
            depth_only,
            colour_kind,
            alpha_single: colour_key.alpha_single(),
            alpha_fix: colour_key.alpha_fix(),
            width: width * scale,
            height: height * scale,
            scale,
            clear,
            samples,
            colour_key,
            raw,
            load_colour,
            retain_colour,
            final_pass,
            seed_crops,
            seed_bytes,
            seed_zero,
            seed_decode,
            dest_input,
            plane_ranges: ranges.depth,
            depth: (!depthless).then_some(GuestDepthPlan {
                format: depth_format,
                clear_depth: depth_clear(scene.depth_clear),
                clear_stencil: u32::from(scene.stencil_clear),
                load: resolution.load,
                store: resolution.store,
                load_served,
                stencil_addr: scene.stencil_addr,
                sample_store,
                writer: plane_writer_of(scene, samples),
                ranges: ranges.depth,
            }),
            depth_writeback,
            diag_grid: false,
            draws,
        })
    }

    /// One captured upload whole: the resident hit
    /// proven by identity before any texel
    /// materialises, staging nothing and forcing no
    /// decode, or the staging pieces the `texture`
    /// judgement places in the ring - the guest's own
    /// chain level for level, the CPU chain where
    /// nobody authored one and the device does not
    /// generate, level 0 alone where generation or one
    /// level stands - staged into the plan's texels at
    /// the copies' own offsets, the format judged
    /// usable on this device before anything records.
    fn upload_plan(
        &mut self,
        tex: &vitars_platform::gpu::GxmTexture,
        descriptor: &Descriptor,
        shape: &super::texture::Shape,
        verdict: super::texture::MipVerdict,
        anisotropy: u32,
    ) -> Result<GuestTexturePlan, GuestError> {
        let features = self.recorder.upload_format_features(shape.format);
        let linear = filter_linear(descriptor, shape.levels) && features.filter_linear;
        let image_use = owned_image_use(false, shape.levels, false, verdict.generate);
        judge_format(
            linear,
            features,
            image_use,
            self.recorder.upload_image_fits(
                shape.format,
                tex.width,
                tex.height,
                shape.levels,
                image_use,
                shape.layers,
                shape.cube,
            ),
        )
        .map_err(|refusal| GuestError::Refused {
            reason: refusal.reason,
            detail: format!("texture format detail {}", refusal.detail),
        })?;
        // The resident identity whole, judged without
        // reading a texel: the staged length from the
        // shape alone - every built face's staged
        // levels at the staging texel width, the guest
        // and CPU chains whole, level 0 alone where
        // generation or one level stands - so the key a
        // hit names is the key its miss inserted under.
        let spelling = if verdict.guest_chain && shape.levels > 1 {
            2
        } else if verdict.cpu_chain(shape.levels) {
            3
        } else if verdict.generate {
            1
        } else {
            0
        };
        let staged_levels = if matches!(spelling, 2 | 3) {
            shape.levels
        } else {
            1
        };
        let staged_len = shape.built_faces() as usize
            * (0..staged_levels)
                .map(|level| {
                    (tex.width >> level).max(1) as usize
                        * (tex.height >> level).max(1) as usize
                        * shape.staging_bytes_per_texel()
                })
                .sum::<usize>();
        let resident = super::recorder::GuestResidentIdentity {
            identity: tex.key,
            decode_id: tex.rgba.decode_id(),
            mips_decode_id: tex
                .guest_mips
                .as_ref()
                .map_or(0, |mips| mips.texels.decode_id()),
            addr: tex.data_addr,
            span: guest_span(descriptor),
            spelling,
            staged_len,
            source: tex.rgba.clone(),
            mips_source: tex.guest_mips.as_ref().map(|mips| mips.texels.clone()),
        };
        // Identity first, as the proven cache lookup
        // judges it: a proven hit stages no copy, places
        // nothing in the ring and forces no decode, the
        // plan standing empty whole beside its identity.
        if self.recorder.resident_hit(
            &resident,
            tex.width,
            tex.height,
            shape.format,
            shape.levels,
            shape.layers,
            shape.cube,
        ) {
            return Ok(GuestTexturePlan {
                width: tex.width,
                height: tex.height,
                texels: Vec::new(),
                sampler: judge_sampler(
                    descriptor,
                    shape.levels,
                    features.filter_linear,
                    anisotropy,
                    self.recorder.sampler_mirror_clamp_to_edge(),
                ),
                source: None,
                crops: Vec::new(),
                overlay_bytes: Vec::new(),
                retained: None,
                injections: Vec::new(),
                self_live: false,
                format: shape.format,
                levels: shape.levels,
                generate_mips: verdict.generate,
                upload_copies: Vec::new(),
                zero_base: false,
                layers: shape.layers,
                cube: shape.cube,
                unit: 0,
                dummy: false,
                depth: None,
                resident: Some(resident),
                serving_stage: 0,
                proof: None,
                serving_builds: false,
                direct_convert: None,
            });
        }
        // Miss path only: the upload reads these bytes
        // whole, so their length is judged here and
        // never in front of an identity hit.
        if tex.rgba.len() != shape.expected_bytes {
            return Err(unsupported("texture texels do not match its shape"));
        }
        let guest_len = tex.guest_mips.as_ref().map(|mips| mips.texels.len());
        let upload = plan_upload(&mut self.staging, descriptor, shape, verdict, guest_len)
            .map_err(|refusal| GuestError::Refused {
                reason: refusal.reason,
                detail: format!("staging detail {}", refusal.detail),
            })?;
        // The pieces stand in the ring at its head; the
        // plan's texels carry them from zero, copies and
        // pieces shifted whole by the first placement.
        // The texels stand in one pooled shell whole,
        // as the reference shape stages its uploads
        // through standing staging: the pieces tile
        // the shell and the staging below overwrites
        // every byte, so no texel a returned shell
        // carried stands beside them and no standing
        // byte zeroes afresh.
        let base = upload.pieces.first().map_or(0, |piece| piece.offset);
        let end = upload
            .pieces
            .iter()
            .map(|piece| piece.offset + piece.len as u64)
            .max()
            .unwrap_or(base);
        let mut texels = self.recorder.take_texel_shell((end - base) as usize);
        let shifted = super::texture::UploadPlan {
            pieces: upload
                .pieces
                .iter()
                .map(|piece| super::texture::Piece {
                    offset: piece.offset - base,
                    ..*piece
                })
                .collect(),
            copies: upload
                .copies
                .iter()
                .map(|copy| super::texture::Copy {
                    offset: copy.offset - base,
                    ..*copy
                })
                .collect(),
            chain_bytes: upload.chain_bytes,
        };
        stage_into(
            &mut texels,
            &tex.rgba,
            tex.guest_mips.as_ref().map(|mips| &**mips.texels),
            descriptor,
            shape,
            &shifted,
        );
        debug_assert_eq!(texels.len(), staged_len, "staged length judged whole");
        self.recorder.note_resident_staged(texels.len());
        Ok(GuestTexturePlan {
            width: tex.width,
            height: tex.height,
            texels,
            sampler: judge_sampler(
                descriptor,
                shape.levels,
                features.filter_linear,
                anisotropy,
                self.recorder.sampler_mirror_clamp_to_edge(),
            ),
            source: None,
            crops: Vec::new(),
            overlay_bytes: Vec::new(),
            retained: None,
            injections: Vec::new(),
            self_live: false,
            format: shape.format,
            levels: shape.levels,
            generate_mips: verdict.generate,
            upload_copies: shifted.copies,
            zero_base: false,
            layers: shape.layers,
            cube: shape.cube,
            unit: 0,
            dummy: false,
            depth: None,
            resident: Some(resident),
            serving_stage: 0,
            proof: None,
            serving_builds: false,
            direct_convert: None,
        })
    }

    /// One retained serving's staged texels judged whole
    /// for this scene: the first binding of a serving
    /// stages its texels whole under a fresh stage, and
    /// a later binding the staged shape and texel source
    /// prove the same plans empty beside that stage,
    /// materialising and staging nothing, where every
    /// draw staged the same zero base, guest levels or
    /// clear texels whole and the ring filled with copies
    /// of one serving until its cap refused the chain.
    /// The plan stands as its skeleton here - texels
    /// empty, upload copies whole - and the texels build
    /// only on the staging miss, judged whole before the
    /// ring places them, so a deduped binding forces no
    /// decode and a refused miss stages nothing.
    fn stage_serving(
        &mut self,
        mut plan: GuestTexturePlan,
        proof: ServingProof,
        staged_len: usize,
        texels: impl FnOnce() -> Result<Vec<u8>, GuestError>,
    ) -> Result<GuestTexturePlan, GuestError> {
        debug_assert!(plan.texels.is_empty() && plan.serving_stage == 0);
        plan.proof = Some(proof);
        let mix = plan.serving_mix();
        if let Some(staged) = self
            .staged_servings
            .iter()
            .find(|staged| staged.mix == mix && staged.plan.same_serving(&plan))
        {
            plan.serving_stage = staged.plan.serving_stage;
            self.recorder
                .return_plan_copy_shell(std::mem::take(&mut plan.upload_copies));
            self.serving_staged_dedup += 1;
            return Ok(plan);
        }
        let texels = texels()?;
        debug_assert_eq!(texels.len(), staged_len, "serving staged whole");
        self.staging
            .place(staged_len, 4)
            .map_err(|refusal| GuestError::Refused {
                reason: refusal.reason,
                detail: format!("staging detail {}", refusal.detail),
            })?;
        plan.serving_builds = true;
        plan.serving_stage = self.serving_stage_next;
        self.serving_stage_next += 1;
        self.serving_staged += staged_len as u64;
        // The staged skeleton stands in pooled shells
        // whole beside the plan, its proof-spelled
        // texels dropped, where the clone allocated
        // every list afresh a scene.
        let skeleton = self.recorder.clone_serving_plan(&plan);
        self.staged_servings.push(StagedServing { mix, plan: skeleton });
        plan.texels = texels;
        Ok(plan)
    }

    /// One serving plan judged in an earlier scene,
    /// staged again beside this scene's first binding
    /// whole: its skeleton stands as the judgement
    /// spelled it, the guest levels' copies priced
    /// from its shape and format as they stood then,
    /// and this binding's own level texels stage
    /// beside them, proven the same decode the memo
    /// judged. A shape proof stages nothing, its
    /// zero base clearing on the GPU at record.
    fn restage_serving(
        &mut self,
        mut plan: GuestTexturePlan,
        bound: &vitars_platform::gpu::GxpTex,
    ) -> Result<GuestTexturePlan, GuestError> {
        debug_assert!(plan.texels.is_empty() && plan.serving_stage != 0);
        plan.serving_stage = 0;
        plan.serving_builds = false;
        let (proof, staged_len) = match &plan.proof {
            Some(ServingProof::Shape) => (ServingProof::Shape, 0),
            Some(ServingProof::Levels { levels, bytes, .. }) => {
                let (levels, bytes) = (*levels, *bytes);
                let Some(mips) = bound.tex.guest_mips.as_ref() else {
                    return Err(unsupported("guest mip chain stands without its texels"));
                };
                let mut at = 0usize;
                for level in 1..plan.levels {
                    let (width, height) =
                        ((plan.width >> level).max(1), (plan.height >> level).max(1));
                    plan.upload_copies.push(super::texture::Copy {
                        offset: at as u64,
                        width,
                        height,
                        level,
                        layer: 0,
                    });
                    at += width as usize * height as usize * plan.format.staging_bytes();
                }
                (
                    ServingProof::Levels {
                        texels: mips.texels.clone(),
                        levels,
                        bytes,
                    },
                    at.min(bytes),
                )
            }
            _ => return Err(unsupported("serving plan stands without its proof")),
        };
        // The level texels build only on the staging
        // miss, as a fresh judgement built them: a
        // binding this scene already staged dedups
        // beside that stage and copies nothing.
        let mips = bound.tex.guest_mips.clone();
        self.stage_serving(plan, proof, staged_len, move || {
            if staged_len == 0 {
                return Ok(Vec::new());
            }
            let Some(mips) = mips.as_ref() else {
                return Err(unsupported("guest mip chain stands without its texels"));
            };
            if mips.texels.len() != mips.bytes {
                return Err(GuestError::Refused {
                    reason: IneligibleReason::Texture,
                    detail: format!(
                        "guest mip texels {} of {}",
                        mips.texels.len(),
                        mips.bytes
                    ),
                });
            }
            Ok(mips.texels[..staged_len.min(mips.texels.len())].to_vec())
        })
    }

    /// The window one descriptor names in the scene's
    /// own target whole, beside whether a mip-chained
    /// byte descriptor names that window in the
    /// spelling no window serves. A gamma spelling
    /// reads the copied or decoded texels through the
    /// sRGB spelling, and a wide float spelling
    /// decodes the attachment words whole into the
    /// float image, on either seam its descriptor
    /// carries. A non-plain target's window stands in
    /// its own guest texel width whole: the
    /// descriptor's texels are the target's, its rows
    /// walk the target's guest pitch, and the
    /// rectangle stands inside the stored extent, the
    /// same exact spelling the plain window takes at
    /// four bytes. A descriptor at another width over
    /// the target names no window; a raw target
    /// converts no window.
    fn own_window_rect(
        tex: &vitars_platform::gpu::GxmTexture,
        cube_sampler: bool,
        ranges: WindowRanges,
    ) -> (Option<(u32, u32)>, bool) {
        let own = ranges.own;
        let spelling = retained_spelling(tex.base_format, tex.swizzle);
        let wide_convert = matches!(
            spelling,
            Some(RetainedSpelling::Convert { base_format, .. }) if convert_is_wide(base_format)
        );
        let desc_bpp = descriptor_bytes(tex.base_format).unwrap_or(4);
        let own_guest_bpp = guest_bytes_per_pixel(own.format).unwrap_or(4);
        let self_shape = !ranges.depth_only
            && desc_bpp == own_guest_bpp
            && (tex.texel == TexelSeam::Rgba8
                || (wide_convert && tex.texel == TexelSeam::Rgba16Float))
            && spelling.is_some()
            && tex.compressed.is_none()
            && tex.raw_identity_layout()
            && tex.planar_yuv.is_none()
            && self_window_may_convert(
                crate::renderer::knobs::self_window_sampling(),
                ranges.samples,
                cube_sampler,
                ranges.colour_kind,
            );
        let rect_of = |addr: u32, width: u32, height: u32, row_bytes: u32| {
            if own.format == 0 {
                return self_window_rect(addr, width, height, row_bytes, &own);
            }
            // The descriptor's rows walk the target's
            // pitch at the seam's texel width: a wide
            // spelling's rows stand four bytes a texel
            // in guest space however wide its texels
            // decode, as the proven window prices them.
            let pitch = u64::from(own.pitch_px()) * own_guest_bpp as u64;
            let seam_pitch = u64::from(own.pitch_px()) * desc_bpp.min(4) as u64;
            if width == 0 || height == 0 || u64::from(row_bytes) != seam_pitch {
                return None;
            }
            let offset = u64::from(addr.checked_sub(own.addr)?);
            if !offset.is_multiple_of(own_guest_bpp as u64) {
                return None;
            }
            let x = (offset % pitch) / own_guest_bpp as u64;
            let y = offset / pitch;
            if x + u64::from(width) > u64::from(own.width)
                || y + u64::from(height) > u64::from(own.height)
            {
                return None;
            }
            Some((x as u32, y as u32))
        };
        let rect = if self_shape && (tex.levels == 1 || tex.texel != TexelSeam::Rgba8) {
            rect_of(tex.data_addr, tex.width, tex.height, tex.row_bytes)
        } else {
            None
        };
        let mip_refusal = self_shape
            && tex.levels > 1
            && tex.texel == TexelSeam::Rgba8
            && rect_of(tex.data_addr, tex.width, tex.height, tex.row_bytes).is_some();
        (rect, mip_refusal)
    }

    /// The own-window state one binding judges in,
    /// where its descriptor names a window of the
    /// scene's target whole.
    fn self_window_state(
        bound: &vitars_platform::gpu::GxpTex,
        cube_sampler: bool,
        ranges: WindowRanges,
        self_read: &SelfRead<'_>,
    ) -> Option<SelfWindowState> {
        let tex = &bound.tex;
        let (rect, _) = Self::own_window_rect(tex, cube_sampler, ranges);
        let rect = rect?;
        let under_reader = rect_covers_window(
            self_read.reader,
            rect.0,
            rect.1,
            tex.width,
            tex.height,
        ) && crate::renderer::knobs::self_window_scene_start();
        let answer = if under_reader {
            SelfWindowAnswer::UnderReader
        } else if self_read
            .written
            .iter()
            .any(|written| rect_covers_window(*written, rect.0, rect.1, tex.width, tex.height))
        {
            SelfWindowAnswer::Live
        } else {
            SelfWindowAnswer::Unwritten
        };
        Some(SelfWindowState {
            rect,
            width: tex.width,
            height: tex.height,
            answer,
            written_len: self_read.written.len(),
        })
    }

    /// Whether one memo's own-window state still
    /// stands for this binding whole, beside the
    /// written count an unwritten window re-proved
    /// itself to. Under the reader the scene start
    /// answers whatever stands written; beside it a
    /// live window stays live as the written list
    /// grows, and an unwritten window stands only
    /// where no rectangle drawn since meets it.
    fn self_window_stands(
        state: &SelfWindowState,
        self_read: &SelfRead<'_>,
    ) -> Option<usize> {
        let under_reader = rect_covers_window(
            self_read.reader,
            state.rect.0,
            state.rect.1,
            state.width,
            state.height,
        ) && crate::renderer::knobs::self_window_scene_start();
        if under_reader {
            return (state.answer == SelfWindowAnswer::UnderReader)
                .then_some(state.written_len);
        }
        match state.answer {
            SelfWindowAnswer::UnderReader => None,
            SelfWindowAnswer::Live => Some(state.written_len),
            SelfWindowAnswer::Unwritten => {
                let since = state.written_len.min(self_read.written.len());
                self_read.written[since..]
                    .iter()
                    .all(|written| {
                        !rect_covers_window(
                            *written,
                            state.rect.0,
                            state.rect.1,
                            state.width,
                            state.height,
                        )
                    })
                    .then_some(self_read.written.len())
            }
        }
    }

    /// One bound texture judged whole for either stage:
    /// descriptor and sampler from the `texture`
    /// judgement, staging placed in the ring the slot
    /// rewinds. Beside the plan, whether a later draw
    /// this scene may replay it whole: only where it
    /// stages no texels, stages a resident upload
    /// the first binding answers for every later one,
    /// or stages a serving its deduped form answers
    /// for. A window of the scene's own target
    /// replays beside its standing state alone, as
    /// the memo spells it, never across a writer
    /// moving its answer.
    fn plan_texture(
        &mut self,
        bound: &vitars_platform::gpu::GxpTex,
        cube_sampler: bool,
        ranges: WindowRanges,
        in_chain: bool,
        self_read: &SelfRead<'_>,
    ) -> Result<(GuestTexturePlan, bool), GuestError> {
        let own = ranges.own;
        let tex = &bound.tex;
        // Every seam whole as an upload: gamma byte
        // texels through the sRGB spelling, a declared
        // mip chain guest-authored or generated, and
        // the float seams in their exact formats, the
        // half seam also where a float descriptor names
        // a retained depth plane exact or stands at a
        // colour base below. A descriptor no spelling
        // here serves still refuses under Texture where
        // an earlier pass in the chain claimed the bytes
        // it names - a plane it wrote, stored or not, or
        // standing colour its tight rows touch - as the
        // proven chain refuses it; a plane only an
        // earlier chain stored claims nothing inexact,
        // so a captured upload over it stands whole.
        let float_plane =
            tex.texel == TexelSeam::Rgba16Float && matches!(tex.base_format, 0x12 | 0x13);
        let desc_bpp = descriptor_bytes(tex.base_format).unwrap_or(4);
        let tight_row = u64::from(tex.width).saturating_mul(desc_bpp as u64);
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
        // The guest bytes the descriptor names whole,
        // priced as the proven claim prices them: a
        // cube's later faces, their pitch padding and
        // its chain's tail claim beside the first face,
        // a compressed descriptor prices its blocks
        // rather than its decoded rows, and one flat
        // face replicated over a cube names one face
        // alone.
        let priced_span = guest_span(&descriptor);
        let chain_plane_claim = in_chain
            && self
                .recorder
                .guest_chain_plane_claim(tex.data_addr, priced_span);
        // A retained surface claiming the unwritten
        // bytes whole, whatever chain wrote it: where
        // no substitution serves the descriptor, the
        // single-scene entry above all, uploading the
        // snapshot would bind stale guest bytes over
        // pixels only the GPU holds.
        let retained_claim = tex.guest_bytes_unwritten
            && self
                .recorder
                .guest_retained_overlaps(tex.data_addr, priced_span);
        // A colour surface a depth store superseded in
        // this chain claims the descriptor where no
        // standing surface answers it, priced whole.
        let superseded_claim = in_chain
            && self
                .recorder
                .guest_chain_superseded_claim(tex.data_addr, priced_span);
        let plane_spelling = depth_spelling(tex.base_format, tex.swizzle);
        let sample_descriptor = SampleDescriptor {
            addr: tex.data_addr,
            width: tex.width,
            height: tex.height,
            faces: tex.faces,
            compressed: tex.compressed.is_some(),
            planar_yuv: tex.planar_yuv.is_some(),
            raw_identity: tex.raw_identity_layout(),
            supported: true,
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
        let standing = if in_chain && tex.width > 0 && tex.height > 0 {
            self.recorder.guest_colour_meeting(
                1,
                u64::from(tex.data_addr)
                    .saturating_add(priced_span)
                    .saturating_sub(1),
                tex.guest_bytes_unwritten,
            )
        } else {
            Vec::new()
        };
        let tight_touch = tex.height as usize <= MAX_INTERVALS
            && standing
                .iter()
                .any(|key| surface_tight_intersects_descriptor(&sample_descriptor, key));
        // A standing surface meeting the priced span
        // whole, pitch padding included: the claim a
        // cube refuses on, where no spelling serves six
        // faces from a retained picture.
        let priced_touch = standing
            .iter()
            .any(|key| ranges_meet(key.addr, key.bytes(), tex.data_addr, priced_span));
        let at_colour_base = standing.iter().any(|key| key.addr == tex.data_addr);
        // The mip knobs the scene read once whole:
        // the guest's own levels selected and generated
        // chains on, each with its diagnostic arm back
        // to the older spelling.
        let knobs = ranges.mip_knobs;
        let mut shape = judge_descriptor(
            &descriptor,
            cube_sampler,
            self.recorder.texture_limits(),
            Claims::default(),
            knobs,
        )
        .map_err(|refusal| GuestError::Refused {
            reason: refusal.reason,
            detail: format!("texture detail {}", refusal.detail),
        })?;
        // The decoded length is judged on the upload
        // miss path alone, where the bytes are read
        // whole: reading it here would force every
        // lazy decode in front of a resident hit and
        // every retained serving, whose captured texels
        // are stale and never paint, as the proven
        // planner judges it.
        // The chain and the RG32F respelling judged
        // against this device whole, before any serving
        // below names its levels: a float chain the
        // device cannot generate or hold keeps one
        // level, as the proven planner downgrades it.
        let verdict = judge_mips(
            &descriptor,
            &mut shape,
            knobs,
            |format| self.recorder.upload_format_features(format),
            |shape, generate| {
                self.recorder.upload_image_fits(
                    shape.format,
                    tex.width,
                    tex.height,
                    shape.levels,
                    owned_image_use(false, shape.levels, false, generate),
                    shape.layers,
                    shape.cube,
                )
            },
        );
        let anisotropy = ranges.anisotropy;
        // Whether the descriptor's span names the own
        // target at all, priced as the proven own-surface
        // judgement prices it: the guest span whole,
        // blocks, chain tail and padding included,
        // against the target's bytes.
        let own_overlap = u64::from(tex.data_addr)
            < u64::from(ranges.colour.0).saturating_add(ranges.colour.1)
            && u64::from(ranges.colour.0) < u64::from(tex.data_addr).saturating_add(priced_span);
        // Whether the plan standing below may replay
        // for a later draw this scene whole, beside
        // every return it takes. A staged serving
        // replays in its deduped form whole: the
        // ranges, store and device it judged against
        // stand fixed across the scene's draws. A
        // window of the scene's own target, live
        // included, replays beside the state its memo
        // names alone, so a writer moving its answer
        // between draws judges it fresh whole.
        let judged = |plan: GuestTexturePlan| {
            let replayable = plan.texels.is_empty()
                || plan.resident.is_some()
                || plan.serving_stage != 0;
            (plan, replayable)
        };
        // A cube uploads whole: six captured faces, one
        // flat face replicated over them, or face 0 of a
        // cube on a plain sampler, gamma, mip chain and
        // float seam spelled by the same upload judgement
        // as a flat texture. No retained, plane or
        // self-window spelling serves six faces, so a
        // cube naming bytes an earlier pass in its chain
        // claimed anywhere in its priced span - a later
        // face, pitch padding, the chain's tail, a
        // surface a depth store superseded, or a
        // retained surface in a single scene - or its
        // own pass's target, refuses whole under
        // Texture, as the proven chain refuses it; a
        // cube naming no claimed bytes uploads its
        // captured texels in a chain beside earlier
        // passes alike.
        if shape.cube || tex.faces == 6 {
            if chain_plane_claim
                || priced_touch
                || superseded_claim
                || (!in_chain && retained_claim)
                || own_overlap
            {
                return Err(plane_refusal(
                    IneligibleReason::Texture,
                    "cube texture samples a retained plane, surface or its own target",
                ));
            }
            return self
                .upload_plan(tex, &descriptor, &shape, verdict, anisotropy)
                .map(&judged);
        }
        // A window of this pass's own target, judged
        // before any earlier answer: an exact translated
        // rectangle at the target's own pitch in a
        // four-byte spelling, single-sample, converts
        // the attachment where the pass wrote the window
        // or reads it under its own pixels - live in the
        // split before the reader, or as the pass found
        // it under the reader - and an earlier surface's
        // answer stands where it did neither, the
        // attachment as found answering where nothing
        // earlier spells it whole. A shape no window
        // spells - a differing pitch, another texel
        // width, a multisampled target, a rectangle
        // crossing the target's edge - refuses whole
        // named below where it names the own target at
        // all, as the proven chain refuses it.
        let spelling = retained_spelling(tex.base_format, tex.swizzle);
        let raw_width = match spelling {
            Some(RetainedSpelling::Convert { .. }) => u32::try_from(tight_row.div_ceil(4))
                .unwrap_or(u32::MAX)
                .max(1),
            _ => tex.width,
        };
        // A gamma spelling reads the copied or decoded
        // texels through the sRGB spelling, and a wide
        // float spelling decodes the attachment words
        // whole into the float image, on either seam
        // its descriptor carries. A mip-chained byte
        // descriptor is no self window: its attachment
        // window generates no chain, so it meets the
        // own-surface refusal below whole under
        // Texture where no earlier answer stands, as
        // the proven chain refuses it; a float seam's
        // declared chain stands at the one level the
        // window converts, as there.
        let wide_convert = matches!(
            spelling,
            Some(RetainedSpelling::Convert { base_format, .. }) if convert_is_wide(base_format)
        );
        let (self_rect, self_mip_refusal) =
            Self::own_window_rect(tex, cube_sampler, ranges);
        let self_written = self_rect.is_some_and(|(x, y)| {
            self_read
                .written
                .iter()
                .any(|rect| rect_covers_window(*rect, x, y, tex.width, tex.height))
        });
        let self_under = self_rect.is_some_and(|(x, y)| {
            rect_covers_window(self_read.reader, x, y, tex.width, tex.height)
        });
        let scene_start = crate::renderer::knobs::self_window_scene_start();
        if let Some(rect) = self_rect
            && self_window_wins(self_written, self_under, scene_start)
        {
            let SelfDecision::Convert(source) =
                classify_self_window(self_written, self_under, true, scene_start)
            else {
                unreachable!("a winning window converts");
            };
            return self
                .self_window_plan(tex, &descriptor, &shape, spelling, rect, source, ranges)
                .map(&judged);
        }
        // A descriptor naming a retained depth or
        // stencil plane exact - plane address, raster
        // extent or stored sample grid, pitch at or past
        // the tight row - converts that plane whole in
        // the prerender half, float for a depth lane and
        // the byte for a stencil byte, the stale captured
        // texels never painting. A surface this chain
        // wrote answers whatever guest memory holds; one
        // only an earlier chain stored needs the
        // unwritten witness, and without it the captured
        // bytes stand as a recycled allocation's own.
        // Writing colour over the plane sampled, or
        // naming the scene's other plane, refuses whole
        // named: which surface the binding means stops
        // being provable there. A window into a plane
        // an earlier pass in the chain wrote, an extent
        // it does not stand at, or a selector no plane
        // spelling routes meets the plane claim below
        // whole, as the proven chain refuses it; a
        // plane only an earlier chain stored claims
        // nothing inexact, and the captured bytes stand
        // where no retained colour claim answers.
        let mut recycled_plane = false;
        if in_chain
            && !tex.gamma
            && tex.width > 0
            && tex.height > 0
            && tex.compressed.is_none()
            && tex.raw.is_none()
            && tex.planar_yuv.is_none()
            && let Some(spelling) = depth_spelling(tex.base_format, tex.swizzle)
            && spelling
                .tight_row_bytes(tex.width)
                .is_some_and(|tight| tex.row_bytes >= tight)
            && let Some((key, sample_only, written, sampleable, has_stencil)) = self
                .recorder
                .guest_depth_sample(tex.data_addr, tex.width, tex.height, spelling.stencil_plane)
        {
            if written || tex.guest_bytes_unwritten {
                let texture_bytes = u64::from(tex.row_bytes).saturating_mul(u64::from(tex.height));
                let other_plane = ranges.depth[usize::from(!spelling.stencil_plane)].0;
                let colour_overlaps = u64::from(tex.data_addr)
                    < u64::from(ranges.colour.0).saturating_add(ranges.colour.1)
                    && u64::from(ranges.colour.0)
                        < u64::from(tex.data_addr).saturating_add(texture_bytes);
                if colour_overlaps || (other_plane != 0 && tex.data_addr == other_plane) {
                    return Err(plane_refusal(
                        IneligibleReason::Texture,
                        "texture samples a retained depth plane over colour or the other plane",
                    ));
                }
                if !sampleable {
                    return Err(GuestError::Refused {
                        reason: IneligibleReason::DepthLoad,
                        detail: format!(
                            "depth sample at {:#x} cannot sample per-sample at {} samples",
                            tex.data_addr, key.samples
                        ),
                    });
                }
                if spelling.needs_stencil() && !has_stencil {
                    return Err(GuestError::Refused {
                        reason: IneligibleReason::StencilState,
                        detail: format!(
                            "depth sample at {:#x} names a stencil plane the surface does not carry",
                            tex.data_addr
                        ),
                    });
                }
                let linear = tex.min_filter_linear || tex.mag_filter_linear;
                let Some((format_word, linear_supported)) = self
                    .recorder
                    .depth_convert_format(spelling, linear)
                else {
                    return Err(GuestError::Refused {
                        reason: IneligibleReason::Texture,
                        detail: format!(
                            "depth convert format none at {:#x} linear {linear}",
                            tex.data_addr
                        ),
                    });
                };
                // A float or unorm depth lane binds the
                // retained depth aspect direct where the
                // surface stands single-sample at the raster
                // extent, this scene attaches neither
                // plane of it - a conversion snapshots a
                // surface the scene also loads or stores,
                // a direct bind would read it live under
                // its own attachment layout - and the
                // depth format filters as the descriptor
                // asks, anisotropy standing at one. The
                // quantised and stencil spellings keep
                // converting whole.
                let expand = key.samples > 1
                    && (tex.width != key.width || tex.height != key.height);
                let depth_filter = self.recorder.depth_filter_linear(key.format_word);
                let direct = matches!(spelling.base_format, 0x09 | 0x12 | 0x13)
                    && shape.levels == 1
                    && key.samples == 1
                    && !expand
                    && anisotropy <= 1
                    && (!linear || depth_filter)
                    && ranges.depth.iter().all(|&(addr, _)| addr != tex.data_addr);
                if matches!(spelling.base_format, 0x09 | 0x12 | 0x13)
                    && !direct
                    && shape.levels == 1
                {
                    self.depth_direct_miss += 1;
                }
                // A mip descriptor over the exact plane
                // converts the base level whole and
                // generates below it where the converted
                // format blits down; where it cannot, the
                // chain keeps the one converted level
                // rather than refusing a scene the
                // single-level descriptor draws.
                let levels = if shape.levels > 1
                    && self.recorder.depth_convert_generates_mips(format_word)
                {
                    shape.levels
                } else {
                    1
                };
                if !direct {
                    // The shape names the plane's format
                    // and why no direct bind answered it
                    // whole: a spelling no view binds 1,
                    // levels 2, multisample 4, expansion
                    // 8, anisotropy 16, linear filtering
                    // the plane cannot spell 32, and this
                    // scene attaching the plane 64.
                    let direct_mask = if matches!(spelling.base_format, 0x09 | 0x12 | 0x13) {
                        0
                    } else {
                        1
                    } | if shape.levels != 1 { 2 } else { 0 }
                        | if key.samples != 1 { 4 } else { 0 }
                        | if expand { 8 } else { 0 }
                        | if anisotropy > 1 { 16 } else { 0 }
                        | if linear && !depth_filter { 32 } else { 0 }
                        | if ranges.depth.iter().any(|&(addr, _)| addr == tex.data_addr) {
                            64
                        } else {
                            0
                        };
                    record_shape(
                        &mut self.depth_shapes,
                        format!(
                            "{:#04x}:{}x{}:s{}:e{}:l{}:f{}:x{}",
                            spelling.base_format,
                            tex.width,
                            tex.height,
                            key.samples,
                            u8::from(expand),
                            u8::from(linear),
                            key.format_word,
                            direct_mask
                        ),
                    );
                }
                return Ok(judged(GuestTexturePlan {
                    width: tex.width,
                    height: tex.height,
                    texels: Vec::new(),
                    sampler: judge_sampler(
                        &descriptor,
                        levels,
                        if direct { depth_filter } else { linear_supported },
                        anisotropy,
                        self.recorder.sampler_mirror_clamp_to_edge(),
                    ),
                    source: None,
                    crops: Vec::new(),
                    overlay_bytes: Vec::new(),
                    retained: None,
                    injections: Vec::new(),
                    self_live: false,
                    format: UploadFormat::Rgba8Unorm,
                    levels,
                    generate_mips: levels > 1,
                    upload_copies: Vec::new(),
                    zero_base: false,
                    layers: 1,
                    cube: false,
                    unit: 0,
                    dummy: false,
                    depth: Some(GuestDepthSample {
                        key,
                        sample_only,
                        spelling,
                        expand,
                        format_word,
                        direct,
                    }),
                    resident: None,
                    serving_stage: 0,
                    proof: None,
                    serving_builds: false,
                    direct_convert: None,
                }));
            }
            recycled_plane = true;
        }
        // A single scene serves no substitution: an
        // unwritten descriptor a retained surface
        // claims whole refuses under Texture, as the
        // proven scene entry refuses it, where no
        // self window spells the descriptor instead.
        // A written descriptor is a recycled
        // allocation's own bytes and uploads whole.
        if !in_chain && retained_claim && self_rect.is_none() {
            return Err(plane_refusal(
                IneligibleReason::Texture,
                "unwritten texture samples a retained surface in a single scene",
            ));
        }
        if float_plane && !at_colour_base && self_rect.is_none() {
            // The float lane decodes reconstructed
            // colour bytes only at the base it names;
            // away from it touching standing colour, or
            // meeting a plane this chain wrote, it
            // refuses whole named, and with no claim
            // standing - a plane only an earlier chain
            // committed included - the captured float
            // texels upload whole.
            if chain_plane_claim || tight_touch {
                return Err(plane_refusal(
                    IneligibleReason::Texture,
                    "texture samples a retained depth plane away from a colour base",
                ));
            }
            if self_rect.is_none() && own_overlap {
                return Err(unsupported("texture samples the scene's own target"));
            }
            return self
                .upload_plan(tex, &descriptor, &shape, verdict, anisotropy)
                .map(&judged);
        }
        if plane_spelling.is_some() && !at_colour_base && tight_touch {
            // A plane-shaped descriptor is a colour
            // sample only at a standing colour base;
            // away from it, its tight rows reading
            // standing colour refuse whole whatever
            // wrote last and whether a plane still
            // stands in the store.
            return Err(plane_refusal(
                IneligibleReason::Texture,
                "texture samples a retained depth plane away from a colour base",
            ));
        }
        // The own-target refusal stands below: only the
        // exact window, gamma and mip-chained included,
        // answers from a surface an earlier pass wrote
        // where this pass writes the same address; a
        // descriptor naming the own target at no window
        // spelling refuses whole however whole the
        // earlier answer under it stands.
        // In a chain, a texture naming an earlier
        // retained colour surface exact - address, extent
        // and pitch the surface's own, in a spelling a
        // view decodes whole - samples that
        // surface's image, and one naming a window over
        // retained surfaces at their row pitch copies the
        // overlay of their rectangles out of them in
        // record order, the later surface overwriting the
        // earlier where they overlap, as it overwrote the
        // guest bytes; either way the stale captured bytes
        // behind it never paint. One crossing from that
        // colour into an earlier depth or stencil plane
        // injects the plane bytes it crosses over the
        // reconstruction, where the plane wrote last, at
        // the surface's own texel width. One meeting a
        // retained surface any other way, a plane byte no
        // mixed plan spells, or this scene's own target,
        // reads pixels no upload spells and refuses whole
        // named rather than guessing: a differing pitch
        // whose rows stand whole inside the surfaces
        // copies its
        // row segments out of them, and a descriptor
        // anchored within the alias slack past a surface's
        // base reads transparent zero where its rows
        // stand in a surface's pitch padding or the one
        // guest row past its end, the proven overlay's
        // zero grace, under whatever tight rows the
        // copies paint over it. The guest span a
        // pitched window
        // names runs past its tight texels, so the meeting
        // judgement prices the span, not the tight count.
        let span = if tex.height == 0 {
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
        let meeting = if in_chain {
            self.recorder
                .guest_colour_meeting(tex.data_addr, span, tex.guest_bytes_unwritten)
        } else {
            // A single scene uploads its captured bytes
            // whole, as the proven scene entry does;
            // substitution is the chain's judgement.
            Vec::new()
        };
        // The seam the descriptor decoded onto must
        // spell its base format over a retained
        // surface: the half lanes on the half seam,
        // the float pair on its own seam at selector
        // zero, a wide spelling on either seam it
        // carries, and every other spelling on the
        // byte seam, as the proven chain judges it
        // before any reconstruction stands.
        let seam_supported = match tex.base_format {
            0x1b => tex.texel == TexelSeam::Rgba16Float,
            0x1e => tex.texel == TexelSeam::Rg32Float && (tex.swizzle >> 12) & 0x7 == 0,
            base if vitars_platform::gpu::wide_base_format(base) => {
                matches!(tex.texel, TexelSeam::Rgba8 | TexelSeam::Rgba16Float)
            }
            _ => tex.texel == TexelSeam::Rgba8,
        };
        if !meeting.is_empty() && spelling.is_some() && !seam_supported {
            return Err(plane_refusal(
                IneligibleReason::Texture,
                "texture seam does not spell its base format over a retained surface",
            ));
        }
        // A descriptor at the surface's own texel width
        // reads the retained bytes whole: the four-byte
        // spellings bind or copy the texels with their
        // selector routing the view's components, the
        // wide spellings a view format decodes whole
        // bind through that view, and the packed
        // spellings copy the reconstruction and decode
        // it per texel, an exact surface included,
        // since no view binds packed lanes. A wider
        // descriptor texel reconstructs from the
        // surface's guest bytes whole below.
        let routed = matches!(spelling, Some(RetainedSpelling::Routed(_)));
        // A conversion binds direct only where a view
        // format decodes its lanes whole on this device
        // and filters as the descriptor asks; where the
        // view cannot sample, or cannot filter a linear
        // ask the conversion's own image would have
        // filtered whole, the exact surface keeps the
        // conversion fallback below, never a refusal or
        // a silently nearest sample for the view alone.
        let direct = routed
            || matches!(
                spelling,
                Some(RetainedSpelling::Convert { base_format, .. })
                    if self
                        .recorder
                        .direct_filter_linear(base_format)
                        .is_some_and(|linear| {
                            linear || !(tex.min_filter_linear || tex.mag_filter_linear)
                        })
            );
        // An exact surface binds in place only at one
        // level, through the sRGB view where gamma
        // stands: address and extent the surface's own
        // and the descriptor's pitch the surface's
        // guest pitch whole, so every descriptor texel
        // names the surface texel at its own place
        // however wide the stride pads past the width,
        // the retained image standing at the width
        // alone, in a spelling whose lanes are the
        // attachment's own - routed bytes, the own
        // spelling of a plain, packed-float or raw64
        // surface, or a reinterpretation a view decodes
        // whole. A mip descriptor copies the overlay
        // out under the guest's own levels where it
        // authored them and generates its chain from
        // the reconstruction where it did not, exact
        // surface and window alike: binding in place
        // stands at one level alone, and the copy is
        // the price of the levels the guest declared.
        // The latest exact surface stands: an earlier
        // neighbour under its tight rows was overwritten
        // there whole, and a later neighbour touching
        // them keeps the overlay answer below.
        let exact = meeting.iter().rev().copied().find(|key| {
            direct
                && shape.levels == 1
                && direct_exact(
                    *key,
                    tex.data_addr,
                    tex.width,
                    tex.height,
                    tex.row_bytes,
                    tex.gamma,
                    spelling,
                )
        });
        // The mixed judgement, where an earlier plane's
        // bytes stand in the descriptor's tight rows: the
        // writers in the order they wrote last, colour
        // and plane together, spell which bytes the plane
        // wrote last and the reconstruction injects. A
        // plane byte no plan spells - a writer with no
        // established guest form, past the injection cap,
        // a byte nothing covers - refuses whole named
        // before any colour answer, which alone would
        // ignore the byte the plane replaced. A
        // plane-shaped descriptor away from every colour
        // base is the retained plane's to answer exact,
        // never a mixed colour sample, and crosses
        // refusing the same way where colour stands under
        // it. The judgement prices only where a standing
        // plane's ranges meet the descriptor at all.
        let overlay_descriptor = SampleDescriptor {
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
            colour_anchored: superseded_claim || at_colour_base,
        };
        let mut injections: Vec<GuestPlaneInjection> = Vec::new();
        // The mixed judgement proved every tight byte's
        // latest writer, empty injections included: a
        // plane colour overwrote, or one standing only
        // in its own stride padding, injects nothing
        // and refuses nothing below.
        let mut mixed_proved = false;
        // The mixed plan stands short of exact cover
        // over uniform guest bytes: the short bytes
        // answer zero over the base below, and no exact
        // bind or direct gather may paint over them.
        let mut mixed_zero_completion = false;
        // The latest-writer colour segments a blocked
        // writer spelled, standing as the byte overlay
        // whole where they stand.
        let mut mixed_colour_groups: Option<Vec<GuestSeedBytes>> = None;
        let mut pricing = PlanListPricing::default();
        if in_chain
            && spelling.is_some()
            && !recycled_plane
            && tex.width > 0
            && tex.height > 0
            && self
                .recorder
                .guest_range_meets_plane_ranges(tex.data_addr, span)
        {
            let (standing, writers) =
                self.recorder
                    .guest_byte_writers(tex.data_addr, span, tex.guest_bytes_unwritten);
            if plane_intersects(&overlay_descriptor, span, &writers) {
                let plane_shaped = depth_spelling(tex.base_format, tex.swizzle).is_some();
                let at_colour_base = standing.iter().any(|key| key.addr == tex.data_addr);
                if plane_shaped && !at_colour_base {
                    return Err(plane_refusal(
                        IneligibleReason::Texture,
                        "texture samples a retained depth plane away from a colour base",
                    ));
                }
                let mut mixed_pricing = PlanListPricing::default();
                let mut row_cover_pricing = PlanListPricing::default();
                let mut mixed_scratch = std::mem::take(&mut self.mixed_scratch);
                let mut row_cover_scratch = self.recorder.take_row_cover_scratch();
                let mixed = mixed_overlay_plan_scratch(
                    &overlay_descriptor,
                    &standing,
                    &writers,
                    &mut mixed_scratch,
                    &mut mixed_pricing,
                    &mut row_cover_scratch,
                    &mut row_cover_pricing,
                );
                self.recorder.return_row_cover_scratch(row_cover_scratch);
                self.recorder.note_row_cover_pricing(
                    row_cover_pricing.allocs,
                    row_cover_pricing.bytes,
                    row_cover_pricing.reused,
                );
                self.mixed_list_allocs += mixed_pricing.allocs;
                self.mixed_list_bytes += mixed_pricing.bytes;
                self.mixed_list_reused += mixed_pricing.reused;
                mixed_proved = mixed.is_ok();
                let (mut plan, _shape) = match mixed {
                    Ok(done) => done,
                    Err(why) => {
                        self.mixed_scratch = mixed_scratch;
                        return Err(GuestError::Refused {
                            reason: IneligibleReason::Texture,
                            detail: format!(
                                "texture samples a retained depth plane in a crossing no mixed plan spells: {} addr={:#x} {}x{} row={} format={:#04x} writers={} raw={} swizzled={} faces={} unwritten={}",
                                why.as_str(),
                                tex.data_addr,
                                tex.width,
                                tex.height,
                                tex.row_bytes,
                                tex.base_format,
                                writers.len(),
                                u8::from(tex.raw.is_some()),
                                u8::from(
                                    tex.raw.as_ref().is_some_and(|raw| {
                                        raw.src_levels.iter().any(|level| level.swizzled)
                                    })
                                ),
                                tex.faces,
                                u8::from(tex.guest_bytes_unwritten)
                            ),
                        });
                    }
                };
                // The injections and their segments
                // stand in pooled shells whole,
                // reserving their exact counts once
                // where the mixed plan spelled them.
                let injections_stood = if plan.injections.is_empty() {
                    0
                } else {
                    injections = self.recorder.take_plan_injection_shell();
                    let stood = injections.capacity();
                    pricing.reserve(&mut injections, plan.injections.len());
                    stood
                };
                for injection in &plan.injections {
                    let writer = injection.writer;
                    let Some((key, sample_only, sampleable)) = self
                        .recorder
                        .guest_plane_source(writer, tex.guest_bytes_unwritten)
                    else {
                        self.recorder.note_plan_list_pricing(
                            pricing.allocs,
                            pricing.bytes,
                            pricing.reused,
                        );
                        self.mixed_scratch = mixed_scratch;
                        return Err(plane_refusal(
                            IneligibleReason::Texture,
                            "texture samples a retained depth plane with no standing source",
                        ));
                    };
                    let needs_stencil = injection.stencil || writer.guest_format == 0x0126_6000;
                    let has_stencil = DepthFormat::from_word(key.format_word as u32)
                        .is_some_and(|format| format.has_stencil());
                    if !sampleable {
                        self.recorder.note_plan_list_pricing(
                            pricing.allocs,
                            pricing.bytes,
                            pricing.reused,
                        );
                        self.mixed_scratch = mixed_scratch;
                        return Err(plane_refusal(
                            IneligibleReason::DepthLoad,
                            "texture samples a retained depth plane that cannot sample per-sample",
                        ));
                    }
                    if needs_stencil && !has_stencil {
                        self.recorder.note_plan_list_pricing(
                            pricing.allocs,
                            pricing.bytes,
                            pricing.reused,
                        );
                        self.mixed_scratch = mixed_scratch;
                        return Err(plane_refusal(
                            IneligibleReason::StencilState,
                            "texture samples a retained depth plane whose stencil byte no surface carries",
                        ));
                    }
                    // Segment destinations stand in
                    // descriptor tight rows; the patch
                    // scratches reconstructed word rows,
                    // so each start moves to its row's
                    // word offset, its length whole.
                    let desc_tight = usize::try_from(tight_row).unwrap_or(usize::MAX);
                    let raw_row = raw_width as usize * 4;
                    let mut segments = self.recorder.take_plan_segment_shell();
                    let segments_stood = segments.capacity();
                    pricing.reserve(&mut segments, injection.segments.len());
                    for &(dst, src, len) in &injection.segments {
                        if desc_tight == 0 {
                            self.recorder.note_plan_list_pricing(
                                pricing.allocs,
                                pricing.bytes,
                                pricing.reused,
                            );
                            self.mixed_scratch = mixed_scratch;
                            return Err(plane_refusal(
                                IneligibleReason::Texture,
                                "texture samples a retained depth plane in a crossing no mixed plan spells",
                            ));
                        }
                        let moved = (dst / desc_tight)
                            .checked_mul(raw_row)
                            .and_then(|row| row.checked_add(dst % desc_tight));
                        let Some(moved) = moved else {
                            self.recorder.note_plan_list_pricing(
                                pricing.allocs,
                                pricing.bytes,
                                pricing.reused,
                            );
                            self.mixed_scratch = mixed_scratch;
                            return Err(plane_refusal(
                                IneligibleReason::Texture,
                                "texture samples a retained depth plane in a crossing no mixed plan spells",
                            ));
                        };
                        pricing.push(&mut segments, (moved, src, len));
                    }
                    pricing.stood(&segments, segments_stood);
                    pricing.push(
                        &mut injections,
                        GuestPlaneInjection {
                            key,
                            sample_only,
                            stencil: injection.stencil,
                            guest_format: writer.guest_format,
                            writer_width: writer.width,
                            sample_bytes: if injection.stencil {
                                1
                            } else {
                                writer.depth_sample_bytes()
                            },
                            segments,
                        },
                    );
                }
                pricing.stood(&injections, injections_stood);
                mixed_zero_completion = plan.zero_completion;
                if !plan.colour.is_empty() {
                    // The colour segments stand in
                    // pooled shells whole beside the
                    // injections, their destinations
                    // moved to word rows as the
                    // injections' stand.
                    let desc_tight = usize::try_from(tight_row).unwrap_or(usize::MAX);
                    let raw_row = raw_width as usize * 4;
                    let mut groups = self.recorder.take_plan_group_shell();
                    let groups_stood = groups.capacity();
                    pricing.reserve(&mut groups, plan.colour.len());
                    for entry in &plan.colour {
                        let mut segments = self.recorder.take_plan_segment_shell();
                        let segments_stood = segments.capacity();
                        pricing.reserve(&mut segments, entry.segments.len());
                        for &(dst, src, len) in &entry.segments {
                            let moved = (dst / desc_tight.max(1))
                                .checked_mul(raw_row)
                                .and_then(|row| row.checked_add(dst % desc_tight.max(1)));
                            let Some(moved) = moved else {
                                self.recorder.note_plan_list_pricing(
                                    pricing.allocs,
                                    pricing.bytes,
                                    pricing.reused,
                                );
                                self.mixed_scratch = mixed_scratch;
                                return Err(plane_refusal(
                                    IneligibleReason::Texture,
                                    "texture samples a retained depth plane in a crossing no mixed plan spells",
                                ));
                            };
                            pricing.push(&mut segments, (moved, src, len));
                        }
                        pricing.stood(&segments, segments_stood);
                        pricing.push(
                            &mut groups,
                            GuestSeedBytes {
                                key: entry.key,
                                segments,
                            },
                        );
                    }
                    pricing.stood(&groups, groups_stood);
                    mixed_colour_groups = Some(groups);
                }
                mixed_scratch.return_injections(std::mem::take(&mut plan.injections));
                mixed_scratch.return_colour(std::mem::take(&mut plan.colour));
                self.mixed_scratch = mixed_scratch;
            }
        }
        self.recorder
            .note_plan_list_pricing(pricing.allocs, pricing.bytes, pricing.reused);
        // The overlay crops, where every surface whose
        // tight rows touch the descriptor's spells the
        // meeting row segments in the guest byte space,
        // at whatever pitch the descriptor walks it:
        // four-byte texels both sides, texel-aligned
        // addresses. A surface meeting only pitch
        // padding claims no sampled texel and stands
        // aside. Where crops cannot spell the overlay
        // whole - a narrow row or a segment splitting
        // a word, more rectangles than the crop cap -
        // the same overlay stands in guest bytes
        // instead, byte-shifted as guest memory lies;
        // one touching tight rows any other way makes
        // it unspellable whole, never half-copied.
        // The crops and byte groups stand in pooled
        // shells whole beside the injections; a shell
        // the overlay refused returns empty for the
        // next descriptor, its grown capacity standing
        // for the same shape again. Where extraction
        // already spelled this descriptor's overlay
        // over the same meeting set, its standing
        // lists answer whole and planning walks no
        // rows beside them: a binding extraction
        // asked beside others shares the lists into a
        // pooled shell reserving exact once and the
        // judgement stands for the next binding, the
        // last expected binding taking the standing
        // lists whole with no copy beside it, a
        // refused spelling standing `None` whole at
        // every binding alike. A descriptor
        // extraction never judged, judged over
        // another meeting set, or asked in planning
        // past extraction's count spells its own
        // beside it.
        let mut pricing = PlanListPricing::default();
        let exact_alone = exact.is_some_and(|key| key != own && meeting.last() == Some(&key))
            && injections.is_empty()
            && !mixed_zero_completion;
        let shared = if meeting.is_empty()
            || spelling.is_none()
            || exact_alone
            || mixed_colour_groups.is_some()
        {
            None
        } else {
            let desc_bpp = match spelling {
                Some(RetainedSpelling::Convert { .. }) => desc_bpp,
                _ => 4,
            };
            let at = self.bound_overlays.iter().position(|standing| {
                standing.matches(
                    tex.data_addr,
                    tex.width,
                    tex.height,
                    tex.row_bytes,
                    raw_width,
                    desc_bpp,
                    &meeting,
                )
            });
            at.map(|at| {
                self.overlay_shared += 1;
                if self.bound_overlays[at].asks > 1 {
                    self.bound_overlays[at].asks -= 1;
                    // The standing lists share into
                    // pooled shells whole, reserving
                    // their exact counts once and
                    // priced as the plan lists beside
                    // them spell; the judgement stands
                    // for the next binding beside them.
                    let crops = self.bound_overlays[at].crops.as_ref().map(|standing| {
                        let mut shell = self.recorder.take_plan_crop_shell();
                        let stood = shell.capacity();
                        pricing.reserve(&mut shell, standing.len());
                        shell.extend_from_slice(standing);
                        pricing.stood(&shell, stood);
                        shell
                    });
                    let byte_groups =
                        self.bound_overlays[at]
                            .byte_groups
                            .as_ref()
                            .map(|standing| {
                                let mut shell = self.recorder.take_plan_group_shell();
                                let stood = shell.capacity();
                                pricing.reserve(&mut shell, standing.len());
                                for group in standing {
                                    let mut segments = self.recorder.take_plan_segment_shell();
                                    let segments_stood = segments.capacity();
                                    pricing.reserve(&mut segments, group.segments.len());
                                    segments.extend_from_slice(&group.segments);
                                    pricing.stood(&segments, segments_stood);
                                    pricing.push(
                                        &mut shell,
                                        GuestSeedBytes {
                                            key: group.key,
                                            segments,
                                        },
                                    );
                                }
                                pricing.stood(&shell, stood);
                                shell
                            });
                    (crops, byte_groups)
                } else {
                    let standing = self.bound_overlays.swap_remove(at);
                    (standing.crops, standing.byte_groups)
                }
            })
        };
        let (shared_stands, mut shared_crops, mut shared_groups) = match shared {
            Some((crops, byte_groups)) => (true, crops, byte_groups),
            None => (false, None, None),
        };
        let crops = if mixed_colour_groups.is_some()
            || meeting.is_empty()
            || spelling.is_none()
        {
            None
        } else if exact_alone {
            // The exact surface alone: no neighbour
            // stands over it, so no overlay judgement. A
            // plane standing over its rows copies the
            // overlay out instead, never binding the
            // surface whole and stale under the plane,
            // and the scene's own target copies out
            // likewise, never binding the attachment it
            // writes.
            Some(Vec::new())
        } else if shared_stands {
            shared_crops.take()
        } else {
            let mut shell = self.recorder.take_plan_crop_shell();
            if overlay_crops(
                &meeting,
                tex.data_addr,
                raw_width,
                tex.height,
                tex.row_bytes,
                &mut shell,
                &mut pricing,
            ) {
                Some(shell)
            } else {
                self.recorder.return_plan_crop_shell(shell);
                None
            }
        };
        let tight_row_bytes = match spelling {
            Some(RetainedSpelling::Convert { .. }) => tex.width.saturating_mul(desc_bpp as u32),
            _ => tex.width.saturating_mul(4),
        };
        let byte_groups = if mixed_colour_groups.is_some() {
            mixed_colour_groups.take()
        } else if shared_stands {
            if crops.is_none() {
                shared_groups.take()
            } else {
                None
            }
        } else if crops.is_none() && !meeting.is_empty() && spelling.is_some() {
            let mut shell = self.recorder.take_plan_group_shell();
            let mut segment_shells = self.recorder.take_plan_segment_shells();
            let spell = overlay_segments(
                &meeting,
                tex.data_addr,
                tex.width,
                tex.height,
                tex.row_bytes,
                match spelling {
                    Some(RetainedSpelling::Convert { .. }) => desc_bpp,
                    _ => 4,
                },
                raw_width * 4,
                &mut shell,
                &mut segment_shells,
                &mut pricing,
            );
            self.recorder.return_plan_segment_shells(segment_shells);
            if spell {
                Some(shell)
            } else {
                self.recorder.return_plan_group_shell(shell);
                None
            }
        } else {
            None
        };
        self.recorder
            .note_plan_list_pricing(pricing.allocs, pricing.bytes, pricing.reused);
        // The zero grace, judged by the retained
        // overlay judgement whole over every standing
        // surface that could anchor or cover the
        // descriptor - a grace row stands past its
        // surface's span, so the meeting set alone never
        // names it: anchored within the alias slack past
        // a surface's base, pitch padding and the one
        // guest row past a surface's end cover as zero.
        // It answers only where the crops or the byte
        // segments spell every tight row they meet, or
        // no surface meets the descriptor at all; a
        // tight neighbour nothing here spells still
        // refuses inexact below, grace or none.
        let mut row_cover_pricing = PlanListPricing::default();
        let grace = in_chain
            && !mixed_zero_completion
            && spelling.is_some()
            && crops.as_ref().is_none_or(|crops| {
                !crops_cover(raw_width, tex.height, crops, &mut row_cover_pricing)
                    && !(exact.is_some() && crops.len() <= 1)
            })
            && byte_groups.as_ref().is_none_or(|groups| {
                !byte_segments_cover(
                    tight_row_bytes,
                    raw_width * 4,
                    tex.height,
                    groups,
                    &mut row_cover_pricing,
                )
            })
            && (crops.is_some() || byte_groups.is_some() || meeting.is_empty())
            && {
                // Anchoring first, the cheap superset:
                // no surface base within the slack behind
                // the descriptor, no grace, and an
                // ordinary upload pays no overlay
                // judgement for it.
                let anchor_lo = tex.data_addr.saturating_sub(ANCHOR_SLACK).max(1);
                let anchored = self
                    .recorder
                    .guest_colour_meeting(
                        anchor_lo,
                        u64::from(tex.data_addr) + 1 - u64::from(anchor_lo),
                        tex.guest_bytes_unwritten,
                    )
                    .iter()
                    .any(|key| {
                        key.addr <= tex.data_addr && tex.data_addr - key.addr <= ANCHOR_SLACK
                    });
                anchored && {
                    let standing = self.recorder.guest_colour_meeting(
                        1,
                        u64::from(tex.data_addr)
                            .saturating_add(span)
                            .saturating_sub(1),
                        tex.guest_bytes_unwritten,
                    );
                    let mut row_cover_scratch = self.recorder.take_row_cover_scratch();
                    let covered =
                        overlay_shape(&overlay_descriptor, &standing).is_some_and(|shape| {
                            overlay_covers_scratch(
                                &shape,
                                &standing,
                                &[],
                                &mut row_cover_scratch,
                                &mut row_cover_pricing,
                            )
                        });
                    self.recorder.return_row_cover_scratch(row_cover_scratch);
                    covered
                }
            };
        self.recorder.note_row_cover_pricing(
            row_cover_pricing.allocs,
            row_cover_pricing.bytes,
            row_cover_pricing.reused,
        );
        // An exact surface with no other tight neighbour
        // binds in place; an overlay covering the whole
        // descriptor copies out, the exact surface under
        // a later neighbour included, never binding the
        // stale whole. A partial overlay the grace
        // completes copies over a transparent-zero base,
        // and a descriptor the grace covers whole stands
        // on that base alone. Anything else meeting a
        // surface refuses inexact rather than painting
        // stale.
        if !injections.is_empty()
            && !meeting.is_empty()
            && !mixed_zero_completion
            && crops.as_ref().is_none_or(|crops| crops.is_empty())
            && byte_groups.as_ref().is_none_or(|groups| groups.is_empty())
        {
            // The plane bytes stand, but neither a crop
            // nor a byte overlay spells the colour part
            // they cross from: the crossing refuses whole
            // under Texture rather than patching over a
            // base its mixed plan never spelled. Where
            // no colour surface meets the descriptor at
            // all there is no colour part to spell: the
            // injections patch over the zero base whole.
            return Err(plane_refusal(
                IneligibleReason::Texture,
                "texture samples a retained depth plane over an overlay no crop spells",
            ));
        }
        if self_rect.is_none() && own_overlap && !(self_mip_refusal && !meeting.is_empty()) {
            // No window spells the own target: an earlier
            // surface's answer stands only for the exact
            // window, mip-chained included, and the grace
            // anchored on the pass's own surface is no
            // answer. A differing pitch, another texel
            // width, a multisampled target or a rectangle
            // crossing the edge refuses whole named even
            // where an earlier pass wrote the same bytes,
            // as the proven chain refuses it. A
            // mip-chained window with no earlier answer
            // refuses under Texture, as there.
            if self_mip_refusal {
                return Err(plane_refusal(
                    IneligibleReason::Texture,
                    "mip-chained texture samples a window of its own target",
                ));
            }
            if own.format != 0 {
                return Err(plane_refusal(
                    IneligibleReason::Texture,
                    "texture samples its own non-plain target in no window spelling",
                ));
            }
            return Err(unsupported("texture samples the scene's own target"));
        }
        let mut row_cover_pricing = PlanListPricing::default();
        let exact_alone_crops = exact.is_some_and(|key| key != own)
            && crops.as_ref().is_some_and(|crops| crops.len() <= 1)
            && injections.is_empty();
        let crops_covered = !exact_alone_crops
            && crops.as_ref().is_some_and(|crops| {
                crops_cover(raw_width, tex.height, crops, &mut row_cover_pricing)
            });
        let groups_reached =
            !crops_covered && (crops.is_none() || (injections.is_empty() && !grace));
        let groups_covered = groups_reached
            && byte_groups.as_ref().is_some_and(|groups| {
                byte_segments_cover(
                    tight_row_bytes,
                    raw_width * 4,
                    tex.height,
                    groups,
                    &mut row_cover_pricing,
                )
            });
        self.recorder.note_row_cover_pricing(
            row_cover_pricing.allocs,
            row_cover_pricing.bytes,
            row_cover_pricing.reused,
        );
        let (source, mut crops, mut overlay_bytes, zero_base) = match (exact, crops, byte_groups) {
            (Some(key), Some(crops), _)
                if key != own
                    && crops.len() <= 1
                    && injections.is_empty()
                    && !mixed_zero_completion =>
            {
                // The exact surface binds in place; the
                // crop shell the overlay spelled returns
                // empty whole beside it.
                self.recorder.return_plan_crop_shell(crops);
                (Some(key), Vec::new(), Vec::new(), false)
            }
            (_, Some(crops), _) if crops_covered => (None, crops, Vec::new(), false),
            (_, Some(crops), _) if !injections.is_empty() => {
                // The mixed plan proved the crops, the
                // injections and the zero grace cover the
                // descriptor whole together; the base
                // stands zero wherever the crops alone do
                // not cover, under the patch.
                (None, crops, Vec::new(), true)
            }
            (_, Some(crops), _) if grace => (None, crops, Vec::new(), true),
            (_, _, Some(groups)) if groups_covered => (None, Vec::new(), groups, false),
            (_, _, Some(groups)) if !injections.is_empty() => {
                // The mixed plan proved the byte overlay,
                // the injections and the zero grace cover
                // the descriptor whole together, as over
                // the crops.
                (None, Vec::new(), groups, true)
            }
            (_, _, Some(groups)) if grace => {
                // The grace completes the byte overlay
                // whole; the base stands zero wherever
                // the segments alone do not cover, under
                // the segments.
                (None, Vec::new(), groups, true)
            }
            (_, Some(crops), _) if mixed_zero_completion => {
                // The mixed plan spelled every byte a
                // writer wrote last that it can spell;
                // the short bytes - stride padding, a
                // blocked writer, a tail nothing wrote
                // over uniform guest bytes - stand zero
                // over the base under the crops and the
                // injections whole.
                (None, crops, Vec::new(), true)
            }
            (_, _, Some(groups)) if mixed_zero_completion => (None, Vec::new(), groups, true),
            _ if mixed_zero_completion => (None, Vec::new(), Vec::new(), true),
            _ if meeting.is_empty() => (
                None,
                Vec::new(),
                Vec::new(),
                grace || !injections.is_empty(),
            ),
            _ => {
                // No earlier answer spells the window
                // whole: the attachment as the pass found
                // it answers, as the proven judgement
                // converts it where nothing earlier does.
                if let Some(rect) = self_rect {
                    return self
                        .self_window_plan(
                            tex,
                            &descriptor,
                            &shape,
                            spelling,
                            rect,
                            SelfWindowSource::Start,
                            ranges,
                        )
                        .map(&judged);
                }
                if chain_plane_claim {
                    return Err(plane_refusal(
                        IneligibleReason::Texture,
                        "texture samples a retained depth plane inexactly",
                    ));
                }
                if self_mip_refusal {
                    return Err(plane_refusal(
                        IneligibleReason::Texture,
                        "mip-chained texture samples a window of its own target",
                    ));
                }
                if meeting.iter().any(|key| key.format != 0) {
                    return Err(plane_refusal(
                        IneligibleReason::Texture,
                        "texture meets a retained non-plain surface inexactly",
                    ));
                }
                return Err(unsupported("texture meets a retained surface inexactly"));
            }
        };
        // The meeting surfaces tight-covering the
        // descriptor whole convert direct from those
        // surfaces: the cover proof above stands over
        // them in record order, and no injection stands
        // beside it, so the shader gathers each
        // descriptor byte from its last writer at
        // whatever pitch or texel width either side
        // spells, and the crop, byte-overlay and raw
        // roundtrip the reconstruction spelled all drop
        // whole. A conversion the zero grace completes
        // gathers direct the same way: the crops or
        // byte segments spell every tight byte a
        // meeting surface holds and the grace answers
        // the rest zero, which is the gather's own
        // starting byte where no tight row holds it, so
        // the zero base, its fill and the patch or
        // copies over it drop beside the roundtrip and
        // the conversion pass already standing is the
        // only pass left. A routed spelling keeps its
        // reconstruction there, where no conversion
        // pass stands to gather into.
        let direct_candidate = source.is_none()
            && !mixed_zero_completion
            && injections.is_empty()
            && (crops_covered
                || groups_covered
                || (zero_base
                    && matches!(spelling, Some(RetainedSpelling::Convert { .. }))
                    && (!crops.is_empty() || !overlay_bytes.is_empty())));
        let direct_convert = if direct_candidate {
            direct_convert_window(
                &meeting,
                tex.data_addr,
                tex.width,
                tex.height,
                tex.row_bytes,
                spelling,
            )
            .map(|shape| Box::new(GuestDirectConvert {
                sources: shape.sources,
                count: shape.count,
                base_format: tex.base_format,
                row_bytes: tex.row_bytes,
                // The aligned load names its texel
                // whole with no tight-row test, so a
                // grace byte in the pitch padding would
                // load the padding texel beside it; the
                // gather's tight test answers zero
                // there whole.
                aligned: shape.aligned && !zero_base,
                // The row-aligned load tests its column
                // and row whole, so a grace byte answers
                // zero there exactly as the gather does.
                row_aligned: shape.row_aligned,
            }))
        } else {
            None
        };
        if direct_candidate && direct_convert.is_none() {
            self.direct_convert_fail += 1;
        }
        if let Some(convert) = &direct_convert {
            if desc_bpp.is_multiple_of(4)
                && convert.sources().any(|source| {
                    guest_bytes_per_pixel(source.key.format)
                        .is_some_and(|guest_bpp| guest_bpp.is_multiple_of(4))
                })
            {
                self.convert_word_plans += 1;
            }
            // The shape names its writers and why no
            // exact bind answered it whole, so a phone
            // log splits the conversion by source kind
            // and the condition holding the bind back:
            // the retained mask's pairing, address,
            // extent, pitch and gamma bits, then levels
            // 32, no direct view or filter 64, a
            // neighbour or own target beside the exact
            // surface 128, and plane injections 256.
            let exact_mask = meeting.last().map_or(0, |key| {
                direct_exact_fail_mask(
                    *key,
                    tex.data_addr,
                    tex.width,
                    tex.height,
                    tex.row_bytes,
                    tex.gamma,
                    spelling,
                )
            }) | if shape.levels != 1 { 32 } else { 0 }
                | if direct { 0 } else { 64 }
                | if exact.is_some_and(|key| key == own || meeting.last() != Some(&key))
                    || meeting.len() > 1
                {
                    128
                } else {
                    0
                }
                | if injections.is_empty() { 0 } else { 256 };
            let writers = convert
                .sources()
                .map(|source| {
                    let kind = match source.key.kind() {
                        ColourKind::Unorm8 => 'u',
                        ColourKind::Srgb8 => 's',
                        ColourKind::Float16 => 'f',
                        ColourKind::Raw64 => 'r',
                    };
                    format!("{kind}{:x}", source.key.format)
                })
                .collect::<Vec<_>>()
                .join("+");
            record_shape(
                &mut self.convert_shapes,
                format!(
                    "{:#04x}:{}x{}:src{}:a{}:r{}:l{}:g{}:w{}:x{}",
                    tex.base_format,
                    tex.width,
                    tex.height,
                    convert.count,
                    u8::from(convert.aligned),
                    u8::from(convert.row_aligned),
                    u8::from(tex.min_filter_linear || tex.mag_filter_linear),
                    u8::from(tex.gamma),
                    writers,
                    exact_mask
                ),
            );
        }
        if direct_convert.is_some() {
            self.recorder
                .return_plan_crop_shell(std::mem::take(&mut crops));
            self.recorder
                .return_plan_group_shell(std::mem::take(&mut overlay_bytes));
        }
        let retained = source.is_some()
            || direct_convert.is_some()
            || !crops.is_empty()
            || !overlay_bytes.is_empty()
            || !injections.is_empty()
            || zero_base;
        // A zero base never paints over a retained depth
        // plane's bytes: where a plane wrote last and no
        // mixed plan injected it, the grace refuses there
        // named rather than standing zero wrong. A direct
        // conversion stands beside the crops it dropped
        // whole: its cover proof and the empty injections
        // spell the colour answering every byte, the
        // plane's included where colour wrote last.
        // The claim prices the sampled bytes: a plane
        // standing only in pitch padding past the last
        // tight row, a Morton tail or a generated
        // chain's tail names no sampled byte and
        // refuses nothing, while a guest-authored
        // chain samples its tail from guest bytes, so
        // the priced claim stands whole there. A mixed
        // proof already spelled the latest writer of
        // every tight byte, so it stands exempt whole.
        let plane_claim = !mixed_proved
            && (self
                .recorder
                .guest_chain_plane_tight_claim(&overlay_descriptor)
                || (verdict.guest_chain && chain_plane_claim));
        if in_chain
            && !recycled_plane
            && injections.is_empty()
            && (zero_base
                || (source.is_none()
                    && direct_convert.is_none()
                    && crops.is_empty()
                    && overlay_bytes.is_empty()))
            && plane_claim
        {
            return Err(GuestError::Refused {
                reason: IneligibleReason::Texture,
                detail: format!(
                    "texture samples a retained depth plane under the zero grace \
                     addr={:#x} {}x{} row={} format={:#04x} levels={} faces={} \
                     gamma={} compressed={} raw={} planar={} unwritten={}",
                    tex.data_addr,
                    tex.width,
                    tex.height,
                    tex.row_bytes,
                    tex.base_format,
                    tex.levels,
                    tex.faces,
                    u8::from(tex.gamma),
                    u8::from(tex.compressed.is_some()),
                    u8::from(tex.raw.is_some()),
                    u8::from(tex.planar_yuv.is_some()),
                    u8::from(tex.guest_bytes_unwritten),
                ),
            });
        }
        // The grace stands answered by the gather
        // itself where a direct conversion took it, so
        // no zero base stages or fills beside it; the
        // guard above judged the grace whole first.
        let zero_base = zero_base && direct_convert.is_none();
        if !retained {
            // Nothing earlier answers the window and the
            // pass neither wrote it nor reads under it:
            // the attachment as found stands, never the
            // stale captured bytes an upload would paint.
            if let Some(rect) = self_rect {
                return self
                    .self_window_plan(
                        tex,
                        &descriptor,
                        &shape,
                        spelling,
                        rect,
                        SelfWindowSource::Start,
                        ranges,
                    )
                    .map(&judged);
            }
            if chain_plane_claim {
                return Err(plane_refusal(
                    IneligibleReason::Texture,
                    "texture samples a retained depth plane inexactly",
                ));
            }
            // A superseded surface claims nothing: its
            // picture no longer stands, the plane bytes
            // a store wrote over it injected above where
            // they meet the descriptor, and the uniform
            // guest bytes seed the rest whole instead of
            // refusing every such chain.
            // No claim answers the descriptor: the
            // captured texels upload whole at whatever
            // pitch it spells, the pitch naming guest
            // layout no retained surface stands behind.
            return self
                .upload_plan(tex, &descriptor, &shape, verdict, anisotropy)
                .map(&judged);
        }
        // A retained serving spells its image as the
        // descriptor asks: a packed conversion decodes
        // into the byte image, gamma reading it through
        // the sRGB spelling, and a wide conversion
        // decodes whole into the float image, where
        // gamma names no spelling. A declared chain
        // over a conversion generates from the decoded
        // image once it stands whole, the guest's own
        // levels standing below a packed decode where
        // it authored them and a wide decode generating
        // regardless, as the proven chain spells both;
        // a routed serving keeps the guest's levels
        // alone, a chain nobody authored over retained
        // colour refusing whole under Texture there,
        // exact surface and window alike, rather than
        // generating over pixels the guest chain did
        // not spell.
        let convert = matches!(spelling, Some(RetainedSpelling::Convert { .. }));
        let format = match spelling {
            Some(RetainedSpelling::Convert {
                base_format: 0x1e, ..
            }) => UploadFormat::Rg32Float,
            Some(RetainedSpelling::Convert { .. }) if wide_convert => UploadFormat::Rgba16Float,
            Some(RetainedSpelling::Convert { .. }) if tex.gamma => UploadFormat::Rgba8Srgb,
            Some(RetainedSpelling::Convert { .. }) => UploadFormat::Rgba8Unorm,
            _ => shape.format,
        };
        let levels = if source.is_some() { 1 } else { shape.levels };
        let mut features = self.recorder.upload_format_features(format);
        // A direct conversion samples the retained
        // image through its reinterpreted view, so the
        // sampler's linear ask answers to that view
        // format's filtering, not the float image the
        // conversion would have written.
        if source.is_some()
            && let Some(RetainedSpelling::Convert { base_format, .. }) = spelling
        {
            features.filter_linear = self
                .recorder
                .direct_filter_linear(base_format)
                .unwrap_or(false);
        }
        let guest_chain = levels > 1 && verdict.guest_chain && !wide_convert;
        // A declared chain nobody authored generates
        // from the reconstruction whole, routed and
        // converted spellings alike: the base level
        // stands exact from the retained bytes, and
        // the levels below it generate as an upload's
        // chain generates from its captured base.
        let generate_mips = levels > 1 && !guest_chain;
        if generate_mips && !features.generates_mips() {
            // A chain this device cannot blit down in
            // the serving format refuses whole under
            // Texture rather than sampling a chain of
            // undefined levels.
            return Err(plane_refusal(
                IneligibleReason::Texture,
                "mip descriptor over retained colour cannot generate on this device",
            ));
        }
        if source.is_none() {
            let linear = filter_linear(&descriptor, levels) && features.filter_linear;
            // The owned image judged at exactly the
            // usage recording creates it with: a
            // conversion destination attaches where it
            // samples, transferring beside its chain; a
            // routed serving receives its crops or
            // overlay, a patch crossing back out.
            let image_use = owned_image_use(
                convert || direct_convert.is_some(),
                levels,
                !injections.is_empty() || !overlay_bytes.is_empty(),
                generate_mips,
            );
            judge_format(
                linear,
                features,
                image_use,
                self.recorder.upload_image_fits(
                    format,
                    tex.width,
                    tex.height,
                    levels,
                    image_use,
                    1,
                    false,
                ),
            )
            .map_err(|refusal| GuestError::Refused {
                reason: refusal.reason,
                detail: format!("texture format detail {}", refusal.detail),
            })?;
        }
        // The staged texels stand as a skeleton first:
        // the zero base's length and the guest levels'
        // copies priced from the shape and the chain's
        // stated bytes alone, so a binding this scene
        // already staged dedups before any texel builds
        // or any level decode forces.
        let zero_len = if zero_base {
            raw_width as usize * tex.height as usize * 4
        } else {
            0
        };
        let mut upload_copies = Vec::new();
        let mut levels_len = 0usize;
        if guest_chain {
            let mut at = 0usize;
            for level in 1..levels {
                let (width, height) = ((tex.width >> level).max(1), (tex.height >> level).max(1));
                let bytes = width as usize * height as usize * format.staging_bytes();
                upload_copies.push(super::texture::Copy {
                    offset: at as u64,
                    width,
                    height,
                    level,
                    layer: 0,
                });
                at += bytes;
            }
            levels_len = at;
        }
        let plan = GuestTexturePlan {
            width: tex.width,
            height: tex.height,
            texels: Vec::new(),
            sampler: judge_sampler(
                &descriptor,
                levels,
                features.filter_linear,
                anisotropy,
                self.recorder.sampler_mirror_clamp_to_edge(),
            ),
            source,
            crops,
            overlay_bytes,
            retained: spelling,
            injections,
            self_live: false,
            format,
            levels,
            generate_mips,
            upload_copies,
            zero_base,
            layers: 1,
            cube: false,
            unit: 0,
            dummy: false,
            depth: None,
            resident: None,
            serving_stage: 0,
            proof: None,
            serving_builds: false,
            direct_convert,
        };
        if zero_len == 0 && !guest_chain {
            return Ok(judged(plan));
        }
        let proof = if guest_chain {
            let Some(mips) = tex.guest_mips.as_ref() else {
                return Err(unsupported("guest mip chain stands without its texels"));
            };
            ServingProof::Levels {
                texels: mips.texels.clone(),
                levels: mips.levels,
                bytes: mips.bytes,
            }
        } else {
            ServingProof::Shape
        };
        let mips = tex.guest_mips.clone();
        // The zero base clears on the GPU at record;
        // only the guest levels stage on the CPU.
        let staged_len = if guest_chain {
            levels_len.min(mips.as_ref().map_or(0, |mips| mips.bytes))
        } else {
            0
        };
        self.stage_serving(plan, proof, staged_len, move || {
            let mut texels = Vec::new();
            if guest_chain {
                let Some(mips) = mips.as_ref() else {
                    return Err(unsupported("guest mip chain stands without its texels"));
                };
                if mips.texels.len() != mips.bytes {
                    return Err(GuestError::Refused {
                        reason: IneligibleReason::Texture,
                        detail: format!("guest mip texels {} of {}", mips.texels.len(), mips.bytes),
                    });
                }
                texels.extend_from_slice(&mips.texels[..levels_len.min(mips.texels.len())]);
            }
            Ok(texels)
        })
        .map(&judged)
    }

    /// One window crop in a pooled shell whole,
    /// reserving its exact count once and priced
    /// beside the plan lists it stands among.
    fn plan_crop_shell(&mut self, crop: GuestTextureCrop) -> Vec<GuestTextureCrop> {
        let mut pricing = PlanListPricing::default();
        let mut shell = self.recorder.take_plan_crop_shell();
        let stood = shell.capacity();
        pricing.reserve(&mut shell, 1);
        pricing.push(&mut shell, crop);
        pricing.stood(&shell, stood);
        self.recorder
            .note_plan_list_pricing(pricing.allocs, pricing.bytes, pricing.reused);
        shell
    }

    /// One window byte overlay group in pooled
    /// shells whole: its segments a row apiece and
    /// the group beside them, reserving their exact
    /// counts once and priced as the crop shell
    /// beside it spells.
    #[allow(clippy::too_many_arguments)]
    fn plan_overlay_shell(
        &mut self,
        own: ColourKey,
        rect: (u32, u32),
        width: u32,
        height: u32,
        raw_width: u32,
        guest_bpp: usize,
        desc_bpp: usize,
    ) -> Vec<GuestSeedBytes> {
        let mut pricing = PlanListPricing::default();
        let mut segments = self.recorder.take_plan_segment_shell();
        let segments_stood = segments.capacity();
        pricing.reserve(&mut segments, height as usize);
        for y in 0..height {
            pricing.push(
                &mut segments,
                (
                    (y * raw_width * 4) as usize,
                    ((rect.1 + y) * own.width + rect.0) as usize * guest_bpp,
                    width as usize * desc_bpp,
                ),
            );
        }
        pricing.stood(&segments, segments_stood);
        let mut shell = self.recorder.take_plan_group_shell();
        let stood = shell.capacity();
        pricing.reserve(&mut shell, 1);
        pricing.push(&mut shell, GuestSeedBytes { key: own, segments });
        pricing.stood(&shell, stood);
        self.recorder
            .note_plan_list_pricing(pricing.allocs, pricing.bytes, pricing.reused);
        shell
    }

    /// One self-window binding as the plan spells it:
    /// the window rectangle copied out of the colour
    /// attachment into the texture's own image - live
    /// in the segment split before its reader, where
    /// the earlier draws wrote it, and in the prerender
    /// half where the pass loads the picture it found -
    /// or, where the pass clears, the clear whole as
    /// the texels the spelling then routes or decodes,
    /// the attachment as found standing uniform. The
    /// four-byte spellings route the copied lanes
    /// through the view and decode the packed lanes in
    /// the conversion pass, exactly as a retained
    /// surface's bytes spell them; the stale captured
    /// texels never paint.
    #[allow(clippy::too_many_arguments)]
    fn self_window_plan(
        &mut self,
        tex: &vitars_platform::gpu::GxmTexture,
        descriptor: &Descriptor,
        _shape: &super::texture::Shape,
        spelling: Option<RetainedSpelling>,
        rect: (u32, u32),
        source: SelfWindowSource,
        ranges: WindowRanges,
    ) -> Result<GuestTexturePlan, GuestError> {
        let own = ranges.own;
        let guest_bpp = guest_bytes_per_pixel(own.format).unwrap_or(4);
        let desc_bpp = descriptor_bytes(tex.base_format).unwrap_or(4);
        let raw_width = (tex.width * desc_bpp as u32).div_ceil(4).max(1);
        // A plain window copies its rectangle whole; a
        // non-plain window paints the attachment's guest
        // bytes over the descriptor's tight rows through
        // the byte overlay, the attachment itself the
        // one group, so the decode spells them as it
        // spells a retained surface's.
        let crop = GuestTextureCrop {
            key: own,
            src_x: rect.0,
            src_y: rect.1,
            dst_x: 0,
            dst_y: 0,
            width: tex.width,
            height: tex.height,
        };
        let (crops, overlay_bytes, self_live, clear_proof) = match source {
            SelfWindowSource::Live if own.format == 0 => {
                (self.plan_crop_shell(crop), Vec::new(), true, None)
            }
            SelfWindowSource::Live => (
                Vec::new(),
                self.plan_overlay_shell(
                    own, rect, tex.width, tex.height, raw_width, guest_bpp, desc_bpp,
                ),
                true,
                None,
            ),
            SelfWindowSource::Start if ranges.load_colour && own.format == 0 => {
                (self.plan_crop_shell(crop), Vec::new(), false, None)
            }
            SelfWindowSource::Start if ranges.load_colour => (
                Vec::new(),
                self.plan_overlay_shell(
                    own, rect, tex.width, tex.height, raw_width, guest_bpp, desc_bpp,
                ),
                false,
                None,
            ),
            SelfWindowSource::Start => (
                Vec::new(),
                Vec::new(),
                false,
                Some(ServingProof::Clear {
                    clear: ranges.clear.map(f32::to_bits),
                    own_format: own.format,
                    desc_bpp,
                }),
            ),
        };
        // Gamma reads the window through the sRGB
        // spelling and a wide spelling decodes it into
        // the float image, as a retained serving spells
        // both; the sampler filters where the format
        // carries it on this device.
        let format = match spelling {
            Some(RetainedSpelling::Convert {
                base_format: 0x1e, ..
            }) => UploadFormat::Rg32Float,
            Some(RetainedSpelling::Convert { base_format, .. }) if convert_is_wide(base_format) => {
                UploadFormat::Rgba16Float
            }
            _ if tex.gamma => UploadFormat::Rgba8Srgb,
            _ => UploadFormat::Rgba8Unorm,
        };
        // The window's owned image judged whole at
        // exactly the usage recording creates it with,
        // as a retained serving judges its own: a
        // conversion destination attaches where it
        // samples, a crop or clear receives by
        // transfer, an overlay patch crosses back out.
        let features = self.recorder.upload_format_features(format);
        let image_use = owned_image_use(
            matches!(spelling, Some(RetainedSpelling::Convert { .. })),
            1,
            !overlay_bytes.is_empty(),
            false,
        );
        judge_format(
            filter_linear(descriptor, 1) && features.filter_linear,
            features,
            image_use,
            self.recorder
                .upload_image_fits(format, tex.width, tex.height, 1, image_use, 1, false),
        )
        .map_err(|refusal| GuestError::Refused {
            reason: refusal.reason,
            detail: format!("texture format detail {}", refusal.detail),
        })?;
        let plan = GuestTexturePlan {
            width: tex.width,
            height: tex.height,
            texels: Vec::new(),
            sampler: judge_sampler(
                descriptor,
                1,
                features.filter_linear,
                1,
                self.recorder.sampler_mirror_clamp_to_edge(),
            ),
            source: None,
            crops,
            overlay_bytes,
            retained: spelling,
            injections: Vec::new(),
            self_live,
            format,
            levels: 1,
            generate_mips: false,
            upload_copies: Vec::new(),
            zero_base: false,
            layers: 1,
            cube: false,
            unit: 0,
            dummy: false,
            depth: None,
            resident: None,
            serving_stage: 0,
            proof: None,
            serving_builds: false,
            direct_convert: None,
        };
        let Some(proof) = clear_proof else {
            return Ok(plan);
        };
        // The clear stands as the target's own guest
        // texel repeated over the window's tight rows,
        // word padding zero: the spelling then routes or
        // decodes those bytes whole, as the proven window
        // converts the clear attachment, staged once a
        // scene however many draws sample it.
        let (width, height, clear) = (tex.width, tex.height, ranges.clear);
        self.stage_serving(
            plan,
            proof,
            raw_width as usize * height as usize * 4,
            move || {
                let texel = encode_clear_texel(own.format, clear);
                let mut bytes = vec![0u8; raw_width as usize * height as usize * 4];
                for y in 0..height as usize {
                    for x in 0..width as usize {
                        let at = y * raw_width as usize * 4 + x * desc_bpp;
                        bytes[at..at + desc_bpp].copy_from_slice(&texel[..desc_bpp]);
                    }
                }
                Ok(bytes)
            },
        )
    }

    /// The 1x1 zero texel an unbound declared unit
    /// fetches, six layers deep for a cube unit, nearest
    /// and clamped as the proven dummy bind spells it.
    fn dummy_texture_plan(cube: bool) -> GuestTexturePlan {
        let layers = if cube { 6 } else { 1 };
        GuestTexturePlan {
            width: 1,
            height: 1,
            texels: vec![0; 4],
            sampler: super::texture::SamplerState {
                min_linear: false,
                mag_linear: false,
                mip_linear: false,
                addr_u: super::texture::AddressMode::ClampToEdge,
                addr_v: super::texture::AddressMode::ClampToEdge,
                lod_min: 0,
                max_lod_bits: 0.0f32.to_bits(),
                anisotropy: 1,
            },
            source: None,
            crops: Vec::new(),
            overlay_bytes: Vec::new(),
            retained: None,
            injections: Vec::new(),
            self_live: false,
            format: UploadFormat::Rgba8Unorm,
            levels: 1,
            generate_mips: false,
            upload_copies: (0..layers)
                .map(|layer| super::texture::Copy {
                    offset: 0,
                    width: 1,
                    height: 1,
                    level: 0,
                    layer,
                })
                .collect(),
            zero_base: false,
            layers,
            cube,
            unit: 0,
            dummy: false,
            depth: None,
            resident: None,
            serving_stage: 0,
            proof: None,
            serving_builds: false,
            direct_convert: None,
        }
    }

    /// One stage's samplers judged whole in ascending
    /// unit order, the order the link spells their pairs
    /// in: each declared sampler takes the first texture
    /// bound at its unit, as the proven path binds it,
    /// and a declared unit nothing binds fetches the 1x1
    /// zero texel, six zero faces for a cube unit, as
    /// the proven dummy bind spells it. A cube
    /// sampler takes its six faces whole; a raw sampler,
    /// or a plain sampler past two coordinates, is a
    /// later slice and refuses named here.
    fn plan_samplers(
        &mut self,
        declared: &[vitars_shader::wgsl::TexBinding],
        bound: &[vitars_platform::gpu::GxpTex],
        ranges: WindowRanges,
        in_chain: bool,
        self_read: &SelfRead<'_>,
    ) -> Result<Vec<GuestTexturePlan>, GuestError> {
        // The stage's list stands in a pooled shell
        // whole, as the plan lists beside it stand:
        // every draw stage allocated its texture list
        // afresh and dropped it with the pass, however
        // many draws spelled the same samplers.
        let mut plans = if declared.is_empty() {
            Vec::new()
        } else {
            self.recorder.take_texture_plan_shell(declared.len())
        };
        for sampler in declared {
            if sampler.raw || (!sampler.cube && sampler.coords > 2) {
                self.recorder.return_texture_plan_shell(plans);
                return Err(unsupported("sampler is not a plain 2D sampler"));
            }
            match bound.iter().find(|texture| texture.unit == sampler.unit) {
                Some(texture) => {
                    let key = TexturePlanKey::of(texture, sampler.cube);
                    let mix = key.mix();
                    // A plan judged earlier this scene
                    // under the whole key replays whole:
                    // the ranges, store, knobs and device
                    // it judged against stand fixed across
                    // the scene's draws, and only a plan
                    // staging no texels, a resident
                    // upload stripped of the texels its
                    // first binding staged, or a serving
                    // stripped to its deduped form stands
                    // in the memo. A window of the
                    // scene's own target stands beside
                    // the state it judged in alone, so
                    // the written rectangles growing
                    // beside it replay only where they
                    // cannot move its answer, and a
                    // writer moving it judges fresh
                    // whole. A resident
                    // hit re-proves itself, keeping the
                    // cache's recency and epoch exact; a
                    // pending upload proves nothing yet -
                    // its first draw records before this
                    // one and answers it whole - and an
                    // entry that no longer proves judges
                    // fresh whole. A serving or retained
                    // plan judged in an earlier scene of
                    // this chain replays where the store
                    // over its range folds the mix it
                    // judged under and the scene ranges
                    // stand as they stood, its staged
                    // serving staging again beside this
                    // scene's first binding as a fresh
                    // judgement staged it.
                    // The bucket chain alone answers,
                    // however many distinct textures
                    // stand beside it: the standing Vec
                    // scanned every memo a sampler a
                    // draw. A decode identity in the key
                    // proves its handle whole; an
                    // identity-less decode proves by the
                    // weak handle upgrading to this
                    // binding's own allocation.
                    let mut at = self.texture_plan_index.get(&mix).copied();
                    let mut replay = None;
                    let mut store_mix = None;
                    while let Some(place) = at {
                        let memo = &self.texture_plans[place];
                        at = memo.next;
                        let source_proves = key.decode_id != 0
                            || memo
                                .source
                                .upgrade()
                                .is_some_and(|held| held.same_decode(&texture.tex.rgba));
                        let mips_proves = match (&memo.mips_source, &texture.tex.guest_mips) {
                            (Some(held), Some(mips)) => {
                                key.mips_decode_id != 0
                                    || held
                                        .upgrade()
                                        .is_some_and(|held| held.same_decode(&mips.texels))
                            }
                            (None, None) => true,
                            _ => false,
                        };
                        if memo.key == key
                            && memo.mip_knobs == ranges.mip_knobs
                            && memo.anisotropy == ranges.anisotropy
                            && source_proves
                            && mips_proves
                        {
                            // An own window replays only
                            // in the state it judged in;
                            // a live plan naming no such
                            // state, which no judgement
                            // here spells, never replays.
                            let self_stands = match &memo.self_window {
                                Some(state) => {
                                    Self::self_window_stands(state, self_read)
                                }
                                None => (!memo.plan.self_live).then_some(0),
                            };
                            // An earlier scene's serving
                            // or retained plan re-proves
                            // whole: same chain, same
                            // ranges, the store over its
                            // range folding the mix it
                            // judged under, and a staged
                            // serving whose texels this
                            // binding spells again. A
                            // resident plan re-proves by
                            // its cache entry below, in
                            // whatever scene it judged.
                            let cross_scene = memo.scene != self.plan_scene_count;
                            let serving_provable = memo.plan.serving_stage == 0
                                || matches!(
                                    memo.plan.proof,
                                    Some(ServingProof::Shape | ServingProof::Levels { .. })
                                );
                            let stands = self_stands.is_some()
                                && (!cross_scene
                                    || memo.plan.resident.is_some()
                                    || (in_chain
                                        && memo.chain == self.recorder.guest_chain_id()
                                        && memo.self_window.is_none()
                                        && serving_provable
                                        && memo.store_mix != 0
                                        && memo.ranges.is_some_and(|held| {
                                            held.stands(
                                                PlanRanges::of(
                                                    ranges,
                                                    &key,
                                                    &texture.tex,
                                                    sampler.cube,
                                                ),
                                                &memo.plan,
                                            )
                                        })
                                        && *store_mix.get_or_insert_with(|| {
                                            self.recorder.guest_plan_store_mix(
                                                key.data_addr,
                                                texture_plan_span(&key),
                                            )
                                        }) == memo.store_mix));
                            if stands {
                                replay = Some((
                                    memo.plan.clone(),
                                    memo.pending,
                                    place,
                                    memo.resident_at,
                                    self_stands,
                                    cross_scene,
                                ));
                                break;
                            }
                        }
                    }
                    // An unwritten window re-proved
                    // itself over the rectangles drawn
                    // since it last stood; that count
                    // stands in its memo, so the next
                    // binding scans only newer writers.
                    if let Some((_, _, place, _, Some(written_len), _)) = &replay
                        && let Some(state) = &mut self.texture_plans[*place].self_window
                    {
                        state.written_len = *written_len;
                    }
                    let replay = replay.map(
                        |(mut plan, pending, place, resident_at, _, cross_scene)| {
                            // The memo stands its identity
                            // handles stripped, pinning no
                            // decode across chains; the
                            // replay names this binding's
                            // own handles, proven the same
                            // decode whole above, before the
                            // resident proof reads them.
                            if let Some(identity) = &mut plan.resident {
                                identity.source = texture.tex.rgba.clone();
                                identity.mips_source = texture
                                    .tex
                                    .guest_mips
                                    .as_ref()
                                    .map(|mips| mips.texels.clone());
                            }
                            (plan, pending, place, resident_at, cross_scene)
                        });
                    // The resident proof names the place
                    // it last stood whole beside the
                    // plan, so a replay proves at that
                    // entry instead of scanning every
                    // resident texture a sampler a draw;
                    // the place the proof answers from
                    // stands in the memo for the next
                    // replay, moved or not.
                    let replay = match replay {
                        Some((plan, true, place, _, cross_scene)) => {
                            Some((plan, place, cross_scene))
                        }
                        Some((plan, false, place, resident_at, cross_scene)) => {
                            match &plan.resident {
                                Some(identity) => {
                                    let (hit, at) = self.recorder.resident_hit_at(
                                        identity,
                                        plan.width,
                                        plan.height,
                                        plan.format,
                                        plan.levels,
                                        plan.layers,
                                        plan.cube,
                                        resident_at,
                                    );
                                    if hit {
                                        self.texture_plans[place].resident_at = at;
                                        Some((plan, place, cross_scene))
                                    } else {
                                        None
                                    }
                                }
                                None => Some((plan, place, cross_scene)),
                            }
                        }
                        None => None,
                    };
                    let mut plan = match replay {
                        Some((plan, place, cross_scene)) => {
                            self.tex_plan_hits += 1;
                            if cross_scene && plan.serving_stage != 0 {
                                // The staged serving stages
                                // again beside this scene's
                                // first binding, as a fresh
                                // judgement staged it: the
                                // stage its earlier scene
                                // named stands in no staged
                                // list here, and an empty
                                // binding answering from it
                                // would refuse where the
                                // standing serving had left
                                // the pool. The memo then
                                // names this scene and the
                                // new stage whole, so the
                                // scene's later bindings
                                // replay deduped beside it.
                                let staged = match self.restage_serving(plan, texture) {
                                    Ok(staged) => staged,
                                    Err(refusal) => {
                                        self.recorder.return_texture_plan_shell(plans);
                                        return Err(refusal);
                                    }
                                };
                                let mut memo_plan = staged.clone();
                                memo_plan.texels = Vec::new();
                                self.recorder.return_plan_copy_shell(std::mem::take(
                                    &mut memo_plan.upload_copies,
                                ));
                                memo_plan.serving_builds = false;
                                if let Some(ServingProof::Levels { texels, .. }) =
                                    &mut memo_plan.proof
                                {
                                    *texels = vitars_platform::gpu::Texels::ready(Vec::new());
                                }
                                self.texture_plans[place].scene = self.plan_scene_count;
                                self.texture_plans[place].plan = memo_plan;
                                staged
                            } else {
                                // A replayed serving stands
                                // deduped beside the stage
                                // its first binding staged,
                                // as a fresh judgement's
                                // deduped binding stood.
                                if plan.serving_deduped() {
                                    self.serving_staged_dedup += 1;
                                }
                                plan
                            }
                        }
                        None => {
                            self.tex_plan_misses += 1;
                            let (plan, replayable) = match self.plan_texture(
                                texture,
                                sampler.cube,
                                ranges,
                                in_chain,
                                self_read,
                            ) {
                                Ok(judged) => judged,
                                Err(refusal) => {
                                    self.recorder.return_texture_plan_shell(plans);
                                    return Err(refusal);
                                }
                            };
                            // A staged resident upload the
                            // cache admits stands stripped
                            // and pending beside its first
                            // binding; one past the cap
                            // uploads per scene and stands
                            // nowhere, as no entry will
                            // answer a stripped replay. A
                            // staged serving stands stripped
                            // in its deduped form beside the
                            // stage its first binding built,
                            // so a replay stages and builds
                            // nothing a second time.
                            let pending =
                                plan.resident.is_some() && !plan.texels.is_empty();
                            // The own-window state this
                            // judgement stood in, where the
                            // descriptor names the scene's
                            // target whole: its memo
                            // replays in that state alone,
                            // and a live plan beside no
                            // such state stands nowhere.
                            let self_window = if replayable
                                && (!pending || Recorder::resident_admits(&plan))
                            {
                                Self::self_window_state(
                                    texture,
                                    sampler.cube,
                                    ranges,
                                    self_read,
                                )
                            } else {
                                None
                            };
                            if replayable
                                && (self_window.is_some() || !plan.self_live)
                                && (!pending
                                    || Recorder::resident_admits(&plan))
                            {
                                let mut memo_plan = plan.clone();
                                if pending || memo_plan.serving_stage != 0 {
                                    memo_plan.texels = Vec::new();
                                    // The stripped copies'
                                    // shell stands pooled, as a
                                    // deduped binding returned
                                    // its own whole.
                                    self.recorder.return_plan_copy_shell(
                                        std::mem::take(&mut memo_plan.upload_copies),
                                    );
                                    memo_plan.serving_builds = false;
                                }
                                // The memo pins no decode:
                                // its identity handles stand
                                // stripped and the replay
                                // names the binding's own,
                                // as its serving proof's
                                // level texels stand stripped
                                // beside the weak handle the
                                // key proves them by.
                                if let Some(identity) = &mut memo_plan.resident {
                                    identity.source =
                                        vitars_platform::gpu::Texels::ready(Vec::new());
                                    identity.mips_source = None;
                                }
                                if let Some(ServingProof::Levels { texels, .. }) =
                                    &mut memo_plan.proof
                                {
                                    *texels = vitars_platform::gpu::Texels::ready(Vec::new());
                                }
                                // A serving or retained
                                // plan names the store and
                                // ranges it judged against,
                                // so a later scene of this
                                // chain re-proves both whole
                                // before it replays.
                                let cross = in_chain
                                    && self_window.is_none()
                                    && !plan.self_live
                                    && plan.resident.is_none();
                                let memo = TexturePlanMemo {
                                    mix,
                                    key,
                                    source: texture.tex.rgba.downgrade(),
                                    mips_source: texture
                                        .tex
                                        .guest_mips
                                        .as_ref()
                                        .map(|mips| mips.texels.downgrade()),
                                    mip_knobs: ranges.mip_knobs,
                                    anisotropy: ranges.anisotropy,
                                    self_window,
                                    plan: memo_plan,
                                    pending,
                                    resident_at: None,
                                    scene: self.plan_scene_count,
                                    chain: if cross {
                                        self.recorder.guest_chain_id()
                                    } else {
                                        0
                                    },
                                    store_mix: if cross {
                                        self.recorder.guest_plan_store_mix(
                                            key.data_addr,
                                            texture_plan_span(&key),
                                        )
                                    } else {
                                        0
                                    },
                                    ranges: cross.then(|| {
                                        PlanRanges::of(
                                            ranges,
                                            &key,
                                            &texture.tex,
                                            sampler.cube,
                                        )
                                    }),
                                    next: None,
                                };
                                // A stale entry under the
                                // same key - its resident
                                // proof gone - stands
                                // replaced whole; past the
                                // cap a scene binding ever
                                // more distinct textures
                                // judges each fresh, as it
                                // did before the memo stood.
                                // Stripped plans stand small,
                                // so the cap holds a scene's
                                // whole working set of
                                // distinct textures.
                                let mut standing = None;
                                let mut at = self.texture_plan_index.get(&mix).copied();
                                while let Some(place) = at {
                                    let held = &self.texture_plans[place];
                                    at = held.next;
                                    if held.key == key {
                                        standing = Some(place);
                                        break;
                                    }
                                }
                                match standing {
                                    Some(at) => {
                                        let mut memo = memo;
                                        memo.next = self.texture_plans[at].next;
                                        self.texture_plans[at] = memo;
                                    }
                                    None if self.texture_plans.len() < 512 => {
                                        let mut memo = memo;
                                        memo.next = self
                                            .texture_plan_index
                                            .insert(mix, self.texture_plans.len());
                                        self.texture_plans.push(memo);
                                    }
                                    None => {}
                                }
                            }
                            plan
                        }
                    };
                    plan.unit = sampler.unit;
                    plans.push(plan);
                }
                None => {
                    self.dummy_binds += 1;
                    let mut plan = Self::dummy_texture_plan(sampler.cube && sampler.coords >= 3);
                    plan.unit = sampler.unit;
                    plan.dummy = true;
                    plans.push(plan);
                }
            }
        }
        Ok(plans)
    }

    /// One draw's geometry whole: the front entry's
    /// packed rows and clamped indices where the draw
    /// names its allocations again, judged, packed and
    /// clamped fresh whole where it does not, standing
    /// at the front in its turn. The ring places the
    /// geometry either way, so its refusal is per draw.
    fn pack_geometry(
        &mut self,
        linked: &std::sync::Arc<vitars_shader::LinkedProgram>,
        gxp: &vitars_platform::gpu::GxpRecompile,
    ) -> Result<
        (
            Vec<PackedAttribute>,
            u32,
            std::sync::Arc<[u8]>,
            usize,
            u32,
            IndexWidth,
        ),
        GuestError,
    > {
        let bucket = front_hash([
            std::sync::Arc::as_ptr(linked) as *const () as usize as u64,
            std::sync::Arc::as_ptr(&gxp.attributes) as *const () as usize as u64,
            std::sync::Arc::as_ptr(&gxp.vertices) as *const () as usize as u64,
            std::sync::Arc::as_ptr(&gxp.indices) as *const () as usize as u64,
            u64::from(gxp.vertex_stride),
            u64::from(gxp.primitive),
            u64::from(gxp.index_count),
            u64::from(gxp.index_u32),
        ]);
        let front = self
            .geometry_front
            .find(bucket, |front| {
                std::sync::Arc::ptr_eq(&front.linked, linked)
                    && std::sync::Arc::ptr_eq(&front.attributes, &gxp.attributes)
                    && std::sync::Arc::ptr_eq(&front.vertices, &gxp.vertices)
                    && std::sync::Arc::ptr_eq(&front.indices, &gxp.indices)
                    && front.vertex_stride == gxp.vertex_stride
                    && front.primitive == gxp.primitive
                    && front.index_count == gxp.index_count
                    && front.index_u32 == gxp.index_u32
            })
            .map(|front| {
                (
                    front.plan_attributes.clone(),
                    front.stride,
                    front.packed_bytes,
                    front.upload_bytes,
                    front.geometry.clone(),
                    front.vertex_bytes,
                    front.whole_count,
                    front.width,
                )
            });
        if let Some((plan_attributes, stride, packed_bytes, upload_bytes, geometry, vertex_bytes, whole_count, width)) =
            front
        {
            self.geometry_front_hits += 1;
            self.recorder.note_indexed_index_checked();
            self.geometry
                .place(
                    packed_bytes,
                    stride,
                    upload_bytes,
                    IndexWidth::of(gxp.index_u32),
                )
                .map_err(|refusal| GuestError::Refused {
                    reason: refusal.reason,
                    detail: format!("geometry ring detail {}", refusal.detail),
                })?;
            return Ok((plan_attributes, stride, geometry, vertex_bytes, whole_count, width));
        }
        self.geometry_front_misses += 1;
        // The layout judgement walks the linked
        // program's attributes as they stand, so its
        // packed rows are the one linked-attribute
        // allocation a distinct draw plans, standing
        // into the draw plan whole below.
        if !linked.vertex_bindings.attributes.is_empty() {
            self.linked_attribute_allocs += 1;
            self.linked_attribute_bytes += (linked.vertex_bindings.attributes.len()
                * std::mem::size_of::<PackedAttribute>()) as u64;
        }
        let limits = self.recorder.vertex_limits();
        let fetchable = &mut self.fetchable;
        let recorder = &self.recorder;
        let layout = judge_layout(
            linked
                .vertex_bindings
                .attributes
                .iter()
                .map(|attr| LinkedAttribute {
                    location: attr.location,
                    base_lane: attr.base_lane,
                    fill: std::array::from_fn(|c| {
                        surplus_fill(c, attr.surplus_fill[c].value())
                    }),
                    observed: std::array::from_fn(|c| attr.surplus_fill[c].observed()),
                    int_fetch: attr.int_fetch,
                    guest_components: attr.guest_components,
                }),
            &gxp.attributes,
            limits,
            |format| {
            if let Some((_, answer)) = fetchable.iter().find(|(held, _)| *held == format) {
                return *answer;
            }
            let answer = recorder.vertex_fetchable(format);
                fetchable.push((format, answer));
                answer
            },
        )
        .map_err(|refusal| GuestError::Refused {
            reason: refusal.reason,
            detail: format!("vertex detail {}", refusal.detail),
        })?;
        let geometry = judge_geometry(&layout, gxp.vertex_stride, gxp.vertices.len(), limits)
            .map_err(|refusal| GuestError::Refused {
                reason: refusal.reason,
                detail: format!("geometry detail {}", refusal.detail),
            })?;
        let index_plan = judge_indices(
            gxp.primitive,
            gxp.index_count,
            &gxp.indices,
            gxp.index_u32,
            geometry.vertex_count,
            limits,
        )
        .map_err(|refusal| GuestError::Refused {
            reason: refusal.reason,
            detail: format!(
                "index detail {} max_draw_indexed_index_value {}",
                refusal.detail, limits.max_draw_indexed_index_value
            ),
        })?;
        if index_plan.whole_count == 0 {
            return Err(unsupported("draw assembles no whole primitive"));
        }
        self.recorder.note_indexed_index_checked();
        self.geometry
            .place(
                geometry.packed_bytes,
                layout.stride,
                index_plan.upload_bytes,
                IndexWidth::of(gxp.index_u32),
            )
            .map_err(|refusal| GuestError::Refused {
                reason: refusal.reason,
                detail: format!("geometry ring detail {}", refusal.detail),
            })?;
        // One allocation whole: packed rows, the zero
        // vertex a clamped index fetches, then the whole
        // primitives' indices clamped in place at the
        // guest's own width; recording writes this block
        // into the pass body arena as it stands. A
        // 16-bit spelling names the zero vertex wherever
        // a clamp stands, as the index judgement already
        // refused the count it cannot name.
        let vertex_bytes = geometry.packed_bytes + layout.stride as usize;
        let index_bytes = index_plan.whole_count as usize * index_plan.width.bytes();
        let mut geometry_block = vec![0u8; vertex_bytes + index_bytes];
        pack_into(
            &mut geometry_block[..geometry.packed_bytes],
            &gxp.vertices,
            gxp.vertex_stride as usize,
            &layout,
        );
        clamp_into(
            &mut geometry_block[vertex_bytes..],
            &gxp.indices[..index_bytes],
            index_plan.width,
            geometry.vertex_count,
        );
        self.geometry_allocs += 1;
        self.geometry_bytes += geometry_block.len() as u64;
        let plan_attributes = layout.attributes;
        let geometry_block: std::sync::Arc<[u8]> = geometry_block.into();
        self.geometry_front.insert(
            bucket,
            GEOMETRY_FRONT_CAP,
            GEOMETRY_FRONT_BYTES,
            geometry_block.len() + gxp.vertices.len() + gxp.indices.len(),
            GeometryFront {
                linked: linked.clone(),
                attributes: gxp.attributes.clone(),
                vertices: gxp.vertices.clone(),
                indices: gxp.indices.clone(),
                vertex_stride: gxp.vertex_stride,
                primitive: gxp.primitive,
                index_count: gxp.index_count,
                index_u32: gxp.index_u32,
                plan_attributes: plan_attributes.clone(),
                stride: layout.stride,
                packed_bytes: geometry.packed_bytes,
                upload_bytes: index_plan.upload_bytes,
                geometry: geometry_block.clone(),
                vertex_bytes,
                whole_count: index_plan.whole_count,
                width: index_plan.width,
            },
            |held, entry| {
                std::sync::Arc::ptr_eq(&held.linked, &entry.linked)
                    && std::sync::Arc::ptr_eq(&held.attributes, &entry.attributes)
                    && std::sync::Arc::ptr_eq(&held.vertices, &entry.vertices)
                    && std::sync::Arc::ptr_eq(&held.indices, &entry.indices)
                    && held.vertex_stride == entry.vertex_stride
                    && held.primitive == entry.primitive
                    && held.index_count == entry.index_count
                    && held.index_u32 == entry.index_u32
            },
        );
        Ok((
            plan_attributes,
            layout.stride,
            geometry_block,
            vertex_bytes,
            index_plan.whole_count,
            index_plan.width,
        ))
    }

    fn plan_draw(
        &mut self,
        draw: &GxmDraw,
        context: SceneTransform,
        decision: super::clip::Decision,
        depthless: bool,
        depth_format: DepthFormat,
        samples: u32,
        dest_input: bool,
        ranges: WindowRanges,
        in_chain: bool,
        written: &[(f32, f32, f32, f32)],
        judgement: Option<LinkedJudgement>,
        answer: Option<DestAnswer>,
        timing: &mut PlanTiming,
    ) -> Result<GuestDrawPlan, GuestError> {
        timing.enter(PlanFamily::DrawOther);
        let Some(gxp) = draw.gxp.as_ref() else {
            return Err(unsupported("draw has no guest shader pair"));
        };
        // The fixed-function classification beside the
        // guest pair - MVP or pixel space, the albedo
        // texture, the exposure - spells nothing here:
        // the guest shaders transform and shade, the
        // bound textures ride the pair, and a disabled
        // fragment program writes no colour under the
        // state judgement. A strip, fan, line, point or
        // edge primitive stands expanded or spelled by
        // the pipeline topology, an unknown encoding
        // already refused by name in extraction. None
        // of it may refuse a real title's chain whole.
        // Store windows refuse whole in the eligibility
        // judgement before planning, by name, as on the
        // proven path; nothing here binds a mirror.

        timing.enter(PlanFamily::Link);
        // Shader first, because the destination spelling
        // the link names (a dual-source lowering, a
        // recovered blend, or a read served in place)
        // decides the state judgement below: only an
        // equation the pipeline blends with can refuse
        // for an unspellable factor. The lowering knobs
        // push into the shader crate before linking, as
        // the proven path pushes them.
        let _ = crate::renderer::knobs::gxp_dest_blend_lowering();
        let _ = crate::renderer::knobs::gxp_dest_enabled();
        let device_dual = self.recorder.decision().features.dual_source_blend;
        let written_mask = target_write_mask(
            gxp.blend_state[0],
            gxp.fragment_program_enabled,
            ranges.alpha_single,
            ranges.alpha_fix,
        );
        let raw64 = ranges.colour_kind == ColourKind::Raw64;
        // A draw naming the front link's allocations
        // whole, under the same pass and state words
        // and emission epoch, replays its linked
        // program, dual-source ask and elision whole;
        // anything else prepares its options and asks
        // extraction's judgement beside it below.
        let epoch = vitars_shader::emission_epoch();
        // The link depends on the programs and the
        // scalars derived from the draw, never on the
        // SA or texture-set allocations a title hands
        // fresh to every draw.
        let asked = self.dest_dual(answer, gxp);
        let zero_bias_units = super::facts::zero_bias_units(gxp);
        let dest_multisampled = samples > 1 && self.dest_reads(answer, gxp);
        let bucket = front_hash([
            std::sync::Arc::as_ptr(&gxp.vprog) as *const () as usize as u64,
            std::sync::Arc::as_ptr(&gxp.fprog) as *const () as usize as u64,
            std::sync::Arc::as_ptr(&gxp.fprog_patched_vprog) as *const () as usize as u64,
            std::sync::Arc::as_ptr(&gxp.attributes) as *const () as usize as u64,
            zero_bias_units,
            u64::from(written_mask),
            u64::from(gxp.blend_state[0]),
            u64::from(samples),
            epoch,
            u64::from(asked)
                | u64::from(dest_multisampled) << 1
                | u64::from(device_dual) << 2
                | u64::from(raw64) << 3
                | u64::from(ranges.depth_only) << 4
                | u64::from(ranges.alpha_single) << 5
                | u64::from(gxp.fragment_program_enabled) << 6,
        ]);
        let front = self
            .link_front
            .find(bucket, |front| {
                std::sync::Arc::ptr_eq(&front.vprog, &gxp.vprog)
                    && std::sync::Arc::ptr_eq(&front.fprog, &gxp.fprog)
                    && std::sync::Arc::ptr_eq(&front.patched, &gxp.fprog_patched_vprog)
                    && std::sync::Arc::ptr_eq(&front.attributes, &gxp.attributes)
                    && front.asked == asked
                    && front.zero_bias_units == zero_bias_units
                    && front.dest_multisampled == dest_multisampled
                    && front.written_mask == written_mask
                    && front.device_dual == device_dual
                    && front.raw64 == raw64
                    && front.depth_only == ranges.depth_only
                    && front.alpha_single == ranges.alpha_single
                    && front.blend_mask == gxp.blend_state[0]
                    && front.fragment_enabled == gxp.fragment_program_enabled
                    && front.samples == samples
                    && front.epoch == epoch
            })
            .map(|front| (front.linked.clone(), front.asked, front.fragment_elided));
        let (linked, asked, fragment_elided) = match front {
            Some(body) => {
                self.link_front_hits += 1;
                body
            }
            None => {
                self.link_front_misses += 1;
                // Extraction's judgement carries the
                // spelling it linked under whole where
                // it spells this draw's attributes; a
                // draw extraction never judged, or a
                // judgement over another layout, asks
                // the one spelling memo beside it
                // instead of collecting the list a draw
                // to compare it.
                let guest_attrs = match judgement
                    .as_ref()
                    .and_then(|judgement| judgement.guest_attrs_for(gxp))
                {
                    Some(spelled) => {
                        self.guest_attr_shared += 1;
                        spelled
                    }
                    None => {
                        let (spelled, shared) = guest_attr_spelling(gxp);
                        if shared {
                            self.guest_attr_shared += 1;
                        } else if !spelled.is_empty() {
                            self.guest_attr_allocs += 1;
                            self.guest_attr_bytes += (spelled.len()
                                * std::mem::size_of::<(u32, u8, u8)>())
                                as u64;
                        }
                        spelled
                    }
                };
                let options = vitars_shader::LinkOptions {
                    // A linear destination read blends from
                    // the second source in the unit, with no
                    // pass split or attachment read; a
                    // multisampled read names its sample.
                    dual_source: dual_source_asked(asked, device_dual, raw64)
                        && !ranges.depth_only,
                    dest_multisampled,
                    guest_attrs,
                    colour_output_masked_off: ranges.depth_only || written_mask == 0,
                    raw64_output: raw64 && !ranges.depth_only,
                    alpha_to_red: ranges.alpha_single && !ranges.depth_only,
                    zero_bias_units,
                    patched_against: (!gxp.fprog_patched_vprog.is_empty())
                        .then(|| gxp.fprog_patched_vprog.clone()),
                    ..Default::default()
                };
                // Extraction's judgement answers whole
                // where this draw's spelling matches it
                // arm for arm; a spelling that differs
                // (a depth-only pass, an alpha target
                // writing no stored channel) judges its
                // own link beside it, so the program
                // planned is the program this spelling
                // always linked.
                let judgement = match judgement {
                    Some(judgement)
                        if judgement.matches(&options) && judgement.linked().is_some() =>
                    {
                        self.link_shared += 1;
                        judgement
                    }
                    _ => {
                        self.link_judgements += 1;
                        linked_judgement(&gxp.vprog, &gxp.fprog, options)
                    }
                };
                let linked = judgement
                    .linked()
                    .ok_or_else(|| GuestError::Refused {
                        reason: IneligibleReason::LinkFailed,
                        detail: format!(
                            "{:?}",
                            judgement.error().expect("link refusal stands")
                        ),
                    })?
                    .clone();
                let fragment_elided =
                    judgement.fragment_elided(ranges.depth_only, written_mask);
                // An arm flipping under the link stands
                // the entry nowhere: the spelling it
                // produced names neither epoch whole.
                if vitars_shader::emission_epoch() == epoch {
                    self.link_front.insert(
                        bucket,
                        LINK_FRONT_CAP,
                        usize::MAX,
                        0,
                        LinkFront {
                            vprog: gxp.vprog.clone(),
                            fprog: gxp.fprog.clone(),
                            patched: gxp.fprog_patched_vprog.clone(),
                            attributes: gxp.attributes.clone(),
                            asked,
                            zero_bias_units,
                            dest_multisampled,
                            written_mask,
                            device_dual,
                            raw64,
                            depth_only: ranges.depth_only,
                            alpha_single: ranges.alpha_single,
                            blend_mask: gxp.blend_state[0],
                            fragment_enabled: gxp.fragment_program_enabled,
                            samples,
                            epoch,
                            fragment_elided,
                            linked: linked.clone(),
                        },
                        |held, entry| {
                            std::sync::Arc::ptr_eq(&held.vprog, &entry.vprog)
                                && std::sync::Arc::ptr_eq(&held.fprog, &entry.fprog)
                                && std::sync::Arc::ptr_eq(&held.patched, &entry.patched)
                                && std::sync::Arc::ptr_eq(&held.attributes, &entry.attributes)
                                && held.asked == entry.asked
                                && held.zero_bias_units == entry.zero_bias_units
                                && held.dest_multisampled == entry.dest_multisampled
                                && held.written_mask == entry.written_mask
                                && held.device_dual == entry.device_dual
                                && held.raw64 == entry.raw64
                                && held.depth_only == entry.depth_only
                                && held.alpha_single == entry.alpha_single
                                && held.blend_mask == entry.blend_mask
                                && held.fragment_enabled == entry.fragment_enabled
                                && held.samples == entry.samples
                                && held.epoch == entry.epoch
                        },
                    );
                }
                (linked, asked, fragment_elided)
            }
        };
        timing.resume(PlanFamily::DrawOther);
        // Sampler counts against the device's descriptor
        // limits whole: a stage past its per-stage count,
        // or both stages past the set's, refuses by family
        // rather than building a layout the device cannot
        // bind. A destination copy stands one more sampled
        // image in the fragment stage beside the pairs, in
        // its own set, and counts against the stage limit
        // whole. A fragment unit past the clip block's
        // bias lanes has no lane to spell its bias in.
        let needs_dest = linked.reads_dest_color && !fragment_elided;
        let dest_sampled = needs_dest && !dest_input;
        let limits = self.recorder.sampler_limits();
        let fragment_samplers = linked.fragment_bindings.samplers.len() as u32;
        let vertex_samplers = linked.vertex_bindings.samplers.len() as u32;
        if !sampler_counts_stand(
            fragment_samplers,
            vertex_samplers,
            dest_sampled,
            limits,
        ) {
            return Err(GuestError::Refused {
                reason: IneligibleReason::ResourceLimit,
                detail: format!(
                    "samplers fragment {fragment_samplers} vertex {vertex_samplers} \
                     per-stage {} set {} dest-sampled {} stage-sampled {}",
                    limits.0,
                    limits.2,
                    u32::from(dest_sampled),
                    limits.1
                ),
            });
        }
        if dest_sampled {
            self.recorder.note_dest_sampled_checked();
        }
        // A fragment unit past the clip block's bias
        // lanes samples at no bias, as the proven block
        // spells it: the lane is dropped, never a refusal.
        // The destination verdicts by name. A reader the
        // gate denied (multisampled, the opt-out knob, a
        // format or limit short of the in-place spelling)
        // takes the copy split, where the device serves
        // the copy whole at this sample count; where it
        // cannot, the destination family refuses by name
        // rather than reading a guessed surface.
        judge_destination(&DestVerdict {
            depth_only: ranges.depth_only,
            reads_dest: linked.reads_dest_color,
            fragment_elided,
            dual_source: linked.dual_source,
            device_dual_source: device_dual,
            samples,
            device_sample_rate_shading: self.recorder.sample_rate_shading(),
            dest_input,
            colour_samples_and_transfers: self
                .recorder
                .colour_samples_and_transfers(ranges.colour_kind),
        })
        .map_err(|refusal| GuestError::Refused {
            reason: refusal.reason,
            detail: format!("destination detail {}", refusal.detail),
        })?;
        if needs_dest
            && !dest_input
            && !self.recorder.dest_copy_offered(ranges.colour_kind, samples)
        {
            return Err(GuestError::Refused {
                reason: IneligibleReason::DestinationBlend,
                detail: format!(
                    "colour format does not copy a destination read at {samples} samples"
                ),
            });
        }
        timing.enter(PlanFamily::Window);
        // Memory windows whole, per stage in bind order:
        // a window over this scene's own colour or depth
        // surface reads pixels the GPU holds, not the
        // captured bytes, and no fill can supply a pass
        // still in flight, so it refuses by name; a window
        // over an earlier retained depth plane refuses the
        // same way, no colour copy spelling those bytes;
        // a window over an earlier retained colour surface
        // fills from that image, the tight rows it meets
        // copying into the packed block in record order
        // where the captured bytes stand stale. A set
        // naming a window off the word grid cannot promise
        // a copy's destination alignment, so its windows
        // keep the refusal whole where one meets a
        // surface. Then the block judges and packs beside
        // the SA bank it binds with, and each fill lands
        // at its window's packed placement, clipped to
        // the bytes packing landed.
        // The blocks and lists below stand in pooled
        // shells whole, as the reference shape copies
        // its uniforms through standing ring buffers
        // instead of gathering a heap block a draw
        // afresh: a finished pass returns a plan's
        // blocks, placements and fills at its reclaim,
        // and planning returns the captured lists and
        // addresses it spent beside a refusal it named.
        let mut windows: [Option<super::guest_window::WindowBlock>; 2] = [None, None];
        let mut window_fills = if linked.vertex_bindings.mem_windows.is_empty()
            && linked.fragment_bindings.mem_windows.is_empty()
        {
            Vec::new()
        } else {
            self.recorder.take_window_fill_shell()
        };
        let mut fill_pricing = PlanListPricing::default();
        for (stage, spec, captured) in [
            (0u32, &linked.vertex_bindings.mem_windows, &gxp.mem_windows),
            (
                1,
                &linked.fragment_bindings.mem_windows,
                &gxp.frag_mem_windows,
            ),
        ] {
            if spec.is_empty() {
                continue;
            }
            let set_aligned = captured.iter().all(|window| window.0 % 4 == 0);
            let mut fills = self.recorder.take_window_outer_shell(captured.len());
            let mut refusal: Option<GuestError> = None;
            'gather: for window in captured {
                let own = window_meets(window, ranges.colour.0, ranges.colour.1)
                    || ranges
                        .depth
                        .iter()
                        .any(|&(addr, bytes)| window_meets(window, addr, bytes));
                if own {
                    refusal = Some(GuestError::Refused {
                        reason: IneligibleReason::MemoryWindow,
                        detail: format!(
                            "stage {stage} window {:#x}+{} overlaps own target {:#x} \
                             depth {:#x} stencil {:#x}",
                            window.0,
                            window.1.len(),
                            ranges.colour.0,
                            ranges.depth[0].0,
                            ranges.depth[1].0
                        ),
                    });
                    break 'gather;
                }
                if self
                    .recorder
                    .guest_range_meets_retained_depth(window.0, window.1.len() as u64)
                {
                    refusal = Some(GuestError::Refused {
                        reason: IneligibleReason::MemoryWindow,
                        detail: format!(
                            "stage {stage} window {:#x}+{} overlaps earlier depth surface",
                            window.0,
                            window.1.len()
                        ),
                    });
                    break 'gather;
                }
                let mut copies = self.recorder.take_window_captured_shell();
                if let Err(refusal_) =
                    self.recorder
                        .guest_window_fills(window.0, window.1.len() as u64, &mut copies)
                {
                    refusal = Some(GuestError::Refused {
                        reason: refusal_.reason,
                        detail: format!("stage {stage} {}", refusal_.detail),
                    });
                    fills.push(copies);
                    break 'gather;
                }
                if !copies.is_empty() && !set_aligned {
                    refusal = Some(GuestError::Refused {
                        reason: IneligibleReason::MemoryWindow,
                        detail: format!(
                            "stage {stage} window set names a window off the word grid                              over a retained surface"
                        ),
                    });
                    fills.push(copies);
                    break 'gather;
                }
                fills.push(copies);
            }
            if let Some(refusal) = refusal {
                self.recorder.return_window_outer_shell(fills);
                self.recorder.note_window_list_pricing(fill_pricing);
                return Err(refusal);
            }
            let extents = if vitars_shader::module::mem_window_per_draw(spec) {
                let mut addrs = self.recorder.take_window_addr_shell(captured.len());
                addrs.extend(captured.iter().map(|(addr, _)| *addr));
                let extents = vitars_shader::reach::per_draw_extents(
                    &gxp.fprog,
                    spec,
                    &gxp.frag_sa,
                    &addrs,
                    ranges.extent,
                );
                self.recorder.return_window_addr_shell(addrs);
                Some(extents)
            } else {
                None
            };
            let mut shells = self.recorder.take_window_shells();
            let mut pricing = PlanListPricing::default();
            let block = judge_windows_into(
                stage,
                spec,
                captured,
                extents.as_deref(),
                self.recorder.window_limits(),
                &mut shells,
                &mut pricing,
            );
            self.recorder.note_window_list_pricing(pricing);
            self.recorder.return_window_shells(shells);
            let block = match block {
                Ok(block) => block,
                Err(refusal) => {
                    self.recorder.return_window_outer_shell(fills);
                    self.recorder.note_window_list_pricing(fill_pricing);
                    return Err(GuestError::Refused {
                        reason: refusal.reason,
                        detail: refusal.detail,
                    });
                }
            };
            if let Some(block) = &block {
                'expand: for (copies, &(data, packed)) in fills.iter().zip(&block.data) {
                    for (key, copy) in copies {
                        // Only the bytes packing landed are
                        // readable in this block: a capture
                        // longer than its declared or
                        // per-draw window clips here, row by
                        // row, a clipped texel refusing.
                        let guest_bpp = guest_bytes_per_pixel(key.format).unwrap_or(4) as u64;
                        let pitch = u64::from(copy.row_pitch_px) * guest_bpp;
                        for row in 0..copy.rows {
                            let start = copy.dst + u64::from(row) * pitch;
                            let end = (start + u64::from(copy.width) * guest_bpp).min(packed);
                            if start >= end {
                                continue;
                            }
                            if !(end - start).is_multiple_of(guest_bpp)
                                || !(data + start).is_multiple_of(4)
                            {
                                refusal = Some(GuestError::Refused {
                                    reason: IneligibleReason::MemoryWindow,
                                    detail: format!(
                                        "stage {stage} window fill clips a texel at                                          retained surface {:#x}",
                                        key.addr
                                    ),
                                });
                                break 'expand;
                            }
                            fill_pricing.push(
                                &mut window_fills,
                                GuestWindowFill {
                                    key: *key,
                                    stage,
                                    x: copy.x,
                                    y: copy.y + row,
                                    width: ((end - start) / guest_bpp) as u32,
                                    rows: 1,
                                    dst: data + start,
                                    row_pitch_px: copy.row_pitch_px,
                                },
                            );
                        }
                    }
                }
            }
            self.recorder.return_window_outer_shell(fills);
            if let Some(refusal) = refusal {
                self.recorder.note_window_list_pricing(fill_pricing);
                return Err(refusal);
            }
            windows[stage as usize] = block;
        }
        self.recorder.note_window_list_pricing(fill_pricing);
        let [vert_window, frag_window] = windows;
        timing.enter(PlanFamily::Shape);
        // Words, state and the clip pair key judge
        // from the shape alone, so a draw naming the
        // standing shape whole replays all three
        // answers beside each other instead of paying
        // each judgement a draw. The binding layout
        // beside them stood computed and dropped
        // whole here - four lists a draw spelling a
        // shape the recorder judges at its own site -
        // and stands nowhere now.
        let device = ShaderDevice::from(self.recorder.decision().features);
        let spelling = Spelling::judge(
            device,
            fragment_elided,
            DestInput::judge(needs_dest, dest_input, samples),
        );
        let guest_state = GuestState {
            blend_state: gxp.blend_state,
            fragment_enabled: gxp.fragment_program_enabled,
            depth_write: gxp.depth_write,
            depth_func: gxp.depth_func,
            depth_bias: gxp.depth_bias,
            cull_mode: gxp.cull_mode,
            primitive: gxp.primitive,
            stencil: gxp.stencil,
            two_sided: gxp.two_sided,
        };
        // State judges against the scene's attachments
        // and the destination spelling the link named;
        // the recorder spells exactly this.
        let scene_state = SceneState {
            colour: ranges.colour_kind,
            alpha_single: ranges.alpha_single,
            alpha_fix: ranges.alpha_fix,
            depth_format,
            depth_only: ranges.depth_only,
            depthless,
            dual_source: linked.dual_source,
            dest_blend: dest_blend_of(linked.dest_blend),
            device_depth_clamp: self.recorder.decision().features.depth_clamp,
        };
        let dual_pair = device_dual && asked;
        let bucket = front_hash([
            std::sync::Arc::as_ptr(&linked) as *const () as usize as u64,
            std::sync::Arc::as_ptr(&gxp.vprog) as *const () as usize as u64,
            u64::from(guest_state.depth_func),
            u64::from(guest_state.stencil[0]),
            u64::from(guest_state.primitive),
        ]);
        let front = self
            .shape_front
            .find(bucket, |front| {
                front.matches(
                    &linked,
                    gxp,
                    &guest_state,
                    &scene_state,
                    spelling,
                    device,
                    dual_pair,
                )
            })
            .map(|front| (front.words.clone(), front.state, front.pair_key));
        let (words, state, pair_key) = match front {
            Some(body) => {
                self.shape_front_hits += 1;
                body
            }
            None => {
                self.shape_front_misses += 1;
                let words = self
                    .modules
                    .words_linked(
                        ProgramIdentity {
                            vertex_hash: linked.vertex_hash,
                            fragment_hash: linked.fragment_hash,
                        },
                        &linked,
                        spelling,
                        device,
                    )
                    .map_err(|why| GuestError::Refused {
                        reason: why.family(),
                        detail: why.detail(),
                    })?;
                let state = judge_state(&guest_state, &scene_state).map_err(|refusal| {
                    GuestError::Refused {
                        reason: refusal.reason,
                        detail: format!("state detail {}", refusal.detail),
                    }
                })?;
                let pair_key = self.clip.pair_key(gxp, dual_pair);
                self.shape_front.insert(
                    bucket,
                    SHAPE_FRONT_CAP,
                    usize::MAX,
                    0,
                    ShapeFront {
                        linked: linked.clone(),
                        vprog: gxp.vprog.clone(),
                        fprog: gxp.fprog.clone(),
                        patched: gxp.fprog_patched_vprog.clone(),
                        guest: guest_state,
                        scene: scene_state,
                        spelling,
                        device,
                        dual_pair,
                        words: words.clone(),
                        state,
                        pair_key,
                    },
                    |held, entry| held.same_key(entry),
                );
                (words, state, pair_key)
            }
        };
        if state.blend.is_none() && !ranges.depth_only {
            return Err(unsupported("state has no blend attachment"));
        }

        timing.resume(PlanFamily::DrawOther);
        // Transform: viewport, scissor and clip factors.
        // The recorded viewport stands judged whole
        // against the opened device's limits at the
        // scene's scale; past them the draw refuses
        // under the viewport family extraction names,
        // with the limits beside the registers.
        let transform = judge_transform(
            context,
            &GuestGeometry {
                viewport_enable: draw.viewport_enable,
                viewport: draw.viewport,
                region_clip: draw.region_clip,
            },
        )
        .map_err(|why| match why {
            TransformRefusal::ViewportOutOfBounds { detail } => GuestError::Refused {
                reason: IneligibleReason::Viewport,
                detail: format!(
                    "viewport detail {detail} registers {:?} scale {} limits {:?}",
                    draw.viewport, context.scale, context.viewport_limits
                ),
            },
            TransformRefusal::NoTarget => unsupported("viewport does not spell"),
        })?;
        self.recorder.note_viewport_checked();
        let (clip, fit) = self.clip.feed(
            &decision,
            pair_key,
            draw.viewport_enable != SCE_GXM_VIEWPORT_DISABLED,
            transform.clip,
        );

        timing.enter(PlanFamily::Geometry);
        // Vertex: layout, geometry, indices, ring
        // placement. Every linked attribute fetches in
        // the guest's own format where the device fetches
        // it whole, and keeps the repacked lane where it
        // cannot or where a surplus lane's fill is not
        // the fetch's; the fill and its observation are
        // the linker's, under the fill knob. A draw
        // naming the front geometry's allocations whole
        // replays its one geometry block; the ring
        // placement still stands its own.
        let (plan_attributes, stride, geometry, vertex_bytes, index_count, index_width) =
            self.pack_geometry(&linked, gxp)?;

        timing.resume(PlanFamily::DrawOther);
        // Textures, a stage at a time in pair order:
        // descriptor and sampler judged, staging placed,
        // texels exact. The vertex fetch reads level 0
        // whole, so no bias lane stands for it; each
        // fragment unit's bias rides its clip-block lane
        // below.
        // This draw's writable rectangle for its
        // self-window bindings: its viewport, narrowed
        // by an OUTSIDE region clip where one stands,
        // as the proven judgement narrows it.
        let scale = transform.context.scale.max(1) as f32;
        let mut reader = (
            transform.viewport[0] / scale,
            transform.viewport[1] / scale,
            transform.viewport[2] / scale,
            transform.viewport[3] / scale,
        );
        if draw.region_clip.mode & 0xC000_0000 == RegionClip::OUTSIDE
            && let Some((x, y, width, height)) =
                draw.region_clip.rect_in(ranges.extent.0, ranges.extent.1)
        {
            let left = reader.0.max(x as f32);
            let top = reader.1.max(y as f32);
            let right = (reader.0 + reader.2).min((x + width) as f32);
            let bottom = (reader.1 + reader.3).min((y + height) as f32);
            reader = (left, top, (right - left).max(0.0), (bottom - top).max(0.0));
        }
        let self_read = SelfRead { written, reader };
        timing.enter(PlanFamily::Texture);
        let fragment_textures = self.plan_samplers(
            &linked.fragment_bindings.samplers,
            &gxp.textures,
            ranges,
            in_chain,
            &self_read,
        )?;
        let vertex_textures = self.plan_samplers(
            &linked.vertex_bindings.samplers,
            &gxp.vertex_textures,
            ranges,
            in_chain,
            &self_read,
        )?;

        timing.enter(PlanFamily::Uniform);
        // Uniforms: SA banks judged and placed, carried
        // by reference at the range their declared lanes
        // bind; the clip block beside them. The ring
        // places every draw in the same order, so its
        // refusal stands per draw, and recording pads
        // or truncates each bank at its arena write
        // instead of planning allocating a padded copy
        // of bytes that move every draw.
        // The opened device's own uniform range and
        // alignments whole: a fixed range carries a bank
        // a narrower device refuses, and a fixed
        // alignment misplaces every block on a wider
        // one and pads every slot on a narrower one.
        let uniform_limits = self.recorder.uniform_limits();
        let place_bank = |stage: SaStage,
                          lanes: u32,
                          uniforms: &mut UniformRing|
         -> Result<bool, GuestError> {
            let Some(shape) =
                judge_sa(stage, lanes, uniform_limits).map_err(|refusal| GuestError::Refused {
                    reason: refusal.reason,
                    detail: format!("uniform detail {}", refusal.detail),
                })?
            else {
                return Ok(false);
            };
            uniforms
                .place(shape.range, uniform_limits.uniform_align())
                .map_err(|refusal| GuestError::Refused {
                    reason: refusal.reason,
                    detail: format!("uniform ring detail {}", refusal.detail),
                })?;
            Ok(true)
        };
        let vert_lanes = linked.vertex_bindings.sa_lane_count;
        let frag_lanes = linked.fragment_bindings.sa_lane_count;
        let vert_placed = place_bank(SaStage::Vertex, vert_lanes, &mut self.uniforms)?;
        let frag_placed = place_bank(SaStage::Fragment, frag_lanes, &mut self.uniforms)?;
        for block in [&vert_window, &frag_window].into_iter().flatten() {
            // A storage window stands at the storage
            // alignment, a uniform one at the uniform
            // alignment, as the kind it binds spells.
            let align = if block.storage {
                uniform_limits.storage_align()
            } else {
                uniform_limits.uniform_align()
            };
            self.uniforms
                .place(block.bytes.len() as u64, align)
                .map_err(|refusal| GuestError::Refused {
                    reason: refusal.reason,
                    detail: format!("window ring detail {}", refusal.detail),
                })?;
        }
        self.uniforms
            .place(112, uniform_limits.uniform_align())
            .map_err(|refusal| GuestError::Refused {
                reason: refusal.reason,
                detail: format!("clip block detail {}", refusal.detail),
            })?;
        let bank = |placed: bool, lanes: u32, bytes: &std::sync::Arc<[u8]>| SaBank {
            bytes: if placed {
                bytes.clone()
            } else {
                std::sync::Arc::from([])
            },
            range: if placed { sa_range(lanes) } else { 0 },
        };
        let vert_sa = bank(vert_placed, vert_lanes, &gxp.vert_sa);
        let frag_sa = bank(frag_placed, frag_lanes, &gxp.frag_sa);
        self.uniform_banks_carried += u64::from(vert_placed) + u64::from(frag_placed);

        // The clip block the fixup reads: range with the
        // measured sign word, fit with the depth encoding
        // and mapping, vp with the y sense and window
        // factors, and the samplers' LOD biases.
        let mut lanes: [f32; 28] = [
            0.0,
            1.0,
            clip.w_sign,
            3.0,
            fit.a,
            fit.c,
            clip.depth_scale,
            clip.depth_offset,
            clip.y_sense,
            if clip.window.is_some() { 1.0 } else { 0.0 },
            clip.window.map_or(0.0, |window| window[0]),
            clip.window.map_or(0.0, |window| window[1]),
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ];
        // Each bound fragment unit's bias in its own lane,
        // every binding spelling it in order so a unit
        // bound twice stands at its last bias, as the
        // proven block spells it.
        for bound in gxp.textures.iter() {
            if bound.unit < 16 {
                lanes[12 + bound.unit as usize] = bound.lod_bias;
            }
        }
        let mut clip_block = [0u8; 112];
        for (at, lane) in lanes.iter().enumerate() {
            clip_block[at * 4..at * 4 + 4].copy_from_slice(&lane.to_le_bytes());
        }

        timing.resume(PlanFamily::DrawOther);
        Ok(GuestDrawPlan {
            words,
            attributes: plan_attributes,
            stride,
            geometry,
            vertex_bytes,
            index_count,
            index_width,
            vert_sa,
            frag_sa,
            vert_window,
            frag_window,
            window_fills,
            clip_block,
            fragment_textures,
            vertex_textures,
            viewport: transform.viewport,
            scissor: transform.scissor,
            state,
            topology: topology(gxp.primitive),
            needs_dest,
            dual_source: linked.dual_source,
            fragment_elided,
        })
    }
}

#[cfg(test)]
#[path = "guest_window_test.rs"]
mod window_tests;

#[cfg(test)]
#[path = "guest_attribute_test.rs"]
mod attribute_tests;
#[cfg(test)]
#[path = "guest_chain_test.rs"]
mod chain_tests;
#[cfg(test)]
#[path = "guest_convert_test.rs"]
mod convert_tests;
#[cfg(test)]
#[path = "guest_cube_test.rs"]
mod cube_tests;
#[cfg(test)]
#[path = "guest_depth_test.rs"]
mod depth_tests;
#[cfg(test)]
#[path = "guest_depth_window_test.rs"]
mod depth_window_tests;
#[cfg(test)]
#[path = "guest_dest_test.rs"]
mod dest_tests;
#[cfg(test)]
#[path = "guest_retained_test.rs"]
mod retained_tests;
#[cfg(test)]
#[path = "guest_sampler_test.rs"]
mod sampler_tests;
#[cfg(test)]
#[path = "guest_seed_test.rs"]
mod seed_tests;
#[cfg(test)]
#[path = "guest_upload_test.rs"]
mod upload_tests;
#[cfg(test)]
#[path = "guest_verdict_test.rs"]
mod verdict_tests;

#[cfg(test)]
#[path = "guest_test.rs"]
mod tests;
