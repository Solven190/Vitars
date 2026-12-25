//! Real recompiled GXM scene draws on direct Vulkan pipelines.
//!
//! This is the first slice that rasterises a guest scene with the guest's
//! own recompiled shaders on the direct path, rather than presenting a
//! picture the software oracle or wgpu already drew. It is deliberately
//! strict: a scene is drawn whole, through Vulkan pipelines built from
//! the linked GXP pair, or not at all. Anything this slice cannot
//! reproduce exactly is named by [`IneligibleReason`] and the caller
//! falls back whole-frame, so a partial or approximated scene can never
//! reach the screen. By default the Android loop
//! draws an eligible frame - one scene, or a chain whose later
//! passes sample or compose onto earlier targets - through this
//! renderer and presents the last target read back here as its
//! picture; intermediate targets stay GPU-resident in retained
//! images a later pass composes onto or samples directly, and
//! only the final picture and small writebacks cross to the
//! CPU. Every other frame keeps the whole-frame software
//! picture. Colour targets and depth-stencil surfaces are both
//! retained across frames, so a pass composing onto an earlier
//! target and a pass loading an earlier depth hand-off start
//! from what the guest left there, not from a clear. A later
//! pass sampling an earlier depth or stencil plane by its exact
//! guest descriptor samples the retained surface converted to
//! the format that descriptor declares, never the guest bytes
//! the GPU never wrote. A small FORCE_STORE surface in an
//! established linear format is also read back for the caller
//! to write into guest memory, under the same texel cap the
//! colour writeback uses, so a title reading its depth or
//! stencil on the CPU finds what the GPU stored; a
//! multisampled store expands per sample into the stored
//! grid its guest planes hold. A target the
//! guest created multisampled (2x or 4x) whose colour surface
//! stores the downscale resolve rasterises into multisampled
//! colour and depth attachments at exactly that count and
//! resolves into the retained image; a composition load seeds
//! every sample with the retained colour first, so uncovered
//! texels keep it. A multisampled surface storing raw samples
//! keeps them at the stored extent - 2x2 texels a raster texel
//! at 4x, 2x1 at 2x - in its retained image, expanded per
//! sample after the pass and contracted back on a composition
//! load, so a later descriptor sampling the raw grid binds it
//! exactly; a depth hand-off or sampled-depth retention under
//! multisampling retains the per-sample depth image keyed by
//! its sample count. A draw sampling a window of its own
//! pass's target converts that window out of the attachment:
//! as the pass found it where the window lies under the
//! reader or nothing wrote it, live in a cut before the reader
//! where an earlier draw wrote it, and an earlier surface's
//! answer stands where the pass neither wrote nor covers it.
//! Guest-memory windows bind as the
//! wgpu chain binds them - header vec4s plus the captured
//! bytes, uniform or read-only storage as the linked module
//! declares, per-draw extents for a fragment set no static
//! reach bounds, and a window over an earlier identity or
//! raw64 surface filled from that surface on the GPU - and
//! vertex samplers
//! bind in set 2 after the fragment pairs. A fragment
//! program that reads the destination colour linearly
//! blends from a second source in the ROP where the device
//! offers it, as the wgpu chain lowers it; any other such
//! program reads the colour attachment as an input
//! attachment in place, under a by-region self-dependency,
//! where the shape allows it - single-sample, a blending
//! colour kind - and splits the pass for a whole-attachment
//! copy bound at set 3 binding 1 where it does not. An ALU
//! blend the linker recovered as pipeline state blends
//! through the ROP instead.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use ash::vk;
use vitars_platform::gpu::{
    DrawSpace, GxmDraw, GxmTexture, GxpAttr, GxpRecompile, GxpTex, RenderScene, RttTarget,
    SCE_GXM_VIEWPORT_DISABLED, TexelSeam, Texels, TexelsWeak, TextureIdentityCounts,
};

use crate::gpu_state::{self_window_sampling, self_window_scene_start};
use crate::gxm::{
    ClipStats, DEPTH_FIT_RECIP_W, NegW, ZFix, attr_fill, average_rgba8, build_mip_chain_into,
    draw_dual_source, float_mips_declared, fragment_has_dual_plan, fragment_reads_dest,
    fragment_window_dependent,
    guest_chain_selected, guest_levels_rule, guest_mip_bytes, gxp_attr_interface_fold,
    gxp_guest_attr_spec, gxm_viewport_depth,
    inject_clip_fixup, measure_clip, mip_chain_cap, mips_for_texture, read_attr_component,
};

use super::draw::{
    check_target_extent, create_image, create_image_layers, create_image_layers_mutable,
    create_image_mutable,
    create_image_samples, host_buffer, wgsl_to_spirv,
};
use super::{Device, VulkanError};

/// Why a scene was not drawn on direct Vulkan. Every variant is a
/// whole-scene refusal: the caller falls back to the software picture
/// for the frame, never to a partial draw.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IneligibleReason {
    /// The scene names no colour target to draw into.
    NoTarget,

    /// The target's multisample mode has no exact spelling
    /// here: an unknown mode, a count this device cannot
    /// attach or sample per-sample, or a depth load naming
    /// a surface retained at another sample count.
    TargetMsaa,
    /// The scene loads, stores or samples depth-stencil, but
    /// this device cannot transfer or sample the chosen depth
    /// format, so the surface cannot be retained exactly.
    DepthLoad,
    /// A draw carries no recompiled guest shader pair.
    DrawWithoutGxp,
    /// A draw is not a triangle-family primitive.
    Primitive,
    /// A draw's guest-memory windows cannot bind exactly: the
    /// capture and the link disagree on their count, the block
    /// past a device limit, or a window naming a surface this
    /// frame rendered whose bytes no fill here can supply.
    MemoryWindow,
    /// A fragment program stores to guest memory.
    StoreWindow,
    /// A vertex sampler binding has no exact spelling here,
    /// as a fragment one under [`Self::Texture`].
    VertexSampler,
    /// A fragment program reads the destination colour on a
    /// device whose colour format cannot be sampled or copied
    /// into, so no exact destination copy can be bound.
    DestinationBlend,
    /// The guest shader pair does not link under this slice's options.
    LinkFailed,
    /// The linked module has no clip position to fix up.
    ClipFixup,
    /// A vertex attribute cannot be fed exactly as linked.
    Attribute,
    /// The index buffer does not name whole triangles in range.
    Index,
    /// A bound texture is not a 2D or cube image in a texel
    /// seam this slice uploads, its shape disagrees with the
    /// sampler that reads it, it samples the scene's own
    /// colour or depth target, or it names an earlier depth
    /// or stencil plane inexactly.
    Texture,
    /// A sampler state has no exact Vulkan spelling here.
    SamplerState,
    /// A blend factor or function has no exact Vulkan spelling here.
    BlendState,
    /// A stencil state needs a stencil attachment this device lacks.
    StencilState,
    /// The viewport rectangle passes every device's bounds.
    Viewport,
    /// A diagnostic knob would change the wgpu picture this path is
    /// measured against, so the scene stays on that path.
    DiagnosticKnob,
    /// The scene exceeds a device limit or a cache bound.
    ResourceLimit,
    /// A multi-scene chain carries a pass no exact skip
    /// serves, presents a surface no drawn pass wrote, or
    /// overlaps an earlier target in a shape the standing
    /// overlay cannot seed exactly: composition state this
    /// renderer does not preserve.
    ChainShape,
}

impl IneligibleReason {
    /// Every reason, in refusal-count order.
    pub(super) const ALL: [Self; 21] = [
        Self::NoTarget,
        Self::TargetMsaa,
        Self::DepthLoad,
        Self::DrawWithoutGxp,
        Self::Primitive,
        Self::MemoryWindow,
        Self::StoreWindow,
        Self::VertexSampler,
        Self::DestinationBlend,
        Self::LinkFailed,
        Self::ClipFixup,
        Self::Attribute,
        Self::Index,
        Self::Texture,
        Self::SamplerState,
        Self::BlendState,
        Self::StencilState,
        Self::Viewport,
        Self::DiagnosticKnob,
        Self::ResourceLimit,
        Self::ChainShape,
    ];

    /// This reason's slot in a refusal count.
    pub(super) fn index(self) -> usize {
        Self::ALL
            .iter()
            .position(|reason| *reason == self)
            .unwrap_or(Self::ALL.len())
    }

    /// Stable short name for bounded once-per-reason logging.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::NoTarget => "no colour target",
            Self::TargetMsaa => "target msaa",
            Self::DepthLoad => "depth transfer",
            Self::DrawWithoutGxp => "draw without gxp",
            Self::Primitive => "primitive",
            Self::MemoryWindow => "memory window",
            Self::StoreWindow => "store window",
            Self::VertexSampler => "vertex sampler",
            Self::DestinationBlend => "destination blend",
            Self::LinkFailed => "link failed",
            Self::ClipFixup => "clip fixup",
            Self::Attribute => "attribute",
            Self::Index => "index",
            Self::Texture => "texture",
            Self::SamplerState => "sampler state",
            Self::BlendState => "blend state",
            Self::StencilState => "stencil state",
            Self::Viewport => "viewport",
            Self::DiagnosticKnob => "diagnostic knob",
            Self::ResourceLimit => "resource limit",
            Self::ChainShape => "chain shape",
        }
    }
}

/// One chain target: its guest colour address and extent, with
/// attachment bytes in tight rows only where the CPU needs
/// them. The caller presents the last one and writes the
/// small ones back to guest memory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GxmChainTarget {
    pub data_addr: u32,
    pub width: u32,
    pub height: u32,
    pub stride_px: u32,
    pub format: u32,
    pub gamma: bool,
    /// The surface stores raw multisamples in guest
    /// memory at the stored extent, not the resolved
    /// picture `width` x `height` names: `rgba` is that
    /// resolved picture for presentation, never bytes a
    /// writeback may land in the raw sample grid.
    pub raw_msaa: bool,
    /// Attachment bytes, tight rows: RGBA8, RGBA16F halves or
    /// raw64 register words by the surface's kind. Filled for
    /// the final target and for a latest target a small
    /// writeback could name; empty for every other pass,
    /// whose colour stayed in its retained GPU image.
    pub rgba: Arc<[u8]>,
    /// Stored depth-stencil surfaces read back for guest
    /// memory: this pass's own, and any depth-only pass's
    /// in the chain, which returns no entry of its own and
    /// rides the presented entry here. Each names a small
    /// FORCE_STOREd surface in an established linear
    /// format no later pass in the chain overwrote; empty
    /// otherwise, the surfaces retained on the GPU alone.
    pub depth_writeback: Vec<GxmDepthWriteback>,
    /// The final pass's retained GPU image, when it can be
    /// presented directly with no CPU roundtrip: set only
    /// on the chain's last target. The image rests in
    /// transfer-source layout and stays owned by the
    /// renderer; the caller must wait the present fence
    /// before the next chain may evict or overwrite it.
    pub final_image: Option<GxmFinalImage>,
}

/// A drawn chain's final picture still on the GPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GxmFinalImage {
    pub image: ash::vk::Image,
    /// View to sample: byte-exact for the surface kind
    /// (UNORM reinterpretation for an sRGB surface).
    pub view: ash::vk::ImageView,
    pub width: u32,
    pub height: u32,
}

/// One stored depth-stencil surface read back in guest plane
/// form: the depth plane as tight rows in the surface's own
/// sample form - little-endian f32 window depth for
/// `DF32`/`DF32M`, a packed stencil-over-depth24 word for
/// `S8D24`, a little-endian u16 for `D16`, empty for a
/// stencil-only surface - and the separate stencil plane as
/// tight rows of bytes (empty when the surface names none or
/// packs it into the depth word). Rows land in guest memory
/// at `stride_samples` pitch: `depth_sample_bytes` a sample
/// for depth, one byte a sample for stencil.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GxmDepthWriteback {
    pub depth_addr: u32,
    pub stencil_addr: u32,
    pub width: u32,
    pub height: u32,
    pub stride_samples: u32,
    pub depth_sample_bytes: u32,
    pub depth: Vec<u8>,
    pub stencil: Vec<u8>,
}

/// What drawing a whole chain concluded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GxmChainOutcome {
    /// Every scene drew, in submission order.
    Drawn(Vec<GxmChainTarget>),
    /// One scene or the chain shape was refused whole; no target is
    /// handed back, so the caller falls back whole-frame.
    Ineligible(IneligibleReason),
}

/// What drawing one scene concluded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GxmSceneOutcome {
    /// The scene drew on Vulkan; the bytes are the target's
    /// attachment read back in tight rows, at its kind's texel
    /// width: RGBA8, RGBA16F halves or raw64 register words.
    Drawn(Vec<u8>),
    /// The scene was refused whole; nothing was drawn.
    Ineligible(IneligibleReason),
}

#[derive(Debug)]
enum PlanError {
    Ineligible(IneligibleReason),
    Vulkan(VulkanError),
}

impl From<IneligibleReason> for PlanError {
    fn from(reason: IneligibleReason) -> Self {
        Self::Ineligible(reason)
    }
}

impl From<VulkanError> for PlanError {
    fn from(error: VulkanError) -> Self {
        Self::Vulkan(error)
    }
}

type PlanResult<T> = Result<T, PlanError>;

/// Name one refusal's exact detail in the log, once per distinct
/// detail: the caller's whole-frame line says only the reason,
/// which cannot distinguish a volume binding from a stale
/// overlap, and the next phone log has to be decisive. Through
/// `tracing`, like every renderer diagnostic: the Android stderr
/// capture drops lines under log-lock contention, which is how a
/// texture refusal reached a phone log with no detail at all.
/// The set is capped so varying addresses cannot grow it without
/// bound; past the cap the reason line still names the family.
fn note_refusal(reason: IneligibleReason, detail: String) {
    note_refusal_keyed(reason, detail.clone(), || detail);
}

/// As [`note_refusal`], deduped on `key` alone: a caller
/// whose detail carries scene indices or addresses keys
/// on the shape without them, so one refused chain
/// cannot spend the whole cap on spellings of one
/// refusal and silence every later family. The detail
/// formats only where the key is new.
fn note_refusal_keyed(
    reason: IneligibleReason,
    key: String,
    detail: impl FnOnce() -> String,
) {
    use std::sync::Mutex;
    static LOGGED: Mutex<Option<HashSet<String>>> = Mutex::new(None);
    let key = format!("{}: {key}", reason.as_str());
    let mut logged = LOGGED
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let logged = logged.get_or_insert_with(HashSet::new);
    if logged.len() < 512 && logged.insert(key) {
        tracing::warn!(
            target: "vitars::gxm",
            "gxm vulkan: refusal: {}: {}",
            reason.as_str(),
            detail()
        );
    }
}

/// Name one diagnostic detail in the log, once per
/// distinct detail, capped as the refusal set is: a
/// shape a chain keeps paying for - a materialisation, a
/// conversion the device cannot carry - is named whole
/// the first time and never floods the log after.
fn note_once(detail: String) {
    note_once_keyed(detail.clone(), || detail);
}

/// As [`note_once`], deduped on `key` alone, the detail
/// formatting only where the key is new.
fn note_once_keyed(key: String, detail: impl FnOnce() -> String) {
    use std::sync::Mutex;
    static LOGGED: Mutex<Option<HashSet<String>>> = Mutex::new(None);
    let mut logged = LOGGED
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let logged = logged.get_or_insert_with(HashSet::new);
    if logged.len() < 512 && logged.insert(key) {
        tracing::info!(target: "vitars::gxm", "gxm vulkan: {}", detail());
    }
}

/// Name one diagnostic on an eligible path, once per
/// process per `bit`: the steady path pays one atomic
/// read, formatting and locking nothing, where a
/// shape-keyed set would format its key and take its
/// lock every pass of every frame. Bits are assigned
/// by the callers that share this word.
fn note_once_bit(bit: u32, detail: impl FnOnce() -> String) {
    use std::sync::atomic::{AtomicU64, Ordering};
    static LOGGED: AtomicU64 = AtomicU64::new(0);
    let mask = 1u64 << (bit % 64);
    if LOGGED.fetch_or(mask, Ordering::Relaxed) & mask == 0 {
        tracing::info!(target: "vitars::gxm", "gxm vulkan: {}", detail());
    }
}

fn note_texture_refusal(detail: String) {
    note_refusal(IneligibleReason::Texture, detail);
}

/// As [`note_texture_refusal`], deduped on the shape key.
fn note_texture_refusal_keyed(key: String, detail: impl FnOnce() -> String) {
    note_refusal_keyed(IneligibleReason::Texture, key, detail);
}

/// Every refusal logs its site, so no family can reach the
/// caller as a bare reason again; sites with the shape in hand
/// use [`refuse_detail`] for the exact values instead.
#[track_caller]
fn refuse<T>(reason: IneligibleReason) -> PlanResult<T> {
    let site = std::panic::Location::caller();
    note_refusal(reason, format!("at {}:{}", site.file(), site.line()));
    Err(reason.into())
}

fn refuse_detail<T>(reason: IneligibleReason, detail: String) -> PlanResult<T> {
    note_refusal(reason, detail);
    Err(reason.into())
}

/// As [`refuse_detail`], deduped on the shape key.
fn refuse_detail_keyed<T>(
    reason: IneligibleReason,
    key: String,
    detail: impl FnOnce() -> String,
) -> PlanResult<T> {
    note_refusal_keyed(reason, key, detail);
    Err(reason.into())
}

#[track_caller]
fn refuse_err(reason: IneligibleReason) -> IneligibleReason {
    let site = std::panic::Location::caller();
    note_refusal(reason, format!("at {}:{}", site.file(), site.line()));
    reason
}

mod alpha_fix_record;
mod arena;
mod chain_commit;
mod chain_deferral;
mod chain_draw;
mod chain_entry;
mod chain_materialise;
mod chain_pending;
mod chain_probe;
mod chain_register;
mod chain_shape;
mod shape_helpers;
mod chain_start;
mod chain_substitute;
mod chain_timing;
mod colour_convert;
mod colour_store_record;
mod conversion_count;
mod convert_bind;
mod converted_pool;
mod convert_plan;
mod convert_record;
mod depth_convert;
mod depth_expand;
mod depth_handoff;
mod depth_image;
mod depth_load_record;
mod depth_plan;
mod depth_readback;
mod depth_sample;
mod depth_store;
mod depth_ranges;
mod depth_writeback;
mod depth_store_record;
mod descriptor_sets;
mod dest_input;
mod direct_plan;
mod direct_return_record;
mod driver_cache;
mod draw_gate;
mod draw_plan;
mod draw_state_lookup;
mod draw_record;
mod dry_run;
mod earlier_pass;
mod draw_state;
mod expand_record;
mod guest_decode;
mod guest_encode;
mod gxm_state;
mod gxm_to_vulkan;
mod live_state;
mod mem_window;
mod mixed_clip;
mod mixed_overlay;
mod mixed_patch;
mod msaa_raw;
mod overlay_cover;
mod pass_cache;
mod pass_shape;
mod pipeline_cache;
mod pipeline_key;
mod plane_geometry;
mod planned;
mod readback;
mod record_barriers;
mod resource_pool;
mod retained_colour;
mod retained_images;
mod retained_targets;
mod sample_plan;
mod scene_finish;
mod scene_plan;
mod scene_record;
mod scene_resources;
mod scene_set_infos;
mod scene_sets;
mod scene_submit;
mod scene_tail;
mod scratch_record;
mod seed_draw_record;
mod seed_pipeline;
mod seed_plan;
mod seed_record;
mod seed_setup;
mod self_start_record;
mod shape_detail;
mod self_convert;
mod self_window;
mod state;
mod state_plan;
mod substitute_clone;
mod substitute_memo;
mod substitute_overlay;
mod substitute_retained;
mod substitute_scan;
mod substitute_touch;
mod substitute_windows;
mod surface_diag;
mod surface_stats;
mod target_encode;
mod target_sample;
mod target_texel_decode;
mod texel_codec;
mod texel_decode;
mod texel_encode;
mod texture_cache;
mod texture_miss;
mod texture_entry;
mod texture_dedup;
mod texture_images;
mod texture_plan;
mod texture_shape;
mod texture_upload_record;
mod vertex_cache;
mod vertex_pack;
mod window_fill_record;

pub use chain_pending::{ChainSubmission, PendingChain};
#[cfg(test)]
use pass_cache::pass_attachments;
use alpha_fix_record::*;
use arena::*;
use chain_deferral::*;
use chain_materialise::*;
use chain_pending::*;
use chain_probe::*;
use chain_shape::*;
use shape_helpers::*;
use colour_store_record::*;
use conversion_count::*;
use convert_bind::*;
use converted_pool::*;
use depth_convert::*;
use depth_image::*;
use depth_load_record::*;
use depth_sample::*;
use depth_store_record::*;
use direct_return_record::*;
use expand_record::*;
use pass_shape::*;
use chain_substitute::*;
use chain_timing::*;
use colour_convert::{colour_convert_pipeline, convert_format};
use guest_decode::{guest_decode_format, guest_decode_pipeline};
use convert_plan::*;
use convert_record::*;
#[cfg(test)]
use colour_convert::colour_convert_wgsl;
#[cfg(test)]
use guest_decode::guest_decode_wgsl;
use depth_plan::{depth_sampleable, scene_depth_format};
use depth_readback::*;
use depth_store::*;
use depth_ranges::*;
use depth_writeback::*;
#[cfg(test)]
use depth_plan::sampled_counts_carry;
use descriptor_sets::*;
use dest_input::*;
use driver_cache::*;
use draw_gate::*;
use draw_record::*;
use draw_state::*;
use dry_run::*;
use earlier_pass::*;
use guest_encode::*;
use gxm_state::*;
use gxm_to_vulkan::*;
use live_state::*;
use mem_window::*;
use mixed_clip::*;
use mixed_overlay::*;
use mixed_patch::*;
use msaa_raw::*;
use overlay_cover::*;
use pipeline_cache::*;
use pipeline_key::*;
use plane_geometry::*;
use planned::*;
use readback::*;
use record_barriers::*;
use resource_pool::*;
use retained_colour::*;
use retained_targets::*;
use scene_plan::clamp_indices_into;
use sample_plan::*;
use scene_resources::*;
use scene_set_infos::*;
use scene_sets::*;
use scene_tail::*;
use scratch_record::*;
use seed_draw_record::*;
use seed_plan::*;
use seed_record::*;
use self_start_record::*;
use shape_detail::*;
use self_convert::*;
use self_window::*;
use state::*;
use substitute_clone::*;
use substitute_memo::*;
use substitute_overlay::*;
use substitute_retained::*;
use substitute_scan::*;
use substitute_touch::*;
use substitute_windows::*;
use surface_diag::*;
use surface_stats::*;
use target_encode::*;
use target_sample::*;
use target_texel_decode::*;
use texel_codec::*;
use texel_encode::*;
use texture_cache::*;
use texture_miss::*;
use texture_entry::*;
use texture_dedup::{TextureDedup, convert_dedup_hash, direct_bind_index};
use texture_shape::*;
use texture_upload_record::*;
use vertex_cache::*;
use vertex_pack::*;
use window_fill_record::*;

/// Plan time outside the three timed per-draw families:
/// scene setup, uniforms, arena appends and the draw
/// bookkeeping between them. Saturating, because the
/// families are timed inside plan and clock granularity
/// must never make the rest negative.
fn plan_rest(
    plan: std::time::Duration,
    pipeline: std::time::Duration,
    geometry: std::time::Duration,
    texture: std::time::Duration,
) -> std::time::Duration {
    plan.saturating_sub(pipeline + geometry + texture)
}

/// Refused chains by reason as `name:count` pairs,
/// nonzero only, for the timing line.
fn refusal_counts(refusals: &[u64; IneligibleReason::ALL.len()]) -> String {
    let parts: Vec<String> = IneligibleReason::ALL
        .iter()
        .zip(refusals)
        .filter(|(_, count)| **count > 0)
        .map(|(reason, count)| format!("{}:{count}", reason.as_str()))
        .collect();
    if parts.is_empty() {
        "none".to_string()
    } else {
        parts.join(" ")
    }
}

/// Accumulated chain counters for the timing line.
#[derive(Default)]
struct ChainTiming {
    count: u32,
    record: std::time::Duration,
    drain: std::time::Duration,
    // The drain split: waiting the chain's fence against
    // the finish CPU behind it, and whether the chain was
    // held across a guest frame or finished synchronously,
    // by deferral refusal family where the gate refused.
    fence_wait: std::time::Duration,
    finish_cpu: std::time::Duration,
    deferred: u64,
    sync: u64,
    defer_refused: [u64; 3],
    // Held chains that carried a colour readback to
    // their deferred finish.
    deferred_readback: u64,
    // The record split: substitution and plan and submit
    // recording. The mid-drain counters stay in the line
    // at zero: bookkeeping lands at submission now, so a
    // steady chain never drains mid-frame, and the log
    // proves it instead of assuming it.
    substitute: std::time::Duration,
    // Substitution's split, as `PendingTiming` spells
    // it: wait, reconstruction, clone, and the counts
    // and materialisation sites behind them.
    substitute_mat_wait: std::time::Duration,
    substitute_recon: std::time::Duration,
    substitute_clone: std::time::Duration,
    cpu_distinct: u64,
    clone_draws: u64,
    mat_live: u64,
    mat_retained: u64,
    mat_window: u64,
    window_fills: u64,
    encode_parts: u64,
    mat_plane: u64,
    mat_seed: u64,
    plan: std::time::Duration,
    plan_pipeline: std::time::Duration,
    plan_geometry: std::time::Duration,
    plan_texture: std::time::Duration,
    retained_scans: u64,
    retained_held: u64,
    submit: std::time::Duration,
    // The submit split inside `submit`: set planning,
    // descriptor allocation and update, the mapped upload
    // copies (arena, staging and seed) and recording.
    submit_set_plan: std::time::Duration,
    submit_alloc_update: std::time::Duration,
    submit_arena_write: std::time::Duration,
    submit_record: std::time::Duration,
    // Objects created inside the record loop, by family:
    // a steady chain creates none, so any of these
    // standing up names the cache that is churning.
    pipelines_created: u64,
    // Guest pipeline lookups and miss costs, differenced
    // per chain from `PipeStats`.
    pipe_hits: u64,
    pipe_misses: u64,
    spirv_hits: u64,
    spirv_new: u64,
    pipe_naga: std::time::Duration,
    pipe_driver_create: std::time::Duration,
    samplers_created: u64,
    passes_created: u64,
    resources_created: u64,
    depth_images_created: u64,
    // Outside the record loop: chain preparation before
    // it, bookkeeping after it, and the finish commit
    // behind the drain. The frame's draw figure held
    // all three uncounted.
    pre: std::time::Duration,
    // Claimed bindings substitution served from an
    // earlier surface, against their distinct binding
    // sets: the memo's compression.
    claimed_bindings: u64,
    distinct_claimed: u64,
    post: std::time::Duration,
    commit: std::time::Duration,
    mid_drain: std::time::Duration,
    mid_drains: u64,
    draws: u64,
    // Drawn passes a chain, and the passes and raster
    // pixels whose depth attachment no reader touched:
    // the pass count prices per-pass submits and tile
    // flushes, the depth-unused pair prices a depthless
    // pass spelling, and the colour-store-unread pair
    // beside it prices a discard-store colour spelling.
    passes: u64,
    depth_unused_passes: u64,
    depth_unused_pixels: u64,
    colour_store_unread_passes: u64,
    colour_store_unread_pixels: u64,
    // Chains refused whole since the last line, by
    // reason: a refusal family named once in the log
    // carries no frequency, and frequency is what
    // ranks implementing it against the drawn chain's
    // costs.
    refusals: [u64; IneligibleReason::ALL.len()],
    materialisations: u64,
    conversions: u64,
    shader_conversions: u64,
    byte_conversions: u64,
    f11_seeds: u64,
    overlay_seeds: u64,
    sets: u64,
    sets_reused: u64,
    writes: u64,
    // Candidate descriptor groups that split a set a
    // draw, and their draws, summed over the line's
    // chains: zero where every group shared.
    fallback_groups: u64,
    fallback_draws: u64,
    arena_bytes: ArenaBytes,
    sa_dedup_hits: u64,
    sa_dedup_bytes: u64,
    window_dedup_hits: u64,
    window_dedup_bytes: u64,
    depth_dedup_hits: u64,
    depth_dedup_bytes: u64,
    binds: BindCounts,
    vertex_hits: u64,
    vertex_misses: u64,
    forced_decodes: u64,
    texture_hits: u64,
    texture_misses: u64,
    texture_upload_bytes: u64,
    texture_promotions: u64,
    texture_evictions: u64,
    texture_miss_reasons: TextureMissReasons,
    // Identity settlements differenced per chain from
    // the platform counts: restored against minted by
    // reason, beside the miss reasons they explain.
    texture_identity: TextureIdentityCounts,
}

/// Draws eligible GXM scenes on direct Vulkan pipelines, keeping the
/// pipeline cache, sampler cache and clip verdict across scenes. The
/// device is handed to each draw rather than borrowed for the
/// renderer's life, so the renderer can be retained beside the
/// presentation that owns the device; in exchange the caller keeps
/// two rules the borrow used to enforce: every draw names the device
/// the renderer was created for (a different one is refused by name,
/// because the caches hold its handles), and the renderer is dropped
/// before that device.
pub struct GxmSceneRenderer {
    state: GxmState,
    /// Fixed scene resources kept for reuse by an identical
    /// later scene, fence waited and pools reset. Creating and
    /// destroying them per pass was the frame's steady cost:
    /// five allocations and a dozen objects a pass, every pass.
    pooled: Vec<SceneResources>,
    /// Replaced retained colour images kept for reuse by
    /// shape, so a steady chain allocates none a frame.
    colour_pool: Vec<ColourImage>,
    /// Replaced retained depth images kept for reuse by
    /// shape, so a steady chain allocates none a frame.
    depth_pool: Vec<DepthImage>,
    /// Converted images kept for reuse by exact shape, so
    /// a steady chain creates none a frame.
    convert_pool: Vec<ConvertedImage>,
    /// Images retired at submission while a flight may
    /// still name them, destroyed or recycled at the
    /// chain's drain.
    graveyard: Graveyard,
    /// Which GPU conversions the device carries, judged
    /// once at creation: the format answers cannot change
    /// for a device, so a chain never re-asks.
    convert_support: ConvertSupport,
    /// Chain timing split over the last chains, logged
    /// every 30 so a phone log proves whether draw time
    /// is CPU recording or GPU execution, and what the
    /// recording spent on sets, writes and arena bytes.
    chain_timing: ChainTiming,
    /// Identity counts at the last finished chain. The
    /// snapshot layer settles identities while the guest
    /// frame is captured, before its chain records, so
    /// the per-chain delta is taken chain to chain here
    /// rather than around recording.
    identity_seen: TextureIdentityCounts,
    /// Cumulative plan and submit-recording time across
    /// every scene, differenced per chain for the timing
    /// line's split.
    plan_time: std::time::Duration,
    submit_time: std::time::Duration,
    /// A submitted chain is held unfinished: no second
    /// chain or scene may submit until its finish, as the
    /// surface stores and graveyard are its state.
    chain_pending: bool,
    /// Submitted chains so far: with `VITARS_SURFACE_STATS=1`
    /// every thirtieth carries the per-scene surface-statistics
    /// diagnostic (see `surface_stats`), so a black frame's
    /// first zero pass is named in a diagnostic run.
    chains_submitted: u64,
}

impl Drop for GxmSceneRenderer {
    fn drop(&mut self) {
        let device = self.state.device.clone();
        // SAFETY: dropped before the device, as the caches
        // contract states; the idle proves nothing submitted
        // still names a pooled image.
        let _ = unsafe { device.device_wait_idle() };
        for image in self.colour_pool.drain(..) {
            image.destroy(&device);
        }
        for image in self.depth_pool.drain(..) {
            image.destroy(&device);
        }
        for image in self.convert_pool.drain(..) {
            image.destroy(&device);
        }
        self.graveyard.destroy_all(&device);
    }
}

#[cfg(test)]
mod tests;
