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

use std::collections::HashMap;
use std::sync::Arc;

use ash::vk;
use vitars_platform::gpu::{DrawSpace, GxmDraw, GxmTexture, GxpRecompile, GxpTex, RenderScene, RttTarget, SCE_GXM_VIEWPORT_DISABLED, TextureIdentityCounts};
#[cfg(test)]
use vitars_platform::gpu::{TexelSeam, Texels};

use crate::gxm::{ClipStats, DEPTH_FIT_RECIP_W, NegW, draw_dual_source, measure_clip};

use super::descriptor_plan::{DrawBinding, SceneSetPlan, SetPlanSpares, plan_scene_sets};
use super::descriptor_scene::{SceneSets, scene_set_lists, write_scene_sets};
use super::descriptors::{allocate_descriptor_sets, create_descriptor_pool, destroy_descriptor_pool, recycle, take_cleared, update_descriptor_sets};
#[cfg(test)]
use super::descriptors::{recycle_map, take_cleared_map};
use super::device_resources::{check_target_extent, create_image, create_image_layers, create_image_layers_mutable, create_image_mutable, create_image_samples, host_buffer};
#[cfg(test)]
use super::draw::StencilRefs;
use super::draw::{BindCounts, DynamicOffsets};
#[cfg(test)]
use super::draw::{index_bind, vertex_bind};
use super::driver_cache::create_driver_cache;
use super::frame::{allocate_primary_command, begin_command, create_command_pool, create_fence, reset_command, reset_fence, submit_locked, wait_fence};
#[cfg(test)]
use super::pipeline_cache::PIPELINE_CACHE_HARD_CAP;
use super::pipeline_cache::{PIPELINE_CACHE_CAP, PipeStats, PipelineCache, eviction_count};
use super::pipeline_key::PipelineKey;
#[cfg(test)]
use super::pipeline_key::VertexLayoutAttr;
#[cfg(test)]
use super::pipeline_spirv::DestInput;
#[cfg(test)]
use super::shader::dest_input_spirv;
use super::shader::{create_shader_module, wgsl_to_spirv};
use super::{Device, VulkanError};
#[cfg(test)]
use crate::gxm::{ZFix, inject_clip_fixup};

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

mod alpha_fix_record;
mod arena;
mod byte_view_plan;
mod chain_commit;
mod chain_deferral;
mod chain_draw;
mod chain_entry;
mod chain_materialise;
mod chain_pending;
mod chain_probe;
mod chain_register;
mod chain_retention;
mod chain_shape;
mod chain_start;
mod chain_substitute;
mod chain_timing;
mod clip_verdict;
mod colour_convert;
mod colour_store_record;
mod conversion_count;
mod convert_bind;
mod convert_chain;
mod convert_plan;
mod convert_record;
mod convert_support;
mod converted_pool;
mod depth_convert;
mod depth_expand;
mod depth_handoff;
mod depth_image;
mod depth_load_record;
mod depth_plan;
mod depth_ranges;
mod depth_readback;
mod depth_sample;
mod depth_store;
mod depth_store_record;
mod depth_writeback;
mod descriptor_grouping;
mod descriptor_pad;
mod descriptor_sets;
mod dest_input;
mod direct_plan;
mod direct_return_record;
mod direct_sample;
mod draw_gate;
mod draw_loop;
mod draw_plan;
mod draw_record;
mod draw_state;
mod draw_state_lookup;
mod draw_vertices;
mod driver_cache;
mod dry_run;
mod earlier_pass;
mod expand_record;
mod guest_decode;
mod guest_encode;
mod guest_row_decode;
mod gxm_state;
mod gxm_to_vulkan;
mod index_clamp;
mod ineligible_reason;
mod linear_proof;
mod live_state;
mod mem_window;
mod mixed_clip;
mod mixed_overlay;
mod mixed_patch;
mod mixed_sample;
mod msaa_raw;
mod overlay_cover;
mod overlay_rows;
mod overlay_seed;
mod pass_cache;
mod pass_shape;
mod pipeline_cache;
mod pipeline_key;
mod plane_geometry;
mod planned;
mod readback;
mod record_barriers;
mod refusal_note;
mod resident_blob;
mod resource_pool;
mod retained_colour;
mod retained_images;
mod retained_targets;
mod sample_plan;
mod scene_finish;
mod scene_gates;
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
mod self_convert;
mod self_start_record;
mod self_window;
mod self_window_plan;
mod shape_detail;
mod shape_helpers;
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
mod target_descriptor;
mod target_encode;
mod target_sample;
mod target_sample_budget;
mod target_spelling;
mod target_texel_decode;
mod texture;
mod vertex_cache;
mod vertex_format;
mod vertex_keys;
mod vertex_pack;
mod window_fill_record;

use super::scene_aux::{AuxPass, AuxShared};
#[cfg(test)]
use super::scene_byte_view_plan::{ByteViewPart, byte_view_parts, byte_view_parts_judged, byte_view_parts_mixed, guest_decode_parts, guest_decode_parts_judged, guest_decode_parts_mixed, guest_decode_spec};
#[cfg(test)]
use super::scene_convert_bind::{own_surface_sample_refused};
#[cfg(test)]
use super::scene_convert_chain::convert_chain_levels;
#[cfg(test)]
use super::scene_convert_plan::convert_spec;
use super::scene_convert_support::{ConvertSupport, convert_format, convert_support, guest_decode_format};
use super::scene_depth_plan::depth_convert;
#[cfg(test)]
use super::scene_depth_plan::{depth_convert_routing, depth_convert_wgsl};
#[cfg(test)]
use super::scene_depth_store::depth_load;
#[cfg(test)]
use super::scene_depth_store::{DEPTH_RETAINED_CAP, DepthIntent, DepthResolution, depth_guest_bytes, depth_intent, mark_superseded, retained_depth_mismatch, stencil_guest_bytes};
use super::scene_depth_store::{DepthStore, colour_written, commit_depth, depth_copy_texel_bytes, depth_writeback_superseded, encode_guest_depth, mark_depth_store_superseded, record_colour, resolve_depth, stage_depth};
use super::scene_draw_gate::{dummy_binds_total, store_window_detail};
#[cfg(test)]
use super::scene_draw_gate::{linear_filter_supported};
use super::scene_draw_host::{ClampedProbe, PackedProbe, VERTEX_CACHE_CAP};
use super::scene_draw_loop::{DrawnRects};
#[cfg(test)]
use super::scene_draw_loop::{rect_covers_window};
#[cfg(test)]
use super::scene_draw_shape::{clamp_indices_into, fragment_elided};
use super::scene_draw_shape::{effective_cull_mode, surface_kind};
#[cfg(test)]
use super::scene_draw_shape::{plane_writer};
#[cfg(test)]
use super::scene_draw_shape::{depth_store_range, depth_store_ranges};
use super::scene_draw_state::DrawStateCache;
#[cfg(test)]
use super::scene_draw_state::DrawStateEntry;
#[cfg(test)]
use super::scene_draw_state::{DrawStateKey, PlannedDrawState};
#[cfg(test)]
use super::scene_draw_state_plan::effective_lod_min;
use super::scene_draw_state_plan::planned_viewport;
#[cfg(test)]
use super::scene_draw_vertex_pack::{pack_vertex_layout, repack_vertices_into};
use super::scene_draw_window::{window_overlaps};
#[cfg(test)]
use super::scene_draw_window::{fill_window_from_raw};
#[cfg(test)]
use super::scene_draw_window::{pack_windows, plan_windows};
use super::scene_gates::{PlanError, PlanResult, refuse, refuse_detail_keyed};
#[cfg(test)]
use super::scene_mixed_overlay::{ByteWriter, MixedPlan, judge_mixed_plane};
#[cfg(test)]
use super::scene_mixed_overlay::{PlaneInjection, mixed_overlay_plan};
#[cfg(test)]
use super::scene_overlay_cover::{OverlayVerdict, surface_tight_intersects_descriptor};
#[cfg(test)]
use super::scene_overlay_cover::{covers_judged, descriptor_tight_intersects_range, exact_overlay_sample, reset_covers_judged, reset_tight_rows_walked, tight_rows_walked};
#[cfg(test)]
use super::scene_overlay_seed::overlay_sample_bytes_judged;
#[cfg(test)]
use super::scene_overlay_seed::{overlay_sample_bytes, overlay_seed_bytes, overlay_seed_bytes_judged, target_sample_bytes};
#[cfg(test)]
use super::scene_plan::PlannedDraw;
use super::scene_plan::{ColourStart, PassIntent, PlanSplit, RenderPasses, SeedPlan, SubmitSplit, WindowFills};
#[cfg(test)]
use super::scene_plan::{depth_probe_count, note_sampler_probe, reset_depth_probes, reset_sa_probes, reset_sampler_probes, reset_window_probes, sa_probe_count, sampler_probe_count, window_probe_count};
use super::scene_plan_depth::depth_sampleable;
#[cfg(test)]
use super::scene_plan_depth::sampled_counts_carry;
#[cfg(test)]
use super::scene_plan_plane::PlaneLayout;
use super::scene_plan_plane::{PlanePatchGroup, PlanePatchSpec, PlaneSource, PlaneWriter};
use super::scene_plan_scene::{PlannedScene, SceneAssembly};
#[cfg(test)]
use super::scene_plan_shape::{RawStored, depth_only_target, effective_index_count};
use super::scene_plan_shape::{TargetSurface, colour_surface_overlaps, depth_only_extent, dest_input_format, draw_rasterises, draw_rasterises_in, raw_msaa, sample_scale_for_count, scene_draws_anything, scene_has_effective_draw, scene_samples, stored_extent, surface_target, target_bytes};
#[cfg(test)]
use super::scene_plan_spares::ArenaFamily;
use super::scene_plan_spares::{ArenaBytes, ClampKey, LayoutKey, PlanSpares, RepackKey};
#[cfg(test)]
use super::scene_plan_spares::{GuestAttr, arena_reserve, arena_reserve_filled, layout_hash};
#[cfg(test)]
use super::scene_plan_state::DrawStateScene;
#[cfg(test)]
use super::scene_plan_state::{reset_scene_hash_spellings, scene_hash_spelling_count};
#[cfg(test)]
use super::scene_plan_surface::depth_key;
#[cfg(test)]
use super::scene_plan_surface::depth_key_samples;
#[cfg(test)]
use super::scene_plan_surface::depth_load_adopts;
use super::scene_plan_surface::{ByteCopy, ColourConvertSpec, ColourRef, ConvertBind, DepthKey, DepthPlane, DepthSampleSpec, DirectBinds, GuestDecodeSpec, GuestEncodeSpec, SampleBind, alpha_fix_needed, depth_bytes, fix_alpha_not_stored};
#[cfg(test)]
use super::scene_plan_surface::{SelfWindowSource};
#[cfg(test)]
use super::scene_plan_texture::PlannedGuestDecode;
#[cfg(test)]
use super::scene_plan_texture::sampler_key;
use super::scene_plan_texture::{ColourSamplePlan, PlannedPlanePatch, SamplerKey, TextureDedup};
#[cfg(test)]
use super::scene_plan_texture::{scratch_spans_race};
#[cfg(test)]
use super::scene_plane_patch::plane_patch_groups;
use super::scene_plane_patch::{CachedPlanePatch, plane_patch_pipeline};
use super::scene_retained_colour::{ColourImage, LiveColour, colour_recycler, recycle_colour, take_pooled_colour};
use super::scene_retained_targets::{DepthWritebackPlan, RETAINED_CAP, RetainedKey, RetainedTargets, depth_writeback_plan, retained_key};
#[cfg(test)]
use super::scene_retained_targets::{RETAINED_TTL_FRAMES, depth_writeback_plan_mode};
use super::scene_sample_plan::{CachedColourConvert, CachedDepthConvert, CachedGuestDecode, DepthSampleSource, depth_sample_lookup, retain_depth_flags};
#[cfg(test)]
use super::scene_sample_plan::{depth_sample_shape};
use super::scene_seed_plan::{OverlapSeed, SeedJudgement, gpu_seed_judged, overlap_seed_judged, seed_claimer_detail, standing_detail};
#[cfg(test)]
use super::scene_seed_plan::{gpu_seed, overlap_seed};
#[cfg(test)]
use super::scene_shape_detail::mixed_plane_detail;
use super::scene_shape_detail::{note_once, note_pass_refusal, target_shape, target_shape_key};
#[cfg(test)]
use super::scene_target_encode::encode_texel;
#[cfg(test)]
use super::scene_target_encode::{encode_guest_rows, encode_guest_texels};
#[cfg(test)]
use super::scene_target_spelling::{TARGET_SAMPLE_SLACK, fill_scratch};
use super::scene_target_spelling::{descriptor_bytes, descriptor_is_wide, guest_bytes_per_pixel};
#[cfg(test)]
use super::scene_target_spelling::{encode_supported, target_descriptor};
#[cfg(test)]
use super::scene_target_texel_decode::{decode_float_rows, decode_float_texel, decode_snorm8_rows, decode_wide_descriptor_texel, snorm8_half_table};
#[cfg(test)]
use super::scene_texel_spelling::encode_se5;
use super::scene_texel_spelling::ten_bit_nearest;
#[cfg(test)]
use super::scene_texture_shape::texture_shape;
use super::scene_texture_shape::{texture_guest_bytes};
#[cfg(test)]
use super::scene_texture_shape::{texture_filter_linear};
#[cfg(test)]
use super::scene_texture_shape::{mip_generation_supported, rg32_to_half_into, rg32_upload_format, texture_format_fits, texture_format_usable};
use super::translate::{ColourKind, address_mode, cull_flags, depth_aspect, guest_blend_state_spellable, has_stencil, primitive_has_faces, primitive_topology, sample_flags, sampler_filter, sampler_mipmap_mode, target_sample_count};
#[cfg(test)]
use super::translate::{alpha_single_write_mask, colour_write_mask};
#[cfg(test)]
use super::translate::{blend_component, choose_gxm_depth_format, compare_op, depth_test_needed, guest_blend_needed};
use crate::vulkan::refusal::{RefusalCounts, record_refusal, refusal_counts};
use crate::vulkan::refusal::{note_refusal, note_refusal_keyed};
use crate::vulkan::surface_cache::ranges_overlap;
#[cfg(test)]
use super::scene_self_window::wins_probe_count;
#[cfg(test)]
use super::scene_resources::upscale_nearest_2x;
#[cfg(test)]
use super::scene_chain_substitute::substitute_rendered;
#[cfg(test)]
use super::scene_self_window::reset_wins_probes;
#[cfg(test)]
use super::scene_substitute_memo::reset_judged;
#[cfg(test)]
use super::scene_mixed_sample::mixed_overlay_sample_bytes;
#[cfg(test)]
use super::scene_substitute_memo::judged_count;
#[cfg(test)]
use super::scene_plan_scene::StagingSource;
#[cfg(test)]
use super::scene_plan_texture::SelfWindowDedupKey;
use super::scene_chain_shape::ClaimedStats;
use super::scene_chain_substitute::substitute_rendered_with_specs;
use super::scene_depth_image::DepthImage;
use super::scene_depth_image::depth_recycler;
use super::scene_depth_image::plane_aspect_view;
use super::scene_depth_image::recycle_depth;
use super::scene_depth_image::take_pooled_depth;
#[cfg(test)]
use super::scene_direct_sample::direct_sample;
#[cfg(test)]
use super::scene_earlier_pass::EarlierPlane;
use super::scene_earlier_pass::byte_writers;
use super::scene_earlier_pass::earlier_planes;
#[cfg(test)]
use super::scene_mixed_sample::mixed_overlay_sample_bytes_judged;
use super::scene_plane_geometry::PlaneBytes;
#[cfg(test)]
use super::scene_plane_geometry::PlaneRange;
use super::scene_plane_geometry::PlaneRect;
use super::scene_plane_geometry::PlaneRequest;
use super::scene_plane_geometry::PlaneSegment;
use super::scene_plane_geometry::plane_copy_rects;
use super::scene_record_host::CachedAlphaFix;
use super::scene_record_host::CachedExpand;
use super::scene_record_host::CachedGuestEncode;
use super::scene_record_host::CachedSeed;
use super::scene_resource_shape::SceneNeeds;
use super::scene_resource_shape::ScenePoolMeta;
use super::scene_resource_shape::SceneShape;
use super::scene_resources::ConvertedImage;
use super::scene_resources::ConvertedShape;
use super::scene_resources::InFlight;
use super::scene_resources::SceneResources;
use super::scene_resources::SceneStats;
use super::scene_resources::SceneTexture;
use super::scene_resources::StagedColourImage;
use super::scene_resources::StagedDepthImage;
use super::scene_resources::SubmitSpares;
use super::scene_resources::box_downscale_2x;
use super::scene_resources::colour_store_unread;
use super::scene_resources::flush_flights;
use super::scene_resources::write_scene_uploads;
#[cfg(test)]
use super::scene_scratch_record::guest_encode_dispatch;
#[cfg(test)]
use super::scene_self_window::SelfDecision;
use super::scene_self_window::SelfWindowSpecCache;
#[cfg(test)]
use super::scene_self_window::classify;
#[cfg(test)]
use super::scene_self_window::self_window_spec;
#[cfg(test)]
use super::scene_self_window::self_wins;
#[cfg(test)]
use super::scene_substitute_clone::SubstituteAction;
#[cfg(test)]
use super::scene_substitute_clone::apply_substitute_clone;
use chain_deferral::*;
use chain_materialise::*;
use chain_pending::*;
pub use chain_pending::{ChainSubmission, PendingChain};
use chain_probe::*;
use chain_retention::*;
use chain_timing::*;
use clip_verdict::*;
#[cfg(test)]
use colour_convert::colour_convert_wgsl;
use colour_convert::colour_convert_pipeline;
use conversion_count::*;
use converted_pool::*;
use depth_readback::*;
use dry_run::*;
use guest_decode::guest_decode_pipeline;
#[cfg(test)]
use guest_decode::guest_decode_wgsl;
use guest_encode::*;
use gxm_state::*;
pub use ineligible_reason::IneligibleReason;
use live_state::*;
#[cfg(test)]
use msaa_raw::*;
#[cfg(test)]
use pass_cache::pass_attachments;
use pass_shape::*;
use readback::*;
use resident_blob::*;
use resource_pool::*;
use scene_set_infos::*;
use scene_tail::*;
use surface_diag::*;
use surface_stats::*;
use texture::*;
use vertex_cache::*;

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
    clone_lists: u64,
    clone_windows: u64,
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
    refusals: RefusalCounts,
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
