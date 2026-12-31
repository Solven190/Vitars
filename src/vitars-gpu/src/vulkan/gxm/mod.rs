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
//! The renderer, its state, the auxiliary pipeline
//! families and the chain entry, submit, tail and
//! finish sequencing stand in the target tree beside
//! this module (the restructure's ownership and chain
//! slice, `docs/vulkan-restructure.md`, gate 3). What
//! stays here is the emptied shells push tooling
//! cannot delete in the same commit, the oracle test
//! tree, and the import hub those tests spell through;
//! all three go at the swap.

#[cfg(test)]
use super::descriptor_plan::SceneSetPlan;
#[cfg(test)]
use super::descriptors::{recycle, take_cleared};
#[cfg(test)]
use super::descriptors::{recycle_map, take_cleared_map};
#[cfg(test)]
use super::device_resources::{create_image, host_buffer};
#[cfg(test)]
use super::draw::BindCounts;
#[cfg(test)]
use super::draw::StencilRefs;
#[cfg(test)]
use super::draw::{index_bind, vertex_bind};
#[cfg(test)]
use super::pipeline_key::PipelineKey;
#[cfg(test)]
use super::pipeline_key::VertexLayoutAttr;
#[cfg(test)]
use super::pipeline_spirv::DestInput;
#[cfg(test)]
use super::refusal::IneligibleReason;
#[cfg(test)]
use super::scene_byte_view_plan::{
    ByteViewPart, byte_view_parts, byte_view_parts_judged, byte_view_parts_mixed,
    guest_decode_parts, guest_decode_parts_judged, guest_decode_parts_mixed, guest_decode_spec,
};
#[cfg(test)]
use super::scene_chain_pending::ChainSubmission;
#[cfg(test)]
use super::scene_chain_pending::*;
#[cfg(test)]
use super::scene_chain_retention::*;
#[cfg(test)]
use super::scene_chain_shape::ClaimedStats;
#[cfg(test)]
use super::scene_chain_substitute::substitute_rendered;
#[cfg(test)]
use super::scene_chain_substitute::substitute_rendered_with_specs;
#[cfg(test)]
use super::scene_colour_convert::colour_convert_wgsl;
#[cfg(test)]
use super::scene_convert_bind::own_surface_sample_refused;
#[cfg(test)]
use super::scene_convert_chain::convert_chain_levels;
#[cfg(test)]
use super::scene_convert_plan::convert_spec;
#[cfg(test)]
use super::scene_convert_support::ConvertSupport;
#[cfg(test)]
use super::scene_depth_plan::depth_convert;
#[cfg(test)]
use super::scene_depth_plan::{depth_convert_routing, depth_convert_wgsl};
#[cfg(test)]
use super::scene_depth_store::depth_load;
#[cfg(test)]
use super::scene_depth_store::{
    DEPTH_RETAINED_CAP, DepthIntent, DepthResolution, depth_guest_bytes, depth_intent,
    mark_superseded, retained_depth_mismatch, stencil_guest_bytes,
};
#[cfg(test)]
use super::scene_depth_store::{
    DepthStore, colour_written, commit_depth, depth_writeback_superseded, encode_guest_depth,
    mark_depth_store_superseded, record_colour, resolve_depth, stage_depth,
};
#[cfg(test)]
use super::scene_direct_sample::direct_sample;
#[cfg(test)]
use super::scene_draw_gate::linear_filter_supported;
#[cfg(test)]
use super::scene_draw_gate::store_window_detail;
#[cfg(test)]
use super::scene_draw_loop::DrawnRects;
#[cfg(test)]
use super::scene_draw_loop::rect_covers_window;
#[cfg(test)]
use super::scene_draw_shape::plane_writer;
#[cfg(test)]
use super::scene_draw_shape::{clamp_indices_into, fragment_elided, indexed_index_past_limit};
#[cfg(test)]
use super::scene_draw_shape::{depth_store_range, depth_store_ranges};
#[cfg(test)]
use super::scene_draw_shape::{effective_cull_mode, surface_kind};
#[cfg(test)]
use super::scene_draw_state::DrawStateCache;
#[cfg(test)]
use super::scene_draw_state::DrawStateEntry;
#[cfg(test)]
use super::scene_draw_state::{DrawStateKey, PlannedDrawState};
#[cfg(test)]
use super::scene_draw_state_plan::effective_lod_min;
#[cfg(test)]
use super::scene_draw_state_plan::planned_viewport;
#[cfg(test)]
use super::scene_draw_vertex_pack::{pack_vertex_layout, repack_vertices_into};
#[cfg(test)]
use super::scene_draw_window::fill_window_from_raw;
#[cfg(test)]
use super::scene_draw_window::{pack_windows, plan_windows};
#[cfg(test)]
use super::scene_dry_run::*;
#[cfg(test)]
use super::scene_earlier_pass::EarlierPlane;
#[cfg(test)]
use super::scene_earlier_pass::byte_writers;
#[cfg(test)]
use super::scene_earlier_pass::earlier_planes;
#[cfg(test)]
use super::scene_gates::PlanError;
#[cfg(test)]
use super::scene_guest_decode::guest_decode_wgsl;
#[cfg(test)]
use super::scene_guest_encode::*;
#[cfg(test)]
use super::scene_mixed_overlay::{ByteWriter, MixedPlan, judge_mixed_plane};
#[cfg(test)]
use super::scene_mixed_overlay::{PlaneInjection, mixed_overlay_plan};
#[cfg(test)]
use super::scene_mixed_sample::mixed_overlay_sample_bytes;
#[cfg(test)]
use super::scene_mixed_sample::mixed_overlay_sample_bytes_judged;
#[cfg(test)]
use super::scene_msaa_raw::*;
#[cfg(test)]
use super::scene_overlay_cover::{OverlayVerdict, surface_tight_intersects_descriptor};
#[cfg(test)]
use super::scene_overlay_cover::{
    covers_judged, descriptor_tight_intersects_range, exact_overlay_sample, reset_covers_judged,
    reset_tight_rows_walked, tight_rows_walked,
};
#[cfg(test)]
use super::scene_overlay_seed::overlay_sample_bytes_judged;
#[cfg(test)]
use super::scene_overlay_seed::{
    overlay_sample_bytes, overlay_seed_bytes, overlay_seed_bytes_judged, target_sample_bytes,
};
#[cfg(test)]
use super::scene_pass_cache::pass_attachments;
#[cfg(test)]
use super::scene_pass_shape::*;
#[cfg(test)]
use super::scene_plan::{ColourStart, PassIntent, SeedPlan};
#[cfg(test)]
use super::scene_plan::{
    depth_probe_count, reset_depth_probes, reset_sa_probes, reset_sampler_probes,
    reset_window_probes, sa_probe_count, sampler_probe_count, window_probe_count,
};
#[cfg(test)]
use super::scene_plan_depth::sampled_counts_carry;
#[cfg(test)]
use super::scene_plan_plane::PlaneLayout;
#[cfg(test)]
use super::scene_plan_plane::{PlanePatchSpec, PlaneSource, PlaneWriter};
#[cfg(test)]
use super::scene_plan_scene::PlannedScene;
#[cfg(test)]
use super::scene_plan_scene::StagingSource;
#[cfg(test)]
use super::scene_plan_shape::{RawStored, depth_only_target, effective_index_count};
#[cfg(test)]
use super::scene_plan_shape::{
    TargetSurface, colour_surface_overlaps, raw_msaa, scene_draws_anything, stored_extent,
    surface_target, target_bytes,
};
#[cfg(test)]
use super::scene_plan_spares::ArenaFamily;
#[cfg(test)]
use super::scene_plan_spares::{ArenaBytes, PlanSpares};
#[cfg(test)]
use super::scene_plan_spares::{GuestAttr, arena_reserve, arena_reserve_filled, layout_hash};
#[cfg(test)]
use super::scene_plan_state::DrawStateScene;
#[cfg(test)]
use super::scene_plan_state::{reset_scene_hash_spellings, scene_hash_spelling_count};
#[cfg(test)]
use super::scene_plan_surface::SelfWindowSource;
#[cfg(test)]
use super::scene_plan_surface::depth_key;
#[cfg(test)]
use super::scene_plan_surface::depth_key_samples;
#[cfg(test)]
use super::scene_plan_surface::depth_load_adopts;
#[cfg(test)]
use super::scene_plan_surface::{
    ByteCopy, ColourConvertSpec, ColourRef, ConvertBind, DepthKey, DepthPlane, DepthSampleSpec,
    GuestDecodeSpec, GuestEncodeSpec, SampleBind, depth_bytes, fix_alpha_not_stored,
};
#[cfg(test)]
use super::scene_plan_texture::PlannedGuestDecode;
#[cfg(test)]
use super::scene_plan_texture::SelfWindowDedupKey;
#[cfg(test)]
use super::scene_plan_texture::sampler_key;
#[cfg(test)]
use super::scene_plan_texture::scratch_spans_race;
#[cfg(test)]
use super::scene_plan_texture::{ColourSamplePlan, TextureDedup};
#[cfg(test)]
use super::scene_plane_geometry::PlaneBytes;
#[cfg(test)]
use super::scene_plane_geometry::PlaneRange;
#[cfg(test)]
use super::scene_plane_geometry::PlaneRect;
#[cfg(test)]
use super::scene_plane_geometry::PlaneRequest;
#[cfg(test)]
use super::scene_plane_geometry::PlaneSegment;
#[cfg(test)]
use super::scene_plane_geometry::plane_copy_rects;
#[cfg(test)]
use super::scene_plane_patch::plane_patch_groups;
#[cfg(test)]
use super::scene_readback::*;
#[cfg(test)]
use super::scene_renderer::{
    GxmChainOutcome, GxmChainTarget, GxmSceneOutcome, GxmSceneRenderer, plan_rest,
};
#[cfg(test)]
use super::scene_resource_pool::*;
#[cfg(test)]
use super::scene_resource_shape::SceneNeeds;
#[cfg(test)]
use super::scene_resource_shape::ScenePoolMeta;
#[cfg(test)]
use super::scene_resource_shape::SceneShape;
#[cfg(test)]
use super::scene_resources::box_downscale_2x;
#[cfg(test)]
use super::scene_resources::colour_store_unread;
#[cfg(test)]
use super::scene_resources::upscale_nearest_2x;
#[cfg(test)]
use super::scene_retained_colour::{ColourImage, LiveColour};
#[cfg(test)]
use super::scene_retained_targets::{
    DepthWritebackPlan, RETAINED_CAP, RetainedKey, RetainedTargets, depth_writeback_plan,
    retained_key,
};
#[cfg(test)]
use super::scene_retained_targets::{RETAINED_TTL_FRAMES, depth_writeback_plan_mode};
#[cfg(test)]
use super::scene_sample_plan::depth_sample_shape;
#[cfg(test)]
use super::scene_sample_plan::{DepthSampleSource, depth_sample_lookup, retain_depth_flags};
#[cfg(test)]
use super::scene_scratch_record::guest_encode_dispatch;
#[cfg(test)]
use super::scene_seed_plan::{
    OverlapSeed, SeedJudgement, gpu_seed_judged, overlap_seed_judged, seed_claimer_detail,
    standing_detail,
};
#[cfg(test)]
use super::scene_seed_plan::{gpu_seed, overlap_seed};
#[cfg(test)]
use super::scene_self_window::SelfDecision;
#[cfg(test)]
use super::scene_self_window::SelfWindowSpecCache;
#[cfg(test)]
use super::scene_self_window::classify;
#[cfg(test)]
use super::scene_self_window::reset_wins_probes;
#[cfg(test)]
use super::scene_self_window::self_window_spec;
#[cfg(test)]
use super::scene_self_window::self_wins;
#[cfg(test)]
use super::scene_self_window::wins_probe_count;
#[cfg(test)]
use super::scene_shape_detail::mixed_plane_detail;
#[cfg(test)]
use super::scene_state::*;
#[cfg(test)]
use super::scene_substitute_clone::SubstituteAction;
#[cfg(test)]
use super::scene_substitute_clone::apply_substitute_clone;
#[cfg(test)]
use super::scene_substitute_memo::judged_count;
#[cfg(test)]
use super::scene_substitute_memo::reset_judged;
#[cfg(test)]
use super::scene_target_encode::encode_texel;
#[cfg(test)]
use super::scene_target_encode::{encode_guest_rows, encode_guest_texels};
#[cfg(test)]
use super::scene_target_spelling::{TARGET_SAMPLE_SLACK, fill_scratch};
#[cfg(test)]
use super::scene_target_spelling::{descriptor_bytes, descriptor_is_wide, guest_bytes_per_pixel};
#[cfg(test)]
use super::scene_target_spelling::{encode_supported, target_descriptor};
#[cfg(test)]
use super::scene_target_texel_decode::{
    decode_float_rows, decode_float_texel, decode_snorm8_rows, decode_wide_descriptor_texel,
    snorm8_half_table,
};
#[cfg(test)]
use super::scene_texel_spelling::encode_se5;
#[cfg(test)]
use super::scene_texture_shape::texture_filter_linear;
#[cfg(test)]
use super::scene_texture_shape::texture_guest_bytes;
#[cfg(test)]
use super::scene_texture_shape::texture_shape;
#[cfg(test)]
use super::scene_texture_shape::{
    mip_generation_supported, rg32_to_half_into, rg32_upload_format, texture_format_fits,
    texture_format_usable,
};
#[cfg(test)]
use super::shader::dest_input_spirv;
#[cfg(test)]
use super::shader::wgsl_to_spirv;
#[cfg(test)]
use super::texture_cache::TextureCache;
#[cfg(test)]
use super::translate::{
    ColourKind, address_mode, cull_flags, guest_blend_state_spellable, has_stencil,
    target_sample_count,
};
#[cfg(test)]
use super::translate::{alpha_single_write_mask, colour_write_mask};
#[cfg(test)]
use super::translate::{
    blend_component, choose_gxm_depth_format, compare_op, depth_test_needed, guest_blend_needed,
};
#[cfg(test)]
use super::{Device, VulkanError};
#[cfg(test)]
use crate::gxm::{ZFix, inject_clip_fixup};
#[cfg(test)]
use crate::vulkan::refusal::refusal_counts;
#[cfg(test)]
use ash::vk;
#[cfg(test)]
use std::collections::HashMap;
#[cfg(test)]
use std::sync::Arc;
#[cfg(test)]
use texture::*;
#[cfg(test)]
use vitars_platform::gpu::{GxmDraw, GxmTexture, RenderScene, SCE_GXM_VIEWPORT_DISABLED};
#[cfg(test)]
use vitars_platform::gpu::{TexelSeam, Texels};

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
#[cfg(test)]
mod tests;
mod texture;
mod vertex_cache;
mod vertex_format;
mod vertex_keys;
mod vertex_pack;
mod window_fill_record;
