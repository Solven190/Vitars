//! Planning one draw state whole, on a cache miss:
//! every gate, the link, the attribute and sampler
//! lists and pipeline selection, in the order they
//! always ran, then the result held in the
//! draw-state cache for the next draw of the state.
//! Recorded split of `scene.rs` (the restructure's
//! sub-plan slice, `docs/vulkan-restructure.md`,
//! gate 3); the renderer state it drives stands
//! behind `scene_draw_host`.

use ash::vk;
use vitars_platform::gpu::{GxmDraw, GxpRecompile, RenderScene, SCE_GXM_VIEWPORT_DISABLED};

use crate::gxm::{
    DEPTH_FIT_RECIP_W, attr_fill, draw_dual_source, fragment_has_dual_plan, fragment_reads_dest,
    gxm_viewport_depth, gxp_attr_interface_fold, gxp_guest_attr_spec,
};

use super::Device;
use super::IneligibleReason;
use super::draw::StencilRefs;
use super::pipeline_key::{PipelineKey, VertexLayoutAttr};
use super::refusal::note_texture_refusal;
use super::scene_draw_gate::store_window_detail;
use super::scene_draw_host::DrawPlanHost;
use super::scene_draw_shape::{effective_cull_mode, fragment_elided};
use super::scene_draw_state::{DrawStateCache, DrawStateEntry, DrawStateKey, PlannedDrawState};
use super::scene_draw_vertex_pack::pack_vertex_layout;
use super::scene_gates::{PlanResult, refuse, refuse_detail, refuse_detail_keyed};
use super::scene_plan_scene::PlannedScene;
use super::scene_plan_spares::{GuestAttr, layout_hash};
use super::scene_plan_state::DrawStateScene;
use super::translate::{
    ColourKind, cull_flags, guest_blend_state_spellable, has_stencil, primitive_has_faces,
    stencil_is_default,
};

/// The viewport and scissor one draw state spells, or
/// `None` past every device's viewport bounds. Both are
/// guest-extent rectangles,
/// judged against the guest extent and scaled whole
/// onto a scaled pass. Computed on a draw-state miss
/// and held in the entry; the refusal a `None` earns
/// still lands where it always did, at the draw's end.
fn planned_state_viewport(
    gxp: &GxpRecompile,
    draw: &GxmDraw,
    planned: &PlannedScene,
) -> Option<(vk::Viewport, vk::Rect2D)> {
    let guest_width = planned.width / planned.scale;
    let guest_height = planned.height / planned.scale;
    let (vx, vy, vw, vh) = match planned_viewport(gxp, guest_width, guest_height) {
        Some((x, y, w, h)) => {
            let scale = planned.scale as f32;
            (x * scale, y * scale, w * scale, h * scale)
        }
        None => return None,
    };
    let viewport = vk::Viewport {
        x: vx,
        y: vy,
        width: vw,
        height: vh,
        min_depth: 0.0,
        max_depth: 1.0,
    };
    let scissor = match draw.region_clip.rect_in(guest_width, guest_height) {
        Some((x, y, w, h)) => vk::Rect2D {
            offset: vk::Offset2D {
                x: (x * planned.scale) as i32,
                y: (y * planned.scale) as i32,
            },
            extent: vk::Extent2D {
                width: w * planned.scale,
                height: h * planned.scale,
            },
        },
        None => vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D {
                width: planned.width,
                height: planned.height,
            },
        },
    };
    Some((viewport, scissor))
}

/// The first twelve depth-block words one draw state
/// spells: the scene depth mapping, the sign and depth
/// fit placeholders `plan_scene` patches the measured
/// verdict into, the viewport depth mapping, its y
/// sense and the disabled-viewport window. The texture
/// biases after them are the draw's bindings and spell
/// per draw.
fn depth_block_head(
    scene: &RenderScene,
    gxp: &GxpRecompile,
    planned: &PlannedScene,
    pair_key: u64,
) -> [u32; 12] {
    let (z_scale, z_offset) = gxm_viewport_depth(&gxp.viewport, pair_key);
    let y_sense = if gxp.viewport[3] > 0.0 { -1.0 } else { 1.0 };
    let window = if gxp.viewport_enable == SCE_GXM_VIEWPORT_DISABLED {
        [1.0, 2.0 / planned.width as f32, 2.0 / planned.height as f32]
    } else {
        [0.0; 3]
    };
    [
        scene.depth_min,
        scene.depth_scale,
        1.0,
        3.0,
        DEPTH_FIT_RECIP_W.0,
        DEPTH_FIT_RECIP_W.1,
        z_scale,
        z_offset,
        y_sense,
        window[0],
        window[1],
        window[2],
    ]
    .map(f32::to_bits)
}

/// Plan one draw state whole, on a cache miss:
/// every gate, the link, the attribute and sampler
/// lists and pipeline selection, in the order they
/// always ran, then hold the result in the
/// draw-state cache for the next draw of the state,
/// in this scene or a later frame's.
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_draw_state<H: DrawPlanHost>(
    host: &mut H,
    device: &Device,
    scene: &RenderScene,
    draw: &GxmDraw,
    gxp: &GxpRecompile,
    depth_format: vk::Format,
    render_pass: vk::RenderPass,
    limits: &vk::PhysicalDeviceLimits,
    planned: &PlannedScene,
    state_scene: DrawStateScene,
    key: DrawStateKey,
    dual_source: Option<bool>,
    draw_state: &mut DrawStateCache,
) -> PlanResult<PlannedDrawState> {
    if primitive_has_faces(gxp.primitive)
        && cull_flags(effective_cull_mode(&draw.space, gxp.cull_mode)).is_none()
    {
        return refuse_detail(
            IneligibleReason::BlendState,
            format!("cull mode {}", gxp.cull_mode),
        );
    }
    if !has_stencil(depth_format) && !stencil_is_default(&gxp.stencil, gxp.two_sided) {
        return refuse(IneligibleReason::StencilState);
    }

    let alpha_single = state_scene.alpha_single;
    let colour_masked_off = key.colour_masked_off;
    // The recovered-blend lowering is pushed into the
    // shader crate from its knob, as the wgpu pipeline
    // builder does before linking.
    let _ = crate::gpu_state::gxp_dest_blend_lowering();
    // Judged once per draw: the link options and the pair
    // key both read it, and each judgement takes memo locks.
    let dual_source = dual_source.unwrap_or_else(|| draw_dual_source(gxp));
    let linked = match vitars_shader::link_programs_memo_arc(
        &gxp.vprog,
        &gxp.fprog,
        vitars_shader::LinkOptions {
            // As the wgpu chain asks: a linear destination
            // read blends from the second source in the
            // ROP, with no pass split or attachment copy.
            // A raw64 target cannot blend, so it keeps
            // the copy.
            dual_source: device.dual_src_blend()
                && planned.colour != ColourKind::Raw64
                && dual_source,
            raw_units: 0,
            raw64_output: planned.colour == ColourKind::Raw64,
            dest_multisampled: planned.samples > 1 && fragment_reads_dest(&gxp.fprog),
            // What the guest bound, as the wgpu chain
            // hands it to the link: the surplus lanes
            // bake as constants and a plain-integer
            // attribute fetches as an integer, which
            // is what lets the packed row below spell
            // those attributes natively. The same spec
            // the patcher-time prelink carries, so the
            // memo answers instead of a second link.
            guest_attrs: gxp_guest_attr_spec(gxp),
            colour_output_masked_off: colour_masked_off,
            alpha_to_red: alpha_single,
            // A unit bound at exactly zero LOD bias samples without the bias
            // lane; the mask is in the draw-state key beside the blend state.
            zero_bias_units: key.zero_bias_units,
            patched_against: (!gxp.fprog_patched_vprog.is_empty())
                .then(|| gxp.fprog_patched_vprog.clone()),
        },
    ) {
        Ok(linked) => linked,
        // The link error names the exact gap (the blocked
        // instruction, the unfed register); discarding it
        // left a whole-frame software fallback unexplained.
        Err(error) => {
            return refuse_detail(
                IneligibleReason::LinkFailed,
                format!("link failed: {error}"),
            );
        }
    };
    // A module linked for the native f16 arm refuses on
    // a device without the feature rather than failing
    // shader creation; the memo keys on the arm, so
    // this only fires if the arm changed under us.
    if !device.shader_float16() && linked.wgsl.contains("enable f16") {
        return refuse_detail(
            IneligibleReason::LinkFailed,
            "linked module enables f16".to_string(),
        );
    }
    // Judged after the link, where a dual-source or
    // recovered dest blend replacing the guest equations
    // is known: only an equation the pipeline blends
    // with can refuse for an unspellable factor.
    if !guest_blend_state_spellable(
        gxp.blend_state,
        gxp.fragment_program_enabled,
        planned.colour == ColourKind::Raw64,
        alpha_single,
        linked.dual_source,
        linked.dest_blend.is_some(),
    ) {
        return refuse_detail(
            IneligibleReason::BlendState,
            format!("blend state {:?}", gxp.blend_state),
        );
    }
    // A fragment whose colour cannot land and whose
    // body has no other effect is elided whole: it
    // reads no destination, blends through no second
    // source and shades no sample, whatever the
    // linked module spells.
    let fragment_elided = fragment_elided(
        planned.depth_only,
        alpha_single,
        gxp.blend_state[0],
        gxp.fragment_program_enabled,
        &linked.wgsl,
    );
    // A destination read the dual-source lowering did
    // not take is served by an attachment copy bound at
    // set 3 binding 1, split from the pass before the
    // draw, exactly as the wgpu chain serves it; a
    // recovered ALU blend blends through the pipeline.
    // A depth-only pass has no colour attachment for
    // a destination read to name, in place or copied,
    // where the fragment body stands.
    if planned.depth_only && linked.reads_dest_color && !fragment_elided {
        return refuse_detail(
            IneligibleReason::DestinationBlend,
            "depth-only draw reads the destination colour".to_string(),
        );
    }
    if linked.dual_source && !fragment_elided && !device.dual_src_blend() {
        return refuse_detail(
            IneligibleReason::DestinationBlend,
            "linked module lowered to dual-source on a device without it".to_string(),
        );
    }
    // A multisampled destination read names its sample
    // index, so it shades per sample; without the
    // feature every sample would read the same texel.
    if planned.samples > 1
        && !fragment_elided
        && linked.reads_dest_color
        && !linked.dual_source
        && !device.sample_rate_shading()
    {
        return refuse_detail(
            IneligibleReason::DestinationBlend,
            "multisampled destination read needs sample-rate shading".to_string(),
        );
    }
    if linked.reads_dest_color
        && !fragment_elided
        && !planned.dest_input
        && !device.format_features(planned.colour.format()).contains(
            vk::FormatFeatureFlags::SAMPLED_IMAGE
                | vk::FormatFeatureFlags::TRANSFER_DST
                | vk::FormatFeatureFlags::TRANSFER_SRC,
        )
    {
        return refuse_detail(
            IneligibleReason::DestinationBlend,
            format!(
                "colour format {:?} cannot be sampled and copied for a destination read",
                planned.colour.format()
            ),
        );
    }
    if !gxp.frag_store_windows.is_empty() || !linked.fragment_bindings.store_windows.is_empty() {
        let (key, detail) = store_window_detail(
            &gxp.frag_store_windows,
            &linked.fragment_bindings.store_windows,
        );
        return refuse_detail_keyed(IneligibleReason::StoreWindow, key, || detail);
    }
    // Memory windows bind below, once the pipeline key
    // names them; a capture/link count disagreement or a
    // window over this scene's own surfaces refuses there
    // with the exact shape. A window the link does not
    // declare is not read, as on the wgpu chain.
    let mem_specs = [
        &linked.vertex_bindings.mem_windows,
        &linked.fragment_bindings.mem_windows,
    ];
    let mem_captured = [&gxp.mem_windows, &gxp.frag_mem_windows];
    for (stage, (spec, captured)) in mem_specs.iter().zip(mem_captured).enumerate() {
        if !spec.is_empty() && spec.len() != captured.len() {
            return refuse_detail(
                IneligibleReason::MemoryWindow,
                format!(
                    "stage {stage} link declares {} window(s), capture carried {}",
                    spec.len(),
                    captured.len()
                ),
            );
        }
    }

    // Vertex layout: every linked attribute fed by the
    // guest attribute at its base lane, packed native
    // where the vertex stage fetches the guest format
    // exactly and repacked to vec4<f32> where it cannot
    // (see `vertex_pack`), the linker's surplus fill
    // above the guest's component count either way.
    // Recycled buffers: a cache hit returns these
    // allocations, so a steady frame allocates none.
    let mut vertex_layout = std::mem::take(&mut host.spares().vertex_layout);
    vertex_layout.reserve(linked.vertex_bindings.attributes.len());
    let mut guest_attrs = std::mem::take(&mut host.spares().guest_attrs);
    guest_attrs.reserve(linked.vertex_bindings.attributes.len());
    for attr in &linked.vertex_bindings.attributes {
        // An integer-fetched attribute fetches as an
        // integer the shader converts (see
        // `vertex_pack`), and two attributes may read
        // one guest lane; neither refuses the scene.
        if attr.location >= limits.max_vertex_input_attributes {
            return refuse(IneligibleReason::Attribute);
        }
        // An attribute the guest never bound reads its
        // fill on every lane; an overhanging or over-wide
        // binding clamps and zero-fills through the
        // bounds-safe component read, as on the wgpu chain.
        let guest = gxp
            .attributes
            .iter()
            .find(|g| g.reg_index as u32 == attr.base_lane)
            .copied();
        if let Some(guest) = guest
            && !matches!(guest.gxm_format, 0..=10)
        {
            return refuse(IneligibleReason::Attribute);
        }
        let fill: [f32; 4] = std::array::from_fn(|c| attr_fill(c, attr.surplus_fill[c].value()));
        let observed: [bool; 4] = std::array::from_fn(|c| attr.surplus_fill[c].observed());
        vertex_layout.push(VertexLayoutAttr {
            location: attr.location,
            offset: 0,
            format: vk::Format::UNDEFINED,
        });
        guest_attrs.push(GuestAttr {
            guest,
            fill,
            observed,
            int_fetch: attr.int_fetch,
            guest_components: attr.guest_components,
        });
    }
    if vertex_layout.len() as u32 > limits.max_vertex_input_attributes {
        return refuse(IneligibleReason::ResourceLimit);
    }
    // The packed spelling, priced once here: the
    // pipeline key carries it, the geometry cache key
    // names it, and the draw state holds it for the
    // repack. A format this device cannot fetch from
    // a vertex buffer keeps the repacked lane.
    let (packed, packed_stride) = pack_vertex_layout(&guest_attrs, |format| {
        device
            .buffer_format_features(format)
            .contains(vk::FormatFeatureFlags::VERTEX_BUFFER)
    });
    for (layout, attr) in vertex_layout.iter_mut().zip(&packed) {
        layout.offset = attr.offset;
        layout.format = attr.format;
    }

    // Samplers: 2D and cube, each unit bound exactly once.
    // A three-coordinate binding the container does not
    // declare cube is a volume texture, which this slice
    // does not upload, and a raw binding reads words no
    // sampled image here spells.
    // The key's unit lists are built directly; the
    // texture loop below reads unit and cube-ness from
    // the linked bindings again rather than a second
    // pair of per-draw vectors naming the same slots.
    let mut sampler_units = std::mem::take(&mut host.spares().sampler_units);
    sampler_units.reserve(linked.fragment_bindings.samplers.len());
    for binding in &linked.fragment_bindings.samplers {
        // Two bindings may name one unit; each slot binds
        // that unit's texture, as on the wgpu chain.
        if binding.raw || (binding.coords >= 3 && !binding.cube) {
            note_texture_refusal(format!(
                "binding unit {} raw {} coords {} cube {}",
                binding.unit, binding.raw, binding.coords, binding.cube
            ));
            return Err(IneligibleReason::Texture.into());
        }
        sampler_units.push(binding.unit);
    }
    let mut vertex_sampler_units = std::mem::take(&mut host.spares().vertex_sampler_units);
    vertex_sampler_units.reserve(linked.vertex_bindings.samplers.len());
    for binding in &linked.vertex_bindings.samplers {
        if binding.raw || (binding.coords >= 3 && !binding.cube) {
            return refuse_detail(
                IneligibleReason::VertexSampler,
                format!(
                    "binding unit {} raw {} coords {} cube {}",
                    binding.unit, binding.raw, binding.coords, binding.cube
                ),
            );
        }
        vertex_sampler_units.push(binding.unit);
    }
    let sampler_total = sampler_units.len() + vertex_sampler_units.len();
    if sampler_units.len() as u32 > limits.max_per_stage_descriptor_samplers
        || vertex_sampler_units.len() as u32 > limits.max_per_stage_descriptor_samplers
        || sampler_units.len() as u32 > limits.max_per_stage_descriptor_sampled_images
        || vertex_sampler_units.len() as u32 > limits.max_per_stage_descriptor_sampled_images
        || sampler_total as u32 > limits.max_descriptor_set_samplers
        || sampler_total as u32 > limits.max_descriptor_set_sampled_images
        || limits.max_per_stage_descriptor_uniform_buffers < 2
        || limits.max_descriptor_set_uniform_buffers < 1
    {
        return refuse_detail(
            IneligibleReason::ResourceLimit,
            format!(
                "samplers fragment {} vertex {} per-stage {} set {}",
                sampler_units.len(),
                vertex_sampler_units.len(),
                limits.max_per_stage_descriptor_samplers,
                limits.max_descriptor_set_samplers
            ),
        );
    }

    let pipeline_key = PipelineKey {
        vprog: gxp.vprog.clone(),
        fprog: gxp.fprog.clone(),
        patched: gxp.fprog_patched_vprog.clone(),
        colour_masked_off,
        attr_interface: gxp_attr_interface_fold(&linked.vertex_bindings.attributes),
        vertex_layout,
        // The programs in the key already state each unit's
        // dimension; the layout names units alone.
        sampler_units,
        vertex_sampler_units,
        mem_windows: mem_specs.map(|spec| {
            (!spec.is_empty()).then(|| vitars_shader::module::mem_window_storage(spec))
        }),
        vsa_lanes: linked.vertex_bindings.sa_lane_count,
        fsa_lanes: linked.fragment_bindings.sa_lane_count,
        blend_state: gxp.blend_state,
        fragment_program_enabled: gxp.fragment_program_enabled,
        depth_write: gxp.depth_write,
        depth_func: gxp.depth_func,
        depth_bias: gxp.depth_bias,
        cull_mode: effective_cull_mode(&draw.space, gxp.cull_mode),
        stencil: gxp.stencil,
        two_sided: gxp.two_sided,
        depth_format,
        colour: planned.colour,
        alpha_single,
        samples: planned.samples,
        needs_dest: linked.reads_dest_color && !fragment_elided,
        dest_input: planned.dest_input,
        fragment_elided,
        dual_source: linked.dual_source,
        dest_blend: linked.dest_blend,
        primitive: gxp.primitive,
        depth_clamp: device.depth_clamp(),
        depth_only: planned.depth_only,
        depthless: planned.depth_unused,
        zero_bias_units: key.zero_bias_units,
    };
    let pipeline_started = std::time::Instant::now();
    let pipeline = host.pipeline(device, pipeline_key, &linked, render_pass);
    host.plan_split().pipeline += pipeline_started.elapsed();
    let pipeline = pipeline?;

    let mut layout_key = std::mem::take(&mut host.spares().layout_key);
    layout_key.reserve(guest_attrs.len());
    layout_key.extend(guest_attrs.iter().zip(&packed).map(
        |(GuestAttr { guest, fill, .. }, attr)| {
            (
                guest.map_or(0, |guest| guest.offset as u32),
                guest.map_or(9, |guest| guest.gxm_format),
                guest.map_or(0, |guest| guest.components),
                fill.map(f32::to_bits),
                attr.format.as_raw() as u32,
            )
        },
    ));
    let layout_hash = layout_hash(&layout_key);
    let pair_key = host.clip_pair_key(gxp, dual_source);
    let viewport = planned_state_viewport(gxp, draw, planned);
    let stencil_refs = StencilRefs {
        front: gxp.stencil[6] & 0xff,
        back: if gxp.two_sided {
            gxp.stencil[13] & 0xff
        } else {
            gxp.stencil[6] & 0xff
        },
    };
    let viewport_enabled = gxp.viewport_enable != SCE_GXM_VIEWPORT_DISABLED;
    let needs_dest = linked.reads_dest_color && !fragment_elided;
    let depth_head = depth_block_head(scene, gxp, planned, pair_key);
    let state_id = draw_state.insert(DrawStateEntry {
        key,
        dual_source,
        dual_possible: fragment_has_dual_plan(&gxp.fprog),
        state: PlannedDrawState {
            state_id: 0,
            pipeline,
            linked: linked.clone(),
            guest_attrs: guest_attrs.clone(),
            packed: packed.clone(),
            layout_key: layout_key.clone(),
            layout_hash,
            packed_stride,
            pair_key,
            viewport,
            stencil_refs,
            viewport_enabled,
            needs_dest,
            depth_head,
        },
    });
    Ok(PlannedDrawState {
        state_id,
        linked,
        guest_attrs,
        packed,
        layout_key,
        layout_hash,
        pipeline,
        pair_key,
        viewport,
        stencil_refs,
        viewport_enabled,
        needs_dest,
        depth_head,
        packed_stride,
    })
}

/// Effective sampler LOD clamp: Vulkan requires `minLod <= maxLod`, so
/// a guest `lod_min` past the chain's last level clamps to it.
pub(crate) fn effective_lod_min(lod_min: u32, levels: u32) -> u32 {
    lod_min.min(15).min(levels.saturating_sub(1))
}

/// The Vulkan viewport rectangle for one draw, or `None` only
/// past every device's viewport bounds. The shapes spell as
/// the shared fallback helper spells them: disabled, all-zero,
/// non-finite and zero-scale viewports cover the whole target,
/// and a negative xScale takes its magnitude, as the yScale
/// already does here. Refusing those shapes instead only
/// loses the frame to that same picture on the fallback.
pub(crate) fn planned_viewport(
    gxp: &GxpRecompile,
    width: u32,
    height: u32,
) -> Option<(f32, f32, f32, f32)> {
    if gxp.viewport_enable == SCE_GXM_VIEWPORT_DISABLED
        || gxp.viewport.iter().all(|value| *value == 0.0)
        || !gxp.viewport.iter().all(|value| value.is_finite())
        || gxp.viewport[1] == 0.0
        || gxp.viewport[3] == 0.0
    {
        return Some((0.0, 0.0, width as f32, height as f32));
    }
    // A Vulkan viewport may extend past the framebuffer; the
    // scissor clips it, so the guest rectangle is exact here
    // where the wgpu helper must clamp it into the target.
    // Only a rectangle past every device's viewport bounds
    // (16384 at the Vulkan floor) refuses.
    let (x, y) = (
        gxp.viewport[0] - gxp.viewport[1].abs(),
        gxp.viewport[2] - gxp.viewport[3].abs(),
    );
    let (w, h) = (2.0 * gxp.viewport[1].abs(), 2.0 * gxp.viewport[3].abs());
    (x >= -16384.0 && y >= -16384.0 && w <= 16384.0 && h <= 16384.0).then_some((x, y, w, h))
}
