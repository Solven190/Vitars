//! Planning a scene and its draws before any Vulkan object
//! for the scene is created.

use super::*;

use ash::vk::Handle as _;

/// First-match hash indexes over one scene's planned
/// textures, one a dedup class. Each replaces a linear
/// `position` scan over every texture planned so far -
/// quadratic in a scene's distinct textures - and answers
/// the same first planned index the scan did: a class
/// inserts only on a miss, so the held index is the first
/// spelling planned, and a hit clones nothing.
#[derive(Default)]
pub(super) struct TextureDedup {
    /// Uploaded and retained-cache textures, by content
    /// identity plus every property that changes the image.
    pub(super) identity: HashMap<(u64, u32, u32, i32, u32, u32), usize>,
    /// Direct retained binds, by sample format, image, view.
    pub(super) direct: HashMap<(i32, u64, u64), usize>,
    /// Retained conversions, bucketed by a hash of exactly
    /// the fields the dedup compares; the bucket keeps
    /// insertion order and the exact compare still decides,
    /// so a hash collision costs a compare, never a wrong
    /// texture.
    pub(super) convert: HashMap<u64, Vec<usize>>,
    /// Self windows, by extent, format, spec, gamma, source.
    pub(super) self_window: HashMap<(u32, u32, i32, ColourConvertSpec, bool, SelfWindowSource), usize>,
    /// Depth plane conversions, by format, extent, spec,
    /// source image, source samples and expansion.
    pub(super) depth: HashMap<(i32, u32, u32, DepthSampleSpec, u64, u32, bool), usize>,
}

impl TextureDedup {
    /// Empty every index for the next scene, keeping the
    /// map allocations. Convert buckets drop with their
    /// keys: keeping cleared buckets would grow the map
    /// by every hash any scene ever named.
    pub(super) fn clear(&mut self) {
        // Destructured whole: a sixth index must fail to
        // compile here until it clears too, never stale.
        let Self {
            identity,
            direct,
            convert,
            self_window,
            depth,
        } = self;
        identity.clear();
        direct.clear();
        convert.clear();
        self_window.clear();
        depth.clear();
    }
}

/// The direct binds of one scene indexed by the draw,
/// stage and unit they answer, first bind winning - the
/// same answer the per-sampler linear find gave, without
/// rescanning every bind for every sampler of every draw,
/// and without cloning the bind for a dedup hit.
fn direct_bind_index(direct: &DirectBinds) -> HashMap<(usize, bool, u32), &SampleBind> {
    let mut index = HashMap::with_capacity(direct.len());
    for (draw, vertex, unit, bind) in direct {
        index.entry((*draw, *vertex, *unit)).or_insert(bind);
    }
    index
}

/// A hash of exactly the fields the conversion dedup
/// compares: extent, levels and sample format, then the
/// shader spelling's spec, source image and gamma, or
/// the byte spelling's row shape and copies.
fn convert_dedup_hash(
    width: u32,
    height: u32,
    levels: u32,
    gamma: bool,
    cube: bool,
    sample_format: vk::Format,
    convert: &ConvertBind,
) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    (width, height, levels, cube, sample_format.as_raw()).hash(&mut hasher);
    match convert {
        ConvertBind::Shader { spec, source } => {
            0u8.hash(&mut hasher);
            spec.hash(&mut hasher);
            source.image.as_raw().hash(&mut hasher);
            gamma.hash(&mut hasher);
        }
        ConvertBind::Byte {
            copies,
            row_bytes,
            components,
            offset,
            texel_bytes,
            patch,
            decode,
            ..
        } => {
            1u8.hash(&mut hasher);
            (row_bytes, components, offset, texel_bytes, copies.len()).hash(&mut hasher);
            decode.hash(&mut hasher);
            for copy in copies {
                (
                    copy.source.image.as_raw(),
                    copy.guest_bpp,
                    copy.pitch_px,
                    copy.rows,
                    copy.shift,
                    copy.encode,
                )
                    .hash(&mut hasher);
            }
            patch.len().hash(&mut hasher);
            for group in patch {
                (
                    group.writer,
                    group.stencil,
                    group.source.image.as_raw(),
                    group.bytes.len(),
                )
                    .hash(&mut hasher);
                for byte in &group.bytes {
                    (byte.dst, byte.x, byte.y, byte.lane).hash(&mut hasher);
                }
            }
        }
    }
    hasher.finish()
}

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

/// Copy guest indices into `dst`, clamping every index
/// past the captured stream to the appended zero vertex
/// a robust fetch would have read, and whether any
/// index clamped.
pub(super) fn clamp_indices_into(
    dst: &mut [u8],
    indices: &[u8],
    index_u32: bool,
    vertex_count: usize,
) -> bool {
    assert_eq!(dst.len(), indices.len());
    let index_bytes = if index_u32 { 4 } else { 2 };
    let mut clamped = false;
    // Written from the guest bytes alone, every byte of
    // `dst` whole: the arena reservation it lands in is
    // filled in place, with no zero-fill under it and no
    // read of what it held.
    for (chunk, guest) in dst
        .chunks_exact_mut(index_bytes)
        .zip(indices.chunks_exact(index_bytes))
    {
        let index = if index_u32 {
            u32::from_le_bytes(guest.try_into().expect("four bytes"))
        } else {
            u16::from_le_bytes(guest.try_into().expect("two bytes")) as u32
        };
        if index as usize >= vertex_count {
            clamped = true;
            if index_u32 {
                chunk.copy_from_slice(&(vertex_count as u32).to_le_bytes());
            } else {
                chunk.copy_from_slice(&(vertex_count as u16).to_le_bytes());
            }
        } else {
            chunk.copy_from_slice(guest);
        }
    }
    let tail = dst.len() % index_bytes;
    if tail > 0 {
        let at = dst.len() - tail;
        dst[at..].copy_from_slice(&indices[at..]);
    }
    clamped
}

impl GxmSceneRenderer {
    /// Plan a whole scene, or refuse it whole. No scene resource is
    /// created here; pipelines and samplers may enter their caches,
    /// which is safe whether or not the scene then draws.
    pub(super) fn plan_scene(
        &mut self,
        device: &Device,
        scene: &RenderScene,
        start: ColourStart,
        pass_intent: PassIntent,
        direct: &DirectBinds,
        window_fills: &WindowFills,
    ) -> PlanResult<PlannedScene> {
        // The pipeline and sampler caches clear wholesale
        // at a chain or scene begin, never mid-chain: the
        // clear destroys objects in-flight submissions
        // name, and planned draws name pipelines by index.
        // A chain crossing the soft cap grows the caches
        // until the next begin, bounded by the hard caps
        // creation refuses past.
        // A depth-only pass plans at its depth extent
        // through an extent-only target: the dummy colour
        // kind spells planning arithmetic alone, and the
        // render pass created below carries no colour
        // attachment for it.
        let depth_only = depth_only_extent(scene);
        let synth;
        let target = match scene.target.as_ref() {
            Some(target) => target,
            None => match depth_only {
                Some((width, height)) => {
                    synth = RttTarget {
                        data_addr: 0,
                        width,
                        height,
                        format: 0,
                        gamma: false,
                        msaa_downscale: false,
                        multisample: 0,
                        stride_px: width,
                    };
                    &synth
                }
                None => return refuse(IneligibleReason::NoTarget),
            },
        };
        if target.width == 0
            || target.height == 0
            || target.width > vitars_platform::gpu::MAX_SURFACE_EXTENT
            || target.height > vitars_platform::gpu::MAX_SURFACE_EXTENT
        {
            return refuse(IneligibleReason::ResourceLimit);
        }
        if scene.draws.len() > (u32::MAX / 4) as usize {
            return refuse(IneligibleReason::ResourceLimit);
        }
        // A draw clipped away whole, or assembling no whole
        // primitive, contributes nothing whatever its state;
        // skipping it is exact. A scene
        // whose draws all skip is exactly its clear, so the gates
        // below do not refuse it.
        // The fixed-function count is zero for every shader draw in
        // the live builder, so the GXP count is the draw's own when
        // a shader pair is present.
        let skipped =
            |draw: &GxmDraw| !draw_rasterises_in(draw, target.width, target.height);
        let draws_anything = !scene.draws.iter().all(&skipped);
        // The attachments' sample count. A scene that draws
        // nothing is exactly its clear at any count, so it
        // stays single-sample and its depth hand-off keeps the
        // exact single-sample spelling.
        let mut samples = 1;
        if draws_anything {
            if diagnostic_knob_set() {
                return refuse_detail(IneligibleReason::DiagnosticKnob, "diagnostic knob set".to_string());
            }
            samples = if depth_only.is_some() {
                // No count is captured for a target-less
                // pass, and a forced count would invent
                // per-sample depth no guest surface holds.
                1
            } else if ColourKind::of(target) == ColourKind::Raw64 {
                1
            } else {
                target_sample_count(
                    target.multisample,
                    target.msaa_downscale,
                    vitars_platform::knobs::msaa_mode(),
                )
                .ok_or_else(|| refuse_err(IneligibleReason::TargetMsaa))?
            };
        }
        check_target_extent(device, target.width, target.height)
            .map_err(|_| refuse_err(IneligibleReason::ResourceLimit))?;
        // A raw multisample surface's stored grid is an
        // image extent of its own: past the surface cap or
        // the device's, the scene refuses by name.
        let raw = draws_anything && raw_msaa(target);
        let (stored_width, stored_height) = if raw {
            stored_extent(target)
        } else {
            (target.width, target.height)
        };
        if stored_width > vitars_platform::gpu::MAX_SURFACE_EXTENT
            || stored_height > vitars_platform::gpu::MAX_SURFACE_EXTENT
        {
            return refuse_detail(
                IneligibleReason::TargetMsaa,
                format!(
                    "raw msaa stored extent {stored_width}x{stored_height} past surface cap"
                ),
            );
        }
        check_target_extent(device, stored_width, stored_height)
            .map_err(|_| refuse_err(IneligibleReason::ResourceLimit))?;
        let limits = device.limits();
        if limits.max_bound_descriptor_sets < 4 {
            return refuse(IneligibleReason::ResourceLimit);
        }
        // The depth format must attach at the scene's sample
        // count as well as at all: a multisampled pass whose
        // preferred format stops at one sample takes the next
        // format that carries the count, and a device with
        // none refuses the multisampling by name rather than
        // rasterising single-sample under a multisampled
        // target.
        // Whether anything in this scene can touch a
        // stencil plane: a named stencil surface, a draw
        // whose stencil state is not the guest default
        // (a draw without a program refuses whole later,
        // and keeps the stencil spelling it refused
        // under), a depth hand-off whose retained surface
        // a later load or sample may name either plane
        // of, or a surface retained for a later sample.
        // The hand-off's presence is `depth_intent`'s own
        // judgement, which the format choice below feeds
        // only through the retained key. Where none
        // stands, the attachment is float depth alone
        // (see `choose_gxm_depth_format`): the stencil
        // plane of the eight-byte texel was cleared,
        // loaded and stored for no reader, every pass.
        let stencil_needed = scene.stencil_addr != 0
            || pass_intent.retain_depth_sample
            || (crate::gpu_state::zls_on()
                && scene.depth_addr != 0
                && !scene.draws.is_empty()
                && scene.zls_control & 0x6 != 0)
            || scene
                .draws
                .iter()
                .filter(|draw| !skipped(draw))
                .any(|draw| {
                    draw.gxp
                        .as_ref()
                        .is_none_or(|gxp| !stencil_is_default(&gxp.stencil, gxp.two_sided))
                });
        let depth_candidates = [
            vk::Format::D32_SFLOAT_S8_UINT,
            vk::Format::D24_UNORM_S8_UINT,
            vk::Format::D32_SFLOAT,
            vk::Format::D16_UNORM,
        ];
        let depth_format = choose_gxm_depth_format(
            &depth_candidates.map(|format| {
                let features = if samples == 1
                    || device
                        .image_sample_counts(format, vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)
                        .is_some_and(|counts| counts.contains(sample_flags(samples)))
                {
                    device.format_features(format)
                } else {
                    vk::FormatFeatureFlags::empty()
                };
                (format, features)
            }),
            stencil_needed,
        )
        .ok_or_else(|| {
            refuse_err(if samples > 1 {
                IneligibleReason::TargetMsaa
            } else {
                IneligibleReason::ResourceLimit
            })
        })?;
        if samples > 1 {
            // The colour attachment and its resolve, at the
            // guest's count: the format's own sample counts and
            // the framebuffer limits must both carry it.
            let colour_counts = device.image_sample_counts(
                ColourKind::of(target).format(),
                vk::ImageUsageFlags::COLOR_ATTACHMENT,
            );
            if !colour_counts.is_some_and(|counts| counts.contains(sample_flags(samples)))
                || !limits
                    .framebuffer_color_sample_counts
                    .contains(sample_flags(samples))
                || !limits
                    .framebuffer_depth_sample_counts
                    .contains(sample_flags(samples))
                || (has_stencil(depth_format)
                    && !limits
                        .framebuffer_stencil_sample_counts
                        .contains(sample_flags(samples)))
            {
                return refuse(IneligibleReason::TargetMsaa);
            }
        }
        // The colour target itself must attach and read back - and
        // take the seeding copy when composing - and the sampled
        // formats below must sample; checked per format where used,
        // this one up front.
        let colour = ColourKind::of(target);
        let colour_features = device.format_features(colour.format());
        let mut colour_required =
            vk::FormatFeatureFlags::COLOR_ATTACHMENT | vk::FormatFeatureFlags::TRANSFER_SRC;
        if colour != ColourKind::Raw64 {
            colour_required |= vk::FormatFeatureFlags::COLOR_ATTACHMENT_BLEND;
        }
        if start.loads() {
            // A single-sample load copies the retained image in;
            // a multisampled load uploads it as the seed texture
            // the seed draw loads per texel.
            colour_required |= vk::FormatFeatureFlags::TRANSFER_DST;
            if samples > 1 {
                colour_required |= vk::FormatFeatureFlags::SAMPLED_IMAGE;
            }
        }
        // A self window converts out of the attachment, so
        // the attachment format must sample. Judged on the
        // exact window spelling alone, before planning:
        // a binding the judgement then keeps on an earlier
        // answer costs the requirement, never correctness.
        let self_window_possible = depth_only.is_none()
            && samples == 1
            && scene.draws.iter().filter(|draw| !skipped(draw)).any(|draw| {
                draw.gxp.as_ref().is_some_and(|gxp| {
                    gxp.textures
                        .iter()
                        .chain(gxp.vertex_textures.iter())
                        .any(|bound| {
                            own_surface_sample_refused(
                                &bound.tex,
                                target.data_addr,
                                target_bytes(target),
                            ) && self_window_spec(&bound.tex, target, samples, colour, false)
                                .is_some()
                        })
                })
            });
        if self_window_possible {
            colour_required |= vk::FormatFeatureFlags::SAMPLED_IMAGE;
        }
        // A raw pass retaining its surface expands the
        // multisampled attachment per sample: the format
        // must sample at the guest count, or the raw grid
        // cannot be kept exact and the scene refuses by
        // name rather than resolving into it.
        let expand = if raw && pass_intent.retain_colour {
            let sampled_counts = device.image_sample_counts(
                colour.format(),
                vk::ImageUsageFlags::SAMPLED,
            );
            if !colour_features.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE)
                || !sampled_counts.is_some_and(|counts| counts.contains(sample_flags(samples)))
            {
                return refuse_detail(
                    IneligibleReason::TargetMsaa,
                    format!(
                        "raw msaa samples {samples} colour format {:?} cannot sample per-sample",
                        colour.format()
                    ),
                );
            }
            Some(self.expand_pipeline(device, samples, colour)?)
        } else {
            None
        };
        // A raw composition seed contracts the stored grid
        // per sample, naming its sample index: without
        // sample-rate shading every sample would load the
        // same stored texel, so the load refuses by name.
        // A raw clear needs no seed and still draws.
        if raw && start.loads() && !device.sample_rate_shading() {
            return refuse_detail(
                IneligibleReason::TargetMsaa,
                format!(
                    "raw msaa samples {samples} composition seed needs sample-rate shading"
                ),
            );
        }
        if depth_only.is_none() && !colour_features.contains(colour_required) {
            return refuse(IneligibleReason::ResourceLimit);
        }
        // The depth hand-off this scene asks for. `depth_intent`
        // carries the wgpu gates: an empty scene neither
        // loads nor stores, while a scene whose
        // draws all skip still loads and stores as named even
        // though its colour is exactly its clear - a chain
        // draws the empty sampled depth-only shape and the
        // all-skip depth-only shape where its store or a
        // later sample stands, each exactly its clear. A store, or a
        // load a retained surface
        // can serve, copies through the depth format, so a
        // device that cannot transfer that format refuses whole
        // rather than dropping the surface; a load with nothing
        // retained needs no copy and starts cleared.
        let intent = depth_intent(
            scene,
            target.width,
            target.height,
            depth_format,
            samples,
            crate::gpu_state::zls_on(),
        );
        let depth_load = intent.load.and_then(|key| {
            depth_load(&self.state.pending_depth, &self.state.depth, &key)
                .map(|image| (key, image.image, image.view))
        });
        // A load naming a surface retained at another
        // sample count or format has no exact spelling:
        // per-sample depth does not convert between counts,
        // and clearing over it would invent the surface.
        // A load with nothing retained at its address and
        // extent starts cleared, as before.
        if let Some(key) = intent.load
            && depth_load.is_none()
            && [&self.state.pending_depth, &self.state.depth]
                .iter()
                .any(|store| {
                    store.entries.keys().any(|held| {
                        held.0 == key.0 && held.1 == key.1 && held.2 == key.2 && *held != key
                    })
                })
        {
            return refuse_detail(
                IneligibleReason::TargetMsaa,
                format!(
                    "depth load {:#x} {}x{} samples {samples} retained at another count or format",
                    key.0, key.1, key.2
                ),
            );
        }
        // A surface a later pass samples is retained for the
        // chain whether or not the guest stores it, unless the
        // store already retains it. An empty sampled
        // depth-only pass retains its clear the same way,
        // as the wgpu chain registers its converted depth;
        // it still neither loads nor stores.
        let depth_sample_store = (pass_intent.retain_depth_sample
            && intent.store.is_none()
            && scene.depth_addr != 0)
        .then(|| {
            depth_key_samples(scene.depth_addr, target.width, target.height, depth_format, samples)
        });
        // A multisampled depth hand-off retains the
        // per-sample image itself, keyed by count, and
        // loads and stores by copies between same-count
        // attachments. The retained image carries transfer
        // and sampled usage at that count; a device whose
        // format cannot refuses by name.
        if samples > 1
            && (intent.store.is_some() || depth_load.is_some() || depth_sample_store.is_some())
            && !device
                .image_sample_counts(
                    depth_format,
                    vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
                        | vk::ImageUsageFlags::TRANSFER_SRC
                        | vk::ImageUsageFlags::TRANSFER_DST,
                )
                .is_some_and(|counts| counts.contains(sample_flags(samples)))
        {
            return refuse_detail(
                IneligibleReason::TargetMsaa,
                format!(
                    "msaa depth hand-off samples {samples} format {depth_format:?} cannot transfer per-sample"
                ),
            );
        }
        // The attachment no reader touches: no stencil
        // plane (which already covers a named stencil
        // surface, a hand-off and a later sample), no
        // load, store or sampled retention, and no draw
        // whose depth state needs the test. The pass
        // spells depthless, and the timing line counts
        // its passes and pixels.
        let depth_unused = depth_only.is_none()
            && !stencil_needed
            && intent.load.is_none()
            && intent.store.is_none()
            && depth_sample_store.is_none()
            && scene.draws.iter().filter(|draw| !skipped(draw)).all(|draw| {
                draw.gxp
                    .as_ref()
                    .is_some_and(|gxp| !depth_test_needed(gxp.depth_func, gxp.depth_write))
            });
        let depth_features = device.format_features(depth_format);
        if (intent.store.is_some() || depth_load.is_some() || depth_sample_store.is_some())
            && !depth_features.contains(
                vk::FormatFeatureFlags::TRANSFER_SRC | vk::FormatFeatureFlags::TRANSFER_DST,
            )
        {
            return refuse(IneligibleReason::DepthLoad);
        }
        // A scene whose destination readers the dual-source
        // lowering does not take reads the colour attachment
        // as an input attachment where the shape allows it:
        // single-sample (a multisampled read keeps its
        // per-sample copy), a colour kind that blends (raw64
        // words keep theirs), and a device that binds input
        // attachments at all. Judged before planning, so
        // every pipeline in the scene is built against the
        // pass variant the scene will draw in.
        let dest_input = depth_only.is_none()
            && dest_input_enabled()
            && samples == 1
            && colour != ColourKind::Raw64
            && dest_input_format(device, colour)
            && limits.max_per_stage_descriptor_input_attachments >= 1
            && limits.max_descriptor_set_input_attachments >= 1
            && scene.draws.iter().any(|draw| {
                !skipped(draw)
                    && draw.gxp.as_ref().is_some_and(|gxp| {
                        fragment_reads_dest(&gxp.fprog)
                            && !(device.dual_src_blend() && draw_dual_source(gxp))
                    })
            });
        if dest_input {
            note_dest_input();
        }
        // Internal resolution: the final pass at twice the
        // guest extent, only where every extent the pass
        // touches is either scaled with it or provably
        // extent-free. Single sample (the scale replaces
        // the guest's multisampling question, it does not
        // compound it), byte colour (the readback
        // box-resolves exactly), no destination or
        // self-window reads (texel-space reads of the
        // attachment), no window-POSITION or explicit-
        // derivative reads (pixel coordinates would double,
        // per-pixel differences halve), and no depth hand-off
        // (a retained depth surface names the guest extent). A GPU
        // composition seed blits upscaled in exact nearest
        // blocks, so the format must blit. Any other shape
        // keeps the pass native rather than refusing the
        // chain: the
        // setting sharpens the frames it can prove and
        // leaves the rest exactly as the device drew them.
        let scale = if depth_only.is_none()
            && pass_intent.scale > 1
            && draws_anything
            && samples == 1
            && !raw
            && matches!(colour, ColourKind::Unorm8 | ColourKind::Srgb8)
            && !self_window_possible
            && intent.load.is_none()
            && intent.store.is_none()
            && depth_sample_store.is_none()
            && !scene.draws.iter().any(|draw| {
                !skipped(draw)
                    && draw
                        .gxp
                        .as_ref()
                        .is_some_and(|gxp| fragment_reads_dest(&gxp.fprog))
            })
            && !scene.draws.iter().any(|draw| {
                !skipped(draw)
                    && draw
                        .gxp
                        .as_ref()
                        .is_some_and(|gxp| fragment_window_dependent(&gxp.fprog))
            })
            && target.width * 2 <= vitars_platform::gpu::MAX_SURFACE_EXTENT
            && target.height * 2 <= vitars_platform::gpu::MAX_SURFACE_EXTENT
            && check_target_extent(device, target.width * 2, target.height * 2).is_ok()
            && (!matches!(start, ColourStart::LoadGpu(_))
                || colour_features.contains(
                    vk::FormatFeatureFlags::BLIT_SRC | vk::FormatFeatureFlags::BLIT_DST,
                ))
            // A GPU seed decodes at the guest extent
            // into the attachment whole; a scaled pass
            // would need it upscaled, so it stays native.
            && !matches!(start, ColourStart::LoadSeed(_))
        {
            2
        } else {
            if pass_intent.scale > 1 {
                note_internal_resolution_native();
            }
            1
        };
        // Pipelines plan against the clear pass; the other
        // variants are compatible with it and created at
        // execution.
        let render_pass = self.render_pass_preserving(
            device,
            depth_format,
            colour,
            samples,
            false,
            false,
            false,
            false,
            dest_input,
            depth_only.is_some(),
            depth_unused,
            true,
        )?;
        let uniform_align = (limits.min_uniform_buffer_offset_alignment as usize).max(16);
        // An in-place load renders into the retained image
        // itself: single-sample, retained again by this
        // pass, and not also bound as a texture here, which
        // would be a feedback loop the seed copy hid.
        // A self window converts out of the attachment,
        // which an adopted image may not sample from: the
        // seed copy into the pooled attachment serves it.
        let adopt_colour = depth_only.is_none()
            && pass_intent.adopt_colour
            && scale == 1
            && !self_window_possible
            && samples == 1
            && pass_intent.retain_colour
            && matches!(&start, ColourStart::LoadGpu(colour)
            if !direct.iter().any(|(_, _, _, bound)| {
                matches!(bound, SampleBind::Direct(bound) if bound.image == colour.image)
            }));
        // Depth likewise where the load and the store name
        // the same surface: the attachment is that image.
        let adopt_depth = depth_load.is_some_and(|(key, _, _)| intent.store == Some(key));

        // Arena reserve from the draws' uniform estimate,
        // capped: both SA banks, the depth block, alignment
        // padding and captured window bytes a draw. Resident
        // geometry bypasses the arena, so the old
        // geometry-sized reserve allocated its 256 KB cap a
        // scene for an arena a tenth that size; geometry
        // still on the arena path grows it by doubling.
        let arena_reserve = scene
            .draws
            .iter()
            .filter_map(|draw| draw.gxp.as_ref())
            .fold(0usize, |total, gxp| {
                let windows = gxp
                    .mem_windows
                    .iter()
                    .chain(gxp.frag_mem_windows.iter())
                    .fold(0usize, |sum, window| sum.saturating_add(window.1.len()));
                total
                    .saturating_add(gxp.vert_sa.len())
                    .saturating_add(gxp.frag_sa.len())
                    .saturating_add(28 * 4)
                    .saturating_add(4 * uniform_align)
                    .saturating_add(windows)
            })
            ;
        let mut arena = std::mem::take(&mut self.state.spares.arena);
        arena.reserve(arena_reserve);
        let mut draws = std::mem::take(&mut self.state.spares.draws);
        draws.reserve(scene.draws.len());
        let mut planned = PlannedScene {
            depth_only: depth_only.is_some(),
            depth_unused,
            width: target.width * scale,
            height: target.height * scale,
            scale,
            colour,
            guest_format: target.format,
            depth_format,
            samples,
            stored_width,
            stored_height,
            raw_msaa: raw,
            expand,
            self_start: Vec::new(),
            dest_input,
            start,
            adopt_colour,
            adopt_depth,
            readback: depth_only.is_none() && (pass_intent.readback || scale > 1),
            retain_colour: depth_only.is_none() && pass_intent.retain_colour && scale == 1,
            depth_load,
            depth_store: intent.store,
            depth_sample_store,
            stencil_addr: scene.stencil_addr,
            depth_store_sampleable: depth_sampleable(device, depth_format, samples),
            colour_addr: target.data_addr,
            colour_range: if depth_only.is_some() {
                0
            } else {
                target_bytes(target)
            },
            writes_colour: depth_only.is_none() && !scene.draws.is_empty(),
            depth_clear: if scene.depth_clear.is_nan() {
                1.0
            } else {
                scene.depth_clear.clamp(0.0, 1.0)
            },
            stencil_clear: scene.stencil_clear,
            draws,
            textures: std::mem::take(&mut self.state.spares.textures),
            arena,
            geometry: std::mem::take(&mut self.state.spares.geometry),
            dynamic_packed: std::mem::take(&mut self.state.spares.dynamic_packed),
            dynamic_clamped: std::mem::take(&mut self.state.spares.dynamic_clamped),
            sa_banks: std::mem::take(&mut self.state.spares.sa_banks),
            sa_dedup_hits: 0,
            sa_dedup_bytes: 0,
            window_blocks: std::mem::take(&mut self.state.spares.window_blocks),
            window_buckets: std::mem::take(&mut self.state.spares.window_buckets),
            window_dedup_hits: 0,
            window_dedup_bytes: 0,
            window_fills: Vec::new(),
            depth_blocks: std::mem::take(&mut self.state.spares.depth_blocks),
            depth_dedup_hits: 0,
            depth_dedup_bytes: 0,
            arena_bytes: ArenaBytes::default(),
            staging: std::mem::take(&mut self.state.spares.staging),
            staging_len: 0,
            staging_writes: std::mem::take(&mut self.state.spares.staging_writes),
        };
        // Texture images deduplicated by content identity plus every
        // property that changes the image; sampler state is separate.
        let mut dedup = std::mem::take(&mut self.state.spares.dedup);
        let direct_index = direct_bind_index(direct);
        // The Settings anisotropy cap, read once a scene
        // instead of once a sampler: the knob cannot move
        // under a scene being planned, and reading it takes
        // the knob lock every time.
        let anisotropy = device.sampler_anisotropy();
        // The scene-constant half of every draw-state
        // key, judged once: a repeated draw state in
        // this scene then skips the link, layout and
        // pipeline selection its first spelling ran.
        let state_scene = DrawStateScene {
            colour: planned.colour,
            alpha_single: scene
                .target
                .as_ref()
                .is_some_and(|target| planned.colour.alpha_single(target)),
            samples: planned.samples,
            depth_only: planned.depth_only,
            dest_input: planned.dest_input,
            depth_format,
            render_pass: render_pass.as_raw(),
            width: planned.width,
            height: planned.height,
            scale: planned.scale,
            depth_min_bits: scene.depth_min.to_bits(),
            depth_scale_bits: scene.depth_scale.to_bits(),
            colour_features: device.format_features(planned.colour.format()).as_raw(),
            dual_src_blend: device.dual_src_blend(),
            depth_clamp: device.depth_clamp(),
            shader_float16: device.shader_float16(),
            sample_rate_shading: device.sample_rate_shading(),
            limits: [
                limits.max_vertex_input_attributes,
                limits.max_per_stage_descriptor_samplers,
                limits.max_per_stage_descriptor_sampled_images,
                limits.max_descriptor_set_samplers,
                limits.max_descriptor_set_sampled_images,
                limits.max_per_stage_descriptor_uniform_buffers,
                limits.max_descriptor_set_uniform_buffers,
            ],
        };
        // Held across scenes and frames: the states this
        // scene repeats from the last frame answer whole
        // instead of re-running the link, layout and
        // pipeline selection a scene. A moved device or
        // emission epoch drops the entries first.
        let mut draw_state = std::mem::take(&mut self.state.draw_states);
        draw_state.restamp(
            device.handle().handle().as_raw(),
            vitars_shader::emission_epoch(),
        );
        let mut drawn = DrawnRects::default();
        let mut planned_result = Ok(());
        for (draw_index, draw) in scene.draws.iter().enumerate() {
            if skipped(draw) {
                continue;
            }
            match self.plan_draw(
                device,
                scene,
                target,
                draw,
                draw_index,
                &direct_index,
                anisotropy,
                depth_format,
                render_pass,
                uniform_align,
                &limits,
                &mut planned,
                &mut dedup,
                &drawn,
                state_scene,
                &mut draw_state,
                window_fills,
            ) {
                Ok(Some(planned_draw)) => {
                    planned.draws.push(planned_draw);
                    drawn.push_draw(draw, target.width, target.height);
                }
                // No whole primitive: the draw paints
                // nothing and marks no drawn rect.
                Ok(None) => {}
                Err(error) => {
                    planned_result = Err(error);
                    break;
                }
            }
        }
        // The entries spelled before a refusal are whole
        // successes and stand for the next scene either
        // way; only the scene's plan is refused.
        self.state.draw_states = draw_state;
        planned_result?;
        // The clip verdict is measured only once the whole scene has
        // planned, so a refused scene neither measures nor settles a
        // verdict. Each draw's depth block was laid out with the
        // uncorrected sign and reciprocal fit; patch the verdict in.
        if !planned.draws.is_empty() {
            let (scene_negw, depth_fit) = self.state.clip.decide(scene);
            for draw in &planned.draws {
                let corrected = scene_negw
                    && self.state.clip.pair_takes(draw.pair_key)
                    && draw.viewport_enabled;
                let sign = match (corrected, self.state.clip.mode) {
                    (false, _) => 1.0f32,
                    (true, NegW::Negate) => -1.0,
                    (true, _) => 2.0,
                };
                let base = draw.depth_block_offset as usize;
                planned.arena[base + 8..base + 12].copy_from_slice(&sign.to_le_bytes());
                planned.arena[base + 16..base + 20].copy_from_slice(&depth_fit.0.to_le_bytes());
                planned.arena[base + 20..base + 24].copy_from_slice(&depth_fit.1.to_le_bytes());
            }
        }
        dedup.clear();
        self.state.spares.dedup = dedup;
        Ok(planned)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn plan_draw(
        &mut self,
        device: &Device,
        scene: &RenderScene,
        target: &RttTarget,
        draw: &GxmDraw,
        draw_index: usize,
        direct: &HashMap<(usize, bool, u32), &SampleBind>,
        anisotropy: u32,
        depth_format: vk::Format,
        render_pass: vk::RenderPass,
        uniform_align: usize,
        limits: &vk::PhysicalDeviceLimits,
        planned: &mut PlannedScene,
        dedup: &mut TextureDedup,
        drawn: &DrawnRects,
        state_scene: DrawStateScene,
        draw_state: &mut DrawStateCache,
        window_fills: &WindowFills,
    ) -> PlanResult<Option<PlannedDraw>> {
        let Some(gxp) = draw.gxp.as_ref() else {
            return refuse(IneligibleReason::DrawWithoutGxp);
        };
        if !matches!(
            gxp.primitive,
            0x0000_0000 | 0x0400_0000 | 0x0800_0000 | 0x0C00_0000 | 0x1000_0000 | 0x1400_0000
        ) {
            return refuse_detail(
                IneligibleReason::Primitive,
                format!("primitive {:#x}", gxp.primitive),
            );
        }
        // A draw assembling no whole primitive rasterises,
        // samples and stores nothing, whatever its state:
        // skip it before every gate below can refuse it.
        if whole_index_count(draw) == Some(0) {
            return Ok(None);
        }
        if !gxp.frag_store_windows.is_empty() {
            // The linked spec resolves from the fragment
            // blob alone, as the capture resolved it, so
            // the refusal names both counts and the values
            // a mirror would validate without linking first
            // and changing which family refuses. No mirror
            // exists on this path yet; every class refuses.
            let linked = vitars_shader::store_windows_for_fragment_blob(&gxp.fprog);
            let (key, detail) = store_window_detail(&gxp.frag_store_windows, &linked);
            return refuse_detail_keyed(IneligibleReason::StoreWindow, key, || detail);
        }
        // The draw-state cache: a state this scene has
        // already planned answers whole - pipeline,
        // linked module, attribute lists, viewport,
        // scissor and depth head - and only the per-draw
        // geometry, uniforms, windows and textures plan
        // again. The key is every field the miss below
        // reads through pipeline selection; see
        // `DrawStateKey`. The dual-source verdict rides
        // the entry, proved false by a fragment with no
        // plan and read from the gate bytes otherwise.
        let mut dual_source = None;
        let mut hit = None;
        for &candidate in draw_state.candidates(DrawStateKey::hash_of(draw, gxp, state_scene)) {
            let entry = &draw_state.entries[candidate];
            if !entry.key.matches(draw, gxp, state_scene) {
                continue;
            }
            let dual = if entry.dual_possible {
                *dual_source.get_or_insert_with(|| draw_dual_source(gxp))
            } else {
                false
            };
            if dual == entry.dual_source {
                dual_source = Some(dual);
                hit = Some(candidate);
                break;
            }
        }
        let PlannedDrawState {
            linked,
            mut guest_attrs,
            mut packed,
            layout_key,
            pipeline,
            pair_key,
            viewport,
            stencil_refs,
            viewport_enabled,
            needs_dest,
            depth_head,
            packed_stride,
        } = if let Some(candidate) = hit {
            self.state.draw_state_hits += 1;
            let entry = &draw_state.entries[candidate];
            // The pipeline hit the selection would have
            // counted, and its eviction tick, exactly as
            // `pipeline` counts a hit.
            self.state.cache_tick += 1;
            self.state.pipelines[entry.state.pipeline].last_used = self.state.cache_tick;
            self.state.pipe_stats.hits += 1;
            let mut guest_attrs = std::mem::take(&mut self.state.spares.guest_attrs);
            guest_attrs.extend_from_slice(&entry.state.guest_attrs);
            let mut packed = std::mem::take(&mut self.state.spares.packed);
            packed.extend_from_slice(&entry.state.packed);
            let mut layout_key = std::mem::take(&mut self.state.spares.layout_key);
            layout_key.extend_from_slice(&entry.state.layout_key);
            PlannedDrawState {
                linked: entry.state.linked.clone(),
                guest_attrs,
                packed,
                layout_key,
                pipeline: entry.state.pipeline,
                pair_key: entry.state.pair_key,
                viewport: entry.state.viewport,
                stencil_refs: entry.state.stencil_refs,
                viewport_enabled: entry.state.viewport_enabled,
                needs_dest: entry.state.needs_dest,
                depth_head: entry.state.depth_head,
                packed_stride: entry.state.packed_stride,
            }
        } else {
            self.state.draw_state_misses += 1;
            self.plan_draw_state(
                device,
                scene,
                draw,
                gxp,
                depth_format,
                render_pass,
                limits,
                planned,
                state_scene,
                DrawStateKey::of(draw, gxp, state_scene),
                dual_source,
                draw_state,
            )?
        };
        let mem_specs = [
            &linked.vertex_bindings.mem_windows,
            &linked.fragment_bindings.mem_windows,
        ];
        // Vertices, packed native where exact.
        let guest_stride = gxp.vertex_stride as usize;
        if guest_stride == 0 {
            return refuse(IneligibleReason::Attribute);
        }
        let vertex_count = gxp.vertices.len() / guest_stride;
        // Arena placements align to the row stride, so
        // recording binds the arena base and spells the
        // placement as a whole-row `vertexOffset` instead
        // of rebinding per draw; the pad is under one row.
        if packed_stride > limits.max_vertex_input_binding_stride
            || packed
                .iter()
                .any(|attr| attr.offset > limits.max_vertex_input_attribute_offset)
        {
            return refuse(IneligibleReason::ResourceLimit);
        }
        let packed_len = vertex_count
            .checked_mul(packed_stride as usize)
            .filter(|len| *len <= u32::MAX as usize)
            .ok_or_else(|| refuse_err(IneligibleReason::ResourceLimit))?;
        // Identity first: a cache hit binds resident or
        // copies once into the arena, a second sighting
        // builds and inserts, and a first sighting - the
        // dynamic geometry a title streams - repacks
        // straight into its arena reservation, with the
        // zero vertex a clamped index fetches reserved
        // after it. No temporary, owned blob or cache
        // insert stands between a dynamic mesh and the
        // arena, and it evicts no static entry.
        let geometry_started = std::time::Instant::now();
        let probe = self.state.vertices.probe_packed(
            device,
            &gxp.vertices,
            gxp.vertex_stride,
            packed_stride as usize,
            layout_key,
        );
        let (vertex_buffer, vertex_offset, layout_key) = match probe {
            PackedProbe::Hit {
                packed,
                buffer,
                layout,
            } => {
                // Resident geometry binds its own buffer
                // at zero; the rest lands in the arena
                // once per scene however many draws name
                // the same blob.
                let offset = if buffer.is_some() {
                    0
                } else if let Some((_, offset)) =
                    planned.geometry.get(&(packed.as_ptr() as usize, packed.len()))
                {
                    *offset
                } else {
                    // SAFETY: the copy writes every
                    // reserved byte and reads none of it.
                    let offset = unsafe {
                        planned.arena_reserve_filled(
                            ArenaFamily::Geometry,
                            packed.len(),
                            packed_stride as usize,
                            |dst| dst.copy_from_slice(&packed),
                        )?
                    };
                    planned.arena_append_zero(ArenaFamily::Geometry, packed_stride as usize);
                    planned.geometry.insert(
                        (packed.as_ptr() as usize, packed.len()),
                        (packed.clone(), offset),
                    );
                    offset
                };
                (buffer, offset, layout)
            }
            PackedProbe::Miss { layout } => {
                let dynamic_key =
                    RepackKey::new(&gxp.vertices, gxp.vertex_stride, layout.clone());
                if let Some((_, offset)) = planned.dynamic_packed.get(&dynamic_key) {
                    // Redrawn in this scene: the arena
                    // copy already stands, and the repeat
                    // is not the second sighting.
                    let offset = *offset;
                    let mut layout = layout;
                    layout.clear();
                    (None, offset, layout)
                } else if packed_len <= VERTEX_CACHE_CAP
                    && self.state.vertices.note_packed_sighting(
                        &gxp.vertices,
                        gxp.vertex_stride,
                        &layout,
                    )
                {
                    // The second sighting proves the blob
                    // static enough to hold: build it once
                    // and insert, for the next hit to
                    // promote resident.
                    let mut built: Vec<u8> = Vec::new();
                    // SAFETY: the repack writes every
                    // packed byte - a lane a component, the
                    // fill whole where nothing is bound -
                    // and reads none of the reservation.
                    unsafe {
                        arena_reserve_filled(&mut built, packed_len, 1, |dst| {
                            repack_vertices_into(
                                dst,
                                &gxp.vertices,
                                guest_stride,
                                &guest_attrs,
                                &packed,
                                packed_stride,
                            )
                        })
                        .expect("packed length priced by the arena budget");
                    }
                    let (packed, layout) = self.state.vertices.insert_packed(
                        &gxp.vertices,
                        gxp.vertex_stride,
                        layout,
                        built,
                    );
                    // SAFETY: the copy writes every
                    // reserved byte and reads none of it.
                    let offset = unsafe {
                        planned.arena_reserve_filled(
                            ArenaFamily::Geometry,
                            packed.len(),
                            packed_stride as usize,
                            |dst| dst.copy_from_slice(&packed),
                        )?
                    };
                    planned.arena_append_zero(ArenaFamily::Geometry, packed_stride as usize);
                    planned.geometry.insert(
                        (packed.as_ptr() as usize, packed.len()),
                        (packed.clone(), offset),
                    );
                    (None, offset, layout)
                } else {
                    // The zero vertex's tail priced with
                    // the packed bytes, as the one zeroed
                    // reservation priced them: past the
                    // planning budget the scene refuses
                    // whole, tail included.
                    if planned
                        .arena
                        .len()
                        .next_multiple_of(packed_stride as usize)
                        + packed_len
                        + packed_stride as usize
                        > 512 * 1024 * 1024
                    {
                        return refuse(IneligibleReason::ResourceLimit);
                    }
                    // SAFETY: as the second sighting's
                    // build, the repack writes every
                    // packed byte whole; the zero vertex a
                    // clamped index fetches appends after
                    // it, zeroed as before.
                    let offset = unsafe {
                        planned.arena_reserve_filled(
                            ArenaFamily::Geometry,
                            packed_len,
                            packed_stride as usize,
                            |dst| {
                                repack_vertices_into(
                                    dst,
                                    &gxp.vertices,
                                    guest_stride,
                                    &guest_attrs,
                                    &packed,
                                    packed_stride,
                                )
                            },
                        )?
                    };
                    planned.arena_append_zero(ArenaFamily::Geometry, packed_stride as usize);
                    planned
                        .dynamic_packed
                        .insert(dynamic_key, (gxp.vertices.clone(), offset));
                    let mut layout = layout;
                    layout.clear();
                    (None, offset, layout)
                }
            }
        };
        self.state.plan_split.geometry += geometry_started.elapsed();
        // The layout list comes back cleared where the
        // cache did not keep it; the guest list is spent.
        if layout_key.capacity() >= self.state.spares.layout_key.capacity() {
            self.state.spares.layout_key = layout_key;
        }
        guest_attrs.clear();
        if guest_attrs.capacity() >= self.state.spares.guest_attrs.capacity() {
            self.state.spares.guest_attrs = guest_attrs;
        }
        packed.clear();
        if packed.capacity() >= self.state.spares.packed.capacity() {
            self.state.spares.packed = packed;
        }

        // Indices: whole primitives, exact bytes, every index in
        // range (robust buffer access is not enabled on this
        // device). A trailing partial primitive assembles
        // nothing on hardware; draw the whole primitives and
        // ignore it. A draw with no whole primitive skipped
        // above, before any gate could refuse it.
        let index_count = whole_index_count(draw).expect("known primitive gated above");
        debug_assert!(index_count > 0);
        let index_bytes = if gxp.index_u32 { 4 } else { 2 };
        if gxp.indices.len() != gxp.index_count as usize * index_bytes {
            return refuse(IneligibleReason::Index);
        }
        // An index past the captured stream fetches zero
        // attributes under robust access on the wgpu chain;
        // clamp it to an appended zero vertex for the same
        // fetch instead of refusing the scene whole.
        // Identity first, as the vertices: a hit binds
        // resident or copies once, a second sighting
        // builds and inserts, and a first sighting
        // clamps straight into its arena reservation.
        let geometry_started = std::time::Instant::now();
        let probe = self.state.vertices.probe_clamped(
            device,
            &gxp.indices,
            gxp.index_u32,
            vertex_count,
        );
        let (index_buffer, index_offset, clamped) = match probe {
            ClampedProbe::Hit {
                clamped: indices,
                any_clamped,
                buffer,
            } => {
                // The zero vertex a clamped index fetches
                // already follows the packed vertices, in
                // the resident upload's tail or the arena
                // append alike.
                let offset = if buffer.is_some() {
                    0
                } else if let Some((_, offset)) =
                    planned.geometry.get(&(indices.as_ptr() as usize, indices.len()))
                {
                    *offset
                } else {
                    // SAFETY: the copy writes every
                    // reserved byte and reads none of it.
                    let offset = unsafe {
                        planned.arena_reserve_filled(
                            ArenaFamily::Geometry,
                            indices.len(),
                            4,
                            |dst| dst.copy_from_slice(&indices),
                        )?
                    };
                    planned.geometry.insert(
                        (indices.as_ptr() as usize, indices.len()),
                        (indices.clone(), offset),
                    );
                    offset
                };
                (buffer, offset, any_clamped)
            }
            ClampedProbe::Miss => {
                let dynamic_key =
                    ClampKey::new(&gxp.indices, gxp.index_u32, vertex_count);
                if let Some((_, offset, any_clamped)) =
                    planned.dynamic_clamped.get(&dynamic_key)
                {
                    (None, *offset, *any_clamped)
                } else if gxp.indices.len() <= VERTEX_CACHE_CAP
                    && self.state.vertices.note_clamped_sighting(
                        &gxp.indices,
                        gxp.index_u32,
                        vertex_count,
                    )
                {
                    let mut built: Vec<u8> = Vec::new();
                    let mut any_clamped = false;
                    // SAFETY: the clamp writes every
                    // index byte whole from the guest
                    // bytes and reads none of the
                    // reservation.
                    unsafe {
                        arena_reserve_filled(&mut built, gxp.indices.len(), 1, |dst| {
                            any_clamped =
                                clamp_indices_into(dst, &gxp.indices, gxp.index_u32, vertex_count)
                        })
                        .expect("index length priced by the arena budget");
                    }
                    let indices = self.state.vertices.insert_clamped(
                        &gxp.indices,
                        gxp.index_u32,
                        vertex_count,
                        built,
                        any_clamped,
                    );
                    // SAFETY: the copy writes every
                    // reserved byte and reads none of it.
                    let offset = unsafe {
                        planned.arena_reserve_filled(
                            ArenaFamily::Geometry,
                            indices.len(),
                            4,
                            |dst| dst.copy_from_slice(&indices),
                        )?
                    };
                    planned.geometry.insert(
                        (indices.as_ptr() as usize, indices.len()),
                        (indices.clone(), offset),
                    );
                    (None, offset, any_clamped)
                } else {
                    let mut any_clamped = false;
                    // SAFETY: as the second sighting's
                    // build, the clamp writes every index
                    // byte whole.
                    let offset = unsafe {
                        planned.arena_reserve_filled(
                            ArenaFamily::Geometry,
                            gxp.indices.len(),
                            4,
                            |dst| {
                                any_clamped = clamp_indices_into(
                                    dst,
                                    &gxp.indices,
                                    gxp.index_u32,
                                    vertex_count,
                                )
                            },
                        )?
                    };
                    planned.dynamic_clamped.insert(
                        dynamic_key,
                        (gxp.indices.clone(), offset, any_clamped),
                    );
                    (None, offset, any_clamped)
                }
            }
        };
        self.state.plan_split.geometry += geometry_started.elapsed();
        if clamped && !gxp.index_u32 && vertex_count > u16::MAX as usize {
            return refuse(IneligibleReason::Index);
        }

        // Uniforms: vertex SA, fragment SA, each stage's
        // memory window at binding 1, then the depth block.
        let mut uniforms = Vec::with_capacity(5);
        for (set, lanes, source) in [
            (0, linked.vertex_bindings.sa_lane_count, &gxp.vert_sa),
            (1, linked.fragment_bindings.sa_lane_count, &gxp.frag_sa),
        ] {
            if lanes == 0 {
                continue;
            }
            if (lanes.div_ceil(4) as u64) * 16 > limits.max_uniform_buffer_range as u64 {
                return refuse(IneligibleReason::ResourceLimit);
            }
            // The guest's bank, zero-padded or truncated
            // to the declared lane extent, in place - once
            // per allocation this scene, however many draws
            // bind it (see `PlannedScene::sa_banks`).
            let len = (lanes.div_ceil(4) as usize) * 16;
            let key = (Arc::as_ptr(source) as *const u8 as usize, len);
            let offset = match planned.sa_banks.get(&key) {
                Some((held, offset)) if Arc::ptr_eq(held, source) => {
                    planned.sa_dedup_hits += 1;
                    planned.sa_dedup_bytes += len as u64;
                    *offset
                }
                _ => {
                    let offset = planned.arena_reserve(ArenaFamily::Sa, len, uniform_align)?;
                    let take = source.len().min(len);
                    planned.arena[offset as usize..offset as usize + take]
                        .copy_from_slice(&source[..take]);
                    planned.sa_banks.insert(key, (source.clone(), offset));
                    offset
                }
            };
            uniforms.push((set, 0, offset, len as u64,
                vk::DescriptorType::UNIFORM_BUFFER,
            ));
        }
        for (set, spec, captured) in [
            (0u32, mem_specs[0], &gxp.mem_windows),
            (1, mem_specs[1], &gxp.frag_mem_windows),
        ] {
            if spec.is_empty() {
                continue;
            }
            // A window over this scene's own colour or depth
            // surface reads pixels the GPU holds, not the
            // captured guest bytes; no fill can supply a pass
            // still in flight, so it refuses whole. The
            // planes price at their guest format and stride,
            // as every claim judgement prices them: beside
            // a D16 plane the window reads guest bytes.
            for window in captured {
                let overlaps = window_overlaps(window, target.data_addr, target_bytes(target))
                    || depth_plane_ranges_or_sample(scene)
                        .into_iter()
                        .any(|(addr, bytes)| window_overlaps(window, addr, bytes));
                if overlaps {
                    return refuse_detail(
                        IneligibleReason::MemoryWindow,
                        format!(
                            "stage {set} window {:#x}+{} overlaps own target {:#x} depth {:#x} stencil {:#x}",
                            window.0,
                            window.1.len(),
                            target.data_addr,
                            scene.depth_addr,
                            scene.stencil_addr
                        ),
                    );
                }
            }
            let storage = vitars_shader::module::mem_window_storage(spec);
            if storage
                && (limits.max_per_stage_descriptor_storage_buffers < 1
                    || limits.max_descriptor_set_storage_buffers < 1)
            {
                return refuse_detail(
                    IneligibleReason::ResourceLimit,
                    format!(
                        "stage {set} storage window, device storage descriptors per-stage {} set {}",
                        limits.max_per_stage_descriptor_storage_buffers,
                        limits.max_descriptor_set_storage_buffers
                    ),
                );
            }
            let max_bytes = if storage {
                limits.max_storage_buffer_range as u64
            } else {
                limits.max_uniform_buffer_range as u64
            };
            // A per-draw fragment set is sized from this
            // draw's own inputs, as on the wgpu chain.
            let extents = vitars_shader::module::mem_window_per_draw(spec).then(|| {
                let addrs: Vec<u32> = captured.iter().map(|(addr, _)| *addr).collect();
                vitars_shader::reach::per_draw_extents(
                    &gxp.fprog,
                    spec,
                    &gxp.frag_sa,
                    &addrs,
                    (planned.width, planned.height),
                )
            });
            let align8: Vec<bool> = captured
                .iter()
                .map(|window| {
                    window_fills.iter().any(|fill| {
                        Arc::ptr_eq(&fill.captured, &window.1)
                            && fill.addr == window.0
                            && fill.copies.iter().any(|copy| copy.texel_bytes == 8)
                    })
                })
                .collect();
            let Some(window_plan) =
                plan_windows(spec, captured, extents.as_deref(), max_bytes, &align8)
            else {
                return refuse_detail(
                    IneligibleReason::MemoryWindow,
                    format!(
                        "stage {set} {} window(s) declared {:?} bytes storage {storage} past {max_bytes}-byte binding range",
                        spec.len(),
                        spec.iter().map(|w| w.bytes).collect::<Vec<_>>()
                    ),
                );
            };
            debug_assert_eq!(window_plan.storage, storage);
            let align = if storage {
                uniform_align.max(limits.min_storage_buffer_offset_alignment as usize)
            } else {
                uniform_align
            };
            // Pack straight into the arena reservation: no
            // intermediate block allocated and copied again.
            // A block this scene already placed for the
            // same captured allocations under the same
            // spec binds its offset instead, as an SA bank
            // does; identity is the proof, never content.
            let hash = window_block_hash(spec, captured, extents.as_deref(), align);
            let placed = planned.window_blocks.get(&hash).and_then(|bucket| {
                bucket
                    .iter()
                    .find(|held| held.matches(spec, captured, extents.as_deref(), align))
                    .map(|held| held.offset)
            });
            let (offset, fresh) = match placed {
                Some(offset) => {
                    planned.window_dedup_hits += 1;
                    planned.window_dedup_bytes += window_plan.len as u64;
                    (offset, false)
                }
                None => {
                    let offset =
                        planned.arena_reserve(ArenaFamily::Window, window_plan.len, align)?;
                    pack_windows_into(
                        &window_plan,
                        spec,
                        captured,
                        extents.as_deref(),
                        &mut planned.arena[offset as usize..offset as usize + window_plan.len],
                    );
                    if let std::collections::hash_map::Entry::Vacant(entry) =
                        planned.window_blocks.entry(hash)
                    {
                        let bucket = planned.window_buckets.pop().unwrap_or_default();
                        entry.insert(bucket);
                    }
                    planned
                        .window_blocks
                        .get_mut(&hash)
                        .expect("bucket inserted")
                        .push(WindowPlacement {
                            spec: spec.to_vec(),
                            captured: captured.to_vec(),
                            extents: extents.clone(),
                            align,
                            offset,
                        });
                    (offset, true)
                }
            };
            if fresh {
                // The copies land after the host bytes they
                // overwrite, in the consuming scene's
                // command buffer: a deduped block fills
                // once, a second spelling of one captured
                // window fills its own. A destination no
                // copy can align refuses the scene whole,
                // the verdict substitution already promised
                // this window.
                for (window, &(data, packed)) in
                    captured.iter().zip(window_plan.data.iter())
                {
                    let Some(fill) = window_fills.iter().find(|fill| {
                        Arc::ptr_eq(&fill.captured, &window.1) && fill.addr == window.0
                    }) else {
                        continue;
                    };
                    for copy in &fill.copies {
                        // Only the bytes packing landed are
                        // readable in this block: a capture
                        // longer than its declared or
                        // per-draw window clips here, as the
                        // CPU fill's longer write clipped at
                        // packing.
                        let texel = u64::from(copy.texel_bytes);
                        let row_bytes = u64::from(copy.width) * texel;
                        let pitch_bytes = u64::from(copy.row_pitch_px) * texel;
                        for row in 0..copy.rows {
                            let start = copy.dst + u64::from(row) * pitch_bytes;
                            let end = (start + row_bytes).min(packed);
                            if start >= end {
                                continue;
                            }
                            if (end - start) % texel != 0 {
                                return refuse(IneligibleReason::MemoryWindow);
                            }
                            let dst = offset + data + start;
                            if dst % texel != 0 {
                                return refuse(IneligibleReason::MemoryWindow);
                            }
                            let planned_fill = PlannedWindowFill {
                                source: copy.source,
                                x: copy.x,
                                y: copy.y + row,
                                width: ((end - start) / texel) as u32,
                                rows: 1,
                                dst,
                                row_pitch_px: copy.row_pitch_px,
                                texel_bytes: copy.texel_bytes,
                            };
                            let held = planned.window_fills.iter().any(|held| {
                                held.source.image == planned_fill.source.image
                                    && held.x == planned_fill.x
                                    && held.y == planned_fill.y
                                    && held.width == planned_fill.width
                                    && held.dst == planned_fill.dst
                            });
                            if !held {
                                planned.window_fills.push(planned_fill);
                            }
                        }
                    }
                }
            }
            uniforms.push((
                set,
                1,
                offset,
                window_plan.len as u64,
                if storage {
                    vk::DescriptorType::STORAGE_BUFFER
                } else {
                    vk::DescriptorType::UNIFORM_BUFFER
                },
            ));
        }
        // The depth block's head is the draw state's,
        // cached with it; the texture biases are this
        // draw's bindings and spell per draw.
        let mut words = [0u32; 28];
        words[..12].copy_from_slice(&depth_head);
        for bound in gxp.textures.iter() {
            if let Some(slot) = words[12..].get_mut(bound.unit as usize) {
                *slot = bound.lod_bias.to_bits();
            }
        }
        // Identical depth blocks bind one placement, as
        // SA banks do; the key carries the pair and
        // viewport verdict the clip patch reads, so a
        // shared block patches to one sign exact.
        let depth_key = DepthBlockKey {
            words,
            pair_key,
            viewport_enabled,
        };
        let depth_block_offset = match planned.depth_blocks.get(&depth_key) {
            Some(offset) => {
                planned.depth_dedup_hits += 1;
                planned.depth_dedup_bytes += 28 * 4;
                *offset
            }
            None => {
                // SAFETY: the twenty-eight words write
                // every reserved byte whole.
                let offset = unsafe {
                    planned.arena_reserve_filled(
                        ArenaFamily::Depth,
                        28 * 4,
                        uniform_align,
                        |dst| {
                            for (chunk, word) in dst.chunks_exact_mut(4).zip(words) {
                                chunk.copy_from_slice(&word.to_le_bytes());
                            }
                        },
                    )?
                };
                planned.depth_blocks.insert(depth_key, offset);
                offset
            }
        };
        uniforms.push((3, 0, depth_block_offset, 28 * 4,
            vk::DescriptorType::UNIFORM_BUFFER));

        // Textures, in linked sampler order: fragment pairs
        // first, vertex pairs after them in set 2, as the
        // linked module declares. A unit the capture left
        // unbound - its descriptor named unreadable guest
        // memory - binds the 1x1 zero texel the null-texture
        // substitute spells, replicated over a cube unit's
        // faces, instead of refusing the scene whole.
        let fragment_samplers = &linked.fragment_bindings.samplers;
        let mut textures =
            Vec::with_capacity(fragment_samplers.len() + linked.vertex_bindings.samplers.len());
        let mut self_refills: Vec<usize> = Vec::new();
        for (stage, units, bound_textures) in [
            (0usize, fragment_samplers, &gxp.textures),
            (1, &linked.vertex_bindings.samplers, &gxp.vertex_textures),
        ] {
            let base = if stage == 0 {
                0
            } else {
                fragment_samplers.len() as u32 * 2
            };
            for (i, binding) in units.iter().enumerate() {
                let (unit, cube_sampler) = (&binding.unit, &(binding.cube && binding.coords >= 3));
                let bound = bound_textures.iter().find(|t| t.unit == *unit);
                let (texture, key) = match bound {
                    Some(bound) => {
                        let direct_colour = direct
                            .get(&(draw_index, stage == 1, *unit as u32))
                            .copied();
                        let texture_started = std::time::Instant::now();
                        let texture = self.plan_texture(
                            device,
                            scene,
                            target,
                            &bound.tex,
                            *cube_sampler,
                            limits,
                            planned,
                            dedup,
                            direct_colour,
                            drawn,
                            draw,
                        );
                        self.state.plan_split.texture += texture_started.elapsed();
                        let texture = texture?;
                        if matches!(
                            planned.textures[texture].colour_sample,
                            Some(ColourSamplePlan::SelfWindow {
                                source: SelfWindowSource::Live,
                                ..
                            })
                        ) && !self_refills.contains(&texture)
                        {
                            self_refills.push(texture);
                        }
                        let key = sampler_key(
                            bound.tex.min_filter_linear,
                            bound.tex.mag_filter_linear,
                            bound.tex.mip_filter,
                            linear_filter_supported(
                                device,
                                planned.textures[texture].format,
                            ),
                            anisotropy,
                            bound.tex.addr_mode_u,
                            bound.tex.addr_mode_v,
                            effective_lod_min(
                                bound.tex.lod_min,
                                planned.textures[texture].levels,
                            ),
                            planned.textures[texture].levels,
                        );
                        (texture, key)
                    }
                    None => {
                        // A linked unit the capture left unbound while
                        // it bound others is a silent black path: name
                        // it once per stage and unit instead of
                        // painting zero, and count every bind in a
                        // counter nothing evicts, so a diagnostic
                        // chain names its dummy total even where
                        // this line fell outside the excerpt.
                        {
                            let total = note_dummy_bind();
                            static LOGGED: std::sync::OnceLock<
                                std::sync::Mutex<std::collections::HashSet<(usize, u8)>>,
                            > = std::sync::OnceLock::new();
                            let first = LOGGED
                                .get_or_init(Default::default)
                                .lock()
                                .map(|mut logged| logged.insert((stage, *unit)))
                                .unwrap_or(false);
                            if first {
                                let captured: Vec<String> =
                                    bound_textures.iter().map(|t| t.unit.to_string()).collect();
                                tracing::info!(
                                    target: "vitars::gxm",
                                    "gxm vulkan: dummy texture bound: stage {stage} linked unit {unit} draw {draw_index} captured units [{}] dummy-total {total}",
                                    captured.join(",")
                                );
                            }
                        }
                        let texture = plan_dummy_texture(planned, *cube_sampler)?;
                        let key = SamplerKey {
                            min_linear: false,
                            mag_linear: false,
                            mip_linear: false,
                            addr_u: 2,
                            addr_v: 2,
                            lod_min: 0,
                            max_lod_bits: 0.0f32.to_bits(),
                            anisotropy: 1,
                        };
                        (texture, key)
                    }
                };
                let sampler = self.sampler(device, key)?;
                textures.push((base + i as u32 * 2, texture, sampler));
        }
        }

        // The viewport and scissor are the draw
        // state's, cached with it; a degenerate
        // rectangle refuses here, where a miss refused,
        // after geometry and textures planned.
        let Some((viewport, scissor)) = viewport else {
            return refuse(IneligibleReason::Viewport);
        };

        Ok(Some(PlannedDraw {
            pipeline,
            vertex_buffer,
            vertex_offset,
            packed_stride,
            index_buffer,
            index_offset,
            index_count,
            index_type: if gxp.index_u32 {
                vk::IndexType::UINT32
            } else {
                vk::IndexType::UINT16
            },
            uniforms,
            textures,
            viewport,
            scissor,
            stencil_refs,
            depth_block_offset,
            pair_key,
            viewport_enabled,
            needs_dest,
            self_refills,
        }))
    }

    /// Plan one draw state whole, on a cache miss:
    /// every gate, the link, the attribute and sampler
    /// lists and pipeline selection, in the order they
    /// always ran, then hold the result in the
    /// draw-state cache for the next draw of the state,
    /// in this scene or a later frame's.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn plan_draw_state(
        &mut self,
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
        if !matches!(gxp.primitive, 0x0400_0000 | 0x0800_0000 | 0x1400_0000)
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
            return refuse_detail(IneligibleReason::LinkFailed, "linked module enables f16".to_string());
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
            return refuse_detail(IneligibleReason::BlendState, format!("blend state {:?}", gxp.blend_state));
        }
        // A destination read the dual-source lowering did
        // not take is served by an attachment copy bound at
        // set 3 binding 1, split from the pass before the
        // draw, exactly as the wgpu chain serves it; a
        // recovered ALU blend blends through the pipeline.
        // A depth-only pass has no colour attachment for
        // a destination read to name, in place or copied.
        if planned.depth_only && linked.reads_dest_color {
            return refuse_detail(
                IneligibleReason::DestinationBlend,
                "depth-only draw reads the destination colour".to_string(),
            );
        }
        if linked.dual_source && !device.dual_src_blend() {
            return refuse_detail(
                IneligibleReason::DestinationBlend,
                "linked module lowered to dual-source on a device without it".to_string(),
            );
        }
        // A multisampled destination read names its sample
        // index, so it shades per sample; without the
        // feature every sample would read the same texel.
        if planned.samples > 1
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
        if !gxp.frag_store_windows.is_empty()
            || !linked.fragment_bindings.store_windows.is_empty()
        {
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
            return refuse_detail(IneligibleReason::MemoryWindow, format!(
                        "stage {stage} link declares {} window(s), capture carried {}",
                        spec.len(),
                        captured.len()
                    ));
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
        let mut vertex_layout = std::mem::take(&mut self.state.spares.vertex_layout);
        vertex_layout.reserve(linked.vertex_bindings.attributes.len());
        let mut guest_attrs = std::mem::take(&mut self.state.spares.guest_attrs);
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
            let fill: [f32; 4] =
                std::array::from_fn(|c| attr_fill(c, attr.surplus_fill[c].value()));
            let observed: [bool; 4] =
                std::array::from_fn(|c| attr.surplus_fill[c].observed());
            vertex_layout.push((attr.location, 0, vk::Format::UNDEFINED));
            guest_attrs.push((guest, fill, observed, attr.int_fetch, attr.guest_components));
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
            layout.1 = attr.offset;
            layout.2 = attr.format;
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
        let mut sampler_units = std::mem::take(&mut self.state.spares.sampler_units);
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
        let mut vertex_sampler_units =
            std::mem::take(&mut self.state.spares.vertex_sampler_units);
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
            return refuse_detail(IneligibleReason::ResourceLimit, format!(
                    "samplers fragment {} vertex {} per-stage {} set {}",
                    sampler_units.len(),
                    vertex_sampler_units.len(),
                    limits.max_per_stage_descriptor_samplers,
                    limits.max_descriptor_set_samplers
                ));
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
            needs_dest: linked.reads_dest_color,
            dest_input: planned.dest_input,
            dual_source: linked.dual_source,
            dest_blend: linked.dest_blend,
            primitive: gxp.primitive,
            depth_clamp: device.depth_clamp(),
            depth_only: planned.depth_only,
            depthless: planned.depth_unused,
        };
        let pipeline_started = std::time::Instant::now();
        let pipeline = self.pipeline(device, pipeline_key, &linked, render_pass);
        self.state.plan_split.pipeline += pipeline_started.elapsed();
        let pipeline = pipeline?;

        let mut layout_key = std::mem::take(&mut self.state.spares.layout_key);
        layout_key.reserve(guest_attrs.len());
        layout_key.extend(
            guest_attrs
                .iter()
                .zip(&packed)
                .map(|((guest, fill, ..), attr)| {
                    (
                        guest.map_or(0, |guest| guest.offset as u32),
                        guest.map_or(9, |guest| guest.gxm_format),
                        guest.map_or(0, |guest| guest.components),
                        fill.map(f32::to_bits),
                        attr.format.as_raw() as u32,
                    )
                }),
        );
        let pair_key = self.state.clip.pair_key(gxp, dual_source);
        let viewport = planned_state_viewport(gxp, draw, planned);
        let stencil_refs = (
            gxp.stencil[6] & 0xff,
            if gxp.two_sided {
                gxp.stencil[13] & 0xff
            } else {
                gxp.stencil[6] & 0xff
            },
        );
        let viewport_enabled = gxp.viewport_enable != SCE_GXM_VIEWPORT_DISABLED;
        let needs_dest = linked.reads_dest_color;
        let depth_head = depth_block_head(scene, gxp, planned, pair_key);
        draw_state.insert(DrawStateEntry {
            key,
            dual_source,
            dual_possible: fragment_has_dual_plan(&gxp.fprog),
            state: PlannedDrawState {
                pipeline,
                linked: linked.clone(),
                guest_attrs: guest_attrs.clone(),
                packed: packed.clone(),
                layout_key: layout_key.clone(),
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
            linked,
            guest_attrs,
            packed,
            layout_key,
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

    pub(super) fn plan_texture(
        &mut self,
        device: &Device,
        scene: &RenderScene,
        target: &RttTarget,
        texture: &GxmTexture,
        cube_sampler: bool,
        limits: &vk::PhysicalDeviceLimits,
        planned: &mut PlannedScene,
        dedup: &mut TextureDedup,
        direct: Option<&SampleBind>,
        drawn: &DrawnRects,
        reader: &GxmDraw,
    ) -> PlanResult<usize> {
        // A window of this pass's own target: converting
        // the attachment wins where the pass wrote the
        // window or reads it under its own pixels, an
        // earlier answer stands where it did neither, and
        // the attachment as found answers where nothing
        // earlier does. A shape no exact window spells
        // falls through to the refusals below.
        let mut keep_earlier = false;
        if own_surface_sample_refused(texture, target.data_addr, target_bytes(target)) {
            match judge_self_window(
                texture,
                target,
                planned.samples,
                planned.colour,
                cube_sampler,
                drawn,
                reader,
                direct.is_some(),
            ) {
                Some((spec, SelfDecision::Convert(source))) => {
                    // The single-scene path supplies no
                    // earlier answer: a retained surface
                    // other than this target's own claiming
                    // the unwritten window still refuses,
                    // where the chain's substitution would
                    // have answered or left it to convert.
                    if direct.is_none()
                        && source == SelfWindowSource::Start
                        && texture.guest_bytes_unwritten
                        && self.state.retained.images.keys().any(|key| {
                            *key != retained_key(target)
                                && ranges_overlap(
                                    texture.data_addr,
                                    texture_guest_bytes(texture),
                                    key.0,
                                    surface_bytes(key.3, key.1, key.2, key.4),
                                )
                        })
                    {
                        note_texture_refusal(format!(
                            "self-window retained claim addr {:#x} {}x{}",
                            texture.data_addr, texture.width, texture.height
                        ));
                        return Err(IneligibleReason::Texture.into());
                    }
                    return self.plan_self_window(
                        device, texture, spec, source, limits, planned, dedup,
                    );
                }
                Some((_, SelfDecision::KeepEarlier)) => keep_earlier = true,
                None => {
                    // Substitution judges without the cube
                    // state: a cube sampler over a window
                    // the own attachment wins has no exact
                    // conversion, and the earlier marker it
                    // left is not an answer. Refuse whole
                    // rather than bind stale guest bytes.
                    if cube_sampler
                        && matches!(
                            judge_self_window(
                                texture,
                                target,
                                planned.samples,
                                planned.colour,
                                false,
                                drawn,
                                reader,
                                direct.is_some(),
                            ),
                            Some((_, SelfDecision::Convert(_)))
                        )
                    {
                        note_texture_refusal(format!(
                            "cube self-window addr {:#x} {}x{} target {:#x}",
                            texture.data_addr, texture.width, texture.height, target.data_addr
                        ));
                        return Err(IneligibleReason::Texture.into());
                    }
                    // Substitution already judged the own
                    // attachment does not win and answered
                    // on the CPU, destroying the window
                    // geometry: its answer stands.
                    keep_earlier = matches!(direct, Some(&SampleBind::Earlier));
                }
            }
        }
        // A retained colour image this binding names exactly
        // binds whole: no reconstruction, staging or upload.
        // The checks an upload of the same texels would face
        // - sampler spelling, format filtering, image extent,
        // sampling the scene's own target - still refuse
        // whole, so eligibility does not move.
        if let Some(SampleBind::Direct(colour)) = &direct {
            let colour = *colour;
            // A raw64 surface binds through the reinterpretation
            // view its descriptor spells; every other kind
            // through its own view.
            let (sample_view, sample_format) = if colour.kind == ColourKind::Raw64 {
                match texture.base_format {
                    0x1b => (colour.sample_views[0], vk::Format::R16G16B16A16_SFLOAT),
                    0x1e => (colour.sample_views[1], vk::Format::R32G32_SFLOAT),
                    _ => (vk::ImageView::null(), colour.kind.format()),
                }
            } else if colour.kind == ColourKind::Srgb8 && !texture.gamma {
                (colour.present_view, vk::Format::R8G8B8A8_UNORM)
            } else if colour.kind == ColourKind::Unorm8 && texture.gamma {
                (colour.sample_views[0], vk::Format::R8G8B8A8_SRGB)
            } else if colour.kind == ColourKind::Float16 && alpha_not_stored(colour.guest_format) {
                // The guest format stores no alpha: the
                // alpha-one view spells the lane it reads.
                (colour.sample_views[0], vk::Format::R16G16B16A16_SFLOAT)
            } else {
                (colour.view, colour.kind.format())
            };
            let target_bytes = target_bytes(target);
            let linear = texture_filter_linear(texture, 1)
                && linear_filter_supported(device, sample_format);
            // The per-binding checks run before the dedup:
            // a repeat binding spells its own sampler state
            // and address, and either can refuse where the
            // first binding passed. The device proofs below
            // name only the image, view and format the dedup
            // keys on, so a hit has already passed them.
            let refused = || {
                note_texture_refusal(format!(
                    "direct retained sample cube {cube_sampler} addr {:#x} {}x{} target {:#x} sample_format {sample_format:?} view_null {}",
                    texture.data_addr,
                    texture.width,
                    texture.height,
                    target.data_addr,
                    sample_view == vk::ImageView::null()
                ));
                IneligibleReason::Texture
            };
            if cube_sampler
                || sample_view == vk::ImageView::null()
                || (!keep_earlier && own_surface_sample_refused(texture, target.data_addr, target_bytes))
                || address_mode(texture.addr_mode_u).is_none()
                || address_mode(texture.addr_mode_v).is_none()
            {
                return Err(refused().into());
            }
            let dedup_key = (
                sample_format.as_raw(),
                colour.image.as_raw(),
                sample_view.as_raw(),
            );
            if let Some(&index) = dedup.direct.get(&dedup_key) {
                if !linear_proof_holds(
                    device,
                    &mut planned.textures[index],
                    sample_format,
                    linear,
                ) {
                    return Err(refused().into());
                }
                return Ok(index);
            }
            if !texture_format_usable(device.format_features(sample_format), linear)
                || !device
                    .image_format_properties(
                        sample_format,
                        vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
                        if colour.kind != ColourKind::Float16 {
                            vk::ImageCreateFlags::MUTABLE_FORMAT
                        } else {
                            vk::ImageCreateFlags::empty()
                        },
                    )
                    .is_some_and(|properties| {
                        colour.width <= properties.max_extent.width
                            && colour.height <= properties.max_extent.height
                    })
            {
                return Err(refused().into());
            }
            let index = planned.textures.len();
            planned.textures.push(PlannedTexture {
                width: colour.width,
                height: colour.height,
                levels: 1,
                layers: 1,
                cube: false,
                format: sample_format,
                source_len: 0,
                source_id: None,
                copies: Vec::new(),
                depth_sample: None,
                colour_sample: None,
                cache_key: None,
                cached: Some((colour.image, sample_view)),
                direct: true,
                linear_proven: linear,
                upload_bytes: 0,
                generate_mips: false,
            });
            dedup.direct.entry(dedup_key).or_insert(index);
            return Ok(index);
        }
        // A spelling no view binds directly converts from
        // the retained images in this scene's command
        // buffer: one surface through the conversion
        // shader, a byte view through copies. A square
        // spelling on a cube sampler converts into a cube
        // image, the one face replicated over its six
        // layers at submit, as the reconstructed upload
        // replicated it. The checks an upload of the
        // reconstructed texels would face still refuse
        // whole, so eligibility does not move.
        if let Some(SampleBind::Convert(convert)) = direct {
            let sample_format = match &convert {
                ConvertBind::Byte { format, .. } => *format,
                ConvertBind::Shader { spec, .. }
                    if descriptor_is_wide(spec.descriptor_base) =>
                {
                    vk::Format::R16G16B16A16_SFLOAT
                }
                _ if texture.gamma => vk::Format::R8G8B8A8_SRGB,
                _ => vk::Format::R8G8B8A8_UNORM,
            };
            let target_bytes =
                target_bytes(target);
            // The image the conversion writes: mutable
            // UNORM under a shader conversion, whose gamma
            // view samples it as sRGB; the binding's own
            // format under a byte view, uploaded whole.
            let cube = cube_sampler;
            let (image_format, usage, flags) = match &convert {
                ConvertBind::Shader { spec, .. }
                    if descriptor_is_wide(spec.descriptor_base) =>
                (
                    vk::Format::R16G16B16A16_SFLOAT,
                    vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::COLOR_ATTACHMENT,
                    vk::ImageCreateFlags::empty(),
                ),
                ConvertBind::Shader { .. } => (
                    vk::Format::R8G8B8A8_UNORM,
                    vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::COLOR_ATTACHMENT,
                    vk::ImageCreateFlags::MUTABLE_FORMAT,
                ),
                // A guest decode writes its image as a
                // shader conversion does: mutable UNORM
                // under gamma, whose sRGB view samples
                // it, half texels whole for a float
                // spelling.
                ConvertBind::Byte {
                    decode: Some(spec),
                    ..
                } => (
                    guest_decode_format(*spec),
                    vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::COLOR_ATTACHMENT,
                    if spec.float_output() {
                        vk::ImageCreateFlags::empty()
                    } else {
                        vk::ImageCreateFlags::MUTABLE_FORMAT
                    },
                ),
                ConvertBind::Byte { .. } => (
                    sample_format,
                    vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
                    vk::ImageCreateFlags::empty(),
                ),
            };
            // The declared mip chain substitution judged
            // this image can generate, as the reconstructed
            // upload generated it; one level where the
            // descriptor declares none.
            let levels =
                convert_chain_levels(texture, image_format, self.convert_support).unwrap_or(1);
            // Replication copies layer 0 over the other
            // five and generation blits each level down
            // from the one below: either takes transfers
            // both ways beside the conversion usage.
            let (usage, flags) = if cube || levels > 1 {
                (
                    usage
                        | vk::ImageUsageFlags::TRANSFER_SRC
                        | vk::ImageUsageFlags::TRANSFER_DST,
                    if cube {
                        flags | vk::ImageCreateFlags::CUBE_COMPATIBLE
                    } else {
                        flags
                    },
                )
            } else {
                (usage, flags)
            };
            let linear = texture_filter_linear(texture, levels)
                && linear_filter_supported(device, sample_format);
            // Per-binding checks before the dedup, device
            // proofs after it, as on the direct path.
            let refused = || {
                note_texture_refusal(format!(
                    "converted retained sample cube {cube_sampler} addr {:#x} {}x{} target {:#x} sample_format {sample_format:?}",
                    texture.data_addr, texture.width, texture.height, target.data_addr
                ));
                IneligibleReason::Texture
            };
            if (cube && texture.width != texture.height)
                || texture.width
                    > if cube {
                        limits.max_image_dimension_cube
                    } else {
                        limits.max_image_dimension2_d
                    }
                || texture.height
                    > if cube {
                        limits.max_image_dimension_cube
                    } else {
                        limits.max_image_dimension2_d
                    }
                || (cube && limits.max_image_array_layers < 6)
                || (!keep_earlier && own_surface_sample_refused(texture, target.data_addr, target_bytes))
                || address_mode(texture.addr_mode_u).is_none()
                || address_mode(texture.addr_mode_v).is_none()
            {
                return Err(refused().into());
            }
            // One conversion a scene however many draws bind
            // the spelling: the sources and spec name it.
            let same = |planned: &PlannedTexture| {
                planned.width == texture.width
                    && planned.height == texture.height
                    && planned.levels == levels
                    && planned.cube == cube
                    && planned.format == sample_format
                    && match (&planned.colour_sample, &convert) {
                        (
                            Some(ColourSamplePlan::Shader {
                                spec,
                                source,
                                gamma,
                                ..
                            }),
                            ConvertBind::Shader {
                                spec: wanted,
                                source: wanted_source,
                            },
                        ) => {
                            spec == wanted
                                && source.image == wanted_source.image
                                && *gamma == texture.gamma
                        }
                        (
                            Some(ColourSamplePlan::Byte {
                                copies,
                                row_bytes,
                                components,
                                offset,
                                texel_bytes,
                                patch,
                                decode,
                                ..
                            }),
                            ConvertBind::Byte {
                                copies: wanted,
                                row_bytes: wanted_row,
                                components: wanted_components,
                                offset: wanted_offset,
                                texel_bytes: wanted_texel_bytes,
                                patch: wanted_patch,
                                decode: wanted_decode,
                                ..
                            },
                        ) => {
                            decode.map(|held| held.spec) == *wanted_decode
                                && row_bytes == wanted_row
                                && components == wanted_components
                                && offset == wanted_offset
                                && texel_bytes == wanted_texel_bytes
                                && copies.len() == wanted.len()
                                && copies.iter().zip(wanted).all(|(held, wanted)| {
                                    held.source.image == wanted.source.image
                                        && held.guest_bpp == wanted.guest_bpp
                                        && held.pitch_px == wanted.pitch_px
                                        && held.rows == wanted.rows
                                        && held.shift == wanted.shift
                                        && held.encode == wanted.encode
                                })
                                && patch.len() == wanted_patch.len()
                                && patch.iter().zip(wanted_patch).all(|(held, wanted)| {
                                    held.group.writer == wanted.writer
                                        && held.group.stencil == wanted.stencil
                                        && held.group.source.image == wanted.source.image
                                        && held.group.bytes == wanted.bytes
                                })
                        }
                        _ => false,
                    }
            };
            let dedup_hash = convert_dedup_hash(
                texture.width,
                texture.height,
                levels,
                texture.gamma,
                cube,
                sample_format,
                convert,
            );
            let held = dedup
                .convert
                .get(&dedup_hash)
                .and_then(|bucket| bucket.iter().copied().find(|&i| same(&planned.textures[i])));
            if let Some(index) = held {
                if !linear_proof_holds(
                    device,
                    &mut planned.textures[index],
                    sample_format,
                    linear,
                ) {
                    return Err(refused().into());
                }
                return Ok(index);
            }
            if !converted_format_usable(
                device.format_features(sample_format),
                linear,
                matches!(
                    &convert,
                    ConvertBind::Shader { spec, .. }
                        if descriptor_is_wide(spec.descriptor_base)
                ) || matches!(
                    &convert,
                    ConvertBind::Byte {
                        decode: Some(spec),
                        ..
                    } if spec.float_output()
                ),
            ) || !device
                    .image_format_properties(image_format, usage, flags)
                    .is_some_and(|properties| {
                        texture.width <= properties.max_extent.width
                            && texture.height <= properties.max_extent.height
                            && levels <= properties.max_mip_levels
                    })
            {
                return Err(refused().into());
            }
            // The bind is cloned only here, on a miss: a
            // repeat binding borrowed it whole.
            let colour_sample = match convert {
                ConvertBind::Shader { spec, source } => ColourSamplePlan::Shader {
                    spec: *spec,
                    source: *source,
                    gamma: texture.gamma,
                    convert: self.colour_convert(device, *spec)?,
                },
                ConvertBind::Byte {
                    copies,
                    row_bytes,
                    components,
                    offset,
                    texel_bytes,
                    patch,
                    decode,
                    ..
                } => {
                    // Each patch group's entries ride the
                    // arena as storage the dispatch reads,
                    // at the device's storage offset
                    // alignment; the pipeline was probed at
                    // substitution, so this only names it.
                    let mut planned_patch = Vec::with_capacity(patch.len());
                    for group in patch {
                        let entries_bytes = (group.bytes.len() * 16) as u64;
                        // SAFETY: each entry's four words
                        // write its sixteen bytes whole,
                        // every entry of the reservation.
                        let entries_offset = unsafe {
                            planned.arena_reserve_filled(
                                ArenaFamily::Depth,
                                entries_bytes as usize,
                                limits.min_storage_buffer_offset_alignment as usize,
                                |entries| {
                                    for (byte, entry) in
                                        group.bytes.iter().zip(entries.chunks_exact_mut(16))
                                    {
                                        for (word, value) in entry
                                            .chunks_exact_mut(4)
                                            .zip([byte.dst, byte.x, byte.y, byte.lane])
                                        {
                                            word.copy_from_slice(&value.to_le_bytes());
                                        }
                                    }
                                },
                            )?
                        };
                        planned_patch.push(PlannedPlanePatch {
                            group: group.clone(),
                            pipeline: self.plane_patch(device, group.spec())?,
                            entries_offset,
                            entries_bytes,
                        });
                    }
                    ColourSamplePlan::Byte {
                        copies: copies.clone(),
                        row_bytes: *row_bytes,
                        components: *components,
                        offset: *offset,
                        texel_bytes: *texel_bytes,
                        patch: planned_patch,
                        // The encode pipelines were probed
                        // at substitution, so this only
                        // names them, aligned with the
                        // copies they dispatch for.
                        encodes: copies
                            .iter()
                            .map(|copy| match copy.encode {
                                Some(spec) => self.guest_encode(device, spec).map(Some),
                                None => Ok(None),
                            })
                            .collect::<PlanResult<Vec<_>>>()?,
                        // The pipeline was probed at
                        // substitution, so this only
                        // names it.
                        decode: match decode {
                            Some(spec) => Some(PlannedGuestDecode {
                                spec: *spec,
                                pipeline: self.guest_decode(device, *spec)?,
                            }),
                            None => None,
                        },
                    }
                }
            };
            let index = planned.textures.len();
            planned.textures.push(PlannedTexture {
                width: texture.width,
                height: texture.height,
                levels,
                layers: if cube { 6 } else { 1 },
                cube,
                format: sample_format,
                source_len: 0,
                source_id: None,
                copies: Vec::new(),
                depth_sample: None,
                colour_sample: Some(colour_sample),
                cache_key: None,
                cached: None,
                direct: false,
                linear_proven: linear,
                upload_bytes: 0,
                generate_mips: levels > 1,
            });
            dedup.convert.entry(dedup_hash).or_default().push(index);
            return Ok(index);
        }
        // A depth or stencil plane descriptor a retained surface
        // answers converts from that surface, for a 2D sampler:
        // the converted image is one face, and binding it to a
        // cube sampler would name the wrong dimension. One
        // nothing retained answers falls through to the
        // ordinary path, which refuses its unwritten guest
        // bytes whole.
        if !cube_sampler
            && let Some(spec) = depth_sample_shape(texture, false)
            && let Some(index) =
                self.plan_depth_texture(device, scene, target, texture, spec, limits, planned, dedup)?
        {
            return Ok(index);
        }
        let target_bytes =
            target_bytes(target);
        let Some(mut shape) = texture_shape(texture, cube_sampler, limits) else {
            note_texture_refusal(format!(
                "shape {}x{} faces {} cube_sampler {cube_sampler} format {:#x} texel {:?}",
                texture.width, texture.height, texture.faces, texture.base_format, texture.texel
            ));
            return Err(IneligibleReason::Texture.into());
        };
        if !keep_earlier
            && texture.guest_bytes_unwritten
            && self.state.retained.images.keys().any(|key| {
                ranges_overlap(
                    texture.data_addr,
                    texture_guest_bytes(texture),
                    key.0,
                    surface_bytes(key.3, key.1, key.2, key.4),
                )
            })
        {
            // A retained surface claims these unwritten bytes
            // and no substitution served it (the single-scene
            // path); uploading the snapshot would bind stale
            // guest bytes over pixels only the GPU holds.
            note_texture_refusal(format!(
                "unwritten retained claim addr {:#x} {}x{}",
                texture.data_addr, texture.width, texture.height
            ));
            return Err(IneligibleReason::Texture.into());
        }
        if !keep_earlier && own_surface_sample_refused(texture, target.data_addr, target_bytes) {
            note_texture_refusal(format!(
                "unwritten {} addr {:#x} {}x{} faces {} format {:#x} row {} texel {:?} target {:#x} depth {:#x} stencil {:#x}",
                texture.guest_bytes_unwritten,
                texture.data_addr,
                texture.width,
                texture.height,
                texture.faces,
                texture.base_format,
                texture.row_bytes,
                texture.texel,
                target.data_addr,
                scene.depth_addr,
                scene.stencil_addr
            ));
            return Err(IneligibleReason::Texture.into());
        }
        if address_mode(texture.addr_mode_u).is_none()
            || address_mode(texture.addr_mode_v).is_none()
        {
            return refuse_detail(
                IneligibleReason::SamplerState,
                format!(
                    "addr modes {} {} format {:#x}",
                    texture.addr_mode_u, texture.addr_mode_v, texture.base_format
                ),
            );
        }
        // An RG32F binding respells as half float where
        // its linear ask needs it, the ask judged at the
        // declared levels: a mip-linear ask over a chain
        // the half lanes can generate and filter takes
        // them, where the exact lanes would keep one
        // level and step. The format keys the dedup and
        // the retained cache below, so a point binding of
        // the same texels keeps its own exact image beside
        // the half one.
        if texture.texel == TexelSeam::Rg32Float {
            (shape.format, shape.half_convert) = rg32_upload_format(
                texture_filter_linear(texture, shape.levels),
                |format| device.format_features(format),
            );
        }
        // The guest's own levels, where the snapshot held
        // the whole declared chain, upload as written:
        // generating over them samples a chain the guest
        // never authored. Judged by level count and byte
        // length alone, so a cache hit never forces the
        // lazy decode to prove it.
        let guest_chain = guest_chain_selected(
            guest_levels_rule(),
            shape.levels,
            texture
                .guest_mips
                .as_ref()
                .map(|mips| (mips.levels, mips.bytes)),
            guest_mip_bytes(
                texture.width,
                texture.height,
                shape.levels,
                shape.bytes_per_texel,
                shape.faces,
            ),
        );
        // A chain the guest did not author is generated
        // on the GPU from level 0 where the device can
        // blit it. A float chain exists only that way or
        // as the guest's own - the CPU chain spells RGBA8
        // alone - so where neither holds, or the format's
        // image answer cannot carry the chain's levels
        // and layers, the float image keeps the one level
        // it always had instead of refusing a scene that
        // drew before the declaration was honoured.
        // Judged here, before the identity and cache keys
        // name the level count, so a downgraded binding
        // keys as the one-level image it uploads. RGBA8
        // keeps its CPU chain where the blit is missing.
        let mut generate_mips = shape.levels > 1
            && !guest_chain
            && mip_generation_supported(device.format_features(shape.format));
        if shape.levels > 1 && texture.texel != TexelSeam::Rgba8 {
            let flags = if shape.cube {
                vk::ImageCreateFlags::CUBE_COMPATIBLE
            } else {
                vk::ImageCreateFlags::empty()
            };
            let fits = (generate_mips || guest_chain)
                && device
                    .image_format_properties(
                        shape.format,
                        vk::ImageUsageFlags::SAMPLED
                            | vk::ImageUsageFlags::TRANSFER_DST
                            | if generate_mips {
                                vk::ImageUsageFlags::TRANSFER_SRC
                            } else {
                                vk::ImageUsageFlags::empty()
                            },
                        flags,
                    )
                    .is_some_and(|properties| {
                        texture_format_fits(&properties, texture, &shape)
                    });
            if !fits {
                shape.levels = 1;
                generate_mips = false;
                // A half respelling the mip ask alone
                // forced buys nothing once the chain is
                // gone: the exact lanes stand again, rather
                // than point sampling narrower ones.
                if shape.half_convert && !texture_filter_linear(texture, 1) {
                    shape.format = vk::Format::R32G32_SFLOAT;
                    shape.half_convert = false;
                }
            }
        }
        let linear = texture_filter_linear(texture, shape.levels)
            && linear_filter_supported(device, shape.format);
        let identity = (
            texture.key,
            texture.width,
            texture.height,
            shape.format.as_raw(),
            shape.layers,
            shape.levels,
        );
        let cache_key = TextureCacheKey {
            identity: texture.key,
            width: texture.width,
            height: texture.height,
            format: shape.format.as_raw(),
            layers: shape.layers,
            levels: shape.levels,
        };
        // A verified dedup hit has already passed the device
        // proofs below: the identity names the width, height,
        // format, layers and levels they judge. The
        // per-binding checks above still ran, and the decoded
        // length still answers for this spelling's faces.
        if let Some(&index) = dedup.identity.get(&identity) {
            // Identity first, without reading the texels:
            // a lazy decode the planned image or the
            // retained cache already answers by identity
            // is never forced to prove the hit, and its
            // length is the held image's, which already
            // passed the shape. Only where no identity
            // answers are the bytes read, for the exact
            // compare a hash collision owes: the key is a
            // hash of identity inputs, not a proof of
            // equal pixels.
            let existing = &planned.textures[index];
            let mut held_len = (existing.source_len != 0).then_some(existing.source_len);
            let identity_hit = existing
                .source_id
                .as_ref()
                .is_some_and(|id| id.same_decode(&texture.rgba))
                || existing.cached.is_some_and(|(_, view)| {
                    match self.state.textures.lookup(cache_key, &texture.rgba) {
                        Some((cached, len)) if cached.view == view => {
                            held_len = Some(len);
                            true
                        }
                        _ => false,
                    }
                });
            // The held decode's own resident bytes answer
            // the content compare: they are the immutable
            // level 0 the planned image uploads, so no
            // second copy is kept beside the handle. A
            // held decode not yet resident answers nothing
            // here rather than forcing its decode.
            let verified = identity_hit
                || planned.textures[index]
                    .source_id
                    .as_ref()
                    .and_then(Texels::resident_bytes)
                    .is_some_and(|held| held == texture.rgba.as_slice());
            if verified {
                if !linear_proof_holds(
                    device,
                    &mut planned.textures[index],
                    shape.format,
                    linear,
                ) {
                    note_texture_refusal(format!(
                        "format {:?} not usable linear {linear}",
                        shape.format
                    ));
                    return Err(IneligibleReason::Texture.into());
                }
                // The held length judges the shape: an
                // identity hit never reads its own bytes
                // to learn it, and a content hit compared
                // equal to the held source.
                if held_len.is_some_and(|len| len != shape.expected_bytes) {
                    note_texture_refusal(format!(
                        "decoded {} bytes, shape expects {} ({}x{} faces {})",
                        held_len.unwrap_or(0),
                        shape.expected_bytes,
                        texture.width,
                        texture.height,
                        texture.faces
                    ));
                    return Err(IneligibleReason::Texture.into());
                }
                self.state.texture_hits += 1;
                return Ok(index);
            }
        }
        if !texture_format_usable(device.format_features(shape.format), linear) {
            note_texture_refusal(format!(
                "format {:?} not usable linear {linear}",
                shape.format
            ));
            return Err(IneligibleReason::Texture.into());
        }
        // Generating the chain on the GPU, where the
        // device blits it, is what keeps planning cheap:
        // building it on the CPU in planning was the
        // chain's whole plan cost on a title whose declared
        // levels had just started reaching this backend
        // (22 misses a chain, 158ms of texture plan, 32MB
        // staged, against 6 misses and 8MB before the
        // declaration arrived). The blit filters linearly
        // in the format's own space - sRGB levels average
        // in linear light, as the CPU chain's gamma table
        // did, and float levels average in float - and an
        // RGBA8 format the device cannot blit linearly
        // keeps the CPU chain whole.
        // The format's own image answer: a cube or float shape the
        // device cannot create refuses here, not at upload.
        let flags = if shape.cube {
            vk::ImageCreateFlags::CUBE_COMPATIBLE
        } else {
            vk::ImageCreateFlags::empty()
        };
        let fits = device
            .image_format_properties(
                shape.format,
                vk::ImageUsageFlags::SAMPLED
                    | vk::ImageUsageFlags::TRANSFER_DST
                    | if generate_mips {
                        vk::ImageUsageFlags::TRANSFER_SRC
                    } else {
                        vk::ImageUsageFlags::empty()
                    },
                flags,
            )
            .is_some_and(|properties| texture_format_fits(&properties, texture, &shape));
        if !fits {
            note_texture_refusal(format!(
                "format {:?} cannot carry {}x{} layers {} levels {}",
                shape.format, texture.width, texture.height, shape.layers, shape.levels
            ));
            return Err(IneligibleReason::Texture.into());
        }
        // A retained image with these exact bytes samples as
        // it stands: no staging, no mip chain, no upload.
        // Nothing between planning and execution evicts, and
        // eviction itself waits for a scene fence, so the
        // image outlives the submission that names it.
        if let Some((cached, held_len)) =
            self.state.textures.lookup(cache_key, &texture.rgba)
        {
            // The held length judges this spelling's
            // shape; reading the decode to learn it is
            // exactly the forced work the hit avoids.
            if held_len != shape.expected_bytes {
                note_texture_refusal(format!(
                    "decoded {held_len} bytes, shape expects {} ({}x{} faces {})",
                    shape.expected_bytes, texture.width, texture.height, texture.faces
                ));
                return Err(IneligibleReason::Texture.into());
            }
            let cached = (cached.image, cached.view);
            let index = planned.textures.len();
            planned.textures.push(PlannedTexture {
                width: texture.width,
                height: texture.height,
                levels: shape.levels,
                layers: shape.layers,
                cube: shape.cube,
                format: shape.format,
                source_len: held_len,
                source_id: Some(texture.rgba.clone()),
                copies: Vec::new(),
                depth_sample: None,
                colour_sample: None,
                cache_key: Some(cache_key),
                cached: Some(cached),
                direct: false,
                linear_proven: linear,
                upload_bytes: 0,
                generate_mips: false,
            });
            dedup.identity.entry(identity).or_insert(index);
            self.state.texture_hits += 1;
            return Ok(index);
        }
        // Miss path only: the upload reads these bytes
        // whole, so their length is judged here and
        // never in front of an identity hit.
        if texture.rgba.len() != shape.expected_bytes {
            note_texture_refusal(format!(
                "decoded {} bytes, shape expects {} ({}x{} faces {})",
                texture.rgba.len(),
                shape.expected_bytes,
                texture.width,
                texture.height,
                texture.faces
            ));
            return Err(IneligibleReason::Texture.into());
        }
        self.state.texture_misses += 1;
        self.state.textures.note_miss(cache_key, &texture.rgba);
        // Name each distinct miss once, under the shared
        // diagnostic cap: address and shape decide churn
        // against genuinely dynamic content, and a title
        // streaming endless distinct textures must not
        // grow the logged set or the log without bound.
        note_once_keyed(
            format!(
                "texture miss {:#x} {}x{} fmt {:#x}",
                texture.data_addr, texture.width, texture.height, texture.base_format
            ),
            || {
                format!(
                    "texture miss addr {:#x} {}x{} fmt {:#x} levels {} bytes {}",
                    texture.data_addr,
                    texture.width,
                    texture.height,
                    texture.base_format,
                    shape.levels,
                    shape.expected_bytes
                )
            },
        );
        let staging_start = planned.staging_len;
        // Reserve the filled staging a miss will produce
        // up front: a generated chain or a half
        // conversion. A plain copy stages direct from
        // its decode and reserves nothing. A mip chain
        // is under twice level 0. Growth at least
        // doubles the capacity: an exact reserve a miss
        // reallocates and copies the whole staging arena
        // again for nearly every miss in a scene.
        // Staging texels: four bytes under the half
        // respelling, the decoded width otherwise. That
        // is also the image's texel width in every
        // spelling, so the chain accounting below prices
        // a half-respelled chain at four bytes a texel,
        // not the decoded eight.
        let staging_bpt = if shape.half_convert {
            4
        } else {
            shape.bytes_per_texel
        };
        // Staging carries each face the image actually
        // samples once: every cube face, the one flat face
        // a cube sampler replicates over its six layers, or
        // face 0 of a cube on a 2D sampler. Every layer's
        // copy reads its face's one staging, replicated
        // layers included, in every branch below.
        let built_faces = if shape.cube { shape.faces } else { 1 };
        let cpu_chain = !(guest_chain && shape.levels > 1)
            && shape.levels > 1
            && !generate_mips;
        let want = if cpu_chain || (shape.half_convert && guest_chain && shape.levels > 1) {
            shape.expected_bytes * 2
        } else if shape.half_convert {
            shape.expected_bytes / shape.bytes_per_texel * staging_bpt * built_faces as usize
                / shape.faces.max(1) as usize
        } else {
            0
        };
        if planned.staging.capacity() - planned.staging.len() < want {
            planned
                .staging
                .reserve(want.max(planned.staging.capacity()));
        }
        let mut copies = Vec::with_capacity((shape.levels * shape.layers) as usize);
        // One face's chain bytes; the cache accounts the
        // chain whole over every layer however it is
        // produced, while staging below may carry level 0
        // alone where the GPU generates the rest.
        let chain_bytes: usize = (0..shape.levels)
            .map(|level| {
                (texture.width >> level).max(1) as usize
                    * (texture.height >> level).max(1) as usize
                    * staging_bpt
            })
            .sum();
        if guest_chain && shape.levels > 1 {
            // The guest's chain stages whole, level for
            // level per face the image samples; a
            // replicated flat face reads the one staged
            // chain from every layer. The decode is read
            // here, on the miss, and nowhere on a hit.
            let mips = texture.guest_mips.as_ref().expect("judged above");
            if mips.texels.len() != mips.bytes {
                note_texture_refusal(format!(
                    "guest mip bytes {} of {} declared",
                    mips.texels.len(),
                    mips.bytes
                ));
                return Err(IneligibleReason::Texture.into());
            }
            let face_bytes = shape.expected_bytes / shape.faces as usize;
            let guest_face_bytes = mips.bytes / shape.faces as usize;
            let mut offsets = Vec::with_capacity((built_faces * shape.levels) as usize);
            for face in 0..built_faces as usize {
                // Level 0 from the decode, the rest from
                // the guest chain, each piece converted
                // where the half respelling asks.
                let mut cursor = 0usize;
                for level in 0..shape.levels {
                    let w = (texture.width >> level).max(1) as usize;
                    let h = (texture.height >> level).max(1) as usize;
                    let piece = w * h * shape.bytes_per_texel;
                    let (source, range) = if level == 0 {
                        let at = face * face_bytes;
                        (texture.rgba.clone(), at..at + piece)
                    } else {
                        let at = face * guest_face_bytes + cursor;
                        cursor += piece;
                        (mips.texels.clone(), at..at + piece)
                    };
                    let offset = if shape.half_convert {
                        let staged = piece / shape.bytes_per_texel * staging_bpt;
                        let src = &source[range];
                        // SAFETY: the conversion writes every
                        // staged byte and reads none of it.
                        unsafe {
                            planned.staging_filled(staged, staging_bpt, |dst| {
                                rg32_to_half_into(dst, src)
                            })?
                        }
                    } else {
                        planned.staging_direct(source, range, staging_bpt)?
                    };
                    offsets.push(offset);
                }
            }
            for layer in 0..shape.layers {
                let face = (layer % shape.faces) as usize;
                for level in 0..shape.levels {
                    copies.push(PlannedCopy {
                        offset: offsets[face * shape.levels as usize + level as usize],
                        width: (texture.width >> level).max(1),
                        height: (texture.height >> level).max(1),
                        level,
                        layer,
                    });
                }
            }
        } else if shape.levels > 1 && !generate_mips {
            // The chains build straight into staging at
            // the alignment each level's copy would have
            // taken as separate pieces: every level is
            // a whole number of texels, so the levels sit
            // back to back at the same offsets, and the
            // planning budget refuses at the same size.
            // Layer-major, as the wgpu upload lays them out:
            // every level of one face, then the next face.
            let base = planned
                .staging_len
                .next_multiple_of(shape.bytes_per_texel.max(1));
            if base + chain_bytes * built_faces as usize > 512 * 1024 * 1024 {
                return Err(refuse_err(IneligibleReason::ResourceLimit).into());
            }
            let face_bytes = shape.expected_bytes / shape.faces as usize;
            let mut chain_levels = 0;
            let built = planned.staging_built(shape.bytes_per_texel, |staging| {
                chain_levels = build_mip_chain_into(
                    staging,
                    texture.width,
                    texture.height,
                    built_faces,
                    &texture.rgba[..face_bytes * built_faces as usize],
                    texture.gamma,
                    shape.levels,
                );
            });
            debug_assert_eq!(built as usize, base);
            debug_assert_eq!(chain_levels, shape.levels);
            debug_assert_eq!(
                planned.staging_len,
                base + chain_bytes * built_faces as usize
            );
            for layer in 0..shape.layers {
                // A replicated flat face reads the one built
                // chain from every layer; a cube face reads
                // its own.
                let mut cursor = base + (layer % shape.faces) as usize * chain_bytes;
                for level in 0..shape.levels {
                    let w = (texture.width >> level).max(1);
                    let h = (texture.height >> level).max(1);
                    copies.push(PlannedCopy {
                        offset: cursor as u64,
                        width: w,
                        height: h,
                        level,
                        layer,
                    });
                    cursor += w as usize * h as usize * shape.bytes_per_texel;
                }
            }
        } else {
            // Level 0 alone, staged per built face: a
            // replicated flat face stages once and every
            // layer's copy reads that staging, as the chain
            // branches above already stage it.
            let face_bytes = shape.expected_bytes / shape.faces as usize;
            let staging_face_bytes = face_bytes / shape.bytes_per_texel * staging_bpt;
            let mut offsets = Vec::with_capacity(built_faces as usize);
            for face in 0..built_faces as usize {
                let range = face * face_bytes..face * face_bytes + face_bytes;
                let offset = if shape.half_convert {
                    let src = &texture.rgba[range];
                    // Convert straight into the staging
                    // reservation: no half-sized temporary
                    // beside the decoded source, and no
                    // zero-fill under bytes the conversion
                    // overwrites whole.
                    // SAFETY: the conversion writes every
                    // staged byte and reads none of it.
                    unsafe {
                        planned.staging_filled(staging_face_bytes, staging_bpt, |dst| {
                            rg32_to_half_into(dst, src)
                        })?
                    }
                } else {
                    planned.staging_direct(
                        texture.rgba.clone(),
                        range,
                        shape.bytes_per_texel,
                    )?
                };
                offsets.push(offset);
            }
            for layer in 0..shape.layers {
                copies.push(PlannedCopy {
                    offset: offsets[(layer % shape.faces) as usize],
                    width: texture.width,
                    height: texture.height,
                    level: 0,
                    layer,
                });
            }
        }
        let index = planned.textures.len();
        planned.textures.push(PlannedTexture {
            width: texture.width,
            height: texture.height,
            levels: shape.levels,
            layers: shape.layers,
            cube: shape.cube,
            format: shape.format,
            source_len: texture.rgba.len(),
            source_id: Some(texture.rgba.clone()),
            copies,
            depth_sample: None,
            colour_sample: None,
            cache_key: Some(cache_key),
            cached: None,
            direct: false,
            linear_proven: linear,
            // The cache accounts the image whole - chain
            // over every layer, one level included - however
            // little staging carried it: a replicated face
            // staged once still lands in six layers.
            upload_bytes: (chain_bytes * shape.layers as usize) as u64,
            generate_mips,
        });
        self.state.texture_upload_bytes +=
            (planned.staging_len - staging_start) as u64;
        dedup.identity.entry(identity).or_insert(index);
        Ok(index)
    }

    /// Plan one self-window binding: the attachment
    /// window converted through the colour-conversion
    /// shader into its own image, deduped by spelling
    /// and source - a start image is converted once
    /// before the pass and never overwritten by a live
    /// refill a later reader needs.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn plan_self_window(
        &mut self,
        device: &Device,
        texture: &GxmTexture,
        spec: ColourConvertSpec,
        source: SelfWindowSource,
        limits: &vk::PhysicalDeviceLimits,
        planned: &mut PlannedScene,
        dedup: &mut TextureDedup,
    ) -> PlanResult<usize> {
        let float = descriptor_is_wide(spec.descriptor_base);
        let sample_format = if float {
            vk::Format::R16G16B16A16_SFLOAT
        } else if texture.gamma {
            vk::Format::R8G8B8A8_SRGB
        } else {
            vk::Format::R8G8B8A8_UNORM
        };
        let linear = texture_filter_linear(texture, 1)
            && linear_filter_supported(device, sample_format);
        let refused = |detail: String| {
            note_texture_refusal(detail);
            IneligibleReason::Texture
        };
        if texture.width > limits.max_image_dimension2_d
            || texture.height > limits.max_image_dimension2_d
            || address_mode(texture.addr_mode_u).is_none()
            || address_mode(texture.addr_mode_v).is_none()
        {
            return Err(refused(format!(
                "self-window shape addr {:#x} {}x{} addr modes {} {}",
                texture.data_addr,
                texture.width,
                texture.height,
                texture.addr_mode_u,
                texture.addr_mode_v
            ))
            .into());
        }
        let dedup_key = (
            texture.width,
            texture.height,
            sample_format.as_raw(),
            spec,
            texture.gamma,
            source,
        );
        if let Some(&index) = dedup.self_window.get(&dedup_key) {
            if !linear_proof_holds(device, &mut planned.textures[index], sample_format, linear) {
                return Err(refused(format!(
                    "self-window linear addr {:#x} {}x{}",
                    texture.data_addr, texture.width, texture.height
                ))
                .into());
            }
            return Ok(index);
        }
        if !self.convert_support.shader
            || (float && !self.convert_support.float_shader)
        {
            return Err(refused(format!(
                "self-window conversion unsupported addr {:#x} {}x{}",
                texture.data_addr, texture.width, texture.height
            ))
            .into());
        }
        if !converted_format_usable(device.format_features(sample_format), linear, float)
            || !device
                .image_format_properties(
                    convert_format(spec),
                    vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::COLOR_ATTACHMENT,
                    if float {
                        vk::ImageCreateFlags::empty()
                    } else {
                        vk::ImageCreateFlags::MUTABLE_FORMAT
                    },
                )
                .is_some_and(|properties| {
                    texture.width <= properties.max_extent.width
                        && texture.height <= properties.max_extent.height
                })
        {
            return Err(refused(format!(
                "self-window format addr {:#x} {}x{} sample_format {sample_format:?}",
                texture.data_addr, texture.width, texture.height
            ))
            .into());
        }
        let convert = self.colour_convert(device, spec)?;
        let index = planned.textures.len();
        planned.textures.push(PlannedTexture {
            width: texture.width,
            height: texture.height,
            levels: 1,
            layers: 1,
            cube: false,
            format: sample_format,
            source_len: 0,
            source_id: None,
            copies: Vec::new(),
            depth_sample: None,
            colour_sample: Some(ColourSamplePlan::SelfWindow {
                spec,
                gamma: texture.gamma,
                convert,
                source,
            }),
            cache_key: None,
            cached: None,
            direct: false,
            linear_proven: linear,
            upload_bytes: 0,
            generate_mips: false,
        });
        dedup.self_window.entry(dedup_key).or_insert(index);
        if source == SelfWindowSource::Start {
            planned.self_start.push(index);
        }
        note_once_keyed(
            format!(
                "self-window {}x{} at {},{} source {source:?}",
                texture.width, texture.height, spec.src_offset.0, spec.src_offset.1
            ),
            || {
                format!(
                    "self-window: sampler {:#x} reads {}x{} window at ({}, {}) of its own target, converted from the attachment ({source:?})",
                    texture.data_addr,
                    texture.width,
                    texture.height,
                    spec.src_offset.0,
                    spec.src_offset.1
                )
            },
        );
        Ok(index)
    }
}

/// Whether a deduped planned texture may serve a binding
/// filtering as `linear` asks: a nearest binding, or one
/// whose linear proof already ran, needs no device query;
/// a linear binding against an unproven entry runs that
/// one check and records it for the next repeat.
fn linear_proof_holds(
    device: &Device,
    planned: &mut PlannedTexture,
    format: vk::Format,
    linear: bool,
) -> bool {
    if !linear || planned.linear_proven {
        return true;
    }
    if !linear_filter_supported(device, format) {
        return false;
    }
    planned.linear_proven = true;
    true
}

#[cfg(test)]
mod dedup_index_tests {
    use super::*;

    fn byte_bind(row_bytes: u32) -> SampleBind {
        SampleBind::Convert(ConvertBind::Byte {
            copies: Vec::new(),
            row_bytes,
            components: 0,
            offset: 0,
            texel_bytes: 4,
            patch: Vec::new(),
            format: vk::Format::R8G8B8A8_UNORM,
            decode: None,
        })
    }

    /// The direct-bind index answers the first bind for a
    /// draw, stage and unit, as the linear find did, and
    /// nothing for a unit no bind names.
    #[test]
    fn direct_bind_index_keeps_the_first_bind() {
        let direct: DirectBinds = vec![
            (3, false, 1, byte_bind(16)),
            (3, false, 1, byte_bind(32)),
            (3, true, 1, byte_bind(64)),
        ];
        let index = direct_bind_index(&direct);
        let row = |key| match index.get(&key) {
            Some(SampleBind::Convert(ConvertBind::Byte { row_bytes, .. })) => Some(*row_bytes),
            _ => None,
        };
        assert_eq!(row((3, false, 1)), Some(16), "first bind wins");
        assert_eq!(row((3, true, 1)), Some(64), "stage is part of the key");
        assert_eq!(row((3, false, 2)), None, "unbound unit");
        assert_eq!(row((4, false, 1)), None, "unbound draw");
    }

    /// The conversion bucket hash names exactly the dedup
    /// fields: an identical spelling hashes alike, and
    /// extent or the byte row shape move it. Gamma is a
    /// shader-spelling field; the byte spelling's sample
    /// format already names it.
    #[test]
    fn convert_dedup_hash_names_the_compared_fields() {
        let bind = match byte_bind(16) {
            SampleBind::Convert(convert) => convert,
            _ => unreachable!(),
        };
        let format = vk::Format::R8G8B8A8_UNORM;
        let hash = convert_dedup_hash(64, 32, 1, false, false, format, &bind);
        assert_eq!(hash, convert_dedup_hash(64, 32, 1, false, false, format, &bind));
        assert_ne!(hash, convert_dedup_hash(128, 32, 1, false, false, format, &bind));
        assert_ne!(hash, convert_dedup_hash(64, 32, 3, false, false, format, &bind));
        assert_ne!(hash, convert_dedup_hash(64, 32, 1, false, true, format, &bind));
        let other = match byte_bind(32) {
            SampleBind::Convert(convert) => convert,
            _ => unreachable!(),
        };
        assert_ne!(hash, convert_dedup_hash(64, 32, 1, false, false, format, &other));
    }
}
