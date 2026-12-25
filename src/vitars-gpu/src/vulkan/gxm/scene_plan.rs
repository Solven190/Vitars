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
pub(super) fn convert_dedup_hash(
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
