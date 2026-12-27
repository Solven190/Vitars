//! A draw sampling a window of its own pass's colour
//! target: which contents the window holds, judged the
//! way the wgpu chain judges it.
//!
//! Guest memory under the window is unwritten - the
//! target lives in the attachment - so the binding is
//! served by converting the attachment window through
//! the colour-conversion shader. Which attachment the
//! reader sees depends on the pass so far:
//!
//! - an earlier surface already answers the descriptor
//!   and this pass neither wrote the window nor reads it
//!   under its own pixels: the earlier answer stands;
//! - the window lies under the reader's own pixels: the
//!   attachment as the pass found it (seed or clear),
//!   the tile GPU's answer, unless the scene-start knob
//!   is off;
//! - an earlier draw in this pass wrote the window: the
//!   live attachment, converted in a cut before the
//!   reader, refilled before every such reader;
//! - nothing wrote it and nothing earlier answers: the
//!   attachment as found.
//!
//! Only an exact translated window converts: the same
//! proof a retained-surface conversion demands, so row
//! pitch, texel seam, mip, cube, float-seam and
//! multisample shapes refuse by name as before. The
//! converted image the window binds is planned here
//! too, deduped by spelling and source.
//!
//! Recorded split of `scene.rs` (the restructure's
//! record-sequencing and sampled-surface slice,
//! `docs/vulkan-restructure.md`, gate 3).

use super::device::Device;
use super::refusal::IneligibleReason;
use super::refusal::note_texture_refusal;
use super::scene_convert_bind::own_surface_sample_refused;
use super::scene_convert_chain::linear_proof_holds;
use super::scene_convert_plan::convert_spec_window;
use super::scene_convert_support::convert_format;
use super::scene_draw_gate::linear_filter_supported;
use super::scene_draw_loop::DrawnRects;
use super::scene_draw_loop::PixelRect;
use super::scene_draw_loop::rect_covers_window;
use super::scene_draw_loop::viewport_pixel_rect;
use super::scene_gates::PlanResult;
use super::scene_plan_scene::PlannedScene;
use super::scene_plan_shape::TargetSurface;
use super::scene_plan_shape::draw_rasterises_in;
use super::scene_plan_shape::target_bytes;
use super::scene_plan_surface::ColourConvertSpec;
use super::scene_plan_surface::SelfWindowSource;
use super::scene_plan_texture::ColourSamplePlan;
use super::scene_plan_texture::PlannedTexture;
use super::scene_plan_texture::SelfWindowDedupKey;
use super::scene_plan_texture::TextureDedup;
use super::scene_shape_detail::note_once_keyed;
use super::scene_target_spelling::descriptor_is_wide;
use super::scene_texture_host::TexturePlanHost;
use super::scene_texture_shape::converted_format_usable;
use super::scene_texture_shape::texture_filter_linear;
use super::translate::ColourKind;
use super::translate::address_mode;
use crate::gpu_state::self_window_sampling;
use crate::gpu_state::self_window_scene_start;
use ash::vk;
use std::sync::Arc;
use vitars_platform::gpu::GxmDraw;
use vitars_platform::gpu::GxmTexture;
use vitars_platform::gpu::GxpTex;
use vitars_platform::gpu::RenderScene;
use vitars_platform::gpu::RttTarget;

/// What one self-window binding is served by.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SelfDecision {
    /// An earlier surface's answer stands.
    KeepEarlier,
    /// Convert the attachment window from `source`.
    Convert(SelfWindowSource),
}

/// Judge one window from what the pass did to it:
/// `written` by an earlier non-skipped draw, `under` the
/// reader's own pixels, `earlier` answered by a surface
/// before this pass, `scene_start` the knob's state.
pub(crate) fn classify(
    written: bool,
    under: bool,
    earlier: bool,
    scene_start: bool,
) -> SelfDecision {
    if under && scene_start {
        SelfDecision::Convert(SelfWindowSource::Start)
    } else if written {
        SelfDecision::Convert(SelfWindowSource::Live)
    } else if earlier {
        SelfDecision::KeepEarlier
    } else {
        SelfDecision::Convert(SelfWindowSource::Start)
    }
}

/// Whether converting this pass's own attachment wins
/// over any earlier answer, judged without knowing
/// whether one exists: a written window, or one under
/// the reader with the scene-start knob on, is the
/// newest contents either way. Substitution and the
/// chain-shape judgement ask this before an earlier
/// answer can claim the binding.
pub(crate) fn self_wins(written: bool, under: bool, scene_start: bool) -> bool {
    written || (under && scene_start)
}

/// A pixel rectangle: x, y, width, height.
/// The reader's own writable rectangle: its viewport,
/// narrowed by an OUTSIDE region clip. An INSIDE clip
/// does not narrow it, matching the wgpu judgement this
/// adapts.
pub(crate) fn own_pixel_rect(draw: &GxmDraw, width: u32, height: u32) -> PixelRect {
    let own = viewport_pixel_rect(draw, width, height);
    if draw.region_clip.mode & 0xC000_0000 != vitars_platform::gpu::RegionClip::OUTSIDE {
        return own;
    }
    let Some((x, y, w, h)) = draw.region_clip.rect_in(width, height) else {
        return own;
    };
    let left = own.0.max(x as f32);
    let top = own.1.max(y as f32);
    let right = (own.0 + own.2).min((x + w) as f32);
    let bottom = (own.1 + own.3).min((y + h) as f32);
    (left, top, (right - left).max(0.0), (bottom - top).max(0.0))
}

/// The exact conversion spelling of `texture` as a
/// window of `target`, where this pass may serve it
/// from its own attachment: single-sample, a blending
/// colour kind the conversion shader reads back, no
/// cube sampler, and the retained-conversion proof
/// whole.
pub(crate) fn self_window_spec(
    texture: &GxmTexture,
    target: &RttTarget,
    samples: u32,
    kind: ColourKind,
    cube_sampler: bool,
) -> Option<ColourConvertSpec> {
    if !self_window_sampling()
        || samples != 1
        || cube_sampler
        || !matches!(kind, ColourKind::Unorm8 | ColourKind::Float16)
    {
        return None;
    }
    convert_spec_window(texture, &TargetSurface::from(target))
}

/// Judge one binding against its own target: the exact
/// window spelling and the decision, where the
/// descriptor names a window of the target at all.
/// `earlier` states whether a surface before this pass
/// answers it; callers that cannot know yet ask
/// [`self_wins`] on the written/under pair instead.
pub(crate) fn judge_self_window(
    texture: &GxmTexture,
    target: &RttTarget,
    samples: u32,
    kind: ColourKind,
    cube_sampler: bool,
    drawn: &DrawnRects,
    reader: &GxmDraw,
    earlier: bool,
) -> Option<(ColourConvertSpec, SelfDecision)> {
    let spec = self_window_spec(texture, target, samples, kind, cube_sampler)?;
    let (x, y) = spec.src_offset;
    let written = drawn.wrote(x, y, texture.width, texture.height);
    let under = rect_covers_window(
        own_pixel_rect(reader, target.width, target.height),
        x,
        y,
        texture.width,
        texture.height,
    );
    Some((
        spec,
        classify(written, under, earlier, self_window_scene_start()),
    ))
}

/// Whether converting the own attachment wins over any
/// earlier answer for a binding spelling `spec`, for
/// the passes that judge before an earlier answer is
/// known: what the pass wrote and what the reader
/// covers, judged fresh a binding however the spelling
/// was reached.
pub(crate) fn spec_wins(
    spec: ColourConvertSpec,
    texture: &GxmTexture,
    target: &RttTarget,
    drawn: &DrawnRects,
    reader: &GxmDraw,
) -> bool {
    let (x, y) = spec.src_offset;
    let written = drawn.wrote(x, y, texture.width, texture.height);
    let under = rect_covers_window(
        own_pixel_rect(reader, target.width, target.height),
        x,
        y,
        texture.width,
        texture.height,
    );
    self_wins(written, under, self_window_scene_start())
}

/// One chain's self-window spellings, judged once a
/// binding set: a set's draws share one textures Arc,
/// so its identity with the stage and slot names the
/// descriptor exactly. The target's address, extent,
/// pitch, format and gamma and the sample count, kind
/// and cube state name the other half of the spelling,
/// so one set read against two targets, or in two
/// stages or slots, is judged a spelling each. The
/// Arc clone pins the identity for the chain, as the
/// claimed memo pins its own. Only the spelling is
/// held: whether it wins is the reader's own draw and
/// the pass before it, and is judged fresh a binding -
/// from the spelling itself where the caller already
/// holds it, as substitution's action memo does a
/// scene, never by probing this cache again.
#[derive(Default)]
pub(crate) struct SelfWindowSpecCache {
    // (textures Arc, vertex stage, slot, target address,
    // width, height, stride, format, gamma, samples,
    // kind, cube sampler) -> spelling.
    specs: vitars_platform::fasthash::FxHashMap<
        (
            usize,
            bool,
            usize,
            u32,
            u32,
            u32,
            u32,
            u32,
            bool,
            u32,
            u8,
            bool,
        ),
        Option<ColourConvertSpec>,
    >,
    pins: Vec<Arc<[GxpTex]>>,
}

// Cache probes a scan spent, for the probe tests: a
// binding spelling through the cache, however the
// spelling was held.
#[cfg(test)]
thread_local! {
    static WINS_PROBES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn wins_probe_count() -> usize {
    WINS_PROBES.with(|probes| probes.get())
}

#[cfg(test)]
pub(crate) fn reset_wins_probes() {
    WINS_PROBES.with(|probes| probes.set(0));
}

impl SelfWindowSpecCache {
    /// Spellings judged so far, for the key tests.
    #[cfg(test)]
    pub(crate) fn judged(&self) -> usize {
        self.specs.len()
    }

    /// Whether the own attachment wins for slot `slot`
    /// of `bound_textures`, spelling through the cache.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn wins(
        &mut self,
        bound_textures: &Arc<[GxpTex]>,
        vertex: bool,
        slot: usize,
        target: &RttTarget,
        samples: u32,
        kind: ColourKind,
        cube_sampler: bool,
        drawn: &DrawnRects,
        reader: &GxmDraw,
    ) -> bool {
        self.wins_spelled(
            bound_textures,
            vertex,
            slot,
            target,
            samples,
            kind,
            cube_sampler,
            drawn,
            reader,
        )
        .0
    }

    /// [`Self::wins`] with the spelling it judged by,
    /// for a caller holding that spelling beside its
    /// own verdict: the spelling names no part of the
    /// reader or the pass before it, so a later binding
    /// of the set against the same target re-judges
    /// [`spec_wins`] from it whole.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn wins_spelled(
        &mut self,
        bound_textures: &Arc<[GxpTex]>,
        vertex: bool,
        slot: usize,
        target: &RttTarget,
        samples: u32,
        kind: ColourKind,
        cube_sampler: bool,
        drawn: &DrawnRects,
        reader: &GxmDraw,
    ) -> (bool, Option<ColourConvertSpec>) {
        #[cfg(test)]
        WINS_PROBES.with(|probes| probes.set(probes.get() + 1));
        let texture = &bound_textures[slot].tex;
        let key = (
            Arc::as_ptr(bound_textures) as *const GxpTex as usize,
            vertex,
            slot,
            target.data_addr,
            target.width,
            target.height,
            target.stride_px,
            target.format,
            target.gamma,
            samples,
            kind as u8,
            cube_sampler,
        );
        let spec = match self.specs.get(&key) {
            Some(spec) => *spec,
            None => {
                let spec = self_window_spec(texture, target, samples, kind, cube_sampler);
                self.pins.push(bound_textures.clone());
                self.specs.insert(key, spec);
                spec
            }
        };
        let Some(held) = spec else {
            return (false, None);
        };
        (spec_wins(held, texture, target, drawn, reader), spec)
    }
}

/// Plan one self-window binding: the attachment
/// window converted through the colour-conversion
/// shader into its own image, deduped by spelling
/// and source - a start image is converted once
/// before the pass and never overwritten by a live
/// refill a later reader needs.
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_self_window(
    host: &mut impl TexturePlanHost,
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
    let linear =
        texture_filter_linear(texture, 1) && linear_filter_supported(device, sample_format);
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
    let dedup_key = SelfWindowDedupKey {
        width: texture.width,
        height: texture.height,
        format: sample_format.as_raw(),
        spec,
        gamma: texture.gamma,
        source,
    };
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
    if !host.convert_support().shader || (float && !host.convert_support().float_shader) {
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
    let convert = host.colour_convert(device, spec)?;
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

/// Whether any rasterising draw binds the target's own
/// surface in a spelling the self window takes: the
/// judgement scene sequencing gates on, spelled here
/// with the conversion spelling it reads.
pub(crate) fn self_window_reader(
    scene: &RenderScene,
    target: &RttTarget,
    samples: u32,
    colour: ColourKind,
) -> bool {
    scene
        .draws
        .iter()
        .filter(|draw| draw_rasterises_in(draw, target.width, target.height))
        .any(|draw| {
            draw.gxp.as_ref().is_some_and(|gxp| {
                gxp.textures
                    .iter()
                    .chain(gxp.vertex_textures.iter())
                    .any(|bound| {
                        own_surface_sample_refused(
                            &bound.tex,
                            target.data_addr,
                            target_bytes(target),
                        ) && self_window_spec(&bound.tex, target, samples, colour, false).is_some()
                    })
            })
        })
}
