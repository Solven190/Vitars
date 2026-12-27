//! Scene planning: the planned draw, colour start and
//! pass intent one scene plans whole before any Vulkan
//! object for it exists. Recorded split of `scene.rs`
//! (the restructure's planned-types slice,
//! `docs/vulkan-restructure.md`, gate 3); the old
//! renderer calls everything here through its imports,
//! so planning decisions, refusal names and counts, log
//! spellings and bind order are exactly what they were
//! before the move, spelled once in the target tree.
//! The planned scene itself stands in
//! `scene_plan_scene`, the surface spellings it names
//! in `scene_plan_surface`, the planned textures in
//! `scene_plan_texture`, and the spares planning
//! recycles in `scene_plan_spares`. Sequencing a scene
//! whole stands in `scene_plan_sequence`, driving the
//! renderer state through the host seam in
//! `scene_plan_host`; the sub-plans it calls stay in
//! the old tree with that state until they move.

use std::sync::Arc;

use ash::vk;

use super::descriptor_plan::{Binding, TextureBind};
use super::draw::StencilRefs;
use super::scene_plan_surface::{ByteCopy, ColourConvertSpec, ColourRef, GuestDecodeSpec};
use super::scene_plan_texture::scratch_fill_bytes;
use super::translate::ColourKind;

/// One sampled image a planned draw binds in set
/// 2, defined in `crate::vulkan::descriptor_plan`
/// (the restructure's tenth slice) and spelled
/// here under its planned-draw name unchanged.
pub(crate) type PlannedTextureBind = TextureBind;

/// One draw, planned whole before any Vulkan object for the scene
/// exists: pipeline, arena offsets, descriptor contents, viewport,
/// scissor and stencil references.
pub(crate) struct PlannedDraw {
    pub(crate) pipeline: usize,
    /// The resident geometry buffers, where the blob went
    /// resident: `None` binds the scene arena at the offset
    /// beside it, a resident buffer binds at offset zero.
    pub(crate) vertex_buffer: Option<vk::Buffer>,
    pub(crate) vertex_offset: u64,
    /// The repacked row stride the pipeline binds, so
    /// recording can spell the vertex offset as a bound
    /// remainder plus a `vertexOffset` whole rows in.
    pub(crate) packed_stride: u32,
    pub(crate) index_buffer: Option<vk::Buffer>,
    pub(crate) index_offset: u64,
    pub(crate) index_count: u32,
    pub(crate) index_type: vk::IndexType,
    /// Buffer bindings: SA and depth uniforms, memory
    /// windows uniform or storage as the linked module
    /// declared them.
    pub(crate) uniforms: Vec<Binding>,
    /// Sampled images in set 2.
    pub(crate) textures: Vec<PlannedTextureBind>,
    pub(crate) viewport: vk::Viewport,
    pub(crate) scissor: vk::Rect2D,
    pub(crate) stencil_refs: StencilRefs,
    /// Arena offset of this draw's depth block, patched with the clip
    /// verdict once every draw has planned (see `plan_scene`).
    pub(crate) depth_block_offset: u64,
    pub(crate) pair_key: u64,
    pub(crate) viewport_enabled: bool,
    /// The draw reads the destination colour: execution
    /// copies the attachment before it and binds the copy.
    pub(crate) needs_dest: bool,
    /// Live self-window textures to refill from the
    /// attachment in a cut before this draw.
    pub(crate) self_refills: Vec<usize>,
}

/// What a scene's colour target starts from: a clear, the
/// exact image an earlier pass or frame left in that target
/// copied in on the GPU - an F11F11F10 seed forcing its
/// unstored alpha lane on the GPU as it lands - or its
/// materialised bytes where only those are held. Depth
/// and stencil have their own start: a clear,
/// or the retained surface a FORCE_LOAD scene names (see
/// `DepthIntent`).
pub(crate) enum ColourStart {
    Clear([f32; 4]),
    LoadGpu(ColourRef),
    LoadCpu(Arc<[u8]>),
    /// The standing overlay composed on the GPU into
    /// the attachment itself, where the CPU seed would
    /// materialise its surfaces, reconstruct its bytes
    /// and upload them: the same seed, spelled where
    /// the surfaces already rest.
    LoadSeed(SeedPlan),
}

/// One GPU overlap seed, judged whole at chain start:
/// standing surfaces copied or encoded in pass
/// order into the scratch byte space and decoded per
/// texel under the target's own descriptor, or the one
/// surface the descriptor names converted through the
/// shader that replays its guest encode and the
/// descriptor's decode. Either writes the attachment
/// the load pass then reads, byte-identical to the CPU
/// seed's upload.
pub(crate) enum SeedPlan {
    Decode {
        copies: Vec<ByteCopy>,
        row_bytes: u32,
        offset: u64,
        texel_bytes: u32,
        spec: GuestDecodeSpec,
    },
    Convert {
        spec: ColourConvertSpec,
        source: ColourRef,
    },
}

impl SeedPlan {
    /// Scratch bytes the decode copies stage through,
    /// as [`ColourSamplePlan::scratch_bytes`] spells
    /// them; a conversion stages none.
    pub(crate) fn scratch_bytes(&self, width: u32, height: u32) -> u64 {
        match self {
            Self::Convert { .. } => 0,
            Self::Decode {
                copies,
                row_bytes,
                offset,
                texel_bytes,
                ..
            } => {
                let descriptor = *offset
                    + u64::from(height.saturating_sub(1)) * u64::from(*row_bytes)
                    + u64::from(width) * u64::from(*texel_bytes)
                    + 3;
                scratch_fill_bytes(
                    copies
                        .iter()
                        .map(|copy| {
                            copy.shift
                                + u64::from(copy.rows)
                                    * u64::from(copy.pitch_px)
                                    * u64::from(copy.guest_bpp)
                        })
                        .max()
                        .unwrap_or(0)
                        .max(descriptor),
                )
            }
        }
    }
}

impl ColourStart {
    pub(crate) fn loads(&self) -> bool {
        !matches!(self, Self::Clear(_))
    }

    /// A multisampled GPU load whose retained image may
    /// bind directly as the seed texture, deleting the
    /// copy into a separate seed image.
    pub(crate) fn seed_direct(&self, samples: u32) -> bool {
        samples > 1 && matches!(self, Self::LoadGpu(colour) if colour.sampleable)
    }
}

/// What one chain pass asks of colour retention and CPU
/// readback, judged from the whole chain before it draws.
#[derive(Clone, Copy)]
pub(crate) struct PassIntent {
    pub(crate) retain_depth_sample: bool,
    pub(crate) readback: bool,
    pub(crate) retain_colour: bool,
    /// Render a single-sample GPU load in place in the
    /// retained image instead of seeding a fresh attachment
    /// with a whole-surface copy. The chain sets this only
    /// where ownership can transfer when the pass registers
    /// at submission.
    pub(crate) adopt_colour: bool,
    /// Internal resolution scale asked for this pass: 2 on
    /// the chain's final pass where Settings named it, else
    /// 1. Planning judges the shape and may keep the pass
    /// native; see `PlannedScene::scale`.
    pub(crate) scale: u32,
}

/// What one depth block's final bytes are a function
/// of: its 28 words, and the pair and viewport verdict
/// the clip patch rewrites the sign from. Identical
/// words under a different pair place apart, because
/// the patch may rewrite one sign and not the other.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct DepthBlockKey {
    pub(crate) words: [u32; 28],
    pub(crate) pair_key: u64,
    pub(crate) viewport_enabled: bool,
}

// Depth-block dedup probes a plan spent, for the
// probe tests: a draw probing the scene's depth-block
// map, however its offset was held.
#[cfg(test)]
thread_local! {
    static DEPTH_PROBES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn depth_probe_count() -> usize {
    DEPTH_PROBES.with(|probes| probes.get())
}

#[cfg(test)]
pub(crate) fn reset_depth_probes() {
    DEPTH_PROBES.with(|probes| probes.set(0));
}

#[cfg(test)]
pub(crate) fn note_depth_probe() {
    DEPTH_PROBES.with(|probes| probes.set(probes.get() + 1));
}

// Sampler-cache index probes a plan spent, for the
// probe tests: a bound texture probing the sampler
// index, however its sampler was held.
#[cfg(test)]
thread_local! {
    static SAMPLER_PROBES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn sampler_probe_count() -> usize {
    SAMPLER_PROBES.with(|probes| probes.get())
}

#[cfg(test)]
pub(crate) fn reset_sampler_probes() {
    SAMPLER_PROBES.with(|probes| probes.set(0));
}

#[cfg(test)]
pub(crate) fn note_sampler_probe() {
    SAMPLER_PROBES.with(|probes| probes.set(probes.get() + 1));
}

// SA-bank dedup probes a plan spent, for the probe
// tests: a stage's bank probing the scene's SA map,
// however its offset was held.
#[cfg(test)]
thread_local! {
    static SA_PROBES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn sa_probe_count() -> usize {
    SA_PROBES.with(|probes| probes.get())
}

#[cfg(test)]
pub(crate) fn reset_sa_probes() {
    SA_PROBES.with(|probes| probes.set(0));
}

#[cfg(test)]
pub(crate) fn note_sa_probe() {
    SA_PROBES.with(|probes| probes.set(probes.get() + 1));
}

// Window-block dedup probes a plan spent, for the
// probe tests: a stage's windows probing the scene's
// window-block map, however its offset was held.
#[cfg(test)]
thread_local! {
    static WINDOW_PROBES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn window_probe_count() -> usize {
    WINDOW_PROBES.with(|probes| probes.get())
}

#[cfg(test)]
pub(crate) fn reset_window_probes() {
    WINDOW_PROBES.with(|probes| probes.set(0));
}

#[cfg(test)]
pub(crate) fn note_window_probe() {
    WINDOW_PROBES.with(|probes| probes.set(probes.get() + 1));
}

/// One GPU window fill planned whole: the standing
/// surface it reads, resting in transfer-source layout,
/// and where its texels land in the scene arena.
#[derive(Clone, Copy)]
pub(crate) struct PlannedWindowFill {
    pub(crate) source: ColourRef,
    pub(crate) x: u32,
    pub(crate) y: u32,
    pub(crate) width: u32,
    pub(crate) rows: u32,
    pub(crate) dst: u64,
    pub(crate) row_pitch_px: u32,
    pub(crate) texel_bytes: u32,
}

/// One image-to-arena copy of a GPU window fill: whole
/// texels of a standing surface's tight rows landing at
/// `dst` bytes into the window, rows `row_pitch_px`
/// texels apart in the window as the guest pitch spells
/// them. `texel_bytes` is the guest and attachment texel
/// width alike - the identity layout is the whole point.
#[derive(Clone, Copy)]
pub(crate) struct WindowFillCopy {
    pub(crate) source: ColourRef,
    pub(crate) x: u32,
    pub(crate) y: u32,
    pub(crate) width: u32,
    pub(crate) rows: u32,
    pub(crate) dst: u64,
    pub(crate) row_pitch_px: u32,
    pub(crate) texel_bytes: u32,
}

/// A captured window an earlier surface fills on the GPU,
/// keyed by the captured allocation itself: planning
/// translates the copies into each packed block naming
/// that allocation, so a deduped block fills once and a
/// second spelling of the same window fills its own.
pub(crate) struct WindowFill {
    pub(crate) captured: Arc<[u8]>,
    pub(crate) addr: u32,
    pub(crate) copies: Vec<WindowFillCopy>,
}

pub(crate) type WindowFills = Vec<WindowFill>;

/// The three per-draw plan families timed inside
/// `plan_draw`; everything else plan does is the rest.
#[derive(Clone, Copy, Default)]
pub(crate) struct PlanSplit {
    pub(crate) pipeline: std::time::Duration,
    pub(crate) geometry: std::time::Duration,
    pub(crate) texture: std::time::Duration,
}

/// The four submit families timed inside `submit_scene`:
/// descriptor set planning, descriptor allocation and
/// update with their info and write lists, the mapped
/// upload copies (arena, texture staging and seed), and
/// command recording. Everything else submit does is the
/// rest.
#[derive(Clone, Copy, Default)]
pub(crate) struct SubmitSplit {
    pub(crate) set_plan: std::time::Duration,
    pub(crate) alloc_update: std::time::Duration,
    pub(crate) arena_write: std::time::Duration,
    pub(crate) record: std::time::Duration,
}

/// The offscreen render passes for one depth format and sample
/// count, by colour load, depth load and depth store: colour
/// clears for a new target image and loads for a pass composing
/// onto an earlier one, depth-stencil clears or loads the
/// retained surface a FORCE_LOAD names, and stores only when a
/// FORCE_STORE copy follows, so a pass that discards its depth
/// never pays the tile writeback a store forces. All eight are
/// compatible render passes - same attachments and subpass,
/// differing only in load and store operations and initial
/// layouts, which compatibility ignores - so one pipeline cache
/// serves them all, planned against the clear variant. A
/// multisampled set carries a third attachment the colour
/// resolves into; its sample count makes it incompatible with
/// the single-sample set, so pipelines name their count and
/// each set is kept beside the others. Each pass is created on
/// first use.
pub(crate) struct RenderPasses {
    pub(crate) depth_format: vk::Format,
    pub(crate) colour: ColourKind,
    pub(crate) samples: u32,
    /// The set's passes carry the depth-stencil
    /// attachment alone; `colour` is then a dummy
    /// spelling no attachment names.
    pub(crate) depth_only: bool,
    /// The set's passes carry no depth attachment.
    pub(crate) depthless: bool,
    pub(crate) passes: [[[[[[Option<vk::RenderPass>; 2]; 2]; 2]; 2]; 2]; 2],
}

impl RenderPasses {
    pub(crate) fn destroy(&self, device: &ash::Device) {
        // SAFETY: the owner idled the device first, and every pass
        // was created on it by `render_pass`.
        unsafe {
            for pass in self
                .passes
                .iter()
                .flatten()
                .flatten()
                .flatten()
                .flatten()
                .flatten()
                .flatten()
            {
                device.destroy_render_pass(*pass, None);
            }
        }
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    fn colour_ref(sampleable: bool) -> ColourRef {
        ColourRef {
            image: vk::Image::null(),
            view: vk::ImageView::null(),
            present_view: vk::ImageView::null(),
            sample_views: [vk::ImageView::null(); 2],
            width: 4,
            height: 4,
            kind: ColourKind::Unorm8,
            guest_format: 0,
            sampleable,
        }
    }

    /// Only a clear does not load, and only a
    /// multisampled sampleable GPU load seeds direct:
    /// a single-sample or unsampleable load still
    /// copies through its seed image.
    #[test]
    fn colour_start_loads_and_seed_direct_arms() {
        assert!(!ColourStart::Clear([0.0; 4]).loads());
        assert!(ColourStart::LoadCpu(Arc::from([0u8; 4])).loads());
        assert!(ColourStart::LoadGpu(colour_ref(true)).loads());
        assert!(ColourStart::LoadGpu(colour_ref(true)).seed_direct(2));
        assert!(!ColourStart::LoadGpu(colour_ref(true)).seed_direct(1));
        assert!(!ColourStart::LoadGpu(colour_ref(false)).seed_direct(4));
        assert!(!ColourStart::Clear([0.0; 4]).seed_direct(4));
    }

    /// A conversion seed stages no scratch; a decode
    /// seed stages the larger of its copies' pitched
    /// rows and the descriptor space, word-rounded.
    #[test]
    fn seed_plan_scratch_bytes_arms() {
        let convert = SeedPlan::Convert {
            spec: ColourConvertSpec {
                surface_base: 0,
                colour_selector: 0,
                descriptor_base: 0,
                descriptor_selector: 0,
                float_source: false,
                src_offset: (0, 0),
                byte_map: [0; 4],
                float_output: false,
            },
            source: colour_ref(true),
        };
        assert_eq!(convert.scratch_bytes(64, 64), 0);
        let decode = SeedPlan::Decode {
            copies: vec![ByteCopy {
                source: colour_ref(true),
                guest_bpp: 4,
                pitch_px: 16,
                rows: 2,
                shift: 8,
                encode: None,
            }],
            row_bytes: 32,
            offset: 0,
            texel_bytes: 4,
            spec: GuestDecodeSpec {
                base_format: 0,
                selector: 0,
                float_texels: false,
                byte_texels: false,
                raw_texels: false,
            },
        };
        // Descriptor: 3 rows past the first at 32,
        // 8 texels at 4, plus 3 = 131, past the copy's
        // 8 + 2*16*4 = 136; the copy wins, rounded.
        assert_eq!(decode.scratch_bytes(8, 4), 136);
        // A taller descriptor outgrows the copy.
        assert_eq!(decode.scratch_bytes(8, 8), 260);
    }
}
