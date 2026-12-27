//! The refounded Vulkan renderer, written from zero.
//!
//! Restarted 2026-12-27 after the move-based restructure was
//! rejected: relocating the old scene modules beside the old
//! renderer kept every duplicated ladder and grew the tree to
//! 351 files, which is organisation, not refoundation. This
//! module is the replacement, built under the rules in
//! `docs/vulkan-restructure.md`:
//!
//! - no old renderer body is moved or copied here. Behaviour
//!   is re-derived from GXM semantics, the refusal contract
//!   and the oracle tests that pin current progress;
//! - Vita3K is the reference for organisation, shape and
//!   performance only: division by lifetime, caches keyed by
//!   identity, eligibility judged once, no per-draw
//!   allocation. It is GPL and Vitars is MIT, so no code,
//!   tables or assets come from it;
//! - the entry path today, stated correctly: direct Vulkan
//!   is the Android default, wgpu is the first fallback tier
//!   and the software path serves refused chains. The proven
//!   direct-Vulkan renderer stays that default, and wgpu
//!   stays fallback, until dual-run pixel and refusal
//!   comparison on lavapipe, speed measurement old against
//!   new, and phone proof on the Samsung A15 all pass. The
//!   swap that deletes the old tree (the `vulkan/` and `gxm`
//!   shell tree, the largest deletion at the swap, after its
//!   tests are re-homed) is one commit, after those gates;
//! - every file here owns one lifetime and stays inside the
//!   size budget the design document sets. A file that wants
//!   to grow past it is split by responsibility, never by
//!   ladder step, and the file count is reported, not hidden.
//!
//! Landed so far: `core` (ownership spine: device generation
//! and chain phase as a state machine, replacing the pending
//! boolean), `frame_ring` (slots in flight, fence-gated
//! rewind, generation-carrying handles, abandon), `device`
//! (candidate, queue and feature-gate judgement as pure
//! decisions), `surface_index` (retained surfaces by guest
//! address range, overflow-bounded), `surface_cache` and
//! `texture_cache` (identity proof, cap, ageing and miss
//! accounting), `pipeline_key` (identity as a hash of the
//! full baked state), `eligibility` (whole-scene judgement
//! once, facts carrying their log detail, late facts named),
//! `scene` (prerender/render command pair lifecycle, proven
//! against a real device in its test) and `draw` (per-draw
//! binding judgement against bound state, pooled descriptor
//! sets, zero per-draw allocation counted by the frame ring),
//! `transform` (orientation and viewport judgement whole:
//! guest viewport rectangle, region-clip scissor, clip
//! correction and presentation orientation decided once,
//! wired into the scene context and the draw bind plan),
//! `shader` (SPIR-V rules as named constants, the binding
//! layout, clip fixup judgement with the clip-w sign and
//! depth-clamp arms, and the module-words cache keyed by
//! program hash with the source proved on a hit),
//! `vertex` (native format fetch judged against the
//! repack's conversion, the packed row, whole-primitive
//! index judgement with the zero-vertex clamp, and the
//! geometry ring placement judged whole), `texture`
//! (descriptor judgement in the proven order, the seam
//! and gamma format table with the RG32F half respelling,
//! sampler spelling downgraded only by what cannot
//! filter, mip and gamma verdicts reading the guest
//! declaration, and upload staging pieces and copies
//! judged whole against the ring), `state` (depth,
//! stencil and blend translation as tables, the cull,
//! stencil-attachment and blend judgement order,
//! two-sided stencil with dynamic references, dual-source
//! and recovered destination blend winning over the guest
//! equations, the single-channel alpha respelling, depth
//! clamp spelled once with the shader arm, the canonical
//! state creation reads, and the depth format, load and
//! store verdicts with their attachment operations),
//! `retained` (colour identity and start, the depth
//! FORCE_LOAD / FORCE_STORE resolution, chain readback
//! and retain verdicts, the overlay and mixed sampled
//! judgements, self-window and direct binding, the
//! destination-input case and the materialisation
//! escape), `msaa` (the sample count judgement with the setting
//! and the raw grid's guest count kept, the stored
//! grid expand and contract with their refusals, the
//! framebuffer and resolve verdicts, and the depth
//! MSAA writeback shape with its per-sample expansion
//! planes and guest encoding), `uniforms` (the SA bank
//! binding judgement with its range refusal, the bank
//! dedup by captured allocation and range, the uniform
//! upload ring placement, and the shared uniform sets
//! with their dynamic offsets, tail pad and fallback
//! judged whole), `pipeline` (canonical identity as
//! creation reads it, the creation spelling whole with
//! its refusals in creation order, the cache soft and
//! hard caps with coldest-quarter eviction only where
//! no chain flies, layout sharing by shape, and the
//! driver pipeline cache persistence judgement: header
//! naming this device, retry empty then null, saves
//! earned by count or wait), `input` (the destination
//! input-attachment gate judged in seam order, the
//! pass spelling whole: general layout both
//! references, the self-dependency and the reader
//! barrier, and the SPIR-V rewrite that redeclares
//! the destination as a subpass input and turns its
//! fetches into reads at the fragment's coordinate,
//! refusing an unrecognised module whole), `clip`
//! (the clip-w measurement feed: a pair interpreted
//! over its own mesh against the inputs the module
//! is given, the pass verdict taken over perspective
//! draws, evidence cached by pair and settled by
//! target with a retry backoff, and the sign and
//! depth fit patched into each draw's clip factors
//! and block words), and
//! `dual_run` (the
//! gate-4 comparison harness: refusal
//! name and count scene by scene over extracted facts,
//! precedence differences and extraction-undecided shapes
//! reported by shape apart from agreements, exact pixel
//! comparison; the verdict matrix covers sixteen families
//! alone and in every feasible pair, beside clear/triangle
//! pixels, and `dual_run::REMAINING` names what cannot be
//! compared until recording wires to guest scenes), and
//! `swap_gate` (the swap audit with each gate's counts:
//! verdict and pixel dual-run, guest submission, present,
//! chain finish and readback partial, graveyard, guest
//! speed, phone proof and wgpu deletion blocked on
//! wiring or proof that does not exist yet; and the
//! shadow judge, the dual-run verdict tally over
//! extracted facts), `recorder` (the first
//! ash-owning file: device chosen by `device` judgement,
//! prerender and render command pools, governed clear,
//! solid triangle and textured quad plans recorded under
//! the `scene` lifecycle, fence submission and exact
//! readback, pixel-exact against the proven renderer on
//! lavapipe, reachable only behind the knob), and
//! `guest` (one eligible guest scene shape planned whole
//! through the governed shader, vertex, texture, state,
//! transform, clip and uniform plans and recorded end to
//! end over the recorder under a frame slot over colour,
//! depth-stencil and multisample attachments, retained
//! colour composing and depth handing off between scenes,
//! the raw sample grid seeding and expanding per
//! sample, and destination reads in place as the colour
//! attachment's own input attachment where the gate
//! allows and by the copy split where it denies, beside
//! the dual-source and recovered-blend lowerings, guest
//! SPIR-V pipelines cached, whole-scene
//! refusal by name outside the shape, whole chains in
//! submission order composing, sampling an earlier
//! target exact, handing depth off, skipping exact
//! empty passes and refusing strict whole, depth and
//! stencil planes a pass owes queueing their copies in
//! that pass and harvesting at the chain finish in
//! guest encoding, pixel-exact on lavapipe), and
//! `present` (swapchain terms, scaling,
//! orientation, filter words, retained picture identity
//! and acquire and present outcomes judged whole as plain
//! values; the recorder records the scaled filtered quad
//! and the clear through a colour-only pass and owns the
//! Android surface and swapchain on its own device and
//! queue behind the knob, pixel-exact against the proven
//! colour-only present on lavapipe, the guest final GPU
//! image presenting in place at its recorded generation
//! with no CPU roundtrip or upload), and `chain_finish`
//! (the deferral gate judged whole in precedence order,
//! the pending chain holding a deferrable final pass
//! across the guest frame, its predicted image presenting
//! queued behind it and the finish draining the fence,
//! harvesting named colour and depth readbacks and
//! flushing the graveyard at the next head, one
//! unfinished chain at a time), and `guest_depth` (the
//! chain's depth writeback plans judged whole before
//! any pass records, superseded plans dropped, a forced
//! count held back by name).
//! The shipped default is still the proven direct-Vulkan
//! renderer, and this module changes nothing a phone can
//! see without the knob: behind the exact
//! `VITARS_RENDERER=refounded` value alone the Android
//! frame loop wires the guest recorder and its present
//! cycle, holding a deferrable chain across the guest
//! frame, wgpu its fallback, until the gates above say
//! otherwise.

pub mod chain_finish;
pub mod clip;
pub mod core;
pub mod device;
pub mod draw;
pub mod dual_run;
pub mod eligibility;
pub mod facts;
pub mod frame_ring;
pub mod guest;
pub mod guest_depth;
pub mod guest_window;
pub mod input;
pub mod msaa;
pub mod pipeline;
pub mod pipeline_key;
pub mod present;
pub mod recorder;
pub mod retained;
pub mod scene;
pub mod shader;
pub mod state;
pub mod surface_cache;
pub mod surface_index;
pub mod swap_gate;
pub mod texture;
pub mod texture_cache;
pub mod transform;
pub mod uniforms;
pub mod vertex;

/// Which renderer a run selects. The proven direct-Vulkan
/// renderer is the Android default until the swap gate; the
/// refounded one is opt-in for dual-run comparison and is
/// never selected silently.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RendererChoice {
    Proven,
    Refounded,
}

/// Judge a `VITARS_RENDERER` value. Only the exact opt-in
/// selects the refounded renderer; anything else, including
/// absence and typos, keeps the proven default.
pub fn select_renderer(value: Option<&str>) -> RendererChoice {
    match value {
        Some("refounded") => RendererChoice::Refounded,
        _ => RendererChoice::Proven,
    }
}

/// The foundation state one renderer instance owns: the
/// ownership spine, the decided device, the frame ring, the
/// surface and texture caches, the eligibility ledger and
/// the recording state (scene lifecycle and per-draw binding
/// judgement). Nothing outside this struct owns Vulkan
/// objects in the finished renderer.
#[derive(Debug, Default)]
pub struct Foundation {
    pub core: core::Core,
    pub device: Option<device::DeviceDecision>,
    pub frames: frame_ring::FrameRing,
    pub surfaces: surface_cache::SurfaceCache,
    pub textures: texture_cache::TextureCache,
    pub eligibility: eligibility::EligibilityLedger,
    pub scene: scene::SceneRecorder,
    pub draw: draw::DrawRecorder,
    pub shaders: shader::ModuleCache,
    /// The geometry upload ring placements judge against.
    pub geometry: vertex::GeometryRing,
    /// The texture staging ring uploads judge against.
    pub staging: texture::StagingRing,
    /// The uniform upload ring SA banks place in.
    pub uniforms: uniforms::UniformRing,
    /// The orientation the live presentation declares;
    /// identity until a swapchain judges otherwise.
    pub orientation: transform::Orientation,
    /// The clip-w measurement feed and its caches.
    pub clip: clip::ClipFeed,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_exact_opt_in_selects_the_refounded_renderer() {
        assert_eq!(select_renderer(None), RendererChoice::Proven);
        assert_eq!(select_renderer(Some("")), RendererChoice::Proven);
        assert_eq!(select_renderer(Some("new")), RendererChoice::Proven);
        assert_eq!(select_renderer(Some("Refounded")), RendererChoice::Proven);
        assert_eq!(
            select_renderer(Some("refounded")),
            RendererChoice::Refounded
        );
    }

    #[test]
    fn the_foundation_starts_empty_and_proven_by_default() {
        let foundation = Foundation::default();
        assert_eq!(foundation.core.phase(), core::ChainPhase::Idle);
        assert!(foundation.device.is_none());
        assert_eq!(foundation.frames.in_flight(), 0);
        assert_eq!(foundation.frames.held(), 0);
        assert!(foundation.surfaces.is_empty());
        assert!(foundation.textures.is_empty());
        assert_eq!(foundation.eligibility.judged(), 0);
        assert_eq!(foundation.scene.phase(), scene::ScenePhase::Idle);
        assert_eq!(foundation.draw.draws(), 0);
        assert!(foundation.shaders.is_empty());
        assert_eq!(foundation.geometry.head(), 0);
        assert_eq!(foundation.staging.head(), 0);
        assert_eq!(foundation.uniforms.head(), 0);
        assert_eq!(foundation.orientation, transform::Orientation::Identity);
        assert_eq!(foundation.clip.mode(), shader::ClipWMode::Auto);
        assert_eq!(
            foundation.draw.pool().capacity(draw::SetRole::Draw),
            draw::DRAW_SETS_PER_SLOT
        );
    }
}
