//! Chain finish and deferral, written from zero for
//! the refounded renderer (`docs/vulkan-restructure.md`,
//! restart 2026-12-27): a submitted guest chain held
//! across the guest's next frame, its predicted final
//! image presenting queued behind it on the same
//! queue, and its finish - fence drain, readback
//! harvest, graveyard flush - owed at the next head
//! instead of stalling the present that submitted it.
//!
//! The shape, stated exactly. Every pass records into
//! its own command pair beside its siblings and
//! commits its retained surfaces at record with
//! retirements in the graveyard, so each pass plans
//! against the retained store the pass before it left
//! standing, and the whole chain submits once behind
//! one fence under one frame slot. Where the gate
//! allows, that submission stands without waiting and
//! hands back a [`GuestPendingChain`] carrying the
//! flight, the targets named so far and the predicted
//! final image at its committed generation. The
//! caller presents that image in place, lets the
//! guest build its next frame over the GPU work, and
//! finishes the chain at the next head: the fence
//! should already signal, the small colour readbacks
//! the chain named land then, one frame late under
//! the caller's fingerprint guard, and nothing the
//! submission named dies before that drain. One
//! unfinished chain at a time: a second submission,
//! a scene, an invalidation or a CPU picture present
//! while one stands held refuses by name, because
//! each would overwrite, retire or rewrite what the
//! held submission and its present still name. A
//! chain the gate refuses finishes synchronously at
//! submission, exactly as before the hold existed,
//! and its pending value carries the finished targets
//! and the refusal family that kept it synchronous.
//!
//! The gate, judged whole before the final pass
//! records: the final image presents directly (a raw
//! grid, a small final a writeback names and every
//! other readback picture cross by bytes at the
//! fence, so holding them would stall the present on
//! the harvest anyway), and the commit cannot clear
//! the retained store past its cap under the final
//! image being presented. A colour or depth readback
//! does not refuse the hold: each copy queues in the
//! pass that painted it (`guest_depth` plans the
//! depth planes whole before the chain records), so
//! the bytes harvest at the deferred finish with no
//! extra submission or fence. This serves the
//! refounded Android default; Vulkan stays fallback
//! and Dynarmic is untouched.

use super::frame_ring::SlotId;
use super::guest::{GuestChainTarget, GuestFinalImage};
use super::recorder::GuestFlight;
use super::retained::ColourKey;
use super::state::ColourKind;

/// Why a submitted chain may not be held across the
/// guest's next frame: the gate's verdict, counted in
/// the recorder summary by family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeferRefusal {
    /// The final image does not present directly, so
    /// the picture crosses by readback at the fence.
    NotPresentable,
    /// The commit could clear the retained store past
    /// its cap and evict the final image presenting.
    CommitCap,
}

impl DeferRefusal {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::NotPresentable => "final not presentable",
            Self::CommitCap => "commit could evict past the retained cap",
        }
    }

    /// The family's slot in the summary counts, in
    /// judgement precedence order.
    pub fn index(self) -> usize {
        match self {
            Self::NotPresentable => 0,
            Self::CommitCap => 1,
        }
    }
}

/// The deferral gate, judged whole before the final
/// pass records, in precedence order: presentable
/// first, then the cap. A depth writeback owed does
/// not refuse: its copy queues in its own pass and
/// harvests at the finish. The cap check is
/// conservative: retained bytes plus every record the
/// chain's commit makes must stay under the cap, so
/// no record can clear the store wholesale under the
/// final image, whatever replaced entries freed.
pub fn judge_deferral(
    presentable: bool,
    predicted: bool,
    retained_bytes: u64,
    record_bytes: u64,
    cap_bytes: u64,
) -> Option<DeferRefusal> {
    if !presentable || !predicted {
        Some(DeferRefusal::NotPresentable)
    } else if retained_bytes.saturating_add(record_bytes) > cap_bytes {
        Some(DeferRefusal::CommitCap)
    } else {
        None
    }
}

/// The slim scene identity a submitted chain carries
/// to its finish: invalidation on a failed drain
/// names these ranges, and nothing at the finish
/// needs a draw. The scenes themselves are not
/// cloned; their geometry bytes would copy whole
/// every frame.
#[derive(Clone, Copy, Debug)]
pub(super) struct ChainSceneMeta {
    pub(super) colour: Option<(u32, u64)>,
    pub(super) depth: [(u32, u64); 3],
}

/// One guest chain submitted whole and not yet
/// finished. Where the gate allowed the hold, the
/// final pass's flight stands submitted, its
/// predicted final image presents queued behind it,
/// and the finish is owed before another chain
/// submits; where the gate refused, the chain
/// already finished synchronously at submission and
/// the finish hands its targets back at once.
/// Dropping a held chain unfinished strands the
/// command pair and the frame slot, so the finish
/// is owed on every path.
pub struct GuestPendingChain {
    pub(super) targets: Vec<GuestChainTarget>,
    pub(super) flight: Option<GuestFlight>,
    pub(super) refusal: Option<DeferRefusal>,
    pub(super) predicted: Option<GuestFinalImage>,
    /// The target entry the guest flipped to the
    /// display, where it named one a pass wrote; the
    /// last colour entry otherwise. Trailing passes
    /// after it record whole and present nothing.
    pub(super) presented_target: usize,
    pub(super) metas: Vec<ChainSceneMeta>,
    pub(super) slot: Option<SlotId>,
    pub(super) fence_generation: Option<u64>,
    pub(super) draws: u64,
    pub(super) readback_owed: bool,
    /// Each pass named a depth writeback whose copy
    /// queued in the chain's one submission, in guest
    /// order: harvested and counted at the finish, held
    /// back whole where the device spelled no exact
    /// copy.
    pub(super) depth_named: Vec<bool>,
    /// The target entry each recording pass harvests
    /// into, in guest order: a colour pass its own
    /// entry, a depth-only pass the presented entry
    /// its writeback rides.
    pub(super) target_at: Vec<usize>,
    pub(super) submitted: std::time::Instant,
    pub(super) record_elapsed: std::time::Duration,
    /// The sampled surface diagnostic, on every thirtieth
    /// chain under its knob: logged and cleared at the
    /// finish, before the targets hand back.
    pub(super) surface_diag: Option<SurfaceDiag>,
}

/// Chains between sampled surface diagnostics, as the
/// proven chain samples them.
pub(super) const SURFACE_STATS_EVERY: u64 = 30;
/// Texels sampled per surface at most: a strided subset,
/// so the scan is bounded whatever the extent.
const MAX_SAMPLED_TEXELS: u64 = 32_768;
/// Surfaces logged per sampled chain.
const MAX_LOGGED_SCENES: usize = 16;

/// What one sampled chain carries to its finish: the
/// readbacks the chain would have made without the
/// diagnostic, per target entry, so its forced bytes can
/// clear whole, and the non-final scenes' draw lines,
/// captured at submission while the scenes are in hand.
#[derive(Clone, Debug)]
pub(super) struct SurfaceDiag {
    pub(super) chain: u64,
    pub(super) named: Vec<bool>,
    pub(super) draw_lines: Vec<String>,
    /// One substitution verdict line a planned scene,
    /// captured at submission in the proven spelling.
    pub(super) verdict_lines: Vec<String>,
    /// The dummy-bind total standing before the chain
    /// planned, and at its finish: their difference is
    /// the chain's own dummy binds.
    pub(super) dummy_start: u64,
    pub(super) dummy_end: u64,
    /// Each target entry's stored-grid bytes where the
    /// diagnostic read a raw intermediate's grid whole,
    /// empty elsewhere; logged and dropped, never
    /// handed back.
    pub(super) grid_bytes: Vec<Vec<u8>>,
}

/// One surface's sampled channel statistics: how many
/// sampled texels carry any colour - the black test -
/// beside each channel's min, max and mean, and the
/// non-finite lanes a float surface poisoned.
#[derive(Debug, PartialEq)]
pub(super) struct SurfaceStats {
    pub(super) texels: u64,
    pub(super) sampled: u64,
    pub(super) nonzero_rgb: u64,
    pub(super) nonzero_alpha: u64,
    pub(super) min: [f64; 4],
    pub(super) max: [f64; 4],
    pub(super) mean: [f64; 4],
    pub(super) non_finite: u64,
}

/// Sample tight-row `bytes` of `kind` texels on a stride
/// that bounds the scan and summarise each channel. Byte
/// kinds report 0..=1, the float kind its stored values,
/// and raw64 its two words in the first two channels:
/// for raw64 only the nonzero counts are meaningful,
/// which is the question the diagnostic asks.
pub(super) fn surface_stats(
    bytes: &[u8],
    kind: ColourKind,
    width: u32,
    height: u32,
) -> SurfaceStats {
    let texels = u64::from(width).saturating_mul(u64::from(height));
    let bpt = kind.bytes() as usize;
    let available = texels.min((bytes.len() / bpt) as u64);
    let stride = available.div_ceil(MAX_SAMPLED_TEXELS).max(1);
    let mut stats = SurfaceStats {
        texels,
        sampled: 0,
        nonzero_rgb: 0,
        nonzero_alpha: 0,
        min: [f64::INFINITY; 4],
        max: [f64::NEG_INFINITY; 4],
        mean: [0.0; 4],
        non_finite: 0,
    };
    let mut index = 0u64;
    while index < available {
        let at = index as usize * bpt;
        let texel = &bytes[at..at + bpt];
        let channels: [f64; 4] = match kind {
            ColourKind::Unorm8 | ColourKind::Srgb8 => [
                f64::from(texel[0]) / 255.0,
                f64::from(texel[1]) / 255.0,
                f64::from(texel[2]) / 255.0,
                f64::from(texel[3]) / 255.0,
            ],
            ColourKind::Float16 => {
                let half = |lane: usize| {
                    f64::from(vitars_platform::gpu::half_to_f32(u16::from_le_bytes([
                        texel[lane * 2],
                        texel[lane * 2 + 1],
                    ])))
                };
                [half(0), half(1), half(2), half(3)]
            }
            ColourKind::Raw64 => [
                f64::from(u32::from_le_bytes([texel[0], texel[1], texel[2], texel[3]])),
                f64::from(u32::from_le_bytes([texel[4], texel[5], texel[6], texel[7]])),
                0.0,
                0.0,
            ],
        };
        stats.sampled += 1;
        if channels[..3].iter().any(|value| *value != 0.0) {
            stats.nonzero_rgb += 1;
        }
        if channels[3] != 0.0 {
            stats.nonzero_alpha += 1;
        }
        for (lane, value) in channels.iter().enumerate() {
            if value.is_finite() {
                stats.min[lane] = stats.min[lane].min(*value);
                stats.max[lane] = stats.max[lane].max(*value);
                stats.mean[lane] += value;
            } else {
                stats.non_finite += 1;
            }
        }
        index += stride;
    }
    if stats.sampled > 0 {
        for lane in 0..4 {
            stats.mean[lane] /= stats.sampled as f64;
            if !stats.min[lane].is_finite() {
                stats.min[lane] = 0.0;
                stats.max[lane] = 0.0;
            }
        }
    } else {
        stats.min = [0.0; 4];
        stats.max = [0.0; 4];
    }
    stats
}

/// Log one sampled chain's per-surface statistics beside
/// its draw lines, then hand the targets back exactly as
/// an unsampled chain would have left them: readback
/// bytes the diagnostic alone forced clear whole, so
/// writeback selection and the final-image present see
/// no difference.
pub(super) fn log_surface_stats(targets: &mut [GuestChainTarget], diag: &SurfaceDiag) {
    for line in &diag.draw_lines {
        tracing::info!(target: "vitars::gxm", "gxm vulkan: surface diag chain {} {line}", diag.chain);
    }
    for line in &diag.verdict_lines {
        tracing::info!(target: "vitars::gxm", "gxm vulkan: surface diag chain {} {line}", diag.chain);
    }
    tracing::info!(
        target: "vitars::gxm",
        "gxm vulkan: surface diag chain {} dummy-binds chain {} total {}",
        diag.chain,
        diag.dummy_end.saturating_sub(diag.dummy_start),
        diag.dummy_end,
    );
    let total = targets.len();
    for (index, target) in targets.iter_mut().enumerate() {
        if index < MAX_LOGGED_SCENES {
            let kind = ColourKey {
                addr: target.data_addr,
                width: target.width,
                height: target.height,
                stride_px: target.stride_px,
                format: target.format,
                gamma: target.gamma,
            }
            .kind();
            let stats = surface_stats(&target.rgba, kind, target.width, target.height);
            tracing::info!(
                target: "vitars::gxm",
                "gxm vulkan: surface diag chain {} scene {index}{} target {:#x} {}x{} stride {} format {:#x} gamma {} kind {kind:?} raw-msaa {} texels {} sampled {} nonzero-rgb {} nonzero-alpha {} min [{:.4} {:.4} {:.4} {:.4}] max [{:.4} {:.4} {:.4} {:.4}] mean [{:.4} {:.4} {:.4} {:.4}] non-finite {}",
                diag.chain,
                if index + 1 == total { " (final)" } else { "" },
                target.data_addr,
                target.width,
                target.height,
                target.stride_px,
                target.format,
                target.gamma,
                target.raw_msaa,
                stats.texels,
                stats.sampled,
                stats.nonzero_rgb,
                stats.nonzero_alpha,
                stats.min[0], stats.min[1], stats.min[2], stats.min[3],
                stats.max[0], stats.max[1], stats.max[2], stats.max[3],
                stats.mean[0], stats.mean[1], stats.mean[2], stats.mean[3],
                stats.non_finite,
            );
        }
        // A raw intermediate's stored grid whole,
        // sampled at its stored extent: the resolved
        // picture above can stand lit over a black grid
        // where a later pass wrote only the resolve's
        // extent, and the grid is what a retained
        // reader actually samples.
        if index < MAX_LOGGED_SCENES
            && let Some(grid) = diag.grid_bytes.get(index).filter(|grid| !grid.is_empty())
        {
            let kind = ColourKey {
                addr: target.data_addr,
                width: target.width,
                height: target.height,
                stride_px: target.stride_px,
                format: target.format,
                gamma: target.gamma,
            }
            .kind();
            let bpt = kind.bytes().max(1) as usize;
            let texels = (grid.len() / bpt) as u64;
            let grid_width = target.width.max(1);
            let grid_height = (texels / u64::from(grid_width)).max(1) as u32;
            let stats = surface_stats(grid, kind, grid_width, grid_height);
            tracing::info!(
                target: "vitars::gxm",
                "gxm vulkan: surface diag chain {} scene {index} stored-grid target {:#x} grid {}x{} kind {kind:?} texels {} sampled {} nonzero-rgb {} nonzero-alpha {} mean [{:.4} {:.4} {:.4} {:.4}] non-finite {}",
                diag.chain,
                target.data_addr,
                grid_width,
                grid_height,
                stats.texels,
                stats.sampled,
                stats.nonzero_rgb,
                stats.nonzero_alpha,
                stats.mean[0], stats.mean[1], stats.mean[2], stats.mean[3],
                stats.non_finite,
            );
        }
        if !diag.named.get(index).copied().unwrap_or(false) {
            target.rgba = Vec::new();
        }
    }
}

impl GuestPendingChain {
    /// Whether the gate allows holding this chain
    /// across the guest's next frame.
    pub fn deferrable(&self) -> bool {
        self.refusal.is_none() && self.flight.is_some()
    }

    /// Why the gate refused deferral, where it did.
    pub fn defer_refusal_reason(&self) -> Option<&'static str> {
        self.refusal.map(DeferRefusal::as_str)
    }

    /// The deferral refusal family, where the gate
    /// refused the hold.
    pub fn defer_refusal(&self) -> Option<DeferRefusal> {
        self.refusal
    }

    /// The final picture still on the GPU, as
    /// submission already knows it: the present quad
    /// samples it queued behind the chain, at the
    /// generation its submission commit recorded.
    /// `Some` exactly where the finished chain's presented
    /// target carries that final image; the finish
    /// confirms the same identity.
    pub fn predicted_final_image(&self) -> Option<GuestFinalImage> {
        self.predicted
    }

    /// The target entry that presents: the flipped
    /// display buffer's entry, not the last pass's
    /// where a trailing intermediate recorded after it.
    pub fn presented_target(&self) -> usize {
        self.presented_target
    }

    /// A small target's colour readback or a depth
    /// plane crosses at the finish: counted where the
    /// chain was held, so the summary proves the hold
    /// carried it.
    pub fn readback_owed(&self) -> bool {
        self.readback_owed
    }

    /// How long recording and submitting the chain
    /// took, before any finish drain: the serial cost
    /// the hold leaves in the present head.
    pub fn record_elapsed(&self) -> std::time::Duration {
        self.record_elapsed
    }

    /// How long the chain has stood held since
    /// submission: the guest frame it overlapped,
    /// read at the finish head.
    pub fn held_elapsed(&self) -> std::time::Duration {
        self.submitted.elapsed()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CAP: u64 = 128 * 1024 * 1024;

    #[test]
    fn the_gate_refuses_in_precedence_order_at_the_cap_edge() {
        // Presentable and predicted, nothing owed, room
        // under the cap: the hold stands.
        assert_eq!(judge_deferral(true, true, 0, 1024, CAP), None);
        // Not presentable, or presentable with no
        // predicted image standing: the picture crosses
        // by bytes, so the hold refuses first whatever
        // else stands.
        assert_eq!(
            judge_deferral(false, false, CAP, 1, CAP),
            Some(DeferRefusal::NotPresentable)
        );
        assert_eq!(
            judge_deferral(true, false, CAP, 1, CAP),
            Some(DeferRefusal::NotPresentable)
        );
        // A depth writeback owed is no gate input at
        // all: its copy queues in its pass and harvests
        // at the finish, so only the cap can refuse a
        // presentable predicted final.
        // The cap edge exact: retained plus records at
        // the cap holds, one byte past it refuses, and
        // a chain recording nothing holds at the cap.
        assert_eq!(judge_deferral(true, true, CAP - 1, 1, CAP), None);
        assert_eq!(
            judge_deferral(true, true, CAP, 1, CAP),
            Some(DeferRefusal::CommitCap)
        );
        assert_eq!(judge_deferral(true, true, CAP, 0, CAP), None);
        // The families name themselves and count in
        // precedence order.
        assert_eq!(DeferRefusal::NotPresentable.index(), 0);
        assert_eq!(DeferRefusal::CommitCap.index(), 1);
        assert!(DeferRefusal::NotPresentable.as_str().contains("presentable"));
    }

    #[test]
    fn surface_stats_tell_black_from_lit_and_bound_the_scan() {
        let black = [0u8, 0, 0, 255].repeat(4);
        let stats = surface_stats(&black, ColourKind::Unorm8, 2, 2);
        assert_eq!(stats.sampled, 4);
        assert_eq!(stats.nonzero_rgb, 0, "opaque black is black");
        assert_eq!(stats.nonzero_alpha, 4);
        let lit = [255u8, 0, 0, 255, 0, 128, 0, 255, 0, 0, 0, 0, 10, 20, 30, 40];
        let stats = surface_stats(&lit, ColourKind::Unorm8, 2, 2);
        assert_eq!(stats.nonzero_rgb, 3);
        assert_eq!(stats.max[0], 1.0);
        let halves = [0x3c00u16, 0xb800, 0x7e00, 0x0000];
        let bytes: Vec<u8> = halves.iter().flat_map(|h| h.to_le_bytes()).collect();
        let stats = surface_stats(&bytes, ColourKind::Float16, 1, 1);
        assert_eq!(stats.nonzero_rgb, 1);
        assert_eq!(stats.non_finite, 1);
        assert_eq!(stats.min[1], -0.5);
        let stats = surface_stats(&[1u8; 8], ColourKind::Raw64, 1, 1);
        assert_eq!(stats.nonzero_rgb, 1);
        let bytes = vec![7u8; 4 * 200_000];
        let stats = surface_stats(&bytes, ColourKind::Unorm8, 1000, 200);
        assert!(stats.sampled <= MAX_SAMPLED_TEXELS);
        let stats = surface_stats(&[], ColourKind::Unorm8, 960, 544);
        assert_eq!(stats.sampled, 0);
        assert_eq!(stats.min, [0.0; 4]);
    }
}
