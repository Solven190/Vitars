//! Scene planning: the plane writer a mixed
//! descriptor crosses and the patch spelling that
//! injects its guest bytes into a byte view.
//! Recorded split of `scene.rs` beside `scene_plan`
//! (the restructure's planned-types slice,
//! `docs/vulkan-restructure.md`, gate 3); the old
//! renderer calls everything here through its
//! imports, so mixed sampled-surface decisions and
//! refusal names are exactly what they were before
//! the move. Planning the mixed case stays in the
//! old tree with the renderer state it drives.

use ash::vk;

/// How a plane writer's guest bytes are laid out, by
/// the `zlsControl` type field: `LINEAR` (0) rows at
/// the stride, or `TILED` (0x11000). The tiled layout
/// past its first tile is not established in this tree
/// - the stencil mirror and the transfer path both
/// refuse it by that name, and no colour or texture
/// tiled decode here spells it - so a tiled writer is
/// injectable only over the one segment every tiled
/// spelling shares with linear: the first tile stands
/// at the plane base and its first row begins
/// left-to-right as row 0 does, samples (0,0), (1,0),
/// ... up to the tile width. Tiled is its own type
/// beside the Morton swizzled layout, not that layout.
/// Every guest byte past that segment keeps the
/// refusal a non-injectable plane has always had,
/// however small the crossing; a later colour write
/// over it still wins, as over any plane byte.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum PlaneLayout {
    Linear,
    Tiled,
}

/// Samples in a tiled plane's first tile row: the
/// segment above, and the whole of what a tiled
/// writer injects.
const TILED_ORIGIN_SAMPLES: u32 = 32;

/// One earlier pass's depth and stencil planes in the
/// guest byte space, where their guest form is known
/// exactly: the plane addresses, the stored extent, the
/// row stride in samples and the `zlsControl` format
/// field. A descriptor the colour overlay covers except
/// where it crosses into such a plane - the measured
/// chain's last texel is the first two D16 samples of
/// the plane allocated where the colour surface ends -
/// reconstructs from both: colour bytes where colour
/// wrote last, plane guest bytes where the plane did.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct PlaneWriter {
    pub(crate) depth_addr: u32,
    pub(crate) stencil_addr: u32,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) stride_samples: u32,
    pub(crate) guest_format: u32,
    pub(crate) layout: PlaneLayout,
}

impl PlaneWriter {
    /// Guest bytes a depth sample holds, zero where the
    /// surface is stencil alone.
    pub(crate) fn depth_sample_bytes(&self) -> usize {
        match self.guest_format {
            // S8: no depth plane.
            0x0002_2000 => 0,
            // D16.
            0x0244_4000 => 2,
            // DF32/DF32M and their _S8 pair, packed S8D24.
            _ => 4,
        }
    }

    /// Whether a separate stencil plane stands beside
    /// the depth plane (packed S8D24 holds its stencil
    /// in the depth word, DF32/D16 write none).
    pub(crate) fn has_stencil_plane(&self) -> bool {
        matches!(self.guest_format, 0x0002_2000 | 0x0006_6000 | 0x000E_E000)
    }

    /// Whether the depth aspect holds guest bytes the
    /// reconstruction injects.
    pub(crate) fn writes_depth(&self) -> bool {
        self.depth_sample_bytes() > 0
    }

    /// Whether the stencil aspect holds guest bytes,
    /// packed into the depth word or in its own plane.
    pub(crate) fn writes_stencil(&self) -> bool {
        self.has_stencil_plane() || self.guest_format == 0x0126_6000
    }

    /// Guest bytes at the named plane's base a tiled
    /// writer injects: its first tile row, at the
    /// plane's sample width, where guest offset, tight
    /// offset and row 0 all spell the same bytes. A
    /// linear writer injects its whole tight rows and
    /// answers `None` here.
    pub(crate) fn tiled_origin_bytes(&self, stencil: bool) -> Option<usize> {
        if self.layout != PlaneLayout::Tiled {
            return None;
        }
        let sample = if stencil {
            usize::from(self.has_stencil_plane())
        } else {
            self.depth_sample_bytes()
        };
        Some(self.width.min(TILED_ORIGIN_SAMPLES) as usize * sample)
    }

    /// The planes' guest spans, depth then stencil, at
    /// the row stride: what a descriptor crossing either
    /// intersects, padding included. A tiled plane
    /// claims the same span; only its origin segment
    /// above is injectable, the rest stands blocked.
    pub(crate) fn ranges(&self) -> [(u32, u64); 2] {
        let rows = |sample: usize| {
            (self.stride_samples as u64)
                .saturating_mul(sample as u64)
                .saturating_mul(self.height as u64)
        };
        [
            (self.depth_addr, rows(self.depth_sample_bytes())),
            (
                if self.has_stencil_plane() {
                    self.stencil_addr
                } else {
                    0
                },
                if self.has_stencil_plane() { rows(1) } else { 0 },
            ),
        ]
    }
}

/// The most guest bytes one descriptor's patch writes:
/// the mixed plan's own 64 KiB injection cap whole, so
/// every judged injection patches where its writer's
/// image is held. At the cap the entries ride 1 MiB of
/// arena and the dispatch runs 1024 workgroups, still
/// writing only the injected bytes where the CPU
/// reconstruction materialises both surfaces, rebuilds
/// the descriptor whole and re-uploads it.
pub(crate) const PLANE_PATCH_MAX_BYTES: usize = 65536;

/// The retained depth-stencil image a plane writer left,
/// named by handle as a colour conversion names its
/// source: the owner - a depth store, or the graveyard
/// once retired - outlives every submission naming it.
/// The image rests in transfer-source layout.
#[derive(Clone, Copy)]
pub(crate) struct PlaneSource {
    pub(crate) image: vk::Image,
    pub(crate) format: vk::Format,
}

/// One guest byte the patch writes: where it lands in
/// the byte view's scratch space, and the plane sample
/// and byte lane of that sample's guest form it reads.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct PlanePatchByte {
    pub(crate) dst: u32,
    pub(crate) x: u32,
    pub(crate) y: u32,
    pub(crate) lane: u32,
}

/// One writer aspect's patch: the retained image to
/// read, the guest form its bytes encode under, and the
/// bytes themselves. Groups spell in injection order;
/// their bytes are disjoint, as the mixed plan's
/// latest-writer pieces are.
#[derive(Clone)]
pub(crate) struct PlanePatchGroup {
    pub(crate) writer: PlaneWriter,
    pub(crate) stencil: bool,
    pub(crate) source: PlaneSource,
    pub(crate) bytes: Vec<PlanePatchByte>,
}

impl PlanePatchGroup {
    pub(crate) fn spec(&self) -> PlanePatchSpec {
        PlanePatchSpec {
            guest_format: self.writer.guest_format,
            stencil: self.stencil,
        }
    }
}

/// A patch pipeline's spelling: the writer's guest
/// format and which plane the group reads. The shader
/// encodes the guest sample word exactly as the CPU
/// crossing's `encode_guest_depth` does, so the byte a
/// lane selects is the byte the reconstruction injected.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct PlanePatchSpec {
    pub(crate) guest_format: u32,
    pub(crate) stencil: bool,
}

impl PlanePatchSpec {
    /// Whether the shader loads the depth aspect: every
    /// depth-plane group does, a separate stencil plane's
    /// group does not.
    pub(crate) fn needs_depth(self) -> bool {
        !self.stencil
    }

    /// Whether the shader loads the stencil aspect: a
    /// separate stencil plane, or the packed S8D24 word
    /// whose stencil byte rides over its depth.
    pub(crate) fn needs_stencil(self) -> bool {
        self.stencil || self.guest_format == 0x0126_6000
    }
}

