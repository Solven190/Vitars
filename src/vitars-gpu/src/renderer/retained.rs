//! Retained-surface judgement, written from zero for the
//! refounded renderer (`docs/vulkan-restructure.md`,
//! restart 2026-12-27).
//!
//! One place decides what a surface kept across passes
//! and frames answers:
//!
//! - colour retention: a surface's identity is the
//!   surface itself - address, stored extent (the sample
//!   grid where the target stores raw samples, the raster
//!   extent otherwise), pitch, format and gamma - because
//!   any of those changing at the address is a
//!   reinterpretation, not the same surface. A first pass
//!   loads the retained image only where the latest
//!   surface overlapping its range is itself; a
//!   reformatted neighbour standing later means the
//!   memory holds the neighbour, so the pass clears.
//!   Overlapping identities all stay, in record order,
//!   because a later descriptor may still name the wider
//!   view and the overlay of both is what guest memory
//!   holds;
//! - depth retention: the FORCE_LOAD / FORCE_STORE
//!   hand-off the `state` slice spells as intent resolves
//!   here against what stands retained. A store staged
//!   earlier in the chain is the newest at its key and
//!   the committed store answers otherwise; a load held
//!   only at another format or sample count at the same
//!   address and extent has no exact spelling and
//!   refuses, where a load with nothing retained starts
//!   cleared. Load and store naming one surface renders
//!   in place;
//! - chain retention: which passes read colour back,
//!   which retain it for a later compose, sample or
//!   window, and which a later depth store supersedes,
//!   so no copy is paid for a surface nothing reads;
//! - the sampled cases: a descriptor naming retained
//!   bytes binds the GPU image whole where it names the
//!   surface exact (direct), converts on the GPU where
//!   one surface spells it, reconstructs from the
//!   overlay of earlier surfaces where their tight rows
//!   cover it (the anchored zero grace for pitch padding
//!   and the row past the end), injects an earlier
//!   plane's bytes where a depth store wrote last inside
//!   it (mixed), converts its own pass's attachment
//!   where it windows that target (self-window), or
//!   reads the destination in place where the fragment
//!   reads it and the input spelling stands
//!   (dest-input). Where none spells it exact and a held
//!   surface claims the bytes, the scene refuses rather
//!   than binding stale guest bytes;
//! - the materialisation escape: reconstruction on the
//!   CPU needs guest bytes, so a touching surface held
//!   only on the GPU crosses once and its bytes stay
//!   beside the image. That crossing is the escape every
//!   GPU answer above exists to avoid, so it is judged
//!   last and named, never taken silently.
//!
//! Not yet, named: no Vulkan handles live here and guest
//! draws do not record through it; the
//! caller spells these verdicts into its passes, binds
//! and copies. The store's cap, ageing and graveyard
//! stand in `surface_cache` and `surface_index`; this
//! file judges what the held surfaces answer.

use super::msaa::grid_scale_for_mode;
use super::state::ColourKind;
use super::surface_index::GuestRange;
use super::texture::{RetainedSpelling, depth_spelling};

/// The most row intervals one reconstruction will walk,
/// descriptor and surfaces together: past it the scene
/// refuses whole rather than enumerating first.
pub const MAX_INTERVALS: usize = 1 << 20;

/// How far past a surface's base a descriptor may start
/// and still anchor on it, so the zero grace applies.
pub const ANCHOR_SLACK: u32 = 4096;

/// The largest descriptor image reconstruction will
/// build: past it the scene refuses whole rather than
/// allocating first.
pub const MAX_RECON_BYTES: u64 = 512 * 1024 * 1024;

/// The most plane bytes one descriptor's mixed
/// reconstruction injects. A gameplay descriptor
/// crossing from colour rows into a retained depth
/// plane reads most of a screen of plane bytes, so
/// the bound stands at several screens: the patch
/// converts them on the GPU in one dispatch, where
/// refusing the chain costs a whole software frame.
/// Past it the descriptor is no crossing a patch
/// spells and the chain refuses whole named.
pub const MIXED_PLANE_MAX_BYTES: usize = 16 * 1024 * 1024;

/// The most injection segments one mixed reconstruction
/// walks, on the same bound.
pub const MIXED_PLANE_MAX_SEGMENTS: usize = 256 * 1024;

/// Guest bytes a pixel of a colour format, or `None`
/// for a base with no established layout.
pub fn guest_bytes_per_pixel(format: u32) -> Option<usize> {
    Some(match format & 0xF180_0000 {
        0x8080_0000 | 0x9080_0000 => 1,
        0x3000_0000 | 0x4000_0000 | 0x5000_0000 | 0x6000_0000 | 0xF000_0000 | 0x2080_0000
        | 0x4080_0000 | 0xA080_0000 | 0xB080_0000 | 0xC080_0000 => 2,
        0x1000_0000 => 3,
        0x0000_0000 | 0x0080_0000 | 0x1080_0000 | 0x3080_0000 | 0x5080_0000 | 0x6080_0000
        | 0xD080_0000 | 0xE080_0000 | 0x2100_0000 | 0x3100_0000 | 0x4100_0000 => 4,
        0x0100_0000 | 0x1100_0000 => 8,
        _ => return None,
    })
}

/// Whether the attachment `kind` holds can be encoded
/// into `format`'s guest bytes. The kind is decided by
/// the format, so the arms that refuse are spellings
/// the renderer never builds.
pub fn encode_supported(kind: ColourKind, format: u32) -> bool {
    let base = format & 0xF180_0000;
    match kind {
        ColourKind::Raw64 => matches!(base, 0x0100_0000 | 0x1100_0000),
        ColourKind::Float16 => matches!(
            base,
            0xF000_0000 | 0x0080_0000 | 0x1080_0000 | 0x2100_0000 | 0x3100_0000 | 0x4100_0000
        ),
        ColourKind::Unorm8 | ColourKind::Srgb8 => {
            guest_bytes_per_pixel(format).is_some() && !matches!(base, 0x0100_0000 | 0x1100_0000)
        }
    }
}

/// Guest bytes a descriptor texel holds by its base
/// format, or `None` where reconstruction cannot honour
/// the spelling at all.
pub fn descriptor_bytes(base_format: u32) -> Option<usize> {
    Some(match base_format {
        0x00 | 0x01 => 1,
        0x02..=0x0b => 2,
        0x98 | 0x99 => 3,
        0x9a | 0x0c..=0x1a => 4,
        0x1b..=0x1f => 8,
        _ => return None,
    })
}

/// One retained colour surface's identity: address,
/// stored extent, pitch, format and gamma.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ColourKey {
    pub addr: u32,
    pub width: u32,
    pub height: u32,
    pub stride_px: u32,
    pub format: u32,
    pub gamma: bool,
}

/// One guest target as retention keys it. `raw` states
/// the surface stores its sample grid, judged by the
/// multisample slice; the grid is the guest mode's own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TargetFacts {
    pub addr: u32,
    pub width: u32,
    pub height: u32,
    pub stride_px: u32,
    pub format: u32,
    pub gamma: bool,
    pub raw: bool,
    pub guest_mode: u32,
}

impl ColourKey {
    pub fn of_target(target: &TargetFacts) -> Self {
        let (width, height) = if target.raw {
            let (scale_x, scale_y) =
                grid_scale_for_mode(target.guest_mode).expect("a raw target's mode scales");
            (
                target.width.saturating_mul(scale_x),
                target.height.saturating_mul(scale_y),
            )
        } else {
            (target.width, target.height)
        };
        Self {
            addr: target.addr,
            width,
            height,
            stride_px: target.stride_px,
            format: target.format,
            gamma: target.gamma,
        }
    }

    /// The guest row pitch in pixels: the stride, or the
    /// width where the stride names less than a row.
    pub fn pitch_px(self) -> u32 {
        self.stride_px.max(self.width)
    }

    /// The guest bytes the surface occupies, priced at
    /// four bytes a pixel where its format has no
    /// established layout, as the chain prices its range.
    pub fn bytes(self) -> u64 {
        let bpp = guest_bytes_per_pixel(self.format).unwrap_or(4) as u64;
        (self.pitch_px() as u64)
            .saturating_mul(self.height as u64)
            .saturating_mul(bpp)
    }

    /// The colour kind this surface rasterises into,
    /// from its format and gamma alone.
    pub fn kind(self) -> ColourKind {
        if vitars_platform::gpu::raw64_color_format(self.format) {
            ColourKind::Raw64
        } else if vitars_platform::gpu::float_color_format(self.format) {
            ColourKind::Float16
        } else if self.gamma {
            ColourKind::Srgb8
        } else {
            ColourKind::Unorm8
        }
    }

    /// Whether the guest format stores alpha alone in
    /// the host red lane: the one-component formats
    /// with the alpha swizzle bit set.
    pub fn alpha_single(self) -> bool {
        matches!(self.format & 0xf180_0000, 0x8080_0000 | 0x9080_0000)
            && self.format & 0x0010_0000 != 0
    }

    /// Whether the float format stores no alpha lane,
    /// so readback and seed spellings force it to one:
    /// the packed F11 and SE5 families.
    pub fn alpha_fix(self) -> bool {
        self.kind() == ColourKind::Float16
            && matches!(self.format & 0xff80_0000, 0x2100_0000 | 0x3100_0000)
    }

    pub fn range(self) -> GuestRange {
        GuestRange::new(self.addr, self.bytes())
    }

    /// Whether a guest range overlaps this surface's
    /// bytes.
    pub fn overlaps_range(self, addr: u32, range: u64) -> bool {
        GuestRange::new(addr, range).overlaps(self.range())
    }
}

/// One held colour surface as the start and sampled
/// judgements read it: its identity, and which forms
/// stand - the GPU image, a CPU snapshot, a reference
/// a bind or materialisation can name, and a direct
/// view ready to bind whole.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeldColour {
    pub key: ColourKey,
    pub gpu: bool,
    pub cpu: bool,
    pub reference: bool,
    pub direct_view: bool,
}

/// What a first pass into a surface starts from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColourStart {
    Clear,
    /// The held surface at this index, on the GPU.
    LoadGpu(usize),
    /// The held surface at this index, from its CPU
    /// snapshot.
    LoadCpu(usize),
}

/// Judge a first pass's start. The clear-every-frame
/// diagnostic restores clearing whole. Otherwise the
/// pass loads its own retained image only where the
/// latest surface overlapping its range is itself: a
/// reformatted neighbour recorded later is what the
/// memory holds, and loading the older identity would
/// resurrect it. An F11F11F10 surface seeds from the
/// GPU image like any other; the seed forces its
/// unstored alpha lane to one on the GPU.
pub fn colour_start(key: ColourKey, held: &[HeldColour], clear_every_frame: bool) -> ColourStart {
    if clear_every_frame {
        return ColourStart::Clear;
    }
    let latest = held
        .iter()
        .rposition(|surface| key.overlaps_range(surface.key.addr, surface.key.bytes()));
    let Some(at) = latest.filter(|&at| held[at].key == key) else {
        return ColourStart::Clear;
    };
    if held[at].gpu {
        ColourStart::LoadGpu(at)
    } else if held[at].cpu {
        ColourStart::LoadCpu(at)
    } else {
        ColourStart::Clear
    }
}

/// What a chain pass's start owes the surfaces earlier
/// passes in its chain wrote: nothing, where no such
/// surface wrote into its tight rows past the exact
/// image, the overlay seed where one did, or the
/// same-extent reformat exemption where every tight
/// writer names this address, extent and pitch under
/// another format or gamma. A writer the latest exact
/// surface already composed over is held by that image;
/// a neighbour overlapping in pitch padding alone wrote
/// nothing the pass reads. An exempt pass clears or
/// loads its own identity whole; it never composes onto
/// the earlier kind's bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SeedNeed {
    None,
    Required,
    Exempt,
}

/// Judge a chain pass's seed need over the surfaces
/// earlier passes in its chain wrote, in record order.
/// Only a tight-row write counts, priced at the
/// target's stored extent and guest pitch.
pub fn seed_need(key: ColourKey, earlier: &[ColourKey]) -> SeedNeed {
    let latest_exact = earlier.iter().rposition(|held| *held == key);
    // Tight rows sit inside priced ranges, so a priced
    // miss is a tight miss without walking rows: the
    // steady pass pays the cheap test, and the row walk
    // stands only where a candidate writer stands. The
    // candidates and both row sets are arithmetic
    // progressions judged in place, as the reference
    // shape holds its surface state in its cache
    // instead of gathering lists afresh.
    let candidate = |at: usize, held: &ColourKey| {
        *held != key
            && !latest_exact.is_some_and(|exact| at < exact)
            && held.overlaps_range(key.addr, key.bytes())
    };
    if key.width == 0
        || key.height == 0
        || !earlier
            .iter()
            .enumerate()
            .any(|(at, held)| candidate(at, held))
    {
        return SeedNeed::None;
    }
    if key.height as usize > MAX_INTERVALS {
        return SeedNeed::Required;
    }
    let bpp = guest_bytes_per_pixel(key.format).unwrap_or(4) as u128;
    let pitch = u128::from(key.pitch_px()) * bpp;
    let tight = u128::from(key.width) * bpp;
    let rows = RowIntervals::full(u128::from(key.addr), pitch, tight, key.height);
    let (lo, hi) = (rows.lo(), rows.hi());
    let mut exempt = false;
    for (at, held) in earlier.iter().enumerate() {
        if !candidate(at, held) {
            continue;
        }
        let mut budget = MAX_INTERVALS;
        let Some(intervals) = tight_intervals(held, None, lo, hi, &mut budget) else {
            return SeedNeed::Required;
        };
        if intervals_intersect(intervals, rows) {
            let reformat = held.addr == key.addr
                && held.width == key.width
                && held.height == key.height
                && held.stride_px == key.stride_px
                && (held.format != key.format || held.gamma != key.gamma);
            if !reformat {
                return SeedNeed::Required;
            }
            exempt = true;
        }
    }
    if exempt {
        SeedNeed::Exempt
    } else {
        SeedNeed::None
    }
}

/// Every held surface overlapping a sample's guest
/// range, in record order: the address may have been
/// reformatted since an earlier frame drew the wider
/// surface a descriptor still names, and the overlay
/// of both is what guest memory holds.
pub fn overlay_keys(held: &[HeldColour], addr: u32, range: u64) -> Vec<usize> {
    held.iter()
        .enumerate()
        .filter(|(_, surface)| surface.key.overlaps_range(addr, range))
        .map(|(at, _)| at)
        .collect()
}

/// The held surfaces a guest range retires, in record
/// order, sparing the retained colour at `keep_addr`:
/// the final composite a depth store aliases, which
/// stays the presented picture. A frame another writer
/// drew retires everything under its named targets,
/// because nothing retained there is still the surface.
pub fn invalidate_colour(
    held: &[HeldColour],
    addr: u32,
    range: u64,
    keep_addr: Option<u32>,
) -> Vec<usize> {
    held.iter()
        .enumerate()
        .filter(|(_, surface)| {
            Some(surface.key.addr) != keep_addr && surface.key.overlaps_range(addr, range)
        })
        .map(|(at, _)| at)
        .collect()
}

/// One retained depth surface's identity: guest
/// address, raster extent, the attachment format word
/// and sample count. Per-sample depth does not convert
/// between counts or formats, so every field names the
/// surface exact.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DepthKey {
    pub addr: u32,
    pub width: u32,
    pub height: u32,
    pub format_word: i32,
    pub samples: u32,
}

impl DepthKey {
    /// The depth plane's guest extent, at four bytes a
    /// texel a sample. Invalidation prices a surface
    /// this way - the key spells no guest format or
    /// stride to price exact, and over-wide there only
    /// retires a retained surface early.
    pub fn depth_guest_bytes(self) -> u64 {
        (self.width as u64)
            .saturating_mul(self.height as u64)
            .saturating_mul(u64::from(self.samples.max(1)))
            .saturating_mul(4)
    }

    /// The stencil plane's guest extent: one byte a
    /// texel a sample.
    pub fn stencil_guest_bytes(self) -> u64 {
        (self.width as u64)
            .saturating_mul(self.height as u64)
            .saturating_mul(u64::from(self.samples.max(1)))
    }

    /// The retained size the cap accounts, at the widest
    /// format the renderer chooses: cap accounting only,
    /// never a guest layout claim.
    pub fn retained_bytes(self) -> usize {
        (self.width as usize)
            .saturating_mul(self.height as usize)
            .saturating_mul(self.samples.max(1) as usize)
            .saturating_mul(8)
    }
}

/// One held depth surface: its key and the separate
/// stencil plane's guest address, 0 where it has none.
/// Invalidation and stencil sampling name the surface
/// by the stencil address; the key names only the
/// depth plane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeldDepth {
    pub key: DepthKey,
    pub stencil_addr: u32,
}

impl HeldDepth {
    /// Whether either plane overlaps a guest range.
    pub fn overlaps_range(self, addr: u32, range: u64) -> bool {
        GuestRange::new(addr, range)
            .overlaps(GuestRange::new(self.key.addr, self.key.depth_guest_bytes()))
            || GuestRange::new(addr, range).overlaps(GuestRange::new(
                self.stencil_addr,
                self.key.stencil_guest_bytes(),
            ))
    }
}

/// Which store answers a depth load.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DepthSource {
    /// No load asked.
    NotAsked,
    /// A store staged earlier in the chain, the newest
    /// at its key.
    Pending(usize),
    /// The committed store from an earlier chain.
    Committed(usize),
    /// Nothing retained: the load starts cleared.
    Cleared,
    /// Held at another spelling alone: no exact load,
    /// and clearing over it would invent the surface.
    Mismatch,
}

/// One scene's depth hand-off resolved whole.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DepthResolution {
    pub load: Option<DepthKey>,
    pub store: Option<DepthKey>,
    pub source: DepthSource,
    /// Load and store name one surface, so the pass
    /// renders into the retained image in place and no
    /// entry copy is recorded. Two absent keys adopt
    /// nothing: the absent pair is no surface at all.
    pub adopt: bool,
}

/// Resolve the FORCE_LOAD / FORCE_STORE intent the
/// `state` slice spelled against what stands retained,
/// pending first. An exact surface held beside another
/// spelling is the load itself, never a mismatch, and
/// a scene asking no load mismatches nothing whatever
/// stands retained.
pub fn resolve_depth(
    load: Option<DepthKey>,
    store: Option<DepthKey>,
    pending: &[HeldDepth],
    committed: &[HeldDepth],
) -> DepthResolution {
    let source = match load {
        None => DepthSource::NotAsked,
        Some(key) => {
            if let Some(at) = pending.iter().position(|held| held.key == key) {
                DepthSource::Pending(at)
            } else if let Some(at) = committed.iter().position(|held| held.key == key) {
                DepthSource::Committed(at)
            } else if pending.iter().chain(committed).any(|held| {
                held.key.addr == key.addr
                    && held.key.width == key.width
                    && held.key.height == key.height
                    && held.key != key
            }) {
                DepthSource::Mismatch
            } else {
                DepthSource::Cleared
            }
        }
    };
    DepthResolution {
        load,
        store,
        source,
        adopt: load.is_some() && load == store,
    }
}

/// The held depth surfaces a guest range retires, in
/// record order, sparing one key: the surface the same
/// pass just staged, whose store is the later write
/// when a pass's colour and depth surfaces overlap.
pub fn invalidate_depth(
    held: &[HeldDepth],
    addr: u32,
    range: u64,
    except: Option<DepthKey>,
) -> Vec<usize> {
    held.iter()
        .enumerate()
        .filter(|(_, surface)| Some(surface.key) != except && surface.overlaps_range(addr, range))
        .map(|(at, _)| at)
        .collect()
}

/// The held depth surfaces a new store overwrites:
/// any other retained surface either of its planes
/// overlaps is no longer what that address holds.
pub fn depth_store_retires(held: &[HeldDepth], key: DepthKey, stencil_addr: u32) -> Vec<usize> {
    held.iter()
        .enumerate()
        .filter(|(_, surface)| {
            surface.key != key
                && (surface.overlaps_range(key.addr, key.depth_guest_bytes())
                    || surface.overlaps_range(stencil_addr, key.stencil_guest_bytes()))
        })
        .map(|(at, _)| at)
        .collect()
}

/// Mark the chain targets a depth store overwrites as
/// no longer live colour: a later pass composing onto
/// or sampling one must not load the image the depth
/// write replaced. The final composite keeps standing
/// over its own depth store: the store aliases the
/// picture the chain presents, and retiring it leaves
/// the frame with no final image at all.
pub fn mark_superseded(
    ranges: &[(u32, u64)],
    live: &mut [bool],
    addr: u32,
    range: u64,
    keep: Option<usize>,
) {
    for (index, ((target_addr, target_range), live)) in
        ranges.iter().zip(live.iter_mut()).enumerate()
    {
        if Some(index) != keep
            && GuestRange::new(addr, range).overlaps(GuestRange::new(*target_addr, *target_range))
        {
            *live = false;
        }
    }
}

/// One later pass as the writeback judgement reads it:
/// the colour range it writes where it draws, and the
/// depth store ranges it writes, each plane at its own
/// stride, where the store stands at all.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LaterWrite {
    pub colour: Option<(u32, u64)>,
    pub colour_draws: bool,
    pub depth_ranges: Option<[(u32, u64); 2]>,
}

/// One planned depth writeback's planes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WritebackPlanes {
    pub depth_addr: u32,
    pub stencil_addr: u32,
    pub height: u32,
    pub stride_samples: u32,
    pub write_depth: bool,
    pub write_stencil: bool,
    pub guest_format: u32,
}

/// Whether a later pass writes over either plane of a
/// planned depth writeback - colour or a depth store,
/// either plane against either - so the store is no
/// longer the surface's final contents and its bytes
/// must not be written back over the later write. A
/// packed S8D24 surface writes its stencil inside the
/// depth word, so its separate stencil plane names
/// nothing here; a D16 depth sample holds two bytes.
pub fn depth_writeback_superseded(later: &[LaterWrite], plan: &WritebackPlanes) -> bool {
    let depth_sample = if plan.guest_format == 0x0244_4000 {
        2
    } else {
        4
    };
    let planes = [
        (
            if plan.write_depth { plan.depth_addr } else { 0 },
            (plan.stride_samples as u64)
                .saturating_mul(depth_sample)
                .saturating_mul(plan.height as u64),
        ),
        (
            if plan.write_stencil && plan.guest_format != 0x0126_6000 {
                plan.stencil_addr
            } else {
                0
            },
            (plan.stride_samples as u64).saturating_mul(plan.height as u64),
        ),
    ];
    let touches = |addr: u32, range: u64| {
        planes.iter().any(|&(plane, span)| {
            GuestRange::new(addr, range).overlaps(GuestRange::new(plane, span))
        })
    };
    later.iter().any(|later| {
        let colour = later
            .colour
            .is_some_and(|(addr, range)| later.colour_draws && touches(addr, range));
        let depth = later
            .depth_ranges
            .is_some_and(|ranges| ranges.iter().any(|&(addr, range)| touches(addr, range)));
        colour || depth
    })
}

/// One pass's last draw as the painted-region judgement
/// reads it: its region clip and viewport.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PaintFacts {
    /// The clip mode word and rectangle, where the mode
    /// bounds the paint at all.
    pub clip_bounds: Option<[u32; 4]>,
    pub viewport_disabled: bool,
    pub viewport: [f32; 4],
}

/// One chain pass as the retention judgements read it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PassFacts {
    /// The colour target, where one stands. A depth-only
    /// pass stands no colour surface, but its depth
    /// store still supersedes earlier ones.
    pub target: Option<PassTarget>,
    /// Guest ranges later reads name: bound textures and
    /// memory windows of this pass's draws.
    pub reads: Vec<(u32, u64)>,
    /// The depth store ranges this pass writes, where
    /// the store stands at all.
    pub depth_store_ranges: Option<[(u32, u64); 2]>,
    /// The last draw into this pass's target address
    /// among the chain's passes at that address is
    /// judged from the chain, not from here; this is
    /// this pass's own last draw.
    pub last_draw: Option<PaintFacts>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PassTarget {
    pub key: ColourKey,
    /// The raster extent the texel cap prices.
    pub width: u32,
    pub height: u32,
    /// The surface stores raw samples: its resolved
    /// readback is a picture, never writeback bytes for
    /// its sample grid.
    pub raw: bool,
}

fn final_colour(passes: &[PassFacts]) -> Option<usize> {
    passes
        .iter()
        .rposition(|pass| pass.target.is_some_and(|target| target.key.addr != 0))
}

/// Whether the last draw into the target at `addr`
/// painted a region within the cap, by its region clip
/// or viewport: the shape a region writeback of a
/// large target takes. Either clip direction bounds
/// the paint the same way, so either small rectangle
/// reads back.
pub fn painted_region_small(passes: &[PassFacts], addr: u32, cap_texels: u32) -> bool {
    let Some(draw) = passes
        .iter()
        .rev()
        .find(|pass| pass.target.is_some_and(|target| target.key.addr == addr))
        .and_then(|pass| pass.last_draw)
    else {
        return false;
    };
    let small = |width: u64, height: u64| width.saturating_mul(height) <= cap_texels as u64;
    if let Some([x0, y0, x1, y1]) = draw.clip_bounds
        && small(
            (x1.saturating_sub(x0) as u64).saturating_add(1),
            (y1.saturating_sub(y0) as u64).saturating_add(1),
        )
    {
        return true;
    }
    if draw.viewport_disabled {
        return false;
    }
    let [xo, xs, yo, ys] = draw.viewport;
    if ![xo, xs, yo, ys].iter().all(|value| value.is_finite()) {
        return false;
    }
    let span = |offset: f32, scale: f32| {
        let lo = (offset - scale.abs()).max(0.0);
        let hi = (offset + scale.abs()).max(0.0).ceil();
        (hi - lo).max(0.0) as u64
    };
    small(span(xo, xs), span(yo, ys))
}

/// Which passes of a chain read their colour back to
/// the CPU: the final picture, and the latest pass at
/// each address a small writeback could name - whole
/// within the texel cap, or a large target whose last
/// painted region is within it. Every other pass stays
/// on the GPU; an over-inclusive region judgement here
/// only costs a readback the caller then declines.
pub fn chain_readbacks(passes: &[PassFacts], cap_texels: u32) -> Vec<bool> {
    let mut readbacks = vec![false; passes.len()];
    // The presented pass is the last drawn colour pass:
    // a trailing depth-only pass reads no colour back.
    let final_at = final_colour(passes);
    if let Some(last) = final_at {
        readbacks[last] = true;
    }
    if cap_texels == 0 {
        return readbacks;
    }
    for (index, pass) in passes.iter().enumerate() {
        let Some(target) = pass.target else {
            continue;
        };
        // Only the latest pass at an address is its final
        // contents, which is what a writeback writes.
        if passes[index + 1..]
            .iter()
            .any(|later| later.target.is_some_and(|t| t.key.addr == target.key.addr))
        {
            continue;
        }
        if target.raw && Some(index) != final_at {
            continue;
        }
        let texels = (target.width as u64).saturating_mul(target.height as u64);
        if texels <= cap_texels as u64 || painted_region_small(passes, target.key.addr, cap_texels)
        {
            readbacks[index] = true;
        }
    }
    readbacks
}

/// Which passes retain their colour on the GPU: one a
/// later pass composes onto - exactly, or through the
/// overlay seed an overlapping target loads - samples
/// or fills a window from, and one still standing at
/// the chain's end, which becomes a retained surface
/// for the next frame. A pass nothing later reads and
/// a depth store supersedes pays no copy.
pub fn chain_retains(passes: &[PassFacts]) -> Vec<bool> {
    // Standing at the end: a depth store overlapping a
    // surface ends its standing, the final composite
    // excepted.
    let mut standing = vec![true; passes.len()];
    let mut ranges: Vec<(u32, u64)> = Vec::with_capacity(passes.len());
    let final_at = final_colour(passes);
    for (index, pass) in passes.iter().enumerate() {
        match pass.target {
            Some(target) => ranges.push((target.key.addr, target.key.bytes())),
            None => ranges.push((0, 0)),
        }
        let keep = final_at.filter(|final_at| index >= *final_at);
        if let Some(store_ranges) = pass.depth_store_ranges {
            let mut live: Vec<bool> = standing[..ranges.len()].to_vec();
            for (addr, range) in store_ranges {
                mark_superseded(&ranges, &mut live, addr, range, keep);
            }
            standing[..ranges.len()].copy_from_slice(&live);
        }
    }
    passes
        .iter()
        .enumerate()
        .map(|(index, pass)| {
            let Some(target) = pass.target else {
                return false;
            };
            if standing[index] {
                return true;
            }
            let range = target.key.bytes();
            passes[index + 1..].iter().any(|later| {
                later.target.is_some_and(|t| {
                    t.key == target.key
                        || GuestRange::new(t.key.addr, t.key.bytes())
                            .overlaps(GuestRange::new(target.key.addr, range))
                }) || later.reads.iter().any(|&(addr, bytes)| {
                    GuestRange::new(addr, bytes).overlaps(GuestRange::new(target.key.addr, range))
                })
            })
        })
        .collect()
}

/// The decoded seam a descriptor stands on, where the
/// direct judgement must tell the two eight-byte seams
/// apart: a raw64 surface binds through the view its
/// own word spelling names, never the other.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Seam {
    Byte,
    Half,
    FloatPair,
}

/// One bound descriptor as the sampled judgements read
/// it. The seam and payload facts are spelled by the
/// texture slice; what stands here is what a retained
/// answer must prove.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SampleDescriptor {
    pub addr: u32,
    pub width: u32,
    pub height: u32,
    pub faces: u32,
    pub compressed: bool,
    pub planar_yuv: bool,
    /// The raw payload spells the identity linear layout.
    pub raw_identity: bool,
    /// The descriptor spelling is one reconstruction and
    /// direct binding honour.
    pub supported: bool,
    pub row_bytes: u32,
    pub base_format: u32,
    /// The swizzle selector the descriptor routes by.
    pub selector: u32,
    /// Decoded bytes a texel of the seam it stands on.
    pub seam_bytes: usize,
    pub seam: Seam,
    pub gamma: bool,
    /// A generated mip chain stands over the surface.
    pub mips: bool,
    /// A guest float chain stands over the surface.
    pub float_chain: bool,
    /// The guest bytes at the address are unwritten, so
    /// a retained surface may claim them.
    pub guest_unwritten: bool,
    /// A colour surface stands at the descriptor's
    /// base, or one a depth store superseded in this
    /// chain claimed its bytes: the crossing anchors
    /// on colour even where no standing colour byte
    /// touches its tight rows.
    pub colour_anchored: bool,
}

/// A surface's guest geometry, where its format has an
/// established layout the attachment encodes into.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SurfaceGeometry {
    pub key: ColourKey,
    pub kind: ColourKind,
    pub guest_bpp: usize,
    pub pitch: u128,
    pub tight: u128,
}

impl SurfaceGeometry {
    pub fn new(key: ColourKey) -> Option<Self> {
        let kind = key.kind();
        let guest_bpp = guest_bytes_per_pixel(key.format)?;
        if key.width == 0 || key.height == 0 || !encode_supported(kind, key.format) {
            return None;
        }
        Some(Self {
            key,
            kind,
            guest_bpp,
            pitch: key.pitch_px() as u128 * guest_bpp as u128,
            tight: key.width as u128 * guest_bpp as u128,
        })
    }

    pub fn span(self) -> u128 {
        self.pitch * self.key.height as u128
    }
}

/// The descriptor's tight rows as the arithmetic
/// progression they are, where the descriptor is a
/// spelling reconstruction can honour at all: base,
/// pitch, tight width and height stand as scalars and
/// each surface's geometry derives from its key where
/// judged, so no row or geometry list allocates a
/// judgement, as the reference shape holds its
/// surface state in its cache instead of gathering it
/// afresh. Coverage is judged separately. Written
/// guest bytes do not refuse: the surfaces are ones an
/// earlier pass rendered, so the chain proves which
/// surface the address names and the guest bytes are a
/// previous frame's writeback, stale by construction.
/// A sample only a retained surface answers still
/// needs the unwritten witness, and its caller
/// enforces it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OverlayShape {
    pub desc_bpp: usize,
    pub addr: u32,
    pub height: u32,
    pub row_bytes: u32,
    pub tight_row: u128,
    /// Starts at a surface's base or within the alias
    /// slack past it. Past the slack only tight-row
    /// coverage answers.
    pub anchored: bool,
    /// The guest bytes stand unwritten, so pitch
    /// padding and the row past a surface's end answer
    /// zero. Without that witness those bytes may hold
    /// guest data and no grace covers them.
    pub grace_zero: bool,
}

impl OverlayShape {
    /// The descriptor's tight rows whole, generated
    /// where walked.
    pub fn rows(self) -> RowIntervals {
        RowIntervals::full(
            u128::from(self.addr),
            u128::from(self.row_bytes),
            self.tight_row,
            self.height,
        )
    }
}

pub fn overlay_shape(
    descriptor: &SampleDescriptor,
    surfaces: &[ColourKey],
) -> Option<OverlayShape> {
    let desc_bpp = descriptor_bytes(descriptor.base_format)?;
    let tight_row = descriptor.width as u128 * desc_bpp as u128;
    if descriptor.width == 0
        || descriptor.height == 0
        || descriptor.faces != 1
        || descriptor.compressed
        || descriptor.planar_yuv
        || !descriptor.raw_identity
        || !descriptor.supported
        || (descriptor.row_bytes as u128) < tight_row
        || descriptor.width as u128 * descriptor.height as u128 * descriptor.seam_bytes as u128
            > MAX_RECON_BYTES as u128
        || descriptor.height as usize > MAX_INTERVALS
    {
        return None;
    }
    // The descriptor starts at a surface's base or within
    // the alias slack past it, the witness that it names
    // that allocation and not a recycled one beside it.
    let anchored = surfaces.iter().any(|&key| {
        SurfaceGeometry::new(key).is_some()
            && descriptor.addr >= key.addr
            && descriptor.addr - key.addr <= ANCHOR_SLACK
    });
    Some(OverlayShape {
        desc_bpp,
        addr: descriptor.addr,
        height: descriptor.height,
        row_bytes: descriptor.row_bytes,
        tight_row,
        anchored,
        grace_zero: descriptor.guest_unwritten,
    })
}

/// One pitched row set as a cursor over its arithmetic
/// progression: `(start, end, row)` intervals generated
/// where walked, never gathered into a list a
/// judgement. `count` is the row range the budget
/// priced whole, an upper bound on the intervals the
/// span filter yields.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowIntervals {
    base: u128,
    pitch: u128,
    width: u128,
    next: u128,
    end: u128,
    lo: u128,
    hi: u128,
    count: usize,
}

impl RowIntervals {
    /// Every row of one pitched set whole.
    pub(super) fn full(base: u128, pitch: u128, width: u128, height: u32) -> Self {
        Self {
            base,
            pitch,
            width,
            next: 0,
            end: u128::from(height),
            lo: 0,
            hi: u128::MAX,
            count: height as usize,
        }
    }

    fn empty() -> Self {
        Self::full(0, 0, 0, 0)
    }

    /// The first row's start, or 0 where no row stands.
    pub(super) fn lo(self) -> u128 {
        if self.count == 0 { 0 } else { self.base }
    }

    /// The last row's end, or 0 where no row stands.
    /// Only a full row set answers it whole; a filtered
    /// set's span stands in its `lo` and `hi` bounds.
    pub(super) fn hi(self) -> u128 {
        if self.count == 0 {
            0
        } else {
            self.base + (self.end - 1) * self.pitch + self.width
        }
    }

    /// The row range the budget priced whole.
    pub(super) fn count(self) -> usize {
        self.count
    }
}

impl Iterator for RowIntervals {
    type Item = (u128, u128, u32);

    fn next(&mut self) -> Option<Self::Item> {
        while self.next < self.end {
            let y = self.next;
            self.next += 1;
            let start = self.base + y * self.pitch;
            if start < self.hi && start + self.width > self.lo {
                return Some((start, start + self.width, y as u32));
            }
        }
        None
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (0, Some(self.count))
    }
}

/// The row intervals of one pitched surface intersecting
/// `[lo, hi)`, as `(start, end, row)`, or `None` past
/// the interval budget. Only rows the span can touch
/// are enumerated, however tall the surface declares
/// itself, and they generate where walked instead of
/// standing in a list a judgement.
pub fn row_intervals(
    base: u128,
    pitch: u128,
    width: u128,
    height: u32,
    lo: u128,
    hi: u128,
    budget: &mut usize,
) -> Option<RowIntervals> {
    if width == 0 || pitch == 0 || height == 0 || hi <= base {
        return Some(RowIntervals::empty());
    }
    let first = lo.saturating_sub(base + width - 1) / pitch;
    let end = (((hi - 1 - base) / pitch) + 1).min(height as u128);
    if end <= first {
        return Some(RowIntervals::empty());
    }
    let count = usize::try_from(end - first).ok()?;
    *budget = budget.checked_sub(count)?;
    Some(RowIntervals {
        base,
        pitch,
        width,
        next: first,
        end,
        lo,
        hi,
        count,
    })
}

/// Whether two sorted row-interval sets share a byte,
/// walked by two cursors where they stand.
pub fn intervals_intersect(mut a: RowIntervals, mut b: RowIntervals) -> bool {
    let (mut left, mut right) = (a.next(), b.next());
    while let (Some(x), Some(y)) = (left, right) {
        if x.0 < y.1 && y.0 < x.1 {
            return true;
        }
        if x.1 <= y.1 {
            left = a.next();
        } else {
            right = b.next();
        }
    }
    false
}

/// One surface's tight-row intervals over the
/// descriptor's span. A surface with no established
/// layout is priced at four bytes a pixel, as the chain
/// prices its range, so its rows still claim the bytes
/// it may have written.
pub fn tight_intervals(
    key: &ColourKey,
    geometry: Option<&SurfaceGeometry>,
    lo: u128,
    hi: u128,
    budget: &mut usize,
) -> Option<RowIntervals> {
    let (pitch, tight) = match geometry {
        Some(geometry) => (geometry.pitch, geometry.tight),
        None => {
            let bpp = guest_bytes_per_pixel(key.format).unwrap_or(4) as u128;
            (key.pitch_px() as u128 * bpp, key.width as u128 * bpp)
        }
    };
    row_intervals(key.addr as u128, pitch, tight, key.height, lo, hi, budget)
}

/// The one cover list a coverage judgement still
/// gathers - the surfaces' tight and grace intervals
/// sorted and merged whole - standing empty in a shell
/// across scenes instead of allocating a judgement, as
/// the reference shape holds its surface state in its
/// cache instead of gathering it afresh. Past its cap
/// a returned shell drops instead of standing.
#[derive(Clone, Debug, Default)]
pub(crate) struct RowCoverScratch {
    covered: Vec<(u128, u128)>,
}

/// Whether the overlay of `surfaces`, in pass order,
/// covers every tight row of the descriptor: each byte
/// is a surface's tight-row byte, or - only for a
/// slack-anchored descriptor - zero in a surface's
/// pitch padding or the one guest row past its end. A
/// surface whose layout reconstruction cannot encode
/// refuses the spelling where its rows touch the
/// descriptor's, whatever covers the rest: those bytes
/// are its, in a form nothing here reads. The row sets
/// generate where walked and the covered intervals
/// merge in the standing shell in place, so no merged
/// list stands beside them.
pub fn overlay_covers(
    shape: &OverlayShape,
    surfaces: &[ColourKey],
    extra: &[(u128, u128)],
) -> bool {
    overlay_covers_scratch(
        shape,
        surfaces,
        extra,
        &mut RowCoverScratch::default(),
        &mut PlanListPricing::default(),
    )
}

/// [`overlay_covers`] gathering its covered intervals
/// into the standing `scratch` shell whole and pricing
/// that one list into `pricing`.
pub(super) fn overlay_covers_scratch(
    shape: &OverlayShape,
    surfaces: &[ColourKey],
    extra: &[(u128, u128)],
    scratch: &mut RowCoverScratch,
    pricing: &mut PlanListPricing,
) -> bool {
    debug_assert!(scratch.covered.is_empty());
    let mut rows = shape.rows();
    let (lo, hi) = (rows.lo(), rows.hi());
    // Price the judgement whole first - budget,
    // unspellable touch and the covered count - so a
    // refusal allocates nothing and the shell reserves
    // its exact upper bound once instead of growing
    // through its doublings a judgement.
    let mut budget = MAX_INTERVALS - shape.height as usize;
    let mut needed = extra.len();
    for key in surfaces {
        let geometry = SurfaceGeometry::new(*key);
        let Some(tight) = tight_intervals(key, geometry.as_ref(), lo, hi, &mut budget) else {
            return false;
        };
        let Some(geometry) = geometry else {
            if intervals_intersect(tight, rows) {
                return false;
            }
            continue;
        };
        needed += tight.count();
        if !shape.anchored || !shape.grace_zero {
            continue;
        }
        if geometry.pitch > geometry.tight {
            let Some(padding) = row_intervals(
                key.addr as u128 + geometry.tight,
                geometry.pitch,
                geometry.pitch - geometry.tight,
                key.height,
                lo,
                hi,
                &mut budget,
            ) else {
                return false;
            };
            needed += padding.count();
        }
        let past_end = key.addr as u128 + geometry.span();
        if past_end < hi && past_end + geometry.pitch > lo {
            needed += 1;
        }
    }
    let covered = &mut scratch.covered;
    let stood = covered.capacity();
    pricing.reserve(covered, needed);
    let mut budget = MAX_INTERVALS - shape.height as usize;
    for key in surfaces {
        let geometry = SurfaceGeometry::new(*key);
        let Some(tight) = tight_intervals(key, geometry.as_ref(), lo, hi, &mut budget) else {
            covered.clear();
            return false;
        };
        let Some(geometry) = geometry else {
            continue;
        };
        covered.extend(tight.map(|(start, end, _)| (start, end)));
        if !shape.anchored || !shape.grace_zero {
            continue;
        }
        // The zero grace: pitch padding, and one guest row
        // past the surface's end.
        if geometry.pitch > geometry.tight {
            let Some(padding) = row_intervals(
                key.addr as u128 + geometry.tight,
                geometry.pitch,
                geometry.pitch - geometry.tight,
                key.height,
                lo,
                hi,
                &mut budget,
            ) else {
                covered.clear();
                return false;
            };
            covered.extend(padding.map(|(start, end, _)| (start, end)));
        }
        let past_end = key.addr as u128 + geometry.span();
        if past_end < hi && past_end + geometry.pitch > lo {
            covered.push((past_end, past_end + geometry.pitch));
        }
    }
    // Bytes a plane writer wrote last and the mixed
    // reconstruction injects cover as tight rows do.
    covered.extend_from_slice(extra);
    covered.sort_unstable();
    // Merge in place: the write cursor never passes the
    // read cursor, so no second list stands beside it.
    let mut merged = 0usize;
    for read in 0..covered.len() {
        let interval = covered[read];
        if merged > 0 && interval.0 <= covered[merged - 1].1 {
            covered[merged - 1].1 = covered[merged - 1].1.max(interval.1);
        } else {
            covered[merged] = interval;
            merged += 1;
        }
    }
    covered.truncate(merged);
    let mut at = 0;
    let covers = rows.all(|(start, end, _)| {
        while at < covered.len() && covered[at].1 <= start {
            at += 1;
        }
        at < covered.len() && covered[at].0 <= start && covered[at].1 >= end
    });
    if needed > 0 {
        pricing.stood(covered, stood);
    }
    covered.clear();
    if covered.capacity() > 16384 {
        *covered = Vec::new();
    }
    covers
}

/// The descriptor's tight-row shape - tight width and
/// pitch - where its format is a byte space at all; a
/// format reconstruction cannot honour is priced at its
/// seam width, so a claim on its bytes is never
/// understated.
fn descriptor_row_shape(descriptor: &SampleDescriptor) -> Option<(u128, u128)> {
    if descriptor.width == 0 || descriptor.height == 0 || descriptor.height as usize > MAX_INTERVALS
    {
        return None;
    }
    let tight = descriptor.width as u128
        * descriptor_bytes(descriptor.base_format).unwrap_or(descriptor.seam_bytes) as u128;
    // The rows sit at the descriptor's own pitch, even a
    // pitch under the tight row: those are the bytes it
    // reads, overlapping or not.
    Some((tight, descriptor.row_bytes as u128))
}

/// Whether the descriptor's tight rows share a byte
/// with `[addr, addr + bytes)`. A descriptor too tall
/// to walk answers yes: a claim is never waved through
/// on size. The rows are an arithmetic progression, so
/// the judgement prices the row range whole and walks
/// none of them.
pub fn descriptor_tight_intersects_range(
    descriptor: &SampleDescriptor,
    addr: u32,
    bytes: u64,
) -> bool {
    if addr == 0 || bytes == 0 {
        return false;
    }
    let Some((tight, pitch)) = descriptor_row_shape(descriptor) else {
        return descriptor.width > 0 && descriptor.height > 0;
    };
    let (lo, hi) = (addr as u128, addr as u128 + bytes as u128);
    let base = descriptor.addr as u128;
    if pitch == 0 {
        return base < hi && lo < base + tight;
    }
    if hi <= base {
        return false;
    }
    let last = ((hi - 1 - base) / pitch).min(descriptor.height as u128 - 1);
    let first = if lo < base + tight {
        0
    } else {
        (lo - tight - base) / pitch + 1
    };
    first <= last
}

/// Whether a surface's tight rows share a byte with
/// the descriptor's tight rows.
pub fn surface_tight_intersects_descriptor(descriptor: &SampleDescriptor, key: &ColourKey) -> bool {
    let Some((tight, pitch)) = descriptor_row_shape(descriptor) else {
        return descriptor.width > 0 && descriptor.height > 0;
    };
    let rows = RowIntervals::full(u128::from(descriptor.addr), pitch, tight, descriptor.height);
    let (lo, hi) = (rows.lo(), rows.hi());
    let geometry = SurfaceGeometry::new(*key);
    let mut budget = MAX_INTERVALS;
    match tight_intervals(key, geometry.as_ref(), lo, hi, &mut budget) {
        // Past the interval budget the answer is yes
        // rather than a walk.
        None => true,
        Some(intervals) => intervals_intersect(intervals, rows),
    }
}

/// One writer of the guest byte space, in pass order: a
/// standing colour surface by its index among the
/// overlay's surfaces, or a drawn pass's planes. A
/// plane writer is injectable only where it carries its
/// guest form and stands retained in the chain;
/// otherwise it stands by its spans alone, and a byte
/// it wrote last refuses however exactly colour covers
/// the rest.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ByteWriter {
    Colour(usize),
    Plane {
        ranges: [(u32, u64); 2],
        writer: Option<PlaneWriter>,
    },
}

/// One drawn pass's planes as the mixed judgement reads
/// them: the guest form decides each plane's sample
/// width, and a tiled writer injects its origin segment
/// alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PlaneWriter {
    pub depth_addr: u32,
    pub stencil_addr: u32,
    pub width: u32,
    pub height: u32,
    pub stride_samples: u32,
    pub guest_format: u32,
    pub tiled: bool,
}

/// Samples in a tiled plane's first tile row: the
/// segment a tiled writer injects, and the whole of
/// what it spells exact.
pub const TILED_ORIGIN_SAMPLES: u32 = 32;

impl PlaneWriter {
    /// Guest bytes a depth sample holds, zero where the
    /// surface is stencil alone.
    pub fn depth_sample_bytes(self) -> usize {
        match self.guest_format {
            0x0002_2000 => 0,
            0x0244_4000 => 2,
            _ => 4,
        }
    }

    /// Whether a separate stencil plane stands beside
    /// the depth plane. Packed S8D24 holds its stencil
    /// in the depth word; DF32 and D16 write none.
    pub fn has_stencil_plane(self) -> bool {
        matches!(self.guest_format, 0x0002_2000 | 0x0006_6000 | 0x000E_E000)
    }

    /// Guest bytes at the named plane's base a tiled
    /// writer injects: its first tile row, where guest
    /// offset, tight offset and row 0 all spell the same
    /// bytes. A linear writer injects its whole tight
    /// rows and answers `None` here.
    pub fn tiled_origin_bytes(self, stencil: bool) -> Option<usize> {
        if !self.tiled {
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
    /// intersects, padding included.
    pub fn ranges(self) -> [(u32, u64); 2] {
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

/// One plane's bytes landing in the descriptor's guest
/// rows: `(row offset, plane tight offset, length)`
/// segments, in the order the reverse walk found them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlaneInjection {
    pub writer: PlaneWriter,
    pub stencil: bool,
    pub segments: Vec<(usize, usize, usize)>,
}

/// One colour surface's bytes landing in the
/// descriptor's guest rows where a blocked writer
/// stands in the byte space: only the bytes this
/// surface wrote last, so a blocked byte over it
/// stands on the zero base instead of painting the
/// colour it replaced. Segments spell as a plane
/// injection's do.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ColourInjection {
    pub key: ColourKey,
    pub segments: Vec<(usize, usize, usize)>,
}

/// A descriptor's mixed reconstruction, judged whole:
/// the plane bytes to inject over the colour overlay.
/// Empty where the overlay alone is exact and every
/// plane byte a later colour write overwrote. Where
/// an unwritten descriptor's byte space stands short
/// of exact cover - a plane's stride padding, a
/// blocked writer's bytes, a tail nothing wrote -
/// `zero_completion` stands and those bytes answer
/// zero over the base instead of refusing the chain:
/// the guest bytes there stand uniform, so no writer
/// the reconstruction cannot spell is being guessed
/// at, and every byte a writer did spell stands
/// exact. `colour` then carries the latest-writer
/// colour segments where a blocked writer stands, so
/// no earlier colour paints over its bytes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MixedPlan {
    pub injections: Vec<PlaneInjection>,
    pub colour: Vec<ColourInjection>,
    pub zero_completion: bool,
}

/// One planning fill's list pricing whole: the
/// allocation events and allocated capacity bytes
/// its pushes and reserves stood, and the lists a
/// standing shell answered with no growth beside
/// them, as the recorder's summary counts them.
/// The extraction judgement fills its overlay
/// lists under the same pricing whole, counted
/// beside it in the summary's overlay counts, and
/// the mixed judgement's inner lists under it in
/// the summary's mixed list counts, and the row and
/// cover temporaries beside them under it in the
/// summary's row cover counts: the row sets generate
/// where walked and the one covered list stands in a
/// shell, so only that shell and a cover fallback
/// past its standing spelling allocate beside them.
#[derive(Clone, Copy, Default)]
pub(crate) struct PlanListPricing {
    pub(super) allocs: u64,
    pub(super) bytes: u64,
    pub(super) reused: u64,
}

impl PlanListPricing {
    /// Push one entry whole, pricing the allocation
    /// where the list grows past its standing
    /// capacity.
    pub(super) fn push<T>(&mut self, list: &mut Vec<T>, entry: T) {
        let stood = list.capacity();
        list.push(entry);
        if list.capacity() != stood {
            self.allocs += 1;
            self.bytes += (list.capacity() * std::mem::size_of::<T>()) as u64;
        }
    }

    /// Reserve `needed` entries whole, pricing the
    /// one exact allocation where the standing
    /// capacity falls short.
    pub(super) fn reserve<T>(&mut self, list: &mut Vec<T>, needed: usize) {
        if list.capacity() < needed {
            list.reserve_exact(needed - list.len());
            self.allocs += 1;
            self.bytes += (list.capacity() * std::mem::size_of::<T>()) as u64;
        }
    }

    /// Price one list a fallback spelling allocated
    /// whole at its standing capacity.
    pub(super) fn note_alloc<T>(&mut self, capacity: usize) {
        if capacity > 0 {
            self.allocs += 1;
            self.bytes += (capacity * std::mem::size_of::<T>()) as u64;
        }
    }

    /// Count one list a standing shell answered
    /// whole: it stood at capacity before the fill
    /// and stands there after it, no allocation
    /// between them.
    pub(super) fn stood<T>(&mut self, list: &Vec<T>, before: usize) {
        if before > 0 && list.capacity() == before {
            self.reused += 1;
        }
    }
}

/// One writer's bytes clipped to the descriptor's tight
/// rows: guest interval, offset in the descriptor's
/// guest rows, offset in the writer's tight rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WriterSegment {
    pub start: u128,
    pub end: u128,
    pub dst: usize,
    pub src: usize,
}

/// Clip sorted writer row intervals `(start, end, row)`
/// of tight width `tight` to the descriptor's rows,
/// into the caller's empty shell whole. Both row sets
/// walk by cursor where they stand; `interval_count`
/// is the writer range the budget priced whole.
pub(super) fn clip_to_rows(
    mut intervals: impl Iterator<Item = (u128, u128, u32)>,
    interval_count: usize,
    tight: u128,
    shape: &OverlayShape,
    desc_tight: usize,
    segments: &mut Vec<WriterSegment>,
    pricing: &mut PlanListPricing,
) -> Option<()> {
    debug_assert!(segments.is_empty());
    // The meeting segments stand at the smaller row
    // count whole where the shell falls short of it:
    // one exact reserve instead of growth doublings
    // beside it, and a diagonal spelling past it
    // grows counted whole.
    pricing.reserve(segments, interval_count.min(shape.height as usize));
    let mut rows = shape.rows();
    let (mut interval, mut row) = (intervals.next(), rows.next());
    while let (Some(x), Some(y)) = (interval, row) {
        let (start, end) = (x.0.max(y.0), x.1.min(y.1));
        if start < end {
            pricing.push(
                segments,
                WriterSegment {
                    start,
                    end,
                    dst: y.2 as usize * desc_tight + usize::try_from(start - y.0).ok()?,
                    src: x.2 as usize * usize::try_from(tight).ok()?
                        + usize::try_from(start - x.0).ok()?,
                },
            );
        }
        if x.1 <= y.1 {
            interval = intervals.next();
        } else {
            row = rows.next();
        }
    }
    Some(())
}

/// What one writer's clipped segments answer in the
/// reverse walk: colour cover, plane bytes to inject,
/// or a span nothing spells.
enum MixedKind {
    Colour(usize),
    Inject(PlaneWriter, bool),
    Blocked,
}

/// The mixed judgement's inner list shells standing
/// across scenes whole: the ordered writer list and
/// the segment shell inside each entry, the claimed
/// and injected interval lists the reverse walk
/// spells, and the plan's injection list with the
/// segment shell inside each injection beside it, as
/// the reference shape holds its surface state in its
/// cache instead of gathering it afresh. Every shell
/// stands empty between judgements; a plan's
/// injections return here once planning copied their
/// segments out whole, and a shell past its cap drops
/// instead of standing.
#[derive(Default)]
pub(super) struct MixedScratch {
    ordered: Vec<(MixedKind, Vec<WriterSegment>)>,
    segment_shells: Vec<Vec<WriterSegment>>,
    claimed: Vec<(u128, u128)>,
    injected: Vec<(u128, u128)>,
    injections: Vec<PlaneInjection>,
    colour: Vec<ColourInjection>,
    injection_segments: Vec<Vec<(usize, usize, usize)>>,
    /// The standing capacity each injection's segment
    /// shell was taken at, beside the injections it
    /// prices whole.
    injection_caps: Vec<usize>,
}

impl MixedScratch {
    /// The widest standing writer segment shell whole,
    /// empty, or a fresh list where none stands.
    fn take_segment(&mut self) -> Vec<WriterSegment> {
        let widest = self
            .segment_shells
            .iter()
            .enumerate()
            .max_by_key(|(_, shell)| shell.capacity())
            .map(|(at, _)| at);
        widest
            .map(|at| self.segment_shells.swap_remove(at))
            .unwrap_or_default()
    }

    /// Return one writer segment shell empty whole,
    /// under its caps.
    fn return_segment(&mut self, mut shell: Vec<WriterSegment>) {
        shell.clear();
        if shell.capacity() <= 4096 && self.segment_shells.len() < 64 {
            self.segment_shells.push(shell);
        }
    }

    /// The widest standing injection segment shell
    /// whole, empty, or a fresh list where none stands.
    fn take_injection_segment(&mut self) -> Vec<(usize, usize, usize)> {
        let widest = self
            .injection_segments
            .iter()
            .enumerate()
            .max_by_key(|(_, shell)| shell.capacity())
            .map(|(at, _)| at);
        widest
            .map(|at| self.injection_segments.swap_remove(at))
            .unwrap_or_default()
    }

    /// Return a plan's injections empty whole once
    /// planning copied their segments out: each
    /// segment shell stands in its pool under its caps
    /// and the injection shell stands beside them.
    pub(super) fn return_injections(&mut self, mut injections: Vec<PlaneInjection>) {
        for injection in injections.drain(..) {
            let mut shell = injection.segments;
            shell.clear();
            if shell.capacity() <= 4096 && self.injection_segments.len() < 64 {
                self.injection_segments.push(shell);
            }
        }
        if injections.capacity() <= 64 && injections.capacity() >= self.injections.capacity() {
            self.injections = injections;
        }
    }

    /// Return a plan's colour segments empty whole
    /// once planning copied them out, as its
    /// injections return beside them.
    pub(super) fn return_colour(&mut self, mut colour: Vec<ColourInjection>) {
        for entry in colour.drain(..) {
            let mut shell = entry.segments;
            shell.clear();
            if shell.capacity() <= 4096 && self.injection_segments.len() < 64 {
                self.injection_segments.push(shell);
            }
        }
        if colour.capacity() <= 64 && colour.capacity() >= self.colour.capacity() {
            self.colour = colour;
        }
    }

    /// Stand every list one judgement filled empty
    /// again whole, whatever it answered: the ordered
    /// entries' segment shells return to their pool,
    /// and the ordered, claimed and injected shells
    /// stand under their caps beside them. Injections
    /// a plan took stand outside here and return
    /// through [`Self::return_injections`]; injections
    /// a refused judgement left return the same way.
    fn recycle(&mut self, work: &mut MixedWork) {
        for (_, segments) in work.ordered.drain(..) {
            self.return_segment(segments);
        }
        if work.ordered.capacity() > 512 {
            work.ordered = Vec::new();
        }
        self.ordered = std::mem::take(&mut work.ordered);
        work.claimed.clear();
        if work.claimed.capacity() > 16384 {
            work.claimed = Vec::new();
        }
        self.claimed = std::mem::take(&mut work.claimed);
        work.injected.clear();
        if work.injected.capacity() > 16384 {
            work.injected = Vec::new();
        }
        self.injected = std::mem::take(&mut work.injected);
        let injections = std::mem::take(&mut work.injections);
        self.return_injections(injections);
        let colour = std::mem::take(&mut work.colour);
        self.return_colour(colour);
        work.injection_caps.clear();
        self.injection_caps = std::mem::take(&mut work.injection_caps);
    }
}

/// One mixed judgement's inner lists whole, taken
/// from the standing shells and recycled into them
/// whatever the judgement answers.
#[derive(Default)]
struct MixedWork {
    ordered: Vec<(MixedKind, Vec<WriterSegment>)>,
    claimed: Vec<(u128, u128)>,
    injected: Vec<(u128, u128)>,
    injections: Vec<PlaneInjection>,
    colour: Vec<ColourInjection>,
    injection_caps: Vec<usize>,
}

/// Whether any byte of `segment` stands outside the
/// sorted merged `claimed` intervals whole: the byte
/// a blocked writer wrote last, judged in place with
/// no piece list beside it.
fn segment_unclaimed(segment: &WriterSegment, claimed: &[(u128, u128)]) -> bool {
    let mut at = segment.start;
    for &(start, end) in claimed {
        if end <= at {
            continue;
        }
        if start >= segment.end {
            break;
        }
        if start > at {
            return true;
        }
        at = at.max(end);
        if at >= segment.end {
            return false;
        }
    }
    at < segment.end
}

/// Sort `claimed` and merge its intervals in place
/// whole, the merged list standing in the same shell
/// with no second list beside it.
fn merge_claimed(claimed: &mut Vec<(u128, u128)>) {
    claimed.sort_unstable();
    if claimed.is_empty() {
        return;
    }
    let mut write = 0;
    for read in 1..claimed.len() {
        let interval = claimed[read];
        if interval.0 <= claimed[write].1 {
            claimed[write].1 = claimed[write].1.max(interval.1);
        } else {
            write += 1;
            claimed[write] = interval;
        }
    }
    claimed.truncate(write + 1);
}

/// The unclaimed pieces of `segment` against the
/// sorted merged `claimed` intervals, in guest order
/// whole: the bytes this writer wrote last.
fn for_each_unclaimed_piece(
    segment: &WriterSegment,
    claimed: &[(u128, u128)],
    mut piece: impl FnMut(u128, u128) -> Result<(), MixedRefusal>,
) -> Result<(), MixedRefusal> {
    let mut from = segment.start;
    let mut claimed_at = 0;
    loop {
        let mut found = None;
        while claimed_at < claimed.len() {
            let (start, end) = claimed[claimed_at];
            if end <= from {
                claimed_at += 1;
                continue;
            }
            if start >= segment.end {
                break;
            }
            if start > from {
                found = Some((from, start.min(segment.end)));
                from = end;
                break;
            }
            from = from.max(end);
            claimed_at += 1;
            if from >= segment.end {
                break;
            }
        }
        if found.is_none() && from < segment.end {
            found = Some((from, segment.end));
            from = segment.end;
        }
        let Some((start, end)) = found else {
            return Ok(());
        };
        piece(start, end)?;
    }
}

/// Judge `descriptor` against the mixed byte space
/// `writers` left in pass order over the overlay's
/// `surfaces`: exact where every tight byte is covered
/// by a colour tight row, the anchored zero grace, or
/// a plane byte the plan injects, and the latest writer
/// of every byte is one the reconstruction can spell.
/// Where a colour-anchored descriptor's guest bytes
/// stand unwritten - uniform under every writer - a
/// byte a non-injectable plane wrote last and a byte
/// nothing covers stand on the zero base instead of
/// refusing the chain whole, as the plan's
/// `zero_completion` spells; written guest bytes and
/// a descriptor no colour byte touches keep refusing
/// those shapes, since their uncovered bytes hold
/// data no zero may stand for or name a plane
/// reinterpretation no colour crossing anchors, and
/// an intersection past the cap refuses either way. A linear
/// plane's stride padding is no writer's byte: the
/// store lands tight rows there, so a descriptor byte
/// in the padding keeps the earlier writer or grace it
/// already had. A tiled plane injects its origin
/// segment alone and blocks the rest of its span.
/// Why a mixed crossing refused, named so a phone
/// log splits blocked writers from coverage and caps
/// instead of one detail for every shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MixedRefusal {
    Shape,
    Blocked,
    Cap,
    NoColour,
    Coverage,
}

impl MixedRefusal {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Shape => "shape",
            Self::Blocked => "blocked-writer",
            Self::Cap => "cap",
            Self::NoColour => "no-colour-byte",
            Self::Coverage => "coverage-short",
        }
    }
}

pub fn mixed_overlay_plan(
    descriptor: &SampleDescriptor,
    surfaces: &[ColourKey],
    writers: &[ByteWriter],
) -> Option<(MixedPlan, OverlayShape)> {
    mixed_overlay_plan_scratch(
        descriptor,
        surfaces,
        writers,
        &mut MixedScratch::default(),
        &mut PlanListPricing::default(),
        &mut RowCoverScratch::default(),
        &mut PlanListPricing::default(),
    )
    .ok()
}

/// [`mixed_overlay_plan`] spelling its inner lists
/// into the standing `scratch` shells whole and
/// pricing them into `pricing`, its final coverage
/// gathering into the standing `row_cover` shell
/// priced into `row_cover_pricing` beside them: the ordered writers
/// and their segment shells, the claimed and injected
/// intervals and the plan's injections beside them
/// answer a later judgement of the same shape with
/// no allocation, and the unclaimed pieces a segment
/// stands in are judged in place with no piece list
/// a segment beside them.
pub(super) fn mixed_overlay_plan_scratch(
    descriptor: &SampleDescriptor,
    surfaces: &[ColourKey],
    writers: &[ByteWriter],
    scratch: &mut MixedScratch,
    pricing: &mut PlanListPricing,
    row_cover: &mut RowCoverScratch,
    row_cover_pricing: &mut PlanListPricing,
) -> Result<(MixedPlan, OverlayShape), MixedRefusal> {
    let mut work = MixedWork {
        ordered: std::mem::take(&mut scratch.ordered),
        claimed: std::mem::take(&mut scratch.claimed),
        injected: std::mem::take(&mut scratch.injected),
        injections: std::mem::take(&mut scratch.injections),
        colour: std::mem::take(&mut scratch.colour),
        injection_caps: std::mem::take(&mut scratch.injection_caps),
    };
    let judged = mixed_judgement(
        descriptor,
        surfaces,
        writers,
        scratch,
        &mut work,
        pricing,
        row_cover,
        row_cover_pricing,
    );
    scratch.recycle(&mut work);
    judged
}

/// The mixed judgement whole over `work`'s lists, as
/// [`mixed_overlay_plan_scratch`] spells it.
fn mixed_judgement(
    descriptor: &SampleDescriptor,
    surfaces: &[ColourKey],
    writers: &[ByteWriter],
    scratch: &mut MixedScratch,
    work: &mut MixedWork,
    pricing: &mut PlanListPricing,
    row_cover: &mut RowCoverScratch,
    row_cover_pricing: &mut PlanListPricing,
) -> Result<(MixedPlan, OverlayShape), MixedRefusal> {
    let shape = overlay_shape(descriptor, surfaces).ok_or(MixedRefusal::Shape)?;
    let desc_tight = descriptor.width as usize * shape.desc_bpp;
    let rows = shape.rows();
    let (lo, hi) = (rows.lo(), rows.hi());
    let mut budget = MAX_INTERVALS - shape.height as usize;
    let ordered_stood = work.ordered.capacity();
    let claimed_stood = work.claimed.capacity();
    let injected_stood = work.injected.capacity();
    let injections_stood = work.injections.capacity();
    let mut colour_touches = false;
    pricing.reserve(&mut work.ordered, writers.len());
    for writer in writers {
        match writer {
            ByteWriter::Colour(index) => {
                let key = surfaces.get(*index).ok_or(MixedRefusal::Shape)?;
                let geometry = SurfaceGeometry::new(*key);
                let tight = tight_intervals(key, geometry.as_ref(), lo, hi, &mut budget)
                    .ok_or(MixedRefusal::Cap)?;
                let Some(geometry) = geometry else {
                    // A surface no guest form spells
                    // blocks the bytes it wrote last
                    // where the descriptor stands
                    // unwritten, as a blocked plane
                    // does; written bytes keep the
                    // shape refusal whole.
                    if !intervals_intersect(tight, rows) {
                        continue;
                    }
                    if !descriptor.guest_unwritten {
                        return Err(MixedRefusal::Shape);
                    }
                    let mut segments = scratch.take_segment();
                    let stood = segments.capacity();
                    if clip_to_rows(
                        tight,
                        tight.count(),
                        0,
                        &shape,
                        desc_tight,
                        &mut segments,
                        pricing,
                    )
                    .is_none()
                    {
                        scratch.return_segment(segments);
                        return Err(MixedRefusal::Shape);
                    }
                    if segments.is_empty() {
                        scratch.return_segment(segments);
                    } else {
                        pricing.stood(&segments, stood);
                        pricing.push(&mut work.ordered, (MixedKind::Blocked, segments));
                    }
                    continue;
                };
                let mut segments = scratch.take_segment();
                let stood = segments.capacity();
                if clip_to_rows(
                    tight,
                    tight.count(),
                    geometry.tight,
                    &shape,
                    desc_tight,
                    &mut segments,
                    pricing,
                )
                .is_none()
                {
                    scratch.return_segment(segments);
                    return Err(MixedRefusal::Shape);
                }
                if !segments.is_empty() {
                    pricing.stood(&segments, stood);
                }
                colour_touches |= !segments.is_empty();
                pricing.push(&mut work.ordered, (MixedKind::Colour(*index), segments));
            }
            ByteWriter::Plane {
                writer: Some(plane),
                ..
            } => {
                for (stencil, addr, sample) in [
                    (false, plane.depth_addr, plane.depth_sample_bytes()),
                    (
                        true,
                        plane.stencil_addr,
                        usize::from(plane.has_stencil_plane()),
                    ),
                ] {
                    if addr == 0 || sample == 0 {
                        continue;
                    }
                    if let Some(origin) = plane.tiled_origin_bytes(stencil) {
                        let base = addr as u128;
                        let span = plane.ranges()[usize::from(stencil)].1 as u128;
                        let inject = [(base, base + origin as u128, 0)];
                        let mut segments = scratch.take_segment();
                        let stood = segments.capacity();
                        if clip_to_rows(
                            inject.into_iter(),
                            1,
                            origin as u128,
                            &shape,
                            desc_tight,
                            &mut segments,
                            pricing,
                        )
                        .is_none()
                        {
                            scratch.return_segment(segments);
                            return Err(MixedRefusal::Shape);
                        }
                        if segments.is_empty() {
                            scratch.return_segment(segments);
                        } else {
                            pricing.stood(&segments, stood);
                            pricing.push(
                                &mut work.ordered,
                                (MixedKind::Inject(*plane, stencil), segments),
                            );
                        }
                        if span > origin as u128 {
                            let blocked = [(base + origin as u128, base + span, 0)];
                            let mut segments = scratch.take_segment();
                            let stood = segments.capacity();
                            if clip_to_rows(
                                blocked.into_iter(),
                                1,
                                0,
                                &shape,
                                desc_tight,
                                &mut segments,
                                pricing,
                            )
                            .is_none()
                            {
                                scratch.return_segment(segments);
                                return Err(MixedRefusal::Shape);
                            }
                            if segments.is_empty() {
                                scratch.return_segment(segments);
                            } else {
                                pricing.stood(&segments, stood);
                                pricing.push(
                                    &mut work.ordered,
                                    (MixedKind::Blocked, segments),
                                );
                            }
                        }
                        continue;
                    }
                    let tight = plane.width as u128 * sample as u128;
                    let intervals = row_intervals(
                        addr as u128,
                        plane.stride_samples as u128 * sample as u128,
                        tight,
                        plane.height,
                        lo,
                        hi,
                        &mut budget,
                    )
                    .ok_or(MixedRefusal::Cap)?;
                    let mut segments = scratch.take_segment();
                    let stood = segments.capacity();
                    if clip_to_rows(
                        intervals,
                        intervals.count(),
                        tight,
                        &shape,
                        desc_tight,
                        &mut segments,
                        pricing,
                    )
                    .is_none()
                    {
                        scratch.return_segment(segments);
                        return Err(MixedRefusal::Shape);
                    }
                    if segments.is_empty() {
                        scratch.return_segment(segments);
                    } else {
                        pricing.stood(&segments, stood);
                        pricing.push(
                            &mut work.ordered,
                            (MixedKind::Inject(*plane, stencil), segments),
                        );
                    }
                }
            }
            ByteWriter::Plane {
                ranges,
                writer: None,
            } => {
                // No guest form or no retained surface: the
                // whole span stands as the writer, padding
                // and all, its two spans in a standing
                // array on the stack.
                let mut spans = [(0u128, 0u128, 0u32); 2];
                let mut span_count = 0;
                for &(addr, bytes) in ranges {
                    if addr != 0 && bytes > 0 {
                        spans[span_count] = (addr as u128, addr as u128 + bytes as u128, 0);
                        span_count += 1;
                    }
                }
                spans[..span_count].sort_unstable();
                let mut segments = scratch.take_segment();
                let stood = segments.capacity();
                if clip_to_rows(
                    spans[..span_count].iter().copied(),
                    span_count,
                    0,
                    &shape,
                    desc_tight,
                    &mut segments,
                    pricing,
                )
                .is_none()
                {
                    scratch.return_segment(segments);
                    return Err(MixedRefusal::Shape);
                }
                if segments.is_empty() {
                    scratch.return_segment(segments);
                } else {
                    pricing.stood(&segments, stood);
                    pricing.push(&mut work.ordered, (MixedKind::Blocked, segments));
                }
            }
        }
    }
    if !work.ordered.is_empty() {
        pricing.stood(&work.ordered, ordered_stood);
    }
    // The claimed intervals stand at the ordered
    // segments whole and the injections at the inject
    // entries beside them, reserved exact once where
    // the standing shells fall short.
    let claimed_needed: usize = work.ordered.iter().map(|(_, segments)| segments.len()).sum();
    pricing.reserve(&mut work.claimed, claimed_needed);
    let injections_needed = work
        .ordered
        .iter()
        .filter(|(kind, _)| matches!(kind, MixedKind::Inject(..)))
        .count();
    pricing.reserve(&mut work.injections, injections_needed);
    // Latest writer wins, walked in reverse: a writer's
    // segments minus the bytes a later writer already
    // claimed are the bytes it wrote last, judged piece
    // by piece in place where they stand.
    let mut total = 0usize;
    let mut segment_count = 0usize;
    let mut zero_completion = false;
    let mut blocked_latest = false;
    for at in (0..work.ordered.len()).rev() {
        match &work.ordered[at].0 {
            MixedKind::Colour(_) => {}
            MixedKind::Blocked => {
                if work.ordered[at]
                    .1
                    .iter()
                    .any(|segment| segment_unclaimed(segment, &work.claimed))
                {
                    if !descriptor.guest_unwritten
                        || !(colour_touches || descriptor.colour_anchored)
                    {
                        return Err(MixedRefusal::Blocked);
                    }
                    // The blocked bytes stand zero over
                    // the base; the colour segments
                    // below spell only what colour
                    // wrote last, so nothing earlier
                    // paints over them.
                    zero_completion = true;
                    blocked_latest = true;
                }
            }
            MixedKind::Inject(plane, stencil) => {
                let (plane, stencil) = (*plane, *stencil);
                for index in 0..work.ordered[at].1.len() {
                    let segment = work.ordered[at].1[index];
                    // The claimed list stands beside the
                    // injections the pieces fill, so the
                    // walk borrows it whole while the
                    // closure prices each piece in place.
                    let claimed = std::mem::take(&mut work.claimed);
                    let walked = for_each_unclaimed_piece(&segment, &claimed, |start, end| {
                        let len = usize::try_from(end - start).map_err(|_| MixedRefusal::Cap)?;
                        total = total.checked_add(len).ok_or(MixedRefusal::Cap)?;
                        segment_count += 1;
                        if total > MIXED_PLANE_MAX_BYTES || segment_count > MIXED_PLANE_MAX_SEGMENTS
                        {
                            return Err(MixedRefusal::Cap);
                        }
                        let offset = usize::try_from(start - segment.start).map_err(|_| MixedRefusal::Cap)?;
                        pricing.push(&mut work.injected, (start, end));
                        let entry_at = match work
                            .injections
                            .iter()
                            .position(|held| held.writer == plane && held.stencil == stencil)
                        {
                            Some(entry_at) => entry_at,
                            None => {
                                let segments = scratch.take_injection_segment();
                                work.injection_caps.push(segments.capacity());
                                pricing.push(
                                    &mut work.injections,
                                    PlaneInjection {
                                        writer: plane,
                                        stencil,
                                        segments,
                                    },
                                );
                                work.injections.len() - 1
                            }
                        };
                        pricing.push(
                            &mut work.injections[entry_at].segments,
                            (segment.dst + offset, segment.src + offset, len),
                        );
                        Ok(())
                    });
                    work.claimed = claimed;
                    walked?;
                }
            }
        }
        for index in 0..work.ordered[at].1.len() {
            let segment = work.ordered[at].1[index];
            pricing.push(&mut work.claimed, (segment.start, segment.end));
        }
        merge_claimed(&mut work.claimed);
    }
    if !work.claimed.is_empty() {
        pricing.stood(&work.claimed, claimed_stood);
    }
    if !work.injected.is_empty() {
        pricing.stood(&work.injected, injected_stood);
    }
    if !work.injections.is_empty() {
        pricing.stood(&work.injections, injections_stood);
        for (injection, &stood) in work.injections.iter().zip(&work.injection_caps) {
            pricing.stood(&injection.segments, stood);
        }
    }
    // A colour-spelled descriptor touching no colour
    // byte still crosses where its plane bytes inject
    // over the zero base and cover the scratch whole;
    // one injecting nothing and touching no colour is
    // no mixed crossing at all, and a plane spelling
    // stands with the exact depth conversion instead.
    if !colour_touches
        && (work.injections.is_empty()
            || depth_spelling(descriptor.base_format, descriptor.selector).is_some())
    {
        return Err(MixedRefusal::NoColour);
    }
    if !overlay_covers_scratch(
        &shape,
        surfaces,
        &work.injected,
        row_cover,
        row_cover_pricing,
    ) {
        if !descriptor.guest_unwritten || !(colour_touches || descriptor.colour_anchored) {
            return Err(MixedRefusal::Coverage);
        }
        // Stride padding, a tail past every writer and
        // a blocked byte stand zero over the base: the
        // guest bytes there stand uniform, and every
        // byte a writer spelled stands exact beside
        // them instead of the chain refusing whole.
        zero_completion = true;
    }
    if blocked_latest {
        // Spell the colour bytes each surface wrote
        // last whole, walked in reverse over a fresh
        // claimed list in the shell the first walk
        // left: the overlay downstream paints these
        // segments alone, so no earlier colour stands
        // over a blocked byte.
        work.claimed.clear();
        let colour_stood = work.colour.capacity();
        let mut colour_segments = 0usize;
        for at in (0..work.ordered.len()).rev() {
            if let MixedKind::Colour(index) = work.ordered[at].0 {
                let key = surfaces[index];
                for index in 0..work.ordered[at].1.len() {
                    let segment = work.ordered[at].1[index];
                    let claimed = std::mem::take(&mut work.claimed);
                    let walked = for_each_unclaimed_piece(&segment, &claimed, |start, end| {
                        let len = usize::try_from(end - start).map_err(|_| MixedRefusal::Cap)?;
                        colour_segments += 1;
                        if colour_segments > MIXED_PLANE_MAX_SEGMENTS {
                            return Err(MixedRefusal::Cap);
                        }
                        let offset = usize::try_from(start - segment.start)
                            .map_err(|_| MixedRefusal::Cap)?;
                        let entry_at = match work.colour.iter().position(|held| held.key == key) {
                            Some(entry_at) => entry_at,
                            None => {
                                let segments = scratch.take_injection_segment();
                                pricing.push(&mut work.colour, ColourInjection { key, segments });
                                work.colour.len() - 1
                            }
                        };
                        pricing.push(
                            &mut work.colour[entry_at].segments,
                            (segment.dst + offset, segment.src + offset, len),
                        );
                        Ok(())
                    });
                    work.claimed = claimed;
                    walked?;
                }
            }
            for index in 0..work.ordered[at].1.len() {
                let segment = work.ordered[at].1[index];
                pricing.push(&mut work.claimed, (segment.start, segment.end));
            }
            merge_claimed(&mut work.claimed);
        }
        // Consecutive pieces stand as one segment
        // whole where they meet, so the patch walks
        // rows, not pieces.
        for entry in &mut work.colour {
            entry.segments.sort_unstable();
            let mut write = 0usize;
            for read in 1..entry.segments.len() {
                let segment = entry.segments[read];
                let last = &mut entry.segments[write];
                if last.0 + last.2 == segment.0 && last.1 + last.2 == segment.1 {
                    last.2 += segment.2;
                } else {
                    write += 1;
                    entry.segments[write] = segment;
                }
            }
            if !entry.segments.is_empty() {
                entry.segments.truncate(write + 1);
            }
        }
        work.colour.retain(|entry| !entry.segments.is_empty());
        if !work.colour.is_empty() {
            pricing.stood(&work.colour, colour_stood);
        }
    }
    Ok((
        MixedPlan {
            injections: std::mem::take(&mut work.injections),
            colour: std::mem::take(&mut work.colour),
            zero_completion,
        },
        shape,
    ))
}

/// Whether an earlier plane's bytes intersect the
/// descriptor's tight rows at all, priced by the
/// writers' spans before any plan is spelled.
pub fn plane_intersects(descriptor: &SampleDescriptor, range: u64, writers: &[ByteWriter]) -> bool {
    writers.iter().any(|writer| match writer {
        ByteWriter::Plane { ranges, .. } => ranges.iter().any(|&(addr, bytes)| {
            GuestRange::new(descriptor.addr, range).overlaps(GuestRange::new(addr, bytes))
                && descriptor_tight_intersects_range(descriptor, addr, bytes)
        }),
        ByteWriter::Colour(_) => false,
    })
}

/// Which attachment contents a self window converts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SelfWindowSource {
    /// As the pass found it, converted before the pass.
    Start,
    /// As the earlier draws left it, converted in a cut
    /// before each reader.
    Live,
}

/// What one self-window binding is served by.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SelfDecision {
    /// An earlier surface's answer stands.
    KeepEarlier,
    /// Convert the attachment window from this source.
    Convert(SelfWindowSource),
}

/// Judge one window from what the pass did to it:
/// `written` by an earlier non-skipped draw, `under`
/// the reader's own pixels, `earlier` answered by a
/// surface before this pass, `scene_start` the knob's
/// state. Guest memory under the window is unwritten -
/// the target lives in the attachment - so which
/// attachment the reader sees is the whole judgement:
/// under its own pixels the tile GPU answers with the
/// attachment as found, a written window with the live
/// attachment, and an unwritten window nothing earlier
/// answers with the attachment as found.
pub fn classify_self_window(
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
/// newest contents either way.
pub fn self_window_wins(written: bool, under: bool, scene_start: bool) -> bool {
    written || (under && scene_start)
}

/// Whether a self window may convert at all: the
/// diagnostic stands on, single-sample, no cube
/// sampler, and a blending colour kind the conversion
/// shader reads back. The exact window spelling itself
/// is the conversion proof the caller spells.
pub fn self_window_may_convert(
    sampling_on: bool,
    samples: u32,
    cube_sampler: bool,
    kind: ColourKind,
) -> bool {
    sampling_on
        && samples == 1
        && !cube_sampler
        && matches!(kind, ColourKind::Unorm8 | ColourKind::Float16)
}

/// The exact translated window one descriptor names
/// inside its own pass's target, as the texel offset
/// it stands at, or `None` where no window spells it:
/// a whole number of four-byte texels into the target,
/// rows at the target's own guest pitch, and every row
/// inside the target's tight extent whole. A differing
/// pitch walks the guest byte space diagonally, which
/// no rectangle copy spells, and a window crossing an
/// edge names bytes the attachment does not hold, so
/// both keep the own-target refusal whole. The
/// descriptor's base format spelling is the caller's:
/// this judges the rectangle alone.
pub fn self_window_rect(
    addr: u32,
    width: u32,
    height: u32,
    row_bytes: u32,
    own: &ColourKey,
) -> Option<(u32, u32)> {
    if width == 0 || height == 0 || own.width == 0 || own.height == 0 {
        return None;
    }
    let pitch = u64::from(own.pitch_px()) * 4;
    if u64::from(row_bytes) != pitch {
        return None;
    }
    let offset = u64::from(addr.checked_sub(own.addr)?);
    if !offset.is_multiple_of(4) {
        return None;
    }
    let x = (offset % pitch) / 4;
    let y = offset / pitch;
    if x + u64::from(width) > u64::from(own.width) || y + u64::from(height) > u64::from(own.height)
    {
        return None;
    }
    Some((x as u32, y as u32))
}

/// Whether a pixel rectangle `(x, y, width, height)`
/// covers any of the window at (`x`, `y`) of `width`
/// by `height` texels. Touching edges do not overlap,
/// and a rectangle with no area covers nothing: the
/// written and under judgements both read this, so a
/// reader standing beside the window never counts as
/// reading under it.
pub fn rect_covers_window(
    rect: (f32, f32, f32, f32),
    x: u32,
    y: u32,
    width: u32,
    height: u32,
) -> bool {
    rect.2 > 0.0
        && rect.3 > 0.0
        && rect.0 < (x + width) as f32
        && (x as f32) < rect.0 + rect.2
        && rect.1 < (y + height) as f32
        && (y as f32) < rect.1 + rect.3
}

/// The surface's own texture spelling, as the platform
/// mapping names it: the base format and selector the
/// surface was written under, and whether that mapping
/// is exact.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OwnSpelling {
    pub base_format: u32,
    pub selector: u32,
    pub exact: bool,
}

/// The surface's own texture spelling from the platform
/// table: base format, selector and exactness whole.
pub fn own_spelling(key: ColourKey) -> OwnSpelling {
    let (word, exact) = vitars_platform::gpu::color_format_to_texture_format(key.format);
    OwnSpelling {
        base_format: word >> 24,
        selector: (word >> 12) & 0x7,
        exact,
    }
}

/// Whether one retained spelling's lanes are the
/// attachment's own over `key`, so the surface binds
/// through a view whole with no copy, conversion or
/// patch. The spelling's selector stands normalised as
/// the texture judgement spells it, and the surface's
/// own selector must name that same routing: routed
/// bytes over a plain surface (any routing over the
/// identity encode, the own routing over a swizzled
/// encode, identity alone over the signed byte forms
/// whose encode is the identity), every reinterpretation
/// a view format decodes whole over a plain surface -
/// signed bytes, ten-bit lanes, unorm, signed and float
/// halves and the float lane - the packed floats in
/// their own spelling (lane-exact against the
/// attachment, as the proven chain binds them, not
/// guest-bit quantised), and the raw64 words under any
/// routing a view spells, their guest words standing
/// in the image whole. Anything else keeps
/// the conversion fallback rather than binding a texel
/// the guest would not read.
pub fn direct_source_pairing(key: ColourKey, spelling: Option<RetainedSpelling>) -> bool {
    let own = own_spelling(key);
    match spelling {
        Some(RetainedSpelling::Routed(selector)) => {
            matches!(key.kind(), ColourKind::Unorm8 | ColourKind::Srgb8)
                && (key.format == 0
                    || (key.format & 0xF180_0000 == 0
                        && own.exact
                        && own.base_format == 0x0c
                        && own.selector == selector)
                    || (selector == 0
                        && key.format & 0x0030_0000 == 0
                        && matches!(key.format & 0xF180_0000, 0xD080_0000 | 0xE080_0000)))
        }
        Some(RetainedSpelling::Convert {
            base_format,
            selector,
        }) => match base_format {
            0x0d..=0x12 => key.format == 0,
            0x19 | 0x1a | 0x9a => {
                key.kind() == ColourKind::Float16
                    && !key.gamma
                    && own.exact
                    && own.base_format == base_format
                    && own.selector == selector
            }
            0x1b..=0x1d => key.kind() == ColourKind::Raw64,
            0x1e => {
                key.kind() == ColourKind::Raw64
                    && own.exact
                    && own.base_format == base_format
                    && own.selector == selector
            }
            _ => false,
        },
        None => false,
    }
}

/// Whether a descriptor names `key` so exactly that
/// the retained image binds whole: the pairing above,
/// address and extent the surface's own, the
/// descriptor's pitch the surface's guest pitch whole,
/// and gamma as the spelling owes it - a byte surface
/// sampled across gamma binds the opposite view of the
/// same texels, a packed float binds only ungammaed,
/// a byte-seam reinterpretation binds only where no
/// gamma decode stands between its lanes and the
/// sample, and a raw64 word form binds at the
/// surface's own gamma. Geometry and gamma alone stand
/// here; the caller spells levels, faces and device
/// filtering.
pub fn direct_exact(
    key: ColourKey,
    addr: u32,
    width: u32,
    height: u32,
    row_bytes: u32,
    gamma: bool,
    spelling: Option<RetainedSpelling>,
) -> bool {
    direct_exact_fail_mask(key, addr, width, height, row_bytes, gamma, spelling) == 0
}

/// Why one descriptor does not bind `key` direct, as
/// a bit mask beside [`direct_exact`]'s judgement
/// whole, so a phone log splits a conversion shape
/// by the condition that held its exact bind back:
/// pairing 1, address 2, extent 4, pitch 8, gamma
/// 16. Zero stands exactly where the bind stands.
pub fn direct_exact_fail_mask(
    key: ColourKey,
    addr: u32,
    width: u32,
    height: u32,
    row_bytes: u32,
    gamma: bool,
    spelling: Option<RetainedSpelling>,
) -> u32 {
    let gamma_ok = match spelling {
        Some(RetainedSpelling::Convert {
            base_format: 0x19 | 0x1a | 0x9a,
            ..
        }) => !gamma,
        Some(RetainedSpelling::Convert {
            base_format: 0x0e | 0x0f | 0x1c,
            ..
        }) => !gamma,
        Some(RetainedSpelling::Convert {
            base_format: 0x1b | 0x1d | 0x1e,
            ..
        }) => gamma == key.gamma,
        _ => true,
    };
    let mut mask = 0u32;
    if !direct_source_pairing(key, spelling) {
        mask |= 1;
    }
    if key.addr != addr {
        mask |= 2;
    }
    if key.width != width || key.height != height {
        mask |= 4;
    }
    if !guest_bytes_per_pixel(key.format)
        .is_some_and(|bpp| u64::from(row_bytes) == u64::from(key.pitch_px()) * bpp as u64)
    {
        mask |= 8;
    }
    if !gamma_ok {
        mask |= 16;
    }
    mask
}

/// The most retained surfaces one direct conversion
/// gathers its guest bytes from, in record order: past
/// it the reconstruction's crops or byte patch stand
/// as before, so the shader's bindings and push words
/// stay bounded whole.
pub const MAX_DIRECT_CONVERT_SOURCES: usize = 4;

/// One retained surface a direct conversion gathers
/// from: its key whole and the descriptor's first
/// guest byte relative to the surface's base, signed
/// where the descriptor starts before the surface and
/// a later row crosses into it. The surface's pitch,
/// tight row and height derive from the key where the
/// shader's push words spell them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DirectConvertSource {
    pub key: ColourKey,
    pub byte_offset: i32,
}

/// The shape one direct conversion stands: its
/// sources in record order, the last writer of each
/// guest byte answering where they overlap, whether
/// one source's texels stand aligned whole under the
/// descriptor's, so the shader loads one texel a
/// descriptor texel instead of gathering its bytes
/// one by one, and whether every source walks the
/// descriptor's rows at its own pitch, so the shader
/// names each source texel by column and row whole
/// instead of dividing every gathered word's guest
/// offset by the pitch it stands at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DirectConvertShape {
    pub sources: [Option<DirectConvertSource>; MAX_DIRECT_CONVERT_SOURCES],
    pub count: u8,
    pub aligned: bool,
    pub row_aligned: bool,
}

/// The column and row one row-aligned source's first
/// descriptor texel stands at in that source, signed
/// where the descriptor starts before it: the byte
/// offset in source texels split at the source pitch,
/// the column standing inside one pitch either way.
/// `None` where the offset names no whole source
/// texel or a part stands outside the signed word
/// the push constants carry.
pub fn direct_convert_origin(source: DirectConvertSource) -> Option<(i32, i32)> {
    let guest_bpp = guest_bytes_per_pixel(source.key.format)? as i64;
    let offset = i64::from(source.byte_offset);
    if guest_bpp == 0 || offset % guest_bpp != 0 {
        return None;
    }
    let stride = i64::from(source.key.pitch_px());
    if stride == 0 {
        return None;
    }
    let texels = offset / guest_bpp;
    let col = texels % stride;
    let row = (texels - col) / stride;
    Some((i32::try_from(col).ok()?, i32::try_from(row).ok()?))
}

/// Whether every source of one direct conversion
/// walks the descriptor's rows whole: each source's
/// pitch the descriptor's row pitch, each descriptor
/// texel a whole number of source texels at a word
/// width either side, and the descriptor's columns
/// in each source standing inside one pitch without
/// wrapping a row, so a source covers a descriptor
/// word exactly where its column and row stand inside
/// its tight extent - the same test the byte gather
/// spells by division - and the last covering source
/// answers, the zero grace where none does.
pub fn direct_convert_row_aligned(
    sources: impl Iterator<Item = DirectConvertSource>,
    width: u32,
    row_bytes: u32,
    desc_bpp: usize,
) -> bool {
    if width == 0 || !desc_bpp.is_multiple_of(4) {
        return false;
    }
    let mut standing = false;
    let aligned = sources.into_iter().all(|source| {
        standing = true;
        let Some(guest_bpp) = guest_bytes_per_pixel(source.key.format) else {
            return false;
        };
        if !guest_bpp.is_multiple_of(4)
            || !desc_bpp.is_multiple_of(guest_bpp)
            || u64::from(source.key.pitch_px()) * guest_bpp as u64 != u64::from(row_bytes)
        {
            return false;
        }
        let Some((col, _)) = direct_convert_origin(source) else {
            return false;
        };
        let ratio = (desc_bpp / guest_bpp) as i64;
        let stride = i64::from(source.key.pitch_px());
        let first = i64::from(col);
        let last = first + i64::from(width) * ratio - 1;
        last < stride && first >= i64::from(source.key.width) - stride
    });
    standing && aligned
}

impl DirectConvertShape {
    /// The sources standing, in record order.
    pub fn sources(&self) -> impl Iterator<Item = DirectConvertSource> + '_ {
        self.sources[..usize::from(self.count)]
            .iter()
            .filter_map(|source| *source)
    }
}

/// Whether one descriptor converts direct from the
/// meeting surfaces `keys` in record order, and the
/// shape it stands where it does: the conversion
/// shader addresses every descriptor byte in guest
/// space - the descriptor's pitch and texel width
/// stand as declared, neither the surface's pitch
/// nor its texel width owed - and gathers that byte
/// from the last surface whose tight rows hold it,
/// encoding that surface's texel to its guest bytes
/// whole and taking the byte's lane, before the
/// descriptor spelling decodes the assembled texel
/// once. The caller spells the cover: the overlay
/// crops or byte segments over these same surfaces
/// cover the descriptor's tight rows whole, or the
/// zero grace answers the bytes no tight row holds,
/// which the gather leaves at the zero it starts
/// from, with no injection or exact source binding
/// beside it. A meeting surface whose tight rows
/// touch no descriptor tight byte - pitch padding
/// alone - answers nothing and stands aside whole,
/// so it neither spends a capped source nor fails
/// the encode spelling for bytes it never wrote.
/// Here stand only the bounds the shader's
/// arithmetic owes: at most the capped sources, each
/// encoding into its guest bytes whole at a pitch
/// and tight row the push words carry, and every
/// relative byte offset inside the signed word the
/// push carries. One
/// source whose texel width, alignment and pitch
/// step match the descriptor's stands aligned: its
/// window whole inside the surface's span, one load
/// a texel as the window conversion spelled it. A
/// routed spelling over a plain surface converts
/// direct here too where its pitch or composition
/// would otherwise copy crop by crop; the exact
/// plain window still binds or copies before this
/// judgement stands, as the caller orders it.
pub fn direct_convert_window(
    keys: &[ColourKey],
    addr: u32,
    width: u32,
    height: u32,
    row_bytes: u32,
    spelling: Option<RetainedSpelling>,
) -> Option<DirectConvertShape> {
    let desc_bpp = match spelling {
        Some(RetainedSpelling::Routed(_)) => 4,
        Some(RetainedSpelling::Convert { base_format, .. }) => descriptor_bytes(base_format)?,
        None => return None,
    };
    if keys.is_empty()
        || width == 0
        || height == 0
        || height as usize > MAX_INTERVALS
        || row_bytes == 0
    {
        return None;
    }
    // The descriptor's last tight byte relative to its
    // first: every byte offset the shader forms stands
    // between the source offset and that offset plus
    // this span, so both ends owe the signed word.
    let span = i64::from(height - 1) * i64::from(row_bytes)
        + i64::from(width) * desc_bpp as i64
        - 1;
    if span > i64::from(i32::MAX) {
        return None;
    }
    // Only a surface whose tight rows touch a
    // descriptor tight byte can answer the gather;
    // past the interval budget the touch stands
    // unproven and the surface stays, as the overlay
    // judgements keep it.
    let rows = RowIntervals::full(
        u128::from(addr),
        u128::from(row_bytes),
        u128::from(width) * desc_bpp as u128,
        height,
    );
    let (lo, hi) = (rows.lo(), rows.hi());
    let mut sources = [None; MAX_DIRECT_CONVERT_SOURCES];
    let mut count = 0usize;
    for key in keys {
        let geometry = SurfaceGeometry::new(*key);
        let mut budget = MAX_INTERVALS;
        let touches = match tight_intervals(key, geometry.as_ref(), lo, hi, &mut budget) {
            None => true,
            Some(tight) => intervals_intersect(tight, rows),
        };
        if !touches {
            continue;
        }
        if count >= MAX_DIRECT_CONVERT_SOURCES {
            return None;
        }
        let guest_bpp = guest_bytes_per_pixel(key.format)?;
        if key.width == 0
            || key.height == 0
            || !encode_supported(key.kind(), key.format)
            || u64::from(key.pitch_px()) * guest_bpp as u64 > u64::from(u32::MAX)
            || u64::from(key.width) * guest_bpp as u64 > u64::from(u32::MAX)
        {
            return None;
        }
        let byte_offset = i64::from(addr) - i64::from(key.addr);
        if byte_offset < i64::from(i32::MIN) || byte_offset + span > i64::from(i32::MAX) {
            return None;
        }
        sources[count] = Some(DirectConvertSource {
            key: *key,
            byte_offset: byte_offset as i32,
        });
        count += 1;
    }
    if count == 0 {
        return None;
    }
    let aligned = count == 1 && {
        let key = sources[0].expect("one source stands").key;
        let guest_bpp = guest_bytes_per_pixel(key.format)?;
        let byte_offset = i64::from(addr) - i64::from(key.addr);
        desc_bpp == guest_bpp
            && byte_offset >= 0
            && byte_offset % guest_bpp as i64 == 0
            && u64::from(row_bytes).is_multiple_of(guest_bpp as u64)
            && byte_offset + span < key.bytes() as i64
    };
    let row_aligned = direct_convert_row_aligned(
        sources[..count].iter().filter_map(|source| *source),
        width,
        row_bytes,
        desc_bpp,
    );
    Some(DirectConvertShape {
        sources,
        count: count as u8,
        aligned,
        row_aligned,
    })
}

/// Whether the descriptor names the surface so exactly
/// that the retained GPU image binds as the texture
/// whole: same base, extent and pitch, one face and no
/// generated mip chain, and a spelling whose lanes are
/// the attachment's own. That is the surface sampled in
/// its own texture form under the selector it was
/// written with, for the four-lane byte and raw64
/// identities and for the packed-float surfaces the
/// RGBA16F attachment holds, the last two through the
/// alpha-one view their missing lane owes. A byte
/// surface sampled across gamma binds the opposite view
/// of the same texels, so gamma alone never forces a
/// materialisation. Anything else keeps the exact
/// conversion or reconstruction fallback rather than
/// binding a texel the guest would not read.
pub fn direct_sample(
    descriptor: &SampleDescriptor,
    key: &ColourKey,
    own: OwnSpelling,
    decode_identity: bool,
    encode_identity: bool,
) -> bool {
    let own_spelling = own.exact
        && own.base_format == descriptor.base_format
        && own.selector == descriptor.selector;
    let kind = key.kind();
    let lanes_are_the_attachments = match kind {
        ColourKind::Unorm8 | ColourKind::Srgb8 => {
            (own_spelling && key.format & 0xF180_0000 == 0) || (decode_identity && encode_identity)
        }
        ColourKind::Float16 => {
            own_spelling
                && !descriptor.gamma
                && !key.gamma
                && matches!(
                    (key.format & 0xff80_0000, descriptor.base_format),
                    (0x4100_0000, 0x9a) | (0x2100_0000, 0x1a) | (0x3100_0000, 0x19)
                )
        }
        // A raw64 surface sampled in its own word spelling
        // binds through a reinterpretation view of the
        // same texels.
        ColourKind::Raw64 => {
            own_spelling
                && descriptor.gamma == key.gamma
                && matches!(
                    (
                        key.format & 0xff80_0000,
                        descriptor.base_format,
                        descriptor.seam
                    ),
                    (0x0100_0000, 0x1b, Seam::Half) | (0x1100_0000, 0x1e, Seam::FloatPair)
                )
        }
    };
    lanes_are_the_attachments
        && descriptor.addr == key.addr
        && descriptor.width == key.width
        && descriptor.height == key.height
        && descriptor.faces == 1
        && !descriptor.compressed
        && !descriptor.planar_yuv
        && descriptor.raw_identity
        && descriptor.supported
        && (matches!(kind, ColourKind::Unorm8 | ColourKind::Srgb8) || descriptor.gamma == key.gamma)
        && !descriptor.mips
        && !descriptor.float_chain
        && guest_bytes_per_pixel(key.format)
            .is_some_and(|bpp| descriptor.row_bytes as u64 == key.pitch_px() as u64 * bpp as u64)
}

/// The materialisation escape one reconstruction asks
/// for: whether it is named in the log at all, and the
/// held surfaces whose bytes must cross, in record
/// order. Only where the overlay covers exact: a
/// touching surface with no CPU snapshot crosses from
/// its GPU image, and its bytes stay beside the image
/// for the next reconstruction. A surface no reference
/// names cannot cross, and reconstruction then answers
/// from what stands or refuses.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Materialisation {
    pub noted: bool,
    pub needed: Vec<usize>,
}

pub fn materialisation_needed(
    descriptor: &SampleDescriptor,
    held: &[HeldColour],
    covers: bool,
) -> Materialisation {
    if !covers {
        return Materialisation::default();
    }
    let touching = |at: usize| surface_tight_intersects_descriptor(descriptor, &held[at].key);
    let noted = (0..held.len()).any(|at| touching(at) && !held[at].cpu && held[at].gpu);
    let needed = (0..held.len())
        .filter(|&at| touching(at) && !held[at].cpu && held[at].reference)
        .collect();
    Materialisation { noted, needed }
}

/// Which sampled case answers one binding, judged in
/// the proven order over the facts each case spells.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SampleCase {
    /// Nothing retained claims the bytes: the guest
    /// bytes stand.
    Leave,
    /// The fragment reads the destination and the input
    /// spelling stands: it reads the attachment in
    /// place, no copy and no split.
    DestInput,
    /// The own pass's attachment window converts.
    SelfWindow(SelfWindowSource),
    /// An earlier surface's answer stands over the own
    /// window.
    KeepEarlier,
    /// The held surface at this index binds whole.
    Direct(usize),
    /// A GPU conversion spells the descriptor.
    Convert,
    /// The mixed reconstruction injects plane bytes
    /// over the colour overlay.
    Mixed,
    /// The overlay reconstructs on the CPU, crossing
    /// the named surfaces first where they stand only
    /// on the GPU.
    OverlayCpu(Materialisation),
    /// A held surface claims the bytes and no case
    /// spells them exact: refuse whole rather than bind
    /// stale guest bytes.
    Refuse,
}

/// The facts the sampled-case judgement reads, each
/// spelled by its own case above.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SampleFacts {
    /// The fragment reads the destination colour.
    pub reads_dest: bool,
    /// The destination input spelling stands for this
    /// pass: enabled, and the format carries the usage.
    pub dest_input: bool,
    /// The descriptor windows this pass's own target,
    /// and the exact conversion spelling stands.
    pub self_window: Option<SelfDecision>,
    /// A cube sampler over a window the own attachment
    /// wins: no exact conversion spells it.
    pub cube_self_window: bool,
    /// Held surfaces claim the descriptor's range.
    pub held: bool,
    /// The descriptor is plane-shaped and no held
    /// surface starts at its base: the plane spelling
    /// answers, or the guest bytes stand.
    pub plane_shaped_unanchored: bool,
    /// An earlier plane's bytes intersect the tight
    /// rows and the mixed judgement applies.
    pub plane_intersects: bool,
    /// The mixed plan stands, and whether it injects.
    pub mixed: Option<bool>,
    /// The latest direct candidate, where one binds
    /// whole and no later surface touches the rows.
    pub direct: Option<usize>,
    /// A GPU conversion spells the descriptor.
    pub convert: bool,
    /// The overlay covers exact.
    pub covers: bool,
}

/// Judge the sampled case whole. The destination read
/// is the attachment itself, so it answers before any
/// sampled surface; the own window answers before
/// retained surfaces, because the pass's own writes are
/// the newest contents; a plane byte no mixed plan
/// spells refuses before any colour answer, because a
/// colour answer alone would ignore the byte the plane
/// wrote last; then direct, conversion, mixed
/// injection and the CPU overlay in that order, the
/// materialisation escape last.
pub fn judge_sample_case(facts: &SampleFacts, materialisation: Materialisation) -> SampleCase {
    if facts.reads_dest && facts.dest_input {
        return SampleCase::DestInput;
    }
    if facts.cube_self_window {
        return SampleCase::Refuse;
    }
    match facts.self_window {
        Some(SelfDecision::Convert(source)) => return SampleCase::SelfWindow(source),
        Some(SelfDecision::KeepEarlier) => return SampleCase::KeepEarlier,
        None => {}
    }
    if !facts.held || facts.plane_shaped_unanchored {
        return SampleCase::Leave;
    }
    if facts.plane_intersects && facts.mixed.is_none() {
        return SampleCase::Refuse;
    }
    if let Some(at) = facts.direct {
        return SampleCase::Direct(at);
    }
    if facts.convert {
        return SampleCase::Convert;
    }
    if facts.mixed == Some(true) {
        return SampleCase::Mixed;
    }
    if facts.covers {
        return SampleCase::OverlayCpu(materialisation);
    }
    SampleCase::Refuse
}

/// The latest held surface that binds whole: a direct
/// view ready, the descriptor naming it exact, and no
/// later held surface touching the descriptor's rows,
/// whose bytes the direct bind would ignore.
pub fn direct_candidate(
    descriptor: &SampleDescriptor,
    held: &[HeldColour],
    direct: impl Fn(usize) -> bool,
) -> Option<usize> {
    (0..held.len()).rev().find(|&at| {
        held[at].direct_view
            && direct(at)
            && !(at + 1..held.len())
                .any(|later| surface_tight_intersects_descriptor(descriptor, &held[later].key))
    })
}

#[cfg(test)]
#[path = "retained_test.rs"]
mod judgement_tests;
