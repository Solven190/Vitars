//! Retained guest surfaces for the refounded renderer,
//! written from zero: the colour picture a scene leaves
//! standing at its guest target (the resolved image, or
//! the raw sample grid where the target stores samples),
//! and the depth-stencil surface a FORCE_STORE leaves for
//! a later FORCE_LOAD. A scene composes onto its exact
//! retained colour where the `retained` judgement says
//! the latest overlapping surface is itself, seeds its
//! samples from that picture where multisampled, expands
//! a raw grid back per sample, and hands depth over by
//! attachment where load and store name one surface or
//! by copy where they differ. Overlap invalidation,
//! record order, and the byte cap with frame ageing are
//! the `retained` and `surface_cache` judgements applied
//! to the images this file owns; nothing here reads or
//! writes guest memory, which is a later slice.

use ash::vk;

use super::super::facts::{
    EarlierColourSurface, EarlierDepthPlane, ResourceState, RetainedDepthSurface,
};
use super::super::guest_window::{
    FillCopy, FillSurface, Refusal as WindowRefusal, judge_window_fill_into,
};
use super::super::msaa::grid_scale;
use super::super::retained::PlanListPricing;
use super::super::retained::{
    ByteWriter, ColourKey, ColourStart, DepthKey, HeldColour, HeldDepth, PlaneWriter,
    SampleDescriptor, colour_start, depth_store_retires, descriptor_bytes,
    descriptor_tight_intersects_range, guest_bytes_per_pixel, invalidate_colour, invalidate_depth,
};
use super::super::surface_cache::{DEFAULT_CAP_BYTES, DEFAULT_TTL_FRAMES};
use super::guest_depth_record::{DepthAuxPass, DepthAuxPipeline, DepthReadback};
use super::guest_pass::{GuestPassLayouts, GuestScenePlan, byte_segments_cover, crops_cover};
use super::guest_surface_aux::{
    AuxDraw, AuxKind, AuxPass, AuxPipeline, AuxRect, PatchPipeline,
};
use super::{HostBuffer, Recorder, RecorderError, colour_format};

/// The retained store as fact extraction reads it at
/// its entry, stated whole from the surfaces standing
/// here: earlier colour standing and superseded, the
/// chain surfaces earlier passes wrote, earlier depth
/// plane ranges, and the retained depth store.
pub(crate) struct ExtractionStore {
    pub earlier_colour: Vec<EarlierColourSurface>,
    pub chain_colour: Vec<EarlierColourSurface>,
    pub earlier_depth_ranges: Vec<(u32, u64)>,
    pub earlier_depth_planes: Vec<EarlierDepthPlane>,
    pub retained_depth: Vec<RetainedDepthSurface>,
}

/// One guest image's exact shape: a pooled image is
/// reused whole only where every field agrees, so a
/// later scene never samples an image created for
/// another format, extent, count or use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ImageShape {
    pub(super) format: vk::Format,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) samples: u32,
    pub(super) usage: vk::ImageUsageFlags,
    pub(super) aspect: vk::ImageAspectFlags,
    pub(super) mutable: bool,
}

impl ImageShape {
    /// Priced bytes at the format's own texel size:
    /// the pool cap prices whole, never under, and a
    /// byte colour or packed depth image no longer
    /// prices at twice its backing, which evicted the
    /// pool's multisample pair before its next chain
    /// could reuse either. An unlisted format prices
    /// at eight a texel, the widest guest plane.
    fn bytes(self) -> u64 {
        let texel = match self.format {
            vk::Format::R8G8B8A8_UNORM
            | vk::Format::R8G8B8A8_SRGB
            | vk::Format::B8G8R8A8_UNORM
            | vk::Format::B8G8R8A8_SRGB
            | vk::Format::R16G16_SFLOAT
            | vk::Format::D32_SFLOAT
            | vk::Format::D24_UNORM_S8_UINT
            | vk::Format::X8_D24_UNORM_PACK32 => 4,
            vk::Format::D16_UNORM => 2,
            vk::Format::S8_UINT => 1,
            _ => 8,
        };
        u64::from(self.width)
            .saturating_mul(u64::from(self.height))
            .saturating_mul(u64::from(self.samples.max(1)))
            .saturating_mul(texel)
    }
}

/// One owned guest image with its view and shape.
pub(super) struct GuestImage {
    pub(super) image: vk::Image,
    pub(super) memory: vk::DeviceMemory,
    pub(super) view: vk::ImageView,
    /// The plain view a gamma picture presents through,
    /// so its stored bytes reach the quad undecoded;
    /// `None` where the image's own view already spells
    /// the presented texels.
    pub(super) present_view: Option<vk::ImageView>,
    pub(super) shape: ImageShape,
}

/// Pooled images kept for reuse by shape, by count
/// and by bytes: a steady chain reuses a handful, and
/// a title rendering into ever-new large targets does
/// not pin the pool's whole history.
const IMAGE_POOL_CAP: usize = 12;
const IMAGE_POOL_BYTES: u64 = 32 << 20;

/// A raw picture standing in its multisample
/// attachment alone: the stored grid in the retained
/// image is stale until a reader that names the grid
/// materialises it, a composing pass adopts the
/// attachment whole, and a present or readback
/// resolves the samples direct. The attachment rests
/// shader-read beside the grid's own resting layout.
pub(super) struct PendingMsaa {
    pub(super) image: GuestImage,
    pub(super) samples: u32,
    /// The grid rectangle a partial expansion has
    /// written standing, where a small reader named
    /// one: those texels read exact from the grid
    /// and every texel outside it is stale until a
    /// wider reader expands its bounding rectangle
    /// or the whole grid materialises. `None` where
    /// no partial expansion stands.
    pub(super) materialised: Option<AuxRect>,
}

pub(super) struct RetainedColour {
    /// This surface's descriptor identity, minted at
    /// its standing and never reused, so a descriptor
    /// naming its view proves the same surface and
    /// not a recycled view handle.
    pub(super) id: u64,
    pub(super) key: ColourKey,
    pub(super) image: GuestImage,
    pub(super) pending: Option<PendingMsaa>,
    pub(super) layout: vk::ImageLayout,
    pub(super) last_used: u64,
    /// The commit sequence that wrote it last, so the
    /// mixed byte space orders it against the planes
    /// around it; sampling never moves it.
    written: u64,
    /// The chain that wrote it last: only a surface an
    /// earlier pass in the same chain wrote seeds a
    /// later overlapping pass, as the proven chain's
    /// live slots spell it; a surface an earlier chain
    /// left standing answers an exact load or a sample,
    /// never the seed.
    written_chain: u64,
    /// Whether a chain wrote it last, as against a
    /// single scene: only a chain's retained surface
    /// claims a later unwritten descriptor, as the
    /// proven store holds chain surfaces alone.
    chain_written: bool,
}

struct RetainedDepth {
    key: DepthKey,
    stencil_addr: u32,
    image: GuestImage,
    layout: vk::ImageLayout,
    last_used: u64,
    /// Retained only for a later pass's sample in the
    /// chain that wrote it: no load names it, and it
    /// ends with that chain.
    sample_only: bool,
    /// The chain that wrote it last, so a sample in
    /// that chain needs no unwritten witness where a
    /// surface only an earlier chain stored does.
    written_chain: u64,
    /// Created with sampled usage, so a multisample
    /// depth expansion may read it per sample; an image
    /// without it holds that expansion back whole.
    sampleable: bool,
    /// The plane writer the storing scene spelled,
    /// where its guest form is known exact; `None`
    /// where a mixed descriptor crossing it refuses
    /// whole named instead of injecting.
    writer: Option<PlaneWriter>,
    /// The planes' guest ranges as the storing scene
    /// priced them, depth then stencil.
    ranges: [(u32, u64); 2],
    /// The commit sequence that wrote it last, beside
    /// the colour surfaces' own.
    written: u64,
}

/// Every retained guest surface the recorder holds, in
/// record order, with the auxiliary spellings that seed
/// and expand them. The scene sequence ages surfaces
/// for the frame TTL.
#[derive(Default)]
pub(super) struct GuestSurfaceStore {
    pub(super) colour: Vec<RetainedColour>,
    depth: Vec<RetainedDepth>,
    pub(super) aux_passes: Vec<AuxPass>,
    pub(super) aux_pipelines: Vec<AuxPipeline>,
    pub(super) depth_aux_passes: Vec<DepthAuxPass>,
    pub(super) depth_aux_pipelines: Vec<DepthAuxPipeline>,
    pub(super) patch_pipelines: Vec<PatchPipeline>,
    sequence: u64,
    /// The chain recording now, counted at its open.
    chain: u64,
    /// The plane ranges the passes recorded in the
    /// chain recording now named, in pass order: a
    /// descriptor meeting one inexactly refuses whole
    /// named, stored or not, where a plane only an
    /// earlier chain stored claims nothing inexact.
    chain_planes: Vec<EarlierDepthPlane>,
    /// The colour ranges a depth store superseded in
    /// the chain recording now: the surface no longer
    /// stands, but its bytes still claim a descriptor
    /// no standing surface answers, as the proven
    /// chain's superseded live slot claims it.
    chain_superseded: Vec<(u32, u64)>,
    /// Images a deferred chain's commit retired while
    /// its submission may still name them: out of the
    /// store at once, destroyed only at the finish
    /// fence.
    graveyard: Vec<GuestImage>,
    /// Retired and transient images kept for reuse by
    /// exact shape, recycled only where nothing
    /// submitted names them any more.
    pub(super) pool: Vec<GuestImage>,
    pub(super) pool_created: u64,
    pub(super) pool_reused: u64,
    /// Images created as transient attachments whole,
    /// their contents living in the pass alone.
    pub(super) pool_transient: u64,
    /// Raw expansions deferred past their pass,
    /// materialised for a grid reader, and composing
    /// passes adopting the pending attachment whole
    /// instead of seeding from its grid.
    pub(super) expand_deferred: u64,
    pub(super) expand_materialised: u64,
    pub(super) expand_partial: u64,
    pub(super) expand_adopted: u64,
    /// A deferred commit is retiring: retirements go
    /// to the graveyard instead of destroying under
    /// the in-flight submission.
    defer_retire: bool,
}

/// One scene's attachments as prepared whole: the pass
/// and framebuffer the draws record against, the images
/// each attachment names with the layout each starts in,
/// the seed and expansion draws around the pass, the
/// depth copy arms, and the readback the stored picture
/// lands in. Transient images and framebuffers die with
/// the scene; retained images stand in the store.
pub(super) struct GuestAttachments {
    pub(super) pass: vk::RenderPass,
    /// The layouts the pass transitions between whole;
    /// recording spells an explicit attachment barrier
    /// only where an initial layout stands at the
    /// attachment layout itself, the one shape the pass
    /// cannot spell from the surface's resting layout.
    pub(super) layouts: GuestPassLayouts,
    /// The continuation pass a copy-split reader resumes
    /// in, loading colour and depth; `None` where no
    /// reader splits.
    pub(super) continuation_pass: Option<vk::RenderPass>,
    /// The sampled image a copy-split reader reads: the
    /// colour attachment copied whole at its sample
    /// count before that draw. Transient, dies with the
    /// scene after its fence.
    pub(super) dest_copy_image: Option<vk::Image>,
    pub(super) dest_copy_view: Option<vk::ImageView>,
    pub(super) framebuffer: vk::Framebuffer,
    pub(super) colour_image: Option<vk::Image>,
    pub(super) colour_view: Option<vk::ImageView>,
    pub(super) colour_layout: vk::ImageLayout,
    pub(super) depth_image: Option<vk::Image>,
    pub(super) depth_layout: vk::ImageLayout,
    pub(super) picture_image: Option<vk::Image>,
    pub(super) picture_width: u32,
    pub(super) picture_height: u32,
    pub(super) seed: Option<AuxDraw>,
    pub(super) seed_source: Option<(vk::Image, vk::ImageLayout)>,
    /// The overlay seed crops painted into the pass's
    /// own samples as its first draws, where the base
    /// they stand over needs no seed contract whole;
    /// empty where the crops copy into the retained
    /// picture in the prerender as before.
    pub(super) seed_crop_draws: Vec<AuxDraw>,
    /// The crop base clears to transparent zero whole
    /// instead of loading: the seed's zero grace, or
    /// crops covering the stored extent entire, where
    /// no loaded sample survives under them.
    pub(super) seed_base_clear: bool,
    /// The byte or decode seed paints the pass's own
    /// samples direct from its scratch rows as its
    /// first draw, where no draw reads the retained
    /// picture the seed would have written; `false`
    /// where the seed stands in the picture and
    /// contracts into the samples as before.
    pub(super) seed_direct: bool,
    /// The direct seed's scratch stands complete over
    /// a transparent-zero base - a decode seed whole,
    /// the seed's zero grace, or byte segments
    /// covering the stored extent entire - so the
    /// retained picture is no base under it and only
    /// a seed group's own rectangle reads it.
    pub(super) seed_direct_zero: bool,
    pub(super) expand: Option<AuxDraw>,
    /// Expansions materialising a pending raw grid
    /// this pass reads, recorded in the prerender
    /// before any reader, with the keys they settle.
    pub(super) materialise: Vec<AuxDraw>,
    pub(super) materialised_keys: Vec<ColourKey>,
    /// Partial expansions in the same prerender, by
    /// the key and rectangle each writes standing:
    /// the pending attachment stays for the texels
    /// outside the rectangle, beside the whole
    /// materialisations above whose pending retires.
    pub(super) partial_keys: Vec<(ColourKey, AuxRect)>,
    /// This pass adopted its pending attachment whole
    /// as its load, with no seed standing.
    pub(super) adopted_pending: bool,
    /// The raw grid resolving into the guest extent
    /// where its bytes were named: the readback copies
    /// the resolved picture whole, never the stored
    /// grid, as the proven chain hands back. `None`
    /// where no raw bytes stand.
    pub(super) resolve_readback: Option<AuxDraw>,
    pub(super) resolved_image: Option<vk::Image>,
    pub(super) depth_load_source: Option<(vk::Image, vk::ImageLayout)>,
    pub(super) depth_store_image: Option<vk::Image>,
    pub(super) depth_store_layout: vk::ImageLayout,
    /// The readback the stored picture lands in, where
    /// the caller named its bytes; `None` where the
    /// picture stays in its retained image alone, so
    /// no buffer, copy or map stands behind it.
    pub(super) readback: Option<HostBuffer>,
    /// The sampled diagnostic's stored-grid copy of a
    /// raw intermediate, beside the resolved readback;
    /// `None` off the sampled chain.
    pub(super) diag_grid: Option<HostBuffer>,
    /// The depth planes this scene owes guest memory,
    /// prepared whole where the device spells them
    /// exact; `None` where none was named or the device
    /// held it back, counted by the caller.
    pub(super) depth_readback: Option<DepthReadback>,
    transient: Vec<GuestImage>,
    extra_views: Vec<vk::ImageView>,
    framebuffers: Vec<vk::Framebuffer>,
    pool: Option<vk::DescriptorPool>,
}

impl Recorder {
    /// Whether the exact retained colour stands latest
    /// over its range, so this scene loads it instead of
    /// clearing, as the `retained` judgement rules.
    pub(crate) fn guest_colour_loads(&self, key: ColourKey, clear_every_frame: bool) -> bool {
        let held: Vec<HeldColour> = self
            .guest_surfaces
            .colour
            .iter()
            .map(|surface| HeldColour {
                key: surface.key,
                gpu: true,
                cpu: false,
                reference: false,
                direct_view: false,
            })
            .collect();
        matches!(
            colour_start(key, &held, clear_every_frame),
            ColourStart::LoadGpu(_)
        )
    }

    /// The colour surfaces earlier passes in the chain
    /// recording now wrote, in record order: the
    /// standing overlay a later overlapping pass seeds
    /// from, judged in `retained`. A surface an earlier
    /// chain left standing is no seed writer, however
    /// it overlaps.
    pub(crate) fn guest_chain_colour_keys(&self) -> Vec<ColourKey> {
        if self.guest_surfaces.chain == 0 {
            return Vec::new();
        }
        self.guest_surfaces
            .colour
            .iter()
            .filter(|surface| surface.written_chain == self.guest_surfaces.chain)
            .map(|surface| surface.key)
            .collect()
    }

    /// The retained depth keys standing at one address
    /// and extent, whatever format or count spells them:
    /// the candidates a load resolves against.
    pub(crate) fn guest_depth_candidates(
        &self,
        addr: u32,
        width: u32,
        height: u32,
    ) -> Vec<DepthKey> {
        self.guest_surfaces
            .depth
            .iter()
            .filter(|surface| !surface.sample_only)
            .map(|surface| surface.key)
            .filter(|key| key.addr == addr && key.width == width && key.height == height)
            .collect()
    }

    /// The copies filling one memory window from the
    /// retained colour surfaces standing in the store, in
    /// record order, each naming its surface by identity,
    /// gathered into the caller's standing shell whole.
    /// A window meeting no surface fills nothing; one
    /// splitting a texel refuses by name in the window
    /// judgement. The scene's own surfaces are judged in
    /// `guest` first, under the refusal family; this
    /// answers for earlier surfaces only where the caller
    /// has ruled its own out. The standing surfaces,
    /// their keys and the judged copies gather in the
    /// recorder's scratches beside the shell, cleared
    /// whole between windows, priced as they stand.
    pub(crate) fn guest_window_fills(
        &mut self,
        addr: u32,
        bytes: u64,
        out: &mut Vec<(ColourKey, FillCopy)>,
    ) -> Result<(), WindowRefusal> {
        debug_assert!(out.is_empty());
        if self.guest_surfaces.colour.is_empty() || bytes == 0 {
            return Ok(());
        }
        // A raw surface's guest bytes are its image
        // words whole, so a window fills from it as from
        // a plain one; every other non-plain surface
        // stores decoded texels no copy spells as guest
        // bytes, and a window meeting one refuses, as
        // the proven chain refuses it.
        if let Some(surface) = self.guest_surfaces.colour.iter().find(|surface| {
            surface.key.format != 0
                && !surface.key.kind().is_raw64()
                && surface.key.overlaps_range(addr, bytes)
        }) {
            return Err(WindowRefusal {
                reason: crate::renderer::refusal::IneligibleReason::MemoryWindow,
                detail: format!(
                    "window overlaps retained non-plain surface {:#x} format {:#x}",
                    surface.key.addr, surface.key.format
                ),
            });
        }
        let mut pricing = PlanListPricing::default();
        let mut surfaces = std::mem::take(&mut self.guest_window_surfaces);
        let mut keys = std::mem::take(&mut self.guest_window_surface_keys);
        surfaces.clear();
        keys.clear();
        let stood = surfaces.capacity();
        let keys_stood = keys.capacity();
        for surface in self
            .guest_surfaces
            .colour
            .iter()
            .filter(|surface| surface.key.format == 0 || surface.key.kind().is_raw64())
        {
            pricing.push(
                &mut surfaces,
                FillSurface {
                    addr: surface.key.addr,
                    width: surface.key.width,
                    height: surface.key.height,
                    stride_px: surface.key.stride_px,
                    guest_bpp: if surface.key.kind().is_raw64() { 8 } else { 4 },
                },
            );
            pricing.push(&mut keys, surface.key);
        }
        pricing.stood(&surfaces, stood);
        pricing.stood(&keys, keys_stood);
        let mut copies = std::mem::take(&mut self.guest_window_copies);
        let judged = judge_window_fill_into(addr, bytes, &surfaces, &mut copies, &mut pricing);
        if judged.is_ok() {
            let stood = out.capacity();
            pricing.reserve(out, copies.len());
            pricing.stood(out, stood);
            out.extend(copies.iter().map(|copy| (keys[copy.surface], *copy)));
        }
        copies.clear();
        self.guest_window_copies = copies;
        surfaces.clear();
        keys.clear();
        self.guest_window_surfaces = surfaces;
        self.guest_window_surface_keys = keys;
        self.note_window_list_pricing(pricing);
        judged
    }

    /// Whether a guest range meets a retained depth or
    /// stencil plane standing in the store, priced as the
    /// held surface spells its planes. A memory window
    /// meeting one reads pixels no colour copy spells, so
    /// planning refuses it by name rather than binding
    /// stale captured bytes.
    pub(crate) fn guest_range_meets_retained_depth(&self, addr: u32, bytes: u64) -> bool {
        self.held_depth()
            .iter()
            .any(|held| held.overlaps_range(addr, bytes))
    }

    /// Whether a guest range meets a plane written in
    /// the chain recording now, at its own priced
    /// ranges, stride and all: the cheap superset a
    /// mixed judgement prices before it walks the
    /// writers whole. A plane only an earlier chain
    /// stored injects nothing into this chain's
    /// reconstruction and claims nothing here.
    pub(crate) fn guest_range_meets_plane_ranges(&self, addr: u32, bytes: u64) -> bool {
        self.guest_surfaces
            .depth
            .iter()
            .filter(|surface| {
                surface.written_chain == self.guest_surfaces.chain && self.guest_surfaces.chain != 0
            })
            .any(|surface| {
                surface.ranges.iter().any(|&(plane_addr, plane_bytes)| {
                    plane_addr != 0
                        && plane_bytes > 0
                        && u64::from(addr) < u64::from(plane_addr).saturating_add(plane_bytes)
                        && u64::from(plane_addr) < u64::from(addr).saturating_add(bytes)
                })
            })
    }

    /// The mixed byte space standing over a descriptor:
    /// the colour surfaces that could anchor or cover
    /// it and every writer in the order it wrote last,
    /// colour before plane within one commit, the depth
    /// store being the later write within a pass. A
    /// plane writer injects only where its guest form
    /// stands exact; otherwise it stands by its ranges
    /// alone and a byte it wrote last refuses.
    pub(crate) fn guest_byte_writers(
        &self,
        addr: u32,
        span: u64,
        unwritten: bool,
    ) -> (Vec<ColourKey>, Vec<ByteWriter>) {
        let surfaces = self.guest_colour_meeting(
            1,
            u64::from(addr).saturating_add(span).saturating_sub(1),
            unwritten,
        );
        let mut ordered: Vec<(u64, bool, ByteWriter)> = Vec::new();
        for (index, key) in surfaces.iter().enumerate() {
            let written = self
                .guest_surfaces
                .colour
                .iter()
                .find(|surface| surface.key == *key)
                .map_or(0, |surface| surface.written);
            ordered.push((written, false, ByteWriter::Colour(index)));
        }
        for surface in self.guest_surfaces.depth.iter().filter(|surface| {
            surface.written_chain == self.guest_surfaces.chain && self.guest_surfaces.chain != 0
        }) {
            ordered.push((
                surface.written,
                true,
                ByteWriter::Plane {
                    ranges: surface.ranges,
                    writer: surface.writer,
                },
            ));
        }
        ordered.sort_by_key(|&(written, plane, _)| (written, plane));
        (
            surfaces,
            ordered.into_iter().map(|(_, _, writer)| writer).collect(),
        )
    }

    /// The retained surface one injection reads: the
    /// newest standing surface spelling the writer
    /// whole, where this chain wrote it or the
    /// descriptor's guest bytes stand unwritten, the
    /// same witness an exact plane sample names. Its
    /// key, whether it stands only for this chain's
    /// sample, and whether its image samples.
    pub(crate) fn guest_plane_source(
        &self,
        writer: PlaneWriter,
        unwritten: bool,
    ) -> Option<(DepthKey, bool, bool)> {
        let surface = self
            .guest_surfaces
            .depth
            .iter()
            .rev()
            .find(|surface| surface.writer == Some(writer))?;
        let written =
            surface.written_chain == self.guest_surfaces.chain && self.guest_surfaces.chain != 0;
        (written || unwritten).then_some((surface.key, surface.sample_only, surface.sampleable))
    }

    /// The retained depth surface one exact plane
    /// descriptor names, newest first: plane address
    /// and the raster extent or the stored sample grid
    /// whole. Answers its key, whether it stands only
    /// for this chain's sample, whether this chain
    /// wrote it, and whether its image samples per
    /// sample and carries a stencil aspect.
    pub(crate) fn guest_depth_sample(
        &self,
        addr: u32,
        width: u32,
        height: u32,
        stencil_plane: bool,
    ) -> Option<(DepthKey, bool, bool, bool, bool)> {
        if addr == 0 {
            return None;
        }
        self.guest_surfaces.depth.iter().rev().find_map(|surface| {
            let plane_addr = if stencil_plane {
                surface.stencil_addr
            } else {
                surface.key.addr
            };
            let (scale_x, scale_y) = super::super::msaa::grid_scale(surface.key.samples);
            let raster = surface.key.width == width && surface.key.height == height;
            let stored = surface.key.width.checked_mul(scale_x) == Some(width)
                && surface.key.height.checked_mul(scale_y) == Some(height);
            (plane_addr == addr && (raster || stored)).then_some((
                surface.key,
                surface.sample_only,
                surface.written_chain == self.guest_surfaces.chain
                    && self.guest_surfaces.chain != 0,
                surface.sampleable,
                super::super::state::DepthFormat::from_word(surface.key.format_word as u32)
                    .is_some_and(|format| format.has_stencil()),
            ))
        })
    }

    /// The retained depth image one plane sample
    /// converts, with the layout it stands in, by the
    /// identity planning named. `None` where it no
    /// longer stands, which recording refuses rather
    /// than guessing.
    pub(super) fn guest_depth_image(
        &self,
        key: DepthKey,
        sample_only: bool,
    ) -> Option<(vk::Image, vk::ImageLayout)> {
        self.guest_surfaces
            .depth
            .iter()
            .rev()
            .find(|surface| surface.key == key && surface.sample_only == sample_only)
            .or_else(|| {
                self.guest_surfaces
                    .depth
                    .iter()
                    .rev()
                    .find(|surface| surface.key == key)
            })
            .map(|surface| (surface.image.image, surface.layout))
    }

    /// Open one chain's retained bookkeeping: surfaces
    /// kept only for a sample in an earlier chain end
    /// here, as the guest never stored them.
    pub(crate) fn begin_guest_chain_surfaces(&mut self) {
        self.guest_surfaces.chain += 1;
        self.guest_surfaces.chain_planes.clear();
        self.guest_surfaces.chain_superseded.clear();
        self.discard_sampled_depth();
    }

    /// Retire every surface retained only for a sample:
    /// its chain finished, so nothing may load or
    /// sample it as its own again.
    pub(crate) fn discard_sampled_depth(&mut self) {
        let at: Vec<usize> = self
            .guest_surfaces
            .depth
            .iter()
            .enumerate()
            .filter(|(_, surface)| surface.sample_only)
            .map(|(at, _)| at)
            .collect();
        self.retire_depth(&at);
    }

    /// The retained colour image one window fill copies
    /// from, with the layout it stands in, by the identity
    /// planning named. `None` where it no longer stands,
    /// which recording refuses rather than guessing.
    pub(super) fn guest_fill_source(&self, key: ColourKey) -> Option<(vk::Image, vk::ImageLayout)> {
        self.guest_surfaces
            .colour
            .iter()
            .find(|surface| surface.key == key)
            .map(|surface| (surface.image.image, surface.layout))
    }

    /// The retained colour keys a guest range meets, in
    /// record order, that claim the descriptor: a
    /// surface this chain wrote answers whatever guest
    /// memory holds, and one only an earlier chain
    /// stored answers where the guest bytes stand
    /// unwritten, the captured bytes standing as a
    /// recycled allocation's own where they do not. A
    /// texture naming one exact binds its image, and
    /// one meeting a surface inexactly reads pixels
    /// the captured bytes do not hold.
    pub(crate) fn guest_colour_meeting(
        &self,
        addr: u32,
        bytes: u64,
        unwritten: bool,
    ) -> Vec<ColourKey> {
        if addr == 0 || bytes == 0 {
            return Vec::new();
        }
        self.guest_surfaces
            .colour
            .iter()
            .filter(|surface| {
                unwritten
                    || (surface.written_chain == self.guest_surfaces.chain
                        && self.guest_surfaces.chain != 0)
            })
            .map(|surface| surface.key)
            .filter(|key| {
                u64::from(addr) < u64::from(key.addr).saturating_add(key.bytes())
                    && u64::from(key.addr) < u64::from(addr).saturating_add(bytes)
            })
            .collect()
    }

    /// Whether a guest range meets a plane an earlier
    /// pass in the chain recording now named, at the
    /// ranges that pass priced: the claim an inexact
    /// descriptor refuses under, stored or not. A
    /// plane only an earlier chain stored stands in
    /// no chain's list and claims nothing inexact.
    pub(crate) fn guest_chain_plane_claim(&self, addr: u32, bytes: u64) -> bool {
        addr != 0
            && bytes > 0
            && self.guest_surfaces.chain_planes.iter().any(|plane| {
                plane.ranges.iter().any(|&(plane_addr, plane_bytes)| {
                    plane_addr != 0
                        && plane_bytes > 0
                        && u64::from(addr) < u64::from(plane_addr).saturating_add(plane_bytes)
                        && u64::from(plane_addr) < u64::from(addr).saturating_add(bytes)
                })
            })
    }

    /// Whether a descriptor's sampled tight rows meet
    /// a plane an earlier pass in the chain named: the
    /// claim a zero base refuses under, priced at the
    /// bytes sampling reads rather than the priced
    /// span's padding and tails.
    pub(crate) fn guest_chain_plane_tight_claim(&self, descriptor: &SampleDescriptor) -> bool {
        self.guest_surfaces.chain_planes.iter().any(|plane| {
            plane.ranges.iter().any(|&(plane_addr, plane_bytes)| {
                descriptor_tight_intersects_range(descriptor, plane_addr, plane_bytes)
            })
        })
    }

    /// Whether a guest range meets a colour surface a
    /// depth store superseded in the chain recording
    /// now: no standing surface answers those bytes,
    /// so a descriptor naming them refuses whole
    /// named rather than binding the stale snapshot
    /// the earlier render replaced.
    pub(crate) fn guest_chain_superseded_claim(&self, addr: u32, bytes: u64) -> bool {
        addr != 0
            && bytes > 0
            && self
                .guest_surfaces
                .chain_superseded
                .iter()
                .any(|&(surface_addr, surface_bytes)| {
                    u64::from(addr) < u64::from(surface_addr).saturating_add(surface_bytes)
                        && u64::from(surface_addr) < u64::from(addr).saturating_add(bytes)
                })
    }

    /// Whether a guest range meets a retained colour
    /// surface a chain wrote: the claim an unwritten
    /// descriptor refuses under where no substitution
    /// serves it, the single-scene entry above all. A
    /// surface a single scene wrote claims nothing,
    /// as the proven store holds chain surfaces alone.
    pub(crate) fn guest_retained_overlaps(&self, addr: u32, bytes: u64) -> bool {
        addr != 0
            && bytes > 0
            && self.guest_surfaces.colour.iter().any(|surface| {
                surface.chain_written
                    && u64::from(addr)
                        < u64::from(surface.key.addr).saturating_add(surface.key.bytes())
                    && u64::from(surface.key.addr) < u64::from(addr).saturating_add(bytes)
            })
    }

    /// The chain recording now, counted at its open:
    /// a texture plan judged in one chain never
    /// replays in another, where the plane claims and
    /// written witnesses it judged against stand
    /// spelled afresh whole.
    pub(crate) fn guest_chain_id(&self) -> u64 {
        self.guest_surfaces.chain
    }

    /// Every retained fact one descriptor's plan
    /// judges from over its guest range, folded in
    /// store order: the colour and depth surfaces
    /// meeting the range whole - key, identity, the
    /// commit that wrote each last and the witnesses
    /// beside it - the planes this chain named over
    /// it, and the colour a depth store superseded
    /// there. A later scene folding the same mix
    /// stands in the store the plan judged against,
    /// so its serving or retained plan replays whole
    /// instead of judging the claims, meeting,
    /// overlay and writers afresh a scene; any pass
    /// writing, retiring or superseding a surface
    /// over the range moves the mix and the plan
    /// judges fresh. Surfaces meeting nothing the
    /// descriptor names fold nowhere, however the
    /// passes between wrote them.
    pub(crate) fn guest_plan_store_mix(&self, addr: u32, bytes: u64) -> u64 {
        let store = &self.guest_surfaces;
        let mut hash = 0x9e37_79b9_7f4a_7c15u64 ^ store.chain.rotate_left(23);
        let mut fold = |word: u64| {
            hash ^= word.wrapping_add(0x9e37_79b9_7f4a_7c15);
            hash = hash.rotate_left(13).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        };
        let meets = |range_addr: u32, range_bytes: u64| {
            range_addr != 0
                && range_bytes > 0
                && u64::from(addr) < u64::from(range_addr).saturating_add(range_bytes)
                && u64::from(range_addr) < u64::from(addr).saturating_add(bytes)
        };
        for surface in &store.colour {
            let key = surface.key;
            if meets(key.addr, key.bytes()) {
                fold(1);
                fold(surface.id);
                fold(u64::from(key.addr));
                fold(u64::from(key.width) | u64::from(key.height) << 32);
                fold(u64::from(key.stride_px) | u64::from(key.format) << 32);
                fold(
                    u64::from(key.gamma)
                        | u64::from(surface.chain_written) << 1
                        | u64::from(surface.written_chain == store.chain && store.chain != 0) << 2,
                );
                fold(surface.written);
            }
        }
        for surface in &store.depth {
            if surface.key.addr == addr
                || surface.stencil_addr == addr
                || surface.ranges.iter().any(|&(at, len)| meets(at, len))
            {
                fold(2);
                fold(u64::from(surface.key.addr));
                fold(u64::from(surface.key.width) | u64::from(surface.key.height) << 32);
                fold(
                    surface.key.format_word as i64 as u64
                        ^ u64::from(surface.key.samples).rotate_left(17),
                );
                fold(u64::from(surface.stencil_addr));
                fold(
                    u64::from(surface.sample_only)
                        | u64::from(surface.sampleable) << 1
                        | u64::from(surface.written_chain == store.chain && store.chain != 0) << 2,
                );
                fold(surface.written);
                for &(at, len) in &surface.ranges {
                    fold(u64::from(at));
                    fold(len);
                }
                match surface.writer {
                    Some(writer) => {
                        fold(1);
                        fold(u64::from(writer.depth_addr));
                        fold(u64::from(writer.stencil_addr));
                        fold(u64::from(writer.width) | u64::from(writer.height) << 32);
                        fold(
                            u64::from(writer.stride_samples) | u64::from(writer.guest_format) << 32,
                        );
                        fold(u64::from(writer.tiled));
                    }
                    None => fold(0),
                }
            }
        }
        for plane in &store.chain_planes {
            if plane.ranges.iter().any(|&(at, len)| meets(at, len)) {
                fold(3);
                for &(at, len) in &plane.ranges {
                    fold(u64::from(at));
                    fold(len);
                }
            }
        }
        for &(at, len) in &store.chain_superseded {
            if meets(at, len) {
                fold(4);
                fold(u64::from(at));
                fold(len);
            }
        }
        hash
    }

    /// The retained colour image and view one exact
    /// sampled source binds, with the layout it stands
    /// in. `None` where it no longer stands, which
    /// recording refuses rather than guessing.
    pub(super) fn guest_sample_source(
        &self,
        key: ColourKey,
    ) -> Option<(vk::Image, vk::ImageView, vk::ImageLayout)> {
        self.guest_surfaces
            .colour
            .iter()
            .find(|surface| surface.key == key)
            .map(|surface| (surface.image.image, surface.image.view, surface.layout))
    }

    /// The descriptor identity of the retained colour
    /// surface under one key, zero where none stands.
    pub(super) fn guest_sample_identity(&self, key: ColourKey) -> u64 {
        self.guest_surfaces
            .colour
            .iter()
            .find(|surface| surface.key == key)
            .map_or(0, |surface| surface.id)
    }

    /// The retained colour image under its plain view:
    /// byte work reads stored texels whole, never the
    /// gamma decode its own view spells.
    pub(super) fn guest_plain_source(
        &self,
        key: ColourKey,
    ) -> Option<(vk::Image, vk::ImageView, vk::ImageLayout)> {
        self.guest_surfaces
            .colour
            .iter()
            .find(|surface| surface.key == key)
            .map(|surface| {
                (
                    surface.image.image,
                    surface.image.present_view.unwrap_or(surface.image.view),
                    surface.layout,
                )
            })
    }

    /// The retained store stated whole for fact
    /// extraction, in record order: colour surfaces
    /// standing, the ranges a depth store superseded in
    /// this chain claiming as surfaces no fill serves,
    /// the chain-written colour the seed reads, depth
    /// plane ranges earlier passes named, and the depth
    /// store a load resolves against.
    pub(crate) fn extraction_store(&self) -> ExtractionStore {
        let chain = self.guest_surfaces.chain;
        let surface = |key: ColourKey, standing: bool, chain_written: bool, claims: bool| {
            EarlierColourSurface {
                addr: key.addr,
                width: key.width,
                height: key.height,
                stride_px: key.stride_px,
                format: key.format,
                gamma: key.gamma,
                standing,
                chain_written,
                claims,
            }
        };
        let mut earlier_colour: Vec<EarlierColourSurface> = self
            .guest_surfaces
            .colour
            .iter()
            .map(|held| {
                surface(
                    held.key,
                    true,
                    chain != 0 && held.written_chain == chain,
                    held.chain_written,
                )
            })
            .collect();
        earlier_colour.extend(
            self.guest_surfaces
                .chain_superseded
                .iter()
                .map(|&(addr, bytes)| EarlierColourSurface {
                    addr,
                    // One byte a texel at the alpha spelling:
                    // the priced range stands exact whole.
                    width: u32::try_from(bytes).unwrap_or(u32::MAX),
                    height: 1,
                    stride_px: u32::try_from(bytes).unwrap_or(u32::MAX),
                    format: 0x8080_0000,
                    gamma: false,
                    standing: false,
                    chain_written: true,
                    claims: true,
                }),
        );
        let chain_colour = if chain == 0 {
            Vec::new()
        } else {
            self.guest_surfaces
                .colour
                .iter()
                .filter(|held| held.written_chain == chain)
                .map(|held| surface(held.key, true, true, true))
                .collect()
        };
        let mut earlier_depth_ranges: Vec<(u32, u64)> = self
            .guest_surfaces
            .depth
            .iter()
            .flat_map(|held| held.ranges)
            .filter(|&(addr, bytes)| addr != 0 && bytes > 0)
            .collect();
        earlier_depth_ranges.extend(
            self.guest_surfaces
                .chain_planes
                .iter()
                .flat_map(|plane| plane.ranges)
                .filter(|&(addr, bytes)| addr != 0 && bytes > 0),
        );
        // The plane writers whole beside their ranges:
        // retained depth surfaces by their key, then
        // this chain's planes in pass order, so a
        // chain-window refusal spells its writer.
        let mut earlier_depth_planes: Vec<EarlierDepthPlane> = self
            .guest_surfaces
            .depth
            .iter()
            .map(|held| {
                let (scale_x, scale_y) = grid_scale(held.key.samples);
                EarlierDepthPlane {
                    ranges: held.ranges,
                    depth_addr: held.key.addr,
                    stencil_addr: held.stencil_addr,
                    colour_addr: 0,
                    width: held.key.width,
                    height: held.key.height,
                    scale_x,
                    scale_y,
                }
            })
            .collect();
        earlier_depth_planes.extend(self.guest_surfaces.chain_planes.iter().copied());
        let retained_depth = self
            .guest_surfaces
            .depth
            .iter()
            .filter(|held| !held.sample_only)
            .map(|held| RetainedDepthSurface {
                addr: held.key.addr,
                width: held.key.width,
                height: held.key.height,
                format_word: held.key.format_word as u32,
                samples: held.key.samples,
                stencil_addr: held.stencil_addr,
                pending: chain != 0 && held.written_chain == chain,
            })
            .collect();
        ExtractionStore {
            earlier_colour,
            chain_colour,
            earlier_depth_ranges,
            earlier_depth_planes,
            retained_depth,
        }
    }

    /// The cache occupancy extraction prices its hard
    /// caps against: guest pipelines and samplers held,
    /// and the auxiliary conversion pipelines as the
    /// depth-convert occupancy.
    pub(crate) fn extraction_resources(&self) -> ResourceState {
        ResourceState {
            pipeline_cache: self.guest_pipelines.len(),
            sampler_cache: self.guest_samplers.len(),
            depth_converts: self.guest_surfaces.aux_pipelines.len()
                + self.guest_surfaces.depth_aux_pipelines.len()
                + self.guest_surfaces.patch_pipelines.len(),
        }
    }

    /// Retained counts and accounted bytes, for the
    /// recorder summary line.
    pub(crate) fn guest_surface_summary(&self) -> (usize, usize, u64) {
        let bytes = self
            .guest_surfaces
            .colour
            .iter()
            .map(|surface| surface.key.bytes())
            .chain(
                self.guest_surfaces
                    .depth
                    .iter()
                    .map(|surface| surface.key.retained_bytes() as u64),
            )
            .sum();
        (
            self.guest_surfaces.colour.len(),
            self.guest_surfaces.depth.len(),
            bytes,
        )
    }

    fn held_colour(&self) -> Vec<HeldColour> {
        self.guest_surfaces
            .colour
            .iter()
            .map(|surface| HeldColour {
                key: surface.key,
                gpu: true,
                cpu: false,
                reference: false,
                direct_view: false,
            })
            .collect()
    }

    fn held_depth(&self) -> Vec<HeldDepth> {
        self.guest_surfaces
            .depth
            .iter()
            .map(|surface| HeldDepth {
                key: surface.key,
                stencil_addr: surface.stencil_addr,
            })
            .collect()
    }

    fn retire_colour(&mut self, indices: &[usize]) {
        let mut indices: Vec<usize> = indices.to_vec();
        indices.sort_unstable();
        indices.dedup();
        for at in indices.into_iter().rev() {
            let mut surface = self.guest_surfaces.colour.remove(at);
            if let Some(pending) = surface.pending.take() {
                self.retire_guest_image(pending.image);
            }
            self.retire_guest_image(surface.image);
        }
    }

    fn retire_depth(&mut self, indices: &[usize]) {
        let mut indices: Vec<usize> = indices.to_vec();
        indices.sort_unstable();
        indices.dedup();
        for at in indices.into_iter().rev() {
            let surface = self.guest_surfaces.depth.remove(at);
            self.retire_guest_image(surface.image);
        }
    }

    /// Retire the depth surfaces a commit overwrote,
    /// sparing one this chain wrote: a later reader in
    /// the chain still reconstructs its bytes where
    /// the overwriting write never landed, ordered by
    /// the commit that wrote each last. The spared
    /// surface stands for that sample alone from here:
    /// it no longer answers a load as the guest plane
    /// whole, and it ends with the chain.
    fn retire_depth_sparing_chain(&mut self, indices: &[usize]) {
        let chain = self.guest_surfaces.chain;
        let mut retire: Vec<usize> = Vec::new();
        for &at in indices {
            match self.guest_surfaces.depth.get_mut(at) {
                Some(surface) if chain != 0 && surface.written_chain == chain => {
                    surface.sample_only = true;
                }
                _ => retire.push(at),
            }
        }
        self.retire_depth(&retire);
    }

    /// One retired image: destroyed now, or held in
    /// the graveyard where a deferred commit retired
    /// it under its own in-flight submission.
    fn retire_guest_image(&mut self, image: GuestImage) {
        if self.guest_surfaces.defer_retire {
            self.guest_surfaces.graveyard.push(image);
        } else {
            self.recycle_guest_image(image);
        }
    }

    /// Return one image to the pool for a later scene
    /// of the same shape, or destroy it past the cap.
    /// The caller proved nothing submitted still names
    /// it: a fence completed, the device idled, or it
    /// never submitted.
    pub(super) fn recycle_guest_image(&mut self, image: GuestImage) {
        let held: u64 = self
            .guest_surfaces
            .pool
            .iter()
            .map(|held| held.shape.bytes())
            .sum();
        if self.guest_surfaces.pool.len() >= IMAGE_POOL_CAP
            || held + image.shape.bytes() > IMAGE_POOL_BYTES
        {
            self.destroy_guest_image(image);
        } else {
            self.guest_surfaces.pool.push(image);
        }
    }

    /// Pooled images held and the created and reused
    /// counts, for the summary line.
    pub(crate) fn guest_pool_summary(&self) -> (usize, u64, u64, u64) {
        (
            self.guest_surfaces.pool.len(),
            self.guest_surfaces.pool_created,
            self.guest_surfaces.pool_reused,
            self.guest_surfaces.pool_transient,
        )
    }

    /// Deferred, materialised, partial and adopted
    /// raw expansions, for the summary line.
    pub(crate) fn guest_expand_summary(&self) -> (u64, u64, u64, u64) {
        (
            self.guest_surfaces.expand_deferred,
            self.guest_surfaces.expand_materialised,
            self.guest_surfaces.expand_partial,
            self.guest_surfaces.expand_adopted,
        )
    }

    /// Destroy every graveyard image: the finish
    /// fence completed, so nothing submitted names
    /// them any more.
    pub(super) fn flush_guest_graveyard(&mut self) {
        for image in std::mem::take(&mut self.guest_surfaces.graveyard) {
            self.recycle_guest_image(image);
        }
        for entry in std::mem::take(&mut self.guest_texture_graveyard) {
            self.destroy_texture_image(entry.image, entry.memory, entry.view);
        }
    }

    /// Graveyard images awaiting the finish fence.
    pub(crate) fn guest_graveyard_held(&self) -> usize {
        self.guest_surfaces.graveyard.len()
    }

    /// A refused or failed non-empty scene names surfaces
    /// another writer draws instead: nothing retained
    /// over its colour or depth ranges may stand as what
    /// the guest memory holds. An empty scene never
    /// reaches here; it disturbs nothing.
    pub(crate) fn invalidate_guest_ranges(
        &mut self,
        colour: Option<(u32, u64)>,
        depth: &[(u32, u64)],
    ) {
        if let Some((addr, range)) = colour {
            self.invalidate_resident_textures(addr, range);
            let held = self.held_colour();
            let at = invalidate_colour(&held, addr, range, None);
            self.retire_colour(&at);
            let held = self.held_depth();
            let at = invalidate_depth(&held, addr, range, None);
            self.retire_depth(&at);
        }
        for &(addr, range) in depth {
            if addr == 0 {
                continue;
            }
            self.invalidate_resident_textures(addr, range);
            let held = self.held_depth();
            let at = invalidate_depth(&held, addr, range, None);
            self.retire_depth(&at);
            let held = self.held_colour();
            let at = invalidate_colour(&held, addr, range, None);
            self.retire_colour(&at);
        }
    }

    fn retained_colour_at(
        &mut self,
        plan: &GuestScenePlan,
    ) -> Result<Option<usize>, RecorderError> {
        if !plan.retain_colour {
            return Ok(None);
        }
        if let Some(at) = self
            .guest_surfaces
            .colour
            .iter()
            .position(|surface| surface.key == plan.colour_key)
        {
            return Ok(Some(at));
        }
        let (width, height) = plan.stored_extent();
        // A later scene may read this picture in place
        // as its own input attachment, so the image
        // carries that usage exactly where the device
        // offers it; where it does not, the gate denies
        // the in-place read. The transfer destination
        // stands whole either way: an overlapping chain
        // pass seeds its picture by copying the overlay
        // crops into it.
        let input_usage = if self.dest_input_format_offered(plan.colour_kind, 1, false) {
            vk::ImageUsageFlags::INPUT_ATTACHMENT
        } else {
            vk::ImageUsageFlags::empty()
        };
        let image = self.guest_image(
            colour_format(plan.colour_kind),
            width,
            height,
            1,
            vk::ImageUsageFlags::COLOR_ATTACHMENT
                | vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::TRANSFER_SRC
                | vk::ImageUsageFlags::TRANSFER_DST
                | input_usage,
            vk::ImageAspectFlags::COLOR,
            // Mutable where a later sample binds the
            // texels through another view whole: the
            // byte kinds across gamma and signed
            // reinterpretations, and raw64 through its
            // half and float word views.
            matches!(
                plan.colour_kind,
                super::super::state::ColourKind::Unorm8
                    | super::super::state::ColourKind::Srgb8
                    | super::super::state::ColourKind::Raw64
            ),
        )?;
        let id = self.next_desc_identity();
        self.guest_surfaces.colour.push(RetainedColour {
            id,
            key: plan.colour_key,
            image,
            pending: None,
            layout: vk::ImageLayout::UNDEFINED,
            last_used: self.guest_surfaces.sequence,
            written: 0,
            written_chain: 0,
            chain_written: false,
        });
        Ok(Some(self.guest_surfaces.colour.len() - 1))
    }

    fn retained_depth_at(&mut self, plan: &GuestScenePlan) -> Result<Option<usize>, RecorderError> {
        let Some(depth) = plan.depth else {
            return Ok(None);
        };
        let Some(key) = depth.store else {
            return Ok(None);
        };
        // A store for a sample alone reuses only a
        // surface kept the same way, never the committed
        // surface at its key, whose contents a later
        // chain may still name; a guest store adopts
        // the newest surface at its key whole, a sampled
        // one included, and commit promotes it.
        if let Some(at) =
            self.guest_surfaces.depth.iter().rposition(|surface| {
                surface.key == key && (!depth.sample_store || surface.sample_only)
            })
        {
            self.guest_surfaces.depth[at].stencil_addr = depth.stencil_addr;
            self.guest_surfaces.depth[at].writer = depth.writer;
            self.guest_surfaces.depth[at].ranges = depth.ranges;
            return Ok(Some(at));
        }
        let sampled = self.depth_sampled_usage(depth.format, plan.samples);
        let image = self.guest_image(
            vk::Format::from_raw(depth.format.word() as i32),
            plan.width,
            plan.height,
            plan.samples,
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
                | vk::ImageUsageFlags::TRANSFER_SRC
                | vk::ImageUsageFlags::TRANSFER_DST
                | sampled,
            vk::ImageAspectFlags::from_raw(depth.format.aspect_word()),
            false,
        )?;
        self.guest_surfaces.depth.push(RetainedDepth {
            key,
            stencil_addr: depth.stencil_addr,
            image,
            layout: vk::ImageLayout::UNDEFINED,
            last_used: self.guest_surfaces.sequence,
            sampleable: !sampled.is_empty(),
            sample_only: depth.sample_store,
            written_chain: self.guest_surfaces.chain,
            writer: depth.writer,
            ranges: depth.ranges,
            written: 0,
        });
        Ok(Some(self.guest_surfaces.depth.len() - 1))
    }

    /// Prepare one scene's attachments whole. On any
    /// failure the transient work dies and a retained
    /// surface created for this scene dies with it, so a
    /// half-prepared scene leaves nothing standing.
    pub(super) fn prepare_guest_attachments(
        &mut self,
        plan: &GuestScenePlan,
        readback: bool,
    ) -> Result<GuestAttachments, RecorderError> {
        let colour_before = self.guest_surfaces.colour.len();
        let depth_before = self.guest_surfaces.depth.len();
        match self.prepare_guest_attachments_inner(plan, readback) {
            Ok(attachments) => Ok(attachments),
            Err(why) => {
                if self.guest_surfaces.colour.len() > colour_before {
                    let at = self.guest_surfaces.colour.len() - 1;
                    self.retire_colour(&[at]);
                }
                if self.guest_surfaces.depth.len() > depth_before {
                    let at = self.guest_surfaces.depth.len() - 1;
                    self.retire_depth(&[at]);
                }
                Err(why)
            }
        }
    }

    fn prepare_guest_attachments_inner(
        &mut self,
        plan: &GuestScenePlan,
        readback: bool,
    ) -> Result<GuestAttachments, RecorderError> {
        let mut transient: Vec<GuestImage> = Vec::new();
        let mut framebuffers: Vec<vk::Framebuffer> = Vec::new();
        let mut extra_views: Vec<vk::ImageView> = Vec::new();
        let mut pool: Option<vk::DescriptorPool> = None;
        let built = (|| -> Result<GuestAttachments, RecorderError> {
            self.judge_framebuffer("guest", plan.width, plan.height, 1)?;
            let colour_at = self.retained_colour_at(plan)?;
            let depth_at = self.retained_depth_at(plan)?;
            let (stored_width, stored_height) = plan.stored_extent();

            // The retained grids this pass reads, each
            // by the rectangle it names where the reader
            // spells one - a seed or texture crop, a
            // direct conversion's window, a window fill
            // - a byte overlay by the rows its segments
            // name - and whole where it names none: an
            // exact source binding the grid, the seed
            // picture itself.
            // A live self window reads the attachment
            // the draws leave, never the grid, so it
            // names no read here. A pending raw picture
            // among the reads expands in the prerender:
            // its rectangle alone where every reader is
            // small, the whole grid where a reader
            // names it whole or the rectangle grows
            // past half the grid, and nothing where an
            // earlier partial expansion already wrote
            // the rectangle standing. This pass adopts
            // its own pending attachment as its load
            // whole instead, where no seed, overlay or
            // own-grid read stands between the samples
            // and the draws.
            let mut reads: Vec<(ColourKey, Option<AuxRect>)> = Vec::new();
            let note_read = |reads: &mut Vec<(ColourKey, Option<AuxRect>)>,
                                 key: ColourKey,
                                 rect: Option<AuxRect>| {
                match reads.iter_mut().find(|(held, _)| *held == key) {
                    Some((_, held)) => {
                        *held = match (*held, rect) {
                            (Some(held), Some(rect)) => Some(held.bounding(rect)),
                            _ => None,
                        };
                    }
                    None => reads.push((key, rect)),
                }
            };
            for crop in &plan.seed_crops {
                note_read(
                    &mut reads,
                    crop.key,
                    Some(AuxRect::new(crop.src_x, crop.src_y, crop.width, crop.height)),
                );
            }
            // A group naming no segment reads no texel
            // whole: its neighbours covered it, so it
            // names no rectangle here either.
            for group in plan.seed_bytes.iter().filter(|group| !group.segments.is_empty()) {
                note_read(
                    &mut reads,
                    group.key,
                    AuxRect::from_byte_segments(
                        group.key.width,
                        guest_bytes_per_pixel(group.key.format).unwrap_or(4),
                        &group.segments,
                    ),
                );
            }
            for draw in &plan.draws {
                for texture in draw.fragment_textures.iter().chain(&draw.vertex_textures) {
                    if texture.self_live {
                        continue;
                    }
                    if let Some(key) = texture.source {
                        note_read(&mut reads, key, None);
                    }
                    if let Some(direct) = texture.direct_convert.as_deref() {
                        // The rectangle each source's bytes
                        // stand in: the window whole where
                        // one aligned source walks at its
                        // own pitch, the row band the
                        // descriptor's byte span crosses
                        // otherwise, whole where that span
                        // names no row of the source.
                        let desc_bpp =
                            descriptor_bytes(direct.base_format).unwrap_or(4) as i64;
                        let span = i64::from(texture.height.saturating_sub(1))
                            * i64::from(direct.row_bytes)
                            + i64::from(texture.width) * desc_bpp
                            - 1;
                        for source in direct.sources() {
                            let guest_bpp =
                                guest_bytes_per_pixel(source.key.format).unwrap_or(4) as u64;
                            let pitch = u64::from(source.key.pitch_px()) * guest_bpp;
                            let rect = if direct.aligned
                                && u64::from(direct.row_bytes) == pitch
                                && source.byte_offset >= 0
                            {
                                let offset = source.byte_offset as u64;
                                Some(AuxRect::new(
                                    ((offset % pitch) / guest_bpp) as u32,
                                    (offset / pitch) as u32,
                                    texture.width,
                                    texture.height,
                                ))
                            } else {
                                let first = i64::from(source.byte_offset).max(0);
                                let last = (i64::from(source.byte_offset) + span)
                                    .min(source.key.bytes() as i64 - 1);
                                (pitch > 0 && first <= last).then(|| {
                                    let top = (first as u64 / pitch) as u32;
                                    let bottom = (last as u64 / pitch) as u32;
                                    AuxRect::new(
                                        0,
                                        top.min(source.key.height),
                                        source.key.width,
                                        bottom
                                            .saturating_add(1)
                                            .min(source.key.height)
                                            .saturating_sub(top.min(source.key.height)),
                                    )
                                })
                            };
                            note_read(&mut reads, source.key, rect);
                        }
                    }
                    for crop in &texture.crops {
                        note_read(
                            &mut reads,
                            crop.key,
                            Some(AuxRect::new(
                                crop.src_x, crop.src_y, crop.width, crop.height,
                            )),
                        );
                    }
                    for group in texture
                        .overlay_bytes
                        .iter()
                        .filter(|group| !group.segments.is_empty())
                    {
                        note_read(
                            &mut reads,
                            group.key,
                            AuxRect::from_byte_segments(
                                group.key.width,
                                guest_bytes_per_pixel(group.key.format).unwrap_or(4),
                                &group.segments,
                            ),
                        );
                    }
                }
                for fill in &draw.window_fills {
                    note_read(
                        &mut reads,
                        fill.key,
                        Some(AuxRect::new(fill.x, fill.y, fill.width, fill.rows)),
                    );
                }
            }
            let pending_shape = |surface: &RetainedColour| {
                surface.pending.as_ref().is_some_and(|pending| {
                    pending.samples == plan.samples
                        && pending.image.shape.width == plan.width
                        && pending.image.shape.height == plan.height
                        && pending.image.shape.format == colour_format(plan.colour_kind)
                        // A reader in place names this image
                        // as its input attachment whole: a
                        // pending image created without that
                        // usage cannot stand for it, so the
                        // grid materialises and a spelling
                        // carrying the usage replaces it.
                        && (!plan.dest_input
                            || pending
                                .image
                                .shape
                                .usage
                                .contains(vk::ImageUsageFlags::INPUT_ATTACHMENT))
                })
            };
            // The overlay seed crops paint into the
            // pass's own samples whole where the base
            // under them stands without a seed contract:
            // the adopted raw samples where a pending
            // attachment stands, or the transparent zero
            // where the seed's grace answers the rest or
            // the crops cover the stored extent entire.
            // No crop copy into the retained picture, no
            // whole-grid materialisation and no contract
            // seed stands then; the crops alone paint,
            // each over its rectangle. A crop source
            // spelling another gamma keeps the copy whole,
            // its stored bytes no shader load spells
            // exact through the other spelling, a raw64
            // target keeps the copy whole, its integer
            // lanes no float crop load spells, and a draw
            // reading its own grid keeps the picture the
            // crops copied into.
            let pending_stands =
                colour_at.is_some_and(|at| pending_shape(&self.guest_surfaces.colour[at]));
            let mut cover_pricing = PlanListPricing::default();
            let crops_cover_whole = !plan.seed_crops.is_empty()
                && crops_cover(
                    stored_width,
                    stored_height,
                    &plan.seed_crops,
                    &mut cover_pricing,
                );
            self.note_row_cover_pricing(
                cover_pricing.allocs,
                cover_pricing.bytes,
                cover_pricing.reused,
            );
            let seed_crop_paint = plan.samples > 1
                && plan.scale == 1
                && plan.colour_kind != super::super::state::ColourKind::Raw64
                && !plan.seed_crops.is_empty()
                && plan.seed_bytes.is_empty()
                && plan.seed_decode.is_none()
                && plan
                    .seed_crops
                    .iter()
                    .all(|crop| crop.key.gamma == plan.colour_key.gamma)
                && !reads.iter().any(|(key, _)| *key == plan.colour_key)
                && (plan.seed_zero
                    || crops_cover_whole
                    || (plan.raw && pending_stands));
            let seed_base_clear =
                seed_crop_paint && (plan.seed_zero || crops_cover_whole || !plan.raw);
            // The byte or decode seed paints the pass's
            // own samples direct from the scratch rows
            // its groups paint whole, where no draw
            // reads the retained picture the seed would
            // have written - a texture source, crop,
            // overlay, conversion or window fill naming
            // this pass's own grid keeps the picture the
            // seed stood in. No copy back into the
            // picture, no decode conversion into it and
            // no contract seed stands then; the scratch
            // alone paints, each stored texel decoding
            // as the target spells it. The scratch
            // stands complete over zero where a decode
            // seed paints it whole, the seed's grace
            // answers the rest, or the byte segments
            // cover the stored extent entire, so the
            // picture is no base under it; a plain seed
            // short of that copies the picture out as
            // its base whole, as before, and paints
            // direct from there.
            let draw_reads_own = plan.draws.iter().any(|draw| {
                draw.fragment_textures
                    .iter()
                    .chain(&draw.vertex_textures)
                    .any(|texture| {
                        texture.source == Some(plan.colour_key)
                            || texture.direct_convert.as_ref().is_some_and(|direct| {
                                direct.sources().any(|source| source.key == plan.colour_key)
                            })
                            || texture.crops.iter().any(|crop| crop.key == plan.colour_key)
                            || texture
                                .overlay_bytes
                                .iter()
                                .any(|group| group.key == plan.colour_key)
                    })
                    || draw
                        .window_fills
                        .iter()
                        .any(|fill| fill.key == plan.colour_key)
            });
            let mut segment_cover_pricing = PlanListPricing::default();
            let segments_cover_whole = plan.seed_decode.is_none()
                && !plan.seed_zero
                && !plan.seed_bytes.is_empty()
                && byte_segments_cover(
                    stored_width.saturating_mul(4),
                    stored_width.saturating_mul(4),
                    stored_height,
                    &plan.seed_bytes,
                    &mut segment_cover_pricing,
                );
            self.note_row_cover_pricing(
                segment_cover_pricing.allocs,
                segment_cover_pricing.bytes,
                segment_cover_pricing.reused,
            );
            let seed_direct = plan.samples > 1
                && plan.scale == 1
                && !plan.seed_bytes.is_empty()
                && plan.seed_crops.is_empty()
                && !draw_reads_own;
            let seed_direct_zero =
                plan.seed_decode.is_some() || plan.seed_zero || segments_cover_whole;
            // A seed whose scratch or crops stand
            // complete over zero overwrites the retained
            // picture whole, so materialising a pending
            // grid into it first is work the seed
            // discards: only the rectangle a seed group
            // itself reads expands, as any small grid
            // reader's does.
            let seed_complete = (!plan.seed_bytes.is_empty() && seed_direct_zero)
                || (!plan.seed_crops.is_empty() && (plan.seed_zero || crops_cover_whole));
            // A float target storing no alpha lane
            // adopts whole beside the rest: its alpha
            // stands one in every sample from the clear
            // or seed that started it, no draw writes
            // that lane, so the samples the pending
            // attachment holds are the grid's own.
            let adopt_pending = plan.raw
                && plan.load_colour
                && (plan.seed_crops.is_empty() || seed_crop_paint)
                && plan.seed_bytes.is_empty()
                && plan.seed_decode.is_none()
                && !reads.iter().any(|(key, _)| *key == plan.colour_key)
                && pending_stands;
            if !adopt_pending
                && !seed_crop_paint
                && !seed_complete
                && (plan.load_colour
                    || !plan.seed_crops.is_empty()
                    || !plan.seed_bytes.is_empty())
                && colour_at.is_some_and(|at| self.guest_surfaces.colour[at].pending.is_some())
            {
                note_read(&mut reads, plan.colour_key, None);
            }
            let mut materialised_keys: Vec<ColourKey> = Vec::new();
            let mut partial_keys: Vec<(ColourKey, AuxRect)> = Vec::new();
            for (key, rect) in &reads {
                if adopt_pending && *key == plan.colour_key {
                    continue;
                }
                let Some(surface) = self
                    .guest_surfaces
                    .colour
                    .iter()
                    .find(|surface| surface.key == *key)
                else {
                    continue;
                };
                let Some(pending) = surface.pending.as_ref() else {
                    continue;
                };
                let Some(rect) = rect else {
                    materialised_keys.push(*key);
                    continue;
                };
                let rect = rect.clamped(key.width, key.height);
                if rect.width == 0 || rect.height == 0 {
                    continue;
                }
                if pending
                    .materialised
                    .is_some_and(|standing| standing.contains(rect))
                {
                    continue;
                }
                // The expansion writes the bounding
                // rectangle of what stands and what this
                // pass reads whole, so the standing
                // rectangle it leaves is exact; past
                // half the grid the whole materialisation
                // stands instead, retiring the pending
                // attachment for every later reader
                // rather than paying a large partial
                // expansion and the whole one after it.
                let target = pending
                    .materialised
                    .map_or(rect, |standing| standing.bounding(rect));
                if target.area().saturating_mul(2)
                    > AuxRect::new(0, 0, key.width, key.height).area()
                {
                    materialised_keys.push(*key);
                } else {
                    partial_keys.push((*key, target));
                }
            }
            // The colour attachment: the retained picture
            // itself single-sample, a transient multisample
            // image resolving into it or expanding onto its
            // grid, a transient scaled image box-resolving
            // into it, or a transient image for an empty
            // scene that retains nothing.
            let (colour_image, colour_view, colour_layout) = if plan.depth_only {
                (None, None, vk::ImageLayout::UNDEFINED)
            } else if plan.raw {
                // The raw attachment stands retained as
                // the pending picture whole: no expansion
                // writes its grid until a grid reader
                // names it. A pending image of another
                // shape retires to the graveyard, where
                // recorded work naming it settles at the
                // finish fence.
                let at = colour_at.expect("retained colour");
                if self.guest_surfaces.colour[at]
                    .pending
                    .as_ref()
                    .is_some_and(|_| !pending_shape(&self.guest_surfaces.colour[at]))
                {
                    let pending = self.guest_surfaces.colour[at]
                        .pending
                        .take()
                        .expect("pending stands");
                    self.guest_surfaces.graveyard.push(pending.image);
                }
                if self.guest_surfaces.colour[at].pending.is_none() {
                    // A later raw scene may read this
                    // attachment in place as its own input
                    // attachment, so it carries that usage
                    // exactly where the device offers the
                    // raw spelling whole; where it does
                    // not, the gate denies the in-place
                    // read and the copy split stands.
                    let input_usage =
                        if self.dest_input_format_offered(plan.colour_kind, plan.samples, true) {
                            vk::ImageUsageFlags::INPUT_ATTACHMENT
                        } else {
                            vk::ImageUsageFlags::empty()
                        };
                    let image = self.guest_image(
                        colour_format(plan.colour_kind),
                        plan.width,
                        plan.height,
                        plan.samples,
                        vk::ImageUsageFlags::COLOR_ATTACHMENT
                            | vk::ImageUsageFlags::SAMPLED
                            | vk::ImageUsageFlags::TRANSFER_SRC
                            | input_usage,
                        vk::ImageAspectFlags::COLOR,
                        matches!(
                            plan.colour_kind,
                            super::super::state::ColourKind::Unorm8
                                | super::super::state::ColourKind::Srgb8
                        ),
                    )?;
                    self.guest_surfaces.colour[at].pending = Some(PendingMsaa {
                        image,
                        samples: plan.samples,
                        materialised: None,
                    });
                }
                let pending = self.guest_surfaces.colour[at]
                    .pending
                    .as_ref()
                    .expect("pending stands");
                (
                    Some(pending.image.image),
                    Some(pending.image.view),
                    if adopt_pending && !seed_base_clear {
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
                    } else {
                        vk::ImageLayout::UNDEFINED
                    },
                )
            } else if plan.samples > 1 || plan.scale > 1 || !plan.retain_colour {
                // A colour attachment nothing reads past
                // the pass stands transient whole: the
                // multisample image resolving in-pass
                // into its retained picture, or a picture
                // nobody retains or reads back, discards
                // in tile memory with lazily allocated
                // backing where the device offers it. A
                // raw grid the expansion samples, a scaled
                // image the box resolve samples, a split
                // scene's copy and continuation, and a
                // readback of an unretained picture all
                // read it past the pass, so those keep
                // sampled and transfer usage whole; a
                // destination reader in place reads it
                // inside the pass, as an input attachment
                // beside the transient usage.
                let transient_attachment = !plan.raw
                    && plan.scale == 1
                    && !plan.segment_split()
                    && (plan.retain_colour || !readback);
                let image = self.guest_image(
                    colour_format(plan.colour_kind),
                    plan.width,
                    plan.height,
                    plan.samples,
                    vk::ImageUsageFlags::COLOR_ATTACHMENT
                        | if transient_attachment {
                            vk::ImageUsageFlags::TRANSIENT_ATTACHMENT
                        } else {
                            vk::ImageUsageFlags::SAMPLED
                                | vk::ImageUsageFlags::TRANSFER_SRC
                        }
                        // A reader in place reads the
                        // attachment whole, so the image
                        // carries the input usage the gate
                        // already proved the format offers
                        // at this count.
                        | if plan.dest_input {
                            vk::ImageUsageFlags::INPUT_ATTACHMENT
                        } else {
                            vk::ImageUsageFlags::empty()
                        },
                    vk::ImageAspectFlags::COLOR,
                    !transient_attachment
                        && matches!(
                            plan.colour_kind,
                            super::super::state::ColourKind::Unorm8
                                | super::super::state::ColourKind::Srgb8
                        ),
                )?;
                let named = (
                    Some(image.image),
                    Some(image.view),
                    vk::ImageLayout::UNDEFINED,
                );
                transient.push(image);
                named
            } else {
                let surface = &self.guest_surfaces.colour[colour_at.expect("retained colour")];
                (
                    Some(surface.image.image),
                    Some(surface.image.view),
                    surface.layout,
                )
            };
            let resolve = if plan.samples > 1 && !plan.raw {
                let surface = &self.guest_surfaces.colour[colour_at.expect("retained colour")];
                Some((surface.image.image, surface.image.view))
            } else {
                None
            };
            let picture = if plan.depth_only {
                (None, 0, 0)
            } else if plan.retain_colour {
                let surface = &self.guest_surfaces.colour[colour_at.expect("retained colour")];
                (Some(surface.image.image), stored_width, stored_height)
            } else {
                (colour_image, plan.width, plan.height)
            };

            // The depth attachment: the retained store
            // itself where load and store name one surface
            // or only a store stands, a transient image
            // seeded by copy where a load stands apart.
            let adopt = plan.depth.is_some_and(|depth| {
                depth.store.is_some()
                    && !depth.sample_store
                    && (depth.load.is_none() || depth.load == depth.store)
            });
            let (depth_image, depth_view, depth_layout, depth_sampleable) = match plan.depth {
                None => (None, None, vk::ImageLayout::UNDEFINED, false),
                Some(_) if adopt => {
                    let surface = &self.guest_surfaces.depth[depth_at.expect("retained depth")];
                    (
                        Some(surface.image.image),
                        Some(surface.image.view),
                        surface.layout,
                        surface.sampleable,
                    )
                }
                Some(depth) => {
                    // A depth attachment the pass alone
                    // touches stands transient whole: no
                    // served load copies into it, no store
                    // or writeback copies out of it, and
                    // no split segment resumes over it, so
                    // its samples live and die in tile
                    // memory. Anything handing depth off
                    // keeps transfer and sampled usage
                    // whole.
                    let transient_attachment = !depth.load_served
                        && depth.store.is_none()
                        && plan.depth_writeback.is_none()
                        && !plan.segment_split();
                    let sampled = if transient_attachment {
                        vk::ImageUsageFlags::empty()
                    } else {
                        self.depth_sampled_usage(depth.format, plan.samples)
                    };
                    let image = self.guest_image(
                        vk::Format::from_raw(depth.format.word() as i32),
                        plan.width,
                        plan.height,
                        plan.samples,
                        vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
                            | if transient_attachment {
                                vk::ImageUsageFlags::TRANSIENT_ATTACHMENT
                            } else {
                                vk::ImageUsageFlags::TRANSFER_SRC
                                    | vk::ImageUsageFlags::TRANSFER_DST
                            }
                            | sampled,
                        vk::ImageAspectFlags::from_raw(depth.format.aspect_word()),
                        false,
                    )?;
                    let named = (
                        Some(image.image),
                        Some(image.view),
                        vk::ImageLayout::UNDEFINED,
                        !sampled.is_empty(),
                    );
                    transient.push(image);
                    named
                }
            };
            let depth_load_source = match plan.depth {
                Some(depth) if depth.load_served && !adopt => {
                    let key = depth.load.expect("served load");
                    let surface = self
                        .guest_surfaces
                        .depth
                        .iter()
                        .rev()
                        .find(|surface| surface.key == key && !surface.sample_only)
                        .expect("served load retained");
                    Some((surface.image.image, surface.layout))
                }
                _ => None,
            };
            let (depth_store_image, depth_store_layout) = match plan.depth {
                Some(depth) if depth.store.is_some() && !adopt => {
                    let surface = &self.guest_surfaces.depth[depth_at.expect("retained depth")];
                    (Some(surface.image.image), surface.layout)
                }
                _ => (None, vk::ImageLayout::UNDEFINED),
            };

            // The pass layouts whole, from the surfaces
            // as they stand: a load starts in the resting
            // layout its last reader left, a clear or seed
            // undefined, a depth hand-off copy in the
            // transfer layout it lands in; the picture
            // ends in its next reader's layout - resting
            // shader-read, transfer-source before a
            // readback copy, the expansion's or scaled
            // resolve's sampled layout - and adopted depth
            // depth read-only, so the pass transitions
            // every attachment and no barrier stands
            // either side. A split scene keeps the
            // attachment layouts its copy and continuation
            // spell, and a load resting outside the reader
            // layout keeps its explicit transition whole.
            let layouts = GuestPassLayouts {
                colour_initial: if (adopt_pending && !seed_base_clear)
                    || (plan.load_colour
                        && !plan.seeds_in_pass()
                        && colour_layout == vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                {
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
                } else if plan.load_colour && !plan.seeds_in_pass() {
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
                } else {
                    vk::ImageLayout::UNDEFINED
                },
                colour_final: if plan.segment_split() {
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
                } else if plan.raw || plan.scale > 1 {
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
                } else if plan.samples > 1 {
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
                } else if plan.retain_colour || readback {
                    if readback {
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL
                    } else {
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
                    }
                } else {
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
                },
                resolve_final: if plan.segment_split() {
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
                } else if readback {
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL
                } else {
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
                },
                depth_initial: if depth_load_source.is_some() {
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL
                } else if plan.depth.is_some_and(|depth| depth.load_served)
                    && depth_layout == vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL
                {
                    vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL
                } else if plan.depth.is_some_and(|depth| depth.load_served) {
                    vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
                } else {
                    vk::ImageLayout::UNDEFINED
                },
                depth_final: if plan.segment_split()
                    || depth_store_image.is_some()
                    || plan.depth_writeback.is_some()
                    || !plan.depth.is_some_and(|depth| depth.store.is_some())
                {
                    vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
                } else {
                    vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL
                },
            };
            let pass =
                self.guest_pass(plan, false, readback, layouts, adopt_pending, seed_base_clear)?;
            let mut views = Vec::new();
            if let Some(view) = colour_view {
                views.push(view);
            }
            if let Some(view) = depth_view {
                views.push(view);
            }
            if let Some((_, view)) = resolve {
                views.push(view);
            }
            let framebuffer = unsafe {
                self.device.create_framebuffer(
                    &vk::FramebufferCreateInfo::default()
                        .render_pass(pass)
                        .attachments(&views)
                        .width(plan.width)
                        .height(plan.height)
                        .layers(1),
                    None,
                )
            }?;
            framebuffers.push(framebuffer);

            let continuation_pass = if plan.segment_split() {
                Some(self.guest_pass(
                    plan,
                    true,
                    readback,
                    GuestPassLayouts {
                        colour_initial: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                        colour_final: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                        resolve_final: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                        depth_initial: vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                        depth_final: vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                    },
                    false,
                    false,
                )?)
            } else {
                None
            };
            let (dest_copy_image, dest_copy_view) = if plan.dest_copy() {
                let image = self.guest_image(
                    colour_format(plan.colour_kind),
                    plan.width,
                    plan.height,
                    plan.samples,
                    vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
                    vk::ImageAspectFlags::COLOR,
                    matches!(
                        plan.colour_kind,
                        super::super::state::ColourKind::Unorm8
                            | super::super::state::ColourKind::Srgb8
                    ),
                )?;
                let named = (Some(image.image), Some(image.view));
                transient.push(image);
                named
            } else {
                (None, None)
            };

            // The auxiliary pool sizes whole: the seed
            // where it stands, a set a seed crop and a
            // materialised grid, the diagnostic expansion
            // and the resolved readback where they stand,
            // beside a set a depth plane where a
            // multisample writeback expands.
            let aux_sets = u32::from(
                    plan.seeds_in_pass() && !adopt_pending && !seed_crop_paint && !seed_direct,
                )
                + if seed_crop_paint {
                    plan.seed_crops.len() as u32
                } else {
                    0
                }
                + materialised_keys.len() as u32
                + partial_keys.len() as u32
                + u32::from(plan.raw && plan.diag_grid)
                + u32::from((plan.raw && readback) || plan.scale > 1)
                + plan
                    .depth_writeback
                    .filter(|_| plan.samples > 1)
                    .map_or(0, |writeback| {
                        u32::from(writeback.write_depth) + u32::from(writeback.write_stencil)
                    });
            if aux_sets > 0 {
                pool = Some(unsafe {
                    self.device.create_descriptor_pool(
                        &vk::DescriptorPoolCreateInfo::default()
                            .max_sets(aux_sets)
                            .pool_sizes(&[vk::DescriptorPoolSize {
                                ty: vk::DescriptorType::SAMPLED_IMAGE,
                                descriptor_count: aux_sets,
                            }]),
                        None,
                    )
                }?);
            }
            // The seed draws inside the guest pass
            // whole, against its spelling: no auxiliary
            // pass or framebuffer stands between the
            // retained picture and the draws.
            let seed = if plan.seeds_in_pass() && !adopt_pending && !seed_crop_paint && !seed_direct {
                let surface = &self.guest_surfaces.colour[colour_at.expect("retained colour")];
                Some(self.prepare_seed(
                    pool.expect("aux pool"),
                    AuxKind::Seed {
                        colour: plan.colour_kind,
                        alpha_fix: plan.alpha_fix,
                        scale: plan.scale,
                    },
                    plan.samples,
                    plan.raw,
                    surface.image.view,
                    pass,
                    plan.aux_pass_spelling(),
                    plan.width,
                    plan.height,
                    None,
                    None,
                )?)
            } else {
                None
            };
            let seed_source = if plan.seeds_in_pass() && !adopt_pending && !seed_crop_paint && !seed_direct {
                let surface = &self.guest_surfaces.colour[colour_at.expect("retained colour")];
                Some((surface.image.image, surface.layout))
            } else {
                None
            };
            // The seed crops as the pass's first draws,
            // in plan order so a later crop overwrites an
            // earlier where they overlap, each scissored
            // to the pixels its rectangle touches and
            // discarding the samples outside it whole.
            let mut seed_crop_draws = Vec::new();
            if seed_crop_paint {
                let (scale_x, scale_y) = if plan.raw {
                    grid_scale(plan.samples)
                } else {
                    (1, 1)
                };
                for crop in &plan.seed_crops {
                    let (_, source_view, _) = self
                        .guest_sample_source(crop.key)
                        .expect("seed crop source stands");
                    let x = crop.dst_x / scale_x;
                    let y = crop.dst_y / scale_y;
                    let area = AuxRect::new(
                        x,
                        y,
                        (crop.dst_x + crop.width).div_ceil(scale_x) - x,
                        (crop.dst_y + crop.height).div_ceil(scale_y) - y,
                    );
                    seed_crop_draws.push(self.prepare_seed(
                        pool.expect("aux pool"),
                        AuxKind::SeedCrop {
                            colour: plan.colour_kind,
                        },
                        plan.samples,
                        plan.raw,
                        source_view,
                        pass,
                        plan.aux_pass_spelling(),
                        plan.width,
                        plan.height,
                        Some(area),
                        Some((
                            [
                                crop.src_x,
                                crop.src_y,
                                crop.dst_x,
                                crop.dst_y,
                                crop.width,
                                crop.height,
                                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                            ],
                            6,
                        )),
                    )?);
                }
            }
            // Expand every pending grid this pass
            // reads, in the prerender before its first
            // reader: the expansion the writer deferred
            // stands here, whole where a reader names
            // the grid whole and over its rectangle
            // alone where every reader is small.
            let mut materialise = Vec::new();
            for (key, area) in materialised_keys
                .iter()
                .map(|key| (*key, None))
                .chain(partial_keys.iter().map(|(key, rect)| (*key, Some(*rect))))
            {
                let (samples, source_view, dest_view) = {
                    let surface = self
                        .guest_surfaces
                        .colour
                        .iter()
                        .find(|surface| surface.key == key)
                        .expect("materialised surface stands");
                    let pending = surface.pending.as_ref().expect("pending stands");
                    (pending.samples, pending.image.view, surface.image.view)
                };
                let mut draw = self.prepare_aux(
                    pool.expect("aux pool"),
                    AuxKind::Expand { colour: key.kind() },
                    samples,
                    true,
                    source_view,
                    dest_view,
                    key.width,
                    key.height,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                )?;
                draw.area = area;
                framebuffers.push(draw.framebuffer);
                materialise.push(draw);
                // The grid rests shader-read behind the
                // expansion, the layout every reader
                // below transitions from whole.
                if let Some(surface) = self
                    .guest_surfaces
                    .colour
                    .iter_mut()
                    .find(|surface| surface.key == key)
                {
                    surface.layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
                }
            }
            // The diagnostic chain alone expands in the
            // writer's own tail, where its grid copy
            // reads the stored samples beside the
            // resolved picture.
            let expand = if plan.raw && plan.diag_grid {
                let surface = &self.guest_surfaces.colour[colour_at.expect("retained colour")];
                Some(self.prepare_aux(
                    pool.expect("aux pool"),
                    AuxKind::Expand {
                        colour: plan.colour_kind,
                    },
                    plan.samples,
                    true,
                    colour_view.expect("colour pass"),
                    surface.image.view,
                    stored_width,
                    stored_height,
                    // The grid rests shader-read whole:
                    // the resolve below averages it there,
                    // and where no resolve stands the
                    // present resolve or a later sample
                    // reads it in place.
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                )?)
            } else {
                None
            };
            if let Some(expand) = &expand {
                framebuffers.push(expand.framebuffer);
            }
            // A raw picture's named bytes are the
            // resolved picture at the guest extent: a
            // transient image in the kind's own format
            // the grid averages into whole, gamma
            // through its sRGB spelling so the copied
            // bytes are the encoded picture the proven
            // resolve hands back.
            let (resolve_readback, resolved_image, picture) = if plan.scale > 1 {
                // The scaled attachment box-resolves into
                // the retained picture at the guest extent:
                // the same four-texel average the raw grid
                // resolve spells, gamma through its sRGB
                // spelling whole, so the readback bytes and
                // every later reader name the resolved
                // picture and no retained image ever names
                // the scaled extent.
                let surface = &self.guest_surfaces.colour[colour_at.expect("retained colour")];
                let mut draw = self.prepare_aux(
                    pool.expect("aux pool"),
                    AuxKind::Resolve {
                        colour: plan.colour_kind,
                    },
                    4,
                    true,
                    colour_view.expect("scaled colour"),
                    surface.image.view,
                    stored_width,
                    stored_height,
                    // The picture leaves in its reader's
                    // layout whole: transfer-source where
                    // the readback copy follows, resting
                    // shader-read where none stands.
                    if readback {
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL
                    } else {
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
                    },
                )?;
                draw.count = super::guest_surface_aux::AuxCount::ResolveScaled;
                framebuffers.push(draw.framebuffer);
                (Some(draw), None, picture)
            } else if plan.raw && readback {
                let image = self.guest_image(
                    colour_format(plan.colour_kind),
                    plan.width,
                    plan.height,
                    1,
                    vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
                    vk::ImageAspectFlags::COLOR,
                    matches!(
                        plan.colour_kind,
                        super::super::state::ColourKind::Unorm8
                            | super::super::state::ColourKind::Srgb8
                    ),
                )?;
                let surface = &self.guest_surfaces.colour[colour_at.expect("retained colour")];
                // The named bytes resolve from the
                // samples direct where no diagnostic grid
                // stands; beside the diagnostic expansion
                // the grid averages whole as it stood.
                let (kind, source_view) = if plan.diag_grid {
                    (
                        AuxKind::Resolve {
                            colour: plan.colour_kind,
                        },
                        surface.image.view,
                    )
                } else {
                    (
                        AuxKind::ResolveMsaa {
                            colour: plan.colour_kind,
                        },
                        colour_view.expect("raw colour"),
                    )
                };
                let mut draw = self.prepare_aux(
                    pool.expect("aux pool"),
                    kind,
                    plan.samples,
                    true,
                    source_view,
                    image.view,
                    plan.width,
                    plan.height,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                )?;
                draw.count = super::guest_surface_aux::AuxCount::ResolveReadback;
                framebuffers.push(draw.framebuffer);
                let named = (
                    Some(draw),
                    Some(image.image),
                    (picture.0, plan.width, plan.height),
                );
                transient.push(image);
                named
            } else {
                (None, None, picture)
            };

            let diag_grid = if plan.diag_grid && plan.raw {
                let (stored_width, stored_height) = plan.stored_extent();
                Some(self.take_host_buffer(
                    u64::from(stored_width) * u64::from(stored_height) * plan.colour_kind.bytes(),
                    vk::BufferUsageFlags::TRANSFER_DST,
                )?)
            } else {
                None
            };
            let readback = if readback && picture.0.is_some() {
                Some(self.take_host_buffer(
                    u64::from(picture.1) * u64::from(picture.2) * plan.colour_kind.bytes(),
                    vk::BufferUsageFlags::TRANSFER_DST,
                )?)
            } else {
                None
            };
            let depth_readback = match depth_image {
                Some(image) => self.prepare_depth_readback(
                    plan,
                    image,
                    depth_sampleable,
                    pool,
                    &mut transient,
                    &mut framebuffers,
                    &mut extra_views,
                )?,
                None => None,
            };
            Ok(GuestAttachments {
                pass,
                layouts,
                continuation_pass,
                dest_copy_image,
                dest_copy_view,
                framebuffer,
                colour_image,
                colour_view,
                colour_layout,
                depth_image,
                depth_layout,
                picture_image: picture.0,
                picture_width: picture.1,
                picture_height: picture.2,
                seed,
                seed_source,
                seed_crop_draws,
                seed_base_clear,
                seed_direct,
                seed_direct_zero,
                expand,
                materialise,
                materialised_keys,
                partial_keys,
                adopted_pending: adopt_pending,
                resolve_readback,
                resolved_image,
                depth_load_source,
                depth_store_image,
                depth_store_layout,
                readback,
                diag_grid,
                depth_readback,
                transient: Vec::new(),
                extra_views: Vec::new(),
                framebuffers: Vec::new(),
                pool: None,
            })
        })();
        match built {
            Ok(mut attachments) => {
                attachments.transient = transient;
                attachments.extra_views = extra_views;
                attachments.framebuffers = framebuffers;
                attachments.pool = pool;
                Ok(attachments)
            }
            Err(why) => {
                unsafe {
                    for view in extra_views {
                        self.device.destroy_image_view(view, None);
                    }
                    for framebuffer in framebuffers {
                        self.device.destroy_framebuffer(framebuffer, None);
                    }
                    if let Some(pool) = pool {
                        self.device.destroy_descriptor_pool(pool, None);
                    }
                }
                for image in transient {
                    self.recycle_guest_image(image);
                }
                Err(why)
            }
        }
    }

    /// Destroy one scene's transient attachments after
    /// its fence: framebuffers, descriptor pool, transient
    /// images and the readback buffer. Retained images
    /// stand.
    pub(super) fn destroy_guest_attachments(&mut self, attachments: GuestAttachments) {
        if let Some(depth_readback) = attachments.depth_readback {
            self.destroy_depth_readback(depth_readback);
        }
        unsafe {
            for view in attachments.extra_views {
                self.device.destroy_image_view(view, None);
            }
            for framebuffer in attachments.framebuffers {
                self.device.destroy_framebuffer(framebuffer, None);
            }
            if let Some(pool) = attachments.pool {
                self.device.destroy_descriptor_pool(pool, None);
            }
        }
        if let Some(readback) = attachments.readback {
            self.release_host_buffer(readback);
        }
        if let Some(diag_grid) = attachments.diag_grid {
            self.release_host_buffer(diag_grid);
        }
        for image in attachments.transient {
            self.recycle_guest_image(image);
        }
    }

    /// Commit one drawn scene's retained surfaces:
    /// record order and layouts stand, overlap
    /// invalidation retires what this scene overwrote
    /// (sparing its own colour over its depth store and
    /// its depth store over its colour), and the cap and
    /// frame TTL retire the least recently used beyond
    /// them, sparing this scene's own surfaces. A
    /// synchronous scene commits after its fence and
    /// retirements destroy at once; a deferred chain's
    /// final pass commits at submission, so the next
    /// present can sample its predicted final image at
    /// the generation this commit records, and its
    /// retirements wait in the graveyard for the finish
    /// fence instead of dying under the submission.
    pub(super) fn commit_guest_surfaces(
        &mut self,
        plan: &GuestScenePlan,
        attachments: &GuestAttachments,
        defer_retire: bool,
    ) {
        self.guest_surfaces.defer_retire = defer_retire;
        self.guest_surfaces.sequence += 1;
        // The pending raw pictures this pass settled:
        // a grid materialised for its readers stands
        // shader-read and its pending attachment
        // retires, a rectangle expanded for a small
        // reader stands in the grid with its pending
        // attachment kept for the texels outside it,
        // beside the pass's own raw picture, whose
        // pending attachment the pass rewrote whole
        // and keeps. A raw pass standing no expansion
        // deferred it, and an adopted load seeded
        // nothing.
        self.guest_surfaces.expand_materialised += attachments.materialised_keys.len() as u64;
        self.guest_surfaces.expand_partial += attachments.partial_keys.len() as u64;
        if plan.raw && attachments.expand.is_none() {
            self.guest_surfaces.expand_deferred += 1;
        }
        if attachments.adopted_pending {
            self.guest_surfaces.expand_adopted += 1;
        }
        for key in &attachments.materialised_keys {
            if plan.raw && *key == plan.colour_key {
                continue;
            }
            if let Some(at) = self
                .guest_surfaces
                .colour
                .iter()
                .position(|surface| surface.key == *key)
            {
                if let Some(pending) = self.guest_surfaces.colour[at].pending.take() {
                    self.retire_guest_image(pending.image);
                }
                self.guest_surfaces.colour[at].layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
                self.guest_surfaces.colour[at].last_used = self.guest_surfaces.sequence;
            }
        }
        for (key, rect) in &attachments.partial_keys {
            if plan.raw && *key == plan.colour_key {
                continue;
            }
            if let Some(surface) = self
                .guest_surfaces
                .colour
                .iter_mut()
                .find(|surface| surface.key == *key)
            {
                if let Some(pending) = surface.pending.as_mut() {
                    pending.materialised = Some(*rect);
                }
                surface.layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
                surface.last_used = self.guest_surfaces.sequence;
            }
        }
        // The planes this pass named claim against a
        // later descriptor in its chain, stored or
        // not, depthless or not.
        if plan
            .plane_ranges
            .iter()
            .any(|&(addr, bytes)| addr != 0 && bytes > 0)
        {
            let (scale_x, scale_y) = grid_scale(plan.samples);
            self.guest_surfaces.chain_planes.push(EarlierDepthPlane {
                ranges: plan.plane_ranges,
                depth_addr: plan
                    .depth
                    .and_then(|depth| depth.store.or(depth.load))
                    .map_or(plan.plane_ranges[0].0, |key| key.addr),
                stencil_addr: plan
                    .depth
                    .map_or(plan.plane_ranges[1].0, |depth| depth.stencil_addr),
                colour_addr: plan.colour_key.addr,
                width: plan.width,
                height: plan.height,
                scale_x,
                scale_y,
            });
        }
        let sequence = self.guest_surfaces.sequence;
        // A sampled retained source stands in the
        // shader-read layout recording left it in, used
        // at this sequence; its own colour commit below
        // restates the layout where this scene also wrote
        // it, which planning refuses, so the two never
        // name one surface.
        for draw in &plan.draws {
            for texture in draw.fragment_textures.iter().chain(&draw.vertex_textures) {
                for key in texture.retained_keys() {
                    if let Some(surface) = self
                        .guest_surfaces
                        .colour
                        .iter_mut()
                        .find(|surface| surface.key == key)
                    {
                        surface.layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
                        surface.last_used = sequence;
                    }
                }
            }
        }
        // A sampled plane stands in the read-only layout
        // its conversion left it in, used at this
        // sequence; this scene's own depth commit below
        // restates the layout where it also loaded or
        // stored the surface.
        for draw in &plan.draws {
            for texture in draw.fragment_textures.iter().chain(&draw.vertex_textures) {
                if let Some(sample) = texture.depth
                    && let Some(surface) =
                        self.guest_surfaces.depth.iter_mut().rev().find(|surface| {
                            surface.key == sample.key && surface.sample_only == sample.sample_only
                        })
                {
                    surface.layout = vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL;
                    surface.last_used = sequence;
                }
                for injection in &texture.injections {
                    if let Some(surface) =
                        self.guest_surfaces.depth.iter_mut().rev().find(|surface| {
                            surface.key == injection.key
                                && surface.sample_only == injection.sample_only
                        })
                    {
                        surface.layout = vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL;
                        surface.last_used = sequence;
                    }
                }
            }
        }
        // A seed source stands in the shader-read layout
        // recording restored it to, used at this
        // sequence, as a sampled source does; this
        // scene's own colour commit below restates the
        // layout where a crop named it, which planning
        // filters whole, so the two never name one
        // surface.
        for key in plan
            .seed_crops
            .iter()
            .map(|crop| crop.key)
            .chain(plan.seed_bytes.iter().map(|group| group.key))
        {
            if let Some(surface) = self
                .guest_surfaces
                .colour
                .iter_mut()
                .find(|surface| surface.key == key)
            {
                surface.layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
                surface.last_used = sequence;
            }
        }
        if plan.retain_colour
            && let Some(at) = self
                .guest_surfaces
                .colour
                .iter()
                .position(|surface| surface.key == plan.colour_key)
        {
            let mut surface = self.guest_surfaces.colour.remove(at);
            // The picture rests in its reader's
            // layout whole: shader-read, the layout
            // its sampled, seed and present readers
            // name, where the tail settled it there;
            // transfer-source where a readback copy
            // was its last reader and no barrier flips
            // it solely to rest, its next reader
            // transitioning from there in the barrier
            // it already stands. A final diagnostic
            // copy settles back shader-read whole, so
            // its present still flips nothing.
            let diag_final = attachments.diag_grid.is_some() && plan.final_pass;
            let copy_read = ((attachments.readback.is_some()
                && attachments.resolved_image.is_none())
                || attachments.diag_grid.is_some())
                && !diag_final;
            surface.layout = if copy_read {
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL
            } else {
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
            };
            surface.last_used = sequence;
            surface.written = sequence;
            surface.written_chain = self.guest_surfaces.chain;
            surface.chain_written = self.guest_chain_open;
            // The picture this pass wrote stands over
            // whatever grid rectangle an earlier
            // picture expanded: a raw pass rewrote its
            // pending samples whole, so no grid texel
            // stands for them until a reader expands
            // one - the diagnostic tail alone, which
            // expanded the new grid whole - and a
            // resolved or single-sample pass wrote the
            // grid image itself, so a pending attachment
            // an earlier raw picture left is stale and
            // retires rather than presenting samples
            // this pass replaced.
            if plan.raw {
                if let Some(pending) = surface.pending.as_mut() {
                    pending.materialised = attachments.expand.is_some().then(|| {
                        AuxRect::new(0, 0, plan.colour_key.width, plan.colour_key.height)
                    });
                }
            } else if let Some(pending) = surface.pending.take() {
                self.retire_guest_image(pending.image);
            }
            self.guest_surfaces.colour.push(surface);
        }
        if let Some(depth) = plan.depth {
            if let Some(load) = depth
                .load
                .filter(|_| depth.load_served && (depth.load != depth.store || depth.sample_store))
                && let Some(surface) = self
                    .guest_surfaces
                    .depth
                    .iter_mut()
                    .rev()
                    .find(|surface| surface.key == load && !surface.sample_only)
            {
                // A load source apart from the store
                // rests depth read-only whole behind
                // its hand-off copy, as the store does.
                surface.layout = vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL;
                surface.last_used = sequence;
            }
            if let Some(store) = depth.store
                && let Some(at) = self
                    .guest_surfaces
                    .depth
                    .iter()
                    .rposition(|surface| surface.key == store)
            {
                let mut surface = self.guest_surfaces.depth.remove(at);
                // A guest store promotes a surface kept
                // for a sample alone; a sampled store
                // keeps its own ending with the chain.
                surface.sample_only = depth.sample_store;
                surface.written_chain = self.guest_surfaces.chain;
                // The store rests depth read-only
                // whole, the layout its sampled reader
                // names, however the pass left it: the
                // attachment itself, a hand-off copy's
                // destination or a readback's return.
                surface.layout = vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL;
                surface.last_used = sequence;
                surface.written = sequence;
                self.guest_surfaces.depth.push(surface);
            }
        }
        if plan.retain_colour {
            let held = self.held_depth();
            let except = plan.depth.and_then(|depth| depth.store);
            let at = invalidate_depth(&held, plan.colour_key.addr, plan.colour_key.bytes(), except);
            self.retire_depth_sparing_chain(&at);
        }
        if let Some(depth) = plan.depth
            && let Some(store) = depth.store
            && !depth.sample_store
        {
            let held = self.held_depth();
            let at = depth_store_retires(&held, store, depth.stencil_addr);
            self.retire_depth_sparing_chain(&at);
            // A shadowed surface at the store's own key
            // - the committed surface a sampled store
            // stood beside, promoted whole above - no
            // longer answers anything.
            let newest = self
                .guest_surfaces
                .depth
                .iter()
                .rposition(|surface| surface.key == store);
            let shadowed: Vec<usize> = self
                .guest_surfaces
                .depth
                .iter()
                .enumerate()
                .filter(|(index, surface)| surface.key == store && Some(*index) != newest)
                .map(|(index, _)| index)
                .collect();
            self.retire_depth(&shadowed);
            let held = self.held_colour();
            let keep = (plan.retain_colour && plan.final_pass).then_some(plan.colour_key.addr);
            let mut at = invalidate_colour(&held, store.addr, store.depth_guest_bytes(), keep);
            if depth.stencil_addr != 0 {
                at.extend(invalidate_colour(
                    &held,
                    depth.stencil_addr,
                    store.stencil_guest_bytes(),
                    keep,
                ));
            }
            // A colour surface this chain wrote that
            // the store supersedes no longer stands,
            // but its range still claims a later
            // descriptor no standing surface answers.
            if self.guest_chain_open {
                let mut seen: Vec<usize> = Vec::new();
                for &index in &at {
                    if seen.contains(&index) {
                        continue;
                    }
                    seen.push(index);
                    if let Some(surface) = self.guest_surfaces.colour.get(index)
                        && surface.written_chain == self.guest_surfaces.chain
                    {
                        self.guest_surfaces
                            .chain_superseded
                            .push((surface.key.addr, surface.key.bytes()));
                    }
                }
            }
            self.retire_colour(&at);
        }
        // A retained surface written over a resident
        // texture's guest bytes invalidates the cached
        // copy whole: the captured texels no longer
        // stand as what the guest memory holds, and a
        // later plain binding uploads fresh or reads
        // the retained surface as planning judges.
        if !plan.depth_only {
            self.invalidate_resident_textures(plan.colour_key.addr, plan.colour_key.bytes());
        }
        if let Some(depth) = plan.depth
            && let Some(store) = depth.store
            && !depth.sample_store
        {
            self.invalidate_resident_textures(store.addr, store.depth_guest_bytes());
            if depth.stencil_addr != 0 {
                self.invalidate_resident_textures(depth.stencil_addr, store.stencil_guest_bytes());
            }
        }
        self.sweep_guest_surfaces(plan);
        self.guest_surfaces.defer_retire = false;
    }

    fn sweep_guest_surfaces(&mut self, plan: &GuestScenePlan) {
        let sequence = self.guest_surfaces.sequence;
        let ttl = DEFAULT_TTL_FRAMES;
        let keep_colour = plan.retain_colour.then_some(plan.colour_key);
        let keep_depth = plan.depth.and_then(|depth| depth.store);
        let aged_colour: Vec<usize> = self
            .guest_surfaces
            .colour
            .iter()
            .enumerate()
            .filter(|(_, surface)| {
                Some(surface.key) != keep_colour && sequence.saturating_sub(surface.last_used) > ttl
            })
            .map(|(at, _)| at)
            .collect();
        self.retire_colour(&aged_colour);
        let aged_depth: Vec<usize> = self
            .guest_surfaces
            .depth
            .iter()
            .enumerate()
            .filter(|(_, surface)| {
                !surface.sample_only
                    && Some(surface.key) != keep_depth
                    && !(self.guest_surfaces.chain != 0
                        && surface.written_chain == self.guest_surfaces.chain)
                    && sequence.saturating_sub(surface.last_used) > ttl
            })
            .map(|(at, _)| at)
            .collect();
        self.retire_depth(&aged_depth);
        loop {
            let bytes: u64 = self
                .guest_surfaces
                .colour
                .iter()
                .map(|surface| surface.key.bytes())
                .chain(
                    self.guest_surfaces
                        .depth
                        .iter()
                        .filter(|surface| !surface.sample_only)
                        .map(|surface| surface.key.retained_bytes() as u64),
                )
                .sum();
            if bytes <= DEFAULT_CAP_BYTES {
                break;
            }
            let oldest_colour = self
                .guest_surfaces
                .colour
                .iter()
                .enumerate()
                .filter(|(_, surface)| Some(surface.key) != keep_colour)
                .min_by_key(|(_, surface)| surface.last_used)
                .map(|(at, surface)| (surface.last_used, at));
            let oldest_depth = self
                .guest_surfaces
                .depth
                .iter()
                .enumerate()
                .filter(|(_, surface)| {
                    !surface.sample_only
                        && Some(surface.key) != keep_depth
                        && !(self.guest_surfaces.chain != 0
                            && surface.written_chain == self.guest_surfaces.chain)
                })
                .min_by_key(|(_, surface)| surface.last_used)
                .map(|(at, surface)| (surface.last_used, at));
            match (oldest_colour, oldest_depth) {
                (Some((colour_used, at)), Some((depth_used, _))) if colour_used <= depth_used => {
                    self.retire_colour(&[at]);
                }
                (_, Some((_, at))) => self.retire_depth(&[at]),
                (Some((_, at)), None) => self.retire_colour(&[at]),
                (None, None) => break,
            }
        }
    }

    /// A scene that failed after preparation leaves no
    /// retained surface standing as its result: the exact
    /// colour and depth store it named retire, and a
    /// surface created for it never stood at all.
    pub(super) fn fail_guest_surfaces(&mut self, plan: &GuestScenePlan) {
        // A sampled source's layout is unknown after a
        // failure mid-recording, so it retires with the
        // surfaces this scene named.
        let sampled: Vec<ColourKey> = plan
            .draws
            .iter()
            .flat_map(|draw| {
                draw.fragment_textures
                    .iter()
                    .chain(&draw.vertex_textures)
                    .flat_map(|texture| texture.retained_keys())
            })
            .chain(plan.seed_crops.iter().map(|crop| crop.key))
            .chain(plan.seed_bytes.iter().map(|group| group.key))
            .collect();
        if !sampled.is_empty() {
            let at: Vec<usize> = self
                .guest_surfaces
                .colour
                .iter()
                .enumerate()
                .filter(|(_, surface)| sampled.contains(&surface.key))
                .map(|(at, _)| at)
                .collect();
            self.retire_colour(&at);
        }
        if plan.retain_colour {
            let at: Vec<usize> = self
                .guest_surfaces
                .colour
                .iter()
                .enumerate()
                .filter(|(_, surface)| surface.key == plan.colour_key)
                .map(|(at, _)| at)
                .collect();
            self.retire_colour(&at);
        }
        let sampled_depth: Vec<(DepthKey, bool)> = plan
            .draws
            .iter()
            .flat_map(|draw| {
                draw.fragment_textures
                    .iter()
                    .chain(&draw.vertex_textures)
                    .flat_map(|texture| {
                        texture
                            .depth
                            .map(|sample| (sample.key, sample.sample_only))
                            .into_iter()
                            .chain(
                                texture
                                    .injections
                                    .iter()
                                    .map(|injection| (injection.key, injection.sample_only)),
                            )
                    })
            })
            .collect();
        if !sampled_depth.is_empty() {
            let at: Vec<usize> = self
                .guest_surfaces
                .depth
                .iter()
                .enumerate()
                .filter(|(_, surface)| sampled_depth.contains(&(surface.key, surface.sample_only)))
                .map(|(at, _)| at)
                .collect();
            self.retire_depth(&at);
        }
        if let Some(store) = plan.depth.and_then(|depth| depth.store) {
            let at: Vec<usize> = self
                .guest_surfaces
                .depth
                .iter()
                .enumerate()
                .filter(|(_, surface)| surface.key == store)
                .map(|(at, _)| at)
                .collect();
            self.retire_depth(&at);
        }
    }

    /// Destroy every retained surface and auxiliary
    /// spelling, at recorder drop after the device idles.
    pub(super) fn destroy_guest_surfaces(&mut self) {
        self.flush_guest_graveyard();
        for image in std::mem::take(&mut self.guest_surfaces.pool) {
            self.destroy_guest_image(image);
        }
        self.destroy_aux();
        self.destroy_depth_aux();
        let colour = std::mem::take(&mut self.guest_surfaces.colour);
        for mut surface in colour {
            if let Some(pending) = surface.pending.take() {
                self.destroy_guest_image(pending.image);
            }
            self.destroy_guest_image(surface.image);
        }
        let depth = std::mem::take(&mut self.guest_surfaces.depth);
        for surface in depth {
            self.destroy_guest_image(surface.image);
        }
    }
}
