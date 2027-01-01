//! The guest plan and its attachments, written from zero
//! for the refounded renderer: what one judged guest scene
//! hands the recorder, and the pass and attachment images
//! that plan stands. Split from `guest_record` by
//! responsibility: this file spells the plan whole and
//! owns the cached pass spellings and attachment target
//! (colour at the plan's sample count resolving in-pass
//! where multisampled, depth-stencil beside it where the
//! plan stands one, operations from the `msaa` and
//! `state` judgements); `guest_record` records draws into
//! them. Retained colour and depth surfaces and the raw
//! multisample grid are spelled here as plan identities
//! and attachment operations; `guest_surface` owns the
//! retained images themselves. A destination reader
//! stands in place where the plan names it: the colour
//! attachment is its own input attachment in the
//! general layout under the self-dependency `input`
//! judges. A reader the gate denies splits the pass
//! instead: the colour attachment stores whole, copies
//! into a sampled image at its own sample count, and a
//! continuation pass loads colour and depth where the
//! segment before it left them. Depth load or store to
//! guest memory is not spelled here.

use std::sync::Arc;

use ash::vk;

use super::super::guest_window::WindowBlock;
use super::super::input::{Accesses, ColourUsage, Layout, PassSpelling, Stages};
use super::super::msaa::{DepthWriteback, colour_attachments, grid_scale, sample_flag_word};
use super::super::pipeline::Topology;
use super::super::retained::{
    ColourKey, DepthKey, DirectConvertSource, MAX_DIRECT_CONVERT_SOURCES, MIXED_PLANE_MAX_BYTES,
    MIXED_PLANE_MAX_SEGMENTS, PlanListPricing, PlaneWriter, descriptor_bytes,
    direct_convert_row_aligned, direct_source_pairing, encode_supported, guest_bytes_per_pixel,
};
use super::super::state::{
    ColourKind, DepthAttachmentFacts, DepthFormat, JudgedState, LoadOp, StoreOp, depth_attachment,
};
use super::super::texture::{
    Copy, DepthSpelling, RetainedSpelling, SamplerState, UploadFormat, depth_spelling,
    retained_spelling,
};
use super::super::vertex::{FetchFormat, FetchKind, IndexWidth, PackedAttribute};
use super::guest_surface::{GuestImage, ImageShape};
use super::guest_surface_aux::AuxPassSpelling;
use super::{PlanRefusal, Recorder, RecorderError, colour_format, vk_colour_usage};

/// The most retained-surface crops one texture's
/// overlay reconstruction records: past it the scene
/// refuses whole rather than enumerating first.
pub const MAX_TEXTURE_CROPS: usize = 64;

/// One rectangle of a retained colour surface copied
/// into a texture's own image, in texels: where it
/// stands in its source, where it lands in the
/// texture, and its extent. Crops stand in the
/// surfaces' record order, so a later crop overwrites
/// an earlier one where they overlap, as the later
/// pass overwrote the guest bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GuestTextureCrop {
    pub key: ColourKey,
    pub src_x: u32,
    pub src_y: u32,
    pub dst_x: u32,
    pub dst_y: u32,
    pub width: u32,
    pub height: u32,
}

/// One retained colour surface's guest bytes painted
/// over a picture's tight rows where texel crops
/// cannot spell the overlay whole - a seed picture or
/// a sampled reconstruction, a texel-unaligned
/// composition or descriptor, a narrow row or a
/// segment splitting a word, or more rectangles than
/// the crop cap carries: the surface
/// by its key and the byte segments it paints, each
/// destination byte in the picture's tight rows,
/// source byte in the surface's tight rows and
/// length, in guest order. Groups stand in the
/// surfaces' record order, so a later group
/// overwrites an earlier one where they overlap, as
/// the later pass overwrote the guest bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GuestSeedBytes {
    pub key: ColourKey,
    pub segments: Vec<(usize, usize, usize)>,
}

/// The most byte segments one overlay spells: past it
/// the scene refuses whole rather than enumerating
/// first, the interval budget the overlay judgement
/// already walks under.
pub const MAX_SEED_SEGMENTS: usize = 1 << 20;

/// One exact retained depth or stencil plane a texture
/// samples: the retained surface by its key and whether
/// it stands only for this chain's sample, the plane
/// spelling the descriptor declares, whether the
/// descriptor names the stored sample grid (expanding
/// per sample) rather than the raster extent, and the
/// converted image's format word - float whole for a
/// depth lane, the byte format for a stencil byte.
/// A float depth lane over a single-sample surface
/// this scene does not also attach binds the depth
/// aspect direct, its selector routing the view's
/// components, and no conversion image stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GuestDepthSample {
    pub key: DepthKey,
    pub sample_only: bool,
    pub spelling: DepthSpelling,
    pub expand: bool,
    pub format_word: u32,
    pub direct: bool,
}

/// The retained colour surfaces one conversion
/// reads direct, in record order: each surface by
/// its key and the descriptor's first guest byte
/// relative to its base, the descriptor base format
/// its assembled texels decode under, the
/// descriptor's row pitch in guest bytes, and
/// whether one source's texels stand aligned whole
/// under the descriptor's. The conversion shader
/// addresses every descriptor byte in guest space at
/// that pitch, gathers it from the last source whose
/// tight rows hold it - encoding that texel to its
/// guest bytes and taking the byte's lane - and
/// decodes the assembled texel under the spelling
/// once, so no raw image, crop copy, patch or buffer
/// roundtrip stands between the surfaces and the
/// owned image, whatever pitch or texel width either
/// side spells.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GuestDirectConvert {
    pub sources: [Option<DirectConvertSource>; MAX_DIRECT_CONVERT_SOURCES],
    pub count: u8,
    pub base_format: u32,
    pub row_bytes: u32,
    pub aligned: bool,
    pub row_aligned: bool,
}

impl GuestDirectConvert {
    /// The sources standing, in record order.
    pub fn sources(&self) -> impl Iterator<Item = DirectConvertSource> + '_ {
        self.sources[..usize::from(self.count.min(MAX_DIRECT_CONVERT_SOURCES as u8))]
            .iter()
            .filter_map(|source| *source)
    }
}

/// One retained plane's bytes injected over a mixed
/// descriptor's colour reconstruction: the retained
/// surface by its key and whether it stands only for
/// this chain's sample, which plane the bytes stand in,
/// the guest format encoding them and the writer's
/// tight row width and sample size spelling each
/// segment's source sample, and the segments
/// themselves - destination offset in the descriptor's
/// tight rows, source offset in the plane's tight rows,
/// length - where the plane wrote last.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GuestPlaneInjection {
    pub key: DepthKey,
    pub sample_only: bool,
    pub stencil: bool,
    pub guest_format: u32,
    pub writer_width: u32,
    pub sample_bytes: usize,
    pub segments: Vec<(usize, usize, usize)>,
}

/// The proven identity one plain upload carries into
/// the resident cache: the texture identity and decode
/// identity the builder minted, the guest chain's own
/// decode identity beside them, the guest bytes the
/// descriptor names whole for retained-overwrite
/// invalidation, and how the levels below level 0
/// stand - 0 level 0 alone, 1 generated on the GPU,
/// 2 the guest's own chain, 3 built on the CPU - so
/// two spellings of one identity never serve each
/// other. The decode handles stand beside the
/// identities whole: where a decode carries no
/// identity, the held handle itself proves a later
/// binding names the same decode, without reading a
/// texel either way. `None` beside every retained,
/// window, conversion or dummy serving, which uploads
/// no captured texels whole.
#[derive(Clone, Debug)]
pub struct GuestResidentIdentity {
    pub identity: u64,
    pub decode_id: u64,
    pub mips_decode_id: u64,
    pub addr: u32,
    pub span: u64,
    pub spelling: u8,
    /// The staged length this spelling produces whole,
    /// judged from the shape alone so a hit plan with
    /// no texels staged still names its resident key.
    pub staged_len: usize,
    /// The level-0 decode this binding names, unread.
    pub source: vitars_platform::gpu::Texels,
    /// The guest chain's decode, where one stands.
    pub mips_source: Option<vitars_platform::gpu::Texels>,
}

impl PartialEq for GuestResidentIdentity {
    /// The identity whole, the decode handles aside:
    /// two bindings of one identity spell one plan
    /// whether their decodes are the held handles or
    /// rebuilt ones the decode identity names.
    fn eq(&self, other: &Self) -> bool {
        self.identity == other.identity
            && self.decode_id == other.decode_id
            && self.mips_decode_id == other.mips_decode_id
            && self.addr == other.addr
            && self.span == other.span
            && self.spelling == other.spelling
            && self.staged_len == other.staged_len
    }
}

/// What a retained serving's staged texels stand from,
/// beyond the plan shape beside them: a zero base the
/// shape spells whole, the guest levels after it proved
/// by their decode handle, or a self-window clear proved
/// by the clear and the target spelling it encodes
/// through, so changed levels or another clear under one
/// shape never dedup onto the first binding's pixels.
/// The plan carries it whole, so the staged skeleton and
/// the held serving key drop the texels it spells
/// instead of cloning them beside the shape.
#[derive(Clone, Debug)]
pub enum ServingProof {
    Shape,
    Levels {
        texels: vitars_platform::gpu::Texels,
        levels: u32,
        bytes: usize,
    },
    Clear {
        clear: [u32; 4],
        own_format: u32,
        desc_bpp: usize,
    },
}

impl ServingProof {
    /// Whether this proof spells the same staged texels
    /// as `other` whole, by decode handle or clear
    /// spelling, never by reading a texel either way.
    pub fn proves(&self, other: &ServingProof) -> bool {
        match (self, other) {
            (ServingProof::Shape, ServingProof::Shape) => true,
            (
                ServingProof::Levels {
                    texels,
                    levels,
                    bytes,
                },
                ServingProof::Levels {
                    texels: candidate,
                    levels: candidate_levels,
                    bytes: candidate_bytes,
                },
            ) => {
                levels == candidate_levels
                    && bytes == candidate_bytes
                    && texels.same_decode(candidate)
            }
            (
                ServingProof::Clear {
                    clear,
                    own_format,
                    desc_bpp,
                },
                ServingProof::Clear {
                    clear: candidate,
                    own_format: candidate_format,
                    desc_bpp: candidate_bpp,
                },
            ) => clear == candidate && own_format == candidate_format && desc_bpp == candidate_bpp,
            _ => false,
        }
    }
}

impl PartialEq for ServingProof {
    fn eq(&self, other: &Self) -> bool {
        self.proves(other)
    }
}

/// One bound texture as the texture plan judged it: the
/// texels to upload whole and the sampler spelling, or
/// the retained colour surface standing exact at the
/// texture's guest address, whose image binds in place
/// and whose captured texels are stale and never upload.
/// A texture naming a window over retained surfaces
/// instead carries the crops reconstructing it, copied
/// into its own image before any draw samples it, and
/// no captured texels - or, where crops cannot spell
/// the overlay whole, its byte segments painted over
/// the zero base through the scratch; where the
/// overlay's zero grace completes a partial window, or
/// covers the descriptor whole, the texels stand as
/// its transparent-zero base, uploaded first under
/// the crops or the segments. A descriptor in
/// another base format at the surface's texel width
/// reads those reconstructed bytes converted: its
/// packed lanes decode per texel before any draw
/// samples the image, where the four-byte siblings
/// route their lanes through the view alone. A
/// descriptor naming a retained depth or stencil
/// plane exact converts that plane into its own
/// image the same way, float whole for a depth lane
/// and the byte for a stencil byte. A descriptor
/// crossing from retained colour into an earlier
/// plane carries the plane bytes it crosses as
/// injections over the reconstruction, patched into
/// the reconstructed rows before any decode, where
/// the plane wrote last. A window of this pass's own
/// target the earlier draws wrote carries its one
/// crop from the colour attachment itself, refilled
/// in the segment split before its reader instead of
/// the prerender half, so the sample stands as the
/// draws before the reader left it.
#[derive(Clone, Debug, PartialEq)]
pub struct GuestTexturePlan {
    pub width: u32,
    pub height: u32,
    pub texels: Vec<u8>,
    pub sampler: SamplerState,
    pub source: Option<ColourKey>,
    pub crops: Vec<GuestTextureCrop>,
    /// The overlay in guest bytes where crops cannot
    /// spell it whole - a narrow row or a segment
    /// splitting a word, or more rectangles than the
    /// crop cap carries - painted over the zero base
    /// in record order before any decode; empty where
    /// crops, an exact source or an upload serve.
    pub overlay_bytes: Vec<GuestSeedBytes>,
    /// How the retained bytes spell the descriptor,
    /// where a retained serving stands; `None` for an
    /// upload, whose texels already stand decoded
    /// through the descriptor whole.
    pub retained: Option<RetainedSpelling>,
    /// The retained plane this texture converts exact,
    /// where it samples one; no captured texels, source
    /// or crops stand beside it.
    pub depth: Option<GuestDepthSample>,
    /// The plane bytes a mixed descriptor injects over
    /// its colour reconstruction, in the mixed plan's
    /// order; empty where no plane byte stands last in
    /// the descriptor.
    pub injections: Vec<GuestPlaneInjection>,
    /// The crop stands over this pass's own colour
    /// attachment and refills live in the split before
    /// the reader; `false` where every crop copies an
    /// earlier surface in the prerender half.
    pub self_live: bool,
    /// The owned image's upload spelling: the sRGB
    /// spelling where a gamma descriptor reads byte
    /// texels, the float spelling where the seam stands
    /// float, plain RGBA8 otherwise. An exact retained
    /// source under a gamma descriptor names the sRGB
    /// view of its own image here; a depth conversion
    /// names its format word in the sample instead.
    pub format: UploadFormat,
    /// Mip levels the owned image carries, the chain
    /// stopping at the guest's declared count; one
    /// where no chain stands.
    pub levels: u32,
    /// The chain below level 0 generates on the GPU by
    /// blit once level 0 stands, upload or overlay
    /// alike; `false` where the guest's own levels or
    /// the CPU chain already staged every level, and
    /// where one level stands alone.
    pub generate_mips: bool,
    /// The staging copies an upload records, one a
    /// level, offsets into `texels`; empty where the
    /// texels stand as one level-0 base under crops or
    /// a conversion, or no texels stand at all. Over a
    /// retained reconstruction the guest's own levels
    /// below level 0 copy from these beside the crops,
    /// as the proven chain uploads them under its
    /// reconstructed level 0.
    pub upload_copies: Vec<Copy>,
    /// The texels begin with the transparent-zero base
    /// the overlay grace spells, whole at the raw
    /// extent, under the crops and any guest levels
    /// staged after it.
    pub zero_base: bool,
    /// Image array layers: six for a cube sampler's
    /// faces, one otherwise, a cube on a plain sampler
    /// included, whose face 0 alone binds.
    pub layers: u32,
    /// The owned image views as a cube: six square
    /// layers, captured whole or one flat face
    /// replicated over them. `false` where a plain
    /// sampler reads one layer, a cube's face 0
    /// included, and beside every retained serving,
    /// which no cube spelling serves.
    pub cube: bool,
    /// The declared sampler unit this plan binds, for
    /// the sampled diagnostic's substitution verdict.
    pub unit: u8,
    /// No texture stood bound at the unit: the plan is
    /// the transparent-black dummy, counted whole.
    pub dummy: bool,
    /// The resident identity, where this plan uploads
    /// captured texels whole and nothing retained
    /// stands beside them. Where planning proved the
    /// resident hit by identity, the texels and upload
    /// copies stand empty whole: nothing staged, the
    /// resident image binds as it stands.
    pub resident: Option<GuestResidentIdentity>,
    /// The scene staging this serving's texels stand
    /// under, where planning staged them whole: a zero
    /// base, the guest levels after it, or a self-window
    /// clear, each staged once a scene however many
    /// draws bind the serving. The first binding carries
    /// its texels and upload copies whole under a fresh
    /// stage; a later binding planning proved the same
    /// serving and texel source carries the stage alone,
    /// its texels and copies empty, and records only as
    /// the hit the serving that stage built or proved
    /// answers. Zero beside every plan staging no
    /// serving texels.
    pub serving_stage: u64,
    /// What the staged texels stand from, where
    /// planning staged a serving whole: the held
    /// serving key and the staged skeleton drop the
    /// texels this proof spells and answer a later
    /// binding by it whole. `None` beside every plan
    /// staging no serving texels, whose texels stand
    /// as they spell or not at all.
    pub proof: Option<ServingProof>,
    /// This binding builds the serving its stage
    /// names; a later binding of the same stage
    /// stands deduped beside it. A synthetic zero
    /// base builds from a GPU clear with no staged
    /// texels, so emptiness alone cannot spell it.
    pub serving_builds: bool,
    /// The retained surfaces this conversion reads
    /// direct, where it stands; no source, crops,
    /// overlay bytes, injections or zero base stand
    /// beside it, and the guest levels below level 0
    /// stage or generate as a conversion's do. It
    /// stands boxed whole: its source array priced
    /// every sampler plan's clone and move a draw,
    /// resident and dummy plans included, where a
    /// direct conversion stands beside few bindings
    /// whole.
    pub direct_convert: Option<Box<GuestDirectConvert>>,
}

impl GuestTexturePlan {
    /// The reconstructed rows' width in four-byte
    /// words: the descriptor's tight row at its own
    /// texel width, rounded up to whole words, where a
    /// conversion decodes it; the descriptor width
    /// itself where no conversion stands. Crops,
    /// injections and the zero base all stand in this
    /// word space, so a narrower descriptor texel
    /// reads across the words its bytes lie in.
    pub fn raw_width(&self) -> u32 {
        match self.retained {
            Some(RetainedSpelling::Convert { base_format, .. }) => {
                let bpp = descriptor_bytes(base_format).unwrap_or(4) as u32;
                self.width.saturating_mul(bpp).div_ceil(4).max(1)
            }
            _ => self.width,
        }
    }

    /// The descriptor's tight row in guest bytes: its
    /// width at its own texel width where a conversion
    /// decodes it, four bytes a texel otherwise.
    pub fn tight_row_bytes(&self) -> u32 {
        match self.retained {
            Some(RetainedSpelling::Convert { base_format, .. }) => self
                .width
                .saturating_mul(descriptor_bytes(base_format).unwrap_or(4) as u32),
            _ => self.width.saturating_mul(4),
        }
    }

    /// Every retained surface this texture reads, the
    /// exact source or each crop's surface in order.
    pub fn retained_keys(&self) -> impl Iterator<Item = ColourKey> + '_ {
        self.source
            .into_iter()
            .chain(
                self.direct_convert
                    .iter()
                    .flat_map(|direct| direct.sources().map(|source| source.key)),
            )
            .chain(self.crops.iter().map(|crop| crop.key))
            .chain(self.overlay_bytes.iter().map(|group| group.key))
    }

    /// Whether this plan stands empty beside the stage
    /// an earlier binding of its scene staged whole:
    /// nothing to upload, the standing serving that
    /// stage answers binds instead.
    pub fn serving_deduped(&self) -> bool {
        self.serving_stage != 0 && self.texels.is_empty() && !self.serving_builds
    }

    /// The cheap identity a serving scan answers by:
    /// every scalar, key and list length
    /// [`Self::same_serving`] requires equal, folded
    /// whole, so two plans spelling one serving stand
    /// at one mix and a scan compares whole only the
    /// servings standing there. The texels, copies,
    /// proof, stage, sampler and unit stand aside:
    /// the held key drops or adopts them beside the
    /// candidate, so they separate nothing here.
    pub fn serving_mix(&self) -> u64 {
        let mut hash = 0x9e37_79b9_7f4a_7c15u64;
        let mut fold = |word: u64| {
            hash ^= word.wrapping_add(0x9e37_79b9_7f4a_7c15);
            hash = hash.rotate_left(13).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        };
        fold(u64::from(self.width));
        fold(u64::from(self.height));
        match self.source {
            Some(key) => {
                fold(1);
                fold(u64::from(key.addr));
                fold(u64::from(key.width));
                fold(u64::from(key.height));
                fold(u64::from(key.stride_px));
                fold(u64::from(key.format));
                fold(u64::from(key.gamma));
            }
            None => fold(0),
        }
        fold(self.crops.len() as u64);
        fold(self.overlay_bytes.len() as u64);
        match self.retained {
            Some(RetainedSpelling::Routed(selector)) => {
                fold(1);
                fold(u64::from(selector));
            }
            Some(RetainedSpelling::Convert {
                base_format,
                selector,
            }) => {
                fold(2);
                fold(u64::from(base_format));
                fold(u64::from(selector));
            }
            None => fold(0),
        }
        match self.depth {
            Some(sample) => {
                fold(1);
                fold(u64::from(sample.key.addr));
                fold(u64::from(sample.key.width));
                fold(u64::from(sample.key.height));
                fold(sample.key.format_word as i64 as u64);
                fold(u64::from(sample.key.samples));
                fold(u64::from(sample.sample_only));
                fold(u64::from(sample.spelling.stencil_plane));
                fold(u64::from(sample.spelling.base_format));
                fold(u64::from(sample.spelling.selector));
                fold(u64::from(sample.expand));
                fold(u64::from(sample.format_word));
                fold(u64::from(sample.direct));
            }
            None => fold(0),
        }
        fold(self.injections.len() as u64);
        fold(u64::from(self.self_live));
        fold(match self.format {
            UploadFormat::Rgba8Unorm => 0,
            UploadFormat::Rgba8Srgb => 1,
            UploadFormat::Rgba16Float => 2,
            UploadFormat::Rg32Float => 3,
            UploadFormat::Rg16Float => 4,
        });
        fold(u64::from(self.levels));
        fold(u64::from(self.generate_mips));
        fold(u64::from(self.zero_base));
        fold(u64::from(self.layers));
        fold(u64::from(self.cube));
        fold(u64::from(self.dummy));
        fold(u64::from(self.resident.is_some()));
        match &self.direct_convert {
            Some(direct) => {
                fold(1);
                fold(u64::from(direct.count));
                fold(u64::from(direct.base_format));
                fold(u64::from(direct.row_bytes));
                fold(u64::from(direct.aligned));
                fold(u64::from(direct.row_aligned));
            }
            None => fold(0),
        }
        hash
    }

    /// Whether two texture plans spell one retained
    /// serving: every field whole, the unit and sampler
    /// aside - the sampler caches by state and binds
    /// beside the shared image - and the zero base aside
    /// where it stands alone, its texels spelled by the
    /// shape and dropped from the held key whole. A
    /// deduped plan stands on its stage alone beside
    /// the shape: planning proved its texel source the
    /// staged binding's own, so only the serving that
    /// stage built or proved answers it, never another
    /// serving of the same shape carrying other levels.
    pub fn same_serving(&self, plan: &GuestTexturePlan) -> bool {
        self.width == plan.width
            && self.height == plan.height
            && self.source == plan.source
            && self.crops == plan.crops
            && self.overlay_bytes == plan.overlay_bytes
            && self.retained == plan.retained
            && self.depth == plan.depth
            && self.injections == plan.injections
            && self.self_live == plan.self_live
            && self.format == plan.format
            && self.levels == plan.levels
            && self.generate_mips == plan.generate_mips
            && self.zero_base == plan.zero_base
            && self.layers == plan.layers
            && self.cube == plan.cube
            && self.dummy == plan.dummy
            && self.resident == plan.resident
            && self.direct_convert == plan.direct_convert
            && if plan.serving_deduped() {
                self.serving_stage == plan.serving_stage
            } else {
                self.upload_copies == plan.upload_copies
                    && match (&self.proof, &plan.proof) {
                        (Some(held), Some(candidate)) => held.proves(candidate),
                        _ => {
                            (self.zero_base && self.upload_copies.is_empty())
                                || self.texels == plan.texels
                        }
                    }
            }
    }
}

/// Whether `crops` cover every texel of a `width` by
/// `height` texture: the union of their destination
/// rectangles is the whole extent, so no texel samples
/// bytes no crop wrote. Judged over the crops' own
/// row edges, never texel by texel. At the crop cap
/// the edges and spans stand in standing arrays on
/// the stack; past it a fallback list allocates
/// priced into `pricing` whole.
pub(crate) fn crops_cover(
    width: u32,
    height: u32,
    crops: &[GuestTextureCrop],
    pricing: &mut PlanListPricing,
) -> bool {
    if width == 0 || height == 0 || crops.is_empty() {
        return false;
    }
    if crops.len() > MAX_TEXTURE_CROPS {
        let mut edges: Vec<u32> = Vec::with_capacity(crops.len() * 2 + 2);
        pricing.note_alloc::<u32>(edges.capacity());
        edges.push(0);
        edges.push(height);
        for crop in crops {
            edges.push(crop.dst_y.min(height));
            edges.push(crop.dst_y.saturating_add(crop.height).min(height));
        }
        edges.sort_unstable();
        edges.dedup();
        return crops_cover_edges(width, crops, &edges, pricing);
    }
    let mut edges = [0u32; MAX_TEXTURE_CROPS * 2 + 2];
    let mut count = 0usize;
    edges[count] = 0;
    count += 1;
    edges[count] = height;
    count += 1;
    for crop in crops {
        edges[count] = crop.dst_y.min(height);
        count += 1;
        edges[count] = crop.dst_y.saturating_add(crop.height).min(height);
        count += 1;
    }
    edges[..count].sort_unstable();
    let mut deduped = 0usize;
    for read in 0..count {
        if deduped == 0 || edges[read] != edges[deduped - 1] {
            edges[deduped] = edges[read];
            deduped += 1;
        }
    }
    crops_cover_edges(width, crops, &edges[..deduped], pricing)
}

/// [`crops_cover`] over its sorted row edges whole.
fn crops_cover_edges(
    width: u32,
    crops: &[GuestTextureCrop],
    edges: &[u32],
    pricing: &mut PlanListPricing,
) -> bool {
    edges.windows(2).all(|band| {
        let (top, bottom) = (band[0], band[1]);
        if top >= bottom {
            return true;
        }
        if crops.len() > MAX_TEXTURE_CROPS {
            let mut spans: Vec<(u32, u32)> = crops
                .iter()
                .filter(|crop| {
                    crop.dst_y <= top && crop.dst_y.saturating_add(crop.height) >= bottom
                })
                .map(|crop| (crop.dst_x, crop.dst_x.saturating_add(crop.width)))
                .collect();
            pricing.note_alloc::<(u32, u32)>(spans.capacity());
            spans.sort_unstable();
            return spans_cover(width, &spans);
        }
        let mut spans = [(0u32, 0u32); MAX_TEXTURE_CROPS];
        let mut count = 0usize;
        for crop in crops {
            if crop.dst_y <= top && crop.dst_y.saturating_add(crop.height) >= bottom {
                spans[count] = (crop.dst_x, crop.dst_x.saturating_add(crop.width));
                count += 1;
            }
        }
        spans[..count].sort_unstable();
        spans_cover(width, &spans[..count])
    })
}

/// Whether sorted destination spans cover `[0, width)`.
fn spans_cover(width: u32, spans: &[(u32, u32)]) -> bool {
    let mut covered_to = 0u32;
    for &(start, end) in spans {
        if start > covered_to {
            return false;
        }
        covered_to = covered_to.max(end);
    }
    covered_to >= width
}

/// Whether the byte groups cover every byte of a
/// `width` by `height` picture's tight rows: the
/// union of their destination segments is the whole
/// extent, so no byte stands from stale contents
/// where the zero grace does not answer it. Each
/// group's segments stand in destination order as
/// the overlay spelled them, so the groups merge by
/// standing cursors where they stand; a group past
/// the standing count or out of order falls back to
/// the sorted span list, priced into `pricing`.
pub(crate) fn byte_segments_cover(
    tight_row: u32,
    word_row: u32,
    height: u32,
    groups: &[GuestSeedBytes],
    pricing: &mut PlanListPricing,
) -> bool {
    if tight_row == 0 || word_row < tight_row || height == 0 || groups.is_empty() {
        return false;
    }
    let ordered = groups.len() <= 64
        && groups
            .iter()
            .all(|group| group.segments.windows(2).all(|pair| pair[0].0 <= pair[1].0));
    if !ordered {
        let mut spans: Vec<(usize, usize)> = groups
            .iter()
            .flat_map(|group| {
                group
                    .segments
                    .iter()
                    .map(|&(dst, _, len)| (dst, dst.saturating_add(len)))
            })
            .collect();
        pricing.note_alloc::<(usize, usize)>(spans.capacity());
        spans.sort_unstable();
        return (0..height).all(|y| {
            let start = y as usize * word_row as usize;
            let end = start + tight_row as usize;
            let mut covered_to = start;
            for &(span_start, span_end) in &spans {
                if span_start > covered_to {
                    break;
                }
                covered_to = covered_to.max(span_end);
                if covered_to >= end {
                    break;
                }
            }
            covered_to >= end
        });
    }
    let mut at = [0usize; 64];
    let mut covered_to = 0usize;
    (0..height).all(|y| {
        let start = y as usize * word_row as usize;
        let end = start + tight_row as usize;
        covered_to = covered_to.max(start);
        while covered_to < end {
            // The next segment in destination order
            // across the groups' standing cursors.
            let mut next: Option<(usize, usize, usize)> = None;
            for (group_at, group) in groups.iter().enumerate() {
                if let Some(&(dst, _, len)) = group.segments.get(at[group_at])
                    && next.is_none_or(|(held, _, _)| dst < held)
                {
                    next = Some((dst, dst.saturating_add(len), group_at));
                }
            }
            let Some((span_start, span_end, group_at)) = next else {
                return false;
            };
            if span_start > covered_to {
                return false;
            }
            covered_to = covered_to.max(span_end);
            at[group_at] += 1;
        }
        true
    })
}

/// One attribute as the packed row spells it: its
/// location, its offset in the row, and its fetch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GuestAttributePlan {
    pub location: u32,
    pub offset: u32,
    pub format: FetchFormat,
}

/// One SA bank as planning hands it to recording:
/// the captured bytes by shared allocation and the
/// range its declared lanes bind. Recording writes
/// the bytes whole into its arena, truncated or
/// zero-padded to the range at the write, so
/// planning allocates and copies no padded bank a
/// draw for bytes recording copies again beside it.
/// A range of zero binds nothing, whatever bytes
/// the capture carried.
#[derive(Clone, Debug, PartialEq)]
pub struct SaBank {
    pub bytes: Arc<[u8]>,
    pub range: u64,
}

impl SaBank {
    pub fn is_empty(&self) -> bool {
        self.range == 0
    }

    pub fn len(&self) -> usize {
        self.range as usize
    }
}

/// One guest draw as every governed plan judged it.
/// `words` are the guest module's SPIR-V (both entries,
/// `vs_main` and `fs_main`); `geometry` is the packed row
/// stream with the zero vertex's row appended, so a
/// clamped index fetches it, and the clamped indices at
/// the guest's own width standing whole after it at
/// `vertex_bytes`, one allocation recording uploads in
/// place; the SA banks stand by reference at
/// the range their declared lanes bind, empty where the
/// program declares none; `clip_block` is the 112-byte
/// block the clip fixup reads.
#[derive(Clone, Debug, PartialEq)]
pub struct GuestDrawPlan {
    pub words: Arc<[u32]>,
    /// One packed-row attribute a linked location: where
    /// it lands and how the vertex stage fetches it, the
    /// guest's own format where the device fetches it
    /// whole and the repacked lane where it cannot. The
    /// layout judgement's allocation stands here whole,
    /// its guest binding and fill already packed into the
    /// geometry beside it; recording reads the location,
    /// offset and format alone.
    pub attributes: Vec<PackedAttribute>,
    pub stride: u32,
    /// The one geometry block whole, shared where
    /// consecutive draws name one geometry allocation:
    /// the front entry packs it once and every
    /// replaying draw binds the same block.
    pub geometry: Arc<[u8]>,
    /// Where the indices stand in `geometry`: the packed
    /// rows and the zero row whole, a stride multiple.
    pub vertex_bytes: usize,
    /// Whole primitives' indices, at `index_width`.
    pub index_count: u32,
    pub index_width: IndexWidth,
    /// The SA banks by reference whole: the captured
    /// allocation and the range it binds, padded or
    /// truncated only where recording writes it.
    pub vert_sa: SaBank,
    pub frag_sa: SaBank,
    /// The guest-memory window block each stage binds
    /// beside its SA bank, packed whole by the window
    /// judgement; `None` where the program declares none.
    pub vert_window: Option<WindowBlock>,
    pub frag_window: Option<WindowBlock>,
    /// The retained-surface fills overwriting the packed
    /// window bytes where a window names an earlier
    /// surface, in record order; empty where every window
    /// reads its captured bytes whole.
    pub window_fills: Vec<GuestWindowFill>,
    pub clip_block: [u8; 112],
    /// The fragment samplers' textures in ascending unit
    /// order, one a declared sampler; their pairs stand
    /// first in the sampler set.
    pub fragment_textures: Vec<GuestTexturePlan>,
    /// The vertex samplers' textures in ascending unit
    /// order; their pairs stand after every fragment
    /// pair in the sampler set, the stages numbering
    /// their units independently.
    pub vertex_textures: Vec<GuestTexturePlan>,
    pub viewport: [f32; 4],
    pub scissor: [i32; 4],
    pub state: JudgedState,
    /// The pipeline topology the indices assemble by:
    /// triangles stand expanded into a list, while a
    /// line, point or edge draw's indices stand in
    /// segment or point order and only this spelling
    /// draws them whole.
    pub topology: Topology,
    /// The fragment reads the destination colour the
    /// pass is writing, served in place as the colour
    /// attachment's own input attachment where the
    /// scene's `dest_input` stands, and by the copy
    /// split where it does not. A dual-source or
    /// recovered-blend lowering reads nothing here: the
    /// blend unit serves it and this stands false.
    pub needs_dest: bool,
    /// The link lowered the destination read to the
    /// dual-source blend: the blend unit serves each
    /// sample and the fragment shades once a pixel,
    /// where a reader the lowering did not take shades
    /// per sample at a multisampled target.
    pub dual_source: bool,
    /// The fragment body is elided whole: no colour
    /// reaches an attachment and no discard, depth
    /// write or store window stands in it, so the
    /// pipeline binds the trivial fragment and depth
    /// and stencil are the draw's whole effect.
    pub fragment_elided: bool,
}

/// One retained colour surface copy into a packed window
/// block: the surface by its retained identity, the stage
/// whose block it fills (0 vertex, 1 fragment), the texel
/// rectangle read, and where its first row lands in the
/// block, rows stepping by the surface's guest pitch.
/// Recording copies it in the prerender half, after the
/// host bytes it overwrites, in plan order, so the latest
/// writer wins where it covers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GuestWindowFill {
    pub key: ColourKey,
    pub stage: u32,
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub rows: u32,
    pub dst: u64,
    pub row_pitch_px: u32,
}

/// The depth-stencil attachment one guest scene stands,
/// as judged whole: the chosen format, the guest clear
/// values a cleared start loads, and the retained
/// surfaces a FORCE_LOAD starts from and a FORCE_STORE
/// leaves behind. `load_served` names a load an exact
/// retained surface answers; a load with nothing retained
/// starts cleared.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GuestDepthPlan {
    pub format: DepthFormat,
    pub clear_depth: f32,
    pub clear_stencil: u32,
    pub load: Option<DepthKey>,
    pub store: Option<DepthKey>,
    pub load_served: bool,
    pub stencil_addr: u32,
    /// The store stands only for a later pass's sample
    /// in this chain: the guest never stored it, so it
    /// ends with the chain and no load or later chain
    /// may name it.
    pub sample_store: bool,
    /// The plane writer this scene spells where its
    /// guest form is known exact - a published format,
    /// one sample, the stencil plane named where the
    /// format writes one separately - so a later mixed
    /// descriptor may inject its bytes; `None` where
    /// the bytes have no established guest form and a
    /// crossing refuses whole named.
    pub writer: Option<PlaneWriter>,
    /// The planes' guest ranges as this scene prices
    /// them, depth then stencil, whatever the writer
    /// judgement answered: a crossing descriptor meets
    /// the plane by these spans.
    pub ranges: [(u32, u64); 2],
}

/// One guest scene as judged whole: raster extent, clear,
/// the sample count the colour attachment rasterises at
/// (one, two or four, resolving in-pass where the stored
/// picture is the resolve), the retained colour identity
/// at its stored extent (the raw sample grid where `raw`
/// stands), whether that surface loads instead of
/// clearing and whether this scene retains its result,
/// the depth-stencil attachment where the scene stands
/// one, and draws in submission order. A depth-only
/// scene stands no colour attachment or retained colour
/// at all: its key is the synthetic extent identity
/// alone and its depth plan always stands. An empty
/// colour scene retains nothing and disturbs no retained
/// surface.
/// How a non-plain picture starts from its seed's
/// guest bytes: decoded through the target format's
/// own descriptor spelling, or copied as the raw
/// words a raw picture holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GuestSeedDecode {
    Convert { base_format: u32, selector: u32 },
    Raw64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct GuestScenePlan {
    /// The raster extent the pass records at: the guest
    /// extent times `scale`, where the internal-resolution
    /// gate scaled the final pass whole. The colour key
    /// still names the guest surface at its stored extent,
    /// so the seed upscales into this extent and the box
    /// resolve writes the retained picture back at the
    /// guest extent beside it.
    pub width: u32,
    pub height: u32,
    /// Internal resolution this pass actually renders at:
    /// 2 only where the gate proved the shape extent-free,
    /// else 1. A scaled pass is single-sample byte colour,
    /// reads its destination and window position nowhere,
    /// hands no depth off, seeds upscaled in exact nearest
    /// blocks, box-resolves into the retained picture and
    /// hands back those guest-extent bytes, never a final
    /// image presenting in place.
    pub scale: u32,
    pub clear: [f32; 4],
    pub samples: u32,
    pub depth_only: bool,
    pub colour_kind: ColourKind,
    pub alpha_single: bool,
    pub alpha_fix: bool,
    pub colour_key: ColourKey,
    pub raw: bool,
    pub load_colour: bool,
    pub retain_colour: bool,
    /// The chain's final drawn pass, or a single
    /// scene: its colour stands over its own depth
    /// store, where an earlier pass's store supersedes
    /// the colour it aliases, as the proven chain
    /// marks the final composite standing.
    pub final_pass: bool,
    /// The overlay seed a chain pass composing over an
    /// overlapping retained target its exact identity
    /// does not name starts from: crops of the earlier
    /// surfaces' rectangles, in record order, copied
    /// into the retained picture before the pass loads
    /// it, so a blended or destination-reading pass
    /// composes over what guest memory holds and a
    /// replacing pass leaves the seed standing where
    /// its geometry does not paint. Empty where the
    /// exact load or the clear spells the start whole.
    pub seed_crops: Vec<GuestTextureCrop>,
    /// The overlay seed spelled in guest bytes where
    /// crops cannot spell it whole, painted over the
    /// retained picture's tight rows through the
    /// scratch in record order before the pass loads
    /// it, over the same zero base the crops take.
    /// Empty where the crops, the exact load or the
    /// clear spell the start whole; never beside
    /// `seed_crops`.
    pub seed_bytes: Vec<GuestSeedBytes>,
    /// The seed stands over a transparent-zero base:
    /// the crops alone do not cover the stored extent
    /// and the overlay's zero grace - pitch padding or
    /// the row past a surface's end - answers the rest
    /// as zero, never as the clear or stale contents.
    pub seed_zero: bool,
    /// The seed's guest bytes decode into a non-plain
    /// picture whole: the target format's own descriptor
    /// spelling where one stands exact, the raw words
    /// copied whole where the picture stands raw. The
    /// scratch holds the target's tight guest rows and
    /// the picture starts from their decode, never from
    /// a byte picture no attachment spells. `None`
    /// beside the plain seed the crops or bytes paint.
    pub seed_decode: Option<GuestSeedDecode>,
    /// Destination reads stand in place: the colour
    /// attachment is its own input attachment in the
    /// general layout, with the self-dependency and
    /// reader barrier the `input` judgement spells, at
    /// one, two or four samples over a resolved
    /// picture or a raw grid alike. A reader where
    /// this stands false takes the copy split instead.
    pub dest_input: bool,
    /// The guest ranges this pass's depth and stencil
    /// planes name, priced as the guest format lays
    /// them out whether the pass stands depthless or
    /// not: an earlier pass naming a plane claims it
    /// against a later descriptor in the chain, stored
    /// or not, as the proven chain claims it.
    pub plane_ranges: [(u32, u64); 2],
    pub depth: Option<GuestDepthPlan>,
    /// The depth planes this pass owes guest memory,
    /// judged whole by the chain before recording
    /// (`guest_depth`); `None` where it owes nothing or
    /// a later pass superseded the plan, so no copy
    /// queues behind it.
    pub depth_writeback: Option<DepthWriteback>,
    /// The sampled diagnostic reads this pass's stored
    /// grid whole beside its resolved picture: a raw
    /// intermediate on a sampled chain, whose resolved
    /// bytes alone would hide a black grid behind a
    /// lit resolve or the reverse.
    pub diag_grid: bool,
    pub draws: Vec<GuestDrawPlan>,
}

impl GuestScenePlan {
    /// The seed scratch's width in words: the picture's
    /// tight guest row rounded up to whole words where
    /// a decode stands, its stored width plain.
    pub fn seed_word_width(&self) -> u32 {
        match self.seed_decode {
            Some(_) => {
                let guest_bpp =
                    super::super::retained::guest_bytes_per_pixel(self.colour_key.format)
                        .unwrap_or(4) as u32;
                (self.colour_key.width * guest_bpp).div_ceil(4)
            }
            None => self.colour_key.width,
        }
    }

    /// The stored picture's extent: the raw grid where
    /// the target stores samples, the raster extent
    /// otherwise.
    pub fn stored_extent(&self) -> (u32, u32) {
        (self.colour_key.width, self.colour_key.height)
    }

    /// Whether a destination reader takes the copy
    /// split: a draw reads the destination and the
    /// in-place spelling does not stand, so recording
    /// ends the segment before that draw, copies the
    /// colour attachment whole into a sampled image at
    /// the scene's sample count, and resumes in a
    /// continuation pass loading colour and depth.
    pub fn dest_copy(&self) -> bool {
        !self.dest_input && self.draws.iter().any(|draw| draw.needs_dest)
    }

    /// Whether the retained picture seeds this pass
    /// as its first draw: a load the single-sample
    /// attachment cannot spell in place, multisampled
    /// or scaled, contracts or upscales from the
    /// retained image inside the pass instead of a
    /// separate fullscreen pass storing the samples
    /// for the pass to load back.
    pub fn seeds_in_pass(&self) -> bool {
        self.load_colour && (self.samples > 1 || self.scale > 1)
    }

    /// The attachments this plan's pass stands, as an
    /// auxiliary pipeline spelling whole.
    pub(super) fn aux_pass_spelling(&self) -> AuxPassSpelling {
        AuxPassSpelling::guest(
            self.colour_kind,
            self.samples,
            self.raw,
            self.depth.map(|depth| depth.format),
            self.dest_input,
        )
    }

    /// Whether any reader splits the pass segment: a
    /// destination copy, or a live self-window refill
    /// copying its window out of the attachment before
    /// its reader. Every segment of a split scene
    /// stores colour and depth whole, so the copy and
    /// the continuation read what the draws before
    /// them wrote.
    pub fn segment_split(&self) -> bool {
        self.dest_copy()
            || self.draws.iter().any(|draw| {
                draw.fragment_textures
                    .iter()
                    .chain(&draw.vertex_textures)
                    .any(|texture| texture.self_live)
            })
    }
}

/// Most guest draws one scene records: the descriptor
/// pool is sized from the draw count, and a scene past
/// this refuses whole instead of growing it without
/// bound. A gameplay pass carries hundreds of draws,
/// so the bound stands far past a real scene.
pub const MAX_GUEST_DRAWS: usize = 4096;

/// Guest pipelines the cache holds before a chain or
/// scene opens by evicting its coldest down to three
/// quarters of this, the proven cache's soft cap
/// whole; a chain crossing it grows until the next
/// open instead of evicting under recorded work.
pub const MAX_GUEST_PIPELINES: usize = 512;

/// Guest pipelines creation refuses past, by name: the
/// proven hard cap bounding one chain's growth.
pub const MAX_GUEST_PIPELINES_HARD: usize = 4096;

/// Judge a guest plan whole before recording: extent
/// inside the device limit, every count exact, a sample
/// count the pass spells, and state the attachments
/// spell (depth or stencil state only where the depth
/// attachment stands, stencil only where its format has
/// the plane, a blend attachment present). The guest
/// judgement upstream already proved these; this check
/// is the recorder refusing a plan it cannot spell,
/// whoever built it.
pub(crate) fn judge_guest_plan(
    plan: &GuestScenePlan,
    max_image_dimension_2d: u32,
    row_cover_pricing: &mut PlanListPricing,
) -> Result<(), PlanRefusal> {
    if plan.width == 0
        || plan.height == 0
        || plan.width > max_image_dimension_2d
        || plan.height > max_image_dimension_2d
    {
        return Err(PlanRefusal::Extent);
    }
    if plan.draws.len() > MAX_GUEST_DRAWS {
        return Err(PlanRefusal::TooManyTextured);
    }
    if !plan.clear.iter().all(|value| value.is_finite()) {
        return Err(PlanRefusal::NonFinite);
    }
    if !matches!(plan.samples, 1 | 2 | 4) {
        return Err(PlanRefusal::GuestShape(format!("plan.samples;samples={};draws={}", plan.samples, plan.draws.len())));
    }
    let (scale_x, scale_y) = grid_scale(plan.samples);
    // The guest raster extent under the resolution scale:
    // the stored picture names it (times the raw grid
    // where the surface stores samples), never the scaled
    // attachment extent.
    let guest = (
        plan.width.checked_div(plan.scale.max(1)),
        plan.height.checked_div(plan.scale.max(1)),
    );
    let stored = if plan.raw {
        (
            guest.0.and_then(|width| width.checked_mul(scale_x)),
            guest.1.and_then(|height| height.checked_mul(scale_y)),
        )
    } else {
        guest
    };
    if (plan.retain_colour && plan.colour_key.addr == 0)
        || (plan.depth_only
            && (plan.samples != 1
                || plan.raw
                || plan.retain_colour
                || plan.load_colour
                || plan.dest_input
                || plan.colour_kind != ColourKind::Unorm8
                || plan.alpha_single
                || plan.alpha_fix
                || plan.colour_key.addr != 0
                || plan.colour_key.format != 0
                || plan.colour_key.gamma
                || plan.colour_key.stride_px != plan.width / plan.scale.max(1)
                || plan.depth.is_none()))
        || (!plan.depth_only
            && (plan.colour_kind != plan.colour_key.kind()
                || plan.alpha_single != plan.colour_key.alpha_single()
                || plan.alpha_fix != plan.colour_key.alpha_fix()))
        || (!plan.seed_crops.is_empty() && plan.colour_key.format != 0)
        || (plan.seed_decode.is_some()
            && (plan.seed_bytes.is_empty()
                || !plan.seed_crops.is_empty()
                || plan.colour_key.format == 0
                || super::super::retained::SurfaceGeometry::new(plan.colour_key).is_none()))
        || (plan.seed_decode.is_none()
            && !plan.seed_bytes.is_empty()
            && plan.colour_key.format != 0)
        || match plan.seed_decode {
            Some(GuestSeedDecode::Convert {
                base_format,
                selector,
            }) => {
                descriptor_bytes(base_format)
                    != super::super::retained::guest_bytes_per_pixel(plan.colour_key.format)
                    || retained_spelling(base_format, selector << 12).is_none()
                    || plan.colour_kind.is_raw64()
            }
            Some(GuestSeedDecode::Raw64) => !plan.colour_kind.is_raw64(),
            None => false,
        }
        || stored.0 != Some(plan.colour_key.width)
        || stored.1 != Some(plan.colour_key.height)
        || plan.colour_key.width > max_image_dimension_2d
        || plan.colour_key.height > max_image_dimension_2d
        || (plan.raw && plan.samples == 1)
        || (plan.load_colour && !plan.retain_colour)
        || ((!plan.seed_crops.is_empty()
            || !plan.seed_bytes.is_empty()
            || plan.seed_zero
            || plan.seed_decode.is_some())
            && (!plan.load_colour || !plan.retain_colour))
        || (plan.seed_zero && plan.seed_crops.is_empty() && plan.seed_bytes.is_empty())
        || (!plan.seed_crops.is_empty() && !plan.seed_bytes.is_empty())
        || plan.seed_crops.len() > MAX_TEXTURE_CROPS
        || plan
            .seed_bytes
            .iter()
            .map(|group| group.segments.len())
            .sum::<usize>()
            > MAX_SEED_SEGMENTS
        || plan.seed_bytes.iter().any(|group| {
            (plan.seed_decode.is_none() && group.key == plan.colour_key)
                || super::super::retained::SurfaceGeometry::new(group.key).is_none()
                || group.key.width == 0
                || group.key.height == 0
                || group.segments.is_empty()
                || group.segments.iter().any(|&(dst, src, len)| {
                    len == 0
                        || dst.checked_add(len).is_none_or(|end| {
                            end > plan.seed_word_width() as usize
                                * plan.colour_key.height as usize
                                * 4
                        })
                        || src.checked_add(len).is_none_or(|end| {
                            end > group.key.width as usize
                                * group.key.height as usize
                                * super::super::retained::guest_bytes_per_pixel(group.key.format)
                                    .unwrap_or(4)
                        })
                })
        })
        || plan.seed_crops.iter().any(|crop| {
            crop.key == plan.colour_key
                || crop.key.format != 0
                || crop.width == 0
                || crop.height == 0
                || crop
                    .src_x
                    .checked_add(crop.width)
                    .is_none_or(|end| end > crop.key.width)
                || crop
                    .src_y
                    .checked_add(crop.height)
                    .is_none_or(|end| end > crop.key.height)
                || crop
                    .dst_x
                    .checked_add(crop.width)
                    .is_none_or(|end| end > plan.colour_key.width)
                || crop
                    .dst_y
                    .checked_add(crop.height)
                    .is_none_or(|end| end > plan.colour_key.height)
        })
        || (plan.dest_input
            && (!matches!(plan.samples, 1 | 2 | 4)
                || plan.colour_kind.is_raw64()
                || !plan.retain_colour
                || !plan.draws.iter().any(|draw| draw.needs_dest)))
        || (plan.draws.is_empty() && plan.dest_input)
        || !matches!(plan.scale, 1 | 2)
        || !plan.width.is_multiple_of(plan.scale.max(1))
        || !plan.height.is_multiple_of(plan.scale.max(1))
        || (plan.scale > 1
            && (plan.depth_only
                || plan.samples != 1
                || plan.raw
                || plan.dest_input
                || plan.segment_split()
                || !plan.retain_colour
                || plan.draws.is_empty()
                || !matches!(plan.colour_kind, ColourKind::Unorm8 | ColourKind::Srgb8)
                || plan.depth.is_some_and(|depth| {
                    depth.load.is_some() || depth.store.is_some() || depth.sample_store
                })
                || plan.depth_writeback.is_some()))
    {
        return Err(PlanRefusal::GuestShape(format!("plan.shape;extent={}x{};scale={};samples={};raw={};depth_only={};retain={};load={};dest_input={};kind={:?};alpha_single={};alpha_fix={};colour={:#x},{}x{},stride={},format={:#x},gamma={};stored={:?};seed_crops={};seed_groups={};seed_segments={};seed_zero={};seed_decode={:?};segment_split={};draws={}", plan.width, plan.height, plan.scale, plan.samples, plan.raw, plan.depth_only, plan.retain_colour, plan.load_colour, plan.dest_input, plan.colour_kind, plan.alpha_single, plan.alpha_fix, plan.colour_key.addr, plan.colour_key.width, plan.colour_key.height, plan.colour_key.stride_px, plan.colour_key.format, plan.colour_key.gamma, stored, plan.seed_crops.len(), plan.seed_bytes.len(), plan.seed_bytes.iter().map(|group| group.segments.len()).sum::<usize>(), plan.seed_zero, plan.seed_decode, plan.segment_split(), plan.draws.len())));
    }
    if let Some(depth) = &plan.depth {
        if !depth.clear_depth.is_finite() || !(0.0..=1.0).contains(&depth.clear_depth) {
            return Err(PlanRefusal::GuestShape(format!("plan.depth_clear;clear_depth={}", depth.clear_depth)));
        }
        let key_spells = |key: DepthKey| {
            key.addr != 0
                && key.width == plan.width / plan.scale.max(1)
                && key.height == plan.height / plan.scale.max(1)
                && key.format_word == depth.format.word() as i32
                && key.samples == plan.samples
        };
        if depth.load.is_some_and(|key| !key_spells(key))
            || depth.store.is_some_and(|key| !key_spells(key))
            || (depth.load_served && depth.load.is_none())
            || (depth.sample_store && depth.store.is_none())
        {
            return Err(PlanRefusal::GuestShape(format!("plan.depth_keys;load={:?};store={:?};load_served={};sample_store={};format={:?};extent={}x{};scale={};samples={}", depth.load, depth.store, depth.load_served, depth.sample_store, depth.format, plan.width, plan.height, plan.scale, plan.samples)));
        }
        // A named writeback stands on the store it reads:
        // the stored extent is the raster extent at the
        // plan's count, the stride covers it, and at
        // least one plane writes.
        if let Some(writeback) = &plan.depth_writeback {
            let (scale_x, scale_y) = grid_scale(plan.samples);
            if depth
                .store
                .is_none_or(|store| store.addr != writeback.depth_addr)
                || writeback.samples != plan.samples
                || writeback.width != (plan.width / plan.scale.max(1)).saturating_mul(scale_x)
                || writeback.height != (plan.height / plan.scale.max(1)).saturating_mul(scale_y)
                || writeback.stride_samples < writeback.width
                || (!writeback.write_depth && !writeback.write_stencil)
            {
                return Err(PlanRefusal::GuestShape(format!("plan.depth_writeback;addr={:#x};samples={};extent={}x{};stride={};write_depth={};write_stencil={};store={:?};plan_samples={}", writeback.depth_addr, writeback.samples, writeback.width, writeback.height, writeback.stride_samples, writeback.write_depth, writeback.write_stencil, depth.store, plan.samples)));
            }
        }
    }
    if plan.depth_writeback.is_some() && plan.depth.is_none() {
        return Err(PlanRefusal::GuestShape(format!("plan.depth_writeback_without_depth;draws={}", plan.draws.len())));
    }
    for draw in &plan.draws {
        let state = &draw.state;
        let depth_spelled = match &plan.depth {
            Some(depth) => !state.stencil.test_enable || depth.format.has_stencil(),
            None => {
                !state.depth.test_enable && !state.depth.write_enable && !state.stencil.test_enable
            }
        };
        if !depth_spelled
            || state.blend.is_none() != plan.depth_only
            || (draw.fragment_elided && draw.needs_dest)
            || (plan.depth_only && draw.needs_dest)
        {
            return Err(PlanRefusal::GuestShape(format!("plan.draw_state;depth_only={};depth_plan={};blend={};fragment_elided={};needs_dest={};depth_test={};depth_write={};stencil_test={}", plan.depth_only, plan.depth.is_some(), state.blend.is_some(), draw.fragment_elided, draw.needs_dest, state.depth.test_enable, state.depth.write_enable, state.stencil.test_enable)));
        }
        if draw.words.is_empty()
            || draw.stride == 0
            || draw.vertex_bytes == 0
            || !draw.vertex_bytes.is_multiple_of(draw.stride as usize)
            || draw.index_count == 0
            || !(draw.index_count as usize).is_multiple_of(draw.topology.index_multiple())
            || draw.geometry.len()
                != draw.vertex_bytes + draw.index_count as usize * draw.index_width.bytes()
            || draw.attributes.iter().enumerate().any(|(at, attr)| {
                vertex_format(attr.format).is_none()
                    || u64::from(attr.offset) + u64::from(attr.format.bytes())
                        > u64::from(draw.stride)
                    || draw.attributes[..at]
                        .iter()
                        .any(|held| held.location == attr.location)
            })
            || draw.fragment_textures.len() + draw.vertex_textures.len() > 64
            || draw.viewport.iter().any(|value| !value.is_finite())
            || draw.scissor[2] < 0
            || draw.scissor[3] < 0
        {
            return Err(PlanRefusal::GuestShape(format!("plan.draw_geometry;stride={};vertex_bytes={};index_count={};index_width={:?};attributes={};textures={}+{};viewport={:?};scissor={:?}", draw.stride, draw.vertex_bytes, draw.index_count, draw.index_width, draw.attributes.len(), draw.fragment_textures.len(), draw.vertex_textures.len(), draw.viewport, draw.scissor)));
        }
        // A window block stands whole vec4s or not at
        // all: headers and placements are vec4-spelled,
        // so another length is a plan no binding spells.
        for window in [&draw.vert_window, &draw.frag_window] {
            if window
                .as_ref()
                .is_some_and(|block| block.bytes.is_empty() || block.bytes.len() % 16 != 0)
            {
                return Err(PlanRefusal::GuestShape(format!("plan.window_block;bytes={}", window.as_ref().map_or(0, |block| block.bytes.len()))));
            }
        }
        // A window fill names a standing block and a
        // rectangle inside its surface, landing whole
        // inside the block at a texel boundary.
        for fill in &draw.window_fills {
            let block = match fill.stage {
                0 => &draw.vert_window,
                1 => &draw.frag_window,
                _ => return Err(PlanRefusal::GuestShape(format!("plan.window_fill_stage;stage={}", fill.stage))),
            };
            let guest_bpp =
                super::super::retained::guest_bytes_per_pixel(fill.key.format).unwrap_or(4) as u64;
            let span = u64::from(fill.rows.saturating_sub(1))
                .checked_mul(u64::from(fill.row_pitch_px) * guest_bpp)
                .and_then(|rows| rows.checked_add(u64::from(fill.width) * guest_bpp));
            if (fill.key.format != 0 && !fill.key.kind().is_raw64())
                || fill.width == 0
                || fill.rows == 0
                || fill.row_pitch_px < fill.width
                || fill
                    .x
                    .checked_add(fill.width)
                    .is_none_or(|end| end > fill.key.width)
                || fill
                    .y
                    .checked_add(fill.rows)
                    .is_none_or(|end| end > fill.key.height)
                || fill.dst % 4 != 0
                || block.as_ref().is_none_or(|block| {
                    span.and_then(|span| fill.dst.checked_add(span))
                        .is_none_or(|end| end > block.bytes.len() as u64)
                })
            {
                return Err(PlanRefusal::GuestShape(format!("plan.window_fill;stage={};key={:?};rect={},{},{}x{};row_pitch={};dst={};span={:?};block={}", fill.stage, fill.key, fill.x, fill.y, fill.width, fill.rows, fill.row_pitch_px, fill.dst, span, block.as_ref().map_or(0, |block| block.bytes.len()))));
            }
        }
        for texture in draw.fragment_textures.iter().chain(&draw.vertex_textures) {
            // Captured texels stand at the descriptor
            // extent; a retained zero base stands in
            // reconstructed word rows at the raw width,
            // narrower where the spelling's texel is.
            let zero_base = texture.zero_base
                && texture.retained.is_some()
                && texture.source.is_none()
                && texture.depth.is_none();
            let wanted = u64::from(
                if zero_base
                    || !texture.crops.is_empty()
                    || !texture.overlay_bytes.is_empty()
                    || matches!(texture.retained, Some(RetainedSpelling::Convert { .. }))
                {
                    texture.raw_width()
                } else {
                    texture.width
                },
            )
            .checked_mul(u64::from(texture.height))
            .and_then(|count| count.checked_mul(4));
            let retained = texture.source.is_some()
                || texture.direct_convert.is_some()
                || !texture.crops.is_empty()
                || !texture.overlay_bytes.is_empty()
                || texture.depth.is_some()
                || zero_base;
            // An upload's staging copies stand whole
            // inside its texels, one a level at the
            // halving extent, and generation stands only
            // over an owned chain below level 0. Over a
            // retained reconstruction the copies name
            // the guest levels below level 0 alone.
            let upload_spelled = texture.upload_copies.iter().all(|copy| {
                copy.layer < texture.layers
                    && copy.level < texture.levels
                    && copy.width == (texture.width >> copy.level).max(1)
                    && copy.height == (texture.height >> copy.level).max(1)
                    && copy
                        .offset
                        .checked_add(
                            u64::from(copy.width)
                                * u64::from(copy.height)
                                * texture.format.staging_bytes() as u64,
                        )
                        .is_some_and(|end| end <= texture.texels.len() as u64)
            }) && (texture.upload_copies.is_empty()
                || (texture.source.is_none()
                    && texture.depth.is_none()
                    && !texture.texels.is_empty()
                    && (texture.retained.is_none()
                        || texture.upload_copies.iter().all(|copy| copy.level >= 1))));
            // A live self window stands alone whole: one
            // crop of this plan's own colour surface at
            // the texture's extent, single-sample, its
            // spelling routing or decoding the copied
            // bytes, and nothing else beside it.
            let self_live_spelled = !texture.self_live
                || (plan.samples == 1
                    && !plan.depth_only
                    && matches!(plan.colour_kind, ColourKind::Unorm8 | ColourKind::Float16)
                    && !plan.raw
                    && plan.retain_colour
                    && texture.source.is_none()
                    && texture.depth.is_none()
                    && texture.injections.is_empty()
                    && texture.texels.is_empty()
                    && texture.retained.is_some()
                    && ((texture.overlay_bytes.is_empty()
                        && texture.crops.len() == 1
                        && texture.crops[0].key == plan.colour_key
                        && texture.crops[0].dst_x == 0
                        && texture.crops[0].dst_y == 0
                        && texture.crops[0].width == texture.width
                        && texture.crops[0].height == texture.height)
                        || (texture.crops.is_empty()
                            && texture.overlay_bytes.len() == 1
                            && texture.overlay_bytes[0].key == plan.colour_key
                            && plan.colour_key.format != 0)));
            // A resident plan stands staged whole for
            // its upload, or empty whole where planning
            // proved the hit by identity and staged
            // nothing; never one without the other.
            let resident_hit = texture.resident.is_some()
                && texture.texels.is_empty()
                && texture.upload_copies.is_empty();
            let resident_spelled = texture.resident.is_none()
                || (texture.source.is_none()
                    && texture.crops.is_empty()
                    && texture.overlay_bytes.is_empty()
                    && texture.retained.is_none()
                    && texture.depth.is_none()
                    && texture.injections.is_empty()
                    && !texture.self_live
                    && !texture.zero_base
                    && !texture.dummy
                    && texture.serving_stage == 0
                    && (resident_hit
                        || (!texture.texels.is_empty() && !texture.upload_copies.is_empty())));
            // A deduped serving stands empty whole beside
            // its stage: the retained spelling its staged
            // binding proved, no source, plane, resident
            // identity or live window beside it, and no
            // texels or copies of its own. A staged
            // binding carries its texels whole instead.
            let serving_deduped = texture.serving_deduped();
            let serving_spelled = texture.serving_stage == 0
                || (texture.source.is_none()
                    && texture.depth.is_none()
                    && texture.retained.is_some()
                    && texture.resident.is_none()
                    && !texture.self_live
                    && !texture.dummy
                    && !texture.cube
                    && (!serving_deduped || texture.upload_copies.is_empty()));
            if !self_live_spelled
                || !resident_spelled
                || !serving_spelled
                || !upload_spelled
                || !matches!(texture.layers, 1 | 6)
                || (texture.cube
                    && (texture.layers != 6
                        || texture.width != texture.height
                        || retained
                        || !texture.injections.is_empty()
                        || texture.self_live))
                || (texture.layers == 6 && !texture.cube)
                || texture.width == 0
                || texture.height == 0
                || texture.levels == 0
                || (texture.generate_mips
                    && (texture.levels < 2 || texture.source.is_some()))
                || (texture.source.is_some() && texture.levels != 1)
                || (texture.depth.is_some()
                    && texture.levels > 1
                    && !texture.generate_mips)
                || (!retained
                    && !resident_hit
                    && !serving_deduped
                    && texture.upload_copies.is_empty()
                    && wanted != Some(texture.texels.len() as u64))
                // Beside crops the texels stand only as
                // the whole transparent-zero base the
                // grace spells and the guest levels staged
                // after it, never captured level-0 bytes;
                // an exact source binds in place and
                // carries none.
                || (retained
                    && !texture.texels.is_empty()
                    && (texture.source.is_some()
                        || (!texture.zero_base
                            && texture.upload_copies.is_empty())
                        || (texture.zero_base
                            && texture.upload_copies.is_empty()
                            && !texture.texels.is_empty())))
                || (texture.source.is_some()
                    && (!texture.crops.is_empty() || !texture.overlay_bytes.is_empty()))
                // The byte overlay stands alone beside
                // the zero base: no
                // crops beside it, a retained spelling
                // over it, its segments inside the
                // reconstructed rows and their surfaces'
                // tight rows whole, under the segment
                // cap, covering the rows or standing
                // over the zero base the grace spells.
                || (!texture.overlay_bytes.is_empty()
                    && (!texture.crops.is_empty()
                        || texture.depth.is_some()
                        || texture.retained.is_none()
                        || texture
                            .overlay_bytes
                            .iter()
                            .map(|group| group.segments.len())
                            .sum::<usize>()
                            > MAX_SEED_SEGMENTS
                        || (!texture.zero_base
                            && !byte_segments_cover(
                                texture.tight_row_bytes(),
                                texture.raw_width() * 4,
                                texture.height,
                                &texture.overlay_bytes,
                                row_cover_pricing,
                            ))
                        || texture.overlay_bytes.iter().any(|group| {
                            super::super::retained::SurfaceGeometry::new(group.key).is_none()
                                || group.key.width == 0
                                || group.key.height == 0
                                || group.segments.is_empty()
                                || group.segments.iter().any(|&(dst, src, len)| {
                                    len == 0
                                        || dst.checked_add(len).is_none_or(|end| {
                                            end as u64
                                                > u64::from(texture.raw_width())
                                                    * u64::from(texture.height)
                                                    * 4
                                        })
                                        || src.checked_add(len).is_none_or(|end| {
                                            end > group.key.width as usize
                                                * group.key.height as usize
                                                * super::super::retained::guest_bytes_per_pixel(
                                                    group.key.format,
                                                )
                                                .unwrap_or(4)
                                        })
                                })
                        })))
                // A plane sample stands alone: no source,
                // crops or colour spelling beside it, its
                // spelling normalised as the texture
                // judgement spells it, its extent the
                // surface's raster extent or stored grid,
                // and its converted format one the
                // conversion writes whole.
                || texture.depth.is_some_and(|depth| {
                    texture.source.is_some()
                        || !texture.crops.is_empty()
                        || !texture.overlay_bytes.is_empty()
                        || texture.retained.is_some()
                        || !texture.texels.is_empty()
                        || depth.key.addr == 0
                        || !matches!(depth.key.samples, 1 | 2 | 4)
                        || depth_spelling(
                            depth.spelling.base_format,
                            depth.spelling.selector << 12,
                        ) != Some(depth.spelling)
                        || {
                            let (scale_x, scale_y) = grid_scale(depth.key.samples);
                            let (want_width, want_height) = if depth.expand {
                                (
                                    depth.key.width.checked_mul(scale_x),
                                    depth.key.height.checked_mul(scale_y),
                                )
                            } else {
                                (Some(depth.key.width), Some(depth.key.height))
                            };
                            want_width != Some(texture.width)
                                || want_height != Some(texture.height)
                                || (depth.expand && depth.key.samples == 1)
                        }
                        // The converted image stores only
                        // the spelling's lanes: R8 for a
                        // stencil byte, R32F/R16F for one
                        // depth lane, RG32F/RG16F for
                        // X8U24's pair.
                        || !matches!(
                            (depth.spelling.stencil_plane, depth.spelling.base_format, depth.format_word),
                            (true, _, 9) | (false, 0x15, 83 | 103) | (false, _, 76 | 100)
                        )
                        || (depth.direct
                            && (!matches!(depth.spelling.base_format, 0x09 | 0x12 | 0x13)
                                || depth.key.samples != 1
                                || depth.expand))
                })
                || texture.crops.len() > MAX_TEXTURE_CROPS
                // The retained spelling stands normalised
                // as the texture judgement spells it: a
                // routed selector names one of the four
                // routings, and a conversion names a
                // packed spelling over reconstructed
                // bytes, beside an exact source bound in
                // place only where the pairing spells its
                // lanes as the attachment's own whole.
                || match texture.retained {
                    None => false,
                    Some(RetainedSpelling::Routed(selector)) => selector > 3,
                    Some(
                        spelling @ RetainedSpelling::Convert {
                            base_format,
                            selector,
                        },
                    ) => {
                        retained_spelling(base_format, selector << 12) != Some(spelling)
                            || (texture.source.is_none()
                                && texture.direct_convert.is_none()
                                && texture.crops.is_empty()
                                && texture.overlay_bytes.is_empty()
                                && texture.texels.is_empty()
                                && !texture.zero_base
                                && !serving_deduped)
                    }
                }
                || texture.source.is_some_and(|key| {
                    !direct_source_pairing(key, texture.retained)
                        || key.width != texture.width
                        || key.height != texture.height
                        || key.stride_px < texture.width
                })
                // A direct conversion stands alone: its
                // capped sources in record order, every
                // relative byte offset inside the signed
                // push word at the descriptor's pitch
                // whole, each source encoding into its
                // guest bytes at a pitch the push words
                // carry, the spelling naming its base
                // whole, and nothing beside it. The
                // aligned spelling stands only where one
                // source's texel width, alignment and
                // pitch step match the descriptor's.
                || texture.direct_convert.as_ref().is_some_and(|direct| {
                    let desc_bpp = descriptor_bytes(direct.base_format);
                    let span = i64::from(texture.height.saturating_sub(1))
                        * i64::from(direct.row_bytes)
                        + i64::from(texture.width) * desc_bpp.unwrap_or(0) as i64
                        - 1;
                    texture.source.is_some()
                        || !texture.crops.is_empty()
                        || !texture.overlay_bytes.is_empty()
                        || !texture.injections.is_empty()
                        || texture.depth.is_some()
                        || texture.zero_base
                        || texture.self_live
                        || texture.resident.is_some()
                        || texture.cube
                        || texture.layers != 1
                        || direct.count == 0
                        || usize::from(direct.count) > MAX_DIRECT_CONVERT_SOURCES
                        || direct.row_bytes == 0
                        || desc_bpp.is_none()
                        || span > i64::from(i32::MAX)
                        || direct.sources[..usize::from(
                            direct.count.min(MAX_DIRECT_CONVERT_SOURCES as u8),
                        )]
                            .iter()
                            .any(|source| source.is_none())
                        || direct.sources[usize::from(
                            direct.count.min(MAX_DIRECT_CONVERT_SOURCES as u8),
                        )..]
                            .iter()
                            .any(|source| source.is_some())
                        || direct.sources().any(|source| {
                            let guest_bpp = guest_bytes_per_pixel(source.key.format);
                            guest_bpp.is_none_or(|guest_bpp| {
                                source.key.width == 0
                                    || source.key.height == 0
                                    || !encode_supported(
                                        source.key.kind(),
                                        source.key.format,
                                    )
                                    || u64::from(source.key.pitch_px()) * guest_bpp as u64
                                        > u64::from(u32::MAX)
                                    || u64::from(source.key.width) * guest_bpp as u64
                                        > u64::from(u32::MAX)
                            }) || i64::from(source.byte_offset) + span
                                > i64::from(i32::MAX)
                        })
                        || (direct.aligned
                            && (direct.count != 1
                                || direct.sources().next().is_none_or(|source| {
                                    let guest_bpp =
                                        guest_bytes_per_pixel(source.key.format);
                                    desc_bpp != guest_bpp
                                        || source.byte_offset < 0
                                        || guest_bpp.is_none_or(|guest_bpp| {
                                            i64::from(source.byte_offset)
                                                % guest_bpp as i64
                                                != 0
                                                || !u64::from(direct.row_bytes)
                                                    .is_multiple_of(guest_bpp as u64)
                                        })
                                        || i64::from(source.byte_offset) + span
                                            >= source.key.bytes() as i64
                                })))
                        || (direct.row_aligned
                            && !desc_bpp.is_some_and(|desc_bpp| {
                                direct_convert_row_aligned(
                                    direct.sources(),
                                    texture.width,
                                    direct.row_bytes,
                                    desc_bpp,
                                )
                            }))
                        || match texture.retained {
                            Some(RetainedSpelling::Convert { base_format, .. }) => {
                                base_format != direct.base_format
                            }
                            Some(RetainedSpelling::Routed(_)) => {
                                !matches!(direct.base_format, 0x0c | 0x14 | 0x16)
                            }
                            None => true,
                        }
                })
                // Every crop stands whole inside its
                // source's tight extent and the texture,
                // and together they cover the texture, or
                // the zero base under them does, so no
                // texel samples unwritten bytes.
                || texture.crops.iter().any(|crop| {
                    crop.key.format != 0
                        || crop.width == 0
                        || crop.height == 0
                        || crop
                            .src_x
                            .checked_add(crop.width)
                            .is_none_or(|end| end > crop.key.width)
                        || crop
                            .src_y
                            .checked_add(crop.height)
                            .is_none_or(|end| end > crop.key.height)
                        || crop
                            .dst_x
                            .checked_add(crop.width)
                            .is_none_or(|end| end > texture.raw_width())
                        || crop
                            .dst_y
                            .checked_add(crop.height)
                            .is_none_or(|end| end > texture.height)
                })
                || (!texture.crops.is_empty()
                    && texture.texels.is_empty()
                    && !texture.zero_base
                    && !serving_deduped
                    && !crops_cover(
                        texture.raw_width(),
                        texture.height,
                        &texture.crops,
                        row_cover_pricing,
                    ))
                // The injections stand over the crops'
                // reconstruction, the byte overlay, or
                // the zero base alone where no colour
                // surface meets the descriptor, within
                // the mixed plan's caps, each segment
                // inside the descriptor's tight rows and
                // its plane's sample spelling whole.
                || (!texture.injections.is_empty()
                    && ((texture.crops.is_empty()
                        && texture.overlay_bytes.is_empty()
                        && !texture.zero_base)
                        || texture.source.is_some()
                        || texture.depth.is_some()
                        || texture.retained.is_none()
                        || texture
                            .injections
                            .iter()
                            .map(|injection| {
                                injection
                                    .segments
                                    .iter()
                                    .map(|&(_, _, len)| len)
                                    .sum::<usize>()
                            })
                            .sum::<usize>()
                            > MIXED_PLANE_MAX_BYTES
                        || texture
                            .injections
                            .iter()
                            .map(|injection| injection.segments.len())
                            .sum::<usize>()
                            > MIXED_PLANE_MAX_SEGMENTS
                        || texture.injections.iter().any(|injection| {
                            injection.key.addr == 0
                                || !matches!(injection.key.samples, 1 | 2 | 4)
                                || injection.writer_width == 0
                                || injection.sample_bytes
                                    != if injection.stencil {
                                        1
                                    } else {
                                        match injection.guest_format {
                                            0x0002_2000 => 0,
                                            0x0244_4000 => 2,
                                            0x0004_4000
                                            | 0x000C_C000
                                            | 0x0006_6000
                                            | 0x000E_E000
                                            | 0x0126_6000 => 4,
                                            _ => usize::MAX,
                                        }
                                    }
                                || injection.segments.is_empty()
                                || injection.segments.iter().any(|&(dst, src, len)| {
                                    len == 0
                                        || dst.checked_add(len).is_none_or(|end| {
                                            end as u64
                                                > u64::from(texture.raw_width())
                                                    * u64::from(texture.height)
                                                    * 4
                                        })
                                        || src.checked_add(len).is_none()
                                })
                        })))
            {
                return Err(PlanRefusal::GuestShape(format!("plan.texture;unit={};extent={}x{};levels={};layers={};cube={};generate={};texels={};wanted={:?};copies={};source={:?};crops={};overlay={};retained={:?};depth={};injections={};self_live={};zero_base={};dummy={};resident={};serving_stage={};upload_spelled={};self_live_spelled={};resident_spelled={};serving_spelled={}", texture.unit, texture.width, texture.height, texture.levels, texture.layers, texture.cube, texture.generate_mips, texture.texels.len(), wanted, texture.upload_copies.len(), texture.source, texture.crops.len(), texture.overlay_bytes.len(), texture.retained, texture.depth.is_some(), texture.injections.len(), texture.self_live, texture.zero_base, texture.dummy, texture.resident.is_some(), texture.serving_stage, upload_spelled, self_live_spelled, resident_spelled, serving_spelled)));
            }
        }
    }
    Ok(())
}

/// One judged fetch as Vulkan spells it: the conversion
/// the guest format means, at its component count and
/// width. `None` outside the spellings the vertex plan
/// can name, so a plan carrying one refuses whole.
pub(super) fn vertex_format(format: FetchFormat) -> Option<vk::Format> {
    use vk::Format as F;
    Some(
        match (format.kind, format.component_bytes, format.components) {
            (FetchKind::ScaledUnsigned, 1, 1) => F::R8_USCALED,
            (FetchKind::ScaledUnsigned, 1, 2) => F::R8G8_USCALED,
            (FetchKind::ScaledUnsigned, 1, 3) => F::R8G8B8_USCALED,
            (FetchKind::ScaledUnsigned, 1, 4) => F::R8G8B8A8_USCALED,
            (FetchKind::ScaledUnsigned, 2, 1) => F::R16_USCALED,
            (FetchKind::ScaledUnsigned, 2, 2) => F::R16G16_USCALED,
            (FetchKind::ScaledUnsigned, 2, 3) => F::R16G16B16_USCALED,
            (FetchKind::ScaledUnsigned, 2, 4) => F::R16G16B16A16_USCALED,
            (FetchKind::ScaledSigned, 1, 1) => F::R8_SSCALED,
            (FetchKind::ScaledSigned, 1, 2) => F::R8G8_SSCALED,
            (FetchKind::ScaledSigned, 1, 3) => F::R8G8B8_SSCALED,
            (FetchKind::ScaledSigned, 1, 4) => F::R8G8B8A8_SSCALED,
            (FetchKind::ScaledSigned, 2, 1) => F::R16_SSCALED,
            (FetchKind::ScaledSigned, 2, 2) => F::R16G16_SSCALED,
            (FetchKind::ScaledSigned, 2, 3) => F::R16G16B16_SSCALED,
            (FetchKind::ScaledSigned, 2, 4) => F::R16G16B16A16_SSCALED,
            (FetchKind::Unorm, 1, 1) => F::R8_UNORM,
            (FetchKind::Unorm, 1, 2) => F::R8G8_UNORM,
            (FetchKind::Unorm, 1, 3) => F::R8G8B8_UNORM,
            (FetchKind::Unorm, 1, 4) => F::R8G8B8A8_UNORM,
            (FetchKind::Unorm, 2, 1) => F::R16_UNORM,
            (FetchKind::Unorm, 2, 2) => F::R16G16_UNORM,
            (FetchKind::Unorm, 2, 3) => F::R16G16B16_UNORM,
            (FetchKind::Unorm, 2, 4) => F::R16G16B16A16_UNORM,
            (FetchKind::Snorm, 1, 1) => F::R8_SNORM,
            (FetchKind::Snorm, 1, 2) => F::R8G8_SNORM,
            (FetchKind::Snorm, 1, 3) => F::R8G8B8_SNORM,
            (FetchKind::Snorm, 1, 4) => F::R8G8B8A8_SNORM,
            (FetchKind::Snorm, 2, 1) => F::R16_SNORM,
            (FetchKind::Snorm, 2, 2) => F::R16G16_SNORM,
            (FetchKind::Snorm, 2, 3) => F::R16G16B16_SNORM,
            (FetchKind::Snorm, 2, 4) => F::R16G16B16A16_SNORM,
            (FetchKind::Float16, 2, 1) => F::R16_SFLOAT,
            (FetchKind::Float16, 2, 2) => F::R16G16_SFLOAT,
            (FetchKind::Float16, 2, 3) => F::R16G16B16_SFLOAT,
            (FetchKind::Float16, 2, 4) => F::R16G16B16A16_SFLOAT,
            (FetchKind::Float32, 4, 1) => F::R32_SFLOAT,
            (FetchKind::Float32, 4, 2) => F::R32G32_SFLOAT,
            (FetchKind::Float32, 4, 3) => F::R32G32B32_SFLOAT,
            (FetchKind::Float32, 4, 4) => F::R32G32B32A32_SFLOAT,
            (FetchKind::Uint, 1, 1) => F::R8_UINT,
            (FetchKind::Uint, 1, 2) => F::R8G8_UINT,
            (FetchKind::Uint, 1, 3) => F::R8G8B8_UINT,
            (FetchKind::Uint, 1, 4) => F::R8G8B8A8_UINT,
            (FetchKind::Uint, 2, 1) => F::R16_UINT,
            (FetchKind::Uint, 2, 2) => F::R16G16_UINT,
            (FetchKind::Uint, 2, 3) => F::R16G16B16_UINT,
            (FetchKind::Uint, 2, 4) => F::R16G16B16A16_UINT,
            (FetchKind::Sint, 1, 1) => F::R8_SINT,
            (FetchKind::Sint, 1, 2) => F::R8G8_SINT,
            (FetchKind::Sint, 1, 3) => F::R8G8B8_SINT,
            (FetchKind::Sint, 1, 4) => F::R8G8B8A8_SINT,
            (FetchKind::Sint, 2, 1) => F::R16_SINT,
            (FetchKind::Sint, 2, 2) => F::R16G16_SINT,
            (FetchKind::Sint, 2, 3) => F::R16G16B16_SINT,
            (FetchKind::Sint, 2, 4) => F::R16G16B16A16_SINT,
            (FetchKind::RepackedFloat, 4, 4) => F::R32G32B32A32_SFLOAT,
            (FetchKind::RepackedUint, 4, 4) => F::R32G32B32A32_UINT,
            (FetchKind::RepackedSint, 4, 4) => F::R32G32B32A32_SINT,
            _ => return None,
        },
    )
}

/// One guest pass spelling, cached by the attachments it
/// names: sample count and depth format decide it whole,
/// because the operations are judged the same every scene
/// (colour cleared and resolved or stored, depth cleared
/// and discarded).
pub(super) struct GuestPass {
    pub(super) samples: u32,
    pub(super) depth_only: bool,
    pub(super) colour_kind: ColourKind,
    pub(super) depth_format: Option<DepthFormat>,
    pub(super) raw: bool,
    pub(super) load_colour: bool,
    pub(super) load_depth: bool,
    pub(super) store_depth: bool,
    pub(super) dest_input: bool,
    pub(super) segment_split: bool,
    pub(super) continuation: bool,
    pub(super) seeded: bool,
    pub(super) clear_zero: bool,
    pub(super) store_colour: bool,
    pub(super) layouts: GuestPassLayouts,
    pub(super) pass: vk::RenderPass,
}

/// The layouts one guest pass transitions its
/// attachments between whole: the resting layout a
/// load stands in, undefined where a clear discards,
/// and the reader layout a retained picture rests in
/// after the pass, so the pass itself spells every
/// attachment transition and no explicit barrier
/// stands either side of it.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct GuestPassLayouts {
    pub(super) colour_initial: vk::ImageLayout,
    pub(super) colour_final: vk::ImageLayout,
    pub(super) resolve_final: vk::ImageLayout,
    pub(super) depth_initial: vk::ImageLayout,
    pub(super) depth_final: vk::ImageLayout,
}

fn load_op(op: LoadOp) -> vk::AttachmentLoadOp {
    match op {
        LoadOp::Load => vk::AttachmentLoadOp::LOAD,
        LoadOp::Clear => vk::AttachmentLoadOp::CLEAR,
        LoadOp::DontCare => vk::AttachmentLoadOp::DONT_CARE,
    }
}

/// One judged layout as Vulkan spells it.
pub(super) fn judged_layout(layout: Layout) -> vk::ImageLayout {
    match layout {
        Layout::ColourAttachmentOptimal => vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        Layout::ShaderReadOnlyOptimal => vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        Layout::General => vk::ImageLayout::GENERAL,
    }
}

/// Judged stages as Vulkan spells them.
pub(super) fn judged_stages(stages: Stages) -> vk::PipelineStageFlags {
    let mut flags = vk::PipelineStageFlags::empty();
    if stages.0 & Stages::FRAGMENT_SHADER.0 != 0 {
        flags |= vk::PipelineStageFlags::FRAGMENT_SHADER;
    }
    if stages.0 & Stages::COLOUR_ATTACHMENT_OUTPUT.0 != 0 {
        flags |= vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT;
    }
    flags
}

/// Judged accesses as Vulkan spells them.
pub(super) fn judged_accesses(accesses: Accesses) -> vk::AccessFlags {
    let mut flags = vk::AccessFlags::empty();
    if accesses.0 & Accesses::COLOUR_ATTACHMENT_READ.0 != 0 {
        flags |= vk::AccessFlags::COLOR_ATTACHMENT_READ;
    }
    if accesses.0 & Accesses::COLOUR_ATTACHMENT_WRITE.0 != 0 {
        flags |= vk::AccessFlags::COLOR_ATTACHMENT_WRITE;
    }
    if accesses.0 & Accesses::INPUT_ATTACHMENT_READ.0 != 0 {
        flags |= vk::AccessFlags::INPUT_ATTACHMENT_READ;
    }
    flags
}

/// The external dependencies one guest pass stands,
/// whole from the attachments it carries: the entry
/// orders every earlier use of those attachments - a
/// retained surface's last reader in any shader stage,
/// a pooled transient's last scene, the prerender
/// copies and conversions - before the load, clear and
/// seed draw, and the exit makes the stored picture
/// available to the readers its final layouts name.
/// The layout transitions ride them, so no explicit
/// barrier stands around the pass.
///
/// The attachment side names the attachment stages
/// alone - colour output, and the fragment tests
/// where depth stands - never fragment shading: a
/// fragment writes no attachment, the blend and depth
/// units do, and a destination reader's input read
/// stands ordered by its own by-region barrier under
/// the self-dependency, after the colour writes it
/// consumes. Naming fragment shading either side
/// would stall every draw's shading behind the
/// entry's earlier work and gate every resting reader
/// on the last fragment, for no access either orders.
/// An attachment that does not stand names no stage
/// or access either: a depthless pass orders no
/// fragment test, a depth-only pass no colour output.
///
/// The exit destination stands from the stored
/// attachments' final layouts alone, never from the
/// attachments standing: a discarded attachment has
/// no reader past the pass, whatever layout it names,
/// and a stored one rests for exactly the use its
/// layout spells - shader-read for the sampled and
/// present readers in any shader stage, transfer
/// source for the readback copy, the colour
/// attachment layout for a split segment's copy and
/// continuation load at colour output, depth
/// read-only for the fragment tests and the sampled
/// readers alike, and the depth attachment layout
/// for the hand-off copy and continuation the
/// fragment tests order. Where every attachment
/// discards, no reader stands at all: the exit gates
/// the bottom of the pipe and names no access, so
/// nothing past the pass waits on contents nobody
/// keeps. A stored layout no spelling here names
/// keeps every reader stage and access, rather than
/// guessing a narrower rest.
pub(super) fn guest_dependencies(
    colour: bool,
    depth: bool,
    attachments: &[vk::AttachmentDescription],
) -> [vk::SubpassDependency; 2] {
    use vk::{AccessFlags as Access, PipelineStageFlags as Stage};
    let colour_stages = if colour {
        Stage::COLOR_ATTACHMENT_OUTPUT
    } else {
        Stage::empty()
    };
    let depth_stages = if depth {
        Stage::EARLY_FRAGMENT_TESTS | Stage::LATE_FRAGMENT_TESTS
    } else {
        Stage::empty()
    };
    let attach_stages = colour_stages | depth_stages;
    let colour_access = if colour {
        Access::COLOR_ATTACHMENT_READ | Access::COLOR_ATTACHMENT_WRITE
    } else {
        Access::empty()
    };
    let depth_access = if depth {
        Access::DEPTH_STENCIL_ATTACHMENT_READ | Access::DEPTH_STENCIL_ATTACHMENT_WRITE
    } else {
        Access::empty()
    };
    let attach_access = colour_access | depth_access;
    let input_access = if colour {
        Access::INPUT_ATTACHMENT_READ
    } else {
        Access::empty()
    };
    // The exit destination from the stored
    // attachments' final layouts alone.
    let mut exit_stages = Stage::empty();
    let mut exit_access = Access::empty();
    for attachment in attachments {
        if attachment.store_op != vk::AttachmentStoreOp::STORE
            && attachment.stencil_store_op != vk::AttachmentStoreOp::STORE
        {
            continue;
        }
        let (stages, access) = match attachment.final_layout {
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL => (
                Stage::VERTEX_SHADER | Stage::FRAGMENT_SHADER | Stage::COMPUTE_SHADER,
                Access::SHADER_READ,
            ),
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL => {
                (Stage::TRANSFER, Access::TRANSFER_READ)
            }
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL => (
                Stage::COLOR_ATTACHMENT_OUTPUT,
                Access::COLOR_ATTACHMENT_READ | Access::COLOR_ATTACHMENT_WRITE,
            ),
            vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL => (
                Stage::EARLY_FRAGMENT_TESTS
                    | Stage::LATE_FRAGMENT_TESTS
                    | Stage::VERTEX_SHADER
                    | Stage::FRAGMENT_SHADER
                    | Stage::COMPUTE_SHADER,
                Access::DEPTH_STENCIL_ATTACHMENT_READ | Access::SHADER_READ,
            ),
            vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL => (
                Stage::EARLY_FRAGMENT_TESTS | Stage::LATE_FRAGMENT_TESTS,
                Access::DEPTH_STENCIL_ATTACHMENT_READ
                    | Access::DEPTH_STENCIL_ATTACHMENT_WRITE,
            ),
            _ => (
                Stage::TRANSFER
                    | Stage::COMPUTE_SHADER
                    | Stage::VERTEX_SHADER
                    | Stage::FRAGMENT_SHADER
                    | attach_stages,
                Access::TRANSFER_READ
                    | Access::SHADER_READ
                    | colour_access
                    | depth_access
                    | input_access,
            ),
        };
        exit_stages |= stages;
        exit_access |= access;
    }
    if exit_stages.is_empty() {
        exit_stages = Stage::BOTTOM_OF_PIPE;
    }
    [
        vk::SubpassDependency::default()
            .src_subpass(vk::SUBPASS_EXTERNAL)
            .dst_subpass(0)
            .src_stage_mask(
                Stage::TRANSFER
                    | Stage::COMPUTE_SHADER
                    | Stage::VERTEX_SHADER
                    | Stage::FRAGMENT_SHADER
                    | attach_stages,
            )
            .dst_stage_mask(attach_stages)
            .src_access_mask(
                Access::TRANSFER_READ
                    | Access::TRANSFER_WRITE
                    | Access::SHADER_READ
                    | Access::SHADER_WRITE
                    | attach_access
                    | input_access,
            )
            .dst_access_mask(attach_access),
        vk::SubpassDependency::default()
            .src_subpass(0)
            .dst_subpass(vk::SUBPASS_EXTERNAL)
            .src_stage_mask(attach_stages)
            .dst_stage_mask(exit_stages)
            .src_access_mask(attach_access)
            .dst_access_mask(exit_access),
    ]
}

/// The dependency words one cached pass stands, entry
/// and exit whole: render passes are pipeline-compatible
/// only where their dependencies match, so a pipeline
/// cache key names these beside the attachment spelling
/// and never serves a pipeline created against a pass
/// resting for another reader.
pub(super) fn dependency_words(
    dependencies: &[vk::SubpassDependency],
) -> [u32; 8] {
    let mut words = [0u32; 8];
    for (at, dependency) in dependencies.iter().take(2).enumerate() {
        words[at * 4] = dependency.src_stage_mask.as_raw();
        words[at * 4 + 1] = dependency.dst_stage_mask.as_raw();
        words[at * 4 + 2] = dependency.src_access_mask.as_raw();
        words[at * 4 + 3] = dependency.dst_access_mask.as_raw();
    }
    words
}

fn store_op(op: StoreOp) -> vk::AttachmentStoreOp {
    match op {
        StoreOp::Store => vk::AttachmentStoreOp::STORE,
        StoreOp::DontCare => vk::AttachmentStoreOp::DONT_CARE,
    }
}

/// One sample-count flag word as the mask the `msaa`
/// judgement reads: one bit per count, bit `count`.
fn count_mask(flags: vk::SampleCountFlags) -> u32 {
    let mut mask = 0;
    for (flag, count) in [
        (vk::SampleCountFlags::TYPE_1, 1),
        (vk::SampleCountFlags::TYPE_2, 2),
        (vk::SampleCountFlags::TYPE_4, 4),
    ] {
        if flags.contains(flag) {
            mask |= 1 << count;
        }
    }
    mask
}

impl Recorder {
    /// Whether one depth format attaches at `samples` on
    /// this device: the attachment feature, and the count
    /// the image query carries where multisampled. The
    /// guest judgement chooses among the offered formats;
    /// this only reads the device.
    pub(crate) fn depth_format_offered(&self, format: DepthFormat, samples: u32) -> bool {
        let vk_format = vk::Format::from_raw(format.word() as i32);
        let features = self.format_features(vk_format);
        features.contains(vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT)
            && (samples == 1
                || self
                    .image_sample_counts(vk_format, vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)
                    .is_some_and(|mask| mask & (1 << samples) != 0))
    }

    /// The counts the colour format attaches at, as the
    /// mask `msaa::judge_framebuffer` reads, or `None`
    /// where the device cannot attach it at all.
    pub(crate) fn colour_sample_counts(&self, kind: ColourKind) -> Option<u32> {
        self.image_sample_counts(colour_format(kind), vk::ImageUsageFlags::COLOR_ATTACHMENT)
    }

    /// The framebuffer sample-count masks (colour, depth,
    /// stencil) the device limits name, in the same mask
    /// spelling.
    pub(crate) fn framebuffer_sample_counts(&self) -> (u32, u32, u32) {
        self.framebuffer_counts
    }

    /// Whether the colour format samples at `samples`:
    /// the sampled feature, and the count the image query
    /// carries where multisampled. The raw expansion
    /// loads samples through it.
    pub(crate) fn colour_sampled_at(&self, kind: ColourKind, samples: u32) -> bool {
        let features = self.format_features(colour_format(kind));
        features.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE)
            && (samples == 1
                || self
                    .image_sample_counts(colour_format(kind), vk::ImageUsageFlags::SAMPLED)
                    .is_some_and(|mask| mask & (1 << samples) != 0))
    }

    /// Whether the colour format blits both ways, as the
    /// proven scaled seed's upscale blit asks whole: a
    /// format that cannot blit keeps the final pass native
    /// rather than seeding it another way.
    pub(crate) fn colour_blits(&self, kind: ColourKind) -> bool {
        let features = self.format_features(colour_format(kind));
        features.contains(vk::FormatFeatureFlags::BLIT_SRC | vk::FormatFeatureFlags::BLIT_DST)
    }

    /// The device's input-attachment descriptor limits
    /// (per stage, per set), as the `input` gate reads
    /// them.
    pub(crate) fn input_attachment_limits(&self) -> (u32, u32) {
        self.input_attachment_limits
    }

    /// The device limits a guest-memory window block
    /// judges against, read once at opening.
    pub(crate) fn window_limits(&self) -> super::super::guest_window::WindowLimits {
        self.window_limits
    }

    /// The uniform range and offset alignments the
    /// opened device spells, read once at opening, as
    /// SA banks, window blocks and clip blocks judge
    /// and place against them whole.
    pub(crate) fn uniform_limits(&self) -> super::super::uniforms::UniformLimits {
        self.uniform_limits
    }

    /// The device's vertex-input limits, as the layout
    /// judgement reads them.
    pub(crate) fn vertex_limits(&self) -> super::super::vertex::VertexLimits {
        self.vertex_limits
    }

    /// The device's sampler descriptor limits (per-stage
    /// samplers, per-stage sampled images, set samplers,
    /// set sampled images).
    pub(crate) fn sampler_limits(&self) -> (u32, u32, u32, u32) {
        self.sampler_limits
    }

    /// One destination copy judged whole inside the
    /// stage sampled-image limit beside the sampler
    /// pairs, counted for the summary line.
    pub(crate) fn note_dest_sampled_checked(&self) {
        self.dest_sampled_checked
            .set(self.dest_sampled_checked.get() + 1);
    }

    /// Destination copies so judged, for the summary
    /// line.
    pub(crate) fn dest_sampled_checked(&self) -> u64 {
        self.dest_sampled_checked.get()
    }

    /// Physical-device format queries asked whole.
    pub(crate) fn device_format_queries(&self) -> u64 {
        self.device_format_queries.get()
    }

    fn note_format_query(&self) {
        self.device_format_queries
            .set(self.device_format_queries.get() + 1);
    }

    /// Whether the colour format carries input-attachment
    /// usage beside exactly the uses the attachment
    /// image of this shape is created with, asked whole
    /// at the pass's sample count: a format that cannot
    /// carry them together keeps the reader off the
    /// in-place path however well it carries each alone,
    /// and a use the image never carries never denies
    /// it. `input` judges the set per shape.
    pub(crate) fn dest_input_format_offered(
        &self,
        kind: ColourKind,
        samples: u32,
        raw_grid: bool,
    ) -> bool {
        let usage = vk_colour_usage(ColourUsage::required_for_input(samples, raw_grid));
        self.image_sample_flags(colour_format(kind), usage)
            .is_some_and(|flags| flags.contains(vk::SampleCountFlags::from_raw(samples)))
    }

    /// Whether the colour format samples and transfers
    /// both ways, as a destination copy would need; the
    /// destination verdict refuses by name where it
    /// cannot, before this slice's copy boundary.
    pub(crate) fn colour_samples_and_transfers(&self, kind: ColourKind) -> bool {
        let features = self.format_features(colour_format(kind));
        features.contains(
            vk::FormatFeatureFlags::SAMPLED_IMAGE
                | vk::FormatFeatureFlags::TRANSFER_SRC
                | vk::FormatFeatureFlags::TRANSFER_DST,
        )
    }

    /// Whether the colour format serves the destination
    /// copy at `samples` whole: the attachment the copy
    /// reads carries colour-attachment and transfer-source
    /// use at that count, and the sampled image it lands
    /// in carries sampled and transfer-destination use at
    /// that count, so a multisampled reader reads its own
    /// sample and a single-sample reader the texel.
    pub(crate) fn dest_copy_offered(&self, kind: ColourKind, samples: u32) -> bool {
        let offered = |usage: vk::ImageUsageFlags| {
            self.image_sample_counts(colour_format(kind), usage)
                .is_some_and(|mask| mask & (1 << samples) != 0)
        };
        offered(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC)
            && offered(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST)
    }

    /// Whether one depth format transfers both ways at
    /// `samples`, as a hand-off copy between retained and
    /// transient images needs.
    pub(crate) fn depth_transfer_offered(&self, format: DepthFormat, samples: u32) -> bool {
        let vk_format = vk::Format::from_raw(format.word() as i32);
        let features = self.format_features(vk_format);
        features
            .contains(vk::FormatFeatureFlags::TRANSFER_SRC | vk::FormatFeatureFlags::TRANSFER_DST)
            && (samples == 1
                || self
                    .image_sample_counts(
                        vk_format,
                        vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST,
                    )
                    .is_some_and(|mask| mask & (1 << samples) != 0))
    }

    pub(super) fn image_sample_counts(
        &self,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
    ) -> Option<u32> {
        self.image_sample_flags(format, usage).map(count_mask)
    }

    /// One format's optimal-tiling features on the
    /// opened device, asked once whole: the answer
    /// stands fixed for the device's life, so scene
    /// and draw judgements replay it instead of
    /// asking the driver a scene and a draw.
    fn format_features(&self, format: vk::Format) -> vk::FormatFeatureFlags {
        if let Some(features) = self.format_features.borrow().get(&format.as_raw()) {
            return vk::FormatFeatureFlags::from_raw(*features);
        }
        self.note_format_query();
        let features = unsafe {
            self.instance
                .get_physical_device_format_properties(self.physical, format)
        }
        .optimal_tiling_features;
        self.format_features
            .borrow_mut()
            .insert(format.as_raw(), features.as_raw());
        features
    }

    /// One format-and-usage pair's sample counts on
    /// the opened device, asked once whole beside
    /// the features above, a refusal included: no
    /// later scene or draw re-asks a pair the driver
    /// already answered.
    fn image_sample_flags(
        &self,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
    ) -> Option<vk::SampleCountFlags> {
        let key = (format.as_raw(), usage.as_raw());
        if let Some(flags) = self.image_sample_flags.borrow().get(&key) {
            return flags.map(vk::SampleCountFlags::from_raw);
        }
        self.note_format_query();
        let flags = unsafe {
            self.instance.get_physical_device_image_format_properties(
                self.physical,
                format,
                vk::ImageType::TYPE_2D,
                vk::ImageTiling::OPTIMAL,
                usage,
                vk::ImageCreateFlags::empty(),
            )
        }
        .ok()
        .map(|properties| properties.sample_counts.as_raw());
        self.image_sample_flags.borrow_mut().insert(key, flags);
        flags.map(vk::SampleCountFlags::from_raw)
    }

    /// The guest pass for one plan shape, created once
    /// and cached by every operation it spells: colour
    /// loads or clears and resolves in-pass where the
    /// stored picture is the resolve, a raw grid keeps
    /// its samples for the expansion instead, and depth
    /// loads only where a retained surface seeded it and
    /// stores only where a retained store follows.
    /// The dependency words of one cached pass by its
    /// handle, guest or auxiliary: the pipeline caches
    /// key on them whole, as compatibility spells.
    pub(super) fn pass_dependency_words(&self, pass: vk::RenderPass) -> [u32; 8] {
        if let Some(held) = self.guest_passes.iter().find(|held| held.pass == pass) {
            let mut attachments = Vec::new();
            if !held.depth_only {
                attachments.push(
                    vk::AttachmentDescription::default()
                        .store_op(if held.store_colour {
                            vk::AttachmentStoreOp::STORE
                        } else {
                            vk::AttachmentStoreOp::DONT_CARE
                        })
                        .final_layout(held.layouts.colour_final),
                );
            }
            if held.depth_format.is_some() {
                attachments.push(
                    vk::AttachmentDescription::default()
                        .store_op(if held.store_depth {
                            vk::AttachmentStoreOp::STORE
                        } else {
                            vk::AttachmentStoreOp::DONT_CARE
                        })
                        .stencil_store_op(if held.store_depth {
                            vk::AttachmentStoreOp::STORE
                        } else {
                            vk::AttachmentStoreOp::DONT_CARE
                        })
                        .final_layout(held.layouts.depth_final),
                );
            }
            if held.samples > 1 && !held.raw && !held.depth_only {
                attachments.push(
                    vk::AttachmentDescription::default()
                        .store_op(vk::AttachmentStoreOp::STORE)
                        .final_layout(held.layouts.resolve_final),
                );
            }
            return dependency_words(&guest_dependencies(
                !held.depth_only,
                held.depth_format.is_some(),
                &attachments,
            ));
        }
        if let Some(held) = self
            .guest_surfaces
            .aux_passes
            .iter()
            .find(|held| held.pass == pass)
        {
            return dependency_words(&super::guest_surface_aux::aux_dependencies(
                held.final_layout,
            ));
        }
        if let Some(held) = self
            .guest_surfaces
            .depth_aux_passes
            .iter()
            .find(|held| held.pass == pass)
        {
            return dependency_words(&super::guest_surface_aux::aux_dependencies(
                held.final_layout,
            ));
        }
        [0; 8]
    }

    pub(super) fn guest_pass(
        &mut self,
        plan: &GuestScenePlan,
        continuation: bool,
        readback: bool,
        layouts: GuestPassLayouts,
        adopted_pending: bool,
        seed_base_clear: bool,
    ) -> Result<vk::RenderPass, RecorderError> {
        let depth_format = plan.depth.map(|depth| depth.format);
        // A continuation segment loads colour and depth
        // exactly where the segment before the copy left
        // them, and every segment of a copy-split scene
        // stores both whole, so the copy and the resume
        // read what the draws before them wrote; the
        // resolve still overwrites its picture each
        // segment and the last segment's stands.
        let load_colour = plan.load_colour || continuation;
        // A seeded first segment loads nothing: its
        // first draw paints every sample from the
        // retained picture, so the attachment starts
        // undefined in tile memory and no stored
        // samples cross to system memory and back. An
        // adopted pending attachment loads its samples
        // whole instead, with no seed draw standing,
        // and a seed crop standing over a transparent
        // zero base clears to that zero whole, its
        // crops painting only where they cover.
        let clear_zero = !continuation && seed_base_clear;
        let seeded =
            !continuation && plan.seeds_in_pass() && !adopted_pending && !clear_zero;
        let load_depth = (continuation && depth_format.is_some())
            || plan.depth.is_some_and(|depth| depth.load_served);
        let store_depth = (plan.segment_split() && depth_format.is_some())
            || plan.depth.is_some_and(|depth| depth.store.is_some());
        // Colour stores only where a reader touches
        // the stored picture whole: a retained surface,
        // a readback copy, a split copy, the raw
        // expansion or the scaled resolve. A transient
        // picture nobody reads discards in tile memory.
        let store_colour =
            plan.retain_colour || readback || plan.segment_split() || plan.raw || plan.scale > 1;
        if let Some(held) = self.guest_passes.iter().find(|held| {
            held.samples == plan.samples
                && held.depth_only == plan.depth_only
                && held.colour_kind == plan.colour_kind
                && held.depth_format == depth_format
                && held.raw == plan.raw
                && held.load_colour == load_colour
                && held.load_depth == load_depth
                && held.store_depth == store_depth
                && held.dest_input == plan.dest_input
                && held.segment_split == plan.segment_split()
                && held.continuation == continuation
                && held.seeded == seeded
                && held.clear_zero == clear_zero
                && held.store_colour == store_colour
                && held.layouts == layouts
        }) {
            return Ok(held.pass);
        }
        let mut colour = colour_attachments(
            plan.samples,
            load_colour,
            store_colour,
            plan.raw || plan.segment_split(),
            plan.depth_only,
            depth_format.is_none(),
        );
        if seeded && let Some(colour) = &mut colour {
            colour.colour.load = LoadOp::DontCare;
            colour.colour.initial_attachment_layout = false;
        }
        if clear_zero && let Some(colour) = &mut colour {
            colour.colour.load = LoadOp::Clear;
            colour.colour.initial_attachment_layout = false;
        }
        let depth_ops = depth_attachment(&DepthAttachmentFacts {
            depth_only: plan.depth_only,
            depthless: depth_format.is_none(),
            load_depth,
            store_depth,
            preserve: false,
        });
        let samples = vk::SampleCountFlags::from_raw(sample_flag_word(plan.samples));
        let mut attachments = Vec::new();
        if let Some(colour) = &colour {
            attachments.push(
                vk::AttachmentDescription::default()
                    .format(colour_format(plan.colour_kind))
                    .samples(samples)
                    .load_op(load_op(colour.colour.load))
                    .store_op(store_op(colour.colour.store))
                    .stencil_load_op(load_op(colour.colour.stencil_load))
                    .stencil_store_op(store_op(colour.colour.stencil_store))
                    .initial_layout(layouts.colour_initial)
                    .final_layout(layouts.colour_final),
            );
        }
        if let (Some(format), Some(ops)) = (depth_format, depth_ops) {
            attachments.push(
                vk::AttachmentDescription::default()
                    .format(vk::Format::from_raw(format.word() as i32))
                    .samples(samples)
                    .load_op(load_op(ops.load))
                    .store_op(store_op(ops.store))
                    .stencil_load_op(load_op(ops.stencil_load))
                    .stencil_store_op(store_op(ops.stencil_store))
                    .initial_layout(layouts.depth_initial)
                    .final_layout(layouts.depth_final),
            );
        }
        let resolve = if plan.raw {
            None
        } else {
            colour.and_then(|colour| colour.resolve)
        };
        if let Some(resolve) = resolve {
            debug_assert_eq!(resolve.index as usize, attachments.len());
            attachments.push(
                vk::AttachmentDescription::default()
                    .format(colour_format(plan.colour_kind))
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .load_op(load_op(resolve.ops.load))
                    .store_op(store_op(resolve.ops.store))
                    .stencil_load_op(load_op(resolve.ops.stencil_load))
                    .stencil_store_op(store_op(resolve.ops.stencil_store))
                    .initial_layout(vk::ImageLayout::UNDEFINED)
                    .final_layout(layouts.resolve_final),
            );
        }
        // The destination spelling whole from `input`:
        // both references in the general layout where a
        // reader stands in place, the colour reference
        // alone otherwise. The attachment's initial and
        // final layouts stay colour-attachment optimal
        // either way, so the prerender transition and
        // the readback barrier spell the same edges.
        let spelling = PassSpelling::judge(plan.dest_input);
        let layout = judged_layout;
        let colour_ref = [vk::AttachmentReference {
            attachment: spelling.colour.attachment,
            layout: layout(spelling.colour.layout),
        }];
        let input_ref = spelling.input.map(|input| {
            [vk::AttachmentReference {
                attachment: input.attachment,
                layout: layout(input.layout),
            }]
        });
        let depth_ref = vk::AttachmentReference {
            attachment: u32::from(!plan.depth_only),
            layout: vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        };
        let resolve_ref = [vk::AttachmentReference {
            attachment: attachments.len() as u32 - 1,
            layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        }];
        let mut subpass =
            vk::SubpassDescription::default().pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS);
        if !plan.depth_only {
            subpass = subpass.color_attachments(&colour_ref);
        }
        if depth_format.is_some() {
            subpass = subpass.depth_stencil_attachment(&depth_ref);
        }
        if resolve.is_some() {
            subpass = subpass.resolve_attachments(&resolve_ref);
        }
        if let Some(input_ref) = &input_ref {
            subpass = subpass.input_attachments(input_ref);
        }
        let stages = judged_stages;
        let accesses = judged_accesses;
        // The external dependencies whole from the
        // attachments standing, beside the destination
        // reader's self-dependency where it stands.
        let mut dependencies: Vec<vk::SubpassDependency> =
            guest_dependencies(!plan.depth_only, depth_format.is_some(), &attachments).into();
        dependencies.extend(spelling.self_dependency.map(|dependency| {
            vk::SubpassDependency::default()
                .src_subpass(dependency.src_subpass)
                .dst_subpass(dependency.dst_subpass)
                .src_stage_mask(stages(dependency.src_stages))
                .dst_stage_mask(stages(dependency.dst_stages))
                .src_access_mask(accesses(dependency.src_accesses))
                .dst_access_mask(accesses(dependency.dst_accesses))
                .dependency_flags(if dependency.by_region {
                    vk::DependencyFlags::BY_REGION
                } else {
                    vk::DependencyFlags::empty()
                })
        }));
        let pass = unsafe {
            self.device.create_render_pass(
                &vk::RenderPassCreateInfo::default()
                    .attachments(&attachments)
                    .subpasses(&[subpass])
                    .dependencies(&dependencies),
                None,
            )
        }?;
        self.guest_passes.push(GuestPass {
            samples: plan.samples,
            depth_only: plan.depth_only,
            colour_kind: plan.colour_kind,
            depth_format,
            raw: plan.raw,
            load_colour,
            load_depth,
            store_depth,
            dest_input: plan.dest_input,
            segment_split: plan.segment_split(),
            continuation,
            seeded,
            clear_zero,
            store_colour,
            layouts,
            pass,
        });
        Ok(pass)
    }

    /// One guest image of exactly this shape: a pooled
    /// image where one stands, created whole where
    /// none does. A pooled image's contents and layout
    /// are whatever its last scene left, so every
    /// caller spells its start whole - a load, a seed,
    /// a clear or an undefined transition - exactly as
    /// it does for a created image.
    pub(super) fn guest_image(
        &mut self,
        format: vk::Format,
        width: u32,
        height: u32,
        samples: u32,
        usage: vk::ImageUsageFlags,
        aspect: vk::ImageAspectFlags,
        mutable: bool,
    ) -> Result<GuestImage, RecorderError> {
        let shape = ImageShape {
            format,
            width,
            height,
            samples,
            usage,
            aspect,
            mutable,
        };
        self.judge_image_use(
            format,
            width,
            height,
            1,
            1,
            samples,
            usage,
            if mutable {
                vk::ImageCreateFlags::MUTABLE_FORMAT
            } else {
                vk::ImageCreateFlags::empty()
            },
        )?;
        if let Some(at) = self
            .guest_surfaces
            .pool
            .iter()
            .position(|held| held.shape == shape)
        {
            self.guest_surfaces.pool_reused += 1;
            return Ok(self.guest_surfaces.pool.swap_remove(at));
        }
        self.guest_surfaces.pool_created += 1;
        let transient = usage.contains(vk::ImageUsageFlags::TRANSIENT_ATTACHMENT);
        if transient {
            self.guest_surfaces.pool_transient += 1;
        }
        let image = unsafe {
            self.device.create_image(
                &vk::ImageCreateInfo::default()
                    .flags(if mutable {
                        vk::ImageCreateFlags::MUTABLE_FORMAT
                    } else {
                        vk::ImageCreateFlags::empty()
                    })
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(format)
                    .extent(vk::Extent3D {
                        width,
                        height,
                        depth: 1,
                    })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::from_raw(sample_flag_word(samples)))
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(usage)
                    .initial_layout(vk::ImageLayout::UNDEFINED),
                None,
            )
        }?;
        let requirements = unsafe { self.device.get_image_memory_requirements(image) };
        let memory = match if transient {
            self.allocate_preferring(
                requirements,
                vk::MemoryPropertyFlags::LAZILY_ALLOCATED,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            )
        } else {
            self.allocate(requirements, vk::MemoryPropertyFlags::DEVICE_LOCAL)
        } {
            Ok(memory) => memory,
            Err(why) => {
                unsafe { self.device.destroy_image(image, None) };
                return Err(why);
            }
        };
        let bound =
            unsafe { self.device.bind_image_memory(image, memory, 0) }.and_then(|()| unsafe {
                self.device.create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(image)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .format(format)
                        .subresource_range(vk::ImageSubresourceRange {
                            aspect_mask: aspect,
                            base_mip_level: 0,
                            level_count: 1,
                            base_array_layer: 0,
                            layer_count: 1,
                        }),
                    None,
                )
            });
        let built = bound.and_then(|view| {
            if !mutable || format != vk::Format::R8G8B8A8_SRGB {
                return Ok((view, None));
            }
            unsafe {
                self.device.create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(image)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .format(super::FORMAT)
                        .subresource_range(vk::ImageSubresourceRange {
                            aspect_mask: aspect,
                            base_mip_level: 0,
                            level_count: 1,
                            base_array_layer: 0,
                            layer_count: 1,
                        }),
                    None,
                )
            }
            .map(|present_view| (view, Some(present_view)))
            .inspect_err(|_| unsafe {
                self.device.destroy_image_view(view, None);
            })
        });
        match built {
            Ok((view, present_view)) => Ok(GuestImage {
                image,
                memory,
                view,
                present_view,
                shape,
            }),
            Err(why) => {
                unsafe {
                    self.device.destroy_image(image, None);
                    self.free_allocation(memory);
                }
                Err(why.into())
            }
        }
    }

    pub(super) fn destroy_guest_image(&self, image: GuestImage) {
        unsafe {
            if let Some(view) = image.present_view {
                self.device.destroy_image_view(view, None);
            }
            self.device.destroy_image_view(image.view, None);
            self.device.destroy_image(image.image, None);
            self.free_allocation(image.memory);
        }
    }
}


#[cfg(test)]
mod tests {
    use super::guest_dependencies;
    use ash::vk;
    use vk::{AccessFlags as Access, ImageLayout as Layout, PipelineStageFlags as Stage};

    fn attachment(store: bool, final_layout: Layout) -> vk::AttachmentDescription {
        vk::AttachmentDescription::default()
            .store_op(if store {
                vk::AttachmentStoreOp::STORE
            } else {
                vk::AttachmentStoreOp::DONT_CARE
            })
            .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
            .final_layout(final_layout)
    }

    #[test]
    fn guest_exit_dependency_follows_stored_final_layouts_alone() {
        // The exit destination whole from the stored
        // attachments' final layouts: a discarded
        // attachment names no reader however its final
        // layout spells, and a stored one names only
        // the stages and access its resting layout's
        // readers use.
        let shader_stages =
            Stage::VERTEX_SHADER | Stage::FRAGMENT_SHADER | Stage::COMPUTE_SHADER;
        let depth_stages = Stage::EARLY_FRAGMENT_TESTS | Stage::LATE_FRAGMENT_TESTS;
        let cases: &[(&str, bool, bool, &[vk::AttachmentDescription], Stage, Access)] = &[
            (
                "retained colour rests shader-read, depth discarded",
                true,
                true,
                &[
                    attachment(true, Layout::SHADER_READ_ONLY_OPTIMAL),
                    attachment(false, Layout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
                ],
                shader_stages,
                Access::SHADER_READ,
            ),
            (
                "readback resolve rests transfer-source, samples discarded",
                true,
                false,
                &[
                    attachment(false, Layout::COLOR_ATTACHMENT_OPTIMAL),
                    attachment(true, Layout::TRANSFER_SRC_OPTIMAL),
                ],
                Stage::TRANSFER,
                Access::TRANSFER_READ,
            ),
            (
                "split segment stores colour and depth in attachment layouts",
                true,
                true,
                &[
                    attachment(true, Layout::COLOR_ATTACHMENT_OPTIMAL),
                    attachment(true, Layout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
                    attachment(true, Layout::COLOR_ATTACHMENT_OPTIMAL),
                ],
                Stage::COLOR_ATTACHMENT_OUTPUT | depth_stages,
                Access::COLOR_ATTACHMENT_READ
                    | Access::COLOR_ATTACHMENT_WRITE
                    | Access::DEPTH_STENCIL_ATTACHMENT_READ
                    | Access::DEPTH_STENCIL_ATTACHMENT_WRITE,
            ),
            (
                "adopted depth rests read-only, colour discarded",
                true,
                true,
                &[
                    attachment(false, Layout::COLOR_ATTACHMENT_OPTIMAL),
                    attachment(true, Layout::DEPTH_STENCIL_READ_ONLY_OPTIMAL),
                ],
                depth_stages | shader_stages,
                Access::DEPTH_STENCIL_ATTACHMENT_READ | Access::SHADER_READ,
            ),
            (
                "depth hand-off stores in attachment layout alone",
                false,
                true,
                &[attachment(true, Layout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)],
                depth_stages,
                Access::DEPTH_STENCIL_ATTACHMENT_READ
                    | Access::DEPTH_STENCIL_ATTACHMENT_WRITE,
            ),
            (
                "retained colour and depth rest in their reader layouts",
                true,
                true,
                &[
                    attachment(true, Layout::SHADER_READ_ONLY_OPTIMAL),
                    attachment(true, Layout::DEPTH_STENCIL_READ_ONLY_OPTIMAL),
                ],
                depth_stages | shader_stages,
                Access::DEPTH_STENCIL_ATTACHMENT_READ | Access::SHADER_READ,
            ),
            (
                "every attachment discarded",
                true,
                true,
                &[
                    attachment(false, Layout::SHADER_READ_ONLY_OPTIMAL),
                    attachment(false, Layout::DEPTH_STENCIL_READ_ONLY_OPTIMAL),
                    attachment(false, Layout::TRANSFER_SRC_OPTIMAL),
                ],
                Stage::BOTTOM_OF_PIPE,
                Access::empty(),
            ),
        ];
        for (name, colour, depth, attachments, stages, access) in cases {
            let [_, exit] = guest_dependencies(*colour, *depth, attachments);
            assert_eq!(exit.dst_stage_mask, *stages, "{name}: stages");
            assert_eq!(exit.dst_access_mask, *access, "{name}: access");
        }
        // A stencil plane stored alone still rests for
        // its readers, where the depth store discards.
        let stencil = vk::AttachmentDescription::default()
            .store_op(vk::AttachmentStoreOp::DONT_CARE)
            .stencil_store_op(vk::AttachmentStoreOp::STORE)
            .final_layout(Layout::DEPTH_STENCIL_READ_ONLY_OPTIMAL);
        let [_, exit] = guest_dependencies(false, true, &[stencil]);
        assert_eq!(exit.dst_stage_mask, depth_stages | shader_stages);
        assert_eq!(
            exit.dst_access_mask,
            Access::DEPTH_STENCIL_ATTACHMENT_READ | Access::SHADER_READ
        );
    }

    #[test]
    fn guest_dependencies_name_attachment_stages_alone() {
        // Colour and depth standing: the entry orders
        // prior work before the attachment stages
        // alone, and the exit orders the attachment
        // stages before the stored picture's readers.
        // Fragment shading neither waits the entry nor
        // writes an attachment, and a destination
        // reader's own by-region barrier orders its
        // input read.
        let attachments = [
            attachment(true, Layout::SHADER_READ_ONLY_OPTIMAL),
            attachment(true, Layout::DEPTH_STENCIL_READ_ONLY_OPTIMAL),
        ];
        let [entry, exit] = guest_dependencies(true, true, &attachments);
        let attach = Stage::COLOR_ATTACHMENT_OUTPUT
            | Stage::EARLY_FRAGMENT_TESTS
            | Stage::LATE_FRAGMENT_TESTS;
        assert_eq!(entry.dst_stage_mask, attach);
        assert_eq!(exit.src_stage_mask, attach);
        assert!(entry.src_stage_mask.contains(Stage::COMPUTE_SHADER));
        assert!(
            !entry
                .dst_access_mask
                .contains(vk::AccessFlags::SHADER_READ)
        );
        assert!(
            !entry
                .dst_access_mask
                .contains(vk::AccessFlags::INPUT_ATTACHMENT_READ)
        );
        assert!(
            !exit
                .dst_access_mask
                .contains(vk::AccessFlags::INPUT_ATTACHMENT_READ)
        );
    }

    #[test]
    fn guest_dependencies_follow_the_attachments_standing() {
        // Depthless: no fragment-test stage or depth
        // access stands for an attachment that is not
        // there.
        let colour = [attachment(true, Layout::SHADER_READ_ONLY_OPTIMAL)];
        let [entry, exit] = guest_dependencies(true, false, &colour);
        assert_eq!(entry.dst_stage_mask, Stage::COLOR_ATTACHMENT_OUTPUT);
        assert_eq!(exit.src_stage_mask, Stage::COLOR_ATTACHMENT_OUTPUT);
        assert!(
            !entry
                .src_stage_mask
                .contains(Stage::EARLY_FRAGMENT_TESTS)
        );
        assert!(!exit.dst_stage_mask.contains(Stage::LATE_FRAGMENT_TESTS));
        assert!(
            !entry
                .src_access_mask
                .contains(Access::DEPTH_STENCIL_ATTACHMENT_WRITE)
        );
        // Depth alone: no colour stage or access
        // stands either.
        let depth = [attachment(true, Layout::DEPTH_STENCIL_READ_ONLY_OPTIMAL)];
        let [entry, exit] = guest_dependencies(false, true, &depth);
        let depth_stages = Stage::EARLY_FRAGMENT_TESTS | Stage::LATE_FRAGMENT_TESTS;
        assert_eq!(entry.dst_stage_mask, depth_stages);
        assert_eq!(exit.src_stage_mask, depth_stages);
        assert!(
            !entry
                .src_stage_mask
                .contains(Stage::COLOR_ATTACHMENT_OUTPUT)
        );
        assert!(
            !exit
                .dst_stage_mask
                .contains(Stage::COLOR_ATTACHMENT_OUTPUT)
        );
        assert!(
            !entry
                .src_access_mask
                .contains(Access::COLOR_ATTACHMENT_WRITE)
        );
        assert!(!exit.dst_access_mask.contains(Access::INPUT_ATTACHMENT_READ));
    }
}
