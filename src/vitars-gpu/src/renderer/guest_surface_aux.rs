//! Seed, expansion and conversion passes for retained
//! guest surfaces, written from zero for the refounded
//! renderer: the fullscreen contract that seeds a
//! multisampled colour attachment from its retained
//! stored image as the main pass's first draw (each
//! sample its own stored texel where the grid is raw,
//! so the samples never store and reload between a
//! seed pass and the draws), the expansion that
//! writes a raw grid back per sample, the conversion that decodes a
//! reconstructed texture's packed lanes as its
//! descriptor declares, and the compute patch that
//! injects a plane's guest bytes over a mixed
//! descriptor's reconstructed rows and paints a
//! retained colour surface's guest bytes over a seed
//! picture's tight rows where texel crops cannot
//! spell the overlay whole. Split from
//! `guest_surface` by responsibility: this file owns
//! the auxiliary pass and pipeline spellings, cached by
//! kind and sample count; `guest_surface` owns the
//! retained images they read and write. The shaders
//! are the `msaa` and `texture` judgements' own
//! spellings, translated through the recorder's SPIR-V
//! path.

use ash::vk;

use super::super::msaa::{
    MultisampleSpelling, contract_spelling, contract_wgsl, crop_wgsl, expand_spelling,
    expand_wgsl, resolve_msaa_wgsl, resolve_wgsl, sample_flag_word,
};
use super::super::state::{ColourKind, DepthFormat};
use super::super::texture::{
    DepthSpelling, colour_patch_wgsl, depth_convert_wgsl, direct_convert_wgsl, plane_patch_wgsl,
    retained_convert_wgsl, scratch_convert_wgsl, seed_direct_wgsl,
};
use super::{Recorder, RecorderError, colour_format};

/// Which auxiliary pass one spelling stands. A
/// conversion stands by its descriptor's base format
/// and normalised selector, the spelling the texture
/// judgement named.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum AuxKind {
    Seed {
        colour: ColourKind,
        alpha_fix: bool,
        /// The internal-resolution scale the seed upscales
        /// by in exact nearest blocks; 1 beside the
        /// multisample seed it generalises.
        scale: u32,
    },
    /// One overlay seed crop painted into the guest
    /// pass's own attachment samples, over the base
    /// the pass loads or clears whole.
    SeedCrop {
        colour: ColourKind,
    },
    /// The byte or decode seed painted into the guest
    /// pass's own attachment samples direct from the
    /// scratch rows its groups painted, decoding the
    /// target's descriptor spelling whole: the plain
    /// word, a packed or float spelling, or the raw
    /// word pair where no descriptor stands.
    SeedDirect {
        colour: ColourKind,
        alpha_fix: bool,
        base_format: u32,
        selector: u32,
    },
    Expand {
        colour: ColourKind,
    },
    Resolve {
        colour: ColourKind,
    },
    /// A resolve averaging the multisample attachment
    /// itself, where its stored grid never stood.
    ResolveMsaa {
        colour: ColourKind,
    },
    Convert {
        base_format: u32,
        selector: u32,
        /// The decode writes float lanes whole (a wide
        /// sample, a float seed) rather than the byte
        /// reduction a byte attachment or sample takes.
        float_output: bool,
        /// The destination view's format word whole:
        /// the pass attaches exactly it, so a two-lane
        /// float destination respelled to half lanes
        /// for linear filtering stands its own pass
        /// and pipeline beside the exact wide spelling.
        dest_format: u32,
        /// The reconstructed rows stand in the patch
        /// scratch and the decode reads them there
        /// whole, no raw image or copy back between
        /// the patch and the decode.
        from_scratch: bool,
    },
    /// A conversion reading the retained surfaces
    /// direct: the descriptor spelling and texel
    /// width, each source's guest format, kind and
    /// texel width in record order, whether one
    /// source stands aligned whole, and the byte
    /// offsets pushed at record.
    DirectConvert {
        base_format: u32,
        selector: u32,
        float_output: bool,
        /// The destination view's format word, as the
        /// plain conversion names it whole.
        dest_format: u32,
        sources: [(u32, ColourKind, u32); 4],
        count: u8,
        desc_bpp: u32,
        aligned: bool,
        row_aligned: bool,
    },
    /// A retained plane converted exact: its spelling,
    /// the source sample count and stored-grid
    /// expansion, and the converted format word the
    /// pass attaches.
    DepthConvert {
        spelling: DepthSpelling,
        samples: u32,
        expand: bool,
        format_word: u32,
    },
}

/// Which auxiliary family one recorded draw counts
/// under in the summary, so a phone log splits the
/// finish wait's auxiliary share by kind: the seed
/// inside the main pass, the separate expansion,
/// resolve and conversion passes, the compute patch,
/// and the depth readback's plane expansions and
/// plain copies. The conversion and resolve families
/// split further by the site that stood them - a
/// direct conversion reading its surface, a seed
/// decode, and the scaled, readback and present
/// resolves - beside the family totals, so a log
/// names which materialisation still stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum AuxCount {
    Seed,
    Expand,
    Resolve,
    Convert,
    DepthConvert,
    Patch,
    DepthReadback,
    Split,
    ConvertDirect,
    SeedDecode,
    SeedCrop,
    SeedDirect,
    ResolveScaled,
    ResolveReadback,
    ResolvePresent,
    PatchPlane,
    PatchColour,
    /// A conversion whose destination stands the
    /// half-lane two-channel float spelling, counted
    /// beside its family so a phone log proves the
    /// respelled destination pass ran.
    ConvertRg16,
}

impl AuxCount {
    pub(super) const COUNT: usize = 18;

    fn index(self) -> usize {
        match self {
            AuxCount::Seed => 0,
            AuxCount::Expand => 1,
            AuxCount::Resolve => 2,
            AuxCount::Convert => 3,
            AuxCount::DepthConvert => 4,
            AuxCount::Patch => 5,
            AuxCount::DepthReadback => 6,
            AuxCount::Split => 7,
            AuxCount::ConvertDirect => 8,
            AuxCount::SeedDecode => 9,
            AuxCount::ResolveScaled => 10,
            AuxCount::ResolveReadback => 11,
            AuxCount::ResolvePresent => 12,
            AuxCount::SeedCrop => 13,
            AuxCount::SeedDirect => 14,
            AuxCount::PatchPlane => 15,
            AuxCount::PatchColour => 16,
            AuxCount::ConvertRg16 => 17,
        }
    }

    fn of(kind: AuxKind) -> Self {
        match kind {
            AuxKind::Seed { .. } => AuxCount::Seed,
            AuxKind::SeedCrop { .. } => AuxCount::SeedCrop,
            AuxKind::SeedDirect { .. } => AuxCount::SeedDirect,
            AuxKind::Expand { .. } => AuxCount::Expand,
            AuxKind::Resolve { .. } | AuxKind::ResolveMsaa { .. } => AuxCount::Resolve,
            AuxKind::Convert { .. } => AuxCount::Convert,
            AuxKind::DirectConvert { .. } => AuxCount::ConvertDirect,
            AuxKind::DepthConvert { .. } => AuxCount::DepthConvert,
        }
    }
}

/// One cached auxiliary render pass: a single colour
/// attachment written whole by a fullscreen triangle, so
/// it loads nothing and stores everything, leaving its
/// destination in the layout the next reader names.
pub(super) struct AuxPass {
    kind: AuxKind,
    samples: u32,
    pub(super) final_layout: vk::ImageLayout,
    pub(super) pass: vk::RenderPass,
}

/// The external dependencies one auxiliary pass stands:
/// its attachment writes wait for every earlier read or
/// write of the destination whole, the shader write
/// beside the shader read where a shader stage stands,
/// and the reader the final layout names - a shader
/// sample in any shader stage, the compute patch
/// included, or a transfer copy - waits for those
/// writes, so no explicit barrier stands between the
/// pass and that reader.
pub(super) fn aux_dependencies(final_layout: vk::ImageLayout) -> [vk::SubpassDependency; 2] {
    let (dst_stage, dst_access) = match final_layout {
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL => (
            vk::PipelineStageFlags::VERTEX_SHADER
                | vk::PipelineStageFlags::FRAGMENT_SHADER
                | vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::AccessFlags::SHADER_READ,
        ),
        vk::ImageLayout::TRANSFER_SRC_OPTIMAL => (
            vk::PipelineStageFlags::TRANSFER,
            vk::AccessFlags::TRANSFER_READ,
        ),
        _ => (
            vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
            vk::AccessFlags::COLOR_ATTACHMENT_READ | vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
        ),
    };
    [
        vk::SubpassDependency::default()
            .src_subpass(vk::SUBPASS_EXTERNAL)
            .dst_subpass(0)
            .src_stage_mask(
                vk::PipelineStageFlags::VERTEX_SHADER
                    | vk::PipelineStageFlags::FRAGMENT_SHADER
                    | vk::PipelineStageFlags::COMPUTE_SHADER
                    | vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                    | vk::PipelineStageFlags::TRANSFER,
            )
            .dst_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
            .src_access_mask(
                vk::AccessFlags::SHADER_READ
                    | vk::AccessFlags::SHADER_WRITE
                    | vk::AccessFlags::INPUT_ATTACHMENT_READ
                    | vk::AccessFlags::COLOR_ATTACHMENT_READ
                    | vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                    | vk::AccessFlags::TRANSFER_READ
                    | vk::AccessFlags::TRANSFER_WRITE,
            )
            .dst_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE),
        vk::SubpassDependency::default()
            .src_subpass(0)
            .dst_subpass(vk::SUBPASS_EXTERNAL)
            .src_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
            .dst_stage_mask(dst_stage)
            .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
            .dst_access_mask(dst_access),
    ]
}

/// The attachments one auxiliary pipeline stands
/// compatible with whole: the colour format and sample
/// count it paints, the depth format beside it where
/// one stands, and whether a resolve or an input
/// reference names the colour attachment. Load and
/// store operations and the layouts either side spell
/// no part of it, so passes differing in those alone
/// share the pipeline, as guest pipelines share by
/// their state whole.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct AuxPassSpelling {
    colour_format: u32,
    samples: u32,
    depth_format: u32,
    resolve: bool,
    input: bool,
}

impl AuxPassSpelling {
    /// One colour attachment alone, as every auxiliary
    /// pass of its own stands.
    pub(super) fn single(colour_format: vk::Format, samples: u32) -> Self {
        Self {
            colour_format: colour_format.as_raw() as u32,
            samples,
            depth_format: 0,
            resolve: false,
            input: false,
        }
    }

    /// The guest pass a seed draws inside: its colour
    /// at the plan's sample count, resolving in-pass
    /// where multisampled and not raw, depth beside it
    /// where the plan stands one, and the colour its
    /// own input where a reader stands in place.
    pub(super) fn guest(
        colour: ColourKind,
        samples: u32,
        raw: bool,
        depth_format: Option<DepthFormat>,
        dest_input: bool,
    ) -> Self {
        Self {
            colour_format: colour_format(colour).as_raw() as u32,
            samples,
            depth_format: depth_format.map_or(0, DepthFormat::word),
            resolve: samples > 1 && !raw,
            input: dest_input,
        }
    }
}

/// One cached auxiliary pipeline with its set layout: one
/// sampled image in the fragment stage, no vertex input,
/// dynamic viewport and scissor.
pub(super) struct AuxPipeline {
    kind: AuxKind,
    samples: u32,
    raw: bool,
    spelling: AuxPassSpelling,
    pass_dependencies: [u32; 8],
    pub(super) set_layout: vk::DescriptorSetLayout,
    pub(super) layout: vk::PipelineLayout,
    pub(super) pipeline: vk::Pipeline,
}

/// One rectangle of a stored grid, in texels: the
/// part a small reader names, and the part an
/// expansion has written into the grid standing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct AuxRect {
    pub(super) x: u32,
    pub(super) y: u32,
    pub(super) width: u32,
    pub(super) height: u32,
}

impl AuxRect {
    pub(super) fn new(x: u32, y: u32, width: u32, height: u32) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    fn right(self) -> u32 {
        self.x.saturating_add(self.width)
    }

    fn bottom(self) -> u32 {
        self.y.saturating_add(self.height)
    }

    pub(super) fn area(self) -> u64 {
        u64::from(self.width).saturating_mul(u64::from(self.height))
    }

    /// The rectangle inside a `width` by `height`
    /// grid whole; empty where it names no texel
    /// the grid holds.
    pub(super) fn clamped(self, width: u32, height: u32) -> Self {
        let x = self.x.min(width);
        let y = self.y.min(height);
        Self {
            x,
            y,
            width: self.right().min(width).saturating_sub(x),
            height: self.bottom().min(height).saturating_sub(y),
        }
    }

    pub(super) fn contains(self, other: Self) -> bool {
        other.width > 0
            && other.height > 0
            && self.x <= other.x
            && self.y <= other.y
            && other.right() <= self.right()
            && other.bottom() <= self.bottom()
    }

    /// The rectangle one byte overlay's segments
    /// read from a surface `width` texels wide at
    /// `bpp` guest bytes a texel, in tight rows:
    /// each segment's first and last byte name its
    /// rows, a segment crossing rows reads the
    /// whole width between them, and the bounding
    /// rectangle stands whole. `None` where no
    /// segment stands or so many stand that walking
    /// them costs more than the expansion saves,
    /// and the caller reads the grid whole instead.
    pub(super) fn from_byte_segments(
        width: u32,
        bpp: usize,
        segments: &[(usize, usize, usize)],
    ) -> Option<Self> {
        if width == 0 || bpp == 0 || segments.is_empty() || segments.len() > 8192 {
            return None;
        }
        let row = width as usize * bpp;
        let mut rect: Option<Self> = None;
        for &(_, src, len) in segments {
            if len == 0 {
                continue;
            }
            let last = src.saturating_add(len - 1);
            let (y0, y1) = (src / row, last / row);
            let segment = if y0 == y1 {
                let x0 = (src % row) / bpp;
                let x1 = (last % row) / bpp + 1;
                Self::new(
                    x0 as u32,
                    y0 as u32,
                    (x1 - x0) as u32,
                    1,
                )
            } else {
                Self::new(0, y0 as u32, width, (y1 - y0 + 1) as u32)
            };
            rect = Some(rect.map_or(segment, |held| held.bounding(segment)));
        }
        rect
    }

    /// The smallest rectangle holding both whole: a
    /// partial expansion writes it entire, so every
    /// texel it claims standing was written by that
    /// one draw and no gap between two readers is
    /// ever claimed from bounding alone.
    pub(super) fn bounding(self, other: Self) -> Self {
        let x = self.x.min(other.x);
        let y = self.y.min(other.y);
        Self {
            x,
            y,
            width: self.right().max(other.right()).saturating_sub(x),
            height: self.bottom().max(other.bottom()).saturating_sub(y),
        }
    }
}

/// One auxiliary draw prepared for a scene: its pass,
/// framebuffer, pipeline and descriptor set, and the
/// extent it rasterises at.
pub(super) struct AuxDraw {
    pub(super) count: AuxCount,
    /// A second family this draw counts under beside
    /// its own, where its destination spelling stands
    /// named apart in the summary.
    pub(super) count_also: Option<AuxCount>,
    pub(super) pass: vk::RenderPass,
    pub(super) framebuffer: vk::Framebuffer,
    pub(super) pipeline: vk::Pipeline,
    pub(super) layout: vk::PipelineLayout,
    pub(super) set: vk::DescriptorSet,
    pub(super) width: u32,
    pub(super) height: u32,
    /// The part of the destination this draw writes,
    /// where a small grid reader expands its
    /// rectangle alone; `None` where the whole extent
    /// stands. The viewport stays the whole extent
    /// either way, so the shader's position names the
    /// destination texel and the render area and
    /// scissor alone bound the work.
    pub(super) area: Option<AuxRect>,
    /// The words a draw pushes whole and how many of
    /// them stand: a direct conversion's descriptor
    /// pitch and source byte offsets, a seed crop's
    /// rectangle; `None` beside every other auxiliary
    /// draw.
    pub(super) push: Option<([u32; 17], u32)>,
}

/// One auxiliary framebuffer held past its chain's
/// fence by pass, destination view and extent whole:
/// a pooled destination image's view stands stable
/// across chains, so the framebuffer over it stands
/// beside it instead of creating and destroying
/// beside every conversion rebuild. It dies only
/// where its destination view dies or the pool cap
/// evicts it, never under recorded work.
pub(super) struct PooledAuxFramebuffer {
    pub(super) pass: vk::RenderPass,
    pub(super) dest_view: vk::ImageView,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) framebuffer: vk::Framebuffer,
}

/// Auxiliary framebuffers held whole: a chain's
/// conversions and depth conversions beside each
/// other, past which the oldest returns destroy.
const AUX_FRAMEBUFFER_POOL_CAP: usize = 32;

/// Which guest bytes one patch paints into the
/// scratch: a retained plane's, encoded as its guest
/// format and plane spell them, or a retained colour
/// surface's tight-row bytes whole.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PatchKind {
    Plane {
        guest_format: u32,
        stencil: bool,
        /// The retained image's sample count: a
        /// multisampled writer's grid loads per sample.
        samples: u32,
        /// Every destination word stands once in the
        /// entries, so the shader writes plain.
        unique_words: bool,
    },
    Colour { format: u32, kind: ColourKind },
}

/// One cached patch compute pipeline, by its kind.
pub(super) struct PatchPipeline {
    kind: PatchKind,
    pub(super) set_layout: vk::DescriptorSetLayout,
    pub(super) layout: vk::PipelineLayout,
    pub(super) pipeline: vk::Pipeline,
}

/// One patch prepared for a scene: its pipeline
/// and descriptor set, and the dispatch grid it
/// records - a thread an entry, a destination word
/// for a plane and a segment chunk for colour,
/// stood inside the device's workgroup count limits
/// whole at preparation. Entries past the device's
/// storage buffer range stand in further sets beside
/// the first, each naming its own entry chunk inside
/// that range whole; a patch inside it stands the
/// first set alone and allocates nothing beside it.
/// A patch carrying no entry stands the zero grid
/// and records no dispatch.
pub(super) struct PatchDraw {
    pub(super) kind: PatchKind,
    pub(super) layout: vk::PipelineLayout,
    pub(super) pipeline: vk::Pipeline,
    pub(super) set: vk::DescriptorSet,
    pub(super) groups: (u32, u32),
    pub(super) extra: Option<Box<[(vk::DescriptorSet, (u32, u32))]>>,
}

/// The entries one patch chunk carries whole inside
/// the device's storage buffer range `max_range`:
/// sixteen bytes an entry, the chunk's bytes stood
/// inside the range and its end stood on the storage
/// offset alignment `align` so the next chunk's
/// descriptor offset spells whole. `None` where the
/// range or the alignment spells no whole entry.
pub(super) fn patch_entry_chunk(max_range: u64, align: u64) -> Option<u32> {
    let align = align.max(16);
    let bytes = max_range / align * align;
    let entries = bytes / 16;
    (entries > 0).then(|| entries.min(u64::from(u32::MAX)) as u32)
}

/// The descriptor sets one patch of `entries` stands
/// on at the device's storage buffer range: one set
/// a chunk of [`patch_entry_chunk`] entries, the
/// first set standing alone where the entries fit
/// the range whole, and one set beside a patch
/// carrying no entry, as it stood before. `None`
/// where no chunk spells.
pub(super) fn patch_chunk_count(entries: u32, max_range: u64, align: u64) -> Option<u32> {
    let chunk = patch_entry_chunk(max_range, align)?;
    Some(entries.div_ceil(chunk).max(1))
}

/// The dispatch grid one patch of `entries` threads
/// records at sixty-four a workgroup, stood inside
/// the device's workgroup count limits `max_groups`
/// whole: one row while the groups fit the x limit,
/// further rows under it past that, the shader
/// recovering each entry from its row and the grid's
/// own width. `None` where no grid spells the patch
/// - a zero limit, or rows past the y limit however
/// wide x stands. No entry stands the zero grid.
pub(super) fn patch_dispatch_grid(entries: u32, max_groups: [u32; 2]) -> Option<(u32, u32)> {
    if entries == 0 {
        return Some((0, 0));
    }
    if max_groups[0] == 0 || max_groups[1] == 0 {
        return None;
    }
    let groups = entries.div_ceil(64);
    let x = groups.min(max_groups[0]);
    let y = groups.div_ceil(x);
    (y <= max_groups[1]).then_some((x, y))
}

/// The format one auxiliary pass attaches whole: seed,
/// expansion and resolve write their colour kind's own
/// spelling, and a conversion attaches its destination
/// view's format exact, never a spelling guessed from
/// the descriptor's base - the two-lane float
/// destination respelled to half lanes for linear
/// filtering is not the wide spelling its base names,
/// and a framebuffer over it refuses the guessed pass
/// on a strict driver. A depth conversion stands its
/// own pass in `depth_aux_pass`; its word names here
/// whole beside the rest.
fn aux_pass_format(kind: AuxKind) -> vk::Format {
    match kind {
        AuxKind::Seed { colour, .. }
        | AuxKind::SeedCrop { colour }
        | AuxKind::SeedDirect { colour, .. }
        | AuxKind::Expand { colour }
        | AuxKind::Resolve { colour }
        | AuxKind::ResolveMsaa { colour } => colour_format(colour),
        AuxKind::Convert { dest_format, .. }
        | AuxKind::DirectConvert { dest_format, .. } => {
            vk::Format::from_raw(dest_format as i32)
        }
        AuxKind::DepthConvert { format_word, .. } => vk::Format::from_raw(format_word as i32),
    }
}

impl Recorder {
    /// Count one recorded auxiliary draw under its
    /// family whole, and under the family total where
    /// the site split stands beside it.
    pub(super) fn note_aux(&self, count: AuxCount) {
        let mut counts = self.guest_aux_counts.get();
        counts[count.index()] += 1;
        match count {
            AuxCount::SeedCrop | AuxCount::SeedDirect => {
                counts[AuxCount::Seed.index()] += 1;
            }
            AuxCount::ConvertDirect | AuxCount::SeedDecode => {
                counts[AuxCount::Convert.index()] += 1;
            }
            AuxCount::ResolveScaled | AuxCount::ResolveReadback | AuxCount::ResolvePresent => {
                counts[AuxCount::Resolve.index()] += 1;
            }
            AuxCount::PatchPlane | AuxCount::PatchColour => {
                counts[AuxCount::Patch.index()] += 1;
            }
            _ => {}
        }
        self.guest_aux_counts.set(counts);
    }

    /// Auxiliary draws recorded by family, in
    /// `AuxCount` order, for the summary line.
    pub(crate) fn guest_aux_counts(&self) -> [u64; AuxCount::COUNT] {
        self.guest_aux_counts.get()
    }

    /// Auxiliary pipelines held whole, the depth plane
    /// expansions beside the colour families, for the
    /// summary line.
    pub(crate) fn aux_pipeline_count(&self) -> usize {
        self.guest_surfaces.aux_pipelines.len()
            + self.guest_surfaces.depth_aux_pipelines.len()
    }

    /// One auxiliary framebuffer over `dest_view` at
    /// this extent under `pass`: a pooled framebuffer
    /// where one stands for that view whole, created
    /// where none does, counted either way.
    pub(super) fn aux_framebuffer(
        &mut self,
        pass: vk::RenderPass,
        dest_view: vk::ImageView,
        width: u32,
        height: u32,
    ) -> Result<vk::Framebuffer, RecorderError> {
        if let Some(at) = self.guest_aux_framebuffers.iter().position(|held| {
            held.pass == pass
                && held.dest_view == dest_view
                && held.width == width
                && held.height == height
        }) {
            self.guest_aux_framebuffer_reused += 1;
            return Ok(self.guest_aux_framebuffers.swap_remove(at).framebuffer);
        }
        self.guest_aux_framebuffer_created += 1;
        Ok(unsafe {
            self.device.create_framebuffer(
                &vk::FramebufferCreateInfo::default()
                    .render_pass(pass)
                    .attachments(&[dest_view])
                    .width(width)
                    .height(height)
                    .layers(1),
                None,
            )
        }?)
    }

    /// Return one finished auxiliary framebuffer to
    /// the pool whole, where its destination view
    /// stands owned by a pooled or serving image and
    /// so outlives the chain; a framebuffer over a
    /// view dying with its texture destroys here, as
    /// one past the pool cap does. The caller proved
    /// nothing submitted names it.
    pub(super) fn return_aux_framebuffer(
        &mut self,
        pass: vk::RenderPass,
        dest_view: vk::ImageView,
        width: u32,
        height: u32,
        framebuffer: vk::Framebuffer,
        dest_stands: bool,
    ) {
        if !dest_stands || self.guest_aux_framebuffers.len() >= AUX_FRAMEBUFFER_POOL_CAP {
            unsafe { self.device.destroy_framebuffer(framebuffer, None) };
            return;
        }
        self.guest_aux_framebuffers.push(PooledAuxFramebuffer {
            pass,
            dest_view,
            width,
            height,
            framebuffer,
        });
    }

    /// Destroy every pooled framebuffer naming
    /// `dest_view`, where that view itself destroys:
    /// no pooled framebuffer outlives its attachment.
    pub(super) fn drop_aux_framebuffers(&mut self, dest_view: vk::ImageView) {
        let mut at = 0;
        while at < self.guest_aux_framebuffers.len() {
            if self.guest_aux_framebuffers[at].dest_view == dest_view {
                let held = self.guest_aux_framebuffers.swap_remove(at);
                unsafe { self.device.destroy_framebuffer(held.framebuffer, None) };
            } else {
                at += 1;
            }
        }
    }

    /// Pooled auxiliary framebuffers held and the
    /// created and reused counts, for the summary.
    pub(crate) fn guest_aux_framebuffer_summary(&self) -> (usize, u64, u64) {
        (
            self.guest_aux_framebuffers.len(),
            self.guest_aux_framebuffer_created,
            self.guest_aux_framebuffer_reused,
        )
    }

    pub(super) fn aux_pass(
        &mut self,
        kind: AuxKind,
        samples: u32,
        final_layout: vk::ImageLayout,
    ) -> Result<vk::RenderPass, RecorderError> {
        if let Some(held) = self.guest_surfaces.aux_passes.iter().find(|held| {
            held.kind == kind && held.samples == samples && held.final_layout == final_layout
        }) {
            return Ok(held.pass);
        }
        let format = aux_pass_format(kind);
        let colour_ref = [vk::AttachmentReference {
            attachment: 0,
            layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        }];
        let pass = unsafe {
            self.device.create_render_pass(
                &vk::RenderPassCreateInfo::default()
                    .attachments(&[vk::AttachmentDescription::default()
                        .format(format)
                        .samples(vk::SampleCountFlags::from_raw(sample_flag_word(samples)))
                        .load_op(vk::AttachmentLoadOp::DONT_CARE)
                        .store_op(vk::AttachmentStoreOp::STORE)
                        .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                        .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                        .initial_layout(vk::ImageLayout::UNDEFINED)
                        .final_layout(final_layout)])
                    .subpasses(&[vk::SubpassDescription::default()
                        .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
                        .color_attachments(&colour_ref)])
                    .dependencies(&aux_dependencies(final_layout)),
                None,
            )
        }?;
        self.guest_surfaces.aux_passes.push(AuxPass {
            kind,
            samples,
            final_layout,
            pass,
        });
        Ok(pass)
    }

    pub(super) fn aux_pipeline(
        &mut self,
        kind: AuxKind,
        samples: u32,
        raw: bool,
        pass: vk::RenderPass,
        spelling: AuxPassSpelling,
    ) -> Result<usize, RecorderError> {
        let pass_dependencies = self.pass_dependency_words(pass);
        if let Some(at) = self.guest_surfaces.aux_pipelines.iter().position(|held| {
            held.kind == kind
                && held.samples == samples
                && held.raw == raw
                && held.spelling == spelling
                && held.pass_dependencies == pass_dependencies
        }) {
            return Ok(at);
        }
        let wgsl = match kind {
            AuxKind::Seed {
                colour,
                alpha_fix,
                scale,
            } => contract_wgsl(samples, raw, colour, alpha_fix, scale),
            AuxKind::SeedCrop { .. } => crop_wgsl(samples, raw),
            AuxKind::SeedDirect {
                colour,
                alpha_fix,
                base_format,
                selector,
            } => seed_direct_wgsl(base_format, selector, colour, alpha_fix, samples, raw),
            AuxKind::Expand { .. } => expand_wgsl(samples),
            AuxKind::Resolve { .. } => resolve_wgsl(samples),
            AuxKind::ResolveMsaa { .. } => resolve_msaa_wgsl(samples),
            AuxKind::Convert {
                base_format,
                selector,
                float_output,
                from_scratch,
                ..
            } => {
                if from_scratch {
                    scratch_convert_wgsl(base_format, selector, float_output)
                } else {
                    retained_convert_wgsl(base_format, selector, float_output)
                }
            }
            AuxKind::DirectConvert {
                base_format,
                selector,
                float_output,
                sources,
                count,
                desc_bpp,
                aligned,
                row_aligned,
                ..
            } => direct_convert_wgsl(
                base_format,
                selector,
                float_output,
                &sources[..usize::from(count)],
                desc_bpp,
                aligned,
                row_aligned,
            ),
            AuxKind::DepthConvert {
                spelling,
                samples: source_samples,
                expand,
                ..
            } => depth_convert_wgsl(spelling, source_samples, expand),
        };
        let multisample = match kind {
            AuxKind::Seed { .. } | AuxKind::SeedCrop { .. } | AuxKind::SeedDirect { .. } => {
                contract_spelling(samples, raw)
            }
            AuxKind::Expand { .. }
            | AuxKind::Resolve { .. }
            | AuxKind::ResolveMsaa { .. }
            | AuxKind::Convert { .. }
            | AuxKind::DirectConvert { .. }
            | AuxKind::DepthConvert { .. } => expand_spelling(),
        };
        let bindings: &[u32] = match kind {
            AuxKind::DepthConvert { spelling, .. }
                if spelling.needs_depth() && spelling.needs_stencil() =>
            {
                &[0, 1]
            }
            AuxKind::DirectConvert { count: 2, .. } => &[0, 1],
            AuxKind::DirectConvert { count: 3, .. } => &[0, 1, 2],
            AuxKind::DirectConvert { count: 4, .. } => &[0, 1, 2, 3],
            _ => &[0],
        };
        let push = match kind {
            AuxKind::DirectConvert { count, .. } => (1 + 4 * u32::from(count)) * 4,
            AuxKind::SeedCrop { .. } => 24,
            AuxKind::SeedDirect { .. } => 4,
            AuxKind::Convert {
                from_scratch: true,
                ..
            } => 4,
            _ => 0,
        };
        let binding_type = match kind {
            AuxKind::SeedDirect { .. }
            | AuxKind::Convert {
                from_scratch: true,
                ..
            } => vk::DescriptorType::STORAGE_BUFFER,
            _ => vk::DescriptorType::SAMPLED_IMAGE,
        };
        let (set_layout, layout, pipeline) =
            self.build_aux_pipeline(&wgsl, multisample, pass, bindings, binding_type, push)?;
        self.guest_surfaces.aux_pipelines.push(AuxPipeline {
            kind,
            samples,
            raw,
            spelling,
            pass_dependencies,
            set_layout,
            layout,
            pipeline,
        });
        Ok(self.guest_surfaces.aux_pipelines.len() - 1)
    }

    /// Build one auxiliary fullscreen pipeline whole:
    /// descriptors of `binding_type` at `bindings` in
    /// the fragment stage - sampled images, or the
    /// seed scratch's storage buffer - no vertex
    /// input, dynamic viewport and scissor, the
    /// multisample spelling judged by the caller.
    /// Shared by the colour seed and expansion and
    /// the depth plane expansion and conversion,
    /// whose shaders declare their planes at their own
    /// bindings.
    pub(super) fn build_aux_pipeline(
        &self,
        wgsl: &str,
        spelling: MultisampleSpelling,
        pass: vk::RenderPass,
        bindings: &[u32],
        binding_type: vk::DescriptorType,
        push: u32,
    ) -> Result<(vk::DescriptorSetLayout, vk::PipelineLayout, vk::Pipeline), RecorderError> {
        let layout_bindings: Vec<vk::DescriptorSetLayoutBinding> = bindings
            .iter()
            .map(|binding| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(*binding)
                    .descriptor_type(binding_type)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT)
            })
            .collect();
        let set_layout = unsafe {
            self.device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&layout_bindings),
                None,
            )
        }?;
        let push_ranges = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::FRAGMENT)
            .offset(0)
            .size(push)];
        let layout = match unsafe {
            self.device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&[set_layout])
                    .push_constant_ranges(if push > 0 { &push_ranges } else { &[] }),
                None,
            )
        } {
            Ok(layout) => layout,
            Err(why) => {
                unsafe { self.device.destroy_descriptor_set_layout(set_layout, None) };
                return Err(why.into());
            }
        };
        let mut modules = Vec::new();
        let built = (|| -> Result<vk::Pipeline, RecorderError> {
            for (stage, entry) in [
                (naga::ShaderStage::Vertex, "vs"),
                (naga::ShaderStage::Fragment, "fs"),
            ] {
                let words = super::spirv(wgsl, stage, entry)?;
                modules.push(unsafe {
                    self.device.create_shader_module(
                        &vk::ShaderModuleCreateInfo::default().code(&words),
                        None,
                    )
                }?);
            }
            let stages = [
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::VERTEX)
                    .module(modules[0])
                    .name(c"vs"),
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::FRAGMENT)
                    .module(modules[1])
                    .name(c"fs"),
            ];
            let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
            let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
                .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
            let viewport_state = vk::PipelineViewportStateCreateInfo::default()
                .viewport_count(1)
                .scissor_count(1);
            let dynamic_state = vk::PipelineDynamicStateCreateInfo::default()
                .dynamic_states(&[vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR]);
            let rasterization = vk::PipelineRasterizationStateCreateInfo::default()
                .polygon_mode(vk::PolygonMode::FILL)
                .cull_mode(vk::CullModeFlags::NONE)
                .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
                .line_width(1.0);
            let multisample = vk::PipelineMultisampleStateCreateInfo::default()
                .rasterization_samples(vk::SampleCountFlags::from_raw(sample_flag_word(
                    spelling.samples,
                )))
                .sample_shading_enable(spelling.sample_shading)
                .min_sample_shading(spelling.min_sample_shading)
                .alpha_to_coverage_enable(spelling.alpha_to_coverage);
            let blend_attachments = [vk::PipelineColorBlendAttachmentState::default()
                .color_write_mask(vk::ColorComponentFlags::RGBA)];
            let colour_blend =
                vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_attachments);
            // A seed inside the guest pass stands a
            // depth attachment it must neither test nor
            // write: the state stands disabled whole,
            // beside every auxiliary pass carrying no
            // depth attachment at all, where it spells
            // nothing.
            let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default();
            let info = vk::GraphicsPipelineCreateInfo::default()
                .stages(&stages)
                .vertex_input_state(&vertex_input)
                .input_assembly_state(&input_assembly)
                .viewport_state(&viewport_state)
                .dynamic_state(&dynamic_state)
                .rasterization_state(&rasterization)
                .multisample_state(&multisample)
                .depth_stencil_state(&depth_stencil)
                .color_blend_state(&colour_blend)
                .layout(layout)
                .render_pass(pass);
            let created = unsafe {
                self.device
                    .create_graphics_pipelines(self.driver_pipeline_cache, &[info], None)
            };
            match created {
                Ok(pipelines) => Ok(pipelines[0]),
                Err((pipelines, why)) => {
                    for pipeline in pipelines {
                        if pipeline != vk::Pipeline::null() {
                            unsafe { self.device.destroy_pipeline(pipeline, None) };
                        }
                    }
                    Err(why.into())
                }
            }
        })();
        for module in modules {
            unsafe { self.device.destroy_shader_module(module, None) };
        }
        let pipeline = match built {
            Ok(pipeline) => pipeline,
            Err(why) => {
                unsafe {
                    self.device.destroy_pipeline_layout(layout, None);
                    self.device.destroy_descriptor_set_layout(set_layout, None);
                }
                return Err(why);
            }
        };
        self.note_pipeline_created();
        Ok((set_layout, layout, pipeline))
    }

    /// Prepare one auxiliary draw: the cached pass and
    /// pipeline for its kind, a framebuffer over the
    /// destination view, and a descriptor set naming
    /// the source view, allocated from the scene's pool.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare_aux(
        &mut self,
        pool: vk::DescriptorPool,
        kind: AuxKind,
        samples: u32,
        raw: bool,
        source_view: vk::ImageView,
        dest_view: vk::ImageView,
        width: u32,
        height: u32,
        final_layout: vk::ImageLayout,
    ) -> Result<AuxDraw, RecorderError> {
        self.prepare_aux_views(
            pool,
            kind,
            samples,
            raw,
            &[source_view],
            dest_view,
            width,
            height,
            final_layout,
        )
    }

    /// Prepare one auxiliary draw naming its source
    /// views at their bindings in order, as a direct
    /// conversion's sources stand.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare_aux_views(
        &mut self,
        pool: vk::DescriptorPool,
        kind: AuxKind,
        samples: u32,
        raw: bool,
        source_views: &[vk::ImageView],
        dest_view: vk::ImageView,
        width: u32,
        height: u32,
        final_layout: vk::ImageLayout,
    ) -> Result<AuxDraw, RecorderError> {
        self.judge_whole_viewport("aux", width, height)?;
        self.judge_framebuffer("aux", width, height, 1)?;
        let pass_samples = match kind {
            AuxKind::Seed { .. } | AuxKind::SeedCrop { .. } | AuxKind::SeedDirect { .. } => {
                samples
            }
            AuxKind::Expand { .. }
            | AuxKind::Resolve { .. }
            | AuxKind::ResolveMsaa { .. }
            | AuxKind::Convert { .. }
            | AuxKind::DirectConvert { .. }
            | AuxKind::DepthConvert { .. } => 1,
        };
        let pass = self.aux_pass(kind, pass_samples, final_layout)?;
        let spelling = AuxPassSpelling::single(aux_pass_format(kind), pass_samples);
        let at = self.aux_pipeline(kind, samples, raw, pass, spelling)?;
        let (set_layout, layout, pipeline) = {
            let held = &self.guest_surfaces.aux_pipelines[at];
            (held.set_layout, held.layout, held.pipeline)
        };
        let set = unsafe {
            self.device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(pool)
                    .set_layouts(&[set_layout]),
            )
        }?[0];
        let image_infos: [vk::DescriptorImageInfo; 4] = std::array::from_fn(|at| {
            vk::DescriptorImageInfo::default()
                .image_view(
                    source_views
                        .get(at)
                        .copied()
                        .unwrap_or(vk::ImageView::null()),
                )
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        });
        let writes: [vk::WriteDescriptorSet; 4] = std::array::from_fn(|at| {
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(at as u32)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .image_info(&image_infos[at..at + 1])
        });
        unsafe {
            self.device
                .update_descriptor_sets(&writes[..source_views.len()], &[]);
        }
        let framebuffer = self.aux_framebuffer(pass, dest_view, width, height)?;
        Ok(AuxDraw {
            count: AuxCount::of(kind),
            count_also: match kind {
                AuxKind::Convert { dest_format, .. }
                | AuxKind::DirectConvert { dest_format, .. }
                    if dest_format == vk::Format::R16G16_SFLOAT.as_raw() as u32 =>
                {
                    Some(AuxCount::ConvertRg16)
                }
                _ => None,
            },
            pass,
            framebuffer,
            pipeline,
            layout,
            set,
            width,
            height,
            area: None,
            push: None,
        })
    }

    /// Prepare one conversion decoding the patch
    /// scratch's reconstructed rows whole: the
    /// cached pass and pipeline for its kind, a
    /// framebuffer over the destination view, and a
    /// descriptor set naming the scratch buffer, its
    /// row's word width pushed whole. The patch
    /// preparation already judged the scratch inside
    /// the device's storage buffer range whole.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare_convert_scratch(
        &mut self,
        pool: vk::DescriptorPool,
        kind: AuxKind,
        scratch: vk::Buffer,
        scratch_bytes: u64,
        dest_view: vk::ImageView,
        width: u32,
        height: u32,
        word_width: u32,
    ) -> Result<AuxDraw, RecorderError> {
        self.judge_whole_viewport("aux.convert_scratch", width, height)?;
        self.judge_framebuffer("aux.convert_scratch", width, height, 1)?;
        let pass = self.aux_pass(kind, 1, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)?;
        let spelling = AuxPassSpelling::single(aux_pass_format(kind), 1);
        let at = self.aux_pipeline(kind, 1, false, pass, spelling)?;
        let (set_layout, layout, pipeline) = {
            let held = &self.guest_surfaces.aux_pipelines[at];
            (held.set_layout, held.layout, held.pipeline)
        };
        let set = unsafe {
            self.device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(pool)
                    .set_layouts(&[set_layout]),
            )
        }?[0];
        let buffer_info = [vk::DescriptorBufferInfo::default()
            .buffer(scratch)
            .offset(0)
            .range(scratch_bytes)];
        unsafe {
            self.device.update_descriptor_sets(
                &[vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&buffer_info)],
                &[],
            );
        }
        let framebuffer = self.aux_framebuffer(pass, dest_view, width, height)?;
        Ok(AuxDraw {
            count: AuxCount::of(kind),
            count_also: match kind {
                AuxKind::Convert { dest_format, .. }
                    if dest_format == vk::Format::R16G16_SFLOAT.as_raw() as u32 =>
                {
                    Some(AuxCount::ConvertRg16)
                }
                _ => None,
            },
            pass,
            framebuffer,
            pipeline,
            layout,
            set,
            width,
            height,
            area: None,
            push: Some(([word_width, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], 1)),
        })
    }

    /// Prepare the seed or one seed crop as the guest
    /// pass's first draws: the cached pipeline for
    /// that pass's attachments whole, depth and
    /// resolve included, and a descriptor set naming
    /// the retained picture or crop source. No
    /// framebuffer or pass of its own stands: the
    /// attachment it paints is the pass's own, in tile
    /// memory, over the rectangle a crop names.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare_seed(
        &mut self,
        pool: vk::DescriptorPool,
        kind: AuxKind,
        samples: u32,
        raw: bool,
        source_view: vk::ImageView,
        pass: vk::RenderPass,
        spelling: AuxPassSpelling,
        width: u32,
        height: u32,
        area: Option<AuxRect>,
        push: Option<([u32; 17], u32)>,
    ) -> Result<AuxDraw, RecorderError> {
        self.judge_whole_viewport("aux.seed", width, height)?;
        let at = self.aux_pipeline(kind, samples, raw, pass, spelling)?;
        let (set_layout, layout, pipeline) = {
            let held = &self.guest_surfaces.aux_pipelines[at];
            (held.set_layout, held.layout, held.pipeline)
        };
        let set = unsafe {
            self.device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(pool)
                    .set_layouts(&[set_layout]),
            )
        }?[0];
        let image_info = [vk::DescriptorImageInfo::default()
            .image_view(source_view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
        unsafe {
            self.device.update_descriptor_sets(
                &[vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .image_info(&image_info)],
                &[],
            );
        }
        Ok(AuxDraw {
            count: AuxCount::of(kind),
            count_also: None,
            pass,
            framebuffer: vk::Framebuffer::null(),
            pipeline,
            layout,
            set,
            width,
            height,
            area,
            push,
        })
    }

    /// Prepare the direct seed as the guest pass's
    /// first draw: the cached pipeline for that pass's
    /// attachments whole, depth and resolve
    /// included, and a descriptor set naming the
    /// scratch rows its byte groups painted, the row's
    /// word width pushed whole. No framebuffer or pass
    /// of its own stands: the attachment it paints is
    /// the pass's own, in tile memory.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare_seed_direct(
        &mut self,
        pool: vk::DescriptorPool,
        kind: AuxKind,
        samples: u32,
        raw: bool,
        scratch: vk::Buffer,
        scratch_bytes: u64,
        pass: vk::RenderPass,
        spelling: AuxPassSpelling,
        width: u32,
        height: u32,
        word_width: u32,
    ) -> Result<AuxDraw, RecorderError> {
        self.judge_whole_viewport("aux.seed_direct", width, height)?;
        let at = self.aux_pipeline(kind, samples, raw, pass, spelling)?;
        let (set_layout, layout, pipeline) = {
            let held = &self.guest_surfaces.aux_pipelines[at];
            (held.set_layout, held.layout, held.pipeline)
        };
        let set = unsafe {
            self.device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(pool)
                    .set_layouts(&[set_layout]),
            )
        }?[0];
        let buffer_info = [vk::DescriptorBufferInfo::default()
            .buffer(scratch)
            .offset(0)
            .range(scratch_bytes)];
        unsafe {
            self.device.update_descriptor_sets(
                &[vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&buffer_info)],
                &[],
            );
        }
        Ok(AuxDraw {
            count: AuxCount::SeedDirect,
            count_also: None,
            pass,
            framebuffer: vk::Framebuffer::null(),
            pipeline,
            layout,
            set,
            width,
            height,
            area: None,
            push: Some(([word_width, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], 1)),
        })
    }

    /// Prepare one retained-plane conversion: the
    /// cached pass at the converted format and pipeline
    /// for its spelling, a framebuffer over the
    /// destination view, and a descriptor set naming
    /// the plane's aspect views at their bindings.
    pub(super) fn prepare_depth_convert(
        &mut self,
        pool: vk::DescriptorPool,
        kind: AuxKind,
        sources: &[(u32, vk::ImageView)],
        dest_view: vk::ImageView,
        width: u32,
        height: u32,
    ) -> Result<AuxDraw, RecorderError> {
        self.judge_whole_viewport("aux.depth_convert", width, height)?;
        self.judge_framebuffer("aux.depth_convert", width, height, 1)?;
        let AuxKind::DepthConvert { format_word, .. } = kind else {
            return Err(RecorderError::Refused(super::PlanRefusal::GuestShape(format!("aux.depth_convert_kind;kind={kind:?}"))));
        };
        let pass = self.depth_aux_pass(format_word, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)?;
        let spelling =
            AuxPassSpelling::single(vk::Format::from_raw(format_word as i32), 1);
        let at = self.aux_pipeline(kind, 1, false, pass, spelling)?;
        let (set_layout, layout, pipeline) = {
            let held = &self.guest_surfaces.aux_pipelines[at];
            (held.set_layout, held.layout, held.pipeline)
        };
        let set = unsafe {
            self.device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(pool)
                    .set_layouts(&[set_layout]),
            )
        }?[0];
        for &(binding, view) in sources {
            let image_info = [vk::DescriptorImageInfo::default()
                .image_view(view)
                .image_layout(vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL)];
            unsafe {
                self.device.update_descriptor_sets(
                    &[vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(binding)
                        .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                        .image_info(&image_info)],
                    &[],
                );
            }
        }
        let framebuffer = self.aux_framebuffer(pass, dest_view, width, height)?;
        Ok(AuxDraw {
            count: AuxCount::DepthConvert,
            count_also: None,
            pass,
            framebuffer,
            pipeline,
            layout,
            set,
            width,
            height,
            area: None,
            push: None,
        })
    }

    /// Record the seed or one seed crop inside the
    /// open guest pass, before every guest draw: one
    /// fullscreen triangle painting each sample from
    /// the retained picture, or its rectangle alone
    /// from the crop source over the base standing,
    /// depth neither tested nor written by its
    /// pipeline spelling. The viewport stands whole
    /// either way, so the shader's position names the
    /// attachment texel and the scissor alone bounds
    /// a crop's work.
    pub(super) fn record_seed_in_pass(&self, command: vk::CommandBuffer, draw: &AuxDraw) {
        self.note_aux(draw.count);
        let area = draw
            .area
            .unwrap_or(AuxRect::new(0, 0, draw.width, draw.height));
        unsafe {
            self.device.cmd_set_viewport(
                command,
                0,
                &[vk::Viewport {
                    x: 0.0,
                    y: 0.0,
                    width: draw.width as f32,
                    height: draw.height as f32,
                    min_depth: 0.0,
                    max_depth: 1.0,
                }],
            );
            self.device.cmd_set_scissor(
                command,
                0,
                &[vk::Rect2D {
                    offset: vk::Offset2D {
                        x: area.x as i32,
                        y: area.y as i32,
                    },
                    extent: vk::Extent2D {
                        width: area.width,
                        height: area.height,
                    },
                }],
            );
            self.device
                .cmd_bind_pipeline(command, vk::PipelineBindPoint::GRAPHICS, draw.pipeline);
            self.device.cmd_bind_descriptor_sets(
                command,
                vk::PipelineBindPoint::GRAPHICS,
                draw.layout,
                0,
                &[draw.set],
                &[],
            );
            self.record_aux_push(command, draw);
            self.device.cmd_draw(command, 3, 1, 0, 0);
        }
    }

    /// Push one auxiliary draw's words whole, where it
    /// names any.
    fn record_aux_push(&self, command: vk::CommandBuffer, draw: &AuxDraw) {
        if let Some((words, count)) = draw.push {
            let mut bytes = [0u8; 68];
            for (at, word) in words.iter().enumerate() {
                bytes[at * 4..at * 4 + 4].copy_from_slice(&word.to_le_bytes());
            }
            unsafe {
                self.device.cmd_push_constants(
                    command,
                    draw.layout,
                    vk::ShaderStageFlags::FRAGMENT,
                    0,
                    &bytes[..count as usize * 4],
                );
            }
        }
    }

    /// Record one auxiliary fullscreen triangle into the
    /// open command buffer.
    pub(super) fn record_aux(&self, command: vk::CommandBuffer, draw: &AuxDraw) {
        self.note_aux(draw.count);
        if let Some(also) = draw.count_also {
            self.note_aux(also);
        }
        // A partial draw writes its rectangle alone:
        // the pass loads nothing and stores the render
        // area, so texels outside it keep no promise
        // and none is read - the rectangle stands
        // whole from this draw, bounding every texel
        // an earlier partial draw claimed.
        let area = draw
            .area
            .unwrap_or(AuxRect::new(0, 0, draw.width, draw.height));
        unsafe {
            self.device.cmd_begin_render_pass(
                command,
                &vk::RenderPassBeginInfo::default()
                    .render_pass(draw.pass)
                    .framebuffer(draw.framebuffer)
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D {
                            x: area.x as i32,
                            y: area.y as i32,
                        },
                        extent: vk::Extent2D {
                            width: area.width,
                            height: area.height,
                        },
                    }),
                vk::SubpassContents::INLINE,
            );
            self.device.cmd_set_viewport(
                command,
                0,
                &[vk::Viewport {
                    x: 0.0,
                    y: 0.0,
                    width: draw.width as f32,
                    height: draw.height as f32,
                    min_depth: 0.0,
                    max_depth: 1.0,
                }],
            );
            self.device.cmd_set_scissor(
                command,
                0,
                &[vk::Rect2D {
                    offset: vk::Offset2D {
                        x: area.x as i32,
                        y: area.y as i32,
                    },
                    extent: vk::Extent2D {
                        width: area.width,
                        height: area.height,
                    },
                }],
            );
            self.device
                .cmd_bind_pipeline(command, vk::PipelineBindPoint::GRAPHICS, draw.pipeline);
            self.device.cmd_bind_descriptor_sets(
                command,
                vk::PipelineBindPoint::GRAPHICS,
                draw.layout,
                0,
                &[draw.set],
                &[],
            );
            self.record_aux_push(command, draw);
            self.device.cmd_draw(command, 3, 1, 0, 0);
            self.device.cmd_end_render_pass(command);
        }
    }

    /// Prepare one patch: the cached compute pipeline
    /// for its kind, and a descriptor set naming the
    /// scratch and entry buffers beside the source
    /// views at their bindings, allocated from the
    /// scene's pool. A plane source stands in the
    /// depth-stencil read-only layout, a colour source
    /// shader-read, as recording leaves each.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare_patch(
        &mut self,
        pool: vk::DescriptorPool,
        kind: PatchKind,
        scratch: vk::Buffer,
        scratch_bytes: u64,
        entries: vk::Buffer,
        entry_count: u32,
        sources: &[(u32, vk::ImageView)],
    ) -> Result<PatchDraw, RecorderError> {
        // The storage ranges judged whole at the opened
        // device's storage buffer range before any
        // pipeline or descriptor set stands: a whole
        // 4096x4096 plane's word entries stand twice
        // the range a device spells at the floor, and
        // one descriptor naming them whole binds a
        // range no such device spells. The entries
        // stand in chunks inside the range instead,
        // each chunk's dispatch grid judged whole at
        // the workgroup count limits beside it; the
        // scratch, whose destination words the entries
        // name absolute, stands inside the range whole
        // or refuses by name.
        let align = self.uniform_limits.storage_align();
        let chunk = patch_entry_chunk(self.storage_range, align)
            .filter(|_| scratch_bytes <= self.storage_range);
        let Some(chunk) = chunk else {
            return Err(RecorderError::Refused(super::PlanRefusal::GuestShape(
                format!(
                    "aux.patch_storage;scratch={scratch_bytes};entries={entry_count};max={};align={align}",
                    self.storage_range
                ),
            )));
        };
        let chunks = entry_count.div_ceil(chunk).max(1);
        for at in 0..chunks {
            let carried = chunk.min(entry_count.saturating_sub(at * chunk));
            patch_dispatch_grid(carried, self.compute_group_max).ok_or_else(|| {
                RecorderError::Refused(super::PlanRefusal::GuestShape(format!(
                    "aux.patch_dispatch;entries={entry_count};max={}x{}",
                    self.compute_group_max[0], self.compute_group_max[1]
                )))
            })?;
        }
        if entry_count > 0 {
            self.patch_dispatch_checked
                .set(self.patch_dispatch_checked.get() + 1);
            self.patch_storage_checked
                .set(self.patch_storage_checked.get() + 1);
        }
        let at = match self
            .guest_surfaces
            .patch_pipelines
            .iter()
            .position(|held| held.kind == kind)
        {
            Some(at) => at,
            None => {
                if self.guest_surfaces.patch_pipelines.len() >= 96 {
                    return Err(RecorderError::Refused(super::PlanRefusal::GuestShape(format!("aux.patch_pipeline_cap;held={}", self.guest_surfaces.patch_pipelines.len()))));
                }
                let built = self.build_patch_pipeline(kind)?;
                self.guest_surfaces.patch_pipelines.push(built);
                self.guest_surfaces.patch_pipelines.len() - 1
            }
        };
        let (set_layout, layout, pipeline) = {
            let held = &self.guest_surfaces.patch_pipelines[at];
            (held.set_layout, held.layout, held.pipeline)
        };
        let source_layout = match kind {
            PatchKind::Plane { .. } => vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
            PatchKind::Colour { .. } => vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        };
        // One set a chunk, the first standing in the
        // draw whole and the rest beside it only where
        // the entries pass the storage range: each set
        // names the scratch whole, its own entry chunk
        // at its aligned offset inside the range, and
        // the source views beside them.
        let mut first = None;
        let mut extra = Vec::new();
        for at in 0..chunks {
            let carried = chunk.min(entry_count.saturating_sub(at * chunk));
            let set = unsafe {
                self.device.allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(pool)
                        .set_layouts(&[set_layout]),
                )
            }?[0];
            for (binding, buffer, offset, bytes) in [
                (0, scratch, 0, scratch_bytes),
                (
                    1,
                    entries,
                    u64::from(at) * u64::from(chunk) * 16,
                    u64::from(carried) * 16,
                ),
            ] {
                let buffer_info = [vk::DescriptorBufferInfo::default()
                    .buffer(buffer)
                    .offset(offset)
                    .range(bytes)];
                unsafe {
                    self.device.update_descriptor_sets(
                        &[vk::WriteDescriptorSet::default()
                            .dst_set(set)
                            .dst_binding(binding)
                            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                            .buffer_info(&buffer_info)],
                        &[],
                    );
                }
            }
            for &(binding, view) in sources {
                let image_info = [vk::DescriptorImageInfo::default()
                    .image_view(view)
                    .image_layout(source_layout)];
                unsafe {
                    self.device.update_descriptor_sets(
                        &[vk::WriteDescriptorSet::default()
                            .dst_set(set)
                            .dst_binding(binding)
                            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                            .image_info(&image_info)],
                        &[],
                    );
                }
            }
            // Judged whole above, so the grid spells.
            let grid = patch_dispatch_grid(carried, self.compute_group_max)
                .expect("patch grid judged whole");
            if first.is_none() {
                first = Some((set, grid));
            } else {
                extra.push((set, grid));
            }
        }
        let (set, groups) = first.expect("one patch chunk stands");
        Ok(PatchDraw {
            kind,
            layout,
            pipeline,
            set,
            groups,
            extra: (!extra.is_empty()).then(|| extra.into_boxed_slice()),
        })
    }

    fn build_patch_pipeline(&self, kind: PatchKind) -> Result<PatchPipeline, RecorderError> {
        let (guest_format, stencil, samples, unique_words) = match kind {
            PatchKind::Plane {
                guest_format,
                stencil,
                samples,
                unique_words,
            } => (guest_format, stencil, samples, unique_words),
            PatchKind::Colour { .. } => (0, false, 1, false),
        };
        let mut bindings = vec![
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
        ];
        if !stencil {
            bindings.push(
                vk::DescriptorSetLayoutBinding::default()
                    .binding(2)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE),
            );
        }
        if stencil || guest_format == 0x0126_6000 {
            bindings.push(
                vk::DescriptorSetLayoutBinding::default()
                    .binding(3)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE),
            );
        }
        let set_layout = unsafe {
            self.device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )
        }?;
        let layout = match unsafe {
            self.device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().set_layouts(&[set_layout]),
                None,
            )
        } {
            Ok(layout) => layout,
            Err(why) => {
                unsafe { self.device.destroy_descriptor_set_layout(set_layout, None) };
                return Err(why.into());
            }
        };
        let built = (|| -> Result<vk::Pipeline, RecorderError> {
            let wgsl = match kind {
                PatchKind::Plane { .. } => {
                    plane_patch_wgsl(guest_format, stencil, unique_words, samples)
                }
                PatchKind::Colour { format, kind } => colour_patch_wgsl(format, kind),
            };
            let words = super::spirv(&wgsl, naga::ShaderStage::Compute, "cs")?;
            let module = unsafe {
                self.device
                    .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
            }?;
            let created = unsafe {
                self.device.create_compute_pipelines(
                    self.driver_pipeline_cache,
                    &[vk::ComputePipelineCreateInfo::default()
                        .stage(
                            vk::PipelineShaderStageCreateInfo::default()
                                .stage(vk::ShaderStageFlags::COMPUTE)
                                .module(module)
                                .name(c"cs"),
                        )
                        .layout(layout)],
                    None,
                )
            };
            unsafe { self.device.destroy_shader_module(module, None) };
            match created {
                Ok(pipelines) => Ok(pipelines[0]),
                Err((pipelines, why)) => {
                    for pipeline in pipelines {
                        if pipeline != vk::Pipeline::null() {
                            unsafe { self.device.destroy_pipeline(pipeline, None) };
                        }
                    }
                    Err(why.into())
                }
            }
        })();
        let pipeline = match built {
            Ok(pipeline) => pipeline,
            Err(why) => {
                unsafe {
                    self.device.destroy_pipeline_layout(layout, None);
                    self.device.destroy_descriptor_set_layout(set_layout, None);
                }
                return Err(why);
            }
        };
        self.note_pipeline_created();
        Ok(PatchPipeline {
            kind,
            set_layout,
            layout,
            pipeline,
        })
    }

    /// Record one patch into the open command buffer:
    /// a thread an entry.
    pub(super) fn record_patch(&self, command: vk::CommandBuffer, draw: &PatchDraw) {
        if draw.groups == (0, 0) {
            return;
        }
        self.note_aux(match draw.kind {
            PatchKind::Plane { .. } => AuxCount::PatchPlane,
            PatchKind::Colour { .. } => AuxCount::PatchColour,
        });
        unsafe {
            self.device
                .cmd_bind_pipeline(command, vk::PipelineBindPoint::COMPUTE, draw.pipeline);
            // Each chunk's set and dispatch whole, in
            // entry order: the shader names its chunk's
            // entries from the range its set binds, and
            // every entry stands painted once however
            // many chunks the storage range spelled.
            for &(set, groups) in std::iter::once(&(draw.set, draw.groups))
                .chain(draw.extra.iter().flat_map(|extra| extra.iter()))
            {
                self.device.cmd_bind_descriptor_sets(
                    command,
                    vk::PipelineBindPoint::COMPUTE,
                    draw.layout,
                    0,
                    &[set],
                    &[],
                );
                self.device
                    .cmd_dispatch(command, groups.0, groups.1, 1);
            }
        }
    }

    /// Destroy the auxiliary caches whole, at recorder
    /// drop after the device idles.
    pub(super) fn destroy_aux(&mut self) {
        unsafe {
            for held in self.guest_surfaces.aux_pipelines.drain(..) {
                self.device.destroy_pipeline(held.pipeline, None);
                self.device.destroy_pipeline_layout(held.layout, None);
                self.device
                    .destroy_descriptor_set_layout(held.set_layout, None);
            }
            for held in self.guest_surfaces.aux_passes.drain(..) {
                self.device.destroy_render_pass(held.pass, None);
            }
            for held in self.guest_surfaces.patch_pipelines.drain(..) {
                self.device.destroy_pipeline(held.pipeline, None);
                self.device.destroy_pipeline_layout(held.layout, None);
                self.device
                    .destroy_descriptor_set_layout(held.set_layout, None);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        AuxKind, AuxRect, aux_dependencies, aux_pass_format, patch_chunk_count,
        patch_dispatch_grid, patch_entry_chunk,
    };
    use ash::vk;

    #[test]
    fn a_patch_dispatch_stands_inside_the_workgroup_limits() {
        // No entry records no dispatch, and a patch
        // inside the x limit stands one row whole.
        assert_eq!(patch_dispatch_grid(0, [65535, 65535]), Some((0, 0)));
        assert_eq!(patch_dispatch_grid(1, [65535, 65535]), Some((1, 1)));
        assert_eq!(
            patch_dispatch_grid(65535 * 64, [65535, 65535]),
            Some((65535, 1))
        );
        // A whole 4096x4096 plane's word entries stand
        // 262144 groups: past the x limit a device
        // spells at the floor, so the grid carries
        // further rows under it and every entry still
        // stands named once by its row and the width.
        let entries = 4096 * 4096;
        let (x, y) = patch_dispatch_grid(entries, [65535, 65535]).expect("grid spells");
        assert_eq!((x, y), (65535, 5));
        assert!(u64::from(x) * u64::from(y) * 64 >= u64::from(entries));
        for entry in [0, x * 64 - 1, x * 64, entries - 1] {
            let row = entry / (x * 64);
            let column = entry % (x * 64);
            assert_eq!(row * (x * 64) + column, entry);
            assert!(row < y);
        }
        // A narrower x limit stands more rows, a zero
        // limit spells nothing, and rows past the y
        // limit refuse however wide x stands.
        assert_eq!(patch_dispatch_grid(64 * 10, [3, 65535]), Some((3, 4)));
        assert_eq!(patch_dispatch_grid(64, [0, 65535]), None);
        assert_eq!(patch_dispatch_grid(64, [65535, 0]), None);
        assert_eq!(patch_dispatch_grid(64 * 10, [3, 3]), None);
    }

    #[test]
    fn patch_entries_stand_inside_the_storage_range() {
        // A whole 4096x4096 plane's word entries stand
        // 256MiB at sixteen bytes an entry: twice the
        // storage range a device spells at the floor,
        // so they stand two chunks inside it whole,
        // each chunk's range inside the limit and the
        // second chunk's offset on the alignment.
        let floor = 1u64 << 27;
        let entries = 4096 * 4096;
        assert_eq!(u64::from(entries) * 16, 2 * floor);
        let chunk = patch_entry_chunk(floor, 256).expect("chunk spells");
        assert_eq!(chunk, entries / 2);
        assert_eq!(patch_chunk_count(entries, floor, 256), Some(2));
        for at in 0..2u64 {
            let offset = at * u64::from(chunk) * 16;
            assert_eq!(offset % 256, 0);
            assert!(u64::from(chunk) * 16 <= floor);
            assert!(offset + u64::from(chunk) * 16 <= u64::from(entries) * 16);
        }
        // Entries inside the range stand one chunk
        // whole, an entry-less patch its one set, and
        // a range or alignment spelling no whole entry
        // spells no chunk.
        assert_eq!(patch_chunk_count(chunk, floor, 256), Some(1));
        assert_eq!(patch_chunk_count(chunk + 1, floor, 256), Some(2));
        assert_eq!(patch_chunk_count(0, floor, 256), Some(1));
        assert_eq!(patch_entry_chunk(15, 16), None);
        assert_eq!(patch_entry_chunk(floor, floor + 16), None);
        // A range off the alignment stands its chunk
        // under it whole, the next offset aligned.
        let chunk = patch_entry_chunk(floor + 128, 256).expect("chunk spells");
        assert_eq!(u64::from(chunk) * 16, floor);
    }

    #[test]
    fn aux_dependencies_order_shader_writes_and_compute_reads() {
        let [entry, exit] = aux_dependencies(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
        // The entry waits every shader stage, so its
        // access mask names the shader write those
        // stages can stand beside the read.
        assert!(entry.src_access_mask.contains(vk::AccessFlags::SHADER_WRITE));
        assert!(entry.src_access_mask.contains(vk::AccessFlags::SHADER_READ));
        // A shader-read resting layout names every
        // shader reader, the compute patch included,
        // not the graphics stages alone.
        assert!(
            exit.dst_stage_mask
                .contains(vk::PipelineStageFlags::COMPUTE_SHADER)
        );
        assert!(
            exit.dst_stage_mask
                .contains(vk::PipelineStageFlags::VERTEX_SHADER)
        );
        assert!(
            exit.dst_stage_mask
                .contains(vk::PipelineStageFlags::FRAGMENT_SHADER)
        );
        // The attachment side stays the colour output
        // stage alone either way.
        assert_eq!(
            entry.dst_stage_mask,
            vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
        );
        assert_eq!(
            exit.src_stage_mask,
            vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
        );
    }

    #[test]
    fn a_conversion_pass_attaches_its_destination_format_whole() {
        // Every destination spelling a conversion
        // stands attaches exact, the half-lane
        // two-channel float beside the wide spelling
        // its descriptor base names: the pass a
        // framebuffer over that destination accepts,
        // never the guessed wide pass.
        for dest in [
            super::super::FORMAT,
            vk::Format::R16G16B16A16_SFLOAT,
            vk::Format::R32G32_SFLOAT,
            vk::Format::R16G16_SFLOAT,
        ] {
            let plain = AuxKind::Convert {
                base_format: 0x1e,
                selector: 0,
                float_output: false,
                dest_format: dest.as_raw() as u32,
                from_scratch: false,
            };
            assert_eq!(aux_pass_format(plain), dest, "{dest:?} plain");
            let direct = AuxKind::DirectConvert {
                base_format: 0x1e,
                selector: 0,
                float_output: false,
                dest_format: dest.as_raw() as u32,
                sources: [(0, super::super::super::state::ColourKind::Unorm8, 4); 4],
                count: 1,
                desc_bpp: 8,
                aligned: false,
                row_aligned: false,
            };
            assert_eq!(aux_pass_format(direct), dest, "{dest:?} direct");
        }
        // The respelled destination stands apart from
        // the exact wide one in the kind whole, so the
        // pass and pipeline caches split them.
        let wide = AuxKind::Convert {
            base_format: 0x1e,
            selector: 0,
            float_output: false,
            dest_format: vk::Format::R32G32_SFLOAT.as_raw() as u32,
            from_scratch: false,
        };
        let half = AuxKind::Convert {
            base_format: 0x1e,
            selector: 0,
            float_output: false,
            dest_format: vk::Format::R16G16_SFLOAT.as_raw() as u32,
            from_scratch: false,
        };
        assert_ne!(wide, half);
    }

    #[test]
    fn byte_segments_bound_the_rows_they_read() {
        // One segment inside one tight row: its texels
        // alone, the partial texel at its tail whole.
        assert_eq!(
            AuxRect::from_byte_segments(16, 4, &[(0, 64 + 8, 10)]),
            Some(AuxRect::new(2, 1, 3, 1))
        );
        // A segment crossing rows reads the whole
        // width between its first and last row.
        assert_eq!(
            AuxRect::from_byte_segments(16, 4, &[(0, 60, 16)]),
            Some(AuxRect::new(0, 0, 16, 2))
        );
        // Segments apart bound together whole, and no
        // segment or too many name no rectangle.
        assert_eq!(
            AuxRect::from_byte_segments(16, 4, &[(0, 0, 4), (0, 64 * 3 + 40, 4)]),
            Some(AuxRect::new(0, 0, 11, 4))
        );
        assert_eq!(AuxRect::from_byte_segments(16, 4, &[]), None);
        assert_eq!(
            AuxRect::from_byte_segments(16, 4, &vec![(0, 0, 4); 8193]),
            None
        );
    }
}
