//! Guest scene recording over the recorder, written from
//! zero for the refounded renderer: the ash half of guest
//! submission. `guest` judges one eligible guest scene
//! whole and hands this file a [`GuestScenePlan`]; this
//! file, as a child of `recorder`, is still the only place
//! Vulkan objects are created, and it records the plan
//! exactly as judged: guest SPIR-V words from the shader
//! plan, the packed vertex row and clamped indices from
//! the vertex plan, the uploaded texels and sampler from
//! the texture plan, and the pipeline state from the state
//! plan. Nothing is re-judged here beyond the plan's own
//! consistency, and a plan that fails that check records
//! nothing.
//!
//! The pass spells the attachments the plan judged: a
//! colour attachment at the plan's sample count resolving
//! into its retained single-sample image where the stored
//! picture is the resolve, expanding onto its retained raw
//! grid where samples store, seeding its samples from the
//! retained picture where a scene composes, and a
//! depth-stencil attachment where any draw tests depth or
//! stencil or a retained hand-off stands, loaded and
//! stored as the plan names. Operations read from the
//! `msaa` and `state` judgements rather than re-derived
//! here; `guest_surface` owns the retained images and
//! this file records the seed, expansion and copy work
//! around the pass, the destination descriptor naming
//! the colour view in the general layout with the
//! by-region reader barrier before each in-place
//! reader draw, and the copy split a denied reader
//! takes: the segment ends, the colour attachment
//! copies whole into its sampled image, and a
//! continuation pass loads colour and depth for the
//! reader and the draws after it. A memory window over
//! an earlier retained colour surface fills in the
//! prerender half: its tight rows copy from the retained
//! image into the packed window block over the stale
//! captured bytes, in record order, before any draw
//! reads the block. A texture in a packed base format
//! over retained surfaces copies its overlay into a raw
//! image and decodes it whole in the prerender half, so
//! the draw samples the descriptor's texels and never
//! the stale captured bytes. A named depth writeback's plane
//! copies queue after the pass in the same submission
//! (`guest_depth_record`), harvesting at the finish.
//!
//! Pipelines cache by the words' identity beside every
//! state word creation bakes, canonicalised where
//! creation cannot tell spellings apart, so a repeated
//! scene rebinds instead of rebuilding; the cache holds
//! the proven soft cap and a chain or scene opens by
//! evicting its coldest quarter, never whole and never
//! under recorded work, creation refusing by name past
//! the proven hard cap. Descriptor set and pipeline
//! layouts cache by binding shape beside them, shared
//! as the proven cache shares them, so eviction
//! destroys the pipeline alone. Descriptor sets,
//! uniform buffers and geometry are per-scene and die after the fence, as
//! the spelled-shape path's objects do. A plain uploaded
//! texture stays resident under its proven identity -
//! content and decode identity, format, extent, layers,
//! levels and the mip and gamma spelling whole - in a
//! least-recently-used cache under a byte cap, its sampler
//! cached by exact state beside it, so a repeated draw or
//! chain binds instead of creating, uploading and
//! destroying the image again. A miss stands pending
//! until its submission's fence proves the upload landed;
//! an aborted or failed chain drops its pending entries
//! whole, and a retained surface written over the
//! texture's guest bytes invalidates the resident copy,
//! evicted and invalidated images alike waiting in the
//! graveyard for the finish fence. A retained serving -
//! a window copy, a packed decode, a plane conversion
//! or patch - stands whole for its chain beside it:
//! the first draw naming its plan builds it in the
//! prerender half and every later draw with the
//! identical plan binds that image, in a later pass
//! too where no intervening pass wrote over its
//! sources and they still stand as it read them; a
//! pass writing over a source retires the serving
//! before the next pass can bind it stale, and live
//! self windows still refill per reader. One submission
//! in flight is still the honest shape: a chain records
//! every pass into its own pooled command pair,
//! committing retained surfaces at record with
//! retirements in the graveyard, and submits once
//! behind one fence; that submission may stand across
//! a guest frame, its flight owning the pairs, fence
//! and per-pass objects until the finish drains them,
//! and the one frame slot in `guest` governs it.

use std::sync::Arc;

use ash::vk;

use super::super::facts::{DestAnswer, LinkedJudgement};
use super::super::guest_depth::GuestDepthWriteback;
use super::super::guest_window::{FillCopy, WindowShells};
use super::super::input::{PassSpelling, reader_barrier};
use super::super::msaa::sample_flag_word;
use super::super::retained::{
    ColourKey, DepthKey, PlanListPricing, RowCoverScratch, descriptor_bytes,
    direct_convert_origin, guest_bytes_per_pixel,
};
use super::super::shader::{
    BindingShape, DescriptorKind, Stage, TRIVIAL_FRAGMENT_WGSL, guest_bindings, translate,
};
use super::super::texture::{
    AddressMode, Copy as UploadCopy, ImageUse, RetainedSpelling, UploadFormat,
    byte_patch_entry_count, convert_is_wide, owned_image_use, plane_patch_entry_count,
    spell_byte_patch_entries, spell_plane_patch_entries,
};
use super::super::vertex::{FetchFormat, IndexWidth};
use super::guest_pass::{
    GuestAttributePlan, GuestDrawPlan, GuestPlaneInjection, GuestResidentIdentity, GuestScenePlan,
    GuestSeedBytes, GuestSeedDecode, GuestTextureCrop, GuestTexturePlan, GuestWindowFill,
    MAX_GUEST_PIPELINES, MAX_GUEST_PIPELINES_HARD, judge_guest_plan, judged_accesses,
    judged_layout, judged_stages, vertex_format,
};
use super::guest_surface::GuestAttachments;
use super::guest_surface_aux::{AuxDraw, AuxKind, PatchDraw, PatchKind, patch_chunk_count};
use super::{
    PlanRefusal, Recorder, RecorderError, allocation_pressure_target, colour_format,
    colour_range, vk_image_use, vk_upload_format,
};

/// The stages and accesses that use an image standing
/// in one layout, whole: a barrier out of the layout
/// waits exactly these, and a barrier into it orders
/// exactly these after it, where the layout alone
/// names the use. A layout no spelling here names -
/// undefined and general above all, where the image
/// may stand reused under any earlier use this
/// submission recorded - answers every stage and
/// access an image here can meet, still short of the
/// host, indirect and vertex-input stages no image
/// use rides.
fn layout_sync(layout: vk::ImageLayout) -> (vk::PipelineStageFlags, vk::AccessFlags) {
    use vk::{AccessFlags as Access, ImageLayout as Layout, PipelineStageFlags as Stage};
    match layout {
        Layout::SHADER_READ_ONLY_OPTIMAL => (
            Stage::VERTEX_SHADER | Stage::FRAGMENT_SHADER | Stage::COMPUTE_SHADER,
            Access::SHADER_READ,
        ),
        Layout::COLOR_ATTACHMENT_OPTIMAL => (
            Stage::COLOR_ATTACHMENT_OUTPUT | Stage::FRAGMENT_SHADER,
            Access::COLOR_ATTACHMENT_READ
                | Access::COLOR_ATTACHMENT_WRITE
                | Access::INPUT_ATTACHMENT_READ,
        ),
        Layout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL => (
            Stage::EARLY_FRAGMENT_TESTS | Stage::LATE_FRAGMENT_TESTS | Stage::FRAGMENT_SHADER,
            Access::DEPTH_STENCIL_ATTACHMENT_READ
                | Access::DEPTH_STENCIL_ATTACHMENT_WRITE
                | Access::INPUT_ATTACHMENT_READ,
        ),
        Layout::DEPTH_STENCIL_READ_ONLY_OPTIMAL => (
            Stage::EARLY_FRAGMENT_TESTS
                | Stage::LATE_FRAGMENT_TESTS
                | Stage::VERTEX_SHADER
                | Stage::FRAGMENT_SHADER
                | Stage::COMPUTE_SHADER,
            Access::DEPTH_STENCIL_ATTACHMENT_READ
                | Access::SHADER_READ
                | Access::INPUT_ATTACHMENT_READ,
        ),
        Layout::TRANSFER_SRC_OPTIMAL => (Stage::TRANSFER, Access::TRANSFER_READ),
        Layout::TRANSFER_DST_OPTIMAL => (Stage::TRANSFER, Access::TRANSFER_WRITE),
        _ => (
            Stage::TRANSFER
                | Stage::COMPUTE_SHADER
                | Stage::VERTEX_SHADER
                | Stage::FRAGMENT_SHADER
                | Stage::COLOR_ATTACHMENT_OUTPUT
                | Stage::EARLY_FRAGMENT_TESTS
                | Stage::LATE_FRAGMENT_TESTS,
            Access::TRANSFER_READ
                | Access::TRANSFER_WRITE
                | Access::SHADER_READ
                | Access::SHADER_WRITE
                | Access::COLOR_ATTACHMENT_READ
                | Access::COLOR_ATTACHMENT_WRITE
                | Access::DEPTH_STENCIL_ATTACHMENT_READ
                | Access::DEPTH_STENCIL_ATTACHMENT_WRITE
                | Access::INPUT_ATTACHMENT_READ,
        ),
    }
}

/// The stages one barrier waits where it transitions
/// several images at once: the union of every layout
/// they stand in, whole.
fn layouts_stages(layouts: impl IntoIterator<Item = vk::ImageLayout>) -> vk::PipelineStageFlags {
    layouts
        .into_iter()
        .fold(vk::PipelineStageFlags::empty(), |stages, layout| {
            stages | layout_sync(layout).0
        })
}

/// One retained serving standing for its chain: the
/// plan that built it, the image view every later draw
/// naming that plan binds, and the retained sources it
/// read, by key and the image each stood as when the
/// serving built. A later pass binds the view whole
/// where every source still stands as that image in
/// the layout its first read left it in and no pass
/// since wrote over a source; a plain upload or dummy
/// serving reads no retained source and stands on its
/// plan alone. `fresh` stands only in the pass that
/// built it, whose recording already transitioned its
/// sources where its copy or conversion read them, so
/// the layout the store still names for them is the
/// one that pass began in, not the one it leaves.
pub(super) struct GuestServing {
    /// This serving's descriptor identity, minted at
    /// its building and standing through the pool, so
    /// a descriptor naming its view proves the same
    /// serving and not a recycled view handle.
    id: u64,
    /// The plan's serving mix whole, standing beside
    /// it so a scan answers by the mix alone and
    /// compares whole only where it stands.
    mix: u64,
    plan: GuestTexturePlan,
    view: vk::ImageView,
    colour: Vec<(ColourKey, Option<vk::Image>)>,
    depth: Vec<(DepthKey, bool, Option<vk::Image>)>,
    fresh: bool,
    /// The owned image whole where this serving stands
    /// in the cross-chain pool: transferred from the
    /// texture objects at the finish fence, so a later
    /// chain binds it with no copy, decode or patch.
    /// `None` while a chain builds it (the pass objects
    /// own it) and where the view binds a retained
    /// source in place.
    owned: Option<(vk::Image, vk::DeviceMemory, vk::ImageView)>,
    last_used: u64,
}

impl GuestServing {
    /// Return the pooled owned image whole to the
    /// texture image pool, where one stands; the
    /// caller proved nothing submitted names it, so a
    /// later chain's rebuild of the same shape takes
    /// the image, memory and view whole instead of
    /// creating them beside the decode it must redo.
    pub(super) fn destroy_owned(self, recorder: &mut Recorder) {
        if let Some((image, memory, view)) = self.owned {
            recorder.recycle_texture_image(image, memory, view);
        }
    }

    fn bytes(&self) -> u64 {
        Recorder::resident_bytes(&self.plan)
    }
}

/// The exact shape one owned texture image stands
/// created under: extent, levels, layers, cube view,
/// format, usage and component routing whole, so a
/// pooled image answers a later ask only where every
/// word creation baked stands the same. The mutable
/// spelling derives from the format alone, as
/// creation spells it.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct TextureImageShape {
    width: u32,
    height: u32,
    levels: u32,
    layers: u32,
    cube: bool,
    format: vk::Format,
    usage: vk::ImageUsageFlags,
    components: Option<[u32; 4]>,
}

impl TextureImageShape {
    /// Priced bytes at the format's texel size over
    /// every level and layer, never under: the pool
    /// cap prices whole, an unlisted format at the
    /// widest guest texel beside the rest.
    fn bytes(self) -> u64 {
        let texel = match self.format {
            vk::Format::R8_UNORM | vk::Format::R8_SNORM => 1,
            vk::Format::R16_UNORM
            | vk::Format::R16_SNORM
            | vk::Format::R16_SFLOAT
            | vk::Format::R8G8_UNORM
            | vk::Format::R8G8_SNORM => 2,
            vk::Format::R8G8B8A8_UNORM
            | vk::Format::R8G8B8A8_SNORM
            | vk::Format::R8G8B8A8_SRGB
            | vk::Format::R16G16_UNORM
            | vk::Format::R16G16_SNORM
            | vk::Format::R16G16_SFLOAT
            | vk::Format::R32_SFLOAT => 4,
            _ => 8,
        };
        let mut bytes = 0u64;
        for level in 0..self.levels.max(1) {
            bytes = bytes.saturating_add(
                u64::from((self.width >> level).max(1))
                    .saturating_mul(u64::from((self.height >> level).max(1)))
                    .saturating_mul(u64::from(self.layers.max(1)))
                    .saturating_mul(texel),
            );
        }
        bytes
    }
}

/// One owned texture image held past its chain's
/// fence by exact shape, with the memory and view
/// creation bound whole.
pub(super) struct PooledTextureImage {
    shape: TextureImageShape,
    pub(super) image: vk::Image,
    pub(super) memory: vk::DeviceMemory,
    pub(super) view: vk::ImageView,
}

/// Owned texture images held whole and their priced
/// bytes: a chain's conversion, depth conversion and
/// window destinations beside each other, the oldest
/// evicting where a return stands past either cap,
/// so one-off upload shapes never starve the shapes
/// every chain rebuilds.
const TEXTURE_IMAGE_POOL_CAP: usize = 32;
const TEXTURE_IMAGE_POOL_BYTES: u64 = 64 << 20;

/// Whether two guest ranges meet whole: both named,
/// both standing, and their bytes overlapping.
fn ranges_meet(one: (u32, u64), other: (u32, u64)) -> bool {
    one.0 != 0
        && other.0 != 0
        && one.1 > 0
        && other.1 > 0
        && u64::from(one.0) < u64::from(other.0).saturating_add(other.1)
        && u64::from(other.0) < u64::from(one.0).saturating_add(one.1)
}

/// Retire every standing serving a pass writes over:
/// its colour target, the depth and stencil planes it
/// names whole, and its depth store beside them, each
/// priced as guest bytes, against every retained
/// source a serving read, the depth sources by their
/// store or load key beside their range, so a plane
/// rewritten under its own key retires the serving
/// whatever range the pass priced it at. A serving
/// built in this same pass stands for its draws whole
/// - its copy read the sources before the pass
/// rendered - and a serving an earlier pass or chain
/// left stands for this pass on the same terms: its
/// snapshot read the sources before this pass
/// renders over them, exactly as a fresh prerender
/// copy would. The caller prunes once after the pass
/// commits, so no later pass binds a serving an
/// intervening write left stale.
fn prune_servings(servings: &mut Vec<GuestServing>, plan: &GuestScenePlan) -> Vec<GuestServing> {
    let mut writes: Vec<(u32, u64)> = Vec::new();
    if !plan.depth_only {
        writes.push((plan.colour_key.addr, plan.colour_key.bytes()));
    }
    writes.extend(plan.plane_ranges.iter().copied());
    let mut depth_keys: Vec<DepthKey> = Vec::new();
    if let Some(depth) = plan.depth {
        depth_keys.extend(depth.load);
        depth_keys.extend(depth.store);
        if let Some(store) = depth.store {
            writes.push((store.addr, store.depth_guest_bytes()));
            if depth.stencil_addr != 0 {
                writes.push((depth.stencil_addr, store.stencil_guest_bytes()));
            }
        }
    }
    let mut removed = Vec::new();
    let mut kept = Vec::with_capacity(servings.len());
    for serving in servings.drain(..) {
        let stands = !serving.colour.iter().any(|(key, _)| {
            writes
                .iter()
                .any(|&write| ranges_meet((key.addr, key.bytes()), write))
        }) && !serving.depth.iter().any(|(key, _, _)| {
            depth_keys.contains(key)
                || writes
                    .iter()
                    .any(|&write| ranges_meet((key.addr, key.depth_guest_bytes()), write))
        });
        if stands {
            kept.push(serving);
        } else {
            removed.push(serving);
        }
    }
    *servings = kept;
    removed
}

fn srgb_decode(value: f32) -> f32 {
    let value = value.clamp(0.0, 1.0);
    if value <= 0.04045 {
        value / 12.92
    } else {
        ((value + 0.055) / 1.055).powf(2.4)
    }
}

/// One cached guest pipeline with the set layouts it was
/// created against. The words' `Arc` stands in the entry
/// so the identity key can never name freed words.
pub(super) struct GuestPipeline {
    key: GuestPipelineKey,
    /// The bucket this entry stands in and the next
    /// entry sharing it: a probe walks its bucket
    /// alone, never the cache whole, however many
    /// pipelines a title created beside it.
    mix: u64,
    next: Option<usize>,
    /// Cache tick of the last hit or creation: the
    /// eviction order at a chain or scene open.
    last_used: u64,
    pub(super) words: Arc<[u32]>,
    pub(super) set_layouts: [vk::DescriptorSetLayout; 4],
    pub(super) layout: vk::PipelineLayout,
    pub(super) pipeline: vk::Pipeline,
    /// Buffer bindings spell dynamic, so draws naming
    /// the same descriptor contents share these sets
    /// and differ only in offset.
    dynamic: bool,
}

/// One pipeline's identity whole: every state word
/// creation bakes, beside the attribute spelling
/// shared in the cache entry. A draw answers against
/// the standing spelling in place, location, offset
/// and format in order, so recording spells the list
/// once where a pipeline is created and never a draw
/// beside it, as the reference shape holds the vertex
/// layout in its cached pipeline. The state words
/// stand apart whole, so the probe a draw spells
/// allocates nothing and the identity compares the
/// same fields in the same spelling it always did.
#[derive(Clone, PartialEq, Eq)]
struct GuestPipelineKey {
    state: GuestPipelineState,
    attributes: Arc<[GuestAttributePlan]>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct GuestPipelineState {
    words_at: usize,
    words_len: usize,
    vert_sa: bool,
    frag_sa: bool,
    vert_window: Option<bool>,
    frag_window: Option<bool>,
    fragment_samplers: usize,
    vertex_samplers: usize,
    stride: u32,
    cull_word: u32,
    clamp_enable: bool,
    blend_enable: bool,
    blend_words: [u32; 6],
    write_mask: u32,
    samples: u32,
    depth_word: u32,
    depth_words: [u32; 4],
    bias_bits: [u32; 3],
    stencil_test: bool,
    stencil_faces: [[u32; 6]; 2],
    needs_dest: bool,
    dual_source: bool,
    dest_input: bool,
    /// The pass carries a resolve attachment: a
    /// multisampled colour pass resolving in-pass,
    /// where a raw pass stores its sample grid and
    /// carries none. The two passes are not
    /// pipeline-compatible, so the key names it
    /// beside the sample count it already spells.
    resolve: bool,
    topology: u32,
    colour_format: u32,
    depth_only: bool,
    fragment_elided: bool,
    /// The pass dependencies whole: compatibility
    /// spells them, so a pipeline resting for a
    /// transfer reader never serves a shader reader.
    pass_dependencies: [u32; 8],
}

impl GuestPipelineKey {
    /// The key a created pipeline stands under: the
    /// state the draw probed with, and its attributes
    /// spelled once into the shared list the entry
    /// holds. A draw declaring no attribute spells the
    /// empty list and allocates nothing, as it stood.
    fn of(state: GuestPipelineState, draw: &GuestDrawPlan) -> Self {
        let attributes = if draw.attributes.is_empty() {
            Arc::default()
        } else {
            draw.attributes
                .iter()
                .map(|attr| GuestAttributePlan {
                    location: attr.location,
                    offset: attr.offset,
                    format: attr.format,
                })
                .collect()
        };
        Self { state, attributes }
    }

    /// Whether this standing key is the pipeline
    /// `state` and `draw` spell whole: the state words
    /// exact, and the shared attributes answering the
    /// draw's in place, in order, with nothing spelled
    /// beside them.
    fn matches(&self, state: &GuestPipelineState, draw: &GuestDrawPlan) -> bool {
        self.state == *state
            && self.attributes.len() == draw.attributes.len()
            && self
                .attributes
                .iter()
                .zip(&draw.attributes)
                .all(|(held, asked)| {
                    held.location == asked.location
                        && held.offset == asked.offset
                        && held.format == asked.format
                })
    }
}

impl GuestPipelineState {
    fn of(plan: &GuestScenePlan, draw: &GuestDrawPlan) -> Self {
        let blend = draw.state.blend;
        let depth = draw.state.depth;
        let face = |face: super::super::state::StencilFace| {
            [
                face.fail.word(),
                face.pass.word(),
                face.depth_fail.word(),
                face.compare.word(),
                face.compare_mask,
                face.write_mask,
            ]
        };
        Self {
            words_at: draw.words.as_ptr() as usize,
            words_len: draw.words.len(),
            vert_sa: !draw.vert_sa.is_empty(),
            frag_sa: !draw.frag_sa.is_empty(),
            vert_window: draw.vert_window.as_ref().map(|block| block.storage),
            frag_window: draw.frag_window.as_ref().map(|block| block.storage),
            fragment_samplers: draw.fragment_textures.len(),
            vertex_samplers: draw.vertex_textures.len(),
            stride: draw.stride,
            cull_word: draw.state.cull.word(),
            clamp_enable: draw.state.depth.clamp_enable,
            blend_enable: blend.is_some_and(|blend| blend.enable),
            // Creation cannot tell apart the spellings a
            // disabled test or equation carries, so the
            // key drops them whole, as the proven key
            // canonicalises: one pipeline serves every
            // spelling creation spells alike.
            blend_words: if blend.is_some_and(|blend| blend.enable) {
                draw.state.blend_words()
            } else {
                [0; 6]
            },
            write_mask: blend.map_or(0, |blend| blend.write_mask),
            samples: plan.samples,
            depth_word: plan.depth.map_or(0, |depth| depth.format.word()),
            depth_words: [
                u32::from(depth.test_enable),
                u32::from(depth.write_enable),
                if depth.test_enable {
                    depth.compare.word()
                } else {
                    0
                },
                u32::from(depth.bias_enable),
            ],
            bias_bits: if depth.bias_enable {
                [
                    depth.bias_constant.to_bits(),
                    depth.bias_slope.to_bits(),
                    depth.bias_clamp.to_bits(),
                ]
            } else {
                [0; 3]
            },
            stencil_test: draw.state.stencil.test_enable,
            stencil_faces: if draw.state.stencil.test_enable {
                [
                    face(draw.state.stencil.front),
                    face(draw.state.stencil.back),
                ]
            } else {
                [[0; 6]; 2]
            },
            needs_dest: draw.needs_dest,
            dual_source: draw.dual_source,
            dest_input: plan.dest_input,
            resolve: plan.samples > 1 && !plan.raw && !plan.depth_only,
            topology: draw.topology.word(),
            colour_format: plan.colour_kind.format_word(),
            depth_only: plan.depth_only,
            fragment_elided: draw.fragment_elided,
            pass_dependencies: [0; 8],
        }
    }
}


impl GuestPipelineState {
    /// One probe's bucket mix over every word the key
    /// compares whole, attributes beside them: equal
    /// keys mix equal, and the bucket's entries still
    /// prove equality whole at the probe, so a word
    /// the mix folds weakly can only stand two
    /// pipelines in one bucket for that proof to
    /// separate.
    fn mix(&self, draw: &GuestDrawPlan) -> u64 {
        let mut hash = 0x9e37_79b9_7f4a_7c15u64;
        let mut gather = |word: u64, turn: u32| {
            hash ^= word.rotate_left(turn);
        };
        gather(self.words_at as u64, 3);
        gather(
            self.words_len as u64
                | u64::from(self.vert_sa) << 32
                | u64::from(self.frag_sa) << 33
                | u64::from(self.vert_window.is_some()) << 34
                | u64::from(self.vert_window.unwrap_or(false)) << 35
                | u64::from(self.frag_window.is_some()) << 36
                | u64::from(self.frag_window.unwrap_or(false)) << 37
                | u64::from(self.clamp_enable) << 38
                | u64::from(self.blend_enable) << 39
                | u64::from(self.stencil_test) << 40
                | u64::from(self.needs_dest) << 41
                | u64::from(self.dual_source) << 42
                | u64::from(self.dest_input) << 43
                | u64::from(self.resolve) << 44
                | u64::from(self.depth_only) << 45
                | u64::from(self.fragment_elided) << 46,
            7,
        );
        gather(
            self.fragment_samplers as u64
                | (self.vertex_samplers as u64) << 16
                | u64::from(self.stride) << 32,
            11,
        );
        gather(
            u64::from(self.cull_word)
                | u64::from(self.write_mask) << 8
                | u64::from(self.samples) << 16
                | u64::from(self.depth_word) << 24
                | u64::from(self.topology) << 32
                | u64::from(self.colour_format) << 40,
            13,
        );
        for (at, word) in self
            .blend_words
            .iter()
            .chain(&self.depth_words)
            .chain(&self.bias_bits)
            .chain(&self.pass_dependencies)
            .chain(self.stencil_faces.iter().flatten())
            .enumerate()
        {
            gather(u64::from(*word), (17 + at as u32 * 7) % 64);
        }
        gather(draw.attributes.len() as u64, 19);
        for (at, attr) in draw.attributes.iter().enumerate() {
            gather(
                u64::from(attr.location)
                    | u64::from(attr.offset) << 16
                    | (attr.format.kind as u64) << 48
                    | u64::from(attr.format.components) << 52
                    | u64::from(attr.format.component_bytes) << 56,
                (23 + at as u32 * 11) % 64,
            );
        }
        hash ^= hash >> 29;
        hash.wrapping_mul(0xbf58_476d_1ce4_e5b9)
    }
}

/// Whether one draw shades per sample: a multisampled
/// destination reader the dual-source lowering did not
/// take, in a fragment that stands. Without it the
/// fragment shades once a pixel and every covered
/// sample reads the one sample that invocation names,
/// however exact a uniform picture stood; planning
/// already refused the reader where the device cannot
/// shade per sample. The dual-source and recovered
/// blends serve each sample in the blend unit, so
/// they shade once a pixel whole.
fn sample_shaded(plan: &GuestScenePlan, draw: &GuestDrawPlan) -> bool {
    plan.samples > 1 && draw.needs_dest && !draw.dual_source && !draw.fragment_elided
}

/// How one resident entry names the decode it
/// uploaded, as the proven cache names it: a decode
/// with an identity stands weak, so the decode
/// cache's own budget bounds the CPU copy and a
/// rebuilt decode still hits by identity after that
/// copy is gone; a level-0 decode with no identity
/// stands strong, the held handle itself proving a
/// later binding names the same decode without
/// reading it. A guest chain's levels stand weak
/// whole: they carry no identity, but the snapshot
/// layer holds their handle while it holds the
/// texture, and where that copy is gone the pinned
/// staged texels still decide at record, so pinning
/// the levels strong beside them would only double
/// the CPU copy past the decode budget.
enum ResidentSource {
    Weak(vitars_platform::gpu::TexelsWeak),
    Strong(vitars_platform::gpu::Texels),
}

impl ResidentSource {
    fn of(source: &vitars_platform::gpu::Texels, weak: bool) -> Self {
        if weak || source.decode_id() != 0 {
            Self::Weak(source.downgrade())
        } else {
            Self::Strong(source.clone())
        }
    }

    fn same(&self, candidate: &vitars_platform::gpu::Texels) -> bool {
        match self {
            Self::Weak(weak) => weak
                .upgrade()
                .is_some_and(|held| held.same_decode(candidate)),
            Self::Strong(held) => held.same_decode(candidate),
        }
    }
}

/// One plain texture kept resident: its image in the
/// shader-read layout its upload left it in, the guest
/// bytes it names for retained-overwrite invalidation,
/// the decode handles it uploaded, and the staged
/// texels pinned beside it where no decode identity
/// proves a later hit - an identity-less decode, or a
/// guest chain whose levels carry none - so changed
/// texels under one identity upload fresh instead of
/// sampling stale pixels.
pub(super) struct ResidentTexture {
    /// This entry's descriptor identity, minted at
    /// its upload and standing while the entry
    /// stands, so a descriptor naming its view proves
    /// the same entry and not a recycled view handle.
    id: u64,
    key: ResidentKey,
    addr: u32,
    span: u64,
    pub(super) image: vk::Image,
    pub(super) memory: vk::DeviceMemory,
    pub(super) view: vk::ImageView,
    bytes: u64,
    last_used: u64,
    epoch: u64,
    pending: bool,
    pinned: Option<Vec<u8>>,
    source: ResidentSource,
    mips_source: Option<ResidentSource>,
    /// A retained write overwrote its guest bytes, or
    /// its chain dropped it pending: the graveyard
    /// copy must never serve a planned hit, where an
    /// evicted copy still may.
    invalidated: bool,
}

impl ResidentTexture {
    /// Whether this entry's contents stand proven for
    /// `identity` without reading a texel: the decode
    /// identity whole, or the held handle naming the
    /// same decode, level 0 and a guest chain's levels
    /// alike.
    fn proves(&self, identity: &GuestResidentIdentity) -> bool {
        let level0 = identity.decode_id != 0 || self.source.same(&identity.source);
        let mips = identity.spelling != 2
            || identity.mips_decode_id != 0
            || match (&self.mips_source, &identity.mips_source) {
                (Some(held), Some(candidate)) => held.same(candidate),
                _ => false,
            };
        level0 && mips
    }
}

/// What one resident image answers for, whole: the
/// proven identity and decode identities, the upload
/// format (the gamma and float spellings included),
/// extent, layers, cube view, level count and level
/// spelling, and the staged length they produced.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct ResidentKey {
    identity: u64,
    decode_id: u64,
    mips_decode_id: u64,
    width: u32,
    height: u32,
    format: i32,
    levels: u32,
    layers: u32,
    cube: bool,
    spelling: u8,
    texels_len: usize,
}

/// Direct slots naming where a resident key last
/// stood whole: past a scene's distinct textures
/// whole, so alternating bindings answer each their
/// own place, and a collision only falls back to the
/// scan the slot stands beside.
pub(super) const GUEST_TEXTURE_PLACES: usize = 128;

impl ResidentKey {
    /// The direct slot this key's place stands in,
    /// mixed over the key whole as the front caches
    /// mix theirs: equal keys share a slot, and the
    /// entry there still proves equality whole.
    fn slot(&self) -> usize {
        let mut hash = 0u64;
        for word in [
            self.identity,
            self.decode_id,
            self.mips_decode_id,
            u64::from(self.width),
            u64::from(self.height),
            self.format as u64,
            u64::from(self.levels),
            u64::from(self.layers),
            u64::from(self.cube),
            u64::from(self.spelling),
            self.texels_len as u64,
        ] {
            hash ^= word.wrapping_add(0x9e37_79b9_7f4a_7c15);
            hash = hash.rotate_left(13).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        }
        (hash ^ (hash >> 32)) as usize & (GUEST_TEXTURE_PLACES - 1)
    }
}

/// Resident texture bytes held, the proven cache's cap
/// whole: the uploaded chain priced over every level
/// and layer. One chain's own set may pass it to half
/// again, as there; past that ceiling its least
/// recently used entries evict too.
const RESIDENT_TEXTURE_CAP_BYTES: u64 = 256 * 1024 * 1024;

/// Sampler spellings held, the proven cache's cap.
const GUEST_SAMPLER_CAP: usize = 256;

/// One draw's per-scene objects; all die after the fence.
pub(crate) struct GuestObjects {
    pipeline: usize,
    sets: [vk::DescriptorSet; 4],
    /// Dynamic offsets in layout order where the sets
    /// spell dynamic buffers: each SA bank and the clip
    /// block at its arena placement, a window at zero
    /// in its own buffer. Empty where plain.
    offsets: [u32; 5],
    offset_count: usize,
    buffers: Vec<super::HostBuffer>,
    /// The window block buffer each stage binds, where
    /// one stands: the destination a retained-surface
    /// fill copies into.
    window_buffers: [Option<vk::Buffer>; 2],
    /// The pass body arena and this draw's geometry
    /// placement in it: packed vertices at the offset,
    /// clamped indices whole after them.
    geometry: vk::Buffer,
    geometry_offset: u64,
    /// The bound textures in pair order: every fragment
    /// pair first, then every vertex pair.
    textures: Vec<GuestTextureObjects>,
}

/// One draw's placements in its pass body arena: the
/// SA banks and clip block the descriptor sets bind,
/// each at the uniform alignment planning states, and
/// the geometry the vertex and index binds name. An
/// empty SA bank places nothing and binds nothing, as
/// its own buffer stood empty before.
#[derive(Clone, Copy)]
struct DrawBodyPlacement {
    vert_sa: Option<(vk::Buffer, u64, u64)>,
    frag_sa: Option<(vk::Buffer, u64, u64)>,
    clip: (vk::Buffer, u64, u64),
    geometry: (vk::Buffer, u64, u64),
}

/// The most bytes one body arena chunk carries: a
/// pass past it stands in further chunks whole, each
/// draw's pieces together in one, so no single host
/// allocation grows past what a device allocation
/// limit spells where the per-draw buffers stood.
const BODY_ARENA_CHUNK_BYTES: u64 = 64 * 1024 * 1024;

/// One chain's placed bodies whole: every distinct
/// geometry and SA bank allocation, and every
/// distinct clip block, stands once in the arena
/// that first placed it, and every later draw in the
/// chain naming it binds that placement instead of
/// copying the body into its own scene's arena
/// again. The arenas die together past the chain's
/// fence, so no placement outlives its buffer; a
/// failed pass truncates the memo to where it began,
/// its arenas released whole.
#[derive(Default)]
pub(super) struct GuestBodyMemo {
    /// The bodies stand held strong, so no address
    /// can be reused by another body while the chain
    /// records.
    arcs: Vec<(std::sync::Arc<[u8]>, u64, vk::Buffer, u64, u64)>,
    clips: Vec<([u8; 112], vk::Buffer, u64, u64)>,
    /// Each placed body and clip by the identity its
    /// draws name it under, answering its place in
    /// the lists above whole: a chain of fresh bank
    /// allocations names a new body a draw, and a
    /// scan of every body placed so far a draw made
    /// the layout quadratic in the chain's draws.
    arc_index: vitars_platform::fasthash::FxHashMap<(usize, u64), usize>,
    clip_index: vitars_platform::fasthash::FxHashMap<[u8; 112], usize>,
}

impl GuestBodyMemo {
    fn lengths(&self) -> (usize, usize) {
        (self.arcs.len(), self.clips.len())
    }

    fn truncate(&mut self, lengths: (usize, usize)) {
        self.arcs.truncate(lengths.0);
        self.clips.truncate(lengths.1);
        self.arc_index.retain(|_, at| *at < lengths.0);
        self.clip_index.retain(|_, at| *at < lengths.1);
    }

    /// The place a body already stands at under its
    /// allocation and range, where the chain placed
    /// it whole before.
    fn arc_at(&self, body: &std::sync::Arc<[u8]>, range: u64) -> Option<usize> {
        let key = (std::sync::Arc::as_ptr(body) as *const u8 as usize, range);
        let at = *self.arc_index.get(&key)?;
        debug_assert!(std::sync::Arc::ptr_eq(&self.arcs[at].0, body));
        Some(at)
    }

    fn push_arc(
        &mut self,
        body: std::sync::Arc<[u8]>,
        range: u64,
        offset: u64,
    ) -> usize {
        let key = (
            std::sync::Arc::as_ptr(&body) as *const u8 as usize,
            range,
        );
        let at = self.arcs.len();
        self.arcs.push((body, range, vk::Buffer::null(), offset, 0));
        self.arc_index.insert(key, at);
        at
    }

    fn clip_at(&self, clip: &[u8; 112]) -> Option<usize> {
        self.clip_index.get(clip).copied()
    }

    fn push_clip(&mut self, clip: [u8; 112], offset: u64) -> usize {
        let at = self.clips.len();
        self.clips.push((clip, vk::Buffer::null(), offset, 0));
        self.clip_index.insert(clip, at);
        at
    }
}

/// One body kept resident across chains whole: its
/// bytes stand packed in a resident chunk, written
/// once at promotion and never rewritten or moved, so
/// a later chain naming the same allocation binds
/// that placement with no arena placement and no copy
/// crossing the CPU again. The allocation stands
/// held strong, so its address names this body alone
/// while the entry stands. Eviction drops whole
/// chunks only where no chain records and no flight
/// stands submitted, so no recorded or submitted work
/// ever names a destroyed buffer, and the allocation
/// count stays the chunk count however many bodies
/// stand resident.
pub(super) struct ResidentBody {
    body: std::sync::Arc<[u8]>,
    /// The range the body binds whole: an SA bank
    /// stands truncated or zero-padded to it, a
    /// geometry at its own length.
    range: u64,
    buffer: vk::Buffer,
    offset: u64,
    chunk: u64,
    last_used: u64,
}

/// One clip block kept resident across chains, keyed
/// by its bytes whole beside the resident bodies.
pub(super) struct ResidentClip {
    buffer: vk::Buffer,
    offset: u64,
    chunk: u64,
    last_used: u64,
}

/// One resident chunk: bodies and clips packed in
/// promotion order at their alignments, appended
/// until the next body no longer fits, then a fresh
/// chunk stands beside it. A chunk evicts whole with
/// every body it holds, coldest first, so no
/// placement ever moves and no hole is ever reused
/// under a body a recorded chain might name.
pub(super) struct ResidentChunk {
    id: u64,
    pub(super) held: super::HostBuffer,
    used: u64,
    last_used: u64,
}

/// One body a chain placed in its arena, remembered
/// by allocation so the next chain naming it promotes
/// it resident instead of copying it again: a body
/// seen once - dynamic geometry a title rebuilds a
/// frame - never pays a resident buffer, a map of its
/// own or a hash entry past the seen cap, and a body
/// seen twice stops crossing the CPU a chain. The
/// allocation stands held strong, so its address
/// cannot be reused by another body while it is
/// remembered; the bytes pinned are the allocation's
/// own, shared with the planning fronts that named
/// it, never a second copy.
pub(super) struct SeenBody {
    body: std::sync::Arc<[u8]>,
    last_used: u64,
}

/// Resident body bytes kept across chains: past the
/// cap the coldest bodies evict at the next chain's
/// open, where nothing recorded names them.
const BODY_RESIDENT_BYTES: u64 = 48 * 1024 * 1024;
/// Resident bodies and clips kept, by count beside
/// the byte cap, so many small SA banks cannot grow
/// the maps without bound.
const BODY_RESIDENT_CAP: usize = 4096;
const CLIP_RESIDENT_CAP: usize = 1024;
/// The largest body promoted resident: a body past
/// it stands in the pass arena as it always has, so
/// one huge geometry cannot pin the whole cap.
const BODY_RESIDENT_MAX_BODY: usize = 8 * 1024 * 1024;
/// Bodies and clips remembered for promotion, by
/// count and by the bytes their allocations pin.
const BODY_SEEN_CAP: usize = 4096;
/// Chains a seen body or clip stands remembered
/// unnamed before the trim drops it whole: a title
/// handing every draw fresh bank allocations fills
/// the seen maps with bodies no later chain names,
/// and sorting the whole map a chain to evict the
/// coldest few priced more than the arena copies
/// promotion saves. A body returning past the
/// window stands seen again and promotes a chain
/// later, as a first naming does.
const BODY_SEEN_CHAINS: u64 = 4;
const BODY_SEEN_BYTES: u64 = 64 * 1024 * 1024;
const CLIP_SEEN_CAP: usize = 2048;
/// Bytes one resident chunk carries: a handful of
/// allocations stand for a title's whole body set,
/// and eviction granularity stays coarse beside the
/// byte cap.
const BODY_RESIDENT_CHUNK_BYTES: u64 = 4 * 1024 * 1024;

pub(crate) struct GuestTextureObjects {
    /// The uploaded image whole, where the texture
    /// uploads; `None` where a retained surface binds in
    /// place and only the sampler is this scene's.
    owned: Option<(
        vk::Image,
        vk::DeviceMemory,
        vk::ImageView,
        Option<super::HostBuffer>,
    )>,
    /// The retained images a window texture copies its
    /// overlay rectangles out of, in record order;
    /// empty where the texture uploads or binds its
    /// source whole.
    crops: Vec<(vk::Image, GuestTextureCrop)>,
    /// A component-routed view over a retained source,
    /// this scene's alone; the surface's own view
    /// stands untouched beside it.
    owned_view: Option<vk::ImageView>,
    /// The packed-format conversion standing over the
    /// owned image: the raw image the overlay copies
    /// land in, and the auxiliary draw decoding it
    /// into the owned image before any draw samples
    /// it. `None` where the texture uploads, binds or
    /// routes whole.
    convert: Option<GuestTextureConvert>,
    /// The retained-plane conversion standing over the
    /// owned image, where the texture samples a plane
    /// exact.
    depth_convert: Option<GuestDepthConvert>,
    /// The mixed plane patch standing over the
    /// reconstruction, where the descriptor crossed a
    /// plane; `None` where no plane byte stands last.
    patch: Option<GuestTexturePatch>,
    /// The byte overlay standing over the zero base,
    /// where crops cannot spell the sampled overlay
    /// whole; `None` where crops serve.
    overlay_patch: Option<GuestBytePatch>,
    view: vk::ImageView,
    /// The view's descriptor identity where a standing
    /// owner names it whole - a resident entry, a
    /// pooled serving or a retained surface bound in
    /// place - and zero where the view dies with this
    /// pass, so its descriptor writes every pass
    /// rather than trusting a recycled handle.
    view_identity: u64,
    sampler: vk::Sampler,
    /// The owned image is the resident cache's, pending
    /// its fence: this scene uploads it and only its
    /// staging dies after the fence. `false` where the
    /// image is this scene's own, and beside a resident
    /// hit, which owns nothing here.
    resident: bool,
}

/// One packed-format conversion's per-scene objects:
/// the raw reconstructed image and the draw decoding
/// it. Both die after the fence with the texture.
struct GuestTextureConvert {
    /// The reconstructed raw rows the decode reads,
    /// where the reconstruction spells them; a direct
    /// conversion reads its retained surface whole and
    /// stands no raw image at all.
    raw: Option<(vk::Image, vk::DeviceMemory, vk::ImageView)>,
    /// The retained surfaces a direct conversion
    /// reads in record order, named for their layouts
    /// alone; never destroyed with the conversion.
    sources: [Option<vk::Image>; 4],
    source_count: u8,
    /// The owned image's level-0 view the decode
    /// renders into: the plain spelling under a gamma
    /// image, whose sRGB view the sampler reads, and
    /// one level whole where the owned image carries
    /// a chain below it.
    dest_view: vk::ImageView,
    /// The destination view stands separate from the
    /// owned image's sampled view - a gamma plain
    /// spelling, one level of a chain, a seed picture
    /// - and dies with the conversion; where it is
    /// the owned view whole, that view stands pooled
    /// or serving beside its image and the
    /// framebuffer over it pools beside it.
    dest_view_separate: bool,
    /// The decode reads the patch scratch's rows
    /// whole instead of a raw image: the last patch
    /// standing leaves its rows there and no copy
    /// back crosses between it and the decode.
    from_scratch: bool,
    draw: AuxDraw,
}

impl GuestTextureConvert {
    fn raw_image(&self) -> Option<vk::Image> {
        self.raw.map(|(image, _, _)| image)
    }
}

/// One retained-plane conversion's per-scene objects:
/// the retained image and aspect it reads, the aspect
/// views this scene made over it, and the auxiliary
/// draw converting it into the owned image. The views
/// and framebuffer die after the fence; the retained
/// image stands.
struct GuestDepthConvert {
    source: vk::Image,
    aspect: vk::ImageAspectFlags,
    views: Vec<vk::ImageView>,
    /// The destination view the conversion attaches,
    /// and whether it stands separate from the owned
    /// image's sampled view, as the colour conversion
    /// spells it beside its own.
    dest_view: vk::ImageView,
    dest_view_separate: bool,
    draw: AuxDraw,
}

/// One mixed descriptor's plane patch whole: the
/// scratch buffer its reconstructed tight rows cross
/// through, and one group a plane injection patching
/// its bytes over them. All die after the fence with
/// the texture; the retained plane images stand.
struct GuestTexturePatch {
    scratch: super::HostBuffer,
    groups: Vec<GuestPatchGroup>,
}

/// One injection's patch objects: the retained image
/// and aspect it reads, the aspect views this scene
/// made over it, its byte entries, and the compute
/// draw writing them into the scratch.
pub(super) struct GuestPatchGroup {
    key: super::super::retained::DepthKey,
    sample_only: bool,
    source: vk::Image,
    aspect: vk::ImageAspectFlags,
    views: Vec<vk::ImageView>,
    entries: super::HostBuffer,
    draw: PatchDraw,
}

/// One byte overlay whole: the scratch buffer the
/// picture's tight rows cross through, and one group
/// a surface painting its guest bytes over them in
/// record order - a seed picture or a sampled
/// reconstruction alike. All die after the fence
/// with the pass; the retained surface images stand.
struct GuestBytePatch {
    scratch: super::HostBuffer,
    groups: Vec<GuestByteGroup>,
    /// A non-plain seed's decode whole: the raw image
    /// the scratch's guest rows land in and the
    /// auxiliary draw decoding them into the picture,
    /// or nothing beside the raw copy the scratch
    /// makes straight into a raw picture.
    decode: Option<GuestTextureConvert>,
    /// The direct seed draw painting the pass's own
    /// samples from the scratch rows whole, where the
    /// seed stands direct; its descriptor set dies
    /// with the pass pool, no framebuffer standing.
    direct: Option<AuxDraw>,
}

/// One byte group's objects: the retained image it
/// reads, its segment entries, and the compute draw
/// painting them into the scratch.
pub(super) struct GuestByteGroup {
    key: super::super::retained::ColourKey,
    entries: super::HostBuffer,
    draw: PatchDraw,
}

/// One pass's auxiliary descriptor pool whole, with
/// the shape it was created at: a finished pass
/// returns it reset to the recorder's held pools, and
/// a later pass spelling the identical shape takes it
/// again instead of creating and destroying a pool a
/// pass a chain. The draw sets stand apart in their
/// retained bundle, never reset.
pub(super) struct GuestDescriptorPool {
    pool: vk::DescriptorPool,
    max_sets: u32,
    sizes: Vec<(i32, u32)>,
}

impl GuestDescriptorPool {
    pub(super) fn destroy(&self, device: &ash::Device) {
        unsafe {
            device.destroy_descriptor_pool(self.pool, None);
        }
    }
}

/// Descriptor pools held reset between passes, past
/// which a returned pool destroys whole.
const GUEST_DESCRIPTOR_POOL_CAP: usize = 16;

/// One pass's draw descriptor sets whole, in their
/// own pool, held between passes at the exact layout
/// sequence they were allocated for: a later pass
/// spelling that sequence binds these again instead
/// of allocating its sets whole, as the proven pooled
/// resources hold their sets across scenes. The last
/// spec written into every binding stands beside the
/// sets, so the pass's one update before recording
/// spells only the bindings whose desired spec moved
/// whole, and a binding standing already as desired
/// is never rewritten a chain. A bundle stands with
/// its pass until the finish fence, the idle or the
/// unsubmitted abort proves nothing submitted names
/// it, so passes recorded beside each other in one
/// chain each take their own bundle and never
/// rewrite a sibling's, and no set is ever updated
/// while submitted work still names it.
pub(super) struct GuestDescriptorSets {
    pool: vk::DescriptorPool,
    layouts: Vec<vk::DescriptorSetLayout>,
    sets: Vec<[vk::DescriptorSet; 4]>,
    /// The spec last written into each binding, in
    /// the order the passes desired them whole: one
    /// entry a binding the layout sequence spells.
    written: Vec<GuestWrittenDescriptor>,
}

/// One descriptor as a bundle last wrote it whole:
/// the set and binding it stands in, its kind, the
/// identity of the object it names and the info
/// spelled for it. A desired write standing equal
/// whole, identity included, already stands in the
/// set and skips; the identity proves the handle
/// names the same living object, where a handle
/// alone could name a recycled one whose descriptor
/// contents the driver spelled for its predecessor.
/// Zero identity - a view dying with its pass, a
/// retained source bound in place - never skips.
#[derive(Clone, Copy, PartialEq)]
struct GuestWrittenDescriptor {
    set: vk::DescriptorSet,
    binding: u32,
    ty: vk::DescriptorType,
    identity: u64,
    info: GuestWrittenInfo,
}

#[derive(Clone, Copy, PartialEq)]
enum GuestWrittenInfo {
    Buffer {
        buffer: vk::Buffer,
        offset: u64,
        range: u64,
    },
    Image {
        sampler: vk::Sampler,
        view: vk::ImageView,
        layout: vk::ImageLayout,
    },
}

impl GuestDescriptorSets {
    pub(super) fn destroy(&self, device: &ash::Device) {
        unsafe {
            device.destroy_descriptor_pool(self.pool, None);
        }
    }
}

/// Draw-set bundles held between passes, and the
/// sets they hold whole, past which the oldest held
/// bundle destroys at a return.
const GUEST_DESCRIPTOR_SET_BUNDLE_CAP: usize = 16;
const GUEST_DESCRIPTOR_SET_CAP: usize = 16384;

/// One pass's draw descriptor writes gathered whole
/// in the recorder's standing scratch: the infos stand
/// owned beside the write specs naming them by place,
/// the flush list beside those, and one update call
/// spells the bindings whose desired spec moved from
/// the bundle's last-written whole before recording,
/// as the proven scene writes its sets in one call,
/// where every draw updated its own sets alone. The lists
/// reserve the pass's exact write count once and stand
/// cleared between passes, so a later pass of the same
/// shape gathers and flushes in the standing capacity
/// whole, where four lists grew from empty and died a
/// pass. Past the scratch cap the lists drop at the
/// pass's end instead of standing, as the held pools
/// beside them cap whole.
#[derive(Default)]
pub(super) struct GuestDescriptorWrites {
    buffers: Vec<vk::DescriptorBufferInfo>,
    images: Vec<vk::DescriptorImageInfo>,
    specs: Vec<GuestDescriptorWrite>,
    writes: Vec<vk::WriteDescriptorSet<'static>>,
    /// Allocation events this pass's lists stood, and
    /// the capacity bytes those events allocated whole:
    /// every growth of a list, priced as it stands.
    allocs: u64,
    bytes: u64,
}

/// Write-list capacity held between passes, past which
/// the scratch drops whole at a pass's end.
const GUEST_DESCRIPTOR_WRITE_SCRATCH_CAP_BYTES: usize = 2 * 1024 * 1024;

/// Push one entry, pricing the allocation where the
/// list grows whole.
fn push_priced<T>(list: &mut Vec<T>, entry: T, allocs: &mut u64, bytes: &mut u64) {
    let stood = list.capacity();
    list.push(entry);
    if list.capacity() != stood {
        *allocs += 1;
        *bytes += (list.capacity() * std::mem::size_of::<T>()) as u64;
    }
}

/// Reserve a list to `needed` entries whole, pricing
/// the one allocation where the standing capacity
/// falls short.
fn reserve_priced<T>(list: &mut Vec<T>, needed: usize, allocs: &mut u64, bytes: &mut u64) {
    if list.capacity() < needed {
        list.reserve_exact(needed - list.len());
        *allocs += 1;
        *bytes += (list.capacity() * std::mem::size_of::<T>()) as u64;
    }
}

/// Object list shells held between passes, and the
/// capacity a held shell may stand at whole, past
/// which a returned shell drops instead of standing:
/// a draw's buffer and texture lists beside the
/// pass's object and pipeline lists, as the held
/// descriptor pools beside them cap whole.
const GUEST_OBJECT_SHELL_CAP: usize = 4096;
const GUEST_OBJECT_SHELL_CAPACITY: usize = 8;
const GUEST_OBJECTS_SHELL_CAP: usize = 8;
const GUEST_OBJECTS_SHELL_CAPACITY: usize = 2048;

/// Patch entry byte capacity held between groups,
/// past which the scratch drops whole at a group's
/// end instead of standing, as the descriptor write
/// scratch beside it caps whole: a whole surface's
/// plane entries reserve exact once and die with
/// their group, never standing megabytes between
/// scenes.
const GUEST_PATCH_ENTRY_SCRATCH_CAP_BYTES: usize = 2 * 1024 * 1024;

/// Texture inner list shells held between passes,
/// and the capacity a held shell may stand at whole
/// a list, past which a returned shell drops
/// instead of standing: a texture's crops at the
/// crop cap whole, its aspect views at the depth
/// and stencil aspects beside them, and its patch
/// and byte groups at the groups a mixed or byte
/// overlay spells beside those, as the object list
/// shells beside them cap whole.
const GUEST_INNER_SHELL_CAP: usize = 512;
const GUEST_CROP_SHELL_CAPACITY: usize = 64;
const GUEST_VIEW_SHELL_CAPACITY: usize = 2;
const GUEST_GROUP_SHELL_CAPACITY: usize = 8;

/// Planning-side plan list shells held between
/// passes, and the capacity a held shell may stand
/// at whole a list, past which a returned shell
/// drops instead of standing: crops at twice the
/// crop cap whole, so the shell a diagonal overlay
/// grew past the cap before refusing stands for
/// its next attempt beside the crops a plan
/// carries, overlay and injection groups at the
/// groups a mixed or byte overlay spells, and
/// segment lists at a whole window's rows beside
/// them, held fewer where each stands wider, as
/// the inner list shells beside them cap whole.
const GUEST_PLAN_SHELL_CAP: usize = 512;
const GUEST_PLAN_CROP_SHELL_CAPACITY: usize = 128;
const GUEST_PLAN_GROUP_SHELL_CAPACITY: usize = 8;
const GUEST_PLAN_SEGMENT_SHELL_CAP: usize = 64;
const GUEST_PLAN_SEGMENT_SHELL_CAPACITY: usize = 4096;
/// Sampler plan list shells beside them: one list a
/// draw stage, held at the chain's whole draw count
/// where a finished chain returns every draw's list
/// at once, each at the declared samplers a stage
/// binds whole, past which a returned shell drops.
const GUEST_TEXTURE_PLAN_SHELL_CAP: usize = 1024;
const GUEST_TEXTURE_PLAN_SHELL_CAPACITY: usize = 32;
/// Serving plan shells beside the plan list shells
/// above: upload copies at a whole chain's levels,
/// proof-less texels held fewer where each stands
/// wider, and the colour and depth source lists a
/// serving names beside its plan whole.
const GUEST_SERVING_TEXEL_SHELL_CAP: usize = 16;
const GUEST_SERVING_TEXEL_SHELL_CAPACITY: usize = 8 * 1024 * 1024;
const GUEST_SERVING_SOURCE_SHELL_CAPACITY: usize = 128;

/// Take one object list shell whole: a returned shell
/// whose standing capacity answers `needed` with no
/// allocation, or a shell reserving that exact count
/// once, priced as it stands, where every draw's
/// buffer and texture lists and every pass's object
/// and pipeline lists grew from empty and died with
/// their draw or pass. The shell stands empty: it
/// returned only where nothing submitted names its
/// contents.
const GUEST_WINDOW_BYTE_SHELL_CAP: usize = 512;
const GUEST_WINDOW_BYTE_SHELL_CAPACITY: usize = 1024 * 1024;
const GUEST_WINDOW_LIST_SHELL_CAP: usize = 2048;
const GUEST_WINDOW_LIST_SHELL_CAPACITY: usize = 64;
const GUEST_WINDOW_CAPTURED_SHELL_CAPACITY: usize = 1024;
const GUEST_WINDOW_FILL_SHELL_CAP: usize = 1024;
const GUEST_WINDOW_FILL_SHELL_CAPACITY: usize = 4096;
const GUEST_SCENE_LIST_SHELL_CAP: usize = 4;
const GUEST_SCENE_LIST_SHELL_CAPACITY: usize = 8192;
const GUEST_TEXEL_SHELL_CAP: usize = 64;
const GUEST_TEXEL_SHELL_CAPACITY: usize = 8 * 1024 * 1024;

fn return_byte_shell(
    pool: &mut Vec<Vec<u8>>,
    shell: Vec<u8>,
    max_shells: usize,
    max_capacity: usize,
) {
    if shell.capacity() > 0 && shell.capacity() <= max_capacity && pool.len() < max_shells {
        pool.push(shell);
    }
}

fn take_shell<T>(
    pool: &mut Vec<Vec<T>>,
    needed: usize,
    allocs: &mut u64,
    bytes: &mut u64,
    reused: &mut u64,
) -> Vec<T> {
    let mut shell = pool.pop().unwrap_or_default();
    debug_assert!(shell.is_empty());
    if needed > 0 {
        if shell.capacity() >= needed {
            *reused += 1;
        } else {
            reserve_priced(&mut shell, needed, allocs, bytes);
        }
    }
    shell
}

/// Return one emptied object list shell to its pool,
/// where the pool and the shell's capacity stand
/// under their caps; past either, or where the shell
/// never allocated, it drops whole.
fn return_shell<T>(
    pool: &mut Vec<Vec<T>>,
    mut shell: Vec<T>,
    max_shells: usize,
    max_capacity: usize,
) {
    shell.clear();
    if shell.capacity() > 0 && shell.capacity() <= max_capacity && pool.len() < max_shells {
        pool.push(shell);
    }
}

/// One write spec as the sharing judgement reads it:
/// the set's place in its draw, binding, kind and
/// contents whole, with an SA or clip bank's identity
/// standing as its arena buffer alone - the bank
/// itself rides the dynamic offset, so two draws
/// naming one arena at one range spell one content
/// however their banks stand apart in it. Every other
/// identity stands whole, so a window buffer, a view
/// or a sampler of another draw never shares.
fn shared_spec_words(
    object: &GuestObjects,
    writes: &GuestDescriptorWrites,
    spec: &GuestDescriptorWrite,
) -> [u64; 7] {
    use ash::vk::Handle as _;
    let place = object
        .sets
        .iter()
        .position(|set| *set == spec.set)
        .unwrap_or(usize::MAX) as u64;
    let bank = spec.binding == 0 && spec.ty == vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC;
    match spec.info {
        GuestDescriptorInfo::Buffer(at) => {
            let info = writes.buffers[at];
            [
                place,
                u64::from(spec.binding),
                spec.ty.as_raw() as u64,
                if bank {
                    info.buffer.as_raw()
                } else {
                    spec.identity
                },
                info.buffer.as_raw(),
                info.range,
                info.offset,
            ]
        }
        GuestDescriptorInfo::Image(at) => {
            let info = writes.images[at];
            [
                place,
                u64::from(spec.binding),
                spec.ty.as_raw() as u64,
                spec.identity,
                info.image_view.as_raw(),
                info.sampler.as_raw(),
                info.image_layout.as_raw() as u64,
            ]
        }
    }
}

/// Point every draw at the first draw's sets where
/// their descriptor contents stand identical whole
/// under one layout, as the build spells beside the
/// call. Groups answer by a hash of the contents
/// whole, verified spec by spec before a set moves,
/// so a collision shares nothing. Answers which draws
/// follow a leader whole: a follower binds the leader's
/// sets, so its own sets bind nowhere and their writes
/// stand undesired beside the leader's.
fn share_guest_sets(
    objects: &mut [GuestObjects],
    writes: &GuestDescriptorWrites,
    spec_ranges: &[(usize, usize)],
    pipelines: &[GuestPipeline],
) -> Vec<bool> {
    use ash::vk::Handle as _;
    let mut leaders: Vec<(u64, usize)> = Vec::new();
    let mut followers = vec![false; objects.len()];
    for at in 0..objects.len() {
        let (start, end) = spec_ranges[at];
        let mut hash = pipelines[objects[at].pipeline].layout.as_raw();
        for spec in &writes.specs[start..end] {
            for word in shared_spec_words(&objects[at], writes, spec) {
                hash ^= word.wrapping_add(0x9e37_79b9_7f4a_7c15);
                hash = hash.rotate_left(13).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            }
        }
        let leader = leaders.iter().find(|&&(held, leader)| {
            held == hash && {
                let (held_start, held_end) = spec_ranges[leader];
                pipelines[objects[leader].pipeline].layout == pipelines[objects[at].pipeline].layout
                    && held_end - held_start == end - start
                    && writes.specs[held_start..held_end]
                        .iter()
                        .zip(&writes.specs[start..end])
                        .all(|(held, spec)| {
                            shared_spec_words(&objects[leader], writes, held)
                                == shared_spec_words(&objects[at], writes, spec)
                        })
            }
        });
        match leader {
            Some(&(_, leader)) => {
                objects[at].sets = objects[leader].sets;
                followers[at] = true;
            }
            None => leaders.push((hash, at)),
        }
    }
    followers
}

#[derive(Clone, Copy)]
struct GuestDescriptorWrite {
    set: vk::DescriptorSet,
    binding: u32,
    ty: vk::DescriptorType,
    identity: u64,
    info: GuestDescriptorInfo,
}

#[derive(Clone, Copy)]
enum GuestDescriptorInfo {
    Buffer(usize),
    Image(usize),
}

impl GuestDescriptorWrites {
    /// Stand empty for the next pass, capacity and the
    /// pass's own pricing reset whole.
    fn clear(&mut self) {
        self.buffers.clear();
        self.images.clear();
        self.specs.clear();
        self.writes.clear();
        self.allocs = 0;
        self.bytes = 0;
    }

    /// Keep only the leader draws' specs whole, in draw
    /// order: a follower binds its leader's sets, so its
    /// own specs name sets no draw binds, and spelling
    /// them priced the flush's standing search and the
    /// driver's update a whole write a binding for
    /// descriptors nothing reads. The infos the kept
    /// specs name by place stand unmoved beside them,
    /// and a follower set a later pass leads with
    /// spells its writes then, its standing entry
    /// naming whatever it last truly wrote.
    fn keep_leader_specs(&mut self, ranges: &[(usize, usize)], followers: &[bool]) {
        let mut kept = 0usize;
        for (&(start, end), &follower) in ranges.iter().zip(followers) {
            if follower {
                continue;
            }
            for at in start..end {
                self.specs[kept] = self.specs[at];
                kept += 1;
            }
        }
        self.specs.truncate(kept);
    }

    /// Capacity bytes the four lists stand at whole.
    fn capacity_bytes(&self) -> usize {
        self.buffers.capacity() * std::mem::size_of::<vk::DescriptorBufferInfo>()
            + self.images.capacity() * std::mem::size_of::<vk::DescriptorImageInfo>()
            + self.specs.capacity() * std::mem::size_of::<GuestDescriptorWrite>()
            + self.writes.capacity() * std::mem::size_of::<vk::WriteDescriptorSet>()
    }

    /// Reserve the exact writes `plan` gathers whole:
    /// a buffer write a non-empty SA bank and the clip
    /// block a draw, a window write a window standing,
    /// an image write a destination reader and the
    /// sampler pair a texture, the specs and the flush
    /// list spelling their sum beside them. The count
    /// is the gather's own, so no list grows past it.
    fn reserve_for(&mut self, plan: &GuestScenePlan) {
        let mut buffers = 0usize;
        let mut images = 0usize;
        for draw in &plan.draws {
            buffers += usize::from(!draw.vert_sa.is_empty())
                + usize::from(!draw.frag_sa.is_empty())
                + 1
                + usize::from(draw.vert_window.is_some())
                + usize::from(draw.frag_window.is_some());
            images += usize::from(draw.needs_dest)
                + 2 * (draw.fragment_textures.len() + draw.vertex_textures.len());
        }
        reserve_priced(
            &mut self.buffers,
            buffers,
            &mut self.allocs,
            &mut self.bytes,
        );
        reserve_priced(&mut self.images, images, &mut self.allocs, &mut self.bytes);
        reserve_priced(
            &mut self.specs,
            buffers + images,
            &mut self.allocs,
            &mut self.bytes,
        );
        reserve_priced(
            &mut self.writes,
            buffers + images,
            &mut self.allocs,
            &mut self.bytes,
        );
    }

    fn buffer(
        &mut self,
        set: vk::DescriptorSet,
        binding: u32,
        ty: vk::DescriptorType,
        identity: u64,
        info: vk::DescriptorBufferInfo,
    ) {
        let spec = GuestDescriptorWrite {
            set,
            binding,
            ty,
            identity,
            info: GuestDescriptorInfo::Buffer(self.buffers.len()),
        };
        push_priced(&mut self.specs, spec, &mut self.allocs, &mut self.bytes);
        push_priced(&mut self.buffers, info, &mut self.allocs, &mut self.bytes);
    }

    fn image(
        &mut self,
        set: vk::DescriptorSet,
        binding: u32,
        ty: vk::DescriptorType,
        identity: u64,
        info: vk::DescriptorImageInfo,
    ) {
        let spec = GuestDescriptorWrite {
            set,
            binding,
            ty,
            identity,
            info: GuestDescriptorInfo::Image(self.images.len()),
        };
        push_priced(&mut self.specs, spec, &mut self.allocs, &mut self.bytes);
        push_priced(&mut self.images, info, &mut self.allocs, &mut self.bytes);
    }

    /// Spell the gathered writes the bundle does not
    /// already stand spelling whole and update the
    /// sets in one call, the bundle's last-written
    /// specs moving to the desired ones beside it;
    /// answers whether a call stood and the desired,
    /// written and skipped counts whole. The caller
    /// proved the bundle names no submitted work: it
    /// left the held bundles when its pass took it and
    /// returns only past that pass's fence, so neither
    /// a written nor a skipped binding is ever touched
    /// under a submission. A skipped binding's object
    /// stands held by this pass or its caches until
    /// the fence, as a written one's does, its
    /// identity proving the standing descriptor names
    /// that same object. The flush list stands in the
    /// scratch beside the infos its writes name by
    /// place, cleared at the pass's end before either
    /// moves.
    fn flush(
        &mut self,
        device: &ash::Device,
        written: Option<&mut Vec<GuestWrittenDescriptor>>,
    ) -> (bool, u64, u64, u64) {
        if self.specs.is_empty() {
            return (false, 0, 0, 0);
        }
        let desired = self.specs.len() as u64;
        let mut spelled = 0u64;
        let mut skipped = 0u64;
        self.writes.clear();
        let mut written = written;
        if let Some(written) = written.as_deref_mut() {
            reserve_priced(written, self.specs.len(), &mut self.allocs, &mut self.bytes);
        }
        for at in 0..self.specs.len() {
            let spec = &self.specs[at];
            let standing = GuestWrittenDescriptor {
                set: spec.set,
                binding: spec.binding,
                ty: spec.ty,
                identity: spec.identity,
                info: match spec.info {
                    GuestDescriptorInfo::Buffer(info) => {
                        let info = self.buffers[info];
                        GuestWrittenInfo::Buffer {
                            buffer: info.buffer,
                            offset: info.offset,
                            range: info.range,
                        }
                    }
                    GuestDescriptorInfo::Image(info) => {
                        let info = self.images[info];
                        GuestWrittenInfo::Image {
                            sampler: info.sampler,
                            view: info.image_view,
                            layout: info.image_layout,
                        }
                    }
                },
            };
            // The desired order stands as the bundle
            // last desired it where the layout sequence
            // stands, so the entry at this place answers
            // whole; a moved order searches by set and
            // binding instead of trusting the place.
            let held = written.as_deref_mut().and_then(|written| {
                let place = if written.get(at).is_some_and(|held| {
                    held.set == standing.set && held.binding == standing.binding
                }) {
                    Some(at)
                } else {
                    written.iter().position(|held| {
                        held.set == standing.set && held.binding == standing.binding
                    })
                };
                place.map(|place| (written, place))
            });
            if standing.identity != 0
                && held
                    .as_ref()
                    .is_some_and(|(written, place)| written[*place] == standing)
            {
                skipped += 1;
                continue;
            }
            // The write names an info in this scratch by
            // place; both stand until the clear past the
            // update call below, and neither list moves
            // between the spelling and that call, so the
            // place stands whole for the call reading it.
            let mut write = vk::WriteDescriptorSet::default();
            write.dst_set = standing.set;
            write.dst_binding = standing.binding;
            write.descriptor_count = 1;
            write.descriptor_type = standing.ty;
            match self.specs[at].info {
                GuestDescriptorInfo::Buffer(info) => {
                    write.p_buffer_info = &self.buffers[info];
                }
                GuestDescriptorInfo::Image(info) => {
                    write.p_image_info = &self.images[info];
                }
            }
            push_priced(&mut self.writes, write, &mut self.allocs, &mut self.bytes);
            spelled += 1;
            if let Some((written, place)) = held {
                written[place] = standing;
            } else if let Some(written) = written.as_deref_mut() {
                push_priced(written, standing, &mut self.allocs, &mut self.bytes);
            }
        }
        if self.writes.is_empty() {
            return (false, desired, spelled, skipped);
        }
        unsafe {
            device.update_descriptor_sets(&self.writes, &[]);
        }
        (true, desired, spelled, skipped)
    }
}

/// One guest submission standing whole and not yet
/// finished: every pass it carried, with its plan,
/// attachments and per-draw objects, stands until the
/// finish fence, because the submission may still read
/// every one of them. A chain's passes commit their
/// retained surfaces as they record (retirements in
/// the graveyard), so its predicted final image
/// presents queued behind the one submission; a
/// synchronous single scene commits at its finish,
/// after the fence, as before. Dropping a flight
/// unfinished strands the command pairs, so the finish
/// is owed on every path.
struct GuestPassFlight {
    plan: GuestScenePlan,
    attachments: GuestAttachments,
    objects: Vec<GuestObjects>,
    /// The pass body arenas every draw's SA banks,
    /// clip block and geometry stand in, held whole
    /// until the fence that names them drains.
    arenas: Vec<super::HostBuffer>,
    seed_patch: Option<GuestBytePatch>,
    pool: GuestDescriptorPool,
    /// This pass's draw sets whole, held for a later
    /// pass of the same layout sequence once this
    /// pass finishes; `None` where it drew nothing.
    sets: Option<GuestDescriptorSets>,
    /// This pass's own command pair where a chain
    /// recorded it beside its sibling passes; `None`
    /// where the recorder's standing pair recorded a
    /// single scene.
    buffers: Option<(vk::CommandBuffer, vk::CommandBuffer)>,
    committed: bool,
}

pub struct GuestFlight {
    passes: Vec<GuestPassFlight>,
    /// The servings the submission built or bound,
    /// carried to its finish: owned ones pool across
    /// chains there, the rest die with their passes.
    servings: Vec<GuestServing>,
}

/// One guest chain standing recorded pass by pass, not
/// yet submitted: each pass recorded into its own
/// command pair and committed its retained surfaces
/// with retirements in the graveyard, so the next pass
/// planned against the store exactly as it did when
/// every pass fenced alone. The chain's one submission
/// carries every pair in guest order behind one fence;
/// aborting it destroys the recorded work unsubmitted.
/// The retained servings its passes built stand beside
/// them whole, so a later pass naming the same plan
/// binds the first pass's image where its sources
/// stand unchanged; the views themselves die with the
/// pass objects that built them, after the one fence,
/// so no serving outlives the chain that built it.
pub struct GuestChainRecording {
    passes: Vec<GuestPassFlight>,
    servings: Vec<GuestServing>,
    body: GuestBodyMemo,
}

fn address_mode(mode: AddressMode) -> vk::SamplerAddressMode {
    match mode {
        AddressMode::Repeat => vk::SamplerAddressMode::REPEAT,
        AddressMode::MirroredRepeat => vk::SamplerAddressMode::MIRRORED_REPEAT,
        AddressMode::ClampToEdge => vk::SamplerAddressMode::CLAMP_TO_EDGE,
        AddressMode::MirrorClampToEdge => vk::SamplerAddressMode::MIRROR_CLAMP_TO_EDGE,
        AddressMode::ClampToBorder => vk::SamplerAddressMode::CLAMP_TO_BORDER,
    }
}

/// One chain's GPU milliseconds from its bracketing
/// stamps whole, at the submitting family's valid
/// bits: bits past them spell nothing the family
/// named, and the counter wraps at them, so the
/// difference masks to them before the period
/// prices it. Zero bits spell no stamp and price
/// nothing.
fn timestamp_delta_ms(start: u64, end: u64, valid_bits: u32, period_ns: f32) -> f64 {
    if valid_bits == 0 || period_ns <= 0.0 || !period_ns.is_finite() {
        return 0.0;
    }
    let mask = if valid_bits >= 64 {
        u64::MAX
    } else {
        (1u64 << valid_bits) - 1
    };
    let ticks = end.wrapping_sub(start) & mask;
    ticks as f64 * f64::from(period_ns) / 1_000_000.0
}

impl Recorder {
    /// Whether this device fetches one judged format
    /// from a vertex buffer; where it cannot, the layout
    /// judgement keeps the repacked lane instead.
    pub(crate) fn vertex_fetchable(&self, format: FetchFormat) -> bool {
        let Some(vk_format) = vertex_format(format) else {
            return false;
        };
        unsafe {
            self.instance
                .get_physical_device_format_properties(self.physical, vk_format)
        }
        .buffer_features
        .contains(vk::FormatFeatureFlags::VERTEX_BUFFER)
    }

    /// Guest pipelines held in the cache, for the log and
    /// the speed shape: a repeated scene must not rebuild.
    pub fn guest_pipelines_cached(&self) -> usize {
        self.guest_pipelines.len()
    }

    /// Evict the pipeline cache's coldest entries down
    /// to three quarters of its soft cap where it
    /// stands past that cap and no recorded work names
    /// them: at a chain's open before its first pass
    /// records, or a single scene's submit before its
    /// draws build. Never whole, and never while a
    /// scene or chain builds, where a built draw names
    /// its pipeline by place and recorded pairs name
    /// the handles themselves. The shared layouts
    /// stand: eviction destroys the pipeline alone.
    fn evict_guest_pipelines_over_cap(&mut self) {
        if self.guest_pipelines.len() < MAX_GUEST_PIPELINES {
            return;
        }
        let evict = self.guest_pipelines.len() - MAX_GUEST_PIPELINES * 3 / 4;
        let mut order: Vec<usize> = (0..self.guest_pipelines.len()).collect();
        order.sort_by_key(|&at| self.guest_pipelines[at].last_used);
        let doomed: Vec<usize> = order[..evict].to_vec();
        let mut kept = Vec::with_capacity(self.guest_pipelines.len() - evict);
        for (at, entry) in self.guest_pipelines.drain(..).enumerate() {
            if doomed.contains(&at) {
                unsafe { self.device.destroy_pipeline(entry.pipeline, None) };
            } else {
                kept.push(entry);
            }
        }
        self.guest_pipelines = kept;
        // The kept entries renumbered whole, so their
        // bucket chains stand rebuilt beside the
        // places they now hold.
        self.guest_pipeline_index.clear();
        for at in 0..self.guest_pipelines.len() {
            let mix = self.guest_pipelines[at].mix;
            self.guest_pipelines[at].next = self.guest_pipeline_index.insert(mix, at);
        }
        self.guest_pipeline_evicted += evict as u64;
    }

    /// Descriptor pool and draw-set counts whole, for
    /// the summary line: pools held, created and
    /// reused, the draw-set allocation and update
    /// calls, the draw-set bundles and sets held,
    /// reused and allocated whole, the write lists'
    /// allocation events, allocated capacity bytes and
    /// passes a standing capacity answered whole, and
    /// the descriptor writes desired, written and
    /// skipped whole beside them.
    pub(crate) fn guest_descriptor_summary(
        &self,
    ) -> (
        usize,
        u64,
        u64,
        u64,
        u64,
        usize,
        usize,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
    ) {
        (
            self.guest_desc_pools.len(),
            self.guest_desc_pools_created,
            self.guest_desc_pools_reused,
            self.guest_desc_set_allocs,
            self.guest_desc_set_updates,
            self.guest_desc_sets.len(),
            self.guest_desc_sets
                .iter()
                .map(|held| held.layouts.len())
                .sum(),
            self.guest_desc_sets_reused,
            self.guest_desc_sets_allocated,
            self.guest_desc_write_allocs,
            self.guest_desc_write_bytes,
            self.guest_desc_write_reused,
            self.guest_desc_writes_desired,
            self.guest_desc_writes_written,
            self.guest_desc_writes_skipped,
        )
    }

    /// Per-draw object list counts whole, for the
    /// summary line: the buffer, texture, object and
    /// layout lists' allocation events, allocated
    /// capacity bytes and takes a standing capacity
    /// answered with no allocation beside it.
    pub(crate) fn guest_object_summary(&self) -> (u64, u64, u64) {
        (
            self.guest_object_allocs,
            self.guest_object_bytes,
            self.guest_object_reused,
        )
    }

    /// Per-pass list counts whole, for the summary
    /// line: the pipeline list, the draw pool sizes
    /// and the auxiliary pool shape's allocation
    /// events, allocated capacity bytes and takes a
    /// standing capacity or an in-place comparison
    /// answered with no allocation beside it.
    pub(crate) fn guest_pass_list_summary(&self) -> (u64, u64, u64) {
        (
            self.guest_pass_list_allocs,
            self.guest_pass_list_bytes,
            self.guest_pass_list_reused,
        )
    }

    /// Patch entry byte counts whole, for the summary
    /// line: the plane and byte groups' entry bytes'
    /// allocation events, allocated capacity bytes and
    /// groups a standing capacity answered with no
    /// allocation beside it.
    pub(crate) fn guest_patch_entry_summary(&self) -> (u64, u64, u64) {
        (
            self.guest_patch_entry_allocs,
            self.guest_patch_entry_bytes,
            self.guest_patch_entry_reused,
        )
    }

    /// Texture inner list counts whole, for the
    /// summary line: the crops, aspect views and
    /// patch and byte group lists' allocation
    /// events, allocated capacity bytes and takes a
    /// standing capacity answered with no allocation
    /// beside it.
    pub(crate) fn guest_inner_list_summary(&self) -> (u64, u64, u64) {
        (
            self.guest_inner_list_allocs,
            self.guest_inner_list_bytes,
            self.guest_inner_list_reused,
        )
    }

    /// Planning-side plan list counts whole, for the
    /// summary line: the crop, group, injection and
    /// segment lists guest planning stands, their
    /// allocation events, allocated capacity bytes
    /// and takes a standing capacity answered with
    /// no allocation beside it. The extraction
    /// judgement's overlay lists stand in these same
    /// shells, counted in the summary's overlay
    /// counts beside them; the mixed judgement's
    /// inner lists and the row and cover temporaries
    /// beside them stand in their own counts whole.
    pub(crate) fn guest_plan_list_summary(&self) -> (u64, u64, u64) {
        (
            self.guest_plan_list_allocs,
            self.guest_plan_list_bytes,
            self.guest_plan_list_reused,
        )
    }

    /// Sampler plan list counts whole, for the
    /// summary line: each draw stage's texture list
    /// in its pooled shell, their allocation events,
    /// allocated capacity bytes and takes a standing
    /// capacity answered with no allocation beside
    /// it, counted apart from the plan lists inside
    /// each texture whole.
    pub(crate) fn guest_sampler_list_summary(&self) -> (u64, u64, u64) {
        (
            self.guest_sampler_list_allocs,
            self.guest_sampler_list_bytes,
            self.guest_sampler_list_reused,
        )
    }

    /// Price one planning fill whole: the allocation
    /// events and capacity bytes its pushes and
    /// reserves stood, and the lists a standing
    /// shell answered with no growth beside them.
    pub(crate) fn note_plan_list_pricing(&mut self, allocs: u64, bytes: u64, reused: u64) {
        self.guest_plan_list_allocs += allocs;
        self.guest_plan_list_bytes += bytes;
        self.guest_plan_list_reused += reused;
    }

    /// Serving and staged plan clone counts whole,
    /// for the summary line: the lists a held serving
    /// key or a staged skeleton stands in pooled
    /// shells, their allocation events, allocated
    /// capacity bytes and takes a standing capacity
    /// answered with no allocation beside it. The
    /// texels a proof spells drop from the key whole
    /// and stand in no count beside it.
    pub(crate) fn guest_serving_plan_summary(&self) -> (u64, u64, u64) {
        (
            self.guest_serving_plan_allocs,
            self.guest_serving_plan_bytes,
            self.guest_serving_plan_reused,
        )
    }

    /// Row and cover temporary counts whole, for the
    /// summary line: the covered shell's and any
    /// cover fallback's allocation events, allocated
    /// capacity bytes and takes the standing shell
    /// answered with no allocation beside it, the row
    /// sets themselves generating where walked.
    pub(crate) fn guest_row_cover_summary(&self) -> (u64, u64, u64) {
        (
            self.guest_row_cover_allocs,
            self.guest_row_cover_bytes,
            self.guest_row_cover_reused,
        )
    }

    /// Price one row and cover judgement whole, as
    /// [`Self::note_plan_list_pricing`] spells.
    pub(crate) fn note_row_cover_pricing(&mut self, allocs: u64, bytes: u64, reused: u64) {
        self.guest_row_cover_allocs += allocs;
        self.guest_row_cover_bytes += bytes;
        self.guest_row_cover_reused += reused;
    }

    pub(crate) fn guest_scene_list_summary(&self) -> (u64, u64, u64) {
        (
            self.guest_scene_list_allocs,
            self.guest_scene_list_bytes,
            self.guest_scene_list_reused,
        )
    }

    /// Window block and list counts whole, as
    /// [`Self::guest_geometry_summary`] spells: the
    /// packed blocks and placements, fill lists and
    /// captured lists guest planning stands in pooled
    /// shells, priced only where a program declares
    /// memory windows.
    pub(crate) fn guest_window_list_summary(&self) -> (u64, u64, u64) {
        (
            self.guest_window_list_allocs,
            self.guest_window_list_bytes,
            self.guest_window_list_reused,
        )
    }

    /// Price one window judgement whole, as
    /// [`Self::note_plan_list_pricing`] spells.
    pub(crate) fn note_window_list_pricing(&mut self, pricing: PlanListPricing) {
        self.guest_window_list_allocs += pricing.allocs;
        self.guest_window_list_bytes += pricing.bytes;
        self.guest_window_list_reused += pricing.reused;
    }

    /// The window shells one stage's judgement stands
    /// in whole: the widest standing block, placement,
    /// address and placed shells beside each other,
    /// priced where the judgement fills them.
    pub(crate) fn take_window_shells(&mut self) -> WindowShells {
        WindowShells {
            bytes: Self::take_widest_shell(&mut self.guest_window_byte_shells),
            data: Self::take_widest_shell(&mut self.guest_window_data_shells),
            addrs: Self::take_widest_shell(&mut self.guest_window_addr_shells),
            placed: Self::take_widest_shell(&mut self.guest_window_placed_shells),
        }
    }

    /// Return the window shells a judgement spent or
    /// a refusal left whole, each under its caps; the
    /// block and placements a judged plan carries
    /// return at its reclaim beside them.
    pub(crate) fn return_window_shells(&mut self, shells: WindowShells) {
        return_byte_shell(
            &mut self.guest_window_byte_shells,
            shells.bytes,
            GUEST_WINDOW_BYTE_SHELL_CAP,
            GUEST_WINDOW_BYTE_SHELL_CAPACITY,
        );
        return_shell(
            &mut self.guest_window_data_shells,
            shells.data,
            GUEST_WINDOW_LIST_SHELL_CAP,
            GUEST_WINDOW_LIST_SHELL_CAPACITY,
        );
        return_shell(
            &mut self.guest_window_addr_shells,
            shells.addrs,
            GUEST_WINDOW_LIST_SHELL_CAP,
            GUEST_WINDOW_LIST_SHELL_CAPACITY,
        );
        return_shell(
            &mut self.guest_window_placed_shells,
            shells.placed,
            GUEST_WINDOW_LIST_SHELL_CAP,
            GUEST_WINDOW_LIST_SHELL_CAPACITY,
        );
    }

    /// One empty fill list shell whole, as
    /// [`Self::take_attribute_shell`] spells; its
    /// count stands unknown where planning takes it,
    /// so the widest standing shell answers first and
    /// its pushes price beside it.
    pub(crate) fn take_window_fill_shell(&mut self) -> Vec<GuestWindowFill> {
        let shell = Self::take_widest_shell(&mut self.guest_window_fill_shells);
        debug_assert!(shell.is_empty());
        if shell.capacity() > 0 {
            self.guest_window_list_reused += 1;
        }
        shell
    }

    /// One empty captured fill list shell whole at
    /// `needed` windows, as
    /// [`Self::take_attribute_shell`] spells; no
    /// captured window stands in no shell beside it.
    pub(crate) fn take_window_outer_shell(
        &mut self,
        needed: usize,
    ) -> Vec<Vec<(ColourKey, FillCopy)>> {
        if needed == 0 {
            return Vec::new();
        }
        take_shell(
            &mut self.guest_window_outer_shells,
            needed,
            &mut self.guest_window_list_allocs,
            &mut self.guest_window_list_bytes,
            &mut self.guest_window_list_reused,
        )
    }

    /// One empty captured copy list shell whole, as
    /// [`Self::take_window_fill_shell`] spells.
    pub(crate) fn take_window_captured_shell(&mut self) -> Vec<(ColourKey, FillCopy)> {
        let shell = Self::take_widest_shell(&mut self.guest_window_captured_shells);
        debug_assert!(shell.is_empty());
        if shell.capacity() > 0 {
            self.guest_window_list_reused += 1;
        }
        shell
    }

    /// Return the captured fill lists planning spent
    /// whole, their inner shells beside the outer
    /// under their caps, beside a refusal planning
    /// named beside them.
    pub(crate) fn return_window_outer_shell(&mut self, mut shell: Vec<Vec<(ColourKey, FillCopy)>>) {
        for inner in shell.drain(..) {
            return_shell(
                &mut self.guest_window_captured_shells,
                inner,
                GUEST_WINDOW_LIST_SHELL_CAP,
                GUEST_WINDOW_CAPTURED_SHELL_CAPACITY,
            );
        }
        return_shell(
            &mut self.guest_window_outer_shells,
            shell,
            GUEST_WINDOW_LIST_SHELL_CAP,
            GUEST_WINDOW_LIST_SHELL_CAPACITY,
        );
    }

    /// One empty address list shell whole at `needed`
    /// windows, as [`Self::take_window_outer_shell`]
    /// spells.
    pub(crate) fn take_window_addr_shell(&mut self, needed: usize) -> Vec<u32> {
        if needed == 0 {
            return Vec::new();
        }
        take_shell(
            &mut self.guest_window_addr_shells,
            needed,
            &mut self.guest_window_list_allocs,
            &mut self.guest_window_list_bytes,
            &mut self.guest_window_list_reused,
        )
    }

    /// Return one spent address list shell whole,
    /// under its caps.
    pub(crate) fn return_window_addr_shell(&mut self, shell: Vec<u32>) {
        return_shell(
            &mut self.guest_window_addr_shells,
            shell,
            GUEST_WINDOW_LIST_SHELL_CAP,
            GUEST_WINDOW_LIST_SHELL_CAPACITY,
        );
    }

    /// One empty judgement list shell whole at
    /// `needed` draws, as
    /// [`Self::take_attribute_shell`] spells; a pass
    /// rasterising nothing stands in no shell
    /// beside it.
    pub(crate) fn take_judgement_list_shell(
        &mut self,
        needed: usize,
    ) -> Vec<Option<LinkedJudgement>> {
        if needed == 0 {
            return Vec::new();
        }
        take_shell(
            &mut self.guest_judgement_shells,
            needed,
            &mut self.guest_scene_list_allocs,
            &mut self.guest_scene_list_bytes,
            &mut self.guest_scene_list_reused,
        )
    }

    /// Return one spent judgement list shell whole,
    /// under its caps.
    pub(crate) fn return_judgement_list_shell(&mut self, shell: Vec<Option<LinkedJudgement>>) {
        return_shell(
            &mut self.guest_judgement_shells,
            shell,
            GUEST_SCENE_LIST_SHELL_CAP,
            GUEST_SCENE_LIST_SHELL_CAPACITY,
        );
    }

    /// One empty answer list shell whole at
    /// `needed` draws, as
    /// [`Self::take_judgement_list_shell`] spells.
    pub(crate) fn take_answer_list_shell(&mut self, needed: usize) -> Vec<Option<DestAnswer>> {
        if needed == 0 {
            return Vec::new();
        }
        take_shell(
            &mut self.guest_answer_shells,
            needed,
            &mut self.guest_scene_list_allocs,
            &mut self.guest_scene_list_bytes,
            &mut self.guest_scene_list_reused,
        )
    }

    /// Return one spent answer list shell whole,
    /// under its caps.
    pub(crate) fn return_answer_list_shell(&mut self, shell: Vec<Option<DestAnswer>>) {
        return_shell(
            &mut self.guest_answer_shells,
            shell,
            GUEST_SCENE_LIST_SHELL_CAP,
            GUEST_SCENE_LIST_SHELL_CAPACITY,
        );
    }

    /// One empty dual list shell whole at `needed`
    /// draws, as [`Self::take_judgement_list_shell`]
    /// spells.
    pub(crate) fn take_dual_list_shell(&mut self, needed: usize) -> Vec<bool> {
        if needed == 0 {
            return Vec::new();
        }
        take_shell(
            &mut self.guest_dual_shells,
            needed,
            &mut self.guest_scene_list_allocs,
            &mut self.guest_scene_list_bytes,
            &mut self.guest_scene_list_reused,
        )
    }

    /// Return one spent dual list shell whole,
    /// under its caps.
    pub(crate) fn return_dual_list_shell(&mut self, shell: Vec<bool>) {
        return_shell(
            &mut self.guest_dual_shells,
            shell,
            GUEST_SCENE_LIST_SHELL_CAP,
            GUEST_SCENE_LIST_SHELL_CAPACITY,
        );
    }

    /// One empty written list shell whole at
    /// `needed` draws, as
    /// [`Self::take_judgement_list_shell`] spells.
    pub(crate) fn take_written_list_shell(&mut self, needed: usize) -> Vec<(f32, f32, f32, f32)> {
        if needed == 0 {
            return Vec::new();
        }
        take_shell(
            &mut self.guest_written_shells,
            needed,
            &mut self.guest_scene_list_allocs,
            &mut self.guest_scene_list_bytes,
            &mut self.guest_scene_list_reused,
        )
    }

    /// Return one spent written list shell whole,
    /// under its caps.
    pub(crate) fn return_written_list_shell(&mut self, shell: Vec<(f32, f32, f32, f32)>) {
        return_shell(
            &mut self.guest_written_shells,
            shell,
            GUEST_SCENE_LIST_SHELL_CAP,
            GUEST_SCENE_LIST_SHELL_CAPACITY,
        );
    }


    pub(crate) fn guest_texel_summary(&self) -> (u64, u64, u64) {
        (
            self.guest_texel_allocs,
            self.guest_texel_bytes,
            self.guest_texel_reused,
        )
    }

    pub(crate) fn take_texel_shell(&mut self, needed: usize) -> Vec<u8> {
        if needed == 0 {
            return Vec::new();
        }
        let fit = self
            .guest_texel_shells
            .iter()
            .enumerate()
            .filter(|(_, shell)| shell.capacity() >= needed)
            .min_by_key(|(_, shell)| shell.capacity())
            .map(|(at, _)| at);
        let mut shell = match fit {
            Some(at) => {
                self.guest_texel_reused += 1;
                self.guest_texel_shells.swap_remove(at)
            }
            None => {
                let mut shell = Self::take_widest_shell(&mut self.guest_texel_shells);
                shell.clear();
                reserve_priced(
                    &mut shell,
                    needed,
                    &mut self.guest_texel_allocs,
                    &mut self.guest_texel_bytes,
                );
                shell
            }
        };
        shell.resize(needed, 0);
        shell
    }

    /// The standing covered-interval shell whole,
    /// lent to one coverage judgement and returned
    /// empty beside it.
    pub(crate) fn take_row_cover_scratch(&mut self) -> RowCoverScratch {
        std::mem::take(&mut self.guest_row_cover_scratch)
    }

    /// Return the emptied covered-interval shell to
    /// stand between judgements whole.
    pub(crate) fn return_row_cover_scratch(&mut self, scratch: RowCoverScratch) {
        self.guest_row_cover_scratch = scratch;
    }

    /// The widest standing shell in one plan list
    /// pool whole: a fill's count stands unknown
    /// where it takes its shell, so the widest
    /// capacity answers first and a refused crop
    /// attempt's grown shell stands for its next
    /// attempt instead of under the small shells a
    /// window returned beside it.
    fn take_widest_shell<T>(pool: &mut Vec<Vec<T>>) -> Vec<T> {
        let Some(at) = pool
            .iter()
            .enumerate()
            .max_by_key(|(_, shell)| shell.capacity())
            .map(|(at, _)| at)
        else {
            return Vec::new();
        };
        pool.swap_remove(at)
    }

    /// One empty plan crop shell whole: a returned
    /// shell where one stands, a fresh empty list
    /// where none does, priced by its fill.
    pub(crate) fn take_plan_crop_shell(&mut self) -> Vec<GuestTextureCrop> {
        let shell = Self::take_widest_shell(&mut self.guest_plan_crop_shells);
        debug_assert!(shell.is_empty());
        shell
    }

    /// Return one emptied plan crop shell whole,
    /// under its caps.
    pub(crate) fn return_plan_crop_shell(&mut self, shell: Vec<GuestTextureCrop>) {
        return_shell(
            &mut self.guest_plan_crop_shells,
            shell,
            GUEST_PLAN_SHELL_CAP,
            GUEST_PLAN_CROP_SHELL_CAPACITY,
        );
    }

    /// One empty sampler plan list shell whole at
    /// `needed` declared samplers: a returned shell
    /// whose standing capacity answers with no
    /// allocation, or one exact reserve priced beside
    /// the sampler list counts, where every draw stage
    /// allocated its texture list afresh and dropped
    /// it with the pass. The shell stands empty: it
    /// returned only where nothing submitted names
    /// its contents. The pool pops whole instead of
    /// taking the widest shell, as a chain returns a
    /// list a draw and a widest scan a take would
    /// price the pool a draw beside the allocation
    /// it saves.
    pub(crate) fn take_texture_plan_shell(
        &mut self,
        needed: usize,
    ) -> Vec<GuestTexturePlan> {
        take_shell(
            &mut self.guest_texture_plan_shells,
            needed,
            &mut self.guest_sampler_list_allocs,
            &mut self.guest_sampler_list_bytes,
            &mut self.guest_sampler_list_reused,
        )
    }

    /// Return one emptied sampler plan list shell
    /// whole, under its caps; its textures' own
    /// lists return beside it first.
    pub(crate) fn return_texture_plan_shell(&mut self, shell: Vec<GuestTexturePlan>) {
        return_shell(
            &mut self.guest_texture_plan_shells,
            shell,
            GUEST_TEXTURE_PLAN_SHELL_CAP,
            GUEST_TEXTURE_PLAN_SHELL_CAPACITY,
        );
    }

    /// One empty plan byte-group shell whole, as
    /// [`Self::take_plan_crop_shell`] spells.
    pub(crate) fn take_plan_group_shell(&mut self) -> Vec<GuestSeedBytes> {
        let shell = Self::take_widest_shell(&mut self.guest_plan_group_shells);
        debug_assert!(shell.is_empty());
        shell
    }

    /// Return one emptied plan byte-group shell
    /// whole, under its caps; its groups' segment
    /// shells return beside it first.
    pub(crate) fn return_plan_group_shell(&mut self, mut shell: Vec<GuestSeedBytes>) {
        for group in shell.drain(..) {
            self.return_plan_segment_shell(group.segments);
        }
        return_shell(
            &mut self.guest_plan_group_shells,
            shell,
            GUEST_PLAN_SHELL_CAP,
            GUEST_PLAN_GROUP_SHELL_CAPACITY,
        );
    }

    /// One empty plan injection shell whole, as
    /// [`Self::take_plan_crop_shell`] spells.
    pub(crate) fn take_plan_injection_shell(&mut self) -> Vec<GuestPlaneInjection> {
        let shell = Self::take_widest_shell(&mut self.guest_plan_injection_shells);
        debug_assert!(shell.is_empty());
        shell
    }

    /// Return one emptied plan injection shell
    /// whole, under its caps; its injections'
    /// segment shells return beside it first.
    pub(crate) fn return_plan_injection_shell(&mut self, mut shell: Vec<GuestPlaneInjection>) {
        for injection in shell.drain(..) {
            self.return_plan_segment_shell(injection.segments);
        }
        return_shell(
            &mut self.guest_plan_injection_shells,
            shell,
            GUEST_PLAN_SHELL_CAP,
            GUEST_PLAN_GROUP_SHELL_CAPACITY,
        );
    }

    /// One empty plan segment shell whole, as
    /// [`Self::take_plan_crop_shell`] spells.
    pub(crate) fn take_plan_segment_shell(&mut self) -> Vec<(usize, usize, usize)> {
        let shell = Self::take_widest_shell(&mut self.guest_plan_segment_shells);
        debug_assert!(shell.is_empty());
        shell
    }

    /// Return one emptied plan segment shell whole,
    /// under its caps.
    pub(crate) fn return_plan_segment_shell(&mut self, shell: Vec<(usize, usize, usize)>) {
        return_shell(
            &mut self.guest_plan_segment_shells,
            shell,
            GUEST_PLAN_SEGMENT_SHELL_CAP,
            GUEST_PLAN_SEGMENT_SHELL_CAPACITY,
        );
    }

    /// The standing plan segment shells whole, lent
    /// to one overlay fill that takes a shell a
    /// group as it spells them; the caller restores
    /// what stands unused beside it whole.
    pub(crate) fn take_plan_segment_shells(&mut self) -> Vec<Vec<(usize, usize, usize)>> {
        std::mem::take(&mut self.guest_plan_segment_shells)
    }

    /// Restore lent plan segment shells whole, each
    /// under its caps beside the shells standing.
    pub(crate) fn return_plan_segment_shells(&mut self, shells: Vec<Vec<(usize, usize, usize)>>) {
        for shell in shells {
            self.return_plan_segment_shell(shell);
        }
    }

    /// One empty plan upload-copy shell whole, as
    /// [`Self::take_plan_crop_shell`] spells.
    fn take_plan_copy_shell(&mut self) -> Vec<UploadCopy> {
        let shell = Self::take_widest_shell(&mut self.guest_plan_copy_shells);
        debug_assert!(shell.is_empty());
        shell
    }

    /// Return one emptied plan upload-copy shell
    /// whole, under its caps.
    pub(crate) fn return_plan_copy_shell(&mut self, shell: Vec<UploadCopy>) {
        return_shell(
            &mut self.guest_plan_copy_shells,
            shell,
            GUEST_PLAN_SHELL_CAP,
            GUEST_SERVING_SOURCE_SHELL_CAPACITY,
        );
    }

    /// Fill one pooled shell from `entries` whole,
    /// reserving their exact count once and pricing
    /// the reserve or the standing capacity beside
    /// the serving plan counts, where the clone
    /// allocated every list afresh.
    fn fill_serving_shell<T: Copy>(
        &mut self,
        mut shell: Vec<T>,
        entries: &[T],
        pricing: &mut PlanListPricing,
    ) -> Vec<T> {
        let stood = shell.capacity();
        pricing.reserve(&mut shell, entries.len());
        shell.extend_from_slice(entries);
        pricing.stood(&shell, stood);
        shell
    }

    /// Price one serving plan fill whole beside the
    /// summary counts.
    fn note_serving_plan_pricing(&mut self, pricing: PlanListPricing) {
        self.guest_serving_plan_allocs += pricing.allocs;
        self.guest_serving_plan_bytes += pricing.bytes;
        self.guest_serving_plan_reused += pricing.reused;
    }

    /// One held copy of `plan` whole for a staged
    /// skeleton or a serving key: every list stands
    /// in a pooled shell reserving its exact count
    /// once, the segment lists inside their groups
    /// and injections beside them, and the texels a
    /// proof spells - or a zero base standing alone
    /// spells - drop whole instead of cloning beside
    /// the shape, as the reference shape holds its
    /// surface state in its cache instead of
    /// gathering it afresh. Proof-less texels stand
    /// in a pooled byte shell the same way, so a
    /// later binding answers from the proof or the
    /// texels exactly as the clone answered.
    pub(crate) fn clone_serving_plan(&mut self, plan: &GuestTexturePlan) -> GuestTexturePlan {
        let mut pricing = PlanListPricing::default();
        let crops_shell = Self::take_widest_shell(&mut self.guest_serving_crop_shells);
        debug_assert!(crops_shell.is_empty());
        let crops = self.fill_serving_shell(crops_shell, &plan.crops, &mut pricing);
        let mut overlay_bytes = Self::take_widest_shell(&mut self.guest_serving_group_shells);
        debug_assert!(overlay_bytes.is_empty());
        let stood = overlay_bytes.capacity();
        pricing.reserve(&mut overlay_bytes, plan.overlay_bytes.len());
        for group in &plan.overlay_bytes {
            let segments_shell = Self::take_widest_shell(&mut self.guest_serving_segment_shells);
            debug_assert!(segments_shell.is_empty());
            let segments = self.fill_serving_shell(segments_shell, &group.segments, &mut pricing);
            pricing.push(
                &mut overlay_bytes,
                GuestSeedBytes {
                    key: group.key,
                    segments,
                },
            );
        }
        pricing.stood(&overlay_bytes, stood);
        let mut injections = Self::take_widest_shell(&mut self.guest_serving_injection_shells);
        debug_assert!(injections.is_empty());
        let stood = injections.capacity();
        pricing.reserve(&mut injections, plan.injections.len());
        for injection in &plan.injections {
            let segments_shell = Self::take_widest_shell(&mut self.guest_serving_segment_shells);
            debug_assert!(segments_shell.is_empty());
            let segments =
                self.fill_serving_shell(segments_shell, &injection.segments, &mut pricing);
            pricing.push(
                &mut injections,
                GuestPlaneInjection {
                    key: injection.key,
                    sample_only: injection.sample_only,
                    stencil: injection.stencil,
                    guest_format: injection.guest_format,
                    writer_width: injection.writer_width,
                    sample_bytes: injection.sample_bytes,
                    segments,
                },
            );
        }
        pricing.stood(&injections, stood);
        let copies_shell = self.take_plan_copy_shell();
        let upload_copies =
            self.fill_serving_shell(copies_shell, &plan.upload_copies, &mut pricing);
        let texels = if plan.proof.is_some() || (plan.zero_base && plan.upload_copies.is_empty()) {
            Vec::new()
        } else {
            let shell = Self::take_widest_shell(&mut self.guest_serving_texel_shells);
            debug_assert!(shell.is_empty());
            self.fill_serving_shell(shell, &plan.texels, &mut pricing)
        };
        self.note_serving_plan_pricing(pricing);
        GuestTexturePlan {
            width: plan.width,
            height: plan.height,
            texels,
            sampler: plan.sampler,
            source: plan.source,
            crops,
            overlay_bytes,
            retained: plan.retained,
            depth: plan.depth,
            injections,
            self_live: plan.self_live,
            format: plan.format,
            levels: plan.levels,
            generate_mips: plan.generate_mips,
            upload_copies,
            zero_base: plan.zero_base,
            layers: plan.layers,
            cube: plan.cube,
            unit: plan.unit,
            dummy: plan.dummy,
            resident: plan.resident.clone(),
            serving_stage: plan.serving_stage,
            proof: plan.proof.clone(),
            serving_builds: plan.serving_builds,
            direct_convert: plan.direct_convert.clone(),
        }
    }

    /// Return every list one held serving or staged
    /// plan carries whole to the pools beside it:
    /// its crops, byte groups, injections and their
    /// segment lists, its upload copies and any
    /// proof-less texels. The caller proved nothing
    /// submitted names the plan: its serving retired,
    /// its staged scene planned past, or its pool
    /// place evicted whole.
    pub(crate) fn reclaim_serving_plan(&mut self, plan: &mut GuestTexturePlan) {
        return_shell(
            &mut self.guest_serving_crop_shells,
            std::mem::take(&mut plan.crops),
            GUEST_PLAN_SHELL_CAP,
            GUEST_PLAN_CROP_SHELL_CAPACITY,
        );
        let mut groups = std::mem::take(&mut plan.overlay_bytes);
        for group in groups.drain(..) {
            return_shell(
                &mut self.guest_serving_segment_shells,
                group.segments,
                GUEST_PLAN_SEGMENT_SHELL_CAP,
                GUEST_PLAN_SEGMENT_SHELL_CAPACITY,
            );
        }
        return_shell(
            &mut self.guest_serving_group_shells,
            groups,
            GUEST_PLAN_SHELL_CAP,
            GUEST_PLAN_GROUP_SHELL_CAPACITY,
        );
        let mut injections = std::mem::take(&mut plan.injections);
        for injection in injections.drain(..) {
            return_shell(
                &mut self.guest_serving_segment_shells,
                injection.segments,
                GUEST_PLAN_SEGMENT_SHELL_CAP,
                GUEST_PLAN_SEGMENT_SHELL_CAPACITY,
            );
        }
        return_shell(
            &mut self.guest_serving_injection_shells,
            injections,
            GUEST_PLAN_SHELL_CAP,
            GUEST_PLAN_GROUP_SHELL_CAPACITY,
        );
        self.return_plan_copy_shell(std::mem::take(&mut plan.upload_copies));
        return_shell(
            &mut self.guest_serving_texel_shells,
            std::mem::take(&mut plan.texels),
            GUEST_SERVING_TEXEL_SHELL_CAP,
            GUEST_SERVING_TEXEL_SHELL_CAPACITY,
        );
    }

    /// Retire one serving whole: its owned image
    /// destroys and its held plan and source lists
    /// return to their pools beside it, where the
    /// caller proved nothing submitted names them.
    fn reclaim_serving(&mut self, mut serving: GuestServing) {
        self.reclaim_serving_plan(&mut serving.plan);
        return_shell(
            &mut self.guest_serving_colour_shells,
            std::mem::take(&mut serving.colour),
            GUEST_PLAN_SHELL_CAP,
            GUEST_SERVING_SOURCE_SHELL_CAPACITY,
        );
        return_shell(
            &mut self.guest_serving_depth_shells,
            std::mem::take(&mut serving.depth),
            GUEST_PLAN_SHELL_CAP,
            GUEST_SERVING_SOURCE_SHELL_CAPACITY,
        );
        serving.destroy_owned(self);
    }

    /// The owned servings of one aborted recording
    /// whole, standing for the pool beside it: the
    /// servings binding a source in place reclaim
    /// their plan and source lists to the pools
    /// instead of dropping them with the recording.
    fn retain_owned_servings(&mut self, servings: Vec<GuestServing>) -> Vec<GuestServing> {
        let mut kept = Vec::new();
        for serving in servings {
            if serving.owned.is_some() {
                kept.push(serving);
            } else {
                self.reclaim_serving(serving);
            }
        }
        kept
    }

    /// The standing shells whole, lent to extraction
    /// for one scene: the overlay crop, byte-group
    /// and segment pools and the scene judgement and
    /// answer pools move out whole and what
    /// extraction did not spend returns beside them,
    /// so its lists fill standing capacities instead
    /// of growing afresh a scene, as the reference
    /// shape holds its per-draw state across passes
    /// instead of gathering it afresh. Extraction
    /// spends one judgement and one answer shell
    /// whole and planning takes the next standing
    /// shell beside it, so the two sites share the
    /// pools instead of standing shells of their own.
    pub(crate) fn take_extraction_shells(&mut self) -> super::super::facts::ExtractionShells {
        super::super::facts::ExtractionShells {
            crops: std::mem::take(&mut self.guest_plan_crop_shells),
            groups: std::mem::take(&mut self.guest_plan_group_shells),
            segments: std::mem::take(&mut self.guest_plan_segment_shells),
            row_cover: std::mem::take(&mut self.guest_row_cover_scratch),
            linked: std::mem::take(&mut self.guest_judgement_shells),
            dest: std::mem::take(&mut self.guest_answer_shells),
        }
    }

    /// Restore lent shells whole, each under its
    /// caps beside the shells standing.
    pub(crate) fn return_extraction_shells(
        &mut self,
        shells: super::super::facts::ExtractionShells,
    ) {
        for shell in shells.crops {
            self.return_plan_crop_shell(shell);
        }
        for shell in shells.groups {
            self.return_plan_group_shell(shell);
        }
        self.return_plan_segment_shells(shells.segments);
        self.return_row_cover_scratch(shells.row_cover);
        for shell in shells.linked {
            self.return_judgement_list_shell(shell);
        }
        for shell in shells.dest {
            self.return_answer_list_shell(shell);
        }
    }

    /// Return every planning-side list one plan
    /// carries whole: its seed crops and byte
    /// groups, and each draw texture's crops,
    /// overlay groups and injections with their
    /// segment lists and staged texels beside
    /// them. The caller proved
    /// nothing submitted names the plan: its finish
    /// fence completed, the device idled, its build
    /// failed, or it never submitted.
    fn reclaim_plan_lists(&mut self, plan: &mut GuestScenePlan) {
        self.return_plan_crop_shell(std::mem::take(&mut plan.seed_crops));
        self.return_plan_group_shell(std::mem::take(&mut plan.seed_bytes));
        for draw in &mut plan.draws {
            for texture in draw
                .fragment_textures
                .iter_mut()
                .chain(&mut draw.vertex_textures)
            {
                self.return_plan_crop_shell(std::mem::take(&mut texture.crops));
                self.return_plan_group_shell(std::mem::take(&mut texture.overlay_bytes));
                self.return_plan_injection_shell(std::mem::take(&mut texture.injections));
                self.return_plan_copy_shell(std::mem::take(&mut texture.upload_copies));
                return_byte_shell(
                    &mut self.guest_texel_shells,
                    std::mem::take(&mut texture.texels),
                    GUEST_TEXEL_SHELL_CAP,
                    GUEST_TEXEL_SHELL_CAPACITY,
                );
            }
            self.return_texture_plan_shell(std::mem::take(&mut draw.fragment_textures));
            self.return_texture_plan_shell(std::mem::take(&mut draw.vertex_textures));
            return_shell(
                &mut self.guest_window_fill_shells,
                std::mem::take(&mut draw.window_fills),
                GUEST_WINDOW_FILL_SHELL_CAP,
                GUEST_WINDOW_FILL_SHELL_CAPACITY,
            );
            for block in [&mut draw.vert_window, &mut draw.frag_window]
                .into_iter()
                .flatten()
            {
                return_byte_shell(
                    &mut self.guest_window_byte_shells,
                    std::mem::take(&mut block.bytes),
                    GUEST_WINDOW_BYTE_SHELL_CAP,
                    GUEST_WINDOW_BYTE_SHELL_CAPACITY,
                );
                return_shell(
                    &mut self.guest_window_data_shells,
                    std::mem::take(&mut block.data),
                    GUEST_WINDOW_LIST_SHELL_CAP,
                    GUEST_WINDOW_LIST_SHELL_CAPACITY,
                );
            }
        }
    }


    /// The patch entry scratch standing empty at
    /// `needed` bytes whole: the standing capacity
    /// where it answers with no allocation, or one
    /// exact reserve priced as it stands, where a
    /// plane group's bytes grew from empty through
    /// their doublings a group and a byte group
    /// gathered its entries in a growing list beside
    /// the exact bytes it copied them into. The
    /// caller spells the entries whole, crosses them
    /// into the group's host buffer and returns the
    /// scratch before any other group stands, as the
    /// reference shape spells its upload through
    /// standing staging instead of gathering it
    /// afresh.
    fn take_guest_patch_entry_scratch(&mut self, needed: usize) -> Vec<u8> {
        let mut scratch = std::mem::take(&mut self.guest_patch_entry_scratch);
        debug_assert!(scratch.is_empty());
        if needed > 0 {
            if scratch.capacity() >= needed {
                self.guest_patch_entry_reused += 1;
            } else {
                reserve_priced(
                    &mut scratch,
                    needed,
                    &mut self.guest_patch_entry_allocs,
                    &mut self.guest_patch_entry_bytes,
                );
            }
        }
        scratch
    }

    /// Return one emptied patch entry scratch to
    /// stand between groups, where its capacity
    /// stands under the cap; past it, or where it
    /// never allocated, it drops whole.
    fn return_guest_patch_entry_scratch(&mut self, mut scratch: Vec<u8>) {
        scratch.clear();
        if scratch.capacity() > 0 && scratch.capacity() <= GUEST_PATCH_ENTRY_SCRATCH_CAP_BYTES {
            self.guest_patch_entry_scratch = scratch;
        }
    }

    /// The descriptor pool a pass of this exact shape
    /// stands on: a held pool spelling it whole,
    /// compared in place against its standing sizes,
    /// reset at its return, or a fresh one created at
    /// that shape, spelling its stored list once only
    /// where the fresh pool stands under it, as the
    /// reference shape spells its pool sizes in a
    /// standing array instead of gathering a list a
    /// pass to drop whole on the hit.
    fn take_guest_descriptor_pool(
        &mut self,
        max_sets: u32,
        pool_sizes: &[vk::DescriptorPoolSize],
    ) -> Result<GuestDescriptorPool, RecorderError> {
        if let Some(at) = self.guest_desc_pools.iter().position(|held| {
            held.max_sets == max_sets
                && held.sizes.len() == pool_sizes.len()
                && held
                    .sizes
                    .iter()
                    .zip(pool_sizes)
                    .all(|(&(ty, count), size)| {
                        ty == size.ty.as_raw() && count == size.descriptor_count
                    })
        }) {
            self.guest_desc_pools_reused += 1;
            self.guest_pass_list_reused += 1;
            return Ok(self.guest_desc_pools.swap_remove(at));
        }
        let sizes: Vec<(i32, u32)> = pool_sizes
            .iter()
            .map(|size| (size.ty.as_raw(), size.descriptor_count))
            .collect();
        if sizes.capacity() > 0 {
            self.guest_pass_list_allocs += 1;
            self.guest_pass_list_bytes +=
                (sizes.capacity() * std::mem::size_of::<(i32, u32)>()) as u64;
        }
        let pool = unsafe {
            self.device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(max_sets)
                    .pool_sizes(pool_sizes),
                None,
            )
        }?;
        self.guest_desc_pools_created += 1;
        Ok(GuestDescriptorPool {
            pool,
            max_sets,
            sizes,
        })
    }

    /// Return a finished pass's pool reset to the held
    /// pools, where it stands under the cap; past it,
    /// or where the reset fails, the pool destroys
    /// whole. The caller proved nothing submitted
    /// still names its sets, as `destroy_guest_passes`
    /// spells.
    fn return_guest_descriptor_pool(&mut self, held: GuestDescriptorPool) {
        let reset = unsafe {
            self.device
                .reset_descriptor_pool(held.pool, vk::DescriptorPoolResetFlags::empty())
        };
        if reset.is_ok() && self.guest_desc_pools.len() < GUEST_DESCRIPTOR_POOL_CAP {
            self.guest_desc_pools.push(held);
        } else {
            held.destroy(&self.device);
        }
    }

    /// The draw sets a pass spelling its pipelines'
    /// layout sequence whole stands on: a held bundle
    /// of that exact sequence, compared in place
    /// against each pipeline's standing layouts, its
    /// moved contents to rewrite in the pass's one
    /// update beside the specs it already stands,
    /// in the order the finished passes returned
    /// them, so a repeated chain's scenes meet their
    /// own bundles again whole where the newest
    /// matching bundle handed the first scene the last
    /// scene's and rewrote every binding whose spec
    /// moved between scenes, or a fresh bundle
    /// allocated in one call from
    /// its own pool sized by `pool_sizes`, spelling
    /// the layout list once to stand under it. A held
    /// bundle left the held list when its pass took
    /// it and returns only at that pass's finish, so
    /// no bundle is ever rewritten while submitted
    /// work still names it, and a hit spells no list
    /// a pass to drop whole, as the reference shape
    /// holds its descriptor state across draws
    /// instead of gathering it afresh.
    fn take_guest_descriptor_sets(
        &mut self,
        pipelines: &[usize],
        pool_sizes: &[vk::DescriptorPoolSize],
    ) -> Result<GuestDescriptorSets, RecorderError> {
        if let Some(at) = self.guest_desc_sets.iter().position(|held| {
            held.layouts.len() == pipelines.len() * 4
                && held
                    .layouts
                    .chunks_exact(4)
                    .zip(pipelines)
                    .all(|(held, &pipeline)| held == self.guest_pipelines[pipeline].set_layouts)
        }) {
            self.guest_desc_sets_reused += (pipelines.len() * 4) as u64;
            self.guest_object_reused += 1;
            return Ok(self.guest_desc_sets.remove(at));
        }
        let mut layouts: Vec<vk::DescriptorSetLayout> = Vec::with_capacity(pipelines.len() * 4);
        for &pipeline in pipelines {
            layouts.extend_from_slice(&self.guest_pipelines[pipeline].set_layouts);
        }
        self.guest_object_allocs += 1;
        self.guest_object_bytes +=
            (layouts.capacity() * std::mem::size_of::<vk::DescriptorSetLayout>()) as u64;
        let pool = unsafe {
            self.device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(layouts.len() as u32)
                    .pool_sizes(pool_sizes),
                None,
            )
        }?;
        self.guest_desc_pools_created += 1;
        let allocated = unsafe {
            self.device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(pool)
                    .set_layouts(&layouts),
            )
        };
        let sets = match allocated {
            Ok(sets) => sets,
            Err(why) => {
                unsafe {
                    self.device.destroy_descriptor_pool(pool, None);
                }
                return Err(why.into());
            }
        };
        self.guest_desc_set_allocs += 1;
        self.guest_desc_sets_allocated += layouts.len() as u64;
        Ok(GuestDescriptorSets {
            pool,
            layouts,
            written: Vec::new(),
            sets: sets
                .chunks_exact(4)
                .map(|sets| [sets[0], sets[1], sets[2], sets[3]])
                .collect(),
        })
    }

    /// Return a finished pass's draw sets to the held
    /// bundles, newest last; past the bundle or set
    /// cap the oldest held bundle destroys whole. The
    /// caller proved nothing submitted still names
    /// them, as `destroy_guest_passes` spells, and the
    /// held bundles stand under the same proof from
    /// their own returns, so eviction names no live
    /// work either.
    fn return_guest_descriptor_sets(&mut self, held: GuestDescriptorSets) {
        self.guest_desc_sets.push(held);
        while self.guest_desc_sets.len() > GUEST_DESCRIPTOR_SET_BUNDLE_CAP
            || self
                .guest_desc_sets
                .iter()
                .map(|held| held.layouts.len())
                .sum::<usize>()
                > GUEST_DESCRIPTOR_SET_CAP
        {
            let evicted = self.guest_desc_sets.remove(0);
            evicted.destroy(&self.device);
        }
    }

    /// Pipeline cache standing for the summary line:
    /// held, hits, misses, evicted, shared layout
    /// shapes held, and the record attribute-list
    /// allocations, bytes and shared answers whole.
    pub(crate) fn guest_pipeline_summary(
        &self,
    ) -> (usize, u64, u64, u64, usize, u64, u64, u64, u64, u64, u64) {
        (
            self.guest_pipelines.len(),
            self.guest_pipeline_hits,
            self.guest_pipeline_misses,
            self.guest_pipeline_evicted,
            self.guest_layouts.len(),
            self.guest_pipeline_attr_allocs,
            self.guest_pipeline_attr_bytes,
            self.guest_pipeline_attr_shared,
            self.guest_sample_shaded_draws,
            self.guest_resolve_draws,
            self.guest_pipeline_scanned,
        )
    }

    fn guest_pipeline(
        &mut self,
        plan: &GuestScenePlan,
        pass: vk::RenderPass,
        draw: &GuestDrawPlan,
    ) -> Result<usize, RecorderError> {
        // Eviction stands at a chain or scene open
        // alone, never here: a built draw names its
        // pipeline by place, so clearing or renumbering
        // while draws build would strand it. Past the
        // soft cap the cache grows for this chain or
        // scene whole; only the hard cap refuses, by
        // name, as the proven cache refuses.
        // The probe spells the state words alone and
        // allocates nothing: a standing key answers the
        // draw's attributes in place, and only a miss
        // past the hard cap spells the shared list the
        // created pipeline stands under, so the refusal
        // names its site exactly as it stood and a
        // refused draw spells nothing beside it.
        let mut state = GuestPipelineState::of(plan, draw);
        state.pass_dependencies = self.pass_dependency_words(pass);
        if sample_shaded(plan, draw) {
            self.guest_sample_shaded_draws += 1;
        }
        if state.resolve {
            self.guest_resolve_draws += 1;
        }
        self.guest_pipeline_clock += 1;
        let clock = self.guest_pipeline_clock;
        let mix = state.mix(draw);
        let mut scanned = 0u64;
        let mut at = self.guest_pipeline_index.get(&mix).copied();
        let mut found = None;
        while let Some(place) = at {
            let entry = &self.guest_pipelines[place];
            at = entry.next;
            scanned += 1;
            if entry.mix == mix
                && entry.key.matches(&state, draw)
                && entry.words == draw.words
            {
                found = Some(place);
                break;
            }
        }
        self.guest_pipeline_scanned += scanned;
        if let Some(at) = found {
            self.guest_pipelines[at].last_used = clock;
            self.guest_pipeline_hits += 1;
            if !draw.attributes.is_empty() {
                self.guest_pipeline_attr_shared += 1;
            }
            return Ok(at);
        }
        self.guest_pipeline_misses += 1;
        if self.guest_pipelines.len() >= MAX_GUEST_PIPELINES_HARD {
            return Err(RecorderError::Refused(PlanRefusal::PipelineCacheFull));
        }
        let key = GuestPipelineKey::of(state, draw);
        if !key.attributes.is_empty() {
            self.guest_pipeline_attr_allocs += 1;
            self.guest_pipeline_attr_bytes +=
                (key.attributes.len() * std::mem::size_of::<GuestAttributePlan>()) as u64;
        }
        // The binding layout the shader plan spells: SA
        // sets where lanes stand, a memory window beside
        // its SA bank where the program loads guest
        // memory, a sampler pair a stage where a texture
        // binds, the vertex pair after the fragment pair,
        // the clip set always. Dynamic buffer
        // descriptors where the device carries the
        // counts, so draws through one layout share
        // sets and differ only in offset; plain where
        // it does not. The set
        // and pipeline layouts cache by that shape
        // whole, shared as the proven cache shares them,
        // so a variant of a held shape creates the
        // pipeline alone and eviction destroys no layout
        // a held set names.
        let shape = BindingShape {
            vertex_sa_lanes: u32::from(!draw.vert_sa.is_empty()),
            fragment_sa_lanes: u32::from(!draw.frag_sa.is_empty()),
            mem_windows: [
                draw.vert_window.as_ref().map(|block| block.storage),
                draw.frag_window.as_ref().map(|block| block.storage),
            ],
            fragment_samplers: draw.fragment_textures.len(),
            vertex_samplers: draw.vertex_textures.len(),
            needs_dest: draw.needs_dest,
            dest_input: plan.dest_input,
            max_uniform_dynamic: self.dynamic_limits.0,
            max_storage_dynamic: self.dynamic_limits.1,
        };
        let (set_layouts, layout) = match self
            .guest_layouts
            .iter()
            .find(|(held, _, _)| *held == shape)
        {
            Some((_, set_layouts, layout)) => (*set_layouts, *layout),
            None => {
                let bindings = guest_bindings(&shape);
                let mut set_layouts = [vk::DescriptorSetLayout::null(); 4];
                let mut built = || -> Result<vk::PipelineLayout, RecorderError> {
                    for (set, spelled) in bindings.sets.iter().enumerate() {
                        let vk_bindings: Vec<vk::DescriptorSetLayoutBinding> = spelled
                            .iter()
                            .map(|binding| {
                                vk::DescriptorSetLayoutBinding::default()
                                    .binding(binding.binding)
                                    .descriptor_type(match binding.kind {
                                        DescriptorKind::Uniform => {
                                            vk::DescriptorType::UNIFORM_BUFFER
                                        }
                                        DescriptorKind::UniformDynamic => {
                                            vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC
                                        }
                                        DescriptorKind::Storage => {
                                            vk::DescriptorType::STORAGE_BUFFER
                                        }
                                        DescriptorKind::StorageDynamic => {
                                            vk::DescriptorType::STORAGE_BUFFER_DYNAMIC
                                        }
                                        DescriptorKind::SampledImage => {
                                            vk::DescriptorType::SAMPLED_IMAGE
                                        }
                                        DescriptorKind::Sampler => vk::DescriptorType::SAMPLER,
                                        DescriptorKind::InputAttachment => {
                                            vk::DescriptorType::INPUT_ATTACHMENT
                                        }
                                    })
                                    .descriptor_count(1)
                                    .stage_flags(match binding.stage {
                                        Stage::Vertex => vk::ShaderStageFlags::VERTEX,
                                        Stage::Fragment => vk::ShaderStageFlags::FRAGMENT,
                                        Stage::Both => {
                                            vk::ShaderStageFlags::VERTEX
                                                | vk::ShaderStageFlags::FRAGMENT
                                        }
                                    })
                            })
                            .collect();
                        set_layouts[set] = unsafe {
                            self.device.create_descriptor_set_layout(
                                &vk::DescriptorSetLayoutCreateInfo::default()
                                    .bindings(&vk_bindings),
                                None,
                            )
                        }?;
                    }
                    Ok(unsafe {
                        self.device.create_pipeline_layout(
                            &vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts),
                            None,
                        )
                    }?)
                };
                match built() {
                    Ok(layout) => {
                        self.guest_layouts.push((shape, set_layouts, layout));
                        (set_layouts, layout)
                    }
                    Err(why) => {
                        // A shape that failed to build
                        // whole caches nothing: what it
                        // made dies here.
                        for set_layout in set_layouts {
                            if set_layout != vk::DescriptorSetLayout::null() {
                                unsafe {
                                    self.device.destroy_descriptor_set_layout(set_layout, None)
                                };
                            }
                        }
                        return Err(why);
                    }
                }
            }
        };
        let module = match unsafe {
            self.device.create_shader_module(
                &vk::ShaderModuleCreateInfo::default().code(&draw.words),
                None,
            )
        } {
            Ok(module) => module,
            Err(why) => {
                return Err(why.into());
            }
        };
        let fragment_module = if draw.fragment_elided {
            // The trivial fragment's words stand one
            // spelling whole: translated once, not on
            // every elided pipeline miss.
            static TRIVIAL_WORDS: std::sync::OnceLock<Result<Vec<u32>, ()>> =
                std::sync::OnceLock::new();
            let words = match TRIVIAL_WORDS
                .get_or_init(|| translate(TRIVIAL_FRAGMENT_WGSL, None).map_err(|_| ()))
            {
                Ok(words) => words,
                Err(()) => {
                    unsafe { self.device.destroy_shader_module(module, None) };
                    return Err(RecorderError::Refused(PlanRefusal::GuestShape(format!("record.trivial_fragment_translate;fragment_elided={}", draw.fragment_elided))));
                }
            };
            match unsafe {
                self.device
                    .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(words), None)
            } {
                Ok(fragment) => Some(fragment),
                Err(why) => {
                    unsafe { self.device.destroy_shader_module(module, None) };
                    return Err(why.into());
                }
            }
        } else {
            None
        };
        let blend = draw.state.blend;
        let bindings_in = [vk::VertexInputBindingDescription::default()
            .binding(0)
            .stride(draw.stride)
            .input_rate(vk::VertexInputRate::VERTEX)];
        // The creation descriptions spell from the
        // key's shared list whole, the one spelling
        // recording stands, and stand only where a
        // pipeline is created beside it.
        let attributes: Vec<vk::VertexInputAttributeDescription> = key
            .attributes
            .iter()
            .map(|attr| {
                vk::VertexInputAttributeDescription::default()
                    .location(attr.location)
                    .binding(0)
                    .format(vertex_format(attr.format).expect("judged plan"))
                    .offset(attr.offset)
            })
            .collect();
        if !attributes.is_empty() {
            self.guest_pipeline_attr_allocs += 1;
            self.guest_pipeline_attr_bytes += (attributes.len()
                * std::mem::size_of::<vk::VertexInputAttributeDescription>())
                as u64;
        }
        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(module)
                .name(c"vs_main"),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(fragment_module.unwrap_or(module))
                .name(c"fs_main"),
        ];
        let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&bindings_in)
            .vertex_attribute_descriptions(&attributes);
        let input_assembly =
            vk::PipelineInputAssemblyStateCreateInfo::default().topology(match draw.topology {
                super::super::pipeline::Topology::TriangleList => {
                    vk::PrimitiveTopology::TRIANGLE_LIST
                }
                super::super::pipeline::Topology::LineList => vk::PrimitiveTopology::LINE_LIST,
                super::super::pipeline::Topology::PointList => vk::PrimitiveTopology::POINT_LIST,
            });
        let viewport_state = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        // The stencil references bind per draw where the
        // depth attachment stands; viewport and scissor
        // always do.
        let mut dynamic = vec![vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        if plan.depth.is_some() {
            dynamic.push(vk::DynamicState::STENCIL_REFERENCE);
        }
        let dynamic_state = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic);
        let rasterization = vk::PipelineRasterizationStateCreateInfo::default()
            .depth_clamp_enable(draw.state.depth.clamp_enable)
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(vk::CullModeFlags::from_raw(draw.state.cull.word()))
            .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
            .depth_bias_enable(draw.state.depth.bias_enable)
            .depth_bias_constant_factor(draw.state.depth.bias_constant)
            .depth_bias_clamp(draw.state.depth.bias_clamp)
            .depth_bias_slope_factor(draw.state.depth.bias_slope)
            .line_width(1.0);
        let multisample = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::from_raw(sample_flag_word(
                plan.samples,
            )))
            .sample_shading_enable(sample_shaded(plan, draw))
            .min_sample_shading(if sample_shaded(plan, draw) { 1.0 } else { 0.0 });
        let blend_attachments: Vec<vk::PipelineColorBlendAttachmentState> = blend
            .map(|blend| {
                vk::PipelineColorBlendAttachmentState::default()
                    .blend_enable(blend.enable)
                    .src_color_blend_factor(vk::BlendFactor::from_raw(
                        blend.colour.src.word() as i32
                    ))
                    .dst_color_blend_factor(vk::BlendFactor::from_raw(
                        blend.colour.dst.word() as i32
                    ))
                    .color_blend_op(vk::BlendOp::from_raw(blend.colour.op.word() as i32))
                    .src_alpha_blend_factor(
                        vk::BlendFactor::from_raw(blend.alpha.src.word() as i32),
                    )
                    .dst_alpha_blend_factor(
                        vk::BlendFactor::from_raw(blend.alpha.dst.word() as i32),
                    )
                    .alpha_blend_op(vk::BlendOp::from_raw(blend.alpha.op.word() as i32))
                    .color_write_mask(vk::ColorComponentFlags::from_raw(blend.write_mask))
            })
            .into_iter()
            .collect();
        let colour_blend =
            vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_attachments);
        let face = |face: super::super::state::StencilFace| {
            vk::StencilOpState::default()
                .fail_op(vk::StencilOp::from_raw(face.fail.word() as i32))
                .pass_op(vk::StencilOp::from_raw(face.pass.word() as i32))
                .depth_fail_op(vk::StencilOp::from_raw(face.depth_fail.word() as i32))
                .compare_op(vk::CompareOp::from_raw(face.compare.word() as i32))
                .compare_mask(face.compare_mask)
                .write_mask(face.write_mask)
                .reference(face.reference)
        };
        let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(draw.state.depth.test_enable)
            .depth_write_enable(draw.state.depth.write_enable)
            .depth_compare_op(vk::CompareOp::from_raw(
                draw.state.depth.compare.word() as i32
            ))
            .depth_bounds_test_enable(false)
            .stencil_test_enable(draw.state.stencil.test_enable)
            .front(face(draw.state.stencil.front))
            .back(face(draw.state.stencil.back))
            .min_depth_bounds(0.0)
            .max_depth_bounds(1.0);
        let mut info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vertex_input)
            .input_assembly_state(&input_assembly)
            .viewport_state(&viewport_state)
            .dynamic_state(&dynamic_state)
            .rasterization_state(&rasterization)
            .multisample_state(&multisample)
            .color_blend_state(&colour_blend)
            .layout(layout)
            .render_pass(pass);
        if plan.depth.is_some() {
            info = info.depth_stencil_state(&depth_stencil);
        }
        let created = unsafe {
            self.device
                .create_graphics_pipelines(self.driver_pipeline_cache, &[info], None)
        };
        unsafe {
            self.device.destroy_shader_module(module, None);
            if let Some(fragment) = fragment_module {
                self.device.destroy_shader_module(fragment, None);
            }
        }
        let pipeline = match created {
            Ok(pipelines) => pipelines[0],
            Err((pipelines, why)) => {
                for pipeline in pipelines {
                    if pipeline != vk::Pipeline::null() {
                        unsafe { self.device.destroy_pipeline(pipeline, None) };
                    }
                }
                return Err(why.into());
            }
        };
        self.note_pipeline_created();
        let place = self.guest_pipelines.len();
        let next = self.guest_pipeline_index.insert(mix, place);
        self.guest_pipelines.push(GuestPipeline {
            key,
            mix,
            next,
            last_used: clock,
            words: draw.words.clone(),
            set_layouts,
            layout,
            pipeline,
            dynamic: shape.max_uniform_dynamic >= 2 && shape.max_storage_dynamic >= 1,
        });
        Ok(self.guest_pipelines.len() - 1)
    }

    /// The sampler one exact state spells, cached
    /// across scenes: a repeated spelling rebinds the
    /// held sampler instead of creating and destroying
    /// one a texture a draw.
    fn guest_sampler(
        &mut self,
        sampler: super::super::texture::SamplerState,
    ) -> Result<vk::Sampler, RecorderError> {
        self.guest_texture_clock += 1;
        let clock = self.guest_texture_clock;
        if let Some(entry) = self
            .guest_samplers
            .iter_mut()
            .find(|entry| entry.0 == sampler)
        {
            entry.2 = clock;
            return Ok(entry.1);
        }
        let filter = |linear: bool| {
            if linear {
                vk::Filter::LINEAR
            } else {
                vk::Filter::NEAREST
            }
        };
        let created = unsafe {
            self.device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(filter(sampler.mag_linear))
                    .min_filter(filter(sampler.min_linear))
                    .mipmap_mode(if sampler.mip_linear {
                        vk::SamplerMipmapMode::LINEAR
                    } else {
                        vk::SamplerMipmapMode::NEAREST
                    })
                    .address_mode_u(address_mode(sampler.addr_u))
                    .address_mode_v(address_mode(sampler.addr_v))
                    .address_mode_w(vk::SamplerAddressMode::REPEAT)
                    .min_lod(sampler.lod_min as f32)
                    .max_lod(f32::from_bits(sampler.max_lod_bits))
                    .anisotropy_enable(sampler.anisotropy > 1)
                    .max_anisotropy(sampler.anisotropy.max(1) as f32)
                    .border_color(vk::BorderColor::FLOAT_TRANSPARENT_BLACK),
                None,
            )
        }?;
        let identity = self.next_desc_identity();
        self.guest_samplers
            .push((sampler, created, clock, identity));
        Ok(created)
    }

    /// The descriptor identity of the cached sampler
    /// one exact state spells, zero where no entry
    /// stands: an evicted sampler recreated under a
    /// recycled handle mints a fresh identity, so its
    /// descriptor writes whole instead of standing on
    /// the spelling its predecessor left.
    fn guest_sampler_identity(&self, sampler: super::super::texture::SamplerState) -> u64 {
        self.guest_samplers
            .iter()
            .find(|entry| entry.0 == sampler)
            .map_or(0, |entry| entry.3)
    }

    /// Evict the least recently used quarter of the
    /// sampler cache where it stands past its cap, at a
    /// chain's open or a single scene's submit, where no
    /// recorded work names a sampler yet.
    fn trim_guest_samplers(&mut self) {
        if self.guest_samplers.len() <= GUEST_SAMPLER_CAP {
            return;
        }
        let evict = self.guest_samplers.len() - GUEST_SAMPLER_CAP * 3 / 4;
        let mut order: Vec<usize> = (0..self.guest_samplers.len()).collect();
        order.sort_by_key(|&at| self.guest_samplers[at].2);
        let doomed: Vec<usize> = order[..evict].to_vec();
        let mut kept = Vec::with_capacity(self.guest_samplers.len() - evict);
        for (at, entry) in self.guest_samplers.drain(..).enumerate() {
            if doomed.contains(&at) {
                unsafe { self.device.destroy_sampler(entry.1, None) };
            } else {
                kept.push(entry);
            }
        }
        self.guest_samplers = kept;
    }

    /// The resident key one plain upload answers under,
    /// `None` where the plan uploads no captured texels
    /// whole.
    fn resident_key(plan: &GuestTexturePlan) -> Option<ResidentKey> {
        let resident = plan.resident.as_ref()?;
        Some(ResidentKey {
            identity: resident.identity,
            decode_id: resident.decode_id,
            mips_decode_id: resident.mips_decode_id,
            width: plan.width,
            height: plan.height,
            format: vk_upload_format(plan.format).as_raw(),
            levels: plan.levels,
            layers: plan.layers,
            cube: plan.cube,
            spelling: resident.spelling,
            texels_len: resident.staged_len,
        })
    }

    /// Whether a resident entry stands proven for this
    /// binding by identity alone, judged in planning
    /// before any texel materialises, as the proven
    /// cache lookup judges it: the key whole - gamma
    /// and float spellings in the format word, the
    /// level spelling and staged length beside it -
    /// and the decode proof, so a hit stages no copy
    /// and forces no decode. A proven entry stands
    /// used in this chain whole, its epoch protecting
    /// it from eviction under the ceiling while the
    /// pass records; past the ceiling an evicted entry
    /// still serves its planned hit from the graveyard.
    /// Where identity proves nothing, planning stages
    /// whole and the pinned compare at record decides,
    /// so changed contents still upload fresh.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn resident_hit(
        &mut self,
        identity: &GuestResidentIdentity,
        width: u32,
        height: u32,
        format: UploadFormat,
        levels: u32,
        layers: u32,
        cube: bool,
    ) -> bool {
        self.resident_hit_at(identity, width, height, format, levels, layers, cube, None)
            .0
    }

    /// Where the resident entry answering `key` under
    /// `proves` stands whole: the place that key last
    /// stood at, verified by key and proof whole, or
    /// the scan over every entry where that place
    /// moved, evicted or never stood, standing the
    /// place it answers from beside the key for the
    /// next binding. Every binding re-proved its hit
    /// by scanning the cache from its head, so a
    /// texture standing late priced every entry ahead
    /// of it a draw, however many draws bound it.
    fn resident_place(
        &mut self,
        key: ResidentKey,
        proves: impl Fn(&ResidentTexture) -> bool,
    ) -> Option<usize> {
        let slot = key.slot();
        if let Some((held, at)) = self.guest_texture_places[slot]
            && held == key
        {
            self.guest_texture_scanned += 1;
            if self
                .guest_textures
                .get(at)
                .is_some_and(|entry| entry.key == key && proves(entry))
            {
                return Some(at);
            }
        }
        let at = self
            .guest_textures
            .iter()
            .position(|entry| entry.key == key && proves(entry));
        self.guest_texture_scanned +=
            at.map_or(self.guest_textures.len(), |at| at + 1) as u64;
        if let Some(at) = at {
            self.guest_texture_places[slot] = Some((key, at));
        }
        at
    }

    /// [`Self::resident_hit`] beside the place its
    /// last proof stood: a replaying texture plan
    /// names that place whole, and the entry standing
    /// there still proves by the key and the decode
    /// whole before it answers, so a cache that moved
    /// or evicted entries between proofs falls back
    /// to the scan and names the new place beside
    /// its answer. Every sampler a draw re-proved
    /// its resident hit by scanning every resident
    /// texture whole, so planning priced the cache's
    /// whole working set a sampler a draw; the touch
    /// - the clock and the epoch - stands exactly as
    /// the scan spelled it.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn resident_hit_at(
        &mut self,
        identity: &GuestResidentIdentity,
        width: u32,
        height: u32,
        format: UploadFormat,
        levels: u32,
        layers: u32,
        cube: bool,
        hint: Option<usize>,
    ) -> (bool, Option<usize>) {
        let key = ResidentKey {
            identity: identity.identity,
            decode_id: identity.decode_id,
            mips_decode_id: identity.mips_decode_id,
            width,
            height,
            format: vk_upload_format(format).as_raw(),
            levels,
            layers,
            cube,
            spelling: identity.spelling,
            texels_len: identity.staged_len,
        };
        let at = match hint {
            Some(at)
                if self
                    .guest_textures
                    .get(at)
                    .is_some_and(|entry| entry.key == key && entry.proves(identity)) =>
            {
                self.guest_texture_scanned += 1;
                Some(at)
            }
            _ => self.resident_place(key, |entry| entry.proves(identity)),
        };
        let Some(at) = at else {
            return (false, None);
        };
        self.guest_texture_clock += 1;
        self.guest_textures[at].last_used = self.guest_texture_clock;
        self.guest_textures[at].epoch = self.guest_texture_epoch;
        (true, Some(at))
    }

    /// Open the resident epoch a single scene plans
    /// under, before planning probes it: a chain opens
    /// its own at `begin_guest_chain`, and a scene that
    /// opened it only at submit would leave its planned
    /// hits unprotected while it records.
    pub(crate) fn open_guest_texture_epoch(&mut self) {
        self.guest_texture_epoch += 1;
    }

    /// Plain-upload texels staged in planning, counted
    /// whole: a resident hit stages none, so the count
    /// stands still across hit chains.
    pub(crate) fn note_resident_staged(&mut self, bytes: usize) {
        self.guest_texture_staged += bytes as u64;
    }

    /// Retire every standing serving whole into the
    /// graveyard: a failure path drops the chain's
    /// servings, and pooled owned images among them
    /// destroy only where the caller flushes after
    /// the recorded work naming them dies.
    fn retire_servings(&mut self, servings: &mut Vec<GuestServing>) {
        self.guest_serving_graveyard.append(servings);
    }

    /// Destroy every graveyard serving's owned image:
    /// the caller proved the fence drained or the
    /// recorded passes naming them destroyed whole.
    fn flush_serving_graveyard(&mut self) {
        for serving in std::mem::take(&mut self.guest_serving_graveyard) {
            self.reclaim_serving(serving);
        }
    }

    /// Pool a finished submission's servings whole:
    /// owned images transfer from the pass texture
    /// objects by view, servings binding a retained
    /// source in place drop (their view is the
    /// surface's), and the pool evicts least recently
    /// used past its byte cap. The fence drained, so
    /// evicted images destroy here whole.
    fn pool_finished_servings(
        &mut self,
        mut servings: Vec<GuestServing>,
        passes: &mut [GuestPassFlight],
    ) {
        for serving in &mut servings {
            if serving.owned.is_none() {
                for pass in passes.iter_mut() {
                    for objects in &mut pass.objects {
                        for texture in &mut objects.textures {
                            if texture.view == serving.view
                                && !texture.resident
                                && let Some((image, memory, view, staging)) = texture.owned.take()
                            {
                                if let Some(staging) = staging {
                                    self.release_host_buffer(staging);
                                }
                                serving.owned = Some((image, memory, view));
                            }
                        }
                    }
                }
            }
        }
        for serving in servings {
            if serving.owned.is_some() {
                if let Some(at) = self
                    .guest_serving_pool
                    .iter()
                    .position(|held| {
                        held.mix == serving.mix && held.plan.same_serving(&serving.plan)
                    })
                {
                    let old = self.guest_serving_pool.remove(at);
                    self.reclaim_serving(old);
                }
                self.guest_serving_pool.push(serving);
            } else {
                // A serving binding its source in place
                // drops here whole, its plan and source
                // lists returning to their pools beside
                // the fence that drained.
                self.reclaim_serving(serving);
            }
        }
        const SERVING_POOL_CAP_BYTES: u64 = 128 * 1024 * 1024;
        while self
            .guest_serving_pool
            .iter()
            .map(GuestServing::bytes)
            .sum::<u64>()
            > SERVING_POOL_CAP_BYTES
            && self.guest_serving_pool.len() > 1
        {
            let Some(at) = self
                .guest_serving_pool
                .iter()
                .enumerate()
                .min_by_key(|(_, serving)| serving.last_used)
                .map(|(at, _)| at)
            else {
                break;
            };
            let evicted = self.guest_serving_pool.remove(at);
            self.reclaim_serving(evicted);
            self.guest_serving_evicted += 1;
        }
    }

    /// Cross-chain serving counts whole, for the
    /// summary line: pool held, hits, evicted.
    pub(crate) fn guest_serving_summary(&self) -> (usize, u64, u64, u64) {
        (
            self.guest_serving_pool.len(),
            self.guest_serving_hits,
            self.guest_serving_evicted,
            self.guest_serving_scanned,
        )
    }

    pub(crate) fn guest_barriers(&self) -> u64 {
        self.guest_barriers.get()
    }

    pub(crate) fn guest_attachment_passes(&self) -> u64 {
        self.guest_attachment_passes
    }

    pub(crate) fn guest_bind_skips(&self) -> u64 {
        self.guest_bind_skips.get()
    }

    pub(crate) fn guest_gpu_ms_total(&self) -> f64 {
        self.guest_gpu_ms_total
    }

    /// The valid bits the bracketing stamps carry,
    /// for the summary line: the submitting family's
    /// own count where stamps record, zero where
    /// none do.
    pub(crate) fn guest_timestamp_valid_bits(&self) -> u32 {
        self.guest_timestamp_valid_bits
    }

    /// Guest pass build and record CPU time in
    /// milliseconds whole, for the summary line.
    pub(crate) fn guest_build_record_ms(&self) -> (f64, f64) {
        (
            self.guest_build_total.as_secs_f64() * 1000.0,
            self.guest_record_pass_total.as_secs_f64() * 1000.0,
        )
    }

    /// The two timestamp stamp buffers bracketing one
    /// guest submission, created once where the
    /// submitting queue family supports timestamps
    /// whole: its own valid bits from the device
    /// decision, never another graphics family's, so
    /// no stamp records on a queue that spells none.
    /// The start resets the pool and stamps query 0
    /// at the top of the pipe, the end stamps query 1
    /// at the bottom, so the finish reads the chain's
    /// GPU time whole beside the fence wait. `None`
    /// where unsupported, and the summary's gpu_ms
    /// stands still there.
    fn guest_timestamp_buffers(&mut self) -> Option<(vk::CommandBuffer, vk::CommandBuffer)> {
        if let Some(buffers) = self.guest_timestamp_buffers {
            return Some(buffers);
        }
        let valid_bits = self.decision.queues.timestamp_valid_bits;
        let properties = unsafe { self.instance.get_physical_device_properties(self.physical) };
        let period = properties.limits.timestamp_period;
        if valid_bits == 0 || period <= 0.0 || !period.is_finite() {
            return None;
        }
        let pool = unsafe {
            self.device.create_query_pool(
                &vk::QueryPoolCreateInfo::default()
                    .query_type(vk::QueryType::TIMESTAMP)
                    .query_count(2),
                None,
            )
        }
        .ok()?;
        let buffers = match unsafe {
            self.device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(self.prerender_pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(2),
            )
        } {
            Ok(buffers) => buffers,
            Err(_) => {
                unsafe { self.device.destroy_query_pool(pool, None) };
                return None;
            }
        };
        let (start, end) = (buffers[0], buffers[1]);
        let record = |buffer: vk::CommandBuffer, query: u32, stage: vk::PipelineStageFlags| unsafe {
            self.device
                .begin_command_buffer(buffer, &vk::CommandBufferBeginInfo::default())?;
            if query == 0 {
                self.device.cmd_reset_query_pool(buffer, pool, 0, 2);
            }
            self.device.cmd_write_timestamp(buffer, stage, pool, query);
            self.device.end_command_buffer(buffer)
        };
        if record(start, 0, vk::PipelineStageFlags::TOP_OF_PIPE).is_err()
            || record(end, 1, vk::PipelineStageFlags::BOTTOM_OF_PIPE).is_err()
        {
            unsafe {
                self.device.free_command_buffers(self.prerender_pool, &buffers);
                self.device.destroy_query_pool(pool, None);
            }
            return None;
        }
        self.guest_timestamp_pool = pool;
        self.guest_timestamp_valid_bits = valid_bits;
        self.guest_timestamp_period_ns = period;
        self.guest_timestamp_buffers = Some((start, end));
        Some((start, end))
    }

    /// Read the bracketing stamps after the fence
    /// drained and accumulate the chain GPU time,
    /// masked to the submitting family's valid bits
    /// whole: a chain crossing their wrap prices its
    /// ticks, never drops or reads past them.
    fn harvest_guest_timestamps(&mut self) {
        if self.guest_timestamp_pool == vk::QueryPool::null()
            || self.guest_timestamp_valid_bits == 0
        {
            return;
        }
        let mut stamps = [0u64; 2];
        let read = unsafe {
            self.device.get_query_pool_results(
                self.guest_timestamp_pool,
                0,
                &mut stamps,
                vk::QueryResultFlags::TYPE_64,
            )
        };
        if read.is_ok() {
            self.guest_gpu_ms_total += timestamp_delta_ms(
                stamps[0],
                stamps[1],
                self.guest_timestamp_valid_bits,
                self.guest_timestamp_period_ns,
            );
        }
    }

    /// The GPU bytes one resident image holds: every
    /// level at its halving extent, every layer, at the
    /// upload format's texel width.
    fn resident_bytes(plan: &GuestTexturePlan) -> u64 {
        let texel = plan.format.staging_bytes() as u64;
        (0..plan.levels.max(1))
            .map(|level| {
                u64::from((plan.width >> level).max(1))
                    * u64::from((plan.height >> level).max(1))
                    * texel
            })
            .sum::<u64>()
            * u64::from(plan.layers.max(1))
    }

    /// Whether one staged resident plan stands admitted
    /// to the cache at record, its image inside the cap
    /// whole: a plan past it uploads per scene and no
    /// later binding may stand on an entry never made.
    pub(crate) fn resident_admits(plan: &GuestTexturePlan) -> bool {
        Self::resident_bytes(plan) <= RESIDENT_TEXTURE_CAP_BYTES
    }

    /// Trim idle holders to the allocation pressure
    /// targets at a chain or scene open, where no
    /// flight or recording stands and nothing
    /// submitted names what evicts: graveyards first,
    /// then pooled surface images, least recently used
    /// resident textures sparing this epoch's planned
    /// set and every pending entry whole, least
    /// recently used pooled servings, and pooled host
    /// buffers last, as a chain retakes those shapes
    /// whole where the resident and serving evictions
    /// lower the live set recording stands on.
    /// Retained surfaces stand untouched: a planned
    /// load or sample names them whole. Past the
    /// targets the chain records inside the device
    /// count and every heap with their reserves whole,
    /// where the holders' byte caps together could
    /// cross either and refuse it at an allocation no
    /// cache named. Under heap pressure alone only
    /// holders standing on a pressured heap evict,
    /// never useful holders a wide heap beside it
    /// carries whole.
    /// Destroy pooled owned texture images oldest
    /// first while allocation pressure stands, their
    /// framebuffers beside them: idle destinations a
    /// later chain would reuse evict before resident
    /// or serving pictures a later chain may bind.
    fn trim_texture_image_pool(&mut self, target: u32) {
        while self.alloc_live.get() > target || self.heap_pressure_stands() {
            let Some(at) = self.guest_texture_image_pool.iter().position(|held| {
                self.alloc_live.get() > target
                    || self.allocation_on_pressured_heap(held.memory)
            }) else {
                break;
            };
            let held = self.guest_texture_image_pool.remove(at);
            self.destroy_texture_image_now(held.image, held.memory, held.view);
        }
    }

    fn trim_allocation_pressure(&mut self) {
        let target = allocation_pressure_target(self.alloc_max);
        if self.alloc_live.get() <= target && !self.heap_pressure_stands() {
            return;
        }
        let pressured = |recorder: &Self, memory: vk::DeviceMemory| {
            recorder.alloc_live.get() > target
                || recorder.allocation_on_pressured_heap(memory)
        };
        let before = self.alloc_live.get();
        self.flush_serving_graveyard();
        self.flush_guest_graveyard();
        while self.alloc_live.get() > target || self.heap_pressure_stands() {
            let Some(at) = self
                .guest_surfaces
                .pool
                .iter()
                .position(|image| pressured(self, image.memory))
            else {
                break;
            };
            let image = self.guest_surfaces.pool.remove(at);
            self.destroy_guest_image(image);
        }
        self.trim_texture_image_pool(target);
        while self.alloc_live.get() > target || self.heap_pressure_stands() {
            let Some(at) = self
                .guest_textures
                .iter()
                .enumerate()
                .filter(|(_, entry)| {
                    !entry.pending
                        && entry.epoch != self.guest_texture_epoch
                        && pressured(self, entry.memory)
                })
                .min_by_key(|(_, entry)| entry.last_used)
                .map(|(at, _)| at)
            else {
                break;
            };
            let entry = self.guest_textures.remove(at);
            self.guest_texture_bytes -= entry.bytes;
            self.guest_texture_evicted += 1;
            self.destroy_texture_image_now(entry.image, entry.memory, entry.view);
        }
        while self.alloc_live.get() > target || self.heap_pressure_stands() {
            let Some(at) = self
                .guest_serving_pool
                .iter()
                .enumerate()
                .filter(|(_, serving)| {
                    serving
                        .owned
                        .is_some_and(|(_, memory, _)| pressured(self, memory))
                })
                .min_by_key(|(_, serving)| serving.last_used)
                .map(|(at, _)| at)
            else {
                break;
            };
            let serving = self.guest_serving_pool.remove(at);
            self.guest_serving_evicted += 1;
            self.reclaim_serving(serving);
        }
        // Servings evicted above returned their images
        // to the pool whole; pressure still standing
        // destroys those returns here rather than
        // holding them beside the trim that named them.
        self.trim_texture_image_pool(target);
        while self.alloc_live.get() > target || self.heap_pressure_stands() {
            let Some((shape, at)) = self.host_pool.iter().find_map(|(shape, held)| {
                held.iter()
                    .position(|buffer| pressured(self, buffer.memory))
                    .map(|at| (*shape, at))
            }) else {
                break;
            };
            let held = self
                .host_pool
                .get_mut(&shape)
                .expect("pooled shape stands")
                .remove(at)
                .expect("pooled buffer stands");
            self.host_pool_held -= 1;
            if held.size > super::HOST_POOL_SMALL_MAX_BYTES {
                self.host_pool_large_held -= 1;
                self.host_pool_large_bytes -= held.size;
            } else {
                self.host_pool_small_bytes -= held.size;
            }
            self.destroy_host_buffer(held);
        }
        let trimmed = u64::from(before - self.alloc_live.get());
        self.alloc_trimmed.set(self.alloc_trimmed.get() + trimmed);
    }

    /// Evict least recently used resident textures to
    /// the cap after one insert, sparing this chain's
    /// own set under the ceiling and every pending
    /// entry whole; the evicted wait in the graveyard
    /// for the finish fence, as a recorded pass may
    /// still name them.
    fn evict_resident_textures(&mut self) {
        let ceiling = RESIDENT_TEXTURE_CAP_BYTES + RESIDENT_TEXTURE_CAP_BYTES / 2;
        while self.guest_texture_bytes > RESIDENT_TEXTURE_CAP_BYTES {
            let over_ceiling = self.guest_texture_bytes > ceiling;
            let Some(at) = self
                .guest_textures
                .iter()
                .enumerate()
                .filter(|(_, entry)| {
                    !entry.pending && (over_ceiling || entry.epoch != self.guest_texture_epoch)
                })
                .min_by_key(|(_, entry)| entry.last_used)
                .map(|(at, _)| at)
            else {
                break;
            };
            let entry = self.guest_textures.remove(at);
            self.guest_texture_bytes -= entry.bytes;
            self.guest_texture_evicted += 1;
            self.guest_texture_graveyard.push(entry);
        }
    }

    /// Drop every pending resident entry whole: its
    /// chain aborted or failed before the fence proved
    /// the upload landed, so no later hit may bind
    /// contents the GPU never received. The images wait
    /// in the graveyard for the caller's flush, where
    /// nothing recorded names them any more.
    fn drop_pending_textures(&mut self) {
        let mut kept = Vec::with_capacity(self.guest_textures.len());
        for mut entry in self.guest_textures.drain(..) {
            if entry.pending {
                self.guest_texture_bytes -= entry.bytes;
                entry.invalidated = true;
                self.guest_texture_graveyard.push(entry);
            } else {
                kept.push(entry);
            }
        }
        self.guest_textures = kept;
    }

    /// Invalidate every resident texture whose guest
    /// bytes a retained surface now overwrites: the
    /// captured texels no longer stand as what the
    /// guest memory holds. The images wait in the
    /// graveyard for the finish fence.
    pub(super) fn invalidate_resident_textures(&mut self, addr: u32, span: u64) {
        if addr == 0 || span == 0 {
            return;
        }
        let end = u64::from(addr).saturating_add(span);
        let mut kept = Vec::with_capacity(self.guest_textures.len());
        for mut entry in self.guest_textures.drain(..) {
            let entry_end = u64::from(entry.addr).saturating_add(entry.span);
            if entry.addr != 0
                && entry.span != 0
                && u64::from(entry.addr) < end
                && u64::from(addr) < entry_end
            {
                self.guest_texture_bytes -= entry.bytes;
                self.guest_texture_invalidated += 1;
                entry.invalidated = true;
                self.guest_texture_graveyard.push(entry);
            } else {
                kept.push(entry);
            }
        }
        self.guest_textures = kept;
    }

    /// Resident texture and sampler counts whole, for
    /// the summary line: hits, misses and uploads
    /// counted, entries and bytes held, evictions and
    /// retained-overwrite invalidations, samplers held.
    pub(crate) fn guest_texture_summary(
        &self,
    ) -> (u64, u64, u64, usize, u64, u64, u64, usize, u64, u64, u64, u64) {
        (
            self.guest_texture_hits,
            self.guest_texture_misses,
            self.guest_texture_uploads,
            self.guest_textures.len(),
            self.guest_texture_bytes,
            self.guest_texture_evicted,
            self.guest_texture_invalidated,
            self.guest_samplers.len(),
            self.guest_texture_servings,
            self.guest_texture_serving_dedup,
            self.guest_texture_staged,
            self.guest_texture_scanned,
        )
    }

    /// One serving standing whole for its chain, its
    /// sources named by the images they stand as now:
    /// the plan that built it, the view later draws
    /// bind, and every retained colour and plane source
    /// it read.
    fn guest_serving(
        &mut self,
        plan: GuestTexturePlan,
        view: vk::ImageView,
        view_identity: u64,
    ) -> GuestServing {
        // The source lists stand in pooled shells
        // reserving their exact counts once, priced
        // beside the held plan lists, where each
        // serving collected them afresh.
        let mut pricing = PlanListPricing::default();
        let mut colour = Self::take_widest_shell(&mut self.guest_serving_colour_shells);
        debug_assert!(colour.is_empty());
        let stood = colour.capacity();
        pricing.reserve(
            &mut colour,
            usize::from(plan.source.is_some())
                + plan
                    .direct_convert
                    .as_ref()
                    .map_or(0, |direct| usize::from(direct.count))
                + plan.crops.len()
                + plan.overlay_bytes.len(),
        );
        for key in plan.retained_keys() {
            let image = self.guest_sample_source(key).map(|(image, _, _)| image);
            pricing.push(&mut colour, (key, image));
        }
        pricing.stood(&colour, stood);
        let mut depth = Self::take_widest_shell(&mut self.guest_serving_depth_shells);
        debug_assert!(depth.is_empty());
        let stood = depth.capacity();
        pricing.reserve(
            &mut depth,
            usize::from(plan.depth.is_some()) + plan.injections.len(),
        );
        for (key, sample_only) in plan
            .depth
            .map(|sample| (sample.key, sample.sample_only))
            .into_iter()
            .chain(
                plan.injections
                    .iter()
                    .map(|injection| (injection.key, injection.sample_only)),
            )
        {
            let image = self
                .guest_depth_image(key, sample_only)
                .map(|(image, _)| image);
            pricing.push(&mut depth, (key, sample_only, image));
        }
        pricing.stood(&depth, stood);
        self.note_serving_plan_pricing(pricing);
        // A serving binding a standing owner's view
        // whole stands under that owner's identity, so
        // its descriptor skips across chains beside the
        // owner's own binds; an owned serving mints its
        // own and keeps it through the pool.
        let id = if view_identity != 0 {
            view_identity
        } else {
            self.next_desc_identity()
        };
        GuestServing {
            id,
            mix: plan.serving_mix(),
            plan,
            view,
            colour,
            depth,
            fresh: true,
            owned: None,
            last_used: 0,
        }
    }

    /// Whether a standing serving still answers its
    /// plan whole. An owned serving is a snapshot in
    /// its own image: it stands until a pass writing
    /// over its sources retires it after committing,
    /// or its plan stops matching, so source identity
    /// churn - an evicted, adopted or recreated surface
    /// - never rebuilds pixels that already stand
    /// whole. A serving binding a retained image
    /// direct stands only while every source still
    /// stands as the image it read, and, past the pass
    /// that built it, in the layout that read left it
    /// in - shader-read for a copied or painted colour
    /// source, read-only for a converted plane -
    /// because a dedup bind records no copy or
    /// conversion to transition it again and the
    /// commit names that layout whole. An exact colour
    /// source transitions by its plan in every pass
    /// that samples it, dedup or not, so its layout
    /// alone never holds the serving back.
    fn serving_stands(&self, serving: &GuestServing, plan: &GuestTexturePlan) -> bool {
        if serving.owned.is_some() {
            return true;
        }
        let exact = plan.source.is_some() && plan.crops.is_empty() && plan.overlay_bytes.is_empty();
        serving.colour.iter().all(|(key, image)| {
            self.guest_sample_source(*key)
                .is_some_and(|(standing, _, layout)| {
                    Some(standing) == *image
                        && (serving.fresh
                            || exact
                            || layout == vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                })
        }) && serving.depth.iter().all(|(key, sample_only, image)| {
            self.guest_depth_image(*key, *sample_only)
                .is_some_and(|(standing, layout)| {
                    Some(standing) == *image
                        && (serving.fresh
                            || layout == vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL)
                })
        })
    }

    /// The component mapping one four-lane selector
    /// routes a view through, `None` for the plain
    /// spelling.
    fn routed_components(swizzle: u32) -> Option<vk::ComponentMapping> {
        use vk::ComponentSwizzle as Lane;
        match swizzle {
            1 => Some(vk::ComponentMapping {
                r: Lane::B,
                g: Lane::G,
                b: Lane::R,
                a: Lane::A,
            }),
            2 => Some(vk::ComponentMapping {
                r: Lane::A,
                g: Lane::B,
                b: Lane::G,
                a: Lane::R,
            }),
            3 => Some(vk::ComponentMapping {
                r: Lane::G,
                g: Lane::B,
                b: Lane::A,
                a: Lane::R,
            }),
            _ => None,
        }
    }

    /// The one-lane selector routing over a view whose
    /// first lane stands whole, `None` for selector
    /// zero, whose routing the format's own fill spells
    /// - the lane, then zero, zero, one.
    fn one_lane_components(selector: u32) -> Option<vk::ComponentMapping> {
        use vk::ComponentSwizzle as Lane;
        let lanes = |r: Lane, g: Lane, b: Lane, a: Lane| {
            Some(vk::ComponentMapping { r, g, b, a })
        };
        match selector {
            1 => lanes(Lane::R, Lane::ZERO, Lane::ZERO, Lane::ZERO),
            2 => lanes(Lane::R, Lane::ONE, Lane::ONE, Lane::ONE),
            3 => lanes(Lane::R, Lane::R, Lane::R, Lane::R),
            4 => lanes(Lane::R, Lane::R, Lane::R, Lane::ZERO),
            5 => lanes(Lane::R, Lane::R, Lane::R, Lane::ONE),
            6 => lanes(Lane::ZERO, Lane::ZERO, Lane::ZERO, Lane::R),
            7 => lanes(Lane::ONE, Lane::ONE, Lane::ONE, Lane::R),
            _ => None,
        }
    }

    /// The component mapping routing one converted
    /// plane image's stored lanes as its selector
    /// declares: the one-lane table over the single
    /// stored lane, and X8U24's pair swapped or plain
    /// over zero and one, selector one standing plain
    /// under the pair format's own fill.
    fn depth_convert_components(
        spelling: super::super::texture::DepthSpelling,
    ) -> Option<vk::ComponentMapping> {
        use vk::ComponentSwizzle as Lane;
        if spelling.base_format == 0x15 {
            (spelling.selector == 0).then_some(vk::ComponentMapping {
                r: Lane::G,
                g: Lane::R,
                b: Lane::ZERO,
                a: Lane::ONE,
            })
        } else {
            Self::one_lane_components(spelling.selector)
        }
    }

    /// The view format one direct conversion spelling
    /// binds a retained surface through, with the
    /// component mapping its selector routes: signed
    /// bytes whole, the ten-bit lanes in their packed
    /// word both ways, the two-lane unorm, signed and
    /// float halves under the two-lane routing, the
    /// float lane under the one-lane routing, the
    /// packed floats through the half-float attachment
    /// itself (the outer lanes swapping at selector
    /// one, and alpha one where the guest form stores
    /// no alpha lane), and the raw64 words
    /// reinterpreted as four halves or two floats.
    /// `None` beside every spelling that still
    /// converts.
    fn direct_view(
        base_format: u32,
        selector: u32,
    ) -> Option<(vk::Format, Option<vk::ComponentMapping>)> {
        use vk::ComponentSwizzle as Lane;
        let two_lane = |r: Lane, g: Lane, b: Lane, a: Lane| {
            Some(vk::ComponentMapping { r, g, b, a })
        };
        let two_lane_routing = match selector {
            1 => two_lane(Lane::R, Lane::G, Lane::ZERO, Lane::ZERO),
            2 => two_lane(Lane::R, Lane::R, Lane::R, Lane::G),
            3 => two_lane(Lane::G, Lane::G, Lane::G, Lane::R),
            4 => two_lane(Lane::R, Lane::G, Lane::R, Lane::G),
            5 => two_lane(Lane::G, Lane::R, Lane::ZERO, Lane::ZERO),
            _ => None,
        };
        // The one-lane routing over a float lane view,
        // whose own sample stands the first lane whole.
        let one_lane_routing = Self::one_lane_components(selector);
        match base_format {
            0x0d => Some((
                vk::Format::R8G8B8A8_SNORM,
                Self::routed_components(selector),
            )),
            // The ten-bit word: the low lanes stand red,
            // green, blue under selector zero and blue,
            // green, red under selector one, alpha in
            // the top two bits either way.
            0x0e => Some((
                if selector == 1 {
                    vk::Format::A2R10G10B10_UNORM_PACK32
                } else {
                    vk::Format::A2B10G10R10_UNORM_PACK32
                },
                None,
            )),
            0x0f..=0x11 => Some((
                match base_format {
                    0x0f => vk::Format::R16G16_UNORM,
                    0x10 => vk::Format::R16G16_SNORM,
                    _ => vk::Format::R16G16_SFLOAT,
                },
                two_lane_routing,
            )),
            0x12 => Some((vk::Format::R32_SFLOAT, one_lane_routing)),
            0x19 | 0x1a | 0x9a => Some((
                vk::Format::R16G16B16A16_SFLOAT,
                match (base_format, selector) {
                    (0x9a, 0) => None,
                    (0x9a, _) => two_lane(Lane::B, Lane::G, Lane::R, Lane::A),
                    (_, 0) => two_lane(Lane::R, Lane::G, Lane::B, Lane::ONE),
                    (_, _) => two_lane(Lane::B, Lane::G, Lane::R, Lane::ONE),
                },
            )),
            0x1b..=0x1d => Some((
                match base_format {
                    0x1b => vk::Format::R16G16B16A16_SFLOAT,
                    0x1c => vk::Format::R16G16B16A16_UNORM,
                    _ => vk::Format::R16G16B16A16_SNORM,
                },
                Self::routed_components(selector),
            )),
            0x1e => Some((vk::Format::R32G32_SFLOAT, two_lane_routing)),
            _ => None,
        }
    }

    /// Whether this device samples one direct
    /// conversion's view format, and filters it
    /// linearly where it does; planning binds direct
    /// only where the format samples whole and spells
    /// the sampler's linear ask against it.
    pub(crate) fn direct_filter_linear(&self, base_format: u32) -> Option<bool> {
        let (format, _) = Self::direct_view(base_format, 0)?;
        let features = unsafe {
            self.instance
                .get_physical_device_format_properties(self.physical, format)
        }
        .optimal_tiling_features;
        features
            .contains(vk::FormatFeatureFlags::SAMPLED_IMAGE)
            .then(|| {
                features.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR)
            })
    }

    /// Whether this device filters one retained depth
    /// format linearly sampled; planning binds a float
    /// depth lane direct only where it filters as the
    /// descriptor asks.
    pub(crate) fn depth_filter_linear(&self, format_word: i32) -> bool {
        unsafe {
            self.instance.get_physical_device_format_properties(
                self.physical,
                vk::Format::from_raw(format_word),
            )
        }
        .optimal_tiling_features
        .contains(
            vk::FormatFeatureFlags::SAMPLED_IMAGE
                | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR,
        )
    }

    /// One texture image whole - created, bound and
    /// viewed, routed where a selector stands, cube
    /// compatible and viewed as a cube where six layers
    /// stand for a cube sampler - or nothing standing
    /// where any step fails.
    #[allow(clippy::too_many_arguments)]
    fn guest_texture_image(
        &mut self,
        width: u32,
        height: u32,
        levels: u32,
        layers: u32,
        cube: bool,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
        components: Option<vk::ComponentMapping>,
    ) -> Result<(vk::Image, vk::DeviceMemory, vk::ImageView), RecorderError> {
        // A gamma image stands mutable: its decode
        // renders through the plain view of the same
        // texels the sampler reads as sRGB.
        let mutable = format == vk::Format::R8G8B8A8_SRGB;
        let flags = (if cube {
            vk::ImageCreateFlags::CUBE_COMPATIBLE
        } else {
            vk::ImageCreateFlags::empty()
        }) | if mutable {
            vk::ImageCreateFlags::MUTABLE_FORMAT
        } else {
            vk::ImageCreateFlags::empty()
        };
        self.judge_image_use(format, width, height, levels, layers, 1, usage, flags)?;
        // A pooled image of exactly this shape stands
        // whole past its chain's fence: its contents
        // and layout are whatever its last chain left,
        // and every caller spells its start whole - a
        // conversion pass loading nothing, a barrier
        // from undefined, a clear - exactly as it does
        // for a created image, so the image, memory
        // and view answer here with no creation beside
        // the work the chain must redo.
        let shape = TextureImageShape {
            width,
            height,
            levels,
            layers,
            cube,
            format,
            usage,
            components: components.map(|mapping| {
                [
                    mapping.r.as_raw() as u32,
                    mapping.g.as_raw() as u32,
                    mapping.b.as_raw() as u32,
                    mapping.a.as_raw() as u32,
                ]
            }),
        };
        if let Some(at) = self
            .guest_texture_image_pool
            .iter()
            .position(|held| held.shape == shape)
        {
            let held = self.guest_texture_image_pool.swap_remove(at);
            self.guest_texture_image_reused += 1;
            self.guest_texture_image_shapes.push((held.image, shape));
            return Ok((held.image, held.memory, held.view));
        }
        self.guest_texture_image_created += 1;
        let image = unsafe {
            self.device.create_image(
                &vk::ImageCreateInfo::default()
                    .flags(flags)
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(format)
                    .extent(vk::Extent3D {
                        width,
                        height,
                        depth: 1,
                    })
                    .mip_levels(levels.max(1))
                    .array_layers(layers.max(1))
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(usage)
                    .initial_layout(vk::ImageLayout::UNDEFINED),
                None,
            )
        }?;
        let built = (|| -> Result<(vk::DeviceMemory, vk::ImageView), RecorderError> {
            let memory = self.allocate(
                unsafe { self.device.get_image_memory_requirements(image) },
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            )?;
            let bound = (|| -> Result<vk::ImageView, RecorderError> {
                unsafe { self.device.bind_image_memory(image, memory, 0) }?;
                let mut view_info = vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(if cube {
                        vk::ImageViewType::CUBE
                    } else {
                        vk::ImageViewType::TYPE_2D
                    })
                    .format(format)
                    .subresource_range(vk::ImageSubresourceRange {
                        level_count: levels.max(1),
                        layer_count: layers.max(1),
                        ..colour_range()
                    });
                if let Some(components) = components {
                    view_info = view_info.components(components);
                }
                Ok(unsafe { self.device.create_image_view(&view_info, None) }?)
            })();
            match bound {
                Ok(view) => Ok((memory, view)),
                Err(why) => {
                    self.free_allocation(memory);
                    Err(why)
                }
            }
        })();
        match built {
            Ok((memory, view)) => {
                self.guest_texture_image_shapes.push((image, shape));
                Ok((image, memory, view))
            }
            Err(why) => {
                unsafe { self.device.destroy_image(image, None) };
                Err(why)
            }
        }
    }

    /// Return one owned texture image to the pool by
    /// the shape it stands created under, evicting
    /// the oldest held images where the return stands
    /// past the pool caps whole. The caller proved
    /// nothing submitted names it: the finish fence
    /// completed, the device idled, or it never
    /// recorded. An image no standing shape names
    /// destroys here, never pooling under a guessed
    /// shape.
    pub(super) fn recycle_texture_image(
        &mut self,
        image: vk::Image,
        memory: vk::DeviceMemory,
        view: vk::ImageView,
    ) {
        let Some(at) = self
            .guest_texture_image_shapes
            .iter()
            .position(|(held, _)| *held == image)
        else {
            self.destroy_texture_image_now(image, memory, view);
            return;
        };
        let (_, shape) = self.guest_texture_image_shapes.swap_remove(at);
        if shape.bytes() > TEXTURE_IMAGE_POOL_BYTES {
            self.destroy_texture_image_now(image, memory, view);
            return;
        }
        while self.guest_texture_image_pool.len() >= TEXTURE_IMAGE_POOL_CAP
            || self
                .guest_texture_image_pool
                .iter()
                .map(|held| held.shape.bytes())
                .sum::<u64>()
                + shape.bytes()
                > TEXTURE_IMAGE_POOL_BYTES
        {
            let oldest = self.guest_texture_image_pool.remove(0);
            self.destroy_texture_image_now(oldest.image, oldest.memory, oldest.view);
        }
        self.guest_texture_image_pool.push(PooledTextureImage {
            shape,
            image,
            memory,
            view,
        });
    }

    /// Destroy one owned texture image whole now,
    /// its pooled framebuffers beside it, where
    /// allocation pressure or the pool caps name it
    /// rather than a later chain's reuse.
    pub(super) fn destroy_texture_image_now(
        &mut self,
        image: vk::Image,
        memory: vk::DeviceMemory,
        view: vk::ImageView,
    ) {
        self.drop_aux_framebuffers(view);
        if let Some(at) = self
            .guest_texture_image_shapes
            .iter()
            .position(|(held, _)| *held == image)
        {
            self.guest_texture_image_shapes.swap_remove(at);
        }
        unsafe {
            self.device.destroy_image_view(view, None);
            self.device.destroy_image(image, None);
            self.free_allocation(memory);
        }
    }

    /// One finished owned texture image stands
    /// pooled by shape past its fence, as
    /// [`Self::recycle_texture_image`] spells.
    pub(super) fn destroy_texture_image(
        &mut self,
        image: vk::Image,
        memory: vk::DeviceMemory,
        view: vk::ImageView,
    ) {
        self.recycle_texture_image(image, memory, view);
    }

    /// Pooled owned texture images held and the
    /// created and reused counts, for the summary.
    pub(crate) fn guest_texture_image_summary(&self) -> (usize, u64, u64) {
        (
            self.guest_texture_image_pool.len(),
            self.guest_texture_image_created,
            self.guest_texture_image_reused,
        )
    }

    fn guest_texture(
        &mut self,
        pool: vk::DescriptorPool,
        plan: &GuestTexturePlan,
    ) -> Result<GuestTextureObjects, RecorderError> {
        // The selector a routed spelling names, zero
        // where the descriptor uploads or converts: an
        // upload's texels stand decoded through it
        // already, and the conversion shader routes its
        // own lanes.
        let selector = match plan.retained {
            Some(RetainedSpelling::Routed(selector)) => selector,
            _ => 0,
        };
        // A plain upload answers from the resident
        // cache where its proven identity stands: the
        // decode identity proves the hit without reading
        // the texels, and where no identity stands the
        // pinned texels compare whole, so changed
        // contents under one identity miss. Planning
        // already proved a hit by identity where it
        // staged nothing, and that plan stands empty
        // whole here; a staged plan compares pinned
        // whole as it always has. A hit binds the
        // resident image and cached sampler and records
        // no upload; a miss creates the image pending
        // its fence, uploads once in the prerender half
        // as any owned texture does, and every later
        // draw or chain naming it hits. A texture too
        // large for the cap alone uploads per scene as
        // it always has.
        if let Some(key) = Self::resident_key(plan) {
            let identity = plan.resident.as_ref().expect("resident key judged");
            let planned_hit = plan.texels.is_empty();
            self.guest_texture_clock += 1;
            let clock = self.guest_texture_clock;
            let standing = self.resident_place(key, |entry| {
                if planned_hit {
                    entry.proves(identity)
                } else {
                    entry
                        .pinned
                        .as_ref()
                        .is_none_or(|pinned| pinned.as_slice() == plan.texels.as_slice())
                }
            });
            if let Some(at) = standing {
                self.guest_textures[at].last_used = clock;
                self.guest_textures[at].epoch = self.guest_texture_epoch;
                // The same decode bound at a new guest
                // address names those bytes now: a
                // retained write over them invalidates
                // this copy, not the address it first
                // uploaded from.
                self.guest_textures[at].addr = identity.addr;
                self.guest_textures[at].span = identity.span;
                // A staged plan that hits here proved
                // its texels whole against the pinned
                // copy, so the entry adopts its decode
                // handles as proof: later bindings of
                // that decode - this scene's stripped
                // replays first - prove by identity
                // instead of staging to compare again.
                if !planned_hit {
                    self.guest_textures[at].source =
                        ResidentSource::of(&identity.source, false);
                    if let Some(mips) = &identity.mips_source {
                        self.guest_textures[at].mips_source =
                            Some(ResidentSource::of(mips, true));
                    }
                }
                let view = self.guest_textures[at].view;
                let view_identity = self.guest_textures[at].id;
                let sampler = self.guest_sampler(plan.sampler)?;
                self.guest_texture_hits += 1;
                return Ok(GuestTextureObjects {
                    owned: None,
                    crops: Vec::new(),
                    owned_view: None,
                    convert: None,
                    depth_convert: None,
                    patch: None,
                    overlay_patch: None,
                    view,
                    view_identity,
                    sampler,
                    resident: false,
                });
            }
            if planned_hit {
                // Planning proved this hit and staged
                // nothing, so no upload stands to fall
                // back on. An entry evicted past the
                // ceiling while this pass recorded still
                // serves whole from the graveyard, its
                // image alive until the finish fence, as
                // the proven planned hit binds its held
                // image. An invalidated or dropped entry
                // serves nothing: the scene refuses whole
                // rather than sampling contents that no
                // longer stand.
                let Some((view, view_identity)) = self
                    .guest_texture_graveyard
                    .iter()
                    .find(|entry| entry.key == key && !entry.invalidated && entry.proves(identity))
                    .map(|entry| (entry.view, entry.id))
                else {
                    return Err(RecorderError::Refused(PlanRefusal::GuestShape(format!("record.resident_planned_hit_gone;identity={:#x};decode={:#x};mips_decode={:#x};addr={:#x};extent={}x{};levels={};layers={};spelling={};staged_len={};graveyard={}", identity.identity, identity.decode_id, identity.mips_decode_id, identity.addr, plan.width, plan.height, plan.levels, plan.layers, identity.spelling, identity.staged_len, self.guest_texture_graveyard.len()))));
                };
                let sampler = self.guest_sampler(plan.sampler)?;
                self.guest_texture_hits += 1;
                return Ok(GuestTextureObjects {
                    owned: None,
                    crops: Vec::new(),
                    owned_view: None,
                    convert: None,
                    depth_convert: None,
                    patch: None,
                    overlay_patch: None,
                    view,
                    view_identity,
                    sampler,
                    resident: false,
                });
            }
            self.guest_texture_misses += 1;
            self.guest_texture_uploads += 1;
            let bytes = Self::resident_bytes(plan);
            // The resident image transfers both ways
            // whichever spelling first uploaded it, so
            // it stands only where the format carries
            // the transfer back out and the image answer
            // carries the shape at that usage whole;
            // short either, the upload stands owned per
            // scene as a texture past the cap does,
            // never a scene refused for a cache.
            let resident_use = ImageUse {
                sampled: true,
                colour_attachment: false,
                transfer_src: true,
                transfer_dst: true,
            };
            if bytes <= RESIDENT_TEXTURE_CAP_BYTES
                && self.upload_format_features(plan.format).transfer_src
                && self.upload_image_fits(
                    plan.format,
                    plan.width,
                    plan.height,
                    plan.levels,
                    resident_use,
                    plan.layers,
                    plan.cube,
                )
            {
                let staging = self.take_host_buffer(
                    plan.texels.len() as u64,
                    vk::BufferUsageFlags::TRANSFER_SRC,
                )?;
                if let Err(why) = self.write_host(staging.mapped, staging.memory, &plan.texels) {
                    self.release_host_buffer(staging);
                    return Err(why);
                }
                let sampler = match self.guest_sampler(plan.sampler) {
                    Ok(sampler) => sampler,
                    Err(why) => {
                        self.release_host_buffer(staging);
                        return Err(why);
                    }
                };
                // Generation blits each level down from
                // the one below it, so the resident image
                // carries both transfer directions
                // whichever spelling first uploaded it.
                let (image, image_memory, view) = match self.guest_texture_image(
                    plan.width,
                    plan.height,
                    plan.levels,
                    plan.layers,
                    plan.cube,
                    vk_upload_format(plan.format),
                    vk_image_use(resident_use),
                    None,
                ) {
                    Ok(owned) => owned,
                    Err(why) => {
                        self.release_host_buffer(staging);
                        return Err(why);
                    }
                };
                let pinned = (identity.decode_id == 0
                    || (identity.spelling == 2 && identity.mips_decode_id == 0))
                    .then(|| plan.texels.clone());
                let view_identity = self.next_desc_identity();
                self.guest_textures.push(ResidentTexture {
                    id: view_identity,
                    key,
                    addr: identity.addr,
                    span: identity.span,
                    image,
                    memory: image_memory,
                    view,
                    bytes,
                    last_used: clock,
                    epoch: self.guest_texture_epoch,
                    pending: true,
                    pinned,
                    source: ResidentSource::of(&identity.source, false),
                    mips_source: identity
                        .mips_source
                        .as_ref()
                        .map(|mips| ResidentSource::of(mips, true)),
                    invalidated: false,
                });
                // The pending entry stands at the
                // cache's tail whole: its later bindings
                // this scene answer that place instead
                // of scanning to it a draw, and an
                // eviction moving it falls back to the
                // scan beside the proof whole.
                self.guest_texture_places[key.slot()] =
                    Some((key, self.guest_textures.len() - 1));
                self.guest_texture_bytes += bytes;
                self.evict_resident_textures();
                return Ok(GuestTextureObjects {
                    owned: Some((image, image_memory, view, Some(staging))),
                    crops: Vec::new(),
                    owned_view: None,
                    convert: None,
                    depth_convert: None,
                    patch: None,
                    overlay_patch: None,
                    view,
                    view_identity,
                    sampler,
                    resident: true,
                });
            }
        }
        // A retained plane converts exact into its own
        // image in the prerender half: the aspect views
        // this scene makes over the retained image, the
        // auxiliary draw reading them, and no captured
        // texels anywhere. A surface that no longer
        // stands refuses rather than sampling a guessed
        // plane, and every failure past the sampler
        // destroys what stands.
        if let Some(sample) = plan.depth {
            let (source, _) = self
                .guest_depth_image(sample.key, sample.sample_only)
                .ok_or(RecorderError::Refused(PlanRefusal::GuestShape(format!("record.depth_sample_source_gone;key={:?};sample_only={}", sample.key, sample.sample_only))))?;
            let source_format =
                super::super::state::DepthFormat::from_word(sample.key.format_word as u32)
                    .ok_or(RecorderError::Refused(PlanRefusal::GuestShape(format!("record.depth_sample_format;format_word={}", sample.key.format_word))))?;
            let sampler = self.guest_sampler(plan.sampler)?;
            // A float depth lane binds the depth aspect
            // direct: the sampled depth stands in the
            // red lane whole and the selector routes
            // the view's components over it, the same
            // routing the conversion shader spelled,
            // with no image, copy or decode pass
            // rebuilding the serving a frame.
            if sample.direct {
                use vk::ComponentSwizzle as Lane;
                let components = match sample.spelling.selector {
                    1 => (Lane::R, Lane::ZERO, Lane::ZERO, Lane::ZERO),
                    2 => (Lane::R, Lane::ONE, Lane::ONE, Lane::ONE),
                    3 => (Lane::R, Lane::R, Lane::R, Lane::R),
                    4 => (Lane::R, Lane::R, Lane::R, Lane::ZERO),
                    5 => (Lane::R, Lane::R, Lane::R, Lane::ONE),
                    6 => (Lane::ZERO, Lane::ZERO, Lane::ZERO, Lane::R),
                    7 => (Lane::ONE, Lane::ONE, Lane::ONE, Lane::R),
                    _ => (Lane::R, Lane::ZERO, Lane::ZERO, Lane::ONE),
                };
                let view = unsafe {
                    self.device.create_image_view(
                        &vk::ImageViewCreateInfo::default()
                            .image(source)
                            .view_type(vk::ImageViewType::TYPE_2D)
                            .format(vk::Format::from_raw(sample.key.format_word))
                            .components(vk::ComponentMapping {
                                r: components.0,
                                g: components.1,
                                b: components.2,
                                a: components.3,
                            })
                            .subresource_range(vk::ImageSubresourceRange {
                                aspect_mask: vk::ImageAspectFlags::DEPTH,
                                base_mip_level: 0,
                                level_count: 1,
                                base_array_layer: 0,
                                layer_count: 1,
                            }),
                        None,
                    )
                }?;
                return Ok(GuestTextureObjects {
                    owned: None,
                    crops: Vec::new(),
                    owned_view: Some(view),
                    convert: None,
                    depth_convert: None,
                    patch: None,
                    overlay_patch: None,
                    view,
                    view_identity: 0,
                    sampler,
                    resident: false,
                });
            }
            let built = (|| -> Result<GuestTextureObjects, RecorderError> {
                // The sampled view routes the stored
                // lanes whole; the conversion writes
                // through its own plain view below, so
                // no attachment ever stands behind a
                // component mapping.
                let (image, image_memory, view) = self.guest_texture_image(
                    plan.width,
                    plan.height,
                    plan.levels,
                    1,
                    false,
                    vk::Format::from_raw(sample.format_word as i32),
                    vk::ImageUsageFlags::SAMPLED
                        | vk::ImageUsageFlags::COLOR_ATTACHMENT
                        | if plan.generate_mips {
                            vk::ImageUsageFlags::TRANSFER_SRC
                                | vk::ImageUsageFlags::TRANSFER_DST
                        } else {
                            vk::ImageUsageFlags::empty()
                        },
                    Self::depth_convert_components(sample.spelling),
                )?;
                let converted = (|| -> Result<GuestDepthConvert, RecorderError> {
                    let aspects = [
                        (
                            sample.spelling.needs_depth(),
                            0,
                            vk::ImageAspectFlags::DEPTH,
                        ),
                        (
                            sample.spelling.needs_stencil(),
                            u32::from(sample.spelling.needs_depth()),
                            vk::ImageAspectFlags::STENCIL,
                        ),
                    ];
                    // The aspect views and the plain
                    // destination view in a pooled shell
                    // reserving them exact once, their
                    // source pairs in a standing array on
                    // the stack beside them, where both
                    // lists grew from empty a texture.
                    let mut views = take_shell(
                        &mut self.guest_view_shells,
                        aspects.iter().filter(|&&(needed, _, _)| needed).count() + 1,
                        &mut self.guest_inner_list_allocs,
                        &mut self.guest_inner_list_bytes,
                        &mut self.guest_inner_list_reused,
                    );
                    let mut sources = [(0, <vk::ImageView as ash::vk::Handle>::from_raw(0)); 2];
                    let mut source_count = 0usize;
                    for (needed, binding, aspect) in aspects {
                        if !needed {
                            continue;
                        }
                        let aspect_view = unsafe {
                            self.device.create_image_view(
                                &vk::ImageViewCreateInfo::default()
                                    .image(source)
                                    .view_type(vk::ImageViewType::TYPE_2D)
                                    .format(vk::Format::from_raw(sample.key.format_word))
                                    .subresource_range(vk::ImageSubresourceRange {
                                        aspect_mask: aspect,
                                        base_mip_level: 0,
                                        level_count: 1,
                                        base_array_layer: 0,
                                        layer_count: 1,
                                    }),
                                None,
                            )
                        };
                        match aspect_view {
                            Ok(aspect_view) => {
                                views.push(aspect_view);
                                sources[source_count] = (binding, aspect_view);
                                source_count += 1;
                            }
                            Err(why) => {
                                for view in views.drain(..) {
                                    unsafe { self.device.destroy_image_view(view, None) };
                                }
                                return_shell(
                                    &mut self.guest_view_shells,
                                    views,
                                    GUEST_INNER_SHELL_CAP,
                                    GUEST_VIEW_SHELL_CAPACITY,
                                );
                                return Err(why.into());
                            }
                        }
                    }
                    // The plain destination view the
                    // conversion attaches, beside the
                    // routed view the draw samples; it
                    // dies with the aspect views whole.
                    // Where the sampled view already
                    // spells that plain view whole - one
                    // level, no routing - it attaches
                    // direct and stands pooled beside
                    // its image, framebuffer and all.
                    let dest_view_separate = plan.levels != 1
                        || Self::depth_convert_components(sample.spelling).is_some();
                    let dest_view = if !dest_view_separate {
                        view
                    } else {
                        match unsafe {
                        self.device.create_image_view(
                            &vk::ImageViewCreateInfo::default()
                                .image(image)
                                .view_type(vk::ImageViewType::TYPE_2D)
                                .format(vk::Format::from_raw(sample.format_word as i32))
                                .subresource_range(vk::ImageSubresourceRange {
                                    level_count: 1,
                                    layer_count: 1,
                                    ..colour_range()
                                }),
                            None,
                        )
                    } {
                        Ok(dest_view) => {
                            views.push(dest_view);
                            dest_view
                        }
                        Err(why) => {
                            for view in views.drain(..) {
                                unsafe { self.device.destroy_image_view(view, None) };
                            }
                            return_shell(
                                &mut self.guest_view_shells,
                                views,
                                GUEST_INNER_SHELL_CAP,
                                GUEST_VIEW_SHELL_CAPACITY,
                            );
                            return Err(why.into());
                        }
                        }
                    };
                    let draw = match self.prepare_depth_convert(
                        pool,
                        AuxKind::DepthConvert {
                            // The shader stores lanes alone;
                            // the selector routes the sampled
                            // view, so one pipeline serves
                            // every selector of a spelling.
                            spelling: super::super::texture::DepthSpelling {
                                selector: 0,
                                ..sample.spelling
                            },
                            samples: sample.key.samples,
                            expand: sample.expand,
                            format_word: sample.format_word,
                        },
                        &sources[..source_count],
                        dest_view,
                        plan.width,
                        plan.height,
                    ) {
                        Ok(draw) => draw,
                        Err(why) => {
                            for view in views.drain(..) {
                                unsafe { self.device.destroy_image_view(view, None) };
                            }
                            return_shell(
                                &mut self.guest_view_shells,
                                views,
                                GUEST_INNER_SHELL_CAP,
                                GUEST_VIEW_SHELL_CAPACITY,
                            );
                            return Err(why);
                        }
                    };
                    Ok(GuestDepthConvert {
                        source,
                        aspect: vk::ImageAspectFlags::from_raw(source_format.aspect_word()),
                        views,
                        dest_view,
                        dest_view_separate,
                        draw,
                    })
                })();
                match converted {
                    Ok(depth_convert) => Ok(GuestTextureObjects {
                        owned: Some((image, image_memory, view, None)),
                        crops: Vec::new(),
                        owned_view: None,
                        convert: None,
                        depth_convert: Some(depth_convert),
                        patch: None,
                        overlay_patch: None,
                        view,
                        view_identity: 0,
                        sampler,
                        resident: false,
                    }),
                    Err(why) => {
                        self.destroy_texture_image(image, image_memory, view);
                        Err(why)
                    }
                }
            })();
            return built;
        }
        // An exact retained source binds its own image:
        // no upload stands, and the captured texels are
        // stale. A source that no longer stands refuses
        // rather than sampling a guessed surface.
        if let Some(key) = plan
            .source
            .filter(|_| plan.crops.is_empty() && plan.overlay_bytes.is_empty())
        {
            let (image, view, _) = self
                .guest_sample_source(key)
                .ok_or(RecorderError::Refused(PlanRefusal::GuestShape(format!("record.retained_source_gone;key={:?}", key))))?;
            // The four-lane selector routes the view's
            // components whole, as the decode routes its
            // lanes, and a gamma descriptor reads the
            // same texels through the sRGB view: the
            // surface stands, only the sample's spelling
            // moves. A direct conversion reinterprets
            // the same texels through its own view
            // format and routing instead, no copy or
            // decode pass standing between the surface
            // and the draw.
            let (format, components) = match plan.retained {
                Some(RetainedSpelling::Convert {
                    base_format,
                    selector,
                }) => Self::direct_view(base_format, selector).ok_or_else(|| {
                    RecorderError::Refused(PlanRefusal::GuestShape(format!(
                        "record.direct_spelling;base_format={base_format:#x}"
                    )))
                })?,
                _ => (
                    vk_upload_format(plan.format),
                    Self::routed_components(selector),
                ),
            };
            let (view, owned_view) = if components.is_none() && format == colour_format(key.kind())
            {
                (view, None)
            } else {
                let mut info = vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(format)
                    .subresource_range(colour_range());
                if let Some(components) = components {
                    info = info.components(components);
                }
                let routed = unsafe { self.device.create_image_view(&info, None) }?;
                (routed, Some(routed))
            };
            let sampler = match self.guest_sampler(plan.sampler) {
                Ok(sampler) => sampler,
                Err(why) => {
                    if let Some(view) = owned_view {
                        unsafe { self.device.destroy_image_view(view, None) };
                    }
                    return Err(why);
                }
            };
            return Ok(GuestTextureObjects {
                owned: None,
                crops: Vec::new(),
                owned_view,
                convert: None,
                depth_convert: None,
                patch: None,
                overlay_patch: None,
                view,
                view_identity: if owned_view.is_none() {
                    self.guest_sample_identity(key)
                } else {
                    0
                },
                sampler,
                resident: false,
            });
        }
        // A window texture owns its image the same way
        // and copies its overlay rectangles out of the
        // retained sources at record; texels stage where
        // they stand, an upload whole or the zero base
        // under partial crops. A packed spelling copies
        // into a raw image instead and decodes it into
        // the owned image, so the owned image attaches
        // where an upload's receives transfers. Every
        // crop source resolves before anything is
        // created, so a surface that no longer stands
        // refuses whole.
        // The crops in a pooled shell reserving their
        // exact count once, where the list reserved
        // exact and died with the texture a scene; a
        // texture spelling no crop takes no shell.
        let mut crops = if plan.crops.is_empty() {
            Vec::new()
        } else {
            take_shell(
                &mut self.guest_crop_shells,
                plan.crops.len(),
                &mut self.guest_inner_list_allocs,
                &mut self.guest_inner_list_bytes,
                &mut self.guest_inner_list_reused,
            )
        };
        for crop in &plan.crops {
            let Some((image, _, _)) = self.guest_sample_source(crop.key) else {
                return_shell(
                    &mut self.guest_crop_shells,
                    crops,
                    GUEST_INNER_SHELL_CAP,
                    GUEST_CROP_SHELL_CAPACITY,
                );
                return Err(RecorderError::Refused(PlanRefusal::GuestShape(format!("record.crop_source_gone;key={:?};rect={},{},{}x{}", crop.key, crop.src_x, crop.src_y, crop.width, crop.height))));
            };
            crops.push((image, *crop));
        }
        let staging = if plan.texels.is_empty() {
            None
        } else {
            let staging = match self
                .take_host_buffer(plan.texels.len() as u64, vk::BufferUsageFlags::TRANSFER_SRC)
            {
                Ok(staging) => staging,
                Err(why) => {
                    return_shell(
                        &mut self.guest_crop_shells,
                        crops,
                        GUEST_INNER_SHELL_CAP,
                        GUEST_CROP_SHELL_CAPACITY,
                    );
                    return Err(why);
                }
            };
            if let Err(why) = self.write_host(staging.mapped, staging.memory, &plan.texels) {
                self.release_host_buffer(staging);
                return_shell(
                    &mut self.guest_crop_shells,
                    crops,
                    GUEST_INNER_SHELL_CAP,
                    GUEST_CROP_SHELL_CAPACITY,
                );
                return Err(why);
            }
            Some(staging)
        };
        // The shell stands aside whole where the build
        // below fails, so its capacity returns to the
        // pool instead of dying with the failure.
        let mut crops = Some(crops);
        // Every failure past here destroys what stands:
        // a sampler, image, view, bind, allocation or
        // auxiliary failure leaks neither image nor the
        // staging buffer.
        let built = (|| -> Result<GuestTextureObjects, RecorderError> {
            let sampler = self.guest_sampler(plan.sampler)?;
            let convert_spelling = match (plan.retained, plan.direct_convert.as_deref()) {
                (
                    Some(RetainedSpelling::Convert {
                        base_format,
                        selector,
                    }),
                    _,
                ) => Some((base_format, selector)),
                (Some(RetainedSpelling::Routed(selector)), Some(direct)) => {
                    Some((direct.base_format, selector))
                }
                _ => None,
            };
            // The owned image stands created at exactly
            // the usage planning judged it under, the
            // one spelling both sides read whole.
            let owned_usage = vk_image_use(owned_image_use(
                convert_spelling.is_some(),
                plan.levels,
                !plan.injections.is_empty() || !plan.overlay_bytes.is_empty(),
                plan.generate_mips,
            ));
            let (image, image_memory, view) = self.guest_texture_image(
                plan.width,
                plan.height,
                plan.levels,
                plan.layers,
                plan.cube,
                vk_upload_format(plan.format),
                owned_usage,
                // A direct decode routes its lanes in
                // the shader whole, so its owned view
                // stands identity; a routed crop or
                // overlay lands guest bytes and the
                // view routes them instead.
                if plan.direct_convert.is_some() {
                    None
                } else {
                    Self::routed_components(selector)
                },
            )?;
            let patch = match self.build_guest_patch(pool, plan) {
                Ok(patch) => patch,
                Err(why) => {
                    self.destroy_texture_image(image, image_memory, view);
                    return Err(why);
                }
            };
            let overlay_patch = match self.build_byte_patch(
                pool,
                &plan.overlay_bytes,
                plan.raw_width(),
                plan.height,
                None,
            ) {
                Ok(overlay_patch) => overlay_patch,
                Err(why) => {
                    if let Some(patch) = patch {
                        self.destroy_guest_patch(patch);
                    }
                    self.destroy_texture_image(image, image_memory, view);
                    return Err(why);
                }
            };
            // The patches stand before the decode:
            // where one stands beside a conversion, its
            // scratch holds the reconstructed rows whole
            // and the decode reads them there, the plane
            // patch's scratch last where both stand, as
            // record order leaves them.
            let scratch = patch
                .as_ref()
                .map(|patch| patch.scratch.buffer)
                .or_else(|| {
                    overlay_patch
                        .as_ref()
                        .map(|patch| patch.scratch.buffer)
                })
                .map(|buffer| {
                    (
                        buffer,
                        u64::from(plan.raw_width()) * u64::from(plan.height) * 4,
                    )
                });
            let convert = match convert_spelling {
                None => None,
                Some((base_format, selector)) => {
                    let built = (|| -> Result<GuestTextureConvert, RecorderError> {
                        // The decode renders level 0 through
                        // its own view: the plain spelling
                        // under a gamma image, one level
                        // whole under a chain. Where the
                        // sampled view already spells that
                        // view whole - one level, no gamma
                        // spelling beside it - it attaches
                        // direct and stands pooled beside
                        // its image, framebuffer and all,
                        // instead of a fresh view beside
                        // every rebuild.
                        let dest_format = if plan.format.is_srgb() {
                            super::FORMAT
                        } else {
                            vk_upload_format(plan.format)
                        };
                        let dest_view_separate = plan.levels != 1 || plan.format.is_srgb();
                        let dest_view = if dest_view_separate {
                            unsafe {
                                self.device.create_image_view(
                                    &vk::ImageViewCreateInfo::default()
                                        .image(image)
                                        .view_type(vk::ImageViewType::TYPE_2D)
                                        .format(dest_format)
                                        .subresource_range(colour_range()),
                                    None,
                                )
                            }?
                        } else {
                            view
                        };
                        // A direct conversion reads its
                        // retained surfaces through their
                        // plain views whole - mandatory, so
                        // a gamma surface encodes its stored
                        // texels, never sRGB-decoded lanes -
                        // and stands no raw image; the
                        // reconstruction spells its raw rows
                        // beside it otherwise.
                        let (raw, sources, source_count, kind, source_views, view_count, push) =
                            if let Some(direct) = plan.direct_convert.as_deref() {
                                let mut sources = [None; 4];
                                let mut source_views = [vk::ImageView::null(); 4];
                                let mut spellings =
                                    [(0, super::super::state::ColourKind::Unorm8, 4); 4];
                                let mut words = [0u32; 17];
                                words[0] = direct.row_bytes;
                                for (at, source) in direct.sources().enumerate() {
                                    let Some((image, view, _)) =
                                        self.guest_plain_source(source.key)
                                    else {
                                        if dest_view_separate {
                                            unsafe {
                                                self.device
                                                    .destroy_image_view(dest_view, None)
                                            };
                                        }
                                        return Err(RecorderError::Refused(
                                            PlanRefusal::GuestShape(format!(
                                                "record.direct_convert_source_gone;key={:?}",
                                                source.key
                                            )),
                                        ));
                                    };
                                    let guest_bpp =
                                        guest_bytes_per_pixel(source.key.format).unwrap_or(4)
                                            as u32;
                                    sources[at] = Some(image);
                                    source_views[at] = view;
                                    spellings[at] =
                                        (source.key.format, source.key.kind(), guest_bpp);
                                    if direct.row_aligned {
                                        let (col, row) = direct_convert_origin(source)
                                            .expect("row-aligned origin judged");
                                        words[1 + at * 4] = col as u32;
                                        words[2 + at * 4] = source.key.width;
                                        words[3 + at * 4] = row as u32;
                                        words[4 + at * 4] = source.key.height;
                                    } else {
                                        words[1 + at * 4] = source.byte_offset as u32;
                                        words[2 + at * 4] =
                                            source.key.pitch_px().saturating_mul(guest_bpp);
                                        words[3 + at * 4] =
                                            source.key.width.saturating_mul(guest_bpp);
                                        words[4 + at * 4] = source.key.height;
                                    }
                                }
                                (
                                    None,
                                    sources,
                                    direct.count,
                                    AuxKind::DirectConvert {
                                        base_format,
                                        selector,
                                        float_output: convert_is_wide(base_format),
                                        dest_format: dest_format.as_raw() as u32,
                                        sources: spellings,
                                        count: direct.count,
                                        desc_bpp: descriptor_bytes(base_format)
                                            .unwrap_or(4)
                                            as u32,
                                        aligned: direct.aligned,
                                        row_aligned: direct.row_aligned,
                                    },
                                    source_views,
                                    usize::from(direct.count),
                                    Some((words, 1 + 4 * u32::from(direct.count))),
                                )
                            } else {
                                // A patch's scratch holds the
                                // reconstructed rows whole and
                                // the decode reads them there:
                                // the raw image stands only as
                                // the crop base a plane patch
                                // copies out of, never as the
                                // decode's source beside it.
                                let from_scratch = scratch.is_some();
                                let raw = if from_scratch && plan.injections.is_empty() {
                                    None
                                } else {
                                    let raw_usage = vk::ImageUsageFlags::SAMPLED
                                        | vk::ImageUsageFlags::TRANSFER_DST
                                        | if plan.injections.is_empty()
                                            && plan.overlay_bytes.is_empty()
                                        {
                                            vk::ImageUsageFlags::empty()
                                        } else {
                                            vk::ImageUsageFlags::TRANSFER_SRC
                                        };
                                    match self.guest_texture_image(
                                        plan.raw_width(),
                                        plan.height,
                                        1,
                                        1,
                                        false,
                                        super::FORMAT,
                                        raw_usage,
                                        None,
                                    ) {
                                        Ok(raw) => Some(raw),
                                        Err(why) => {
                                            if dest_view_separate {
                                                unsafe {
                                                    self.device
                                                        .destroy_image_view(dest_view, None)
                                                };
                                            }
                                            return Err(why);
                                        }
                                    }
                                };
                                (
                                    raw,
                                    [None; 4],
                                    0,
                                    AuxKind::Convert {
                                        base_format,
                                        selector,
                                        float_output: convert_is_wide(base_format),
                                        dest_format: dest_format.as_raw() as u32,
                                        from_scratch,
                                    },
                                    [
                                        raw.map_or(vk::ImageView::null(), |raw| raw.2),
                                        vk::ImageView::null(),
                                        vk::ImageView::null(),
                                        vk::ImageView::null(),
                                    ],
                                    usize::from(!from_scratch),
                                    None,
                                )
                            };
                        let mut draw = match match scratch {
                            Some((buffer, bytes))
                                if plan.direct_convert.is_none() =>
                            {
                                self.prepare_convert_scratch(
                                    pool,
                                    kind,
                                    buffer,
                                    bytes,
                                    dest_view,
                                    plan.width,
                                    plan.height,
                                    plan.raw_width(),
                                )
                            }
                            _ => self.prepare_aux_views(
                                pool,
                                kind,
                                1,
                                false,
                                &source_views[..view_count],
                                dest_view,
                                plan.width,
                                plan.height,
                                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                            ),
                        } {
                            Ok(draw) => draw,
                            Err(why) => {
                                if dest_view_separate {
                                    unsafe {
                                        self.device.destroy_image_view(dest_view, None)
                                    };
                                }
                                if let Some((raw_image, raw_memory, raw_view)) = raw {
                                    self.destroy_texture_image(
                                        raw_image, raw_memory, raw_view,
                                    );
                                }
                                return Err(why);
                            }
                        };
                        // A direct conversion's push words
                        // stand over the draw whole; a
                        // scratch decode's row width stands
                        // where its preparation pushed it.
                        if push.is_some() {
                            draw.push = push;
                        }
                        Ok(GuestTextureConvert {
                            raw,
                            sources,
                            source_count,
                            dest_view,
                            dest_view_separate,
                            from_scratch: scratch.is_some()
                                && plan.direct_convert.is_none(),
                            draw,
                        })
                    })();
                    match built {
                        Ok(convert) => Some(convert),
                        Err(why) => {
                            if let Some(patch) = patch {
                                self.destroy_guest_patch(patch);
                            }
                            if let Some(patch) = overlay_patch {
                                self.destroy_byte_patch(patch);
                            }
                            self.destroy_texture_image(image, image_memory, view);
                            return Err(why);
                        }
                    }
                }
            };
            Ok(GuestTextureObjects {
                owned: Some((image, image_memory, view, None)),
                crops: crops.take().expect("crops stand"),
                owned_view: None,
                convert,
                depth_convert: None,
                patch,
                overlay_patch,
                view,
                view_identity: 0,
                sampler,
                resident: false,
            })
        })();
        match built {
            Ok(mut texture) => {
                if let Some((_, _, _, slot)) = &mut texture.owned {
                    *slot = staging;
                }
                Ok(texture)
            }
            Err(why) => {
                if let Some(staging) = staging {
                    self.release_host_buffer(staging);
                }
                if let Some(crops) = crops {
                    return_shell(
                        &mut self.guest_crop_shells,
                        crops,
                        GUEST_INNER_SHELL_CAP,
                        GUEST_CROP_SHELL_CAPACITY,
                    );
                }
                Err(why)
            }
        }
    }

    /// Build one mixed descriptor's plane patch whole:
    /// the scratch its tight rows cross through and a
    /// group an injection, each resolving its retained
    /// plane before anything stands, so a surface that
    /// no longer stands refuses whole. Every failure
    /// destroys what stands.
    fn build_guest_patch(
        &mut self,
        pool: vk::DescriptorPool,
        plan: &GuestTexturePlan,
    ) -> Result<Option<GuestTexturePatch>, RecorderError> {
        if plan.injections.is_empty() {
            return Ok(None);
        }
        let scratch_bytes = u64::from(plan.raw_width()) * u64::from(plan.height) * 4;
        let scratch = self.take_host_buffer(
            scratch_bytes,
            vk::BufferUsageFlags::TRANSFER_DST
                | vk::BufferUsageFlags::TRANSFER_SRC
                | vk::BufferUsageFlags::STORAGE_BUFFER,
        )?;
        let built = (|| -> Result<Vec<GuestPatchGroup>, RecorderError> {
            // The groups in a pooled shell reserving
            // their exact count once, where the list
            // reserved exact and died with the patch.
            let mut groups = take_shell(
                &mut self.guest_patch_group_shells,
                plan.injections.len(),
                &mut self.guest_inner_list_allocs,
                &mut self.guest_inner_list_bytes,
                &mut self.guest_inner_list_reused,
            );
            for injection in &plan.injections {
                let group = (|| -> Result<GuestPatchGroup, RecorderError> {
                    let (source, _) = self
                        .guest_depth_image(injection.key, injection.sample_only)
                        .ok_or(RecorderError::Refused(PlanRefusal::GuestShape(format!("record.injection_depth_gone;key={:?};sample_only={};stencil={}", injection.key, injection.sample_only, injection.stencil))))?;
                    let source_format = super::super::state::DepthFormat::from_word(
                        injection.key.format_word as u32,
                    )
                    .ok_or(RecorderError::Refused(PlanRefusal::GuestShape(format!("record.injection_depth_format;format_word={}", injection.key.format_word))))?;
                    // The chunk entries whole in the
                    // standing scratch, reserved exact at
                    // one entry a bounded chunk of the
                    // segments, a thread a chunk where a
                    // thread a word stood.
                    let entry_count = plane_patch_entry_count(&injection.segments);
                    let mut bytes = self.take_guest_patch_entry_scratch(entry_count * 16);
                    let unique_words = spell_plane_patch_entries(
                        &injection.segments,
                        injection.sample_bytes,
                        injection.writer_width,
                        &mut bytes,
                    );
                    debug_assert_eq!(bytes.len(), entry_count * 16);
                    let entries = match self
                        .take_host_buffer(bytes.len() as u64, vk::BufferUsageFlags::STORAGE_BUFFER)
                    {
                        Ok(entries) => entries,
                        Err(why) => {
                            self.return_guest_patch_entry_scratch(bytes);
                            return Err(why);
                        }
                    };
                    let written = self.write_host(entries.mapped, entries.memory, &bytes);
                    self.return_guest_patch_entry_scratch(bytes);
                    if let Err(why) = written {
                        self.release_host_buffer(entries);
                        return Err(why);
                    }
                    let entry_count = entry_count as u32;
                    let aspects = [
                        (!injection.stencil, 2, vk::ImageAspectFlags::DEPTH),
                        (
                            injection.stencil || injection.guest_format == 0x0126_6000,
                            3,
                            vk::ImageAspectFlags::STENCIL,
                        ),
                    ];
                    // The aspect views in a pooled shell
                    // reserving the needed aspects exact
                    // once, their source pairs in a standing
                    // array on the stack beside them, where
                    // both lists grew from empty a texture.
                    let mut views = take_shell(
                        &mut self.guest_view_shells,
                        aspects.iter().filter(|&&(needed, _, _)| needed).count(),
                        &mut self.guest_inner_list_allocs,
                        &mut self.guest_inner_list_bytes,
                        &mut self.guest_inner_list_reused,
                    );
                    let mut sources = [(0, <vk::ImageView as ash::vk::Handle>::from_raw(0)); 2];
                    let mut source_count = 0usize;
                    for (needed, binding, aspect) in aspects {
                        if !needed {
                            continue;
                        }
                        let aspect_view = unsafe {
                            self.device.create_image_view(
                                &vk::ImageViewCreateInfo::default()
                                    .image(source)
                                    .view_type(vk::ImageViewType::TYPE_2D)
                                    .format(vk::Format::from_raw(injection.key.format_word))
                                    .subresource_range(vk::ImageSubresourceRange {
                                        aspect_mask: aspect,
                                        base_mip_level: 0,
                                        level_count: 1,
                                        base_array_layer: 0,
                                        layer_count: 1,
                                    }),
                                None,
                            )
                        };
                        match aspect_view {
                            Ok(aspect_view) => {
                                views.push(aspect_view);
                                sources[source_count] = (binding, aspect_view);
                                source_count += 1;
                            }
                            Err(why) => {
                                for view in views.drain(..) {
                                    unsafe { self.device.destroy_image_view(view, None) };
                                }
                                return_shell(
                                    &mut self.guest_view_shells,
                                    views,
                                    GUEST_INNER_SHELL_CAP,
                                    GUEST_VIEW_SHELL_CAPACITY,
                                );
                                self.release_host_buffer(entries);
                                return Err(why.into());
                            }
                        }
                    }
                    let draw = match self.prepare_patch(
                        pool,
                        PatchKind::Plane {
                            guest_format: injection.guest_format,
                            stencil: injection.stencil,
                            samples: injection.key.samples,
                            unique_words,
                        },
                        scratch.buffer,
                        scratch_bytes,
                        entries.buffer,
                        entry_count,
                        &sources[..source_count],
                    ) {
                        Ok(draw) => draw,
                        Err(why) => {
                            for view in views.drain(..) {
                                unsafe { self.device.destroy_image_view(view, None) };
                            }
                            return_shell(
                                &mut self.guest_view_shells,
                                views,
                                GUEST_INNER_SHELL_CAP,
                                GUEST_VIEW_SHELL_CAPACITY,
                            );
                            self.release_host_buffer(entries);
                            return Err(why);
                        }
                    };
                    Ok(GuestPatchGroup {
                        key: injection.key,
                        sample_only: injection.sample_only,
                        source,
                        aspect: vk::ImageAspectFlags::from_raw(source_format.aspect_word()),
                        views,
                        entries,
                        draw,
                    })
                })();
                match group {
                    Ok(group) => groups.push(group),
                    Err(why) => {
                        for group in groups.drain(..) {
                            self.destroy_patch_group(group);
                        }
                        return_shell(
                            &mut self.guest_patch_group_shells,
                            groups,
                            GUEST_INNER_SHELL_CAP,
                            GUEST_GROUP_SHELL_CAPACITY,
                        );
                        return Err(why);
                    }
                }
            }
            Ok(groups)
        })();
        match built {
            Ok(groups) => Ok(Some(GuestTexturePatch { scratch, groups })),
            Err(why) => {
                self.release_host_buffer(scratch);
                Err(why)
            }
        }
    }

    fn destroy_patch_group(&mut self, mut group: GuestPatchGroup) {
        unsafe {
            for view in group.views.drain(..) {
                self.device.destroy_image_view(view, None);
            }
        }
        return_shell(
            &mut self.guest_view_shells,
            group.views,
            GUEST_INNER_SHELL_CAP,
            GUEST_VIEW_SHELL_CAPACITY,
        );
        self.release_host_buffer(group.entries);
    }

    fn destroy_guest_patch(&mut self, mut patch: GuestTexturePatch) {
        for group in patch.groups.drain(..) {
            self.destroy_patch_group(group);
        }
        return_shell(
            &mut self.guest_patch_group_shells,
            patch.groups,
            GUEST_INNER_SHELL_CAP,
            GUEST_GROUP_SHELL_CAPACITY,
        );
        self.release_host_buffer(patch.scratch);
    }

    /// Build one byte overlay whole: the scratch the
    /// picture's tight rows cross through and a group
    /// a surface, each resolving its retained image
    /// before anything stands, so a surface that no
    /// longer stands refuses whole. Every failure
    /// destroys what stands.
    fn build_byte_patch(
        &mut self,
        pool: vk::DescriptorPool,
        byte_groups: &[GuestSeedBytes],
        width: u32,
        height: u32,
        seed_decode: Option<(
            GuestSeedDecode,
            vk::Image,
            super::super::state::ColourKind,
            u32,
        )>,
    ) -> Result<Option<GuestBytePatch>, RecorderError> {
        if byte_groups.is_empty() {
            return Ok(None);
        }
        let scratch_bytes = u64::from(width) * u64::from(height) * 4;
        let scratch = self.take_host_buffer(
            scratch_bytes,
            vk::BufferUsageFlags::TRANSFER_DST
                | vk::BufferUsageFlags::TRANSFER_SRC
                | vk::BufferUsageFlags::STORAGE_BUFFER,
        )?;
        let built = (|| -> Result<Vec<GuestByteGroup>, RecorderError> {
            // The groups in a pooled shell reserving
            // their exact count once, where the list
            // reserved exact and died with the patch.
            let mut groups = take_shell(
                &mut self.guest_byte_group_shells,
                byte_groups.len(),
                &mut self.guest_inner_list_allocs,
                &mut self.guest_inner_list_bytes,
                &mut self.guest_inner_list_reused,
            );
            for group in byte_groups {
                let built_group = (|| -> Result<GuestByteGroup, RecorderError> {
                    let (_, view, _) = self
                        .guest_plain_source(group.key)
                        .ok_or(RecorderError::Refused(PlanRefusal::GuestShape(format!("record.byte_overlay_source_gone;key={:?};segments={}", group.key, group.segments.len()))))?;
                    // The segment entries bounded:
                    // destination byte, source byte,
                    // length, and the source tight row's
                    // bytes the walk strides by, a whole
                    // surface's segment split so the
                    // dispatch stands thousands of
                    // threads wide, never one thread
                    // walking megabytes serially.
                    let src_row = group.key.width
                        * guest_bytes_per_pixel(group.key.format).unwrap_or(4) as u32;
                    // The entries spell whole into the
                    // standing scratch reserved exact, no
                    // entry list gathering beside the
                    // bytes the host buffer takes.
                    let entry_count = byte_patch_entry_count(&group.segments);
                    let mut bytes = self.take_guest_patch_entry_scratch(entry_count * 16);
                    spell_byte_patch_entries(&group.segments, src_row, &mut bytes);
                    debug_assert_eq!(bytes.len(), entry_count * 16);
                    let entries = match self
                        .take_host_buffer(bytes.len() as u64, vk::BufferUsageFlags::STORAGE_BUFFER)
                    {
                        Ok(entries) => entries,
                        Err(why) => {
                            self.return_guest_patch_entry_scratch(bytes);
                            return Err(why);
                        }
                    };
                    let written = self.write_host(entries.mapped, entries.memory, &bytes);
                    self.return_guest_patch_entry_scratch(bytes);
                    if let Err(why) = written {
                        self.release_host_buffer(entries);
                        return Err(why);
                    }
                    let entry_count = entry_count as u32;
                    let draw = match self.prepare_patch(
                        pool,
                        PatchKind::Colour {
                            format: group.key.format,
                            kind: group.key.kind(),
                        },
                        scratch.buffer,
                        scratch_bytes,
                        entries.buffer,
                        entry_count,
                        &[(2, view)],
                    ) {
                        Ok(draw) => draw,
                        Err(why) => {
                            self.release_host_buffer(entries);
                            return Err(why);
                        }
                    };
                    Ok(GuestByteGroup {
                        key: group.key,
                        entries,
                        draw,
                    })
                })();
                match built_group {
                    Ok(group) => groups.push(group),
                    Err(why) => {
                        for group in groups.drain(..) {
                            self.release_host_buffer(group.entries);
                        }
                        return_shell(
                            &mut self.guest_byte_group_shells,
                            groups,
                            GUEST_INNER_SHELL_CAP,
                            GUEST_GROUP_SHELL_CAPACITY,
                        );
                        return Err(why);
                    }
                }
            }
            Ok(groups)
        })();
        let mut groups = match built {
            Ok(groups) => groups,
            Err(why) => {
                self.release_host_buffer(scratch);
                return Err(why);
            }
        };
        // A non-plain seed decodes its guest rows into
        // the picture whole: the raw image holds the
        // scratch's words and the auxiliary draw spells
        // them through the target's own descriptor into
        // the picture's plain or float view, so a gamma
        // picture stores the decoded bytes whole and
        // its sRGB view reads them as the proven seed
        // leaves them. A raw picture takes the words
        // copied straight, no decode standing.
        let decode = match seed_decode {
            Some((
                GuestSeedDecode::Convert {
                    base_format,
                    selector,
                },
                picture,
                kind,
                picture_width,
            )) => {
                let built = (|| -> Result<GuestTextureConvert, RecorderError> {
                    // The groups painted the guest rows
                    // into the scratch whole and the
                    // decode reads them there: no raw
                    // image stands between the patch and
                    // the picture for the rows to copy
                    // through.
                    let dest_format = if kind == super::super::state::ColourKind::Float16 {
                        vk::Format::R16G16B16A16_SFLOAT
                    } else {
                        super::FORMAT
                    };
                    let dest_view = unsafe {
                        self.device.create_image_view(
                            &vk::ImageViewCreateInfo::default()
                                .image(picture)
                                .view_type(vk::ImageViewType::TYPE_2D)
                                .format(dest_format)
                                .subresource_range(colour_range()),
                            None,
                        )
                    }?;
                    let mut draw = match self.prepare_convert_scratch(
                        pool,
                        AuxKind::Convert {
                            base_format,
                            selector,
                            float_output: kind == super::super::state::ColourKind::Float16,
                            dest_format: dest_format.as_raw() as u32,
                            from_scratch: true,
                        },
                        scratch.buffer,
                        scratch_bytes,
                        dest_view,
                        picture_width,
                        height,
                        width,
                    ) {
                        Ok(draw) => draw,
                        Err(why) => {
                            unsafe { self.device.destroy_image_view(dest_view, None) };
                            return Err(why);
                        }
                    };
                    draw.count = super::guest_surface_aux::AuxCount::SeedDecode;
                    Ok(GuestTextureConvert {
                        raw: None,
                        sources: [None; 4],
                        source_count: 0,
                        dest_view,
                        dest_view_separate: true,
                        from_scratch: true,
                        draw,
                    })
                })();
                match built {
                    Ok(decode) => Some(decode),
                    Err(why) => {
                        for group in groups.drain(..) {
                            self.release_host_buffer(group.entries);
                        }
                        return_shell(
                            &mut self.guest_byte_group_shells,
                            groups,
                            GUEST_INNER_SHELL_CAP,
                            GUEST_GROUP_SHELL_CAPACITY,
                        );
                        self.release_host_buffer(scratch);
                        return Err(why);
                    }
                }
            }
            _ => None,
        };
        Ok(Some(GuestBytePatch {
            scratch,
            groups,
            decode,
            direct: None,
        }))
    }

    fn destroy_byte_patch(&mut self, mut patch: GuestBytePatch) {
        for group in patch.groups.drain(..) {
            self.release_host_buffer(group.entries);
        }
        return_shell(
            &mut self.guest_byte_group_shells,
            patch.groups,
            GUEST_INNER_SHELL_CAP,
            GUEST_GROUP_SHELL_CAPACITY,
        );
        if let Some(decode) = patch.decode {
            self.destroy_guest_convert(decode);
        }
        self.release_host_buffer(patch.scratch);
    }

    /// Record one non-plain seed in the prerender
    /// half: the scratch starts transparent-zero whole,
    /// each group paints its surface's guest bytes over
    /// the target's tight rows in record order, and the
    /// rows decode into the picture whole - through
    /// the raw image and the target's own descriptor
    /// spelling, or copied as the raw words a raw
    /// picture holds. The picture and every source
    /// stand shader-read after it, the layout commit
    /// records; a source already standing there this
    /// pass transitions from there. Answers the source
    /// images beside the picture.
    fn record_seed_decode(
        &self,
        plan: &GuestScenePlan,
        picture: vk::Image,
        picture_layout: vk::ImageLayout,
        patch: &GuestBytePatch,
        shader_read: &[vk::Image],
        direct: bool,
    ) -> Result<Vec<vk::Image>, RecorderError> {
        let mut sources: Vec<(vk::Image, vk::ImageLayout)> = Vec::new();
        for group in &patch.groups {
            let (image, _, layout) = self
                .guest_sample_source(group.key)
                .ok_or(RecorderError::Refused(PlanRefusal::GuestShape(format!("record.byte_patch_source_gone;key={:?}", group.key))))?;
            let layout = if shader_read.contains(&image) {
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
            } else {
                layout
            };
            if !sources.iter().any(|&(held, _)| held == image) {
                sources.push((image, layout));
            }
        }
        let barrier = |image: vk::Image, from: vk::ImageLayout, to: vk::ImageLayout| {
            vk::ImageMemoryBarrier::default()
                .old_layout(from)
                .new_layout(to)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(image)
                .subresource_range(colour_range())
        };
        let layers = vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        };
        let word_width = plan.seed_word_width();
        let height = plan.colour_key.height;
        unsafe {
            let transitions: Vec<vk::ImageMemoryBarrier> = sources
                .iter()
                .map(|&(image, layout)| {
                    barrier(image, layout, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                        .src_access_mask(layout_sync(layout).1)
                        .dst_access_mask(vk::AccessFlags::SHADER_READ)
                })
                .collect();
            // The zero fill and the source transitions
            // touch disjoint resources, so one barrier
            // orders both before the first patch whole:
            // the fill's transfer write and every
            // source's last access before the compute
            // reads and writes.
            self.device.cmd_fill_buffer(
                self.prerender,
                patch.scratch.buffer,
                0,
                u64::from(word_width) * u64::from(height) * 4,
                0,
            );
            self.guest_barriers.set(self.guest_barriers.get() + 1);
            self.device.cmd_pipeline_barrier(
                self.prerender,
                layouts_stages(sources.iter().map(|&(_, layout)| layout))
                    | vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)],
                &[],
                &transitions,
            );
            for (at, group) in patch.groups.iter().enumerate() {
                // Groups paint in record order, so a
                // barrier stands between groups whole;
                // the last group's writes order in the
                // folded barrier below instead.
                if at > 0 {
                    self.guest_barriers.set(self.guest_barriers.get() + 1);
                    self.device.cmd_pipeline_barrier(
                        self.prerender,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[vk::MemoryBarrier::default()
                            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                            .dst_access_mask(
                                vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
                            )],
                        &[],
                        &[],
                    );
                }
                self.record_patch(self.prerender, &group.draw);
            }
            // One folded barrier orders the last patch's
            // writes before the copy out and transitions
            // its destination whole, where the group
            // barrier, the compute-to-transfer barrier
            // and the destination transition stood apart.
            let patch_done = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::TRANSFER_READ);
            match &patch.decode {
                None if direct => {
                    // The scratch rows paint the pass's
                    // own samples direct in its first
                    // draw: one barrier orders the last
                    // patch's writes before that fragment
                    // read, and a raw picture no group
                    // read rests shader-read whole, the
                    // layout commit records, where it did
                    // not already stand there. A resolved
                    // picture the resolve overwrites whole
                    // transitions nowhere here.
                    let picture_from = if plan.raw
                        && !sources.iter().any(|&(image, _)| image == picture)
                        && picture_layout != vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
                    {
                        Some(picture_layout)
                    } else {
                        None
                    };
                    self.guest_barriers.set(self.guest_barriers.get() + 1);
                    self.device.cmd_pipeline_barrier(
                        self.prerender,
                        vk::PipelineStageFlags::COMPUTE_SHADER
                            | picture_from.map_or(vk::PipelineStageFlags::empty(), |from| {
                                layout_sync(from).0
                            }),
                        vk::PipelineStageFlags::FRAGMENT_SHADER,
                        vk::DependencyFlags::empty(),
                        &[vk::MemoryBarrier::default()
                            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                            .dst_access_mask(vk::AccessFlags::SHADER_READ)],
                        &[],
                        &picture_from.map_or_else(Vec::new, |from| {
                            vec![
                                barrier(picture, from, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                                    .src_access_mask(layout_sync(from).1)
                                    .dst_access_mask(vk::AccessFlags::SHADER_READ),
                            ]
                        }),
                    );
                }
                Some(decode) => {
                    // The decode reads the scratch rows
                    // whole where the groups painted
                    // them: one barrier orders the last
                    // patch's writes before that fragment
                    // read, and the decode pass writes
                    // the picture whole from undefined,
                    // leaving it shader-read for the
                    // seed, its external dependencies
                    // ordering both edges.
                    self.guest_barriers.set(self.guest_barriers.get() + 1);
                    self.device.cmd_pipeline_barrier(
                        self.prerender,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::FRAGMENT_SHADER,
                        vk::DependencyFlags::empty(),
                        &[vk::MemoryBarrier::default()
                            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                            .dst_access_mask(vk::AccessFlags::SHADER_READ)],
                        &[],
                        &[],
                    );
                    self.record_aux(self.prerender, &decode.draw);
                }
                None => {
                    self.guest_barriers.set(self.guest_barriers.get() + 1);
                    self.device.cmd_pipeline_barrier(
                        self.prerender,
                        vk::PipelineStageFlags::COMPUTE_SHADER
                            | layout_sync(picture_layout).0,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::DependencyFlags::empty(),
                        &[patch_done],
                        &[],
                        &[barrier(
                            picture,
                            picture_layout,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        )
                        .src_access_mask(layout_sync(picture_layout).1)
                        .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)],
                    );
                    self.device.cmd_copy_buffer_to_image(
                        self.prerender,
                        patch.scratch.buffer,
                        picture,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &[vk::BufferImageCopy::default()
                            .buffer_row_length(word_width)
                            .image_subresource(layers)
                            .image_extent(vk::Extent3D {
                                width: plan.colour_key.width,
                                height,
                                depth: 1,
                            })],
                    );
                    self.guest_barriers.set(self.guest_barriers.get() + 1);
                    self.device.cmd_pipeline_barrier(
                        self.prerender,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::VERTEX_SHADER
                            | vk::PipelineStageFlags::FRAGMENT_SHADER
                            | vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &[barrier(
                            picture,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        )
                        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                        .dst_access_mask(vk::AccessFlags::SHADER_READ)],
                    );
                }
            }
        }
        Ok(sources.iter().map(|&(image, _)| image).collect())
    }

    /// Record one byte overlay in the prerender half:
    /// the picture's tight rows cross into the scratch
    /// whole - over the transparent-zero base where
    /// `zero_clear` stands, the picture as it stands
    /// under its neighbours otherwise - each group
    /// paints its surface's guest bytes over them in
    /// record order, and the rows cross back into the
    /// picture, shader-read where the crops leave it.
    /// Every source stands shader-read after it, the
    /// layout commit records; a source already
    /// standing there this pass transitions from
    /// there. Answers the source images, so the
    /// caller names them shader-read beside the
    /// picture.
    #[allow(clippy::too_many_arguments)]
    fn record_byte_patch(
        &self,
        picture: vk::Image,
        picture_layout: vk::ImageLayout,
        width: u32,
        height: u32,
        zero_clear: bool,
        patch: &GuestBytePatch,
        shader_read: &[vk::Image],
        direct: bool,
        raw: bool,
        scratch_decode: bool,
    ) -> Result<Vec<vk::Image>, RecorderError> {
        let mut sources: Vec<(vk::Image, vk::ImageLayout)> = Vec::new();
        for group in &patch.groups {
            let (image, _, layout) = self
                .guest_sample_source(group.key)
                .ok_or(RecorderError::Refused(PlanRefusal::GuestShape(format!("record.byte_patch_source_gone;key={:?}", group.key))))?;
            let layout = if shader_read.contains(&image) {
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
            } else {
                layout
            };
            if !sources.iter().any(|&(held, _)| held == image) {
                sources.push((image, layout));
            }
        }
        let barrier = |image: vk::Image, from: vk::ImageLayout, to: vk::ImageLayout| {
            vk::ImageMemoryBarrier::default()
                .old_layout(from)
                .new_layout(to)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(image)
                .subresource_range(colour_range())
        };
        let layers = vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        };
        let extent = vk::Extent3D {
            width,
            height,
            depth: 1,
        };
        unsafe {
            let transitions: Vec<vk::ImageMemoryBarrier> = sources
                .iter()
                .map(|&(image, layout)| {
                    barrier(image, layout, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                        .src_access_mask(layout_sync(layout).1)
                        .dst_access_mask(vk::AccessFlags::SHADER_READ)
                })
                .collect();
            if zero_clear {
                // The base stands transparent-zero whole,
                // so the scratch fills zero direct and
                // the picture never clears, copies out
                // and copies back for bytes nobody reads:
                // one barrier orders the fill and the
                // source transitions before the patches,
                // and the picture transitions only where
                // the painted rows land in it below.
                self.device.cmd_fill_buffer(
                    self.prerender,
                    patch.scratch.buffer,
                    0,
                    u64::from(width) * u64::from(height) * 4,
                    0,
                );
                self.guest_barriers.set(self.guest_barriers.get() + 1);
                self.device.cmd_pipeline_barrier(
                    self.prerender,
                    layouts_stages(sources.iter().map(|&(_, layout)| layout))
                        | vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[vk::MemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                        .dst_access_mask(
                            vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
                        )],
                    &[],
                    &transitions,
                );
            } else {
                // The picture's rows cross into the
                // scratch whole: it transitions straight
                // to transfer-source beside the sources,
                // where a destination detour and its own
                // barrier stood for a clear that never
                // runs on this arm.
                let mut transitions = transitions;
                transitions.push(
                    barrier(
                        picture,
                        picture_layout,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    )
                    .src_access_mask(layout_sync(picture_layout).1)
                    .dst_access_mask(vk::AccessFlags::TRANSFER_READ),
                );
                self.guest_barriers.set(self.guest_barriers.get() + 1);
                self.device.cmd_pipeline_barrier(
                    self.prerender,
                    layouts_stages(
                        sources
                            .iter()
                            .map(|&(_, layout)| layout)
                            .chain([picture_layout]),
                    ),
                    vk::PipelineStageFlags::TRANSFER | vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &transitions,
                );
                self.device.cmd_copy_image_to_buffer(
                    self.prerender,
                    picture,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    patch.scratch.buffer,
                    &[vk::BufferImageCopy::default()
                        .image_subresource(layers)
                        .image_extent(extent)],
                );
                self.guest_barriers.set(self.guest_barriers.get() + 1);
                self.device.cmd_pipeline_barrier(
                    self.prerender,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[vk::MemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                        .dst_access_mask(
                            vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
                        )],
                    &[],
                    &[],
                );
            }
            for (at, group) in patch.groups.iter().enumerate() {
                // Groups paint in record order, so a
                // later surface overwrites an earlier
                // one where they overlap whole: a barrier
                // stands between groups, and the last
                // group's writes order in the folded
                // barrier below instead.
                if at > 0 {
                    self.guest_barriers.set(self.guest_barriers.get() + 1);
                    self.device.cmd_pipeline_barrier(
                        self.prerender,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[vk::MemoryBarrier::default()
                            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                            .dst_access_mask(
                                vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
                            )],
                        &[],
                        &[],
                    );
                }
                self.record_patch(self.prerender, &group.draw);
            }
            if scratch_decode {
                // The decode reads the scratch rows
                // whole where the groups painted them:
                // one barrier orders the last patch's
                // writes before that fragment read, and
                // no copy back into the picture stands
                // between the patch and the decode.
                self.guest_barriers.set(self.guest_barriers.get() + 1);
                self.device.cmd_pipeline_barrier(
                    self.prerender,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::DependencyFlags::empty(),
                    &[vk::MemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                        .dst_access_mask(vk::AccessFlags::SHADER_READ)],
                    &[],
                    &[],
                );
                return Ok(sources.iter().map(|&(image, _)| image).collect());
            }
            if direct {
                // The scratch rows paint the pass's own
                // samples direct in its first draw: one
                // barrier orders the last patch's writes
                // before that fragment read, and a raw
                // picture rests shader-read whole, the
                // layout commit records, from wherever
                // the arm above left it. A resolved
                // picture the resolve overwrites whole
                // transitions nowhere here, and no copy
                // back into either stands.
                let picture_from = if raw {
                    Some(if zero_clear {
                        picture_layout
                    } else {
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL
                    })
                    .filter(|from| *from != vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                } else {
                    None
                };
                self.guest_barriers.set(self.guest_barriers.get() + 1);
                self.device.cmd_pipeline_barrier(
                    self.prerender,
                    vk::PipelineStageFlags::COMPUTE_SHADER
                        | picture_from
                            .map_or(vk::PipelineStageFlags::empty(), |from| layout_sync(from).0),
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::DependencyFlags::empty(),
                    &[vk::MemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                        .dst_access_mask(vk::AccessFlags::SHADER_READ)],
                    &[],
                    &picture_from.map_or_else(Vec::new, |from| {
                        vec![
                            barrier(picture, from, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                                .src_access_mask(layout_sync(from).1)
                                .dst_access_mask(vk::AccessFlags::SHADER_READ),
                        ]
                    }),
                );
                return Ok(sources.iter().map(|&(image, _)| image).collect());
            }
            // One folded barrier orders the last patch's
            // writes before the copy back and transitions
            // the picture to its destination whole, from
            // wherever the arm above left it.
            let (picture_from, picture_src_stage, picture_src_access) = if zero_clear {
                (
                    picture_layout,
                    layout_sync(picture_layout).0,
                    layout_sync(picture_layout).1,
                )
            } else {
                (
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::TRANSFER_READ,
                )
            };
            self.guest_barriers.set(self.guest_barriers.get() + 1);
            self.device.cmd_pipeline_barrier(
                self.prerender,
                vk::PipelineStageFlags::COMPUTE_SHADER | picture_src_stage,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::TRANSFER_READ)],
                &[],
                &[barrier(
                    picture,
                    picture_from,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                )
                .src_access_mask(picture_src_access)
                .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)],
            );
            self.device.cmd_copy_buffer_to_image(
                self.prerender,
                patch.scratch.buffer,
                picture,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[vk::BufferImageCopy::default()
                    .image_subresource(layers)
                    .image_extent(extent)],
            );
            self.guest_barriers.set(self.guest_barriers.get() + 1);
            self.device.cmd_pipeline_barrier(
                self.prerender,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::VERTEX_SHADER
                    | vk::PipelineStageFlags::FRAGMENT_SHADER
                    | vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[barrier(
                    picture,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                )
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ)],
            );
        }
        Ok(sources.iter().map(|&(image, _)| image).collect())
    }

    /// Record one mixed descriptor's plane patch in the
    /// prerender half: the reconstructed rows cross
    /// into the scratch whole, each group patches its
    /// plane bytes over them where the plane wrote
    /// last, and the rows cross back into the image the
    /// crops landed in, shader-read where they stood.
    /// A plane an earlier conversion already read this
    /// pass stands in the read-only layout it left it
    /// in; every patched plane stands there after.
    fn record_guest_patch(
        &self,
        image: vk::Image,
        patch: &GuestTexturePatch,
        width: u32,
        height: u32,
        converted_depth: &mut Vec<vk::Image>,
        patch_synced: &mut Vec<vk::Image>,
        scratch_decode: bool,
    ) -> Result<(), RecorderError> {
        let layers = vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        };
        let extent = vk::Extent3D {
            width,
            height,
            depth: 1,
        };
        let barrier = |image: vk::Image,
                       from: vk::ImageLayout,
                       to: vk::ImageLayout,
                       aspect: vk::ImageAspectFlags| {
            vk::ImageMemoryBarrier::default()
                .old_layout(from)
                .new_layout(to)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(image)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: aspect,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                })
        };
        let colour_barrier = |image: vk::Image, from: vk::ImageLayout, to: vk::ImageLayout| {
            barrier(image, from, to, vk::ImageAspectFlags::COLOR)
        };
        // The first group's plane transition rides the
        // barrier ordering the scratch copy before the
        // compute patch whole, where its own barrier
        // stood consecutive behind that barrier with
        // no work between; later groups fold theirs
        // into the barrier between groups below.
        let first_transition = match patch.groups.first() {
            Some(group) if !patch_synced.contains(&group.source) => {
                let from = if converted_depth.contains(&group.source) {
                    vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL
                } else {
                    self.guest_depth_image(group.key, group.sample_only)
                        .ok_or(RecorderError::Refused(PlanRefusal::GuestShape(format!("record.byte_patch_depth_gone;key={:?};sample_only={}", group.key, group.sample_only))))?
                        .1
                };
                if !converted_depth.contains(&group.source) {
                    converted_depth.push(group.source);
                }
                patch_synced.push(group.source);
                Some((group.source, from, group.aspect))
            }
            _ => None,
        };
        unsafe {
            self.guest_barriers.set(self.guest_barriers.get() + 1);
            self.device.cmd_pipeline_barrier(
                self.prerender,
                layout_sync(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL).0,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[colour_barrier(
                    image,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                )
                .src_access_mask(vk::AccessFlags::SHADER_READ)
                .dst_access_mask(vk::AccessFlags::TRANSFER_READ)],
            );
            self.device.cmd_copy_image_to_buffer(
                self.prerender,
                image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                patch.scratch.buffer,
                &[vk::BufferImageCopy::default()
                    .image_subresource(layers)
                    .image_extent(extent)],
            );
            self.guest_barriers.set(self.guest_barriers.get() + 1);
            self.device.cmd_pipeline_barrier(
                self.prerender,
                vk::PipelineStageFlags::TRANSFER
                    | first_transition.map_or(vk::PipelineStageFlags::empty(), |(_, from, _)| {
                        layout_sync(from).0
                    }),
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)],
                &[],
                &first_transition.map_or_else(Vec::new, |(source, from, aspect)| {
                    vec![
                        barrier(
                            source,
                            from,
                            vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                            aspect,
                        )
                        .src_access_mask(layout_sync(from).1)
                        .dst_access_mask(vk::AccessFlags::SHADER_READ),
                    ]
                }),
            );
            for (at, group) in patch.groups.iter().enumerate() {
                // A plane an earlier patch this pass
                // already synced for the compute stage
                // reads again with no transition whole; a
                // plane only a fragment conversion read
                // still transitions, ordering that
                // pass's access before this read. The
                // transition folds into the barrier
                // between groups whole, and the last
                // group's writes order in the folded
                // barrier below instead of a group
                // barrier of their own.
                let transition = if patch_synced.contains(&group.source) {
                    None
                } else {
                    let from = if converted_depth.contains(&group.source) {
                        vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL
                    } else {
                        self.guest_depth_image(group.key, group.sample_only)
                            .ok_or(RecorderError::Refused(PlanRefusal::GuestShape(format!("record.byte_patch_depth_gone;key={:?};sample_only={}", group.key, group.sample_only))))?
                            .1
                    };
                    if !converted_depth.contains(&group.source) {
                        converted_depth.push(group.source);
                    }
                    patch_synced.push(group.source);
                    Some(from)
                };
                if at > 0 || transition.is_some() {
                    let mut src_stage = vk::PipelineStageFlags::empty();
                    let mut memory: Vec<vk::MemoryBarrier> = Vec::new();
                    let mut images: Vec<vk::ImageMemoryBarrier> = Vec::new();
                    if at > 0 {
                        src_stage |= vk::PipelineStageFlags::COMPUTE_SHADER;
                        memory.push(
                            vk::MemoryBarrier::default()
                                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                                .dst_access_mask(
                                    vk::AccessFlags::SHADER_READ
                                        | vk::AccessFlags::SHADER_WRITE,
                                ),
                        );
                    }
                    if let Some(from) = transition {
                        src_stage |= layout_sync(from).0;
                        images.push(
                            barrier(
                                group.source,
                                from,
                                vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                                group.aspect,
                            )
                            .src_access_mask(layout_sync(from).1)
                            .dst_access_mask(vk::AccessFlags::SHADER_READ),
                        );
                    }
                    self.guest_barriers.set(self.guest_barriers.get() + 1);
                    self.device.cmd_pipeline_barrier(
                        self.prerender,
                        src_stage,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &memory,
                        &[],
                        &images,
                    );
                }
                self.record_patch(self.prerender, &group.draw);
            }
            if scratch_decode {
                // The decode reads the scratch rows
                // whole where the groups patched them:
                // one barrier orders the last patch's
                // writes before that fragment read, and
                // the rows never copy back into the
                // image the crops landed in.
                self.guest_barriers.set(self.guest_barriers.get() + 1);
                self.device.cmd_pipeline_barrier(
                    self.prerender,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::DependencyFlags::empty(),
                    &[vk::MemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                        .dst_access_mask(vk::AccessFlags::SHADER_READ)],
                    &[],
                    &[],
                );
                return Ok(());
            }
            // One folded barrier orders the last patch's
            // writes before the copy back and transitions
            // the image to its destination whole.
            self.guest_barriers.set(self.guest_barriers.get() + 1);
            self.device.cmd_pipeline_barrier(
                self.prerender,
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::TRANSFER_READ)],
                &[],
                &[colour_barrier(
                    image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                )
                .src_access_mask(vk::AccessFlags::TRANSFER_READ)
                .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)],
            );
            self.device.cmd_copy_buffer_to_image(
                self.prerender,
                patch.scratch.buffer,
                image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[vk::BufferImageCopy::default()
                    .image_subresource(layers)
                    .image_extent(extent)],
            );
            self.guest_barriers.set(self.guest_barriers.get() + 1);
            self.device.cmd_pipeline_barrier(
                self.prerender,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::VERTEX_SHADER | vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[colour_barrier(
                    image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                )
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ)],
            );
        }
        Ok(())
    }

    /// Generate one texture's mip chain in the
    /// prerender half, level by level: level 0 stands
    /// in `level0_from` whole - an upload's transfer
    /// destination or an overlay's shader-read layout -
    /// and every level below blits linearly down from
    /// the one above it, in the image format's own
    /// space, sRGB levels averaging in linear light and
    /// float levels in float. The whole image stands
    /// shader-read at the end, every level written.
    ///
    /// # Safety
    /// The caller records inside the prerender command
    /// buffer it began, and the image carries transfer
    /// source and destination usage at `levels` levels.
    unsafe fn record_mip_generation(
        &self,
        image: vk::Image,
        width: u32,
        height: u32,
        levels: u32,
        layers: u32,
        level0_from: vk::ImageLayout,
    ) {
        let range = |level: u32| vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: level,
            level_count: 1,
            base_array_layer: 0,
            layer_count: layers.max(1),
        };
        let barrier = |level: u32, from: vk::ImageLayout, to: vk::ImageLayout| {
            vk::ImageMemoryBarrier::default()
                .old_layout(from)
                .new_layout(to)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(image)
                .subresource_range(range(level))
                .src_access_mask(if from == vk::ImageLayout::UNDEFINED {
                    vk::AccessFlags::SHADER_READ
                } else {
                    layout_sync(from).1
                })
                .dst_access_mask(layout_sync(to).1)
        };
        unsafe {
            let mut transitions = vec![barrier(
                0,
                level0_from,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            )];
            for level in 1..levels {
                transitions.push(barrier(
                    level,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                ));
            }
            self.guest_barriers.set(self.guest_barriers.get() + 1);
            self.device.cmd_pipeline_barrier(
                self.prerender,
                layout_sync(level0_from).0
                    | layout_sync(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL).0,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &transitions,
            );
            let extent = |level: u32| {
                (
                    (width >> level).max(1) as i32,
                    (height >> level).max(1) as i32,
                )
            };
            for level in 1..levels {
                let (src_w, src_h) = extent(level - 1);
                let (dst_w, dst_h) = extent(level);
                let subresource = |mip_level: u32| vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level,
                    base_array_layer: 0,
                    layer_count: layers.max(1),
                };
                self.device.cmd_blit_image(
                    self.prerender,
                    image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &[vk::ImageBlit::default()
                        .src_subresource(subresource(level - 1))
                        .src_offsets([
                            vk::Offset3D { x: 0, y: 0, z: 0 },
                            vk::Offset3D {
                                x: src_w,
                                y: src_h,
                                z: 1,
                            },
                        ])
                        .dst_subresource(subresource(level))
                        .dst_offsets([
                            vk::Offset3D { x: 0, y: 0, z: 0 },
                            vk::Offset3D {
                                x: dst_w,
                                y: dst_h,
                                z: 1,
                            },
                        ])],
                    vk::Filter::LINEAR,
                );
                let last = level + 1 == levels;
                self.guest_barriers.set(self.guest_barriers.get() + 1);
                self.device.cmd_pipeline_barrier(
                    self.prerender,
                    vk::PipelineStageFlags::TRANSFER,
                    if last {
                        vk::PipelineStageFlags::VERTEX_SHADER
                            | vk::PipelineStageFlags::FRAGMENT_SHADER
                    } else {
                        vk::PipelineStageFlags::TRANSFER
                    },
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[
                        barrier(
                            level - 1,
                            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        ),
                        barrier(
                            level,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            if last {
                                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
                            } else {
                                vk::ImageLayout::TRANSFER_SRC_OPTIMAL
                            },
                        ),
                    ],
                );
            }
        }
    }

    /// Copy the guest's own levels below a retained
    /// reconstruction into the owned image, each level
    /// from its staging offset whole, standing
    /// shader-read beside level 0 at the end.
    ///
    /// # Safety
    /// The caller records inside the prerender command
    /// buffer it began; the copies name levels the
    /// image carries and offsets inside the staging
    /// buffer, as the plan judgement spelled them.
    unsafe fn record_guest_levels(
        &self,
        image: vk::Image,
        staging: vk::Buffer,
        copies: &[super::super::texture::Copy],
    ) {
        let barrier = |level: u32, from: vk::ImageLayout, to: vk::ImageLayout| {
            vk::ImageMemoryBarrier::default()
                .old_layout(from)
                .new_layout(to)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(image)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: level,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .src_access_mask(if from == vk::ImageLayout::UNDEFINED {
                    vk::AccessFlags::SHADER_READ
                        | vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                        | vk::AccessFlags::TRANSFER_WRITE
                } else {
                    layout_sync(from).1
                })
                .dst_access_mask(layout_sync(to).1)
        };
        unsafe {
            let transitions: Vec<_> = copies
                .iter()
                .map(|copy| {
                    barrier(
                        copy.level,
                        vk::ImageLayout::UNDEFINED,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    )
                })
                .collect();
            self.guest_barriers.set(self.guest_barriers.get() + 1);
            self.device.cmd_pipeline_barrier(
                self.prerender,
                vk::PipelineStageFlags::TRANSFER
                    | vk::PipelineStageFlags::COMPUTE_SHADER
                    | vk::PipelineStageFlags::VERTEX_SHADER
                    | vk::PipelineStageFlags::FRAGMENT_SHADER
                    | vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &transitions,
            );
            let regions: Vec<_> = copies
                .iter()
                .map(|copy| {
                    vk::BufferImageCopy::default()
                        .buffer_offset(copy.offset)
                        .image_subresource(vk::ImageSubresourceLayers {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            mip_level: copy.level,
                            base_array_layer: copy.layer,
                            layer_count: 1,
                        })
                        .image_extent(vk::Extent3D {
                            width: copy.width,
                            height: copy.height,
                            depth: 1,
                        })
                })
                .collect();
            self.device.cmd_copy_buffer_to_image(
                self.prerender,
                staging,
                image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &regions,
            );
            let restores: Vec<_> = copies
                .iter()
                .map(|copy| {
                    barrier(
                        copy.level,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    )
                })
                .collect();
            self.guest_barriers.set(self.guest_barriers.get() + 1);
            self.device.cmd_pipeline_barrier(
                self.prerender,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::VERTEX_SHADER | vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &restores,
            );
        }
    }

    /// Record one packed-format conversion: the raw
    /// reconstruction stands shader-read where its
    /// copies left it, and the auxiliary pass decodes
    /// it whole into the owned image, leaving that
    /// image in the shader-read layout the draw binds
    /// it in, so no barrier stands between the pass
    /// and the draw.
    fn record_guest_convert(&self, command: vk::CommandBuffer, convert: &GuestTextureConvert) {
        self.record_aux(command, &convert.draw);
    }

    /// Destroy one conversion whole: its framebuffer
    /// returns pooled where its destination view
    /// stands owned beside its image, a separate
    /// destination view destroys, and its raw rows
    /// pool by shape where they stand; a direct
    /// conversion's retained source stands untouched.
    fn destroy_guest_convert(&mut self, convert: GuestTextureConvert) {
        self.return_aux_framebuffer(
            convert.draw.pass,
            convert.dest_view,
            convert.draw.width,
            convert.draw.height,
            convert.draw.framebuffer,
            !convert.dest_view_separate,
        );
        if convert.dest_view_separate {
            unsafe { self.device.destroy_image_view(convert.dest_view, None) };
        }
        if let Some((raw_image, raw_memory, raw_view)) = convert.raw {
            self.destroy_texture_image(raw_image, raw_memory, raw_view);
        }
    }

    fn destroy_guest_texture(&mut self, mut texture: GuestTextureObjects) {
        unsafe {
            if let Some(view) = texture.owned_view {
                self.device.destroy_image_view(view, None);
            }
            if let Some(convert) = texture.convert {
                self.destroy_guest_convert(convert);
            }
            if let Some(mut convert) = texture.depth_convert.take() {
                self.return_aux_framebuffer(
                    convert.draw.pass,
                    convert.dest_view,
                    convert.draw.width,
                    convert.draw.height,
                    convert.draw.framebuffer,
                    !convert.dest_view_separate,
                );
                for view in convert.views.drain(..) {
                    self.device.destroy_image_view(view, None);
                }
                return_shell(
                    &mut self.guest_view_shells,
                    convert.views,
                    GUEST_INNER_SHELL_CAP,
                    GUEST_VIEW_SHELL_CAPACITY,
                );
            }
            if let Some(patch) = texture.patch {
                self.destroy_guest_patch(patch);
            }
            if let Some(patch) = texture.overlay_patch {
                self.destroy_byte_patch(patch);
            }
            if let Some((image, image_memory, view, staging)) = texture.owned {
                // A resident image is the cache's: only
                // its staging dies with this scene.
                if !texture.resident {
                    self.destroy_texture_image(image, image_memory, view);
                }
                if let Some(staging) = staging {
                    self.release_host_buffer(staging);
                }
            }
        }
        return_shell(
            &mut self.guest_crop_shells,
            std::mem::take(&mut texture.crops),
            GUEST_INNER_SHELL_CAP,
            GUEST_CROP_SHELL_CAPACITY,
        );
    }

    /// Guest queue submissions behind the fence: one a
    /// chain, however many passes it carried.
    pub fn guest_submissions(&self) -> u64 {
        self.guest_submissions
    }

    /// Open one guest chain recording: passes record
    /// into their own command pairs beside each other
    /// and submit once whole. One chain or flight at a
    /// time; a second refuses by name before anything
    /// records.
    pub fn begin_guest_chain(&mut self) -> Result<GuestChainRecording, RecorderError> {
        if self.guest_flight || self.guest_chain_open {
            return Err(RecorderError::ChainPending);
        }
        self.evict_guest_pipelines_over_cap();
        self.trim_guest_samplers();
        self.trim_resident_bodies();
        self.trim_allocation_pressure();
        self.guest_texture_epoch += 1;
        self.begin_guest_chain_surfaces();
        self.guest_chain_open = true;
        Ok(GuestChainRecording {
            passes: Vec::new(),
            servings: std::mem::take(&mut self.guest_serving_pool),
            body: GuestBodyMemo::default(),
        })
    }

    /// Record one judged chain pass into its own
    /// command pair beside the passes already recorded,
    /// committing its retained surfaces at record with
    /// retirements in the graveyard, so the next pass
    /// plans against the store the pass before it left
    /// standing, exactly as when every pass fenced
    /// alone. Nothing submits here. A failed pass
    /// cleans itself whole; the caller aborts the
    /// recording, and no recorded pair ever submits.
    pub fn record_guest_chain_pass(
        &mut self,
        recording: &mut GuestChainRecording,
        plan: GuestScenePlan,
        readback: bool,
    ) -> Result<(), RecorderError> {
        if !self.guest_chain_open {
            return Err(RecorderError::ChainPending);
        }
        let buffers = self.allocate_guest_pair()?;
        let body_at = recording.body.lengths();
        match self.build_guest_pass(
            plan,
            readback,
            Some(buffers),
            true,
            &mut recording.servings,
            &mut recording.body,
        ) {
            Ok(pass) => match self.scene.mark_recorded() {
                Ok(()) => {
                    recording.passes.push(pass);
                    Ok(())
                }
                Err(why) => {
                    // The pass's objects die here, the
                    // servings it built with them: no
                    // standing serving names their views
                    // past this failure.
                    self.retire_servings(&mut recording.servings);
                    self.destroy_guest_passes(vec![pass]);
                    Err(why.into())
                }
            },
            Err(why) => {
                recording.body.truncate(body_at);
                self.free_guest_pair(buffers);
                Err(why)
            }
        }
    }

    /// Submit one recorded chain whole: every pass's
    /// pair in guest order in one submission behind the
    /// one fence, where each pass fenced alone before.
    /// A submit failure idles the device, fails every
    /// pass's surfaces and destroys the recorded work,
    /// as a single scene's failure always has.
    pub fn submit_guest_chain(
        &mut self,
        recording: GuestChainRecording,
    ) -> Result<GuestFlight, RecorderError> {
        self.guest_chain_open = false;
        let GuestChainRecording {
            passes, servings, ..
        } = recording;
        if passes.is_empty() {
            self.guest_serving_pool = servings;
            return Err(RecorderError::ChainPending);
        }
        let mut buffers: Vec<vk::CommandBuffer> = passes
            .iter()
            .flat_map(|pass| {
                let (prerender, render) = pass.buffers.expect("a chain pass owns its pair");
                [prerender, render]
            })
            .collect();
        if let Some((start, end)) = self.guest_timestamp_buffers() {
            buffers.insert(0, start);
            buffers.push(end);
        }
        let submitted = unsafe {
            self.device.queue_submit(
                self.queue,
                &[vk::SubmitInfo::default().command_buffers(&buffers)],
                self.fence,
            )
        };
        match submitted {
            Ok(()) => {
                let count = passes.len() as u64;
                self.scene.mark_chain_submitted(count)?;
                self.guest_submissions += 1;
                self.guest_flight = true;
                Ok(GuestFlight { passes, servings })
            }
            Err(why) => {
                unsafe {
                    let _ = self.device.device_wait_idle();
                    let _ = self.device.reset_fences(&[self.fence]);
                }
                let count = passes.len() as u64;
                for pass in &passes {
                    self.fail_guest_surfaces(&pass.plan);
                }
                self.destroy_guest_passes(passes);
                self.guest_serving_graveyard.extend(servings);
                self.flush_serving_graveyard();
                self.drop_pending_textures();
                self.flush_guest_graveyard();
                let _ = self.scene.abandon_recorded(count);
                Err(why.into())
            }
        }
    }

    /// Abort one recorded chain before its submission:
    /// the recorded pairs die unsubmitted, their objects
    /// and attachments with them, and the graveyard
    /// flushes because nothing submitted names what it
    /// holds. The caller invalidates the surfaces the
    /// chain named, as a refused chain always has.
    pub fn abort_guest_chain(&mut self, recording: GuestChainRecording) {
        self.guest_chain_open = false;
        let count = recording.passes.len() as u64;
        let GuestChainRecording {
            passes, servings, ..
        } = recording;
        self.destroy_guest_passes(passes);
        // Pooled servings survive an abort whole: the
        // recorded work naming them died unsubmitted,
        // and their sources stand as they stood.
        self.guest_serving_pool = self.retain_owned_servings(servings);
        self.flush_serving_graveyard();
        self.drop_pending_textures();
        self.flush_guest_graveyard();
        if count > 0 {
            let _ = self.scene.abandon_recorded(count);
        }
    }

    /// Record one judged guest scene into the standing
    /// command pair and submit it behind the fence,
    /// without waiting: the flight owns the plan,
    /// attachments and per-draw objects until
    /// [`Recorder::finish_guest`] drains the fence.
    /// Where `readback` stands, the stored picture's
    /// copy queues in the submission and its bytes
    /// harvest at the finish; where it does not, the
    /// picture stays in its retained image alone, so a
    /// final image presents in place with no copy or
    /// map behind it. Where `defer_commit` stands, the
    /// retained surfaces commit at submission with
    /// retirements in the graveyard, so the predicted
    /// final image presents at its recorded generation
    /// queued behind this submission. A refused plan
    /// records and submits nothing; a failed scene
    /// leaves no retained surface standing as its
    /// result. One flight at a time: a second
    /// submission while one stands unfinished refuses
    /// as `ChainPending` before anything records.
    pub fn submit_guest(
        &mut self,
        plan: GuestScenePlan,
        readback: bool,
        defer_commit: bool,
    ) -> Result<GuestFlight, RecorderError> {
        if self.guest_flight || self.guest_chain_open {
            return Err(RecorderError::ChainPending);
        }
        self.evict_guest_pipelines_over_cap();
        self.trim_guest_samplers();
        self.trim_resident_bodies();
        self.trim_allocation_pressure();
        // The resident epoch opened before planning
        // probed it, at `open_guest_texture_epoch` or
        // the chain's open; opening it again here would
        // leave this scene's planned hits unprotected
        // while it records.
        // A single scene's servings stand for its draws
        // alone: no chain carries them to a later pass,
        // and its objects die at its own finish.
        let mut servings: Vec<GuestServing> = std::mem::take(&mut self.guest_serving_pool);
        let mut body = GuestBodyMemo::default();
        let pass = match self.build_guest_pass(
            plan,
            readback,
            None,
            defer_commit,
            &mut servings,
            &mut body,
        ) {
            Ok(pass) => pass,
            Err(why) => {
                self.guest_serving_pool = self.retain_owned_servings(servings);
                self.flush_serving_graveyard();
                self.drop_pending_textures();
                self.flush_guest_graveyard();
                return Err(why);
            }
        };
        let mut buffers = vec![self.prerender, self.render];
        if let Some((start, end)) = self.guest_timestamp_buffers() {
            buffers.insert(0, start);
            buffers.push(end);
        }
        let submitted = unsafe {
            self.device.queue_submit(
                self.queue,
                &[vk::SubmitInfo::default().command_buffers(&buffers)],
                self.fence,
            )
        };
        match submitted {
            Ok(()) => {
                self.scene.mark_submitted()?;
                self.guest_submissions += 1;
                self.guest_flight = true;
                Ok(GuestFlight {
                    passes: vec![pass],
                    servings,
                })
            }
            Err(why) => {
                unsafe {
                    let _ = self.device.device_wait_idle();
                    let _ = self.device.reset_fences(&[self.fence]);
                }
                self.fail_guest_surfaces(&pass.plan);
                self.destroy_guest_passes(vec![pass]);
                self.guest_serving_graveyard.extend(servings);
                self.flush_serving_graveyard();
                self.drop_pending_textures();
                self.flush_guest_graveyard();
                self.reset_guest_pair();
                let _ = self.scene.abandon();
                Err(why.into())
            }
        }
    }

    /// Prepare and record one judged guest pass whole,
    /// into its own pair where a chain stands or the
    /// standing pair where a single scene does, and
    /// commit its retained surfaces at record where
    /// `commit_at_record` stands. Nothing submits here.
    /// A refused plan records nothing; a failed pass
    /// idles the device, fails its surfaces and destroys
    /// its objects whole, and no standing serving names
    /// a view past the failure. The servings earlier
    /// passes or chains built stand into this pass
    /// whole: their snapshots read their sources
    /// before this pass renders, as a fresh prerender
    /// copy would, even where this pass writes over
    /// those sources. They retire after it commits
    /// where its target or planes meet their sources,
    /// so a later pass never binds a serving an
    /// intervening write left stale.
    fn build_guest_pass(
        &mut self,
        mut plan: GuestScenePlan,
        readback: bool,
        buffers: Option<(vk::CommandBuffer, vk::CommandBuffer)>,
        commit_at_record: bool,
        servings: &mut Vec<GuestServing>,
        body: &mut GuestBodyMemo,
    ) -> Result<GuestPassFlight, RecorderError> {
        let build_at = std::time::Instant::now();
        let mut row_cover_pricing = PlanListPricing::default();
        let judged = judge_guest_plan(&plan, self.max_image_dimension_2d, &mut row_cover_pricing);
        self.note_row_cover_pricing(
            row_cover_pricing.allocs,
            row_cover_pricing.bytes,
            row_cover_pricing.reused,
        );
        if let Err(why) = judged {
            self.retire_servings(servings);
            self.reclaim_plan_lists(&mut plan);
            return Err(RecorderError::Refused(why));
        }
        for serving in servings.iter_mut() {
            serving.fresh = false;
        }
        let attachments = match self.prepare_guest_attachments(&plan, readback) {
            Ok(attachments) => attachments,
            Err(why) => {
                self.retire_servings(servings);
                self.reclaim_plan_lists(&mut plan);
                return Err(why);
            }
        };
        let pass = attachments.pass;

        let draws = plan.draws.len() as u32;
        // The most sampler pairs one draw binds; the pool
        // sizes from it whole, beside a copied destination.
        let pairs = plan
            .draws
            .iter()
            .map(|draw| draw.fragment_textures.len() + draw.vertex_textures.len())
            .max()
            .unwrap_or(0) as u32;
        // One auxiliary set a packed-format conversion,
        // a plane patch group or a byte seed group,
        // beside the draws' own sets whole; a direct
        // seed's own set stands where its decode
        // conversion's stood, binding the scratch
        // buffer whole instead of a raw image.
        let seed_convert = matches!(plan.seed_decode, Some(GuestSeedDecode::Convert { .. }));
        let seed_groups = plan.seed_bytes.len() as u32
            + u32::from(attachments.seed_direct || seed_convert);
        let mut conversions = seed_groups
            + plan
                .draws
                .iter()
                .flat_map(|draw| draw.fragment_textures.iter().chain(&draw.vertex_textures))
                .map(|texture| {
                    u32::from(
                        matches!(texture.retained, Some(RetainedSpelling::Convert { .. }))
                            || texture.direct_convert.is_some()
                            || texture.depth.is_some(),
                    ) + texture.injections.len() as u32
                        + texture.overlay_bytes.len() as u32
                })
                .sum::<u32>();
        // A plane conversion naming both aspects binds
        // a second sampled image beside its set.
        let mut conversion_images = plan
            .draws
            .iter()
            .flat_map(|draw| draw.fragment_textures.iter().chain(&draw.vertex_textures))
            .map(|texture| {
                let converted = match texture.depth {
                    Some(sample)
                        if sample.spelling.needs_depth() && sample.spelling.needs_stencil() =>
                    {
                        2
                    }
                    Some(_) => 1,
                    None if texture.direct_convert.is_some() => {
                        u32::from(
                            texture
                                .direct_convert
                                .as_ref()
                                .expect("direct stands")
                                .count,
                        )
                    }
                    None if matches!(texture.retained, Some(RetainedSpelling::Convert { .. })) => {
                        // A conversion beside a patch
                        // decodes the scratch rows whole
                        // and binds no sampled image.
                        u32::from(
                            texture.injections.is_empty()
                                && texture.overlay_bytes.is_empty(),
                        )
                    }
                    None => 0,
                };
                // A patch group binds its plane's aspects:
                // depth, stencil, or the packed word's both.
                let patched: u32 = texture
                    .injections
                    .iter()
                    .map(|injection| {
                        u32::from(!injection.stencil)
                            + u32::from(injection.stencil || injection.guest_format == 0x0126_6000)
                    })
                    .sum();
                converted + patched + texture.overlay_bytes.len() as u32
            })
            .sum::<u32>()
            + plan.seed_bytes.len() as u32;
        // A patch group binds its scratch and entry
        // buffers beside the draws' own storage; a byte
        // seed group binds the same pair.
        let mut patch_buffers = plan
            .draws
            .iter()
            .flat_map(|draw| draw.fragment_textures.iter().chain(&draw.vertex_textures))
            .map(|texture| {
                (texture.injections.len() + texture.overlay_bytes.len()) as u32 * 2
                    + u32::from(
                        matches!(
                            texture.retained,
                            Some(RetainedSpelling::Convert { .. })
                        ) && texture.direct_convert.is_none()
                            && (!texture.injections.is_empty()
                                || !texture.overlay_bytes.is_empty()),
                    )
            })
            .sum::<u32>()
            + plan.seed_bytes.len() as u32 * 2
            + u32::from(attachments.seed_direct || seed_convert);
        // A patch whose entries pass the device's
        // storage buffer range stands further sets
        // beside its first, each binding its scratch
        // and entry chunk and its source views whole:
        // the pool spells those sets and descriptors
        // here, at the same chunk judgement preparation
        // stands, so allocation never finds the pool
        // short. A range spelling no chunk leaves the
        // first set counted whole; preparation refuses
        // that patch by name before any set stands.
        let patch_sets = |entries: usize| {
            patch_chunk_count(
                entries.min(u32::MAX as usize) as u32,
                self.storage_range,
                self.uniform_limits.storage_align(),
            )
            .unwrap_or(1)
            .saturating_sub(1)
        };
        for texture in plan
            .draws
            .iter()
            .flat_map(|draw| draw.fragment_textures.iter().chain(&draw.vertex_textures))
        {
            for injection in &texture.injections {
                let extra = patch_sets(plane_patch_entry_count(&injection.segments));
                conversions += extra;
                conversion_images += extra
                    * (u32::from(!injection.stencil)
                        + u32::from(injection.stencil || injection.guest_format == 0x0126_6000));
                patch_buffers += extra * 2;
            }
            for overlay in &texture.overlay_bytes {
                let extra = patch_sets(byte_patch_entry_count(&overlay.segments));
                conversions += extra;
                conversion_images += extra;
                patch_buffers += extra * 2;
            }
        }
        for group in &plan.seed_bytes {
            let extra = patch_sets(byte_patch_entry_count(&group.segments));
            conversions += extra;
            conversion_images += extra;
            patch_buffers += extra * 2;
        }
        // The auxiliary sets alone stand in the pass
        // pool: conversions and patches bind sampled
        // images and storage buffers, and the pool
        // stands held between passes at its exact shape,
        // a steady chain taking the pools its finished
        // passes returned reset instead of creating and
        // destroying one a pass. The draw sets stand in
        // their own retained bundle below, never reset.
        let pool_sizes = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: patch_buffers.max(1),
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::SAMPLED_IMAGE,
                descriptor_count: conversion_images.max(1),
            },
        ];
        let pool = match self.take_guest_descriptor_pool(conversions.max(1), &pool_sizes) {
            Ok(pool) => pool,
            Err(why) => {
                self.retire_servings(servings);
                self.fail_guest_surfaces(&plan);
                self.destroy_guest_attachments(attachments);
                self.reclaim_plan_lists(&mut plan);
                return Err(why);
            }
        };

        let mut seed_patch: Option<GuestBytePatch> = None;
        let mut objects: Vec<GuestObjects> = take_shell(
            &mut self.guest_objects_shells,
            plan.draws.len(),
            &mut self.guest_object_allocs,
            &mut self.guest_object_bytes,
            &mut self.guest_object_reused,
        );
        let mut built = match self.build_byte_patch(
            pool.pool,
            &plan.seed_bytes,
            plan.seed_word_width(),
            plan.colour_key.height,
            (!attachments.seed_direct)
                .then_some(plan.seed_decode)
                .flatten()
                .map(|decode| {
                    (
                        decode,
                        attachments.picture_image.expect("seed stands colour"),
                        plan.colour_kind,
                        plan.colour_key.width,
                    )
                }),
        ) {
            Ok(built_seed) => {
                seed_patch = built_seed;
                Ok(())
            }
            Err(why) => Err(why),
        };
        if built.is_ok() && attachments.seed_direct {
            // The direct seed's draw whole, against the
            // guest pass it paints inside: the scratch
            // its groups painted binds as storage, and
            // the target's descriptor spelling decodes
            // in the fragment whole - the plain word, a
            // packed or float spelling, or the raw word
            // pair where no descriptor stands.
            let (base_format, selector) = match plan.seed_decode {
                Some(GuestSeedDecode::Convert {
                    base_format,
                    selector,
                }) => (base_format, selector),
                Some(GuestSeedDecode::Raw64) => (u32::MAX, 0),
                None => (0x0c, 0),
            };
            let patch = seed_patch.as_ref().expect("direct seed patch stands");
            match self.prepare_seed_direct(
                pool.pool,
                AuxKind::SeedDirect {
                    colour: plan.colour_kind,
                    alpha_fix: plan.alpha_fix,
                    base_format,
                    selector,
                },
                plan.samples,
                plan.raw,
                patch.scratch.buffer,
                u64::from(plan.seed_word_width()) * u64::from(plan.colour_key.height) * 4,
                pass,
                plan.aux_pass_spelling(),
                plan.width,
                plan.height,
                plan.seed_word_width(),
            ) {
                Ok(draw) => {
                    seed_patch
                        .as_mut()
                        .expect("direct seed patch stands")
                        .direct = Some(draw);
                }
                Err(why) => built = Err(why),
            }
        }
        // Every draw's pipeline stands before its sets:
        // the pass takes the retained bundle spelling
        // its layout sequence whole, or allocates all
        // its draw sets in one call in draw order, and
        // gathers their writes whole for one update, as
        // the proven scene holds and writes its sets,
        // where every pass allocated its sets whole and
        // its pool reset freed them at the finish.
        // The pipeline list stands in a pooled shell
        // reserving its exact count once and returning
        // empty below, where it grew from a fresh
        // allocation and died with the pass; a pass
        // whose seed already failed reserves nothing.
        let mut pipelines: Vec<usize> = take_shell(
            &mut self.guest_pipeline_shells,
            if built.is_ok() { plan.draws.len() } else { 0 },
            &mut self.guest_pass_list_allocs,
            &mut self.guest_pass_list_bytes,
            &mut self.guest_pass_list_reused,
        );
        if built.is_ok() {
            for draw in &plan.draws {
                match self.guest_pipeline(&plan, pass, draw) {
                    Ok(pipeline) => {
                        pipelines.push(pipeline);
                    }
                    Err(why) => {
                        built = Err(why);
                        break;
                    }
                }
            }
        }
        let mut draw_sets: Option<GuestDescriptorSets> = None;
        if built.is_ok() && !pipelines.is_empty() {
            // The draw pool sizes spell on the stack
            // whole, the destination reader's size
            // standing last where it stands, as the
            // reference shape spells its pool sizes in
            // a standing array, where a heap list
            // allocated and died a pass.
            let dynamic = self.dynamic_limits.0 >= 2 && self.dynamic_limits.1 >= 1;
            let draw_pool_sizes = [
                vk::DescriptorPoolSize {
                    // Three SA and clip blocks, and a
                    // uniform window beside each SA
                    // bank, a draw.
                    ty: if dynamic {
                        vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC
                    } else {
                        vk::DescriptorType::UNIFORM_BUFFER
                    },
                    descriptor_count: (draws * 5).max(1),
                },
                vk::DescriptorPoolSize {
                    ty: if dynamic {
                        vk::DescriptorType::STORAGE_BUFFER_DYNAMIC
                    } else {
                        vk::DescriptorType::STORAGE_BUFFER
                    },
                    descriptor_count: (draws * 2).max(1),
                },
                vk::DescriptorPoolSize {
                    ty: vk::DescriptorType::SAMPLED_IMAGE,
                    descriptor_count: (draws * (pairs + 1)).max(1),
                },
                vk::DescriptorPoolSize {
                    ty: vk::DescriptorType::SAMPLER,
                    descriptor_count: (draws * pairs).max(1),
                },
                vk::DescriptorPoolSize {
                    ty: vk::DescriptorType::INPUT_ATTACHMENT,
                    descriptor_count: draws.max(1),
                },
            ];
            let draw_pool_sizes = &draw_pool_sizes[..if plan.dest_input { 5 } else { 4 }];
            match self.take_guest_descriptor_sets(&pipelines, draw_pool_sizes) {
                Ok(held) => draw_sets = Some(held),
                Err(why) => built = Err(why),
            }
        }
        // One retained serving a chain: the same window,
        // conversion or plane plan named by many draws,
        // in this pass or a later one whose sources no
        // intervening pass wrote, copies and decodes
        // once in the first prerender half that names it
        // and every later draw binds that image, where
        // each draw, and then each pass, rebuilt the
        // whole serving before.
        // The pass body whole in its arenas before any
        // draw object stands: every SA bank, clip block
        // and geometry placement written under one map a
        // chunk, where every draw took, mapped and
        // unmapped three uniform buffers and a geometry
        // buffer of its own. The arenas die with the
        // pass past its fence, as the per-draw buffers
        // did, and a failed build releases what it took.
        let mut arenas: Vec<super::HostBuffer> = Vec::new();
        let mut placements: Vec<DrawBodyPlacement> = Vec::new();
        if built.is_ok() {
            match self.build_body_arena(&plan, body) {
                Ok((taken, placed)) => {
                    arenas = taken;
                    placements = placed;
                }
                Err(why) => built = Err(why),
            }
        }
        let mut writes = std::mem::take(&mut self.guest_desc_writes);
        writes.clear();
        // Each draw's write specs in the gathered list,
        // in draw order: the sharing judgement below
        // compares descriptor contents whole from them.
        let mut spec_ranges: Vec<(usize, usize)> = Vec::new();
        if built.is_ok() {
            writes.reserve_for(&plan);
            let held_sets: &[[vk::DescriptorSet; 4]] = match &draw_sets {
                Some(held) => &held.sets,
                None => &[],
            };
            for (((draw, pipeline), &sets), placement) in plan
                .draws
                .iter()
                .zip(pipelines.iter().copied())
                .zip(held_sets)
                .zip(&placements)
            {
                let spec_start = writes.specs.len();
                match self.guest_objects(
                    pool.pool,
                    &plan,
                    &attachments,
                    draw,
                    servings,
                    pipeline,
                    sets,
                    *placement,
                    &mut writes,
                ) {
                    Ok(built_draw) => {
                        spec_ranges.push((spec_start, writes.specs.len()));
                        push_priced(
                            &mut objects,
                            built_draw,
                            &mut self.guest_object_allocs,
                            &mut self.guest_object_bytes,
                        );
                    }
                    Err(why) => {
                        built = Err(why);
                        break;
                    }
                }
            }
        }
        // The shell names pipeline places alone, the
        // cache owning the pipelines and each object
        // copying its place, so it returns empty here
        // whole, under the object list's caps beside
        // it, with nothing submitted naming it.
        return_shell(
            &mut self.guest_pipeline_shells,
            pipelines,
            GUEST_OBJECTS_SHELL_CAP,
            GUEST_OBJECTS_SHELL_CAPACITY,
        );
        if built.is_ok() {
            // Share descriptor sets whole: a draw whose
            // descriptor contents stand identical to an
            // earlier draw's - same layout, same buffers
            // at zero, same views and samplers, the SA
            // and clip banks differing only in the
            // dynamic offset the bind carries - binds
            // that draw's sets instead of its own.
            // Binding a fresh set a draw priced the
            // driver a whole descriptor load a draw,
            // however many draws named the same
            // contents; binding the standing sets at a
            // new offset, or skipping where the offset
            // stands too, is the proven shape. A window
            // buffer stands its own a draw, so a window
            // draw shares nothing, exactly as its
            // contents spell. Only a leader's writes
            // stand desired beside it: a follower's own
            // sets bind nowhere, and their writes priced
            // the flush and the update whole for
            // descriptors no draw reads.
            if self.dynamic_limits.0 >= 2 && self.dynamic_limits.1 >= 1 {
                let followers =
                    share_guest_sets(&mut objects, &writes, &spec_ranges, &self.guest_pipelines);
                writes.keep_leader_specs(&spec_ranges, &followers);
            }
            let held = draw_sets.as_mut().map(|held| &mut held.written);
            let (called, desired, spelled, skipped) = writes.flush(&self.device, held);
            if called {
                self.guest_desc_set_updates += 1;
            }
            self.guest_desc_writes_desired += desired;
            self.guest_desc_writes_written += spelled;
            self.guest_desc_writes_skipped += skipped;
        }
        self.guest_desc_write_allocs += writes.allocs;
        self.guest_desc_write_bytes += writes.bytes;
        if writes.allocs == 0 && !writes.specs.is_empty() {
            self.guest_desc_write_reused += 1;
        }
        writes.clear();
        if writes.capacity_bytes() <= GUEST_DESCRIPTOR_WRITE_SCRATCH_CAP_BYTES {
            self.guest_desc_writes = writes;
        }
        self.guest_build_total += build_at.elapsed();
        let outcome = built.and_then(|()| {
            // Recording names the standing pair whole;
            // a chain pass swaps its own pair in for the
            // record and restores the standing pair, so
            // every recorded command lands in the pass's
            // buffers and no sibling's.
            let standing = (self.prerender, self.render);
            if let Some(pair) = buffers {
                self.prerender = pair.0;
                self.render = pair.1;
            }
            let record_at = std::time::Instant::now();
            let recorded = self.record_guest(&plan, &attachments, &objects, seed_patch.as_ref());
            self.guest_record_pass_total += record_at.elapsed();
            self.prerender = standing.0;
            self.render = standing.1;
            recorded
        });
        if let Err(why) = outcome {
            unsafe {
                let _ = self.device.device_wait_idle();
            }
            self.retire_servings(servings);
            self.fail_guest_surfaces(&plan);
            self.destroy_guest_objects(objects);
            for arena in arenas {
                self.release_host_buffer(arena);
            }
            if let Some(seed_patch) = seed_patch {
                self.destroy_byte_patch(seed_patch);
            }
            self.return_guest_descriptor_pool(pool);
            if let Some(held) = draw_sets {
                self.return_guest_descriptor_sets(held);
            }
            self.destroy_guest_attachments(attachments);
            if buffers.is_none() {
                self.reset_guest_pair();
            }
            self.reclaim_plan_lists(&mut plan);
            return Err(why);
        }
        if commit_at_record {
            // Retained order, layouts and invalidation
            // commit now, retirements held in the
            // graveyard: the next pass plans against this
            // store, the predicted final image presents
            // at its generation queued behind the chain's
            // one submission, and nothing it names dies
            // before the finish fence.
            self.commit_guest_surfaces(&plan, &attachments, true);
        }
        // This pass rendered over its target and planes
        // after every serving it built or bound copied
        // its sources in the prerender half, so a
        // serving whose source this pass wrote stands
        // for this pass alone and retires here, before
        // any later pass can bind it stale.
        self.guest_serving_graveyard
            .extend(prune_servings(servings, &plan));
        Ok(GuestPassFlight {
            plan,
            attachments,
            objects,
            arenas,
            seed_patch,
            pool,
            sets: draw_sets,
            buffers,
            committed: commit_at_record,
        })
    }

    fn allocate_guest_pair(
        &mut self,
    ) -> Result<(vk::CommandBuffer, vk::CommandBuffer), RecorderError> {
        if let Some(pair) = self.guest_pair_pool.pop() {
            return Ok(pair);
        }
        let allocate = |pool: vk::CommandPool| unsafe {
            self.device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
        };
        let prerender = allocate(self.prerender_pool)?[0];
        match allocate(self.render_pool) {
            Ok(render) => Ok((prerender, render[0])),
            Err(why) => {
                unsafe {
                    self.device
                        .free_command_buffers(self.prerender_pool, &[prerender]);
                }
                Err(why.into())
            }
        }
    }

    /// Return one pair to the pool, reset whole, where
    /// the pool stands under its cap; past it the pair
    /// frees. The caller proved nothing submitted still
    /// names it, as `destroy_guest_passes` spells.
    fn free_guest_pair(&mut self, pair: (vk::CommandBuffer, vk::CommandBuffer)) {
        const PAIR_POOL_CAP: usize = 16;
        if self.guest_pair_pool.len() >= PAIR_POOL_CAP {
            unsafe {
                self.device
                    .free_command_buffers(self.prerender_pool, &[pair.0]);
                self.device
                    .free_command_buffers(self.render_pool, &[pair.1]);
            }
            return;
        }
        unsafe {
            let _ = self
                .device
                .reset_command_buffer(pair.0, vk::CommandBufferResetFlags::empty());
            let _ = self
                .device
                .reset_command_buffer(pair.1, vk::CommandBufferResetFlags::empty());
        }
        self.guest_pair_pool.push(pair);
    }

    /// Destroy recorded or finished passes whole: their
    /// objects, attachments and own command pairs, the
    /// auxiliary pool returning reset and the draw sets
    /// returning whole to the held bundles. The caller
    /// proved nothing submitted still names them: the
    /// finish fence completed, the device idled, or
    /// they never submitted.
    fn destroy_guest_passes(&mut self, passes: Vec<GuestPassFlight>) {
        for mut pass in passes {
            self.reclaim_plan_lists(&mut pass.plan);
            self.destroy_guest_objects(pass.objects);
            for arena in pass.arenas {
                self.release_host_buffer(arena);
            }
            if let Some(seed_patch) = pass.seed_patch {
                self.destroy_byte_patch(seed_patch);
            }
            self.return_guest_descriptor_pool(pass.pool);
            if let Some(held) = pass.sets {
                self.return_guest_descriptor_sets(held);
            }
            self.destroy_guest_attachments(pass.attachments);
            if let Some(pair) = pass.buffers {
                self.free_guest_pair(pair);
            }
        }
    }

    /// Finish one submitted guest submission: wait its
    /// one fence, harvest every pass's readback bytes
    /// its submission queued, commit any retained
    /// surfaces the submission did not, flush the
    /// graveyard, and only then destroy the per-pass
    /// objects and reset the standing pair. Answers
    /// each pass's bytes in guest order and how long
    /// the fence wait itself took, so a deferred finish
    /// can prove the drain overlapped the guest frame
    /// instead of stalling it. A wait or harvest
    /// failure idles the device, leaves no retained
    /// surface standing as the submission's result, and
    /// still resets for the next scene.
    pub fn finish_guest(
        &mut self,
        flight: GuestFlight,
    ) -> Result<
        (
            Vec<(Vec<u8>, Option<GuestDepthWriteback>, Vec<u8>)>,
            std::time::Duration,
        ),
        RecorderError,
    > {
        let GuestFlight {
            mut passes,
            servings,
        } = flight;
        let wait_started = std::time::Instant::now();
        let waited = unsafe { self.device.wait_for_fences(&[self.fence], true, u64::MAX) };
        let wait = wait_started.elapsed();
        let outcome = match waited {
            Ok(()) => passes
                .iter()
                .map(|pass| {
                    self.harvest_guest_readback(&pass.plan, &pass.attachments)
                        .and_then(|pixels| {
                            self.harvest_depth_readback(&pass.attachments)
                                .and_then(|depth| {
                                    self.harvest_diag_grid(&pass.plan, &pass.attachments)
                                        .map(|grid| (pixels, depth, grid))
                                })
                        })
                })
                .collect::<Result<Vec<_>, _>>(),
            Err(why) => {
                unsafe {
                    let _ = self.device.device_wait_idle();
                }
                Err(why.into())
            }
        };
        match &outcome {
            Ok(_) => {
                // The fence proves every pending upload
                // landed: the resident entries stand
                // whole for the next chain, less any the
                // commit below invalidates over their
                // guest bytes.
                for entry in &mut self.guest_textures {
                    entry.pending = false;
                }
                for pass in &passes {
                    if !pass.committed {
                        // The fence completed, so retained
                        // order, layouts and invalidation
                        // commit now, before transient
                        // objects die.
                        self.commit_guest_surfaces(&pass.plan, &pass.attachments, false);
                    }
                }
            }
            Err(_) => {
                for pass in &passes {
                    self.fail_guest_surfaces(&pass.plan);
                }
                self.drop_pending_textures();
            }
        }
        self.flush_guest_graveyard();
        self.harvest_guest_timestamps();
        if outcome.is_ok() {
            self.pool_finished_servings(servings, &mut passes);
        } else {
            self.guest_serving_graveyard.extend(servings);
        }
        self.flush_serving_graveyard();
        let scenes = passes.len() as u64;
        let draws: u64 = passes.iter().map(|pass| pass.plan.draws.len() as u64).sum();
        let standing = passes.iter().any(|pass| pass.buffers.is_none());
        self.destroy_guest_passes(passes);
        if standing {
            self.reset_guest_pair();
        } else {
            unsafe {
                let _ = self.device.reset_fences(&[self.fence]);
            }
        }
        self.guest_flight = false;
        let harvested = outcome?;
        self.scenes_executed += scenes;
        self.draws_executed += draws;
        Ok((harvested, wait))
    }

    /// One judged guest scene recorded, submitted and
    /// finished synchronously: the submission and its
    /// finish in one step, exactly the fence discipline
    /// a non-deferrable single scene takes.
    pub fn execute_guest(
        &mut self,
        plan: GuestScenePlan,
        readback: bool,
    ) -> Result<Vec<u8>, RecorderError> {
        // A plan handed in whole planned under no epoch
        // of its own; open one here as submit once did.
        self.open_guest_texture_epoch();
        let flight = self.submit_guest(plan, readback, false)?;
        Ok(self.finish_guest(flight)?.0.remove(0).0)
    }

    /// Whether a guest submission stands submitted and
    /// unfinished, owning the fence.
    pub fn guest_flight_pending(&self) -> bool {
        self.guest_flight
    }

    fn destroy_guest_objects(&mut self, mut objects: Vec<GuestObjects>) {
        for mut object in objects.drain(..) {
            for texture in object.textures.drain(..) {
                self.destroy_guest_texture(texture);
            }
            return_shell(
                &mut self.guest_object_texture_shells,
                object.textures,
                GUEST_OBJECT_SHELL_CAP,
                GUEST_OBJECT_SHELL_CAPACITY,
            );
            for held in object.buffers.drain(..) {
                self.release_host_buffer(held);
            }
            return_shell(
                &mut self.guest_object_buffer_shells,
                object.buffers,
                GUEST_OBJECT_SHELL_CAP,
                GUEST_OBJECT_SHELL_CAPACITY,
            );
        }
        return_shell(
            &mut self.guest_objects_shells,
            objects,
            GUEST_OBJECTS_SHELL_CAP,
            GUEST_OBJECTS_SHELL_CAPACITY,
        );
    }

    /// Reset the command pair and fence after their
    /// fence completed or the device idled: never
    /// under a submission still standing.
    fn reset_guest_pair(&self) {
        unsafe {
            let _ = self
                .device
                .reset_command_buffer(self.prerender, vk::CommandBufferResetFlags::empty());
            let _ = self
                .device
                .reset_command_buffer(self.render, vk::CommandBufferResetFlags::empty());
            let _ = self.device.reset_fences(&[self.fence]);
        }
    }

    /// The sampled diagnostic's stored-grid bytes
    /// through its standing map; empty off the
    /// sampled chain.
    fn harvest_diag_grid(
        &self,
        plan: &GuestScenePlan,
        attachments: &GuestAttachments,
    ) -> Result<Vec<u8>, RecorderError> {
        let Some(diag_grid) = &attachments.diag_grid else {
            return Ok(Vec::new());
        };
        let (stored_width, stored_height) = plan.stored_extent();
        let bytes = (u64::from(stored_width) * u64::from(stored_height) * plan.colour_kind.bytes())
            as usize;
        self.read_host(diag_grid.mapped, diag_grid.memory, bytes)
    }

    fn harvest_guest_readback(
        &self,
        plan: &GuestScenePlan,
        attachments: &GuestAttachments,
    ) -> Result<Vec<u8>, RecorderError> {
        let Some(readback) = &attachments.readback else {
            return Ok(Vec::new());
        };
        let size = (u64::from(attachments.picture_width)
            * u64::from(attachments.picture_height)
            * plan.colour_kind.bytes()) as usize;
        let mut pixels = self.read_host(readback.mapped, readback.memory, size)?;
        if plan.alpha_fix {
            // The guest format stores no alpha lane: the
            // half-float lane reads one whole.
            for texel in pixels.chunks_exact_mut(8) {
                texel[6] = 0x00;
                texel[7] = 0x3c;
            }
        }
        Ok(pixels)
    }

    /// Trim the resident and seen bodies to their caps
    /// whole, coldest chunk first. Called only where a
    /// chain or scene opens with no flight submitted
    /// and no chain recording, so no recorded or
    /// submitted work names an evicted chunk; a chain
    /// that promoted past the cap trims at its
    /// successor's open, its hottest chunks refreshed
    /// by their last naming.
    fn trim_resident_bodies(&mut self) {
        // The chain stamp every pass of the opening
        // chain or scene names its bodies under: a body
        // remembered under an earlier stamp promotes, a
        // body remembered under this one stands seen
        // first however many draws name it here.
        self.guest_body_clock += 1;
        while self.guest_body_resident_bytes > BODY_RESIDENT_BYTES
            || self.guest_body_resident.len() + self.guest_clip_resident.len()
                > BODY_RESIDENT_CAP + CLIP_RESIDENT_CAP
        {
            let Some(at) = self
                .guest_body_chunks
                .iter()
                .enumerate()
                .min_by_key(|(_, chunk)| (chunk.last_used, chunk.id))
                .map(|(at, _)| at)
            else {
                break;
            };
            let chunk = self.guest_body_chunks.remove(at);
            self.guest_body_resident.retain(|_, entry| {
                if entry.chunk == chunk.id {
                    self.guest_body_resident_bytes -= entry.range;
                    self.guest_body_resident_evicted += 1;
                    false
                } else {
                    true
                }
            });
            self.guest_clip_resident.retain(|_, entry| {
                if entry.chunk == chunk.id {
                    self.guest_body_resident_evicted += 1;
                    false
                } else {
                    true
                }
            });
            self.release_host_buffer(chunk.held);
        }
        let stamp = self.guest_body_clock;
        if self.guest_body_seen.len() > BODY_SEEN_CAP
            || self.guest_body_seen_bytes > BODY_SEEN_BYTES
        {
            let mut dropped = 0u64;
            self.guest_body_seen.retain(|_, seen| {
                let keep = seen.last_used + BODY_SEEN_CHAINS >= stamp;
                if !keep {
                    dropped += seen.body.len() as u64;
                }
                keep
            });
            self.guest_body_seen_bytes -= dropped;
        }
        if self.guest_body_seen.len() > BODY_SEEN_CAP
            || self.guest_body_seen_bytes > BODY_SEEN_BYTES
        {
            let mut order: Vec<(u64, (usize, u64), u64)> = self
                .guest_body_seen
                .iter()
                .map(|(key, seen)| (seen.last_used, *key, seen.body.len() as u64))
                .collect();
            order.sort_unstable();
            for (_, key, bytes) in order {
                if self.guest_body_seen.len() <= BODY_SEEN_CAP
                    && self.guest_body_seen_bytes <= BODY_SEEN_BYTES
                {
                    break;
                }
                if self.guest_body_seen.remove(&key).is_some() {
                    self.guest_body_seen_bytes -= bytes;
                }
            }
        }
        if self.guest_clip_seen.len() > CLIP_SEEN_CAP {
            self.guest_clip_seen
                .retain(|_, last_used| *last_used + BODY_SEEN_CHAINS >= stamp);
        }
        if self.guest_clip_seen.len() > CLIP_SEEN_CAP {
            let mut order: Vec<(u64, [u8; 112])> = self
                .guest_clip_seen
                .iter()
                .map(|(key, last_used)| (*last_used, *key))
                .collect();
            order.sort_unstable();
            for (_, key) in order {
                if self.guest_clip_seen.len() <= CLIP_SEEN_CAP {
                    break;
                }
                self.guest_clip_seen.remove(&key);
            }
        }
    }

    /// Refresh one resident chunk's stamp where a body
    /// or clip it holds is named whole, answering the
    /// chunk buffer's descriptor identity beside it.
    fn touch_resident_chunk(&mut self, chunk: u64, stamp: u64) -> u64 {
        if let Some(held) = self
            .guest_body_chunks
            .iter_mut()
            .find(|held| held.id == chunk)
        {
            held.last_used = stamp;
            held.held.id
        } else {
            0
        }
    }

    /// The resident placement naming this body whole,
    /// refreshed at the chain's stamp, where one
    /// stands: the held allocation proves the address
    /// names this body alone.
    fn resident_body(
        &mut self,
        body: &std::sync::Arc<[u8]>,
        range: u64,
        stamp: u64,
    ) -> Option<(vk::Buffer, u64, u64)> {
        let key = (std::sync::Arc::as_ptr(body) as *const u8 as usize, range);
        let entry = self.guest_body_resident.get_mut(&key)?;
        debug_assert!(std::sync::Arc::ptr_eq(&entry.body, body));
        entry.last_used = stamp;
        let (buffer, offset, chunk) = (entry.buffer, entry.offset, entry.chunk);
        self.guest_body_resident_hits += 1;
        let identity = self.touch_resident_chunk(chunk, stamp);
        Some((buffer, offset, identity))
    }

    /// Promote every body and clip this pass names a
    /// second chain into residency whole, before any
    /// arena placement is priced: seen bodies pack
    /// into the standing chunk at their alignments,
    /// each chunk written through its standing map
    /// whole, a body seen first stands remembered for
    /// its next naming, and a resident body stands as
    /// it is. A promotion failure fails the pass
    /// whole; promotions already written stay
    /// resident, their bytes valid whoever names them
    /// next, and a body whose write never stood stays
    /// seen for its next naming.
    fn promote_seen_bodies(
        &mut self,
        plan: &GuestScenePlan,
        stamp: u64,
    ) -> Result<(), RecorderError> {
        // One promotion whole: the body or clip, its
        // alignment, and where it packed.
        enum Promote {
            Body(std::sync::Arc<[u8]>, u64),
            Clip([u8; 112]),
        }
        impl Promote {
            fn len(&self) -> u64 {
                match self {
                    Promote::Body(_, range) => *range,
                    Promote::Clip(clip) => clip.len() as u64,
                }
            }

            /// The body whole at its range: the captured
            /// bytes truncated or zero-padded to it, as
            /// the arena write spells beside it.
            unsafe fn write(&self, dst: *mut u8) {
                unsafe {
                    match self {
                        Promote::Body(body, range) => {
                            let take = body.len().min(*range as usize);
                            std::ptr::copy_nonoverlapping(body.as_ptr(), dst, take);
                            std::ptr::write_bytes(
                                dst.add(take),
                                0,
                                *range as usize - take,
                            );
                        }
                        Promote::Clip(clip) => {
                            std::ptr::copy_nonoverlapping(clip.as_ptr(), dst, clip.len());
                        }
                    }
                }
            }
        }
        let uniform_align = self.uniform_limits().uniform_align();
        let mut pending: Vec<(Promote, u64)> = Vec::new();
        let mut pending_bodies: vitars_platform::fasthash::FxHashSet<(usize, u64)> =
            Default::default();
        let mut pending_clips: vitars_platform::fasthash::FxHashSet<[u8; 112]> =
            Default::default();
        for draw in &plan.draws {
            for (body, range, align) in [
                (&draw.vert_sa.bytes, draw.vert_sa.range, uniform_align),
                (&draw.frag_sa.bytes, draw.frag_sa.range, uniform_align),
                (&draw.geometry, draw.geometry.len() as u64, 16),
            ] {
                if range == 0 || range > BODY_RESIDENT_MAX_BODY as u64 {
                    continue;
                }
                let key = (std::sync::Arc::as_ptr(body) as *const u8 as usize, range);
                if pending_bodies.contains(&key) {
                    continue;
                }
                // One probe names the body whole: seen
                // under an earlier chain it promotes,
                // seen under this one it stands, and
                // unseen it stands remembered unless it
                // already stands resident, whose
                // promotion took its seen entry whole.
                match self.guest_body_seen.entry(key) {
                    std::collections::hash_map::Entry::Occupied(seen) => {
                        if seen.get().last_used != stamp
                            && !self.guest_body_resident.contains_key(&key)
                        {
                            pending_bodies.insert(key);
                            pending.push((Promote::Body(body.clone(), range), align));
                        }
                    }
                    std::collections::hash_map::Entry::Vacant(seen) => {
                        if !self.guest_body_resident.contains_key(&key) {
                            self.guest_body_seen_bytes += body.len() as u64;
                            seen.insert(SeenBody {
                                body: body.clone(),
                                last_used: stamp,
                            });
                        }
                    }
                }
            }
            let clip = draw.clip_block;
            if !pending_clips.contains(&clip) {
                match self.guest_clip_seen.entry(clip) {
                    std::collections::hash_map::Entry::Occupied(seen) => {
                        if *seen.get() != stamp
                            && !self.guest_clip_resident.contains_key(&clip)
                        {
                            pending_clips.insert(clip);
                            pending.push((Promote::Clip(clip), uniform_align));
                        }
                    }
                    std::collections::hash_map::Entry::Vacant(seen) => {
                        if !self.guest_clip_resident.contains_key(&clip) {
                            seen.insert(stamp);
                        }
                    }
                }
            }
        }
        if pending.is_empty() {
            return Ok(());
        }
        let usage = vk::BufferUsageFlags::UNIFORM_BUFFER
            | vk::BufferUsageFlags::VERTEX_BUFFER
            | vk::BufferUsageFlags::INDEX_BUFFER;
        // Pack and write a chunk at a time: placements
        // gather until the chunk fills or the pending
        // list ends, then the chunk writes through its
        // standing map and every placement stands
        // resident whole.
        let mut at = 0usize;
        while at < pending.len() {
            let first_bytes = pending[at].0.len();
            let fits = self.guest_body_chunks.last().is_some_and(|chunk| {
                let offset = chunk.used.div_ceil(pending[at].1) * pending[at].1;
                offset + first_bytes <= chunk.held.size
            });
            if !fits {
                let size = BODY_RESIDENT_CHUNK_BYTES.max(first_bytes);
                let held = self.take_host_buffer(size, usage)?;
                self.guest_body_chunk_next += 1;
                self.guest_body_chunks.push(ResidentChunk {
                    id: self.guest_body_chunk_next,
                    held,
                    used: 0,
                    last_used: stamp,
                });
            }
            let chunk_at = self.guest_body_chunks.len() - 1;
            let mut placed: Vec<(usize, u64)> = Vec::new();
            {
                let chunk = &mut self.guest_body_chunks[chunk_at];
                chunk.last_used = stamp;
                while at + placed.len() < pending.len() {
                    let (item, align) = &pending[at + placed.len()];
                    let offset = chunk.used.div_ceil(*align) * align;
                    let bytes = item.len();
                    if offset + bytes > chunk.held.size {
                        break;
                    }
                    chunk.used = offset + bytes;
                    placed.push((at + placed.len(), offset));
                }
            }
            debug_assert!(!placed.is_empty());
            let (mapped, memory, buffer, chunk_id) = {
                let chunk = &self.guest_body_chunks[chunk_at];
                (
                    chunk.held.mapped,
                    chunk.held.memory,
                    chunk.held.buffer,
                    chunk.id,
                )
            };
            let (base, transient) =
                self.map_host(mapped, memory, self.guest_body_chunks[chunk_at].held.size)?;
            for &(index, offset) in &placed {
                unsafe {
                    pending[index].0.write(base.add(offset as usize));
                }
            }
            self.unmap_transient_host(memory, transient);
            self.host_writes.set(self.host_writes.get() + 1);
            for (index, offset) in placed {
                self.guest_body_resident_promoted += 1;
                match &pending[index].0 {
                    Promote::Body(body, range) => {
                        let key =
                            (std::sync::Arc::as_ptr(body) as *const u8 as usize, *range);
                        if let Some(seen) = self.guest_body_seen.remove(&key) {
                            self.guest_body_seen_bytes -= seen.body.len() as u64;
                        }
                        self.guest_body_resident_bytes += range;
                        self.guest_body_resident.insert(
                            key,
                            ResidentBody {
                                body: body.clone(),
                                range: *range,
                                buffer,
                                offset,
                                chunk: chunk_id,
                                last_used: stamp,
                            },
                        );
                    }
                    Promote::Clip(clip) => {
                        self.guest_clip_seen.remove(clip);
                        self.guest_clip_resident.insert(
                            *clip,
                            ResidentClip {
                                buffer,
                                offset,
                                chunk: chunk_id,
                                last_used: stamp,
                            },
                        );
                    }
                }
                at = index + 1;
            }
        }
        Ok(())
    }

    /// One draw's objects whole on the sets the pass
    /// allocated for it, its descriptor writes gathered
    /// into the pass's one update.
    /// The pass body in its host arenas whole: every
    /// draw's SA banks and clip block at the opened
    /// device's own uniform alignment whole, its
    /// geometry sixteen-aligned
    /// beside them, chunked between draws at the chunk
    /// cap so one draw's pieces never split. Each chunk
    /// writes through its standing map whole, indices
    /// spelled straight into it, where every draw
    /// cloned its geometry whole and took four buffers
    /// of its own. A drawless pass takes no arena. A failure releases
    /// every chunk taken, so nothing stands held by a
    /// pass that never records.
    fn build_body_arena(
        &mut self,
        plan: &GuestScenePlan,
        memo: &mut GuestBodyMemo,
    ) -> Result<(Vec<super::HostBuffer>, Vec<DrawBodyPlacement>), RecorderError> {
        // One piece's placement whole: standing in an
        // earlier arena of this chain, or placed fresh
        // in one of this scene's chunks at its offset.
        #[derive(Clone, Copy)]
        enum Piece {
            /// A memo entry by index and offset: its
            /// buffer stands once the arena that placed
            /// it allocates, this scene or an earlier.
            StandingArc(usize, u64),
            StandingClip(usize, u64),
            Fresh(usize, u64),
            /// A resident body or clip in its own
            /// buffer whole, at offset zero: no arena
            /// placement and no copy stands for it.
            Resident(vk::Buffer, u64, u64),
        }
        struct Layout {
            vert_sa: Option<Piece>,
            frag_sa: Option<Piece>,
            clip: Piece,
            geometry: Piece,
        }
        let memo_at = memo.lengths();
        // Bodies this pass names a second chain promote
        // resident before any placement is priced, so
        // the arena below carries only first-seen and
        // over-cap bodies whole.
        let stamp = self.guest_body_clock;
        self.promote_seen_bodies(plan, stamp)?;
        let uniform_align = self.uniform_limits().uniform_align();
        let align = |at: u64, to: u64| at.div_ceil(to) * to;
        let mut layouts: Vec<Layout> = Vec::with_capacity(plan.draws.len());
        let mut chunk_bytes: Vec<u64> = Vec::new();
        let mut at = 0u64;
        // Fresh pieces this scene places, by memo index
        // and chunk, so their buffers stand once the
        // chunks allocate whole.
        let mut fresh_arcs: Vec<(usize, usize)> = Vec::new();
        let mut fresh_clips: Vec<(usize, usize)> = Vec::new();
        // One piece resolved whole before it is priced:
        // resident, standing in the chain's memo, or
        // fresh to place. Each piece resolves once, by
        // the index its identity names, where pricing
        // and placement each scanned every body the
        // chain had placed before.
        #[derive(Clone, Copy)]
        enum Resolved {
            Resident(vk::Buffer, u64, u64),
            StandingArc(usize, u64),
            StandingClip(usize, u64),
            Fresh,
        }
        for draw in &plan.draws {
            let resolve_arc = |recorder: &mut Recorder,
                                   memo: &GuestBodyMemo,
                                   body: &std::sync::Arc<[u8]>,
                                   range: u64|
             -> Option<Resolved> {
                if range == 0 {
                    return None;
                }
                if let Some((buffer, offset, identity)) =
                    recorder.resident_body(body, range, stamp)
                {
                    return Some(Resolved::Resident(buffer, offset, identity));
                }
                Some(match memo.arc_at(body, range) {
                    Some(index) => Resolved::StandingArc(index, memo.arcs[index].3),
                    None => Resolved::Fresh,
                })
            };
            let vert = resolve_arc(self, memo, &draw.vert_sa.bytes, draw.vert_sa.range);
            let frag = resolve_arc(self, memo, &draw.frag_sa.bytes, draw.frag_sa.range);
            let clip = match self.guest_clip_resident.get_mut(&draw.clip_block) {
                Some(entry) => {
                    entry.last_used = stamp;
                    self.guest_body_resident_hits += 1;
                    let (buffer, offset, chunk) = (entry.buffer, entry.offset, entry.chunk);
                    let identity = self.touch_resident_chunk(chunk, stamp);
                    Resolved::Resident(buffer, offset, identity)
                }
                None => match memo.clip_at(&draw.clip_block) {
                    Some(index) => Resolved::StandingClip(index, memo.clips[index].2),
                    None => Resolved::Fresh,
                },
            };
            let geometry = resolve_arc(
                self,
                memo,
                &draw.geometry,
                draw.geometry.len() as u64,
            );
            // The pieces this draw places fresh, priced
            // whole before any stands: a draw past the
            // chunk cap starts a new chunk, its fresh
            // pieces together in one. A piece a sibling
            // piece of this same draw places first
            // prices fresh beside it, as it always has,
            // and stands at its sibling's placement.
            let fresh_bytes = [
                (matches!(vert, Some(Resolved::Fresh)), draw.vert_sa.len(), uniform_align),
                (matches!(frag, Some(Resolved::Fresh)), draw.frag_sa.len(), uniform_align),
                (
                    matches!(clip, Resolved::Fresh),
                    draw.clip_block.len(),
                    uniform_align,
                ),
                (
                    matches!(geometry, Some(Resolved::Fresh)),
                    draw.geometry.len(),
                    16,
                ),
            ]
            .iter()
            .filter(|(fresh, _, _)| *fresh)
            .fold(at, |at, (_, len, to)| align(at, *to) + *len as u64);
            if at > 0 && fresh_bytes > BODY_ARENA_CHUNK_BYTES {
                chunk_bytes.push(at);
                at = 0;
            }
            let chunk = chunk_bytes.len();
            let mut place_arc = |memo: &mut GuestBodyMemo,
                                 resolved: Option<Resolved>,
                                 body: &std::sync::Arc<[u8]>,
                                 range: u64,
                                 to: u64,
                                 at: &mut u64|
             -> Option<Piece> {
                match resolved? {
                    Resolved::Resident(buffer, offset, identity) => {
                        Some(Piece::Resident(buffer, offset, identity))
                    }
                    Resolved::StandingArc(index, offset) => {
                        Some(Piece::StandingArc(index, offset))
                    }
                    Resolved::StandingClip(..) => unreachable!("an arc stands no clip"),
                    Resolved::Fresh => {
                        if let Some(index) = memo.arc_at(body, range) {
                            return Some(Piece::StandingArc(index, memo.arcs[index].3));
                        }
                        let offset = align(*at, to);
                        *at = offset + range;
                        let index = memo.push_arc(body.clone(), range, offset);
                        fresh_arcs.push((index, chunk));
                        Some(Piece::Fresh(chunk, offset))
                    }
                }
            };
            let vert_sa = place_arc(
                memo,
                vert,
                &draw.vert_sa.bytes,
                draw.vert_sa.range,
                uniform_align,
                &mut at,
            );
            let frag_sa = place_arc(
                memo,
                frag,
                &draw.frag_sa.bytes,
                draw.frag_sa.range,
                uniform_align,
                &mut at,
            );
            let clip = match clip {
                Resolved::Resident(buffer, offset, identity) => {
                    Piece::Resident(buffer, offset, identity)
                }
                Resolved::StandingClip(index, offset) => Piece::StandingClip(index, offset),
                Resolved::StandingArc(..) => unreachable!("a clip stands no arc"),
                Resolved::Fresh => {
                    let offset = align(at, uniform_align);
                    at = offset + draw.clip_block.len() as u64;
                    let index = memo.push_clip(draw.clip_block, offset);
                    fresh_clips.push((index, chunk));
                    Piece::Fresh(chunk, offset)
                }
            };
            let geometry = place_arc(
                memo,
                geometry,
                &draw.geometry,
                draw.geometry.len() as u64,
                16,
                &mut at,
            )
            .expect("geometry stands bytes");
            layouts.push(Layout {
                vert_sa,
                frag_sa,
                clip,
                geometry,
            });
        }
        if at > 0 {
            chunk_bytes.push(at);
        }
        let usage = vk::BufferUsageFlags::UNIFORM_BUFFER
            | vk::BufferUsageFlags::VERTEX_BUFFER
            | vk::BufferUsageFlags::INDEX_BUFFER;
        let mut arenas: Vec<super::HostBuffer> = Vec::with_capacity(chunk_bytes.len());
        let taken = (|| -> Result<Vec<DrawBodyPlacement>, RecorderError> {
            for &bytes in &chunk_bytes {
                arenas.push(self.take_host_buffer(bytes.max(1), usage)?);
            }
            for &(index, chunk) in &fresh_arcs {
                memo.arcs[index].2 = arenas[chunk].buffer;
                memo.arcs[index].4 = arenas[chunk].id;
            }
            for &(index, chunk) in &fresh_clips {
                memo.clips[index].1 = arenas[chunk].buffer;
                memo.clips[index].3 = arenas[chunk].id;
            }
            // The standing map a chunk, every fresh
            // placement of its draws written under it; a
            // standing piece writes nothing again.
            for (chunk, arena) in arenas.iter().enumerate() {
                let (base, transient) = self.map_host(arena.mapped, arena.memory, arena.size)?;
                for (draw, layout) in plan.draws.iter().zip(&layouts) {
                    let write = |piece: Option<Piece>, bytes: &[u8]| {
                        if let Some(Piece::Fresh(at_chunk, offset)) = piece
                            && at_chunk == chunk
                        {
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    bytes.as_ptr(),
                                    base.add(offset as usize),
                                    bytes.len(),
                                );
                            }
                        }
                    };
                    let write_bank = |piece: Option<Piece>, bank: &super::SaBank| {
                        if let Some(Piece::Fresh(at_chunk, offset)) = piece
                            && at_chunk == chunk
                        {
                            let take = bank.bytes.len().min(bank.range as usize);
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    bank.bytes.as_ptr(),
                                    base.add(offset as usize),
                                    take,
                                );
                                std::ptr::write_bytes(
                                    base.add(offset as usize + take),
                                    0,
                                    bank.range as usize - take,
                                );
                            }
                        }
                    };
                    write_bank(layout.vert_sa, &draw.vert_sa);
                    write_bank(layout.frag_sa, &draw.frag_sa);
                    write(Some(layout.clip), &draw.clip_block);
                    write(Some(layout.geometry), &draw.geometry);
                }
                self.unmap_transient_host(arena.memory, transient);
                self.host_writes.set(self.host_writes.get() + 1);
            }
            let placed = |piece: Piece| match piece {
                Piece::StandingArc(index, offset) => {
                    (memo.arcs[index].2, offset, memo.arcs[index].4)
                }
                Piece::StandingClip(index, offset) => {
                    (memo.clips[index].1, offset, memo.clips[index].3)
                }
                Piece::Fresh(chunk, offset) => (arenas[chunk].buffer, offset, arenas[chunk].id),
                Piece::Resident(buffer, offset, identity) => (buffer, offset, identity),
            };
            Ok(layouts
                .iter()
                .map(|layout| DrawBodyPlacement {
                    vert_sa: layout.vert_sa.map(placed),
                    frag_sa: layout.frag_sa.map(placed),
                    clip: placed(layout.clip),
                    geometry: placed(layout.geometry),
                })
                .collect())
        })();
        match taken {
            Ok(placements) => {
                self.guest_body_arenas += arenas.len() as u64;
                self.guest_body_arena_bytes += chunk_bytes.iter().sum::<u64>();
                Ok((arenas, placements))
            }
            Err(why) => {
                memo.truncate(memo_at);
                for arena in arenas {
                    self.release_host_buffer(arena);
                }
                Err(why)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn guest_objects(
        &mut self,
        pool: vk::DescriptorPool,
        plan: &GuestScenePlan,
        attachments: &GuestAttachments,
        draw: &GuestDrawPlan,
        servings: &mut Vec<GuestServing>,
        pipeline: usize,
        sets: [vk::DescriptorSet; 4],
        placement: DrawBodyPlacement,
        writes: &mut GuestDescriptorWrites,
    ) -> Result<GuestObjects, RecorderError> {
        // The buffer list whole: the window blocks
        // standing beside the pass body arena, reserved
        // exact once in a pooled shell.
        let dynamic = self.guest_pipelines[pipeline].dynamic;
        let buffer_count =
            usize::from(draw.vert_window.is_some()) + usize::from(draw.frag_window.is_some());
        let mut buffers = take_shell(
            &mut self.guest_object_buffer_shells,
            buffer_count,
            &mut self.guest_object_allocs,
            &mut self.guest_object_bytes,
            &mut self.guest_object_reused,
        );
        for (set, range, placed) in [
            (sets[0], draw.vert_sa.range, placement.vert_sa),
            (sets[1], draw.frag_sa.range, placement.frag_sa),
            (sets[3], draw.clip_block.len() as u64, Some(placement.clip)),
        ] {
            let Some((buffer, offset, identity)) = placed else {
                continue;
            };
            // Dynamic spelling: the descriptor names the
            // arena whole at zero and the draw's offset
            // rides the bind, so a draw naming the same
            // contents binds this set at its own bank.
            let info = vk::DescriptorBufferInfo::default()
                .buffer(buffer)
                .offset(if dynamic { 0 } else { offset })
                .range(range);
            writes.buffer(
                set,
                0,
                if dynamic {
                    vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC
                } else {
                    vk::DescriptorType::UNIFORM_BUFFER
                },
                identity,
                info,
            );
        }
        // The memory window beside each SA bank, at
        // binding 1, in the kind the window judgement
        // spelled: uniform where the block fits the
        // uniform range, storage where the module
        // declared it so.
        let mut window_buffers = [None, None];
        for (stage, (set, block)) in [(sets[0], &draw.vert_window), (sets[1], &draw.frag_window)]
            .into_iter()
            .enumerate()
        {
            let Some(block) = block else { continue };
            let kind = match (block.storage, dynamic) {
                (true, true) => vk::DescriptorType::STORAGE_BUFFER_DYNAMIC,
                (true, false) => vk::DescriptorType::STORAGE_BUFFER,
                (false, true) => vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC,
                (false, false) => vk::DescriptorType::UNIFORM_BUFFER,
            };
            // Transfer-destination beside the descriptor
            // use: a retained-surface fill copies into
            // this block in the prerender half.
            let usage = if block.storage {
                vk::BufferUsageFlags::STORAGE_BUFFER
            } else {
                vk::BufferUsageFlags::UNIFORM_BUFFER
            } | vk::BufferUsageFlags::TRANSFER_DST;
            let held = self.take_host_buffer(block.bytes.len() as u64, usage)?;
            let buffer = held.buffer;
            let identity = held.id;
            self.write_host(held.mapped, held.memory, &block.bytes)?;
            push_priced(
                &mut buffers,
                held,
                &mut self.guest_object_allocs,
                &mut self.guest_object_bytes,
            );
            window_buffers[stage] = Some(buffer);
            let info = vk::DescriptorBufferInfo::default()
                .buffer(buffer)
                .offset(0)
                .range(block.bytes.len() as u64);
            writes.buffer(set, 1, kind, identity, info);
        }
        if draw.needs_dest {
            // The destination as the plan serves it: in
            // place, the colour attachment's own view in
            // the general layout both references spell;
            // split, the sampled copy the segment before
            // this draw lands in, read in the shader-read
            // layout the copy barrier leaves it in.
            let (view, layout, kind) = if plan.dest_input {
                (
                    attachments
                        .colour_view
                        .expect("destination reader stands colour"),
                    judged_layout(PassSpelling::judge(true).dest_descriptor_layout),
                    vk::DescriptorType::INPUT_ATTACHMENT,
                )
            } else {
                (
                    attachments
                        .dest_copy_view
                        .expect("copy-split reader stands a copy image"),
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::DescriptorType::SAMPLED_IMAGE,
                )
            };
            let image_info = vk::DescriptorImageInfo::default()
                .image_view(view)
                .image_layout(layout);
            writes.image(sets[3], 1, kind, 0, image_info);
        }
        // Geometry stands in the pass body arena whole:
        // packed vertices at the placement, clamped
        // indices after them, the index offset the
        // vertex byte count from there, four-aligned by
        // the row stride judgement.
        let (geometry, geometry_offset, _) = placement.geometry;

        // The sampler pairs in binding order, every
        // fragment pair first and every vertex pair after
        // them whole, each stage in ascending unit order.
        let mut textures: Vec<GuestTextureObjects> = take_shell(
            &mut self.guest_object_texture_shells,
            draw.fragment_textures.len() + draw.vertex_textures.len(),
            &mut self.guest_object_allocs,
            &mut self.guest_object_bytes,
            &mut self.guest_object_reused,
        );
        for (pair, plan) in draw
            .fragment_textures
            .iter()
            .chain(&draw.vertex_textures)
            .enumerate()
        {
            let pair = pair as u32;
            // A retained serving stands whole for the
            // chain: its source surfaces cannot change
            // while a pass records, and a later pass
            // binds it whole where no intervening pass
            // wrote over a source and every source still
            // stands as the image it read, so an
            // identical plan (unit and sampler aside, the
            // sampler cached by state) binds the first
            // draw's image and records no second copy,
            // decode or patch in any pass. Live self
            // windows refill per reader and plain uploads
            // answer from the resident cache, so neither
            // dedups here.
            let serving = plan.resident.is_none() && !plan.self_live;
            let mut normalized = None;
            let objects = if serving {
                // The mix answers first whole: a pool
                // standing many servings priced every
                // binding a whole-plan compare against
                // each, crops, overlay groups and texels
                // included, however few could spell it.
                let mix = plan.serving_mix();
                let mut compared = 0u64;
                let held = servings.iter().position(|held| {
                    held.mix == mix && {
                        compared += 1;
                        held.plan.same_serving(plan)
                    }
                });
                self.guest_serving_scanned += compared;
                let hit = match held {
                    Some(at) if self.serving_stands(&servings[at], plan) => {
                        if servings[at].owned.is_some() {
                            self.guest_serving_hits += 1;
                        }
                        self.guest_texture_clock += 1;
                        servings[at].last_used = self.guest_texture_clock;
                        // A full binding proving a standing
                        // serving adopts its stage onto it,
                        // so the empty bindings planned
                        // beside that stage answer from this
                        // serving whole.
                        if plan.serving_stage != 0 {
                            servings[at].plan.serving_stage = plan.serving_stage;
                        }
                        Some((servings[at].view, servings[at].id))
                    }
                    Some(at) if !plan.serving_deduped() => {
                        // A source no longer stands as the
                        // serving read it: the serving
                        // retires and this draw rebuilds
                        // whole, refusing where the source
                        // itself no longer stands.
                        self.guest_serving_graveyard.push(servings.remove(at));
                        None
                    }
                    _ => None,
                };
                match hit {
                    Some((view, view_identity)) => match self.guest_sampler(plan.sampler) {
                        Ok(sampler) => {
                            self.guest_texture_serving_dedup += 1;
                            Ok(GuestTextureObjects {
                                owned: None,
                                crops: Vec::new(),
                                owned_view: None,
                                convert: None,
                                depth_convert: None,
                                patch: None,
                                overlay_patch: None,
                                view,
                                view_identity,
                                sampler,
                                resident: false,
                            })
                        }
                        Err(why) => Err(why),
                    },
                    None if plan.serving_deduped() => {
                        // An empty binding stands only on
                        // the serving its stage built or
                        // proved earlier in this pass: with
                        // none standing it refuses whole
                        // rather than building from texels
                        // planning never staged.
                        Err(RecorderError::Refused(PlanRefusal::GuestShape(format!("record.serving_deduped_without_stage;stage={};unit={}", plan.serving_stage, plan.unit))))
                    }
                    None => {
                        // The held key stands once a chain
                        // in pooled shells whole, its
                        // proof-spelled or zero-base texels
                        // dropped: the shape and proof
                        // beside it spell those texels, and
                        // no draw clones or compares them
                        // to find its hit.
                        let mut key = self.clone_serving_plan(plan);
                        key.unit = 0;
                        normalized = Some(key);
                        self.guest_texture(pool, plan)
                    }
                }
            } else {
                self.guest_texture(pool, plan)
            };
            let objects = match objects {
                Ok(objects) => objects,
                Err(why) => {
                    for built in textures.drain(..) {
                        self.destroy_guest_texture(built);
                    }
                    return_shell(
                        &mut self.guest_object_texture_shells,
                        textures,
                        GUEST_OBJECT_SHELL_CAP,
                        GUEST_OBJECT_SHELL_CAPACITY,
                    );
                    for held in buffers.drain(..) {
                        self.release_host_buffer(held);
                    }
                    return_shell(
                        &mut self.guest_object_buffer_shells,
                        buffers,
                        GUEST_OBJECT_SHELL_CAP,
                        GUEST_OBJECT_SHELL_CAPACITY,
                    );
                    return Err(why);
                }
            };
            let image_info = vk::DescriptorImageInfo::default()
                .image_view(objects.view)
                .image_layout(if plan.depth.is_some_and(|sample| sample.direct) {
                    vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL
                } else {
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
                });
            let sampler_info = vk::DescriptorImageInfo::default().sampler(objects.sampler);
            writes.image(
                sets[2],
                pair * 2,
                vk::DescriptorType::SAMPLED_IMAGE,
                objects.view_identity,
                image_info,
            );
            writes.image(
                sets[2],
                pair * 2 + 1,
                vk::DescriptorType::SAMPLER,
                self.guest_sampler_identity(plan.sampler),
                sampler_info,
            );
            if let Some(key) = normalized {
                self.guest_texture_servings += 1;
                let serving = self.guest_serving(key, objects.view, objects.view_identity);
                servings.push(serving);
            }
            push_priced(
                &mut textures,
                objects,
                &mut self.guest_object_allocs,
                &mut self.guest_object_bytes,
            );
        }
        // Dynamic offsets in layout order: set 0, set 1
        // and set 3, binding order in each. A window
        // stands at zero in its own buffer, which also
        // keeps its draw from sharing sets below.
        let mut offsets = [0u32; 5];
        let mut offset_count = 0usize;
        if dynamic {
            for offset in [
                placement.vert_sa.map(|(_, offset, _)| offset),
                draw.vert_window.as_ref().map(|_| 0),
                placement.frag_sa.map(|(_, offset, _)| offset),
                draw.frag_window.as_ref().map(|_| 0),
                Some(placement.clip.1),
            ]
            .into_iter()
            .flatten()
            {
                offsets[offset_count] = offset as u32;
                offset_count += 1;
            }
        }
        Ok(GuestObjects {
            pipeline,
            sets,
            offsets,
            offset_count,
            buffers,
            window_buffers,
            geometry,
            geometry_offset,
            textures,
        })
    }

    /// Begin one guest pass segment: the first segment
    /// clears or loads as the plan judged, a continuation
    /// segment loads colour and depth where the segment
    /// before the destination copy left them. The clear
    /// values ride both spellings; a loading attachment
    /// never reads its own.
    fn begin_guest_segment(
        &mut self,
        pass: vk::RenderPass,
        framebuffer: vk::Framebuffer,
        width: u32,
        height: u32,
        clears: &[vk::ClearValue],
    ) -> Result<(), RecorderError> {
        self.guest_attachment_passes += 1;
        unsafe {
            self.device.cmd_begin_render_pass(
                self.render,
                &vk::RenderPassBeginInfo::default()
                    .render_pass(pass)
                    .framebuffer(framebuffer)
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D { width, height },
                    })
                    .clear_values(clears),
                vk::SubpassContents::INLINE,
            );
        }
        self.scene.begin_pass()?;
        Ok(())
    }

    /// The destination copy between segments: the colour
    /// attachment whole, at its sample count, into the
    /// sampled image the reader binds, then the
    /// attachment back to its optimal layout for the
    /// continuation pass to load. `copy_layout` is where
    /// the copy image stands (undefined before its first
    /// copy, shader-read after). Depth and resolve images
    /// are untouched: depth keeps its attachment layout
    /// across the split and the resolve is overwritten
    /// by the next segment.
    fn copy_destination(
        &mut self,
        plan: &GuestScenePlan,
        attachments: &GuestAttachments,
        copy_layout: vk::ImageLayout,
    ) {
        let copy_image = attachments
            .dest_copy_image
            .expect("copy-split reader stands a copy image");
        let colour_image = attachments
            .colour_image
            .expect("destination reader stands colour");
        let barrier = |image: vk::Image, from: vk::ImageLayout, to: vk::ImageLayout| {
            vk::ImageMemoryBarrier::default()
                .old_layout(from)
                .new_layout(to)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(image)
                .subresource_range(colour_range())
        };
        let layers = vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        };
        unsafe {
            self.guest_barriers.set(self.guest_barriers.get() + 1);
            self.device.cmd_pipeline_barrier(
                self.render,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                    | vk::PipelineStageFlags::FRAGMENT_SHADER
                    | layout_sync(copy_layout).0,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[
                    barrier(
                        colour_image,
                        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    )
                    .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
                    .dst_access_mask(vk::AccessFlags::TRANSFER_READ),
                    barrier(
                        copy_image,
                        copy_layout,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    )
                    .src_access_mask(layout_sync(copy_layout).1)
                    .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE),
                ],
            );
            self.device.cmd_copy_image(
                self.render,
                colour_image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                copy_image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[vk::ImageCopy::default()
                    .src_subresource(layers)
                    .dst_subresource(layers)
                    .extent(vk::Extent3D {
                        width: plan.width,
                        height: plan.height,
                        depth: 1,
                    })],
            );
            self.guest_barriers.set(self.guest_barriers.get() + 1);
            self.device.cmd_pipeline_barrier(
                self.render,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::FRAGMENT_SHADER
                    | vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[
                    barrier(
                        copy_image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    )
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ),
                    barrier(
                        colour_image,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    )
                    .src_access_mask(vk::AccessFlags::TRANSFER_READ)
                    .dst_access_mask(
                        vk::AccessFlags::COLOR_ATTACHMENT_READ
                            | vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                    ),
                ],
            );
        }
    }

    /// Refill one reader's live self windows between
    /// segments: each window rectangle copies out of
    /// the colour attachment as the draws before the
    /// reader left it, into the texture's own image -
    /// the raw image where a packed spelling then
    /// decodes it whole - and the attachment returns
    /// to its optimal layout for the continuation pass
    /// to load. Every reader refills its own images, so
    /// a later reader samples the attachment its own
    /// predecessors left, never an earlier reader's
    /// snapshot.
    fn refill_self_windows(
        &self,
        attachments: &GuestAttachments,
        draw: &GuestDrawPlan,
        object: &GuestObjects,
    ) {
        let barrier = |image: vk::Image, from: vk::ImageLayout, to: vk::ImageLayout| {
            vk::ImageMemoryBarrier::default()
                .old_layout(from)
                .new_layout(to)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(image)
                .subresource_range(colour_range())
        };
        let layers = vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        };
        let colour_image = attachments
            .colour_image
            .expect("live self window stands colour");
        for (texture_plan, texture) in draw
            .fragment_textures
            .iter()
            .chain(&draw.vertex_textures)
            .zip(&object.textures)
        {
            if !texture_plan.self_live {
                continue;
            }
            if let Some(patch) = &texture.overlay_patch {
                // A non-plain window refills through its
                // guest bytes: the attachment stands
                // shader-read while the patch paints the
                // descriptor's tight rows into the
                // scratch, the rows cross into the raw
                // image, and the attachment returns to
                // its optimal layout whole.
                let image = texture
                    .owned
                    .as_ref()
                    .expect("live window owns its image")
                    .0;
                let copy_image = texture
                    .convert
                    .as_ref()
                    .and_then(|convert| convert.raw_image())
                            .unwrap_or(image);
                let raw_width = texture_plan.raw_width();
                unsafe {
                    self.guest_barriers.set(self.guest_barriers.get() + 1);
                    self.device.cmd_pipeline_barrier(
                        self.render,
                        vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                            | vk::PipelineStageFlags::FRAGMENT_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &[barrier(
                            colour_image,
                            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        )
                        .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
                        .dst_access_mask(vk::AccessFlags::SHADER_READ)],
                    );
                    self.device.cmd_fill_buffer(
                        self.render,
                        patch.scratch.buffer,
                        0,
                        u64::from(raw_width) * u64::from(texture_plan.height) * 4,
                        0,
                    );
                    self.guest_barriers.set(self.guest_barriers.get() + 1);
                    self.device.cmd_pipeline_barrier(
                        self.render,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[vk::MemoryBarrier::default()
                            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                            .dst_access_mask(
                                vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
                            )],
                        &[],
                        &[],
                    );
                    for group in &patch.groups {
                        self.record_patch(self.render, &group.draw);
                        self.guest_barriers.set(self.guest_barriers.get() + 1);
                        self.device.cmd_pipeline_barrier(
                            self.render,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::DependencyFlags::empty(),
                            &[vk::MemoryBarrier::default()
                                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                                .dst_access_mask(
                                    vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
                                )],
                            &[],
                            &[],
                        );
                    }
                    if texture
                        .convert
                        .as_ref()
                        .is_some_and(|convert| convert.from_scratch)
                    {
                        // The decode reads the scratch
                        // rows whole where the groups
                        // painted them: one barrier orders
                        // the last patch's writes before
                        // that fragment read and returns
                        // the attachment to its optimal
                        // layout whole, no copy through
                        // the raw image between them.
                        self.guest_barriers.set(self.guest_barriers.get() + 1);
                        self.device.cmd_pipeline_barrier(
                            self.render,
                            vk::PipelineStageFlags::COMPUTE_SHADER
                                | vk::PipelineStageFlags::FRAGMENT_SHADER,
                            vk::PipelineStageFlags::FRAGMENT_SHADER
                                | vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                            vk::DependencyFlags::empty(),
                            &[vk::MemoryBarrier::default()
                                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                                .dst_access_mask(vk::AccessFlags::SHADER_READ)],
                            &[],
                            &[barrier(
                                colour_image,
                                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                            )
                            .src_access_mask(vk::AccessFlags::SHADER_READ)
                            .dst_access_mask(
                                vk::AccessFlags::COLOR_ATTACHMENT_READ
                                    | vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                            )],
                        );
                    } else {
                        self.guest_barriers.set(self.guest_barriers.get() + 1);
                        self.device.cmd_pipeline_barrier(
                            self.render,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::PipelineStageFlags::TRANSFER,
                            vk::DependencyFlags::empty(),
                            &[vk::MemoryBarrier::default()
                                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                                .dst_access_mask(vk::AccessFlags::TRANSFER_READ)],
                            &[],
                            &[],
                        );
                        self.guest_barriers.set(self.guest_barriers.get() + 1);
                        self.device.cmd_pipeline_barrier(
                            self.render,
                            layout_sync(vk::ImageLayout::UNDEFINED).0,
                            vk::PipelineStageFlags::TRANSFER,
                            vk::DependencyFlags::empty(),
                            &[],
                            &[],
                            &[barrier(
                                copy_image,
                                vk::ImageLayout::UNDEFINED,
                                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            )
                            .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)],
                        );
                        self.device.cmd_copy_buffer_to_image(
                            self.render,
                            patch.scratch.buffer,
                            copy_image,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            &[vk::BufferImageCopy::default()
                                .image_subresource(layers)
                                .image_extent(vk::Extent3D {
                                    width: raw_width,
                                    height: texture_plan.height,
                                    depth: 1,
                                })],
                        );
                        self.guest_barriers.set(self.guest_barriers.get() + 1);
                        self.device.cmd_pipeline_barrier(
                            self.render,
                            vk::PipelineStageFlags::TRANSFER,
                            vk::PipelineStageFlags::VERTEX_SHADER
                                | vk::PipelineStageFlags::FRAGMENT_SHADER
                                | vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                            vk::DependencyFlags::empty(),
                            &[],
                            &[],
                            &[
                                barrier(
                                    copy_image,
                                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                                )
                                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                                .dst_access_mask(vk::AccessFlags::SHADER_READ),
                                barrier(
                                    colour_image,
                                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                                )
                                .src_access_mask(vk::AccessFlags::SHADER_READ)
                                .dst_access_mask(
                                    vk::AccessFlags::COLOR_ATTACHMENT_READ
                                        | vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                                ),
                            ],
                        );
                    }
                    }
                if let Some(convert) = &texture.convert {
                    self.record_guest_convert(self.render, convert);
                }
                continue;
            }
            let crop = texture_plan.crops[0];
            let image = texture
                .owned
                .as_ref()
                .expect("live window owns its image")
                .0;
            let copy_image = texture
                .convert
                .as_ref()
                .and_then(|convert| convert.raw_image())
                            .unwrap_or(image);
            unsafe {
                self.guest_barriers.set(self.guest_barriers.get() + 1);
                self.device.cmd_pipeline_barrier(
                    self.render,
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                        | vk::PipelineStageFlags::FRAGMENT_SHADER
                        | vk::PipelineStageFlags::VERTEX_SHADER
                        | vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[
                        barrier(
                            colour_image,
                            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        )
                        .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
                        .dst_access_mask(vk::AccessFlags::TRANSFER_READ),
                        barrier(
                            copy_image,
                            vk::ImageLayout::UNDEFINED,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        )
                        .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE),
                    ],
                );
                self.device.cmd_copy_image(
                    self.render,
                    colour_image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    copy_image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &[vk::ImageCopy::default()
                        .src_subresource(layers)
                        .src_offset(vk::Offset3D {
                            x: crop.src_x as i32,
                            y: crop.src_y as i32,
                            z: 0,
                        })
                        .dst_subresource(layers)
                        .extent(vk::Extent3D {
                            width: crop.width,
                            height: crop.height,
                            depth: 1,
                        })],
                );
                self.guest_barriers.set(self.guest_barriers.get() + 1);
                self.device.cmd_pipeline_barrier(
                    self.render,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::VERTEX_SHADER
                        | vk::PipelineStageFlags::FRAGMENT_SHADER
                        | vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[
                        barrier(
                            copy_image,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        )
                        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                        .dst_access_mask(vk::AccessFlags::SHADER_READ),
                        barrier(
                            colour_image,
                            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                        )
                        .src_access_mask(vk::AccessFlags::TRANSFER_READ)
                        .dst_access_mask(
                            vk::AccessFlags::COLOR_ATTACHMENT_READ
                                | vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                        ),
                    ],
                );
            }
            if let Some(convert) = &texture.convert {
                self.record_guest_convert(self.render, convert);
            }
        }
    }

    /// Record every retained-surface window fill into the
    /// prerender half, before the pass: the host bytes the
    /// fills overwrite already stand in the window blocks,
    /// the sources rest in their retained layouts and
    /// return to them, and the shaders read the filled
    /// blocks through the same descriptors as every packed
    /// window. Overlapping destinations keep plan order
    /// at a barrier between them, so the latest writer
    /// wins only where it covers.
    fn record_window_fills(
        &self,
        plan: &GuestScenePlan,
        objects: &[GuestObjects],
    ) -> Result<bool, RecorderError> {
        // Resolve every fill whole before recording any:
        // a source or block that no longer stands refuses
        // the plan rather than filling half a window.
        let mut fills = Vec::new();
        for (draw, object) in plan.draws.iter().zip(objects) {
            for fill in &draw.window_fills {
                let (image, layout) = self
                    .guest_fill_source(fill.key)
                    .ok_or(RecorderError::Refused(PlanRefusal::GuestShape(format!("record.window_fill_source_gone;key={:?};stage={}", fill.key, fill.stage))))?;
                let buffer = object.window_buffers[fill.stage as usize]
                    .ok_or(RecorderError::Refused(PlanRefusal::GuestShape(format!("record.window_fill_block_gone;stage={};dst={}", fill.stage, fill.dst))))?;
                fills.push((*fill, image, layout, buffer));
            }
        }
        if fills.is_empty() {
            return Ok(false);
        }
        let image_barrier = |image: vk::Image, from: vk::ImageLayout, to: vk::ImageLayout| {
            vk::ImageMemoryBarrier::default()
                .old_layout(from)
                .new_layout(to)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(image)
                .subresource_range(colour_range())
        };
        let buffer_barrier = |buffer: vk::Buffer, src: vk::AccessFlags, dst: vk::AccessFlags| {
            vk::BufferMemoryBarrier::default()
                .buffer(buffer)
                .offset(0)
                .size(vk::WHOLE_SIZE)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .src_access_mask(src)
                .dst_access_mask(dst)
        };
        unsafe {
            // Sources into transfer-source, each once, and
            // the blocks' host writes ordered before the
            // transfer writes that overwrite them.
            let mut sources: Vec<(vk::Image, vk::ImageLayout)> = Vec::new();
            let mut buffers: Vec<vk::Buffer> = Vec::new();
            for &(_, image, layout, buffer) in &fills {
                if !sources.iter().any(|&(held, _)| held == image) {
                    sources.push((image, layout));
                }
                if !buffers.contains(&buffer) {
                    buffers.push(buffer);
                }
            }
            let transitions: Vec<vk::ImageMemoryBarrier> = sources
                .iter()
                .filter(|&&(_, layout)| layout != vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                .map(|&(image, layout)| {
                    image_barrier(image, layout, vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                        .src_access_mask(layout_sync(layout).1)
                        .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
                })
                .collect();
            let host_writes: Vec<vk::BufferMemoryBarrier> = buffers
                .iter()
                .map(|&buffer| {
                    buffer_barrier(
                        buffer,
                        vk::AccessFlags::HOST_WRITE,
                        vk::AccessFlags::TRANSFER_WRITE,
                    )
                })
                .collect();
            self.guest_barriers.set(self.guest_barriers.get() + 1);
            self.device.cmd_pipeline_barrier(
                self.prerender,
                vk::PipelineStageFlags::HOST
                    | vk::PipelineStageFlags::TRANSFER
                    | vk::PipelineStageFlags::VERTEX_SHADER
                    | vk::PipelineStageFlags::FRAGMENT_SHADER
                    | layouts_stages(sources.iter().map(|&(_, layout)| layout)),
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &host_writes,
                &transitions,
            );
            let mut written: Vec<(vk::Buffer, u64, u64)> = Vec::new();
            for &(fill, image, _, buffer) in &fills {
                let guest_bpp = guest_bytes_per_pixel(fill.key.format).unwrap_or(4) as u64;
                let span = (
                    buffer,
                    fill.dst,
                    fill.dst
                        + u64::from(fill.rows - 1) * u64::from(fill.row_pitch_px) * guest_bpp
                        + u64::from(fill.width) * guest_bpp,
                );
                if written
                    .iter()
                    .any(|&(held, start, end)| held == span.0 && start < span.2 && span.1 < end)
                {
                    self.guest_barriers.set(self.guest_barriers.get() + 1);
                    self.device.cmd_pipeline_barrier(
                        self.prerender,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[buffer_barrier(
                            buffer,
                            vk::AccessFlags::TRANSFER_WRITE,
                            vk::AccessFlags::TRANSFER_WRITE,
                        )],
                        &[],
                    );
                    written.clear();
                }
                written.push(span);
                self.device.cmd_copy_image_to_buffer(
                    self.prerender,
                    image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    buffer,
                    &[vk::BufferImageCopy::default()
                        .buffer_offset(fill.dst)
                        .buffer_row_length(fill.row_pitch_px)
                        .buffer_image_height(fill.rows)
                        .image_subresource(vk::ImageSubresourceLayers {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            mip_level: 0,
                            base_array_layer: 0,
                            layer_count: 1,
                        })
                        .image_offset(vk::Offset3D {
                            x: fill.x as i32,
                            y: fill.y as i32,
                            z: 0,
                        })
                        .image_extent(vk::Extent3D {
                            width: fill.width,
                            height: fill.rows,
                            depth: 1,
                        })],
                );
            }
            // The filled blocks ordered before the shader
            // reads, and each source back to the layout it
            // stood in, so no retained layout spelling
            // moves under a later scene.
            let shader_reads: Vec<vk::BufferMemoryBarrier> = buffers
                .iter()
                .map(|&buffer| {
                    buffer_barrier(
                        buffer,
                        vk::AccessFlags::TRANSFER_WRITE,
                        vk::AccessFlags::SHADER_READ,
                    )
                })
                .collect();
            let restores: Vec<vk::ImageMemoryBarrier> = sources
                .iter()
                .filter(|&&(_, layout)| layout != vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                .map(|&(image, layout)| {
                    image_barrier(image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, layout)
                        .src_access_mask(vk::AccessFlags::TRANSFER_READ)
                        .dst_access_mask(layout_sync(layout).1)
                })
                .collect();
            self.guest_barriers.set(self.guest_barriers.get() + 1);
            self.device.cmd_pipeline_barrier(
                self.prerender,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::VERTEX_SHADER
                    | vk::PipelineStageFlags::FRAGMENT_SHADER
                    | layouts_stages(sources.iter().map(|&(_, layout)| layout)),
                vk::DependencyFlags::empty(),
                &[],
                &shader_reads,
                &restores,
            );
        }
        Ok(true)
    }

    /// Record one guest scene into the command pair
    /// and queue it behind the fence, without waiting:
    /// the finish drains the fence and harvests any
    /// readback copy this recording queued.
    fn record_guest(
        &mut self,
        plan: &GuestScenePlan,
        attachments: &GuestAttachments,
        objects: &[GuestObjects],
        seed_patch: Option<&GuestBytePatch>,
    ) -> Result<(), RecorderError> {
        let (width, height) = (plan.width, plan.height);
        let barrier = |image: vk::Image,
                       from: vk::ImageLayout,
                       to: vk::ImageLayout,
                       aspect: vk::ImageAspectFlags| {
            vk::ImageMemoryBarrier::default()
                .old_layout(from)
                .new_layout(to)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(image)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: aspect,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                })
        };
        let colour_barrier = |image: vk::Image, from: vk::ImageLayout, to: vk::ImageLayout| {
            barrier(image, from, to, vk::ImageAspectFlags::COLOR)
        };
        let depth_aspect = plan
            .depth
            .map(|depth| vk::ImageAspectFlags::from_raw(depth.format.aspect_word()))
            .unwrap_or(vk::ImageAspectFlags::DEPTH);
        let depth_regions = |aspect: vk::ImageAspectFlags| {
            let mut regions = vec![
                vk::ImageCopy::default()
                    .src_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::DEPTH,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
                    .dst_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::DEPTH,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
                    .extent(vk::Extent3D {
                        width,
                        height,
                        depth: 1,
                    }),
            ];
            if aspect.contains(vk::ImageAspectFlags::STENCIL) {
                regions.push(
                    vk::ImageCopy::default()
                        .src_subresource(vk::ImageSubresourceLayers {
                            aspect_mask: vk::ImageAspectFlags::STENCIL,
                            mip_level: 0,
                            base_array_layer: 0,
                            layer_count: 1,
                        })
                        .dst_subresource(vk::ImageSubresourceLayers {
                            aspect_mask: vk::ImageAspectFlags::STENCIL,
                            mip_level: 0,
                            base_array_layer: 0,
                            layer_count: 1,
                        })
                        .extent(vk::Extent3D {
                            width,
                            height,
                            depth: 1,
                        }),
                );
            }
            regions
        };
        self.scene.begin()?;
        let recorded = (|| -> Result<(), RecorderError> {
            unsafe {
                self.device
                    .begin_command_buffer(self.prerender, &vk::CommandBufferBeginInfo::default())?;
            }
            // Pending raw grids this pass reads expand
            // before any reader, whole or over the
            // rectangle a small reader names: the
            // expansion their writer deferred stands
            // here, and the grids rest shader-read for
            // the fills, seeds and samples below.
            for draw in &attachments.materialise {
                self.record_aux(self.prerender, draw);
                self.scene.note_prerender_op()?;
            }
            if self.record_window_fills(plan, objects)? {
                self.scene.note_prerender_op()?;
            }
            // Exact retained sources into the shader-read
            // layout, each once whole before any draw
            // samples it; commit records that layout, so a
            // later scene transitions from where it stands.
            // A window source transitions in its copy
            // below and stands shader-read after it, the
            // same layout commit records; this list names
            // the sources already standing there so a
            // window over one transitions from it, not from
            // the layout recording began in.
            let mut shader_read: Vec<vk::Image> = attachments
                .materialised_keys
                .iter()
                .chain(attachments.partial_keys.iter().map(|(key, _)| key))
                .filter_map(|key| self.guest_sample_source(*key).map(|(image, _, _)| image))
                .collect();
            // The overlay seed first whole, before any
            // texture or window reads the picture as the
            // pass found it: the earlier surfaces' crops
            // copy into the retained picture in record
            // order, or their guest bytes paint over its
            // tight rows through the scratch where crops
            // cannot spell the overlay whole, over the
            // transparent-zero base where the grace
            // answers the rest, and the pass then loads
            // the seeded picture - in place single-sample,
            // through the sample seed where multisampled
            // or raw. Sources and the picture stand
            // shader-read after it, the layout the
            // exact-source, window and attachment
            // transitions below read from.
            if let Some(seed_patch) = seed_patch {
                let picture = attachments.picture_image.expect("seed stands colour");
                let (_, _, picture_layout) = self
                    .guest_sample_source(plan.colour_key)
                    .ok_or(RecorderError::Refused(PlanRefusal::GuestShape(format!("record.seed_picture_gone;key={:?}", plan.colour_key))))?;
                let sources = if plan.seed_decode.is_some() {
                    self.record_seed_decode(
                        plan,
                        picture,
                        picture_layout,
                        seed_patch,
                        &shader_read,
                        attachments.seed_direct,
                    )?
                } else {
                    self.record_byte_patch(
                        picture,
                        picture_layout,
                        plan.colour_key.width,
                        plan.colour_key.height,
                        plan.seed_zero || attachments.seed_direct_zero,
                        seed_patch,
                        &shader_read,
                        attachments.seed_direct,
                        plan.raw,
                        false,
                    )?
                };
                shader_read.extend(sources);
                // A direct resolved seed leaves the
                // picture to its resolve whole, standing
                // in no reader layout here; every other
                // seed leaves it shader-read, a direct
                // raw seed resting its grid there.
                if !attachments.seed_direct || plan.raw {
                    shader_read.push(picture);
                }
                self.scene.note_prerender_op()?;
            }
            if !attachments.seed_crop_draws.is_empty() {
                // The crops paint the pass's own samples
                // whole, so their sources stand shader-read
                // for the fragment stage and no copy into
                // the retained picture stands between them.
                let mut sources: Vec<(vk::Image, vk::ImageLayout)> = Vec::new();
                for crop in &plan.seed_crops {
                    let (image, _, layout) = self
                        .guest_sample_source(crop.key)
                        .ok_or(RecorderError::Refused(PlanRefusal::GuestShape(format!("record.seed_crop_source_gone;key={:?}", crop.key))))?;
                    if !shader_read.contains(&image)
                        && !sources.iter().any(|&(held, _)| held == image)
                    {
                        sources.push((image, layout));
                    }
                }
                if !sources.is_empty() {
                    unsafe {
                        let transitions: Vec<vk::ImageMemoryBarrier> = sources
                            .iter()
                            .map(|&(image, layout)| {
                                colour_barrier(
                                    image,
                                    layout,
                                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                                )
                                .src_access_mask(layout_sync(layout).1)
                                .dst_access_mask(vk::AccessFlags::SHADER_READ)
                            })
                            .collect();
                        self.guest_barriers.set(self.guest_barriers.get() + 1);
                        self.device.cmd_pipeline_barrier(
                            self.prerender,
                            layouts_stages(sources.iter().map(|&(_, layout)| layout)),
                            vk::PipelineStageFlags::FRAGMENT_SHADER,
                            vk::DependencyFlags::empty(),
                            &[],
                            &[],
                            &transitions,
                        );
                    }
                    shader_read.extend(sources.iter().map(|&(image, _)| image));
                }
                self.scene.note_prerender_op()?;
            } else if !plan.seed_crops.is_empty() {
                let picture = attachments.picture_image.expect("seed stands colour");
                let (_, _, picture_layout) = self
                    .guest_sample_source(plan.colour_key)
                    .ok_or(RecorderError::Refused(PlanRefusal::GuestShape(format!("record.seed_picture_gone;key={:?}", plan.colour_key))))?;
                let mut sources: Vec<(vk::Image, vk::ImageLayout)> = Vec::new();
                for crop in &plan.seed_crops {
                    let (image, _, layout) = self
                        .guest_sample_source(crop.key)
                        .ok_or(RecorderError::Refused(PlanRefusal::GuestShape(format!("record.seed_crop_source_gone;key={:?}", crop.key))))?;
                    if !sources.iter().any(|&(held, _)| held == image) {
                        sources.push((image, layout));
                    }
                }
                unsafe {
                    let mut transitions: Vec<vk::ImageMemoryBarrier> = sources
                        .iter()
                        .map(|&(image, layout)| {
                            colour_barrier(image, layout, vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                                .src_access_mask(layout_sync(layout).1)
                                .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
                        })
                        .collect();
                    transitions.push(
                        colour_barrier(
                            picture,
                            picture_layout,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        )
                        .src_access_mask(layout_sync(picture_layout).1)
                        .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE),
                    );
                    self.guest_barriers.set(self.guest_barriers.get() + 1);
                    self.device.cmd_pipeline_barrier(
                        self.prerender,
                        layouts_stages(
                            sources
                                .iter()
                                .map(|&(_, layout)| layout)
                                .chain([picture_layout]),
                        ),
                        vk::PipelineStageFlags::TRANSFER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &transitions,
                    );
                    let layers = vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    };
                    if plan.seed_zero {
                        self.device.cmd_clear_color_image(
                            self.prerender,
                            picture,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            &vk::ClearColorValue { float32: [0.0; 4] },
                            &[colour_range()],
                        );
                    }
                    // Overlapping destinations keep plan
                    // order at a barrier between them, so
                    // the latest surface wins only where
                    // it covers, as the window copies
                    // order theirs. The zero base stands
                    // written whole under them.
                    let mut written: Vec<(u32, u32, u32, u32)> = if plan.seed_zero {
                        vec![(0, 0, plan.colour_key.width, plan.colour_key.height)]
                    } else {
                        Vec::new()
                    };
                    for crop in &plan.seed_crops {
                        let (source, _, _) = self
                            .guest_sample_source(crop.key)
                            .ok_or(RecorderError::Refused(PlanRefusal::GuestShape(format!("record.seed_crop_source_gone;key={:?}", crop.key))))?;
                        let rect = (
                            crop.dst_x,
                            crop.dst_y,
                            crop.dst_x + crop.width,
                            crop.dst_y + crop.height,
                        );
                        if written.iter().any(|&(x0, y0, x1, y1)| {
                            rect.0 < x1 && x0 < rect.2 && rect.1 < y1 && y0 < rect.3
                        }) {
                            self.guest_barriers.set(self.guest_barriers.get() + 1);
                            self.device.cmd_pipeline_barrier(
                                self.prerender,
                                vk::PipelineStageFlags::TRANSFER,
                                vk::PipelineStageFlags::TRANSFER,
                                vk::DependencyFlags::empty(),
                                &[],
                                &[],
                                &[colour_barrier(
                                    picture,
                                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                                )
                                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                                .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)],
                            );
                            written.clear();
                        }
                        written.push(rect);
                        self.device.cmd_copy_image(
                            self.prerender,
                            source,
                            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                            picture,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            &[vk::ImageCopy::default()
                                .src_subresource(layers)
                                .src_offset(vk::Offset3D {
                                    x: crop.src_x as i32,
                                    y: crop.src_y as i32,
                                    z: 0,
                                })
                                .dst_subresource(layers)
                                .dst_offset(vk::Offset3D {
                                    x: crop.dst_x as i32,
                                    y: crop.dst_y as i32,
                                    z: 0,
                                })
                                .extent(vk::Extent3D {
                                    width: crop.width,
                                    height: crop.height,
                                    depth: 1,
                                })],
                        );
                    }
                    let mut restores: Vec<vk::ImageMemoryBarrier> = sources
                        .iter()
                        .map(|&(image, _)| {
                            colour_barrier(
                                image,
                                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                            )
                            .src_access_mask(vk::AccessFlags::TRANSFER_READ)
                            .dst_access_mask(vk::AccessFlags::SHADER_READ)
                        })
                        .collect();
                    restores.push(
                        colour_barrier(
                            picture,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        )
                        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                        .dst_access_mask(vk::AccessFlags::SHADER_READ),
                    );
                    self.guest_barriers.set(self.guest_barriers.get() + 1);
                    self.device.cmd_pipeline_barrier(
                        self.prerender,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::VERTEX_SHADER
                            | vk::PipelineStageFlags::FRAGMENT_SHADER
                            | vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &restores,
                    );
                }
                shader_read.extend(sources.iter().map(|&(image, _)| image));
                shader_read.push(picture);
                self.scene.note_prerender_op()?;
            }
            {
                let mut sources: Vec<(vk::Image, vk::ImageLayout)> = Vec::new();
                for draw in &plan.draws {
                    for texture in draw.fragment_textures.iter().chain(&draw.vertex_textures) {
                        if let Some(key) = texture.source.filter(|_| {
                            texture.crops.is_empty() && texture.overlay_bytes.is_empty()
                        }) {
                            let (image, _, layout) = self
                                .guest_sample_source(key)
                                .ok_or(RecorderError::Refused(PlanRefusal::GuestShape(format!("record.exact_source_gone;key={:?};unit={}", key, texture.unit))))?;
                            if !shader_read.contains(&image)
                                && !sources.iter().any(|&(held, _)| held == image)
                            {
                                sources.push((image, layout));
                            }
                        }
                    }
                }
                if !sources.is_empty() {
                    unsafe {
                        let transitions: Vec<vk::ImageMemoryBarrier> = sources
                            .iter()
                            .map(|&(image, layout)| {
                                colour_barrier(
                                    image,
                                    layout,
                                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                                )
                                .src_access_mask(layout_sync(layout).1)
                                .dst_access_mask(vk::AccessFlags::SHADER_READ)
                            })
                            .collect();
                        self.guest_barriers.set(self.guest_barriers.get() + 1);
                        self.device.cmd_pipeline_barrier(
                            self.prerender,
                            layouts_stages(sources.iter().map(|&(_, layout)| layout)),
                            vk::PipelineStageFlags::VERTEX_SHADER
                                | vk::PipelineStageFlags::FRAGMENT_SHADER,
                            vk::DependencyFlags::empty(),
                            &[],
                            &[],
                            &transitions,
                        );
                    }
                    shader_read.extend(sources.iter().map(|&(image, _)| image));
                    self.scene.note_prerender_op()?;
                }
            }
            // Retained planes a conversion already read
            // this pass, standing in the read-only layout
            // it left them in: the depth hand-off below
            // transitions from there, not from the layout
            // recording began in, where this scene also
            // loads or stores the sampled surface.
            let mut converted_depth: Vec<vk::Image> = Vec::new();
            // Retained planes a patch already synced for
            // the compute stage this pass whole.
            let mut patch_synced: Vec<vk::Image> = Vec::new();
            unsafe {
                for (draw, object) in plan.draws.iter().zip(objects) {
                    for (texture_plan, texture) in draw
                        .fragment_textures
                        .iter()
                        .chain(&draw.vertex_textures)
                        .zip(&object.textures)
                    {
                        if texture_plan.self_live {
                            // The window refills live in
                            // the split before its reader;
                            // nothing stands in the
                            // prerender half for it.
                            continue;
                        }
                        // A direct depth bind transitions
                        // its plane to the read-only layout
                        // the descriptor names, once a pass
                        // however many draws sample it, and
                        // no conversion pass stands beside
                        // the barrier.
                        if let Some(sample) = texture_plan.depth.filter(|sample| sample.direct)
                        {
                            let (source, from) = self
                                .guest_depth_image(sample.key, sample.sample_only)
                                .ok_or(RecorderError::Refused(PlanRefusal::GuestShape(format!("record.depth_direct_source_gone;key={:?};sample_only={}", sample.key, sample.sample_only))))?;
                            if !converted_depth.contains(&source) {
                                self.guest_barriers.set(self.guest_barriers.get() + 1);
                                self.device.cmd_pipeline_barrier(
                                    self.prerender,
                                    layout_sync(from).0,
                                    vk::PipelineStageFlags::VERTEX_SHADER
                                        | vk::PipelineStageFlags::FRAGMENT_SHADER,
                                    vk::DependencyFlags::empty(),
                                    &[],
                                    &[],
                                    &[barrier(
                                        source,
                                        from,
                                        vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                                        vk::ImageAspectFlags::from_raw(
                                            super::super::state::DepthFormat::from_word(
                                                sample.key.format_word as u32,
                                            )
                                            .map_or(2, |format| format.aspect_word()),
                                        ),
                                    )
                                    .src_access_mask(layout_sync(from).1)
                                    .dst_access_mask(vk::AccessFlags::SHADER_READ)],
                                );
                                converted_depth.push(source);
                                self.scene.note_prerender_op()?;
                            }
                            continue;
                        }
                        let Some((image, _, _, ref staging)) = texture.owned else {
                            continue;
                        };
                        if let Some(convert) = &texture.depth_convert {
                            // The plane converts whole before
                            // any draw samples it, a snapshot
                            // of the surface as the pass found
                            // it where this scene also loads
                            // and tests against it.
                            let from = if converted_depth.contains(&convert.source) {
                                vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL
                            } else {
                                let sample = texture_plan.depth.expect("plane sample judged");
                                self.guest_depth_image(sample.key, sample.sample_only)
                                    .ok_or(RecorderError::Refused(PlanRefusal::GuestShape(format!("record.depth_convert_source_gone;key={:?};sample_only={}", sample.key, sample.sample_only))))?
                                    .1
                            };
                            // A plane already resting
                            // read-only reads with no
                            // barrier whole: the writer
                            // pass exit dependency already
                            // orders its attachment access
                            // before fragment shader reads.
                            // The conversion pass leaves its
                            // image shader-read for the draw.
                            if !converted_depth.contains(&convert.source)
                                && from != vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL
                            {
                                self.guest_barriers.set(self.guest_barriers.get() + 1);
                                self.device.cmd_pipeline_barrier(
                                    self.prerender,
                                    layout_sync(from).0,
                                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                                    vk::DependencyFlags::empty(),
                                    &[],
                                    &[],
                                    &[barrier(
                                        convert.source,
                                        from,
                                        vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                                        convert.aspect,
                                    )
                                    .src_access_mask(layout_sync(from).1)
                                    .dst_access_mask(vk::AccessFlags::SHADER_READ)],
                                );
                            }
                            self.record_aux(self.prerender, &convert.draw);
                            if !converted_depth.contains(&convert.source) {
                                converted_depth.push(convert.source);
                            }
                            if texture_plan.generate_mips {
                                // The conversion stands
                                // shader-read whole; its
                                // chain generates from it.
                                self.record_mip_generation(
                                    image,
                                    texture_plan.width,
                                    texture_plan.height,
                                    texture_plan.levels,
                                    texture_plan.layers,
                                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                                );
                            }
                            self.scene.note_prerender_op()?;
                            continue;
                        }
                        // A direct conversion reads its
                        // retained surfaces whole in the
                        // shader-read layout, decoding into
                        // the owned image in one pass; the
                        // guest levels below it copy, or
                        // generation blits down, after the
                        // decode as the reconstruction's
                        // chain does.
                        if let Some(direct) = texture_plan.direct_convert.as_deref() {
                            let convert = texture
                                .convert
                                .as_ref()
                                .expect("direct conversion stands");
                            // Every source transitions in
                            // one barrier whole, its stages
                            // the union of the layouts they
                            // stand in, where each source
                            // recorded a barrier of its own.
                            let mut transitions = [vk::ImageMemoryBarrier::default(); 4];
                            let mut transition_count = 0usize;
                            let mut src_stages = vk::PipelineStageFlags::empty();
                            for (source, held) in direct
                                .sources()
                                .zip(convert.sources[..usize::from(convert.source_count)].iter())
                            {
                                let Some(image) = *held else { continue };
                                if shader_read.contains(&image) {
                                    continue;
                                }
                                let plain = self.guest_plain_source(source.key);
                                let from = plain
                                    .map(|(_, _, layout)| layout)
                                    .unwrap_or(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
                                // A source already resting
                                // shader-read needs no
                                // same-layout barrier: the
                                // writer exit dependency
                                // orders it before fragment
                                // reads whole.
                                if plain.is_some()
                                    && from == vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
                                {
                                    shader_read.push(image);
                                    continue;
                                }
                                src_stages |= layout_sync(from).0;
                                transitions[transition_count] = colour_barrier(
                                    image,
                                    from,
                                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                                )
                                .src_access_mask(layout_sync(from).1)
                                .dst_access_mask(vk::AccessFlags::SHADER_READ);
                                transition_count += 1;
                                shader_read.push(image);
                            }
                            if transition_count > 0 {
                                self.guest_barriers.set(self.guest_barriers.get() + 1);
                                self.device.cmd_pipeline_barrier(
                                    self.prerender,
                                    src_stages,
                                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                                    vk::DependencyFlags::empty(),
                                    &[],
                                    &[],
                                    &transitions[..transition_count],
                                );
                            }
                            self.record_guest_convert(self.prerender, convert);
                            self.scene.note_prerender_op()?;
                            if !texture_plan.upload_copies.is_empty()
                                && let Some(staging) = staging
                            {
                                self.record_guest_levels(
                                    image,
                                    staging.buffer,
                                    &texture_plan.upload_copies,
                                );
                                self.scene.note_prerender_op()?;
                            }
                            if texture_plan.generate_mips {
                                self.record_mip_generation(
                                    image,
                                    texture_plan.width,
                                    texture_plan.height,
                                    texture_plan.levels,
                                    texture_plan.layers,
                                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                                );
                                self.scene.note_prerender_op()?;
                            }
                            continue;
                        }
                        // The reconstruction lands in the
                        // raw image where a packed spelling
                        // converts it, and in the owned
                        // image itself otherwise.
                        let copy_image = texture
                            .convert
                            .as_ref()
                            .and_then(|convert| convert.raw_image())
                            .unwrap_or(image);
                        if !texture.crops.is_empty()
                            || texture.overlay_patch.is_some()
                            || texture.patch.is_some()
                        {
                            // The window copies its overlay
                            // rectangles out of their retained
                            // sources whole, in record order,
                            // before any draw samples it, over
                            // the transparent-zero base where
                            // the grace spells one - or paints
                            // the overlay in guest bytes over
                            // that base where crops cannot
                            // spell it whole - and each
                            // source returns to the
                            // shader-read layout commit records
                            // for it. Overlapping destinations
                            // keep plan order at a barrier
                            // between them, so the latest
                            // surface wins only where it covers.
                            // A byte overlay standing alone
                            // paints its rows in the scratch
                            // whole and lands them from
                            // there - copied back routed, or
                            // decoded direct where a
                            // conversion stands - so the
                            // picture image transitions and
                            // clears nowhere beside it. Crops
                            // and a plane patch still land
                            // in it first, as before.
                            let picture_stands = texture.overlay_patch.is_none()
                                || texture.patch.is_some()
                                || !texture.crops.is_empty();
                            let mut sources: Vec<vk::Image> = Vec::new();
                            for &(source, _) in &texture.crops {
                                if !sources.contains(&source) {
                                    sources.push(source);
                                }
                            }
                            let mut transitions: Vec<vk::ImageMemoryBarrier> = Vec::new();
                            for &(source, crop) in &texture.crops {
                                if transitions.iter().any(|barrier| barrier.image == source) {
                                    continue;
                                }
                                let from = if shader_read.contains(&source) {
                                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
                                } else {
                                    self.guest_sample_source(crop.key)
                                        .ok_or(RecorderError::Refused(PlanRefusal::GuestShape(format!("record.crop_source_gone;key={:?}", crop.key))))?
                                        .2
                                };
                                transitions.push(
                                    colour_barrier(
                                        source,
                                        from,
                                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                                    )
                                    .src_access_mask(layout_sync(from).1)
                                    .dst_access_mask(vk::AccessFlags::TRANSFER_READ),
                                );
                            }
                            if picture_stands {
                                transitions.push(
                                    colour_barrier(
                                        copy_image,
                                        vk::ImageLayout::UNDEFINED,
                                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                                    )
                                    .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE),
                                );
                            }
                            if !transitions.is_empty() {
                                self.guest_barriers.set(self.guest_barriers.get() + 1);
                                self.device.cmd_pipeline_barrier(
                                    self.prerender,
                                    layout_sync(vk::ImageLayout::UNDEFINED).0,
                                    vk::PipelineStageFlags::TRANSFER,
                                    vk::DependencyFlags::empty(),
                                    &[],
                                    &[],
                                    &transitions,
                                );
                            }
                            let layers = vk::ImageSubresourceLayers {
                                aspect_mask: vk::ImageAspectFlags::COLOR,
                                mip_level: 0,
                                base_array_layer: 0,
                                layer_count: 1,
                            };
                            // The zero base lands first,
                            // whole; the crops overwrite it
                            // where they stand, at the same
                            // overlapping-destination barrier
                            // that orders them among
                            // themselves.
                            if texture_plan.zero_base && picture_stands {
                                self.device.cmd_clear_color_image(
                                    self.prerender,
                                    copy_image,
                                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                                    &vk::ClearColorValue { float32: [0.0; 4] },
                                    &[colour_range()],
                                );
                            }
                            let mut written: Vec<(u32, u32, u32, u32)> = if texture_plan.zero_base {
                                vec![(0, 0, texture_plan.raw_width(), texture_plan.height)]
                            } else {
                                Vec::new()
                            };
                            for &(source, crop) in &texture.crops {
                                let rect = (
                                    crop.dst_x,
                                    crop.dst_y,
                                    crop.dst_x + crop.width,
                                    crop.dst_y + crop.height,
                                );
                                if written.iter().any(|&(x0, y0, x1, y1)| {
                                    rect.0 < x1 && x0 < rect.2 && rect.1 < y1 && y0 < rect.3
                                }) {
                                    self.guest_barriers.set(self.guest_barriers.get() + 1);
                                    self.device.cmd_pipeline_barrier(
                                        self.prerender,
                                        vk::PipelineStageFlags::TRANSFER,
                                        vk::PipelineStageFlags::TRANSFER,
                                        vk::DependencyFlags::empty(),
                                        &[],
                                        &[],
                                        &[colour_barrier(
                                            copy_image,
                                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                                        )
                                        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                                        .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)],
                                    );
                                    written.clear();
                                }
                                written.push(rect);
                                self.device.cmd_copy_image(
                                    self.prerender,
                                    source,
                                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                                    copy_image,
                                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                                    &[vk::ImageCopy::default()
                                        .src_subresource(layers)
                                        .src_offset(vk::Offset3D {
                                            x: crop.src_x as i32,
                                            y: crop.src_y as i32,
                                            z: 0,
                                        })
                                        .dst_subresource(layers)
                                        .dst_offset(vk::Offset3D {
                                            x: crop.dst_x as i32,
                                            y: crop.dst_y as i32,
                                            z: 0,
                                        })
                                        .extent(vk::Extent3D {
                                            width: crop.width,
                                            height: crop.height,
                                            depth: 1,
                                        })],
                                );
                            }
                            let mut restores: Vec<vk::ImageMemoryBarrier> = Vec::new();
                            if picture_stands {
                                restores.push(
                                    colour_barrier(
                                        copy_image,
                                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                                    )
                                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                                    .dst_access_mask(vk::AccessFlags::SHADER_READ),
                                );
                            }
                            for &source in &sources {
                                restores.push(
                                    colour_barrier(
                                        source,
                                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                                    )
                                    .src_access_mask(vk::AccessFlags::TRANSFER_READ)
                                    .dst_access_mask(vk::AccessFlags::SHADER_READ),
                                );
                                if !shader_read.contains(&source) {
                                    shader_read.push(source);
                                }
                            }
                            if !restores.is_empty() {
                                self.guest_barriers.set(self.guest_barriers.get() + 1);
                                self.device.cmd_pipeline_barrier(
                                    self.prerender,
                                    vk::PipelineStageFlags::TRANSFER,
                                    vk::PipelineStageFlags::VERTEX_SHADER
                                        | vk::PipelineStageFlags::FRAGMENT_SHADER,
                                    vk::DependencyFlags::empty(),
                                    &[],
                                    &[],
                                    &restores,
                                );
                            }
                            self.scene.note_prerender_op()?;
                            if let Some(patch) = &texture.overlay_patch {
                                let sources = self.record_byte_patch(
                                    copy_image,
                                    if picture_stands {
                                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
                                    } else {
                                        vk::ImageLayout::UNDEFINED
                                    },
                                    texture_plan.raw_width(),
                                    texture_plan.height,
                                    // The base under the
                                    // segments stands zero
                                    // whole: the overlay and
                                    // its neighbours cover the
                                    // tight rows, and the
                                    // grace answers the rest,
                                    // so the scratch fills
                                    // zero direct instead of
                                    // the picture clearing and
                                    // copying out for bytes
                                    // nobody reads.
                                    true,
                                    patch,
                                    &shader_read,
                                    false,
                                    false,
                                    texture.convert.as_ref().is_some_and(|convert| {
                                        convert.from_scratch && texture.patch.is_none()
                                    }),
                                )?;
                                for source in sources {
                                    if !shader_read.contains(&source) {
                                        shader_read.push(source);
                                    }
                                }
                                self.scene.note_prerender_op()?;
                            }
                            if let Some(patch) = &texture.patch {
                                self.record_guest_patch(
                                    copy_image,
                                    patch,
                                    texture_plan.raw_width(),
                                    texture_plan.height,
                                    &mut converted_depth,
                                    &mut patch_synced,
                                    texture
                                        .convert
                                        .as_ref()
                                        .is_some_and(|convert| convert.from_scratch),
                                )?;
                                self.scene.note_prerender_op()?;
                            }
                            if let Some(convert) = &texture.convert {
                                self.record_guest_convert(self.prerender, convert);
                                self.scene.note_prerender_op()?;
                            }
                            if !texture_plan.upload_copies.is_empty()
                                && let Some(staging) = staging
                            {
                                self.record_guest_levels(
                                    image,
                                    staging.buffer,
                                    &texture_plan.upload_copies,
                                );
                                self.scene.note_prerender_op()?;
                            }
                            if texture_plan.generate_mips {
                                // The reconstruction stands
                                // shader-read whole; its
                                // chain generates from it.
                                self.record_mip_generation(
                                    image,
                                    texture_plan.width,
                                    texture_plan.height,
                                    texture_plan.levels,
                                    texture_plan.layers,
                                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                                );
                                self.scene.note_prerender_op()?;
                            }
                            continue;
                        }
                        if staging.is_none() && !texture_plan.zero_base {
                            continue;
                        }
                        let staging = staging.as_ref().map(|staging| staging.buffer);
                        // An upload's copies name every
                        // level staging carries; a zero
                        // base or a conversion's raw rows
                        // stand as the one level-0 copy.
                        // Generation leaves the levels below
                        // undefined for its own transitions.
                        // A conversion's raw rows stand at
                        // level 0 alone: the chain below
                        // the decoded image copies or
                        // generates after the decode, never
                        // into the raw image.
                        let staged_levels =
                            if texture_plan.generate_mips || texture.convert.is_some() {
                                1
                            } else {
                                texture_plan.levels
                            };
                        let range = vk::ImageSubresourceRange {
                            level_count: staged_levels.max(1),
                            layer_count: texture_plan.layers.max(1),
                            ..colour_range()
                        };
                        let level_barrier = |from: vk::ImageLayout, to: vk::ImageLayout| {
                            vk::ImageMemoryBarrier::default()
                                .old_layout(from)
                                .new_layout(to)
                                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                .image(copy_image)
                                .subresource_range(range)
                        };
                        self.guest_barriers.set(self.guest_barriers.get() + 1);
                        self.device.cmd_pipeline_barrier(
                            self.prerender,
                            vk::PipelineStageFlags::TOP_OF_PIPE,
                            vk::PipelineStageFlags::TRANSFER,
                            vk::DependencyFlags::empty(),
                            &[],
                            &[],
                            &[level_barrier(
                                vk::ImageLayout::UNDEFINED,
                                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            )
                            .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)],
                        );
                        let copies: Vec<vk::BufferImageCopy> =
                            if texture_plan.zero_base {
                                Vec::new()
                            } else if texture.convert.is_some() || texture_plan.upload_copies.is_empty() {
                                vec![
                                    vk::BufferImageCopy::default()
                                        .image_subresource(vk::ImageSubresourceLayers {
                                            aspect_mask: vk::ImageAspectFlags::COLOR,
                                            mip_level: 0,
                                            base_array_layer: 0,
                                            layer_count: 1,
                                        })
                                        .image_extent(vk::Extent3D {
                                            width: texture_plan.raw_width(),
                                            height: texture_plan.height,
                                            depth: 1,
                                        }),
                                ]
                            } else {
                                let mut copies: Vec<vk::BufferImageCopy> = Vec::new();
                                copies.extend(texture_plan.upload_copies.iter().map(|copy| {
                                    vk::BufferImageCopy::default()
                                        .buffer_offset(copy.offset)
                                        .image_subresource(vk::ImageSubresourceLayers {
                                            aspect_mask: vk::ImageAspectFlags::COLOR,
                                            mip_level: copy.level,
                                            base_array_layer: copy.layer,
                                            layer_count: 1,
                                        })
                                        .image_extent(vk::Extent3D {
                                            width: copy.width,
                                            height: copy.height,
                                            depth: 1,
                                        })
                                }));
                                copies
                            };
                        if texture_plan.zero_base {
                            self.device.cmd_clear_color_image(
                                self.prerender,
                                copy_image,
                                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                                &vk::ClearColorValue { float32: [0.0; 4] },
                                &[colour_range()],
                            );
                        }
                        if let Some(staging) = staging
                            && !copies.is_empty()
                        {
                            self.device.cmd_copy_buffer_to_image(
                                self.prerender,
                                staging,
                                copy_image,
                                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                                &copies,
                            );
                        }
                        if texture_plan.zero_base
                            && texture.convert.is_none()
                            && !texture_plan.upload_copies.is_empty()
                            && let Some(staging) = staging
                        {
                            self.record_guest_levels(
                                copy_image,
                                staging,
                                &texture_plan.upload_copies,
                            );
                        }
                        if texture_plan.generate_mips && texture.convert.is_none() {
                            self.record_mip_generation(
                                copy_image,
                                texture_plan.width,
                                texture_plan.height,
                                texture_plan.levels,
                                texture_plan.layers,
                                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            );
                        } else {
                            self.guest_barriers.set(self.guest_barriers.get() + 1);
                            self.device.cmd_pipeline_barrier(
                                self.prerender,
                                vk::PipelineStageFlags::TRANSFER,
                                vk::PipelineStageFlags::VERTEX_SHADER
                                    | vk::PipelineStageFlags::FRAGMENT_SHADER,
                                vk::DependencyFlags::empty(),
                                &[],
                                &[],
                                &[level_barrier(
                                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                                )
                                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                                .dst_access_mask(vk::AccessFlags::SHADER_READ)],
                            );
                        }
                        self.scene.note_prerender_op()?;
                        if let Some(convert) = &texture.convert {
                            self.record_guest_convert(self.prerender, convert);
                            self.scene.note_prerender_op()?;
                            if !texture_plan.upload_copies.is_empty()
                                && let Some(staging) = staging
                            {
                                self.record_guest_levels(
                                    image,
                                    staging,
                                    &texture_plan.upload_copies,
                                );
                                self.scene.note_prerender_op()?;
                            }
                            if texture_plan.generate_mips {
                                self.record_mip_generation(
                                    image,
                                    texture_plan.width,
                                    texture_plan.height,
                                    texture_plan.levels,
                                    texture_plan.layers,
                                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                                );
                                self.scene.note_prerender_op()?;
                            }
                        }
                    }
                }
                // The seed: the retained picture stands
                // shader-read for the main pass's first
                // draw, which samples it into every
                // attachment sample in tile memory; the
                // attachment itself starts undefined
                // behind that draw, ordered after any
                // prerender read of it.
                if let (Some(_seed), Some((source, layout))) =
                    (&attachments.seed, attachments.seed_source)
                {
                    // Where the overlay seed copied into
                    // the picture, it stands shader-read
                    // already, whatever layout recording
                    // began in.
                    let layout = if plan.seed_crops.is_empty() && plan.seed_bytes.is_empty() {
                        layout
                    } else {
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
                    };
                    // The overlay seed left the picture
                    // shader-read, synced for the fragment
                    // stage whole, so it seeds with no
                    // barrier; a picture resting
                    // shader-read behind an earlier pass
                    // still transitions, ordering that
                    // pass's access before the seed read.
                    if plan.seed_crops.is_empty()
                        && plan.seed_bytes.is_empty()
                        && !shader_read.contains(&source)
                    {
                        self.guest_barriers.set(self.guest_barriers.get() + 1);
                        self.device.cmd_pipeline_barrier(
                            self.prerender,
                            layout_sync(layout).0,
                            vk::PipelineStageFlags::FRAGMENT_SHADER,
                            vk::DependencyFlags::empty(),
                            &[],
                            &[],
                            &[colour_barrier(
                                source,
                                layout,
                                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                            )
                            .src_access_mask(layout_sync(layout).1)
                            .dst_access_mask(vk::AccessFlags::SHADER_READ)],
                        );
                    }
                    // The seeded attachment starts undefined
                    // behind the pass entry dependency whole;
                    // no barrier transitions it here.
                    self.scene.note_prerender_op()?;
                } else if let Some(colour_image) = attachments.colour_image
                    && attachments.layouts.colour_initial
                        == vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
                {
                    // The one load the pass cannot spell:
                    // the picture rests outside its reader
                    // layout, so it transitions here whole.
                    // Every other attachment starts behind
                    // the pass entry dependency, undefined
                    // or resting shader-read. Where a self
                    // window or an earlier answer copied
                    // out of this attachment in the
                    // prerender half, it stands shader-read
                    // there instead.
                    let from = if shader_read.contains(&colour_image) {
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
                    } else if plan.load_colour {
                        attachments.colour_layout
                    } else {
                        vk::ImageLayout::UNDEFINED
                    };
                    self.guest_barriers.set(self.guest_barriers.get() + 1);
                    self.device.cmd_pipeline_barrier(
                        self.prerender,
                        layout_sync(from).0,
                        vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &[colour_barrier(
                            colour_image,
                            from,
                            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                        )
                        .src_access_mask(layout_sync(from).1)
                        .dst_access_mask(
                            vk::AccessFlags::COLOR_ATTACHMENT_READ
                                | vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                        )],
                    );
                }
                // The resolve attachment starts undefined
                // behind the pass entry dependency whole.
                // The depth hand-off in: a copy where load
                // stands apart from the attachment, a layout
                // transition where the retained surface is
                // the attachment, undefined where it clears.
                if let (Some(_depth), Some(image)) = (&plan.depth, attachments.depth_image) {
                    if let Some((source, layout)) = attachments.depth_load_source {
                        let layout = if converted_depth.contains(&source) {
                            vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL
                        } else {
                            layout
                        };
                        self.guest_barriers.set(self.guest_barriers.get() + 1);
                        self.device.cmd_pipeline_barrier(
                            self.prerender,
                            layout_sync(vk::ImageLayout::UNDEFINED).0,
                            vk::PipelineStageFlags::TRANSFER,
                            vk::DependencyFlags::empty(),
                            &[],
                            &[],
                            &[
                                barrier(
                                    source,
                                    layout,
                                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                                    depth_aspect,
                                )
                                .src_access_mask(layout_sync(layout).1)
                                .dst_access_mask(vk::AccessFlags::TRANSFER_READ),
                                barrier(
                                    image,
                                    vk::ImageLayout::UNDEFINED,
                                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                                    depth_aspect,
                                )
                                .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE),
                            ],
                        );
                        self.device.cmd_copy_image(
                            self.prerender,
                            source,
                            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                            image,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            &depth_regions(depth_aspect),
                        );
                        // The copied depth lands in the
                        // transfer layout the pass starts
                        // from whole; its entry dependency
                        // orders the copy before the tests.
                    } else if attachments.layouts.depth_initial
                        == vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
                    {
                        // The one depth load the pass cannot
                        // spell, resting outside its reader
                        // layout; every other depth
                        // attachment starts behind the entry
                        // dependency whole.
                        let from = if converted_depth.contains(&image) {
                            vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL
                        } else if plan.depth.is_some_and(|depth| depth.load_served) {
                            attachments.depth_layout
                        } else {
                            vk::ImageLayout::UNDEFINED
                        };
                        self.guest_barriers.set(self.guest_barriers.get() + 1);
                        self.device.cmd_pipeline_barrier(
                            self.prerender,
                            layout_sync(from).0,
                            vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                                | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
                            vk::DependencyFlags::empty(),
                            &[],
                            &[],
                            &[barrier(
                                image,
                                from,
                                vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                                depth_aspect,
                            )
                            .src_access_mask(layout_sync(from).1)
                            .dst_access_mask(
                                vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                                    | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
                            )],
                        );
                    }
                }
                self.device.end_command_buffer(self.prerender)?;
            }
            self.scene.note_prerender_op()?;
            self.scene.finish_prerender()?;
            unsafe {
                self.device
                    .begin_command_buffer(self.render, &vk::CommandBufferBeginInfo::default())?;
            }
            let mut clears: Vec<vk::ClearValue> = Vec::new();
            if !plan.depth_only {
                clears.push(vk::ClearValue {
                    color: if attachments.seed_base_clear {
                        // The seed crop base is the
                        // transparent zero whole, never
                        // the guest clear.
                        vk::ClearColorValue { float32: [0.0; 4] }
                    } else {
                        match plan.colour_kind {
                            super::super::state::ColourKind::Raw64 => {
                                vk::ClearColorValue { uint32: [0; 4] }
                            }
                            super::super::state::ColourKind::Srgb8 => vk::ClearColorValue {
                                float32: [
                                    srgb_decode(plan.clear[0]),
                                    srgb_decode(plan.clear[1]),
                                    srgb_decode(plan.clear[2]),
                                    plan.clear[3],
                                ],
                            },
                            super::super::state::ColourKind::Float16 if plan.alpha_fix => {
                                vk::ClearColorValue {
                                    float32: [
                                        plan.clear[0],
                                        plan.clear[1],
                                        plan.clear[2],
                                        1.0,
                                    ],
                                }
                            }
                            _ => vk::ClearColorValue {
                                float32: plan.clear,
                            },
                        }
                    },
                });
            }
            if let Some(depth) = &plan.depth {
                clears.push(vk::ClearValue {
                    depth_stencil: vk::ClearDepthStencilValue {
                        depth: depth.clear_depth,
                        stencil: depth.clear_stencil,
                    },
                });
            }
            if !plan.depth_only && plan.samples > 1 && !plan.raw {
                // The resolve overwrites every texel;
                // its clear value is never read.
                clears.push(vk::ClearValue {
                    color: vk::ClearColorValue { float32: [0.0; 4] },
                });
            }
            self.begin_guest_segment(
                attachments.pass,
                attachments.framebuffer,
                width,
                height,
                &clears,
            )?;
            if let Some(seed) = &attachments.seed {
                self.record_seed_in_pass(self.render, seed);
            }
            for crop in &attachments.seed_crop_draws {
                self.record_seed_in_pass(self.render, crop);
            }
            if let Some(direct) = seed_patch.and_then(|patch| patch.direct.as_ref()) {
                self.record_seed_in_pass(self.render, direct);
            }
            let mut copy_layout = vk::ImageLayout::UNDEFINED;
            // The state the last draw left bound in this
            // segment, whole: viewport and scissor bits,
            // stencil references, pipeline and layout,
            // the four descriptor sets, and the vertex
            // and index placements. A draw whose state
            // already stands skips the bind; consecutive
            // guest draws share most of it, and rebinding
            // all of it a draw was pure record and driver
            // work. A segment split resets it: the seed
            // recorded in the new segment binds its own.
            let mut bound: Option<(
                [u32; 4],
                [i32; 4],
                Option<(u32, u32)>,
                u64,
                u64,
                [u64; 4],
                (u64, u64),
                (u64, u64, i32),
                ([u32; 5], usize),
            )> = None;
            for (draw, object) in plan.draws.iter().zip(objects) {
                let dest_copy = draw.needs_dest && !plan.dest_input;
                let live = draw
                    .fragment_textures
                    .iter()
                    .chain(&draw.vertex_textures)
                    .any(|texture| texture.self_live);
                if dest_copy || live {
                    self.note_aux(super::guest_surface_aux::AuxCount::Split);
                    // The segment split: end the segment,
                    // copy what this reader reads - the
                    // destination whole, each live self
                    // window's rectangle - and resume
                    // loading colour and depth, so the
                    // reader reads the copies while writing
                    // the attachment they came from. A
                    // reader first in the scene copies the
                    // clear or loaded picture the empty
                    // first segment left.
                    unsafe {
                        self.device.cmd_end_render_pass(self.render);
                    }
                    self.scene.end_pass()?;
                    if dest_copy {
                        self.copy_destination(plan, attachments, copy_layout);
                        copy_layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
                    }
                    if live {
                        self.refill_self_windows(attachments, draw, object);
                    }
                    self.begin_guest_segment(
                        attachments
                            .continuation_pass
                            .expect("split reader stands a continuation pass"),
                        attachments.framebuffer,
                        width,
                        height,
                        &clears,
                    )?;
                    bound = None;
                }
                if let Some(barrier) = reader_barrier(draw.needs_dest, plan.dest_input) {
                    // The colour earlier draws wrote, in
                    // tile memory, ordered before this
                    // fragment read under the pass's
                    // self-dependency: no split, no copy.
                    let memory = vk::MemoryBarrier::default()
                        .src_access_mask(judged_accesses(barrier.src_accesses))
                        .dst_access_mask(judged_accesses(barrier.dst_accesses));
                    unsafe {
                        self.guest_barriers.set(self.guest_barriers.get() + 1);
                        self.device.cmd_pipeline_barrier(
                            self.render,
                            judged_stages(barrier.src_stages),
                            judged_stages(barrier.dst_stages),
                            if barrier.by_region {
                                vk::DependencyFlags::BY_REGION
                            } else {
                                vk::DependencyFlags::empty()
                            },
                            &[memory],
                            &[],
                            &[],
                        );
                    }
                }
                let entry = &self.guest_pipelines[object.pipeline];
                let geometry = object.geometry;
                let geometry_offset = object.geometry_offset;
                use ash::vk::Handle as _;
                let index_type = match draw.index_width {
                    IndexWidth::U16 => vk::IndexType::UINT16,
                    IndexWidth::U32 => vk::IndexType::UINT32,
                };
                let state = (
                    draw.viewport.map(f32::to_bits),
                    draw.scissor,
                    plan.depth
                        .is_some()
                        .then_some(draw.state.stencil.references),
                    entry.pipeline.as_raw(),
                    entry.layout.as_raw(),
                    object.sets.map(|set| set.as_raw()),
                    (geometry.as_raw(), geometry_offset),
                    (
                        geometry.as_raw(),
                        geometry_offset + draw.vertex_bytes as u64,
                        index_type.as_raw(),
                    ),
                    (object.offsets, object.offset_count),
                );
                let last = bound.replace(state);
                let mut skips = 0u64;
                unsafe {
                    if last.as_ref().map(|last| last.0) == Some(state.0) {
                        skips += 1;
                    } else {
                        self.device.cmd_set_viewport(
                            self.render,
                            0,
                            &[vk::Viewport {
                                x: draw.viewport[0],
                                y: draw.viewport[1],
                                width: draw.viewport[2],
                                height: draw.viewport[3],
                                min_depth: 0.0,
                                max_depth: 1.0,
                            }],
                        );
                    }
                    if last.as_ref().map(|last| last.1) == Some(state.1) {
                        skips += 1;
                    } else {
                        self.device.cmd_set_scissor(
                            self.render,
                            0,
                            &[vk::Rect2D {
                                offset: vk::Offset2D {
                                    x: draw.scissor[0],
                                    y: draw.scissor[1],
                                },
                                extent: vk::Extent2D {
                                    width: draw.scissor[2] as u32,
                                    height: draw.scissor[3] as u32,
                                },
                            }],
                        );
                    }
                    if let Some(references) = state.2 {
                        if last.as_ref().and_then(|last| last.2) == Some(references) {
                            skips += 1;
                        } else {
                            self.device.cmd_set_stencil_reference(
                                self.render,
                                vk::StencilFaceFlags::FRONT,
                                references.0,
                            );
                            self.device.cmd_set_stencil_reference(
                                self.render,
                                vk::StencilFaceFlags::BACK,
                                references.1,
                            );
                        }
                    }
                    if last.as_ref().map(|last| last.3) == Some(state.3) {
                        skips += 1;
                    } else {
                        self.device.cmd_bind_pipeline(
                            self.render,
                            vk::PipelineBindPoint::GRAPHICS,
                            entry.pipeline,
                        );
                    }
                    // Descriptor sets bind against the
                    // layout: a pipeline change under one
                    // layout keeps them, a layout change
                    // disturbs them even where the set
                    // handles stand the same, and shared
                    // sets at another draw's dynamic
                    // offsets name that draw's banks, so
                    // the bind stands wherever the
                    // offsets move.
                    if last.as_ref().is_some_and(|last| {
                        last.4 == state.4 && last.5 == state.5 && last.8 == state.8
                    }) {
                        skips += 1;
                    } else {
                        self.device.cmd_bind_descriptor_sets(
                            self.render,
                            vk::PipelineBindPoint::GRAPHICS,
                            entry.layout,
                            0,
                            &object.sets,
                            &object.offsets[..object.offset_count],
                        );
                    }
                    if last.as_ref().map(|last| last.6) == Some(state.6) {
                        skips += 1;
                    } else {
                        self.device.cmd_bind_vertex_buffers(
                            self.render,
                            0,
                            &[geometry],
                            &[geometry_offset],
                        );
                    }
                    if last.as_ref().map(|last| last.7) == Some(state.7) {
                        skips += 1;
                    } else {
                        self.device.cmd_bind_index_buffer(
                            self.render,
                            geometry,
                            geometry_offset + draw.vertex_bytes as u64,
                            index_type,
                        );
                    }
                    self.device
                        .cmd_draw_indexed(self.render, draw.index_count, 1, 0, 0, 0);
                }
                if skips > 0 {
                    self.guest_bind_skips
                        .set(self.guest_bind_skips.get() + skips);
                }
                self.scene.note_draw()?;
            }
            unsafe {
                self.device.cmd_end_render_pass(self.render);
            }
            self.scene.end_pass()?;
            unsafe {
                // The expansion: each stored grid texel
                // loads its own sample whole.
                if let Some(expand) = &attachments.expand {
                    // The grid leaves the pass shader-read
                    // whole, the layout the expansion
                    // samples; a split scene's attachment
                    // layout transitions here instead.
                    if attachments.layouts.colour_final == vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
                    {
                        self.guest_barriers.set(self.guest_barriers.get() + 1);
                        self.device.cmd_pipeline_barrier(
                            self.render,
                            vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                            vk::PipelineStageFlags::FRAGMENT_SHADER,
                            vk::DependencyFlags::empty(),
                            &[],
                            &[],
                            &[colour_barrier(
                                attachments.colour_image.expect("expansion stands colour"),
                                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                            )
                            .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
                            .dst_access_mask(vk::AccessFlags::SHADER_READ)],
                        );
                    }
                    self.record_aux(self.render, expand);
                }
                // The named raw bytes resolve whole: the
                // stored grid averages into the guest
                // extent in the kind's own spelling, and
                // the copy below reads that picture, never
                // the grid, which rests shader-read
                // beside it whole.
                if let Some(resolve) = &attachments.resolve_readback {
                    // The scaled attachment and a raw
                    // pending attachment stand apart from
                    // the picture and transition to
                    // shader-read whole where a split left
                    // them in the attachment layout; the
                    // diagnostic grid stands in the
                    // picture already shader-read behind
                    // its expansion, so that resolve reads
                    // it with no barrier between the passes.
                    if (plan.scale > 1 || (plan.raw && attachments.expand.is_none()))
                        && attachments.layouts.colour_final
                            == vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
                    {
                        let source = attachments.colour_image.expect("resolve colour");
                        self.guest_barriers.set(self.guest_barriers.get() + 1);
                        self.device.cmd_pipeline_barrier(
                            self.render,
                            vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                            vk::PipelineStageFlags::FRAGMENT_SHADER,
                            vk::DependencyFlags::empty(),
                            &[],
                            &[],
                            &[colour_barrier(
                                source,
                                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                            )
                            .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
                            .dst_access_mask(vk::AccessFlags::SHADER_READ)],
                        );
                    }
                    self.record_aux(self.render, resolve);
                }
                // A deferred raw picture rests
                // shader-read whole: where a split left
                // its pending attachment in the
                // attachment layout and no resolve read
                // it there, it transitions here, and its
                // stale grid stands untouched beside it.
                if plan.raw
                    && attachments.expand.is_none()
                    && attachments.resolve_readback.is_none()
                    && attachments.layouts.colour_final == vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
                    && let Some(colour_image) = attachments.colour_image
                {
                    self.guest_barriers.set(self.guest_barriers.get() + 1);
                    self.device.cmd_pipeline_barrier(
                        self.render,
                        vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                        vk::PipelineStageFlags::VERTEX_SHADER
                            | vk::PipelineStageFlags::FRAGMENT_SHADER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &[colour_barrier(
                            colour_image,
                            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        )
                        .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
                        .dst_access_mask(vk::AccessFlags::SHADER_READ)],
                    );
                }
                // The named depth planes copy out whole
                // in this submission, harvesting at the
                // finish; where the hand-off copy follows
                // the attachment stands in the layout
                // that copy reads, with no return to the
                // attachment layout between them.
                let handoff = match (attachments.depth_image, attachments.depth_store_image) {
                    (Some(image), Some(store)) => {
                        let store_layout = if converted_depth.contains(&store) {
                            vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL
                        } else {
                            attachments.depth_store_layout
                        };
                        Some((image, store, store_layout))
                    }
                    _ => None,
                };
                let store_transitioned = self.record_depth_readback(
                    self.render,
                    plan,
                    attachments,
                    handoff.map(|(_, store, store_layout)| {
                        (
                            store,
                            store_layout,
                            layout_sync(store_layout).0,
                            layout_sync(store_layout).1,
                        )
                    }),
                );
                // The depth hand-off out: the attachment
                // copies into the retained store where the
                // two stand apart.
                if let Some((image, store, store_layout)) = handoff {
                    // The attachment's layout as the
                    // readback left it: transfer-source
                    // behind a plain copy, its store
                    // already transitioned in that copy's
                    // barrier, so neither transitions here;
                    // read-only behind a plane expansion;
                    // its attachment layout where no
                    // readback stood.
                    let (source_layout, source_stage, source_access) =
                        match (attachments.depth_readback.is_some(), plan.samples) {
                            (true, 1) => (
                                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                                vk::PipelineStageFlags::TRANSFER,
                                vk::AccessFlags::TRANSFER_READ,
                            ),
                            (true, _) => (
                                vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                                vk::PipelineStageFlags::FRAGMENT_SHADER,
                                vk::AccessFlags::SHADER_READ,
                            ),
                            (false, _) => (
                                vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                                vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                                    | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
                                vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                                    | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
                            ),
                        };
                    let mut transitions = Vec::new();
                    if source_layout != vk::ImageLayout::TRANSFER_SRC_OPTIMAL {
                        transitions.push(
                            barrier(
                                image,
                                source_layout,
                                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                                depth_aspect,
                            )
                            .src_access_mask(source_access)
                            .dst_access_mask(vk::AccessFlags::TRANSFER_READ),
                        );
                    }
                    if !store_transitioned {
                        transitions.push(
                            barrier(
                                store,
                                store_layout,
                                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                                depth_aspect,
                            )
                            .src_access_mask(layout_sync(store_layout).1)
                            .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE),
                        );
                    }
                    if !transitions.is_empty() {
                        self.guest_barriers.set(self.guest_barriers.get() + 1);
                        self.device.cmd_pipeline_barrier(
                            self.render,
                            source_stage
                                | if store_transitioned {
                                    vk::PipelineStageFlags::empty()
                                } else {
                                    layout_sync(store_layout).0
                                },
                            vk::PipelineStageFlags::TRANSFER,
                            vk::DependencyFlags::empty(),
                            &[],
                            &[],
                            &transitions,
                        );
                    }
                    self.device.cmd_copy_image(
                        self.render,
                        image,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        store,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &depth_regions(depth_aspect),
                    );
                }
                // Retained colour rests in its reader's
                // layout and retained depth depth
                // read-only whole, the layouts their
                // sampled, seed and
                // present readers name, so no reader
                // flips a surface around its read. The
                // depth resting transitions ride the
                // colour tail barrier where one stands,
                // and stand in one barrier of their own
                // where none does: a store the hand-off
                // copy wrote rests behind it, an adopted
                // store with no readback return rests
                // behind its pass, and a load source
                // apart from the store rests behind its
                // copy. A readback return already
                // settled an adopted store whole.
                let reader_stages = vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                    | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS
                    | vk::PipelineStageFlags::VERTEX_SHADER
                    | vk::PipelineStageFlags::FRAGMENT_SHADER;
                let reader_access =
                    vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ | vk::AccessFlags::SHADER_READ;
                let mut resting: Vec<vk::ImageMemoryBarrier> = Vec::new();
                let mut resting_src = vk::PipelineStageFlags::empty();
                if let Some(depth) = plan.depth {
                    if let Some(store) = attachments.depth_store_image {
                        resting.push(
                            barrier(
                                store,
                                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                                vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                                depth_aspect,
                            )
                            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                            .dst_access_mask(reader_access),
                        );
                        resting_src |= vk::PipelineStageFlags::TRANSFER;
                    } else if depth.store.is_some()
                        && attachments.layouts.depth_final
                            != vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL
                        && attachments.depth_readback.is_none()
                        && let Some(image) = attachments.depth_image
                    {
                        resting.push(
                            barrier(
                                image,
                                vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                                vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                                depth_aspect,
                            )
                            .src_access_mask(
                                vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                                    | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
                            )
                            .dst_access_mask(reader_access),
                        );
                        resting_src |= vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                            | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS;
                    }
                    if let Some((source, _)) = attachments.depth_load_source {
                        resting.push(
                            barrier(
                                source,
                                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                                vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                                depth_aspect,
                            )
                            .src_access_mask(vk::AccessFlags::TRANSFER_READ)
                            .dst_access_mask(reader_access),
                        );
                        resting_src |= vk::PipelineStageFlags::TRANSFER;
                    }
                }
                // The picture's layout as the tail finds
                // it: shader-read behind an expansion or
                // a scaled resolve no copy follows,
                // transfer-source behind a scaled resolve
                // its copy reads, and the colour
                // attachment layout its pass wrote
                // otherwise, a hardware resolve included.
                let picture_layout = if attachments.expand.is_some()
                    || (plan.scale > 1 && attachments.readback.is_none())
                {
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
                } else if plan.scale > 1 {
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL
                } else {
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
                };
                let copy_from_picture =
                    attachments.readback.is_some() && attachments.resolved_image.is_none();
                let diag_copy =
                    attachments.diag_grid.is_some() && attachments.picture_image.is_some();
                let needs_transfer = copy_from_picture || diag_copy;
                if let Some(picture_image) = attachments.picture_image
                    && (plan.segment_split() || diag_copy)
                {
                    // A plain scene's picture already rests
                    // in its reader layout behind the pass
                    // exit dependency whole; only a split
                    // scene's attachment layout and a
                    // diagnostic copy's transfer layout
                    // transition here.
                    let (to, dst_stage, dst_access) = if needs_transfer
                        && picture_layout != vk::ImageLayout::TRANSFER_SRC_OPTIMAL
                    {
                        (
                            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                            vk::PipelineStageFlags::TRANSFER,
                            vk::AccessFlags::TRANSFER_READ,
                        )
                    } else if !needs_transfer
                        && plan.retain_colour
                        && picture_layout != vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
                    {
                        (
                            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                            vk::PipelineStageFlags::VERTEX_SHADER
                                | vk::PipelineStageFlags::FRAGMENT_SHADER,
                            vk::AccessFlags::SHADER_READ,
                        )
                    } else {
                        (
                            picture_layout,
                            vk::PipelineStageFlags::empty(),
                            vk::AccessFlags::empty(),
                        )
                    };
                    if to != picture_layout {
                        let merged = !resting.is_empty();
                        let mut transitions = vec![
                            colour_barrier(picture_image, picture_layout, to)
                                .src_access_mask(match picture_layout {
                                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL => {
                                        vk::AccessFlags::SHADER_READ
                                    }
                                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL => {
                                        vk::AccessFlags::TRANSFER_READ
                                    }
                                    _ => vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                                })
                                .dst_access_mask(dst_access),
                        ];
                        transitions.append(&mut resting);
                        self.guest_barriers.set(self.guest_barriers.get() + 1);
                        self.device.cmd_pipeline_barrier(
                            self.render,
                            layout_sync(picture_layout).0
                                | if merged {
                                    resting_src
                                } else {
                                    vk::PipelineStageFlags::empty()
                                },
                            dst_stage
                                | if merged {
                                    reader_stages
                                } else {
                                    vk::PipelineStageFlags::empty()
                                },
                            vk::DependencyFlags::empty(),
                            &[],
                            &[],
                            &transitions,
                        );
                    }
                }
                // The resolved picture stands in
                // transfer-source layout behind its
                // resolve pass whole; the copy below
                // reads it with no barrier between.
                if let (Some(picture_image), Some(readback)) = (
                    attachments.resolved_image.or(attachments.picture_image),
                    &attachments.readback,
                ) {
                    self.device.cmd_copy_image_to_buffer(
                        self.render,
                        picture_image,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        readback.buffer,
                        &[vk::BufferImageCopy::default()
                            .image_subresource(vk::ImageSubresourceLayers {
                                aspect_mask: vk::ImageAspectFlags::COLOR,
                                mip_level: 0,
                                base_array_layer: 0,
                                layer_count: 1,
                            })
                            .image_extent(vk::Extent3D {
                                width: attachments.picture_width,
                                height: attachments.picture_height,
                                depth: 1,
                            })],
                    );
                }
                // The sampled diagnostic's stored grid
                // whole, copied beside the resolved
                // readback from the picture image itself.
                if let (Some(picture_image), Some(diag_grid)) =
                    (attachments.picture_image, &attachments.diag_grid)
                {
                    let (stored_width, stored_height) = plan.stored_extent();
                    self.device.cmd_copy_image_to_buffer(
                        self.render,
                        picture_image,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        diag_grid.buffer,
                        &[vk::BufferImageCopy::default()
                            .image_subresource(vk::ImageSubresourceLayers {
                                aspect_mask: vk::ImageAspectFlags::COLOR,
                                mip_level: 0,
                                base_array_layer: 0,
                                layer_count: 1,
                            })
                            .image_extent(vk::Extent3D {
                                width: stored_width,
                                height: stored_height,
                                depth: 1,
                            })],
                    );
                }
                // A retained final picture a diagnostic
                // copy read in transfer-source settles
                // back to its resting shader-read layout
                // whole, so the present quad samples it
                // with no flip, carrying any depth
                // resting transition no colour barrier
                // above carried. A picture a readback
                // copy read rests transfer-source behind
                // it whole, final or intermediate: no
                // barrier flips it solely to rest, and
                // its next reader transitions from there
                // in the barrier it already stands.
                if plan.retain_colour
                    && plan.final_pass
                    && diag_copy
                    && let Some(picture_image) = attachments.picture_image
                {
                    let merged = !resting.is_empty();
                    let mut transitions = vec![
                        colour_barrier(
                            picture_image,
                            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        )
                        .src_access_mask(vk::AccessFlags::TRANSFER_READ)
                        .dst_access_mask(vk::AccessFlags::SHADER_READ),
                    ];
                    transitions.append(&mut resting);
                    self.guest_barriers.set(self.guest_barriers.get() + 1);
                    self.device.cmd_pipeline_barrier(
                        self.render,
                        vk::PipelineStageFlags::TRANSFER
                            | if merged {
                                resting_src
                            } else {
                                vk::PipelineStageFlags::empty()
                            },
                        vk::PipelineStageFlags::VERTEX_SHADER
                            | vk::PipelineStageFlags::FRAGMENT_SHADER
                            | if merged {
                                reader_stages
                            } else {
                                vk::PipelineStageFlags::empty()
                            },
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &transitions,
                    );
                }
                if !resting.is_empty() {
                    self.guest_barriers.set(self.guest_barriers.get() + 1);
                    self.device.cmd_pipeline_barrier(
                        self.render,
                        resting_src,
                        reader_stages,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &resting,
                    );
                }

                self.device.end_command_buffer(self.render)?;
            }
            self.scene.end_scene()?;
            // Recording ends here: the caller submits
            // the pair, alone for a single scene or
            // beside its sibling passes in the chain's
            // one submission.
            Ok(())
        })();
        if let Err(why) = recorded {
            let _ = self.scene.abandon();
            return Err(why);
        }
        Ok(())
    }
}

#[cfg(test)]
mod timestamp_tests {
    use super::timestamp_delta_ms;

    #[test]
    fn stamps_mask_to_the_submitting_familys_valid_bits() {
        // A 36-bit counter crossing its wrap: ten
        // ticks before it to five past prices fifteen
        // ticks whole, where the raw order dropped
        // the chain and the raw difference priced
        // nothing sane.
        let wrap = 1u64 << 36;
        assert_eq!(
            timestamp_delta_ms(wrap - 10, 5, 36, 1000.0),
            0.015
        );
        // Bits past the valid count spell nothing:
        // garbage standing there on either stamp
        // changes no price.
        assert_eq!(
            timestamp_delta_ms(
                (0xdead_u64 << 36) | 100,
                (0xbeef_u64 << 36) | 250,
                36,
                1000.0
            ),
            0.15
        );
        // The full width prices its difference whole,
        // and zero bits or a dead period price
        // nothing.
        assert_eq!(timestamp_delta_ms(100, 250, 64, 1000.0), 0.15);
        assert_eq!(timestamp_delta_ms(100, 250, 0, 1000.0), 0.0);
        assert_eq!(timestamp_delta_ms(100, 250, 36, 0.0), 0.0);
        assert_eq!(timestamp_delta_ms(100, 250, 36, f32::NAN), 0.0);
    }
}
