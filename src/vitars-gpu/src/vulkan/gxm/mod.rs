//! Real recompiled GXM scene draws on direct Vulkan pipelines.
//!
//! This is the first slice that rasterises a guest scene with the guest's
//! own recompiled shaders on the direct path, rather than presenting a
//! picture the software oracle or wgpu already drew. It is deliberately
//! strict: a scene is drawn whole, through Vulkan pipelines built from
//! the linked GXP pair, or not at all. Anything this slice cannot
//! reproduce exactly is named by [`IneligibleReason`] and the caller
//! falls back whole-frame, so a partial or approximated scene can never
//! reach the screen. By default the Android loop
//! draws an eligible frame - one scene, or a chain whose later
//! passes sample or compose onto earlier targets - through this
//! renderer and presents the last target read back here as its
//! picture; intermediate targets stay GPU-resident in retained
//! images a later pass composes onto or samples directly, and
//! only the final picture and small writebacks cross to the
//! CPU. Every other frame keeps the whole-frame software
//! picture. Colour targets and depth-stencil surfaces are both
//! retained across frames, so a pass composing onto an earlier
//! target and a pass loading an earlier depth hand-off start
//! from what the guest left there, not from a clear. A later
//! pass sampling an earlier depth or stencil plane by its exact
//! guest descriptor samples the retained surface converted to
//! the format that descriptor declares, never the guest bytes
//! the GPU never wrote. A small FORCE_STORE surface in an
//! established linear format is also read back for the caller
//! to write into guest memory, under the same texel cap the
//! colour writeback uses, so a title reading its depth or
//! stencil on the CPU finds what the GPU stored. A target the
//! guest created multisampled (2x or 4x) whose colour surface
//! stores the downscale resolve rasterises into multisampled
//! colour and depth attachments at exactly that count and
//! resolves into the retained image; a composition load seeds
//! every sample with the retained colour first, so uncovered
//! texels keep it. A multisampled surface storing raw samples,
//! and a depth hand-off or sampled-depth retention under
//! multisampling - whose per-sample depth this path cannot
//! retain exactly - refuse whole by name. Guest-memory windows bind as the
//! wgpu chain binds them - header vec4s plus the captured
//! bytes, uniform or read-only storage as the linked module
//! declares, per-draw extents for a fragment set no static
//! reach bounds, and a window over an earlier raw64 target
//! filled from that target's readback - and vertex samplers
//! bind in set 2 after the fragment pairs. A fragment
//! program that reads the destination colour splits the
//! pass: the attachment as it stands before the draw is
//! copied whole and bound at set 3 binding 1, as the wgpu
//! chain serves it, and an ALU blend the linker recovered
//! as pipeline state blends through the ROP instead.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use ash::vk;
use vitars_platform::gpu::{
    GxmDraw, GxmTexture, GxpRecompile, RenderScene, RttTarget, SCE_GXM_VIEWPORT_DISABLED,
    TexelSeam, Texels,
};

use crate::gxm::{
    ClipStats, DEPTH_FIT_RECIP_W, NegW, ZFix, attr_fill, build_mip_chain, draw_dual_source,
    gxm_viewport_depth, inject_clip_fixup, measure_clip, mips_for_texture, no_multisample,
    read_attr_component,
};

use super::draw::{
    check_target_extent, create_image, create_image_layers, create_image_samples, host_buffer,
    wgsl_to_spirv,
};
use super::{Device, VulkanError};

/// Why a scene was not drawn on direct Vulkan. Every variant is a
/// whole-scene refusal: the caller falls back to the software picture
/// for the frame, never to a partial draw.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IneligibleReason {
    /// The scene names no colour target to draw into.
    NoTarget,

    /// The target's multisample mode has no exact spelling
    /// here: an unknown mode, a multisampled surface storing
    /// raw samples rather than the downscale resolve, a count
    /// this device cannot attach, or a depth hand-off under
    /// multisampling.
    TargetMsaa,
    /// The scene loads, stores or samples depth-stencil, but
    /// this device cannot transfer or sample the chosen depth
    /// format, so the surface cannot be retained exactly.
    DepthLoad,
    /// A draw carries no recompiled guest shader pair.
    DrawWithoutGxp,
    /// A draw is not a triangle-family primitive.
    Primitive,
    /// A draw's guest-memory windows cannot bind exactly: the
    /// capture and the link disagree on their count, the block
    /// past a device limit, or a window naming a surface this
    /// frame rendered whose bytes no fill here can supply.
    MemoryWindow,
    /// A fragment program stores to guest memory.
    StoreWindow,
    /// A vertex sampler binding has no exact spelling here,
    /// as a fragment one under [`Self::Texture`].
    VertexSampler,
    /// A fragment program reads the destination colour on a
    /// device whose colour format cannot be sampled or copied
    /// into, so no exact destination copy can be bound.
    DestinationBlend,
    /// The guest shader pair does not link under this slice's options.
    LinkFailed,
    /// The linked module has no clip position to fix up.
    ClipFixup,
    /// A vertex attribute cannot be fed exactly as linked.
    Attribute,
    /// The index buffer does not name whole triangles in range.
    Index,
    /// A bound texture is not a 2D or cube image in a texel
    /// seam this slice uploads, its shape disagrees with the
    /// sampler that reads it, it samples the scene's own
    /// colour or depth target, or it names an earlier depth
    /// or stencil plane inexactly.
    Texture,
    /// A sampler state has no exact Vulkan spelling here.
    SamplerState,
    /// A blend factor or function has no exact Vulkan spelling here.
    BlendState,
    /// A stencil state needs a stencil attachment this device lacks.
    StencilState,
    /// The viewport or region clip leaves no area to draw into.
    Viewport,
    /// A diagnostic knob would change the wgpu picture this path is
    /// measured against, so the scene stays on that path.
    DiagnosticKnob,
    /// The scene exceeds a device limit or a cache bound.
    ResourceLimit,
    /// A multi-scene chain names no target address, carries an
    /// empty pass, or overlaps an earlier target without naming
    /// that exact surface again: shapes whose composition state
    /// this renderer does not preserve.
    ChainShape,
}

impl IneligibleReason {
    /// Stable short name for bounded once-per-reason logging.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::NoTarget => "no colour target",
            Self::TargetMsaa => "target msaa",
            Self::DepthLoad => "depth transfer",
            Self::DrawWithoutGxp => "draw without gxp",
            Self::Primitive => "primitive",
            Self::MemoryWindow => "memory window",
            Self::StoreWindow => "store window",
            Self::VertexSampler => "vertex sampler",
            Self::DestinationBlend => "destination blend",
            Self::LinkFailed => "link failed",
            Self::ClipFixup => "clip fixup",
            Self::Attribute => "attribute",
            Self::Index => "index",
            Self::Texture => "texture",
            Self::SamplerState => "sampler state",
            Self::BlendState => "blend state",
            Self::StencilState => "stencil state",
            Self::Viewport => "viewport",
            Self::DiagnosticKnob => "diagnostic knob",
            Self::ResourceLimit => "resource limit",
            Self::ChainShape => "chain shape",
        }
    }
}

/// One chain target: its guest colour address and extent, with
/// attachment bytes in tight rows only where the CPU needs
/// them. The caller presents the last one and writes the
/// small ones back to guest memory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GxmChainTarget {
    pub data_addr: u32,
    pub width: u32,
    pub height: u32,
    pub stride_px: u32,
    pub format: u32,
    pub gamma: bool,
    /// Attachment bytes, tight rows: RGBA8, RGBA16F halves or
    /// raw64 register words by the surface's kind. Filled for
    /// the final target and for a latest target a small
    /// writeback could name; empty for every other pass,
    /// whose colour stayed in its retained GPU image.
    pub rgba: Arc<[u8]>,
    /// This pass's stored depth-stencil read back for guest
    /// memory, when it FORCE_STOREd a small surface in an
    /// established linear format and no later pass in the
    /// chain overwrote it. `None` otherwise: the surface
    /// stays retained on the GPU alone, as before.
    pub depth_writeback: Option<GxmDepthWriteback>,
}

/// One stored depth-stencil surface read back in guest plane
/// form: the depth plane as tight rows in the surface's own
/// sample form - little-endian f32 window depth for
/// `DF32`/`DF32M`, a packed stencil-over-depth24 word for
/// `S8D24`, a little-endian u16 for `D16`, empty for a
/// stencil-only surface - and the separate stencil plane as
/// tight rows of bytes (empty when the surface names none or
/// packs it into the depth word). Rows land in guest memory
/// at `stride_samples` pitch: `depth_sample_bytes` a sample
/// for depth, one byte a sample for stencil.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GxmDepthWriteback {
    pub depth_addr: u32,
    pub stencil_addr: u32,
    pub width: u32,
    pub height: u32,
    pub stride_samples: u32,
    pub depth_sample_bytes: u32,
    pub depth: Vec<u8>,
    pub stencil: Vec<u8>,
}

/// What drawing a whole chain concluded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GxmChainOutcome {
    /// Every scene drew, in submission order.
    Drawn(Vec<GxmChainTarget>),
    /// One scene or the chain shape was refused whole; no target is
    /// handed back, so the caller falls back whole-frame.
    Ineligible(IneligibleReason),
}

/// What drawing one scene concluded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GxmSceneOutcome {
    /// The scene drew on Vulkan; the bytes are the target's
    /// attachment read back in tight rows, at its kind's texel
    /// width: RGBA8, RGBA16F halves or raw64 register words.
    Drawn(Vec<u8>),
    /// The scene was refused whole; nothing was drawn.
    Ineligible(IneligibleReason),
}

#[derive(Debug)]
enum PlanError {
    Ineligible(IneligibleReason),
    Vulkan(VulkanError),
}

impl From<IneligibleReason> for PlanError {
    fn from(reason: IneligibleReason) -> Self {
        Self::Ineligible(reason)
    }
}

impl From<VulkanError> for PlanError {
    fn from(error: VulkanError) -> Self {
        Self::Vulkan(error)
    }
}

type PlanResult<T> = Result<T, PlanError>;

/// Name one refusal's exact detail in the log, once per distinct
/// detail: the caller's whole-frame line says only the reason,
/// which cannot distinguish a volume binding from a stale
/// overlap, and the next phone log has to be decisive. Through
/// `tracing`, like every renderer diagnostic: the Android stderr
/// capture drops lines under log-lock contention, which is how a
/// texture refusal reached a phone log with no detail at all.
/// The set is capped so varying addresses cannot grow it without
/// bound; past the cap the reason line still names the family.
fn note_refusal(reason: IneligibleReason, detail: String) {
    use std::sync::Mutex;
    static LOGGED: Mutex<Option<HashSet<String>>> = Mutex::new(None);
    let key = format!("{}: {detail}", reason.as_str());
    let mut logged = LOGGED.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let logged = logged.get_or_insert_with(HashSet::new);
    if logged.len() < 512 && logged.insert(key.clone()) {
        tracing::warn!(target: "vitars::gxm", "gxm vulkan: refusal: {key}");
    }
}

fn note_texture_refusal(detail: String) {
    note_refusal(IneligibleReason::Texture, detail);
}

/// Every refusal logs its site, so no family can reach the
/// caller as a bare reason again; sites with the shape in hand
/// use [`refuse_detail`] for the exact values instead.
#[track_caller]
fn refuse<T>(reason: IneligibleReason) -> PlanResult<T> {
    let site = std::panic::Location::caller();
    note_refusal(reason, format!("at {}:{}", site.file(), site.line()));
    Err(reason.into())
}

fn refuse_detail<T>(reason: IneligibleReason, detail: String) -> PlanResult<T> {
    note_refusal(reason, detail);
    Err(reason.into())
}

#[track_caller]
fn refuse_err(reason: IneligibleReason) -> IneligibleReason {
    let site = std::panic::Location::caller();
    note_refusal(reason, format!("at {}:{}", site.file(), site.line()));
    reason
}

mod mem_window;
mod retained_colour;
mod vertex_cache;
mod resource_pool;
mod state;
mod target_sample;
mod texture_cache;

use mem_window::*;
use retained_colour::*;
use vertex_cache::VertexCache;
use resource_pool::*;

use state::*;
use target_sample::*;
use texture_cache::*;

/// Draws eligible GXM scenes on direct Vulkan pipelines, keeping the
/// pipeline cache, sampler cache and clip verdict across scenes. The
/// device is handed to each draw rather than borrowed for the
/// renderer's life, so the renderer can be retained beside the
/// presentation that owns the device; in exchange the caller keeps
/// two rules the borrow used to enforce: every draw names the device
/// the renderer was created for (a different one is refused by name,
/// because the caches hold its handles), and the renderer is dropped
/// before that device.
pub struct GxmSceneRenderer {
    state: GxmState,
    /// Fixed scene resources kept for reuse by an identical
    /// later scene, fence waited and pools reset. Creating and
    /// destroying them per pass was the frame's steady cost:
    /// five allocations and a dozen objects a pass, every pass.
    pooled: Vec<SceneResources>,
    /// Replaced retained colour images kept for reuse by
    /// shape, so a steady chain allocates none a frame.
    colour_pool: Vec<ColourImage>,
}

impl Drop for GxmSceneRenderer {
    fn drop(&mut self) {
        let device = self.state.device.clone();
        // SAFETY: dropped before the device, as the caches
        // contract states; the idle proves nothing submitted
        // still names a pooled image.
        let _ = unsafe { device.device_wait_idle() };
        for image in self.colour_pool.drain(..) {
            image.destroy(&device);
        }
    }
}

impl GxmSceneRenderer {
    pub fn new(device: &Device) -> Self {
        // A failed creation keeps the null cache pipelines
        // were created with before; it only costs compile
        // time, never correctness.
        // SAFETY: the create info outlives the call and the
        // device is the one this renderer is created for.
        let pipeline_cache = unsafe {
            device
                .handle()
                .create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None)
        }
        .unwrap_or(vk::PipelineCache::null());
        Self {
            state: GxmState {
                device: device.handle().clone(),
                pipelines: Vec::new(),
                samplers: HashMap::new(),
                render_passes: Vec::new(),
                seed_pipelines: Vec::new(),
                clip: ClipVerdict::new(),
                retained: RetainedTargets::new(),
                depth: DepthStore::new(),
                pending_depth: DepthStore::new(),
                sampled_depth: DepthStore::new(),
                depth_converts: Vec::new(),
                textures: TextureCache::new(TEXTURE_CACHE_CAP_BYTES),
                vertices: VertexCache::new(),
                pipeline_cache,
            },
            pooled: Vec::new(),
            colour_pool: Vec::new(),
        }
    }

    /// How many pipelines the cache holds; a second scene over the
    /// same pairs must not grow it.
    pub fn cached_pipelines(&self) -> usize {
        self.state.pipelines.len()
    }

    /// Draw one scene into an offscreen target at its own extent,
    /// cleared to `clear`, and read the target back. An ineligible
    /// scene draws nothing and names why. Colour always clears
    /// here and is not retained; depth-stencil follows the
    /// scene's hand-off bits: a FORCE_LOAD starts from the
    /// retained surface it names, clearing when none is held,
    /// and a FORCE_STORE commits its surface for a later load,
    /// in this renderer only - guest memory is neither read nor
    /// written. A scene sampling a retained depth or stencil
    /// plane by its exact descriptor samples that surface
    /// converted; sampling its own depth target refuses, as
    /// nothing retained answers for the pass in flight. A scene
    /// with no draws is exactly its clear
    /// readback and neither loads nor stores depth nor disturbs
    /// a retained surface, as an empty pass produces no pass on
    /// the wgpu chain; a scene whose draws all skip still loads
    /// and stores depth as named, as its pass there does, while
    /// its colour is the clear. A drawn scene's colour and
    /// depth writes retire retained surfaces of the other kind
    /// they overlap. A refused or failed scene invalidates the
    /// surfaces it names, as a refused chain does, because
    /// another writer draws it instead.
    pub fn draw_scene(
        &mut self,
        device: &Device,
        scene: &RenderScene,
        clear: [f32; 4],
    ) -> Result<GxmSceneOutcome, VulkanError> {
        self.begin_depth_frame();
        match self.draw_scene_from(
            device,
            scene,
            ColourStart::Clear(clear),
            PassIntent {
                retain_depth_sample: false,
                readback: true,
                retain_colour: false,
            },
        ) {
            Ok(outcome @ GxmSceneOutcome::Drawn(_)) => {
                self.commit_pending_depth();
                Ok(outcome)
            }
            Ok(outcome @ GxmSceneOutcome::Ineligible(_)) => {
                self.invalidate_chain(std::slice::from_ref(scene));
                Ok(outcome)
            }
            Err(error) => {
                self.invalidate_chain(std::slice::from_ref(scene));
                Err(error)
            }
        }
    }

    /// Age the retained depth surfaces into a new frame and drop
    /// any pending store a previous chain left behind: pending
    /// state belongs to one chain, and a survivor would be a
    /// store no drawn frame committed.
    fn begin_depth_frame(&mut self) {
        let device = self.state.device.clone();
        let mut destroy = |image: DepthImage| image.destroy(&device);
        self.state.depth.begin_frame(&mut destroy);
        debug_assert!(self.state.pending_depth.entries.is_empty());
        self.state.pending_depth.discard(&mut destroy);
        debug_assert!(self.state.sampled_depth.entries.is_empty());
        self.state.sampled_depth.discard(&mut destroy);
    }

    /// Commit the pending depth stores of a chain that drew
    /// whole, in pass order and under the cap, retiring the
    /// retained colour each store overwrites. Surfaces kept
    /// only for a sample in the chain end with it: the guest
    /// never stored them, so no later frame may load or sample
    /// them as its own.
    fn commit_pending_depth(&mut self) {
        let device = self.state.device.clone();
        let mut destroy = |image: DepthImage| image.destroy(&device);
        let mut destroy_colour = colour_recycler(&mut self.colour_pool, device.clone());
        commit_depth(
            &mut self.state.pending_depth,
            &mut self.state.depth,
            &mut self.state.retained,
            &mut destroy,
            &mut destroy_colour,
        );
        self.state.sampled_depth.discard(&mut destroy);
    }

    /// Read one staged or committed depth-stencil surface back
    /// in guest plane form, before commit so the retained cap
    /// can never evict it under the readback. `None` when no
    /// store holds it - a later write in the chain retired
    /// it - or
    /// the device format cannot carry a plane the guest named:
    /// writing half a surface would leave the other plane
    /// stale beside fresh bytes, so the whole writeback is
    /// held back instead.
    fn read_depth_writeback(
        &self,
        device: &Device,
        plan: DepthWritebackPlan,
    ) -> Result<Option<GxmDepthWriteback>, VulkanError> {
        let Some((key, entry)) = self
            .state
            .pending_depth
            .entries
            .iter()
            .chain(self.state.depth.entries.iter())
            .find(|(key, entry)| {
            key.0 == plan.depth_addr
                && key.1 == plan.width
                && key.2 == plan.height
                && (!plan.write_stencil
                    || plan.guest_format == 0x0126_6000
                    || entry.stencil_addr == plan.stencil_addr)
        }) else {
            return Ok(None);
        };
        let format = vk::Format::from_raw(key.3);
        if plan.write_stencil && !has_stencil(format) {
            return Ok(None);
        }
        let Some(texel_bytes) = depth_copy_texel_bytes(format) else {
            return Ok(None);
        };
        let texels = plan.width as u64 * plan.height as u64;
        let depth_bytes = if plan.write_depth {
            texels * texel_bytes
        } else {
            0
        };
        let stencil_offset = depth_bytes.div_ceil(4) * 4;
        let stencil_bytes = if plan.write_stencil { texels } else { 0 };
        let total = (stencil_offset + stencil_bytes).max(16);
        let d = device.handle().clone();
        let (buffer, memory) = host_buffer(device, total, vk::BufferUsageFlags::TRANSFER_DST)?;
        // Set only when a submitted copy could not be waited
        // or idled: its handles are leaked, never destroyed in
        // flight.
        let mut leaked = false;
        // Every handle created here is destroyed on every path
        // after the fence, or before any submission names it.
        let run = (|| -> Result<Vec<u8>, VulkanError> {
            let family = device
                .candidate()
                .graphics_family
                .expect("selection only picks a graphics family");
            let pool_info = vk::CommandPoolCreateInfo::default().queue_family_index(family);
            // SAFETY: pool_info outlives the call.
            let pool = unsafe { d.create_command_pool(&pool_info, None) }?;
            let result = (|| -> Result<Vec<u8>, VulkanError> {
                let command_info = vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1);
                // SAFETY: command_info outlives the call.
                let command = unsafe { d.allocate_command_buffers(&command_info) }?[0];
                let begin_info = vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
                // SAFETY: the command buffer was just allocated.
                unsafe { d.begin_command_buffer(command, &begin_info) }?;
                let mut regions = Vec::new();
                if plan.write_depth {
                    regions.push(
                        vk::BufferImageCopy::default()
                            .buffer_offset(0)
                            .buffer_row_length(plan.width)
                            .buffer_image_height(plan.height)
                            .image_subresource(vk::ImageSubresourceLayers {
                                aspect_mask: vk::ImageAspectFlags::DEPTH,
                                mip_level: 0,
                                base_array_layer: 0,
                                layer_count: 1,
                            })
                            .image_extent(vk::Extent3D {
                                width: plan.width,
                                height: plan.height,
                                depth: 1,
                            }),
                    );
                }
                if plan.write_stencil {
                    regions.push(
                        vk::BufferImageCopy::default()
                            .buffer_offset(stencil_offset)
                            .buffer_row_length(plan.width)
                            .buffer_image_height(plan.height)
                            .image_subresource(vk::ImageSubresourceLayers {
                                aspect_mask: vk::ImageAspectFlags::STENCIL,
                                mip_level: 0,
                                base_array_layer: 0,
                                layer_count: 1,
                            })
                            .image_extent(vk::Extent3D {
                                width: plan.width,
                                height: plan.height,
                                depth: 1,
                            }),
                    );
                }
                // SAFETY: recording on the live command buffer;
                // the retained image rests in transfer-source
                // layout, its store made visible by the fence
                // the drawing scene waited, and the buffer
                // outlives the fence wait below.
                unsafe {
                    d.cmd_copy_image_to_buffer(
                        command,
                        entry.payload.image,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        buffer,
                        &regions,
                    );
                    d.end_command_buffer(command)?;
                }
                let fence_info = vk::FenceCreateInfo::default();
                // SAFETY: fence_info outlives the call.
                let fence = unsafe { d.create_fence(&fence_info, None) }?;
                let commands = [command];
                let submit = vk::SubmitInfo::default().command_buffers(&commands);
                let submitted = {
                    let _queue = device.lock_queue();
                    // SAFETY: submit outlives the call; the queue
                    // lock is held and everything recorded
                    // outlives the fence wait.
                    let sent =
                        unsafe { d.queue_submit(device.graphics_queue(), &[submit], fence) };
                    match sent {
                        Ok(()) => {
                            // SAFETY: the fence was just submitted
                            // on this device.
                            unsafe { d.wait_for_fences(&[fence], true, u64::MAX) }
                        }
                        Err(error) => Err(error),
                    }
                };
                if submitted.is_err() {
                    // The copy may still be executing: idle the
                    // device before anything it names is
                    // destroyed, and leak rather than destroy
                    // in flight if even that fails.
                    // SAFETY: device_wait_idle is valid on this
                    // device; on error the handles below are
                    // deliberately leaked by the caller path.
                    if unsafe { d.device_wait_idle() }.is_err() {
                        leaked = true;
                        return Err(VulkanError::from(submitted.expect_err("checked above")));
                    }
                }
                // SAFETY: the fence is waited, never submitted,
                // or the device is idle.
                unsafe { d.destroy_fence(fence, None) };
                submitted?;
                // SAFETY: the memory is host-visible and
                // coherent, and the fence proves the copy
                // finished.
                let bytes = unsafe {
                    let mapped = d.map_memory(memory, 0, total, vk::MemoryMapFlags::empty())?;
                    let bytes =
                        std::slice::from_raw_parts(mapped.cast::<u8>(), total as usize).to_vec();
                    d.unmap_memory(memory);
                    bytes
                };
                Ok(bytes)
            })();
            if !leaked {
                // SAFETY: the pool's command buffer is finished
                // or was never submitted.
                unsafe { d.destroy_command_pool(pool, None) };
            }
            result
        })();
        if !leaked {
            // SAFETY: the buffer is finished or was never
            // submitted.
            unsafe {
                d.destroy_buffer(buffer, None);
                d.free_memory(memory, None);
            }
        }
        let copied = run?;
        let copied_stencil =
            &copied[stencil_offset as usize..(stencil_offset + stencil_bytes) as usize];
        let depth = if plan.write_depth {
            match encode_guest_depth(
                plan.guest_format,
                format,
                &copied[..depth_bytes as usize],
                copied_stencil,
                texels as usize,
            ) {
                Some(depth) => depth,
                None => return Ok(None),
            }
        } else {
            Vec::new()
        };
        // A packed surface's stencil already rode into the
        // depth word; only a separate plane writes its own.
        let stencil = if plan.write_stencil && plan.guest_format != 0x0126_6000 {
            copied_stencil.to_vec()
        } else {
            Vec::new()
        };
        Ok(Some(GxmDepthWriteback {
            depth_addr: plan.depth_addr,
            stencil_addr: plan.stencil_addr,
            width: plan.width,
            height: plan.height,
            stride_samples: plan.stride_samples,
            depth_sample_bytes: if plan.guest_format == 0x0244_4000 { 2 } else { 4 },
            depth,
            stencil,
        }))
    }

    /// Materialise one retained colour image's tight bytes
    /// on the CPU, for the consumers that truly need them:
    /// an inexact sample reconstruction, a raw64 window, an
    /// F11F11F10 seed. The copy queues behind any in-flight
    /// passes on the same queue and its fence proves them
    /// all, so the bytes are the surface as last written;
    /// the image rests in transfer-source layout before and
    /// after. Callers cache the bytes in the entry they
    /// came from, so a surface crosses at most once.
    fn read_colour_image(
        device: &Device,
        colour: ColourRef,
    ) -> Result<Arc<[u8]>, VulkanError> {
        let size = colour.kind.readback_size(colour.width, colour.height).max(16);
        let d = device.handle().clone();
        let (buffer, memory) = host_buffer(device, size, vk::BufferUsageFlags::TRANSFER_DST)?;
        let family = device
            .candidate()
            .graphics_family
            .expect("selection only picks a graphics family");
        let pool_info = vk::CommandPoolCreateInfo::default().queue_family_index(family);
        // SAFETY: pool_info outlives the call.
        let pool = unsafe { d.create_command_pool(&pool_info, None) }?;
        let fence_info = vk::FenceCreateInfo::default();
        // SAFETY: fence_info outlives the call.
        let fence = match unsafe { d.create_fence(&fence_info, None) } {
            Ok(fence) => fence,
            Err(error) => {
                // SAFETY: nothing was submitted naming these.
                unsafe {
                    d.destroy_command_pool(pool, None);
                    d.destroy_buffer(buffer, None);
                    d.free_memory(memory, None);
                }
                return Err(error.into());
            }
        };
        let run = (|| -> Result<Vec<u8>, VulkanError> {
            let command_info = vk::CommandBufferAllocateInfo::default()
                .command_pool(pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1);
            // SAFETY: command_info outlives the call.
            let command = unsafe { d.allocate_command_buffers(&command_info) }?[0];
            let begin_info = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            // SAFETY: the command buffer was just allocated.
            unsafe { d.begin_command_buffer(command, &begin_info) }?;
            // SAFETY: recording on the live command buffer;
            // the retained image rests in transfer-source
            // layout and its owner outlives this submission,
            // whose fence is waited below.
            unsafe {
                let range = vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                };
                d.cmd_pipeline_barrier(
                    command,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[vk::ImageMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                        .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
                        .old_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                        .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(colour.image)
                        .subresource_range(range)],
                );
                d.cmd_copy_image_to_buffer(
                    command,
                    colour.image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    buffer,
                    &[vk::BufferImageCopy::default()
                        .image_subresource(vk::ImageSubresourceLayers {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            mip_level: 0,
                            base_array_layer: 0,
                            layer_count: 1,
                        })
                        .image_extent(vk::Extent3D {
                            width: colour.width,
                            height: colour.height,
                            depth: 1,
                        })],
                );
                d.end_command_buffer(command)?;
            }
            let commands = [command];
            let submit = vk::SubmitInfo::default().command_buffers(&commands);
            {
                let _queue = device.lock_queue();
                // SAFETY: submit outlives the call and the
                // queue lock is held.
                unsafe { d.queue_submit(device.graphics_queue(), &[submit], fence) }?;
            }
            // SAFETY: the fence was submitted above.
            unsafe { d.wait_for_fences(&[fence], true, u64::MAX) }?;
            // SAFETY: host-visible coherent memory, sized
            // for the copy the fence proved finished.
            let bytes = unsafe {
                let mapped = d.map_memory(memory, 0, size, vk::MemoryMapFlags::empty())?;
                let bytes =
                    std::slice::from_raw_parts(mapped.cast::<u8>(), size as usize).to_vec();
                d.unmap_memory(memory);
                bytes
            };
            Ok(bytes)
        })();
        match run {
            Ok(mut bytes) => {
                // SAFETY: the fence proved the copy finished.
                unsafe {
                    d.destroy_fence(fence, None);
                    d.destroy_command_pool(pool, None);
                    d.destroy_buffer(buffer, None);
                    d.free_memory(memory, None);
                }
                bytes.truncate(
                    colour.kind.readback_size(colour.width, colour.height) as usize,
                );
                fix_alpha_not_stored(colour.guest_format, &mut bytes);
                Ok(bytes.into())
            }
            Err(error) => {
                // A failed submit or wait may leave the copy
                // in flight: idle before destroying, and leak
                // rather than destroy in flight if even that
                // fails.
                // SAFETY: device_wait_idle is valid here.
                if unsafe { d.device_wait_idle() }.is_ok() {
                    // SAFETY: the device is idle.
                    unsafe {
                        d.destroy_fence(fence, None);
                        d.destroy_command_pool(pool, None);
                        d.destroy_buffer(buffer, None);
                        d.free_memory(memory, None);
                    }
                }
                Err(error)
            }
        }
    }

    /// `draw_scene` from a named colour start: the chain's
    /// composition pass loads its target's earlier image
    /// instead of clearing it, on the GPU where the image
    /// spells it exactly.
    fn draw_scene_from(
        &mut self,
        device: &Device,
        scene: &RenderScene,
        start: ColourStart,
        intent: PassIntent,
    ) -> Result<GxmSceneOutcome, VulkanError> {
        match self.submit_scene_from(device, scene, start, intent, &DirectBinds::new())? {
            Ok(flight) => Ok(GxmSceneOutcome::Drawn(
                self.finish_scene(device, flight, false)?.0,
            )),
            Err(reason) => Ok(GxmSceneOutcome::Ineligible(reason)),
        }
    }

    /// `draw_scene_from` up to submission: plan and submit,
    /// leaving the fence to the caller. The chain submits
    /// independent passes back to back and waits them
    /// together; a single scene finishes at once above.
    fn submit_scene_from(
        &mut self,
        device: &Device,
        scene: &RenderScene,
        start: ColourStart,
        pass_intent: PassIntent,
        direct: &DirectBinds,
    ) -> Result<Result<InFlight, IneligibleReason>, VulkanError> {
        if let ColourStart::Clear(clear) = &start
            && !clear.iter().all(|channel| channel.is_finite())
        {
            return Err(VulkanError::InvalidDraw("clear colour is not finite"));
        }
        let whole = match &start {
            ColourStart::Clear(_) => true,
            ColourStart::LoadCpu(pixels) => scene.target.as_ref().is_some_and(|target| {
                (target.width as usize)
                    .checked_mul(target.height as usize)
                    .and_then(|texels| {
                        texels.checked_mul(ColourKind::of(target).bytes_per_texel())
                    })
                    .is_some_and(|bytes| bytes == pixels.len())
            }),
            ColourStart::LoadGpu(colour) => scene.target.as_ref().is_some_and(|target| {
                colour.width == target.width
                    && colour.height == target.height
                    && colour.kind == ColourKind::of(target)
            }),
        };
        if !whole {
            return Err(VulkanError::InvalidDraw(
                "loaded colour image does not match the target extent",
            ));
        }
        if self.state.device.handle() != device.handle().handle() {
            return Err(VulkanError::InvalidDraw(
                "scene renderer caches belong to another Vulkan device",
            ));
        }
        let planned = match self.plan_scene(device, scene, start, pass_intent, direct) {
            Ok(planned) => planned,
            Err(PlanError::Ineligible(reason)) => return Ok(Err(reason)),
            Err(PlanError::Vulkan(error)) => return Err(error),
        };
        Ok(Ok(self.submit_scene(device, planned)?))
    }

    /// Whether planning `scene` must wait the in-flight
    /// passes first. Composition onto, an exact sample of,
    /// and even a CPU materialisation of a live surface all
    /// queue behind its writer on the same queue, ordered
    /// by barriers, so none of them drains: the retained
    /// image is GPU-resident and its handle is known at
    /// submission. What drains is naming a retained image
    /// an in-flight pass's finish could retire and destroy
    /// under this pass, loading or sampling depth such a
    /// finish could replace, and planning past a full
    /// pipeline or sampler cache, whose clear destroys
    /// objects in-flight submissions still name.
    fn chain_must_drain(
        &self,
        scene: &RenderScene,
        live: &[LiveColour],
        flights: &[(usize, InFlight)],
    ) -> bool {
        if flights.is_empty() {
            return false;
        }
        if self.state.pipelines.len() >= 512 || self.state.samplers.len() >= 256 {
            return true;
        }
        // Whether an in-flight pass's finish could retire a
        // retained or depth surface over this guest range:
        // its colour write, or its depth store's two planes.
        let retires = |addr: u32, range: u64| {
            flights.iter().any(|(_, flight)| {
                let planned = &flight.planned;
                (planned.writes_colour
                    && ranges_overlap(addr, range, planned.colour_addr, planned.colour_range))
                    || [planned.depth_store, planned.depth_sample_store]
                        .into_iter()
                        .flatten()
                        .any(|key| {
                            let texels = u64::from(key.1) * u64::from(key.2);
                            ranges_overlap(addr, range, key.0, texels * 4)
                                || ranges_overlap(addr, range, planned.stencil_addr, texels)
                        })
            })
        };
        let Some(target) = scene.target.as_ref() else {
            return true;
        };
        // A first pass loading retained colour names that
        // image; a composition pass names the live one.
        let composes_live = live.iter().any(|held| {
            held.standing
                && held.surface.addr == target.data_addr
                && held.surface.width == target.width
                && held.surface.height == target.height
                && held.surface.stride_px == target.stride_px
                && held.surface.format == target.format
                && held.surface.gamma == target.gamma
        });
        if !composes_live
            && !alpha_not_stored(target.format)
            && self.state.retained.images.keys().any(|key| {
                *key == retained_key(target)
                    && retires(key.0, surface_bytes(key.3, key.1, key.2, key.4))
            })
        {
            return true;
        }
        // Depth this pass loads could be the surface an
        // in-flight pass stores or overwrites, whatever its
        // draws look like.
        if scene.depth_addr != 0
            && scene.zls_control & 0x2 != 0
            && retires(
                if scene.depth_load_addr != 0 {
                    scene.depth_load_addr
                } else {
                    scene.depth_addr
                },
                u64::from(target.width) * u64::from(target.height) * 4,
            )
        {
            return true;
        }
        scene.draws.iter().filter_map(|draw| draw.gxp.as_ref()).any(|gxp| {
            gxp.textures
                .iter()
                .chain(gxp.vertex_textures.iter())
                .any(|bound| {
                    let range = texture_guest_bytes(&bound.tex);
                    // A retained sample names that image only
                    // where no live surface answers first.
                    let live_claim = live.iter().any(|held| {
                        held.standing
                            && ranges_overlap(
                                bound.tex.data_addr,
                                range,
                                held.surface.addr,
                                surface_bytes(
                                    held.surface.stride_px,
                                    held.surface.width,
                                    held.surface.height,
                                    held.surface.format,
                                ),
                            )
                    });
                    (!live_claim
                        && bound.tex.guest_bytes_unwritten
                        && self.state.retained.images.keys().any(|key| {
                            let held = surface_bytes(key.3, key.1, key.2, key.4);
                            ranges_overlap(bound.tex.data_addr, range, key.0, held)
                                && retires(key.0, held)
                        }))
                        // Depth this pass samples could be the
                        // surface an in-flight pass stores or
                        // overwrites.
                        || (depth_sample_shape(&bound.tex, false).is_some()
                            && retires(bound.tex.data_addr, range))
                })
        })
    }

    /// Draw a whole frame chain in submission order. A target's
    /// first pass loads the image earlier frames left in it,
    /// clearing only a new image - transparent black for an
    /// intermediate image, `clear` for the image the frame finally
    /// presents -
    /// and a later pass into that exact target again composes onto
    /// the image already there. Depth and stencil clear per scene
    /// unless the scene's hand-off bits say otherwise, as on the
    /// wgpu chain: a FORCE_STORE pass leaves its depth-stencil
    /// retained under its depth address and extent, visible to a
    /// FORCE_LOAD pass later in the same chain and committed
    /// across frames only when the whole chain drew, and a load
    /// with nothing retained starts cleared. A colour write and
    /// a depth store retire older retained surfaces of the
    /// other kind their guest ranges overlap, within the chain
    /// and at commit alike, so a later pass never loads a
    /// surface an earlier write replaced. A pass sampling an
    /// earlier target by its guest address samples its
    /// retained GPU image where the descriptor is exact, and
    /// otherwise the overlay of the live surfaces in pass
    /// order - a later surface overwrites its tight rows,
    /// earlier bytes remain elsewhere - never the stale
    /// guest bytes, and a pass
    /// sampling an earlier depth or
    /// stencil plane by its exact descriptor samples that
    /// surface converted to the declared format: the writer
    /// retains its depth-stencil for the chain when a later
    /// pass names it, stored or not, and a surface an earlier
    /// frame stored answers a sample in this one. The chain is
    /// strict: named targets, no empty pass, no inexact plane
    /// sample, and every scene eligible whole, or nothing is
    /// handed back. One entry per scene is returned, so a
    /// composed target appears once per pass into it; only its
    /// latest entry is its final image.
    pub fn draw_chain(
        &mut self,
        device: &Device,
        scenes: &[RenderScene],
        clear: [f32; 4],
        depth_writeback_texels: u32,
    ) -> Result<GxmChainOutcome, VulkanError> {
        {
            let device_handle = self.state.device.clone();
            let mut destroy_colour =
                colour_recycler(&mut self.colour_pool, device_handle);
            self.state.retained.begin_frame(&mut destroy_colour);
        }
        self.begin_depth_frame();
        // A pass with no target, an unnamed target or no
        // effective draw leaves its surface untouched on
        // hardware; skipping it is exact, as on the wgpu
        // chain, where a measured title's every frame opens
        // with such a pass. The presented pass must draw.
        let draws = |scene: &RenderScene| {
            scene.target.as_ref().is_some_and(|target| {
                target.data_addr != 0
                    && scene_draws_anything(scene, target.width, target.height)
            })
        };
        // Borrow the chain as captured when every pass draws;
        // cloning every scene's draw list per frame was pure
        // CPU. Only a chain with a skipped pass pays the copy.
        let named = scenes;
        let filtered: Vec<RenderScene>;
        let scenes: &[RenderScene] = if scenes.iter().all(&draws) {
            scenes
        } else {
            filtered = scenes.iter().filter(|scene| draws(scene)).cloned().collect();
            &filtered
        };
        if scenes.is_empty() || !named.last().is_some_and(&draws) {
            self.invalidate_chain(named);
            return Ok(GxmChainOutcome::Ineligible(IneligibleReason::ChainShape));
        }
        if let Err(reason) = chain_shape(scenes) {
            self.invalidate_chain(scenes);
            return Ok(GxmChainOutcome::Ineligible(reason));
        }
        let final_addr = scenes
            .last()
            .and_then(|scene| scene.target.as_ref())
            .map(|target| target.data_addr);
        let mut targets: Vec<GxmChainTarget> = Vec::with_capacity(scenes.len());
        // The chain's live surfaces, GPU-resident: a depth
        // store overlapping one ends its standing without
        // removing it from the outcome.
        let mut live: Vec<LiveColour> = Vec::with_capacity(scenes.len());
        let mut ranges: Vec<(u32, u64)> = Vec::with_capacity(scenes.len());
        // Which passes a later pass samples the depth or
        // stencil of, by exact descriptor: the writer retains
        // its surface for the chain even when the guest never
        // stores it.
        let retain_depth: Vec<bool> = scenes
            .iter()
            .enumerate()
            .map(|(index, scene)| {
                scenes[index + 1..].iter().any(|later| {
                    later
                        .draws
                        .iter()
                        .filter_map(|draw| draw.gxp.as_ref())
                        .flat_map(|gxp| gxp.textures.iter().chain(gxp.vertex_textures.iter()))
                        .any(|bound| exact_depth_sample(&bound.tex, scene).is_some())
                })
            })
            .collect();
        // Only the final picture and small writebacks cross
        // to the CPU; every surface a later pass or frame
        // reads retains on the GPU instead.
        let readbacks = chain_readbacks(scenes, depth_writeback_texels);
        let retains = chain_retains(scenes);
        // Passes submitted but not yet waited, by target
        // index: passes queue back to back and their fences
        // wait together at the chain's end or the first
        // bookkeeping dependency, instead of stalling the
        // CPU on every pass in turn. Composition and exact
        // samples queue behind their writer on the GPU.
        let mut flights: Vec<(usize, InFlight)> = Vec::new();
        for (index, scene) in scenes.iter().enumerate() {
            if self.chain_must_drain(scene, &live, &flights)
                && let Err(error) =
                    self.drain_flights(device, &mut flights, &mut targets, &mut live)
            {
                self.recycle_live(&mut live);
                self.invalidate_chain(scenes);
                return Err(error);
            }
            let materialize = |colour: ColourRef| Self::read_colour_image(device, colour);
            let (substituted, direct) = match substitute_rendered(
                scene,
                &mut live,
                &mut self.state.retained,
                &materialize,
            ) {
                Ok(pair) => pair,
                Err(PlanError::Ineligible(reason)) => {
                    // Earlier passes finish first before the
                    // chain invalidates whole.
                    if let Err(error) =
                        self.drain_flights(device, &mut flights, &mut targets, &mut live)
                    {
                        self.recycle_live(&mut live);
                        self.invalidate_chain(scenes);
                        return Err(error);
                    }
                    self.recycle_live(&mut live);
                    self.invalidate_chain(scenes);
                    return Ok(GxmChainOutcome::Ineligible(reason));
                }
                Err(PlanError::Vulkan(error)) => {
                    let _ =
                        self.drain_flights(device, &mut flights, &mut targets, &mut live);
                    self.recycle_live(&mut live);
                    self.invalidate_chain(scenes);
                    return Err(error);
                }
            };
            let target = scene.target.as_ref().expect("chain shape checked");
            // Composition loads the target's latest image; a
            // first pass loads the image earlier frames left
            // in this exact target, clearing only when it is
            // new - the tiler loads the surface at scene
            // begin, and a title that wants a clear draws
            // one. The clear-every-frame knob gates
            // intermediates only: the presented image loads
            // across frames regardless.
            let is_final = Some(target.data_addr) == final_addr;
            let start = match self.chain_start(
                device,
                target,
                &mut live,
                if is_final { clear } else { [0.0, 0.0, 0.0, 0.0] },
                !is_final && crate::gpu_state::rtt_clear_every_frame(),
            ) {
                Ok(start) => start,
                Err(error) => {
                    let _ =
                        self.drain_flights(device, &mut flights, &mut targets, &mut live);
                    self.recycle_live(&mut live);
                    self.invalidate_chain(scenes);
                    return Err(error);
                }
            };
            let intent = PassIntent {
                retain_depth_sample: retain_depth[index],
                readback: readbacks[index],
                retain_colour: retains[index],
            };
            match self.submit_scene_from(device, &substituted, start, intent, &direct) {
                Ok(Ok(flight)) => {
                    let target = scene.target.as_ref().expect("chain shape checked");
                    targets.push(GxmChainTarget {
                        data_addr: target.data_addr,
                        width: target.width,
                        height: target.height,
                        stride_px: target.stride_px,
                        format: target.format,
                        gamma: target.gamma,
                        // Filled by `drain_flights` where this
                        // pass reads back; empty where its
                        // colour stayed on the GPU.
                        rgba: Arc::from(&[][..]),
                        depth_writeback: None,
                    });
                    let mut slot = LiveColour::new(TargetSurface::from(target));
                    slot.gpu = flight.colour_ref;
                    live.push(slot);
                    flights.push((index, flight));
                    ranges.push((
                        target.data_addr,
                        surface_bytes(
                            target.stride_px,
                            target.width,
                            target.height,
                            target.format,
                        ),
                    ));
                    // This pass's depth store is the later
                    // write over any colour image it overlaps,
                    // its own included: none of them is the
                    // surface a later pass composes onto or
                    // samples.
                    if let Some((addr, range)) =
                        depth_store_range(scene, crate::gpu_state::zls_on())
                    {
                        let mut standing: Vec<bool> =
                            live.iter().map(|slot| slot.standing).collect();
                        mark_superseded(&ranges, &mut standing, addr, range);
                        // The store writes the stencil plane too.
                        mark_superseded(
                            &ranges,
                            &mut standing,
                            scene.stencil_addr,
                            (target.width as u64).saturating_mul(target.height as u64),
                        );
                        for (slot, standing) in live.iter_mut().zip(standing) {
                            slot.standing = standing;
                        }
                    }
                }
                Ok(Err(reason)) => {
                    if let Err(error) =
                        self.drain_flights(device, &mut flights, &mut targets, &mut live)
                    {
                        self.recycle_live(&mut live);
                        self.invalidate_chain(scenes);
                        return Err(error);
                    }
                    self.recycle_live(&mut live);
                    self.invalidate_chain(scenes);
                    return Ok(GxmChainOutcome::Ineligible(reason));
                }
                Err(error) => {
                    let _ =
                        self.drain_flights(device, &mut flights, &mut targets, &mut live);
                    self.recycle_live(&mut live);
                    self.invalidate_chain(scenes);
                    return Err(error);
                }
            }
        }
        if let Err(error) =
            self.drain_flights(device, &mut flights, &mut targets, &mut live)
        {
            self.recycle_live(&mut live);
            self.invalidate_chain(scenes);
            return Err(error);
        }
        // Stored depth-stencil small enough for a CPU reader
        // is read back for guest memory before anything
        // commits, latest store only: a later pass writing
        // colour or depth over either plane is the surface's
        // final contents, not this store. Reading first means
        // the retained cap can never evict the surface under
        // the readback, and a readback error invalidates the
        // chain like any other.
        let zls_on = crate::gpu_state::zls_on();
        for index in 0..scenes.len() {
            let Some(plan) = depth_writeback_plan(&scenes[index], zls_on, depth_writeback_texels)
            else {
                continue;
            };
            if depth_writeback_superseded(&scenes[index + 1..], zls_on, &plan) {
                continue;
            }
            match self.read_depth_writeback(device, plan) {
                Ok(writeback) => targets[index].depth_writeback = writeback,
                Err(error) => {
                    self.recycle_live(&mut live);
                    self.invalidate_chain(scenes);
                    return Err(error);
                }
            }
        }
        // The whole chain drew: only now do its standing
        // images become the retained surfaces, in pass order
        // so a composed target's latest image is the one kept
        // and cap eviction can never fire under a live frame.
        // An image a depth store superseded is not recorded
        // even when a later colour write retired that store
        // before commit: recording it would resurrect colour
        // the depth write already replaced. Each record
        // retires committed depth its target overwrites; the
        // depth commit behind them retires retained colour
        // in turn, so the later write of the two kinds is
        // the one retained.
        let destroy_device = self.state.device.clone();
        let mut destroy = |image: DepthImage| image.destroy(&destroy_device);
        let mut destroy_colour =
            colour_recycler(&mut self.colour_pool, destroy_device.clone());
        for ((scene, drawn), slot) in scenes.iter().zip(&targets).zip(&mut live) {
            if !slot.standing {
                if let Some(image) = slot.owned.take() {
                    destroy_colour(image);
                }
                continue;
            }
            let target = scene.target.as_ref().expect("chain shape checked");
            let cpu = slot.cpu.clone().or_else(|| {
                (!drawn.rgba.is_empty()).then(|| drawn.rgba.clone())
            });
            let bytes = ColourKind::of(target).readback_size(target.width, target.height)
                as usize;
            debug_assert!(slot.owned.is_some() || cpu.is_some());
            record_colour(
                &mut self.state.retained,
                &mut self.state.depth,
                retained_key(target),
                slot.owned.take(),
                cpu,
                bytes,
                &mut destroy,
                &mut destroy_colour,
            );
        }
        drop(destroy_colour);
        self.commit_pending_depth();
        Ok(GxmChainOutcome::Drawn(targets))
    }

    /// The colour start of one chain pass: the latest live
    /// image of its exact target, the retained image an
    /// earlier frame left there, or a clear. GPU images seed
    /// on the GPU; an F11F11F10 surface seeds from
    /// materialised bytes, whose alpha lane is exact.
    fn chain_start(
        &mut self,
        device: &Device,
        target: &RttTarget,
        live: &mut [LiveColour],
        clear: [f32; 4],
        clear_every_frame: bool,
    ) -> Result<ColourStart, VulkanError> {
        if let Some(slot) = live.iter_mut().rev().find(|slot| {
            slot.standing
                && slot.surface.addr == target.data_addr
                && slot.surface.width == target.width
                && slot.surface.height == target.height
                && slot.surface.stride_px == target.stride_px
                && slot.surface.format == target.format
                && slot.surface.gamma == target.gamma
        }) {
            if alpha_not_stored(target.format) {
                if slot.cpu.is_none()
                    && let Some(gpu) = slot.gpu
                {
                    slot.cpu = Some(Self::read_colour_image(device, gpu)?);
                }
                if let Some(cpu) = &slot.cpu {
                    return Ok(ColourStart::LoadCpu(cpu.clone()));
                }
            } else if let Some(gpu) = slot.gpu {
                return Ok(ColourStart::LoadGpu(gpu));
            } else if let Some(cpu) = &slot.cpu {
                return Ok(ColourStart::LoadCpu(cpu.clone()));
            }
            debug_assert!(false, "a composing surface retained its image");
            return Ok(ColourStart::Clear(clear));
        }
        // Raw64 clears every frame: no cross-frame
        // accumulation of register words.
        if ColourKind::of(target) == ColourKind::Raw64 {
            return Ok(ColourStart::Clear([0.0; 4]));
        }
        if alpha_not_stored(target.format) && !clear_every_frame {
            let key = retained_key(target);
            if let Some(entry) = self.state.retained.images.get_mut(&key)
                && entry.cpu.is_none()
                && let Some(gpu) = entry.reference(key)
            {
                entry.cpu = Some(Self::read_colour_image(device, gpu)?);
            }
        }
        Ok(self
            .state
            .retained
            .start(retained_key(target), clear, clear_every_frame))
    }

    /// Recycle every live image a refused or failed chain
    /// still owns. Callers drained the flights first, so
    /// nothing submitted names them.
    fn recycle_live(&mut self, live: &mut [LiveColour]) {
        let device = self.state.device.clone();
        for slot in live {
            if let Some(image) = slot.owned.take() {
                recycle_colour(&mut self.colour_pool, &device, image);
            }
        }
    }

    /// A refused chain is drawn whole by the software chain, so
    /// every surface it names stops being what this renderer
    /// retained under it: its colour targets, its depth and
    /// split-load surfaces and its stencil plane, each
    /// invalidating retained colour and depth alike, and its
    /// staged depth stores are discarded uncommitted.
    fn invalidate_chain(&mut self, scenes: &[RenderScene]) {
        let device = self.state.device.clone();
        let mut destroy = |image: DepthImage| image.destroy(&device);
        let mut destroy_colour = colour_recycler(&mut self.colour_pool, device.clone());
        self.state.pending_depth.discard(&mut destroy);
        self.state.sampled_depth.discard(&mut destroy);
        for scene in scenes {
            if let Some(target) = &scene.target {
                self.state.retained.invalidate(target, &mut destroy_colour);
                let range =
                    surface_bytes(target.stride_px, target.width, target.height, target.format);
                self.state
                    .depth
                    .invalidate_range(target.data_addr, range, &mut destroy);
            }
            // The depth surfaces at the target's extent, or the
            // extent a depth-only pass rasterised at.
            let (width, height) = scene
                .target
                .as_ref()
                .map(|target| (target.width, target.height))
                .or(scene.depth_extent)
                .unwrap_or((1, 1));
            let texels = (width as u64).saturating_mul(height as u64);
            for (addr, range) in [
                (scene.depth_addr, texels.saturating_mul(4)),
                (scene.depth_load_addr, texels.saturating_mul(4)),
                (scene.stencil_addr, texels),
            ] {
                if addr != 0 {
                    self.state
                        .retained
                        .invalidate_range(addr, range, &mut destroy_colour);
                    self.state.depth.invalidate_range(addr, range, &mut destroy);
                }
            }
        }
    }

    /// The offscreen render pass for `depth_format` at `samples`
    /// and one colour/depth start and depth end, created on
    /// first use. Colour clears or loads and stores; a
    /// multisampled colour attachment instead discards its
    /// samples and resolves into the single-sample image the
    /// caller reads back, and a composition load seeds its
    /// samples inside the pass, so its load variant is the
    /// clear one. Depth-stencil clears or loads the retained
    /// surface the load copy seeded, and stores only when the
    /// store copy follows. Every attachment is left in
    /// attachment layout for the caller's barriers (the
    /// readback and the depth store copy in `execute`), and a
    /// loaded attachment arrives in that layout from its
    /// seeding copy's barrier.
    fn render_pass(
        &mut self,
        device: &Device,
        depth_format: vk::Format,
        colour: ColourKind,
        samples: u32,
        load_colour: bool,
        load_depth: bool,
        store_depth: bool,
    ) -> Result<vk::RenderPass, VulkanError> {
        self.render_pass_preserving(
            device,
            depth_format,
            colour,
            samples,
            load_colour,
            load_depth,
            store_depth,
            false,
        )
    }

    /// [`Self::render_pass`], optionally storing every
    /// attachment at the pass end: a destination-read split
    /// ends and resumes the pass, so the multisampled colour
    /// samples and the depth-stencil surface must survive the
    /// boundary exactly, where an ordinary pass discards what
    /// nothing later reads.
    #[allow(clippy::too_many_arguments)]
    fn render_pass_preserving(
        &mut self,
        device: &Device,
        depth_format: vk::Format,
        colour: ColourKind,
        samples: u32,
        load_colour: bool,
        load_depth: bool,
        store_depth: bool,
        preserve: bool,
    ) -> Result<vk::RenderPass, VulkanError> {
        let variant = [
            load_colour as usize,
            load_depth as usize,
            store_depth as usize,
            preserve as usize,
        ];
        // The clear variant is the set's anchor: pipelines are
        // planned against it, so it exists before another variant
        // joins it.
        if variant != [0, 0, 0, 0]
            && !self.state.render_passes.iter().any(|passes| {
                passes.depth_format == depth_format
                    && passes.colour == colour
                    && passes.samples == samples
            })
        {
            self.render_pass(device, depth_format, colour, samples, false, false, false)?;
        }
        if let Some(pass) = self
            .state
            .render_passes
            .iter()
            .find(|passes| {
                passes.depth_format == depth_format
                    && passes.colour == colour
                    && passes.samples == samples
            })
            .and_then(|passes| passes.passes[variant[0]][variant[1]][variant[2]][variant[3]])
        {
            return Ok(pass);
        }
        let d = device.handle();
        let load_or_clear = |load: bool| {
            if load {
                vk::AttachmentLoadOp::LOAD
            } else {
                vk::AttachmentLoadOp::CLEAR
            }
        };
        let multisampled = samples > 1;
        let mut attachments = vec![
            vk::AttachmentDescription::default()
                .format(colour.format())
                .samples(sample_flags(samples))
                .load_op(load_or_clear(load_colour))
                .store_op(if multisampled && !preserve {
                    vk::AttachmentStoreOp::DONT_CARE
                } else {
                    vk::AttachmentStoreOp::STORE
                })
                .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                .initial_layout(if load_colour {
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
                } else {
                    vk::ImageLayout::UNDEFINED
                })
                .final_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL),
            vk::AttachmentDescription::default()
                .format(depth_format)
                .samples(sample_flags(samples))
                .load_op(load_or_clear(load_depth))
                .store_op(if store_depth || preserve {
                    vk::AttachmentStoreOp::STORE
                } else {
                    vk::AttachmentStoreOp::DONT_CARE
                })
                .stencil_load_op(load_or_clear(load_depth))
                .stencil_store_op(if store_depth || preserve {
                    vk::AttachmentStoreOp::STORE
                } else {
                    vk::AttachmentStoreOp::DONT_CARE
                })
                .initial_layout(if load_depth {
                    vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
                } else {
                    vk::ImageLayout::UNDEFINED
                })
                .final_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
        ];
        if multisampled {
            // The resolve target: the retained single-sample
            // image. The resolve overwrites every texel, so
            // nothing loads into it; it is stored and left in
            // attachment layout for the readback barrier.
            attachments.push(
                vk::AttachmentDescription::default()
                    .format(colour.format())
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .load_op(vk::AttachmentLoadOp::DONT_CARE)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                    .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                    .initial_layout(vk::ImageLayout::UNDEFINED)
                    .final_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL),
            );
        }
        let colour_refs = [vk::AttachmentReference::default()
            .attachment(0)
            .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
        let resolve_refs = [vk::AttachmentReference::default()
            .attachment(2)
            .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
        let depth_ref = vk::AttachmentReference::default()
            .attachment(1)
            .layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
        let mut subpass = vk::SubpassDescription::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .color_attachments(&colour_refs)
            .depth_stencil_attachment(&depth_ref);
        if multisampled {
            subpass = subpass.resolve_attachments(&resolve_refs);
        }
        let subpasses = [subpass];
        // Entry: texture uploads (fragment reads), the seeding
        // copies (transfer writes) and any earlier use of the
        // attachments must finish before the loads, clears and
        // draws. Exit: the colour and depth-stencil writes must
        // be visible to whatever reads them next, the readback
        // and store copies' transfer reads included - the depth
        // store copy reads exactly what the fragment tests wrote.
        let dependencies = [
            vk::SubpassDependency::default()
                .src_subpass(vk::SUBPASS_EXTERNAL)
                .dst_subpass(0)
                .src_stage_mask(
                    vk::PipelineStageFlags::FRAGMENT_SHADER
                        | vk::PipelineStageFlags::TRANSFER
                        | vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                        | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                        | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
                )
                .dst_stage_mask(
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                        | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                        | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
                )
                .src_access_mask(
                    vk::AccessFlags::SHADER_READ
                        | vk::AccessFlags::TRANSFER_WRITE
                        | vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                        | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
                )
                .dst_access_mask(
                    vk::AccessFlags::COLOR_ATTACHMENT_READ
                        | vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                        | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                        | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
                ),
            vk::SubpassDependency::default()
                .src_subpass(0)
                .dst_subpass(vk::SUBPASS_EXTERNAL)
                .src_stage_mask(
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                        | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                        | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
                )
                .dst_stage_mask(
                    vk::PipelineStageFlags::TRANSFER | vk::PipelineStageFlags::FRAGMENT_SHADER,
                )
                .src_access_mask(
                    vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                        | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
                )
                .dst_access_mask(vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::SHADER_READ),
        ];
        let pass_info = vk::RenderPassCreateInfo::default()
            .attachments(&attachments)
            .subpasses(&subpasses)
            .dependencies(&dependencies);
        // SAFETY: pass_info and everything it borrows outlive the call.
        let pass = unsafe { d.create_render_pass(&pass_info, None) }?;
        let index = match self.state.render_passes.iter().position(|passes| {
            passes.depth_format == depth_format
                && passes.colour == colour
                && passes.samples == samples
        }) {
            Some(index) => index,
            None => {
                self.state.render_passes.push(RenderPasses {
                    depth_format,
                    colour,
                    samples,
                    passes: [[[[None; 2]; 2]; 2]; 2],
                });
                self.state.render_passes.len() - 1
            }
        };
        let passes = &mut self.state.render_passes[index];
        debug_assert!(
            passes.passes[variant[0]][variant[1]][variant[2]][variant[3]].is_none()
        );
        passes.passes[variant[0]][variant[1]][variant[2]][variant[3]] = Some(pass);
        Ok(pass)
    }

    fn sampler(&mut self, device: &Device, key: SamplerKey) -> PlanResult<vk::Sampler> {
        if let Some(sampler) = self.state.samplers.get(&key) {
            return Ok(*sampler);
        }
        if self.state.samplers.len() >= 256 {
            return refuse(IneligibleReason::ResourceLimit);
        }
        let filter = |linear: bool| {
            if linear {
                vk::Filter::LINEAR
            } else {
                vk::Filter::NEAREST
            }
        };
        let info = vk::SamplerCreateInfo::default()
            .mag_filter(filter(key.mag_linear))
            .min_filter(filter(key.min_linear))
            .mipmap_mode(if key.mip_linear {
                vk::SamplerMipmapMode::LINEAR
            } else {
                vk::SamplerMipmapMode::NEAREST
            })
            .address_mode_u(address_mode(key.addr_u).ok_or_else(|| {
                note_refusal(IneligibleReason::SamplerState,
                    format!("addr modes {} {}", key.addr_u, key.addr_v),
                );
                IneligibleReason::SamplerState
            })?)
            .address_mode_v(address_mode(key.addr_v).ok_or_else(|| {
                note_refusal(IneligibleReason::SamplerState,
                    format!("addr modes {} {}", key.addr_u, key.addr_v),
                );
                IneligibleReason::SamplerState
            })?)
            .address_mode_w(vk::SamplerAddressMode::REPEAT)
            .mip_lod_bias(0.0)
            .min_lod(key.lod_min as f32)
            .max_lod(f32::from_bits(key.max_lod_bits))
            .border_color(vk::BorderColor::FLOAT_TRANSPARENT_BLACK);
        // SAFETY: info outlives the call.
        let sampler =
            unsafe { device.handle().create_sampler(&info, None) }.map_err(VulkanError::from)?;
        self.state.samplers.insert(key, sampler);
        Ok(sampler)
    }
    /// The cached composition-seed pipeline for one sample
    /// count and depth format, creating it against
    /// `render_pass` on a miss. Creation failure frees exactly
    /// what was made.
    fn seed_pipeline(
        &mut self,
        device: &Device,
        samples: u32,
        depth_format: vk::Format,
        colour: ColourKind,
        render_pass: vk::RenderPass,
    ) -> Result<usize, VulkanError> {
        if let Some(index) = self.state.seed_pipelines.iter().position(|seed| {
            seed.samples == samples && seed.depth_format == depth_format && seed.colour == colour
        }) {
            return Ok(index);
        }
        // The retained texel, loaded exactly: no filtering can
        // invent a colour the retained image does not hold.
        let (tex_ty, out_ty, load) = if colour == ColourKind::Raw64 {
            (
                "texture_2d<u32>",
                "vec2<u32>",
                "textureLoad(seed_tex, vec2<i32>(pos.xy), 0).xy",
            )
        } else {
            (
                "texture_2d<f32>",
                "vec4<f32>",
                "textureLoad(seed_tex, vec2<i32>(pos.xy), 0)",
            )
        };
        let words = wgsl_to_spirv(&format!(
            "@group(0) @binding(0) var seed_tex: {tex_ty};
             @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {{
                 let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
                 return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
             }}
             @fragment fn fs(@builtin(position) pos: vec4<f32>) -> @location(0) {out_ty} {{
                 return {load};
             }}"
        ))?;
        let d = device.handle().clone();
        let mut set_layout = vk::DescriptorSetLayout::null();
        let mut module = vk::ShaderModule::null();
        let mut layout = vk::PipelineLayout::null();
        let built = (|| -> Result<vk::Pipeline, VulkanError> {
            set_layout = descriptor_layout(
                &d,
                &[(
                    0,
                    vk::DescriptorType::SAMPLED_IMAGE,
                    vk::ShaderStageFlags::FRAGMENT,
                )],
            )?;
            let module_info = vk::ShaderModuleCreateInfo::default().code(&words);
            // SAFETY: module_info and the words it borrows outlive the call.
            module = unsafe { d.create_shader_module(&module_info, None) }?;
            let set_layouts = [set_layout];
            let layout_info = vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts);
            // SAFETY: layout_info and the layouts it borrows outlive the call.
            layout = unsafe { d.create_pipeline_layout(&layout_info, None) }?;
            let stages = [
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::VERTEX)
                    .module(module)
                    .name(c"vs"),
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::FRAGMENT)
                    .module(module)
                    .name(c"fs"),
            ];
            let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
            let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
                .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
            let viewport_state = vk::PipelineViewportStateCreateInfo::default()
                .viewport_count(1)
                .scissor_count(1);
            let rasterizer = vk::PipelineRasterizationStateCreateInfo::default()
                .polygon_mode(vk::PolygonMode::FILL)
                .cull_mode(vk::CullModeFlags::NONE)
                .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
                .line_width(1.0);
            // One fragment per pixel writes every covered
            // sample, which is the seed: each sample starts
            // from the retained texel, not from a share of it.
            let multisample = vk::PipelineMultisampleStateCreateInfo::default()
                .rasterization_samples(sample_flags(samples));
            let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
                .depth_test_enable(false)
                .depth_write_enable(false)
                .stencil_test_enable(false);
            let blend_attachments = [vk::PipelineColorBlendAttachmentState::default()
                .blend_enable(false)
                .color_write_mask(vk::ColorComponentFlags::RGBA)];
            let blend =
                vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_attachments);
            let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
            let dynamic =
                vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);
            let pipeline_info = vk::GraphicsPipelineCreateInfo::default()
                .stages(&stages)
                .vertex_input_state(&vertex_input)
                .input_assembly_state(&input_assembly)
                .viewport_state(&viewport_state)
                .rasterization_state(&rasterizer)
                .multisample_state(&multisample)
                .depth_stencil_state(&depth_stencil)
                .color_blend_state(&blend)
                .dynamic_state(&dynamic)
                .layout(layout)
                .render_pass(render_pass)
                .subpass(0);
            // SAFETY: pipeline_info and everything it borrows
            // outlive the call; the pass is the scene's own.
            let pipelines = unsafe {
                d.create_graphics_pipelines(self.state.pipeline_cache, &[pipeline_info], None)
            }
            .map_err(|(_, e)| VulkanError::from(e))?;
            Ok(pipelines[0])
        })();
        match built {
            Ok(pipeline) => {
                self.state.seed_pipelines.push(CachedSeed {
                    samples,
                    depth_format,
                    colour,
                    set_layout,
                    module,
                    layout,
                    pipeline,
                });
                Ok(self.state.seed_pipelines.len() - 1)
            }
            Err(error) => {
                // SAFETY: creation failed partway; nothing was
                // submitted naming these handles.
                unsafe {
                    if layout != vk::PipelineLayout::null() {
                        d.destroy_pipeline_layout(layout, None);
                    }
                    if module != vk::ShaderModule::null() {
                        d.destroy_shader_module(module, None);
                    }
                    if set_layout != vk::DescriptorSetLayout::null() {
                        d.destroy_descriptor_set_layout(set_layout, None);
                    }
                }
                Err(error)
            }
        }
    }
}

/// Descriptor layout for one set: uniform bindings and sampled-image /
/// sampler pairs exactly as the linked module declares them. Empty
/// groups still get an (empty) layout, so set numbers never shift.
fn descriptor_layout(
    device: &ash::Device,
    bindings: &[(u32, vk::DescriptorType, vk::ShaderStageFlags)],
) -> Result<vk::DescriptorSetLayout, VulkanError> {
    let entries: Vec<vk::DescriptorSetLayoutBinding> = bindings
        .iter()
        .map(|(binding, ty, stages)| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(*binding)
                .descriptor_type(*ty)
                .descriptor_count(1)
                .stage_flags(*stages)
        })
        .collect();
    let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&entries);
    // SAFETY: info and its entries outlive the call.
    Ok(unsafe { device.create_descriptor_set_layout(&info, None) }?)
}

impl GxmSceneRenderer {
    /// The cached pipeline for `key`, creating it from the linked
    /// module on a miss. Creation failure frees exactly what was made.
    fn pipeline(
        &mut self,
        device: &Device,
        key: PipelineKey,
        linked: &vitars_shader::LinkedProgram,
        gxp: &GxpRecompile,
        render_pass: vk::RenderPass,
    ) -> PlanResult<usize> {
        if let Some(index) = self.state.pipelines.iter().position(|p| p.key == key) {
            return Ok(index);
        }
        if self.state.pipelines.len() >= 512 {
            return refuse(IneligibleReason::ResourceLimit);
        }
        // The clip fixup, spelled for Vulkan: the guest viewport depth
        // mapping, and clip Y negated against the positive-height
        // viewport (the wgpu path passes `yflip = false` because its
        // viewport already puts ndc +1 at the top; Vulkan's puts it at
        // the bottom, so the negation the guest's yScale sense needs
        // flips sign here). Depth clamping stays in the shader: the
        // depth-clamp feature is not enabled on this device.
        let wgsl = inject_clip_fixup(&linked.wgsl, ZFix::Viewport, true, false, None, true, true)
            .ok_or_else(|| refuse_err(IneligibleReason::ClipFixup))?;
        let wgsl = vitars_shader::wgsl::hoist_diagnostics(&wgsl);
        let words = wgsl_to_spirv(&wgsl).map_err(|_| refuse_err(IneligibleReason::LinkFailed))?;
        let d = device.handle().clone();

        let mut layouts = [vk::DescriptorSetLayout::null(); 4];
        let mut module = vk::ShaderModule::null();
        let mut layout = vk::PipelineLayout::null();
        let built = (|| -> PlanResult<vk::Pipeline> {
            let uniform = vk::DescriptorType::UNIFORM_BUFFER;
            let vertex = vk::ShaderStageFlags::VERTEX;
            let fragment = vk::ShaderStageFlags::FRAGMENT;
            // Set 0/1: the stage's SA uniform at binding 0 when
            // it has lanes, its memory window at binding 1 when
            // its program loads guest memory, uniform or storage
            // as the linked module declared it.
            let stage_bindings = |lanes: u32, window: Option<bool>, stage| {
                let mut bindings = Vec::with_capacity(2);
                if lanes > 0 {
                    bindings.push((0, uniform, stage));
                }
                if let Some(storage) = window {
                    bindings.push((
                        1,
                        if storage {
                            vk::DescriptorType::STORAGE_BUFFER
                } else {
                            uniform
                },
                        stage,
                    ));
                }
                bindings
            };
            layouts[0] = descriptor_layout(
                &d,
                &stage_bindings(key.vsa_lanes, key.mem_windows[0], vertex))?;
            layouts[1] = descriptor_layout(
                &d,
                &stage_bindings(key.fsa_lanes, key.mem_windows[1], fragment))?;
            let mut sampler_bindings = Vec::with_capacity((key.sampler_units.len() + key.vertex_sampler_units.len()) * 2);
            for i in 0..key.sampler_units.len() as u32 {
                sampler_bindings.push((i * 2, vk::DescriptorType::SAMPLED_IMAGE, fragment));
                sampler_bindings.push((i * 2 + 1, vk::DescriptorType::SAMPLER, fragment));
            }
            let vertex_base = key.sampler_units.len() as u32 * 2;
            for i in 0..key.vertex_sampler_units.len() as u32 {
                sampler_bindings.push((
                    vertex_base + i * 2,
                    vk::DescriptorType::SAMPLED_IMAGE,
                    vertex,
                ));
                sampler_bindings.push((
                    vertex_base + i * 2 + 1,
                    vk::DescriptorType::SAMPLER,
                    vertex));
            }
            layouts[2] = descriptor_layout(&d, &sampler_bindings)?;
            let mut depth_bindings = vec![(0, uniform, vertex | fragment)];
            if key.needs_dest {
                depth_bindings.push((1, vk::DescriptorType::SAMPLED_IMAGE, fragment));
            }
            layouts[3] = descriptor_layout(&d, &depth_bindings)?;

            let module_info = vk::ShaderModuleCreateInfo::default().code(&words);
            // SAFETY: module_info and the words it borrows outlive the call.
            module =
                unsafe { d.create_shader_module(&module_info, None) }.map_err(VulkanError::from)?;
            let layout_info = vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts);
            // SAFETY: layout_info and the layouts it borrows outlive the call.
            layout = unsafe { d.create_pipeline_layout(&layout_info, None) }
                .map_err(VulkanError::from)?;

            let stages = [
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vertex)
                    .module(module)
                    .name(c"vs_main"),
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(fragment)
                    .module(module)
                    .name(c"fs_main"),
            ];
            // Every attribute repacks to vec4<f32>: the linked module
            // declares that type (no guest attribute spec was handed to
            // the link), so one format serves every layout.
            let stride = (key.vertex_layout.len() as u32 * 16).max(16);
            let vertex_bindings = [vk::VertexInputBindingDescription::default()
                .binding(0)
                .stride(stride)
                .input_rate(vk::VertexInputRate::VERTEX)];
            let vertex_attributes: Vec<vk::VertexInputAttributeDescription> = key
                .vertex_layout
                .iter()
                .enumerate()
                .map(|(i, (location, ..))| {
                    vk::VertexInputAttributeDescription::default()
                        .location(*location)
                        .binding(0)
                        .format(vk::Format::R32G32B32A32_SFLOAT)
                        .offset(i as u32 * 16)
                })
                .collect();
            let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
                .vertex_binding_descriptions(&vertex_bindings)
                .vertex_attribute_descriptions(&vertex_attributes);
            let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default().topology(
                match key.primitive {
                    // Lines, points and triangle edges rasterise
                    // as the wgpu chain spells them; the builder
                    // already expanded strips, fans and edges
                    // into the index list.
                    0x0400_0000 | 0x1400_0000 => vk::PrimitiveTopology::LINE_LIST,
                    0x0800_0000 => vk::PrimitiveTopology::POINT_LIST,
                    _ => vk::PrimitiveTopology::TRIANGLE_LIST,
                },
            );
            // Viewport, scissor and stencil reference are per-draw.
            let viewport_state = vk::PipelineViewportStateCreateInfo::default()
                .viewport_count(1)
                .scissor_count(1);
            let has_faces = !matches!(key.primitive, 0x0400_0000 | 0x0800_0000 | 0x1400_0000);
            let cull = if has_faces {
                cull_flags(gxp.cull_mode).ok_or_else(|| refuse_err(IneligibleReason::BlendState))?
            } else {
                vk::CullModeFlags::NONE
            };
            let rasterizer = vk::PipelineRasterizationStateCreateInfo::default()
                .polygon_mode(vk::PolygonMode::FILL)
                .cull_mode(cull)
                // CLOCKWISE front, so a framebuffer triangle classifies
                // here exactly as it does under wgpu's counter-clockwise
                // front with its Y-flipped viewport: the guest cull
                // mapping, the stencil faces and the shader's
                // front_facing all keep the measured wgpu sense.
                .front_face(vk::FrontFace::CLOCKWISE)
                // Guest (factor, units) spelled as the wgpu path
                // spells them: slope factor, constant factor.
                .depth_bias_enable(has_faces && gxp.depth_bias != (0, 0))
                .depth_bias_constant_factor(gxp.depth_bias.1 as f32)
                .depth_bias_slope_factor(gxp.depth_bias.0 as f32)
                .depth_bias_clamp(0.0)
                .line_width(1.0);
            // The guest's exact sample count, no alpha-to-coverage
            // and no per-sample shading: one fragment per pixel,
            // as on the wgpu path.
            let multisample = vk::PipelineMultisampleStateCreateInfo::default()
                .rasterization_samples(sample_flags(key.samples));
            let front = stencil_face(&gxp.stencil, 0);
            let back = if gxp.two_sided {
                stencil_face(&gxp.stencil, 7)
            } else {
                front
            };
            let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
                .depth_test_enable(true)
                .depth_write_enable(gxp.depth_write)
                .depth_compare_op(compare_op(gxp.depth_func >> 22))
                .stencil_test_enable(!stencil_is_default(&gxp.stencil, gxp.two_sided))
                .front(front)
                .back(back);
            let [
                _mask,
                color_func,
                alpha_func,
                color_src,
                color_dst,
                alpha_src,
                alpha_dst,
            ] = gxp.blend_state;
            let (cs, cd, co) = blend_component(color_func, color_src, color_dst)
                .ok_or_else(|| refuse_err(IneligibleReason::BlendState))?;
            let (asrc, adst, ao) = blend_component(alpha_func, alpha_src, alpha_dst)
                .ok_or_else(|| refuse_err(IneligibleReason::BlendState))?;
            // An ALU blend the linker recovered wins over the
            // guest blend info, as on the wgpu chain: the
            // shader emits only the source term.
            let (cs, cd, co, asrc, adst, ao) = match key.dest_blend {
                Some(blend) => {
                    let factor = |f: vitars_shader::module::BlendFactor| match f {
                        vitars_shader::module::BlendFactor::Zero => vk::BlendFactor::ZERO,
                        vitars_shader::module::BlendFactor::One => vk::BlendFactor::ONE,
                        vitars_shader::module::BlendFactor::Src => vk::BlendFactor::SRC_COLOR,
                        vitars_shader::module::BlendFactor::SrcAlpha => {
                            vk::BlendFactor::SRC_ALPHA
                        }
                        vitars_shader::module::BlendFactor::OneMinusSrcAlpha => {
                            vk::BlendFactor::ONE_MINUS_SRC_ALPHA
                        }
                    };
                    (
                        factor(blend.color.src),
                        factor(blend.color.dst),
                        vk::BlendOp::ADD,
                        factor(blend.alpha.src),
                        factor(blend.alpha.dst),
                        vk::BlendOp::ADD,
                    )
                }
                None => (cs, cd, co, asrc, adst, ao),
            };
            // Raw64 words cannot blend; alpha-single blends its
            // one channel by the guest alpha equation, with
            // destination alpha read as that channel.
            let (cs, cd, co, asrc, adst, ao) = if key.alpha_single {
                let red = |f: vk::BlendFactor| match f {
                    vk::BlendFactor::DST_ALPHA => vk::BlendFactor::DST_COLOR,
                    vk::BlendFactor::ONE_MINUS_DST_ALPHA => vk::BlendFactor::ONE_MINUS_DST_COLOR,
                    other => other,
                };
                (red(asrc), red(adst), ao, red(asrc), red(adst), ao)
            } else {
                (cs, cd, co, asrc, adst, ao)
            };
            let mask = if key.alpha_single {
                if gxp.fragment_program_enabled && gxp.blend_state[0] & 8 != 0 {
                    vk::ColorComponentFlags::R
                } else {
                    vk::ColorComponentFlags::empty()
                }
            } else {
                colour_write_mask(gxp.blend_state[0], gxp.fragment_program_enabled)
            };
            let blend_attachments = [vk::PipelineColorBlendAttachmentState::default()
                .blend_enable(key.colour != ColourKind::Raw64)
                .src_color_blend_factor(cs)
                .dst_color_blend_factor(cd)
                .color_blend_op(co)
                .src_alpha_blend_factor(asrc)
                .dst_alpha_blend_factor(adst)
                .alpha_blend_op(ao)
                .color_write_mask(mask)];
            let blend =
                vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_attachments);
            let dynamic_states = [
                vk::DynamicState::VIEWPORT,
                vk::DynamicState::SCISSOR,
                vk::DynamicState::STENCIL_REFERENCE,
            ];
            let dynamic =
                vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);
            let pipeline_info = vk::GraphicsPipelineCreateInfo::default()
                .stages(&stages)
                .vertex_input_state(&vertex_input)
                .input_assembly_state(&input_assembly)
                .viewport_state(&viewport_state)
                .rasterization_state(&rasterizer)
                .multisample_state(&multisample)
                .depth_stencil_state(&depth_stencil)
                .color_blend_state(&blend)
                .dynamic_state(&dynamic)
                .layout(layout)
                .render_pass(render_pass)
                .subpass(0);
            // SAFETY: pipeline_info and everything it borrows outlive
            // the call; the pass is the cached offscreen pass.
            let pipelines = unsafe {
                d.create_graphics_pipelines(self.state.pipeline_cache, &[pipeline_info], None)
            }
            .map_err(|(_, e)| VulkanError::from(e))?;
            Ok(pipelines[0])
        })();
        match built {
            Ok(pipeline) => {
                self.state.pipelines.push(CachedPipeline {
                    key,
                    layouts,
                    module,
                    layout,
                    pipeline,
                });
                Ok(self.state.pipelines.len() - 1)
            }
            Err(error) => {
                // SAFETY: nothing here was submitted; destroy exactly
                // what creation made, in reverse order.
                unsafe {
                    if layout != vk::PipelineLayout::null() {
                        d.destroy_pipeline_layout(layout, None);
                    }
                    if module != vk::ShaderModule::null() {
                        d.destroy_shader_module(module, None);
                    }
                    for set_layout in layouts {
                        if set_layout != vk::DescriptorSetLayout::null() {
                            d.destroy_descriptor_set_layout(set_layout, None);
                        }
                    }
                }
                Err(error)
            }
        }
    }
}

/// A draw's own index count: the GXP count when a shader pair is
/// present (the fixed-function count stays zero for shader draws in
/// the live builder), the fixed-function count otherwise.
fn effective_index_count(draw: &GxmDraw) -> u32 {
    draw.gxp
        .as_ref()
        .map_or(draw.index_count, |gxp| gxp.index_count)
}

/// Whether any draw in `scene` rasterises into a `width` x `height`
/// target: a scene with none is exactly its clear, which this
/// renderer never presents or writes back as a drawn target.
fn scene_draws_anything(scene: &RenderScene, width: u32, height: u32) -> bool {
    scene.draws.iter().any(|draw| {
        effective_index_count(draw) != 0
            && !draw
                .region_clip
                .rect_in(width, height)
                .is_some_and(|(_, _, w, h)| w == 0 || h == 0)
    })
}

/// The extent a scene's depth and stencil planes cover:
/// the depth extent it rasterised at, else its colour
/// target's.
fn plane_extent(scene: &RenderScene) -> (u32, u32) {
    scene
        .depth_extent
        .or_else(|| {
            scene
                .target
                .as_ref()
                .map(|target| (target.width, target.height))
        })
        .unwrap_or((1, 1))
}

/// The earlier surfaces an overlay judgement weighed, in
/// pass order with their standing, for a refusal log: the
/// latest claiming target alone no longer says why a
/// descriptor the overlay cannot cover refused.
fn overlay_summary(scenes: &[RenderScene], live: &[bool]) -> String {
    let surfaces: Vec<String> = scenes
        .iter()
        .zip(live)
        .filter_map(|(scene, live)| {
            scene.target.as_ref().map(|target| {
                format!(
                    "[{:#x} {}x{} stride {} format {:#x} gamma {} live {}]",
                    target.data_addr,
                    target.width,
                    target.height,
                    target.stride_px,
                    target.format,
                    target.gamma,
                    live
                )
            })
        })
        .collect();
    format!("[{}]", surfaces.join(" "))
}

/// Whether a chain's shape is one `draw_chain` carries exactly.
/// Per-scene eligibility stays with `plan_scene`; this is only what
/// sequencing the scenes adds: target identity, composition and
/// sampling an earlier pass.
fn chain_shape(scenes: &[RenderScene]) -> Result<(), IneligibleReason> {
    if scenes.is_empty() {
        return Err(refuse_err(IneligibleReason::NoTarget));
    }
    // Which earlier surfaces still stand as their address's
    // colour, as `draw_chain` marks them: a depth store
    // overlapping a surface ends its standing, and a sample
    // the overlay of the live surfaces cannot cover refuses
    // here rather than reading bytes a store replaced.
    let mut live: Vec<bool> = Vec::with_capacity(scenes.len());
    let mut ranges: Vec<(u32, u64)> = Vec::with_capacity(scenes.len());
    for (index, scene) in scenes.iter().enumerate() {
        let Some(target) = scene.target.as_ref() else {
            return Err(refuse_err(IneligibleReason::NoTarget));
        };
        // An unnamed target cannot be matched to its sampler or
        // written back. A pass with no effective draw leaves its
        // surface untouched on hardware, so clearing it here would
        // invent pixels - and writing that clear back would corrupt
        // guest memory.
        if target.data_addr == 0
            || !scene_draws_anything(scene, target.width, target.height)
        {
            return Err(refuse_err(IneligibleReason::ChainShape));
        }
        for earlier in &scenes[..index] {
            let Some(earlier_target) = earlier.target.as_ref() else {
                continue;
            };
            // Naming that exact surface again composes onto its
            // image; the sample state may differ, as the image a
            // composition seeds from is the resolved one either
            // way. Any other overlap - a sub-rectangle, the same
            // address at another extent, pitch or format, a shifted
            // tile - reinterprets the image, and the readback that
            // seeds a composition names one exact surface.
            if retained_key(target) == retained_key(earlier_target) {
                continue;
            }
            // Same address, extent and pitch under another
            // format is a new surface over the same bytes: it
            // clears (or loads its own retained image), never
            // composes onto the earlier kind's bytes.
            if target.data_addr == earlier_target.data_addr
                && target.width == earlier_target.width
                && target.height == earlier_target.height
                && target.stride_px == earlier_target.stride_px
            {
                continue;
            }
            if ranges_overlap(
                target.data_addr,
                surface_bytes(target.stride_px, target.width, target.height, target.format),
                earlier_target.data_addr,
                surface_bytes(
                    earlier_target.stride_px,
                    earlier_target.width,
                    earlier_target.height,
                    earlier_target.format,
                ),
            ) {
                return Err(refuse_err(IneligibleReason::ChainShape));
            }
        }
        for texture in scene
            .draws
            .iter()
            .filter_map(|draw| draw.gxp.as_ref())
            .flat_map(|gxp| gxp.textures.iter().chain(gxp.vertex_textures.iter()))
            .map(|bound| &bound.tex)
        {
            // An earlier surface claims this texture when its
            // priced range overlaps the texture's: the bytes
            // may be ones the GPU wrote and guest memory
            // never held, so a claim substitutes exactly or
            // refuses whole. Colour surfaces claim together,
            // as the overlay of the live ones in pass order -
            // a later pass reformatting an address overwrites
            // its tight rows and leaves the earlier bytes
            // elsewhere, which is the measured G-buffer
            // chain. A neighbouring surface the texture
            // merely sits beside claims it only through that
            // priced overlap; the overlay covering the
            // descriptor's tight rows is what answers it,
            // whichever pass wrote each byte.
            let texture_bytes = texture_guest_bytes(texture);
            let earlier = &scenes[..index];
            let plane_claim = |scene: &RenderScene| {
                let (plane_width, plane_height) = plane_extent(scene);
                let texels = (plane_width as u64).saturating_mul(plane_height as u64);
                ranges_overlap(
                    texture.data_addr,
                    texture_bytes,
                    scene.depth_addr,
                    texels.saturating_mul(4),
                ) || ranges_overlap(texture.data_addr, texture_bytes, scene.stencil_addr, texels)
            };
            // An exact depth or stencil plane sample is
            // served from the retained surface, converted to
            // the declared format, while no later pass wrote
            // over the descriptor's bytes: a later plane
            // claiming them, or a later colour surface whose
            // tight rows touch them. It is judged before the
            // colour overlay: a title allocates depth beside
            // colour, so the plane's address lies inside a
            // colour surface's range and a range match would
            // claim it for the colour image.
            let depth_exact = earlier
                .iter()
                .rposition(|scene| exact_depth_sample(texture, scene).is_some())
                .is_some_and(|at| {
                    earlier[at + 1..].iter().all(|later| {
                        !plane_claim(later)
                            && !later.target.as_ref().is_some_and(|target| {
                                surface_tight_intersects_descriptor(
                                    texture,
                                    &TargetSurface::from(target),
                                )
                            })
                    })
                });
            if depth_exact {
                continue;
            }
            let colour_claim = earlier.iter().rev().find_map(|scene| {
                scene.target.as_ref().filter(|target| {
                    ranges_overlap(
                        texture.data_addr,
                        texture_bytes,
                        target.data_addr,
                        surface_bytes(target.stride_px, target.width, target.height, target.format),
                    )
                })
            });
            let depth_claim = earlier.iter().rev().find(|scene| plane_claim(scene));
            if colour_claim.is_none() && depth_claim.is_none() {
                continue;
            }
            let live_surfaces: Vec<TargetSurface> = earlier
                .iter()
                .zip(&live)
                .filter(|(_, live)| **live)
                .filter_map(|(scene, _)| scene.target.as_ref().map(TargetSurface::from))
                .collect();
            // A depth or stencil plane whose bytes the
            // descriptor reads, and no later colour write
            // overwrote, is not the colour overlay's to
            // answer, however exactly it covers the rest.
            let plane_unoverwritten = earlier.iter().enumerate().any(|(at, scene)| {
                let (plane_width, plane_height) = plane_extent(scene);
                let texels = (plane_width as u64).saturating_mul(plane_height as u64);
                [
                    (scene.depth_addr, texels.saturating_mul(4)),
                    (scene.stencil_addr, texels),
                ]
                .into_iter()
                .any(|(addr, bytes)| {
                    descriptor_tight_intersects_range(texture, addr, bytes)
                        && !descriptor_range_covered_by_surfaces(
                            texture,
                            &earlier[at + 1..]
                                .iter()
                                .zip(&live[at + 1..])
                                .filter(|(_, live)| **live)
                                .filter_map(|(scene, _)| {
                                    scene.target.as_ref().map(TargetSurface::from)
                                })
                                .collect::<Vec<_>>(),
                            addr,
                            bytes,
                        )
                })
            });
            // A plane-shaped descriptor away from every live
            // colour base names a plane, and substitution
            // leaves it to the depth conversion: when its
            // tight rows touch live colour bytes it reads
            // those bytes, not a plane, so the chain refuses
            // rather than converting a surface they replaced.
            let plane_shaped_colour = depth_sample_shape(texture, false).is_some()
                && !live_surfaces
                    .iter()
                    .any(|surface| surface.addr == texture.data_addr)
                && live_surfaces
                    .iter()
                    .any(|surface| surface_tight_intersects_descriptor(texture, surface));
            if exact_overlay_sample(texture, &live_surfaces)
                && !plane_unoverwritten
                && !plane_shaped_colour
            {
                continue;
            }
            if let Some(scene) =
                depth_claim.filter(|_| colour_claim.is_none() || plane_unoverwritten)
            {
                let (plane_width, plane_height) = plane_extent(scene);
                note_texture_refusal(format!(
                    "chain depth overlap tex {:#x} {}x{} faces {} levels {} format {:#x} swizzle {:#x} row {} gamma {} unwritten {} texel {:?} earlier depth {:#x} stencil {:#x} target {:#x} {}x{}",
                    texture.data_addr,
                    texture.width,
                    texture.height,
                    texture.faces,
                    texture.levels,
                    texture.base_format,
                    texture.swizzle,
                    texture.row_bytes,
                    texture.gamma,
                    texture.guest_bytes_unwritten,
                    texture.texel,
                    scene.depth_addr,
                    scene.stencil_addr,
                    scene.target.as_ref().map_or(0, |t| t.data_addr),
                    plane_width,
                    plane_height
                ));
                return Err(IneligibleReason::Texture);
            }
            let target = colour_claim.expect("a claim without a plane claim is colour");
            note_texture_refusal(format!(
                "{} overlay {}",
                exact_target_refusal(
                    "chain target inexact",
                    texture,
                    target.data_addr,
                    target.width,
                    target.height,
                    target.stride_px,
                    target.format,
                    target.gamma,
                ),
                overlay_summary(earlier, &live)
            ));
            return Err(IneligibleReason::Texture);
        }
        // A memory window naming an earlier pass's surface
        // reads bytes that pass rendered on the GPU, not the
        // captured guest bytes - the capture may not even have
        // read the covered range. A raw64 target's readback
        // fills it byte for byte in `substitute_rendered`, as
        // on the wgpu chain; any other surface refuses whole
        // rather than binding stale bytes.
        for window in scene
            .draws
            .iter()
            .filter_map(|draw| draw.gxp.as_ref())
            .flat_map(|gxp| gxp.mem_windows.iter().chain(gxp.frag_mem_windows.iter()))
        {
            for earlier in &scenes[..index] {
                let (plane_width, plane_height) = plane_extent(earlier);
                let texels = (plane_width as u64).saturating_mul(plane_height as u64);
                let depth_overlap = window_overlaps(window, earlier.depth_addr, texels * 4)
                    || window_overlaps(window, earlier.stencil_addr, texels);
                let colour_overlap = earlier.target.as_ref().is_some_and(|target| {
                    !vitars_platform::gpu::raw64_color_format(target.format)
                        && window_overlaps(
                            window,
                            target.data_addr,
                            surface_bytes(
                                target.stride_px,
                                target.width,
                                target.height,
                                target.format,
                            ),
                        )
                });
                if depth_overlap || colour_overlap {
                    note_refusal(
                        IneligibleReason::MemoryWindow,
                        format!(
                            "chain window {:#x}+{} overlaps earlier {} surface depth {:#x} stencil {:#x} target {:#x}",
                            window.0,
                            window.1.len(),
                            if depth_overlap { "depth" } else { "colour" },
                            earlier.depth_addr,
                            earlier.stencil_addr,
                            earlier.target.as_ref().map_or(0, |t| t.data_addr)
                        ),
                    );
                    return Err(IneligibleReason::MemoryWindow);
                }
            }
        }
        live.push(true);
        ranges.push((
            target.data_addr,
            surface_bytes(target.stride_px, target.width, target.height, target.format),
        ));
        if let Some((addr, range)) = depth_store_range(scene, crate::gpu_state::zls_on()) {
            mark_superseded(&ranges, &mut live, addr, range);
            mark_superseded(
                &ranges,
                &mut live,
                scene.stencil_addr,
                (target.width as u64).saturating_mul(target.height as u64),
            );
        }
    }
    Ok(())
}

/// A surface's guest byte extent, saturating: guest dimensions are
/// not yet extent-checked when chain shape is judged.
fn surface_bytes(stride_px: u32, width: u32, height: u32, format: u32) -> u64 {
    let bpp = crate::gpu_state::gxm_color_bytes_per_pixel(format).unwrap_or(4) as u64;
    (stride_px.max(width) as u64)
        .saturating_mul(height as u64)
        .saturating_mul(bpp)
}

fn ranges_overlap(a_addr: u32, a_bytes: u64, b_addr: u32, b_bytes: u64) -> bool {
    if a_addr == 0 || b_addr == 0 {
        return false;
    }
    let (a, b) = (a_addr as u64, b_addr as u64);
    a < b.saturating_add(b_bytes) && b < a.saturating_add(a_bytes)
}

/// Whether sampling this texture in its own scene refuses:
/// unwritten guest bytes name pixels only the GPU holds,
/// and the scene's colour target is written by its own
/// draws, so either would bind stale bytes. Overlap with
/// the scene's depth or stencil plane alone does not: a
/// written descriptor's decoded snapshot is the guest data
/// at bind time - a recycled G-buffer allocation now
/// serving as depth, or a plane guest writeback filled -
/// and the upload carries that snapshot while the depth
/// attachment is a separate image.
fn own_surface_sample_refused(texture: &GxmTexture, target_addr: u32, target_bytes: u64) -> bool {
    // Unwritten bytes alone do not refuse: a placeholder or
    // not-yet-streamed texture's decoded snapshot is guest
    // truth, and any surface that could claim the range was
    // substituted or checked before planning. Only sampling
    // the scene's own colour target binds stale bytes.
    ranges_overlap(
        texture.data_addr,
        texture_guest_bytes(texture),
        target_addr,
        target_bytes,
    )
}

/// `scene` with every texture naming already-drawn targets
/// served from those surfaces instead of the stale guest
/// bytes: bound directly from the retained GPU image where
/// the descriptor spells it exactly, and carrying the
/// overlay of materialised bytes where it spells another
/// view. A target a later depth store superseded no longer
/// stands as the surface's colour and does not substitute.
/// Sampler state - filters, address modes, gamma, declared
/// levels - is the guest binding's own and stays. The scene
/// clones only where CPU bytes or a window fill replace
/// captured state; a direct bind alone borrows it whole.
fn substitute_rendered<'a>(
    scene: &'a RenderScene,
    live: &mut [LiveColour],
    retained: &mut RetainedTargets,
    materialize: &dyn Fn(ColourRef) -> Result<Arc<[u8]>, VulkanError>,
) -> PlanResult<(std::borrow::Cow<'a, RenderScene>, DirectBinds)> {
    // Standing surfaces in pass order, by live index.
    let standing: Vec<usize> = live
        .iter()
        .enumerate()
        .filter(|(_, slot)| slot.standing)
        .map(|(index, _)| index)
        .collect();
    let surface_of = |slot: &LiveColour| slot.surface;
    let overlaps = |addr: u32, range: u64, surface: &TargetSurface| {
        ranges_overlap(
            addr,
            range,
            surface.addr,
            surface_bytes(surface.stride_px, surface.width, surface.height, surface.format),
        )
    };
    // Clone only when a window or binding could actually
    // take a substitution (or the inexact-overlay refusal):
    // a pass sampling nothing this frame rendered and no
    // retained surface is the scene as captured.
    let touches = scene.draws.iter().filter_map(|draw| draw.gxp.as_ref()).any(|gxp| {
        gxp.mem_windows
            .iter()
            .chain(gxp.frag_mem_windows.iter())
            .any(|window| {
                standing.iter().any(|&index| {
                    let surface = surface_of(&live[index]);
                    vitars_platform::gpu::raw64_color_format(surface.format)
                        && overlaps(window.0, window.1.len() as u64, &surface)
                })
            })
            || gxp
                .textures
                .iter()
                .chain(gxp.vertex_textures.iter())
                .any(|bound| {
                    let range = texture_guest_bytes(&bound.tex);
                    standing
                        .iter()
                        .any(|&index| overlaps(bound.tex.data_addr, range, &live[index].surface))
                        || (bound.tex.guest_bytes_unwritten
                            && retained.images.keys().any(|key| {
                                ranges_overlap(
                                    bound.tex.data_addr,
                                    range,
                                    key.0,
                                    surface_bytes(key.3, key.1, key.2, key.4),
                                )
                            }))
                })
    });
    if !touches {
        return Ok((std::borrow::Cow::Borrowed(scene), Vec::new()));
    }
    // One binding's verdict from the scan: bind the GPU
    // image, substitute reconstructed bytes, or leave the
    // captured binding standing.
    enum Action {
        Direct,
        Cpu(Vec<u8>),
        Leave,
    }
    let mut direct: DirectBinds = Vec::new();
    let mut actions: Vec<(usize, bool, usize, Action)> = Vec::new();
    let mut clone_needed = false;
    for (draw_index, draw) in scene.draws.iter().enumerate() {
        let Some(gxp) = draw.gxp.as_ref() else {
            continue;
        };
        if gxp
            .mem_windows
            .iter()
            .chain(gxp.frag_mem_windows.iter())
            .any(|window| {
                standing.iter().any(|&index| {
                    let surface = live[index].surface;
                    vitars_platform::gpu::raw64_color_format(surface.format)
                        && overlaps(window.0, window.1.len() as u64, &surface)
                })
            })
        {
            clone_needed = true;
        }
        for (vertex, bound_textures) in [(false, &gxp.textures), (true, &gxp.vertex_textures)] {
            for (binding_index, bound) in bound_textures.iter().enumerate() {
                let tex = &bound.tex;
                // A depth or stencil plane descriptor is a
                // colour sample only when it names a colour
                // target exactly, at its base: a U8 surface's
                // own texture form is the stencil plane's
                // shape too, and the address is what tells
                // them apart. Any other plane-shaped
                // descriptor is the retained surface's to
                // answer at plan time, converted.
                let plane_shaped = depth_sample_shape(tex, false).is_some();
                let range = texture_guest_bytes(tex);
                // The latest standing surface claiming this
                // descriptor: an exact spelling of it binds
                // its GPU image whole, with no readback, no
                // reconstruction and no upload.
                let claiming = standing
                    .iter()
                    .rev()
                    .copied()
                    .find(|&index| overlaps(tex.data_addr, range, &live[index].surface));
                if let Some(index) = claiming
                    && let Some(gpu) = live[index].gpu
                    && gpu.sampleable
                    && direct_sample(tex, &live[index].surface)
                {
                    direct.push((draw_index, vertex, bound.unit as u32, gpu));
                    actions.push((draw_index, vertex, binding_index, Action::Direct));
                    continue;
                }
                // The live surfaces overlay in pass order: a
                // later pass overwrites its tight rows and
                // the earlier bytes remain elsewhere, so a
                // descriptor naming the old view of a
                // reformatted address reads both. Their bytes
                // materialise on demand and cache in the
                // live slot, so a surface crosses to the CPU
                // at most once a chain.
                let at_live_base = standing
                    .iter()
                    .any(|&index| live[index].surface.addr == tex.data_addr);
                let overlay = if !standing.is_empty() && (!plane_shaped || at_live_base) {
                    for &index in &standing {
                        if overlaps(tex.data_addr, range, &live[index].surface)
                            && live[index].cpu.is_none()
                            && let Some(gpu) = live[index].gpu
                        {
                            live[index].cpu = Some(materialize(gpu)?);
                        }
                    }
                    let surfaces: Vec<(TargetSurface, &[u8])> = standing
                        .iter()
                        .map(|&index| {
                            (
                                live[index].surface,
                                live[index].cpu.as_deref().unwrap_or(&[]),
                            )
                        })
                        .collect();
                    overlay_sample_bytes(tex, &surfaces)
                } else {
                    None
                };
                let action = match overlay {
                    Some(bytes) => Action::Cpu(bytes),
                    None if !plane_shaped && claiming.is_some() => {
                        let surface = live[claiming.expect("checked")].surface;
                        note_texture_refusal(format!(
                            "{} overlay [{}]",
                            exact_target_refusal(
                                "rendered inexact",
                                tex,
                                surface.addr,
                                surface.width,
                                surface.height,
                                surface.stride_px,
                                surface.format,
                                surface.gamma,
                            ),
                            standing
                                .iter()
                                .map(|&index| {
                                    let surface = live[index].surface;
                                    format!(
                                        "[{:#x} {}x{} stride {} format {:#x} gamma {}]",
                                        surface.addr,
                                        surface.width,
                                        surface.height,
                                        surface.stride_px,
                                        surface.format,
                                        surface.gamma
                                    )
                                })
                                .collect::<Vec<_>>()
                                .join(" ")
                        ));
                        return refuse(IneligibleReason::Texture);
                    }
                    None if tex.guest_bytes_unwritten => {
                        // Failing a live overlay, the image an
                        // earlier frame left there answers a
                        // sample whose guest bytes nothing
                        // wrote. Retained surfaces overlay in
                        // record order, as live passes do.
                        let held = retained.sample_overlay_keys(tex.data_addr, range);
                        if held.is_empty()
                            || (plane_shaped
                                && !held.iter().any(|key| key.0 == tex.data_addr))
                        {
                            Action::Leave
                        } else if let Some(key) = held.last().copied()
                            && let Some(entry) = retained.images.get(&key)
                            && let Some(gpu) = entry.reference(key)
                            && gpu.sampleable
                            && direct_sample(
                                tex,
                                &TargetSurface {
                                    addr: key.0,
                                    width: key.1,
                                    height: key.2,
                                    stride_px: key.3,
                                    format: key.4,
                                    gamma: key.5,
                                },
                            )
                        {
                            direct.push((draw_index, vertex, bound.unit as u32, gpu));
                            Action::Direct
                        } else {
                            for key in &held {
                                let entry =
                                    retained.images.get_mut(key).expect("key listed");
                                if entry.cpu.is_none()
                                    && let Some(gpu) = entry.reference(*key)
                                {
                                    entry.cpu = Some(materialize(gpu)?);
                                }
                            }
                            let surfaces: Vec<(TargetSurface, &[u8])> = held
                                .iter()
                                .map(|key| {
                                    (
                                        TargetSurface {
                                            addr: key.0,
                                            width: key.1,
                                            height: key.2,
                                            stride_px: key.3,
                                            format: key.4,
                                            gamma: key.5,
                                        },
                                        retained.images[key]
                                            .cpu
                                            .as_deref()
                                            .unwrap_or(&[]),
                                    )
                                })
                                .collect();
                            match overlay_sample_bytes(tex, &surfaces) {
                                Some(bytes) => Action::Cpu(bytes),
                                None if plane_shaped => Action::Leave,
                                None => {
                                    let key = held.last().expect("held checked");
                                    note_texture_refusal(exact_target_refusal(
                                        "retained inexact",
                                        tex,
                                        key.0,
                                        key.1,
                                        key.2,
                                        key.3,
                                        key.4,
                                        key.5,
                                    ));
                                    return refuse(IneligibleReason::Texture);
                                }
                            }
                        }
                    }
                    None => Action::Leave,
                };
                if matches!(action, Action::Cpu(_)) {
                    clone_needed = true;
                }
                actions.push((draw_index, vertex, binding_index, action));
            }
        }
    }
    if !clone_needed {
        return Ok((std::borrow::Cow::Borrowed(scene), direct));
    }
    let mut scene = scene.clone();
    for (draw_index, draw) in scene.draws.iter_mut().enumerate() {
        let Some(gxp) = draw.gxp.as_mut() else {
            continue;
        };
        // Memory windows over an earlier raw64 target take
        // that target's bytes, in pass order so the latest
        // live pass wins. `chain_shape` already refused a
        // window over any other earlier surface.
        for window in gxp
            .mem_windows
            .iter_mut()
            .chain(gxp.frag_mem_windows.iter_mut())
        {
            for &index in &standing {
                let surface = live[index].surface;
                if !vitars_platform::gpu::raw64_color_format(surface.format)
                    || !overlaps(window.0, window.1.len() as u64, &surface)
                {
                    continue;
                }
                if live[index].cpu.is_none()
                    && let Some(gpu) = live[index].gpu
                {
                    live[index].cpu = Some(materialize(gpu)?);
                }
                if let Some(cpu) = &live[index].cpu {
                    fill_window_from_raw(
                        window,
                        surface.addr,
                        surface.width,
                        surface.height,
                        surface.stride_px,
                        cpu,
                    );
                }
            }
        }
        for (vertex, bound_textures) in [
            (false, Arc::make_mut(&mut gxp.textures)),
            (true, Arc::make_mut(&mut gxp.vertex_textures)),
        ] {
            for (binding_index, bound) in bound_textures.iter_mut().enumerate() {
                let Some((_, _, _, action)) = actions.iter().find(|(draw_at, vertex_at, binding_at, _)| {
                    *draw_at == draw_index && *vertex_at == vertex && *binding_at == binding_index
                }) else {
                    continue;
                };
                match action {
                    Action::Direct => {
                        bound.tex.guest_bytes_unwritten = false;
                    }
                    Action::Cpu(bytes) => {
                        let tex = &mut bound.tex;
                        tex.rgba = Texels::ready(bytes.clone());
                        tex.guest_bytes_unwritten = false;
                        tex.row_bytes = tex.width * tex.texel.bytes_per_texel() as u32;
                        // The payloads name the guest bytes
                        // this image replaces; left standing,
                        // an expansion downstream would read
                        // the stale bytes instead.
                        tex.compressed = None;
                        tex.raw = None;
                        tex.planar_yuv = None;
                    }
                    Action::Leave => {}
                }
            }
        }
    }
    Ok((std::borrow::Cow::Owned(scene), direct))
}

/// Effective sampler LOD clamp: Vulkan requires `minLod <= maxLod`, so
/// a guest `lod_min` past the chain's last level clamps to it.
fn effective_lod_min(lod_min: u32, levels: u32) -> u32 {
    lod_min.min(15).min(levels.saturating_sub(1))
}

/// The Vulkan viewport rectangle for one draw, or `None` when the
/// guest viewport is degenerate. Disabled and all-zero viewports cover
/// the whole target; a non-finite or zero-scale viewport refuses
/// the scene instead of becoming fullscreen.
fn planned_viewport(gxp: &GxpRecompile, width: u32, height: u32) -> Option<(f32, f32, f32, f32)> {
    if gxp.viewport_enable == SCE_GXM_VIEWPORT_DISABLED
        || gxp.viewport.iter().all(|value| *value == 0.0)
    {
        return Some((0.0, 0.0, width as f32, height as f32));
    }
    if !gxp.viewport.iter().all(|value| value.is_finite())
        || gxp.viewport[1] <= 0.0
        || gxp.viewport[3] == 0.0
    {
        return None;
    }
    // A Vulkan viewport may extend past the framebuffer; the
    // scissor clips it, so the guest rectangle is exact here
    // where the wgpu helper must clamp it into the target.
    // Only a rectangle past every device's viewport bounds
    // (16384 at the Vulkan floor) refuses.
    let (x, y) = (
        gxp.viewport[0] - gxp.viewport[1],
        gxp.viewport[2] - gxp.viewport[3].abs(),
    );
    let (w, h) = (2.0 * gxp.viewport[1], 2.0 * gxp.viewport[3].abs());
    (x >= -16384.0 && y >= -16384.0 && w <= 16384.0 && h <= 16384.0).then_some((x, y, w, h))
}

/// Append `bytes` to an arena at `align`, returning the offset.
fn arena_push(arena: &mut Vec<u8>, bytes: &[u8], align: usize) -> PlanResult<u64> {
    let offset = arena.len().next_multiple_of(align.max(1));
    let end = offset
        .checked_add(bytes.len())
        .ok_or_else(|| refuse_err(IneligibleReason::ResourceLimit))?;
    // A generous but finite planning budget: a pathological scene
    // refuses cleanly instead of exhausting host memory.
    if end > 512 * 1024 * 1024 {
        return refuse(IneligibleReason::ResourceLimit);
    }
    arena.resize(offset, 0);
    arena.extend_from_slice(bytes);
    Ok(offset as u64)
}

/// SA uniform bytes: the guest's bank, zero-padded or truncated to the
/// declared lane extent.
fn sa_bytes(source: &[u8], lanes: u32) -> Vec<u8> {
    let bytes = (lanes.div_ceil(4) as usize) * 16;
    let mut out = vec![0u8; bytes];
    let take = source.len().min(bytes);
    out[..take].copy_from_slice(&source[..take]);
    out
}

impl GxmSceneRenderer {
    /// Plan a whole scene, or refuse it whole. No scene resource is
    /// created here; pipelines and samplers may enter their caches,
    /// which is safe whether or not the scene then draws.
    fn plan_scene(
        &mut self,
        device: &Device,
        scene: &RenderScene,
        start: ColourStart,
        pass_intent: PassIntent,
        direct: &DirectBinds,
    ) -> PlanResult<PlannedScene> {
        // Cache bounds clear wholesale between scenes, never mid-plan:
        // planned draws name pipelines by index, and the previous
        // execution has already waited its fence.
        if self.state.pipelines.len() >= 512 || self.state.samplers.len() >= 256 {
            let _queue = device.lock_queue();
            device.wait_idle()?;
            for pipeline in &self.state.pipelines {
                pipeline.destroy(device.handle());
            }
            self.state.pipelines.clear();
            // SAFETY: idled above; nothing submitted uses the samplers.
            unsafe {
                for sampler in self.state.samplers.values() {
                    device.handle().destroy_sampler(*sampler, None);
                }
            }
            self.state.samplers.clear();
        }
        let Some(target) = scene.target.as_ref() else {
            return refuse(IneligibleReason::NoTarget);
        };
        if target.width == 0
            || target.height == 0
            || target.width > vitars_platform::gpu::MAX_SURFACE_EXTENT
            || target.height > vitars_platform::gpu::MAX_SURFACE_EXTENT
        {
            return refuse(IneligibleReason::ResourceLimit);
        }
        if scene.draws.len() > (u32::MAX / 4) as usize {
            return refuse(IneligibleReason::ResourceLimit);
        }
        // A draw clipped away whole, or with no indices, contributes
        // nothing whatever its state; skipping it is exact. A scene
        // whose draws all skip is exactly its clear, so the gates
        // below do not refuse it.
        // The fixed-function count is zero for every shader draw in
        // the live builder, so the GXP count is the draw's own when
        // a shader pair is present.
        let skipped = |draw: &GxmDraw| {
            effective_index_count(draw) == 0
                || draw
                    .region_clip
                    .rect_in(target.width, target.height)
                    .is_some_and(|(_, _, w, h)| w == 0 || h == 0)
        };
        let draws_anything = !scene.draws.iter().all(&skipped);
        // The attachments' sample count. A scene that draws
        // nothing is exactly its clear at any count, so it
        // stays single-sample and its depth hand-off keeps the
        // exact single-sample spelling.
        let mut samples = 1;
        if draws_anything {
            if diagnostic_knob_set() {
                return refuse_detail(IneligibleReason::DiagnosticKnob, "diagnostic knob set".to_string());
            }
            samples = if ColourKind::of(target) == ColourKind::Raw64 {
                1
            } else {
                target_sample_count(target.multisample, target.msaa_downscale, no_multisample())
                    .ok_or_else(|| refuse_err(IneligibleReason::TargetMsaa))?
            };
        }
        check_target_extent(device, target.width, target.height)
            .map_err(|_| refuse_err(IneligibleReason::ResourceLimit))?;
        let limits = device.limits();
        if limits.max_bound_descriptor_sets < 4 {
            return refuse(IneligibleReason::ResourceLimit);
        }
        // The depth format must attach at the scene's sample
        // count as well as at all: a multisampled pass whose
        // preferred format stops at one sample takes the next
        // format that carries the count, and a device with
        // none refuses the multisampling by name rather than
        // rasterising single-sample under a multisampled
        // target.
        let depth_candidates = [
            vk::Format::D32_SFLOAT_S8_UINT,
            vk::Format::D24_UNORM_S8_UINT,
            vk::Format::D32_SFLOAT,
            vk::Format::D16_UNORM,
        ];
        let depth_format = choose_gxm_depth_format(
            &depth_candidates.map(|format| {
                let features = if samples == 1
                    || device
                    .image_sample_counts(format, vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)
                        .is_some_and(|counts| counts.contains(sample_flags(samples)))
                {
                    device.format_features(format)
                } else {
                    vk::FormatFeatureFlags::empty()
                };
                (format, features)
        }))
        .ok_or_else(|| {
            refuse_err(if samples > 1 {
            IneligibleReason::TargetMsaa
        } else {
            IneligibleReason::ResourceLimit
        })
        })?;
        if samples > 1 {
            // The colour attachment and its resolve, at the
            // guest's count: the format's own sample counts and
            // the framebuffer limits must both carry it.
            let colour_counts = device.image_sample_counts(
                ColourKind::of(target).format(),
                vk::ImageUsageFlags::COLOR_ATTACHMENT,
            );
            if !colour_counts.is_some_and(|counts| counts.contains(sample_flags(samples)))
                || !limits
                    .framebuffer_color_sample_counts
                    .contains(sample_flags(samples))
                || !limits
                    .framebuffer_depth_sample_counts
                    .contains(sample_flags(samples))
                || (has_stencil(depth_format)
                    && !limits
                        .framebuffer_stencil_sample_counts
                        .contains(sample_flags(samples)))
            {
                return refuse(IneligibleReason::TargetMsaa);
            }
        }
        // The colour target itself must attach and read back - and
        // take the seeding copy when composing - and the sampled
        // formats below must sample; checked per format where used,
        // this one up front.
        let colour = ColourKind::of(target);
        let colour_features = device.format_features(colour.format());
        let mut colour_required =
            vk::FormatFeatureFlags::COLOR_ATTACHMENT | vk::FormatFeatureFlags::TRANSFER_SRC;
        if colour != ColourKind::Raw64 {
            colour_required |= vk::FormatFeatureFlags::COLOR_ATTACHMENT_BLEND;
        }
        if start.loads() {
            // A single-sample load copies the retained image in;
            // a multisampled load uploads it as the seed texture
            // the seed draw loads per texel.
            colour_required |= vk::FormatFeatureFlags::TRANSFER_DST;
            if samples > 1 {
                colour_required |= vk::FormatFeatureFlags::SAMPLED_IMAGE;
            }
        }
        if !colour_features.contains(colour_required) {
            return refuse(IneligibleReason::ResourceLimit);
        }
        // The depth hand-off this scene asks for. `depth_intent`
        // carries the wgpu gates: an empty scene produces no
        // pass and neither loads nor stores, while a scene whose
        // draws all skip still loads and stores as named even
        // though its colour is exactly its clear - `chain_shape`
        // refuses both shapes in a chain, so only `draw_scene`
        // reaches either. A store, or a load a retained surface
        // can serve, copies through the depth format, so a
        // device that cannot transfer that format refuses whole
        // rather than dropping the surface; a load with nothing
        // retained needs no copy and starts cleared.
        let intent = depth_intent(
            scene,
            target.width,
            target.height,
            depth_format,
            crate::gpu_state::zls_on(),
        );
        let depth_load = intent.load.and_then(|key| {
            depth_load(&self.state.pending_depth, &self.state.depth, &key)
                .map(|image| (key, image.image))
        });
        // A surface a later pass samples is retained for the
        // chain whether or not the guest stores it, unless the
        // store already retains it. An empty scene produces no
        // pass and retains nothing, as it neither loads nor
        // stores; a chain refuses empty passes whole, so only
        // a drawn writer reaches this.
        let depth_sample_store = (pass_intent.retain_depth_sample
            && intent.store.is_none()
            && scene.depth_addr != 0
            && !scene.draws.is_empty())
        .then(|| depth_key(scene.depth_addr, target.width, target.height, depth_format));
        if samples > 1
            && (intent.store.is_some() || intent.load.is_some() || depth_sample_store.is_some())
        {
            // Per-sample depth cannot be retained, loaded or
            // sampled exactly through the single-sample surface
            // the hand-off keeps, and Vulkan resolves colour
            // only. A named load refuses whether or not a surface
            // is retained: the retained lookup keys by this
            // scene's depth format, which the sample count may
            // have changed, so a miss cannot prove nothing is
            // there to load. The scene refuses whole rather than
            // storing one sample as if it were the surface, or
            // clearing over a surface it failed to find.
            return refuse(IneligibleReason::TargetMsaa);
        }
        let depth_features = device.format_features(depth_format);
        if (intent.store.is_some() || depth_load.is_some() || depth_sample_store.is_some())
            && !depth_features.contains(
                vk::FormatFeatureFlags::TRANSFER_SRC | vk::FormatFeatureFlags::TRANSFER_DST,
            )
        {
            return refuse(IneligibleReason::DepthLoad);
        }
        // Pipelines plan against the clear pass; the other
        // variants are compatible with it and created at
        // execution.
        let render_pass =
            self.render_pass(device, depth_format, colour, samples, false, false, false)?;
        let uniform_align = (limits.min_uniform_buffer_offset_alignment as usize).max(16);

        let mut planned = PlannedScene {
            width: target.width,
            height: target.height,
            colour,
            guest_format: target.format,
            depth_format,
            samples,
            start,
            readback: pass_intent.readback,
            retain_colour: pass_intent.retain_colour,
            depth_load,
            depth_store: intent.store,
            depth_sample_store,
            stencil_addr: scene.stencil_addr,
            depth_store_sampleable: depth_features.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE),
            colour_addr: target.data_addr,
            colour_range: surface_bytes(
                target.stride_px,
                target.width,
                target.height,
                target.format,
            ),
            writes_colour: !scene.draws.is_empty(),
            depth_clear: if scene.depth_clear.is_nan() {
                1.0
            } else {
                scene.depth_clear.clamp(0.0, 1.0)
            },
            stencil_clear: scene.stencil_clear,
            draws: Vec::with_capacity(scene.draws.len()),
            textures: Vec::new(),
            arena: Vec::new(),
            staging: Vec::new(),
        };
        // Texture images deduplicated by content identity plus every
        // property that changes the image; sampler state is separate.
        let mut texture_index: HashMap<(u64, u32, u32, i32, u32, u32), usize> = HashMap::new();

        for (draw_index, draw) in scene.draws.iter().enumerate() {
            if skipped(draw) {
                continue;
            }
            let planned_draw = self.plan_draw(
                device,
                scene,
                draw,
                draw_index,
                direct,
                depth_format,
                render_pass,
                uniform_align,
                &limits,
                &mut planned,
                &mut texture_index,
            )?;
            planned.draws.push(planned_draw);
        }
        // The clip verdict is measured only once the whole scene has
        // planned, so a refused scene neither measures nor settles a
        // verdict. Each draw's depth block was laid out with the
        // uncorrected sign and reciprocal fit; patch the verdict in.
        if !planned.draws.is_empty() {
            let (scene_negw, depth_fit) = self.state.clip.decide(scene);
            for draw in &planned.draws {
                let corrected = scene_negw
                    && self.state.clip.pair_takes(draw.pair_key)
                    && draw.viewport_enabled;
                let sign = match (corrected, self.state.clip.mode) {
                    (false, _) => 1.0f32,
                    (true, NegW::Negate) => -1.0,
                    (true, _) => 2.0,
                };
                let base = draw.depth_block_offset as usize;
                planned.arena[base + 8..base + 12].copy_from_slice(&sign.to_le_bytes());
                planned.arena[base + 16..base + 20].copy_from_slice(&depth_fit.0.to_le_bytes());
                planned.arena[base + 20..base + 24].copy_from_slice(&depth_fit.1.to_le_bytes());
            }
        }
        Ok(planned)
    }

    #[allow(clippy::too_many_arguments)]
    fn plan_draw(
        &mut self,
        device: &Device,
        scene: &RenderScene,
        draw: &GxmDraw,
        draw_index: usize,
        direct: &DirectBinds,
        depth_format: vk::Format,
        render_pass: vk::RenderPass,
        uniform_align: usize,
        limits: &vk::PhysicalDeviceLimits,
        planned: &mut PlannedScene,
        texture_index: &mut HashMap<(u64, u32, u32, i32, u32, u32), usize>,
    ) -> PlanResult<PlannedDraw> {
        let Some(gxp) = draw.gxp.as_ref() else {
            return refuse(IneligibleReason::DrawWithoutGxp);
        };
        if !matches!(
            gxp.primitive,
            0x0000_0000 | 0x0400_0000 | 0x0800_0000 | 0x0C00_0000 | 0x1000_0000 | 0x1400_0000
        ) {
            return refuse_detail(IneligibleReason::Primitive, format!("primitive {:#x}", gxp.primitive));
        }
        if !gxp.frag_store_windows.is_empty() {
            return refuse_detail(IneligibleReason::StoreWindow, format!("{} captured store window(s)", gxp.frag_store_windows.len()));
        }
        if !matches!(gxp.primitive, 0x0400_0000 | 0x0800_0000 | 0x1400_0000)
            && cull_flags(gxp.cull_mode).is_none()
        {
            return refuse_detail(IneligibleReason::BlendState, format!("cull mode {}", gxp.cull_mode));
        }
        let [
            _mask,
            color_func,
            alpha_func,
            color_src,
            color_dst,
            alpha_src,
            alpha_dst,
        ] = gxp.blend_state;
        if blend_component(color_func, color_src, color_dst).is_none()
            || blend_component(alpha_func, alpha_src, alpha_dst).is_none()
        {
            return refuse_detail(IneligibleReason::BlendState, format!("blend state {:?}", gxp.blend_state));
        }
        if !has_stencil(depth_format) && !stencil_is_default(&gxp.stencil, gxp.two_sided) {
            return refuse(IneligibleReason::StencilState);
        }

        let colour_masked_off = if gxp.fragment_program_enabled {
            colour_write_mask(gxp.blend_state[0], true).is_empty()
        } else {
            true
        };
        // The recovered-blend lowering is pushed into the
        // shader crate from its knob, as the wgpu pipeline
        // builder does before linking.
        let _ = crate::gpu_state::gxp_dest_blend_lowering();
        let linked = vitars_shader::link_programs_memo(
            &gxp.vprog,
            &gxp.fprog,
            vitars_shader::LinkOptions {
                dual_source: false,
                raw_units: 0,
                raw64_output: planned.colour == ColourKind::Raw64,
                dest_multisampled: planned.samples > 1 && vitars_shader::fragment_reads_dest_color(&gxp.fprog),
                guest_attrs: Vec::new(),
                colour_output_masked_off: colour_masked_off,
                alpha_to_red: scene
                    .target
                    .as_ref()
                    .is_some_and(|target| planned.colour.alpha_single(target)),
                patched_against: (!gxp.fprog_patched_vprog.is_empty())
                    .then(|| gxp.fprog_patched_vprog.clone()),
            },
        )
        .map_err(|_| refuse_err(IneligibleReason::LinkFailed))?;
        // The wgpu renderer may have enabled native f16 globally; this
        // device enabled no such feature, so an f16 module refuses
        // rather than failing shader creation.
        if linked.wgsl.contains("enable f16") {
            return refuse_detail(IneligibleReason::LinkFailed, "linked module enables f16".to_string());
        }
        // A destination read is served by an attachment copy
        // bound at set 3 binding 1, split from the pass before
        // the draw, exactly as the wgpu chain serves it; a
        // recovered ALU blend blends through the pipeline. The
        // dual-source lowering is never requested here, so a
        // program that could take it reads the copy instead.
        if linked.dual_source {
            return refuse_detail(
                IneligibleReason::DestinationBlend,
                "linked module lowered to dual-source without being asked".to_string(),
            );
        }
        if linked.reads_dest_color
            && !device.format_features(planned.colour.format()).contains(
                vk::FormatFeatureFlags::SAMPLED_IMAGE
                    | vk::FormatFeatureFlags::TRANSFER_DST
                    | vk::FormatFeatureFlags::TRANSFER_SRC,
            )
        {
            return refuse_detail(
                IneligibleReason::DestinationBlend,
                format!(
                    "colour format {:?} cannot be sampled and copied for a destination read",
                    planned.colour.format()
                ),
            );
        }
        if !linked.fragment_bindings.store_windows.is_empty() {
            return refuse_detail(IneligibleReason::StoreWindow, format!(
                    "{} linked store window(s)",
                    linked.fragment_bindings.store_windows.len()
                ));
        }
        // Memory windows bind below, once the pipeline key
        // names them; a capture/link count disagreement or a
        // window over this scene's own surfaces refuses there
        // with the exact shape. A window the link does not
        // declare is not read, as on the wgpu chain.
        let mem_specs = [
            &linked.vertex_bindings.mem_windows,
            &linked.fragment_bindings.mem_windows,
        ];
        let mem_captured = [&gxp.mem_windows, &gxp.frag_mem_windows];
        for (stage, (spec, captured)) in mem_specs.iter().zip(mem_captured).enumerate() {
            if !spec.is_empty() && spec.len() != captured.len() {
            return refuse_detail(IneligibleReason::MemoryWindow, format!(
                        "stage {stage} link declares {} window(s), capture carried {}",
                        spec.len(),
                        captured.len()
                    ));
        }
        }

        // Vertex layout: every linked attribute fed by the guest
        // attribute at its base lane, repacked to vec4<f32> with the
        // linker's surplus fill above the guest's component count.
        let mut vertex_layout = Vec::with_capacity(linked.vertex_bindings.attributes.len());
        let mut guest_attrs = Vec::with_capacity(linked.vertex_bindings.attributes.len());
        for attr in &linked.vertex_bindings.attributes {
            // An integer-fetched attribute repacks through the
            // float seam exactly (plain integer formats top out
            // at 65535, exact in f32), and two attributes may
            // read one guest lane; neither refuses the scene.
            if attr.location >= limits.max_vertex_input_attributes {
                return refuse(IneligibleReason::Attribute);
            }
            // An attribute the guest never bound reads its
            // fill on every lane; an overhanging or over-wide
            // binding clamps and zero-fills through the
            // bounds-safe component read, as on the wgpu chain.
            let guest = gxp
                .attributes
                .iter()
                .find(|g| g.reg_index as u32 == attr.base_lane)
                .copied();
            if let Some(guest) = guest
                && !matches!(guest.gxm_format, 0..=10)
            {
                return refuse(IneligibleReason::Attribute);
            }
            let fill: [f32; 4] =
                std::array::from_fn(|c| attr_fill(c, attr.surplus_fill[c].value()));
            vertex_layout.push((
                attr.location,
                attr.base_lane,
                guest.map_or(9, |g| g.gxm_format),
                guest.map_or(0, |g| g.components.min(4)),
                fill.map(f32::to_bits),
            ));
            guest_attrs.push((guest, fill));
        }
        if vertex_layout.len() as u32 > limits.max_vertex_input_attributes {
            return refuse(IneligibleReason::ResourceLimit);
        }

        // Samplers: 2D and cube, each unit bound exactly once.
        // A three-coordinate binding the container does not
        // declare cube is a volume texture, which this slice
        // does not upload, and a raw binding reads words no
        // sampled image here spells.
        let mut sampler_units = Vec::with_capacity(linked.fragment_bindings.samplers.len());
        for binding in &linked.fragment_bindings.samplers {
            // Two bindings may name one unit; each slot binds
            // that unit's texture, as on the wgpu chain.
            if binding.raw || (binding.coords >= 3 && !binding.cube) {
                note_texture_refusal(format!(
                    "binding unit {} raw {} coords {} cube {}",
                    binding.unit, binding.raw, binding.coords, binding.cube
                ));
                return Err(IneligibleReason::Texture.into());
            }
            sampler_units.push((binding.unit, binding.cube && binding.coords >= 3));
        }
        let mut vertex_sampler_units = Vec::with_capacity(linked.vertex_bindings.samplers.len());
        for binding in &linked.vertex_bindings.samplers {
            if binding.raw || (binding.coords >= 3 && !binding.cube) {
                return refuse_detail(
                    IneligibleReason::VertexSampler,
                    format!(
                        "binding unit {} raw {} coords {} cube {}",
                        binding.unit, binding.raw, binding.coords, binding.cube
                    ),
                );
            }
            vertex_sampler_units.push((binding.unit, binding.cube && binding.coords >= 3));
        }
        let sampler_total = sampler_units.len() + vertex_sampler_units.len();
        if sampler_units.len() as u32 > limits.max_per_stage_descriptor_samplers
            || vertex_sampler_units.len() as u32 > limits.max_per_stage_descriptor_samplers
            || sampler_units.len() as u32 > limits.max_per_stage_descriptor_sampled_images
            || vertex_sampler_units.len() as u32 > limits.max_per_stage_descriptor_sampled_images
            || sampler_total as u32 > limits.max_descriptor_set_samplers
            || sampler_total as u32 > limits.max_descriptor_set_sampled_images
            || limits.max_per_stage_descriptor_uniform_buffers < 2
            || limits.max_descriptor_set_uniform_buffers < 1
        {
            return refuse_detail(IneligibleReason::ResourceLimit, format!(
                    "samplers fragment {} vertex {} per-stage {} set {}",
                    sampler_units.len(),
                    vertex_sampler_units.len(),
                    limits.max_per_stage_descriptor_samplers,
                    limits.max_descriptor_set_samplers
                ));
        }

        let key = PipelineKey {
            vprog: gxp.vprog.clone(),
            fprog: gxp.fprog.clone(),
            patched: gxp.fprog_patched_vprog.clone(),
            colour_masked_off,
            vertex_layout,
            // The programs in the key already state each unit's
            // dimension; the layout names units alone.
            sampler_units: sampler_units.iter().map(|(unit, _)| *unit).collect(),
            vertex_sampler_units: vertex_sampler_units.iter().map(|(unit, _)| *unit).collect(),
            mem_windows: mem_specs.map(|spec| {
                (!spec.is_empty()).then(|| vitars_shader::module::mem_window_storage(spec))
            }),
            vsa_lanes: linked.vertex_bindings.sa_lane_count,
            fsa_lanes: linked.fragment_bindings.sa_lane_count,
            blend_state: gxp.blend_state,
            fragment_program_enabled: gxp.fragment_program_enabled,
            depth_write: gxp.depth_write,
            depth_func: gxp.depth_func,
            depth_bias: gxp.depth_bias,
            cull_mode: gxp.cull_mode,
            stencil: gxp.stencil,
            two_sided: gxp.two_sided,
            depth_format,
            colour: planned.colour,
            alpha_single: scene
                .target
                .as_ref()
                .is_some_and(|target| planned.colour.alpha_single(target)),
            samples: planned.samples,
            needs_dest: linked.reads_dest_color,
            dest_blend: linked.dest_blend,
            primitive: gxp.primitive,
        };
        let pipeline = self.pipeline(device, key, &linked, gxp, render_pass)?;

        // Vertices, repacked.
        let guest_stride = gxp.vertex_stride as usize;
        if guest_stride == 0 {
            return refuse(IneligibleReason::Attribute);
        }
        let vertex_count = gxp.vertices.len() / guest_stride;
        let packed_stride = (guest_attrs.len() as u32 * 16).max(16);
        if packed_stride > limits.max_vertex_input_binding_stride
            || packed_stride - 16 > limits.max_vertex_input_attribute_offset
        {
            return refuse(IneligibleReason::ResourceLimit);
        }
        let packed_len = vertex_count
            .checked_mul(packed_stride as usize)
            .filter(|len| *len <= u32::MAX as usize)
            .ok_or_else(|| refuse_err(IneligibleReason::ResourceLimit))?;
        let layout_key: Vec<(u32, u8, u8, [u32; 4])> = guest_attrs
            .iter()
            .map(|(guest, fill)| {
                (
                    guest.map_or(0, |guest| guest.offset as u32),
                    guest.map_or(9, |guest| guest.gxm_format),
                    guest.map_or(0, |guest| guest.components),
                    fill.map(f32::to_bits),
                )
            })
            .collect();
        let packed = self.state.vertices.packed(
            &gxp.vertices,
            gxp.vertex_stride,
            layout_key,
            || {
                let mut packed = Vec::with_capacity(packed_len);
                for vertex in 0..vertex_count {
                    let base = vertex * guest_stride;
                    if guest_attrs.is_empty() {
                        packed.extend_from_slice(&[0u8; 16]);
                    }
                    for (guest, fill) in &guest_attrs {
                        for component in 0..4 {
                            let value = match guest {
                                Some(guest)
                                    if component < guest.components.min(4) as usize =>
                                {
                                    read_attr_component(
                                        &gxp.vertices,
                                        base + guest.offset as usize,
                                        guest.gxm_format,
                                        component,
                                    )
                                }
                                _ => fill[component],
                            };
                            packed.extend_from_slice(&value.to_le_bytes());
                        }
                    }
                }
                packed
            },
        );
        let vertex_offset = arena_push(&mut planned.arena, &packed, 16)?;

        // Indices: whole triangles, exact bytes, every index in range
        // (robust buffer access is not enabled on this device).
        let index_multiple = match gxp.primitive {
            0x0400_0000 | 0x1400_0000 => 2,
            0x0800_0000 => 1,
            _ => 3,
        };
        // A trailing partial primitive assembles nothing on
        // hardware; draw the whole primitives and ignore it.
        let index_count = gxp.index_count - gxp.index_count % index_multiple;
        if index_count == 0 {
            return refuse(IneligibleReason::Index);
        }
        let index_bytes = if gxp.index_u32 { 4 } else { 2 };
        if gxp.indices.len() != gxp.index_count as usize * index_bytes {
            return refuse(IneligibleReason::Index);
        }
        // An index past the captured stream fetches zero
        // attributes under robust access on the wgpu chain;
        // clamp it to an appended zero vertex for the same
        // fetch instead of refusing the scene whole.
        let (indices, clamped) = self.state.vertices.clamped_indices(
            &gxp.indices,
            gxp.index_u32,
            vertex_count,
            || {
                let mut indices = gxp.indices.to_vec();
                let mut clamped = false;
                for chunk in indices.chunks_exact_mut(index_bytes) {
                    let index = if gxp.index_u32 {
                        u32::from_le_bytes(chunk.try_into().expect("four bytes"))
                    } else {
                        u16::from_le_bytes(chunk.try_into().expect("two bytes")) as u32
                    };
                    if index as usize >= vertex_count {
                        clamped = true;
                        if gxp.index_u32 {
                            chunk.copy_from_slice(&(vertex_count as u32).to_le_bytes());
                        } else {
                            chunk.copy_from_slice(&(vertex_count as u16).to_le_bytes());
                        }
                    }
                }
                (indices, clamped)
            },
        );
        if clamped {
            if !gxp.index_u32 && vertex_count > u16::MAX as usize {
                return refuse(IneligibleReason::Index);
            }
            let zero = vec![0u8; packed_stride as usize];
            arena_push(&mut planned.arena, &zero, 16)?;
        }
        let index_offset = arena_push(&mut planned.arena, &indices, 4)?;

        // Uniforms: vertex SA, fragment SA, each stage's
        // memory window at binding 1, then the depth block.
        let mut uniforms = Vec::with_capacity(5);
        for (set, lanes, source) in [
            (0, linked.vertex_bindings.sa_lane_count, &gxp.vert_sa),
            (1, linked.fragment_bindings.sa_lane_count, &gxp.frag_sa),
        ] {
            if lanes == 0 {
                continue;
            }
            if (lanes.div_ceil(4) as u64) * 16 > limits.max_uniform_buffer_range as u64 {
                return refuse(IneligibleReason::ResourceLimit);
            }
            let bytes = sa_bytes(source, lanes);
            let offset = arena_push(&mut planned.arena, &bytes, uniform_align)?;
            uniforms.push((set, 0, offset, bytes.len() as u64,
                vk::DescriptorType::UNIFORM_BUFFER,
            ));
        }
        for (set, spec, captured) in [
            (0u32, mem_specs[0], &gxp.mem_windows),
            (1, mem_specs[1], &gxp.frag_mem_windows),
        ] {
            if spec.is_empty() {
                continue;
            }
            // A window over this scene's own colour or depth
            // surface reads pixels the GPU holds, not the
            // captured guest bytes; no fill can supply a pass
            // still in flight, so it refuses whole.
            let target = scene.target.as_ref().expect("target checked");
            for window in captured {
                let overlaps = window_overlaps(
                    window,
                    target.data_addr,
                    surface_bytes(target.stride_px, target.width, target.height, target.format),
                ) || window_overlaps(
                    window,
                    scene.depth_addr,
                    target.width as u64 * target.height as u64 * 4,
                ) || window_overlaps(
                    window,
                    scene.stencil_addr,
                    target.width as u64 * target.height as u64,
                );
                if overlaps {
                    return refuse_detail(
                        IneligibleReason::MemoryWindow,
                        format!(
                            "stage {set} window {:#x}+{} overlaps own target {:#x} depth {:#x} stencil {:#x}",
                            window.0,
                            window.1.len(),
                            target.data_addr,
                            scene.depth_addr,
                            scene.stencil_addr
                        ),
                    );
                }
            }
            let storage = vitars_shader::module::mem_window_storage(spec);
            if storage
                && (limits.max_per_stage_descriptor_storage_buffers < 1
                    || limits.max_descriptor_set_storage_buffers < 1)
            {
                return refuse_detail(
                    IneligibleReason::ResourceLimit,
                    format!(
                        "stage {set} storage window, device storage descriptors per-stage {} set {}",
                        limits.max_per_stage_descriptor_storage_buffers,
                        limits.max_descriptor_set_storage_buffers
                    ),
                );
            }
            let max_bytes = if storage {
                limits.max_storage_buffer_range as u64
            } else {
                limits.max_uniform_buffer_range as u64
            };
            // A per-draw fragment set is sized from this
            // draw's own inputs, as on the wgpu chain.
            let extents = vitars_shader::module::mem_window_per_draw(spec).then(|| {
                let addrs: Vec<u32> = captured.iter().map(|(addr, _)| *addr).collect();
                vitars_shader::reach::per_draw_extents(
                    &gxp.fprog,
                    spec,
                    &gxp.frag_sa,
                    &addrs,
                    (planned.width, planned.height),
                )
            });
            let Some(block) = pack_windows(spec, captured, extents.as_deref(), max_bytes) else {
                return refuse_detail(
                    IneligibleReason::MemoryWindow,
                    format!(
                        "stage {set} {} window(s) declared {:?} bytes storage {storage} past {max_bytes}-byte binding range",
                        spec.len(),
                        spec.iter().map(|w| w.bytes).collect::<Vec<_>>()
                    ),
                );
            };
            debug_assert_eq!(block.storage, storage);
            let align = if storage {
                uniform_align.max(limits.min_storage_buffer_offset_alignment as usize)
            } else {
                uniform_align
            };
            let offset = arena_push(&mut planned.arena, &block.bytes, align)?;
            uniforms.push((
                set,
                1,
                offset,
                block.bytes.len() as u64,
                if storage {
                    vk::DescriptorType::STORAGE_BUFFER
                } else {
                    vk::DescriptorType::UNIFORM_BUFFER
                }));
        }
        let pair_key = self.state.clip.pair_key(gxp);
        // Sign and depth fit are placeholders until `plan_scene`
        // patches the measured verdict in.
        let sign = 1.0f32;
        let depth_fit = DEPTH_FIT_RECIP_W;
        let (z_scale, z_offset) = gxm_viewport_depth(&gxp.viewport, pair_key);
        let y_sense = if gxp.viewport[3] > 0.0 { -1.0 } else { 1.0 };
        let window = if gxp.viewport_enable == SCE_GXM_VIEWPORT_DISABLED {
            [1.0, 2.0 / planned.width as f32, 2.0 / planned.height as f32]
        } else {
            [0.0; 3]
        };
        let mut tex_bias = [0f32; 16];
        for bound in gxp.textures.iter() {
            if let Some(slot) = tex_bias.get_mut(bound.unit as usize) {
                *slot = bound.lod_bias;
            }
        }
        let depth_block: Vec<u8> = [
            scene.depth_min,
            scene.depth_scale,
            sign,
            3.0,
            depth_fit.0,
            depth_fit.1,
            z_scale,
            z_offset,
            y_sense,
            window[0],
            window[1],
            window[2],
        ]
        .into_iter()
        .chain(tex_bias)
        .flat_map(f32::to_le_bytes)
        .collect();
        let depth_block_offset = arena_push(&mut planned.arena, &depth_block, uniform_align)?;
        uniforms.push((3, 0, depth_block_offset, depth_block.len() as u64,
            vk::DescriptorType::UNIFORM_BUFFER));

        // Textures, in linked sampler order: fragment pairs
        // first, vertex pairs after them in set 2, as the
        // linked module declares. A unit the capture left
        // unbound - its descriptor named unreadable guest
        // memory - binds the 1x1 zero texel the null-texture
        // substitute spells, replicated over a cube unit's
        // faces, instead of refusing the scene whole.
        let mut textures = Vec::with_capacity(sampler_units.len() + vertex_sampler_units.len());
        for (stage, units, bound_textures) in [
            (0usize, &sampler_units, &gxp.textures),
            (1, &vertex_sampler_units, &gxp.vertex_textures),
        ] {
            let base = if stage == 0 {
                0
            } else {
                sampler_units.len() as u32 * 2
            };
            for (i, (unit, cube_sampler)) in units.iter().enumerate() {
                let bound = bound_textures.iter().find(|t| t.unit == *unit);
                let (texture, key) = match bound {
                    Some(bound) => {
                        let direct_colour = direct
                            .iter()
                            .find(|(draw_at, vertex_at, unit_at, _)| {
                                *draw_at == draw_index
                                    && *vertex_at == (stage == 1)
                                    && *unit_at == *unit as u32
                            })
                            .map(|(_, _, _, colour)| *colour);
                        let texture = self.plan_texture(
                            device,
                            scene,
                            &bound.tex,
                            *cube_sampler,
                            limits,
                            planned,
                            texture_index,
                            direct_colour,
                        )?;
                        // The 32-bit float seam binds nearest,
                        // as on the wgpu chain: it is unfilterable
                        // there whatever the guest asked.
                        let nearest = bound.tex.texel == TexelSeam::Rg32Float;
                        let key = SamplerKey {
                            min_linear: bound.tex.min_filter_linear && !nearest,
                            mag_linear: bound.tex.mag_filter_linear && !nearest,
                            mip_linear: bound.tex.mip_filter != 0 && !nearest,
                            addr_u: bound.tex.addr_mode_u,
                            addr_v: bound.tex.addr_mode_v,
                            lod_min: effective_lod_min(
                                bound.tex.lod_min,
                                planned.textures[texture].levels,
                            ),
                            max_lod_bits: (planned.textures[texture].levels.saturating_sub(1) as f32)
                                .to_bits(),
                        };
                        (texture, key)
                    }
                    None => {
                        let texture = plan_dummy_texture(planned, *cube_sampler)?;
                        let key = SamplerKey {
                            min_linear: false,
                            mag_linear: false,
                            mip_linear: false,
                            addr_u: 2,
                            addr_v: 2,
                            lod_min: 0,
                            max_lod_bits: 0.0f32.to_bits(),
                        };
                        (texture, key)
                    }
                };
                let sampler = self.sampler(device, key)?;
                textures.push((base + i as u32 * 2, texture, sampler));
        }
        }

        // Viewport and scissor from the shared guest conventions. The
        // shared helper returns None both for the whole target and for
        // a degenerate rectangle; only the former may become fullscreen.
        let (vx, vy, vw, vh) = match planned_viewport(gxp, planned.width, planned.height) {
            Some(rect) => rect,
            None => return refuse(IneligibleReason::Viewport),
        };
        let viewport = vk::Viewport {
            x: vx,
            y: vy,
            width: vw,
            height: vh,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        let scissor = match draw.region_clip.rect_in(planned.width, planned.height) {
            Some((x, y, w, h)) => vk::Rect2D {
                offset: vk::Offset2D {
                    x: x as i32,
                    y: y as i32,
                },
                extent: vk::Extent2D {
                    width: w,
                    height: h,
                },
            },
            None => vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D {
                    width: planned.width,
                    height: planned.height,
                },
            },
        };

        Ok(PlannedDraw {
            pipeline,
            vertex_offset,
            index_offset,
            index_count,
            index_type: if gxp.index_u32 {
                vk::IndexType::UINT32
            } else {
                vk::IndexType::UINT16
            },
            uniforms,
            textures,
            viewport,
            scissor,
            stencil_refs: (
                gxp.stencil[6] & 0xff,
                if gxp.two_sided {
                    gxp.stencil[13] & 0xff
                } else {
                    gxp.stencil[6] & 0xff
                },
            ),
            depth_block_offset,
            pair_key,
            viewport_enabled: gxp.viewport_enable != SCE_GXM_VIEWPORT_DISABLED,
            needs_dest: linked.reads_dest_color,
        })
    }

    fn plan_texture(
        &mut self,
        device: &Device,
        scene: &RenderScene,
        texture: &GxmTexture,
        cube_sampler: bool,
        limits: &vk::PhysicalDeviceLimits,
        planned: &mut PlannedScene,
        texture_index: &mut HashMap<(u64, u32, u32, i32, u32, u32), usize>,
        direct: Option<ColourRef>,
    ) -> PlanResult<usize> {
        let target = scene.target.as_ref().expect("target checked");
        // A retained colour image this binding names exactly
        // binds whole: no reconstruction, staging or upload.
        // The checks an upload of the same texels would face
        // - sampler spelling, format filtering, image extent,
        // sampling the scene's own target - still refuse
        // whole, so eligibility does not move.
        if let Some(colour) = direct {
            let target_bytes =
                surface_bytes(target.stride_px, target.width, target.height, target.format);
            if cube_sampler
                || own_surface_sample_refused(texture, target.data_addr, target_bytes)
                || address_mode(texture.addr_mode_u).is_none()
                || address_mode(texture.addr_mode_v).is_none()
                || !texture_format_usable(
                    device.format_features(colour.kind.format()),
                    texture_filter_linear(texture, 1),
                )
                || !device
                    .image_format_properties(
                        colour.kind.format(),
                        vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
                        vk::ImageCreateFlags::empty(),
                    )
                    .is_some_and(|properties| {
                        colour.width <= properties.max_extent.width
                            && colour.height <= properties.max_extent.height
                    })
            {
                note_texture_refusal(format!(
                    "direct retained sample cube {cube_sampler} addr {:#x} {}x{} target {:#x}",
                    texture.data_addr, texture.width, texture.height, target.data_addr
                ));
                return Err(IneligibleReason::Texture.into());
            }
            if let Some(index) = planned.textures.iter().position(|planned| {
                planned.direct
                    && planned
                        .cached
                        .is_some_and(|(image, _)| image == colour.image)
            }) {
                return Ok(index);
            }
            let index = planned.textures.len();
            planned.textures.push(PlannedTexture {
                width: colour.width,
                height: colour.height,
                levels: 1,
                layers: 1,
                cube: false,
                format: colour.kind.format(),
                source: Vec::new(),
                source_id: None,
                copies: Vec::new(),
                depth_sample: None,
                cache_key: None,
                cached: Some((colour.image, colour.view)),
                direct: true,
                upload_bytes: 0,
            });
            return Ok(index);
        }
        // A depth or stencil plane descriptor a retained surface
        // answers converts from that surface, for a 2D sampler:
        // the converted image is one face, and binding it to a
        // cube sampler would name the wrong dimension. One
        // nothing retained answers falls through to the
        // ordinary path, which refuses its unwritten guest
        // bytes whole.
        if !cube_sampler
            && let Some(spec) = depth_sample_shape(texture, false)
            && let Some(index) =
                self.plan_depth_texture(device, scene, texture, spec, limits, planned)?
        {
            return Ok(index);
        }
        let target_bytes =
            surface_bytes(target.stride_px, target.width, target.height, target.format);
        let Some(shape) = texture_shape(texture, cube_sampler, limits) else {
            note_texture_refusal(format!(
                "shape {}x{} faces {} cube_sampler {cube_sampler} format {:#x} texel {:?}",
                texture.width, texture.height, texture.faces, texture.base_format, texture.texel
            ));
            return Err(IneligibleReason::Texture.into());
        };
        if texture.guest_bytes_unwritten
            && self.state.retained.images.keys().any(|key| {
                ranges_overlap(
                    texture.data_addr,
                    texture_guest_bytes(texture),
                    key.0,
                    surface_bytes(key.3, key.1, key.2, key.4),
                )
            })
        {
            // A retained surface claims these unwritten bytes
            // and no substitution served it (the single-scene
            // path); uploading the snapshot would bind stale
            // guest bytes over pixels only the GPU holds.
            note_texture_refusal(format!(
                "unwritten retained claim addr {:#x} {}x{}",
                texture.data_addr, texture.width, texture.height
            ));
            return Err(IneligibleReason::Texture.into());
        }
        if own_surface_sample_refused(texture, target.data_addr, target_bytes) {
            note_texture_refusal(format!(
                "unwritten {} addr {:#x} {}x{} faces {} format {:#x} row {} texel {:?} target {:#x} depth {:#x} stencil {:#x}",
                texture.guest_bytes_unwritten,
                texture.data_addr,
                texture.width,
                texture.height,
                texture.faces,
                texture.base_format,
                texture.row_bytes,
                texture.texel,
                target.data_addr,
                scene.depth_addr,
                scene.stencil_addr
            ));
            return Err(IneligibleReason::Texture.into());
        }
        if address_mode(texture.addr_mode_u).is_none()
            || address_mode(texture.addr_mode_v).is_none()
        {
            return refuse_detail(IneligibleReason::SamplerState, format!(
                    "addr modes {} {} format {:#x}",
                    texture.addr_mode_u, texture.addr_mode_v, texture.base_format
                ));
        }
        if !texture_format_usable(
            device.format_features(shape.format),
            texture_filter_linear(texture, shape.levels),
        ) {
            note_texture_refusal(format!(
                "format {:?} not usable linear {}",
                shape.format,
                texture_filter_linear(texture, shape.levels)
            ));
            return Err(IneligibleReason::Texture.into());
        }
        // The format's own image answer: a cube or float shape the
        // device cannot create refuses here, not at upload.
        let flags = if shape.cube {
            vk::ImageCreateFlags::CUBE_COMPATIBLE
        } else {
            vk::ImageCreateFlags::empty()
        };
        let fits = device
            .image_format_properties(
                shape.format,
                vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
                flags,
            )
            .is_some_and(|properties| texture_format_fits(&properties, texture, &shape));
        if !fits {
            note_texture_refusal(format!(
                "format {:?} cannot carry {}x{} layers {} levels {}",
                shape.format, texture.width, texture.height, shape.layers, shape.levels
            ));
            return Err(IneligibleReason::Texture.into());
        }
        let identity = (
            texture.key,
            texture.width,
            texture.height,
            shape.format.as_raw(),
            shape.layers,
            shape.levels,
        );
        if texture.rgba.len() != shape.expected_bytes {
            note_texture_refusal(format!(
                "decoded {} bytes, shape expects {} ({}x{} faces {})",
                texture.rgba.len(),
                shape.expected_bytes,
                texture.width,
                texture.height,
                texture.faces
            ));
            return Err(IneligibleReason::Texture.into());
        }
        let cache_key = TextureCacheKey {
            identity: texture.key,
            width: texture.width,
            height: texture.height,
            format: shape.format.as_raw(),
            layers: shape.layers,
            levels: shape.levels,
        };
        if let Some(index) = texture_index.get(&identity) {
            // The key is a hash of identity inputs, not a proof of equal
            // pixels. Reuse only when the decoded bytes match exactly;
            // a collision uploads its own image instead. A retained
            // hit carries no source copy, so it verifies against the
            // cache entry it names.
            let existing = &planned.textures[*index];
            if existing
                .source_id
                .as_ref()
                .is_some_and(|id| id.same_decode(&texture.rgba))
                || existing.source == texture.rgba.as_slice()
            {
                return Ok(*index);
            }
            if let Some((_, view)) = existing.cached
                && self
                    .state
                    .textures
                    .lookup(cache_key, &texture.rgba, Some(&texture.rgba))
                    .is_some_and(|cached| cached.view == view)
            {
                return Ok(*index);
            }
        }
        // A retained image with these exact bytes samples as
        // it stands: no staging, no mip chain, no upload.
        // Nothing between planning and execution evicts, and
        // eviction itself waits for a scene fence, so the
        // image outlives the submission that names it.
        if let Some(cached) =
            self.state
                .textures
                .lookup(cache_key, &texture.rgba, Some(&texture.rgba))
        {
            let cached = (cached.image, cached.view);
            let index = planned.textures.len();
            planned.textures.push(PlannedTexture {
                width: texture.width,
                height: texture.height,
                levels: shape.levels,
                layers: shape.layers,
                cube: shape.cube,
                format: shape.format,
                source: Vec::new(),
                source_id: Some(texture.rgba.clone()),
                copies: Vec::new(),
                depth_sample: None,
                cache_key: Some(cache_key),
                cached: Some(cached),
                direct: false,
                upload_bytes: 0,
            });
            texture_index.entry(identity).or_insert(index);
            return Ok(index);
        }
        let staging_start = planned.staging.len();
        // A mip chain is built only for a single RGBA8 face;
        // every other shape uploads its decoded source as
        // stacked layers, one copy per face.
        let mut copies = Vec::with_capacity((shape.levels * shape.layers) as usize);
        if shape.levels > 1 {
            let (chain, chain_levels) =
                build_mip_chain(texture.width, texture.height, 1, &texture.rgba);
            debug_assert_eq!(chain_levels, shape.levels);
            let mut cursor = 0usize;
            for level in 0..shape.levels {
                let w = (texture.width >> level).max(1);
                let h = (texture.height >> level).max(1);
                let bytes = w as usize * h as usize * shape.bytes_per_texel;
                let offset = arena_push(
                    &mut planned.staging,
                    &chain[cursor..cursor + bytes],
                    shape.bytes_per_texel,
                )?;
                copies.push(PlannedCopy {
                    offset,
                    width: w,
                    height: h,
                    level,
                    layer: 0,
                });
                cursor += bytes;
            }
        } else {
            let face_bytes = shape.expected_bytes / shape.faces as usize;
            for layer in 0..shape.layers {
                let start = (layer % shape.faces) as usize * face_bytes;
                let offset = arena_push(
                    &mut planned.staging,
                    &texture.rgba[start..start + face_bytes],
                    shape.bytes_per_texel,
                )?;
                copies.push(PlannedCopy {
                    offset,
                    width: texture.width,
                    height: texture.height,
                    level: 0,
                    layer,
                });
            }
        }
        let index = planned.textures.len();
        planned.textures.push(PlannedTexture {
            width: texture.width,
            height: texture.height,
            levels: shape.levels,
            layers: shape.layers,
            cube: shape.cube,
            format: shape.format,
            source: texture.rgba.to_vec(),
            source_id: Some(texture.rgba.clone()),
            copies,
            depth_sample: None,
            cache_key: Some(cache_key),
            cached: None,
            direct: false,
            upload_bytes: (planned.staging.len() - staging_start) as u64,
        });
        texture_index.entry(identity).or_insert(index);
        Ok(index)
    }
}

impl GxmSceneRenderer {
    /// Plan a depth or stencil plane sample against the
    /// retained surface it names, or `None` when no retained
    /// surface answers it. The converted image carries the
    /// guest texel exactly: a float image for a depth lane -
    /// 32-bit where the device filters it or the binding
    /// points, half float where linear filtering needs it, as
    /// on the wgpu chain - and RGBA8 for a stencil byte.
    fn plan_depth_texture(
        &mut self,
        device: &Device,
        scene: &RenderScene,
        texture: &GxmTexture,
        spec: DepthSampleSpec,
        limits: &vk::PhysicalDeviceLimits,
        planned: &mut PlannedScene,
    ) -> PlanResult<Option<usize>> {
        let Some((source, key, image)) = depth_sample_lookup(
            &self.state.sampled_depth,
            &self.state.pending_depth,
            &self.state.depth,
            texture.data_addr,
            texture.width,
            texture.height,
            spec.plane,
        )
        .map(|(source, key, image)| (source, key, image.image)) else {
            return Ok(None);
        };
        // A surface this chain wrote answers whatever guest
        // memory holds; one only an earlier frame retained
        // needs the unwritten witness, or a recycled
        // allocation the guest wrote would sample stale depth.
        if source == DepthSampleSource::Committed && !texture.guest_bytes_unwritten {
            return Ok(None);
        }
        let target = scene.target.as_ref().expect("target checked");
        // The conversion snapshots the retained surface before
        // the pass, so sampling the depth this pass also loads
        // and tests against is exact. Writing colour over the
        // plane being sampled, or naming the pass's other
        // plane, is not: which surface the binding means stops
        // being provable, so the scene refuses whole.
        let texture_bytes = (texture.row_bytes as u64).saturating_mul(texture.height as u64);
        let other_plane = match spec.plane {
            DepthPlane::Depth => scene.stencil_addr,
            DepthPlane::Stencil => scene.depth_addr,
        };
        if texture.width > limits.max_image_dimension2_d
            || texture.height > limits.max_image_dimension2_d
            || ranges_overlap(
                texture.data_addr,
                texture_bytes,
                target.data_addr,
                surface_bytes(target.stride_px, target.width, target.height, target.format),
            )
            || (other_plane != 0 && texture.data_addr == other_plane)
        {
            note_texture_refusal(format!(
                "depth sample overlap tex {:#x} {}x{} target {:#x} other plane {:#x}",
                texture.data_addr, texture.width, texture.height, target.data_addr, other_plane
            ));
            return Err(IneligibleReason::Texture.into());
        }
        let source_format = vk::Format::from_raw(key.3);
        if !device
            .format_features(source_format)
            .contains(vk::FormatFeatureFlags::SAMPLED_IMAGE)
        {
            return refuse(IneligibleReason::DepthLoad);
        }
        if spec.needs_stencil() && !has_stencil(source_format) {
            return refuse(IneligibleReason::StencilState);
        }
        let linear =
            texture.min_filter_linear || texture.mag_filter_linear || texture.mip_filter != 0;
        let candidates: &[vk::Format] = match spec.plane {
            DepthPlane::Stencil => &[vk::Format::R8G8B8A8_UNORM],
            DepthPlane::Depth => &[
                vk::Format::R32G32B32A32_SFLOAT,
                vk::Format::R16G16B16A16_SFLOAT,
            ],
        };
        let format = candidates
            .iter()
            .copied()
            .find(|format| {
                let features = device.format_features(*format);
                features.contains(
                    vk::FormatFeatureFlags::COLOR_ATTACHMENT
                        | vk::FormatFeatureFlags::SAMPLED_IMAGE,
                ) && (!linear
                    || features.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR))
            })
            .ok_or_else(|| {
                note_texture_refusal(format!(
                    "depth convert format none linear {linear} plane {:?}",
                    spec.plane
                ));
                IneligibleReason::Texture
            })?;
        if let Some(index) = planned.textures.iter().position(|planned| {
            planned.format == format
                && planned
                    .depth_sample
                    .as_ref()
                    .is_some_and(|sample| sample.spec == spec && sample.source == image)
        }) {
            return Ok(Some(index));
        }
        let convert = self.depth_convert(device, spec, format)?;
        match source {
            DepthSampleSource::Sampled => self.state.sampled_depth.touch(&key),
            DepthSampleSource::Pending => self.state.pending_depth.touch(&key),
            DepthSampleSource::Committed => self.state.depth.touch(&key),
        }
        let index = planned.textures.len();
        planned.textures.push(PlannedTexture {
            width: texture.width,
            height: texture.height,
            levels: 1,
            layers: 1,
            cube: false,
            format,
            source: Vec::new(),
            source_id: None,
            copies: Vec::new(),
            depth_sample: Some(DepthSamplePlan {
                spec,
                source: image,
                source_format,
                convert,
            }),
            cache_key: None,
            cached: None,
            direct: false,
            upload_bytes: 0,
        });
        Ok(Some(index))
    }

    /// The cached conversion pipeline for `spec` writing
    /// `format`, creating it on a miss. Creation failure frees
    /// exactly what was made.
    fn depth_convert(
        &mut self,
        device: &Device,
        spec: DepthSampleSpec,
        format: vk::Format,
    ) -> PlanResult<usize> {
        if let Some(index) = self
            .state
            .depth_converts
            .iter()
            .position(|convert| convert.spec == spec && convert.format == format)
        {
            return Ok(index);
        }
        if self.state.depth_converts.len() >= 128 {
            return refuse(IneligibleReason::ResourceLimit);
        }
        let words =
            wgsl_to_spirv(&depth_convert_wgsl(spec)).map_err(|_| refuse_err(IneligibleReason::LinkFailed))?;
        let d = device.handle().clone();
        let mut set_layout = vk::DescriptorSetLayout::null();
        let mut module = vk::ShaderModule::null();
        let mut layout = vk::PipelineLayout::null();
        let mut render_pass = vk::RenderPass::null();
        let built = (|| -> PlanResult<vk::Pipeline> {
            let mut bindings = Vec::with_capacity(2);
            if spec.needs_depth() {
                bindings.push((
                    0,
                    vk::DescriptorType::SAMPLED_IMAGE,
                    vk::ShaderStageFlags::FRAGMENT,
                ));
            }
            if spec.needs_stencil() {
                bindings.push((
                    1,
                    vk::DescriptorType::SAMPLED_IMAGE,
                    vk::ShaderStageFlags::FRAGMENT,
                ));
            }
            set_layout = descriptor_layout(&d, &bindings)?;
            let module_info = vk::ShaderModuleCreateInfo::default().code(&words);
            // SAFETY: module_info and the words it borrows outlive the call.
            module =
                unsafe { d.create_shader_module(&module_info, None) }.map_err(VulkanError::from)?;
            let set_layouts = [set_layout];
            let layout_info = vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts);
            // SAFETY: layout_info and the layouts it borrows outlive the call.
            layout = unsafe { d.create_pipeline_layout(&layout_info, None) }
                .map_err(VulkanError::from)?;
            // One colour attachment, cleared and stored, left in
            // attachment layout for the caller's barrier to make
            // it shader-readable. Entry and exit dependencies
            // state the edges the explicit barriers also state:
            // the retained surface's last write against the
            // fragment read, and the conversion write against
            // the sampling pass.
            let attachments = [vk::AttachmentDescription::default()
                .format(format)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                .initial_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .final_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
            let colour_refs = [vk::AttachmentReference::default()
                .attachment(0)
                .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
            let subpasses = [vk::SubpassDescription::default()
                .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
                .color_attachments(&colour_refs)];
            let dependencies = [
                vk::SubpassDependency::default()
                    .src_subpass(vk::SUBPASS_EXTERNAL)
                    .dst_subpass(0)
                    .src_stage_mask(
                        vk::PipelineStageFlags::FRAGMENT_SHADER
                            | vk::PipelineStageFlags::TRANSFER
                            | vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    )
                    .dst_stage_mask(
                        vk::PipelineStageFlags::FRAGMENT_SHADER
                            | vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    )
                    .src_access_mask(
                        vk::AccessFlags::SHADER_READ
                            | vk::AccessFlags::TRANSFER_WRITE
                            | vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                    )
                    .dst_access_mask(
                        vk::AccessFlags::SHADER_READ
                            | vk::AccessFlags::COLOR_ATTACHMENT_READ
                            | vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                    ),
                vk::SubpassDependency::default()
                    .src_subpass(0)
                    .dst_subpass(vk::SUBPASS_EXTERNAL)
                    .src_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
                    .dst_stage_mask(vk::PipelineStageFlags::FRAGMENT_SHADER)
                    .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ),
            ];
            let pass_info = vk::RenderPassCreateInfo::default()
                .attachments(&attachments)
                .subpasses(&subpasses)
                .dependencies(&dependencies);
            // SAFETY: pass_info and everything it borrows outlive the call.
            render_pass =
                unsafe { d.create_render_pass(&pass_info, None) }.map_err(VulkanError::from)?;
            let stages = [
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::VERTEX)
                    .module(module)
                    .name(c"vs"),
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::FRAGMENT)
                    .module(module)
                    .name(c"fs"),
            ];
            let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
            let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
                .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
            let viewport_state = vk::PipelineViewportStateCreateInfo::default()
                .viewport_count(1)
                .scissor_count(1);
            let rasterizer = vk::PipelineRasterizationStateCreateInfo::default()
                .polygon_mode(vk::PolygonMode::FILL)
                .cull_mode(vk::CullModeFlags::NONE)
                .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
                .line_width(1.0);
            let multisample = vk::PipelineMultisampleStateCreateInfo::default()
                .rasterization_samples(vk::SampleCountFlags::TYPE_1);
            let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
                .depth_test_enable(false)
                .depth_write_enable(false)
                .stencil_test_enable(false);
            let blend_attachments = [vk::PipelineColorBlendAttachmentState::default()
                .blend_enable(false)
                .color_write_mask(vk::ColorComponentFlags::RGBA)];
            let blend =
                vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_attachments);
            let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
            let dynamic =
                vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);
            let pipeline_info = vk::GraphicsPipelineCreateInfo::default()
                .stages(&stages)
                .vertex_input_state(&vertex_input)
                .input_assembly_state(&input_assembly)
                .viewport_state(&viewport_state)
                .rasterization_state(&rasterizer)
                .multisample_state(&multisample)
                .depth_stencil_state(&depth_stencil)
                .color_blend_state(&blend)
                .dynamic_state(&dynamic)
                .layout(layout)
                .render_pass(render_pass)
                .subpass(0);
            // SAFETY: pipeline_info and everything it borrows
            // outlive the call.
            let pipelines = unsafe {
                d.create_graphics_pipelines(self.state.pipeline_cache, &[pipeline_info], None)
            }
            .map_err(|(_, e)| VulkanError::from(e))?;
            Ok(pipelines[0])
        })();
        match built {
            Ok(pipeline) => {
                self.state.depth_converts.push(CachedDepthConvert {
                    spec,
                    format,
                    set_layout,
                    module,
                    layout,
                    pipeline,
                    render_pass,
                });
                Ok(self.state.depth_converts.len() - 1)
            }
            Err(error) => {
                // SAFETY: creation failed partway; nothing was
                // submitted naming these handles.
                unsafe {
                    if render_pass != vk::RenderPass::null() {
                        d.destroy_render_pass(render_pass, None);
                    }
                    if layout != vk::PipelineLayout::null() {
                        d.destroy_pipeline_layout(layout, None);
                    }
                    if module != vk::ShaderModule::null() {
                        d.destroy_shader_module(module, None);
                    }
                    if set_layout != vk::DescriptorSetLayout::null() {
                        d.destroy_descriptor_set_layout(set_layout, None);
                    }
                }
                Err(error)
            }
        }
    }
}

/// The retained image a scene's depth store copies into, owned
/// until execution stages it in the pending store. Declared
/// before `SceneResources` in `execute`, so on an error path the
/// resources drop first - idling the device when a submission
/// may still name this image - and only then is it destroyed.
struct StagedDepthImage {
    device: ash::Device,
    image: Option<DepthImage>,
}

impl Drop for StagedDepthImage {
    fn drop(&mut self) {
        if let Some(image) = &self.image {
            image.destroy(&self.device);
        }
    }
}

/// The retained image a scene's colour copies into, owned
/// until its fence hands it to the chain's live slot. As
/// the depth guard, it drops after the scene resources, so
/// an error path idles before it destroys.
struct StagedColourImage {
    device: ash::Device,
    image: Option<ColourImage>,
}

impl Drop for StagedColourImage {
    fn drop(&mut self) {
        if let Some(image) = &self.image {
            image.destroy(&self.device);
        }
    }
}

/// Everything one scene execution holds, destroyed in reverse order
/// on drop after an idle if a submission may still be running.
/// A set that drew whole returns to the renderer's pool instead.
struct SceneResources {
    device: ash::Device,
    colour_image: vk::Image,
    colour_memory: vk::DeviceMemory,
    colour_view: vk::ImageView,
    /// The multisampled colour attachment a multisampled pass
    /// rasterises into, resolving into `colour_image`; null at
    /// one sample, where `colour_image` is the attachment.
    msaa_image: vk::Image,
    msaa_memory: vk::DeviceMemory,
    msaa_view: vk::ImageView,
    /// The retained colour uploaded for the seed draw of a
    /// multisampled composition load; null otherwise.
    seed_image: vk::Image,
    seed_memory: vk::DeviceMemory,
    seed_view: vk::ImageView,
    /// The destination copy a destination-reading draw binds;
    /// null when no draw reads the destination.
    dest_image: vk::Image,
    dest_memory: vk::DeviceMemory,
    dest_view: vk::ImageView,
    depth_image: vk::Image,
    depth_memory: vk::DeviceMemory,
    depth_view: vk::ImageView,
    framebuffer: vk::Framebuffer,
    arena_buffer: vk::Buffer,
    arena_memory: vk::DeviceMemory,
    staging_buffer: vk::Buffer,
    staging_memory: vk::DeviceMemory,
    readback_buffer: vk::Buffer,
    readback_memory: vk::DeviceMemory,
    /// Persistent host mappings of the arena, staging and
    /// readback memories, as addresses (0 when unmapped):
    /// mapping and unmapping three buffers a pass was driver
    /// work a pooled set never needed to repeat. Unmapped in
    /// drop before the memories are freed.
    mapped: [usize; 3],
    textures: Vec<(vk::Image, vk::DeviceMemory, vk::ImageView)>,
    /// Which texture entries the retained cache owns - a hit
    /// it already held, or a miss handed to it after the
    /// fence - and this struct must therefore not destroy.
    cached_textures: Vec<bool>,
    /// Views over retained depth-stencil surfaces and the
    /// framebuffers conversions draw into, destroyed before
    /// the converted textures they name.
    convert_views: Vec<vk::ImageView>,
    convert_framebuffers: Vec<vk::Framebuffer>,
    descriptor_pool: vk::DescriptorPool,
    command_pool: vk::CommandPool,
    fence: vk::Fence,
    submitted: bool,
    /// The pooled shape and capacities, once created whole.
    meta: Option<ScenePoolMeta>,
}

impl SceneResources {
    fn new(device: &ash::Device) -> Self {
        Self {
            device: device.clone(),
            colour_image: vk::Image::null(),
            colour_memory: vk::DeviceMemory::null(),
            colour_view: vk::ImageView::null(),
            msaa_image: vk::Image::null(),
            msaa_memory: vk::DeviceMemory::null(),
            msaa_view: vk::ImageView::null(),
            seed_image: vk::Image::null(),
            seed_memory: vk::DeviceMemory::null(),
            seed_view: vk::ImageView::null(),
            dest_image: vk::Image::null(),
            dest_memory: vk::DeviceMemory::null(),
            dest_view: vk::ImageView::null(),
            depth_image: vk::Image::null(),
            depth_memory: vk::DeviceMemory::null(),
            depth_view: vk::ImageView::null(),
            framebuffer: vk::Framebuffer::null(),
            arena_buffer: vk::Buffer::null(),
            arena_memory: vk::DeviceMemory::null(),
            staging_buffer: vk::Buffer::null(),
            staging_memory: vk::DeviceMemory::null(),
            readback_buffer: vk::Buffer::null(),
            readback_memory: vk::DeviceMemory::null(),
            mapped: [0; 3],
            textures: Vec::new(),
            cached_textures: Vec::new(),
            convert_views: Vec::new(),
            convert_framebuffers: Vec::new(),
            descriptor_pool: vk::DescriptorPool::null(),
            command_pool: vk::CommandPool::null(),
            fence: vk::Fence::null(),
            submitted: false,
            meta: None,
        }
    }
}

impl Drop for SceneResources {
    fn drop(&mut self) {
        if self.submitted {
            // SAFETY: the device is live; its owner outlives this struct.
            let _ = unsafe { self.device.device_wait_idle() };
        }
        // SAFETY: every non-null handle was created on this device by
        // the execution that owns this struct, and nothing submitted
        // is still running (fence waited, idled above, or never sent).
        unsafe {
            let d = &self.device;
            if self.fence != vk::Fence::null() {
                d.destroy_fence(self.fence, None);
            }
            if self.command_pool != vk::CommandPool::null() {
                d.destroy_command_pool(self.command_pool, None);
            }
            if self.descriptor_pool != vk::DescriptorPool::null() {
                d.destroy_descriptor_pool(self.descriptor_pool, None);
            }
            for framebuffer in &self.convert_framebuffers {
                d.destroy_framebuffer(*framebuffer, None);
            }
            for view in &self.convert_views {
                d.destroy_image_view(*view, None);
            }
            for ((image, memory, view), cached) in
                self.textures.iter().zip(&self.cached_textures)
            {
                if *cached {
                    continue;
                }
                d.destroy_image_view(*view, None);
                d.destroy_image(*image, None);
                d.free_memory(*memory, None);
            }
            if self.framebuffer != vk::Framebuffer::null() {
                d.destroy_framebuffer(self.framebuffer, None);
            }
            for (buffer, memory, mapped) in [
                (self.readback_buffer, self.readback_memory, self.mapped[2]),
                (self.staging_buffer, self.staging_memory, self.mapped[1]),
                (self.arena_buffer, self.arena_memory, self.mapped[0]),
            ] {
                if mapped != 0 {
                    d.unmap_memory(memory);
                }
                if buffer != vk::Buffer::null() {
                    d.destroy_buffer(buffer, None);
                }
                if memory != vk::DeviceMemory::null() {
                    d.free_memory(memory, None);
                }
            }
            if self.depth_view != vk::ImageView::null() {
                d.destroy_image_view(self.depth_view, None);
            }
            if self.depth_image != vk::Image::null() {
                d.destroy_image(self.depth_image, None);
            }
            if self.depth_memory != vk::DeviceMemory::null() {
                d.free_memory(self.depth_memory, None);
            }
            if self.dest_view != vk::ImageView::null() {
                d.destroy_image_view(self.dest_view, None);
            }
            if self.dest_image != vk::Image::null() {
                d.destroy_image(self.dest_image, None);
            }
            if self.dest_memory != vk::DeviceMemory::null() {
                d.free_memory(self.dest_memory, None);
            }
            if self.seed_view != vk::ImageView::null() {
                d.destroy_image_view(self.seed_view, None);
            }
            if self.seed_image != vk::Image::null() {
                d.destroy_image(self.seed_image, None);
            }
            if self.seed_memory != vk::DeviceMemory::null() {
                d.free_memory(self.seed_memory, None);
            }
            if self.msaa_view != vk::ImageView::null() {
                d.destroy_image_view(self.msaa_view, None);
            }
            if self.msaa_image != vk::Image::null() {
                d.destroy_image(self.msaa_image, None);
            }
            if self.msaa_memory != vk::DeviceMemory::null() {
                d.free_memory(self.msaa_memory, None);
            }
            if self.colour_view != vk::ImageView::null() {
                d.destroy_image_view(self.colour_view, None);
            }
            if self.colour_image != vk::Image::null() {
                d.destroy_image(self.colour_image, None);
            }
            if self.colour_memory != vk::DeviceMemory::null() {
                d.free_memory(self.colour_memory, None);
            }
        }
    }
}

/// Copy `bytes` into a persistent host mapping at `offset`.
/// The mapping is host-visible and coherent and sized for the
/// write by the pool shape that created it, and nothing
/// submitted reads it yet (or, for readback, the fence proved
/// the copy finished).
fn write_mapped(mapped: usize, offset: usize, bytes: &[u8]) {
    debug_assert!(mapped != 0);
    // SAFETY: as above; the caller owns the mapping's buffer
    // and no submission names it while this runs.
    unsafe {
        std::ptr::copy_nonoverlapping(
            bytes.as_ptr(),
            (mapped as *mut u8).add(offset),
            bytes.len(),
        );
    }
}

/// One submitted scene whose fence has not been waited yet:
/// its plan, resources and staged depth stay alive until
/// `finish_scene` proves the submission done and applies the
/// bookkeeping a waited scene always applied, in pass order.
struct InFlight {
    planned: PlannedScene,
    res: SceneResources,
    staged: StagedDepthImage,
    staged_colour: StagedColourImage,
    /// The retained colour image's handle, known at
    /// submission so a later pass can compose onto or
    /// sample it before this fence is waited.
    colour_ref: Option<ColourRef>,
    readback_size: u64,
}

impl GxmSceneRenderer {
    /// Create the scene's resources, record uploads and draws,
    /// and submit without waiting: the caller decides when the
    /// fence is waited, so a chain's independent passes overlap
    /// the CPU planning of the next instead of stalling on
    /// every pass's readback in turn.
    fn submit_scene(
        &mut self,
        device: &Device,
        planned: PlannedScene,
    ) -> Result<InFlight, VulkanError> {
        // A multisampled composition load clears its samples
        // and seeds them inside the pass, so it takes the clear
        // variant; only a single-sample load loads its image.
        let needs_dest = planned.draws.iter().any(|draw| draw.needs_dest);
        let render_pass = self.render_pass_preserving(
            device,
            planned.depth_format,
            planned.colour,
            planned.samples,
            planned.start.loads() && planned.samples == 1,
            planned.depth_load.is_some(),
            planned.depth_store.is_some() || planned.depth_sample_store.is_some(),
            needs_dest,
        )?;
        // The resumed pass after a destination copy loads both
        // attachments exactly as the split left them.
        let resume_pass = if needs_dest {
            Some(self.render_pass_preserving(
                device,
                planned.depth_format,
                planned.colour,
                planned.samples,
                true,
                true,
                planned.depth_store.is_some() || planned.depth_sample_store.is_some(),
                true,
            )?)
        } else {
            None
        };
        let d = device.handle().clone();
        let mut staged = StagedDepthImage {
            device: d.clone(),
            image: None,
        };
        let mut staged_colour = StagedColourImage {
            device: d.clone(),
            image: None,
        };
        // The fixed resources come from the pool when a set of
        // this exact shape already drew whole, and are created
        // whole otherwise; either way they are this scene's
        // alone until it recycles or drops them.
        let needs = scene_needs(&planned, render_pass, needs_dest);
        let mut res = match self
            .pooled
            .iter()
            .position(|held| held.meta.is_some_and(|meta| meta.fits(&needs)))
        {
            Some(index) => self.pooled.swap_remove(index),
            None => create_scene_resources(device, &planned, &needs)?,
        };
        // The image this scene's depth-stencil is retained in,
        // for a hand-off store or a later sample alike. The
        // creation helper binds a view copies never use, so it
        // goes at once; the attachment usage stays because a
        // view may not be created over a transfer-only image,
        // and sampled usage rides along where the format
        // allows it, for a later conversion to read.
        if planned.depth_store.is_some() || planned.depth_sample_store.is_some() {
            let (image, memory, view) = create_image(
                device,
                planned.width,
                planned.height,
                planned.depth_format,
                vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
                    | vk::ImageUsageFlags::TRANSFER_SRC
                    | vk::ImageUsageFlags::TRANSFER_DST
                    | if planned.depth_store_sampleable {
                        vk::ImageUsageFlags::SAMPLED
                    } else {
                        vk::ImageUsageFlags::empty()
                    },
                depth_aspect(planned.depth_format),
            )?;
            // SAFETY: the view was just created and nothing names
            // it; the image outlives it in the guard.
            unsafe { d.destroy_image_view(view, None) };
            staged.image = Some(DepthImage { image, memory });
        }
        // The image this scene's colour is retained in, for
        // composition, sampling or the next frame: pooled by
        // shape where a replaced surface left one, created
        // whole otherwise. Sampled usage rides along where
        // the format allows it, for a direct sample.
        if planned.retain_colour {
            let sampleable = device
                .format_features(planned.colour.format())
                .contains(vk::FormatFeatureFlags::SAMPLED_IMAGE);
            staged_colour.image = Some(
                match take_pooled_colour(
                    &mut self.colour_pool,
                    planned.width,
                    planned.height,
                    planned.colour,
                    sampleable,
                ) {
                    Some(image) => image,
                    None => {
                        let (image, memory, view) = create_image(
                            device,
                            planned.width,
                            planned.height,
                            planned.colour.format(),
                            vk::ImageUsageFlags::TRANSFER_SRC
                                | vk::ImageUsageFlags::TRANSFER_DST
                                | if sampleable {
                                    vk::ImageUsageFlags::SAMPLED
                                } else {
                                    vk::ImageUsageFlags::empty()
                                },
                            vk::ImageAspectFlags::COLOR,
                        )?;
                        ColourImage {
                            image,
                            memory,
                            view,
                            width: planned.width,
                            height: planned.height,
                            kind: planned.colour,
                            sampleable,
                            initialized: false,
                        }
                    }
                },
            );
        }
        if !planned.arena.is_empty() {
            write_mapped(res.mapped[0], 0, &planned.arena);
        }
        // Texture staging first, then the composition seed: the
        // record step copies it from this offset into the colour
        // target before the load pass begins.
        let seed_offset = planned.staging.len() as u64;
        let seed_bytes: &[u8] = match &planned.start {
            ColourStart::LoadCpu(pixels) => pixels,
            ColourStart::Clear(_) | ColourStart::LoadGpu(_) => &[],
        };
        if !planned.staging.is_empty() {
            write_mapped(res.mapped[1], 0, &planned.staging);
        }
        if !seed_bytes.is_empty() {
            write_mapped(res.mapped[1], seed_offset as usize, seed_bytes);
        }
        let readback_size = needs.buffers[2];

        for texture in &planned.textures {
            if let Some((image, view)) = texture.cached {
                res.textures.push((image, vk::DeviceMemory::null(), view));
                res.cached_textures.push(true);
                continue;
            }
            res.cached_textures.push(false);
            // A converted depth image is a colour attachment
            // first and a sampled image after; an uploaded one
            // is a transfer destination first.
            let usage = if texture.depth_sample.is_some() {
                vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::COLOR_ATTACHMENT
            } else {
                vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST
            };
            res.textures.push(create_image_layers(
                device,
                texture.width,
                texture.height,
                texture.levels,
                texture.layers,
                texture.cube,
                texture.format,
                usage,
                vk::ImageAspectFlags::COLOR,
            )?);
        }

        // The composition seed of a multisampled load: its
        // pipeline from the cache and one sampled-image set.
        let seed_pipeline = if planned.samples > 1 && planned.start.loads() {
            Some(self.seed_pipeline(
                device,
                planned.samples,
                planned.depth_format,
                planned.colour,
                render_pass,
            )?)
        } else {
            None
        };
        // Every descriptor set the scene binds, allocated in
        // one call and written in one update: per draw, an
        // allocate and an update apiece was hundreds of driver
        // calls a frame for state the pool already held.
        // Layout order: four sets a draw, one a conversion,
        // one the seed.
        let convert_count = planned
            .textures
            .iter()
            .filter(|texture| texture.depth_sample.is_some())
            .count();
        let mut layouts: Vec<vk::DescriptorSetLayout> =
            Vec::with_capacity(planned.draws.len() * 4 + convert_count + 1);
        for draw in &planned.draws {
            layouts.extend_from_slice(&self.state.pipelines[draw.pipeline].layouts);
        }
        for texture in &planned.textures {
            if let Some(sample) = &texture.depth_sample {
                layouts.push(self.state.depth_converts[sample.convert].set_layout);
            }
        }
        if let Some(index) = seed_pipeline {
            layouts.push(self.state.seed_pipelines[index].set_layout);
        }
        let sets = if layouts.is_empty() {
            Vec::new()
        } else {
            let set_info = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(res.descriptor_pool)
                .set_layouts(&layouts);
            // SAFETY: set_info outlives the call; the pool holds
            // at least these sets and descriptors.
            unsafe { d.allocate_descriptor_sets(&set_info) }?
        };
        let draw_sets: Vec<[vk::DescriptorSet; 4]> = sets
            .chunks_exact(4)
            .take(planned.draws.len())
            .map(|sets| [sets[0], sets[1], sets[2], sets[3]])
            .collect();
        let mut convert_sets: Vec<Option<(vk::DescriptorSet, vk::Framebuffer)>> =
            Vec::with_capacity(planned.textures.len());
        // Infos first, whole, so the writes below can borrow
        // them without a reallocation moving what they name.
        let mut buffer_infos: Vec<vk::DescriptorBufferInfo> = Vec::new();
        let mut image_infos: Vec<vk::DescriptorImageInfo> = Vec::new();
        for draw in &planned.draws {
            for (_, _, offset, range, _) in &draw.uniforms {
                buffer_infos.push(
                    vk::DescriptorBufferInfo::default()
                        .buffer(res.arena_buffer)
                        .offset(*offset)
                        .range(*range),
                );
            }
            for (_, texture, sampler) in &draw.textures {
                image_infos.push(
                    vk::DescriptorImageInfo::default()
                        .sampler(*sampler)
                        .image_view(res.textures[*texture].2)
                        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
                );
            }
        }
        let dest_info = vk::DescriptorImageInfo::default()
            .image_view(res.dest_view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
        // Conversion source views and framebuffers, aligned
        // with `planned.textures`; their infos join the batch.
        let mut convert_infos: Vec<vk::DescriptorImageInfo> = Vec::new();
        let mut convert_writes: Vec<(vk::DescriptorSet, u32, usize)> = Vec::new();
        let mut next_set = planned.draws.len() * 4;
        for (index, texture) in planned.textures.iter().enumerate() {
            let Some(sample) = &texture.depth_sample else {
                convert_sets.push(None);
                continue;
            };
            let convert = &self.state.depth_converts[sample.convert];
            let set = sets[next_set];
            next_set += 1;
            for (binding, aspect, wanted) in [
                (0, vk::ImageAspectFlags::DEPTH, sample.spec.needs_depth()),
                (
                    1,
                    vk::ImageAspectFlags::STENCIL,
                    sample.spec.needs_stencil(),
                ),
            ] {
                if !wanted {
                    continue;
                }
                let view_info = vk::ImageViewCreateInfo::default()
                    .image(sample.source)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(sample.source_format)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: aspect,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    });
                // SAFETY: view_info outlives the call and names
                // the retained surface, which outlives the
                // submission through the depth stores.
                let view = unsafe { d.create_image_view(&view_info, None) }?;
                res.convert_views.push(view);
                convert_writes.push((set, binding, convert_infos.len()));
                convert_infos.push(
                    vk::DescriptorImageInfo::default()
                        .image_view(view)
                        .image_layout(vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL),
                );
            }
            let attachments = [res.textures[index].2];
            let framebuffer_info = vk::FramebufferCreateInfo::default()
                .render_pass(convert.render_pass)
                .attachments(&attachments)
                .width(texture.width)
                .height(texture.height)
                .layers(1);
            // SAFETY: framebuffer_info outlives the call and
            // names the converted texture's live view.
            let framebuffer = unsafe { d.create_framebuffer(&framebuffer_info, None) }?;
            res.convert_framebuffers.push(framebuffer);
            convert_sets.push(Some((set, framebuffer)));
        }
        let seed_info = vk::DescriptorImageInfo::default()
            .image_view(res.seed_view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
        let seed_set = seed_pipeline.map(|index| (index, sets[next_set]));
        let mut writes: Vec<vk::WriteDescriptorSet> = Vec::new();
        let (mut buffer_at, mut image_at) = (0usize, 0usize);
        for (draw, sets) in planned.draws.iter().zip(&draw_sets) {
            for (set, binding, _, _, ty) in &draw.uniforms {
                writes.push(
                    vk::WriteDescriptorSet::default()
                        .dst_set(sets[*set as usize])
                        .dst_binding(*binding)
                        .descriptor_type(*ty)
                        .buffer_info(std::slice::from_ref(&buffer_infos[buffer_at])),
                );
                buffer_at += 1;
            }
            for (binding, _, _) in &draw.textures {
                writes.push(
                    vk::WriteDescriptorSet::default()
                        .dst_set(sets[2])
                        .dst_binding(*binding)
                        .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                        .image_info(std::slice::from_ref(&image_infos[image_at])),
                );
                writes.push(
                    vk::WriteDescriptorSet::default()
                        .dst_set(sets[2])
                        .dst_binding(binding + 1)
                        .descriptor_type(vk::DescriptorType::SAMPLER)
                        .image_info(std::slice::from_ref(&image_infos[image_at])),
                );
                image_at += 1;
            }
            if draw.needs_dest {
                writes.push(
                    vk::WriteDescriptorSet::default()
                        .dst_set(sets[3])
                        .dst_binding(1)
                        .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                        .image_info(std::slice::from_ref(&dest_info)),
                );
            }
        }
        for (set, binding, info) in &convert_writes {
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(*set)
                    .dst_binding(*binding)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .image_info(std::slice::from_ref(&convert_infos[*info])),
            );
        }
        if let Some((_, set)) = seed_set {
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .image_info(std::slice::from_ref(&seed_info)),
            );
        }
        if !writes.is_empty() {
            // SAFETY: writes and the infos they borrow outlive
            // the call, and the sets are not in use yet.
            unsafe { d.update_descriptor_sets(&writes, &[]) };
        }

        let command_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(res.command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: command_info outlives the call.
        let command = unsafe { d.allocate_command_buffers(&command_info) }?[0];
        let begin_info = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: the command buffer was just allocated.
        unsafe { d.begin_command_buffer(command, &begin_info) }?;
        let store_image = staged.image.as_ref().map(|image| image.image);
        let store_colour = staged_colour
            .image
            .as_ref()
            .map(|image| (image.image, image.initialized));
        self.record(
            device,
            &planned,
            &res,
            render_pass,
            command,
            &draw_sets,
            &convert_sets,
            seed_offset,
            store_image,
            store_colour,
            seed_set,
            resume_pass,
        );
        // SAFETY: recording continues on the live command buffer.
        unsafe { d.end_command_buffer(command) }?;

        let commands = [command];
        let submit = vk::SubmitInfo::default().command_buffers(&commands);
        {
            let _queue = device.lock_queue();
            res.submitted = true;
            // SAFETY: submit outlives the call; the queue lock is held
            // and everything recorded outlives the fence wait in
            // `finish_scene`, which owns the resources until then.
            unsafe { d.queue_submit(device.graphics_queue(), &[submit], res.fence) }?;
        }
        let colour_ref = staged_colour
            .image
            .as_ref()
            .map(|image| image.reference(planned.guest_format));
        Ok(InFlight {
            planned,
            res,
            staged,
            staged_colour,
            colour_ref,
            readback_size,
        })
    }

    /// Wait one submitted scene's fence (unless the caller
    /// already waited every fence together) and apply its
    /// bookkeeping in the order a waited scene always did:
    /// texture retention, depth staging, retirement, readback.
    fn finish_scene(
        &mut self,
        device: &Device,
        flight: InFlight,
        waited: bool,
    ) -> Result<(Vec<u8>, Option<ColourImage>), VulkanError> {
        let InFlight {
            mut planned,
            mut res,
            mut staged,
            mut staged_colour,
            colour_ref: _,
            readback_size,
        } = flight;
        let d = device.handle().clone();
        if !waited {
            // SAFETY: the fence was submitted on this device and
            // nothing has waited or reset it since.
            unsafe { d.wait_for_fences(&[res.fence], true, u64::MAX) }?;
        }
        res.submitted = false;
        // The fence proves nothing submitted still reads a
        // texture, so this scene's uploads move into the
        // retained cache and whatever they evict - including
        // a hit this very scene sampled - destroys now. A
        // scene that failed before the fence retains nothing:
        // its uploads die with `res` as they always did.
        for (index, texture) in planned.textures.iter_mut().enumerate() {
            let Some(key) = texture.cache_key else {
                continue;
            };
            if texture.cached.is_some() {
                continue;
            }
            let (image, memory, view) = res.textures[index];
            res.cached_textures[index] = true;
            let evicted = self.state.textures.insert(
                key,
                std::mem::take(&mut texture.source),
                texture.source_id.take(),
                texture.upload_bytes,
                CachedTextureImage {
                    image,
                    memory,
                    view,
                },
            );
            for old in evicted {
                old.destroy(&d);
            }
        }
        // The fence proves both depth copies finished: the store
        // stages for the rest of the chain, retiring the older
        // depth and colour surfaces it supersedes (destroyed now
        // that nothing submitted names them), a surface kept
        // only for a later sample stages in the sampled store
        // without retiring the hand-off surfaces it never
        // overwrote in guest memory, the load marks its surface
        // used, and the colour write retires the depth surfaces
        // it overwrote, sparing this pass's own staged store. A
        // later refusal still discards the staged stores
        // uncommitted and invalidates the named surfaces whole.
        let destroy_device = d.clone();
        let mut destroy = |old: DepthImage| old.destroy(&destroy_device);
        let mut destroy_colour =
            colour_recycler(&mut self.colour_pool, destroy_device.clone());
        if let (Some(key), Some(image)) = (planned.depth_store, staged.image.take()) {
            stage_depth(
                &mut self.state.pending_depth,
                &mut self.state.depth,
                &mut self.state.sampled_depth,
                &mut self.state.retained,
                key,
                planned.stencil_addr,
                image,
                depth_bytes(planned.width, planned.height),
                &mut destroy,
                &mut destroy_colour,
            );
        } else if let (Some(key), Some(image)) = (planned.depth_sample_store, staged.image.take()) {
            self.state.sampled_depth.stage(
                key,
                planned.stencil_addr,
                image,
                depth_bytes(planned.width, planned.height),
                &mut destroy,
            );
        }
        if let Some((key, _)) = planned.depth_load {
            self.state.pending_depth.touch(&key);
            self.state.depth.touch(&key);
        }
        if planned.writes_colour {
            colour_written(
                &mut self.state.pending_depth,
                &mut self.state.depth,
                &mut self.state.sampled_depth,
                &mut self.state.retained,
                planned.colour_addr,
                planned.colour_range,
                planned.depth_store,
                planned.depth_sample_store,
                &mut destroy,
                &mut destroy_colour,
            );
        }
        // Only a pass the chain marked for the CPU reads
        // back; the rest hand their retained image on and
        // their pixels never cross.
        let mut pixels = if planned.readback {
            // SAFETY: the readback mapping is host-visible
            // and coherent, sized for the copy, and the
            // fence proves the copy finished.
            unsafe {
                std::slice::from_raw_parts(
                    res.mapped[2] as *const u8,
                    readback_size as usize,
                )
                .to_vec()
            }
        } else {
            Vec::new()
        };
        fix_alpha_not_stored(planned.guest_format, &mut pixels);
        let mut retained = staged_colour.image.take();
        if let Some(image) = &mut retained {
            image.initialized = true;
        }
        recycle_scene_resources(&d, &mut self.pooled, res);
        Ok((pixels, retained))
    }

    /// Wait every in-flight fence together, then finish the
    /// passes in submission order into their target entries.
    /// One wait for the chain instead of one a pass: the GPU
    /// runs the passes back to back while the CPU planned
    /// ahead, and only a pass that needs an earlier pass's
    /// bytes or bookkeeping forces this early.
    fn drain_flights(
        &mut self,
        device: &Device,
        flights: &mut Vec<(usize, InFlight)>,
        targets: &mut [GxmChainTarget],
        live: &mut [LiveColour],
    ) -> Result<(), VulkanError> {
        if flights.is_empty() {
            return Ok(());
        }
        let fences: Vec<vk::Fence> = flights.iter().map(|(_, flight)| flight.res.fence).collect();
        // SAFETY: every fence was submitted on this device and
        // none has been waited or reset since.
        unsafe {
            device
                .handle()
                .wait_for_fences(&fences, true, u64::MAX)
        }?;
        for (index, flight) in flights.drain(..) {
            let (pixels, retained) = self.finish_scene(device, flight, true)?;
            if !pixels.is_empty() {
                targets[index].rgba = pixels.into();
                live[index].cpu = Some(targets[index].rgba.clone());
            }
            live[index].owned = retained;
        }
        Ok(())
    }

    fn record(
        &self,
        device: &Device,
        planned: &PlannedScene,
        res: &SceneResources,
        render_pass: vk::RenderPass,
        command: vk::CommandBuffer,
        draw_sets: &[[vk::DescriptorSet; 4]],
        convert_sets: &[Option<(vk::DescriptorSet, vk::Framebuffer)>],
        seed_offset: u64,
        store_image: Option<vk::Image>,
        store_colour: Option<(vk::Image, bool)>,
        seed_set: Option<(usize, vk::DescriptorSet)>,
        resume_pass: Option<vk::RenderPass>,
    ) {
        let d = device.handle();
        // SAFETY: recording on the live command buffer; every resource
        // named outlives the submission through `res`, the pipeline
        // cache, the sampler cache, the conversion cache and the
        // depth stores - the load and conversion sources rest in
        // transfer-source layout, their last write made visible
        // by the store barrier and the fence every scene waits,
        // and the store image is held by the caller's guard
        // until it stages.
        unsafe {
            // One depth-stencil layout transition, both aspects
            // of the named format.
            let depth_barrier = |src_stage,
                                 dst_stage,
                                 src_access,
                                 dst_access,
                                 old_layout,
                                 new_layout,
                                 image,
                                 aspect| {
                d.cmd_pipeline_barrier(
                    command,
                    src_stage,
                    dst_stage,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[vk::ImageMemoryBarrier::default()
                        .src_access_mask(src_access)
                        .dst_access_mask(dst_access)
                        .old_layout(old_layout)
                        .new_layout(new_layout)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(image)
                        .subresource_range(vk::ImageSubresourceRange {
                            aspect_mask: aspect,
                            base_mip_level: 0,
                            level_count: 1,
                            base_array_layer: 0,
                            layer_count: 1,
                        })],
                );
            };
            // One colour layout transition, for retained
            // images resting in transfer-source layout.
            let colour_barrier = |src_stage,
                                  dst_stage,
                                  src_access,
                                  dst_access,
                                  old_layout,
                                  new_layout,
                                  image| {
                d.cmd_pipeline_barrier(
                    command,
                    src_stage,
                    dst_stage,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[vk::ImageMemoryBarrier::default()
                        .src_access_mask(src_access)
                        .dst_access_mask(dst_access)
                        .old_layout(old_layout)
                        .new_layout(new_layout)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(image)
                        .subresource_range(vk::ImageSubresourceRange {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            base_mip_level: 0,
                            level_count: 1,
                            base_array_layer: 0,
                            layer_count: 1,
                        })],
                );
            };
            // Depth conversions first: the retained surface is
            // read in read-only layout and restored to its
            // resting transfer-source layout, so a depth load
            // later in this command buffer and every later
            // scene find it where they expect. The converted
            // image is made shader-readable for the pass.
            for ((texture, (image, _, _)), convert_set) in
                planned.textures.iter().zip(&res.textures).zip(convert_sets)
            {
                let (Some(sample), Some((set, framebuffer))) = (&texture.depth_sample, convert_set)
                else {
                    continue;
                };
                let convert = &self.state.depth_converts[sample.convert];
                depth_barrier(
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::SHADER_READ,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                    sample.source,
                    depth_aspect(sample.source_format),
                );
                let colour_range = vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                };
                d.cmd_pipeline_barrier(
                    command,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[vk::ImageMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::empty())
                        .dst_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
                        .old_layout(vk::ImageLayout::UNDEFINED)
                        .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(*image)
                        .subresource_range(colour_range)],
                );
                let clears = [vk::ClearValue {
                    color: vk::ClearColorValue { float32: [0.0; 4] },
                }];
                let pass_begin = vk::RenderPassBeginInfo::default()
                    .render_pass(convert.render_pass)
                    .framebuffer(*framebuffer)
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D {
                            width: texture.width,
                            height: texture.height,
                        },
                    })
                    .clear_values(&clears);
                d.cmd_begin_render_pass(command, &pass_begin, vk::SubpassContents::INLINE);
                d.cmd_bind_pipeline(command, vk::PipelineBindPoint::GRAPHICS, convert.pipeline);
                d.cmd_bind_descriptor_sets(
                    command,
                    vk::PipelineBindPoint::GRAPHICS,
                    convert.layout,
                    0,
                    &[*set],
                    &[],
                );
                d.cmd_set_viewport(
                    command,
                    0,
                    &[vk::Viewport {
                        x: 0.0,
                        y: 0.0,
                        width: texture.width as f32,
                        height: texture.height as f32,
                        min_depth: 0.0,
                        max_depth: 1.0,
                    }],
                );
                d.cmd_set_scissor(
                    command,
                    0,
                    &[vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D {
                            width: texture.width,
                            height: texture.height,
                        },
                    }],
                );
                d.cmd_draw(command, 3, 1, 0, 0);
                d.cmd_end_render_pass(command);
                d.cmd_pipeline_barrier(
                    command,
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[vk::ImageMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
                        .dst_access_mask(vk::AccessFlags::SHADER_READ)
                        .old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                        .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(*image)
                        .subresource_range(colour_range)],
                );
                depth_barrier(
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::SHADER_READ,
                    vk::AccessFlags::TRANSFER_READ,
                    vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    sample.source,
                    depth_aspect(sample.source_format),
                );
            }
            // Composition seed: the target's earlier image,
            // copied in whole before the pass, from its
            // retained GPU image or, for an F11F11F10 alpha
            // lane, from materialised bytes in staging. At
            // one sample it lands in the colour attachment
            // the load pass reads; under multisampling it
            // lands in the seed texture the seed draw writes
            // into every sample inside the pass.
            if planned.start.loads() {
                let multisampled = planned.samples > 1;
                let image = if multisampled {
                    res.seed_image
                } else {
                    res.colour_image
                };
                colour_barrier(
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::empty(),
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    image,
                );
                match &planned.start {
                    ColourStart::LoadGpu(colour) => {
                        // The retained image rests in
                        // transfer-source layout; this states
                        // its store copy's write against the
                        // seed copy's read across submissions.
                        colour_barrier(
                            vk::PipelineStageFlags::TRANSFER,
                            vk::PipelineStageFlags::TRANSFER,
                            vk::AccessFlags::TRANSFER_WRITE,
                            vk::AccessFlags::TRANSFER_READ,
                            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                            colour.image,
                        );
                        d.cmd_copy_image(
                            command,
                            colour.image,
                            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                            image,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            &[vk::ImageCopy::default()
                                .src_subresource(vk::ImageSubresourceLayers {
                                    aspect_mask: vk::ImageAspectFlags::COLOR,
                                    mip_level: 0,
                                    base_array_layer: 0,
                                    layer_count: 1,
                                })
                                .dst_subresource(vk::ImageSubresourceLayers {
                                    aspect_mask: vk::ImageAspectFlags::COLOR,
                                    mip_level: 0,
                                    base_array_layer: 0,
                                    layer_count: 1,
                                })
                                .extent(vk::Extent3D {
                                    width: planned.width,
                                    height: planned.height,
                                    depth: 1,
                                })],
                        );
                    }
                    _ => {
                        d.cmd_copy_buffer_to_image(
                            command,
                            res.staging_buffer,
                            image,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            &[vk::BufferImageCopy::default()
                                .buffer_offset(seed_offset)
                                .image_subresource(vk::ImageSubresourceLayers {
                                    aspect_mask: vk::ImageAspectFlags::COLOR,
                                    mip_level: 0,
                                    base_array_layer: 0,
                                    layer_count: 1,
                                })
                                .image_extent(vk::Extent3D {
                                    width: planned.width,
                                    height: planned.height,
                                    depth: 1,
                                })],
                        );
                    }
                }
                colour_barrier(
                    vk::PipelineStageFlags::TRANSFER,
                    if multisampled {
                        vk::PipelineStageFlags::FRAGMENT_SHADER
                    } else {
                        vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                    },
                    vk::AccessFlags::TRANSFER_WRITE,
                    if multisampled {
                        vk::AccessFlags::SHADER_READ
                    } else {
                        vk::AccessFlags::COLOR_ATTACHMENT_READ
                            | vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                    },
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    if multisampled {
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
                    } else {
                        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
                    },
                    image,
                );
            }

            // The seed copy precedes the texture barriers:
            // a pass may sample the very surface it composes
            // onto, and the copy must read that image in its
            // resting layout before a direct bind moves it
            // to shader-read.
            // Texture uploads: host staging to transfer, copy every
            // level of every layer, then make them shader-readable.
            for (texture, (image, _, _)) in planned.textures.iter().zip(&res.textures) {
                if texture.depth_sample.is_some() {
                    continue;
                }
                let range = vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: texture.levels,
                    base_array_layer: 0,
                    layer_count: texture.layers,
                };
                if texture.cached.is_some() {
                    if texture.direct {
                        // A retained colour image rests in
                        // transfer-source layout; make it
                        // shader-readable for this pass. The
                        // writer's store barrier states the
                        // write against this read across
                        // submissions on the same queue.
                        colour_barrier(
                            vk::PipelineStageFlags::TRANSFER,
                            vk::PipelineStageFlags::VERTEX_SHADER
                                | vk::PipelineStageFlags::FRAGMENT_SHADER,
                            vk::AccessFlags::TRANSFER_WRITE,
                            vk::AccessFlags::SHADER_READ,
                            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                            *image,
                        );
                        continue;
                    }
                    // A retained image rests shader-readable
                    // from its upload submission, whose fence
                    // was waited; this barrier orders this
                    // scene's reads after that work.
                    d.cmd_pipeline_barrier(
                        command,
                        vk::PipelineStageFlags::VERTEX_SHADER
                            | vk::PipelineStageFlags::FRAGMENT_SHADER,
                        vk::PipelineStageFlags::VERTEX_SHADER
                            | vk::PipelineStageFlags::FRAGMENT_SHADER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &[vk::ImageMemoryBarrier::default()
                            .src_access_mask(vk::AccessFlags::SHADER_READ)
                            .dst_access_mask(vk::AccessFlags::SHADER_READ)
                            .old_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                            .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .image(*image)
                            .subresource_range(range)],
                    );
                    continue;
                }
                d.cmd_pipeline_barrier(
                    command,
                    vk::PipelineStageFlags::HOST,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[vk::ImageMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::HOST_WRITE)
                        .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                        .old_layout(vk::ImageLayout::UNDEFINED)
                        .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(*image)
                        .subresource_range(range)],
                );
                let copies: Vec<vk::BufferImageCopy> = texture
                    .copies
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
                d.cmd_copy_buffer_to_image(
                    command,
                    res.staging_buffer,
                    *image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &copies,
                );
                d.cmd_pipeline_barrier(
                    command,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[vk::ImageMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                        .dst_access_mask(vk::AccessFlags::SHADER_READ)
                        .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                        .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(*image)
                        .subresource_range(range)],
                );
            }

            // Depth load: the retained surface copied into the
            // attachment whole, then handed to the pass in
            // attachment layout for its LOAD operations. The
            // retained image itself stays in transfer-source
            // layout for the next load.
            if let Some((_, source)) = planned.depth_load {
                // The retained image rests in transfer-source
                // layout; this states the store copy's write
                // against the load copy's read across submissions.
                depth_barrier(
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::TRANSFER_READ,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    source,
                    depth_aspect(planned.depth_format),
                );
                depth_barrier(
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::empty(),
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    res.depth_image,
                    depth_aspect(planned.depth_format),
                );
                d.cmd_copy_image(
                    command,
                    source,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    res.depth_image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &depth_copy_regions(planned.depth_format, planned.width, planned.height),
                );
                depth_barrier(
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                        | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                        | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                    res.depth_image,
                    depth_aspect(planned.depth_format),
                );
            }

            let clears = [
                vk::ClearValue {
                    color: if planned.colour == ColourKind::Raw64 {
                        vk::ClearColorValue { uint32: [0; 4] }
                    } else {
                        vk::ClearColorValue {
                        // Ignored under LOAD; named only for CLEAR.
                        float32: match planned.start {
                            ColourStart::Clear(clear) => clear,
                            ColourStart::LoadGpu(_) | ColourStart::LoadCpu(_) => [0.0; 4],
                        },
                        }
                    },
                },
                vk::ClearValue {
                    depth_stencil: vk::ClearDepthStencilValue {
                        depth: planned.depth_clear,
                        stencil: planned.stencil_clear as u32,
                    },
                },
            ];
            let pass_begin = vk::RenderPassBeginInfo::default()
                .render_pass(render_pass)
                .framebuffer(res.framebuffer)
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent: vk::Extent2D {
                        width: planned.width,
                        height: planned.height,
                    },
                })
                .clear_values(&clears);
            d.cmd_begin_render_pass(command, &pass_begin, vk::SubpassContents::INLINE);
            // The multisampled composition seed: every sample
            // starts from the retained texel, so the guest draws
            // compose onto it and the resolve returns uncovered
            // texels exactly as retained.
            if let Some((index, set)) = seed_set {
                let seed = &self.state.seed_pipelines[index];
                d.cmd_bind_pipeline(command, vk::PipelineBindPoint::GRAPHICS, seed.pipeline);
                d.cmd_bind_descriptor_sets(
                    command,
                    vk::PipelineBindPoint::GRAPHICS,
                    seed.layout,
                    0,
                    &[set],
                    &[],
                );
                d.cmd_set_viewport(
                    command,
                    0,
                    &[vk::Viewport {
                        x: 0.0,
                        y: 0.0,
                        width: planned.width as f32,
                        height: planned.height as f32,
                        min_depth: 0.0,
                        max_depth: 1.0,
                    }],
                );
                d.cmd_set_scissor(
                    command,
                    0,
                    &[vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D {
                            width: planned.width,
                            height: planned.height,
                        },
                    }],
                );
                d.cmd_draw(command, 3, 1, 0, 0);
            }
            // Destination reads split the pass: the attachment
            // as it stands before such a draw is copied whole
            // into the destination image the draw binds, then
            // the pass resumes loading both attachments. The
            // clear, load and seed make the first segment dirty
            // too, and every draw dirties the copy again.
            let mut dest_dirty = true;
            let mut dest_copied = false;
            // Dynamic state already bound: a run of draws
            // through one pipeline at one viewport rebinds
            // only its descriptor sets and buffers.
            let mut bound_pipeline: Option<usize> = None;
            let mut bound_viewport: Option<[u32; 6]> = None;
            let mut bound_scissor: Option<vk::Rect2D> = None;
            let mut bound_stencil: Option<(u32, u32)> = None;
            for (draw, sets) in planned.draws.iter().zip(draw_sets) {
                if draw.needs_dest && dest_dirty {
                    let resume = resume_pass.expect("planned with a destination read");
                    d.cmd_end_render_pass(command);
                    let colour_range = vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    };
                    let source = if planned.samples > 1 {
                        res.msaa_image
                    } else {
                        res.colour_image
                    };
                    let barrier = |src_stage, dst_stage, src_access, dst_access, old, new, image| {
                        d.cmd_pipeline_barrier(
                            command,
                            src_stage,
                            dst_stage,
                            vk::DependencyFlags::empty(),
                            &[],
                            &[],
                            &[vk::ImageMemoryBarrier::default()
                                .src_access_mask(src_access)
                                .dst_access_mask(dst_access)
                                .old_layout(old)
                                .new_layout(new)
                                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                .image(image)
                                .subresource_range(colour_range)],
                        );
                    };
                    barrier(
                        vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                        vk::AccessFlags::TRANSFER_READ,
                        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        source,
                    );
                    barrier(
                        if dest_copied {
                            vk::PipelineStageFlags::FRAGMENT_SHADER
                        } else {
                            vk::PipelineStageFlags::TOP_OF_PIPE
                        },
                        vk::PipelineStageFlags::TRANSFER,
                        if dest_copied {
                            vk::AccessFlags::SHADER_READ
                        } else {
                            vk::AccessFlags::empty()
                        },
                        vk::AccessFlags::TRANSFER_WRITE,
                        if dest_copied {
                            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
                        } else {
                            vk::ImageLayout::UNDEFINED
                        },
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        res.dest_image,
                    );
                    d.cmd_copy_image(
                        command,
                        source,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        res.dest_image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &[vk::ImageCopy::default()
                            .src_subresource(vk::ImageSubresourceLayers {
                                aspect_mask: vk::ImageAspectFlags::COLOR,
                                mip_level: 0,
                                base_array_layer: 0,
                                layer_count: 1,
                            })
                            .dst_subresource(vk::ImageSubresourceLayers {
                                aspect_mask: vk::ImageAspectFlags::COLOR,
                                mip_level: 0,
                                base_array_layer: 0,
                                layer_count: 1,
                            })
                            .extent(vk::Extent3D {
                                width: planned.width,
                                height: planned.height,
                                depth: 1,
                            })],
                    );
                    barrier(
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::FRAGMENT_SHADER,
                        vk::AccessFlags::TRANSFER_WRITE,
                        vk::AccessFlags::SHADER_READ,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        res.dest_image,
                    );
                    barrier(
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                        vk::AccessFlags::TRANSFER_READ,
                        vk::AccessFlags::COLOR_ATTACHMENT_READ
                            | vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                        source,
                    );
                    let resume_begin = vk::RenderPassBeginInfo::default()
                        .render_pass(resume)
                        .framebuffer(res.framebuffer)
                        .render_area(vk::Rect2D {
                            offset: vk::Offset2D { x: 0, y: 0 },
                            extent: vk::Extent2D {
                                width: planned.width,
                                height: planned.height,
                            },
                        })
                        .clear_values(&clears);
                    d.cmd_begin_render_pass(command, &resume_begin, vk::SubpassContents::INLINE);
                    dest_copied = true;
                }
                let cached = &self.state.pipelines[draw.pipeline];
                if bound_pipeline != Some(draw.pipeline) {
                    d.cmd_bind_pipeline(
                        command,
                        vk::PipelineBindPoint::GRAPHICS,
                        cached.pipeline,
                    );
                    bound_pipeline = Some(draw.pipeline);
                }
                d.cmd_bind_descriptor_sets(
                    command,
                    vk::PipelineBindPoint::GRAPHICS,
                    cached.layout,
                    0,
                    sets,
                    &[],
                );
                let viewport = [
                    draw.viewport.x.to_bits(),
                    draw.viewport.y.to_bits(),
                    draw.viewport.width.to_bits(),
                    draw.viewport.height.to_bits(),
                    draw.viewport.min_depth.to_bits(),
                    draw.viewport.max_depth.to_bits(),
                ];
                if bound_viewport != Some(viewport) {
                    d.cmd_set_viewport(command, 0, &[draw.viewport]);
                    bound_viewport = Some(viewport);
                }
                if bound_scissor != Some(draw.scissor) {
                    d.cmd_set_scissor(command, 0, &[draw.scissor]);
                    bound_scissor = Some(draw.scissor);
                }
                if bound_stencil != Some(draw.stencil_refs) {
                    d.cmd_set_stencil_reference(
                        command,
                        vk::StencilFaceFlags::FRONT,
                        draw.stencil_refs.0,
                    );
                    d.cmd_set_stencil_reference(
                        command,
                        vk::StencilFaceFlags::BACK,
                        draw.stencil_refs.1,
                    );
                    bound_stencil = Some(draw.stencil_refs);
                }
                d.cmd_bind_vertex_buffers(command, 0, &[res.arena_buffer], &[draw.vertex_offset]);
                d.cmd_bind_index_buffer(
                    command,
                    res.arena_buffer,
                    draw.index_offset,
                    draw.index_type,
                );
                d.cmd_draw_indexed(command, draw.index_count, 1, 0, 0, 0);
                dest_dirty = true;
            }
            d.cmd_end_render_pass(command);

            // Direct samples return their retained image to
            // its resting transfer-source layout, so the
            // next composition, sample or materialisation
            // finds it where it expects.
            for (texture, (image, _, _)) in planned.textures.iter().zip(&res.textures) {
                if texture.direct {
                    colour_barrier(
                        vk::PipelineStageFlags::VERTEX_SHADER
                            | vk::PipelineStageFlags::FRAGMENT_SHADER,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::AccessFlags::SHADER_READ,
                        vk::AccessFlags::TRANSFER_READ,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        *image,
                    );
                }
            }

            // The colour attachment copied out whole: into
            // its retained GPU image for composition,
            // sampling or the next frame, and to the CPU
            // only where the final picture or a small
            // writeback needs the bytes. A pass neither
            // retains nor reads back copies nothing.
            if planned.readback || store_colour.is_some() {
                colour_barrier(
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                    vk::AccessFlags::TRANSFER_READ,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    res.colour_image,
                );
                if let Some((retained, initialized)) = store_colour {
                    colour_barrier(
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::TRANSFER,
                        if initialized {
                            vk::AccessFlags::TRANSFER_READ
                        } else {
                            vk::AccessFlags::empty()
                        },
                        vk::AccessFlags::TRANSFER_WRITE,
                        if initialized {
                            vk::ImageLayout::TRANSFER_SRC_OPTIMAL
                        } else {
                            vk::ImageLayout::UNDEFINED
                        },
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        retained,
                    );
                    d.cmd_copy_image(
                        command,
                        res.colour_image,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        retained,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &[vk::ImageCopy::default()
                            .src_subresource(vk::ImageSubresourceLayers {
                                aspect_mask: vk::ImageAspectFlags::COLOR,
                                mip_level: 0,
                                base_array_layer: 0,
                                layer_count: 1,
                            })
                            .dst_subresource(vk::ImageSubresourceLayers {
                                aspect_mask: vk::ImageAspectFlags::COLOR,
                                mip_level: 0,
                                base_array_layer: 0,
                                layer_count: 1,
                            })
                            .extent(vk::Extent3D {
                                width: planned.width,
                                height: planned.height,
                                depth: 1,
                            })],
                    );
                    colour_barrier(
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::AccessFlags::TRANSFER_WRITE,
                        vk::AccessFlags::TRANSFER_READ,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        retained,
                    );
                }
                if planned.readback {
                    d.cmd_copy_image_to_buffer(
                        command,
                        res.colour_image,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        res.readback_buffer,
                        &[vk::BufferImageCopy::default()
                            .image_subresource(vk::ImageSubresourceLayers {
                                aspect_mask: vk::ImageAspectFlags::COLOR,
                                mip_level: 0,
                                base_array_layer: 0,
                                layer_count: 1,
                            })
                            .image_extent(vk::Extent3D {
                                width: planned.width,
                                height: planned.height,
                                depth: 1,
                            })],
                    );
                }
            }

            // Depth store: the attachment copied whole into the
            // retained image, which then rests in transfer-source
            // layout for a later load. The first barrier carries
            // the fragment tests' writes to the transfer read;
            // the pass's exit dependency states the same edge for
            // the attachment as a whole.
            if let Some(retained) = store_image {
                depth_barrier(
                    vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                        | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                        | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
                    vk::AccessFlags::TRANSFER_READ,
                    vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    res.depth_image,
                    depth_aspect(planned.depth_format),
                );
                depth_barrier(
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::empty(),
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    retained,
                    depth_aspect(planned.depth_format),
                );
                d.cmd_copy_image(
                    command,
                    res.depth_image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    retained,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &depth_copy_regions(planned.depth_format, planned.width, planned.height),
                );
                depth_barrier(
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::TRANSFER_READ,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    retained,
                    depth_aspect(planned.depth_format),
                );
            }
        }
    }
}

#[cfg(test)]
mod tests;
