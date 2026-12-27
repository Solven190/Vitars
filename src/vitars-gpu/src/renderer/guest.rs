//! Guest recording wiring over the recorder, written from
//! zero for the refounded renderer (`docs/vulkan-restructure.md`,
//! restart 2026-12-27): one eligible guest scene shape
//! records end to end behind `VITARS_RENDERER=refounded`,
//! judged whole by the governed plans before anything
//! records, while the proven direct-Vulkan renderer stays
//! the Android default, wgpu stays fallback, the software
//! path serves refused chains, and Dynarmic is untouched.
//!
//! The shape, stated exactly. A scene with a tight RGBA8
//! colour target (no gamma, no retained depth or colour
//! claim; multisampled where the stored picture is the
//! resolve, at the count the anti-aliasing setting judges)
//! and up to [`MAX_GUEST_DRAWS`] draws, each a
//! guest-shader triangle list whose state the attachments
//! spell whole: fragment program enabled, judged depth
//! test, write and bias and stencil on either face over a
//! depth-stencil attachment cleared to the guest values
//! where any draw needs one (no attachment where none
//! does), judged blend and cull, two vec4-float
//! attributes, no memory or store windows, no destination
//! read, and at most one fragment sampler bound to a
//! single-level RGBA8 texture. A target storing raw
//! multisample samples and a scene naming a retained depth
//! surface refuse whole by name: their grids and hand-off
//! are later slices. Every draw is planned by
//! the module that owns its judgement: `eligibility` over
//! `facts` first, then `shader` (link, binding shape,
//! clip fixup, module cache), `vertex` (layout, geometry,
//! indices, ring placement), `texture` (descriptor and
//! sampler, staging placement), `state` (depth, stencil,
//! blend, cull), `transform` (viewport, scissor, clip
//! factors) with `clip` measuring the sign and depth fit,
//! and `uniforms` placing the SA and clip blocks. A scene
//! outside the shape refuses whole by name and records
//! nothing; the refusal names the first condition that
//! failed, in planning order.
//!
//! Execution takes a `frame_ring` slot before recording,
//! submits it when the recorder's fence completes, and
//! rewinds the rings only after that completion, so the
//! slot lifecycle the finished renderer pipelines on is
//! the one exercised here. One scene in flight: present,
//! chain finish and deferral, readback and writeback to
//! guest memory, retained surfaces and the raw
//! multisample grid, and guest speed remain owed, and
//! `swap_gate` says so. Nothing here is reachable without
//! the knob, and nothing a phone can see changes.

use vitars_platform::gpu::{DrawSpace, GxmDraw, RenderScene, SCE_GXM_VIEWPORT_DISABLED, TexelSeam};
use vitars_platform::knobs::MsaaMode;

use super::clip::{ClipFeed, FeedDraw};
use super::eligibility::judge_final;
use super::facts::{ExtractionContext, extract};
use super::frame_ring::{FRAMES_IN_FLIGHT, FrameRing};
use super::msaa::{SceneSampleFacts, Setting, guest_spelling, judge_framebuffer};
use super::recorder::{
    GuestDepthPlan, GuestDrawPlan, GuestScenePlan, GuestTexturePlan, MAX_GUEST_DRAWS, Recorder,
    RecorderError,
};
use super::shader::{
    BindingShape, DestInput, ModuleCache, ProgramIdentity, ShaderDevice, Spelling, guest_bindings,
};
use super::state::{
    ColourKind, DepthFormat, DrawStencil, GuestState, SceneState, StencilNeed, choose_depth_format,
    depth_clear, draw_needs_depth, judge_state, stencil_needed,
};
use super::texture::{
    Claims, Descriptor, MipKnobs, StagingRing, TextureLimits, judge_descriptor, judge_sampler,
};
use super::transform::{GuestGeometry, Orientation, SceneTransform, judge as judge_transform};
use super::uniforms::{SaStage, UniformLimits, UniformRing, judge_sa, sa_range};
use super::vertex::{
    FetchKind, GeometryRing, IndexWidth, LinkedAttribute, VertexLimits, clamp_into, judge_geometry,
    judge_indices, judge_layout, pack_into,
};
use super::{RendererChoice, select_renderer};
use crate::vulkan::refusal::{IneligibleReason, diagnostic_knob_set};

/// Why a guest scene did not record. `Refused` is the
/// eligibility contract's family, the same name the
/// proven renderer refuses under; `Unsupported` is this
/// slice's shape boundary, named so the log spells the
/// exact condition still owed; `Recorder` is the device
/// path failing under a judged plan.
#[derive(Debug)]
pub enum GuestError {
    NotSelected,
    Refused {
        reason: IneligibleReason,
        detail: String,
    },
    Unsupported(&'static str),
    Recorder(RecorderError),
}

impl From<RecorderError> for GuestError {
    fn from(why: RecorderError) -> Self {
        GuestError::Recorder(why)
    }
}

fn unsupported(what: &'static str) -> GuestError {
    GuestError::Unsupported(what)
}

/// The guest recorder: the device-owning recorder beside
/// the frame slots and the governed plan state one scene
/// plans against. Constructed only behind the knob.
pub struct GuestRecorder {
    recorder: Recorder,
    frames: FrameRing,
    modules: ModuleCache,
    geometry: GeometryRing,
    staging: StagingRing,
    uniforms: UniformRing,
    clip: ClipFeed,
    scenes_recorded: u64,
    draws_recorded: u64,
    scenes_refused: u64,
}

impl GuestRecorder {
    /// Open only when the knob selects the refounded
    /// renderer; any other value keeps the proven default
    /// and opens nothing.
    pub fn open_selected(value: Option<&str>) -> Result<Self, GuestError> {
        if select_renderer(value) != RendererChoice::Refounded {
            return Err(GuestError::NotSelected);
        }
        Ok(Self::over(Recorder::open_selected(value)?))
    }

    /// Explicit opening for dual-run tests inside the
    /// crate; production reaches this only through
    /// [`GuestRecorder::open_selected`].
    #[cfg(test)]
    pub(crate) fn open() -> Result<Self, GuestError> {
        Ok(Self::over(Recorder::open()?))
    }

    fn over(recorder: Recorder) -> Self {
        Self {
            recorder,
            frames: FrameRing::new(FRAMES_IN_FLIGHT),
            modules: ModuleCache::new(),
            geometry: GeometryRing::default(),
            staging: StagingRing::default(),
            uniforms: UniformRing::default(),
            clip: ClipFeed::default(),
            scenes_recorded: 0,
            draws_recorded: 0,
            scenes_refused: 0,
        }
    }

    pub fn scenes_recorded(&self) -> u64 {
        self.scenes_recorded
    }

    pub fn draws_recorded(&self) -> u64 {
        self.draws_recorded
    }

    pub fn scenes_refused(&self) -> u64 {
        self.scenes_refused
    }

    pub fn frames_held(&self) -> usize {
        self.frames.held()
    }

    pub fn module_cache(&self) -> &ModuleCache {
        &self.modules
    }

    pub fn guest_pipelines_cached(&self) -> usize {
        self.recorder.guest_pipelines_cached()
    }

    /// The structured line a caller logs beside the proven
    /// renderer's own: what recorded, what refused whole,
    /// and the plan caches' standing.
    pub fn summary(&self) -> String {
        format!(
            "refounded guest: scenes={} draws={} refused={} \
             modules={} module_hits={} pipelines={} frames_held={}",
            self.scenes_recorded,
            self.draws_recorded,
            self.scenes_refused,
            self.modules.len(),
            self.modules.hits(),
            self.recorder.guest_pipelines_cached(),
            self.frames.held(),
        )
    }

    /// Judge one guest scene whole, record it through the
    /// recorder under a frame slot, and read the picture
    /// back exact. A refused scene records nothing and
    /// holds no slot.
    pub fn execute_scene(
        &mut self,
        scene: &RenderScene,
        clear: [f32; 4],
    ) -> Result<Vec<u8>, GuestError> {
        let plan = match self.plan_scene(scene, clear) {
            Ok(plan) => plan,
            Err(why) => {
                // Placements a refused plan made rewind with
                // it: no slot was taken and nothing recorded.
                self.geometry.rewind();
                self.staging.rewind();
                self.uniforms.rewind();
                self.scenes_refused += 1;
                return Err(why);
            }
        };
        let Some(slot) = self.frames.acquire() else {
            self.scenes_refused += 1;
            return Err(unsupported("every frame slot is held"));
        };
        for _ in &plan.draws {
            self.frames.note_allocation(slot);
        }
        let outcome = self.recorder.execute_guest(&plan);
        match outcome {
            Ok(pixels) => {
                // The recorder waited its fence, so the slot
                // submits and completes in one step and the
                // rings rewind only now.
                let fence = self.frames.submit(slot).expect("recording slot submits");
                assert!(self.frames.complete(fence), "fence completes its slot");
                assert!(self.frames.may_rewind(slot), "completed slot rewinds");
                self.geometry.rewind();
                self.staging.rewind();
                self.uniforms.rewind();
                self.scenes_recorded += 1;
                self.draws_recorded += plan.draws.len() as u64;
                Ok(pixels)
            }
            Err(why) => {
                self.frames.abandon(slot);
                self.geometry.rewind();
                self.staging.rewind();
                self.uniforms.rewind();
                self.scenes_refused += 1;
                Err(why.into())
            }
        }
    }

    /// Plan one scene whole: eligibility first, then each
    /// draw through its governed plans. Pure beside the
    /// module and clip caches and the ring placements,
    /// which rewind with the slot either way.
    fn plan_scene(
        &mut self,
        scene: &RenderScene,
        clear: [f32; 4],
    ) -> Result<GuestScenePlan, GuestError> {
        let msaa_mode = vitars_platform::knobs::msaa_mode();
        let extracted = extract(
            scene,
            &ExtractionContext {
                msaa_mode,
                diagnostic_knob: diagnostic_knob_set(),
                single_scene: true,
                // The format choice below reads the device;
                // extraction leaves the stencil family open
                // and `judge_state` refuses it by name where
                // no stencil format is offered.
                depth_has_stencil: None,
            },
        );
        if let Some(reason) = judge_final(&extracted.facts).reason() {
            return Err(GuestError::Refused {
                reason,
                detail: format!("extracted fact detail {:?}", extracted.facts.fact(reason)),
            });
        }
        let Some(target) = scene.target.as_ref() else {
            return Err(unsupported("scene has no colour target"));
        };
        if target.format != 0 || target.gamma {
            return Err(unsupported("target is not plain RGBA8 colour"));
        }
        if target.stride_px != target.width {
            return Err(unsupported("target rows are not tight"));
        }
        if scene.depth_addr != 0
            || scene.stencil_addr != 0
            || scene.depth_load_addr != 0
            || scene.zls_control != 0
            || scene.depth_extent.is_some()
        {
            return Err(unsupported("scene names a retained depth surface"));
        }
        // The sample count whole, in the proven order:
        // extraction already judged the diagnostic knob,
        // so the count judgement reads the setting alone.
        // A raw stored grid refuses by name; the resolve
        // spelling records.
        let setting = match msaa_mode {
            MsaaMode::Native => Setting::Native,
            MsaaMode::Off => Setting::Off,
            MsaaMode::Force2 => Setting::Force2,
            MsaaMode::Force4 => Setting::Force4,
        };
        let samples = SceneSampleFacts {
            draws_anything: !scene.draws.is_empty(),
            depth_only: false,
            raw64: false,
            guest_mode: target.multisample,
            downscale: target.msaa_downscale,
        }
        .judge(|| false, || setting)
        .map_err(|refusal| GuestError::Refused {
            reason: refusal.reason,
            detail: format!("sample detail {}", refusal.detail),
        })?;
        if samples > 1 && target.multisample != 0 && !target.msaa_downscale {
            return Err(unsupported("target stores a raw multisample grid"));
        }
        guest_spelling(samples, false, false, false, || false).map_err(|refusal| {
            GuestError::Refused {
                reason: refusal.reason,
                detail: format!("multisample detail {}", refusal.detail),
            }
        })?;

        // The depth attachment stands only where a draw
        // can touch it: a depth test or write, or stencil
        // state past the guest default. Where none stands
        // the pass is depthless exactly as before.
        let stencil = stencil_needed(
            &StencilNeed {
                has_draws: !scene.draws.is_empty(),
                ..StencilNeed::default()
            },
            scene.draws.iter().map(|draw| DrawStencil {
                rasterises: true,
                stencil: draw.gxp.as_ref().map(|gxp| (gxp.stencil, gxp.two_sided)),
            }),
        );
        let depth_needed = scene.draws.iter().any(|draw| {
            draw_needs_depth(
                draw.gxp
                    .as_ref()
                    .map(|gxp| (gxp.depth_func, gxp.depth_write)),
            )
        });
        let depthless = !depth_needed && !stencil;
        // The format chooses whole even where the pass
        // stands depthless, as the proven planner orders
        // it: the framebuffer gate reads its stencil plane
        // either way, and no offered format refuses by
        // name rather than rasterising at another count.
        let depth_format = choose_depth_format(stencil, |format| {
            self.recorder.depth_format_offered(format, samples)
        })
        .ok_or_else(|| GuestError::Refused {
            reason: if samples > 1 {
                IneligibleReason::TargetMsaa
            } else {
                IneligibleReason::ResourceLimit
            },
            detail: format!("no depth format attaches at {samples} samples"),
        })?;
        let (fb_colour, fb_depth, fb_stencil) = self.recorder.framebuffer_sample_counts();
        judge_framebuffer(
            samples,
            depth_format.has_stencil(),
            || self.recorder.colour_sample_counts(),
            fb_colour,
            fb_depth,
            fb_stencil,
        )
        .map_err(|refusal| GuestError::Refused {
            reason: refusal.reason,
            detail: format!("framebuffer detail {}", refusal.detail),
        })?;
        if scene.draws.len() > MAX_GUEST_DRAWS {
            return Err(unsupported("scene has more draws than one recording holds"));
        }
        if !clear.iter().all(|value| value.is_finite()) {
            return Err(unsupported("clear is not finite"));
        }

        // The clip verdict over the whole pass, measured
        // before any draw plans, as the feed judges it.
        let feed: Vec<FeedDraw<'_>> = scene
            .draws
            .iter()
            .map(|draw| FeedDraw {
                gxp: draw.gxp.as_ref(),
                dual_source: false,
            })
            .collect();
        let decision = self
            .clip
            .decide(Some((target.data_addr, target.width, target.height)), &feed);

        let context = SceneTransform {
            orientation: Orientation::Identity,
            guest_extent: (target.width, target.height),
            scale: 1,
        };
        let mut draws = Vec::with_capacity(scene.draws.len());
        for draw in &scene.draws {
            draws.push(self.plan_draw(draw, context, decision, depthless, depth_format)?);
        }
        Ok(GuestScenePlan {
            width: target.width,
            height: target.height,
            clear,
            samples,
            depth: (!depthless).then_some(GuestDepthPlan {
                format: depth_format,
                clear_depth: depth_clear(scene.depth_clear),
                clear_stencil: u32::from(scene.stencil_clear),
            }),
            draws,
        })
    }

    fn plan_draw(
        &mut self,
        draw: &GxmDraw,
        context: SceneTransform,
        decision: super::clip::Decision,
        depthless: bool,
        depth_format: DepthFormat,
    ) -> Result<GuestDrawPlan, GuestError> {
        let Some(gxp) = draw.gxp.as_ref() else {
            return Err(unsupported("draw has no guest shader pair"));
        };
        if !matches!(draw.space, DrawSpace::Ndc) || draw.texture.is_some() {
            return Err(unsupported("draw is not a guest-shader NDC draw"));
        }
        if draw.exposure != 1.0 {
            return Err(unsupported("draw carries an exposure"));
        }
        if !gxp.fragment_program_enabled {
            return Err(unsupported("fragment program is disabled"));
        }
        if gxp.primitive != 0 {
            return Err(unsupported("primitive is not a triangle list"));
        }
        if !gxp.mem_windows.is_empty()
            || !gxp.frag_mem_windows.is_empty()
            || !gxp.frag_store_windows.is_empty()
        {
            return Err(unsupported("program carries memory or store windows"));
        }
        if !gxp.vertex_textures.is_empty() {
            return Err(unsupported("vertex program samples a texture"));
        }
        if gxp.textures.len() > 1 {
            return Err(unsupported("more than one fragment sampler is bound"));
        }

        // State: judged whole against the scene's
        // attachments; the recorder spells exactly this.
        let state = judge_state(
            &GuestState {
                blend_state: gxp.blend_state,
                fragment_enabled: gxp.fragment_program_enabled,
                depth_write: gxp.depth_write,
                depth_func: gxp.depth_func,
                depth_bias: gxp.depth_bias,
                cull_mode: gxp.cull_mode,
                primitive: gxp.primitive,
                stencil: gxp.stencil,
                two_sided: gxp.two_sided,
            },
            &SceneState {
                colour: ColourKind::Unorm8,
                alpha_single: false,
                depth_format,
                depth_only: false,
                depthless,
                dual_source: false,
                dest_blend: None,
                device_depth_clamp: self.recorder.decision().features.depth_clamp,
            },
        )
        .map_err(|refusal| GuestError::Refused {
            reason: refusal.reason,
            detail: format!("state detail {}", refusal.detail),
        })?;
        if state.blend.is_none() {
            return Err(unsupported("state has no blend attachment"));
        }

        // Transform: viewport, scissor and clip factors.
        let transform = judge_transform(
            context,
            &GuestGeometry {
                viewport_enable: draw.viewport_enable,
                viewport: draw.viewport,
                region_clip: draw.region_clip,
            },
        )
        .map_err(|_| unsupported("viewport does not spell"))?;
        let pair_key = self.clip.pair_key(gxp, false);
        let (clip, fit) = self.clip.feed(
            &decision,
            pair_key,
            draw.viewport_enable != SCE_GXM_VIEWPORT_DISABLED,
            transform.clip,
        );

        // Shader: link, then the binding shape and the
        // translated words through the module cache.
        let guest_attrs: Vec<(u32, u8, u8)> = gxp
            .attributes
            .iter()
            .map(|attr| (u32::from(attr.reg_index), attr.gxm_format, attr.components))
            .collect();
        let linked = vitars_shader::link_programs_memo_arc(
            &gxp.vprog,
            &gxp.fprog,
            vitars_shader::LinkOptions {
                guest_attrs,
                ..Default::default()
            },
        )
        .map_err(|why| GuestError::Refused {
            reason: IneligibleReason::LinkFailed,
            detail: format!("{why:?}"),
        })?;
        if linked.reads_dest_color || linked.dual_source || linked.dest_blend.is_some() {
            return Err(unsupported("fragment reads or blends the destination"));
        }
        if !linked.vertex_bindings.samplers.is_empty()
            || !linked.vertex_bindings.mem_windows.is_empty()
        {
            return Err(unsupported("vertex program declares samplers or windows"));
        }
        if linked.fragment_bindings.samplers.len() != gxp.textures.len() {
            return Err(unsupported("declared samplers do not match bound textures"));
        }
        if let Some(sampler) = linked.fragment_bindings.samplers.first()
            && (sampler.unit != 0 || sampler.cube || sampler.raw || sampler.coords != 2)
        {
            return Err(unsupported("sampler is not a plain 2D unit 0"));
        }
        let bindings = guest_bindings(&BindingShape {
            vertex_sa_lanes: linked.vertex_bindings.sa_lane_count,
            fragment_sa_lanes: linked.fragment_bindings.sa_lane_count,
            mem_windows: [None, None],
            fragment_samplers: linked.fragment_bindings.samplers.len(),
            vertex_samplers: 0,
            needs_dest: false,
            dest_input: false,
            max_uniform_dynamic: 0,
            max_storage_dynamic: 0,
        });
        debug_assert_eq!(bindings.sets.len(), 4);
        let device = ShaderDevice::from(self.recorder.decision().features);
        let spelling = Spelling::judge(device, false, DestInput::None);
        let words = self
            .modules
            .words(
                ProgramIdentity {
                    vertex_hash: linked.vertex_hash,
                    fragment_hash: linked.fragment_hash,
                },
                &linked.wgsl,
                spelling,
                device,
            )
            .map_err(|why| GuestError::Refused {
                reason: why.family(),
                detail: why.detail(),
            })?;

        // Vertex: layout, geometry, indices, ring placement.
        let linked_attrs: Vec<LinkedAttribute> = linked
            .vertex_bindings
            .attributes
            .iter()
            .map(|attr| LinkedAttribute {
                location: attr.location,
                base_lane: attr.base_lane,
                fill: [0.0, 0.0, 0.0, 1.0],
                observed: [true; 4],
                int_fetch: attr.int_fetch,
                guest_components: attr.guest_components,
            })
            .collect();
        if linked_attrs.len() != 2
            || gxp
                .attributes
                .iter()
                .any(|attr| attr.gxm_format != 9 || attr.components != 4)
        {
            return Err(unsupported("attributes are not two vec4-float fetches"));
        }
        let limits = VertexLimits {
            max_attributes: 16,
            max_binding_stride: 2048,
            max_attribute_offset: 2047,
        };
        let layout =
            judge_layout(&linked_attrs, &gxp.attributes, limits, |_| true).map_err(|refusal| {
                GuestError::Refused {
                    reason: refusal.reason,
                    detail: format!("vertex detail {}", refusal.detail),
                }
            })?;
        if layout
            .attributes
            .iter()
            .any(|attr| attr.format.kind != FetchKind::Float32 || attr.format.components != 4)
        {
            return Err(unsupported("attribute fetch is not native vec4 float"));
        }
        let geometry = judge_geometry(&layout, gxp.vertex_stride, gxp.vertices.len(), limits)
            .map_err(|refusal| GuestError::Refused {
                reason: refusal.reason,
                detail: format!("geometry detail {}", refusal.detail),
            })?;
        let index_plan = judge_indices(
            gxp.primitive,
            gxp.index_count,
            &gxp.indices,
            gxp.index_u32,
            geometry.vertex_count,
        )
        .map_err(|refusal| GuestError::Refused {
            reason: refusal.reason,
            detail: format!("index detail {}", refusal.detail),
        })?;
        if index_plan.whole_count == 0 {
            return Err(unsupported("draw assembles no whole triangle"));
        }
        self.geometry
            .place(
                geometry.packed_bytes,
                layout.stride,
                index_plan.upload_bytes,
                IndexWidth::of(gxp.index_u32),
            )
            .map_err(|refusal| GuestError::Refused {
                reason: refusal.reason,
                detail: format!("geometry ring detail {}", refusal.detail),
            })?;
        // Packed rows plus the zero vertex a clamped index
        // fetches, then clamped indices widened to u32.
        let mut vertices = vec![0u8; geometry.packed_bytes + layout.stride as usize];
        pack_into(
            &mut vertices[..geometry.packed_bytes],
            &gxp.vertices,
            gxp.vertex_stride as usize,
            &layout,
        );
        let mut clamped = vec![0u8; index_plan.upload_bytes];
        clamp_into(
            &mut clamped,
            &gxp.indices,
            index_plan.width,
            geometry.vertex_count,
        );
        let indices: Vec<u32> = clamped
            .chunks_exact(index_plan.width.bytes())
            .take(index_plan.whole_count as usize)
            .map(|chunk| match index_plan.width {
                IndexWidth::U32 => u32::from_le_bytes(chunk.try_into().expect("four bytes")),
                IndexWidth::U16 => {
                    u32::from(u16::from_le_bytes(chunk.try_into().expect("two bytes")))
                }
            })
            .collect();

        // Texture: descriptor and sampler judged, staging
        // placed, texels exact.
        let texture = match gxp.textures.first() {
            None => None,
            Some(bound) => {
                if bound.unit != 0 {
                    return Err(unsupported("bound texture is not unit 0"));
                }
                let tex = &bound.tex;
                if tex.texel != TexelSeam::Rgba8 || tex.gamma || tex.levels != 1 || tex.faces != 1 {
                    return Err(unsupported("texture is not single-level RGBA8"));
                }
                if tex.row_bytes != tex.width * 4 {
                    return Err(unsupported("texture rows are not tight"));
                }
                let descriptor = Descriptor {
                    width: tex.width,
                    height: tex.height,
                    faces: tex.faces,
                    seam: tex.texel,
                    gamma: tex.gamma,
                    base_format: tex.base_format,
                    min_filter_linear: tex.min_filter_linear,
                    mag_filter_linear: tex.mag_filter_linear,
                    addr_mode_u: tex.addr_mode_u,
                    addr_mode_v: tex.addr_mode_v,
                    lod_min: tex.lod_min,
                    levels: tex.levels,
                    mip_filter: tex.mip_filter,
                    guest_bytes_unwritten: tex.guest_bytes_unwritten,
                    guest_mips: None,
                };
                let shape = judge_descriptor(
                    &descriptor,
                    false,
                    TextureLimits {
                        max_dimension_2d: self.recorder.max_image_dimension_2d(),
                        max_dimension_cube: self.recorder.max_image_dimension_2d(),
                        max_array_layers: 2048,
                    },
                    Claims::default(),
                    MipKnobs::default(),
                )
                .map_err(|refusal| GuestError::Refused {
                    reason: refusal.reason,
                    detail: format!("texture detail {}", refusal.detail),
                })?;
                if shape.levels != 1 || tex.rgba.len() != shape.expected_bytes {
                    return Err(unsupported("texture texels do not match its shape"));
                }
                self.staging
                    .place(shape.expected_bytes, 4)
                    .map_err(|refusal| GuestError::Refused {
                        reason: refusal.reason,
                        detail: format!("staging detail {}", refusal.detail),
                    })?;
                Some(GuestTexturePlan {
                    width: tex.width,
                    height: tex.height,
                    texels: tex.rgba.to_vec(),
                    sampler: judge_sampler(&descriptor, shape.levels, true, 1),
                })
            }
        };

        // Uniforms: SA banks judged and placed, padded to
        // the declared range; the clip block beside them.
        let uniform_limits = UniformLimits {
            max_uniform_range: 65536,
            min_uniform_align: 256,
            min_storage_align: 256,
        };
        let bank = |stage: SaStage,
                    lanes: u32,
                    bytes: &[u8],
                    uniforms: &mut UniformRing|
         -> Result<Vec<u8>, GuestError> {
            let Some(shape) =
                judge_sa(stage, lanes, uniform_limits).map_err(|refusal| GuestError::Refused {
                    reason: refusal.reason,
                    detail: format!("uniform detail {}", refusal.detail),
                })?
            else {
                return Ok(Vec::new());
            };
            uniforms
                .place(shape.range, uniform_limits.uniform_align())
                .map_err(|refusal| GuestError::Refused {
                    reason: refusal.reason,
                    detail: format!("uniform ring detail {}", refusal.detail),
                })?;
            let mut padded = vec![0u8; sa_range(lanes) as usize];
            let take = bytes.len().min(padded.len());
            padded[..take].copy_from_slice(&bytes[..take]);
            Ok(padded)
        };
        let vert_sa = bank(
            SaStage::Vertex,
            linked.vertex_bindings.sa_lane_count,
            &gxp.vert_sa,
            &mut self.uniforms,
        )?;
        let frag_sa = bank(
            SaStage::Fragment,
            linked.fragment_bindings.sa_lane_count,
            &gxp.frag_sa,
            &mut self.uniforms,
        )?;
        self.uniforms
            .place(112, uniform_limits.uniform_align())
            .map_err(|refusal| GuestError::Refused {
                reason: refusal.reason,
                detail: format!("clip block detail {}", refusal.detail),
            })?;

        // The clip block the fixup reads: range with the
        // measured sign word, fit with the depth encoding
        // and mapping, vp with the y sense and window
        // factors, and the sampler's LOD bias.
        let lod_bias = gxp.textures.first().map_or(0.0, |bound| bound.lod_bias);
        let lanes: [f32; 28] = [
            0.0,
            1.0,
            clip.w_sign,
            3.0,
            fit.a,
            fit.c,
            clip.depth_scale,
            clip.depth_offset,
            clip.y_sense,
            if clip.window.is_some() { 1.0 } else { 0.0 },
            clip.window.map_or(0.0, |window| window[0]),
            clip.window.map_or(0.0, |window| window[1]),
            lod_bias,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ];
        let mut clip_block = [0u8; 112];
        for (at, lane) in lanes.iter().enumerate() {
            clip_block[at * 4..at * 4 + 4].copy_from_slice(&lane.to_le_bytes());
        }

        Ok(GuestDrawPlan {
            words,
            attributes: layout
                .attributes
                .iter()
                .map(|attr| (attr.location, attr.offset))
                .collect(),
            stride: layout.stride,
            vertices,
            indices,
            vert_sa,
            frag_sa,
            clip_block,
            texture,
            viewport: transform.viewport,
            scissor: transform.scissor,
            state,
        })
    }
}

#[cfg(test)]
#[path = "guest_test.rs"]
mod tests;
