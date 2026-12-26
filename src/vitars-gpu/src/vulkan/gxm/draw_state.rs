//! One draw's fixed-function state as a cache key: the scene half
//! every draw shares, the per-draw key and its hash, and the
//! bounded cache a hit answers from.

use super::*;

/// Everything baked into one Vulkan pipeline, compared exactly on a
/// cache lookup: program contents, the link options this slice varies,
/// the vertex layout it repacks to, the sampler units it declares, the
/// SA extents and the guest fixed-function state.
/// The attachment one guest colour surface rasterises into, as
/// the wgpu chain holds it: ordinary and packed 32-bit-or-narrower
/// surfaces as RGBA8 (sRGB when gamma writes are asked for),
/// float surfaces as RGBA16F so values above one survive, and
/// the 64-bit pair as raw register words. Readback bytes are
/// this attachment's own, which is what a later reinterpreted
/// sample names.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum ColourKind {
    Unorm8,
    Srgb8,
    Float16,
    Raw64,
}

impl ColourKind {
    pub(super) fn of(target: &RttTarget) -> Self {
        Self::of_format(target.format, target.gamma)
    }
    /// The kind a colour format and gamma spell alone,
    /// for a holder of neither a target nor a surface:
    /// a chain entry stands at the raster extent, so
    /// spelling it as either identity only to ask its
    /// kind would name a surface it is not.
    pub(super) fn of_format(format: u32, gamma: bool) -> Self {
        if vitars_platform::gpu::raw64_color_format(format) {
            Self::Raw64
        } else if vitars_platform::gpu::float_color_format(format) {
            Self::Float16
        } else if gamma {
            Self::Srgb8
        } else {
            Self::Unorm8
        }
    }
    pub(super) fn format(self) -> vk::Format {
        match self {
            Self::Unorm8 => vk::Format::R8G8B8A8_UNORM,
            Self::Srgb8 => vk::Format::R8G8B8A8_SRGB,
            Self::Float16 => vk::Format::R16G16B16A16_SFLOAT,
            Self::Raw64 => vk::Format::R32G32_UINT,
        }
    }
    pub(super) fn bytes_per_texel(self) -> usize {
        match self {
            Self::Unorm8 | Self::Srgb8 => 4,
            Self::Float16 | Self::Raw64 => 8,
        }
    }
    /// Bytes the tight readback of a `width` x `height`
    /// attachment of this kind occupies: eight a texel for
    /// the float and raw64 kinds, four for the byte kinds.
    pub(super) fn readback_size(self, width: u32, height: u32) -> u64 {
        (width as u64)
            .saturating_mul(height as u64)
            .saturating_mul(self.bytes_per_texel() as u64)
    }
    /// The clear value as this kind's attachment must be
    /// told it, from the colour the caller wants stored. A
    /// clear into an sRGB attachment is encoded on store,
    /// so a gamma target is handed the linear value whose
    /// encoding is the wanted colour; alpha is never
    /// gamma-coded. Other kinds store the value as given.
    pub(super) fn clear_value(self, clear: [f32; 4]) -> [f32; 4] {
        if self != Self::Srgb8 {
            return clear;
        }
        let decode = |v: f32| {
            let v = v.clamp(0.0, 1.0);
            if v <= 0.04045 {
                v / 12.92
            } else {
                ((v + 0.055) / 1.055).powf(2.4)
            }
        };
        [decode(clear[0]), decode(clear[1]), decode(clear[2]), clear[3]]
    }
    pub(super) fn alpha_single(self, target: &RttTarget) -> bool {
        self == Self::Unorm8 && crate::gpu_state::alpha_single_color_format(target.format)
    }
}

/// The scene- and device-constant half of a draw-state
/// key: every scene or device value `plan_draw` reads
/// before pipeline selection, and the extent and depth
/// mapping its cached viewport, scissor and depth-block
/// head are spelled against. Constant across one scene,
/// so it is judged once a scene and copied into each
/// draw's key whole.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct DrawStateScene {
    pub(super) colour: ColourKind,
    pub(super) alpha_single: bool,
    pub(super) samples: u32,
    pub(super) depth_only: bool,
    pub(super) dest_input: bool,
    pub(super) depth_format: vk::Format,
    pub(super) render_pass: u64,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) scale: u32,
    pub(super) depth_min_bits: u32,
    pub(super) depth_scale_bits: u32,
    pub(super) colour_features: u32,
    pub(super) dual_src_blend: bool,
    pub(super) depth_clamp: bool,
    pub(super) shader_float16: bool,
    pub(super) sample_rate_shading: bool,
    /// The device limits the pre-pipeline gates read:
    /// vertex attributes, per-stage samplers, per-stage
    /// sampled images, descriptor-set samplers,
    /// descriptor-set sampled images, per-stage uniform
    /// buffers and descriptor-set uniform buffers.
    pub(super) limits: [u32; 7],
}

/// The judged facts one scene's draw-state half
/// assembles from: the planned scene's own shape,
/// the render pass pipelines plan against, the
/// guest depth mapping before its bits are taken,
/// and the device answers planning read once. A
/// wrong arm here is a wrong cache hit whole - a
/// state spelled under another scene's extent,
/// depth mapping or limits answering for this one -
/// so the derivations live beside the key they
/// spell, not in the planner's tail.
pub(super) struct DrawStateSceneFacts {
    pub(super) colour: ColourKind,
    pub(super) samples: u32,
    pub(super) depth_only: bool,
    pub(super) dest_input: bool,
    pub(super) depth_format: vk::Format,
    pub(super) render_pass: vk::RenderPass,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) scale: u32,
    pub(super) depth_min: f32,
    pub(super) depth_scale: f32,
    pub(super) colour_features: vk::FormatFeatureFlags,
    pub(super) dual_src_blend: bool,
    pub(super) depth_clamp: bool,
    pub(super) shader_float16: bool,
    pub(super) sample_rate_shading: bool,
    pub(super) limits: vk::PhysicalDeviceLimits,
}

impl DrawStateScene {
    /// Assemble the scene half from its judged
    /// facts. `alpha_single_target` answers whether
    /// the guest target is a single-channel alpha
    /// surface; it is asked only for the byte colour
    /// kind that can spell one, exactly as the
    /// planner asked it. The limits array keeps the
    /// order the pre-pipeline gates read it in:
    /// vertex attributes, per-stage samplers,
    /// per-stage sampled images, descriptor-set
    /// samplers, descriptor-set sampled images,
    /// per-stage uniform buffers, descriptor-set
    /// uniform buffers.
    pub(super) fn assemble(
        facts: DrawStateSceneFacts,
        alpha_single_target: impl FnOnce() -> bool,
    ) -> Self {
        use ash::vk::Handle as _;
        Self {
            colour: facts.colour,
            alpha_single: facts.colour == ColourKind::Unorm8 && alpha_single_target(),
            samples: facts.samples,
            depth_only: facts.depth_only,
            dest_input: facts.dest_input,
            depth_format: facts.depth_format,
            render_pass: facts.render_pass.as_raw(),
            width: facts.width,
            height: facts.height,
            scale: facts.scale,
            depth_min_bits: facts.depth_min.to_bits(),
            depth_scale_bits: facts.depth_scale.to_bits(),
            colour_features: facts.colour_features.as_raw(),
            dual_src_blend: facts.dual_src_blend,
            depth_clamp: facts.depth_clamp,
            shader_float16: facts.shader_float16,
            sample_rate_shading: facts.sample_rate_shading,
            limits: [
                facts.limits.max_vertex_input_attributes,
                facts.limits.max_per_stage_descriptor_samplers,
                facts.limits.max_per_stage_descriptor_sampled_images,
                facts.limits.max_descriptor_set_samplers,
                facts.limits.max_descriptor_set_sampled_images,
                facts.limits.max_per_stage_descriptor_uniform_buffers,
                facts.limits.max_descriptor_set_uniform_buffers,
            ],
        }
    }

    /// This scene half's bucket hash, spelled once a
    /// scene and carried to every draw probe the
    /// scene answers: the half is constant across the
    /// scene, so mixing its eleven words a draw
    /// re-spelled what the scene already knew, a
    /// third of the probe hash's serial mixes. A held
    /// key spells it at insert, once a distinct
    /// state, and equal halves spell alike either
    /// way, so the bucket invariant stands.
    pub(super) fn index_hash(self) -> u64 {
        #[cfg(test)]
        note_scene_hash_spelling();
        let pair = |a: u32, b: u32| u64::from(a) | (u64::from(b) << 32);
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        let mut mix = |value: u64| hash = mix_word(hash, value);
        mix(self.render_pass);
        mix(pair(self.width, self.height));
        mix(pair(self.samples, self.scale));
        mix(pair(self.depth_min_bits, self.depth_scale_bits));
        mix(pair(self.colour as u32, self.depth_format.as_raw() as u32));
        mix(pair(self.colour_features, self.limits[0]));
        mix(u64::from_le_bytes([
            u8::from(self.alpha_single),
            u8::from(self.depth_only),
            u8::from(self.dest_input),
            u8::from(self.dual_src_blend),
            u8::from(self.depth_clamp),
            u8::from(self.shader_float16),
            u8::from(self.sample_rate_shading),
            0,
        ]));
        for words in self.limits[1..].chunks_exact(2) {
            mix(pair(words[0], words[1]));
        }
        hash
    }
}

/// One word into a draw-state bucket hash: the mix
/// the scene half and the per-draw half share, so a
/// hash spelled in two sittings is the hash spelled
/// whole.
fn mix_word(hash: u64, value: u64) -> u64 {
    let hash = (hash ^ value).wrapping_mul(0x0000_0100_0000_01b3);
    hash ^ (hash >> 29)
}

/// The fragment texture units this draw binds at
/// exactly zero LOD bias, the guest default: bit `u`
/// for unit `u`. A unit bound twice at different
/// biases is biased whole, never zero on one binding
/// and read through the other. The link spells such a
/// unit's samples without the bias lane, so the mask
/// is draw state exactly as the blend equations are.
pub(super) fn zero_bias_units(gxp: &GxpRecompile) -> u64 {
    let mut zero = 0u64;
    let mut biased = 0u64;
    for bound in gxp.textures.iter() {
        if bound.unit < 64 {
            if bound.lod_bias == 0.0 {
                zero |= 1u64 << bound.unit;
            } else {
                biased |= 1u64 << bound.unit;
            }
        }
    }
    zero & !biased
}

/// One draw's state as `plan_draw` reads it before and
/// through pipeline selection, whole: the program and
/// attribute allocations by identity (the entry pins
/// them, so a pointer cannot recycle under another
/// blob), the patched-against program, blend and colour
/// mask, fragment-program enable, depth write, function
/// and bias, effective cull, stencil and two-sided,
/// primitive, viewport and region clip, the captured
/// memory-window counts the link is checked against,
/// and the scene/device half above. A hit therefore
/// proves every pre-pipeline gate the miss passed -
/// primitive and cull spelling, stencil attachment,
/// blend spellability, destination-read shape, store
/// windows, window counts, attribute and sampler
/// limits - and names the same pipeline. What a hit
/// does not prove is checked per draw outside the
/// cache, in the order it always was: a shader pair
/// present, a whole primitive to assemble, no captured
/// store window, then geometry, indices, uniforms,
/// windows and textures whole. The dual-source verdict
/// is the one pre-pipeline read not in the key: it is
/// per-draw gate bytes, so the entry carries it and a
/// candidate whose fragment has no dual-source plan
/// proves it false without re-asking, while a planned
/// fragment's gates are read and compared per draw.
/// Emission arms and the destination-blend knob are
/// read inside the link the miss ran, so the cache
/// holds its entries only under the emission epoch
/// they were spelled in: a host setter moving an arm
/// bumps the epoch and the next scene drops the
/// entries whole. The pipeline index an entry names
/// stands while the pipeline cache only grows; its
/// chain-begin eviction renumbers the survivors, so
/// that eviction drops these entries with it.
pub(super) struct DrawStateKey {
    pub(super) vprog: Arc<[u8]>,
    pub(super) fprog: Arc<[u8]>,
    pub(super) patched: Arc<[u8]>,
    pub(super) attributes: Arc<[GxpAttr]>,
    pub(super) primitive: u32,
    pub(super) blend_state: [u8; 7],
    pub(super) colour_masked_off: bool,
    pub(super) fragment_program_enabled: bool,
    pub(super) depth_write: bool,
    pub(super) depth_func: u32,
    pub(super) depth_bias: (i32, i32),
    pub(super) cull_mode: u32,
    pub(super) stencil: [u32; 14],
    pub(super) two_sided: bool,
    pub(super) viewport_bits: [u32; 6],
    pub(super) viewport_enable: u32,
    pub(super) region_clip_mode: u32,
    pub(super) region_clip_rect: [u32; 4],
    pub(super) mem_window_counts: [usize; 2],
    pub(super) zero_bias_units: u64,
    pub(super) scene: DrawStateScene,
}

impl DrawStateKey {
    pub(super) fn of(draw: &GxmDraw, gxp: &GxpRecompile, scene: DrawStateScene) -> Self {
        Self {
            vprog: gxp.vprog.clone(),
            fprog: gxp.fprog.clone(),
            patched: gxp.fprog_patched_vprog.clone(),
            attributes: gxp.attributes.clone(),
            primitive: gxp.primitive,
            blend_state: gxp.blend_state,
            colour_masked_off: if gxp.fragment_program_enabled {
                colour_write_mask(gxp.blend_state[0], true).is_empty()
            } else {
                true
            },
            fragment_program_enabled: gxp.fragment_program_enabled,
            depth_write: gxp.depth_write,
            depth_func: gxp.depth_func,
            depth_bias: gxp.depth_bias,
            cull_mode: effective_cull_mode(&draw.space, gxp.cull_mode),
            stencil: gxp.stencil,
            two_sided: gxp.two_sided,
            viewport_bits: gxp.viewport.map(f32::to_bits),
            viewport_enable: gxp.viewport_enable,
            region_clip_mode: draw.region_clip.mode,
            region_clip_rect: draw.region_clip.rect,
            mem_window_counts: [gxp.mem_windows.len(), gxp.frag_mem_windows.len()],
            zero_bias_units: zero_bias_units(gxp),
            scene,
        }
    }

    /// The bucket this key indexes under: equal keys
    /// share a bucket, and the bucket's candidates still
    /// prove equality whole. The scene half hashes with
    /// the rest, so one state's entries under two scene
    /// shapes bucket apart instead of scanning each
    /// other a draw; an empty patched-against program
    /// spells no patched link whatever allocation
    /// carries the emptiness, so it hashes and compares
    /// as none. Small fields pack into whole words
    /// before mixing: the hash runs a draw, and a word
    /// a field cost more than the lookup it feeds.
    pub(super) fn index_hash(&self) -> u64 {
        draw_state_hash(
            self.scene.index_hash(),
            (self.vprog.as_ptr() as u64, self.vprog.len()),
            (self.fprog.as_ptr() as u64, self.fprog.len()),
            (self.patched.as_ptr() as u64, self.patched.len()),
            (self.attributes.as_ptr() as u64, self.attributes.len()),
            self.primitive,
            self.blend_state,
            self.colour_masked_off,
            self.fragment_program_enabled,
            self.depth_write,
            self.depth_func,
            self.depth_bias,
            self.cull_mode,
            self.stencil,
            self.two_sided,
            self.viewport_bits,
            self.viewport_enable,
            self.region_clip_mode,
            self.region_clip_rect,
            self.mem_window_counts,
            self.zero_bias_units,
        )
    }

    /// The bucket a draw indexes under, without owning
    /// its key: a hit clones no program allocation.
    /// `scene_hash` is the scene half's hash, spelled
    /// once a scene by [`DrawStateScene::index_hash`]
    /// and carried to every probe.
    pub(super) fn hash_of(draw: &GxmDraw, gxp: &GxpRecompile, scene_hash: u64) -> u64 {
        draw_state_hash(
            scene_hash,
            (gxp.vprog.as_ptr() as u64, gxp.vprog.len()),
            (gxp.fprog.as_ptr() as u64, gxp.fprog.len()),
            (
                gxp.fprog_patched_vprog.as_ptr() as u64,
                gxp.fprog_patched_vprog.len(),
            ),
            (gxp.attributes.as_ptr() as u64, gxp.attributes.len()),
            gxp.primitive,
            gxp.blend_state,
            if gxp.fragment_program_enabled {
                colour_write_mask(gxp.blend_state[0], true).is_empty()
            } else {
                true
            },
            gxp.fragment_program_enabled,
            gxp.depth_write,
            gxp.depth_func,
            gxp.depth_bias,
            effective_cull_mode(&draw.space, gxp.cull_mode),
            gxp.stencil,
            gxp.two_sided,
            gxp.viewport.map(f32::to_bits),
            gxp.viewport_enable,
            draw.region_clip.mode,
            draw.region_clip.rect,
            [gxp.mem_windows.len(), gxp.frag_mem_windows.len()],
            zero_bias_units(gxp),
        )
    }

    /// Whether this held key is `draw`'s state whole,
    /// compared against the draw itself: a hit owns no
    /// key of its own.
    pub(super) fn matches(
        &self,
        draw: &GxmDraw,
        gxp: &GxpRecompile,
        scene: DrawStateScene,
    ) -> bool {
        let blob = |a: &Arc<[u8]>, b: &Arc<[u8]>| Arc::ptr_eq(a, b) && a.len() == b.len();
        self.primitive == gxp.primitive
            && self.blend_state == gxp.blend_state
            && self.fragment_program_enabled == gxp.fragment_program_enabled
            && self.colour_masked_off
                == if gxp.fragment_program_enabled {
                    colour_write_mask(gxp.blend_state[0], true).is_empty()
                } else {
                    true
                }
            && self.depth_write == gxp.depth_write
            && self.depth_func == gxp.depth_func
            && self.depth_bias == gxp.depth_bias
            && self.cull_mode == effective_cull_mode(&draw.space, gxp.cull_mode)
            && self.stencil == gxp.stencil
            && self.two_sided == gxp.two_sided
            && self.viewport_bits == gxp.viewport.map(f32::to_bits)
            && self.viewport_enable == gxp.viewport_enable
            && self.region_clip_mode == draw.region_clip.mode
            && self.region_clip_rect == draw.region_clip.rect
            && self.mem_window_counts == [gxp.mem_windows.len(), gxp.frag_mem_windows.len()]
            && self.zero_bias_units == zero_bias_units(gxp)
            && self.scene == scene
            && blob(&self.vprog, &gxp.vprog)
            && blob(&self.fprog, &gxp.fprog)
            && ((self.patched.is_empty() && gxp.fprog_patched_vprog.is_empty())
                || blob(&self.patched, &gxp.fprog_patched_vprog))
            && Arc::ptr_eq(&self.attributes, &gxp.attributes)
            && self.attributes.len() == gxp.attributes.len()
    }
}

// Scene-half hash spellings a plan spent, for the
// probe tests: the scene mixes spelled whole,
// however many draws they bucketed.
#[cfg(test)]
thread_local! {
    static SCENE_HASH_SPELLINGS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(super) fn scene_hash_spelling_count() -> usize {
    SCENE_HASH_SPELLINGS.with(|spellings| spellings.get())
}

#[cfg(test)]
pub(super) fn reset_scene_hash_spellings() {
    SCENE_HASH_SPELLINGS.with(|spellings| spellings.set(0));
}

#[cfg(test)]
fn note_scene_hash_spelling() {
    SCENE_HASH_SPELLINGS.with(|spellings| spellings.set(spellings.get() + 1));
}

/// The draw-state bucket hash over the per-draw half of
/// the key, packed a word at a time, standing on the
/// scene half's hash spelled before it; see
/// [`DrawStateKey::index_hash`].
#[allow(clippy::too_many_arguments)]
fn draw_state_hash(
    scene_hash: u64,
    vprog: (u64, usize),
    fprog: (u64, usize),
    patched: (u64, usize),
    attributes: (u64, usize),
    primitive: u32,
    blend_state: [u8; 7],
    colour_masked_off: bool,
    fragment_program_enabled: bool,
    depth_write: bool,
    depth_func: u32,
    depth_bias: (i32, i32),
    cull_mode: u32,
    stencil: [u32; 14],
    two_sided: bool,
    viewport_bits: [u32; 6],
    viewport_enable: u32,
    region_clip_mode: u32,
    region_clip_rect: [u32; 4],
    mem_window_counts: [usize; 2],
    zero_bias_units: u64,
) -> u64 {
    let mut hash = scene_hash;
    let mut mix = |value: u64| hash = mix_word(hash, value);
    let pair = |a: u32, b: u32| u64::from(a) | (u64::from(b) << 32);
    mix(vprog.0);
    mix(fprog.0);
    mix(if patched.1 == 0 { 0 } else { patched.0 });
    mix(attributes.0);
    mix(pair(vprog.1 as u32, fprog.1 as u32));
    mix(pair(patched.1 as u32, attributes.1 as u32));
    mix(u64::from_le_bytes([
        blend_state[0],
        blend_state[1],
        blend_state[2],
        blend_state[3],
        blend_state[4],
        blend_state[5],
        blend_state[6],
        u8::from(colour_masked_off)
            | (u8::from(fragment_program_enabled) << 1)
            | (u8::from(depth_write) << 2)
            | (u8::from(two_sided) << 3),
    ]));
    mix(pair(primitive, depth_func));
    mix(pair(depth_bias.0 as u32, depth_bias.1 as u32));
    mix(pair(cull_mode, viewport_enable));
    for words in stencil.chunks_exact(2) {
        mix(pair(words[0], words[1]));
    }
    for words in viewport_bits.chunks_exact(2) {
        mix(pair(words[0], words[1]));
    }
    mix(pair(region_clip_mode, region_clip_rect[0]));
    mix(pair(region_clip_rect[1], region_clip_rect[2]));
    mix(pair(
        region_clip_rect[3],
        mem_window_counts[0] as u32,
    ));
    mix(mem_window_counts[1] as u64);
    mix(zero_bias_units);
    hash
}

/// The identity hasher for the draw-state index: its
/// keys are already the bucket hash, so hashing them
/// again a draw is pure cost.
#[derive(Default)]
pub(super) struct DrawStateHasher(u64);

impl std::hash::Hasher for DrawStateHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for byte in bytes {
            self.0 = (self.0 ^ u64::from(*byte)).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }

    fn write_u64(&mut self, value: u64) {
        self.0 = value;
    }
}

impl PartialEq for DrawStateKey {
    fn eq(&self, other: &Self) -> bool {
        // Cheap fields first, allocations by identity:
        // the entry pins its allocations, so identity is
        // content, and a content-equal second allocation
        // is a miss, never a wrong hit.
        let blob = |a: &Arc<[u8]>, b: &Arc<[u8]>| Arc::ptr_eq(a, b) && a.len() == b.len();
        self.primitive == other.primitive
            && self.blend_state == other.blend_state
            && self.colour_masked_off == other.colour_masked_off
            && self.fragment_program_enabled == other.fragment_program_enabled
            && self.depth_write == other.depth_write
            && self.depth_func == other.depth_func
            && self.depth_bias == other.depth_bias
            && self.cull_mode == other.cull_mode
            && self.stencil == other.stencil
            && self.two_sided == other.two_sided
            && self.viewport_bits == other.viewport_bits
            && self.viewport_enable == other.viewport_enable
            && self.region_clip_mode == other.region_clip_mode
            && self.region_clip_rect == other.region_clip_rect
            && self.mem_window_counts == other.mem_window_counts
            && self.zero_bias_units == other.zero_bias_units
            && self.scene == other.scene
            && blob(&self.vprog, &other.vprog)
            && blob(&self.fprog, &other.fprog)
            && ((self.patched.is_empty() && other.patched.is_empty())
                || blob(&self.patched, &other.patched))
            && Arc::ptr_eq(&self.attributes, &other.attributes)
            && self.attributes.len() == other.attributes.len()
    }
}

/// What one draw state planned to, held across scenes:
/// the pipeline it selected, the linked module its
/// uniforms and textures bind through, the guest
/// attribute and layout lists its geometry repacks
/// under, and the viewport, scissor, stencil
/// references, pair key and depth-block head its state
/// spells. A degenerate viewport holds `None` and
/// refuses at the same point a miss refuses, after
/// geometry and textures, so refusal order and the
/// counters a refused scene leaves do not move.
pub(super) struct PlannedDrawState {
    /// The cache entry this state was spelled in,
    /// named once at insert and never reused: a
    /// scene's depth-block memo keys on it, so a
    /// repeat of the state answers its block without
    /// re-probing the dedup map. Zero names no entry
    /// yet, before the insert that assigns it.
    pub(super) state_id: u64,
    pub(super) pipeline: usize,
    pub(super) linked: Arc<vitars_shader::LinkedProgram>,
    pub(super) guest_attrs: Vec<GuestAttr>,
    pub(super) packed: Vec<PackedAttr>,
    pub(super) layout_key: LayoutKey,
    /// [`layout_hash`] of `layout_key`, spelled where
    /// the state was planned and carried to every
    /// geometry probe the state answers.
    pub(super) layout_hash: u64,
    pub(super) packed_stride: u32,
    pub(super) pair_key: u64,
    pub(super) viewport: Option<(vk::Viewport, vk::Rect2D)>,
    pub(super) stencil_refs: StencilRefs,
    pub(super) viewport_enabled: bool,
    pub(super) needs_dest: bool,
    pub(super) depth_head: [u32; 12],
}

pub(super) struct DrawStateEntry {
    pub(super) key: DrawStateKey,
    pub(super) dual_source: bool,
    pub(super) dual_possible: bool,
    pub(super) state: PlannedDrawState,
}

/// The most draw states held across scenes: past it
/// the cache clears whole, as the pair-key memo does,
/// so a title cycling states cannot pin every program
/// allocation it ever named. A steady chain names far
/// fewer - its scenes' distinct states, once.
pub(super) const DRAW_STATE_CAP: usize = 2048;

/// Draw states by key bucket, held across scenes and
/// frames: a chain's scenes repeat their states every
/// frame, and re-planning each scene's distinct states
/// a frame was the largest plan cost left. Entries
/// stand only under the device and emission epoch
/// they were spelled on; either moving clears them
/// whole at the next scene, as does the pipeline
/// eviction that renumbers the indices they name.
#[derive(Default)]
pub(super) struct DrawStateCache {
    pub(super) entries: Vec<DrawStateEntry>,
    pub(super) index: HashMap<u64, Vec<usize>, std::hash::BuildHasherDefault<DrawStateHasher>>,
    /// The device handle and emission epoch the entries
    /// were spelled under; zero names none yet.
    pub(super) device: u64,
    pub(super) epoch: u64,
    /// The last state identity handed out. It stands
    /// across every clear - cap, restamp and pipeline
    /// eviction alike - so an identity a scene's
    /// depth-block memo holds can never alias an entry
    /// spelled after the clear that dropped its own.
    pub(super) next_id: u64,
}

impl DrawStateCache {
    pub(super) fn clear(&mut self) {
        self.entries.clear();
        self.index.clear();
    }

    /// Drop the entries where the device or the
    /// emission epoch moved since they were spelled,
    /// and stamp the cache with the standing pair.
    pub(super) fn restamp(&mut self, device: u64, epoch: u64) {
        if self.device != device || self.epoch != epoch {
            self.clear();
            self.device = device;
            self.epoch = epoch;
        }
    }

    /// Take the held cache out of its slot for one
    /// scene's planning, restamped to the standing
    /// device and emission epoch: the slot stands
    /// empty until the caller returns the cache,
    /// refused scene or not, so the entries spelled
    /// before a refusal stand for the next scene.
    pub(super) fn take_restamped(slot: &mut Self, device: u64, epoch: u64) -> Self {
        let mut cache = std::mem::take(slot);
        cache.restamp(device, epoch);
        cache
    }

    /// The entries whose bucket `key` names; each still
    /// proves equality, and its dual-source verdict,
    /// before it answers.
    pub(super) fn candidates(&self, hash: u64) -> &[usize] {
        self.index.get(&hash).map_or(&[], Vec::as_slice)
    }

    /// Hold `entry`, naming its state with the next
    /// identity whole: the entry and the state the
    /// miss returns to its draw carry the one name.
    pub(super) fn insert(&mut self, mut entry: DrawStateEntry) -> u64 {
        if self.entries.len() >= DRAW_STATE_CAP {
            self.clear();
        }
        self.next_id += 1;
        entry.state.state_id = self.next_id;
        let hash = entry.key.index_hash();
        self.index.entry(hash).or_default().push(self.entries.len());
        self.entries.push(entry);
        self.next_id
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle as _;

    fn facts() -> DrawStateSceneFacts {
        let mut limits = vk::PhysicalDeviceLimits::default();
        limits.max_vertex_input_attributes = 11;
        limits.max_per_stage_descriptor_samplers = 22;
        limits.max_per_stage_descriptor_sampled_images = 33;
        limits.max_descriptor_set_samplers = 44;
        limits.max_descriptor_set_sampled_images = 55;
        limits.max_per_stage_descriptor_uniform_buffers = 66;
        limits.max_descriptor_set_uniform_buffers = 77;
        DrawStateSceneFacts {
            colour: ColourKind::Unorm8,
            samples: 4,
            depth_only: true,
            dest_input: true,
            depth_format: vk::Format::D24_UNORM_S8_UINT,
            render_pass: vk::RenderPass::from_raw(0x1234),
            width: 1920,
            height: 1088,
            scale: 2,
            depth_min: -0.0,
            depth_scale: f32::from_bits(0x7fc0_0001),
            colour_features: vk::FormatFeatureFlags::SAMPLED_IMAGE
                | vk::FormatFeatureFlags::COLOR_ATTACHMENT,
            dual_src_blend: true,
            depth_clamp: true,
            shader_float16: true,
            sample_rate_shading: true,
            limits,
        }
    }

    #[test]
    fn assembly_spells_every_fact_and_derivation() {
        let scene = DrawStateScene::assemble(facts(), || true);
        assert_eq!(scene.colour, ColourKind::Unorm8);
        assert!(scene.alpha_single);
        assert_eq!(scene.samples, 4);
        assert!(scene.depth_only && scene.dest_input);
        assert_eq!(scene.depth_format, vk::Format::D24_UNORM_S8_UINT);
        assert_eq!(scene.render_pass, 0x1234);
        assert_eq!((scene.width, scene.height, scene.scale), (1920, 1088, 2));
        // The depth mapping crosses as bits whole:
        // a signed zero and a NaN payload spell
        // different viewports and must not compare
        // equal to their neighbours.
        assert_eq!(scene.depth_min_bits, (-0.0f32).to_bits());
        assert_eq!(scene.depth_scale_bits, 0x7fc0_0001);
        assert_eq!(
            scene.colour_features,
            (vk::FormatFeatureFlags::SAMPLED_IMAGE
                | vk::FormatFeatureFlags::COLOR_ATTACHMENT)
                .as_raw()
        );
        assert!(
            scene.dual_src_blend
                && scene.depth_clamp
                && scene.shader_float16
                && scene.sample_rate_shading
        );
        // Each limit lands in the slot its gate
        // reads, in order, none shifted.
        assert_eq!(scene.limits, [11, 22, 33, 44, 55, 66, 77]);
    }

    #[test]
    fn assembly_asks_alpha_single_only_for_byte_colour() {
        // The byte kind follows the target's answer.
        assert!(!DrawStateScene::assemble(facts(), || false).alpha_single);
        // Every other kind spells no alpha-single
        // surface and never asks: a gamma, float or
        // raw target answering true would blend its
        // alpha channel as the single stored one.
        for colour in [ColourKind::Srgb8, ColourKind::Float16, ColourKind::Raw64] {
            let mut facts = facts();
            facts.colour = colour;
            let scene = DrawStateScene::assemble(facts, || {
                panic!("alpha-single asked for {colour:?}")
            });
            assert!(!scene.alpha_single);
        }
    }

    #[test]
    fn take_restamped_empties_the_slot_and_drops_a_moved_stamp() {
        let mut slot = DrawStateCache::default();
        slot.restamp(11, 3);
        slot.index.insert(7, vec![0]);
        // The standing stamp: the held index stands
        // and the slot is left empty for the return.
        let held = DrawStateCache::take_restamped(&mut slot, 11, 3);
        assert_eq!(held.index.get(&7), Some(&vec![0]));
        assert_eq!((held.device, held.epoch), (11, 3));
        assert!(slot.entries.is_empty() && slot.index.is_empty());
        assert_eq!((slot.device, slot.epoch), (0, 0));
        // A moved epoch drops the held index whole
        // and stamps the taken cache anew.
        slot = held;
        let held = DrawStateCache::take_restamped(&mut slot, 11, 4);
        assert!(held.entries.is_empty() && held.index.is_empty());
        assert_eq!((held.device, held.epoch), (11, 4));
    }
}
