//! The pipeline cache key and the plan spares a cache hit or a
//! submitted scene hands back for reuse.

use super::*;

/// One linked attribute as the pipeline key spells
/// it: its shader location, byte offset in the
/// packed row and fetch format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct VertexLayoutAttr {
    pub(super) location: u32,
    pub(super) offset: u32,
    pub(super) format: vk::Format,
}

/// Per-draw plan buffers kept for reuse: a pipeline-cache
/// hit frees the key's three lists and the draw's guest and
/// layout lists, so the next draw refills the same
/// allocations instead of allocating its own. Contents are
/// cleared on return; capacity alone carries over.
#[derive(Default)]
pub(super) struct PlanSpares {
    pub(super) vertex_layout: Vec<VertexLayoutAttr>,
    pub(super) sampler_units: Vec<u8>,
    pub(super) vertex_sampler_units: Vec<u8>,
    pub(super) guest_attrs: Vec<GuestAttr>,
    pub(super) packed: Vec<PackedAttr>,
    pub(super) layout_key: LayoutKey,
    /// Scene-level plan buffers: the arena and staging
    /// byte lists, the draw and texture lists and the
    /// geometry dedup map, returned after submission so
    /// the next scene refills the same allocations
    /// instead of allocating its own each scene.
    pub(super) arena: Vec<u8>,
    pub(super) staging: Vec<u8>,
    pub(super) staging_writes: Vec<StagingWrite>,
    pub(super) draws: Vec<PlannedDraw>,
    pub(super) textures: Vec<PlannedTexture>,
    pub(super) geometry:
        vitars_platform::fasthash::FxHashMap<(usize, usize), (Arc<[u8]>, u64)>,
    /// The scene dynamic-geometry dedup maps, returned
    /// cleared with the geometry map.
    pub(super) dynamic_packed:
        vitars_platform::fasthash::FxHashMap<RepackKey, (Arc<[u8]>, u64)>,
    pub(super) dynamic_clamped:
        vitars_platform::fasthash::FxHashMap<ClampKey, (Arc<[u8]>, u64, bool)>,
    /// The scene SA-bank arena dedup map, returned cleared
    /// with the geometry map.
    pub(super) sa_banks: vitars_platform::fasthash::FxHashMap<(usize, usize), (Arc<[u8]>, u64)>,
    /// The scene window and depth dedup maps, returned
    /// cleared with the geometry map; the window bucket
    /// lists pool beside their map.
    pub(super) window_blocks:
        vitars_platform::fasthash::FxHashMap<u64, Vec<WindowPlacement>>,
    pub(super) window_buckets: Vec<Vec<WindowPlacement>>,
    pub(super) depth_blocks: vitars_platform::fasthash::FxHashMap<DepthBlockKey, u64>,
    /// The scene depth-block memo list, returned
    /// cleared with the depth map.
    pub(super) depth_memo: Vec<(u64, [u32; 16], u64)>,
    /// The scene sampler memo list, returned cleared
    /// with the depth memo.
    pub(super) sampler_memo: Vec<(SamplerKey, usize)>,
    /// The planned draws' own binding lists, pooled:
    /// a draw spells its uniforms, textures and self
    /// refills into lists a submitted scene hands back
    /// cleared here, so the next scene's draws refill
    /// the same allocations instead of allocating a
    /// list a draw. The pools hold at most the draws
    /// of the largest chain planned before its scenes
    /// were absorbed, as the draw spare holds its
    /// largest scene.
    pub(super) uniform_lists: Vec<Vec<Binding>>,
    pub(super) texture_lists: Vec<Vec<PlannedTextureBind>>,
    pub(super) refill_lists: Vec<Vec<usize>>,
    /// The scene texture dedup indexes, returned cleared
    /// after planning so their maps refill instead of
    /// reallocating a scene.
    pub(super) dedup: TextureDedup,
}

/// Clear `list` into `spare`, keeping the larger
/// allocation: a small scene never shrinks the next
/// large one's spare, and the spare always stands
/// empty for the next refill.
pub(super) fn recycle<T>(spare: &mut Vec<T>, mut list: Vec<T>) {
    list.clear();
    if list.capacity() >= spare.capacity() {
        *spare = list;
    }
}

/// Take `spare`'s list out cleared for refill,
/// leaving the slot empty: the take half of the
/// spare discipline [`recycle`] returns under, so
/// a refill never spells take and clear apart.
pub(super) fn take_cleared<T>(spare: &mut Vec<T>) -> Vec<T> {
    let mut list = std::mem::take(spare);
    list.clear();
    list
}

/// Take `spare`'s map out cleared for refill, as
/// [`take_cleared`] does for lists.
pub(super) fn take_cleared_map<K, V, S: Default>(
    spare: &mut HashMap<K, V, S>,
) -> HashMap<K, V, S> {
    let mut map = std::mem::take(spare);
    map.clear();
    map
}

/// Clear `map` into `spare`, keeping the larger
/// allocation, as [`recycle`] does for lists.
pub(super) fn recycle_map<K, V, S>(
    spare: &mut HashMap<K, V, S>,
    mut map: HashMap<K, V, S>,
) {
    map.clear();
    if map.capacity() >= spare.capacity() {
        *spare = map;
    }
}

impl PlanSpares {
    /// Take the scene texture dedup indexes out for
    /// one scene's planning, leaving the slot empty.
    /// The slot stands cleared by [`Self::return_dedup`]
    /// or default after a refused scene dropped its
    /// indexes, so the take spells no clear of its own.
    pub(super) fn take_dedup(&mut self) -> TextureDedup {
        std::mem::take(&mut self.dedup)
    }

    /// Return a planned scene's dedup indexes cleared
    /// into their empty slot, keeping the map
    /// allocations for the next scene.
    pub(super) fn return_dedup(&mut self, mut dedup: TextureDedup) {
        dedup.clear();
        self.dedup = dedup;
    }

    /// Take back a key the pipeline cache did not keep,
    /// cleared for the next draw.
    pub(super) fn absorb_key(&mut self, key: PipelineKey) {
        let PipelineKey {
            vertex_layout,
            sampler_units,
            vertex_sampler_units,
            ..
        } = key;
        recycle(&mut self.vertex_layout, vertex_layout);
        recycle(&mut self.sampler_units, sampler_units);
        recycle(&mut self.vertex_sampler_units, vertex_sampler_units);
    }

    /// Take back a submitted scene's plan buffers,
    /// cleared for the next scene. The larger allocation
    /// stands where a spare already holds one, so a
    /// small scene never shrinks the next large one.
    pub(super) fn absorb_scene(&mut self, planned: &mut PlannedScene) {
        recycle(&mut self.arena, std::mem::take(&mut planned.arena));
        recycle(&mut self.staging, std::mem::take(&mut planned.staging));
        planned.staging_len = 0;
        recycle(
            &mut self.staging_writes,
            std::mem::take(&mut planned.staging_writes),
        );
        // The draws' own binding lists pool beside the
        // lists the scene never spent, cleared: the
        // next scene's draws refill them instead of
        // allocating a uniforms list a draw and a
        // textures list a textured draw, which clearing
        // the draw spare freed whole. A list that never
        // allocated has nothing to pool.
        self.uniform_lists.append(&mut planned.uniform_lists);
        self.texture_lists.append(&mut planned.texture_lists);
        self.refill_lists.append(&mut planned.refill_lists);
        let mut draws = std::mem::take(&mut planned.draws);
        for draw in &mut draws {
            let mut uniforms = std::mem::take(&mut draw.uniforms);
            if uniforms.capacity() > 0 {
                uniforms.clear();
                self.uniform_lists.push(uniforms);
            }
            let mut textures = std::mem::take(&mut draw.textures);
            if textures.capacity() > 0 {
                textures.clear();
                self.texture_lists.push(textures);
            }
            let mut refills = std::mem::take(&mut draw.self_refills);
            if refills.capacity() > 0 {
                refills.clear();
                self.refill_lists.push(refills);
            }
        }
        recycle(&mut self.draws, draws);
        recycle(&mut self.textures, std::mem::take(&mut planned.textures));
        recycle_map(
            &mut self.geometry,
            std::mem::take(&mut planned.geometry),
        );
        recycle_map(
            &mut self.dynamic_packed,
            std::mem::take(&mut planned.dynamic_packed),
        );
        recycle_map(
            &mut self.dynamic_clamped,
            std::mem::take(&mut planned.dynamic_clamped),
        );
        recycle_map(
            &mut self.sa_banks,
            std::mem::take(&mut planned.sa_banks),
        );
        let mut window_blocks = std::mem::take(&mut planned.window_blocks);
        for (_, mut bucket) in window_blocks.drain() {
            bucket.clear();
            self.window_buckets.push(bucket);
        }
        recycle_map(&mut self.window_blocks, window_blocks);
        let mut window_buckets = std::mem::take(&mut planned.window_buckets);
        self.window_buckets.append(&mut window_buckets);
        recycle_map(
            &mut self.depth_blocks,
            std::mem::take(&mut planned.depth_blocks),
        );
        recycle(&mut self.depth_memo, std::mem::take(&mut planned.depth_memo));
        recycle(
            &mut self.sampler_memo,
            std::mem::take(&mut planned.sampler_memo),
        );
    }
}

pub(super) struct PipelineKey {
    pub(super) vprog: Arc<[u8]>,
    pub(super) fprog: Arc<[u8]>,
    pub(super) patched: Arc<[u8]>,
    pub(super) colour_masked_off: bool,
    /// How the guest layout changed the linked module -
    /// integer-typed inputs and baked surplus lanes,
    /// folded as the wgpu chain folds it. The programs
    /// alone do not name the module once the link is
    /// told the layout, so the key carries the fold:
    /// two layouts over one pair whose modules differ
    /// never share a pipeline, and layouts the link
    /// spelled alike still do.
    pub(super) attr_interface: u64,
    /// Per linked attribute, in location order.
    pub(super) vertex_layout: Vec<VertexLayoutAttr>,
    pub(super) sampler_units: Vec<u8>,
    /// Vertex sampler units, bound in set 2 after the fragment
    /// pairs as the linked module declares them.
    pub(super) vertex_sampler_units: Vec<u8>,
    /// Each stage's memory-window binding: `None` for no window,
    /// else whether it binds as storage rather than uniform.
    pub(super) mem_windows: [Option<bool>; 2],
    pub(super) vsa_lanes: u32,
    pub(super) fsa_lanes: u32,
    pub(super) blend_state: [u8; 7],
    pub(super) fragment_program_enabled: bool,
    pub(super) depth_write: bool,
    pub(super) depth_func: u32,
    pub(super) depth_bias: (i32, i32),
    pub(super) cull_mode: u32,
    pub(super) stencil: [u32; 14],
    pub(super) two_sided: bool,
    pub(super) depth_format: vk::Format,
    pub(super) colour: ColourKind,
    pub(super) alpha_single: bool,
    /// The fragment declares the destination texture at set 3
    /// binding 1, so the layout carries it.
    pub(super) needs_dest: bool,
    /// The scene serves destination reads through the colour
    /// attachment itself as an input attachment, so its
    /// pipelines are built against that pass variant and a
    /// destination reader's shader reads in place.
    pub(super) dest_input: bool,
    /// The fragment emits a second blend source, so the
    /// pipeline blends `G + dst * F` in the ROP.
    pub(super) dual_source: bool,
    /// An ALU blend recovered as pipeline state, overriding
    /// the guest blend info in the pipeline.
    pub(super) dest_blend: Option<vitars_shader::module::DestBlend>,
    /// The guest primitive, for the pipeline topology.
    pub(super) primitive: u32,
    /// The attachments' sample count: the pipeline's multisample
    /// state and its render pass must agree on it exactly.
    pub(super) samples: u32,
    /// The device clamps window depth in the rasteriser, so
    /// the pipeline enables depth clamping and the shader
    /// carries no per-vertex clamp. In the key because a
    /// renderer reused across devices must never serve a
    /// pipeline built for the other capability.
    pub(super) depth_clamp: bool,
    /// The pass has no colour attachment: the pipeline
    /// carries no blend attachment and its fragment
    /// colour output is discarded by the render pass.
    pub(super) depth_only: bool,
    /// The pass has no depth attachment: no draw tests
    /// or writes depth or stencil, so the pipeline is
    /// built against the depthless pass spelling and
    /// never shares with a depth-carrying one.
    pub(super) depthless: bool,
    /// The fragment body is elided whole (see
    /// `fragment_elided`): creation binds the shared
    /// trivial fragment and shades no sample for it,
    /// so an elided variant never shares a pipeline
    /// with the same program writing colour.
    pub(super) fragment_elided: bool,
    /// Fragment texture units bound at exactly zero
    /// LOD bias: the linked module spells their
    /// samples without the bias lane, so a zero and a
    /// biased binding of one pair are two modules and
    /// never share a pipeline.
    pub(super) zero_bias_units: u64,
}

impl PartialEq for PipelineKey {
    fn eq(&self, other: &Self) -> bool {
        // Cheap fields first, blobs last by identity before
        // content: the cache scan runs per draw, and the
        // derived order compared kilobytes of shader container
        // against every cached pipeline before any scalar
        // could refuse the match. The same program reaches
        // every draw as the one shared `Arc`, so identity is
        // the common proof; content still decides otherwise.
        let blob = |a: &Arc<[u8]>, b: &Arc<[u8]>| Arc::ptr_eq(a, b) || a == b;
        self.colour_masked_off == other.colour_masked_off
            && self.attr_interface == other.attr_interface
            && self.vertex_layout == other.vertex_layout
            && self.sampler_units == other.sampler_units
            && self.vertex_sampler_units == other.vertex_sampler_units
            && self.mem_windows == other.mem_windows
            && self.vsa_lanes == other.vsa_lanes
            && self.fsa_lanes == other.fsa_lanes
            && self.blend_state == other.blend_state
            && self.fragment_program_enabled == other.fragment_program_enabled
            && self.depth_write == other.depth_write
            && self.depth_func == other.depth_func
            && self.depth_bias == other.depth_bias
            && self.cull_mode == other.cull_mode
            && self.stencil == other.stencil
            && self.two_sided == other.two_sided
            && self.depth_format == other.depth_format
            && self.colour == other.colour
            && self.alpha_single == other.alpha_single
            && self.needs_dest == other.needs_dest
            && self.dest_input == other.dest_input
            && self.dual_source == other.dual_source
            && self.dest_blend == other.dest_blend
            && self.primitive == other.primitive
            && self.samples == other.samples
            && self.depth_clamp == other.depth_clamp
            && self.depth_only == other.depth_only
            && self.depthless == other.depthless
            && self.fragment_elided == other.fragment_elided
            && self.zero_bias_units == other.zero_bias_units
            && blob(&self.vprog, &other.vprog)
            && blob(&self.fprog, &other.fprog)
            && blob(&self.patched, &other.patched)
    }
}

impl PipelineKey {
    /// Spell this key as pipeline creation reads it, so
    /// states creation cannot tell apart share the one
    /// pipeline instead of each paying a driver compile
    /// (measured 29ms a new pipeline on the phone, the
    /// whole of plan pipe beside naga, at 0.2 new a
    /// chain with 98.6 hits). Creation reads the key
    /// alone, so the invariant is by construction:
    /// equal canonical keys build identical pipelines,
    /// layouts and modules from the same linked words.
    /// What creation never reads, or reads only in
    /// part, canonicalises away: sampler unit
    /// numbers (the layout names counts alone), the
    /// stencil reference (dynamic state, bound per
    /// draw), stencil words past the bits each face
    /// spells, a back face two-sided off never binds,
    /// the whole stencil where the default disables
    /// the test, cull and depth bias on a primitive
    /// with no faces, the primitive spellings sharing
    /// one topology, depth-func bits past the compare
    /// code, blend mask bits past the four channels,
    /// blend equations no written channel blends
    /// with, replace and min/max factors included,
    /// the alpha factors creation respells
    /// (saturate as one, and on alpha-single
    /// destination alpha as the stored channel),
    /// replace spelled ADD or SUBTRACT one/zero on a
    /// target whose destination is finite, depth bias
    /// under a disabled depth test, the fragment
    /// enable and a recovered dest blend where no
    /// channel is written, and the colour kind of a
    /// depth-only pass with no colour attachment.
    /// The draw-state key keeps the raw spelling
    /// whole: its entry carries the per-draw stencil
    /// references and geometry lists this key drops.
    pub(super) fn canonicalize(&mut self) {
        if self.depthless {
            // Creation reads no depth state against a
            // pass with no depth attachment: the test and
            // write are off, the stencil default disables
            // its test, and no depth format stands.
            self.depth_write = false;
            self.depth_func = 7 << 22;
            self.depth_bias = (0, 0);
            self.stencil = [7 << 25, 0, 0, 0, 0xff, 0xff, 0, 7 << 25, 0, 0, 0, 0xff, 0xff, 0];
            self.two_sided = false;
            self.depth_format = vk::Format::D32_SFLOAT;
        }
        if self.depth_only {
            // No colour attachment stands in the pass,
            // so neither the colour kind nor the
            // alpha-single spelling reaches creation.
            self.colour = ColourKind::Unorm8;
            self.alpha_single = false;
        }
        if self.colour == ColourKind::Raw64 {
            // Blending is disabled on raw words, so a
            // recovered dest blend overrides nothing.
            self.dest_blend = None;
        }
        let has_faces = !matches!(self.primitive, 0x0400_0000 | 0x0800_0000 | 0x1400_0000);
        self.primitive = match self.primitive {
            0x0400_0000 | 0x1400_0000 => 0x0400_0000,
            0x0800_0000 => 0x0800_0000,
            _ => 0,
        };
        if !has_faces {
            self.cull_mode = 0;
            self.depth_bias = (0, 0);
        }
        self.depth_func &= 0x7 << 22;
        if !depth_test_needed(self.depth_func, self.depth_write) {
            // Creation disables the bias with the test,
            // so its factors split nothing.
            self.depth_bias = (0, 0);
        }
        // The bias mask names module text only where
        // the fragment samples the unit and its body
        // stands: an elided body is cut whole, and a
        // unit the program never samples spells
        // nothing either way.
        if self.fragment_elided {
            self.zero_bias_units = 0;
        } else {
            let sampled = self
                .sampler_units
                .iter()
                .fold(0u64, |mask, unit| {
                    if *unit < 64 {
                        mask | (1u64 << unit)
                    } else {
                        mask
                    }
                });
            self.zero_bias_units &= sampled;
        }
        self.sampler_units.fill(0);
        self.vertex_sampler_units.fill(0);
        if self.depth_only || !self.fragment_program_enabled {
            // No attachment blends, or no channel is
            // written: the mask and equations alike
            // never reach the pipeline. The shader's
            // masked-off spelling stands in its own
            // field beside this.
            self.blend_state = [0; 7];
        } else {
            // An alpha-single target stores the alpha
            // channel alone, so its mask spells that
            // bit alone.
            self.blend_state[0] &= if self.alpha_single { 0x01 } else { 0x0f };
            let (colour_used, alpha_used) = guest_blend_equations_used(
                self.blend_state[0],
                true,
                self.colour == ColourKind::Raw64,
                self.alpha_single,
                self.dual_source,
                self.dest_blend.is_some(),
            );
            // An unused equation, replace, and min/max
            // (whose operands creation forces to one)
            // spell their factors as zero.
            let equation = |used: bool, func: u8, src: u8, dst: u8| {
                if !used {
                    (0, 0, 0)
                } else if matches!(func, 0 | 4 | 5) {
                    (func, 0, 0)
                } else {
                    (func, src, dst)
                }
            };
            let colour = equation(
                colour_used,
                self.blend_state[1],
                self.blend_state[3],
                self.blend_state[4],
            );
            let alpha = equation(
                alpha_used,
                self.blend_state[2],
                self.blend_state[5],
                self.blend_state[6],
            );
            // Creation respells these alpha factors (see
            // the pipeline blend): a saturate factor's
            // alpha component is one on every target, and
            // alpha-single reads destination alpha as the
            // stored channel. Spell them as creation
            // reads them.
            let alpha = {
                let respell = |f: u8| match f {
                    8 if self.alpha_single => 6,
                    9 if self.alpha_single => 7,
                    10 | 11 => 1,
                    other => other,
                };
                (alpha.0, respell(alpha.1), respell(alpha.2))
            };
            // Replace spelled ADD or SUBTRACT one/zero
            // is the replace equation creation already
            // builds for NONE. A float destination can
            // hold infinity, where one/zero blending
            // and replace need not agree, so its
            // spellings stay apart.
            let replace = |equation: (u8, u8, u8)| {
                if self.colour != ColourKind::Float16
                    && matches!(equation.0, 1 | 2)
                    && equation.1 == 1
                    && equation.2 == 0
                {
                    (0, 0, 0)
                } else {
                    equation
                }
            };
            let colour = replace(colour);
            let alpha = replace(alpha);
            self.blend_state = [
                self.blend_state[0], colour.0, alpha.0, colour.1, colour.2, alpha.1, alpha.2,
            ];
        }
        if self.blend_state[0] == 0 {
            // No channel is written, so the fragment
            // enable and a recovered dest blend reach
            // no attachment. A dual-source spelling
            // still decides per-sample shading where a
            // multisampled destination read stands, so
            // it folds only where that cannot read it.
            self.fragment_program_enabled = true;
            self.dest_blend = None;
            if !(self.samples > 1 && self.needs_dest) {
                self.dual_source = false;
            }
        }
        if stencil_is_default(&self.stencil, self.two_sided) {
            self.stencil = [7 << 25, 0, 0, 0, 0xff, 0xff, 0, 7 << 25, 0, 0, 0, 0xff, 0xff, 0];
            self.two_sided = false;
        } else {
            for offset in [0usize, 7] {
                if offset == 7 && !self.two_sided {
                    self.stencil[7..].fill(0);
                    break;
                }
                let face = &mut self.stencil[offset..offset + 7];
                face[0] = (face[0] >> 25 & 0x7) << 25;
                face[1] &= 0x7;
                face[2] &= 0x7;
                face[3] &= 0x7;
                face[4] &= 0xff;
                face[5] &= 0xff;
                face[6] = 0;
            }
        }
    }

    /// The bucket this key indexes under: every field
    /// equality compares except the shader blobs, whose
    /// lengths stand in for them. Equal keys therefore
    /// share a bucket, and the bucket's candidates still
    /// prove equality whole, blobs included - the index
    /// only spares the scan over every cached pipeline a
    /// draw, whose vertex layouts alone cost more than
    /// the hash.
    pub(super) fn index_hash(&self) -> u64 {
        // Small fields pack into one word a mix: every
        // pipe hit pays this hash whole - 506-553 hits
        // a chain in the measured shape - and a mix a
        // field spelled some seventy serial multiplies
        // a hit where the packed spelling spells under
        // thirty. Packing only ever merges spellings
        // into a shared bucket, where the exact compare
        // still decides; equal keys pack alike, so the
        // bucket invariant stands.
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        let mut mix = |value: u64| {
            hash ^= value;
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
            hash ^= hash >> 29;
        };
        mix(
            self.vprog.len() as u64
                ^ (self.fprog.len() as u64).rotate_left(21)
                ^ (self.patched.len() as u64).rotate_left(42),
        );
        mix(self.attr_interface ^ u64::from(self.colour_masked_off));
        mix(
            self.vertex_layout.len() as u64
                ^ (self.sampler_units.len() as u64) << 16
                ^ (self.vertex_sampler_units.len() as u64) << 32,
        );
        for attr in &self.vertex_layout {
            mix(u64::from(attr.location) | u64::from(attr.offset) << 32);
            mix(attr.format.as_raw() as u64);
        }
        for units in [&self.sampler_units, &self.vertex_sampler_units] {
            for chunk in units.chunks(8) {
                let mut word = 0u64;
                for (place, unit) in chunk.iter().enumerate() {
                    word |= u64::from(*unit) << (8 * place);
                }
                mix(word);
            }
        }
        let windows = self
            .mem_windows
            .iter()
            .enumerate()
            .fold(0u64, |word, (place, window)| {
                word | match window {
                    None => 0,
                    Some(false) => 1,
                    Some(true) => 2,
                } << (2 * place)
            });
        mix(
            u64::from(self.vsa_lanes)
                | u64::from(self.fsa_lanes) << 32
                ^ windows << 24,
        );
        mix(self
            .blend_state
            .iter()
            .enumerate()
            .fold(0u64, |word, (place, byte)| {
                word | u64::from(*byte) << (8 * place)
            }));
        mix(
            self.depth_bias.0 as u32 as u64
                | (self.depth_bias.1 as u32 as u64) << 32,
        );
        mix(u64::from(self.depth_func) | u64::from(self.primitive) << 32);
        mix(u64::from(self.cull_mode) | u64::from(self.samples) << 32);
        for pair in self.stencil.chunks(2) {
            mix(u64::from(pair[0]) | u64::from(pair[1]) << 32);
        }
        let factor = |factor: vitars_shader::module::BlendFactor| match factor {
            vitars_shader::module::BlendFactor::Zero => 0,
            vitars_shader::module::BlendFactor::One => 1,
            vitars_shader::module::BlendFactor::Src => 2,
            vitars_shader::module::BlendFactor::SrcAlpha => 3,
            vitars_shader::module::BlendFactor::OneMinusSrcAlpha => 4,
        };
        let dest_blend = match self.dest_blend {
            None => 0,
            Some(blend) => {
                1 | factor(blend.color.src) << 1
                    | factor(blend.color.dst) << 4
                    | factor(blend.alpha.src) << 7
                    | factor(blend.alpha.dst) << 10
            }
        };
        let colour = match self.colour {
            ColourKind::Unorm8 => 0,
            ColourKind::Srgb8 => 1,
            ColourKind::Float16 => 2,
            ColourKind::Raw64 => 3,
        };
        mix(
            self.depth_format.as_raw() as u32 as u64
                | colour << 32
                | u64::from(self.alpha_single) << 34
                | u64::from(self.needs_dest) << 35
                | u64::from(self.dest_input) << 36
                | u64::from(self.dual_source) << 37
                | u64::from(self.depth_clamp) << 38
                | u64::from(self.depth_only) << 39
                | u64::from(self.depthless) << 40
                | u64::from(self.fragment_elided) << 41
                | u64::from(self.fragment_program_enabled) << 42
                | u64::from(self.depth_write) << 43
                | u64::from(self.two_sided) << 44
                | dest_blend << 45,
        );
        mix(self.zero_bias_units);
        hash
    }
}
