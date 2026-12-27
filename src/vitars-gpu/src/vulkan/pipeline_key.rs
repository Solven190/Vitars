//! The pipeline cache key: everything baked into one
//! Vulkan pipeline, compared exactly on a cache lookup,
//! its canonical spelling and its index hash. Ninth
//! slice of the renderer restructure
//! (`docs/vulkan-restructure.md`, gate 3), a recorded
//! split from `pipeline_cache.rs` so each file stays
//! inside its budget; the old renderer builds and
//! compares these keys through its re-export, so what
//! hits and what compiles are exactly what they were.
//!
//! Dynamic state is not in the key: viewport, scissor
//! and stencil reference are bound per draw (see
//! `pipeline_cache::DYNAMIC_STATES`), and
//! `canonicalize` drops every spelling creation cannot
//! tell apart, the stencil reference included.

use std::sync::Arc;

use ash::vk;

use super::translate::{
    ColourKind, depth_test_needed, guest_blend_equations_used, primitive_has_faces,
    stencil_is_default,
};

/// One linked attribute as the pipeline key spells
/// it: its shader location, byte offset in the
/// packed row and fetch format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct VertexLayoutAttr {
    pub(crate) location: u32,
    pub(crate) offset: u32,
    pub(crate) format: vk::Format,
}

/// One pipeline's identity: program contents, the link
/// options this slice varies, the vertex layout it
/// repacks to, the sampler units it declares, the SA
/// extents and the guest fixed-function state.
pub(crate) struct PipelineKey {
    pub(crate) vprog: Arc<[u8]>,
    pub(crate) fprog: Arc<[u8]>,
    pub(crate) patched: Arc<[u8]>,
    pub(crate) colour_masked_off: bool,
    /// How the guest layout changed the linked module -
    /// integer-typed inputs and baked surplus lanes,
    /// folded as the wgpu chain folds it. The programs
    /// alone do not name the module once the link is
    /// told the layout, so the key carries the fold:
    /// two layouts over one pair whose modules differ
    /// never share a pipeline, and layouts the link
    /// spelled alike still do.
    pub(crate) attr_interface: u64,
    /// Per linked attribute, in location order.
    pub(crate) vertex_layout: Vec<VertexLayoutAttr>,
    pub(crate) sampler_units: Vec<u8>,
    /// Vertex sampler units, bound in set 2 after the fragment
    /// pairs as the linked module declares them.
    pub(crate) vertex_sampler_units: Vec<u8>,
    /// Each stage's memory-window binding: `None` for no window,
    /// else whether it binds as storage rather than uniform.
    pub(crate) mem_windows: [Option<bool>; 2],
    pub(crate) vsa_lanes: u32,
    pub(crate) fsa_lanes: u32,
    pub(crate) blend_state: [u8; 7],
    pub(crate) fragment_program_enabled: bool,
    pub(crate) depth_write: bool,
    pub(crate) depth_func: u32,
    pub(crate) depth_bias: (i32, i32),
    pub(crate) cull_mode: u32,
    pub(crate) stencil: [u32; 14],
    pub(crate) two_sided: bool,
    pub(crate) depth_format: vk::Format,
    pub(crate) colour: ColourKind,
    pub(crate) alpha_single: bool,
    /// The fragment declares the destination texture at set 3
    /// binding 1, so the layout carries it.
    pub(crate) needs_dest: bool,
    /// The scene serves destination reads through the colour
    /// attachment itself as an input attachment, so its
    /// pipelines are built against that pass variant and a
    /// destination reader's shader reads in place.
    pub(crate) dest_input: bool,
    /// The fragment emits a second blend source, so the
    /// pipeline blends `G + dst * F` in the ROP.
    pub(crate) dual_source: bool,
    /// An ALU blend recovered as pipeline state, overriding
    /// the guest blend info in the pipeline.
    pub(crate) dest_blend: Option<vitars_shader::module::DestBlend>,
    /// The guest primitive, for the pipeline topology.
    pub(crate) primitive: u32,
    /// The attachments' sample count: the pipeline's multisample
    /// state and its render pass must agree on it exactly.
    pub(crate) samples: u32,
    /// The device clamps window depth in the rasteriser, so
    /// the pipeline enables depth clamping and the shader
    /// carries no per-vertex clamp. In the key because a
    /// renderer reused across devices must never serve a
    /// pipeline built for the other capability.
    pub(crate) depth_clamp: bool,
    /// The pass has no colour attachment: the pipeline
    /// carries no blend attachment and its fragment
    /// colour output is discarded by the render pass.
    pub(crate) depth_only: bool,
    /// The pass has no depth attachment: no draw tests
    /// or writes depth or stencil, so the pipeline is
    /// built against the depthless pass spelling and
    /// never shares with a depth-carrying one.
    pub(crate) depthless: bool,
    /// The fragment body is elided whole (see
    /// `fragment_elided`): creation binds the shared
    /// trivial fragment and shades no sample for it,
    /// so an elided variant never shares a pipeline
    /// with the same program writing colour.
    pub(crate) fragment_elided: bool,
    /// Fragment texture units bound at exactly zero
    /// LOD bias: the linked module spells their
    /// samples without the bias lane, so a zero and a
    /// biased binding of one pair are two modules and
    /// never share a pipeline.
    pub(crate) zero_bias_units: u64,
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
    pub(crate) fn canonicalize(&mut self) {
        if self.depthless {
            // Creation reads no depth state against a
            // pass with no depth attachment: the test and
            // write are off, the stencil default disables
            // its test, and no depth format stands.
            self.depth_write = false;
            self.depth_func = 7 << 22;
            self.depth_bias = (0, 0);
            self.stencil = [
                7 << 25,
                0,
                0,
                0,
                0xff,
                0xff,
                0,
                7 << 25,
                0,
                0,
                0,
                0xff,
                0xff,
                0,
            ];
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
        let has_faces = primitive_has_faces(self.primitive);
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
            let sampled = self.sampler_units.iter().fold(0u64, |mask, unit| {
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
                self.blend_state[0],
                colour.0,
                alpha.0,
                colour.1,
                colour.2,
                alpha.1,
                alpha.2,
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
            self.stencil = [
                7 << 25,
                0,
                0,
                0,
                0xff,
                0xff,
                0,
                7 << 25,
                0,
                0,
                0,
                0xff,
                0xff,
                0,
            ];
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
    pub(crate) fn index_hash(&self) -> u64 {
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
        mix(self.vprog.len() as u64
            ^ (self.fprog.len() as u64).rotate_left(21)
            ^ (self.patched.len() as u64).rotate_left(42));
        mix(self.attr_interface ^ u64::from(self.colour_masked_off));
        mix(self.vertex_layout.len() as u64
            ^ (self.sampler_units.len() as u64) << 16
            ^ (self.vertex_sampler_units.len() as u64) << 32);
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
        mix(u64::from(self.vsa_lanes) | u64::from(self.fsa_lanes) << 32 ^ windows << 24);
        mix(self
            .blend_state
            .iter()
            .enumerate()
            .fold(0u64, |word, (place, byte)| {
                word | u64::from(*byte) << (8 * place)
            }));
        mix(self.depth_bias.0 as u32 as u64 | (self.depth_bias.1 as u32 as u64) << 32);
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
        mix(self.depth_format.as_raw() as u32 as u64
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
            | dest_blend << 45);
        mix(self.zero_bias_units);
        hash
    }
}
