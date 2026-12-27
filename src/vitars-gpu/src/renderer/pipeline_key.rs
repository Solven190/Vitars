//! Pipeline identity as a hash of truncated state, written
//! from zero for the refounded renderer
//! (`docs/vulkan-restructure.md`, restart 2026-12-27).
//!
//! A Vulkan pipeline bakes in some state and takes the rest as
//! dynamic state at record time. The old shape re-judged whole
//! draw state to answer "have I compiled this before", inside
//! the plan cost the phone ledger prices at 5.2 to 6.5 ms. The
//! reference organisation answers it with one hash of only the
//! baked state. This file is that truncation, spelled once:
//!
//! - [`BakedState`] is every field creation bakes in, re-derived
//!   from what the proven renderer bakes: both programs and the
//!   patched program identity, the attribute interface, sampler
//!   units, memory-window bindings, SA lanes, colour masked
//!   off, fragment elided, depth clamp, two-sided stencil,
//!   destination and dual-source blend, the depthless shape,
//!   per-attribute location and offset, and the full stencil
//!   words. Changing any one of them must change the key, and a
//!   test pins each field doing so. The list is the claim; the
//!   dual-run gate, comparing pipelines scene by scene against
//!   the proven renderer, is what proves no field is missing,
//!   and a missing field found there is added here with its
//!   test, never worked around downstream;
//! - [`DynamicState`] is set at record time (viewport, scissor,
//!   stencil reference, and nothing else: blend constants are
//!   baked in the proven renderer, so they stand in
//!   [`BakedState`] as float bits) and is excluded from the key
//!   by construction: two draws differing only there share one
//!   pipeline;
//! - the hash is deterministic across runs and processes, so a
//!   persisted driver cache keyed by it stays meaningful after
//!   a restart. It is a lookup key, never proof of equality:
//!   the cache still compares the full baked state on a hit,
//!   which is why [`PipelineKey`] implements [`Hash`] for
//!   bucketing and keeps equality on the whole state.

use std::hash::{Hash, Hasher};

/// State Vulkan bakes into a pipeline object. Field values are
/// the translated Vulkan spellings (format, blend factor, and
/// so on) as plain words; translation itself lives in
/// `translate.rs` and is not repeated here. Program identities
/// are hashes of the translated programs, so a patched program
/// is a different pipeline from the program it was patched
/// from, even at identical draw state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BakedState {
    pub vertex_shader: u64,
    pub fragment_shader: u64,
    /// Identity of the patched program pair actually compiled,
    /// after every fixup the shader path applies.
    pub patched_program: u64,
    /// Identity of the attribute interface the vertex program
    /// declares, beyond the per-attribute words below.
    pub attribute_interface: u64,
    pub colour_format: u32,
    pub depth_format: u32,
    pub sample_count: u32,
    pub topology: u32,
    pub primitive_restart: bool,
    pub render_pass: u64,
    pub descriptor_layout: u64,
    /// Sampler unit each texture slot binds through, in slot
    /// order; unused slots are zero.
    pub sampler_units: [u32; 16],
    /// Guest memory-window bindings the programs read through,
    /// vertex and fragment.
    pub memory_window_bindings: [u32; 4],
    /// SA uniform lanes the programs consume.
    pub sa_lanes: [u32; 8],
    pub blend_enable: bool,
    /// Colour and alpha blend factors and operations, then the
    /// destination-read spelling.
    pub blend: [u32; 6],
    /// Blend reads the destination through the input
    /// attachment rather than the framebuffer.
    pub destination_blend: bool,
    pub dual_source_blend: bool,
    /// Blend constants as float bits. Baked, not dynamic: the
    /// proven renderer sets no blend-constant dynamic state.
    pub blend_constants: [u32; 4],
    pub colour_write_mask: u32,
    /// Colour writes masked off whole (depth-only spelling of
    /// a colour pass).
    pub colour_masked_off: bool,
    /// Fragment program elided: the pipeline compiles without
    /// one and must not share identity with a fragment pipeline.
    pub fragment_elided: bool,
    pub logic_op: u32,
    /// No depth attachment at all, as opposed to depth test
    /// disabled on a depth pass.
    pub depthless: bool,
    pub depth_test: bool,
    pub depth_write: bool,
    pub depth_compare: u32,
    pub depth_clamp: bool,
    pub depth_bias_enable: bool,
    /// Full stencil state, front and back: operations, compare,
    /// masks and the two-sided spelling. The stencil reference
    /// alone is dynamic and stands in [`DynamicState`].
    pub stencil: [u32; 14],
    pub two_sided_stencil: bool,
    pub cull_mode: u32,
    pub front_face: u32,
    pub vertex_stride: u32,
    pub attribute_count: u32,
    pub attribute_formats: [u32; 16],
    pub attribute_locations: [u32; 16],
    pub attribute_offsets: [u32; 16],
}

/// State set at record time. Named here so its exclusion from
/// the key is a decision a reader can see, not an omission.
/// Exactly the proven renderer's dynamic set: viewport,
/// scissor and stencil reference.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DynamicState {
    pub viewport: [f32; 4],
    pub scissor: [i32; 4],
    pub stencil_reference: u32,
}

/// One pipeline identity: the hash, plus the baked state it was
/// taken from, so a hit can prove equality instead of trusting
/// the hash.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PipelineKey {
    hash: u64,
    baked: BakedState,
}

impl PipelineKey {
    /// Key a draw by its baked state alone. The dynamic state
    /// is accepted and deliberately unused: that is the
    /// truncation, and the test below pins it.
    pub fn of(baked: BakedState, _dynamic: &DynamicState) -> Self {
        Self {
            hash: hash_baked(&baked),
            baked,
        }
    }

    pub fn hash(&self) -> u64 {
        self.hash
    }

    pub fn baked(&self) -> &BakedState {
        &self.baked
    }

    /// Whether two keys name the same pipeline: hash first as
    /// the cheap refusal, full baked equality as the proof.
    pub fn same_pipeline(&self, other: &PipelineKey) -> bool {
        self.hash == other.hash && self.baked == other.baked
    }
}

/// Bucketing hash for cache lookup. Equal keys hash equal
/// because the hash is taken from the baked state alone; the
/// bucket still proves equality on the whole state.
impl Hash for PipelineKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_u64(self.hash);
    }
}

/// FNV-1a over the baked words, in field order. Chosen because
/// it is deterministic, dependency-free and fast enough for a
/// per-draw lookup; collision safety comes from the equality
/// proof on a hit, not from the hash.
fn hash_baked(baked: &BakedState) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let mut mix = |word: u64| {
        for byte in word.to_le_bytes() {
            hash ^= byte as u64;
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    mix(baked.vertex_shader);
    mix(baked.fragment_shader);
    mix(baked.patched_program);
    mix(baked.attribute_interface);
    mix(baked.colour_format as u64);
    mix(baked.depth_format as u64);
    mix(baked.sample_count as u64);
    mix(baked.topology as u64);
    mix(baked.primitive_restart as u64);
    mix(baked.render_pass);
    mix(baked.descriptor_layout);
    for word in baked.sampler_units {
        mix(word as u64);
    }
    for word in baked.memory_window_bindings {
        mix(word as u64);
    }
    for word in baked.sa_lanes {
        mix(word as u64);
    }
    mix(baked.blend_enable as u64);
    for word in baked.blend {
        mix(word as u64);
    }
    mix(baked.destination_blend as u64);
    mix(baked.dual_source_blend as u64);
    for word in baked.blend_constants {
        mix(word as u64);
    }
    mix(baked.colour_write_mask as u64);
    mix(baked.colour_masked_off as u64);
    mix(baked.fragment_elided as u64);
    mix(baked.logic_op as u64);
    mix(baked.depthless as u64);
    mix(baked.depth_test as u64);
    mix(baked.depth_write as u64);
    mix(baked.depth_compare as u64);
    mix(baked.depth_clamp as u64);
    mix(baked.depth_bias_enable as u64);
    for word in baked.stencil {
        mix(word as u64);
    }
    mix(baked.two_sided_stencil as u64);
    mix(baked.cull_mode as u64);
    mix(baked.front_face as u64);
    mix(baked.vertex_stride as u64);
    mix(baked.attribute_count as u64);
    for word in baked.attribute_formats {
        mix(word as u64);
    }
    for word in baked.attribute_locations {
        mix(word as u64);
    }
    for word in baked.attribute_offsets {
        mix(word as u64);
    }
    hash
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn baked() -> BakedState {
        let mut sampler_units = [0u32; 16];
        sampler_units[0] = 3;
        let mut attribute_formats = [0u32; 16];
        attribute_formats[0] = 106;
        attribute_formats[1] = 97;
        let mut attribute_locations = [0u32; 16];
        attribute_locations[1] = 1;
        let mut attribute_offsets = [0u32; 16];
        attribute_offsets[1] = 12;
        let mut stencil = [0u32; 14];
        stencil[3] = 0xff;
        stencil[10] = 0xff;
        BakedState {
            vertex_shader: 11,
            fragment_shader: 22,
            patched_program: 33,
            attribute_interface: 44,
            colour_format: 37,
            depth_format: 124,
            sample_count: 1,
            topology: 3,
            primitive_restart: false,
            render_pass: 5,
            descriptor_layout: 6,
            sampler_units,
            memory_window_bindings: [1, 0, 2, 0],
            sa_lanes: [1, 0, 0, 0, 0, 0, 0, 0],
            blend_enable: true,
            blend: [1, 6, 0, 1, 0, 0],
            destination_blend: false,
            dual_source_blend: false,
            blend_constants: [0, 0, 0, 0x3f80_0000],
            colour_write_mask: 0xf,
            colour_masked_off: false,
            fragment_elided: false,
            logic_op: 0,
            depthless: false,
            depth_test: true,
            depth_write: true,
            depth_compare: 1,
            depth_clamp: false,
            depth_bias_enable: false,
            stencil,
            two_sided_stencil: false,
            cull_mode: 2,
            front_face: 1,
            vertex_stride: 24,
            attribute_count: 2,
            attribute_formats,
            attribute_locations,
            attribute_offsets,
        }
    }

    fn dynamic() -> DynamicState {
        DynamicState {
            viewport: [0.0, 0.0, 960.0, 544.0],
            scissor: [0, 0, 960, 544],
            stencil_reference: 0,
        }
    }

    #[test]
    fn dynamic_state_never_splits_a_pipeline() {
        let a = PipelineKey::of(baked(), &dynamic());
        let mut moved = dynamic();
        moved.viewport = [10.0, 20.0, 480.0, 272.0];
        moved.scissor = [10, 20, 480, 272];
        moved.stencil_reference = 7;
        let b = PipelineKey::of(baked(), &moved);
        assert_eq!(a.hash(), b.hash());
        assert!(a.same_pipeline(&b));
    }

    #[test]
    fn blend_constants_are_baked_not_dynamic() {
        // The proven renderer sets no blend-constant dynamic
        // state, so different constants are different pipelines.
        let mut other = baked();
        other.blend_constants[0] = 0x3f00_0000;
        let a = PipelineKey::of(baked(), &dynamic());
        let b = PipelineKey::of(other, &dynamic());
        assert_ne!(a.hash(), b.hash());
        assert!(!a.same_pipeline(&b));
    }

    #[test]
    fn every_baked_field_splits_the_key() {
        let base = PipelineKey::of(baked(), &dynamic());
        let mutations: [fn(&mut BakedState); 38] = [
            |b| b.vertex_shader = 12,
            |b| b.fragment_shader = 23,
            |b| b.patched_program = 34,
            |b| b.attribute_interface = 45,
            |b| b.colour_format = 44,
            |b| b.depth_format = 0,
            |b| b.sample_count = 4,
            |b| b.topology = 1,
            |b| b.primitive_restart = true,
            |b| b.render_pass = 7,
            |b| b.descriptor_layout = 8,
            |b| b.sampler_units[1] = 5,
            |b| b.memory_window_bindings[1] = 9,
            |b| b.sa_lanes[1] = 1,
            |b| b.blend_enable = false,
            |b| b.blend[1] = 7,
            |b| b.destination_blend = true,
            |b| b.dual_source_blend = true,
            |b| b.blend_constants[1] = 1,
            |b| b.colour_write_mask = 0x7,
            |b| b.colour_masked_off = true,
            |b| b.fragment_elided = true,
            |b| b.logic_op = 1,
            |b| b.depthless = true,
            |b| b.depth_test = false,
            |b| b.depth_write = false,
            |b| b.depth_compare = 2,
            |b| b.depth_clamp = true,
            |b| b.depth_bias_enable = true,
            |b| b.stencil[13] = 1,
            |b| b.two_sided_stencil = true,
            |b| b.cull_mode = 1,
            |b| b.front_face = 0,
            |b| b.vertex_stride = 32,
            |b| b.attribute_count = 3,
            |b| b.attribute_formats[1] = 98,
            |b| b.attribute_locations[1] = 4,
            |b| b.attribute_offsets[1] = 16,
        ];
        for (index, mutate) in mutations.iter().enumerate() {
            let mut variant = baked();
            mutate(&mut variant);
            let key = PipelineKey::of(variant, &dynamic());
            assert_ne!(key.hash(), base.hash(), "mutation {index}");
            assert!(!key.same_pipeline(&base), "mutation {index}");
        }
    }

    #[test]
    fn the_key_buckets_a_cache_lookup() {
        let mut cache: HashMap<PipelineKey, u32> = HashMap::new();
        cache.insert(PipelineKey::of(baked(), &dynamic()), 7);
        let mut moved = dynamic();
        moved.viewport = [0.0, 0.0, 480.0, 272.0];
        assert_eq!(cache.get(&PipelineKey::of(baked(), &moved)), Some(&7));
        let mut other = baked();
        other.fragment_elided = true;
        assert_eq!(cache.get(&PipelineKey::of(other, &dynamic())), None);
    }

    #[test]
    fn the_hash_is_deterministic() {
        // Pinned so a refactor cannot silently change persisted
        // cache keys. If this number must change, the persisted
        // driver cache version changes with it.
        assert_eq!(PipelineKey::of(baked(), &dynamic()).hash(), PINNED_HASH);
    }

    const PINNED_HASH: u64 = 0x5bef_d38a_4b3d_3a83;
}
