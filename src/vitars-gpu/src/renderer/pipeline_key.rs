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
//! - [`BakedState`] is every field creation bakes in. Changing
//!   any one of them must change the key, and a test pins each
//!   field doing so;
//! - [`DynamicState`] is set at record time (viewport, scissor,
//!   stencil reference, blend constants) and is excluded from
//!   the key by construction: two draws differing only there
//!   share one pipeline;
//! - the hash is deterministic across runs and processes, so a
//!   persisted driver cache keyed by it stays meaningful after
//!   a restart. It is a lookup key, never proof of equality:
//!   the cache still compares the full baked state on a hit.

/// State Vulkan bakes into a pipeline object. Field values are
/// the translated Vulkan spellings (format, blend factor, and
/// so on) as plain words; translation itself lives in
/// `translate.rs` and is not repeated here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BakedState {
    pub vertex_shader: u64,
    pub fragment_shader: u64,
    pub colour_format: u32,
    pub depth_format: u32,
    pub sample_count: u32,
    pub topology: u32,
    pub primitive_restart: bool,
    pub render_pass: u64,
    pub descriptor_layout: u64,
    pub blend_enable: bool,
    pub blend: [u32; 6],
    pub colour_write_mask: u32,
    pub logic_op: u32,
    pub depth_test: bool,
    pub depth_write: bool,
    pub depth_compare: u32,
    pub stencil: [u32; 4],
    pub cull_mode: u32,
    pub front_face: u32,
    pub depth_bias_enable: bool,
    pub vertex_stride: u32,
    pub attribute_count: u32,
    pub attribute_formats: [u32; 16],
}

/// State set at record time. Named here so its exclusion from
/// the key is a decision a reader can see, not an omission.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DynamicState {
    pub viewport: [f32; 4],
    pub scissor: [i32; 4],
    pub stencil_reference: u32,
    pub blend_constants: [f32; 4],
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

    /// Whether two keys name the same pipeline: hash first as
    /// the cheap refusal, full baked equality as the proof.
    pub fn same_pipeline(&self, other: &PipelineKey) -> bool {
        self.hash == other.hash && self.baked == other.baked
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
    mix(baked.colour_format as u64);
    mix(baked.depth_format as u64);
    mix(baked.sample_count as u64);
    mix(baked.topology as u64);
    mix(baked.primitive_restart as u64);
    mix(baked.render_pass);
    mix(baked.descriptor_layout);
    mix(baked.blend_enable as u64);
    for word in baked.blend {
        mix(word as u64);
    }
    mix(baked.colour_write_mask as u64);
    mix(baked.logic_op as u64);
    mix(baked.depth_test as u64);
    mix(baked.depth_write as u64);
    mix(baked.depth_compare as u64);
    for word in baked.stencil {
        mix(word as u64);
    }
    mix(baked.cull_mode as u64);
    mix(baked.front_face as u64);
    mix(baked.depth_bias_enable as u64);
    mix(baked.vertex_stride as u64);
    mix(baked.attribute_count as u64);
    for word in baked.attribute_formats {
        mix(word as u64);
    }
    hash
}

#[cfg(test)]
mod tests {
    use super::*;

    fn baked() -> BakedState {
        BakedState {
            vertex_shader: 11,
            fragment_shader: 22,
            colour_format: 37,
            depth_format: 124,
            sample_count: 1,
            topology: 3,
            primitive_restart: false,
            render_pass: 5,
            descriptor_layout: 6,
            blend_enable: true,
            blend: [1, 6, 0, 1, 0, 0],
            colour_write_mask: 0xf,
            logic_op: 0,
            depth_test: true,
            depth_write: true,
            depth_compare: 1,
            stencil: [0, 0, 0, 0xff],
            cull_mode: 2,
            front_face: 1,
            depth_bias_enable: false,
            vertex_stride: 24,
            attribute_count: 2,
            attribute_formats: [106, 97, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        }
    }

    fn dynamic() -> DynamicState {
        DynamicState {
            viewport: [0.0, 0.0, 960.0, 544.0],
            scissor: [0, 0, 960, 544],
            stencil_reference: 0,
            blend_constants: [0.0; 4],
        }
    }

    #[test]
    fn dynamic_state_never_splits_a_pipeline() {
        let a = PipelineKey::of(baked(), &dynamic());
        let mut moved = dynamic();
        moved.viewport = [10.0, 20.0, 480.0, 272.0];
        moved.scissor = [10, 20, 480, 272];
        moved.stencil_reference = 7;
        moved.blend_constants = [1.0, 0.5, 0.25, 1.0];
        let b = PipelineKey::of(baked(), &moved);
        assert_eq!(a.hash(), b.hash());
        assert!(a.same_pipeline(&b));
    }

    #[test]
    fn every_baked_field_splits_the_key() {
        let base = PipelineKey::of(baked(), &dynamic());
        let variants: Vec<BakedState> = vec![
            BakedState { vertex_shader: 12, ..baked() },
            BakedState { fragment_shader: 23, ..baked() },
            BakedState { colour_format: 44, ..baked() },
            BakedState { depth_format: 0, ..baked() },
            BakedState { sample_count: 4, ..baked() },
            BakedState { topology: 1, ..baked() },
            BakedState { primitive_restart: true, ..baked() },
            BakedState { render_pass: 7, ..baked() },
            BakedState { descriptor_layout: 8, ..baked() },
            BakedState { blend_enable: false, ..baked() },
            BakedState { blend: [1, 7, 0, 1, 0, 0], ..baked() },
            BakedState { colour_write_mask: 0x7, ..baked() },
            BakedState { logic_op: 1, ..baked() },
            BakedState { depth_test: false, ..baked() },
            BakedState { depth_write: false, ..baked() },
            BakedState { depth_compare: 2, ..baked() },
            BakedState { stencil: [1, 0, 0, 0xff], ..baked() },
            BakedState { cull_mode: 1, ..baked() },
            BakedState { front_face: 0, ..baked() },
            BakedState { depth_bias_enable: true, ..baked() },
            BakedState { vertex_stride: 32, ..baked() },
            BakedState { attribute_count: 3, ..baked() },
            BakedState {
                attribute_formats: [106, 98, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                ..baked()
            },
        ];
        for variant in variants {
            let key = PipelineKey::of(variant, &dynamic());
            assert_ne!(key.hash(), base.hash(), "variant {variant:?}");
            assert!(!key.same_pipeline(&base));
        }
    }

    #[test]
    fn the_hash_is_deterministic() {
        // Pinned so a refactor cannot silently change persisted
        // cache keys. If this number must change, the persisted
        // driver cache version changes with it.
        assert_eq!(PipelineKey::of(baked(), &dynamic()).hash(), PINNED_HASH);
    }

    const PINNED_HASH: u64 = 0xcbc8_bad4_f695_fb44;
}
