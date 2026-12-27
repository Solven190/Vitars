//! Oracle tests for the pipeline cache: the key fields
//! that split pipelines, the dynamic state excluded
//! from the key, the canonical spellings that share
//! one pipeline, and the cache lookup and caps. The
//! creation path itself is pinned by the old
//! renderer's scene tests, which draw through it.

use std::sync::Arc;

use ash::vk;

use super::pipeline_cache::{
    CachedPipeline, DYNAMIC_STATES, PIPELINE_CACHE_CAP, PIPELINE_CACHE_HARD_CAP, PipelineCache,
    eviction_count,
};
use super::pipeline_key::{PipelineKey, VertexLayoutAttr};
use super::pipeline_spirv::{DestInput, SPIRV_CACHE_CAP};
use super::translate::ColourKind;

fn key() -> PipelineKey {
    PipelineKey {
        vprog: Arc::from(&[1u8, 2, 3][..]),
        fprog: Arc::from(&[4u8, 5][..]),
        patched: Arc::from(&[][..]),
        colour_masked_off: false,
        attr_interface: 0,
        vertex_layout: vec![VertexLayoutAttr {
            location: 0,
            offset: 0,
            format: vk::Format::R32G32B32A32_SFLOAT,
        }],
        sampler_units: vec![3],
        vertex_sampler_units: Vec::new(),
        mem_windows: [None, Some(true)],
        vsa_lanes: 2,
        fsa_lanes: 3,
        blend_state: [0x0f, 1, 1, 1, 0, 1, 0],
        fragment_program_enabled: true,
        depth_write: true,
        depth_func: 0,
        depth_bias: (0, 0),
        cull_mode: 0,
        stencil: [0; 14],
        two_sided: false,
        depth_format: vk::Format::D32_SFLOAT,
        colour: ColourKind::Unorm8,
        alpha_single: false,
        needs_dest: false,
        dest_input: false,
        dual_source: false,
        dest_blend: None,
        primitive: 0,
        samples: 1,
        depth_clamp: false,
        depth_only: false,
        depthless: false,
        fragment_elided: false,
        zero_bias_units: 0,
    }
}

fn canonical(mut key: PipelineKey) -> PipelineKey {
    key.canonicalize();
    key
}

/// Viewport, scissor and stencil reference are bound
/// per draw, never baked: the dynamic list names
/// exactly those three, and keys differing only in
/// the stencil reference or the sampler unit numbers
/// (counts alone reach the layout) canonicalise to
/// the one key and bucket.
#[test]
fn dynamic_state_is_excluded_from_the_key() {
    assert_eq!(
        DYNAMIC_STATES,
        [
            vk::DynamicState::VIEWPORT,
            vk::DynamicState::SCISSOR,
            vk::DynamicState::STENCIL_REFERENCE,
        ]
    );
    let mut a = key();
    a.stencil = [7 << 25, 1, 2, 3, 0xff, 0x0f, 0x42, 0, 0, 0, 0, 0, 0, 0];
    a.sampler_units = vec![3, 7];
    let mut b = key();
    b.stencil = [7 << 25, 1, 2, 3, 0xff, 0x0f, 0x99, 5, 5, 5, 5, 5, 5, 5];
    b.sampler_units = vec![0, 1];
    let (a, b) = (canonical(a), canonical(b));
    assert_eq!(a.stencil[6], 0, "stencil reference is dynamic");
    assert_eq!(
        a.sampler_units,
        vec![0, 0],
        "unit numbers drop, count stands"
    );
    assert!(a == b);
    assert_eq!(a.index_hash(), b.index_hash());
}

/// Every baked field splits the key: a variant in
/// samples, depth clamp, destination need or vertex
/// format is a different pipeline in a different
/// bucket, and shader content of the same length
/// shares the bucket but never the equality, so the
/// bucket candidates still prove content whole.
#[test]
fn baked_fields_split_the_key() {
    let base = canonical(key());
    for variant in [
        {
            let mut k = key();
            k.samples = 4;
            k
        },
        {
            let mut k = key();
            k.depth_clamp = true;
            k
        },
        {
            let mut k = key();
            k.needs_dest = true;
            k
        },
        {
            let mut k = key();
            k.vertex_layout[0].format = vk::Format::R8G8B8A8_UNORM;
            k
        },
        {
            let mut k = key();
            k.vsa_lanes = 4;
            k
        },
    ] {
        let variant = canonical(variant);
        assert!(base != variant);
        assert_ne!(base.index_hash(), variant.index_hash());
    }
    let mut other_program = key();
    other_program.vprog = Arc::from(&[9u8, 8, 7][..]);
    let other_program = canonical(other_program);
    assert!(base != other_program);
    assert_eq!(base.index_hash(), other_program.index_hash());
}

/// Spellings creation cannot tell apart share the one
/// pipeline: depth state against a depthless pass,
/// colour kind in a depth-only pass, and cull and
/// depth bias on a primitive with no faces.
#[test]
fn canonical_spellings_share_one_pipeline() {
    let mut a = key();
    a.depthless = true;
    a.depth_write = true;
    a.depth_bias = (3, 4);
    a.stencil = [1; 14];
    let mut b = key();
    b.depthless = true;
    assert!(canonical(a) == canonical(b));

    let mut a = key();
    a.depth_only = true;
    a.colour = ColourKind::Float16;
    a.alpha_single = true;
    let mut b = key();
    b.depth_only = true;
    assert!(canonical(a) == canonical(b));

    let mut a = key();
    a.primitive = 0x0800_0000;
    a.cull_mode = 2;
    a.depth_bias = (1, 1);
    let mut b = key();
    b.primitive = 0x0800_0000;
    assert!(canonical(a) == canonical(b));
}

/// The lookup answers by bucket then exact equality:
/// a held key hits its place, a same-bucket stranger
/// and an absent key miss, and the caps evict down
/// to three quarters only past the soft cap.
#[test]
fn cache_lookup_and_caps() {
    let mut cache = PipelineCache::new(vk::PipelineCache::null(), None);
    let held = canonical(key());
    cache.index.entry(held.index_hash()).or_default().push(0);
    cache.pipelines.push(CachedPipeline {
        key: held,
        last_used: 1,
        dynamic: false,
        layouts: [vk::DescriptorSetLayout::null(); 4],
        layout: vk::PipelineLayout::null(),
        pipeline: vk::Pipeline::null(),
    });
    assert_eq!(cache.len(), 1);
    assert_eq!(cache.find(&canonical(key())), Some(0));
    let mut stranger = key();
    stranger.vprog = Arc::from(&[9u8, 8, 7][..]);
    assert_eq!(cache.find(&canonical(stranger)), None);
    let mut absent = key();
    absent.samples = 4;
    assert_eq!(cache.find(&canonical(absent)), None);

    assert_eq!(
        eviction_count(PIPELINE_CACHE_CAP - 1, PIPELINE_CACHE_CAP),
        0
    );
    assert_eq!(
        eviction_count(PIPELINE_CACHE_CAP, PIPELINE_CACHE_CAP),
        PIPELINE_CACHE_CAP / 4
    );
    assert!(PIPELINE_CACHE_HARD_CAP > PIPELINE_CACHE_CAP);
    assert_eq!(SPIRV_CACHE_CAP, 256);
}

/// The destination-input spelling divides the shared
/// words exactly where a destination reader's scene
/// serves the read in place, by sample count.
#[test]
fn dest_input_spelling_divides_the_words() {
    let mut k = key();
    assert_eq!(DestInput::of(&k), DestInput::None);
    k.needs_dest = true;
    assert_eq!(DestInput::of(&k), DestInput::None);
    k.dest_input = true;
    assert_eq!(DestInput::of(&k), DestInput::Single);
    k.samples = 4;
    assert_eq!(DestInput::of(&k), DestInput::Multisample);
}
